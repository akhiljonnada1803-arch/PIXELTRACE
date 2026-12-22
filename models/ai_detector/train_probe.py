"""UnivFD-style frozen SigLIP2 linear probe trained on real photography vs modern AI.

Uses `techjam-aigc/wildfake-eval-subset` shards already cached via Hugging Face Hub:
- `cross_generator` (clean LAION-5B real web photos vs SDXL, DALL-E 3, Midjourney v5, GigaGAN)
- `diverse_transformed` (compressed/resized FFHQ faces, CelebA-HQ portraits, COCO, ImageNet,
  church, AFHQ vs compressed/resized SDXL, DALL-E 3, Midjourney v5, GigaGAN)

Fits an exact L2-regularized Logistic Regression head on L2-normalized frozen SigLIP2
embeddings using PyTorch LBFGS (zero extra dependencies) and evaluates strictly on a
deduplicated held-out test split (split by `id`).
"""

from __future__ import annotations

import io
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import httpx
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

REPO_ROOT = Path(__file__).resolve().parents[2]
SIGLIP2_DIR = REPO_ROOT / "models" / "ai_detector" / "siglip2"
OUT_DIR = REPO_ROOT / "models" / "ai_detector" / "siglip2_probe"

DATASET_ID = "techjam-aigc/wildfake-eval-subset"
SHARD_CLEAN = "cross_generator/validation-00000-of-00001.parquet"
SHARD_TRANS = "diverse_transformed/validation-00000-of-00001.parquet"


def sample_balanced_records(seed: int = 42) -> list[dict]:
    """Sample deduplicated, stratified clean + transformed real-vs-AI records (~2,000 total)."""
    rng = random.Random(seed)
    p_clean = hf_hub_download(DATASET_ID, SHARD_CLEAN, repo_type="dataset")
    p_trans = hf_hub_download(DATASET_ID, SHARD_TRANS, repo_type="dataset")

    seen_ids: set[str] = set()
    records: list[dict] = []

    def _draw_from_shard(path: str, quotas: dict[str, int], tag: str) -> None:
        table = pq.read_table(path, columns=["image", "label", "source", "id"])
        by_source: dict[str, list[int]] = defaultdict(list)
        sources = table["source"].to_pylist()
        for i, src in enumerate(sources):
            if src in quotas:
                by_source[src].append(i)
        for src, target_n in quotas.items():
            idxs = by_source[src]
            rng.shuffle(idxs)
            taken = 0
            for idx in idxs:
                uid = str(table["id"][idx].as_py())
                if uid in seen_ids:
                    continue
                cell = table["image"][idx].as_py()
                raw = cell.get("bytes") if isinstance(cell, dict) else None
                if not raw:
                    continue
                try:
                    with Image.open(io.BytesIO(raw)) as im:
                        im.verify()
                except Exception:
                    continue
                seen_ids.add(uid)
                records.append(
                    {
                        "bytes": raw,
                        "label": int(table["label"][idx].as_py()),  # 0=real, 1=ai
                        "source": src,
                        "id": uid,
                        "tag": tag,
                    }
                )
                taken += 1
                if taken >= target_n:
                    break

    # 800 clean (400 real LAION-5B + 400 AI across 4 generators)
    _draw_from_shard(
        p_clean,
        {"laion5b": 400, "sdxl": 100, "dalle3": 100, "midjourney_v5": 100, "gigagan": 100},
        tag="clean",
    )
    # 1,200 transformed/compressed (600 real incl. FFHQ/CelebA faces + 600 AI)
    _draw_from_shard(
        p_trans,
        {
            "ffhq": 120,
            "celebahq": 120,
            "coco_val2017": 120,
            "imagenet": 80,
            "church": 80,
            "afhq": 80,
            "sdxl": 150,
            "dalle3": 150,
            "midjourney_v5": 150,
            "gigagan": 150,
        },
        tag="transformed",
    )
    rng.shuffle(records)
    return records


def extract_embeddings(
    records: list[dict],
    processor: AutoImageProcessor,
    model: AutoModelForImageClassification,
    device: str,
    batch_size: int = 32,
) -> np.ndarray:
    feats: list[np.ndarray] = []
    t0 = time.perf_counter()
    vision = model.vision_model
    with torch.inference_mode():
        for start in range(0, len(records), batch_size):
            batch_recs = records[start : start + batch_size]
            imgs = []
            for r in batch_recs:
                with Image.open(io.BytesIO(r["bytes"])) as im:
                    imgs.append(im.convert("RGB").copy())
            inp = processor(images=imgs, return_tensors="pt")["pixel_values"].to(device)
            out = vision(pixel_values=inp).pooler_output
            out = F.normalize(out.float(), dim=-1)
            feats.append(out.cpu().numpy())
            if (start // batch_size) % 10 == 0 or start + batch_size >= len(records):
                print(
                    f"  extracted {min(start + batch_size, len(records))}/{len(records)} "
                    f"({time.perf_counter() - t0:.1f}s)"
                )
    return np.concatenate(feats, axis=0).astype(np.float32)


def fit_l2_logistic(
    X_train: np.ndarray, y_train: np.ndarray, l2_lambda: float
) -> tuple[np.ndarray, float]:
    X = torch.from_numpy(X_train)
    y = torch.from_numpy(y_train.astype(np.float32))
    n, d = X.shape
    w = torch.zeros(d, dtype=torch.float32, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=150, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = X @ w + b
        bce = F.binary_cross_entropy_with_logits(logits, y, reduction="mean")
        loss = bce + 0.5 * l2_lambda * (w @ w) / n
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy().astype(np.float32), float(b.detach().item())


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, thr: float = 0.5) -> dict:
    preds = (probs >= thr).astype(int)
    tp = int(((y_true == 1) & (preds == 1)).sum())
    tn = int(((y_true == 0) & (preds == 0)).sum())
    fp = int(((y_true == 0) & (preds == 1)).sum())
    fn = int(((y_true == 1) & (preds == 0)).sum())
    acc = (tp + tn) / max(1, len(y_true))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    pos = probs[y_true == 1]
    neg = probs[y_true == 0]
    auc = (
        float(sum((1.0 if p > n else 0.5 if p == n else 0.0) for p in pos for n in neg) / (len(pos) * len(neg)))
        if len(pos) > 0 and len(neg) > 0
        else 0.0
    )
    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "specificity": round(spec, 4),
        "f1": round(f1, 4),
        "roc_auc": round(auc, 4),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | Sampling deduplicated wildfake records...")
    records = sample_balanced_records(seed=42)
    labels = np.array([r["label"] for r in records], dtype=np.int64)
    print(f"Total records: {len(records)} (real={int((labels == 0).sum())}, ai={int((labels == 1).sum())})")

    # Split 70/15/15 stratified by (source, tag)
    rng = random.Random(42)
    by_group: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        by_group[(r["source"], r["tag"])].append(i)

    tr_idx, va_idx, te_idx = [], [], []
    for grp, idxs in by_group.items():
        rng.shuffle(idxs)
        n = len(idxs)
        n_tr = int(round(0.70 * n))
        n_va = int(round(0.15 * n))
        tr_idx.extend(idxs[:n_tr])
        va_idx.extend(idxs[n_tr : n_tr + n_va])
        te_idx.extend(idxs[n_tr + n_va :])

    print(f"Splits: train={len(tr_idx)}, val={len(va_idx)}, test={len(te_idx)}")

    processor = AutoImageProcessor.from_pretrained(str(SIGLIP2_DIR), local_files_only=True)
    model = AutoModelForImageClassification.from_pretrained(str(SIGLIP2_DIR), local_files_only=True)
    model.to(device).eval()

    print("Extracting frozen SigLIP2 embeddings...")
    X = extract_embeddings(records, processor, model, device=device, batch_size=32)

    X_tr, y_tr = X[tr_idx], labels[tr_idx]
    X_va, y_va = X[va_idx], labels[va_idx]
    X_te, y_te = X[te_idx], labels[te_idx]

    # Select L2 regularization on validation set (strictly no test-set peeking)
    best_lam, best_f1, best_wb = None, -1.0, None
    for lam in (0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0):
        w, b = fit_l2_logistic(X_tr, y_tr, l2_lambda=lam)
        va_probs = 1.0 / (1.0 + np.exp(-(X_va @ w + b)))
        vm = compute_metrics(y_va, va_probs)
        print(f"  val l2={lam:5.2f} -> acc={vm['accuracy']:.4f} f1={vm['f1']:.4f} auc={vm['roc_auc']:.4f} spec={vm['specificity']:.4f}")
        if vm["f1"] > best_f1:
            best_f1 = vm["f1"]
            best_lam = lam
            best_wb = (w, b)

    assert best_wb is not None
    w, b = best_wb
    te_probs = 1.0 / (1.0 + np.exp(-(X_te @ w + b)))
    te_metrics = compute_metrics(y_te, te_probs)
    print(f"\nBEST l2={best_lam} | HELD-OUT TEST METRICS: {te_metrics}")

    # Per-source breakdown on held-out test set
    print("Per-source accuracy on held-out test set:")
    by_src: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for local_i, global_i in enumerate(te_idx):
        by_src[records[global_i]["source"]].append((int(y_te[local_i]), float(te_probs[local_i])))
    for src, pairs in sorted(by_src.items()):
        correct = sum(1 for yt, p in pairs if (p >= 0.5) == bool(yt))
        print(f"  {src:15s}: {correct}/{len(pairs)} ({100.0 * correct / len(pairs):.1f}%)")

    # Save linear probe artifact
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(OUT_DIR / "probe_head.npz", weight=w, bias=np.array([b], dtype=np.float32))
    report = {
        "dataset": DATASET_ID,
        "shards": [SHARD_CLEAN, SHARD_TRANS],
        "backbone": "models/ai_detector/siglip2 (frozen vision_model)",
        "best_l2_lambda": best_lam,
        "splits": {"train": len(tr_idx), "val": len(va_idx), "test": len(te_idx)},
        "held_out_test_metrics": te_metrics,
    }
    (OUT_DIR / "probe_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Diagnostic check on user's actual uploads & GRIP-UNINA pristine photos
    print("\n=== DIAGNOSTIC ON USER UPLOADS & PRISTINE PHOTOS ===")
    uploads = REPO_ROOT / "data" / "uploads"
    seen_fn: set[str] = set()
    diag_items: list[tuple[str, Path]] = []
    try:
        items = httpx.get("http://127.0.0.1:8000/api/analysis?limit=25", timeout=5.0).json()["items"]
        for it in items:
            fn = it["original_filename"]
            if fn in seen_fn:
                continue
            seen_fn.add(fn)
            matches = list((uploads / it["analysis_id"]).glob("original.*"))
            if matches:
                diag_items.append((fn, matches[0]))
    except Exception:
        pass
    for p_name in ("pristine1.jpg", "pristine2.jpg"):
        p_path = REPO_ROOT / "member2" / "model" / "TruFor_repo" / "test_docker" / "images" / p_name
        if p_path.is_file() and p_name not in seen_fn:
            diag_items.append((p_name, p_path))

    with torch.inference_mode():
        for fn, p in diag_items:
            with Image.open(p) as im:
                rgb = im.convert("RGB")
                rgb.load()
            inp = processor(images=rgb, return_tensors="pt")["pixel_values"].to(device)
            emb = F.normalize(model.vision_model(pixel_values=inp).pooler_output.float(), dim=-1).cpu().numpy()[0]
            prob_ai = float(1.0 / (1.0 + np.exp(-(emb @ w + b))))
            lbl = "ai_generated" if prob_ai >= 0.5 else "real"
            print(f"  {fn[:42]:42s} -> {lbl:12s} | P(ai)={prob_ai:.4f}")


if __name__ == "__main__":
    main()
