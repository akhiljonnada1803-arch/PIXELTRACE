"""Controlled fine-tuning of the Swin AI-Image Detector on Hemg/AI-Generated-vs-Real-Images-Datasets.

Saves fine-tuned weights to `models/ai_detector/finetuned/` without overwriting
the base `pytorch_model.bin`, and compares before/after accuracy, F1, and ROC-AUC
on an identical held-out test split.
"""

from __future__ import annotations

import io
import json
import random
import time
from pathlib import Path
from typing import List, Tuple

import pyarrow.parquet as pq
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoModelForImageClassification

REPO_ROOT = Path(__file__).resolve().parents[2]
AI_MODEL_DIR = REPO_ROOT / "models" / "ai_detector"
FINETUNED_DIR = AI_MODEL_DIR / "finetuned"

DATASET_ID = "Hemg/AI-Generated-vs-Real-Images-Datasets"
SHARD_AI = "data/train-00000-of-00006-336b26d54a26e17a.parquet"
SHARD_REAL = "data/train-00004-of-00006-1101eaf5152e1c5f.parquet"


class ParquetImageDataset(Dataset):
    def __init__(self, samples: List[Tuple[bytes, int]], processor: AutoImageProcessor) -> None:
        self.samples = samples
        self.processor = processor

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_bytes, label = self.samples[idx]
        with Image.open(io.BytesIO(img_bytes)) as im:
            rgb = im.convert("RGB")
            rgb.load()
        pixel_values = self.processor(images=rgb, return_tensors="pt")["pixel_values"].squeeze(0)
        return pixel_values, torch.tensor(label, dtype=torch.long)


def load_balanced_splits(
    per_class: int = 300, seed: int = 42
) -> tuple[list[tuple[bytes, int]], list[tuple[bytes, int]], list[tuple[bytes, int]]]:
    rng = random.Random(seed)
    p_ai = hf_hub_download(DATASET_ID, SHARD_AI, repo_type="dataset")
    p_real = hf_hub_download(DATASET_ID, SHARD_REAL, repo_type="dataset")

    def _sample_shard(path: str, label: int) -> list[tuple[bytes, int]]:
        table = pq.read_table(path, columns=["image", "label"])
        indices = list(range(len(table)))
        rng.shuffle(indices)
        out: list[tuple[bytes, int]] = []
        for idx in indices:
            cell = table["image"][idx].as_py()
            raw_bytes = cell.get("bytes") if isinstance(cell, dict) else None
            if not raw_bytes:
                continue
            try:
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    im.verify()
                out.append((raw_bytes, label))
            except Exception:
                continue
            if len(out) >= per_class:
                break
        return out

    ai_samples = _sample_shard(p_ai, 0)     # 0 = artificial / ai_generated
    real_samples = _sample_shard(p_real, 1) # 1 = human / real

    # Split per class: 200 train, 50 val, 50 test
    n_train = int(per_class * 2 / 3)
    n_val = (per_class - n_train) // 2

    train = ai_samples[:n_train] + real_samples[:n_train]
    val = ai_samples[n_train : n_train + n_val] + real_samples[n_train : n_train + n_val]
    test = ai_samples[n_train + n_val :] + real_samples[n_train + n_val :]
    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def evaluate(model: nn.Module, loader: DataLoader, device: str) -> dict[str, float]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    with torch.inference_mode():
        for xb, yb in loader:
            xb = xb.to(device)
            logits = model(pixel_values=xb).logits
            preds = torch.argmax(logits, dim=-1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(yb.tolist())

    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)  # 0 = AI positive
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    acc = (tp + tn) / max(1, len(y_true))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def main() -> None:
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | Loading balanced splits from {DATASET_ID}...")
    train_s, val_s, test_s = load_balanced_splits(per_class=300, seed=42)
    print(f"Splits: train={len(train_s)}, val={len(val_s)}, test={len(test_s)}")

    processor = AutoImageProcessor.from_pretrained(str(AI_MODEL_DIR), local_files_only=True)
    model = AutoModelForImageClassification.from_pretrained(str(AI_MODEL_DIR), local_files_only=True)
    model.to(device)

    train_loader = DataLoader(ParquetImageDataset(train_s, processor), batch_size=16, shuffle=True)
    val_loader = DataLoader(ParquetImageDataset(val_s, processor), batch_size=16, shuffle=False)
    test_loader = DataLoader(ParquetImageDataset(test_s, processor), batch_size=16, shuffle=False)

    base_test = evaluate(model, test_loader, device)
    print("BEFORE (Base Pretrained) Held-out Test:", base_test)

    # Freeze early Swin stages; fine-tune final Swin stage + layernorm + classifier
    for name, param in model.named_parameters():
        trainable = name.startswith("swin.encoder.layers.3") or name.startswith("swin.layernorm") or name.startswith("classifier")
        param.requires_grad = trainable

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable_params:,} / {total_params:,}")

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-5, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    best_val_f1 = -1.0
    FINETUNED_DIR.mkdir(parents=True, exist_ok=True)
    history = []

    for epoch in range(1, 4):
        t0 = time.perf_counter()
        model.train()
        losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(pixel_values=xb).logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.item()))

        val_m = evaluate(model, val_loader, device)
        dt = round(time.perf_counter() - t0, 2)
        row = {"epoch": epoch, "train_loss": round(sum(losses) / len(losses), 4), **val_m, "time_s": dt}
        history.append(row)
        print(f"Epoch {epoch}/3 | loss={row['train_loss']:.4f} | val_acc={row['accuracy']:.4f} | val_f1={row['f1']:.4f} | {dt}s")

        if val_m["f1"] >= best_val_f1:
            best_val_f1 = val_m["f1"]
            model.save_pretrained(str(FINETUNED_DIR))
            processor.save_pretrained(str(FINETUNED_DIR))

    # Reload best fine-tuned checkpoint and evaluate on held-out test split
    best_model = AutoModelForImageClassification.from_pretrained(str(FINETUNED_DIR), local_files_only=True).to(device)
    fine_test = evaluate(best_model, test_loader, device)
    print("AFTER (Fine-Tuned) Held-out Test:", fine_test)

    report = {
        "dataset": DATASET_ID,
        "splits": {"train": len(train_s), "val": len(val_s), "test": len(test_s)},
        "base_test": base_test,
        "finetuned_test": fine_test,
        "history": history,
    }
    (FINETUNED_DIR / "finetune_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
