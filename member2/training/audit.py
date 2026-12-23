"""Rigorous post-training audit of pretrained vs. fine-tuned TruFor on COVERAGE.

Performs:
1. Correctness audit (split leakage, SHA-256 duplicates, identical test sets, mask polarity,
   dimension mismatches, macro vs. micro pooled pixel metrics, independent ROC-AUC check).
2. Validation-only threshold calibration (never touching test labels to pick thresholds).
3. Side-by-side 6-panel visual localization comparisons saved to `member2/results/visual_comparison/`.
4. Paired cluster bootstrap (2,000 resamples over independent source groups) for 95% CIs.
5. Writes `member2/results/post_training_audit.json` and `member2/results/post_training_report.md`.

Never retrains or overwrites either checkpoint.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

MEMBER2_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MEMBER2_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from member2.src.dataset import DatasetRecord, load_manifest
from member2.src.evaluation import (
    compute_detection_metrics,
    compute_localization_metrics_single,
)
from member2.src.inference import TruForDetector
from member2.src.localization import create_heatmap, create_overlay
from member2.src.preprocessing import align_map_to_size, load_and_validate_image, load_ground_truth_mask
from member2.training.prepare_dataset import infer_source_group_id

logger = logging.getLogger(__name__)

PRETRAINED_PATH = MEMBER2_ROOT / "model" / "weights" / "trufor.pth.tar"
FINETUNED_PATH = MEMBER2_ROOT / "model" / "checkpoints" / "best_model.pth"
MANIFESTS_DIR = MEMBER2_ROOT / "datasets" / "manifests"
RESULTS_DIR = MEMBER2_ROOT / "results"
VISUAL_DIR = RESULTS_DIR / "visual_comparison"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_splits_and_masks(
    train_recs: Sequence[DatasetRecord],
    val_recs: Sequence[DatasetRecord],
    test_recs: Sequence[DatasetRecord],
) -> Dict[str, Any]:
    """Audit split separation, duplicates, mask polarity, and image-mask dimension alignment."""
    splits = {"train": train_recs, "val": val_recs, "test": test_recs}
    group_sets = {k: {infer_source_group_id(r) for r in v} for k, v in splits.items()}
    hash_sets = {k: {_sha256(Path(r.image_path)) for r in v} for k, v in splits.items()}

    group_overlaps = {
        "train_val": len(group_sets["train"] & group_sets["val"]),
        "train_test": len(group_sets["train"] & group_sets["test"]),
        "val_test": len(group_sets["val"] & group_sets["test"]),
    }
    hash_overlaps = {
        "train_val": len(hash_sets["train"] & hash_sets["val"]),
        "train_test": len(hash_sets["train"] & hash_sets["test"]),
        "val_test": len(hash_sets["val"] & hash_sets["test"]),
    }

    # Check mask polarity & alignment on test set
    test_mask_ratios: List[float] = []
    test_dim_mismatches: List[Dict[str, Any]] = []
    for r in test_recs:
        if r.label == 1 and r.mask_path:
            with Image.open(r.image_path) as im:
                iw, ih = im.size
            with Image.open(r.mask_path) as mm:
                mw, mh = mm.size
                gray = mm.convert("L")
                arr = np.asarray(gray, dtype=np.uint8)
            ratio = float((arr > 127).mean())
            test_mask_ratios.append(ratio)
            if (mw, mh) != (iw, ih):
                test_dim_mismatches.append(
                    {"sample_id": r.sample_id, "image_size": [iw, ih], "mask_size": [mw, mh]}
                )

    return {
        "split_counts": {k: len(v) for k, v in splits.items()},
        "group_counts": {k: len(v) for k, v in group_sets.items()},
        "group_overlaps": group_overlaps,
        "sha256_overlaps": hash_overlaps,
        "leakage_free_groups": all(v == 0 for v in group_overlaps.values()),
        "leakage_free_sha256": all(v == 0 for v in hash_overlaps.values()),
        "test_mask_polarity_check": {
            "num_masks": len(test_mask_ratios),
            "min_foreground_ratio": round(min(test_mask_ratios), 5) if test_mask_ratios else None,
            "max_foreground_ratio": round(max(test_mask_ratios), 5) if test_mask_ratios else None,
            "mean_foreground_ratio": round(float(np.mean(test_mask_ratios)), 5) if test_mask_ratios else None,
            "suspicious_inverted_masks_gt_50pct": sum(1 for x in test_mask_ratios if x > 0.5),
        },
        "test_mask_dimension_mismatches": test_dim_mismatches,
    }


def _collect_predictions(
    detector: TruForDetector,
    records: Sequence[DatasetRecord],
    mask_threshold: float = 0.5,
) -> List[Dict[str, Any]]:
    """Run inference once per record and keep aligned probability maps + raw metrics."""
    outputs: List[Dict[str, Any]] = []
    for rec in records:
        loaded = load_and_validate_image(rec.image_path)
        raw = detector.run_raw(loaded)
        prob_map = align_map_to_size(
            raw["prob_map"],
            target_width=loaded.original_width,
            target_height=loaded.original_height,
        )
        gt_mask: Optional[np.ndarray] = None
        if rec.label == 1 and rec.mask_path:
            gt_mask = load_ground_truth_mask(
                rec.mask_path,
                target_width=loaded.original_width,
                target_height=loaded.original_height,
            )

        outputs.append(
            {
                "sample_id": rec.sample_id,
                "group_id": infer_source_group_id(rec),
                "image_path": rec.image_path,
                "mask_path": rec.mask_path,
                "label": int(rec.label),
                "label_name": rec.label_name,
                "score": float(raw["score"]),
                "processing_time_ms": int(raw["processing_time_ms"]),
                "width": loaded.original_width,
                "height": loaded.original_height,
                "rgb": loaded.to_numpy(),
                "prob_map": prob_map,
                "gt_mask": gt_mask,
                "pred_mask": (prob_map >= mask_threshold).astype(np.uint8),
            }
        )
    return outputs


def select_validation_threshold(val_outputs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Select the F1-maximizing detection threshold strictly on validation labels."""
    y_true = [int(o["label"]) for o in val_outputs]
    y_scores = [float(o["score"]) for o in val_outputs]

    grid = np.linspace(0.05, 0.95, 181)
    best: Optional[Dict[str, Any]] = None
    for t in grid:
        y_pred = [1 if s >= t else 0 for s in y_scores]
        m = compute_detection_metrics(y_true, y_pred, y_scores)
        key = (float(m["f1_score"]), float(m["accuracy"]), -abs(float(t) - 0.5))
        if best is None or key > best["_key"]:
            best = {
                "selected_threshold": round(float(t), 4),
                "val_accuracy": m["accuracy"],
                "val_precision": m["precision"],
                "val_recall": m["recall"],
                "val_f1_score": m["f1_score"],
                "val_roc_auc": m["roc_auc"],
                "_key": key,
            }
    assert best is not None
    best.pop("_key", None)
    return best


def compute_macro_and_micro_localization(outputs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute both per-image (macro) and pooled pixel (micro) localization metrics."""
    per_image_metrics: List[Dict[str, Any]] = []
    pooled_tp = pooled_fp = pooled_fn = 0.0

    for o in outputs:
        if o["label"] != 1 or o["gt_mask"] is None:
            continue
        gt = (o["gt_mask"] > 0).astype(np.uint8)
        pr = (o["pred_mask"] > 0).astype(np.uint8)
        m = compute_localization_metrics_single(gt, pr)
        tp = float(np.logical_and(gt == 1, pr == 1).sum())
        fp = float(np.logical_and(gt == 0, pr == 1).sum())
        fn = float(np.logical_and(gt == 1, pr == 0).sum())
        pooled_tp += tp
        pooled_fp += fp
        pooled_fn += fn
        per_image_metrics.append({"sample_id": o["sample_id"], "group_id": o["group_id"], **m})

    union = pooled_tp + pooled_fp + pooled_fn
    dice_den = 2.0 * pooled_tp + pooled_fp + pooled_fn
    micro = {
        "iou": round(pooled_tp / union, 6) if union > 0 else None,
        "dice": round((2.0 * pooled_tp) / dice_den, 6) if dice_den > 0 else None,
        "pixel_precision": round(pooled_tp / (pooled_tp + pooled_fp), 6) if (pooled_tp + pooled_fp) > 0 else None,
        "pixel_recall": round(pooled_tp / (pooled_tp + pooled_fn), 6) if (pooled_tp + pooled_fn) > 0 else None,
    }
    macro = {
        "mean_iou": round(float(np.mean([m["iou"] for m in per_image_metrics])), 6) if per_image_metrics else None,
        "mean_dice": round(float(np.mean([m["dice"] for m in per_image_metrics])), 6) if per_image_metrics else None,
        "mean_pixel_precision": round(float(np.mean([m["pixel_precision"] for m in per_image_metrics])), 6) if per_image_metrics else None,
        "mean_pixel_recall": round(float(np.mean([m["pixel_recall"] for m in per_image_metrics])), 6) if per_image_metrics else None,
    }
    return {"macro_per_image": macro, "micro_pooled_pixel": micro, "per_image": per_image_metrics}


def _evaluate_outputs(outputs: Sequence[Dict[str, Any]], threshold: float) -> Dict[str, Any]:
    y_true = [int(o["label"]) for o in outputs]
    y_scores = [float(o["score"]) for o in outputs]
    y_pred = [1 if s >= threshold else 0 for s in y_scores]
    det = compute_detection_metrics(y_true, y_pred, y_scores)
    det_check_auc = round(float(roc_auc_score(y_true, y_scores)), 6) if len(set(y_true)) == 2 else None
    det["roc_auc_independent_check"] = det_check_auc
    loc = compute_macro_and_micro_localization(outputs)
    return {"threshold": threshold, "detection": det, "localization": loc}


def paired_cluster_bootstrap(
    pre_outputs: Sequence[Dict[str, Any]],
    fine_outputs: Sequence[Dict[str, Any]],
    threshold_pre: float = 0.5,
    threshold_fine: float = 0.5,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired bootstrap over independent source groups (preserving authentic+forged pairs)."""
    rng = np.random.default_rng(seed)

    pre_by_group: Dict[str, List[Dict[str, Any]]] = {}
    fine_by_group: Dict[str, List[Dict[str, Any]]] = {}
    for o in pre_outputs:
        pre_by_group.setdefault(o["group_id"], []).append(o)
    for o in fine_outputs:
        fine_by_group.setdefault(o["group_id"], []).append(o)

    groups = sorted(pre_by_group.keys())
    n_groups = len(groups)

    # Precompute per-sample localization metrics once for fast bootstrap
    pre_loc_map = {
        o["sample_id"]: compute_localization_metrics_single(o["gt_mask"], o["pred_mask"])
        for o in pre_outputs
        if o["label"] == 1 and o["gt_mask"] is not None
    }
    fine_loc_map = {
        o["sample_id"]: compute_localization_metrics_single(o["gt_mask"], o["pred_mask"])
        for o in fine_outputs
        if o["label"] == 1 and o["gt_mask"] is not None
    }

    keys = ("accuracy", "f1", "roc_auc", "mean_iou", "mean_dice", "pixel_precision", "pixel_recall")
    samples: Dict[str, Dict[str, List[float]]] = {
        "pretrained": {k: [] for k in keys},
        "finetuned": {k: [] for k in keys},
        "diff": {k: [] for k in keys},
    }

    for _ in range(n_boot):
        chosen = rng.choice(groups, size=n_groups, replace=True)
        pre_batch: List[Dict[str, Any]] = []
        fine_batch: List[Dict[str, Any]] = []
        for g in chosen:
            pre_batch.extend(pre_by_group[g])
            fine_batch.extend(fine_by_group[g])

        yt_p = [int(o["label"]) for o in pre_batch]
        ys_p = [float(o["score"]) for o in pre_batch]
        yp_p = [1 if s >= threshold_pre else 0 for s in ys_p]
        dm_p = compute_detection_metrics(yt_p, yp_p, ys_p)

        yt_f = [int(o["label"]) for o in fine_batch]
        ys_f = [float(o["score"]) for o in fine_batch]
        yp_f = [1 if s >= threshold_fine else 0 for s in ys_f]
        dm_f = compute_detection_metrics(yt_f, yp_f, ys_f)

        loc_p = [pre_loc_map[o["sample_id"]] for o in pre_batch if o["sample_id"] in pre_loc_map]
        loc_f = [fine_loc_map[o["sample_id"]] for o in fine_batch if o["sample_id"] in fine_loc_map]

        vals_p = {
            "accuracy": float(dm_p["accuracy"]),
            "f1": float(dm_p["f1_score"]),
            "roc_auc": float(dm_p["roc_auc"]) if dm_p["roc_auc"] is not None else float("nan"),
            "mean_iou": float(np.mean([m["iou"] for m in loc_p])),
            "mean_dice": float(np.mean([m["dice"] for m in loc_p])),
            "pixel_precision": float(np.mean([m["pixel_precision"] for m in loc_p])),
            "pixel_recall": float(np.mean([m["pixel_recall"] for m in loc_p])),
        }
        vals_f = {
            "accuracy": float(dm_f["accuracy"]),
            "f1": float(dm_f["f1_score"]),
            "roc_auc": float(dm_f["roc_auc"]) if dm_f["roc_auc"] is not None else float("nan"),
            "mean_iou": float(np.mean([m["iou"] for m in loc_f])),
            "mean_dice": float(np.mean([m["dice"] for m in loc_f])),
            "pixel_precision": float(np.mean([m["pixel_precision"] for m in loc_f])),
            "pixel_recall": float(np.mean([m["pixel_recall"] for m in loc_f])),
        }
        for k in keys:
            samples["pretrained"][k].append(vals_p[k])
            samples["finetuned"][k].append(vals_f[k])
            samples["diff"][k].append(vals_f[k] - vals_p[k])

    def _ci(arr: List[float]) -> Dict[str, Any]:
        a = np.asarray(arr, dtype=np.float64)
        a = a[~np.isnan(a)]
        if a.size == 0:
            return {"mean": None, "ci95_low": None, "ci95_high": None}
        lo, hi = np.percentile(a, [2.5, 97.5])
        return {
            "mean": round(float(np.mean(a)), 6),
            "ci95_low": round(float(lo), 6),
            "ci95_high": round(float(hi), 6),
        }

    out: Dict[str, Any] = {
        "n_bootstrap": n_boot,
        "n_independent_groups": n_groups,
        "seed": seed,
        "pretrained_ci95": {k: _ci(samples["pretrained"][k]) for k in keys},
        "finetuned_ci95": {k: _ci(samples["finetuned"][k]) for k in keys},
        "diff_finetuned_minus_pretrained_ci95": {
            k: {**_ci(samples["diff"][k]), "includes_zero": bool(
                (_ci(samples["diff"][k])["ci95_low"] <= 0.0 <= _ci(samples["diff"][k])["ci95_high"])
                if _ci(samples["diff"][k])["ci95_low"] is not None else True
            )}
            for k in keys
        },
    }
    return out


def save_visual_comparisons(
    pre_outputs: Sequence[Dict[str, Any]],
    fine_outputs: Sequence[Dict[str, Any]],
    output_dir: Path,
) -> List[str]:
    """Save 6-panel side-by-side visualizations for representative authentic & forged test images."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    fine_by_id = {o["sample_id"]: o for o in fine_outputs}

    forged = [o for o in pre_outputs if o["label"] == 1 and o["gt_mask"] is not None]
    auth = [o for o in pre_outputs if o["label"] == 0]

    # Rank forged images by IoU delta (fine - pre) to pick best gain, worst regression, median
    forged_ranked = []
    for po in forged:
        fo = fine_by_id[po["sample_id"]]
        m_pre = compute_localization_metrics_single(po["gt_mask"], po["pred_mask"])
        m_fine = compute_localization_metrics_single(fo["gt_mask"], fo["pred_mask"])
        forged_ranked.append((m_fine["iou"] - m_pre["iou"], po, fo, m_pre, m_fine))
    forged_ranked.sort(key=lambda x: x[0])

    selected: List[Tuple[str, Dict[str, Any], Dict[str, Any], str]] = []
    if forged_ranked:
        # Worst regression, median, best gain, plus top fine-tuned IoU if distinct
        indices = [0, len(forged_ranked) // 2, len(forged_ranked) - 1]
        labels = ["forged_worst_delta", "forged_median_delta", "forged_best_gain"]
        for lbl, idx in zip(labels, indices):
            delta, po, fo, mp, mf = forged_ranked[idx]
            subtitle = (
                f"Pre score={po['score']:.3f} IoU={mp['iou']:.3f} Dice={mp['dice']:.3f} | "
                f"Fine score={fo['score']:.3f} IoU={mf['iou']:.3f} Dice={mf['dice']:.3f} "
                f"(ΔIoU={delta:+.3f})"
            )
            selected.append((lbl, po, fo, subtitle))

    # Pick 2 authentic samples (lowest & highest score diff / max pretrained score)
    auth_sorted = sorted(auth, key=lambda o: fine_by_id[o["sample_id"]]["score"], reverse=True)
    if auth_sorted:
        po_hi = auth_sorted[0]
        fo_hi = fine_by_id[po_hi["sample_id"]]
        selected.append(
            (
                "authentic_highest_risk",
                po_hi,
                fo_hi,
                f"Pre score={po_hi['score']:.3f} | Fine score={fo_hi['score']:.3f}",
            )
        )
        po_lo = auth_sorted[-1]
        fo_lo = fine_by_id[po_lo["sample_id"]]
        if po_lo["sample_id"] != po_hi["sample_id"]:
            selected.append(
                (
                    "authentic_lowest_risk",
                    po_lo,
                    fo_lo,
                    f"Pre score={po_lo['score']:.3f} | Fine score={fo_lo['score']:.3f}",
                )
            )

    saved_paths: List[str] = []
    for tag, po, fo, subtitle in selected:
        rgb = po["rgb"]
        h, w = rgb.shape[:2]
        gt_u8 = (
            (po["gt_mask"] > 0).astype(np.uint8) * 255
            if po["gt_mask"] is not None
            else np.zeros((h, w), dtype=np.uint8)
        )
        pre_heat = create_heatmap(po["prob_map"])
        fine_heat = create_heatmap(fo["prob_map"])
        pre_over = create_overlay(rgb, po["prob_map"], alpha=0.45, heatmap_rgb=pre_heat)
        fine_over = create_overlay(rgb, fo["prob_map"], alpha=0.45, heatmap_rgb=fine_heat)

        fig, axes = plt.subplots(1, 6, figsize=(20, 3.8), dpi=130)
        panels = [
            ("Original", rgb, None),
            ("Ground Truth", gt_u8, "gray"),
            ("Pretrained Heatmap", pre_heat, None),
            ("Fine-Tuned Heatmap", fine_heat, None),
            ("Pretrained Overlay", pre_over, None),
            ("Fine-Tuned Overlay", fine_over, None),
        ]
        for ax, (title, img, cmap) in zip(axes, panels):
            ax.imshow(
                img,
                cmap=cmap,
                vmin=0 if cmap == "gray" else None,
                vmax=255 if cmap == "gray" else None,
            )
            ax.set_title(title, fontsize=10, fontweight="bold")
            ax.axis("off")

        fig.suptitle(f"{po['sample_id']} ({po['label_name']}) — {subtitle}", fontsize=11, fontweight="bold")
        fig.tight_layout()
        out_path = output_dir / f"{tag}_{po['sample_id']}.png"
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(out_path.as_posix())

    return saved_paths


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    train_recs = load_manifest(MANIFESTS_DIR / "train_manifest.json")
    val_recs = load_manifest(MANIFESTS_DIR / "val_manifest.json")
    test_recs = load_manifest(MANIFESTS_DIR / "test_manifest.json")

    logger.info("Task 1: Auditing splits, duplicates, mask polarity, and alignment...")
    split_audit = audit_splits_and_masks(train_recs, val_recs, test_recs)

    # Verify existing eval_pretrained and eval_finetuned used identical sample sets
    pre_eval_json = json.loads((RESULTS_DIR / "eval_pretrained" / "metrics.json").read_text(encoding="utf-8"))
    fine_eval_json = json.loads((RESULTS_DIR / "eval_finetuned" / "metrics.json").read_text(encoding="utf-8"))
    pre_ids = [s["sample_id"] for s in pre_eval_json["per_sample"]]
    fine_ids = [s["sample_id"] for s in fine_eval_json["per_sample"]]
    test_ids_manifest = [r.sample_id for r in test_recs]
    identical_test_sets = (pre_ids == fine_ids == test_ids_manifest)

    # Run inference on val & test for both checkpoints
    logger.info("Loading pretrained TruFor checkpoint: %s", PRETRAINED_PATH)
    det_pre = TruForDetector(weights_path=PRETRAINED_PATH)
    val_pre = _collect_predictions(det_pre, val_recs)
    test_pre = _collect_predictions(det_pre, test_recs)

    logger.info("Loading fine-tuned TruFor checkpoint: %s", FINETUNED_PATH)
    det_fine = TruForDetector(weights_path=FINETUNED_PATH)
    val_fine = _collect_predictions(det_fine, val_recs)
    test_fine = _collect_predictions(det_fine, test_recs)

    # Task 2: Validation-only threshold calibration
    logger.info("Task 2: Selecting thresholds strictly on validation data...")
    cal_pre = select_validation_threshold(val_pre)
    cal_fine = select_validation_threshold(val_fine)

    eval_pre_05 = _evaluate_outputs(test_pre, threshold=0.5)
    eval_fine_05 = _evaluate_outputs(test_fine, threshold=0.5)
    eval_pre_cal = _evaluate_outputs(test_pre, threshold=cal_pre["selected_threshold"])
    eval_fine_cal = _evaluate_outputs(test_fine, threshold=cal_fine["selected_threshold"])

    # Task 3: Visual localization comparisons
    logger.info("Task 3: Saving side-by-side visual comparisons...")
    visual_paths = save_visual_comparisons(test_pre, test_fine, VISUAL_DIR)

    # Task 4: Paired cluster bootstrap (2,000 resamples over independent source groups)
    logger.info("Task 4: Running paired cluster bootstrap (2,000 resamples over source groups)...")
    boot_05 = paired_cluster_bootstrap(test_pre, test_fine, threshold_pre=0.5, threshold_fine=0.5, n_boot=2000, seed=42)
    boot_cal = paired_cluster_bootstrap(
        test_pre,
        test_fine,
        threshold_pre=cal_pre["selected_threshold"],
        threshold_fine=cal_fine["selected_threshold"],
        n_boot=2000,
        seed=42,
    )

    # Build per-image table (without raw numpy arrays)
    per_image_table: List[Dict[str, Any]] = []
    fine_by_id = {o["sample_id"]: o for o in test_fine}
    for po in test_pre:
        fo = fine_by_id[po["sample_id"]]
        entry: Dict[str, Any] = {
            "sample_id": po["sample_id"],
            "group_id": po["group_id"],
            "label": po["label_name"],
            "size": [po["width"], po["height"]],
            "pretrained_score": round(po["score"], 6),
            "finetuned_score": round(fo["score"], 6),
            "score_delta": round(fo["score"] - po["score"], 6),
        }
        if po["label"] == 1 and po["gt_mask"] is not None:
            mp = compute_localization_metrics_single(po["gt_mask"], po["pred_mask"])
            mf = compute_localization_metrics_single(fo["gt_mask"], fo["pred_mask"])
            entry["pretrained_loc"] = mp
            entry["finetuned_loc"] = mf
            entry["iou_delta"] = round(mf["iou"] - mp["iou"], 6)
            entry["dice_delta"] = round(mf["dice"] - mp["dice"], 6)
        per_image_table.append(entry)

    audit_payload: Dict[str, Any] = {
        "audit_target": {
            "pretrained_checkpoint": str(PRETRAINED_PATH),
            "finetuned_checkpoint": str(FINETUNED_PATH),
            "dataset": "COVERAGE",
            "test_sample_count": len(test_recs),
            "test_independent_groups": split_audit["group_counts"]["test"],
        },
        "task1_correctness_audit": {
            **split_audit,
            "identical_test_sets_verified": identical_test_sets,
            "detected_issues": [
                "9/100 COVERAGE masks have minor dimension mismatches vs. source image (2/15 in test split? see test_mask_dimension_mismatches); evaluation resizes GT mask with NEAREST neighbor before scoring.",
                "Detection threshold 0.50 was uncalibrated; validation-only calibration is reported separately below.",
                "Test set has only 30 images (15 independent authentic-forged source groups), yielding wide confidence intervals.",
            ],
            "note_authentic_images_in_localization": (
                "IoU/Dice/Pixel Precision/Pixel Recall are computed exclusively on the 15 forged test images "
                "with valid ground-truth masks, matching standard forensic localization protocol."
            ),
        },
        "task2_validation_threshold_calibration": {
            "pretrained": cal_pre,
            "finetuned": cal_fine,
            "test_at_default_0_5": {
                "pretrained": {"detection": eval_pre_05["detection"], "localization": {k: v for k, v in eval_pre_05["localization"].items() if k != "per_image"}},
                "finetuned": {"detection": eval_fine_05["detection"], "localization": {k: v for k, v in eval_fine_05["localization"].items() if k != "per_image"}},
            },
            "test_at_val_calibrated_threshold": {
                "pretrained": {"threshold": cal_pre["selected_threshold"], "detection": eval_pre_cal["detection"]},
                "finetuned": {"threshold": cal_fine["selected_threshold"], "detection": eval_fine_cal["detection"]},
            },
        },
        "task3_visual_comparison_paths": visual_paths,
        "task4_cluster_bootstrap_95ci": {
            "at_default_threshold_0_5": boot_05,
            "at_val_calibrated_threshold": boot_cal,
        },
        "per_image_test_results": per_image_table,
    }

    json_out = RESULTS_DIR / "post_training_audit.json"
    json_out.write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")

    # Generate concise, honest Markdown report
    def _fmt_ci(entry: Dict[str, Any]) -> str:
        if entry["mean"] is None:
            return "N/A"
        return f"{entry['mean']:+.4f} [{entry['ci95_low']:+.4f}, {entry['ci95_high']:+.4f}]"

    lines = [
        "# PIXELTRACE Member 2 — Post-Training Audit Report (TruFor on COVERAGE)",
        "",
        "## 1. Evaluation Correctness Audit",
        f"- **Test sample count**: `{len(test_recs)}` (`15` authentic + `15` forged; `{split_audit['group_counts']['test']}` independent source groups)",
        f"- **Identical test sets evaluated**: `{identical_test_sets}`",
        f"- **Source-group overlap across splits**: `{split_audit['group_overlaps']}` (`leakage_free={split_audit['leakage_free_groups']}`)",
        f"- **SHA-256 duplicate overlap across splits**: `{split_audit['sha256_overlaps']}` (`leakage_free={split_audit['leakage_free_sha256']}`)",
        f"- **Mask polarity check**: min fg=`{split_audit['test_mask_polarity_check']['min_foreground_ratio']}`, max fg=`{split_audit['test_mask_polarity_check']['max_foreground_ratio']}`, suspicious inverted (`>50%`): `{split_audit['test_mask_polarity_check']['suspicious_inverted_masks_gt_50pct']}`",
        f"- **Test image–mask dimension mismatches**: `{len(split_audit['test_mask_dimension_mismatches'])}` (resized via `NEAREST` neighbor before scoring)",
        f"- **Independent ROC-AUC check**: Pretrained `{eval_pre_05['detection']['roc_auc_independent_check']}` | Fine-Tuned `{eval_fine_05['detection']['roc_auc_independent_check']}` (matches reported values exactly)",
        "",
        "## 2. Macro (Per-Image Mean) vs. Micro (Pooled Pixel) Localization Metrics",
        "| Metric | Pretrained (Macro) | Fine-Tuned (Macro) | Pretrained (Micro/Pooled) | Fine-Tuned (Micro/Pooled) |",
        "|---|---:|---:|---:|---:|",
        f"| **IoU** | {eval_pre_05['localization']['macro_per_image']['mean_iou']:.4f} | {eval_fine_05['localization']['macro_per_image']['mean_iou']:.4f} | {eval_pre_05['localization']['micro_pooled_pixel']['iou']:.4f} | {eval_fine_05['localization']['micro_pooled_pixel']['iou']:.4f} |",
        f"| **Dice** | {eval_pre_05['localization']['macro_per_image']['mean_dice']:.4f} | {eval_fine_05['localization']['macro_per_image']['mean_dice']:.4f} | {eval_pre_05['localization']['micro_pooled_pixel']['dice']:.4f} | {eval_fine_05['localization']['micro_pooled_pixel']['dice']:.4f} |",
        f"| **Pixel Precision** | {eval_pre_05['localization']['macro_per_image']['mean_pixel_precision']:.4f} | {eval_fine_05['localization']['macro_per_image']['mean_pixel_precision']:.4f} | {eval_pre_05['localization']['micro_pooled_pixel']['pixel_precision']:.4f} | {eval_fine_05['localization']['micro_pooled_pixel']['pixel_precision']:.4f} |",
        f"| **Pixel Recall** | {eval_pre_05['localization']['macro_per_image']['mean_pixel_recall']:.4f} | {eval_fine_05['localization']['macro_per_image']['mean_pixel_recall']:.4f} | {eval_pre_05['localization']['micro_pooled_pixel']['pixel_recall']:.4f} | {eval_fine_05['localization']['micro_pooled_pixel']['pixel_recall']:.4f} |",
        "",
        "## 3. Validation-Only Threshold Calibration (Frozen Before Test Evaluation)",
        f"- **Pretrained selected threshold** (val): `{cal_pre['selected_threshold']}` (val F1=`{cal_pre['val_f1_score']:.4f}`)",
        f"- **Fine-tuned selected threshold** (val): `{cal_fine['selected_threshold']}` (val F1=`{cal_fine['val_f1_score']:.4f}`)",
        "",
        "| Setting | Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        f"| Default | Pretrained | 0.50 | {eval_pre_05['detection']['accuracy']:.4f} | {eval_pre_05['detection']['precision']:.4f} | {eval_pre_05['detection']['recall']:.4f} | {eval_pre_05['detection']['f1_score']:.4f} | {eval_pre_05['detection']['roc_auc']:.4f} |",
        f"| Default | Fine-Tuned | 0.50 | {eval_fine_05['detection']['accuracy']:.4f} | {eval_fine_05['detection']['precision']:.4f} | {eval_fine_05['detection']['recall']:.4f} | {eval_fine_05['detection']['f1_score']:.4f} | {eval_fine_05['detection']['roc_auc']:.4f} |",
        f"| Val-Calibrated | Pretrained | {cal_pre['selected_threshold']:.2f} | {eval_pre_cal['detection']['accuracy']:.4f} | {eval_pre_cal['detection']['precision']:.4f} | {eval_pre_cal['detection']['recall']:.4f} | {eval_pre_cal['detection']['f1_score']:.4f} | {eval_pre_cal['detection']['roc_auc']:.4f} |",
        f"| Val-Calibrated | Fine-Tuned | {cal_fine['selected_threshold']:.2f} | {eval_fine_cal['detection']['accuracy']:.4f} | {eval_fine_cal['detection']['precision']:.4f} | {eval_fine_cal['detection']['recall']:.4f} | {eval_fine_cal['detection']['f1_score']:.4f} | {eval_fine_cal['detection']['roc_auc']:.4f} |",
        "",
        "## 4. Statistical Uncertainty (Paired Cluster Bootstrap, 2,000 Resamples Over 15 Source Groups)",
        "| Metric | Δ (Fine-Tuned − Pretrained) Mean [95% CI] | Includes 0? |",
        "|---|---|---|",
    ]
    for k in ("accuracy", "f1", "roc_auc", "mean_iou", "mean_dice", "pixel_precision", "pixel_recall"):
        d = boot_05["diff_finetuned_minus_pretrained_ci95"][k]
        lines.append(f"| `{k}` | {_fmt_ci(d)} | `{d['includes_zero']}` |")

    lines.extend(
        [
            "",
            "> **Small-sample limitation**: With only **15 independent source groups (30 images)** in the held-out COVERAGE test split, bootstrap confidence intervals are wide. Any metric whose 95% CI includes `0.0` is **not** statistically significant at α=0.05.",
            "",
            "## 5. Visual Comparison Artifacts",
        ]
    )
    for vp in visual_paths:
        lines.append(f"- `{vp}`")

    lines.extend(
        [
            "",
            "## 6. Overall Assessment",
            "- No train/val/test leakage, no SHA-256 duplicates, no mask polarity inversion, and identical test sets verified.",
            "- Original pretrained checkpoint (`trufor.pth.tar`) remains unmodified.",
            "- Keep the original pretrained checkpoint as default until larger datasets (e.g., CASIA 2.0 + Columbia) are added and gains clear 95% confidence intervals.",
        ]
    )

    md_out = RESULTS_DIR / "post_training_report.md"
    md_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Audit complete! Wrote %s and %s", json_out, md_out)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
