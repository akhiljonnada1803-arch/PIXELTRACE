"""Automated detection & localization evaluation module for PIXELTRACE Member 2.

Computes:
- Detection metrics: Accuracy, Precision, Recall, F1-score, ROC-AUC (if both classes present), Confusion Matrix
- Localization metrics: IoU (Jaccard), Dice coefficient, Pixel Precision, Pixel Recall

Generates:
- metrics.json
- evaluation_report.txt
- confusion_matrix.png
- score_distribution.png
- sample localization visualization panels under `results/samples/`
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .dataset import DatasetRecord, discover_dataset, load_manifest
from .inference import TruForDetector, get_detector
from .preprocessing import align_map_to_size, load_and_validate_image, load_ground_truth_mask
from .visualization import (
    save_confusion_matrix_plot,
    save_localization_panel,
    save_score_distribution_plot,
)

logger = logging.getLogger(__name__)


def compute_binary_confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int]) -> np.ndarray:
    """Return 2x2 confusion matrix [[TN, FP], [FN, TP]]."""
    tn = fp = fn = tp = 0
    for yt, yp in zip(y_true, y_pred):
        if yt == 0 and yp == 0:
            tn += 1
        elif yt == 0 and yp == 1:
            fp += 1
        elif yt == 1 and yp == 0:
            fn += 1
        elif yt == 1 and yp == 1:
            tp += 1
    return np.array([[tn, fp], [fn, tp]], dtype=np.int64)


def compute_detection_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_scores: Optional[Sequence[float]] = None,
) -> Dict[str, object]:
    """Compute image-level binary classification metrics."""
    cm = compute_binary_confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    total = tn + fp + fn + tp

    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    roc_auc: Optional[float] = None
    if y_scores is not None and len(set(y_true)) == 2:
        try:
            from sklearn.metrics import roc_auc_score

            roc_auc = round(float(roc_auc_score(y_true, y_scores)), 6)
        except Exception:
            roc_auc = None

    return {
        "num_samples": total,
        "accuracy": round(accuracy, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1_score": round(f1, 6),
        "roc_auc": roc_auc,
        "confusion_matrix": cm.tolist(),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def compute_localization_metrics_single(
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
) -> Dict[str, float]:
    """Compute pixel-level IoU, Dice, precision, and recall for one binary mask pair."""
    gt = (np.asarray(gt_mask) > 0).astype(np.uint8)
    pr = (np.asarray(pred_mask) > 0).astype(np.uint8)
    if gt.shape != pr.shape:
        raise ValueError(f"Mask shape mismatch: gt={gt.shape}, pred={pr.shape}")

    tp = float(np.logical_and(gt == 1, pr == 1).sum())
    fp = float(np.logical_and(gt == 0, pr == 1).sum())
    fn = float(np.logical_and(gt == 1, pr == 0).sum())

    union = tp + fp + fn
    denom_dice = 2.0 * tp + fp + fn

    if union == 0.0:
        # Both empty -> perfect agreement on authentic region
        return {"iou": 1.0, "dice": 1.0, "pixel_precision": 1.0, "pixel_recall": 1.0}

    iou = tp / union if union > 0 else 0.0
    dice = (2.0 * tp) / denom_dice if denom_dice > 0 else 0.0
    pixel_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    pixel_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return {
        "iou": round(iou, 6),
        "dice": round(dice, 6),
        "pixel_precision": round(pixel_precision, 6),
        "pixel_recall": round(pixel_recall, 6),
    }


def evaluate_records(
    records: Sequence[DatasetRecord],
    results_dir: Path,
    detector: Optional[TruForDetector] = None,
    threshold: float = 0.5,
    mask_threshold: float = 0.5,
    max_samples: Optional[int] = None,
    max_visualizations: int = 8,
    split_filter: Optional[str] = None,
    dataset_note: Optional[str] = None,
) -> Dict[str, object]:
    """Run model evaluation on a sequence of DatasetRecord items and save reports."""
    if split_filter:
        records = [r for r in records if r.split == split_filter]
    if max_samples is not None:
        records = list(records)[:max_samples]

    if not records:
        raise ValueError("No dataset records available for evaluation.")

    det = detector or get_detector()
    if not det.is_available():
        raise RuntimeError(
            "Manipulation detector weights are not available. "
            "Cannot run evaluation without pretrained weights."
        )

    results_dir = Path(results_dir)
    samples_dir = results_dir / "samples"
    results_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    y_true: List[int] = []
    y_pred: List[int] = []
    y_scores: List[float] = []
    auth_scores: List[float] = []
    tamp_scores: List[float] = []
    loc_metrics_list: List[Dict[str, float]] = []
    per_sample: List[Dict[str, object]] = []
    failures: List[Dict[str, str]] = []
    vis_count = 0

    for rec in records:
        try:
            loaded = load_and_validate_image(rec.image_path)
            raw_out = det.run_raw(loaded)
        except Exception as exc:
            logger.warning("Evaluation skipped %s due to error: %s", rec.sample_id, exc)
            failures.append({"sample_id": rec.sample_id, "error": str(exc)})
            continue

        score = float(raw_out["score"])
        pred_label = 1 if score >= threshold else 0
        y_true.append(rec.label)
        y_pred.append(pred_label)
        y_scores.append(score)

        if rec.label == 0:
            auth_scores.append(score)
        else:
            tamp_scores.append(score)

        sample_entry: Dict[str, object] = {
            "sample_id": rec.sample_id,
            "image_path": rec.image_path,
            "true_label": rec.label_name,
            "predicted_label": "manipulated" if pred_label == 1 else "authentic",
            "confidence": round(score, 6),
            "processing_time_ms": int(raw_out["processing_time_ms"]),
        }

        prob_map = raw_out.get("prob_map")
        gt_mask = None
        if prob_map is not None and rec.mask_path:
            try:
                gt_mask = load_ground_truth_mask(
                    rec.mask_path,
                    target_width=loaded.original_width,
                    target_height=loaded.original_height,
                )
                aligned_prob = align_map_to_size(
                    prob_map,
                    target_width=loaded.original_width,
                    target_height=loaded.original_height,
                )
                pred_mask = (aligned_prob >= mask_threshold).astype(np.uint8)
                lm = compute_localization_metrics_single(gt_mask, pred_mask)
                loc_metrics_list.append(lm)
                sample_entry["localization_metrics"] = lm
            except Exception as exc:
                logger.warning("Could not score mask for %s: %s", rec.sample_id, exc)

        if prob_map is not None and vis_count < max_visualizations:
            aligned_prob = align_map_to_size(
                prob_map,
                target_width=loaded.original_width,
                target_height=loaded.original_height,
            )
            save_localization_panel(
                original_rgb=loaded.to_numpy(),
                prob_map=aligned_prob,
                gt_mask=gt_mask,
                threshold=mask_threshold,
                title=rec.sample_id,
                prediction_label=sample_entry["predicted_label"],  # type: ignore[arg-type]
                confidence=score,
                output_path=samples_dir / f"{rec.sample_id}_panel.png",
            )
            vis_count += 1

        per_sample.append(sample_entry)

    detection_summary = compute_detection_metrics(y_true, y_pred, y_scores)

    localization_summary: Dict[str, object]
    if loc_metrics_list:
        localization_summary = {
            "num_masks_evaluated": len(loc_metrics_list),
            "mean_iou": round(float(np.mean([m["iou"] for m in loc_metrics_list])), 6),
            "mean_dice": round(float(np.mean([m["dice"] for m in loc_metrics_list])), 6),
            "mean_pixel_precision": round(float(np.mean([m["pixel_precision"] for m in loc_metrics_list])), 6),
            "mean_pixel_recall": round(float(np.mean([m["pixel_recall"] for m in loc_metrics_list])), 6),
        }
    else:
        localization_summary = {
            "num_masks_evaluated": 0,
            "mean_iou": None,
            "mean_dice": None,
            "mean_pixel_precision": None,
            "mean_pixel_recall": None,
        }

    # Plots
    cm_arr = np.array(detection_summary["confusion_matrix"], dtype=np.int64)
    cm_path = save_confusion_matrix_plot(cm_arr, results_dir / "confusion_matrix.png")
    dist_path = save_score_distribution_plot(
        auth_scores, tamp_scores, results_dir / "score_distribution.png", threshold=threshold
    )

    metrics_payload: Dict[str, object] = {
        "model_name": det.model_name,
        "model_version": det.model_version,
        "device": det.device_name,
        "decision_threshold": threshold,
        "mask_threshold": mask_threshold,
        "split_filter": split_filter,
        "dataset_note": dataset_note or "Evaluated on user-provided dataset directory/manifest.",
        "detection_metrics": detection_summary,
        "localization_metrics": localization_summary,
        "num_failed": len(failures),
        "failures": failures,
        "artifacts": {
            "confusion_matrix": str(cm_path),
            "score_distribution": str(dist_path),
            "sample_panels_dir": str(samples_dir),
        },
        "per_sample": per_sample,
    }

    metrics_path = results_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    report_lines = [
        "============================================================",
        "PIXELTRACE — Member 2 Manipulation Detection Evaluation Report",
        "============================================================",
        f"Model:              {det.model_name} ({det.model_version})",
        f"Device:             {det.device_name}",
        f"Dataset Note:       {metrics_payload['dataset_note']}",
        f"Split Filter:       {split_filter or 'all'}",
        f"Decision Threshold: {threshold}",
        f"Mask Threshold:     {mask_threshold}",
        f"Evaluated Samples:  {detection_summary['num_samples']} (Failed: {len(failures)})",
        "",
        "--- Image-Level Detection Metrics ---",
        f"Accuracy:           {detection_summary['accuracy']:.4f}",
        f"Precision:          {detection_summary['precision']:.4f}",
        f"Recall:             {detection_summary['recall']:.4f}",
        f"F1-Score:           {detection_summary['f1_score']:.4f}",
        f"ROC-AUC:            {detection_summary['roc_auc']}",
        f"Confusion Matrix:   TN={detection_summary['tn']}  FP={detection_summary['fp']}  "
        f"FN={detection_summary['fn']}  TP={detection_summary['tp']}",
        "",
        "--- Pixel-Level Localization Metrics ---",
        f"Masks Evaluated:    {localization_summary['num_masks_evaluated']}",
    ]
    if localization_summary["num_masks_evaluated"]:
        report_lines.extend(
            [
                f"Mean IoU:           {localization_summary['mean_iou']:.4f}",
                f"Mean Dice:          {localization_summary['mean_dice']:.4f}",
                f"Mean Pixel Prec.:   {localization_summary['mean_pixel_precision']:.4f}",
                f"Mean Pixel Recall:  {localization_summary['mean_pixel_recall']:.4f}",
            ]
        )
    else:
        report_lines.append("No ground-truth masks were provided; localization metrics unavailable.")

    report_lines.extend(
        [
            "",
            "--- Generated Artifacts ---",
            f"Metrics JSON:       {metrics_path}",
            f"Confusion Matrix:   {cm_path}",
            f"Score Distribution: {dist_path}",
            f"Sample Panels:      {samples_dir} ({vis_count} saved)",
            "============================================================",
        ]
    )

    report_path = results_dir / "evaluation_report.txt"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PIXELTRACE Member 2 manipulation detector.")
    parser.add_argument("--dataset-dir", type=Path, help="Path to dataset directory (CASIA2, COVERAGE, Columbia, or generic).")
    parser.add_argument("--manifest", type=Path, help="Path to pre-generated dataset JSON manifest.")
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    parser.add_argument("--split", type=str, default=None, choices=["train", "val", "test"])
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-visualizations", type=int, default=8)
    parser.add_argument("--note", type=str, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if args.manifest:
        records = load_manifest(args.manifest)
    elif args.dataset_dir:
        records = discover_dataset(args.dataset_dir)
    else:
        parser.error("Provide either --dataset-dir or --manifest.")
        return

    payload = evaluate_records(
        records=records,
        results_dir=args.results_dir,
        threshold=args.threshold,
        mask_threshold=args.mask_threshold,
        max_samples=args.max_samples,
        max_visualizations=args.max_visualizations,
        split_filter=args.split,
        dataset_note=args.note,
    )
    print(json.dumps(payload["detection_metrics"], indent=2))
    print(json.dumps(payload["localization_metrics"], indent=2))


if __name__ == "__main__":
    main()
