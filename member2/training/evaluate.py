"""Evaluate and compare Pretrained vs Fine-Tuned TruFor on the exact same held-out test set."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Optional

MEMBER2_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MEMBER2_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from member2.src.dataset import load_manifest
from member2.src.evaluation import evaluate_records
from member2.src.inference import TruForDetector

logger = logging.getLogger(__name__)


def _diff_metrics(base: Dict[str, Any], fine: Dict[str, Any]) -> Dict[str, Optional[float]]:
    keys = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "mean_iou",
        "mean_dice",
        "mean_pixel_precision",
        "mean_pixel_recall",
    ]
    out: Dict[str, Optional[float]] = {}
    for k in keys:
        bv = base.get(k)
        fv = fine.get(k)
        if bv is not None and fv is not None:
            out[k] = round(float(fv) - float(bv), 6)
        else:
            out[k] = None
    return out


def compare_checkpoints(
    test_manifest: Path,
    pretrained_weights: Path,
    finetuned_checkpoint: Path,
    results_dir: Path,
    threshold: float = 0.5,
    mask_threshold: float = 0.5,
    max_samples: Optional[int] = None,
    dataset_note: Optional[str] = None,
) -> Dict[str, Any]:
    """Run identical held-out evaluation on both checkpoints and write training_comparison.json."""
    records = load_manifest(test_manifest)
    if max_samples is not None:
        records = records[:max_samples]
    if not records:
        raise ValueError(f"No records found in test manifest: {test_manifest}")

    results_dir = Path(results_dir)
    pretrained_dir = results_dir / "eval_pretrained"
    finetuned_dir = results_dir / "eval_finetuned"

    note = dataset_note or f"Evaluated on held-out test manifest: {test_manifest}"

    det_pre = TruForDetector(weights_path=pretrained_weights)
    res_pre = evaluate_records(
        records=records,
        results_dir=pretrained_dir,
        detector=det_pre,
        threshold=threshold,
        mask_threshold=mask_threshold,
        dataset_note=note,
    )

    det_fine = TruForDetector(weights_path=finetuned_checkpoint)
    res_fine = evaluate_records(
        records=records,
        results_dir=finetuned_dir,
        detector=det_fine,
        threshold=threshold,
        mask_threshold=mask_threshold,
        dataset_note=note,
    )

    det_diff = _diff_metrics(res_pre["detection_metrics"], res_fine["detection_metrics"])  # type: ignore[arg-type]
    loc_diff = _diff_metrics(res_pre["localization_metrics"], res_fine["localization_metrics"])  # type: ignore[arg-type]

    comparison: Dict[str, Any] = {
        "dataset_note": note,
        "test_manifest": str(test_manifest),
        "test_sample_count": len(records),
        "dataset_composition": dict(Counter(r.dataset_name for r in records)),
        "class_distribution": dict(Counter(r.label_name for r in records)),
        "pretrained_checkpoint": str(pretrained_weights),
        "finetuned_checkpoint": str(finetuned_checkpoint),
        "pretrained_metrics": {
            "detection": res_pre["detection_metrics"],
            "localization": res_pre["localization_metrics"],
        },
        "finetuned_metrics": {
            "detection": res_fine["detection_metrics"],
            "localization": res_fine["localization_metrics"],
        },
        "absolute_differences_finetuned_minus_pretrained": {
            "detection": {k: v for k, v in det_diff.items() if k in {"accuracy", "precision", "recall", "f1_score", "roc_auc"}},
            "localization": {k: v for k, v in loc_diff.items() if k in {"mean_iou", "mean_dice", "mean_pixel_precision", "mean_pixel_recall"}},
        },
    }

    out_path = results_dir / "training_comparison.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare pretrained vs fine-tuned TruFor checkpoint.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=MEMBER2_ROOT / "model" / "checkpoints" / "best_model.pth",
        help="Path to fine-tuned checkpoint (.pth).",
    )
    parser.add_argument(
        "--pretrained",
        type=Path,
        default=MEMBER2_ROOT / "model" / "weights" / "trufor.pth.tar",
        help="Path to original official pretrained TruFor checkpoint.",
    )
    parser.add_argument(
        "--test-manifest",
        type=Path,
        default=MEMBER2_ROOT / "datasets" / "manifests" / "test_manifest.json",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=MEMBER2_ROOT / "results",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--note", type=str, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    comparison = compare_checkpoints(
        test_manifest=args.test_manifest,
        pretrained_weights=args.pretrained,
        finetuned_checkpoint=args.checkpoint,
        results_dir=args.results_dir,
        threshold=args.threshold,
        mask_threshold=args.mask_threshold,
        max_samples=args.max_samples,
        dataset_note=args.note,
    )
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
