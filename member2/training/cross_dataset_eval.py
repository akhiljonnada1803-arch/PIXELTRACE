"""Cross-dataset generalization evaluation for PIXELTRACE Member 2 (CASIA 2.0 & Columbia).

Evaluates:
- Original pretrained TruFor (`member2/model/weights/trufor.pth.tar`)
- COVERAGE fine-tuned TruFor (`member2/model/checkpoints/best_model.pth`)

Without retraining or fine-tuning on external datasets, and using frozen thresholds
calibrated strictly on COVERAGE validation data (`post_training_audit.json`) alongside
the default `0.50` threshold.

Generates:
- Dataset-specific manifests under `member2/datasets/manifests/<dataset>_*.json`
- Per-dataset ROC curves, PR curves, confusion matrices, and 6-panel localization figures
- `member2/results/cross_dataset_report.json`
- `member2/results/cross_dataset_report.md`

Never auto-downloads datasets, bypasses access restrictions, or fabricates masks/metrics.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve

MEMBER2_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MEMBER2_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from member2.src.dataset import DatasetRecord, discover_dataset, save_manifest
from member2.src.inference import TruForDetector
from member2.src.visualization import save_confusion_matrix_plot
from member2.training.audit import (
    _collect_predictions,
    _evaluate_outputs,
    paired_cluster_bootstrap,
    save_visual_comparisons,
)
from member2.training.prepare_dataset import (
    _audit_records,
    _count_invalid_images,
    group_stratified_split,
    verify_no_group_leakage,
)

logger = logging.getLogger(__name__)

DEFAULT_PRETRAINED = MEMBER2_ROOT / "model" / "weights" / "trufor.pth.tar"
DEFAULT_FINETUNED = MEMBER2_ROOT / "model" / "checkpoints" / "best_model.pth"
DEFAULT_AUDIT_JSON = MEMBER2_ROOT / "results" / "post_training_audit.json"
DEFAULT_DATASETS_ROOT = MEMBER2_ROOT / "datasets"
DEFAULT_RESULTS_DIR = MEMBER2_ROOT / "results"

# Verified metadata & manual acquisition details for external benchmarks
EXTERNAL_DATASET_SPECS: Dict[str, Dict[str, Any]] = {
    "casia2": {
        "display_name": "CASIA 2.0",
        "candidate_dirs": ["CASIA2", "casia2", "CASIA_v2"],
        "expected_layout": "Au/, Tp/, Gt/ (or CASIA 2 Groundtruth/)",
        "official_source": "http://forensics.idealtest.org/",
        "mask_source": "https://github.com/SunnyHaze/CASIA2.0-Corrected-Groundtruth",
        "alt_mask_source": "https://github.com/namtpham/casia2groundtruth",
        "mirror": "https://www.kaggle.com/datasets/divg07/casia-20-image-tampering-dataset",
        "access_requirements": "Manual download (official portal often offline; Kaggle requires account login)",
        "license": "Academic / non-commercial research only",
        "annotation_type": "Pixel-level binary masks (community-reconstructed; original CASIA 2.0 omitted masks)",
        "image_formats": ["JPEG", "BMP", "TIFF"],
        "manipulation_types": ["splicing", "copy-move"],
        "domain_shift_notes": [
            "CASIA 2.0 contains predominantly JPEG-compressed splicing and copy-move edits, whereas COVERAGE is uncompressed TIFF copy-move with similar-but-genuine objects (SGOs).",
            "Community mask versions differ in alignment/rotation fixes; prefer SunnyHaze/CASIA2.0-Corrected-Groundtruth.",
        ],
    },
    "columbia": {
        "display_name": "Columbia Uncompressed Image Splicing Dataset",
        "candidate_dirs": ["Columbia", "columbia", "columbia_splicing"],
        "expected_layout": "4cam_auth/, 4cam_splc/, edgemask/",
        "official_source": "https://www.ee.columbia.edu/ln/dvmm/downloads/authsplcuncmp/",
        "mask_source": "Included in official release (`edgemask/`)",
        "access_requirements": "Manual browser download (automated HTTP request returned 403 Forbidden)",
        "license": "Non-commercial academic research only; no redistribution; citation required (Hsu & Chang, ICME 2006)",
        "annotation_type": "Pixel-level splicing boundary/region masks (`edgemask/`)",
        "image_formats": ["TIFF (uncompressed, .bz2 archives)"],
        "manipulation_types": ["splicing"],
        "domain_shift_notes": [
            "Columbia consists of uncompressed cross-camera splicing from 4 cameras (different sensor noise/demosaicing cues than COVERAGE copy-move).",
            "No copy-move manipulations are included; evaluates splicing generalization from copy-move fine-tuning.",
        ],
    },
}


def load_frozen_thresholds(audit_json_path: Path = DEFAULT_AUDIT_JSON) -> Dict[str, float]:
    """Load frozen validation-calibrated thresholds from the COVERAGE post-training audit."""
    if not audit_json_path.is_file():
        return {"pretrained": 0.5, "finetuned": 0.5}
    data = json.loads(audit_json_path.read_text(encoding="utf-8"))
    cal = data.get("task2_validation_threshold_calibration", {})
    return {
        "pretrained": float(cal.get("pretrained", {}).get("selected_threshold", 0.5)),
        "finetuned": float(cal.get("finetuned", {}).get("selected_threshold", 0.5)),
    }


def _find_dataset_dir(datasets_root: Path, candidate_names: Sequence[str]) -> Optional[Path]:
    for name in candidate_names:
        cand = datasets_root / name
        if cand.is_dir():
            return cand
    return None


def prepare_external_dataset_adapter(
    key: str,
    datasets_root: Path,
    manifests_dir: Path,
    seed: int = 42,
) -> Dict[str, Any]:
    """Inspect, validate, deduplicate, and create leakage-safe manifest for one external dataset."""
    spec = EXTERNAL_DATASET_SPECS[key]
    found_dir = _find_dataset_dir(datasets_root, spec["candidate_dirs"])

    if found_dir is None:
        return {
            "key": key,
            "display_name": spec["display_name"],
            "status": "absent",
            "expected_path": str((datasets_root / spec["candidate_dirs"][0]).resolve()),
            "expected_layout": spec["expected_layout"],
            "official_source": spec["official_source"],
            "mask_source": spec["mask_source"],
            "access_requirements": spec["access_requirements"],
            "license": spec["license"],
            "annotation_type": spec["annotation_type"],
            "domain_shift_notes": spec["domain_shift_notes"],
            "usable_samples": 0,
            "records": [],
        }

    raw_records = discover_dataset(found_dir, dataset_name=key, validate_images=True)
    invalid_images = _count_invalid_images(found_dir)
    valid_records, audit = _audit_records(raw_records)

    if not valid_records:
        return {
            "key": key,
            "display_name": spec["display_name"],
            "status": "incomplete_or_no_valid_masks",
            "dataset_dir": str(found_dir.resolve()),
            "audit": {**audit, "invalid_images": invalid_images},
            "license": spec["license"],
            "domain_shift_notes": spec["domain_shift_notes"],
            "usable_samples": 0,
            "records": [],
        }

    split_records = group_stratified_split(valid_records, seed=seed)
    leakage = verify_no_group_leakage(split_records)
    manifests_dir.mkdir(parents=True, exist_ok=True)
    full_json, _ = save_manifest(split_records, manifests_dir, prefix=f"{key}_full")
    for s in ("train", "val", "test"):
        save_manifest([r for r in split_records if r.split == s], manifests_dir, prefix=f"{key}_{s}")

    return {
        "key": key,
        "display_name": spec["display_name"],
        "status": "ready",
        "dataset_dir": str(found_dir.resolve()),
        "manifest_path": str(full_json),
        "audit": {**audit, "invalid_images": invalid_images},
        "leakage_check": leakage,
        "license": spec["license"],
        "annotation_type": spec["annotation_type"],
        "domain_shift_notes": spec["domain_shift_notes"],
        "usable_samples": len(split_records),
        "records": split_records,
    }


def _save_roc_curve(
    pre_outputs: Sequence[Dict[str, Any]],
    fine_outputs: Sequence[Dict[str, Any]],
    out_path: Path,
    title: str,
) -> Optional[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    yt_p = [int(o["label"]) for o in pre_outputs]
    ys_p = [float(o["score"]) for o in pre_outputs]
    yt_f = [int(o["label"]) for o in fine_outputs]
    ys_f = [float(o["score"]) for o in fine_outputs]
    if len(set(yt_p)) < 2 or len(set(yt_f)) < 2:
        return None

    fpr_p, tpr_p, _ = roc_curve(yt_p, ys_p)
    fpr_f, tpr_f, _ = roc_curve(yt_f, ys_f)
    auc_p = auc(fpr_p, tpr_p)
    auc_f = auc(fpr_f, tpr_f)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.0, 4.6), dpi=130)
    ax.plot(fpr_p, tpr_p, linewidth=2.0, label=f"Pretrained TruFor (AUC={auc_p:.4f})")
    ax.plot(fpr_f, tpr_f, linewidth=2.0, label=f"COVERAGE Fine-Tuned (AUC={auc_f:.4f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.5, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path.as_posix()


def _save_pr_curve(
    pre_outputs: Sequence[Dict[str, Any]],
    fine_outputs: Sequence[Dict[str, Any]],
    out_path: Path,
    title: str,
) -> Optional[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    yt_p = [int(o["label"]) for o in pre_outputs]
    ys_p = [float(o["score"]) for o in pre_outputs]
    yt_f = [int(o["label"]) for o in fine_outputs]
    ys_f = [float(o["score"]) for o in fine_outputs]
    if len(set(yt_p)) < 2 or len(set(yt_f)) < 2:
        return None

    pr_p, rc_p, _ = precision_recall_curve(yt_p, ys_p)
    pr_f, rc_f, _ = precision_recall_curve(yt_f, ys_f)
    ap_p = average_precision_score(yt_p, ys_p)
    ap_f = average_precision_score(yt_f, ys_f)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.0, 4.6), dpi=130)
    ax.plot(rc_p, pr_p, linewidth=2.0, label=f"Pretrained TruFor (AP={ap_p:.4f})")
    ax.plot(rc_f, pr_f, linewidth=2.0, label=f"COVERAGE Fine-Tuned (AP={ap_f:.4f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="lower left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path.as_posix()


def evaluate_external_dataset(
    key: str,
    display_name: str,
    records: Sequence[DatasetRecord],
    det_pre: TruForDetector,
    det_fine: TruForDetector,
    frozen_thresholds: Dict[str, float],
    out_dir: Path,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Run zero-shot cross-dataset evaluation for both checkpoints on identical external samples."""
    eval_recs = list(records)[:max_samples] if max_samples is not None else list(records)
    out_dir.mkdir(parents=True, exist_ok=True)

    pre_out = _collect_predictions(det_pre, eval_recs)
    fine_out = _collect_predictions(det_fine, eval_recs)

    t_pre = frozen_thresholds["pretrained"]
    t_fine = frozen_thresholds["finetuned"]

    pre_05 = _evaluate_outputs(pre_out, threshold=0.5)
    fine_05 = _evaluate_outputs(fine_out, threshold=0.5)
    pre_cal = _evaluate_outputs(pre_out, threshold=t_pre)
    fine_cal = _evaluate_outputs(fine_out, threshold=t_fine)

    cm_pre_path = save_confusion_matrix_plot(
        np.array(pre_05["detection"]["confusion_matrix"], dtype=np.int64),
        out_dir / "confusion_matrix_pretrained_t05.png",
        title=f"{display_name} — Pretrained (t=0.50)",
    )
    cm_fine_path = save_confusion_matrix_plot(
        np.array(fine_05["detection"]["confusion_matrix"], dtype=np.int64),
        out_dir / "confusion_matrix_finetuned_t05.png",
        title=f"{display_name} — COVERAGE Fine-Tuned (t=0.50)",
    )
    roc_path = _save_roc_curve(pre_out, fine_out, out_dir / "roc_curve.png", f"{display_name} — Cross-Dataset ROC")
    pr_path = _save_pr_curve(pre_out, fine_out, out_dir / "pr_curve.png", f"{display_name} — Cross-Dataset PR Curve")
    vis_paths = save_visual_comparisons(pre_out, fine_out, out_dir / "visualizations")

    n_groups = len({o["group_id"] for o in pre_out})
    bootstrap_05 = (
        paired_cluster_bootstrap(pre_out, fine_out, threshold_pre=0.5, threshold_fine=0.5, n_boot=2000, seed=42)
        if n_groups >= 10
        else None
    )

    per_image = [
        {
            "sample_id": po["sample_id"],
            "group_id": po["group_id"],
            "label": po["label_name"],
            "pretrained_score": round(po["score"], 6),
            "finetuned_score": round(fo["score"], 6),
        }
        for po, fo in zip(pre_out, fine_out)
    ]

    return {
        "dataset": key,
        "display_name": display_name,
        "num_samples": len(eval_recs),
        "num_independent_groups": n_groups,
        "frozen_thresholds_from_coverage_val": frozen_thresholds,
        "at_default_threshold_0_5": {
            "pretrained": {
                "detection": pre_05["detection"],
                "localization": {k: v for k, v in pre_05["localization"].items() if k != "per_image"},
            },
            "finetuned": {
                "detection": fine_05["detection"],
                "localization": {k: v for k, v in fine_05["localization"].items() if k != "per_image"},
            },
        },
        "at_coverage_val_calibrated_threshold": {
            "pretrained": {"threshold": t_pre, "detection": pre_cal["detection"]},
            "finetuned": {"threshold": t_fine, "detection": fine_cal["detection"]},
        },
        "cluster_bootstrap_95ci": bootstrap_05,
        "bootstrap_note": (
            f"Computed over {n_groups} independent source groups (2,000 resamples)."
            if bootstrap_05 is not None
            else f"Skipped: only {n_groups} independent source groups (<10 minimum)."
        ),
        "artifacts": {
            "cm_pretrained": str(cm_pre_path),
            "cm_finetuned": str(cm_fine_path),
            "roc_curve": roc_path,
            "pr_curve": pr_path,
            "visualizations": vis_paths,
        },
        "per_image": per_image,
    }


def run_cross_dataset_pipeline(
    datasets_root: Path = DEFAULT_DATASETS_ROOT,
    manifests_dir: Path = DEFAULT_DATASETS_ROOT / "manifests",
    results_dir: Path = DEFAULT_RESULTS_DIR,
    pretrained_weights: Path = DEFAULT_PRETRAINED,
    finetuned_checkpoint: Path = DEFAULT_FINETUNED,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Check CASIA 2.0 & Columbia, evaluate whichever are present, and emit reports."""
    frozen_thresholds = load_frozen_thresholds()
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    adapters: Dict[str, Dict[str, Any]] = {}
    evaluations: Dict[str, Dict[str, Any]] = {}

    det_pre: Optional[TruForDetector] = None
    det_fine: Optional[TruForDetector] = None

    for key in ("casia2", "columbia"):
        info = prepare_external_dataset_adapter(key, datasets_root, manifests_dir)
        records = info.pop("records", [])
        adapters[key] = info

        if info["status"] == "ready" and records:
            if det_pre is None:
                det_pre = TruForDetector(weights_path=pretrained_weights)
            if det_fine is None:
                det_fine = TruForDetector(weights_path=finetuned_checkpoint)
            evaluations[key] = evaluate_external_dataset(
                key=key,
                display_name=info["display_name"],
                records=records,
                det_pre=det_pre,
                det_fine=det_fine,
                frozen_thresholds=frozen_thresholds,
                out_dir=results_dir / "cross_dataset" / key,
                max_samples=max_samples,
            )

    overall_status = (
        "completed"
        if len(evaluations) == 2
        else ("partial" if len(evaluations) == 1 else "awaiting_external_datasets")
    )

    payload: Dict[str, Any] = {
        "status": overall_status,
        "source_training_dataset": "COVERAGE (140 train / 30 val / 30 test; 15 independent test groups)",
        "pretrained_checkpoint": str(pretrained_weights),
        "finetuned_checkpoint": str(finetuned_checkpoint),
        "frozen_thresholds_from_coverage_val": frozen_thresholds,
        "external_datasets": adapters,
        "evaluations": evaluations,
        "limitations": [
            "No external benchmark metrics are claimed until CASIA 2.0 and/or Columbia are manually downloaded and validated.",
            "Thresholds are frozen from COVERAGE validation data only; domain shift (JPEG vs. uncompressed TIFF, splicing vs. copy-move) may shift optimal operating points.",
            "Original pretrained TruFor (`trufor.pth.tar`) remains the backend default.",
        ],
    }

    json_path = results_dir / "cross_dataset_report.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_lines = [
        "# PIXELTRACE Member 2 — Cross-Dataset Generalization Report",
        "",
        f"- **Status**: `{overall_status}`",
        f"- **Pretrained Checkpoint**: `{pretrained_weights}` (backend default)",
        f"- **Fine-Tuned Checkpoint**: `{finetuned_checkpoint}` (trained on COVERAGE only)",
        f"- **Frozen Val-Calibrated Thresholds** (from COVERAGE val): Pretrained=`{frozen_thresholds['pretrained']}`, Fine-Tuned=`{frozen_thresholds['finetuned']}`",
        "",
        "## External Dataset Readiness",
        "| Dataset | Status | Expected Location | License | Masks |",
        "|---|---|---|---|---|",
    ]
    for key, info in adapters.items():
        loc = info.get("dataset_dir") or info.get("expected_path")
        md_lines.append(
            f"| **{info['display_name']}** | `{info['status']}` | `{loc}` | {info['license']} | {info.get('annotation_type', '')} |"
        )

    if evaluations:
        md_lines.extend(["", "## Cross-Dataset Evaluation Results"])
        for key, ev in evaluations.items():
            pre_d = ev["at_default_threshold_0_5"]["pretrained"]["detection"]
            fine_d = ev["at_default_threshold_0_5"]["finetuned"]["detection"]
            pre_l = ev["at_default_threshold_0_5"]["pretrained"]["localization"]["macro_per_image"]
            fine_l = ev["at_default_threshold_0_5"]["finetuned"]["localization"]["macro_per_image"]
            md_lines.extend(
                [
                    f"",
                    f"### {ev['display_name']} (`n={ev['num_samples']}`, `{ev['num_independent_groups']}` groups)",
                    "| Metric | Pretrained (t=0.50) | COVERAGE Fine-Tuned (t=0.50) |",
                    "|---|---:|---:|",
                    f"| Accuracy | {pre_d['accuracy']:.4f} | {fine_d['accuracy']:.4f} |",
                    f"| F1-Score | {pre_d['f1_score']:.4f} | {fine_d['f1_score']:.4f} |",
                    f"| ROC-AUC | {pre_d['roc_auc']} | {fine_d['roc_auc']} |",
                    f"| Mean IoU (macro) | {pre_l['mean_iou']} | {fine_l['mean_iou']} |",
                    f"| Mean Dice (macro) | {pre_l['mean_dice']} | {fine_l['mean_dice']} |",
                ]
            )
    else:
        md_lines.extend(
            [
                "",
                "## Manual Acquisition Required",
                "Neither **CASIA 2.0** nor **Columbia** is present under `member2/datasets/`. No external validation metrics are claimed.",
                "",
                "### CASIA 2.0",
                "- **Official Source**: http://forensics.idealtest.org/ *(mirror requiring login: https://www.kaggle.com/datasets/divg07/casia-20-image-tampering-dataset)*",
                "- **Pixel-Level Masks**: https://github.com/SunnyHaze/CASIA2.0-Corrected-Groundtruth",
                "- **Extract to**: `d:\\Projects\\pixeltrace\\member2\\datasets\\CASIA2\\` with `Au\\`, `Tp\\`, `Gt\\`",
                "",
                "### Columbia Uncompressed Image Splicing Dataset",
                "- **Official Source**: https://www.ee.columbia.edu/ln/dvmm/downloads/authsplcuncmp/ *(manual browser download; automated HTTP returned 403 Forbidden)*",
                "- **Extract to**: `d:\\Projects\\pixeltrace\\member2\\datasets\\Columbia\\` with `4cam_auth\\`, `4cam_splc\\`, `edgemask\\`",
                "",
                "### Run After Placing Either Dataset",
                "```powershell",
                "member2\\.venv\\Scripts\\python.exe -m member2.training.cross_dataset_eval",
                "```",
            ]
        )

    md_lines.extend(["", "## Limitations & Domain Shift Notes"])
    for key, info in adapters.items():
        for note in info.get("domain_shift_notes", []):
            md_lines.append(f"- **{info['display_name']}**: {note}")

    md_path = results_dir / "cross_dataset_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-dataset TruFor evaluation (CASIA 2.0 & Columbia).")
    parser.add_argument("--datasets-root", type=Path, default=DEFAULT_DATASETS_ROOT)
    parser.add_argument("--manifests-dir", type=Path, default=DEFAULT_DATASETS_ROOT / "manifests")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    payload = run_cross_dataset_pipeline(
        datasets_root=args.datasets_root,
        manifests_dir=args.manifests_dir,
        results_dir=args.results_dir,
        max_samples=args.max_samples,
    )
    print(json.dumps({"status": payload["status"], "datasets": {k: v["status"] for k, v in payload["external_datasets"].items()}}, indent=2))


if __name__ == "__main__":
    main()
