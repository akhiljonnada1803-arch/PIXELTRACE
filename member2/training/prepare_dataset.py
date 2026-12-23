"""Dataset preparation, forensic validation & quality reporting CLI for PIXELTRACE Member 2.

Supports legally obtained public datasets placed under `member2/datasets/`:
- CASIA 2.0 (`Au/`, `Tp/`, `Gt/` or `CASIA 2 Groundtruth/`)
- COVERAGE (`image/`, `mask/`)
- Columbia Image Splicing Dataset (`4cam_auth/`, `4cam_splc/`, `edgemask/`)
- Generic layout (`authentic/`, `tampered/`, `masks/`)

Performs full forensic quality checks:
- Authentic / manipulated / valid mask / missing mask counts
- Corrupt / invalid image detection
- Exact SHA-256 duplicate file detection
- Image-mask dimension mismatch detection
- Mask value verification (rejects blank/all-zero masks for tampered images)
- Source-group leakage verification across train / val / test splits

Writes `member2/datasets/dataset_report.json` and manifests under `member2/datasets/manifests/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from PIL import Image

MEMBER2_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MEMBER2_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from member2.src.dataset import (
    DatasetRecord,
    compute_dataset_statistics,
    discover_dataset,
    generate_synthetic_smoke_dataset,
    save_manifest,
)
from member2.src.preprocessing import SUPPORTED_EXTENSIONS, load_and_validate_image

logger = logging.getLogger(__name__)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_mask_file(
    mask_path: Path, expected_width: int, expected_height: int
) -> Tuple[bool, str, bool]:
    """Validate a ground-truth mask for a manipulated image.

    Returns `(is_valid, reason, dimension_matched)`.
    """
    try:
        with Image.open(mask_path) as m:
            gray = m.convert("L")
            mw, mh = gray.size
            dim_ok = (mw == expected_width and mh == expected_height)
            arr = np.asarray(gray, dtype=np.uint8)
    except Exception as exc:
        return False, f"corrupt_mask: {exc}", False

    unique_count = int(np.unique(arr).size)
    fg_pixels = int((arr > 127).sum())
    if unique_count < 2 or fg_pixels == 0:
        return False, "blank_or_all_zero_mask", dim_ok

    if not dim_ok:
        return True, f"dimension_mismatch ({mw}x{mh} vs {expected_width}x{expected_height})", False

    return True, "ok", True


def infer_source_group_id(record: DatasetRecord) -> str:
    """Derive a group key so source images and manipulated derivatives stay in the same split."""
    stem = Path(record.image_path).stem.lower()
    ds = record.dataset_name.lower()

    if "coverage" in ds:
        base = stem[:-1] if stem.endswith("t") else stem
        return f"{ds}_{base}"

    if "casia" in ds:
        tokens = re.findall(r"(?:ani|arc|art|cha|ind|nat|pla|sec|txt)_?\d{4,6}", stem)
        if tokens:
            return f"{ds}_{tokens[0].replace('_', '')}"

    cleaned = re.sub(r"(?:_tamp|_auth|_forged|_spliced|_copy|_mod|_edited|\d+)$", "", stem)
    return f"{ds}_{cleaned or stem}"


def group_stratified_split(
    records: Sequence[DatasetRecord],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> List[DatasetRecord]:
    """Split records by source group so no derivative leaks across train/val/test."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    rng = random.Random(seed)
    groups: Dict[str, List[DatasetRecord]] = defaultdict(list)
    for rec in records:
        groups[infer_source_group_id(rec)].append(rec)

    pos_groups: List[str] = []
    neg_groups: List[str] = []
    for gid, items in sorted(groups.items()):
        if any(r.label == 1 for r in items):
            pos_groups.append(gid)
        else:
            neg_groups.append(gid)

    rng.shuffle(pos_groups)
    rng.shuffle(neg_groups)

    def _assign(group_ids: List[str]) -> Dict[str, str]:
        mapping: Dict[str, str] = {}
        n = len(group_ids)
        if n == 0:
            return mapping
        n_train = max(1, int(round(n * train_ratio))) if n >= 3 else max(1, n - 1)
        n_val = max(1, int(round(n * val_ratio))) if n >= 3 and n_train + 1 < n else 0
        for idx, gid in enumerate(group_ids):
            if idx < n_train:
                mapping[gid] = "train"
            elif idx < n_train + n_val:
                mapping[gid] = "val"
            else:
                mapping[gid] = "test"
        return mapping

    group_to_split = {**_assign(pos_groups), **_assign(neg_groups)}

    out: List[DatasetRecord] = []
    for rec in records:
        gid = infer_source_group_id(rec)
        split = group_to_split.get(gid, "train")
        out.append(DatasetRecord(**{**asdict(rec), "split": split}))
    return sorted(out, key=lambda r: r.sample_id)


def verify_no_group_leakage(records: Sequence[DatasetRecord]) -> Dict[str, object]:
    """Verify zero source-group overlap across train, val, and test splits."""
    split_groups: Dict[str, Set[str]] = defaultdict(set)
    for rec in records:
        if rec.split:
            split_groups[rec.split].add(infer_source_group_id(rec))

    overlaps = {
        "train_val": len(split_groups["train"] & split_groups["val"]),
        "train_test": len(split_groups["train"] & split_groups["test"]),
        "val_test": len(split_groups["val"] & split_groups["test"]),
    }
    return {
        "leakage_free": all(v == 0 for v in overlaps.values()),
        "overlap_counts": overlaps,
        "group_counts": {k: len(v) for k, v in split_groups.items()},
    }


def _count_invalid_images(dataset_dir: Path) -> int:
    invalid = 0
    for p in dataset_dir.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        # Skip mask directories when counting source/tampered images
        if any(part.lower() in {"gt", "mask", "masks", "edgemask", "casia 2 groundtruth"} for part in p.parts):
            continue
        try:
            load_and_validate_image(p)
        except Exception:
            invalid += 1
    return invalid


def _audit_records(records: Sequence[DatasetRecord]) -> Tuple[List[DatasetRecord], Dict[str, int]]:
    """Deduplicate by SHA-256 and validate every tampered mask strictly."""
    seen_hashes: Set[str] = set()
    kept: List[DatasetRecord] = []
    counts = {
        "authentic_images": 0,
        "manipulated_images": 0,
        "valid_masks": 0,
        "missing_masks": 0,
        "invalid_masks": 0,
        "mask_dimension_mismatches": 0,
        "duplicate_samples": 0,
    }

    for rec in records:
        img_hash = sha256_file(Path(rec.image_path))
        if img_hash in seen_hashes:
            counts["duplicate_samples"] += 1
            continue
        seen_hashes.add(img_hash)

        if rec.label == 0:
            counts["authentic_images"] += 1
            kept.append(rec)
        else:
            counts["manipulated_images"] += 1
            if not rec.mask_path:
                counts["missing_masks"] += 1
                continue
            is_valid, _reason, dim_ok = validate_mask_file(
                Path(rec.mask_path), expected_width=rec.width, expected_height=rec.height
            )
            if not dim_ok:
                counts["mask_dimension_mismatches"] += 1
            if not is_valid:
                counts["invalid_masks"] += 1
                continue
            counts["valid_masks"] += 1
            kept.append(rec)

    return kept, counts


def prepare_all_datasets(
    datasets_root: Path,
    manifests_dir: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, object]:
    """Discover, audit, deduplicate, split, and write `dataset_report.json` + manifests."""
    datasets_root = Path(datasets_root)
    manifests_dir = Path(manifests_dir)
    datasets_root.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    skip_names = {"manifests", "smoke_test_only"}
    per_dataset_reports: List[Dict[str, object]] = []
    all_valid_records: List[DatasetRecord] = []

    for subdir in sorted(p for p in datasets_root.iterdir() if p.is_dir()):
        if subdir.name.lower() in skip_names:
            continue
        if (subdir / "SYNTHETIC_SMOKE_TEST_ONLY.txt").is_file():
            logger.info("Skipping synthetic smoke-test directory: %s", subdir)
            continue

        raw_records = discover_dataset(subdir, dataset_name=subdir.name, validate_images=True)
        if not raw_records:
            continue

        invalid_images = _count_invalid_images(subdir)
        valid_records, audit = _audit_records(raw_records)
        all_valid_records.extend(valid_records)
        per_dataset_reports.append(
            {
                "dataset_name": subdir.name,
                **audit,
                "invalid_images": invalid_images,
                "usable_samples": len(valid_records),
            }
        )

    report_path = datasets_root / "dataset_report.json"

    if not all_valid_records:
        report: Dict[str, object] = {
            "status": "no_real_datasets_found",
            "datasets_root": str(datasets_root),
            "dataset_name": None,
            "authentic_images": 0,
            "manipulated_images": 0,
            "valid_masks": 0,
            "missing_masks": 0,
            "invalid_images": 0,
            "duplicate_samples": 0,
            "training_samples": 0,
            "validation_samples": 0,
            "testing_samples": 0,
            "expected_datasets": [
                {
                    "name": "CASIA 2.0",
                    "official_source": "http://forensics.idealtest.org/",
                    "ground_truth_masks": "https://github.com/SunnyHaze/CASIA2.0-Corrected-Groundtruth",
                    "mirror": "https://www.kaggle.com/datasets/divg07/casia-20-image-tampering-dataset",
                    "access": "Manual download (official portal often offline; Kaggle requires account login)",
                    "license": "Academic / non-commercial research only",
                    "pixel_level_masks": True,
                },
                {
                    "name": "COVERAGE",
                    "official_source": "https://github.com/wenbihan/coverage",
                    "access": "Manual browser download via OneDrive link in official GitHub README",
                    "license": "Copyrighted; non-commercial research only (citation required)",
                    "pixel_level_masks": True,
                },
                {
                    "name": "Columbia Uncompressed Image Splicing Dataset",
                    "official_source": "https://www.ee.columbia.edu/ln/dvmm/downloads/authsplcuncmp/",
                    "access": "Manual browser download (automated HTTP request returned 403 Forbidden)",
                    "license": "Non-commercial academic research only; no redistribution; citation required",
                    "pixel_level_masks": True,
                },
            ],
            "note": (
                "No legally obtained public forensic dataset was found under member2/datasets/. "
                "See member2/datasets/README.md for manual download and extraction instructions."
            ),
        }
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        (manifests_dir / "dataset_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    split_records = group_stratified_split(
        all_valid_records,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    leakage_check = verify_no_group_leakage(split_records)

    save_manifest(split_records, manifests_dir, prefix="full")
    split_counts: Dict[str, int] = {}
    for split_name in ("train", "val", "test"):
        subset = [r for r in split_records if r.split == split_name]
        save_manifest(subset, manifests_dir, prefix=split_name)
        split_counts[split_name] = len(subset)

    totals = Counter()
    for d in per_dataset_reports:
        for k in (
            "authentic_images",
            "manipulated_images",
            "valid_masks",
            "missing_masks",
            "invalid_images",
            "duplicate_samples",
        ):
            totals[k] += int(d[k])  # type: ignore[arg-type]

    report = {
        "status": "ready",
        "dataset_name": ", ".join(str(d["dataset_name"]) for d in per_dataset_reports),
        "per_dataset": per_dataset_reports,
        "authentic_images": totals["authentic_images"],
        "manipulated_images": totals["manipulated_images"],
        "valid_masks": totals["valid_masks"],
        "missing_masks": totals["missing_masks"],
        "invalid_images": totals["invalid_images"],
        "duplicate_samples": totals["duplicate_samples"],
        "training_samples": split_counts["train"],
        "validation_samples": split_counts["val"],
        "testing_samples": split_counts["test"],
        "seed": seed,
        "split_ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "leakage_check": leakage_check,
        "statistics": compute_dataset_statistics(split_records),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    (manifests_dir / "dataset_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate & prepare forensic datasets for TruFor fine-tuning.")
    parser.add_argument("--datasets-root", type=Path, default=MEMBER2_ROOT / "datasets")
    parser.add_argument("--manifests-dir", type=Path, default=MEMBER2_ROOT / "datasets" / "manifests")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--create-smoke-test-only", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if args.create_smoke_test_only:
        smoke_dir = args.datasets_root / "smoke_test_only"
        generate_synthetic_smoke_dataset(smoke_dir, count_per_class=6, seed=args.seed)
        recs = discover_dataset(smoke_dir, dataset_name="smoke_test_only", validate_images=True)
        split_recs = group_stratified_split(recs, seed=args.seed)
        smoke_manifests = smoke_dir / "manifests"
        for split_name in ("train", "val", "test"):
            save_manifest(
                [r for r in split_recs if r.split == split_name],
                smoke_manifests,
                prefix=split_name,
            )
        save_manifest(split_recs, smoke_manifests, prefix="full")
        print(
            json.dumps(
                {
                    "status": "synthetic_smoke_test_created",
                    "warning": "FOR PIPELINE VERIFICATION ONLY — NEVER report as benchmark accuracy.",
                    "dir": str(smoke_dir),
                },
                indent=2,
            )
        )
        return

    report = prepare_all_datasets(
        datasets_root=args.datasets_root,
        manifests_dir=args.manifests_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
