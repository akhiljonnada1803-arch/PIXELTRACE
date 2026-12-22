"""Dataset preparation, validation, mask pairing, splitting, and statistics utilities.

Supports legally accessible forensic datasets when placed under `member2/datasets/`:
- CASIA 2.0 (`Au/`, `Tp/`, `Gt/` or `CASIA 2 Groundtruth/`)
- COVERAGE (`image/`, `mask/`)
- Columbia Image Splicing Dataset (`4cam_auth/`, `4cam_splc/`, `edgemask/`)
- Generic layout (`authentic/`, `tampered/`, `masks/`)

This module never downloads restricted datasets or bypasses access requirements.
"""

from __future__ import annotations

import csv
import json
import logging
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .preprocessing import SUPPORTED_EXTENSIONS, load_and_validate_image, load_ground_truth_mask

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DatasetRecord:
    """Single validated image record with optional ground-truth manipulation mask."""

    sample_id: str
    image_path: str
    label: int  # 0 = authentic, 1 = manipulated
    label_name: str  # "authentic" | "manipulated"
    dataset_name: str
    mask_path: Optional[str] = None
    width: int = 0
    height: int = 0
    format: str = "UNKNOWN"
    split: Optional[str] = None  # "train" | "val" | "test"


def _iter_images(directory: Path) -> List[Path]:
    if not directory.exists() or not directory.is_dir():
        return []
    return sorted(
        p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def _find_matching_mask(img_path: Path, mask_index: Dict[str, Path], dataset_kind: str) -> Optional[Path]:
    """Find the corresponding ground-truth mask by filename conventions."""
    stem = img_path.stem
    candidates = [
        stem,
        stem.lower(),
        f"{stem}_gt",
        f"{stem}_gt".lower(),
        f"{stem}_mask",
        f"{stem}_mask".lower(),
    ]
    if dataset_kind == "coverage":
        # COVERAGE uses 1t.tif for tampered image and 1forged.tif for mask
        if stem.endswith("t"):
            base = stem[:-1]
            candidates.extend([f"{base}forged", f"{base}paste", f"{base}copy"])
    if dataset_kind == "columbia":
        candidates.extend([f"{stem}_edgemask", f"{stem}_edgemask".lower()])

    for key in candidates:
        if key in mask_index:
            return mask_index[key]
    return None


def _build_mask_index(mask_dirs: Sequence[Path]) -> Dict[str, Path]:
    index: Dict[str, Path] = {}
    for d in mask_dirs:
        for p in _iter_images(d):
            index[p.stem] = p
            index[p.stem.lower()] = p
    return index


def discover_dataset(
    dataset_dir: Path,
    dataset_name: Optional[str] = None,
    validate_images: bool = True,
) -> List[DatasetRecord]:
    """Discover and optionally validate images and masks from known dataset layouts."""
    root = Path(dataset_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    name = dataset_name or root.name
    lower_name = name.lower()

    auth_dirs: List[Path] = []
    tamp_dirs: List[Path] = []
    mask_dirs: List[Path] = []
    kind = "generic"

    # Detect known folder layouts
    if (root / "Au").is_dir() or (root / "Tp").is_dir():
        kind = "casia2"
        if (root / "Au").is_dir():
            auth_dirs.append(root / "Au")
        if (root / "Tp").is_dir():
            tamp_dirs.append(root / "Tp")
        for cand in ["Gt", "GT", "CASIA 2 Groundtruth", "CASIA2_Groundtruth", "masks"]:
            if (root / cand).is_dir():
                mask_dirs.append(root / cand)
    elif (root / "4cam_auth").is_dir() or (root / "4cam_splc").is_dir():
        kind = "columbia"
        if (root / "4cam_auth").is_dir():
            auth_dirs.append(root / "4cam_auth")
        if (root / "4cam_splc").is_dir():
            tamp_dirs.append(root / "4cam_splc")
        if (root / "edgemask").is_dir():
            mask_dirs.append(root / "edgemask")
    elif "coverage" in lower_name or ((root / "image").is_dir() and (root / "mask").is_dir()):
        kind = "coverage"
        mask_dirs.append(root / "mask")
        for p in _iter_images(root / "image"):
            if p.stem.endswith("t"):
                tamp_dirs.append(p)  # handled below
            else:
                auth_dirs.append(p)
    else:
        for cand in ["authentic", "auth", "real", "original", "Au"]:
            if (root / cand).is_dir():
                auth_dirs.append(root / cand)
        for cand in ["tampered", "manipulated", "fake", "forged", "spliced", "Tp"]:
            if (root / cand).is_dir():
                tamp_dirs.append(root / cand)
        for cand in ["masks", "mask", "ground_truth", "gt", "Gt"]:
            if (root / cand).is_dir():
                mask_dirs.append(root / cand)

    mask_index = _build_mask_index(mask_dirs)
    records: List[DatasetRecord] = []

    def _collect(entries: Sequence[Path], label: int) -> None:
        label_name = "manipulated" if label == 1 else "authentic"
        for entry in entries:
            files = [entry] if entry.is_file() else _iter_images(entry)
            for img_path in files:
                width, height, fmt = 0, 0, "UNKNOWN"
                if validate_images:
                    try:
                        loaded = load_and_validate_image(img_path)
                        width, height, fmt = loaded.original_width, loaded.original_height, loaded.original_format
                    except Exception as exc:
                        logger.warning("Skipping invalid image %s: %s", img_path, exc)
                        continue
                mask_path = None
                if label == 1:
                    matched = _find_matching_mask(img_path, mask_index, dataset_kind=kind)
                    if matched is not None:
                        mask_path = str(matched.resolve())

                records.append(
                    DatasetRecord(
                        sample_id=f"{name}_{label_name}_{img_path.stem}",
                        image_path=str(img_path.resolve()),
                        label=label,
                        label_name=label_name,
                        dataset_name=name,
                        mask_path=mask_path,
                        width=width,
                        height=height,
                        format=fmt,
                    )
                )

    _collect(auth_dirs, label=0)
    _collect(tamp_dirs, label=1)
    return records


def stratified_split(
    records: Sequence[DatasetRecord],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> List[DatasetRecord]:
    """Assign deterministic stratified train/val/test splits preserving class balance."""
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total:.4f}")

    rng = random.Random(seed)
    by_label: Dict[int, List[DatasetRecord]] = {0: [], 1: []}
    for rec in records:
        by_label.setdefault(rec.label, []).append(rec)

    out: List[DatasetRecord] = []
    for label, group in sorted(by_label.items()):
        items = list(group)
        rng.shuffle(items)
        n = len(items)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        for idx, rec in enumerate(items):
            if idx < n_train:
                split = "train"
            elif idx < n_train + n_val:
                split = "val"
            else:
                split = "test"
            out.append(DatasetRecord(**{**asdict(rec), "split": split}))

    return sorted(out, key=lambda r: r.sample_id)


def compute_dataset_statistics(records: Sequence[DatasetRecord]) -> Dict[str, object]:
    """Compute summary statistics over discovered dataset records."""
    label_counts = Counter(r.label_name for r in records)
    split_counts = Counter(r.split or "unassigned" for r in records)
    format_counts = Counter(r.format for r in records)
    manipulated = [r for r in records if r.label == 1]
    with_masks = [r for r in manipulated if r.mask_path is not None]

    widths = [r.width for r in records if r.width > 0]
    heights = [r.height for r in records if r.height > 0]

    mask_ratios: List[float] = []
    for r in with_masks[:200]:  # sample up to 200 masks for fast summary stats
        try:
            mask = load_ground_truth_mask(r.mask_path)  # type: ignore[arg-type]
            mask_ratios.append(float(mask.mean()))
        except Exception:
            continue

    return {
        "total_images": len(records),
        "class_distribution": dict(label_counts),
        "split_distribution": dict(split_counts),
        "format_distribution": dict(format_counts),
        "manipulated_with_masks": len(with_masks),
        "manipulated_without_masks": len(manipulated) - len(with_masks),
        "width_range": [min(widths), max(widths)] if widths else None,
        "height_range": [min(heights), max(heights)] if heights else None,
        "mean_mask_coverage_ratio": round(float(np.mean(mask_ratios)), 5) if mask_ratios else None,
    }


def save_manifest(records: Sequence[DatasetRecord], output_dir: Path, prefix: str = "dataset") -> Tuple[Path, Path]:
    """Save dataset records as both JSON and CSV manifests."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / f"{prefix}_manifest.json"
    csv_path = output_dir / f"{prefix}_manifest.csv"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in records], f, indent=2)

    fieldnames = list(DatasetRecord.__dataclass_fields__.keys())
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow(asdict(r))

    return json_path, csv_path


def load_manifest(manifest_path: Path) -> List[DatasetRecord]:
    """Load dataset records from a JSON manifest file."""
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [DatasetRecord(**item) for item in data]


def generate_synthetic_smoke_dataset(output_dir: Path, count_per_class: int = 3, seed: int = 42) -> Path:
    """Create a tiny synthetic dataset ONLY for automated testing and pipeline smoke checks.

    IMPORTANT: Synthetic images are NOT forensic benchmarks. Never report metrics from
    synthetic smoke-test images as real model accuracy.
    """
    rng = np.random.default_rng(seed)
    root = Path(output_dir)
    auth_dir = root / "authentic"
    tamp_dir = root / "tampered"
    mask_dir = root / "masks"
    auth_dir.mkdir(parents=True, exist_ok=True)
    tamp_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    def _make_textured_scene(width: int, height: int) -> Image.Image:
        y_grad = np.linspace(40, 200, height, dtype=np.float32)[:, None]
        x_grad = np.linspace(30, 180, width, dtype=np.float32)[None, :]
        r = np.clip(0.6 * x_grad + 0.4 * y_grad, 0, 255)
        g = np.clip(0.3 * x_grad + 0.7 * y_grad, 0, 255)
        b = np.clip(220.0 - 0.5 * y_grad + 0.0 * x_grad, 0, 255)
        noise = rng.normal(0, 6.0, size=(height, width, 3))
        arr = np.clip(np.stack([r, g, b], axis=-1) + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr, mode="RGB")
        draw = ImageDraw.Draw(img)
        for _ in range(5):
            x0 = int(rng.integers(0, width - 40))
            y0 = int(rng.integers(0, height - 40))
            x1 = int(rng.integers(x0 + 15, min(width, x0 + 90)))
            y1 = int(rng.integers(y0 + 15, min(height, y0 + 90)))
            color = tuple(int(c) for c in rng.integers(30, 230, size=3))
            draw.rectangle([x0, y0, x1, y1], fill=color)
        return img.filter(ImageFilter.GaussianBlur(radius=0.6))

    for idx in range(count_per_class):
        w = int(rng.choice([384, 512, 480]))
        h = int(rng.choice([256, 384, 320]))
        base = _make_textured_scene(w, h)
        base.save(auth_dir / f"synth_auth_{idx:03d}.jpg", format="JPEG", quality=92)

        # Create a spliced image by pasting a high-contrast region from a differently compressed image
        tamp = base.copy()
        donor = _make_textured_scene(w, h)
        pw, ph = w // 3, h // 3
        px0, py0 = w // 4, h // 4
        patch = donor.crop((0, 0, pw, ph))
        # Apply noticeably different noise/sharpening statistics to the pasted patch
        patch_arr = np.asarray(patch, dtype=np.float32)
        patch_arr = np.clip(patch_arr + rng.normal(0, 14.0, size=patch_arr.shape), 0, 255).astype(np.uint8)
        tamp.paste(Image.fromarray(patch_arr, mode="RGB"), (px0, py0))

        tamp_path = tamp_dir / f"synth_tamp_{idx:03d}.jpg"
        tamp.save(tamp_path, format="JPEG", quality=95)

        mask = np.zeros((h, w), dtype=np.uint8)
        mask[py0 : py0 + ph, px0 : px0 + pw] = 255
        Image.fromarray(mask, mode="L").save(mask_dir / f"synth_tamp_{idx:03d}.png", format="PNG")

    marker = root / "SYNTHETIC_SMOKE_TEST_ONLY.txt"
    marker.write_text(
        "These files are synthetic smoke-test fixtures generated strictly for automated\n"
        "testing and pipeline verification. Do NOT report metrics on these images as\n"
        "real forensic benchmark results.\n",
        encoding="utf-8",
    )
    return root
