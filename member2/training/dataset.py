"""PyTorch Dataset for TruFor fine-tuning with synchronized image/mask augmentations."""

from __future__ import annotations

import io
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from member2.src.dataset import DatasetRecord, load_manifest
from member2.src.preprocessing import ImageValidationError


def _apply_jpeg_compression(image: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    with Image.open(buf) as recompressed:
        return recompressed.convert("RGB")


def _random_synchronized_crop(
    image: Image.Image,
    mask: Image.Image,
    patch_size: int,
    rng: random.Random,
    ignore_label: int = -1,
) -> Tuple[Image.Image, Image.Image]:
    """Crop or pad (image, mask) synchronously to exact (patch_size, patch_size).

    Pads with RGB=0 and mask=`ignore_label` (-1) when an image is smaller than `patch_size`.
    """
    w, h = image.size
    if w < patch_size or h < patch_size:
        new_w = max(w, patch_size)
        new_h = max(h, patch_size)
        padded_img = Image.new("RGB", (new_w, new_h), color=(0, 0, 0))
        padded_img.paste(image, (0, 0))
        # Use uint8 offset 255 to mark ignore regions, mapped back to ignore_label later
        padded_mask = Image.new("L", (new_w, new_h), color=255 if ignore_label < 0 else 0)
        padded_mask.paste(mask, (0, 0))
        image, mask = padded_img, padded_mask
        w, h = new_w, new_h

    x0 = rng.randint(0, w - patch_size)
    y0 = rng.randint(0, h - patch_size)
    return (
        image.crop((x0, y0, x0 + patch_size, y0 + patch_size)),
        mask.crop((x0, y0, x0 + patch_size, y0 + patch_size)),
    )


def _pad_to_divisor(
    image: Image.Image,
    mask: Image.Image,
    divisor: int = 16,
    ignore_label: int = -1,
) -> Tuple[Image.Image, Image.Image]:
    """Pad (image, mask) on bottom/right so dimensions are divisible by `divisor` without resampling."""
    w, h = image.size
    pad_w = (divisor - (w % divisor)) % divisor
    pad_h = (divisor - (h % divisor)) % divisor
    if pad_w == 0 and pad_h == 0:
        return image, mask

    new_w, new_h = w + pad_w, h + pad_h
    padded_img = Image.new("RGB", (new_w, new_h), color=(0, 0, 0))
    padded_img.paste(image, (0, 0))
    padded_mask = Image.new("L", (new_w, new_h), color=255 if ignore_label < 0 else 0)
    padded_mask.paste(mask, (0, 0))
    return padded_img, padded_mask


class TruForManipulationDataset(Dataset):
    """Loads (RGB image, pixel mask, image label) triplets compatible with TruFor."""

    def __init__(
        self,
        records: Sequence[DatasetRecord],
        patch_size: int = 384,
        augment: bool = False,
        aug_cfg: Optional[Dict[str, Any]] = None,
        ignore_label: int = -1,
        val_max_side: Optional[int] = 1024,
        seed: int = 42,
    ) -> None:
        self.records: List[DatasetRecord] = list(records)
        self.patch_size = int(patch_size)
        self.augment = bool(augment)
        self.aug_cfg = aug_cfg or {}
        self.ignore_label = int(ignore_label)
        self.val_max_side = int(val_max_side) if val_max_side is not None else None
        self.rng = random.Random(seed)

    @classmethod
    def from_manifest(
        cls,
        manifest_path: Path,
        patch_size: int = 384,
        augment: bool = False,
        aug_cfg: Optional[Dict[str, Any]] = None,
        ignore_label: int = -1,
        val_max_side: Optional[int] = 1024,
        seed: int = 42,
    ) -> "TruForManipulationDataset":
        records = load_manifest(manifest_path)
        return cls(
            records=records,
            patch_size=patch_size,
            augment=augment,
            aug_cfg=aug_cfg,
            ignore_label=ignore_label,
            val_max_side=val_max_side,
            seed=seed,
        )

    def __len__(self) -> int:
        return len(self.records)

    def _load_mask_pil(self, record: DatasetRecord, width: int, height: int) -> Image.Image:
        if record.label == 0 or not record.mask_path:
            return Image.new("L", (width, height), color=0)

        mask_file = Path(record.mask_path)
        if not mask_file.is_file():
            raise ImageValidationError(
                f"Missing ground-truth mask for manipulated sample '{record.sample_id}': {mask_file}"
            )
        try:
            with Image.open(mask_file) as m:
                gray = m.convert("L")
                if gray.size != (width, height):
                    gray = gray.resize((width, height), resample=Image.Resampling.NEAREST)
                arr = (np.asarray(gray, dtype=np.uint8) > 127).astype(np.uint8)
                return Image.fromarray(arr, mode="L")
        except Exception as exc:
            raise ImageValidationError(
                f"Invalid or corrupted mask for sample '{record.sample_id}' ({mask_file}): {exc}"
            ) from exc

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]

        with Image.open(rec.image_path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.load()
            w, h = img.size

        mask = self._load_mask_pil(rec, width=w, height=h)

        # Resize/crop to exact patch_size while keeping image and mask synchronized
        if self.augment:
            img, mask = _random_synchronized_crop(
                img, mask, self.patch_size, self.rng, ignore_label=self.ignore_label
            )

            if self.rng.random() < float(self.aug_cfg.get("horizontal_flip_prob", 0.5)):
                img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

            if self.rng.random() < float(self.aug_cfg.get("vertical_flip_prob", 0.2)):
                img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                mask = mask.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

            if self.rng.random() < float(self.aug_cfg.get("rotate90_prob", 0.5)):
                k = self.rng.choice([1, 2, 3])
                angle = 90 * k
                img = img.rotate(angle)
                mask = mask.rotate(angle)

            if self.rng.random() < float(self.aug_cfg.get("jpeg_compression_prob", 0.3)):
                q_min = int(self.aug_cfg.get("jpeg_quality_min", 70))
                q_max = int(self.aug_cfg.get("jpeg_quality_max", 98))
                img = _apply_jpeg_compression(img, self.rng.randint(q_min, q_max))
        else:
            # Preserve native resolution & aspect ratio during validation (cap only if > val_max_side)
            if self.val_max_side is not None and max(w, h) > self.val_max_side:
                scale = self.val_max_side / float(max(w, h))
                new_w = max(16, int(round(w * scale)))
                new_h = max(16, int(round(h * scale)))
                img = img.resize((new_w, new_h), resample=Image.Resampling.BILINEAR)
                mask = mask.resize((new_w, new_h), resample=Image.Resampling.NEAREST)
            img, mask = _pad_to_divisor(img, mask, divisor=16, ignore_label=self.ignore_label)

        # Convert RGB image to float32 [0, 1] CHW (TruFor applies internal ImageNet normalization)
        img_arr = np.asarray(img, dtype=np.float32) / 255.0
        img_tensor = torch.from_numpy(img_arr).permute(2, 0, 1).contiguous()

        # Convert mask to int64 with {-1, 0, 1}
        mask_arr = np.asarray(mask, dtype=np.int64)
        mask_arr = np.where(mask_arr == 255, self.ignore_label, (mask_arr > 0).astype(np.int64))
        mask_tensor = torch.from_numpy(mask_arr).contiguous()

        return {
            "image": img_tensor,
            "mask": mask_tensor,
            "label": torch.tensor(rec.label, dtype=torch.long),
            "sample_id": rec.sample_id,
            "image_path": rec.image_path,
        }
