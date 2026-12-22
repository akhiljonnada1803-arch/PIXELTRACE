"""Image validation, loading, preprocessing, and mask alignment utilities."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Union

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SUPPORTED_FORMATS = {"JPEG", "PNG", "BMP", "TIFF", "WEBP"}
MIN_IMAGE_SIZE = 16
MAX_IMAGE_PIXELS = 40_000_000  # 40 MP safety guard against decompression bombs


class ImageValidationError(ValueError):
    """Raised when an input image is missing, unsupported, corrupt, or invalid."""


@dataclass(frozen=True)
class LoadedImage:
    """Validated image loaded into memory with its original dimensions."""

    path: Path
    image: Image.Image  # RGB PIL Image after EXIF orientation normalization
    original_width: int
    original_height: int
    original_format: str
    original_mode: str

    @property
    def size(self) -> Tuple[int, int]:
        """Return (width, height)."""
        return (self.original_width, self.original_height)

    def to_numpy(self) -> np.ndarray:
        """Return uint8 RGB array of shape (H, W, 3)."""
        return np.asarray(self.image, dtype=np.uint8)


def validate_image_path(image_path: Union[str, Path]) -> Path:
    """Validate that the path exists, points to a file, and has a supported extension."""
    if not image_path:
        raise ImageValidationError("Image path must not be empty.")

    path = Path(image_path)
    if not path.exists():
        raise ImageValidationError(f"Image file not found: {path}")
    if not path.is_file():
        raise ImageValidationError(f"Path is not a file: {path}")
    if path.stat().st_size == 0:
        raise ImageValidationError(f"Image file is empty (0 bytes): {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ImageValidationError(
            f"Unsupported file extension '{path.suffix}'. "
            f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    return path


def load_and_validate_image(
    image_path: Union[str, Path],
    max_pixels: int = MAX_IMAGE_PIXELS,
    min_size: int = MIN_IMAGE_SIZE,
) -> LoadedImage:
    """Validate, verify, and load an image as an EXIF-oriented RGB PIL Image.

    The original file on disk is never modified.
    """
    path = validate_image_path(image_path)

    # First pass: verify integrity and header metadata without decoding full payload
    try:
        with Image.open(path) as probe:
            img_format = (probe.format or "").upper()
            width, height = probe.size
            if img_format and img_format not in SUPPORTED_FORMATS:
                raise ImageValidationError(
                    f"Unsupported image format '{img_format}'. "
                    f"Supported: {sorted(SUPPORTED_FORMATS)}"
                )
            if width < min_size or height < min_size:
                raise ImageValidationError(
                    f"Image dimensions ({width}x{height}) are below minimum {min_size}x{min_size}."
                )
            if width * height > max_pixels:
                raise ImageValidationError(
                    f"Image pixel count ({width * height}) exceeds safety limit ({max_pixels})."
                )
            probe.verify()
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ImageValidationError(f"Invalid or corrupted image '{path}': {exc}") from exc

    # Second pass: decode pixels and normalize orientation
    try:
        with Image.open(path) as img:
            original_format = (img.format or img_format or "UNKNOWN").upper()
            original_mode = img.mode
            img = ImageOps.exif_transpose(img)
            rgb = img.convert("RGB")
            rgb.load()
            w, h = rgb.size
    except Exception as exc:
        raise ImageValidationError(f"Failed to decode image '{path}': {exc}") from exc

    return LoadedImage(
        path=path,
        image=rgb,
        original_width=w,
        original_height=h,
        original_format=original_format,
        original_mode=original_mode,
    )


def resize_for_inference(
    image: Image.Image,
    max_side: int | None = None,
    divisor: int = 1,
) -> Tuple[Image.Image, bool]:
    """Optionally resize an RGB image while preserving aspect ratio.

    Returns (resized_image, was_resized).
    If max_side is None and dimensions are already divisible by `divisor`, returns original.
    """
    w, h = image.size
    target_w, target_h = w, h
    was_resized = False

    if max_side is not None and max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        target_w = max(MIN_IMAGE_SIZE, int(round(w * scale)))
        target_h = max(MIN_IMAGE_SIZE, int(round(h * scale)))
        was_resized = True

    if divisor > 1:
        adj_w = max(divisor, (target_w // divisor) * divisor)
        adj_h = max(divisor, (target_h // divisor) * divisor)
        if adj_w != target_w or adj_h != target_h:
            target_w, target_h = adj_w, adj_h
            was_resized = True

    if not was_resized:
        return image, False

    resized = image.resize((target_w, target_h), resample=Image.Resampling.BILINEAR)
    return resized, True


def image_to_tensor(image: Image.Image):
    """Convert an RGB PIL Image to a float32 torch tensor in [0, 1] of shape (1, 3, H, W).

    TruFor expects RGB input scaled to [0, 1] as float32 (it performs internal normalization).
    """
    import torch

    arr = np.asarray(image, dtype=np.float32) / 255.0  # (H, W, 3)
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()  # (1, 3, H, W)
    return tensor


def align_map_to_size(
    prob_map: np.ndarray,
    target_width: int,
    target_height: int,
    clamp: bool = True,
) -> np.ndarray:
    """Resize a 2D float probability map to exactly (target_height, target_width)."""
    arr = np.asarray(prob_map, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D probability map, got shape {arr.shape}")

    if arr.shape[1] != target_width or arr.shape[0] != target_height:
        pil_map = Image.fromarray(arr, mode="F")
        pil_map = pil_map.resize((target_width, target_height), resample=Image.Resampling.BILINEAR)
        arr = np.asarray(pil_map, dtype=np.float32)

    if clamp:
        arr = np.clip(arr, 0.0, 1.0)
    return arr


def load_ground_truth_mask(
    mask_path: Union[str, Path],
    target_width: int | None = None,
    target_height: int | None = None,
    threshold: int = 127,
) -> np.ndarray:
    """Load a ground-truth binary manipulation mask as uint8 array of values {0, 1}."""
    path = Path(mask_path)
    if not path.exists() or not path.is_file():
        raise ImageValidationError(f"Ground-truth mask not found: {path}")

    with Image.open(path) as img:
        gray = img.convert("L")
        if target_width is not None and target_height is not None:
            if gray.size != (target_width, target_height):
                gray = gray.resize((target_width, target_height), resample=Image.Resampling.NEAREST)
        arr = np.asarray(gray, dtype=np.uint8)

    return (arr > threshold).astype(np.uint8)
