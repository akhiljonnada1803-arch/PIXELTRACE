"""Manipulation localization mask, heatmap, confidence map, and overlay generation."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from .preprocessing import align_map_to_size

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LocalizationArtifacts:
    """Paths and statistics for generated pixel-level localization outputs."""

    mask_path: Path
    heatmap_path: Path
    overlay_path: Path
    confidence_map_path: Optional[Path]
    original_width: int
    original_height: int
    mask_threshold: float
    manipulated_area_ratio: float
    mean_anomaly_score: float
    max_anomaly_score: float
    regions: list[dict[str, float | int]]


def sanitize_identifier(raw_id: str) -> str:
    """Sanitize an identifier for safe filesystem directory/file names."""
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(raw_id)).strip("._-")
    return cleaned or "sample"


def _apply_jet_colormap(norm_map: np.ndarray) -> np.ndarray:
    """Apply a JET-like perceptually clear colormap to a 2D float map in [0, 1].

    Uses OpenCV if available; otherwise uses an exact analytical JET fallback
    so localization works without requiring cv2.
    """
    map_u8 = np.clip(norm_map * 255.0, 0.0, 255.0).astype(np.uint8)
    try:
        import cv2

        bgr = cv2.applyColorMap(map_u8, cv2.COLORMAP_JET)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return rgb
    except ImportError:
        v = np.clip(norm_map, 0.0, 1.0)
        r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
        g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
        b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
        return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def create_binary_mask(prob_map: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Convert a float probability map [0, 1] into a uint8 binary mask {0, 255}."""
    arr = np.clip(np.asarray(prob_map, dtype=np.float32), 0.0, 1.0)
    return (arr >= threshold).astype(np.uint8) * 255


def extract_modification_regions(
    prob_map: np.ndarray, mask: np.ndarray, min_area: int = 16
) -> list[dict[str, float | int]]:
    """Describe connected predicted regions as image-relative pixel boxes.

    Boxes use half-open ``[x_min, y_min, x_max, y_max]`` coordinates, matching
    common image crop conventions. Region scores summarize the soft model map.
    """
    from scipy import ndimage

    probabilities = np.asarray(prob_map, dtype=np.float32)
    binary = np.asarray(mask) > 0
    labels, count = ndimage.label(binary, structure=np.ones((3, 3), dtype=np.uint8))
    regions: list[dict[str, float | int]] = []
    for label_id, slices in enumerate(ndimage.find_objects(labels), start=1):
        if slices is None:
            continue
        component = labels[slices] == label_id
        area = int(component.sum())
        if area < min_area:
            continue
        ys, xs = slices
        regions.append({
            "x_min": int(xs.start), "y_min": int(ys.start),
            "x_max": int(xs.stop), "y_max": int(ys.stop),
            "area_pixels": area,
            "area_ratio": round(area / float(binary.size), 6),
            "mean_score": round(float(probabilities[slices][component].mean()), 6),
        })
    regions.sort(key=lambda region: int(region["area_pixels"]), reverse=True)
    return regions


def create_heatmap(prob_map: np.ndarray) -> np.ndarray:
    """Convert a float probability map [0, 1] into an RGB uint8 heatmap."""
    arr = np.clip(np.asarray(prob_map, dtype=np.float32), 0.0, 1.0)
    return _apply_jet_colormap(arr)


def create_overlay(
    original_rgb: np.ndarray,
    prob_map: np.ndarray,
    alpha: float = 0.45,
    heatmap_rgb: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Blend an RGB heatmap over the original RGB image without modifying the source array."""
    if original_rgb.ndim != 3 or original_rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB image array (H, W, 3), got {original_rgb.shape}")

    h, w = original_rgb.shape[:2]
    aligned = align_map_to_size(prob_map, target_width=w, target_height=h, clamp=True)
    if heatmap_rgb is None or heatmap_rgb.shape[:2] != (h, w):
        heatmap_rgb = create_heatmap(aligned)

    alpha = float(np.clip(alpha, 0.0, 1.0))
    # Weight blending slightly by anomaly score so clean regions remain easy to inspect
    dynamic_alpha = alpha * np.clip(0.25 + 0.75 * aligned, 0.0, 1.0)[..., None]
    blended = (
        original_rgb.astype(np.float32) * (1.0 - dynamic_alpha)
        + heatmap_rgb.astype(np.float32) * dynamic_alpha
    )
    return np.clip(blended, 0.0, 255.0).astype(np.uint8)


def save_localization_outputs(
    original_rgb: np.ndarray,
    prob_map: np.ndarray,
    output_dir: Path,
    file_prefix: str = "manipulation",
    confidence_map: Optional[np.ndarray] = None,
    threshold: float = 0.5,
    overlay_alpha: float = 0.45,
    min_region_area: int = 16,
) -> LocalizationArtifacts:
    """Align and save binary mask, heatmap, overlay, and optional confidence map as PNGs.

    All saved localization images strictly match the original image dimensions (W, H).
    """
    h, w = original_rgb.shape[:2]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = sanitize_identifier(file_prefix)

    aligned_prob = align_map_to_size(prob_map, target_width=w, target_height=h, clamp=True)
    mask_u8 = create_binary_mask(aligned_prob, threshold=threshold)
    regions = extract_modification_regions(aligned_prob, mask_u8, min_area=min_region_area)
    heatmap_rgb = create_heatmap(aligned_prob)
    overlay_rgb = create_overlay(
        original_rgb=original_rgb,
        prob_map=aligned_prob,
        alpha=overlay_alpha,
        heatmap_rgb=heatmap_rgb,
    )

    mask_path = output_dir / f"{prefix}_mask.png"
    heatmap_path = output_dir / f"{prefix}_heatmap.png"
    overlay_path = output_dir / f"{prefix}_overlay.png"

    Image.fromarray(mask_u8, mode="L").save(mask_path, format="PNG")
    Image.fromarray(heatmap_rgb, mode="RGB").save(heatmap_path, format="PNG")
    Image.fromarray(overlay_rgb, mode="RGB").save(overlay_path, format="PNG")

    conf_path: Optional[Path] = None
    if confidence_map is not None:
        aligned_conf = align_map_to_size(confidence_map, target_width=w, target_height=h, clamp=True)
        conf_u8 = np.clip(aligned_conf * 255.0, 0.0, 255.0).astype(np.uint8)
        conf_path = output_dir / f"{prefix}_confidence.png"
        Image.fromarray(conf_u8, mode="L").save(conf_path, format="PNG")

    manipulated_area = float((mask_u8 > 0).mean())
    mean_score = float(aligned_prob.mean())
    max_score = float(aligned_prob.max())

    return LocalizationArtifacts(
        mask_path=mask_path,
        heatmap_path=heatmap_path,
        overlay_path=overlay_path,
        confidence_map_path=conf_path,
        original_width=w,
        original_height=h,
        mask_threshold=float(threshold),
        manipulated_area_ratio=round(manipulated_area, 6),
        mean_anomaly_score=round(mean_score, 6),
        max_anomaly_score=round(max_score, 6),
        regions=regions,
    )
