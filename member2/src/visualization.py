"""Forensic visualization utilities for evaluation reports and sample panels."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from PIL import Image

from .localization import create_binary_mask, create_heatmap, create_overlay


def save_confusion_matrix_plot(
    cm: np.ndarray,
    output_path: Path,
    class_names: Sequence[str] = ("Authentic", "Manipulated"),
    title: str = "PIXELTRACE Manipulation Detection Confusion Matrix",
) -> Path:
    """Save a publication-style confusion matrix PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cm = np.asarray(cm, dtype=np.int64)
    fig, ax = plt.subplots(figsize=(5.5, 4.8), dpi=150)
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True Label",
        xlabel="Predicted Label",
        title=title,
    )

    thresh = cm.max() / 2.0 if cm.size > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(int(cm[i, j]), "d"),
                ha="center",
                va="center",
                fontsize=13,
                fontweight="bold",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_localization_panel(
    original_rgb: np.ndarray,
    prob_map: np.ndarray,
    output_path: Path,
    gt_mask: Optional[np.ndarray] = None,
    threshold: float = 0.5,
    title: Optional[str] = None,
    prediction_label: Optional[str] = None,
    confidence: Optional[float] = None,
) -> Path:
    """Save a multi-panel forensic localization comparison figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    heatmap_rgb = create_heatmap(prob_map)
    overlay_rgb = create_overlay(original_rgb, prob_map, alpha=0.45, heatmap_rgb=heatmap_rgb)
    pred_mask = create_binary_mask(prob_map, threshold=threshold)

    panels = [("Original Image", original_rgb, None)]
    if gt_mask is not None:
        gt_u8 = (np.asarray(gt_mask) > 0).astype(np.uint8) * 255
        panels.append(("Ground Truth Mask", gt_u8, "gray"))
    panels.extend(
        [
            ("Anomaly Heatmap", heatmap_rgb, None),
            ("Overlay", overlay_rgb, None),
            (f"Predicted Mask (t={threshold:.2f})", pred_mask, "gray"),
        ]
    )

    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.8), dpi=130)
    if len(panels) == 1:
        axes = [axes]

    for ax, (label, img, cmap) in zip(axes, panels):
        ax.imshow(img, cmap=cmap, vmin=0 if cmap == "gray" else None, vmax=255 if cmap == "gray" else None)
        ax.set_title(label, fontsize=10, fontweight="bold")
        ax.axis("off")

    if title or prediction_label is not None:
        parts = []
        if title:
            parts.append(title)
        if prediction_label is not None:
            parts.append(f"Pred: {prediction_label}")
        if confidence is not None:
            parts.append(f"Score: {confidence:.4f}")
        fig.suptitle(" | ".join(parts), fontsize=11, fontweight="bold")

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_score_distribution_plot(
    authentic_scores: Sequence[float],
    manipulated_scores: Sequence[float],
    output_path: Path,
    threshold: float = 0.5,
) -> Path:
    """Save a histogram comparing manipulation scores for authentic vs manipulated samples."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=140)
    bins = np.linspace(0.0, 1.0, 21)

    if authentic_scores:
        ax.hist(authentic_scores, bins=bins, alpha=0.65, label=f"Authentic (n={len(authentic_scores)})", color="#2a9d8f")
    if manipulated_scores:
        ax.hist(manipulated_scores, bins=bins, alpha=0.65, label=f"Manipulated (n={len(manipulated_scores)})", color="#e76f51")

    ax.axvline(threshold, color="#264653", linestyle="--", linewidth=1.5, label=f"Threshold ({threshold:.2f})")
    ax.set_xlabel("Model Manipulation Score")
    ax.set_ylabel("Count")
    ax.set_title("PIXELTRACE Score Distribution")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_rgb_png(array: np.ndarray, output_path: Path) -> Path:
    """Utility to write an RGB uint8 numpy array to PNG."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array, mode="RGB").save(output_path, format="PNG")
    return output_path
