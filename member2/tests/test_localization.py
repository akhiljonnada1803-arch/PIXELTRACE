"""Automated tests for localization mask alignment, heatmaps, overlays, and metrics."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

MEMBER2_ROOT = Path(__file__).resolve().parents[1]
if str(MEMBER2_ROOT) not in sys.path:
    sys.path.insert(0, str(MEMBER2_ROOT))

from src.evaluation import (
    compute_binary_confusion_matrix,
    compute_detection_metrics,
    compute_localization_metrics_single,
)
from src.localization import (
    create_binary_mask,
    create_heatmap,
    create_overlay,
    save_localization_outputs,
)
from src.visualization import (
    save_confusion_matrix_plot,
    save_localization_panel,
    save_score_distribution_plot,
)


def test_localization_outputs_match_original_dimensions(tmp_path: Path) -> None:
    h, w = 213, 347  # deliberately non-multiple-of-16 odd dimensions
    rng = np.random.default_rng(0)
    original_rgb = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
    original_copy = original_rgb.copy()

    # Simulated smaller probability map (e.g. from resized inference)
    prob_map = np.zeros((100, 150), dtype=np.float32)
    prob_map[20:60, 40:100] = 0.92
    conf_map = np.full((100, 150), 0.75, dtype=np.float32)

    artifacts = save_localization_outputs(
        original_rgb=original_rgb,
        prob_map=prob_map,
        output_dir=tmp_path / "loc",
        file_prefix="sample_01",
        confidence_map=conf_map,
        threshold=0.5,
    )

    # Source array untouched
    assert np.array_equal(original_rgb, original_copy)

    # All outputs exist and match exact (W, H)
    for p in (artifacts.mask_path, artifacts.heatmap_path, artifacts.overlay_path, artifacts.confidence_map_path):
        assert p is not None and p.is_file()
        with Image.open(p) as im:
            assert im.size == (w, h), f"{p.name} size {im.size} != {(w, h)}"

    assert 0.0 < artifacts.manipulated_area_ratio < 1.0
    assert artifacts.max_anomaly_score > 0.8


def test_binary_mask_and_overlay_shapes() -> None:
    prob = np.array([[0.1, 0.4], [0.5, 0.9]], dtype=np.float32)
    mask = create_binary_mask(prob, threshold=0.5)
    assert mask.dtype == np.uint8
    assert mask.tolist() == [[0, 0], [255, 255]]

    heatmap = create_heatmap(prob)
    assert heatmap.shape == (2, 2, 3)
    assert heatmap.dtype == np.uint8

    orig = np.full((2, 2, 3), 128, dtype=np.uint8)
    overlay = create_overlay(orig, prob, alpha=0.5)
    assert overlay.shape == orig.shape
    assert overlay.dtype == np.uint8


def test_evaluation_metrics_exactness() -> None:
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 1]
    cm = compute_binary_confusion_matrix(y_true, y_pred)
    assert cm.tolist() == [[1, 1], [0, 2]]

    det = compute_detection_metrics(y_true, y_pred, y_scores=[0.1, 0.6, 0.8, 0.9])
    assert det["accuracy"] == 0.75
    assert det["recall"] == 1.0
    assert abs(det["precision"] - (2 / 3)) < 1e-5
    assert det["roc_auc"] == 1.0

    gt = np.array([[1, 1], [0, 0]], dtype=np.uint8)
    pr = np.array([[1, 0], [1, 0]], dtype=np.uint8)
    loc = compute_localization_metrics_single(gt, pr)
    # TP=1, FP=1, FN=1 => IoU=1/3, Dice=2/4=0.5, Prec=0.5, Rec=0.5
    assert abs(loc["iou"] - (1 / 3)) < 1e-5
    assert abs(loc["dice"] - 0.5) < 1e-5
    assert abs(loc["pixel_precision"] - 0.5) < 1e-5
    assert abs(loc["pixel_recall"] - 0.5) < 1e-5


def test_visualization_plots_generated(tmp_path: Path) -> None:
    cm = np.array([[3, 1], [0, 4]])
    cm_path = save_confusion_matrix_plot(cm, tmp_path / "cm.png")
    assert cm_path.is_file() and cm_path.stat().st_size > 1000

    orig = np.full((64, 64, 3), 100, dtype=np.uint8)
    prob = np.zeros((64, 64), dtype=np.float32)
    prob[16:48, 16:48] = 0.9
    gt = (prob > 0.5).astype(np.uint8)
    panel_path = save_localization_panel(
        original_rgb=orig,
        prob_map=prob,
        gt_mask=gt,
        output_path=tmp_path / "panel.png",
        title="Unit Test Panel",
        prediction_label="manipulated",
        confidence=0.9,
    )
    assert panel_path.is_file() and panel_path.stat().st_size > 1000

    dist_path = save_score_distribution_plot([0.1, 0.2], [0.8, 0.9], tmp_path / "dist.png")
    assert dist_path.is_file() and dist_path.stat().st_size > 1000
