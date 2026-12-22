"""Automated tests for cross-dataset generalization adapters and reporting."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

MEMBER2_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MEMBER2_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from member2.training.cross_dataset_eval import (
    _save_pr_curve,
    _save_roc_curve,
    prepare_external_dataset_adapter,
    run_cross_dataset_pipeline,
)


def _write_rgb(path: Path, size: tuple[int, int] = (64, 64), color: tuple[int, int, int] = (100, 120, 140)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path)


def _write_mask(path: Path, size: tuple[int, int] = (64, 64)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((size[1], size[0]), dtype=np.uint8)
    arr[16:48, 16:48] = 255
    Image.fromarray(arr, mode="L").save(path)


def test_absent_datasets_reported_honestly(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    payload = run_cross_dataset_pipeline(
        datasets_root=tmp_path / "empty_datasets",
        manifests_dir=tmp_path / "manifests",
        results_dir=results_dir,
    )
    assert payload["status"] == "awaiting_external_datasets"
    assert payload["external_datasets"]["casia2"]["status"] == "absent"
    assert payload["external_datasets"]["columbia"]["status"] == "absent"
    assert payload["evaluations"] == {}
    assert (results_dir / "cross_dataset_report.json").is_file()
    assert (results_dir / "cross_dataset_report.md").is_file()


def test_casia2_and_columbia_adapters_discover_and_validate(tmp_path: Path) -> None:
    ds_root = tmp_path / "datasets"
    manifests_dir = tmp_path / "manifests"

    # CASIA 2.0 layout: Au/, Tp/, Gt/
    for i in range(2):
        _write_rgb(ds_root / "CASIA2" / "Au" / f"Au_nat_{1000+i}.jpg", color=(50 + i * 20, 80, 120))
        _write_rgb(ds_root / "CASIA2" / "Tp" / f"Tp_D_nat_{2000+i}.jpg", color=(90 + i * 20, 40, 150))
        _write_mask(ds_root / "CASIA2" / "Gt" / f"Tp_D_nat_{2000+i}_gt.png")

    casia_info = prepare_external_dataset_adapter("casia2", ds_root, manifests_dir)
    assert casia_info["status"] == "ready"
    assert casia_info["usable_samples"] == 4
    assert casia_info["leakage_check"]["leakage_free"] is True
    assert Path(casia_info["manifest_path"]).is_file()

    # Columbia layout: 4cam_auth/, 4cam_splc/, edgemask/
    for i in range(2):
        _write_rgb(ds_root / "Columbia" / "4cam_auth" / f"cam_auth_{i}.tif", color=(40 + i * 30, 90, 130))
        _write_rgb(ds_root / "Columbia" / "4cam_splc" / f"cam_splc_{i}.tif", color=(120 + i * 15, 60, 110))
        _write_mask(ds_root / "Columbia" / "edgemask" / f"cam_splc_{i}_edgemask.png")

    col_info = prepare_external_dataset_adapter("columbia", ds_root, manifests_dir)
    assert col_info["status"] == "ready"
    assert col_info["usable_samples"] == 4
    assert col_info["leakage_check"]["leakage_free"] is True
    assert Path(col_info["manifest_path"]).is_file()


def test_roc_and_pr_curve_generation(tmp_path: Path) -> None:
    pre = [{"label": 0, "score": 0.2}, {"label": 0, "score": 0.4}, {"label": 1, "score": 0.7}, {"label": 1, "score": 0.9}]
    fine = [{"label": 0, "score": 0.1}, {"label": 0, "score": 0.3}, {"label": 1, "score": 0.8}, {"label": 1, "score": 0.95}]
    roc_p = _save_roc_curve(pre, fine, tmp_path / "roc.png", "ROC Test")
    pr_p = _save_pr_curve(pre, fine, tmp_path / "pr.png", "PR Test")
    assert roc_p is not None and Path(roc_p).is_file()
    assert pr_p is not None and Path(pr_p).is_file()
