"""Automated tests for manipulation detection inference, validation, and API contract."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

MEMBER2_ROOT = Path(__file__).resolve().parents[1]
if str(MEMBER2_ROOT) not in sys.path:
    sys.path.insert(0, str(MEMBER2_ROOT))

from src.dataset import (
    compute_dataset_statistics,
    discover_dataset,
    generate_synthetic_smoke_dataset,
    stratified_split,
)
from src.inference import (
    ManipulationDetectorAdapter,
    TruForDetector,
    detect_manipulation,
    get_detector,
)
from src.preprocessing import (
    ImageValidationError,
    load_and_validate_image,
    resize_for_inference,
)


def _create_image(path: Path, size: tuple[int, int] = (256, 192), fmt: str = "PNG") -> Path:
    rng = np.random.default_rng(123)
    arr = rng.integers(20, 230, size=(size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format=fmt)
    return path


def test_missing_image_returns_structured_error(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.png"
    res = detect_manipulation(missing, output_dir=tmp_path / "out")

    assert res["status"] == "failed"
    assert res["prediction"] is None
    assert res["confidence"] is None
    assert res["localization_available"] is False
    assert res["error"] is not None
    assert "invalid_image" in res["error"]
    # Must be JSON-serializable
    json.dumps(res)


def test_invalid_file_format_rejected(tmp_path: Path) -> None:
    bad_ext = tmp_path / "document.txt"
    bad_ext.write_text("not an image", encoding="utf-8")

    res = detect_manipulation(bad_ext, output_dir=tmp_path / "out")
    assert res["status"] == "failed"
    assert res["localization_available"] is False
    assert "Unsupported file extension" in res["error"]


def test_corrupted_image_rejected(tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"\xff\xd8\xff\xe0corrupted-garbage-bytes")

    res = detect_manipulation(corrupt, output_dir=tmp_path / "out")
    assert res["status"] == "failed"
    assert res["prediction"] is None
    assert "invalid_image" in res["error"]


def test_model_loading_failure_reported_unavailable(tmp_path: Path) -> None:
    img_path = _create_image(tmp_path / "sample.png")
    fake_detector = TruForDetector(weights_path=tmp_path / "missing_weights.pth.tar")

    assert fake_detector.is_available() is False
    res = detect_manipulation(img_path, output_dir=tmp_path / "out", detector=fake_detector)

    assert res["status"] == "unavailable"
    assert res["prediction"] is None
    assert res["confidence"] is None
    assert res["localization_available"] is False
    assert res["error"] is not None
    json.dumps(res)


def test_different_image_dimensions_and_preprocessing(tmp_path: Path) -> None:
    for w, h in [(64, 64), (320, 240), (513, 319)]:
        img_path = _create_image(tmp_path / f"img_{w}x{h}.png", size=(w, h))
        loaded = load_and_validate_image(img_path)
        assert loaded.original_width == w
        assert loaded.original_height == h

        resized, was_resized = resize_for_inference(loaded.image, max_side=256, divisor=16)
        rw, rh = resized.size
        assert rw % 16 == 0 and rh % 16 == 0
        if max(w, h) > 256 or w % 16 != 0 or h % 16 != 0:
            assert was_resized is True


def test_dataset_pipeline_discovery_split_and_stats(tmp_path: Path) -> None:
    ds_root = generate_synthetic_smoke_dataset(tmp_path / "synth", count_per_class=4, seed=7)
    records = discover_dataset(ds_root, dataset_name="synth_test")
    assert len(records) == 8

    split_records = stratified_split(records, train_ratio=0.5, val_ratio=0.25, test_ratio=0.25, seed=7)
    assert len(split_records) == 8
    assert all(r.split in {"train", "val", "test"} for r in split_records)

    stats = compute_dataset_statistics(split_records)
    assert stats["total_images"] == 8
    assert stats["manipulated_with_masks"] == 4
    assert stats["class_distribution"] == {"authentic": 4, "manipulated": 4}


def test_real_model_inference_and_response_schema(tmp_path: Path) -> None:
    detector = get_detector()
    if not detector.is_available():
        pytest.skip("Pretrained TruFor weights not present locally.")

    ds_root = generate_synthetic_smoke_dataset(tmp_path / "smoke", count_per_class=1, seed=42)
    auth_img = next((ds_root / "authentic").glob("*.jpg"))
    tamp_img = next((ds_root / "tampered").glob("*.jpg"))

    for label, img_path in [("auth", auth_img), ("tamp", tamp_img)]:
        orig_bytes = img_path.read_bytes()
        res = detect_manipulation(
            img_path,
            output_dir=tmp_path / "out",
            analysis_id=f"test_{label}",
        )
        # Original image must never be modified
        assert img_path.read_bytes() == orig_bytes

        # Required keys from both prompt spec and integration_contract.md
        for key in (
            "model_name",
            "model_version",
            "task",
            "status",
            "prediction",
            "confidence",
            "localization_available",
            "mask_path",
            "heatmap_path",
            "overlay_path",
            "processing_time_ms",
            "error",
        ):
            assert key in res

        assert res["status"] == "success"
        assert res["prediction"] in {"authentic", "manipulated"}
        assert 0.0 <= res["confidence"] <= 1.0
        assert res["localization_available"] is True
        assert res["processing_time_ms"] >= 0
        assert Path(res["mask_path"]).is_file()
        assert Path(res["heatmap_path"]).is_file()
        assert Path(res["overlay_path"]).is_file()
        json.dumps(res)

    # Verify adapter interface matches backend/app/services/manipulation_detector.py
    adapter = ManipulationDetectorAdapter(outputs_dir=tmp_path / "adapter_out")
    assert adapter.is_available() is True
    adapted = adapter.predict(tamp_img, analysis_id="adapter_test")
    assert adapted["task"] == "manipulation"
    assert adapted["status"] == "success"
    assert adapted["localization_available"] is True
