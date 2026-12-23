from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
import pytest
from pydantic import ValidationError

from app.detectors.ai_detector import AIDetector
from app.detectors.base import resolve_inference_device
from app.detectors.manipulation_detector import ManipulationDetector
from app.models.schemas import ModelOutput


def _write_dummy_image(path: Path) -> Path:
    Image.new("RGB", (16, 16), color=(100, 150, 200)).save(path, format="PNG")
    return path


def test_model_output_rejects_nan_inf_and_inconsistent_fields() -> None:
    with pytest.raises(ValidationError):
        ModelOutput(
            model_name="m",
            model_version="1.0",
            task="ai_generation",
            status="success",
            prediction="real",
            confidence=float("nan"),
        )
    with pytest.raises(ValidationError):
        ModelOutput(
            model_name="m",
            model_version="1.0",
            task="ai_generation",
            status="success",
            prediction="real",
            confidence=float("inf"),
        )
    with pytest.raises(ValidationError):
        ModelOutput(
            model_name="m",
            model_version="1.0",
            task="ai_generation",
            status="success",
            prediction="real",
            confidence=1.5,
        )
    with pytest.raises(ValidationError):
        ModelOutput(
            model_name="m",
            model_version="1.0",
            task="manipulation",
            status="success",
            prediction="manipulated",
            localization_available=True,
            mask_path=None,
            heatmap_path=None,
        )


def test_device_resolution() -> None:
    assert resolve_inference_device("cpu") == "cpu"
    assert resolve_inference_device("auto") in ("cpu", "cuda")


def test_ai_detector_mocked_predictor_and_single_load(tmp_path: Path) -> None:
    weights_dir = tmp_path / "ai_detector"
    outputs_dir = tmp_path / "outputs"
    weights_dir.mkdir()
    outputs_dir.mkdir()

    # Missing weights -> unavailable
    detector = AIDetector(weights_dir=weights_dir, outputs_dir=outputs_dir, device="cpu")
    assert detector.is_available() is False
    img_path = _write_dummy_image(tmp_path / "sample.png")
    unavail = detector.predict(img_path, "a1")
    assert unavail.status == "unavailable"
    assert unavail.confidence is None

    # Provide dummy weight + mocked predictor.py counting module loads
    (weights_dir / "model.pt").write_bytes(b"weights")
    (weights_dir / "predictor.py").write_text(
        """
LOAD_COUNT = 1
def predict(image_path, weights_path, analysis_id, device="cpu"):
    return {
        "model_name": "mock-efficientnet-b0",
        "model_version": "1.0.0",
        "task": "ai_generation",
        "status": "success",
        "prediction": "ai_generated",
        "confidence": 0.91,
        "localization_available": False,
    }
""",
        encoding="utf-8",
    )

    assert detector.is_available() is True
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda i: detector.predict(img_path, f"aid_{i}"), range(4)))

    assert all(r.status == "success" and r.prediction == "ai_generated" and r.confidence == 0.91 for r in results)
    assert detector._loaded_predictor.LOAD_COUNT == 1


def test_manipulation_detector_localization_and_bad_score_rejection(tmp_path: Path) -> None:
    weights_dir = tmp_path / "manipulation_detector"
    outputs_dir = tmp_path / "outputs"
    weights_dir.mkdir()
    outputs_dir.mkdir()
    (weights_dir / "model.pth").write_bytes(b"weights")
    img_path = _write_dummy_image(tmp_path / "sample.png")

    # 1. Valid predictor producing mask & heatmap under outputs_dir
    (weights_dir / "predictor.py").write_text(
        """
from PIL import Image
def predict(image_path, weights_path, analysis_id, outputs_dir, device="cpu"):
    out_dir = outputs_dir / analysis_id
    out_dir.mkdir(parents=True, exist_ok=True)
    Image.new("L", (16, 16), 255).save(out_dir / "mask.png")
    Image.new("RGB", (16, 16), (255, 0, 0)).save(out_dir / "heatmap.png")
    return {
        "model_name": "mock-manip",
        "model_version": "1.0.0",
        "task": "manipulation",
        "status": "success",
        "prediction": "manipulated",
        "confidence": 0.87,
        "localization_available": True,
        "mask_path": f"{analysis_id}/mask.png",
        "heatmap_path": f"{analysis_id}/heatmap.png",
    }
""",
        encoding="utf-8",
    )
    detector = ManipulationDetector(weights_dir=weights_dir, outputs_dir=outputs_dir, device="cpu")
    ok = detector.predict(img_path, "m12345678")
    assert ok.status == "success"
    assert ok.localization_available is True
    assert ok.mask_path == "m12345678/mask.png"

    # 2. Predictor returning NaN confidence -> adapter returns failed
    detector._loaded_predictor = None
    (weights_dir / "predictor.py").write_text(
        """
def predict(image_path, weights_path, analysis_id, outputs_dir, device="cpu"):
    return {
        "model_name": "mock-manip",
        "model_version": "1.0.0",
        "task": "manipulation",
        "status": "success",
        "prediction": "manipulated",
        "confidence": float("nan"),
    }
""",
        encoding="utf-8",
    )
    bad_nan = detector.predict(img_path, "m12345679")
    assert bad_nan.status == "failed"
    assert bad_nan.error is not None

    # 3. Predictor returning path traversal in heatmap_path -> adapter returns failed
    detector._loaded_predictor = None
    (weights_dir / "predictor.py").write_text(
        """
def predict(image_path, weights_path, analysis_id, outputs_dir, device="cpu"):
    return {
        "model_name": "mock-manip",
        "model_version": "1.0.0",
        "task": "manipulation",
        "status": "success",
        "prediction": "manipulated",
        "confidence": 0.8,
        "localization_available": True,
        "heatmap_path": "../../etc/passwd",
    }
""",
        encoding="utf-8",
    )
    bad_path = detector.predict(img_path, "m12345680")
    assert bad_path.status == "failed"


def test_manipulation_detector_member2_bridge_normalization(tmp_path: Path) -> None:
    weights_dir = tmp_path / "manipulation_detector"
    outputs_dir = tmp_path / "outputs"
    weights_dir.mkdir()
    outputs_dir.mkdir()

    detector = ManipulationDetector(weights_dir=weights_dir, outputs_dir=outputs_dir, device="cpu")
    img_path = _write_dummy_image(tmp_path / "sample.png")

    # Mock Member 2 adapter returning absolute localization paths
    out_dir = outputs_dir / "mbridge01"
    out_dir.mkdir(parents=True, exist_ok=True)
    abs_mask = out_dir / "manipulation_mask.png"
    abs_heat = out_dir / "manipulation_heatmap.png"
    Image.new("L", (16, 16), 255).save(abs_mask)
    Image.new("RGB", (16, 16), (255, 0, 0)).save(abs_heat)

    class _FakeMember2Adapter:
        model_name = "pixeltrace_manipulation_detector"
        model_version = "trufor-1.0.0"

        def is_available(self) -> bool:
            return True

        def predict(self, image_path: Path, analysis_id: str) -> dict:
            return {
                "model_name": self.model_name,
                "model_version": self.model_version,
                "task": "manipulation",
                "status": "success",
                "prediction": "manipulated",
                "confidence": 0.93,
                "processing_time_ms": 25,
                "localization_available": True,
                "mask_path": abs_mask.as_posix(),
                "heatmap_path": abs_heat.as_posix(),
                "error": None,
            }

    detector._member2_adapter = _FakeMember2Adapter()
    detector._member2_checked = True
    assert detector.is_available() is True

    res = detector.predict(img_path, "mbridge01")
    assert res.status == "success"
    assert res.mask_path == "mbridge01/manipulation_mask.png"
    assert res.heatmap_path == "mbridge01/manipulation_heatmap.png"


def test_ai_detector_recognizes_openfake_subdir_and_cors_origins(tmp_path: Path) -> None:
    from app.core.config import Settings

    weights_dir = tmp_path / "ai_detector"
    openfake_dir = weights_dir / "openfake_swinv2"
    openfake_dir.mkdir(parents=True)
    outputs_dir = tmp_path / "outputs"
    outputs_dir.mkdir()

    # Only nested openfake_swinv2/model.safetensors exists (no top-level Organika weights)
    (openfake_dir / "model.safetensors").write_bytes(b"placeholder")
    (weights_dir / "predictor.py").write_text(
        """
def predict(image_path, weights_path, analysis_id, device="cpu"):
    base_dir = (
        weights_path.parent.parent
        if weights_path.parent.name in {"openfake_swinv2", "siglip2", "siglip2_probe"}
        else weights_path.parent
    )
    return {
        "model_name": "openfake-swinv2-base",
        "model_version": "openfake-t2.0",
        "task": "ai_generation",
        "status": "success",
        "prediction": "real",
        "confidence": 0.90 if (base_dir / "openfake_swinv2" / "model.safetensors").is_file() else 0.0,
        "localization_available": False,
    }
""",
        encoding="utf-8",
    )

    detector = AIDetector(weights_dir=weights_dir, outputs_dir=outputs_dir, device="cpu")
    assert detector.is_available() is True
    out = detector.predict(_write_dummy_image(tmp_path / "img.png"), "of01")
    assert out.status == "success"
    assert out.confidence == pytest.approx(0.90)

    s = Settings(
        CORS_ORIGINS=["http://localhost:5173/"],
        FRONTEND_ORIGIN="https://pixeltrace.vercel.app/, https://alt.vercel.app",
    )
    assert "http://localhost:5173" in s.cors_origins_list
    assert "https://pixeltrace.vercel.app" in s.cors_origins_list
    assert "https://alt.vercel.app" in s.cors_origins_list
    assert all(not o.endswith("/") for o in s.cors_origins_list)

