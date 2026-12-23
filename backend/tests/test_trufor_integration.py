"""Unit & integration tests for Member 2 TruFor bridge and backend ManipulationDetector.

NOTE: These tests use synthetic/mocked `myEncoderDecoder` stubs and temporary weights
to verify checkpoint loading, error handling, and localization artifact mapping without
requiring the external official TruFor_repo or 249 MB trufor.pth.tar download.
"""

from pathlib import Path
import sys
from PIL import Image
import pytest
import torch

from app.core.config import REPO_ROOT
from app.detectors.manipulation_detector import ManipulationDetector

if str(REPO_ROOT.resolve()) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT.resolve()))

from member2.src.inference import ManipulationDetectorAdapter, TruForDetector, detect_manipulation  # noqa: E402


def _write_sample_image(path: Path, size: tuple[int, int] = (48, 32)) -> Path:
    Image.new("RGB", size, color=(90, 130, 170)).save(path, format="PNG")
    return path


def _create_stub_trufor_src(src_dir: Path) -> None:
    """Create a minimal TruFor_repo/test_docker/src stub matching ConfCMX signature."""
    cmx_dir = src_dir / "models" / "cmx"
    cmx_dir.mkdir(parents=True, exist_ok=True)
    (src_dir / "models" / "__init__.py").write_text("", encoding="utf-8")
    (cmx_dir / "__init__.py").write_text("", encoding="utf-8")
    (src_dir / "trufor.yaml").write_text("MODEL:\n  NAME: detconfcmx\n", encoding="utf-8")
    (cmx_dir / "builder_np_conf.py").write_text(
        """
import torch
import torch.nn as nn

class myEncoderDecoder(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.conv = nn.Conv2d(3, 2, kernel_size=1)
        self.conf_head = nn.Conv2d(3, 1, kernel_size=1)
        self.det_bias = nn.Parameter(torch.tensor([2.5]))  # sigmoid(2.5) ~ 0.924

    def forward(self, x):
        pred = self.conv(x)
        conf = self.conf_head(x)
        det = self.det_bias.view(1, 1)
        return pred, conf, det, None
""",
        encoding="utf-8",
    )


def test_trufor_missing_checkpoint_and_missing_source(tmp_path: Path) -> None:
    src_dir = tmp_path / "TruFor_repo" / "test_docker" / "src"
    _create_stub_trufor_src(src_dir)
    missing_weights = tmp_path / "missing_trufor.pth.tar"

    # 1. Source exists, checkpoint missing
    det_no_weights = TruForDetector(weights_path=missing_weights, trufor_src_dir=src_dir, device="cpu")
    assert det_no_weights.is_available() is False
    with pytest.raises(FileNotFoundError):
        det_no_weights.load()

    # 2. Checkpoint exists, source missing
    valid_dummy_weights = tmp_path / "trufor.pth.tar"
    valid_dummy_weights.write_bytes(b"placeholder")
    det_no_src = TruForDetector(
        weights_path=valid_dummy_weights,
        trufor_src_dir=tmp_path / "nonexistent_src",
        device="cpu",
    )
    assert det_no_src.is_available() is False
    with pytest.raises(FileNotFoundError):
        det_no_src.load()


def test_trufor_invalid_checkpoint_returns_failed(tmp_path: Path) -> None:
    src_dir = tmp_path / "TruFor_repo" / "test_docker" / "src"
    _create_stub_trufor_src(src_dir)
    corrupt_weights = tmp_path / "corrupt.pth.tar"
    corrupt_weights.write_bytes(b"not-a-valid-pytorch-checkpoint")

    det = TruForDetector(weights_path=corrupt_weights, trufor_src_dir=src_dir, device="cpu")
    assert det.is_available() is True

    with pytest.raises(RuntimeError):
        det.load()

    img = _write_sample_image(tmp_path / "sample.png")
    res = detect_manipulation(img, output_dir=tmp_path / "outputs", analysis_id="badckpt01", detector=det)
    assert res["status"] == "failed"
    assert res["localization_available"] is False
    assert res["error"] is not None


def test_trufor_valid_stub_weights_inference_and_backend_adapter(tmp_path: Path) -> None:
    # Ensure cached stub module doesn't collide across tests
    sys.modules.pop("models.cmx.builder_np_conf", None)
    sys.modules.pop("models.cmx", None)
    sys.modules.pop("models", None)

    src_dir = tmp_path / "TruFor_repo" / "test_docker" / "src"
    _create_stub_trufor_src(src_dir)

    # Import stub model to generate a valid strict=True checkpoint
    sys.path.insert(0, str(src_dir))
    try:
        from models.cmx.builder_np_conf import myEncoderDecoder

        stub_model = myEncoderDecoder()
        weights_path = tmp_path / "trufor.pth.tar"
        torch.save({"state_dict": stub_model.state_dict()}, weights_path)
    finally:
        sys.path.remove(str(src_dir))
        sys.modules.pop("models.cmx.builder_np_conf", None)
        sys.modules.pop("models.cmx", None)
        sys.modules.pop("models", None)

    outputs_dir = tmp_path / "outputs"
    weights_dir = tmp_path / "weights_dir"
    weights_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    trufor = TruForDetector(weights_path=weights_path, trufor_src_dir=src_dir, device="cpu")
    assert trufor.is_available() is True

    m2_adapter = ManipulationDetectorAdapter(outputs_dir=outputs_dir, detector=trufor)
    backend_detector = ManipulationDetector(weights_dir=weights_dir, outputs_dir=outputs_dir, device="cpu")
    backend_detector._member2_adapter = m2_adapter
    backend_detector._member2_checked = True

    img = _write_sample_image(tmp_path / "input.png", size=(48, 32))
    out = backend_detector.predict(img, "trufor_test_01")

    assert out.status == "success"
    assert out.prediction == "manipulated"
    assert out.confidence is not None and 0.0 <= out.confidence <= 1.0
    assert out.localization_available is True
    assert out.mask_path == "trufor_test_01/manipulation_mask.png"
    assert out.heatmap_path == "trufor_test_01/manipulation_heatmap.png"
    assert (outputs_dir / out.mask_path).is_file()
    assert (outputs_dir / out.heatmap_path).is_file()

    # Verify generated mask aligns to original (48, 32)
    with Image.open(outputs_dir / out.mask_path) as mask_img:
        assert mask_img.size == (48, 32)


def test_authentic_score_converted_to_predicted_class_confidence(tmp_path: Path) -> None:
    from app.services.evidence_fusion import EvidenceFusionEngine
    from app.models.schemas import AssessmentCategory, ModelOutput

    weights_dir = tmp_path / "w"
    outputs_dir = tmp_path / "o"
    weights_dir.mkdir()
    outputs_dir.mkdir()

    class _AuthenticMember2Adapter:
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
                "prediction": "authentic",
                "confidence": 0.17,  # P(manipulated) from TruFor
                "processing_time_ms": 10,
                "localization_available": False,
                "mask_path": None,
                "heatmap_path": None,
                "error": None,
            }

    det = ManipulationDetector(weights_dir=weights_dir, outputs_dir=outputs_dir, device="cpu")
    det._member2_adapter = _AuthenticMember2Adapter()
    det._member2_checked = True

    img = _write_sample_image(tmp_path / "clean.png")
    out = det.predict(img, "auth01")
    assert out.prediction == "authentic"
    assert out.confidence == pytest.approx(0.83, abs=1e-5)

    fusion = EvidenceFusionEngine().fuse(
        ai_result=ModelOutput(model_name="ai", model_version="1", task="ai_generation", status="unavailable"),
        manipulation_result=out,
        forensic_findings=[],
    )
    assert fusion.manipulation_assessment == AssessmentCategory.likely_authentic
