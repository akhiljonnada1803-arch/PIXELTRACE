from datetime import datetime, timedelta, timezone
import io
from pathlib import Path
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.api import dependencies
from app.core.config import Settings
from app.detectors.ai_detector import AIDetector
from app.detectors.manipulation_detector import ManipulationDetector
from app.main import create_app
from app.models.database import InvestigationRecord
from app.services.forensic_service import ForensicService
from app.services.image_service import ImageService
from app.services.model_service import ModelService
from app.services.report_service import ReportService
from app.storage.analysis_store import AnalysisStore
from app.storage.file_store import FileStore
from app.storage.retention import RetentionService


def _synthetic_photo_with_exif() -> bytes:
    """Synthetic JPEG fixture with camera EXIF metadata."""
    rng = np.random.default_rng(7)
    arr = rng.integers(30, 220, size=(64, 64, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    exif = Image.Exif()
    exif[0x010F] = "SyntheticCam"  # Make
    exif[0x0110] = "SC-100"        # Model
    exif[0x9003] = "2026:12:22 10:00:00"  # DateTimeOriginal
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92, exif=exif.tobytes())
    return buf.getvalue()


def _synthetic_png_no_exif() -> bytes:
    """Synthetic PNG fixture without EXIF metadata."""
    arr = np.full((48, 48, 3), 128, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _synthetic_recompressed_jpeg() -> bytes:
    """Synthetic JPEG saved twice at different qualities."""
    rng = np.random.default_rng(99)
    arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    buf1 = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf1, format="JPEG", quality=50)
    buf1.seek(0)
    buf2 = io.BytesIO()
    with Image.open(buf1) as img1:
        img1.save(buf2, format="JPEG", quality=95)
    return buf2.getvalue()


def _install_mock_ai(weights_dir: Path, label: str, confidence: float) -> None:
    (weights_dir / "model.pt").write_bytes(b"mock-weights")
    (weights_dir / "predictor.py").write_text(
        f"""
def predict(image_path, weights_path, analysis_id, device="cpu"):
    return {{
        "model_name": "mock-ai-detector",
        "model_version": "1.0.0",
        "task": "ai_generation",
        "status": "success",
        "prediction": "{label}",
        "confidence": {confidence},
        "localization_available": False,
    }}
""",
        encoding="utf-8",
    )


def _install_mock_manip(weights_dir: Path, label: str, confidence: float, with_loc: bool = False) -> None:
    (weights_dir / "model.pth").write_bytes(b"mock-weights")
    (weights_dir / "predictor.py").write_text(
        f"""
from PIL import Image
def predict(image_path, weights_path, analysis_id, outputs_dir, device="cpu"):
    mask_rel = None
    heat_rel = None
    loc = {with_loc}
    if loc:
        out_dir = outputs_dir / analysis_id
        out_dir.mkdir(parents=True, exist_ok=True)
        Image.new("L", (32, 32), 255).save(out_dir / "mask.png")
        Image.new("RGB", (32, 32), (255, 0, 0)).save(out_dir / "heatmap.png")
        mask_rel = f"{{analysis_id}}/mask.png"
        heat_rel = f"{{analysis_id}}/heatmap.png"
    return {{
        "model_name": "mock-manip-detector",
        "model_version": "1.0.0",
        "task": "manipulation",
        "status": "success",
        "prediction": "{label}",
        "confidence": {confidence},
        "localization_available": loc,
        "mask_path": mask_rel,
        "heatmap_path": heat_rel,
    }}
""",
        encoding="utf-8",
    )


@pytest.fixture()
def e2e_env(tmp_path: Path):
    s = Settings(
        DATA_DIR=tmp_path / "data",
        OUTPUTS_DIR=tmp_path / "outputs",
        REPORTS_DIR=tmp_path / "reports",
        MODELS_DIR=tmp_path / "models",
        MAX_UPLOAD_SIZE_MB=2,
        RETENTION_DAYS=7,
    )
    (s.MODELS_DIR / "ai_detector").mkdir(parents=True, exist_ok=True)
    (s.MODELS_DIR / "manipulation_detector").mkdir(parents=True, exist_ok=True)

    file_store = FileStore(s.DATA_DIR)
    analysis_store = AnalysisStore(s.db_path)
    image_service = ImageService(settings=s, file_store=file_store)
    ai_detector = AIDetector(s.MODELS_DIR / "ai_detector", s.OUTPUTS_DIR, device="cpu")
    manip_detector = ManipulationDetector(s.MODELS_DIR / "manipulation_detector", s.OUTPUTS_DIR, device="cpu")
    manip_detector._member2_adapter = None
    manip_detector._member2_checked = True
    model_service = ModelService(ai_detector=ai_detector, manipulation_detector=manip_detector)
    forensic_service = ForensicService(settings=s)
    report_service = ReportService(settings=s)

    app = create_app()
    app.dependency_overrides[dependencies.get_settings] = lambda: s
    app.dependency_overrides[dependencies.get_file_store] = lambda: file_store
    app.dependency_overrides[dependencies.get_analysis_store] = lambda: analysis_store
    app.dependency_overrides[dependencies.get_image_service] = lambda: image_service
    app.dependency_overrides[dependencies.get_ai_detector] = lambda: ai_detector
    app.dependency_overrides[dependencies.get_manipulation_detector] = lambda: manip_detector
    app.dependency_overrides[dependencies.get_model_service] = lambda: model_service
    app.dependency_overrides[dependencies.get_forensic_service] = lambda: forensic_service
    app.dependency_overrides[dependencies.get_report_service] = lambda: report_service

    return TestClient(app), s, analysis_store


def test_scenario_1_ordinary_photograph_with_mocked_authentic_models(e2e_env) -> None:
    client, s, _ = e2e_env
    _install_mock_ai(s.MODELS_DIR / "ai_detector", "real", 0.92)
    _install_mock_manip(s.MODELS_DIR / "manipulation_detector", "authentic", 0.91)

    res = client.post("/api/analyze", files={"file": ("photo.jpg", _synthetic_photo_with_exif(), "image/jpeg")})
    assert res.status_code == 200
    body = res.json()
    assert body["metadata"]["has_exif"] is True
    assert body["metadata"]["camera_make"] == "SyntheticCam"
    assert body["overall_assessment"] == "likely_authentic"
    assert body["uncertainty_level"] == "low"


def test_scenario_2_ai_generated_image(e2e_env) -> None:
    client, s, _ = e2e_env
    _install_mock_ai(s.MODELS_DIR / "ai_detector", "ai_generated", 0.94)
    _install_mock_manip(s.MODELS_DIR / "manipulation_detector", "authentic", 0.85)

    res = client.post("/api/analyze", files={"file": ("synth.png", _synthetic_png_no_exif(), "image/png")})
    assert res.status_code == 200
    body = res.json()
    assert body["ai_assessment"] == "likely_ai_generated"
    assert body["overall_assessment"] == "likely_ai_generated"


def test_scenario_3_manipulated_photograph_with_localization(e2e_env) -> None:
    client, s, _ = e2e_env
    _install_mock_ai(s.MODELS_DIR / "ai_detector", "real", 0.88)
    _install_mock_manip(s.MODELS_DIR / "manipulation_detector", "manipulated", 0.89, with_loc=True)

    res = client.post("/api/analyze", files={"file": ("tampered.jpg", _synthetic_photo_with_exif(), "image/jpeg")})
    assert res.status_code == 200
    body = res.json()
    aid = body["analysis_id"]
    assert body["overall_assessment"] == "likely_manipulated"
    assert body["manipulation_detection"]["localization_available"] is True
    assert "manipulation_heatmap" in body["artifacts"]

    hm = client.get(f"/api/analysis/{aid}/artifacts/manipulation_heatmap")
    assert hm.status_code == 200
    assert hm.headers["content-type"] == "image/png"


def test_scenario_4_and_5_missing_exif_and_recompressed_jpeg(e2e_env) -> None:
    client, _, _ = e2e_env

    # Scenario 4: Missing EXIF
    res_no_exif = client.post("/api/analyze", files={"file": ("no_exif.png", _synthetic_png_no_exif(), "image/png")})
    assert res_no_exif.status_code == 200
    body4 = res_no_exif.json()
    assert body4["metadata"]["has_exif"] is False
    assert any(f["indicator_name"] == "EXIF Metadata Presence" for f in body4["forensic_findings"])

    # Scenario 5: Recompressed JPEG
    res_recomp = client.post("/api/analyze", files={"file": ("recomp.jpg", _synthetic_recompressed_jpeg(), "image/jpeg")})
    assert res_recomp.status_code == 200
    body5 = res_recomp.json()
    modules = {f["module"] for f in body5["forensic_findings"]}
    assert {"ela", "compression", "noise", "metadata", "hashing"}.issubset(modules)


def test_scenario_6_conflicting_model_predictions(e2e_env) -> None:
    client, s, _ = e2e_env
    _install_mock_ai(s.MODELS_DIR / "ai_detector", "ai_generated", 0.90)
    _install_mock_manip(s.MODELS_DIR / "manipulation_detector", "manipulated", 0.85)

    res = client.post("/api/analyze", files={"file": ("conflict.png", _synthetic_png_no_exif(), "image/png")})
    assert res.status_code == 200
    body = res.json()
    assert body["ai_assessment"] == "likely_ai_generated"
    assert body["manipulation_assessment"] == "likely_manipulated"
    assert body["uncertainty_level"] == "moderate"
    assert len(body["evidence_fusion"]["contradictory_indicators"]) >= 1


def test_scenario_7_8_9_10_partial_missing_unavailable_and_invalid(e2e_env) -> None:
    client, s, _ = e2e_env

    # Scenario 9: Both models unavailable
    res9 = client.post("/api/analyze", files={"file": ("both_unavail.png", _synthetic_png_no_exif(), "image/png")})
    assert res9.status_code == 200
    assert res9.json()["overall_assessment"] == "inconclusive"
    assert res9.json()["uncertainty_level"] == "high"

    # Scenario 10: Invalid image upload
    res10 = client.post("/api/analyze", files={"file": ("bad.png", b"corrupted", "image/png")})
    assert res10.status_code == 400

    # Scenario 7: Missing AI detector, Manipulation detector available
    _install_mock_manip(s.MODELS_DIR / "manipulation_detector", "manipulated", 0.86)
    res7 = client.post("/api/analyze", files={"file": ("no_ai.jpg", _synthetic_photo_with_exif(), "image/jpeg")})
    assert res7.status_code == 200
    assert res7.json()["ai_detection"]["status"] == "unavailable"
    assert res7.json()["manipulation_detection"]["status"] == "success"
    assert res7.json()["overall_assessment"] == "likely_manipulated"


def test_scenario_8_missing_manipulation_detector(e2e_env) -> None:
    client, s, _ = e2e_env
    _install_mock_ai(s.MODELS_DIR / "ai_detector", "ai_generated", 0.91)

    res8 = client.post("/api/analyze", files={"file": ("no_manip.png", _synthetic_png_no_exif(), "image/png")})
    assert res8.status_code == 200
    assert res8.json()["ai_detection"]["status"] == "success"
    assert res8.json()["manipulation_detection"]["status"] == "unavailable"
    assert res8.json()["overall_assessment"] == "likely_ai_generated"


def test_retention_policy_purges_only_expired_non_active(e2e_env) -> None:
    client, s, store = e2e_env
    r1 = client.post("/api/analyze", files={"file": ("old.png", _synthetic_png_no_exif(), "image/png")})
    r2 = client.post("/api/analyze", files={"file": ("recent.png", _synthetic_png_no_exif(), "image/png")})
    old_id = r1.json()["analysis_id"]
    recent_id = r2.json()["analysis_id"]
    assert client.get(f"/api/analysis/{old_id}/report").status_code == 200

    # Backdate old_id in SQLite to 30 days ago
    with store.SessionLocal() as session:
        rec = session.get(InvestigationRecord, old_id)
        assert rec is not None
        rec.created_at = datetime.now(timezone.utc) - timedelta(days=30)
        session.commit()

    purged = RetentionService(s, store).purge_expired()
    assert purged == 1
    assert store.get(old_id) is None
    assert store.get(recent_id) is not None
    assert not (s.OUTPUTS_DIR / old_id).exists()
    assert not (s.REPORTS_DIR / f"pixeltrace-{old_id}.pdf").exists()
