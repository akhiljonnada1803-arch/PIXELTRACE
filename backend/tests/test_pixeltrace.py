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
from app.forensics.compression import analyze_compression
from app.forensics.ela import analyze_ela
from app.forensics.hashing import analyze_hash, sha256_bytes
from app.forensics.metadata import extract_metadata
from app.forensics.noise import analyze_noise
from app.main import create_app
from app.models.schemas import (
    AssessmentCategory,
    ForensicFinding,
    ModelOutput,
    SeverityLevel,
    UncertaintyLevel,
)
from app.services.evidence_fusion import EvidenceFusionEngine
from app.services.forensic_service import ForensicService
from app.services.image_service import ImageService
from app.services.model_service import ModelService
from app.services.report_service import ReportService
from app.storage.analysis_store import AnalysisStore
from app.storage.file_store import FileStore


def _make_sample_image(fmt: str = "JPEG", size: tuple[int, int] = (64, 64)) -> bytes:
    rng = np.random.default_rng(42)
    arr = rng.integers(0, 255, size=(size[1], size[0], 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture()
def test_env(tmp_path: Path):
    test_settings = Settings(
        DATA_DIR=tmp_path / "data",
        OUTPUTS_DIR=tmp_path / "outputs",
        REPORTS_DIR=tmp_path / "reports",
        MODELS_DIR=tmp_path / "models",
        MAX_UPLOAD_SIZE_MB=1,
    )
    (test_settings.MODELS_DIR / "ai_detector").mkdir(parents=True, exist_ok=True)
    (test_settings.MODELS_DIR / "manipulation_detector").mkdir(parents=True, exist_ok=True)

    file_store = FileStore(test_settings.DATA_DIR)
    analysis_store = AnalysisStore(test_settings.db_path)
    image_service = ImageService(settings=test_settings, file_store=file_store)
    ai_detector = AIDetector(test_settings.MODELS_DIR / "ai_detector", test_settings.OUTPUTS_DIR)
    manip_detector = ManipulationDetector(test_settings.MODELS_DIR / "manipulation_detector", test_settings.OUTPUTS_DIR)
    manip_detector._member2_adapter = None
    manip_detector._member2_checked = True
    model_service = ModelService(ai_detector=ai_detector, manipulation_detector=manip_detector)
    forensic_service = ForensicService(settings=test_settings)
    report_service = ReportService(settings=test_settings)

    app = create_app()
    app.dependency_overrides[dependencies.get_settings] = lambda: test_settings
    app.dependency_overrides[dependencies.get_file_store] = lambda: file_store
    app.dependency_overrides[dependencies.get_analysis_store] = lambda: analysis_store
    app.dependency_overrides[dependencies.get_image_service] = lambda: image_service
    app.dependency_overrides[dependencies.get_ai_detector] = lambda: ai_detector
    app.dependency_overrides[dependencies.get_manipulation_detector] = lambda: manip_detector
    app.dependency_overrides[dependencies.get_model_service] = lambda: model_service
    app.dependency_overrides[dependencies.get_forensic_service] = lambda: forensic_service
    app.dependency_overrides[dependencies.get_report_service] = lambda: report_service

    return TestClient(app), test_settings, analysis_store


def test_health_and_models_status(test_env) -> None:
    client, _, _ = test_env
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    assert body["models"] == {"ai_detector": False, "manipulation_detector": False}

    m_res = client.get("/api/models/status")
    assert m_res.status_code == 200
    assert m_res.json()["ai_detector"]["available"] is False
    assert m_res.json()["manipulation_detector"]["available"] is False


def test_forensic_modules_directly(tmp_path: Path) -> None:
    img_bytes = _make_sample_image("JPEG")
    img_path = tmp_path / "sample.jpg"
    img_path.write_bytes(img_bytes)

    digest, hash_finding = analyze_hash(img_path)
    assert digest == sha256_bytes(img_bytes)
    assert len(digest) == 64
    assert hash_finding.module == "hashing"

    meta, meta_findings = extract_metadata(img_path)
    assert meta["width"] == 64 and meta["height"] == 64
    assert len(meta_findings) >= 2

    ela_finding = analyze_ela(img_path, "test1234", tmp_path / "outputs")
    assert (tmp_path / "outputs" / ela_finding.artifact_path).is_file()

    noise_finding = analyze_noise(img_path, "test1234", tmp_path / "outputs")
    assert (tmp_path / "outputs" / noise_finding.artifact_path).is_file()

    comp_finding = analyze_compression(img_path)
    assert comp_finding.module == "compression"


def test_end_to_end_analyze_persistence_artifacts_and_pdf(test_env) -> None:
    client, test_settings, _ = test_env
    img_bytes = _make_sample_image("PNG")
    res = client.post("/api/analyze", files={"file": ("../../suspect photo.png", img_bytes, "image/png")})
    assert res.status_code == 200
    body = res.json()

    aid = body["analysis_id"]
    assert body["status"] == "completed"
    assert body["overall_assessment"] == "inconclusive"
    assert body["uncertainty_level"] == "high"
    assert body["image_info"]["original_filename"] == "suspect_photo.png"
    assert body["image_info"]["sha256"] == sha256_bytes(img_bytes)
    assert body["ai_detection"]["status"] == "unavailable"
    assert body["ai_detection"]["confidence"] is None
    assert body["manipulation_detection"]["status"] == "unavailable"
    assert len(body["forensic_findings"]) >= 5
    assert "ela" in body["artifacts"]
    assert "noise" in body["artifacts"]

    # Retrieve from SQLite via GET /api/analysis/{id}
    get_res = client.get(f"/api/analysis/{aid}")
    assert get_res.status_code == 200
    assert get_res.json()["analysis_id"] == aid

    # List analyses via GET /api/analysis
    list_res = client.get("/api/analysis")
    assert list_res.status_code == 200
    assert list_res.json()["total"] >= 1

    # Fetch generated ELA artifact
    ela_res = client.get(f"/api/analysis/{aid}/artifacts/ela")
    assert ela_res.status_code == 200
    assert ela_res.headers["content-type"] == "image/png"

    # Generate downloadable PDF report
    pdf_res = client.get(f"/api/analysis/{aid}/report")
    assert pdf_res.status_code == 200
    assert pdf_res.headers["content-type"] == "application/pdf"
    assert pdf_res.content.startswith(b"%PDF")
    assert (test_settings.REPORTS_DIR / f"pixeltrace-{aid}.pdf").is_file()


def test_evidence_fusion_with_mocked_models_and_conflict() -> None:
    engine = EvidenceFusionEngine()
    ai_fake = ModelOutput(
        model_name="mock-ai",
        model_version="1.0",
        task="ai_generation",
        status="success",
        prediction="ai_generated",
        confidence=0.92,
    )
    manip_real = ModelOutput(
        model_name="mock-manip",
        model_version="1.0",
        task="manipulation",
        status="success",
        prediction="authentic",
        confidence=0.88,
    )
    correlated_findings = [
        ForensicFinding(
            module="ela",
            indicator_name="ELA",
            observed_result="high variance",
            interpretation="recompression",
            severity=SeverityLevel.medium,
            limitations="test",
        ),
        ForensicFinding(
            module="compression",
            indicator_name="Compression",
            observed_result="blockiness",
            interpretation="recompression",
            severity=SeverityLevel.medium,
            limitations="test",
        ),
    ]
    fusion = engine.fuse(ai_fake, manip_real, correlated_findings)
    assert fusion.overall_assessment == AssessmentCategory.likely_ai_generated
    assert fusion.ai_assessment == AssessmentCategory.likely_ai_generated
    assert fusion.manipulation_assessment == AssessmentCategory.likely_authentic
    assert fusion.evidence_summary["independent_forensic_anomaly_groups"] == ["compression_history"]
    assert any("double-counting" in r for r in fusion.reasoning)

    # Conflict: both models say authentic, but forensics flagged medium anomaly -> inconclusive
    ai_real = ModelOutput(
        model_name="mock-ai",
        model_version="1.0",
        task="ai_generation",
        status="success",
        prediction="real",
        confidence=0.90,
    )
    conflict_fusion = engine.fuse(ai_real, manip_real, correlated_findings)
    assert conflict_fusion.overall_assessment == AssessmentCategory.inconclusive
    assert conflict_fusion.uncertainty_level == UncertaintyLevel.moderate
    assert len(conflict_fusion.contradictory_indicators) >= 1


def test_error_handling_and_security(test_env) -> None:
    client, _, _ = test_env
    # Spoofed extension / corrupted bytes
    bad = client.post("/api/analyze", files={"file": ("evil.jpg", b"not-an-image", "image/jpeg")})
    assert bad.status_code == 400
    assert bad.json()["error"]["code"] == "invalid_image"

    # Oversized payload (> 1MB in test_settings)
    big = client.post("/api/analyze", files={"file": ("big.png", b"0" * (1024 * 1024 + 1), "image/png")})
    assert big.status_code == 413
    assert big.json()["error"]["code"] == "payload_too_large"

    # Unknown analysis ID
    missing = client.get("/api/analysis/nonexistent123")
    assert missing.status_code == 404

    # Invalid analysis ID format (path traversal attempt)
    traversal = client.get("/api/analysis/..%2F..%2Fetc")
    assert traversal.status_code in (400, 404)


def test_decompression_bomb_empty_and_unsupported_format(test_env) -> None:
    client, test_settings, _ = test_env

    # Empty file
    empty = client.post("/api/analyze", files={"file": ("empty.png", b"", "image/png")})
    assert empty.status_code == 400
    assert empty.json()["error"]["code"] == "invalid_image"

    # Unsupported format (GIF)
    gif_buf = io.BytesIO()
    Image.new("RGB", (16, 16), color=(10, 20, 30)).save(gif_buf, format="GIF")
    gif_res = client.post("/api/analyze", files={"file": ("anim.gif", gif_buf.getvalue(), "image/gif")})
    assert gif_res.status_code == 400
    assert gif_res.json()["error"]["code"] == "invalid_image"

    # Decompression bomb protection (lower MAX_IMAGE_PIXELS for test)
    test_settings.MAX_IMAGE_PIXELS = 100
    big_dim_bytes = _make_sample_image("PNG", size=(20, 20))  # 400 pixels > 100
    bomb_res = client.post("/api/analyze", files={"file": ("bomb.png", big_dim_bytes, "image/png")})
    assert bomb_res.status_code == 400
    assert bomb_res.json()["error"]["code"] == "invalid_image"


def test_working_copy_cleanup_and_async_mode(test_env) -> None:
    client, test_settings, _ = test_env
    img_bytes = _make_sample_image("JPEG")

    res = client.post("/api/analyze?async_mode=true", files={"file": ("async.jpg", img_bytes, "image/jpeg")})
    assert res.status_code == 200
    aid = res.json()["analysis_id"]

    # TestClient runs BackgroundTasks before returning, so result should be completed
    fetched = client.get(f"/api/analysis/{aid}")
    assert fetched.status_code == 200
    assert fetched.json()["status"] == "completed"

    upload_dir = test_settings.DATA_DIR / "uploads" / aid
    assert (upload_dir / "original.jpg").is_file()
    assert not (upload_dir / "working.jpg").exists()


def test_concurrent_analyses_and_low_confidence_real_fusion(test_env) -> None:
    from concurrent.futures import ThreadPoolExecutor

    client, _, _ = test_env
    img_bytes = _make_sample_image("PNG")

    def _submit(i: int):
        return client.post("/api/analyze", files={"file": (f"c_{i}.png", img_bytes, "image/png")})

    with ThreadPoolExecutor(max_workers=4) as pool:
        responses = list(pool.map(_submit, range(4)))

    assert all(r.status_code == 200 for r in responses)
    ids = {r.json()["analysis_id"] for r in responses}
    assert len(ids) == 4

    # Low-confidence "real" must not be classified as likely_authentic
    engine = EvidenceFusionEngine()
    low_real = ModelOutput(
        model_name="mock-ai",
        model_version="1.0",
        task="ai_generation",
        status="success",
        prediction="real",
        confidence=0.35,
    )
    unavail = ModelOutput(
        model_name="mock-manip",
        model_version="1.0",
        task="manipulation",
        status="unavailable",
    )
    fusion = engine.fuse(low_real, unavail, [])
    assert fusion.ai_assessment == AssessmentCategory.inconclusive
    assert fusion.overall_assessment == AssessmentCategory.inconclusive


def test_evidence_fusion_localized_conflict_overrides_authentic() -> None:
    engine = EvidenceFusionEngine()
    ai_real = ModelOutput(
        model_name="siglip2-univfd-probe",
        model_version="wildfake-v1",
        task="ai_generation",
        status="success",
        prediction="real",
        confidence=0.67,
    )
    manip_conflict = ModelOutput(
        model_name="pixeltrace_manipulation_detector",
        model_version="trufor-1.0.0",
        task="manipulation",
        status="success",
        prediction="authentic",
        confidence=0.69,
        localization_available=True,
        mask_path="a/mask.png",
        heatmap_path="a/heatmap.png",
        modification_regions=[
            {"x_min": 281, "y_min": 1136, "x_max": 489, "y_max": 1392, "area_pixels": 21795, "area_ratio": 0.013863, "mean_score": 0.735298},
        ],
    )

    # AI says real + TruFor global says authentic with strong localized region -> inconclusive / moderate
    fusion = engine.fuse(ai_real, manip_conflict, [])
    assert fusion.overall_assessment == AssessmentCategory.inconclusive
    assert fusion.manipulation_assessment == AssessmentCategory.inconclusive
    assert fusion.ai_assessment == AssessmentCategory.likely_authentic
    assert fusion.uncertainty_level == UncertaintyLevel.moderate
    assert any("localized" in item.lower() and "1.39%" in item for item in fusion.contradictory_indicators)
    assert manip_conflict.prediction == "authentic"
    assert manip_conflict.confidence == pytest.approx(0.69)

    # Same conflict with unavailable AI detector must still yield inconclusive / moderate
    ai_unavail = ModelOutput(
        model_name="ai",
        model_version="1.0",
        task="ai_generation",
        status="unavailable",
    )
    fusion_unavail = engine.fuse(ai_unavail, manip_conflict, [])
    assert fusion_unavail.overall_assessment == AssessmentCategory.inconclusive
    assert fusion_unavail.uncertainty_level == UncertaintyLevel.moderate
    assert any("localized" in item.lower() for item in fusion_unavail.contradictory_indicators)

    # Below threshold (small speck or low mean score) must NOT trigger conflict
    manip_minor = manip_conflict.model_copy(
        update={
            "modification_regions": [
                {"area_ratio": 0.0049, "mean_score": 0.90},
                {"area_ratio": 0.0200, "mean_score": 0.69},
                {"area_ratio": float("nan"), "mean_score": 0.95},
            ]
        }
    )
    fusion_minor = engine.fuse(ai_real, manip_minor, [])
    assert fusion_minor.manipulation_assessment == AssessmentCategory.likely_authentic
    assert fusion_minor.overall_assessment == AssessmentCategory.likely_authentic


def test_evidence_fusion_missing_exif_not_supporting_authenticity() -> None:
    engine = EvidenceFusionEngine()
    ai_real = ModelOutput(
        model_name="mock-ai",
        model_version="1.0",
        task="ai_generation",
        status="success",
        prediction="real",
        confidence=0.90,
    )
    manip_auth = ModelOutput(
        model_name="mock-manip",
        model_version="1.0",
        task="manipulation",
        status="success",
        prediction="authentic",
        confidence=0.88,
    )
    missing_exif = ForensicFinding(
        module="metadata",
        indicator_name="EXIF Metadata Presence",
        observed_result="No EXIF metadata tags found.",
        interpretation="Missing EXIF metadata is common in AI-generated images, screenshots, and web-recompressed uploads.",
        severity=SeverityLevel.low,
        limitations="Messaging apps routinely strip EXIF from authentic photos.",
    )

    # Likely authentic: missing EXIF must NOT appear in supporting_indicators
    fusion_auth = engine.fuse(ai_real, manip_auth, [missing_exif])
    assert fusion_auth.overall_assessment == AssessmentCategory.likely_authentic
    assert not any("EXIF" in item for item in fusion_auth.supporting_indicators)
    assert any("EXIF" in item and "not evidence supporting authenticity" in item for item in fusion_auth.contradictory_indicators)

    # Inconclusive with both models unavailable: missing EXIF goes to limitations, not supporting_indicators
    ai_unavail = ModelOutput(model_name="ai", model_version="1", task="ai_generation", status="unavailable")
    manip_unavail = ModelOutput(model_name="manip", model_version="1", task="manipulation", status="unavailable")
    fusion_inc = engine.fuse(ai_unavail, manip_unavail, [missing_exif])
    assert fusion_inc.overall_assessment == AssessmentCategory.inconclusive
    assert not any("EXIF" in item for item in fusion_inc.supporting_indicators)
    assert any("EXIF" in item for item in fusion_inc.investigation_limitations)

    # Positive anomaly verdict (likely_ai_generated): missing EXIF aligns as supporting caveat
    ai_fake = ai_real.model_copy(update={"prediction": "ai_generated", "confidence": 0.92})
    fusion_ai = engine.fuse(ai_fake, manip_auth, [missing_exif])
    assert fusion_ai.overall_assessment == AssessmentCategory.likely_ai_generated
    assert any("EXIF" in item for item in fusion_ai.supporting_indicators)

