"""Dedicated unit & API tests for the upgraded traditional noise forensics engine."""

import io
import math
from pathlib import Path
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.api import dependencies
from app.core.config import Settings
from app.detectors.ai_detector import AIDetector
from app.detectors.manipulation_detector import ManipulationDetector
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

EXPECTED_NOISE_ARTIFACTS = (
    "noise",
    "noise_residual",
    "local_noise_variance",
    "noise_inconsistency_map",
    "frequency_analysis",
)


def _save_rgb(path: Path, arr: np.ndarray, fmt: str = "PNG", **kwargs) -> Path:
    Image.fromarray(arr.astype(np.uint8), mode="RGB").save(path, format=fmt, **kwargs)
    return path


def _smooth_gradient_rgb(h: int = 256, w: int = 256, seed: int = 7, base_sigma: float = 2.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = 70.0 + 90.0 * (xx / max(w - 1, 1)) + 40.0 * (yy / max(h - 1, 1))
    noise = rng.normal(0.0, base_sigma, size=(h, w, 3))
    return np.clip(base[:, :, None] + noise, 0, 255).astype(np.uint8)


def test_noise_unmodified_and_artifacts_dimensions(tmp_path: Path) -> None:
    arr = _smooth_gradient_rgb(h=240, w=320, base_sigma=2.5)
    img_path = _save_rgb(tmp_path / "clean.png", arr, fmt="PNG")
    out_dir = tmp_path / "outputs"

    finding = analyze_noise(img_path, "clean01", out_dir)
    assert finding.module == "noise"
    assert finding.severity == SeverityLevel.info
    assert finding.artifact_path == "clean01/noise.png"
    assert "not PRNU" in finding.limitations
    assert "Noiseprint++" in finding.limitations

    for key in EXPECTED_NOISE_ARTIFACTS:
        rel = finding.details["artifacts"][key]
        p = out_dir / rel
        assert p.is_file(), f"Missing artifact: {key}"
        with Image.open(p) as im:
            assert im.size == (320, 240), f"{key} dimensions mismatch: {im.size}"

    # Backward-compatible keys preserved
    for key in ("mean_block_std", "block_coefficient_of_variation", "laplacian_variance"):
        assert key in finding.details
        assert math.isfinite(float(finding.details[key]))


def test_noise_localized_noise_patch_detected(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    arr = _smooth_gradient_rgb(h=256, w=256, seed=123, base_sigma=1.5).astype(np.float32)
    # Add localized high-variance Gaussian noise in center-right patch (~9.8% of image)
    arr[80:160, 100:180, :] += rng.normal(0.0, 14.0, size=(80, 80, 3))
    img_path = _save_rgb(tmp_path / "local_noise.png", np.clip(arr, 0, 255), fmt="PNG")

    finding = analyze_noise(img_path, "local01", tmp_path / "outputs")
    assert finding.severity in (SeverityLevel.low, SeverityLevel.medium)
    regions = finding.details["unusual_regions"]
    assert len(regions) >= 1
    top = regions[0]
    # Ensure detected box overlaps the injected patch [100..180, 80..160]
    assert top["x_max"] > 100 and top["x_min"] < 180
    assert top["y_max"] > 80 and top["y_min"] < 160
    assert top["mean_local_std"] > finding.details["median_local_std"]


def test_noise_global_gaussian_and_recompression_and_flat(tmp_path: Path) -> None:
    out_dir = tmp_path / "outputs"
    base = _smooth_gradient_rgb(h=256, w=256, seed=11, base_sigma=1.0)
    clean_path = _save_rgb(tmp_path / "base.png", base, fmt="PNG")
    f_clean = analyze_noise(clean_path, "gclean", out_dir)

    # 1. Global Gaussian noise raises sigma cleanly without false localized patch
    rng = np.random.default_rng(12)
    noisy = np.clip(base.astype(np.float32) + rng.normal(0.0, 10.0, size=base.shape), 0, 255)
    noisy_path = _save_rgb(tmp_path / "noisy.png", noisy, fmt="PNG")
    f_noisy = analyze_noise(noisy_path, "gnoisy", out_dir)
    assert f_noisy.details["global_noise_sigma"] > f_clean.details["global_noise_sigma"] + 5.0
    assert f_noisy.severity == SeverityLevel.info

    # 2. JPEG recompression (q50 -> q95) stays info (no manipulation trigger)
    buf1 = io.BytesIO()
    Image.fromarray(base, mode="RGB").save(buf1, format="JPEG", quality=50)
    buf1.seek(0)
    recomp_path = tmp_path / "recomp.jpg"
    with Image.open(buf1) as im1:
        im1.save(recomp_path, format="JPEG", quality=95)
    f_recomp = analyze_noise(recomp_path, "grecomp", out_dir)
    assert f_recomp.severity == SeverityLevel.info

    # 3. Completely flat image -> safe zero handling, low statistical power
    flat_path = _save_rgb(tmp_path / "flat.png", np.full((128, 128, 3), 128, dtype=np.uint8), fmt="PNG")
    f_flat = analyze_noise(flat_path, "gflat", out_dir)
    assert f_flat.details["low_statistical_power"] is True
    assert f_flat.severity == SeverityLevel.info
    assert f_flat.details["global_noise_sigma"] == 0.0

    # 4. Tiny image edge case (16x16)
    tiny_path = _save_rgb(tmp_path / "tiny.png", _smooth_gradient_rgb(h=16, w=16, seed=3), fmt="PNG")
    f_tiny = analyze_noise(tiny_path, "gtiny", out_dir)
    assert math.isfinite(f_tiny.details["global_noise_sigma"])


def test_noise_artifacts_exposed_via_api_after_persistence(tmp_path: Path) -> None:
    s = Settings(
        DATA_DIR=tmp_path / "data",
        OUTPUTS_DIR=tmp_path / "outputs",
        REPORTS_DIR=tmp_path / "reports",
        MODELS_DIR=tmp_path / "models",
        MAX_UPLOAD_SIZE_MB=2,
    )
    (s.MODELS_DIR / "ai_detector").mkdir(parents=True, exist_ok=True)
    (s.MODELS_DIR / "manipulation_detector").mkdir(parents=True, exist_ok=True)
    file_store = FileStore(s.DATA_DIR)
    analysis_store = AnalysisStore(s.db_path)
    ai_det = AIDetector(s.MODELS_DIR / "ai_detector", s.OUTPUTS_DIR, device="cpu")
    manip_det = ManipulationDetector(s.MODELS_DIR / "manipulation_detector", s.OUTPUTS_DIR, device="cpu")
    manip_det._member2_adapter = None
    manip_det._member2_checked = True

    app = create_app()
    app.dependency_overrides[dependencies.get_settings] = lambda: s
    app.dependency_overrides[dependencies.get_file_store] = lambda: file_store
    app.dependency_overrides[dependencies.get_analysis_store] = lambda: analysis_store
    app.dependency_overrides[dependencies.get_image_service] = lambda: ImageService(settings=s, file_store=file_store)
    app.dependency_overrides[dependencies.get_ai_detector] = lambda: ai_det
    app.dependency_overrides[dependencies.get_manipulation_detector] = lambda: manip_det
    app.dependency_overrides[dependencies.get_model_service] = lambda: ModelService(ai_det, manip_det)
    app.dependency_overrides[dependencies.get_forensic_service] = lambda: ForensicService(settings=s)
    app.dependency_overrides[dependencies.get_report_service] = lambda: ReportService(settings=s)

    client = TestClient(app)
    buf = io.BytesIO()
    Image.fromarray(_smooth_gradient_rgb(96, 96, base_sigma=2.0), mode="RGB").save(buf, format="PNG")
    res = client.post("/api/analyze", files={"file": ("sample.png", buf.getvalue(), "image/png")})
    assert res.status_code == 200
    body = res.json()
    aid = body["analysis_id"]

    # Confirm available both in immediate response and after SQLite reload
    reloaded = client.get(f"/api/analysis/{aid}").json()
    for name in EXPECTED_NOISE_ARTIFACTS:
        assert name in body["artifacts"]
        assert name in reloaded["artifacts"]
        art_res = client.get(f"/api/analysis/{aid}/artifacts/{name}")
        assert art_res.status_code == 200
        assert art_res.headers["content-type"] == "image/png"


def test_noise_fusion_separation_and_compression_caveat() -> None:
    engine = EvidenceFusionEngine()
    unavail_ai = ModelOutput(model_name="ai", model_version="1", task="ai_generation", status="unavailable")
    unavail_manip = ModelOutput(model_name="manip", model_version="1", task="manipulation", status="unavailable")
    noise_med = ForensicFinding(
        module="noise",
        indicator_name="Spatial Noise Residual & Frequency Analysis",
        observed_result="regions=1",
        interpretation="localized variance difference",
        severity=SeverityLevel.medium,
        limitations="not proof",
    )
    comp_med = ForensicFinding(
        module="compression",
        indicator_name="Compression",
        observed_result="elevated",
        interpretation="recompression",
        severity=SeverityLevel.medium,
        limitations="test",
    )

    # Noise alone must never yield a manipulation verdict
    f_only = engine.fuse(unavail_ai, unavail_manip, [noise_med])
    assert f_only.overall_assessment == AssessmentCategory.inconclusive
    assert f_only.uncertainty_level == UncertaintyLevel.high
    assert any("noise_residual" in s for s in f_only.supporting_indicators)
    assert any("Noiseprint++" in r for r in f_only.reasoning)

    # Combined noise + compression includes correlation caveat
    f_both = engine.fuse(unavail_ai, unavail_manip, [noise_med, comp_med])
    assert f_both.overall_assessment == AssessmentCategory.inconclusive
    assert any("recompression" in r.lower() and "correlated" in r.lower() for r in f_both.reasoning)
