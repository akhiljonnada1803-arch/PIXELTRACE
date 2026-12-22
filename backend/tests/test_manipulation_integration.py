"""Integration tests for Member 2 TruFor -> Member 3 FastAPI backend."""

from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.api import dependencies
from app.core.config import REPO_ROOT, Settings
from app.main import create_app
from app.services.image_service import ImageService
from app.services.manipulation_detector import ManipulationDetectorService
from app.storage.analysis_store import AnalysisStore
from app.storage.file_store import FileStore


def _make_png_bytes(size: tuple[int, int] = (128, 96), color: tuple[int, int, int] = (90, 120, 180)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


class _MockAdapter:
    model_name = "veritas_manipulation_detector"
    model_version = "mock-1.0.0"

    def __init__(self, outputs_dir: Path, fail: bool = False, bad_output: bool = False) -> None:
        self.outputs_dir = outputs_dir
        self.fail = fail
        self.bad_output = bad_output

    def is_available(self) -> bool:
        return True

    def predict(self, image_path: Path, analysis_id: str) -> dict[str, Any]:
        if self.fail:
            raise RuntimeError("boom-simulated-inference-error")
        if self.bad_output:
            return {
                "model_name": self.model_name,
                "model_version": self.model_version,
                "task": "manipulation",
                "status": "success",
                "prediction": "manipulated",
                "confidence": 9.99,  # invalid (> 1.0)
            }
        run_dir = self.outputs_dir / analysis_id
        run_dir.mkdir(parents=True, exist_ok=True)
        mask_p = run_dir / "manipulation_mask.png"
        heat_p = run_dir / "manipulation_heatmap.png"
        over_p = run_dir / "manipulation_overlay.png"
        Image.new("L", (64, 64), color=255).save(mask_p)
        Image.new("RGB", (64, 64), color=(255, 0, 0)).save(heat_p)
        Image.new("RGB", (64, 64), color=(100, 120, 140)).save(over_p)
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "task": "manipulation",
            "status": "success",
            "prediction": "manipulated",
            "confidence": 0.87,
            "processing_time_ms": 42,
            "localization_available": True,
            "mask_path": str(mask_p),
            "heatmap_path": str(heat_p),
            "overlay_path": str(over_p),
            "error": None,
        }


class _CrashingAIDetector:
    model_name = "mock-ai-detector"
    model_version = "0.0.1"

    def is_available(self) -> bool:
        return True

    def predict(self, image_path: Path, analysis_id: str):
        raise RuntimeError("simulated AI detector crash")


def _build_client(tmp_path: Path, manip_service: ManipulationDetectorService, ai_detector: Any = None) -> TestClient:
    test_settings = Settings(
        DATA_DIR=tmp_path / "data",
        OUTPUTS_DIR=tmp_path / "outputs",
        MAX_UPLOAD_SIZE_MB=10,
    )
    file_store = FileStore(test_settings.DATA_DIR)
    analysis_store = AnalysisStore(test_settings.db_path)
    image_service = ImageService(settings=test_settings, file_store=file_store)

    app = create_app()
    app.dependency_overrides[dependencies.get_file_store] = lambda: file_store
    app.dependency_overrides[dependencies.get_analysis_store] = lambda: analysis_store
    app.dependency_overrides[dependencies.get_image_service] = lambda: image_service
    app.dependency_overrides[dependencies.get_manipulation_detector] = lambda: manip_service
    if ai_detector is not None:
        app.dependency_overrides[dependencies.get_ai_detector] = lambda: ai_detector
    return TestClient(app)


def test_service_handles_errors_and_invalid_outputs(tmp_path: Path) -> None:
    out_dir = tmp_path / "outputs"
    img = tmp_path / "in.png"
    img.write_bytes(_make_png_bytes())

    failing = ManipulationDetectorService(outputs_dir=out_dir, adapter=_MockAdapter(out_dir, fail=True))
    res_fail = failing.predict(img, "a1")
    assert res_fail.status == "failed"
    assert res_fail.confidence is None
    assert "boom-simulated-inference-error" in (res_fail.error or "")

    bad = ManipulationDetectorService(outputs_dir=out_dir, adapter=_MockAdapter(out_dir, bad_output=True))
    res_bad = bad.predict(img, "a2")
    assert res_bad.status == "failed"
    assert "output_validation_error" in (res_bad.error or "")


def test_api_mocked_integration_and_artifact_serving(tmp_path: Path) -> None:
    out_dir = tmp_path / "outputs"
    service = ManipulationDetectorService(outputs_dir=out_dir, adapter=_MockAdapter(out_dir))
    client = _build_client(tmp_path, service, ai_detector=_CrashingAIDetector())

    # Health check reflects live manipulation detector availability
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["models"]["manipulation_detector"] is True

    # Analyze succeeds even when AI detector crashes unexpectedly
    res = client.post("/api/analyze", files={"file": ("test.png", _make_png_bytes(), "image/png")})
    assert res.status_code == 200
    body = res.json()
    analysis_id = body["analysis_id"]

    assert body["ai_detection"]["status"] == "failed"
    assert "unexpected_detector_error" in body["ai_detection"]["error"]

    manip = body["manipulation_detection"]
    assert manip["status"] == "success"
    assert manip["prediction"] == "manipulated"
    assert manip["confidence"] == 0.87
    assert manip["localization_available"] is True
    assert manip["mask_path"] == f"{analysis_id}/manipulation_mask.png"
    assert manip["heatmap_path"] == f"{analysis_id}/manipulation_heatmap.png"
    assert manip["overlay_path"] == f"{analysis_id}/manipulation_overlay.png"

    # All three localization artifacts are served via API
    for endpoint in ("mask", "heatmap", "overlay"):
        art = client.get(f"/api/results/{analysis_id}/{endpoint}")
        assert art.status_code == 200
        assert art.headers["content-type"] == "image/png"
        assert len(art.content) > 0


def test_concurrent_analyses_do_not_collide(tmp_path: Path) -> None:
    out_dir = tmp_path / "outputs"
    service = ManipulationDetectorService(outputs_dir=out_dir, adapter=_MockAdapter(out_dir))
    client = _build_client(tmp_path, service)
    payload = _make_png_bytes()

    def _submit(_: int) -> dict[str, Any]:
        r = client.post("/api/analyze", files={"file": ("same_name.png", payload, "image/png")})
        assert r.status_code == 200
        return r.json()

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_submit, range(4)))

    ids = [r["analysis_id"] for r in results]
    assert len(set(ids)) == 4
    heat_paths = [r["manipulation_detection"]["heatmap_path"] for r in results]
    assert len(set(heat_paths)) == 4


def test_real_trufor_gpu_api_endpoint_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "outputs"
    service = ManipulationDetectorService(outputs_dir=out_dir)
    if not service.is_available():
        pytest.skip("TruFor pretrained weights are not available locally.")

    client = _build_client(tmp_path, service)

    tampered_sample = REPO_ROOT / "member2" / "model" / "TruFor_repo" / "test_docker" / "images" / "tampered2.png"
    pristine_sample = REPO_ROOT / "member2" / "model" / "TruFor_repo" / "test_docker" / "images" / "pristine1.jpg"
    if not tampered_sample.is_file() or not pristine_sample.is_file():
        pytest.skip("Official TruFor demo images not found.")

    # First call: tampered image (loads singleton model)
    r1 = client.post(
        "/api/analyze",
        files={"file": ("tampered2.png", tampered_sample.read_bytes(), "image/png")},
    )
    assert r1.status_code == 200
    b1 = r1.json()
    m1 = b1["manipulation_detection"]
    assert m1["status"] == "success"
    assert m1["prediction"] == "manipulated"
    assert m1["confidence"] is not None and 0.5 <= m1["confidence"] <= 1.0
    assert m1["localization_available"] is True

    # Serve all 3 generated PNGs from API
    for endpoint in ("mask", "heatmap", "overlay"):
        resp = client.get(f"/api/results/{b1['analysis_id']}/{endpoint}")
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "image/png"

    # Second call: authentic image (reuses already-loaded singleton model -> much faster)
    r2 = client.post(
        "/api/analyze",
        files={"file": ("pristine1.jpg", pristine_sample.read_bytes(), "image/jpeg")},
    )
    assert r2.status_code == 200
    b2 = r2.json()
    m2 = b2["manipulation_detection"]
    assert m2["status"] == "success"
    assert m2["prediction"] == "authentic"
    assert m2["confidence"] is not None and 0.0 <= m2["confidence"] < 0.5
    assert m2["localization_available"] is True
    assert b1["analysis_id"] != b2["analysis_id"]
    assert m1["heatmap_path"] != m2["heatmap_path"]
