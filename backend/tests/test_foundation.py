import io
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.api import dependencies
from app.core.config import Settings
from app.main import create_app
from app.services.image_service import ImageService
from app.services.manipulation_detector import ManipulationDetectorService
from app.storage.analysis_store import AnalysisStore
from app.storage.file_store import FileStore


class _UnavailableAdapter:
    model_name = "manipulation-detector"
    model_version = "0.1.0-stub"

    def is_available(self) -> bool:
        return False


def _make_image_bytes(fmt: str) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=(120, 40, 200)).save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture()
def client(tmp_path: Path):
    test_settings = Settings(DATA_DIR=tmp_path / "data", OUTPUTS_DIR=tmp_path / "outputs", MAX_UPLOAD_SIZE_MB=1)
    file_store = FileStore(test_settings.DATA_DIR)
    analysis_store = AnalysisStore(test_settings.db_path)
    image_service = ImageService(settings=test_settings, file_store=file_store)
    stub_manipulation = ManipulationDetectorService(
        outputs_dir=test_settings.OUTPUTS_DIR,
        adapter=_UnavailableAdapter(),
    )

    app = create_app()
    app.dependency_overrides[dependencies.get_file_store] = lambda: file_store
    app.dependency_overrides[dependencies.get_analysis_store] = lambda: analysis_store
    app.dependency_overrides[dependencies.get_image_service] = lambda: image_service
    app.dependency_overrides[dependencies.get_manipulation_detector] = lambda: stub_manipulation
    return TestClient(app)


def test_health(client: TestClient) -> None:
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["models"] == {"ai_detector": False, "manipulation_detector": False}


def test_analyze_valid_png_and_retrieve(client: TestClient) -> None:
    img_bytes = _make_image_bytes("PNG")
    res = client.post("/api/analyze", files={"file": ("../../evil name.png", img_bytes, "image/png")})
    assert res.status_code == 200
    body = res.json()

    assert body["status"] == "completed"
    assert body["overall_assessment"] == "inconclusive"
    assert body["image_info"]["original_filename"] == "evil_name.png"
    assert body["image_info"]["stored_format"] == "PNG"
    assert len(body["image_info"]["sha256"]) == 64
    assert body["ai_detection"]["status"] == "unavailable"
    assert body["ai_detection"]["confidence"] is None
    assert body["manipulation_detection"]["status"] == "unavailable"

    fetched = client.get(f"/api/results/{body['analysis_id']}")
    assert fetched.status_code == 200
    assert fetched.json()["analysis_id"] == body["analysis_id"]


def test_rejects_spoofed_or_corrupted_file(client: TestClient) -> None:
    res = client.post("/api/analyze", files={"file": ("fake.jpg", b"not-actually-an-image", "image/jpeg")})
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "invalid_image"


def test_rejects_oversized_upload(client: TestClient) -> None:
    oversized = b"0" * (1024 * 1024 + 1)
    res = client.post("/api/analyze", files={"file": ("big.png", oversized, "image/png")})
    assert res.status_code == 413
    assert res.json()["error"]["code"] == "payload_too_large"


def test_unknown_analysis_returns_404(client: TestClient) -> None:
    res = client.get("/api/results/does-not-exist")
    assert res.status_code == 404
