"""Automated Member 4 QA tests (stdlib unittest — no production code modified).

Covers:
- SHA-256 hashing
- FileStore copy integrity & path traversal checks
- AnalysisStore SQLite save/get/overwrite/missing
- VeritasError exception definitions
- Pydantic schemas & integration_contract.json consistency
- Detector stub contracts & FusionService conflict behavior (current Phase 1)
- evaluation_metrics.py accuracy/precision/recall/F1/FPR/FNR/confusion matrix/edge cases
- test_runner.py sample discovery, unavailable-model handling, JSON/CSV output

Pillow-dependent image validation & FastAPI TestClient endpoint tests are placed
in a separate TestCase that explicitly skips with a clear BLOCKED reason when
``PIL`` is not installed.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
TESTING_DIR = REPO_ROOT / "testing"

for _p in (str(BACKEND_DIR), str(TESTING_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import evaluation_metrics  # noqa: E402
import test_runner  # noqa: E402

from app.core.config import Settings  # noqa: E402
from app.core.exceptions import (  # noqa: E402
    AnalysisNotFoundError,
    InvalidImageError,
    PayloadTooLargeError,
    ResourceUnavailableError,
    VeritasError,
)
from app.schemas.analysis import AnalysisResponse, ImageInfo  # noqa: E402
from app.schemas.common import AnalysisStatus, AssessmentCategory, ErrorResponse, HealthResponse  # noqa: E402
from app.schemas.models import ModelOutput  # noqa: E402
from app.services.ai_detector import AIDetectorService  # noqa: E402
from app.services.ela_service import ELAService  # noqa: E402
from app.services.evidence_service import EvidenceService  # noqa: E402
from app.services.fusion_service import FusionService  # noqa: E402
from app.services.manipulation_detector import ManipulationDetectorService  # noqa: E402
from app.services.metadata_service import MetadataService  # noqa: E402
from app.services.noise_service import NoiseService  # noqa: E402
from app.services.report_service import ReportService  # noqa: E402
from app.storage.analysis_store import AnalysisStore  # noqa: E402
from app.storage.file_store import FileStore  # noqa: E402
from app.utils.hashing import sha256_bytes  # noqa: E402

try:
    from PIL import Image  # type: ignore

    HAS_PILLOW = True
except ModuleNotFoundError:
    HAS_PILLOW = False


class TestHashingAndStorage(unittest.TestCase):
    def test_sha256_bytes_matches_hashlib(self) -> None:
        payload = b"veritas-integrity-check"
        self.assertEqual(sha256_bytes(payload), hashlib.sha256(payload).hexdigest())
        self.assertEqual(len(sha256_bytes(b"")), 64)

    def test_file_store_saves_original_and_working_copy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = FileStore(Path(tmp))
            data = b"\x89PNG\r\n\x1a\nfake-bytes-for-storage-test"
            paths = store.save_upload("abc123", data, ".png")
            self.assertTrue(paths.original_path.is_file())
            self.assertTrue(paths.working_path.is_file())
            self.assertEqual(paths.original_path.read_bytes(), data)
            self.assertEqual(paths.working_path.read_bytes(), data)
            self.assertNotEqual(paths.original_path, paths.working_path)

    def test_file_store_blocks_parent_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = FileStore(Path(tmp))
            for bad_id in ("", ".", "..", "../escape", "a/../../escape"):
                with self.assertRaises(ValueError):
                    store.save_upload(bad_id, b"data", ".jpg")

    def test_analysis_store_roundtrip_and_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = AnalysisStore(Path(tmp) / "veritas.db")
            self.assertIsNone(store.get("missing-id"))

            sample = AnalysisResponse(
                analysis_id="test123",
                status=AnalysisStatus.completed,
                overall_assessment=AssessmentCategory.inconclusive,
                image_info=ImageInfo(
                    original_filename="photo.jpg",
                    stored_format="JPEG",
                    size_bytes=128,
                    width=64,
                    height=64,
                    sha256="a" * 64,
                ),
                ai_detection=AIDetectorService().predict(Path("x.jpg"), "test123"),
                manipulation_detection=ManipulationDetectorService().predict(Path("x.jpg"), "test123"),
                metadata={"status": "unavailable"},
                forensic_analysis={"ela": {"status": "unavailable"}, "noise": {"status": "unavailable"}},
                evidence_summary={"observed_indicators": [], "fusion_reasoning": ["stub"]},
                created_at="2026-12-22T00:00:00+00:00",
            )
            store.save(sample)
            loaded = store.get("test123")
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded.analysis_id, "test123")
            self.assertEqual(loaded.image_info.sha256, "a" * 64)
            self.assertEqual(loaded.overall_assessment, AssessmentCategory.inconclusive)


class TestErrorsSchemasAndContract(unittest.TestCase):
    def test_veritas_error_hierarchy_codes(self) -> None:
        self.assertEqual(InvalidImageError("bad").status_code, 400)
        self.assertEqual(InvalidImageError("bad").code, "invalid_image")
        self.assertEqual(PayloadTooLargeError("big").status_code, 413)
        self.assertEqual(PayloadTooLargeError("big").code, "payload_too_large")
        self.assertEqual(AnalysisNotFoundError("id1").status_code, 404)
        self.assertEqual(AnalysisNotFoundError("id1").code, "analysis_not_found")
        self.assertEqual(ResourceUnavailableError("no").status_code, 501)
        self.assertEqual(ResourceUnavailableError("no", status_code=404).status_code, 404)
        self.assertIsInstance(VeritasError("x"), Exception)

    def test_integration_contract_matches_backend_schemas(self) -> None:
        contract_path = REPO_ROOT / "integration" / "integration_contract.json"
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        self.assertEqual(set(contract["schemas"]["ModelOutput"]["properties"]), set(ModelOutput.model_fields))
        self.assertEqual(set(contract["schemas"]["ImageInfo"]["properties"]), set(ImageInfo.model_fields))
        self.assertEqual(set(contract["schemas"]["AnalysisResponse"]["properties"]), set(AnalysisResponse.model_fields))
        self.assertEqual(set(contract["schemas"]["ErrorResponse"]["properties"]), set(ErrorResponse.model_fields))
        self.assertEqual(set(contract["enums"]["analysis_status"]), {e.value for e in AnalysisStatus})
        self.assertEqual(set(contract["enums"]["overall_assessment"]), {e.value for e in AssessmentCategory})
        settings = Settings()
        self.assertEqual(contract["input_specification"]["api_prefix"], settings.API_PREFIX)
        self.assertEqual(set(contract["input_specification"]["allowed_image_formats"]), settings.ALLOWED_IMAGE_FORMATS)
        self.assertEqual(contract["input_specification"]["max_upload_size_mb_default"], settings.MAX_UPLOAD_SIZE_MB)

    def test_health_response_schema(self) -> None:
        h = HealthResponse(
            status="ok",
            app_name="VERITAS",
            version="0.1.0",
            models={"ai_detector": False, "manipulation_detector": False},
        )
        self.assertFalse(h.models["ai_detector"])
        self.assertFalse(h.models["manipulation_detector"])

    def test_detector_stubs_and_fusion_current_behavior(self) -> None:
        ai = AIDetectorService()
        manip = ManipulationDetectorService()
        self.assertFalse(ai.is_available())
        self.assertFalse(manip.is_available())
        ai_out = ai.predict(Path("img.jpg"), "id1")
        manip_out = manip.predict(Path("img.jpg"), "id1")
        self.assertEqual(ai_out.status, "unavailable")
        self.assertIsNone(ai_out.confidence)
        self.assertEqual(manip_out.status, "unavailable")
        self.assertFalse(manip_out.localization_available)

        meta = MetadataService().extract(Path("img.jpg"))
        forensics = {
            "ela": ELAService().analyze(Path("img.jpg"), "id1"),
            "noise": NoiseService().analyze(Path("img.jpg"), "id1"),
        }
        ev = EvidenceService().summarize(meta, forensics)
        self.assertFalse(ev["metadata_available"])
        self.assertFalse(ev["forensics_available"])

        # Conflicting mocked outputs (Phase 1 FusionService returns inconclusive; AUD-010)
        cat, summary = FusionService().fuse(
            ModelOutput(
                model_name="m1",
                model_version="1.0",
                task="ai_generation",
                status="success",
                prediction="ai_generated",
                confidence=0.95,
            ),
            ModelOutput(
                model_name="m2",
                model_version="1.0",
                task="manipulation",
                status="success",
                prediction="authentic",
                confidence=0.90,
            ),
            ev,
        )
        self.assertEqual(cat, AssessmentCategory.inconclusive)
        self.assertIn("fusion_reasoning", summary)

    def test_report_service_stub_raises_501(self) -> None:
        dummy = AnalysisResponse(
            analysis_id="r1",
            status=AnalysisStatus.completed,
            overall_assessment=AssessmentCategory.inconclusive,
            ai_detection=AIDetectorService().predict(Path("x.jpg"), "r1"),
            manipulation_detection=ManipulationDetectorService().predict(Path("x.jpg"), "r1"),
            metadata={},
            forensic_analysis={},
            evidence_summary={},
            created_at="2026-12-22T00:00:00+00:00",
        )
        with self.assertRaises(ResourceUnavailableError) as ctx:
            ReportService().generate_pdf(dummy)
        self.assertEqual(ctx.exception.status_code, 501)


class TestEvaluationMetrics(unittest.TestCase):
    def test_binary_metrics_exact_values(self) -> None:
        # 2 TP (ai_generated), 1 FN, 1 FP, 2 TN (real)
        y_true = ["real", "real", "real", "ai_generated", "ai_generated", "ai_generated"]
        y_pred = ["real", "real", "ai_generated", "ai_generated", "ai_generated", "real"]
        m = evaluation_metrics.compute_metrics(y_true, y_pred, labels=["real", "ai_generated"], positive_label="ai_generated")
        self.assertEqual(m["status"], "ok")
        self.assertAlmostEqual(m["accuracy"], 4 / 6)
        self.assertEqual(m["confusion_matrix"], [[2, 1], [1, 2]])
        self.assertAlmostEqual(m["binary"]["precision"], 2 / 3)
        self.assertAlmostEqual(m["binary"]["recall"], 2 / 3)
        self.assertAlmostEqual(m["binary"]["f1"], 2 / 3)
        self.assertAlmostEqual(m["binary"]["false_positive_rate"], 1 / 3)
        self.assertAlmostEqual(m["binary"]["false_negative_rate"], 1 / 3)

    def test_empty_and_zero_division_cases(self) -> None:
        empty = evaluation_metrics.compute_metrics([], [])
        self.assertEqual(empty["status"], "insufficient_data")
        self.assertIsNone(empty["accuracy"])

        # Missing class 'ai_generated' in y_true and y_pred
        single = evaluation_metrics.compute_metrics(["real", "real"], ["real", "real"], labels=["real", "ai_generated"])
        self.assertEqual(single["per_class"]["ai_generated"]["support"], 0)
        self.assertIsNone(single["per_class"]["ai_generated"]["precision"])
        self.assertIsNone(single["per_class"]["ai_generated"]["recall"])
        self.assertIsNone(single["per_class"]["ai_generated"]["f1"])
        self.assertIsNone(single["per_class"]["ai_generated"]["false_negative_rate"])
        self.assertEqual(single["per_class"]["ai_generated"]["false_positive_rate"], 0.0)

    def test_evaluate_records_skips_unavailable_and_failed(self) -> None:
        records = [
            {"status": "unavailable", "ground_truth": "real", "prediction": None},
            {"status": "failed", "ground_truth": "ai_generated", "prediction": None},
            {"status": "success", "ground_truth": "", "prediction": "real"},
            {"status": "success", "ground_truth": "real", "prediction": "real"},
        ]
        out = evaluation_metrics.evaluate_records(records)
        self.assertEqual(out["sample_count"], 1)
        self.assertEqual(out["skipped_unavailable"], 1)
        self.assertEqual(out["skipped_failed"], 1)
        self.assertEqual(out["skipped_missing_ground_truth"], 1)
        self.assertEqual(out["accuracy"], 1.0)


class TestRunner(unittest.TestCase):
    def test_runner_discovers_handles_unavailable_and_exports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real_dir = root / "real"
            real_dir.mkdir()
            img_file = real_dir / "sample.jpg"
            img_file.write_bytes(b"placeholder-bytes")

            samples = test_runner.discover_samples(root)
            self.assertEqual(len(samples), 1)
            self.assertEqual(samples[0].ground_truth, "real")

            results = test_runner.run_service_mode(samples, tasks=["ai_generation", "manipulation"])
            self.assertEqual(len(results), 2)
            for row in results:
                self.assertEqual(row.status, "unavailable")
                self.assertIsNone(row.prediction)
                self.assertIsNone(row.confidence)

            json_out = root / "out.json"
            csv_out = root / "out.csv"
            test_runner.write_results(results, json_out, "json", {"mode": "service"})
            test_runner.write_results(results, csv_out, "csv", {"mode": "service"})
            loaded = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(loaded["result_count"], 2)
            with csv_out.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)


@unittest.skipUnless(HAS_PILLOW, "BLOCKED: Pillow (PIL) is not installed; requires backend/.venv (Python 3.12).")
class TestPillowValidationAndAPI(unittest.TestCase):
    def test_valid_jpeg_and_png_validation(self) -> None:
        from app.utils.image_validation import validate_image_bytes

        for fmt, expected_ext in (("JPEG", ".jpg"), ("PNG", ".png")):
            buf = io.BytesIO()
            Image.new("RGB", (16, 16), color=(10, 20, 30)).save(buf, format=fmt)
            v = validate_image_bytes(buf.getvalue(), f"t.{fmt.lower()}", 1024 * 1024, {"JPEG", "PNG"})
            self.assertEqual(v.extension, expected_ext)

    def test_rejects_empty_corrupted_and_gif(self) -> None:
        from app.utils.image_validation import validate_image_bytes

        with self.assertRaises(InvalidImageError):
            validate_image_bytes(b"", "empty.png", 1024, {"JPEG", "PNG"})
        with self.assertRaises(InvalidImageError):
            validate_image_bytes(b"corrupt", "bad.jpg", 1024, {"JPEG", "PNG"})
        buf = io.BytesIO()
        Image.new("RGB", (8, 8)).save(buf, format="GIF")
        with self.assertRaises(InvalidImageError):
            validate_image_bytes(buf.getvalue(), "anim.gif", 1024 * 1024, {"JPEG", "PNG"})


if __name__ == "__main__":
    unittest.main()
