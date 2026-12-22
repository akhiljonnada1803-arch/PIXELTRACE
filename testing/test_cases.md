# VERITAS Test Cases Specification

> **Phase:** Phase 4 (Member 4 — QA Engineer)  
> **Repository:** `PIXELTRACE` (commit `be481e1`)  
> **Rule:** Never mark a test case as `PASS` unless it was actually executed and verified. Tests requiring real ML models or missing dependencies are explicitly flagged.

---

## 1. Test Case Categories & Requirements

| ID | Category | Test Scenario | Input / Setup | Expected Result | Requires Real ML? | Requires Pillow / `pytest`? | Current Status |
|---|---|---|---|---|---|---|---|
| **TC-01** | Genuine photos | Analyze authentic camera JPEG/PNG photographs | Unmodified genuine photos with intact EXIF | `ai_detection.prediction="real"`, `manipulation_detection.prediction="authentic"`, `overall_assessment="likely_authentic"` | **Yes** (M1 + M2) | Yes | **Blocked (ML pending)** |
| **TC-02** | AI-generated images | Analyze fully synthetic images (multiple generators + unseen generator holdout) | Synthetic images from GenImage subset + held-out generator | `ai_detection.prediction="ai_generated"`, `overall_assessment="likely_ai_generated"`, `localization_available=false` | **Yes** (M1) | Yes | **Blocked (ML pending)** |
| **TC-03** | Face-swapped images | Analyze deepfake/face-swapped portraits | Still frames from FF++ / Celeb-DF (research use only) | `manipulation_detection.prediction="manipulated"` (only if face-swap model integrated & validated) | **Yes** (M2) | Yes | **Blocked (ML pending)** |
| **TC-04** | Spliced images | Analyze composited/spliced images with ground-truth masks | IMD2020 / Columbia / CASIA v2 subset | `manipulation_detection.prediction="manipulated"`, valid `mask_path` / `heatmap_path` under `outputs/` | **Yes** (M2) | Yes | **Blocked (ML pending)** |
| **TC-05** | Copy-move images | Analyze cloned-region images + similar-genuine-object controls | CoMoFoD + COVERAGE pairs | Manipulated flagged; genuine repetitive textures tracked for FPR | **Yes** (M2) | Yes | **Blocked (ML pending)** |
| **TC-06** | Compressed images | Re-save genuine/manipulated images at JPEG Q=50/75/90 and PNG re-encode | Paired original + recompressed variants | Pipeline succeeds without crashing; compare score drift vs. uncompressed baseline | **Yes** (M1 + M2 for drift) | Yes | **Blocked (ML pending)** |
| **TC-07** | Corrupted images | Truncated JPEG/PNG, random garbage bytes, spoofed `.jpg` text file | `b"not-actually-an-image"`, truncated headers | HTTP `400`, `error.code="invalid_image"` | No | **Yes** (Pillow) | **Blocked (`pillow` missing)** |
| **TC-08** | Unsupported formats | Valid GIF, BMP, WEBP, PDF, SVG disguised as `.png`/`.jpg` | Magic-byte non-JPEG/PNG uploads | HTTP `400`, `error.code="invalid_image"` | No | **Yes** (Pillow) | **Blocked (`pillow` missing)** |
| **TC-09** | Extremely large images | (a) File > `MAX_UPLOAD_SIZE_MB`; (b) Decompression-bomb pixel dimensions | (a) 10 MB+1 byte; (b) small byte-size, huge pixel-count PNG | (a) HTTP `413` `payload_too_large`; (b) safe `400`/`413` (not `500` — AUD-005 tracked) | No | **Yes** (Pillow) | **Blocked (`pillow` missing)** |
| **TC-10** | Invalid API requests | Empty 0-byte file, missing `file` field, unknown `analysis_id` | `POST /api/analyze`, `GET /api/results/nope` | Empty → `400 invalid_image`; missing field → `422` (current behavior, AUD-013); unknown ID → `404 analysis_not_found` | No | **Yes** (`pillow` + `pytest`) | **Blocked (`pillow`/`pytest` missing)** |
| **TC-11** | Missing model weights | Call `/api/health` and `/api/analyze` when weights absent | Default Phase 1 stub state | `health.models={"ai_detector":false,"manipulation_detector":false}`; `status="unavailable"`, `confidence=null`, `overall_assessment="inconclusive"` | No | **Partial** (unit tested via stdlib!) | **Verified at service level** (HTTP route blocked by `pillow`) |
| **TC-12** | Model inference failure | Inject `RuntimeError` into one detector during `/api/analyze` | Monkeypatched failing `ai_detector.predict` | Expected per PRD: other services succeed & `ai_detection.status="failed"`; **Note:** AUD-003 predicts current `500` crash until M3 fixes | No (mocked) | **Yes** (`pillow` + `pytest`) | **Blocked (`pillow` missing)** |
| **TC-13** | Missing heatmaps | Request `GET /api/results/{id}/heatmap` when `localization_available=false` or file missing | Analysis with stub detector or deleted heatmap file | HTTP `404`, `error.code="resource_unavailable"` | No | **Yes** (`pillow` + `pytest`) | **Blocked (`pillow` missing)** |
| **TC-14** | Conflicting model predictions | Pass `ai_generated (0.95)` + `authentic (0.90)` into `FusionService.fuse()` | Mocked `ModelOutput` objects | Currently returns `inconclusive` (AUD-010); target Phase 3 behavior explains conflict without naive averaging | No (mocked) | No (stdlib unittest!) | **Executed** (see `test_results.md`) |
| **TC-15** | Unit QA: hashing, storage, schemas, contract, exceptions | Direct unit checks of `sha256_bytes`, `FileStore`, `AnalysisStore`, `ModelOutput`, `AnalysisResponse`, `VeritasError`, `integration_contract.json` | Synthetic temp dirs & payloads | Deterministic SHA-256, traversal rejected, SQLite round-trip, contract keys match | No | No (stdlib unittest!) | **Executed** (see `test_results.md`) |
| **TC-16** | Unit QA: `evaluation_metrics.py` & `test_runner.py` | Known matrices, zero-division, missing classes, empty dataset, stub service run, CSV/JSON export | Synthetic ground-truth/prediction lists + temp files | Exact metrics, `None` for 0-denominators, zero fabricated scores | No | No (stdlib unittest!) | **Executed** (see `test_results.md`) |
| **TC-17** | Report endpoint stub | `GET /api/results/{id}/report` for valid analysis | Stored analysis ID | HTTP `501`, `error.code="resource_unavailable"` (until Phase 4 PDF implemented) | No | **Yes** (`pillow` + `pytest`) | **Blocked (`pillow` missing)** |
| **TC-18** | Security: path traversal & filename sanitization | Upload `../../evil name.png`, query `FileStore.save_upload("../x", ...)` | Crafted filenames / IDs | Filename sanitized; `..` traversal rejected; note AUD-014 (`foo/bar`) tracked for M3 | No | **Partial** (`FileStore` tested via stdlib) | **Partial** (HTTP upload blocked by `pillow`) |

---

## 2. Dataset & Labeling Rules for ML Tests (TC-01 to TC-06)

- Store real test datasets locally under `data/eval/` (**git-ignored** — never commit raw dataset files).
- Provide a CSV or JSON manifest with columns `image_path,label,category` (example: `genuine/cam01.jpg,real,genuine`).
- Use canonical labels from [model_output_schema.md](../integration/model_output_schema.md):
  - `ai_generation`: `real`, `ai_generated`, `inconclusive`
  - `manipulation`: `authentic`, `manipulated`, `inconclusive`
- Only compute accuracy/precision/recall/F1 when **real ground-truth labels and real model predictions** exist (`status == "success"` and non-null `prediction`).
