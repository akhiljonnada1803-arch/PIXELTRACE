# VERITAS — Technical Specification

> **Document Status:** Phase 5 Technical Specification (Member 4)  
> **Source of Truth:** Actual repository files at commit `be481e1` (`backend/`), verified against [integration_contract.json](../integration/integration_contract.json).

---

## 1. Technology Stack

| Layer | Technology | Status in Repository |
|---|---|---|
| API Framework | FastAPI (`>=0.115.0`) | **Implemented** (`backend/requirements.txt`) |
| ASGI Server | Uvicorn (`uvicorn[standard]>=0.30.0`) | **Implemented** (`backend/requirements.txt`) |
| Validation / Config | Pydantic (`>=2.9.0`), `pydantic-settings` (`>=2.5.0`) | **Implemented** (`backend/requirements.txt`) |
| Image Parsing | Pillow (`>=10.4.0`) | **Listed** in `requirements.txt` (missing in current global Python 3.14.6) |
| Multipart Uploads | `python-multipart` (`>=0.0.12`) | **Implemented** (`backend/requirements.txt`) |
| Database | SQLite (Python stdlib `sqlite3`) | **Implemented** (`data/veritas.db`) |
| Testing | `pytest` (`>=8.3.0`), `httpx` (`>=0.27.0`), stdlib `unittest` | **Listed / Created** (`pytest` missing globally; stdlib QA suite active) |
| ML / Vision *(planned)* | PyTorch, `torchvision`, OpenCV, NumPy | **Not yet added** (recommend separate `requirements-ml.txt`) |
| Reporting *(planned)* | ReportLab | **Not yet added** |
| Frontend *(planned)* | React | **Planned** (`frontend/` empty) |

---

## 2. Python Version Recommendation

- **Recommended shared environment:** **Python 3.12** (user-approved in Phase 4) or **Python 3.11** for maximum compatibility with older academic PyTorch/OpenCV forensic repos.
- **Current local machine status (verified 2026-12-22):** Only **Python 3.14.6** is installed; Python 3.12 is not yet installed. `backend/.venv` creation is currently blocked pending Python 3.12 installation (or explicit approval to use `3.14.6` temporarily).
- **Avoid:** Free-threaded `3.14t` builds for CV/ML extensions (see [model_comparison.md](../research/model_comparison.md)).

---

## 3. Configuration (`backend/app/core/config.py`)

| Setting | Type | Default | Env Override |
|---|---|---|---|
| `APP_NAME` | `str` | `"VERITAS"` | Yes |
| `APP_VERSION` | `str` | `"0.1.0"` | Yes |
| `API_PREFIX` | `str` | `"/api"` | Yes |
| `MAX_UPLOAD_SIZE_MB` | `int` | `10` | Yes |
| `ALLOWED_IMAGE_FORMATS` | `set[str]` | `{"JPEG", "PNG"}` | Yes |
| `DATA_DIR` | `Path` | `<REPO_ROOT>/data` | Yes *(warning: `.env.example` uses `../data`, which depends on CWD — `AUD-012`)* |
| `OUTPUTS_DIR` | `Path` | `<REPO_ROOT>/outputs` | Yes |
| `REPORTS_DIR` | `Path` | `<REPO_ROOT>/reports` | Yes |
| `LOG_LEVEL` | `str` | `"INFO"` | Yes |

Derived properties: `max_upload_bytes` (`MAX_UPLOAD_SIZE_MB * 1024 * 1024`), `db_path` (`DATA_DIR / "veritas.db"`). Reads `backend/.env` with `extra="ignore"`.

---

## 4. API Endpoints

Full payload examples: [api_specification.md](../integration/api_specification.md).

| Method & Path | Response Schema / Content | HTTP Codes | Implementation Status |
|---|---|---|---|
| `GET /api/health` | `HealthResponse` | `200` | **Implemented** |
| `POST /api/analyze` | `AnalysisResponse` (multipart `file`) | `200`, `400` (`invalid_image`), `413` (`payload_too_large`), `422` (FastAPI default) | **Implemented** (services stubbed) |
| `GET /api/results/{analysis_id}` | `AnalysisResponse` | `200`, `404` (`analysis_not_found`) | **Implemented** |
| `GET /api/results/{analysis_id}/heatmap` | Image file (`FileResponse`) | `200`, `404` (`analysis_not_found` / `resource_unavailable`) | **Implemented** (`AUD-008` DI fix open) |
| `GET /api/results/{analysis_id}/report` | `application/pdf` attachment | `404` (`analysis_not_found`), `501` (`resource_unavailable`) | **Stubbed** |
| `GET /api/results/{analysis_id}/mask` | Binary mask file | — | **Proposed only (not implemented)** |

---

## 5. Pydantic Schemas (`backend/app/schemas/`)

- **`ModelOutput`** (`models.py`): `model_name`, `model_version`, `task`, `status` (`"success" | "unavailable" | "failed"`), `prediction` (`Optional[str]`), `confidence` (`Optional[float]`, `[0.0, 1.0]`), `processing_time_ms` (`int >= 0`), `localization_available` (`bool`), `mask_path` (`Optional[str]`), `heatmap_path` (`Optional[str]`), `error` (`Optional[str]`).
  - *Contract note:* Runtime schema is currently more permissive than `integration_contract.json` (`AUD-007`). Do not tighten without team approval.
- **`ImageInfo`** (`analysis.py`): `original_filename`, `stored_format`, `size_bytes`, `width`, `height`, `sha256`.
- **`AnalysisResponse`** (`analysis.py`): `analysis_id`, `status` (`AnalysisStatus`), `overall_assessment` (`AssessmentCategory`), `image_info`, `ai_detection`, `manipulation_detection`, `metadata`, `forensic_analysis`, `evidence_summary`, `created_at`.
- **`HealthResponse`** (`common.py`): `status`, `app_name`, `version`, `models: dict[str, bool]`.
- **`ErrorResponse`** (`common.py`): `{"error": {"code": str, "message": str}}`.
- **`ReportMetadata`** (`reports.py`): Defined but currently unused (`AUD-018`).

---

## 6. Model Integration Contract

- Machine-readable JSON Schema: [integration_contract.json](../integration/integration_contract.json)
- Field rules & member guides: [model_output_schema.md](../integration/model_output_schema.md)
- Existing doc: [integration_contract.md](../docs/integration_contract.md)
- Required adapter interface:
  - `is_available() -> bool`
  - `predict(image_path: Path, analysis_id: str) -> ModelOutput`
- Model loading policy: lazy-init/startup singleton (`@lru_cache` in `backend/app/api/dependencies.py`), never per request.
- Canonical labels: `ai_generation` → `real | ai_generated | inconclusive`; `manipulation` → `authentic | manipulated | inconclusive`.

---

## 7. Database Design (`backend/app/storage/analysis_store.py`)

Single SQLite table in `<DATA_DIR>/veritas.db`:

```sql
CREATE TABLE IF NOT EXISTS analyses (
    analysis_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    result_json TEXT NOT NULL
)
```

- Uses parameterized SQL queries (`?`).
- `save()` uses `INSERT OR REPLACE`.
- **Known issue (`AUD-009`, reproduced in Phase 4):** Connections are not explicitly closed and `PRAGMA journal_mode` defaults to `delete` (recommend `contextlib.closing` + `WAL` + `timeout`).

---

## 8. File Storage Layout (Git-Ignored Runtime Paths)

| Directory | Contents | Path Rule |
|---|---|---|
| `data/uploads/<analysis_id>/` | `original.<ext>` (immutable), `working.<ext>` (analysis copy) | Contained inside `DATA_DIR / "uploads"` |
| `data/veritas.db` | SQLite analysis store | Configured via `Settings.db_path` |
| `outputs/<analysis_id>/` | Planned `mask.png`, `heatmap.png` | `ModelOutput` stores **relative** path inside `outputs/` |
| `reports/` | Planned PDF reports (note: currently ignored by `.gitignore`) | Configured via `REPORTS_DIR` |
| `models/ai_detector/`, `models/manipulation_detector/` | Model weights (`*.pt`, `*.pth`, `*.onnx`, `*.safetensors` git-ignored) | Empty placeholders today |

---

## 9. Installation & Execution Commands

```powershell
# 1. Create Python 3.12 virtual environment (install Python 3.12 first if missing)
py -3.12 -m venv backend\.venv
backend\.venv\Scripts\python -m pip install --upgrade pip
backend\.venv\Scripts\pip install -r backend\requirements.txt

# 2. Run API server locally (bind to localhost; no auth/rate limiting implemented)
cd backend
.\.venv\Scripts\uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
# OpenAPI docs: http://127.0.0.1:8000/docs

# 3. Run existing foundation tests (requires pillow + pytest in backend/.venv)
.\.venv\Scripts\pytest -v

# 4. Run Member 4 stdlib QA suite (from repo root)
python -m unittest discover -s testing -p "test_qa_suite.py" -v

# 5. Run dataset evaluation runner (once models & data/eval exist)
python testing\test_runner.py --dataset-dir data\eval --mode service --output testing\last_run.json --compute-metrics
```

**Related Docs:** [system_architecture.md](system_architecture.md) · [api_specification.md](../integration/api_specification.md) · [integration_checklist.md](../integration/integration_checklist.md) · [testing/README.md](../testing/README.md)
