# VERITAS Team Responsibility & Integration Tracker

> **Status:** Phase 2 Baseline (Member 4) — commit `be481e1`  
> **Verification Rule:** No teammate's deliverable is marked `Verified` or `Complete` without direct code/branch evidence in this repository.

---

## 1. Master Integration Checklist

| Member | Deliverable | Required Input | Expected Output | Dependencies | Integration Status | Verification Status |
|---|---|---|---|---|---|---|
| **Member 1** (AI Gen) | `AIDetectorService` (`ai_detector.py`) + trained/pretrained weights in `models/ai_detector/` | `working_path: Path` (JPEG/PNG), `analysis_id: str` | `ModelOutput` (`task="ai_generation"`, labels `real`/`ai_generated`/`inconclusive`) | Python 3.11/3.12 env, PyTorch, dataset/weights license check | **Pending** (stub only in `be481e1`) | **Not Verified** |
| **Member 1** (AI Gen) | Model card: score meaning, calibration, training subset & unseen-generator test note | Real evaluation predictions + ground truth | Markdown doc in `models/ai_detector/` | Trained checkpoint + held-out test split | **Pending** | **Not Verified** |
| **Member 2** (Manipulation) | `ManipulationDetectorService` (`manipulation_detector.py`) + weights in `models/manipulation_detector/` | `working_path: Path` (JPEG/PNG), `analysis_id: str` | `ModelOutput` (`task="manipulation"`, labels `authentic`/`manipulated`/`inconclusive`) | Python 3.11/3.12 env, PyTorch/OpenCV, model license check | **Pending** (stub only in `be481e1`) | **Not Verified** |
| **Member 2** (Manipulation) | Mask & heatmap artifact writer under `outputs/<analysis_id>/` | Valid inference localization tensor | Relative `mask_path`, `heatmap_path`, `localization_available=True` | Writable `OUTPUTS_DIR` | **Pending** | **Not Verified** |
| **Member 3** (Backend) | FastAPI gateway, upload validation, SHA-256, SQLite store, `/health`, `/analyze`, `/results/{id}`, `/heatmap` | Multipart JPEG/PNG upload | Validated `AnalysisResponse` & stored files | `backend/requirements.txt` | **Implemented** (Phase 1 foundation) | **Code Inspected** (`pytest` not yet executed locally) |
| **Member 3** (Backend) | `MetadataService` (EXIF, dimensions, timestamps, software) | `working_path: Path` | Structured dict (`status` + extracted fields) | Pillow / ExifTool | **Pending** (stub) | **Not Verified** |
| **Member 3** (Backend) | `ELAService` & `NoiseService` | `working_path: Path`, `analysis_id: str` | Structured dict + optional visual path under `outputs/` | Pillow / NumPy / OpenCV | **Pending** (stub) | **Not Verified** |
| **Member 3** (Backend) | `FusionService` (calibrated + conflict-aware + missing-model handling) | `ai_detection`, `manipulation_detection`, `evidence_summary` | `AssessmentCategory` + `fusion_reasoning` | Member 1 & 2 real outputs + calibration check | **Stub only** (always `inconclusive`) | **Not Verified** |
| **Member 3** (Backend) | `ReportService` (PDF export via ReportLab) | `AnalysisResponse` | Downloadable PDF bytes (`application/pdf`) | `reportlab` | **Pending** (returns HTTP `501`) | **Not Verified** |
| **Member 3** (Backend) | Frontend UI (`frontend/`) | REST API endpoints | React investigation UI | Completed API contract | **Pending** (`.gitkeep` only) | **Not Verified** |
| **Member 4** (R&D/QA) | Research docs (`research/*.md`) | Primary papers, repos, datasets | 5 verified research markdown files | Web research | **Completed (Phase 2)** | **Ready for Review** |
| **Member 4** (R&D/QA) | Integration contract (`integration/*`) | Existing `backend/app/schemas/` & routes | `integration_contract.json` + 3 spec docs | Phase 1 inspection | **Completed (Phase 2)** | **Ready for Schema Validation** |
| **Member 4** (R&D/QA) | Project audit (`reports/project_audit.md`) | Full repo inspection | Prioritized findings report | Phase 2 complete | **Planned (Phase 3)** | **Pending** |
| **Member 4** (R&D/QA) | Automated testing & metrics (`testing/*`) | `test_cases`, runner, metrics scripts | Real test outputs (no fabricated metrics) | Python env with `pillow` & `pytest` | **Planned (Phase 4)** | **Pending** |
| **Member 4** (R&D/QA) | Technical docs (`documentation/*`), roadmap, final review | Verified repo state + test results | Full documentation suite | Phases 3–5 | **Planned (Phases 5–7)** | **Pending** |

---

## 2. Pre-Integration Sign-Off Gates

Before merging Member 1 or Member 2 branches into `main`, verify:
1. `ModelOutput` validates cleanly with `app.schemas.models.ModelOutput` and matches [integration_contract.json](integration_contract.json).
2. `is_available()` accurately returns `False` when weights are missing (no silent fake predictions).
3. Weights are loaded once (singleton/lazy-init), not on every call to `predict()`.
4. Errors inside `predict()` return `status="failed"` with `prediction=null`, `confidence=null`, and a safe `error` string.
5. Localization paths are **relative to `outputs/`** and files exist on disk before setting `localization_available=True`.
6. License terms of code, weights, and training dataset are documented and flagged against VERITAS's MIT `LICENSE`.
7. `processing_time_ms` is measured for actual inference duration (`>= 0`).
