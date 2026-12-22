# VERITAS — Final Technical Review & Project Readiness Audit

> **Phase:** Phase 7 (Member 4 — Independent Senior Architect, ML Systems, QA & Documentation Reviewer)  
> **Repository:** `C:\Project\PIXELTRACE` (Git commit `be481e1`, branch `main`)  
> **Review Date:** 2026-12-22  
> **Scope:** Read-only final review. **Only this file (`reports/final_technical_review.md`) was created in Phase 7.** No production, model, frontend, test, contract, research, or documentation files were modified. No packages were installed.  
> **Git Tracking Status:** **IGNORED by Git** (verified via `git check-ignore -v reports/final_technical_review.md` → `.gitignore:24:reports/*`).

---

## 1. Executive Summary

VERITAS (`PIXELTRACE` repo) has a **clean, well-organized Phase 1 FastAPI backend foundation** paired with comprehensive, honest, non-fabricated R&D, integration contract, audit, QA infrastructure, technical documentation, and innovation roadmap deliverables produced by Member 4 across Phases 1–6.

**However, VERITAS is NOT currently an operational image forensics product or demo-ready application.** Specifically:
1. Both ML detectors (`ai_detector.py`, `manipulation_detector.py`), metadata, ELA, noise, calibrated fusion, PDF reporting, and the React frontend are **stubs or empty placeholders**.
2. Python `3.12` is **not installed locally**, and `pillow`, `pytest`, `torch`, `torchvision`, `cv2`, `numpy`, `reportlab`, and `sklearn` are **missing** from the only installed interpreter (`Python 3.14.6`). The FastAPI app **cannot import** (`ModuleNotFoundError: No module named 'PIL'`).
3. **22 audit findings remain confirmed open** (none fixed during Phases 1–7 because production fixes were assigned to Member 3), including missing exception isolation (`AUD-003`), unbounded upload buffering (`AUD-004`), missing decompression-bomb handling (`AUD-005`), blocking inference in `async def` (`AUD-006`), permissive `ModelOutput` validation (`AUD-007`), global `settings.OUTPUTS_DIR` coupling (`AUD-008`), and a **live-reproduced SQLite file-handle leak (`AUD-009`, `WinError 32`)**.
4. **Zero real ML benchmark or evaluation results exist.**
5. A **major license alignment decision** remains open between the repo's **MIT** `LICENSE` and commonly cited **non-commercial academic** datasets/models.

---

## 2. Repository State (Re-Verified Live)

- **Git commit:** `be481e1` (`feat: initialize VERITAS Phase 1 backend foundation`) — still the sole commit on `main`.
- **Modified tracked files:** **None** (`git diff --stat` is empty).
- **Untracked deliverable directories added across Phases 2–6:** `integration/`, `research/`, `testing/`, `documentation/`.
- **Ignored local deliverables under `reports/`:** `reports/project_audit.md` (Phase 3), `reports/final_technical_review.md` (Phase 7).
- **Empty placeholder directories (`.gitkeep` only):** `frontend/`, `models/ai_detector/`, `models/manipulation_detector/`, `data/`, `outputs/`.
- **Root config & license:** `.gitignore`, `LICENSE` (MIT © 2026 VERITAS Team), `README.md`, `prd` (duplicate of `docs/PRD.md`).

---

## 3. Feature Implementation Matrix

Statuses used: **Implemented and verified** · **Implemented but not fully tested** · **Partially implemented** · **Stubbed** · **Planned** · **Blocked by missing dependency or artifact**.

| # | Feature | Status | Supporting Evidence (Files / Symbols / Lines) |
|---:|---|---|---|
| 1 | Image upload and validation | **Blocked by missing dependency** *(code implemented)* | `backend/app/api/routes/analysis.py:34-48`, `services/image_service.py:21-38`, `utils/image_validation.py:29-60`. Code exists, but cannot import/run without `PIL` (`pillow`). Also lacks chunked cap (`AUD-004`) and decompression-bomb guard (`AUD-005`). |
| 2 | SHA-256 hashing | **Implemented and verified** | `backend/app/utils/hashing.py:4-5` (`sha256_bytes`). Verified by `test_sha256_bytes_matches_hashlib` (**PASS**). |
| 3 | AI-generated image detection | **Stubbed** *(and blocked by missing artifact/ML deps)* | `backend/app/services/ai_detector.py:11-22` (`AIDetectorService`, `is_available() -> False`, `status="unavailable"`). `models/ai_detector/` has only `.gitkeep`. |
| 4 | Image manipulation detection | **Stubbed** *(and blocked by missing artifact/ML deps)* | `backend/app/services/manipulation_detector.py:11-22` (`ManipulationDetectorService`, `is_available() -> False`, `status="unavailable"`). `models/manipulation_detector/` has only `.gitkeep`. |
| 5 | Metadata analysis | **Stubbed** | `backend/app/services/metadata_service.py:8-9` returns `{"status": "unavailable", ...}`. |
| 6 | ELA analysis | **Stubbed** | `backend/app/services/ela_service.py:8-9` returns `{"status": "unavailable", ...}`. |
| 7 | Noise analysis | **Stubbed** | `backend/app/services/noise_service.py:8-9` returns `{"status": "unavailable", ...}`. |
| 8 | Suspicious-region localization | **Stubbed** *(API route partial)* | Model output stubbed (`localization_available=False`, `mask_path=None`, `heatmap_path=None`); `/heatmap` route exists (`analysis.py:92-107`) but no `/mask` route exists. |
| 9 | Evidence fusion | **Stubbed** | `backend/app/services/fusion_service.py:15-31` always returns `AssessmentCategory.inconclusive` even when two detectors return `status="success"` (`AUD-010`). |
| 10 | Confidence calibration | **Planned** | Not present in `backend/`. Only documented in `research/innovation_roadmap.md` and `research/innovation_experiments.md`. |
| 11 | Inconclusive & human-review handling | **Partially implemented** | `AssessmentCategory.inconclusive` enum (`schemas/common.py:16`) and `fusion_reasoning` exist; structured `human_review_required` flag & conflict rules are **not** implemented. |
| 12 | SQLite persistence | **Implemented but not fully tested** *(bug reproduced)* | `backend/app/storage/analysis_store.py:7-43` (`AnalysisStore`). Save/get assertions succeed, but cleanup raises `PermissionError: [WinError 32]` (`AUD-009`) due to unclosed connection; `journal_mode=delete`. |
| 13 | Heatmap retrieval | **Implemented but not fully tested** *(DI bug open)* | `backend/app/api/routes/analysis.py:92-107` (`get_analysis_heatmap`). Blocked from HTTP test by missing `PIL`/`pytest`; ignores injected `OUTPUTS_DIR` (`AUD-008`). |
| 14 | Mask retrieval | **Planned** | `ModelOutput.mask_path` exists (`schemas/models.py:16`), but **no** `/api/results/{analysis_id}/mask` route exists (`AUD-011`). |
| 15 | PDF report generation | **Stubbed** | `backend/app/services/report_service.py:8-9` raises `ResourceUnavailableError(..., status_code=501)`. Verified by `test_report_service_stub_raises_501` (**PASS**). |
| 16 | Frontend | **Planned** | `frontend/` contains only `.gitkeep`. `CORSMiddleware` absent in `main.py` (`AUD-016`). |
| 17 | Evaluation pipeline | **Implemented and verified** *(for harness; ML runs blocked)* | `testing/evaluation_metrics.py`, `testing/test_runner.py`, `testing/test_qa_suite.py` verified via `unittest` (**12 pass**) and CLI smoke test. Real ML evaluation blocked by missing models & `data/eval/`. |
| 18 | Error handling & service isolation | **Partially implemented** | `VeritasError` hierarchy & handler exist (`core/exceptions.py:5-39`, **PASS**); missing per-service `try/except` in `analysis.py:51-57` (`AUD-003`), missing global `Exception`/`RequestValidationError` handlers (`AUD-013`). |

---

## 4. Audit Finding Recheck (Re-Verified Live)

No production code was changed since commit `be481e1`, so **zero prior audit findings have been fixed**.

| Finding | Recheck Status | Live Verification Evidence & Impact |
|---|---|---|
| **AUD-001** (Critical) — Missing `pillow`, `pytest` | **Confirmed open** | Live check: `PIL: False`, `pytest: False`; `import app.main` raises `ModuleNotFoundError: No module named 'PIL'` at `image_validation.py:5`; `python -m pytest` fails. Blocks startup & backend tests. |
| **AUD-002** (Critical) — Detector stubs | **Confirmed open** | `AIDetectorService.is_available()` and `ManipulationDetectorService.is_available()` return `False`; `models/*` contain only `.gitkeep`. Blocks MVP detection. |
| **AUD-003** (Critical) — No exception isolation | **Confirmed open** | `analysis.py:51-57` invokes detectors and forensic services directly without `try/except`. One crash fails the entire `/api/analyze` request (`500`). |
| **AUD-004** (High) — Unbounded upload buffering | **Confirmed open** | `analysis.py:47` calls `await file.read()` with no chunked cap prior to `validate_image_bytes()`. Memory/DoS risk under large uploads. |
| **AUD-005** (High) — Decompression-bomb gap | **Confirmed open** | `image_validation.py:41-48` catches `(UnidentifiedImageError, OSError, ValueError)` — does **not** catch `DecompressionBombError`, set max pixel cap, or call `img.load()`. *(Live Pillow trigger cannot run until `PIL` is installed.)* |
| **AUD-006** (High) — Sync inference in `async def` | **Confirmed open** | `analysis.py:34, 51-77`: `async def analyze_image` runs all inference, hashing, disk writes, and SQLite saves synchronously on the event loop. Will block concurrent clients (incl. `/api/health`). |
| **AUD-007** (High) — Permissive `ModelOutput` | **Confirmed open** | Live probe succeeded with `ModelOutput(model_name='', model_version='', task='invalid', status='failed', prediction='fake', confidence=0.9, localization_available=True, mask_path='/etc/passwd', extra_field='x')`. Contract drift risk. |
| **AUD-008** (High) — Global `settings.OUTPUTS_DIR` | **Confirmed open** | `analysis.py:104-105` accesses global `settings.OUTPUTS_DIR` directly rather than an injected dependency, bypassing `test_foundation.py:23` `tmp_path` overrides. |
| **AUD-009** (High) — SQLite connection lifecycle | **Confirmed open** | Live probe confirmed `PRAGMA journal_mode` = `delete` AND `test_analysis_store_roundtrip_and_missing` failed with `PermissionError: [WinError 32]` on temp `veritas.db` cleanup. |
| **AUD-010** (Medium) — Fusion always `inconclusive` | **Confirmed open** | `fusion_service.py:15-26` returns `inconclusive` even for two `status="success"` inputs (verified in `test_detector_stubs_and_fusion_current_behavior`). |
| **AUD-011** (Medium) — Missing `/mask` route | **Confirmed open** | No `/results/{analysis_id}/mask` route in `analysis.py`. |
| **AUD-012** (Medium) — `.env.example` CWD-relative paths | **Confirmed open** | Live probe: `Settings(_env_file='PIXELTRACE/backend/.env.example').DATA_DIR` resolved to `..\data` (relative to CWD, not `REPO_ROOT`). |
| **AUD-013** (Medium) — Missing global/422 handlers | **Confirmed open** | `core/exceptions.py:33-39` handles only `VeritasError`. FastAPI `422` and uncaught `500` bypass `ErrorResponse`. |
| **AUD-014** (Medium) — `FileStore` nested IDs | **Confirmed open** | Live probe: `FileStore(tmp).save_upload('foo/bar', b'1', '.jpg')` created nested subdir (`AUD014_OPEN: True`). Not HTTP-exploitable today because `analysis.py:46` uses `uuid4().hex`. |
| **AUD-015** (Medium) — No failure cleanup / retention | **Confirmed open** | No `shutil.rmtree` / `unlink` cleanup or delete endpoint in `backend/app/`. Orphaned uploads & unencrypted sensitive EXIF/image persistence. |
| **AUD-016** (Medium) — No `CORSMiddleware` | **Confirmed open** | `main.py` registers no CORS middleware; browser calls from a separate React origin will fail. |
| **AUD-017** (Low) — Phase 4 service stubs | **Confirmed open** | `metadata_service.py`, `ela_service.py`, `noise_service.py`, `report_service.py` remain stubs. |
| **AUD-018** (Low) — Unused `ReportMetadata` | **Confirmed open** | Defined in `schemas/reports.py:5-11`, referenced nowhere else. |
| **AUD-019** (Low) — Hardcoded format error text | **Confirmed open** | `image_validation.py:51` hardcodes `"Allowed: JPEG, PNG."`. |
| **AUD-020** (Low) — Silent `.env` ignores / no auth | **Confirmed open** | `config.py:20` sets `extra="ignore"`; no auth/rate limiting (bind localhost only). |
| **AUD-021** (Low) — Foundation test gaps | **Confirmed open** | `backend/tests/test_foundation.py` untouched (5 basic tests only). |
| **AUD-022** (Low) — Duplicate `prd` & ignored `reports/` | **Confirmed open** | Intentionally preserved per Phase 2 user decisions. |

---

## 5. Test & Environment Verification (Live Execution)

- **Active Python interpreter:** `Python 3.14.6` (`C:\Users\ganti\AppData\Local\Programs\Python\Python314\python.exe`).
- **Other Python interpreters (`py -0p`):** None found (**Python 3.12 is NOT installed**).
- **Critical package presence:**
  - Present: `fastapi`, `uvicorn`, `pydantic`, `pydantic_settings`, `multipart` (`python-multipart`), `httpx`.
  - Missing: `PIL` (`pillow`), `pytest`, `torch`, `torchvision`, `cv2` (`opencv-python`), `numpy`, `reportlab`, `sklearn` (`scikit-learn`).
- **Compilation (`compileall` on `backend/app`, `backend/tests`, `testing`):** **PASS** (exit code `0`).
- **Backend import (`import app.main`):** **FAIL** — `ModuleNotFoundError: No module named 'PIL'` (`image_validation.py:5`).
- **Existing backend suite (`python -m pytest PIXELTRACE/backend/tests`):** **BLOCKED / NOT EXECUTED** — `No module named pytest` (5 tests unexecuted).
- **Member 4 QA suite (`python -m unittest discover -s PIXELTRACE/testing -p "test_qa_suite.py" -v`):**
  - **Total:** 15 tests (0.136s)
  - **Passed:** **12**
  - **Failed / Error:** **1** (`test_analysis_store_roundtrip_and_missing` — `PermissionError: [WinError 32]` reproducing `AUD-009`)
  - **Skipped / Blocked:** **2** (`test_valid_jpeg_and_png_validation`, `test_rejects_empty_corrupted_and_gif` — `PIL` missing)
- **ML evaluation availability (`test_runner.py` / `evaluation_metrics.py`):** Harness operational; **real ML evaluation BLOCKED** (no checkpoints, no `data/eval/` datasets).

### Exact Aggregate Test Counts

| Category | Count |
|---|---:|
| Passed | **12** *(QA stdlib tests)* + **1** compilation check |
| Failed / Error | **1** *(`AUD-009` SQLite handle leak)* |
| Skipped (missing `PIL`) | **2** *(QA Pillow validation tests)* |
| Blocked / Not Executed | **5** *(`test_foundation.py`)* + **6** *(ML scenarios `TC-01`–`TC-06`)* |

**Consequences of missing items:** Without Python 3.12 + `pillow`/`pytest`, FastAPI cannot launch and HTTP tests cannot run; without checkpoints and `data/eval/`, zero detection accuracy, latency, calibration, or localization claims can be substantiated.

---

## 6. Four-Member Integration Readiness

### Contract Adequacy Gaps (Found in `integration/integration_contract.json` & `backend/app/schemas/models.py`)
1. **Confidence semantics not machine-readable:** `ModelOutput` stores `confidence: float | null` without `score_type` / `confidence_meaning` (e.g., `P(predicted_label)` vs `P(ai_generated)`) or `calibrated: bool` — documented in prose only (`model_output_schema.md`).
2. **Heatmap & mask binary specs missing:** `integration_contract.json` specifies relative paths under `outputs/` but does **not** define image format (PNG), bit depth/channel layout (grayscale `[0,255]` binary mask vs. RGB colormap heatmap), mask threshold, or resolution alignment (original vs. resized input).
3. **Device / timeout / concurrency contract missing:** No specification for CPU vs. CUDA fallback, max inference timeout, memory budget, or thread-safety under FastAPI threadpools/workers.
4. **Error-handling structure:** `error: Optional[str]` is free text rather than structured `{code, message}` (retryable vs. fatal).
5. **Versioning & checkpoint provenance:** `model_version` is free text with no field for checkpoint SHA-256 or license identifier.
6. **Dependency conflict risk:** `backend/requirements.txt` mixes API and test deps and lacks a separate `requirements-ml.txt` for PyTorch/OpenCV (`3.12` recommended; `3.14` risks legacy repo breakage).
7. **Schema enforcement gap:** `AUD-007` remains open until Members 1–3 agree to tighten `ModelOutput`.

### Unresolved Work Responsibility Matrix

| Member | Assigned Work | Why This Role Owns It |
|---|---|---|
| **Member 1** | Implement `AIDetectorService`, supply weights + model card (score meaning, calibration, dataset/weights license, unseen-generator test split). | Owns AI-generation model development and inference behavior. |
| **Member 2** | Implement `ManipulationDetectorService`, define mask/heatmap pixel spec, verify outputs exist before `localization_available=True`, document supported manipulation types & licenses. | Owns manipulation detection & localization artifacts. |
| **Member 3** | Fix `AUD-003`, `AUD-004`, `AUD-005`, `AUD-006`, `AUD-008`, `AUD-009`, `AUD-011`–`AUD-016`; implement `MetadataService`, `ELAService`, `NoiseService`, `FusionService`, `ReportService`; set up React frontend (`frontend/`). | Owns backend runtime, storage, API, fusion, reporting, and integration. |
| **Member 4** | Maintain `integration_contract.json` (add `score_type`, `calibrated`, mask/heatmap pixel specs once agreed), run Phase 4 suite on Python 3.12 `backend/.venv` once installed, execute Experiments 1–3 when real models + `data/eval/` exist, update model/result docs honestly. | Owns R&D, cross-team contract standards, QA, and technical documentation. |

---

## 7. Research, Dataset, and Licensing Audit

- **Attribution & honesty verified:** All research docs (`research/existing_systems.md`, `model_comparison.md`, `dataset_research.md`, `novelty_analysis.md`, `research_references.md`, `innovation_roadmap.md`, `innovation_experiments.md`) cite primary papers/repos, distinguish *proposed* from *implemented*, contain **zero fabricated experimental results**, and avoid claiming baseline techniques (ELA, EXIF, EfficientNet, Grad-CAM, PDF export) as original inventions.
- **Potential overclaim check:** Passed — `innovation_roadmap.md` explicitly classifies Areas 1–7 mostly as *established techniques* or *engineering integration improvements*, reserving *potential research contribution* strictly for validated fusion/abstention under shift.
- **Dataset vs. code vs. weights separation:** Properly separated across `dataset_research.md`, `model_comparison.md`, and `innovation_experiments.md`:
  - **Permissive verified options:** `UniversalFakeDetect` (MIT code — verify CLIP checkpoint terms), `PSCC-Net` (MIT code — verify pretrained weights provenance), `CAT-Net v2` (Apache 2.0 code / CC-BY 4.0 weights & datasets), `IMD2020` (CC BY 4.0 dataset).
  - **Non-commercial / restricted / unlicensed:** `GenImage` (CC BY-NC-SA 4.0 / non-commercial), `TruFor` (non-profit academic), `Noiseprint` (non-profit academic), `Self-Blended Images` (research-only), `ManTra-Net` (non-commercial), `CNNDetection` (CC BY-NC-SA 4.0), `DIRE` / `NPR` / `MVSS-Net` (no explicit permissive OSI license verified), `FaceForensics++` (code MIT / data custom ToU), `Celeb-DF` (non-commercial academic), `DFDC` (Meta research terms), `CASIA v2` / `CoMoFoD` / `COVERAGE` / `Columbia` (academic/research only).
- **MIT `LICENSE` note:** The repo's root MIT license covers **only the VERITAS team's own code** and **does NOT override** third-party dataset, checkpoint, or GPL-3.0 (`Sherloq`) restrictions.
- **License decisions requiring human confirmation:** Confirm academic-only hackathon scope vs. commercial-compatible MIT redistribution before selecting Member 1/2 weights and datasets.

---

## 8. Documentation Consistency Findings

**Cross-folder link check (re-verified live):** `TOTAL_LINKS=101 BROKEN=0` across `docs/`, `integration/`, `research/`, `testing/`, and `documentation/`.

| File & Section | Conflicting Statement | Verified Current Behavior | Recommended Owner |
|---|---|---|---|
| `docs/architecture.md` (Step 2) | *"validates magic bytes and image integrity via Pillow"* | `image_validation.py` uses Pillow `Image.verify()` / `format` only (no standalone header/magic library). Clarify wording. | Member 3 / 4 |
| `backend/.env.example:4-6` vs `core/config.py:15-17` | `DATA_DIR=../data` (CWD-relative) vs `REPO_ROOT / "data"` | Running from repo root with `.env.example` copied creates `..\data` outside repo (`AUD-012`). | Member 3 |
| `docs/PRD.md` Section 8 vs `backend/requirements.txt` | Lists PyTorch, OpenCV, ExifTool, ReportLab, React | Only FastAPI/uvicorn/pydantic/Pillow/multipart/pytest/httpx are listed in `requirements.txt`. | Member 3 / 4 |
| `docs/PRD.md` Section 10 vs `analysis.py:34-77` | Notes `/api/analyze` may return async `processing` response | Current implementation runs synchronously and always returns `completed`. | Member 3 |
| `integration/integration_contract.json` vs `schemas/models.py` | Strict `task` enum, `minLength: 1`, `additionalProperties: false`, null on fail | `models.py` accepts looser payloads (`AUD-007`). | Team sign-off (M1–M4) |
| `reports/final_technical_review.md` & `project_audit.md` vs `.gitignore:24` | Audit/review docs stored in `reports/` | Ignored by Git (`reports/*`); local-only unless `.gitignore` is intentionally updated. | User / Team lead |
| Root `prd` vs `docs/PRD.md` | Identical duplicate file | Left untouched per Phase 2 decision (`AUD-022`). | User / Team lead |

---

## 9. Readiness Assessment

| Target Scenario | Readiness | Rationale |
|---|---|---|
| **1. Internal team integration** | **Ready with limitations** | Contract, schemas, docs, QA harness, and architecture exist; needs Python 3.12 env, `AUD-003`/`AUD-007`/`AUD-008`/`AUD-009` fixes, and mask/confidence spec extensions. |
| **2. Local technical demonstration** | **Not ready** | App cannot import (`PIL` missing); both detectors, forensics, fusion, PDF reporting, and frontend are stubs/empty. |
| **3. Hackathon submission** | **Not ready** | Core MVP acceptance criteria in `docs/PRD.md` Section 15 (items 3–12) are unfulfilled, zero real ML outputs or metrics exist. |
| **4. Academic research submission** | **Not ready** | Literature review & experiment *designs* are strong, but zero experimental results, baselines, calibration curves, or model cards exist yet. |
| **5. Public GitHub release** | **Ready with limitations** *(as Phase 1 scaffold + docs only)* | Clean scaffold, zero leaked secrets/datasets, strong honest docs — **must** label README clearly as *foundation/scaffold (models pending)* and decide whether `reports/*.md` should be tracked. |
| **6. Commercial redistribution** | **Not ready** | MIT `LICENSE` does not cover planned non-commercial datasets/checkpoints; auth, rate limiting, retention/deletion, privacy encryption, and security hardening (`AUD-004`, `AUD-005`, `AUD-015`, `AUD-020`) are absent. |

---

## 10. Prioritized Action Plan (Top 10 Next Actions)

### Must Fix Before Demo
1. **Install Python 3.12, create `backend/.venv`, and install `backend/requirements.txt`** (`AUD-001`) — unblocks app startup, `pytest`, and Pillow tests.
2. **Fix `AnalysisStore` handle leak + enable SQLite WAL/timeout** (`AUD-009`, Member 3) — eliminates live `WinError 32` error.
3. **Add per-service `try/except` fault isolation & offload sync inference from `async def`** (`AUD-003`, `AUD-006`, Member 3) — prevents single-model crashes and event-loop freezes.
4. **Integrate Member 1 AI detector & Member 2 manipulation/localization detector** (`AUD-002`) — using verified pretrained checkpoints with documented licenses & model cards.
5. **Implement `MetadataService`, `ELAService`, `NoiseService`, transparent `FusionService` rules, `ReportService` PDF, and basic React UI + `CORSMiddleware`** (`AUD-010`, `AUD-016`, `AUD-017`, Member 3).

### Must Fix Before Submission
6. **Add bounded upload streaming + `DecompressionBombError`/max-pixel cap + inject `OUTPUTS_DIR` + add `/mask` route** (`AUD-004`, `AUD-005`, `AUD-008`, `AUD-011`, Member 3).
7. **Populate local `data/eval/` manifest and run `test_runner.py` + `evaluation_metrics.py` (Experiments 1–3)** (Member 4) — replace `insufficient_data` with real verified metrics, FPR, FNR, ECE, and IoU/pixel F1.

### Must Fix Before Public Release
8. **Extend & enforce `ModelOutput` contract** (`AUD-007`: `score_type`, `calibrated`, mask/heatmap pixel spec, strict Pydantic validators) + fix `.env.example` paths (`AUD-012`), global error handlers (`AUD-013`), and `FileStore` ID regex (`AUD-014`).
9. **Finalize licensing compliance & README status disclosure** — ensure no restricted weights/datasets are bundled under MIT `LICENSE` and document setup/demo honesty clearly.

### Future Improvements
10. **Add auth/rate limiting, upload retention/deletion (`DELETE /api/results/{id}`), C2PA Content Credentials verification, async worker queue + PostgreSQL, and continuous unseen-generator benchmarking.**

---

## 11. Human Decisions Required

1. **Python 3.12 installation:** Install Python 3.12 locally (or explicitly authorize a temporary Python `3.14.6` backend-only venv) to unblock `pytest` and Pillow checks.
2. **Licensing policy:** Confirm academic non-commercial hackathon use vs. MIT-compatible commercial redistribution (governs Member 1/2 checkpoint & dataset choices).
3. **Contract tightening (`AUD-007`):** Approve adding `score_type`/`calibrated`, mask/heatmap specs, and strict Pydantic validators before Member 1/2 finalize adapters.
4. **Git tracking for `reports/` & duplicate `prd`:** Confirm whether to keep `reports/*.md` local/ignored or adjust `.gitignore`, and whether to retain/remove root `prd`.
5. **Phase 3/4 remediation ownership:** Confirm Member 3 starts fixing `AUD-003`–`AUD-016` on a backend branch.

---

## 12. Explicit Limitations of This Audit

- **No live HTTP / Pillow execution:** Because `PIL` and `pytest` are absent from the local environment, `POST /api/analyze`, `GET /api/health`, `GET /api/results/{id}/heatmap`, `DecompressionBombError` triggering, and `backend/tests/test_foundation.py` could **not** be executed directly.
- **No ML inspection:** Neither `models/ai_detector/` nor `models/manipulation_detector/` contains code or weights, so inference accuracy, latency, memory usage, GPU compatibility, calibration, and localization quality could **not** be assessed.
- **No frontend inspection:** `frontend/` is empty (`.gitkeep` only).
- **No external penetration/load test:** Security review was limited to static code inspection and targeted local Python probes (`ModelOutput`, `FileStore`, `AnalysisStore`, `Settings`).
- **No external branch audit:** Only local `main` at commit `be481e1` was inspected; any unpushed work by Members 1–3 on external branches/machines is outside scope.
