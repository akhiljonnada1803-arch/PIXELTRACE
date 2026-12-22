# VERITAS — System Architecture

> **Document Status:** Phase 5 Technical Documentation (Member 4)  
> **Source of Truth:** `backend/app/` (commit `be481e1`), [architecture.md](../docs/architecture.md), [integration_contract.json](../integration/integration_contract.json)  
> **Legend:** **Implemented** = live working code · **Stubbed** = callable placeholder returning `unavailable` / `inconclusive` / `501` · **Planned** = empty directory or not yet written.

---

## 1. High-Level Layered Architecture

```mermaid
flowchart TD
    UI["Frontend UI (React) — PLANNED"]
    API["FastAPI Gateway (/api) — IMPLEMENTED"]
    IMG["ImageService + Validation + SHA-256 — IMPLEMENTED"]
    FS["FileStore (data/uploads) — IMPLEMENTED"]
    DB["AnalysisStore (SQLite data/veritas.db) — IMPLEMENTED (AUD-009)"]
    OUT["Outputs Store (outputs/) — IMPLEMENTED (Heatmap route; AUD-008)"]

    AI["AIDetectorService (Member 1) — STUBBED"]
    MANIP["ManipulationDetectorService (Member 2) — STUBBED"]
    META["MetadataService (Member 3) — STUBBED"]
    ELA["ELAService (Member 3) — STUBBED"]
    NOISE["NoiseService (Member 3) — STUBBED"]

    EV["EvidenceService — IMPLEMENTED (minimal)"]
    FUSE["FusionService — STUBBED (returns inconclusive)"]
    REP["ReportService (PDF) — STUBBED (HTTP 501)"]

    UI -->|"HTTP Multipart / JSON"| API
    API --> IMG
    IMG --> FS
    API --> AI
    API --> MANIP
    API --> META
    API --> ELA
    API --> NOISE
    MANIP -.->|"mask/heatmap (when implemented)"| OUT
    AI --> EV
    MANIP --> EV
    META --> EV
    ELA --> EV
    NOISE --> EV
    EV --> FUSE
    AI --> FUSE
    MANIP --> FUSE
    FUSE --> DB
    API --> DB
    API --> REP
    API --> OUT
```

---

## 2. Layer-by-Layer Breakdown

| Layer | Components | Status (Commit `be481e1`) | Notes |
|---|---|---|---|
| **Presentation (Frontend)** | `frontend/` (planned React app) | **Planned** (`.gitkeep` only) | `CORSMiddleware` not yet registered in `main.py` (`AUD-016`). |
| **API Gateway** | `main.py`, `routes/health.py`, `routes/analysis.py`, `routes/reports.py`, `dependencies.py` | **Implemented** | Mounted under `/api`. `dependencies.py` caches service singletons via `@lru_cache`. |
| **Core & Cross-Cutting** | `core/config.py`, `core/logging.py`, `core/exceptions.py` | **Implemented** | `VeritasError` returns structured JSON; FastAPI `422` and uncaught `500` not yet wrapped (`AUD-013`). |
| **Schemas / Contract** | `schemas/common.py`, `models.py`, `analysis.py`, `reports.py` | **Implemented** | `ModelOutput` matches `integration_contract.json` keys; strict validators deferred (`AUD-007`). `ReportMetadata` is unused (`AUD-018`). |
| **Ingestion & Validation** | `services/image_service.py`, `utils/image_validation.py`, `utils/hashing.py` | **Implemented** | Enforces non-empty, `<= MAX_UPLOAD_SIZE_MB`, Pillow `verify()`, `JPEG`/`PNG` only, sanitized filename, SHA-256. Missing streaming cap (`AUD-004`) and `DecompressionBombError` guard (`AUD-005`). |
| **ML Pipelines** | `services/ai_detector.py` (M1), `services/manipulation_detector.py` (M2), `models/` | **Stubbed** | Both expose `is_available() -> bool` and `predict(image_path, analysis_id) -> ModelOutput`. Both return `unavailable`. `models/*` contain only `.gitkeep`. |
| **Traditional Forensics** | `services/metadata_service.py`, `ela_service.py`, `noise_service.py` | **Stubbed** | Return `{"status": "unavailable", "reason": "...Phase 4."}`. |
| **Evidence & Fusion** | `services/evidence_service.py`, `services/fusion_service.py` | **Minimal / Stubbed** | `EvidenceService` checks `"status" == "success"` flags; `FusionService` always returns `AssessmentCategory.inconclusive` (`AUD-010`). |
| **Reporting** | `services/report_service.py`, `routes/reports.py` | **Stubbed** | Raises `ResourceUnavailableError` with HTTP `501`. |
| **Storage** | `storage/file_store.py`, `storage/analysis_store.py` | **Implemented** | Local `data/uploads/<id>/original.<ext>` + `working.<ext>`, SQLite `analyses` table. Connection closing + WAL pending (`AUD-009`). |

---

## 3. Request Sequence Diagram (`POST /api/analyze`)

```mermaid
sequenceDiagram
    actor User as Client / Investigator
    participant API as FastAPI /api/analyze
    participant IMG as ImageService
    participant FS as FileStore
    participant AI as AIDetectorService (Stub)
    participant MD as ManipulationDetectorService (Stub)
    participant FOR as Metadata / ELA / Noise (Stubs)
    participant FUSE as FusionService (Stub)
    participant DB as AnalysisStore (SQLite)

    User->>API: Multipart upload (file)
    API->>API: await file.read() [full body in RAM - AUD-004]
    API->>IMG: ingest(analysis_id, filename, raw_bytes)
    IMG->>IMG: validate_image_bytes() + sha256_bytes()
    IMG->>FS: save_upload(analysis_id, data, ext)
    FS-->>IMG: original.<ext> + working.<ext>
    IMG-->>API: PreparedImage (ImageInfo, paths)

    Note over API,FOR: Executed synchronously inside async route (AUD-006), no try/except isolation (AUD-003)
    API->>AI: predict(working_path, analysis_id)
    AI-->>API: ModelOutput (status="unavailable")
    API->>MD: predict(working_path, analysis_id)
    MD-->>API: ModelOutput (status="unavailable")
    API->>FOR: extract() / analyze()
    FOR-->>API: status="unavailable" dicts

    API->>FUSE: fuse(ai_result, manipulation_result, evidence_summary)
    FUSE-->>API: ("inconclusive", fused_summary)
    API->>DB: save(AnalysisResponse)
    DB-->>API: persisted
    API-->>User: 200 OK AnalysisResponse JSON
```

---

## 4. Pipeline Details & Component Interactions

1. **AI Detection Pipeline (Member 1 — Stubbed):** Receives immutable-source `working_path: Path` and `analysis_id`. Intended to load weights lazily once via `get_ai_detector()` (`@lru_cache`), run image-level classification, and return `ModelOutput` with `task="ai_generation"` and `localization_available=False`.
2. **Manipulation Detection Pipeline (Member 2 — Stubbed):** Receives `working_path` and `analysis_id`. Intended to load weights lazily once via `get_manipulation_detector()`, optionally save `mask.png` and `heatmap.png` under `outputs/<analysis_id>/`, and return `ModelOutput` with `task="manipulation"` and **relative** `mask_path`/`heatmap_path`.
3. **Evidence Collection (Member 3 — Minimal/Stubbed):** `EvidenceService.summarize()` receives `metadata` dict and `forensics` dict (`{"ela": ..., "noise": ...}`). Currently sets `metadata_available` and `forensics_available` booleans and leaves `observed_indicators` empty.
4. **Evidence Fusion (Member 3 — Stubbed):** Combines `ai_result`, `manipulation_result`, and `evidence_summary` into `(AssessmentCategory, dict)`. Currently always outputs `inconclusive` (`AUD-010`).
5. **Report Generation (Member 3 — Stubbed):** `GET /api/results/{analysis_id}/report` looks up `AnalysisResponse` in SQLite and calls `ReportService.generate_pdf()`, which currently raises HTTP `501`.
6. **Artifact Retrieval:** `GET /api/results/{analysis_id}/heatmap` serves `settings.OUTPUTS_DIR / heatmap_path` after verifying directory containment (note `AUD-008`: uses global `settings` instead of injected dependency). No `/mask` route exists yet (`AUD-011`).

---

## 5. Key Architectural Risks Open for Member 3

Tracked in [project_audit.md](../reports/project_audit.md):
- `AUD-003` (Critical): Wrap per-service calls in `try/except` for fault isolation.
- `AUD-004` (High): Stream/bound upload reads before full buffering.
- `AUD-005` (High): Catch `PIL.Image.DecompressionBombError` and cap max pixels.
- `AUD-006` (High): Offload blocking inference/IO from `async def analyze_image`.
- `AUD-008` (High): Inject `OUTPUTS_DIR` into heatmap route.
- `AUD-009` (High, reproduced in Phase 4): Explicitly close SQLite connections and enable `WAL` mode.
- `AUD-016` (Medium): Configure `CORSMiddleware` for React frontend integration.

**Related Docs:** [project_overview.md](project_overview.md) · [technical_specification.md](technical_specification.md) · [methodology.md](methodology.md)
