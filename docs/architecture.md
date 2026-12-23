# PIXELTRACE Architecture

## Request & Analysis Flow

1. `POST /api/analyze` receives a multipart image upload (`JPEG` / `PNG`).
2. `image_service` validates magic bytes and image integrity via Pillow, enforces size limits, computes SHA-256, sanitizes the filename, and stores both the immutable original and a working copy under `data/uploads/<analysis_id>/`.
3. Detection and forensic services run independently on the working copy:
   - `ai_detector` (Member 1)
   - `manipulation_detector` (Member 2)
   - `metadata_service`, `ela_service`, `noise_service` (Member 3)
4. `fusion_service` combines available evidence into one of four assessments (`likely_authentic`, `likely_ai_generated`, `likely_manipulated`, `inconclusive`) without averaging uncalibrated scores.
5. `analysis_store` persists the structured result to SQLite (`data/pixeltrace.db`) for retrieval via `GET /api/results/{analysis_id}`.
6. `report_service` generates downloadable PDF reports via `GET /api/results/{analysis_id}/report` (Phase 4).

## Repository Layout

- `backend/app/api/` — FastAPI routes and dependencies
- `backend/app/core/` — Configuration, logging, and domain exceptions
- `backend/app/schemas/` — Pydantic request/response and model contract schemas
- `backend/app/services/` — Image handling, detectors, forensics, fusion, reporting
- `backend/app/storage/` — Local file store and SQLite analysis store
- `backend/app/utils/` — Hashing and image validation utilities
