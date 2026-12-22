# VERITAS API Specification

> **Status:** Phase 2 Specification (Member 4), aligned with commit `be481e1`  
> **Base URL prefix:** `/api` (configured by `Settings.API_PREFIX` in [config.py](../backend/app/core/config.py))  
> **Source of truth:** [main.py](../backend/app/main.py), [health.py](../backend/app/api/routes/health.py), [analysis.py](../backend/app/api/routes/analysis.py), [reports.py](../backend/app/api/routes/reports.py), [exceptions.py](../backend/app/core/exceptions.py).

---

## 1. Error Response Envelope

All `VeritasError` exceptions return JSON matching `ErrorResponse` ([common.py](../backend/app/schemas/common.py)):

```json
{
  "error": {
    "code": "invalid_image",
    "message": "File is corrupted or not a valid image."
  }
}
```

| HTTP Status | Error Code | Trigger | Implemented? |
|---|---|---|---|
| `400` | `invalid_image` | Empty upload, corrupted bytes, or format outside `{JPEG, PNG}` | Yes |
| `404` | `analysis_not_found` | Unknown `analysis_id` on result/heatmap/report routes | Yes |
| `404` | `resource_unavailable` | Heatmap unavailable or missing on disk | Yes |
| `413` | `payload_too_large` | Upload exceeds `MAX_UPLOAD_SIZE_MB` (default `10` MB) | Yes |
| `501` | `resource_unavailable` | PDF report generation not yet implemented | Yes (stub) |

> **Note:** Missing `file` multipart field returns FastAPI's default HTTP `422 Unprocessable Entity` validation error unless overridden.

---

## 2. Implemented Endpoints

### 2.1 `GET /api/health`
- **Purpose:** Verify service status and detector availability.
- **Response (`200 OK`, `HealthResponse`):**
```json
{
  "status": "ok",
  "app_name": "VERITAS",
  "version": "0.1.0",
  "models": {
    "ai_detector": false,
    "manipulation_detector": false
  }
}
```
- **Current behavior:** Returns `false` for both detectors until Members 1 and 2 integrate weights and `is_available()` returns `true`.

### 2.2 `POST /api/analyze`
- **Purpose:** Upload an image, validate integrity, store original + working copy, execute detectors/forensics, fuse evidence, persist to SQLite, and return `AnalysisResponse`.
- **Request:** `multipart/form-data` with required field `file` (JPEG or PNG; `.jpg`, `.jpeg`, `.png` content validated via Pillow).
- **Current validation steps:**
  1. Non-empty byte check.
  2. Byte-length check against `MAX_UPLOAD_SIZE_MB` (default `10` MB).
  3. Pillow `Image.verify()` + reopen to extract `format`, `width`, `height`.
  4. Format whitelist check: `JPEG` or `PNG` only.
  5. Filename sanitization (`[A-Za-z0-9._-]+`, max 100 chars) and SHA-256 hash.
  6. Immutable `original.<ext>` and `working.<ext>` stored under `data/uploads/<analysis_id>/`.
- **Response (`200 OK`, `AnalysisResponse`):**
```json
{
  "analysis_id": "a1b2c3d4...",
  "status": "completed",
  "overall_assessment": "inconclusive",
  "image_info": {
    "original_filename": "sample.png",
    "stored_format": "PNG",
    "size_bytes": 12345,
    "width": 512,
    "height": 512,
    "sha256": "0000...64_lowercase_hex_chars"
  },
  "ai_detection": {
    "model_name": "efficientnet-b0-genimage",
    "model_version": "0.1.0-stub",
    "task": "ai_generation",
    "status": "unavailable",
    "prediction": null,
    "confidence": null,
    "processing_time_ms": 0,
    "localization_available": false,
    "mask_path": null,
    "heatmap_path": null,
    "error": "AI-generation detector not yet integrated."
  },
  "manipulation_detection": {
    "model_name": "manipulation-detector",
    "model_version": "0.1.0-stub",
    "task": "manipulation",
    "status": "unavailable",
    "prediction": null,
    "confidence": null,
    "processing_time_ms": 0,
    "localization_available": false,
    "mask_path": null,
    "heatmap_path": null,
    "error": "Manipulation detector not yet integrated."
  },
  "metadata": {
    "status": "unavailable",
    "reason": "Metadata extraction scheduled for Phase 4."
  },
  "forensic_analysis": {
    "ela": {
      "status": "unavailable",
      "reason": "ELA analysis scheduled for Phase 4."
    },
    "noise": {
      "status": "unavailable",
      "reason": "Noise analysis scheduled for Phase 4."
    }
  },
  "evidence_summary": {
    "observed_indicators": [],
    "metadata_available": false,
    "forensics_available": false,
    "fusion_reasoning": [
      "AI-generation detector unavailable.",
      "Manipulation detector unavailable."
    ]
  },
  "created_at": "2026-12-22T06:55:00+00:00"
}
```

### 2.3 `GET /api/results/{analysis_id}`
- **Purpose:** Retrieve a stored analysis result from SQLite.
- **Response:** `200 OK` (`AnalysisResponse`) or `404` (`analysis_not_found`).

### 2.4 `GET /api/results/{analysis_id}/heatmap`
- **Purpose:** Serve the manipulation heatmap image stored under `outputs/`.
- **Security check:** Resolves `settings.OUTPUTS_DIR / heatmap_path` and confirms it remains strictly inside `settings.OUTPUTS_DIR`.
- **Response:** `200 OK` (binary image via `FileResponse`) or `404` (`analysis_not_found` / `resource_unavailable`).

### 2.5 `GET /api/results/{analysis_id}/report`
- **Purpose:** Generate and download a PDF investigation report (`veritas-{analysis_id}.pdf`).
- **Current status:** **Stub only — returns HTTP `501`** (`resource_unavailable`: `"PDF report generation is not yet implemented (Phase 4)."`), or `404` (`analysis_not_found`).

---

## 3. Proposed Future Extensions (NOT Yet Implemented)

Do **not** call or depend on these until Member 3 implements and tests them:

| Proposed Endpoint | Purpose | Why Proposed |
|---|---|---|
| `GET /api/results/{analysis_id}/mask` | Download binary manipulation mask (`mask_path`) | `ModelOutput` already carries `mask_path`, but only `/heatmap` currently has a route. |
| `GET /api/results/{analysis_id}/ela` | Serve generated ELA visualization | Once `ELAService` produces an output image in Phase 4. |
| `GET /api/results/{analysis_id}/noise` | Serve generated noise-residual visualization | Once `NoiseService` produces an output image in Phase 4. |
