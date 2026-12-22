# VERITAS Model Output Schema Specification

> **Status:** Phase 2 Specification (Member 4)  
> **Source of truth:** `app.schemas.models.ModelOutput` in [models.py](../backend/app/schemas/models.py) and [integration_contract.md](../docs/integration_contract.md).  
> **Compatibility rule:** This schema preserves the existing backend `ModelOutput` fields verbatim—no breaking renames or removals.

---

## 1. Exact Pydantic Structure (`ModelOutput`)

```json
{
  "model_name": "model_identifier",
  "model_version": "version",
  "task": "detection_task",
  "status": "success",
  "prediction": "prediction_label",
  "confidence": null,
  "processing_time_ms": 0,
  "localization_available": false,
  "mask_path": null,
  "heatmap_path": null,
  "error": null
}
```

## 2. Field-by-Field Contract

| Field | JSON Type | Required | Constraints | Meaning & Member Rules |
|---|---|---|---|---|
| `model_name` | `string` | Yes | Non-empty unique ID | e.g., `"efficientnet-b0-genimage"` (Member 1) or `"pscc-net-mit"` / `"cat-net-v2"` (Member 2). |
| `model_version` | `string` | Yes | Non-empty version string | Semantic version or checkpoint tag (e.g., `"1.0.0"`, `"0.1.0-stub"`). |
| `task` | `string` | Yes | `"ai_generation"` or `"manipulation"` | Must match the detector slot in `AnalysisResponse`. |
| `status` | `string` | Yes | `"success"`, `"unavailable"`, `"failed"` | Use `"unavailable"` if weights/deps are absent; `"failed"` if inference threw an exception. |
| `prediction` | `string \| null` | No (default `null`) | Recommended labels below | **Must be `null`** when `status` is `"unavailable"` or `"failed"`. |
| `confidence` | `number \| null` | No (default `null`) | `[0.0, 1.0]` inclusive or `null` | Document whether score is probability of predicted class or fake-class probability. **Never fabricate scores.** |
| `processing_time_ms` | `integer` | No (default `0`) | `>= 0` | Wall-clock inference time in milliseconds (excluding one-time startup weight load). |
| `localization_available` | `boolean` | No (default `false`) | `true` only if valid file exists | Always `false` for image-level AI-generation detectors. |
| `mask_path` | `string \| null` | No (default `null`) | Relative path under `outputs/` | e.g., `"<analysis_id>/mask.png"`. Never an absolute OS path. |
| `heatmap_path` | `string \| null` | No (default `null`) | Relative path under `outputs/` | e.g., `"<analysis_id>/heatmap.png"`. Served by `GET /api/results/{analysis_id}/heatmap`. |
| `error` | `string \| null` | No (default `null`) | Short structured text or `null` | Populate when `status` is `"failed"` or `"unavailable"`; do **not** leak raw stack traces or secrets. |

---

## 3. Recommended Prediction Labels

- **AI-generation detector (`task: "ai_generation"`):** `"real"`, `"ai_generated"`, `"inconclusive"`
- **Manipulation detector (`task: "manipulation"`):** `"authentic"`, `"manipulated"`, `"inconclusive"`

> **Note on Pydantic validation:** Current `models.py` types `prediction` as `Optional[str]` and `task` as `str` (permissive). Members should still follow the exact canonical strings above so Member 3's `FusionService` does not break on casing or synonym drift (`"fake"` vs. `"ai_generated"`).

---

## 4. Valid Example Payloads

### Example A — Member 1 AI Detector (Success)
```json
{
  "model_name": "efficientnet-b0-genimage",
  "model_version": "1.0.0",
  "task": "ai_generation",
  "status": "success",
  "prediction": "ai_generated",
  "confidence": 0.87,
  "processing_time_ms": 142,
  "localization_available": false,
  "mask_path": null,
  "heatmap_path": null,
  "error": null
}
```
*(Illustrative schema example only — not an experimental result.)*

### Example B — Member 2 Manipulation Detector (Success with Localization)
```json
{
  "model_name": "pscc-net",
  "model_version": "1.0.0",
  "task": "manipulation",
  "status": "success",
  "prediction": "manipulated",
  "confidence": 0.74,
  "processing_time_ms": 620,
  "localization_available": true,
  "mask_path": "a1b2c3d4/mask.png",
  "heatmap_path": "a1b2c3d4/heatmap.png",
  "error": null
}
```
*(Illustrative schema example only — not an experimental result.)*

### Example C — Runtime Failure (Safe Graceful Degradation)
```json
{
  "model_name": "manipulation-detector",
  "model_version": "1.0.0",
  "task": "manipulation",
  "status": "failed",
  "prediction": null,
  "confidence": null,
  "processing_time_ms": 38,
  "localization_available": false,
  "mask_path": null,
  "heatmap_path": null,
  "error": "Inference failed: OOM or unsupported image channel layout."
}
```

---

## 5. How Each Member Connects Their Component

### Member 1 (`backend/app/services/ai_detector.py`)
1. Place weights inside `models/ai_detector/` (already git-ignored for `*.pt`, `*.pth`, `*.onnx`, `*.safetensors`).
2. Load weights lazily once inside `AIDetectorService` (singleton via `get_ai_detector()`).
3. Implement `is_available() -> bool` to verify weights file and dependencies exist.
4. Implement `predict(image_path: Path, analysis_id: str) -> ModelOutput` catching inference errors and returning `status="failed"` rather than crashing the API.
5. Document what `confidence` means (e.g., `P(predicted_label)` vs `P(ai_generated)`) and whether it is calibrated.

### Member 2 (`backend/app/services/manipulation_detector.py`)
1. Place weights inside `models/manipulation_detector/` (git-ignored).
2. Load weights lazily once inside `ManipulationDetectorService` (singleton via `get_manipulation_detector()`).
3. Write mask/heatmap PNGs strictly under `settings.OUTPUTS_DIR / analysis_id /` and store **relative** paths (`f"{analysis_id}/heatmap.png"`, `f"{analysis_id}/mask.png"`).
4. Set `localization_available=True` **only** after verifying the output file(s) exist and are non-empty.
5. Document which manipulation types (splicing, copy-move, face-swap) were actually validated.

### Member 3 (`backend/app/services/` & `backend/app/api/routes/`)
1. Wrap detector calls in `analysis.py` so unexpected exceptions cannot abort other services.
2. Implement `MetadataService`, `ELAService`, `NoiseService`, `EvidenceService`, `FusionService`, and `ReportService` returning structured dicts with `"status": "success" | "unavailable" | "failed"`.
3. Add `GET /api/results/{analysis_id}/mask` if binary masks are exposed to the frontend.
4. Pass `settings.OUTPUTS_DIR` into services/dependencies cleanly rather than importing global `settings` inside route handlers.
