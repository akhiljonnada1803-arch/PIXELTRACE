# PIXELTRACE Shared Model Integration Contract

Maintained by **Member 4**. Implemented by **Member 1** (AI Detector) and **Member 2** (Manipulation Detector). Integrated by **Member 3** (Backend Lead).

## Standard Model Output Schema

Every model adapter must return a JSON-serializable object matching `app.schemas.models.ModelOutput`:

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

## Field Rules

| Field | Type | Rules |
|---|---|---|
| `model_name` | `string` | Unique identifier (e.g. `"efficientnet-b0-genimage"`). |
| `model_version` | `string` | Semantic or checkpoint version (e.g. `"1.0.0"`). |
| `task` | `string` | `"ai_generation"` or `"manipulation"`. |
| `status` | `string` | One of `"success"`, `"unavailable"`, `"failed"`. |
| `prediction` | `string \| null` | Label (e.g. `"real"`, `"ai_generated"`, `"manipulated"`, `"authentic"`, `"inconclusive"`), or `null` if failed/unavailable. |
| `confidence` | `float \| null` | Score in `[0.0, 1.0]` with documented meaning, or `null` when unavailable. **Never fabricate scores.** |
| `processing_time_ms` | `int` | Non-negative inference duration in milliseconds. |
| `localization_available` | `bool` | `true` only if valid mask/heatmap files were generated. |
| `mask_path` | `string \| null` | Application-relative path under `outputs/` or `null`. |
| `heatmap_path` | `string \| null` | Application-relative path under `outputs/` or `null`. |
| `error` | `string \| null` | Structured error message when `status` is `"failed"` or `"unavailable"`. |

## Integration Interface

Each detector service exposes:
- `is_available() -> bool`
- `predict(image_path: Path, analysis_id: str) -> ModelOutput`

Model weights must be loaded once at startup/lazy-init, never per request.
