# PIXELTRACE — ML Model Integration Contract

This document defines the stable integration contract for **Member 1** (AI-Generated Image Detector) and **Member 2** (Manipulation Detection & Localization). Neither model is currently integrated with trained weights; until weights and `predictor.py` are provided, the backend honestly reports `status: "unavailable"` without fabricating predictions or scores.

---

## 1. Shared Output Contract (`ModelOutput`)

Both adapters validate returned dictionaries against `app.models.schemas.ModelOutput`:

| Field | Type | Required | Rules |
|---|---|---|---|
| `model_name` | `string` | Yes | Unique model identifier (e.g. `"efficientnet-b0-genimage"`). |
| `model_version` | `string` | Yes | Checkpoint/semantic version (e.g. `"1.0.0"`). |
| `task` | `string` | Yes | `"ai_generation"` or `"manipulation"`. |
| `status` | `string` | Yes | `"success"`, `"unavailable"`, or `"failed"`. |
| `prediction` | `string \| null` | If `success` | Non-empty label. Must be `null` when unavailable/failed. |
| `confidence` | `float \| null` | Optional | Finite float in `[0.0, 1.0]`. **NaN, `inf`, `-inf`, and values outside `[0, 1]` are rejected.** |
| `processing_time_ms` | `int` | Auto-filled | Non-negative integer milliseconds. |
| `localization_available` | `bool` | Yes | `true` only if valid `mask_path` or `heatmap_path` exists under `outputs/`. |
| `mask_path` | `string \| null` | Optional | Relative path under `outputs/`, e.g. `"<analysis_id>/mask.png"`. |
| `heatmap_path` | `string \| null` | Optional | Relative path under `outputs/`, e.g. `"<analysis_id>/heatmap.png"`. |
| `error` | `string \| null` | If failed/unavailable | Structured error string; never leak stack traces. |

---

## 2. Member 1 — AI-Generated Image Detector

- **Expected Directory**: `models/ai_detector/`
- **Supported Weight Formats**: `model.pt`, `model.pth`, `efficientnet_b0.pth`, `model.onnx`
- **Predictor Interface** (`models/ai_detector/predictor.py`):
  ```python
  def predict(image_path: Path, weights_path: Path, analysis_id: str, device: str = "cpu") -> dict:
      ...
  ```
- **Input Image Requirements**:
  - `image_path` points to a validated `JPEG` or `PNG` working copy on disk (max 25M pixels).
  - Predictor must convert to `RGB` (`Image.open(image_path).convert("RGB")`) and apply its own resize/normalization.
- **Allowed `prediction` Labels**: `"ai_generated"`, `"real"` (or `"inconclusive"`).
- **Confidence Score Interpretation**:
  - Calibrated probability `[0.0, 1.0]` of the predicted class. Scores `< 0.55` are treated as `inconclusive` by `EvidenceFusionEngine`.
- **Device Selection**: `device` is passed as `"cuda"` (if `torch.cuda.is_available()` and `MODEL_DEVICE` is `"auto"`/`"cuda"`) or `"cpu"`.
- **Error Handling**: Raise an exception on unrecoverable failure or return `{"status": "failed", "error": "..."}`.

### Example Output JSON (Member 1)
```json
{
  "model_name": "efficientnet-b0-genimage",
  "model_version": "1.0.0",
  "task": "ai_generation",
  "status": "success",
  "prediction": "ai_generated",
  "confidence": 0.89,
  "processing_time_ms": 42,
  "localization_available": false,
  "mask_path": null,
  "heatmap_path": null,
  "error": null
}
```

---

## 3. Member 2 — Manipulation Detection & Localization

- **Expected Directory**: `models/manipulation_detector/`
- **Supported Weight Formats**: `model.pt`, `model.pth`, `manipulation.pth`, `model.onnx`
- **Predictor Interface** (`models/manipulation_detector/predictor.py`):
  ```python
  def predict(
      image_path: Path,
      weights_path: Path,
      analysis_id: str,
      outputs_dir: Path,
      device: str = "cpu",
  ) -> dict:
      ...
  ```
- **Input Image Requirements**:
  - `image_path` points to a validated `JPEG` or `PNG` working copy on disk.
  - Convert to `RGB` and resize/pad as required by the model; resize output masks back to original image dimensions before saving.
- **Manipulation Probability**: `confidence` in `[0.0, 1.0]` for the predicted label (`"manipulated"` or `"authentic"`).
- **Localization Mask & Heatmap Output**:
  - Save PNG files under `outputs_dir / analysis_id /` (e.g., `mask.png`, `heatmap.png`).
  - Return **relative** paths (`f"{analysis_id}/mask.png"`, `f"{analysis_id}/heatmap.png"`).
  - The adapter verifies the files exist strictly inside `outputs_dir` (preventing path traversal).
  - If localization cannot be produced, set `localization_available: false`, `mask_path: null`, `heatmap_path: null`.
- **Device Selection & Error Handling**: Same as Member 1.

### Example Output JSON (Member 2)
```json
{
  "model_name": "manipulation-localization-unet",
  "model_version": "1.0.0",
  "task": "manipulation",
  "status": "success",
  "prediction": "manipulated",
  "confidence": 0.84,
  "processing_time_ms": 115,
  "localization_available": true,
  "mask_path": "a1b2c3d4/mask.png",
  "heatmap_path": "a1b2c3d4/heatmap.png",
  "error": null
}
```

---

## 4. Thread-Safety & Model Caching Requirements

1. `BaseDetector._load_custom_predictor()` imports `predictor.py` **once** using a `threading.Lock()`.
2. Inside `predictor.py`, load and cache model weights **once** at module level (protected by a `threading.Lock()`) keyed by `(str(weights_path), device)`. **Never** call `torch.load(...)` on every `predict()` call.
3. Wrap PyTorch inference in `with torch.no_grad():` (or `torch.inference_mode()`).
4. Do not mutate shared global tensors or PIL images across requests.

---

## 5. Model Integration Checklist

- [ ] Weight file placed in `models/ai_detector/` or `models/manipulation_detector/` using a supported filename.
- [ ] `predictor.py` created in the same folder implementing the exact `predict(...)` signature.
- [ ] Model weights cached once with `threading.Lock()` and `model.eval()`.
- [ ] `torch.inference_mode()` enabled; supports both `"cpu"` and `"cuda"` `device`.
- [ ] `confidence` is `None` or a finite float in `[0.0, 1.0]` (never `NaN`/`Inf`).
- [ ] Localization files (Member 2) written to `outputs_dir / analysis_id /` and returned as relative paths.
- [ ] `GET /api/models/status` reports `"available": true`.
- [ ] End-to-end test executed with real weights and sample images.
