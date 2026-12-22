# VERITAS — Technical Methodology

> **Document Status:** Phase 5 Technical Documentation (Member 4)  
> **Honesty Rule:** Every pipeline stage below explicitly states whether it is **Implemented**, **Stubbed**, or **Planned**. No unimplemented technique is presented as operational.

---

## 1. Image Ingestion (**Implemented**)

1. Client sends a `multipart/form-data` request to `POST /api/analyze` with field `file`.
2. `analyze_image()` generates a 32-character hex UUID4 `analysis_id` and reads raw bytes (`await file.read()` — bounded chunking tracked as `AUD-004`).
3. `ImageService.ingest()` calls `sha256_bytes(data)` to record a cryptographic digest of the exact uploaded bytes before any analysis touches the file.
4. `FileStore.save_upload()` creates `data/uploads/<analysis_id>/` (with `.resolve()` parent-containment check) and stores:
   - `original.<ext>` — preserved untouched bytes.
   - `working.<ext>` — copied file passed to downstream detectors/forensics.

## 2. Image Validation (**Implemented**)

Implemented in `backend/app/utils/image_validation.py`:
- Rejects empty payloads (`size_bytes == 0`) with `400 invalid_image`.
- Rejects payloads larger than `MAX_UPLOAD_SIZE_MB` (default `10 MB`) with `413 payload_too_large`.
- Opens bytes with Pillow, executes `Image.verify()` to check container integrity, then reopens to read `format`, `width`, and `height`.
- Enforces `img.format.upper()` in `ALLOWED_IMAGE_FORMATS` (`{"JPEG", "PNG"}`), preventing extension-spoofed files.
- Sanitizes `original_filename` via regex `[^A-Za-z0-9._-]+`, strips leading/trailing dots/underscores, and truncates to 100 characters.
- *Known gaps (not yet implemented):* explicit `PIL.Image.DecompressionBombError` handling / max-pixel cap (`AUD-005`), and full pixel decoding via `img.load()`.

## 3. Metadata Extraction (**Stubbed — Member 3**)

- **Current behavior:** `MetadataService.extract()` returns `{"status": "unavailable", "reason": "Metadata extraction scheduled for Phase 4."}`.
- **Intended methodology (PRD FR-05):** Extract format, size, dimensions, EXIF tags, camera make/model, timestamps, and editing software hints (via Pillow or ExifTool).
- **Interpretation rule:** Metadata is strictly a **supporting indicator**. Absence of EXIF (common after social-media re-uploads or screenshots) must never be treated as proof of manipulation or AI generation; conversely, valid EXIF can be forged or stripped.

## 4. AI-Generated Image Detection (**Stubbed — Member 1**)

- **Current behavior:** `AIDetectorService` (`model_name="efficientnet-b0-genimage"`, `model_version="0.1.0-stub"`) returns `is_available() -> False`, `status="unavailable"`, `prediction=None`, `confidence=None`.
- **Intended methodology (PRD FR-02 & `research/model_comparison.md`):** Binary image-level classification (e.g., EfficientNet-B0 baseline or CLIP-based UniversalFakeDetect) loaded once at startup/lazy-init. Outputs canonical labels `"real"`, `"ai_generated"`, or `"inconclusive"` with `localization_available=False`.
- **Design distinction:** A fully AI-generated image lacks a spliced "tampered vs. pristine" boundary, so spatial manipulation masks are not expected from this track.

## 5. Image Manipulation Detection (**Stubbed — Member 2**)

- **Current behavior:** `ManipulationDetectorService` (`model_name="manipulation-detector"`, `model_version="0.1.0-stub"`) returns `is_available() -> False`, `status="unavailable"`, `prediction=None`, `confidence=None`.
- **Intended methodology (PRD FR-03 & `research/model_comparison.md`):** Dedicated deep-learning detector targeting splicing, copy-move, or facial manipulation (candidate MIT/Apache-2.0 options include PSCC-Net and CAT-Net v2; TruFor and SBI carry non-commercial academic licenses). Outputs canonical labels `"authentic"`, `"manipulated"`, or `"inconclusive"`.
- **Integrity rule:** VERITAS must not claim detection support for any manipulation type (e.g., face-swap vs. splicing vs. copy-move) until that capability is actually integrated and tested on labeled data.

## 6. Error Level Analysis — ELA (**Stubbed — Member 3**)

- **Current behavior:** `ELAService.analyze()` returns `{"status": "unavailable", "reason": "ELA analysis scheduled for Phase 4."}`.
- **Intended methodology (Krawetz, 2007):** Re-save the input image at a fixed JPEG quality factor and compute the scaled absolute pixel difference against the input to highlight regions with differing recompression error characteristics.
- **Forensic caveat:** ELA is **not standalone proof**. Edge density, flat regions, PNG inputs, and multi-generation JPEG compression distort error maps and cause false interpretations.

## 7. Noise Inconsistency Analysis (**Stubbed — Member 3**)

- **Current behavior:** `NoiseService.analyze()` returns `{"status": "unavailable", "reason": "Noise analysis scheduled for Phase 4."}`.
- **Intended methodology (PRD FR-06):** Estimate local high-frequency noise residuals (e.g., block-wise variance or denoising residuals) to look for regional inconsistencies across an image.
- **Forensic caveat:** Heavy JPEG compression, denoising filters, resizing, and low-light ISO variations degrade residual cues; full device-level PRNU attribution requires reference images from the alleged camera.

## 8. Heatmap & Mask Generation (**API Partial / Model Stubbed**)

- **Implemented:** `GET /api/results/{analysis_id}/heatmap` checks `localization_available` and serves `settings.OUTPUTS_DIR / heatmap_path` with path-containment protection.
- **Not yet implemented:** No model currently generates mask or heatmap PNGs, and no `GET /api/results/{analysis_id}/mask` endpoint exists yet (`AUD-011`).
- **Rule:** `localization_available` must be `True` **only** when valid mask/heatmap files exist under `outputs/<analysis_id>/`.

## 9. Evidence Fusion (**Stubbed Fallback — Member 3**)

- **Current behavior:** `FusionService.fuse()` preserves individual detector outputs, records unavailable-detector reasons in `evidence_summary.fusion_reasoning`, and returns `AssessmentCategory.inconclusive` (even if mocked detectors report `status="success"` — `AUD-010`).
- **Target methodology (PRD FR-07 & `research/model_comparison.md`):**
  1. Never average uncalibrated scores across models.
  2. Calibrate probabilities against validation data (e.g., temperature scaling; Guo et al., 2017) when labeled datasets exist.
  3. Account for missing/failed detectors gracefully and avoid double-counting correlated cues (e.g., ELA + JPEG quantization traces).
  4. Map conflicting high-confidence signals explicitly to `inconclusive` with written reasoning.
  5. Keep `ai_detection` and `manipulation_detection` separate inside `AnalysisResponse`.

## 10. Confidence Interpretation (**Contract Rule Defined**)

- Confidence values in `ModelOutput` are constrained to `[0.0, 1.0]` or `null` when unavailable/failed.
- **Never fabricate scores** when a model is absent, crashes, or is uncertain.
- Every integrated model card must explicitly document: (a) whether `confidence` denotes `P(predicted_class)` or `P(fake_class)`, and (b) whether the score is raw logit/softmax or empirically calibrated.
- Raw neural network confidence is **not** a calibrated legal probability.

## 11. Forensic Reporting (**Stubbed — HTTP `501`**)

- **Current behavior:** `GET /api/results/{analysis_id}/report` returns `404` for unknown IDs and `501 resource_unavailable` for stored analyses via `ReportService.generate_pdf()`.
- **Planned methodology (PRD FR-09):** Generate a downloadable PDF (via ReportLab) containing `analysis_id`, timestamp, original image info & SHA-256 hash, individual AI & manipulation results with model names/versions, valid localization visuals, metadata/ELA/noise findings, `fusion_reasoning`, known limitations, and an explicit non-legal-proof disclaimer (matching `ReportMetadata.disclaimer` in `backend/app/schemas/reports.py`).

## 12. Evaluation Methodology (**Infrastructure Implemented — No ML Results Yet**)

- Automated dataset runner: [test_runner.py](../testing/test_runner.py) (records actual outputs and timing; never substitutes fake predictions).
- Metrics engine: [evaluation_metrics.py](../testing/evaluation_metrics.py) (accuracy, precision, recall, F1, confusion matrix, FPR, FNR, per-class stats; returns `None` on zero denominators).
- Current ML metric status: **`insufficient_data`** pending real Member 1/2 models and labeled datasets.

**Related Docs:** [system_architecture.md](system_architecture.md) · [technical_specification.md](technical_specification.md) · [limitations.md](limitations.md) · [model_comparison.md](../research/model_comparison.md)
