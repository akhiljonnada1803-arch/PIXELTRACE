# VERITAS — Known Limitations

> **Document Status:** Phase 5 Technical Documentation (Member 4)  
> **Scope:** Technical, data, modeling, engineering, legal, and licensing limitations of VERITAS as of commit `be481e1`.

---

## 1. Current Implementation Limitations (Verified)

- **No active ML detectors yet:** `ai_detector.py` and `manipulation_detector.py` are stubs returning `unavailable`. No real AI-generation or manipulation accuracy exists yet.
- **Forensics & reporting are stubs:** `metadata_service.py`, `ela_service.py`, `noise_service.py`, and `report_service.py` (HTTP `501`) are unimplemented.
- **Fusion always outputs `inconclusive`:** `FusionService` does not yet apply calibrated thresholds or conflict-resolution rules (`AUD-010`).
- **No frontend UI:** `frontend/` contains only `.gitkeep`, and `CORSMiddleware` is not yet configured (`AUD-016`).
- **No authentication or rate limiting:** Intended for localhost demos only (`AUD-020`).
- **Open robustness findings (from Phase 3 audit & Phase 4 reproduction):**
  - `AUD-001`: Python 3.12 is not installed locally; `pillow` and `pytest` are absent globally, blocking `test_foundation.py` and Pillow validation tests.
  - `AUD-003`: Detector/forensic exceptions inside `/api/analyze` are not isolated with `try/except`.
  - `AUD-004`: Full upload buffered in RAM before file-size check.
  - `AUD-005`: No explicit `PIL.Image.DecompressionBombError` handler or pixel-count cap.
  - `AUD-006`: Synchronous inference/IO inside `async def analyze_image` blocks the event loop.
  - `AUD-008`: `get_analysis_heatmap()` ignores injected `OUTPUTS_DIR`.
  - `AUD-009` *(reproduced live in Phase 4 with `WinError 32`)*: SQLite connections are not explicitly closed and use `delete` journal mode.
  - `AUD-007`: Runtime `ModelOutput` Pydantic model is more permissive than `integration_contract.json`.

---

## 2. Dataset & Licensing Limitations

- **Format & compression shortcuts:** Public benchmarks (e.g., Columbia, CASIA v2) can leak capture/compression differences that models memorize instead of true tampering cues.
- **Small localization benchmarks:** COVERAGE (100 pairs), CoMoFoD (260 sets), and Columbia Uncompressed (363 images) are better suited for evaluation stress tests than broad training.
- **Video-to-image domain shift:** Deepfake datasets (FF++, Celeb-DF, DFDC) are video-based; extracting still frames introduces codec artifacts and potential split leakage if not grouped by source video/identity.
- **License mismatch risk:** VERITAS's root [LICENSE](../LICENSE) is **MIT**, whereas **GenImage**, **TruFor**, **Noiseprint**, **SBI**, **ManTra-Net**, **FaceForensics++**, **Celeb-DF**, **CASIA v2**, **CoMoFoD**, and **COVERAGE** restrict use to non-commercial academic/research purposes (verified in [dataset_research.md](../research/dataset_research.md) and [model_comparison.md](../research/model_comparison.md)). Only **IMD2020** (CC BY 4.0), **PSCC-Net** (MIT), **UniversalFakeDetect** (MIT), and **CAT-Net v2** (Apache 2.0 code / CC-BY 4.0 weights) offer permissive terms among surveyed options.

---

## 3. Model Generalization & Media Degradation

- **Unseen generators:** AI-generated image detectors trained on older GANs or specific diffusion models often experience sharp degradation on newer unseen generators.
- **Compression & social-media re-encoding:** Resizing, cropping, screenshots, blurring, and multi-pass JPEG compression weaken or erase ELA differentials, DCT quantization traces, noise residuals, and subtle AI artifacts.
- **Metadata fragility:** EXIF tags are routinely stripped by messaging apps and social platforms, and can also be forged or altered.
- **Format scope:** MVP supports `JPEG` and `PNG` only (`WEBP`, `AVIF`, `HEIC`, `TIFF`, video, and audio are out of scope).

---

## 4. False Positives, False Negatives & Calibration

- **False positives:** Genuine repetitive textures (bricks, foliage, crowds) confuse copy-move detectors (measured by COVERAGE); heavy post-processing, HDR pipelines, beauty filters, or legitimate photo retouching can trigger manipulation or AI flags.
- **False negatives:** High-fidelity synthetic images, small localized edits lost during resizing, or heavily compressed face swaps can evade detection.
- **Uncalibrated confidence:** Raw softmax/sigmoid outputs from deep neural networks are frequently overconfident (Guo et al., 2017). Until calibrated on held-out validation data, `confidence` must be treated as an **uncalibrated model score**, never a true probability of authenticity.

---

## 5. Computational & Explainability Limitations

- **Compute constraints:** Compact CNNs (EfficientNet-B0) are feasible on CPU, while transformer/dual-stream localizers (TruFor, CAT-Net) and diffusion-inversion detectors (DIRE) demand substantially higher memory/GPU compute and may time out or require tiling for large images.
- **Explainability limits:** Post-hoc saliency maps (e.g., Grad-CAM) are coarse and can highlight correlated background regions rather than causal manipulation artifacts. Native pixel masks remain probabilistic and threshold-sensitive.
- **Legal disclaimer:** VERITAS provides **probabilistic forensic indicators** to assist human investigators. Outputs do **not** constitute definitive legal proof or courtroom certification.

**Related Docs:** [future_scope.md](future_scope.md) · [dataset_research.md](../research/dataset_research.md) · [project_audit.md](../reports/project_audit.md)
