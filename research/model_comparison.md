# Technical & Model Comparison Across Forensic Domains

> **Status:** Phase 2 R&D Deliverable (Member 4)  
> **Project:** VERITAS (`PIXELTRACE` repository, commit `be481e1`)  
> **Policy:** No accuracy, precision, recall, or F1 values are invented or copied without matching benchmark context. All quantitative evaluations of VERITAS must wait until actual trained/integrated models run in Phase 4+ against labeled ground-truth datasets.

---

## 1. Domain-by-Domain Technical Analysis (9 Required Areas)

### 1.1 AI-Generated Image Detection
- **What it does:** Estimates whether an entire image was synthesized by a generative model (GAN, diffusion model, etc.) rather than captured by a camera.
- **How it works:** Binary/multi-class classifiers trained on real vs. synthetic imagery inspect either spatial/frequency artifacts (e.g., EfficientNet-B0, CNNDetection/ResNet-50), frozen vision-language embeddings (UniversalFakeDetect using CLIP), diffusion reconstruction residuals (DIRE), or up-sampling pixel artifacts (NPR).
- **Advantages:** Fast single-pass inference for compact backbones (EfficientNet-B0); catches fully synthetic imagery where splicing/copy-move masks are not meaningful.
- **Limitations:** Severe generalization drop on unseen generators, heavy JPEG recompression, resizing, social-media post-processing, or adversarial edits; image-level scores do not localize edited regions.
- **Computational requirements:** *Assumed/typical:* Low-to-moderate for EfficientNet-B0 (runs on CPU or entry-level GPU); moderate-to-high for CLIP-based or diffusion-inversion methods (DIRE requires multi-step diffusion inversion).
- **VERITAS integration:** Member 1's `AIDetectorService` (`task: "ai_generation"`, stub currently named `efficientnet-b0-genimage` in `backend/app/services/ai_detector.py`). Returns `localization_available: false`, `mask_path: null`, `heatmap_path: null`.
- **Key papers:** Tan & Le (ICML 2019, EfficientNet); Wang et al. (CVPR 2020, CNNDetection); Ojha et al. (CVPR 2023, UniversalFakeDetect); Wang et al. (ICCV 2023, DIRE); Zhu et al. (NeurIPS 2023, GenImage); Tan et al. (CVPR 2024, NPR).
- **Official repos & datasets:** `GenImage-Dataset/GenImage`, `WisconsinAIVision/UniversalFakeDetect` (MIT), `PeterWang512/CNNDetection` (CC BY-NC-SA 4.0), `ZhendongWang6/DIRE` (no explicit license), `chuangchuangtan/NPR-DeepfakeDetection` (no explicit license).

### 1.2 Deepfake Detection (Face Manipulation / Swapping)
- **What it does:** Detects facial manipulations such as face swapping, facial reenactment, or neural texture replacement.
- **How it works:** Face-crop detectors (e.g., XceptionNet, EfficientNet) or self-supervised blending detectors (Self-Blended Images / SBI) classify blending boundaries, landmark inconsistencies, and texture artifacts between real and swapped facial regions.
- **Advantages:** Specialized facial priors yield strong sensitivity to subtle face-swap blending seams compared to generic scene classifiers.
- **Limitations:** Requires reliable face detection (fails when faces are absent, occluded, profile, or heavily blurred); prone to cross-dataset degradation and compression loss; non-face edits go undetected.
- **Computational requirements:** *Assumed/typical:* Moderate (face detector + backbone forward pass per detected face).
- **VERITAS integration:** Can run inside Member 2's `ManipulationDetectorService` (`task: "manipulation"`) as a dedicated face-swap sub-model or future separate model entry; **do not claim face-swap capability until actually integrated and tested**.
- **Key papers:** Rössler et al. (ICCV 2019, FaceForensics++); Li et al. (CVPR 2020, Celeb-DF); Dolhansky et al. (2020, DFDC); Shiohara & Yamasaki (CVPR 2022, Self-Blended Images).
- **Official repos & datasets:** `ondyari/FaceForensics` (code MIT, data custom ToU), `mapooon/SelfBlendedImages` (research-only), Celeb-DF (non-commercial academic), DFDC (Meta DFDC research terms).

### 1.3 Image Splicing Detection
- **What it does:** Identifies when content from one image is pasted/composited into another image.
- **How it works:** Exploits inconsistencies across donor vs. host regions: double/mismatched JPEG quantization grids and DCT statistics (CAT-Net), noise residuals (Noiseprint / TruFor), multi-view boundary/noise features (MVSS-Net), or spatio-channel correlations (PSCC-Net).
- **Advantages:** Produces interpretable spatial localization hints where donor regions diverge statistically from host backgrounds.
- **Limitations:** Post-splicing resizing, blurring, screenshots, and uniform recompression erase or weaken compression/noise boundaries.
- **Computational requirements:** *Assumed/typical:* Moderate-to-high for high-resolution dual-stream networks (CPU inference can be slow on large images without tiling/resizing).
- **VERITAS integration:** Member 2's `ManipulationDetectorService` (`task: "manipulation"`).
- **Key papers:** Kwon et al. (WACV 2021 / IJCV 2022, CAT-Net); Dong et al. (ICCV 2021, MVSS-Net); Liu et al. (IEEE TCSVT 2022, PSCC-Net); Guillaro et al. (CVPR 2023, TruFor).
- **Official repos & datasets:** `mjkwon2021/CAT-Net` (Apache 2.0 code / CC-BY 4.0 weights), `proteus1991/PSCC-Net` (MIT), `grip-unina/TruFor` (non-profit academic), `dong03/MVSS-Net` (no explicit OSI license); datasets CASIA v2, Columbia, IMD2020.

### 1.4 Copy-Move Forgery Detection (CMFD)
- **What it does:** Detects regions cloned from one part of an image and pasted elsewhere in the same image (often used to duplicate or hide objects).
- **How it works:** Classical pipelines perform feature extraction (SIFT/ORB/DCT/Zernike moments), matching, and outlier filtering (Christlein et al., 2012), or dense approximate nearest-neighbor matching via PatchMatch (Cozzolino et al., 2015). Modern deep-learning localizers (PSCC-Net, TruFor, MVSS-Net) also target copy-move jointly with splicing.
- **Advantages:** Self-contained within a single image — donor and host share the same camera pipeline, so matching duplicate structures works even on uncompressed/PNG images where JPEG artifacts are absent.
- **Limitations:** High false-positive rate on genuine repetitive textures (bricks, foliage, crowds — evaluated by COVERAGE); classical brute-force block matching scales poorly ($O(N^2)$); heavy rotation/scaling/inpainting degrades matches.
- **Computational requirements:** *Assumed/typical:* Low-to-moderate for keypoint methods (ORB/SIFT); moderate for PatchMatch; higher for dense block matching on high-MP images.
- **VERITAS integration:** Member 2 (`ManipulationDetectorService`) or a complementary classical OpenCV CMFD module under `backend/app/services/` (planned — not currently implemented).
- **Key papers:** Christlein et al. (IEEE TIFS 2012); Cozzolino et al. (IEEE ICIP 2015, PatchMatch CMFD).
- **Official repos & datasets:** CoMoFoD (FER Zagreb), COVERAGE (`wenbihan/coverage`), CASIA v2 (includes copy-move subset).

### 1.5 Image Manipulation Localization
- **What it does:** Outputs pixel-level probability maps (heatmaps) or binary masks indicating *where* manipulation likely occurred.
- **How it works:** Encoder-decoder / multi-scale correlation / transformer fusion architectures (e.g., PSCC-Net, CAT-Net, MVSS-Net, TruFor) output dense spatial maps; TruFor additionally outputs a reliability map highlighting error-prone regions.
- **Advantages:** Dramatically improves investigator interpretability over single image-level labels.
- **Limitations:** Masks are probabilistic and sensitive to thresholding; high-resolution inputs may require resizing (blurring small edits); fully AI-generated images do not have meaningful manipulated vs. pristine sub-regions.
- **Computational requirements:** *Assumed/typical:* Moderate-to-high memory/compute due to dense spatial feature maps and PNG mask/heatmap artifact serialization.
- **VERITAS integration:** Directly mapped in `ModelOutput` fields: `localization_available`, `mask_path`, `heatmap_path` (relative to `outputs/`). Backend route `GET /api/results/{analysis_id}/heatmap` already exists; `/mask` route is proposed for Phase 3+.
- **Key papers:** Wu et al. (CVPR 2019, ManTra-Net); Kwon et al. (2021/2022, CAT-Net); Dong et al. (2021, MVSS-Net); Liu et al. (2022, PSCC-Net); Guillaro et al. (2023, TruFor).

### 1.6 Error Level Analysis (ELA)
- **What it does:** Visualizes spatial differences in JPEG recompression error levels across an image.
- **How it works:** Re-saves the image at a known JPEG quality factor (e.g., 90–95%) and computes the amplified absolute pixel difference against the input image (Krawetz, 2007). Related mathematically principled work includes JPEG Ghosts (Farid, 2009), which scans across multiple quality factors to find minimum-difference regions.
- **Advantages:** Very fast, deterministic, zero training required, free of licensing barriers, runs easily on CPU with Pillow/NumPy.
- **Limitations:** **Not standalone proof of tampering.** Smooth regions and high-frequency edges naturally have different error levels; PNGs or repeatedly re-saved JPEGs (social media) flatten error differentials and create misleading outputs.
- **Computational requirements:** Very low (milliseconds on CPU for typical web images).
- **VERITAS integration:** `ELAService` (`backend/app/services/ela_service.py`) — currently a Phase 4 stub returning `{"status": "unavailable", ...}`. Must be treated strictly as a supporting forensic indicator.
- **Key papers/sources:** Krawetz (2007, Hacker Factor whitepaper); Farid (2009, IEEE Signal Processing Magazine, *Exposing Digital Forgeries*).

### 1.7 Noise Inconsistency Analysis
- **What it does:** Identifies regions with inconsistent camera sensor noise or post-processing residual statistics.
- **How it works:** Classical sensor fingerprinting uses PRNU (Photo Response Non-Uniformity; Lukas et al., 2006) via high-pass/wavelet denoising residuals to attribute images to a specific physical sensor. Deep-learning approaches like Noiseprint (Cozzolino & Verdoliva, 2019) learn camera-model fingerprints via Siamese CNNs while suppressing scene content.
- **Advantages:** Captures subtle physical and pipeline traces independent of semantic content; works on both JPEG and lossless formats.
- **Limitations:** Full PRNU sensor attribution requires reference images from the alleged camera (unavailable in blind single-image checks); strong JPEG compression, resizing, denoising, and low-light ISO variation disrupt residual signals; Noiseprint's official repo is non-profit academic only.
- **Computational requirements:** Low for basic block-wise local noise variance estimation (OpenCV/NumPy); moderate for CNN-based Noiseprint residuals.
- **VERITAS integration:** `NoiseService` (`backend/app/services/noise_service.py`) — currently a Phase 4 stub returning `{"status": "unavailable", ...}`.
- **Key papers:** Lukas, Fridrich, & Goljan (IEEE TIFS 2006, PRNU); Cozzolino & Verdoliva (IEEE TIFS 2019, Noiseprint).
- **Official repos:** `grip-unina/noiseprint` (non-profit academic license).

### 1.8 Explainable AI (XAI) for Image Forensics
- **What it does:** Explains *which regions, signals, or evidence items* influenced a model's prediction or the fused assessment.
- **How it works:** Gradient-based attribution (Grad-CAM; Selvaraju et al., 2017) highlights CNN regions contributing to a classification logit; manipulation models provide native spatial masks/reliability maps; evidence-level XAI presents structured reasoning lists separating observed indicators (metadata, ELA, noise) from ML inferences.
- **Advantages:** Reduces blind trust in black-box scores; helps investigators inspect false positives (e.g., watermarked areas, compression blocks, logos).
- **Limitations:** Post-hoc saliency maps like Grad-CAM can be coarse, unstable, or highlight spurious correlations rather than true causal manipulation artifacts; they should not be conflated with validated pixel-level tampering masks.
- **Computational requirements:** Low-to-moderate (one extra backward pass for Grad-CAM on CNN backbones; negligible for rule/evidence-trace logging).
- **VERITAS integration:** Native localization (`mask_path`/`heatmap_path`) in `ModelOutput` plus structured `evidence_summary.fusion_reasoning` and `observed_indicators` in `AnalysisResponse`.
- **Key papers:** Selvaraju et al. (ICCV 2017, Grad-CAM).

### 1.9 Multi-Model Evidence Fusion
- **What it does:** Combines heterogeneous outputs (AI-generation score, manipulation score, localization cues, metadata, ELA, noise) into an overall assessment while preserving individual results and flagging conflicts.
- **How it works:** First calibrates raw neural network scores (e.g., temperature scaling; Guo et al., 2017) because modern deep networks are often overconfident. Then combines evidence via calibrated rules, Bayesian updating, or uncertainty-aware frameworks such as Dempster-Shafer theory (explicitly representing conflict and ignorance) rather than naive score averaging.
- **Advantages:** Graceful degradation when one detector is unavailable; handles conflicting evidence explicitly via `inconclusive`; prevents double-counting correlated cues (e.g., ELA + JPEG quantization anomalies).
- **Limitations:** Requires labeled validation data to calibrate temperatures/weights truthfully; uncalibrated heuristic rules must be clearly documented as provisional rather than probabilistically validated.
- **Computational requirements:** Negligible (microseconds on CPU).
- **VERITAS integration:** `EvidenceService` + `FusionService` (`backend/app/services/evidence_service.py`, `fusion_service.py`) — currently Phase 1 stubs always outputting `AssessmentCategory.inconclusive`.
- **Key papers:** Guo et al. (ICML 2017, *On Calibration of Modern Neural Networks*); Dempster (1967) / Shafer (1976) evidence theory.

---

## 2. Candidate Model Shortlist & License Check (for VERITAS MIT Repo)

> **Important licensing warning:** The VERITAS repo's root [LICENSE](../LICENSE) is **MIT**. Several widely cited academic detectors/datasets are **non-commercial / research-only** or **lack an explicit OSI license**. Do not vendor restricted weights or code into an MIT-distributed product without legal review or switching to permissive alternatives.

| Role | Candidate | License | Commercial Use Safe? | Fit for VERITAS MVP |
|---|---|---|---|---|
| **Member 1 (AI Gen)** | **EfficientNet-B0** (baseline from `timm`/`torchvision`, trained by Member 1) | Code: Apache 2.0 (`torchvision` BSD-3-Clause / `timm` Apache 2.0). *Note: check GenImage dataset terms separately!* | Architecture code: Yes; GenImage-trained weights: **No** (dataset CC BY-NC-SA 4.0 / non-commercial). | **Planned baseline** (matches `ai_detector.py` stub `efficientnet-b0-genimage`). |
| **Member 1 (AI Gen alt.)** | **UniversalFakeDetect** (CLIP-based) | **MIT** | Code: Yes (verify CLIP checkpoint terms). | Strong generalization alternative if compute allows. |
| **Member 2 (Manipulation)** | **PSCC-Net** | **MIT** | Yes (code; verify pretrained weight provenance). | Strong permissive candidate for splicing/copy-move localization. |
| **Member 2 (Manipulation)** | **CAT-Net v2** | **Apache 2.0** (code), **CC-BY 4.0** (weights/datasets) | Yes with attribution. | Strong JPEG splicing/localization candidate. |
| **Member 2 (Manipulation)** | **TruFor** | Custom non-profit academic | **No** (explicitly prohibits profit-oriented/industrial use). | Academic/hackathon research benchmark only. |
| **Member 2 (Deepfake)** | **Self-Blended Images (SBI)** | Custom research-only | **No** | Academic evaluation only. |

---

## 3. Python Version & ML Dependency Compatibility Audit

> Requested check before creating any virtual environment. No `.venv` was created in Phase 2.

### Current Local Machine (Verified)
- Installed interpreter: **Python 3.14.6**
- Already installed globally: `fastapi 0.143.0`, `uvicorn 0.54.0`, `pydantic 2.14.0`, `pydantic-core 2.50.0`, `pydantic-settings 2.16.2`, `python-multipart 0.0.33`, `httpx 0.28.1`
- Missing from global environment (listed in `backend/requirements.txt`): **`pillow`**, **`pytest`**
- Missing Phase 2+ packages (listed in PRD Section 8): `torch`, `torchvision`, `opencv-python`, `numpy`, `reportlab` (plus `scikit-learn` / `timm` if used for metrics/models).

### Compatibility Matrix (Verified via Official Docs / Release Notes)

| Package | Python 3.11 | Python 3.12 | Python 3.14 (standard GIL) | Notes |
|---|---|---|---|---|
| **FastAPI / Pydantic v2.14+ / uvicorn** | Supported | Supported | Supported | Already working/installed on local Python 3.14.6; Pydantic v1 fails on 3.14. |
| **Pillow (11+/12+)** | Supported | Supported | Supported | Pre-built wheels available on modern releases. |
| **ReportLab** | Supported | Supported | Supported | Mostly pure Python; installs cleanly on 3.14. |
| **scikit-learn (1.8+)** | Supported | Supported | Supported | Wheels available on modern releases. |
| **PyTorch** | Fully supported | Fully supported (2.5+) | Supported starting **PyTorch 2.10+** | Older academic forensic repos pinning PyTorch 1.x–2.4 will **not** install cleanly on 3.14. |
| **`opencv-python`** | Fully supported | Fully supported | Conditional (NumPy wheel/constraint lag possible; avoid `3.14t` free-threaded) | `abi3` wheels help, but NumPy dependency constraints can cause resolution friction on newer minors. |
| **Legacy forensic repos (CAT-Net, MVSS-Net, ManTra-Net)** | Best compatibility | Good compatibility (minor pin tweaks may be needed) | High friction | Older repos frequently pin NumPy 1.x / old PyTorch / TensorFlow. |

### Recommendation
- **Recommended shared project Python version:** **Python 3.11** (safest for mixing Member 1/2 legacy PyTorch/OpenCV repos with FastAPI) or **Python 3.12** (modern default with stable PyTorch 2.5+, OpenCV, NumPy, FastAPI, Pydantic v2, Pillow, ReportLab, scikit-learn wheels).
- **Avoid Python 3.14 free-threaded (`3.14t`)** for CV/ML workloads. Standard Python 3.14.6 can run the current Phase 1 backend & `pytest` once `pillow` and `pytest` are installed, *or* if all ML dependencies explicitly pin PyTorch `>=2.10` and verified `opencv-python`/NumPy wheels.
- **Next step (requires approval):** Install Python 3.11 or 3.12 for a shared `backend/.venv`, and split dependencies into `backend/requirements.txt` (core API/forensics/reporting) and optional ML requirements (e.g., `requirements-ml.txt`) so Member 3/4 can run backend tests without downloading multi-GB PyTorch wheels.
