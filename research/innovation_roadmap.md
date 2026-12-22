# VERITAS — Innovation Roadmap

> **Phase:** Phase 6 (Member 4 — R&D Researcher & Technical Architect)  
> **Repository:** `PIXELTRACE` (commit `be481e1`, MIT License)  
> **Date:** 2026-12-22  
> **Honesty & Scope Notice:** Every feature proposed in this roadmap is **NOT YET IMPLEMENTED** unless explicitly marked otherwise. No experimental accuracy values, latency benchmarks, or calibration metrics exist for VERITAS today.

---

## 0. Current Implementation Reality (Verified Baseline)

Before proposing improvements, the current repository state (commit `be481e1`) must remain explicit:
- **Implemented:** FastAPI gateway (`/api/health`, `/api/analyze`, `/api/results/{id}`, `/api/results/{id}/heatmap`), Pillow format/integrity validation, SHA-256 hashing, sanitized `original` + `working` file storage, SQLite persistence (`data/veritas.db`), shared `ModelOutput` contract ([integration_contract.json](../integration/integration_contract.json)), Phase 4 stdlib QA suite (`testing/`), and documentation (`documentation/`).
- **Stubbed / Not Operational:** AI-generated detector (`ai_detector.py`), manipulation detector (`manipulation_detector.py`), `MetadataService`, `ELAService`, `NoiseService`, calibrated `FusionService` (always outputs `inconclusive`), `ReportService` (HTTP `501`), and `frontend/` (`.gitkeep` only).
- **Open Audit & Environment Risks:** Python `3.12` is recommended but not installed locally (only `3.14.6` exists, missing `pillow` and `pytest`); open audit items remain unpatched unless Member 3 fixes them (`AUD-001`–`AUD-022`, including live-reproduced SQLite handle leak `AUD-009`, missing detector exception isolation `AUD-003`, synchronous inference inside `async def analyze_image` `AUD-006`, and unbounded upload buffering `AUD-004`). See [project_audit.md](../reports/project_audit.md).
- **ML Evaluation Status:** `insufficient_data` — **zero real model benchmark results exist** ([test_results.md](../testing/test_results.md)).

---

## Part A — Critical Review of Existing Approaches & Gaps

Grounded in [existing_systems.md](../research/existing_systems.md), [model_comparison.md](../research/model_comparison.md), [dataset_research.md](../research/dataset_research.md), and [research_references.md](../research/research_references.md):

1. **AI-Generated Image Detection:** Compact classifiers (e.g., EfficientNet, Tan & Le 2019; CNNDetection, Wang et al. 2020) and foundation-embedding detectors (UniversalFakeDetect, Ojha et al. 2023) address full-image synthesis, while newer methods target diffusion residuals (DIRE, Wang et al. 2023) or up-sampling artifacts (NPR, Tan et al. 2024). **Core limitation:** Severe degradation under **unseen generators**, JPEG recompression, resizing, and screenshots; image-level scores cannot localize partial edits.
2. **Image Manipulation Detection & Localization:** Dual-stream and multi-scale architectures (ManTra-Net, Wu et al. 2019; CAT-Net/v2, Kwon et al. 2021/2022; MVSS-Net, Dong et al. 2021; PSCC-Net, Liu et al. 2022; TruFor, Guillaro et al. 2023) detect and localize splicing/copy-move edits; face-swap detectors (FaceForensics++, Rössler et al. 2019; SBI, Shiohara & Yamasaki 2022) specialize in facial blending. **Core limitation:** False positives on genuine repetitive textures (evaluated by COVERAGE), heavy reliance on JPEG/noise traces erased by re-encoding, and **restrictive non-commercial licenses** (TruFor, ManTra-Net, SBI).
3. **Traditional Image Forensics:** Error Level Analysis (Krawetz 2007), JPEG Ghosts (Farid 2009), PRNU (Lukas et al. 2006), classical CMFD (Christlein et al. 2012; Cozzolino et al. 2015), and Noiseprint (Cozzolino & Verdoliva 2019) expose low-level signal inconsistencies. **Core limitation:** ELA and local noise maps are frequently misinterpreted as proof of tampering; PNGs, multi-pass social-media JPEG compression, and denoising erase or distort signals.
4. **Metadata-Based Analysis:** EXIF readers and C2PA Content Credentials inspect embedded headers or cryptographic provenance signatures (see Forensically / C2PA overview in [existing_systems.md](../research/existing_systems.md)). **Core limitation:** Metadata is trivially stripped by messaging/social platforms and screenshots; **absence of metadata is NOT evidence of manipulation**, and forged EXIF can mislead naive rules.
5. **Multi-Model Forensic Systems:** Commercial platforms (Hive Moderation, Reality Defender, Sensity AI, Sightengine) operate closed classifiers or sales-gated suites; open toolkits (Sherloq GPL-3.0, Forensically, InVID/WeVerify) emphasize manual visual inspection. **Core limitation:** Fragmentation between AI-generation, localized tampering, and classical forensics; opaque black-box scoring; lack of explicit fault/unavailable-model handling.
6. **Explainability & Investigator Reporting:** Post-hoc attribution (Grad-CAM, Selvaraju et al. 2017) and spatial masks aid inspection, while TruFor adds a reliability map. **Core limitation:** Saliency maps can highlight spurious correlations rather than causal tampering traces; most research demos export raw PNGs or JSON scores without chain-of-custody hashes, model version provenance, or legal-limit disclaimers.
7. **Confidence Calibration & Uncertainty Handling:** Deep neural networks are routinely miscalibrated/overconfident (Guo et al. 2017); Expected Calibration Error (ECE; Naeini et al. 2015) quantifies calibration gaps, and selective classification (Geifman & El-Yaniv 2017) formalizes abstention under controlled risk; Dempster-Shafer theory (Dempster 1967; Shafer 1976) models conflict and ignorance. **Core limitation:** Practical forensic prototypes often average uncalibrated scores blindly, treat correlated detector outputs as statistically independent, and force binary `REAL`/`FAKE` verdicts even under conflict or domain shift.

---

## Part B — Evaluation of Seven Innovation Areas

> **Classification labels used below:**  
> - **Established Technique:** Known method from published literature or standard software engineering.  
> - **Engineering Integration Improvement:** Practical architectural/UX rigor combining existing methods cleanly without claiming a new ML algorithm.  
> - **Potential Research Contribution:** Hypothesis requiring controlled ablation/empirical evidence before any novelty claim.  
> - **Unverified Hypothesis:** Plausible idea lacking published evidence inside VERITAS's specific setting.

---

### Area 1: Dual Detection (AI-Generated + Manipulation Detection)

- **Classification:** *Engineering Integration Improvement* (combining two established detection tasks cleanly in one contract).
- **Technical explanation:** Runs an image-level AI-generation classifier (`task: "ai_generation"`) independently from a region-level manipulation/tampering detector (`task: "manipulation"`), preserving both outputs separately inside `AnalysisResponse`.
- **What existing systems already do:** Individual tools focus on one track (UniversalFakeDetect/CNNDetection for AI-gen; CAT-Net/PSCC-Net/TruFor for manipulation) or merge them into an opaque single "fake probability" (commercial APIs).
- **What VERITAS could improve:** Explicitly avoids category errors (e.g., demanding a splicing mask on a fully generated image or misclassifying a spliced real photo as AI-generated). Also surfaces **dual-positive** edge cases (e.g., an AI-generated background with a pasted real object, or AI inpainting inside a real photo).
- **Concrete implementation approach:** Member 1 implements `AIDetectorService` (e.g., EfficientNet-B0 baseline or MIT-licensed UniversalFakeDetect); Member 2 implements `ManipulationDetectorService` (MIT-licensed PSCC-Net or Apache-2.0/CC-BY-4.0 CAT-Net v2). Both return validated `ModelOutput` objects via singleton `@lru_cache` loaders.
- **Required datasets / models / libs:** PyTorch, `torchvision`/`timm`, OpenCV, NumPy. Candidate datasets: GenImage subset (non-commercial) + held-out generator; IMD2020 (CC BY 4.0) + CoMoFoD/COVERAGE (non-commercial).
- **Hardware & compute:** Low-to-moderate (CPU feasible for EfficientNet-B0; GPU strongly preferred for CAT-Net/PSCC-Net batch evaluation and training).
- **Difficulty & estimated time:** **Medium–High** (2–4 days integration if using verified pretrained weights; 1–2+ weeks if training from scratch).
- **Expected benefits:** Clearer diagnostic taxonomy (`likely_ai_generated` vs. `likely_manipulated` vs. `inconclusive`), fewer misleading localization expectations.
- **Known limitations & failure cases:** Partial AI inpainting blurs the boundary between "AI-generated" and "manipulated"; both tracks degrade under heavy JPEG compression, resizing, screenshots, and unseen generators; **statistically non-independent errors** (e.g., both models may react to unusual blur or denoising).
- **How to evaluate:** Measure each track **independently** on task-matched held-out sets (Accuracy, Precision, Recall, F1, FPR, FNR, AUROC) plus a cross-task confusion check (does AI-gen trigger false manipulation alerts, and vice versa?). See Experiment 1 in [innovation_experiments.md](innovation_experiments.md).

---

### Area 2: Multi-Evidence Forensic Intelligence

- **Classification:** *Engineering Integration Improvement* combining *Established Techniques* (ELA, noise variance, metadata, ML detectors).
- **Technical explanation:** Collects heterogeneous forensic signals alongside ML predictions — `metadata`, `ela`, `noise`, and (optionally later) compression/JPEG-grid checks — normalizing each into a structured record with explicit `status` (`success` / `unavailable` / `failed`), preventing silent omission.
- **What existing systems already do:** Sherloq (GPL-3.0) and Forensically compute ELA/noise/clone/metadata manually; TruFor fuses RGB + Noiseprint++ internally at the neural feature level.
- **What VERITAS could improve:** Unifies classical supporting cues alongside ML tracks in a reproducible API schema (`forensic_analysis` + `evidence_summary.observed_indicators`), explicitly labeling classical signals as **supporting context — never standalone proof**.
- **Concrete implementation approach:** Member 3 implements `MetadataService` (Pillow EXIF), `ELAService` (Pillow re-save at fixed Q + difference map + summary stats, marking PNG inputs with a format caveat), and `NoiseService` (OpenCV/NumPy block-wise high-pass residual variance). Optional later extension: JPEG Ghosts scan (Farid 2009).
- **Required datasets / models / libs:** Pillow, NumPy, OpenCV (no ML weights required for basic ELA/noise/metadata). Evaluation on authentic + manipulated + compressed variants (IMD2020, CoMoFoD, genuine photos).
- **Hardware & compute:** Very low (CPU milliseconds per typical web image).
- **Difficulty & estimated time:** **Low–Medium** (1–2 days for Member 3).
- **Expected benefits:** Immediate visual/textual forensic context even when ML weights are unavailable or uncertain; fast CPU baseline.
- **Known limitations & failure cases:** **Double-counting risk** — ELA, JPEG quantization, and DCT-based ML models (like CAT-Net) are **strongly correlated** because they inspect compression history; PNG/screenshot inputs make ELA uninformative; denoising and low-light ISO noise trigger false noise anomalies.
- **How to evaluate:** Ablation comparing ML-only vs. ML + classical indicators (measuring change in FPR, FNR, AUROC, and investigator triage clarity — not assuming classical cues always improve accuracy!). See Experiment 3 in [innovation_experiments.md](innovation_experiments.md).

---

### Area 3: Suspicious-Region Localization

- **Classification:** *Established Technique* (via pretrained localization networks) with *Engineering Integration Improvement* (artifact containment & honest availability flagging).
- **Technical explanation:** Outputs dense spatial probability heatmaps and binary masks highlighting candidate manipulated pixels, served safely from `outputs/<analysis_id>/` when `localization_available=True`.
- **What existing systems already do:** PSCC-Net, CAT-Net v2, MVSS-Net, ManTra-Net, and TruFor all produce pixel-level manipulation maps; TruFor additionally produces a reliability map flagging error-prone areas.
- **What VERITAS could improve:** Enforces strict artifact rules (relative path only, verified file existence before setting `localization_available=True`, never generating fake masks for fully AI-generated images), adds a `/mask` route alongside `/heatmap` (`AUD-011`), and displays original / heatmap / overlay views side by side.
- **Concrete implementation approach:** Member 2 integrates PSCC-Net (MIT) or CAT-Net v2 (Apache 2.0 / CC-BY 4.0) writing `mask.png` and `heatmap.png` under `settings.OUTPUTS_DIR / analysis_id /`; Member 3 fixes `AUD-008` (inject `OUTPUTS_DIR`) and adds `GET /api/results/{analysis_id}/mask`.
- **Required datasets / models / libs:** PyTorch, OpenCV, NumPy, Pillow; evaluation datasets with pixel ground-truth masks (IMD2020 CC BY 4.0, CoMoFoD, COVERAGE).
- **Hardware & compute:** Moderate-to-high (GPU preferred; large images require resizing or tiled inference, noting that resizing blurs tiny edits).
- **Difficulty & estimated time:** **Medium–High** (2–4 days using working pretrained checkpoints; longer if adapting legacy PyTorch pins).
- **Expected benefits:** Actionable visual evidence letting human investigators inspect *why* a detector raised an alert and rapidly spot false alarms (logos, text overlays, sharp shadows).
- **Known limitations & failure cases:** Sensitive to binarization threshold; poor on genuine repetitive textures (COVERAGE); uniform recompression/screenshots erode boundaries; resized thumbnails hide small splices.
- **How to evaluate:** **Pixel-level IoU and pixel-level F1** (plus image-level AUROC/FPR on COVERAGE genuine controls — **never** rely on image accuracy alone for localization!).

---

### Area 4: Explainable Forensic Analysis

- **Classification:** *Engineering Integration Improvement* combining *Established Techniques* (localization masks, structured rule traces, optional Grad-CAM).
- **Technical explanation:** Distinguishes **what was observed** (raw file facts, EXIF tags, dimensions, format, SHA-256), **what each model predicted** (label, score, version, latency, status), and **why the fusion engine reached its assessment** (`fusion_reasoning`, conflict flags, missing-signal caveats). Optional post-hoc CNN saliency (Grad-CAM, Selvaraju et al. 2017) may supplement image-level AI detectors if clearly labeled as coarse attention rather than tampering localization.
- **What existing systems already do:** Grad-CAM is widely used in classification demos; commercial moderation APIs typically emit opaque scores or terse tags.
- **What VERITAS could improve:** Enforces **evidence-tier separation** in both JSON and PDF outputs so investigators never confuse a heuristic note (e.g., "EXIF absent") or a coarse Grad-CAM blob with validated pixel tampering proof.
- **Concrete implementation approach:** Standardize `evidence_summary` schema keys (`observed_indicators`, `model_findings`, `conflicts`, `missing_signals`, `fusion_reasoning`, `recommended_action`). Add Grad-CAM **only** as an optional clearly labeled secondary view on Member 1's CNN backbone, never overwriting `manipulation_detection.heatmap_path`.
- **Required datasets / models / libs:** Minimal for structured reasoning traces; PyTorch hook code if adding Grad-CAM.
- **Hardware & compute:** Negligible for structured evidence traces; low-to-moderate for single-image Grad-CAM backward pass.
- **Difficulty & estimated time:** **Low** for structured reasoning schema (0.5–1 day); **Medium** for Grad-CAM (1–2 days).
- **Expected benefits:** Higher auditability, clearer communication of uncertainty, lower risk of human over-reliance on black-box numbers.
- **Known limitations & failure cases:** Post-hoc saliency maps can be unstable, coarse, or highlight background shortcuts (watermarks, compression borders). Structured text explanations can sound overly authoritative if phrasing overstates uncalibrated signals.
- **How to evaluate:** Qualitative rubric/checklist audit (are observations separated from predictions, versions recorded, conflicts surfaced, caveats included?) and faithfulness sanity checks if Grad-CAM is added; human-investigator comprehension test (future user study).

---

### Area 5: Confidence-Aware Evidence Fusion *(Unverified Hypothesis for Calibrated Abstention)*

- **Classification:** *Established Techniques* (temperature scaling, Guo et al. 2017; ECE, Naeini et al. 2015; selective abstention, Geifman & El-Yaniv 2017) applied as an *Engineering Integration Improvement* — **only** a *Potential Research Contribution* if systematically validated under forensic domain shift, missing signals, and correlated errors.
- **Technical explanation:** Replaces naive score averaging with a 4-step pipeline: (1) normalize raw model outputs into canonical labels + validity flags; (2) calibrate raw scores per model on held-out validation data (e.g., temperature scaling); (3) down-weight correlated cues (e.g., do not double-count ELA + JPEG-based detectors) and track missing/failed components; (4) apply **selective abstention** (`inconclusive`) whenever uncertainty is high, models disagree sharply, or required inputs are unavailable, attaching a `human_review_required` recommendation.
- **What existing systems already do:** Many prototypes average raw probabilities (`0.5 * p1 + 0.5 * p2`); theoretical papers study Dempster-Shafer fusion (Dempster 1967; Shafer 1976), though naive DS assumes **independent** evidence sources and breaks under correlation or high conflict (Zadeh's paradox / normalization sensitivity).
- **What VERITAS could improve:** Built-in refusal to fabricate missing scores (`confidence: null`), explicit separation of `ai_generation` vs. `manipulation`, explicit conflict handling (`inconclusive` instead of forced binary verdict), and documented calibration status (`"calibrated": true | false`) in fusion metadata.
- **Concrete implementation approach:** Start in MVP with **explicit, transparent, deterministic fusion rules** (labeled `"calibration_status": "uncalibrated_heuristic"`!) covering: unavailable models, single-model success, concordant high-confidence agreement, and conflicting signals → `inconclusive`. Once labeled validation splits exist, fit per-detector temperature scaling (Guo et al. 2017) on held-out data and compare against naive averaging.
- **Required datasets / models / libs:** Requires **real** Member 1 & 2 validation predictions + held-out test set (never fit temperature/thresholds on the test set!). Libs: NumPy / SciPy or `scikit-learn` (or pure Python).
- **Hardware & compute:** Negligible (seconds on CPU for calibration fitting; microseconds at inference).
- **Difficulty & estimated time:** **Low–Medium** for honest rule-based + conflict-aware MVP (1 day); **Medium** for validated temperature-scaling + selective-abstention evaluation (2–3 days *after* real models produce validation predictions).
- **Expected benefits:** Fewer overconfident false accusations, graceful degradation when a detector fails, principled `inconclusive` routing for human review.
- **Known limitations & failure cases:** Calibration fit on one domain (e.g., clean GenImage) **breaks under domain shift** (compressed social media, unseen generators). Detectors are **not statistically independent**, so multiplying likelihoods or applying naive Dempster-Shafer overstates confidence. **Risk:** excessive abstention (`inconclusive` on everything) yields zero operational utility unless coverage vs. error risk is measured.
- **How to evaluate:** **ECE** (Naeini et al. 2015), Brier score / NLL (when probabilities are calibrated), **risk-coverage curve** (selective classification, Geifman & El-Yaniv 2017), **FPR/FNR** on genuine/manipulated sets, **AUROC**, and conflict-handling unit tests. See Experiment 2 in [innovation_experiments.md](innovation_experiments.md).

---

### Area 6: Metadata & Image Consistency Analysis

- **Classification:** *Established Technique* (EXIF/container parsing; C2PA standard).
- **Technical explanation:** Extracts file container fields, dimensions, color mode, EXIF tags (camera make/model, lens, timestamps, software tag, orientation), and consistency indicators (e.g., mismatch between claimed format and container, thumbnail vs. main image dimensions if present, edit-software tag history, or future C2PA Content Credentials signature verification).
- **What existing systems already do:** Forensically, Sherloq, ExifTool, and Content Credentials verifiers inspect EXIF and C2PA manifests.
- **What VERITAS could improve:** Categorizes metadata findings into neutral, non-accusatory observations (`present_consistent`, `present_review_recommended`, `stripped_or_absent`, `c2pa_verified` / `c2pa_absent` in future), **never treating missing EXIF as proof of manipulation**.
- **Concrete implementation approach:** MVP: Pillow `_getexif()` / `info` extraction in `MetadataService`, checking safe tag parsing (avoiding crashes on malformed bytes), encoding GPS/personal fields carefully for privacy. Future: optional `exiftool` or C2PA verifier integration.
- **Required datasets / models / libs:** Pillow (stdlib/existing dep); optional `exiftool` binary or C2PA library later. Evaluate on authentic EXIF-intact images (e.g., Columbia Uncompressed, own camera photos) vs. EXIF-stripped social-media copies.
- **Hardware & compute:** Very low (milliseconds on CPU).
- **Difficulty & estimated time:** **Low** (0.5–1 day for Pillow EXIF parser; +1–2 days if adding C2PA manifest reading).
- **Expected benefits:** Immediate provenance clues (e.g., legitimate camera capture vs. declared AI/editor software tag) at near-zero compute cost.
- **Known limitations & failure cases:** Messaging apps/social platforms strip metadata routinely; **missing metadata produces massive false-positive rates if treated as suspicious**. Malicious actors can copy authentic EXIF onto fake images. Privacy risk: raw GPS/serial metadata stored unencrypted (`AUD-015`).
- **How to evaluate:** Unit tests on crafted EXIF-intact, EXIF-stripped, malformed-tag, and software-tagged samples; measure **false-alarm rate on stripped genuine photos** (must be 0% forced `manipulated`!).

---

### Area 7: Investigator-Oriented Reporting

- **Classification:** *Engineering Integration Improvement* (domain-aligned evidence packaging).
- **Technical explanation:** Generates a traceable, downloadable PDF report (`GET /api/results/{analysis_id}/report`) separating: (1) Case metadata & integrity (`analysis_id`, timestamp, filename, dimensions, format, **SHA-256 of immutable original**); (2) Raw observations (metadata, ELA/noise summaries); (3) Per-model predictions (`model_name`, `model_version`, `task`, `status`, `prediction`, documented `confidence` meaning, `processing_time_ms`, calibration status); (4) Localization visuals (if `localization_available=True`); (5) Fused assessment, `fusion_reasoning`, conflicts, missing signals, and human-review recommendation; (6) Explicit limitations and non-legal-proof disclaimer.
- **What existing systems already do:** Commercial tools (Sensity AI) offer quote-gated investigation reports; open tools rely on manual screenshots.
- **What VERITAS could improve:** Automated, reproducible report tied directly to the persisted JSON snapshot in SQLite and original-file SHA-256, making every claim traceable back to the exact model version and artifact.
- **Concrete implementation approach:** Member 3 implements `ReportService.generate_pdf()` using ReportLab (listed in PRD Section 8, not yet in `requirements.txt`), wiring in the currently unused `ReportMetadata` schema (`AUD-018`) and embedding PNG heatmap/ELA artifacts safely when present.
- **Required datasets / models / libs:** `reportlab` + `pillow`.
- **Hardware & compute:** Very low (sub-second PDF generation on CPU).
- **Difficulty & estimated time:** **Low–Medium** (1–2 days).
- **Expected benefits:** Strongest end-user/hackathon demo artifact — makes forensic traceability immediately visible and discourages misreading ML scores as legal certainty.
- **Known limitations & failure cases:** A polished PDF can inadvertently create an **illusion of scientific certainty** (automation bias) if caveats, calibration status, and error bars are minimized or buried in fine print. Does **not** provide cryptographic chain-of-custody signing or courtroom certification.
- **How to evaluate:** Schema-completeness checklist (every required PRD FR-09 section present, SHA-256 matches original bytes, unavailable models never show fake numbers, disclaimer prominent on page 1 or summary).

---

## Part C — Prioritization & Trade-Off Analysis

| Rank | Innovation Area | Hackathon Feasibility | Difficulty | Est. Dev Time | Compute | Demo Value | Research Potential | Team Dependency | Classification |
|---:|---|---|---|---|---|---|---|---|---|
| **1** | **Area 7: Investigator-Oriented PDF Reporting** | Very High | Low–Med | 1–2 days | Very Low | Very High | Low | Low (M3; works even with partial models) | Engineering integration |
| **2** | **Area 5: Confidence-Aware / Conflict-Aware Fusion (`inconclusive` + abstention)** | High | Low–Med (rules) / Med (calib.) | 1–3 days | Very Low | High | **High** (selective abstention under shift) | Med (needs M1/M2 outputs for calibration) | Engineering + Potential research |
| **3** | **Area 1: Dual Detection (AI-Gen + Manipulation)** | Med–High | Med–High | 2–4 days (pretrained) | Med (GPU helpful) | Very High | Med | **High** (M1 + M2) | Engineering integration |
| **4** | **Area 3: Suspicious-Region Localization (`/heatmap` + `/mask`)** | Med–High | Med–High | 2–4 days | Med–High | Very High | Med | **High** (M2) | Established + Engineering |
| **5** | **Area 2: Multi-Evidence Forensics (ELA + Noise + Consistency)** | Very High | Low–Med | 1–2 days | Very Low | High | Low–Med (correlation ablation) | Low (M3) | Established + Engineering |
| **6** | **Area 6: Metadata & Consistency Analysis** | Very High | Low | 0.5–1 day | Very Low | Med | Low (except C2PA) | Low (M3) | Established technique |
| **7** | **Area 4: Explainable Forensic Analysis (Grad-CAM + Reasoning)** | High (traces) / Med (Grad-CAM) | Low / Med | 0.5–2 days | Low–Med | High | Med | Med (Grad-CAM needs M1 backbone) | Engineering + Established |

### Top 3 Realistic MVP Recommendations (Hackathon Priority)
1. **Dual Detection Pipeline behind Verified Contract (Area 1 + core Area 3):** Deliver real, swappable Member 1 (AI-gen) and Member 2 (manipulation + heatmap/mask) adapters so VERITAS actually performs its core dual-track promise. *(Requires team alignment on licenses + Python 3.12 env.)*
2. **Traceable Multi-Evidence Layer + Investigator PDF Report (Areas 2, 6 & 7):** Low-compute, zero-license-friction Pillow/OpenCV metadata, ELA, noise, and ReportLab PDF reporting tying together SHA-256, model versions, observations, conflicts, and prominent disclaimers. High demo payoff even on CPU-only laptops.
3. **Honest Conflict- & Uncertainty-Aware Fusion (Area 5 — rule-based MVP first, calibrated later):** Replace the always-`inconclusive` stub with transparent, non-averaging fusion rules handling unavailable models, conflicting predictions, and human-review routing, explicitly marked `uncalibrated_heuristic` until real validation calibration completes.

### Top 3 Future Research Directions (Post-MVP)
1. **Calibrated Selective Abstention Under Domain Shift (Area 5):** Temperature scaling + risk-coverage optimization across compressed social-media images, screenshots, and unseen generators, rigorously measuring ECE, AUROC, and abstention utility.
2. **Correlation-Aware Multi-Evidence Fusion vs. Naive Independence (Areas 2 & 5):** Quantifying error correlation between classical cues (ELA/JPEG/noise) and neural detectors (CAT-Net/PSCC-Net/AI-gen) so fusion avoids double-counting shared artifacts.
3. **Cryptographic Provenance + Forensic Cross-Verification (Area 6 extension):** Integrating C2PA Content Credentials verification alongside pixel-level forensics to separate *verified origin*, *absent provenance (neutral)*, and *broken/contradictory provenance*.

### Features / Weak Ideas Rejected for the Current Hackathon
- **Naive confidence averaging** (`(p_ai + p_manip) / 2`): *Rejected.* Mixes semantically distinct tasks and uncalibrated scores, hiding conflict and increasing overconfident errors.
- **Treating missing EXIF or bright ELA edges as "proof of tampering":** *Rejected.* Causes severe false accusations on ordinary social-media photos and PNGs.
- **Diffusion-inversion detectors (e.g., DIRE) on CPU / hackathon budget:** *Rejected.* Multi-step diffusion inversion is computationally heavy and lacks an explicit permissive license in its official repo.
- **Training large manipulation localizers from scratch:** *Rejected.* Requires large compute, long download/training cycles, and careful leak-free dataset engineering; prefer verified pretrained permissive checkpoints (PSCC-Net MIT / CAT-Net v2 Apache 2.0 + CC-BY 4.0) evaluated on held-out benchmarks.
- **Claiming face-swap / deepfake support without integrating and validating a face-swap model:** *Rejected.* Violates forensic honesty.
- **Video/audio deepfakes, blockchain evidence ledgers, or mobile apps:** *Rejected.* Explicitly out of MVP scope in [PRD.md](../docs/PRD.md) Section 16; distracts from stabilizing core image forensics and open backend audit fixes.
- **Claiming Grad-CAM saliency maps are pixel-accurate tampering masks:** *Rejected.* Scientifically invalid; coarse class activation maps are not localization ground truth.

### Trade-Off Summary
Prioritizing **engineering traceability (PDF + metadata/ELA/noise + honest conflict-aware fusion)** alongside **one verified pretrained model per track** maximizes hackathon reliability and scientific integrity without gambling the entire demo on heavy GPU training or brittle experimental heuristics.

---

## Part D — Proposed VERITAS Architecture (Target Design — Not Yet Implemented)

> **Distinction enforced across diagrams:** Raw observations ≠ Detector predictions ≠ Confidence values ≠ Uncertainty / unavailable evidence ≠ Fused assessment ≠ Human-review recommendation.

### 1. Evidence Collection & Parallel Analysis

```mermaid
flowchart TD
    IN["Uploaded Image (JPEG/PNG)"] --> VAL["Validation + SHA-256 + Immutable Original + Working Copy"]
    VAL --> META["Metadata & Consistency Observer (RAW OBSERVATIONS)"]
    VAL --> ELA["ELA Analyzer (RAW OBSERVATIONS - supporting only)"]
    VAL --> NOISE["Noise Residual Analyzer (RAW OBSERVATIONS - supporting only)"]
    VAL --> AI["AI-Gen Detector Adapter (Member 1)"]
    VAL --> MANIP["Manipulation Detector Adapter (Member 2)"]
    META --> NORM["Output & Observation Normalizer"]
    ELA --> NORM
    NOISE --> NORM
    AI --> NORM
    MANIP --> NORM
```

### 2. Detector Output Normalization

```mermaid
flowchart LR
    RAW_AI["AI Model Output (status, label, raw score, latency)"] --> CHECK_AI["Schema & Bounds Check (ModelOutput)"]
    RAW_MD["Manipulation Output (status, label, score, mask/heatmap paths)"] --> CHECK_MD["Schema, Bounds & File-Existence Check"]
    RAW_OB["Metadata / ELA / Noise Dicts"] --> CHECK_OB["Tag as supporting_observation (never direct verdict)"]
    CHECK_AI --> TIER_PRED["Normalized Track: prediction + score_type + calibration_flag"]
    CHECK_MD --> TIER_PRED
    CHECK_MD --> TIER_LOC["Verified Localization Artifacts (relative paths under outputs/)"]
    CHECK_OB --> TIER_OBS["Normalized Raw Observations (non-probabilistic)"]
```

### 3. Confidence & Uncertainty Handling

```mermaid
flowchart TD
    P["Normalized Detector Prediction"] --> AVAIL{"status == success?"}
    AVAIL -->|No: unavailable or failed| UNC["Mark UNCERTAINTY: missing_evidence (confidence = null)"]
    AVAIL -->|Yes| CAL{"Calibration validated on held-out set?"}
    CAL -->|Yes| T["Apply Temperature Scaling -> calibrated_prob + ECE tag"]
    CAL -->|No| U["Label raw_uncalibrated_score (do NOT treat as true probability)"]
    T --> MARGIN{"Score in abstention band?"}
    U --> MARGIN
    MARGIN -->|Yes| LOW["Flag low_margin_uncertainty"]
    MARGIN -->|No| READY["Eligible Signal + Provenance Tag"]
    UNC --> OUT["Structured Uncertainty & Signal Record"]
    LOW --> OUT
    READY --> OUT
```

### 4. Evidence Fusion & Conflict Handling (No Blind Averaging)

```mermaid
flowchart TD
    S["Signals + Raw Observations + Uncertainty Flags"] --> CORR["Correlation Group Tagging (e.g. ELA <-> JPEG/DCT model)"]
    CORR --> PRES{"Any ML detector available?"}
    PRES -->|None| INC_NONE["inconclusive (reason: all ML detectors unavailable)"]
    PRES -->|One or both| CONF{"Strong disagreement between tracks or low margin?"}
    CONF -->|Yes| INC_CONF["inconclusive (reason: detector_conflict / ambiguous)"]
    CONF -->|No| DUAL{"Both AI-gen & Manipulation positive?"}
    DUAL -->|Yes| REVIEW_DUAL["Flag dual_positive (e.g. hybrid/inpainted) -> human_review_required"]
    DUAL -->|No| RULE["Assign likely_ai_generated / likely_manipulated / likely_authentic"]
    INC_NONE --> REC["Attach human_review_recommendation + fusion_reasoning"]
    INC_CONF --> REC
    REVIEW_DUAL --> REC
    RULE --> REC
```

### 5. Final Assessment & Report Generation

```mermaid
flowchart LR
    FA["Fused Assessment (4-way category)"] --> RPT["Traceable PDF & JSON Report"]
    OBS["Raw Observations (SHA-256, EXIF, ELA, noise)"] --> RPT
    PRED["Per-Model Predictions (label, version, status)"] --> RPT
    CONF["Confidence Values + Calibration Status"] --> RPT
    UNC["Uncertainty / Missing Evidence / Conflicts"] --> RPT
    HREV["Human-Review Recommendation + Legal Disclaimer"] --> RPT
```

---

## Additional Verified References (Supplement to `research/research_references.md`)

1. **Naeini, M. P., Cooper, G., & Hauskrecht, M. (2015).** *Obtaining Well Calibrated Probabilities Using Bayesian Binning.* Proceedings of the AAAI Conference on Artificial Intelligence (AAAI 2015). Introduced Expected Calibration Error (ECE) and Maximum Calibration Error (MCE). *(Official AAAI proceedings entry; exact permalink to be confirmed via `aaai.org` before external publication.)*
2. **Geifman, Y., & El-Yaniv, R. (2017).** *Selective Classification for Deep Neural Networks.* Advances in Neural Information Processing Systems (NeurIPS 2017). arXiv: [https://arxiv.org/abs/1705.08500](https://arxiv.org/abs/1705.08500)

All other citations refer directly to [research_references.md](../research/research_references.md) (references #1–#36).

---

## Next Step

See [innovation_experiments.md](innovation_experiments.md) for the three controlled experimental designs evaluating the strongest proposed improvements.
