# VERITAS — Research Experiment Proposals

> **Phase:** Phase 6 (Member 4 — R&D Researcher & Technical Architect)  
> **Repository:** `PIXELTRACE` (commit `be481e1`)  
> **Status:** **DESIGN ONLY — NOT EXECUTED.** Zero experimental results exist yet. Every "Expected Observation" below is strictly a testable hypothesis, **not** a measured result.  
> **Companion Document:** [innovation_roadmap.md](innovation_roadmap.md)

---

## Common Prerequisites & Reproducibility Controls

Before executing any experiment below:
1. Standardize on **Python 3.12** (or 3.11) inside `backend/.venv` with pinned package versions (`pip freeze > experiment_env.txt`).
2. Store all datasets locally under git-ignored `data/eval/` — **never commit third-party datasets to GitHub**.
3. Use [test_runner.py](../testing/test_runner.py) and [evaluation_metrics.py](../testing/evaluation_metrics.py) to record raw per-image JSON/CSV predictions, wall-clock latency, model names/versions, and random seeds.
4. Strictly separate **train**, **calibration/validation**, and **held-out test** splits (grouped by source image/video ID to prevent near-duplicate leakage).
5. Verify licensing before sharing checkpoints or deploying beyond non-commercial academic research (VERITAS root [LICENSE](../LICENSE) is **MIT**).

---

## Experiment 1: Dual-Track Decoupled Detection Under Domain Shift & Degradation

*(Evaluates Roadmap Area 1 — Dual Detection vs. single-track baselines)*

### Research Question
How accurately and reliably does keeping AI-generated detection (`ai_generation`) and localized manipulation detection (`manipulation`) as decoupled tracks distinguish **authentic**, **fully AI-generated**, and **selectively manipulated** images across **unseen generators**, **JPEG recompression**, **resizing**, and **screenshots**?

### Hypothesis
Decoupled dual-track outputs will maintain clearer class attribution (reducing cross-task confusion such as mislabeling spliced real photos as fully AI-generated) than a single-track detector, while both tracks will still degrade measurably under unseen generators and heavy compression/resizing.

### Dataset Requirements & Licensing Concerns
- **Authentic images:** Held-out camera photos or authentic subset of IMD2020 (**CC BY 4.0** — commercial OK with attribution) / GenImage real subset (**CC BY-NC-SA 4.0**, non-commercial academic only).
- **AI-generated images:** Stratified subset of **GenImage** (**CC BY-NC-SA 4.0**, academic only) PLUS at least one **held-out unseen generator** not used in training/checkpoint selection.
- **Manipulated images:** **IMD2020** real-life manipulated subset (**CC BY 4.0**), **CoMoFoD** (academic/research terms only), and **COVERAGE** (non-commercial research only, repetitive-texture stress test).
- *Licensing warning:* GenImage, CoMoFoD, and COVERAGE restrict use to **non-commercial research**; do **not** redistribute images or derivative restricted weights under MIT.

### Baseline Method
- **Baseline A:** Member 1 AI-generation detector alone (evaluated across all 3 categories).
- **Baseline B:** Member 2 manipulation detector alone (evaluated across all 3 categories).

### Proposed Method
- **Decoupled Dual-Track VERITAS Interface:** Independent `ai_detection` and `manipulation_detection` `ModelOutput` objects evaluated separately on their own task labels and jointly in a 3-class diagnostic table (`authentic` / `ai_generated` / `manipulated`, with `dual_positive` and `inconclusive` tracked explicitly).

### Variables
- **Independent:** Detector setup (Baseline A vs. Baseline B vs. Dual-Track); generator seen/unseen status; post-processing condition (`original`, `JPEG Q=90`, `JPEG Q=75`, `JPEG Q=50`, `resized 50%`, `screenshot re-encode`).
- **Dependent:** Per-track and cross-track classification metrics, error rates, latency, and degradation delta ($\Delta$ metric relative to `original`).

### Evaluation Metrics (Task-Matched)
- Per-track: **Accuracy, Precision, Recall, F1, False-Positive Rate (FPR), False-Negative Rate (FNR), AUROC** (using continuous model scores), and **inference latency** (ms/image, median + p95).
- Cross-track: 3×4 confusion table including `dual_positive` and `inconclusive` counts.

### Experimental Procedure
1. Freeze checkpoint versions, preprocessing transforms, and seeds.
2. Construct a balanced local manifest (`data/eval/exp1_manifest.csv`) with genuine, seen-generator AI, unseen-generator AI, spliced, and copy-move images (ensuring zero overlap with training data).
3. Generate deterministic degraded variants (`JPEG Q=90/75/50`, bilinear 50% resize, PNG screenshot re-save) from the identical test originals.
4. Run `test_runner.py` in `service` mode for both `ai_generation` and `manipulation` across all conditions.
5. Compute metrics per condition via `evaluation_metrics.py` plus AUROC (via `scikit-learn` when installed). Record **exact** sample counts and unavailable/failed counts.

### Expected Observations *(Hypotheses — NOT Results)*
- Each detector is expected to perform best on its native task under `original` / light compression and lose AUROC/F1 on `JPEG Q=50`, heavy resizing, and unseen generators.
- A single AI-gen detector is expected to miss real-photo splices; a single manipulation detector is expected to behave inconsistently on fully synthetic images.
- `dual_positive` cases are expected to surface occasionally (highlighting why non-independence between tracks must be measured).

### Failure Conditions
- Severe cross-task false alarms (e.g., AI-gen detector flags >30% of genuine or spliced photos).
- Performance collapses to near-chance on unseen generators or `JPEG Q=75`.
- Inference failures/OOM exceed acceptable reliability limits (>5% failed predictions).

### Threats to Validity
- **Shortcut learning:** Format/resolution differences between GenImage reals, IMD2020, and CoMoFoD (mitigate by evaluating matched-resolution/recompressed subsets).
- **Pretraining leakage:** Unknown overlap if using third-party pretrained checkpoints.
- **Small sample variance:** Hackathon subsets may lack statistical power; report sample counts and confidence intervals if computed.

### Compute Requirements
- CPU feasible for small evaluation subsets (~200–500 images) with EfficientNet-B0; GPU strongly recommended for fast multi-condition sweeps across CAT-Net/PSCC-Net.

### Reproducibility Requirements
- Log exact manifest SHA-256, model checkpoint hashes, library versions, preprocessing script, JPEG encoder library/version, hardware specs, and raw per-image outputs.

---

## Experiment 2: Calibrated, Conflict-Aware Evidence Fusion with Selective Abstention

*(Evaluates Roadmap Area 5 — preventing naive averaging & overconfident false verdicts)*

### Research Question
Compared with **naive uncalibrated confidence averaging**, does **per-detector temperature scaling paired with correlation-/conflict-aware selective abstention (`inconclusive`)** reduce calibration error (ECE) and high-confidence false accusations on authentic, manipulated, degraded, and missing-detector inputs?

### Hypothesis
Temperature scaling (Guo et al. 2017) will reduce Expected Calibration Error (ECE; Naeini et al. 2015) on in-domain validation data, and selective abstention (Geifman & El-Yaniv 2017) on low-margin or conflicting detector outputs will lower the error rate on **covered (non-abstained) predictions** — at the explicit cost of reduced coverage.

### Dataset Requirements & Licensing Concerns
- Reuse **real logged detector predictions** from Experiment 1, split strictly into:
  - **Calibration split** (used *only* to fit temperatures and abstention thresholds).
  - **Held-out test split** (used *only* to report final metrics).
  - **Domain-shift test slice** (unseen generator + `JPEG Q=50` + screenshots — **never** used to tune thresholds).
- Same licensing restrictions as Experiment 1 apply (academic non-commercial for GenImage/CoMoFoD/COVERAGE; CC BY 4.0 for IMD2020).

### Baseline Method
- **Baseline 1 (Naive Averaging — anti-pattern control):** Arithmetic mean of raw uncalibrated detector scores with forced binary threshold (`0.5`), no `inconclusive` class.
- **Baseline 2 (Uncalibrated Heuristic Rules):** Fixed-threshold conflict rules without temperature scaling.

### Proposed Method
- Fit per-detector **temperature scaling** (scalar $T$ on validation logits/inverse-sigmoid scores; Guo et al. 2017) and apply conflict + low-margin + unavailable-model **abstention routing** (`inconclusive` + `human_review_required`), explicitly measuring detector **error correlation** rather than assuming independence.

### Variables
- **Independent:** Fusion strategy (Naive Average vs. Uncalibrated Rules vs. Calibrated + Selective Abstention); abstention margin threshold $\tau$; missing-detector condition (both live vs. AI-only vs. manipulation-only); shift condition (in-domain vs. compressed/unseen).
- **Dependent:** Calibration error, selective error/risk, coverage, false-positive/false-negative rates, AUROC (on continuous risk score).

### Evaluation Metrics (Task-Matched)
- **ECE** (Expected Calibration Error; specify bin count, e.g., 10 or 15 bins) and **Brier score** (for calibrated probabilistic claims).
- **Selective risk vs. coverage curve** (error rate among non-`inconclusive` predictions at coverage levels).
- **FPR** (false accusation rate on genuine photos — **critical safety metric**) and **FNR** on tampered/synthetic samples.
- **AUROC** (ranking quality independent of threshold).
- **Graceful degradation test pass rate** (zero crashes / zero fabricated confidences when one or both detectors are set to `unavailable`/`failed`).
- **Latency overhead** (ms/image for calibration + fusion logic).

### Experimental Procedure
1. Partition Experiment 1 outputs into calibration and held-out test sets (grouped by source image ID).
2. Measure detector **error correlation** (e.g., Pearson/phi correlation of errors on shared samples) to verify non-independence empirically.
3. Fit temperature $T$ for each detector strictly on the calibration split minimizing negative log-likelihood.
4. Sweep abstention threshold $\tau$ on the calibration split to inspect risk-coverage trade-offs.
5. Evaluate Baseline 1, Baseline 2, and Proposed Method on the **untouched** held-out test split and domain-shift slice (plus simulated missing-detector runs).
6. Report full metrics including **coverage (%)** alongside accuracy/FPR/FNR so abstention gains are never cherry-picked.

### Expected Observations *(Hypotheses — NOT Results)*
- Temperature scaling is expected to lower ECE on in-domain held-out images, while **miscalibration is expected to persist or worsen under unseen-generator / compression shift**.
- Selective abstention is expected to lower FPR/FNR on covered cases while routing ambiguous, conflicting, or missing-detector inputs to `inconclusive`.
- Naive averaging is expected to hide strong detector disagreements inside middling scores.

### Failure Conditions
- Temperature scaling worsens ECE/Brier score on held-out or shifted data (indicating overfitting or severe domain shift).
- Proposed method only lowers errors by abstaining on >70% of realistic images (unusable coverage).
- Detectors exhibit high positive error correlation on genuine images, causing false-positive reinforcement.

### Threats to Validity
- Fitting $T$ or $\tau$ on too few calibration samples creates noisy estimates.
- Threshold selection on the same distribution overestimates real-world robustness.
- Comparing error rates at *different* coverage levels is invalid — always plot matched coverage or risk-coverage curves!

### Compute Requirements
- Negligible (CPU only, seconds to fit and evaluate).

### Reproducibility Requirements
- Commit calibration/fusion scripts (not raw datasets), save exact fitted $T$ and $\tau$, random split seed, bin count for ECE, and raw prediction table hashes.

---

## Experiment 3: Localization Quality & Classical Supporting-Cue Value Study

*(Evaluates Roadmap Areas 2, 3 & 6 — pixel localization accuracy + whether ELA/noise/metadata help or mislead)*

### Research Question
1. How accurately does the integrated manipulation detector localize tampered regions on **spliced** and **copy-move** images (including **genuine repetitive textures**)?
2. Do classical supporting indicators (**ELA**, **local noise variance**, and **EXIF presence**) provide reliable incremental discrimination or introduce **false alarms** on **stripped genuine photos** and **recompressed images**?

### Hypothesis
Deep-learning localization masks will outperform naive ELA brightness heuristics on pixel-level IoU/F1 across spliced and copy-move sets, while **naively treating missing EXIF or elevated ELA variance as tampering indicators will inflate false positives** on genuine re-saved/social-media images.

### Dataset Requirements & Licensing Concerns
- **Manipulation with ground-truth masks:** **IMD2020** real-life subset (**CC BY 4.0** — note manual masks), **CoMoFoD** (academic/research only), **Columbia Uncompressed** (research only, retains EXIF).
- **Repetitive-texture genuine stress test:** **COVERAGE** (non-commercial research only — genuine similar objects).
- **Metadata-stripped genuine controls:** Copy authentic EXIF-intact images (e.g., Columbia authentic / team-captured photos) and strip EXIF + re-save at JPEG `Q=85` / PNG.
- *Licensing warning:* Verify exact access agreements for CoMoFoD, COVERAGE, and Columbia before downloading; **never redistribute raw images**.

### Baseline Method
- **Localization Baseline:** Simple thresholded **ELA difference map** (Krawetz 2007) — intentionally weak classical baseline to verify neural localization adds real spatial value.
- **Metadata Baseline:** Naive rule *"EXIF missing → suspicious"* (explicitly tested as a **cautionary control** to quantify harm!).

### Proposed Method
- Integrated Member 2 neural localizer (`ManipulationDetectorService`, e.g., PSCC-Net MIT or CAT-Net v2 Apache 2.0/CC-BY 4.0) outputting normalized probability heatmap + thresholded binary mask under `outputs/<analysis_id>/`, paired with **non-accusatory** metadata categorization and supporting-only ELA/noise variance summaries.

### Variables
- **Independent:** Method (ELA baseline vs. neural localizer vs. neural + classical supporting flags; naive metadata rule vs. neutral metadata tag); manipulation type (splicing vs. copy-move vs. genuine repetitive texture); format/compression (`original`, `JPEG Q=75`, `PNG`, `EXIF-stripped`).
- **Dependent:** Pixel-level localization metrics, image-level FPR on genuine/stripped/COVERAGE controls, and per-image latency.

### Evaluation Metrics (Task-Matched)
- **Pixel-level IoU (Jaccard)** and **pixel-level F1** (computed **only** on images with verified ground-truth binary masks; state mask binarization threshold, e.g., `0.5`, AND threshold-independent pixel AUROC if feasible).
- **Image-level FPR** on genuine photos, **COVERAGE** genuine similar-object images, and **EXIF-stripped** genuine photos.
- **Image-level AUROC / F1 / Recall / FNR** (tampered vs. genuine).
- **Inference latency** (ms/image: separate ELA/noise CPU time vs. neural localization + disk PNG serialization time).

### Experimental Procedure
1. Verify ground-truth masks align exactly in width × height with test images (log any resized/excluded images).
2. Run classical ELA (fixed JPEG `Q=90`, scaled difference) and block-wise noise variance on all images; record timing.
3. Run Member 2 neural localizer via `test_runner.py` / localization eval helper, saving heatmaps/masks under a temp git-ignored folder.
4. Compute pixel-level IoU and pixel-level F1 per manipulation subtype (`splicing`, `copy-move`) and across compression levels.
5. Run genuine control checks: measure FPR of the naive *"EXIF absent = suspicious"* rule vs. neutral metadata labeling, and measure false-positive mask area on COVERAGE genuine images.

### Expected Observations *(Hypotheses — NOT Results)*
- Neural localizers are expected to outperform raw ELA thresholding on pixel IoU/F1 on spliced/copy-move benchmarks.
- Naive *"missing EXIF"* rules are expected to trigger near-100% false alarms on EXIF-stripped genuine photos, empirically justifying VERITAS's neutral metadata rule.
- Repetitive genuine textures (COVERAGE) and heavy JPEG compression (`Q=75`) are expected to increase false-positive regions and reduce IoU/F1.
- ELA on PNGs or uniformly re-saved JPEGs is expected to show degraded/flat contrast.

### Failure Conditions
- Neural localizer yields pixel IoU/F1 no better than trivial all-zero or ELA baseline.
- Excessive false-positive mask activation (>20% masked area) on authentic camera photos.
- Unacceptable latency/memory failures on high-resolution CoMoFoD Large (`3000×2000`) images without safe tiling/resizing.

### Threats to Validity
- **Mask boundary ambiguity:** Manual IMD2020 masks contain human boundary variance.
- **Resizing artifacts:** Downscaling `3000×2000` images to model input size destroys tiny tampering traces while upscaling predicted masks introduces interpolation blur.
- **Threshold sensitivity:** Single fixed threshold (`0.5`) can unfairly penalize uncalibrated heatmaps — report fixed-threshold IoU/F1 plus threshold-sweep / pixel-AUROC context.

### Compute Requirements
- Very low for ELA/noise/metadata CPU pass; moderate-to-high (GPU recommended) for neural localization over high-res datasets.

### Reproducibility Requirements
- Log exact ELA JPEG quality setting, noise block size, binarization threshold, interpolation mode for mask resizing, model checkpoint hash, manifest SHA-256, and Python/PyTorch/OpenCV versions.

---

## Summary Safety Rules Across All 3 Experiments

- **Never** report an experiment's *Expected Observations* as *Results*.
- **Never** claim VERITAS is "more accurate" than prior tools unless paired baseline + proposed runs exist on identical held-out data.
- **Always** report **FPR on genuine photos** alongside detection rate to keep false-accusation risks visible.
- **Always** report **unavailable / failed counts** and **coverage (%)** alongside selective metrics.
