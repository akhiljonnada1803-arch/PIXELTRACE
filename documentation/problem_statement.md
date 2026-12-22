# VERITAS — Problem Statement

> **Document Status:** Phase 5 Technical Documentation (Member 4)  
> **Aligned with:** [PRD.md](../docs/PRD.md) Section 2 and [existing_systems.md](../research/existing_systems.md)

---

## 1. Core Problem

Accessible generative AI models and consumer image-editing tools now produce both **fully synthetic images** and **selectively manipulated photographs** (splicing, copy-move forgery, face swapping, retouching) that are increasingly difficult for human observers to evaluate reliably by eye alone.

Digital forensic investigators, verification teams, and researchers need structured, reproducible, and explainable assistance rather than ad-hoc manual checks or single opaque predictions.

---

## 2. Specific Gaps in Existing Solutions

Based on Phase 2 research ([existing_systems.md](../research/existing_systems.md)):

1. **Single-task fragmentation:** Most detectors focus solely on *either* AI-generated content (e.g., UniversalFakeDetect, CNNDetection) *or* localized manipulation (e.g., CAT-Net, PSCC-Net, TruFor), forcing investigators to juggle separate scripts or websites.
2. **Binary outputs without evidence:** Many basic tools return a bare `real` / `fake` label or uncalibrated score without recording metadata, compression/noise clues, model versions, or reasoning behind the call.
3. **Lack of visual localization where applicable:** Without spatial masks or heatmaps for manipulated regions, investigators cannot quickly verify *what* triggered a detector or spot false positives (watermarks, logos, compression edges).
4. **Poor handling of uncertainty and failure:** Simple pipelines average uncalibrated confidence scores across heterogeneous models or fail catastrophically when a single detector is unavailable, crashes, or disagrees with another model.
5. **Missing chain-of-custody basics and structured reporting:** Manual browser tools (Forensically, FotoForensics) and classifier APIs (Hive, Sightengine) do not package immutable-original SHA-256 digests, per-model execution statuses, disclaimers, and visual evidence into one downloadable investigator report.
6. **Licensing barriers in open research:** High-performing academic systems (e.g., TruFor, Noiseprint, SBI, ManTra-Net) frequently carry non-commercial research restrictions, complicating reusable open-source tooling.

---

## 3. Scope Boundaries (What VERITAS Does *Not* Claim to Solve)

In keeping with PRD Section 16 and engineering honesty:
- VERITAS is **not** a legal certification tool and cannot provide court-definitive proof of authenticity.
- It does **not** claim universal detection of every current or future AI image generator or every editing technique.
- In its initial MVP, it addresses **still images (`JPEG` / `PNG`) only** — not video or audio deepfakes.

**Related Docs:** [proposed_system.md](proposed_system.md) · [project_overview.md](project_overview.md) · [limitations.md](limitations.md)
