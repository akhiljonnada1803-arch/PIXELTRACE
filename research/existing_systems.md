# Existing Image Forensics Systems & Gap Analysis

> **Status:** Phase 2 R&D Deliverable (Member 4)  
> **Project:** VERITAS (`PIXELTRACE` repository, commit `be481e1`)  
> **Verification note:** All product capabilities, pricing, and license terms below reflect publicly documented information retrieved during Phase 2 research (2026-12-22). Where exact details are not publicly disclosed, they are marked as *Unverified / Quote-only*. No internal benchmarks were executed.

---

## 1. Existing Open-Source & Free Forensics Tools

| Tool / Project | Category | Primary Capabilities | Key Limitations | License / Access | Official / Primary Source |
|---|---|---|---|---|---|
| **Sherloq** (Guido Bartoli) | Desktop open-source GUI toolkit | Integrated forensic suite including ELA, clone detection, noise analysis, metadata inspection, and multiple image-analysis filters. | Manual investigator-driven GUI; no out-of-the-box REST API, dual AI-generation + deep-learning localization pipeline, or automated evidence-fusion report engine. | **GPL-3.0** (copyleft — verify implications before linking code into MIT-licensed VERITAS). | [GitHub: GuidoBartoli/sherloq](https://github.com/GuidoBartoli/sherloq) |
| **Forensically** (Jonas Wagner) | Browser-based free web utility | Client-side ELA, clone detection, metadata viewer, noise analysis, and C2PA metadata reading. | Primarily manual visual inspection; lacks ML-based AI-generation scoring, deep-learning tampering masks, persistent case storage, and multi-evidence PDF reporting. | Free web tool (not packaged as a backend microservice). | [29a.ch/photo-forensics](https://29a.ch/photo-forensics/) |
| **FotoForensics** (Hacker Factor) | Public web service | Pioneering ELA visualization and basic metadata inspection for uploaded photos. | Heavily centered on ELA (which degrades on recompressed/PNG images); limited explainability, no dual ML pipeline, no API-based multi-evidence fusion. | Free public web service (closed backend). | [Hacker Factor / Krawetz (2007)](https://www.hackerfactor.com/papers/bh-usa-07-krawetz-wp.pdf) |
| **InVID / WeVerify Verification Plugin** | Fact-checking browser plugin | Bundles reverse image search, metadata extraction, forensic filters, and video keyframe verification for journalists. | Browser-extension workflow aimed at journalistic triage rather than modular REST API backend + calibrated dual-detector ML fusion + investigator PDF reports. | Open/public verification plugin (EU-funded project family). Exact backend component licenses: *Unverified* (check upstream repos before reuse). | Search/project portals (WeVerify / InVID) |
| **C2PA / Content Credentials** | Open technical provenance standard | Cryptographic manifest binding capture/edit history and creator identity into media files (`c2pa-js` and reference tools). | Relies on upstream capture/edit tools embedding and preserving manifests; metadata is frequently stripped by social media platforms, screenshots, or re-encoding. Cannot detect forged content that lacks manifests. | Open technical standard (Coalition for Content Provenance and Authenticity). | [29a.ch C2PA overview](https://29a.ch/photo-forensics/) / ContentCredentials.org |

---

## 2. Existing Open-Source Research Frameworks (Model Libraries)

| Framework | Task | Output Type | License (Verified) | Key Constraint for VERITAS |
|---|---|---|---|---|
| **TruFor** (Guillaro et al., CVPR 2023) | Manipulation detection & localization | Integrity score, pixel localization map, reliability map | Custom non-profit academic license (GRIP-UNINA) | Prohibits industrial/profit-oriented use without permission; heavier transformer + Noiseprint++ stack. |
| **CAT-Net / v2** (Kwon et al., WACV 2021 / IJCV 2022) | Splicing detection & localization | Pixel-level tampering mask (RGB + DCT stream) | **Apache 2.0** (code), **CC-BY 4.0** (weights/datasets) | Focuses primarily on JPEG compression traces; weaker on uncompressed/heavily re-encoded PNGs. |
| **PSCC-Net** (Liu et al., IEEE TCSVT 2022) | Manipulation detection & localization | Classification score + multi-scale manipulation mask | **MIT License** | Compatible with VERITAS's MIT license; exact checkpoint availability and Python 3.12+ run check pending. |
| **MVSS-Net / ++** (Dong et al., ICCV 2021 / T-PAMI) | Manipulation detection & localization | Manipulation score + localization mask | No explicit OSI license file verified | Academic/research only unless authors grant explicit permission. |
| **ManTra-Net** (Wu et al., CVPR 2019) | Self-supervised anomaly localization | Anomaly localization map | Academic / non-commercial only | Older TensorFlow/Keras ecosystem; non-commercial restriction. |
| **UniversalFakeDetect** (Ojha et al., CVPR 2023) | Generalizable AI-generated image detection | Binary fake/real score via frozen CLIP features | **MIT License** | Requires CLIP backbone weights (memory/VRAM higher than EfficientNet-B0); image-level only (no localization). |
| **CNNDetection** (Wang et al., CVPR 2020) | CNN/GAN image detection | Binary fake/real probability | **CC BY-NC-SA 4.0** | Trained primarily on early GANs; non-commercial license; poor out-of-the-box diffusion coverage without retraining. |
| **Self-Blended Images (SBI)** (Shiohara & Yamasaki, 2022) | Generalizable deepfake (face-swap) detection | Face-level real/fake score | Research-only license | Targets facial blending boundaries, not general non-face splicing or full-scene AI generation. |

---

## 3. Commercial Detection Platforms

| Platform | Primary Positioning | Pricing (Publicly Documented) | Free Tier | Key Limitations |
|---|---|---|---|---|
| **Hive Moderation** | High-throughput UGC moderation API (image, video, audio) | Pay-as-you-go ~\$6.00 / 1,000 image requests; enterprise quote for video/custom | ~100 requests/day | Black-box probability scores; designed for moderation triage rather than explainable forensic reports or pixel localization. |
| **Reality Defender** | Enterprise multimodal deepfake defense (APIs, meetings, streaming) | Enterprise quote-based | ~50 image scans/month | Self-serve limited to basic image tests; limited public documentation on false-positive thresholds for niche domains. |
| **Sensity AI** | Forensic investigation & threat-intel platform | Quote-based | Limited trial upon request | Closed-source, sales-gated, not suitable for free open-source hackathon integration. |
| **Sightengine** | Developer-first moderation API (AI image, deepfake, safety) | Starter ~\$29/mo (10k ops); Pro ~\$99/mo (40k ops) | 2,000 ops/mo (500/day cap) | Closed-source classifier API; lacks built-in human-review evidence fusion or localized forensic report generation. |

> **Note:** Pricing figures above are third-party/publicly listed snapshots retrieved 2026-12-22 and should be re-verified directly on vendor pricing pages before citing in external publications.

---

## 4. Genuine Technical Gaps Addressed (and Not Yet Addressed) by VERITAS

### Verified Gaps in the Existing Landscape
1. **Fragmented detection scope:** Most free/research tools specialize in *either* AI-generated image detection (e.g., UniversalFakeDetect, CNNDetection) *or* region manipulation localization (e.g., CAT-Net, PSCC-Net, TruFor) *or* classical forensics (e.g., FotoForensics, Forensically, Sherloq) — rarely orchestrating all three behind a unified API.
2. **Opaque scores vs. investigator evidence:** Commercial APIs return closed probability scores without preserving raw forensic artifacts (EXIF, ELA, noise residuals, SHA-256 chain-of-custody hashes, model version provenance).
3. **Uncalibrated / missing-signal failure modes:** Many academic demos assume every model is available and average scores naively, instead of separating `ai_generation` from `manipulation`, permitting `confidence: null`, and supporting an explicit `inconclusive` category.
4. **Licensing friction for open platforms:** Several strong academic models (TruFor, Noiseprint, SBI, ManTra-Net) carry non-commercial restrictions, leaving a gap for modular, license-aware adapters that let teams swap permissive (`MIT`/`Apache-2.0`) models cleanly.

### Honest Status in VERITAS (Commit `be481e1`)
- **Already implemented:** Modular FastAPI gateway, Pillow image validation, SHA-256 hashing, sanitized immutable + working file storage, SQLite result persistence, strict `ModelOutput` Pydantic contract separating `ai_detection` and `manipulation_detection`, and explicit `inconclusive` fallback when detectors are unavailable.
- **Not yet implemented (stubs/planned):** AI-generation detector (Member 1), manipulation detector + localization (Member 2), metadata/ELA/noise services, calibrated evidence fusion, PDF reporting, frontend UI, and C2PA provenance parsing (optional future work).

---

## 5. References

See full bibliography and URLs in [research_references.md](research_references.md).
