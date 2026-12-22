# Novelty & Differentiation Analysis

> **Status:** Phase 2 R&D Deliverable (Member 4)  
> **Project:** VERITAS (`PIXELTRACE` repository, commit `be481e1`)  
> **Honesty Rule:** Ordinary software engineering or well-known forensic techniques (ELA, EXIF reading, Grad-CAM, binary classification, PDF export) are **not** described as original inventions.

---

## 1. What Is *Not* Novel (Baseline / Commodity Techniques)

To maintain academic and technical credibility, VERITAS must **not** claim originality for:
- Running an EfficientNet-B0 binary classifier on AI-generated vs. real images (standard transfer learning).
- Computing Error Level Analysis (Krawetz, 2007) or reading EXIF metadata via Pillow/ExifTool.
- Using an existing manipulation localization network (e.g., TruFor, CAT-Net, PSCC-Net).
- Generating a PDF report with ReportLab or exposing REST endpoints with FastAPI.
- Displaying a heatmap overlay in a web frontend.

---

## 2. Genuine Differentiation Opportunities (Engineering & Workflow Value)

Instead of claiming a brand-new deep-learning architecture, VERITAS's practical differentiation lies in **system integration, forensic rigor, uncertainty handling, and investigator-oriented evidence presentation**:

| Opportunity | Prior Art vs. Gap | How VERITAS Differentiates | Current Status (Commit `be481e1`) |
|---|---|---|---|
| **1. Decoupled Dual-Track Detection** | Single-purpose tools test *either* AI-generation *or* region manipulation, causing confusion (e.g., forcing a localization mask on a fully synthetic image). | Keeps `ai_detection` and `manipulation_detection` as independent `ModelOutput` objects, acknowledging that a fully AI-generated image lacks a localized spliced region. | **Schema & route foundation implemented**; both detectors currently stubs. |
| **2. Honest, Uncertainty-Aware Evidence Fusion** | Many hackathon/demo tools naively average uncalibrated probabilities or force a binary `REAL`/`FAKE` label even when models disagree or fail. | Preserves per-model statuses (`success`/`unavailable`/`failed`), permits `confidence: null`, avoids double-counting correlated cues, and uses a 4-way assessment including **`inconclusive`**. | **Contract & `inconclusive` fallback implemented**; calibration & conflict rules planned (Phase 3). |
| **3. Multi-Evidence Provenance & Integrity Handling** | Web demos drop original bytes, overwrite uploads, or omit cryptographic hashing. | Validates image integrity via Pillow, sanitizes filenames, enforces path-traversal guards, preserves an immutable `original` file alongside a `working` copy, and records SHA-256. | **Implemented** in `image_service.py`, `file_store.py`, `hashing.py`, `image_validation.py`. |
| **4. License-Aware, Swappable Model Contract** | Tightly coupled research demos break when swapping non-commercial models (TruFor, SBI) for permissive ones (PSCC-Net, CAT-Net v2, UniversalFakeDetect). | Enforces a uniform `ModelOutput` contract (`is_available()`, `predict()`) with `model_name` and `model_version` recorded in every result and report. | **Implemented** in `schemas/models.py` and `docs/integration_contract.md`. |
| **5. Investigator-Oriented Evidence Packaging** | Classifier APIs (Hive, Sightengine) return raw JSON probabilities; desktop tools (Sherloq) require manual screenshot assembly. | Combines individual ML outputs, visual localization (when valid), metadata, ELA/noise indicators, SHA-256, model versions, fusion reasoning, and explicit legal-proof disclaimers into one downloadable PDF report. | **Planned** (Phase 4 — `report_service.py` currently raises HTTP `501`). |
| **6. Optional Future Differentiator: C2PA Content Credentials + Consistency Cross-Check** | Traditional metadata readers ignore cryptographic provenance manifests (C2PA). | Checking C2PA signatures alongside forensic detectors flags *signed provenance* vs. *missing/stripped manifests* without confusing missing metadata with proof of fakery. | **Proposed future work** (not in Phase 1). |

---

## 3. Summary Assessment

VERITAS should be framed honestly as an **integrated, explainable, uncertainty-aware digital image forensics platform** built on established open-source research—not as an unproven algorithmic breakthrough. Its strongest defensible novelty for a hackathon or academic evaluation is **how it prevents common forensic anti-patterns**: separating AI-generation from localized tampering, refusing to fabricate or average uncalibrated scores, tracking provenance/integrity from upload to PDF report, and gracefully handling unavailable or conflicting detectors.
