# VERITAS — Proposed System

> **Document Status:** Phase 5 Technical Documentation (Member 4)  
> **Honesty Rule:** Capabilities below explicitly distinguish **Implemented** (commit `be481e1`) from **Proposed / Planned** so readers never mistake target design for live functionality.

---

## 1. Design Principle

> *"Don't just detect suspicious images. Investigate them, identify potential manipulation, and present the evidence behind the findings."* ([PRD.md](../docs/PRD.md) Section 19)

VERITAS is designed as an **integrated, modular, uncertainty-aware image forensics workflow** built around open-source components and a strict shared model contract. It does **not** claim to invent a novel deep-learning backbone; its value lies in sound forensic integration, provenance handling, and transparent evidence reporting (see [novelty_analysis.md](../research/novelty_analysis.md)).

---

## 2. Proposed Multi-Stage Pipeline vs. Current Status

| Stage | Proposed Responsibility | Current Status (Commit `be481e1`) |
|---|---|---|
| **1. Ingestion & Integrity** | Validate upload content (`JPEG`/`PNG`), sanitize filenames, enforce size limits, compute SHA-256, store immutable `original` + `working` copy | **Implemented** (`image_service.py`, `file_store.py`, `hashing.py`, `image_validation.py`; hardening items `AUD-004`/`AUD-005` open) |
| **2. AI-Generated Detection** | Independent classifier (`task: "ai_generation"`) producing label, documented score, timing, and status | **Stubbed** — Member 1 pending |
| **3. Manipulation Detection & Localization** | Independent detector (`task: "manipulation"`) producing label, documented score, and optional relative `mask_path` / `heatmap_path` | **Stubbed** — Member 2 pending (`GET /api/results/{id}/heatmap` route implemented) |
| **4. Metadata Analysis** | Extract container/EXIF metadata (camera make/model, timestamps, software) as supporting context | **Stubbed** — Member 3 pending |
| **5. Traditional Forensics** | Run Error Level Analysis (ELA) and basic noise inconsistency checks as supporting indicators | **Stubbed** — Member 3 pending |
| **6. Evidence Fusion** | Combine available evidence without naive score averaging; handle missing/conflicting models; record `fusion_reasoning` | **Stubbed fallback** — preserves outputs & returns `inconclusive` (`AUD-010`) |
| **7. Structured Assessment** | Categorize overall finding as `likely_authentic`, `likely_ai_generated`, `likely_manipulated`, or `inconclusive` while keeping AI and manipulation tracks separate | **Schema & enum implemented** |
| **8. Investigator Reporting** | Export downloadable PDF report with SHA-256, per-model outputs/versions, visuals, reasoning, and non-legal-proof disclaimer | **Stubbed** (HTTP `501` — Member 3 pending) |
| **9. Web Interface** | React dashboard for upload, side-by-side overlays, evidence breakdown, and PDF download | **Planned** (`frontend/` empty) |

---

## 3. Why This Architecture Fits a 4-Member Team

- **Decoupled parallel development:** Members 1 and 2 build independent detector modules behind `is_available()` and `predict()`, validated against [integration_contract.json](../integration/integration_contract.json).
- **Graceful degradation:** Missing weights or unavailable models surface as `status: "unavailable"` and `confidence: null` rather than fake scores.
- **License agility:** Swapping a non-commercial research checkpoint for an MIT/Apache-2.0 detector requires changing only the adapter inside `backend/app/services/`.
- **Honest evaluation:** Member 4's [test_runner.py](../testing/test_runner.py) and [evaluation_metrics.py](../testing/evaluation_metrics.py) evaluate real model outputs strictly when labeled ground truth exists.

---

## 4. What VERITAS Deliberately Avoids

- Averaging uncalibrated probabilities from unrelated models.
- Claiming a missing EXIF header proves an image is fake.
- Forcing a binary `REAL` / `FAKE` label when detectors disagree or are unavailable.
- Presenting probabilistic ML outputs as definitive legal proof.
- Describing baseline techniques (ELA, EXIF reading, EfficientNet classification, PDF export) as original inventions.

**Related Docs:** [problem_statement.md](problem_statement.md) · [system_architecture.md](system_architecture.md) · [methodology.md](methodology.md) · [future_scope.md](future_scope.md)
