# VERITAS — Project Overview

> **Document Status:** Phase 5 Technical Documentation (Member 4)  
> **Repository:** `PIXELTRACE` (commit `be481e1`, branch `main`)  
> **License:** MIT ([LICENSE](../LICENSE) — see [limitations.md](limitations.md) regarding third-party dataset/model licenses)  
> **Reference PRD:** [PRD.md](../docs/PRD.md)

---

## 1. Introduction

**VERITAS — Digital Image Forensics & Authenticity Intelligence** is a modular, investigator-oriented platform for examining the authenticity and integrity of digital images (`JPEG` and `PNG` in the initial MVP).

Rather than returning a single opaque `real` / `fake` score, VERITAS separates **AI-generated image detection** from **localized image manipulation detection**, pairs machine-learning outputs with supporting metadata and classical forensic indicators (ELA, noise analysis), preserves provenance hashes, and fuses available evidence into an explainable overall assessment.

> **Current Implementation Status (Commit `be481e1`):** VERITAS has an **implemented Phase 1 FastAPI backend foundation** (image validation, SHA-256 hashing, sanitized file storage, SQLite persistence, health/results/heatmap endpoints, and shared Pydantic contracts). Both ML detectors, metadata extraction, ELA, noise analysis, calibrated evidence fusion, PDF reporting, and the React frontend are **currently stubs or planned placeholders**.

---

## 2. Problem Statement

Modern generative AI tools and user-friendly image editors make it increasingly difficult to determine whether an image is authentic, fully synthetic, or selectively tampered with. Basic detection tools commonly focus on only one task, output uncalibrated probabilities without visual or evidentiary explanations, fail silently when components conflict, or lack structured reporting. See [problem_statement.md](problem_statement.md) for the full analysis.

---

## 3. Project Objectives

### Primary Objectives (from PRD v1.0)
- Detect images that are likely AI-generated (`task: "ai_generation"`). *(Stubbed — Member 1 pending.)*
- Detect supported forms of image manipulation (`task: "manipulation"`). *(Stubbed — Member 2 pending.)*
- Localize suspicious regions via masks and heatmaps where supported. *(API heatmap route implemented; model output pending.)*
- Extract available image metadata (format, dimensions, EXIF, timestamps, software). *(Stubbed — Member 3 pending.)*
- Generate supporting classical forensic indicators (ELA, noise/compression analysis). *(Stubbed — Member 3 pending.)*
- Combine available findings into an explainable, uncertainty-aware overall assessment without averaging uncalibrated scores. *(Fallback implemented; full fusion pending.)*
- Export downloadable PDF investigation reports with disclaimers. *(Stubbed at HTTP `501` — Member 3 pending.)*

### Secondary Objectives
- Maintain a modular, contract-driven FastAPI architecture with swappable model adapters. *(Implemented.)*
- Preserve original file integrity via cryptographic hashing and separate working copies. *(Implemented.)*
- Support reproducible QA evaluation without fabricating metrics. *(Testing infrastructure implemented in Phase 4 under `testing/`.)*

---

## 4. Target Users

- **Primary:** Digital forensic investigators assessing suspect imagery.
- **Secondary:** Cybersecurity researchers, academic researchers, journalism/verification teams, and image authenticity analysts.

---

## 5. Limitations of Existing Solutions

As documented in [existing_systems.md](../research/existing_systems.md):
- **Open-source desktop/web tools** (Sherloq, Forensically, FotoForensics) excel at manual visual inspection (ELA, clone detection, metadata) but lack a unified REST API, dual ML detection pipelines, calibrated evidence fusion, and automated PDF reporting.
- **Academic research models** (UniversalFakeDetect, CAT-Net, PSCC-Net, TruFor, SBI) address narrow tasks individually, frequently lack standardized failure/uncertainty envelopes, and often carry non-commercial academic licenses.
- **Commercial moderation APIs** (Hive Moderation, Reality Defender, Sightengine) return black-box classification scores optimized for content moderation rather than transparent, open-source, investigator-oriented forensic evidence packaging.

---

## 6. Proposed Solution

VERITAS organizes image investigation into a multi-stage modular pipeline built around a single Pydantic contract (`ModelOutput` in `backend/app/schemas/models.py`):

1. Validated ingestion, SHA-256 hashing, and immutable/working copy storage (**Implemented**).
2. Independent AI-generation detector adapter (**Stubbed — Member 1**).
3. Independent manipulation & localization detector adapter (**Stubbed — Member 2**).
4. Metadata extraction and classical forensic indicators (**Stubbed — Member 3**).
5. Uncertainty-aware evidence fusion preserving per-model findings (**Stubbed fallback — Member 3**).
6. Structured REST API and downloadable PDF reporting (**Partial — `/report` returns `501`**).
7. React investigation frontend (**Planned — `frontend/` empty placeholder**).

See [proposed_system.md](proposed_system.md) and [system_architecture.md](system_architecture.md) for details.

---

## 7. Major Features & Status Summary

| Feature | Status | Owner |
|---|---|---|
| Multipart JPEG/PNG upload, Pillow integrity validation, size limit (`10 MB` default) | **Implemented** | Member 3 |
| Filename sanitization, path-traversal guard, SHA-256 hash, original + working copies | **Implemented** | Member 3 |
| SQLite persistence (`data/veritas.db`) & `GET /api/results/{analysis_id}` | **Implemented** *(handle-leak bug `AUD-009` reproduced)* | Member 3 |
| `GET /api/health` and `GET /api/results/{analysis_id}/heatmap` | **Implemented** *(DI fix `AUD-008` open)* | Member 3 |
| Shared `ModelOutput` contract & JSON Schema specification | **Implemented** (`integration/`) | Member 4 |
| AI-generated image detector (`efficientnet-b0-genimage` stub) | **Stubbed** | Member 1 |
| Manipulation detector & mask/heatmap generation | **Stubbed** | Member 2 |
| Metadata, ELA, and noise services | **Stubbed** | Member 3 |
| Calibrated & conflict-aware `FusionService` | **Stubbed** (always returns `inconclusive`) | Member 3 |
| PDF report generation (`GET /api/results/{analysis_id}/report`) | **Stubbed** (returns HTTP `501`) | Member 3 |
| React frontend UI (`frontend/`) | **Planned** (`.gitkeep` only) | Member 3 / Team |
| R&D docs, project audit, QA runner, metrics engine | **Implemented** (`research/`, `testing/`, `reports/`) | Member 4 |

---

## 8. Expected Outcomes

When Phases 2–5 of the PRD are completed and verified, VERITAS is expected to deliver an end-to-end, reproducible, open-source prototype demonstrating dual-track image screening, visual localization (where supported), transparent evidence fusion, and structured investigator PDF reports — accompanied by honest evaluation metrics computed strictly from held-out labeled datasets via [test_runner.py](../testing/test_runner.py) and [evaluation_metrics.py](../testing/evaluation_metrics.py).

**Related Docs:** [problem_statement.md](problem_statement.md) · [proposed_system.md](proposed_system.md) · [system_architecture.md](system_architecture.md) · [methodology.md](methodology.md) · [technical_specification.md](technical_specification.md) · [limitations.md](limitations.md) · [future_scope.md](future_scope.md)
