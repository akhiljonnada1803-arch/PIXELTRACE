# VERITAS — Future Scope

> **Document Status:** Phase 5 Technical Documentation (Member 4)  
> **Note:** Items below are **planned or proposed future enhancements** — none are currently implemented. Prioritized engineering roadmap details will be expanded in Phase 6 (`research/innovation_roadmap.md`).

---

## 1. Near-Term MVP Completion (Phases 2–5 of PRD)

1. **Standardized Python 3.12 environment:** Install Python 3.12 locally, create `backend/.venv`, install `backend/requirements.txt`, and run all blocked `pytest` and Pillow tests.
2. **Backend hardening (Member 3):** Resolve Phase 3/4 verified audit findings (`AUD-003` exception isolation, `AUD-004` streaming upload cap, `AUD-005` decompression-bomb guard, `AUD-006` threadpool/async offload, `AUD-008` DI for `OUTPUTS_DIR`, `AUD-009` close SQLite connections + WAL mode, `AUD-016` CORS).
3. **Real model integration (Members 1 & 2):** Connect verified AI-generation and manipulation/localization adapters following [model_output_schema.md](../integration/model_output_schema.md), with license confirmation and model cards.
4. **Forensic & reporting services (Member 3):** Implement `MetadataService`, `ELAService`, `NoiseService`, calibrated `FusionService`, `ReportService` (ReportLab PDF), and `GET /api/results/{analysis_id}/mask`.
5. **Frontend UI:** Build the React investigation dashboard under `frontend/` consuming the documented REST endpoints.
6. **Honest benchmark evaluation (Member 4):** Populate a local `data/eval/` manifest and run [test_runner.py](../testing/test_runner.py) + [evaluation_metrics.py](../testing/evaluation_metrics.py) to record real accuracy, precision, recall, F1, confusion matrix, FPR, and FNR (including unseen-generator and JPEG-compression stress tests).

---

## 2. Medium-Term Technical Enhancements

- **C2PA / Content Credentials verification:** Parse cryptographic provenance manifests (where present) as an explicit provenance signal distinct from stripped EXIF.
- **JPEG Ghost & DCT quantization analysis:** Extend `ELAService` with multi-quality scanning (Farid, 2009) for stronger JPEG history inspection.
- **Confidence calibration pipeline:** Add validation-set temperature scaling (Guo et al., 2017) and reliability diagrams to calibrate model scores before evidence fusion.
- **Uncertainty-aware fusion (Dempster-Shafer / Bayesian):** Replace heuristic fusion rules with mathematically principled combination of calibrated evidence and explicit conflict scores.
- **Additional image formats:** Carefully extend support beyond `JPEG`/`PNG` (e.g., `WEBP`, `TIFF`, `HEIC`) with matching validation and decompression-bomb safeguards.
- **Async job queue & PostgreSQL storage:** Move long-running inference out of HTTP request handlers into worker queues (returning `status: "processing"`) and migrate from SQLite to PostgreSQL for concurrent multi-user workloads.
- **Authentication, retention & audit logging:** Add investigator auth, rate limiting, `DELETE /api/results/{analysis_id}`, and configurable retention TTLs for sensitive uploaded media.

---

## 3. Long-Term Research Directions (Out of Initial MVP Scope)

- **Video and audio deepfake forensics:** Frame-level + temporal consistency analysis and audio-visual sync inspection.
- **Cross-generator generalization:** Track newer generative model families (autoregressive/diffusion/flow-matching) with continual benchmark refreshes.
- **Permissive open-model packaging:** Train or fine-tune fully MIT/Apache-2.0-compatible checkpoints so VERITAS can be redistributed without academic non-commercial restrictions.
- **Case management & reproducibility bundles:** Export signed forensic case bundles (hashes, raw JSON, visuals, model versions, PDF report) for collaborative investigations.

**Related Docs:** [limitations.md](limitations.md) · [proposed_system.md](proposed_system.md) · [PRD.md](../docs/PRD.md)
