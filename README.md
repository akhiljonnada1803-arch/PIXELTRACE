# PIXELTRACE — Digital Image Forensics & Authenticity Intelligence

Evidence-based digital image forensics platform that investigates AI generation, localized image manipulation, embedded provenance credentials, and traditional signal-processing inconsistencies — returning explainable assessments and downloadable PDF reports rather than a single black-box real/fake label.

## Key Capabilities

- **AI-Generated Image Detection** (`models/ai_detector/predictor.py`):
  - Primary model: **`bendavidsteel/openfake-swinv2-base`** (official temperature `T=2.0`, CC-BY-NC-4.0).
  - Optional local fallbacks: frozen `SigLIP2` UnivFD linear probe (`siglip2_probe/probe_head.npz`) and `Organika/sdxl-detector`.
- **Manipulation Detection & Localization** (`member2/src/inference.py` + `backend/app/detectors/manipulation_detector.py`):
  - Official GRIP-UNINA **TruFor** (`trufor.pth.tar`, strict checkpoint loading, CPU/CUDA).
  - Generates `manipulation_mask.png`, `manipulation_heatmap.png`, `manipulation_overlay.png`, `manipulation_confidence.png`, and multi-tier contoured **`manipulation_highlight.png`** with flagged anomaly area percentage.
- **Provenance & Traditional Digital Forensics** (`backend/app/forensics/`):
  - **SHA-256 hashing** for chain-of-custody integrity.
  - **C2PA Content Credentials** (`c2pa-python` SDK `0.92.9`) across multi-manifest chains (distinguishing `trainedAlgorithmicMedia`, `compositeWithTrainedAlgorithmicMedia`, and `digitalCapture`, while reporting local CA trust status honestly).
  - **EXIF, XMP (`APP1`), and PNG text-chunk** (`tEXt`/`iTXt`/`zTXt`/`caBX`) metadata extraction.
  - **Error Level Analysis (ELA)** & **JPEG compression / 8×8 blockiness** analysis.
  - **Upgraded Noise & Frequency Forensics** (`noise.py`): 3×3 Immerkaer high-frequency residual, smoothed-Sobel edge-masked sliding-window local variance, MAD/IQR robust z-score map, and Hann-windowed 2D FFT spectrum — exposing `noise.png`, `noise_residual.png`, `local_noise_variance.png`, `noise_inconsistency_map.png`, and `frequency_analysis.png`.
- **Explainable Evidence Fusion** (`backend/app/services/evidence_fusion.py`):
  - Separates ML predictions, C2PA provenance, metadata claims, and localized forensic evidence.
  - Groups correlated compression/ELA findings to avoid double-counting.
  - Downgrades conflicting TruFor global-vs-localized scores (`area_ratio >= 0.005`, `mean_score >= 0.70`) to `inconclusive` (`moderate` uncertainty) without modifying raw model outputs.
  - Distinguishes `compositeWithTrainedAlgorithmicMedia` (AI-edited/composite) from `trainedAlgorithmicMedia` (fully AI-generated), requiring independent pixel-level corroboration before setting `likely_manipulated`.
  - Never treats missing EXIF metadata as positive evidence of authenticity.
- **React 19 + TypeScript Dashboard** (`frontend/`):
  - Judge-friendly plain-English verdict summary with collapsible technical details, **Digital Origin Label (C2PA)** card, **Three.js 3D forensic surface viewer**, **zoomable noise & localization maps**, investigation history, model status, and fast cached PDF report viewing/downloading.
- **Fast PDF Investigation Reports** (`backend/app/services/report_service.py`):
  - ReportLab PDF generation with embedded print-resolution visualizations, thread locking, atomic writes, and caching.

## Project Structure

```text
PIXELTRACE/
├── backend/              # FastAPI API, SQLAlchemy/SQLite persistence, forensics, fusion, PDF reports, pytest suite
├── frontend/             # React 19 + TypeScript + Vite + Tailwind CSS v4 + Three.js dashboard (vercel.json)
├── models/ai_detector/   # AI-generation detector adapter & predictor (weights git-ignored)
├── member2/              # TruFor manipulation detector bridge & training pipeline (weights/repo git-ignored)
├── docs/                 # Architecture, PRD, integration contract, and deployment guide
├── data/                 # Runtime SQLite DB & uploads (git-ignored)
├── outputs/              # Generated ELA, noise, and TruFor localization artifacts (git-ignored)
└── reports/              # Generated PDF reports (git-ignored)
```

## Quickstart (Local Development)

### 1. Backend

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

API docs: `http://127.0.0.1:8000/docs`

> **Model Weights (not committed to Git):** Place local assets in `models/ai_detector/openfake_swinv2/` (`bendavidsteel/openfake-swinv2-base`) and `member2/model/weights/trufor.pth.tar` + `member2/model/TruFor_repo/` to enable live ML inference. If absent, the API honestly reports `unavailable` without fabricating scores.

### 2. Frontend

```powershell
cd frontend
npm install
Copy-Item .env.example .env
npm run dev -- --host 127.0.0.1 --port 5173
```

Open: `http://127.0.0.1:5173`

## API Endpoints

- `GET /api/health` — API, database, and model availability health check
- `GET /api/models/status` — Detector availability and expected weight files
- `POST /api/analyze` — Upload JPEG/PNG image (`?async_mode=true` supported)
- `GET /api/analysis` — Paginated investigation history
- `GET /api/analysis/{analysis_id}` — Full structured investigation result
- `GET /api/analysis/{analysis_id}/artifacts/{artifact_name}` — Retrieve forensic/localization PNGs
- `GET /api/analysis/{analysis_id}/report` — Generate/download PDF investigation report

## Testing & Verification

```powershell
# Backend test suite (38 tests)
cd backend
.\.venv\Scripts\python.exe -m pytest -v

# Frontend typecheck & production build
cd frontend
npm run typecheck
npm run build
```

## Deployment

See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for deploying the React frontend on **Vercel** (`frontend/vercel.json`) backed by a locally hosted FastAPI server exposed over **Cloudflare Tunnel**, including CORS (`FRONTEND_ORIGIN`, `CORS_ORIGIN_REGEX`), `VITE_API_BASE_URL`, and troubleshooting.

## Limitations & Licensing

- Automated forensic indicators and ML scores are probabilistic triage signals — **not** definitive or legal proof of authenticity or tampering.
- Messaging apps, social platforms, and screenshots routinely strip EXIF, XMP, and C2PA metadata.
- Local C2PA checks validate manifest structure and signature integrity; without a configured root CA trust list, issuer certificates are reported as untrusted (`signingCredential.untrusted`).
- `bendavidsteel/openfake-swinv2-base` (`CC-BY-NC-4.0`) and GRIP-UNINA TruFor are licensed for **non-commercial research/educational use**.

## Documentation

- [Deployment Guide](docs/DEPLOYMENT.md)
- [Model Integration Guide](MODEL_INTEGRATION.md)
- [Integration Contract](docs/integration_contract.md)
- [Architecture](docs/architecture.md)
