# VERITAS — Digital Image Forensics & Authenticity Intelligence

Modular FastAPI backend foundation for investigating digital image authenticity (AI-generation detection, manipulation detection & localization, metadata & traditional forensics, evidence fusion, and PDF reporting).

## Structure

- `backend/` — FastAPI application, schemas, storage, services, and tests
- `models/` — Model weights and adapters (`ai_detector/`, `manipulation_detector/`)
- `frontend/` — React UI (planned)
- `docs/` — Architecture, PRD, and Shared Model Integration Contract
- `data/`, `outputs/`, `reports/` — Runtime storage (git-ignored)

## Quickstart (Backend)

```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

API docs: `http://127.0.0.1:8000/docs`

## Run Tests

```bash
cd backend
pytest
```

## Documentation

- [Integration Contract](docs/integration_contract.md)
- [Architecture](docs/architecture.md)
