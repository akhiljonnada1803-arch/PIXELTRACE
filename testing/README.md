# VERITAS Testing & Evaluation Suite

> **Phase:** Phase 4 (Member 4 — QA Infrastructure)  
> **Zero external dependencies** are required for `evaluation_metrics.py`, `test_runner.py`, and the stdlib QA suite (`test_qa_suite.py`). Running FastAPI/Pillow/HTTP endpoint tests requires `backend/.venv` with `backend/requirements.txt` installed (recommended **Python 3.12**).

---

## 1. Files

| File | Purpose | Dependencies |
|---|---|---|
| [test_cases.md](test_cases.md) | 18 structured test cases covering genuine, AI-gen, deepfake, splicing, copy-move, compressed, corrupted, unsupported, large, invalid API, missing weights, failure, missing heatmap, conflicts, and QA checks | None |
| [test_results.md](test_results.md) | Honest execution log separating passed, failed, blocked-by-env, and blocked-by-ML tests | None |
| [evaluation_metrics.py](evaluation_metrics.py) | Computes accuracy, precision, recall, F1 (macro/weighted/micro/per-class), confusion matrix, FPR, FNR; returns `None` on zero denominators | Python stdlib only |
| [test_runner.py](test_runner.py) | Runs VERITAS detector services or live HTTP `/api/analyze` over a dataset directory/manifest; exports JSON or CSV; never fabricates predictions | Python stdlib only (service mode uses `backend/app/schemas` Pydantic) |
| [test_qa_suite.py](test_qa_suite.py) | Automated `unittest` suite covering hashing, `FileStore`, `AnalysisStore`, `VeritasError`, schemas, contract alignment, detector stubs, `FusionService`, `evaluation_metrics`, and `test_runner` | Python stdlib + `pydantic`/`fastapi` (already installed); skips Pillow/HTTP tests cleanly with explicit notice if `PIL` is absent |

---

## 2. Commands

### Set up Python 3.12 environment (required for full FastAPI/Pillow/pytest run)

```powershell
# Confirm Python 3.12 is installed (install from python.org or winget first if absent)
py -3.12 --version

# Create isolated virtual environment inside backend/.venv
py -3.12 -m venv backend\.venv
backend\.venv\Scripts\python -m pip install --upgrade pip
backend\.venv\Scripts\pip install -r backend\requirements.txt
```

### Run existing backend foundation tests (requires `backend/.venv`)

```powershell
cd backend
.\.venv\Scripts\pytest -v
```

### Run Member 4 stdlib QA suite (works with current Python OR `backend/.venv`)

```powershell
python -m unittest discover -s testing -p "test_qa_suite.py" -v
```

### Run automated dataset evaluation runner

```powershell
# In-process detector service mode (handles unavailable stubs gracefully)
python testing\test_runner.py --dataset-dir data\eval --mode service --output testing\last_run.json --format json --compute-metrics

# Using an explicit CSV manifest (columns: image_path,label,category)
python testing\test_runner.py --dataset-dir data\eval --manifest data\eval\manifest.csv --mode service --output testing\last_run.csv --format csv

# Live HTTP API mode (start uvicorn first in another terminal)
python testing\test_runner.py --dataset-dir data\eval --mode api --base-url http://127.0.0.1:8000 --output testing\api_run.json --compute-metrics
```

### Recompute metrics from any saved JSON/CSV run

```powershell
python testing\evaluation_metrics.py testing\last_run.json --positive-label ai_generated
```
