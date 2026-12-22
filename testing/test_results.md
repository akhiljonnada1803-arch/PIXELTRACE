# VERITAS Test Execution Results (Phase 4 Baseline)

> **Updated:** 2026-12-22  
> **Repository:** `PIXELTRACE` (commit `be481e1`, no production code modified)  
> **Python Tested:** `Python 3.14.6` (global interpreter; **Python 3.12 is NOT installed on this machine**)  
> **Honesty Rule:** Blocked tests are listed explicitly as **BLOCKED**, never as passed. No ML evaluation metrics exist yet because Members 1 and 2 have not delivered trained/integrated detectors.

---

## 1. Environment Check (Task 1)

- **Python 3.12 installed?** **No.**
  - `py -0p` output: `No installed Pythons found!`
  - `where.exe python`: `C:\Users\ganti\AppData\Local\Programs\Python\Python314\python.exe`
  - `where.exe python3.12 uv conda pyenv winget`: only `winget.exe` found; no `python3.12`, `uv`, `conda`, or `pyenv`.
- **`backend/.venv` created?** **Blocked** — Python 3.12 is not installed locally. We did **not** silently install Python 3.12 globally or substitute Python 3.14 without approval.
- **Global Python packages modified?** **No.**
- **Existing `backend/requirements.txt` status in current Python 3.14.6 environment:**
  - Installed: `fastapi 0.143.0`, `uvicorn 0.54.0`, `pydantic 2.14.0`, `pydantic-settings 2.16.2`, `python-multipart 0.0.33`, `httpx 0.28.1`
  - **Missing:** `pillow`, `pytest`

---

## 2. Automated Test Results Summary (Observed)

| Suite | Command | Total | Executed | Passed | Failed / Error | Blocked / Skipped |
|---|---|---:|---:|---:|---:|---:|
| `testing/test_qa_suite.py` | `python -m unittest discover -s PIXELTRACE/testing -p "test_qa_suite.py" -v` | 15 | 13 | **12** | **1** (`ERROR`) | **2** (`skipped` — `PIL` missing) |
| `testing/test_runner.py` (CLI smoke) | `python PIXELTRACE/testing/test_runner.py --dataset-dir PIXELTRACE/data/eval --mode service --compute-metrics` | 1 | 1 | **1** | 0 | 0 (`0` samples discovered; empty `metrics_by_task`) |
| `testing/` syntax check | `python -m compileall -q PIXELTRACE/testing` | 1 | 1 | **1** | 0 | 0 |
| `backend/tests/test_foundation.py` | `python -m pytest PIXELTRACE/backend/tests` | 5 | 0 | 0 | 0 | **5** (`pytest` & `pillow` missing) |
| ML Dataset Evaluation (`TC-01`–`TC-06`) | `test_runner.py` + `evaluation_metrics.py` | 6 | 0 | 0 | 0 | **6** (real Member 1/2 models & datasets pending) |

---

## 3. Detailed Results — `testing/test_qa_suite.py` (15 tests, 0.098s)

### Passed (12)
1. `test_detector_stubs_and_fusion_current_behavior` — **PASS**
2. `test_health_response_schema` — **PASS**
3. `test_integration_contract_matches_backend_schemas` — **PASS**
4. `test_report_service_stub_raises_501` — **PASS**
5. `test_veritas_error_hierarchy_codes` — **PASS**
6. `test_binary_metrics_exact_values` — **PASS**
7. `test_empty_and_zero_division_cases` — **PASS**
8. `test_evaluate_records_skips_unavailable_and_failed` — **PASS**
9. `test_file_store_blocks_parent_traversal` — **PASS**
10. `test_file_store_saves_original_and_working_copy` — **PASS**
11. `test_sha256_bytes_matches_hashlib` — **PASS**
12. `test_runner_discovers_handles_unavailable_and_exports` — **PASS**

### Failed / Error (1) — Genuine Backend Bug Reproduced (`AUD-009`)
1. `test_analysis_store_roundtrip_and_missing` — **ERROR** during temp-directory cleanup:
   ```text
   PermissionError: [WinError 32] The process cannot access the file because it is being used by another process: '...\veritas.db'
   ```
   - **Root cause (verified):** `backend/app/storage/analysis_store.py` uses `with self._connect() as conn:` without calling `conn.close()` (in Python `sqlite3`, `with conn:` commits/rolls back the transaction but leaves the file handle open).
   - **Action taken:** Left unpatched per Phase 4 rule (*do not modify production code or hide failures*). Assigned to **Member 3** (`AUD-009`).

### Skipped / Blocked by Missing Dependencies (2)
1. `test_rejects_empty_corrupted_and_gif` — **BLOCKED**: `Pillow (PIL) is not installed; requires backend/.venv (Python 3.12).`
2. `test_valid_jpeg_and_png_validation` — **BLOCKED**: `Pillow (PIL) is not installed; requires backend/.venv (Python 3.12).`

---

## 4. `test_runner.py` CLI Smoke Output (Observed)

```json
{
  "samples_discovered": 0,
  "records_written": 0,
  "output": "PIXELTRACE\\testing\\last_run.json",
  "status_counts": {}
}
```
Confirmed: handles missing `data/eval` gracefully, writes `result_count: 0`, `metrics_by_task: {}`, and fabricates zero predictions.

---

## 5. ML Evaluation Metrics

**Status:** `insufficient_data` — **No accuracy, precision, recall, F1, confusion matrix, FPR, or FNR values have been recorded yet.** Real metrics will be generated once Member 1 and Member 2 deliver runnable detectors and a labeled dataset manifest under `data/eval/`.
