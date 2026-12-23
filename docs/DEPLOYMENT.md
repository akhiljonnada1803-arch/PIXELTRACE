# PIXELTRACE Deployment Guide (Option 1: Vercel + Cloudflare Tunnel)

This deployment keeps the **FastAPI backend + ML models** running locally on your machine (no 512 MB cloud OOM limits, no uploading ~600 MB of git-ignored weights) while serving the **React frontend** globally on **Vercel**.

```text
Browser  --->  Vercel (React/Vite SPA)
                  |
                  |  HTTPS (VITE_API_BASE_URL)
                  v
            Cloudflare Tunnel (https://<random>.trycloudflare.com)
                  |
                  v
            Local FastAPI (http://127.0.0.1:8000)
              - OpenFake SwinV2-base (models/ai_detector/openfake_swinv2/)
              - TruFor (member2/model/weights/trufor.pth.tar)
              - C2PA (c2pa-python), ELA, Noise, Compression, SHA-256
              - SQLite + outputs/ + reports/
```

---

## 1. Prerequisites

- Python venv ready at `backend\.venv` with `backend/requirements.txt` (including `c2pa-python>=0.39.0`).
- Local model weights in place (never commit these to Git):
  - `models/ai_detector/openfake_swinv2/model.safetensors` (+ config/preprocessor files)
  - `member2/model/weights/trufor.pth.tar` + `member2/model/TruFor_repo/`
- Node.js 18+ and a GitHub/Vercel account.
- `cloudflared` CLI:
  ```powershell
  winget install --id Cloudflare.cloudflared
  ```

---

## 2. Configure & Start Local FastAPI Backend

Copy `backend\.env.example` to `backend\.env` (git-ignored) and set your Vercel frontend URL once deployed:

```env
MODEL_DEVICE=cpu
MAX_UPLOAD_SIZE_MB=15
MAX_IMAGE_PIXELS=25000000
RETENTION_DAYS=30
CORS_ORIGINS=["http://localhost:3000","http://localhost:5173","http://127.0.0.1:3000","http://127.0.0.1:5173"]
FRONTEND_ORIGIN=https://<your-project>.vercel.app
# Optional for Vercel preview deployments:
# CORS_ORIGIN_REGEX=^https://<your-project>-[a-z0-9-]+\.vercel\.app$
```

Start the backend from `backend/`:

```powershell
cd "c:\PROJECTS\Infinity Hackathon\backend"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Verify locally:
- `http://127.0.0.1:8000/api/health` → `database: "ok"`, `ai_detector: true`, `manipulation_detector: true`
- `http://127.0.0.1:8000/api/models/status`

*(Binding to `127.0.0.1` keeps the server local-only except through Cloudflare Tunnel.)*

---

## 3. Start Cloudflare Tunnel

In a second PowerShell window:

```powershell
cloudflared tunnel --url http://127.0.0.1:8000
```

Copy the printed HTTPS URL, e.g. `https://example-words.trycloudflare.com` (no trailing slash).

Verify externally:

```powershell
curl https://<your-tunnel>.trycloudflare.com/api/health
```

> **Note:** Quick tunnels (`trycloudflare.com`) assign a **new URL every time you restart `cloudflared`**. If it restarts, update `VITE_API_BASE_URL` in Vercel and redeploy the frontend. Keep both terminals open during your demo.

---

## 4. Deploy Frontend to Vercel

1. Push your committed code (never model weights or `.env` files) to GitHub after reviewing `git status`.
2. In Vercel: **Add New → Project** → import the repository.
3. Configure project settings:
   - **Framework Preset:** `Vite`
   - **Root Directory:** `frontend`
   - **Build Command:** `npm run build`
   - **Output Directory:** `dist`
4. Add Environment Variable in Vercel (**Production** and **Preview** if used):
   - `VITE_API_BASE_URL` = `https://<your-tunnel>.trycloudflare.com` *(no trailing slash)*
5. Click **Deploy**. `frontend/vercel.json` handles SPA fallback routing so refreshing `/analysis/<id>` or `/analysis/<id>/report` works instead of returning 404.
6. Copy your live Vercel URL (`https://<your-project>.vercel.app`), put it into `FRONTEND_ORIGIN` in `backend/.env`, and restart FastAPI so CORS allows requests from Vercel.

Optional Vercel CLI deploy from `frontend/`:

```powershell
npm i -g vercel
cd "c:\PROJECTS\Infinity Hackathon\frontend"
vercel --prod
```

---

## 5. Required Environment Variables Checklist

### Backend (`backend/.env` — never commit)
| Variable | Example | Required | Purpose |
|---|---|---|---|
| `FRONTEND_ORIGIN` | `https://pixeltrace.vercel.app` | Yes (prod) | Exact Vercel origin(s) allowed by CORS (comma-separated supported) |
| `CORS_ORIGINS` | `["http://localhost:5173",...]` | Local default | Local dev origins |
| `CORS_ORIGIN_REGEX` | `^https://pixeltrace-[a-z0-9-]+\.vercel\.app$` | Optional | Preview deployment CORS matching (do not use `.*`) |
| `MODEL_DEVICE` | `auto` / `cpu` / `cuda` | Optional | Inference device |
| `MAX_UPLOAD_SIZE_MB` | `15` | Optional | Enforced upload size limit |
| `MAX_IMAGE_PIXELS` | `25000000` | Optional | Decompression bomb protection |
| `RETENTION_DAYS` | `30` | Optional | Artifact/DB retention (`0` disables) |

### Frontend (Vercel Project Settings → Environment Variables)
| Variable | Example | Required | Purpose |
|---|---|---|---|
| `VITE_API_BASE_URL` | `https://<tunnel>.trycloudflare.com` | Yes (prod) | Backend API base URL (baked at build time; no trailing slash) |

---

## 6. Security & Reliability Notes

- Do **not** set `CORS_ORIGINS=["*"]` with credentials enabled.
- File validation (JPEG/PNG magic bytes), `MAX_UPLOAD_SIZE_MB`, `MAX_IMAGE_PIXELS`, safe path resolution, and UUID analysis ID checks stay enforced.
- Model weights (`openfake_swinv2/`, `siglip2/`, `trufor.pth.tar`), `backend/.env`, `data/`, `outputs/`, and `reports/` remain git-ignored.
- Model licenses: `bendavidsteel/openfake-swinv2-base` and GRIP-UNINA TruFor are non-commercial research licenses (`CC-BY-NC-4.0` / research use).

---

## 7. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Browser says *"Unable to reach PIXELTRACE backend"* | Tunnel closed, wrong URL, or CORS blocked | Check both `uvicorn` and `cloudflared` terminals; verify `FRONTEND_ORIGIN` in `backend/.env` exactly matches the Vercel URL (no trailing `/`), and restart `uvicorn`. |
| CORS error in browser DevTools | `FRONTEND_ORIGIN` missing or mismatch | Add exact `https://...vercel.app` to `FRONTEND_ORIGIN` and restart FastAPI. |
| Refreshing `/analysis/<id>` gives 404 on Vercel | Missing SPA rewrite | Confirm `frontend/vercel.json` is committed and Root Directory is set to `frontend`. |
| `ai_detector: false` on `/api/health` | Missing weights or `predictor.py` | Confirm `models/ai_detector/openfake_swinv2/model.safetensors` and `models/ai_detector/predictor.py` exist. |
| `413 Payload Too Large` | Image > `MAX_UPLOAD_SIZE_MB` | Compress/resize image under 15 MB or adjust `MAX_UPLOAD_SIZE_MB`. |
| PDF report or analyze request times out | Slow CPU run or large file | Keep `openfake-swinv2-base` loaded (first run warms cache); confirm no sleeping laptop/Wi-Fi drop. |
