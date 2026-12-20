# AeroTwin — Deployment Readiness Guide

> **Status:** Deployment configuration prepared locally (not deployed to a live cloud environment).  
> **Working Branch:** `SAHIL`

---

## 1. Model Artifact Strategy (Critical)

Large PyTorch checkpoints (`*.pt`), training logs, and generated ZIP backups are intentionally **excluded from Git** via `.gitignore`. Before starting a deployed or containerized backend, provide trained artifacts via one of:

1. **Local volume mount** (used by `infrastructure/docker-compose.yml`): `./artifacts/AeroTwin_Artifacts:/app/artifacts/AeroTwin_Artifacts:ro`
2. **Manual transfer from Google Colab Mode C:** Download `*_backup.zip` from Colab, extract into `artifacts/AeroTwin_Artifacts/`, and verify SHA-256 digests.
3. **Cloud object store / persistent disk (Production):** Sync the `AeroTwin_Artifacts` directory into a mounted volume at `AEROTWIN_ARTIFACTS_ROOT`.

---

## 2. Environment Variables

### Backend (`backend/.env.example`)
| Variable | Default | Description |
| :--- | :--- | :--- |
| `AEROTWIN_ARTIFACTS_ROOT` | `../artifacts/AeroTwin_Artifacts` | Root directory containing `checkpoints/` and `experiments/` |
| `AEROTWIN_EXPERIMENT_ID` | *(auto-select best validated)* | Optional override to pin a specific checkpoint |
| `AEROTWIN_CORS_ORIGINS` | `http://localhost:5173,...` | Comma-separated allowed browser origins |

### Frontend (`frontend/.env.example`)
| Variable | Default | Description |
| :--- | :--- | :--- |
| `VITE_API_BASE_URL` | `http://localhost:8000` | Base URL for FastAPI inference backend |

---

## 3. Running Locally (Recommended Demo Setup)

```powershell
# Terminal 1 — FastAPI Backend
cd D:\AEROTWIN\backend
$env:AEROTWIN_ARTIFACTS_ROOT = "D:\AEROTWIN\artifacts\AeroTwin_Artifacts"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — React + Three.js Frontend
cd D:\AEROTWIN\frontend
npm run dev
```

Verify:
- Backend health: `http://127.0.0.1:8000/health`
- Swagger UI: `http://127.0.0.1:8000/docs`
- 3D Digital Twin Studio: `http://localhost:5173/studio`

---

## 4. Containerized Launch (Docker Compose)

*Note: Docker build/run has not been executed in this environment; verify Docker Desktop is installed before running:*

```bash
cd infrastructure
docker compose up --build
```
- Frontend served by Nginx at `http://localhost:8080`
- Backend served by Uvicorn at `http://localhost:8000`

---

## 5. Production Notes & Next Hardening Steps
- Put FastAPI behind a TLS-terminating reverse proxy (e.g., Nginx/Traefik/Cloud Run).
- Set `AEROTWIN_CORS_ORIGINS` strictly to your deployed frontend origin.
- Consider adding SPA fallback (`try_files $uri /index.html;`) to Nginx if users refresh deep routes like `/studio`.
- No authentication/rate-limiting layer is currently enabled on the inference endpoints.
