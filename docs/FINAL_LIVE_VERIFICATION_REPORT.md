# AeroTwin — Final Live Application Verification Report

> **Branch:** `SAHIL`  
> **Verification Date:** 2026-12-27  
> **Hardware:** Local CPU (`torch 2.11.0+cpu`, Python `3.10.0`, Node `v24.7.0`)

---

## 1. Commands Executed

```powershell
# Backend (outside sandbox for localhost socket binding)
$env:AEROTWIN_ARTIFACTS_ROOT="D:\AEROTWIN\artifacts\AeroTwin_Artifacts"
$env:DDE_BACKEND="pytorch"
Set-Location D:\AEROTWIN\backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

# Frontend (outside sandbox for localhost socket binding)
Set-Location D:\AEROTWIN\frontend
npx vite --port 5173 --host localhost
```

---

## 2. Backend Startup & Endpoint Verification (`http://127.0.0.1:8000`)

| Endpoint / Check | HTTP | Observed Result |
| :--- | :---: | :--- |
| `GET /` | `200` | Operational |
| `GET /health` | `200` | `status: "ok"`, `device: "cpu"`, `model_loaded: true`, `active_experiment_id: "AEROTWIN-PINN-EXP-002"` |
| `GET /experiments` | `200` | `5` checkpoints discovered |
| `GET /geometries` | `200` | `["synthetic_turbine_blade_demo"]` |
| `GET /model/info` | `200` | `AEROTWIN-PINN-EXP-002` |
| `POST /predict` `(0.05, 0.05, 5.0)` | `200` | `783.0393 K` |
| `POST /predict/grid` (`31×31`, `t=5.0s`) | `200` | `9.985 ms` |
| `POST /simulate` (`[0, 5, 10]`, `25×25`) | `200` | `3` frames returned |
| Out-of-domain `POST /predict` (`x=0.5`) | `422` | Rejected as expected |
| Missing experiment `POST /predict` | `404` | Rejected as expected |

---

## 3. Live Chrome Browser & WebGL Inspection (`http://localhost:5173/studio`)

### 3.1 Online Mode (FastAPI Running)
- **Console Errors & Warnings:** **`0` errors, `0` warnings** (`favicon.ico` `404` resolved).
- **Network Requests:** **`115/115` returned `200 OK`** (`/health`, `/experiments`, `/geometries`, `/model/info`, `/predict/grid`, and CORS preflights).
- **Three.js WebGL Rendering:** Clean framing with both blade tip and dark pedestal fitting comfortably inside the canvas with margins; smooth thermal vertex color transition from amber/rust midspan hotspot (`t=2.0s`) to muted olive/amber (`t=7.0s`).
- **Live Trained Predictions (`AEROTWIN-PINN-EXP-002`, `t=2.0s`):**
  - Overlay badge: `LIVE PINN · AEROTWIN-PINN-EXP-002` (panel badge: `Live PINN`)
  - `Tmin = 598.1 K`, `Tmax = 846.3 K`, `Tmean = 693.3 K`, latency `4.08 ms`
- **Geometry Profile & Provenance:** `synthetic_turbine_blade_demo` (DOM present; visually truncated with ellipsis in narrow card) and `Synthetic / Benchmark` badge clearly visible.
- **Experiment Switch (`AEROTWIN-PINN-EXP-001`, `t=2.0s`):** Fired `GET /model/info` + `POST /predict/grid`; updated badge to `LIVE PINN · AEROTWIN-PINN-EXP-001` (`Tmin = 594.8 K`, `Tmax = 846.5 K`, `Tmean = 693.4 K`, latency `1.52 ms`).
- **Reset & Playback (fixed scale `600–900 K`):**
  - `Reset` (`t = 0.00s`): `Tmin = 593.1 K`, `Tmax = 899.0 K`, `Tmean = 713.7 K`, `1.37 ms`.
  - `Start` (`t = 3.00s`): button switched to `Pause`, `Tmax = 823.3 K`, `Tmean = 684.6 K`, `1.96 ms`.
  - `Pause` (`t = 7.00s`): button returned to `Start`, `Tmax = 750.4 K`, `Tmean = 657.1 K`, `1.65 ms`.

### 3.2 Offline Mode (FastAPI Stopped)
- **Explicit Warning Banner:** Displayed `"FastAPI backend unavailable (Failed to fetch). Start uvicorn on port 8000 for live PINN inference."` with `Retry Connection`.
- **Fallback State:** Overlay badge switched to `DEMO · Procedural Blade Geometry`; panel badge `Offline`; `Tmin`/`Tmax`/`Tmean`/Latency all `"—"`; `Start` button disabled; experiment dropdown hidden.
- **`Retry Connection`:** Issued `GET http://localhost:8000/health` (`ERR_CONNECTION_REFUSED`) and remained cleanly in Offline state with no crash.
- **DevTools Issues:** **`0`** (fixed header search input `id`/`name` warning).

---

## 4. Errors Discovered & Fixes Applied

1. **`GET /favicon.ico [404]`:** Added inline SVG data-URI favicon in [index.html](file:///D:/AEROTWIN/frontend/index.html).
2. **Tight 3D Camera Framing:** Pulled camera back to `[4.4, 1.9, 4.6]` in [TurbineViewer.tsx](file:///D:/AEROTWIN/frontend/src/components/twin/TurbineViewer.tsx).
3. **Missing Form Field `id`/`name` Warnings:** Added `id`/`name` to `#time-slider` in [DigitalTwinStudioPage.tsx](file:///D:/AEROTWIN/frontend/src/pages/DigitalTwinStudioPage.tsx) and `#workspace-search` in [AppHeader.tsx](file:///D:/AEROTWIN/frontend/src/components/layout/AppHeader.tsx).

---

## 5. Remaining Limitations

- **Scientific Scope:** Trained checkpoints (`EXP-001`–`EXP-003`) are validated on synthetic 2D square-domain conduction benchmarks; real VKI `LS-94` turbine data (`10.5281/zenodo.18932994`) is not yet ingested or trained.
- **Minor UI Polish:** `synthetic_turbine_blade_demo` visually truncates with ellipsis in the right-hand card; React StrictMode triggers duplicate initial mount fetches in dev mode.
- **Deployment:** Not deployed to Docker or cloud.

---

## Final Verdict

**LIVE VERIFIED** *(End-to-end runtime verification passed across live FastAPI HTTP, React/Vite, Three.js WebGL, experiment switching, playback, and offline fallback with `0` runtime errors and `0` DevTools issues; scientific scope remains 2D synthetic benchmark data.)*
