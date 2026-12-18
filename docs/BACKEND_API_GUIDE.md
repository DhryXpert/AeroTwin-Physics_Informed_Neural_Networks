# AeroTwin — FastAPI PINN Inference Backend Guide

> **Working Branch:** `SAHIL`  
> **App Entrypoint:** `backend/app/main.py` (`app`)  
> **Interactive Swagger UI:** `http://localhost:8000/docs`

---

## 1. Architecture & Model Selection

The backend loads trained PyTorch PINN checkpoints produced by `scientific-ml` (or Colab Mode C ZIP exports) **once during FastAPI startup** (`lifespan`) and serves batched `torch.no_grad()` inference in Kelvin (`K`).

- **Metric-Driven Model Selection:** `PINNModelService` scans `<artifacts_root>/checkpoints/{best,latest}/*.pt` and `<artifacts_root>/experiments/*/validation_metrics.json`. It ranks validated full-field models by lowest measured `relative_l2` error (falling back gracefully if no checkpoint is present).
- **Consistent Normalization:** Input `(x, y, t)` normalization and output temperature denormalization are restored directly from the checkpoint's embedded `normalization` dictionary and `HeatPINN2D` buffers.

---

## 2. Installation & Running Locally

```powershell
# From D:\AEROTWIN
pip install -r backend\requirements.txt

# Optional environment overrides
$env:AEROTWIN_ARTIFACTS_ROOT = "D:\AEROTWIN\artifacts\AeroTwin_Artifacts"
# $env:AEROTWIN_EXPERIMENT_ID = "AEROTWIN-PINN-EXP-002"

# Start FastAPI with Swagger UI at http://127.0.0.1:8000/docs
cd backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

---

## 3. Endpoints & Example Requests

### `GET /` & `GET /health` & `GET /experiments` & `GET /model/info`
- `GET /health` returns API status, active device (`cpu` or `cuda`), `model_loaded`, and `active_experiment_id`.
- `GET /experiments` lists all discovered experiments with their measured validation metrics.
- `GET /model/info?experiment_id=...` returns network architecture, normalization bounds, material parameters, and training metadata.

### `POST /predict`
**Request:**
```json
{
  "x": [0.05, 0.02],
  "y": [0.05, 0.03],
  "t": [2.0, 5.0]
}
```
**Response (`200 OK`):**
```json
{
  "experiment_id": "AEROTWIN-PINN-EXP-002",
  "units": "K",
  "count": 2,
  "temperature_k": [781.94, 672.18],
  "inference_ms": 1.42,
  "device": "cpu"
}
```

### `POST /predict/grid`
```json
{
  "nx": 41,
  "ny": 41,
  "time_sec": 5.0
}
```

### `POST /simulate`
```json
{
  "time_steps": [0.0, 2.5, 5.0, 7.5, 10.0],
  "nx": 25,
  "ny": 25
}
```

---

## 4. Validation, CPU/GPU & Troubleshooting

- **Input Validation (`422`):** Rejects NaN/Inf, negative time values, mismatched coordinate array lengths, invalid grid dimensions (`< 2` or `> 200`), and coordinates outside the trained domain (`[0, 0.1] x [0, 0.1] x [0, 10]`).
- **Missing Checkpoints (`503`):** If `AEROTWIN_ARTIFACTS_ROOT` contains no `.pt` checkpoints, `/health` reports `"model_loaded": false` and inference endpoints return `503 Service Unavailable`.
- **CPU/GPU:** Uses `torch.cuda.is_available()` automatically via `compute_device()`, loading checkpoints with `map_location=self.device`.
