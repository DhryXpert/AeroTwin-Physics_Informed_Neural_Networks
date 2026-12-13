# AeroTwin — REST API Specification

> **Project:** AeroTwin (Physics-Informed Neural Network Digital Twin)  
> **Base Path:** `/api/v1`  
> **Protocol:** HTTP/1.1+ JSON (Validated via Pydantic v2)  
> **Status:** API Contract Design (Planning Phase — Not Yet Implemented)

---

## 1. Conventions & Error Envelope

- **Units:** All physical inputs and outputs use strict SI units unless noted (`temperature_k` in Kelvin $\text{K}$, spatial coordinates in meters $\text{m}$, time in seconds $\text{s}$, $k$ in $\text{W/(m}\cdot\text{K)}$).
- **Identifiers:** UUID v4 strings for primary resources; integer sequence IDs for high-frequency `model_metrics` and `sensor_readings`.
- **Standard Error Response (`4xx` / `5xx`):**
```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "Thermal conductivity k must be strictly positive.",
    "details": [
      {"field": "physics_params.k_w_m_k", "issue": "Input should be greater than 0"}
    ]
  }
}
```

---

## 2. Project Management

### 2.1 Create Project — `POST /api/v1/projects`
**Request JSON:**
```json
{
  "name": "HP Turbine Stage 1 Midspan",
  "code": "HPT-STAGE1-2D",
  "description": "2D transient thermal digital twin for VKI LS-94 midspan cross-section."
}
```
**Response (`201 Created`):**
```json
{
  "id": "2c91a100-7712-4c11-8899-001122334455",
  "name": "HP Turbine Stage 1 Midspan",
  "code": "HPT-STAGE1-2D",
  "description": "2D transient thermal digital twin for VKI LS-94 midspan cross-section.",
  "status": "active",
  "created_at": "2026-12-13T05:30:00Z"
}
```

### 2.2 List / Get / Update / Archive Projects
- `GET /api/v1/projects?status=active&limit=20&offset=0`
- `GET /api/v1/projects/{project_id}`
- `PATCH /api/v1/projects/{project_id}`

---

## 3. Dataset Management

### 3.1 Upload / Register Dataset — `POST /api/v1/datasets`
Accepts `multipart/form-data` (file upload `.csv`, `.parquet`, `.npz`, `.h5`) plus JSON metadata (`project_id`, `name`, `source_type`, `license`).

**Response (`201 Created`):**
```json
{
  "id": "5b12c340-1122-4a99-bcde-998877665544",
  "project_id": "2c91a100-7712-4c11-8899-001122334455",
  "name": "LS94-Thermocouple-Run03",
  "source_type": "experimental",
  "file_format": "csv",
  "storage_uri": "datasets/processed/2c91a100/ls94_tc_run03.csv",
  "row_count": 4800,
  "schema_summary": {
    "columns": ["sensor_code", "coord_x", "coord_y", "time_sec", "temperature_k"],
    "temp_min_k": 598.4,
    "temp_max_k": 1142.8
  },
  "license": "CC-BY-4.0",
  "created_at": "2026-12-13T05:35:00Z"
}
```

### 3.2 List & Inspect Datasets
- `GET /api/v1/datasets?project_id={project_id}&source_type=experimental`
- `GET /api/v1/datasets/{dataset_id}` (returns metadata + summary stats + sample preview rows)
- `DELETE /api/v1/datasets/{dataset_id}`

---

## 4. Simulation Creation & Numerical Baseline

### 4.1 Create Simulation — `POST /api/v1/simulations`
**Request JSON:**
```json
{
  "project_id": "2c91a100-7712-4c11-8899-001122334455",
  "geometry_id": "11223344-5566-7788-99aa-bbccddeeff00",
  "dataset_id": null,
  "name": "Transient-Heating-CaseA",
  "scenario_type": "forward_transient",
  "solver_mode": "hybrid",
  "physics_params": {
    "rho_kg_m3": 8190.0,
    "cp_j_kg_k": 435.0,
    "k_w_m_k": 11.4,
    "q_source_w_m3": 0.0
  },
  "boundary_conditions": {
    "outer_airfoil": {"type": "robin", "h_w_m2_k": 1200.0, "t_inf_k": 1350.0},
    "cooling_channel": {"type": "robin", "h_w_m2_k": 2500.0, "t_inf_k": 650.0}
  },
  "initial_condition": {"type": "uniform", "t0_k": 600.0},
  "time_max_sec": 30.0
}
```
**Response (`201 Created`):**
```json
{
  "id": "8f3c2d10-4b71-4c9e-9c12-1a2b3c4d5e6f",
  "project_id": "2c91a100-7712-4c11-8899-001122334455",
  "name": "Transient-Heating-CaseA",
  "scenario_type": "forward_transient",
  "solver_mode": "hybrid",
  "status": "ready",
  "time_max_sec": 30.0,
  "created_at": "2026-12-13T05:40:00Z"
}
```

### 4.2 Run Numerical Baseline Solver — `POST /api/v1/simulations/{simulation_id}/baseline`
**Request JSON:**
```json
{
  "nx": 100,
  "ny": 100,
  "nt": 61,
  "method": "crank_nicolson"
}
```
**Response (`202 Accepted` / `200 OK`):**
```json
{
  "simulation_id": "8f3c2d10-4b71-4c9e-9c12-1a2b3c4d5e6f",
  "status": "completed",
  "runtime_ms": 842.5,
  "snapshot_count": 61,
  "t_min_k": 600.0,
  "t_max_k": 1214.3
}
```

---

## 5. Model Training & Status

### 5.1 Register PINN Model Config — `POST /api/v1/pinn-models`
Defines architecture (`mlp` / `fourier_mlp`), layer sizes, activation, loss weights, and `inverse_enabled`.

### 5.2 Launch Training Run — `POST /api/v1/training-runs`
**Request JSON:**
```json
{
  "simulation_id": "8f3c2d10-4b71-4c9e-9c12-1a2b3c4d5e6f",
  "pinn_model_id": "3e4f5a6b-7c8d-4e9f-8a1b-2c3d4e5f6a7b",
  "max_epochs": 10000,
  "optimizer_schedule": {"adam_epochs": 8000, "adam_lr": 0.001, "lbfgs_epochs": 2000},
  "random_seed": 42,
  "initial_k_guess": 15.0
}
```
**Response (`202 Accepted`):**
```json
{
  "id": "9a8b7c6d-5e4f-4321-8765-abcdef012345",
  "simulation_id": "8f3c2d10-4b71-4c9e-9c12-1a2b3c4d5e6f",
  "pinn_model_id": "3e4f5a6b-7c8d-4e9f-8a1b-2c3d4e5f6a7b",
  "status": "queued",
  "current_epoch": 0,
  "max_epochs": 10000,
  "device": "cuda:0"
}
```

### 5.3 Poll Training Status — `GET /api/v1/training-runs/{run_id}/status`
**Response (`200 OK`):**
```json
{
  "id": "9a8b7c6d-5e4f-4321-8765-abcdef012345",
  "status": "running",
  "optimizer_stage": "adam",
  "current_epoch": 5000,
  "max_epochs": 10000,
  "progress_pct": 50.0,
  "latest_metrics": {
    "total_loss": 0.000184,
    "pde_loss": 0.000042,
    "bc_loss": 0.000009,
    "ic_loss": 0.000005,
    "data_loss": null,
    "estimated_k": null,
    "relative_l2_error": 0.0118
  },
  "elapsed_sec": 34.2
}
```

### 5.4 Cancel Training — `POST /api/v1/training-runs/{run_id}/cancel`

---

## 6. Temperature Inference & Time-Series Predictions

### 6.1 Single-Slice or Point Inference — `POST /api/v1/inference/predict`
**Request JSON:**
```json
{
  "training_run_id": "9a8b7c6d-5e4f-4321-8765-abcdef012345",
  "mode": "grid_2d",
  "time_sec": 15.0,
  "grid": {"nx": 80, "ny": 80},
  "include_gradients": true
}
```
**Response (`200 OK`):**
```json
{
  "prediction_id": "a1b2c3d4-0001-4000-8000-000000000001",
  "training_run_id": "9a8b7c6d-5e4f-4321-8765-abcdef012345",
  "time_sec": 15.0,
  "inference_ms": 42.7,
  "summary": {
    "t_min_k": 634.1,
    "t_max_k": 1168.9,
    "t_mean_k": 891.4,
    "max_grad_t_k_m": 18420.5
  },
  "x_coords": [0.0, 0.001, "..."],
  "y_coords": [-0.02, -0.0195, "..."],
  "temperature_k": [[634.1, 636.8, "..."]],
  "grad_magnitude": [[4120.2, 4290.1, "..."]]
}
```

### 6.2 Time-Series Prediction Playback — `POST /api/v1/inference/timeseries`
**Request JSON:**
```json
{
  "training_run_id": "9a8b7c6d-5e4f-4321-8765-abcdef012345",
  "time_steps_sec": [0.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0],
  "grid": {"nx": 64, "ny": 64},
  "cache_snapshots": true
}
```
**Response (`200 OK`):**
```json
{
  "training_run_id": "9a8b7c6d-5e4f-4321-8765-abcdef012345",
  "total_inference_ms": 195.4,
  "frames": [
    {
      "time_sec": 0.0,
      "t_min_k": 599.8,
      "t_max_k": 600.4,
      "t_mean_k": 600.0,
      "snapshot_id": "f0010000-0000-4000-8000-000000000001"
    },
    {
      "time_sec": 30.0,
      "t_min_k": 681.2,
      "t_max_k": 1212.9,
      "t_mean_k": 948.6,
      "snapshot_id": "f0010000-0000-4000-8000-000000000007"
    }
  ]
}
```
*Note: Individual cached snapshot frames can be fetched via `GET /api/v1/snapshots/{snapshot_id}` for memory-efficient UI playback.*

---

## 7. Simulation Metrics, Sensor Data & Model History

### 7.1 Simulation Benchmarking Metrics — `GET /api/v1/simulations/{simulation_id}/metrics`
Compares PINN training runs against the simulation's FDM baseline.

**Response (`200 OK`):**
```json
{
  "simulation_id": "8f3c2d10-4b71-4c9e-9c12-1a2b3c4d5e6f",
  "baseline_runtime_ms": 842.5,
  "runs": [
    {
      "training_run_id": "9a8b7c6d-5e4f-4321-8765-abcdef012345",
      "model_name": "FourierMLP-4x64-Tanh",
      "relative_l2_error": 0.0118,
      "rmse_k": 8.42,
      "mae_k": 5.91,
      "max_abs_error_k": 24.3,
      "mean_pde_residual": 0.000042,
      "inference_ms": 42.7,
      "speedup_factor": 19.7
    }
  ]
}
```

### 7.2 Sensor Data & Residual Comparison
- `GET /api/v1/datasets/{dataset_id}/sensors?sensor_code=TC-LE-01&t_start=0&t_end=30`
- `GET /api/v1/simulations/{simulation_id}/sensor-comparison?training_run_id={run_id}`

**Response (`200 OK`):**
```json
{
  "simulation_id": "8f3c2d10-4b71-4c9e-9c12-1a2b3c4d5e6f",
  "training_run_id": "9a8b7c6d-5e4f-4321-8765-abcdef012345",
  "sensor_rmse_k": 4.15,
  "sensors": [
    {
      "sensor_code": "TC-LE-01",
      "coord_x": 0.002,
      "coord_y": 0.000,
      "series": [
        {"time_sec": 0.0, "observed_k": 601.2, "predicted_k": 600.1, "abs_error_k": 1.1},
        {"time_sec": 15.0, "observed_k": 1142.8, "predicted_k": 1139.4, "abs_error_k": 3.4}
      ]
    }
  ]
}
```

### 7.3 Model & Training History
- `GET /api/v1/training-runs?project_id={project_id}&status=completed&limit=50`
- `GET /api/v1/training-runs/{run_id}/metrics?stride=10` (full epoch-by-epoch loss & $\hat{k}$ trajectory)
- `GET /api/v1/pinn-models/{model_id}/history`
