# AeroTwin — Database Schema Specification

> **Project:** AeroTwin (Physics-Informed Neural Network Digital Twin)  
> **Engines:** SQLite 3.x (Local Development) / PostgreSQL 16 (Production) via SQLAlchemy 2.0 + Alembic  
> **Status:** Schema Design (Planning Phase — Not Yet Implemented)

---

## 1. Design Principles

1. **No Large Numerical Blobs in SQL:** Multi-dimensional temperature fields $T(x, y, t)$, mesh coordinates, and PyTorch model checkpoints (`.pt`) are stored in file/object storage (`datasets/`, `models/`, `artifacts/`). Relational tables store only **URI pointers, SHA-256 checksums, array shapes, and scalar summary statistics**.
2. **Dual-Engine Portability:** Column types use SQLAlchemy abstractions that map cleanly to both SQLite and PostgreSQL (e.g., UUID strings `CHAR(36)` / native `UUID`, `JSON` / `JSONB`, ISO-8601 `TIMESTAMP WITH TIME ZONE`).
3. **Full Experiment Lineage:** Every `Prediction` and `SimulationSnapshot` traces cleanly back through `TrainingRun` $\rightarrow$ `PINNModel` + `Simulation` $\rightarrow$ `Geometry` / `Dataset` $\rightarrow$ `TurbineModel` $\rightarrow$ `Project`.

---

## 2. Entity-Relationship Diagram

```mermaid
erDiagram
    USERS ||--o{ PROJECTS : owns
    PROJECTS ||--o{ TURBINE_MODELS : contains
    PROJECTS ||--o{ DATASETS : contains
    PROJECTS ||--o{ SIMULATIONS : contains
    PROJECTS ||--o{ PINN_MODELS : contains

    TURBINE_MODELS ||--o{ GEOMETRIES : defines
    GEOMETRIES ||--o{ SIMULATIONS : bounds
    DATASETS ||--o{ SENSOR_READINGS : stores
    DATASETS ||--o{ SIMULATIONS : calibrates

    SIMULATIONS ||--o{ TRAINING_RUNS : executes
    PINN_MODELS ||--o{ TRAINING_RUNS : trains
    TRAINING_RUNS ||--o{ MODEL_METRICS : logs
    TRAINING_RUNS ||--o{ PREDICTIONS : generates
    TRAINING_RUNS ||--o{ SIMULATION_SNAPSHOTS : exports
    SIMULATIONS ||--o{ SIMULATION_SNAPSHOTS : baselines

    USERS {
        uuid id PK
        string email UK
        string full_name
        string role
        boolean is_active
        timestamp created_at
    }
    PROJECTS {
        uuid id PK
        uuid owner_id FK
        string name
        string code UK
        string description
        string status
        timestamp created_at
    }
    TURBINE_MODELS {
        uuid id PK
        uuid project_id FK
        string name
        string blade_family
        string material_alloy
        float default_rho
        float default_cp
        float default_k
    }
    GEOMETRIES {
        uuid id PK
        uuid turbine_model_id FK
        string name
        int dimension
        string file_format
        string mesh_uri
        json domain_bounds
    }
    DATASETS {
        uuid id PK
        uuid project_id FK
        string name
        string source_type
        string file_format
        string storage_uri
        string sha256
        int row_count
        json schema_summary
    }
    SENSOR_READINGS {
        bigint id PK
        uuid dataset_id FK
        string sensor_code
        float coord_x
        float coord_y
        float coord_z
        float time_sec
        float temperature_k
        float quality_flag
    }
    SIMULATIONS {
        uuid id PK
        uuid project_id FK
        uuid geometry_id FK
        uuid dataset_id FK
        string name
        string scenario_type
        string solver_mode
        json physics_params
        json boundary_conditions
        json initial_condition
        float time_max_sec
        string status
    }
    PINN_MODELS {
        uuid id PK
        uuid project_id FK
        string name
        string architecture_type
        json network_config
        json loss_weights
        boolean inverse_enabled
        timestamp created_at
    }
    TRAINING_RUNS {
        uuid id PK
        uuid simulation_id FK
        uuid pinn_model_id FK
        string status
        int max_epochs
        int current_epoch
        string device
        string checkpoint_uri
        float estimated_k
        float final_total_loss
        timestamp started_at
        timestamp completed_at
    }
    MODEL_METRICS {
        bigint id PK
        uuid training_run_id FK
        int epoch
        float total_loss
        float pde_loss
        float bc_loss
        float ic_loss
        float data_loss
        float estimated_k
        float relative_l2_error
    }
    PREDICTIONS {
        uuid id PK
        uuid training_run_id FK
        string query_type
        json query_bounds
        float t_min_k
        float t_max_k
        float t_mean_k
        float inference_ms
        string output_uri
        timestamp created_at
    }
    SIMULATION_SNAPSHOTS {
        uuid id PK
        uuid simulation_id FK
        uuid training_run_id FK
        string source_kind
        float time_sec
        string array_uri
        json array_shape
        float t_min_k
        float t_max_k
        float max_grad_t
    }
```

---

## 3. Table Definitions

### 3.1 `users`
Stores platform users and role assignments for RBAC.

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | `UUID` | PK | Unique user identifier |
| `email` | `VARCHAR(255)` | UNIQUE, NOT NULL | Login email |
| `full_name` | `VARCHAR(120)` | NOT NULL | Display name |
| `password_hash` | `VARCHAR(255)` | NOT NULL | Argon2/bcrypt hash (unused in local single-user dev bypass) |
| `role` | `VARCHAR(32)` | NOT NULL | `admin`, `simulation_engineer`, `research_scientist`, `viewer` |
| `is_active` | `BOOLEAN` | NOT NULL, DEFAULT `true` | Account status |
| `created_at` | `TIMESTAMP` | NOT NULL | Creation timestamp (UTC) |

### 3.2 `projects`
Top-level workspace container scoping turbines, datasets, simulations, and models.

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | `UUID` | PK | Unique project identifier |
| `owner_id` | `UUID` | FK $\rightarrow$ `users.id`, NOT NULL | Project owner |
| `name` | `VARCHAR(150)` | NOT NULL | Human-readable project title |
| `code` | `VARCHAR(48)` | UNIQUE, NOT NULL | Short slug (e.g., `HPT-STAGE1-2D`) |
| `description` | `TEXT` | NULLABLE | Engineering summary |
| `status` | `VARCHAR(24)` | NOT NULL, DEFAULT `'active'` | `active`, `archived` |
| `created_at` | `TIMESTAMP` | NOT NULL | Creation timestamp |
| `updated_at` | `TIMESTAMP` | NOT NULL | Last modification timestamp |

### 3.3 `turbine_models`
Catalogs blade designs and nominal superalloy thermal properties.

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | `UUID` | PK | Unique turbine model identifier |
| `project_id` | `UUID` | FK $\rightarrow$ `projects.id`, NOT NULL | Parent project |
| `name` | `VARCHAR(120)` | NOT NULL | E.g., `VKI-LS94-Airfoil` |
| `blade_family` | `VARCHAR(64)` | NOT NULL | E.g., `High-Pressure Turbine Vane` |
| `material_alloy` | `VARCHAR(80)` | NOT NULL | E.g., `Inconel 718` |
| `default_rho` | `FLOAT` | NOT NULL | Density $\rho$ ($\text{kg/m}^3$) |
| `default_cp` | `FLOAT` | NOT NULL | Specific heat $c_p$ ($\text{J/(kg}\cdot\text{K)}$) |
| `default_k` | `FLOAT` | NOT NULL | Thermal conductivity $k$ ($\text{W/(m}\cdot\text{K)}$) |
| `created_at` | `TIMESTAMP` | NOT NULL | Creation timestamp |

### 3.4 `geometries`
Stores domain bounds and references to 2D cross-section polygons or 3D display meshes.

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | `UUID` | PK | Unique geometry identifier |
| `turbine_model_id` | `UUID` | FK $\rightarrow$ `turbine_models.id`, NOT NULL | Parent turbine design |
| `name` | `VARCHAR(120)` | NOT NULL | E.g., `Midspan-2D-Slice-v1` |
| `dimension` | `SMALLINT` | NOT NULL | `2` (MVP 2D) or `3` (3D extension / display mesh) |
| `file_format` | `VARCHAR(16)` | NOT NULL | `json`, `csv`, `glb`, `stl` |
| `mesh_uri` | `VARCHAR(512)` | NOT NULL | Relative path or object URI to geometry file |
| `domain_bounds` | `JSON` | NOT NULL | E.g., `{"x_min": 0.0, "x_max": 0.08, "y_min": -0.02, "y_max": 0.02}` |
| `created_at` | `TIMESTAMP` | NOT NULL | Creation timestamp |

### 3.5 `datasets`
Registry of external, CFD-derived, or synthetic thermal/sensor datasets stored on disk.

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | `UUID` | PK | Unique dataset identifier |
| `project_id` | `UUID` | FK $\rightarrow$ `projects.id`, NOT NULL | Parent project |
| `name` | `VARCHAR(150)` | NOT NULL | Dataset display name |
| `source_type` | `VARCHAR(24)` | NOT NULL | `experimental`, `cfd_generated`, `synthetic` |
| `file_format` | `VARCHAR(16)` | NOT NULL | `csv`, `parquet`, `npz`, `h5` |
| `storage_uri` | `VARCHAR(512)` | NOT NULL | File path / object URI |
| `sha256` | `CHAR(64)` | NOT NULL | Integrity checksum |
| `row_count` | `BIGINT` | NOT NULL | Number of records/samples |
| `schema_summary` | `JSON` | NOT NULL | Column names, min/max ranges, units |
| `license` | `VARCHAR(64)` | NULLABLE | Source dataset license (e.g., `CC-BY-4.0`) |
| `created_at` | `TIMESTAMP` | NOT NULL | Ingestion timestamp |

### 3.6 `sensor_readings`
Indexed sparse sensor time-series rows for fast query/overlay (for compact sensor logs; large dense CFD grids stay in `datasets.storage_uri`).

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | `BIGINT` | PK (Auto-increment) | Row identifier |
| `dataset_id` | `UUID` | FK $\rightarrow$ `datasets.id`, NOT NULL | Parent sensor dataset |
| `sensor_code` | `VARCHAR(48)` | NOT NULL | Thermocouple/pyrometer ID (e.g., `TC-LE-01`) |
| `coord_x` | `FLOAT` | NOT NULL | $x$ coordinate ($\text{m}$) |
| `coord_y` | `FLOAT` | NOT NULL | $y$ coordinate ($\text{m}$) |
| `coord_z` | `FLOAT` | NULLABLE | Optional $z$ coordinate ($\text{m}$) |
| `time_sec` | `FLOAT` | NOT NULL | Timestamp relative to cycle start ($\text{s}$) |
| `temperature_k` | `FLOAT` | NOT NULL | Measured temperature ($\text{K}$) |
| `quality_flag` | `SMALLINT` | NOT NULL, DEFAULT `1` | `1=valid`, `0=suspect/dropout` |

### 3.7 `simulations`
Defines a physical thermal problem setup (governing parameters, BCs, ICs, time horizon).

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | `UUID` | PK | Unique simulation identifier |
| `project_id` | `UUID` | FK $\rightarrow$ `projects.id`, NOT NULL | Parent project |
| `geometry_id` | `UUID` | FK $\rightarrow$ `geometries.id`, NOT NULL | Target spatial domain |
| `dataset_id` | `UUID` | FK $\rightarrow$ `datasets.id`, NULLABLE | Optional sensor/validation dataset |
| `name` | `VARCHAR(150)` | NOT NULL | Simulation scenario name |
| `scenario_type` | `VARCHAR(32)` | NOT NULL | `forward_transient`, `sparse_sensor`, `inverse_conductivity` |
| `solver_mode` | `VARCHAR(24)` | NOT NULL | `pinn`, `fdm_baseline`, `hybrid` |
| `physics_params` | `JSON` | NOT NULL | `{"rho": 8190, "cp": 435, "k": 11.4, "q_source": 0.0}` |
| `boundary_conditions` | `JSON` | NOT NULL | Structured BCs per edge/zone (Dirichlet/Neumann/Robin) |
| `initial_condition` | `JSON` | NOT NULL | Initial temperature $T_0(x, y)$ specification |
| `time_max_sec` | `FLOAT` | NOT NULL | End of simulation window $t_{\max}$ ($\text{s}$) |
| `status` | `VARCHAR(24)` | NOT NULL | `draft`, `ready`, `running`, `completed`, `failed` |
| `created_at` | `TIMESTAMP` | NOT NULL | Creation timestamp |

### 3.8 `pinn_models`
Reusable PINN architecture and training configuration templates.

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | `UUID` | PK | Unique model configuration ID |
| `project_id` | `UUID` | FK $\rightarrow$ `projects.id`, NOT NULL | Parent project |
| `name` | `VARCHAR(120)` | NOT NULL | E.g., `FourierMLP-4x64-Tanh` |
| `architecture_type` | `VARCHAR(32)` | NOT NULL | `mlp`, `fourier_mlp`, `resnet_pinn` |
| `network_config` | `JSON` | NOT NULL | `{"layers": [3, 64, 64, 64, 64, 1], "activation": "tanh"}` |
| `loss_weights` | `JSON` | NOT NULL | `{"pde": 1.0, "bc": 10.0, "ic": 10.0, "data": 5.0}` |
| `sampling_config` | `JSON` | NOT NULL | Collocation counts & sampling method (`sobol`, `lhs`) |
| `inverse_enabled` | `BOOLEAN` | NOT NULL, DEFAULT `false` | Whether $\hat{k}$ is a trainable parameter |
| `created_at` | `TIMESTAMP` | NOT NULL | Creation timestamp |

### 3.9 `training_runs`
Tracks execution state, device info, checkpoint URI, and final summary of a specific training job.

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | `UUID` | PK | Unique training run ID |
| `simulation_id` | `UUID` | FK $\rightarrow$ `simulations.id`, NOT NULL | Associated simulation |
| `pinn_model_id` | `UUID` | FK $\rightarrow$ `pinn_models.id`, NOT NULL | PINN architecture used |
| `status` | `VARCHAR(24)` | NOT NULL | `queued`, `running`, `completed`, `cancelled`, `failed` |
| `optimizer_stage` | `VARCHAR(24)` | NOT NULL, DEFAULT `'adam'` | `adam`, `lbfgs` |
| `max_epochs` | `INTEGER` | NOT NULL | Configured total iterations |
| `current_epoch` | `INTEGER` | NOT NULL, DEFAULT `0` | Latest completed epoch |
| `random_seed` | `INTEGER` | NOT NULL | Reproducibility seed |
| `device` | `VARCHAR(24)` | NOT NULL | `cpu`, `cuda:0` |
| `checkpoint_uri` | `VARCHAR(512)` | NULLABLE | Path/URI to saved `.pt` weights |
| `norm_bounds` | `JSON` | NULLABLE | Input/output scaling bounds used during training |
| `estimated_k` | `FLOAT` | NULLABLE | Final inferred $\hat{k}$ (inverse mode) |
| `final_total_loss` | `FLOAT` | NULLABLE | Final total loss value |
| `relative_l2_error` | `FLOAT` | NULLABLE | Validation Relative $L_2$ vs. baseline/test sensors |
| `error_message` | `TEXT` | NULLABLE | Failure trace summary if `failed` |
| `started_at` | `TIMESTAMP` | NULLABLE | Execution start timestamp |
| `completed_at` | `TIMESTAMP` | NULLABLE | Execution finish timestamp |

### 3.10 `model_metrics`
Per-epoch (or per-$N$-epoch) training telemetry for loss curves and inverse parameter convergence.

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | `BIGINT` | PK (Auto-increment) | Metric row ID |
| `training_run_id` | `UUID` | FK $\rightarrow$ `training_runs.id`, NOT NULL | Parent training run |
| `epoch` | `INTEGER` | NOT NULL | Epoch index |
| `total_loss` | `FLOAT` | NOT NULL | Weighted sum $\mathcal{L}_{\text{total}}$ |
| `pde_loss` | `FLOAT` | NOT NULL | Mean squared PDE residual $\mathcal{L}_{\text{PDE}}$ |
| `bc_loss` | `FLOAT` | NOT NULL | Boundary condition MSE $\mathcal{L}_{\text{BC}}$ |
| `ic_loss` | `FLOAT` | NOT NULL | Initial condition MSE $\mathcal{L}_{\text{IC}}$ |
| `data_loss` | `FLOAT` | NULLABLE | Sensor data MSE $\mathcal{L}_{\text{data}}$ |
| `estimated_k` | `FLOAT` | NULLABLE | Inverse $\hat{k}$ at this epoch |
| `relative_l2_error` | `FLOAT` | NULLABLE | Periodic validation $L_2$ error |
| `recorded_at` | `TIMESTAMP` | NOT NULL | Timestamp |

### 3.11 `predictions`
Audit log of inference queries served by a trained PINN checkpoint.

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | `UUID` | PK | Unique prediction ID |
| `training_run_id` | `UUID` | FK $\rightarrow$ `training_runs.id`, NOT NULL | Trained model run used |
| `query_type` | `VARCHAR(24)` | NOT NULL | `point`, `grid_2d`, `timeseries_2d` |
| `query_bounds` | `JSON` | NOT NULL | Requested spatial resolution & time steps |
| `t_min_k` | `FLOAT` | NOT NULL | Minimum predicted temperature ($\text{K}$) |
| `t_max_k` | `FLOAT` | NOT NULL | Maximum predicted temperature ($\text{K}$) |
| `t_mean_k` | `FLOAT` | NOT NULL | Mean predicted temperature ($\text{K}$) |
| `inference_ms` | `FLOAT` | NOT NULL | Model forward-pass latency ($\text{ms}$) |
| `output_uri` | `VARCHAR(512)` | NULLABLE | Optional `.npz` output file path |
| `created_at` | `TIMESTAMP` | NOT NULL | Query timestamp |

### 3.12 `simulation_snapshots`
Indexed temporal slices linking pre-computed FDM baselines or cached PINN time-series `.npz` arrays for fast UI scrubbing.

| Column | Type | Constraints | Description |
| :--- | :--- | :--- | :--- |
| `id` | `UUID` | PK | Unique snapshot ID |
| `simulation_id` | `UUID` | FK $\rightarrow$ `simulations.id`, NOT NULL | Associated simulation |
| `training_run_id` | `UUID` | FK $\rightarrow$ `training_runs.id`, NULLABLE | Null if generated by numerical baseline |
| `source_kind` | `VARCHAR(24)` | NOT NULL | `pinn_prediction`, `fdm_baseline`, `error_map` |
| `time_sec` | `FLOAT` | NOT NULL | Physical time slice $t$ ($\text{s}$) |
| `array_uri` | `VARCHAR(512)` | NOT NULL | Path/URI to `.npz` field slice |
| `array_shape` | `JSON` | NOT NULL | E.g., `[100, 100]` |
| `t_min_k` | `FLOAT` | NOT NULL | Slice minimum $T$ ($\text{K}$) |
| `t_max_k` | `FLOAT` | NOT NULL | Slice maximum $T$ ($\text{K}$) |
| `max_grad_t` | `FLOAT` | NULLABLE | Peak $|\nabla T|$ ($\text{K/m}$) |
| `created_at` | `TIMESTAMP` | NOT NULL | Creation timestamp |

---

## 4. Indexing Strategy

1. **Foreign Key & Workspace Scoping Indexes:**
   - `ix_projects_owner_id` on `projects(owner_id)`
   - `ix_simulations_project_status` on `simulations(project_id, status)`
   - `ix_training_runs_sim_status` on `training_runs(simulation_id, status)`
2. **Time-Series & Telemetry Indexes:**
   - `ix_model_metrics_run_epoch` (UNIQUE) on `model_metrics(training_run_id, epoch)` — guarantees O(log N) loss curve queries and idempotent epoch logging.
   - `ix_sensor_readings_dataset_time` on `sensor_readings(dataset_id, time_sec)` and `(dataset_id, sensor_code, time_sec)` — accelerates playback window filtering and per-sensor comparison.
   - `ix_snapshots_sim_time` on `simulation_snapshots(simulation_id, source_kind, time_sec)` — enables sub-10ms lookup during Digital Twin playback scrubbing.

---

## 5. Example Records

### Example `simulations` Record
```json
{
  "id": "8f3c2d10-4b71-4c9e-9c12-1a2b3c4d5e6f",
  "project_id": "2c91a100-7712-4c11-8899-001122334455",
  "geometry_id": "11223344-5566-7788-99aa-bbccddeeff00",
  "dataset_id": null,
  "name": "HPT-Blade-Transient-Heating-CaseA",
  "scenario_type": "forward_transient",
  "solver_mode": "pinn",
  "physics_params": {
    "rho_kg_m3": 8190.0,
    "cp_j_kg_k": 435.0,
    "k_w_m_k": 11.4,
    "q_source_w_m3": 0.0
  },
  "boundary_conditions": {
    "leading_edge": {"type": "robin", "h_w_m2_k": 1200.0, "t_inf_k": 1350.0},
    "trailing_edge": {"type": "robin", "h_w_m2_k": 850.0, "t_inf_k": 1200.0},
    "cooling_channel": {"type": "robin", "h_w_m2_k": 2500.0, "t_inf_k": 650.0}
  },
  "initial_condition": {"type": "uniform", "t0_k": 600.0},
  "time_max_sec": 30.0,
  "status": "completed"
}
```

### Example `model_metrics` Record
```json
{
  "id": 4201,
  "training_run_id": "9a8b7c6d-5e4f-4321-8765-abcdef012345",
  "epoch": 5000,
  "total_loss": 0.000184,
  "pde_loss": 0.000042,
  "bc_loss": 0.000009,
  "ic_loss": 0.000005,
  "data_loss": null,
  "estimated_k": null,
  "relative_l2_error": 0.0118,
  "recorded_at": "2026-12-13T10:00:00Z"
}
```
