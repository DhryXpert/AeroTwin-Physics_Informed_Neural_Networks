# AeroTwin — System Architecture

> **Project:** AeroTwin (Physics-Informed Neural Network Digital Twin)  
> **Status:** Proposed Architecture (Planning Phase — Not Yet Implemented)

---

## 1. Architectural Overview

AeroTwin follows a modular, decoupled four-tier Scientific Machine Learning (SciML) architecture designed to separate interactive engineering visualization, REST API orchestration, compute-intensive PyTorch/DeepXDE physics training, and relational/file persistence.

**Core Design Principle — Phased Physics Complexity:**
- **MVP Foundation:** 2D transient heat conduction PINN ($\rho c_p \frac{\partial T}{\partial t} = \nabla \cdot (k \nabla T) + Q$) with Dirichlet, Neumann, and convective Robin boundary conditions, plus scalar inverse $k$ estimation.
- **Advanced Extension (Post-MVP):** Full 3D Conjugate Heat Transfer (CHT) coupling 3D Navier-Stokes fluid flow with solid blade conduction. The architecture accommodates 3D tensor shapes `(N, 4)` for $(x, y, z, t)$ in schema and storage contracts without forcing Navier-Stokes complexity into the MVP solver.

---

## 2. High-Level System Architecture Diagram

```mermaid
flowchart TB
    subgraph Client["Frontend Layer (React + TypeScript + Vite)"]
        UI["Dashboard & Workspace Views (Tailwind CSS)"]
        Viz3D["3D Turbine Viewer (Three.js / React Three Fiber)"]
        Charts["Scientific & KPI Charts (Recharts / Plotly)"]
        ApiClient["Typed REST Client & Polling Manager"]
        UI --> Viz3D
        UI --> Charts
        UI --> ApiClient
    end

    subgraph API["Backend API Layer (Python + FastAPI)"]
        Router["REST Controllers (/api/v1/*)"]
        Schemas["Pydantic Request/Response Validation"]
        JobMgr["Async Training & Simulation Orchestrator"]
        Services["Domain Services (Projects, Datasets, Inference, Metrics)"]
        Router --> Schemas
        Schemas --> Services
        Services --> JobMgr
    end

    subgraph SciML["Scientific ML & Numerical Engine (Python)"]
        Baseline["Numerical Baseline Solver (NumPy / SciPy FDM)"]
        DeepXDE["PINN Engine (PyTorch + DeepXDE)"]
        AutoDiff["Automatic Differentiation (dT/dt, grad T, Laplacian T)"]
        LossFn["Composite Physics Loss (PDE + BC + IC + Data)"]
        Inverse["Inverse Parameter Optimizer (trainable k)"]
        DeepXDE --> AutoDiff
        AutoDiff --> LossFn
        DeepXDE --> Inverse
    end

    subgraph Storage["Persistence & Artifact Storage"]
        DB[("Metadata DB: SQLite (Dev) / PostgreSQL (Prod)")]
        FS["File / Object Store (Checkpoints .pt, Arrays .npz, Meshes .glb)"]
    end

    ApiClient <-->|"HTTP / JSON"| Router
    Services <-->|"SQLAlchemy ORM"| DB
    Services <-->|"Read/Write Artifacts"| FS
    JobMgr -->|"Dispatch Training"| DeepXDE
    JobMgr -->|"Dispatch Baseline"| Baseline
    DeepXDE -->|"Save Checkpoints & Predictions"| FS
    DeepXDE -->|"Log Epoch Metrics"| DB
    Baseline -->|"Save Reference Grids"| FS
```

---

## 3. Technology Stack & Component Responsibilities

### 3.1 Frontend (`frontend/`)
| Technology | Responsibility |
| :--- | :--- |
| **React + TypeScript** | Component-based SPA state management, strict type safety matching Pydantic API contracts. |
| **Vite** | Fast development HMR server and optimized production bundling. |
| **Tailwind CSS** | Design-system utility styling implementing the warm-cream and forest-green aerospace palette (`docs/UI_UX_GUIDELINES.md`). |
| **Three.js / React Three Fiber** | Interactive 3D turbine blade / airfoil rendering, vertex/texture thermal colormap mapping, sensor pins, camera controls, and cross-section slicing. |
| **Recharts & Plotly** | Recharts for KPI sparklines, training loss curves, and metric comparisons; Plotly (or canvas heatmap) for 2D $(x, y)$ temperature contours and PDE residual error maps. |

### 3.2 Backend (`backend/`)
| Technology | Responsibility |
| :--- | :--- |
| **Python 3.11+ & FastAPI** | Asynchronous REST API server, OpenAPI schema generation, dependency injection, and background task orchestration. |
| **Pydantic v2** | Strict request/response validation, physical unit/range checks (e.g., $T > 0\text{ K}$, $k > 0$), and serialization. |
| **NumPy / Pandas / SciPy** | Dataset ingestion/cleaning, sparse sensor alignment, numerical baseline PDE solver (2D FDM/Crank-Nicolson or implicit Euler), and error metric computation ($L_2$, RMSE, MAE). |
| **SQLAlchemy 2.0 + Alembic** | Database abstraction supporting seamless switching between SQLite (local dev) and PostgreSQL (production) via `DATABASE_URL`. |

### 3.3 Scientific ML (`scientific-ml/`)
| Technology | Responsibility |
| :--- | :--- |
| **PyTorch** | Core tensor compute, neural network architectures (MLP, Fourier-feature MLP, ResNet-PINN), optimizers (Adam, L-BFGS), CPU/CUDA device management. |
| **DeepXDE** | PDE geometry definitions (rectangles, polygons/airfoil CSG, time domains), boundary/initial condition operators, collocation sampling (Sobol, Hammersley, uniform), and residual callbacks. |
| **Automatic Differentiation** | Exact computation of $\frac{\partial T}{\partial t}$, $\frac{\partial T}{\partial x}$, $\frac{\partial T}{\partial y}$, $\frac{\partial^2 T}{\partial x^2}$, $\frac{\partial^2 T}{\partial y^2}$ using `torch.autograd.grad` / `dde.grad`. |
| **Physics-Based Loss Functions** | Weighted multi-objective loss balancing PDE residuals, boundary conditions, initial conditions, and sparse sensor observations. |

### 3.4 Storage Tier
| Store | Contents | Rationale |
| :--- | :--- | :--- |
| **SQLite (Local Dev)** | Users, projects, geometries metadata, dataset manifests, simulation configs, PINN architectures, training run logs, per-epoch scalar metrics, artifact file pointers. | Zero-config single-file relational store for rapid developer onboarding. |
| **PostgreSQL (Production)** | Same normalized schema with concurrent connection pooling, transactional integrity, and JSONB indexing. | Concurrent multi-user writes during active training and serving. |
| **File-Based Storage (`datasets/`, `models/`, `artifacts/`)** | Raw/processed datasets (`.csv`, `.parquet`, `.npz`), 3D meshes (`.glb`, `.stl`), PyTorch checkpoints (`.pt`), dense prediction/baseline snapshots (`.npz`, `.h5`). | Prevents SQL bloat and enables direct memory-mapped NumPy/PyTorch I/O. |

---

## 4. Data Flow & Key Workflows

### 4.1 Model Training Workflow

```mermaid
sequenceDiagram
    actor Engineer as Simulation Engineer
    participant UI as React Frontend
    participant API as FastAPI Backend
    participant DB as SQLite / PostgreSQL
    participant Worker as Training Runner (PyTorch + DeepXDE)
    participant Store as Artifact Storage

    Engineer->>UI: Configure simulation & PINN hyperparameters
    UI->>API: POST /api/v1/simulations & POST /api/v1/training-runs
    API->>DB: Insert Simulation + TrainingRun (status="queued")
    API-->>UI: 202 Accepted (training_run_id)
    API->>Worker: Dispatch background training task
    Worker->>DB: Update status="running"
    Worker->>Store: Load geometry / sensor dataset (if applicable)
    loop Every N Epochs (Adam -> L-BFGS)
        Worker->>Worker: Sample collocation points (x, y, t)
        Worker->>Worker: Forward pass T_hat = NN(x, y, t)
        Worker->>Worker: Autodiff PDE, BC, IC residuals + Sensor MSE
        Worker->>Worker: Backprop & update weights (and k_hat if inverse)
        Worker->>DB: Persist ModelMetrics row (losses, k_hat, residual)
    end
    Worker->>Store: Save best/final checkpoint (.pt) & validation snapshot (.npz)
    Worker->>DB: Update TrainingRun (status="completed", checkpoint_path)
    loop UI Polling (every 2s while active)
        UI->>API: GET /api/v1/training-runs/{id}/status
        API->>DB: Query latest status & epoch metrics
        API-->>UI: Return progress, loss breakdown, k_hat
    end
```

### 4.2 Model Inference & Time-Series Playback Workflow

1. **Request:** User selects a trained `PINNModel` (or `TrainingRun`) and requests temperature prediction over a spatial grid $(x_i, y_j)$ and time vector $[t_0, \dots, t_K]$ via `POST /api/v1/inference/predict` or `POST /api/v1/inference/timeseries`.
2. **Model Loading:** Backend resolves `checkpoint_path` from the database, checks an in-memory LRU model cache (avoiding disk reload on repeated queries), and loads the PyTorch model onto the target device (`cuda` if available, else `cpu`).
3. **Coordinate Normalization & Forward Pass:** Spatial/temporal inputs are scaled using the exact normalization bounds persisted with the `PINNModel` metadata. PyTorch evaluates $\hat{T}(x, y, t)$ in `torch.no_grad()` mode (or with `enable_grad()` only if gradient/heat-flux $\mathbf{q} = -k \nabla T$ is requested).
4. **Persistence & Response:** Summary KPIs ($T_{\min}, T_{\max}, T_{\text{mean}}$, runtime ms) and sampled fields are returned as JSON for immediate rendering; full multi-timestep arrays may be cached as a `SimulationSnapshot` `.npz` file for fast scrubbing.
5. **Visualization:** The frontend maps normalized temperatures to the aerospace thermal colormap on both 2D Plotly contour plots and the 3D Three.js turbine blade mesh.

### 4.3 API & Database Communication

- **API Contract:** JSON over HTTP (`/api/v1/...`), strictly typed via Pydantic v2 schemas in `backend/app/schemas/` and mirrored by TypeScript interfaces in `frontend/src/types/`.
- **Database Access:** FastAPI route handlers depend on an injected SQLAlchemy `Session` (`get_db()`). Sync/async repository functions execute parameterized queries; migrations are managed via Alembic so SQLite and PostgreSQL schemas remain identical.
- **Large Array Handling:** Relational tables store only `storage_uri` / `file_path`, `sha256`, `shape`, and summary scalars (e.g., `max_temp_k`, `relative_l2_error`). Binary arrays live exclusively in file storage.

---

## 5. Deployment Architecture

```mermaid
flowchart LR
    subgraph LocalDev["Local Development Mode"]
        ViteDev["Vite Dev Server (:5173)"]
        Uvicorn["FastAPI / Uvicorn (:8000)"]
        LocalWorkers["In-Process Background Worker"]
        SQLiteFile[("SQLite (aerotwin.db)")]
        LocalDisk["Local Disk (./models, ./datasets)"]
        ViteDev -->|"/api proxy"| Uvicorn
        Uvicorn --> LocalWorkers
        Uvicorn <--> SQLiteFile
        LocalWorkers <--> LocalDisk
    end

    subgraph Prod["Production / Containerized Mode"]
        Nginx["Reverse Proxy / Static Frontend"]
        FastAPIProd["FastAPI Service (Uvicorn/Gunicorn)"]
        GPUWorker["Dedicated GPU Worker (PyTorch + DeepXDE)"]
        Postgres[("PostgreSQL 16")]
        ObjStore["Shared Volume / S3-Compatible Store"]
        Nginx --> FastAPIProd
        FastAPIProd -->|"Task Queue (Redis/Celery or Worker API)"| GPUWorker
        FastAPIProd <--> Postgres
        GPUWorker <--> Postgres
        FastAPIProd <--> ObjStore
        GPUWorker <--> ObjStore
    end
```

### Environment Progression
1. **Phase 1 (Local Development):** Single-command startup (`uvicorn` + `vite dev`), SQLite database, FastAPI `BackgroundTasks` (or lightweight process pool) for training, local filesystem folders for checkpoints and datasets.
2. **Phase 2 (Containerized Staging/Production):** Multi-service Docker Compose with Nginx serving the built React bundle, FastAPI container, dedicated GPU-enabled SciML worker container, PostgreSQL database, and persistent volume/S3 storage.

---

## 6. Physics Scope Roadmap (2D MVP vs. 3D Navier-Stokes Extension)

| Capability | MVP Scope (2D Heat Equation PINN) | Advanced Extension (Post-MVP) |
| :--- | :--- | :--- |
| **Governing PDE** | 2D transient heat conduction: $\rho c_p \frac{\partial T}{\partial t} = \nabla \cdot (k \nabla T) + Q$ | 3D coupled Navier-Stokes (momentum, continuity, energy) + solid CHT |
| **Domain** | 2D rectangular plate & 2D turbine blade cross-section (with optional cooling holes) | Full 3D CAD turbine blade + external/internal fluid passages |
| **Boundary Conditions** | Dirichlet ($T$), Neumann ($q''$), Convective Robin ($h(T - T_\infty)$) | Coupled fluid-solid interface continuity ($T_f = T_s$, $k_f \nabla T_f = k_s \nabla T_s$) |
| **Inverse Parameters** | Scalar constant $k$ (and optional scalar $h$) | Spatially varying $k(\mathbf{x})$, temperature-dependent $k(T)$, TBC thickness |
| **3D UI Representation** | Extruded/mapped 2D cross-section field onto 3D turbine geometry for visual context | Native volumetric 3D thermal & streamline rendering |
