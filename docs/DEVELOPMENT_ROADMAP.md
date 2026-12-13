# AeroTwin — Development Roadmap

> **Project:** AeroTwin (Physics-Informed Neural Network Digital Twin)  
> **Branching Policy:** Active development on `SAHIL` branch with PR/review gates before merging to `main`  
> **Status:** Planning Phase (Pre-M1)

---

## Milestone Overview

```mermaid
flowchart LR
    M1["M1: Foundation & Dashboard"] --> M2["M2: Heat Eq & Baseline"]
    M2 --> M3["M3: 2D Forward PINN"]
    M3 --> M4["M4: Datasets & Validation"]
    M4 --> M5["M5: 3D Twin Visualization"]
    M4 --> M6["M6: Inverse Discovery"]
    M5 --> M7["M7: Optimization"]
    M6 --> M7
    M7 --> M8["M8: Testing & Deployment"]
```

---

## M1: Repository Foundation & Dashboard Shell
**Objective:** Establish the monorepo structure, Python/FastAPI + SQLite skeleton, and the warm-cream/forest-green React + TypeScript dashboard shell.
- **Deliverables:**
  - Monorepo scaffolding (`frontend/`, `backend/`, `scientific-ml/`, `tests/`, `scripts/`).
  - SQLAlchemy 2.0 models + Alembic initial migration (SQLite dev config).
  - FastAPI health check and Project CRUD endpoints (`/api/v1/projects`).
  - React + Vite + Tailwind CSS shell with sidebar navigation, project selector, and placeholder views adhering to `docs/UI_UX_GUIDELINES.md`.
- **Measurable Acceptance Criteria:**
  - `GET /api/v1/health` returns `200 OK` with DB connectivity check.
  - Projects can be created and switched in the UI; 100% of design tokens match `UI_UX_GUIDELINES.md`.
  - CI linting (`ruff`, `eslint`, `tsc --noEmit`) passes with 0 errors.

---

## M2: Heat Equation & Numerical Baseline
**Objective:** Implement a mathematically verified 2D transient heat conduction numerical solver as the reference ground-truth engine.
- **Deliverables:**
  - `scientific-ml/solvers/fdm_2d.py`: 2D Crank-Nicolson / implicit FDM solver supporting Dirichlet, Neumann, and convective Robin BCs.
  - Analytical manufactured-solution verification script (1D/2D transient analytical heat benchmarks).
  - FastAPI endpoint `POST /api/v1/simulations/{id}/baseline` storing `.npz` snapshots.
- **Measurable Acceptance Criteria:**
  - FDM solver matches closed-form analytical transient heat solutions within **Relative $L_2$ error $< 0.5\%$**.
  - Grid refinement study confirms second-order spatial convergence $\mathcal{O}(\Delta x^2)$.
  - Unit tests verify energy conservation and BC accuracy across all 3 BC types.

---

## M3: PINN Implementation (2D Forward & Sparse Sensor Assimilation)
**Objective:** Implement PyTorch + DeepXDE 2D transient heat PINNs with automatic differentiation, composite loss tracking, and live API training orchestration.
- **Deliverables:**
  - `scientific-ml/pinn/`: Coordinate normalization, MLP & Fourier-Feature MLP architectures, DeepXDE/PyTorch PDE residual, BC/IC, and sensor data loss modules.
  - Asynchronous training runner logging `model_metrics` per epoch and saving `.pt` checkpoints.
  - Inference endpoints (`/api/v1/inference/predict`, `/api/v1/inference/timeseries`) and PINN Model Laboratory UI with live loss charts.
- **Measurable Acceptance Criteria:**
  - Forward 2D PINN achieves **Relative $L_2$ error $< 2.0\%$** against M2 FDM baseline on canonical transient heating cases.
  - Single 2D grid inference ($100 \times 100$) executes in **$< 500\text{ ms}$ on CPU**.
  - Training cancellation and checkpoint reloading behave cleanly without orphaned processes.

---

## M4: Dataset Integration & Validation
**Objective:** Ingest external aerospace/thermal datasets (`LS-94` geometry/HT data, `NASA C-MAPSS FD001`, and `PDEBench` diffusion subsets) and build the Dataset Explorer + Sensor Monitoring workflows.
- **Deliverables:**
  - Dataset ingestion & schema validator (`backend/app/services/dataset_service.py`) supporting `.csv`, `.parquet`, `.npz`, `.h5`.
  - Dataset Explorer UI and Sensor Monitoring UI with observed-vs-predicted residual plots.
  - Scenario 2 (Sparse Sensor Reconstruction) validation suite.
- **Measurable Acceptance Criteria:**
  - Dataset ingestion rejects malformed schemas with deterministic `422` errors and logs SHA-256 checksums.
  - With $\le 15$ noisy sparse sensors ($\sigma \le 2\%$), Scenario 2 PINN reduces full-field RMSE by **$\ge 50\%$** vs. pure spatial RBF interpolation.

---

## M5: 3D Digital Twin Visualization
**Objective:** Deliver the interactive Three.js / React Three Fiber Digital Twin Studio with thermal colormaps, time-series playback, and sensor overlays.
- **Deliverables:**
  - 3D turbine blade mesh loader (`.glb`/`.stl`) with mapped 2D-to-3D thermal shader/vertex color pipeline.
  - Interactive probe tool displaying $(x, y, z, T, |\nabla T|)$ on hover/click.
  - Synchronized Time-Series Playback Bar ($t_0 \rightarrow t_{\max}$) and Overview Dashboard interactive preview.
- **Measurable Acceptance Criteria:**
  - 3D viewport maintains $\ge 30\text{ FPS}$ during orbit and time-series scrubbing for 60+ frames on standard laptop hardware.
  - Displayed temperature colorbar, units ($\text{K}$ / $^\circ\text{C}$), and sensor markers synchronize within 1 frame of playback scrubber state.

---

## M6: Inverse Parameter Discovery
**Objective:** Enable Scenario 3—joint estimation of unknown effective thermal conductivity $\hat{k}$ from sparse noisy observations.
- **Deliverables:**
  - Trainable positive-constrained conductivity module ($\hat{k} = k_{\text{scale}} \cdot \text{softplus}(\psi)$) integrated into PINN training loop.
  - $\hat{k}(\text{epoch})$ convergence tracking in `model_metrics` and PINN Model Laboratory UI.
  - Identifiability guardrails (warning when boundary flux / transient gradients are insufficient).
- **Measurable Acceptance Criteria:**
  - Across at least 3 synthetic benchmark cases with $\le 2\%$ Gaussian sensor noise, inverse PINN recovers $k_{\text{true}}$ within **$\pm 5\%$ relative error**.
  - `ModelMetrics` accurately persists and plots $\hat{k}$ trajectory alongside PDE/data losses.

---

## M7: Performance Optimization
**Objective:** Improve training convergence speed, inference throughput, and large-array caching.
- **Deliverables:**
  - Residual-based Adaptive Refinement (RAD) collocation sampling option.
  - Two-stage Adam + L-BFGS optimization scheduler with early stopping and best-checkpoint retention.
  - In-memory LRU model checkpoint cache and compressed `.npz` snapshot caching.
  - PostgreSQL migration verification and query latency profiling.
- **Measurable Acceptance Criteria:**
  - Adaptive sampling + Adam/L-BFGS reduces epochs needed to reach $< 2\%$ $L_2$ error by **$\ge 25\%$** vs. uniform Adam-only baseline.
  - Cached time-series playback endpoints respond in **$< 150\text{ ms}$**.

---

## M8: Testing, Documentation & Deployment
**Objective:** Harden reliability, automated test coverage, technical documentation, and containerized deployment.
- **Deliverables:**
  - End-to-end pytest suite (API, DB, FDM solver, forward/inverse PINN smoke tests) and Playwright/Vitest frontend tests.
  - Dockerfiles and `docker-compose.yml` for Nginx + FastAPI + SciML Worker + PostgreSQL.
  - Updated user manual, API docs, and deployment runbooks.
- **Measurable Acceptance Criteria:**
  - Backend unit/integration test coverage **$\ge 80\%$**; all critical user journeys pass E2E tests.
  - Clean `docker compose up` launches full production stack (PostgreSQL + FastAPI + React UI) reproducibly from scratch.
