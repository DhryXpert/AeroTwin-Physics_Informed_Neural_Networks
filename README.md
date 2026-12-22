# AeroTwin-Physics_Informed_Neural_Networks

**AeroTwin — Physics-Informed Neural Network (PINN) Digital Twin for Aerospace Thermal Simulation**

> **Current Phase:** Architecture, Planning, and Documentation (`SAHIL` branch). Application source modules (`frontend/`, `backend/`, `scientific-ml/`) are specified in the documentation below and have not yet been implemented.

---

## Overview

AeroTwin is a Scientific Machine Learning (SciML) digital twin platform designed to predict transient temperature distributions in aerospace turbine blades by coupling governing heat conduction PDEs with sparse sensor observations via Physics-Informed Neural Networks (PyTorch + DeepXDE).

Starting from a **2D transient heat conduction PINN** validated against a deterministic 2D Finite Difference baseline (with full 3D Navier-Stokes Conjugate Heat Transfer scoped as an advanced post-MVP extension), AeroTwin combines:

- **Scientific ML Engine:** PyTorch, DeepXDE, automatic differentiation, physics-informed loss monitoring, and inverse thermal conductivity ($\hat{k}$) discovery.
- **Backend & Persistence:** Python, FastAPI, Pydantic, NumPy/SciPy, SQLAlchemy (SQLite for local dev, PostgreSQL for production), and file-based storage for model checkpoints and simulation arrays.
- **Aerospace Engineering Dashboard:** React, TypeScript, Vite, Tailwind CSS (warm cream & forest green design system), Three.js / React Three Fiber 3D turbine visualization, and Recharts/Plotly analytics.

---

## Documentation Index

| Document | Description |
| :--- | :--- |
| [Product Requirements Document](docs/PRD.md) | Product vision, target personas, functional/non-functional requirements, MVP scope, and acceptance criteria. |
| [System Architecture](docs/SYSTEM_ARCHITECTURE.md) | 4-tier architecture, component responsibilities, training/inference workflows, deployment modes, and Mermaid diagrams. |
| [UI/UX Design Guidelines](docs/UI_UX_GUIDELINES.md) | Cream & forest-green color palette, typography, 9 workspace views, dashboard widgets, and chart standards. |
| [Database Schema](docs/DATABASE_SCHEMA.md) | Normalized relational entities, ER diagram, indexing strategy, and file-based array/checkpoint separation. |
| [Engineering Scenarios](docs/ENGINEERING_SCENARIOS.md) | Governing transient heat equations, SI parameters, and mathematical specs for forward, sparse-sensor, and inverse-$k$ cases. |
| [Dataset Research](docs/DATASET_RESEARCH.md) | Verified survey of public datasets (Zenodo VKI LS-94, NASA C-MAPSS, PDEBench, UCI, Hugging Face, Kaggle) and primary/fallback choices. |
| [API Specification](docs/API_SPECIFICATION.md) | REST endpoints (`/api/v1/*`) with JSON request/response contracts for projects, datasets, simulations, training, inference, and metrics. |
| [Backend Inference Guide](docs/BACKEND_API_GUIDE.md) | FastAPI PINN inference server setup, metric-driven checkpoint selection, Swagger docs, and examples. |
| [Colab Workflow](docs/COLAB_WORKFLOW.md) | End-to-end Google Colab setup, 3-mode storage fallback, ZIP backup/restore, and notebook execution order. |
| [Colab Troubleshooting](docs/COLAB_TROUBLESHOOTING.md) | Diagnostics for `credential propagation was unsuccessful` and safe Mode C fallback guidance. |
| [Deployment Guide](docs/DEPLOYMENT_GUIDE.md) | Environment variables, local runbook, Docker Compose setup, and artifact volume strategy. |
| [Final Technical Report](docs/FINAL_PROJECT_REPORT.md) | Complete methodology, measured `EXP-001`/`EXP-002`/`EXP-003` metrics, latency benchmarks, and honest limitations. |
| [Phase 11 Validation Report](docs/PHASE_11_VALIDATION_REPORT.md) | Autograd/FDM finite-difference proof, checkpoint reproducibility checks, and hardened QA status. |
| [Phase 12 Geometry Report](docs/PHASE_12_GEOMETRY_REPORT.md) | VKI `LS-94` provenance, reusable 2D airfoil ingestion pipeline, BC operators, and `EXP-004` readiness. |
| [Final Validation Report](docs/FINAL_VALIDATION_REPORT.md) | Unified benchmark matrix, API handler latency/error checks, and automated test status. |
| [Project Architecture Summary](docs/PROJECT_ARCHITECTURE.md) | End-to-end implemented data flow across `scientific-ml/`, `backend/`, `frontend/`, and `infrastructure/`. |
| [Development Roadmap](docs/DEVELOPMENT_ROADMAP.md) | Phased milestones (M1–M8) with measurable engineering acceptance criteria. |
| [Project Structure](docs/PROJECT_STRUCTURE.md) | Proposed monorepo layout separating `frontend/`, `backend/`, `scientific-ml/`, `datasets/`, `models/`, `docs/`, `scripts/`, `tests/`, and `infrastructure/`. |

---

## Development Status & Branching

- **Active Working Branch:** `SAHIL`
- **Current Progress:** End-to-end 2D transient heat conduction pipeline implemented across `scientific-ml/` (`EXP-001`, `EXP-002`, `EXP-003`), `notebooks/` (`01`–`07`), `backend/` (FastAPI PINN inference), `frontend/` (React + Three.js 3D Digital Twin Studio), `infrastructure/` (Docker templates), and `docs/`.
- **Validation Scope:** Measured metrics use synthetic manufactured-solution data on local CPU (`torch 2.11.0+cpu`). Colab GPU runs and live cloud deployment remain pending.

---

## Complete Local Runbook

```powershell
# 1. Start FastAPI PINN Inference Backend
cd backend
$env:AEROTWIN_ARTIFACTS_ROOT = "D:\AEROTWIN\artifacts\AeroTwin_Artifacts"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

# 2. Start React + Three.js Frontend (in a second terminal)
cd frontend
npm install
npm run dev
```

- **3D Digital Twin Studio:** `http://localhost:5173/studio`
- **Swagger API Docs:** `http://127.0.0.1:8000/docs`
- **Backend Health:** `http://127.0.0.1:8000/health`

Available scripts in `frontend/`:
- `npm run dev` — Start Vite development server (`http://localhost:5173`)
- `npm run lint` — Run TypeScript typechecking (`tsc --noEmit`)
- `npm run build` — Build production bundle (`tsc -b && vite build`)
