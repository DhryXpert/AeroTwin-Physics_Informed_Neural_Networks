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
| [Development Roadmap](docs/DEVELOPMENT_ROADMAP.md) | Phased milestones (M1–M8) with measurable engineering acceptance criteria. |
| [Project Structure](docs/PROJECT_STRUCTURE.md) | Proposed monorepo layout separating `frontend/`, `backend/`, `scientific-ml/`, `datasets/`, `models/`, `docs/`, `scripts/`, `tests/`, and `infrastructure/`. |

---

## Development Status & Branching

- **Active Working Branch:** `SAHIL`
- **Current Progress:** Architecture & documentation complete (`docs/`), plus responsive React + TypeScript frontend dashboard (`frontend/`) running in **Demo Mode** with procedural 3D turbine blade visualization.
- **Next Milestone:** `M1`/`M2` — FastAPI + SQLite backend skeleton and 2D Crank-Nicolson FDM heat solver.

---

## Frontend Quick Start (`frontend/`)

```bash
cd frontend
npm install
npm run dev
```

Available scripts in `frontend/`:
- `npm run dev` — Start Vite development server (`http://localhost:5173`)
- `npm run lint` — Run TypeScript typechecking (`tsc --noEmit`)
- `npm run build` — Build production bundle (`tsc -b && vite build`)
