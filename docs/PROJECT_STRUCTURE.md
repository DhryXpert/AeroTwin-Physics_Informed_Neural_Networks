# AeroTwin — Monorepo Project Structure

> **Project:** AeroTwin (Physics-Informed Neural Network Digital Twin)  
> **Status:** Proposed Directory Layout (Planning Phase — Only `docs/` and `README.md` currently exist)

---

## 1. Proposed Monorepo Tree

```text
AeroTwin/
├── README.md                          # Project overview & documentation index
├── .gitignore                         # Ignore venv, node_modules, .db, raw checkpoints/datasets
├── pyproject.toml                     # Shared Python tooling config (ruff, pytest, mypy)
│
├── frontend/                          # React + TypeScript + Vite SPA
│   ├── package.json
│   ├── tsconfig.json
│   ├── vite.config.ts
│   ├── tailwind.config.ts             # Cream & forest-green design tokens
│   └── src/
│       ├── api/                       # Typed REST client & polling hooks
│       ├── components/                # Reusable UI primitives (KPI cards, tables, playback bar)
│       ├── features/                  # Domain modules (3D Studio, PINN Lab, Sensors, Analytics)
│       ├── pages/                     # 9 route views defined in UI_UX_GUIDELINES.md
│       ├── styles/                    # Global CSS & token definitions
│       └── types/                     # TypeScript interfaces mirroring Pydantic schemas
│
├── backend/                           # FastAPI REST API & DB orchestration
│   ├── pyproject.toml
│   ├── alembic.ini
│   ├── alembic/                       # SQLite & PostgreSQL schema migrations
│   └── app/
│       ├── main.py                    # FastAPI app entrypoint & CORS/router wiring
│       ├── core/                      # Config (DATABASE_URL, storage paths), logging, security
│       ├── db/                        # SQLAlchemy session, base, ORM models
│       ├── schemas/                   # Pydantic v2 request/response DTOs
│       ├── api/v1/                    # Versioned REST route handlers
│       ├── services/                  # Business logic & artifact storage adapters
│       └── workers/                   # Async training & baseline job runner
│
├── scientific-ml/                     # PyTorch + DeepXDE PINNs & Numerical Solvers
│   ├── pyproject.toml
│   └── aerotwin_ml/
│       ├── solvers/                   # 2D FDM/Crank-Nicolson baseline & analytical benchmarks
│       ├── geometry/                  # 2D airfoil/blade domains & boundary samplers
│       ├── pinn/                      # Neural architectures (MLP, FourierMLP), PDE/BC/IC losses
│       ├── inverse/                   # Trainable conductivity k_hat parameterization
│       ├── training/                  # Adam + L-BFGS loops, callbacks, checkpointing
│       └── evaluation/                # L2, RMSE, MAE, PDE residual metrics
│
├── datasets/                          # Local data store (gitignored heavy files)
│   ├── README.md                      # Download scripts & dataset provenance instructions
│   ├── raw/                           # Downloaded external datasets (LS-94, C-MAPSS, PDEBench)
│   ├── processed/                     # Cleaned CSV/Parquet/HDF5/NPZ datasets
│   ├── geometries/                    # 2D airfoil contours (.json/.csv) & 3D meshes (.glb/.stl)
│   └── materials/                     # Reference superalloy thermal property tables
│
├── models/                            # Saved checkpoints & training artifacts (gitignored binaries)
│   ├── checkpoints/                   # PyTorch .pt weights & normalization metadata
│   └── snapshots/                     # Pre-computed .npz thermal field slices
│
├── docs/                              # Architecture, product, schema & engineering docs
│   ├── PRD.md
│   ├── SYSTEM_ARCHITECTURE.md
│   ├── UI_UX_GUIDELINES.md
│   ├── DATABASE_SCHEMA.md
│   ├── ENGINEERING_SCENARIOS.md
│   ├── DATASET_RESEARCH.md
│   ├── API_SPECIFICATION.md
│   ├── DEVELOPMENT_ROADMAP.md
│   └── PROJECT_STRUCTURE.md
│
├── scripts/                           # Developer & data utility scripts
│   ├── download_datasets.py           # Fetch verified fallback/primary public datasets
│   ├── seed_local_db.py               # Seed sample project & geometry for local dev
│   └── run_benchmark.py               # CLI runner comparing FDM vs. PINN accuracy
│
├── tests/                             # Automated test suite
│   ├── unit/                          # Solver, PDE residual, schema, and service unit tests
│   ├── integration/                   # FastAPI + SQLite + PyTorch smoke integration tests
│   └── e2e/                           # End-to-end UI & workflow tests
│
└── infrastructure/                    # Deployment & containerization assets
    ├── docker/
    │   ├── backend.Dockerfile
    │   ├── worker.Dockerfile
    │   └── frontend.Dockerfile
    ├── docker-compose.yml             # Local/staging stack (Nginx, FastAPI, Worker, Postgres)
    └── nginx/                         # Reverse proxy & static asset config
```

---

## 2. Directory Responsibilities

| Directory | Primary Responsibility | Key Boundary Rule |
| :--- | :--- | :--- |
| **`frontend/`** | Aerospace SaaS dashboard, 3D Three.js blade viewer, Recharts/Plotly plots, time-series playback. | Communicates strictly via `/api/v1/*`; never embeds physics equations or direct DB calls. |
| **`backend/`** | HTTP validation, RBAC, job lifecycle orchestration, SQLAlchemy persistence, artifact URI resolution. | Orchestrates jobs and metadata; delegates heavy tensor math to `scientific-ml/`. |
| **`scientific-ml/`** | Pure Python SciML library: 2D FDM baseline solver, DeepXDE/PyTorch PINNs, inverse $k$ discovery, metrics. | Framework-agnostic of FastAPI/HTTP so models can also be tested and benchmarked via CLI. |
| **`datasets/`** | Local storage for raw downloads, processed `.parquet`/`.npz` files, geometries, and material constants. | Heavy binaries gitignored; tracked via `datasets.sha256` and `storage_uri` in DB. |
| **`models/`** | Versioned `.pt` model checkpoints and `.npz` prediction/baseline snapshots. | Heavy binaries gitignored; referenced by `training_runs.checkpoint_uri`. |
| **`docs/`** | Authoritative architecture, PRD, DB schema, API contracts, UI guidelines, and roadmap. | Kept in sync with every schema or API change. |
| **`scripts/`** | Reproducible CLI utilities for dataset fetching, local DB seeding, and offline benchmarking. | Non-production helper scripts. |
| **`tests/`** | Cross-layer unit, API integration, numerical convergence, and E2E verification suites. | Mirrors `backend/` and `scientific-ml/` modules cleanly. |
| **`infrastructure/`** | Dockerfiles, Compose stacks, reverse proxy configs, and environment templates (`.env.example`). | Separates deployment concerns from application code. |
