# AeroTwin — End-to-End Project Architecture

> **Branch:** `SAHIL`  
> **Companion Specs:** [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md), [API_SPECIFICATION.md](API_SPECIFICATION.md), [DATABASE_SCHEMA.md](DATABASE_SCHEMA.md), [COLAB_WORKFLOW.md](COLAB_WORKFLOW.md), [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md)

---

## Implemented System Data Flow

```mermaid
flowchart LR
    subgraph SciML["scientific-ml/ (PyTorch + SciPy)"]
        Geo["geometry/ (Airfoil, BCs, Surface Residuals)"]
        Phys["physics/heat_2d.py (Analytical + Explicit FDM)"]
        PINN["pinn/ (HeatPINN2D, Autodiff, Trainer)"]
        Exp["experiments/ (EXP-001, EXP-002, EXP-003)"]
        Store["storage/ (Mode A/B/C + SHA-256 + ZIP)"]
        Geo --> PINN
        Phys --> PINN
        PINN --> Exp
        Exp --> Store
    end

    subgraph Artifacts["artifacts/AeroTwin_Artifacts/ (Gitignored)"]
        Ckpt["checkpoints/best/*.pt & experiments/*"]
    end

    subgraph API["backend/ (FastAPI)"]
        Svc["PINNModelService (Metric-Driven Selector)"]
        Routes["/, /health, /experiments, /geometries, /model/info, /predict, /predict/grid, /simulate"]
        Svc --> Routes
    end

    subgraph Web["frontend/ (React + TypeScript + Three.js)"]
        Client["src/api/client.ts (AbortController Timeout)"]
        Studio["DigitalTwinStudioPage + TurbineViewer"]
        Dash["8 Additional Workspace Pages (Demo Mode)"]
        Client --> Studio
    end

    Store --> Ckpt
    Ckpt -->|"Startup Load (map_location)"| Svc
    Routes <-->|"HTTP / JSON"| Client
```

## Module Responsibilities

| Layer | Path | Key Responsibility |
| :--- | :--- | :--- |
| **Scientific ML** | `scientific-ml/src/aerotwin/` | 2D analytical/FDM baseline, `HeatPINN2D`, inverse `k` estimation, 3-mode storage, `EXP-001`–`003`, geometry ingestion & BC operators (`EXP-004` scaffolding). |
| **Colab Notebooks** | `notebooks/01`–`07` | End-to-end Colab Free workflow with Mode C ZIP fallback and checkpoint recovery. |
| **Backend API** | `backend/app/` | Loads best validated `.pt` checkpoint once at startup, validates domain/types via Pydantic v2, serves Kelvin predictions and geometry metadata. |
| **Frontend UI** | `frontend/src/` | 9-route warm-cream/forest-green aerospace SaaS dashboard; `/studio` maps live FastAPI PINN grids onto a procedural 3D twisted turbine blade with fixed color scale. |
| **Deployment Templates** | `infrastructure/` | Dockerfiles + Compose mounting `artifacts/AeroTwin_Artifacts` read-only (not yet executed/deployed). |
