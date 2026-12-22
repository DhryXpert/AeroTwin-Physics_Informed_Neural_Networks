"""AeroTwin FastAPI inference application."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from .core.config import BackendSettings, get_settings
from .schemas.inference import PredictGridRequest, PredictRequest, SimulateRequest
from .services.model_service import (
    DomainValidationError,
    ExperimentNotFoundError,
    ModelNotLoadedError,
    PINNModelService,
)

logger = logging.getLogger("aerotwin.backend")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


def create_app(settings: BackendSettings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    service = PINNModelService(
        artifacts_root=cfg.artifacts_root,
        preferred_experiment_id=cfg.preferred_experiment_id,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        loaded = service.load_best_available()
        if loaded is not None:
            logger.info(
                "Loaded PINN experiment '%s' from %s on device=%s",
                loaded.experiment_id,
                loaded.checkpoint_path,
                service.device,
            )
        else:
            logger.warning("Started without active PINN model: %s", service.load_error)
        yield

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description="Physics-Informed Neural Network inference backend for AeroTwin 2D transient thermal simulation.",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.model_service = service

    @app.middleware("http")
    async def log_requests(request: Request, call_next: Any):
        response = await call_next(request)
        logger.info("%s %s -> %s", request.method, request.url.path, response.status_code)
        return response

    @app.get("/")
    def root() -> dict[str, Any]:
        return {
            "name": cfg.app_name,
            "version": cfg.app_version,
            "status": "operational",
            "docs_url": "/docs",
        }

    @app.get("/health")
    def health() -> dict[str, Any]:
        active = service.active_model
        return {
            "status": "ok" if active is not None else "degraded",
            "device": str(service.device),
            "model_loaded": active is not None,
            "active_experiment_id": active.experiment_id if active is not None else None,
            "error": service.load_error,
        }

    @app.get("/experiments")
    def list_experiments() -> dict[str, Any]:
        exps = service.discover_experiments()
        return {
            "active_experiment_id": service.active_model.experiment_id if service.active_model else None,
            "count": len(exps),
            "experiments": exps,
        }

    @app.get("/geometries")
    def list_geometries() -> dict[str, Any]:
        import json
        from pathlib import Path

        geom_dir = Path(__file__).resolve().parents[2] / "datasets" / "geometries"
        items: list[dict[str, Any]] = []
        if geom_dir.is_dir():
            for meta_file in sorted(geom_dir.glob("*_metadata.json")):
                try:
                    items.append(json.loads(meta_file.read_text(encoding="utf-8")))
                except Exception:
                    continue
        return {"count": len(items), "geometries": items}

    @app.get("/model/info")
    def model_info(experiment_id: str | None = None) -> dict[str, Any]:
        loaded = _resolve_model(service, experiment_id)
        return {
            "experiment_id": loaded.experiment_id,
            "checkpoint_path": str(loaded.checkpoint_path),
            "device": str(service.device),
            "input_dim": 3,
            "output_dim": 1,
            "input_labels": ["x_m", "y_m", "t_sec"],
            "output_label": "temperature_k",
            "architecture": loaded.model.get_config(),
            "normalization": loaded.norm.to_dict(),
            "material_parameters": loaded.physics_params,
            "training_metadata": loaded.training_metadata,
            "validation_metrics": loaded.validation_metrics,
        }

    @app.post("/predict")
    def predict(req: PredictRequest) -> dict[str, Any]:
        try:
            return service.predict(req.x, req.y, req.t, experiment_id=req.experiment_id)
        except (DomainValidationError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ExperimentNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ModelNotLoadedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/predict/grid")
    def predict_grid(req: PredictGridRequest) -> dict[str, Any]:
        try:
            return service.predict_grid(
                nx=req.nx,
                ny=req.ny,
                time_sec=req.time_sec,
                x_min=req.x_min,
                x_max=req.x_max,
                y_min=req.y_min,
                y_max=req.y_max,
                experiment_id=req.experiment_id,
            )
        except (DomainValidationError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ExperimentNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ModelNotLoadedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/simulate")
    def simulate(req: SimulateRequest) -> dict[str, Any]:
        try:
            return service.simulate(
                time_steps=req.time_steps,
                nx=req.nx,
                ny=req.ny,
                experiment_id=req.experiment_id,
            )
        except (DomainValidationError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ExperimentNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ModelNotLoadedError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    return app


def _resolve_model(service: PINNModelService, experiment_id: str | None):
    try:
        return service.get_model_for_request(experiment_id)
    except ExperimentNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ModelNotLoadedError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Incompatible model checkpoint: {exc}") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


app = create_app()
