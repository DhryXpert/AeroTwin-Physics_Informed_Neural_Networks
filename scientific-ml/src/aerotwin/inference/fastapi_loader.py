"""Model export bundle and FastAPI inference loader for Colab -> Local handoff."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..pinn.model import HeatPINN2D, NormalizationStats


def export_model_bundle(
    model: HeatPINN2D,
    export_dir: str | Path,
    material_dict: dict[str, Any],
    metrics_dict: dict[str, Any],
    validation_report: dict[str, Any],
    experiment_id: str,
) -> dict[str, Path]:
    """
    Export the 7 standardized AeroTwin inference artifacts:
      model_state.pt, config.json, normalization.json, material.json,
      metrics.json, metadata.json, validation_report.json
    """
    out = Path(export_dir)
    out.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}
    model_path = out / "model_state.pt"
    torch.save(model.state_dict(), model_path)
    paths["model_state.pt"] = model_path

    files = {
        "config.json": model.get_config(),
        "normalization.json": model.norm.to_dict(),
        "material.json": material_dict,
        "metrics.json": metrics_dict,
        "metadata.json": {
            "experiment_id": experiment_id,
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "framework": "pytorch",
            "torch_version": torch.__version__,
            "physics_scope": "2D transient heat conduction",
        },
        "validation_report.json": validation_report,
    }
    for fname, payload in files.items():
        fpath = out / fname
        fpath.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        paths[fname] = fpath

    return paths


class AeroTwinInferenceEngine:
    """Loads an exported AeroTwin model bundle and serves Kelvin predictions."""

    def __init__(self, bundle_dir: str | Path, device: str | torch.device = "cpu") -> None:
        self.bundle_dir = Path(bundle_dir)
        self.device = torch.device(device)
        required = ("model_state.pt", "config.json", "normalization.json", "metadata.json")
        for req in required:
            if not (self.bundle_dir / req).is_file():
                raise FileNotFoundError(f"Missing exported artifact '{req}' in {self.bundle_dir}")

        self.config = json.loads((self.bundle_dir / "config.json").read_text(encoding="utf-8"))
        self.norm = NormalizationStats.from_dict(
            json.loads((self.bundle_dir / "normalization.json").read_text(encoding="utf-8"))
        )
        self.metadata = json.loads((self.bundle_dir / "metadata.json").read_text(encoding="utf-8"))

        self.model = HeatPINN2D(
            hidden_layers=int(self.config["hidden_layers"]),
            neurons_per_layer=int(self.config["neurons_per_layer"]),
            activation=str(self.config["activation"]),
            normalization=self.norm,
            inverse_k_init=1.0 if self.config.get("inverse_enabled") else None,
        ).to(self.device)
        state = torch.load(self.bundle_dir / "model_state.pt", map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()

    @torch.no_grad()
    def predict(self, x: list[float], y: list[float], t: list[float]) -> list[float]:
        if not (len(x) == len(y) == len(t)) or len(x) == 0:
            raise ValueError("x, y, and t must be non-empty lists of equal length.")
        tx = torch.tensor(x, dtype=torch.float32, device=self.device).unsqueeze(1)
        ty = torch.tensor(y, dtype=torch.float32, device=self.device).unsqueeze(1)
        tt = torch.tensor(t, dtype=torch.float32, device=self.device).unsqueeze(1)
        out = self.model(tx, ty, tt).squeeze(1)
        return [float(v) for v in out.cpu().tolist()]


class InferenceRequest(BaseModel):
    x: list[float] = Field(..., min_length=1)
    y: list[float] = Field(..., min_length=1)
    t: list[float] = Field(..., min_length=1)


def create_inference_app(bundle_dir: str | Path) -> FastAPI:
    """Create a FastAPI app serving predictions from an exported AeroTwin bundle."""
    engine = AeroTwinInferenceEngine(bundle_dir)
    app = FastAPI(title="AeroTwin Inference Service", version="0.1.0")

    @app.get("/api/v1/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "metadata": engine.metadata}

    @app.get("/api/v1/model/metadata")
    def model_metadata() -> dict[str, Any]:
        return {
            "config": engine.config,
            "normalization": engine.norm.to_dict(),
            "metadata": engine.metadata,
        }

    @app.post("/api/v1/inference/predict")
    def predict(req: InferenceRequest) -> dict[str, Any]:
        if not (len(req.x) == len(req.y) == len(req.t)):
            raise HTTPException(
                status_code=422,
                detail="Coordinate arrays x, y, and t must have identical lengths.",
            )
        temps = engine.predict(req.x, req.y, req.t)
        return {
            "unit": "K",
            "count": len(temps),
            "temperature_k": temps,
            "metadata": engine.metadata,
        }

    return app
