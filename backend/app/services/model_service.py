"""Metric-driven PINN checkpoint discovery, loading, and batched inference service."""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Ensure scientific-ml/src is importable without requiring editable pip install
_REPO_ROOT = Path(__file__).resolve().parents[3]
_SCIML_SRC = _REPO_ROOT / "scientific-ml" / "src"
if str(_SCIML_SRC) not in sys.path:
    sys.path.insert(0, str(_SCIML_SRC))

from aerotwin.pinn.model import HeatPINN2D, NormalizationStats  # noqa: E402
from aerotwin.pinn.trainer import compute_device  # noqa: E402


class DomainValidationError(ValueError):
    """Raised when requested coordinates/times fall outside the trained domain."""


class ExperimentNotFoundError(KeyError):
    """Raised when a requested experiment checkpoint cannot be found."""


class ModelNotLoadedError(RuntimeError):
    """Raised when inference is requested while no model is loaded."""


@dataclass
class LoadedPINNModel:
    experiment_id: str
    checkpoint_path: Path
    model: HeatPINN2D
    norm: NormalizationStats
    physics_params: dict[str, Any]
    training_metadata: dict[str, Any]
    validation_metrics: dict[str, Any] | None


class PINNModelService:
    """Manages checkpoint discovery, metric-based selection, and batched PyTorch inference."""

    def __init__(self, artifacts_root: str | Path, preferred_experiment_id: str | None = None) -> None:
        self.artifacts_root = Path(artifacts_root)
        self.preferred_experiment_id = preferred_experiment_id
        self.device = compute_device()
        self._cache: dict[str, LoadedPINNModel] = {}
        self.active_model: LoadedPINNModel | None = None
        self.load_error: str | None = None

    def discover_experiments(self) -> list[dict[str, Any]]:
        """Scan checkpoints and validation_metrics.json files, ranked by measured accuracy."""
        ckpt_map: dict[str, Path] = {}
        for folder in ("best", "latest"):
            ckpt_dir = self.artifacts_root / "checkpoints" / folder
            if ckpt_dir.is_dir():
                for pt_file in sorted(ckpt_dir.glob("*.pt")):
                    exp_id = pt_file.stem.replace(f"_{folder}", "")
                    ckpt_map.setdefault(exp_id, pt_file)

        # Also check experiments/<id>/model_checkpoint.pt only when self-contained and no sub-case ckpts exist
        exp_root = self.artifacts_root / "experiments"
        if exp_root.is_dir():
            for exp_dir in sorted(exp_root.iterdir()):
                if not exp_dir.is_dir():
                    continue
                has_subcases = any(k.startswith(f"{exp_dir.name}_") for k in ckpt_map)
                if exp_dir.name not in ckpt_map and not has_subcases:
                    candidate = exp_dir / "model_checkpoint.pt"
                    if candidate.is_file():
                        ckpt_map[exp_dir.name] = candidate

        records: list[dict[str, Any]] = []
        for exp_id, ckpt_path in ckpt_map.items():
            metrics_data = self._read_validation_metrics(exp_id)
            rel_l2, rmse_k, scope = self._extract_ranking_metric(metrics_data)
            records.append(
                {
                    "experiment_id": exp_id,
                    "checkpoint_path": str(ckpt_path),
                    "has_validation_metrics": metrics_data is not None,
                    "relative_l2": rel_l2,
                    "rmse_k": rmse_k,
                    "validation_scope": scope,
                    "validation_metrics": metrics_data,
                }
            )

        # Rank: validated full-field models first, then lowest relative_l2, then unvalidated
        records.sort(
            key=lambda r: (
                0 if r["has_validation_metrics"] else 1,
                0 if r["validation_scope"] == "full_field" else 1,
                r["relative_l2"] if r["relative_l2"] is not None else float("inf"),
                r["experiment_id"],
            )
        )
        return records

    def _read_validation_metrics(self, experiment_id: str) -> dict[str, Any] | None:
        base_id = experiment_id
        case_id: str | None = None
        for suffix in ("_noise_free_guess_8", "_low_noise_guess_8", "_noise_free_guess_2_5"):
            if experiment_id.endswith(suffix):
                base_id = experiment_id[: -len(suffix)]
                case_id = suffix.lstrip("_")
                break
        metrics_file = self.artifacts_root / "experiments" / base_id / "validation_metrics.json"
        if not metrics_file.is_file():
            return None
        try:
            data = json.loads(metrics_file.read_text(encoding="utf-8"))
        except Exception:
            return None

        if case_id and isinstance(data.get("all_cases"), list):
            for case in data["all_cases"]:
                if case.get("case_id") == case_id:
                    return {
                        "experiment_id": experiment_id,
                        "base_experiment_id": base_id,
                        "selected_case": case,
                    }
        return data

    @staticmethod
    def _extract_ranking_metric(metrics_data: dict[str, Any] | None) -> tuple[float | None, float | None, str]:
        if not metrics_data:
            return None, None, "unvalidated"
        if "pinn_vs_analytical" in metrics_data:
            pva = metrics_data["pinn_vs_analytical"]
            return float(pva["relative_l2"]), float(pva["rmse_k"]), "full_field"
        if "selected_case" in metrics_data and "held_out_sensor_metrics" in metrics_data["selected_case"]:
            hm = metrics_data["selected_case"]["held_out_sensor_metrics"]
            return float(hm["relative_l2"]), float(hm["rmse_k"]), "sparse_sensors"
        if "primary_case" in metrics_data and "held_out_sensor_metrics" in metrics_data["primary_case"]:
            hm = metrics_data["primary_case"]["held_out_sensor_metrics"]
            return float(hm["relative_l2"]), float(hm["rmse_k"]), "sparse_sensors"
        return None, None, "other"

    def load_best_available(self) -> LoadedPINNModel | None:
        """Load preferred_experiment_id or the highest-ranked validated experiment."""
        experiments = self.discover_experiments()
        if not experiments:
            self.active_model = None
            self.load_error = f"No trained PINN checkpoints found under {self.artifacts_root}"
            return None

        target_id = self.preferred_experiment_id or experiments[0]["experiment_id"]
        try:
            return self.select_experiment(target_id)
        except Exception as exc:
            self.active_model = None
            self.load_error = f"Failed to load checkpoint for '{target_id}': {exc}"
            return None

    def select_experiment(self, experiment_id: str) -> LoadedPINNModel:
        """Load (or retrieve from cache) a specific experiment checkpoint."""
        if experiment_id in self._cache:
            self.active_model = self._cache[experiment_id]
            self.load_error = None
            return self.active_model

        matches = [e for e in self.discover_experiments() if e["experiment_id"] == experiment_id]
        if not matches:
            raise ExperimentNotFoundError(f"Experiment '{experiment_id}' has no available checkpoint.")

        entry = matches[0]
        ckpt_path = Path(entry["checkpoint_path"])
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)

        if "model_config" not in ckpt or "normalization" not in ckpt:
            raise ValueError(
                f"Checkpoint '{ckpt_path}' is missing 'model_config' or 'normalization' metadata."
            )

        norm = NormalizationStats.from_dict(ckpt["normalization"])
        m_cfg = ckpt["model_config"]
        phys = dict(ckpt.get("physics_params", {}))
        inv_enabled = bool(m_cfg.get("inverse_enabled", False))
        inv_init = float(phys.get("k_w_m_k", 1.0)) if inv_enabled else None

        model = HeatPINN2D(
            hidden_layers=int(m_cfg["hidden_layers"]),
            neurons_per_layer=int(m_cfg["neurons_per_layer"]),
            activation=str(m_cfg["activation"]),
            normalization=norm,
            inverse_k_init=inv_init,
        ).to(self.device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        loaded = LoadedPINNModel(
            experiment_id=experiment_id,
            checkpoint_path=ckpt_path,
            model=model,
            norm=norm,
            physics_params=phys,
            training_metadata={
                "epoch": ckpt.get("epoch"),
                "best_loss": ckpt.get("best_loss"),
                "seed": ckpt.get("seed"),
                "training_config": ckpt.get("training_config"),
            },
            validation_metrics=entry["validation_metrics"],
        )
        self._cache[experiment_id] = loaded
        self.active_model = loaded
        self.load_error = None
        return loaded

    def get_model_for_request(self, experiment_id: str | None = None) -> LoadedPINNModel:
        if experiment_id:
            return self.select_experiment(experiment_id)
        if self.active_model is None:
            raise ModelNotLoadedError(self.load_error or "No PINN model is currently loaded.")
        return self.active_model

    @staticmethod
    def _validate_bounds(
        x: np.ndarray,
        y: np.ndarray,
        t: np.ndarray,
        norm: NormalizationStats,
    ) -> None:
        eps = 1e-9
        if np.any(x < norm.x_min - eps) or np.any(x > norm.x_max + eps):
            raise DomainValidationError(
                f"x coordinates must lie within trained domain [{norm.x_min}, {norm.x_max}] m."
            )
        if np.any(y < norm.y_min - eps) or np.any(y > norm.y_max + eps):
            raise DomainValidationError(
                f"y coordinates must lie within trained domain [{norm.y_min}, {norm.y_max}] m."
            )
        if np.any(t < norm.t_min - eps) or np.any(t > norm.t_max + eps):
            raise DomainValidationError(
                f"t values must lie within trained horizon [{norm.t_min}, {norm.t_max}] s."
            )

    def predict(
        self,
        x: list[float],
        y: list[float],
        t: list[float],
        experiment_id: str | None = None,
    ) -> dict[str, Any]:
        loaded = self.get_model_for_request(experiment_id)
        xa = np.asarray(x, dtype=np.float32)
        ya = np.asarray(y, dtype=np.float32)
        ta = np.asarray(t, dtype=np.float32)
        self._validate_bounds(xa, ya, ta, loaded.norm)

        t0 = time.perf_counter()
        with torch.no_grad():
            tx = torch.from_numpy(xa).to(self.device).unsqueeze(1)
            ty = torch.from_numpy(ya).to(self.device).unsqueeze(1)
            tt = torch.from_numpy(ta).to(self.device).unsqueeze(1)
            preds = loaded.model(tx, ty, tt).squeeze(1).cpu().numpy()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "experiment_id": loaded.experiment_id,
            "units": "K",
            "count": int(preds.size),
            "temperature_k": [float(v) for v in preds.tolist()],
            "inference_ms": round(elapsed_ms, 3),
            "device": str(self.device),
        }

    def predict_grid(
        self,
        nx: int,
        ny: int,
        time_sec: float,
        x_min: float | None = None,
        x_max: float | None = None,
        y_min: float | None = None,
        y_max: float | None = None,
        experiment_id: str | None = None,
    ) -> dict[str, Any]:
        loaded = self.get_model_for_request(experiment_id)
        norm = loaded.norm
        x0 = norm.x_min if x_min is None else x_min
        x1 = norm.x_max if x_max is None else x_max
        y0 = norm.y_min if y_min is None else y_min
        y1 = norm.y_max if y_max is None else y_max
        if x0 >= x1 or y0 >= y1:
            raise DomainValidationError("Grid bounds must satisfy x_min < x_max and y_min < y_max.")

        xs = np.linspace(x0, x1, nx, dtype=np.float32)
        ys = np.linspace(y0, y1, ny, dtype=np.float32)
        xx, yy = np.meshgrid(xs, ys, indexing="ij")
        tt = np.full(xx.size, time_sec, dtype=np.float32)
        self._validate_bounds(xx.ravel(), yy.ravel(), tt, norm)

        t0 = time.perf_counter()
        with torch.no_grad():
            tx = torch.from_numpy(xx.ravel()).to(self.device).unsqueeze(1)
            ty = torch.from_numpy(yy.ravel()).to(self.device).unsqueeze(1)
            tz = torch.from_numpy(tt).to(self.device).unsqueeze(1)
            grid = loaded.model(tx, ty, tz).cpu().numpy().reshape((nx, ny))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "experiment_id": loaded.experiment_id,
            "units": "K",
            "time_sec": float(time_sec),
            "nx": nx,
            "ny": ny,
            "x_coords": [float(v) for v in xs.tolist()],
            "y_coords": [float(v) for v in ys.tolist()],
            "temperature_k": [[float(c) for c in row] for row in grid.tolist()],
            "t_min_k": float(np.min(grid)),
            "t_max_k": float(np.max(grid)),
            "t_mean_k": float(np.mean(grid)),
            "inference_ms": round(elapsed_ms, 3),
        }

    def simulate(
        self,
        time_steps: list[float],
        nx: int,
        ny: int,
        experiment_id: str | None = None,
    ) -> dict[str, Any]:
        loaded = self.get_model_for_request(experiment_id)
        frames = []
        t0 = time.perf_counter()
        for ts in time_steps:
            grid_res = self.predict_grid(nx=nx, ny=ny, time_sec=ts, experiment_id=loaded.experiment_id)
            frames.append(
                {
                    "time_sec": grid_res["time_sec"],
                    "t_min_k": grid_res["t_min_k"],
                    "t_max_k": grid_res["t_max_k"],
                    "t_mean_k": grid_res["t_mean_k"],
                    "temperature_k": grid_res["temperature_k"],
                }
            )
        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "experiment_id": loaded.experiment_id,
            "units": "K",
            "nx": nx,
            "ny": ny,
            "total_inference_ms": round(total_ms, 3),
            "frames": frames,
        }
