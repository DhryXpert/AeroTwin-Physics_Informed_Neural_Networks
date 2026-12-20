"""Backend runtime configuration for AeroTwin FastAPI inference service."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _default_artifacts_root() -> Path:
    repo_root = Path(__file__).resolve().parents[3]
    return Path(os.environ.get("AEROTWIN_ARTIFACTS_ROOT", repo_root / "artifacts" / "AeroTwin_Artifacts"))


def _default_cors_origins() -> tuple[str, ...]:
    raw = os.environ.get("AEROTWIN_CORS_ORIGINS")
    if raw:
        origins = tuple(item.strip() for item in raw.split(",") if item.strip())
        if origins:
            return origins
    return (
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    )


@dataclass(frozen=True)
class BackendSettings:
    app_name: str = "AeroTwin PINN Inference API"
    app_version: str = "0.1.0"
    artifacts_root: Path = _default_artifacts_root()
    preferred_experiment_id: str | None = os.environ.get("AEROTWIN_EXPERIMENT_ID") or None
    cors_origins: tuple[str, ...] = _default_cors_origins()


def get_settings() -> BackendSettings:
    return BackendSettings(
        artifacts_root=_default_artifacts_root(),
        preferred_experiment_id=os.environ.get("AEROTWIN_EXPERIMENT_ID") or None,
        cors_origins=_default_cors_origins(),
    )
