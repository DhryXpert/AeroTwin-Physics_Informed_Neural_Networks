"""Strict Pydantic v2 request/response schemas for AeroTwin PINN inference."""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


def _ensure_finite_list(values: list[float], field_name: str) -> list[float]:
    for idx, v in enumerate(values):
        if not math.isfinite(v):
            raise ValueError(f"{field_name}[{idx}] must be finite (got {v}).")
    return values


class PredictRequest(BaseModel):
    x: list[float] = Field(..., min_length=1, max_length=50000, description="Spatial x coordinates (m)")
    y: list[float] = Field(..., min_length=1, max_length=50000, description="Spatial y coordinates (m)")
    t: list[float] = Field(..., min_length=1, max_length=50000, description="Time values (s)")
    experiment_id: str | None = Field(default=None, description="Optional experiment ID override")

    @field_validator("x", "y", "t")
    @classmethod
    def check_finite(cls, v: list[float], info: Any) -> list[float]:
        return _ensure_finite_list(v, info.field_name)

    @field_validator("t")
    @classmethod
    def check_non_negative_time(cls, v: list[float]) -> list[float]:
        for idx, tv in enumerate(v):
            if tv < 0.0:
                raise ValueError(f"t[{idx}] must be non-negative (got {tv}).")
        return v

    @model_validator(mode="after")
    def check_equal_lengths(self) -> "PredictRequest":
        if not (len(self.x) == len(self.y) == len(self.t)):
            raise ValueError(
                f"Coordinate arrays must have equal length (got x={len(self.x)}, y={len(self.y)}, t={len(self.t)})."
            )
        return self


class PredictGridRequest(BaseModel):
    nx: int = Field(default=41, ge=2, le=200, description="Grid points along x")
    ny: int = Field(default=41, ge=2, le=200, description="Grid points along y")
    time_sec: float = Field(default=5.0, ge=0.0, description="Evaluation time (s)")
    x_min: float | None = Field(default=None)
    x_max: float | None = Field(default=None)
    y_min: float | None = Field(default=None)
    y_max: float | None = Field(default=None)
    experiment_id: str | None = Field(default=None)

    @field_validator("time_sec", "x_min", "x_max", "y_min", "y_max")
    @classmethod
    def check_finite_scalar(cls, v: float | None, info: Any) -> float | None:
        if v is not None and not math.isfinite(v):
            raise ValueError(f"{info.field_name} must be finite.")
        return v


class SimulateRequest(BaseModel):
    time_steps: list[float] = Field(
        default=[0.0, 2.0, 5.0, 8.0, 10.0],
        min_length=1,
        max_length=50,
        description="Sequence of time steps (s) to evaluate",
    )
    nx: int = Field(default=25, ge=2, le=80)
    ny: int = Field(default=25, ge=2, le=80)
    experiment_id: str | None = Field(default=None)

    @field_validator("time_steps")
    @classmethod
    def check_times(cls, v: list[float]) -> list[float]:
        _ensure_finite_list(v, "time_steps")
        for idx, tv in enumerate(v):
            if tv < 0.0:
                raise ValueError(f"time_steps[{idx}] must be >= 0 (got {tv}).")
        return v
