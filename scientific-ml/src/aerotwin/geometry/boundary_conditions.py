"""Modular thermal boundary condition definitions with explicit provenance tracking."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

BCKind = Literal["dirichlet", "neumann", "robin"]
ProvenanceKind = Literal["measured", "published", "assumed_engineering", "synthetic_demo"]


@dataclass
class BoundaryConditionSpec:
    """Single surface thermal boundary condition with source provenance."""

    zone: str
    kind: BCKind
    provenance: ProvenanceKind
    citation: str
    temp_k: float | None = None          # For Dirichlet: T = temp_k
    heat_flux_w_m2: float | None = None  # For Neumann: -k grad(T)·n = q''
    h_w_m2_k: float | None = None        # For Robin: -k grad(T)·n = h(T - T_inf)
    t_inf_k: float | None = None         # For Robin bulk gas/coolant temperature

    def __post_init__(self) -> None:
        if self.kind == "dirichlet" and self.temp_k is None:
            raise ValueError(f"Dirichlet BC on '{self.zone}' requires temp_k.")
        if self.kind == "neumann" and self.heat_flux_w_m2 is None:
            raise ValueError(f"Neumann BC on '{self.zone}' requires heat_flux_w_m2.")
        if self.kind == "robin" and (self.h_w_m2_k is None or self.t_inf_k is None):
            raise ValueError(f"Robin BC on '{self.zone}' requires h_w_m2_k and t_inf_k.")
        if self.kind == "robin" and self.h_w_m2_k is not None and self.h_w_m2_k < 0:
            raise ValueError(f"Robin BC h_w_m2_k on '{self.zone}' must be non-negative.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BladeBoundaryConditionSet:
    """Complete per-zone BC specification for a 2D turbine blade cross-section."""

    name: str
    zones: dict[str, BoundaryConditionSpec] = field(default_factory=dict)

    def get_zone_bc(self, zone: str) -> BoundaryConditionSpec:
        if zone not in self.zones:
            raise KeyError(f"No boundary condition defined for zone '{zone}'.")
        return self.zones[zone]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "zones": {k: v.to_dict() for k, v in self.zones.items()},
        }


def build_synthetic_demo_blade_bcs() -> BladeBoundaryConditionSet:
    """
    Clearly labeled SYNTHETIC DEMO boundary conditions for pipeline testing only.
    NOT experimentally measured VKI LS-94 data.
    """
    cite = "Synthetic engineering demonstration values (NOT real VKI LS-94 measurements)."
    return BladeBoundaryConditionSet(
        name="synthetic_demo_hpt_convection",
        zones={
            "leading_edge": BoundaryConditionSpec(
                zone="leading_edge",
                kind="robin",
                provenance="synthetic_demo",
                citation=cite,
                h_w_m2_k=1200.0,
                t_inf_k=1350.0,
            ),
            "suction_side": BoundaryConditionSpec(
                zone="suction_side",
                kind="robin",
                provenance="synthetic_demo",
                citation=cite,
                h_w_m2_k=800.0,
                t_inf_k=1250.0,
            ),
            "pressure_side": BoundaryConditionSpec(
                zone="pressure_side",
                kind="robin",
                provenance="synthetic_demo",
                citation=cite,
                h_w_m2_k=700.0,
                t_inf_k=1200.0,
            ),
            "trailing_edge": BoundaryConditionSpec(
                zone="trailing_edge",
                kind="robin",
                provenance="synthetic_demo",
                citation=cite,
                h_w_m2_k=900.0,
                t_inf_k=1180.0,
            ),
        },
    )
