"""Geometry-aware PINN boundary residual operators (preserving EXP-001/002/003 untouched)."""

from __future__ import annotations

import torch

from ..physics.heat_2d import MaterialProperties
from ..pinn.model import HeatPINN2D
from .boundary_conditions import BoundaryConditionSpec


def compute_surface_bc_residual(
    model: HeatPINN2D,
    x: torch.Tensor,
    y: torch.Tensor,
    t: torch.Tensor,
    nx: torch.Tensor,
    ny: torch.Tensor,
    bc: BoundaryConditionSpec,
    material: MaterialProperties,
) -> torch.Tensor:
    """
    Evaluate surface BC residual on arbitrary curved blade boundaries using outward unit normal (nx, ny):
      - Dirichlet: T - T_bc
      - Neumann:   -k (dT/dx * nx + dT/dy * ny) - q''
      - Robin:     -k (dT/dx * nx + dT/dy * ny) - h (T - T_inf)
    """
    x_req = x.detach().clone().requires_grad_(True)
    y_req = y.detach().clone().requires_grad_(True)
    t_req = t.detach().clone().requires_grad_(True)

    temp = model(x_req, y_req, t_req)
    if bc.kind == "dirichlet":
        return temp - float(bc.temp_k)

    ones = torch.ones_like(temp)
    dT_dx = torch.autograd.grad(temp, x_req, grad_outputs=ones, create_graph=True)[0]
    dT_dy = torch.autograd.grad(temp, y_req, grad_outputs=ones, create_graph=True)[0]
    normal_flux = -material.k_w_m_k * (dT_dx * nx + dT_dy * ny)

    if bc.kind == "neumann":
        return normal_flux - float(bc.heat_flux_w_m2)
    if bc.kind == "robin":
        return normal_flux - float(bc.h_w_m2_k) * (temp - float(bc.t_inf_k))
    raise ValueError(f"Unsupported BC kind: {bc.kind}")
