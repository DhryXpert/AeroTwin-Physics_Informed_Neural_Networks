"""2D transient heat conduction analytical solution, FDM solver, and error metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass
class MaterialProperties:
    """Isotropic solid thermal properties in SI units."""

    rho_kg_m3: float = 1000.0
    cp_j_kg_k: float = 100.0
    k_w_m_k: float = 5.0

    @property
    def alpha(self) -> float:
        """Thermal diffusivity alpha = k / (rho * cp) in m^2/s."""
        if self.rho_kg_m3 <= 0 or self.cp_j_kg_k <= 0 or self.k_w_m_k <= 0:
            raise ValueError("Material properties rho, cp, and k must be strictly positive.")
        return self.k_w_m_k / (self.rho_kg_m3 * self.cp_j_kg_k)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["alpha_m2_s"] = self.alpha
        return data


@dataclass
class Domain2D:
    """2D rectangular spatial-temporal domain in SI units (meters, seconds)."""

    x_min: float = 0.0
    x_max: float = 0.10
    y_min: float = 0.0
    y_max: float = 0.05
    t_min: float = 0.0
    t_max: float = 20.0

    @property
    def lx(self) -> float:
        return self.x_max - self.x_min

    @property
    def ly(self) -> float:
        return self.y_max - self.y_min

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def analytical_heat_2d(
    x: np.ndarray,
    y: np.ndarray,
    t: np.ndarray | float,
    domain: Domain2D,
    material: MaterialProperties,
    t_ambient_k: float = 600.0,
    amplitude_k: float = 300.0,
) -> np.ndarray:
    """
    Closed-form analytical solution for 2D transient heat conduction with
    homogeneous Dirichlet boundary T = t_ambient_k on all 4 edges and initial
    sinusoidal temperature excess:
      T(x, y, 0) = t_ambient_k + amplitude_k * sin(pi*(x-x_min)/Lx) * sin(pi*(y-y_min)/Ly).
    """
    alpha = material.alpha
    xi = (x - domain.x_min) / domain.lx
    eta = (y - domain.y_min) / domain.ly
    decay = np.exp(
        -alpha
        * (np.pi**2)
        * ((1.0 / (domain.lx**2)) + (1.0 / (domain.ly**2)))
        * (t - domain.t_min)
    )
    return t_ambient_k + amplitude_k * decay * np.sin(np.pi * xi) * np.sin(np.pi * eta)


def check_fdm_stability(
    alpha: float,
    dx: float,
    dy: float,
    dt: float,
) -> tuple[bool, float]:
    """
    Verify 2D explicit FTCS stability criterion:
      alpha * dt * (1/dx^2 + 1/dy^2) <= 0.5
    When dx == dy, this simplifies to alpha * dt / dx^2 <= 0.25.
    """
    cfl_sum = alpha * dt * ((1.0 / (dx**2)) + (1.0 / (dy**2)))
    return cfl_sum <= 0.5 + 1e-12, float(cfl_sum)


def solve_fdm_2d_explicit(
    domain: Domain2D,
    material: MaterialProperties,
    nx: int = 41,
    ny: int = 21,
    t_ambient_k: float = 600.0,
    amplitude_k: float = 300.0,
    q_source_w_m3: float = 0.0,
    cfl_safety: float = 0.85,
) -> dict[str, Any]:
    """
    Solve the 2D transient heat equation using explicit FTCS finite differences
    with automatic CFL-safe time step selection.
    """
    if not (0.0 < cfl_safety <= 1.0):
        raise ValueError("cfl_safety must be in (0, 1].")

    x = np.linspace(domain.x_min, domain.x_max, nx)
    y = np.linspace(domain.y_min, domain.y_max, ny)
    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])
    alpha = material.alpha

    dt_max = 0.5 / (alpha * ((1.0 / (dx**2)) + (1.0 / (dy**2))))
    dt_target = dt_max * cfl_safety
    nt = max(2, int(np.ceil((domain.t_max - domain.t_min) / dt_target)) + 1)
    t_grid = np.linspace(domain.t_min, domain.t_max, nt)
    dt = float(t_grid[1] - t_grid[0])

    is_stable, cfl_value = check_fdm_stability(alpha, dx, dy, dt)
    if not is_stable:
        raise RuntimeError(f"FDM stability check failed: CFL sum={cfl_value:.4f} > 0.5")

    xx, yy = np.meshgrid(x, y, indexing="ij")
    temp = analytical_heat_2d(xx, yy, domain.t_min, domain, material, t_ambient_k, amplitude_k)
    snapshots = np.zeros((nt, nx, ny), dtype=np.float64)
    snapshots[0] = temp.copy()

    rx = alpha * dt / (dx**2)
    ry = alpha * dt / (dy**2)
    source_term = (q_source_w_m3 / (material.rho_kg_m3 * material.cp_j_kg_k)) * dt

    for n in range(1, nt):
        next_t = temp.copy()
        next_t[1:-1, 1:-1] = (
            temp[1:-1, 1:-1]
            + rx * (temp[2:, 1:-1] - 2.0 * temp[1:-1, 1:-1] + temp[:-2, 1:-1])
            + ry * (temp[1:-1, 2:] - 2.0 * temp[1:-1, 1:-1] + temp[1:-1, :-2])
            + source_term
        )
        # Homogeneous Dirichlet boundary conditions
        next_t[0, :] = t_ambient_k
        next_t[-1, :] = t_ambient_k
        next_t[:, 0] = t_ambient_k
        next_t[:, -1] = t_ambient_k
        temp = next_t
        snapshots[n] = temp

    return {
        "x": x,
        "y": y,
        "t": t_grid,
        "dx": dx,
        "dy": dy,
        "dt": dt,
        "cfl_sum": cfl_value,
        "temperature_k": snapshots,
    }


def compute_error_metrics(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, Relative L2 error, and Max Absolute Error."""
    diff = pred.astype(np.float64) - ref.astype(np.float64)
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff**2)))
    max_err = float(np.max(np.abs(diff)))
    ref_norm = float(np.linalg.norm(ref.astype(np.float64)))
    rel_l2 = float(np.linalg.norm(diff) / ref_norm) if ref_norm > 0 else 0.0
    return {
        "mae_k": mae,
        "rmse_k": rmse,
        "relative_l2": rel_l2,
        "max_abs_error_k": max_err,
    }
