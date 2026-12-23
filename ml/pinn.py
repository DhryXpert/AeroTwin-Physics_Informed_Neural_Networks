"""DeepXDE 3D transient heat PINN setup for the parametric turbine blade.

Plain-language physics summary:
- Coordinates are dimensionless: space (x*, y*, z*) is scaled by root chord
  L_ref, time tau in [0, 1] is scaled by 10 s, and theta in [0, 1] maps
  [300 K, 1250 K].
- Governing PDE: d(theta)/d(tau) = Fo(k_tilde) * Laplacian(theta).
- Boundary & initial conditions:
  * Initial (tau = 0): cool blade theta = 0 (300 K).
  * Root (z* = 0): Dirichlet cooled base theta = 0.
  * Tip (z* = H*): insulated Neumann d(theta)/dn = 0.
  * Airfoil skin: convective RobinBC d(theta)/dn = -Bi(k_tilde) * (theta - theta_gas),
    with gas temperature hottest at the leading edge and cooling toward root/TE.
"""

from __future__ import annotations

import os

os.environ.setdefault("DDE_BACKEND", "pytorch")

import deepxde as dde
import numpy as np
import torch
from deepxde.geometry.sampler import sample

from ml.config import (
    H_CONV_BASE,
    H_CONV_LE,
    H_STAR,
    bi_for_k_ratio,
    fo_for_k_ratio,
)
from ml.geometry import (
    blade_boundary_normal,
    blade_inside,
    blade_on_boundary,
    local_star_to_global,
    naca2412_camber_thickness,
)


class TurbineBladeGeometry(dde.geometry.Geometry):
    """DeepXDE Geometry wrapping the dimensionless twisted NACA 2412 blade."""

    def __init__(self, boundary_tol: float = 1.0e-3) -> None:
        self.tol = boundary_tol
        real_np = dde.config.real(np)
        xmin = np.array([-0.15, -0.35, 0.0], dtype=real_np)
        xmax = np.array([1.05, 0.45, H_STAR], dtype=real_np)
        diam = float(np.linalg.norm(xmax - xmin))
        super().__init__(dim=3, bbox=(xmin, xmax), diam=diam)

    def inside(self, x: np.ndarray) -> np.ndarray:
        return blade_inside(x)

    def on_boundary(self, x: np.ndarray) -> np.ndarray:
        return blade_on_boundary(x, tol=self.tol)

    def boundary_normal(self, x: np.ndarray) -> np.ndarray:
        return blade_boundary_normal(x, tol=self.tol).astype(dde.config.real(np))

    def random_points(self, n: int, random: str = "pseudo") -> np.ndarray:
        """Sample n points inside the blade honoring DeepXDE sampler names (e.g. Hammersley)."""
        u = sample(n, 3, sampler=random)
        s = 0.5 * (1.0 - np.cos(np.pi * u[:, 0]))
        yc, _, yt, _ = naca2412_camber_thickness(s)
        eta = yc + (2.0 * u[:, 1] - 1.0) * yt
        z = u[:, 2] * H_STAR
        return local_star_to_global(s, eta, z).astype(dde.config.real(np))

    def uniform_points(self, n: int, boundary: bool = True) -> np.ndarray:
        return self.random_points(n, random="Hammersley")

    def random_boundary_points(self, n: int, random: str = "pseudo") -> np.ndarray:
        """Sample n boundary points distributed across skin (~84%), root (~8%), and tip (~8%)."""
        n_root = max(1, int(0.08 * n))
        n_tip = max(1, int(0.08 * n))
        n_skin = max(1, n - n_root - n_tip)

        # Airfoil skin: (u_s, u_z) with alternating upper/lower sides
        u_skin = sample(n_skin, 2, sampler=random)
        s_skin = 0.5 * (1.0 - np.cos(np.pi * u_skin[:, 0]))
        yc_s, _, yt_s, _ = naca2412_camber_thickness(s_skin)
        upper_mask = np.arange(n_skin) % 2 == 0
        eta_skin = np.where(upper_mask, yc_s + yt_s, yc_s - yt_s)
        z_skin = u_skin[:, 1] * H_STAR
        pts_skin = local_star_to_global(s_skin, eta_skin, z_skin)

        # Root (z = 0) and tip (z = H_STAR)
        def _cap_points(count: int, z_val: float) -> np.ndarray:
            u_cap = sample(count, 2, sampler=random)
            s_c = 0.5 * (1.0 - np.cos(np.pi * u_cap[:, 0]))
            yc_c, _, yt_c, _ = naca2412_camber_thickness(s_c)
            eta_c = yc_c + (2.0 * u_cap[:, 1] - 1.0) * yt_c
            return local_star_to_global(s_c, eta_c, np.full(count, z_val))

        pts_root = _cap_points(n_root, 0.0)
        pts_tip = _cap_points(n_tip, H_STAR)
        return np.vstack([pts_skin, pts_root, pts_tip]).astype(dde.config.real(np))


def build_heat_pinn(
    k_ratio=1.0,
    num_domain: int = 16384,
    num_boundary: int = 4096,
    num_initial: int = 2048,
    hidden_layers: tuple[int, ...] = (64, 64, 64, 64),
    train_distribution: str = "Hammersley",
    extra_bcs: list | None = None,
    anchors: np.ndarray | None = None,
) -> tuple[dde.Model, dde.data.TimePDE, dde.geometry.GeometryXTime]:
    """Build the DeepXDE TimePDE + FNN model for 3D transient blade heat conduction.

    Args:
        k_ratio: Dimensionless conductivity multiplier (k / k_ref). Pass 1.0 for
            forward simulation, or a `dde.Variable` for inverse parameter discovery
            so both Fo and convective Bi update consistently.
    """
    geom = TurbineBladeGeometry()
    timedomain = dde.geometry.TimeDomain(0.0, 1.0)
    geomtime = dde.geometry.GeometryXTime(geom, timedomain)

    def pde(x, theta):
        d_tau = dde.grad.jacobian(theta, x, i=0, j=3)
        d2_xx = dde.grad.hessian(theta, x, i=0, j=0)
        d2_yy = dde.grad.hessian(theta, x, i=1, j=1)
        d2_zz = dde.grad.hessian(theta, x, i=2, j=2)
        return d_tau - fo_for_k_ratio(k_ratio) * (d2_xx + d2_yy + d2_zz)

    def on_root(x, on_b):
        return on_b and bool(np.isclose(x[2], 0.0, atol=geom.tol))

    def on_tip(x, on_b):
        return on_b and bool(np.isclose(x[2], H_STAR, atol=geom.tol))

    def on_skin(x, on_b):
        return on_b and (geom.tol < x[2] < H_STAR - geom.tol)

    def skin_robin_rhs(x, theta):
        # DeepXDE RobinBC enforces d(theta)/dn = func(x, theta).
        # Physical convection -k dT/dn = h(T - T_gas) => d(theta)/dn = -Bi * (theta - theta_gas).
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x, dtype=theta.dtype, device=theta.device)
        x_chord = torch.clamp(x[:, 0:1], 0.0, 1.0)
        z_frac = torch.clamp(x[:, 2:3] / H_STAR, 0.0, 1.0)

        # Hot gas peaks near leading edge (x_chord=0) and upper span; cooler near root/TE.
        theta_gas = (0.72 + 0.28 * torch.exp(-3.0 * x_chord)) * (0.75 + 0.25 * z_frac)
        h_local = H_CONV_BASE + (H_CONV_LE - H_CONV_BASE) * torch.exp(-5.0 * x_chord)
        # Detach trainable k_ratio in Bi so early skin-gradient underfitting cannot bias k upward.
        k_bi = torch.clamp(k_ratio.detach(), min=0.1) if isinstance(k_ratio, torch.Tensor) else k_ratio
        bi = bi_for_k_ratio(h_local, k_bi)
        return -bi * (theta - theta_gas)

    ic = dde.icbc.IC(geomtime, lambda x: 0.0, lambda _, on_init: on_init)
    bc_root = dde.icbc.DirichletBC(geomtime, lambda x: 0.0, on_root)
    bc_tip = dde.icbc.NeumannBC(geomtime, lambda x: 0.0, on_tip)
    bc_skin = dde.icbc.RobinBC(geomtime, skin_robin_rhs, on_skin)

    ic_bcs = [bc_root, bc_tip, bc_skin, ic]
    if extra_bcs:
        ic_bcs.extend(extra_bcs)

    data = dde.data.TimePDE(
        geomtime,
        pde,
        ic_bcs,
        num_domain=num_domain,
        num_boundary=num_boundary,
        num_initial=num_initial,
        train_distribution=train_distribution,
        anchors=anchors,
    )

    net = dde.nn.FNN([4] + list(hidden_layers) + [1], "tanh", "Glorot normal")

    # Rescale thin-blade coordinates to roughly [-1, 1]^4 inside the network forward pass
    # while keeping DeepXDE PDE derivatives in clean dimensionless coordinates.
    def feature_transform(x):
        scale = torch.tensor([0.5, 0.25, 0.5 * H_STAR, 0.5], dtype=x.dtype, device=x.device)
        shift = torch.tensor([0.45, 0.0, 0.5 * H_STAR, 0.5], dtype=x.dtype, device=x.device)
        return (x - shift) / scale

    net.apply_feature_transform(feature_transform)
    model = dde.Model(data, net)
    return model, data, geomtime
