"""Mid-Project Review: 3D Finite-Difference reference solver, PDE physics audit, and heatmap export.

Plain-language summary:
- `solve_3d_fd_heat`: Solves the exact same dimensionless 3D heat equation
  d(theta)/d(tau) = Fo * Laplacian(theta) on a Cartesian grid masked to the
  NACA 2412 blade (`blade_inside`), using explicit time stepping under CFL stability.
- `run_physics_audit`: Samples fresh unseen points inside the blade (never used
  during PINN training), evaluates the PyTorch autograd PDE residual, and compares
  PINN predictions against the 3D FD reference (relative L2 error and Kelvin RMSE).
- `export_heatmap_json`: Evaluates temperatures on the surface vertices of
  `web/public/blade_mesh.json` at t = [1s, 5s, 10s] for the 3D heatmap viewer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ml.config import (
    CHORD,
    FO_REF,
    H_CONV_BASE,
    H_CONV_LE,
    H_STAR,
    SEED,
    T_COOL,
    T_GAS,
    T_MAX,
    bi_for_k_ratio,
    to_kelvin,
)
from ml.geometry import (
    blade_inside,
    local_star_to_global,
    naca2412_camber_thickness,
)


def _robin_params(x_star: np.ndarray, z_star: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Match the convective gas temperature and Biot number used in ml/pinn.py."""
    x_chord = np.clip(x_star, 0.0, 1.0)
    z_frac = np.clip(z_star / H_STAR, 0.0, 1.0)
    theta_gas = (0.72 + 0.28 * np.exp(-3.0 * x_chord)) * (0.75 + 0.25 * z_frac)
    h_local = H_CONV_BASE + (H_CONV_LE - H_CONV_BASE) * np.exp(-5.0 * x_chord)
    bi = bi_for_k_ratio(h_local, 1.0)
    return theta_gas, bi


def solve_3d_fd_heat(
    nx: int = 34,
    ny: int = 20,
    nz: int = 41,
    snapshot_taus: tuple[float, ...] = (0.1, 0.5, 1.0),
    k_ratio: float = 1.0,
) -> dict[str, Any]:
    """Solve dimensionless 3D transient heat conduction on the blade via masked FD."""
    xs = np.linspace(-0.08, 1.04, nx)
    ys = np.linspace(-0.22, 0.34, ny)
    zs = np.linspace(0.0, H_STAR, nz)
    dx, dy, dz = float(xs[1] - xs[0]), float(ys[1] - ys[0]), float(zs[1] - zs[0])

    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)
    mask = blade_inside(pts, eps=1.0e-4).reshape(nx, ny, nz)

    theta_gas, bi_grid = _robin_params(gx, gz)
    bi_grid = bi_grid / k_ratio
    fo = FO_REF * k_ratio

    # Stability limit for explicit 3D diffusion + convective boundary exchange
    bi_max = float(np.max(bi_grid))
    max_rate = fo * (2.0 / dx**2 + 2.0 / dy**2 + 2.0 / dz**2 + bi_max / min(dx, dy))
    n_steps = max(200, int(np.ceil(max_rate / 0.40)))
    dt = 1.0 / n_steps

    # Pad grid by 1 ghost layer on all sides to simplify neighbor lookups
    inside_pad = np.pad(mask, 1, mode="constant", constant_values=False)
    theta = np.zeros((nx, ny, nz), dtype=np.float64)

    # Precompute neighbor masks for the 6 directions
    nbr_xp = inside_pad[2:, 1:-1, 1:-1]
    nbr_xm = inside_pad[:-2, 1:-1, 1:-1]
    nbr_yp = inside_pad[1:-1, 2:, 1:-1]
    nbr_ym = inside_pad[1:-1, :-2, 1:-1]
    nbr_zp = inside_pad[1:-1, 1:-1, 2:]
    nbr_zm = inside_pad[1:-1, 1:-1, :-2]

    # Scale voxel convective exchange slightly (~0.78) to offset staircase surface over-area
    stair_scale = 0.78
    snapshots: dict[float, np.ndarray] = {}
    target_steps: dict[int, float] = {}
    for tau in snapshot_taus:
        tau_f = float(tau)
        if tau_f <= 0.0:
            snapshots[tau_f] = np.zeros((nx, ny, nz), dtype=np.float64)
        else:
            target_steps[max(1, int(round(tau_f * n_steps)))] = tau_f

    for step in range(1, n_steps + 1):
        tp = np.pad(theta, 1, mode="edge")
        c = theta

        # X and Y directions: interior diffusion or skin convective Robin flux
        lap_x = (
            np.where(nbr_xp, (tp[2:, 1:-1, 1:-1] - c) / dx**2, -stair_scale * (bi_grid / dx) * (c - theta_gas))
            + np.where(nbr_xm, (tp[:-2, 1:-1, 1:-1] - c) / dx**2, -stair_scale * (bi_grid / dx) * (c - theta_gas))
        )
        lap_y = (
            np.where(nbr_yp, (tp[1:-1, 2:, 1:-1] - c) / dy**2, -stair_scale * (bi_grid / dy) * (c - theta_gas))
            + np.where(nbr_ym, (tp[1:-1, :-2, 1:-1] - c) / dy**2, -stair_scale * (bi_grid / dy) * (c - theta_gas))
        )
        # Z direction: insulated tip (k = nz-1 -> zero flux if nbr outside), cooled root (k = 0 -> fixed 0)
        lap_z = (
            np.where(nbr_zp, (tp[1:-1, 1:-1, 2:] - c) / dz**2, 0.0)
            + np.where(nbr_zm, (tp[1:-1, 1:-1, :-2] - c) / dz**2, 0.0)
        )

        theta = c + dt * fo * (lap_x + lap_y + lap_z)
        theta[:, :, 0] = 0.0  # Cooled root boundary z* = 0
        theta[~mask] = 0.0

        if step in target_steps:
            snapshots[target_steps[step]] = theta.copy()

    return {
        "xs": xs,
        "ys": ys,
        "zs": zs,
        "mask": mask,
        "snapshots": snapshots,
        "n_steps": n_steps,
        "active_cells": int(np.sum(mask)),
    }


def interpolate_fd_field(
    fd_result: dict[str, Any],
    tau: float,
    query_xyz_star: np.ndarray,
) -> np.ndarray:
    """Masked trilinear interpolation of 3D FD temperatures onto arbitrary blade points."""
    xs, ys, zs = fd_result["xs"], fd_result["ys"], fd_result["zs"]
    mask = fd_result["mask"]
    field = fd_result["snapshots"][float(tau)]

    pts = np.atleast_2d(np.asarray(query_xyz_star, dtype=np.float64))
    ix = np.clip(np.searchsorted(xs, pts[:, 0]) - 1, 0, len(xs) - 2)
    iy = np.clip(np.searchsorted(ys, pts[:, 1]) - 1, 0, len(ys) - 2)
    iz = np.clip(np.searchsorted(zs, pts[:, 2]) - 1, 0, len(zs) - 2)

    fx = np.clip((pts[:, 0] - xs[ix]) / (xs[ix + 1] - xs[ix]), 0.0, 1.0)
    fy = np.clip((pts[:, 1] - ys[iy]) / (ys[iy + 1] - ys[iy]), 0.0, 1.0)
    fz = np.clip((pts[:, 2] - zs[iz]) / (zs[iz + 1] - zs[iz]), 0.0, 1.0)

    val_sum = np.zeros(len(pts), dtype=np.float64)
    w_sum = np.zeros(len(pts), dtype=np.float64)

    for ox, wx in ((0, 1.0 - fx), (1, fx)):
        for oy, wy in ((0, 1.0 - fy), (1, fy)):
            for oz, wz in ((0, 1.0 - fz), (1, fz)):
                w = wx * wy * wz * mask[ix + ox, iy + oy, iz + oz]
                val_sum += w * field[ix + ox, iy + oy, iz + oz]
                w_sum += w

    # Fallback to nearest inside FD cell for boundary points outside cell centers
    missing = w_sum <= 1.0e-12
    result = np.divide(val_sum, np.maximum(w_sum, 1.0e-12))
    if np.any(missing):
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        inside_pts = np.stack([gx[mask], gy[mask], gz[mask]], axis=-1)
        inside_vals = field[mask]
        diffs = pts[missing][:, None, :] - inside_pts[None, :, :]
        nearest_idx = np.argmin(np.sum(diffs**2, axis=-1), axis=-1)
        result[missing] = inside_vals[nearest_idx]

    result[pts[:, 2] <= 1.0e-4] = 0.0
    return result


def mesh_vertices_to_star(vertices_mm: np.ndarray) -> np.ndarray:
    """Convert blade_mesh.json vertex coordinates (mm) to dimensionless PINN (x*, y*, z*)."""
    pts = np.asarray(vertices_mm, dtype=np.float64).reshape(-1, 3) / (CHORD * 1e3)
    pts[:, 0] += 0.25
    pts[:, 2] += 0.5 * H_STAR
    return pts


def run_physics_audit(
    model,
    fd_result: dict[str, Any] | None = None,
    n_unseen: int = 20000,
    seed: int = SEED + 100,
) -> dict[str, Any]:
    """Audit trained PINN PDE residuals on unseen points and compare vs. 3D FD reference."""
    import torch

    fd_result = fd_result or solve_3d_fd_heat()
    rng = np.random.default_rng(seed)

    # Sample unseen interior blade points (zero overlap with training collocation points)
    u = rng.random((n_unseen, 4))
    s = 0.5 * (1.0 - np.cos(np.pi * u[:, 0]))
    yc, _, yt, _ = naca2412_camber_thickness(s)
    eta = yc + (2.0 * u[:, 1] - 1.0) * yt * 0.92
    z = 0.05 + u[:, 2] * (H_STAR - 0.10)
    tau = 0.05 + u[:, 3] * 0.95
    xyz = local_star_to_global(s, eta, z)
    x_unseen = np.hstack([xyz, tau[:, None]]).astype(np.float32)

    device = next(model.net.parameters()).device
    x_t = torch.tensor(x_unseen, dtype=torch.float32, device=device, requires_grad=True)
    theta = model.net(x_t)

    grads = torch.autograd.grad(theta, x_t, grad_outputs=torch.ones_like(theta), create_graph=True)[0]
    d_tau = grads[:, 3:4]
    d2_xx = torch.autograd.grad(grads[:, 0:1], x_t, grad_outputs=torch.ones_like(d_tau), create_graph=True)[0][:, 0:1]
    d2_yy = torch.autograd.grad(grads[:, 1:2], x_t, grad_outputs=torch.ones_like(d_tau), create_graph=True)[0][:, 1:2]
    d2_zz = torch.autograd.grad(grads[:, 2:3], x_t, grad_outputs=torch.ones_like(d_tau), create_graph=False)[0][:, 2:3]

    diff_term = FO_REF * (d2_xx + d2_yy + d2_zz)
    residual = (d_tau - diff_term).detach().cpu().numpy().ravel()
    d_tau_np = d_tau.detach().cpu().numpy().ravel()
    diff_np = diff_term.detach().cpu().numpy().ravel()

    rmse_res = float(np.sqrt(np.mean(residual**2)))
    scale = float(max(np.sqrt(np.mean(d_tau_np**2)), np.sqrt(np.mean(diff_np**2)), 1.0e-8))
    norm_res_pct = 100.0 * rmse_res / scale

    # Compare against 3D FD reference at t = 1s, 5s, 10s on 2,000 unseen blade points
    xyz_eval = xyz[:2000]
    pinn_errs, fd_refs = [], []
    for t_snap in (0.1, 0.5, 1.0):
        x_eval = np.hstack([xyz_eval, np.full((len(xyz_eval), 1), t_snap)]).astype(np.float32)
        pred = model.predict(x_eval).ravel()
        ref = interpolate_fd_field(fd_result, t_snap, xyz_eval)
        pinn_errs.append(pred - ref)
        fd_refs.append(ref)

    err_all = np.concatenate(pinn_errs)
    ref_all = np.concatenate(fd_refs)
    rel_l2_pct = float(100.0 * np.linalg.norm(err_all) / max(np.linalg.norm(ref_all), 1.0e-8))
    rmse_k = float(np.sqrt(np.mean((err_all * (T_GAS - T_COOL)) ** 2)))

    return {
        "n_unseen_points": int(n_unseen),
        "mean_abs_residual": float(np.mean(np.abs(residual))),
        "rmse_residual": rmse_res,
        "normalized_residual_pct": round(norm_res_pct, 3),
        "rel_l2_vs_fd_pct": round(rel_l2_pct, 3),
        "rmse_kelvin_vs_fd": round(rmse_k, 2),
    }


def export_heatmap_json(
    mesh_path: str | Path = "web/public/blade_mesh.json",
    out_path: str | Path = "web/public/blade_heatmap.json",
    model=None,
    fd_result: dict[str, Any] | None = None,
    audit_metrics: dict[str, Any] | None = None,
    taus: tuple[float, ...] | None = None,
) -> dict[str, Any]:
    """Evaluate blade vertex temperatures across t in [0, 10s] and write blade_heatmap.json."""
    mesh = json.loads(Path(mesh_path).read_text(encoding="utf-8"))
    xyz_star = mesh_vertices_to_star(mesh["vertices"])

    if taus is None:
        taus = tuple(float(round(t, 4)) for t in np.linspace(0.0, 1.0, 21))

    if model is None:
        fd_result = fd_result or solve_3d_fd_heat(snapshot_taus=taus)
        source = "3D FD Reference"
    else:
        import torch

        source = "DeepXDE 3D Heat PINN"
        device = next(model.net.parameters()).device
        model.net.eval()

    snapshots: dict[str, list[float]] = {}
    times_s: list[float] = []
    all_temps = []
    for tau in taus:
        t_sec = round(float(tau) * T_MAX, 2)
        label = f"{t_sec:g}s"
        times_s.append(t_sec)
        if model is not None:
            x_in = np.hstack([xyz_star, np.full((len(xyz_star), 1), tau)]).astype(np.float32)
            with torch.no_grad():
                raw = model.net(torch.as_tensor(x_in, dtype=torch.float32, device=device)).cpu().numpy().ravel()
            theta = np.clip(raw, 0.0, 1.2)
        else:
            theta = interpolate_fd_field(fd_result, tau, xyz_star)
        temp_k = np.round(to_kelvin(theta), 2)
        snapshots[label] = temp_k.tolist()
        all_temps.append(temp_k)

    stacked = np.concatenate(all_temps)
    payload: dict[str, Any] = {
        "name": "Blade Surface Temperature",
        "units": "K",
        "source": source,
        "t_min_k": round(float(np.min(stacked)), 1),
        "t_max_k": round(float(np.max(stacked)), 1),
        "times_s": times_s,
        "default_snapshot": "10s",
        "snapshots": snapshots,
        "audit": audit_metrics,
    }
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload), encoding="utf-8")
    return payload


if __name__ == "__main__":
    ckpt = Path("results/forward_pinn-9000.pt")
    audit_file = Path("results/mid_review_audit.json")
    audit_metrics = json.loads(audit_file.read_text(encoding="utf-8")) if audit_file.exists() else None

    if ckpt.exists():
        import torch
        from ml.pinn import build_heat_pinn

        pinn_model, _, _ = build_heat_pinn(num_domain=64, num_boundary=32, num_initial=32)
        device = next(pinn_model.net.parameters()).device
        state = torch.load(ckpt, map_location=device, weights_only=True)
        pinn_model.net.load_state_dict(state["model_state_dict"])
        meta = export_heatmap_json(model=pinn_model, audit_metrics=audit_metrics)
        print(
            f"Exported {len(meta['times_s'])} PINN frames ({meta['times_s'][0]:g}s..{meta['times_s'][-1]:g}s) | "
            f"Range: {meta['t_min_k']} K -> {meta['t_max_k']} K"
        )
    else:
        fd = solve_3d_fd_heat(snapshot_taus=tuple(float(round(t, 4)) for t in np.linspace(0.0, 1.0, 21)))
        meta = export_heatmap_json(fd_result=fd, audit_metrics=audit_metrics)
        print(
            f"3D FD solved ({fd['active_cells']} blade cells, {fd['n_steps']} steps) | "
            f"Range: {meta['t_min_k']} K -> {meta['t_max_k']} K"
        )
