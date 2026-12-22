"""Mock blade sensor generation for Week 3 inverse thermal conductivity discovery."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("DDE_BACKEND", "pytorch")

import numpy as np
import torch

from ml.config import (
    H_STAR,
    K_REF,
    SEED,
    T_COOL,
    T_GAS,
    T_MAX,
    to_kelvin,
)
from ml.geometry import local_star_to_global, naca2412_camber_thickness
from ml.pinn import build_heat_pinn


def _load_forward_model(ckpt_path: str | Path = "results/forward_pinn-9000.pt"):
    """Load the trained Week 2 forward PINN weights onto CPU/GPU."""
    model, _, _ = build_heat_pinn(num_domain=64, num_boundary=32, num_initial=32)
    device = next(model.net.parameters()).device
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.net.load_state_dict(ckpt["model_state_dict"])
    model.net.eval()
    return model


def generate_mock_sensors(
    n_sensors: int = 20,
    n_root: int = 6,
    noise_k: float = 0.5,
    seed: int = SEED + 300,
    ckpt_path: str | Path = "results/forward_pinn-9000.pt",
    out_path: str | Path | None = "results/mock_sensors.json",
) -> dict[str, Any]:
    """Sample sparse 3D+time mock thermocouple readings, including the cooled root zone."""
    rng = np.random.default_rng(seed)
    n_root = min(max(1, n_root), n_sensors - 1)
    n_blade = n_sensors - n_root

    # Root-zone sensors capture steep cooling gradients near z* = 0
    s_root = rng.uniform(0.03, 0.85, n_root)
    eta_root_frac = rng.uniform(-0.75, 0.75, n_root)
    z_root = rng.uniform(0.08, 0.35, n_root)
    tau_root = rng.uniform(0.20, 1.00, n_root)

    # Mid-span and upper-span sensors capture convective heating & axial conduction
    s_blade = rng.uniform(0.02, 0.90, n_blade)
    eta_blade_frac = rng.uniform(-0.85, 0.85, n_blade)
    z_blade = rng.uniform(0.45, H_STAR - 0.10, n_blade)
    tau_blade = rng.uniform(0.15, 1.00, n_blade)

    s_all = np.concatenate([s_root, s_blade])
    eta_frac = np.concatenate([eta_root_frac, eta_blade_frac])
    z_all = np.concatenate([z_root, z_blade])
    tau_all = np.concatenate([tau_root, tau_blade])

    yc, _, yt, _ = naca2412_camber_thickness(s_all)
    xyz = local_star_to_global(s_all, yc + eta_frac * yt, z_all)
    coords_star = np.hstack([xyz, tau_all[:, None]]).astype(np.float32)

    ckpt = Path(ckpt_path)
    if ckpt.exists():
        fwd = _load_forward_model(ckpt)
        device = next(fwd.net.parameters()).device
        with torch.no_grad():
            theta_clean = fwd.net(torch.tensor(coords_star, dtype=torch.float32, device=device)).cpu().numpy().ravel()
        source = "forward_pinn-9000.pt"
    else:
        from ml.audit import interpolate_fd_field, solve_3d_fd_heat

        unique_taus = tuple(sorted({float(round(t, 3)) for t in tau_all}))
        fd = solve_3d_fd_heat(snapshot_taus=unique_taus)
        theta_clean = np.array(
            [interpolate_fd_field(fd, float(round(t, 3)), pt[None, :])[0] for pt, t in zip(xyz, tau_all)],
            dtype=np.float64,
        )
        source = "3D FD Reference"

    noise_theta = rng.normal(0.0, noise_k / (T_GAS - T_COOL), size=n_sensors) if noise_k > 0 else 0.0
    theta_obs = np.clip(theta_clean + noise_theta, 0.0, 1.0)
    temp_k = np.round(to_kelvin(theta_obs), 2)
    zones = ["root" if i < n_root else ("tip" if z_all[i] > 1.4 else "mid_span") for i in range(n_sensors)]

    payload: dict[str, Any] = {
        "name": "Week 3 Mock Thermocouple Sensors",
        "k_true_w_mk": float(K_REF),
        "noise_std_k": float(noise_k),
        "source": source,
        "n_sensors": int(n_sensors),
        "n_root_zone": int(n_root),
        "coords_star": np.round(coords_star, 6).tolist(),
        "time_s": np.round(tau_all * T_MAX, 2).tolist(),
        "theta": np.round(theta_obs, 6).tolist(),
        "temp_k": temp_k.tolist(),
        "zones": zones,
    }

    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload


def load_mock_sensors(path: str | Path = "results/mock_sensors.json") -> dict[str, Any]:
    """Load saved mock sensor data from JSON."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


if __name__ == "__main__":
    data = generate_mock_sensors()
    print(
        f"Generated {data['n_sensors']} sensors ({data['n_root_zone']} root-zone) "
        f"from {data['source']} | T range: {min(data['temp_k']):.1f} K -> {max(data['temp_k']):.1f} K"
    )
