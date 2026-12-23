"""Mock blade sensor generation and inverse thermal conductivity discovery."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("DDE_BACKEND", "pytorch")

import deepxde as dde
import numpy as np
import torch

from ml.config import (
    H_STAR,
    K_REF,
    SEED,
    T_COOL,
    T_GAS,
    T_MAX,
    set_seed,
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


class _KHistoryCallback(dde.callbacks.Callback):
    """Record estimated thermal conductivity k(step) during inverse training."""

    def __init__(self, k_var, period: int = 250) -> None:
        super().__init__()
        self.k_var = k_var
        self.period = period
        self.history: list[dict[str, float]] = []
        self._since = 0

    def _record(self) -> None:
        step = int(self.model.train_state.step)
        k_est = float(self.k_var.detach().item() * K_REF)
        if not self.history or self.history[-1]["step"] != step:
            self.history.append({"step": step, "k_w_mk": round(k_est, 4)})

    def on_train_begin(self) -> None:
        self._since = 0
        self._record()

    def on_epoch_end(self) -> None:
        self._since += 1
        if self._since >= self.period:
            self._since = 0
            self._record()

    def on_train_end(self) -> None:
        self._record()


def build_inverse_pinn(
    sensor_data: dict[str, Any],
    k_init_w_mk: float = 10.8,
    num_domain: int = 8192,
    num_boundary: int = 2048,
    num_initial: int = 1024,
    hidden_layers: tuple[int, ...] = (64, 64, 64, 64),
):
    """Build an inverse DeepXDE model with PointSetBC and trainable k_ratio Variable."""
    real_np = dde.config.real(np)
    coords = np.asarray(sensor_data["coords_star"], dtype=real_np)
    theta_obs = np.asarray(sensor_data["theta"], dtype=real_np).reshape(-1, 1)

    k_var = dde.Variable(float(k_init_w_mk / K_REF))
    sensor_bc = dde.icbc.PointSetBC(coords, theta_obs, component=0)

    model, data, geomtime = build_heat_pinn(
        k_ratio=k_var,
        num_domain=num_domain,
        num_boundary=num_boundary,
        num_initial=num_initial,
        hidden_layers=hidden_layers,
        extra_bcs=[sensor_bc],
        anchors=coords,
    )
    return model, data, geomtime, k_var


def train_inverse_pinn(
    sensor_data: dict[str, Any],
    k_init_w_mk: float = 10.8,
    adam_steps: int = 6000,
    num_domain: int = 8192,
    num_boundary: int = 2048,
    num_initial: int = 1024,
    lr: float = 1e-3,
    sensor_weight: float = 100.0,
    resample_period: int = 500,
    out_path: str | Path | None = "results/inverse_k_audit.json",
) -> tuple[dde.Model, dict[str, Any]]:
    """Train the inverse PINN to recover thermal conductivity k from sparse sensors."""
    set_seed(SEED)
    dde.config.set_random_seed(SEED)

    model, _, _, k_var = build_inverse_pinn(
        sensor_data=sensor_data,
        k_init_w_mk=k_init_w_mk,
        num_domain=num_domain,
        num_boundary=num_boundary,
        num_initial=num_initial,
    )
    loss_weights = [10.0, 2.0, 1.0, 1.0, 5.0, sensor_weight]
    tracker = _KHistoryCallback(k_var, period=250)
    callbacks = [tracker]
    if resample_period > 0:
        callbacks.append(dde.callbacks.PDEPointResampler(period=resample_period))

    step_decay = ("step", max(1000, adam_steps // 2), 0.5)
    model.compile(
        "adam",
        lr=lr,
        decay=step_decay,
        loss_weights=loss_weights,
        external_trainable_variables=[k_var],
    )
    model.train(iterations=adam_steps, display_every=1000, callbacks=callbacks)

    coords = np.asarray(sensor_data["coords_star"], dtype=dde.config.real(np))
    pred_k = to_kelvin(model.predict(coords).ravel())
    obs_k = np.asarray(sensor_data["temp_k"], dtype=np.float64)
    sensor_rmse_k = float(np.sqrt(np.mean((pred_k - obs_k) ** 2)))

    k_true = float(sensor_data.get("k_true_w_mk", K_REF))
    k_est = float(k_var.detach().item() * K_REF)
    rel_err_pct = 100.0 * abs(k_est - k_true) / k_true

    summary: dict[str, Any] = {
        "k_true_w_mk": round(k_true, 4),
        "k_init_w_mk": round(float(k_init_w_mk), 4),
        "k_recovered_w_mk": round(k_est, 4),
        "k_rel_error_pct": round(rel_err_pct, 3),
        "sensor_rmse_k": round(sensor_rmse_k, 2),
        "n_sensors": int(sensor_data["n_sensors"]),
        "n_root_zone": int(sensor_data["n_root_zone"]),
        "adam_steps": int(adam_steps),
        "history": tracker.history,
    }

    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return model, summary


if __name__ == "__main__":
    data = generate_mock_sensors()
    print(
        f"Generated {data['n_sensors']} sensors ({data['n_root_zone']} root-zone) "
        f"from {data['source']} | T range: {min(data['temp_k']):.1f} K -> {max(data['temp_k']):.1f} K"
    )
