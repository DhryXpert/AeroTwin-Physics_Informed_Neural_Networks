"""Unit tests for 2D heat equation analytical/FDM baseline, PINN autodiff, and checkpointing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from aerotwin.physics import (
    Domain2D,
    MaterialProperties,
    analytical_heat_2d,
    check_fdm_stability,
    compute_error_metrics,
    solve_fdm_2d_explicit,
)
from aerotwin.pinn import (
    HeatPINN2D,
    NormalizationStats,
    TrainingConfig,
    compute_device,
    compute_pde_residual,
    load_checkpoint,
    resume_training,
    train_pinn,
)
from aerotwin.storage import StorageManager, StorageMode


def test_analytical_boundary_and_initial_conditions() -> None:
    domain = Domain2D()
    mat = MaterialProperties()
    x = np.linspace(domain.x_min, domain.x_max, 21)
    y = np.linspace(domain.y_min, domain.y_max, 11)
    xx, yy = np.meshgrid(x, y, indexing="ij")

    u0 = analytical_heat_2d(xx, yy, 0.0, domain, mat, t_ambient_k=600.0, amplitude_k=300.0)
    assert np.allclose(u0[0, :], 600.0)
    assert np.allclose(u0[-1, :], 600.0)
    assert np.allclose(u0[:, 0], 600.0)
    assert np.allclose(u0[:, -1], 600.0)
    assert np.isclose(np.max(u0), 900.0, atol=1e-6)


def test_fdm_stability_and_accuracy_vs_analytical() -> None:
    domain = Domain2D(t_max=10.0)
    mat = MaterialProperties(rho_kg_m3=1000.0, cp_j_kg_k=100.0, k_w_m_k=5.0)
    res = solve_fdm_2d_explicit(domain, mat, nx=31, ny=16, cfl_safety=0.8)

    stable, cfl = check_fdm_stability(mat.alpha, res["dx"], res["dy"], res["dt"])
    assert stable is True
    assert cfl <= 0.5

    xx, yy = np.meshgrid(res["x"], res["y"], indexing="ij")
    ref = analytical_heat_2d(xx, yy, res["t"][-1], domain, mat)
    metrics = compute_error_metrics(res["temperature_k"][-1], ref)
    assert metrics["relative_l2"] < 0.01


def test_pinn_normalization_and_pde_residual_cpu() -> None:
    domain = Domain2D()
    mat = MaterialProperties()
    norm = NormalizationStats.from_domain(domain, temp_mean_k=700.0, temp_std_k=150.0)
    model = HeatPINN2D(hidden_layers=3, neurons_per_layer=32, activation="tanh", normalization=norm)

    x = torch.linspace(domain.x_min, domain.x_max, 8).unsqueeze(1)
    y = torch.linspace(domain.y_min, domain.y_max, 8).unsqueeze(1)
    t = torch.full_like(x, 4.0)

    temp, residual, derivs = compute_pde_residual(model, x, y, t, mat)
    assert temp.shape == (8, 1)
    assert residual.shape == (8, 1)
    assert torch.isfinite(residual).all()
    assert "d2T_dx2" in derivs and "dT_dt" in derivs


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available in this environment")
def test_pinn_cuda_execution() -> None:
    dev = compute_device(prefer_gpu=True)
    assert dev.type == "cuda"
    model = HeatPINN2D(2, 16).to(dev)
    out = model(torch.zeros((4, 1), device=dev), torch.zeros((4, 1), device=dev), torch.zeros((4, 1), device=dev))
    assert out.device.type == "cuda"


def test_checkpoint_save_load_and_resume_training(tmp_path: Path) -> None:
    storage = StorageManager(local_root=tmp_path / "Artifacts", preferred_mode=StorageMode.LOCAL_COLAB)
    domain = Domain2D(t_max=5.0)
    mat = MaterialProperties()
    model = HeatPINN2D(2, 16, "tanh", NormalizationStats.from_domain(domain))

    cfg = TrainingConfig(
        experiment_id="ckpt_resume_test",
        epochs=6,
        checkpoint_interval=3,
        n_collocation=64,
        n_ic=16,
        n_bc=16,
    )
    first = train_pinn(model, domain, mat, cfg, storage=storage, device=torch.device("cpu"))
    assert first["final_epoch"] == 6
    assert first["latest_checkpoint"] is not None

    ckpt = load_checkpoint(storage, first["latest_checkpoint"], device="cpu")
    assert ckpt["epoch"] == 6
    assert "optimizer_state_dict" in ckpt
    assert "scheduler_state_dict" in ckpt

    resumed = resume_training(storage, first["latest_checkpoint"], domain, additional_epochs=4, device=torch.device("cpu"))
    assert resumed["final_epoch"] == 10
    assert len(resumed["history"]) == 10
