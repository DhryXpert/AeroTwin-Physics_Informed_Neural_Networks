"""Colab-resilient PINN training, checkpoint recovery, and resume engine."""

from __future__ import annotations

import copy
import random
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from scipy.stats import qmc

from ..physics.heat_2d import Domain2D, MaterialProperties, analytical_heat_2d
from ..storage.storage_manager import StorageManager
from .model import HeatPINN2D, NormalizationStats, compute_pde_residual


def compute_device(prefer_gpu: bool = True) -> torch.device:
    """Select CUDA GPU if available and requested, otherwise CPU."""
    if prefer_gpu and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_compute_summary() -> dict[str, Any]:
    """Return hardware and memory diagnostics for Colab Free / local execution."""
    cuda_ok = torch.cuda.is_available()
    info: dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_available": cuda_ok,
        "device": "cuda" if cuda_ok else "cpu",
    }
    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["gpu_memory_gb"] = round(props.total_memory / (1024**3), 2)
    return info


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class TrainingConfig:
    """Conservative Colab Free default training settings."""

    experiment_id: str = "aerotwin_2d_heat_demo"
    seed: int = 42
    n_collocation: int = 2048
    n_ic: int = 256
    n_bc: int = 512
    n_sensors: int = 0
    epochs: int = 1000
    learning_rate: float = 1e-3
    scheduler_type: str = "step"  # "step" or "cosine"
    lr_step_size: int = 500
    lr_gamma: float = 0.5
    lr_min: float = 1e-5
    sampling_method: str = "uniform"  # "uniform" or "sobol"
    grad_clip_norm: float | None = None
    use_lbfgs: bool = False
    lbfgs_max_iter: int = 100
    lambda_pde: float = 1.0
    lambda_ic: float = 10.0
    lambda_bc: float = 10.0
    lambda_data: float = 5.0
    checkpoint_interval: int = 250
    early_stopping_patience: int = 600
    early_stopping_min_delta: float = 1e-6
    t_ambient_k: float = 600.0
    amplitude_k: float = 300.0
    q_source_w_m3: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def save_checkpoint(
    storage: StorageManager,
    experiment_id: str,
    model: HeatPINN2D,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    best_loss: float,
    history: list[dict[str, Any]],
    seed: int,
    training_config: TrainingConfig,
    material: MaterialProperties,
    tag: str = "latest",
) -> str:
    """Persist full recoverable PyTorch training state via StorageManager."""
    payload = {
        "experiment_id": experiment_id,
        "epoch": epoch,
        "best_loss": float(best_loss),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "history": history,
        "seed": seed,
        "model_config": model.get_config(),
        "training_config": training_config.to_dict(),
        "physics_params": material.to_dict(),
        "normalization": model.norm.to_dict(),
    }
    path = storage.save_checkpoint(experiment_id, payload, tag=tag)
    return path.relative_to(storage.active_root).as_posix()


def load_checkpoint(
    storage: StorageManager,
    relative_path: str,
    device: torch.device | str = "cpu",
    map_location: torch.device | str | None = None,
) -> dict[str, Any]:
    """Load checkpoint with explicit map_location=device for CPU/GPU portability."""
    target_device = map_location if map_location is not None else device
    return storage.load_checkpoint(relative_path, map_location=target_device)


def sample_training_points(
    domain: Domain2D,
    material: MaterialProperties,
    config: TrainingConfig,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Generate collocation, IC, BC, and optional synthetic sensor tensors."""
    rng = np.random.default_rng(config.seed)

    def _u(low: float, high: float, n: int) -> np.ndarray:
        return rng.uniform(low, high, size=(n, 1)).astype(np.float32)

    # Interior collocation (uniform or low-discrepancy Sobol)
    if config.sampling_method == "sobol":
        sampler = qmc.Sobol(d=3, scramble=True, seed=config.seed)
        unit_pts = sampler.random(config.n_collocation).astype(np.float32)
        x_f_np = domain.x_min + unit_pts[:, 0:1] * domain.lx
        y_f_np = domain.y_min + unit_pts[:, 1:2] * domain.ly
        t_f_np = domain.t_min + unit_pts[:, 2:3] * (domain.t_max - domain.t_min)
        x_f = torch.tensor(x_f_np, device=device)
        y_f = torch.tensor(y_f_np, device=device)
        t_f = torch.tensor(t_f_np, device=device)
    else:
        x_f = torch.tensor(_u(domain.x_min, domain.x_max, config.n_collocation), device=device)
        y_f = torch.tensor(_u(domain.y_min, domain.y_max, config.n_collocation), device=device)
        t_f = torch.tensor(_u(domain.t_min, domain.t_max, config.n_collocation), device=device)

    # Initial condition (t = t_min)
    x_ic_np = _u(domain.x_min, domain.x_max, config.n_ic)
    y_ic_np = _u(domain.y_min, domain.y_max, config.n_ic)
    t_ic_np = np.full_like(x_ic_np, domain.t_min)
    u_ic_np = analytical_heat_2d(
        x_ic_np, y_ic_np, t_ic_np, domain, material, config.t_ambient_k, config.amplitude_k
    ).astype(np.float32)

    # Boundary condition (4 edges)
    n_edge = max(1, config.n_bc // 4)
    x_b_list, y_b_list, t_b_list = [], [], []
    # x = x_min, x = x_max
    for x_val in (domain.x_min, domain.x_max):
        x_b_list.append(np.full((n_edge, 1), x_val, dtype=np.float32))
        y_b_list.append(_u(domain.y_min, domain.y_max, n_edge))
        t_b_list.append(_u(domain.t_min, domain.t_max, n_edge))
    # y = y_min, y = y_max
    for y_val in (domain.y_min, domain.y_max):
        x_b_list.append(_u(domain.x_min, domain.x_max, n_edge))
        y_b_list.append(np.full((n_edge, 1), y_val, dtype=np.float32))
        t_b_list.append(_u(domain.t_min, domain.t_max, n_edge))

    x_bc_np = np.vstack(x_b_list)
    y_bc_np = np.vstack(y_b_list)
    t_bc_np = np.vstack(t_b_list)
    u_bc_np = np.full_like(x_bc_np, config.t_ambient_k, dtype=np.float32)

    data = {
        "x_f": x_f,
        "y_f": y_f,
        "t_f": t_f,
        "x_ic": torch.tensor(x_ic_np, device=device),
        "y_ic": torch.tensor(y_ic_np, device=device),
        "t_ic": torch.tensor(t_ic_np, device=device),
        "u_ic": torch.tensor(u_ic_np, device=device),
        "x_bc": torch.tensor(x_bc_np, device=device),
        "y_bc": torch.tensor(y_bc_np, device=device),
        "t_bc": torch.tensor(t_bc_np, device=device),
        "u_bc": torch.tensor(u_bc_np, device=device),
    }

    if config.n_sensors > 0:
        x_s = _u(domain.x_min + 0.1 * domain.lx, domain.x_max - 0.1 * domain.lx, config.n_sensors)
        y_s = _u(domain.y_min + 0.1 * domain.ly, domain.y_max - 0.1 * domain.ly, config.n_sensors)
        t_s = _u(domain.t_min, domain.t_max, config.n_sensors)
        u_s = analytical_heat_2d(
            x_s, y_s, t_s, domain, material, config.t_ambient_k, config.amplitude_k
        ).astype(np.float32)
        data.update(
            {
                "x_s": torch.tensor(x_s, device=device),
                "y_s": torch.tensor(y_s, device=device),
                "t_s": torch.tensor(t_s, device=device),
                "u_s": torch.tensor(u_s, device=device),
            }
        )

    return data


def train_pinn(
    model: HeatPINN2D,
    domain: Domain2D,
    material: MaterialProperties,
    config: TrainingConfig,
    storage: StorageManager | None = None,
    device: torch.device | None = None,
    resume_checkpoint_path: str | None = None,
    use_inferred_k: bool = False,
    custom_sensor_data: dict[str, torch.Tensor] | None = None,
    k_learning_rate: float | None = None,
) -> dict[str, Any]:
    """Train or resume HeatPINN2D with periodic checkpointing and early stopping."""
    dev = device or compute_device()
    set_seed(config.seed)
    model = model.to(dev)

    if k_learning_rate is not None and model.raw_k is not None:
        net_params = [p for n, p in model.named_parameters() if n != "raw_k"]
        optimizer = torch.optim.Adam(
            [
                {"params": net_params, "lr": config.learning_rate},
                {"params": [model.raw_k], "lr": k_learning_rate},
            ]
        )
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    if config.scheduler_type == "cosine":
        scheduler: Any = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, config.epochs), eta_min=config.lr_min
        )
    else:
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=config.lr_step_size, gamma=config.lr_gamma
        )

    start_epoch = 1
    best_loss = float("inf")
    best_model_state: dict[str, Any] | None = None
    best_epoch = 0
    history: list[dict[str, Any]] = []

    if resume_checkpoint_path and storage is not None:
        ckpt = load_checkpoint(storage, resume_checkpoint_path, map_location=dev)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_loss = float(ckpt["best_loss"])
        history = list(ckpt.get("history", []))

    pts = sample_training_points(domain, material, config, dev)
    if custom_sensor_data is not None:
        for key in ("x_s", "y_s", "t_s", "u_s"):
            if key in custom_sensor_data:
                pts[key] = custom_sensor_data[key].to(dev)
    temp_scale = max(1.0, model.norm.temp_std_k)
    pde_scale = max(1.0, material.rho_kg_m3 * material.cp_j_kg_k * temp_scale / max(1.0, domain.t_max))
    epochs_no_improve = 0
    latest_rel_path: str | None = None
    best_rel_path: str | None = None
    t_start = time.perf_counter()

    def _compute_losses() -> tuple[torch.Tensor, dict[str, float]]:
        _, res, _ = compute_pde_residual(
            model,
            pts["x_f"],
            pts["y_f"],
            pts["t_f"],
            material,
            q_source_w_m3=config.q_source_w_m3,
            use_inferred_k=use_inferred_k,
        )
        loss_pde = torch.mean((res / pde_scale) ** 2)
        u_ic_pred = model(pts["x_ic"], pts["y_ic"], pts["t_ic"])
        loss_ic = torch.mean(((u_ic_pred - pts["u_ic"]) / temp_scale) ** 2)
        u_bc_pred = model(pts["x_bc"], pts["y_bc"], pts["t_bc"])
        loss_bc = torch.mean(((u_bc_pred - pts["u_bc"]) / temp_scale) ** 2)

        loss_data = torch.tensor(0.0, device=dev)
        if "x_s" in pts:
            u_s_pred = model(pts["x_s"], pts["y_s"], pts["t_s"])
            loss_data = torch.mean(((u_s_pred - pts["u_s"]) / temp_scale) ** 2)

        total = (
            config.lambda_pde * loss_pde
            + config.lambda_ic * loss_ic
            + config.lambda_bc * loss_bc
            + config.lambda_data * loss_data
        )
        scalars = {
            "total_loss": float(total.item()),
            "pde_loss": float(loss_pde.item()),
            "ic_loss": float(loss_ic.item()),
            "bc_loss": float(loss_bc.item()),
            "data_loss": float(loss_data.item()),
        }
        if model.inferred_k is not None:
            scalars["estimated_k"] = float(model.inferred_k.item())
        return total, scalars

    for epoch in range(start_epoch, config.epochs + 1):
        model.train()
        optimizer.zero_grad()
        total_loss, scalars = _compute_losses()
        total_loss.backward()
        if config.grad_clip_norm is not None:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm).item())
        else:
            grad_norm = float(
                sum(p.grad.detach().pow(2).sum().item() for p in model.parameters() if p.grad is not None) ** 0.5
            )
        optimizer.step()
        scheduler.step()

        row = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "grad_norm": round(grad_norm, 6),
            "elapsed_sec": round(time.perf_counter() - t_start, 3),
            **scalars,
        }
        history.append(row)

        if scalars["total_loss"] < best_loss - config.early_stopping_min_delta:
            best_loss = scalars["total_loss"]
            best_epoch = epoch
            best_model_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if storage is not None and (epoch % config.checkpoint_interval == 0 or epoch == config.epochs):
            latest_rel_path = save_checkpoint(
                storage,
                config.experiment_id,
                model,
                optimizer,
                scheduler,
                epoch,
                best_loss,
                history,
                config.seed,
                config,
                material,
                tag="latest",
            )
            if best_model_state is not None:
                # Save best checkpoint on interval instead of every epoch to avoid I/O bottleneck
                cur_state = copy.deepcopy(model.state_dict())
                model.load_state_dict(best_model_state)
                best_rel_path = save_checkpoint(
                    storage,
                    config.experiment_id,
                    model,
                    optimizer,
                    scheduler,
                    best_epoch,
                    best_loss,
                    history,
                    config.seed,
                    config,
                    material,
                    tag="best",
                )
                model.load_state_dict(cur_state)

        if epochs_no_improve >= config.early_stopping_patience:
            break

    if config.use_lbfgs:
        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            max_iter=config.lbfgs_max_iter,
            history_size=50,
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            lbfgs.zero_grad()
            loss, _ = _compute_losses()
            loss.backward()
            return loss

        lbfgs.step(closure)
        _, final_scalars = _compute_losses()
        final_ep = (history[-1]["epoch"] + 1) if history else 1
        history.append(
            {
                "epoch": final_ep,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "grad_norm": 0.0,
                "elapsed_sec": round(time.perf_counter() - t_start, 3),
                **final_scalars,
            }
        )
        if final_scalars["total_loss"] < best_loss:
            best_loss = final_scalars["total_loss"]
        if storage is not None:
            latest_rel_path = save_checkpoint(
                storage,
                config.experiment_id,
                model,
                optimizer,
                scheduler,
                final_ep,
                best_loss,
                history,
                config.seed,
                config,
                material,
                tag="latest",
            )
            best_rel_path = save_checkpoint(
                storage,
                config.experiment_id,
                model,
                optimizer,
                scheduler,
                final_ep,
                best_loss,
                history,
                config.seed,
                config,
                material,
                tag="best",
            )

    return {
        "model": model,
        "history": history,
        "best_loss": best_loss,
        "final_epoch": history[-1]["epoch"] if history else 0,
        "latest_checkpoint": latest_rel_path,
        "best_checkpoint": best_rel_path,
    }


def resume_training(
    storage: StorageManager,
    checkpoint_rel_path: str,
    domain: Domain2D,
    additional_epochs: int,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Convenience wrapper to restore a saved training run and continue for additional_epochs."""
    dev = device or compute_device()
    ckpt = load_checkpoint(storage, checkpoint_rel_path, map_location=dev)
    norm = NormalizationStats.from_dict(ckpt["normalization"])
    m_cfg = ckpt["model_config"]
    t_cfg_dict = dict(ckpt["training_config"])
    t_cfg_dict["epochs"] = int(ckpt["epoch"]) + additional_epochs
    t_cfg = TrainingConfig(**t_cfg_dict)
    phys = ckpt["physics_params"]
    material = MaterialProperties(
        rho_kg_m3=float(phys["rho_kg_m3"]),
        cp_j_kg_k=float(phys["cp_j_kg_k"]),
        k_w_m_k=float(phys["k_w_m_k"]),
    )
    model = HeatPINN2D(
        hidden_layers=int(m_cfg["hidden_layers"]),
        neurons_per_layer=int(m_cfg["neurons_per_layer"]),
        activation=str(m_cfg["activation"]),
        normalization=norm,
        inverse_k_init=material.k_w_m_k if m_cfg.get("inverse_enabled") else None,
    )
    return train_pinn(
        model=model,
        domain=domain,
        material=material,
        config=t_cfg,
        storage=storage,
        device=dev,
        resume_checkpoint_path=checkpoint_rel_path,
        use_inferred_k=bool(m_cfg.get("inverse_enabled", False)),
    )
