"""2D Physics-Informed Neural Network architecture and autodiff PDE residual."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..physics.heat_2d import Domain2D, MaterialProperties


@dataclass
class NormalizationStats:
    """Input coordinate and output temperature normalization bounds."""

    x_min: float = 0.0
    x_max: float = 0.10
    y_min: float = 0.0
    y_max: float = 0.05
    t_min: float = 0.0
    t_max: float = 20.0
    temp_mean_k: float = 700.0
    temp_std_k: float = 150.0

    @classmethod
    def from_domain(
        cls,
        domain: Domain2D,
        temp_mean_k: float = 700.0,
        temp_std_k: float = 150.0,
    ) -> "NormalizationStats":
        return cls(
            x_min=domain.x_min,
            x_max=domain.x_max,
            y_min=domain.y_min,
            y_max=domain.y_max,
            t_min=domain.t_min,
            t_max=domain.t_max,
            temp_mean_k=temp_mean_k,
            temp_std_k=temp_std_k,
        )

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NormalizationStats":
        return cls(**{k: float(v) for k, v in data.items()})


def _make_activation(name: str) -> nn.Module:
    key = name.lower()
    if key == "tanh":
        return nn.Tanh()
    if key == "gelu":
        return nn.GELU()
    if key == "silu":
        return nn.SiLU()
    raise ValueError(f"Unsupported activation '{name}'. Use 'tanh', 'gelu', or 'silu'.")


class HeatPINN2D(nn.Module):
    """
    PyTorch PINN predicting temperature T(x, y, t) in Kelvin from physical SI inputs.
    Internally normalizes (x, y, t) to [-1, 1] and denormalizes output temperature;
    because torch.autograd differentiates through the normalization affine layer,
    all dT/dt, d2T/dx2, and d2T/dy2 derivatives are automatically in physical SI units.
    """

    def __init__(
        self,
        hidden_layers: int = 4,
        neurons_per_layer: int = 64,
        activation: str = "tanh",
        normalization: NormalizationStats | None = None,
        inverse_k_init: float | None = None,
    ) -> None:
        super().__init__()
        self.hidden_layers = hidden_layers
        self.neurons_per_layer = neurons_per_layer
        self.activation_name = activation
        self.norm = normalization or NormalizationStats()

        # Store normalization constants as buffers so they travel with state_dict
        self.register_buffer("in_min", torch.tensor([self.norm.x_min, self.norm.y_min, self.norm.t_min], dtype=torch.float32))
        self.register_buffer("in_max", torch.tensor([self.norm.x_max, self.norm.y_max, self.norm.t_max], dtype=torch.float32))
        self.register_buffer("out_mean", torch.tensor(self.norm.temp_mean_k, dtype=torch.float32))
        self.register_buffer("out_std", torch.tensor(self.norm.temp_std_k, dtype=torch.float32))

        layers: list[nn.Module] = []
        in_dim = 3
        for _ in range(hidden_layers):
            layers.append(nn.Linear(in_dim, neurons_per_layer))
            layers.append(_make_activation(activation))
            in_dim = neurons_per_layer
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

        # Xavier initialization tuned for tanh PINNs
        for module in self.net:
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.zeros_(module.bias)

        # Optional trainable unconstrained parameter for inverse thermal conductivity k > 0
        self.inverse_enabled = inverse_k_init is not None
        if inverse_k_init is not None:
            if inverse_k_init <= 0:
                raise ValueError("inverse_k_init must be strictly positive.")
            # Invert softplus: psi = log(exp(k) - 1)
            init_psi = torch.log(torch.expm1(torch.tensor(float(inverse_k_init), dtype=torch.float32)))
            self.raw_k = nn.Parameter(init_psi)
        else:
            self.raw_k = None

    @property
    def inferred_k(self) -> torch.Tensor | None:
        if self.raw_k is None:
            return None
        return F.softplus(self.raw_k) + 1e-6

    def forward(self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        coords = torch.cat([x, y, t], dim=1)
        span = torch.clamp(self.in_max - self.in_min, min=1e-8)
        coords_norm = 2.0 * (coords - self.in_min) / span - 1.0
        t_norm = self.net(coords_norm)
        return t_norm * self.out_std + self.out_mean

    def get_config(self) -> dict[str, Any]:
        return {
            "hidden_layers": self.hidden_layers,
            "neurons_per_layer": self.neurons_per_layer,
            "activation": self.activation_name,
            "inverse_enabled": self.inverse_enabled,
        }


def compute_pde_residual(
    model: HeatPINN2D,
    x: torch.Tensor,
    y: torch.Tensor,
    t: torch.Tensor,
    material: MaterialProperties,
    q_source_w_m3: float = 0.0,
    use_inferred_k: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """
    Evaluate temperature T and 2D heat equation residual:
      r = rho * cp * dT/dt - k * (d2T/dx2 + d2T/dy2) - Q
    Returns (T_pred, residual, derivatives_dict).
    """
    x_req = x.detach().clone().requires_grad_(True)
    y_req = y.detach().clone().requires_grad_(True)
    t_req = t.detach().clone().requires_grad_(True)

    temp = model(x_req, y_req, t_req)
    ones = torch.ones_like(temp)

    dT_dt = torch.autograd.grad(temp, t_req, grad_outputs=ones, create_graph=True)[0]
    dT_dx = torch.autograd.grad(temp, x_req, grad_outputs=ones, create_graph=True)[0]
    dT_dy = torch.autograd.grad(temp, y_req, grad_outputs=ones, create_graph=True)[0]

    d2T_dx2 = torch.autograd.grad(dT_dx, x_req, grad_outputs=ones, create_graph=True)[0]
    d2T_dy2 = torch.autograd.grad(dT_dy, y_req, grad_outputs=ones, create_graph=True)[0]

    k_val: torch.Tensor | float
    if use_inferred_k and model.inferred_k is not None:
        k_val = model.inferred_k
    else:
        k_val = material.k_w_m_k

    residual = (
        material.rho_kg_m3 * material.cp_j_kg_k * dT_dt
        - k_val * (d2T_dx2 + d2T_dy2)
        - q_source_w_m3
    )

    return temp, residual, {
        "dT_dt": dT_dt,
        "dT_dx": dT_dx,
        "dT_dy": dT_dy,
        "d2T_dx2": d2T_dx2,
        "d2T_dy2": d2T_dy2,
    }
