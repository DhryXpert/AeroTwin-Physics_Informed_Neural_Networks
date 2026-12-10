"""Week 1 PyTorch baseline network and 3D heat-equation PDE residual."""

import torch
import torch.nn as nn


class HeatNet(nn.Module):
    """Simple MLP mapping normalized (x, y, z, t) -> dimensionless temperature T."""

    def __init__(self, hidden_width: int = 32, num_layers: int = 3) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(4, hidden_width), nn.Tanh()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_width, hidden_width), nn.Tanh()])
        layers.append(nn.Linear(hidden_width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """Predict temperature T given tensor of shape (N, 4) = [x, y, z, t]."""
        return self.net(coords)


def heat_pde_residual(model: nn.Module, coords: torch.Tensor, fo: float) -> torch.Tensor:
    """Compute 3D transient heat residual: dT/dt - Fo * (d2T/dx2 + d2T/dy2 + d2T/dz2)."""
    coords = coords.clone().detach().requires_grad_(True)
    temp = model(coords)

    grads = torch.autograd.grad(
        temp, coords, grad_outputs=torch.ones_like(temp), create_graph=True
    )[0]
    dT_dx, dT_dy, dT_dz, dT_dt = grads[:, 0:1], grads[:, 1:2], grads[:, 2:3], grads[:, 3:4]

    d2T_dx2 = torch.autograd.grad(dT_dx, coords, grad_outputs=torch.ones_like(dT_dx), create_graph=True)[0][:, 0:1]
    d2T_dy2 = torch.autograd.grad(dT_dy, coords, grad_outputs=torch.ones_like(dT_dy), create_graph=True)[0][:, 1:2]
    d2T_dz2 = torch.autograd.grad(dT_dz, coords, grad_outputs=torch.ones_like(dT_dz), create_graph=True)[0][:, 2:3]

    return dT_dt - fo * (d2T_dx2 + d2T_dy2 + d2T_dz2)
