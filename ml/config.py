"""Basic physical constants, normalized scales, and seed control for AeroTwin."""

import os
import random
import numpy as np

SEED = 42

# Baseline turbine blade material (Inconel-718)
RHO = 8190.0          # density [kg/m^3]
CP = 435.0            # specific heat [J/(kg*K)]
K_REF = 18.0          # thermal conductivity [W/(m*K)]
ALPHA = K_REF / (RHO * CP)  # thermal diffusivity [m^2/s]

# Blade dimensions & thermal window
CHORD = 0.04          # root chord [m] (40 mm)
SPAN = 0.08           # span length [m] (80 mm)
T_COOL = 300.0        # initial / cooled root temperature [K]
T_GAS = 1250.0        # hot combustion gas temperature [K]
T_MAX = 10.0          # transient window [s]

# Dimensionless Fourier number Fo = alpha * t_max / chord^2
FO_REF = ALPHA * T_MAX / (CHORD ** 2)


def to_dimensionless_temp(temp_k):
    """Map Kelvin -> theta in [0, 1]."""
    return (temp_k - T_COOL) / (T_GAS - T_COOL)


def to_kelvin(theta):
    """Map theta in [0, 1] -> Kelvin."""
    return T_COOL + theta * (T_GAS - T_COOL)


def set_seed(seed: int = SEED) -> None:
    """Set reproducible random seeds across Python, NumPy, and PyTorch (if installed)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
