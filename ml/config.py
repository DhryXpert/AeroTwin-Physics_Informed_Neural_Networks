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
H_STAR = SPAN / CHORD # dimensionless span (= 2.0)
TAPER = 0.28          # chord reduction from root to tip (tip = 0.72 * root)
TWIST_DEG = 28.0      # linear twist from root (0 deg) to tip (28 deg)

T_COOL = 300.0        # initial / cooled root temperature [K]
T_GAS = 1250.0        # hot combustion gas temperature at leading edge [K]
T_MAX = 10.0          # transient window [s]
H_CONV_BASE = 650.0   # base convective heat transfer coeff [W/(m^2*K)]
H_CONV_LE = 1200.0    # leading-edge convective heat transfer coeff [W/(m^2*K)]

# Dimensionless Fourier & Biot numbers
FO_REF = ALPHA * T_MAX / (CHORD ** 2)
BI_BASE_REF = H_CONV_BASE * CHORD / K_REF
BI_LE_REF = H_CONV_LE * CHORD / K_REF


def fo_for_k_ratio(k_ratio=1.0):
    """Fourier number Fo(k_tilde) = Fo_ref * (k / k_ref)."""
    return FO_REF * k_ratio


def bi_for_k_ratio(h_w_m2k: float = H_CONV_BASE, k_ratio=1.0):
    """Biot number Bi(k_tilde) = (h * L_ref / k_ref) / (k / k_ref)."""
    return (h_w_m2k * CHORD / K_REF) / k_ratio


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
