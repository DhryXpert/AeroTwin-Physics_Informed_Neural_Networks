# AeroTwin — Final Technical Project Report

> **Project:** AeroTwin — Physics-Informed Neural Networks (PINNs) for Thermal Simulation  
> **Repository:** `DhryXpert/AeroTwin-Physics_Informed_Neural_Networks`  
> **Working Branch:** `SAHIL`  
> **Scope Note:** All executed experiments and measured metrics in this report use **synthetic manufactured-solution data** for the **2D transient heat conduction equation** on a square domain. No real experimental turbine blade measurements or 3D Navier-Stokes CHT simulations have been validated yet.

---

## 1. Problem Statement & Industrial Motivation

High-pressure aerospace gas turbine blades operate in extreme thermal environments where accurate transient temperature prediction drives cooling design and creep-life assessment. Classical transient FEA/CFD solvers are computationally expensive for interactive exploration, while physical thermocouple instrumentation is sparse. AeroTwin investigates an end-to-end Scientific Machine Learning (SciML) digital twin workflow that couples governing PDEs with sparse observations:

$$\text{PINN Training (PyTorch)} \longrightarrow \text{Checkpoints / ZIP} \longrightarrow \text{FastAPI Inference} \longrightarrow \text{React + Three.js 3D Visualization}$$

---

## 2. Governing Equation, Analytical Solution & FDM Baseline

### 2.1 Governing 2D Transient Heat Equation
$$\rho c_p \frac{\partial T}{\partial t} = k \left(\frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2}\right) + Q, \qquad \alpha = \frac{k}{\rho c_p}$$

For `EXP-001`–`EXP-003`: square domain $[0, L]^2$ with $L = 0.10\text{ m}$, $t \in [0, 10.0]\text{ s}$, $\rho = 1000\text{ kg/m}^3$, $c_p = 100\text{ J/(kg}\cdot\text{K)}$, $k = 5.0\text{ W/(m}\cdot\text{K)}$ ($\alpha = 5.0 \times 10^{-5}\text{ m}^2/\text{s}$), $Q = 0$, $T_\infty = 600\text{ K}$, $A = 300\text{ K}$.

### 2.2 Manufactured Analytical Solution
$$T(x, y, t) = T_\infty + A \sin\!\left(\frac{\pi x}{L}\right) \sin\!\left(\frac{\pi y}{L}\right) \exp\!\left(-\frac{2 \pi^2 \alpha t}{L^2}\right)$$

Verified in `scientific-ml/src/aerotwin/physics/heat_2d.py` and `experiments/exp_001.py`.

### 2.3 Explicit 2D FDM Reference
Implemented in `solve_fdm_2d_explicit()` enforcing the stability condition $\frac{\alpha \Delta t}{\Delta x^2} \le \frac{1}{4}$ for equal spacing ($31 \times 31$ grid, `cfl_safety = 0.85`). Measured discretization error at $t = 10.0\text{ s}$:
- `MAE = 0.0592 K`, `RMSE = 0.0756 K`, `Relative L2 = 0.000118`, `Max Abs Error = 0.1563 K`, `alpha*dt/dx^2 = 0.2123`.

---

## 3. PINN Architecture, Optimization & Inverse Discovery

### 3.1 Architecture (`HeatPINN2D`)
- Input: $(x, y, t) \in \mathbb{R}^3$ normalized internally to $[-1, 1]$ via registered buffers.
- Network: **5 hidden layers × 64 neurons**, `tanh` activation, Xavier initialization.
- Output: temperature $T$ in Kelvin ($\text{K}$), denormalized via registered buffers so `torch.autograd.grad` produces exact SI-unit derivatives $\frac{\partial T}{\partial t}, \frac{\partial^2 T}{\partial x^2}, \frac{\partial^2 T}{\partial y^2}$.

### 3.2 Forward Experiments: `EXP-001` vs. `EXP-002`
Evaluated locally on CPU (`torch 2.11.0+cpu`) over the same unseen $41 \times 41$ spatial grid at $t \in \{2.0, 5.0, 8.0, 10.0\}\text{ s}$:

| Metric | `EXP-001` (Baseline) | `EXP-002` (Optimized) | FDM Discretization |
| :--- | :---: | :---: | :---: |
| **Config Changes** | Uniform, $\lambda_{\text{PDE}}=1$, StepLR, Adam 2000 | Sobol, $\lambda_{\text{PDE}}=5$, CosineLR, Grad Clip 1.0, Adam 2000 + L-BFGS | Explicit FTCS $31 \times 31$ |
| **Final Loss** | `0.002867` | `0.000596` | — |
| **Held-Out MAE (K)** | `0.4435` | `0.1719` | `0.0592` |
| **Held-Out RMSE (K)** | `0.6429` | `0.2475` | `0.0756` |
| **Held-Out Rel. $L_2$** | `0.000963` | `0.000371` | `0.000118` |
| **Max Abs Error (K)** | `6.8489` | `1.8646` | `0.1563` |
| **Mean \|PDE Residual\|** | `42,732.7` | `10,590.9` | — |
| **IC / BC Violation MAE (K)** | `0.6107` / `1.2987` | `0.2439` / `0.5546` | — |

**Measured Improvement:** `EXP-002` reduced held-out **RMSE and Relative $L_2$ by `61.51%`** and **Max Error by `72.8%`** vs. `EXP-001`.

### 3.3 Inverse Thermal Conductivity Discovery (`EXP-003`)
Trainable positive parameterization $k = \text{softplus}(\psi) + 10^{-6}$ trained with 100 sparse sensors (evaluated on 50 held-out sensors; true $k = 5.0\text{ W/(m}\cdot\text{K)}$ hidden from optimizer):

| Case ID | Noise $\sigma$ | Init $k$ | Estimated $\hat{k}$ | Rel. Error | Held-Out RMSE (K) | Held-Out Rel. $L_2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `noise_free_guess_8` | `0.0 K` | `8.0` | `4.9924` | `0.152%` | `0.1177` | `0.000166` |
| `low_noise_guess_8` | `1.5 K` | `8.0` | `4.9927` | `0.146%` | `0.1954` | `0.000276` |
| `noise_free_guess_2_5` | `0.0 K` | `2.5` | `5.0062` | `0.123%` | `0.1232` | `0.000174` |

*(Mean $|\partial T/\partial t| \approx 10.39\text{–}10.42\text{ K/s}$ across the transient window ensured identifiability when $\rho$ and $c_p$ are known.)*

---

## 4. Backend, Frontend & 3D Digital Twin Integration

- **FastAPI Backend (`backend/app/`):** Metric-driven checkpoint selector (`PINNModelService`) selects `AEROTWIN-PINN-EXP-002` (`full_field`, `relative_l2 = 0.000371`). Exposes `/`, `/health`, `/experiments`, `/model/info`, `/predict`, `/predict/grid`, and `/simulate` with strict Pydantic v2 validation (`NaN`/`Inf`, negative time, domain bounds, grid dims).
- **React + Three.js Frontend (`frontend/`):** Warm-cream & forest-green aerospace SaaS dashboard with 9 routes. `DigitalTwinStudioPage` connects live to FastAPI (`POST /predict/grid` with request timeout handling, debounced time slider, playback controls, fixed color scale, explicit offline error banner), mapping returned Kelvin temperatures onto the procedural twisted turbine blade (`TurbineViewer`) via bilinear vertex interpolation.
- **Resilient Colab Storage (`scientific-ml/src/aerotwin/storage/`):** 3-mode fallback (**Mode A:** Drive Mount $\rightarrow$ **Mode B:** Drive API $\rightarrow$ **Mode C:** local `/content/AeroTwin_Artifacts/` + SHA-256 ZIP backup) handling Colab's `credential propagation was unsuccessful` error safely.

---

## 5. Measured System Performance (Local CPU)

| Operation | Measured Value (`torch 2.11.0+cpu`) |
| :--- | :---: |
| Startup Model Load (`EXP-002`) | `146.96 ms` |
| Cold Single-Point Prediction `(0.05, 0.05, 5.0)` | `53.15 ms` (`783.04 K` vs. true `783.15 K`, err `0.11 K`) |
| Batch Inference (100 points) | `7.36 ms` |
| Studio Grid (`31×31` at `t=5.0s`) | `9.97 ms` (`18.89 KB` JSON) |
| Time-Series Simulation (`5 × 25×25` frames) | `23.26 ms` (`57.24 KB` JSON) |

---

## 6. Known Limitations & Future Improvements

1. **Synthetic Physics Scope:** Validated on 2D transient heat conduction with constant isotropic properties and homogeneous Dirichlet BCs on a square domain—not yet validated on real turbine blade experimental data or 3D Navier-Stokes CHT.
2. **3D Mapping:** The 2D PINN temperature grid is mapped bilinearly onto a procedural 3D twisted blade mesh rather than a native 3D CAD blade volumetric field.
3. **Browser & Deployment Verification:** Live Chrome WebGL inspection (requires Chrome remote debugging port), Google Colab T4 GPU / Drive Mode A runs, and `docker compose up` have not been executed in this environment.
4. **Sobol Warning:** `n_collocation = 2000` emits a minor SciPy balance warning; switching to `2048` in future runs resolves it.
5. **Security:** No authentication or rate limiting is enabled on the FastAPI inference endpoints yet.
