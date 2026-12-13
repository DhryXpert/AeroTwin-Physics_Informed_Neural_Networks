# AeroTwin — Engineering Scenarios & Mathematical Formulation

> **Project:** AeroTwin (Physics-Informed Neural Network Digital Twin)  
> **Physics Baseline:** 2D Transient Heat Conduction  
> **Status:** Mathematical & Engineering Specification (Planning Phase)

---

## 1. Governing Equations & Physical Parameters

All MVP scenarios in AeroTwin are grounded in the conservation of thermal energy in a solid turbine blade domain $\Omega \subset \mathbb{R}^2$ over time $t \in [0, t_{\max}]$.

### 1.1 General Transient Heat Conduction Equation

$$\rho c_p \frac{\partial T}{\partial t} = \nabla \cdot (k \nabla T) + Q$$

In expanded 2D Cartesian coordinates $\mathbf{x} = (x, y)$:

$$\rho c_p \frac{\partial T}{\partial t} = \frac{\partial}{\partial x}\left(k \frac{\partial T}{\partial x}\right) + \frac{\partial}{\partial y}\left(k \frac{\partial T}{\partial y}\right) + Q(x, y, t)$$

### 1.2 Constant Isotropic Thermal Conductivity Form

When density $\rho$, specific heat capacity $c_p$, and thermal conductivity $k$ are spatially uniform and constant, dividing through by $\rho c_p$ yields:

$$\frac{\partial T}{\partial t} = \alpha \nabla^2 T + \frac{Q}{\rho c_p}$$

where the **thermal diffusivity** $\alpha$ is defined as:

$$\alpha = \frac{k}{\rho c_p}$$

and in 2D Cartesian coordinates, the Laplacian is $\nabla^2 T = \frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2}$.

### 1.3 Parameter Definitions & SI Units

| Symbol | Physical Meaning | SI Units | Typical Superalloy Value (e.g., Inconel 718 at ~300–800 K) |
| :--- | :--- | :--- | :--- |
| $T(x, y, t)$ | Solid blade temperature field | $\text{K}$ | $300\text{ K} - 1400\text{ K}$ |
| $t$ | Physical time | $\text{s}$ | $0 - 60\text{ s}$ |
| $x, y$ | Spatial coordinates in blade cross-section | $\text{m}$ | Chord $\sim 0.04 - 0.10\text{ m}$ |
| $\rho$ | Material density | $\text{kg/m}^3$ | $\approx 8190\text{ kg/m}^3$ |
| $c_p$ | Specific heat capacity at constant pressure | $\text{J/(kg}\cdot\text{K)}$ | $\approx 435\text{ J/(kg}\cdot\text{K)}$ |
| $k$ | Thermal conductivity | $\text{W/(m}\cdot\text{K)}$ | $\approx 11.4 - 22.0\text{ W/(m}\cdot\text{K)}$ |
| $\alpha$ | Thermal diffusivity ($\alpha = k / (\rho c_p)$) | $\text{m}^2/\text{s}$ | $\approx 3.2 \times 10^{-6}\text{ m}^2/\text{s}$ |
| $Q$ | Volumetric internal heat source/sink | $\text{W/m}^3$ | $0$ (pure conduction) or $\ne 0$ (volumetric heating/validation) |
| $h$ | Convective heat transfer coefficient (Robin BC) | $\text{W/(m}^2\cdot\text{K)}$ | $500 - 3000\text{ W/(m}^2\cdot\text{K)}$ |
| $T_\infty$ | Ambient/gas-path or coolant bulk temperature | $\text{K}$ | $600\text{ K}$ (coolant) to $1500\text{ K}$ (hot gas) |
| $\mathbf{n}$ | Outward unit normal vector on boundary $\partial \Omega$ | dimensionless | $|\mathbf{n}| = 1$ |

### 1.4 PINN PDE Residual Definition

Given neural approximation $\hat{T}_\theta(x, y, t)$, the dimensionless or scaled PDE residual at collocation point $(x_i, y_i, t_i)$ is:

$$r_{\text{PDE}}(x_i, y_i, t_i) = \frac{\partial \hat{T}_\theta}{\partial t} - \alpha \left( \frac{\partial^2 \hat{T}_\theta}{\partial x^2} + \frac{\partial^2 \hat{T}_\theta}{\partial y^2} \right) - \frac{Q}{\rho c_p}$$

In practice, coordinates and temperatures are normalized ($\tilde{x} = x/L_{\text{ref}}, \tilde{t} = t/t_{\text{ref}}, \tilde{T} = (T - T_{\text{ref}})/\Delta T_{\text{ref}}$) so automatic differentiation gradients remain $\mathcal{O}(1)$ during training.

---

## 2. Scenario 1: Transient Heat Propagation Through a Turbine Blade

### Engineering Problem
During engine startup or rapid throttle acceleration ("slam acceleration"), hot combustion gases impinge on the turbine blade exterior—most intensely at the leading edge—while internal cooling passages extract heat. Engineers must predict how thermal waves propagate through the blade cross-section over time $t \in [0, t_{\max}]$ to identify peak temperatures ($T_{\max}$) and steep thermal gradients ($|\nabla T|_{\max}$) that drive thermal shock and low-cycle fatigue.

### Input Variables
- **Independent Variables:** Spatial coordinates $(x, y) \in \Omega_{\text{blade}}$, time $t \in [0, t_{\max}]$.
- **Known Physical Constants:** $\rho$, $c_p$, $k$ (hence $\alpha = k / (\rho c_p)$), $Q = 0$ (or analytical source $Q$ for manufactured-solution verification).
- **Convective Environment:** External gas heat transfer distribution $h_{\text{gas}}(s)$, $T_{\infty,\text{gas}}(s)$ along outer airfoil boundary $\Gamma_{\text{ext}}$, and internal cooling channel $h_{\text{cool}}$, $T_{\infty,\text{cool}}$ along $\Gamma_{\text{cool}}$.

### Boundary Conditions
- **External Airfoil Surface ($\Gamma_{\text{ext}}$) — Convective Robin BC:**
  $$-k \nabla T \cdot \mathbf{n} = h_{\text{gas}}(x, y) \left( T(x, y, t) - T_{\infty,\text{gas}}(x, y, t) \right)$$
- **Internal Cooling Passage ($\Gamma_{\text{cool}}$) — Convective Robin BC (or Dirichlet benchmark):**
  $$-k \nabla T \cdot \mathbf{n} = h_{\text{cool}} \left( T(x, y, t) - T_{\infty,\text{cool}} \right)$$
- **Symmetry / Adiabatic Root Cut ($\Gamma_{\text{adiabatic}}$, if applicable) — Homogeneous Neumann BC:**
  $$-k \nabla T \cdot \mathbf{n} = 0$$

### Initial Conditions
$$T(x, y, 0) = T_0(x, y) \quad \forall (x, y) \in \Omega$$
*(Typically uniform soak temperature $T_0 = 600\text{ K}$ or steady-state idle profile).*

### Governing Equations & Loss
$$\frac{\partial T}{\partial t} = \alpha \nabla^2 T \quad \text{in } \Omega \times (0, t_{\max}]$$
$$\mathcal{L}_{\text{total}}(\theta) = \lambda_{\text{PDE}} \mathcal{L}_{\text{PDE}} + \lambda_{\text{BC}} \mathcal{L}_{\text{BC}} + \lambda_{\text{IC}} \mathcal{L}_{\text{IC}}$$

### Expected Outputs
- Continuous spatio-temporal temperature field $\hat{T}_\theta(x, y, t)$.
- Derived thermal flux $\mathbf{q} = -k \nabla \hat{T}_\theta$ and gradient magnitude $|\nabla \hat{T}_\theta|$.
- Time-series KPIs: $T_{\max}(t)$, $T_{\text{mean}}(t)$, hotspot coordinates $(x^*, y^*)$.

### Evaluation Metrics
- **Relative $L_2$ Error** against 2D FDM/FEM baseline:
  $$\epsilon_{L_2} = \frac{\|\hat{T} - T_{\text{ref}}\|_2}{\|T_{\text{ref}}\|_2}$$
- **RMSE** ($\text{K}$), **MAE** ($\text{K}$), **Max Absolute Error $L_\infty$** ($\text{K}$).
- **Mean & Max PDE Residual** across held-out collocation points.
- **Inference Speedup:** $\text{Time}_{\text{FDM}} / \text{Time}_{\text{PINN\_infer}}$.

### Physical Assumptions
- 2D planar conduction (negligible spanwise heat flux $\partial T / \partial z \approx 0$ at midspan).
- Constant isotropic material properties ($\rho, c_p, k$) within the baseline blade cross-section.
- Prescribed convective coefficients $h$ (no coupled 3D Navier-Stokes boundary layer solve in MVP).

---

## 3. Scenario 2: Temperature Prediction Using Limited Sensor Readings

### Engineering Problem
In an instrumented turbine test rig or engine demonstrator, physical thermocouples and optical pyrometers can only measure temperature at $M$ sparse discrete points (e.g., $M = 5\text{ to }15$ surface/sub-surface locations) over time, often with measurement noise and uncertain external boundary gas temperatures. Pure data interpolation fails in uninstrumented interior zones and cannot extrapolate safely. AeroTwin uses a data-assimilated PINN to reconstruct the **full dense 2D temperature field** $\hat{T}_\theta(x, y, t)$ consistent with both sparse measurements and the heat conduction PDE.

### Input Variables
- **Sparse Sensor Dataset:** $\mathcal{D}_{\text{sensor}} = \{ (x_m, y_m, t_n, T^{\text{obs}}_{m,n}) \}_{m=1..M,\, n=1..N_t}$ where $T^{\text{obs}} = T^{\text{true}} + \varepsilon$, $\varepsilon \sim \mathcal{N}(0, \sigma^2)$.
- **Known Material Diffusivity:** $\alpha = k / (\rho c_p)$.
- **Known/Partial Boundary & Initial Conditions:** E.g., internal cooling channel condition or adiabatic zones; outer surface BCs may be partially unknown or noisy.

### Boundary & Initial Conditions
- Where boundary conditions are known (e.g., internal cooling holes $\Gamma_{\text{cool}}$): Robin or Dirichlet BC enforced via $\mathcal{L}_{\text{BC}}$.
- Where outer gas-path BCs are uncertain/unmeasured: sparse surface sensors anchor the boundary energy balance implicitly through $\mathcal{L}_{\text{data}}$ combined with interior PDE enforcement $\mathcal{L}_{\text{PDE}}$.
- Initial state enforced via $\mathcal{L}_{\text{IC}}$ if $t=0$ state is known, or reconstructed from early-time sensor trajectories.

### Governing Equations & Composite Loss
$$\frac{\partial T}{\partial t} = \alpha \nabla^2 T + \frac{Q}{\rho c_p}$$
$$\mathcal{L}_{\text{total}}(\theta) = \lambda_{\text{PDE}} \mathcal{L}_{\text{PDE}} + \lambda_{\text{BC}} \mathcal{L}_{\text{BC}} + \lambda_{\text{IC}} \mathcal{L}_{\text{IC}} + \lambda_{\text{data}} \mathcal{L}_{\text{data}}$$
where:
$$\mathcal{L}_{\text{data}}(\theta) = \frac{1}{|\mathcal{D}_{\text{train}}|} \sum_{(x, y, t, T^{\text{obs}}) \in \mathcal{D}_{\text{train}}} \left| \hat{T}_\theta(x, y, t) - T^{\text{obs}} \right|^2$$

### Expected Outputs
- Dense reconstructed field $\hat{T}_\theta(x, y, t)$ across uninstrumented blade interior and leading/trailing edges.
- Sensor-vs-prediction parity diagnostics and residual uncertainty indicators across held-out validation sensors.

### Evaluation Metrics
- **Held-Out Sensor RMSE & MAE** ($\text{K}$) using leave-one-sensor-out or temporal holdout splits.
- **Full-Field Relative $L_2$ Error** (on benchmark cases where dense FDM/CFD ground truth exists).
- **Improvement Over Pure Interpolation:** RMSE reduction vs. Kriging / RBF interpolation baseline.

### Physical Assumptions
- Sensor measurement noise is zero-mean (e.g., $\sigma \le 2\%$ of $\Delta T$).
- Sensor spatial coordinates $(x_m, y_m)$ are accurately registered to the 2D blade geometry.
- Material diffusivity $\alpha$ is known or within nominal design tolerances.

---

## 4. Scenario 3: Inverse Discovery of Unknown Thermal Conductivity

### Engineering Problem
Thermal barrier coatings (TBCs), superalloy aging, oxidation, and manufacturing variations alter a blade's effective thermal conductivity $k_{\text{eff}}$. Using only known geometry, density $\rho$, specific heat $c_p$, boundary heat fluxes/temperatures, and sparse noisy temperature measurements $T^{\text{obs}}$, engineers need to **infer the unknown effective thermal conductivity $\hat{k}$** (or diffusivity $\hat{\alpha}$) without destructive testing.

### Input Variables
- **Sparse Temperature Observations:** $\mathcal{D}_{\text{sensor}} = \{ (x_m, y_m, t_n, T^{\text{obs}}_{m,n}) \}$.
- **Known Material Parameters:** $\rho$, $c_p$.
- **Known Geometry & Boundary Conditions:** Domain $\Omega$ and prescribed flux/Dirichlet/Robin conditions (note: identifiability requires non-zero spatial/temporal thermal gradients, e.g., transient heating or non-zero boundary flux).
- **Initial Guess:** $\hat{k}^{(0)} > 0$ (parameterized via $\hat{k} = k_{\text{scale}} \cdot \text{softplus}(\psi)$ or $\exp(\psi)$ to strictly enforce $\hat{k} > 0$).

### Boundary & Initial Conditions
- Same physical BCs as Scenario 1, parameterized cleanly with $\hat{k}$ wherever Robin/Neumann flux appears:
  $$-\hat{k} \nabla T \cdot \mathbf{n} = h (T - T_\infty) \quad \text{or} \quad -\hat{k} \nabla T \cdot \mathbf{n} = q''_{\text{known}}$$
  *(Note: At least one non-homogeneous Neumann/Robin flux or known internal heat source $Q$ is required to uniquely identify $k$ separately from $h$ or $\rho c_p$; otherwise only the ratio $\alpha = k/(\rho c_p)$ is identifiable from interior PDE residuals alone!)*
- Initial condition: $T(x, y, 0) = T_0(x, y)$.

### Governing Equations & Joint Inverse Optimization
$$\rho c_p \frac{\partial \hat{T}_\theta}{\partial t} - \hat{k} \left( \frac{\partial^2 \hat{T}_\theta}{\partial x^2} + \frac{\partial^2 \hat{T}_\theta}{\partial y^2} \right) - Q = 0$$
$$\min_{\theta, \psi} \; \mathcal{L}_{\text{total}}(\theta, \psi) = \lambda_{\text{PDE}} \mathcal{L}_{\text{PDE}}(\theta, \hat{k}(\psi)) + \lambda_{\text{BC}} \mathcal{L}_{\text{BC}}(\theta, \hat{k}(\psi)) + \lambda_{\text{IC}} \mathcal{L}_{\text{IC}}(\theta) + \lambda_{\text{data}} \mathcal{L}_{\text{data}}(\theta)$$

Both network weights $\theta$ and physical conductivity parameter $\psi$ are updated jointly via backpropagation (Adam followed by L-BFGS refinement).

### Expected Outputs
- Estimated scalar effective thermal conductivity $\hat{k}$ ($\text{W/(m}\cdot\text{K)}$) and inferred diffusivity $\hat{\alpha} = \hat{k}/(\rho c_p)$.
- Epoch-by-epoch convergence trajectory $\hat{k}(\text{epoch})$.
- Full reconstructed temperature field $\hat{T}_\theta(x, y, t)$ consistent with the discovered $\hat{k}$.

### Evaluation Metrics
- **Relative Parameter Error:**
  $$\epsilon_k = \frac{|\hat{k} - k_{\text{true}}|}{k_{\text{true}}} \times 100\%$$
  *(MVP target: $\epsilon_k \le 5\%$ under $\le 2\%$ Gaussian sensor noise).*
- **Parameter Convergence Stability:** Variance of $\hat{k}$ over final $10\%$ of training epochs.
- **Reconstructed Temperature RMSE** ($\text{K}$) on held-out sensors.

### Physical Assumptions
- Thermal conductivity $k$ is spatially uniform and temperature-independent (effective scalar $k$) in the MVP; spatially varying $k(x, y)$ or $k(T)$ is reserved for post-MVP extension.
- Identifiability condition holds: transient temperature gradients and boundary flux information are sufficient to avoid degeneracy.
