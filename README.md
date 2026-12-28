# AeroTwin — Physics-Informed Neural Network (PINN) Thermal Digital Twin

**Week 3 Release (Forward + Inverse PINN & Transient Playback)**  
AeroTwin models 3D transient heat conduction $T(x, y, z, t)$ across a twisted, tapered NACA 2412 gas-turbine blade over a 10-second thermal window using **PyTorch + DeepXDE**, validates PDE compliance on unseen space-time points against a **3D Finite-Difference** reference solver, recovers unknown thermal conductivity $k$ from sparse sensor readings, and renders interactive `0–10s` 3D temperature playback in **React + Three.js (`@react-three/fiber`)**.

---

## 1. Governing Physics & Dimensionless Formulation

Inside the solid turbine blade domain $\Omega_{\text{blade}}$ over $t \in [0, 10]\text{ s}$ (Inconel-718 baseline properties: $\rho = 8190\text{ kg/m}^3$, $c_p = 435\text{ J/(kg}\cdot\text{K)}$, $k = 18.0\text{ W/(m}\cdot\text{K)}$):

$$\frac{\partial \theta}{\partial \tau} = \text{Fo}\,\left(\frac{\partial^2 \theta}{\partial x^{*2}} + \frac{\partial^2 \theta}{\partial y^{*2}} + \frac{\partial^2 \theta}{\partial z^{*2}}\right)$$

- **Dimensionless Scales:** Spatial coordinates normalized by root chord $L_{\text{ref}} = 0.04\text{ m}$ ($z^* \in [0, 2.0]$ for $80\text{ mm}$ span), time $\tau = t / 10\text{ s} \in [0, 1]$, and temperature $\theta = (T - 300\text{ K}) / 950\text{ K} \in [0, 1]$.
- **Initial Condition ($\tau = 0$):** Uniform cool blade $\theta = 0$ ($300\text{ K}$).
- **Boundary Conditions:**
  - **Root ($z^* = 0$):** Cooled Dirichlet $\theta = 0$ ($300\text{ K}$).
  - **Tip ($z^* = 2.0$):** Insulated Neumann $\frac{\partial \theta}{\partial n^*} = 0$.
  - **Airfoil Skin:** Convective Robin $\frac{\partial \theta}{\partial n^*} = -\text{Bi}(\theta - \theta_{\text{gas}})$ modeling hot combustion gas peaking at the leading edge ($1250\text{ K}$).

> *Scope Note:* Core modeling focuses on 3D transient heat conduction with convective Robin boundaries matching the Week 1–4 deliverables; coupled fluid Navier-Stokes and thermoelastic stress are planned as post-core extensions.

---

## 2. Progress Through Week 3

| Milestone | Implemented Deliverables | Key Verification |
| :--- | :--- | :--- |
| **Week 1 (ML & UI)** | `ml/config.py`, PyTorch `HeatNet` (`ml/model.py`), NACA 2412 blade mesh (`ml/geometry.py`), React + Three.js 3D viewer (`web/`) | Forward pass & autograd residual verified (`01_week1_heat_mlp.ipynb`); interactive 3D blade (`2,214` vertices, `4,368` triangles) |
| **Week 2 (ML & UI)** | `TurbineBladeGeometry` + DeepXDE `TimePDE` (`ml/pinn.py`), Colab GPU training (`02_week2_deepxde_pinn.ipynb`), collocation sampling & `<points>` overlay | Trained `8,000` Adam + `1,000` L-BFGS steps on Colab T4 (`5.74e-03` loss); `3,000` collocation points overlaid in UI |
| **Mid-Project Review** | 3D FD reference solver & unseen-point PDE audit (`ml/audit.py`, `02b_mid_review_audit.ipynb`), `Turbo` vertex heatmap + Kelvin legend (`web/`) | **`1.042%` normalized PDE residual** across `20,000` unseen points; live PINN thermal field (`300.0 K → 1001.2 K`) |
| **Week 3 (ML & UI)** | Inverse conductivity solver (`ml/inverse.py`, `03_week3_inverse.ipynb`), `20` mock thermocouple readings (`results/mock_sensors.json`), `0–10s` playback slider (`web/`) | Recovered $k = \mathbf{17.95\text{ W/(m}\cdot\text{K)}}$ vs. $18.0\text{ W/(m}\cdot\text{K)}$ (**`0.262%` error**) from `10.8` initial guess; `21` interpolated `0–10s` frames |

---

## 3. Mid-Project Review Audit Results

Evaluated in [`notebooks/02b_mid_review_audit.ipynb`](notebooks/02b_mid_review_audit.ipynb) on Colab T4 GPU and saved in [`results/mid_review_audit.json`](results/mid_review_audit.json):

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Unseen Audit Points** | `20,000` | Fresh space-time points never used in training |
| **Mean Absolute PDE Residual** | `0.00443` | Dimensionless $|\partial_\tau \theta - \text{Fo}\,\nabla^{*2}\theta|$ |
| **RMSE PDE Residual** | `0.00620` | Dimensionless root-mean-square residual |
| **Normalized PDE Residual** | **`1.042%`** | Residual RMSE scaled by dominant PDE term RMS |
| **Relative $L_2$ vs. 3D FD Grid** | `13.535%` | `53.42 K` RMSE vs. `34×20×41` explicit Cartesian voxel FD grid |
| **Predicted Temperature Range** | `300.0 K → 1001.2 K` | Cooled root (`300 K`) to hot-gas leading edge (`1001.2 K`) at `t = 10s` |

---

## 4. Repository Structure

```text
├── ml/
│   ├── __init__.py
│   ├── config.py                  # Material, blade dimensions, dimensionless scaling, seeding
│   ├── geometry.py                # NACA 2412 blade math, containment/normals, JSON exporters
│   ├── model.py                   # Baseline PyTorch MLP & autograd PDE residual
│   ├── pinn.py                    # DeepXDE TurbineBladeGeometry & TimePDE (Dirichlet/Neumann/Robin/IC)
│   ├── audit.py                   # 3D Finite-Difference solver, unseen-point audit, 0-10s heatmap export
│   └── inverse.py                 # Mock thermocouple generator & inverse conductivity PINN trainer
├── notebooks/
│   ├── 00_colab_bootstrap.ipynb   # Colab GPU setup & smoke test
│   ├── 01_week1_heat_mlp.ipynb    # Week 1 PyTorch MLP baseline
│   ├── 02_week2_deepxde_pinn.ipynb# Week 2 DeepXDE PINN training
│   ├── 02b_mid_review_audit.ipynb # Mid-Review Physics Audit & PINN heatmap export
│   └── 03_week3_inverse.ipynb     # Week 3 inverse k discovery from sparse sensors
├── results/
│   ├── mid_review_audit.json      # Audited PDE residual & FD comparison metrics
│   ├── mock_sensors.json          # 20 sparse thermocouple readings (including cooled root zone)
│   └── inverse_k_audit.json       # Inverse thermal conductivity convergence history & accuracy
├── web/
│   ├── public/
│   │   ├── blade_mesh.json        # NACA 2412 surface mesh (2,214 vertices, 4,368 faces)
│   │   ├── collocation_points.json# Sampled 3D collocation cloud (2,000 interior, 1,000 boundary)
│   │   └── blade_heatmap.json     # PINN surface temperatures across 21 frames (t = 0s..10s)
│   └── src/
│       ├── App.jsx                # Parallel dashboard (3D viewport, 0-10s playback, audit, specs)
│       ├── BladeScene.jsx         # Three.js / R3F blade mesh, Turbo heatmap, collocation points
│       ├── index.css              # Light/Dark Tailwind v4 theme
│       └── main.jsx
├── requirements.txt
└── .gitignore
```

---

## 5. How to Run

### Interactive 3D Dashboard (Local Machine)
```bash
cd web
npm install
npm run dev
```
Open the local URL printed by Vite to scrub or play the `0–10s` 3D thermal heatmap, toggle collocation points (`Interior` vs. `Boundary`), switch wireframe/solid views, and toggle light/dark mode.

### PINN Training & Audits (Google Colab GPU)
1. Open [`notebooks/02_week2_deepxde_pinn.ipynb`](notebooks/02_week2_deepxde_pinn.ipynb) on a Colab `T4 GPU` runtime to train the forward DeepXDE model.
2. Open [`notebooks/02b_mid_review_audit.ipynb`](notebooks/02b_mid_review_audit.ipynb) to compute the unseen-point PDE residual audit and regenerate `web/public/blade_heatmap.json`.
3. Open [`notebooks/03_week3_inverse.ipynb`](notebooks/03_week3_inverse.ipynb) to run inverse thermal conductivity recovery from the `20` mock sensor readings in `results/mock_sensors.json`.

---

## 6. Upcoming Roadmap (Week 4)
- **Week 4:** GPU collocation scaling benchmarks (`PDEPointResampler`) and Plotly inference-speed / inverse-convergence charts vs. traditional FD solving.
