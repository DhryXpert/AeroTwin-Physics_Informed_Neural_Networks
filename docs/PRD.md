# AeroTwin — Product Requirements Document (PRD)

> **Project:** AeroTwin (Physics-Informed Neural Network Digital Twin)  
> **Repository:** `DhryXpert/AeroTwin-Physics_Informed_Neural_Networks`  
> **Status:** Architecture & Planning Phase (No application modules implemented yet)  
> **Target Branch:** `SAHIL`

---

## 1. Product Vision

AeroTwin aims to become an industrial-grade Scientific Machine Learning (SciML) digital twin platform for aerospace turbine thermal simulation. By embedding the governing partial differential equations (PDEs) of heat conduction and boundary physics directly into deep neural network training via Physics-Informed Neural Networks (PINNs), AeroTwin bridges the gap between slow high-fidelity numerical solvers (FEA/CFD) and sparse physical thermocouple/pyrometer telemetry—enabling fast, physically consistent temperature field reconstruction, real-time parametric thermal inference, and inverse material property discovery.

---

## 2. Problem Statement

Thermal management of high-pressure aerospace gas turbine blades is critical to structural integrity, creep life prediction, and cooling channel design. Current industrial workflows face four core bottlenecks:

1. **High Computational Cost of Classical Solvers:** Transient Finite Element Method (FEM) and Conjugate Heat Transfer (CHT) CFD simulations require fine meshes and small time steps, taking hours to days per operating point and making interactive design exploration or real-time digital twinning impractical.
2. **Sparse and Noisy Sensor Coverage:** Physical turbine blades in test rigs or engines can only accommodate a limited number of surface thermocouples or optical pyrometers due to geometric, aerodynamic, and thermal limits, leaving internal blade temperatures unmeasured.
3. **Unknown or Degrading Material Parameters:** Thermal conductivity ($k$) and surface heat transfer coefficients ($h$) vary with temperature, thermal barrier coating (TBC) degradation, and manufacturing tolerances, causing purely forward physics models to drift from physical reality.
4. **Disconnected Research Workflows:** Existing academic PINN scripts are typically isolated notebooks lacking experiment tracking, dataset lineage, numerical baseline benchmarking, API serving, and interactive 3D/2D engineering visualization.

---

## 3. Proposed Solution

AeroTwin provides a unified, full-stack SciML platform combining:

- **Physics-Informed Surrogate & Inverse Engine:** PyTorch + DeepXDE PINN models trained with automatic differentiation to minimize PDE residuals, initial/boundary condition errors, and sparse sensor data discrepancies simultaneously.
- **Numerical Baseline & Validation Engine:** SciPy/NumPy finite-difference/finite-volume transient heat solvers to generate ground-truth reference solutions and quantify PINN $L_2$ and $L_\infty$ errors.
- **Interactive Digital Twin Dashboard:** A high-precision aerospace engineering SaaS interface featuring 2D/3D thermal field visualization (Three.js / React Three Fiber), time-series playback, physics residual diagnostics, sensor overlay, and model benchmarking.
- **Reproducible Experiment & Artifact Management:** Structured relational metadata (SQLite in local development, PostgreSQL in production) paired with versioned file-based storage for checkpoints and multi-dimensional thermal arrays.

**MVP Physical Scope Note:** AeroTwin starts with a **2D transient heat conduction PINN** (representing a turbine blade cross-section or parameterized airfoil slice with Dirichlet, Neumann, and Robin/convective boundary conditions). Full 3D Conjugate Heat Transfer with Navier-Stokes fluid coupling is explicitly treated as a post-MVP extension.

---

## 4. Target Users

| User Persona | Primary Goals | Key Workflows in AeroTwin |
| :--- | :--- | :--- |
| **Aerospace Engineers** | Evaluate turbine blade thermal margins under varying inlet gas temperatures and cooling regimes. | Configure simulation scenarios, inspect 3D/2D thermal hotspots, play back transient heating cycles, compare operating cases. |
| **Thermal Simulation Engineers** | Validate surrogate predictions against classical numerical baselines and physical boundary assumptions. | Run FDM/FEM reference baselines, inspect PDE/BC/IC residual convergence, benchmark PINN inference speed vs. numerical solvers. |
| **Research Scientists (SciML)** | Experiment with PINN architectures, loss weighting, activation functions, collocation sampling, and inverse PDE discovery. | Configure network depth/width, Fourier features, adaptive loss weights, train inverse $k(T)$ or scalar $k$ estimation models, analyze training histories. |
| **Industrial Engineering Teams** | Integrate test-rig or operational sensor telemetry with digital twin predictions and track model provenance. | Upload sensor CSV/Parquet datasets, monitor sensor-vs-prediction residuals, manage project artifacts, audit reproducible runs. |

---

## 5. Functional Requirements

### 5.1 Project & Workspace Management
- **FR-01:** Users shall be able to create, view, update, and archive thermal simulation projects with associated turbine blade models and geometries.
- **FR-02:** Users shall be able to switch active projects from the top navigation selector, scoping dashboards, datasets, simulations, and training runs to the selected project.

### 5.2 Geometry & Dataset Management
- **FR-03:** The platform shall support uploading, registering, and validating 2D cross-section geometries/meshes and 3D blade display meshes (`.glb`, `.stl`, `.obj`, `.json`, `.csv`).
- **FR-04:** The platform shall support ingesting experimental, CFD-derived, and synthetic thermal datasets (`.csv`, `.parquet`, `.npz`, `.h5`) with schema validation (coordinates $x, y, [z]$, time $t$, temperature $T$, optional sensor IDs).
- **FR-05:** Users shall be able to preview dataset summary statistics, spatial coordinate distributions, and temperature ranges in the Dataset Explorer.

### 5.3 Simulation & Baseline Configuration
- **FR-06:** Users shall be able to create simulation configurations specifying domain geometry, material properties ($\rho$, $c_p$, $k$, or unknown $k$ for inverse mode), initial conditions, boundary conditions (Dirichlet, Neumann, convective Robin), internal heat sources $Q$, and time horizon $[0, t_{\max}]$.
- **FR-07:** The backend shall support executing a deterministic 2D numerical baseline solver (FDM/FVM) for forward heat conduction scenarios to provide benchmark ground-truth fields.

### 5.4 PINN Training & Physics Loss Monitoring
- **FR-08:** Users shall be able to configure PINN hyperparameters (architecture, hidden layers, activation function, optimizer such as Adam + L-BFGS, collocation point count, loss weights $\lambda_{\text{pde}}, \lambda_{\text{bc}}, \lambda_{\text{ic}}, \lambda_{\text{data}}$).
- **FR-09:** The platform shall execute asynchronous training jobs and stream/report per-epoch metrics: total loss, PDE residual loss, boundary condition loss, initial condition loss, sensor data loss, and estimated inverse parameters (e.g., $\hat{k}$).
- **FR-10:** Users shall be able to cancel running training jobs, inspect full training history, and resume or compare checkpoints.

### 5.5 Inference, Time-Series Playback & 3D Visualization
- **FR-11:** Trained PINN models shall serve fast point-wise and grid-based temperature field predictions $T(x, y, t)$ via REST API.
- **FR-12:** The Digital Twin Studio shall render an interactive 3D turbine blade / airfoil visualization mapped with predicted temperature colormaps, supporting orbit/pan/zoom, cross-sectional slicing, and point probing.
- **FR-13:** Users shall be able to play, pause, scrub, and adjust playback speed across transient time steps $t \in [0, t_{\max}]$ and inspect peak temperature ($T_{\max}$), mean temperature, and thermal gradient magnitude $|\nabla T|$.

### 5.6 Sensor Integration & Inverse Discovery
- **FR-14:** Users shall be able to overlay sparse sensor coordinates and time-series readings onto the simulated domain and inspect point-wise error ($|T_{\text{pred}} - T_{\text{sensor}}|$).
- **FR-15:** In inverse mode, users shall be able to train a PINN from sparse noisy sensor measurements and known geometry/BCs to infer unknown effective thermal conductivity $k$ (constant or spatially/thermally parameterized) and track $\hat{k}$ convergence across training epochs.

### 5.7 Analytics & Benchmarking
- **FR-16:** The platform shall compute and display quantitative accuracy metrics against reference baselines or validation sensors: MAE, RMSE, Relative $L_2$ Error, Max Absolute Error ($L_\infty$), mean/max PDE residual, and inference speedup factor.

---

## 6. Non-Functional Requirements

| ID | Category | Requirement |
| :--- | :--- | :--- |
| **NFR-01** | **Inference Latency** | Single-slice 2D grid inference (e.g., $100 \times 100$ points, 1 timestep) shall complete in $< 500\text{ ms}$ on CPU and $< 100\text{ ms}$ on GPU once model weights are loaded. |
| **NFR-02** | **Numerical Accuracy** | Forward 2D PINN temperature predictions on canonical transient heat conduction benchmarks shall achieve Relative $L_2$ error $< 2\%$ against the verified numerical baseline. |
| **NFR-03** | **Inverse Accuracy** | Inverse thermal conductivity estimation under $\le 2\%$ Gaussian sensor noise shall recover effective $k$ within $\pm 5\%$ of ground truth. |
| **NFR-04** | **Reproducibility** | Every training run shall persist random seeds, PyTorch/DeepXDE versions, hyperparameter snapshots, dataset IDs, and Git commit/config hashes. |
| **NFR-05** | **Data Separation** | Large multi-dimensional simulation arrays and model checkpoints shall be stored in file/object storage, never as large BLOBs in relational SQL tables. |
| **NFR-06** | **Portability** | Backend database layer shall support SQLite out-of-the-box for local single-machine development and PostgreSQL for multi-user production deployments via configuration. |
| **NFR-07** | **Responsiveness & UX** | UI shall render cleanly across desktop ($1440\text{px}+$), laptop ($1280\text{px}$), and tablet ($768\text{px}$) viewports using the defined warm-cream and forest-green aerospace design system. |
| **NFR-08** | **API Reliability** | All API endpoints shall validate payloads via Pydantic schemas and return structured, deterministic JSON error responses. |

---

## 7. User Roles and Permissions

| Role | Projects & Datasets | Simulations & Training | Inference & Visualization | System & User Admin |
| :--- | :--- | :--- | :--- | :--- |
| **Admin** | Full CRUD across all projects | Full CRUD, cancel any job | Full access | Manage users, roles, storage settings |
| **Simulation Engineer** | Create/edit assigned projects & datasets | Create simulations, launch/cancel training | Run inference, export reports | View system status |
| **Research Scientist** | Create/read datasets, upload benchmarks | Configure custom PINN architectures, launch runs | Compare models, inspect residuals | Read-only settings |
| **Viewer / Reviewer** | Read-only access to shared projects | Read-only simulation & run history | View 3D/2D fields & playback | No access |

*Note: Local single-user development mode may default to an authenticated local Admin/Engineer workspace profile while preserving the RBAC schema for production readiness.*

---

## 8. Core Features

1. **Turbine Thermal Simulation:** Configurable 2D blade cross-section and parametric thermal boundary scenarios with numerical baseline solver comparison.
2. **PINN-Based Temperature Prediction:** Neural surrogate models trained via automatic differentiation on the transient heat PDE, boundary conditions, and initial conditions.
3. **Physics-Based Loss Monitoring:** Real-time and historical breakdown of $\mathcal{L}_{\text{total}}$, $\mathcal{L}_{\text{PDE}}$, $\mathcal{L}_{\text{BC}}$, $\mathcal{L}_{\text{IC}}$, and $\mathcal{L}_{\text{data}}$ to diagnose training pathologies.
4. **3D Thermal Visualization:** Interactive Three.js / React Three Fiber turbine blade viewer with temperature colormap mapping, sensor markers, and cross-sectional inspection.
5. **Sensor Data Integration:** Ingestion, validation, and visualization of sparse thermocouple/pyrometer time-series data alongside PINN predictions.
6. **Time-Series Playback:** Interactive temporal scrubber and animation controls ($t_0 \rightarrow t_{\max}$) showing transient heat propagation and hotspot migration.
7. **Inverse Thermal Conductivity Estimation:** Joint optimization of neural field weights $\theta$ and physical parameter(s) $\hat{k}$ from sparse temperature observations.
8. **Model Performance Analytics:** Side-by-side accuracy, residual, convergence speed, and inference runtime comparisons across PINN architectures and numerical baselines.

---

## 9. MVP Scope

The Minimum Viable Product (MVP) delivers an end-to-end, scientifically verified workflow for **2D transient heat conduction** mapped onto a turbine blade workspace:

- **Physics Scope:** 2D transient heat equation ($\rho c_p \frac{\partial T}{\partial t} = \nabla \cdot (k \nabla T) + Q$) on rectangular and 2D airfoil cross-section domains with Dirichlet, Neumann, and convective Robin boundary conditions.
- **SciML Capabilities:** Forward 2D PINN solver (PyTorch + DeepXDE), sparse sensor assimilation, and scalar inverse thermal conductivity ($\hat{k}$) discovery.
- **Numerical Baseline:** 2D Finite Difference / SciPy reference solver for synthetic benchmark generation and validation.
- **Backend & Storage:** FastAPI REST API, SQLite database for local development (with PostgreSQL-compatible SQLAlchemy models), and local filesystem storage for `.pt` checkpoints and `.npz` prediction/snapshot arrays.
- **Frontend Dashboard:** Responsive React + TypeScript + Vite + Tailwind CSS application covering Overview Dashboard, Simulation Workspace, PINN Model Laboratory, Dataset Explorer, Sensor Monitoring, Digital Twin Studio (2D/3D blade mesh with mapped thermal field), Analytics & Benchmarking, Training History, and Settings.

---

## 10. Future Enhancements (Post-MVP)

1. **Full 3D Conjugate Heat Transfer (CHT) & Navier-Stokes Coupling:** Coupled fluid-thermal PINNs modeling external hot-gas boundary layers and internal cooling channel convection.
2. **Temperature-Dependent Nonlinear Properties:** Neural/spline representations of $k(T)$ and $c_p(T)$ for nickel-based superalloys (e.g., Inconel 718) and thermal barrier coatings (TBC).
3. **Thermo-Mechanical Stress Coupling:** Extending thermal predictions $T(\mathbf{x}, t)$ to predict thermal expansion and creep/fatigue stress hotspots.
4. **Adaptive Collocation & Residual-Based Refinement (RAD):** Dynamic resampling of collocation points in regions with high PDE residuals or steep thermal gradients.
5. **Uncertainty Quantification (UQ):** Bayesian PINNs or deep ensembles providing confidence intervals on temperature and inverse parameter estimates.
6. **Streaming Telemetry & Distributed Training:** MQTT/Kafka sensor ingestion and multi-GPU PyTorch DDP training pipelines.

---

## 11. Acceptance Criteria

Because AeroTwin is currently in the **Architecture & Planning Phase**, no functional code is operational yet. Implementation will be accepted against the following milestone gates:

1. **Numerical Validity:** The 2D baseline solver matches analytical 1D/2D transient heat conduction solutions within $< 0.5\%$ Relative $L_2$ error.
2. **Forward PINN Convergence:** Forward 2D PINN reproduces baseline blade cross-section temperature fields with $< 2\%$ Relative $L_2$ error and monotonically decreasing PDE/BC/IC residuals.
3. **Sparse Sensor Reconstruction:** Given $\le 15$ simulated/experimental sensor locations, the data-assimilated PINN reduces domain-wide RMSE by $\ge 50\%$ compared to pure interpolation or uncalibrated priors.
4. **Inverse Discovery:** Inverse PINN recovers an unknown constant thermal conductivity $k$ within $\pm 5\%$ of ground truth on synthetic noisy ($\le 2\%$) test cases.
5. **End-to-End Platform Integration:** Users can create a project, run a training job via FastAPI, monitor loss history, query inference fields, and visualize 3D/2D transient playback in the React UI without manual script intervention.

---

## 12. Project Limitations and Assumptions

- **2D-First Physical Fidelity:** The MVP models heat conduction in 2D blade cross-sections or simplified 2D domains; 3D spanwise conduction and external aerodynamic film-cooling turbulence are excluded from the MVP solver.
- **3D Visualization Mapping in MVP:** While the Digital Twin Studio renders a 3D turbine blade mesh for engineering context, MVP thermal contours on 3D surfaces represent extruded/mapped 2D cross-section fields or pre-computed 3D benchmark datasets—never unverified claims of live 3D Navier-Stokes CHT solving.
- **Training Latency:** PINN training is iterative and compute-intensive (minutes on GPU, longer on CPU); real-time capability applies to **inference** of trained/fine-tuned surrogates, not from-scratch training.
- **Public Dataset Availability:** Open-access experimental internal turbine blade temperature datasets are scarce; therefore, AeroTwin relies on a combination of verified public thermal/CFD/turbine benchmark datasets and mathematically verified synthetic/numerical baseline datasets for MVP validation (detailed in `docs/DATASET_RESEARCH.md`).
- **Assumed Material Homogeneity (MVP):** MVP forward/inverse baselines assume isotropic material properties within defined domain regions unless multi-zone conductivity masks are explicitly supplied.
