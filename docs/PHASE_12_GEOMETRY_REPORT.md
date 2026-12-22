# AeroTwin — Phase 12 Turbine Blade Geometry & Thermal Domain Report

> **Branch:** `SAHIL`  
> **Experiment Identifier:** `AEROTWIN-PINN-EXP-004` (scaffolding only — training **not** started)  
> **Real Target Geometry:** VKI `LS-94` Film-Cooled High-Pressure Turbine Cascade (`https://doi.org/10.5281/zenodo.18932994`, archive `LS94_database_REV260302.zip`)  
> **Current Workspace Geometry Provenance:** `synthetic_demo` (clearly separated from real VKI `LS-94` data; real archive pending download)

---

## 1. Geometry & Dataset Investigation

- **Repository Check:** No real VKI `LS-94` `.csv`, `.dat`, `.stl`, or `.glb` coordinate files exist in `D:\AEROTWIN`.
- **Verified Public Sources Identified:**
  1. **VKI LS-94 Database (Primary Target):** von Karman Institute for Fluid Dynamics, Zenodo record `18932994` (`https://doi.org/10.5281/zenodo.18932994`, archive `LS94_database_REV260302.zip`). Contains blade vane coordinates, film-cooling hole layouts, aerodynamic/heat-transfer measurements, inlet turbulence, and coolant parameters.
  2. **VKI LS-89 RANS Database (Secondary Reference):** `LS89-RANS-Data` on GitHub (Fornasari et al., *Energies*/MDPI), covering `MUR43`/`MUR45`/`MUR47` conditions.
- **Missing Real Data in Workspace:** Neither raw airfoil coordinates nor measured heat-transfer coefficients ($h$) / gas temperatures ($T_\infty$) have been downloaded into this sandboxed environment. Per project integrity rules, **no synthetic coordinates are labeled as real VKI `LS-94` data**.

---

## 2. Implemented Geometry Pipeline (`scientific-ml/src/aerotwin/geometry/`)

- **[airfoil.py](file:///D:/AEROTWIN/scientific-ml/src/aerotwin/geometry/airfoil.py):**
  - Reusable CSV/DAT airfoil loader (`load_airfoil_file`).
  - Cleaning & validation (`validate_and_process_blade`): removes `NaN`/`Inf` and duplicate points, converts units (`mm`/`cm`/`m` $\rightarrow$ `m`), enforces polygon closure, checks self-intersections, computes shoelace area, chord length, max thickness, and classifies **leading edge**, **trailing edge**, **pressure side**, and **suction side**.
  - Vectorized ray-casting `point_in_polygon()` and `sample_blade_domain()` producing strictly interior collocation points, geometry-aware IC points, and zone-tagged surface boundary points with outward unit normals $(\mathbf{n}_x, \mathbf{n}_y)$.
  - Exports processed JSON + provenance metadata (`datasets/geometries/synthetic_turbine_blade_demo_{metadata,processed}.json`).
- **[boundary_conditions.py](file:///D:/AEROTWIN/scientific-ml/src/aerotwin/geometry/boundary_conditions.py):**
  - Provenance-tagged `BoundaryConditionSpec` supporting `dirichlet`, `neumann`, and `robin` (`-k ∇T·n = h(T - T_inf)`) per zone (`leading_edge`, `suction_side`, `pressure_side`, `trailing_edge`), validating non-negative $h$ and required physical parameters.
- **[blade_pinn.py](file:///D:/AEROTWIN/scientific-ml/src/aerotwin/geometry/blade_pinn.py):**
  - `compute_surface_bc_residual()` evaluates curved-surface Dirichlet, Neumann, and Robin residuals via PyTorch autograd normal flux $-k (\partial T/\partial x \cdot n_x + \partial T/\partial y \cdot n_y)$ while keeping `EXP-001`, `EXP-002`, and `EXP-003` untouched.
- **[exp_004.yaml](file:///D:/AEROTWIN/scientific-ml/configs/exp_004.yaml):**
  - Separate experiment configuration for `AEROTWIN-PINN-EXP-004` (`training_ready: false`, `data_provenance: synthetic_demo`).

---

## 3. Backend & Frontend Integration

- **Backend ([backend/app/main.py](file:///D:/AEROTWIN/backend/app/main.py)):** Added backwards-compatible `GET /geometries` listing processed geometry metadata and provenance from `datasets/geometries/` without altering existing square-domain endpoints.
- **Frontend ([frontend/src/api/client.ts](file:///D:/AEROTWIN/frontend/src/api/client.ts)):** Added typed `aeroApi.listGeometries()` helper.

---

## 4. Readiness & Remaining Limitations

- **EXP-004 Training Ready?** **No (`training_ready: false`).** Pipeline & unit tests are ready, but real VKI `LS-94` coordinates/BCs and an unstructured-mesh FEM/FVM numerical reference solver are still required before claiming valid turbine-blade thermal simulation.
- **Real Turbine Data Validated?** **No.** All executed training experiments (`EXP-001`–`EXP-003`) remain square-domain synthetic manufactured-solution benchmarks.
