# AeroTwin — Day 5 Real Turbine Geometry Readiness & EXP-004 Validation

> **Date:** 31 December 2026  
> **Branch:** `SAHIL` (HEAD at `ba4c615 test: strengthen AeroTwin scientific reproducibility`)  
> **Final Verdict:** **`NOT READY — REQUIRED DATA MISSING`**  
> **Data Scope Honesty:** No real VKI `LS-94` geometry or experimental thermal measurement exists locally. All geometry tests use clearly labeled synthetic fixtures (`synthetic_demo`). No real turbine simulation or experimental validation is claimed.

---

## 1. Geometry Implementation Inspected

- **Geometry Pipeline:** [airfoil.py](file:///D:/AEROTWIN/scientific-ml/src/aerotwin/geometry/airfoil.py) (`BladeGeometry2D`, `load_airfoil_file`, `validate_and_process_blade`, `count_self_intersections`, `polygon_area`, `point_in_polygon`, `generate_synthetic_demo_blade`, `export_processed_geometry`, `sample_blade_domain`)
- **Thermal Boundary Conditions:** [boundary_conditions.py](file:///D:/AEROTWIN/scientific-ml/src/aerotwin/geometry/boundary_conditions.py) (`BoundaryConditionSpec`, `BladeBoundaryConditionSet`, `build_synthetic_demo_blade_bcs`)
- **Geometry-Aware PINN Operator:** [blade_pinn.py](file:///D:/AEROTWIN/scientific-ml/src/aerotwin/geometry/blade_pinn.py) (`compute_surface_bc_residual`)
- **Package Exports:** [geometry/\_\_init\_\_.py](file:///D:/AEROTWIN/scientific-ml/src/aerotwin/geometry/__init__.py)
- **EXP-004 Config:** [exp_004.yaml](file:///D:/AEROTWIN/scientific-ml/configs/exp_004.yaml)
- **Existing Tests:** [test_geometry_and_blade_pinn.py](file:///D:/AEROTWIN/tests/unit/test_geometry_and_blade_pinn.py)
- **Backend & Frontend Integration:** [main.py](file:///D:/AEROTWIN/backend/app/main.py) (`GET /geometries`), [client.ts](file:///D:/AEROTWIN/frontend/src/api/client.ts) (`aeroApi.listGeometries()`), [DigitalTwinStudioPage.tsx](file:///D:/AEROTWIN/frontend/src/pages/DigitalTwinStudioPage.tsx)
- **Prior Reports:** [PHASE_12_GEOMETRY_REPORT.md](file:///D:/AEROTWIN/docs/PHASE_12_GEOMETRY_REPORT.md), [FINAL_VALIDATION_REPORT.md](file:///D:/AEROTWIN/docs/FINAL_VALIDATION_REPORT.md), [DATASET_RESEARCH.md](file:///D:/AEROTWIN/docs/DATASET_RESEARCH.md)
- **Pre-existing Working-Tree Changes Preserved:** `.gitignore`, `backend/app/services/model_service.py`, `scripts/validate_phase11.py`, `tests/unit/test_physics_and_pinn.py`.

---

## 2. Actual Data Source Availability & Provenance Audit

- **Documented Target Source:** VKI `LS-94` Film-Cooled High-Pressure Turbine Cascade — Zenodo DOI `10.5281/zenodo.18932994` (`LS94_database_REV260302.zip`).
- **Local Workspace Check:**
  - `Test-Path D:\AEROTWIN\datasets` → **`False`**
  - `Test-Path D:\AEROTWIN\datasets\geometries` → **`False`**
  - Recursive search for `*ls94*`, `*LS-94*`, `*zenodo*`, `*blade*processed*`, `*blade*metadata*` → **0 files found**.
  - Direct `GET /geometries` route handler check → **`{'count': 0, 'geometries': []}`**.
- **Consequence:** Neither the real VKI `LS-94` dataset nor the exported `synthetic_turbine_blade_demo_processed.json` referenced in [exp_004.yaml](file:///D:/AEROTWIN/scientific-ml/configs/exp_004.yaml) is currently materialized on disk.
- **Provenance Integrity:** No synthetic airfoil coordinates were fabricated or labeled as `LS-94`. Per project safety rules, the missing Zenodo archive is recorded as a hard blocker before real turbine ingestion or training.
- **Required Before Real Data Ingestion:**
  1. Download `LS94_database_REV260302.zip` from `https://doi.org/10.5281/zenodo.18932994`.
  2. Verify exact file format (CSV/DAT/ASCII), coordinate units (`m`/`cm`/`mm`), origin/orientation, completeness, SHA-256 checksum, and exact Zenodo license/attribution text.
  3. Extract verified airfoil contour coordinates into `datasets/geometries/` and confirm whether film-cooling hole cutouts are required for the intended 2D cross-section.

---

## 3. Geometry Preprocessing Validation & Hardening

Evaluated all 9 preprocessing criteria against [airfoil.py](file:///D:/AEROTWIN/scientific-ml/src/aerotwin/geometry/airfoil.py):

| Criterion | Status | Notes / Hardening Applied |
| :--- | :---: | :--- |
| 1. Empty geometry input | **Pass** | Empty `(0, 2)` raises `ValueError("Insufficient...")`; 1D `[]` raises `ValueError("shape (N, 2)")`. |
| 2. Missing / non-finite coordinates | **Pass** | `np.isfinite` filters `NaN`/`Inf` and records `invalid_removed`. |
| 3. Duplicate points | **Partial** | Consecutive duplicates removed and counted (`duplicates_removed`). Non-consecutive interior duplicates are not currently deduplicated (documented caveat). |
| 4. Invalid coordinate dimensions | **Pass** | Enforces `pts.ndim == 2 and pts.shape[1] == 2`. |
| 5. Unit handling | **Pass** | Supports `m`, `cm`, `mm` → `m`; rejects unsupported units with `ValueError`. |
| 6. Closure, provenance & degeneracy | **Hardened** | Enforces polygon closure. **Added guards:** validates `source_label ∈ {"real_experimental", "synthetic_demo", "published_cfd"}` and rejects zero-chord (`chord <= 1e-12`) or zero-net-area (`area <= 1e-15`) degenerate polygons. |
| 7. Self-intersection detection | **Pass (Caveat)** | Detects strictly crossing non-adjacent edges (`self_intersections >= 1`). Note: collinear overlapping segments are not flagged, and `sample_blade_domain()` does not yet block `self_intersections > 0`. |
| 8. Chord & dimensional metrics | **Pass** | Computes `chord_m`, `area_m2` (shoelace), `max_thickness_m` (50 `x`-stations via `np.interp`). |
| 9. Invalid / incomplete files | **Pass (Caveat)** | Missing file → `FileNotFoundError`; `< 6` valid rows → `ValueError`. Note: non-numeric lines are silently skipped as headers inside `load_airfoil_file`. |

---

## 4. Thermal Boundary-Condition Availability (`EXP-004`)

### 4.1 Parameter Provenance Classification

| Parameter | Current Value in `exp_004.yaml` | Classification |
| :--- | :--- | :--- |
| Airfoil geometry (`chord_m = 0.067 m`) | `synthetic_turbine_blade_demo` | **Synthetic demonstration value** |
| Real VKI `LS-94` geometry coordinates | Missing locally (`zenodo.18932994`) | **Not available** |
| `leading_edge` BC (`robin`) | `h = 1200 W/(m²·K)`, `T_inf = 1350 K` | **Synthetic demonstration value** |
| `suction_side` BC (`robin`) | `h = 800 W/(m²·K)`, `T_inf = 1250 K` | **Synthetic demonstration value** |
| `pressure_side` BC (`robin`) | `h = 700 W/(m²·K)`, `T_inf = 1200 K` | **Synthetic demonstration value** |
| `trailing_edge` BC (`robin`) | `h = 900 W/(m²·K)`, `T_inf = 1180 K` | **Synthetic demonstration value** |
| Temperature BC (`dirichlet`) / Heat-flux BC (`neumann`) | Supported by operator/schema; not populated for `LS-94` | **Not available** (operator ready) |
| Material density `rho` (Inconel 718) | `8190.0 kg/m³` (constant) | **Assumed** (nominal engineering constant; uncited in YAML) |
| Material specific heat `cp` (Inconel 718) | `435.0 J/(kg·K)` (constant) | **Assumed** (nominal room-temp constant; no `T` dependence) |
| Material thermal conductivity `k` (Inconel 718) | `11.4 W/(m·K)` (constant) | **Assumed** (nominal room-temp constant; no `T` dependence) |
| Initial temperature `T_0(x, y, t=0)` | Key absent from `exp_004.yaml` | **Not available** |
| Internal heat generation `Q` | Absent from `exp_004.yaml` | **Not available** (assumed `0` unless specified) |
| Spatially/temporally varying `h(s, t)`, `T_inf(s, t)` | Static piecewise-constant per zone only | **Not available** |

### 4.2 BC Validation Hardening Applied
Updated [boundary_conditions.py](file:///D:/AEROTWIN/scientific-ml/src/aerotwin/geometry/boundary_conditions.py) so `BoundaryConditionSpec.__post_init__` rejects:
- Non-finite values (`NaN`/`Inf`) for `temp_k`, `heat_flux_w_m2`, `h_w_m2_k`, and `t_inf_k`.
- Non-positive Kelvin temperatures (`temp_k <= 0`, `t_inf_k <= 0`).
- Unsupported `kind` values outside `dirichlet` / `neumann` / `robin`.

---

## 5. Geometry-Aware PINN (`EXP-004`) Readiness

- **Geometry & Sampling Compatibility:** `sample_blade_domain()` generates strictly interior collocation, IC, and zone-tagged surface BC points with outward unit normals.
- **Coordinate Normalization & Surface Residual:** `HeatPINN2D` accepts arbitrary bounding-box `NormalizationStats.from_domain(...)`, and `compute_surface_bc_residual()` differentiates through normalization buffers to evaluate Dirichlet, Neumann, and Robin normal-flux residuals in SI units.
- **Isolation from `EXP-001`–`EXP-003`:** Cleanly isolated (`experiment_id: "AEROTWIN-PINN-EXP-004"`, `checkpoint_namespace: "checkpoints/exp_004"`, separate config & module; zero impact on existing checkpoints).
- **Training Gate:** `training_ready: false` — **training was NOT started**.
- **Gaps Before Training Can Begin:**
  1. Missing real VKI `LS-94` geometry files and experimental boundary-condition tables.
  2. Missing initial temperature field `T_0` and temperature-dependent alloy properties (`k(T)`, `cp(T)`).
  3. No geometry-aware training loop (`exp_004.py`) or spatially/temporally varying BC loader (`h(s, t)`, `T_inf(s, t)`).
  4. No unstructured-mesh FEM/FVM numerical reference solver for blade-domain validation.

---

## 6. Frontend & API Metadata Compatibility

- **Backend ([main.py](file:///D:/AEROTWIN/backend/app/main.py)):** `GET /geometries` reads `D:\AEROTWIN\datasets\geometries\*_metadata.json` and preserves `name`, `source_label`, `source_citation`, `chord_m`, `metadata`, etc. verbatim. Direct handler check returned `{'count': 0, 'geometries': []}` (no geometries currently exported to disk).
- **Frontend ([DigitalTwinStudioPage.tsx](file:///D:/AEROTWIN/frontend/src/pages/DigitalTwinStudioPage.tsx), [client.ts](file:///D:/AEROTWIN/frontend/src/api/client.ts)):**
  - Distinguishes `source_label === 'real_experimental'` (`Real Experimental`) from all other values (`Synthetic / Benchmark`).
  - Minor metadata gaps (no redesign performed): `aeroApi.listGeometries()` types `geometries: unknown[]`, and the Studio panel does not yet render `source_citation`, `original_units`, `self_intersections`, or `EXP-004` `training_ready: false` / missing thermal-data status.
  - Note: `frontend/src/services/demoData.ts` contains demo labels `'geom-ls94-2d'` (`'VKI LS-94 Midspan 2D Slice (Demo)'`) and `'ds-ls94-demo'`; these are labeled `(Demo)` and do **not** represent downloaded Zenodo data.

---

## 7. Files Modified or Created

- Modified: [airfoil.py](file:///D:/AEROTWIN/scientific-ml/src/aerotwin/geometry/airfoil.py) (`_VALID_SOURCE_LABELS`, zero-chord and zero-area degeneracy guards)
- Modified: [boundary_conditions.py](file:///D:/AEROTWIN/scientific-ml/src/aerotwin/geometry/boundary_conditions.py) (`math.isfinite`, positive Kelvin, and unsupported `kind` guards)
- Modified: [test_geometry_and_blade_pinn.py](file:///D:/AEROTWIN/tests/unit/test_geometry_and_blade_pinn.py) (added 5 regression tests covering empty/invalid dims/units/`source_label`, `cm→m`, non-finite/degenerate/missing/short files, self-intersecting bowtie detection, BC missing/non-finite/non-positive Kelvin checks, and `EXP-004` config readiness & isolation)
- Created: [DAY_31_REAL_GEOMETRY_READINESS_REPORT.md](file:///D:/AEROTWIN/docs/DAY_31_REAL_GEOMETRY_READINESS_REPORT.md)

---

## 8. Tests Executed & Exact Results

| Command | Result |
| :--- | :--- |
| `python -m pytest tests/unit/test_geometry_and_blade_pinn.py -v` (with `PYTHONPATH=D:\AEROTWIN\scientific-ml\src`) | **`9 passed in 13.21s`** |
| `python -m pytest tests/unit -v` (full unit suite after final edit) | **`33 passed, 0 failed, 1 skipped (CUDA) in 19.68s`** |
| Direct `GET /geometries` handler check | `{'count': 0, 'geometries': []}` |
| Local `LS-94` / `datasets/` check | `datasets: False`, `datasets/geometries: False`, 0 matching files |

*(During the first full unit run, the initial symmetric bowtie fixture cancelled to zero signed shoelace area and was caught by the new `area <= 1e-15` guard; updated the fixture to an asymmetric crossing bowtie so it specifically verifies `self_intersections >= 1`.)*

---

## 9. Remaining Scientific Limitations & Blockers Before Real Turbine Training

1. **Missing Real Geometry Dataset (Blocker):** `LS94_database_REV260302.zip` (`10.5281/zenodo.18932994`) is not downloaded; license, format, units, and coordinates must be verified upon download.
2. **Missing Real Thermal BCs & IC (Blocker):** No measured/published `h(s, t)`, `T_inf(s, t)`, `q''`, or initial temperature `T_0` exist in `exp_004.yaml`.
3. **Missing Reference Solver & Trainer (Blocker):** No unstructured-mesh FEM/FVM solver or `EXP-004` training script exists yet; `aerotwin.experiments` (`exp_001`–`003`) source files also remain absent from Git history (documented in Day 4).
4. **Simplified Material & Geometry Model:** Scalar constant Inconel 718 properties (no `T`-dependence), no film-cooling hole geometry, no conjugate fluid-solid coupling, no non-consecutive duplicate check, and `load_airfoil_file` skips malformed non-numeric lines silently.
5. **No `datasets/geometries/` Export on Disk:** Even `synthetic_turbine_blade_demo_processed.json` is absent locally, so `GET /geometries` currently returns `0` items.
