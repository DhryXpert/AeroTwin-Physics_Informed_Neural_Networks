# AeroTwin — Final Unified Validation & Benchmark Report

> **Branch:** `SAHIL`  
> **Hardware Verified:** Local CPU (`torch 2.11.0+cpu`, Python `3.10.0`)  
> **Data Scope:** All executed benchmarks use **synthetic manufactured-solution data** for 2D transient heat conduction on a square domain. Real experimental turbine validation (`VKI LS-94`) is **pending**.

---

## 1. Unified Scientific Benchmark Matrix

### 1.1 Forward Heat Conduction (`[0, 0.1]² m × [0, 10] s`, $\rho=1000, c_p=100, k=5.0$)
Evaluated on unseen $41 \times 41$ spatial points across $t \in \{2.0, 5.0, 8.0, 10.0\}\text{ s}$:

| Model / Method | MAE (K) | RMSE (K) | Relative $L_2$ | Max Abs Error (K) | Mean \|PDE Residual\| | IC / BC MAE (K) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Analytical Solution** | `0.0` (ref) | `0.0` (ref) | `0.0` (ref) | `0.0` (ref) | `0.125 W/m³` (f32 round) | `0.0` / `0.0` |
| **Explicit 2D FDM ($31 \times 31$)** | `0.0592` | `0.0756` | `0.000118` | `0.1563` | — (CFL `0.2123 <= 0.25`) | — |
| **`AEROTWIN-PINN-EXP-001` (Baseline)** | `0.4435` | `0.6429` | `0.000963` | `6.8489` | `42,732.7` | `0.6107` / `1.2987` |
| **`AEROTWIN-PINN-EXP-002` (Optimized)** | `0.1719` | `0.2475` | `0.000371` | `1.8646` | `10,590.9` | `0.2439` / `0.5546` |

### 1.2 Inverse Conductivity Discovery (`EXP-003`, true $k = 5.0\text{ W/(m}\cdot\text{K)}$ hidden)
Evaluated on `50` held-out validation sensors (`100` training sensors):

| Case ID | Noise $\sigma$ | Init $k$ | Estimated $\hat{k}$ | Rel. $k$ Error | Held-Out RMSE (K) | Held-Out Rel. $L_2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `noise_free_guess_8` | `0.0 K` | `8.0` | `4.9924` | `0.152%` | `0.1177` | `0.000166` |
| `low_noise_guess_8` | `1.5 K` | `8.0` | `4.9927` | `0.146%` | `0.1954` | `0.000276` |
| `noise_free_guess_2_5` | `0.0 K` | `2.5` | `5.0062` | `0.123%` | `0.1232` | `0.000174` |

### 1.3 Geometry-Aware Turbine Blade Pipeline (`EXP-004`, Scaffolding)
- **Status:** Implemented & unit-tested on `synthetic_turbine_blade_demo` (`99` points, `chord = 0.067 m`, `0` self-intersections, `is_real_ls94: false`). Training **not started** pending real VKI `LS-94` archive (`10.5281/zenodo.18932994`) and unstructured-mesh reference solver.

---

## 2. Backend Inference Benchmarks & Contract Checks (`backend/app/main.py`)

Verified directly against FastAPI route handlers and `AEROTWIN-PINN-EXP-002_best.pt`:
- Startup checkpoint load: **`138.47 ms`** (`device: cpu`, `model_loaded: true`)
- `GET /`, `GET /health`, `GET /experiments` (`5` models), `GET /geometries` (`synthetic_turbine_blade_demo`), `GET /model/info` → **OK**
- `POST /predict` `(0.05, 0.05, 5.0)` → **`783.0393 K`** (analytical `783.1494 K`, abs error `0.1101 K`)
- `POST /predict/grid` (`31×31`) → **`9.047 ms`**
- `POST /simulate` (`5×25×25`) → **`10.566 ms`**
- Error responses: `out_of_domain` → **`422`**, `missing_exp` → **`404`**, `corrupt_ckpt` → **`422`**

---

## 3. Automated Validation Summary

- `scripts/validate_phase11.py`: **PASSED** (autograd vs. FD `5.39e-10`–`3.44e-7`; exact `EXP-001`/`002`/`003` checkpoint reproducibility; unstable FDM rejected; corrupted checkpoint handled).
- `pytest` unit + notebook tests: **`12 passed, 1 skipped` (CUDA), `1 deselected` (`TestClient` Windows sandbox loopback)**.
- `frontend`: `npm run lint` (`tsc --noEmit`) and `npm run build` (`vite build`) verified.
