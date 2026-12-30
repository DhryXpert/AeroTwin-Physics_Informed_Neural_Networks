# AeroTwin — Day 4 Scientific Reproducibility & Model Performance Audit

> **Date:** 30 December 2026  
> **Branch:** `SAHIL` (HEAD at `968f0ce test: verify AeroTwin live frontend backend integration`)  
> **Data Scope Distinction:** All validated experiments (`AEROTWIN-PINN-EXP-001`, `AEROTWIN-PINN-EXP-002`, `AEROTWIN-PINN-EXP-003`) are **synthetic 2D transient heat conduction benchmarks on a square domain** `[0, 0.10]² m × [0, 10.0] s`. No real experimental turbine blade dataset or VKI `LS-94` thermal measurement is claimed.  
> **Compute Provenance:** Local CPU only — `torch 2.11.0+cpu`, `cuda_available: false`, `cpu_threads: 8`. No GPU acceleration is claimed.

---

## 1. Scientific Implementation Inspected

- **Physics & FDM Baseline:** [heat_2d.py](file:///D:/AEROTWIN/scientific-ml/src/aerotwin/physics/heat_2d.py) (`MaterialProperties`, `Domain2D`, `analytical_heat_2d`, `check_fdm_stability`, `solve_fdm_2d_explicit`, `compute_error_metrics`)
- **PINN Model & PDE Residual:** [model.py](file:///D:/AEROTWIN/scientific-ml/src/aerotwin/pinn/model.py) (`NormalizationStats`, `HeatPINN2D`, `compute_pde_residual`)
- **Training & Checkpointing:** [trainer.py](file:///D:/AEROTWIN/scientific-ml/src/aerotwin/pinn/trainer.py) (`TrainingConfig`, `sample_training_points`, `train_pinn`, `save_checkpoint`, `load_checkpoint`, `resume_training`)
- **Experiment Configs:** [exp_001.yaml](file:///D:/AEROTWIN/scientific-ml/configs/exp_001.yaml), [exp_002.yaml](file:///D:/AEROTWIN/scientific-ml/configs/exp_002.yaml), [exp_003.yaml](file:///D:/AEROTWIN/scientific-ml/configs/exp_003.yaml)
- **Validation Script & Tests:** [validate_phase11.py](file:///D:/AEROTWIN/scripts/validate_phase11.py), [test_physics_and_pinn.py](file:///D:/AEROTWIN/tests/unit/test_physics_and_pinn.py), [test_storage.py](file:///D:/AEROTWIN/tests/unit/test_storage.py)
- **Pre-existing Working-Tree Change Preserved:** `M backend/app/services/model_service.py` (wraps `torch.load` in `try/except` raising `ValueError` and checks `isinstance(ckpt, dict)` / `"model_state_dict"`).
- **Local Artifacts Restored from Existing Backup (non-destructive, gitignored):** Extracted 9 missing non-binary metadata/CSV files from `artifacts/AeroTwin_Artifacts/experiments/AEROTWIN-PINN-EXP-003_backup.zip` (`config.json` and `training_history.csv` for `EXP-001`–`EXP-003`, `inverse_parameters.json`, `sensor_dataset.csv`, and `registry_index.json`). No `.pt` checkpoints or existing JSON files were overwritten.

---

## 2. Critical Reproducibility Bug Discovered & Fixes Applied

### 2.1 `.gitignore` Masked `scientific-ml/src/aerotwin/experiments/` (Fixed Guard + Validator Fallback)
- **Root Cause:** Line 25 of `.gitignore` contained `experiments/` without a leading slash, which ignored `scientific-ml/src/aerotwin/experiments/`. Consequently, `exp_001.py`, `exp_002.py`, `exp_003.py`, and `__init__.py` were never committed to Git and are absent from the working tree (only stale `__pycache__/*.pyc` bytecode remains from December 2026).
- **Observed Failure:** Running `python D:\AEROTWIN\scripts\validate_phase11.py` failed immediately with:
  ```text
  ImportError: cannot import name 'verify_manufactured_solution' from 'aerotwin.experiments' (unknown location)
  ```
- **Fixes Applied:**
  1. Added `!scientific-ml/src/aerotwin/experiments/` directly beneath `experiments/` in [.gitignore](file:///D:/AEROTWIN/.gitignore) so future commits cannot silently hide that source package. Verified via `git check-ignore`: `scientific-ml/src/aerotwin/experiments/exp_001.py` is no longer ignored, while `artifacts/AeroTwin_Artifacts/experiments/...` remains properly ignored by `artifacts/`.
  2. Updated [validate_phase11.py](file:///D:/AEROTWIN/scripts/validate_phase11.py) to use `verify_manufactured_solution` when `aerotwin.experiments` source exists, and otherwise perform the equivalent analytical PDE/IC/BC check directly via `aerotwin.physics.analytical_heat_2d` and `float64` PyTorch autograd while transparently emitting `"experiments_source_present": false`. Also detached tensors before scalar conversion in the autograd-vs-FD comparison to avoid PyTorch warnings.
  3. **Not Fabricated/Recreated:** Did not reconstruct `exp_001.py`–`exp_003.py` from `.pyc` bytecode; notebooks `02`–`06` still require those source files to be recovered/restored to execute from a clean checkout.

---

## 3. Existing Validation Coverage & Tests Added

### 3.1 Existing Coverage Before Day 4
- `test_analytical_boundary_and_initial_conditions` — checks IC peak (`900 K`) and Dirichlet BCs (`600 K`).
- `test_fdm_stability_and_accuracy_vs_analytical` — checks CFL stability and `relative_l2 < 0.01` for `31×16` FDM.
- `test_pinn_normalization_and_pde_residual_cpu` — checks output shapes and finiteness only.
- `test_pinn_cuda_execution` — skipped when CUDA is unavailable.
- `test_checkpoint_save_load_and_resume_training` — checks epoch count and resumed history length.

### 3.2 Five Regression Tests Added in [test_physics_and_pinn.py](file:///D:/AEROTWIN/tests/unit/test_physics_and_pinn.py)
1. `test_analytical_solution_satisfies_pde_float64` — asserts `max |rho*cp*dT/dt - k*(d2T/dx2 + d2T/dy2)| < 1e-6 W/m³` in `float64`.
2. `test_fdm_stability_guard_and_invalid_parameters` — rejects unstable `dt = 1.0 s` (`CFL > 0.5`), out-of-range `cfl_safety` (`0.0`, `1.2`), non-positive `rho`/`cp`/`k`, and unsupported PINN activations.
3. `test_pinn_autograd_matches_central_finite_differences` — asserts `float64` relative error `< 1e-5` between `compute_pde_residual` derivatives and central finite differences across `dT_dx`, `dT_dy`, `dT_dt`, `d2T_dx2`, `d2T_dy2`.
4. `test_checkpoint_prediction_reproducibility` — saves and reloads a `HeatPINN2D` checkpoint and asserts `torch.equal` predictions on fixed CPU inputs.
5. `test_inverse_conductivity_positivity_and_validation` — rejects `inverse_k_init <= 0`, asserts `inferred_k > 0` even when `raw_k = -50.0`, and verifies finite non-zero gradient reaches `raw_k` from the PDE residual.

---

## 4. Analytical, FDM, Forward & Inverse Scientific Audit Results

### 4.1 Analytical Manufactured Solution & Material Parameters
- Domain: `[0, 0.10]² m × [0, 10.0] s`; `rho = 1000.0 kg/m³`, `cp = 100.0 J/(kg·K)`, `k = 5.0 W/(m·K)` → `alpha = 5.0e-5 m²/s`.
- `T_inf = 600.0 K`, `A = 300.0 K`, `Q = 0.0 W/m³`.
- `ic_peak_err_k`: `0.0 K`; `max_bc_err_k` (across `t ∈ {0, 2, 5, 8, 10} s`): `0.0 K`.
- PDE residual (`25×25` interior grid at `t = 3.5 s`):
  - `float32`: `max = 0.375 W/m³`, `mean = 0.0486 W/m³` (rounding relative to `~10⁵–10⁶ W/m³` term scale)
  - `float64`: `max = 6.985e-10 W/m³`, `mean = 1.068e-10 W/m³`
- `validate_phase11.py` (`15×15` interior diagonal in `float64`): `max_analytical_pde_residual = 6.985e-10 W/m³`.

### 4.2 Explicit 2D FDM Baseline (`31×31`, `cfl_safety = 0.85`, `t = 10.0 s`)
- `dx = 0.003333 m`, `dt = 0.047170 s`, `nt = 213`, `alpha*dt/dx² = 0.212264 <= 0.25`, `cfl_sum = 0.424528 <= 0.50`.
- `MAE = 0.059211 K`, `RMSE = 0.075622 K`, `Relative L2 = 0.00011756`, `Max Abs Err = 0.156285 K` (matches saved `validation_metrics.json` exactly).
- Unstable configuration guard: `dt = 1.0 s` (`CFL = 9.0`) → `fdm_unstable_dt_rejected: true`.

### 4.3 `HeatPINN2D` Autograd vs. Central Finite Differences (`float64`)
| Derivative | Relative Error |
| :--- | :---: |
| `dT_dx` | `3.964e-09` |
| `dT_dy` | `1.063e-08` |
| `dT_dt` | `5.388e-10` |
| `d2T_dx2` | `1.100e-07` |
| `d2T_dy2` | `3.437e-07` |

### 4.4 Config Parity & Forward Checkpoint Reproducibility (`EXP-001` & `EXP-002`)
- **YAML vs. Saved `config.json`:** `EXP-001`: exact match (`True`); `EXP-002`: exact match (`True`); `EXP-003`: exact match (`True`).
- **Architecture & Normalization (both `EXP-001` and `EXP-002`):** `5 × 64 tanh`, `inverse_enabled: false`, `x,y ∈ [0, 0.1]`, `t ∈ [0, 10]`, `temp_mean_k = 705.0`, `temp_std_k = 150.0`.
- **Held-out Evaluation (`41×41` grid, `t ∈ {2, 5, 8, 10} s`; BC MAE evaluated at `t = 10.0 s`):**

| Metric | `EXP-001` Saved | `EXP-001` Repro | `EXP-002` Saved | `EXP-002` Repro | Delta |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Checkpoint (Epoch) | `..._best.pt` (2000) | `..._best.pt` (2000) | `..._best.pt` (2001) | `..._best.pt` (2001) | — |
| MAE (K) | `0.443476` | `0.443476` | `0.171873` | `0.171873` | `0.000000` |
| RMSE (K) | `0.642921` | `0.642921` | `0.247479` | `0.247479` | `<= 1.2e-7` |
| Relative L2 | `0.00096295` | `0.00096295` | `0.00037067` | `0.00037067` | `0.00000000` |
| Max Abs Err (K) | `6.848938` | `6.848938` | `1.864624` | `1.864624` | `0.000000` |
| Mean Abs PDE Res (W/m³) | `42732.73` | `42732.73` | `10590.94` | `10590.94` | `0.00` |
| IC Violation MAE (K) | `0.610726` | `0.610725` | `0.243902` | `0.243901` | `0.000001` |
| BC Violation MAE @ `t=10s` (K) | `1.298721` | `1.298721` | `0.554555` | `0.554555` | `0.000000` |

- **Training History Convergence:**
  - `EXP-001` (`2000` rows, `94.962 s`): total loss `11.1140 → 0.002867` (`pde=0.002041`, `ic=2.10e-5`, `bc=5.91e-5`, `data=5.14e-6`).
  - `EXP-002` (`2001` rows incl. L-BFGS, `86.093 s`): total loss `9.6704 → 0.000596` (`pde=9.33e-5`, `ic=2.83e-6`, `bc=9.77e-6`, `data=7.33e-7`).
  - Note: An initial audit check averaged BC MAE across all 4 times (`1.025069 K` / `0.413765 K`), whereas `_evaluate_model_heldout` measures BC MAE on `t = 10.0 s` edges (`last_fields`); re-measuring at `t = 10.0 s` matched saved metrics to 6 decimals.

### 4.5 Inverse Conductivity Discovery (`EXP-003`, True Synthetic `k = 5.0 W/(m·K)`)
- **Sensor Dataset Audit (`sensor_dataset.csv`):**
  - Columns: `sensor_id, split, x_m, y_m, time_sec, true_temp_k, observed_temp_k, noise_std_k`.
  - Split: `100` `train`, `50` `val`, `0` exact `(x_m, y_m, time_sec)` overlap.
  - Noise check: `sensor_dataset.csv` contains only the noise-free primary dataset (`obs - true std = 0.0 K`). No separate CSV was archived for the `low_noise_guess_8` (`noise_std_k = 1.5 K`) noisy training observations.
- **Training History (`EXP-003` primary run, `2001` rows, `115.945 s`):** total loss `10.4477 → 0.000885`; `estimated_k: 8.000001 → 4.992383 W/(m·K)`.
- **Checkpoint Reproducibility:**

| Case ID | `k_init` | Noise σ (K) | Saved `k̂` | Repro `k̂` | `k̂ > 0` | Rel `k` Err (%) | Saved Val RMSE (K) | Repro Val RMSE (K) | Δ RMSE (K) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `noise_free_guess_8` | `8.0` | `0.0` | `4.9924` | `4.992383` | `true` | `0.1523%` | `0.117734` | `0.117786` | `0.000052` |
| `low_noise_guess_8` | `8.0` | `1.5` | `4.9927` | `4.992680` | `true` | `0.1464%` | `0.195429` | `0.195388` | `0.000041` |
| `noise_free_guess_2_5` | `2.5` | `0.0` | `5.0062` | `5.006170` | `true` | `0.1234%` | `0.123242` | `0.123345` | `0.000103` |

*(Small `~0.00004–0.00010 K` val RMSE deltas arise from rounding coordinates to 6 decimals and temperatures to 4 decimals in `sensor_dataset.csv`. All three checkpoints are synthetic 2D inverse benchmarks, not experimental turbine conductivity measurements.)*

- **Incompatible Checkpoint Handling:** `incompatible_ckpt_handled_gracefully: true`.

---

## 5. Fresh CPU Inference Performance Audit

Measured directly in this session via `PINNModelService` on `AEROTWIN-PINN-EXP-002_best.pt` (`torch 2.11.0+cpu`, `cuda_available: false`, `device: cpu`, `cpu_threads: 8`):

| Workload | Runs | Min (ms) | Median (ms) | Mean (ms) | Max (ms) | Payload (KB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Model load (cold) | 1 | — | `77.817` | `77.817` | — | — |
| Single-point `predict()` (cold) | 1 | — | `28.131` | `28.131` | — | `0.142` |
| Single-point `predict()` (warm) | 20 | `0.437` | `0.512` | `0.547` | `1.017` | `0.142` |
| Batch `100` pts `predict()` | 10 | `0.701` | `1.200` | `2.441` | `8.134` | `1.923` |
| `predict_grid(31, 31, t=5.0)` | 10 | `1.440` | `1.860` | `2.113` | `3.630` | `18.887` |
| `simulate([0, 2.5, 5, 7.5, 10], 25, 25)` | 10 | `7.002` | `7.678` | `8.202` | `10.581` | `57.240` |

*(Direct Python service latency excluding HTTP/JSON transport serialization overhead.)*

---

## 6. Exact Commands Executed & Results

```powershell
# 1. Fresh Day 4 read-only audit & performance benchmark (scratch scripts)
$env:DDE_BACKEND="pytorch"; python C:\Users\sahiltadavi\.gemini\antigravity\brain\1f41c58a-d0de-4c4e-a7f0-b3d74fa7fbd3\scratch\day4_audit.py
$env:DDE_BACKEND="pytorch"; python C:\Users\sahiltadavi\.gemini\antigravity\brain\1f41c58a-d0de-4c4e-a7f0-b3d74fa7fbd3\scratch\day4_perf.py

# 2. Updated Phase 11 scientific validation script (exit 0)
$env:DDE_BACKEND="pytorch"; python D:\AEROTWIN\scripts\validate_phase11.py

# 3. Unit & notebook integration tests (29 passed, 1 skipped [CUDA], 1 deselected [TestClient sandbox])
$env:DDE_BACKEND="pytorch"; python -m pytest D:\AEROTWIN\tests\unit D:\AEROTWIN\tests\integration\test_export_and_fastapi.py -k "not test_export_bundle_and_fastapi_inference" -v
```

---

## 7. Scientific Assumptions, Limitations & Remaining Validation Needs

1. **Missing `aerotwin.experiments` Source Files:** `exp_001.py`, `exp_002.py`, `exp_003.py`, and `__init__.py` remain absent from Git history due to the prior `.gitignore` pattern; `.gitignore` is now patched, but those files must be restored from original source to re-run notebooks `02`–`06` cleanly.
2. **Synthetic 2D Scope Only:** All validated experiments solve constant-property 2D transient conduction (`Q = 0`, homogeneous Dirichlet BCs) on a square plate. No real turbine blade geometry, conjugate heat transfer, Navier–Stokes coupling, or VKI `LS-94` experimental thermal validation has been performed.
3. **Sobol Non-Power-of-2 Warning:** `n_collocation = 2000` in `exp_002.yaml` / `exp_003.yaml` triggers SciPy's `UserWarning: "The balance properties of Sobol' points require n to be a power of 2."` Preserved unchanged to avoid breaking config parity with existing checkpoints; consider `2048` in future experiments.
4. **Noisy Inverse Dataset Not Archived Separately:** Only the noise-free `sensor_dataset.csv` is stored in `EXP-003_backup.zip`; the `low_noise_guess_8` (`σ = 1.5 K`) case reproduces from its `.pt` checkpoint, but its noisy training observations are not separately saved as CSV.
5. **CPU-Only Verification & TestClient Deselection:** No CUDA GPU was available (`test_pinn_cuda_execution` skipped), and `test_export_bundle_and_fastapi_inference` (`TestClient`) remains deselected inside the Windows sandbox due to loopback socket restrictions.
6. **Residual Scale Note:** Reported `mean_abs_pde_residual` (`~10⁴ W/m³` in `EXP-002`) is in dimensional SI units (`rho * cp * dT/dt`), where individual flux terms are `~10⁵–10⁶ W/m³`, corresponding to a normalized PDE loss of `9.33e-5`.
