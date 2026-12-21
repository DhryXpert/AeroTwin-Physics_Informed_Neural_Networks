# AeroTwin — Phase 11 Validation & Hardening Report

> **Branch:** `SAHIL`  
> **Scope:** Focused scientific, reproducibility, backend, and frontend QA pass.  
> **Data Distinction:** All validated experiments (`EXP-001`, `EXP-002`, `EXP-003`) use **synthetic manufactured-solution data** for 2D transient heat conduction on a square domain—not real experimental turbine blade data.

---

## 1. Scientific Validation Evidence (`scripts/validate_phase11.py`)

Executed locally on CPU (`torch 2.11.0+cpu`, zero retraining):

### 1.1 Manufactured Analytical Solution
- `max_analytical_pde_residual`: `0.125 W/m³` (float32 rounding vs. $\sim 10^6\text{ W/m}^3$ term scale)
- `max_bc_error_k`: `0.0 K`
- `ic_center_peak_error_k`: `0.0 K`

### 1.2 Autograd vs. Central Finite-Difference Derivatives (`float64`)
Verified `HeatPINN2D` affine input/output normalization chain-rule scaling at `(x=0.04, y=0.06, t=3.5)`:

| Derivative | Relative Error (Autograd vs. FD) |
| :--- | :---: |
| $\partial T / \partial x$ | `3.96e-9` |
| $\partial T / \partial y$ | `1.06e-8` |
| $\partial T / \partial t$ | `5.39e-10` |
| $\partial^2 T / \partial x^2$ | `1.10e-7` |
| $\partial^2 T / \partial y^2$ | `3.44e-7` |

### 1.3 Explicit 2D FDM Stability Check
- Unstable `dt = 1.0 s` (`CFL = 9.0 > 0.50`) correctly rejected (`fdm_unstable_dt_rejected: true`).

---

## 2. Experiment Reproducibility Findings

| Experiment | Checkpoint | Epoch | Saved Metric | Reproduced Metric | Delta |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `AEROTWIN-PINN-EXP-001` | `AEROTWIN-PINN-EXP-001_best.pt` | `2000` | RMSE `0.642921 K` | RMSE `0.642921 K` | `0.000000 K` |
| `AEROTWIN-PINN-EXP-002` | `AEROTWIN-PINN-EXP-002_best.pt` | `2001` | RMSE `0.247479 K` | RMSE `0.247479 K` | `0.000000 K` |
| `EXP-003` (`noise_free_guess_8`) | `...noise_free_guess_8_best.pt` | `2001` | $\hat{k}=4.9924$, RMSE `0.11773 K` | $\hat{k}=4.9924$, RMSE `0.11779 K` | $\Delta\hat{k}=0.0000$ |
| `EXP-003` (`low_noise_guess_8`) | `...low_noise_guess_8_best.pt` | `2001` | $\hat{k}=4.9927$, RMSE `0.19543 K` | $\hat{k}=4.9927$, RMSE `0.19539 K` | $\Delta\hat{k}=0.0000$ |
| `EXP-003` (`noise_free_guess_2_5`) | `...noise_free_guess_2_5_best.pt` | `2001` | $\hat{k}=5.0062$, RMSE `0.12324 K` | $\hat{k}=5.0062$, RMSE `0.12335 K` | $\Delta\hat{k}=0.0000$ |

*(Tiny `~0.00005 K` differences on `EXP-003` validation RMSE come solely from 4-decimal rounding in `sensor_dataset.csv` coordinates.)*

---

## 3. Issues Discovered & Fixed in Phase 11

1. **`GET /model/info` Error Handling ([backend/app/main.py](file:///D:/AEROTWIN/backend/app/main.py)):** `_resolve_model()` previously did not catch `ValueError` or `RuntimeError` raised when loading an incompatible/corrupted checkpoint. Added clean HTTP `422` / `503` responses.
2. **Digital Twin Studio Experiment Switch & Scale Guard ([DigitalTwinStudioPage.tsx](file:///D:/AEROTWIN/frontend/src/pages/DigitalTwinStudioPage.tsx)):** Switching experiments in the dropdown now re-fetches `/model/info` to sync `maxTimeSec`, and invalid temperature color scale bounds (`scaleMinK >= scaleMaxK`) display an inline validation warning.
3. **Reusable Lightweight Validation Script ([scripts/validate_phase11.py](file:///D:/AEROTWIN/scripts/validate_phase11.py)):** Added repeatable zero-retraining scientific and checkpoint QA script.

---

## 4. Verification Status Matrix

| Component | Status |
| :--- | :--- |
| 2D heat PDE, analytical solution, autograd scaling, FDM stability | **Implemented · Tested · Scientifically Validated** |
| `EXP-001`, `EXP-002`, `EXP-003` checkpoint reproducibility | **Implemented · Tested · Scientifically Validated** (synthetic 2D) |
| Backend checkpoint safety & schema validation (`PINNModelService`) | **Implemented · Tested** (`incompatible_ckpt_handled_gracefully: true`) |
| Frontend TypeScript check & Studio controls | **Implemented · Tested** (`tsc --noEmit` 0 errors) |
| Live HTTP/Uvicorn + Chrome WebGL E2E walkthrough | **Pending** (requires interactive browser / non-sandboxed port) |
| Google Colab T4 GPU & Mode A Drive Mount runs | **Pending** (requires user Colab session) |
| Real experimental turbine blade dataset validation | **Pending** (future milestone: VKI `LS-94`) |

---

## 5. Exact Verification Commands

```powershell
# Lightweight scientific & reproducibility check (no retraining)
$env:DDE_BACKEND="pytorch"
python D:\AEROTWIN\scripts\validate_phase11.py

# Frontend TypeScript check
cd D:\AEROTWIN\frontend
npm run lint

# Git hygiene check
cd D:\AEROTWIN
git status --short
git diff --check
```
