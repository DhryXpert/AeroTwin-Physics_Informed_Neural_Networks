# AeroTwin — Day 29 Live Frontend–Backend Integration Report

> **Date:** 29 December 2026  
> **Branch:** `SAHIL` (base commit `74c3938`)  
> **Hardware:** Local CPU (`torch 2.11.0+cpu`, Python `3.10.0`, Node `v24.7.0`)

---

## 1. Files Inspected & Modified

- **Inspected:**
  - `backend/app/services/model_service.py`
  - `frontend/src/api/client.ts`
  - `D:\AEROTWIN\artifacts\AeroTwin_Artifacts\experiments\` (and backup ZIP contents)
  - `D:\AEROTWIN\datasets\`
- **Modified:**
  - [model_service.py](file:///D:/AEROTWIN/backend/app/services/model_service.py) — Wrapped `torch.load(...)` inside `select_experiment()` in `try/except` raising `ValueError`, and added `not isinstance(ckpt, dict)` + `"model_state_dict"` validation so corrupted/unreadable `.pt` files return HTTP **`422`** instead of unhandled `_pickle.UnpicklingError` (`500`).
- **Local Artifact Recovery (gitignored, no code change):**
  - Restored 4 missing JSON metric files (`EXP-001/validation_metrics.json`, `EXP-002/comparison_metrics.json`, `EXP-002/validation_metrics.json`, `EXP-003/validation_metrics.json`) from `AEROTWIN-PINN-EXP-003_backup.zip` without overwriting any `.pt` checkpoints.
- **Created:** [DAY_29_LIVE_INTEGRATION_REPORT.md](file:///D:/AEROTWIN/docs/DAY_29_LIVE_INTEGRATION_REPORT.md)

---

## 2. API-to-Frontend Data Flow

`AEROTWIN-PINN-EXP-002_best.pt` + `validation_metrics.json` → `PINNModelService` (auto-ranks `full_field` models by lowest `relative_l2`) → FastAPI (`http://127.0.0.1:8000`) → `frontend/src/api/client.ts` (`VITE_API_BASE_URL ?? 'http://localhost:8000'`, 10s `AbortController` timeout) → `DigitalTwinStudioPage.tsx` (`POST /predict/grid`, `31×31`) → `TurbineViewer.tsx` (`sampleBilinear` vertex coloring, fixed `600–900 K` scale).

---

## 3. Verification Matrix (`PASS / FAIL / NOT VERIFIED`)

| Check | Category | Result | Evidence |
| :--- | :--- | :---: | :--- |
| `GET /`, `/health`, `/experiments`, `/geometries`, `/model/info` | Live HTTP (`uvicorn`) | **PASS** | All `200`; `active_experiment_id = AEROTWIN-PINN-EXP-002`; `5` experiments ranked; `/geometries` returned `[]` |
| `POST /predict` `(0.05, 0.05, 5.0)` | Live HTTP (`uvicorn`) | **PASS** | `200`, `783.0393 K` (`2.56 ms`) |
| `POST /predict/grid` (`31×31`, `t=5.0s`) | Live HTTP (`uvicorn`) | **PASS** | `200`, `t_min=598.66 K`, `t_max=783.04 K` (`179.49 ms` cold) |
| `POST /simulate` (`[0, 5, 10]`, `25×25`) | Live HTTP (`uvicorn`) | **PASS** | `200`, `3` frames (`526.03 ms`) |
| `test_missing_and_corrupted_checkpoints` (before fix) | Direct handler (`pytest`) | **FAIL** | `_pickle.UnpicklingError: invalid load key, 'n'` |
| `tests/unit` + notebook JSON test (after fix) | Direct handler / unit (`pytest`) | **PASS** | **`24 passed, 1 skipped (CUDA), 1 deselected (TestClient sandbox)`** in `17.21s` |
| `TestClient` suite (`test_export_bundle_and_fastapi_inference`) | `TestClient` | **NOT VERIFIED** | Deselected due to Windows sandbox loopback block |
| Frontend `npm run lint`, `npx tsc --noEmit`, `npm run build` | Automated build | **PASS** | `0` errors; `dist/assets/index-D2mbQqZe.js` (`24.84s`) |
| `/studio` live predictions, WebGL blade, fixed `600–900 K` scale | Live Chrome Browser | **PASS** | `LIVE PINN · AEROTWIN-PINN-EXP-002`, `Tmin 598.1 K`, `Tmax 846.3 K`, `Tmean 693.3 K` (`4.41 ms`) |
| Experiment switch (`EXP-002` → `EXP-001`), `Reset`, `Start`/`Pause` | Live Chrome Browser | **PASS** | All `~47` `POST /predict/grid` requests `200 OK`; `Reset` `t=0s` → `899.0 K`, `Pause` `t=1s` → `871.9 K` |
| Empty `/geometries` honest fallback | Live Chrome Browser | **PASS** | Displayed `procedural_demo` and `Synthetic / Benchmark` |
| Backend offline fallback banner | Live Chrome Browser | **NOT VERIFIED** | Not re-run in this Day 29 browser pass (previously verified in Day 1) |

---

## 4. Bugs Discovered & Fixes

1. **Corrupt Checkpoint Loading Crash (Confirmed & Fixed):** Commit `74c3938` lacked the `try/except` wrapper around `torch.load(...)` and the `model_state_dict` / `isinstance(ckpt, dict)` checks in [model_service.py](file:///D:/AEROTWIN/backend/app/services/model_service.py). Fixed and verified via `pytest`.
2. **Missing Local `validation_metrics.json` Files (Restored):** Only `*.pt` files existed under `artifacts/AeroTwin_Artifacts/experiments/`, causing `discover_experiments()` to fall back alphabetically to `EXP-001`. Restored the 4 JSON metric files from `AEROTWIN-PINN-EXP-003_backup.zip`; backend now auto-selects `AEROTWIN-PINN-EXP-002`.

---

## 5. Commands Executed

```powershell
$env:DDE_BACKEND="pytorch"
python -m pytest D:\AEROTWIN\tests\unit -v
python -m pytest D:\AEROTWIN\tests\unit D:\AEROTWIN\tests\integration\test_export_and_fastapi.py -k "not test_export_bundle_and_fastapi_inference" -v
Set-Location D:\AEROTWIN\frontend; npm run lint; npx tsc --noEmit; npm run build
git branch --show-current; git status --short; git diff --check
```

---

## 6. Remaining Limitations

- **Minor Browser Issues Observed (Pre-existing at `74c3938`):** `GET /favicon.ico [404]` and 1 DevTools `form field missing id/name` issue; React StrictMode duplicates initial dev mount fetches; sidebar footer still shows a static `DEMO` pill.
- **Empty `datasets/geometries/`:** `/geometries` returned `[]` in this workspace snapshot, so Studio fell back honestly to `procedural_demo`.
- **Scientific Scope:** Validated models remain synthetic 2D square-domain conduction benchmarks; real VKI `LS-94` turbine experimental validation is pending.
- **Environment:** CPU-only host (CUDA test skipped); `TestClient` not executed inside sandbox.
