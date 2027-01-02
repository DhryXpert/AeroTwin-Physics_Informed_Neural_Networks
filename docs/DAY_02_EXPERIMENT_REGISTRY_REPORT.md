# AeroTwin — Day 7 Experiment Management & Model Registry Reliability Report

> **Date:** 2 January 2027  
> **Branch:** `SAHIL` (HEAD at `2a306bf docs: finalize AeroTwin release readiness audit`)  
> **Scope:** Incremental audit and hardening of experiment metadata, checkpoint integrity, registry discovery, and model-switching isolation. No retraining performed; no database or external tracker added.

---

## 1. Existing Experiment Management Architecture

- **Artifact Registry (`scientific-ml`):** [artifact_registry.py](file:///D:/AEROTWIN/scientific-ml/src/aerotwin/storage/artifact_registry.py) maintains `experiments/registry_index.json` with SHA-256 checksums, byte sizes, and UTC `created_at` timestamps per artifact.
- **Export Bundle (`scientific-ml`):** [fastapi_loader.py](file:///D:/AEROTWIN/scientific-ml/src/aerotwin/inference/fastapi_loader.py) (`export_model_bundle`, `AeroTwinInferenceEngine`) exports 7 JSON/PT files including `torch_version` and `exported_at`, and loads weights with `weights_only=True`.
- **Backend Discovery & Serving (`backend`):** [model_service.py](file:///D:/AEROTWIN/backend/app/services/model_service.py) (`PINNModelService`) discovers checkpoints under `checkpoints/{best,latest}/*.pt` (and self-contained `experiments/<id>/model_checkpoint.pt` when no sub-cases exist), pairs them with `experiments/<base_id>/validation_metrics.json`, ranks validated `full_field` models by lowest `relative_l2`, and caches loaded models per `experiment_id`.
- **Experiment Configs:** `scientific-ml/configs/exp_001.yaml`–`exp_004.yaml`.

---

## 2. Experiment Metadata Audit (`EXP-001` – `EXP-004`)

| Field | `EXP-001` | `EXP-002` | `EXP-003` (3 sub-cases) | `EXP-004` |
| :--- | :---: | :---: | :---: | :---: |
| Experiment ID | `AEROTWIN-PINN-EXP-001` | `AEROTWIN-PINN-EXP-002` | `...EXP-003_{noise_free_guess_8,low_noise_guess_8,noise_free_guess_2_5}` | `AEROTWIN-PINN-EXP-004` |
| Purpose | Baseline forward 2D heat | Optimized forward 2D heat | Inverse `k` estimation (synthetic) | Geometry-aware blade (scaffolding) |
| Config YAML & `config.json` | Both present (exact match) | Both present (exact match) | Both present (exact match) | YAML only (`training_ready: false`) |
| Architecture | `5×64 tanh`, `inv=False` | `5×64 tanh`, `inv=False` | `5×64 tanh`, `inv=True` | `5×64 tanh` (planned) |
| Normalization | `[0,0.1]²×[0,10]`, `705±150 K` | `[0,0.1]²×[0,10]`, `705±150 K` | `[0,0.1]²×[0,10]`, `705±150 K` | Not trained |
| Physics & Units | `ρ=1000, cp=100, k=5.0` (SI) | `ρ=1000, cp=100, k=5.0` (SI) | `ρ=1000, cp=100, k_init ∈ {8.0, 2.5}` (SI) | Assumed Inconel 718; `T_0` missing |
| Training Status | Trained (`ep 2000`) | Trained (`ep 2001` incl. L-BFGS) | Trained (`ep 2001` each) | **Not trained** (`0` artifacts) |
| Checkpoint (`best` / `latest`) | `471,863` / `471,979 B` | `471,991` / `472,107 B` | `502,439–502,813 B` (all 6 present) | **None** |
| Validation Metrics | Present (`t=10s` `Rel L2 0.001386`) | Present (4-time `Rel L2 0.000371`) | Present (`sparse_sensors` held-out) | None |
| Data Provenance | Synthetic 2D manufactured | Synthetic 2D manufactured | Synthetic 2D sensors | `synthetic_demo` (`LS-94` missing) |
| Device Recorded | `cpu` (`validation_metrics.json`) | Not recorded inside `.pt`/JSON | Not recorded inside `.pt`/JSON | N/A |
| Timestamp (UTC) | `2026-12-15T12:52:10+00:00` (index) | `2026-12-15T12:54:48+00:00` (index) | `2026-12-17T14:42–14:45+00:00` (index) | N/A |
| `torch_version` in `.pt` | **Not stored** (`False`) | **Not stored** (`False`) | **Not stored** (`False`) | N/A |

*(No missing metadata was invented. Note: `EXP-001/validation_metrics.json` evaluates at `t=10.0 s` [`RMSE 0.8918 K`], whereas `EXP-002/comparison_metrics.json` evaluates `EXP-001` on the unified 4-time grid [`RMSE 0.642921 K`].)*

---

## 3. Checkpoint Integrity & SHA-256 Registry Audit

- **All 10 training checkpoints (`5 best` + `5 latest`)** loaded cleanly on CPU with matching embedded `experiment_id`, valid `model_config`, `normalization`, `physics_params`, `optimizer_state_dict`, `scheduler_state_dict`, `history`, and `seed=42`.
- **`EXP-004` Isolation:** `0` checkpoint/artifact files match `*EXP-004*` or `*exp_004*`; `EXP-004` is never reported as trained.
- **`registry_index.json` SHA-256 Check:**
  - `EXP-001`: `5/5` present non-PNG artifacts valid (`5` `.png` plots unextracted from backup ZIP)
  - `EXP-002`: `6/6` present non-PNG artifacts valid (`3` `.png` plots unextracted)
  - `EXP-003`: `5/5` present non-PNG artifacts valid (`3` `.png` plots unextracted)
  - `EXP-003_low_noise_guess_8`, `EXP-003_noise_free_guess_2_5`, `EXP-003_noise_free_guess_8`: `2/2` each (`100%` valid)
  - **Total:** `22/22` present artifacts passed SHA-256 integrity; `0` corrupted/mismatched files.

---

## 4. Minimal Registry & Safety Improvements ([model_service.py](file:///D:/AEROTWIN/backend/app/services/model_service.py))

1. **Checkpoint Identity Mismatch Guard:** `select_experiment()` now raises `ValueError` (HTTP `422`) when a checkpoint's embedded `experiment_id` does not match the requested `experiment_id`, preventing silent model swaps.
2. **Architecture & `state_dict` Compatibility Guard:** Validates `model_config` is a `dict` with strictly positive integer `hidden_layers` and `neurons_per_layer`, and wraps `HeatPINN2D(...)` + `load_state_dict(...)` in `try/except` raising `ValueError` (HTTP `422`) instead of unhandled `KeyError`/`RuntimeError` (`500`).
3. **Additive Registry Metadata (`discover_experiments()`):** Added helper `_resolve_base_and_case()` and exposed honest, backwards-compatible fields per entry: `checkpoint_tier` (`"best"` | `"latest"` | `"experiment_local"`), `checkpoint_exists`, `checkpoint_status`, `model_available`, `has_config`, `supported_input_dim: 3`, and `supported_output_dim: 1`. Existing ranking behavior is unchanged.

---

## 5. Reproducibility & Switching Isolation Verification

Verified live switching across real checkpoints on `[0.05, 0.05, 5.0]`:
- `AEROTWIN-PINN-EXP-002` (before): `783.039306640625 K`
- `AEROTWIN-PINN-EXP-001`: `783.1782836914062 K`
- `AEROTWIN-PINN-EXP-003_noise_free_guess_8`: `783.2313232421875 K` (`inferred_k = 4.9924`)
- `AEROTWIN-PINN-EXP-002` (after): `783.039306640625 K` (`exact_match: True`, `distinct_models: True`)

Tracing `Config → Checkpoint → Backend Load → Prediction → Validation Metrics` confirmed end-to-end via `validate_phase11.py` (`exit 0`).

---

## 6. Files Inspected, Modified & Created

- **Inspected:** [model_service.py](file:///D:/AEROTWIN/backend/app/services/model_service.py), [artifact_registry.py](file:///D:/AEROTWIN/scientific-ml/src/aerotwin/storage/artifact_registry.py), [fastapi_loader.py](file:///D:/AEROTWIN/scientific-ml/src/aerotwin/inference/fastapi_loader.py), [test_backend_api_edge_cases.py](file:///D:/AEROTWIN/tests/unit/test_backend_api_edge_cases.py), plus `artifacts/AeroTwin_Artifacts/` checkpoints & `registry_index.json` (read-only).
- **Modified:** [model_service.py](file:///D:/AEROTWIN/backend/app/services/model_service.py) (identity mismatch, architecture compatibility, additive registry fields), [test_backend_api_edge_cases.py](file:///D:/AEROTWIN/tests/unit/test_backend_api_edge_cases.py) (added 2 regression tests: `test_checkpoint_identity_mismatch_and_bad_architecture`, `test_registry_consistency_ranking_and_switching_isolation`).
- **Created:** [DAY_02_EXPERIMENT_REGISTRY_REPORT.md](file:///D:/AEROTWIN/docs/DAY_02_EXPERIMENT_REGISTRY_REPORT.md).
- **Pre-existing working-tree modifications preserved untouched** (`.gitignore`, `README.md`, `docs/BACKEND_API_GUIDE.md`, `docs/PROJECT_ARCHITECTURE.md`, `airfoil.py`, `boundary_conditions.py`, `validate_phase11.py`, `test_geometry_and_blade_pinn.py`, `test_physics_and_pinn.py`).

---

## 7. Exact Checks Executed & Outcomes

| Command | Outcome |
| :--- | :--- |
| `python D:\AEROTWIN\scripts\validate_phase11.py` | **exit `0`** (`experiments_source_present: false`, `EXP-001`/`002`/`003` exact match, `incompatible_ckpt_handled_gracefully: true`) |
| `python -m pytest tests/unit tests/integration/test_export_and_fastapi.py -k "not test_export_bundle_and_fastapi_inference" -v` | **`36 passed, 0 failed, 1 skipped (CUDA), 1 deselected (TestClient sandbox)` in `17.81s`** |
| `discover_experiments()` check on real artifacts | **`5` trained models ranked (`EXP-002` first), `has_config: true`, `checkpoint_tier: best`, `EXP-004` absent** |
| `git diff --check` | **Clean** (0 whitespace errors) |
| Frontend checks | **Skipped** (no frontend files modified) |

---

## 8. Remaining Limitations

1. **Missing Training-Time Provenance in `.pt` Files:** Saved `.pt` checkpoints do not embed `torch_version`, execution `device`, or `created_at` timestamps; `registry_index.json` carries timestamps separately.
2. **Unsafe Pickle Warning (`weights_only=False`):** `PINNModelService` uses `torch.load(..., weights_only=False)` because full checkpoints store non-tensor metadata alongside `state_dict` — only load trusted locally produced checkpoints (unlike `AeroTwinInferenceEngine`, which uses `weights_only=True`).
3. **Hardcoded `EXP-003` Suffix List:** `_resolve_base_and_case()` recognizes the 3 existing `EXP-003` case suffixes specifically; future multi-case experiments should store `base_experiment_id` directly inside checkpoints or metrics.
4. **Unextracted PNG Plots:** 11 `.png` plot files referenced in `registry_index.json` remain packed inside `AEROTWIN-PINN-EXP-003_backup.zip`.
5. **Pre-existing Scope Limits:** `aerotwin.experiments/*.py` missing from Git history; `EXP-004` real VKI `LS-94` data pending; CPU-only host (`CUDA` skipped); `TestClient` deselected in sandbox.
