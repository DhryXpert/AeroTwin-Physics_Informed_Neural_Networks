# AeroTwin — Backend API Edge-Case Regression Report

> **Branch:** `SAHIL`  
> **Date:** 2026-12-28  
> **Scope:** FastAPI inference backend input validation, domain-bound enforcement, checkpoint corruption handling, and live HTTP verification.

---

## 1. Existing Coverage vs. Added Edge-Case Tests

- **Already covered** in [test_backend_api.py](file:///D:/AEROTWIN/tests/integration/test_backend_api.py) (`TestClient`-based): empty artifacts (`503`), fixture single/batch/grid/simulate success, `x=0.5` out-of-domain (`422`), negative `t` (`422`), length mismatch (`422`), `nx=1` (`422`), and real `EXP-002` checkpoint selection.
- **Added** in [test_backend_api_edge_cases.py](file:///D:/AEROTWIN/tests/unit/test_backend_api_edge_cases.py) (12 parameterized/focused CPU-only pytest tests using synthetic fixture checkpoints):
  1. Valid single, batch, and grid requests (`200`).
  2. Spatial domain out-of-bounds (`x < 0`, `x > 0.1`, `y < 0`, `y > 0.1` → `422`).
  3. Negative time (`t < 0`, `time_sec < 0`, `time_steps` containing `-2.0` → `ValidationError`/`422`).
  4. Time beyond configured maximum (`t = 10.5 > 10.0`, `time_sec = 12.0`, `time_steps = [0.0, 15.0]` → `422`).
  5. Missing required request field (`t` omitted → `ValidationError`/`422`).
  6. Invalid data types & non-finite floats (`"bad"`, `NaN`, `Inf`, `-Inf` → `ValidationError`/`422`).
  7. Invalid `experiment_id` across `/model/info`, `/predict`, `/predict/grid`, `/simulate` (`404`).
  8. Malformed grid requests (`nx=1`, `nx=201`, `x_min >= x_max`, `time_sec > t_max` → `422`).
  9. Invalid simulation configs (`time_steps=[]`, length `51`, `nx=81`, `t > t_max` → `422`).
  10. Missing checkpoints (`503` across all 4 endpoints) and corrupted/unreadable checkpoints (missing dict keys & garbage bytes → `422`, no unhandled `500`).

---

## 2. Commands Executed & Actual Results

### A. Direct Route-Handler / Pydantic / Service Tests (`pytest`, sandboxed CPU)
```powershell
$env:DDE_BACKEND="pytorch"
python -m pytest D:\AEROTWIN\tests\unit\test_backend_api_edge_cases.py -v
```
- **Result:** **`12 passed, 0 failed, 0 skipped`** in `19.82s`.

### B. Live HTTP Tests (`uvicorn app.main:app` on `http://127.0.0.1:8000`, outside sandbox)
- **`valid_predict`:** `200`
- **`x_outside_domain` (`x=0.2`):** `422`
- **`t_below_zero` (`t=-1.0`):** `422`
- **`t_above_max` (`t=12.0`):** `422`
- **`missing_t_field`:** `422`
- **`invalid_type_str` (`x=['abc']`):** `422`
- **`invalid_exp_id_404` (`NO_SUCH_EXP`):** `404`
- **`bad_grid_bounds` (`x_min=0.09, x_max=0.01`):** `422`
- **`bad_grid_nx_1`:** `422`
- **`empty_sim_times` (`[]`):** `422`
- **`sim_time_above_max` (`[0.0, 15.0]`):** `422`
- **Result:** **`11/11 live HTTP edge-case probes matched expected status codes`**; `uvicorn` terminated cleanly afterward.

### C. `TestClient` Tests
- Existing `tests/integration/test_backend_api.py` was **not re-run** in this turn (inside the Windows sandbox, loopback sockets raise `WinError 10013` / hang in `TestClient`).

---

## 3. Bug Discovered & Fixed

- **Unhandled `500` on unreadable/corrupted `.pt` checkpoint bytes ([model_service.py](file:///D:/AEROTWIN/backend/app/services/model_service.py)):** Previously, `torch.load(...)` exceptions (e.g., `UnpicklingError`/`EOFError`/garbage bytes) and non-dict or missing `model_state_dict` checkpoints were not normalized to `ValueError`. Wrapped `torch.load(...)` and strengthened the key check (`model_config`, `normalization`, `model_state_dict`) so all endpoints consistently return HTTP **`422`**.

---

## 4. Remaining Limitations

- No GPU/CUDA inference tested (CPU-only host).
- No authentication or rate-limiting middleware is configured on inference endpoints.
- Existing `TestClient` suite remains unexecuted in the sandboxed environment; live HTTP Uvicorn tests cover the real ASGI/HTTP stack.
