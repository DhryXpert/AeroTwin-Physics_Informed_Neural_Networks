"""Day 2 regression tests: API schema validation, domain checks, and checkpoint edge cases.

Note: These are Pydantic + PINNModelService + direct FastAPI route-handler tests
(no TestClient loopback, no GPU required, synthetic fixture checkpoints only).
Live HTTP verification is executed separately against Uvicorn.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from fastapi import HTTPException
from pydantic import ValidationError

_REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(_REPO_ROOT / "backend"), str(_REPO_ROOT / "scientific-ml" / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from aerotwin.physics import Domain2D, MaterialProperties  # noqa: E402
from aerotwin.pinn import HeatPINN2D, NormalizationStats, TrainingConfig, save_checkpoint  # noqa: E402
from aerotwin.storage import StorageManager, StorageMode  # noqa: E402
from app.core.config import BackendSettings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.schemas.inference import PredictGridRequest, PredictRequest, SimulateRequest  # noqa: E402


def _make_synthetic_fixture(root: Path, exp_id: str = "SYNTH-EDGE-001") -> Path:
    sm = StorageManager(local_root=root, preferred_mode=StorageMode.LOCAL_COLAB)
    dom = Domain2D(0.0, 0.1, 0.0, 0.1, 0.0, 10.0)
    mat = MaterialProperties(1000.0, 100.0, 5.0)
    model = HeatPINN2D(2, 16, "tanh", NormalizationStats.from_domain(dom))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    save_checkpoint(sm, exp_id, model, opt, None, 5, 0.1, [], 42, TrainingConfig(), mat, tag="best")
    return root


def _routes(app):
    return {r.path: r.endpoint for r in app.routes if hasattr(r, "endpoint")}


# 1. Valid prediction request (single & batch)
def test_valid_prediction_and_grid_requests(tmp_path: Path) -> None:
    root = _make_synthetic_fixture(tmp_path / "art")
    app = create_app(BackendSettings(artifacts_root=root))
    app.state.model_service.load_best_available()
    ep = _routes(app)

    single = ep["/predict"](PredictRequest(x=[0.05], y=[0.05], t=[5.0]))
    assert single["units"] == "K" and single["count"] == 1
    assert single["experiment_id"] == "SYNTH-EDGE-001"

    batch = ep["/predict"](PredictRequest(x=[0.0, 0.1], y=[0.0, 0.1], t=[0.0, 10.0]))
    assert batch["count"] == 2

    grid = ep["/predict/grid"](PredictGridRequest(nx=6, ny=5, time_sec=2.5))
    assert grid["nx"] == 6 and grid["ny"] == 5 and len(grid["temperature_k"]) == 6


# 2, 3, 4. Spatial domain bounds, negative time, and time beyond max
@pytest.mark.parametrize(
    "x,y,t",
    [
        ([-0.01], [0.05], [2.0]),  # x < x_min
        ([0.11], [0.05], [2.0]),   # x > x_max
        ([0.05], [-0.01], [2.0]),  # y < y_min
        ([0.05], [0.11], [2.0]),   # y > y_max
        ([0.05], [0.05], [10.5]),  # t > t_max
    ],
)
def test_predict_rejects_out_of_domain_and_over_max_time(tmp_path: Path, x, y, t) -> None:
    root = _make_synthetic_fixture(tmp_path / "art")
    app = create_app(BackendSettings(artifacts_root=root))
    app.state.model_service.load_best_available()
    ep = _routes(app)

    with pytest.raises(HTTPException) as exc:
        ep["/predict"](PredictRequest(x=x, y=y, t=t))
    assert exc.value.status_code == 422


def test_negative_time_rejected_by_schema() -> None:
    with pytest.raises(ValidationError):
        PredictRequest(x=[0.05], y=[0.05], t=[-0.001])
    with pytest.raises(ValidationError):
        PredictGridRequest(nx=5, ny=5, time_sec=-1.0)
    with pytest.raises(ValidationError):
        SimulateRequest(time_steps=[0.0, -2.0], nx=4, ny=4)


# 5 & 6. Missing fields, invalid data types, NaN and Inf
def test_schema_rejects_missing_invalid_and_non_finite() -> None:
    with pytest.raises(ValidationError):
        PredictRequest.model_validate({"x": [0.05], "y": [0.05]})  # missing t
    with pytest.raises(ValidationError):
        PredictRequest.model_validate({"x": ["bad"], "y": [0.05], "t": [1.0]})  # invalid type
    with pytest.raises(ValidationError):
        PredictRequest(x=[float("nan")], y=[0.05], t=[1.0])
    with pytest.raises(ValidationError):
        PredictRequest(x=[0.05], y=[float("inf")], t=[1.0])
    with pytest.raises(ValidationError):
        PredictRequest(x=[0.05], y=[0.05], t=[float("-inf")])
    with pytest.raises(ValidationError):
        PredictGridRequest(nx=5, ny=5, time_sec=float("nan"))
    with pytest.raises(ValidationError):
        SimulateRequest(time_steps=[float("inf")], nx=4, ny=4)


# 7. Invalid experiment ID -> 404 across endpoints
def test_invalid_experiment_id_returns_404(tmp_path: Path) -> None:
    root = _make_synthetic_fixture(tmp_path / "art")
    app = create_app(BackendSettings(artifacts_root=root))
    app.state.model_service.load_best_available()
    ep = _routes(app)

    for call in (
        lambda: ep["/model/info"](experiment_id="INVALID-EXP"),
        lambda: ep["/predict"](PredictRequest(x=[0.05], y=[0.05], t=[1.0], experiment_id="INVALID-EXP")),
        lambda: ep["/predict/grid"](PredictGridRequest(nx=4, ny=4, time_sec=1.0, experiment_id="INVALID-EXP")),
        lambda: ep["/simulate"](SimulateRequest(time_steps=[1.0], nx=4, ny=4, experiment_id="INVALID-EXP")),
    ):
        with pytest.raises(HTTPException) as exc:
            call()
        assert exc.value.status_code == 404


# 8. Empty or malformed grid prediction request
def test_malformed_grid_request_rejected(tmp_path: Path) -> None:
    root = _make_synthetic_fixture(tmp_path / "art")
    app = create_app(BackendSettings(artifacts_root=root))
    app.state.model_service.load_best_available()
    ep = _routes(app)

    with pytest.raises(ValidationError):
        PredictGridRequest(nx=1, ny=5, time_sec=1.0)
    with pytest.raises(ValidationError):
        PredictGridRequest(nx=201, ny=5, time_sec=1.0)

    with pytest.raises(HTTPException) as exc1:
        ep["/predict/grid"](PredictGridRequest(nx=5, ny=5, time_sec=1.0, x_min=0.08, x_max=0.02))
    assert exc1.value.status_code == 422

    with pytest.raises(HTTPException) as exc2:
        ep["/predict/grid"](PredictGridRequest(nx=5, ny=5, time_sec=12.0))  # beyond t_max
    assert exc2.value.status_code == 422


# 9. Invalid simulation time configuration
def test_invalid_simulation_time_config(tmp_path: Path) -> None:
    root = _make_synthetic_fixture(tmp_path / "art")
    app = create_app(BackendSettings(artifacts_root=root))
    app.state.model_service.load_best_available()
    ep = _routes(app)

    with pytest.raises(ValidationError):
        SimulateRequest(time_steps=[], nx=4, ny=4)
    with pytest.raises(ValidationError):
        SimulateRequest(time_steps=[1.0] * 51, nx=4, ny=4)
    with pytest.raises(ValidationError):
        SimulateRequest(time_steps=[1.0], nx=81, ny=4)

    with pytest.raises(HTTPException) as exc:
        ep["/simulate"](SimulateRequest(time_steps=[0.0, 15.0], nx=4, ny=4))
    assert exc.value.status_code == 422


# 10. Missing & corrupted/unreadable checkpoints
def test_missing_and_corrupted_checkpoints(tmp_path: Path) -> None:
    # Missing checkpoint -> 503
    empty_app = create_app(BackendSettings(artifacts_root=tmp_path / "empty"))
    empty_app.state.model_service.load_best_available()
    empty_ep = _routes(empty_app)
    assert empty_ep["/health"]()["model_loaded"] is False
    for call in (
        lambda: empty_ep["/model/info"](experiment_id=None),
        lambda: empty_ep["/predict"](PredictRequest(x=[0.05], y=[0.05], t=[1.0])),
        lambda: empty_ep["/predict/grid"](PredictGridRequest(nx=4, ny=4, time_sec=1.0)),
        lambda: empty_ep["/simulate"](SimulateRequest(time_steps=[1.0], nx=4, ny=4)),
    ):
        with pytest.raises(HTTPException) as exc:
            call()
        assert exc.value.status_code == 503

    # Corrupted dict & unreadable garbage bytes -> 422 (no unhandled 500)
    bad_root = tmp_path / "corrupt"
    best_dir = bad_root / "checkpoints" / "best"
    best_dir.mkdir(parents=True)
    torch.save({"bogus": 1}, best_dir / "MISSING_KEYS_best.pt")
    (best_dir / "GARBAGE_BYTES_best.pt").write_bytes(b"not-a-valid-torch-checkpoint")

    bad_app = create_app(BackendSettings(artifacts_root=bad_root))
    bad_ep = _routes(bad_app)
    for bad_id in ("MISSING_KEYS", "GARBAGE_BYTES"):
        with pytest.raises(HTTPException) as exc_info:
            bad_ep["/model/info"](experiment_id=bad_id)
        assert exc_info.value.status_code == 422
        with pytest.raises(HTTPException) as exc_pred:
            bad_ep["/predict"](PredictRequest(x=[0.05], y=[0.05], t=[1.0], experiment_id=bad_id))
        assert exc_pred.value.status_code == 422
