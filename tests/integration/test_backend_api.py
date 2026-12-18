"""Integration tests for AeroTwin FastAPI PINN inference backend."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

_REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(_REPO_ROOT / "backend"), str(_REPO_ROOT / "scientific-ml" / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from aerotwin.physics import Domain2D, MaterialProperties, analytical_heat_2d  # noqa: E402
from aerotwin.pinn import HeatPINN2D, NormalizationStats, TrainingConfig, save_checkpoint  # noqa: E402
from aerotwin.storage import StorageManager, StorageMode  # noqa: E402
from app.core.config import BackendSettings  # noqa: E402
from app.main import create_app  # noqa: E402


def _make_fixture_artifacts(root: Path) -> None:
    sm = StorageManager(local_root=root, preferred_mode=StorageMode.LOCAL_COLAB)
    dom = Domain2D(0.0, 0.1, 0.0, 0.1, 0.0, 10.0)
    mat = MaterialProperties(1000.0, 100.0, 5.0)
    model = HeatPINN2D(2, 16, "tanh", NormalizationStats.from_domain(dom))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    save_checkpoint(sm, "FIXTURE-EXP-001", model, opt, None, 10, 0.01, [], 42, TrainingConfig(), mat, tag="best")


def test_missing_checkpoint_graceful_degradation(tmp_path: Path) -> None:
    app = create_app(BackendSettings(artifacts_root=tmp_path / "empty_artifacts"))
    with TestClient(app) as client:
        r_root = client.get("/")
        assert r_root.status_code == 200
        assert r_root.json()["status"] == "operational"

        r_health = client.get("/health")
        assert r_health.status_code == 200
        body = r_health.json()
        assert body["model_loaded"] is False
        assert body["active_experiment_id"] is None

        r_pred = client.post("/predict", json={"x": [0.05], "y": [0.05], "t": [2.0]})
        assert r_pred.status_code == 503


def test_fixture_model_endpoints_and_validation(tmp_path: Path) -> None:
    art_root = tmp_path / "fixture_artifacts"
    _make_fixture_artifacts(art_root)
    app = create_app(BackendSettings(artifacts_root=art_root))

    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["model_loaded"] is True
        assert r_health.json()["active_experiment_id"] == "FIXTURE-EXP-001"

        r_info = client.get("/model/info")
        assert r_info.status_code == 200
        assert r_info.json()["input_dim"] == 3

        # Single & batch predictions
        r_single = client.post("/predict", json={"x": [0.05], "y": [0.05], "t": [2.0]})
        assert r_single.status_code == 200
        assert r_single.json()["units"] == "K"
        assert r_single.json()["count"] == 1

        r_batch = client.post("/predict", json={"x": [0.02, 0.08], "y": [0.03, 0.07], "t": [1.0, 4.0]})
        assert r_batch.status_code == 200
        assert len(r_batch.json()["temperature_k"]) == 2

        # Grid & simulate
        r_grid = client.post("/predict/grid", json={"nx": 5, "ny": 5, "time_sec": 3.0})
        assert r_grid.status_code == 200
        assert len(r_grid.json()["temperature_k"]) == 5

        r_sim = client.post("/simulate", json={"time_steps": [0.0, 5.0], "nx": 4, "ny": 4})
        assert r_sim.status_code == 200
        assert len(r_sim.json()["frames"]) == 2

        # Invalid inputs -> 422
        assert client.post("/predict", json={"x": [0.5], "y": [0.05], "t": [1.0]}).status_code == 422  # outside domain
        assert client.post("/predict", json={"x": [0.05], "y": [0.05], "t": [-1.0]}).status_code == 422  # negative t
        assert client.post("/predict", json={"x": [0.05, 0.06], "y": [0.05], "t": [1.0]}).status_code == 422  # mismatch
        assert client.post("/predict/grid", json={"nx": 1, "ny": 5, "time_sec": 1.0}).status_code == 422  # invalid grid


def test_real_trained_exp002_selection_and_inference() -> None:
    real_root = _REPO_ROOT / "artifacts" / "AeroTwin_Artifacts"
    if not (real_root / "checkpoints" / "best" / "AEROTWIN-PINN-EXP-002_best.pt").is_file():
        pytest.skip("Real EXP-002 checkpoint not present on disk")

    app = create_app(BackendSettings(artifacts_root=real_root))
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["active_experiment_id"] == "AEROTWIN-PINN-EXP-002"

        r_exps = client.get("/experiments")
        assert r_exps.status_code == 200
        assert r_exps.json()["count"] >= 2

        r_pred = client.post("/predict", json={"x": [0.05], "y": [0.05], "t": [5.0]})
        assert r_pred.status_code == 200
        pred_k = r_pred.json()["temperature_k"][0]

        import numpy as np
        dom = Domain2D(0.0, 0.1, 0.0, 0.1, 0.0, 10.0)
        mat = MaterialProperties(1000.0, 100.0, 5.0)
        true_k = float(analytical_heat_2d(np.array([0.05]), np.array([0.05]), 5.0, dom, mat, 600.0, 300.0)[0])
        assert abs(pred_k - true_k) < 2.0
