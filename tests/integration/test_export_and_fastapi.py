"""Integration tests for model export bundle, FastAPI inference handoff, and notebook validity."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from aerotwin.inference import AeroTwinInferenceEngine, create_inference_app, export_model_bundle
from aerotwin.physics import Domain2D, MaterialProperties
from aerotwin.pinn import HeatPINN2D, NormalizationStats


def test_export_bundle_and_fastapi_inference(tmp_path: Path) -> None:
    domain = Domain2D()
    mat = MaterialProperties()
    model = HeatPINN2D(2, 16, "tanh", NormalizationStats.from_domain(domain))

    bundle_dir = tmp_path / "exports" / "model"
    paths = export_model_bundle(
        model=model,
        export_dir=bundle_dir,
        material_dict=mat.to_dict(),
        metrics_dict={"final_loss": 1e-3},
        validation_report={"status": "test"},
        experiment_id="test_export",
    )
    expected = {
        "model_state.pt",
        "config.json",
        "normalization.json",
        "material.json",
        "metrics.json",
        "metadata.json",
        "validation_report.json",
    }
    assert set(paths.keys()) == expected
    for p in paths.values():
        assert p.is_file()

    engine = AeroTwinInferenceEngine(bundle_dir)
    preds = engine.predict([0.05, 0.02], [0.025, 0.01], [5.0, 10.0])
    assert len(preds) == 2

    app = create_inference_app(bundle_dir)
    client = TestClient(app)

    resp = client.post("/api/v1/inference/predict", json={"x": [0.05], "y": [0.025], "t": [5.0]})
    assert resp.status_code == 200
    body = resp.json()
    assert body["unit"] == "K"
    assert len(body["temperature_k"]) == 1

    # Invalid mismatched lengths -> 422
    bad = client.post("/api/v1/inference/predict", json={"x": [0.05, 0.06], "y": [0.025], "t": [5.0]})
    assert bad.status_code == 422


def test_all_seven_notebooks_are_valid_json() -> None:
    nb_dir = Path(__file__).resolve().parents[2] / "notebooks"
    notebooks = sorted(nb_dir.glob("*.ipynb"))
    assert len(notebooks) == 7
    for nb_path in notebooks:
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        assert data["nbformat"] == 4
        assert len(data["cells"]) >= 3
