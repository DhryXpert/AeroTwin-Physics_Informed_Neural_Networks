"""Lightweight Phase 11 scientific & checkpoint reproducibility validation workflow.

Checks (no expensive retraining):
1. Analytical manufactured solution satisfies PDE, IC, and homogeneous Dirichlet BCs.
2. PyTorch autograd derivatives match central finite differences through normalization buffers.
3. Explicit 2D FDM stability check rejects unstable time steps.
4. Saved EXP-001 and EXP-002 checkpoints reproduce held-out comparison metrics.
5. Saved EXP-003 inverse checkpoints preserve positive k and match inverse_parameters.json.
6. Backend gracefully handles incompatible / missing checkpoints.
"""

from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for path_str in (str(REPO_ROOT / "backend"), str(REPO_ROOT / "scientific-ml" / "src")):
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from aerotwin.experiments import verify_manufactured_solution  # noqa: E402
from aerotwin.physics import (  # noqa: E402
    Domain2D,
    MaterialProperties,
    analytical_heat_2d,
    check_fdm_stability,
    compute_error_metrics,
)
from aerotwin.pinn import HeatPINN2D, NormalizationStats, compute_pde_residual  # noqa: E402
from app.services.model_service import PINNModelService  # noqa: E402


def main() -> int:
    dom = Domain2D(0.0, 0.1, 0.0, 0.1, 0.0, 10.0)
    mat = MaterialProperties(1000.0, 100.0, 5.0)

    # 1. Manufactured analytical solution
    ana_chk = verify_manufactured_solution(dom, mat, 600.0, 300.0)

    # 2. Autograd vs central finite differences (float64) for chain-rule scaling
    torch.manual_seed(0)
    norm = NormalizationStats.from_domain(dom, temp_mean_k=705.0, temp_std_k=150.0)
    test_model = HeatPINN2D(3, 32, "tanh", norm).double()
    x0 = torch.tensor([[0.04]], dtype=torch.float64)
    y0 = torch.tensor([[0.06]], dtype=torch.float64)
    t0 = torch.tensor([[3.5]], dtype=torch.float64)
    _, _, derivs = compute_pde_residual(test_model, x0, y0, t0, mat)

    hx, ht = 1e-5, 1e-4
    with torch.no_grad():
        fd_dx = (test_model(x0 + hx, y0, t0) - test_model(x0 - hx, y0, t0)) / (2 * hx)
        fd_dy = (test_model(x0, y0 + hx, t0) - test_model(x0, y0 - hx, t0)) / (2 * hx)
        fd_dt = (test_model(x0, y0, t0 + ht) - test_model(x0, y0, t0 - ht)) / (2 * ht)
        fd_d2x = (test_model(x0 + hx, y0, t0) - 2 * test_model(x0, y0, t0) + test_model(x0 - hx, y0, t0)) / (hx**2)
        fd_d2y = (test_model(x0, y0 + hx, t0) - 2 * test_model(x0, y0, t0) + test_model(x0, y0 - hx, t0)) / (hx**2)

    deriv_rel_errors = {
        "dT_dx": float(abs(derivs["dT_dx"] - fd_dx) / max(1e-8, float(abs(fd_dx)))),
        "dT_dy": float(abs(derivs["dT_dy"] - fd_dy) / max(1e-8, float(abs(fd_dy)))),
        "dT_dt": float(abs(derivs["dT_dt"] - fd_dt) / max(1e-8, float(abs(fd_dt)))),
        "d2T_dx2": float(abs(derivs["d2T_dx2"] - fd_d2x) / max(1e-8, float(abs(fd_d2x)))),
        "d2T_dy2": float(abs(derivs["d2T_dy2"] - fd_d2y) / max(1e-8, float(abs(fd_d2y)))),
    }

    # 3. Explicit 2D FDM stability rejection
    unstable_ok, unstable_cfl = check_fdm_stability(mat.alpha, 0.1 / 30, 0.1 / 30, dt=1.0)

    # 4. Forward checkpoint reproducibility (best vs latest checkpoints)
    art = REPO_ROOT / "artifacts" / "AeroTwin_Artifacts"
    svc = PINNModelService(art)
    comp = json.loads((art / "experiments" / "AEROTWIN-PINN-EXP-002" / "comparison_metrics.json").read_text(encoding="utf-8"))

    repro_forward = {}
    for exp_id, key in [
        ("AEROTWIN-PINN-EXP-001", "exp_001_held_out"),
        ("AEROTWIN-PINN-EXP-002", "exp_002_held_out"),
    ]:
        loaded = svc.select_experiment(exp_id)
        preds, refs = [], []
        for tv in (2.0, 5.0, 8.0, 10.0):
            g = svc.predict_grid(41, 41, tv, experiment_id=exp_id)
            xx, yy = np.meshgrid(np.array(g["x_coords"]), np.array(g["y_coords"]), indexing="ij")
            preds.append(np.array(g["temperature_k"]))
            refs.append(analytical_heat_2d(xx, yy, tv, dom, mat, 600.0, 300.0))
        m = compute_error_metrics(np.stack(preds), np.stack(refs))
        repro_forward[exp_id] = {
            "checkpoint": loaded.checkpoint_path.name,
            "ckpt_epoch": loaded.training_metadata["epoch"],
            "saved_rmse_k": round(comp[key]["rmse_k"], 6),
            "repro_rmse_k": round(m["rmse_k"], 6),
            "delta_rmse_k": round(abs(comp[key]["rmse_k"] - m["rmse_k"]), 6),
            "saved_rel_l2": round(comp[key]["relative_l2"], 8),
            "repro_rel_l2": round(m["relative_l2"], 8),
        }

    # 5. Inverse EXP-003 checkpoint reproducibility
    inv_saved = json.loads((art / "experiments" / "AEROTWIN-PINN-EXP-003" / "inverse_parameters.json").read_text(encoding="utf-8"))
    sensor_rows = list(csv.DictReader((art / "experiments" / "AEROTWIN-PINN-EXP-003" / "sensor_dataset.csv").open(encoding="utf-8")))
    val_rows = [r for r in sensor_rows if r["split"] == "val"]
    vx = [float(r["x_m"]) for r in val_rows]
    vy = [float(r["y_m"]) for r in val_rows]
    vt = [float(r["time_sec"]) for r in val_rows]
    vtrue = np.array([float(r["true_temp_k"]) for r in val_rows])

    repro_inverse = []
    for case in inv_saved["cases"]:
        eid = f"AEROTWIN-PINN-EXP-003_{case['case_id']}"
        loaded = svc.select_experiment(eid)
        k_val = float(loaded.model.inferred_k.item())
        pr = svc.predict(vx, vy, vt, experiment_id=eid)
        vm = compute_error_metrics(np.array(pr["temperature_k"]), vtrue)
        repro_inverse.append(
            {
                "case_id": case["case_id"],
                "checkpoint": loaded.checkpoint_path.name,
                "ckpt_epoch": loaded.training_metadata["epoch"],
                "saved_k": case["estimated_k_w_m_k"],
                "repro_k": round(k_val, 4),
                "k_positive": k_val > 0.0,
                "saved_val_rmse_k": round(case["held_out_sensor_metrics"]["rmse_k"], 5),
                "repro_val_rmse_k": round(vm["rmse_k"], 5),
            }
        )

    # 6. Incompatible / corrupted checkpoint safety check
    bad_ckpt_handled = False
    with tempfile.TemporaryDirectory() as td:
        bad_dir = Path(td) / "checkpoints" / "best"
        bad_dir.mkdir(parents=True)
        torch.save({"bogus": 123}, bad_dir / "CORRUPT_EXP_best.pt")
        bad_svc = PINNModelService(td)
        res = bad_svc.load_best_available()
        bad_ckpt_handled = res is None and bad_svc.load_error is not None

    report = {
        "analytical_check": ana_chk,
        "autograd_vs_fd_rel_errors": deriv_rel_errors,
        "fdm_unstable_dt_rejected": not unstable_ok,
        "fdm_unstable_cfl": round(unstable_cfl, 4),
        "forward_reproducibility": repro_forward,
        "inverse_reproducibility": repro_inverse,
        "incompatible_ckpt_handled_gracefully": bad_ckpt_handled,
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
