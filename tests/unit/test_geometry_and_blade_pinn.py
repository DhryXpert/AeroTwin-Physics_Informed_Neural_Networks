"""Unit tests for Phase 12 turbine-blade geometry pipeline, BCs, and EXP-004 operators."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from aerotwin.geometry import (
    BoundaryConditionSpec,
    build_synthetic_demo_blade_bcs,
    compute_surface_bc_residual,
    export_processed_geometry,
    generate_synthetic_demo_blade,
    load_airfoil_file,
    point_in_polygon,
    sample_blade_domain,
    validate_and_process_blade,
)
from aerotwin.physics import Domain2D, MaterialProperties
from aerotwin.pinn import HeatPINN2D, NormalizationStats


def test_synthetic_demo_blade_integrity_and_export(tmp_path: Path) -> None:
    blade = generate_synthetic_demo_blade(n_pts_per_side=40, chord_m=0.067)
    assert blade.source_label == "synthetic_demo"
    assert blade.self_intersections == 0
    assert blade.area_m2 > 0.0
    assert np.isclose(blade.chord_m, 0.067, atol=1e-4)
    assert blade.max_thickness_m > 0.0
    assert np.allclose(blade.polygon[0], blade.polygon[-1])

    out = export_processed_geometry(blade, tmp_path)
    assert out["metadata"].is_file()
    assert out["geometry"].is_file()


def test_airfoil_ingestion_cleans_duplicates_nans_and_units(tmp_path: Path) -> None:
    raw = tmp_path / "sample_mm.dat"
    raw.write_text(
        "# header comment\n"
        "0.0 0.0\n"
        "0.0 0.0\n"
        "nan 1.0\n"
        "20.0 8.0\n"
        "50.0 4.0\n"
        "67.0 0.0\n"
        "45.0 -2.5\n"
        "18.0 -3.0\n",
        encoding="utf-8",
    )
    pts = load_airfoil_file(raw)
    blade = validate_and_process_blade(pts, "test_mm", "synthetic_demo", "unit-test", units="mm")
    assert blade.invalid_removed == 1
    assert blade.duplicates_removed == 1
    assert np.isclose(blade.chord_m, 0.067, atol=1e-5)
    assert blade.self_intersections == 0


def test_blade_sampling_stays_inside_polygon_with_unit_normals() -> None:
    blade = generate_synthetic_demo_blade(n_pts_per_side=36, chord_m=0.067)
    samples = sample_blade_domain(blade, n_interior=200, n_boundary=80, n_ic=60, seed=7)

    inside_int = point_in_polygon(samples["interior"]["xy"], blade.polygon)
    inside_ic = point_in_polygon(samples["ic"]["xy"], blade.polygon)
    assert bool(np.all(inside_int))
    assert bool(np.all(inside_ic))

    normals = samples["boundary"]["normals"]
    lengths = np.linalg.norm(normals, axis=1)
    assert np.allclose(lengths, 1.0, atol=1e-6)
    assert set(samples["boundary"]["zones"]).issubset(
        {"leading_edge", "trailing_edge", "suction_side", "pressure_side"}
    )


def test_bc_validation_and_surface_residuals() -> None:
    with pytest.raises(ValueError):
        BoundaryConditionSpec(
            zone="leading_edge", kind="robin", provenance="synthetic_demo", citation="test", h_w_m2_k=-5.0, t_inf_k=1000.0
        )

    bcs = build_synthetic_demo_blade_bcs()
    le_bc = bcs.get_zone_bc("leading_edge")
    mat = MaterialProperties(8190.0, 435.0, 11.4)
    blade = generate_synthetic_demo_blade(24, 0.067)
    dom = Domain2D(blade.bounds["x_min"], blade.bounds["x_max"], blade.bounds["y_min"], blade.bounds["y_max"], 0.0, 10.0)
    model = HeatPINN2D(2, 16, "tanh", NormalizationStats.from_domain(dom, 800.0, 200.0))

    x = torch.full((6, 1), 0.01)
    y = torch.full((6, 1), 0.002)
    t = torch.full((6, 1), 1.0)
    nx = torch.full((6, 1), -1.0)
    ny = torch.zeros((6, 1))

    res_robin = compute_surface_bc_residual(model, x, y, t, nx, ny, le_bc, mat)
    assert res_robin.shape == (6, 1)
    assert torch.isfinite(res_robin).all()

    dir_bc = BoundaryConditionSpec(zone="le", kind="dirichlet", provenance="synthetic_demo", citation="t", temp_k=900.0)
    res_dir = compute_surface_bc_residual(model, x, y, t, nx, ny, dir_bc, mat)
    assert res_dir.shape == (6, 1)

    neu_bc = BoundaryConditionSpec(zone="le", kind="neumann", provenance="synthetic_demo", citation="t", heat_flux_w_m2=0.0)
    res_neu = compute_surface_bc_residual(model, x, y, t, nx, ny, neu_bc, mat)
    assert res_neu.shape == (6, 1)
