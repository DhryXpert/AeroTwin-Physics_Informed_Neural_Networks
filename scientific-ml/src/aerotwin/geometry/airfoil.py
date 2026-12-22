"""Reusable 2D turbine blade geometry ingestion, validation, and collocation sampling."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

_UNIT_TO_METERS = {"m": 1.0, "cm": 0.01, "mm": 0.001}


@dataclass
class BladeGeometry2D:
    """Validated 2D turbine-blade cross-section with provenance metadata."""

    name: str
    source_label: str  # "real_experimental" | "synthetic_demo" | "published_cfd"
    source_citation: str
    original_units: str
    raw_point_count: int
    polygon: np.ndarray            # (N, 2) closed ordered polygon in meters
    pressure_side: np.ndarray      # (Np, 2) lower surface (LE -> TE)
    suction_side: np.ndarray       # (Ns, 2) upper surface (LE -> TE)
    leading_edge: tuple[float, float]
    trailing_edge: tuple[float, float]
    chord_m: float
    area_m2: float
    max_thickness_m: float
    bounds: dict[str, float]
    self_intersections: int
    duplicates_removed: int
    invalid_removed: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "source_label": self.source_label,
            "source_citation": self.source_citation,
            "original_units": self.original_units,
            "raw_point_count": self.raw_point_count,
            "processed_point_count": int(len(self.polygon)),
            "leading_edge_m": list(self.leading_edge),
            "trailing_edge_m": list(self.trailing_edge),
            "chord_m": self.chord_m,
            "area_m2": self.area_m2,
            "max_thickness_m": self.max_thickness_m,
            "bounds_m": self.bounds,
            "self_intersections": self.self_intersections,
            "duplicates_removed": self.duplicates_removed,
            "invalid_removed": self.invalid_removed,
            "metadata": self.metadata,
        }


def _segments_intersect(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    def _orient(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        return float((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    o1, o2 = _orient(a, b, c), _orient(a, b, d)
    o3, o4 = _orient(c, d, a), _orient(c, d, b)
    return (o1 * o2 < 0.0) and (o3 * o4 < 0.0)


def count_self_intersections(closed_poly: np.ndarray) -> int:
    """Count non-adjacent edge self-intersections in a closed 2D polygon."""
    n = len(closed_poly) - 1
    if n < 4:
        return 0
    hits = 0
    for i in range(n):
        a, b = closed_poly[i], closed_poly[i + 1]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if _segments_intersect(a, b, closed_poly[j], closed_poly[j + 1]):
                hits += 1
    return hits


def polygon_area(closed_poly: np.ndarray) -> float:
    """Compute unsigned area via shoelace formula."""
    x = closed_poly[:, 0]
    y = closed_poly[:, 1]
    return float(0.5 * abs(np.dot(x[:-1], y[1:]) - np.dot(y[:-1], x[1:])))


def point_in_polygon(points_xy: np.ndarray, closed_poly: np.ndarray) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon check returning boolean mask (M,)."""
    px = points_xy[:, 0]
    py = points_xy[:, 1]
    inside = np.zeros(len(points_xy), dtype=bool)
    n = len(closed_poly) - 1
    for i in range(n):
        x1, y1 = closed_poly[i]
        x2, y2 = closed_poly[i + 1]
        cond = (y1 > py) != (y2 > py)
        denom = (y2 - y1) if abs(y2 - y1) > 1e-15 else 1e-15
        x_int = x1 + (py - y1) * (x2 - x1) / denom
        inside ^= cond & (px < x_int)
    return inside


def load_airfoil_file(file_path: str | Path) -> np.ndarray:
    """Load 2D (x, y) airfoil points from CSV or whitespace-delimited DAT file."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Airfoil geometry file not found: {path}")
    coords: list[list[float]] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in (line.split(",") if "," in line else line.split()) if p.strip()]
        if len(parts) < 2:
            continue
        try:
            coords.append([float(parts[0]), float(parts[1])])
        except ValueError:
            # Skip header line
            continue
    if len(coords) < 6:
        raise ValueError(f"Airfoil file '{path}' contains fewer than 6 valid coordinate rows.")
    return np.asarray(coords, dtype=np.float64)


def validate_and_process_blade(
    raw_points: np.ndarray,
    name: str,
    source_label: str,
    source_citation: str,
    units: str = "m",
    dup_tol: float = 1e-10,
    metadata: dict[str, Any] | None = None,
) -> BladeGeometry2D:
    """Validate, clean, unit-normalize, classify LE/TE/PS/SS, and check closure."""
    if units not in _UNIT_TO_METERS:
        raise ValueError(f"Unsupported units '{units}'. Expected one of {list(_UNIT_TO_METERS)}.")
    scale = _UNIT_TO_METERS[units]
    pts = np.asarray(raw_points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("raw_points must have shape (N, 2).")

    raw_count = len(pts)
    finite_mask = np.isfinite(pts).all(axis=1)
    invalid_removed = int(raw_count - np.sum(finite_mask))
    pts = pts[finite_mask] * scale

    # Remove consecutive duplicates (keeping potential closing endpoint for explicit check)
    dedup: list[np.ndarray] = []
    duplicates_removed = 0
    for p in pts:
        if not dedup or np.linalg.norm(p - dedup[-1]) > dup_tol:
            dedup.append(p)
        else:
            duplicates_removed += 1
    clean = np.asarray(dedup, dtype=np.float64)
    if len(clean) < 6:
        raise ValueError("Insufficient valid unique points after cleaning.")

    # Ensure explicit closure
    if np.linalg.norm(clean[0] - clean[-1]) > dup_tol:
        closed = np.vstack([clean, clean[0]])
    else:
        closed = clean.copy()
        closed[-1] = closed[0]

    # Leading edge (min x) and trailing edge (max x)
    le_idx = int(np.argmin(closed[:-1, 0]))
    te_idx = int(np.argmax(closed[:-1, 0]))
    le_pt = (float(closed[le_idx, 0]), float(closed[le_idx, 1]))
    te_pt = (float(closed[te_idx, 0]), float(closed[te_idx, 1]))
    chord = float(np.hypot(te_pt[0] - le_pt[0], te_pt[1] - le_pt[1]))

    # Split unique interior points into suction (upper) and pressure (lower) sides
    ring = closed[:-1]
    order_a = []
    order_b = []
    idx = le_idx
    while idx != te_idx:
        order_a.append(ring[idx])
        idx = (idx + 1) % len(ring)
    order_a.append(ring[te_idx])
    idx = le_idx
    while idx != te_idx:
        order_b.append(ring[idx])
        idx = (idx - 1) % len(ring)
    order_b.append(ring[te_idx])

    arr_a = np.asarray(order_a, dtype=np.float64)
    arr_b = np.asarray(order_b, dtype=np.float64)
    if np.mean(arr_a[:, 1]) >= np.mean(arr_b[:, 1]):
        suction, pressure = arr_a, arr_b
    else:
        suction, pressure = arr_b, arr_a

    # Estimate max thickness via common x stations
    x_stations = np.linspace(le_pt[0], te_pt[0], 50)
    suction_sorted = suction[np.argsort(suction[:, 0])]
    pressure_sorted = pressure[np.argsort(pressure[:, 0])]
    ys_top = np.interp(x_stations, suction_sorted[:, 0], suction_sorted[:, 1])
    ys_bot = np.interp(x_stations, pressure_sorted[:, 0], pressure_sorted[:, 1])
    max_thick = float(np.max(ys_top - ys_bot))

    bounds = {
        "x_min": float(np.min(closed[:, 0])),
        "x_max": float(np.max(closed[:, 0])),
        "y_min": float(np.min(closed[:, 1])),
        "y_max": float(np.max(closed[:, 1])),
    }
    intersections = count_self_intersections(closed)

    return BladeGeometry2D(
        name=name,
        source_label=source_label,
        source_citation=source_citation,
        original_units=units,
        raw_point_count=raw_count,
        polygon=closed,
        pressure_side=pressure,
        suction_side=suction,
        leading_edge=le_pt,
        trailing_edge=te_pt,
        chord_m=chord,
        area_m2=polygon_area(closed),
        max_thickness_m=max_thick,
        bounds=bounds,
        self_intersections=intersections,
        duplicates_removed=duplicates_removed,
        invalid_removed=invalid_removed,
        metadata=metadata or {},
    )


def generate_synthetic_demo_blade(n_pts_per_side: int = 50, chord_m: float = 0.067) -> BladeGeometry2D:
    """
    Generate a SYNTHETIC DEMO cambered turbine-like airfoil profile (explicitly NOT real VKI LS-94 data).
    Useful for verifying geometry ingestion, ray-casting, boundary classification, and EXP-004 scaffolding.
    """
    beta = np.linspace(0.0, np.pi, n_pts_per_side)
    s = 0.5 * (1.0 - np.cos(beta))  # cosine spacing clusters points near LE/TE
    x = s * chord_m
    camber = 0.14 * chord_m * np.sin(np.pi * s)
    half_thick = (
        0.18
        * chord_m
        * (
            0.2969 * np.sqrt(s)
            - 0.1260 * s
            - 0.3516 * (s**2)
            + 0.2843 * (s**3)
            - 0.1036 * (s**4)
        )
    )
    upper = np.column_stack([x, camber + half_thick])
    lower = np.column_stack([x[::-1], camber[::-1] - half_thick[::-1] * 0.85])
    pts = np.vstack([upper, lower[1:]])
    return validate_and_process_blade(
        pts,
        name="synthetic_turbine_blade_demo",
        source_label="synthetic_demo",
        source_citation="AeroTwin procedural cambered airfoil (NOT real VKI LS-94 coordinates; pending Zenodo 10.5281/zenodo.18932994 download).",
        units="m",
        metadata={"is_real_ls94": False},
    )


def export_processed_geometry(geometry: BladeGeometry2D, output_dir: str | Path) -> dict[str, Path]:
    """Export processed polygon JSON and metadata JSON for backend & frontend reuse."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / f"{geometry.name}_metadata.json"
    poly_path = out / f"{geometry.name}_processed.json"
    meta_path.write_text(json.dumps(geometry.to_metadata_dict(), indent=2), encoding="utf-8")
    poly_path.write_text(
        json.dumps(
            {
                "metadata": geometry.to_metadata_dict(),
                "polygon_m": geometry.polygon.tolist(),
                "pressure_side_m": geometry.pressure_side.tolist(),
                "suction_side_m": geometry.suction_side.tolist(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"metadata": meta_path, "geometry": poly_path}


def _edge_normals_and_zones(geometry: BladeGeometry2D) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Compute surface edge midpoints, outward unit normals, and physical zone labels."""
    poly = geometry.polygon
    n = len(poly) - 1
    mids = 0.5 * (poly[:-1] + poly[1:])
    tangents = poly[1:] - poly[:-1]

    # Signed area orientation determines outward normal sign
    x, y = poly[:, 0], poly[:, 1]
    signed_area = float(np.dot(x[:-1], y[1:]) - np.dot(y[:-1], x[1:]))
    sign = 1.0 if signed_area > 0 else -1.0

    # For CCW polygon, outward normal of (tx, ty) is (ty, -tx)
    normals = np.column_stack([sign * tangents[:, 1], -sign * tangents[:, 0]])
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(norms, 1e-12)

    x_min = geometry.bounds["x_min"]
    chord = max(geometry.chord_m, 1e-8)
    zones: list[str] = []
    camber_mid_y = 0.5 * (geometry.leading_edge[1] + geometry.trailing_edge[1])
    for i in range(n):
        s_frac = (mids[i, 0] - x_min) / chord
        if s_frac < 0.12:
            zones.append("leading_edge")
        elif s_frac > 0.88:
            zones.append("trailing_edge")
        elif mids[i, 1] >= camber_mid_y:
            zones.append("suction_side")
        else:
            zones.append("pressure_side")

    return mids, normals, zones


def sample_blade_domain(
    geometry: BladeGeometry2D,
    t_min: float = 0.0,
    t_max: float = 10.0,
    n_interior: int = 1000,
    n_boundary: int = 240,
    n_ic: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Sample strictly interior collocation, IC, and zone-tagged surface BC points with normals."""
    rng = np.random.default_rng(seed)
    b = geometry.bounds

    def _sample_inside(target: int) -> np.ndarray:
        accepted: list[np.ndarray] = []
        collected = 0
        while collected < target:
            batch_n = max(target * 3, 256)
            xs = rng.uniform(b["x_min"], b["x_max"], size=batch_n)
            ys = rng.uniform(b["y_min"], b["y_max"], size=batch_n)
            pts = np.column_stack([xs, ys])
            mask = point_in_polygon(pts, geometry.polygon)
            valid = pts[mask]
            if len(valid) > 0:
                accepted.append(valid)
                collected += len(valid)
        return np.vstack(accepted)[:target]

    xy_int = _sample_inside(n_interior)
    t_int = rng.uniform(t_min, t_max, size=(n_interior, 1))

    xy_ic = _sample_inside(n_ic)
    t_ic = np.full((n_ic, 1), t_min)

    mids, normals, zones = _edge_normals_and_zones(geometry)
    edge_idx = rng.integers(0, len(mids), size=n_boundary)
    xy_bc = mids[edge_idx]
    n_bc = normals[edge_idx]
    z_bc = [zones[i] for i in edge_idx]
    t_bc = rng.uniform(t_min, t_max, size=(n_boundary, 1))

    return {
        "interior": {"xy": xy_int, "t": t_int},
        "ic": {"xy": xy_ic, "t": t_ic},
        "boundary": {"xy": xy_bc, "t": t_bc, "normals": n_bc, "zones": z_bc},
    }
