"""Simple parametric NACA 2412 turbine blade mesh generator for the 3D UI."""

import json
from pathlib import Path
import numpy as np

from ml.config import CHORD, SPAN


def naca2412_section(n_pts: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Return unit-chord (x, y) loop points around a closed NACA 2412 airfoil."""
    m, p, t = 0.02, 0.4, 0.12
    # Cosine spacing puts more points near the curved leading edge
    s = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_pts)))

    yt = 5.0 * t * (0.2969 * np.sqrt(s) - 0.1260 * s - 0.3516 * s**2 + 0.2843 * s**3 - 0.1036 * s**4)
    yc = np.where(s < p, (m / p**2) * (2 * p * s - s**2), (m / (1 - p) ** 2) * ((1 - 2 * p) + 2 * p * s - s**2))
    dyc = np.where(s < p, (2 * m / p**2) * (p - s), (2 * m / (1 - p) ** 2) * (p - s))
    theta = np.arctan(dyc)

    xu, yu = s - yt * np.sin(theta), yc + yt * np.cos(theta)
    xl, yl = s + yt * np.sin(theta), yc - yt * np.cos(theta)

    # Walk around loop: upper TE -> LE -> lower TE (skipping duplicate LE point)
    x_loop = np.concatenate([xu[::-1], xl[1:]])
    y_loop = np.concatenate([yu[::-1], yl[1:]])
    return x_loop, y_loop


def build_blade_mesh(n_pts: int = 40, n_span: int = 28) -> tuple[np.ndarray, np.ndarray]:
    """Generate 3D surface vertices (in mm for nice Three.js scale) and triangle indices."""
    x2d, y2d = naca2412_section(n_pts)
    n_ring = len(x2d)
    z_levels = np.linspace(0.0, SPAN, n_span)

    vertices = []
    faces = []

    for j, z in enumerate(z_levels):
        frac = z / SPAN
        c = CHORD * (1.0 - 0.28 * frac)         # linear taper: 100% -> 72%
        twist = np.deg2rad(28.0 * frac)         # linear twist: 0 deg -> 28 deg

        dx = c * (x2d - 0.25)                   # rotate around quarter-chord
        dy = c * y2d
        xr = dx * np.cos(twist) - dy * np.sin(twist)
        yr = dx * np.sin(twist) + dy * np.cos(twist)

        # Store in millimeters centered around span midpoint so the camera frames it easily
        ring = np.stack([xr * 1e3, yr * 1e3, np.full_like(xr, (z - 0.5 * SPAN) * 1e3)], axis=-1)
        vertices.append(ring)

        if j < n_span - 1:
            r0, r1 = j * n_ring, (j + 1) * n_ring
            for i in range(n_ring - 1):
                v00, v01, v10, v11 = r0 + i, r0 + i + 1, r1 + i, r1 + i + 1
                faces.append([v00, v01, v10])
                faces.append([v01, v11, v10])

    # Close root (j=0) and tip (j=n_span-1) with a simple center-point fan
    verts = np.vstack(vertices)
    for slice_idx, flip in [(0, False), (n_span - 1, True)]:
        ring_start = slice_idx * n_ring
        center_idx = len(verts)
        center = verts[ring_start : ring_start + n_ring].mean(axis=0, keepdims=True)
        verts = np.vstack([verts, center])
        for i in range(n_ring - 1):
            a, b = ring_start + i, ring_start + i + 1
            faces.append([center_idx, a, b] if flip else [center_idx, b, a])

    return np.round(verts, 4), np.asarray(faces, dtype=np.int32)


def export_mesh_json(out_path: str | Path = "web/public/blade_mesh.json") -> Path:
    """Write blade_mesh.json for the React Three Fiber viewer."""
    verts, faces = build_blade_mesh()
    payload = {
        "name": "NACA 2412 Turbine Blade",
        "units": "mm",
        "num_vertices": int(len(verts)),
        "num_faces": int(len(faces)),
        "vertices": verts.flatten().tolist(),
        "indices": faces.flatten().tolist(),
    }
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload), encoding="utf-8")
    return dest


if __name__ == "__main__":
    path = export_mesh_json()
    print(f"Saved {path}")
