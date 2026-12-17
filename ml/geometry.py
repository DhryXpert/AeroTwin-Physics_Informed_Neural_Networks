"""Simple parametric NACA 2412 turbine blade geometry & Three.js mesh exporter."""

import json
from pathlib import Path
import numpy as np

from ml.config import CHORD, H_STAR, SEED, SPAN, TAPER, TWIST_DEG


def naca2412_camber_thickness(s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (yc, dyc_ds, yt, sqrt_s_dyt_ds) for unit-chord s in [0, 1].

    Multiplying dy_t/ds by sqrt(s) avoids the 1/sqrt(s) singularity at the leading edge (s=0).
    """
    m, p, t = 0.02, 0.4, 0.12
    s_c = np.clip(s, 0.0, 1.0)
    sqrt_s = np.sqrt(s_c)

    yc = np.where(
        s_c < p,
        (m / p**2) * (2.0 * p * s_c - s_c**2),
        (m / (1.0 - p) ** 2) * ((1.0 - 2.0 * p) + 2.0 * p * s_c - s_c**2),
    )
    dyc = np.where(
        s_c < p,
        (2.0 * m / p**2) * (p - s_c),
        (2.0 * m / (1.0 - p) ** 2) * (p - s_c),
    )
    yt = 5.0 * t * (0.2969 * sqrt_s - 0.1260 * s_c - 0.3516 * s_c**2 + 0.2843 * s_c**3 - 0.1036 * s_c**4)
    sqrt_s_dyt = 5.0 * t * (
        0.14845 - 0.1260 * sqrt_s - 0.7032 * s_c * sqrt_s + 0.8529 * (s_c**2) * sqrt_s - 0.4144 * (s_c**3) * sqrt_s
    )
    return yc, dyc, yt, sqrt_s_dyt


def naca2412_section(n_pts: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Return unit-chord (x, y) loop points around a closed NACA 2412 airfoil."""
    s = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n_pts)))
    yc, dyc, yt, _ = naca2412_camber_thickness(s)
    theta = np.arctan(dyc)

    xu, yu = s - yt * np.sin(theta), yc + yt * np.cos(theta)
    xl, yl = s + yt * np.sin(theta), yc - yt * np.cos(theta)

    x_loop = np.concatenate([xu[::-1], xl[1:]])
    y_loop = np.concatenate([yu[::-1], yl[1:]])
    return x_loop, y_loop


def _global_to_local_star(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map dimensionless 3D coordinates (N, 3) to local airfoil frame (s, eta, z, chord, twist_rad)."""
    pts = np.atleast_2d(np.asarray(xyz, dtype=np.float64))
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    frac = np.clip(z / H_STAR, 0.0, 1.0)
    c = 1.0 - TAPER * frac
    beta = np.deg2rad(TWIST_DEG * frac)

    dx, dy = x - 0.25, y
    x_loc = dx * np.cos(beta) + dy * np.sin(beta)
    y_loc = -dx * np.sin(beta) + dy * np.cos(beta)
    s = x_loc / c + 0.25
    eta = y_loc / c
    return s, eta, z, c, beta


def local_star_to_global(s: np.ndarray, eta: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Map local airfoil (s, eta) and dimensionless span z in [0, H_STAR] to 3D (N, 3)."""
    frac = np.clip(z / H_STAR, 0.0, 1.0)
    c = 1.0 - TAPER * frac
    beta = np.deg2rad(TWIST_DEG * frac)

    dx_loc = c * (s - 0.25)
    dy_loc = c * eta
    x = 0.25 + dx_loc * np.cos(beta) - dy_loc * np.sin(beta)
    y = dx_loc * np.sin(beta) + dy_loc * np.cos(beta)
    return np.stack([x, y, z], axis=-1)


def blade_inside(xyz: np.ndarray, eps: float = 1.0e-5) -> np.ndarray:
    """Check whether dimensionless coordinates (N, 3) lie inside or on the NACA 2412 blade."""
    s, eta, z, _, _ = _global_to_local_star(xyz)
    yc, _, yt, _ = naca2412_camber_thickness(s)
    in_z = (z >= -eps) & (z <= H_STAR + eps)
    in_s = (s >= -eps) & (s <= 1.0 + eps)
    in_y = (eta >= yc - yt - eps) & (eta <= yc + yt + eps)
    return in_z & in_s & in_y


def blade_on_boundary(xyz: np.ndarray, tol: float = 1.0e-3) -> np.ndarray:
    """Check whether dimensionless coordinates (N, 3) lie on root, tip, or skin boundary."""
    s, eta, z, c, _ = _global_to_local_star(xyz)
    yc, _, yt, _ = naca2412_camber_thickness(s)
    in_blade = blade_inside(xyz, eps=tol)

    on_root_tip = (np.abs(z) <= tol) | (np.abs(z - H_STAR) <= tol)
    dist_u = np.abs(eta - (yc + yt)) * c
    dist_l = np.abs(eta - (yc - yt)) * c
    near_le = np.hypot(s, eta) * c <= tol
    on_skin = (dist_u <= tol) | (dist_l <= tol) | near_le
    return in_blade & (on_root_tip | on_skin)


def blade_boundary_normal(xyz: np.ndarray, tol: float = 1.0e-3) -> np.ndarray:
    """Compute 3D outward unit normals at dimensionless boundary points (N, 3)."""
    pts = np.atleast_2d(np.asarray(xyz, dtype=np.float64))
    s, eta, z, c, beta = _global_to_local_star(pts)
    yc, dyc, yt, sqrt_s_dyt = naca2412_camber_thickness(s)

    normals = np.zeros_like(pts)
    root_mask = np.abs(z) <= tol
    tip_mask = np.abs(z - H_STAR) <= tol
    skin_mask = ~(root_mask | tip_mask)

    normals[root_mask] = np.array([0.0, 0.0, -1.0])
    normals[tip_mask] = np.array([0.0, 0.0, 1.0])

    if np.any(skin_mask):
        sm = skin_mask
        s_m, eta_m, c_m, beta_m = s[sm], eta[sm], c[sm], beta[sm]
        sqrt_s = np.sqrt(np.clip(s_m, 0.0, 1.0))
        is_upper = np.abs(eta_m - (yc[sm] + yt[sm])) <= np.abs(eta_m - (yc[sm] - yt[sm]))

        # Singularity-free 2D normal components in the local slice frame
        sqrt_s_deta = np.where(
            is_upper,
            sqrt_s * dyc[sm] + sqrt_s_dyt[sm],
            sqrt_s * dyc[sm] - sqrt_s_dyt[sm],
        )
        nx_loc = np.where(is_upper, -sqrt_s_deta, sqrt_s_deta)
        ny_loc = np.where(is_upper, sqrt_s, -sqrt_s)

        cos_b, sin_b = np.cos(beta_m), np.sin(beta_m)
        nx = nx_loc * cos_b - ny_loc * sin_b
        ny = nx_loc * sin_b + ny_loc * cos_b

        # Account for spanwise twist & taper slope: n . (dx/dz, dy/dz, 1) = 0
        dc_dz = -TAPER / H_STAR
        dbeta_dz = np.deg2rad(TWIST_DEG) / H_STAR
        rx_loc, ry_loc = s_m - 0.25, eta_m
        vx_loc = dc_dz * rx_loc - c_m * dbeta_dz * ry_loc
        vy_loc = dc_dz * ry_loc + c_m * dbeta_dz * rx_loc
        vx = vx_loc * cos_b - vy_loc * sin_b
        vy = vx_loc * sin_b + vy_loc * cos_b
        nz = -(nx * vx + ny * vy)

        n_vec = np.stack([nx, ny, nz], axis=-1)
        normals[sm] = n_vec / np.maximum(np.linalg.norm(n_vec, axis=-1, keepdims=True), 1.0e-12)

    return normals


def build_blade_mesh(n_pts: int = 40, n_span: int = 28) -> tuple[np.ndarray, np.ndarray]:
    """Generate 3D surface vertices (in mm for nice Three.js scale) and triangle indices."""
    x2d, y2d = naca2412_section(n_pts)
    n_ring = len(x2d)
    z_levels = np.linspace(0.0, SPAN, n_span)

    vertices = []
    faces = []

    for j, z in enumerate(z_levels):
        frac = z / SPAN
        c = CHORD * (1.0 - TAPER * frac)
        twist = np.deg2rad(TWIST_DEG * frac)

        dx = c * (x2d - 0.25)
        dy = c * y2d
        xr = dx * np.cos(twist) - dy * np.sin(twist)
        yr = dx * np.sin(twist) + dy * np.cos(twist)

        ring = np.stack([xr * 1e3, yr * 1e3, np.full_like(xr, (z - 0.5 * SPAN) * 1e3)], axis=-1)
        vertices.append(ring)

        if j < n_span - 1:
            r0, r1 = j * n_ring, (j + 1) * n_ring
            for i in range(n_ring - 1):
                v00, v01, v10, v11 = r0 + i, r0 + i + 1, r1 + i, r1 + i + 1
                faces.append([v00, v01, v10])
                faces.append([v01, v11, v10])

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


def sample_collocation_points(
    n_interior: int = 2000,
    n_boundary: int = 1000,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample reproducible random interior and boundary points in dimensionless coords."""
    rng = np.random.default_rng(seed)

    # Interior points inside the blade
    u_in = rng.random((n_interior, 3))
    s_in = 0.5 * (1.0 - np.cos(np.pi * u_in[:, 0]))
    yc_in, _, yt_in, _ = naca2412_camber_thickness(s_in)
    eta_in = yc_in + (2.0 * u_in[:, 1] - 1.0) * yt_in
    z_in = u_in[:, 2] * H_STAR
    interior = local_star_to_global(s_in, eta_in, z_in)

    # Boundary points: 84% airfoil skin, 8% cooled root, 8% tip
    n_root = max(1, int(0.08 * n_boundary))
    n_tip = max(1, int(0.08 * n_boundary))
    n_skin = max(1, n_boundary - n_root - n_tip)

    u_sk = rng.random((n_skin, 2))
    s_sk = 0.5 * (1.0 - np.cos(np.pi * u_sk[:, 0]))
    yc_sk, _, yt_sk, _ = naca2412_camber_thickness(s_sk)
    upper = np.arange(n_skin) % 2 == 0
    eta_sk = np.where(upper, yc_sk + yt_sk, yc_sk - yt_sk)
    pts_skin = local_star_to_global(s_sk, eta_sk, u_sk[:, 1] * H_STAR)

    def _cap(count: int, z_val: float) -> np.ndarray:
        u_c = rng.random((count, 2))
        s_c = 0.5 * (1.0 - np.cos(np.pi * u_c[:, 0]))
        yc_c, _, yt_c, _ = naca2412_camber_thickness(s_c)
        eta_c = yc_c + (2.0 * u_c[:, 1] - 1.0) * yt_c
        return local_star_to_global(s_c, eta_c, np.full(count, z_val))

    boundary = np.vstack([pts_skin, _cap(n_root, 0.0), _cap(n_tip, H_STAR)])
    return interior, boundary


def export_collocation_json(
    out_path: str | Path = "web/public/collocation_points.json",
    n_interior: int = 2000,
    n_boundary: int = 1000,
    seed: int = SEED,
) -> Path:
    """Export random 3D collocation points (mm, aligned with blade_mesh.json) to JSON."""
    interior_star, boundary_star = sample_collocation_points(n_interior, n_boundary, seed)

    def _to_ui_mm(pts_star: np.ndarray) -> np.ndarray:
        centered = pts_star.copy()
        centered[:, 0] -= 0.25
        centered[:, 2] -= 0.5 * H_STAR
        return np.round(centered * (CHORD * 1e3), 4)

    int_mm = _to_ui_mm(interior_star)
    bnd_mm = _to_ui_mm(boundary_star)
    payload = {
        "name": "NACA 2412 Collocation Points",
        "units": "mm",
        "seed": int(seed),
        "num_interior": int(len(int_mm)),
        "num_boundary": int(len(bnd_mm)),
        "interior": int_mm.flatten().tolist(),
        "boundary": bnd_mm.flatten().tolist(),
    }
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload), encoding="utf-8")
    return dest


if __name__ == "__main__":
    mesh_path = export_mesh_json()
    colloc_path = export_collocation_json()
    print(f"Saved {mesh_path} and {colloc_path}")
