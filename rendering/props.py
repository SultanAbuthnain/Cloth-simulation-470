"""props.py - Procedural 3D meshes for the clothes rack, hangers, and sculpted mannequin."""
from __future__ import annotations

import numpy as np

from common import (
    make_cube,
    make_cylinder,
    make_sphere,
    merge,
    rotate,
    translate,
    xform,
)
from config import RACK_HALF_W, RACK_ROD_Y
from physics.collisions import MannequinProfile
from rendering.mesh import ClothMeshGeometry


def _segment_cylinder(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    r: float,
    n: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a cylinder mesh aligned from 3D point `a` to 3D point `b`."""
    va = np.asarray(a, dtype=float)
    vb = np.asarray(b, dtype=float)
    vec = vb - va
    length = float(np.linalg.norm(vec))
    mid = 0.5 * (va + vb)
    u = vec / max(length, 1e-8)
    y_axis = np.array([0.0, 1.0, 0.0], dtype=float)
    ax = np.cross(y_axis, u)
    ax_norm = float(np.linalg.norm(ax))
    if ax_norm > 1e-6:
        deg = float(np.degrees(np.arccos(np.clip(np.dot(y_axis, u), -1.0, 1.0))))
        rot = rotate(ax / ax_norm, deg)
    elif u[1] < 0.0:
        rot = rotate((1.0, 0.0, 0.0), 180.0)
    else:
        rot = np.eye(4)
    return xform(make_cylinder(r=r, h=length, n=n), translate(*mid) @ rot)


def _loft_closed_rings(
    rings: list[np.ndarray],
    cap_bottom: np.ndarray | None = None,
    cap_top: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Loft closed rings (n_seg, 3) into a smooth mesh with area-weighted vertex normals."""
    n_rings = len(rings)
    n_seg = len(rings[0])
    pts = np.vstack(rings).astype(np.float64)
    tris: list[tuple[int, int, int]] = []

    for r in range(n_rings - 1):
        b0 = r * n_seg
        b1 = (r + 1) * n_seg
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            i00, i10, i11, i01 = b0 + j, b1 + j, b1 + jn, b0 + jn
            tris.append((i00, i10, i11))
            tris.append((i00, i11, i01))

    if cap_bottom is not None:
        cb = len(pts)
        pts = np.vstack([pts, np.asarray(cap_bottom, dtype=np.float64).reshape(1, 3)])
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            tris.append((cb, j, jn))

    if cap_top is not None:
        ct = len(pts)
        pts = np.vstack([pts, np.asarray(cap_top, dtype=np.float64).reshape(1, 3)])
        b_top = (n_rings - 1) * n_seg
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            tris.append((ct, b_top + jn, b_top + j))

    idx = np.asarray(tris, dtype=np.int32)
    geom = ClothMeshGeometry.from_triangles(len(pts), idx)
    nrm = geom.compute_normals(pts).copy()
    return pts, nrm, idx


def _tapered_capsule_mesh(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    ra: float,
    rb: float,
    n_len: int = 12,
    n_seg: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a smooth tapered capsule mesh with hemispherical caps from `a` to `b`."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    axis = vb - va
    length = float(np.linalg.norm(axis))
    u = axis / max(length, 1e-8)

    ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(ref, u)
    e1 /= max(float(np.linalg.norm(e1)), 1e-8)
    e2 = np.cross(u, e1)

    theta = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    ct, st = np.cos(theta), np.sin(theta)
    rings: list[np.ndarray] = []

    # Start hemispherical cap (excluding pole)
    for k in range(4, 0, -1):
        ang = k * (np.pi / 2.0) / 5.0
        center = va - np.sin(ang) * ra * u
        rad = np.cos(ang) * ra
        rings.append(center + rad * (ct[:, None] * e1 + st[:, None] * e2))

    # Tapered shaft
    for s in np.linspace(0.0, 1.0, n_len):
        center = (1.0 - s) * va + s * vb
        rad = (1.0 - s) * ra + s * rb
        rings.append(center + rad * (ct[:, None] * e1 + st[:, None] * e2))

    # End hemispherical cap (excluding pole)
    for k in range(1, 5):
        ang = k * (np.pi / 2.0) / 5.0
        center = vb + np.sin(ang) * rb * u
        rad = np.cos(ang) * rb
        rings.append(center + rad * (ct[:, None] * e1 + st[:, None] * e2))

    return _loft_closed_rings(rings, cap_bottom=va - ra * u, cap_top=vb + rb * u)


def make_clothes_rack_meshes() -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]
]:
    """Return (metal_frame_mesh, white_base_feet_mesh) for the clothes rack."""
    rod = _segment_cylinder(
        (-RACK_HALF_W - 0.10, RACK_ROD_Y, 0.0),
        (RACK_HALF_W + 0.10, RACK_ROD_Y, 0.0),
        r=0.04,
        n=24,
    )
    left_post = _segment_cylinder(
        (-RACK_HALF_W, 0.08, 0.0), (-RACK_HALF_W, RACK_ROD_Y + 0.04, 0.0), r=0.045, n=20
    )
    right_post = _segment_cylinder(
        (RACK_HALF_W, 0.08, 0.0), (RACK_HALF_W, RACK_ROD_Y + 0.04, 0.0), r=0.045, n=20
    )
    cap_l = xform(
        make_sphere(r=0.055, nlat=12, nlon=20), translate(-RACK_HALF_W - 0.10, RACK_ROD_Y, 0.0)
    )
    cap_r = xform(
        make_sphere(r=0.055, nlat=12, nlon=20), translate(RACK_HALF_W + 0.10, RACK_ROD_Y, 0.0)
    )
    cap_tl = xform(
        make_sphere(r=0.055, nlat=12, nlon=20), translate(-RACK_HALF_W, RACK_ROD_Y + 0.04, 0.0)
    )
    cap_tr = xform(
        make_sphere(r=0.055, nlat=12, nlon=20), translate(RACK_HALF_W, RACK_ROD_Y + 0.04, 0.0)
    )
    metal_mesh = merge(rod, left_post, right_post, cap_l, cap_r, cap_tl, cap_tr)

    foot_l = xform(make_cube((0.14, 0.08, 1.35)), translate(-RACK_HALF_W, 0.04, 0.0))
    foot_r = xform(make_cube((0.14, 0.08, 1.35)), translate(RACK_HALF_W, 0.04, 0.0))
    bottom_bar = _segment_cylinder(
        (-RACK_HALF_W, 0.14, 0.0), (RACK_HALF_W, 0.14, 0.0), r=0.032, n=16
    )
    white_base_mesh = merge(foot_l, foot_r, bottom_bar)
    return metal_mesh, white_base_mesh


def make_hanger_mesh() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a coat hanger mesh centered at its hook point (0, 0, 0) on the rack rod."""
    hook_stem = _segment_cylinder((0.0, 0.05, 0.0), (0.0, -0.15, 0.0), r=0.017, n=12)
    hook_ring = xform(make_sphere(r=0.046, nlat=10, nlon=18), translate(0.0, 0.0, 0.0))
    shoulder_l = _segment_cylinder((0.0, -0.14, 0.0), (-0.39, -0.31, 0.0), r=0.020, n=12)
    shoulder_r = _segment_cylinder((0.0, -0.14, 0.0), (0.39, -0.31, 0.0), r=0.020, n=12)
    bottom_bar = _segment_cylinder((-0.39, -0.31, 0.0), (0.39, -0.31, 0.0), r=0.016, n=12)
    return merge(hook_stem, hook_ring, shoulder_l, shoulder_r, bottom_bar)


def make_mannequin_meshes() -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]
]:
    """Return sculpted (mannequin_body_mesh, white_stand_mesh) matching MannequinProfile."""
    prof = MannequinProfile()
    n_seg = 48
    theta = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    ct, st = np.cos(theta), np.sin(theta)

    # 1. Smooth lofted torso + rounded base dome
    torso_rings: list[np.ndarray] = []
    rx0, rz0, z00, _, _, _ = prof.eval_torso(prof.y_min)
    for k in range(3, 0, -1):
        ang = k * (np.pi / 2.0) / 4.0
        scale_r = np.cos(ang)
        y_dome = prof.y_min - 0.055 * np.sin(ang)
        ring = np.column_stack([rx0 * scale_r * ct, np.full(n_seg, y_dome), z00 + rz0 * scale_r * st])
        torso_rings.append(ring)

    ys = np.linspace(prof.y_min, prof.y_max, 42)
    rxs, rzs, z0s, _, _, _ = prof.eval_torso(ys)
    for y, rx, rz, z0 in zip(ys, rxs, rzs, z0s):
        ring = np.column_stack([rx * ct, np.full(n_seg, y), z0 + rz * st])
        torso_rings.append(ring)

    torso_mesh = _loft_closed_rings(
        torso_rings,
        cap_bottom=np.array([0.0, prof.y_min - 0.055, z00]),
        cap_top=np.array([0.0, prof.y_max, 0.0]),
    )

    # 2. Smooth lofted neck + sculpted studio head
    n_head_seg = 36
    th_h = np.linspace(0.0, 2.0 * np.pi, n_head_seg, endpoint=False)
    ch, sh = np.cos(th_h), np.sin(th_h)
    neck_head_rings: list[np.ndarray] = []

    # Neck column (y = 3.18 .. 3.45)
    a_n, b_n, ra_n, rb_n = prof.neck_capsule
    for s in np.linspace(0.0, 1.0, 8):
        yn = (1.0 - s) * a_n[1] + s * b_n[1]
        rn = (1.0 - s) * ra_n + s * rb_n
        neck_head_rings.append(np.column_stack([rn * ch, np.full(n_head_seg, yn), rn * sh]))

    # Sculpted oval head blended smoothly from neck (y = 3.48 .. 3.88)
    hc = prof.head_center
    hrx, hry, hrz = prof.head_radii
    for phi in np.linspace(-0.42 * np.pi, 0.48 * np.pi, 18):
        yh = hc[1] + hry * np.sin(phi)
        cf = np.cos(phi)
        rx_h = hrx * cf
        rz_h = hrz * cf
        # Subtle jawline taper at lower half
        neck_head_rings.append(
            np.column_stack([rx_h * ch, np.full(n_head_seg, yh), hc[2] + rz_h * sh])
        )

    head_top = np.array([0.0, hc[1] + hry, hc[2]], dtype=np.float64)
    neck_head_mesh = _loft_closed_rings(
        neck_head_rings,
        cap_bottom=np.array([0.0, a_n[1], 0.0]),
        cap_top=head_top,
    )

    # 3. Smooth tapered A-pose arms
    arm_l_mesh = _tapered_capsule_mesh(*prof.arm_left, n_len=12, n_seg=24)
    arm_r_mesh = _tapered_capsule_mesh(*prof.arm_right, n_len=12, n_seg=24)

    body_mesh = merge(torso_mesh, neck_head_mesh, arm_l_mesh, arm_r_mesh)

    # 4. Sleek white studio pedestal & chrome/white stand pole
    base_disc = xform(make_cylinder(r=0.62, h=0.05, n=42), translate(0.0, 0.025, 0.0))
    base_step = xform(make_cylinder(r=0.46, h=0.03, n=42), translate(0.0, 0.065, 0.0))
    base_collar = xform(make_cylinder(r=0.11, h=0.09, n=28), translate(0.0, 0.11, 0.0))
    stand_pole = _segment_cylinder((0.0, 0.08, 0.0), (0.0, 1.64, 0.0), r=0.038, n=24)
    stand_mesh = merge(base_disc, base_step, base_collar, stand_pole)
    return body_mesh, stand_mesh
