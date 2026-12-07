"""props.py - Procedural 3D meshes for the clothes rack, hangers, and mannequin."""
from __future__ import annotations

import numpy as np

from common import (
    make_cube,
    make_cylinder,
    make_sphere,
    merge,
    normalize,
    rotate,
    scale,
    translate,
    xform,
)
from config import RACK_HALF_W, RACK_ROD_Y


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


def make_clothes_rack_meshes() -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return (metal_frame_mesh, white_base_feet_mesh) for the clothes rack."""
    # Top hanging rod + vertical uprights + end caps
    rod = _segment_cylinder((-RACK_HALF_W - 0.10, RACK_ROD_Y, 0.0), (RACK_HALF_W + 0.10, RACK_ROD_Y, 0.0), r=0.04, n=24)
    left_post = _segment_cylinder((-RACK_HALF_W, 0.08, 0.0), (-RACK_HALF_W, RACK_ROD_Y + 0.04, 0.0), r=0.045, n=20)
    right_post = _segment_cylinder((RACK_HALF_W, 0.08, 0.0), (RACK_HALF_W, RACK_ROD_Y + 0.04, 0.0), r=0.045, n=20)
    cap_l = xform(make_sphere(r=0.055, nlat=12, nlon=20), translate(-RACK_HALF_W - 0.10, RACK_ROD_Y, 0.0))
    cap_r = xform(make_sphere(r=0.055, nlat=12, nlon=20), translate(RACK_HALF_W + 0.10, RACK_ROD_Y, 0.0))
    cap_tl = xform(make_sphere(r=0.055, nlat=12, nlon=20), translate(-RACK_HALF_W, RACK_ROD_Y + 0.04, 0.0))
    cap_tr = xform(make_sphere(r=0.055, nlat=12, nlon=20), translate(RACK_HALF_W, RACK_ROD_Y + 0.04, 0.0))
    metal_mesh = merge(rod, left_post, right_post, cap_l, cap_r, cap_tl, cap_tr)

    # White sled feet + lower stabilizer bar
    foot_l = xform(make_cube((0.14, 0.08, 1.35)), translate(-RACK_HALF_W, 0.04, 0.0))
    foot_r = xform(make_cube((0.14, 0.08, 1.35)), translate(RACK_HALF_W, 0.04, 0.0))
    bottom_bar = _segment_cylinder((-RACK_HALF_W, 0.14, 0.0), (RACK_HALF_W, 0.14, 0.0), r=0.032, n=16)
    white_base_mesh = merge(foot_l, foot_r, bottom_bar)
    return metal_mesh, white_base_mesh


def make_hanger_mesh() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a coat hanger mesh centered at its hook point (0, 0, 0) on the rack rod."""
    hook_stem = _segment_cylinder((0.0, 0.05, 0.0), (0.0, -0.15, 0.0), r=0.018, n=12)
    hook_ring = xform(make_sphere(r=0.048, nlat=10, nlon=18), translate(0.0, 0.0, 0.0))
    shoulder_l = _segment_cylinder((0.0, -0.14, 0.0), (-0.44, -0.32, 0.0), r=0.022, n=12)
    shoulder_r = _segment_cylinder((0.0, -0.14, 0.0), (0.44, -0.32, 0.0), r=0.022, n=12)
    bottom_bar = _segment_cylinder((-0.44, -0.32, 0.0), (0.44, -0.32, 0.0), r=0.018, n=12)
    return merge(hook_stem, hook_ring, shoulder_l, shoulder_r, bottom_bar)


def make_mannequin_meshes() -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return (mannequin_body_mesh, white_stand_mesh) matching make_mannequin_collider()."""
    parts = [
        # Pelvis / hips
        xform(make_sphere(r=0.22, nlat=16, nlon=28), translate(-0.17, 1.84, 0.0)),
        xform(make_sphere(r=0.23, nlat=16, nlon=28), translate(0.0, 1.84, 0.0)),
        xform(make_sphere(r=0.22, nlat=16, nlon=28), translate(0.17, 1.84, 0.0)),
        # Waist
        xform(make_sphere(r=0.20, nlat=16, nlon=28), translate(-0.12, 2.22, 0.0)),
        xform(make_sphere(r=0.21, nlat=16, nlon=28), translate(0.0, 2.22, 0.0)),
        xform(make_sphere(r=0.20, nlat=16, nlon=28), translate(0.12, 2.22, 0.0)),
        # Chest / ribcage
        xform(make_sphere(r=0.24, nlat=18, nlon=32), translate(-0.18, 2.72, 0.01)),
        xform(make_sphere(r=0.25, nlat=18, nlon=32), translate(0.0, 2.74, 0.03)),
        xform(make_sphere(r=0.24, nlat=18, nlon=32), translate(0.18, 2.72, 0.01)),
        # Torso core
        _segment_cylinder((0.0, 1.85, 0.0), (0.0, 3.00, 0.0), r=0.22, n=28),
        # Shoulders
        xform(make_sphere(r=0.17, nlat=14, nlon=24), translate(-0.37, 3.00, 0.0)),
        xform(make_sphere(r=0.18, nlat=14, nlon=24), translate(-0.20, 3.04, 0.0)),
        xform(make_sphere(r=0.18, nlat=14, nlon=24), translate(0.20, 3.04, 0.0)),
        xform(make_sphere(r=0.17, nlat=14, nlon=24), translate(0.37, 3.00, 0.0)),
        # A-pose upper arms & rounded arm ends
        _segment_cylinder((-0.40, 2.98, 0.0), (-1.04, 2.44, 0.0), r=0.105, n=20),
        _segment_cylinder((0.40, 2.98, 0.0), (1.04, 2.44, 0.0), r=0.105, n=20),
        xform(make_sphere(r=0.105, nlat=12, nlon=20), translate(-1.04, 2.44, 0.0)),
        xform(make_sphere(r=0.105, nlat=12, nlon=20), translate(1.04, 2.44, 0.0)),
        # Neck & sculpted oval head
        _segment_cylinder((0.0, 3.12, 0.0), (0.0, 3.44, 0.0), r=0.10, n=20),
        xform(make_sphere(r=1.0, nlat=20, nlon=36), translate(0.0, 3.68, 0.0) @ scale(0.16, 0.20, 0.17)),
    ]
    body_mesh = merge(*parts)

    # White pedestal base + stand pole
    base_disc = xform(make_cylinder(r=0.72, h=0.08, n=36), translate(0.0, 0.04, 0.0))
    base_collar = xform(make_cylinder(r=0.16, h=0.12, n=24), translate(0.0, 0.12, 0.0))
    stand_pole = _segment_cylinder((0.0, 0.12, 0.0), (0.0, 1.72, 0.0), r=0.06, n=20)
    stand_mesh = merge(base_disc, base_collar, stand_pole)
    return body_mesh, stand_mesh
