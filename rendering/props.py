"""props.py - Procedural 3D meshes for boutique clothes rack, hangers, and full-body mannequin."""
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
from config import RACK_HALF_W, RACK_ROD_Y, STUDIO_SPHERE_CENTER, STUDIO_SPHERE_RADIUS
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


def _loft_arm(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    r0: float,
    r1: float,
    r2: float,
    n_seg: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Loft a smoothly curved two-segment arm (shoulder -> elbow -> wrist) with no elbow kink."""
    pa = np.asarray(p0, float)
    pb = np.asarray(p1, float)
    pc = np.asarray(p2, float)

    # Quadratic Bezier blend near elbow for a natural smooth arm curve
    ts = np.linspace(0.0, 1.0, 22)
    centers: list[np.ndarray] = []
    radii: list[float] = []
    for t in ts:
        omt = 1.0 - t
        # Blend linear segments (80%) with quadratic Bezier (20%) for subtle organic elbow curve
        lin = (1.0 - 2.0 * t) * pa + (2.0 * t) * pb if t <= 0.5 else (2.0 - 2.0 * t) * pb + (2.0 * t - 1.0) * pc
        bez = (omt * omt) * pa + (2.0 * omt * t) * pb + (t * t) * pc
        centers.append(0.45 * lin + 0.55 * bez)
        rad = (1.0 - 2.0 * t) * r0 + (2.0 * t) * r1 if t <= 0.5 else (2.0 - 2.0 * t) * r1 + (2.0 * t - 1.0) * r2
        radii.append(float(rad))

    tangents: list[np.ndarray] = []
    for i in range(len(centers)):
        if i == 0:
            tangents.append(normalize(centers[1] - centers[0]))
        elif i == len(centers) - 1:
            tangents.append(normalize(centers[-1] - centers[-2]))
        else:
            tangents.append(normalize(centers[i + 1] - centers[i - 1]))

    theta = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    ct, st = np.cos(theta), np.sin(theta)
    rings: list[np.ndarray] = []

    # Shoulder hemisphere cap
    u0 = tangents[0]
    ref0 = np.array([0.0, 0.0, 1.0])
    e1_0 = normalize(np.cross(ref0, u0))
    e2_0 = np.cross(e1_0, u0)
    for k in range(3, 0, -1):
        ang = k * (np.pi / 2.0) / 4.0
        c_cap = centers[0] - np.sin(ang) * r0 * u0
        r_cap = np.cos(ang) * r0
        rings.append(c_cap + r_cap * (ct[:, None] * e1_0 + st[:, None] * e2_0))

    # Main arm rings
    for c_pt, rad, u in zip(centers, radii, tangents):
        e1 = normalize(np.cross(np.array([0.0, 0.0, 1.0]), u))
        e2 = np.cross(e1, u)
        rings.append(c_pt + rad * (ct[:, None] * e1 + st[:, None] * e2))

    # Wrist rounded end
    u_end = tangents[-1]
    e1_e = normalize(np.cross(np.array([0.0, 0.0, 1.0]), u_end))
    e2_e = np.cross(e1_e, u_end)
    for k in range(1, 3):
        ang = k * (np.pi / 2.0) / 3.0
        c_cap = centers[-1] + np.sin(ang) * r2 * u_end
        r_cap = np.cos(ang) * r2
        rings.append(c_cap + r_cap * (ct[:, None] * e1_e + st[:, None] * e2_e))

    return _loft_closed_rings(
        rings,
        cap_bottom=centers[0] - r0 * u0,
        cap_top=centers[-1] + r2 * u_end,
    )


def _loft_leg(side: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Loft a sculpted boutique leg + stylized foot resting flat on y=0.09."""
    # Knots: (y, cx, cz, rx, rz)
    leg_knots = [
        (1.94, side * 0.145, -0.010, 0.142, 0.148),  # hip socket
        (1.70, side * 0.155, -0.004, 0.132, 0.140),  # upper thigh
        (1.36, side * 0.168, 0.008, 0.106, 0.112),   # mid thigh
        (1.06, side * 0.175, 0.015, 0.088, 0.092),   # knee
        (0.76, side * 0.180, -0.008, 0.094, 0.102),  # upper calf
        (0.42, side * 0.182, -0.014, 0.072, 0.078),  # lower calf
        (0.18, side * 0.185, -0.015, 0.056, 0.062),  # ankle
    ]
    n_seg = 28
    theta = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    ct, st = np.cos(theta), np.sin(theta)
    rings: list[np.ndarray] = []

    # Build bottom-to-top so outward winding matches _loft_closed_rings
    for y, cx, cz, rx, rz in reversed(leg_knots):
        ring = np.column_stack([cx + rx * ct, np.full(n_seg, y), cz + rz * st])
        rings.append(ring)

    leg_mesh = _loft_closed_rings(
        rings,
        cap_bottom=np.array([side * 0.185, 0.17, -0.015]),
        cap_top=np.array([side * 0.145, 1.96, -0.010]),
    )

    # Sculpted minimalist smooth foot resting cleanly on podium top y = 0.09 (no boxy cube)
    foot_arch = xform(
        make_sphere(r=1.0, nlat=16, nlon=24),
        translate(side * 0.185, 0.125, 0.035) @ scale(0.062, 0.042, 0.135),
    )
    toe_cap = xform(
        make_sphere(r=1.0, nlat=14, nlon=20),
        translate(side * 0.185, 0.112, 0.115) @ scale(0.056, 0.026, 0.075),
    )
    return merge(leg_mesh, foot_arch, toe_cap)


def make_studio_cyclorama_mesh() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a seamless floor-cove-wall studio cyclorama with exact C1 analytical normals."""
    profile_yz: list[tuple[float, float, float, float]] = []  # (y, z, ny, nz)

    # Flat studio floor from front (+14) back to cove tangent (-1.8)
    for z in np.linspace(14.0, -1.8, 22):
        profile_yz.append((0.0, float(z), 1.0, 0.0))

    # Smooth quarter-circle cove (radius R=2.8) from floor to back wall
    r_cove = 2.8
    z_center = -1.8
    y_center = r_cove
    for phi in np.linspace(0.0, np.pi * 0.5, 34)[1:-1]:
        s, c = float(np.sin(phi)), float(np.cos(phi))
        y = y_center - r_cove * c
        z = z_center - r_cove * s
        profile_yz.append((y, z, c, s))

    # Seamless vertical cyclorama wall from y=2.8 up to y=15.0 at z=-4.6
    for y in np.linspace(r_cove, 15.0, 22):
        profile_yz.append((float(y), z_center - r_cove, 0.0, 1.0))

    xs = np.linspace(-18.0, 18.0, 32)
    nx = len(xs)
    np_pts = len(profile_yz)

    pos = np.zeros((nx * np_pts, 3), dtype=np.float64)
    nrm = np.zeros((nx * np_pts, 3), dtype=np.float64)
    for ix, x in enumerate(xs):
        base = ix * np_pts
        for ip, (y, z, ny, nz) in enumerate(profile_yz):
            pos[base + ip] = (x, y, z)
            nrm[base + ip] = (0.0, ny, nz)

    tris: list[tuple[int, int, int]] = []
    for ix in range(nx - 1):
        b0 = ix * np_pts
        b1 = (ix + 1) * np_pts
        for ip in range(np_pts - 1):
            i00, i10 = b0 + ip, b1 + ip
            i01, i11 = b0 + ip + 1, b1 + ip + 1
            tris.append((i00, i10, i11))
            tris.append((i00, i11, i01))

    return pos, nrm, np.asarray(tris, dtype=np.int32)


def make_clothes_rack_meshes() -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
]:
    """Return (rail_bar_mesh, suspension_rods_mesh, studio_sphere_mesh)."""
    # Sleek minimalist suspended matte-black hanging rail spanning across the studio frame
    rail_bar_mesh = _segment_cylinder(
        (-6.80, RACK_ROD_Y, 0.0),
        (6.80, RACK_ROD_Y, 0.0),
        r=0.024,
        n=28,
    )

    # Thin vertical ceiling suspension wires/rods & precision collars at +-RACK_HALF_W
    rod_parts = []
    for side in (-1.0, 1.0):
        x = side * RACK_HALF_W
        rod_parts.append(_segment_cylinder((x, RACK_ROD_Y, 0.0), (x, 8.5, 0.0), r=0.013, n=16))
        rod_parts.append(
            _segment_cylinder((x - 0.030, RACK_ROD_Y, 0.0), (x + 0.030, RACK_ROD_Y, 0.0), r=0.032, n=20)
        )
    suspension_rods_mesh = merge(*rod_parts)

    # Architectural matte-charcoal sphere prop resting on the studio floor
    studio_sphere_mesh = xform(
        make_sphere(r=STUDIO_SPHERE_RADIUS, nlat=40, nlon=72),
        translate(*STUDIO_SPHERE_CENTER),
    )
    return rail_bar_mesh, suspension_rods_mesh, studio_sphere_mesh


def make_hanger_meshes() -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]
]:
    """Return (hook_mesh, wood_body_mesh) for the sculpted matte-black boutique hanger."""
    # Slender curved matte-black wire hook wrapping over the suspended rail (r=0.024)
    hook_pts = []
    for deg in np.linspace(-30.0, 215.0, 16):
        rad = np.radians(deg)
        hook_pts.append((0.038 * np.cos(rad), 0.008 + 0.038 * np.sin(rad), 0.0))
    hook_parts = [
        _segment_cylinder(hook_pts[i], hook_pts[i + 1], r=0.010, n=10)
        for i in range(len(hook_pts) - 1)
    ]
    hook_parts.append(xform(make_sphere(r=0.011, nlat=8, nlon=12), translate(*hook_pts[0])))
    hook_parts.append(_segment_cylinder((0.0, -0.024, 0.0), (0.0, -0.165, 0.0), r=0.011, n=12))
    hook_mesh = merge(*hook_parts)

    # Sculpted flattened wishbone wooden hanger body arching cleanly inside collar & shoulders
    # Centerline spans x in [-0.285, +0.285] so collar peak (-0.165) shows in neckline while arms
    # stay safely below shoulder seams without poking through cloth.
    n_arc = 29
    xs = np.linspace(-0.285, 0.285, n_arc)
    u_abs = np.abs(xs) / 0.285
    ys = -0.165 - 0.190 * (u_abs ** 1.32)
    centers = np.column_stack([xs, ys, np.zeros_like(xs)])

    # Flattened sculpted cross-section (thicker vertical blade in center, tapered rounded wings)
    n_seg = 16
    theta = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    ct, st = np.cos(theta), np.sin(theta)
    rings: list[np.ndarray] = []

    for i in range(n_arc):
        if i == 0:
            t_vec = normalize(centers[1] - centers[0])
        elif i == n_arc - 1:
            t_vec = normalize(centers[-1] - centers[-2])
        else:
            t_vec = normalize(centers[i + 1] - centers[i - 1])
        # Ortho frame around tangent in XY plane
        up_perp = np.array([-t_vec[1], t_vec[0], 0.0], dtype=float)
        z_perp = np.array([0.0, 0.0, 1.0], dtype=float)
        peak_weight = float(np.exp(-((xs[i] / 0.085) ** 2)))
        r_v = 0.020 + 0.014 * peak_weight - 0.004 * u_abs[i]
        r_z = 0.013 + 0.004 * peak_weight
        rings.append(centers[i] + (r_v * ct[:, None]) * up_perp + (r_z * st[:, None]) * z_perp)

    wood_body_mesh = _loft_closed_rings(
        rings,
        cap_bottom=centers[0] - np.array([0.012, 0.006, 0.0]),
        cap_top=centers[-1] + np.array([0.012, -0.006, 0.0]),
    )
    return hook_mesh, wood_body_mesh


def make_hanger_mesh() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single-mesh hanger convenience wrapper."""
    hook_mesh, wood_mesh = make_hanger_meshes()
    return merge(hook_mesh, wood_mesh)


def make_mannequin_meshes() -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
]:
    """Return (mannequin_body_mesh, white_podium_mesh, brass_trim_mesh)."""
    prof = MannequinProfile()
    n_seg = 48
    theta = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    ct, st = np.cos(theta), np.sin(theta)

    # 1. Seamless sculpted torso + neck (pelvis y=1.82 to upper neck y=3.36)
    torso_rings: list[np.ndarray] = []
    rx0, rz0, z00, _, _, _ = prof.eval_torso(prof.y_min)
    for k in range(3, 0, -1):
        ang = k * (np.pi / 2.0) / 4.0
        scale_r = np.cos(ang)
        y_dome = prof.y_min - 0.055 * np.sin(ang)
        torso_rings.append(
            np.column_stack([rx0 * scale_r * ct, np.full(n_seg, y_dome), z00 + rz0 * scale_r * st])
        )

    ys = np.linspace(prof.y_min, prof.y_max, 50)
    rxs, rzs, z0s, _, _, _ = prof.eval_torso(ys)
    for y, rx, rz, z0 in zip(ys, rxs, rzs, z0s):
        torso_rings.append(np.column_stack([rx * ct, np.full(n_seg, y), z0 + rz * st]))

    torso_mesh = _loft_closed_rings(
        torso_rings,
        cap_bottom=np.array([0.0, prof.y_min - 0.055, z00]),
        cap_top=np.array([0.0, prof.y_max, 0.006]),
    )

    # 2. Sculpted minimalist head (chin -> jaw -> cheeks -> brow -> crown)
    n_h = 40
    th_h = np.linspace(0.0, 2.0 * np.pi, n_h, endpoint=False)
    ch, sh = np.cos(th_h), np.sin(th_h)
    ys_h = np.linspace(prof.head_y_knots[0], prof.head_y_knots[-1], 24)
    hrx, hrz, hz0 = prof.eval_head(ys_h)
    head_rings = [
        np.column_stack([rx * ch, np.full(n_h, y), z0 + rz * sh])
        for y, rx, rz, z0 in zip(ys_h, hrx, hrz, hz0)
    ]
    head_mesh = _loft_closed_rings(
        head_rings,
        cap_bottom=np.array([0.0, prof.head_y_knots[0] - 0.012, prof.head_z0_knots[0]]),
        cap_top=np.array([0.0, prof.head_y_knots[-1] + 0.012, prof.head_z0_knots[-1]]),
    )

    # 3. Articulated relaxed arms & sculpted hands
    ua_l, eb_l, _, r_sh, r_el, r_wr = (
        prof.upper_arm_left[0],
        prof.upper_arm_left[1],
        prof.forearm_left[1],
        prof.upper_arm_left[2],
        prof.upper_arm_left[3],
        prof.forearm_left[3],
    )
    arm_l_mesh = _loft_arm(ua_l, eb_l, prof.forearm_left[1], r_sh, r_el, r_wr)
    arm_r_mesh = _loft_arm(
        prof.upper_arm_right[0],
        prof.upper_arm_right[1],
        prof.forearm_right[1],
        r_sh,
        r_el,
        r_wr,
    )
    hl_c, hl_r = prof.hand_left
    hr_c, hr_r = prof.hand_right
    hand_l_mesh = xform(make_sphere(r=1.0, nlat=14, nlon=22), translate(*hl_c) @ scale(*hl_r))
    hand_r_mesh = xform(make_sphere(r=1.0, nlat=14, nlon=22), translate(*hr_c) @ scale(*hr_r))

    # 4. Full-body sculpted legs & stylized feet standing on podium (y = 0.09)
    leg_l_mesh = _loft_leg(-1.0)
    leg_r_mesh = _loft_leg(1.0)

    body_mesh = merge(
        torso_mesh,
        head_mesh,
        arm_l_mesh,
        arm_r_mesh,
        hand_l_mesh,
        hand_r_mesh,
        leg_l_mesh,
        leg_r_mesh,
    )

    # 5. Pure white stepped circular display podium + thin brushed-brass trim ring
    podium_bot = xform(make_cylinder(r=1.10, h=0.05, n=48), translate(0.0, 0.025, 0.0))
    podium_top = xform(make_cylinder(r=0.92, h=0.04, n=48), translate(0.0, 0.070, 0.0))
    white_podium_mesh = merge(podium_bot, podium_top)
    brass_trim_mesh = xform(make_cylinder(r=0.935, h=0.016, n=48), translate(0.0, 0.056, 0.0))

    return body_mesh, white_podium_mesh, brass_trim_mesh
