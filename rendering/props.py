from __future__ import annotations

import numpy as np

from common import make_cylinder, make_sphere, merge, normalize, rotate, scale, translate, xform
from config import RACK_HALF_W, RACK_ROD_Y, STUDIO_SPHERE_CENTER, STUDIO_SPHERE_RADIUS
from physics.collisions import MannequinProfile
from rendering.mesh import ClothMeshGeometry


def _segment_cylinder(a, b, r: float, n: int = 20):
    va, vb = np.asarray(a, float), np.asarray(b, float)
    vec = vb - va
    length = float(np.linalg.norm(vec))
    u = vec / max(length, 1e-8)
    y_axis = np.array([0.0, 1.0, 0.0])
    ax = np.cross(y_axis, u)
    ax_n = float(np.linalg.norm(ax))
    if ax_n > 1e-6:
        rot = rotate(ax / ax_n, float(np.degrees(np.arccos(np.clip(np.dot(y_axis, u), -1.0, 1.0)))))
    elif u[1] < 0.0:
        rot = rotate((1.0, 0.0, 0.0), 180.0)
    else:
        rot = np.eye(4)
    return xform(make_cylinder(r=r, h=length, n=n), translate(*(0.5 * (va + vb))) @ rot)


def _loft_closed_rings(rings: list[np.ndarray], cap_bottom=None, cap_top=None):
    n_rings, n_seg = len(rings), len(rings[0])
    pts = np.vstack(rings).astype(np.float64)
    tris = []
    for r in range(n_rings - 1):
        b0, b1 = r * n_seg, (r + 1) * n_seg
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            tris += [(b0 + j, b1 + j, b1 + jn), (b0 + j, b1 + jn, b0 + jn)]
    if cap_bottom is not None:
        cb = len(pts)
        pts = np.vstack([pts, np.asarray(cap_bottom, float).reshape(1, 3)])
        tris += [(cb, j, (j + 1) % n_seg) for j in range(n_seg)]
    if cap_top is not None:
        ct = len(pts)
        pts = np.vstack([pts, np.asarray(cap_top, float).reshape(1, 3)])
        bt = (n_rings - 1) * n_seg
        tris += [(ct, bt + (j + 1) % n_seg, bt + j) for j in range(n_seg)]
    idx = np.asarray(tris, dtype=np.int32)
    return pts, ClothMeshGeometry.from_triangles(len(pts), idx).compute_normals(pts).copy(), idx


def _loft_arm(p0, p1, p2, r0: float, r1: float, r2: float, n_seg: int = 24):
    pa, pb, pc = np.asarray(p0, float), np.asarray(p1, float), np.asarray(p2, float)
    centers, radii = [], []
    for t in np.linspace(0.0, 1.0, 22):
        omt = 1.0 - t
        lin = (1 - 2*t)*pa + (2*t)*pb if t <= 0.5 else (2 - 2*t)*pb + (2*t - 1)*pc
        bez = omt*omt*pa + 2*omt*t*pb + t*t*pc
        centers.append(0.45 * lin + 0.55 * bez)
        radii.append(float((1 - 2*t)*r0 + 2*t*r1 if t <= 0.5 else (2 - 2*t)*r1 + (2*t - 1)*r2))

    tangents = [normalize(centers[1] - centers[0])] + [normalize(centers[i + 1] - centers[i - 1]) for i in range(1, len(centers) - 1)] + [normalize(centers[-1] - centers[-2])]
    th = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    ct, st = np.cos(th)[:, None], np.sin(th)[:, None]
    ref = np.array([0.0, 0.0, 1.0])

    def frame(u):
        e1 = normalize(np.cross(ref, u))
        return e1, np.cross(e1, u)

    e1_0, e2_0 = frame(tangents[0])
    rings = [centers[0] - np.sin(a) * r0 * tangents[0] + np.cos(a) * r0 * (ct * e1_0 + st * e2_0) for a in np.linspace(3*np.pi/8, np.pi/8, 3)]
    for c_pt, rad, u in zip(centers, radii, tangents):
        e1, e2 = frame(u)
        rings.append(c_pt + rad * (ct * e1 + st * e2))
    e1_e, e2_e = frame(tangents[-1])
    rings += [centers[-1] + np.sin(a) * r2 * tangents[-1] + np.cos(a) * r2 * (ct * e1_e + st * e2_e) for a in (np.pi/6, np.pi/3)]
    return _loft_closed_rings(rings, cap_bottom=centers[0] - r0 * tangents[0], cap_top=centers[-1] + r2 * tangents[-1])


def _loft_leg(side: float):
    knots = [
        (0.18, side*0.185, -0.015, 0.056, 0.062), (0.42, side*0.182, -0.014, 0.072, 0.078),
        (0.76, side*0.180, -0.008, 0.094, 0.102), (1.06, side*0.175, 0.015, 0.088, 0.092),
        (1.36, side*0.168, 0.008, 0.106, 0.112),  (1.70, side*0.155, -0.004, 0.132, 0.140),
        (1.94, side*0.145, -0.010, 0.142, 0.148),
    ]
    th = np.linspace(0.0, 2.0 * np.pi, 28, endpoint=False)
    ct, st = np.cos(th), np.sin(th)
    rings = [np.column_stack([cx + rx * ct, np.full(28, y), cz + rz * st]) for y, cx, cz, rx, rz in knots]
    leg = _loft_closed_rings(rings, cap_bottom=(side*0.185, 0.17, -0.015), cap_top=(side*0.145, 1.96, -0.010))
    foot = xform(make_sphere(1.0, 16, 24), translate(side * 0.185, 0.125, 0.035) @ scale(0.062, 0.042, 0.135))
    toe = xform(make_sphere(1.0, 14, 20), translate(side * 0.185, 0.112, 0.115) @ scale(0.056, 0.026, 0.075))
    return merge(leg, foot, toe)


def make_studio_cyclorama_mesh():
    prof = [(0.0, float(z), 1.0, 0.0) for z in np.linspace(14.0, -1.8, 22)]
    r_cove, zc = 2.8, -1.8
    for phi in np.linspace(0.0, np.pi * 0.5, 34)[1:-1]:
        s, c = float(np.sin(phi)), float(np.cos(phi))
        prof.append((r_cove - r_cove * c, zc - r_cove * s, c, s))
    prof += [(float(y), zc - r_cove, 0.0, 1.0) for y in np.linspace(r_cove, 15.0, 22)]

    xs = np.linspace(-18.0, 18.0, 32)
    nx, np_pts = len(xs), len(prof)
    pos, nrm = np.zeros((nx * np_pts, 3)), np.zeros((nx * np_pts, 3))
    pa = np.asarray(prof)
    for ix, x in enumerate(xs):
        b = ix * np_pts
        pos[b : b + np_pts, 0] = x
        pos[b : b + np_pts, 1:] = pa[:, :2]
        nrm[b : b + np_pts, 1:] = pa[:, 2:]

    tris = [(ix*np_pts + ip, (ix+1)*np_pts + ip, (ix+1)*np_pts + ip + 1) for ix in range(nx - 1) for ip in range(np_pts - 1)]
    tris += [(ix*np_pts + ip, (ix+1)*np_pts + ip + 1, ix*np_pts + ip + 1) for ix in range(nx - 1) for ip in range(np_pts - 1)]
    return pos, nrm, np.asarray(tris, dtype=np.int32)


def make_clothes_rack_meshes():
    rail = _segment_cylinder((-6.80, RACK_ROD_Y, 0.0), (6.80, RACK_ROD_Y, 0.0), r=0.024, n=28)
    rods = []
    for side in (-1.0, 1.0):
        x = side * RACK_HALF_W
        rods.append(_segment_cylinder((x, RACK_ROD_Y, 0.0), (x, 8.5, 0.0), r=0.013, n=16))
        rods.append(_segment_cylinder((x - 0.030, RACK_ROD_Y, 0.0), (x + 0.030, RACK_ROD_Y, 0.0), r=0.032, n=20))
    sphere = xform(make_sphere(r=STUDIO_SPHERE_RADIUS, nlat=40, nlon=72), translate(*STUDIO_SPHERE_CENTER))
    return rail, merge(*rods), sphere


def make_hanger_meshes():
    degs = np.radians(np.linspace(-30.0, 215.0, 16))
    hpts = [(0.038 * float(np.cos(a)), 0.008 + 0.038 * float(np.sin(a)), 0.0) for a in degs]
    hook = merge(
        *[_segment_cylinder(hpts[i], hpts[i + 1], r=0.010, n=10) for i in range(len(hpts) - 1)],
        xform(make_sphere(0.011, 8, 12), translate(*hpts[0])),
        _segment_cylinder((0.0, -0.024, 0.0), (0.0, -0.165, 0.0), r=0.011, n=12),
    )
    xs = np.linspace(-0.285, 0.285, 29)
    u_abs = np.abs(xs) / 0.285
    centers = np.column_stack([xs, -0.165 - 0.190 * (u_abs ** 1.32), np.zeros_like(xs)])
    th = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    ct, st = np.cos(th)[:, None], np.sin(th)[:, None]
    rings = []
    for i in range(len(xs)):
        tv = normalize(centers[min(i + 1, 28)] - centers[max(i - 1, 0)])
        up_p = np.array([-tv[1], tv[0], 0.0])
        pw = float(np.exp(-((xs[i] / 0.085) ** 2)))
        rv, rz = 0.020 + 0.014 * pw - 0.004 * u_abs[i], 0.013 + 0.004 * pw
        rings.append(centers[i] + (rv * ct) * up_p + (rz * st) * np.array([0.0, 0.0, 1.0]))
    wood = _loft_closed_rings(rings, cap_bottom=centers[0] - np.array([0.012, 0.006, 0.0]), cap_top=centers[-1] + np.array([0.012, -0.006, 0.0]))
    return hook, wood


def make_mannequin_meshes():
    p = MannequinProfile()
    th = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
    ct, st = np.cos(th), np.sin(th)
    rx0, rz0, z00, *_ = p.eval_torso(p.y_min)
    t_rings = [np.column_stack([rx0 * np.cos(a) * ct, np.full(48, p.y_min - 0.055 * np.sin(a)), z00 + rz0 * np.cos(a) * st]) for a in np.linspace(3*np.pi/8, np.pi/8, 3)]
    rxs, rzs, z0s, *_ = p.eval_torso(np.linspace(p.y_min, p.y_max, 50))
    t_rings += [np.column_stack([rx * ct, np.full(48, y), z0 + rz * st]) for y, rx, rz, z0 in zip(np.linspace(p.y_min, p.y_max, 50), rxs, rzs, z0s)]
    torso = _loft_closed_rings(t_rings, cap_bottom=(0.0, p.y_min - 0.055, z00), cap_top=(0.0, p.y_max, 0.006))

    th_h = np.linspace(0.0, 2.0 * np.pi, 40, endpoint=False)
    ch, sh = np.cos(th_h), np.sin(th_h)
    ysh = np.linspace(p.head_y_knots[0], p.head_y_knots[-1], 24)
    hrx, hrz, hz0 = p.eval_head(ysh)
    head = _loft_closed_rings(
        [np.column_stack([rx * ch, np.full(40, y), z0 + rz * sh]) for y, rx, rz, z0 in zip(ysh, hrx, hrz, hz0)],
        cap_bottom=(0.0, p.head_y_knots[0] - 0.012, p.head_z0_knots[0]),
        cap_top=(0.0, p.head_y_knots[-1] + 0.012, p.head_z0_knots[-1]),
    )

    arm_l = _loft_arm(p.upper_arm_left[0], p.upper_arm_left[1], p.forearm_left[1], p.upper_arm_left[2], p.upper_arm_left[3], p.forearm_left[3])
    arm_r = _loft_arm(p.upper_arm_right[0], p.upper_arm_right[1], p.forearm_right[1], p.upper_arm_left[2], p.upper_arm_left[3], p.forearm_left[3])
    hand_l = xform(make_sphere(1.0, 14, 22), translate(*p.hand_left[0]) @ scale(*p.hand_left[1]))
    hand_r = xform(make_sphere(1.0, 14, 22), translate(*p.hand_right[0]) @ scale(*p.hand_right[1]))
    body = merge(torso, head, arm_l, arm_r, hand_l, hand_r, _loft_leg(-1.0), _loft_leg(1.0))

    podium = merge(xform(make_cylinder(1.10, 0.05, 48), translate(0.0, 0.025, 0.0)), xform(make_cylinder(0.92, 0.04, 48), translate(0.0, 0.070, 0.0)))
    trim = xform(make_cylinder(0.935, 0.016, 48), translate(0.0, 0.056, 0.0))
    return body, podium, trim
