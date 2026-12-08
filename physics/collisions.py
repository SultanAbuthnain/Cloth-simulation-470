from __future__ import annotations

import numpy as np

from config import RACK_HALF_W, RACK_ROD_Y, STUDIO_SPHERE_CENTER, STUDIO_SPHERE_RADIUS


def _pchip_slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    n = len(x)
    d = np.zeros(n, dtype=np.float64)
    if n < 2:
        return d
    h = np.diff(x)
    mk = np.diff(y) / h
    if n == 2:
        d[:] = mk[0]
        return d
    for k in range(1, n - 1):
        if mk[k - 1] * mk[k] > 0.0:
            w1, w2 = 2.0 * h[k] + h[k - 1], h[k] + 2.0 * h[k - 1]
            d[k] = (w1 + w2) / (w1 / mk[k - 1] + w2 / mk[k])
    for end, i0, i1, s in ((0, 0, 1, 0), (-1, -1, -2, -1)):
        d[end] = ((2.0 * h[i0] + h[i1]) * mk[i0] - h[i0] * mk[i1]) / (h[i0] + h[i1])
        if d[end] * mk[s] <= 0.0:
            d[end] = 0.0
        elif abs(d[end]) > 3.0 * abs(mk[s]):
            d[end] = 3.0 * mk[s]
    return d


def _eval_pchip(y, y_knots: np.ndarray, vals: np.ndarray, slopes: np.ndarray):
    yv = np.atleast_1d(np.clip(np.asarray(y, dtype=np.float64), y_knots[0], y_knots[-1]))
    idx = np.clip(np.searchsorted(y_knots, yv, side="right") - 1, 0, len(y_knots) - 2)
    h = y_knots[idx + 1] - y_knots[idx]
    t = (yv - y_knots[idx]) / h
    t2 = t * t
    t3 = t2 * t
    v0, v1, s0, s1 = vals[idx], vals[idx + 1], slopes[idx], slopes[idx + 1]
    val = (2*t3 - 3*t2 + 1) * v0 + (t3 - 2*t2 + t) * h * s0 + (-2*t3 + 3*t2) * v1 + (t3 - t2) * h * s1
    dval = ((6*t2 - 6*t) / h) * v0 + (3*t2 - 4*t + 1) * s0 + ((-6*t2 + 6*t) / h) * v1 + (3*t2 - 2*t) * s1
    return val, dval


class MannequinProfile:
    def __init__(self) -> None:
        knots = np.array([
            [1.82, 0.275, 0.165, -0.010], [1.96, 0.305, 0.180, -0.012],
            [2.18, 0.250, 0.150, -0.010], [2.36, 0.232, 0.145, -0.008],
            [2.62, 0.278, 0.175, 0.010],  [2.84, 0.320, 0.195, 0.022],
            [3.02, 0.365, 0.158, 0.008],  [3.10, 0.295, 0.135, 0.002],
            [3.17, 0.155, 0.115, 0.000],  [3.24, 0.102, 0.102, 0.000],
            [3.44, 0.092, 0.095, 0.008],
        ], dtype=np.float64)
        self.y_knots, self.rx_knots, self.rz_knots, self.z0_knots = knots.T
        self._drx = _pchip_slopes(self.y_knots, self.rx_knots)
        self._drz = _pchip_slopes(self.y_knots, self.rz_knots)
        self._dz0 = _pchip_slopes(self.y_knots, self.z0_knots)
        self.y_min, self.y_max = float(self.y_knots[0]), float(self.y_knots[-1])

        hk = np.array([
            [3.35, 0.058, 0.072, 0.048], [3.42, 0.112, 0.132, 0.036],
            [3.50, 0.142, 0.158, 0.025], [3.60, 0.152, 0.172, 0.012],
            [3.70, 0.130, 0.152, -0.002], [3.78, 0.045, 0.055, -0.006],
        ], dtype=np.float64)
        self.head_y_knots, self.head_rx_knots, self.head_rz_knots, self.head_z0_knots = hk.T
        self._hdrx = _pchip_slopes(self.head_y_knots, self.head_rx_knots)
        self._hdrz = _pchip_slopes(self.head_y_knots, self.head_rz_knots)
        self._hdz0 = _pchip_slopes(self.head_y_knots, self.head_z0_knots)

        self.head_center = np.array([0.0, 3.57, 0.015], dtype=np.float64)
        self.head_radii = np.array([0.152, 0.215, 0.172], dtype=np.float64)
        self.upper_arm_left = ((-0.355, 2.98, 0.00), (-0.70, 2.44, -0.02), 0.095, 0.074)
        self.upper_arm_right = ((0.355, 2.98, 0.00), (0.70, 2.44, -0.02), 0.095, 0.074)
        self.forearm_left = ((-0.70, 2.44, -0.02), (-0.80, 1.90, 0.04), 0.074, 0.054)
        self.forearm_right = ((0.70, 2.44, -0.02), (0.80, 1.90, 0.04), 0.074, 0.054)
        self.hand_left = ((-0.815, 1.835, 0.048), (0.040, 0.095, 0.056))
        self.hand_right = ((0.815, 1.835, 0.048), (0.040, 0.095, 0.056))
        self.thigh_left = ((-0.145, 1.92, -0.010), (-0.175, 1.06, 0.015), 0.145, 0.092)
        self.thigh_right = ((0.145, 1.92, -0.010), (0.175, 1.06, 0.015), 0.145, 0.092)

    def eval_torso(self, y):
        y_arr = np.asarray(y, dtype=np.float64)
        rx, drx = _eval_pchip(y_arr, self.y_knots, self.rx_knots, self._drx)
        rz, drz = _eval_pchip(y_arr, self.y_knots, self.rz_knots, self._drz)
        z0, dz0 = _eval_pchip(y_arr, self.y_knots, self.z0_knots, self._dz0)
        if y_arr.ndim == 0:
            return rx[0], rz[0], z0[0], drx[0], drz[0], dz0[0]
        return rx, rz, z0, drx, drz, dz0

    def eval_head(self, y):
        y_arr = np.asarray(y, dtype=np.float64)
        rx, _ = _eval_pchip(y_arr, self.head_y_knots, self.head_rx_knots, self._hdrx)
        rz, _ = _eval_pchip(y_arr, self.head_y_knots, self.head_rz_knots, self._hdrz)
        z0, _ = _eval_pchip(y_arr, self.head_y_knots, self.head_z0_knots, self._hdz0)
        if y_arr.ndim == 0:
            return rx[0], rz[0], z0[0]
        return rx, rz, z0

    def signed_clearance(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float64)
        clr = np.full(len(pts), np.inf, dtype=np.float64)
        in_t = (pts[:, 1] >= self.y_min - 0.04) & (pts[:, 1] <= self.y_max + 0.01)
        if np.any(in_t):
            tp = pts[in_t]
            rx, rz, z0, _, _, _ = self.eval_torso(tp[:, 1])
            tc = (np.sqrt((tp[:, 0] / rx) ** 2 + ((tp[:, 2] - z0) / rz) ** 2) - 1.0) * np.minimum(rx, rz)
            below = tp[:, 1] < self.y_min
            if np.any(below):
                tc[below] = np.maximum(tc[below], self.y_min - tp[below, 1])
            clr[in_t] = np.minimum(clr[in_t], tc)

        for a, b, ra, rb in (self.upper_arm_left, self.upper_arm_right, self.forearm_left, self.forearm_right, self.thigh_left, self.thigh_right):
            va, vb = np.asarray(a, float), np.asarray(b, float)
            ab = vb - va
            t = np.clip(((pts - va) @ ab) / float(np.dot(ab, ab)), 0.0, 1.0)
            clr = np.minimum(clr, np.linalg.norm(pts - (va + t[:, None] * ab), axis=1) - ((1.0 - t) * ra + t * rb))

        hc = (np.linalg.norm((pts - self.head_center) / self.head_radii, axis=1) - 1.0) * float(np.min(self.head_radii))
        return np.minimum(clr, hc)


class BodyCollider:
    def __init__(
        self,
        torso_profile: MannequinProfile | None = None,
        spheres: list | None = None,
        tapered_capsules: list | None = None,
        margin: float = 0.040,
        body_friction: float = 0.45,
        floor_y: float = 0.0,
        floor_margin: float = 0.015,
        floor_friction: float = 0.55,
    ) -> None:
        self.torso_profile = torso_profile
        self.spheres = [(np.asarray(c, dtype=np.float64), float(r)) for c, r in (spheres or [])]
        self.tapered_capsules = [(np.asarray(a, float), np.asarray(b, float), float(ra), float(rb)) for a, b, ra, rb in (tapered_capsules or [])]
        self.margin = float(margin)
        self.body_friction = float(body_friction)
        self.floor_y = float(floor_y)
        self.floor_margin = float(floor_margin)
        self.floor_friction = float(floor_friction)

    def _friction(self, pos: np.ndarray, prev_pos: np.ndarray, hit: np.ndarray, nrm: np.ndarray) -> None:
        disp = pos[hit] - prev_pos[hit]
        vn = np.sum(disp * nrm, axis=1, keepdims=True)
        prev_pos[hit] = pos[hit] - ((1.0 - self.body_friction) * (disp - vn * nrm) + np.maximum(vn, 0.0) * nrm)

    def _resolve_torso(self, pos: np.ndarray, prev_pos: np.ndarray, free: np.ndarray, apply_friction: bool) -> None:
        prof = self.torso_profile
        if prof is None:
            return
        m = self.margin
        in_band = free & (pos[:, 1] >= prof.y_min - m) & (pos[:, 1] <= prof.y_max + m)
        if not np.any(in_band):
            return
        band_idx = np.flatnonzero(in_band)
        bp = pos[band_idx]
        rx, rz, z0, drx, drz, dz0 = prof.eval_torso(np.clip(bp[:, 1], prof.y_min, prof.y_max))
        ex, ez = rx + m, rz + m
        dx, dz = bp[:, 0], bp[:, 2] - z0
        ell2 = (dx / ex) ** 2 + (dz / ez) ** 2
        hl = ell2 < 1.0
        if not np.any(hl):
            return

        hi, hx, hz, hex_, hez_ = band_idx[hl], dx[hl], dz[hl], ex[hl], ez[hl]
        grad = np.stack([
            2.0 * hx / (hex_ ** 2),
            -2.0 * (hx ** 2) / (hex_ ** 3) * drx[hl] - 2.0 * (hz ** 2) / (hez_ ** 3) * drz[hl] - 2.0 * hz / (hez_ ** 2) * dz0[hl],
            2.0 * hz / (hez_ ** 2),
        ], axis=1)
        gn = np.linalg.norm(grad, axis=1, keepdims=True)
        nrm = np.where(gn > 1e-8, grad / np.maximum(gn, 1e-8), np.array([[0.0, 0.0, 1.0]]))
        pos[hi] += nrm * np.clip((1.0 - ell2[hl]) / np.maximum(gn[:, 0], 1e-8), 0.0, 0.20)[:, None]

        bp2 = pos[hi]
        rx2, rz2, z02, _, _, _ = prof.eval_torso(np.clip(bp2[:, 1], prof.y_min, prof.y_max))
        dx2, dz2 = bp2[:, 0], bp2[:, 2] - z02
        ell_a = np.sqrt((dx2 / (rx2 + m)) ** 2 + (dz2 / (rz2 + m)) ** 2)
        still = ell_a < 1.0
        if np.any(still):
            sc = 1.0 / np.maximum(ell_a[still], 1e-6)
            pos[hi[still], 0] = dx2[still] * sc
            pos[hi[still], 2] = z02[still] + dz2[still] * sc

        if apply_friction:
            mask = np.zeros(len(pos), dtype=bool)
            mask[hi] = True
            self._friction(pos, prev_pos, mask, nrm)

    def resolve(self, pos: np.ndarray, prev_pos: np.ndarray, inv_mass: np.ndarray, apply_friction: bool = True) -> None:
        free = inv_mass > 0.0
        self._resolve_torso(pos, prev_pos, free, apply_friction)

        for center, radius in self.spheres:
            r_col = radius + self.margin
            rel = pos - center
            dist = np.linalg.norm(rel, axis=1)
            hit = free & (dist < r_col)
            if np.any(hit):
                d = dist[hit, None]
                nrm = np.where(d > 1e-8, rel[hit] / np.maximum(d, 1e-8), np.array([[0.0, 1.0, 0.0]]))
                pos[hit] = center + nrm * r_col
                if apply_friction:
                    self._friction(pos, prev_pos, hit, nrm)

        for a, b, ra, rb in self.tapered_capsules:
            ab = b - a
            ab2 = float(np.dot(ab, ab))
            if ab2 < 1e-12:
                continue
            t = np.clip(((pos - a) @ ab) / ab2, 0.0, 1.0)
            closest = a + t[:, None] * ab
            r_col = (1.0 - t) * ra + t * rb + self.margin
            rel = pos - closest
            dist = np.linalg.norm(rel, axis=1)
            hit = free & (dist < r_col)
            if np.any(hit):
                d = dist[hit, None]
                nrm = np.where(d > 1e-8, rel[hit] / np.maximum(d, 1e-8), np.array([[0.0, 0.0, 1.0]]))
                pos[hit] = closest[hit] + nrm * r_col[hit, None]
                if apply_friction:
                    self._friction(pos, prev_pos, hit, nrm)

        y_min = self.floor_y + self.floor_margin
        fhit = free & (pos[:, 1] < y_min)
        if np.any(fhit):
            pos[fhit, 1] = y_min
            if apply_friction:
                disp = pos[fhit] - prev_pos[fhit]
                disp[:, (0, 2)] *= 1.0 - self.floor_friction
                disp[:, 1] = np.maximum(disp[:, 1], 0.0)
                prev_pos[fhit] = pos[fhit] - disp

    def clamp_point(self, point: np.ndarray) -> np.ndarray:
        p = np.asarray(point, dtype=np.float64).reshape(1, 3).copy()
        self.resolve(p, p.copy(), np.array([1.0]), apply_friction=False)
        return p[0]


class CollisionSystem(BodyCollider):
    def __init__(
        self,
        sphere_center=(0.0, 1.65, 0.0),
        sphere_radius: float = 0.85,
        sphere_margin: float = 0.03,
        sphere_friction: float = 0.35,
        floor_y: float = 0.0,
        floor_margin: float = 0.015,
        floor_friction: float = 0.50,
    ) -> None:
        super().__init__(
            spheres=[(sphere_center, sphere_radius)],
            margin=sphere_margin,
            body_friction=sphere_friction,
            floor_y=floor_y,
            floor_margin=floor_margin,
            floor_friction=floor_friction,
        )
        self.sphere_center = self.spheres[0][0]
        self.sphere_radius = self.spheres[0][1]
        self.sphere_margin = self.margin


def make_mannequin_collider() -> BodyCollider:
    p = MannequinProfile()
    capsules = [p.upper_arm_left, p.upper_arm_right, p.forearm_left, p.forearm_right, p.thigh_left, p.thigh_right]
    return BodyCollider(p, [(tuple(p.head_center), float(np.max(p.head_radii)))], capsules, margin=0.047, body_friction=0.45)


def make_rack_collider() -> BodyCollider:
    capsules = [
        ((-RACK_HALF_W, RACK_ROD_Y, 0.0), (-RACK_HALF_W, 8.0, 0.0), 0.025, 0.025),
        ((RACK_HALF_W, RACK_ROD_Y, 0.0), (RACK_HALF_W, 8.0, 0.0), 0.025, 0.025),
    ]
    return BodyCollider(spheres=[(STUDIO_SPHERE_CENTER, STUDIO_SPHERE_RADIUS)], tapered_capsules=capsules, margin=0.02, body_friction=0.35)
