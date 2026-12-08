"""collisions.py - Sphere, capsule, full-body mannequin profile, and floor colliders."""
from __future__ import annotations

import numpy as np

from config import RACK_HALF_W, RACK_ROD_Y, STUDIO_SPHERE_CENTER, STUDIO_SPHERE_RADIUS


def _pchip_slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute monotone-preserving C1 PCHIP derivatives d[i] = dy/dx at knots."""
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
        if mk[k - 1] * mk[k] <= 0.0:
            d[k] = 0.0
        else:
            w1 = 2.0 * h[k] + h[k - 1]
            w2 = h[k] + 2.0 * h[k - 1]
            d[k] = (w1 + w2) / (w1 / mk[k - 1] + w2 / mk[k])

    d[0] = ((2.0 * h[0] + h[1]) * mk[0] - h[0] * mk[1]) / (h[0] + h[1])
    if d[0] * mk[0] <= 0.0:
        d[0] = 0.0
    elif abs(d[0]) > 3.0 * abs(mk[0]):
        d[0] = 3.0 * mk[0]

    d[-1] = ((2.0 * h[-1] + h[-2]) * mk[-1] - h[-1] * mk[-2]) / (h[-1] + h[-2])
    if d[-1] * mk[-1] <= 0.0:
        d[-1] = 0.0
    elif abs(d[-1]) > 3.0 * abs(mk[-1]):
        d[-1] = 3.0 * mk[-1]
    return d


def _eval_pchip_table(
    y: float | np.ndarray,
    y_knots: np.ndarray,
    vals: np.ndarray,
    slopes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate C1 cubic Hermite spline and derivative on clamped y."""
    yv = np.atleast_1d(np.clip(np.asarray(y, dtype=np.float64), y_knots[0], y_knots[-1]))
    idx = np.clip(np.searchsorted(y_knots, yv, side="right") - 1, 0, len(y_knots) - 2)

    y0 = y_knots[idx]
    y1 = y_knots[idx + 1]
    h = y1 - y0
    t = (yv - y0) / h
    t2 = t * t
    t3 = t2 * t

    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2

    dh00 = (6.0 * t2 - 6.0 * t) / h
    dh10 = 3.0 * t2 - 4.0 * t + 1.0
    dh01 = (-6.0 * t2 + 6.0 * t) / h
    dh11 = 3.0 * t2 - 2.0 * t

    v0, v1 = vals[idx], vals[idx + 1]
    s0, s1 = slopes[idx], slopes[idx + 1]
    val = h00 * v0 + h10 * h * s0 + h01 * v1 + h11 * h * s1
    dval = dh00 * v0 + dh10 * s0 + dh01 * v1 + dh11 * s1
    return val, dval


class MannequinProfile:
    """Single source of truth for the full-body sculpted boutique mannequin and collider."""

    def __init__(self) -> None:
        # Seamless torso + neck C1 profile from pelvis (y=1.82) to upper neck (y=3.36)
        knots = np.array(
            [
                [1.82, 0.275, 0.165, -0.010],
                [1.96, 0.305, 0.180, -0.012],
                [2.18, 0.250, 0.150, -0.010],
                [2.36, 0.232, 0.145, -0.008],
                [2.62, 0.278, 0.175, 0.010],
                [2.84, 0.320, 0.195, 0.022],
                [3.02, 0.365, 0.158, 0.008],
                [3.10, 0.295, 0.135, 0.002],
                [3.17, 0.155, 0.115, 0.000],
                [3.24, 0.102, 0.102, 0.000],
                [3.44, 0.092, 0.095, 0.008],
            ],
            dtype=np.float64,
        )
        self.y_knots = knots[:, 0]
        self.rx_knots = knots[:, 1]
        self.rz_knots = knots[:, 2]
        self.z0_knots = knots[:, 3]

        self._drx = _pchip_slopes(self.y_knots, self.rx_knots)
        self._drz = _pchip_slopes(self.y_knots, self.rz_knots)
        self._dz0 = _pchip_slopes(self.y_knots, self.z0_knots)

        self.y_min = float(self.y_knots[0])
        self.y_max = float(self.y_knots[-1])

        # Sculpted head knots (chin y=3.35 up to crown y=3.78)
        h_knots = np.array(
            [
                [3.35, 0.058, 0.072, 0.048],
                [3.42, 0.112, 0.132, 0.036],
                [3.50, 0.142, 0.158, 0.025],
                [3.60, 0.152, 0.172, 0.012],
                [3.70, 0.130, 0.152, -0.002],
                [3.78, 0.045, 0.055, -0.006],
            ],
            dtype=np.float64,
        )
        self.head_y_knots = h_knots[:, 0]
        self.head_rx_knots = h_knots[:, 1]
        self.head_rz_knots = h_knots[:, 2]
        self.head_z0_knots = h_knots[:, 3]
        self._hdrx = _pchip_slopes(self.head_y_knots, self.head_rx_knots)
        self._hdrz = _pchip_slopes(self.head_y_knots, self.head_rz_knots)
        self._hdz0 = _pchip_slopes(self.head_y_knots, self.head_z0_knots)

        self.head_center = np.array([0.0, 3.57, 0.015], dtype=np.float64)
        self.head_radii = np.array([0.152, 0.215, 0.172], dtype=np.float64)

        # Natural relaxed boutique arms (~32 deg outward pose) with connected hands
        self.upper_arm_left = ((-0.355, 2.98, 0.00), (-0.70, 2.44, -0.02), 0.095, 0.074)
        self.upper_arm_right = ((0.355, 2.98, 0.00), (0.70, 2.44, -0.02), 0.095, 0.074)
        self.forearm_left = ((-0.70, 2.44, -0.02), (-0.80, 1.90, 0.04), 0.074, 0.054)
        self.forearm_right = ((0.70, 2.44, -0.02), (0.80, 1.90, 0.04), 0.074, 0.054)
        self.arm_left = self.upper_arm_left
        self.arm_right = self.upper_arm_right
        self.hand_left = ((-0.815, 1.835, 0.048), (0.040, 0.095, 0.056))
        self.hand_right = ((0.815, 1.835, 0.048), (0.040, 0.095, 0.056))

        # Full-body sculpted leg capsules (hip y=1.92 down to ankle y=0.16 on podium y=0.09)
        self.thigh_left = ((-0.145, 1.92, -0.010), (-0.175, 1.06, 0.015), 0.145, 0.092)
        self.thigh_right = ((0.145, 1.92, -0.010), (0.175, 1.06, 0.015), 0.145, 0.092)
        self.calf_left = ((-0.175, 1.06, 0.015), (-0.185, 0.18, -0.015), 0.090, 0.058)
        self.calf_right = ((0.175, 1.06, 0.015), (0.185, 0.18, -0.015), 0.090, 0.058)

    def eval_torso(
        self, y: float | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate C1 cubic Hermite torso+neck radii, z-offset, and y-derivatives."""
        y_arr = np.asarray(y, dtype=np.float64)
        scalar = y_arr.ndim == 0
        rx, drx = _eval_pchip_table(y_arr, self.y_knots, self.rx_knots, self._drx)
        rz, drz = _eval_pchip_table(y_arr, self.y_knots, self.rz_knots, self._drz)
        z0, dz0 = _eval_pchip_table(y_arr, self.y_knots, self.z0_knots, self._dz0)
        if scalar:
            return rx[0], rz[0], z0[0], drx[0], drz[0], dz0[0]
        return rx, rz, z0, drx, drz, dz0

    def eval_head(
        self, y: float | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate sculpted head cross-sections along y."""
        y_arr = np.asarray(y, dtype=np.float64)
        scalar = y_arr.ndim == 0
        rx, _ = _eval_pchip_table(y_arr, self.head_y_knots, self.head_rx_knots, self._hdrx)
        rz, _ = _eval_pchip_table(y_arr, self.head_y_knots, self.head_rz_knots, self._hdrz)
        z0, _ = _eval_pchip_table(y_arr, self.head_y_knots, self.head_z0_knots, self._hdz0)
        if scalar:
            return rx[0], rz[0], z0[0]
        return rx, rz, z0

    def signed_clearance(self, pts: np.ndarray) -> np.ndarray:
        """Approximate minimum signed distance from 3D points to the visual mannequin surface."""
        pts = np.asarray(pts, dtype=np.float64)
        min_clear = np.full(len(pts), np.inf, dtype=np.float64)

        in_torso = (pts[:, 1] >= self.y_min - 0.04) & (pts[:, 1] <= self.y_max + 0.01)
        if np.any(in_torso):
            tp = pts[in_torso]
            rx, rz, z0, _, _, _ = self.eval_torso(tp[:, 1])
            dx = tp[:, 0]
            dz = tp[:, 2] - z0
            ell = np.sqrt((dx / rx) ** 2 + (dz / rz) ** 2)
            t_clear = (ell - 1.0) * np.minimum(rx, rz)
            below = tp[:, 1] < self.y_min
            if np.any(below):
                t_clear[below] = np.maximum(t_clear[below], self.y_min - tp[below, 1])
            min_clear[in_torso] = np.minimum(min_clear[in_torso], t_clear)

        capsules = (
            self.upper_arm_left,
            self.upper_arm_right,
            self.forearm_left,
            self.forearm_right,
            self.thigh_left,
            self.thigh_right,
        )
        for a, b, ra, rb in capsules:
            va = np.asarray(a, dtype=np.float64)
            vb = np.asarray(b, dtype=np.float64)
            ab = vb - va
            t = np.clip(((pts - va) @ ab) / float(np.dot(ab, ab)), 0.0, 1.0)
            closest = va + t[:, None] * ab
            r_t = (1.0 - t) * ra + t * rb
            c_clear = np.linalg.norm(pts - closest, axis=1) - r_t
            min_clear = np.minimum(min_clear, c_clear)

        rel_h = (pts - self.head_center) / self.head_radii
        h_clear = (np.linalg.norm(rel_h, axis=1) - 1.0) * float(np.min(self.head_radii))
        min_clear = np.minimum(min_clear, h_clear)
        return min_clear


class CollisionSystem:
    """Resolves particle collisions against a single sphere and flat floor plane."""

    def __init__(
        self,
        sphere_center: tuple[float, float, float] = (0.0, 1.65, 0.0),
        sphere_radius: float = 0.85,
        sphere_margin: float = 0.03,
        sphere_friction: float = 0.35,
        floor_y: float = 0.0,
        floor_margin: float = 0.015,
        floor_friction: float = 0.50,
    ) -> None:
        self.sphere_center = np.asarray(sphere_center, dtype=np.float64)
        self.sphere_radius = float(sphere_radius)
        self.sphere_margin = float(sphere_margin)
        self.sphere_friction = float(sphere_friction)

        self.floor_y = float(floor_y)
        self.floor_margin = float(floor_margin)
        self.floor_friction = float(floor_friction)

    def resolve(
        self,
        pos: np.ndarray,
        prev_pos: np.ndarray,
        inv_mass: np.ndarray,
        apply_friction: bool = True,
    ) -> None:
        """Project free particles out of sphere and floor, optionally applying friction."""
        free = inv_mass > 0.0

        r_col = self.sphere_radius + self.sphere_margin
        rel = pos - self.sphere_center
        dist = np.linalg.norm(rel, axis=1)
        sphere_hit = free & (dist < r_col)
        if np.any(sphere_hit):
            hit_rel = rel[sphere_hit]
            hit_dist = dist[sphere_hit]
            nrm = np.where(
                hit_dist[:, None] > 1e-8,
                hit_rel / np.maximum(hit_dist[:, None], 1e-8),
                np.array([[0.0, 1.0, 0.0]], dtype=np.float64),
            )
            pos[sphere_hit] = self.sphere_center + nrm * r_col

            if apply_friction:
                disp = pos[sphere_hit] - prev_pos[sphere_hit]
                vn = np.sum(disp * nrm, axis=1, keepdims=True)
                vt = disp - vn * nrm
                new_disp = (1.0 - self.sphere_friction) * vt + np.maximum(vn, 0.0) * nrm
                prev_pos[sphere_hit] = pos[sphere_hit] - new_disp

        y_min = self.floor_y + self.floor_margin
        floor_hit = free & (pos[:, 1] < y_min)
        if np.any(floor_hit):
            pos[floor_hit, 1] = y_min
            if apply_friction:
                disp = pos[floor_hit] - prev_pos[floor_hit]
                disp[:, 0] *= 1.0 - self.floor_friction
                disp[:, 2] *= 1.0 - self.floor_friction
                disp[:, 1] = np.maximum(disp[:, 1], 0.0)
                prev_pos[floor_hit] = pos[floor_hit] - disp

    def clamp_point(self, point: np.ndarray) -> np.ndarray:
        """Clamp a single 3D point above the floor and outside the collision sphere."""
        out = np.asarray(point, dtype=np.float64).copy()
        out[1] = max(out[1], self.floor_y + self.floor_margin)

        rel = out - self.sphere_center
        r_col = self.sphere_radius + self.sphere_margin
        dist = float(np.linalg.norm(rel))
        if dist < r_col:
            nrm = rel / dist if dist > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
            out = self.sphere_center + nrm * r_col
        return out


class BodyCollider:
    """Composite analytical torso + tapered capsule + sphere + floor collider."""

    def __init__(
        self,
        torso_profile: MannequinProfile | None = None,
        spheres: list[tuple[tuple[float, float, float], float]] | None = None,
        tapered_capsules: list[
            tuple[tuple[float, float, float], tuple[float, float, float], float, float]
        ]
        | None = None,
        margin: float = 0.040,
        body_friction: float = 0.45,
        floor_y: float = 0.0,
        floor_margin: float = 0.015,
        floor_friction: float = 0.55,
    ) -> None:
        self.torso_profile = torso_profile
        self.spheres = [(np.asarray(c, dtype=np.float64), float(r)) for c, r in (spheres or [])]
        self.tapered_capsules = [
            (np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64), float(ra), float(rb))
            for a, b, ra, rb in (tapered_capsules or [])
        ]
        self.margin = float(margin)
        self.body_friction = float(body_friction)
        self.floor_y = float(floor_y)
        self.floor_margin = float(floor_margin)
        self.floor_friction = float(floor_friction)

    def _apply_surface_friction(
        self,
        pos: np.ndarray,
        prev_pos: np.ndarray,
        hit_mask: np.ndarray,
        nrm: np.ndarray,
    ) -> None:
        disp = pos[hit_mask] - prev_pos[hit_mask]
        vn = np.sum(disp * nrm, axis=1, keepdims=True)
        vt = disp - vn * nrm
        new_disp = (1.0 - self.body_friction) * vt + np.maximum(vn, 0.0) * nrm
        prev_pos[hit_mask] = pos[hit_mask] - new_disp

    def _resolve_torso(
        self,
        pos: np.ndarray,
        prev_pos: np.ndarray,
        free: np.ndarray,
        apply_friction: bool,
    ) -> None:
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
        ex = rx + m
        ez = rz + m
        dx = bp[:, 0]
        dz = bp[:, 2] - z0
        ell2 = (dx / ex) ** 2 + (dz / ez) ** 2
        hit_local = ell2 < 1.0
        if not np.any(hit_local):
            return

        hit_idx = band_idx[hit_local]
        hx = dx[hit_local]
        hz = dz[hit_local]
        hex_ = ex[hit_local]
        hez_ = ez[hit_local]
        hdrx = drx[hit_local]
        hdrz = drz[hit_local]
        hdz0 = dz0[hit_local]
        hell2 = ell2[hit_local]

        gx = 2.0 * hx / (hex_ * hex_)
        gz = 2.0 * hz / (hez_ * hez_)
        gy = (
            -2.0 * (hx * hx) / (hex_**3) * hdrx
            - 2.0 * (hz * hz) / (hez_**3) * hdrz
            - 2.0 * hz / (hez_ * hez_) * hdz0
        )
        grad = np.stack([gx, gy, gz], axis=1)
        gnorm = np.linalg.norm(grad, axis=1, keepdims=True)
        nrm = np.where(
            gnorm > 1e-8,
            grad / np.maximum(gnorm, 1e-8),
            np.array([[0.0, 0.0, 1.0]], dtype=np.float64),
        )
        step_dist = np.clip((1.0 - hell2) / np.maximum(gnorm[:, 0], 1e-8), 0.0, 0.20)
        pos[hit_idx] += nrm * step_dist[:, None]

        bp2 = pos[hit_idx]
        rx2, rz2, z02, _, _, _ = prof.eval_torso(np.clip(bp2[:, 1], prof.y_min, prof.y_max))
        ex2 = rx2 + m
        ez2 = rz2 + m
        dx2 = bp2[:, 0]
        dz2 = bp2[:, 2] - z02
        ell_after = np.sqrt((dx2 / ex2) ** 2 + (dz2 / ez2) ** 2)
        still = ell_after < 1.0
        if np.any(still):
            scale_out = 1.0 / np.maximum(ell_after[still], 1e-6)
            pos[hit_idx[still], 0] = dx2[still] * scale_out
            pos[hit_idx[still], 2] = z02[still] + dz2[still] * scale_out

        if apply_friction:
            hit_mask = np.zeros(len(pos), dtype=bool)
            hit_mask[hit_idx] = True
            self._apply_surface_friction(pos, prev_pos, hit_mask, nrm)

    def resolve(
        self,
        pos: np.ndarray,
        prev_pos: np.ndarray,
        inv_mass: np.ndarray,
        apply_friction: bool = True,
    ) -> None:
        """Project free particles outside analytical torso, spheres, capsules, and floor."""
        free = inv_mass > 0.0

        self._resolve_torso(pos, prev_pos, free, apply_friction)

        for center, radius in self.spheres:
            r_col = radius + self.margin
            rel = pos - center
            dist = np.linalg.norm(rel, axis=1)
            hit = free & (dist < r_col)
            if np.any(hit):
                h_rel = rel[hit]
                h_dist = dist[hit]
                nrm = np.where(
                    h_dist[:, None] > 1e-8,
                    h_rel / np.maximum(h_dist[:, None], 1e-8),
                    np.array([[0.0, 1.0, 0.0]], dtype=np.float64),
                )
                pos[hit] = center + nrm * r_col
                if apply_friction:
                    self._apply_surface_friction(pos, prev_pos, hit, nrm)

        for a, b, ra, rb in self.tapered_capsules:
            ab = b - a
            ab_len_sq = float(np.dot(ab, ab))
            if ab_len_sq < 1e-12:
                continue
            t = np.clip(((pos - a) @ ab) / ab_len_sq, 0.0, 1.0)
            closest = a + t[:, None] * ab
            r_col = (1.0 - t) * ra + t * rb + self.margin
            rel = pos - closest
            dist = np.linalg.norm(rel, axis=1)
            hit = free & (dist < r_col)
            if np.any(hit):
                h_rel = rel[hit]
                h_dist = dist[hit]
                nrm = np.where(
                    h_dist[:, None] > 1e-8,
                    h_rel / np.maximum(h_dist[:, None], 1e-8),
                    np.array([[0.0, 0.0, 1.0]], dtype=np.float64),
                )
                pos[hit] = closest[hit] + nrm * r_col[hit, None]
                if apply_friction:
                    self._apply_surface_friction(pos, prev_pos, hit, nrm)

        y_min = self.floor_y + self.floor_margin
        floor_hit = free & (pos[:, 1] < y_min)
        if np.any(floor_hit):
            pos[floor_hit, 1] = y_min
            if apply_friction:
                disp = pos[floor_hit] - prev_pos[floor_hit]
                disp[:, 0] *= 1.0 - self.floor_friction
                disp[:, 2] *= 1.0 - self.floor_friction
                disp[:, 1] = np.maximum(disp[:, 1], 0.0)
                prev_pos[floor_hit] = pos[floor_hit] - disp

    def clamp_point(self, point: np.ndarray) -> np.ndarray:
        """Clamp a single 3D point above the floor and outside the body collider."""
        p = np.asarray(point, dtype=np.float64).reshape(1, 3).copy()
        prev = p.copy()
        inv_m = np.array([1.0], dtype=np.float64)
        self.resolve(p, prev, inv_m, apply_friction=False)
        return p[0]


def make_mannequin_collider() -> BodyCollider:
    """Create an exact analytical + capsule collider matching MannequinProfile."""
    prof = MannequinProfile()
    capsules = [
        prof.upper_arm_left,
        prof.upper_arm_right,
        prof.forearm_left,
        prof.forearm_right,
        prof.thigh_left,
        prof.thigh_right,
    ]
    spheres = [(tuple(prof.head_center), float(np.max(prof.head_radii)))]
    return BodyCollider(
        torso_profile=prof,
        spheres=spheres,
        tapered_capsules=capsules,
        margin=0.047,
        body_friction=0.45,
    )


def make_rack_collider() -> BodyCollider:
    """Create a BodyCollider for the studio floor, architectural sphere, and suspension rods."""
    capsules = [
        ((-RACK_HALF_W, RACK_ROD_Y, 0.0), (-RACK_HALF_W, 8.0, 0.0), 0.025, 0.025),
        ((RACK_HALF_W, RACK_ROD_Y, 0.0), (RACK_HALF_W, 8.0, 0.0), 0.025, 0.025),
    ]
    spheres = [(STUDIO_SPHERE_CENTER, STUDIO_SPHERE_RADIUS)]
    return BodyCollider(spheres=spheres, tapered_capsules=capsules, margin=0.02, body_friction=0.35)
