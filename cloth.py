"""cloth.py - Verlet cloth physics, Jacobi distance solver, collisions, and picking.

Allowed stack only: Python 3.10+, numpy, and common.py.
"""
from __future__ import annotations

import numpy as np

from common import normalize


class ClothSimulation:
    """Real-time W x H Verlet cloth with Jacobi relaxation and sphere/floor collisions."""

    def __init__(
        self,
        grid_w: int = 32,
        grid_h: int = 32,
        width: float = 4.0,
        height: float = 4.0,
        top_y: float = 4.0,
        init_tilt_deg: float = 25.0,
        fixed_dt: float = 1.0 / 60.0,
        damping: float = 0.992,
        gravity: tuple[float, float, float] = (0.0, -9.81, 0.0),
        jacobi_iters: int = 8,
        stiff_struct: float = 1.0,
        stiff_shear: float = 0.85,
        stiff_bend: float = 0.35,
        sphere_center: tuple[float, float, float] = (0.0, 1.65, 0.0),
        sphere_radius: float = 0.85,
        sphere_margin: float = 0.03,
        sphere_friction: float = 0.35,
        floor_y: float = 0.0,
        floor_margin: float = 0.015,
        floor_friction: float = 0.50,
        wind_enabled: bool = False,
        wind_dir: tuple[float, float, float] = (0.15, 0.10, 1.0),
        wind_strength: float = 14.0,
    ) -> None:
        if grid_w < 3 or grid_h < 3:
            raise ValueError("grid_w and grid_h must be at least 3 for bend constraints")

        self.grid_w = int(grid_w)
        self.grid_h = int(grid_h)
        self.width = float(width)
        self.height = float(height)
        self.top_y = float(top_y)
        self.init_tilt_deg = float(init_tilt_deg)
        self.fixed_dt = float(fixed_dt)
        self.damping = float(damping)
        self.gravity = np.asarray(gravity, dtype=np.float64)
        self.jacobi_iters = int(jacobi_iters)

        self.stiff_struct = float(stiff_struct)
        self.stiff_shear = float(stiff_shear)
        self.stiff_bend = float(stiff_bend)

        self.sphere_center = np.asarray(sphere_center, dtype=np.float64)
        self.sphere_radius = float(sphere_radius)
        self.sphere_margin = float(sphere_margin)
        self.sphere_friction = float(sphere_friction)

        self.floor_y = float(floor_y)
        self.floor_margin = float(floor_margin)
        self.floor_friction = float(floor_friction)

        self.wind_enabled = bool(wind_enabled)
        self.wind_dir = normalize(wind_dir).astype(np.float64)
        self.wind_strength = float(wind_strength)

        self.num_particles = self.grid_w * self.grid_h
        self.spacing_x = self.width / (self.grid_w - 1)
        self.spacing_y = self.height / (self.grid_h - 1)

        # Particle state buffers
        self.pos = np.zeros((self.num_particles, 3), dtype=np.float64)
        self.prev_pos = np.zeros((self.num_particles, 3), dtype=np.float64)
        self.normals = np.zeros((self.num_particles, 3), dtype=np.float64)
        self.pinned = np.zeros(self.num_particles, dtype=bool)
        self.inv_mass = np.ones(self.num_particles, dtype=np.float64)
        self.delta = np.zeros((self.num_particles, 3), dtype=np.float64)

        # Static triangle index buffer (CCW facing +Z when hanging vertically)
        self.indices = self._build_indices()
        self._tri_i0 = self.indices[:, 0]
        self._tri_i1 = self.indices[:, 1]
        self._tri_i2 = self.indices[:, 2]

        # Drag interaction state
        self.drag_idx: int | None = None
        self._drag_saved_inv_mass: float = 1.0
        self._drag_saved_pinned: bool = False
        self.drag_plane_pt = np.zeros(3, dtype=np.float64)
        self.drag_plane_n = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.drag_target = np.zeros(3, dtype=np.float64)

        self.sim_time = 0.0

        # Initialize particle positions and compute exact rest lengths for constraints
        self.reset()
        self._build_constraints()

    # ------------------------------------------------------------------ setup
    def _build_indices(self) -> np.ndarray:
        """Build static triangle index array with CCW front-facing (+Z) winding."""
        w, h = self.grid_w, self.grid_h
        r = np.arange(h - 1)[:, None]
        c = np.arange(w - 1)[None, :]
        i00 = (r * w + c).ravel()
        i10 = ((r + 1) * w + c).ravel()
        i11 = ((r + 1) * w + (c + 1)).ravel()
        i01 = (r * w + (c + 1)).ravel()
        t0 = np.stack([i00, i10, i11], axis=1)
        t1 = np.stack([i00, i11, i01], axis=1)
        return np.vstack([t0, t1]).astype(np.int32)

    def reset(self) -> None:
        """Reset particle positions, velocities, pins, and normals."""
        if self.drag_idx is not None:
            self.end_drag()

        w, h = self.grid_w, self.grid_h
        cols = np.arange(w, dtype=np.float64)
        rows = np.arange(h, dtype=np.float64)
        cc, rr = np.meshgrid(cols, rows)

        x = -0.5 * self.width + cc * self.spacing_x
        v = rr * self.spacing_y
        theta = np.radians(self.init_tilt_deg)
        y = self.top_y - v * np.cos(theta)
        z = v * np.sin(theta)

        self.pos[:, 0] = x.ravel()
        self.pos[:, 1] = y.ravel()
        self.pos[:, 2] = z.ravel()
        self.prev_pos[:] = self.pos

        # Pin the two top corners (row 0, col 0 and row 0, col W-1)
        self.pinned.fill(False)
        self.pinned[0] = True
        self.pinned[w - 1] = True
        self.inv_mass[:] = np.where(self.pinned, 0.0, 1.0)

        self.sim_time = 0.0
        self.compute_normals()

    def _build_constraints(self) -> None:
        """Construct vectorized structural, shear, and bend distance constraints."""
        w, h = self.grid_w, self.grid_h
        idx = np.arange(self.num_particles, dtype=np.int32).reshape(h, w)

        pairs_a: list[np.ndarray] = []
        pairs_b: list[np.ndarray] = []
        stiffs: list[np.ndarray] = []

        def add_group(a: np.ndarray, b: np.ndarray, k: float) -> int:
            af = a.ravel()
            bf = b.ravel()
            pairs_a.append(af)
            pairs_b.append(bf)
            stiffs.append(np.full(af.shape[0], k, dtype=np.float64))
            return int(af.shape[0])

        # Structural: (W-1)*H + W*(H-1)
        n_struct = 0
        n_struct += add_group(idx[:, :-1], idx[:, 1:], self.stiff_struct)
        n_struct += add_group(idx[:-1, :], idx[1:, :], self.stiff_struct)

        # Shear: 2*(W-1)*(H-1)
        n_shear = 0
        n_shear += add_group(idx[:-1, :-1], idx[1:, 1:], self.stiff_shear)
        n_shear += add_group(idx[:-1, 1:], idx[1:, :-1], self.stiff_shear)

        # Bend: (W-2)*H + W*(H-2)
        n_bend = 0
        n_bend += add_group(idx[:, :-2], idx[:, 2:], self.stiff_bend)
        n_bend += add_group(idx[:-2, :], idx[2:, :], self.stiff_bend)

        self.c_a = np.concatenate(pairs_a)
        self.c_b = np.concatenate(pairs_b)
        self.c_stiff = np.concatenate(stiffs)

        diff = self.pos[self.c_b] - self.pos[self.c_a]
        self.c_rest = np.linalg.norm(diff, axis=1)

        # Per-particle stiffness denominator guarantees a non-expansive Jacobi average
        denom = np.bincount(self.c_a, weights=self.c_stiff, minlength=self.num_particles)
        denom += np.bincount(self.c_b, weights=self.c_stiff, minlength=self.num_particles)
        self.stiff_denom = np.maximum(denom, 1.0)

        total = n_struct + n_shear + n_bend
        self.counts = {
            "particles": self.num_particles,
            "structural": n_struct,
            "shear": n_shear,
            "bend": n_bend,
            "total": total,
        }

    # ------------------------------------------------------------------ normals & mesh
    def compute_normals(self) -> None:
        """Compute smooth area-weighted vertex normals from current positions."""
        p0 = self.pos[self._tri_i0]
        p1 = self.pos[self._tri_i1]
        p2 = self.pos[self._tri_i2]
        # Unnormalized cross product magnitude equals 2 * triangle area
        fn = np.cross(p1 - p0, p2 - p0)

        nrm = self.normals
        for ax in range(3):
            w = fn[:, ax]
            acc = np.bincount(self._tri_i0, weights=w, minlength=self.num_particles)
            acc += np.bincount(self._tri_i1, weights=w, minlength=self.num_particles)
            acc += np.bincount(self._tri_i2, weights=w, minlength=self.num_particles)
            nrm[:, ax] = acc

        lens = np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm /= np.maximum(lens, 1e-8)

    def mesh_tuple(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (positions, normals, indices) compatible with common.Lit.mesh()."""
        return self.pos, self.normals, self.indices

    # ------------------------------------------------------------------ simulation step
    def step(self) -> None:
        """Advance simulation by one fixed timestep."""
        dt = self.fixed_dt
        dt2 = dt * dt
        self.sim_time += dt

        # 1. External accelerations (gravity + optional aerodynamic wind)
        accel = np.empty_like(self.pos)
        accel[:] = self.gravity

        if self.wind_enabled:
            wind_vec = self.wind_dir * self.wind_strength
            gust = 1.0 + 0.35 * np.sin(
                2.4 * self.sim_time + 1.1 * self.pos[:, 0] + 0.7 * self.pos[:, 1]
            )
            proj = np.sum(self.normals * wind_vec, axis=1, keepdims=True)
            a_wind = (0.25 * wind_vec + 0.75 * proj * self.normals) * gust[:, None]
            accel += a_wind

        # 2. Verlet integration for unpinned particles
        free = self.inv_mass > 0.0
        vel = (self.pos - self.prev_pos) * self.damping
        self.prev_pos[:] = self.pos
        self.pos[free] += vel[free] + accel[free] * dt2

        # Keep dragged particle anchored smoothly to cursor target
        if self.drag_idx is not None:
            self._apply_drag_position()

        # 3. Jacobi distance constraint relaxation
        self._solve_constraints_jacobi()

        # 4. Final collision resolution with tangential friction (once per step)
        self._resolve_collisions(apply_friction=True)

        # 5. Recompute area-weighted vertex normals for lighting and wind
        self.compute_normals()

    def _solve_constraints_jacobi(self) -> None:
        """Solve structural, shear, and bend distance constraints via Jacobi relaxation."""
        n = self.num_particles
        ca = self.c_a
        cb = self.c_b
        crest = self.c_rest
        cstiff = self.c_stiff
        inv_denom = 1.0 / self.stiff_denom

        for _ in range(self.jacobi_iters):
            d = self.pos[cb] - self.pos[ca]
            dist = np.linalg.norm(d, axis=1)
            safe_dist = np.maximum(dist, 1e-8)
            err = (dist - crest) / safe_dist

            wa = self.inv_mass[ca]
            wb = self.inv_mass[cb]
            wsum = wa + wb
            safe_wsum = np.where(wsum > 0.0, wsum, 1.0)
            factor = np.where(wsum > 0.0, (err * cstiff) / safe_wsum, 0.0)

            corr_a = (wa * factor)[:, None] * d
            corr_b = -(wb * factor)[:, None] * d

            for ax in range(3):
                self.delta[:, ax] = (
                    np.bincount(ca, weights=corr_a[:, ax], minlength=n)
                    + np.bincount(cb, weights=corr_b[:, ax], minlength=n)
                )

            self.pos += self.delta * inv_denom[:, None]

            if self.drag_idx is not None:
                self._apply_drag_position()

            # Position-only projection inside Jacobi keeps cloth outside colliders
            self._resolve_collisions(apply_friction=False)

    def _resolve_collisions(self, apply_friction: bool) -> None:
        """Project free particles out of sphere and floor, optionally applying friction."""
        free = self.inv_mass > 0.0

        # Sphere collision
        r_col = self.sphere_radius + self.sphere_margin
        rel = self.pos - self.sphere_center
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
            self.pos[sphere_hit] = self.sphere_center + nrm * r_col

            if apply_friction:
                disp = self.pos[sphere_hit] - self.prev_pos[sphere_hit]
                vn = np.sum(disp * nrm, axis=1, keepdims=True)
                vt = disp - vn * nrm
                new_disp = (1.0 - self.sphere_friction) * vt + np.maximum(vn, 0.0) * nrm
                self.prev_pos[sphere_hit] = self.pos[sphere_hit] - new_disp

        # Floor collision
        y_min = self.floor_y + self.floor_margin
        floor_hit = free & (self.pos[:, 1] < y_min)
        if np.any(floor_hit):
            self.pos[floor_hit, 1] = y_min
            if apply_friction:
                disp = self.pos[floor_hit] - self.prev_pos[floor_hit]
                disp[:, 0] *= 1.0 - self.floor_friction
                disp[:, 2] *= 1.0 - self.floor_friction
                disp[:, 1] = np.maximum(disp[:, 1], 0.0)
                self.prev_pos[floor_hit] = self.pos[floor_hit] - disp

    # ------------------------------------------------------------------ picking & dragging
    def pick_particle(self, ray_o: np.ndarray, ray_d: np.ndarray) -> int | None:
        """Find front-most particle within pick radius of world-space ray (ray_o, ray_d)."""
        ray_o = np.asarray(ray_o, dtype=np.float64)
        ray_d = normalize(ray_d).astype(np.float64)

        to_p = self.pos - ray_o
        t = to_p @ ray_d
        closest = ray_o + t[:, None] * ray_d
        dist_sq = np.sum((self.pos - closest) ** 2, axis=1)

        pick_radius = max(0.22, 1.8 * max(self.spacing_x, self.spacing_y))
        candidates = (t > 0.0) & (dist_sq <= pick_radius * pick_radius)
        if not np.any(candidates):
            return None

        cand_indices = np.flatnonzero(candidates)
        best = int(np.argmin(t[cand_indices]))
        return int(cand_indices[best])

    def begin_drag(self, idx: int, plane_normal: np.ndarray) -> None:
        """Start dragging particle idx on a camera-facing plane through its position."""
        if self.drag_idx is not None:
            self.end_drag()

        idx = int(idx)
        self.drag_idx = idx
        self._drag_saved_inv_mass = float(self.inv_mass[idx])
        self._drag_saved_pinned = bool(self.pinned[idx])

        self.inv_mass[idx] = 0.0
        self.drag_plane_pt = self.pos[idx].copy()
        self.drag_plane_n = normalize(plane_normal).astype(np.float64)
        self.drag_target = self.pos[idx].copy()

    def update_drag(self, ray_o: np.ndarray, ray_d: np.ndarray, paused: bool = False) -> None:
        """Intersect ray with drag plane and update target (and position immediately if paused)."""
        if self.drag_idx is None:
            return

        ray_o = np.asarray(ray_o, dtype=np.float64)
        ray_d = normalize(ray_d).astype(np.float64)
        denom = float(np.dot(ray_d, self.drag_plane_n))
        if abs(denom) < 1e-6:
            return

        t = float(np.dot(self.drag_plane_pt - ray_o, self.drag_plane_n) / denom)
        if t <= 0.0:
            return

        target = ray_o + t * ray_d
        target[1] = max(target[1], self.floor_y + self.floor_margin)

        rel = target - self.sphere_center
        r_col = self.sphere_radius + self.sphere_margin
        dist = float(np.linalg.norm(rel))
        if dist < r_col:
            nrm = rel / dist if dist > 1e-8 else np.array([0.0, 1.0, 0.0])
            target = self.sphere_center + nrm * r_col

        self.drag_target = target
        if paused:
            self._apply_drag_position()
            self.compute_normals()

    def _apply_drag_position(self) -> None:
        """Smoothly move dragged particle toward drag_target and sync prev_pos."""
        if self.drag_idx is None:
            return
        idx = self.drag_idx
        self.pos[idx] = self.pos[idx] + 0.55 * (self.drag_target - self.pos[idx])
        self.prev_pos[idx] = self.pos[idx]

    def end_drag(self) -> None:
        """Release the dragged particle and restore its original mass/pin state."""
        if self.drag_idx is None:
            return
        idx = self.drag_idx
        self.prev_pos[idx] = self.pos[idx]
        self.pinned[idx] = self._drag_saved_pinned
        self.inv_mass[idx] = self._drag_saved_inv_mass
        self.drag_idx = None
