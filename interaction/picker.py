from __future__ import annotations

import numpy as np

from common import normalize


class ClothPicker:
    def __init__(self) -> None:
        self.active_idx: int | None = None
        self._saved_inv_mass = 1.0
        self._saved_pinned = False
        self.drag_plane_pt = np.zeros(3, dtype=np.float64)
        self.drag_plane_n = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.drag_target = np.zeros(3, dtype=np.float64)

    def pick(self, sim, ray_o: np.ndarray, ray_d: np.ndarray) -> int | None:
        ray_o, ray_d = np.asarray(ray_o, float), normalize(ray_d).astype(float)
        t = (sim.pos - ray_o) @ ray_d
        dist_sq = np.sum((sim.pos - (ray_o + t[:, None] * ray_d)) ** 2, axis=1)
        r = max(0.22, 1.8 * max(sim.spacing_x, sim.spacing_y))
        cands = np.flatnonzero((t > 0.0) & (dist_sq <= r * r))
        return int(cands[np.argmin(t[cands])]) if cands.size else None

    def begin_drag(self, sim, idx: int, plane_normal: np.ndarray) -> None:
        if self.active_idx is not None:
            self.end_drag(sim)
        self.active_idx = int(idx)
        self._saved_inv_mass, self._saved_pinned = float(sim.inv_mass[idx]), bool(sim.pinned[idx])
        sim.inv_mass[idx] = 0.0
        self.drag_plane_pt = sim.pos[idx].copy()
        self.drag_plane_n = normalize(plane_normal).astype(float)
        self.drag_target = sim.pos[idx].copy()

    def update_drag(self, sim, ray_o: np.ndarray, ray_d: np.ndarray, paused: bool = False) -> None:
        if self.active_idx is None:
            return
        ray_o, ray_d = np.asarray(ray_o, float), normalize(ray_d).astype(float)
        denom = float(np.dot(ray_d, self.drag_plane_n))
        if abs(denom) < 1e-6:
            return
        t = float(np.dot(self.drag_plane_pt - ray_o, self.drag_plane_n) / denom)
        if t <= 0.0:
            return
        self.drag_target = sim.collisions.clamp_point(ray_o + t * ray_d)
        if paused:
            self.apply_drag(sim)
            sim.compute_normals()

    def apply_drag(self, sim) -> None:
        if self.active_idx is None:
            return
        i = self.active_idx
        sim.pos[i] = sim.prev_pos[i] = sim.pos[i] + 0.55 * (self.drag_target - sim.pos[i])

    def end_drag(self, sim) -> None:
        if self.active_idx is None:
            return
        i = self.active_idx
        sim.prev_pos[i] = sim.pos[i]
        sim.pinned[i] = self._saved_pinned
        sim.inv_mass[i] = self._saved_inv_mass
        self.active_idx = None
