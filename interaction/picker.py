"""picker.py - Ray-particle closest-point picking and camera-plane dragging."""
from __future__ import annotations

import numpy as np

from common import normalize
from physics.cloth import ClothSimulation


class ClothPicker:
    """Handles ray-particle picking and smooth dragging along a camera-facing plane."""

    def __init__(self) -> None:
        self.active_idx: int | None = None
        self._saved_inv_mass: float = 1.0
        self._saved_pinned: bool = False
        self.drag_plane_pt = np.zeros(3, dtype=np.float64)
        self.drag_plane_n = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.drag_target = np.zeros(3, dtype=np.float64)

    def pick(self, sim: ClothSimulation, ray_o: np.ndarray, ray_d: np.ndarray) -> int | None:
        """Return index of front-most particle within pick radius of world-space ray."""
        ray_o = np.asarray(ray_o, dtype=np.float64)
        ray_d = normalize(ray_d).astype(np.float64)

        to_p = sim.pos - ray_o
        t = to_p @ ray_d
        closest = ray_o + t[:, None] * ray_d
        dist_sq = np.sum((sim.pos - closest) ** 2, axis=1)

        pick_radius = max(0.22, 1.8 * max(sim.spacing_x, sim.spacing_y))
        candidates = (t > 0.0) & (dist_sq <= pick_radius * pick_radius)
        if not np.any(candidates):
            return None

        cand_indices = np.flatnonzero(candidates)
        best = int(np.argmin(t[cand_indices]))
        return int(cand_indices[best])

    def begin_drag(self, sim: ClothSimulation, idx: int, plane_normal: np.ndarray) -> None:
        """Pin particle `idx` temporarily and initialize its camera-facing drag plane."""
        if self.active_idx is not None:
            self.end_drag(sim)

        idx = int(idx)
        self.active_idx = idx
        self._saved_inv_mass = float(sim.inv_mass[idx])
        self._saved_pinned = bool(sim.pinned[idx])

        sim.inv_mass[idx] = 0.0
        self.drag_plane_pt = sim.pos[idx].copy()
        self.drag_plane_n = normalize(plane_normal).astype(np.float64)
        self.drag_target = sim.pos[idx].copy()

    def update_drag(
        self,
        sim: ClothSimulation,
        ray_o: np.ndarray,
        ray_d: np.ndarray,
        paused: bool = False,
    ) -> None:
        """Intersect ray with drag plane and update target (immediately if paused)."""
        if self.active_idx is None:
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
        self.drag_target = sim.collisions.clamp_point(target)
        if paused:
            self.apply_drag(sim)
            sim.compute_normals()

    def apply_drag(self, sim: ClothSimulation) -> None:
        """Smoothly pull the grabbed particle toward drag_target and sync prev_pos."""
        if self.active_idx is None:
            return
        idx = self.active_idx
        sim.pos[idx] = sim.pos[idx] + 0.55 * (self.drag_target - sim.pos[idx])
        sim.prev_pos[idx] = sim.pos[idx]

    def end_drag(self, sim: ClothSimulation) -> None:
        """Release the grabbed particle and restore its original mass/pin state."""
        if self.active_idx is None:
            return
        idx = self.active_idx
        sim.prev_pos[idx] = sim.pos[idx]
        sim.pinned[idx] = self._saved_pinned
        sim.inv_mass[idx] = self._saved_inv_mass
        self.active_idx = None
