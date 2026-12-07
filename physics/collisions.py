"""collisions.py - Sphere, capsule, and floor collision resolution with friction."""
from __future__ import annotations

import numpy as np

from config import RACK_HALF_W, RACK_ROD_Y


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

        # Sphere collision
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

        # Floor collision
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
    """Composite sphere + capsule + floor collider for mannequins and wardrobe props."""

    def __init__(
        self,
        spheres: list[tuple[tuple[float, float, float], float]] | None = None,
        capsules: list[tuple[tuple[float, float, float], tuple[float, float, float], float]] | None = None,
        margin: float = 0.025,
        body_friction: float = 0.42,
        floor_y: float = 0.0,
        floor_margin: float = 0.015,
        floor_friction: float = 0.55,
    ) -> None:
        self.spheres = [(np.asarray(c, dtype=np.float64), float(r)) for c, r in (spheres or [])]
        self.capsules = [
            (np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64), float(r))
            for a, b, r in (capsules or [])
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

    def resolve(
        self,
        pos: np.ndarray,
        prev_pos: np.ndarray,
        inv_mass: np.ndarray,
        apply_friction: bool = True,
    ) -> None:
        """Project free particles outside all spheres, capsules, and floor."""
        free = inv_mass > 0.0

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

        for a, b, radius in self.capsules:
            r_col = radius + self.margin
            ab = b - a
            ab_len_sq = float(np.dot(ab, ab))
            if ab_len_sq < 1e-12:
                continue
            t = np.clip(((pos - a) @ ab) / ab_len_sq, 0.0, 1.0)
            closest = a + t[:, None] * ab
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
                pos[hit] = closest[hit] + nrm * r_col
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
        """Clamp a single 3D point above the floor and outside all spheres/capsules."""
        out = np.asarray(point, dtype=np.float64).copy()
        out[1] = max(out[1], self.floor_y + self.floor_margin)

        for center, radius in self.spheres:
            r_col = radius + self.margin
            rel = out - center
            dist = float(np.linalg.norm(rel))
            if dist < r_col:
                nrm = rel / dist if dist > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
                out = center + nrm * r_col

        for a, b, radius in self.capsules:
            r_col = radius + self.margin
            ab = b - a
            ab_len_sq = float(np.dot(ab, ab))
            if ab_len_sq < 1e-12:
                continue
            t = float(np.clip(np.dot(out - a, ab) / ab_len_sq, 0.0, 1.0))
            closest = a + t * ab
            rel = out - closest
            dist = float(np.linalg.norm(rel))
            if dist < r_col:
                nrm = rel / dist if dist > 1e-8 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
                out = closest + nrm * r_col

        return out


def make_mannequin_collider() -> BodyCollider:
    """Create a BodyCollider matching the sculpted studio mannequin geometry."""
    spheres = [
        # Hips / pelvis
        ((-0.17, 1.84, 0.0), 0.22),
        ((0.0, 1.84, 0.0), 0.23),
        ((0.17, 1.84, 0.0), 0.22),
        # Waist
        ((-0.12, 2.22, 0.0), 0.20),
        ((0.0, 2.22, 0.0), 0.21),
        ((0.12, 2.22, 0.0), 0.20),
        # Chest / ribcage
        ((-0.18, 2.72, 0.01), 0.24),
        ((0.0, 2.74, 0.03), 0.25),
        ((0.18, 2.72, 0.01), 0.24),
        # Shoulders
        ((-0.37, 3.00, 0.0), 0.17),
        ((-0.20, 3.04, 0.0), 0.18),
        ((0.20, 3.04, 0.0), 0.18),
        ((0.37, 3.00, 0.0), 0.17),
        # Head
        ((0.0, 3.68, 0.0), 0.18),
    ]
    capsules = [
        # Stand pole
        ((0.0, 0.08, 0.0), (0.0, 1.72, 0.0), 0.06),
        # Spine / central torso
        ((0.0, 1.85, 0.0), (0.0, 3.00, 0.0), 0.22),
        # A-pose arms (40 deg below horizontal)
        ((-0.40, 2.98, 0.0), (-1.04, 2.44, 0.0), 0.105),
        ((0.40, 2.98, 0.0), (1.04, 2.44, 0.0), 0.105),
        # Neck
        ((0.0, 3.12, 0.0), (0.0, 3.44, 0.0), 0.10),
    ]
    return BodyCollider(spheres=spheres, capsules=capsules, margin=0.025, body_friction=0.42)


def make_rack_collider() -> BodyCollider:
    """Create a BodyCollider for the white floor and clothes rack uprights."""
    capsules = [
        ((-RACK_HALF_W, 0.0, 0.0), (-RACK_HALF_W, RACK_ROD_Y + 0.04, 0.0), 0.05),
        ((RACK_HALF_W, 0.0, 0.0), (RACK_HALF_W, RACK_ROD_Y + 0.04, 0.0), 0.05),
    ]
    return BodyCollider(spheres=[], capsules=capsules, margin=0.02, body_friction=0.35)
