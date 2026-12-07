"""constraints.py - Structural, shear, bend, and seam constraints with Jacobi relaxation."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np


class ConstraintSystem:
    """Builds distance constraint topology and solves them using a Jacobi delta buffer."""

    def __init__(
        self,
        grid_w: int,
        grid_h: int,
        rest_positions: np.ndarray,
        stiff_struct: float = 1.0,
        stiff_shear: float = 0.85,
        stiff_bend: float = 0.35,
    ) -> None:
        self.grid_w = int(grid_w)
        self.grid_h = int(grid_h)
        self.num_particles = self.grid_w * self.grid_h

        idx = np.arange(self.num_particles, dtype=np.int32).reshape(self.grid_h, self.grid_w)

        def collect(pairs: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
            a = np.concatenate([p[0].ravel() for p in pairs]).astype(np.int32)
            b = np.concatenate([p[1].ravel() for p in pairs]).astype(np.int32)
            return a, b

        sa, sb = collect([(idx[:, :-1], idx[:, 1:]), (idx[:-1, :], idx[1:, :])])
        sha, shb = collect([(idx[:-1, :-1], idx[1:, 1:]), (idx[:-1, 1:], idx[1:, :-1])])
        ba, bb = collect([(idx[:, :-2], idx[:, 2:]), (idx[:-2, :], idx[2:, :])])

        self._init_from_groups(
            self.num_particles,
            rest_positions,
            {
                "structural": (sa, sb, float(stiff_struct)),
                "shear": (sha, shb, float(stiff_shear)),
                "bend": (ba, bb, float(stiff_bend)),
            },
        )

    @classmethod
    def from_edge_groups(
        cls,
        num_particles: int,
        rest_positions: np.ndarray,
        groups: dict[str, tuple[np.ndarray, np.ndarray, float]],
    ) -> ConstraintSystem:
        """Create constraint solver from arbitrary named (a, b, stiffness) edge groups."""
        obj = cls.__new__(cls)
        obj.grid_w = 0
        obj.grid_h = 0
        obj.num_particles = int(num_particles)
        obj._init_from_groups(obj.num_particles, rest_positions, groups)
        return obj

    def _init_from_groups(
        self,
        num_particles: int,
        rest_positions: np.ndarray,
        groups: dict[str, tuple[np.ndarray, np.ndarray, float]],
    ) -> None:
        self.delta = np.zeros((num_particles, 3), dtype=np.float64)
        pairs_a: list[np.ndarray] = []
        pairs_b: list[np.ndarray] = []
        stiffs: list[np.ndarray] = []
        counts: dict[str, int] = {"particles": num_particles}
        total = 0

        for name, (a_arr, b_arr, k) in groups.items():
            af = np.asarray(a_arr, dtype=np.int32).ravel()
            bf = np.asarray(b_arr, dtype=np.int32).ravel()
            n_grp = int(af.shape[0])
            counts[name] = n_grp
            total += n_grp
            if n_grp > 0:
                pairs_a.append(af)
                pairs_b.append(bf)
                stiffs.append(np.full(n_grp, float(k), dtype=np.float64))

        counts["total"] = total
        self.counts = counts

        if total == 0:
            self.c_a = np.zeros(0, dtype=np.int32)
            self.c_b = np.zeros(0, dtype=np.int32)
            self.c_stiff = np.zeros(0, dtype=np.float64)
            self.c_rest = np.zeros(0, dtype=np.float64)
            self._inv_denom = np.ones(num_particles, dtype=np.float64)
            return

        self.c_a = np.concatenate(pairs_a)
        self.c_b = np.concatenate(pairs_b)
        self.c_stiff = np.concatenate(stiffs)

        diff = rest_positions[self.c_b] - rest_positions[self.c_a]
        self.c_rest = np.linalg.norm(diff, axis=1)

        # Per-particle stiffness denominator keeps each Jacobi update a convex combination
        denom = np.bincount(self.c_a, weights=self.c_stiff, minlength=num_particles)
        denom += np.bincount(self.c_b, weights=self.c_stiff, minlength=num_particles)
        self._inv_denom = 1.0 / np.maximum(denom, 1.0)

    def solve_jacobi(
        self,
        pos: np.ndarray,
        inv_mass: np.ndarray,
        iterations: int,
        after_iter_cb: Callable[[], None] | None = None,
        omega: float = 1.0,
    ) -> None:
        """Relax all distance constraints for `iterations` Jacobi passes."""
        if self.c_a.size == 0:
            return

        n = self.num_particles
        ca = self.c_a
        cb = self.c_b
        crest = self.c_rest
        cstiff = self.c_stiff
        scaled_inv_denom = float(omega) * self._inv_denom

        for _ in range(iterations):
            d = pos[cb] - pos[ca]
            dist = np.linalg.norm(d, axis=1)
            safe_dist = np.maximum(dist, 1e-8)
            err = (dist - crest) / safe_dist

            wa = inv_mass[ca]
            wb = inv_mass[cb]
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

            pos += self.delta * scaled_inv_denom[:, None]

            if after_iter_cb is not None:
                after_iter_cb()
