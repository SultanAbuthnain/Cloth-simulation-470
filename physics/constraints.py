from __future__ import annotations

from collections.abc import Callable
import numpy as np


class ConstraintSystem:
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
        idx = np.arange(self.grid_w * self.grid_h, dtype=np.int32).reshape(self.grid_h, self.grid_w)
        cat = lambda pairs: (np.concatenate([p[0].ravel() for p in pairs]), np.concatenate([p[1].ravel() for p in pairs]))
        self._init_from_groups(
            self.grid_w * self.grid_h,
            rest_positions,
            {
                "structural": (*cat([(idx[:, :-1], idx[:, 1:]), (idx[:-1, :], idx[1:, :])]), float(stiff_struct)),
                "shear": (*cat([(idx[:-1, :-1], idx[1:, 1:]), (idx[:-1, 1:], idx[1:, :-1])]), float(stiff_shear)),
                "bend": (*cat([(idx[:, :-2], idx[:, 2:]), (idx[:-2, :], idx[2:, :])]), float(stiff_bend)),
            },
        )

    @classmethod
    def from_edge_groups(cls, num_particles: int, rest_positions: np.ndarray, groups: dict) -> ConstraintSystem:
        obj = cls.__new__(cls)
        obj.grid_w = obj.grid_h = 0
        obj._init_from_groups(int(num_particles), rest_positions, groups)
        return obj

    def _init_from_groups(self, n: int, rest_positions: np.ndarray, groups: dict) -> None:
        self.num_particles = n
        self.delta = np.zeros((n, 3), dtype=np.float64)
        pa, pb, ks = [], [], []
        self.counts = {"particles": n}
        total = 0
        for name, (a_arr, b_arr, k) in groups.items():
            af = np.asarray(a_arr, dtype=np.int32).ravel()
            bf = np.asarray(b_arr, dtype=np.int32).ravel()
            m = int(af.shape[0])
            self.counts[name] = m
            total += m
            if m > 0:
                pa.append(af)
                pb.append(bf)
                ks.append(np.full(m, float(k), dtype=np.float64))
        self.counts["total"] = total

        if total == 0:
            self.c_a = self.c_b = np.zeros(0, dtype=np.int32)
            self.c_stiff = self.c_rest = np.zeros(0, dtype=np.float64)
            self._inv_denom = np.ones(n, dtype=np.float64)
            return

        self.c_a = np.concatenate(pa)
        self.c_b = np.concatenate(pb)
        self.c_stiff = np.concatenate(ks)
        self.c_rest = np.linalg.norm(rest_positions[self.c_b] - rest_positions[self.c_a], axis=1)
        denom = np.bincount(self.c_a, weights=self.c_stiff, minlength=n) + np.bincount(self.c_b, weights=self.c_stiff, minlength=n)
        self._inv_denom = 1.0 / np.maximum(denom, 1.0)

    def solve_jacobi(
        self,
        pos: np.ndarray,
        inv_mass: np.ndarray,
        iterations: int,
        after_iter_cb: Callable[[], None] | None = None,
        omega: float = 1.0,
    ) -> None:
        if self.c_a.size == 0:
            return
        n, ca, cb, crest, cstiff = self.num_particles, self.c_a, self.c_b, self.c_rest, self.c_stiff
        scaled_inv = float(omega) * self._inv_denom

        for _ in range(iterations):
            d = pos[cb] - pos[ca]
            dist = np.linalg.norm(d, axis=1)
            err = (dist - crest) / np.maximum(dist, 1e-8)
            wa, wb = inv_mass[ca], inv_mass[cb]
            wsum = wa + wb
            factor = np.where(wsum > 0.0, (err * cstiff) / np.where(wsum > 0.0, wsum, 1.0), 0.0)
            corr_a = (wa * factor)[:, None] * d
            corr_b = -(wb * factor)[:, None] * d
            for ax in range(3):
                self.delta[:, ax] = np.bincount(ca, weights=corr_a[:, ax], minlength=n) + np.bincount(cb, weights=corr_b[:, ax], minlength=n)
            pos += self.delta * scaled_inv[:, None]
            if after_iter_cb is not None:
                after_iter_cb()
