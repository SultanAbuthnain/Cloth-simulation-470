from __future__ import annotations

import numpy as np


class ClothMeshGeometry:
    def __init__(self, grid_w: int, grid_h: int) -> None:
        self.grid_w, self.grid_h = int(grid_w), int(grid_h)
        r = np.arange(self.grid_h - 1)[:, None]
        c = np.arange(self.grid_w - 1)[None, :]
        i00 = (r * self.grid_w + c).ravel()
        i10, i11, i01 = i00 + self.grid_w, i00 + self.grid_w + 1, i00 + 1
        indices = np.vstack([np.stack([i00, i10, i11], 1), np.stack([i00, i11, i01], 1)]).astype(np.int32)
        self._init_buf(self.grid_w * self.grid_h, indices)

    @classmethod
    def from_triangles(cls, num_particles: int, indices: np.ndarray) -> ClothMeshGeometry:
        obj = cls.__new__(cls)
        obj.grid_w = obj.grid_h = 0
        obj._init_buf(int(num_particles), np.asarray(indices, dtype=np.int32))
        return obj

    def _init_buf(self, num_particles: int, indices: np.ndarray) -> None:
        self.num_particles = num_particles
        self.indices = indices
        self._i0, self._i1, self._i2 = indices[:, 0], indices[:, 1], indices[:, 2]
        self.normals = np.zeros((num_particles, 3), dtype=np.float64)

    def compute_normals(self, pos: np.ndarray) -> np.ndarray:
        fn = np.cross(pos[self._i1] - pos[self._i0], pos[self._i2] - pos[self._i0])
        n = self.num_particles
        for ax in range(3):
            w = fn[:, ax]
            self.normals[:, ax] = (
                np.bincount(self._i0, weights=w, minlength=n)
                + np.bincount(self._i1, weights=w, minlength=n)
                + np.bincount(self._i2, weights=w, minlength=n)
            )
        self.normals /= np.maximum(np.linalg.norm(self.normals, axis=1, keepdims=True), 1e-8)
        return self.normals
