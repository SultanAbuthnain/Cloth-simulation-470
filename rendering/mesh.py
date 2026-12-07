"""mesh.py - Static cloth triangle topology and area-weighted vertex normals."""
from __future__ import annotations

import numpy as np


class ClothMeshGeometry:
    """Maintains static CCW triangle indices and computes smooth area-weighted normals."""

    def __init__(self, grid_w: int, grid_h: int) -> None:
        self.grid_w = int(grid_w)
        self.grid_h = int(grid_h)
        self.num_particles = self.grid_w * self.grid_h

        self.indices = self._build_indices()
        self._i0 = self.indices[:, 0]
        self._i1 = self.indices[:, 1]
        self._i2 = self.indices[:, 2]
        self.normals = np.zeros((self.num_particles, 3), dtype=np.float64)

    @classmethod
    def from_triangles(cls, num_particles: int, indices: np.ndarray) -> ClothMeshGeometry:
        """Create geometry from an arbitrary static triangle index buffer."""
        obj = cls.__new__(cls)
        obj.grid_w = 0
        obj.grid_h = 0
        obj.num_particles = int(num_particles)
        obj.indices = np.asarray(indices, dtype=np.int32)
        obj._i0 = obj.indices[:, 0]
        obj._i1 = obj.indices[:, 1]
        obj._i2 = obj.indices[:, 2]
        obj.normals = np.zeros((obj.num_particles, 3), dtype=np.float64)
        return obj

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

    def compute_normals(self, pos: np.ndarray) -> np.ndarray:
        """Recompute unit area-weighted vertex normals from particle positions."""
        p0 = pos[self._i0]
        p1 = pos[self._i1]
        p2 = pos[self._i2]
        # Unnormalized cross product magnitude equals 2 * triangle area
        fn = np.cross(p1 - p0, p2 - p0)

        nrm = self.normals
        for ax in range(3):
            w = fn[:, ax]
            acc = np.bincount(self._i0, weights=w, minlength=self.num_particles)
            acc += np.bincount(self._i1, weights=w, minlength=self.num_particles)
            acc += np.bincount(self._i2, weights=w, minlength=self.num_particles)
            nrm[:, ax] = acc

        lens = np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm /= np.maximum(lens, 1e-8)
        return nrm
