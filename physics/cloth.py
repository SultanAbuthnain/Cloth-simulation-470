from __future__ import annotations

from collections.abc import Callable
import numpy as np

from common import normalize
from config import SimConfig
from physics.collisions import CollisionSystem
from physics.constraints import ConstraintSystem
from rendering.mesh import ClothMeshGeometry


class ClothSimulation:
    def __init__(self, config: SimConfig | None = None) -> None:
        cfg = config if config is not None else SimConfig()
        if cfg.grid_w < 3 or cfg.grid_h < 3:
            raise ValueError("grid_w and grid_h must be at least 3")

        self.grid_w, self.grid_h = int(cfg.grid_w), int(cfg.grid_h)
        self.width, self.height = float(cfg.width), float(cfg.height)
        self.top_y, self.init_tilt_deg = float(cfg.top_y), float(cfg.init_tilt_deg)
        self.fixed_dt, self.damping = float(cfg.fixed_dt), float(cfg.damping)
        self.gravity = np.asarray(cfg.gravity, dtype=np.float64)
        self.jacobi_iters = int(cfg.jacobi_iters)
        self.wind_enabled = bool(cfg.wind_enabled)
        self.wind_dir = normalize(cfg.wind_dir).astype(np.float64)
        self.wind_strength = float(cfg.wind_strength)

        n = self.grid_w * self.grid_h
        self.num_particles = n
        self.spacing_x = self.width / (self.grid_w - 1)
        self.spacing_y = self.height / (self.grid_h - 1)

        self.pos = np.zeros((n, 3), dtype=np.float64)
        self.prev_pos = np.zeros((n, 3), dtype=np.float64)
        self._accel = np.empty((n, 3), dtype=np.float64)
        self.pinned = np.zeros(n, dtype=bool)
        self.inv_mass = np.ones(n, dtype=np.float64)
        self.sim_time = 0.0

        self.mesh_geom = ClothMeshGeometry(self.grid_w, self.grid_h)
        self.collisions = CollisionSystem(
            cfg.sphere_center, cfg.sphere_radius, cfg.sphere_margin, cfg.sphere_friction,
            cfg.floor_y, cfg.floor_margin, cfg.floor_friction,
        )
        self.reset()
        self.constraints = ConstraintSystem(
            self.grid_w, self.grid_h, self.pos, cfg.stiff_struct, cfg.stiff_shear, cfg.stiff_bend
        )

    @property
    def normals(self) -> np.ndarray: return self.mesh_geom.normals
    @property
    def indices(self) -> np.ndarray: return self.mesh_geom.indices
    @property
    def counts(self) -> dict[str, int]: return self.constraints.counts
    @property
    def sphere_center(self) -> np.ndarray: return self.collisions.sphere_center
    @property
    def sphere_radius(self) -> float: return self.collisions.sphere_radius
    @property
    def floor_y(self) -> float: return self.collisions.floor_y

    def compute_normals(self) -> np.ndarray:
        return self.mesh_geom.compute_normals(self.pos)

    def mesh_tuple(self):
        return self.pos, self.normals, self.indices

    def reset(self) -> None:
        cc, rr = np.meshgrid(np.arange(self.grid_w, dtype=np.float64), np.arange(self.grid_h, dtype=np.float64))
        v = rr * self.spacing_y
        theta = np.radians(self.init_tilt_deg)
        self.pos[:, 0] = (-0.5 * self.width + cc * self.spacing_x).ravel()
        self.pos[:, 1] = (self.top_y - v * np.cos(theta)).ravel()
        self.pos[:, 2] = (v * np.sin(theta)).ravel()
        self.prev_pos[:] = self.pos
        self.pinned.fill(False)
        self.pinned[0] = self.pinned[self.grid_w - 1] = True
        self.inv_mass[:] = np.where(self.pinned, 0.0, 1.0)
        self.sim_time = 0.0
        self.compute_normals()

    def step(self, on_substep: Callable[[], None] | None = None) -> None:
        dt = self.fixed_dt
        self.sim_time += dt
        self._accel[:] = self.gravity
        if self.wind_enabled:
            wv = self.wind_dir * self.wind_strength
            gust = 1.0 + 0.35 * np.sin(2.4 * self.sim_time + 1.1 * self.pos[:, 0] + 0.7 * self.pos[:, 1])
            proj = np.sum(self.normals * wv, axis=1, keepdims=True)
            self._accel += (0.25 * wv + 0.75 * proj * self.normals) * gust[:, None]

        free = self.inv_mass > 0.0
        vel = (self.pos - self.prev_pos) * self.damping
        self.prev_pos[:] = self.pos
        self.pos[free] += vel[free] + self._accel[free] * (dt * dt)
        if on_substep is not None:
            on_substep()

        def after_iter() -> None:
            if on_substep is not None:
                on_substep()
            self.collisions.resolve(self.pos, self.prev_pos, self.inv_mass, apply_friction=False)

        self.constraints.solve_jacobi(self.pos, self.inv_mass, self.jacobi_iters, after_iter_cb=after_iter)
        self.collisions.resolve(self.pos, self.prev_pos, self.inv_mass, apply_friction=True)
        self.compute_normals()
