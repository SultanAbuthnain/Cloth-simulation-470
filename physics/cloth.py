"""cloth.py - Verlet cloth simulation coordinating constraints, collisions, and normals."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from common import normalize
from config import SimConfig
from physics.collisions import CollisionSystem
from physics.constraints import ConstraintSystem
from rendering.mesh import ClothMeshGeometry


class ClothSimulation:
    """Real-time W x H Verlet cloth with Jacobi relaxation and sphere/floor collisions."""

    def __init__(self, config: SimConfig | None = None) -> None:
        cfg = config if config is not None else SimConfig()
        if cfg.grid_w < 3 or cfg.grid_h < 3:
            raise ValueError("grid_w and grid_h must be at least 3 for bend constraints")

        self.config = cfg
        self.grid_w = int(cfg.grid_w)
        self.grid_h = int(cfg.grid_h)
        self.width = float(cfg.width)
        self.height = float(cfg.height)
        self.top_y = float(cfg.top_y)
        self.init_tilt_deg = float(cfg.init_tilt_deg)
        self.fixed_dt = float(cfg.fixed_dt)
        self.damping = float(cfg.damping)
        self.gravity = np.asarray(cfg.gravity, dtype=np.float64)
        self.jacobi_iters = int(cfg.jacobi_iters)

        self.wind_enabled = bool(cfg.wind_enabled)
        self.wind_dir = normalize(cfg.wind_dir).astype(np.float64)
        self.wind_strength = float(cfg.wind_strength)

        self.num_particles = self.grid_w * self.grid_h
        self.spacing_x = self.width / (self.grid_w - 1)
        self.spacing_y = self.height / (self.grid_h - 1)

        # Particle state buffers
        self.pos = np.zeros((self.num_particles, 3), dtype=np.float64)
        self.prev_pos = np.zeros((self.num_particles, 3), dtype=np.float64)
        self.pinned = np.zeros(self.num_particles, dtype=bool)
        self.inv_mass = np.ones(self.num_particles, dtype=np.float64)
        self.sim_time = 0.0

        # Subsystems
        self.mesh_geom = ClothMeshGeometry(self.grid_w, self.grid_h)
        self.collisions = CollisionSystem(
            sphere_center=cfg.sphere_center,
            sphere_radius=cfg.sphere_radius,
            sphere_margin=cfg.sphere_margin,
            sphere_friction=cfg.sphere_friction,
            floor_y=cfg.floor_y,
            floor_margin=cfg.floor_margin,
            floor_friction=cfg.floor_friction,
        )

        # Initialize particle rest positions, then build constraint rest lengths
        self.reset()
        self.constraints = ConstraintSystem(
            grid_w=self.grid_w,
            grid_h=self.grid_h,
            rest_positions=self.pos,
            stiff_struct=cfg.stiff_struct,
            stiff_shear=cfg.stiff_shear,
            stiff_bend=cfg.stiff_bend,
        )

    # ------------------------------------------------------------------ convenience properties
    @property
    def normals(self) -> np.ndarray:
        return self.mesh_geom.normals

    @property
    def indices(self) -> np.ndarray:
        return self.mesh_geom.indices

    @property
    def counts(self) -> dict[str, int]:
        return self.constraints.counts

    @property
    def sphere_center(self) -> np.ndarray:
        return self.collisions.sphere_center

    @property
    def sphere_radius(self) -> float:
        return self.collisions.sphere_radius

    @property
    def sphere_margin(self) -> float:
        return self.collisions.sphere_margin

    @property
    def floor_y(self) -> float:
        return self.collisions.floor_y

    @property
    def floor_margin(self) -> float:
        return self.collisions.floor_margin

    def compute_normals(self) -> np.ndarray:
        return self.mesh_geom.compute_normals(self.pos)

    def mesh_tuple(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (positions, normals, indices) compatible with common.Lit.mesh()."""
        return self.pos, self.normals, self.indices

    # ------------------------------------------------------------------ reset & step
    def reset(self) -> None:
        """Reset particle positions, velocities, pins, and normals."""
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

    def step(self, on_substep: Callable[[], None] | None = None) -> None:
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

        if on_substep is not None:
            on_substep()

        # 3. Jacobi distance relaxation with position-only collider projection
        def after_iter() -> None:
            if on_substep is not None:
                on_substep()
            self.collisions.resolve(self.pos, self.prev_pos, self.inv_mass, apply_friction=False)

        self.constraints.solve_jacobi(
            self.pos,
            self.inv_mass,
            self.jacobi_iters,
            after_iter_cb=after_iter,
        )

        # 4. Final collision resolution with tangential friction (once per step)
        self.collisions.resolve(self.pos, self.prev_pos, self.inv_mass, apply_friction=True)

        # 5. Recompute area-weighted vertex normals for lighting and wind
        self.compute_normals()
