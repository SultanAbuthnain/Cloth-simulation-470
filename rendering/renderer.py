"""renderer.py - ModernGL renderers for classic cloth, clothes rack, and mannequin modes."""
from __future__ import annotations

import moderngl
import numpy as np

from common import Flat, Lit, make_plane, make_sphere, normalize, scale, translate
from config import RACK_ROD_Y
from rendering.props import make_clothes_rack_meshes, make_hanger_mesh, make_mannequin_meshes


def _build_floor_grid(half_extent: float = 8.0, step: float = 1.0, y: float = 0.002) -> np.ndarray:
    """Create line-segment vertices for a subtle ground grid at height y."""
    pts = []
    coords = np.arange(-half_extent, half_extent + 1e-6, step)
    for c in coords:
        pts.append((-half_extent, y, c))
        pts.append((half_extent, y, c))
        pts.append((c, y, -half_extent))
        pts.append((c, y, half_extent))
    return np.asarray(pts, dtype=np.float32)


class SceneRenderer:
    """Renders classic single-sheet two-sided cloth, sphere, floor, and markers."""

    def __init__(self, ctx: moderngl.Context, sim) -> None:
        self.ctx = ctx
        self.sim = sim

        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)

        self.lit = Lit(self.ctx)
        self.flat = Flat(self.ctx)

        self.lit.set(
            ambient=0.18,
            shininess=36.0,
            spec=0.35,
            gamma=1,
            use_dir=1,
            dir_to_light=tuple(normalize((0.45, 0.85, 0.55))),
            dir_col=(0.95, 0.95, 0.92),
            use_point=1,
            light_pos=(-3.5, 5.5, 4.0),
            light_col=(0.55, 0.60, 0.70),
            atten=0.02,
            use_spot=0,
            near_far=(0.1, 100.0),
        )

        self.cloth_mesh = self.lit.mesh(sim.mesh_tuple(), dynamic=True)
        self.sphere_mesh = self.lit.mesh(make_sphere(r=sim.sphere_radius, nlat=28, nlon=56))
        self.floor_mesh = self.lit.mesh(make_plane(sx=8.0, sz=8.0))
        self.marker_mesh = self.lit.mesh(make_sphere(r=1.0, nlat=12, nlon=24))
        self.grid_lines = self.flat.lines(_build_floor_grid(8.0, 1.0, 0.002))

        p_left = sim.pos[0]
        p_right = sim.pos[sim.grid_w - 1]
        self.bar_lines = self.flat.lines(np.vstack([p_left, p_right]).astype(np.float32))

        self._ident = np.eye(4)
        self._floor_model = translate(0.0, sim.floor_y, 0.0)
        self._sphere_model = translate(*sim.sphere_center)

    def render(
        self,
        view: np.ndarray,
        proj: np.ndarray,
        eye: np.ndarray,
        drag_idx: int | None = None,
        show_helpers: bool = True,
    ) -> None:
        """Render one frame of the classic cloth scene."""
        self.ctx.clear(0.08, 0.09, 0.12, 1.0)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)

        self.lit.set(view=view, proj=proj, cam_pos=tuple(eye))

        self.lit.draw(
            self.floor_mesh,
            self._floor_model,
            color=(0.24, 0.26, 0.30),
            use_back=0,
            spec=0.05,
        )
        if show_helpers:
            vp = proj @ view
            self.flat.draw(
                self.grid_lines,
                vp,
                color=(0.35, 0.38, 0.44, 1.0),
                mode=moderngl.LINES,
            )

        self.lit.draw(
            self.sphere_mesh,
            self._sphere_model,
            color=(0.55, 0.58, 0.64),
            use_back=0,
            spec=0.45,
        )

        self.cloth_mesh.update(self.sim.pos, self.sim.normals)
        self.lit.draw(
            self.cloth_mesh,
            self._ident,
            color=(0.95, 0.45, 0.12),
            back_color=(0.15, 0.45, 0.92),
            use_back=1,
            spec=0.25,
        )

        if show_helpers:
            vp = proj @ view
            self.flat.draw(
                self.bar_lines,
                vp,
                color=(0.75, 0.78, 0.84, 1.0),
                mode=moderngl.LINES,
            )
            for pin_idx in (0, self.sim.grid_w - 1):
                p = self.sim.pos[pin_idx]
                self.lit.draw(
                    self.marker_mesh,
                    translate(*p) @ scale(0.06),
                    color=(0.95, 0.85, 0.25),
                    use_back=0,
                    spec=0.5,
                )

            if drag_idx is not None:
                dp = self.sim.pos[drag_idx]
                self.lit.draw(
                    self.marker_mesh,
                    translate(*dp) @ scale(0.075),
                    color=(0.20, 0.95, 0.45),
                    use_back=0,
                    spec=0.5,
                )


class WardrobeRenderer:
    """Renders the white studio base, clothes rack with 3 T-shirts, and mannequin mode."""

    def __init__(self, ctx: moderngl.Context, rack_shirts: list, mannequin_shirt) -> None:
        self.ctx = ctx
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)

        self.lit = Lit(self.ctx)
        self.flat = Flat(self.ctx)

        # Studio lighting tuned for a crisp white base and vivid two-sided fabrics
        self.lit.set(
            ambient=0.30,
            shininess=32.0,
            spec=0.25,
            gamma=1,
            use_dir=1,
            dir_to_light=tuple(normalize((0.40, 0.88, 0.55))),
            dir_col=(0.92, 0.92, 0.90),
            use_point=1,
            light_pos=(-3.2, 5.8, 5.2),
            light_col=(0.55, 0.58, 0.65),
            atten=0.015,
            use_spot=0,
            near_far=(0.1, 100.0),
        )

        # White studio base floor + subtle light-gray floor grid
        self.floor_mesh = self.lit.mesh(make_plane(sx=9.5, sz=9.5))
        self.grid_lines = self.flat.lines(_build_floor_grid(9.0, 1.0, 0.002))
        self.marker_mesh = self.lit.mesh(make_sphere(r=1.0, nlat=12, nlon=24))

        # Clothes rack & hanger meshes
        rack_metal, rack_white_base = make_clothes_rack_meshes()
        self.rack_metal_mesh = self.lit.mesh(rack_metal)
        self.rack_base_mesh = self.lit.mesh(rack_white_base)
        self.hanger_mesh = self.lit.mesh(make_hanger_mesh())

        # Mannequin body & white stand meshes
        body_geom, stand_geom = make_mannequin_meshes()
        self.mannequin_body_mesh = self.lit.mesh(body_geom)
        self.mannequin_stand_mesh = self.lit.mesh(stand_geom)

        # Dynamic GPU meshes for the 3 rack shirts & the mannequin shirt
        self.rack_shirt_meshes = [self.lit.mesh(s.mesh_tuple(), dynamic=True) for s in rack_shirts]
        self.mannequin_cloth_mesh = self.lit.mesh(mannequin_shirt.mesh_tuple(), dynamic=True)

        self._ident = np.eye(4)

    def rebuild_mannequin_cloth(self, mannequin_shirt) -> None:
        """Reallocate GPU buffers when the mannequin's T-shirt style changes."""
        self.mannequin_cloth_mesh.vbo.release()
        self.mannequin_cloth_mesh.ibo.release()
        self.mannequin_cloth_mesh.vao.release()
        self.mannequin_cloth_mesh = self.lit.mesh(mannequin_shirt.mesh_tuple(), dynamic=True)

    def _draw_white_base(self, view: np.ndarray, proj: np.ndarray) -> None:
        self.lit.draw(
            self.floor_mesh,
            self._ident,
            color=(0.95, 0.96, 0.97),
            use_back=0,
            spec=0.06,
        )
        self.flat.draw(
            self.grid_lines,
            proj @ view,
            color=(0.82, 0.84, 0.88, 1.0),
            mode=moderngl.LINES,
        )

    def render_rack(
        self,
        shirts: list,
        view: np.ndarray,
        proj: np.ndarray,
        eye: np.ndarray,
        selected_idx: int = 0,
        drag_shirt_idx: int | None = None,
        drag_particle_idx: int | None = None,
        snap_x: float | None = None,
    ) -> None:
        """Render the white base, clothes rack, hangers, and 3 simulated T-shirts."""
        self.ctx.clear(0.86, 0.89, 0.93, 1.0)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)
        self.lit.set(view=view, proj=proj, cam_pos=tuple(eye))

        self._draw_white_base(view, proj)

        # Clothes rack (white sled base + brushed chrome frame)
        self.lit.draw(
            self.rack_base_mesh,
            self._ident,
            color=(0.94, 0.95, 0.96),
            use_back=0,
            spec=0.18,
        )
        self.lit.draw(
            self.rack_metal_mesh,
            self._ident,
            color=(0.66, 0.70, 0.75),
            use_back=0,
            spec=0.60,
        )

        # Snap-to-rack indicator ring on the rod when carrying an unhung shirt near the rack
        if snap_x is not None:
            self.lit.draw(
                self.marker_mesh,
                translate(snap_x, RACK_ROD_Y, 0.0) @ scale(0.085),
                color=(0.20, 0.90, 0.45),
                use_back=0,
                spec=0.4,
            )

        # Hangers & dynamic T-shirt meshes
        for i, (shirt, gl_mesh) in enumerate(zip(shirts, self.rack_shirt_meshes)):
            if shirt.is_hung:
                h_col = (0.95, 0.82, 0.25) if i == selected_idx else (0.58, 0.42, 0.28)
                self.lit.draw(
                    self.hanger_mesh,
                    translate(*shirt.hanger_pos),
                    color=h_col,
                    use_back=0,
                    spec=0.30,
                )

            gl_mesh.update(shirt.pos, shirt.normals)
            self.lit.draw(
                gl_mesh,
                self._ident,
                color=shirt.front_color,
                back_color=shirt.back_color,
                use_back=1,
                spec=0.18,
            )

        if drag_shirt_idx is not None and drag_particle_idx is not None:
            dp = shirts[drag_shirt_idx].pos[drag_particle_idx]
            self.lit.draw(
                self.marker_mesh,
                translate(*dp) @ scale(0.075),
                color=(0.20, 0.95, 0.45),
                use_back=0,
                spec=0.5,
            )

    def render_mannequin(
        self,
        shirt,
        view: np.ndarray,
        proj: np.ndarray,
        eye: np.ndarray,
        drag_particle_idx: int | None = None,
    ) -> None:
        """Render the white base, sculpted mannequin, and worn simulated T-shirt."""
        self.ctx.clear(0.86, 0.89, 0.93, 1.0)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)
        self.lit.set(view=view, proj=proj, cam_pos=tuple(eye))

        self._draw_white_base(view, proj)

        # White pedestal stand + matte studio mannequin body
        self.lit.draw(
            self.mannequin_stand_mesh,
            self._ident,
            color=(0.94, 0.95, 0.96),
            use_back=0,
            spec=0.25,
        )
        self.lit.draw(
            self.mannequin_body_mesh,
            self._ident,
            color=(0.89, 0.85, 0.79),
            use_back=0,
            spec=0.15,
        )

        # Dynamic T-shirt mesh worn on the mannequin
        self.mannequin_cloth_mesh.update(shirt.pos, shirt.normals)
        self.lit.draw(
            self.mannequin_cloth_mesh,
            self._ident,
            color=shirt.front_color,
            back_color=shirt.back_color,
            use_back=1,
            spec=0.18,
        )

        if drag_particle_idx is not None:
            dp = shirt.pos[drag_particle_idx]
            self.lit.draw(
                self.marker_mesh,
                translate(*dp) @ scale(0.065),
                color=(0.20, 0.95, 0.45),
                use_back=0,
                spec=0.5,
            )
