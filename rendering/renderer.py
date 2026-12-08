"""renderer.py - ModernGL renderers for classic cloth, terracotta studio rack, and mannequin modes."""
from __future__ import annotations

import moderngl
import numpy as np

from common import Flat, Lit, make_plane, make_sphere, normalize, scale, translate
from config import LIGHTING_PRESETS, RACK_ROD_Y, LightingPreset
from rendering.cloth_shader import TexturedClothProgram
from rendering.props import (
    make_clothes_rack_meshes,
    make_hanger_meshes,
    make_mannequin_meshes,
    make_studio_cyclorama_mesh,
)
from rendering.studio_shader import DepthShadowPass, StudioLitProgram
from rendering.textures import create_pattern_textures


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
    """Renders the terracotta studio cyclorama, 2-pass PCF shadow-mapped clothes rack, and mannequin."""

    _FRONT_ONLY_PATTERNS = ("atelier", "race_club", "archive")

    def __init__(self, ctx: moderngl.Context, rack_shirts: list, mannequin_shirt) -> None:
        self.ctx = ctx
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)

        # Shadow map pass + 3-point ACES Filmic studio programs
        self.shadow_pass = DepthShadowPass(self.ctx, size=2048)
        self.studio_prog = StudioLitProgram(self.ctx)
        self.cloth_prog = TexturedClothProgram(self.ctx)
        self.pattern_textures = create_pattern_textures(self.ctx, size=1024)

        self.cyc_mesh = self.studio_prog.mesh(make_studio_cyclorama_mesh(), self.shadow_pass)
        self.marker_mesh = self.studio_prog.mesh(make_sphere(r=1.0, nlat=12, nlon=24), self.shadow_pass)

        # Minimalist suspended matte-black rail, suspension rods, & architectural stone sphere
        rail_geom, rods_geom, sphere_geom = make_clothes_rack_meshes()
        self.rail_mesh = self.studio_prog.mesh(rail_geom, self.shadow_pass)
        self.rods_mesh = self.studio_prog.mesh(rods_geom, self.shadow_pass)
        self.studio_sphere_mesh = self.studio_prog.mesh(sphere_geom, self.shadow_pass)

        # Sculpted matte-black boutique hangers
        hook_geom, wood_geom = make_hanger_meshes()
        self.hanger_hook_mesh = self.studio_prog.mesh(hook_geom, self.shadow_pass)
        self.hanger_wood_mesh = self.studio_prog.mesh(wood_geom, self.shadow_pass)

        # Full-body sculpted mannequin & off-white studio display podium
        body_geom, podium_geom, trim_geom = make_mannequin_meshes()
        self.mannequin_body_mesh = self.studio_prog.mesh(body_geom, self.shadow_pass)
        self.mannequin_podium_mesh = self.studio_prog.mesh(podium_geom, self.shadow_pass)
        self.mannequin_trim_mesh = self.studio_prog.mesh(trim_geom, self.shadow_pass)

        # Dynamic GPU meshes for the 3 rack shirts & the mannequin shirt
        self.rack_shirt_meshes = [
            self.cloth_prog.mesh(s, shadow_prog=self.shadow_pass.prog) for s in rack_shirts
        ]
        self.mannequin_cloth_mesh = self.cloth_prog.mesh(
            mannequin_shirt, shadow_prog=self.shadow_pass.prog
        )

        self._ident = np.eye(4)
        self.lighting_idx = 0
        self.apply_lighting_preset(0)

    def apply_lighting_preset(self, idx: int) -> LightingPreset:
        """Apply one of the studio cyclorama & 3-point lighting presets to both shaders."""
        self.lighting_idx = int(idx) % len(LIGHTING_PRESETS)
        preset = LIGHTING_PRESETS[self.lighting_idx]
        kd = tuple(normalize(preset.key_dir))
        fd = tuple(normalize(preset.fill_dir))
        rd = tuple(normalize(preset.rim_dir))

        common_light = dict(
            key_dir=kd,
            key_col=preset.key_col,
            fill_dir=fd,
            fill_col=preset.fill_col,
            rim_dir=rd,
            rim_col=preset.rim_col,
            ambient_sky=preset.ambient_sky,
            ambient_ground=preset.ambient_ground,
            shadow_strength=preset.shadow_strength,
        )
        self.studio_prog.set(
            **common_light,
            pool_center=preset.pool_center,
            pool_gain=preset.pool_gain,
            vignette=preset.vignette,
        )
        self.cloth_prog.set(**common_light)
        return preset

    def cycle_lighting_preset(self) -> str:
        """Cycle to the next studio lighting preset and return its label."""
        preset = self.apply_lighting_preset(self.lighting_idx + 1)
        return preset.name

    def rebuild_mannequin_cloth(self, mannequin_shirt) -> None:
        """Reallocate GPU buffers when the mannequin's T-shirt style changes."""
        self.mannequin_cloth_mesh.release()
        self.mannequin_cloth_mesh = self.cloth_prog.mesh(
            mannequin_shirt, shadow_prog=self.shadow_pass.prog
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
        """Render studio cyclorama, suspended rail, hangers, sphere, and 3 simulated T-shirts."""
        preset = LIGHTING_PRESETS[self.lighting_idx]

        # Upload latest simulated vertex positions once per frame
        for shirt, gl_mesh in zip(shirts, self.rack_shirt_meshes):
            gl_mesh.update(shirt.pos, shirt.normals)

        # Pass 1: 2048x2048 depth shadow map from the studio key softbox
        light_vp = self.shadow_pass.compute_light_vp(
            preset.key_dir, target=(0.2, 1.5, -0.3), half_w=5.5, half_h=4.2
        )
        self.shadow_pass.begin()
        self.shadow_pass.draw_vao(self.studio_sphere_mesh.shadow_vao)
        for shirt, gl_mesh in zip(shirts, self.rack_shirt_meshes):
            if shirt.is_hung:
                hm = translate(*shirt.hanger_pos)
                self.shadow_pass.draw_vao(self.hanger_hook_mesh.shadow_vao, hm)
                self.shadow_pass.draw_vao(self.hanger_wood_mesh.shadow_vao, hm)
            self.shadow_pass.draw_vao(gl_mesh.shadow_vao)
        self.shadow_pass.end()

        # Pass 2: Full 3-point studio shaded scene onto the active screen/offscreen FBO
        self.ctx.clear(*preset.clear_color, 1.0)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)
        self.shadow_pass.depth_tex.use(1)

        cam = tuple(eye)
        self.studio_prog.set(view=view, proj=proj, light_vp=light_vp, cam_pos=cam)
        self.cloth_prog.set(view=view, proj=proj, light_vp=light_vp, cam_pos=cam)

        # Seamless curved studio cyclorama
        self.studio_prog.draw(
            self.cyc_mesh,
            self._ident,
            base_color=preset.cyc_color,
            roughness=0.92,
            metallic=0.0,
            is_cyclorama=True,
            normal_bias=0.022,
        )

        # Suspended matte-black bar & ceiling rods
        self.studio_prog.draw(
            self.rail_mesh,
            self._ident,
            base_color=(0.08, 0.08, 0.09),
            roughness=0.28,
            metallic=0.45,
        )
        self.studio_prog.draw(
            self.rods_mesh,
            self._ident,
            base_color=(0.08, 0.08, 0.09),
            roughness=0.28,
            metallic=0.45,
        )

        # Architectural matte-charcoal stone/plaster sphere on the floor
        self.studio_prog.draw(
            self.studio_sphere_mesh,
            self._ident,
            base_color=(0.17, 0.17, 0.18),
            roughness=0.82,
            metallic=0.0,
            stone_grain=1.0,
        )

        # Snap-to-rack indicator on rail when carrying an unhung shirt
        if snap_x is not None:
            self.studio_prog.draw(
                self.marker_mesh,
                translate(snap_x, RACK_ROD_Y, 0.0) @ scale(0.080),
                base_color=(0.24, 0.88, 0.45),
                roughness=0.35,
            )

        # Matte-black hangers & dynamic editorial T-shirts
        for i, (shirt, gl_mesh) in enumerate(zip(shirts, self.rack_shirt_meshes)):
            if shirt.is_hung:
                hm = translate(*shirt.hanger_pos)
                hook_col = (0.30, 0.30, 0.32) if i == selected_idx else (0.08, 0.08, 0.09)
                self.studio_prog.draw(
                    self.hanger_hook_mesh,
                    hm,
                    base_color=hook_col,
                    roughness=0.26,
                    metallic=0.45,
                )
                self.studio_prog.draw(
                    self.hanger_wood_mesh,
                    hm,
                    base_color=(0.07, 0.07, 0.08),
                    roughness=0.38,
                    metallic=0.05,
                )

            self.cloth_prog.draw(
                gl_mesh,
                self.pattern_textures[shirt.pattern_key],
                shirt.front_color,
                shirt.accent_color,
                shirt.detail_color,
                shirt.back_color,
                front_only_graphic=(shirt.pattern_key in self._FRONT_ONLY_PATTERNS),
            )

        if drag_shirt_idx is not None and drag_particle_idx is not None:
            dp = shirts[drag_shirt_idx].pos[drag_particle_idx]
            self.studio_prog.draw(
                self.marker_mesh,
                translate(*dp) @ scale(0.070),
                base_color=(0.24, 0.90, 0.45),
                roughness=0.35,
            )

    def render_mannequin(
        self,
        shirt,
        view: np.ndarray,
        proj: np.ndarray,
        eye: np.ndarray,
        drag_particle_idx: int | None = None,
    ) -> None:
        """Render the studio cyclorama, podium, full-body mannequin, and worn T-shirt."""
        preset = LIGHTING_PRESETS[self.lighting_idx]
        self.mannequin_cloth_mesh.update(shirt.pos, shirt.normals)

        # Pass 1: Depth shadow map
        light_vp = self.shadow_pass.compute_light_vp(
            preset.key_dir, target=(0.0, 1.8, -0.2), half_w=3.8, half_h=3.8
        )
        self.shadow_pass.begin()
        self.shadow_pass.draw_vao(self.mannequin_podium_mesh.shadow_vao)
        self.shadow_pass.draw_vao(self.mannequin_body_mesh.shadow_vao)
        self.shadow_pass.draw_vao(self.mannequin_cloth_mesh.shadow_vao)
        self.shadow_pass.end()

        # Pass 2: Main studio shaded render
        self.ctx.clear(*preset.clear_color, 1.0)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)
        self.shadow_pass.depth_tex.use(1)

        cam = tuple(eye)
        self.studio_prog.set(view=view, proj=proj, light_vp=light_vp, cam_pos=cam)
        self.cloth_prog.set(view=view, proj=proj, light_vp=light_vp, cam_pos=cam)

        self.studio_prog.draw(
            self.cyc_mesh,
            self._ident,
            base_color=preset.cyc_color,
            roughness=0.92,
            metallic=0.0,
            is_cyclorama=True,
            normal_bias=0.022,
        )
        self.studio_prog.draw(
            self.mannequin_podium_mesh,
            self._ident,
            base_color=(0.94, 0.93, 0.91),
            roughness=0.65,
        )
        self.studio_prog.draw(
            self.mannequin_trim_mesh,
            self._ident,
            base_color=(0.14, 0.14, 0.15),
            roughness=0.30,
            metallic=0.45,
        )
        self.studio_prog.draw(
            self.mannequin_body_mesh,
            self._ident,
            base_color=(0.91, 0.88, 0.84),
            roughness=0.52,
        )

        self.cloth_prog.draw(
            self.mannequin_cloth_mesh,
            self.pattern_textures[shirt.pattern_key],
            shirt.front_color,
            shirt.accent_color,
            shirt.detail_color,
            shirt.back_color,
            front_only_graphic=(shirt.pattern_key in self._FRONT_ONLY_PATTERNS),
        )

        if drag_particle_idx is not None:
            dp = shirt.pos[drag_particle_idx]
            self.studio_prog.draw(
                self.marker_mesh,
                translate(*dp) @ scale(0.065),
                base_color=(0.24, 0.90, 0.45),
                roughness=0.35,
            )
