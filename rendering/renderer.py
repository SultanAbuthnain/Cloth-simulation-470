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
    pts = []
    for c in np.arange(-half_extent, half_extent + 1e-6, step):
        pts += [(-half_extent, y, c), (half_extent, y, c), (c, y, -half_extent), (c, y, half_extent)]
    return np.asarray(pts, dtype=np.float32)


class SceneRenderer:
    def __init__(self, ctx: moderngl.Context, sim) -> None:
        self.ctx, self.sim = ctx, sim
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE)
        self.lit, self.flat = Lit(ctx), Flat(ctx)
        self.lit.set(
            ambient=0.18, shininess=36.0, spec=0.35, gamma=1, use_dir=1,
            dir_to_light=tuple(normalize((0.45, 0.85, 0.55))), dir_col=(0.95, 0.95, 0.92),
            use_point=1, light_pos=(-3.5, 5.5, 4.0), light_col=(0.55, 0.60, 0.70), atten=0.02, use_spot=0, near_far=(0.1, 100.0),
        )
        self.cloth_mesh = self.lit.mesh(sim.mesh_tuple(), dynamic=True)
        self.sphere_mesh = self.lit.mesh(make_sphere(r=sim.sphere_radius, nlat=28, nlon=56))
        self.floor_mesh = self.lit.mesh(make_plane(sx=8.0, sz=8.0))
        self.marker_mesh = self.lit.mesh(make_sphere(r=1.0, nlat=12, nlon=24))
        self.grid_lines = self.flat.lines(_build_floor_grid(8.0, 1.0, 0.002))
        self.bar_lines = self.flat.lines(np.vstack([sim.pos[0], sim.pos[sim.grid_w - 1]]).astype(np.float32))
        self._ident, self._floor_model, self._sphere_model = np.eye(4), translate(0.0, sim.floor_y, 0.0), translate(*sim.sphere_center)

    def render(self, view: np.ndarray, proj: np.ndarray, eye: np.ndarray, drag_idx: int | None = None, show_helpers: bool = True) -> None:
        self.ctx.clear(0.08, 0.09, 0.12, 1.0)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)
        self.lit.set(view=view, proj=proj, cam_pos=tuple(eye))
        self.lit.draw(self.floor_mesh, self._floor_model, color=(0.24, 0.26, 0.30), use_back=0, spec=0.05)
        vp = proj @ view
        if show_helpers:
            self.flat.draw(self.grid_lines, vp, color=(0.35, 0.38, 0.44, 1.0), mode=moderngl.LINES)
        self.lit.draw(self.sphere_mesh, self._sphere_model, color=(0.55, 0.58, 0.64), use_back=0, spec=0.45)
        self.cloth_mesh.update(self.sim.pos, self.sim.normals)
        self.lit.draw(self.cloth_mesh, self._ident, color=(0.95, 0.45, 0.12), back_color=(0.15, 0.45, 0.92), use_back=1, spec=0.25)
        if show_helpers:
            self.flat.draw(self.bar_lines, vp, color=(0.75, 0.78, 0.84, 1.0), mode=moderngl.LINES)
            for idx in (0, self.sim.grid_w - 1):
                self.lit.draw(self.marker_mesh, translate(*self.sim.pos[idx]) @ scale(0.06), color=(0.95, 0.85, 0.25), use_back=0, spec=0.5)
            if drag_idx is not None:
                self.lit.draw(self.marker_mesh, translate(*self.sim.pos[drag_idx]) @ scale(0.075), color=(0.20, 0.95, 0.45), use_back=0, spec=0.5)


class WardrobeRenderer:
    _FRONT_ONLY_PATTERNS = ("atelier", "race_club", "archive")

    def __init__(self, ctx: moderngl.Context, rack_shirts: list, mannequin_shirt) -> None:
        self.ctx = ctx
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE)
        self.shadow_pass = DepthShadowPass(ctx, size=2048)
        self.studio_prog = StudioLitProgram(ctx)
        self.cloth_prog = TexturedClothProgram(ctx)
        self.pattern_textures = create_pattern_textures(ctx, size=1024)

        self.cyc_mesh = self.studio_prog.mesh(make_studio_cyclorama_mesh(), self.shadow_pass)
        self.marker_mesh = self.studio_prog.mesh(make_sphere(r=1.0, nlat=12, nlon=24), self.shadow_pass)
        rail, rods, sphere = make_clothes_rack_meshes()
        self.rail_mesh = self.studio_prog.mesh(rail, self.shadow_pass)
        self.rods_mesh = self.studio_prog.mesh(rods, self.shadow_pass)
        self.studio_sphere_mesh = self.studio_prog.mesh(sphere, self.shadow_pass)
        hook, wood = make_hanger_meshes()
        self.hanger_hook_mesh = self.studio_prog.mesh(hook, self.shadow_pass)
        self.hanger_wood_mesh = self.studio_prog.mesh(wood, self.shadow_pass)
        body, podium, trim = make_mannequin_meshes()
        self.mannequin_body_mesh = self.studio_prog.mesh(body, self.shadow_pass)
        self.mannequin_podium_mesh = self.studio_prog.mesh(podium, self.shadow_pass)
        self.mannequin_trim_mesh = self.studio_prog.mesh(trim, self.shadow_pass)

        self.rack_shirt_meshes = [self.cloth_prog.mesh(s, shadow_prog=self.shadow_pass.prog) for s in rack_shirts]
        self.mannequin_cloth_mesh = self.cloth_prog.mesh(mannequin_shirt, shadow_prog=self.shadow_pass.prog)
        self._ident = np.eye(4)
        self.lighting_idx = 0
        self.apply_lighting_preset(0)

    def apply_lighting_preset(self, idx: int) -> LightingPreset:
        self.lighting_idx = int(idx) % len(LIGHTING_PRESETS)
        p = LIGHTING_PRESETS[self.lighting_idx]
        light = dict(
            key_dir=tuple(normalize(p.key_dir)), key_col=p.key_col,
            fill_dir=tuple(normalize(p.fill_dir)), fill_col=p.fill_col,
            rim_dir=tuple(normalize(p.rim_dir)), rim_col=p.rim_col,
            ambient_sky=p.ambient_sky, ambient_ground=p.ambient_ground,
            shadow_strength=p.shadow_strength,
        )
        self.studio_prog.set(**light, pool_center=p.pool_center, pool_gain=p.pool_gain, vignette=p.vignette)
        self.cloth_prog.set(**light)
        return p

    def cycle_lighting_preset(self) -> str:
        return self.apply_lighting_preset(self.lighting_idx + 1).name

    def rebuild_mannequin_cloth(self, mannequin_shirt) -> None:
        self.mannequin_cloth_mesh.release()
        self.mannequin_cloth_mesh = self.cloth_prog.mesh(mannequin_shirt, shadow_prog=self.shadow_pass.prog)

    def _begin_main_pass(self, p: LightingPreset, view, proj, light_vp, eye) -> None:
        self.shadow_pass.end()
        self.ctx.clear(*p.clear_color, 1.0)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)
        self.shadow_pass.depth_tex.use(1)
        cam = tuple(eye)
        self.studio_prog.set(view=view, proj=proj, light_vp=light_vp, cam_pos=cam)
        self.cloth_prog.set(view=view, proj=proj, light_vp=light_vp, cam_pos=cam)
        self.studio_prog.draw(self.cyc_mesh, self._ident, p.cyc_color, roughness=0.92, is_cyclorama=True, normal_bias=0.022)

    def render_rack(self, shirts: list, view, proj, eye, selected_idx=0, drag_shirt_idx=None, drag_particle_idx=None, snap_x=None) -> None:
        p = LIGHTING_PRESETS[self.lighting_idx]
        for s, gm in zip(shirts, self.rack_shirt_meshes):
            gm.update(s.pos, s.normals)

        lvp = self.shadow_pass.compute_light_vp(p.key_dir, (0.2, 1.5, -0.3), half_w=5.5, half_h=4.2)
        self.shadow_pass.begin()
        self.shadow_pass.draw_vao(self.studio_sphere_mesh.shadow_vao)
        for s, gm in zip(shirts, self.rack_shirt_meshes):
            if s.is_hung:
                hm = translate(*s.hanger_pos)
                self.shadow_pass.draw_vao(self.hanger_hook_mesh.shadow_vao, hm)
                self.shadow_pass.draw_vao(self.hanger_wood_mesh.shadow_vao, hm)
            self.shadow_pass.draw_vao(gm.shadow_vao)

        self._begin_main_pass(p, view, proj, lvp, eye)
        self.studio_prog.draw(self.rail_mesh, self._ident, (0.08, 0.08, 0.09), roughness=0.28, metallic=0.45)
        self.studio_prog.draw(self.rods_mesh, self._ident, (0.08, 0.08, 0.09), roughness=0.28, metallic=0.45)
        self.studio_prog.draw(self.studio_sphere_mesh, self._ident, (0.17, 0.17, 0.18), roughness=0.82, stone_grain=1.0)
        if snap_x is not None:
            self.studio_prog.draw(self.marker_mesh, translate(snap_x, RACK_ROD_Y, 0.0) @ scale(0.080), (0.24, 0.88, 0.45), roughness=0.35)

        for i, (s, gm) in enumerate(zip(shirts, self.rack_shirt_meshes)):
            if s.is_hung:
                hm = translate(*s.hanger_pos)
                self.studio_prog.draw(self.hanger_hook_mesh, hm, (0.30, 0.30, 0.32) if i == selected_idx else (0.08, 0.08, 0.09), roughness=0.26, metallic=0.45)
                self.studio_prog.draw(self.hanger_wood_mesh, hm, (0.07, 0.07, 0.08), roughness=0.38, metallic=0.05)
            self.cloth_prog.draw(gm, self.pattern_textures[s.pattern_key], s.front_color, s.accent_color, s.detail_color, s.back_color, front_only_graphic=(s.pattern_key in self._FRONT_ONLY_PATTERNS))

        if drag_shirt_idx is not None and drag_particle_idx is not None:
            self.studio_prog.draw(self.marker_mesh, translate(*shirts[drag_shirt_idx].pos[drag_particle_idx]) @ scale(0.070), (0.24, 0.90, 0.45), roughness=0.35)

    def render_mannequin(self, shirt, view, proj, eye, drag_particle_idx=None) -> None:
        p = LIGHTING_PRESETS[self.lighting_idx]
        self.mannequin_cloth_mesh.update(shirt.pos, shirt.normals)
        lvp = self.shadow_pass.compute_light_vp(p.key_dir, (0.0, 1.8, -0.2), half_w=3.8, half_h=3.8)
        self.shadow_pass.begin()
        self.shadow_pass.draw_vao(self.mannequin_podium_mesh.shadow_vao)
        self.shadow_pass.draw_vao(self.mannequin_body_mesh.shadow_vao)
        self.shadow_pass.draw_vao(self.mannequin_cloth_mesh.shadow_vao)

        self._begin_main_pass(p, view, proj, lvp, eye)
        self.studio_prog.draw(self.mannequin_podium_mesh, self._ident, (0.94, 0.93, 0.91), roughness=0.65)
        self.studio_prog.draw(self.mannequin_trim_mesh, self._ident, (0.14, 0.14, 0.15), roughness=0.30, metallic=0.45)
        self.studio_prog.draw(self.mannequin_body_mesh, self._ident, (0.91, 0.88, 0.84), roughness=0.52)
        self.cloth_prog.draw(self.mannequin_cloth_mesh, self.pattern_textures[shirt.pattern_key], shirt.front_color, shirt.accent_color, shirt.detail_color, shirt.back_color, front_only_graphic=(shirt.pattern_key in self._FRONT_ONLY_PATTERNS))
        if drag_particle_idx is not None:
            self.studio_prog.draw(self.marker_mesh, translate(*shirt.pos[drag_particle_idx]) @ scale(0.065), (0.24, 0.90, 0.45), roughness=0.35)
