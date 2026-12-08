"""studio_shader.py - Real-time 2048x2048 PCF shadow pass & 3-point ACES Filmic studio shader."""
from __future__ import annotations

import moderngl
import numpy as np

from common import look_at, normalize, ortho, setu


SHADOW_VS = """
#version 330
uniform mat4 light_vp;
uniform mat4 model;
in vec3 in_pos;
void main() {
    gl_Position = light_vp * model * vec4(in_pos, 1.0);
}
"""

SHADOW_FS = """
#version 330
void main() {}
"""

STUDIO_VS = """
#version 330
uniform mat4 model;
uniform mat4 view;
uniform mat4 proj;
uniform mat4 light_vp;
in vec3 in_pos;
in vec3 in_nrm;
out vec3 v_pos;
out vec3 v_nrm;
out vec4 v_light_pos;
void main() {
    vec4 w = model * vec4(in_pos, 1.0);
    v_pos = w.xyz;
    v_nrm = transpose(inverse(mat3(model))) * in_nrm;
    v_light_pos = light_vp * w;
    gl_Position = proj * view * w;
}
"""

STUDIO_FS = """
#version 330
in vec3 v_pos;
in vec3 v_nrm;
in vec4 v_light_pos;

uniform sampler2D shadow_map;
uniform mat4 light_vp;

uniform vec3 cam_pos;
uniform vec3 base_color;
uniform float roughness;
uniform float metallic;
uniform float shadow_strength;
uniform float normal_bias;

uniform vec3 key_dir;
uniform vec3 key_col;
uniform vec3 fill_dir;
uniform vec3 fill_col;
uniform vec3 rim_dir;
uniform vec3 rim_col;
uniform vec3 ambient_sky;
uniform vec3 ambient_ground;

uniform int is_cyclorama;
uniform vec3 pool_center;
uniform float pool_gain;
uniform float vignette;
uniform float stone_grain;

out vec4 frag;

vec3 to_lin(vec3 c) { return pow(max(c, vec3(0.0)), vec3(2.2)); }

vec3 aces_tonemap(vec3 x) {
    float a = 2.51;
    float b = 0.03;
    float c = 2.43;
    float d = 0.59;
    float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

float sample_shadow(vec3 world_pos, vec3 N, vec3 L) {
    vec3 biased_pos = world_pos + N * normal_bias;
    vec4 lp = light_vp * vec4(biased_pos, 1.0);
    vec3 proj_c = (lp.xyz / max(lp.w, 1e-6)) * 0.5 + 0.5;
    if (proj_c.z > 1.0 || proj_c.x < 0.01 || proj_c.x > 0.99 || proj_c.y < 0.01 || proj_c.y > 0.99) {
        return 1.0;
    }

    float ndotl = clamp(dot(N, L), 0.0, 1.0);
    float bias = mix(0.0024, 0.0005, ndotl);

    vec2 texel = 1.0 / vec2(textureSize(shadow_map, 0));
    float radius = 5.4;
    float rot = hash12(gl_FragCoord.xy) * 6.2831853;
    float sr = sin(rot);
    float cr = cos(rot);

    float lit = 0.0;
    const int SAMPLES = 16;
    for (int i = 0; i < SAMPLES; i++) {
        float fi = float(i) + 0.5;
        float r = sqrt(fi / float(SAMPLES)) * radius;
        float theta = fi * 2.39996323;
        vec2 o = vec2(cos(theta), sin(theta)) * r;
        vec2 rot_o = vec2(o.x * cr - o.y * sr, o.x * sr + o.y * cr);
        float d = texture(shadow_map, clamp(proj_c.xy + rot_o * texel, vec2(0.001), vec2(0.999))).r;
        lit += (proj_c.z - bias <= d) ? 1.0 : 0.0;
    }
    lit /= float(SAMPLES);
    return mix(1.0 - shadow_strength, 1.0, lit);
}

float stone_noise(vec3 p) {
    float n1 = sin(p.x * 11.3 + sin(p.y * 7.7)) * cos(p.z * 9.1 + cos(p.x * 5.3));
    float n2 = sin(p.y * 23.1 - p.z * 17.9) * cos(p.x * 19.7 + p.y * 13.3);
    float n3 = sin(dot(p, vec3(37.0, 29.0, 41.0)));
    return 0.55 * n1 + 0.30 * n2 + 0.15 * n3;
}

vec3 studio_brdf(vec3 N, vec3 V, vec3 L, vec3 albedo, vec3 lc, float wrap, float rough, float metal) {
    float nl_raw = dot(N, L);
    float nl = max((nl_raw + wrap) / (1.0 + wrap), 0.0);
    vec3 diff_col = albedo * (1.0 - 0.85 * metal);

    vec3 H = normalize(L + V);
    float nh = max(dot(N, H), 0.0);
    float shin = mix(160.0, 10.0, rough * rough);
    float norm_f = (shin + 8.0) / 25.1327;
    float spec_str = mix(0.045, 0.55, metal) * (1.0 - 0.78 * rough);
    vec3 spec_tint = mix(vec3(1.0), albedo, metal);
    float spec = (nl_raw > 0.0 ? 1.0 : 0.0) * pow(nh, shin) * spec_str * (0.25 + 0.12 * norm_f);

    return (diff_col * (nl / 3.14159) * 2.25 + spec_tint * spec) * lc;
}

void main() {
    vec3 N = normalize(v_nrm);
    vec3 V = normalize(cam_pos - v_pos);
    vec3 kd = normalize(key_dir);
    vec3 fd = normalize(fill_dir);
    vec3 rd = normalize(rim_dir);

    vec3 albedo = to_lin(base_color);
    float eff_rough = clamp(roughness, 0.05, 0.99);

    if (stone_grain > 0.0) {
        float g = stone_noise(v_pos * 2.4);
        albedo *= (1.0 + 0.095 * stone_grain * g);
        eff_rough = clamp(eff_rough + 0.08 * g, 0.1, 0.99);
    }

    float pool_mult = 1.0;
    if (is_cyclorama == 1) {
        vec3 delta = (v_pos - pool_center) * vec3(0.24, 0.34, 0.28);
        float d2 = dot(delta, delta);
        float softbox = exp(-d2 * 0.55);
        float edge_falloff = exp(-dot(v_pos.xy - vec2(0.4, 1.7), v_pos.xy - vec2(0.4, 1.7)) * 0.017 * vignette);
        pool_mult = (0.76 + pool_gain * 1.65 * softbox) * mix(1.0, edge_falloff, 0.85);
    }

    float vis = sample_shadow(v_pos, N, kd);
    float hemi = 0.5 + 0.5 * N.y;
    vec3 col = albedo * mix(to_lin(ambient_ground), to_lin(ambient_sky), hemi) * pool_mult;

    col += studio_brdf(N, V, kd, albedo, key_col * pool_mult, 0.14, eff_rough, metallic) * vis;
    col += studio_brdf(N, V, fd, albedo, fill_col * pool_mult, 0.35, min(eff_rough + 0.15, 0.99), metallic * 0.4);

    float fres = pow(1.0 - max(dot(N, V), 0.0), 3.0);
    float rim_diff = max(dot(N, rd), 0.0);
    col += (albedo * rim_diff * 0.25 + mix(vec3(0.18), albedo, 0.45) * fres * (0.45 + 0.55 * rim_diff)) * rim_col;

    col = aces_tonemap(col * 0.95);
    col = pow(max(col, vec3(0.0)), vec3(1.0 / 2.2));
    frag = vec4(col, 1.0);
}
"""


class DepthShadowPass:
    """2048x2048 orthographic depth shadow map pass for studio props and cloth."""

    def __init__(self, ctx: moderngl.Context, size: int = 2048) -> None:
        self.ctx = ctx
        self.size = int(size)
        self.depth_tex = ctx.depth_texture((self.size, self.size))
        self.depth_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.depth_tex.repeat_x = False
        self.depth_tex.repeat_y = False
        self.depth_tex.compare_func = ""
        self.fbo = ctx.framebuffer(depth_attachment=self.depth_tex)
        self.prog = ctx.program(vertex_shader=SHADOW_VS, fragment_shader=SHADOW_FS)
        self.light_vp = np.eye(4, dtype=np.float64)
        self._prev_fbo = None
        self._prev_vp = (0, 0, 1280, 720)

    def compute_light_vp(
        self,
        key_dir: tuple[float, float, float],
        target: tuple[float, float, float],
        half_w: float = 5.5,
        half_h: float = 4.2,
        dist: float = 14.0,
        near: float = 1.0,
        far: float = 28.0,
    ) -> np.ndarray:
        kd = normalize(key_dir)
        tgt = np.asarray(target, dtype=float)
        eye = tgt + kd * dist
        view = look_at(eye, tgt, up=(0.0, 1.0, 0.0))
        proj = ortho(-half_w, half_w, -half_h, half_h, near, far)
        self.light_vp = proj @ view
        return self.light_vp

    def begin(self) -> None:
        self._prev_fbo = self.ctx.fbo
        self._prev_vp = self.ctx.viewport
        self.fbo.use()
        self.ctx.viewport = (0, 0, self.size, self.size)
        self.ctx.clear(depth=1.0)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)
        setu(self.prog, light_vp=self.light_vp)

    def draw_vao(self, vao: moderngl.VertexArray, model: np.ndarray | None = None) -> None:
        setu(self.prog, model=np.eye(4) if model is None else model)
        vao.render()

    def end(self) -> None:
        if self._prev_fbo is not None:
            self._prev_fbo.use()
        else:
            self.ctx.screen.use()
        self.ctx.viewport = self._prev_vp


class StudioMesh:
    """Static mesh wrapped for both StudioLitProgram and DepthShadowPass."""

    def __init__(
        self,
        ctx: moderngl.Context,
        studio_prog: moderngl.Program,
        shadow_prog: moderngl.Program,
        mesh_tuple: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> None:
        pos, nrm, idx = mesh_tuple
        data = np.hstack([pos, nrm]).astype("f4")
        self.vbo = ctx.buffer(data.tobytes(), dynamic=False)
        self.ibo = ctx.buffer(np.asarray(idx, "u4").tobytes())
        self.vao = ctx.vertex_array(studio_prog, [(self.vbo, "3f 3f", "in_pos", "in_nrm")], self.ibo)
        self.shadow_vao = ctx.vertex_array(shadow_prog, [(self.vbo, "3f 12x", "in_pos")], self.ibo)

    def release(self) -> None:
        self.vao.release()
        self.shadow_vao.release()
        self.vbo.release()
        self.ibo.release()


class StudioLitProgram:
    """3-point ACES Filmic studio shader with PCF shadows, cyclorama falloff, and stone grain."""

    def __init__(self, ctx: moderngl.Context) -> None:
        self.ctx = ctx
        self.prog = ctx.program(vertex_shader=STUDIO_VS, fragment_shader=STUDIO_FS)
        setu(
            self.prog,
            model=np.eye(4),
            shadow_map=1,
            roughness=0.55,
            metallic=0.0,
            shadow_strength=0.68,
            normal_bias=0.018,
            is_cyclorama=0,
            pool_center=(0.6, 1.3, -0.6),
            pool_gain=0.22,
            vignette=0.38,
            stone_grain=0.0,
        )

    def mesh(
        self,
        mesh_tuple: tuple[np.ndarray, np.ndarray, np.ndarray],
        shadow_pass: DepthShadowPass,
    ) -> StudioMesh:
        return StudioMesh(self.ctx, self.prog, shadow_pass.prog, mesh_tuple)

    def set(self, **kw) -> None:
        setu(self.prog, **kw)

    def draw(
        self,
        mesh: StudioMesh,
        model: np.ndarray,
        base_color: tuple[float, float, float],
        roughness: float = 0.55,
        metallic: float = 0.0,
        is_cyclorama: bool = False,
        stone_grain: float = 0.0,
        normal_bias: float = 0.018,
    ) -> None:
        setu(
            self.prog,
            model=model,
            base_color=base_color,
            roughness=roughness,
            metallic=metallic,
            is_cyclorama=int(is_cyclorama),
            stone_grain=stone_grain,
            normal_bias=normal_bias,
        )
        mesh.vao.render()
