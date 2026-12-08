from __future__ import annotations

import moderngl
import numpy as np

from common import look_at, normalize, ortho, setu

SHADOW_COMMON_GLSL = """
vec3 to_lin(vec3 c) { return pow(max(c, vec3(0.0)), vec3(2.2)); }

vec3 aces_tonemap(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

float sample_shadow(vec3 world_pos, vec3 N, vec3 L, float nbias, float radius, float s_scale) {
    vec4 lp = light_vp * vec4(world_pos + N * nbias, 1.0);
    vec3 pc = (lp.xyz / max(lp.w, 1e-6)) * 0.5 + 0.5;
    if (pc.z > 1.0 || pc.x < 0.01 || pc.x > 0.99 || pc.y < 0.01 || pc.y > 0.99) return 1.0;
    float bias = mix(0.0026, 0.0006, clamp(dot(N, L), 0.0, 1.0));
    vec2 texel = 1.0 / vec2(textureSize(shadow_map, 0));
    float rot = hash12(gl_FragCoord.xy) * 6.2831853, sr = sin(rot), cr = cos(rot), lit = 0.0;
    for (int i = 0; i < 16; i++) {
        float fi = float(i) + 0.5, r = sqrt(fi / 16.0) * radius, th = fi * 2.39996323;
        vec2 o = vec2(cos(th), sin(th)) * r;
        vec2 ro = vec2(o.x * cr - o.y * sr, o.x * sr + o.y * cr);
        float d = texture(shadow_map, clamp(pc.xy + ro * texel, vec2(0.001), vec2(0.999))).r;
        lit += (pc.z - bias <= d) ? 1.0 : 0.0;
    }
    return mix(1.0 - shadow_strength * s_scale, 1.0, lit / 16.0);
}
"""

SHADOW_VS = "#version 330\nuniform mat4 light_vp, model;\nin vec3 in_pos;\nvoid main(){ gl_Position = light_vp * model * vec4(in_pos, 1.0); }"
SHADOW_FS = "#version 330\nvoid main(){}"

STUDIO_VS = """
#version 330
uniform mat4 model, view, proj, light_vp;
in vec3 in_pos, in_nrm;
out vec3 v_pos, v_nrm;
void main() {
    vec4 w = model * vec4(in_pos, 1.0);
    v_pos = w.xyz;
    v_nrm = transpose(inverse(mat3(model))) * in_nrm;
    gl_Position = proj * view * w;
}
"""

STUDIO_FS = f"""
#version 330
in vec3 v_pos, v_nrm;
uniform sampler2D shadow_map;
uniform mat4 light_vp;
uniform vec3 cam_pos, base_color, key_dir, key_col, fill_dir, fill_col, rim_dir, rim_col, ambient_sky, ambient_ground, pool_center;
uniform float roughness, metallic, shadow_strength, normal_bias, pool_gain, vignette, stone_grain;
uniform int is_cyclorama;
out vec4 frag;
{SHADOW_COMMON_GLSL}
float stone_noise(vec3 p) {{
    return 0.55 * sin(p.x * 11.3 + sin(p.y * 7.7)) * cos(p.z * 9.1 + cos(p.x * 5.3))
         + 0.30 * sin(p.y * 23.1 - p.z * 17.9) * cos(p.x * 19.7 + p.y * 13.3)
         + 0.15 * sin(dot(p, vec3(37.0, 29.0, 41.0)));
}}

vec3 studio_brdf(vec3 N, vec3 V, vec3 L, vec3 alb, vec3 lc, float wrap, float rough, float metal) {{
    float nl_raw = dot(N, L), nl = max((nl_raw + wrap) / (1.0 + wrap), 0.0);
    vec3 H = normalize(L + V);
    float shin = mix(160.0, 10.0, rough * rough), nf = (shin + 8.0) / 25.1327;
    float spec = (nl_raw > 0.0 ? 1.0 : 0.0) * pow(max(dot(N, H), 0.0), shin) * mix(0.045, 0.55, metal) * (1.0 - 0.78 * rough) * (0.25 + 0.12 * nf);
    return (alb * (1.0 - 0.85 * metal) * (nl / 3.14159) * 2.25 + mix(vec3(1.0), alb, metal) * spec) * lc;
}}

void main() {{
    vec3 N = normalize(v_nrm), V = normalize(cam_pos - v_pos);
    vec3 kd = normalize(key_dir), fd = normalize(fill_dir), rd = normalize(rim_dir);
    vec3 alb = to_lin(base_color);
    float eff_rough = clamp(roughness, 0.05, 0.99);
    if (stone_grain > 0.0) {{
        float g = stone_noise(v_pos * 2.4);
        alb *= (1.0 + 0.095 * stone_grain * g);
        eff_rough = clamp(eff_rough + 0.08 * g, 0.1, 0.99);
    }}
    float pool = 1.0;
    if (is_cyclorama == 1) {{
        vec3 delta = (v_pos - pool_center) * vec3(0.24, 0.34, 0.28);
        float sb = exp(-dot(delta, delta) * 0.55);
        float ef = exp(-dot(v_pos.xy - vec2(0.4, 1.7), v_pos.xy - vec2(0.4, 1.7)) * 0.017 * vignette);
        pool = (0.76 + pool_gain * 1.65 * sb) * mix(1.0, ef, 0.85);
    }}
    float vis = sample_shadow(v_pos, N, kd, normal_bias, 5.4, 1.0);
    vec3 col = alb * mix(to_lin(ambient_ground), to_lin(ambient_sky), 0.5 + 0.5 * N.y) * pool;
    col += studio_brdf(N, V, kd, alb, key_col * pool, 0.14, eff_rough, metallic) * vis;
    col += studio_brdf(N, V, fd, alb, fill_col * pool, 0.35, min(eff_rough + 0.15, 0.99), metallic * 0.4);
    float fres = pow(1.0 - max(dot(N, V), 0.0), 3.0), rim_d = max(dot(N, rd), 0.0);
    col += (alb * rim_d * 0.25 + mix(vec3(0.18), alb, 0.45) * fres * (0.45 + 0.55 * rim_d)) * rim_col;
    frag = vec4(pow(aces_tonemap(col * 0.95), vec3(1.0 / 2.2)), 1.0);
}}
"""


class DepthShadowPass:
    def __init__(self, ctx: moderngl.Context, size: int = 2048) -> None:
        self.ctx, self.size = ctx, int(size)
        self.depth_tex = ctx.depth_texture((self.size, self.size))
        self.depth_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.depth_tex.repeat_x = self.depth_tex.repeat_y = False
        self.depth_tex.compare_func = ""
        self.fbo = ctx.framebuffer(depth_attachment=self.depth_tex)
        self.prog = ctx.program(vertex_shader=SHADOW_VS, fragment_shader=SHADOW_FS)
        self.light_vp = np.eye(4, dtype=np.float64)
        self._prev_fbo, self._prev_vp = None, (0, 0, 1280, 720)

    def compute_light_vp(self, key_dir, target, half_w: float = 5.5, half_h: float = 4.2, dist: float = 14.0) -> np.ndarray:
        tgt = np.asarray(target, float)
        self.light_vp = ortho(-half_w, half_w, -half_h, half_h, 1.0, 28.0) @ look_at(tgt + normalize(key_dir) * dist, tgt)
        return self.light_vp

    def begin(self) -> None:
        self._prev_fbo, self._prev_vp = self.ctx.fbo, self.ctx.viewport
        self.fbo.use()
        self.ctx.viewport = (0, 0, self.size, self.size)
        self.ctx.clear(depth=1.0)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)
        setu(self.prog, light_vp=self.light_vp)

    def draw_vao(self, vao: moderngl.VertexArray, model=None) -> None:
        setu(self.prog, model=np.eye(4) if model is None else model)
        vao.render()

    def end(self) -> None:
        (self._prev_fbo or self.ctx.screen).use()
        self.ctx.viewport = self._prev_vp


class StudioMesh:
    def __init__(self, ctx: moderngl.Context, studio_prog, shadow_prog, mesh_tuple) -> None:
        pos, nrm, idx = mesh_tuple
        self.vbo = ctx.buffer(np.hstack([pos, nrm]).astype("f4").tobytes(), dynamic=False)
        self.ibo = ctx.buffer(np.asarray(idx, "u4").tobytes())
        self.vao = ctx.vertex_array(studio_prog, [(self.vbo, "3f 3f", "in_pos", "in_nrm")], self.ibo)
        self.shadow_vao = ctx.vertex_array(shadow_prog, [(self.vbo, "3f 12x", "in_pos")], self.ibo)

    def release(self) -> None:
        self.vao.release()
        self.shadow_vao.release()
        self.vbo.release()
        self.ibo.release()


class StudioLitProgram:
    def __init__(self, ctx: moderngl.Context) -> None:
        self.ctx = ctx
        self.prog = ctx.program(vertex_shader=STUDIO_VS, fragment_shader=STUDIO_FS)
        setu(self.prog, model=np.eye(4), shadow_map=1, roughness=0.55, metallic=0.0, shadow_strength=0.68, normal_bias=0.018, is_cyclorama=0, pool_center=(0.6, 1.3, -0.6), pool_gain=0.22, vignette=0.38, stone_grain=0.0)

    def mesh(self, mesh_tuple, shadow_pass: DepthShadowPass) -> StudioMesh:
        return StudioMesh(self.ctx, self.prog, shadow_pass.prog, mesh_tuple)

    def set(self, **kw) -> None:
        setu(self.prog, **kw)

    def draw(self, mesh: StudioMesh, model, base_color, roughness=0.55, metallic=0.0, is_cyclorama=False, stone_grain=0.0, normal_bias=0.018) -> None:
        setu(self.prog, model=model, base_color=base_color, roughness=roughness, metallic=metallic, is_cyclorama=int(is_cyclorama), stone_grain=stone_grain, normal_bias=normal_bias)
        mesh.vao.render()
