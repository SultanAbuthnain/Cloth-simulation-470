"""cloth_shader.py - Shadow-mapped 3-point ACES Filmic cotton shader & dynamic cloth VBO."""
from __future__ import annotations

import moderngl
import numpy as np

from common import setu


CLOTH_VS = """
#version 330
uniform mat4 model;
uniform mat4 view;
uniform mat4 proj;
uniform mat4 light_vp;
in vec3 in_pos;
in vec3 in_nrm;
in vec2 in_uv;
in float in_front;
out vec3 v_pos;
out vec3 v_nrm;
out vec2 v_uv;
out float v_front;
out vec4 v_light_pos;
void main() {
    vec4 w = model * vec4(in_pos, 1.0);
    v_pos = w.xyz;
    v_nrm = transpose(inverse(mat3(model))) * in_nrm;
    v_uv = in_uv;
    v_front = in_front;
    v_light_pos = light_vp * w;
    gl_Position = proj * view * w;
}
"""

CLOTH_FS = """
#version 330
in vec3 v_pos;
in vec3 v_nrm;
in vec2 v_uv;
in float v_front;
in vec4 v_light_pos;

uniform sampler2D pattern_tex;
uniform sampler2D shadow_map;
uniform mat4 light_vp;

uniform vec3 primary_color;
uniform vec3 accent_color;
uniform vec3 detail_color;
uniform vec3 back_color;
uniform int front_only_graphic;

uniform vec3 cam_pos;
uniform float shadow_strength;
uniform vec3 key_dir;
uniform vec3 key_col;
uniform vec3 fill_dir;
uniform vec3 fill_col;
uniform vec3 rim_dir;
uniform vec3 rim_col;
uniform vec3 ambient_sky;
uniform vec3 ambient_ground;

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
    vec3 biased_pos = world_pos + N * 0.022;
    vec4 lp = light_vp * vec4(biased_pos, 1.0);
    vec3 proj_c = (lp.xyz / max(lp.w, 1e-6)) * 0.5 + 0.5;
    if (proj_c.z > 1.0 || proj_c.x < 0.01 || proj_c.x > 0.99 || proj_c.y < 0.01 || proj_c.y > 0.99) {
        return 1.0;
    }

    float ndotl = clamp(dot(N, L), 0.0, 1.0);
    float bias = mix(0.0028, 0.0008, ndotl);

    vec2 texel = 1.0 / vec2(textureSize(shadow_map, 0));
    float radius = 2.6;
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
    return mix(1.0 - shadow_strength * 0.65, 1.0, lit);
}

vec3 cotton_brdf(vec3 N, vec3 V, vec3 L, vec3 albedo, vec3 lc, float wrap) {
    float nl_raw = dot(N, L);
    float nl = max((nl_raw + wrap) / (1.0 + wrap), 0.0);
    vec3 H = normalize(L + V);
    float nh = max(dot(N, H), 0.0);
    float spec = (nl_raw > 0.0 ? 1.0 : 0.0) * pow(nh, 18.0) * 0.035;
    float cotton_sheen = pow(1.0 - max(dot(N, V), 0.0), 3.4) * 0.065 * nl;
    return (albedo * (nl / 3.14159) * 2.25 + vec3(spec) + mix(albedo, vec3(1.0), 0.35) * cotton_sheen) * lc;
}

void main() {
    vec3 N = normalize(v_nrm);
    vec4 m = texture(pattern_tex, v_uv);

    // Subtle fabric micro-bump perturbation from cotton weave channel
    float du = textureOffset(pattern_tex, v_uv, ivec2(1, 0)).b - m.b;
    float dv = textureOffset(pattern_tex, v_uv, ivec2(0, 1)).b - m.b;
    N = normalize(N + vec3(-du, -dv, 0.0) * 0.18);

    vec3 base_prim = to_lin(primary_color);
    vec3 washed_prim = mix(base_prim, base_prim * 1.48 + vec3(0.032), m.a * 0.68);
    washed_prim *= (0.85 + 0.24 * m.b);

    vec3 albedo;
    float is_ink = 0.0;
    if (!gl_FrontFacing) {
        N = -N;
        vec3 interior = to_lin(back_color) * (0.84 + 0.22 * m.b);
        float in_tag = (v_uv.x > 0.455 && v_uv.x < 0.545 && v_uv.y > 0.085 && v_uv.y < 0.130 && v_front < 0.35) ? 1.0 : 0.0;
        vec3 tag_col = to_lin(vec3(0.86, 0.84, 0.80));
        albedo = mix(interior, tag_col, in_tag * 0.88);
    } else {
        float in_chest = (v_uv.x > 0.24 && v_uv.x < 0.76 && v_uv.y > 0.08 && v_uv.y < 0.90) ? 1.0 : 0.0;
        float graphic_gate = front_only_graphic == 1 ? mix(1.0, smoothstep(0.55, 0.85, v_front), in_chest) : 1.0;
        float r_w = clamp(m.r * graphic_gate, 0.0, 1.0);
        float g_w = clamp(m.g * graphic_gate, 0.0, 1.0);
        is_ink = max(r_w, g_w);

        vec3 col = mix(washed_prim, to_lin(accent_color) * (0.92 + 0.10 * m.b), r_w);
        col = mix(col, to_lin(detail_color) * (0.92 + 0.10 * m.b), g_w);
        albedo = col;
    }

    vec3 V = normalize(cam_pos - v_pos);
    vec3 kd = normalize(key_dir);
    vec3 fd = normalize(fill_dir);
    vec3 rd = normalize(rim_dir);

    float vis = sample_shadow(v_pos, N, kd);
    float hemi = 0.5 + 0.5 * N.y;
    vec3 col = albedo * mix(to_lin(ambient_ground), to_lin(ambient_sky), hemi);

    col += cotton_brdf(N, V, kd, albedo, key_col, 0.20) * vis;
    col += cotton_brdf(N, V, fd, albedo, fill_col, 0.42);

    float fres = pow(1.0 - max(dot(N, V), 0.0), 2.8);
    float rim_kick = max(dot(N, rd), 0.0) * 0.28 + fres * 0.55;
    col += mix(albedo, vec3(0.85), 0.25) * rim_kick * rim_col * (1.0 - 0.35 * is_ink);

    col = aces_tonemap(col * 0.95);
    col = pow(max(col, vec3(0.0)), vec3(1.0 / 2.2));
    frag = vec4(col, 1.0);
}
"""


class TexturedClothMesh:
    """Dynamic pos+normal VBO paired with static UV+front VBO, static IBO, and shadow VAO."""

    def __init__(
        self,
        ctx: moderngl.Context,
        prog: moderngl.Program,
        shadow_prog: moderngl.Program | None,
        pos: np.ndarray,
        nrm: np.ndarray,
        uvs: np.ndarray,
        front_weights: np.ndarray,
        indices: np.ndarray,
    ) -> None:
        self.vbo = ctx.buffer(np.hstack([pos, nrm]).astype("f4").tobytes(), dynamic=True)
        static_attr = np.column_stack([uvs, front_weights]).astype("f4")
        self.static_vbo = ctx.buffer(static_attr.tobytes(), dynamic=False)
        self.ibo = ctx.buffer(np.asarray(indices, "u4").tobytes())
        self.vao = ctx.vertex_array(
            prog,
            [
                (self.vbo, "3f 3f", "in_pos", "in_nrm"),
                (self.static_vbo, "2f 1f", "in_uv", "in_front"),
            ],
            self.ibo,
        )
        self.shadow_vao = (
            ctx.vertex_array(shadow_prog, [(self.vbo, "3f 12x", "in_pos")], self.ibo)
            if shadow_prog is not None
            else None
        )

    def update(self, pos: np.ndarray, nrm: np.ndarray) -> None:
        self.vbo.write(np.hstack([pos, nrm]).astype("f4").tobytes())

    def release(self) -> None:
        self.vao.release()
        if self.shadow_vao is not None:
            self.shadow_vao.release()
        self.vbo.release()
        self.static_vbo.release()
        self.ibo.release()


class TexturedClothProgram:
    """Two-sided ACES Filmic cotton shader with shadow mapping and procedural UV graphics."""

    def __init__(self, ctx: moderngl.Context) -> None:
        self.ctx = ctx
        self.prog = ctx.program(vertex_shader=CLOTH_VS, fragment_shader=CLOTH_FS)
        setu(
            self.prog,
            model=np.eye(4),
            pattern_tex=0,
            shadow_map=1,
            front_only_graphic=0,
            shadow_strength=0.68,
        )

    def mesh(self, garment, shadow_prog: moderngl.Program | None = None) -> TexturedClothMesh:
        return TexturedClothMesh(
            self.ctx,
            self.prog,
            shadow_prog,
            garment.pos,
            garment.normals,
            garment.uvs,
            garment.front_weights,
            garment.indices,
        )

    def set(self, **kw) -> None:
        setu(self.prog, **kw)

    def draw(
        self,
        mesh: TexturedClothMesh,
        tex: moderngl.Texture,
        primary_color: tuple[float, float, float],
        accent_color: tuple[float, float, float],
        detail_color: tuple[float, float, float],
        back_color: tuple[float, float, float],
        front_only_graphic: bool = False,
    ) -> None:
        tex.use(0)
        setu(
            self.prog,
            pattern_tex=0,
            shadow_map=1,
            primary_color=primary_color,
            accent_color=accent_color,
            detail_color=detail_color,
            back_color=back_color,
            front_only_graphic=int(front_only_graphic),
        )
        mesh.vao.render()
