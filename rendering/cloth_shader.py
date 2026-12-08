from __future__ import annotations

import moderngl
import numpy as np

from common import setu
from rendering.studio_shader import SHADOW_COMMON_GLSL

CLOTH_VS = """
#version 330
uniform mat4 model, view, proj, light_vp;
in vec3 in_pos, in_nrm;
in vec2 in_uv;
in float in_front;
out vec3 v_pos, v_nrm;
out vec2 v_uv;
out float v_front;
void main() {
    vec4 w = model * vec4(in_pos, 1.0);
    v_pos = w.xyz;
    v_nrm = transpose(inverse(mat3(model))) * in_nrm;
    v_uv = in_uv;
    v_front = in_front;
    gl_Position = proj * view * w;
}
"""

CLOTH_FS = f"""
#version 330
in vec3 v_pos, v_nrm;
in vec2 v_uv;
in float v_front;
uniform sampler2D pattern_tex, shadow_map;
uniform mat4 light_vp;
uniform vec3 primary_color, accent_color, detail_color, back_color;
uniform vec3 cam_pos, key_dir, key_col, fill_dir, fill_col, rim_dir, rim_col, ambient_sky, ambient_ground;
uniform int front_only_graphic;
uniform float shadow_strength;
out vec4 frag;
{SHADOW_COMMON_GLSL}
vec3 cotton_brdf(vec3 N, vec3 V, vec3 L, vec3 alb, vec3 lc, float wrap) {{
    float nl_raw = dot(N, L), nl = max((nl_raw + wrap) / (1.0 + wrap), 0.0);
    vec3 H = normalize(L + V);
    float spec = (nl_raw > 0.0 ? 1.0 : 0.0) * pow(max(dot(N, H), 0.0), 18.0) * 0.035;
    float sheen = pow(1.0 - max(dot(N, V), 0.0), 3.4) * 0.065 * nl;
    return (alb * (nl / 3.14159) * 2.25 + vec3(spec) + mix(alb, vec3(1.0), 0.35) * sheen) * lc;
}}

void main() {{
    vec3 N = normalize(v_nrm);
    vec4 m = texture(pattern_tex, v_uv);
    float du = textureOffset(pattern_tex, v_uv, ivec2(1, 0)).b - m.b;
    float dv = textureOffset(pattern_tex, v_uv, ivec2(0, 1)).b - m.b;
    N = normalize(N + vec3(-du, -dv, 0.0) * 0.18);

    vec3 prim = to_lin(primary_color);
    vec3 washed = mix(prim, prim * 1.48 + vec3(0.032), m.a * 0.68) * (0.85 + 0.24 * m.b);
    vec3 alb;
    float is_ink = 0.0;

    if (!gl_FrontFacing) {{
        N = -N;
        float tag = (v_uv.x > 0.455 && v_uv.x < 0.545 && v_uv.y > 0.085 && v_uv.y < 0.130 && v_front < 0.35) ? 1.0 : 0.0;
        alb = mix(to_lin(back_color) * (0.84 + 0.22 * m.b), to_lin(vec3(0.86, 0.84, 0.80)), tag * 0.88);
    }} else {{
        float chest = (v_uv.x > 0.24 && v_uv.x < 0.76 && v_uv.y > 0.08 && v_uv.y < 0.90) ? 1.0 : 0.0;
        float gate = front_only_graphic == 1 ? mix(1.0, smoothstep(0.55, 0.85, v_front), chest) : 1.0;
        float rw = clamp(m.r * gate, 0.0, 1.0), gw = clamp(m.g * gate, 0.0, 1.0);
        is_ink = max(rw, gw);
        alb = mix(mix(washed, to_lin(accent_color) * (0.92 + 0.10 * m.b), rw), to_lin(detail_color) * (0.92 + 0.10 * m.b), gw);
    }}

    vec3 V = normalize(cam_pos - v_pos), kd = normalize(key_dir), fd = normalize(fill_dir), rd = normalize(rim_dir);
    float vis = sample_shadow(v_pos, N, kd, 0.022, 2.6, 0.65);
    vec3 col = alb * mix(to_lin(ambient_ground), to_lin(ambient_sky), 0.5 + 0.5 * N.y);
    col += cotton_brdf(N, V, kd, alb, key_col, 0.20) * vis + cotton_brdf(N, V, fd, alb, fill_col, 0.42);
    float fres = pow(1.0 - max(dot(N, V), 0.0), 2.8);
    col += mix(alb, vec3(0.85), 0.25) * (max(dot(N, rd), 0.0) * 0.28 + fres * 0.55) * rim_col * (1.0 - 0.35 * is_ink);
    frag = vec4(pow(aces_tonemap(col * 0.95), vec3(1.0 / 2.2)), 1.0);
}}
"""


class TexturedClothMesh:
    def __init__(self, ctx: moderngl.Context, prog, shadow_prog, pos, nrm, uvs, front_weights, indices) -> None:
        self._vbuf = np.empty((len(pos), 6), dtype=np.float32)
        self._vbuf[:, :3], self._vbuf[:, 3:] = pos, nrm
        self.vbo = ctx.buffer(self._vbuf.tobytes(), dynamic=True)
        self.static_vbo = ctx.buffer(np.column_stack([uvs, front_weights]).astype("f4").tobytes(), dynamic=False)
        self.ibo = ctx.buffer(np.asarray(indices, "u4").tobytes())
        self.vao = ctx.vertex_array(prog, [(self.vbo, "3f 3f", "in_pos", "in_nrm"), (self.static_vbo, "2f 1f", "in_uv", "in_front")], self.ibo)
        self.shadow_vao = ctx.vertex_array(shadow_prog, [(self.vbo, "3f 12x", "in_pos")], self.ibo) if shadow_prog else None

    def update(self, pos: np.ndarray, nrm: np.ndarray) -> None:
        self._vbuf[:, :3] = pos
        self._vbuf[:, 3:] = nrm
        self.vbo.write(self._vbuf.tobytes())

    def release(self) -> None:
        self.vao.release()
        if self.shadow_vao is not None:
            self.shadow_vao.release()
        self.vbo.release()
        self.static_vbo.release()
        self.ibo.release()


class TexturedClothProgram:
    def __init__(self, ctx: moderngl.Context) -> None:
        self.ctx = ctx
        self.prog = ctx.program(vertex_shader=CLOTH_VS, fragment_shader=CLOTH_FS)
        setu(self.prog, model=np.eye(4), pattern_tex=0, shadow_map=1, front_only_graphic=0, shadow_strength=0.68)

    def mesh(self, garment, shadow_prog=None) -> TexturedClothMesh:
        return TexturedClothMesh(self.ctx, self.prog, shadow_prog, garment.pos, garment.normals, garment.uvs, garment.front_weights, garment.indices)

    def set(self, **kw) -> None:
        setu(self.prog, **kw)

    def draw(self, mesh: TexturedClothMesh, tex, primary_color, accent_color, detail_color, back_color, front_only_graphic=False) -> None:
        tex.use(0)
        setu(self.prog, pattern_tex=0, shadow_map=1, primary_color=primary_color, accent_color=accent_color, detail_color=detail_color, back_color=back_color, front_only_graphic=int(front_only_graphic))
        mesh.vao.render()
