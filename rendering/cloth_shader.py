"""cloth_shader.py - UV-mapped two-sided Blinn-Phong shader and dynamic mesh for garments."""
from __future__ import annotations

import moderngl
import numpy as np

from common import setu


CLOTH_VS = """
#version 330
uniform mat4 model;
uniform mat4 view;
uniform mat4 proj;
in vec3 in_pos;
in vec3 in_nrm;
in vec2 in_uv;
in float in_front;
out vec3 v_pos;
out vec3 v_nrm;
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

CLOTH_FS = """
#version 330
in vec3 v_pos;
in vec3 v_nrm;
in vec2 v_uv;
in float v_front;

uniform sampler2D pattern_tex;
uniform vec3 primary_color;
uniform vec3 accent_color;
uniform vec3 detail_color;
uniform vec3 back_color;
uniform int front_only_graphic;

uniform vec3 cam_pos;
uniform float ambient;
uniform float shininess;
uniform float spec;
uniform int use_point;
uniform vec3 light_pos;
uniform vec3 light_col;
uniform float atten;
uniform int use_dir;
uniform vec3 dir_to_light;
uniform vec3 dir_col;
uniform int gamma;

out vec4 frag;

vec3 lin(vec3 c) { return gamma == 1 ? pow(c, vec3(2.2)) : c; }

vec3 blinn(vec3 N, vec3 V, vec3 L, vec3 base, vec3 lc, float a) {
    float nl = max(dot(N, L), 0.0);
    vec3 H = normalize(L + V);
    float s = nl > 0.0 ? pow(max(dot(N, H), 0.0), shininess) * spec : 0.0;
    return (base * nl + vec3(s)) * lc * a;
}

void main() {
    vec3 N = normalize(v_nrm);
    vec3 m = texture(pattern_tex, v_uv).rgb;

    vec3 base;
    if (!gl_FrontFacing) {
        N = -N;
        base = lin(back_color) * (0.86 + 0.16 * m.b);
    } else {
        float in_chest = (v_uv.x > 0.26 && v_uv.x < 0.74 && v_uv.y > 0.15 && v_uv.y < 0.62) ? 1.0 : 0.0;
        float graphic_gate = front_only_graphic == 1 ? mix(1.0, smoothstep(0.55, 0.85, v_front), in_chest) : 1.0;
        float a_w = clamp(m.r * graphic_gate, 0.0, 1.0);
        float d_w = clamp(m.g * graphic_gate, 0.0, 1.0);
        vec3 col = mix(lin(primary_color), lin(accent_color), a_w);
        col = mix(col, lin(detail_color), d_w);
        base = col * (0.84 + 0.22 * m.b);
    }

    vec3 V = normalize(cam_pos - v_pos);
    vec3 c = base * ambient;
    if (use_point == 1) {
        vec3 L = light_pos - v_pos;
        float d = length(L);
        L /= max(d, 1e-6);
        c += blinn(N, V, L, base, light_col, 1.0 / (1.0 + atten * d * d));
    }
    if (use_dir == 1) {
        c += blinn(N, V, normalize(dir_to_light), base, dir_col, 1.0);
    }
    if (gamma == 1) {
        c = pow(max(c, vec3(0.0)), vec3(1.0 / 2.2));
    }
    frag = vec4(c, 1.0);
}
"""


class TexturedClothMesh:
    """Dynamic pos+normal VBO paired with static UV+front VBO and static IBO."""

    def __init__(
        self,
        ctx: moderngl.Context,
        prog: moderngl.Program,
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

    def update(self, pos: np.ndarray, nrm: np.ndarray) -> None:
        self.vbo.write(np.hstack([pos, nrm]).astype("f4").tobytes())

    def release(self) -> None:
        self.vao.release()
        self.vbo.release()
        self.static_vbo.release()
        self.ibo.release()


class TexturedClothProgram:
    """Two-sided matte cotton Blinn-Phong shader supporting procedural UV patterns."""

    def __init__(self, ctx: moderngl.Context) -> None:
        self.ctx = ctx
        self.prog = ctx.program(vertex_shader=CLOTH_VS, fragment_shader=CLOTH_FS)
        setu(
            self.prog,
            model=np.eye(4),
            ambient=0.22,
            shininess=18.0,
            spec=0.08,
            gamma=1,
            use_dir=1,
            dir_to_light=(0.45, 0.85, 0.55),
            dir_col=(0.94, 0.93, 0.90),
            use_point=1,
            light_pos=(-3.2, 5.2, 5.0),
            light_col=(0.50, 0.54, 0.62),
            atten=0.015,
            pattern_tex=0,
            front_only_graphic=0,
        )

    def mesh(self, garment) -> TexturedClothMesh:
        return TexturedClothMesh(
            self.ctx,
            self.prog,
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
            primary_color=primary_color,
            accent_color=accent_color,
            detail_color=detail_color,
            back_color=back_color,
            front_only_graphic=int(front_only_graphic),
        )
        mesh.vao.render()
