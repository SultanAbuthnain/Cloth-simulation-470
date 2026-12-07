"""common.py - shared helpers for the ten graphics projects.
Lab stack: Python, glfw (window/input), moderngl (OpenGL 3.3 core), numpy (math).

Conventions used everywhere
  * Matrices are 4x4 numpy arrays in the *mathematical* layout (column vectors:  p' = M @ p).
    They are uploaded to OpenGL with mat_bytes(), which transposes them (OpenGL is column-major).
  * Right-handed world, +Y up, camera looks down -Z in view space, counter-clockwise = front face.
  * A "mesh tuple" is (pos[N,3], nrm[N,3], idx[M,3]).
"""
import numpy as np
import glfw
import moderngl

# ============================================================ math
def normalize(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def translate(x, y=None, z=None):
    if y is None:
        x, y, z = x
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def scale(x, y=None, z=None):
    if y is None:
        x, y, z = (x, x, x) if np.ndim(x) == 0 else x
    return np.diag([x, y, z, 1.0])


def rotate(axis, deg):
    """Rodrigues rotation about an arbitrary axis."""
    x, y, z = normalize(axis)
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    m = np.eye(4)
    m[:3, :3] = [[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                 [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                 [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]]
    return m


def perspective(fovy_deg, aspect, near, far):
    f = 1.0 / np.tan(np.radians(fovy_deg) / 2)
    m = np.zeros((4, 4))
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2 * far * near / (near - far)
    m[3, 2] = -1
    return m


def ortho(l, r, b, t, n, f):
    m = np.eye(4)
    m[0, 0] = 2 / (r - l); m[1, 1] = 2 / (t - b); m[2, 2] = -2 / (f - n)
    m[0, 3] = -(r + l) / (r - l); m[1, 3] = -(t + b) / (t - b); m[2, 3] = -(f + n) / (f - n)
    return m


def look_at(eye, target, up=(0, 1, 0)):
    eye = np.asarray(eye, float)
    f = normalize(np.asarray(target, float) - eye)
    s = normalize(np.cross(f, up))
    u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def mat_bytes(m):
    return np.ascontiguousarray(np.asarray(m).T, dtype='f4').tobytes()


def unproject_ray(inv_vp, nx, ny):
    """Ray (origin, unit direction) through normalised device coords (nx, ny)."""
    p0 = inv_vp @ np.array([nx, ny, -1.0, 1.0])
    p1 = inv_vp @ np.array([nx, ny, 1.0, 1.0])
    p0 = p0[:3] / p0[3]
    p1 = p1[:3] / p1[3]
    return p0, normalize(p1 - p0)


def ray_tri_batch(o, d, v0, v1, v2):
    """Moller-Trumbore for one ray against many triangles. Returns t per triangle (inf = miss)."""
    e1, e2 = v1 - v0, v2 - v0
    p = np.cross(d, e2)
    det = (p * e1).sum(1)
    ok = np.abs(det) > 1e-12
    inv = 1.0 / np.where(ok, det, 1.0)
    tv = o - v0
    u = (tv * p).sum(1) * inv
    q = np.cross(tv, e1)
    v = (d * q).sum(1) * inv
    t = (e2 * q).sum(1) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
    return np.where(hit, t, np.inf)


# ============================================================ procedural meshes
def make_sphere(r=1.0, nlat=24, nlon=48):
    la, lo = np.meshgrid(np.linspace(0, np.pi, nlat + 1), np.linspace(0, 2 * np.pi, nlon + 1), indexing='ij')
    n = np.stack([np.sin(la) * np.cos(lo), np.cos(la), np.sin(la) * np.sin(lo)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(nlat), np.arange(nlon), indexing='ij')
    a = (i * (nlon + 1) + j).ravel()
    b = a + nlon + 1
    idx = np.concatenate([np.stack([a, a + 1, b], 1), np.stack([a + 1, b + 1, b], 1)])
    return n * r, n.copy(), idx


def make_cube(size=1.0):
    """Cube with flat normals (24 verts). size = scalar or (sx,sy,sz) full extents."""
    h = np.broadcast_to(np.asarray(size, float) / 2, (3,))
    faces = [((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
             ((0, 1, 0), (0, 0, 1), (1, 0, 0)), ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
             ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (0, 1, 0), (1, 0, 0))]
    P, N, I = [], [], []
    for k, (n, u, v) in enumerate(faces):
        n, u, v = map(np.array, (n, u, v))
        for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            P.append((n + su * u + sv * v) * h)
            N.append(n)
        b = 4 * k
        I += [(b, b + 1, b + 2), (b, b + 2, b + 3)]
    return np.array(P, float), np.array(N, float), np.array(I)


def make_cylinder(r=0.5, h=1.0, n=32):
    """Cylinder along Y, centred at the origin, with caps."""
    t = np.linspace(0, 2 * np.pi, n + 1)
    c, s = np.cos(t), np.sin(t)
    bot = np.stack([r * c, -h / 2 * np.ones_like(t), r * s], 1)
    top = bot + [0, h, 0]
    nr = np.stack([c, 0 * c, s], 1)
    P = np.vstack([bot, top]); N = np.vstack([nr, nr])
    a = np.arange(n); b = a + n + 1
    I = np.concatenate([np.stack([a, b, a + 1], 1), np.stack([a + 1, b, b + 1], 1)])
    base = len(P)
    P = np.vstack([P, [0, h / 2, 0], top[:n], [0, -h / 2, 0], bot[:n]])
    N = np.vstack([N, [0, 1, 0], np.tile([0, 1, 0], (n, 1)), [0, -1, 0], np.tile([0, -1, 0], (n, 1))])
    ct, rt = base, base + 1
    cb, rb = base + 1 + n, base + 2 + n
    for i in range(n):
        j = (i + 1) % n
        I = np.vstack([I, [ct, rt + j, rt + i], [cb, rb + i, rb + j]])
    return P, N, I


def make_plane(sx=1.0, sz=1.0):
    P = np.array([(-sx, 0, -sz), (-sx, 0, sz), (sx, 0, sz), (sx, 0, -sz)], float)
    return P, np.tile([0.0, 1.0, 0.0], (4, 1)), np.array([(0, 1, 2), (0, 2, 3)])


def xform(mesh, M):
    P, N, I = mesh
    Pw = P @ M[:3, :3].T + M[:3, 3]
    Nw = N @ np.linalg.inv(M[:3, :3])
    Nw /= np.maximum(np.linalg.norm(Nw, axis=1, keepdims=True), 1e-12)
    return Pw, Nw, I


def merge(*meshes):
    P, N, I, off = [], [], [], 0
    for p, n, i in meshes:
        P.append(p); N.append(n); I.append(i + off); off += len(p)
    return np.vstack(P), np.vstack(N), np.vstack(I)


# ============================================================ GL helpers
def setu(prog, **kw):
    """Set uniforms by name, silently skipping ones the GLSL compiler optimised away."""
    for k, v in kw.items():
        try:
            u = prog[k]
        except KeyError:
            continue
        if isinstance(v, np.ndarray):
            if v.shape == (4, 4):
                u.write(mat_bytes(v))
            else:
                u.write(np.ascontiguousarray(v, dtype='f4').tobytes())
        elif isinstance(v, bool):
            u.value = int(v)
        elif isinstance(v, list):
            u.value = tuple(v)
        else:
            u.value = v


class GLMesh:
    """Indexed mesh with interleaved position+normal."""

    def __init__(self, ctx, prog, mesh, dynamic=False):
        P, N, I = mesh
        self.vbo = ctx.buffer(np.hstack([P, N]).astype('f4').tobytes(), dynamic=dynamic)
        self.ibo = ctx.buffer(np.asarray(I, 'u4').tobytes())
        self.vao = ctx.vertex_array(prog, [(self.vbo, '3f 3f', 'in_pos', 'in_nrm')], self.ibo)

    def update(self, P, N):
        self.vbo.write(np.hstack([P, N]).astype('f4').tobytes())


LIT_VS = """
#version 330
uniform mat4 model; uniform mat4 view; uniform mat4 proj;
in vec3 in_pos; in vec3 in_nrm;
out vec3 v_pos; out vec3 v_nrm;
void main(){
    vec4 w = model * vec4(in_pos, 1.0);
    v_pos = w.xyz;
    v_nrm = transpose(inverse(mat3(model))) * in_nrm;   // normal matrix
    gl_Position = proj * view * w;
}"""

LIT_FS = """
#version 330
in vec3 v_pos; in vec3 v_nrm;
uniform vec3 color; uniform vec3 back_color; uniform int use_back;
uniform vec3 cam_pos; uniform float ambient; uniform float shininess; uniform float spec;
uniform int use_point; uniform vec3 light_pos; uniform vec3 light_col; uniform float atten;
uniform int use_dir; uniform vec3 dir_to_light; uniform vec3 dir_col;
uniform int use_spot; uniform vec3 spot_pos; uniform vec3 spot_dir; uniform vec3 spot_col;
uniform float spot_inner; uniform float spot_outer; uniform float spot_atten;
uniform int gamma; uniform int unlit; uniform int depth_view; uniform vec2 near_far;
out vec4 frag;

vec3 lin(vec3 c){ return gamma == 1 ? pow(c, vec3(2.2)) : c; }   // sRGB -> linear

vec3 blinn(vec3 N, vec3 V, vec3 L, vec3 base, vec3 lc, float a){
    float nl = max(dot(N, L), 0.0);
    vec3 H = normalize(L + V);
    float s = nl > 0.0 ? pow(max(dot(N, H), 0.0), shininess) * spec : 0.0;
    return (base * nl + vec3(s)) * lc * a;
}
void main(){
    if (depth_view == 1) {                 // visualise linearised depth
        float z = gl_FragCoord.z * 2.0 - 1.0;
        float n = near_far.x, f = near_far.y;
        float d = 2.0 * n * f / (f + n - z * (f - n));
        frag = vec4(vec3(1.0 - clamp(d / f * 8.0, 0.0, 1.0)), 1.0);
        return;
    }
    vec3 N = normalize(v_nrm);
    vec3 base = color;
    if (!gl_FrontFacing) { N = -N; if (use_back == 1) base = back_color; }   // two-sided lighting
    base = lin(base);
    vec3 V = normalize(cam_pos - v_pos);
    vec3 c;
    if (unlit == 1) c = base;
    else {
        c = base * ambient;
        if (use_point == 1) { vec3 L = light_pos - v_pos; float d = length(L); L /= d;
            c += blinn(N, V, L, base, light_col, 1.0 / (1.0 + atten * d * d)); }
        if (use_dir == 1) c += blinn(N, V, normalize(dir_to_light), base, dir_col, 1.0);
        if (use_spot == 1) { vec3 L = spot_pos - v_pos; float d = length(L); L /= d;
            float cd = dot(-L, normalize(spot_dir));
            float cone = smoothstep(spot_outer, spot_inner, cd);       // soft cone edge
            c += blinn(N, V, L, base, spot_col, cone / (1.0 + spot_atten * d * d)); }
    }
    if (gamma == 1) c = pow(c, vec3(1.0 / 2.2));                      // linear -> sRGB
    frag = vec4(c, 1.0);
}"""


class Lit:
    """General Blinn-Phong program (point + directional + spot light, gamma, two-sided)."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.prog = ctx.program(vertex_shader=LIT_VS, fragment_shader=LIT_FS)
        setu(self.prog, ambient=0.15, shininess=32.0, spec=0.4, light_col=(1, 1, 1), dir_col=(1, 1, 1),
             spot_col=(1, 1, 1), spot_inner=0.95, spot_outer=0.88, back_color=(0.2, 0.4, 0.9),
             near_far=(0.1, 100.0), atten=0.0, spot_atten=0.0, dir_to_light=(0, 1, 0), color=(.8, .8, .8))

    def mesh(self, m, dynamic=False):
        return GLMesh(self.ctx, self.prog, m, dynamic)

    def set(self, **kw):
        setu(self.prog, **kw)

    def draw(self, mesh, model, color=(.8, .8, .8), **kw):
        setu(self.prog, model=model, color=color, **kw)
        mesh.vao.render()


class Flat:
    """Unlit coloured lines/points."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.prog = ctx.program(vertex_shader="""#version 330
            uniform mat4 mvp; in vec3 in_pos; void main(){ gl_Position = mvp * vec4(in_pos, 1.0); }""",
                                fragment_shader="""#version 330
            uniform vec4 color; out vec4 f; void main(){ f = color; }""")

    def lines(self, pts):
        vbo = self.ctx.buffer(np.asarray(pts, 'f4').tobytes())
        vao = self.ctx.vertex_array(self.prog, [(vbo, '3f', 'in_pos')])
        return (vbo, vao)

    def draw(self, lines, mvp, color=(1, 1, 1, 1), mode=moderngl.LINES):
        setu(self.prog, mvp=mvp, color=tuple(color) if len(color) == 4 else tuple(color) + (1.0,))
        lines[1].render(mode)


class ScreenQuad:
    """Shows a CPU-side image (software renderers) as a letter-boxed full-window texture."""

    def __init__(self, ctx, w, h, comps=3):
        self.ctx, self.w, self.h = ctx, w, h
        self.tex = ctx.texture((w, h), comps)
        self.tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.prog = ctx.program(vertex_shader="""#version 330
            in vec2 in_pos; in vec2 in_uv; out vec2 uv;
            void main(){ uv = in_uv; gl_Position = vec4(in_pos, 0.0, 1.0); }""",
                                fragment_shader="""#version 330
            uniform sampler2D tex; in vec2 uv; out vec4 f;
            void main(){ f = vec4(texture(tex, uv).rgb, 1.0); }""")
        data = np.array([-1, -1, 0, 0, 1, -1, 1, 0, -1, 1, 0, 1, 1, 1, 1, 1], 'f4')
        self.vbo = ctx.buffer(data.tobytes())
        self.vao = ctx.vertex_array(self.prog, [(self.vbo, '2f 2f', 'in_pos', 'in_uv')])

    def update(self, img):
        """img: (h,w,3) float in [0,1] or uint8; row 0 is the BOTTOM row."""
        if img.dtype != np.uint8:
            img = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
        self.tex.write(np.ascontiguousarray(img).tobytes())

    def draw(self, fb_w, fb_h):
        s = min(fb_w / self.w, fb_h / self.h)
        vw, vh = int(self.w * s), int(self.h * s)
        self.ctx.viewport = ((fb_w - vw) // 2, (fb_h - vh) // 2, vw, vh)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.tex.use(0)
        self.prog['tex'].value = 0
        self.vao.render(moderngl.TRIANGLE_STRIP)


class Orbit:
    """Orbit camera: drag to rotate, scroll to zoom."""

    def __init__(self, dist=8.0, yaw=0.6, pitch=0.4, target=(0, 0, 0)):
        self.dist, self.yaw, self.pitch = dist, yaw, pitch
        self.target = np.array(target, float)

    def eye(self):
        cp = np.cos(self.pitch)
        return self.target + self.dist * np.array([cp * np.sin(self.yaw), np.sin(self.pitch), cp * np.cos(self.yaw)])

    def drag(self, dx, dy):
        self.yaw -= dx * 0.008
        self.pitch = float(np.clip(self.pitch + dy * 0.008, -1.5, 1.5))

    def zoom(self, dy, lo=0.5, hi=500):
        self.dist = float(np.clip(self.dist * 0.9 ** dy, lo, hi))

    def view(self):
        return look_at(self.eye(), self.target)


# ============================================================ application base class
class App:
    """Window + GL context + input plumbing. Subclass and override update/draw/on_*."""

    def __init__(self, title, width=1100, height=750, samples=4, capture=False, resizable=True):
        if not glfw.init():
            raise RuntimeError("glfw.init() failed")
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
        glfw.window_hint(glfw.RESIZABLE, resizable)
        glfw.window_hint(glfw.SAMPLES, samples)
        self.win = glfw.create_window(width, height, title, None, None)
        if not self.win:
            glfw.terminate()
            raise RuntimeError("could not create an OpenGL 3.3 window")
        glfw.make_context_current(self.win)
        glfw.swap_interval(1)
        self.ctx = moderngl.create_context()
        self.keys, self.buttons = set(), set()
        self.mouse = np.zeros(2)
        self._last = None
        self._title, self._title_t = title, 0.0
        if capture:
            glfw.set_input_mode(self.win, glfw.CURSOR, glfw.CURSOR_DISABLED)
        glfw.set_key_callback(self.win, self._key)
        glfw.set_cursor_pos_callback(self.win, self._cursor)
        glfw.set_mouse_button_callback(self.win, self._button)
        glfw.set_scroll_callback(self.win, lambda w, x, y: self.on_scroll(y))

    # ---- queries
    @property
    def win_size(self):
        return glfw.get_window_size(self.win)

    @property
    def fb_size(self):
        return glfw.get_framebuffer_size(self.win)

    @property
    def aspect(self):
        w, h = self.fb_size
        return w / max(h, 1)

    def down(self, key):
        return key in self.keys

    def mouse_ndc(self):
        w, h = self.win_size
        return 2 * self.mouse[0] / w - 1, 1 - 2 * self.mouse[1] / h

    def mouse_fb(self):
        """Mouse in framebuffer pixels, origin bottom-left (GL convention)."""
        w, h = self.win_size
        fw, fh = self.fb_size
        return self.mouse[0] * fw / w, (h - self.mouse[1]) * fh / h

    def set_title(self, text):
        t = glfw.get_time()
        if t - self._title_t > 0.2:
            glfw.set_window_title(self.win, text)
            self._title_t = t

    # ---- callbacks
    def _key(self, win, key, sc, action, mods):
        if action == glfw.PRESS:
            self.keys.add(key)
        elif action == glfw.RELEASE:
            self.keys.discard(key)
        if action in (glfw.PRESS, glfw.REPEAT):
            if key == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(win, True)
            self.on_key(key, mods, action == glfw.REPEAT)

    def _cursor(self, win, x, y):
        dx, dy = (0, 0) if self._last is None else (x - self._last[0], y - self._last[1])
        self._last = (x, y)
        self.mouse[:] = (x, y)
        self.on_cursor(x, y, dx, dy)

    def _button(self, win, button, action, mods):
        if action == glfw.PRESS:
            self.buttons.add(button)
        else:
            self.buttons.discard(button)
        self.on_button(button, action == glfw.PRESS)

    # ---- hooks
    def on_key(self, key, mods, repeat): pass
    def on_cursor(self, x, y, dx, dy): pass
    def on_button(self, button, pressed): pass
    def on_scroll(self, dy): pass
    def update(self, dt): pass
    def draw(self): pass

    def run(self):
        last = glfw.get_time()
        while not glfw.window_should_close(self.win):
            now = glfw.get_time()
            dt = min(now - last, 0.1)
            last = now
            glfw.poll_events()
            self.ctx.screen.use()
            w, h = self.fb_size
            self.ctx.viewport = (0, 0, w, h)
            self.update(dt)
            self.draw()
            glfw.swap_buffers(self.win)
        glfw.terminate()
