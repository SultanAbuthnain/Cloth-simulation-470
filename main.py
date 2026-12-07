"""main.py - Interactive P10 Real-Time Cloth Simulation & benchmark runner.

One-command execution (from project_cg/):
    python main.py
    python main.py --grid 32 --iters 8 --wind
    python main.py --benchmark --frames 300

Allowed stack only: Python 3.10+, glfw, moderngl, numpy, common.py.
"""
from __future__ import annotations

import argparse
import time

import glfw
import moderngl
import numpy as np

from common import (
    App,
    Flat,
    Lit,
    Orbit,
    make_plane,
    make_sphere,
    normalize,
    perspective,
    scale,
    translate,
    unproject_ray,
)
from cloth import ClothSimulation
from profiler import FrameProfiler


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


class ClothApp(App):
    """Interactive OpenGL 3.3 cloth simulation application."""

    def __init__(self, grid_size: int = 32, iters: int = 8, wind: bool = False) -> None:
        super().__init__(
            title=f"P10 Cloth Simulation ({grid_size}x{grid_size}, iters={iters})",
            width=1200,
            height=800,
            samples=4,
        )
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)

        self.sim = ClothSimulation(
            grid_w=grid_size,
            grid_h=grid_size,
            jacobi_iters=iters,
            wind_enabled=wind,
        )
        self.orbit = Orbit(dist=8.2, yaw=0.45, pitch=0.25, target=(0.0, 2.0, 0.0))
        self.lit = Lit(self.ctx)
        self.flat = Flat(self.ctx)
        self.profiler = FrameProfiler(window=300)

        # Dynamic cloth mesh (static IBO, dynamic interleaved pos+nrm VBO)
        self.cloth_mesh = self.lit.mesh(self.sim.mesh_tuple(), dynamic=True)

        # Static scene meshes
        self.sphere_mesh = self.lit.mesh(make_sphere(r=self.sim.sphere_radius, nlat=28, nlon=56))
        self.floor_mesh = self.lit.mesh(make_plane(sx=8.0, sz=8.0))
        self.marker_mesh = self.lit.mesh(make_sphere(r=1.0, nlat=12, nlon=24))
        self.grid_lines = self.flat.lines(_build_floor_grid(8.0, 1.0, 0.002))

        p_left = self.sim.pos[0]
        p_right = self.sim.pos[self.sim.grid_w - 1]
        self.bar_lines = self.flat.lines(np.vstack([p_left, p_right]).astype(np.float32))

        # Lighting configuration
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

        self.paused = False
        self.accum = 0.0
        self.orbiting = False
        self._last_sim_ms = 0.0
        self._last_frame_start = time.perf_counter()

        self._print_startup_info()

    def _print_startup_info(self) -> None:
        c = self.sim.counts
        print("=" * 72)
        print("COMP470 Project P10 - Real-Time Cloth Simulation")
        print(
            f"Grid: {self.sim.grid_w}x{self.sim.grid_h} | "
            f"Particles: {c['particles']} | Jacobi Iters: {self.sim.jacobi_iters}"
        )
        print(
            f"Constraints: Total={c['total']} "
            f"(Structural={c['structural']}, Shear={c['shear']}, Bend={c['bend']})"
        )
        print("Controls:")
        print("  Left-click cloth + drag : Pick & drag particle on camera plane")
        print("  Left-drag bg / Right-drag: Orbit camera | Scroll: Zoom")
        print("  W                       : Toggle wind")
        print("  R                       : Reset cloth")
        print("  Space                   : Pause / Resume")
        print("  Esc                     : Quit (prints averaged timings)")
        print("=" * 72)

    def _proj(self) -> np.ndarray:
        return perspective(45.0, self.aspect, 0.1, 100.0)

    def _mouse_ray(self) -> tuple[np.ndarray, np.ndarray]:
        vp = self._proj() @ self.orbit.view()
        inv_vp = np.linalg.inv(vp)
        nx, ny = self.mouse_ndc()
        return unproject_ray(inv_vp, nx, ny)

    # ------------------------------------------------------------------ input hooks
    def on_key(self, key: int, mods: int, repeat: bool) -> None:
        if repeat:
            return
        if key == glfw.KEY_W:
            self.sim.wind_enabled = not self.sim.wind_enabled
            print(f"Wind: {'ON' if self.sim.wind_enabled else 'OFF'}")
        elif key == glfw.KEY_R:
            self.sim.reset()
            self.accum = 0.0
            print("Cloth reset.")
        elif key == glfw.KEY_SPACE:
            self.paused = not self.paused
            print("Simulation PAUSED." if self.paused else "Simulation RESUMED.")

    def on_button(self, button: int, pressed: bool) -> None:
        if button == glfw.MOUSE_BUTTON_LEFT:
            if pressed:
                ray_o, ray_d = self._mouse_ray()
                hit = self.sim.pick_particle(ray_o, ray_d)
                if hit is not None:
                    plane_n = normalize(self.orbit.eye() - self.orbit.target)
                    self.sim.begin_drag(hit, plane_n)
                    self.sim.update_drag(ray_o, ray_d, paused=self.paused)
                    self.orbiting = False
                else:
                    self.orbiting = True
            else:
                if self.sim.drag_idx is not None:
                    self.sim.end_drag()
                self.orbiting = False
        elif button == glfw.MOUSE_BUTTON_RIGHT:
            self.orbiting = pressed

    def on_cursor(self, x: float, y: float, dx: float, dy: float) -> None:
        if self.sim.drag_idx is not None and glfw.MOUSE_BUTTON_LEFT in self.buttons:
            ray_o, ray_d = self._mouse_ray()
            self.sim.update_drag(ray_o, ray_d, paused=self.paused)
        elif self.orbiting:
            self.orbit.drag(dx, dy)

    def on_scroll(self, dy: float) -> None:
        self.orbit.zoom(dy)

    # ------------------------------------------------------------------ update & draw
    def update(self, dt: float) -> None:
        t0 = time.perf_counter()
        if not self.paused:
            self.accum += min(dt, 4.0 * self.sim.fixed_dt)
            while self.accum >= self.sim.fixed_dt:
                self.sim.step()
                self.accum -= self.sim.fixed_dt
        self._last_sim_ms = (time.perf_counter() - t0) * 1000.0

    def draw(self) -> None:
        t_ren0 = time.perf_counter()
        self.ctx.clear(0.08, 0.09, 0.12, 1.0)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)

        view = self.orbit.view()
        proj = self._proj()
        vp = proj @ view
        eye = self.orbit.eye()

        self.lit.set(view=view, proj=proj, cam_pos=tuple(eye))

        # Floor + subtle grid lines
        self.lit.draw(
            self.floor_mesh,
            translate(0.0, self.sim.floor_y, 0.0),
            color=(0.24, 0.26, 0.30),
            use_back=0,
            spec=0.05,
        )
        self.flat.draw(self.grid_lines, vp, color=(0.35, 0.38, 0.44, 1.0), mode=moderngl.LINES)

        # Collision sphere
        self.lit.draw(
            self.sphere_mesh,
            translate(*self.sim.sphere_center),
            color=(0.55, 0.58, 0.64),
            use_back=0,
            spec=0.45,
        )

        # Dynamic cloth mesh (two-sided lighting: front orange, back blue)
        self.cloth_mesh.update(self.sim.pos, self.sim.normals)
        self.lit.draw(
            self.cloth_mesh,
            np.eye(4),
            color=(0.95, 0.45, 0.12),
            back_color=(0.15, 0.45, 0.92),
            use_back=1,
            spec=0.25,
        )

        # Top pin markers and subtle mounting line
        self.flat.draw(self.bar_lines, vp, color=(0.75, 0.78, 0.84, 1.0), mode=moderngl.LINES)
        for pin_idx in (0, self.sim.grid_w - 1):
            p = self.sim.pos[pin_idx]
            self.lit.draw(
                self.marker_mesh,
                translate(*p) @ scale(0.06),
                color=(0.95, 0.85, 0.25),
                use_back=0,
                spec=0.5,
            )

        # Active drag handle marker
        if self.sim.drag_idx is not None:
            dp = self.sim.pos[self.sim.drag_idx]
            self.lit.draw(
                self.marker_mesh,
                translate(*dp) @ scale(0.075),
                color=(0.20, 0.95, 0.45),
                use_back=0,
                spec=0.5,
            )

        render_ms = (time.perf_counter() - t_ren0) * 1000.0
        now = time.perf_counter()
        frame_ms = (now - self._last_frame_start) * 1000.0
        self._last_frame_start = now

        self.profiler.record(self._last_sim_ms, render_ms, frame_ms)
        avg_sim, avg_ren, _, fps = self.profiler.averages()
        c = self.sim.counts
        wind_str = "Wind:ON" if self.sim.wind_enabled else "Wind:OFF"
        pause_str = " | PAUSED" if self.paused else ""
        self.set_title(
            f"P10 Cloth {self.sim.grid_w}x{self.sim.grid_h} "
            f"({c['particles']} pts, {c['total']} cstr, iters={self.sim.jacobi_iters}) | "
            f"Sim: {avg_sim:.2f}ms | Render: {avg_ren:.2f}ms | "
            f"{fps:.1f} FPS | {wind_str}{pause_str}"
        )

        if self.profiler.should_report(300):
            print(
                self.profiler.format_report(
                    self.sim.grid_w, self.sim.grid_h, c, self.sim.jacobi_iters
                )
            )


def run_benchmark(frames: int = 300, warmup: int = 30, wind: bool = False) -> None:
    """Benchmark grid sizes (16, 32, 64) x Jacobi iterations (1, 2, 4, 8, 16)."""
    if not glfw.init():
        raise RuntimeError("glfw.init() failed")

    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
    glfw.window_hint(glfw.SAMPLES, 4)
    glfw.window_hint(glfw.VISIBLE, False)

    win = glfw.create_window(1200, 800, "P10 Benchmark", None, None)
    if not win:
        glfw.terminate()
        raise RuntimeError("Could not create OpenGL 3.3 window for benchmark")

    glfw.make_context_current(win)
    glfw.swap_interval(0)
    ctx = moderngl.create_context()
    ctx.enable(moderngl.DEPTH_TEST)
    ctx.disable(moderngl.CULL_FACE)

    lit = Lit(ctx)
    lit.set(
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
    orbit = Orbit(dist=8.2, yaw=0.45, pitch=0.25, target=(0.0, 2.0, 0.0))
    view = orbit.view()
    proj = perspective(45.0, 1200 / 800, 0.1, 100.0)
    eye = orbit.eye()
    lit.set(view=view, proj=proj, cam_pos=tuple(eye))

    sphere_mesh = lit.mesh(make_sphere(r=0.85, nlat=28, nlon=56))
    floor_mesh = lit.mesh(make_plane(sx=8.0, sz=8.0))
    ident = np.eye(4)

    grids = (16, 32, 64)
    iters_list = (1, 2, 4, 8, 16)

    print(f"\nBenchmarking P10 Cloth Simulation ({frames} measured frames, {warmup} warmup frames, wind={'ON' if wind else 'OFF'})")
    print("| Grid | Particles | Structural | Shear | Bend | Total Constraints | Iters | Sim (ms) | Render (ms) | Frame (ms) | FPS |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    try:
        for g in grids:
            for iters in iters_list:
                sim = ClothSimulation(grid_w=g, grid_h=g, jacobi_iters=iters, wind_enabled=wind)
                cloth_mesh = lit.mesh(sim.mesh_tuple(), dynamic=True)
                sphere_model = translate(*sim.sphere_center)
                floor_model = translate(0.0, sim.floor_y, 0.0)
                profiler = FrameProfiler(window=frames)

                for f in range(warmup + frames):
                    t_frame0 = time.perf_counter()

                    t_sim0 = time.perf_counter()
                    sim.step()
                    sim_ms = (time.perf_counter() - t_sim0) * 1000.0

                    t_ren0 = time.perf_counter()
                    ctx.screen.use()
                    ctx.viewport = (0, 0, 1200, 800)
                    ctx.clear(0.08, 0.09, 0.12, 1.0)
                    lit.draw(floor_mesh, floor_model, color=(0.24, 0.26, 0.30), use_back=0, spec=0.05)
                    lit.draw(sphere_mesh, sphere_model, color=(0.55, 0.58, 0.64), use_back=0, spec=0.45)
                    cloth_mesh.update(sim.pos, sim.normals)
                    lit.draw(
                        cloth_mesh,
                        ident,
                        color=(0.95, 0.45, 0.12),
                        back_color=(0.15, 0.45, 0.92),
                        use_back=1,
                        spec=0.25,
                    )
                    ctx.finish()
                    render_ms = (time.perf_counter() - t_ren0) * 1000.0

                    frame_ms = (time.perf_counter() - t_frame0) * 1000.0
                    if f >= warmup:
                        profiler.record(sim_ms, render_ms, frame_ms)

                avg_sim, avg_ren, avg_frame, fps = profiler.averages()
                c = sim.counts
                print(
                    f"| {g}x{g} | {c['particles']} | {c['structural']} | {c['shear']} | "
                    f"{c['bend']} | {c['total']} | {iters} | {avg_sim:.3f} | "
                    f"{avg_ren:.3f} | {avg_frame:.3f} | {fps:.1f} |"
                )
    finally:
        glfw.destroy_window(win)
        glfw.terminate()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="COMP470 Project P10 - Real-Time Cloth Simulation")
    parser.add_argument("--grid", type=int, default=32, help="Grid resolution W=H (default: 32)")
    parser.add_argument("--iters", type=int, default=8, help="Jacobi iterations per step (default: 8)")
    parser.add_argument("--wind", action="store_true", help="Start with wind enabled")
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run automated benchmark across grids (16, 32, 64) and Jacobi iters (1, 2, 4, 8, 16)",
    )
    parser.add_argument("--frames", type=int, default=300, help="Frames per config in benchmark mode")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.benchmark:
        run_benchmark(frames=args.frames, wind=args.wind)
        return

    app = ClothApp(grid_size=args.grid, iters=args.iters, wind=args.wind)
    try:
        app.run()
    finally:
        if app.profiler.total_frames > 0:
            print(
                "Final summary: "
                + app.profiler.format_report(
                    app.sim.grid_w, app.sim.grid_h, app.sim.counts, app.sim.jacobi_iters
                )
            )


if __name__ == "__main__":
    main()
