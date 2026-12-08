from __future__ import annotations

import time
import glfw
import moderngl

from benchmarking.profiler import FrameProfiler
from common import Orbit, perspective
from config import SimConfig
from physics.cloth import ClothSimulation
from rendering.renderer import SceneRenderer


def run_benchmark(frames: int = 300, warmup: int = 30, wind: bool = False) -> None:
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
    orbit = Orbit(dist=8.2, yaw=0.45, pitch=0.25, target=(0.0, 2.0, 0.0))
    view, proj, eye = orbit.view(), perspective(45.0, 1200 / 800, 0.1, 100.0), orbit.eye()

    print(f"\nBenchmarking P10 Cloth Simulation ({frames} measured, {warmup} warmup, wind={'ON' if wind else 'OFF'})")
    print("| Grid | Particles | Structural | Shear | Bend | Total Constraints | Iters | Sim (ms) | Render (ms) | Frame (ms) | FPS |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    try:
        for g in (16, 32, 64):
            for iters in (1, 2, 4, 8, 16):
                sim = ClothSimulation(SimConfig(grid_w=g, grid_h=g, jacobi_iters=iters, wind_enabled=wind))
                renderer = SceneRenderer(ctx, sim)
                profiler = FrameProfiler(window=frames)
                for f in range(warmup + frames):
                    tf0 = time.perf_counter()
                    ts0 = time.perf_counter()
                    sim.step()
                    sim_ms = (time.perf_counter() - ts0) * 1000.0

                    tr0 = time.perf_counter()
                    ctx.screen.use()
                    ctx.viewport = (0, 0, 1200, 800)
                    renderer.render(view, proj, eye, drag_idx=None, show_helpers=False)
                    ctx.finish()
                    ren_ms = (time.perf_counter() - tr0) * 1000.0
                    if f >= warmup:
                        profiler.record(sim_ms, ren_ms, (time.perf_counter() - tf0) * 1000.0)
                s_ms, r_ms, f_ms, fps = profiler.averages()
                c = sim.counts
                print(f"| {g}x{g} | {c['particles']} | {c['structural']} | {c['shear']} | {c['bend']} | {c['total']} | {iters} | {s_ms:.3f} | {r_ms:.3f} | {f_ms:.3f} | {fps:.1f} |")
    finally:
        glfw.destroy_window(win)
        glfw.terminate()
