"""runner.py - Automated benchmark sweep over grid resolutions and Jacobi iterations."""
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

    orbit = Orbit(dist=8.2, yaw=0.45, pitch=0.25, target=(0.0, 2.0, 0.0))
    view = orbit.view()
    proj = perspective(45.0, 1200 / 800, 0.1, 100.0)
    eye = orbit.eye()

    grids = (16, 32, 64)
    iters_list = (1, 2, 4, 8, 16)

    print(
        f"\nBenchmarking P10 Cloth Simulation ({frames} measured frames, "
        f"{warmup} warmup frames, wind={'ON' if wind else 'OFF'})"
    )
    print(
        "| Grid | Particles | Structural | Shear | Bend | Total Constraints | "
        "Iters | Sim (ms) | Render (ms) | Frame (ms) | FPS |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    try:
        for g in grids:
            for iters in iters_list:
                cfg = SimConfig(grid_w=g, grid_h=g, jacobi_iters=iters, wind_enabled=wind)
                sim = ClothSimulation(cfg)
                renderer = SceneRenderer(ctx, sim)
                profiler = FrameProfiler(window=frames)

                for f in range(warmup + frames):
                    t_frame0 = time.perf_counter()

                    t_sim0 = time.perf_counter()
                    sim.step()
                    sim_ms = (time.perf_counter() - t_sim0) * 1000.0

                    t_ren0 = time.perf_counter()
                    ctx.screen.use()
                    ctx.viewport = (0, 0, 1200, 800)
                    renderer.render(view, proj, eye, drag_idx=None, show_helpers=False)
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
