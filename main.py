"""main.py - Single-command entry point for P10 Real-Time Cloth Simulation.

Usage (from project_cg/ or parent folder):
    python main.py                  # Interactive Clothes Rack (press M for Mannequin)
    python main.py --mode mannequin # Start directly in Mannequin mode
    python main.py --mode classic   # Original single-sheet + sphere demo
    python main.py --benchmark      # Benchmark 16/32/64 grids x 1..16 Jacobi iters
"""
from __future__ import annotations

import argparse

from app import ClothApp
from benchmarking import run_benchmark


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="COMP470 Project P10 - Real-Time Cloth Simulation")
    parser.add_argument(
        "--mode",
        choices=("rack", "mannequin", "classic"),
        default="rack",
        help="Starting display mode (default: rack)",
    )
    parser.add_argument("--grid", type=int, default=32, help="Classic grid resolution W=H (default: 32)")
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

    app = ClothApp(mode=args.mode, grid_size=args.grid, iters=args.iters, wind=args.wind)
    try:
        app.run()
    finally:
        if app.profiler.total_frames > 0:
            avg_sim, avg_ren, avg_frame, fps = app.profiler.averages()
            print(
                f"Final timing summary ({app.profiler.total_frames} frames): "
                f"Sim={avg_sim:.3f} ms | Render={avg_ren:.3f} ms | "
                f"Frame={avg_frame:.3f} ms | FPS={fps:.1f}"
            )


if __name__ == "__main__":
    main()
