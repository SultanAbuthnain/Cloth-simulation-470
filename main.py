from __future__ import annotations

import argparse

from app import ClothApp
from benchmarking import run_benchmark


def main() -> None:
    p = argparse.ArgumentParser(description="COMP470 P10 Cloth Simulation")
    p.add_argument("--mode", choices=("rack", "mannequin", "classic"), default="rack")
    p.add_argument("--grid", type=int, default=32)
    p.add_argument("--iters", type=int, default=8)
    p.add_argument("--wind", action="store_true")
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--frames", type=int, default=300)
    args = p.parse_args()

    if args.benchmark:
        run_benchmark(frames=args.frames, wind=args.wind)
        return

    app = ClothApp(mode=args.mode, grid_size=args.grid, iters=args.iters, wind=args.wind)
    try:
        app.run()
    finally:
        if app.profiler.total_frames > 0:
            s, r, f, fps = app.profiler.averages()
            print(f"Summary ({app.profiler.total_frames} frames): Sim={s:.3f}ms Render={r:.3f}ms Frame={f:.3f}ms FPS={fps:.1f}")


if __name__ == "__main__":
    main()
