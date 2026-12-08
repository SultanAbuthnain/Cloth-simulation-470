# COMP470 Project P10 - Real-Time Cloth Simulation

Verlet + Jacobi cloth solver in Python / OpenGL 3.3 (`glfw`, `moderngl`, `numpy`, `Pillow`, `common.py`) with Clothes Rack, Mannequin, Classic cloth, and benchmark modes.

## Run
```powershell
python main.py                  # Rack mode (3 shirts, terracotta studio)
python main.py --mode mannequin # Mannequin mode
python main.py --mode classic   # Single cloth sheet + sphere
python main.py --benchmark      # Benchmark 16/32/64 grids x 1..16 Jacobi iters
```

## Controls
- `M`: Switch between Clothes Rack and Mannequin
- Left-drag on shirt: Slide/remove/rehang on rack, or tug cloth
- Left-drag background / Right-drag: Orbit | Scroll: Zoom
- `C` / `P` / `L`: Cycle color palette / shirt design / studio lighting
- Rack: `1`-`3` select shirt, `U` remove/rehang, `Left`/`Right` slide
- Mannequin: `T` or `1`-`4` change shirt style
- `W`: Wind | `R`: Reset | `Space`: Pause | `Esc`: Quit
