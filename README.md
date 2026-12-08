# COMP470 Project P10 — Real-Time Cloth Simulation

Modular Python + OpenGL 3.3 (`glfw`, `moderngl`, `numpy`, `Pillow`, `common.py`) cloth simulation featuring an interactive **Clothes Rack** with three movable/removable graphic T-shirts suspended in a warm terracotta studio cyclorama, real-time PCF soft shadow-mapped 3-point lighting (`L`), a switchable **Mannequin** display (`M`) with changeable T-shirt styles, and the classic benchmarkable cloth solver.

## Project Structure

```text
project_cg/
├── main.py                    # Single-command CLI entry point (rack/mannequin/classic/--benchmark)
├── config.py                  # SimConfig, TShirtStyle presets, rack/mannequin colors & dimensions
├── common.py                  # Course-supplied math, procedural mesh, Lit/Flat/Orbit/App helpers
├── physics/
│   ├── cloth.py               # ClothSimulation (W x H grid cloth + Verlet + Jacobi + collisions)
│   ├── garment.py             # TShirtCloth (3D stitched two-layer T-shirts for rack & mannequin)
│   ├── constraints.py         # ConstraintSystem (structural, shear, bend, seam + Jacobi delta solver)
│   └── collisions.py          # CollisionSystem & BodyCollider (sphere, capsule, floor + friction)
├── rendering/
│   ├── cloth_shader.py        # Shadow-mapped ACES Filmic cotton shader & dynamic VBO
│   ├── mesh.py                # ClothMeshGeometry (static triangle indices & area-weighted normals)
│   ├── props.py               # Studio cyclorama, suspended matte-black rail, hangers, sphere, mannequin
│   ├── renderer.py            # WardrobeRenderer (2-pass shadow-mapped studio & mannequin) & SceneRenderer
│   ├── studio_shader.py       # 2048x2048 PCF shadow pass & 3-point ACES Filmic studio shader
│   └── textures.py            # High-res Pillow+NumPy T-shirt graphics (ATELIER, RACE CLUB 01, ARCHIVE)
├── interaction/
│   ├── picker.py              # ClothPicker (ray-particle pick & camera-plane drag)
│   └── wardrobe.py            # WardrobeController (move/remove/rehang shirts, M toggle, style/color)
├── app/
│   └── cloth_app.py           # ClothApp (camera, input handling, fixed-timestep loop, HUD)
└── benchmarking/
    ├── profiler.py            # FrameProfiler (rolling averages for Sim, Render, Frame, FPS)
    └── runner.py              # run_benchmark() across grids (16, 32, 64) x iters (1, 2, 4, 8, 16)
```

## Running & Benchmarking

From `project_cg/`:

```powershell
# Interactive Clothes Rack with 3 colored T-shirts on white base (press M for Mannequin)
python main.py

# Start directly in Mannequin mode
python main.py --mode mannequin

# Original single-sheet + sphere demo
python main.py --mode classic --grid 32 --iters 8

# Automated benchmark sweep (16/32/64 grids x 1/2/4/8/16 iterations)
python main.py --benchmark --frames 300
```

## Controls

- **`M`:** Switch display between **Clothes Rack** (3 T-shirts) and **Mannequin** (wearing 1 T-shirt)
- **Left-click & drag on a shirt:**
  - *On Rack:* Grab hanger/shoulders to slide along the rack, pull away from the rod to **remove** it onto the white floor, move it around, and bring it back to the rod (green snap ring) to **rehang** it; grab the lower fabric to tug it.
  - *On Mannequin:* Tug and drape the worn T-shirt smoothly along a camera-facing plane.
- **Left-drag background / Right-drag:** Orbit camera | **Scroll:** Zoom
- **`C` / `P`:** Cycle color palette (`C`) and T-shirt design pattern (`P`: `Atelier Globe`, `Race Club 01`, `Archive Minimal`, `Studio Stripes`, `Raglan Colorblock`) in **both** Rack and Mannequin modes
- **`L`:** Cycle studio lighting & cyclorama mood (`Terracotta Editorial`, `Golden Hour`, `Gallery White`)
- **Rack shortcuts:** `1`/`2`/`3` select shirt, `U` remove/rehang selected shirt, `Left`/`Right` arrows slide along rod
- **Mannequin shortcuts:** `T` cycle T-shirt style (`Crew-Neck`, `V-Neck`, `Long-Sleeve`, `Tank Top`), `1`–`4` pick style directly
- **`W`:** Toggle wind | **`R`:** Reset | **`Space`:** Pause / Resume | **`Esc`:** Quit
