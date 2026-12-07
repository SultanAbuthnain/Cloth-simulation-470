"""config.py - Central configuration, T-shirt style presets, and rack/mannequin constants."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SimConfig:
    """Configuration for classic grid cloth simulation and benchmarking."""

    # Grid & initial geometry
    grid_w: int = 32
    grid_h: int = 32
    width: float = 4.0
    height: float = 4.0
    top_y: float = 4.0
    init_tilt_deg: float = 25.0

    # Verlet integration & Jacobi solver
    fixed_dt: float = 1.0 / 60.0
    damping: float = 0.992
    gravity: tuple[float, float, float] = (0.0, -9.81, 0.0)
    jacobi_iters: int = 8

    # Constraint stiffnesses
    stiff_struct: float = 1.0
    stiff_shear: float = 0.85
    stiff_bend: float = 0.35

    # Sphere & floor colliders
    sphere_center: tuple[float, float, float] = (0.0, 1.65, 0.0)
    sphere_radius: float = 0.85
    sphere_margin: float = 0.03
    sphere_friction: float = 0.35
    floor_y: float = 0.0
    floor_margin: float = 0.015
    floor_friction: float = 0.50

    # Wind environment
    wind_enabled: bool = False
    wind_dir: tuple[float, float, float] = (0.15, 0.10, 1.0)
    wind_strength: float = 14.0


@dataclass(frozen=True)
class TShirtStyle:
    """Defines structural dimensions and neckline/sleeve geometry of a T-shirt style."""

    key: str
    label: str
    sleeve_cols: int
    sleeve_len: float
    neck_kind: str  # "crew", "vneck", "scoop"
    neck_w: float
    neck_d: float
    armhole_rows: int = 0


TSHIRT_STYLES: list[TShirtStyle] = [
    TShirtStyle(
        key="crew",
        label="Crew-Neck Tee",
        sleeve_cols=4,
        sleeve_len=0.42,
        neck_kind="crew",
        neck_w=0.22,
        neck_d=0.14,
        armhole_rows=0,
    ),
    TShirtStyle(
        key="vneck",
        label="V-Neck Tee",
        sleeve_cols=4,
        sleeve_len=0.42,
        neck_kind="vneck",
        neck_w=0.24,
        neck_d=0.30,
        armhole_rows=0,
    ),
    TShirtStyle(
        key="long_sleeve",
        label="Long-Sleeve Shirt",
        sleeve_cols=7,
        sleeve_len=0.86,
        neck_kind="crew",
        neck_w=0.22,
        neck_d=0.14,
        armhole_rows=0,
    ),
    TShirtStyle(
        key="tank",
        label="Tank Top",
        sleeve_cols=0,
        sleeve_len=0.0,
        neck_kind="scoop",
        neck_w=0.27,
        neck_d=0.25,
        armhole_rows=5,
    ),
]

TSHIRT_STYLE_MAP: dict[str, TShirtStyle] = {s.key: s for s in TSHIRT_STYLES}

# Three distinct colored shirts placed on the clothes rack:
# (name, front_rgb, back_rgb, initial_x)
RACK_SHIRT_PRESETS: list[tuple[str, tuple[float, float, float], tuple[float, float, float], float]] = [
    ("Orange Tee", (0.95, 0.45, 0.12), (0.15, 0.45, 0.92), -2.1),
    ("Emerald Tee", (0.12, 0.72, 0.58), (0.85, 0.35, 0.28), 0.0),
    ("Crimson Tee", (0.86, 0.18, 0.32), (0.20, 0.40, 0.78), 2.1),
]

# Color choices for the mannequin's shirt
MANNEQUIN_COLORS: list[tuple[str, tuple[float, float, float], tuple[float, float, float]]] = [
    ("Orange", (0.95, 0.45, 0.12), (0.15, 0.45, 0.92)),
    ("Emerald", (0.12, 0.72, 0.58), (0.85, 0.35, 0.28)),
    ("Crimson", (0.86, 0.18, 0.32), (0.20, 0.40, 0.78)),
    ("Royal Blue", (0.18, 0.42, 0.88), (0.92, 0.55, 0.20)),
    ("Charcoal", (0.22, 0.24, 0.28), (0.75, 0.78, 0.82)),
]

# Clothes rack dimensions
RACK_ROD_Y = 4.20
RACK_ROD_Z = 0.0
RACK_HALF_W = 3.40
RACK_HANG_LIMIT_X = 2.95
