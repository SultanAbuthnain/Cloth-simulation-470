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
        sleeve_len=0.35,
        neck_kind="crew",
        neck_w=0.165,
        neck_d=0.13,
        armhole_rows=0,
    ),
    TShirtStyle(
        key="vneck",
        label="V-Neck Tee",
        sleeve_cols=4,
        sleeve_len=0.35,
        neck_kind="vneck",
        neck_w=0.185,
        neck_d=0.28,
        armhole_rows=0,
    ),
    TShirtStyle(
        key="long_sleeve",
        label="Long-Sleeve Shirt",
        sleeve_cols=7,
        sleeve_len=0.84,
        neck_kind="crew",
        neck_w=0.165,
        neck_d=0.13,
        armhole_rows=0,
    ),
    TShirtStyle(
        key="tank",
        label="Tank Top",
        sleeve_cols=0,
        sleeve_len=0.0,
        neck_kind="scoop",
        neck_w=0.22,
        neck_d=0.24,
        armhole_rows=6,
    ),
]

TSHIRT_STYLE_MAP: dict[str, TShirtStyle] = {s.key: s for s in TSHIRT_STYLES}

# Curated color palettes: (name, primary_rgb, accent_rgb, detail_rgb, back_rgb)
GARMENT_PALETTES: list[
    tuple[
        str,
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]
] = [
    ("Sunset Orange", (0.93, 0.42, 0.12), (0.97, 0.94, 0.88), (0.16, 0.18, 0.24), (0.15, 0.45, 0.92)),
    ("Emerald Forest", (0.11, 0.56, 0.45), (0.95, 0.93, 0.88), (0.09, 0.20, 0.18), (0.82, 0.36, 0.28)),
    ("Crimson Berry", (0.78, 0.16, 0.28), (0.97, 0.94, 0.90), (0.18, 0.10, 0.14), (0.20, 0.40, 0.78)),
    ("Ocean Navy", (0.14, 0.27, 0.52), (0.94, 0.88, 0.74), (0.08, 0.13, 0.24), (0.88, 0.52, 0.20)),
    ("Sage Olive", (0.38, 0.48, 0.34), (0.94, 0.92, 0.85), (0.18, 0.22, 0.16), (0.30, 0.38, 0.55)),
    ("Charcoal Noir", (0.19, 0.21, 0.25), (0.88, 0.84, 0.76), (0.85, 0.44, 0.18), (0.64, 0.68, 0.74)),
    ("Sandstone Cream", (0.86, 0.80, 0.70), (0.22, 0.28, 0.38), (0.58, 0.28, 0.18), (0.28, 0.40, 0.58)),
]

GARMENT_PATTERNS: list[tuple[str, str]] = [
    ("chest_stripe", "Breton Stripes"),
    ("graphic_emblem", "Geometric Emblem"),
    ("colorblock", "Color-Block Raglan"),
    ("varsity", "Varsity Bands"),
    ("heather_solid", "Heather Knit"),
]

GARMENT_PATTERN_MAP: dict[str, str] = dict(GARMENT_PATTERNS)

# Three distinct colored & patterned shirts placed on the clothes rack:
# (name, palette_idx, pattern_key, initial_x)
RACK_SHIRT_PRESETS: list[tuple[str, int, str, float]] = [
    ("Shirt 1", 0, "chest_stripe", -2.1),
    ("Shirt 2", 1, "graphic_emblem", 0.0),
    ("Shirt 3", 2, "colorblock", 2.1),
]

MANNEQUIN_COLORS: list[tuple[str, tuple[float, float, float], tuple[float, float, float]]] = [
    (name, primary, back) for name, primary, _, _, back in GARMENT_PALETTES
]

# Clothes rack dimensions
RACK_ROD_Y = 4.20
RACK_ROD_Z = 0.0
RACK_HALF_W = 3.40
RACK_HANG_LIMIT_X = 2.95
