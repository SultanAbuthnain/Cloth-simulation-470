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

# Curated editorial color palettes: (name, primary_rgb, ink_primary_rgb, ink_accent_rgb, interior_rgb)
GARMENT_PALETTES: list[
    tuple[
        str,
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]
] = [
    ("Warm Oat Cream", (0.83, 0.77, 0.69), (0.17, 0.16, 0.15), (0.74, 0.34, 0.22), (0.66, 0.60, 0.53)),
    ("Acid Charcoal", (0.21, 0.22, 0.24), (0.94, 0.92, 0.89), (0.84, 0.34, 0.22), (0.14, 0.15, 0.17)),
    ("Mineral Sage", (0.48, 0.51, 0.45), (0.95, 0.94, 0.91), (0.88, 0.66, 0.53), (0.36, 0.39, 0.34)),
    ("Deep Espresso", (0.26, 0.19, 0.16), (0.94, 0.89, 0.82), (0.86, 0.48, 0.28), (0.18, 0.13, 0.11)),
    ("Slate Indigo", (0.22, 0.29, 0.39), (0.94, 0.93, 0.89), (0.88, 0.52, 0.30), (0.15, 0.20, 0.28)),
    ("Terracotta Clay", (0.66, 0.34, 0.24), (0.96, 0.93, 0.88), (0.17, 0.16, 0.15), (0.50, 0.25, 0.18)),
    ("Chalk Ivory", (0.92, 0.90, 0.86), (0.15, 0.16, 0.19), (0.20, 0.46, 0.39), (0.76, 0.74, 0.70)),
]

GARMENT_PATTERNS: list[tuple[str, str]] = [
    ("atelier", "Atelier Globe"),
    ("race_club", "Race Club 01"),
    ("archive", "Archive Minimal"),
    ("breton_stripe", "Studio Stripes"),
    ("colorblock", "Raglan Colorblock"),
]

GARMENT_PATTERN_MAP: dict[str, str] = dict(GARMENT_PATTERNS)

# Three distinct colored & patterned shirts placed on the clothes rack:
# (name, palette_idx, pattern_key, initial_x)
RACK_SHIRT_PRESETS: list[tuple[str, int, str, float]] = [
    ("Shirt 1", 0, "atelier", -2.00),
    ("Shirt 2", 1, "race_club", -0.05),
    ("Shirt 3", 2, "archive", 1.90),
]

MANNEQUIN_COLORS: list[tuple[str, tuple[float, float, float], tuple[float, float, float]]] = [
    (name, primary, back) for name, primary, _, _, back in GARMENT_PALETTES
]

# Clothes rack & architectural studio prop dimensions
RACK_ROD_Y = 3.15
RACK_ROD_Z = 0.0
RACK_HALF_W = 4.60
RACK_HANG_LIMIT_X = 2.55

STUDIO_SPHERE_CENTER: tuple[float, float, float] = (3.05, 0.56, -0.35)
STUDIO_SPHERE_RADIUS = 0.56


@dataclass(frozen=True)
class LightingPreset:
    """Studio cyclorama and 3-point softbox lighting preset."""

    name: str
    clear_color: tuple[float, float, float]
    cyc_color: tuple[float, float, float]
    key_dir: tuple[float, float, float]
    key_col: tuple[float, float, float]
    fill_dir: tuple[float, float, float]
    fill_col: tuple[float, float, float]
    rim_dir: tuple[float, float, float]
    rim_col: tuple[float, float, float]
    ambient_sky: tuple[float, float, float]
    ambient_ground: tuple[float, float, float]
    shadow_strength: float
    pool_center: tuple[float, float, float]
    pool_gain: float
    vignette: float


LIGHTING_PRESETS: list[LightingPreset] = [
    LightingPreset(
        name="Terracotta Editorial",
        clear_color=(0.44, 0.24, 0.16),
        cyc_color=(0.69, 0.42, 0.30),
        key_dir=(0.48, 0.72, 0.52),
        key_col=(1.42, 1.32, 1.22),
        fill_dir=(-0.65, 0.24, 0.55),
        fill_col=(0.42, 0.29, 0.23),
        rim_dir=(-0.22, 0.80, -0.56),
        rim_col=(0.46, 0.38, 0.34),
        ambient_sky=(0.24, 0.18, 0.15),
        ambient_ground=(0.20, 0.11, 0.08),
        shadow_strength=0.68,
        pool_center=(0.6, 1.3, -0.6),
        pool_gain=0.22,
        vignette=0.38,
    ),
    LightingPreset(
        name="Golden Hour",
        clear_color=(0.38, 0.19, 0.13),
        cyc_color=(0.60, 0.33, 0.23),
        key_dir=(0.62, 0.54, 0.56),
        key_col=(1.55, 1.28, 1.05),
        fill_dir=(-0.68, 0.22, 0.48),
        fill_col=(0.34, 0.22, 0.19),
        rim_dir=(-0.30, 0.78, -0.55),
        rim_col=(0.56, 0.40, 0.30),
        ambient_sky=(0.22, 0.15, 0.13),
        ambient_ground=(0.18, 0.09, 0.07),
        shadow_strength=0.76,
        pool_center=(0.9, 1.1, -0.8),
        pool_gain=0.28,
        vignette=0.45,
    ),
    LightingPreset(
        name="Gallery White",
        clear_color=(0.80, 0.80, 0.81),
        cyc_color=(0.92, 0.91, 0.89),
        key_dir=(0.45, 0.78, 0.50),
        key_col=(1.32, 1.31, 1.29),
        fill_dir=(-0.62, 0.28, 0.58),
        fill_col=(0.45, 0.47, 0.50),
        rim_dir=(-0.20, 0.82, -0.54),
        rim_col=(0.42, 0.44, 0.48),
        ambient_sky=(0.26, 0.27, 0.28),
        ambient_ground=(0.21, 0.20, 0.19),
        shadow_strength=0.58,
        pool_center=(0.2, 1.5, -0.4),
        pool_gain=0.14,
        vignette=0.22,
    ),
]
