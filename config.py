from dataclasses import dataclass


@dataclass
class SimConfig:
    grid_w: int = 32
    grid_h: int = 32
    width: float = 4.0
    height: float = 4.0
    top_y: float = 4.0
    init_tilt_deg: float = 25.0
    fixed_dt: float = 1.0 / 60.0
    damping: float = 0.992
    gravity: tuple = (0.0, -9.81, 0.0)
    jacobi_iters: int = 8
    stiff_struct: float = 1.0
    stiff_shear: float = 0.85
    stiff_bend: float = 0.35
    sphere_center: tuple = (0.0, 1.65, 0.0)
    sphere_radius: float = 0.85
    sphere_margin: float = 0.03
    sphere_friction: float = 0.35
    floor_y: float = 0.0
    floor_margin: float = 0.015
    floor_friction: float = 0.50
    wind_enabled: bool = False
    wind_dir: tuple = (0.15, 0.10, 1.0)
    wind_strength: float = 14.0


@dataclass(frozen=True)
class TShirtStyle:
    key: str
    label: str
    sleeve_cols: int
    sleeve_len: float
    neck_kind: str
    neck_w: float
    neck_d: float
    armhole_rows: int = 0


TSHIRT_STYLES = [
    TShirtStyle("crew", "Crew-Neck Tee", 4, 0.35, "crew", 0.165, 0.13),
    TShirtStyle("vneck", "V-Neck Tee", 4, 0.35, "vneck", 0.185, 0.28),
    TShirtStyle("long_sleeve", "Long-Sleeve Shirt", 7, 0.84, "crew", 0.165, 0.13),
    TShirtStyle("tank", "Tank Top", 0, 0.0, "scoop", 0.22, 0.24, armhole_rows=6),
]
TSHIRT_STYLE_MAP = {s.key: s for s in TSHIRT_STYLES}

# (name, primary_rgb, ink_primary_rgb, ink_accent_rgb, interior_rgb)
GARMENT_PALETTES = [
    ("Warm Oat Cream", (0.83, 0.77, 0.69), (0.17, 0.16, 0.15), (0.74, 0.34, 0.22), (0.66, 0.60, 0.53)),
    ("Acid Charcoal", (0.21, 0.22, 0.24), (0.94, 0.92, 0.89), (0.84, 0.34, 0.22), (0.14, 0.15, 0.17)),
    ("Mineral Sage", (0.48, 0.51, 0.45), (0.95, 0.94, 0.91), (0.88, 0.66, 0.53), (0.36, 0.39, 0.34)),
    ("Deep Espresso", (0.26, 0.19, 0.16), (0.94, 0.89, 0.82), (0.86, 0.48, 0.28), (0.18, 0.13, 0.11)),
    ("Slate Indigo", (0.22, 0.29, 0.39), (0.94, 0.93, 0.89), (0.88, 0.52, 0.30), (0.15, 0.20, 0.28)),
    ("Terracotta Clay", (0.66, 0.34, 0.24), (0.96, 0.93, 0.88), (0.17, 0.16, 0.15), (0.50, 0.25, 0.18)),
    ("Chalk Ivory", (0.92, 0.90, 0.86), (0.15, 0.16, 0.19), (0.20, 0.46, 0.39), (0.76, 0.74, 0.70)),
]

GARMENT_PATTERNS = [
    ("atelier", "Atelier Globe"),
    ("race_club", "Race Club 01"),
    ("archive", "Archive Minimal"),
    ("breton_stripe", "Studio Stripes"),
    ("colorblock", "Raglan Colorblock"),
]
GARMENT_PATTERN_MAP = dict(GARMENT_PATTERNS)

RACK_SHIRT_PRESETS = [
    ("Shirt 1", 0, "atelier", -2.00),
    ("Shirt 2", 1, "race_club", -0.05),
    ("Shirt 3", 2, "archive", 1.90),
]

RACK_ROD_Y = 3.15
RACK_ROD_Z = 0.0
RACK_HALF_W = 4.60
RACK_HANG_LIMIT_X = 2.55
STUDIO_SPHERE_CENTER = (3.05, 0.56, -0.35)
STUDIO_SPHERE_RADIUS = 0.56


@dataclass(frozen=True)
class LightingPreset:
    name: str
    clear_color: tuple
    cyc_color: tuple
    key_dir: tuple
    key_col: tuple
    fill_dir: tuple
    fill_col: tuple
    rim_dir: tuple
    rim_col: tuple
    ambient_sky: tuple
    ambient_ground: tuple
    shadow_strength: float
    pool_center: tuple
    pool_gain: float
    vignette: float


LIGHTING_PRESETS = [
    LightingPreset(
        "Terracotta Editorial", (0.44, 0.24, 0.16), (0.69, 0.42, 0.30),
        (0.48, 0.72, 0.52), (1.42, 1.32, 1.22), (-0.65, 0.24, 0.55), (0.42, 0.29, 0.23),
        (-0.22, 0.80, -0.56), (0.46, 0.38, 0.34), (0.24, 0.18, 0.15), (0.20, 0.11, 0.08),
        0.68, (0.6, 1.3, -0.6), 0.22, 0.38,
    ),
    LightingPreset(
        "Golden Hour", (0.38, 0.19, 0.13), (0.60, 0.33, 0.23),
        (0.62, 0.54, 0.56), (1.55, 1.28, 1.05), (-0.68, 0.22, 0.48), (0.34, 0.22, 0.19),
        (-0.30, 0.78, -0.55), (0.56, 0.40, 0.30), (0.22, 0.15, 0.13), (0.18, 0.09, 0.07),
        0.76, (0.9, 1.1, -0.8), 0.28, 0.45,
    ),
    LightingPreset(
        "Gallery White", (0.80, 0.80, 0.81), (0.92, 0.91, 0.89),
        (0.45, 0.78, 0.50), (1.32, 1.31, 1.29), (-0.62, 0.28, 0.58), (0.45, 0.47, 0.50),
        (-0.20, 0.82, -0.54), (0.42, 0.44, 0.48), (0.26, 0.27, 0.28), (0.21, 0.20, 0.19),
        0.58, (0.2, 1.5, -0.4), 0.14, 0.22,
    ),
]
