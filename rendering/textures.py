"""textures.py - Pure-NumPy procedural woven cotton and graphic T-shirt pattern masks."""
from __future__ import annotations

import moderngl
import numpy as np


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _band(coord: np.ndarray, lo: float, hi: float, feather: float = 0.006) -> np.ndarray:
    return _smoothstep(lo - feather, lo + feather, coord) * (
        1.0 - _smoothstep(hi - feather, hi + feather, coord)
    )


def _cotton_weave(size: int = 512, seed: int = 7) -> np.ndarray:
    """Generate a subtle, realistic woven cotton micro-texture in [0, 1]."""
    rng = np.random.default_rng(seed)
    idx = np.arange(size, dtype=np.float32)
    yy, xx = np.meshgrid(idx, idx, indexing="ij")
    warp = np.sin(xx * (2.0 * np.pi / 4.0))
    weft = np.sin(yy * (2.0 * np.pi / 4.0))
    slub = np.sin(yy * (2.0 * np.pi / 23.0)) * 0.15 + np.sin(xx * (2.0 * np.pi / 31.0)) * 0.10
    noise = rng.normal(0.0, 0.16, size=(size, size)).astype(np.float32)
    weave = 0.56 + 0.16 * (warp * weft) + 0.10 * slub + noise
    return np.clip(weave, 0.0, 1.0)


def _build_pattern_mask(pattern_key: str, size: int = 512) -> np.ndarray:
    """Return uint8 (H, W, 3) texture where R=accent mask, G=detail mask, B=cotton weave."""
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)
    vv, uu = np.meshgrid(v, u, indexing="ij")

    is_torso = _band(uu, 0.245, 0.755, 0.008)
    is_sleeve = 1.0 - is_torso

    # Distance from nearest sleeve cuff edge (u=0 or u=1)
    cuff_d = np.minimum(uu, 1.0 - uu)

    accent = np.zeros_like(uu)
    detail = np.zeros_like(uu)
    weave = _cotton_weave(size=size)

    # Subtle stitched hem & cuff border shading in weave channel
    hem_trim = _band(vv, 0.945, 0.955, 0.004) * is_torso
    cuff_trim = _band(cuff_d, 0.025, 0.036, 0.004) * is_sleeve
    weave = np.clip(weave - 0.18 * (hem_trim + cuff_trim), 0.0, 1.0)

    if pattern_key == "chest_stripe":
        # Crisp Breton horizontal stripes across torso + matching sleeve cuff bands
        for y0, y1 in ((0.24, 0.295), (0.345, 0.40), (0.45, 0.505), (0.555, 0.61), (0.66, 0.715)):
            accent = np.maximum(accent, _band(vv, y0, y1, 0.005) * is_torso)
        # Thin detail pinstripe above top stripe & near hem
        detail = np.maximum(detail, _band(vv, 0.215, 0.228, 0.004) * is_torso)
        detail = np.maximum(detail, _band(vv, 0.730, 0.742, 0.004) * is_torso)
        # Matching sleeve cuff stripes
        accent = np.maximum(accent, _band(cuff_d, 0.020, 0.055, 0.005) * is_sleeve)
        detail = np.maximum(detail, _band(cuff_d, 0.068, 0.085, 0.004) * is_sleeve)

    elif pattern_key == "graphic_emblem":
        # Clean streetwear geometric mountain-sun diamond emblem centered on chest
        cx, cy = 0.50, 0.36
        dx = (uu - cx) / 0.105
        dy = (vv - cy) / 0.125
        diamond = np.abs(dx) + np.abs(dy)
        outer_ring = (1.0 - _smoothstep(0.95, 1.02, diamond)) * _smoothstep(0.76, 0.83, diamond)
        inner_fill = 1.0 - _smoothstep(0.76, 0.82, diamond)

        # Mountain peaks & rising sun inside emblem
        peak1 = (vv > (cy + 0.06 - 0.14 * (1.0 - np.abs((uu - (cx - 0.025)) / 0.065)))) & (vv < cy + 0.08)
        peak2 = (vv > (cy + 0.06 - 0.11 * (1.0 - np.abs((uu - (cx + 0.032)) / 0.055)))) & (vv < cy + 0.08)
        sun_d = np.hypot((uu - (cx + 0.020)) / 0.026, (vv - (cy - 0.042)) / 0.032)
        sun = 1.0 - _smoothstep(0.88, 1.02, sun_d)

        detail = np.maximum(detail, outer_ring * is_torso)
        accent = np.maximum(accent, inner_fill * is_torso)
        detail = np.maximum(detail, (peak1 | peak2).astype(np.float32) * inner_fill * is_torso)
        accent = np.where((sun > 0.5) & (inner_fill > 0.5), 1.0, accent)

        # Clean twin chest bars underneath emblem + subtle sleeve trim
        detail = np.maximum(detail, _band(vv, 0.525, 0.540, 0.004) * _band(uu, 0.40, 0.60, 0.005))
        accent = np.maximum(accent, _band(vv, 0.552, 0.562, 0.004) * _band(uu, 0.43, 0.57, 0.005))
        accent = np.maximum(accent, _band(cuff_d, 0.012, 0.035, 0.004) * is_sleeve)

    elif pattern_key == "colorblock":
        # Modern raglan contrast sleeves + crisp upper chest yoke + dividing band
        accent = np.maximum(accent, is_sleeve)
        yoke = 1.0 - _smoothstep(0.285, 0.300, vv)
        accent = np.maximum(accent, yoke * is_torso)
        detail = np.maximum(detail, _band(vv, 0.295, 0.320, 0.005) * is_torso)
        # Contrast cuff band
        detail = np.maximum(detail, _band(cuff_d, 0.015, 0.048, 0.005) * is_sleeve)

    elif pattern_key == "varsity":
        # Bold athletic double chest band + double sleeve stripes
        accent = np.maximum(accent, _band(vv, 0.31, 0.385, 0.005) * is_torso)
        detail = np.maximum(detail, _band(vv, 0.40, 0.445, 0.005) * is_torso)
        accent = np.maximum(accent, _band(cuff_d, 0.035, 0.072, 0.005) * is_sleeve)
        detail = np.maximum(detail, _band(cuff_d, 0.088, 0.115, 0.005) * is_sleeve)
        # Hem varsity accent stripe
        accent = np.maximum(accent, _band(vv, 0.90, 0.935, 0.005) * is_torso)

    elif pattern_key == "heather_solid":
        # Refined minimalist heather cotton with delicate collar/cuff/hem accent pipings
        accent = np.maximum(accent, _band(vv, 0.945, 0.965, 0.004) * is_torso)
        accent = np.maximum(accent, _band(cuff_d, 0.010, 0.028, 0.004) * is_sleeve)

    rgb = np.stack(
        [
            np.clip(accent * 255.0 + 0.5, 0, 255),
            np.clip(detail * 255.0 + 0.5, 0, 255),
            np.clip(weave * 255.0 + 0.5, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    return rgb


def create_pattern_textures(ctx: moderngl.Context, size: int = 512) -> dict[str, moderngl.Texture]:
    """Build mipmapped OpenGL textures for all T-shirt design patterns."""
    keys = ("chest_stripe", "graphic_emblem", "colorblock", "varsity", "heather_solid")
    textures: dict[str, moderngl.Texture] = {}
    for key in keys:
        img = _build_pattern_mask(key, size=size)
        tex = ctx.texture((size, size), 3, np.ascontiguousarray(img).tobytes())
        tex.repeat_x = False
        tex.repeat_y = False
        tex.build_mipmaps()
        tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        textures[key] = tex
    return textures
