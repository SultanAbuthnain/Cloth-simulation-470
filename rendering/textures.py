"""textures.py - Editorial Pillow+NumPy T-shirt graphics, vintage wash masks, and woven cotton."""
from __future__ import annotations

import os

import moderngl
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Torso UV spans x in [0.25, 0.75] (0.74m wide) vs y in [0, 1] (1.32m tall):
# multiply horizontal pixel radii by TORSO_X_SCALE so circular shapes look round on 3D cloth.
TORSO_X_SCALE = (1.32 * 0.5) / 0.74  # ~0.8919


def _load_font(candidates: tuple[str, ...], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_dirs = (r"C:\Windows\Fonts", "/usr/share/fonts/truetype")
    for name in candidates:
        for d in font_dirs:
            path = os.path.join(d, name)
            if os.path.isfile(path):
                try:
                    return ImageFont.truetype(path, size=size)
                except OSError:
                    pass
    return ImageFont.load_default()


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _band(coord: np.ndarray, lo: float, hi: float, feather: float = 0.005) -> np.ndarray:
    return _smoothstep(lo - feather, lo + feather, coord) * (
        1.0 - _smoothstep(hi - feather, hi + feather, coord)
    )


def _bilinear_noise(grid_n: int, out_size: int, rng: np.random.Generator) -> np.ndarray:
    grid = rng.uniform(0.0, 1.0, size=(grid_n + 1, grid_n + 1)).astype(np.float32)
    grid[-1, :] = grid[0, :]
    grid[:, -1] = grid[:, 0]
    coords = np.linspace(0.0, float(grid_n), out_size, endpoint=False, dtype=np.float32)
    i0 = np.floor(coords).astype(np.int32)
    f = coords - i0
    f = f * f * (3.0 - 2.0 * f)
    i1 = i0 + 1
    fy, fx = f[:, None], f[None, :]
    v00 = grid[i0[:, None], i0[None, :]]
    v10 = grid[i0[:, None], i1[None, :]]
    v01 = grid[i1[:, None], i0[None, :]]
    v11 = grid[i1[:, None], i1[None, :]]
    return (1.0 - fy) * ((1.0 - fx) * v00 + fx * v10) + fy * ((1.0 - fx) * v01 + fx * v11)


def _fbm_noise(size: int, seed: int, octaves: tuple[tuple[int, float], ...]) -> np.ndarray:
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size), dtype=np.float32)
    total_w = 0.0
    for grid_n, w in octaves:
        acc += w * _bilinear_noise(grid_n, size, rng)
        total_w += w
    acc /= max(total_w, 1e-6)
    lo, hi = float(acc.min()), float(acc.max())
    return (acc - lo) / max(hi - lo, 1e-6)


def _cotton_weave(size: int = 1024, seed: int = 11) -> np.ndarray:
    """High-resolution woven jersey cotton grain with ribbed collar, hem stitch, and cuff trim."""
    rng = np.random.default_rng(seed)
    idx = np.arange(size, dtype=np.float32)
    yy, xx = np.meshgrid(idx, idx, indexing="ij")
    v = yy / float(size)
    u = xx / float(size)

    warp = np.sin(xx * (2.0 * np.pi / 4.0))
    weft = np.sin(yy * (2.0 * np.pi / 4.0))
    slub = np.sin(yy * (2.0 * np.pi / 37.0)) * 0.12 + np.sin(xx * (2.0 * np.pi / 43.0)) * 0.08
    grain = rng.normal(0.0, 0.09, size=(size, size)).astype(np.float32)
    weave = 0.58 + 0.14 * (warp * weft) + 0.08 * slub + grain

    is_torso = _band(u, 0.245, 0.755, 0.006)
    is_sleeve = 1.0 - is_torso
    cuff_d = np.minimum(u, 1.0 - u)

    # Ribbed crew-neck arc & subtle collar seam shadow around u=0.5, v=0.09
    neck_r = np.hypot((u - 0.50) / 0.125, v / 0.105)
    collar_rib = _band(neck_r, 0.88, 1.08, 0.04) * (0.5 + 0.5 * np.sin(u * 260.0))
    weave -= 0.10 * collar_rib * is_torso

    # Twin-needle bottom hem & sleeve cuff stitch shading
    hem_trim = _band(v, 0.944, 0.953, 0.003) * is_torso
    cuff_trim = _band(cuff_d, 0.022, 0.032, 0.003) * is_sleeve
    weave -= 0.16 * (hem_trim + cuff_trim)
    return np.clip(weave, 0.0, 1.0)


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: int = 255,
    stroke_width: int = 0,
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font, stroke_width=stroke_width)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    x = cx - 0.5 * tw - bbox[0]
    y = cy - 0.5 * th - bbox[1]
    draw.text((x, y), text, font=font, fill=fill, stroke_width=stroke_width, stroke_fill=fill)


def _draw_tilted_ellipse_mask(
    uu: np.ndarray,
    vv: np.ndarray,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    angle_deg: float,
    half_thickness: float,
) -> np.ndarray:
    """Analytical anti-aliased tilted ellipse ring in normalized UV coordinates."""
    dx = (uu - cx) / TORSO_X_SCALE
    dy = vv - cy
    ang = np.radians(angle_deg)
    ca, sa = np.cos(ang), np.sin(ang)
    xr = dx * ca + dy * sa
    yr = -dx * sa + dy * ca
    rx_s = rx
    ry_s = ry
    # Approximate Euclidean distance to ellipse F(x,y) = sqrt((xr/rx)^2 + (yr/ry)^2) - 1
    f = np.sqrt((xr / rx_s) ** 2 + (yr / ry_s) ** 2 + 1e-12)
    grad = np.sqrt((xr / (rx_s * rx_s)) ** 2 + (yr / (ry_s * ry_s)) ** 2 + 1e-12) / np.maximum(f, 1e-6)
    dist = np.abs(f - 1.0) / np.maximum(grad, 1e-6)
    return 1.0 - _smoothstep(half_thickness * 0.72, half_thickness * 1.18, dist)


def _build_atelier(size: int, uu: np.ndarray, vv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    img_r = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img_r)

    f_title = _load_font(("impact.ttf", "ARIALNB.TTF", "arialbd.ttf"), int(size * 0.058))
    f_sub = _load_font(("arialbd.ttf", "bahnschrift.ttf", "arial.ttf"), int(size * 0.022))
    f_micro = _load_font(("arialbd.ttf", "bahnschrift.ttf", "arial.ttf"), int(size * 0.0135))

    # Crisp editorial frame centered on torso UV x in [256, 768]
    x0, x1 = int(size * 0.345), int(size * 0.655)
    y0, y1 = int(size * 0.235), int(size * 0.705)
    lw = max(2, int(size * 0.0028))
    draw.rectangle([x0, y0, x1, y1], outline=245, width=lw)

    top_rule_y = int(size * 0.278)
    bot_rule_y = int(size * 0.655)
    draw.line([(x0, top_rule_y), (x1, top_rule_y)], fill=235, width=max(1, lw - 1))
    draw.line([(x0, bot_rule_y), (x1, bot_rule_y)], fill=235, width=max(1, lw - 1))

    cx = size * 0.50
    _draw_centered_text(draw, cx, size * 0.256, "ATELIER // STUDIO EDITION", f_micro, fill=220)
    _draw_centered_text(draw, cx, size * 0.352, "ATELIER", f_title, fill=255, stroke_width=1)

    # True circular wireframe globe (compensating horizontal UV scale so 3D render is circular)
    gy = size * 0.482
    ry = size * 0.072
    rx = ry * TORSO_X_SCALE
    draw.ellipse([cx - rx, gy - ry, cx + rx, gy + ry], outline=250, width=lw)
    draw.ellipse([cx - 0.56 * rx, gy - ry, cx + 0.56 * rx, gy + ry], outline=235, width=max(1, lw - 1))
    draw.line([(cx - rx, gy), (cx + rx, gy)], fill=240, width=max(1, lw - 1))
    draw.line([(cx, gy - ry), (cx, gy + ry)], fill=240, width=max(1, lw - 1))
    draw.arc([cx - 0.92 * rx, gy - 0.60 * ry, cx + 0.92 * rx, gy - 0.12 * ry], start=12, end=168, fill=225, width=max(1, lw - 1))
    draw.arc([cx - 0.92 * rx, gy + 0.12 * ry, cx + 0.92 * rx, gy + 0.60 * ry], start=192, end=348, fill=225, width=max(1, lw - 1))

    _draw_centered_text(draw, cx, size * 0.605, "NO. 02 — BON TEE", f_sub, fill=255)
    _draw_centered_text(draw, cx, size * 0.680, "PERMANENT COLLECTION  024", f_micro, fill=240)

    r_mask = np.asarray(img_r, dtype=np.float32) / 255.0
    g_mask = np.zeros_like(r_mask)
    wash = 0.16 * _fbm_noise(size, seed=21, octaves=((5, 1.0), (11, 0.6), (22, 0.3)))
    return r_mask, g_mask, wash


def _build_race_club(size: int, uu: np.ndarray, vv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    img_r = Image.new("L", (size, size), 0)
    draw_r = ImageDraw.Draw(img_r)

    f_micro = _load_font(("arialbd.ttf", "bahnschrift.ttf", "arial.ttf"), int(size * 0.0135))
    f_club = _load_font(("impact.ttf", "ARIALNB.TTF", "arialbd.ttf"), int(size * 0.050))
    f_num = _load_font(("impact.ttf", "ARIALNB.TTF", "arialbd.ttf"), int(size * 0.100))

    cx = size * 0.50
    x0, x1 = int(size * 0.355), int(size * 0.645)
    lw = max(2, int(size * 0.0024))
    draw_r.line([(x0, int(size * 0.255)), (x1, int(size * 0.255))], fill=225, width=lw)
    _draw_centered_text(draw_r, cx, size * 0.240, "ARCHIVAL DIVISION // SERIES 01", f_micro, fill=225)
    _draw_centered_text(draw_r, cx, size * 0.328, "RACE CLUB", f_club, fill=255, stroke_width=1)
    _draw_centered_text(draw_r, cx, size * 0.485, "01", f_num, fill=255, stroke_width=1)
    draw_r.line([(x0, int(size * 0.605)), (x1, int(size * 0.605))], fill=225, width=lw)
    _draw_centered_text(draw_r, cx, size * 0.625, "GARMENT DYED HEAVYWEIGHT JERSEY", f_micro, fill=215)

    r_mask = np.asarray(img_r, dtype=np.float32) / 255.0

    # Two dynamic overlapping tilted orbital rings around "01" (white ring in R, terracotta-red ring in G)
    white_ring = _draw_tilted_ellipse_mask(
        uu, vv, cx=0.50, cy=0.485, rx=0.145, ry=0.046, angle_deg=14.0, half_thickness=0.0036
    )
    accent_ring = _draw_tilted_ellipse_mask(
        uu, vv, cx=0.50, cy=0.485, rx=0.155, ry=0.052, angle_deg=-15.0, half_thickness=0.0052
    )
    r_mask = np.maximum(r_mask, 0.92 * white_ring)
    g_mask = accent_ring.astype(np.float32)

    # Strong vintage acid-wash cloudy texture
    clouds = _fbm_noise(size, seed=37, octaves=((5, 1.0), (10, 0.85), (20, 0.55), (40, 0.28)))
    acid_wash = 0.88 * _smoothstep(0.28, 0.82, clouds)
    return r_mask, g_mask, acid_wash


def _build_archive(size: int, uu: np.ndarray, vv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    img_r = Image.new("L", (size, size), 0)
    img_g = Image.new("L", (size, size), 0)
    dr = ImageDraw.Draw(img_r)
    dg = ImageDraw.Draw(img_g)

    f_logo = _load_font(("impact.ttf", "ARIALNB.TTF", "arialbd.ttf"), int(size * 0.027))
    f_sub = _load_font(("arialbd.ttf", "bahnschrift.ttf", "arial.ttf"), int(size * 0.0125))

    # Minimalist wearer's left-chest mark (u ~ 0.60, v ~ 0.295)
    lx = size * 0.600
    bar_w = size * 0.048
    dg.rectangle([lx - bar_w * 0.6, size * 0.264, lx + bar_w * 0.6, size * 0.273], fill=250)
    _draw_centered_text(dr, lx, size * 0.298, "ARCHIVE", f_logo, fill=255)
    _draw_centered_text(dr, lx, size * 0.326, "EDITION 03", f_sub, fill=240)

    r_mask = np.asarray(img_r, dtype=np.float32) / 255.0
    g_mask = np.asarray(img_g, dtype=np.float32) / 255.0

    # Soft mineral-washed sage/stone mottling
    clouds = _fbm_noise(size, seed=53, octaves=((4, 1.0), (9, 0.7), (18, 0.45), (36, 0.2)))
    mineral_wash = 0.58 * _smoothstep(0.25, 0.85, clouds)
    return r_mask, g_mask, mineral_wash


def _build_breton_stripe(uu: np.ndarray, vv: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    is_torso = _band(uu, 0.245, 0.755, 0.006)
    is_sleeve = 1.0 - is_torso
    cuff_d = np.minimum(uu, 1.0 - uu)

    r_mask = np.zeros_like(uu)
    g_mask = np.zeros_like(uu)
    for y0, y1 in ((0.24, 0.29), (0.34, 0.39), (0.44, 0.49), (0.54, 0.59), (0.64, 0.69)):
        r_mask = np.maximum(r_mask, _band(vv, y0, y1, 0.004) * is_torso)
    g_mask = np.maximum(g_mask, _band(vv, 0.215, 0.228, 0.003) * is_torso)
    g_mask = np.maximum(g_mask, _band(vv, 0.705, 0.718, 0.003) * is_torso)
    r_mask = np.maximum(r_mask, _band(cuff_d, 0.018, 0.052, 0.004) * is_sleeve)
    g_mask = np.maximum(g_mask, _band(cuff_d, 0.062, 0.078, 0.003) * is_sleeve)
    wash = 0.18 * _fbm_noise(size, seed=71, octaves=((6, 1.0), (14, 0.5)))
    return r_mask, g_mask, wash


def _build_colorblock(uu: np.ndarray, vv: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    is_torso = _band(uu, 0.245, 0.755, 0.006)
    is_sleeve = 1.0 - is_torso
    cuff_d = np.minimum(uu, 1.0 - uu)

    yoke = (1.0 - _smoothstep(0.275, 0.288, vv)) * is_torso
    r_mask = np.maximum(is_sleeve, yoke)
    g_mask = np.maximum(
        _band(vv, 0.288, 0.312, 0.004) * is_torso,
        _band(cuff_d, 0.014, 0.045, 0.004) * is_sleeve,
    )
    wash = 0.16 * _fbm_noise(size, seed=89, octaves=((5, 1.0), (12, 0.5)))
    return r_mask, g_mask, wash


def _build_pattern_mask(pattern_key: str, size: int = 1024) -> np.ndarray:
    """Return uint8 (H, W, 4) RGBA map: R=ink1, G=ink2, B=cotton weave+AO, A=vintage wash."""
    v = np.linspace(0.0, 1.0, size, dtype=np.float32)
    u = np.linspace(0.0, 1.0, size, dtype=np.float32)
    vv, uu = np.meshgrid(v, u, indexing="ij")

    weave = _cotton_weave(size=size)

    if pattern_key == "atelier":
        r_mask, g_mask, wash = _build_atelier(size, uu, vv)
    elif pattern_key == "race_club":
        r_mask, g_mask, wash = _build_race_club(size, uu, vv)
    elif pattern_key == "archive":
        r_mask, g_mask, wash = _build_archive(size, uu, vv)
    elif pattern_key == "breton_stripe":
        r_mask, g_mask, wash = _build_breton_stripe(uu, vv, size)
    elif pattern_key == "colorblock":
        r_mask, g_mask, wash = _build_colorblock(uu, vv, size)
    else:
        raise ValueError(f"Unknown pattern key: {pattern_key!r}")

    rgba = np.stack(
        [
            np.clip(r_mask * 255.0 + 0.5, 0, 255),
            np.clip(g_mask * 255.0 + 0.5, 0, 255),
            np.clip(weave * 255.0 + 0.5, 0, 255),
            np.clip(wash * 255.0 + 0.5, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    return rgba


def create_pattern_textures(ctx: moderngl.Context, size: int = 1024) -> dict[str, moderngl.Texture]:
    """Build high-res mipmapped RGBA OpenGL textures for all editorial T-shirt designs."""
    keys = ("atelier", "race_club", "archive", "breton_stripe", "colorblock")
    textures: dict[str, moderngl.Texture] = {}
    max_aniso = float(getattr(ctx, "max_anisotropy", 1.0))
    for key in keys:
        img = _build_pattern_mask(key, size=size)
        tex = ctx.texture((size, size), 4, np.ascontiguousarray(img).tobytes())
        tex.repeat_x = False
        tex.repeat_y = False
        tex.build_mipmaps()
        tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        if max_aniso > 1.0 and hasattr(tex, "anisotropy"):
            tex.anisotropy = min(8.0, max_aniso)
        textures[key] = tex
    return textures
