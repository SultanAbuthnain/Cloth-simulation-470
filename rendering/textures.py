from __future__ import annotations

import os
import moderngl
import numpy as np
from PIL import Image, ImageDraw, ImageFont

TORSO_X_SCALE = (1.32 * 0.5) / 0.74


def _load_font(candidates: tuple[str, ...], size: int):
    for name in candidates:
        for d in (r"C:\Windows\Fonts", "/usr/share/fonts/truetype"):
            path = os.path.join(d, name)
            if os.path.isfile(path):
                try:
                    return ImageFont.truetype(path, size=size)
                except OSError:
                    pass
    return ImageFont.load_default()


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _band(c: np.ndarray, lo: float, hi: float, f: float = 0.005) -> np.ndarray:
    return _smoothstep(lo - f, lo + f, c) * (1.0 - _smoothstep(hi - f, hi + f, c))


def _fbm_noise(size: int, seed: int, octaves: tuple) -> np.ndarray:
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size), dtype=np.float32)
    tw = 0.0
    for gn, w in octaves:
        grid = rng.uniform(0.0, 1.0, size=(gn + 1, gn + 1)).astype(np.float32)
        grid[-1, :], grid[:, -1] = grid[0, :], grid[:, 0]
        coords = np.linspace(0.0, float(gn), size, endpoint=False, dtype=np.float32)
        i0 = np.floor(coords).astype(np.int32)
        f = coords - i0
        f = f * f * (3.0 - 2.0 * f)
        i1 = i0 + 1
        fy, fx = f[:, None], f[None, :]
        acc += w * ((1 - fy) * ((1 - fx) * grid[i0[:, None], i0[None, :]] + fx * grid[i0[:, None], i1[None, :]]) + fy * ((1 - fx) * grid[i1[:, None], i0[None, :]] + fx * grid[i1[:, None], i1[None, :]]))
        tw += w
    acc /= max(tw, 1e-6)
    lo, hi = float(acc.min()), float(acc.max())
    return (acc - lo) / max(hi - lo, 1e-6)


def _cotton_weave(size: int = 1024, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = np.arange(size, dtype=np.float32)
    yy, xx = np.meshgrid(idx, idx, indexing="ij")
    v, u = yy / float(size), xx / float(size)
    slub = 0.12 * np.sin(yy * (2 * np.pi / 37.0)) + 0.08 * np.sin(xx * (2 * np.pi / 43.0))
    weave = 0.58 + 0.14 * (np.sin(xx * (np.pi / 2.0)) * np.sin(yy * (np.pi / 2.0))) + 0.08 * slub + rng.normal(0.0, 0.09, (size, size)).astype(np.float32)

    is_torso = _band(u, 0.245, 0.755, 0.006)
    cuff_d = np.minimum(u, 1.0 - u)
    collar_rib = _band(np.hypot((u - 0.50) / 0.125, v / 0.105), 0.88, 1.08, 0.04) * (0.5 + 0.5 * np.sin(u * 260.0))
    weave -= 0.10 * collar_rib * is_torso
    weave -= 0.16 * (_band(v, 0.944, 0.953, 0.003) * is_torso + _band(cuff_d, 0.022, 0.032, 0.003) * (1.0 - is_torso))
    return np.clip(weave, 0.0, 1.0)


def _center_text(draw: ImageDraw.ImageDraw, cx: float, cy: float, text: str, font, fill: int = 255, stroke: int = 0) -> None:
    b = draw.textbbox((0, 0), text, font=font, stroke_width=stroke)
    draw.text((cx - 0.5 * (b[2] - b[0]) - b[0], cy - 0.5 * (b[3] - b[1]) - b[1]), text, font=font, fill=fill, stroke_width=stroke, stroke_fill=fill)


def _tilted_ellipse(uu: np.ndarray, vv: np.ndarray, cx: float, cy: float, rx: float, ry: float, deg: float, half_t: float) -> np.ndarray:
    dx, dy = (uu - cx) / TORSO_X_SCALE, vv - cy
    a = np.radians(deg)
    ca, sa = np.cos(a), np.sin(a)
    xr, yr = dx * ca + dy * sa, -dx * sa + dy * ca
    f = np.sqrt((xr / rx) ** 2 + (yr / ry) ** 2 + 1e-12)
    grad = np.sqrt((xr / (rx * rx)) ** 2 + (yr / (ry * ry)) ** 2 + 1e-12) / np.maximum(f, 1e-6)
    return 1.0 - _smoothstep(half_t * 0.72, half_t * 1.18, np.abs(f - 1.0) / np.maximum(grad, 1e-6))


def _build_pattern_mask(key: str, size: int = 1024) -> np.ndarray:
    lin = np.linspace(0.0, 1.0, size, dtype=np.float32)
    vv, uu = np.meshgrid(lin, lin, indexing="ij")
    weave = _cotton_weave(size=size)
    g_mask = np.zeros_like(uu)

    if key == "atelier":
        img_r = Image.new("L", (size, size), 0)
        d = ImageDraw.Draw(img_r)
        lw, cx = max(2, int(size * 0.0028)), size * 0.50
        x0, x1, y0, y1 = int(size * 0.345), int(size * 0.655), int(size * 0.235), int(size * 0.705)
        d.rectangle([x0, y0, x1, y1], outline=245, width=lw)
        d.line([(x0, int(size * 0.278)), (x1, int(size * 0.278))], fill=235, width=max(1, lw - 1))
        d.line([(x0, int(size * 0.655)), (x1, int(size * 0.655))], fill=235, width=max(1, lw - 1))
        f_title = _load_font(("impact.ttf", "ARIALNB.TTF", "arialbd.ttf"), int(size * 0.058))
        f_sub = _load_font(("arialbd.ttf", "bahnschrift.ttf", "arial.ttf"), int(size * 0.022))
        f_mic = _load_font(("arialbd.ttf", "bahnschrift.ttf", "arial.ttf"), int(size * 0.0135))
        _center_text(d, cx, size * 0.256, "ATELIER // STUDIO EDITION", f_mic, 220)
        _center_text(d, cx, size * 0.352, "ATELIER", f_title, 255, stroke=1)
        gy, ry = size * 0.482, size * 0.072
        rx = ry * TORSO_X_SCALE
        d.ellipse([cx - rx, gy - ry, cx + rx, gy + ry], outline=250, width=lw)
        d.ellipse([cx - 0.56 * rx, gy - ry, cx + 0.56 * rx, gy + ry], outline=235, width=max(1, lw - 1))
        d.line([(cx - rx, gy), (cx + rx, gy)], fill=240, width=max(1, lw - 1))
        d.line([(cx, gy - ry), (cx, gy + ry)], fill=240, width=max(1, lw - 1))
        d.arc([cx - 0.92 * rx, gy - 0.60 * ry, cx + 0.92 * rx, gy - 0.12 * ry], 12, 168, 225, max(1, lw - 1))
        d.arc([cx - 0.92 * rx, gy + 0.12 * ry, cx + 0.92 * rx, gy + 0.60 * ry], 192, 348, 225, max(1, lw - 1))
        _center_text(d, cx, size * 0.605, "NO. 02 — BON TEE", f_sub, 255)
        _center_text(d, cx, size * 0.680, "PERMANENT COLLECTION  024", f_mic, 240)
        r_mask = np.asarray(img_r, dtype=np.float32) / 255.0
        wash = 0.16 * _fbm_noise(size, 21, ((5, 1.0), (11, 0.6), (22, 0.3)))

    elif key == "race_club":
        img_r = Image.new("L", (size, size), 0)
        d = ImageDraw.Draw(img_r)
        cx, x0, x1, lw = size * 0.50, int(size * 0.355), int(size * 0.645), max(2, int(size * 0.0024))
        f_mic = _load_font(("arialbd.ttf", "bahnschrift.ttf", "arial.ttf"), int(size * 0.0135))
        f_club = _load_font(("impact.ttf", "ARIALNB.TTF", "arialbd.ttf"), int(size * 0.050))
        f_num = _load_font(("impact.ttf", "ARIALNB.TTF", "arialbd.ttf"), int(size * 0.100))
        d.line([(x0, int(size * 0.255)), (x1, int(size * 0.255))], fill=225, width=lw)
        _center_text(d, cx, size * 0.240, "ARCHIVAL DIVISION // SERIES 01", f_mic, 225)
        _center_text(d, cx, size * 0.328, "RACE CLUB", f_club, 255, stroke=1)
        _center_text(d, cx, size * 0.485, "01", f_num, 255, stroke=1)
        d.line([(x0, int(size * 0.605)), (x1, int(size * 0.605))], fill=225, width=lw)
        _center_text(d, cx, size * 0.625, "GARMENT DYED HEAVYWEIGHT JERSEY", f_mic, 215)
        r_mask = np.maximum(np.asarray(img_r, dtype=np.float32) / 255.0, 0.92 * _tilted_ellipse(uu, vv, 0.50, 0.485, 0.145, 0.046, 14.0, 0.0036))
        g_mask = _tilted_ellipse(uu, vv, 0.50, 0.485, 0.155, 0.052, -15.0, 0.0052).astype(np.float32)
        wash = 0.88 * _smoothstep(0.28, 0.82, _fbm_noise(size, 37, ((5, 1.0), (10, 0.85), (20, 0.55), (40, 0.28))))

    elif key == "archive":
        img_r, img_g = Image.new("L", (size, size), 0), Image.new("L", (size, size), 0)
        dr, dg = ImageDraw.Draw(img_r), ImageDraw.Draw(img_g)
        lx, bw = size * 0.600, size * 0.048
        dg.rectangle([lx - bw * 0.6, size * 0.264, lx + bw * 0.6, size * 0.273], fill=250)
        _center_text(dr, lx, size * 0.298, "ARCHIVE", _load_font(("impact.ttf", "ARIALNB.TTF", "arialbd.ttf"), int(size * 0.027)), 255)
        _center_text(dr, lx, size * 0.326, "EDITION 03", _load_font(("arialbd.ttf", "bahnschrift.ttf", "arial.ttf"), int(size * 0.0125)), 240)
        r_mask, g_mask = np.asarray(img_r, dtype=np.float32) / 255.0, np.asarray(img_g, dtype=np.float32) / 255.0
        wash = 0.58 * _smoothstep(0.25, 0.85, _fbm_noise(size, 53, ((4, 1.0), (9, 0.7), (18, 0.45), (36, 0.2))))

    elif key == "breton_stripe":
        is_t, cuff_d = _band(uu, 0.245, 0.755, 0.006), np.minimum(uu, 1.0 - uu)
        r_mask = np.maximum(_band(cuff_d, 0.018, 0.052, 0.004) * (1.0 - is_t), np.maximum.reduce([_band(vv, y0, y0 + 0.05, 0.004) * is_t for y0 in (0.24, 0.34, 0.44, 0.54, 0.64)]))
        g_mask = np.maximum(_band(cuff_d, 0.062, 0.078, 0.003) * (1.0 - is_t), np.maximum(_band(vv, 0.215, 0.228, 0.003), _band(vv, 0.705, 0.718, 0.003)) * is_t)
        wash = 0.18 * _fbm_noise(size, 71, ((6, 1.0), (14, 0.5)))

    elif key == "colorblock":
        is_t, cuff_d = _band(uu, 0.245, 0.755, 0.006), np.minimum(uu, 1.0 - uu)
        r_mask = np.maximum(1.0 - is_t, (1.0 - _smoothstep(0.275, 0.288, vv)) * is_t)
        g_mask = np.maximum(_band(vv, 0.288, 0.312, 0.004) * is_t, _band(cuff_d, 0.014, 0.045, 0.004) * (1.0 - is_t))
        wash = 0.16 * _fbm_noise(size, 89, ((5, 1.0), (12, 0.5)))
    else:
        raise ValueError(f"Unknown pattern key: {key!r}")

    return np.stack([
        np.clip(r_mask * 255.0 + 0.5, 0, 255),
        np.clip(g_mask * 255.0 + 0.5, 0, 255),
        np.clip(weave * 255.0 + 0.5, 0, 255),
        np.clip(wash * 255.0 + 0.5, 0, 255),
    ], axis=-1).astype(np.uint8)


def create_pattern_textures(ctx: moderngl.Context, size: int = 1024) -> dict[str, moderngl.Texture]:
    textures = {}
    max_aniso = float(getattr(ctx, "max_anisotropy", 1.0))
    for key in ("atelier", "race_club", "archive", "breton_stripe", "colorblock"):
        tex = ctx.texture((size, size), 4, np.ascontiguousarray(_build_pattern_mask(key, size=size)).tobytes())
        tex.repeat_x = tex.repeat_y = False
        tex.build_mipmaps()
        tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        if max_aniso > 1.0 and hasattr(tex, "anisotropy"):
            tex.anisotropy = min(8.0, max_aniso)
        textures[key] = tex
    return textures
