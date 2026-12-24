"""
Generates the wallpaper masters procedurally: masters/<id>.png at 1440x3200, plus the matching
entries in catalog.source.json. Run `npm run build` afterwards to encode the webp tiers.

    pip install -r tools/requirements.txt
    python tools/generate.py              # everything
    python tools/generate.py fluid        # one category, or a list of ids
    python tools/generate.py --catalog    # only rewrite catalog.source.json, render nothing

Every wallpaper is a RECIPE below, seeded from its id: a given id always produces the same
pixels, so re-running never silently changes a wallpaper someone already applied.

What keeps generated art from looking generated:
  1. Colour is blended in Oklab, never sRGB, so a midpoint between two saturated colours stays
     saturated instead of dipping through grey.
  2. Every result is TPDF dithered before 8-bit quantisation; a 3200 px ramp has far fewer than
     3200 steps and bands without it, worst on the dark end.
  3. Smooth fields are built small and upscaled bicubically; line work, dots and type are drawn at
     full resolution with analytic anti-aliasing so edges stay crisp at 1440 px.
"""

from __future__ import annotations

import importlib
import json
import sys
import zlib
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
MASTERS = ROOT / "masters"
FONTS = Path(__file__).resolve().parent / "fonts"
W, H = 1440, 3200
TODAY = date.today().isoformat()
F32 = np.float32


# --------------------------------------------------------------------------------------------
# Colour: sRGB <-> linear <-> Oklab
# --------------------------------------------------------------------------------------------

def srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                 [0.2119034982, 0.6806995451, 0.1073969566],
                 [0.0883024619, 0.2817188376, 0.6299787005]])
_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                 [1.9779984951, -2.4285922050, 0.4505937099],
                 [0.0259040371, 0.7827717662, -0.8086757660]])
_LMS_INV, _LAB_INV = np.linalg.inv(_LMS), np.linalg.inv(_LAB)


def linear_to_oklab(rgb):
    return np.cbrt(np.maximum(rgb @ _LMS.T, 0.0)) @ _LAB.T


def oklab_to_linear(lab):
    return ((lab @ _LAB_INV.T) ** 3) @ _LMS_INV.T


def lin(hex_value: str) -> np.ndarray:
    """Hex -> linear-light RGB."""
    v = hex_value.lstrip("#")
    return srgb_to_linear(np.array([int(v[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]))


def lab(hex_value: str) -> np.ndarray:
    return linear_to_oklab(lin(hex_value))


def ramp(t: np.ndarray, stops: list[str], positions: list[float] | None = None) -> np.ndarray:
    """Maps t in [0,1] through colour stops, blended in Oklab. Returns linear RGB."""
    labs = np.array([lab(c) for c in stops])
    pos = np.linspace(0, 1, len(stops)) if positions is None else np.array(positions)
    t = np.clip(t, 0, 1)
    out = np.stack([np.interp(t, pos, labs[:, k]) for k in range(3)], axis=-1)
    return np.clip(oklab_to_linear(out), 0, None).astype(F32)


def mix(a, b, t):
    t = np.asarray(t, dtype=F32)
    if t.ndim == 2:
        t = t[..., None]
    return a + (b - a) * t


# --------------------------------------------------------------------------------------------
# Fields
# --------------------------------------------------------------------------------------------

def grid(h=H, w=W):
    """Pixel-centre coordinates, y and x, in units of the image width (so circles stay round)."""
    y = (np.arange(h, dtype=F32) + 0.5) / w
    x = (np.arange(w, dtype=F32) + 0.5) / w
    return np.meshgrid(y, x, indexing="ij")


def upscale(a: np.ndarray, h=H, w=W) -> np.ndarray:
    return np.asarray(Image.fromarray(a.astype(F32), mode="F").resize((w, h), Image.BICUBIC))


def value_noise(h, w, cells_x, rng, cells_y=None):
    cells_y = cells_y or max(1, round(cells_x * h / w))
    g = rng.random((cells_y + 3, cells_x + 3)).astype(F32)
    img = Image.fromarray(g, mode="F").resize((w, h), Image.BICUBIC, box=(1, 1, cells_x + 1, cells_y + 1))
    return np.asarray(img)


def fbm(h, w, rng, base=3, octaves=5, gain=0.5):
    total = np.zeros((h, w), F32)
    amp, norm = 1.0, 0.0
    for o in range(octaves):
        total += amp * value_noise(h, w, int(base * 2 ** o), rng)
        norm += amp
        amp *= gain
    return total / norm


def warped(h, w, rng, base=2, strength=0.35, octaves=5, passes=2):
    """Domain-warped fbm: the flowing, folded look of silk or liquid."""
    f = fbm(h, w, rng, base, octaves)
    yy, xx = np.mgrid[0:h, 0:w].astype(F32)
    for _ in range(passes):
        qx, qy = fbm(h, w, rng, base, min(octaves, 3)), fbm(h, w, rng, base, min(octaves, 3))
        f = ndimage.map_coordinates(f, [yy + (qy - 0.5) * strength * h, xx + (qx - 0.5) * strength * w],
                                    order=1, mode="mirror")
    lo, hi = np.percentile(f, [1, 99])
    return np.clip((f - lo) / (hi - lo), 0, 1).astype(F32)


def vignette(strength=0.5, cy=0.5):
    y, x = grid()
    d = np.sqrt((x - 0.5) ** 2 + ((y - cy * H / W) * W / H * 1.15) ** 2)
    return (1 - strength * np.clip(d / 0.75, 0, 1) ** 2).astype(F32)


def glow(cx, cy, radius, falloff=2.0):
    """Soft radial light; cx, cy as fractions of width and height."""
    y, x = grid()
    d = np.sqrt((x - cx) ** 2 + (y - cy * H / W) ** 2) / radius
    return np.exp(-d ** falloff).astype(F32)


def solid(color: str):
    return np.broadcast_to(lin(color).astype(F32), (H, W, 3)).copy()


# --------------------------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------------------------

def finish(linear: np.ndarray, grain: float, rng) -> Image.Image:
    srgb = linear_to_srgb(linear.astype(np.float64))
    if grain > 0:
        srgb = srgb + rng.normal(0.0, grain / 255.0, size=srgb.shape[:2])[..., None]
    lsb = 1.0 / 255.0
    srgb = srgb + (rng.random(srgb.shape) - rng.random(srgb.shape)) * lsb
    return Image.fromarray(np.round(np.clip(srgb, 0, 1) * 255).astype(np.uint8), mode="RGB")


def over(base: np.ndarray, color, alpha: np.ndarray) -> np.ndarray:
    c = lin(color).astype(F32) if isinstance(color, str) else color
    return base * (1 - alpha[..., None]) + c * alpha[..., None]


def bloom(img: np.ndarray, threshold=0.6, radius=40, amount=0.6) -> np.ndarray:
    bright = np.clip(img - threshold, 0, None)
    small = np.stack([ndimage.gaussian_filter(bright[::4, ::4, k], radius / 4) for k in range(3)], -1)
    return img + amount * np.stack([upscale(small[..., k]) for k in range(3)], -1)


# --------------------------------------------------------------------------------------------
# Styles
# --------------------------------------------------------------------------------------------

PAPER = {"black": ("#0B0B0C", "#F4F3F0", "#E3241B"),
         "white": ("#F3F1EC", "#0F0F10", "#D7261E"),
         "red": ("#D7261E", "#FFFFFF", "#120D0C")}


def font(name: str, size: int):
    return ImageFont.truetype(str(FONTS / name), size)


def text_mask(lines, font_name, max_w, max_h, leading=0.98, scale=1.0):
    """Lays out centred lines as large as fits max_w x max_h. Returns (mask, line boxes)."""
    size = 900
    while size > 40:
        f = font(font_name, int(size * scale))
        boxes = [f.getbbox(t) for t in lines]
        lw = max(b[2] - b[0] for b in boxes)
        lh = int(f.size * leading)
        total = lh * len(lines)
        if lw <= max_w and total <= max_h:
            break
        size -= 10
    mask = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(mask)
    top = (H - total) // 2
    rows = []
    for i, (t, b) in enumerate(zip(lines, boxes)):
        x = (W - (b[2] - b[0])) // 2 - b[0]
        y = top + i * lh + (lh - f.size) // 2
        rows.append((x, y, t))
    return f, rows, top, total


def style_motivation(r, rng):
    bg, ink, accent = PAPER[r.p["paper"]]
    lines, hot = r.p["lines"], set(r.p.get("accent", []))
    if r.p["paper"] == "red":
        img = ramp(1 - glow(0.5, 0.48, 0.9, 2.2), ["#E53A2C", "#C61B15", "#8E100C"], [0, 0.6, 1])
    else:
        img = solid(bg) * vignette(0.35 if r.p["paper"] == "black" else 0.12)[..., None]
    face = r.p.get("font", "Anton-Regular.ttf")
    f, rows, top, total = text_mask([t.upper() if face != "InstrumentSerif-Italic.ttf" else t for t in lines], face,
                                    int(W * r.p.get("width", 0.8)), int(H * 0.42))
    for i, (x, y, t) in enumerate(rows):
        m = Image.new("L", (W, H), 0)
        ImageDraw.Draw(m).text((x, y), t, font=f, fill=255)
        img = over(img, accent if i in hot else ink, np.asarray(m, F32) / 255)
    if r.p.get("rule", True):
        y0 = top + total + int(H * 0.035)
        rule = np.zeros((H, W), F32)
        rule[y0:y0 + 10, W // 2 - 70:W // 2 + 70] = 1
        img = over(img, accent, rule)
    return finish(img, r.p.get("grain", 3.0), rng)


def style_dot_type(r, rng):
    """Type set in round LEDs, the DotX look: text rasterised to a coarse grid, one dot per cell."""
    bg, ink, accent = PAPER[r.p["paper"]]
    pitch = r.p.get("pitch", 22)
    cols, rows_n = W // pitch, H // pitch
    small = Image.new("L", (cols * 8, rows_n * 8), 0)
    lines, hot = [t.upper() for t in r.p["lines"]], set(r.p.get("accent", []))
    f, rows, top, total = text_mask(lines, "ArchivoBlack-Regular.ttf", int(W * 0.84), int(H * 0.36))
    img = solid(bg) * vignette(0.3 if r.p["paper"] == "black" else 0.1)[..., None]
    for i, (x, y, t) in enumerate(rows):
        m = Image.new("L", (W, H), 0)
        ImageDraw.Draw(m).text((x, y), t, font=f, fill=255)
        cells = np.asarray(m.resize((cols, rows_n), Image.BOX), F32) / 255
        img = over(img, accent if i in hot else ink, dots(cells, pitch, 0.44))
    if r.p.get("field", True):
        faint = (np.ones((rows_n, cols), F32) * 0.16)
        img = over(img, ink, dots(faint, pitch, 0.3) * 0.08)
    return finish(img, 2.0, rng)


def dots(values: np.ndarray, pitch: int, rmax: float) -> np.ndarray:
    """Coverage of anti-aliased dots on a pitch grid; radius per cell = rmax * pitch * value."""
    rows_n, cols = values.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(F32)
    ox, oy = (W - cols * pitch) / 2, (H - rows_n * pitch) / 2
    cy = np.clip(((yy - oy) // pitch).astype(int), 0, rows_n - 1)
    cx = np.clip(((xx - ox) // pitch).astype(int), 0, cols - 1)
    lx, ly = xx - ox - (cx + 0.5) * pitch, yy - oy - (cy + 0.5) * pitch
    radius = values[cy, cx] * rmax * pitch
    return np.clip(radius - np.sqrt(lx ** 2 + ly ** 2) + 0.5, 0, 1).astype(F32)


def style_dot_field(r, rng):
    """Halftone dots whose size follows a field: a sun, a wave, a fade, the brand X."""
    pitch = r.p.get("pitch", 24)
    cols, rows_n = W // pitch, H // pitch
    v = np.zeros((rows_n, cols), F32)
    yy, xx = np.mgrid[0:rows_n, 0:cols].astype(F32)
    u, t = (xx + 0.5) / cols, (yy + 0.5) / rows_n
    kind = r.p["kind"]
    if kind == "sun":
        d = np.sqrt((u - 0.5) ** 2 + ((t - 0.52) * rows_n / cols) ** 2)
        v = np.clip(1.15 - d / 0.42, 0, 1) ** 0.8
    elif kind == "fade":
        v = np.clip((t - 0.25) / 0.75, 0, 1) ** 1.3
    elif kind == "wave":
        c = 0.55 + 0.08 * np.sin(u * 6.3 + 0.8) + 0.04 * np.sin(u * 15)
        v = np.clip(1 - np.abs(t - c) / 0.16, 0, 1) ** 0.7 + np.clip((t - c) / 0.4, 0, 1) * 0.5
    elif kind == "x":
        k = rows_n / cols
        a, b = np.abs((t - 0.5) * k - (u - 0.5)), np.abs((t - 0.5) * k + (u - 0.5))
        arm = np.clip(1 - np.minimum(a, b) / 0.1, 0, 1) ** 0.6 * (np.abs(u - 0.5) < 0.36)
        core = np.clip(1 - np.sqrt((u - 0.5) ** 2 + ((t - 0.5) * k) ** 2) / 0.09, 0, 1)
        v = np.maximum(arm, core)
    elif kind == "noise":
        v = fbm(rows_n, cols, rng, 3, 4) ** 2.2 * 1.6
    elif kind == "rings":
        d = np.sqrt((u - 0.5) ** 2 + ((t - 0.5) * rows_n / cols) ** 2)
        v = (0.5 + 0.5 * np.cos(d * 38)) * np.clip(1 - d / 0.9, 0, 1)
    v = np.clip(v, 0, 1)
    bg, ink, accent = r.p["colors"]
    img = solid(bg) * vignette(0.25)[..., None]
    base = dots(np.maximum(v, r.p.get("floor", 0.12)), pitch, 0.46)
    img = over(img, ink, base)
    if r.p.get("hot", 0) > 0:
        img = over(img, accent, dots(np.where(v > r.p["hot"], v, 0), pitch, 0.46))
    if r.p.get("bloom"):
        img = bloom(img, 0.35, 30, 0.35)
    return finish(img, 1.5, rng)


def style_fluid(r, rng):
    """Liquid silk: a domain-warped field coloured through a ramp and lit from its own normals."""
    hs, ws = H // 2, W // 2
    m = 80  # render past the edges and crop: the warp folds the border back on itself
    big = warped(hs + 2 * m, ws + 2 * m, rng, r.p.get("base", 1), r.p.get("warp", 0.45), octaves=3)
    f = ndimage.gaussian_filter(upscale(big[m:-m, m:-m]), 6)
    gy, gx = np.gradient(f)
    k = r.p.get("relief", 900.0)
    n = np.stack([-gx * k, -gy * k, np.ones_like(f)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    light = np.array([-0.45, -0.55, 0.7], F32)
    light /= np.linalg.norm(light)
    diffuse = np.clip(n @ light, 0, 1)
    half = light + np.array([0, 0, 1], F32)
    half /= np.linalg.norm(half)
    spec = np.clip(n @ half, 0, 1) ** r.p.get("shine", 60)
    base = ramp(f, r.p["stops"])
    img = base * (0.35 + 0.85 * diffuse)[..., None] + spec[..., None] * lin(r.p.get("spec", "#FFFFFF")) * r.p.get("gloss", 0.7)
    img *= vignette(r.p.get("vignette", 0.35))[..., None]
    return finish(img, 2.5, rng)


def style_mesh(r, rng):
    """Mesh gradient: Gaussian colour points blended in Oklab over a gently warped plane."""
    hs, ws = H // 8, W // 8
    yy, xx = np.mgrid[0:hs, 0:ws].astype(F32)
    u, t = xx / ws, yy / hs * (H / W)
    wq = fbm(hs, ws, rng, 2, 3)
    u, t = u + (wq - 0.5) * 0.35, t + (fbm(hs, ws, rng, 2, 3) - 0.5) * 0.6
    acc, total = np.zeros((hs, ws, 3), F32), np.zeros((hs, ws), F32)
    for (px, py, color, size) in r.p["points"]:
        wgt = np.exp(-((u - px) ** 2 + (t - py * H / W) ** 2) / (2 * size ** 2)) + 1e-6
        acc += wgt[..., None] * lab(color).astype(F32)
        total += wgt
    field_lab = acc / total[..., None]
    img = np.stack([upscale(field_lab[..., k]) for k in range(3)], -1)
    img = np.clip(oklab_to_linear(img.astype(np.float64)), 0, None).astype(F32)
    return finish(img * vignette(r.p.get("vignette", 0.15))[..., None], r.p.get("grain", 5.0), rng)


def style_gradient(r, rng):
    """Premium gradient: multi-stop along an angle, a soft light pool, fine grain."""
    y, x = grid()
    a = np.deg2rad(r.p.get("angle", 90))
    t = (x - 0.5) * np.cos(a) + (y - H / W / 2) * np.sin(a)
    t = (t - t.min()) / (t.max() - t.min())
    img = ramp(t ** r.p.get("gamma", 1.0), r.p["stops"])
    if "light" in r.p:
        cx, cy, rad, col, amt = r.p["light"]
        img = img + glow(cx, cy, rad)[..., None] * lin(col) * amt
    return finish(img, r.p.get("grain", 4.0), rng)


def style_aurora(r, rng):
    hs, ws = H // 2, W // 2
    yy, xx = np.mgrid[0:hs, 0:ws].astype(F32)
    u, t = xx / ws, yy / hs
    img = ramp(t, r.p["sky"], [0, 0.55, 1])
    img = np.stack([img[..., k] for k in range(3)], -1)
    streak = value_noise(hs, ws, 120, rng, cells_y=2) * 0.55 + value_noise(hs, ws, 40, rng, cells_y=2) * 0.45
    for i, (y0, amp, height, stops, gain) in enumerate(r.p["curtains"]):
        wave = fbm(1, ws, rng, 2, 4)[0]
        c = y0 + amp * (np.sin(u[0] * (5 + i * 2) + i * 1.7) * 0.6 + (wave - 0.5) * 1.6)
        d = c[None, :] - t
        up = np.where(d > 0, np.exp(-d / height), np.exp(-(d / 0.012) ** 2))
        inten = up * (0.35 + 0.9 * streak ** 2) * gain
        col = ramp(np.clip(d / (height * 3), 0, 1), stops)
        img = img + col * inten[..., None]
    img = np.stack([upscale(img[..., k]) for k in range(3)], -1)
    img = add_stars(img, rng, r.p.get("stars", 900), top=0.75)
    if r.p.get("ridge"):
        ridge = 0.86 + 0.05 * (fbm(1, W, rng, 3, 6)[0] - 0.5) * 2
        yfull = np.arange(H, dtype=F32)[:, None] / H
        mask = np.clip((yfull - ridge[None, :]) * H / 1.5, 0, 1)
        img = over(img, r.p["ridge"], mask)
    return finish(img, 2.0, rng)


def add_stars(img, rng, count, top=1.0):
    ys = (rng.random(count) ** 1.6 * top * H).astype(int)
    xs = (rng.random(count) * W).astype(int)
    lum = rng.random(count) ** 3 * 0.9 + 0.05
    star = np.zeros((H, W), F32)
    np.add.at(star, (ys, xs), lum)
    star = ndimage.gaussian_filter(star, 0.9) * 7
    return img + star[..., None] * np.array([0.95, 0.97, 1.0], F32)


def style_orbs(r, rng):
    """Spheres traced analytically: key light, Fresnel rim, studio reflections, contact shadows."""
    y, x = grid()
    aspect = H / W
    u, v = (x - 0.5) * 2, (aspect / 2 - y) * 2
    d = np.stack([u, v, -np.full_like(u, 2.8)], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    img = ramp(np.clip(y / aspect, 0, 1), r.p["backdrop"])
    depth = np.full((H, W), np.inf, F32)
    key = np.array(r.p.get("key", [-0.5, 0.65, 0.6]), F32)
    key /= np.linalg.norm(key)
    for (cx, cy, cz, rad, color, material) in r.p["spheres"]:
        c = np.array([cx, cy, cz], F32)
        sx, sy = cx / -cz * 2.8 / 2 + 0.5, aspect / 2 - (cy - rad * 0.95) / -cz * 2.8 / 2
        shadow = np.exp(-(((x - sx) / (rad * 0.9 / -cz * 1.4)) ** 2 + ((y - sy) / (rad * 0.18 / -cz * 1.4)) ** 2))
        img = img * (1 - 0.55 * shadow * (depth == np.inf))[..., None]
        b = d @ c
        disc = b ** 2 - (c @ c - rad ** 2)
        hit = disc > 0
        tt = np.where(hit, b - np.sqrt(np.maximum(disc, 0)), np.inf)
        front = hit & (tt < depth)
        p = d * tt[..., None]
        n = (p - c) / rad
        n = np.where(front[..., None], n, 0)
        view = -d
        ndl = np.clip(n @ key, 0, 1)
        ndv = np.clip(np.sum(n * view, -1), 0, 1)
        fres = (1 - ndv) ** 4
        refl = d - 2 * np.sum(d * n, -1)[..., None] * n
        albedo = lin(color).astype(F32)
        if material == "chrome":
            env = ramp(np.clip(refl[..., 1] * 0.5 + 0.5, 0, 1), r.p.get("env", ["#050505", "#2A2A2E", "#DADADF"]))
            box = np.exp(-(((refl[..., 0] + 0.45) / 0.22) ** 2 + ((refl[..., 1] - 0.55) / 0.16) ** 2)) * 3
            shade = env * albedo + box[..., None]
        else:
            half = key + np.array([0, 0, 1], F32)
            half /= np.linalg.norm(half)
            gloss = 120 if material == "gloss" else 18
            spec = np.clip(n @ half, 0, 1) ** gloss * (1.1 if material == "gloss" else 0.15)
            amb = 0.18 + 0.12 * (n[..., 1] * 0.5 + 0.5)
            shade = albedo * (amb + 0.95 * ndl)[..., None] + spec[..., None] + fres[..., None] * lin(r.p.get("rim", "#FFFFFF")) * 0.35
        aa = np.clip(np.sqrt(np.maximum(disc, 0)) * W * 0.5, 0, 1)
        alpha = np.where(front, aa, 0).astype(F32)
        img = img * (1 - alpha[..., None]) + shade * alpha[..., None]
        depth = np.where(front, tt, depth)
    img = bloom(img, 0.9, 24, 0.25)
    return finish(img * vignette(0.25)[..., None], 2.5, rng)


def style_lines(r, rng):
    """Topographic contours of a smooth field, anti-aliased by the field's own gradient."""
    f = upscale(fbm(H // 8, W // 8, rng, r.p.get("base", 2), 3))
    if r.p.get("radial"):
        y, x = grid()
        f = f * 0.45 + np.sqrt((x - 0.5) ** 2 + (y - H / W * 0.55) ** 2) * 1.1
    levels = r.p.get("levels", 34)
    v = f * levels
    gy, gx = np.gradient(v)
    g = np.sqrt(gx ** 2 + gy ** 2) + 1e-6
    frac = v - np.floor(v)
    dist = np.minimum(frac, 1 - frac) / g
    width = r.p.get("width", 2.2)
    line = np.clip(width - dist, 0, 1)
    bg, ink, accent = r.p["colors"]
    img = solid(bg) * vignette(r.p.get("vignette", 0.25))[..., None]
    band = np.floor(v) % levels
    hot = np.isin(band, r.p.get("hot", []))
    img = over(img, ink, line * (~hot) * r.p.get("ink_alpha", 0.85))
    img = over(img, accent, line * hot)
    return finish(img, 2.0, rng)


def style_geometric(r, rng):
    """Flat Bauhaus composition drawn at 2x and downsampled for clean edges."""
    s = 2
    bg = r.p["bg"]
    im = Image.new("RGB", (W * s, H * s), bg)
    d = ImageDraw.Draw(im)
    for shape in r.p["shapes"]:
        kind, color, *g = shape
        g = [int(v * W * s) if isinstance(v, float) and abs(v) <= 3 else v for v in g]
        if kind == "circle":
            cx, cy, rad = g
            d.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=color)
        elif kind == "ring":
            cx, cy, rad, wd = g
            d.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=color, width=wd)
        elif kind == "half":
            cx, cy, rad, start = g
            d.pieslice([cx - rad, cy - rad, cx + rad, cy + rad], start, start + 180, fill=color)
        elif kind == "rect":
            x0, y0, x1, y1 = g
            d.rectangle([x0, y0, x1, y1], fill=color)
        elif kind == "arc":
            cx, cy, rad, wd, a0, a1 = g
            d.arc([cx - rad, cy - rad, cx + rad, cy + rad], a0, a1, fill=color, width=wd)
    small = im.resize((W, H), Image.LANCZOS)
    arr = srgb_to_linear(np.asarray(small, np.float64) / 255).astype(F32)
    return finish(arr * vignette(0.12)[..., None], 3.0, rng)


def style_space(r, rng):
    img = ramp(np.linspace(0, 1, H)[:, None].repeat(W, 1), r.p["sky"])
    neb = np.clip(upscale(warped(H // 8, W // 8, rng, 2, 0.5)), 0, 1)
    img = img + ramp(neb, r.p["nebula"]) * (neb ** 2.2)[..., None] * r.p.get("neb_gain", 0.5)
    img = add_stars(img, rng, r.p.get("stars", 2200))
    y, x = grid()
    cx, cy, rad = r.p["planet"]
    cy *= H / W
    dx, dy = (x - cx) / rad, (y - cy) / rad
    rr = dx ** 2 + dy ** 2
    inside = rr < 1
    nz = np.sqrt(np.clip(1 - rr, 0, 1))
    lat = np.arcsin(np.clip(-dy, -1, 1))
    turb = upscale(fbm(H // 8, W // 8, rng, 4, 4))
    bands = 0.5 + 0.5 * np.sin(lat * r.p.get("bands", 9) + turb * 2.2) * (0.7 + 0.3 * turb)
    surf = ramp(bands, r.p["surface"])
    light = np.array(r.p.get("light", [0.85, 0.35, 0.3]), F32)
    light /= np.linalg.norm(light)
    ndl = np.clip(dx * light[0] - dy * light[1] + nz * light[2], 0, 1)
    shade = surf * (0.008 + 0.9 * ndl ** 1.2)[..., None]
    edge = np.clip((1 - np.sqrt(rr)) * rad * W * 0.6, 0, 1)
    img = img * (1 - (inside * edge)[..., None]) + shade * (inside * edge)[..., None]
    atmo = np.exp(-np.clip(np.sqrt(rr) - 1, 0, None) / 0.045) * np.clip(ndl + 0.25, 0, 1) * (~inside)
    rim = np.exp(-((np.sqrt(rr) - 1) / 0.02) ** 2) * np.clip(ndl * 1.4, 0, 1)
    img = img + (atmo * 0.9 + rim)[..., None] * lin(r.p["atmosphere"])
    return finish(bloom(img, 0.8, 20, 0.2), 2.0, rng)


def style_amoled(r, rng):
    img = solid("#000000")
    y, x = grid()
    kind = r.p["kind"]
    accent = lin(r.p.get("accent", "#E3241B")).astype(F32)
    if kind == "eclipse":
        cx, cy, rad = 0.5, 0.42 * H / W, 0.27
        dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        corona = np.exp(-np.clip(dist - rad, 0, None) / 0.05) * (dist > rad)
        ring = np.exp(-((dist - rad) / 0.0035) ** 2)
        tilt = np.clip((x - cx) * 2 + 0.9, 0, 1.4)
        img = img + (corona * 0.45 * tilt + ring * 1.6 * tilt)[..., None] * accent
    elif kind == "horizon":
        line = np.exp(-((y - 0.7 * H / W) / 0.0018) ** 2) * np.exp(-((x - 0.5) / 0.32) ** 2)
        haze = np.exp(-np.abs(y - 0.7 * H / W) / 0.06) * np.exp(-((x - 0.5) / 0.45) ** 2) * 0.35
        img = img + (line * 1.4 + haze)[..., None] * accent
    elif kind == "orb":
        g = glow(0.5, 0.78, 0.09, 1.6)
        img = img + g[..., None] * accent * 1.5 + glow(0.5, 0.78, 0.35, 1.2)[..., None] * accent * 0.18
    elif kind == "line":
        core = np.exp(-((x - 0.5) / 0.0016) ** 2) * np.clip((y / (H / W) - 0.18) / 0.25, 0, 1) * np.clip((0.86 - y / (H / W)) / 0.2, 0, 1)
        img = img + (core * 1.4 + np.exp(-np.abs(x - 0.5) / 0.03) * 0.08)[..., None] * accent
    elif kind == "grid":
        pitch = 30
        rows_n, cols = H // pitch, W // pitch
        t = np.linspace(0, 1, rows_n)[:, None].repeat(cols, 1)
        vals = np.clip((t - 0.45) / 0.55, 0, 1) ** 1.8
        img = over(img, "#FFFFFF", dots(np.maximum(vals, 0.06) * 0.6, pitch, 0.4) * (0.15 + 0.7 * upscale(vals.astype(F32))))
    elif kind == "arcs":
        for i in range(r.p.get("count", 9)):
            rad = 0.18 + i * 0.065
            dist = np.sqrt((x - 0.5) ** 2 + (y - 1.02 * H / W) ** 2)
            a = np.exp(-((dist - rad * 2.2) / 0.0012) ** 2) * (0.25 + 0.75 * (i == r.p.get("hot", 4)))
            col = accent if i == r.p.get("hot", 4) else np.array([0.35, 0.35, 0.37], F32)
            img = img + a[..., None] * col
    elif kind == "dust":
        img = add_stars(img, rng, 1400)
        img = img + glow(0.5, 1.05, 0.55, 1.5)[..., None] * accent * 0.35
    return finish(img, 0.0, rng)


STYLES = {
    "motivation": style_motivation, "dot_type": style_dot_type, "dot_field": style_dot_field,
    "fluid": style_fluid, "mesh": style_mesh, "gradient": style_gradient, "aurora": style_aurora,
    "orbs": style_orbs, "lines": style_lines, "geometric": style_geometric, "space": style_space,
    "amoled": style_amoled,
}


# --------------------------------------------------------------------------------------------
# Recipes
# --------------------------------------------------------------------------------------------

@dataclass
class Recipe:
    id: str
    title: str
    categories: list[str]
    style: str
    p: dict
    keywords: list[str] = field(default_factory=list)
    top_pick: bool = False

    @property
    def seed(self) -> int:
        # The whole id, not a prefix: ids in one category share their first bytes.
        return zlib.crc32(self.id.encode())


def R(id, title, cats, style, keywords, top=False, **p):
    return Recipe(id, title, cats if isinstance(cats, list) else [cats], style, p, keywords, top)


RED, INK, BONE = "#E3241B", "#0B0B0C", "#F3F1EC"

RECIPES: list[Recipe] = [
    # -- Motivation: one line of resolve in the middle of the screen --------------------------
    R("mot_discipline_black", "Discipline", "motivation", "motivation", ["discipline", "focus", "black"], True,
      paper="black", lines=["Discipline", "over", "mood."], accent=[2]),
    R("mot_do_it_anyway_red", "Do It Anyway", "motivation", "motivation", ["action", "courage", "red"], True,
      paper="red", lines=["Do it", "anyway."], accent=[1]),
    R("mot_quiet_work_white", "Quiet Work", "motivation", "motivation", ["work", "hustle", "white"],
      paper="white", lines=["Quiet work.", "Loud", "results."], accent=[2]),
    R("mot_less_scroll_black", "Less Scroll", "motivation", "motivation", ["phone", "mindful", "detox", "black"], True,
      paper="black", lines=["Less scroll.", "More life."], accent=[1]),
    R("mot_one_more_red", "One More", "motivation", "motivation", ["gym", "fitness", "grind", "red"],
      paper="red", lines=["One", "more", "rep."], accent=[2]),
    R("mot_small_steps_white", "Small Steps", "motivation", "motivation", ["progress", "habit", "white"],
      paper="white", lines=["Small steps.", "Every", "day."], accent=[0]),
    R("mot_focus_black", "Focus", "motivation", "motivation", ["focus", "study", "minimal", "black"],
      paper="black", lines=["Focus."], accent=[0], width=0.72),
    R("mot_build_it_red", "Build It", "motivation", "motivation", ["build", "create", "founder", "red"],
      paper="red", lines=["Build the", "life you", "want."], accent=[2]),
    R("mot_no_zero_days_white", "No Zero Days", "motivation", "motivation", ["consistency", "habit", "white"],
      paper="white", lines=["No", "zero", "days."], accent=[1]),
    R("mot_stay_hungry_black", "Stay Hungry", "motivation", "motivation", ["ambition", "drive", "black"],
      paper="black", lines=["Stay", "hungry.", "Stay", "humble."], accent=[1]),
    R("mot_start_now_red", "Start Now", "motivation", "motivation", ["start", "procrastination", "red"],
      paper="red", lines=["Start", "now."], accent=[1], width=0.7),
    R("mot_progress_white", "Progress", "motivation", "motivation", ["progress", "perfection", "white"],
      paper="white", lines=["Progress", "over", "perfection."], accent=[0]),
    R("mot_make_it_happen_serif", "Make It Happen", "motivation", "motivation", ["elegant", "serif", "black"],
      paper="black", lines=["Make it", "happen."], accent=[1], font="InstrumentSerif-Italic.ttf", width=0.82, rule=False),
    R("mot_trust_process_serif", "Trust the Process", "motivation", "motivation", ["patience", "serif", "white"],
      paper="white", lines=["Trust the", "process."], accent=[1], font="InstrumentSerif-Italic.ttf", width=0.82, rule=False),
    R("mot_be_kind_serif", "Be Kind", "motivation", "motivation", ["kind", "calm", "serif", "red"],
      paper="red", lines=["Be kind", "to yourself."], accent=[0], font="InstrumentSerif-Italic.ttf", width=0.84, rule=False),
    R("mot_dot_keep_going", "Keep Going", ["motivation", "dot_matrix"], "dot_type", ["dots", "led", "black"], True,
      paper="black", lines=["Keep", "going."], accent=[1]),
    R("mot_dot_dream_big", "Dream Big", ["motivation", "dot_matrix"], "dot_type", ["dots", "led", "white"],
      paper="white", lines=["Dream", "big."], accent=[1]),
    R("mot_dot_no_limits", "No Limits", ["motivation", "dot_matrix"], "dot_type", ["dots", "led", "red"],
      paper="red", lines=["No", "limits."], accent=[1]),

    # -- AMOLED: true black with a single light -------------------------------------------------
    R("amoled_eclipse", "Eclipse", "amoled", "amoled", ["eclipse", "ring", "red", "black"], True, kind="eclipse"),
    R("amoled_eclipse_ice", "Ice Eclipse", "amoled", "amoled", ["eclipse", "blue", "black"], kind="eclipse", accent="#7DB8FF"),
    R("amoled_horizon", "Horizon", "amoled", "amoled", ["horizon", "line", "red"], kind="horizon"),
    R("amoled_horizon_gold", "Gold Horizon", "amoled", "amoled", ["horizon", "gold", "warm"], kind="horizon", accent="#F5B544"),
    R("amoled_ember_orb", "Ember", "amoled", "amoled", ["orb", "glow", "red"], kind="orb"),
    R("amoled_violet_orb", "Violet Orb", "amoled", "amoled", ["orb", "purple", "glow"], kind="orb", accent="#8B5CF6"),
    R("amoled_red_line", "Red Line", "amoled", "amoled", ["line", "minimal", "red"], kind="line"),
    R("amoled_dot_rise", "Dot Rise", ["amoled", "dot_matrix"], "amoled", ["dots", "grid", "white"], kind="grid"),
    R("amoled_arcs", "Arcs", "amoled", "amoled", ["arcs", "circles", "minimal"], kind="arcs"),
    R("amoled_stardust", "Stardust", "amoled", "amoled", ["stars", "space", "night"], kind="dust", accent="#5B3FD9"),

    # -- Fluid: liquid silk ------------------------------------------------------------------------
    R("fluid_crimson_silk", "Crimson Silk", "fluid", "fluid", ["silk", "red", "liquid", "dark"], True,
      stops=["#120303", "#5C0A08", "#C8160F", "#FF5A47"]),
    R("fluid_obsidian", "Obsidian", "fluid", "fluid", ["chrome", "black", "metal", "liquid"], True,
      stops=["#050506", "#18181B", "#3F3F46", "#A1A1AA"], shine=90, gloss=0.9),
    R("fluid_liquid_gold", "Liquid Gold", "fluid", "fluid", ["gold", "luxury", "warm"],
      stops=["#1A0F02", "#6B4205", "#D99A1E", "#FFE29A"], spec="#FFF3D1"),
    R("fluid_abyss", "Abyss", "fluid", "fluid", ["ocean", "blue", "deep"],
      stops=["#01060E", "#052A4A", "#0B6FA8", "#7DD3FC"]),
    R("fluid_amethyst", "Amethyst", "fluid", "fluid", ["purple", "violet", "silk"],
      stops=["#0A0414", "#2E1065", "#7C3AED", "#E9D5FF"]),
    R("fluid_pearl", "Pearl", "fluid", "fluid", ["white", "light", "pearl", "soft"],
      stops=["#C9C3BB", "#E8E3DC", "#F7F4EF", "#FFFFFF"], gloss=0.4, vignette=0.1, relief=180),
    R("fluid_rose_satin", "Rose Satin", "fluid", "fluid", ["pink", "rose", "satin"],
      stops=["#2A0A14", "#9D2B4E", "#F08CA8", "#FFE4EC"]),
    R("fluid_emerald", "Emerald", "fluid", "fluid", ["green", "emerald", "deep"],
      stops=["#020D08", "#064E3B", "#10B981", "#A7F3D0"]),
    R("fluid_holo", "Holo", "fluid", "fluid", ["iridescent", "holographic", "pastel"], True,
      stops=["#7DD3FC", "#C4B5FD", "#F9A8D4", "#FDE68A", "#86EFAC"], gloss=0.5, vignette=0.1),
    R("fluid_lava", "Lava", "fluid", "fluid", ["lava", "fire", "orange"],
      stops=["#0A0201", "#7C1D06", "#F05A12", "#FFC24A"], warp=0.5),

    # -- Mesh -------------------------------------------------------------------------------------
    R("mesh_sunset_bloom", "Sunset Bloom", "mesh", "mesh", ["sunset", "warm", "orange", "pink"], True,
      points=[(0.2, 0.15, "#FF6B35", 0.35), (0.85, 0.35, "#F72585", 0.4), (0.3, 0.7, "#7209B7", 0.45), (0.8, 0.95, "#3A0CA3", 0.4)]),
    R("mesh_nordic", "Nordic", "mesh", "mesh", ["cool", "blue", "calm"],
      points=[(0.1, 0.1, "#E0F2FE", 0.4), (0.9, 0.4, "#7DD3FC", 0.4), (0.2, 0.75, "#1E3A8A", 0.45), (0.85, 0.95, "#0F172A", 0.4)]),
    R("mesh_peach_fizz", "Peach Fizz", "mesh", "mesh", ["peach", "pastel", "light"],
      points=[(0.15, 0.2, "#FFD6A5", 0.4), (0.85, 0.3, "#FFADAD", 0.4), (0.3, 0.8, "#FDFFB6", 0.45), (0.9, 0.85, "#CAFFBF", 0.35)]),
    R("mesh_midnight_city", "Midnight City", "mesh", "mesh", ["night", "neon", "dark"], True,
      points=[(0.15, 0.1, "#0B1026", 0.45), (0.85, 0.45, "#4C1D95", 0.35), (0.25, 0.65, "#BE185D", 0.3), (0.7, 0.95, "#020617", 0.45)]),
    R("mesh_matcha", "Matcha", "mesh", "mesh", ["green", "fresh", "soft"],
      points=[(0.2, 0.15, "#F0FDF4", 0.4), (0.85, 0.4, "#BBF7D0", 0.4), (0.25, 0.8, "#4ADE80", 0.4), (0.8, 0.95, "#14532D", 0.4)]),
    R("mesh_red_alert", "Red Alert", "mesh", "mesh", ["red", "bold", "black"],
      points=[(0.5, 0.2, "#FF3B2F", 0.35), (0.1, 0.55, "#7A0A06", 0.4), (0.9, 0.7, "#1A0404", 0.4), (0.4, 1.0, "#000000", 0.45)]),
    R("mesh_lilac_dream", "Lilac Dream", "mesh", "mesh", ["lilac", "purple", "pastel"],
      points=[(0.2, 0.2, "#F5D0FE", 0.4), (0.8, 0.35, "#C4B5FD", 0.4), (0.3, 0.75, "#A5B4FC", 0.4), (0.85, 0.95, "#FBCFE8", 0.4)]),
    R("mesh_desert", "Desert", "mesh", "mesh", ["sand", "beige", "earth"],
      points=[(0.2, 0.15, "#FDF6E3", 0.4), (0.85, 0.4, "#E9C99A", 0.4), (0.2, 0.75, "#C2703D", 0.4), (0.8, 0.98, "#5B2A14", 0.4)]),
    R("mesh_tropic", "Tropic", "mesh", "mesh", ["teal", "tropical", "vivid"],
      points=[(0.15, 0.15, "#2DD4BF", 0.4), (0.85, 0.35, "#0EA5E9", 0.4), (0.25, 0.75, "#A3E635", 0.35), (0.8, 0.95, "#064E3B", 0.4)]),
    R("mesh_cherry_cola", "Cherry Cola", "mesh", "mesh", ["cherry", "wine", "dark"],
      points=[(0.8, 0.15, "#FB7185", 0.35), (0.2, 0.4, "#9F1239", 0.4), (0.7, 0.75, "#3F0A1A", 0.4), (0.3, 0.95, "#0C0306", 0.45)]),

    # -- Gradient -------------------------------------------------------------------------------
    R("grad_red_dusk", "Red Dusk", "gradient", "gradient", ["red", "black", "dark"], True,
      stops=["#000000", "#2A0503", "#B3160F", "#FF6A3D"], positions=None, gamma=1.6, light=(0.5, 1.1, 0.5, "#FF4D2E", 0.3)),
    R("grad_deep_space", "Deep Blue", "gradient", "gradient", ["blue", "navy", "dark"],
      stops=["#000308", "#06163A", "#1D4ED8", "#93C5FD"], gamma=1.5),
    R("grad_peachy_keen", "Peachy", "gradient", "gradient", ["peach", "light", "warm"],
      stops=["#FFF7ED", "#FED7AA", "#FB923C"], angle=70),
    R("grad_mono", "Mono", "gradient", "gradient", ["grey", "monochrome", "neutral"],
      stops=["#FAFAFA", "#A1A1AA", "#18181B"], angle=100),
    R("grad_violet_hour", "Violet Hour", "gradient", "gradient", ["purple", "pink", "evening"],
      stops=["#0B0418", "#3B0764", "#C026D3", "#FDBA74"], gamma=1.3, angle=80),
    R("grad_sea_glass", "Sea Glass", "gradient", "gradient", ["teal", "mint", "light"],
      stops=["#ECFEFF", "#99F6E4", "#0D9488"], angle=110),
    R("grad_citrus", "Citrus", "gradient", "gradient", ["yellow", "orange", "bright"],
      stops=["#FEF9C3", "#FACC15", "#EA580C"], angle=60),
    R("grad_blackout", "Blackout", "gradient", "gradient", ["black", "grey", "amoled"],
      stops=["#000000", "#000000", "#1C1C1F", "#3F3F46"], gamma=1.2),

    # -- Aurora -------------------------------------------------------------------------------------
    R("aurora_borealis", "Borealis", "aurora", "aurora", ["northern lights", "green", "night"], True,
      sky=["#010409", "#03101A", "#071B24"], ridge="#010203",
      curtains=[(0.5, 0.06, 0.16, ["#34D399", "#10B981", "#7C3AED"], 0.9), (0.42, 0.05, 0.12, ["#22D3EE", "#A78BFA", "#F472B6"], 0.5)]),
    R("aurora_violet", "Violet Veil", "aurora", "aurora", ["purple", "pink", "night"],
      sky=["#030108", "#0B0420", "#160A2E"], ridge="#020105",
      curtains=[(0.55, 0.07, 0.18, ["#C084FC", "#F472B6", "#60A5FA"], 0.9)]),
    R("aurora_crimson", "Crimson Sky", "aurora", "aurora", ["red", "aurora", "dark"],
      sky=["#050101", "#120303", "#1C0505"], ridge="#020000",
      curtains=[(0.5, 0.06, 0.15, ["#FF4D3D", "#E3241B", "#7C3AED"], 0.8), (0.6, 0.04, 0.1, ["#FB923C", "#E3241B", "#9F1239"], 0.4)]),
    R("aurora_arctic", "Arctic Night", "aurora", "aurora", ["blue", "cyan", "cold"],
      sky=["#00050A", "#02111F", "#05213A"], ridge="#00040A",
      curtains=[(0.48, 0.07, 0.17, ["#67E8F9", "#38BDF8", "#818CF8"], 0.85)]),
    R("aurora_dawn", "Polar Dawn", "aurora", "aurora", ["green", "gold", "dawn"],
      sky=["#020608", "#0A1A1C", "#2B2410"], ridge="#030405",
      curtains=[(0.52, 0.06, 0.15, ["#86EFAC", "#4ADE80", "#FACC15"], 0.85)]),

    # -- 3D orbs ------------------------------------------------------------------------------------
    R("orb_chrome_moon", "Chrome Moon", "3d", "orbs", ["chrome", "sphere", "metal", "black"], True,
      backdrop=["#08080A", "#121215", "#050506"], spheres=[(0, 0.15, -3.2, 0.62, "#FFFFFF", "chrome")]),
    R("orb_red_on_red", "Red on Red", "3d", "orbs", ["red", "sphere", "monochrome"], True,
      backdrop=["#C21A13", "#D7261E", "#9A120D"], spheres=[(0, 0.1, -3.2, 0.6, "#E3241B", "gloss")], rim="#FF8A7A"),
    R("orb_trio", "Trio", "3d", "orbs", ["spheres", "pastel", "playful"],
      backdrop=["#F4F1EC", "#ECE7E0", "#DCD5CB"],
      spheres=[(-0.32, 0.55, -3.4, 0.36, "#F4A6B8", "gloss"), (0.3, 0.05, -3.2, 0.42, "#9CC8F2", "gloss"), (-0.15, -0.55, -3.3, 0.33, "#F7D774", "gloss")]),
    R("orb_black_pearl", "Black Pearl", "3d", "orbs", ["black", "glossy", "minimal"],
      backdrop=["#1E1E22", "#141417", "#09090B"], spheres=[(0, 0.0, -3.2, 0.55, "#0A0A0B", "gloss")], rim="#9CA3AF"),
    R("orb_stack", "Stack", "3d", "orbs", ["stack", "balance", "sculpture"],
      backdrop=["#0C0C0E", "#16161A", "#08080A"],
      spheres=[(0, -0.7, -3.4, 0.42, "#2B2B30", "matte"), (0, -0.05, -3.4, 0.3, "#E3241B", "gloss"), (0, 0.42, -3.4, 0.2, "#FFFFFF", "chrome")]),
    R("orb_clay_sun", "Clay Sun", "3d", "orbs", ["clay", "terracotta", "warm"],
      backdrop=["#E9D8C4", "#DEC6AC", "#C7A889"], spheres=[(0, 0.2, -3.2, 0.55, "#D9663B", "matte")], key=[-0.6, 0.6, 0.55]),
    R("orb_gold_drop", "Gold Drop", "3d", "orbs", ["gold", "luxury", "sphere"],
      backdrop=["#0D0B07", "#17130C", "#070604"], spheres=[(0, 0.05, -3.2, 0.58, "#E8B74A", "chrome")],
      env=["#120D04", "#5C4316", "#FFE7A8"]),
    R("orb_ocean_pair", "Pair", "3d", "orbs", ["blue", "two", "calm"],
      backdrop=["#0B1A2B", "#10263D", "#06111D"],
      spheres=[(-0.25, 0.3, -3.3, 0.42, "#3B82F6", "gloss"), (0.3, -0.35, -3.3, 0.32, "#E0F2FE", "gloss")]),

    # -- Dot matrix -----------------------------------------------------------------------------
    R("dots_red_sun", "Red Sun", "dot_matrix", "dot_field", ["sun", "red", "halftone"], True,
      kind="sun", colors=[INK, "#2A2A2E", RED], hot=0.25, floor=0.1, bloom=True),
    R("dots_brand_x", "Dot X", "dot_matrix", "dot_field", ["x", "logo", "brand", "dotx"], True,
      kind="x", colors=[INK, "#26262A", RED], hot=0.6, floor=0.12),
    R("dots_fade_white", "Dot Fade", "dot_matrix", "dot_field", ["fade", "white", "minimal"],
      kind="fade", colors=[BONE, "#1A1A1C", RED], floor=0.06),
    R("dots_wave", "Dot Wave", "dot_matrix", "dot_field", ["wave", "red", "black"],
      kind="wave", colors=[INK, "#2C2C30", RED], hot=0.6, floor=0.08),
    R("dots_noise", "Static", "dot_matrix", "dot_field", ["noise", "texture", "white"],
      kind="noise", colors=[INK, "#E7E7EA", RED], floor=0.04),
    R("dots_rings", "Ripple", "dot_matrix", "dot_field", ["rings", "ripple", "red"],
      kind="rings", colors=["#D7261E", "#FFFFFF", "#120D0C"], floor=0.05),

    # -- Lines -----------------------------------------------------------------------------------------
    R("lines_topo_black", "Contour", "lines", "lines", ["topographic", "map", "black"], True,
      colors=[INK, "#8E8E96", RED], hot=[12], levels=30),
    R("lines_topo_bone", "Survey", "lines", "lines", ["topographic", "map", "light"],
      colors=[BONE, "#2B2B2E", RED], hot=[9], levels=26, vignette=0.08),
    R("lines_topo_red", "Terrain", "lines", "lines", ["topographic", "red"],
      colors=["#D7261E", "#FFFFFF", "#120D0C"], hot=[14], levels=28, ink_alpha=0.7),
    R("lines_orbit", "Orbit", "lines", "lines", ["circles", "orbit", "rings"],
      colors=[INK, "#7A7A82", RED], hot=[16], levels=40, radial=True),
    R("lines_dune", "Dune", "lines", "lines", ["sand", "dune", "warm"],
      colors=["#E9DCC6", "#8A6A48", "#C2410C"], hot=[11], levels=36, base=3, vignette=0.1),
    R("lines_midnight", "Isobar", "lines", "lines", ["blue", "map", "night"],
      colors=["#050B18", "#3B5B8C", "#F5B544"], hot=[10], levels=32),

    # -- Geometric --------------------------------------------------------------------------------
    R("geo_bauhaus_sun", "Bauhaus Sun", "geometric", "geometric", ["bauhaus", "circle", "red"], True,
      bg="#F1ECE2", shapes=[("rect", "#121212", 0.0, 1.2, 1.0, 2.23), ("circle", "#D7261E", 0.5, 1.2, 0.32),
                            ("half", "#F1ECE2", 0.5, 1.2, 0.32, 0)]),
    R("geo_red_monolith", "Monolith", "geometric", "geometric", ["minimal", "red", "black"],
      bg="#0D0D0E", shapes=[("rect", "#D7261E", 0.38, 0.55, 0.62, 1.7), ("circle", "#F1ECE2", 0.5, 0.4, 0.06)]),
    R("geo_quarter", "Quarters", "geometric", "geometric", ["shapes", "bauhaus", "pattern"],
      bg="#F1ECE2", shapes=[("half", "#121212", 0.0, 0.5, 0.5, 270), ("half", "#D7261E", 1.0, 1.1, 0.5, 90),
                            ("circle", "#E9B23C", 0.5, 1.7, 0.18), ("half", "#121212", 0.5, 2.22, 0.5, 180)]),
    R("geo_rings", "Rings", "geometric", "geometric", ["rings", "circles", "minimal"],
      bg="#0D0D0E", shapes=[("ring", "#2E2E33", 0.5, 1.1, 0.42, 18), ("ring", "#3F3F46", 0.5, 1.1, 0.3, 18),
                            ("ring", "#55555C", 0.5, 1.1, 0.18, 18),
                            ("arc", "#D7261E", 0.5, 1.1, 0.42, 36, 200, 320), ("circle", "#D7261E", 0.5, 1.1, 0.05)]),
    R("geo_split", "Split", "geometric", "geometric", ["split", "two tone", "red", "white"],
      bg="#D7261E", shapes=[("rect", "#F1ECE2", 0.0, 1.11, 1.0, 2.23), ("circle", "#121212", 0.5, 1.11, 0.16)]),
    R("geo_stairs", "Steps", "geometric", "geometric", ["steps", "blocks", "progress"],
      bg="#121212", shapes=[("rect", "#2A2A2E", 0.1, 1.5, 0.3, 1.9), ("rect", "#3F3F46", 0.3, 1.25, 0.5, 1.9),
                            ("rect", "#A1A1AA", 0.5, 1.0, 0.7, 1.9), ("rect", "#D7261E", 0.7, 0.75, 0.9, 1.9)]),

    # -- Space ---------------------------------------------------------------------------------------
    R("space_red_giant", "Red Giant", "space", "space", ["planet", "red", "space"], True,
      sky=["#010102", "#05030A", "#020104"], nebula=["#000000", "#3B0A0A", "#B3160F"], neb_gain=0.35,
      planet=(0.62, 0.68, 0.42), surface=["#2A0604", "#6E140C", "#C2412A", "#4A0D07"], atmosphere="#FF5A3C"),
    R("space_ice_world", "Ice World", "space", "space", ["planet", "blue", "cold"],
      sky=["#000104", "#020814", "#01030A"], nebula=["#000000", "#0B2447", "#3B82F6"],
      planet=(0.3, 0.72, 0.45), surface=["#0B2447", "#3E7CB1", "#CDE7F7", "#2B5C8A"], atmosphere="#7DD3FC", light=[0.7, 0.4, 0.6]),
    R("space_gas_giant", "Gas Giant", "space", "space", ["jupiter", "planet", "bands"],
      sky=["#010101", "#040306", "#020203"], nebula=["#000000", "#2A1B0E", "#7C4A1F"], neb_gain=0.25,
      planet=(0.5, 0.85, 0.62), surface=["#5B3A1E", "#C9A27A", "#F1DEC2", "#8C5A33"], atmosphere="#FFD8A8", bands=14),
    R("space_violet_moon", "Violet Moon", "space", "space", ["moon", "purple", "night"],
      sky=["#020106", "#0A0418", "#04020A"], nebula=["#000000", "#2E1065", "#C026D3"], neb_gain=0.55,
      planet=(0.5, 0.3, 0.26), surface=["#2E1065", "#6D28D9", "#C4B5FD", "#4C1D95"], atmosphere="#C084FC", light=[-0.5, 0.5, 0.7]),
]

CATEGORIES = [
    {"id": "motivation", "label": "Motivation",
     "keywords": ["quote", "quotes", "text", "words", "inspiration", "typography", "mindset"]},
    {"id": "amoled", "label": "AMOLED",
     "keywords": ["black", "oled", "dark", "battery", "minimal", "pure black"]},
    {"id": "fluid", "label": "Liquid",
     "keywords": ["fluid", "silk", "liquid", "flow", "satin", "abstract"]},
    {"id": "3d", "label": "3D",
     "keywords": ["3d", "sphere", "orb", "render", "object", "chrome"]},
    {"id": "dot_matrix", "label": "Dot Matrix",
     "keywords": ["dots", "grid", "matrix", "halftone", "led", "pattern"]},
    {"id": "mesh", "label": "Mesh",
     "keywords": ["mesh", "blend", "soft", "colourful", "colorful", "pastel"]},
    {"id": "aurora", "label": "Aurora",
     "keywords": ["aurora", "northern lights", "sky", "night", "glow"]},
    {"id": "space", "label": "Space",
     "keywords": ["space", "planet", "stars", "galaxy", "cosmos"]},
    {"id": "lines", "label": "Lines",
     "keywords": ["lines", "topographic", "contour", "map", "pattern"]},
    {"id": "geometric", "label": "Geometric",
     "keywords": ["geometric", "shapes", "bauhaus", "circles", "art"]},
    {"id": "gradient", "label": "Gradient",
     "keywords": ["gradient", "fade", "blend", "colour", "color", "smooth"]},
]


# --------------------------------------------------------------------------------------------

# Chip order in the app. Packs (scenes.py, graphic.py) only name their categories.
ORDER = ["horizons", "dot_art", "city", "motivation", "amoled", "zen", "botanical", "cozy", "paper", "3d",
         "retro", "space", "pixel", "fluid", "sport", "dot_matrix", "tech", "aurora", "mesh", "festive",
         "lines", "geometric", "gradient"]


def load_packs() -> None:
    """The illustrated sets live in their own modules, which import their helpers from this one."""
    for name in ("scenes", "graphic"):
        pack = importlib.import_module(name)
        clash = STYLES.keys() & pack.STYLES.keys()
        assert not clash, f"{name}: style names already taken {clash}"
        STYLES.update(pack.STYLES)
        CATEGORIES.extend(pack.CATEGORIES)
        RECIPES.extend(pack.RECIPES)
    CATEGORIES[:] = [{"id": c["id"], "label": c["label"], "order": ORDER.index(c["id"]) + 1, "keywords": c["keywords"]}
                     for c in sorted(CATEGORIES, key=lambda c: ORDER.index(c["id"]))]


def main() -> int:
    load_packs()
    if sys.argv[1:] == ["--catalog"]:
        write_source()
        return 0
    wanted = set(sys.argv[1:])
    selected = [r for r in RECIPES if not wanted or r.id in wanted or wanted & set(r.categories)]
    if not selected:
        print(f"nothing matches {sorted(wanted)}")
        return 1
    if len({r.id for r in RECIPES}) != len(RECIPES):
        print("duplicate recipe id")
        return 1
    cat_ids = {c["id"] for c in CATEGORIES}
    for r in RECIPES:
        bad = set(r.categories) - cat_ids
        if bad:
            print(f"{r.id}: unknown categories {bad}")
            return 1

    MASTERS.mkdir(exist_ok=True)
    for recipe in selected:
        rng = np.random.default_rng(recipe.seed)
        image = STYLES[recipe.style](recipe, rng)
        assert image.size == (W, H), image.size
        image.save(MASTERS / f"{recipe.id}.png", optimize=True)
        print(f"  {recipe.id:<28} {recipe.style}", flush=True)

    if not wanted:
        write_source()
    print(f"\n{len(selected)} rendered, {len(RECIPES)} recipes. Next: npm run build")
    return 0


def mixed(recipes: list[Recipe]) -> list[Recipe]:
    """One from each category in turn, so the app's All grid never shows a block of one style."""
    seen: dict[str, int] = {}
    keys = {}
    for r in recipes:
        main_category = r.categories[0]
        keys[r.id] = (seen.setdefault(main_category, 0), ORDER.index(main_category))
        seen[main_category] += 1
    return sorted(recipes, key=lambda r: keys[r.id])


def write_source() -> None:
    """Rewrites catalog.source.json from RECIPES; addedAt and pack survive for ids already published."""
    path = ROOT / "catalog.source.json"
    source = json.loads(path.read_text(encoding="utf-8"))
    existing = {w["id"]: w for w in source.get("wallpapers", [])}
    source["categories"] = CATEGORIES
    source["wallpapers"] = [
        {"id": r.id, "title": r.title, "categories": r.categories, "keywords": r.keywords,
         **({"topPick": True} if r.top_pick else {}),
         "addedAt": existing.get(r.id, {}).get("addedAt", TODAY),
         **({"pack": existing[r.id]["pack"]} if existing.get(r.id, {}).get("pack") else {})}
        for r in mixed(RECIPES)
    ]
    path.write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
