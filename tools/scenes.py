"""
Scenes and illustrations: the recognisable half of the catalogue, drawn procedurally.

    python tools/scenes.py                  # everything -> masters/<id>.png at 1440x3200
    python tools/scenes.py zen cozy_warm_mug

Same contract as generate.py: a Recipe per wallpaper, seeded from its id, so an id always gives the
same pixels. Every coordinate below is in design pixels (1440x3200) whatever size is rendered;
SCENES_SCALE=0.375 gives fast drafts and SCENES_OUT redirects them away from masters/.
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.interpolate import CubicSpline
from scipy.special import erf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate import (CATEGORIES as BASE_CATEGORIES, F32, MASTERS, R, RECIPES as BASE_RECIPES,  # noqa: E402
                      finish, lin, ramp, value_noise)

DW, DH = 1440, 3200
K = float(os.environ.get("SCENES_SCALE", "1"))
W, H = round(DW * K), round(DH * K)
TAU = 2 * np.pi


# --------------------------------------------------------------------------------------------
# Canvas: linear-light float image, design-pixel coordinates
# --------------------------------------------------------------------------------------------

@lru_cache(maxsize=1)
def coords():
    y = ((np.arange(H, dtype=F32) + 0.5) / K).astype(F32)
    x = ((np.arange(W, dtype=F32) + 0.5) / K).astype(F32)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    return yy, xx


def col(c):
    return lin(c).astype(F32) if isinstance(c, str) else np.asarray(c, F32)


def blend(a: str, b: str, t: float) -> np.ndarray:
    """One colour between two, through Oklab."""
    return ramp(np.array([t]), [a, b])[0]


def vgrad(stops, ys):
    """Vertical gradient; ys are the design-pixel heights of each stop."""
    y = (np.arange(H, dtype=F32) + 0.5) / K
    t = np.interp(y, ys, np.linspace(0, 1, len(ys)))
    return np.broadcast_to(ramp(t, stops)[:, None, :], (H, W, 3)).copy()


def flat(c):
    return np.broadcast_to(col(c), (H, W, 3)).copy()


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def radial(cx, cy, r, power=2.0, sx=1.0, sy=1.0):
    yy, xx = coords()
    d = np.sqrt(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2) / r
    return np.exp(-d ** power).astype(F32)


def disc(cx, cy, r, soft=1.0):
    yy, xx = coords()
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    return np.clip((r - d) * K / soft + 0.5, 0, 1).astype(F32)


def resize(a, h, w):
    return np.asarray(Image.fromarray(np.asarray(a, F32)).resize((w, h), Image.BICUBIC))


def blur(a, sigma, sigma_x=None):
    """Gaussian blur, sigma in design px; big blurs run on a reduced copy."""
    sy, sx = sigma * K, (sigma if sigma_x is None else sigma_x) * K
    if a.ndim == 3:
        return np.stack([blur(a[..., k], sigma, sigma_x) for k in range(a.shape[-1])], -1)
    f = int(np.clip(min(sy, sx) / 3, 1, 16))
    if f > 1:
        h, w = a.shape
        small = resize_box(a, max(2, h // f), max(2, w // f))
        out = ndimage.gaussian_filter(small, (sy / f, sx / f), mode="nearest")
        return resize(out, h, w)
    return ndimage.gaussian_filter(a.astype(F32), (sy, sx), mode="nearest")


def resize_box(a, h, w):
    return np.asarray(Image.fromarray(np.asarray(a, F32)).resize((w, h), Image.BOX))


def noise(rng, cells, octaves=4, gain=0.5, cells_y=None, reduce=2):
    """fbm over the canvas, normalised to 0..1; cells = features across the width."""
    h, w = max(8, H // reduce), max(8, W // reduce)
    total, amp, norm = np.zeros((h, w), F32), 1.0, 0.0
    for o in range(octaves):
        cx = int(cells * 2 ** o)
        cy = None if cells_y is None else max(1, int(cells_y * 2 ** o))
        total += amp * value_noise(h, w, cx, rng, cy)
        norm += amp
        amp *= gain
    total /= norm
    lo, hi = np.percentile(total[::4, ::4], [1, 99])
    total = np.clip((total - lo) / (hi - lo + 1e-6), 0, 1)
    return total if reduce == 1 else np.clip(resize(total, H, W), 0, 1)


def grit(rng, size=0.9, shape=None):
    """Fine uniform-distributed noise at output resolution: the tooth of the paper."""
    n = rng.standard_normal(shape or (H, W)).astype(F32)
    if size > 0.3:
        n = ndimage.gaussian_filter(n, size)
    n /= n.std() + 1e-9
    return (0.5 + 0.5 * erf(n / np.sqrt(2))).astype(F32)


def stipple(alpha, g, hard=2.2):
    """Turns a smooth alpha into sprayed grain: the airbrush shading of print illustration."""
    return np.clip((alpha - g) * hard + 0.5 * (alpha > 0.002), 0, 1) * np.clip(alpha * 30, 0, 1)


def paper(img, rng, amount=0.05, fibre=0.03):
    """Lights a sheet of slightly rough paper from the top left and multiplies it in."""
    h = grit(rng, 1.4) * 0.6 + noise(rng, 90, 3) * 0.4
    gy, gx = np.gradient(ndimage.gaussian_filter(h, 0.7))
    relief = np.clip((gx + gy) * 4, -1, 1)
    mottled = noise(rng, 5, 4) - 0.5
    return img * (1 + amount * relief + fibre * mottled)[..., None]


def vign(img, strength=0.2, cy=1700, floor=0.0):
    yy, xx = coords()
    d = ((xx - 720) / 1100) ** 2 + ((yy - cy) / 2300) ** 2
    return img * np.maximum(1 - strength * np.clip(d, 0, 1.4), floor)[..., None]


# --------------------------------------------------------------------------------------------
# Curves
# --------------------------------------------------------------------------------------------

def P(*pts):
    return np.array(pts, dtype=np.float64)


def curve(pts, n=80, closed=False):
    """Smooth curve through points, parameterised by chord length."""
    p = np.asarray(pts, np.float64)
    if closed:
        p = np.vstack([p, p[:1]])
    d = np.sqrt(np.sum(np.diff(p, axis=0) ** 2, 1)) ** 0.5
    t = np.concatenate([[0], np.cumsum(np.maximum(d, 1e-6))])
    cs = CubicSpline(t, p, bc_type="periodic" if closed else "natural")
    return cs(np.linspace(0, t[-1], n, endpoint=not closed))


def bez(p0, p1, p2, p3=None, n=48):
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2 = map(np.asarray, (p0, p1, p2))
    if p3 is None:
        return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2
    p3 = np.asarray(p3)
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3


def normals(p):
    d = np.gradient(p, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    return np.stack([-d[:, 1], d[:, 0]], 1)


def rot(p, deg, origin=(0, 0)):
    a = np.deg2rad(deg)
    m = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (np.asarray(p) - origin) @ m.T + origin


def place(p, x, y, scale=1.0, deg=0.0, flip=False):
    q = np.asarray(p, np.float64) * scale
    if flip:
        q = q * [-1, 1]
    return rot(q, deg) + [x, y]


def ellipse(cx, cy, rx, ry=None, deg=0.0, a0=0.0, a1=360.0, n=96):
    ry = rx if ry is None else ry
    t = np.deg2rad(np.linspace(a0, a1, n, endpoint=(a1 - a0) % 360 != 0))
    return rot(np.stack([np.cos(t) * rx, np.sin(t) * ry], 1), deg) + [cx, cy]


def wobble(rng, n, knots, amp):
    """Smooth 1D noise of length n in +-amp."""
    k = rng.uniform(-1, 1, max(4, knots))
    return CubicSpline(np.linspace(0, 1, len(k)), k)(np.linspace(0, 1, n)) * amp


def hand(p, rng, amp=1.5, knots=None):
    """Nudges a curve along its normal so it reads as cut or drawn by hand."""
    p = np.asarray(p, np.float64)
    length = np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))
    return p + normals(p) * wobble(rng, len(p), knots or int(4 + length / 90), amp)[:, None]


def fbm1(rng, n, base=3, octaves=6, gain=0.5, ridged=False):
    """1D fractal noise 0..1, for ridge lines."""
    x = np.linspace(0, 1, n)
    out, amp, norm = np.zeros(n), 1.0, 0.0
    for o in range(octaves):
        cells = base * 2 ** o
        k = rng.random(cells + 3)
        v = CubicSpline(np.arange(cells + 3) - 1, k)(x * cells) if o < 3 else np.interp(x * cells, np.arange(cells + 3) - 1, k)
        if ridged:
            v = 1 - np.abs(2 * np.clip(v, 0, 1) - 1)
        out += amp * v
        norm += amp
        amp *= gain
    out /= norm
    return (out - out.min()) / (out.max() - out.min() + 1e-9)


# --------------------------------------------------------------------------------------------
# Masks: supersampled Pillow drawing in design pixels
# --------------------------------------------------------------------------------------------

class Mask:
    """An anti-aliased coverage mask. Give a box (x0, y0, x1, y1) to keep small shapes cheap."""

    def __init__(self, box=None, ss=3):
        if box is None:
            self.x0, self.y0, self.w, self.h = 0, 0, W, H
        else:
            x0, y0 = max(0, int(np.floor(box[0] * K)) - 2), max(0, int(np.floor(box[1] * K)) - 2)
            x1, y1 = min(W, int(np.ceil(box[2] * K)) + 2), min(H, int(np.ceil(box[3] * K)) + 2)
            self.x0, self.y0, self.w, self.h = x0, y0, max(0, x1 - x0), max(0, y1 - y0)
        self.ss = ss
        self.empty = self.w == 0 or self.h == 0
        self.im = Image.new("L", (max(1, self.w) * ss, max(1, self.h) * ss), 0)
        self.d = ImageDraw.Draw(self.im)

    def _t(self, p):
        q = np.asarray(p, np.float64) * (K * self.ss) - [self.x0 * self.ss, self.y0 * self.ss]
        return [tuple(v) for v in np.round(q, 2)]

    def poly(self, p, v=255):
        if len(p) >= 3:
            self.d.polygon(self._t(p), fill=int(v))
        return self

    def dot(self, x, y, r, v=255):
        s = K * self.ss
        cx, cy, rr = x * s - self.x0 * self.ss, y * s - self.y0 * self.ss, max(r * s, 0.5)
        self.d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=int(v))
        return self

    def rect(self, x0, y0, x1, y1, v=255, radius=0):
        (a, b), (c, d) = self._t([(x0, y0), (x1, y1)])
        if c <= a or d <= b:
            return self
        if radius:
            self.d.rounded_rectangle([a, b, c, d], radius * K * self.ss, fill=int(v))
        else:
            self.d.rectangle([a, b, c - 1, d - 1], fill=int(v))
        return self

    def line(self, p, width, v=255):
        """A stroke along p; width may be one number or one per point (a tapering brush)."""
        p = np.asarray(p, np.float64)
        wd = np.broadcast_to(np.asarray(width, np.float64), (len(p),)) / 2
        q = np.asarray(self._t(p))
        r = np.maximum(wd * K * self.ss, 0.5)
        n = normals(q)
        a, b = q + n * r[:, None], q - n * r[:, None]
        v = int(v)
        for i in range(len(q) - 1):
            self.d.polygon([tuple(a[i]), tuple(a[i + 1]), tuple(b[i + 1]), tuple(b[i])], fill=v)
        if r.max() > 1.2:
            for (x, y), rr in zip(q, r):
                self.d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=v)
        return self

    @property
    def a(self):
        im = self.im.reduce(self.ss) if self.ss > 1 else self.im
        return np.asarray(im, F32) / 255

    def full(self):
        if (self.w, self.h) == (W, H):
            return self.a
        out = np.zeros((H, W), F32)
        if not self.empty:
            out[self.y0:self.y0 + self.h, self.x0:self.x0 + self.w] = self.a
        return out

    @property
    def window(self):
        return slice(self.y0, self.y0 + self.h), slice(self.x0, self.x0 + self.w)


def loop(p):
    """Closes a curve for stroking."""
    return np.vstack([p, p[:1]])


def bbox(p, pad=4):
    p = np.asarray(p)
    return p[:, 0].min() - pad, p[:, 1].min() - pad, p[:, 0].max() + pad, p[:, 1].max() + pad


def paint(img, mask, color, alpha=1.0):
    """Paints in place. mask: Mask or full-size array; color: hex, rgb, or a full-size image."""
    if isinstance(mask, Mask):
        if mask.empty:
            return img
        win, a = mask.window, mask.a
    else:
        win, a = (slice(None), slice(None)), mask
    if isinstance(alpha, np.ndarray):
        alpha = alpha[win] if alpha.shape == (H, W) else alpha
    a = (a * alpha)[..., None]
    c = col(color)
    if c.ndim == 3 and c.shape[:2] == (H, W):
        c = c[win]
    img[win] = img[win] * (1 - a) + c * a
    return img


def shape(img, p, color, alpha=1.0, ss=4):
    return paint(img, Mask(bbox(p), ss).poly(p), color, alpha)


def stroke(img, p, width, color, alpha=1.0, ss=4):
    m = Mask(bbox(p, np.max(width) + 4), ss).line(p, width)
    return paint(img, m, color, alpha)


def shadow(img, mask, dx, dy, sigma, strength, tint="#000000"):
    a = mask.full() if isinstance(mask, Mask) else mask
    s = ndimage.shift(a, (dy * K, dx * K), order=0, mode="constant")
    s = blur(s, sigma) if sigma > 0 else s
    return paint(img, s, tint, strength)


def light(img, field, color, amount=1.0):
    img += field[..., None] * col(color) * amount
    return img


def haloed(img, radius, amount, threshold=0.5):
    """Bloom: bright pixels bleed light."""
    b = np.clip(img - threshold, 0, 4)
    return img + blur(b, radius) * amount


def stars(img, rng, count, y1, y0=0, size=1.0, gain=1.0, tint="#F3F0E6", power=5.0, fade=True):
    """Points of light with a natural brightness distribution; the odd one is bigger."""
    m = np.zeros((H, W), F32)
    for _ in range(count):
        x, y = rng.uniform(0, DW), rng.uniform(y0, y1)
        b = rng.random() ** power
        lum = (0.12 + 0.88 * b) * (1 - 0.85 * smooth(0.55, 1.0, (y - y0) / (y1 - y0)) if fade else 1)
        r = (0.9 + 2.0 * b) * size * K
        ix, iy, n = int(x * K), int(y * K), int(np.ceil(r * 3)) + 1
        ys, xs = slice(max(0, iy - n), min(H, iy + n + 1)), slice(max(0, ix - n), min(W, ix + n + 1))
        gy, gx = np.mgrid[ys, xs]
        if gy.size:
            d2 = (gx + 0.5 - x * K) ** 2 + (gy + 0.5 - y * K) ** 2
            m[ys, xs] = np.maximum(m[ys, xs], lum * np.exp(-d2 / (2 * (r * 0.62) ** 2)))
    return light(img, m, tint, gain)


def below(line_y, soft=1.0):
    """Coverage of everything under a per-column height (design px, W long)."""
    y = (np.arange(H, dtype=F32)[:, None] + 0.5) / K
    return np.clip((y - np.asarray(line_y, F32)[None, :]) * K / soft + 0.5, 0, 1).astype(F32)


def columns(n=None):
    return (np.arange(n or W) + 0.5) / (n or W) * DW


def out(img, rng, grain=2.5):
    return finish(np.maximum(img, 0), grain, rng)


# --------------------------------------------------------------------------------------------
# Shared motifs
# --------------------------------------------------------------------------------------------

def conifer(m: Mask, x, base, h, rng, lean=0.0, spread=0.36, detail=1.0):
    """A spruce drawn branch by branch: drooping boughs that shorten and lift towards the tip."""
    top = base - h
    m.line([(x, base + h * 0.02), (x + lean, top)], np.array([h * 0.030, h * 0.004]))
    tiers = max(7, int(9 + detail * h / 34))
    for i in range(tiers):
        t = (i + rng.uniform(-0.25, 0.25)) / tiers
        t = np.clip(t, 0, 1)
        y = top + h * (0.02 + 0.93 * t)
        reach = h * spread * 0.5 * (0.06 + 0.94 * t ** 0.86)
        cx = x + lean * (1 - t)
        for side in (-1, 1):
            r = reach * rng.uniform(0.72, 1.12)
            droop = h * (0.018 + 0.040 * t) * rng.uniform(0.7, 1.4)
            thick = h * (0.012 + 0.026 * t)
            tip = (cx + side * r, y + droop)
            m.poly([(cx, y - thick * 0.8), (cx + side * r * 0.55, y + droop * 0.25), tip,
                    (cx + side * r * 0.72, y + droop * 0.9 + thick * 0.6), (cx + side * r * 0.45, y + droop * 0.7 + thick * 0.5),
                    (cx + side * r * 0.2, y + droop * 0.5 + thick * 1.3), (cx, y + thick * 1.6)])


def ridge(rng, y0, amp, base=3, octaves=7, gain=0.48, ridged=False, tilt=0.0):
    n = fbm1(rng, W, base, octaves, gain, ridged)
    return y0 - amp * n + tilt * (columns() / DW - 0.5)


# --------------------------------------------------------------------------------------------
# Horizons
# --------------------------------------------------------------------------------------------

def range_layer(img, rng, line, crest, foot, fall, relief=0.0, cells=26):
    """One mountain range: crest colour dissolving into mist below, with a little lit relief."""
    yy, _ = coords()
    d = np.clip((yy - line[None, :].astype(F32)) / fall, 0, 1)
    c0, c1 = col(crest), col(foot)
    lab_t = smooth(0, 1, d)[..., None]
    body = c0 * (1 - lab_t) + c1 * lab_t
    if relief:
        n = noise(rng, cells, 4, 0.55, cells_y=int(cells * 1.1))
        n = 1 - np.abs(2 * n - 1)
        slope = np.gradient(blur(n, 3), axis=1) * K
        shade = np.clip(slope * 26, -1, 1) * relief * (1 - d) ** 1.5
        body = body * (1 + shade[..., None])
    return paint(img, below(line), body)


def tree_line(rng, line, count, h0, h1, x0=-40, x1=DW + 40, detail=1.0, ss=3, cluster=None):
    m = Mask(None, ss)
    xs = np.sort(rng.uniform(x0, x1, count))
    if cluster is not None:
        xs = xs[cluster(xs, rng)]
    cx = columns()
    for x in xs:
        h = rng.uniform(h0, h1) * rng.choice([0.7, 1.0, 1.0, 1.15])
        conifer(m, x, np.interp(x, cx, line) + h * 0.06, h, rng, rng.uniform(-0.02, 0.02) * h, detail=detail)
    return m


def s_blue_ridges(r, rng):
    img = vgrad(["#D5E0E2", "#E6E7DE", "#F7E2C8", "#F4CBA6", "#EFC3A0"], [0, 800, 1400, 1800, 2100])
    light(img, radial(1050, 1585, 620, 1.3), "#FFE3BE", 0.32)
    paint(img, disc(1050, 1585, 92, 1.5), "#FFF6E4", 0.95)
    ys = [1690, 1800, 1930, 2080, 2250, 2470]
    amps = [120, 190, 210, 230, 230, 230]
    crest = ["#C3C9C7", "#A3B5BB", "#7F9CA9", "#587E90", "#355E72", "#1F4356"]
    foot = ["#EFCFB2", "#DFCDBB", "#C4CBC8", "#A5BBC0", "#7E9DA8", "#4F7484"]
    for i in range(6):
        line = ridge(rng, ys[i], amps[i], 3 + i % 2, 7, 0.46, ridged=i in (1, 2, 3), tilt=(-1) ** i * 90)
        img = range_layer(img, rng, line, crest[i], foot[i], 330, 0.03 + 0.015 * i, 11)
        if i >= 4:
            m = tree_line(rng, line, 150 if i == 4 else 120, 26 if i == 4 else 46, 44 if i == 4 else 90, detail=0.4)
            paint(img, m, crest[i])
    mist = noise(rng, 2, 4, cells_y=5)
    yy, _ = coords()
    paint(img, mist * smooth(2380, 2560, yy) * (1 - smooth(2620, 2860, yy)) * 0.75, "#B9CCD0")
    line = ridge(rng, 2830, 170, 2, 6, 0.42, tilt=-200)
    m = tree_line(rng, line, 74, 130, 300, detail=0.8)
    paint(img, below(line), "#0F2530")
    paint(img, m, "#0F2530")
    return out(paper(img, rng, 0.02, 0.02), rng, 2.5)


def s_dune(r, rng):
    img = vgrad(["#7E93A0", "#A9B3B0", "#DDC5AC", "#F0BE96", "#EDAE85"], [0, 700, 1300, 1750, 1950])
    moon = disc(400, 1010, 62, 1.2) * (1 - disc(424, 996, 60, 2.0))
    paint(img, moon, "#FBF1DF", 0.95)
    yy, xx = coords()
    g = grit(rng, 0.8)
    cx = columns()

    def dune(crest_pts, spine, lit, dark, ripple, peak):
        nonlocal img
        c = curve(crest_pts, 500)
        line = np.interp(cx, c[:, 0], c[:, 1])
        depth = yy - line[None, :].astype(F32)
        warp = (noise(rng, 5, 3) - 0.5) * 60
        # Ripples follow the crest and widen towards the viewer.
        phase = np.sqrt(np.clip(depth + warp + 90, 1, None)) * ripple[0] + (xx + warp * 3) * ripple[2]
        rip = np.sin(phase)
        body = ramp(np.clip(depth / 1300, 0, 1), lit) * (1 + ripple[1] * rip * smooth(20, 240, depth))[..., None]
        light(body, stipple(np.clip(0.55 - depth / 260, 0, 1) * 0.5, g), "#FFE2BE", 0.16)
        img = paint(img, below(line), body)
        if spine is not None:
            s = curve(spine, 300)
            right = c[c[:, 0] >= s[0, 0]]
            region = np.vstack([s, [[DW + 60, DH + 60], [DW + 60, right[-1, 1]]], right[::-1]])
            m = Mask().poly(region).a * below(line)
            across = np.clip((xx - np.interp(yy[:, 0], s[:, 1], s[:, 0])[:, None].astype(F32)) / 900, 0, 1)
            shade = ramp(np.clip(across * 0.75 + depth / 3200, 0, 1), dark)
            shade = shade * (1 + 0.035 * np.sin(phase * 0.8 + 2))[..., None]
            soft = stipple(np.clip(0.42 - across, 0, 1), g) * 0.25
            shade = shade * (1 - soft)[..., None]
            img = paint(img, m, shade)
            return s, line
        return None, line

    dune([(-60, 1800), (260, 1745), (560, 1690), (900, 1760), (1500, 1720)], None,
         ["#E3AC86", "#D59A78"], None, (0.9, 0.0, 0.0), None)
    dune([(-60, 1840), (240, 1880), (620, 1930), (1000, 1800), (1180, 1740), (1500, 1850)],
         [(1180, 1740), (1130, 1830), (1190, 1920), (1120, 2030), (1010, 2140), (960, 2400)],
         ["#E2A077", "#C9835F", "#B8714F"], ["#9B6355", "#A9705D"], (1.1, 0.012, 0.004), None)
    s, line = dune([(-80, 2390), (200, 2330), (480, 2190), (700, 2035), (800, 2000), (930, 2060), (1180, 2200), (1520, 2290)],
                   [(800, 2000), (770, 2070), (815, 2190), (850, 2330), (760, 2500), (560, 2660), (430, 2830), (420, 3000), (520, 3260)],
                   ["#EBA577", "#D98C60", "#C4744B", "#A85C3A"], ["#5E3A3B", "#75483F", "#8A5747"], (1.5, 0.030, 0.006), None)
    # The walker and the trail left behind along the crest line.
    k = np.linspace(0.02, 0.93, 74)
    idx = (k ** 0.8 * (len(s) - 1)).astype(int)
    m = Mask()
    for n_, i in enumerate(idx):
        px, py = s[i]
        sc = 0.35 + 1.9 * (py - 2000) / 1100
        m.poly(ellipse(px - 9 * sc + (n_ % 2) * 9 * sc, py, 3.6 * sc, 1.9 * sc, 20, n=16))
    paint(img, m, "#4B2C2C", 0.75)
    x, y = 806, 2003
    fig = Mask((x - 60, y - 80, x + 200, y + 40), 5)
    fig.line([(x - 5, y + 2), (x - 1, y - 22)], 5).line([(x + 6, y + 1), (x + 1, y - 22)], 5)
    fig.poly([(x - 8, y - 20), (x - 7, y - 40), (x + 7, y - 41), (x + 9, y - 20)]).dot(x + 1, y - 47, 6.2)
    fig.rect(x - 13, y - 41, x - 6, y - 24, radius=3)
    paint(img, fig, "#2A1A1D")
    return out(vign(img, 0.10), rng, 3.0)


def glitter(m, rng, cx, y0, y1, w0, w1, rows, lens=(10, 150), thick=(1.6, 9.0), density=3.0):
    """Moon or sun path on water: flat dashes that lengthen and spread towards the viewer."""
    for i in range(rows):
        t = ((i + rng.random()) / rows) ** 1.75
        y = y0 + (y1 - y0) * t
        spread = w0 + (w1 - w0) * t
        for _ in range(rng.poisson(density * (1.1 - 0.55 * t)) + (i % 2)):
            x = cx + rng.normal(0, 0.42) * spread
            ln = (lens[0] + (lens[1] - lens[0]) * t) * rng.uniform(0.35, 1.25)
            th = (thick[0] + (thick[1] - thick[0]) * t) * rng.uniform(0.6, 1.1)
            u = np.linspace(-1, 1, 13)
            top = np.stack([x + u * ln, y - th / 2 * (1 - np.abs(u) ** 2.2) + np.sin(u * 2 + x) * th * 0.25], 1)
            bot = np.stack([x + u * ln, y + th / 2 * (1 - np.abs(u) ** 2.2) + np.sin(u * 2 + x) * th * 0.25], 1)
            m.poly(np.vstack([top, bot[::-1]]))
    return m


def stratus(rng, x, y, w, h):
    """A flat evening cloud: ragged lens on top, almost level underneath."""
    u = np.linspace(-1, 1, 160)
    env = np.clip(1 - np.abs(u) ** 1.7, 0, 1)
    top = np.stack([x + u * w, y - h * env * (0.45 + 0.9 * fbm1(rng, 160, 5, 4))], 1)
    bot = np.stack([x + u * w, y + h * 0.45 * env * (0.3 + 0.9 * fbm1(rng, 160, 4, 3))], 1)
    p = np.vstack([top, bot[::-1]])
    return Mask(bbox(p), 4).poly(p)


def s_low_moon(r, rng):
    hz = 2120
    img = vgrad(["#070E15", "#0B1C2A", "#17303F", "#34484F", "#5B5C52"], [0, 900, 1600, 1980, hz])
    yy, xx = coords()
    light(img, radial(860, 1860, 560, 1.4), "#E8A765", 0.07)
    stars(img, rng, 170, 1500, size=0.9, gain=0.5)
    mr = 318
    m = disc(860, 1850, mr, 1.3)
    face = ramp(np.clip((yy - 1850 + mr) / (2 * mr), 0, 1), ["#F7E6C0", "#F2CF97", "#E2A266"])
    maria = smooth(0.48, 0.78, noise(rng, 7, 4, 0.5))
    face = face * (1 - 0.11 * maria)[..., None]
    img = paint(img, m, face)
    for (x, y, w, h, c, a) in [(1010, 1772, 330, 9, "#2A3D45", 0.92), (700, 1898, 420, 12, "#33464B", 0.95), (1120, 1960, 470, 15, "#37494D", 0.95),
                               (560, 2030, 640, 15, "#44524F", 0.95), (1090, 2072, 520, 11, "#4D5851", 0.95), (240, 1830, 260, 8, "#2F434A", 0.6)]:
        paint(img, stratus(rng, x, y, w, h), c, a)
    sea = vgrad(["#3F4A48", "#1C2E36", "#0C1921", "#060D13"], [hz, hz + 160, hz + 560, DH])
    img = paint(img, below(np.full(W, hz)), sea)
    dark = glitter(Mask(), rng, 720, hz + 6, DH, 1500, 2600, 110, (30, 260), (1.2, 7), 3.0)
    paint(img, dark, "#050B10", 0.35)
    g = glitter(Mask(), rng, 860, hz + 4, 3060, 300, 520, 150, (12, 120), (2.0, 8.5), 3.6)
    fade = 1 - 0.75 * smooth(hz, 3060, yy)
    paint(img, g, ramp(np.clip((yy - hz) / 900, 0, 1), ["#F3C78E", "#E3A469", "#B97C4C"]), fade)
    # A small boat just off the light.
    x, y, s = 610, hz + 26, 1.0
    b = Mask((x - 90, y - 150, x + 90, y + 40), 5)
    b.poly(curve([(x - 52, y - 8), (x - 30, y + 9), (x + 26, y + 9), (x + 50, y - 10)], 30))
    b.line([(x - 2, y - 6), (x + 1, y - 122)], 3)
    b.poly(np.vstack([bez((x + 4, y - 118), (x + 40, y - 70), (x + 44, y - 18), n=20), [(x + 4, y - 16)]]))
    b.poly(np.vstack([bez((x - 5, y - 108), (x - 22, y - 60), (x - 40, y - 18), n=20), [(x - 5, y - 16)]]))
    paint(img, b, "#0A1318")
    refl = Mask((x - 90, y + 6, x + 90, y + 130), 4)
    for i in range(9):
        refl.line([(x - 40 + 3 * i + rng.uniform(-8, 8), y + 14 + i * 11), (x + 42 - 3 * i + rng.uniform(-8, 8), y + 14 + i * 11)], 4.5 - i * 0.3)
    paint(img, refl, "#0A1318", 0.7)
    return out(haloed(img, 60, 0.12, 0.45), rng, 2.5)


def s_fog_valley(r, rng):
    img = vgrad(["#DDE3DE", "#E9ECE5", "#F0EFE6", "#E3E8E0"], [0, 900, 1500, 2600])
    paint(img, disc(930, 1130, 88, 2.5), "#FFFDF4", 0.9)
    light(img, radial(930, 1130, 420, 1.4), "#FFF8E0", 0.10)
    yy, xx = coords()
    cx = columns()
    crest = ["#CDD6CF", "#B4C3BC", "#93A9A1", "#6C8780", "#45625C", "#24403B"]
    ys = [1560, 1700, 1860, 2050, 2290, 2640]
    hs = [(70, 130), (100, 190), (140, 270), (200, 380), (280, 520), (330, 640)]
    n = [120, 95, 74, 52, 36, 26]
    img = range_layer(img, rng, ridge(rng, 1500, 220, 2, 6, 0.42, tilt=160), "#D3DAD5", "#E9ECE5", 300)
    for i in range(6):
        v = ((cx - 700) / 720) ** 2
        line = ys[i] + 40 - (150 + 40 * i) * v + (fbm1(rng, W, 3, 4) - 0.5) * 60
        m = tree_line(rng, line, n[i], *hs[i], detail=0.5 + 0.12 * i)
        paint(img, m, crest[i])
        fog = noise(rng, 2, 4, 0.5, cells_y=6)
        foot = line[None, :].astype(F32)
        reach = hs[i][1] * 0.72
        band = smooth(0, 1, (yy - foot + reach) / (reach + hs[i][0] * 0.05))
        paint(img, np.clip(band * (0.62 + 0.5 * fog) + smooth(-0.30 * hs[i][0], 0.05 * hs[i][0], yy - foot), 0, 1), vgrad(["#EDF0E8", "#E4EAE1", "#D3DDD5"], [1500, 2500, 3200]))
    front = Mask()
    for x, b, h in [(-30, 3230, 1290), (170, 3290, 900), (330, 3330, 560), (500, 3360, 420), (650, 3370, 300), (1470, 3250, 1080), (1290, 3310, 700), (1120, 3340, 470), (960, 3360, 330), (820, 3370, 240)]:
        conifer(front, x, b, h, rng, rng.uniform(-6, 6), 0.34, 1.4)
    line = 3130 + 90 * np.cos((cx - 720) / 720 * 3.0) + fbm1(rng, W, 8, 5) * 24
    paint(img, front, "#10241F")
    paint(img, below(line), "#10241F")
    birds = Mask((500, 1180, 900, 1450), 4)
    for x, y, s in [(560, 1300, 15), (606, 1276, 12), (640, 1318, 10), (688, 1262, 9)]:
        birds.line(bez((x - s * 1.6, y - s * 0.5), (x - s * 0.5, y - s * 0.9), (x, y), n=12), np.linspace(1.4, 3.4, 12))
        birds.line(bez((x, y), (x + s * 0.5, y - s * 0.9), (x + s * 1.6, y - s * 0.3), n=12), np.linspace(3.4, 1.4, 12))
    paint(img, birds, "#5C736C")
    return out(paper(img, rng, 0.02, 0.02), rng, 3.0)


def s_lighthouse(r, rng):
    hz = 2260
    img = vgrad(["#33505C", "#56767C", "#93A59C", "#DCCFA6", "#F0D9A2"], [0, 900, 1500, 2050, hz])
    yy, xx = coords()
    g = grit(rng, 0.8)
    lx, ly = 1040, 1662
    # Stratus: long lens shapes, lit from below by the last light.
    for (x, y, w, h, c, a) in [(330, 1930, 620, 20, "#B9B79E", 0.8), (980, 2010, 560, 15, "#C9BE98", 0.9), (180, 2080, 520, 17, "#C4B78F", 0.8),
                               (720, 2140, 700, 12, "#D3BF8C", 0.8), (1250, 1850, 420, 16, "#9FAA9D", 0.7), (520, 1790, 380, 13, "#93A39A", 0.6)]:
        paint(img, stratus(rng, x, y, w, h * 1.3), c, a)
    # The beam, brightest at the lamp.
    for (ang, spread, gain, reach) in [(188, 9.0, 0.80, 1500), (4, 7.0, 0.35, 700)]:
        dx, dy = xx - lx, yy - ly
        d = np.sqrt(dx ** 2 + dy ** 2)
        a = np.rad2deg(np.arctan2(dy, dx)) % 360
        da = (a - ang + 180) % 360 - 180
        cone = np.exp(-(np.abs(da) / spread) ** 5) * np.exp(-d / reach)
        paint(img, cone * gain, "#FFF0C4")
    light(img, radial(lx, ly, 150, 1.2), "#FFE7A6", 0.8)
    sea = vgrad(["#B9B48F", "#6F8983", "#35545C", "#1E3641"], [hz, hz + 90, hz + 420, DH])
    img = paint(img, below(np.full(W, hz)), sea)
    w1 = glitter(Mask(), rng, 720, hz + 8, DH, 1700, 2400, 130, (30, 240), (1.4, 8), 2.6)
    paint(img, w1, "#203B46", 0.42)
    w2 = glitter(Mask(), rng, 420, hz + 4, 2900, 700, 1100, 90, (18, 150), (1.4, 6), 2.4)
    paint(img, w2, "#E9D7A4", 0.55 * (1 - smooth(hz, 2900, yy)))
    # Headland: grass on top, faceted rock under it.
    top = curve([(560, 2452), (640, 2360), (760, 2296), (880, 2216), (1040, 2160), (1250, 2136), (1500, 2100)], 200)
    top = top + np.stack([np.zeros(200), wobble(rng, 200, 40, 5)], 1)
    base = [(1500, 2700), (1300, 2650), (1130, 2610), (980, 2560), (830, 2530), (700, 2500), (610, 2482)]
    rock = np.vstack([top, base])
    m = Mask(bbox(rock), 4).poly(rock)
    body = vgrad(["#4A5D5C", "#2B3F45", "#1B2C34"], [2100, 2380, 2650])
    facets = noise(rng, 9, 4, 0.6, cells_y=8)
    f = np.floor(facets * 6) / 6
    body = body * (0.72 + 0.62 * f)[..., None]
    paint(img, m, body)
    # Angular planes: the light catches the left face of each buttress.
    inside = m.full()
    ridge_y = np.interp(xx[0], top[:, 0], top[:, 1])[None, :]
    foot_y = np.interp(xx[0], [610, 830, 1130, 1500], [2486, 2532, 2612, 2700])[None, :]
    k = np.clip((yy - ridge_y) / np.maximum(foot_y - ridge_y, 1), 0, 1)
    for x in (760, 900, 1010, 1150, 1265, 1390):
        w0, w1 = rng.uniform(16, 30), rng.uniform(58, 92)
        lean = rng.uniform(-70, -30)
        cx = x + lean * k + 14 * np.sin(k * rng.uniform(5, 8) + x)
        face = (xx > cx - w0 - (w1 - w0) * k) & (xx < cx)
        paint(img, blur(face.astype(F32), 1.2) * inside * (1 - 0.75 * k), "#7D8F86", 0.26)
        side = (xx >= cx) & (xx < cx + 0.7 * (w0 + (w1 - w0) * k))
        paint(img, blur(side.astype(F32), 1.2) * inside * (1 - 0.4 * k), "#101D25", 0.30)
    paint(img, stipple(smooth(0.35, 1.0, k) * 0.55, g) * inside, "#13222A", 0.5)
    grass = np.vstack([top, top[::-1] + np.stack([np.zeros(200), 18 + 26 * fbm1(rng, 200, 20, 3)], 1)])
    shape(img, grass, "#6E7C5C")
    foam = Mask()
    for i in range(150):
        x = rng.uniform(560, 1470)
        yb = np.interp(x, [610, 830, 1130, 1500], [2486, 2532, 2612, 2700]) + abs(rng.normal(0, 12))
        foam.poly(ellipse(x, yb, rng.uniform(8, 46), rng.uniform(1.5, 5), n=20))
    paint(img, foam, "#E3E2CC", 0.8)
    # Tower.
    b, t = 2164, ly
    bw, tw = 60, 38
    tower = P((lx - bw, b), (lx - tw, t + 44), (lx + tw, t + 44), (lx + bw, b))
    tm = Mask(bbox(tower), 5).poly(tower)
    side = np.clip((xx - lx) / 60, -1, 1)
    paint(img, tm, ramp(np.clip(0.5 + 0.5 * side, 0, 1), ["#F7F0DC", "#EFE6CF", "#A9AFA4"]))
    def band(y0, y1, c):
        f0, f1 = (y0 - t - 44) / (b - t - 44), (y1 - t - 44) / (b - t - 44)
        a0, a1 = tw + (bw - tw) * f0, tw + (bw - tw) * f1
        p = P((lx - a0, y0), (lx + a0, y0), (lx + a1, y1), (lx - a1, y1))
        paint(img, Mask(bbox(p), 5).poly(p), ramp(np.clip(0.5 + 0.5 * side, 0, 1), c))
    band(1800, 1880, ["#D7382C", "#C92C22", "#7E2320"])
    band(1980, 2060, ["#D7382C", "#C92C22", "#7E2320"])
    k = Mask((lx - 120, ly - 140, lx + 120, 2200), 5)
    k.rect(lx - 56, ly + 34, lx + 56, ly + 46)
    k.poly([(lx - 40, ly - 34), (lx - 30, ly - 60), (lx, ly - 78), (lx + 30, ly - 60), (lx + 40, ly - 34)]).line([(lx, ly - 76), (lx, ly - 104)], 5)
    for i in range(8):
        k.rect(lx - 54 + i * 15.1, ly + 6, lx - 51.5 + i * 15.1, ly + 36)
    k.rect(lx - 55, ly + 5, lx + 55, ly + 9)
    for x, y in [(lx - 6, 1925), (lx - 2, 2095)]:
        k.rect(x, y, x + 13, y + 26, radius=6)
    paint(img, k, "#22343C")
    lamp = Mask((lx - 60, ly - 60, lx + 60, ly + 60), 5).rect(lx - 30, ly - 34, lx + 30, ly + 34)
    paint(img, lamp, "#FFF6D2")
    mull = Mask((lx - 60, ly - 60, lx + 60, ly + 60), 5)
    for x in (-30, -11, 9, 28):
        mull.rect(lx + x, ly - 34, lx + x + 2.6, ly + 34)
    paint(img, mull, "#3A4C50", 0.8)
    # Keeper's cottage.
    hx, hy = 1200, 2144
    shape(img, [(hx - 70, hy + 10), (hx - 70, hy - 52), (hx + 74, hy - 52), (hx + 74, hy + 4)], "#D9D3BC")
    shape(img, [(hx - 82, hy - 50), (hx - 54, hy - 94), (hx + 60, hy - 94), (hx + 86, hy - 50)], "#37484D")
    shape(img, [(hx + 26, hy - 88), (hx + 26, hy - 118), (hx + 42, hy - 118), (hx + 42, hy - 88)], "#37484D")
    shape(img, [(hx - 40, hy - 36), (hx - 40, hy - 14), (hx - 20, hy - 14), (hx - 20, hy - 36)], "#FFD98A")
    shape(img, [(hx + 30, hy - 36), (hx + 30, hy - 14), (hx + 50, hy - 14), (hx + 50, hy - 36)], "#FFD98A")
    dark = stipple(smooth(2700, 3250, yy) * 0.6, g)
    paint(img, dark, "#152A34", 0.55)
    return out(haloed(img, 40, 0.18, 0.7), rng, 3.0)


def s_one_window(r, rng):
    img = vgrad(["#020405", "#040A0D", "#08161B", "#10262B"], [0, 1200, 1900, 2380])
    yy, xx = coords()
    stars(img, rng, 520, 2250, size=0.85, gain=0.75, power=7)
    cx = columns()
    far = 2330 - 90 * np.sin((cx + 200) / 520) - 40 * fbm1(rng, W, 4, 5)
    paint(img, below(far), "#0A1A1E")
    hill = 2560 - 210 * np.exp(-((cx - 930) / 520) ** 2) + 18 * fbm1(rng, W, 5, 4)
    paint(img, below(hill), vgrad(["#0B1D1E", "#050E10", "#020506"], [2340, 2700, 3150]))
    hx = 930
    hy = float(np.interp(hx, cx, hill)) + 8
    light(img, radial(hx - 26, hy + 26, 300, 1.3, 1.25, 0.42) * below(hill), "#F0A94B", 0.10)
    light(img, radial(hx - 26, hy - 36, 130, 1.3), "#F0A94B", 0.10)
    grass = Mask((0, 2300, DW, 2700), 4)
    for _ in range(900):
        x = rng.uniform(0, DW)
        y = np.interp(x, cx, hill) + 3
        h = rng.uniform(4, 13)
        grass.line([(x, y), (x + rng.uniform(-4, 4), y - h)], np.array([2.0, 0.7]))
    paint(img, grass, "#0B1D1E")
    body = "#04090B"
    h = Mask((hx - 160, hy - 240, hx + 400, hy + 20), 5)
    h.poly([(hx - 74, hy), (hx - 74, hy - 62), (hx + 70, hy - 62), (hx + 70, hy)])
    h.poly([(hx - 92, hy - 58), (hx - 50, hy - 116), (hx + 48, hy - 116), (hx + 88, hy - 58)])
    h.rect(hx + 18, hy - 142, hx + 36, hy - 100)
    tx = hx + 250
    ty = float(np.interp(tx, cx, hill)) + 6

    def branch(x, y, a, ln, w, depth):
        x1, y1 = x + np.cos(a) * ln, y + np.sin(a) * ln
        h.line(bez((x, y), ((x + x1) / 2 + rng.uniform(-3, 3), (y + y1) / 2), (x1, y1), n=6), np.linspace(w, w * 0.68, 6))
        if depth:
            for _ in range(2 if depth < 5 else 3):
                branch(x1, y1, a + rng.uniform(-0.62, 0.62), ln * rng.uniform(0.66, 0.86), w * 0.66, depth - 1)
    branch(tx, ty, -np.pi / 2 - 0.06, 46, 9, 6)
    paint(img, h, body)
    shape(img, [(hx - 44, hy - 50), (hx - 10, hy - 50), (hx - 10, hy - 16), (hx - 44, hy - 16)], "#FFC766", ss=5)
    cross = Mask((hx - 60, hy - 60, hx, hy), 6).rect(hx - 28.3, hy - 50, hx - 25.7, hy - 16).rect(hx - 44, hy - 34.5, hx - 10, hy - 32)
    paint(img, cross, "#5B3511")
    smoke = np.zeros((H, W), F32)
    for i in range(26):
        t = i / 25
        smoke += radial(hx + 27 - 60 * t ** 1.4 + 14 * np.sin(t * 7), hy - 150 - 260 * t, 9 + 34 * t, 2.0) * 0.16 * (1 - t) ** 1.2
    paint(img, np.clip(smoke, 0, 1), "#3A5054", 0.6)
    path = curve([(hx - 6, hy + 4), (hx + 40, hy + 90), (hx - 70, hy + 230), (hx - 130, hy + 420), (hx - 40, hy + 760)], 90)
    pm = Mask((400, hy, 1440, DH), 3).line(path, np.linspace(8, 86, 90))
    paint(img, blur(pm.full(), 3), "#6E5428", 0.46 * (1 - smooth(hy + 60, hy + 700, yy)))
    return out(haloed(img, 26, 0.35, 0.35), rng, 1.5)


# --------------------------------------------------------------------------------------------
# City Nights
# --------------------------------------------------------------------------------------------

WARM = ["#FFDf9E", "#FFCF82", "#FFE9BF", "#F6B765", "#FFF3D8"]


def tower(sil: Mask, x0, x1, top, base, kind, rng):
    """One building outline with a believable crown."""
    w = x1 - x0
    sil.rect(x0, top, x1, base)
    cx = (x0 + x1) / 2
    if kind == "step":
        sil.rect(x0 + w * 0.16, top - w * 0.34, x1 - w * 0.16, top + 4).rect(x0 + w * 0.32, top - w * 0.62, x1 - w * 0.32, top)
        sil.line([(cx, top - w * 0.6), (cx, top - w * 1.25)], np.array([w * 0.05, 1.2]))
    elif kind == "slope":
        sil.poly([(x0, top + 2), (x0, top - w * 0.55), (x1, top + 2)])
    elif kind == "tank":
        tx, tw = x0 + w * rng.uniform(0.25, 0.6), min(w * 0.13, 15)
        sil.rect(tx - tw, top - tw * 3.4, tx + tw, top - tw * 1.3).poly([(tx - tw * 1.15, top - tw * 3.3), (tx, top - tw * 4.3), (tx + tw * 1.15, top - tw * 3.3)])
        for s in (-0.8, 0.8):
            sil.line([(tx + s * tw, top), (tx + s * tw * 0.8, top - tw * 1.4)], 2.2)
        sil.rect(x0 + w * 0.7, top - w * 0.1, x0 + w * 0.88, top)
    elif kind == "mast":
        sil.rect(x0 + w * 0.3, top - w * 0.14, x1 - w * 0.3, top)
        sil.line([(cx, top), (cx, top - w * 0.9)], np.array([3.2, 1.2])).line([(cx - 9, top - w * 0.5), (cx + 9, top - w * 0.5)], 1.6)
    elif kind == "dome":
        sil.poly(ellipse(cx, top + 2, w * 0.42, w * 0.40, 0, 180, 360)).line([(cx, top - w * 0.36), (cx, top - w * 0.7)], np.array([4, 1.2]))
    elif kind == "parapet":
        sil.rect(x0 - 3, top - 7, x1 + 3, top + 3).rect(x0 + w * 0.15, top - w * 0.16, x0 + w * 0.42, top)


def windows(rng, mask_sets, x0, x1, top, base, pw, ph, gw, gh, lit, style="mixed", margin=0.08):
    """Window grid with habits: whole floors stay late, stairwells run vertically, homes are random."""
    w = x1 - x0
    m = max(gw, w * margin)
    n = max(1, int((w - 2 * m + gw) // (pw + gw)))
    ox = x0 + (w - (n * pw + (n - 1) * gw)) / 2
    rows_ = int((base - top - gh * 1.5) // (ph + gh))
    floor_on = rng.random(max(1, rows_))
    stair = rng.integers(0, n) if style == "mixed" and rng.random() < 0.4 else -1
    for i in range(rows_):
        y = top + gh * 1.5 + i * (ph + gh)
        run = style == "office" and floor_on[i] < lit * 0.55
        a, b = sorted(rng.integers(0, n + 1, 2)) if run else (0, 0)
        for j in range(n):
            on = (a <= j < max(b, a + 2)) if run else rng.random() < lit * (0.35 if style == "office" else 1.0)
            if j == stair:
                on = rng.random() < 0.85
            if on:
                k = rng.choice(len(mask_sets), p=[0.42, 0.33, 0.25] if len(mask_sets) == 3 else None)
                mask_sets[k].rect(ox + j * (pw + gw), y, ox + j * (pw + gw) + pw, y + ph)


def city_row(img, rng, base, heights, widths, color, wincolors, lit, pane, kinds=None, gap=0.0, profile=None, facet=None):
    kinds = kinds or ["flat", "step", "slope", "tank", "mast", "parapet", "flat"]
    sil, wins, alt = Mask(), [Mask() for _ in wincolors], Mask()
    x = -rng.uniform(10, widths[0])
    while x < DW + 20:
        w = rng.uniform(*widths)
        h = rng.uniform(*heights) * (profile((x + w / 2) / DW) if profile else 1)
        kind = str(rng.choice(kinds))
        top = base - h
        tower(sil, x, x + w, top, base, kind, rng)
        # Alternate faces catch a little more sky, so neighbours never merge into one block.
        alt.rect(x, top, x + w, base, v=rng.choice([0, 70, 150, 235]))
        alt.rect(x, top, x + w * 0.22, base, v=255)
        pw, ph, gw, gh = (v * rng.uniform(0.9, 1.15) for v in pane)
        windows(rng, wins, x, x + w, top, base, pw, ph, gw, gh, lit * rng.uniform(0.4, 1.5), str(rng.choice(["mixed", "mixed", "office"])))
        x += w + rng.uniform(-6, gap)
    paint(img, sil, color)
    if facet:
        yy = coords()[0]
        paint(img, alt.a * sil.a * (1 - 0.7 * smooth(base - heights[1], base, yy)), facet, 0.55)
    for m, c in zip(wins, wincolors):
        paint(img, m, c)


def reflect(img, y0, stretch, ripple, rng, tint, fade, smear=10):
    """Mirrors everything above y0 into rippled water below it."""
    n = H - int(y0 * K)
    src = int(y0 * K)
    rows_ = np.arange(n, dtype=F32)
    up = np.clip(src - 1 - rows_ / stretch, 0, H - 1)
    d = rows_[:, None] / max(1, n)
    wob = (noise(rng, 5, 3, cells_y=90)[src:src + n] - 0.5) * 2 * ripple * K * (0.25 + 1.6 * d)
    yy = np.repeat(up[:, None], W, 1)
    xx = np.arange(W, dtype=F32)[None, :] + wob
    r = np.stack([ndimage.map_coordinates(img[..., k], [yy, xx], order=1, mode="nearest") for k in range(3)], -1)
    r = blur(r, smear, 1.0)
    f = np.interp(rows_, np.linspace(0, n, len(fade)), fade)[:, None, None]
    img[src:src + n] = col(tint) * (1 - f) + r * f
    return img


def s_skyline(r, rng):
    wl = 2460
    img = vgrad(["#10202E", "#1F3A4D", "#48697A", "#9AA79F", "#DBC79B", "#E9CB92"], [0, 700, 1350, 1850, 2180, wl])
    yy, xx = coords()
    for (x, y, w, h, c) in [(300, 1500, 460, 12, "#587785"), (1080, 1640, 520, 14, "#6F8A90"), (420, 1790, 600, 13, "#8F9F9B")]:
        paint(img, stratus(rng, x, y, w, h), c, 0.6)
    bump = lambda u: 0.55 + 0.75 * np.exp(-((u - 0.63) / 0.20) ** 2) + 0.35 * np.exp(-((u - 0.18) / 0.10) ** 2)
    city_row(img, rng, wl, (180, 420), (40, 88), "#8E9C97", ["#E8D5A3"], 0.10, (4, 6, 6, 9), profile=bump)
    city_row(img, rng, wl, (260, 640), (56, 118), "#4F6B77", ["#F3D592", "#F9E3B4"], 0.18, (5, 8, 7, 11), profile=bump, facet="#66828B")
    city_row(img, rng, wl, (170, 620), (62, 128), "#223E4E", ["#FFD98F", "#F5C274", "#FFEEC8"], 0.30, (7, 10, 8, 13), gap=26, profile=bump, facet="#365A6B")
    haze = smooth(wl - 320, wl, yy) * 0.30
    paint(img, haze * (yy < wl), "#D9C093")
    city_row(img, rng, wl, (70, 250), (80, 190), "#0E212C", ["#FFD486", "#F2B560", "#FFEBC2"], 0.34, (8, 11, 10, 15), kinds=["flat", "tank", "parapet", "flat"])
    img = haloed(img, 16, 0.18, 0.6)
    quay = Mask((0, wl - 14, DW, wl + 4), 3).rect(-5, wl - 9, DW + 5, wl + 2)
    paint(img, quay, "#0A1820")
    img = reflect(img, wl, 1.25, 13, rng, "#0C1C26", [0.72, 0.52, 0.30], 14)
    gl = glitter(Mask(), rng, 720, wl + 8, DH, 1700, 2300, 90, (24, 200), (1.4, 6), 2.2)
    paint(img, gl, "#0A1922", 0.45)
    return out(img, rng, 2.5)


def person(m: Mask, x, y, h, walk=0.0, bag=False):
    """A small back view figure, feet at y."""
    u = h / 100
    m.poly([(x - 10 * u, y - 74 * u), (x + 10 * u, y - 74 * u), (x + 14 * u, y - 40 * u), (x + 13 * u, y - 22 * u), (x - 13 * u, y - 22 * u), (x - 14 * u, y - 40 * u)])
    m.dot(x, y - 86 * u, 8.6 * u).poly([(x - 5 * u, y - 82 * u), (x + 5 * u, y - 82 * u), (x + 11 * u, y - 72 * u), (x - 11 * u, y - 72 * u)])
    m.line([(x - 6 * u, y - 26 * u), (x - (5 + 6 * walk) * u, y - 1 * u)], np.array([9, 6.5]) * u)
    m.line([(x + 6 * u, y - 26 * u), (x + (5 + 7 * walk) * u, y - (1 + 5 * walk) * u)], np.array([9, 6.5]) * u)
    for sx in (-(5 + 6 * walk), 5 + 7 * walk):
        m.poly(ellipse(x + sx * u, y - (2 + (5 * walk if sx > 0 else 0)) * u, 6.4 * u, 3.6 * u, n=24))
    if bag:
        m.rect(x + 9 * u, y - 52 * u, x + 20 * u, y - 34 * u, radius=2 * u)
    return m


def s_rain_street(r, rng):
    vx, vy = 760, 1900
    img = vgrad(["#0B1116", "#15212A", "#2C3E48", "#53605F", "#6A6A5D"], [0, 900, 1500, 1800, vy])
    yy, xx = coords()
    light(img, radial(vx, vy - 40, 420, 1.3), "#E9B872", 0.20)
    # Side walls recede to the vanishing point; everything on them is placed by depth.
    def pt(side, z, hgt):
        """z in (0,1]: 1 at the viewer. hgt: metres-ish above the pavement, eye level is 1.7."""
        ex = -260 if side < 0 else 1700
        x = vx + (ex - vx) * z
        return x, vy + (1.7 - hgt) * 700 * z
    g = grit(rng, 0.8)
    for side in (-1, 1):
        zs = [0.055, 0.075, 0.10, 0.135, 0.18, 0.25, 0.35, 0.50, 0.75, 1.15]
        for i in range(len(zs) - 1):
            z0, z1 = zs[i], zs[i + 1]
            hgt = rng.uniform(9, 16) + 3 * i / len(zs)
            quad = [pt(side, z0, 0), pt(side, z0, hgt), pt(side, z1, hgt), pt(side, z1, 0)]
            depth = i / (len(zs) - 1)
            shape(img, quad, ramp(np.array([depth]), ["#4C5757", "#22303A", "#10181F", "#0A1015"])[0], ss=3)
            shape(img, [pt(side, z0, hgt), pt(side, z0, hgt + 0.35), pt(side, z1, hgt + 0.35), pt(side, z1, hgt)], blend("#3C4849", "#0A1015", depth ** 0.5), ss=3)
            nw = 3
            for f in range(int((hgt - 4.4) // 2.7)):
                for c in range(nw):
                    a, b = (c + 0.24) / nw, (c + 0.76) / nw
                    # Depth is linear in 1/z along the wall.
                    za, zb = 1 / (1 / z0 + (1 / z1 - 1 / z0) * a), 1 / (1 / z0 + (1 / z1 - 1 / z0) * b)
                    h0, h1 = 4.6 + f * 2.7, 6.2 + f * 2.7
                    q = [pt(side, za, h0), pt(side, za, h1), pt(side, zb, h1), pt(side, zb, h0)]
                    on = rng.random() < (0.30 if f < 2 else 0.12)
                    # Keep the near walls dim so the top of the screen stays quiet.
                    dim = 0.95 - 0.70 * smooth(0.45, 0.85, depth) - 0.10 * min(f, 3)
                    c_ = str(rng.choice(["#F2C06F", "#FBD998", "#D99A4A"])) if on else blend("#33434B", "#141D24", depth)
                    shape(img, q, c_, dim if on else 0.9, ss=3)
                    if on and rng.random() < 0.5 and zb > 0.12:
                        mid = 1 / ((1 / za + 1 / zb) / 2)
                        shape(img, [pt(side, za, h0), pt(side, za, h1), pt(side, mid, h1), pt(side, mid, h0)], "#8A5B2B", 0.55, ss=3)
            # Shop fronts: glass, awning and a lit board without lettering.
            tone = [["#FFE2A6", "#F0A94F"], ["#FFF0CE", "#E9C07A"], ["#FFD08A", "#D4783A"]][(i + (side > 0)) % 3]
            za, zb = 1 / (1 / z0 + (1 / z1 - 1 / z0) * 0.10), 1 / (1 / z0 + (1 / z1 - 1 / z0) * 0.90)
            if (i + (side > 0)) % 3 != 2:
                q = np.array([pt(side, za, 0.35), pt(side, za, 2.7), pt(side, zb, 2.7), pt(side, zb, 0.35)])
                mk = Mask(bbox(q), 3).poly(q)
                grad = np.clip((yy - q[:, 1].min()) / max(1, np.ptp(q[:, 1])), 0, 1)
                paint(img, mk, col(tone[0]) * (1 - grad[..., None]) + col(tone[1]) * grad[..., None], 1 - 0.35 * depth)
                for c in np.linspace(0, 1, 5):
                    zc = 1 / (1 / za + (1 / zb - 1 / za) * c)
                    stroke(img, [pt(side, zc, 0.3), pt(side, zc, 2.75)], max(1.6, 26 * zc), "#1A1512")
                aw = [pt(side, za, 3.25), pt(side, zb, 3.25)]
                inx = -side * 330
                lo = [(aw[1][0] + inx * zb, pt(side, zb, 2.62)[1]), (aw[0][0] + inx * za, pt(side, za, 2.62)[1])]
                shape(img, aw + lo, blend("#6E2A22" if (i + side) % 2 else "#2F403B", "#141414", 0.25 + 0.5 * depth), ss=3)
                val = [lo[1], lo[0], (lo[0][0], lo[0][1] + 60 * zb), (lo[1][0], lo[1][1] + 60 * za)]
                shape(img, val, blend("#8A3328" if (i + side) % 2 else "#3C5048", "#141414", 0.2 + 0.4 * depth), ss=3)
    # Contact line of the walls, per column, is also the mirror line of the wet street.
    cx = columns()
    zl, zr = (vx - cx) / (vx + 260), (cx - vx) / (1700 - vx)
    contact = vy + 1.7 * 700 * np.maximum(np.maximum(zl, zr), 0.055)
    img = haloed(img, 46, 0.9, 0.35)
    # Lamps strung over the street.
    for z in (0.075, 0.105, 0.15, 0.22, 0.6):
        a, b = pt(-1, z, 7.0), pt(1, z, 7.0)
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 90 * z)
        stroke(img, bez(a, (mid[0], mid[1] + 60 * z), b, n=40), max(1.4, 5 * z), "#0A0E12")
        if z < 0.5:
            c = bez(a, (mid[0], mid[1] + 60 * z), b, n=3)[1]
            light(img, radial(c[0], c[1] + 26 * z, 330 * z, 1.1), "#FFD9A0", 0.75)
            paint(img, Mask((c[0] - 60, c[1] - 60, c[0] + 60, c[1] + 60), 5).dot(c[0], c[1] + 26 * z, 34 * z + 3), "#FFF2D6")
    # Wet asphalt: mirror each column about its contact line, smear it down, break it with ripples.
    ci = (contact * K)
    rows_ = np.arange(H, dtype=F32)[:, None]
    d = rows_ - ci[None, :]
    rip = (noise(rng, 9, 4, 0.55, cells_y=90) - 0.5)
    pers = np.clip((yy - vy) / 1300, 0, 1)
    sy = ci[None, :] - d * 0.92 + rip * 60 * K * pers
    sx = np.arange(W, dtype=F32)[None, :] + rip * 95 * K * pers
    refl = np.stack([ndimage.map_coordinates(img[..., k], [sy, sx], order=1, mode="nearest") for k in range(3)], -1)
    refl = blur(refl, 26, 2.2) * 0.65 + blur(refl, 80, 5) * 0.55
    puddle = smooth(0.30, 0.62, noise(rng, 4, 4, 0.5, cells_y=16))
    wet = refl * (0.36 + 0.55 * puddle)[..., None] + col("#0B1116") * 0.8
    speck = (g > 0.93) * (1 - puddle) * pers
    wet = wet * (1 + 1.1 * speck)[..., None]
    ground = np.clip((yy - contact[None, :]) * K + 0.5, 0, 1).astype(F32)
    img = paint(img, ground, wet)
    # Kerb lines.
    for s, off in ((-1, 0.30), (1, 0.30)):
        a, b = pt(s, 0.06, 0), pt(s, 1.2, 0)
        q = [(a[0] - s * 60 * 0.06, a[1]), (b[0] - s * 330, b[1] + 0), (b[0] - s * 306, b[1] + 0), (a[0] - s * 56 * 0.06, a[1])]
        shape(img, q, "#8C8A7C", 0.22, ss=3)
    # The one red umbrella.
    px, py, h = 700, 2560, 330
    fig = person(Mask((px - 260, py - 480, px + 260, py + 30), 4), px, py, h, 0.55, True)
    um = Mask((px - 260, py - 480, px + 260, py + 30), 4)
    ux, uy, rr = px + 37, py - 0.905 * h, 158
    fig.line([(ux, uy - 40), (ux, py - 0.60 * h)], 5).line([(px + 26, py - 0.68 * h), (ux + 5, py - 0.575 * h), (ux, py - 0.63 * h)], 15)
    dome = np.vstack([ellipse(ux, uy, rr, rr * 0.72, 0, 180, 360, 60)])
    scallop = []
    n = 6
    for i in range(n):
        x1, x0 = ux + rr - 2 * rr * i / n, ux + rr - 2 * rr * (i + 1) / n
        scallop.append(bez((x1, uy), ((x0 + x1) / 2, uy - 20), (x0, uy), n=14))
    um.poly(np.vstack([dome] + scallop))
    refm = np.maximum(fig.full(), um.full())
    ys = (2 * py * K - rows_ + rip * 26 * K).astype(F32)
    rf = ndimage.map_coordinates(refm, [np.broadcast_to(ys, (H, W)), np.arange(W, dtype=F32)[None, :] + rip * 60 * K], order=1)
    rfu = ndimage.map_coordinates(um.full(), [np.broadcast_to(ys, (H, W)), np.arange(W, dtype=F32)[None, :] + rip * 60 * K], order=1)
    paint(img, blur(rf, 12, 2) * (yy > py - 4), "#070B0E", 0.72)
    paint(img, blur(rfu, 16, 3) * (yy > py), "#A81E17", 0.62)
    paint(img, fig, "#080C10")
    hi = np.clip((ux - xx) / rr * 0.5 + (uy - yy) / rr * 0.8, 0, 1)
    paint(img, um, ramp(hi, ["#9E1B14", "#D7261E", "#F0554A"]))
    ribs = Mask((px - 260, py - 520, px + 260, py + 30), 4)
    for i in range(1, n):
        ribs.line(bez((ux, uy - rr * 0.72), (ux + (2 * i / n - 1) * rr * 0.86, uy - rr * 0.55), (ux + (2 * i / n - 1) * rr, uy - 1), n=24), 2.4)
    ribs.line([(ux, uy - rr * 0.70), (ux, uy - rr * 0.84)], 5)
    paint(img, ribs, "#7E130E", 0.85)
    # Rain: thin, slightly slanted, brighter where light is behind it.
    img = img * (0.28 + 0.72 * smooth(150, 1450, yy))[..., None]
    rain = Mask()
    for _ in range(1500):
        x, y = rng.uniform(-50, DW + 50), rng.uniform(-60, DH)
        ln = rng.uniform(26, 110)
        rain.line([(x, y), (x - ln * 0.10, y + ln)], rng.uniform(0.9, 2.1), v=rng.integers(60, 200))
    back = blur(img.mean(-1), 30)
    img = img + (rain.a * np.clip(0.015 + back * 0.55, 0, 0.35))[..., None] * col("#DCE6E6")
    splash = Mask()
    for _ in range(260):
        y = 2250 + 930 * rng.random() ** 1.2
        x = rng.uniform(0, DW)
        s = 0.3 + 1.0 * (y - 2100) / 1000
        splash.line(loop(ellipse(x, y, 13 * s, 3.8 * s, n=24)), 1.5, v=rng.integers(50, 170))
    paint(img, splash.a * ground * (1 - refm), "#C9D2CF", 0.45)
    return out(vign(img, 0.22, 1900), rng, 3.0)


def s_rooftop_cat(r, rng):
    img = vgrad(["#6E8791", "#A9B1A4", "#E2C79C", "#F0B983", "#E79C6B"], [0, 750, 1450, 1950, 2350])
    yy, xx = coords()
    g = grit(rng, 0.8)
    paint(img, disc(470, 1720, 175, 1.4), ramp(np.clip((yy - 1545) / 350, 0, 1), ["#FFF1CF", "#FCD9A2"]))
    for (x, y, w, h, c) in [(1050, 1330, 420, 12, "#DDCDA9"), (260, 1500, 380, 11, "#EBD1A2"), (820, 1700, 560, 13, "#F2CB95"), (240, 1880, 460, 12, "#F0C08C")]:
        paint(img, stratus(rng, x, y, w, h), c, 0.8)
    city_row(img, rng, 2480, (140, 420), (60, 130), "#CE9772", ["#F6D29B"], 0.07, (6, 8, 9, 13))
    city_row(img, rng, 2620, (200, 480), (90, 180), "#9C6A58", ["#F8D08B", "#FCE0AC"], 0.14, (8, 12, 12, 17), facet="#B17A62")
    paint(img, smooth(2100, 2560, yy) * 0.35, "#E3A074")
    city_row(img, rng, 2860, (240, 500), (150, 270), "#59413F", ["#FFD486", "#FBC26B", "#FFE8B8"], 0.24, (15, 22, 19, 28), kinds=["tank", "parapet", "flat", "tank"], facet="#6E4F48")
    paint(img, smooth(2420, 2860, yy) * 0.22, "#B0735A")
    # Our own roof: parapet, water tank, wires and the resident.
    dark = "#231D22"
    m = Mask()
    m.rect(-10, 2868, DW + 10, 2904).rect(-10, 2900, DW + 10, DH + 10)
    tx, ty, tw, th = 1165, 2868, 128, 250
    for s in (-0.86, -0.3, 0.3, 0.86):
        m.line([(tx + s * tw, ty), (tx + s * tw * 0.96, ty - 190)], 11)
    m.line([(tx - tw * 0.86, ty - 20), (tx + tw * 0.86, ty - 170)], 5).line([(tx + tw * 0.86, ty - 20), (tx - tw * 0.86, ty - 170)], 5)
    m.rect(tx - tw * 1.05, ty - 200, tx + tw * 1.05, ty - 184)
    m.rect(tx - tw, ty - 200 - th, tx + tw, ty - 190)
    m.poly([(tx - tw * 1.12, ty - 196 - th), (tx, ty - 196 - th - 104), (tx + tw * 1.12, ty - 196 - th)])
    m.line([(tx, ty - 290 - th), (tx, ty - 330 - th)], 5)
    ax = 180
    m.line([(ax, 2870), (ax, 2400)], np.array([9, 5]))
    for i, wd in enumerate([92, 78, 64, 50, 38]):
        m.line([(ax - wd, 2420 + i * 34 + 6), (ax + wd, 2420 + i * 34 - 6)], 4)
    paint(img, m, dark)
    hoop = Mask((tx - 160, 2300, tx + 160, 2700), 4)
    for i in range(4):
        hoop.rect(tx - tw, ty - 240 - i * 62, tx + tw, ty - 236 - i * 62)
    paint(img, hoop, "#4B3B3C", 0.9)
    rim = Mask((tx - 160, 2280, tx - 90, 2700), 4).rect(tx - tw, ty - 200 - th, tx - tw + 7, ty - 200)
    paint(img, rim, "#E79C6B", 0.7)
    paint(img, Mask((0, 2860, DW, 2880), 4).rect(-5, 2868, DW + 5, 2873), "#E79C6B", 0.65)
    wire = Mask((0, 2100, DW, 2900), 4)
    wa = bez((ax, 2440), (640, 2660), (tx - tw, ty - 200 - th + 30), n=90)
    wire.line(wa, 3)
    paint(img, wire, dark)
    bulbs = wa[8:-6:9]
    for x, y in bulbs:
        light(img, radial(x, y + 15, 40, 1.3), "#FFCF7E", 0.45)
    b = Mask((0, 2100, DW, 2900), 5)
    for x, y in bulbs:
        b.dot(x, y + 15, 9.5)
    paint(img, b, "#FFEBBE")
    cat_sit(img, 640, 2872, 215, dark, "#E79C6B")
    return out(paper(img, rng, 0.02, 0.02), rng, 3.0)


def cat_sit(img, x, y, h, color, rim=None):
    """A cat seen from behind, sitting, tail hanging over the edge."""
    u = h / 100
    m = Mask((x - 90 * u, y - 120 * u, x + 90 * u, y + 95 * u), 5)
    body = curve([(0, -78), (12, -72), (17, -58), (24, -36), (27, -14), (22, 0), (0, 2), (-22, 0), (-27, -14), (-24, -36), (-17, -58), (-12, -72)], 120, True)
    head = curve([(0, -100), (10, -99), (17.5, -91), (18, -80), (12, -71), (0, -68), (-12, -71), (-18, -80), (-17.5, -91), (-10, -99)], 90, True)
    ears = [[(-17.5, -88), (-17, -112), (-4, -98)], [(17.5, -88), (17, -112), (4, -98)]]
    tail = curve([(16, -4), (34, -2), (42, 16), (36, 40), (42, 60), (54, 62)], 60)
    for p in [body, head] + ears:
        m.poly(place(p, x, y, u))
    m.line(place(tail, x, y, u), np.linspace(10.5, 6.5, 60) * u)
    if rim:
        off = Mask((x - 90 * u, y - 120 * u, x + 90 * u, y + 95 * u), 5)
        for p in [body, head] + ears:
            off.poly(place(p, x - 1.6 * u, y - 0.8 * u, u))
        paint(img, off, rim, 0.9)
    paint(img, m, color)


def s_last_train(r, rng):
    img = flat("#000000")
    yy, xx = coords()
    deck, wl = 2090, 2420
    rail = 2070
    top = 1880
    m = Mask((0, top - 40, DW, rail + 20), 4)
    m.rect(-20, top, DW + 20, rail - 10, radius=0)
    paint(img, m, vgrad(["#23292C", "#14181A", "#0B0D0E"], [top, 1990, rail]))
    paint(img, Mask((0, top - 40, DW, rail), 4).rect(-20, top, DW + 20, top + 7), "#4A5356")
    paint(img, Mask((0, top - 40, DW, rail), 4).rect(-20, 2030, DW + 20, 2038), "#D7261E")
    cars = [-430, 330, 1090, 1850]
    glass, people, doors = Mask((0, top, DW, rail), 5), Mask((0, top, DW, rail), 5), Mask((0, top, DW, rail), 5)
    wy0, wy1 = 1918, 2002
    for c in cars:
        for k in range(4):
            a = c + 26 + k * 186
            glass.rect(a, wy0, a + 118, wy1, radius=9)
            doors.rect(a + 136, wy0 - 4, a + 154, 2056, radius=4).rect(a + 157, wy0 - 4, a + 175, 2056, radius=4)
    lamp = ramp(np.clip((yy - wy0) / (wy1 - wy0), 0, 1), ["#FFF2D2", "#FFDA9A", "#E8AE62"])
    paint(img, glass, lamp)
    paint(img, doors, vgrad(["#F3CE90", "#C58F4B", "#3A2A1A"], [wy0, wy1, 2056]))
    def rider(x, s, kind):
        y = wy1 + 6
        people.dot(x, y - 47 * s, 11.5 * s).poly(curve([(x - 21 * s, y), (x - 19 * s, y - 25 * s), (x - 7 * s, y - 35 * s), (x + 7 * s, y - 35 * s), (x + 19 * s, y - 25 * s), (x + 21 * s, y)], 40))
        if kind == "book":
            people.poly([(x + 14 * s, y - 24 * s), (x + 35 * s, y - 33 * s), (x + 37 * s, y - 16 * s), (x + 16 * s, y - 8 * s)])
        if kind == "bun":
            people.dot(x - 7 * s, y - 58 * s, 6 * s)
        if kind == "hat":
            people.rect(x - 15 * s, y - 55 * s, x + 15 * s, y - 51 * s).rect(x - 10 * s, y - 65 * s, x + 10 * s, y - 52 * s, radius=3)
        if kind == "strap":
            people.line([(x + 12 * s, y - 28 * s), (x + 27 * s, y - 60 * s), (x + 25 * s, wy0)], 5 * s)
        if kind == "phones":
            people.line(ellipse(x, y - 47 * s, 14 * s, 14 * s, 0, 195, 345, 20), 3.4 * s).dot(x - 12.5 * s, y - 46 * s, 4.6 * s).dot(x + 12.5 * s, y - 46 * s, 4.6 * s)
    for x, s, k in [(98, 1.0, "bun"), (470, 1.0, "book"), (624, 1.12, "strap"), (668, 0.92, ""), (1012, 1.0, "phones"), (1168, 0.98, "hat"), (1372, 1.05, "")]:
        rider(x, s, k)
    paint(img, people.full() * glass.full(), "#1C130C", 0.95)
    gaps = Mask((0, top, DW, rail), 4)
    for c in cars:
        gaps.rect(c - 7, top - 2, c + 7, rail - 8)
    paint(img, gaps, "#000000")
    und = Mask((0, 2050, DW, 2100), 4)
    for c in cars:
        for w in (110, 170, 590, 650):
            und.dot(c + w, 2068, 15)
    paint(img, und, "#0D0F10")
    # The bridge is only its lit edge and the piers that catch the window light.
    paint(img, Mask((0, deck - 10, DW, deck + 40), 4).rect(-9, deck - 4, DW + 9, deck + 30), vgrad(["#2C2C29", "#0D0E0E"], [deck - 4, deck + 30]))
    piers = Mask((0, deck, DW, wl + 10), 3)
    for x in (110, 520, 930, 1340):
        piers.poly([(x - 34, deck + 30), (x + 34, deck + 30), (x + 27, wl), (x - 27, wl)]).poly([(x - 64, deck + 28), (x + 64, deck + 28), (x + 34, deck + 56), (x - 34, deck + 56)])
    paint(img, piers, vgrad(["#1C1C1A", "#070808", "#030404"], [deck + 20, deck + 160, wl]))
    img = img + blur(np.clip(img - 0.3, 0, 2), 34) * 0.42
    src = img.copy()
    img = reflect(img, wl, 1.0, 20, rng, "#000000", [0.95, 0.72, 0.34, 0.05], 20)
    b = glitter(Mask(), rng, 720, wl + 6, DH, 1700, 2100, 120, (30, 200), (1.6, 8), 2.6)
    paint(img, b, "#000000", 0.62)
    paint(img, Mask((0, wl - 6, DW, wl + 6), 4).rect(-9, wl - 1, DW + 9, wl + 1.5), "#1E1A14")
    stars(img, rng, 90, 1700, size=0.8, gain=0.35, power=6)
    # Crush the noise floor so the sky is off pixels on OLED.
    img[: int(1700 * K)] = np.where(img[: int(1700 * K)] < 0.0025, 0, img[: int(1700 * K)])
    return out(img, rng, 0.0)


def s_night_owls(r, rng):
    """An apartment block after midnight; every lit window is somebody's evening."""
    yy, xx = coords()
    img = vgrad(["#141B20", "#1B252B", "#222E34"], [0, 1600, 3200])
    g = grit(rng, 0.8)
    course = np.zeros((H, W), F32)
    bh, bw = 24.0, 76.0
    row = np.floor(yy / bh)
    fx = (xx + (row % 2) * bw / 2) % bw
    fy = yy % bh
    course = np.clip(1 - np.minimum(np.minimum(fx, bw - fx), np.minimum(fy, bh - fy)) / 1.6, 0, 1)
    tone = np.random.default_rng(7).random((200, 40)).astype(F32)[row.astype(int) % 200, ((xx + (row % 2) * bw / 2) // bw).astype(int) % 40]
    img = img * (1 + 0.10 * (tone - 0.5) - 0.20 * course)[..., None]
    cols_x = [170, 445, 720, 995, 1270]
    ww, wh = 156, 214
    rows_y = [150 + i * 340 for i in range(9)]
    stories = {(3, 1): "curtain", (4, 3): "tv", (5, 0): "plants", (5, 2): "reader", (6, 1): "cat", (6, 4): "lamp", (7, 3): "guitar",
               (7, 0): "cook", (8, 2): "fairy", (8, 4): "telescope", (4, 0): "dim", (6, 2): "", (2, 4): "dim", (7, 2): ""}
    INK_ = "#1A120C"
    for i, y in enumerate(rows_y):
        for j, x in enumerate(cols_x):
            x0, y0, x1, y1 = x - ww / 2, y, x + ww / 2, y + wh
            s = stories.get((i, j), "")
            box = (x0 - 40, y0 - 30, x1 + 40, y1 + 60)
            frame = Mask(box, 4).rect(x0 - 11, y0 - 11, x1 + 11, y1 + 11)
            sill = Mask(box, 4).rect(x0 - 22, y1 + 9, x1 + 22, y1 + 24)
            paint(img, Mask(box, 4).rect(x0 - 15, y1 + 24, x1 + 24, y1 + 40), "#0A0F12", 0.55)
            paint(img, frame, "#39474C" if s else "#273238")
            paint(img, sill, "#4A585B" if s else "#303C41")
            pane = Mask(box, 4).rect(x0, y0, x1, y1)
            if not s:
                paint(img, pane, vgrad(["#0F161B", "#18232A"], [y0, y1]))
                gl = [(x0 + 20, y0), (x0 + 62, y0), (x0 + 8, y1), (x0, y1), (x0, y0 + 70)]
                paint(img, Mask(box, 4).poly(gl), "#2B3940", 0.35)
            elif s == "dim":
                paint(img, pane, vgrad(["#5B4427", "#8A6331"], [y0, y1]))
                paint(img, Mask(box, 4).rect(x0, y0, x1, y0 + 128), "#6D5230", 0.85)
            else:
                warm = ["#F9D48E", "#F0B25A"] if s not in ("tv", "telescope") else (["#5E8E9E", "#335967"] if s == "tv" else ["#2C3F4B", "#3A5360"])
                paint(img, pane, vgrad(warm, [y0, y1]))
                room = Mask(box, 5)
                acc = Mask(box, 5)
                acc_c = "#D7261E"
                if s == "curtain":
                    for k in range(6):
                        room.poly([(x0 + k * 15, y0), (x0 + k * 15 + 9, y0), (x0 + k * 13 + 6, y1), (x0 + k * 13, y1)])
                    paint(img, Mask(box, 4).rect(x0, y0, x0 + 84, y1), "#D9893F", 0.9)
                    paint(img, room, "#B36B2D", 0.8)
                    room = Mask(box, 5)
                    person(room, x1 - 32, y1 + 80, 215)
                elif s == "tv":
                    room.dot(x - 32, y1 - 64, 21).poly(ellipse(x - 32, y1 - 4, 40, 44, 0, 180, 360)).rect(x0, y1 - 28, x1 - 30, y1, radius=0)
                    room.dot(x + 22, y1 - 56, 18).poly(ellipse(x + 22, y1 - 4, 34, 38, 0, 180, 360))
                    acc_c = "#CFE8EA"
                    acc.rect(x + 34, y0 + 40, x1 - 6, y0 + 86, radius=3)
                elif s == "plants":
                    for px, ph, n in [(x - 46, 60, 7), (x + 2, 98, 9), (x + 48, 48, 7)]:
                        room.poly([(px - 17, y1 - 30), (px + 17, y1 - 30), (px + 12, y1), (px - 12, y1)])
                        for q in range(n):
                            a = np.deg2rad(-90 + (q - (n - 1) / 2) * 19)
                            tip = (px + np.cos(a) * ph * 0.62, y1 - 30 + np.sin(a) * ph)
                            c_ = bez((px, y1 - 28), (px + np.cos(a) * ph * 0.2, y1 - 30 + np.sin(a) * ph * 0.7), tip, n=14)
                            room.line(c_, 9 * np.sin(np.linspace(0.12, 3.0, 14)) + 1)
                    room.line([(x - 30, y0), (x - 30, y0 + 36)], 2)
                    room.poly(ellipse(x - 30, y0 + 48, 20, 16, 0, 0, 180)).line(bez((x - 44, y0 + 50), (x - 58, y0 + 74), (x - 50, y0 + 100), n=16), 4).line(bez((x - 18, y0 + 50), (x - 6, y0 + 72), (x - 14, y0 + 92), n=16), 4)
                elif s == "reader":
                    room.line([(x + 50, y1), (x + 50, y0 + 66)], 4).poly([(x + 28, y0 + 84), (x + 38, y0 + 50), (x + 62, y0 + 50), (x + 72, y0 + 84)])
                    room.dot(x - 22, y1 - 96, 19).poly(curve([(x - 58, y1), (x - 50, y1 - 54), (x - 26, y1 - 78), (x - 6, y1 - 66), (x + 8, y1 - 30), (x + 12, y1)], 50)).poly([(x0, y1), (x0, y1 - 92), (x0 + 24, y1 - 100), (x0 + 32, y1)])
                    acc.poly([(x - 8, y1 - 50), (x + 14, y1 - 62), (x + 18, y1 - 34), (x - 4, y1 - 22)]).poly([(x + 14, y1 - 62), (x + 34, y1 - 54), (x + 36, y1 - 28), (x + 18, y1 - 34)])
                elif s == "cat":
                    pass
                elif s == "lamp":
                    room.line([(x - 26, y1), (x - 26, y1 - 74)], 5).poly([(x - 58, y1 - 72), (x - 44, y1 - 116), (x - 8, y1 - 116), (x + 6, y1 - 72)]).rect(x - 46, y1 - 6, x - 6, y1)
                    room.rect(x + 22, y1 - 26, x + 66, y1 - 16).rect(x + 26, y1 - 38, x + 60, y1 - 28).rect(x + 20, y1 - 14, x + 64, y1)
                    acc.rect(x + 26, y1 - 38, x + 60, y1 - 28)
                elif s == "cook":
                    person(room, x - 18, y1 + 92, 226)
                    room.line([(x - 4, y1 - 62), (x + 34, y1 - 44)], 11).poly([(x + 26, y1 - 40), (x + 70, y1 - 40), (x + 64, y1 - 18), (x + 32, y1 - 18)]).rect(x0, y1 - 14, x1, y1)
                    for q in (38, 52):
                        room.line(bez((x + q, y1 - 52), (x + q + 10, y1 - 74), (x + q, y1 - 98), n=16), np.linspace(1, 3.4, 16))
                elif s == "guitar":
                    room.dot(x + 4, y1 - 104, 19).poly(curve([(x - 38, y1), (x - 34, y1 - 58), (x - 10, y1 - 84), (x + 18, y1 - 84), (x + 40, y1 - 56), (x + 44, y1)], 50))
                    acc_c = "#A34A1E"
                    acc.poly(ellipse(x + 14, y1 - 26, 30, 24, -16)).poly(ellipse(x - 14, y1 - 36, 20, 17, -16)).line([(x - 20, y1 - 40), (x - 72, y1 - 66)], 7)
                elif s == "fairy":
                    c_ = np.vstack([bez((x0, y0 + 22), (x - 34, y0 + 74), (x, y0 + 30), n=20), bez((x, y0 + 30), (x + 36, y0 + 74), (x1, y0 + 20), n=20)])
                    room.line(c_, 2.4)
                    acc_c = "#FFFBEA"
                    for q in c_[2::4]:
                        acc.dot(q[0], q[1] + 7, 5.4)
                    room.dot(x - 24, y1 - 74, 18).dot(x + 24, y1 - 82, 18)
                    room.poly(curve([(x - 58, y1), (x - 50, y1 - 40), (x - 24, y1 - 58), (x + 2, y1 - 42), (x + 8, y1)], 40)).poly(curve([(x - 6, y1), (x, y1 - 46), (x + 24, y1 - 66), (x + 50, y1 - 46), (x + 58, y1)], 40))
                elif s == "telescope":
                    room.line([(x - 30, y1 - 70), (x + 44, y1 - 132)], np.array([13, 21])).line([(x + 2, y1 - 94), (x - 22, y1)], 4).line([(x + 2, y1 - 94), (x + 26, y1)], 4)
                    room.dot(x - 50, y1 - 92, 18).poly(curve([(x0, y1), (x0, y1 - 60), (x - 50, y1 - 76), (x - 26, y1 - 58), (x - 20, y1)], 40))
                clip = pane.full()
                paint(img, room.full() * clip, INK_ if s not in ("tv", "telescope") else "#10222B", 0.94)
                paint(img, acc.full() * clip, acc_c)
            bars = Mask(box, 4).rect(x - 3, y0, x + 3, y1).rect(x0, y0 + 66, x1, y0 + 71)
            if s != "cat":
                paint(img, bars, "#39474C" if s else "#273238")
            else:
                paint(img, Mask(box, 4).rect(x0, y0 + 66, x1, y0 + 71), "#39474C")
            if s and s != "dim":
                spill = radial(x, y1 + 40, 190, 1.8, 0.8, 1.0) * (1 - Mask(box, 2).rect(x0 - 11, y0 - 11, x1 + 11, y1 + 11).full())
                light(img, spill, "#F0B25A" if s not in ("tv", "telescope") else "#5E8E9E", 0.045)
                if s == "cat":
                    cat_sit(img, x + 8, y1 + 10, 122, "#0E0A08")
    pipe = Mask((560, 0, 620, DH), 3).rect(577, -5, 590, DH + 5)
    for y in range(120, 3200, 420):
        pipe.rect(572, y, 595, y + 12)
    shadow(img, pipe, 9, 4, 5, 0.5)
    paint(img, pipe, "#2C383D")
    fade = 1 - 0.45 * (1 - smooth(200, 1500, yy))
    return out(img * fade[..., None], rng, 3.0)


def s_crossing(r, rng):
    """Straight down on a wet zebra crossing: a crowd of dark umbrellas and one red one."""
    yy, xx = coords()
    g = grit(rng, 0.7)
    asphalt = 0.5 + 0.22 * (noise(rng, 4, 4) - 0.5)
    img = ramp(np.clip(asphalt * 0.9 + (g - 0.5) * 0.30, 0, 1), ["#8E9695", "#A4ABA8", "#B7BCB7"])
    a = np.deg2rad(-14)
    u = (xx - 720) * np.cos(a) + (yy - 2280) * np.sin(a)
    v = -(xx - 720) * np.sin(a) + (yy - 2280) * np.cos(a)
    pitch, bar = 214.0, 112.0
    f = (u + 40) % pitch
    edge = np.clip(np.minimum(f, bar - f) * K + 0.5, 0, 1) * np.clip((610 - np.abs(v)) * K + 0.5, 0, 1)
    wear = noise(rng, 26, 4, 0.6)
    worn = np.clip(1.12 - smooth(0.70, 0.95, wear) * 0.55 - (g > 0.955) * 0.4, 0, 1)
    paint(img, edge * worn, "#F2F0E8")
    stop = np.clip((26 - np.abs(v + 770)) * K, 0, 1) * worn
    paint(img, stop, "#F2F0E8")
    wet = smooth(0.52, 0.72, noise(rng, 3, 4, 0.5))
    paint(img, wet * 0.10, "#5E6A6C")
    drops = Mask()
    for _ in range(170):
        x, y = rng.uniform(0, DW), rng.uniform(0, DH)
        rr = rng.uniform(4, 13)
        drops.line(loop(ellipse(x, y, rr, rr, n=24)), 1.3, v=rng.integers(60, 190))
    paint(img, drops, "#F2F0E8", 0.40)
    people = [(300, 2010, 118, 10), (610, 2240, 124, 28), (1080, 1905, 112, 5), (930, 2420, 128, 40), (420, 2560, 122, 18), (1270, 2290, 120, 33),
              (180, 2360, 112, 2), (760, 2760, 130, 12), (1190, 2700, 122, 22), (760, 1935, 108, 15), (70, 2790, 120, 30)]
    tones = ["#23282B", "#31383B", "#1C2022", "#3D4648", "#2A2F32"]
    hot = 3
    for i, (x, y, rad, rt) in enumerate(people):
        n = 8
        def canopy(cx, cy, r_, k=1.0):
            pts = []
            for q in range(n):
                a0, a1 = np.deg2rad(rt + 360 * q / n), np.deg2rad(rt + 360 * (q + 1) / n)
                p0, p1 = (cx + np.cos(a0) * r_, cy + np.sin(a0) * r_), (cx + np.cos(a1) * r_, cy + np.sin(a1) * r_)
                am = (a0 + a1) / 2
                pts.append(bez(p0, (cx + np.cos(am) * r_ * 0.86, cy + np.sin(am) * r_ * 0.86), p1, n=16))
            return np.vstack(pts)
        shoe = Mask((x - 200, y - 200, x + 240, y + 240), 5)
        for s in (-1, 1):
            shoe.poly(ellipse(x + s * 20 + 14, y + rad * (0.90 if (s > 0) == (i % 2 == 0) else 0.70), 12, 25, 6 * s))
        paint(img, shoe, "#1B1D1E")
        sm = Mask().poly(canopy(x + 58, y + 78, rad * 0.98)).a
        paint(img, blur(sm, 13), "#2A3236", 0.50)
        c = "#D7261E" if i == hot else tones[i % 5]
        cm = Mask((x - 200, y - 200, x + 200, y + 200), 5).poly(canopy(x, y, rad))
        paint(img, cm, c)
        for q in range(n):
            a0, a1 = np.deg2rad(rt + 360 * q / n), np.deg2rad(rt + 360 * (q + 1) / n)
            am = (a0 + a1) / 2
            lit = np.cos(am - np.deg2rad(230))
            tri = np.vstack([[(x, y)], bez((x + np.cos(a0) * rad, y + np.sin(a0) * rad), (x + np.cos(am) * rad * 0.86, y + np.sin(am) * rad * 0.86), (x + np.cos(a1) * rad, y + np.sin(a1) * rad), n=14)])
            shape(img, tri, "#FFFFFF" if lit > 0 else "#000000", 0.15 * abs(lit) if lit > 0 else 0.26 * abs(lit))
        rib = Mask((x - 200, y - 200, x + 200, y + 200), 5)
        for q in range(n):
            a0 = np.deg2rad(rt + 360 * q / n)
            rib.line([(x, y), (x + np.cos(a0) * rad, y + np.sin(a0) * rad)], 2.0)
            rib.dot(x + np.cos(a0) * rad, y + np.sin(a0) * rad, 3)
        paint(img, rib, "#FFFFFF", 0.20)
        paint(img, Mask((x - 20, y - 20, x + 20, y + 20), 6).dot(x, y, 7), "#E8E6DE")
    return out(vign(img, 0.10), rng, 3.0)


# --------------------------------------------------------------------------------------------
# Zen
# --------------------------------------------------------------------------------------------

def washi(img, rng, count=260, tone="#B9AA8C"):
    """Handmade paper: long pale fibres laid at random."""
    m = Mask()
    for _ in range(count):
        x, y, a, ln = rng.uniform(0, DW), rng.uniform(0, DH), rng.uniform(0, TAU), rng.uniform(40, 190)
        b = a + rng.uniform(-0.9, 0.9)
        m.line(bez((x, y), (x + np.cos(a) * ln * 0.5, y + np.sin(a) * ln * 0.5), (x + np.cos(a) * ln * 0.5 + np.cos(b) * ln * 0.5, y + np.sin(a) * ln * 0.5 + np.sin(b) * ln * 0.5), n=14),
               rng.uniform(1.0, 2.2), v=rng.integers(40, 200))
    paint(img, m, tone, 0.24)
    return paper(img, rng, 0.055, 0.045)


def seal(img, x, y, s, rng, color="#C5281C"):
    """A carved vermilion stamp; the mark is the dot matrix X, not a character."""
    m = Mask((x - s, y - s, x + s, y + s), 6)
    m.poly(hand(curve([(x - s * .5, y - s * .5), (x, y - s * .52), (x + s * .5, y - s * .5), (x + s * .52, y), (x + s * .5, y + s * .5), (x, y + s * .51), (x - s * .5, y + s * .5), (x - s * .51, y)], 80, True), rng, s * 0.012))
    cut = Mask((x - s, y - s, x + s, y + s), 6)
    for i in range(7):
        for j in range(7):
            if i == j or i + j == 6:
                cut.dot(x + (i - 3) * s * 0.112, y + (j - 3) * s * 0.112, s * 0.047)
    full = m.full() * (1 - cut.full())
    worn = np.clip(1.1 - 0.8 * smooth(0.80, 1.0, noise(rng, 110, 3)), 0, 1)
    paint(img, full * worn, color, 0.93)


def brush_ring(rng, cx, cy, radius, start, sweep, width):
    """One loaded brush stroke round a circle. Coordinates run along and across the stroke, so each
    bristle leaves its own track, thins as the ink runs out and lifts off at its own moment."""
    yy, xx = coords()
    dx, dy = xx - cx, yy - cy
    rho = np.sqrt(dx ** 2 + dy ** 2)
    t = ((np.rad2deg(np.arctan2(dy, dx)) - start) % 360) / sweep
    k = np.linspace(0, 1.12, 400)
    r_t = radius * (1 + 0.020 * np.sin(k * 5.2 + 0.6) - 0.055 * k + wobble(rng, 400, 7, 0.006))
    w_t = width * (0.62 + 0.50 * smooth(0, 0.10, k) - 0.16 * smooth(0.10, 0.45, k) + 0.10 * np.sin(k * 7) - 0.34 * smooth(0.62, 1.08, k))
    edge = (noise(rng, 34, 3) - 0.5) * 7
    s = (rho + edge - np.interp(t, k, r_t).astype(F32)) / np.interp(t, k, w_t).astype(F32)
    ny, nx = 512, 1200
    b = 0.50 * value_noise(ny, nx, 22, rng, 150) + 0.32 * value_noise(ny, nx, 9, rng, 46) + 0.18 * value_noise(ny, nx, 160, rng, 220)
    lo, hi = np.percentile(b, [1, 99])
    b = np.clip((b - lo) / (hi - lo), 0, 1)
    track = value_noise(ny, 1, 1, rng, 90)[:, 0]
    si = np.clip((s * 0.5 + 0.5), 0, 1) * (ny - 1)
    bristle = ndimage.map_coordinates(b, [si, np.clip(t, 0, 1.12) / 1.12 * (nx - 1)], order=1)
    lift = 0.90 + 0.16 * np.interp(si, np.arange(ny), track)
    dry = -0.10 + 0.20 * smooth(0.05, 0.40, t) + 0.20 * smooth(0.35, 0.65, t) + 0.44 * smooth(0.55, 1.02, t) + 0.24 * np.abs(s) ** 3 * smooth(0.05, 0.3, t)
    a = smooth(dry - 0.08, dry + 0.08, bristle)
    a *= np.clip((1 - np.abs(s)) * width * 0.5 * K + 0.5, 0, 1) * np.clip((lift - t) * sweep / 57.3 * radius * K / 7, 0, 1)
    cap = np.clip((t * sweep / 57.3 * radius - width * 0.42 * np.abs(s) ** 2.4) * K / 2, 0, 1)
    pool = 0.985 + 0.015 * bristle - 0.05 * smooth(0.10, 0.45, t) * (1 - bristle)
    return (a * cap * np.clip(pool, 0, 1)).astype(F32), t, s


def splatter(rng, cx, cy, count, spread, rmax, angle=None):
    m = Mask()
    for _ in range(count):
        a = rng.uniform(0, TAU) if angle is None else angle + rng.normal(0, 0.35)
        d = spread * rng.random() ** 0.6
        rr = rmax * rng.random() ** 3 + 1.2
        x, y = cx + np.cos(a) * d, cy + np.sin(a) * d
        m.poly(ellipse(x, y, rr * rng.uniform(1, 1.7), rr, np.rad2deg(a), n=20))
    return m


def s_enso(r, rng):
    dark = r.p.get("dark", False)
    img = flat("#EFE9DC") if not dark else flat("#000000")
    if not dark:
        img = washi(img, rng)
    cx, cy, rad = 720, 1890, 452
    a, t, s = brush_ring(rng, cx, cy, rad, 118, 338, 104)
    ink = r.p.get("ink", "#17161A")
    paint(img, a, ink, 0.99)
    p0 = np.deg2rad(118)
    dots_ = splatter(rng, cx + np.cos(p0) * rad, cy + np.sin(p0) * rad, 26, 210, 9)
    paint(img, dots_, ink, 0.9)
    p1 = np.deg2rad(118 + 338)
    paint(img, splatter(rng, cx + np.cos(p1) * rad * 0.97, cy + np.sin(p1) * rad * 0.97, 14, 170, 6, p1 + np.pi / 2), ink, 0.85)
    if not dark:
        seal(img, 1130, 2560, 92, rng)
        return out(vign(img, 0.08), rng, 2.5)
    return out(img, rng, 0.0)


def s_seigaiha(r, rng):
    img = vgrad(["#8FA3AE", "#CFD2C8", "#EDE6D6", "#F0E8D6", "#EFE4CE"], [0, 330, 900, 1500, 2100])
    yy, xx = coords()
    sun = disc(1010, 1610, 236, 1.6)
    baren = noise(rng, 60, 3, 0.6, cells_y=30)
    paint(img, sun * (0.90 + 0.10 * baren), ramp(np.clip((yy - 1370) / 480, 0, 1), ["#CB3A2B", "#D7563F", "#E28C6C"]))
    R_ = 122.0
    tone = np.random.default_rng(int(rng.integers(1 << 30)))
    crest = lambda x: 2030 - 175 * np.sin((x - 60) / 1440 * 3.4 + 0.25) + 46 * np.sin(x / 210.0)
    pal = ["#16314A", "#1F4460", "#2D5C79", "#46788F", "#6D97A5", "#96B2B5"]
    paper_c = "#F1E9D8"
    j = 0
    y = 1700.0
    while y < DH + R_:
        for i in range(-1, 8):
            x = i * 2 * R_ + (R_ if j % 2 else 0)
            if y < crest(x):
                continue
            depth = np.clip((y - crest(x)) / 1150, 0, 1)
            k = int(np.clip(4.8 - 4.6 * depth + tone.normal(0, 0.75), 0, 5))
            box = (x - R_ - 2, y - R_ - 2, x + R_ + 2, y + 6)
            base = Mask(box, 4).dot(x, y, R_)
            paint(img, base, paper_c)
            m = Mask(box, 4)
            for f0, f1 in ((0.945, 0.775), (0.715, 0.555), (0.495, 0.345), (0.285, 0.0)):
                m.dot(x, y, R_ * f0, 255)
                if f1:
                    m.dot(x, y, R_ * f1, 0)
            paint(img, m, pal[k], (0.86 + 0.14 * baren))
        y += R_ / 2
        j += 1
    return out(washi(img, rng, 180, "#D8CDB4"), rng, 3.0)


def s_sumi_peaks(r, rng):
    img = washi(vgrad(["#EFEBE1", "#F1EDE3", "#ECE7DB"], [0, 1500, 3200]), rng, 200)
    yy, xx = coords()
    paint(img, disc(1015, 1390, 104, 2.0) * (0.88 + 0.12 * noise(rng, 40, 3)), "#C9301F", 0.92)
    cx = columns()
    ink = "#1B1E22"

    def peaks(items, tone, fall, rough, texture):
        h = np.zeros(W)
        for c, w, hh, sk in items:
            u = (cx - c) / w
            u = np.where(u > 0, u * (1 + sk), u * (1 - sk))
            h = np.maximum(h, hh * np.clip(1 - np.abs(u) ** 2.3, 0, 1) ** 0.62)
        n = fbm1(rng, W, 14, 6, 0.55)
        line = 2700 - h * (1 + rough * (n - 0.5)) - 140 * np.clip(h / 200, 0, 1)
        bleed = (noise(rng, 30, 4, 0.6) - 0.5)
        d = yy - line[None, :].astype(F32) + bleed * 16
        body = np.clip(d * K / 3.0, 0, 1)
        # Ink is loaded at the crest and washes out to bare paper; the strokes run down the rock.
        wash_ = np.exp(-np.clip(d, 0, None) / (fall * (0.7 + 0.6 * np.clip(h / 900, 0, 1))[None, :]))
        streak = noise(rng, 58, 4, 0.6, cells_y=26)
        side = np.clip(np.gradient(ndimage.gaussian_filter1d(line, 22 * K)) * K * 0.30, -1, 1)[None, :]
        cun = smooth(0.50 - 0.18 * side, 0.78, streak) * texture
        rim = np.exp(-np.clip(d, 0, None) / 13) * 0.45
        body = body * np.clip(h / 160, 0, 1)[None, :].astype(F32)
        a = body * np.clip(wash_ * (tone + 0.55 * tone * cun + 0.30 * tone * side) + rim * tone * wash_, 0, 0.97)
        fog = smooth(1960, 2430, yy + bleed * 220)
        paint(img, (a * (1 - fog)).astype(F32), ink)

    peaks([(300, 270, 660, 0.1), (560, 210, 470, -0.2), (1240, 330, 600, 0.0), (900, 260, 380, 0.1)], 0.24, 420, 0.10, 0.4)
    peaks([(120, 190, 560, 0.15), (1080, 200, 700, 0.12), (1330, 170, 520, -0.1), (820, 150, 330, 0.1)], 0.48, 360, 0.10, 0.9)
    peaks([(330, 170, 860, -0.10), (560, 120, 520, 0.2), (60, 150, 330, 0.0), (1420, 170, 400, 0.0)], 0.86, 400, 0.12, 1.2)
    # Still water: a fisherman's boat and its dry brush reflection.
    x, y = 960, 2790
    b = Mask((x - 260, y - 260, x + 330, y + 60), 5)
    b.poly(np.vstack([bez((x - 150, y - 26), (x - 60, y + 26), (x + 60, y + 24), (x + 168, y - 34), n=50), bez((x + 168, y - 34), (x + 50, y + 2), (x - 60, y + 2), (x - 150, y - 26), n=50)]))
    b.poly([(x - 22, y + 2), (x - 26, y - 44), (x - 8, y - 66), (x + 10, y - 44), (x + 18, y + 2)])
    b.poly([(x - 46, y - 58), (x - 8, y - 92), (x + 28, y - 56)])
    b.line(bez((x + 8, y - 34), (x + 110, y - 150), (x + 226, y - 178), n=30), np.linspace(4, 1.4, 30))
    b.line([(x + 226, y - 178), (x + 228, y + 6)], 1.3)
    paint(img, b, ink, 0.93)
    w = Mask((500, y - 10, DW, y + 260), 4)
    for i in range(12):
        yy_ = y + 26 + i * 11 + rng.uniform(-3, 3)
        ln = rng.uniform(60, 200) * (1 - i / 16)
        c = x + rng.normal(0, 40)
        w.line(np.linspace((c - ln, yy_), (c + ln, yy_ + rng.uniform(-3, 3)), 20), 4.2 * np.sin(np.linspace(0.1, 3.0, 20)) + 0.6)
    paint(img, w.full() * smooth(0.30, 0.60, noise(rng, 70, 3)), ink, 0.42)
    seal(img, 240, 2850, 74, rng)
    return out(img, rng, 2.5)


def ell_dist(x, y, cx, cy, rx, ry, deg):
    a = np.deg2rad(deg)
    u, v = (x - cx) * np.cos(a) + (y - cy) * np.sin(a), -(x - cx) * np.sin(a) + (y - cy) * np.cos(a)
    k0 = np.sqrt((u / rx) ** 2 + (v / ry) ** 2)
    k1 = np.sqrt((u / rx ** 2) ** 2 + (v / ry ** 2) ** 2) + 1e-6
    return k0 * (k0 - 1) / k1, k0, u, v


def s_sand_garden(r, rng):
    """Raked gravel as a real height field under one low light, with three stones set in it."""
    yy, xx = coords()
    pitch, rings = 38.0, 6
    stones = [(905, 2300, 208, 150, -14), (1105, 2560, 104, 78, 24), (430, 2790, 84, 66, 8)]
    lob = (noise(rng, 5, 3) - 0.5)
    d = np.full((H, W), 1e6, F32)
    info = []
    for (cx, cy, rx, ry, a) in stones:
        q, k0, u, v = ell_dist(xx, yy, cx, cy, rx, ry, a)
        info.append((q + lob * 34, k0 + lob * 0.22, u, v))
        d = np.minimum(d, q)
    zone = pitch * rings
    base = yy + 34 * np.sin(xx / 390.0 + 0.6) + 15 * np.sin(xx / 170.0)
    phase = np.where(d < zone, d, base) / pitch
    f = np.abs((phase % 1) - 0.5) * 2
    h = (1 - (1 - f) ** 1.8) * 8.0
    calm = 0.24 + 0.76 * smooth(600, 1950, yy)
    rim = np.exp(-((d - zone) / 9) ** 2) * 5
    g1, g2 = grit(rng, 1.0), grit(rng, 0.5)
    h = (h * calm + rim) + (g1 - 0.5) * 1.6
    h = ndimage.gaussian_filter(h, 1.6 * K)
    gy, gx = np.gradient(h)
    gy, gx = gy * K, gx * K
    lum = np.clip(0.60 - 1.15 * (gx * 0.55 + gy * 0.83), 0, 1)
    lum = np.clip(lum + (g2 - 0.5) * 0.13 - 0.05 * smooth(1200, 3200, yy), 0, 1)
    img = ramp(lum, ["#8F7F68", "#C3B297", "#E3D8C3", "#F5EFE1", "#FFFDF6"], [0, 0.3, 0.58, 0.8, 1])
    for (cx, cy, rx, ry, a), (q, k, u, v) in zip(stones, info):
        s = Mask().poly(ellipse(cx + rx * 0.38, cy + ry * 0.52, rx * 1.02, ry * 0.96, a)).a
        paint(img, blur(s, rx * 0.085), "#4A4031", 0.62)
        paint(img, np.exp(-np.clip(q, 0, None) / 15) * (q > -4), "#3A3226", 0.45)
    for (cx, cy, rx, ry, a), (q, k, u, v) in zip(stones, info):
        inside = np.clip(-q * K / 1.2 + 0.5, 0, 1)
        z = np.sqrt(np.clip(1 - np.clip(k, 0, 1) ** 2.4, 0, 1)) * min(rx, ry) * 0.95
        rough = noise(rng, 16, 5, 0.6)
        facet = np.abs(noise(rng, 7, 3) - 0.5) * 2
        z = z + (rough - 0.5) * rx * 0.13 + facet * rx * 0.12
        z = ndimage.gaussian_filter(z, 1.2 * K)
        zy, zx = np.gradient(z)
        n = np.stack([-zx * K, -zy * K, np.ones_like(z)], -1)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        l = np.array([-0.50, -0.62, 0.60], F32)
        l /= np.linalg.norm(l)
        lam = np.clip(n @ l, 0, 1)
        lam = np.clip(lam * 1.05 + (g2 - 0.5) * 0.16, 0, 1)
        rock = ramp(lam, ["#1E2224", "#3C4142", "#6B6F6B", "#A6A69B", "#D8D5C6"])
        paint(img, inside, rock)
        moss = smooth(0.52, 0.72, noise(rng, 12, 4, 0.6) * 0.75 + 0.35 * smooth(0.62, 1.0, k)) * smooth(0.55, 0.85, k) * smooth(-0.35, 0.35, v / ry + 0.5 * (rough - 0.5))
        green = ramp(np.clip(lam * 0.9 + (g1 - 0.5) * 0.7, 0, 1), ["#1F2A14", "#46582A", "#7F8F48"])
        paint(img, (inside * moss).astype(F32), green, 0.92)
    return out(vign(img, 0.06), rng, 1.5)


def leaf(base, tip, width, bend=0.0, n=40, power=0.85, belly=0.42):
    """A pointed leaf between two points: outline and midrib, bent sideways by `bend` of its length."""
    base, tip = np.asarray(base, np.float64), np.asarray(tip, np.float64)
    d = tip - base
    ln = np.hypot(*d)
    nrm = np.array([-d[1], d[0]]) / (ln + 1e-9)
    mid = bez(base, base + d * 0.5 + nrm * bend * ln, tip, n=n)
    t = np.linspace(0, 1, n)
    skew = t ** (np.log(0.5) / np.log(belly))
    w = width / 2 * np.sin(np.pi * skew) ** power
    nn = normals(mid)
    return np.vstack([mid + nn * w[:, None], (mid - nn * w[:, None])[::-1]]), mid


def koi(img, rng, spine, L, patches, base, spots=None, seed_shift=0):
    """A carp from above: tapered body on a bent spine, translucent fins, markings that wrap it."""
    c = curve(spine, 200)
    seg = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
    c = np.stack([np.interp(np.linspace(0, seg[-1], 200), seg, c[:, k]) for k in (0, 1)], 1)
    nn, t = normals(c), np.linspace(0, 1, 200)
    tang = np.stack([nn[:, 1], -nn[:, 0]], 1)
    prof = CubicSpline([0, 0.03, 0.10, 0.20, 0.36, 0.55, 0.75, 0.90, 1.0], [0.0, 0.36, 0.68, 0.90, 1.0, 0.82, 0.48, 0.24, 0.20])(t) * L * 0.112
    body = np.vstack([c + nn * prof[:, None], (c - nn * prof[:, None])[::-1]])
    at = lambda f: (c[int(f * 199)], nn[int(f * 199)], tang[int(f * 199)], prof[int(f * 199)])
    lo, hi = body.min(0) - L * 0.55, body.max(0) + L * 0.55
    box = (*lo, *hi)
    fins, rays = Mask(box, 3), Mask(box, 4)

    def fin(f, side, ln, spread, sweep, k=9):
        p, n_, tg, w = at(f)
        root = p + n_ * side * w * 0.80
        a0 = np.arctan2(*(n_ * side)[::-1])
        back = np.arctan2(*(tg)[::-1])
        da = (back - a0 + np.pi) % TAU - np.pi
        pts = []
        for q in np.linspace(0, 1, 14):
            a = a0 + da * (sweep + spread * q)
            r_ = ln * (0.72 + 0.34 * np.sin(np.pi * (0.25 + 0.6 * q))) * (1 - 0.25 * q)
            pts.append(root + np.array([np.cos(a), np.sin(a)]) * r_)
        o = np.vstack([[root], curve(pts, 50), [root + tg * w * 0.45]])
        fins.poly(o)
        for q in pts[::1]:
            rays.line(np.array([root, root + (q - root) * 0.94]), np.array([2.4, 0.9]))

    for s in (-1, 1):
        fin(0.235, s, L * 0.185, 0.52, 0.16)
        fin(0.52, s, L * 0.105, 0.42, 0.34)
    p, n_, tg, w = at(0.985)
    for s in (-1, 1):
        a = p + tg * L * 0.10 + n_ * s * L * 0.060
        tip = p + tg * L * 0.27 + n_ * s * L * (0.085 + 0.03 * rng.random())
        inner = p + tg * L * 0.135 + n_ * s * L * 0.012
        o = np.vstack([bez(p + n_ * s * w * 0.9, a, tip, n=26), bez(tip, inner + tg * L * 0.05, inner, n=22), [p]])
        fins.poly(o)
        for q in np.linspace(0.15, 0.95, 7):
            e = tip * q + inner * (1 - q)
            rays.line(bez(p, (p + e) / 2 + n_ * s * L * 0.012 * q, e, n=12), np.linspace(2.4, 0.8, 12))
    b = Mask(box, 4).poly(body)
    full, ff = b.full(), fins.full()
    shadow(img, np.maximum(full, ff * 0.55), 46, 74, 15, 0.50, "#020B0B")
    paint(img, ff, blend(base, "#FFFFFF", 0.3), 0.50)
    paint(img, rays, "#FFFFFF", 0.42)
    paint(img, full, base)
    yy, xx = coords()
    warp = noise(rng, 13, 4, 0.55)
    win = b.window
    for color, blobs in patches:
        f = np.full((b.h, b.w), 1e9, F32)
        for ft, off, rr in blobs:
            p, n_, _, w = at(ft)
            q = p + n_ * off * w
            f = np.minimum(f, np.sqrt((xx[win] - q[0]) ** 2 + (yy[win] - q[1]) ** 2) - rr * L)
        a = np.zeros((H, W), F32)
        a[win] = np.clip((-f + (warp[win] - 0.5) * L * 0.13) * K / 1.6 + 0.5, 0, 1)
        paint(img, a * full, color)
    # Rounded by light: darker flanks, a soft ridge of highlight along the back.
    core = blur(full, L * 0.026)
    paint(img, full * np.clip(1 - core, 0, 1) ** 1.2, "#2B2420", 0.75)
    scale_m = Mask(box, 4)
    for i in range(34, 176, 4):
        w = prof[i]
        k = max(2, int(w / (L * 0.017)))
        for j in range(-k, k + 1):
            o = (j + 0.5 * ((i // 4) % 2)) / k
            if abs(o) < 0.86:
                q = c[i] + nn[i] * o * w
                r_ = L * 0.0125
                a0 = np.rad2deg(np.arctan2(tang[i][1], tang[i][0]))
                scale_m.line(ellipse(q[0], q[1], r_, r_, a0, -80, 80, 9), 1.3)
    paint(img, scale_m.full() * full, "#3A2A22", 0.17)
    ridge_ = Mask(box, 4).line(c[8:182] - nn[8:182] * prof[8:182, None] * 0.12, prof[8:182] * 0.42)
    paint(img, blur(ridge_.full(), L * 0.016) * full, "#FFFFFF", 0.20)
    dorsal = Mask(box, 4)
    dorsal.poly(np.vstack([c[66:124], (c[66:124] + nn[66:124] * (np.sin(np.linspace(0, np.pi, 58)) ** 0.7 * L * 0.030)[:, None])[::-1]]))
    paint(img, dorsal, blend(base, "#8A5B45", 0.35), 0.75)
    eye = Mask(box, 5)
    for s in (-1, 1):
        p, n_, tg, w = at(0.075)
        q = p + n_ * s * w * 0.80
        eye.dot(q[0], q[1], L * 0.0085)
        p, n_, tg, w = at(0.018)
        q = p + n_ * s * w * 0.9
        eye.line(bez(q, q + n_ * s * L * 0.022 - tg * L * 0.004, q + n_ * s * L * 0.030 + tg * L * 0.016, n=10), np.linspace(2.6, 0.9, 10))
    paint(img, eye, "#17120F")


def lily_pad(img, rng, x, y, rad, notch, tone):
    n = 220
    th = np.linspace(notch + 0.10, notch + TAU - 0.10, n)
    rr = rad * (1 + wobble(rng, n, 11, 0.022))
    rr[:6] *= np.linspace(0.93, 1, 6)
    rr[-6:] *= np.linspace(1, 0.93, 6)
    o = np.vstack([[(x + np.cos(notch) * rad * 0.10, y + np.sin(notch) * rad * 0.10)], np.stack([x + np.cos(th) * rr, y + np.sin(th) * rr], 1)])
    m = Mask(bbox(o), 4).poly(o)
    shadow(img, m, 26, 42, 13, 0.55, "#020B0B")
    yy, xx = coords()
    d = np.sqrt((xx - x) ** 2 + (yy - y) ** 2) / rad
    ang = np.arctan2(yy - y, xx - x)
    lit = 0.5 + 0.35 * np.cos(ang - np.deg2rad(225)) * np.clip(d, 0, 1)
    g = grit(rng, 0.8)
    paint(img, m, ramp(np.clip(lit + (g - 0.5) * 0.18 - 0.10 * d, 0, 1), tone))
    v = Mask(bbox(o), 4)
    for q in np.linspace(notch + 0.22, notch + TAU - 0.22, 17):
        e = (x + np.cos(q) * rad * 0.93, y + np.sin(q) * rad * 0.93)
        k = q + rng.uniform(-0.05, 0.05)
        v.line(bez((x, y), (x + np.cos(k) * rad * 0.5, y + np.sin(k) * rad * 0.5), e, n=16), np.linspace(4.2, 1.0, 16))
    paint(img, v, tone[-1], 0.55)
    rim = Mask(bbox(o), 4).line(o[1:], 4)
    paint(img, rim, tone[-1], 0.65)


def s_koi(r, rng):
    img = vgrad(["#0F2B2B", "#123433", "#17403C", "#0F2E2E"], [0, 1300, 2300, 3200])
    yy, xx = coords()
    deep = noise(rng, 3, 4)
    img = img * (0.78 + 0.44 * deep)[..., None]
    # Caustics: the thin bright net that sunlight throws on a shallow bottom.
    n1, n2 = noise(rng, 7, 2), noise(rng, 7, 2)
    net = np.clip(1 - np.abs(n1 - n2) / 0.045, 0, 1) ** 2
    light(img, blur(net, 4) * smooth(900, 2200, yy), "#9CC7AE", 0.045)
    red, white, ink = "#D9421F", "#F4EFE4", "#191A1C"
    koi(img, rng, [(560, 1890), (640, 2010), (760, 2120), (790, 2270), (740, 2420), (660, 2540)], 800,
        [(red, [(0.06, 0.0, 0.050), (0.30, 0.1, 0.085), (0.42, -0.4, 0.060), (0.68, 0.1, 0.070)])], white)
    koi(img, rng, [(1040, 2830), (960, 2740), (930, 2610), (985, 2470), (1080, 2380)], 640,
        [(ink, [(0.16, 0.5, 0.032), (0.44, -0.3, 0.042), (0.72, 0.2, 0.036)])], "#E8923A")
    koi(img, rng, [(300, 2640), (260, 2750), (300, 2870), (390, 2960), (440, 3060)], 560,
        [(red, [(0.34, 0.0, 0.10), (0.64, 0.1, 0.055)]), (ink, [(0.20, -0.5, 0.030), (0.50, 0.6, 0.036)])], white)
    tone = ["#24543C", "#3D7A4E", "#6B9E60", "#A3C284"]
    lily_pad(img, rng, 1290, 1830, 250, 2.5, tone)
    lily_pad(img, rng, 1430, 2130, 170, 3.6, tone)
    lily_pad(img, rng, 1080, 1650, 104, 1.4, tone)
    lily_pad(img, rng, 60, 2230, 190, 0.4, tone)
    lily_pad(img, rng, 1330, 3090, 230, 3.9, tone)
    lily_pad(img, rng, 96, 420, 210, 0.9, ["#173A2E", "#24503A", "#386B49", "#4F8258"])
    # Water lily.
    fx, fy = 1300, 1790
    for ring, (cnt, ln, wd, c0) in enumerate([(9, 132, 58, "#E9B9B4"), (8, 104, 50, "#F3D3CB"), (6, 70, 40, "#FBECE4")]):
        for i in range(cnt):
            a = TAU * i / cnt + ring * 0.35
            o, mid = leaf((fx + np.cos(a) * 10, fy + np.sin(a) * 10), (fx + np.cos(a) * ln, fy + np.sin(a) * ln), wd, 0, belly=0.55)
            m = Mask(bbox(o), 4).poly(o)
            shadow_box = o + [5, 8]
            shape(img, shadow_box, "#5B2E2C", 0.18)
            paint(img, m, c0)
            stroke(img, mid[4:-4], 1.8, "#C98A85", 0.5)
    c = Mask((fx - 40, fy - 40, fx + 40, fy + 40), 5)
    for i in range(26):
        a, d = rng.uniform(0, TAU), 24 * rng.random() ** 0.5
        c.dot(fx + np.cos(a) * d, fy + np.sin(a) * d, 4.4)
    paint(img, c, "#EDB23C")
    rip = Mask()
    for (x, y, k) in [(540, 1840, 4), (250, 1500, 3)]:
        for i in range(k):
            rip.line(loop(ellipse(x, y, 46 + 52 * i, 40 + 45 * i, n=90)), 2.6 - 0.4 * i, v=230 - 45 * i)
    paint(img, blur(rip.a, 0.8), "#BFD9C8", 0.28)
    return out(vign(img, 0.25, 2200), rng, 2.5)


# --------------------------------------------------------------------------------------------
# Botanical
# --------------------------------------------------------------------------------------------

def monstera(img, rng, x, y, size, deg, tone, bend=0.0, sh=0.30, cuts=5):
    """Cut paper monstera: heart outline, slits between the ribs, holes by the midrib.
    tone = (light half, dark half, rib)."""
    def T(p):
        q = np.asarray(p, np.float64).reshape(-1, 2).copy()
        q[:, 0] += bend * q[:, 1] ** 2
        return place(q, x, y, size, deg)

    side = [(0, 0.03), (0.07, -0.10), (0.22, -0.155), (0.40, -0.06), (0.505, 0.14), (0.50, 0.36), (0.40, 0.60), (0.22, 0.84), (0.0, 1.03)]
    right = curve(side, 120)
    left = right * [-1, 1]
    o = T(np.vstack([right, left[::-1]]))
    box = bbox(o, size * 0.2)
    m = Mask(box, 4).poly(o)
    ribs = Mask(box, 4)
    dark = Mask(box, 4).poly(T(np.vstack([right, [(0, 0.03)]])))
    for s in (-1, 1):
        for i in range(cuts):
            t = 0.07 + 0.70 * i / (cuts - 1) + (0.02 if s > 0 else 0)
            reach = np.interp(t, [0, 0.35, 0.8], [0.62, 0.60, 0.42])
            inner = np.array([s * (0.150 + 0.03 * rng.random()), t + 0.045])
            outer = np.array([s * reach, t + 0.02 + 0.30 * reach])
            c = bez(inner, (inner + outer) / 2 + [0, -0.030], outer, n=20)
            m.line(T(c), size * np.linspace(0.024, 0.072, 20), v=0)
            if i < cuts - 1:
                h = ellipse(s * 0.082, t + 0.105, 0.036, 0.0165, s * 32, n=28)
                m.poly(T(h), v=0)
            rt = t - 0.045
            re = np.interp(rt, [-0.05, 0.05, 0.35, 0.75], [0.36, 0.46, 0.485, 0.27])
            ribs.line(T(bez((0, rt), (s * re * 0.5, rt + 0.045), (s * re, rt + 0.34 * re), n=20)), size * np.linspace(0.011, 0.0035, 20))
    ribs.line(T(np.linspace((0, 0.0), (0, 1.0), 40)), size * np.linspace(0.019, 0.004, 40))
    full = m.full()
    stem = Mask(None, 3).line(bez(T([(0, 0.02)])[0], T([(0.02, -0.4)])[0], T([(0.10, -1.2)])[0], n=40), size * np.linspace(0.022, 0.034, 40))
    shadow(img, stem, 16, 22, 10, sh, "#3B3222")
    paint(img, stem, tone[1])
    shadow(img, full, size * 0.030, size * 0.044, size * 0.024, sh, "#3B3222")
    paint(img, full, tone[0])
    paint(img, dark.full() * full, tone[1])
    yy, xx = coords()
    px, py = T([(0, 0)])[0]
    d = np.sqrt((xx - px) ** 2 + (yy - py) ** 2) / size
    g = grit(rng, 0.8)
    paint(img, stipple(np.clip(0.62 - d * 1.5, 0, 1) * 0.8, g) * full, tone[3], 0.45)
    paint(img, ribs.full() * full, tone[2])


def s_monstera(r, rng):
    img = vgrad(["#F1EADB", "#EFE6D3", "#E8DCC4"], [0, 1600, 3200])
    deep = ("#2F6249", "#204A39", "#9DB48A", "#12332A")
    mid = ("#5C8A5E", "#457250", "#CBD6A8", "#2C5341")
    olive = ("#A8AD67", "#8B9150", "#E3DEAF", "#6A7140")
    clay = ("#CF7747", "#B65F35", "#F0C49A", "#8C4325")
    monstera(img, rng, 1310, 2190, 760, 62, olive, 0.10)
    monstera(img, rng, 130, 2380, 740, -52, mid, -0.08)
    monstera(img, rng, 1330, 2760, 800, 98, deep, 0.06)
    monstera(img, rng, 330, 3190, 660, -158, clay, 0.05)
    monstera(img, rng, 20, 2890, 640, -88, deep, 0.05)
    monstera(img, rng, 1010, 3330, 700, 168, mid, -0.06)
    return out(paper(img, rng, 0.05, 0.03), rng, 2.5)


def ginkgo_leaf(img, rng, x, y, size, deg, tone, sh=0.25, split=True, squash=1.0):
    k = rng.uniform(0.92, 1.08)
    ang = np.linspace(np.deg2rad(-162), np.deg2rad(-18), 90)
    rad = 1.0 * k + wobble(rng, 90, 15, 0.030) - 0.10 * np.abs(np.linspace(-1, 1, 90)) ** 4
    if split:
        rad -= (0.30 + 0.22 * rng.random()) * np.exp(-(np.linspace(-1, 1, 90) / 0.055) ** 2)
    fan = np.stack([np.cos(ang) * rad, np.sin(ang) * rad], 1)
    o = np.vstack([bez((0.0, 0.02), (-0.18, -0.10), fan[0], n=20), fan, bez(fan[-1], (0.18, -0.10), (0.0, 0.02), n=20)])
    T = lambda p: place(np.asarray(p) * [squash, 1], x, y, size, deg)
    q = T(o)
    st = T(bez((0, 0), (0.03, 0.42), (rng.uniform(-0.18, 0.18), 0.92), n=30))
    box = bbox(np.vstack([q, st]), 8)
    m = Mask(box, 4).poly(q)
    stem = Mask(box, 4).line(st, size * np.linspace(0.042, 0.026, 30))
    veins = Mask(box, 4)
    for a in np.linspace(-158, -22, 25):
        e = np.array([np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))])
        veins.line(T(np.linspace(e * 0.10, e * 0.93, 8)), size * np.linspace(0.011, 0.005, 8))
    if sh:
        pad = 60
        sm = Mask((box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad), 2).poly(q + [size * 0.05, size * 0.085]).line(st + [size * 0.05, size * 0.085], size * 0.03)
        if not sm.empty:
            a = ndimage.gaussian_filter(sm.a, size * 0.030 * K)
            win = sm.window
            img[win] = img[win] * (1 - sh * a[..., None])
    if m.empty:
        return
    yy, xx = coords()
    win = m.window
    d = np.sqrt((xx[win] - x) ** 2 + (yy[win] - y) ** 2) / size
    g = np.random.default_rng(int(rng.integers(1 << 30))).random(d.shape).astype(F32)
    body = ramp(np.clip(d + (g - 0.5) * 0.18, 0, 1), tone)
    a = m.a[..., None]
    paint(img, stem, tone[0])
    img[win] = img[win] * (1 - a) + body * a
    va = (veins.a * m.a * 0.42)[..., None]
    img[win] = img[win] * (1 - va) + col(tone[0]) * va


def s_ginkgo(r, rng):
    img = vgrad(["#EEF0EA", "#F1EEE3", "#EFE7D3"], [0, 1500, 3200])
    gold = ["#B9862A", "#E0AC36", "#F2C64C"]
    pale = ["#C39B3C", "#EBC868", "#F7DE92"]
    deep = ["#8E5E1C", "#C4862A", "#DDA239"]
    green = ["#7F8B3A", "#BDB24A", "#E3C855"]
    pile = []
    for i in range(150):
        x = rng.uniform(-60, DW + 60)
        lift = 330 * ((x - 640) / 760) ** 2 + 40 * np.sin(x / 130)
        y = 3290 - rng.random() ** 1.25 * (270 + lift)
        pile.append((y, x))
    pile.sort(key=lambda v: v[0] + rng.uniform(-90, 90))
    n = len(pile)
    for i, (y, x) in enumerate(pile):
        t = [deep, gold, gold, pale, green][rng.choice(5, p=[0.30, 0.28, 0.20, 0.14, 0.08])] if i < n * 0.6 else [gold, pale, gold, green][rng.choice(4, p=[0.4, 0.28, 0.24, 0.08])]
        ginkgo_leaf(img, rng, x, y, rng.uniform(118, 190), rng.uniform(0, 360), t, 0.34, rng.random() < 0.7, rng.uniform(0.72, 1.0))
    for x, y, s, d, t, q in [(1020, 1290, 104, 24, gold, 0.9), (560, 1610, 122, -58, pale, 0.62), (1180, 1850, 150, 128, gold, 0.95), (300, 1980, 138, 40, gold, 0.85),
                             (800, 2140, 160, -22, gold, 1.0), (1250, 2370, 146, 74, pale, 0.7), (170, 2490, 150, -120, green, 0.9), (620, 2560, 156, 155, gold, 0.8)]:
        ginkgo_leaf(img, rng, x, y, s, d, t, 0.10, True, q)
    return out(paper(img, rng, 0.04, 0.025), rng, 2.5)


def s_wildflowers(r, rng):
    img = vgrad(["#D9E0D6", "#D3DCCF", "#C6D2C0", "#B3C3AE"], [0, 1200, 2200, 3200])
    yy, xx = coords()
    light(img, radial(1080, 1250, 900, 1.5), "#FFF6DC", 0.10)

    def stem_curve(x, top, lean):
        return bez((x, DH + 30), (x + lean * 0.15, (top + DH) / 2), (x + lean, top), n=70)

    def grass(m, x, top, lean, w):
        m.line(bez((x, DH + 20), (x + lean * 0.1, top + (DH - top) * 0.35), (x + lean, top), n=50), np.linspace(w, 0.8, 50))

    back = Mask()
    for _ in range(120):
        x = rng.uniform(-40, DW + 40)
        grass(back, x, rng.uniform(2250, 2800) - 220 * abs(x - 720) / 720, rng.uniform(-130, 130), rng.uniform(7, 13))
    for _ in range(16):
        x = rng.uniform(0, DW)
        c = stem_curve(x, rng.uniform(1950, 2450), rng.uniform(-60, 60))
        back.line(c, np.linspace(6, 3, 70))
        for q in range(16):
            a = np.deg2rad(-90 + (q - 7.5) * 9)
            e = c[-1] + np.array([np.cos(a), np.sin(a)]) * rng.uniform(62, 84)
            back.line([c[-1], e], 2.2).dot(e[0], e[1], rng.uniform(6, 11))
    paint(img, blur(back.a, 2.2), "#A3B79F", 0.85)

    def umbel(x, top, lean, size, c_stem, c_flower):
        c = stem_curve(x, top, lean)
        a = np.arctan2(*(c[-1] - c[-8])[::-1])
        m, f, f2 = (Mask((c[:, 0].min() - size * 1.3, top - size * 1.2, c[:, 0].max() + size * 1.3, DH), 4) for _ in range(3))
        m.line(c, np.linspace(9, 5, 70))
        for q in range(15):
            b = a + np.deg2rad((q - 7) * 10.5)
            ln = size * (0.98 - 0.16 * abs(q - 7) / 7 + rng.uniform(-0.05, 0.05))
            e = c[-1] + np.array([np.cos(b), np.sin(b)]) * ln
            m.line(bez(c[-1], c[-1] + np.array([np.cos(a + (b - a) * 0.5), np.sin(a + (b - a) * 0.5)]) * ln * 0.55, e, n=16), 3)
            for _ in range(20):
                w, d = rng.uniform(0, TAU), size * 0.155 * rng.random() ** 0.6
                (f if rng.random() < 0.72 else f2).dot(e[0] + np.cos(w) * d * 1.15, e[1] + np.sin(w) * d * 0.8, rng.uniform(3.2, 6.4) * size / 165)
        paint(img, m, c_stem)
        paint(img, f2, "#D8DCC4")
        paint(img, f, c_flower)

    def daisy(x, top, lean, size):
        c = stem_curve(x, top, lean)
        stroke(img, c, np.linspace(9, 6, 70), "#4E6B49")
        cx_, cy_ = c[-1]
        n = 17
        for i in list(range(0, n, 2)) + list(range(1, n, 2)):
            a = TAU * i / n + rng.uniform(-0.07, 0.07)
            tip = (cx_ + np.cos(a) * size, cy_ + np.sin(a) * size * 0.80)
            o, mid = leaf((cx_, cy_), tip, size * 0.30, 0.03, belly=0.68, power=0.55)
            shape(img, o, "#FBF8EE" if i % 2 else "#EDEBDF")
            stroke(img, mid[8:-6], 1.6, "#CFD0C2", 0.7)
        m = Mask((cx_ - size, cy_ - size, cx_ + size, cy_ + size), 5).poly(ellipse(cx_, cy_, size * 0.27, size * 0.23))
        paint(img, m, "#E0A52C")
        m = Mask((cx_ - size, cy_ - size, cx_ + size, cy_ + size), 5)
        for _ in range(34):
            w, d = rng.uniform(0, TAU), rng.random() ** 0.5
            m.dot(cx_ + np.cos(w) * d * size * 0.24, cy_ + np.sin(w) * d * size * 0.2, 2.4)
        paint(img, m, "#B87A1B", 0.8)

    def poppy(x, top, lean, size, tilt=0.0, bud=False):
        c = stem_curve(x, top, lean)
        stroke(img, c, np.linspace(9, 6, 70), "#4E6B49")
        cx_, cy_ = c[-1]
        if bud:
            o, _ = leaf((cx_, cy_ - size * 0.05), (cx_ + size * 0.10, cy_ + size * 0.62), size * 0.36, 0, belly=0.5, power=0.6)
            shape(img, o, "#5D7A52")
            shape(img, o[12:34], "#C93425", 0.9)
            return
        def petal(a0, a1, rx, ry, colr, oy=0.0):
            t = np.linspace(a0, a1, 40)
            edge = 1 + wobble(rng, 40, 9, 0.045)
            pts = np.stack([np.cos(t) * rx * edge, np.sin(t) * ry * edge + oy], 1)
            p = np.vstack([[(0, size * 0.10)], pts])
            p = rot(curve(p, 120, True), tilt) + [cx_, cy_]
            m = Mask(bbox(p), 4).poly(p)
            paint(img, m, colr)
            w = m.window
            if not m.empty:
                g = np.random.default_rng(3).random(m.a.shape).astype(F32)
                d = np.sqrt((xx[w] - cx_) ** 2 + (yy[w] - cy_ - size * 0.05) ** 2) / size
                a = (np.clip((np.clip(0.75 - d * 1.15, 0, 1) - g) * 2 + 0.4, 0, 1) * m.a * 0.55 * (d < 0.65))[..., None]
                img[w] = img[w] * (1 - a) + col("#7C1510") * a
        petal(np.deg2rad(200), np.deg2rad(340), size * 0.92, size * 0.92, "#B92A1D")
        petal(np.deg2rad(120), np.deg2rad(250), size * 1.0, size * 0.74, "#CF3626")
        petal(np.deg2rad(-70), np.deg2rad(60), size * 1.0, size * 0.74, "#D63C2A")
        petal(np.deg2rad(22), np.deg2rad(158), size * 0.90, size * 0.62, "#E24B36", -size * 0.05)
        m = Mask((cx_ - size, cy_ - size, cx_ + size, cy_ + size), 5).poly(ellipse(cx_, cy_ + size * 0.02, size * 0.17, size * 0.13))
        for q in range(26):
            a = TAU * q / 26
            m.dot(cx_ + np.cos(a) * size * rng.uniform(0.21, 0.30), cy_ + size * 0.02 + np.sin(a) * size * rng.uniform(0.15, 0.22), size * 0.021)
        paint(img, m, "#231A1C")

    def cornflower(x, top, lean, size):
        c = stem_curve(x, top, lean)
        stroke(img, c, np.linspace(7, 5, 70), "#557352")
        cx_, cy_ = c[-1]
        for ring, (n, ln, cc) in enumerate([(11, 1.0, "#3E5E9A"), (9, 0.72, "#5579B5"), (7, 0.42, "#2C3F78")]):
            for i in range(n):
                a = -np.pi / 2 + (i - (n - 1) / 2) * (np.deg2rad(205) / n) + rng.uniform(-0.06, 0.06)
                e = np.array([np.cos(a), np.sin(a)])
                p = np.array([-e[1], e[0]])
                L_ = size * ln * rng.uniform(0.9, 1.08)
                b = np.array([cx_, cy_])
                w = L_ * 0.20
                o = [b, b + e * L_ * 0.62 - p * w * 0.8, b + e * L_ * 0.96 - p * w, b + e * L_ * 0.80 - p * w * 0.34, b + e * L_ * 1.04, b + e * L_ * 0.80 + p * w * 0.34, b + e * L_ * 0.96 + p * w, b + e * L_ * 0.62 + p * w * 0.8]
                shape(img, o, cc)
        o, _ = leaf((cx_, cy_ - size * 0.16), (cx_ - lean * 0.04, cy_ + size * 0.60), size * 0.42, 0, belly=0.40, power=0.6)
        shape(img, o, "#48634A")

    mids = Mask()
    for _ in range(90):
        x = rng.uniform(-40, DW + 40)
        grass(mids, x, rng.uniform(2450, 2900) - 260 * (abs(x - 700) / 720) ** 1.5, rng.uniform(-150, 150), rng.uniform(8, 16))
    paint(img, mids, "#7E9A78")
    for a in [(250, 1790, -60, 170), (1190, 1640, 50, 190), (820, 2210, 30, 140), (60, 2260, -20, 130)]:
        umbel(*a, "#5E7C5A", "#FBF9EF")
    for a in [(1090, 2130, -10, 100), (300, 2230, 30, 104), (1370, 2150, -30, 88), (690, 2530, 10, 84)]:
        cornflower(*a)
    for a in [(560, 1980, -70, 128, -10), (1290, 2380, 60, 140, 12), (160, 2480, -30, 146, -6)]:
        poppy(*a)
    poppy(930, 1880, 40, 130, bud=True)
    for a in [(370, 2700, -40, 104), (890, 2560, 60, 112), (1130, 2740, -20, 100), (620, 2830, 20, 92), (1400, 2800, -10, 96), (40, 2850, 30, 98)]:
        daisy(*a)
    front, lit = Mask(), Mask()
    for i in range(150):
        x = rng.uniform(-40, DW + 40)
        grass(front if i % 3 else lit, x, rng.uniform(2700, 3060) - 190 * (abs(x - 700) / 720) ** 2, rng.uniform(-170, 170), rng.uniform(9, 19))
    paint(img, front, "#46644A")
    paint(img, lit, "#6E8E62")
    return out(paper(img, rng, 0.04, 0.03), rng, 2.5)


def s_dandelion(r, rng):
    img = vgrad(["#53737D", "#6C8C92", "#93A9A3", "#C3C5AE", "#DCCFA9"], [0, 900, 1800, 2600, 3200])
    img = img * (0.96 + 0.08 * noise(rng, 2, 3))[..., None]
    cx, cy, rad = 540, 2060, 318
    cream = "#FCFAF1"
    stem = curve([(cx, cy + 20), (cx + 16, cy + 330), (cx - 20, cy + 720), (cx + 30, DH + 40)], 120)
    stroke(img, stem, np.linspace(13, 19, 120), "#4F6B58")
    stroke(img, stem - [3.5, 0], np.linspace(3, 5, 120), "#93A986", 0.8)

    def seed(m, sd, px, py, ang, ln, size, dens=17, spread=66, w=1.0):
        """Stalk from the seed at (px,py) out along ang, then an open parasol of hairs."""
        e = np.array([np.cos(ang), np.sin(ang)])
        q = np.array([px, py]) + e * ln
        m.line([(px, py), q], 1.9 * w)
        o, _ = leaf(np.array([px, py]) - e * size * 0.34, np.array([px, py]) + e * size * 0.10, size * 0.13, n=14)
        sd.poly(o)
        for a in np.linspace(-spread, spread, dens):
            b = ang + np.deg2rad(a + rng.uniform(-3, 3))
            t = q + np.array([np.cos(b), np.sin(b)]) * size * rng.uniform(0.86, 1.06)
            c = q + np.array([np.cos(b * 0.6 + ang * 0.4), np.sin(b * 0.6 + ang * 0.4)]) * size * 0.45
            m.line(bez(q, c, t, n=8), np.linspace(2.0, 1.0, 8) * w)
            for k in (0.55, 0.75, 0.92):
                p = q * (1 - k) ** 2 + 2 * c * k * (1 - k) + t * k ** 2
                for s in (-0.7, 0.7):
                    m.line([p, p + np.array([np.cos(b + s), np.sin(b + s)]) * size * 0.10], 0.9 * w, v=150)
    for depth, (count, a_, r0) in enumerate([(56, 0.40, 0.55), (62, 0.62, 0.78), (48, 0.95, 1.0)]):
        m, sd = Mask((cx - 560, cy - 560, cx + 560, cy + 560), 4), Mask((cx - 560, cy - 560, cx + 560, cy + 560), 4)
        for i in range(count):
            a = TAU * i / count + rng.uniform(-0.05, 0.05)
            gone = -0.95 < ((a + np.pi) % TAU - np.pi) < 0.42
            if gone and rng.random() < 0.86:
                continue
            ln = rad * r0 * rng.uniform(0.62, 0.70)
            seed(m, sd, cx + np.cos(a) * 34, cy + np.sin(a) * 34, a, ln, rad * 0.30, 15, 62)
        paint(img, m, cream, a_)
        paint(img, sd, "#6B5136", 0.55)
    head = Mask((cx - 80, cy - 80, cx + 80, cy + 80), 5).dot(cx, cy, 40)
    paint(img, head, "#D9CDA0")
    pits = Mask((cx - 80, cy - 80, cx + 80, cy + 80), 6)
    for i in range(70):
        a, d = i * 2.39996, 37 * np.sqrt(i / 70)
        pits.dot(cx + np.cos(a) * d, cy + np.sin(a) * d, 2.4)
    paint(img, pits, "#6B5B3A", 0.8)
    sep = Mask((cx - 120, cy, cx + 120, cy + 140), 5)
    for s in (-1, -0.45, 0.45, 1):
        o, _ = leaf((cx + s * 20, cy + 30), (cx + s * 62, cy + 92), 17, 0.12 * s)
        sep.poly(o)
    paint(img, sep, "#4F6B58")
    m, sd = Mask(), Mask()
    for (x, y, s, a) in [(930, 1960, 104, -62), (1040, 1770, 96, -40), (880, 1640, 88, -85), (1180, 1900, 92, -28), (1230, 1590, 84, -52), (1050, 1430, 74, -70),
                         (1340, 1700, 80, -20), (1290, 1330, 64, -45), (1130, 1190, 54, -60), (1370, 1100, 46, -35), (760, 1390, 60, -100)]:
        a = np.deg2rad(a)
        seed(m, sd, x, y, a, s * 1.15, s, 19, 70, 1.0)
    paint(img, m, cream, 0.95)
    paint(img, sd, "#54402B", 0.9)
    gr, gl = Mask(), Mask()
    for i in range(110):
        x = rng.uniform(-40, DW + 40)
        (gr if i % 3 else gl).line(bez((x, DH + 20), (x + rng.uniform(-20, 20), DH - 160), (x + rng.uniform(-120, 160), rng.uniform(2760, 3080)), n=40), np.linspace(rng.uniform(8, 15), 0.8, 40))
    paint(img, gr, "#4F6B58", 0.95)
    paint(img, gl, "#7F9676", 0.95)
    return out(img, rng, 3.0)


def blossom(img, rng, x, y, size, tilt=1.0, deg=0.0, tones=("#FFFDF7", "#F6E3DE", "#E2A9A4"), core="#B9473C"):
    order = [0, 2, 4, 1, 3]
    T = lambda p: place(np.asarray(p) * [1, tilt], x, y, size, deg)
    for k, i in enumerate(order):
        a = 72 * i + rng.uniform(-5, 5)
        w = rng.uniform(0.92, 1.08)
        p = curve([(0, 0), (0.30 * w, -0.26), (0.47 * w, -0.66), (0.28 * w, -0.97), (0.0, -0.90), (-0.28 * w, -0.97), (-0.47 * w, -0.66), (-0.30 * w, -0.26)], 60, True)
        o = T(rot(p, a))
        m = Mask(bbox(o), 4).poly(o)
        if m.empty:
            continue
        yy, xx = coords()
        win = m.window
        d = np.sqrt((xx[win] - x) ** 2 + (yy[win] - y) ** 2) / size
        g = np.random.default_rng(k + 11).random(d.shape).astype(F32)
        body = ramp(np.clip(1.05 - d * 1.25 + (g - 0.5) * 0.22, 0, 1), list(tones))
        al = m.a[..., None]
        edge = np.clip(ndimage.gaussian_filter(m.a, 0.055 * size * K), 0, 1)
        body = body * (0.88 + 0.12 * np.clip(edge * 1.25 - 0.1, 0, 1))[..., None]
        img[win] = img[win] * (1 - al) + body * al
    f, an = Mask((x - size, y - size, x + size, y + size), 5), Mask((x - size, y - size, x + size, y + size), 5)
    for i in range(17):
        a = TAU * i / 17 + rng.uniform(-0.1, 0.1)
        ln = rng.uniform(0.26, 0.46)
        e = T([(np.cos(a) * ln, np.sin(a) * ln)])[0]
        f.line([T([(0, 0)])[0], e], max(1.5, size * 0.018))
        an.dot(e[0], e[1], size * 0.036)
    paint(img, f, core, 0.75)
    paint(img, an, "#D99A2B")


def s_almond(r, rng):
    img = vgrad(["#B7D2CB", "#A9C9C3", "#9DBFBC", "#93B4B4"], [0, 1200, 2300, 3200])
    img = img * (0.965 + 0.07 * noise(rng, 7, 4, 0.55, cells_y=30))[..., None]
    bark, lit = "#4C3C36", "#8C7365"
    tips = []

    def limb(pts, w0, w1):
        c = hand(curve(pts, 160), rng, 5, 16)
        ww = np.linspace(w0, w1, 160) * (1 + wobble(rng, 160, 24, 0.10))
        m = Mask(bbox(c, w0 + 6), 4).line(c, ww)
        shadow(img, m, 18, 30, 14, 0.13, "#1D3A3C")
        paint(img, m, bark)
        n = normals(c)
        up = np.where(n[:, 1:] < 0, n, -n)
        hl = Mask(bbox(c, w0 + 6), 4).line(c + up * ww[:, None] * 0.24, ww * 0.26)
        tex = smooth(0.42, 0.62, noise(rng, 70, 3))
        paint(img, hl.full() * m.full() * tex, lit, 0.85)
        return c

    main = limb([(1520, 2690), (1290, 2560), (1080, 2450), (900, 2290), (700, 2220), (480, 2080), (330, 1900), (270, 1760)], 62, 9)
    subs = [([main[38], (1060, 2230), (1130, 2030), (1090, 1830), (1160, 1660)], 30, 6),
            ([main[70], (720, 2380), (560, 2520), (380, 2560), (210, 2690)], 26, 6),
            ([main[92], (640, 2030), (680, 1860), (620, 1700)], 20, 5),
            ([main[118], (320, 2110), (170, 2080), (60, 1990)], 16, 5),
            ([main[16], (1260, 2760), (1130, 2880), (1010, 2920)], 24, 6)]
    curves = [main] + [limb(p, a, b) for p, a, b in subs]
    c2 = curves[1]
    curves.append(limb([c2[80], (1250, 1930), (1370, 1880)], 13, 4))
    curves.append(limb([curves[2][70], (520, 2680), (560, 2800)], 12, 4))
    spots = []
    for k, c in enumerate(curves):
        for f in np.linspace(0.28 if k == 0 else 0.22, 1.0, 9 if k == 0 else 6):
            i = int(f * 159)
            spots.append((c[i] + rng.normal(0, 24, 2), f, k))
    lf = Mask()
    for (p, f, k) in spots:
        if rng.random() < 0.55:
            a = rng.uniform(0, TAU)
            o, mid = leaf(p, p + np.array([np.cos(a), np.sin(a)]) * rng.uniform(60, 100), 24, 0.1)
            lf.poly(o)
    paint(img, lf, "#7F9B62")
    # Buds first, open flowers over them.
    for (p, f, k) in spots:
        for _ in range(2):
            q = p + rng.normal(0, 46, 2)
            c = curves[k]
            near = c[np.argmin(np.sum((c - q) ** 2, 1))]
            stroke(img, bez(near, (near + q) / 2 + rng.normal(0, 6, 2), q, n=12), np.linspace(5, 3.4, 12), "#6B4A3E")
            s = rng.uniform(15, 23)
            shape(img, ellipse(q[0], q[1], s, s * 0.86, rng.uniform(0, 180)), "#E7B6AE")
            shape(img, ellipse(q[0] - s * 0.2, q[1] - s * 0.2, s * 0.58, s * 0.5), "#F9E6E0")
    placed = []
    for (p, f, k) in sorted(spots, key=lambda v: rng.random()):
        s = rng.uniform(56, 118) * (1.05 - 0.25 * f)
        if any(np.hypot(*(p - q)) < (s + t) * 0.62 for q, t in placed):
            continue
        placed.append((p, s))
        paint(img, blur(Mask().poly(ellipse(p[0] + 12, p[1] + 20, s * 0.85, s * 0.8)).a, 10), "#1D3A3C", 0.17)
        blossom(img, rng, p[0], p[1], s, rng.uniform(0.56, 1.0), rng.uniform(0, 360))
    pet = [(420, 2960, 30), (760, 3040, 26), (1250, 3000, 28), (230, 2900, 22), (980, 2680, 22)]
    for x, y, s in pet:
        o, _ = leaf((x, y), (x + s * 1.6 * np.cos(x), y + s * 1.6 * np.sin(x)), s * 1.2, 0.05, power=0.6)
        shape(img, o, "#FBF1EC", 0.95)
    return out(paper(img, rng, 0.055, 0.03), rng, 2.5)


def fern_frond(m, rng, spine, size, pairs=30, v0=205, taper=0.92):
    """A twice-cut frond: pinnae along the spine, pinnules along each pinna."""
    c = curve(spine, 400)
    n = normals(c)
    for i in range(pairs):
        f = 0.10 + 0.885 * i / (pairs - 1)
        f = 1 - (1 - f) ** 0.96
        j = int(f * 399)
        p, nn = c[j], n[j]
        tg = np.array([nn[1], -nn[0]])
        ln = size * np.sin(np.pi * np.clip(0.16 + 0.84 * f, 0, 1)) ** 0.75 * (1 - 0.10 * f) + 6
        for s in (-1, 1):
            d = nn * s * 0.86 + tg * 0.52
            d /= np.linalg.norm(d)
            e = p + d * ln * rng.uniform(0.94, 1.05) + tg * ln * 0.07
            r_ = bez(p, p + d * ln * 0.5 - tg * ln * 0.035, e, n=40)
            m.line(r_, np.linspace(size * 0.013, size * 0.003, 40), v=255)
            k = max(5, int(17 * ln / size) + 4)
            rn = normals(r_)
            for q in range(k):
                g = 0.06 + 0.92 * q / k
                h = int(g * 39)
                b = r_[h]
                pl = ln * 0.098 * (1 - g) ** 0.62 * (0.85 + 0.3 * rng.random()) + size * 0.006
                rt = np.array([rn[h][1], -rn[h][0]])
                for z in (-1, 1):
                    dd = rn[h] * z * 0.90 + rt * 0.44
                    o, _ = leaf(b - dd * 0.5, b + dd * pl, pl * 0.50, 0.04 * z, n=9, power=0.62, belly=0.42)
                    m.poly(o, v=int(np.clip(v0 + rng.normal(0, 14), 0, 255)))
    m.line(c, np.linspace(size * 0.034, size * 0.005, 400), v=255)
    return c


def s_cyanotype(r, rng):
    yy, xx = coords()
    strokes = noise(rng, 90, 3, 0.6, cells_y=5) * 0.55 + noise(rng, 4, 4) * 0.45
    img = ramp(np.clip(0.12 + strokes * 0.85, 0, 1), ["#0A2A52", "#0E3767", "#15477D", "#1D558C"])
    img = img * (1.08 - 0.22 * smooth(1000, 0, yy))[..., None]
    m1, m2, m3 = Mask(), Mask(), Mask()
    fern_frond(m2, rng, [(1500, 3330), (1240, 2920), (1090, 2480), (1130, 2010), (1290, 1640)], 370, 21, 190)
    fern_frond(m3, rng, [(-60, 3300), (120, 2960), (190, 2640), (150, 2300), (60, 2060)], 310, 18, 190)
    fern_frond(m1, rng, [(640, 3360), (690, 2900), (640, 2400), (540, 1900), (610, 1400), (760, 1130)], 500, 27, 222)
    w1 = blur(m1.a, 0.9) * (0.88 + 0.12 * noise(rng, 30, 3))
    # Fronds that sat further from the sheet print softer and bluer.
    paint(img, blur(m2.a, 3.4), "#8FB3CF", 0.55)
    paint(img, blur(m3.a, 3.0), "#8FB3CF", 0.50)
    paint(img, blur(m1.a, 16), "#0A2A52", 0.35)
    paint(img, w1, "#F3F3EC", 0.96)
    # Brushed emulsion stops short of the paper edge.
    rag = noise(rng, 22, 4, 0.55, cells_y=5)
    ragh = noise(rng, 4, 4, 0.5, cells_y=34)
    side = np.minimum(xx, DW - xx) - 32 - 26 * (ragh - 0.35)
    foot = (DH - 78 - 46 * (rag - 0.35)) - yy
    keep = np.clip(np.minimum(side, foot) * K / 5 + 0.5, 0, 1)
    edge = np.exp(-(np.clip(np.minimum(side, foot), 0, None) / 15) ** 2) * keep
    paint(img, edge, "#082244", 0.55)
    paint(img, 1 - keep, "#EFEBDF")
    return out(paper(img, rng, 0.05, 0.03), rng, 3.0)


def palm(m, rng, spine, size, pairs=40, droop=0.30):
    c = curve(spine, 300)
    n = normals(c)
    m.line(c, np.linspace(size * 0.045, size * 0.010, 300))
    for i in range(pairs):
        f = 0.16 + 0.83 * i / (pairs - 1)
        j = int(f * 299)
        p, nn = c[j], n[j]
        tg = np.array([nn[1], -nn[0]])
        ln = size * (np.sin(np.pi * np.clip(0.20 + 0.76 * f, 0, 1)) ** 0.6)
        for s in (-1, 1):
            sw = 0.45 + 0.75 * f + rng.uniform(-0.07, 0.07)
            d = nn * s + tg * sw
            d /= np.linalg.norm(d)
            o, _ = leaf(p, p + d * ln * rng.uniform(0.9, 1.06) + np.array([0, droop * ln * 0.35]), size * 0.058, s * -0.07, n=30, belly=0.36, power=0.8)
            m.poly(o)


def s_palm_shadow(r, rng):
    yy, xx = coords()
    # Hand trowelled plaster: broad strokes and a little tooth.
    h = noise(rng, 5, 5, 0.52) * 9 + noise(rng, 16, 3, 0.5, cells_y=12) * 3
    gy, gx = np.gradient(ndimage.gaussian_filter(h, 2 * K))
    rel = np.clip((gx + gy) * K * 1.6, -1, 1)
    g = grit(rng, 0.9)
    base = vgrad(["#EBD8BF", "#EED9BC", "#E8CDA9"], [0, 1600, 3200])
    wall = base * (1 + 0.16 * rel + 0.035 * (g - 0.5))[..., None]
    a = np.deg2rad(-24)
    u = (xx - 720) * np.cos(a) + (yy - 1900) * np.sin(a)
    v = -(xx - 720) * np.sin(a) + (yy - 1900) * np.cos(a)
    far, near = Mask(), Mask()
    palm(near, rng, [(1640, 3060), (1310, 2700), (1010, 2430), (690, 2270), (330, 2260)], 600, 25)
    palm(far, rng, [(1700, 2350), (1430, 2010), (1160, 1790), (880, 1690), (600, 1730)], 500, 22)
    soft = np.clip((xx - 200) / 1240, 0, 1)
    n1, n2 = blur(near.a, 5), blur(near.a, 13)
    sh_near = n1 * (1 - soft) + n2 * soft
    sh_far = blur(far.a, 24)
    lit = smooth(-1500, -1330, v) * (1 - smooth(1180, 1330, v))
    dark = 1 - (1 - 0.62 * sh_near) * (1 - 0.40 * sh_far)
    dark = np.clip(dark * lit + (1 - lit) * 0.60, 0, 0.75)
    shade = wall * col("#A78B7C") / col("#E9D5BA") * 0.92
    img = wall * (1 - dark[..., None]) + shade * dark[..., None]
    light(img, lit * radial(420, 2050, 1300, 2.0) * (1 - dark), "#FFE2B0", 0.09)
    return out(img, rng, 2.5)


# --------------------------------------------------------------------------------------------
# Cozy
# --------------------------------------------------------------------------------------------

def s_cat_nap(r, rng):
    yy, xx = coords()
    g = grit(rng, 0.8)
    floor = 2500
    img = vgrad(["#B9C8C5", "#B0C1BD", "#A6B8B3"], [0, 1500, floor])
    lit = Mask()
    for i in range(2):
        for j in range(3):
            x0, y0 = 300 + i * 340, 1240 + j * 320
            q = P((x0, y0), (x0 + 310, y0), (x0 + 310, y0 + 290), (x0, y0 + 290))
            lit.poly(np.stack([q[:, 0] - (q[:, 1] - 1240) * 0.16, q[:, 1] + (q[:, 0] - 300) * 0.17], 1))
    paint(img, blur(lit.a, 5), "#F2E3C0", 0.46)
    img = paint(img, below(np.full(W, floor)), vgrad(["#D9C09A", "#C9AB82", "#B08F68"], [floor, 2800, DH]))
    paint(img, Mask((0, floor - 70, DW, floor + 6), 3).rect(-9, floor - 62, DW + 9, floor), "#D3DDD6")
    paint(img, Mask((0, floor - 70, DW, floor + 6), 3).rect(-9, floor - 5, DW + 9, floor + 2), "#7F8E88", 0.7)
    boards = Mask()
    for y in (2570, 2668, 2806, 2990):
        boards.rect(-9, y, DW + 9, y + 3)
    for x, y0, y1 in [(300, floor, 2570), (1010, floor, 2570), (620, 2570, 2668), (1290, 2570, 2668), (170, 2668, 2806), (900, 2806, 2990), (420, 2990, DH), (1240, 2990, DH)]:
        boards.rect(x, y0, x + 3, y1)
    paint(img, boards, "#8E6F4E", 0.45)
    ox, oy = 740, 2690

    def T(p, dx=0.0, dy=0.0):
        return np.asarray(p, np.float64) * 1.12 + [ox + dx, oy + dy]

    paint(img, blur(Mask().poly(ellipse(ox + 40, oy + 218, 590, 76)).a, 20), "#5A4128", 0.55)
    cush = curve([(-505, 90), (-470, 20), (-300, -8), (0, -20), (300, -8), (470, 20), (505, 90), (480, 158), (300, 190), (0, 200), (-300, 190), (-480, 158)], 200, True)
    cm = Mask(bbox(T(cush), 10), 4).poly(T(cush))
    cf = cm.full()
    paint(img, cm, "#EFE4CD")
    paint(img, stipple(np.clip((yy - oy - 60) / 230, 0, 1) * 0.75, g) * cf, "#B79F7C", 0.55)
    pipe = Mask(bbox(T(cush), 14), 4).line(T(curve([(-503, 92), (-300, 112), (0, 120), (300, 112), (503, 92)], 120)), 9)
    paint(img, pipe, "#B9502F")
    # The cat: one curled bean, head tucked on the tail.
    base, dark, cream, line_ = "#DB8B46", "#B0602A", "#F7E8D1", "#4A2A1C"
    body = curve([(-300, 30), (-335, -60), (-285, -165), (-140, -246), (60, -268), (235, -222), (342, -115), (358, 5), (300, 86), (120, 108), (-80, 106), (-225, 86)], 220, True)
    paint(img, blur(Mask().poly(T(body, 14, 26)).a, 16), "#8F6F4A", 0.55 * cf)
    bm = Mask(bbox(T(body), 10), 4).poly(T(body))
    bf = bm.full()
    paint(img, bm, base)
    st = Mask(bbox(T(body), 40), 4)
    for (a, b, c, w) in [((-120, -262), (-60, -190), (-62, -96), 34), ((-20, -276), (50, -190), (38, -80), 38), ((90, -275), (160, -190), (136, -92), 38),
                         ((205, -245), (258, -170), (226, -96), 34), ((300, -180), (318, -120), (280, -60), 28), ((-215, -215), (-160, -168), (-160, -110), 26)]:
        st.line(T(bez(a, b, c, n=40)), w * np.linspace(1.0, 0.16, 40) ** 0.8)
    paint(img, st.full() * bf, dark, 0.92)
    d = np.sqrt((xx - ox + 40) ** 2 + (yy - oy + 330) ** 2)
    paint(img, stipple(smooth(300, 560, d) * 0.55, g) * bf, "#8C4520", 0.55)
    paint(img, stipple(np.clip(0.75 - np.sqrt((xx - ox + 60) ** 2 * 0.35 + (yy - oy + 330) ** 2) / 210, 0, 1), g) * bf, "#F3B777", 0.45)
    thigh = curve([(60, 104), (40, 10), (100, -72), (200, -86), (288, -30), (300, 60)], 90)
    halo = Mask(bbox(T(body), 40), 3).poly(T(np.vstack([thigh, [(180, 112)]])))
    paint(img, np.clip(blur(halo.full(), 16) - halo.full(), 0, 1) * bf, "#7A3A1A", 0.75)
    stroke(img, T(thigh[6:66]), np.linspace(2, 6, 60), "#8C4520", 0.75)
    tail = curve([(345, -10), (372, 72), (270, 126), (90, 136), (-80, 126), (-190, 104)], 160)
    tw = np.interp(np.linspace(0, 1, 160), [0, 0.2, 0.8, 1], [46, 74, 66, 44])
    tm = Mask(bbox(T(tail), 60), 4).line(T(tail), tw)
    tf = tm.full()
    paint(img, blur(tf, 13) * np.maximum(bf, cf), "#6E3A1D", 0.45)
    paint(img, tm, base)
    bands = Mask(bbox(T(tail), 60), 4)
    for f in (0.20, 0.34, 0.48, 0.62, 0.75):
        i = int(f * 159)
        n_ = normals(T(tail))[i]
        p = T(tail)[i]
        bands.line(bez(p - n_ * 44, p + [10, 0], p + n_ * 44, n=14), 20)
    paint(img, bands.full() * tf, dark, 0.92)
    tip = Mask(bbox(T(tail), 60), 4).line(T(tail)[136:], tw[136:])
    paint(img, tip, cream)
    paint(img, stipple(np.clip((yy - oy - 120) / 60, 0, 1) * 0.6, g) * tf, "#8C4520", 0.5)
    hx, hy = -222, -8
    H_ = lambda p: T(rot(np.asarray(p, np.float64), 7) + [hx, hy])
    head = curve([(-138, 8), (-126, -58), (-70, -104), (0, -114), (70, -104), (126, -58), (138, 8), (104, 72), (0, 102), (-104, 72)], 140, True)
    ears = [[(-130, -30), (-137, -160), (-133, -175), (-119, -172), (-34, -102)], [(130, -30), (137, -160), (133, -175), (119, -172), (34, -102)]]
    hm = Mask(bbox(H_(head), 130), 4).poly(H_(head))
    for e in ears:
        hm.poly(H_(e))
    hf = hm.full()
    paint(img, blur(hf, 20) * np.maximum(bf, tf) * (1 - hf), "#6E3A1D", 0.60)
    paint(img, hm, base)
    inner = Mask(bbox(H_(head), 130), 4)
    for e in ([(-112, -62), (-118, -146), (-56, -102)], [(112, -62), (118, -146), (56, -102)]):
        inner.poly(H_(e))
    paint(img, inner, "#EDB79A")
    hs = Mask(bbox(H_(head), 130), 4)
    for x, ln in [(-30, 42), (0, 56), (30, 42)]:
        hs.line(H_(np.linspace((x, -112), (x * 0.8, -112 + ln), 12)), np.linspace(15, 3, 12))
    for sd in (-1, 1):
        for y, ln in [(0, 40), (28, 34)]:
            hs.line(H_(np.linspace((sd * 138, y), (sd * (138 - ln), y + 7), 12)), np.linspace(13, 3, 12))
    paint(img, hs.full() * hf, dark, 0.92)
    paint(img, Mask(bbox(H_(head), 10), 4).poly(H_(ellipse(-27, 46, 38, 31))).poly(H_(ellipse(27, 46, 38, 31))).poly(H_(ellipse(0, 70, 34, 25))).full() * hf, cream)
    paint(img, stipple(np.clip((yy - oy - 40) / 80, 0, 1) * 0.5, g) * hf, "#8C4520", 0.35)
    face = Mask(bbox(H_(head), 90), 5)
    for sd in (-1, 1):
        face.line(H_(bez((sd * 88, 2), (sd * 62, 26), (sd * 34, 4), n=24)), 6.4 * np.sin(np.linspace(0.35, 2.8, 24)) + 1)
        face.line(H_(bez((0, 40), (sd * 5, 56), (sd * 24, 52), n=16)), 4)
    paint(img, face, line_)
    paint(img, Mask(bbox(H_(head), 90), 5).poly(H_(curve([(-13, 26), (0, 23), (13, 26), (0, 41)], 40, True))), "#C4614C")
    wh = Mask(bbox(H_(head), 120), 4)
    for sd in (-1, 1):
        for y0, y1 in [(38, 22), (48, 44), (57, 66)]:
            wh.line(H_(bez((sd * 48, y0), (sd * 110, (y0 + y1) / 2 - 6), (sd * 178, y1), n=20)), np.linspace(3, 1.0, 20))
    paint(img, wh, "#FFF8EA", 0.9)
    return out(paper(img, rng, 0.035, 0.025), rng, 2.5)


def silk(rng, cx, y0, y1, amp, spread, turns, phase, strands=700):
    """Steam as a sheet of fine strands: where the sheet folds they bunch up and brighten."""
    a, b = int(y1 * K), int(y0 * K)
    ys = np.arange(a, b)
    t = 1 - (ys + 0.5 - a) / (b - a)
    acc = np.zeros((H, W), np.float64)
    for k in np.linspace(-1, 1, strands):
        x = cx + amp * t ** 0.75 * np.sin(TAU * turns * t ** 0.85 + phase)
        x = x + spread * k * (0.45 + 0.55 * t) * np.cos(TAU * turns * 0.62 * t + phase * 0.7 + 0.5 * k)
        x = x + 0.16 * spread * np.sin(TAU * 2.1 * t + 2.4 * k + phase)
        px = x * K - 0.5
        i = np.floor(px).astype(int)
        f = px - i
        ok = (i >= 0) & (i < W - 1)
        np.add.at(acc, (ys[ok], i[ok]), (1 - f)[ok])
        np.add.at(acc, (ys[ok], i[ok] + 1), f[ok])
    dens = blur(acc.astype(F32) * (2 * spread * K / strands), 2.2)
    env = np.zeros((H, 1), F32)
    env[a:b, 0] = smooth(0, 0.10, t) * (1 - smooth(0.45, 1.0, t))
    return (1 - np.exp(-0.42 * dens)) * env


def s_warm_mug(r, rng):
    yy, xx = coords()
    g = grit(rng, 0.8)
    table = 2690
    img = vgrad(["#6B463C", "#7D5344", "#8D604C", "#94664F"], [0, 1200, 2200, table])
    light(img, radial(180, 1700, 1250, 1.7), "#E0A878", 0.10)
    img = paint(img, below(np.full(W, table)), vgrad(["#5A3A2F", "#472C25", "#36211D"], [table, 2850, DH]))
    paint(img, Mask((0, table - 6, DW, table + 12), 3).rect(-9, table - 1, DW + 9, table + 5), "#A87A5C", 0.8)
    grain_ = noise(rng, 3, 4, 0.55, cells_y=90)
    paint(img, smooth(0.55, 0.75, grain_) * (yy > table), "#2C1A17", 0.22)
    cx = 700
    sh = Mask().poly([(cx - 330, table + 4), (cx + 350, table + 4), (cx + 700, table + 86), (cx - 180, table + 86)]).a
    paint(img, blur(sh, 22), "#1C0F0D", 0.55)

    def book(x0, x1, y0, y1, cover, page, ribbon=None):
        b = Mask((x0 - 20, y0 - 10, x1 + 20, y1 + 90), 4)
        b.rect(x0, y0, x1, y1, radius=9)
        paint(img, b, cover)
        pg = Mask((x0 - 20, y0 - 10, x1 + 20, y1 + 10), 4).rect(x0 + 34, y0 + 11, x1 + 2, y1 - 11)
        paint(img, pg, page)
        ln = Mask((x0 - 20, y0 - 10, x1 + 20, y1 + 10), 4)
        for k in range(1, 6):
            ln.rect(x0 + 36, y0 + 11 + k * (y1 - y0 - 22) / 6, x1 + 2, y0 + 12.4 + k * (y1 - y0 - 22) / 6)
        paint(img, ln, "#B89C78", 0.6)
        paint(img, Mask((x0 - 20, y0 - 10, x1 + 20, y1 + 10), 4).rect(x0 + 4, y0 + 2, x1 - 4, y0 + 6), "#FFFFFF", 0.14)
        shade = stipple(np.clip((xx - x0) / (x1 - x0) - 0.25, 0, 1) * 0.7, g)
        paint(img, b.full() * shade, "#1C0F0D", 0.35)
        if ribbon:
            rb = [(x1 - 120, y1 - 13), (x1 - 94, y1 - 13), (x1 - 88, y1 + 70), (x1 - 104, y1 + 58), (x1 - 119, y1 + 74)]
            shape(img, rb, ribbon)

    book(cx - 330, cx + 340, table - 86, table, "#2F4A40", "#EADBBE", "#D7261E")
    book(cx - 292, cx + 296, table - 156, table - 86, "#C08A3E", "#F0E3C8")
    by = table - 156
    mh, mw = 350, 186
    side = np.vstack([bez((mw, -mh), (mw + 4, -mh * 0.55), (mw - 8, -70), n=40), bez((mw - 8, -70), (mw - 18, -8), (mw - 74, 0), n=24)])
    o = np.vstack([side, side[::-1] * [-1, 1]]) + [cx, by]
    handle = curve([(mw - 14, -mh * 0.78), (mw + 96, -mh * 0.80), (mw + 138, -mh * 0.55), (mw + 90, -mh * 0.28), (mw - 14, -mh * 0.20)], 90) + [cx, by]
    paint(img, blur(Mask().poly(ellipse(cx + 34, by + 4, 215, 13)).a, 7), "#2A1710", 0.7)
    hmask = Mask(bbox(handle, 60), 4).line(handle, np.interp(np.linspace(0, 1, 90), [0, 0.5, 1], [48, 38, 46]))
    paint(img, hmask, "#CFC1A8")
    paint(img, hmask.full() * stipple(np.clip((yy - by + mh * 0.62) / 170, 0, 1) * 0.8, g), "#7E6750", 0.6)
    m = Mask(bbox(o), 5).poly(o)
    mf = m.full()
    u = (xx - cx) / mw * 0.5 + 0.5
    glaze = ramp(np.clip(np.abs(u - 0.24) * 1.15 + (g - 0.5) * 0.07, 0, 1), ["#FBF4E4", "#F0E5CF", "#D5C5A9", "#A89478"])
    clay = ramp(np.clip(np.abs(u - 0.24) * 1.15 + (g - 0.5) * 0.16, 0, 1), ["#D9AA7C", "#C48F62", "#9C6B47", "#6F4932"])
    dip = by - 118 + 13 * np.sin(columns() / 44.0) + 9 * np.sin(columns() / 19.0 + 1)
    paint(img, m, glaze)
    paint(img, mf * below(dip), clay)
    lip = np.exp(-((yy - dip[None, :].astype(F32) + 3) / 5) ** 2)
    paint(img, lip * mf, "#FFFDF4", 0.5)
    sp = Mask(bbox(o), 5)
    for _ in range(170):
        sp.dot(rng.uniform(cx - mw, cx + mw), rng.uniform(by - mh + 20, by - 124), 0.9 + 2.6 * rng.random() ** 4)
    paint(img, sp.full() * mf, "#6B4A36", 0.75)
    top = ellipse(cx, by - mh, mw, 34, n=120)
    paint(img, Mask(bbox(top), 5).poly(top), "#F6ECD8")
    paint(img, Mask(bbox(top), 5).poly(ellipse(cx, by - mh + 2, mw - 13, 26, n=120)), "#A8937A")
    paint(img, Mask(bbox(top), 5).poly(ellipse(cx, by - mh + 9, mw - 19, 20, n=120)), "#3A2018")
    paint(img, Mask(bbox(top), 5).line(ellipse(cx, by - mh + 9, mw - 26, 16, 0, 20, 110, 40), 3), "#B07A4E", 0.8)
    s1 = silk(rng, cx - 10, by - mh + 14, 1330, 74, 74, 0.95, 0.4)
    s2 = silk(rng, cx + 34, by - mh + 12, 1560, 60, 46, 1.10, 2.6)
    paint(img, np.clip(s1 * 0.62 + s2 * 0.40, 0, 0.8), "#FFF3E0")
    return out(paper(vign(img, 0.16, 2300), rng, 0.03, 0.02), rng, 3.0)


def bokeh(img, x, y, rad, c, a, soft=3.0):
    """An out of focus light: flat disc, slightly brighter at its rim."""
    m = Mask((x - rad - 12, y - rad - 12, x + rad + 12, y + rad + 12), 1)
    if m.empty:
        return
    yy, xx = coords()
    w = m.window
    d = np.sqrt((xx[w] - x) ** 2 + (yy[w] - y) ** 2) / rad
    k = np.clip((1 - d) * rad * K / soft + 0.5, 0, 1) * (0.72 + 0.28 * smooth(0.55, 0.98, d))
    img[w] += (k * a)[..., None] * col(c)


def s_rainy_window(r, rng):
    """Condensation, runs and beads. Each bead shows the street upside down, as real ones do."""
    yy, xx = coords()
    street = vgrad(["#10181E", "#17232A", "#26343A", "#2E3433", "#1A1D1E"], [0, 1100, 2050, 2550, 3200])
    amber, white_, red_ = ["#F2A748", "#FFC775", "#E88B33"], ["#FFE9C4", "#F4E6CE"], ["#D7362A", "#B9281E"]
    for _ in range(74):
        y = 2360 + rng.normal(0, 260)
        k = rng.random()
        c = str(rng.choice(amber if k < 0.62 else white_ if k < 0.86 else red_))
        bokeh(street, rng.uniform(-60, DW + 60), y, rng.uniform(34, 118) * (1.1 - 0.25 * rng.random()), c, rng.uniform(0.07, 0.42) * np.exp(-((y - 2360) / 520) ** 2), 4)
    for i in range(7):
        bokeh(street, 190 + i * 175, 1560 + 60 * np.sin(i * 1.7), 30, "#FFDDA6", 0.16, 3)
    fog = blur(street, 34) * 0.92 + col("#5E6E72") * 0.045
    clear = Mask()
    beads = []
    for _ in range(3400):
        beads.append((rng.uniform(0, DW), rng.uniform(0, DH), 1.6 + 3.8 * rng.random() ** 2))
    for _ in range(430):
        y = DH * rng.random() ** 0.75
        beads.append((rng.uniform(0, DW), y, rng.uniform(6, 15)))
    for _ in range(44):
        beads.append((rng.uniform(20, DW - 20), rng.uniform(1150, DH), rng.uniform(16, 27)))
    for (x, y, ln) in [(170, 2480, 1500), (395, 1690, 900), (610, 2810, 1750), (842, 2060, 980), (1040, 2620, 1900), (1255, 1830, 1250), (1385, 2900, 1400), (300, 3060, 760)]:
        rr = rng.uniform(25, 33)
        n = 90
        px = x + wobble(rng, n, 9, 26)
        py = np.linspace(y, y - ln, n)
        px += x - px[0]
        clear.line(np.stack([px, py], 1), np.linspace(rr * 1.7, rr * 0.5, n) * (1 + wobble(rng, n, 24, 0.14)))
        beads.append((x, y, rr))
        for q in range(int(ln / 58)):
            j = int(rng.uniform(6, n - 1))
            beads.append((px[j] + rng.uniform(-6, 6), py[j], rng.uniform(3, 10) * (1 - 0.4 * j / n)))
    cl = blur(clear.a, 2.0)
    img = fog * (1 - cl[..., None]) + street * cl[..., None]
    paint(img, np.clip(blur(clear.a, 5) - clear.a, 0, 1), "#9DB0B2", 0.16)
    for (x, y, rad) in sorted(beads, key=lambda v: v[2]):
        m = Mask((x - rad * 1.3, y - rad * 1.45, x + rad * 1.3, y + rad * 1.45), 1)
        if m.empty:
            continue
        w = m.window
        dx, dy = (xx[w] - x) / rad, (yy[w] - y) / (rad * 1.10)
        th = np.arctan2(dy, dx)
        lump = 1 + (0.05 * np.sin(2 * th + x) + 0.035 * np.sin(3 * th + y)) * min(1, rad / 9) + 0.05 * dy
        d = np.sqrt(dx ** 2 + dy ** 2) / lump
        a = np.clip((1 - d) * rad * K + 0.5, 0, 1) * (0.55 if rad < 4 else 0.94)
        bend = 0.35 + 0.65 * d ** 2
        sx = np.clip((x - dx * bend * 560) * K, 0, W - 1).astype(int)
        sy = np.clip((2330 - dy * bend * 900) * K, 0, H - 1).astype(int)
        c = street[sy, sx] * 1.12 + col("#6C7E82") * 0.035
        c = c * (1 - 0.72 * smooth(0.70, 1.0, d) * np.clip(0.65 - 0.55 * dy, 0, 1))[..., None]
        c = c + (smooth(0.62, 0.90, d) * (1 - smooth(0.90, 1.0, d)) * np.clip(dy, 0, 1) * 0.30)[..., None] * col("#CFE0E0")
        c = c + (np.exp(-(((dx + 0.34) / 0.16) ** 2 + ((dy + 0.42) / 0.12) ** 2)) * 0.75)[..., None] * col("#F4FBFA")
        img[w] = img[w] * (1 - a[..., None]) + c * a[..., None]
    return out(vign(img, 0.18, 2100), rng, 2.0)


def s_late_lamp(r, rng):
    yy, xx = coords()
    g = grit(rng, 0.8)
    desk = 2590
    img = vgrad(["#0D1B1A", "#122824", "#16312B", "#132A25"], [0, 1300, 2100, desk])
    bx, by = 862, 1962
    a = np.rad2deg(np.arctan2(yy - by, xx - bx))
    d = np.sqrt((xx - bx) ** 2 + (yy - by) ** 2)
    a = np.where(a < -90, a + 360, a)
    cone = smooth(62, 68, a) * (1 - smooth(154, 160, a))
    pool = cone * np.exp(-(d / 720) ** 1.6)
    pool = np.clip(pool + (g - 0.5) * 0.16 * pool, 0, 1)
    warm = ramp(np.clip(pool, 0, 1), ["#2C4A3A", "#B79A5C", "#F5D68C", "#FFF0C0"])
    paint(img, np.clip(pool * 1.25, 0, 0.94), warm)
    light(img, radial(bx, by, 620, 1.2) * (1 - cone), "#E0B45E", 0.045)
    # Desk: lit top edge, front face falling into the dark.
    face = below(np.full(W, desk))
    img = paint(img, face, vgrad(["#4E3325", "#331F18", "#170E0C", "#0C0808"], [desk, desk + 150, desk + 400, DH]))
    topl = np.exp(-((xx - 560) / 520) ** 2)
    edge = Mask((0, desk - 4, DW, desk + 40), 3).rect(-9, desk, DW + 9, desk + 26)
    paint(img, edge, "#5F3F2B")
    paint(img, edge.full() * topl, "#F0C27A", 0.85)
    paint(img, Mask((0, desk + 20, DW, desk + 40), 3).rect(-9, desk + 26, DW + 9, desk + 33), "#120A08", 0.7)
    dr = Mask((60, desk + 60, 1400, 3000), 4)
    for x0, x1 in ((120, 690), (750, 1320)):
        dr.line(P((x0, desk + 84), (x1, desk + 84), (x1, desk + 300), (x0, desk + 300), (x0, desk + 84)), 4)
        dr.dot((x0 + x1) / 2, desk + 190, 15)
    paint(img, dr, "#8A6144", 0.42)
    dark = "#0B1413"

    def prop(p, c, lit=None, amt=0.9):
        """A desk object: dark body, the side that faces the bulb picked out."""
        m = Mask(bbox(p), 4).poly(p)
        paint(img, m, c)
        if lit:
            f = m.full()
            grad = np.clip(1 - np.abs(xx - bx) / 620, 0, 1) * np.clip(1.2 - (yy - by) / 900, 0, 1)
            paint(img, stipple(np.clip(grad, 0, 1), g) * f, lit, amt)

    # Open book under the light.
    for sd in (-1, 1):
        pg = np.vstack([bez((560, desk - 8), (560 + sd * 60, desk - 74), (560 + sd * 236, desk - 34), n=40), [(560 + sd * 244, desk - 12), (560, desk - 4)]])
        shape(img, pg, "#FFF3D2" if sd < 0 else "#F3DDA8")
        ln = Mask(bbox(pg, 10), 4)
        for k in (10, 18, 26):
            ln.line(bez((560, desk - 8 + k * 0.1), (560 + sd * 60, desk - 74 + k), (560 + sd * 240, desk - 34 + k * 0.72), n=40), 1.8)
        paint(img, ln, "#B98F55", 0.75)
    cov = np.vstack([bez((300, desk - 14), (440, desk - 2), (560, desk - 2), n=20), bez((560, desk - 2), (680, desk - 2), (820, desk - 14), n=20), [(822, desk), (298, desk)]])
    shape(img, cov, "#7E2A20")
    # Mug with a little steam.
    mx = 212
    mug = np.vstack([[(mx - 56, desk - 122), (mx + 56, desk - 122)], bez((mx + 56, desk - 122), (mx + 56, desk - 4), (mx + 28, desk), n=16), bez((mx - 28, desk), (mx - 56, desk - 4), (mx - 56, desk - 122), n=16)])
    stroke(img, curve([(mx - 50, desk - 98), (mx - 96, desk - 96), (mx - 92, desk - 44), (mx - 48, desk - 36)], 40), 15, "#31564A")
    prop(mug, "#31564A", "#BBD0A6", 0.85)
    paint(img, silk(rng, mx + 6, desk - 124, desk - 420, 22, 18, 1.0, 1.2, 260) * 0.5, "#F7E6BC")
    # Books and a small plant on the dark side.
    for (x0, x1, y0, y1, c) in [(1150, 1420, desk - 46, desk, "#24413A"), (1168, 1400, desk - 86, desk - 46, "#5B3A28"), (1156, 1408, desk - 122, desk - 86, "#1D332F")]:
        prop(P((x0, y0), (x1, y0), (x1, y1), (x0, y1)), c, "#C39A5C", 0.16)
        paint(img, Mask((x0, y0, x1, y1), 4).rect(x0 + 18, y0 + 6, x0 + 26, y1 - 6), "#C39A5C", 0.5)
    pot = P((1230, desk - 210), (1350, desk - 210), (1334, desk - 122), (1246, desk - 122))
    lf = Mask((1050, 2000, DW, desk), 4)
    for q in range(11):
        an = np.deg2rad(-90 + (q - 5) * 17)
        o, _ = leaf((1290, desk - 204), (1290 + np.cos(an) * rng.uniform(150, 220), desk - 204 + np.sin(an) * rng.uniform(170, 260)), 46, 0.10 * np.sign(q - 5), belly=0.55)
        lf.poly(o)
    paint(img, lf, "#0E211C")
    paint(img, lf.full() * stipple(np.clip(1 - (xx - 1080) / 230, 0, 1) * 0.8, g), "#4C6B48", 0.50)
    prop(pot, "#4A2B1D", "#B9774A", 0.32)
    # The lamp, the one red thing in the room.
    red, red_d = "#D7261E", "#7E1712"
    lx = 1040
    base_ = np.vstack([ellipse(lx, desk - 6, 128, 34, 0, 180, 360, 50), [(lx + 128, desk), (lx - 128, desk)]])
    arm = Mask((700, 1700, DW, desk), 4)
    el, hd = P((1216, 2196))[0], P((924, 1838))[0]
    for off in (-9, 9):
        arm.line([(lx + off, desk - 34), (el[0] + off, el[1])], 8)
        arm.line([(el[0], el[1] + off), (hd[0] + 10, hd[1] + off)], 8)
    paint(img, arm, "#2A1210")
    paint(img, arm.full() * np.clip(1.2 - (xx - 900) / 420, 0.15, 1), red, 0.95)
    paint(img, Mask((700, 1700, DW, desk), 5).dot(el[0], el[1], 25).dot(lx, desk - 38, 20), red_d)
    paint(img, Mask((700, 1700, DW, desk), 5).dot(el[0], el[1], 9).dot(lx, desk - 38, 7), "#F0C27A")
    shape(img, base_, red_d)
    paint(img, Mask(bbox(base_), 4).poly(base_).full() * stipple(np.clip((lx + 20 - xx) / 130, 0, 1), g), red, 0.95)
    S = lambda p: rot(np.asarray(p, np.float64), 20) + [896, 1868]
    shade = np.vstack([bez((-46, -78), (-62, -10), (-150, 62), n=30), bez((-150, 62), (0, 96), (150, 62), n=30), bez((150, 62), (62, -10), (46, -78), n=30), bez((46, -78), (0, -92), (-46, -78), n=14)])
    bulb = S(ellipse(0, 70, 52, 40, n=60))
    paint(img, Mask(bbox(bulb), 5).poly(bulb), "#FFF8E0")
    q = S(shade)
    sm = Mask(bbox(q), 5).poly(q)
    paint(img, sm, red)
    ax = np.deg2rad(20)
    across = ((xx - 896) * np.cos(ax) + (yy - 1868) * np.sin(ax)) / 150
    paint(img, sm.full() * stipple(np.clip(across * 0.9 + 0.35, 0, 1), g), red_d, 0.85)
    paint(img, sm.full() * np.exp(-((across + 0.42) / 0.10) ** 2), "#F47A6A", 0.55)
    neck = S([(-30, -84), (-30, -122), (30, -122), (30, -84)])
    shape(img, neck, red_d)
    stroke(img, S(bez((-150, 62), (0, 96), (150, 62), n=40)), 7, "#FFE3A0", 0.95)
    light(img, radial(872, 1950, 190, 1.2), "#FFDD96", 0.35)
    return out(haloed(img, 40, 0.10, 0.7), rng, 3.0)


def teardrop(h, w, lean=0.0, n=40):
    """Flame outline, base at the origin, tip up."""
    a = bez((lean * h, -h), (w * 0.06, -h * 0.60), (w * 0.72, -h * 0.34), (w * 0.30, -h * 0.03), n)
    b = bez((w * 0.30, -h * 0.03), (0, h * 0.045), (-w * 0.30, -h * 0.03), n=14)
    c = bez((-w * 0.30, -h * 0.03), (-w * 0.72, -h * 0.34), (-w * 0.10, -h * 0.60), (lean * h, -h), n)
    return np.vstack([a, b, c])


def s_campfire(r, rng):
    yy, xx = coords()
    g = grit(rng, 0.8)
    img = vgrad(["#060C11", "#0A161C", "#10242A", "#1B3434", "#2A413A"], [0, 1000, 1700, 2200, 2560])
    stars(img, rng, 420, 2250, size=0.95, gain=0.85, power=6)
    cx = columns()
    fx, fy = 640, 2770
    far = ridge(rng, 2330, 210, 2, 6, 0.42, tilt=80)
    paint(img, below(far), "#142B2D")
    t1 = tree_line(rng, np.full(W, 2590.0) - 40 * np.cos((cx - 700) / 720 * 2), 46, 150, 330, detail=0.6)
    paint(img, t1, "#0E2022")
    light(img, radial(fx, fy - 60, 760, 1.25), "#E8803A", 0.12)
    front = Mask()
    for x, b, h in [(-20, 2790, 1080), (150, 2740, 700), (290, 2700, 430), (1460, 2790, 1180), (1310, 2740, 760), (1190, 2690, 420)]:
        conifer(front, x, b, h, rng, rng.uniform(-6, 6), 0.36, 1.2)
    ff = front.full()
    paint(img, front, "#081314")
    toward = np.clip(ff - ndimage.shift(ff, (-3 * K, 0), order=1), 0, 1)
    side = np.where(xx < fx, np.clip(ff - ndimage.shift(ff, (0, -8 * K), order=1), 0, 1), np.clip(ff - ndimage.shift(ff, (0, 8 * K), order=1), 0, 1))
    paint(img, (side * 0.9 + toward * 0.2) * np.exp(-((xx - fx) ** 2 + (yy - fy) ** 2) / 900 ** 2), "#D9783A", 0.75)
    ground = 2660 + 26 * np.sin(cx / 260) + 16 * fbm1(rng, W, 6, 4)
    gd = below(ground)
    paint(img, gd, vgrad(["#16211C", "#0C1312", "#060A0A"], [2640, 2900, DH]))
    pool = radial(fx, fy + 24, 620, 1.35, 1.0, 0.36) * gd
    paint(img, np.clip(pool * 0.75 + (g - 0.5) * 0.25 * pool, 0, 1), "#C9713A", 0.85)
    grass = Mask((0, 2600, DW, DH), 4)
    for _ in range(620):
        x, y = rng.uniform(0, DW), 2665 + 520 * rng.random() ** 1.2
        h = rng.uniform(8, 22) * (0.5 + (y - 2600) / 420)
        grass.line([(x, y), (x + rng.uniform(-7, 7), y - h)], np.array([3.0, 0.8]))
    paint(img, grass, "#0A1210", 0.55)
    # Tent, a lantern on inside.
    tx, ty = 1075, 2762
    paint(img, blur(Mask().poly(ellipse(tx + 40, ty + 6, 290, 24)).a, 12), "#040706", 0.8)
    body = P((tx - 235, ty), (tx - 18, ty - 316), (tx + 30, ty - 322), (tx + 262, ty - 6))
    tm = Mask(bbox(body), 4).poly(body)
    paint(img, tm, ramp(np.clip((ty - yy) / 330 + (g - 0.5) * 0.12, 0, 1), ["#F0B65C", "#D08A3C", "#8C5426"]))
    right = P((tx + 30, ty - 322), (tx + 262, ty - 6), (tx + 96, ty + 2))
    paint(img, Mask(bbox(right), 4).poly(right), ramp(np.clip((ty - yy) / 330, 0, 1), ["#A9682E", "#6E4220"]), 0.92)
    door = np.vstack([bez((tx - 14, ty - 262), (tx - 60, ty - 90), (tx - 104, ty), n=20), [(tx + 58, ty + 1)], bez((tx + 58, ty + 1), (tx + 20, ty - 110), (tx - 14, ty - 262), n=20)])
    shape(img, door, "#FFE0A0")
    shape(img, np.vstack([bez((tx - 14, ty - 262), (tx + 22, ty - 100), (tx + 6, ty), n=20), [(tx + 58, ty + 1)], bez((tx + 58, ty + 1), (tx + 20, ty - 110), (tx - 14, ty - 262), n=20)]), "#C27C36")
    rope = Mask((tx - 420, ty - 340, DW, ty + 40), 4)
    rope.line([(tx - 18, ty - 316), (tx - 318, ty + 8)], 2.6).line([(tx + 30, ty - 322), (tx + 352, ty + 6)], 2.6).line([(tx - 12, ty - 310), (tx - 6, ty - 340)], 7).line([(tx + 34, ty - 316), (tx + 26, ty - 346)], 7)
    paint(img, rope, "#4E3420")

    def rimmed(polys, c, rim_c, dx):
        a = Mask(None, 3)
        for fn in polys:
            fn(a)
        full = a.a
        hot = np.clip(full - ndimage.shift(full, (2 * K, -dx * K), order=1), 0, 1)
        paint(img, full, c)
        paint(img, hot, rim_c, 0.95)

    # Someone, their dog, and a marshmallow.
    px, py, u = 330, 2752, 2.35
    Q = lambda p: np.asarray(p, np.float64) * u + [px, py]
    rimmed([lambda a: a.line(Q([(-46, 14), (46, 12)]), 30 * u * 0.9)], "#1E1611", "#C7743A", 5)
    rimmed([lambda a: a.poly(Q(curve([(-15, 2), (-19, -26), (-11, -52), (5, -57), (15, -42), (15, -12), (12, 2)], 60, True))),
            lambda a: a.dot(*Q([(5, -70)])[0], 12.4 * u),
            lambda a: a.poly(Q(ellipse(4, -74, 13.4, 13.0, -8, 180, 360))).dot(*Q([(1, -89)])[0], 4.4 * u),
            lambda a: a.line(Q([(0, -5), (33, -15)]), np.array([18, 14]) * u),
            lambda a: a.line(Q([(33, -15), (37, 25)]), np.array([13, 10]) * u),
            lambda a: a.line(Q([(36, 27), (48, 28)]), 8 * u)], "#140F10", "#F09A4E", 6)
    rimmed([lambda a: a.line(Q([(4, -43), (21, -27), (41, -34)]), np.array([10.5, 9, 6.5]) * u), lambda a: a.line(Q([(38, -31), (100, -50)]), 1.7 * u)], "#140F10", "#F09A4E", 4)
    mm = Q([(103, -51)])[0]
    paint(img, Mask((mm[0] - 40, mm[1] - 40, mm[0] + 40, mm[1] + 40), 5).rect(mm[0] - 11, mm[1] - 9, mm[0] + 11, mm[1] + 9, radius=5), "#FFF1D6")
    dx_, dy_, v = 150, 2806, 2.0
    D = lambda p: np.asarray(p, np.float64) * v + [dx_, dy_]
    rimmed([lambda a: a.poly(D(curve([(-16, 0), (-20, -20), (-10, -44), (6, -52), (14, -36), (15, 0)], 60, True))),
            lambda a: a.poly(D(ellipse(12, -60, 14, 11.5, 0))).line(D([(16, -57), (32, -53)]), np.array([13, 8]) * v),
            lambda a: a.poly(D([(2, -66), (-8, -46), (2, -42), (9, -58)])),
            lambda a: a.line(D(bez((-14, -4), (-34, -4), (-40, -22), n=20)), np.linspace(8, 4, 20) * v),
            lambda a: a.line(D([(10, -20), (14, 0)]), 9 * v)], "#1A1210", "#E58F48", 5)
    # Fire: nested tongues over crossed logs.
    lg = Mask((fx - 200, fy - 60, fx + 200, fy + 60), 4)
    lg.line([(fx - 118, fy + 20), (fx + 96, fy - 8)], 27).line([(fx + 118, fy + 20), (fx - 96, fy - 8)], 27)
    for (dx, h, w, ln, c) in [(-34, 200, 128, -0.05, "#C93A1C"), (44, 236, 136, 0.06, "#D5461E"), (4, 306, 168, -0.02, "#E45F22"), (-20, 220, 110, -0.05, "#F58A2E"), (28, 196, 96, 0.08, "#F79A36"),
                              (4, 214, 104, 0.02, "#FFB94E"), (0, 136, 74, -0.03, "#FFE08C"), (2, 78, 46, 0.0, "#FFF6D4")]:
        p = teardrop(h, w, ln) + [fx + dx, fy + 6]
        paint(img, ndimage.gaussian_filter(Mask().poly(p).a, 1.1 * K), c)
    paint(img, lg, "#20120D")
    paint(img, Mask((fx - 200, fy - 60, fx + 200, fy + 60), 4).line([(fx - 106, fy + 8), (fx + 80, fy - 17)], 5).line([(fx + 106, fy + 8), (fx - 80, fy - 17)], 5), "#F27A34", 0.8)
    for i in range(13):
        an = np.pi * i / 12
        x, y = fx + np.cos(an) * 160, fy + 26 + np.sin(an) * 32
        shape(img, ellipse(x, y, rng.uniform(17, 25), rng.uniform(12, 16), n=30), "#3A2A24")
        shape(img, ellipse(x + (fx - x) * 0.05, y - 5, 13, 6, n=24), "#D9783A", 0.7)
    light(img, radial(fx, fy - 120, 250, 1.2), "#FF9A48", 0.34)
    sp = Mask()
    for _ in range(46):
        t = rng.random() ** 1.3
        x, y = fx + rng.normal(0, 26 + 130 * t) + 40 * np.sin(t * 6), fy - 230 - 760 * t
        sp.dot(x, y, rng.uniform(1.6, 4.4) * (1 - 0.5 * t), v=int(255 * (1 - 0.75 * t)))
    paint(img, sp, "#FFB45C")
    return out(haloed(img, 34, 0.22, 0.6), rng, 2.5)


def s_ghost(r, rng):
    yy, xx = coords()
    g = grit(rng, 0.8)
    img = vgrad(["#CFCFC5", "#C6C7BE", "#B9BCB4", "#A9ADA6"], [0, 1300, 2500, 3200])
    light(img, radial(500, 1900, 900, 1.6), "#FFFFFF", 0.09)
    gx, gy = 650, 2690
    paint(img, blur(Mask().poly(ellipse(gx + 26, gy + 158, 205, 30)).a, 20), "#4B504D", 0.60)
    B = lambda p: rot(np.asarray(p, np.float64) * 1.22, -4) + [gx, gy]
    body = curve([(0, -424), (92, -400), (150, -322), (164, -206), (176, -90), (206, 6), (160, 30), (118, -6), (72, 26), (24, -10), (-26, 24), (-74, -8), (-124, 26), (-184, 46), (-172, -40), (-160, -140), (-160, -240), (-146, -330), (-90, -402)], 320, True)
    arm_r = curve([(120, -214), (182, -232), (226, -292)], 40)
    arm_l = curve([(-130, -190), (-190, -164), (-214, -118)], 40)
    m = Mask(bbox(B(body), 90), 4).poly(B(body)).line(B(arm_r), np.linspace(92, 58, 40)).line(B(arm_l), np.linspace(80, 54, 40))
    f = m.full()
    paint(img, m, "#FBFAF4")
    inner = blur(f, 34)
    sidev = np.clip((xx - gx) / 240 * 0.8 + (yy - gy + 160) / 420 * 0.6, 0, 1)
    paint(img, stipple(np.clip((1 - inner) * 0.9 * sidev + sidev * 0.22, 0, 0.55), g, 1.3) * f, "#A9B4B5", 0.55)
    fold = Mask(bbox(B(body), 20), 4)
    for (a, b, c) in [((70, -120), (84, -60), (70, 0)), ((-24, -100), (-14, -50), (-26, 0)), ((-112, -110), (-104, -40), (-124, 6))]:
        fold.line(B(bez(a, b, c, n=30)), 9 * np.sin(np.linspace(0.05, 2.6, 30)))
    paint(img, blur(fold.full(), 3) * f, "#8E9A9C", 0.55)
    face = Mask(bbox(B(body), 20), 5)
    face.poly(B(ellipse(-40, -286, 13.5, 19))).poly(B(ellipse(46, -286, 13.5, 19)))
    face.line(B(bez((-13, -254), (3, -238), (19, -254), n=20)), 6)
    paint(img, face, "#23282A")
    gl = Mask(bbox(B(body), 20), 5)
    for x in (-44, 42):
        p = B([(x, -293)])[0]
        gl.dot(p[0], p[1], 5)
    paint(img, gl, "#FFFFFF")
    for x in (-76, 82):
        p = B([(x, -256)])[0]
        paint(img, radial(p[0], p[1], 27, 2.4, 1.2, 0.8), "#E8907E", 0.62)
    hand_ = B([(232, -304)])[0]
    bx, by, br = 985, 1790, 158
    st = curve([(bx, by + br * 1.25), (bx + 26, by + 330), (bx - 34, by + 470), tuple(hand_)], 120)
    stroke(img, st, 3.6, "#3A3F40")
    stroke(img, curve([tuple(hand_), (hand_[0] - 14, hand_[1] + 34), (hand_[0] + 12, hand_[1] + 66)], 30), 3.2, "#3A3F40")
    egg = curve([(0, -1.10), (0.62, -0.94), (0.985, -0.40), (0.93, 0.24), (0.52, 0.88), (0.0, 1.20), (-0.52, 0.88), (-0.93, 0.24), (-0.985, -0.40), (-0.62, -0.94)], 200, True) * br + [bx, by]
    em = Mask(bbox(egg), 5).poly(egg)
    d = np.sqrt((xx - bx + 52) ** 2 + (yy - by + 70) ** 2) / br
    paint(img, em, ramp(np.clip(d * 0.62 + (g - 0.5) * 0.12, 0, 1), ["#EE5A4A", "#D7261E", "#A41812", "#7C100D"], [0, 0.32, 0.78, 1]))
    knot = P((bx - 17, by + br * 1.27), (bx, by + br * 1.17), (bx + 17, by + br * 1.27))
    shape(img, knot, "#A41812")
    hl = Mask(bbox(egg), 5).line(np.stack([bx + np.cos(np.linspace(3.45, 4.30, 40)) * br * 0.74, by + np.sin(np.linspace(3.45, 4.30, 40)) * br * 0.80], 1), 20 * np.sin(np.linspace(0.2, 2.94, 40)))
    paint(img, blur(hl.full(), 1.2), "#FFFFFF", 0.72)
    return out(paper(img, rng, 0.03, 0.02), rng, 3.0)


def cloud_bank(rng, y, step, rmin, rmax):
    m = Mask()
    x = -120.0
    while x < DW + 160:
        rr = rng.uniform(rmin, rmax)
        cy = y + rng.uniform(-0.25, 0.30) * rr
        m.dot(x, cy, rr).rect(x - rr, cy, x + rr, DH + 5)
        x += rr * step * rng.uniform(0.85, 1.2)
    return m


def s_sleepy_moon(r, rng):
    yy, xx = coords()
    g = grit(rng, 0.8)
    img = vgrad(["#111A2C", "#182640", "#223556", "#2E456A"], [0, 1200, 2100, 2800])
    stars(img, rng, 150, 2300, size=1.0, gain=0.7, power=4, tint="#F6E9C8")
    cx, cy, R_ = 740, 2010, 345
    light(img, radial(cx - 60, cy + 40, 560, 1.4), "#F3D9A0", 0.07)

    def star5(x, y, s, deg):
        a = np.deg2rad(np.arange(10) * 36 - 90)
        rr = np.where(np.arange(10) % 2 == 0, 1.0, 0.50) * s
        p = np.stack([np.cos(a) * rr, np.sin(a) * rr], 1)
        q = np.vstack([np.linspace(p[i], p[(i + 1) % 10], 8, endpoint=False) for i in range(10)])
        k = 4
        q = (np.roll(q, k, 0) + np.roll(q, -k, 0) + np.roll(q, 2, 0) + np.roll(q, -2, 0) + q) / 5
        return rot(q, deg) + [x, y]

    back = cloud_bank(rng, 2470, 1.15, 90, 170)
    paint(img, back, "#3E5680")
    paint(img, back.a * stipple(np.clip(1 - (yy - 2350) / 260, 0, 1) * 0.6, g), "#5A739C", 0.6)
    full = disc(cx, cy, R_, 1.2)
    bite = disc(cx + 176, cy - 92, R_ * 0.83, 1.2)
    moon = full * (1 - bite)
    paint(img, blur(moon, 18), "#0B1324", 0.35)
    d = np.sqrt((xx - cx - 176) ** 2 + (yy - cy + 92) ** 2) / R_
    paint(img, moon, ramp(np.clip((1.45 - d) * 0.95 + (g - 0.5) * 0.10, 0, 1), ["#D9B06A", "#F1D79C", "#FBEEC8"]))
    craters = Mask((cx - 400, cy - 400, cx + 400, cy + 400), 4)
    for x, y, rr in [(-262, -96, 24), (-218, -168, 13), (60, 292, 19), (128, 262, 11), (-300, 20, 12)]:
        craters.dot(cx + x, cy + y, rr)
    paint(img, craters.full() * moon, "#D3AC68", 0.55)
    F = lambda p: rot(np.asarray(p, np.float64), 14) + [cx - 176, cy + 118]
    face = Mask((cx - 400, cy - 100, cx + 200, cy + 400), 5)
    for sd in (-1, 1):
        face.line(F(bez((sd * 74, -8), (sd * 50, 18), (sd * 25, -6), n=24)), 7 * np.sin(np.linspace(0.4, 2.74, 24)) + 1.4)
        for k in (0.2, 0.5, 0.8):
            p = bez((sd * 74, -8), (sd * 50, 18), (sd * 25, -6), n=24)[int(k * 23)]
            face.line(F([p, p + [sd * (k - 0.5) * -14, 13]]), 3.4)
    face.line(F(bez((-15, 38), (0, 53), (15, 38), n=20)), 5.4)
    paint(img, face, "#6B4726")
    for sd in (-1, 1):
        p = F([(sd * 76, 32)])[0]
        paint(img, radial(p[0], p[1], 25, 2.4, 1.25, 0.8) * moon, "#E2875E", 0.60)
    # A star on a thread from the horn.
    hx, hy = cx + 34, cy - 338
    stroke(img, [(hx, hy - 2), (hx, hy + 214)], 2.6, "#F1D79C", 0.85)
    shape(img, star5(hx, hy + 262, 54, 6), "#D7261E", ss=5)
    paint(img, Mask((hx - 80, hy + 180, hx + 80, hy + 340), 5).poly(star5(hx, hy + 262, 54, 6)).full() * stipple(np.clip((xx - hx) / 60 + (yy - hy - 262) / 90, 0, 1), g), "#8E1712", 0.6)
    for x, y, s, a in [(236, 1520, 21, 10), (1220, 1690, 26, -14), (1050, 1370, 15, 20), (330, 2290, 16, 0), (1300, 2160, 17, 12)]:
        shape(img, star5(x, y, s, a), "#F6E3B4", 0.92, ss=5)
    for (y, st, r0, r1, c, hi, sh) in [(2590, 1.12, 100, 190, "#6F88AE", "#8FA6C6", 0.42), (2790, 1.12, 120, 220, "#A9BAD0", "#C6D3E2", 0.38), (3010, 1.10, 130, 230, "#DCE4EC", "#F3F6F8", 0.34)]:
        b = cloud_bank(rng, y, st, r0, r1)
        shadow(img, b, 0, -14, 22, sh, "#0E1930")
        paint(img, b, c)
        paint(img, b.a * stipple(np.clip(1 - (yy - y + r1 * 0.9) / (r1 * 1.3), 0, 1) * 0.8, g), hi, 0.75)
    return out(paper(img, rng, 0.03, 0.02), rng, 2.5)


# --------------------------------------------------------------------------------------------
# Festive
# --------------------------------------------------------------------------------------------

def lamp_flame(img, x, y, h, halo=1.0):
    """An oil lamp flame: amber skin, pale core, a little blue where it leaves the wick."""
    w = h * 0.50
    light(img, radial(x, y - h * 0.45, h * 2.6, 1.15), "#F08A2C", 0.20 * halo)
    light(img, radial(x, y - h * 0.45, h * 0.95, 1.5), "#FFB24E", 0.42 * halo)
    box = (x - h, y - h * 1.3, x + h, y + h * 0.4)
    for k, dy, c, a, soft in [(1.0, 0, "#F2801F", 0.95, 0.040), (0.84, -0.02, "#FFB23C", 1.0, 0.030), (0.62, -0.05, "#FFE08A", 1.0, 0.030), (0.40, -0.09, "#FFFBE8", 1.0, 0.030)]:
        m = Mask(box, 4).poly(teardrop(h * k, w * k, 0.02) + [x, y + h * dy])
        if m.empty:
            return
        win = m.window
        al = (ndimage.gaussian_filter(m.a, soft * h * K) * a)[..., None]
        img[win] = img[win] * (1 - al) + col(c) * al
    paint(img, radial(x, y - h * 0.02, h * 0.10, 2.0), "#5C7FA8", 0.45)
    stroke(img, bez((x - h * 0.05, y + h * 0.10), (x, y + h * 0.02), (x + h * 0.01, y - h * 0.09), n=12), h * 0.045, "#2A130A")


def diya(img, rng, x, y, s, tone, trim="#F6E7C8", g=None):
    """A clay lamp seen from slightly above; x, y is the centre of the bowl's rim, s its half width."""
    yy, xx = coords()
    T = lambda p: np.asarray(p, np.float64) * s + [x, y]
    rim = curve([(-1.0, 0.0), (-0.62, -0.215), (0.0, -0.285), (0.62, -0.225), (1.13, -0.10), (0.70, 0.150), (0.0, 0.265), (-0.68, 0.195)], 160, True)
    bowl = np.vstack([curve([(-1.0, 0.0), (-0.88, 0.32), (-0.52, 0.60), (-0.30, 0.68)], 40), curve([(0.34, 0.68), (0.62, 0.56), (0.95, 0.22), (1.13, -0.10)], 40)])
    ground = y + 0.68 * s
    paint(img, blur(Mask().poly(ellipse(x + s * 0.05, ground + s * 0.03, s * 0.95, s * 0.14)).a, s * 0.10), "#050201", 0.75)
    m = Mask(bbox(T(np.vstack([bowl, rim])), 8), 4).poly(T(np.vstack([bowl, rim[::-1]]))).poly(T(bowl))
    fx, fy = T([(0.93, -0.12)])[0]
    d = np.sqrt((xx - fx) ** 2 + ((yy - fy) * 0.9) ** 2) / s
    side = np.clip(1.10 - d * 0.52 - np.clip((yy - y) / s - 0.10, 0, 1) * 0.55, 0, 1)
    paint(img, m, ramp(np.clip(side + (g - 0.5) * 0.14, 0, 1), tone))
    # Painted band: dots and a scalloped line following the curve of the bowl.
    bf = m.full()
    band = Mask(bbox(T(np.vstack([bowl, rim])), 8), 5)
    for q in np.linspace(-0.80, 0.86, 15):
        yb = 0.36 - 0.13 * q ** 2 - 0.02 * q
        band.dot(*T([(q * 0.95, yb)])[0], s * 0.026)
    a = np.linspace(-0.92, 0.98, 120)
    band.line(T(np.stack([a * 0.93, 0.47 - 0.17 * a ** 2 + 0.024 * np.abs(np.sin(a * 13))], 1)), s * 0.020)
    band.line(T(np.stack([a * 0.98, 0.275 - 0.15 * a ** 2], 1)), s * 0.014)
    paint(img, band.full() * bf, trim, np.clip(0.35 + side * 0.75, 0, 1))
    rm = Mask(bbox(T(rim), 8), 4).poly(T(rim))
    paint(img, rm, ramp(np.clip(side * 1.15, 0, 1), tone[1:]))
    inner = np.asarray(rim) * [0.88, 0.76] + [0.0, 0.004]
    im_ = Mask(bbox(T(rim), 8), 4).poly(T(inner))
    oil = np.clip(1.15 - d * 0.62, 0, 1)
    paint(img, im_, ramp(oil, ["#2A1006", "#7A3A0E", "#D98A26", "#FFD27A"]))
    paint(img, im_.full() * np.exp(-((yy - y + s * 0.02) / (s * 0.05)) ** 2) * np.clip(1.2 - d, 0, 1), "#FFE9B0", 0.55)
    edge = Mask(bbox(T(rim), 8), 4).line(T(np.vstack([rim, rim[:1]])), s * 0.020)
    paint(img, edge, "#FFC987", np.clip(1.15 - d * 0.62, 0.05, 1))
    stroke(img, T(bez((0.35, 0.02), (0.68, -0.02), (0.92, -0.13), n=20)), s * 0.055, "#F1DDB4")
    return fx, fy


def s_diyas(r, rng):
    yy, xx = coords()
    g = grit(rng, 0.8)
    hz = 2260
    img = vgrad(["#0B0504", "#160806", "#260E08", "#3A170B"], [0, 1200, 1900, hz])
    for _ in range(46):
        y = 2080 + rng.normal(0, 150)
        bokeh(img, rng.uniform(-40, DW + 40), y, rng.uniform(16, 62), str(rng.choice(["#F2A03A", "#FFC46A", "#D9641F", "#F2A03A"])), rng.uniform(0.05, 0.26), 4)
    img = paint(img, below(np.full(W, hz), 40), vgrad(["#32140A", "#1F0C07", "#0F0604"], [hz, 2700, DH]))
    clay = ["#2B0E07", "#6E2A14", "#B5532A", "#EE9450"]
    lamps = [(190, 2330, 74), (470, 2300, 66), (980, 2305, 66), (1260, 2335, 74), (330, 2480, 122), (1130, 2490, 124), (690, 2690, 226)]
    # Polished floor: each flame drops a long broken reflection towards us.
    for (x, y, s) in lamps:
        fx = x + s * 0.93
        col_ = np.exp(-((xx - fx) / (s * 0.40)) ** 2) * smooth(y + s * 0.55, y + s * 0.95, yy) * np.exp(-np.clip(yy - y - s * 0.7, 0, None) / (s * 2.3))
        light(img, col_ * (0.70 + 0.6 * noise(rng, 4, 3, cells_y=60)), "#E8802C", 0.42)
        light(img, radial(x + s * 0.3, y + s * 0.75, s * 2.3, 1.4, 1.0, 0.28), "#D9702A", 0.20)
    for i, (x, y, s) in enumerate(lamps):
        lay = img if s > 150 else img.copy()
        fx, fy = diya(lay, rng, x, y, s, clay, g=g)
        lamp_flame(lay, fx, fy, s * 0.92, 1.0 if s > 150 else 0.8)
        if s <= 150:
            sig = 4.5 if s < 90 else 1.6
            x0, x1, y0, y1 = (int(np.clip(v * K, 0, lim)) for v, lim in ((x - s * 4, W), (x + s * 4, W), (y - s * 4, H), (y + s * 2.4, H)))
            for k in range(3):
                img[..., k] = lay[..., k]
            img[y0:y1, x0:x1] = np.stack([ndimage.gaussian_filter(img[y0:y1, x0:x1, k], sig * K) for k in range(3)], -1) if s < 90 else img[y0:y1, x0:x1]
    # Marigold petals scattered in front.
    for _ in range(46):
        x, y = rng.uniform(40, DW - 40), 2900 + 250 * rng.random()
        if abs(x - 690) < 260 and y < 2930:
            continue
        a, s = rng.uniform(0, TAU), rng.uniform(20, 38)
        o, mid = leaf((x, y), (x + np.cos(a) * s * 1.4, y + np.sin(a) * s * 0.7), s * 0.62, rng.uniform(-0.2, 0.2), power=0.55, belly=0.6)
        lum = np.clip(1.15 - np.hypot(x - 800, (y - 2800) * 1.6) / 900, 0.15, 1)
        shape(img, o + [4, 7], "#060202", 0.55)
        shape(img, o, blend("#5A1E08", str(rng.choice(["#F2A02A", "#F07A1C", "#FFBE46"])), lum))
    return out(haloed(img, 46, 0.22, 0.65), rng, 2.5)


def powder(a, g, rng_noise, spread=1.0):
    """Edge of a poured powder shape: soft, granular, a little spilt."""
    return np.clip((blur(a, 2.2 * spread) + (g - 0.5) * 0.52 + (rng_noise - 0.5) * 0.16 - 0.5) * 3.2 + 0.5, 0, 1)


def s_rangoli(r, rng):
    yy, xx = coords()
    g, g2 = grit(rng, 0.9), grit(rng, 0.6)
    stone = noise(rng, 7, 5, 0.55)
    img = ramp(np.clip(0.42 + stone * 0.22 + (g2 - 0.5) * 0.22, 0, 1), ["#4A1D17", "#642A20", "#7B382A"])
    img = img * (1.04 - 0.20 * smooth(1400, 0, yy))[..., None]
    cx, cy = 720, 2520
    pal = {"w": "#F8F1E2", "o": "#F0A22A", "v": "#D9481E", "g": "#5B8C3E", "y": "#F7CE5B", "k": "#A3231C"}
    rough = noise(rng, 60, 3)
    masks = {k: Mask() for k in pal}

    def ring(n, r0, r1, width, key, phase=0.0, belly=0.5, power=0.8, cut=None):
        for i in range(n):
            a = TAU * (i + phase) / n
            e = np.array([np.cos(a), np.sin(a)])
            o, _ = leaf(e * r0 + [cx, cy], e * r1 + [cx, cy], width, 0, 40, power, belly)
            for k in masks:
                if k != key:
                    masks[k].poly(o, 0)
            masks[key].poly(o)

    def outline(n, r0, r1, width, wd, phase=0.0, belly=0.5, power=0.8):
        for i in range(n):
            a = TAU * (i + phase) / n
            e = np.array([np.cos(a), np.sin(a)])
            o, _ = leaf(e * r0 + [cx, cy], e * r1 + [cx, cy], width, 0, 40, power, belly)
            for k in masks:
                if k != "w":
                    masks[k].line(np.vstack([o, o[:1]]), wd, 0)
            masks["w"].line(np.vstack([o, o[:1]]), wd)

    def disc_(rad, key):
        for k in masks:
            masks[k].dot(cx, cy, rad, 255 if k == key else 0)

    def beads(n, rad, size, key, phase=0.0):
        for i in range(n):
            a = TAU * (i + phase) / n
            for k in masks:
                if k != key:
                    masks[k].dot(cx + np.cos(a) * rad, cy + np.sin(a) * rad, size, 0)
            masks[key].dot(cx + np.cos(a) * rad, cy + np.sin(a) * rad, size)

    # Outside in, the way it is not drawn but does overlap.
    beads(48, 850, 12, "w")
    beads(24, 800, 19, "o", 0.5)
    ring(24, 560, 790, 152, "v", belly=0.52)
    outline(24, 560, 790, 152, 11, belly=0.52)
    ring(24, 590, 735, 74, "y", belly=0.50)
    ring(24, 470, 668, 118, "g", 0.5, belly=0.55)
    outline(24, 470, 668, 118, 9, 0.5, belly=0.55)
    disc_(520, "w")
    disc_(507, "k")
    beads(32, 474, 15, "y")
    disc_(440, "w")
    disc_(428, "o")
    ring(16, 215, 424, 112, "v", belly=0.62)
    outline(16, 215, 424, 112, 9, belly=0.62)
    ring(16, 262, 384, 50, "y", belly=0.60)
    disc_(262, "w")
    disc_(250, "g")
    ring(8, 60, 246, 150, "w", belly=0.58)
    ring(8, 76, 224, 112, "k", belly=0.58)
    ring(8, 90, 188, 48, "y", belly=0.55)
    disc_(74, "w")
    disc_(62, "o")
    beads(8, 38, 8, "w")
    total = np.zeros((H, W), F32)
    hs = np.zeros((H, W), F32)
    for k, m in masks.items():
        a = powder(m.a, g, rough)
        total = np.maximum(total, a)
        tone = col(pal[k]) * (0.86 + 0.26 * g2)[..., None]
        paint(img, a, tone)
        hs = hs + blur(m.a, 5)
    # Low side light on the heaped powder.
    gy, gx = np.gradient(blur(hs, 1.5) + 0.16 * (g - 0.5))
    img = img * (1 + np.clip(-(gx + gy) * 2.4, -0.22, 0.22) * total)[..., None]
    spill = Mask()
    for _ in range(1500):
        a, d = rng.uniform(0, TAU), 850 + abs(rng.normal(0, 46))
        spill.dot(cx + np.cos(a) * d, cy + np.sin(a) * d, rng.uniform(0.7, 2.6))
    paint(img, spill, "#F8F1E2", 0.45)
    return out(vign(img, 0.16, 2400), rng, 2.0)


def snow_fir(img, rng, x, base, h, g):
    """The one tree, built bough by bough from the ground up; each bough carries its own snow."""
    yy, xx = coords()
    top = base - h
    paint(img, Mask((x - 40, base - h * 0.14, x + 40, base + 30), 4).rect(x - h * 0.020, base - h * 0.12, x + h * 0.020, base + 14), "#2A221F")
    tiers, spots = 17, []
    for i in range(tiers)[::-1]:
        t = (i + 0.55) / tiers
        y = top + h * 0.90 * t ** 0.94
        reach = h * 0.315 * (0.05 + 0.95 * t ** 0.80) * rng.uniform(0.92, 1.07)
        n = 5 + int(8 * t)
        qs = np.linspace(-1, 1, n) + rng.uniform(-0.05, 0.05, n)
        for q in sorted(qs, key=lambda v: -abs(v)):
            ln = reach * (0.50 + 0.50 * abs(q)) * rng.uniform(0.92, 1.08)
            droop = h * (0.030 + 0.070 * t) * (1.25 - 0.55 * abs(q)) + ln * 0.10
            root, tip = np.array([x + q * reach * 0.10, y - h * 0.030 * (0.4 + t)]), np.array([x + q * reach, y + droop])
            wd = h * (0.026 + 0.052 * t)
            c = bez(root, (root + tip) / 2 + [q * ln * 0.10, -ln * 0.16 * abs(q)], tip, n=26)
            nn = normals(c)
            u = np.linspace(0, 1, 26)
            w = wd * (0.40 + 0.60 * np.sin(np.pi * np.clip(0.16 + 0.80 * u, 0, 1)) ** 0.8) * (1 - 0.62 * u ** 3)
            fringe = 1 + 0.42 * (np.arange(26) % 2) * u ** 0.5
            up = np.sign(nn[:, 1:].mean() or 1) * -1
            lo = c - nn * up * (w * 0.55 * fringe)[:, None]
            hi = c + nn * up * (w * 0.42)[:, None]
            o = np.vstack([hi, [tip + (tip - c[-3]) * 0.55], lo[::-1]])
            m = Mask(bbox(o, 14), 4).poly(o)
            sm = Mask((*(np.array(bbox(o, 14)[:2]) + [0, 8]), *(np.array(bbox(o, 14)[2:]) + [0, 14])), 2).poly(o + [0, 11])
            if m.empty:
                continue
            win = sm.window
            k_ = (ndimage.gaussian_filter(sm.a, 4 * K) * 0.42)[..., None]
            img[win] = img[win] * (1 - k_) + col("#08171B") * k_
            face_ = np.clip(0.50 + 0.46 * q, 0, 1)
            win = m.window
            shade = np.clip(face_ + (g[win] - 0.5) * 0.34 + 0.16 * smooth(0, 1, (yy[win] - c[0, 1]) / (droop + 1)), 0, 1)
            al = m.a[..., None]
            img[win] = img[win] * (1 - al) + ramp(shade, ["#447A62", "#28543F", "#15352D"]) * al
            r0 = int(26 * (0.10 if abs(q) > 0.3 else 0.30))
            sc = (c + nn * up * (w * 0.30)[:, None])[r0:]
            sw = (w * 0.50)[r0:] * (1 + wobble(rng, 26 - r0, 7, 0.32)) * np.sin(np.linspace(0.35, 2.75, 26 - r0)) ** 0.7
            sn = Mask(bbox(sc, wd), 4).line(sc, sw)
            paint(img, sn, ramp(np.array([face_]), ["#FAFCFC", "#DCE7EB", "#A9C0CE"])[0], 0.96)
            j = int(rng.integers(13, 25))
            q_ = lo[j] + [0, -w[j] * 0.15]
            if rng.random() < 0.55 and all(np.hypot(*(q_ - v)) > 62 for v in spots):
                spots.append(q_)
    return top, spots


def s_snowy_night(r, rng):
    yy, xx = coords()
    g = grit(rng, 0.8)
    cx = columns()
    img = vgrad(["#14273A", "#1E3A52", "#33566E", "#567B8F", "#7D9BA8"], [0, 900, 1600, 2150, 2520])
    stars(img, rng, 120, 1500, size=0.9, gain=0.55, power=5)
    far = tree_line(rng, np.full(W, 2500.0) + 30 * np.sin(cx / 210), 90, 70, 200, detail=0.4)
    paint(img, far, "#5B7E91", 0.85)
    paint(img, smooth(2280, 2520, yy) * 0.65, "#8AA6B2")
    back = 2500 + 34 * np.sin(cx / 330 + 1) - 20 * fbm1(rng, W, 4, 4)
    img = paint(img, below(back), vgrad(["#C2D3DB", "#9FB8C5"], [2470, 2700]))
    hill = 2690 - 120 * np.exp(-((cx - 760) / 560) ** 2) + 14 * fbm1(rng, W, 4, 4)
    snow = vgrad(["#EAF1F3", "#C9D9E0", "#9DB6C5", "#7C99AC"], [2560, 2760, 3000, DH])
    img = paint(img, below(hill), snow)
    drift = noise(rng, 3, 4, 0.5, cells_y=22)
    paint(img, stipple(smooth(0.50, 0.92, drift) * 0.55, g) * below(hill + 30), "#7C99AC", 0.45)
    x, base, h = 760, 2620, 1010
    paint(img, blur(Mask().poly([(x - 60, base + 6), (x + 70, base - 4), (x + 560, base + 150), (x + 330, base + 210)]).a, 26) * below(hill), "#5F7F95", 0.55)
    light(img, radial(x, base + 34, 420, 1.4, 1.0, 0.30) * below(hill), "#FFC46A", 0.16)
    top, pts = snow_fir(img, rng, x, base, h, g)
    paint(img, blur(Mask().poly(ellipse(x, base + 18, 92, 15)).a, 8), "#6E8B9E", 0.6)
    bulbs = Mask()
    for (px, py) in pts:
        light(img, radial(px, py, 25, 1.4), "#FFB648", 0.50)
        bulbs.dot(px, py, 6.8)
    paint(img, bulbs, "#FFF0C4")
    a = np.deg2rad(np.arange(10) * 36 - 90)
    rr = np.where(np.arange(10) % 2 == 0, 46.0, 20.0)
    star = np.stack([x + np.cos(a) * rr, top - 6 + np.sin(a) * rr], 1)
    light(img, radial(x, top - 6, 110, 1.2), "#FFC863", 0.42)
    shape(img, star, "#FFE7A6", ss=5)
    for (n, r0, r1, al, soft) in [(420, 1.4, 3.0, 0.60, 0.0), (150, 3.4, 6.0, 0.72, 1.2), (34, 9, 17, 0.50, 5.0)]:
        m = Mask()
        for _ in range(n):
            m.dot(rng.uniform(0, DW), rng.uniform(0, DH), rng.uniform(r0, r1))
        paint(img, blur(m.a, soft) if soft else m.a, "#F4F8FA", al * (0.45 + 0.55 * smooth(200, 1500, yy)))
    return out(img, rng, 2.5)


def burst(acc, rng, x, y, rad, count, colors, gravity=0.18, inner=0.12, width=3.4, willow=False, twinkle=0.0):
    """Sparks thrown on a sphere, so the shell is dense at its rim, then pulled down by gravity."""
    ms = [Mask((x - rad * 1.3, y - rad * 1.3, x + rad * 1.3, y + rad * (2.3 if willow else 1.7)), 3) for _ in colors]
    heads = Mask((x - rad * 1.3, y - rad * 1.3, x + rad * 1.3, y + rad * (2.3 if willow else 1.7)), 4)
    for i in range(count):
        z = rng.uniform(-1, 1)
        a = rng.uniform(0, TAU)
        k = np.sqrt(1 - z * z)
        e = np.array([np.cos(a) * k, np.sin(a) * k]) * rad * rng.uniform(0.92, 1.06)
        t = np.linspace(inner, 1.0, 26)
        p = np.stack([x + e[0] * (1 - (1 - t) ** 1.8), y + e[1] * (1 - (1 - t) ** 1.8) + gravity * rad * t ** 2.2], 1)
        c = int(rng.integers(len(colors)))
        for j in range(25):
            v = (0.10 + 0.90 * t[j] ** 1.7) * (1.0 if not willow else 0.85) * 255
            ms[c].line(p[j:j + 2], width * (0.35 + 0.65 * t[j]), v=v)
        if rng.random() < 0.8:
            heads.dot(p[-1, 0], p[-1, 1], width * rng.uniform(0.55, 1.05))
    for m, c in zip(ms, colors):
        f = m.full()
        light(acc, f, c, 0.95)
        light(acc, blur(f, 9), c, 0.55)
    light(acc, heads.full(), "#FFF6E0", 0.95)
    return acc


def s_fireworks(r, rng):
    yy, xx = coords()
    wl = 2560
    cx = columns()
    img = vgrad(["#04070C", "#070E17", "#0E1C29", "#1B2E3A", "#2C3B40"], [0, 1100, 1800, 2300, wl])
    stars(img, rng, 110, 1300, size=0.8, gain=0.4, power=6)
    smoke = noise(rng, 3, 5, 0.55)
    glow_ = radial(740, 1640, 620, 1.6) * smoke
    light(img, glow_, "#B9763A", 0.075)
    burst(img, rng, 760, 1600, 470, 170, ["#F6B445", "#FFD27A", "#E8923A"], 0.34, 0.10, 3.4, True)
    burst(img, rng, 270, 1960, 235, 110, ["#E0392B", "#F0604A"], 0.16, 0.30, 3.2)
    burst(img, rng, 1190, 2070, 190, 90, ["#F3EBDD", "#CFE0E4"], 0.16, 0.34, 2.8)
    rise = Mask((1000, 1500, 1200, wl), 4)
    for (x0, x1, y1) in [(1010, 1085, 1905)]:
        c = bez((x0, wl - 60), (x0 + 20, (wl + y1) / 2), (x1, y1), n=60)
        for j in range(59):
            rise.line(c[j:j + 2], 1 + 2.4 * j / 59, v=int(20 + 215 * (j / 59) ** 2))
    light(img, rise.full(), "#FFD9A0", 0.9)
    hills = ridge(rng, wl - 40, 130, 2, 6, 0.42, tilt=-50)
    paint(img, below(hills) * (yy < wl), "#0C171E")
    town = Mask((0, wl - 90, DW, wl + 4), 4)
    lights = Mask((0, wl - 90, DW, wl + 4), 4)
    x = -10.0
    while x < DW:
        w = rng.uniform(26, 62)
        h = rng.uniform(16, 52)
        town.rect(x, wl - h, x + w, wl)
        if rng.random() < 0.5:
            town.poly([(x - 4, wl - h + 1), (x + w / 2, wl - h - w * 0.32), (x + w + 4, wl - h + 1)])
        for _ in range(rng.integers(0, 3)):
            lx = x + rng.uniform(6, w - 10)
            ly = wl - rng.uniform(8, max(9, h - 8))
            lights.rect(lx, ly - 5, lx + 5, ly + 1)
        x += w + rng.uniform(-3, 16)
    paint(img, town, "#060C10")
    paint(img, lights, "#FFC670")
    img = haloed(img, 22, 0.25, 0.55)
    img = reflect(img, wl, 1.12, 24, rng, "#050B11", [0.80, 0.62, 0.42], 16)
    m = glitter(Mask(), rng, 720, wl + 6, DH, 1700, 2200, 120, (24, 190), (1.4, 7), 2.4)
    paint(img, m, "#050A0F", 0.45)
    # Two people in a rowing boat, watching.
    bx, by = 520, 2800
    b = Mask((bx - 160, by - 130, bx + 160, by + 40), 5)
    b.poly(np.vstack([bez((bx - 126, by - 24), (bx - 60, by + 24), (bx + 60, by + 24), (bx + 132, by - 26), n=40), bez((bx + 132, by - 26), (bx + 40, by - 8), (bx - 40, by - 8), (bx - 126, by - 24), n=40)]))
    for px, s in [(-26, 1.0), (24, 0.92)]:
        b.dot(bx + px, by - 74 * s, 13 * s).poly(curve([(bx + px - 19 * s, by - 6), (bx + px - 16 * s, by - 46 * s), (bx + px, by - 60 * s), (bx + px + 16 * s, by - 46 * s), (bx + px + 19 * s, by - 6)], 40))
    paint(img, b, "#03070A")
    rf = Mask((bx - 200, by + 10, bx + 200, by + 160), 4)
    for i in range(9):
        rf.line([(bx - 110 + 9 * i + rng.uniform(-10, 10), by + 24 + 13 * i), (bx + 112 - 9 * i + rng.uniform(-10, 10), by + 24 + 13 * i)], 7 - 0.5 * i)
    paint(img, rf, "#03070A", 0.75)
    return out(img, rng, 2.0)


def sky_lantern(img, rng, x, y, s, g, soft=0.0, dim=1.0):
    """A paper sky lantern lit from inside; s is its half width."""
    yy, xx = coords()
    o = np.vstack([curve([(-0.62, 1.18), (-0.90, 0.20), (-0.98, -0.62), (-0.80, -1.12), (-0.40, -1.34), (0.0, -1.40), (0.40, -1.34), (0.80, -1.12), (0.98, -0.62), (0.90, 0.20), (0.62, 1.18)], 120), ellipse(0, 1.18, 0.62, 0.10, 0, 0, 180, 24)])
    p = rot(o * s, rng.uniform(-7, 7)) + [x, y]
    m = Mask(bbox(p, 4), 4).poly(p)
    if m.empty:
        return
    a = m.full()
    light(img, radial(x, y + s * 0.4, s * 2.5, 1.2), "#E8862E", 0.17 * dim)
    v = np.clip((yy - y) / s * 0.42 + 0.55, 0, 1)
    u = (xx - x) / s
    core = np.exp(-((u / 0.62) ** 2 + ((yy - y - s * 0.72) / (s * 0.80)) ** 2))
    t = np.clip(v * 0.52 + core * 0.62 + (g - 0.5) * 0.07 - 0.16 * np.abs(u) ** 2, 0, 1)
    body = ramp(t, ["#7A2A10", "#C45A1C", "#F0963A", "#FFCB74", "#FFF1C6"]) * dim
    if soft:
        paint(img, blur(a, soft), body)
        return
    paint(img, a, body)
    ribs = Mask(bbox(p, 4), 4)
    for q in (-0.52, 0.0, 0.50):
        ribs.line(rot(np.array(bez((q * 0.62, 1.18), (q * 1.12, 0.0), (q * 0.62, -1.36), n=40)) * s, 0) + [x, y], max(1.2, s * 0.016))
    paint(img, ribs.full() * a, "#A84A18", 0.40)
    mouth = ellipse(x, y + 1.18 * s, 0.60 * s, 0.10 * s, n=60)
    paint(img, Mask(bbox(mouth), 4).poly(mouth), "#5A220C", 0.80)
    paint(img, radial(x, y + 1.13 * s, s * 0.15, 2.0, 1.0, 1.1), "#FFF9E2", 0.95)


def s_sky_lanterns(r, rng):
    yy, xx = coords()
    g = grit(rng, 0.8)
    cx = columns()
    wl = 2790
    img = vgrad(["#07131A", "#0B1E28", "#123039", "#1F444B", "#3F5F5C"], [0, 1000, 1800, 2400, wl])
    stars(img, rng, 120, 1500, size=0.8, gain=0.4, power=6)
    light(img, radial(420, wl - 60, 700, 1.5, 1.2, 0.4), "#E8954A", 0.07)
    # They leave from the lower left and drift up to the right, shrinking.
    far = []
    for _ in range(95):
        t = rng.random() ** 0.8
        far.append((260 + 900 * t + rng.normal(0, 250), 2560 - 1750 * t + rng.normal(0, 130), 5 + 13 * (1 - t) * rng.random() + 3))
    for x, y, s in far:
        c = Mask((x - 3 * s, y - 3 * s, x + 3 * s, y + 3 * s), 4).poly(ellipse(x, y, s * 0.8, s * 1.05, n=24))
        fade = 0.45 + 0.55 * smooth(700, 1900, np.array(y))
        light(img, radial(x, y, s * 2.4, 1.3), "#E8862E", 0.22 * float(fade))
        paint(img, c, "#FFC06A", 0.92 * float(fade))
    for x, y, s in [(560, 2210, 40), (820, 1950, 34), (300, 2060, 30), (1130, 1700, 30), (980, 2330, 46), (700, 1640, 24), (1290, 1390, 24), (950, 1340, 19)]:
        sky_lantern(img, rng, x, y, s, g, dim=0.92)
    ridge_ = ridge(rng, wl - 6, 120, 2, 6, 0.42, tilt=130)
    far_ = ridge(rng, wl - 110, 190, 2, 6, 0.42, tilt=-150)
    paint(img, below(far_) * (yy < wl), "#24464A")
    paint(img, below(ridge_) * (yy < wl), "#0C1C20")
    img = haloed(img, 20, 0.18, 0.6)
    img = reflect(img, wl, 1.7, 18, rng, "#0A161B", [0.80, 0.62, 0.45], 16)
    m = glitter(Mask(), rng, 720, wl + 6, DH, 1700, 2000, 70, (24, 160), (1.4, 6), 2.4)
    paint(img, m, "#081217", 0.45)
    sky_lantern(img, rng, 330, 2500, 92, g)
    sky_lantern(img, rng, 1090, 2130, 158, g)
    return out(haloed(img, 40, 0.12, 0.7), rng, 2.5)


def s_red_lanterns(r, rng):
    yy, xx = coords()
    g = grit(rng, 0.8)
    img = vgrad(["#F2E8D8", "#F1E4CF", "#EBD8BC"], [0, 1600, 3200])
    light(img, radial(760, 2100, 1100, 1.7), "#FFE2B4", 0.12)
    gold, gold_d = "#D9A441", "#9C6C22"

    def lantern(x, y, s, tones, fine=True, alpha=1.0):
        """Round silk lantern: ribs foreshorten towards the sides, caps and tassel in gold."""
        cord = Mask((x - 12, 0, x + 12, y), 3).rect(x - 1.8, -5, x + 1.8, y - s * 0.80)
        paint(img, cord, "#7A5A34", 0.75 * alpha)
        ry = s * 0.80
        body = np.stack([x + s * np.sign(np.cos(t := np.linspace(0, TAU, 200))) * np.abs(np.cos(t)) ** 0.92, y + ry * np.sin(t)], 1)
        m = Mask(bbox(body, 8), 4).poly(body)
        a = m.full()
        if fine:
            shadow(img, a, s * 0.16, s * 0.24, s * 0.11, 0.20, "#6B4A2A")
        u, v = (xx - x) / s, (yy - y) / ry
        t_ = np.clip(0.52 + 0.42 * np.sqrt(np.clip(u * u + v * v, 0, 1)) ** 2.2 + 0.20 * u - 0.44 * np.exp(-(((u + 0.10) / 0.46) ** 2 + ((v - 0.16) / 0.50) ** 2)) + (g - 0.5) * 0.12, 0, 1)
        paint(img, a, ramp(t_, tones), alpha)
        ribs, hi = Mask(bbox(body, 8), 4), Mask(bbox(body, 8), 4)
        for q in np.linspace(-0.94, 0.94, 13):
            w = np.sin(q * np.pi / 2)
            c = np.stack([x + s * w * np.cos(np.linspace(-np.pi / 2, np.pi / 2, 60)) ** 0.92, y + ry * np.sin(np.linspace(-np.pi / 2, np.pi / 2, 60))], 1)
            ribs.line(c, s * 0.013)
            hi.line(c + [s * 0.016, 0], s * 0.008)
        paint(img, ribs.full() * a, tones[-1], 0.62 * alpha)
        paint(img, hi.full() * a, "#FFB08A", 0.28 * alpha)
        cap = Mask((x - s, y - s * 1.1, x + s, y + s * 2.4), 5)
        for sd in (-1, 1):
            yc = y + sd * ry * 0.965
            cap.rect(x - s * 0.36, yc - s * 0.055, x + s * 0.36, yc + s * 0.055, radius=s * 0.03)
            cap.rect(x - s * 0.29, yc + sd * s * 0.085 - s * 0.045, x + s * 0.29, yc + sd * s * 0.085 + s * 0.045, radius=s * 0.02)
        ty = y + ry + s * 0.10
        cap.rect(x - s * 0.012, ty, x + s * 0.012, ty + s * 0.22).dot(x, ty + s * 0.24, s * 0.062)
        paint(img, cap, ramp(np.clip((xx - x) / (s * 0.72) + 0.5 + (g - 0.5) * 0.2, 0, 1), ["#F0C766", gold, gold_d]), alpha)
        tas = Mask((x - s, ty, x + s, ty + s * 1.3), 4)
        for q in np.linspace(-1, 1, 17):
            tas.line(bez((x + q * s * 0.040, ty + s * 0.29), (x + q * s * 0.075, ty + s * 0.6), (x + q * s * 0.105 + s * 0.02, ty + s * (0.90 + 0.03 * np.cos(q * 9))), n=16), s * 0.016)
        paint(img, tas, tones[2], alpha)
        paint(img, Mask((x - s, ty, x + s, ty + s), 5).rect(x - s * 0.055, ty + s * 0.29, x + s * 0.055, ty + s * 0.34), gold, alpha)

    faded = ["#EFA98A", "#E79A7C", "#DE8A6C", "#C97456"]
    for x, y, s in [(400, 1470, 74), (1310, 1400, 66), (800, 1790, 88)]:
        lantern(x, y, s, faded, False, 0.62)
    red = ["#FF7A4E", "#E23A26", "#C32219", "#7E1310"]
    lantern(240, 1960, 158, red)
    lantern(1130, 2130, 212, red)
    lantern(560, 2560, 268, red)
    return out(paper(img, rng, 0.04, 0.03), rng, 2.5)


def arch(x, top, half, foot, shoulder=1.0):
    """A pointed keel arch, symmetric about x."""
    rise = half * 1.42 * shoulder
    side = np.vstack([bez((0, 0), (half * 0.10, rise * 0.20), (half * 0.62, rise * 0.30), (half * 0.90, rise * 0.66), n=50), bez((half * 0.90, rise * 0.66), (half * 1.0, rise * 0.80), (half, rise * 1.05), n=24)])
    rt = np.vstack([side, [(half, foot - top)]]) + [x, top]
    lf = np.vstack([side * [-1, 1], [(-half, foot - top)]]) + [x, top]
    return np.vstack([lf[::-1], rt])


def s_crescent_arch(r, rng):
    """Nested paper arches opening on a night sky."""
    yy, xx = coords()
    g = grit(rng, 0.8)
    cx = 720
    sky = vgrad(["#0E2A3A", "#16414E", "#2C6466", "#7E9C82", "#E2C98C"], [1250, 1750, 2300, 2720, 3060])
    img = sky.copy()
    stars(img, rng, 170, 2450, 1250, size=1.0, gain=0.85, power=4, tint="#FBEFCB")
    mx, my, mr = 800, 1850, 150
    paint(img, disc(mx, my, mr + 6, 1.2), sky)
    light(img, radial(mx - 30, my, 330, 1.4), "#F6DFA4", 0.12)
    moon = disc(mx, my, mr, 1.2) * (1 - disc(mx + 62, my - 34, mr * 0.86, 1.2))
    paint(img, moon, ramp(np.clip((yy - my) / (2 * mr) + 0.5 + (g - 0.5) * 0.1, 0, 1), ["#FFF6DA", "#F4DA98"]))
    # A distant town of domes and minarets, two depths of haze.
    for (base, sc, c, xs) in [(2985, 0.80, "#6F9080", [250, 575, 905, 1190]), (3090, 1.16, "#2A5552", [390, 1050])]:
        m = Mask()
        m.rect(-5, base, DW + 5, DH)
        for x in xs:
            w = 118 * sc
            m.rect(x - w, base - 86 * sc, x + w, base + 4)
            o = np.vstack([bez((x - w * 0.86, base - 84 * sc), (x - w * 1.08, base - 190 * sc), (x - w * 0.24, base - 214 * sc), (x, base - 272 * sc), n=40), bez((x, base - 272 * sc), (x + w * 0.24, base - 214 * sc), (x + w * 1.08, base - 190 * sc), (x + w * 0.86, base - 84 * sc), n=40)])
            m.poly(o).line([(x, base - 268 * sc), (x, base - 316 * sc)], 5 * sc)
            for sd in (-1, 1):
                tx = x + sd * w * 1.52
                m.rect(tx - 13 * sc, base - 300 * sc, tx + 13 * sc, base + 4).rect(tx - 21 * sc, base - 246 * sc, tx + 21 * sc, base - 236 * sc)
                m.poly([(tx - 16 * sc, base - 298 * sc), (tx, base - 366 * sc), (tx + 16 * sc, base - 298 * sc)])
        for q in range(26):
            x = q * 60 + rng.uniform(-14, 14)
            m.rect(x, base - rng.uniform(18, 62) * sc, x + rng.uniform(34, 64), base + 4)
        paint(img, m, c)
        paint(img, smooth(base - 60, base + 220, yy) * 0.35, "#E2C98C")
    layers = [(1395, 452, "#245C58", "#1B4B49"), (1235, 540, "#194845", "#133A39"), (1070, 628, "#113835", "#0C2B2A"), (890, 716, "#0B2927", "#081E1E")]
    for i, (top, half, c, c2) in enumerate(layers):
        o = arch(cx, top, half, DH + 60)
        hole = Mask().poly(o).a
        wall = 1 - hole
        sm = blur(np.clip(ndimage.shift(wall, (26 * K, 14 * K), order=1, mode="nearest"), 0, 1), 20)
        paint(img, sm * hole, "#04100F", 0.62)
        tex = vgrad([c, c2], [top, DH])
        paint(img, wall, tex * (0.95 + 0.10 * g)[..., None])
        rim = Mask().line(o, 5).a
        paint(img, rim, "#D9B25E", 0.85 if i == 0 else 0.42)
        if i in (0, 2):
            beads = Mask()
            off = arch(cx, top - 46, half + 40, DH + 60)
            d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(off, axis=0), axis=1))])
            for q in np.arange(0, d[-1], 44):
                beads.dot(np.interp(q, d, off[:, 0]), np.interp(q, d, off[:, 1]), 5.2 if i == 0 else 4.2)
            paint(img, beads, "#D9B25E", 0.75 if i == 0 else 0.34)
    # A brass lantern on a chain from the point of the arch.
    lx, ly, s = 480, 2110, 1.0
    m = Mask((lx - 120, 1500, lx + 120, 2500), 5)
    y0 = float(np.interp(lx, *(lambda o: (o[np.argsort(o[:, 0]), 0], o[np.argsort(o[:, 0]), 1]))(arch(cx, 1395, 452, 1395 + 640)[2:-2])))
    m.line([(lx, y0 - 4), (lx, ly - 120)], 3)
    m.poly([(lx - 12, ly - 118), (lx + 12, ly - 118), (lx + 58, ly - 60), (lx - 58, ly - 60)]).rect(lx - 66, ly - 62, lx + 66, ly - 50)
    m.rect(lx - 54, ly + 74, lx + 54, ly + 86).poly([(lx - 50, ly + 84), (lx + 50, ly + 84), (lx + 16, ly + 118), (lx - 16, ly + 118)]).dot(lx, ly + 126, 9)
    light(img, radial(lx, ly + 14, 210, 1.2), "#FFC463", 0.30)
    glass = P((lx - 60, ly - 52), (lx + 60, ly - 52), (lx + 50, ly + 76), (lx - 50, ly + 76))
    paint(img, Mask(bbox(glass), 4).poly(glass), ramp(np.clip(np.sqrt((xx - lx) ** 2 + (yy - ly - 22) ** 2) / 92, 0, 1), ["#FFF8DC", "#FFD680", "#E0923A"]))
    paint(img, m, "#C79A45")
    lat = Mask((lx - 120, ly - 80, lx + 120, ly + 100), 5)
    for q in (-1, -0.36, 0.36, 1):
        lat.line([(lx + q * 60, ly - 52), (lx + q * 50, ly + 76)], 5)
    for q in (-0.68, 0.0, 0.68):
        c = [(lx + q * 55, ly - 24), (lx + q * 55 + 17, ly + 12), (lx + q * 55, ly + 48), (lx + q * 55 - 17, ly + 12), (lx + q * 55, ly - 24)]
        lat.line(c, 3)
    paint(img, lat, "#8A6426")
    return out(paper(img, rng, 0.03, 0.02), rng, 2.5)


# --------------------------------------------------------------------------------------------
# Recipes
# --------------------------------------------------------------------------------------------

STYLES = {name[2:]: fn for name, fn in list(globals().items()) if name.startswith("s_") and callable(fn)}

RECIPES = [
    # -- Horizons -----------------------------------------------------------------------------
    R("horizons_blue_ridges", "Blue Ridges", "horizons", "blue_ridges", ["mountains", "mist", "sunrise", "forest", "blue"]),
    R("horizons_dune_walker", "Dune Walker", "horizons", "dune", ["desert", "sand", "dusk", "moon", "travel"], True),
    R("horizons_low_moon", "Low Moon", "horizons", "low_moon", ["moon", "sea", "sailboat", "night", "reflection"]),
    R("horizons_fog_valley", "Fog Valley", "horizons", "fog_valley", ["forest", "pine", "fog", "green", "light"]),
    R("horizons_lighthouse", "Lighthouse", "horizons", "lighthouse", ["lighthouse", "coast", "sea", "dusk", "beam"]),
    R("horizons_one_window", "One Window", "horizons", "one_window", ["cabin", "house", "night", "stars", "dark"]),

    # -- City Nights --------------------------------------------------------------------------
    R("city_blue_hour", "Blue Hour", "city", "skyline", ["skyline", "buildings", "water", "evening", "blue"]),
    R("city_red_umbrella", "Red Umbrella", "city", "rain_street", ["rain", "street", "umbrella", "reflection", "night"]),
    R("city_rooftop_cat", "Rooftop Cat", "city", "rooftop_cat", ["cat", "rooftop", "sunset", "string lights", "skyline"], True),
    R("city_last_train", "Last Train", "city", "last_train", ["train", "metro", "night", "black", "amoled"]),
    R("city_night_owls", "Night Owls", "city", "night_owls", ["windows", "apartment", "neighbours", "night", "stories"]),
    R("city_crossing", "Crossing", "city", "crossing", ["umbrella", "zebra crossing", "aerial", "grey", "red"]),

    # -- Zen ----------------------------------------------------------------------------------
    R("zen_enso", "Enso", "zen", "enso", ["enso", "circle", "ink", "brush", "white"]),
    R("zen_seigaiha", "Seigaiha", "zen", "seigaiha", ["waves", "japanese", "pattern", "red sun", "indigo"]),
    R("zen_ink_mountains", "Ink Mountains", "zen", "sumi_peaks", ["sumi", "ink", "mountains", "fisherman", "minimal"]),
    R("zen_sand_garden", "Sand Garden", "zen", "sand_garden", ["sand", "stones", "karesansui", "calm", "beige"]),
    R("zen_koi_pond", "Koi Pond", "zen", "koi", ["koi", "fish", "pond", "lily", "water"], True),

    # -- Botanical ----------------------------------------------------------------------------
    R("botanical_monstera", "Monstera", "botanical", "monstera", ["monstera", "leaves", "tropical", "paper", "green"]),
    R("botanical_ginkgo", "Ginkgo Fall", "botanical", "ginkgo", ["ginkgo", "autumn", "leaves", "yellow", "gold"]),
    R("botanical_wildflowers", "Wildflowers", "botanical", "wildflowers", ["flowers", "poppy", "daisy", "meadow", "spring"]),
    R("botanical_dandelion", "Dandelion", "botanical", "dandelion", ["dandelion", "seeds", "wish", "wind", "blue"], True),
    R("botanical_almond_blossom", "Almond Blossom", "botanical", "almond", ["blossom", "branch", "flowers", "spring", "teal"]),
    R("botanical_fern_print", "Fern Print", "botanical", "cyanotype", ["fern", "cyanotype", "blueprint", "blue", "vintage"]),
    R("botanical_palm_light", "Palm Light", "botanical", "palm_shadow", ["palm", "shadow", "sunlight", "wall", "beige"]),

    # -- Cozy ---------------------------------------------------------------------------------
    R("cozy_cat_nap", "Cat Nap", "cozy", "cat_nap", ["cat", "sleeping", "ginger", "cute", "home"]),
    R("cozy_warm_mug", "Warm Mug", "cozy", "warm_mug", ["coffee", "tea", "mug", "books", "brown"]),
    R("cozy_rainy_window", "Rainy Window", "cozy", "rainy_window", ["rain", "window", "bokeh", "drops", "night"]),
    R("cozy_late_lamp", "Late Lamp", "cozy", "late_lamp", ["lamp", "desk", "study", "book", "green"]),
    R("cozy_campfire", "Campfire", "cozy", "campfire", ["campfire", "tent", "camping", "stars", "dog"]),
    R("cozy_little_ghost", "Little Ghost", "cozy", "ghost", ["ghost", "balloon", "cute", "red", "light"]),
    R("cozy_sleepy_moon", "Sleepy Moon", "cozy", "sleepy_moon", ["moon", "clouds", "sleep", "cute", "stars"]),

    # -- Festive ------------------------------------------------------------------------------
    R("festive_diyas", "Diyas", "festive", "diyas", ["diwali", "diya", "deepavali", "lamp", "lights"], True),
    R("festive_rangoli", "Rangoli", "festive", "rangoli", ["rangoli", "mandala", "diwali", "pongal", "colour"]),
    R("festive_snowy_night", "Snowy Night", "festive", "snowy_night", ["christmas", "snow", "tree", "winter", "lights"]),
    R("festive_fireworks", "Fireworks", "festive", "fireworks", ["fireworks", "new year", "celebration", "lake", "night"]),
    R("festive_sky_lanterns", "Sky Lanterns", "festive", "sky_lanterns", ["lanterns", "sky", "wish", "festival", "night"]),
    R("festive_red_lanterns", "Red Lanterns", "festive", "red_lanterns", ["lanterns", "lunar new year", "red", "gold", "light"]),
    R("festive_crescent_arch", "Crescent Arch", "festive", "crescent_arch", ["ramadan", "eid", "crescent", "moon", "lantern"]),
]

CATEGORIES = [
    {"id": "horizons", "label": "Horizons",
     "keywords": ["landscape", "nature", "mountains", "sea", "desert", "sky", "scenery"]},
    {"id": "city", "label": "City Nights",
     "keywords": ["city", "urban", "skyline", "night", "windows", "rain", "street"]},
    {"id": "zen", "label": "Zen",
     "keywords": ["zen", "japanese", "calm", "ink", "minimal", "meditation", "peace"]},
    {"id": "botanical", "label": "Botanical",
     "keywords": ["plants", "leaves", "flowers", "nature", "garden", "floral"]},
    {"id": "cozy", "label": "Cozy",
     "keywords": ["cozy", "cosy", "cute", "warm", "home", "illustration", "comfort"]},
    {"id": "festive", "label": "Festive",
     "keywords": ["festival", "holiday", "diwali", "christmas", "new year", "eid", "celebration"]},
]


def main() -> int:
    wanted = set(sys.argv[1:])
    selected = [r for r in RECIPES if not wanted or r.id in wanted or wanted & set(r.categories)]
    if not selected:
        print(f"nothing matches {sorted(wanted)}")
        return 1
    ids = [r.id for r in BASE_RECIPES] + [r.id for r in RECIPES]
    if len(set(ids)) != len(ids):
        print("duplicate recipe id")
        return 1
    known = {c["id"] for c in BASE_CATEGORIES + CATEGORIES}
    for r in RECIPES:
        if set(r.categories) - known or r.style not in STYLES:
            print(f"{r.id}: unknown category or style")
            return 1
    folder = Path(os.environ.get("SCENES_OUT", MASTERS))
    if K == 1 or "SCENES_OUT" in os.environ:
        folder.mkdir(parents=True, exist_ok=True)
    else:
        print("a draft scale needs SCENES_OUT, masters/ only takes 1440x3200")
        return 1
    for r in selected:
        image = STYLES[r.style](r, np.random.default_rng(r.seed))
        assert image.size == (W, H), image.size
        image.save(folder / f"{r.id}.png", optimize=True)
        print(f"  {r.id:<28} {r.style}", flush=True)
    print(f"\n{len(selected)} rendered, {len(RECIPES)} recipes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
