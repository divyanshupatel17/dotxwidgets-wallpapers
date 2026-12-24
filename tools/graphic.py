"""
Graphic wallpapers for people with a specific interest: dot art, paper cut, courts, retro,
blueprint and pixel art. Same contract as generate.py (Recipe rows seeded from the id, masters at
1440x3200), kept apart because every piece here is drawn, not sampled from a noise field.

    python tools/graphic.py               # everything
    python tools/graphic.py paper pixel   # categories, styles or ids

Conventions: lengths are in units of the image width unless a function says pixels, so x runs
0..1 and y runs 0..2.222. Hard shapes are rasterised at 3x and box filtered (`cover`) or drawn from
a distance field (`aa`). Pixel art skips both and lives on an exact 10 px grid.
"""

from __future__ import annotations

import heapq
import math
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from generate import (F32, H, MASTERS, R, W, dots, fbm, finish, font, grid, lin, mix, over, ramp, solid,
                      srgb_to_linear, upscale, value_noise)

A = H / W
RED = "#D7261E"
INK = "#0B0B0C"
BONE = "#F3F1EC"
SS = 3


# --------------------------------------------------------------------------------------------
# Shared drawing helpers
# --------------------------------------------------------------------------------------------

def cover(draw, ss=SS):
    """Coverage mask of whatever `draw(d, k)` paints white; k converts width units to its pixels."""
    im = Image.new("L", (W * ss, H * ss), 0)
    draw(ImageDraw.Draw(im), W * ss)
    return np.asarray(im.reduce(ss), F32) / 255


def aa(dist_px):
    """Signed distance in pixels (negative inside) -> coverage."""
    return np.clip(0.5 - dist_px, 0, 1).astype(F32)


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def blur(a, sigma):
    """Gaussian blur; wide ones run at quarter size, which is invisible and 16x cheaper."""
    if sigma < 12:
        return ndimage.gaussian_filter(a, sigma, mode="nearest")
    small = np.asarray(Image.fromarray(a.astype(F32), mode="F").resize((W // 4, H // 4), Image.BOX))
    return upscale(ndimage.gaussian_filter(small, sigma / 4, mode="nearest"))


def shift(a, dx, dy):
    """Integer pixel shift with edge replication."""
    dx, dy = int(round(dx)), int(round(dy))
    p = np.pad(a, ((max(dy, 0), max(-dy, 0)), (max(dx, 0), max(-dx, 0))), mode="edge")
    return p[max(-dy, 0):max(-dy, 0) + a.shape[0], max(-dx, 0):max(-dx, 0) + a.shape[1]]


def spline(pts, n=24, closed=False):
    """Catmull-Rom through the points (centripetal enough for hand-placed outlines)."""
    p = np.asarray(pts, float)
    if closed:
        p = np.vstack([p[-1], p, p[0], p[1]])
    else:
        p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    out = []
    for i in range(1, len(p) - 2):
        a, b, c, d = p[i - 1], p[i], p[i + 1], p[i + 2]
        out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    if not closed:
        out.append(p[-2][None])
    return np.vstack(out)


def poly(d, k, pts, fill=255):
    d.polygon([(float(x) * k, float(y) * k) for x, y in pts], fill=fill)


def stroke(d, k, pts, width, fill=255, caps=True):
    q = [(float(x) * k, float(y) * k) for x, y in pts]
    w = max(1, int(round(width * k)))
    d.line(q, fill=fill, width=w, joint="curve")
    if caps:
        r = w / 2
        for x, y in (q[0], q[-1]):
            d.ellipse([x - r, y - r, x + r, y + r], fill=fill)


def disc(d, k, x, y, r, fill=255):
    d.ellipse([(x - r) * k, (y - r) * k, (x + r) * k, (y + r) * k], fill=fill)


def noise_px(rng, cell, octaves=3, gain=0.5):
    """fbm whose largest feature is about `cell` pixels, normalised to mean 0, std 1."""
    f = fbm(H, W, rng, max(1, round(W / cell)), octaves, gain)
    return ((f - f.mean()) / f.std()).astype(F32)


def to_linear(im):
    return srgb_to_linear(np.asarray(im, np.float64) / 255).astype(F32)


STYLES, CATEGORIES, RECIPES = {}, [], []


# --------------------------------------------------------------------------------------------
# Dot Art: a picture carried only by dot size
# --------------------------------------------------------------------------------------------

def cell_picture(pitch, k=6):
    """x, y sample coordinates (width units), k x k per dot cell."""
    cols, rows = W // pitch, H // pitch
    ox, oy = (W - cols * pitch) / 2 / W, (H - rows * pitch) / 2 / W
    x = (np.arange(cols * k) + 0.5) / k * pitch / W + ox
    y = (np.arange(rows * k) + 0.5) / k * pitch / W + oy
    yy, xx = np.meshgrid(y, x, indexing="ij")
    return xx.astype(F32), yy.astype(F32)


def to_cells(a, k=6):
    h, w = a.shape
    return a.reshape(h // k, k, w // k, k).mean((1, 3)).astype(F32)


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def pic_moon(r, rng, x, y):
    cx, cy, rad = 0.60, 1.62, 0.66
    X, Y = (x - cx) / rad, (y - cy) / rad
    rr = X * X + Y * Y
    Z = np.sqrt(np.clip(1 - rr, 0, 1))
    height = np.zeros_like(x)
    big = [(-0.38, -0.42, 0.17), (0.02, -0.62, 0.10), (-0.62, 0.02, 0.12), (-0.15, -0.05, 0.21), (0.34, -0.36, 0.13),
           (-0.42, 0.42, 0.15), (0.12, 0.42, 0.12), (-0.72, -0.30, 0.07), (0.40, 0.08, 0.09), (-0.20, 0.72, 0.1)]
    small = [(*(rng.normal(0, 0.48, 2)), 0.025 + 0.05 * rng.random() ** 2) for _ in range(70)]
    for (a, b, s) in big + small:
        zc = math.sqrt(max(1 - a * a - b * b, 0.02))
        dist = np.sqrt((X - a) ** 2 + (Y - b) ** 2 + (Z - zc) ** 2) / s
        bowl = np.where(dist < 1, (dist ** 2 - 1) * 0.55, 0) + 0.32 * np.exp(-((dist - 1.02) / 0.16) ** 2)
        height += bowl * s * 0.62
    height += (fbm(*x.shape, rng, 14, 4) - 0.5) * 0.03
    gy, gx = np.gradient(height, y[1, 0] - y[0, 0])
    n = np.stack([X - gx * rad, Y - gy * rad, Z], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-6
    light = np.array([-0.72, -0.58, 0.38])
    light /= np.linalg.norm(light)
    ndl = np.clip(n @ light, 0, 1)
    maria = smooth(0.48, 0.62, fbm(*x.shape, rng, 4, 4))
    lum = np.clip(ndl ** 0.85 * (1.12 - 0.45 * maria), 0, 1) * (rr < 1)
    return lum, [(-0.38 * rad + cx + 0.012, -0.42 * rad + cy + 0.01)]


def pic_cat(r, rng, x, y):
    X, Y = np.abs(x - 0.5), y - 1.50
    sx = x - 0.5
    head = np.hypot(X / 0.40, (Y - 0.03) / 0.335) - 1
    head = head * 0.34
    # Ears: triangles with a slight outward lean.
    def tri(ax, ay, bx, by, cx, cy):
        def e(px, py, qx, qy):
            nx, ny = qy - py, -(qx - px)
            m = math.hypot(nx, ny)
            return ((X - px) * nx + (Y - py) * ny) / m
        return np.maximum.reduce([e(ax, ay, bx, by), e(bx, by, cx, cy), e(cx, cy, ax, ay)])
    ear = tri(0.10, -0.27, 0.335, -0.52, 0.385, -0.10)
    inner = tri(0.17, -0.27, 0.318, -0.435, 0.345, -0.17)
    sil = smin(head, ear, 0.05)
    body = np.hypot(X / 0.62, (Y - 0.92) / 0.72) * 0.62 - 0.62
    sil = smin(sil, body, 0.10)
    ang = np.arctan2(Y - 0.05, X)
    fur = fbm(*x.shape, rng, 40, 2) - 0.5
    rim = np.exp(-np.abs(sil + 0.014 + fur * 0.03) / 0.017) * (sil < 0.012)
    toplight = np.clip(0.55 - Y * 0.9, 0.06, 1)
    streak = np.clip(np.sin(ang * 46 + fur * 9) * 0.5 + 0.5, 0, 1)
    lum = rim * toplight * (0.45 + 0.55 * streak)
    lum += np.exp(-np.abs(inner + 0.004) / 0.012) * 0.16
    # Eyes: almond = intersection of two circles, tilted up at the outside.
    ex, ey = X - 0.175, Y - 0.005
    a = math.radians(-17)
    u, v = ex * math.cos(a) + ey * math.sin(a), -ex * math.sin(a) + ey * math.cos(a)
    R0, half_h = 0.118, 0.073
    off = R0 - half_h
    almond = np.maximum(np.hypot(u, v - off) - R0, np.hypot(u, v + off) - R0)
    iris = np.hypot(ex, ey) / 0.082
    pupil = np.maximum(np.hypot(ex - 0.055, ey) - 0.0745, np.hypot(ex + 0.055, ey) - 0.0745)
    fibres = 0.78 + 0.22 * np.sin(np.arctan2(ey, ex) * 26)
    eye = np.clip(1.12 - 0.62 * iris ** 2, 0.25, 1) * fibres
    eye = np.where(pupil < 0, 0.0, eye)
    eye = np.where(np.hypot(sx - np.sign(sx) * 0.175 + 0.024, ey + 0.030) < 0.0135, 1.0, eye)
    lum = np.where(almond < 0, eye, lum * smooth(0.004, 0.03, almond))
    # Muzzle and whiskers.
    nose = tri(-0.04, 0.150, 0.040, 0.150, 0.0, 0.193)
    lum = np.where(nose < 0.004, 0, lum)
    mouth = np.abs(np.hypot(X - 0.042, Y - 0.200) - 0.042)
    lum = np.maximum(lum, np.exp(-(mouth / 0.006) ** 2) * (Y > 0.205) * 0.34)
    for (y0, y1, bend) in [(0.155, 0.085, 0.03), (0.185, 0.175, 0.02), (0.212, 0.270, -0.01)]:
        t = np.clip((X - 0.11) / 0.37, 0, 1)
        yc = y0 + (y1 - y0) * t + bend * t * (1 - t) * 4 * -1
        lum = np.maximum(lum, np.exp(-((Y - yc) / 0.0045) ** 2) * (X > 0.11) * (X < 0.48) * (0.60 - 0.40 * t))
    return lum, nose < 0.0


def pic_astronaut(r, rng, x, y):
    cx, cy = 0.5, 1.42
    X, Y = x - cx, y - cy
    lum = np.zeros_like(x)
    light = np.array([-0.55, -0.60, 0.58])
    light /= np.linalg.norm(light)

    def shade(nx, ny, nz):
        m = np.sqrt(nx ** 2 + ny ** 2 + nz ** 2) + 1e-6
        return np.clip((nx * light[0] + ny * light[1] + nz * light[2]) / m, 0, 1)

    # Backpack, shoulders and chest under the helmet.
    pack = np.maximum(np.abs(X) - 0.36, np.abs(Y - 0.30) - 0.42)
    lum = np.where(pack < 0, 0.10 + 0.07 * (np.abs(X) > 0.335), lum)
    sh = smin(np.hypot(X / 0.47, (Y - 0.80) / 0.44) * 0.44 - 0.44, np.hypot((np.abs(X) - 0.40) / 0.17, (Y - 0.66) / 0.24) * 0.17 - 0.17, 0.05)
    bulge = np.clip(-sh / 0.30, 0, 1) ** 0.6
    gy, gx = np.gradient(ndimage.gaussian_filter(bulge, 5), x[0, 1] - x[0, 0])
    fold = np.sin((np.abs(X) * 60 + Y * 34) + 3 * np.sin(Y * 11)) * 0.05
    suit = 0.10 + 0.80 * shade(-gx * 0.22, -gy * 0.22, 0.6) + fold
    lum = np.where(sh < 0, suit, lum)
    # Chest pack.
    chest = np.maximum(np.abs(X) - 0.15, np.abs(Y - 0.655) - 0.095)
    lum = np.where(chest < 0.012, 0.0, lum)
    lum = np.where(chest < 0, 0.55, lum)
    for i in range(3):
        lum = np.where(np.hypot(X + 0.085 - i * 0.085, Y - 0.625) < 0.022, 0.05, lum)
    lum = np.where((np.abs(X) < 0.105) & (np.abs(Y - 0.700) < 0.013), 0.05, lum)
    # Neck ring.
    ring = np.hypot(X / 0.275, (Y - 0.325) / 0.085) - 1
    lum = np.where((ring < 0) & (Y > 0.2), 0.25 + 0.55 * np.clip(-X * 2.2 + 0.45, 0, 1), lum)
    lum = np.where((np.abs(ring + 0.27) < 0.07) & (Y > 0.31), 0.03, lum)
    # Shell.
    rad = 0.355
    rr = np.hypot(X, Y) / rad
    nz = np.sqrt(np.clip(1 - rr ** 2, 0, 1))
    shell = 0.09 + 0.98 * shade(X / rad, Y / rad, nz) ** 0.9
    lum = np.where(rr < 1.025, 0, lum)
    lum = np.where(rr < 1, shell, lum)
    for s in (-1, 1):
        ear = np.maximum(np.abs(X - s * 0.345) - 0.038, np.abs(Y - 0.02) - 0.10)
        lum = np.where(ear < 0.010, 0, lum)
        lum = np.where(ear < 0, 0.78 if s < 0 else 0.26, lum)
    # Visor with a lunar horizon mirrored in it.
    vx, vy = X / 0.268, (Y + 0.012) / 0.215
    v = (np.abs(vx) ** 2.7 + np.abs(vy) ** 2.7) ** (1 / 2.7)
    lum = np.where(v < 1.13, np.where(X + Y < -0.05, 0.10, 0.42), lum)
    horizon = 0.40 + 0.30 * vx ** 2 - 0.05 * np.sin(vx * 7 + 1)
    ground = np.clip(0.62 - 0.55 * (vy - horizon), 0, 1) * (0.72 + 0.28 * np.sin(vx * 23 + vy * 31))
    sky = 0.035 + 0.05 * (1 - np.clip(vy + 1, 0, 1))
    visor = np.where(vy > horizon, ground * 0.62, sky)
    earth = np.hypot(vx - 0.34, vy + 0.22) / 0.19
    ez = np.sqrt(np.clip(1 - earth ** 2, 0, 1))
    visor = np.where(earth < 1, 0.10 + 0.95 * np.clip(-(vx - 0.34) / 0.19 * 0.6 - (vy + 0.22) / 0.19 * 0.4 + ez * 0.45, 0, 1), visor)
    sweep = np.abs(np.hypot(vx + 0.02, vy + 0.04) - 0.80)
    gl = np.exp(-(sweep / 0.055) ** 2) * smooth(0.25, 0.75, -vx * 0.75 - vy * 0.65)
    visor = np.clip(visor + gl, 0, 1)
    lum = np.where(v < 1, visor * smooth(0, 0.05, 1 - v) + 0.0, lum)
    red = np.maximum(np.abs(np.abs(X) - 0.40) - 0.075, np.abs(Y - 0.70 - np.abs(X - np.sign(X) * 0.4) * 0.0) - 0.0165) < 0
    red = red & (sh < -0.012) & (X < 0)
    return np.clip(lum, 0, 1), red


def pic_rose(r, rng, x, y):
    cx, cy, rad = 0.5, 1.22, 0.335
    dens = np.zeros_like(x)
    flower = np.zeros(x.shape, bool)
    # Stem and leaves first, the bloom covers their tops.
    ys = np.clip((y - 1.40) / 0.82, 0, 1)
    sx = 0.5 + 0.035 * np.sin(ys * 3.0) - 0.02 * ys
    stem = np.abs(x - sx) - (0.0135 + 0.004 * ys)
    dens = np.where((stem < 0) & (y > 1.4), 0.75 + 0.25 * np.sign(x - sx), dens)
    for (lx, ly, ang, ln, side) in [(0.525, 1.80, -34, 0.30, 1), (0.512, 1.98, 212, 0.27, -1)]:
        a = math.radians(ang)
        u = (x - lx) * math.cos(a) + (y - ly) * math.sin(a)
        v = -(x - lx) * math.sin(a) + (y - ly) * math.cos(a)
        t = np.clip(u / ln, 0, 1)
        half = 0.082 * np.clip(np.sin(np.pi * t ** 0.75), 0, 1) ** 0.9 * (1 + 0.05 * np.sin(t * 60))
        leaf = (np.abs(v) < half) & (u > 0) & (u < ln)
        vein = np.minimum(np.abs(v) / 0.005, np.abs(((u - np.abs(v) * 0.8) / 0.040) % 1 - 0.5) / 0.13)
        shade = np.where(v * side > 0, 0.95, 0.58)
        dens = np.where(leaf, np.where(vein < 1, 0.14, shade), dens)
    # Petals, outermost first, each one lit on its rolled rim and dark where it tucks under.
    N, rim = 34, np.zeros(x.shape, bool)
    for i in range(N):
        s = i / (N - 1)
        a = i * 2.39996 + 0.6
        q = (1 - s) ** 0.82
        ox, oy = cx + math.cos(a) * rad * 0.60 * q, cy + math.sin(a) * rad * 0.52 * q - 0.02 * s
        size = rad * (0.50 * q + 0.105)
        px, py = (x - ox), (y - oy) / 0.92
        th = np.arctan2(py, px) - a
        edge = size * (1 + (0.05 + 0.03 * q) * np.cos(2 * th + i) + 0.045 * q * np.cos(4 * th + i * 2.1))
        d = np.hypot(px, py) / edge
        ins = d < 1
        out = np.cos(th) * d
        lit = smooth(-0.75, 0.95, out)
        face = 1.0 - 0.86 * lit ** 1.3
        face = np.where(d > 1 - 0.022 / size, 0.10 + 0.25 * (out < 0.1), face)
        face = np.maximum(face, 0.30 * q)
        ring = (d >= 1) & (d < 1 + 0.018 / size * 0.9)
        dens = np.where(ring, np.where(flower, 1.0, 0.75), dens)
        rim |= ring
        dens = np.where(ins, face, dens)
        flower |= ins
    return np.clip(dens, 0, 1), flower | rim


def pic_mountain(r, rng, x, y):
    """A terrain marched ray by ray; the grid is small enough to do it honestly."""
    n, span = 900, 2.2  # the terrain covers +-span; the peak stands at the origin
    axis = np.linspace(-span, span, n)
    gx, gz = np.meshgrid(axis, axis)
    rr, th = np.hypot(gx, gz), np.arctan2(gz, gx)
    ridge, amp, tot = np.zeros((n, n)), 1.0, 0.0
    for o in range(6):
        v = np.clip(value_noise(n, n, 5 * 2 ** o, rng), 0, 1)
        ridge += amp * (1 - np.abs(2 * v - 1)) ** 1.6
        tot += amp
        amp *= 0.42
    ridge /= tot
    arms = 0.5 + 0.5 * np.cos(th * 4 + 0.6 + 0.9 * np.sin(rr * 4))
    peak = np.clip(1 - rr / (0.80 + 0.45 * arms), 0, 1) ** 1.25
    hgt = ndimage.gaussian_filter(1.02 * peak + 0.40 * ridge * (1 - 0.55 * peak) - 0.10, 1.1).astype(F32)
    dy, dx = np.gradient(hgt, axis[1] - axis[0])
    light = np.array([-0.80, 0.52, -0.30])
    light /= np.linalg.norm(light)
    lam = (-dx * light[0] + light[1] - dy * light[2]) / np.sqrt(dx ** 2 + dy ** 2 + 1)
    cam, f = np.array([0.06, 0.62, -2.15]), 1.55
    dirx, diry, dirz = (x - 0.5) / f, -(y - 1.32) / f, np.ones_like(x)
    t, hit = np.full(x.shape, 0.55), np.zeros(x.shape, bool)

    def at(field, t):
        px, pz = cam[0] + dirx * t, cam[2] + dirz * t
        return ndimage.map_coordinates(field, [(pz + span) / (2 * span) * (n - 1), (px + span) / (2 * span) * (n - 1)], order=1, mode="nearest")
    for _ in range(300):
        hit |= (cam[1] + diry * t < at(hgt, t)) & (t < 3.6)
        t = np.where(hit, t, t + 0.0105)
    level = cam[1] + diry * t
    # The valley drowns in dark so the bottom of the screen stays quiet for icons.
    lum = np.where(hit, 1.25 * np.clip(at(np.clip(lam, 0, 1), t) - 0.30, 0, 1) ** 1.1 * smooth(-0.02, 0.55, level), 0)
    sun = np.hypot(x - 0.735, y - 1.035) < 0.098
    return np.clip(lum, 0, 1), sun & ~hit


def pic_wave(r, rng, x, y):
    """A breaking wave as a cut block print: bands of water follow the curl, foam breaks at the lip."""
    h, w = x.shape
    k = w * 3

    def mask(pts):
        im = Image.new("L", (w * 3, h * 3), 0)
        poly(ImageDraw.Draw(im), k, pts)
        return np.asarray(im.reduce(3), F32) / 255

    y0 = 0.10
    back = spline([(1.25, 1.66), (1.05, 1.36), (0.90, 1.13), (0.74, 0.99), (0.56, 0.945), (0.39, 0.975), (0.26, 1.06),
                   (0.185, 1.18), (0.170, 1.275)])
    face = spline([(0.170, 1.275), (0.225, 1.235), (0.300, 1.195), (0.40, 1.180), (0.49, 1.215), (0.555, 1.30), (0.575, 1.42),
                   (0.545, 1.56), (0.46, 1.68), (0.33, 1.765), (0.15, 1.81), (-0.1, 1.83)])
    body = np.vstack([back, face, [(-0.1, 2.4), (1.25, 2.4)]]) + [0, y0]
    m = mask(body)
    # Distance to the outer edge drives the bands.
    im = Image.new("L", (w, h), 255)
    ImageDraw.Draw(im).line([(px * w, (py + y0) * w) for px, py in back], fill=0, width=1)
    dback = ndimage.distance_transform_edt(np.asarray(im) > 0) / w
    im = Image.new("L", (w, h), 255)
    ImageDraw.Draw(im).line([(px * w, (py + y0) * w) for px, py in face], fill=0, width=1)
    dface = ndimage.distance_transform_edt(np.asarray(im) > 0) / w
    q = dface / (dface + dback + 1e-4)
    band = 0.5 + 0.5 * np.cos(q * 2 * np.pi * 4.0)
    dens = np.where(m > 0.5, 0.20 + 0.80 * smooth(0.25, 0.75, band), 0)
    # Foam: rows of round scallops riding the lip, the biggest where it is about to fall.
    foam = np.full(x.shape, 9.0, F32)
    lip = np.vstack([back[-104:], face[:70]]) + [0, y0]
    seg = np.r_[0, np.cumsum(np.hypot(*np.diff(lip, axis=0).T))]
    along = 0.0
    while along < seg[-1]:
        px, py = np.interp(along, seg, lip[:, 0]), np.interp(along, seg, lip[:, 1])
        peak = math.exp(-((along / seg[-1] - 0.60) / 0.22) ** 2)
        rad = 0.017 + 0.027 * peak
        foam = np.minimum(foam, np.hypot(x - px, y - py) - rad)
        along += rad * 1.35
    dens = np.where(foam < 0.0, 0.0, dens)
    dens = np.where((foam >= 0) & (foam < 0.011), 1.0, dens)
    step = 16 / W
    for _ in range(38):
        a = rng.random() ** 0.8
        px, py = 0.145 - 0.13 * a * rng.random() + 0.05 * (1 - a), 1.415 + y0 + 0.24 * a
        gx, gy = (math.floor(px / step) + 0.5) * step, (math.floor(py / step) + 0.5) * step
        dens = np.where(np.maximum(np.abs(x - gx), np.abs(y - gy)) < step / 2, 0.25 + 0.75 * (1 - a), dens)
    # Foreground swell.
    for (yb, amp, ph) in [(1.86, 0.045, 0.3), (2.00, 0.040, 2.2), (2.12, 0.030, 4.4)]:
        yc = yb + amp * np.sin(x * 6.5 + ph) + 0.4 * amp * np.sin(x * 15 + ph * 2)
        dens = np.where(y > yc, np.clip(0.98 - (y - yc) / 0.16, 0.16, 1), dens)
        dens = np.where((y <= yc) & (y > yc - 0.016), 0.0, dens)
    sun = np.hypot(x - 0.36, y - 1.475) < 0.088
    return dens, sun & (m < 0.5)


def style_dotart(r, rng):
    pitch, k = 16, 6
    x, y = cell_picture(pitch, k)
    val, hot = globals()["pic_" + r.p["kind"]](r, rng, x, y)
    v = np.sqrt(np.clip(to_cells(np.asarray(val, F32), k), 0, 1))
    bg, ink, faint, faint_a = {"dark": ("#0A0A0B", "#F1EFEA", "#FFFFFF", 0.10), "light": (BONE, "#141415", "#141415", 0.22)}[r.p["paper"]]
    if isinstance(hot, list):
        cols, rows = W // pitch, H // pitch
        h = np.zeros((rows, cols), F32)
        for (hx, hy) in hot:
            h[int((hy * W - (H - rows * pitch) / 2) // pitch), int(hx * W // pitch)] = 1
    else:
        h = (to_cells(hot.astype(F32), k) > r.p.get("hot_cut", 0.5)).astype(F32)
    img = solid(bg)
    floor = r.p.get("floor", 0.20)
    img = over(img, faint, dots(np.full(v.shape, floor, F32) * (v < floor) * (h < 0.5), pitch, 0.47) * faint_a)
    v = np.where(v < floor * 0.8, 0, v)
    img = over(img, ink, dots(v * (h < 0.5), pitch, 0.47))
    hv = np.maximum(v, 0.9) if r.p.get("hot_full", True) else np.maximum(v, 0.15)
    img = over(img, RED if r.p["paper"] == "light" else "#E3241B", dots(hv * h, pitch, 0.47))
    return finish(img, 1.2, rng)


STYLES["dotart"] = style_dotart

CATEGORIES.append(
    {"id": "dot_art", "label": "Dot Art",
     "keywords": ["dots", "halftone", "picture", "stipple", "portrait", "monochrome"]})

RECIPES += [
    R("dotart_moon", "Landing Site", "dot_art", "dotart", ["moon", "craters", "space", "night"], kind="moon", paper="dark"),
    R("dotart_cat", "Night Cat", "dot_art", "dotart", ["cat", "eyes", "pet", "black"], True, kind="cat", paper="dark"),
    R("dotart_astronaut", "Astronaut", "dot_art", "dotart", ["astronaut", "helmet", "space"], kind="astronaut", paper="dark"),
    R("dotart_rose", "Rose", "dot_art", "dotart", ["rose", "flower", "red", "romantic"], kind="rose", paper="light", hot_full=False, hot_cut=0.02),
    R("dotart_mountain", "Summit", "dot_art", "dotart", ["mountain", "peak", "hiking", "sun"], kind="mountain", paper="dark"),
    R("dotart_wave", "Breaker", "dot_art", "dotart", ["wave", "ocean", "surf", "sea"], kind="wave", paper="light"),
]


# --------------------------------------------------------------------------------------------
# Paper Cut: sheets of real thickness, each one shading everything already underneath it
# --------------------------------------------------------------------------------------------

class Collage:
    """Stacks sheets back to front. `light` points from the page towards the lamp, y down."""

    def __init__(self, rng, base, light=(-0.55, -0.83), tooth=1.7):
        self.rng, self.light, self.tooth = rng, light, tooth
        self.grain = self._fibres()
        self.shade = np.ones((H, W), F32)
        self.img = solid(base) * self._texture()[..., None]

    def _fibres(self):
        rng = self.rng
        im = Image.new("L", (W, H), 128)
        d = ImageDraw.Draw(im)
        n = 26000
        px, py, a = rng.random(n) * W, rng.random(n) * H, rng.random(n) * np.pi
        ln, bend, val = 8 + rng.random(n) ** 2 * 40, rng.normal(0, 0.5, n), 128 + rng.normal(0, 34, n)
        for i in range(n):
            c, s, l = math.cos(a[i]), math.sin(a[i]), ln[i]
            q = bend[i] * l * 0.4
            d.line([(px[i], py[i]), (px[i] + c * l / 2 - s * q, py[i] + s * l / 2 + c * q), (px[i] + c * l, py[i] + s * l)], fill=int(val[i]))
        f = ndimage.gaussian_filter(np.asarray(im, F32) / 255 - 0.5, 0.8)
        f += ndimage.gaussian_filter(rng.normal(0, 0.16, (H, W)).astype(F32), 0.9)
        f += ndimage.gaussian_filter(rng.normal(0, 0.9, (H, W)).astype(F32), 3.0) * 0.7
        return f

    def _texture(self):
        """A fresh cut from the same ream: rolled and flipped so no two sheets share fibres."""
        g = np.roll(self.grain, (int(self.rng.integers(H)), int(self.rng.integers(W))), (0, 1))
        if self.rng.random() < 0.5:
            g = g[:, ::-1]
        lx, ly = self.light
        bump = (g - np.roll(g, 1, 1)) * -lx + (g - np.roll(g, 1, 0)) * -ly
        mottle = noise_px(self.rng, 700, 3)
        return (1 + self.tooth * (0.30 * bump + 0.10 * g + 0.010 * mottle)).astype(F32)

    def sheet(self, mask, color, lift=1.0, wash=None, edge=1.0, strength=1.0):
        """mask: coverage. lift: height above the sheet below, which sets shadow reach and softness."""
        lx, ly = self.light
        light = np.ones((H, W), F32)
        for reach, sigma, dark in ((3, 2.5, 0.34), (12, 10, 0.34), (34, 30, 0.34), (70, 70, 0.22)):
            reach, sigma = reach * lift, max(sigma * lift, 1.5)
            light *= 1 - dark * strength * blur(shift(mask, -lx * reach, -ly * reach), sigma)
        # Shadows on paper are never neutral: bounce keeps them a touch warmer than black.
        tint = np.stack([light ** 0.94, light, light ** 1.03], -1)
        self.img *= tint
        face = lin(color).astype(F32) * self._texture()[..., None]
        if wash is not None:
            face = face * wash[..., None]
        rim = np.clip(mask - shift(mask, -lx * 3.2, -ly * 3.2), 0, 1)
        back = np.clip(mask - shift(mask, lx * 2.4, ly * 2.4), 0, 1)
        face = mix(face, np.minimum(face * 1.25 + 0.16, 1.0), ndimage.gaussian_filter(rim, 0.5) * 0.75 * edge)
        face = face * (1 - 0.22 * edge * back)[..., None]
        self.img = self.img * (1 - mask[..., None]) + face * mask[..., None]

    def done(self, vignette=0.10, grain=1.4):
        y, x = grid()
        d = np.hypot(x - 0.5 - self.light[0] * 0.3, (y - A / 2) * 0.62 - self.light[1] * 0.3)
        return finish(self.img * (1.03 - vignette * d ** 1.6)[..., None], grain, self.rng)


def below(curve_x, curve_y):
    """Sheet covering everything under a skyline."""
    pts = [(-0.05, A + 0.05), *zip(curve_x, curve_y), (1.05, A + 0.05)]
    return cover(lambda d, k: poly(d, k, pts))


def swell(x, base, amp, length, phase, sharp=0.35):
    """Trochoidal water line: rounded troughs, tighter crests."""
    a = 2 * np.pi * x / length + phase
    return base - amp * (np.cos(a) + sharp * np.cos(2 * a)) / (1 + sharp * 0.4)


def paper_boat(r, rng):
    c = Collage(rng, "#EFE6D6", light=(-0.50, 0.42))
    x = np.linspace(-0.05, 1.05, 400)
    c.sheet(cover(lambda d, k: disc(d, k, 0.70, 0.90, 0.135)), "#F6EFE2", 0.8)
    rows = [("#C4D0D0", 1.24, 0.030, 0.66, 0.4), ("#97B0B8", 1.36, 0.038, 0.78, 2.4), ("#5F8699", 1.50, 0.045, 0.70, 4.6),
            ("#335F79", 1.67, 0.050, 0.86, 0.9), ("#1B415A", 1.84, 0.055, 0.76, 3.2), ("#0E2A3E", 2.02, 0.050, 0.92, 5.4)]
    for i, (col, base, amp, ln, ph) in enumerate(rows):
        if i == 3:
            # Folded boat, sitting in the water between two sheets and leaning with the swell.
            t = math.radians(-7)
            def at(px, py):
                px, py = px * 0.92, py * 0.92
                return (0.395 + px * math.cos(t) - py * math.sin(t), 1.612 + px * math.sin(t) + py * math.cos(t))
            sail = [at(-0.105, 0.0), at(0.0, -0.205), at(0.105, 0.0)]
            hull = [at(-0.235, -0.062), at(-0.105, 0.0), at(0.105, 0.0), at(0.235, -0.062), at(0.135, 0.105), at(-0.135, 0.105)]
            c.sheet(cover(lambda d, k: poly(d, k, sail)), "#FBF8F2", 0.5)
            half = [at(0.0, -0.205), at(0.105, 0.0), at(0.0, 0.0)]
            c.sheet(cover(lambda d, k: poly(d, k, half)), "#E2DCD0", 0.10, edge=0.4, strength=0.4)
            c.sheet(cover(lambda d, k: poly(d, k, hull)), "#D7301F", 0.4)
            keel = [at(0.0, 0.0), at(0.105, 0.0), at(0.235, -0.062), at(0.135, 0.105), at(0.0, 0.105)]
            c.sheet(cover(lambda d, k: poly(d, k, keel)), "#B92316", 0.10, edge=0.4, strength=0.4)
        c.sheet(below(x, swell(x, base, amp, ln, ph)), col, 0.9 + 0.12 * i)
    return c.done()


def conifer(x, y, h, tiers=4, w=0.36):
    """Outline of a cut-out fir standing on (x, y)."""
    left = []
    for i in range(tiers):
        t1 = (i + 1) / tiers
        left += [(-w * h * (0.10 + 0.90 * t1) * 0.5, -h * (1 - t1 * 0.88)), (-w * h * (0.05 + 0.62 * t1) * 0.5, -h * (1 - t1 * 0.88))]
    left = [(0, -h)] + left[:-1]
    trunk = [(-0.022 * h, -h * 0.12), (-0.022 * h, 0.03)]
    half = left + trunk
    return [(x + px, y + py) for px, py in half] + [(x - px, y + py) for px, py in half[::-1]]


def paper_hills(r, rng):
    c = Collage(rng, "#F2EBDC", light=(0.62, 0.30))
    x = np.linspace(-0.05, 1.05, 500)
    c.sheet(cover(lambda d, k: disc(d, k, 0.31, 1.06, 0.118)), "#F3C64B", 0.7)
    def ridge(base, tilt, amp, ln, ph):
        return base + tilt * (x - 0.5) - amp * np.sin(2 * np.pi * x / ln + ph) - 0.3 * amp * np.sin(2 * np.pi * x / (ln * 0.43) + ph * 2.1)
    rows = [("#D5DCC6", 1.20, -0.06, 0.060, 1.15, 0.6, 0), ("#B4C3A2", 1.36, 0.10, 0.050, 0.95, 3.4, 0),
            ("#8DA680", 1.50, -0.12, 0.048, 1.20, 5.4, 7), ("#5F8362", 1.67, 0.09, 0.045, 1.05, 1.9, 0),
            ("#3B6350", 1.84, -0.08, 0.042, 1.25, 4.2, 6), ("#1F4239", 2.03, 0.05, 0.036, 1.10, 0.4, 0)]
    for i, (col, base, tilt, amp, ln, ph, trees) in enumerate(rows):
        yy = ridge(base, tilt, amp, ln, ph)
        pts = [(-0.05, A + 0.05), *zip(x, yy), (1.05, A + 0.05)]
        spots = []
        if trees:
            for g in range(trees):
                tx = {2: 0.60, 4: 0.03}[i] + {2: 0.052, 4: 0.066}[i] * g + rng.normal(0, 0.007)
                spots.append((tx, float(np.interp(tx, x, yy)), {2: 0.085, 4: 0.150}[i] * (0.72 + 0.5 * rng.random())))
        def draw(d, k):
            poly(d, k, pts)
            for (tx, ty, th) in spots:
                poly(d, k, conifer(tx, ty, th))
        if i == 3:
            # The one house, its foot tucked behind the hill.
            hx = 0.70
            hy = float(np.interp(hx, x, yy)) - 0.004
            c.sheet(cover(lambda d, k: d.rectangle([(hx - 0.050) * k, (hy - 0.062) * k, (hx + 0.050) * k, (hy + 0.03) * k], fill=255)), "#FAF5EA", 0.30)
            c.sheet(cover(lambda d, k: d.rectangle([(hx - 0.013) * k, (hy - 0.038) * k, (hx + 0.013) * k, (hy + 0.03) * k], fill=255)), "#3A4A44", 0.08)
            c.sheet(cover(lambda d, k: poly(d, k, [(hx - 0.066, hy - 0.056), (hx, hy - 0.116), (hx + 0.066, hy - 0.056)])), RED, 0.22)
        c.sheet(cover(draw), col, 0.85 + 0.12 * i)
    return c.done()


def paper_canyon(r, rng):
    c = Collage(rng, "#F7E7C6", light=(-0.42, -0.70))
    y = np.linspace(-0.05, A + 0.05, 420)
    cols = ["#F2CF9B", "#E8AE74", "#D98A52", "#C2683B", "#A04A2C", "#763122", "#4C1F1B", "#2A1214"]
    c.sheet(cover(lambda d, k: disc(d, k, 0.560, 0.98, 0.070)), "#FFFDF6", 0.4)
    n = len(cols)
    for i, col in enumerate(cols):
        t = i / (n - 1)
        def wall(side):
            wob = np.zeros_like(y)
            for (ln, amp) in ((1.35, 0.055), (0.62, 0.030), (0.27, 0.013)):
                wob += amp * np.sin(2 * np.pi * y / ln + rng.random() * 0.9 + t * 1.6 + side * 1.9 + (0.27 / ln) * i)
            # Wide sky at the top, squeezed to a slot two thirds down.
            open_ = 0.060 + 0.27 * t ** 0.92 + (0.10 + 0.34 * t) * (1 - smooth(0.05, 1.45, y)) * 1.35
            throat = 1 + 0.35 * smooth(1.7, 2.3, y)
            return 0.515 + 0.10 * (1 - t) * np.sin(y * 2.3 + 0.6) + side * (open_ * throat + wob * (0.55 + 0.6 * t))
        L, Rr = wall(-1), wall(1)
        def draw(d, k):
            poly(d, k, [(-0.05, -0.05), *zip(L, y), (-0.05, A + 0.05)])
            poly(d, k, [(1.05, -0.05), *zip(Rr, y), (1.05, A + 0.05)])
        c.sheet(cover(draw), col, 0.8 + 0.22 * i)
    return c.done(0.05)


def cloud_mask(cx, base, width, height, rng, puffs=7, flat=True):
    xs = np.linspace(-1, 1, puffs)
    parts = []
    for u in xs:
        env = math.sqrt(max(1 - (u * 0.93) ** 2, 0.06))
        rad = height * (0.30 + 0.34 * env) * (0.85 + 0.35 * rng.random())
        parts.append((cx + u * width * 0.40 + rng.normal(0, 0.006), base - height * env * 0.52 * (0.8 + 0.35 * rng.random()), rad))

    def draw(d, k):
        for px, py, pr in parts:
            disc(d, k, px, py, pr)
        y0 = min(p[1] for p in parts)
        d.rounded_rectangle([(cx - width * 0.52) * k, (base - height * 0.36) * k, (cx + width * 0.52) * k, base * k], radius=height * 0.18 * k, fill=255)
        d.rectangle([(cx - width * 0.36) * k, (y0 + height * 0.2) * k, (cx + width * 0.36) * k, (base - 0.004) * k], fill=255)
    return cover(draw)


def bank(rng, base, rad, x):
    """Endless cloud bank: a skyline of overlapping discs."""
    px, parts = -0.1, []
    while px < 1.15:
        rr = rad * (0.62 + 0.75 * rng.random())
        parts.append((px, base + rng.normal(0, rad * 0.22), rr))
        px += rr * (0.95 + 0.35 * rng.random())

    def draw(d, k):
        for q in parts:
            disc(d, k, *q)
        d.rectangle([-10, (base + rad * 0.15) * k, 1.1 * k, 2.4 * k], fill=255)
    return cover(draw)


def paper_balloon(r, rng):
    c = Collage(rng, "#A9C6D8", light=(-0.50, -0.62))
    c.sheet(bank(rng, 1.56, 0.115, None), "#BFD5E2", 1.0, strength=0.75)
    c.sheet(cloud_mask(0.20, 1.17, 0.36, 0.115, rng, 5), "#DCE8EE", 0.9, strength=0.8)
    c.sheet(bank(rng, 1.72, 0.125, None), "#D3E2EA", 1.2, strength=0.75)
    # Balloon: teardrop with a knot and a slack string.
    bx, by, br = 0.635, 1.235, 0.128
    a = np.linspace(0, 2 * np.pi, 160)
    sag = np.where(np.sin(a) > 0, np.sin(a) ** 3 * 0.17, 0)
    body = np.c_[bx + br * np.cos(a) * (1 - sag * 0.55), by + br * np.sin(a) * 1.10 + br * sag]
    knot_y = body[:, 1].max()
    string = spline([(bx, knot_y + 0.01), (bx - 0.020, knot_y + 0.12), (bx + 0.022, knot_y + 0.25), (bx - 0.006, knot_y + 0.42)])
    c.sheet(cover(lambda d, k: stroke(d, k, string, 0.0034)), "#F7F4EC", 0.35, edge=0.0)
    def draw(d, k):
        poly(d, k, body)
        poly(d, k, [(bx - 0.016, knot_y + 0.018), (bx, knot_y - 0.012), (bx + 0.016, knot_y + 0.018)])
    c.sheet(cover(draw), RED, 1.5)
    shine = spline([(bx - 0.084, by - 0.018), (bx - 0.072, by - 0.066), (bx - 0.034, by - 0.099)])
    c.sheet(cover(lambda d, k: stroke(d, k, shine, 0.015)), "#EE6A58", 0.06, edge=0.3, strength=0.3)
    c.sheet(bank(rng, 1.90, 0.135, None), "#E9F0F3", 1.5, strength=0.75)
    c.sheet(bank(rng, 2.08, 0.125, None), "#FBFCFB", 1.8, strength=0.75)
    return c.done(0.06)


def paper_relief(r, rng):
    y, x = grid()
    q = upscale(fbm(H // 8, W // 8, rng, 2, 3))
    q2 = upscale(fbm(H // 8, W // 8, rng, 2, 3))
    d = np.hypot((x - 0.56 + (q - 0.5) * 0.62) / 1.0, (y - 1.50 + (q2 - 0.5) * 0.85) / 1.42)
    d = ndimage.gaussian_filter(d, 9)
    gy, gx = np.gradient(d)
    slope = np.sqrt(gx ** 2 + gy ** 2) + 1e-7
    c = Collage(rng, r.p["deep"], light=(-0.58, -0.70))
    levels = r.p["levels"]
    for i, col in enumerate(r.p["sheets"]):
        lv = levels[0] + (levels[1] - levels[0]) * (i / (len(r.p["sheets"]) - 1)) ** 1.08
        c.sheet(np.clip((d - lv) / slope + 0.5, 0, 1).astype(F32), col, 1.05 + 0.05 * i, strength=r.p.get("strength", 0.9))
    return c.done(0.05)


def keyhole(cx, cy, s):
    def draw(d, k):
        disc(d, k, cx, cy, 0.200 * s)
        a = math.radians(66)
        x0, y0 = 0.200 * s * math.cos(a), 0.200 * s * math.sin(a)
        poly(d, k, [(cx - x0, cy + y0 * 0.9), (cx + x0, cy + y0 * 0.9), (cx + 0.185 * s, cy + 0.62 * s), (cx - 0.185 * s, cy + 0.62 * s)])
    return draw


def paper_keyhole(r, rng):
    c = Collage(rng, "#FFF3CF", light=(-0.40, -0.72))
    cx = 0.5
    # Behind the last sheet: a sun over two ridges, small and far away.
    c.sheet(cover(lambda d, k: disc(d, k, cx + 0.012, 1.20, 0.052)), "#F0502F", 0.35)
    x = np.linspace(0.2, 0.8, 60)
    c.sheet(below(x, 1.345 - 0.030 * np.sin(x * 17 + 0.4)), "#F2C27A", 0.4)
    c.sheet(below(x, 1.425 - 0.026 * np.sin(x * 14 + 2.8)), "#D98F55", 0.5)
    cols = ["#E9B978", "#C98B5E", "#9C6153", "#6B4149", "#432C3C", "#271E2E", "#17141F"]
    for i, col in enumerate(cols):
        s = 0.86 + 0.235 * i + 0.012 * i * i
        c.sheet(1 - cover(keyhole(cx, 1.235 + 0.004 * i, s)), col, 0.95 + 0.20 * i)
    return c.done(0.04)


def frond(base, tip, bend, leaflets, length, width, droop=0.5):
    """Feather palm leaf: list of polygons, midrib first."""
    bx, by = base
    tx, ty = tip
    mx, my = (bx + tx) / 2 - (ty - by) * bend, (by + ty) / 2 + (tx - bx) * bend
    t = np.linspace(0, 1, 120)
    px = (1 - t) ** 2 * bx + 2 * t * (1 - t) * mx + t ** 2 * tx
    py = (1 - t) ** 2 * by + 2 * t * (1 - t) * my + t ** 2 * ty
    out = [("rib", np.c_[px, py])]
    for i in range(leaflets):
        q = 0.10 + 0.90 * (i / (leaflets - 1)) ** 0.92
        j = min(int(q * 119), 118)
        ox, oy = px[j], py[j]
        ang = math.atan2(py[j + 1] - py[j], px[j + 1] - px[j])
        slim = width * (1 - 0.50 * q)
        ln = length * (math.sin(math.pi * min(q * 0.80 + 0.17, 1)) ** 0.75 + 0.10)
        for s in (-1, 1):
            a0 = ang + s * math.radians(76 - 50 * q)
            u = np.linspace(0, 1, 22)
            a1 = a0 - s * droop * u * 0.8
            step = ln / 21
            cx, cy = ox + np.cumsum(np.cos(a1)) * step, oy + np.cumsum(np.sin(a1)) * step
            hw = slim * (np.sin(np.pi * u ** 0.62) ** 0.9 * 0.94 + 0.10 * (1 - u))
            nx, ny = -np.sin(a1), np.cos(a1)
            out.append(("leaf", np.vstack([np.c_[cx + nx * hw, cy + ny * hw], np.c_[cx - nx * hw, cy - ny * hw][::-1]])))
    return out


def paper_fronds(r, rng):
    c = Collage(rng, "#12251F", light=(-0.60, -0.55))
    sets = [("#1C3A30", (0.98, 2.32), (0.62, 1.02), 0.16, 17, 0.36, 0.022, 1.0),
            ("#27523F", (0.02, 2.36), (0.30, 1.14), -0.18, 17, 0.34, 0.022, 1.3),
            ("#3C6F50", (1.05, 2.15), (0.30, 1.46), 0.20, 16, 0.30, 0.020, 1.5),
            ("#5F9265", (-0.06, 2.12), (0.56, 1.72), -0.20, 15, 0.25, 0.018, 1.7),
            ("#A9BF84", (0.80, 2.40), (0.70, 1.66), -0.14, 14, 0.22, 0.016, 2.0)]
    for (col, base, tip, bend, n, ln, wd, lift) in sets:
        parts = frond(base, tip, bend, n, ln, wd)

        def draw(d, k):
            for kind, pts in parts:
                if kind == "leaf":
                    poly(d, k, pts)
                else:
                    stroke(d, k, pts, 0.0095)
        c.sheet(cover(draw), col, lift, strength=0.95)
        crease = parts[0][1]
        c.sheet(cover(lambda d, k: stroke(d, k, crease[6:112], 0.0024)), "#DDE3B8" if col == "#A9BF84" else "#7FA67E", 0.03, edge=0, strength=0.2)
    return c.done(0.12)


def style_paper(r, rng):
    return globals()["paper_" + r.p["kind"]](r, rng)


STYLES["paper"] = style_paper
CATEGORIES.append({"id": "paper", "label": "Paper Cut",
                   "keywords": ["paper", "papercut", "layers", "craft", "origami", "shadow", "collage"]})
RECIPES += [
    R("paper_boat", "Paper Boat", "paper", "paper", ["boat", "waves", "sea", "origami"], True, kind="boat"),
    R("paper_hills", "Red Roof", "paper", "paper", ["hills", "house", "trees", "green"], kind="hills"),
    R("paper_canyon", "Slot Canyon", "paper", "paper", ["canyon", "desert", "terracotta", "warm"], kind="canyon"),
    R("paper_balloon", "Red Balloon", "paper", "paper", ["balloon", "clouds", "sky", "blue"], kind="balloon"),
    R("paper_relief", "White Relief", "paper", "paper", ["white", "minimal", "topographic", "red"], kind="relief",
      deep=RED, sheets=["#F3F0EA"] * 8, levels=(0.10, 0.60)),
    R("paper_keyhole", "Keyhole", "paper", "paper", ["keyhole", "depth", "sunset", "secret"], kind="keyhole"),
    R("paper_fronds", "Palm House", "paper", "paper", ["palm", "leaves", "plant", "jungle", "green"], kind="fronds"),
]


# --------------------------------------------------------------------------------------------
# Courts: playing surfaces from straight above, laid out in metres at their real proportions
# --------------------------------------------------------------------------------------------

class Court:
    """Maps the screen onto a plane in metres. (cx, cy) is the world point at screen fraction (sx, sy)."""

    def __init__(self, rng, width_m, cx=0.0, cy=0.0, sx=0.5, sy=0.5, turn=0.0):
        self.rng, self.ppm = rng, W / width_m
        y, x = grid()
        u, v = (x - sx) * width_m, -(y - sy * A) * width_m
        a = math.radians(turn)
        self.X = (u * math.cos(a) - v * math.sin(a) + cx).astype(F32)
        self.Y = (u * math.sin(a) + v * math.cos(a) + cy).astype(F32)

    def line(self, dist, width):
        """dist in metres from the centre line."""
        return aa((np.abs(dist) - width / 2) * self.ppm)

    def fill(self, dist):
        return aa(dist * self.ppm)

    def tile(self, sy, sx, n=2048):
        t = ndimage.gaussian_filter(self.rng.normal(0, 1, (n, n)).astype(F32), (sy, sx), mode="wrap")
        return t / t.std()

    def sample(self, tile, scale=1.0, dx=0.0, dy=0.0):
        """Texture fixed to the ground; tiles only carry fine grain, so the wrap never shows."""
        k = self.ppm * scale
        return ndimage.map_coordinates(tile, [self.Y * k + dy, self.X * k + dx], order=1, mode="grid-wrap")

    def worn(self, amount=0.5, cell=90):
        """Multiplier for paint: scuffed patches with a gritty edge."""
        n = noise_px(self.rng, cell, 5, 0.62)
        return (1 - amount * smooth(0.35, 1.7, n)).astype(F32)


def lamp(cx, cy, radius, lo, hi):
    return lo + (hi - lo) * glow_at(cx, cy, radius)


def glow_at(cx, cy, radius):
    y, x = grid()
    return np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / radius ** 2).astype(F32)


def court_basketball(r, rng):
    c = Court(rng, 5.7, 0.0, -0.42, sx=0.66, sy=1.0)
    X, Y = c.X, c.Y
    # Maple strips run the length of the court, butt-jointed at random.
    sw = 0.057
    col = np.floor(X / sw).astype(int)
    col -= col.min()
    ncol = col.max() + 1
    blen, boff = 0.75 + 0.9 * rng.random(ncol), rng.random(ncol) * 3
    row = np.floor((Y + boff[col]) / blen[col]).astype(int)
    row -= row.min()
    tone = rng.normal(0, 1, (ncol, row.max() + 1)).astype(F32)[col, row]
    shiftg = (rng.random((ncol, row.max() + 1)) * 2048).astype(F32)[col, row]
    figure = ndimage.map_coordinates(c.tile(60, 1.3), [Y * c.ppm + shiftg, X * c.ppm + shiftg * 1.7], order=1, mode="grid-wrap")
    broad = ndimage.map_coordinates(c.tile(160, 5), [Y * c.ppm + shiftg * 0.7, X * c.ppm + shiftg], order=1, mode="grid-wrap")
    wood = ramp(0.5 + 0.095 * tone + 0.035 * figure + 0.05 * broad, ["#A8713E", "#CF9A5E", "#E9C48D"])
    fx = np.abs((X / sw) % 1 - 0.5)
    seam = np.clip((fx - 0.5) * sw * c.ppm + 1.1, 0, 1)
    fy = ((Y + boff[col]) / blen[col]) % 1
    joint = np.clip(1.2 - np.minimum(fy, 1 - fy) * blen[col] * c.ppm, 0, 1)
    wood *= (1 - 0.34 * np.maximum(seam, joint))[..., None]
    img = wood
    worn = c.worn(0.35, 160)
    key = c.fill(np.maximum(np.abs(X) - 2.45, np.maximum(-Y, Y - 5.80)))
    paint = lin("#1C2836").astype(F32) * (1 + 0.05 * tone + 0.035 * figure)[..., None]
    paint = paint * (1 - 0.30 * np.maximum(seam, joint))[..., None]
    img = mix(img, paint, key * 0.965)
    rr = np.hypot(X, Y - 5.80)
    th = np.arctan2(Y - 5.80, X)
    dash = ((th / np.pi * 180) % 25.7) < 14.5
    lines = np.maximum.reduce([
        c.line(np.where(np.abs(X) < 2.475, np.abs(Y - 5.80) - 0.0, 9), 0.05),
        c.line(np.where((Y > -0.02) & (Y < 5.825), np.abs(X) - 2.45, 9), 0.05),
        c.line(np.where(Y >= 5.80, rr - 1.80, 9), 0.05),
        c.line(np.where((Y < 5.80) & dash, rr - 1.80, 9), 0.05),
        c.line(Y, 0.05),
        c.line(np.where(Y > 1.575, np.hypot(X, Y - 1.575) - 6.75, 9), 0.05),
        c.line(np.where(Y > 1.575, np.hypot(X, Y - 1.575) - 1.25, 9), 0.05),
        c.line(np.where((Y <= 1.575) & (Y > 1.20), np.abs(X) - 1.25, 9), 0.05)])
    for yb in (1.75, 2.95, 3.80, 4.65):
        lines = np.maximum(lines, c.fill(np.maximum(np.abs(np.abs(X) - 2.55) - 0.055, np.abs(Y - yb) - 0.025)))
    img = mix(img, lin("#F4EEE2").astype(F32) * (1 + 0.03 * figure)[..., None], lines * worn * 0.95)
    # Hoop, net and board hang above the floor, so their shadow lands a hand's width away.
    ring = np.hypot(X, Y - 1.575)
    sx_, sy_ = X + 0.16, Y - 1.575 + 0.24
    sring = np.hypot(sx_, sy_)
    sh = np.maximum(c.line(sring - 0.225, 0.045), c.fill(np.maximum(np.abs(sx_) - 0.90, np.abs(sy_ + 0.40) - 0.05)))
    img *= (1 - 0.50 * ndimage.gaussian_filter(sh, 9))[..., None]
    ta = np.arctan2(Y - 1.575, X)
    net = np.zeros_like(X)
    for s in (-1, 1):
        w = ((ta + s * (0.225 - ring) * 6.5) / (2 * np.pi) * 12) % 1
        net = np.maximum(net, np.clip(1.6 - np.abs(w - 0.5) * 2 * np.pi * ring / 12 * c.ppm, 0, 1) * (ring < 0.222) * (ring > 0.115))
    net = np.maximum(net, c.line(ring - 0.115, 0.012))
    img = over(img, "#EDE8DC", net * 0.8)
    img = over(img, "#C9C6BE", c.fill(np.maximum(np.abs(X) - 0.06, np.abs(Y - 1.28) - 0.09)))
    img = over(img, "#F7F5F0", c.fill(np.maximum(np.abs(X) - 0.90, np.abs(Y - 1.20) - 0.035)))
    img = over(img, RED, c.line(ring - 0.232, 0.034))
    # Hall lights smeared in the varnish.
    y, x = grid()
    gloss = np.zeros((H, W), F32)
    for (gx, gy, a) in ((0.18, 0.40, 0.10), (0.80, 0.62, 0.08), (0.28, 1.30, 0.06)):
        gloss += a * np.exp(-((x - gx) / 0.10) ** 2 - ((y - gy) / 0.34) ** 2) * (1 + 0.10 * figure)
    img = img * lamp(0.35, 0.8, 1.7, 0.62, 1.05)[..., None] + gloss[..., None] * lin("#FFF3DC")
    return finish(img, 1.5, rng)


def court_tennis(r, rng):
    c = Court(rng, 1.36, 0.0, 0.0, sx=0.22, sy=0.76, turn=-17)
    X, Y = c.X, c.Y
    grit, mid = c.sample(c.tile(0.8, 0.8)), c.sample(c.tile(3.5, 3.5))
    # The drag mat leaves fine parallel furrows that wander a little.
    wander = upscale(fbm(H // 8, W // 8, rng, 2, 3))
    phase = (X * 0.94 + Y * 0.34 + wander * 0.10)
    furrow = np.sin(phase * 2 * np.pi / 0.021) * 0.5 + np.sin(phase * 2 * np.pi / 0.0127 + 1) * 0.3
    patch = noise_px(rng, 620, 5)
    v = 0.52 + 0.055 * grit + 0.055 * mid + 0.050 * furrow * smooth(-1.4, 0.7, noise_px(rng, 460, 3)) + 0.075 * patch
    img = ramp(v, ["#8E3F22", "#B95A33", "#CF7549", "#E3986B"])
    # Crushed brick gathers into loose crumbs.
    crumbs = np.clip(c.sample(c.tile(1.5, 1.5), dx=300) - 2.35, 0, 1)
    img = over(img, "#EDB38C", np.clip(crumbs * 1.5, 0, 1) * 0.55)
    # Lines are tape: a crisp edge with clay kicked over it. Playing area is up and to the right.
    base = c.line(np.where(X > -0.05, Y, 9), 0.10)
    side = c.line(np.where(Y > -0.05, X, 9), 0.05)
    dust = smooth(0.2, 1.9, 0.9 * noise_px(rng, 150, 5, 0.65) + 0.45 * grit)
    tape = np.maximum(base, side)
    rel = ndimage.gaussian_filter(tape, 2.5)
    img *= (1 - 0.22 * np.clip(shift(rel, 4, 5) - tape, 0, 1))[..., None]
    img = mix(img, lin("#F2EADF").astype(F32) * (1 + 0.022 * grit + 0.02 * mid)[..., None], tape * (1 - 0.72 * dust))
    # Skid of a shoe and the bounce mark next to it.
    sk = np.hypot((X - 0.70 + 0.25 * (Y - 0.62)) / 0.075, (Y - 0.62) / 0.30)
    skid = np.exp(-sk ** 4) * (0.6 + 0.4 * np.sin((X + 0.25 * Y) * 2 * np.pi / 0.0115))
    img *= (1 - 0.17 * skid)[..., None]
    lip = np.exp(-((sk - 1.12) / 0.07) ** 2) * (Y < 0.60)
    img = over(img, "#E9A77E", lip * 0.35)
    bounce = np.hypot((X - 0.39) / 0.024, (Y - 0.235) / 0.040)
    img *= (1 - 0.20 * np.exp(-bounce ** 4))[..., None]
    img = over(img, "#EDB38C", np.exp(-((bounce - 1.15) / 0.12) ** 2) * 0.4)
    # Ball resting on the baseline, late sun from the upper left.
    bx, by, br = 0.520, 0.030, 0.0335
    along, across = (X - bx) * 0.80 - (Y - by) * 0.60, (X - bx) * 0.60 + (Y - by) * 0.80
    # shadow direction on screen: to the lower right
    t = np.clip(along / 0.21, 0, 1)
    shd = aa((np.abs(across) - br * np.sqrt(np.clip(1 - np.clip((along - 0.175) / br, 0, 1) ** 2, 0, 1)) * 0.96) * c.ppm) * (along > 0) * (along < 0.175 + br)
    soft = shd * (1 - t) + ndimage.gaussian_filter(shd, 6) * t
    img *= (1 - np.clip(soft, 0, 1)[..., None] * np.array([0.56, 0.53, 0.48], F32))
    dx, dy = (X - bx) / br, (Y - by) / br
    rr = np.hypot(dx, dy)
    nz = np.sqrt(np.clip(1 - rr ** 2, 0, 1))
    lam = np.clip(-0.62 * dx + 0.46 * dy + 0.62 * nz, 0, 1)
    fuzz = c.sample(c.tile(1.1, 1.1), dx=90)
    ball = lin("#D3E04A").astype(F32) * (0.16 + 0.95 * lam + 0.05 * fuzz)[..., None]
    px, py = dx * 0.8 - dy * 0.6, dx * 0.6 + dy * 0.8
    seam = np.minimum(np.abs(np.hypot(px - 1.25, py) - 0.92), np.abs(np.hypot(px + 1.25, py) - 0.92))
    ball = mix(ball, np.array([0.86, 0.87, 0.78], F32) * (0.25 + 0.8 * lam)[..., None], np.clip(1.5 - seam * br * c.ppm / 1.6, 0, 1) * 0.85)
    img = mix(img, ball, aa((rr - 1 + 0.02 * fuzz) * br * c.ppm))
    img *= lamp(0.15, 0.4, 1.9, 0.74, 1.08)[..., None]
    return finish(img, 1.6, rng)


def court_football(r, rng):
    c = Court(rng, 10.4, 0.0, 0.0, sx=0.17, sy=0.79, turn=-24)
    X, Y = c.X, c.Y
    stripe = np.floor((Y + 1.35) / 2.7).astype(int) % 2
    edge = ndimage.gaussian_filter(np.where(stripe == 0, 1.0, 0.0).astype(F32), 2.2)
    # Blades lean away in one stripe and towards you in the next, which is all a mown stripe is.
    a, b = c.tile(4.5, 0.75), c.tile(3.2, 0.9)
    lean = c.sample(a) * edge + c.sample(b, dx=500, dy=70) * (1 - edge)
    tuft, clump = c.sample(c.tile(2.2, 2.2)), noise_px(rng, 34, 3)
    big = noise_px(rng, 900, 4)
    v = 0.42 + 0.135 * (edge - 0.5) * 2 + 0.085 * lean + 0.035 * tuft + 0.025 * clump + 0.030 * big
    wear = np.exp(-(np.hypot(X * 0.8, Y) / 1.15) ** 2) * (0.75 + 0.25 * noise_px(rng, 80, 4))
    img = ramp(v, ["#10260F", "#22471D", "#3A6B2B", "#5E8F3D", "#8DB35A"])
    img = mix(img, ramp(0.5 + 0.12 * lean + 0.10 * tuft, ["#4B4326", "#7E7142", "#A79A63"]), np.clip(wear, 0, 1) * 0.55)
    rr = np.hypot(X, Y)
    wob = 0.012 * noise_px(rng, 26, 3)
    lines = np.maximum.reduce([c.line(rr - 9.15 + wob, 0.12), c.line(X + wob, 0.12), c.fill(rr - 0.15 + wob)])
    chalk = np.clip(lines * (0.90 + 0.17 * lean + 0.09 * tuft - 0.10 * clump), 0, 1)
    img = over(img, "#EDF1E6", chalk * 0.93)
    # Ball on the spot, floodlights from the top right.
    bx, by, br = 0.0, 0.0, 0.155
    for (sx, sy, k) in ((-0.17, -0.06, 0.34), (0.05, -0.17, 0.30)):
        d = np.hypot(X - bx - sx * 0.8, Y - by - sy * 0.8)
        img *= (1 - k * smooth(br * 1.25, br * 0.65, d))[..., None]
    dx, dy = (X - bx) / br, (Y - by) / br
    q = np.hypot(dx, dy)
    nz = np.sqrt(np.clip(1 - q ** 2, 0, 1))
    lam = np.clip(0.45 * dx + 0.55 * dy + 0.70 * nz, 0, 1)
    # Pentagon patches of a plain stitched ball: the twelve vertices of an icosahedron.
    g = (1 + 5 ** 0.5) / 2
    vs = np.array([(0, s1, s2 * g) for s1 in (-1, 1) for s2 in (-1, 1)] + [(s1, s2 * g, 0) for s1 in (-1, 1) for s2 in (-1, 1)]
                  + [(s2 * g, 0, s1) for s1 in (-1, 1) for s2 in (-1, 1)], float)
    vs /= np.linalg.norm(vs[0])
    t = 0.5
    rot = np.array([[math.cos(t), 0, math.sin(t)], [0, 1, 0], [-math.sin(t), 0, math.cos(t)]]) @ np.array([[1, 0, 0], [0, math.cos(0.4), -math.sin(0.4)], [0, math.sin(0.4), math.cos(0.4)]])
    near = np.max(np.stack([dx * p[0] + dy * p[1] + nz * p[2] for p in vs @ rot.T]), 0)
    patch = smooth(0.935, 0.95, near)
    ball = mix(lin("#F6F5F0").astype(F32), lin("#17181A").astype(F32), patch) * (0.22 + 0.85 * lam)[..., None]
    img = mix(img, ball, aa((q - 1) * br * c.ppm))
    img *= lamp(0.75, 0.5, 1.7, 0.60, 1.10)[..., None]
    return finish(img, 1.5, rng)


def court_track(r, rng):
    lane, R0 = 1.22, 17.0
    c = Court(rng, 6.3)
    y, x = grid()
    ppm = c.ppm
    # Bend centre far off to the lower left; lanes sweep up and away to the right.
    ox, oy = -13.82, 12.0
    px, py = x * 6.3 - ox, oy - y * 6.3
    rad, th = np.hypot(px, py), np.arctan2(py, px)
    q = (rad - (R0 - 2.9)) / lane
    grain1, grain2 = ndimage.gaussian_filter(rng.normal(0, 1, (H, W)), 1.0), ndimage.gaussian_filter(rng.normal(0, 1, (H, W)), 2.1)
    granule = (grain1 / grain1.std() * 0.6 + grain2 / grain2.std() * 0.8).astype(F32)
    big = noise_px(rng, 800, 4)
    idx = np.floor(q)
    hot = (idx == 3).astype(F32)
    hot = ndimage.gaussian_filter(hot, 0.7)
    v = 0.5 + 0.13 * granule + 0.06 * big
    img = mix(ramp(v, ["#101113", "#1D1F22", "#2C2F33", "#43474C"]), ramp(v, ["#8F130D", "#BE1E16", "#D7261E", "#EA5546"]), hot)
    glint = np.clip(granule - 2.1, 0, 1)
    img += glint[..., None] * 0.10
    fr = q - np.round(q)
    lines = aa((np.abs(fr) * lane - 0.032) * ppm)
    # Stagger line and lane numbers near the bottom of the sheet.
    worn = c.worn(0.42, 130)
    paint = lines
    im = Image.new("L", (W, H), 0)
    f = font("Anton-Regular.ttf", 260)
    for n in range(-1, 7):
        rm = R0 - 2.9 + (n + 0.5) * lane
        a = math.radians(-1.5) + 0.30 * (n - 2) / rm * 1.2
        gx, gy = (ox + rm * math.cos(a)) * ppm, (oy - rm * math.sin(a)) * ppm
        lab_ = str(n + 1)
        t = Image.new("L", (420, 420), 0)
        ImageDraw.Draw(t).text((210, 210), lab_, font=f, fill=255, anchor="mm")
        t = t.rotate(math.degrees(a), Image.BICUBIC)
        if 0 <= n <= 4:
            im.paste(255, (int(gx - 210), int(gy - 210)), t)
        arc = aa((np.abs(rm * (th - a - 0.62 / rm * 1.35)) - 0.032) * ppm) * (np.abs(q - (n + 0.5)) < 0.5)
        paint = np.maximum(paint, arc)
    paint = np.maximum(paint, np.asarray(im, F32) / 255)
    img = mix(img, lin("#EFEDE8").astype(F32) * (1 + 0.05 * granule)[..., None], np.clip(paint * worn * (0.93 + 0.07 * granule), 0, 1))
    img *= lamp(0.8, 0.5, 1.7, 0.58, 1.12)[..., None]
    return finish(img, 1.3, rng)


def cracks(rng, cell_px, w=W, h=H):
    """Distance in pixels to the nearest edge of an irregular mud-crack network."""
    from scipy.spatial import cKDTree
    n = int(w * h / cell_px ** 2 * 1.3)
    pts = rng.random((n, 2)) * [h * 1.1, w * 1.1] - [h * 0.05, w * 0.05]
    hs, ws = h // 2, w // 2
    wy, wx = [(fbm(hs, ws, rng, 8, 4, 0.40) - 0.5) * cell_px * 0.38 for _ in range(2)]
    yy, xx = np.mgrid[0:hs, 0:ws].astype(F32) * 2
    d, i = cKDTree(pts).query(np.stack([yy + wy, xx + wx], -1).reshape(-1, 2), k=2)
    a, b = pts[i[:, 0]], pts[i[:, 1]]
    gap = (d[:, 1] ** 2 - d[:, 0] ** 2) / (2 * np.linalg.norm(a - b, axis=1) + 1e-6)
    return upscale(gap.reshape(hs, ws).astype(F32), h, w)


def court_cricket(r, rng):
    c = Court(rng, 2.42, 0.0, 0.0, sx=0.235, sy=0.85, turn=0)
    X, Y, ppm = c.X, c.Y, c.ppm
    grit, mid, streak = c.sample(c.tile(0.9, 0.9)), c.sample(c.tile(4, 4)), c.sample(c.tile(34, 2.0))
    big = noise_px(rng, 700, 5)
    v = 0.55 + 0.05 * grit + 0.05 * mid + 0.045 * streak + 0.07 * big
    img = ramp(v, ["#97764A", "#C2A071", "#D9BC8E", "#EAD6B0"])
    # Rolled-in straw and a memory of green that thickens towards the edge of the strip.
    green = smooth(-0.3, 1.8, noise_px(rng, 240, 5, 0.6) + 0.7 * smooth(0.8, 1.6, X) * 2 + 0.25 * streak)
    img = mix(img, ramp(0.5 + 0.10 * streak + 0.06 * grit, ["#5F6B36", "#8A9150", "#AFB06E"]), green * 0.14)
    gap = cracks(rng, 330)
    where = smooth(-0.7, 0.9, noise_px(rng, 520, 3))
    w = 0.6 + 1.9 * where
    img *= (1 - 0.52 * np.clip(w - gap + 0.5, 0, 1) * where)[..., None]
    img *= (1 + 0.07 * np.clip(1 - np.abs(gap - w - 2.5) / 3, 0, 1) * where)[..., None]
    # Footholds scuffed out past the popping crease.
    for (fx, fy, s, k) in ((0.66, 1.62, 0.30, 0.13), (0.42, 1.36, 0.16, 0.12)):
        d = np.hypot((X - fx) / s, (Y - fy) / (s * 1.5)) + 0.16 * noise_px(rng, 90, 4)
        img = mix(img, ramp(0.5 + 0.12 * mid + 0.10 * grit, ["#7A6138", "#9C8250", "#B99F6C"]), np.exp(-np.clip(d, 0, 9) ** 3) * k * 2.4)
    wob = 0.0035 * noise_px(rng, 40, 3)
    lines = np.maximum.reduce([
        c.line(np.where(np.abs(X) < 1.345, Y, 9) + wob, 0.050),
        c.line(Y - 1.22 + wob, 0.050),
        c.line(np.where(Y < 1.22, np.abs(X) - 1.32, 9) + wob, 0.050)])
    scuff = smooth(0.3, 1.9, noise_px(rng, 110, 5, 0.65) + 0.35 * grit + 1.3 * np.exp(-((X - 0.60) / 0.33) ** 2 - ((Y - 1.22) / 0.2) ** 2))
    img = mix(img, lin("#F5F1E7").astype(F32) * (1 + 0.03 * grit)[..., None], np.clip(lines * (1 - 0.80 * scuff), 0, 1))
    # The strip ends in mown outfield, with a ragged seam where the roller stops.
    seam = X - 1.525 + 0.012 * noise_px(rng, 60, 4) + 0.006 * grit
    turf = smooth(-0.030, 0.022, seam)
    lawn = ramp(0.44 + 0.13 * c.sample(c.tile(4.2, 0.9)) + 0.07 * mid + 0.03 * big, ["#22391A", "#3E5F2A", "#5F8339", "#8FAA58"])
    img *= (1 - 0.30 * np.exp(-((seam + 0.004) / 0.016) ** 2))[..., None]
    img = mix(img, lawn, turf)
    # Three stumps from above with their long evening shadows, bails resting in the grooves.
    sdx, sdy = 0.52, 0.855
    shade_ = np.zeros((H, W), F32)
    for s in (-0.0964, 0.0, 0.0964):
        al, ac = (X - s) * sdx + Y * sdy, (X - s) * sdy - Y * sdx
        L = 0.92
        t = np.clip(al / L, 0, 1)
        m = aa((np.abs(ac) - 0.019) * ppm) * (al > 0) * (al < L)
        shade_ = np.maximum(shade_, m * (1 - 0.30 * t))
    al, ac = X * sdx + Y * sdy, X * sdy - Y * sdx
    top = aa(np.maximum(np.abs(Y - 0.92 * sdy) - 0.016, np.abs(X - 0.92 * sdx) - 0.112) * ppm)
    shade_ = np.maximum(shade_, top * 0.70)
    shade_ = shade_ * 0.45 + ndimage.gaussian_filter(shade_, 4) * 0.55
    img *= (1 - shade_[..., None] * np.array([0.72, 0.68, 0.58], F32))
    bail = np.maximum(np.abs(Y) - 0.0075, np.abs(np.abs(X) - 0.0482) - 0.050)
    for s in (-0.0964, 0.0, 0.0964):
        d = np.hypot(X - s, Y)
        lam = np.clip(0.70 - 9 * (X - s) - 12 * Y, 0.3, 1.2)
        img = mix(img, lin("#E3BE85").astype(F32) * lam[..., None], c.fill(d - 0.0190))
        img = mix(img, lin("#B98B52").astype(F32) * lam[..., None], c.line(d - 0.0125, 0.0022) * 0.7)
    img *= (1 - 0.45 * ndimage.gaussian_filter(shift(c.fill(bail), 3, -4), 2.5))[..., None]
    img = mix(img, lin("#F0D3A0").astype(F32) * np.clip(1.0 - 30 * np.abs(Y), 0.5, 1)[..., None], c.fill(bail))
    # The ball, just short of a length.
    bx, by, br = 0.86, 2.06, 0.0380
    al, ac = (X - bx) * sdx + (Y - by) * sdy, (X - bx) * sdy - (Y - by) * sdx
    m = aa((np.abs(ac) - br * np.sqrt(np.clip(1 - np.clip((al - 0.085) / br, 0, 1) ** 2, 0, 1))) * ppm) * (al > 0)
    m = ndimage.gaussian_filter(m, 3)
    img *= (1 - m[..., None] * np.array([0.60, 0.57, 0.50], F32))
    dx, dy = (X - bx) / br, (Y - by) / br
    q = np.hypot(dx, dy)
    nz = np.sqrt(np.clip(1 - q ** 2, 0, 1))
    lam = np.clip(-0.42 * dx - 0.62 * dy + 0.62 * nz, 0, 1)
    ball = lin("#B3150F").astype(F32) * (0.14 + 1.0 * lam)[..., None] + (np.clip(-0.24 * dx - 0.36 * dy + 0.90 * nz, 0, 1) ** 40 * 0.55)[..., None]
    sd = dx * 0.86 - dy * 0.5
    st = dx * 0.5 + dy * 0.86
    seam = np.abs(sd - 0.10 * nz)
    stitch = (seam < 0.17) * (np.abs(seam - 0.045) > 0.022) * (np.abs((st * 9) % 1 - 0.5) < 0.33)
    ball = mix(ball, np.array([0.80, 0.72, 0.60], F32) * (0.2 + 0.9 * lam)[..., None], ndimage.gaussian_filter(stitch.astype(F32), 0.6) * 0.8)
    img = mix(img, ball, aa((q - 1) * br * ppm))
    img *= lamp(0.3, 1.5, 1.9, 0.76, 1.05)[..., None]
    return finish(img, 1.5, rng)


def court_chess(r, rng):
    c = Court(rng, 3.75, 0.0, 0.0, sx=0.0, sy=1.0, turn=0)
    a = math.radians(19)
    y, x = grid()
    u, v = x * 3.75 - 0.30, (A - y) * 3.75 - 0.55
    X, Y = u * math.cos(a) + v * math.sin(a), -u * math.sin(a) + v * math.cos(a)
    ppm = c.ppm
    cx, cy = np.floor(X), np.floor(Y)
    dark = ((cx + cy) % 2 == 0)
    fx, fy = np.abs(X - cx - 0.5), np.abs(Y - cy - 0.5)
    e = (0.5 - np.maximum(fx, fy)) * ppm
    k1, k2 = ndimage.gaussian_filter(rng.normal(0, 1, (H, W)), 0.9), noise_px(rng, 60, 4)
    k1 = (k1 / k1.std()).astype(F32)
    tid = rng.normal(0, 1, (41, 43)).astype(F32)[cy.astype(int) % 41, cx.astype(int) % 43]
    d0 = ndimage.gaussian_filter(dark.astype(F32), 0.6)
    stone = 1 + 0.045 * k1 + 0.035 * k2 + 0.030 * tid
    img = mix(lin("#4E4E52").astype(F32), lin("#242427").astype(F32), d0) * stone[..., None]
    # Hairline chamfer: lit on the side that faces the lamp.
    lit = np.where(fx > fy, np.sign(X - cx - 0.5) * -0.5, np.sign(Y - cy - 0.5) * 0.85)
    img *= (1 + 0.55 * np.exp(-(e / 1.8) ** 2) * lit - 0.45 * np.exp(-(e / 0.8) ** 2))[..., None]
    # Pawn from above, king-shaped shadow. Work in the shadow's own frame.
    px, py = 1.5, 2.5
    pu, pv = (X - px), (Y - py)
    # Shadow runs along the screen's lower-left to upper-right diagonal.
    sa = math.radians(42) - a
    al, ac = pu * math.cos(sa) + pv * math.sin(sa), np.abs(-pu * math.sin(sa) + pv * math.cos(sa))
    prof = np.array([(0.0, 0.34), (0.10, 0.34), (0.16, 0.33), (0.24, 0.32), (0.32, 0.235), (0.60, 0.165), (1.00, 0.135), (1.34, 0.150),
                     (1.40, 0.245), (1.47, 0.250), (1.52, 0.175), (1.58, 0.205), (1.64, 0.205), (1.69, 0.160), (1.95, 0.225),
                     (2.09, 0.262), (2.16, 0.235), (2.20, 0.120), (2.24, 0.060), (2.29, 0.052), (2.30, 0.052)])
    half = np.interp(al * 1.02, prof[:, 0], prof[:, 1])
    king = aa(np.maximum(ac - half, np.maximum(-al, al - 2.28)) * ppm)
    king = np.maximum(king, aa(np.maximum(ac - 0.036, np.maximum(2.2 - al, al - 2.58)) * ppm))
    king = np.maximum(king, aa(np.maximum(ac - 0.105, np.abs(al - 2.44) - 0.036) * ppm))
    t = np.clip(al / 2.6, 0, 1)
    pen = king * (1 - t) + ndimage.gaussian_filter(king, 9) * t
    img *= (1 - 0.86 * np.clip(pen, 0, 1))[..., None]
    lampv = np.clip(1.12 - 0.17 * np.hypot(u - 0.6, (v - 2.0) * 0.72), 0.34, 1.1)
    img *= lampv[..., None] * 1.35
    amb = np.exp(-np.clip(np.hypot(pu, pv) - 0.36, 0, None) / 0.10)
    img *= (1 - 0.5 * amb)[..., None]
    rr = np.hypot(pu, pv)
    # Turned profile seen from the top, normals from the radius.
    rp = np.array([0, 0.05, 0.135, 0.176, 0.180, 0.20, 0.232, 0.236, 0.262, 0.30, 0.345, 0.365])
    slope = np.array([0, 0.28, 0.90, 1.5, -0.2, 0.15, 1.3, 0.1, 0.5, 0.35, 0.9, 1.5])
    s = np.interp(rr, rp, slope)
    lx, ly = -math.cos(sa), -math.sin(sa)
    nx, ny = pu / (rr + 1e-6) * s, pv / (rr + 1e-6) * s
    nrm = np.sqrt(nx ** 2 + ny ** 2 + 1)
    lam = np.clip((nx * lx * 0.72 + ny * ly * 0.72 + 0.62) / nrm, 0, 1)
    hx, hy, hz = lx * 0.42, ly * 0.42, 0.90
    spec = np.clip((nx * hx + ny * hy + hz) / nrm, 0, 1) ** 70
    ao = np.interp(rr, [0, 0.16, 0.182, 0.21, 0.236, 0.27, 0.365], [1, 1, 0.45, 0.85, 0.55, 0.9, 1.0])
    pawn = lin("#D7261E").astype(F32) * ((0.10 + 1.02 * lam) * ao)[..., None] + (spec * 0.55 * ao)[..., None]
    img = mix(img, pawn, aa((rr - 0.365) * ppm))
    return finish(img, 1.4, rng)


def court_ice(r, rng):
    c = Court(rng, 4.7, 0.0, 0.0, sx=0.60, sy=0.70, turn=-11)
    X, Y = c.X, c.Y
    big, mid = noise_px(rng, 700, 5), noise_px(rng, 60, 4)
    img = ramp(0.55 + 0.10 * big + 0.03 * mid, ["#C6D6DF", "#DCE7EC", "#EDF3F5", "#FAFCFC"])
    # Markings sit under the ice, so they are soft and slightly milky.
    ax, ay = np.abs(X), np.abs(Y)
    red = np.maximum.reduce([
        c.fill(np.hypot(X, Y) - 0.30),
        c.line(np.hypot(X, Y) - 4.50, 0.05),
        c.fill(np.maximum(np.abs(ax - 1.20) - 0.60, np.abs(ay - 0.29) - 0.025)),
        c.fill(np.maximum(np.abs(ax - 0.625) - 0.025, np.abs(ay - 0.70) - 0.435))])
    under = ndimage.gaussian_filter(red, 1.0)
    blue = ndimage.gaussian_filter(c.fill(np.abs(Y + 2.95) - 0.15), 1.0)
    milk = np.clip(0.88 + 0.06 * mid + 0.03 * big, 0, 1)
    img = mix(img, lin("#CE2A24").astype(F32), under * milk)
    img = mix(img, lin("#1F4E8C").astype(F32), blue * milk * 0.95)
    # Skate cuts: long arcs, double-edged, denser around the spot.
    cut, snow = Image.new("L", (W * 2, H * 2), 0), Image.new("L", (W * 2, H * 2), 0)
    dc, ds = ImageDraw.Draw(cut), ImageDraw.Draw(snow)
    for i in range(330):
        near = rng.random() < 0.55
        sx, sy = (0.60 + rng.normal(0, 0.30), 0.70 * A + rng.normal(0, 0.34)) if near else (rng.random(), rng.random() * A)
        ang, ln, bend = rng.random() * 6.283, 0.08 + 0.75 * rng.random() ** 2.2, rng.normal(0, 1.5)
        t = np.linspace(-0.5, 0.5, 40) * ln
        th = ang + bend * t * 1.6
        px, py = sx + np.cumsum(np.cos(th)) * ln / 40, sy + np.cumsum(np.sin(th)) * ln / 40
        q = [(float(a) * W * 2, float(b) * W * 2) for a, b in zip(px, py)]
        g = int(60 + 150 * rng.random() ** 2)
        dc.line(q, fill=g, width=int(rng.integers(1, 4)))
        if rng.random() < 0.35:
            ds.line([(a + 4, b + 5) for a, b in q[8:32]], fill=int(g * 0.8), width=int(rng.integers(3, 9)))
    cut_, snow_ = np.asarray(cut.reduce(2), F32) / 255, np.asarray(snow.reduce(2), F32) / 255
    rel = shift(cut_, 1, 1) - shift(cut_, -1, -1)
    img *= (1 - 0.30 * cut_ + 0.20 * rel)[..., None]
    grit = np.clip(ndimage.gaussian_filter(rng.normal(0, 1, (H, W)), 1.1) * 3.2, 0, 1)
    spray = np.clip(ndimage.gaussian_filter(snow_, 5) * 1.6 + ndimage.gaussian_filter(snow_, 1.5) * 0.6, 0, 1) * (0.45 + 0.55 * grit)
    img = mix(img, np.array([0.97, 0.985, 0.99], F32), np.clip(spray, 0, 0.9))
    # Puck, a little off the spot.
    bx, by, br = -0.36, 0.40, 0.0381 * 2.0
    d = np.hypot(X - bx, Y - by)
    sh = ndimage.gaussian_filter(shift(c.fill(d - br), 9, 13), 8)
    img *= (1 - 0.42 * sh)[..., None]
    lam = 1 + 5 * (-(X - bx) + (Y - by)) * (d > br * 0.86)
    img = mix(img, lin("#17181A").astype(F32) * (lam * (1 + 0.05 * mid))[..., None], c.fill(d - br))
    img = over(img, "#4A4D52", c.line(d - br * 0.87, 0.004) * 0.7)
    # Arena lights, out of focus in the surface.
    gl = np.zeros((H, W), F32)
    y, x = grid()
    for i in range(5):
        gl += np.exp(-((x - 0.16 - 0.02 * i) / 0.085) ** 2 - ((y - 0.18 - 0.34 * i) / 0.10) ** 2) * (0.10 - 0.012 * i)
    img = img * lamp(0.45, 0.7, 2.0, 0.80, 0.98)[..., None] + gl[..., None]
    return finish(img, 1.2, rng)


def style_court(r, rng):
    return globals()["court_" + r.p["kind"]](r, rng)


STYLES["court"] = style_court
CATEGORIES.append({"id": "sport", "label": "Courts",
                   "keywords": ["sport", "sports", "court", "pitch", "field", "game", "top view"]})
RECIPES += [
    R("sport_basketball", "The Key", "sport", "court", ["basketball", "hoop", "wood", "court"], kind="basketball"),
    R("sport_tennis", "On the Line", "sport", "court", ["tennis", "clay", "ball", "terracotta"], True, kind="tennis"),
    R("sport_football", "Kick Off", "sport", "court", ["football", "soccer", "grass", "pitch", "green"], kind="football"),
    R("sport_track", "Lane Four", "sport", "court", ["running", "track", "athletics", "race"], kind="track"),
    R("sport_cricket", "Good Length", "sport", "court", ["cricket", "stumps", "pitch", "ball"], kind="cricket"),
    R("sport_chess", "Pawn to King", "sport", "court", ["chess", "pawn", "king", "strategy", "dark"], kind="chess"),
    R("sport_ice", "Face Off", "sport", "court", ["hockey", "ice", "rink", "white"], kind="ice"),
]


# --------------------------------------------------------------------------------------------
# Retro
# --------------------------------------------------------------------------------------------

def label(mask_im, xy, text, size, face="ArchivoBlack-Regular.ttf", angle=0.0, anchor="mm", fill=255):
    """Draws text into an L image in pixels, optionally rotated about its anchor point."""
    f = font(face, size)
    if not angle:
        ImageDraw.Draw(mask_im).text(xy, text, font=f, fill=fill, anchor=anchor)
        return
    b = f.getbbox(text, anchor=anchor)
    s = int(max(abs(v) for v in b)) * 2 + 24
    t = Image.new("L", (s, s), 0)
    ImageDraw.Draw(t).text((s / 2, s / 2), text, font=f, fill=255, anchor=anchor)
    t = t.rotate(angle, Image.BICUBIC)
    mask_im.paste(fill, (int(round(xy[0] - s / 2)), int(round(xy[1] - s / 2))), t)


def halftone(v, pitch, angle):
    """Round-dot screen: coverage of ink where v is the wanted tone, 0..1."""
    yy, xx = np.mgrid[0:H, 0:W].astype(F32)
    a = math.radians(angle)
    p = (xx * math.cos(a) + yy * math.sin(a)) * 2 * np.pi / pitch
    q = (-xx * math.sin(a) + yy * math.cos(a)) * 2 * np.pi / pitch
    s = 0.5 - (np.cos(p) + np.cos(q)) / 4
    return np.clip((v * 1.04 - 0.02 - s) * pitch / 2.6 + 0.5, 0, 1) * (v > 0.01)


def retro_stripes(r, rng):
    y, x = grid()
    xl, xr, yc, Rm = 0.235, 0.745, 1.385, 0.255
    cx = (xl + xr) / 2
    # Centre line: up the left side, over the top, down the right and out through the edge.
    d = np.full(x.shape, 9.0, F32)
    near = np.full(x.shape, 9.0, F32)

    def put(dist, where):
        nonlocal d, near
        m = where & (np.abs(dist) < near)
        d = np.where(m, dist, d)
        near = np.where(m, np.abs(dist), near)
    put(xl - x, (y >= yc) & (x < cx))
    put(np.hypot(x - cx, y - yc) - Rm, y < yc)
    y1, r2 = 1.640, 0.270
    put(x - xr, (y >= yc) & (y <= y1) & (x > cx))
    put(r2 - np.hypot(x - (xr + r2), y - y1), (y > y1) & (x < xr + r2))
    put((y1 + r2) - y, (x >= xr + r2))
    # Outside of the arch is positive on the way over, which flips to the inside of the last bend.
    cols = r.p["bands"]
    w = 0.0680
    t = (d + w * len(cols) / 2) / w
    paper = solid(r.p["bg"])
    img = paper.copy()
    grit = ndimage.gaussian_filter(rng.normal(0, 1, (H, W)), 1.3)
    grit = (grit / grit.std()).astype(F32)
    t = t + ndimage.gaussian_filter(rng.normal(0, 1, (H, W)).astype(F32), 2.5) * 0.02
    for i, col in enumerate(cols):
        m = np.clip((np.minimum(t - i, i + 1 - t)) * w * W + 0.5, 0, 1)
        img = over(img, col, m)
    ink = np.clip((np.minimum(t, len(cols) - t)) * w * W + 0.5, 0, 1)
    # Old ink on uncoated stock: mottled lay-down, pinholes, a rub along the fold.
    mott = noise_px(rng, 26, 3) * 0.6 + grit * 0.5
    img = mix(img, paper, ink * np.clip(0.05 + 0.040 * mott + 0.34 * smooth(2.1, 3.2, grit + 0.5 * noise_px(rng, 300, 4)), 0, 1))
    fibre = noise_px(rng, 520, 5)
    img *= (1 + 0.020 * fibre + 0.016 * grit)[..., None]
    img *= lamp(0.4, 1.0, 1.9, 0.88, 1.02)[..., None]
    return finish(img, 2.4, rng)


def rrect(d, k, x0, y0, x1, y1, rad, fill=255):
    d.rounded_rectangle([x0 * k, y0 * k, x1 * k, y1 * k], radius=rad * k, fill=fill)


def retro_cassette(r, rng):
    """100 x 64 mm shell, drawn in millimetres."""
    y, x = grid()
    mm = 0.0083
    ox, oy = 0.5 - 50 * mm, 1.165
    img = solid("#C9BFAE") * lamp(0.35, 0.7, 1.8, 0.80, 1.06)[..., None]
    img *= (1 + 0.012 * noise_px(rng, 500, 5))[..., None]
    U, V = (x - ox) / mm, (y - oy) / mm

    def box(x0, y0, x1, y1, rad):
        qx, qy = np.abs(U - (x0 + x1) / 2) - (x1 - x0) / 2 + rad, np.abs(V - (y0 + y1) / 2) - (y1 - y0) / 2 + rad
        return (np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - rad) * mm * W

    def circ(cx, cy, rad):
        return (np.hypot(U - cx, V - cy) - rad) * mm * W
    # Tape spilling out of the head opening down to the bottom edge.
    P = lambda a, b: (ox + a * mm, oy + b * mm)
    path = spline([P(31, 60), P(30, 74), P(20, 86), P(9, 82), P(12, 70), P(27, 72), P(44, 86), P(60, 101), P(77, 99), P(82, 87), P(72, 80), P(60, 88),
                   P(56, 104), P(62, 122), P(66, 140)], 40)
    seg = np.gradient(path, axis=0)
    facing = np.abs(seg[:, 0]) / (np.hypot(*seg.T) + 1e-9)
    shadow = cover(lambda d, k: stroke(d, k, path + [0.010, 0.014], 0.024))
    img *= (1 - 0.34 * ndimage.gaussian_filter(shadow, 7))[..., None]
    band = np.zeros((H, W, 3), F32)
    ss = Image.new("RGB", (W * 2, H * 2), (0, 0, 0))
    m2 = Image.new("L", (W * 2, H * 2), 0)
    ds, dm = ImageDraw.Draw(ss), ImageDraw.Draw(m2)
    nrm = np.c_[-seg[:, 1], seg[:, 0]] / (np.hypot(*seg.T)[:, None] + 1e-9)
    for i in range(len(path) - 1):
        lit = facing[i]
        c0 = np.array([58, 36, 28]) * (0.55 + 1.05 * lit ** 2) + 70 * max(0, lit - 0.90) * 10 * 0.55
        q = [path[i] + nrm[i] * 0.0125, path[i + 1] + nrm[i + 1] * 0.0125, path[i + 1] - nrm[i + 1] * 0.0125, path[i] - nrm[i] * 0.0125]
        q = [(float(a) * W * 2, float(b) * W * 2) for a, b in q]
        ds.polygon(q, fill=tuple(int(min(v, 255)) for v in c0), outline=tuple(int(min(v, 255)) for v in c0))
        dm.polygon(q, fill=255, outline=255)
    band = to_linear(ss.reduce(2))
    img = mix(img, band, np.asarray(m2.reduce(2), F32) / 255)
    shell = box(0, 0, 100, 64, 3.0)
    for (dx, dy, s, k) in ((6, 8, 5, 0.34), (18, 26, 22, 0.40), (30, 50, 60, 0.30)):
        img *= (1 - k * blur(shift(aa(shell), dx, dy), s))[..., None]
    grain = ndimage.gaussian_filter(rng.normal(0, 1, (H, W)), 0.9)
    grain = (grain / grain.std()).astype(F32)

    def plate(dist, color, bevel=0.0, tex=0.02, round_px=5.0):
        """A moulded face: flat colour, fine tooth, and an edge that catches light from the top left."""
        nonlocal img
        face = lin(color).astype(F32) * (1 + tex * grain)[..., None]
        if bevel:
            gy, gx = np.gradient(dist)
            rim = np.exp(-(np.clip(-dist, 0, None) / round_px) ** 2)
            face = face * (1 + rim * (-(gx * 0.55 + gy * 0.83)) * bevel)[..., None] + (rim * np.clip(-(gx * 0.55 + gy * 0.83), 0, 1) * 0.05 * bevel)[..., None]
        img = mix(img, face, aa(dist))
    plate(shell, "#26262A", 0.9, 0.05)
    # Raised trapezoid over the head.
    tx = np.abs(U - 50) - (31.5 + (V - 50) * 0.16)
    trap = np.maximum(tx, np.maximum(50.5 - V, V - 64.5)) * mm * W
    img *= (1 - 0.35 * ndimage.gaussian_filter(shift(aa(trap), 2, 3), 4) * (shell < 0))[..., None]
    plate(np.maximum(trap, shell + 1), "#2C2C31", 0.8, 0.05)
    for (hx, hy, rad) in ((24, 59.5, 1.7), (76, 59.5, 1.7), (37, 57.5, 1.25), (63, 57.5, 1.25)):
        plate(circ(hx, hy, rad), "#0B0B0C", 0.0, 0.0)
    for (hx, hy) in ((4.2, 4.2), (95.8, 4.2), (4.2, 59.8), (95.8, 59.8), (50, 55.0)):
        plate(circ(hx, hy, 1.75), "#55565B", 1.0, 0.03, 3)
        a = rng.random() * 3.14
        u, v = (U - hx) * math.cos(a) + (V - hy) * math.sin(a), -(U - hx) * math.sin(a) + (V - hy) * math.cos(a)
        plate(np.maximum(np.minimum(np.abs(u), np.abs(v)) - 0.22, np.hypot(u, v) - 1.15) * mm * W, "#141416", 0, 0)
    # Paper label with printed bands.
    lab_ = box(7.5, 5.5, 92.5, 47.5, 2.2)
    img *= (1 - 0.30 * ndimage.gaussian_filter(shift(aa(lab_), 1, 2), 2.5) * (lab_ > -2))[..., None]
    plate(lab_, "#EFE7D6", 0.10, 0.016, 2)
    for (y0, y1, col) in ((19.0, 24.6, "#E0A33A"), (24.6, 30.2, "#D7661F"), (30.2, 35.8, RED), (35.8, 41.4, "#5A1F1A")):
        plate(np.maximum(lab_, np.maximum(y0 - V, V - y1) * mm * W), col, 0, 0.03)
    # Window and hubs.
    win = box(21.5, 19.6, 78.5, 40.8, 10.6)
    plate(win, "#1A1A1D", 0.7, 0.03, 4)
    for hx in (28.8 + 0.45, 71.2 - 0.45):
        plate(circ(hx, 30.2, 8.4), "#0E0E10", 0, 0)
    glass = box(39.2, 23.2, 60.8, 37.2, 1.4)
    pack = np.minimum(circ(29.2, 30.2, 21.4), 9999)
    tone = 0.5 + 0.5 * np.sin(np.hypot(U - 29.2, V - 30.2) * 7) * 0.10 + 0.03 * grain
    plate(glass, "#6E675C", 0, 0.02)
    img = mix(img, ramp(tone, ["#1C100C", "#3B241B", "#5B3A2C"]), aa(glass) * aa(pack))
    img = over(img, "#FFFFFF", aa(glass) * smooth(0, 1, 1 - np.abs((U - 47) + (V - 30) * 0.9) / 3.6) * 0.13)
    img = over(img, "#000000", aa(glass) * np.exp(-np.clip(-glass, 0, None) / 5) * 0.45)
    for (hx, rot) in ((29.25, 0.3), (70.75, 0.75)):
        rr, th = np.hypot(U - hx, V - 30.2), np.arctan2(V - 30.2, U - hx) + rot
        plate((rr - 6.6) * mm * W, "#E9E4D8", 0.35, 0.015, 5)
        hole = (rr - 4.7) * mm * W
        plate(hole, "#151416", 0, 0)
        tooth = np.abs((th / (2 * np.pi) * 6) % 1 - 0.5) * 2 * np.pi / 6 * rr
        plate(np.maximum.reduce([tooth - 0.62, 2.9 - rr, rr - 4.9]) * mm * W, "#E9E4D8", 0.25, 0.01, 3)
    # Lettering: a title line, a side mark, a rule.
    im = Image.new("L", (W, H), 0)
    px = lambda a, b: ((ox + a * mm) * W, (oy + b * mm) * W)
    label(im, px(11.0, 12.2), "A", 74, "Anton-Regular.ttf", anchor="lm")
    label(im, px(18.5, 12.9), "Songs for the long way home", 58, "InstrumentSerif-Italic.ttf", angle=0.8, anchor="lm")
    label(im, px(89.0, 44.6), "60 MIN", 22, anchor="rm")
    label(im, px(11.0, 44.6), "NORMAL BIAS  120 \u00b5s", 22, anchor="lm")
    rule = aa(np.maximum(np.abs(V - 16.3) - 0.10, np.abs(U - 54) - 35) * mm * W) * 0.7
    img = over(img, "#22201E", np.maximum(np.asarray(im, F32) / 255 * 0.92, rule) * aa(lab_))
    # One soft window reflection across the whole shell.
    img = img + (aa(shell) * smooth(0, 1, 1 - np.abs(U * 0.8 + V * 0.6 - 30) / 26) * 0.020)[..., None]
    return finish(img, 1.6, rng)


def retro_vinyl(r, rng):
    y, x = grid()
    cx, cy, Ro = 0.80, 1.53, 0.735
    X, Y = x - cx, y - cy
    rr, th = np.hypot(X, Y), np.arctan2(Y, X)
    img = solid("#D9D2C5") * lamp(0.25, 0.7, 1.9, 0.80, 1.04)[..., None]
    img *= (1 + 0.010 * noise_px(rng, 420, 5))[..., None]
    disc_ = aa((rr - Ro) * W)
    for (dx, dy, s, k) in ((5, 7, 5, 0.40), (16, 26, 26, 0.42), (26, 60, 80, 0.34)):
        img *= (1 - k * blur(shift(disc_, dx, dy), s))[..., None]
    # Grooves: 1-D noise along the radius, drifting slightly with angle as a real spiral does.
    n = 6000
    fine = ndimage.gaussian_filter1d(rng.normal(0, 1, n), 1.6)
    loud = ndimage.gaussian_filter1d(rng.normal(0, 1, n), 26)
    fine, loud = fine / fine.std(), loud / loud.std()
    u = rr / Ro * (n - 1) + th / (2 * np.pi) * 5 + 3 * np.sin(th * 2 + rr * 9)
    g1 = np.interp(u.ravel(), np.arange(n), fine).reshape(u.shape).astype(F32)
    g2 = np.interp(u.ravel(), np.arange(n), loud).reshape(u.shape).astype(F32)
    rq = rr / Ro
    tracks = [0.435, 0.53, 0.615, 0.735, 0.83, 0.955]
    gap = np.zeros_like(rr)
    for t in tracks:
        gap = np.maximum(gap, smooth(0.0052, 0.0030, np.abs(rq - t)))
    smooth_zone = (rq < 0.435) | (rq > 0.962)
    groove = np.where(smooth_zone, 0.0, 1 - gap)
    # A groove scatters like a bundle of fibres: the highlight depends on the angle to its tangent.
    def fibre_light(az, elev, sharp):
        L = np.array([math.cos(az) * math.cos(elev), math.sin(az) * math.cos(elev), math.sin(elev)])
        h = L + np.array([0, 0, 1])
        h /= np.linalg.norm(h)
        t = -np.sin(th) * h[0] + np.cos(th) * h[1]
        return np.sqrt(np.clip(1 - t ** 2, 0, 1)) ** sharp
    k1 = fibre_light(math.radians(-128), 0.42, 150)
    k2 = fibre_light(math.radians(-62), 0.55, 420)
    side = 0.62 + 0.38 * np.cos(th - math.radians(-128))
    side2 = 0.5 + 0.5 * np.cos(th - math.radians(-62))
    body = 0.0075 + groove * (k1 * side * 0.21 * np.clip(1 + 0.30 * g1 + 0.24 * g2, 0.1, 3) + k2 * side2 * 0.10 * np.clip(1 + 0.45 * g1, 0, 3))
    body += (1 - groove) * (k1 ** 2.2 * side * 0.05 + 0.004)
    body *= 1 - 0.25 * groove * np.clip(-g1, 0, 2) * 0.5
    vin = body[..., None] * np.array([1.0, 0.975, 0.94], F32)
    # Raised outer bead.
    vin += (np.exp(-((rq - 0.985) / 0.004) ** 2) * (0.03 + 0.25 * np.clip(-(X * 0.6 + Y * 0.8) / rr, 0, 1) ** 3))[..., None]
    img = mix(img, vin, disc_)
    # Label.
    Rl = 0.335 * Ro
    grit = ndimage.gaussian_filter(rng.normal(0, 1, (H, W)), 1.2)
    grit = (grit / grit.std()).astype(F32)
    lab_ = lin(RED).astype(F32) * (1 + 0.035 * grit + 0.02 * noise_px(rng, 90, 3))[..., None]
    lab_ = mix(lab_, lin("#F2EADB").astype(F32) * (1 + 0.03 * grit)[..., None], aa(np.maximum(rr - Rl * 0.93, -(Y - 0.044)) * W))
    im = Image.new("L", (W, H), 0)
    c = (cx * W, cy * W)
    label(im, (c[0], c[1] - 158), "LATE SHIFT", 50, "Anton-Regular.ttf")
    label(im, (c[0], c[1] - 108), "The Night Bus Ensemble", 34, "InstrumentSerif-Italic.ttf")
    lab_ = over(lab_, "#F7F0E2", np.asarray(im, F32) / 255 * 0.95)
    im = Image.new("L", (W, H), 0)
    label(im, (c[0], c[1] + 104), "SIDE ONE", 25)
    label(im, (c[0], c[1] + 146), "33 1/3 RPM   STEREO", 17)
    lab_ = over(lab_, "#1A1716", np.asarray(im, F32) / 255 * 0.95)
    lab_ *= (1 - 0.35 * np.exp(-((rr - Rl * 0.42) * W / 2.2) ** 2))[..., None]
    lab_ *= (0.80 + 0.30 * np.clip(-(X * 0.6 + Y * 0.8) / Rl * 0.5 + 0.5, 0, 1))[..., None]
    img = mix(img, lab_, aa((rr - Rl) * W))
    img *= (1 - 0.5 * np.exp(-((rr - Rl) * W / 2.0) ** 2))[..., None]
    hole = 0.0225 * Ro * 1.15
    img = mix(img, solid("#CFC7B8"), aa((rr - hole) * W))
    img *= (1 - 0.65 * aa((rr - hole) * W) * smooth(-0.6, 0.9, -(X * 0.6 + Y * 0.8) / hole))[..., None]
    return finish(img, 1.3, rng)


def retro_radio(r, rng):
    y, x = grid()
    cx, cy = 0.5, 1.90
    X, Y = x - cx, y - cy
    rr, th = np.hypot(X, Y), np.degrees(np.arctan2(-Y, X))
    grit = ndimage.gaussian_filter(rng.normal(0, 1, (H, W)), 1.0)
    grit = (grit / grit.std()).astype(F32)
    img = solid("#211F1D") * (lamp(0.3, 0.3, 1.9, 0.55, 1.25) * (1 + 0.05 * grit))[..., None]
    # Speaker cloth is a drilled plate: one even dot grid that stops short of the dial.
    pitch = 36
    keep = np.zeros((H // pitch, W // pitch), F32)
    cyy, cxx = np.mgrid[0:H // pitch, 0:W // pitch]
    px, py = (cxx + 0.5) * pitch / W, (cyy + 0.5 + (H / pitch - H // pitch) / 2) * pitch / W
    keep[(np.hypot(px - cx, py - cy) > 0.925) & (py < 1.62)] = 1
    holes = dots(keep, pitch, 0.27)
    img *= (1 - 0.80 * holes)[..., None]
    lip = np.clip(shift(holes, 0, 2) - holes, 0, 1)
    img += lip[..., None] * 0.035
    r0, r1 = 0.386, 0.850
    glass = np.maximum(np.maximum(rr - r1, r0 - rr), Y - 0.02) * W
    frame = np.maximum(np.maximum(rr - r1 - 0.022, r0 - 0.05 - rr), Y - 0.042) * W
    gy, gx = np.gradient(frame)
    img = mix(img, solid("#8E7B5B") * (0.45 + 0.75 * np.clip(-(gx * 0.45 + gy * 0.9), -0.4, 1))[..., None], aa(frame))
    # Backlight: two bulbs behind a cream diffuser.
    bulbs = np.exp(-((X + 0.40) ** 2 + (Y + 0.42) ** 2) / 0.16) + 0.95 * np.exp(-((X - 0.40) ** 2 + (Y + 0.42) ** 2) / 0.16)
    lit = 0.32 + 0.66 * np.clip(bulbs, 0, 1.2)
    face = ramp(np.clip(lit, 0, 1), ["#7A4210", "#D08A30", "#F3C878", "#FFEBC0"], [0, 0.4, 0.75, 1])
    face *= (1 + 0.012 * grit)[..., None]
    inner = np.clip(-glass / 26, 0, 1)
    face *= (0.45 + 0.55 * inner ** 0.6)[..., None]
    img = mix(img, face, aa(glass))
    # Scales, each one a real band mapped to the arc.
    ink = Image.new("L", (W, H), 0)
    marks, ticks = np.zeros((H, W), F32), []
    inside = (th > 4) & (th < 176) & (Y < 0)

    def arc_scale(rad, lo, hi, majors, minor, size, tick, log=False, name=None, unit=None):
        nonlocal marks
        f = (lambda v: (math.log(v / lo) / math.log(hi / lo))) if log else (lambda v: (v - lo) / (hi - lo))
        to_ang = lambda v: 166 - f(v) * 152
        marks = np.maximum(marks, aa((np.abs(rr - rad) - 0.0011) * W) * (th > 13) * (th < 167))
        v = lo
        while v <= hi + 1e-6:
            a = math.radians(to_ang(v))
            big = any(abs(v - m) < 1e-6 for m in majors)
            ticks.append((a, rad, rad + tick * (1.0 if big else 0.5), 0.0038 if big else 0.0020))
            v += minor
        for m in majors:
            a = to_ang(m)
            q = rad + tick + size * 0.62 / W + 0.004
            px_ = (cx + q * math.cos(math.radians(a))) * W
            half = font("ArchivoBlack-Regular.ttf", size).getlength(f"{m:g}") * 0.5 * abs(math.sin(math.radians(a))) + size * 0.4 * abs(math.cos(math.radians(a)))
            if half + 22 < px_ < W - half - 22:  # a numeral is either whole or off the page
                label(ink, (px_, (cy - q * math.sin(math.radians(a))) * W), f"{m:g}", size, angle=a - 90)
        if name:
            q = rad - 0.026
            label(ink, ((cx + q * math.cos(math.radians(77))) * W, (cy - q * math.sin(math.radians(77))) * W), name, 25, angle=-13)
    arc_scale(0.728, 88, 108, [88, 90, 92, 94, 96, 98, 100, 102, 104, 106, 108], 0.5, 44, 0.028, name="FM  MHz")
    arc_scale(0.585, 5.9, 12.0, [6, 7, 8, 9, 10, 11, 12], 0.1, 32, 0.020, log=True, name="SW  MHz")
    arc_scale(0.448, 530, 1610, [550, 600, 700, 800, 1000, 1200, 1400, 1600], 10, 28, 0.018, log=True, name="AM  kHz")
    marks = np.maximum(marks, cover(lambda d, k: [stroke(d, k, [(cx + q * math.cos(a), cy - q * math.sin(a)) for q in (q0, q1)], w, caps=False)
                                                  for a, q0, q1, w in ticks]))
    img = over(img, "#3A1C0B", np.maximum(marks * inside, np.asarray(ink, F32) / 255) * aa(glass) * 0.92)
    # Needle.
    a = math.radians(166 - (98.3 - 88) / 20 * 152)
    along, across = X * math.cos(a) - Y * math.sin(a), X * math.sin(a) + Y * math.cos(a)
    nd = np.maximum(np.abs(across) - 0.0034, np.maximum(0.3 - along, along - 0.832)) * W
    img *= (1 - 0.40 * ndimage.gaussian_filter(shift(aa(nd), 10, 8), 5) * aa(glass))[..., None]
    img = over(img, RED, aa(nd) * aa(glass))
    img += (aa(glass) * smooth(0, 1, 1 - np.abs(X * 0.72 + Y * 0.70 + 0.52) / 0.12) * 0.045)[..., None]
    # Spun aluminium knob.
    rk = 0.335
    for (dx, dy, s, k) in ((8, 14, 9, 0.5), (20, 44, 40, 0.5)):
        img *= (1 - k * blur(shift(aa((rr - rk) * W), dx, dy), s))[..., None]
    ang = np.radians(th)
    turn = np.interp((rr * W).ravel(), np.arange(900), ndimage.gaussian_filter1d(rng.normal(0, 1, 900), 0.8)).reshape(rr.shape)
    cone = 0.5 + 0.5 * np.cos(2 * (ang - math.radians(118)))
    cone = cone ** 3 * 0.75 + 0.30 * (0.5 + 0.5 * np.cos(2 * (ang - math.radians(35)))) ** 6
    top = ramp(np.clip(0.18 + 0.72 * cone + 0.030 * turn, 0, 1), ["#4A453E", "#8F887B", "#D8D0C0", "#FFFBF0"])
    img = mix(img, solid("#2B2826") * (0.6 + 0.9 * (np.sin(ang * 90) > 0) * np.clip(0.4 + 0.6 * np.sin(ang + 0.5), 0, 1))[..., None], aa((rr - rk) * W))
    img = mix(img, top, aa((rr - rk * 0.90) * W))
    ringd = np.exp(-((rr - rk * 0.90) * W / 2.6) ** 2)
    img = img * (1 - 0.3 * ringd)[..., None] + (np.exp(-((rr - rk * 0.885) * W / 2.0) ** 2) * np.clip(np.sin(ang + 0.6), 0, 1) * 0.5)[..., None]
    dimple = np.hypot(X - 0.235 * math.cos(a), Y + 0.235 * math.sin(a))
    img = mix(img, solid("#6E675B") * (0.7 + 14 * np.clip(Y + 0.235 * math.sin(a), -0.03, 0.03))[..., None], aa((dimple - 0.024) * W))
    return finish(img, 1.4, rng)


def retro_testcard(r, rng):
    """An original test card, then the tube: curvature, triads, scanlines, glow."""
    s = 2
    im = Image.new("RGB", (W * s, H * s), "#2B2C2F")
    d = ImageDraw.Draw(im)
    P = 160 * s
    q = lambda *v: [int(a * P) for a in v]
    for i in range(10):
        d.line([(i * P, 0), (i * P, H * s)], fill="#4A4B50", width=3 * s)
    for j in range(21):
        d.line([(0, j * P), (W * s, j * P)], fill="#4A4B50", width=3 * s)
    for i in range(9):  # castellated edge
        for yy in (0, 19.5):
            d.rectangle(q(i + 0.0, yy, i + 0.5, yy + 0.5), fill="#D9D7D0" if i % 2 == 0 else "#17171A")
    disc_ = Image.new("L", im.size, 0)
    ImageDraw.Draw(disc_).ellipse(q(0.5, 8.0, 8.5, 16.0), fill=255)
    c = Image.new("RGB", im.size, "#17171A")
    e = ImageDraw.Draw(c)
    e.rectangle(q(0, 8.0, 9, 9.5), fill="#D9D7D0")
    e.rectangle(q(3.0, 8.62, 6.0, 9.5), fill="#17171A")
    for i, col in enumerate(["#D8CFA8", "#C9A227", "#5E9C95", "#4F7F4A", "#8C5A7E", "#B3352B", "#33508A", "#1D1D20"]):
        e.rectangle(q(0.5 + i, 9.5, 1.5 + i, 11.4), fill=col)
    for i in range(8):
        g = int(20 + 205 * (i / 7) ** 1.0)
        e.rectangle(q(0.5 + i, 11.4, 1.5 + i, 12.2), fill=(g, g, int(g * 0.98)))
    e.rectangle(q(0, 12.2, 9, 13.6), fill="#17171A")
    # Frequency gratings, coarser to finer.
    xx = 1.0 * P
    for n, w in ((4, 30), (6, 20), (9, 14), (13, 9)):
        for i in range(n):
            e.rectangle([int(xx), int(12.45 * P), int(xx + w * s), int(13.35 * P)], fill="#D9D7D0")
            xx += 2 * w * s
        xx += 26 * s
    e.rectangle(q(0, 13.6, 9, 14.5), fill="#B3352B")
    e.rectangle(q(0, 14.5, 9, 16.0), fill="#D9D7D0")
    e.rectangle(q(3.4, 14.5, 5.6, 15.2), fill="#17171A")
    im.paste(c, (0, 0), disc_)
    d = ImageDraw.Draw(im)
    d.ellipse(q(0.5, 8.0, 8.5, 16.0), outline="#D9D7D0", width=9 * s)
    d.text((4.5 * P, 9.07 * P), "STAND BY", font=font("ArchivoBlack-Regular.ttf", 66 * s), fill="#D9D7D0", anchor="mm")
    d.text((4.5 * P, 14.05 * P), "NORMAL SERVICE WILL RESUME", font=font("ArchivoBlack-Regular.ttf", 48 * s), fill="#F1EFE8", anchor="mm")
    d.line([(4.5 * P, 12.2 * P), (4.5 * P, 13.6 * P)], fill="#D9D7D0", width=5 * s)
    flat = to_linear(im.reduce(s))
    y, x = grid()
    u, v = (x - 0.5) * 2, (y - A / 2) / (A / 2)
    k = 1 + 0.020 * (u ** 2 + v ** 2)
    sx, sy = (u * k * 0.985 / 2 + 0.5) * W, (v * k * 0.985 / 2 + 0.5) * H
    img = np.zeros_like(flat)
    for ch, off in ((0, 1.6), (1, 0.0), (2, -1.6)):  # convergence error grows towards the sides
        a = ndimage.gaussian_filter(flat[..., ch], (0.8, 1.7))
        img[..., ch] = ndimage.map_coordinates(a, [sy, sx + off * u], order=1, mode="constant")
    yy, xx = np.mgrid[0:H, 0:W].astype(F32)
    beam = (0.5 + 0.5 * np.cos(sy * 2 * np.pi / 8)) ** 1.0
    lum = img.mean(-1)
    img *= (0.50 + 0.72 * beam * (1 - 0.35 * lum))[..., None]
    tri = np.stack([0.78 + 0.44 * (0.5 + 0.5 * np.cos((xx - c_) * 2 * np.pi / 6)) for c_ in (0, 2, 4)], -1)
    img *= tri.astype(F32)
    halo = np.stack([blur(img[..., i], 22) for i in range(3)], -1)
    img = img * 0.95 + halo * 0.26
    corner = (np.abs(u) ** 7 + np.abs(v) ** 16) ** (1 / 7)
    img *= (smooth(1.03, 0.955, corner) * (1.08 - 0.40 * (u ** 2 * 0.5 + v ** 2 * 0.6)))[..., None]
    roll = np.exp(-((y - 0.62) / 0.12) ** 2) * 0.05
    img *= (1 + roll)[..., None]
    return finish(img, 1.5, rng)


def retro_flap(r, rng):
    """A departures board: nine letters wide, mostly waiting."""
    cols, cw, ch = 9, W / 9, 228.6
    rows = 14
    text = {8: "SOMEWHERE", 9: "ELSEWHERE", 11: "ON TIME"}
    dim = {8: 0.42, 9: 0.98, 11: 0.95}
    yy, xx = np.mgrid[0:H, 0:W].astype(F32)
    yy += 0.5
    xx += 0.5
    ci, ri = np.floor(xx / cw), np.floor(yy / ch)
    lx, ly = xx - (ci + 0.5) * cw, yy - (ri + 0.5) * ch
    hw, hh = cw / 2 - 7, ch / 2 - 13
    qx, qy = np.abs(lx) - hw + 10, np.abs(ly) - hh + 10
    cell = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - 10
    grit = ndimage.gaussian_filter(rng.normal(0, 1, (H, W)), 0.9)
    grit = (grit / grit.std()).astype(F32)
    img = solid("#0D0D0E")
    # Each half-leaf leans at its own small angle, so each one catches a little more or less light.
    tilt = rng.normal(0, 1, (rows + 2, cols, 2)).astype(F32)
    half = (ly > 0).astype(int)
    lean = tilt[ri.astype(int), ci.astype(int), half]
    t = np.abs(ly) / hh
    shade_ = np.where(ly < 0, 1.10 - 0.18 * t, 0.72 + 0.34 * t) * (1 + 0.075 * lean)
    leaf = lin("#262628").astype(F32) * (shade_ * (1 + 0.045 * grit))[..., None]
    ink = Image.new("L", (W, H), 0)
    f = font("Anton-Regular.ttf", 178)
    d = ImageDraw.Draw(ink)
    level = np.zeros((rows + 2, cols), F32)
    red = np.zeros((rows + 2, cols), F32)
    for row, s in text.items():
        for i, chh in enumerate(s):
            if chh == " ":
                continue
            d.text(((i + 0.5) * cw, (row + 0.5) * ch + 2), chh, font=f, fill=255, anchor="mm")
            level[row, i] = dim[row]
            red[row, i] = row == 11
    glyph = np.asarray(ink, F32) / 255 * level[ri.astype(int), ci.astype(int)]
    isred = red[ri.astype(int), ci.astype(int)]
    colr = np.where(isred[..., None] > 0, lin("#E0281F").astype(F32), lin("#F1EDE2").astype(F32))
    leaf = mix(leaf, colr * (np.clip(shade_, 0, 1.15) * (1 + 0.02 * grit))[..., None], glyph)
    img = mix(img, leaf, aa(cell))
    # Split, hinge pins, and the lip of the top leaf shading the lower one.
    split = aa(np.abs(ly) - 2.2) * (cell < 0)
    img *= (1 - 0.92 * split)[..., None]
    img *= (1 - 0.42 * np.exp(-np.clip(ly - 2, 0, None) / 9) * (ly > 0) * (cell < 0))[..., None]
    img += (np.exp(-((ly + 4.4) / 1.1) ** 2) * (cell < -1) * 0.022)[..., None]
    pin = np.maximum(np.abs(np.abs(lx) - hw + 1.5) - 5.5, np.abs(ly) - 15)
    img = mix(img, solid("#3A3A3D") * (1 - 0.02 * ly)[..., None], aa(pin))
    edge = np.exp(-((cell + 1.5) / 1.3) ** 2) * (ly < -hh + 12)
    img += edge[..., None] * 0.035
    img *= lamp(0.45, 1.35, 1.35, 0.50, 1.30)[..., None]
    return finish(img, 1.3, rng)


def retro_riso(r, rng):
    """Three spot inks, each on its own screen angle and each a little off register."""
    paper, inks = "#F3EDE0", {"y": "#FFC31F", "r": "#EE4638", "b": "#2F4D8C"}
    y, x = grid()
    plates = {k: np.zeros((H, W), F32) for k in inks}

    def put(k, mask, tone):
        plates[k] = plates[k] * (1 - mask) + mask * tone

    def leaf(x0, y0, ang, ln, wd):
        a = math.radians(ang)
        u, v = (x - x0) * math.cos(a) + (y - y0) * math.sin(a), -(x - x0) * math.sin(a) + (y - y0) * math.cos(a)
        t = np.clip(u / ln, 0, 1)
        half = wd * np.clip(np.sin(np.pi * t ** 0.8), 0, 1) ** 0.9
        m = aa(np.maximum(np.abs(v) - half, np.maximum(-u, u - ln)) * W)
        rib = aa((np.abs(v) - 0.0022) * W)
        side = aa((np.abs(np.abs(((u - np.abs(v) * 0.9) / (ln * 0.13)) % 1 - 0.5) - 0.0) * ln * 0.13 - 0.0014) * W)
        return m, np.maximum(rib, side), v
    # Whole orange behind, half orange in front.
    ox, oy, R1 = 0.335, 1.345, 0.268
    d1 = np.hypot(x - ox, y - oy)
    m1 = aa((d1 - R1) * W)
    lit = np.clip(1 - np.hypot(x - ox + 0.095, y - oy + 0.10) / 0.40, 0, 1)
    put("y", m1, 1.0)
    put("r", m1, np.clip(0.92 - 0.95 * lit, 0.05, 1))
    pores = Image.new("L", (W, H), 0)
    dp = ImageDraw.Draw(pores)
    for _ in range(260):
        a, q = rng.random() * 6.283, R1 * math.sqrt(rng.random()) * 0.96
        px, py = (ox + q * math.cos(a)) * W, (oy + q * math.sin(a)) * W
        dp.ellipse([px - 3, py - 3, px + 3, py + 3], fill=255)
    plates["r"] = np.maximum(plates["r"], np.asarray(pores, F32) / 255 * 0.95 * m1)
    put("b", m1, np.clip(1.5 * np.hypot(x - ox + 0.11, y - oy + 0.12) / R1 - 1.75, 0, 0.55))
    calyx = np.hypot(x - ox - 0.03, y - oy + 0.222)
    for k_, t in (("y", 1.0), ("r", 0.0), ("b", 0.95)):
        put(k_, aa((calyx - 0.020) * W), t)
    for args, dark in (((0.365, 1.125, -28, 0.40, 0.092), 0.95), ((0.352, 1.125, -152, 0.30, 0.074), 0.62)):
        m, veins, v = leaf(*args)
        put("y", m, 0.95)
        put("r", m, 0.0)
        put("b", m, np.where(v > 0, dark, dark * 0.62) * (1 - veins))
    sx, sy, R2 = 0.655, 1.690, 0.338
    dx, dy = x - sx, y - sy
    d2, th = np.hypot(dx, dy), np.arctan2(dy, dx) + 0.17
    m2 = aa((d2 - R2) * W)
    # A slim offset shadow keeps the two fruits apart.
    gap = aa((np.hypot(dx + 0.012, dy + 0.012) - R2 - 0.016) * W)
    for k_ in inks:
        put(k_, gap, 0.0)
    put("y", m2, 1.0)
    put("r", m2, np.clip((d2 / R2 - 0.90) * 30, 0, 1) * 0.72)
    pith = aa((np.abs(d2 / R2 - 0.905) - 0.028) * R2 * W)
    put("y", pith, 0.12)
    n = 10
    sec = np.abs((th / (2 * np.pi) * n) % 1 - 0.5) * 2 * np.pi / n
    wall = (0.5 * 2 * np.pi / n - sec) * d2
    rad = 0.026
    qx, qy = rad + 0.0085 - wall, d2 - (R2 * 0.862 - rad)
    seg = np.where((qx > 0) & (qy > 0), np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) - rad, np.maximum(qx, qy) - rad)
    seg = np.maximum(seg, 0.042 - d2)
    ms = aa(seg * W)
    put("y", aa((d2 - R2 * 0.88) * W) * (1 - ms), 0.12)
    put("y", ms, 1.0)
    juice = 0.42 + 0.30 * np.sin(th * 74 + 9 * np.sin(d2 * 30)) * np.clip(d2 / R2, 0, 1) + 0.25 * d2 / R2
    put("r", ms, np.clip(juice, 0.12, 0.95))
    put("b", m2, 0.0)
    pip = np.zeros((H, W), F32)
    for (a, q) in ((0.62, 0.125), (2.51, 0.118), (4.40, 0.130)):
        a -= 0.17
        u, v = dx * math.cos(a) + dy * math.sin(a) - q, -dx * math.sin(a) + dy * math.cos(a)
        pip = np.maximum(pip, aa((np.hypot(u / 1.9, v * (1 + 9 * u)) - 0.0155) * W))
    put("y", pip, 0.25)
    put("r", pip, 0.12)
    put("b", pip, 0.0)
    ring = np.zeros((H, W), F32)
    for (a, q) in ((0.62, 0.125), (2.51, 0.118), (4.40, 0.130)):
        a -= 0.17
        u, v = dx * math.cos(a) + dy * math.sin(a) - q, -dx * math.sin(a) + dy * math.cos(a)
        ring = np.maximum(ring, aa((np.abs(np.hypot(u / 1.9, v * (1 + 9 * u)) - 0.0155) - 0.0018) * W))
    plates["b"] = np.maximum(plates["b"], ring)
    # Ground shadow in blue only, coarse.
    sh = np.exp(-((x - 0.60) / 0.40) ** 2 - ((y - 2.045) / 0.030) ** 2)
    plates["b"] = np.maximum(plates["b"], sh * 0.55 * (1 - m2))
    img = solid(paper)
    grit = ndimage.gaussian_filter(rng.normal(0, 1, (H, W)), 1.1)
    grit = (grit / grit.std()).astype(F32)
    img *= (1 + 0.012 * grit + 0.012 * noise_px(rng, 300, 4))[..., None]
    for k_, ang, pitch, off in (("y", 0, 11, (-7, 6)), ("r", 45, 13, (8, -5)), ("b", 75, 13, (-5, -10))):
        tone = shift(plates[k_], *off)
        cov = np.where(tone > 0.93, 1.0, halftone(tone, pitch, ang)).astype(F32)
        # Soy ink never lies flat: roller streaks, mottling and pinholes.
        lay = 0.93 + 0.05 * noise_px(rng, 60, 4) * 0.7 - 0.55 * smooth(1.55, 2.7, grit + 0.55 * noise_px(rng, 140, 3))
        lay += 0.025 * ndimage.gaussian_filter1d(rng.normal(0, 1, H), 5)[:, None] * 2
        cov = ndimage.gaussian_filter(cov, 0.6) * np.clip(lay, 0, 1)
        img *= 1 - cov[..., None] * (1 - lin(inks[k_]).astype(F32))
        grit = np.roll(grit, (311, 173), (0, 1))
    return finish(img, 1.6, rng)


def style_retro(r, rng):
    return globals()["retro_" + r.p["kind"]](r, rng)


STYLES["retro"] = style_retro
CATEGORIES.append({"id": "retro", "label": "Retro",
                   "keywords": ["retro", "vintage", "70s", "80s", "analog", "old school", "nostalgia"]})
RECIPES += [
    R("retro_sun_stripes", "Sunny Side", "retro", "retro", ["70s", "stripes", "orange", "warm"], kind="stripes",
      bg="#EFE2C8", bands=["#5B2A1B", "#B23E1F", "#DE7A2A", "#EDB04A", "#F6DDA6"][::-1]),
    R("retro_cassette", "Mixtape", "retro", "retro", ["cassette", "tape", "music", "80s"], kind="cassette"),
    R("retro_vinyl", "Side One", "retro", "retro", ["vinyl", "record", "music", "turntable"], True, kind="vinyl"),
    R("retro_radio", "Late Radio", "retro", "retro", ["radio", "dial", "fm", "amber"], kind="radio"),
    R("retro_test_card", "Stand By", "retro", "retro", ["tv", "test card", "crt", "scanlines"], kind="testcard"),
    R("retro_departures", "Elsewhere", "retro", "retro", ["split flap", "airport", "travel", "flip clock"], kind="flap"),
    R("retro_riso_orange", "Riso Orange", "retro", "retro", ["risograph", "print", "orange", "fruit"], kind="riso"),
]


# --------------------------------------------------------------------------------------------
# Blueprint
# --------------------------------------------------------------------------------------------

class Draft:
    """A drawing sheet: filled parts that hide what is under them, then ink on top."""

    def __init__(self, img):
        self.img = img

    def part(self, mask, color, shadow=0.0, reach=8, soft=9):
        if shadow:
            self.img = self.img * (1 - shadow * blur(shift(mask, reach * 0.55, reach), soft))[..., None]
        self.img = over(self.img, color, mask)

    def ink(self, draw, color, alpha=1.0):
        self.img = over(self.img, color, (draw if isinstance(draw, np.ndarray) else cover(draw)) * alpha)


def dashed(d, k, pts, width, pattern, fill=255):
    """Dash-dot along a polyline; pattern is (on, off, on, off...) in width units."""
    pts = np.asarray(pts, float)
    seg = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    s, i = 0.0, 0
    while s < seg[-1]:
        e = min(s + pattern[i % len(pattern)], seg[-1])
        if i % 2 == 0:
            q = np.linspace(s, e, max(2, int((e - s) / 0.01) + 1))
            stroke(d, k, np.c_[np.interp(q, seg, pts[:, 0]), np.interp(q, seg, pts[:, 1])], width, fill, caps=False)
        s, i = e, i + 1


def arrow(d, k, x, y, ang, size=0.012, fill=255):
    a = math.radians(ang)
    c, s = math.cos(a), math.sin(a)
    poly(d, k, [(x, y), (x - c * size - s * size * 0.27, y - s * size + c * size * 0.27), (x - c * size + s * size * 0.27, y - s * size - c * size * 0.27)], fill)


def write(d, k, x, y, text, size, face="ArchivoBlack-Regular.ttf", anchor="lm", fill=255):
    """Text in width units; refuses to run off the sheet."""
    f = font(face, int(round(size * k)))
    b = d.textbbox((x * k, y * k), text, font=f, anchor=anchor)
    assert b[0] > 0.02 * k and b[2] < 0.98 * k and b[1] > 0 and b[3] < A * k, f"text leaves the frame: {text}"
    d.text((x * k, y * k), text, font=f, fill=fill, anchor=anchor)


# Radius, distance to next surface, index after the surface, clear diameter: a classic double Gauss, in mm.
GAUSS = [(29.475, 3.76, 1.67, 25.2), (84.83, 0.12, 1.0, 25.2), (19.275, 4.025, 1.67, 23.0), (40.77, 3.275, 1.699, 23.0),
         (12.75, 5.705, 1.0, 18.0), (None, 4.5, 1.0, 17.1), (-14.495, 1.18, 1.603, 17.0), (40.77, 6.065, 1.658, 20.0),
         (-20.385, 0.19, 1.0, 20.0), (437.065, 3.22, 1.717, 20.0), (-39.73, 0.0, 1.0, 20.0)]


def trace_ray(h):
    """Snell's law through every surface. Returns the polyline and the exit slope."""
    z0, n1, x, z = 0.0, 1.0, h, -200.0
    dx, dz = 0.0, 1.0
    pts = [(x, z)]
    for (R_, t, n2, _) in GAUSS:
        if R_ is None:
            s = (z0 - z) / dz
        else:
            cz = z0 + R_
            b = dx * x + dz * (z - cz)
            c = x * x + (z - cz) ** 2 - R_ * R_
            q = math.sqrt(b * b - c)
            s = -b - q if R_ > 0 else -b + q
        x, z = x + dx * s, z + dz * s
        pts.append((x, z))
        if R_ is not None:
            nx, nz = x / R_, (z - z0 - R_) / R_
            ci = -(dx * nx + dz * nz)
            m = n1 / n2
            ct = math.sqrt(1 - m * m * (1 - ci * ci))
            dx, dz = m * dx + (m * ci - ct) * nx, m * dz + (m * ci - ct) * nz
        n1 = n2
        z0 += t
    return pts, dx / dz


def tech_lens(r, rng):
    y, x = grid()
    mm = 0.0203
    top = 0.695
    P = lambda a, z: (0.5 + a * mm, top + z * mm)
    # Cyanotype: uneven coat, fold lines, chalky white line.
    coat = 0.5 + 0.10 * noise_px(rng, 800, 5) + 0.018 * noise_px(rng, 6, 2)
    img = ramp(coat, ["#0A2C55", "#13427A", "#1D5492"])
    for f0 in (A / 4, A / 2, 3 * A / 4):
        e = (y - f0) * W + 1.2 * noise_px(rng, 90, 3)
        img *= (1 + 0.07 * np.exp(-(e / 2.0) ** 2) - 0.05 * np.exp(-((e - 5) / 7) ** 2))[..., None]
    s = Draft(img)
    g = 5 * mm
    def fine(d, k):
        for i in range(-8, 9):
            stroke(d, k, [(0.5 + i * g, 0), (0.5 + i * g, A)], 0.0009, 255, False)
        n = int(top / g) + 1
        for j in range(-n, 14):
            stroke(d, k, [(0, top + j * g), (1, top + j * g)], 0.0009, 255, False)
    s.ink(fine, "#9CC3E6", 0.13)

    zs = np.r_[0, np.cumsum([g_[1] for g_ in GAUSS])][:-1]

    def sag(R_, a):
        return a * 0 if R_ is None else R_ - np.sign(R_) * np.sqrt(R_ ** 2 - a ** 2)

    def edge(i, semi):
        R_, _, _, dia = GAUSS[i]
        clear = dia / 2
        a = np.linspace(-clear, clear, 60)
        z = zs[i] + sag(R_, a)
        lift = z[-1]
        return np.vstack([[(-semi, lift)], np.c_[a, z], [(semi, lift)]])
    glass = [(0, 1), (2, 3), (3, 4), (6, 7), (7, 8), (9, 10)]
    outlines = []
    for (i, j) in glass:
        semi = {0: 12.6, 2: 11.5, 3: 11.5, 6: 10.0, 7: 10.0, 9: 10.0}[i] + 0.7
        outlines.append(np.vstack([edge(i, semi), edge(j, semi)[::-1]]))
    to = lambda pts: [P(a, z) for a, z in pts]
    body = cover(lambda d, k: [poly(d, k, to(o)) for o in outlines])
    s.ink(body, "#BFDDF2", 0.13)
    # Section hatching, alternating per element.
    for n, o in enumerate(outlines):
        m = cover(lambda d, k: poly(d, k, to(o)), 2)
        a = (x + y * (1 if n % 2 else -1)) / 0.0185
        s.ink(m * aa((np.abs((a % 1) - 0.5) * 0.0185 / math.sqrt(2) - 0.0005) * W), "#DCEBF7", 0.42)
    # Rays: a fan of nine, drawn where the glass really sends them.
    hs = np.array([-11.6, -8.7, -5.8, -2.9, 0, 2.9, 5.8, 8.7, 11.6])
    traced = [trace_ray(h + 1e-6) for h in hs]
    paraxial, slope = trace_ray(0.2)
    focus = zs[-1] + (paraxial[-1][1] - zs[-1]) - paraxial[-1][0] / slope
    lines = []
    for pts, m in traced:
        lines.append([(a, z) for a, z in pts] + [(pts[-1][0] + m * (focus - pts[-1][1]), focus)])
    s.ink(lambda d, k: [stroke(d, k, to(l), 0.0016, 255, False) for n, l in enumerate(lines) if n not in (4, 8)], "#EAF3FA", 0.62)
    s.ink(lambda d, k: dashed(d, k, [(0.5, 0), (0.5, A)], 0.0015, (0.050, 0.010, 0.006, 0.010)), "#EAF3FA", 0.70)
    s.ink(lambda d, k: [stroke(d, k, to(o) + to(o)[:2], 0.0040) for o in outlines], "#F3F8FC", 0.96)
    # Iris, focal plane, and the barrel suggested by its section only.
    def hard(d, k):
        zs_ = zs[5]
        for sg in (-1, 1):
            stroke(d, k, [P(sg * 8.55, zs_), P(sg * 13.6, zs_)], 0.0062, 255, False)
            stroke(d, k, [P(sg * 8.55, zs_ - 0.8), P(sg * 8.55, zs_ + 0.8)], 0.0030, 255, False)
        stroke(d, k, [P(-15.5, focus), P(15.5, focus)], 0.0040, 255, False)
        for i in range(22):
            a = -15.2 + i * 1.42
            stroke(d, k, [P(a, focus), P(a - 0.9, focus + 0.9)], 0.0013, 255, False)
    s.ink(hard, "#F3F8FC", 0.96)

    def notes(d, k):
        # Dimensions sit outside the glass, extension lines and all.
        def vdim(a, z0, z1, text):
            X = P(a, 0)[0]
            for z in (z0, z1):
                stroke(d, k, [(X - 0.012, P(0, z)[1]), (X + 0.012, P(0, z)[1])], 0.0013, 255, False)
            stroke(d, k, [P(a, z0), P(a, z1)], 0.0013, 255, False)
            arrow(d, k, *P(a, z0), -90)
            arrow(d, k, *P(a, z1), 90)
            ym = (P(0, z0)[1] + P(0, z1)[1]) / 2
            d.rectangle([(X - 0.060) * k, (ym - 0.020) * k, (X + 0.060) * k, (ym + 0.020) * k], fill=0)
            write(d, k, X, ym, text, 0.0205, anchor="mm")
        vdim(-17.2, 0.0, zs[-1], f"{zs[-1]:.2f}")
        vdim(-17.2, zs[-1], focus, f"{focus - zs[-1]:.2f}")
        for n, o in enumerate(outlines):
            zc = [zs[i] for i in (0, 2, 3, 6, 7, 9)][n] + [3.7, 4.7, 4.6, -1.3, 3.0, 1.5][n]
            a0 = [13.3, 12.2, 12.0, 10.5, 10.5, 10.5][n]
            stroke(d, k, [P(a0, zc), P(15.9, zc)], 0.0013, 255, False)
            write(d, k, P(16.4, 0)[0], P(0, zc)[1], f"G{n + 1}", 0.0215)
        write(d, k, P(16.4, 0)[0], P(0, zs[5] + 0.1)[1], "STOP", 0.0165)
        stroke(d, k, [P(13.6, zs[5]), P(15.9, zs[5])], 0.0013, 255, False)
        write(d, k, 0.080, A - 0.060, "OBJECTIVE 50 mm  1:2", 0.0235)
        write(d, k, 0.920, A - 0.060, "SIX ELEMENTS, FOUR GROUPS", 0.0165, anchor="rm")
    s.ink(notes, "#EAF3FA", 0.86)
    s.ink(lambda d, k: (stroke(d, k, to(lines[8]), 0.0036, 255, False), disc(d, k, *P(0, focus), 0.0095)), "#F0392B", 1.0)
    out = s.img * lamp(0.4, 1.0, 1.9, 0.80, 1.05)[..., None]
    return finish(out, 2.0, rng)


def gear_outline(cx, cy, z, m, phase, tip=1.05, root=1.25):
    """Cycloidal-looking watch tooth: straight flank, pointed-arch tip."""
    r0, p = z * m / 2, 2 * math.pi / z
    shape = [(-0.300, -root), (-0.255, -0.35), (-0.235, 0.0), (-0.205, 0.42), (-0.120, 0.85), (0.0, tip),
             (0.120, 0.85), (0.205, 0.42), (0.235, 0.0), (0.255, -0.35), (0.300, -root)]
    out = []
    for i in range(z):
        for (f, h) in shape:
            a, q = phase + (i + f) * p, r0 + h * m
            out.append((cx + q * math.cos(a), cy + q * math.sin(a)))
    return out


def tech_gears(r, rng):
    y, x = grid()
    paper = solid("#EFE8D8")
    paper *= (1 + 0.014 * noise_px(rng, 600, 5) + 0.010 * noise_px(rng, 5, 2))[..., None]
    paper *= lamp(0.4, 0.8, 2.0, 0.90, 1.03)[..., None]
    s = Draft(paper)
    INKC, BRASS, STEEL, RUBY = "#23201D", "#DDBF7D", "#C3C6C4", "#C9201A"

    def arbor(prev, ang, dist):
        a = math.radians(ang)
        return prev[0] + dist * math.cos(a), prev[1] + dist * math.sin(a)
    # (wheel teeth, module, pinion leaves of the next arbor, bearing to it)
    m1, m2, m3, m4 = 0.0100, 0.0070, 0.0058, 0.0050
    barrel = (0.965, 1.930)
    centre = arbor(barrel, 196, m1 * (76 + 12) / 2)
    third = arbor(centre, 232, m2 * (80 + 10) / 2)
    fourth = arbor(third, 322, m3 * (75 + 10) / 2)
    escape = arbor(fourth, 20, m4 * (72 + 8) / 2)

    def mesh(phase_a, za, ang, zb):
        """Phase of B that puts a gap wherever A has a tooth."""
        a = math.radians(ang)
        frac = ((a - phase_a) / (2 * math.pi / za)) % 1
        return a + math.pi + (0.5 + frac) * 2 * math.pi / zb
    ph_b = 0.02
    ph_c = mesh(ph_b, 76, 196, 12)
    ph_t = mesh(ph_c, 80, 232, 10)
    ph_f = mesh(ph_t, 75, 322, 10)
    ph_e = mesh(ph_f, 72, 20, 8)

    def ring_lines(c, radii, w=0.0018):
        rr = np.hypot(x - c[0], y - c[1])
        out = np.zeros((H, W), F32)
        for q in radii:
            out = np.maximum(out, aa((np.abs(rr - q) - w / 2) * W))
        return out

    def wheel(c, z, m, ph, arms, spin=0.0, color=BRASS, lift=10):
        pts = gear_outline(*c, z, m, ph)
        rp = z * m / 2
        X, Y = x - c[0], y - c[1]
        rr, th = np.hypot(X, Y), np.arctan2(Y, X)
        teeth = cover(lambda d, k: poly(d, k, pts))
        rim_in, hub = rp * 0.80, rp * 0.235
        gap_ = np.full((H, W), 9.0, F32)
        if arms:
            # Crossings: arms that flare into rim and hub with a fillet.
            sect = np.abs(((th - spin) / (2 * np.pi) * arms) % 1 - 0.5) * 2 * np.pi / arms
            armw = rp * 0.052 * (1 + 0.5 * ((rr - (rim_in + hub) / 2) / (rim_in - hub) * 2) ** 2)
            f = rp * 0.055
            a1, a2 = np.maximum(rr - rim_in, hub - rr), armw - (np.pi / arms - sect) * rr
            gap_ = np.where((a1 > -f) & (a2 > -f), np.hypot(np.maximum(a1 + f, 0), np.maximum(a2 + f, 0)) - f, np.maximum(a1, a2))
        hole = aa(gap_ * W)
        m_ = teeth * (1 - hole)
        s.part(m_, color, 0.30, lift, lift * 1.1)
        # Circular graining on the metal, then the outline.
        s.img *= (1 + m_ * 0.035 * np.sin(rr * W * 0.9) * smooth(0, 1, np.abs(np.cos(th - 0.8))))[..., None]
        s.img *= (1 + m_ * 0.10 * np.cos(2 * (th + 0.9)))[..., None]
        ol = cover(lambda d, k: stroke(d, k, pts + pts[:1], 0.0024))
        ol = np.maximum(ol, aa((np.abs(gap_) - 0.0011) * W))
        ol = np.maximum(ol, ring_lines(c, [rp * 0.86], 0.0014))
        s.ink(ol, INKC, 0.95)

    def pinion(c, z, m, ph, jewel):
        pts = gear_outline(*c, z, m, ph, tip=0.80)
        s.part(cover(lambda d, k: poly(d, k, pts)), STEEL, 0.32, 5, 5)
        s.ink(lambda d, k: stroke(d, k, pts + pts[:1], 0.0022), INKC, 0.95)
        stone(c, jewel)

    def stone(c, rad):
        rr = np.hypot(x - c[0], y - c[1])
        s.part(aa((rr - rad * 1.32) * W), "#E9D29A", 0.25, 4, 4)
        s.ink(ring_lines(c, [rad * 1.32], 0.0018), INKC, 0.95)
        s.part(aa((rr - rad) * W), RUBY)
        lit = np.exp(-(((x - c[0] + rad * 0.38) / (rad * 0.34)) ** 2 + ((y - c[1] + rad * 0.42) / (rad * 0.22)) ** 2))
        s.img += (lit * aa((rr - rad) * W) * 0.35)[..., None]
        s.part(aa((rr - rad * 0.36) * W), "#4A4B4C")
        s.ink(ring_lines(c, [rad, rad * 0.36], 0.0016), INKC, 0.95)

    # Construction geometry first, so the metal covers most of it.
    def layout(d, k):
        for a, b in ((barrel, centre), (centre, third), (third, fourth), (fourth, escape)):
            dashed(d, k, [a, b], 0.0012, (0.022, 0.007, 0.004, 0.007))
        for c, q in ((centre, 0.330), (third, 0.262), (fourth, 0.235)):
            dashed(d, k, [(c[0] - q, c[1]), (c[0] + q, c[1])], 0.0012, (0.022, 0.007, 0.004, 0.007))
            dashed(d, k, [(c[0], c[1] - q), (c[0], c[1] + q)], 0.0012, (0.022, 0.007, 0.004, 0.007))
    s.ink(layout, INKC, 0.45)
    # Barrel: a solid drum with its coiled mainspring showing.
    wheel(barrel, 76, m1, ph_b, 0, lift=6)
    rr, th = np.hypot(x - barrel[0], y - barrel[1]), np.arctan2(y - barrel[1], x - barrel[0])
    drum = 76 * m1 / 2 * 0.80
    s.part(aa((rr - drum) * W), "#B9935A")
    coil = np.abs(((rr / 0.0150 - th / (2 * np.pi)) % 1) - 0.5) * 0.0150
    s.part(aa((coil - 0.0042) * W) * aa((rr - drum * 0.97) * W) * aa((drum * 0.34 - rr) * W), "#D5D8D6")
    s.ink(np.maximum(aa((np.abs(coil - 0.0042) - 0.0007) * W) * aa((rr - drum * 0.97) * W) * aa((drum * 0.34 - rr) * W), ring_lines(barrel, [drum, drum * 0.34], 0.0026)), INKC, 0.92)
    s.part(aa((rr - drum * 0.335) * W), STEEL)
    stone(barrel, 0.030)
    # Balance sits under the fork and the escape wheel.
    fork = arbor(escape, -52, 0.158)
    bal = arbor(fork, -104, 0.134)
    X, Y = x - bal[0], y - bal[1]
    rr, th = np.hypot(X, Y), np.arctan2(Y, X)
    Rb = 0.185
    ring = np.maximum(rr - Rb, Rb * 0.865 - rr)
    bar = np.maximum(np.abs(X * math.sin(0.55) - Y * math.cos(0.55)) - 0.011 - 0.010 * smooth(0.05, 0.0, rr), rr - Rb * 0.9)
    metal = np.minimum(ring, bar)
    screws = np.full((H, W), 9.0, F32)
    for i in range(14):
        a = 0.55 + (i + 0.5) * 2 * np.pi / 14
        u, v = X * math.cos(a) + Y * math.sin(a), -X * math.sin(a) + Y * math.cos(a)
        screws = np.minimum(screws, np.maximum(np.abs(v) - 0.0078, np.maximum(Rb - 0.004 - u, u - Rb - 0.0150)))
    s.part(aa(np.minimum(metal, screws) * W), "#E4CB90", 0.30, 13, 13)
    s.ink(np.maximum(aa((np.abs(metal) - 0.0011) * W), aa((np.abs(screws) - 0.0009) * W)), INKC, 0.95)
    turns = np.abs(((rr / 0.0078 - th / (2 * np.pi)) % 1) - 0.5) * 0.0078
    s.ink(aa((turns - 0.0009) * W) * (rr < 0.112) * (rr > 0.028), "#2F4668", 0.95)
    stone(bal, 0.0165)
    wheel(centre, 80, m2, ph_c, 5, 0.3, lift=9)
    pinion(centre, 12, m1, ph_c, 0.0230)
    wheel(third, 75, m3, ph_t, 5, 0.9, lift=13)
    pinion(third, 10, m2, ph_t, 0.0155)
    wheel(fourth, 72, m4, ph_f, 4, 0.2, lift=16)
    pinion(fourth, 10, m3, ph_f, 0.0135)
    # Escape wheel: fifteen club teeth.
    Re, pts = 0.106, []
    for i in range(15):
        a = 0.10 + i * 2 * math.pi / 15
        for (f, q) in ((0.0, 0.800), (0.20, 0.985), (0.245, 1.0), (0.395, 0.955), (0.365, 0.900), (0.34, 0.780), (0.60, 0.765), (0.85, 0.770)):
            pts.append((escape[0] + Re * q * math.cos(a + f * 2 * math.pi / 15), escape[1] + Re * q * math.sin(a + f * 2 * math.pi / 15)))
    X, Y = x - escape[0], y - escape[1]
    rr, th = np.hypot(X, Y), np.arctan2(Y, X)
    sect = np.abs((th / (2 * np.pi) * 4) % 1 - 0.5) * 2 * np.pi / 4
    gap_ = np.maximum.reduce([rr - Re * 0.62, Re * 0.26 - rr, 0.0062 - (np.pi / 4 - sect) * rr])
    s.part(cover(lambda d, k: poly(d, k, pts)) * (1 - aa(gap_ * W)), STEEL, 0.32, 12, 11)
    s.ink(np.maximum(cover(lambda d, k: stroke(d, k, pts + pts[:1], 0.0022)), aa((np.abs(gap_) - 0.0010) * W)), INKC, 0.95)
    pinion(escape, 8, m4, ph_e, 0.0115)
    # Pallet fork with its two ruby pallets.
    base = math.atan2(escape[1] - fork[1], escape[0] - fork[0])
    lever = math.atan2(bal[1] - fork[1], bal[0] - fork[0])
    F = lambda a, q: (fork[0] + q * math.cos(a), fork[1] + q * math.sin(a))
    armL, armR = F(base + 0.88, 0.098), F(base - 0.88, 0.098)
    body = [spline([armL, F(base + 0.95, 0.055), fork, F(base - 0.95, 0.055), armR], 14)]
    tip_ = np.hypot(bal[0] - fork[0], bal[1] - fork[1]) - 0.022
    s.part(cover(lambda d, k: (stroke(d, k, body[0], 0.0215), stroke(d, k, [fork, F(lever, tip_)], 0.0125), disc(d, k, *fork, 0.024),
                               [stroke(d, k, [F(lever, tip_ - 0.004), F(lever + sg * 0.115, tip_ + 0.016)], 0.0085) for sg in (-1, 1)])), "#AEB3B4", 0.30, 7, 6)
    def fork_ol(d, k):
        stroke(d, k, body[0], 0.0255)
        stroke(d, k, [fork, F(lever, tip_)], 0.0165)
        disc(d, k, *fork, 0.026)
        for sg in (-1, 1):
            stroke(d, k, [F(lever, tip_ - 0.004), F(lever + sg * 0.115, tip_ + 0.016)], 0.0125)
    def fork_in(d, k):
        stroke(d, k, body[0], 0.0215)
        stroke(d, k, [fork, F(lever, tip_)], 0.0125)
        disc(d, k, *fork, 0.024)
        for sg in (-1, 1):
            stroke(d, k, [F(lever, tip_ - 0.004), F(lever + sg * 0.115, tip_ + 0.016)], 0.0085)
    s.ink(np.clip(cover(fork_ol) - cover(fork_in), 0, 1), INKC, 0.95)
    for (px, py) in (armL, armR):
        a = math.atan2(escape[1] - py, escape[0] - px)
        c, q = math.cos(a), math.sin(a)
        rect = [(px + u * c - v * q, py + u * q + v * c) for u, v in ((-0.012, -0.0062), (0.020, -0.0062), (0.024, 0.0062), (-0.012, 0.0062))]
        s.part(cover(lambda d, k: poly(d, k, rect)), RUBY)
        s.ink(lambda d, k: stroke(d, k, rect + rect[:1], 0.0018), INKC, 0.95)
    stone(fork, 0.0105)
    return finish(s.img, 1.5, rng)


def split_polygon(poly_, p, n):
    """Cuts a convex polygon [(point, edge id)...] by a line; returns both halves and the cut."""
    a, b, cut = [], [], []
    m = len(poly_)
    for i in range(m):
        (q0, e0), (q1, _) = poly_[i], poly_[(i + 1) % m]
        d0, d1 = (q0 - p) @ n, (q1 - p) @ n
        (a if d0 >= 0 else b).append((q0, e0))
        if (d0 >= 0) != (d1 >= 0):
            q = q0 + (q1 - q0) * (d0 / (d0 - d1))
            cut.append((q, e0))
            if d0 >= 0:
                a.append((q, "cut"))
                b.append((q, e0))
            else:
                b.append((q, "cut"))
                a.append((q, e0))
    return a, b, cut


def tech_map(r, rng):
    streets, on, blocks, parks = [], {}, [], []

    def area(p):
        q = np.array([v for v, _ in p])
        return 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], 1)) - np.dot(q[:, 1], np.roll(q[:, 0], 1)))

    def cut(cell, p, n, level):
        a, b, ends = split_polygon(cell, p, n)
        if len(ends) != 2 or len(a) < 3 or len(b) < 3:
            return None
        sid = len(streets)
        streets.append((ends[0][0], ends[1][0], level))
        on[sid] = [ends[0][0], ends[1][0]]
        for q, e in ends:
            if e in on:
                on[e].append(q)
        fix = lambda c: [(v, sid if e == "cut" else e) for v, e in c]
        return fix(a), fix(b)

    def grow(cell, level):
        S = area(cell)
        q = np.array([v for v, _ in cell])
        c = q.mean(0)
        dens = 0.0021 + 0.0046 * smooth(0.25, 1.0, np.hypot(c[0] - 0.55, (c[1] - 1.35) * 0.7))
        if S < dens * (0.75 + 0.6 * rng.random()):
            blocks.append(cell)
            return
        if 0.011 < S < 0.030 and rng.random() < 0.085:
            parks.append(cell)
            return
        e = np.roll(q, -1, 0) - q
        ln = np.hypot(*e.T)
        i = int(ln.argmax())
        n = e[i] / ln[i]
        ext = (q @ n)
        p = n * (ext.min() + (ext.max() - ext.min()) * (0.5 + rng.normal(0, 0.055)))
        w = rng.normal(0, 0.022)
        n = np.array([n[0] * math.cos(w) - n[1] * math.sin(w), n[0] * math.sin(w) + n[1] * math.cos(w)])
        p = p + (c - p) - n * ((c - p) @ n)
        out = cut(cell, p, n, level)
        if out is None:
            blocks.append(cell)
            return
        lv = lambda s_: 2 if s_ > 0.034 else 3
        for half in out:
            grow(half, lv(area(half)))
    x0, y0, x1, y1 = -0.25, -0.25, 1.25, 2.47
    cells = [[(np.array(v, float), None) for v in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]]
    for (px, py, ang, lv) in ((0.44, 1.10, 74, 0), (0.50, 0.62, -9, 0), (0.50, 1.62, 13, 0), (0.80, 1.2, 98, 1), (0.12, 1.2, 66, 1), (0.5, 0.18, 6, 1),
                              (0.5, 1.13, 3, 1), (0.5, 2.05, -5, 1)):
        n = np.array([-math.sin(math.radians(ang)), math.cos(math.radians(ang))])
        nxt = []
        for c in cells:
            out = cut(c, np.array([px, py]), n, lv)
            nxt += list(out) if out else [c]
        cells = nxt
    for c in cells:
        grow(c, 2)
    # Bend the plan so nothing is ruler-straight.
    k_ = [(rng.random() * 6.28, 1.4 + 2.2 * rng.random(), rng.random() * 6.28) for _ in range(5)]

    def warp(p):
        p = np.atleast_2d(np.asarray(p, float))
        q = p.copy()
        for (a, f, ph) in k_:
            q[:, 0] += 0.020 * np.sin((p[:, 0] * math.cos(a) + p[:, 1] * math.sin(a)) * f + ph)
            q[:, 1] += 0.024 * np.cos((p[:, 1] * math.cos(a) - p[:, 0] * math.sin(a)) * f + ph * 1.7)
        return q

    def path(a, b):
        t = np.linspace(0, 1, max(2, int(np.hypot(*(b - a)) / 0.02) + 2))[:, None]
        return warp(a + (b - a) * t)

    def ring(cell):
        q = [v for v, _ in cell]
        return np.vstack([path(q[i], q[(i + 1) % len(q)])[:-1] for i in range(len(q))])
    river = spline([(-0.12, 0.80), (0.10, 0.86), (0.30, 1.02), (0.42, 1.24), (0.60, 1.37), (0.82, 1.40), (0.98, 1.55), (1.15, 1.80)], 30)
    wid = 0.082 + 0.016 * np.sin(np.linspace(0, 7, len(river)))
    t = np.gradient(river, axis=0)
    nr = np.c_[-t[:, 1], t[:, 0]] / np.hypot(*t.T)[:, None]
    bankm = np.vstack([river + nr * wid[:, None] / 2, (river - nr * wid[:, None] / 2)[::-1]])
    island = spline([(0.455, 1.248), (0.505, 1.268), (0.560, 1.318), (0.545, 1.335), (0.490, 1.312), (0.452, 1.272)], 12, True)
    LAND, LOT, ROAD, CASE, WATER, PARK = "#E9E6DF", "#DEDAD1", "#FBFAF7", "#CFCAC0", "#B9CBD3", "#CBD6BE"
    s = Draft(solid(LAND))
    # Building lots inside each block.
    lots = []

    def shrink(q, f, inset):
        c = q.mean(0)
        d_ = np.hypot(*(q - c).T)[:, None]
        return c + (q - c) * np.clip(1 - inset / np.maximum(d_, 1e-6), 0.1, 1) * f
    for b in blocks:
        stack = [([(v, None) for v, _ in b], 0)]
        while stack:
            c, dp = stack.pop()
            q = np.array([v for v, _ in c])
            if area(c) < 0.00055 or dp > 5:
                if rng.random() < 0.86:
                    lots.append(shrink(warp(q), 1.0, 0.0050))
                continue
            e = np.roll(q, -1, 0) - q
            ln = np.hypot(*e.T)
            n = e[ln.argmax()] / ln.max()
            ext = q @ n
            p = n * (ext.min() + (ext.max() - ext.min()) * (0.5 + rng.normal(0, 0.09)))
            a, b2, ends = split_polygon(c, p, n)
            stack += [(h, dp + 1) for h in (a, b2) if len(h) >= 3]
    s.ink(lambda d, k: [poly(d, k, q) for q in lots], LOT)
    s.ink(lambda d, k: [poly(d, k, ring(c)) for c in parks], PARK)
    trees = Image.new("L", (W, H), 0)
    dt = ImageDraw.Draw(trees)
    for c in parks:
        q = np.array([v for v, _ in c])
        for _ in range(int(area(c) * 2600)):
            w_ = rng.dirichlet(np.ones(len(q)))
            px, py = warp(q.mean(0) + (w_ @ q - q.mean(0)) * 1.25)[0] * W
            rr = 3 + 5 * rng.random()
            dt.ellipse([px - rr, py - rr, px + rr, py + rr], fill=255)
    parkm = cover(lambda d, k: [poly(d, k, ring(c)) for c in parks])
    s.ink(np.asarray(trees, F32) / 255 * parkm, "#B4C5A4", 0.8)
    widths = {0: 0.0165, 1: 0.0125, 2: 0.0078, 3: 0.0052}
    lines = {lv: [path(a, b) for a, b, l_ in streets if l_ == lv] for lv in range(4)}
    for lv in (3, 2):
        s.ink(lambda d, k: [stroke(d, k, q, widths[lv]) for q in lines[lv]], ROAD)
    water = np.clip(cover(lambda d, k: poly(d, k, bankm)) - cover(lambda d, k: poly(d, k, island)), 0, 1)
    halo = np.clip(ndimage.gaussian_filter(water, 3.0) * 1.8, 0, 1) * (1 - water)
    s.ink(halo, "#D9D3C4", 0.9)
    s.ink(water, WATER)
    depthm = np.clip(ndimage.gaussian_filter(water, 16) * 1.5 - 0.62, 0, 1) * water
    s.ink(depthm, "#A5BBC6", 0.55)
    s.ink(cover(lambda d, k: poly(d, k, shrink(island, 1, 0.006))), PARK)
    for lv in (1, 0):
        s.ink(lambda d, k: [stroke(d, k, q, widths[lv] + 0.0034) for q in lines[lv]], CASE)
    for lv in (1, 0):
        s.ink(lambda d, k: [stroke(d, k, q, widths[lv]) for q in lines[lv]], ROAD if lv else "#F6E9C8")
    # Railway: one long curve with sleepers.
    rail = spline([(1.10, 0.30), (0.86, 0.52), (0.72, 0.86), (0.70, 1.20), (0.70, 1.55), (0.60, 1.90), (0.30, 2.30)], 40)
    s.ink(lambda d, k: stroke(d, k, rail, 0.0030), "#8E8A84", 0.9)
    s.ink(lambda d, k: dashed(d, k, rail, 0.0095, (0.0022, 0.0125)), "#8E8A84", 0.9)
    # Route: shortest drive on the street graph; only main roads have bridges.
    graph = {}
    key = lambda p: (round(float(p[0]), 5), round(float(p[1]), 5))
    wet = lambda p: water[int(np.clip(p[1] * W, 0, H - 1)), int(np.clip(p[0] * W, 0, W - 1))] > 0.3
    for sid, pts in on.items():
        a, b, lv = streets[sid]
        pts = sorted(pts, key=lambda p: (p - a) @ (b - a))
        for p, q in zip(pts[:-1], pts[1:]):
            ln = float(np.hypot(*(q - p)))
            if ln < 1e-7 or (lv > 1 and any(wet(v) for v in path(p, q))):
                continue
            c = ln * {0: 0.92, 1: 0.95, 2: 1.05, 3: 1.18}[lv]
            graph.setdefault(key(p), []).append((key(q), c))
            graph.setdefault(key(q), []).append((key(p), c))
    nearest = lambda X, Y: min(graph, key=lambda n: (warp(n)[0][0] - X) ** 2 + (warp(n)[0][1] - Y) ** 2)
    src, dst = nearest(0.17, 1.90), nearest(0.80, 0.80)
    dist, prev, heap = {src: 0.0}, {}, [(0.0, src)]
    while heap:
        d0, n = heapq.heappop(heap)
        if n == dst:
            break
        if d0 > dist[n]:
            continue
        for m, c in graph[n]:
            if d0 + c < dist.get(m, 9e9):
                dist[m], prev[m] = d0 + c, n
                heapq.heappush(heap, (d0 + c, m))
    walk = [dst]
    while walk[-1] != src:
        walk.append(prev[walk[-1]])
    route = np.vstack([path(np.array(a), np.array(b)) for a, b in zip(walk[:-1], walk[1:])])
    rm = cover(lambda d, k: stroke(d, k, route, 0.0120))
    s.img *= (1 - 0.20 * ndimage.gaussian_filter(shift(rm, 2, 4), 5))[..., None]
    s.ink(lambda d, k: stroke(d, k, route, 0.0168), "#FFFFFF")
    s.ink(rm, RED)
    a, b = route[-1], route[0]
    s.ink(lambda d, k: disc(d, k, *a, 0.0190), "#FFFFFF")
    s.ink(lambda d, k: disc(d, k, *a, 0.0150), INK)
    s.ink(lambda d, k: disc(d, k, *a, 0.0062), "#FFFFFF")
    pin = [(b[0] + 0.030 * math.cos(t_), b[1] - 0.066 + 0.030 * math.sin(t_)) for t_ in np.linspace(math.radians(155), math.radians(385), 60)] + [(b[0], b[1])]
    pm = cover(lambda d, k: poly(d, k, pin))
    s.img *= (1 - 0.30 * ndimage.gaussian_filter(shift(pm, 10, 6), 8))[..., None]
    s.ink(cover(lambda d, k: (poly(d, k, pin), stroke(d, k, pin + pin[:1], 0.0055))), "#FFFFFF")
    s.ink(pm, RED)
    s.ink(lambda d, k: disc(d, k, b[0], b[1] - 0.066, 0.0110), "#FFFFFF")
    img = s.img * (1 + 0.010 * noise_px(rng, 500, 4))[..., None]
    img *= lamp(0.5, 1.2, 2.2, 0.90, 1.0)[..., None]
    return finish(img, 1.3, rng)


def tech_circuit(r, rng):
    """A board whose copper really connects: every net is found by A* on a 12 px grid, then poured around."""
    G, cols, rows = 12, W // 12, H // 12 + 1
    owner = np.zeros((rows, cols), int)      # net id, 0 free, -1 keep-out
    pads, bodies, vias, nets = [], [], [], []

    def block(x0, y0, x1, y1, v=-1):
        owner[max(y0, 0):y1 + 1, max(x0, 0):x1 + 1] = v

    def quad(cx, cy, n, half):
        """Square chip with n pins a side; returns pin cells by side."""
        block(cx - half, cy - half, cx + half, cy + half)
        sides = {k: [] for k in "NESW"}
        for i in range(n):
            o = -(n - 1) + 2 * i
            for k, (px, py) in {"N": (cx + o, cy - half - 2), "S": (cx + o, cy + half + 2), "W": (cx - half - 2, cy + o), "E": (cx + half + 2, cy + o)}.items():
                sides[k].append((px, py))
                pads.append((px, py, k))
                inner = {"N": (0, 1), "S": (0, -1), "W": (1, 0), "E": (-1, 0)}[k]
                owner[py + inner[1], px + inner[0]] = -1
        return sides
    big = quad(66, 178, 19, 21)
    mem1, mem2 = quad(24, 122, 8, 9), quad(98, 118, 8, 9)
    small = quad(22, 232, 6, 7)
    pwr = quad(100, 236, 5, 6)
    bodies += [(66, 178, 21, "main"), (24, 122, 9, "mem"), (98, 118, 9, "mem"), (22, 232, 7, "ic"), (100, 236, 6, "ic")]
    parts = []

    def two(px, py, vert=False, red=False):
        a, b = ((px, py - 1), (px, py + 2)) if vert else ((px - 1, py), (px + 2, py))
        parts.append((a, b, vert, red))
        return a, b
    row_top = [two(10 + 8 * i, 78 + (i % 3) * 6, True) for i in range(15)]
    row_mid = [two(48 + 7 * i, 137 + 5 * (i % 2), True) for i in range(5)]
    led = two(112, 164, True, True)
    left = [two(12, 152 + 9 * i, False) for i in range(6)]
    low = [two(48 + 8 * i, 216 + 5 * (i % 2), True) for i in range(5)]
    right = [two(110, 180 + 9 * i, False) for i in range(4)]
    edge = [(5 + 4 * i, rows - 3) for i in range(28)]
    top = [(4 + 4 * i, 0) for i in range(29)]

    keep = {(i, j) for i in range(cols) for j in range(rows)}

    def want(a, b):
        if a in keep and b in keep:
            nets.append((a, b))
    for i in range(8):
        want(big["N"][i], mem1["S"][7 - i])
    for i in range(8):
        want(big["N"][18 - i], mem2["S"][i])
    for i in range(8):
        want(mem1["N"][i], row_top[i][1])
        want(mem2["N"][7 - i], row_top[14 - i][1])
    for i in range(15):
        want(row_top[i][0], top[2 * i])
    for i in range(3):
        want(big["N"][8 + i], row_mid[1 + i][1])
        want(row_mid[1 + i][0], top[[14, 16, 18][i]])
    for i in range(6):
        want(big["W"][2 + 3 * i], left[i][1])
        want(small["N"][i], big["S"][i])
    want(big["E"][1], led[1])
    want(led[0], mem2["E"][6])
    for i in range(4):
        want(big["E"][5 + 3 * i], right[i][0])
        want(big["S"][18 - i], pwr["N"][i])
    for i in range(5):
        want(big["S"][7 + i], low[i][0])
        want(low[i][1], edge[11 + 2 * i])
        want(pwr["S"][i], edge[22 + i])
    for i in range(6):
        want(small["S"][i], edge[1 + i])
        want(small["E"][i], edge[9] if i == 5 else (34 + 2 * i, 250 - 4 * i))
    for i in range(8):
        want(mem1["E"][i], (44 + 2 * i, 104 - 3 * i))
        want(mem2["W"][i], (86 - 2 * i, 96 - 2 * i))
        want(mem1["W"][i], (4 + (i % 2) * 3, 100 + 5 * i))
    for i in range(5):
        want(pwr["W"][i], (80 - 3 * i, 230 + 5 * i))
        want(pwr["E"][i], (112 + (i % 2) * 3, 224 + 5 * i))
    fixed = {}
    for n, (a, b) in enumerate(nets, 1):
        for q in (a, b):
            fixed[q] = n
    steps = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]

    pins = np.zeros((rows, cols), int)
    for (px, py), n in fixed.items():
        pins[py, px] = n

    def open_cells(n):
        """Cells net n may use: not reserved, and no neighbour belongs to somebody else."""
        other = ((owner > 0) & (owner != n)) | ((pins > 0) & (pins != n))
        return (~ndimage.binary_dilation(other, np.ones((3, 3))) & (owner != -1)).tolist()

    def route(n, a, b):
        ok = open_cells(n)
        h = lambda p: (abs(p[0] - b[0]) + abs(p[1] - b[1])) - 0.586 * min(abs(p[0] - b[0]), abs(p[1] - b[1]))
        heap, best, prev = [(h(a), 0.0, a, None)], {(a, None): 0.0}, {}
        while heap:
            _, g, p, d = heapq.heappop(heap)
            if g > best.get((p, d), 9e9):
                continue
            if p == b:
                out = [p]
                key_ = (p, d)
                while key_ in prev:
                    key_ = prev[key_]
                    out.append(key_[0])
                return out[::-1]
            if g > 420:
                return None
            for i, (dx, dy) in enumerate(steps):
                if d is not None:
                    turn = min((i - d) % 8, (d - i) % 8)
                    if turn > 1:
                        continue
                else:
                    turn = 0
                q = (p[0] + dx, p[1] + dy)
                if q != b and not (0 <= q[0] < cols and 0 <= q[1] < rows and ok[q[1]][q[0]]):
                    continue
                g2 = g + (1.4142 if dx and dy else 1.0) + 0.9 * turn
                if g2 < best.get((q, i), 9e9):
                    best[(q, i)], prev[(q, i)] = g2, (p, d)
                    heapq.heappush(heap, (g2 + h(q), g2, q, i))
        return None
    order = sorted(range(1, len(nets) + 1), key=lambda n: math.hypot(nets[n - 1][0][0] - nets[n - 1][1][0], nets[n - 1][0][1] - nets[n - 1][1][1]))
    paths = []
    padset = {(p[0], p[1]) for p in pads} | {q for a, b, *_ in parts for q in (a, b)}
    for n in order:
        a, b = nets[n - 1]
        way = route(n, a, b)
        if way is None:
            continue
        for (cx, cy) in way:
            owner[cy, cx] = n
        paths.append(way)
        for q in (a, b):
            if q not in padset and 0 < q[1] < rows - 3:
                vias.append(q)
    pt = lambda c: ((c[0] + 0.5) * G / W, (c[1] + 0.5) * G / W)

    def bend(way):
        """Straightens the staircase into runs so mitres are drawn as clean 45s."""
        out = [way[0]]
        for i in range(1, len(way) - 1):
            if (way[i][0] - way[i - 1][0], way[i][1] - way[i - 1][1]) != (way[i + 1][0] - way[i][0], way[i + 1][1] - way[i][1]):
                out.append(way[i])
        return [pt(c) for c in out + [way[-1]]]
    runs = [bend(w) for w in paths if len(w) > 1]
    y, x = grid()

    def rects(d, k, items, grow=0.0):
        for (cx, cy, hw, hh, rad) in items:
            px, py = pt((cx, cy))
            rrect(d, k, px - hw - grow, py - hh - grow, px + hw + grow, py + hh + grow, rad)
    lead = 0.0036
    padr = [(px, py, lead if s_ in "NS" else 0.0125, 0.0125 if s_ in "NS" else lead, 0.0012) for px, py, s_ in pads]
    partr = [(q[0], q[1], 0.0088 if v else 0.0062, 0.0062 if v else 0.0088, 0.0014) for a, b, v, _ in parts for q in (a, b)]
    trace = cover(lambda d, k: ([stroke(d, k, q, 0.0056) for q in runs], [disc(d, k, *pt(v), 0.0072) for v in vias]))
    pads_ = cover(lambda d, k: (rects(d, k, padr), rects(d, k, partr)))
    gap_ = cover(lambda d, k: ([stroke(d, k, q, 0.0126) for q in runs], [disc(d, k, *pt(v), 0.0112) for v in vias],
                               rects(d, k, padr, 0.0032), rects(d, k, partr, 0.0036)))
    # Copper is everything that is not a gap: traces inside their moats, pour outside.
    copper = np.clip(1 - gap_ + trace, 0, 1)
    weave = np.sin(x * W * 2 * np.pi / 9) * np.sin(y * W * 2 * np.pi / 9)
    grit = ndimage.gaussian_filter(rng.normal(0, 1, (H, W)), 1.0)
    grit = (grit / grit.std()).astype(F32)
    fr4 = lin("#0A1613").astype(F32) * (1 + 0.10 * weave + 0.05 * grit)[..., None]
    mask_ = lin("#123129").astype(F32) * (1 + 0.035 * grit)[..., None]
    img = mix(fr4, mask_, copper)
    img = mix(img, lin("#1A4437").astype(F32) * (1 + 0.035 * grit)[..., None], trace)
    relief = ndimage.gaussian_filter(copper, 1.1)
    img *= (1 + 1.5 * np.clip(shift(relief, -2, -2) - shift(relief, 2, 2), -0.6, 0.9) * -1 * -1 * 0.55)[..., None]
    # Stitching vias in the open pour.
    far = ndimage.distance_transform_edt(gap_[::4, ::4] < 0.5) * 4
    st = [(cx, cy) for cy in range(3, rows - 3, 7) for cx in range(3 + (cy // 7 % 2) * 3, cols - 2, 7)
          if owner[cy, cx] == 0 and far[min(int((cy + 0.5) * G) // 4, far.shape[0] - 1), min(int((cx + 0.5) * G) // 4, far.shape[1] - 1)] > 16]
    gold = lin("#C99A45").astype(F32)
    hole = cover(lambda d, k: [disc(d, k, *pt(v), 0.0048) for v in st + vias])
    core = cover(lambda d, k: [disc(d, k, *pt(v), 0.0024) for v in st + vias])
    img = mix(img, gold * 0.42, hole * 0.85)
    img = mix(img, lin("#050807").astype(F32), core)
    # Pads: gold flash under solder.
    sheen = 0.75 + 0.25 * np.sin((x + y) * 24)
    img = mix(img, gold * (0.62 * sheen * (1 + 0.05 * grit))[..., None], pads_)
    s = Draft(img)
    fing = cover(lambda d, k: [rrect(d, k, pt(c)[0] - 0.0095, A - 0.046, pt(c)[0] + 0.0095, A + 0.05, 0.003) for c in edge])
    s.part(fing, "#B98B3C", 0.25, 3, 3)
    # Silkscreen.
    silk = "#D9DDD2"

    def legend(d, k):
        for (cx, cy, hf, kind) in bodies:
            px, py = pt((cx, cy))
            q = (hf + 4.6) * G / W
            for sx in (-1, 1):
                for sy in (-1, 1):
                    stroke(d, k, [(px + sx * q, py + sy * (q - 0.022)), (px + sx * q, py + sy * q), (px + sx * (q - 0.022), py + sy * q)], 0.0020, 255, False)
            poly(d, k, [(px - q - 0.012, py - q - 0.012), (px - q + 0.002, py - q - 0.012), (px - q - 0.012, py - q + 0.002)])
        for i, (a, b, v, red) in enumerate(parts):
            (ax, ay), (bx, by) = pt(a), pt(b)
            e = 0.0118
            if v:
                for sg in (-1, 1):
                    stroke(d, k, [(ax + sg * e, ay - 0.002), (ax + sg * e, by + 0.002)], 0.0014, 255, False)
            else:
                for sg in (-1, 1):
                    stroke(d, k, [(ax - 0.002, ay + sg * e), (bx + 0.002, ay + sg * e)], 0.0014, 255, False)
    s.ink(legend, silk, 0.55)
    # Passives.
    for (a, b, v, red) in parts:
        (ax, ay), (bx, by) = pt(a), pt(b)
        cx, cy = (ax + bx) / 2, (ay + by) / 2
        hw, hh = (0.0070, 0.0150) if v else (0.0150, 0.0070)
        m = cover_box(lambda d, k: rrect(d, k, cx - hw, cy - hh, cx + hw, cy + hh, 0.0012), cx, cy, 0.03)
        cap_ = np.abs((y - cy) if v else (x - cx)) > 0.0098
        s.part(m, "#8E9290", 0.40, 4, 4)
        s.ink(m * (~cap_), "#C61F17" if red else ("#6A4A33" if (a[0] + a[1]) % 3 else "#1A1B1D"))
        if red:
            halo = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 0.052 ** 2)
            s.img += (halo * 0.42)[..., None] * lin("#FF2A1C").astype(F32)
            s.img += (m * (~cap_) * 0.8)[..., None] * lin("#FF5A48").astype(F32)
    # Packages: leads first, then the moulded body with its shadow.
    for (cx, cy, hf, kind) in bodies:
        px, py = pt((cx, cy))
        q = (hf + 0.2) * G / W
        legs = []
        for (ex, ey, s_) in pads:
            if abs(ex - cx) <= hf + 3 and abs(ey - cy) <= hf + 3:
                lx, ly = pt((ex, ey))
                ox_, oy_ = {"N": (0, 1), "S": (0, -1), "W": (1, 0), "E": (-1, 0)}[s_]
                legs.append([(lx - ox_ * 0.004, ly - oy_ * 0.004), (lx + ox_ * 0.026, ly + oy_ * 0.026)])
        s.part(cover(lambda d, k: [stroke(d, k, g_, 0.0046, 255, False) for g_ in legs]), "#A9AEAD", 0.35, 3, 3)
        d_ = np.maximum(np.abs(x - px), np.abs(y - py)) - q
        body = aa(d_ * W)
        s.part(body, "#17181A", 0.62, 16, 13)
        lit = np.where(np.abs(x - px) > np.abs(y - py), -np.sign(x - px) * 0.6, -np.sign(y - py))
        s.img *= (1 + body * 0.06 * grit)[..., None]
        s.img += (body * np.exp(-((d_ * W + 7) / 5.0) ** 2) * (0.012 + 0.030 * lit))[..., None]
        s.img += (body * smooth(0, 1, 1 - np.abs((x - px) + (y - py) * 0.8 + q * 0.6) / (q * 1.1)) * 0.012)[..., None]
        dim = np.hypot(x - px + q * 0.80, y - py + q * 0.80)
        s.ink(aa((dim - q * 0.055) * W), "#0B0B0C", 0.9)
        im = Image.new("L", (W, H), 0)
        c = (px * W, py * W)
        if kind == "main":
            label(im, (c[0], c[1] - 34), "DOTX", 92, "Anton-Regular.ttf")
            label(im, (c[0], c[1] + 48), "WX 1440 / 60 HZ", 25)
            label(im, (c[0], c[1] + 88), "ENGINEERING SAMPLE", 19)
        else:
            label(im, (c[0], c[1]), {"mem": "8 GB", "ic": "X9"}[kind], 26)
        s.ink(np.asarray(im, F32) / 255, "#8D9092", 0.80)
    img = s.img * (0.62 + 0.55 * glow_at(0.42, 1.50, 1.05))[..., None]
    img += (smooth(0, 1, 1 - np.abs(x * 0.9 + y * 0.5 - 1.02) / 0.42) * 0.006 * (0.4 + copper))[..., None]
    return finish(img, 1.4, rng)


def cover_box(draw, cx, cy, half, ss=4):
    """`cover` for something small: rasterises only a window around it."""
    x0, y0 = max(int((cx - half) * W), 0), max(int((cy - half) * W), 0)
    x1, y1 = min(int((cx + half) * W) + 1, W), min(int((cy + half) * W) + 1, H)
    im = Image.new("L", ((x1 - x0) * ss, (y1 - y0) * ss), 0)
    d = ImageDraw.Draw(im)

    class Off:
        """Shifts pixel coordinates into the window."""
        def __getattr__(self, name):
            f = getattr(d, name)

            def call(xy, *a, **kw):
                flat = [(px - x0 * ss, py - y0 * ss) for px, py in (xy if isinstance(xy[0], tuple) else zip(xy[0::2], xy[1::2]))]
                return f(flat, *a, **kw)
            return call
    draw(Off(), W * ss)
    out = np.zeros((H, W), F32)
    out[y0:y1, x0:x1] = np.asarray(im.reduce(ss), F32) / 255
    return out


def tech_exploded(r, rng):
    """A phone that never existed, taken apart along its vertical axis in dimetric projection."""
    PAPER, LINE, SOFT = "#17191C", "#E9E6DE", "#8D9096"
    ss = 3
    im = Image.new("RGB", (W * ss, H * ss), PAPER)
    d = ImageDraw.Draw(im)
    K = W * ss
    mm = 0.00452
    ca, sa = math.cos(math.radians(27)), math.sin(math.radians(27)) * 0.98
    LX, LY = 74.0, 156.0
    cx0 = 0.5 - ((LX - LY) / 2 * ca) * mm

    def P(a, b, z):
        """a across, b along, z up; millimetres on the sheet that sits at height z."""
        return (cx0 + (a - b) * ca * mm) * K, (0.0 + ((a + b) * sa - z) * mm) * K

    def rr_path(x0, y0, x1, y1, rad, n=14):
        out = []
        for (cx, cy, a0) in ((x1 - rad, y0 + rad, -90), (x1 - rad, y1 - rad, 0), (x0 + rad, y1 - rad, 90), (x0 + rad, y0 + rad, 180)):
            for t in np.linspace(math.radians(a0), math.radians(a0 + 90), n):
                out.append((cx + rad * math.cos(t), cy + rad * math.sin(t)))
        return out

    def circ(cx, cy, rad, n=56):
        return [(cx + rad * math.cos(t), cy + rad * math.sin(t)) for t in np.linspace(0, 2 * math.pi, n, endpoint=False)]
    lw = lambda v: max(1, int(round(v * ss)))

    def loop(pts, z, width, color, fill=None):
        q = [P(a, b, z) for a, b in pts]
        if fill is not None:
            d.polygon(q, fill=fill)
        if width:
            d.line(q + q[:2], fill=color, width=lw(width), joint="curve")

    def hull(q):
        q = sorted(set(q))
        def half(it):
            o = []
            for p in it:
                while len(o) > 1 and (o[-1][0] - o[-2][0]) * (p[1] - o[-2][1]) - (o[-1][1] - o[-2][1]) * (p[0] - o[-2][0]) <= 0:
                    o.pop()
                o.append(p)
            return o[:-1]
        return half(q) + half(q[::-1])

    def slab(pts, z, t, color="#1F2226", line=LINE, w=3.4, side="#14161A", top_w=None):
        """Convex plate of thickness t whose top face is at z."""
        q = hull([P(a, b, z) for a, b in pts] + [P(a, b, z - t) for a, b in pts])
        d.polygon(q, fill=side)
        d.line(q + q[:2], fill=line, width=lw(w), joint="curve")
        loop(pts, z, top_w or w * 0.72, line, color)

    def cyl(cx, cy, rad, z, t, color="#1F2226", line=LINE, w=2.0):
        slab(circ(cx, cy, rad), z, t, color, line, w)

    def seg(a, b, w=1.6, color=SOFT):
        d.line([P(*a), P(*b)], fill=color, width=lw(w))
    body = rr_path(0, 0, LX, LY, 11)
    # Sheet heights, bottom to top. The page y of a sheet is -z, so all heights are negative.
    z6, z5, z4, z3, z2, z1 = -374, -318, -254, -196, -146, -106
    axis_pts = [(5, 5), (LX - 5, 5), (LX - 5, LY - 5), (5, LY - 5)]

    def axes(za, zb):
        for (a, b) in axis_pts:
            z = za
            while z < zb:
                d.line([P(a, b, z), P(a, b, min(z + 3.0, zb))], fill="#6C7077", width=lw(1.5))
                z += 5.0
    # 6. Back shell with camera island.
    slab(body, z6, 5.5, "#1E2125", w=4.0)
    loop(rr_path(2.2, 2.2, LX - 2.2, LY - 2.2, 9), z6, 1.4, SOFT, "#1A1C20")
    loop(rr_path(6, 8, 22, 50, 8), z6, 2.4, LINE, "#212429")
    for (a, b, q) in ((14, 17, 6.2), (14, 32, 4.4)):
        loop(circ(a, b, q), z6, 2.0, LINE, "#101113")
        loop(circ(a, b, q * 0.62), z6, 1.3, SOFT)
    loop(circ(14, 43, 2.0), z6, 1.4, LINE, "#101113")
    axes(z6, z5 - 1.5)
    # 5. Charging coil on its carrier.
    slab(rr_path(8, 48, LX - 8, 138, 6), z5, 1.2, "#1C1F23", w=2.8)
    for i in range(13):
        loop(circ(LX / 2, 92, 25.5 - i * 1.15), z5, 1.3, "#C98F57")
    loop(circ(LX / 2, 92, 9.0), z5, 1.6, SOFT, "#17191C")
    for sx in (-1.6, 1.6):
        seg((LX / 2 + sx, 117.2, z5), (LX / 2 + sx, 136, z5), 1.8, "#C98F57")
    loop(rr_path(LX / 2 - 5, 132, LX / 2 + 5, 137, 1), z5, 1.6, LINE, "#24272C")
    axes(z5, z4 - 7)
    # 4. Board, battery, cameras, speaker: the busy layer.
    slab(rr_path(5, 5, LX - 5, LY - 5, 8), z4 - 6.0, 0.8, "#191B1F", SOFT, 1.8)
    slab(rr_path(6.5, 6.5, LX - 6.5, 45, 3), z4 - 3.2, 1.2, "#20332C", w=2.4)
    for (a0, b0, a1, b1, t, col) in ((38, 10, 54, 25, 1.4, "#2A2D31"), (56, 12, 65, 22, 1.2, "#2A2D31"), (38, 28, 48, 41, 1.2, "#2A2D31"), (51, 27, 65, 41, 1.6, "#33373C")):
        slab(rr_path(a0, b0, a1, b1, 0.8), z4 - 3.2 + t, t, col, w=1.7)
    loop(rr_path(40, 12, 52, 23, 0.6), z4 - 1.8, 1.0, SOFT)
    for i in range(7):
        a = 40 + 1.9 * i
        seg((a, 25.6, z4 - 3.1), (a, 27.4, z4 - 3.1), 1.1)
    slab(rr_path(24, 11, 35, 40, 0.8), z4 - 1.8, 1.4, "#33373C", w=1.7)
    for (a, b, q) in ((14, 17, 5.4), (14, 32, 3.8)):
        slab(rr_path(a - q - 1.4, b - q - 1.4, a + q + 1.4, b + q + 1.4, 1.6), z4 + 0.4, 4.2, "#262A2F", w=1.9)
        cyl(a, b, q, z4 + 2.0, 1.6, "#0F1012", LINE, 1.7)
        loop(circ(a, b, q * 0.56), z4 + 2.0, 1.2, SOFT)
    slab(rr_path(8, 49, 47, 128, 2.4), z4, 5.0, "#C8231B", "#F3EEE4", 2.8, "#8E1712")
    loop(rr_path(11, 52, 44, 125, 1.6), z4, 1.2, "#EE8279")
    # Battery legend, sheared into the plane of the sheet.
    word = Image.new("L", (900, 200), 0)
    ImageDraw.Draw(word).text((450, 100), "4 500 mAh", font=font("ArchivoBlack-Regular.ttf", 130), fill=255, anchor="mm")
    p0, pa, pb = np.array(P(33.5, 114, z4)), np.array(P(33.5, 114 - 52, z4)), np.array(P(33.5 + 11.5, 114, z4))
    M = np.c_[(pa - p0) / 900, (pb - p0) / 200]
    inv = np.linalg.inv(M)
    off = -inv @ p0
    lay = word.transform(im.size, Image.AFFINE, (inv[0, 0], inv[0, 1], off[0], inv[1, 0], inv[1, 1], off[1]), Image.BICUBIC)
    im.paste("#F6E9E2", (0, 0), lay)
    slab(rr_path(50, 49, LX - 7, 104, 1.6), z4 - 2.0, 2.4, "#23262B", w=2.0)
    for i in range(6):
        seg((52.5, 54 + i * 8.6, z4 - 2.0), (LX - 9.5, 54 + i * 8.6, z4 - 2.0), 1.1)
    slab(rr_path(50, 107, LX - 7, 128, 1.6), z4 - 1.6, 2.8, "#23262B", w=2.0)
    loop(circ(58.5, 117.5, 6.5), z4 - 1.6, 1.4, SOFT)
    slab(rr_path(8, 132, LX - 8, 149, 2.0), z4 - 2.4, 1.8, "#20332C", w=2.0)
    slab(rr_path(LX / 2 - 5.5, 141, LX / 2 + 5.5, 151, 1.4), z4 - 0.8, 2.6, "#33373C", w=1.7)
    axes(z4 + 0.5, z3 - 8)
    # 3. Frame: outer band with a window through it.
    slab(body, z3, 7.4, "#23262B", w=4.0, side="#1B1D21")
    loop(rr_path(2.6, 2.6, LX - 2.6, LY - 2.6, 8.6), z3, 1.8, LINE, "#1C1F23")
    loop(rr_path(8, 47, LX - 8, 130, 3), z3, 2.0, LINE, PAPER)
    seg((8, 47 + 3, z3), (8, 130 - 3, z3), 2.0, LINE)
    loop(rr_path(7, 9, 21, 42, 6), z3, 1.8, LINE, PAPER)
    for (a, b) in ((6, 44), (LX - 6, 44), (6, 134), (LX - 6, 134), (38, 12), (LX - 10, 12)):
        loop(circ(a, b, 1.3), z3, 1.2, LINE, "#101113")
    for b in (24, 130):
        for a in (LX,):
            d.line([P(a, b, z3), P(a, b, z3 - 7.4)], fill=SOFT, width=lw(1.6))
            d.line([P(a, b + 1.6, z3), P(a, b + 1.6, z3 - 7.4)], fill=SOFT, width=lw(1.6))
    for (b0, b1) in ((38, 52), (56, 76)):
        q = [P(LX, b0, z3 - 2.6), P(LX, b1, z3 - 2.6), P(LX, b1, z3 - 4.8), P(LX, b0, z3 - 4.8)]
        d.line(q + q[:1], fill=LINE, width=lw(1.8), joint="curve")
    axes(z3, z2 - 1.8)
    # 2. Display panel with its flex tail.
    q = [P(27, LY - 4, z2 - 1.4), P(47, LY - 4, z2 - 1.4), P(47, LY + 4, z2 - 7), P(27, LY + 4, z2 - 7)]
    d.polygon(q, fill="#5A3F28")
    d.line(q + q[:1], fill="#C98F57", width=lw(1.6))
    slab(rr_path(2, 2, LX - 2, LY - 2, 9.5), z2, 1.4, "#111215", w=3.2)
    loop(rr_path(4, 4, LX - 4, LY - 4, 8), z2, 1.2, SOFT)
    # The DotX grid, lit across one corner.
    for i in range(22):
        for j in range(47):
            a, b = 7.6 + i * 2.8, 8.4 + j * 3.03
            v = math.exp(-((i - 13) ** 2 / 34 + (j - 30) ** 2 / 90))
            if v < 0.06:
                v = 0.06
            q0 = P(a, b, z2)
            rx, ry = (0.35 + 0.75 * v) * mm * K * 1.0, (0.35 + 0.75 * v) * mm * K * 0.52
            g = int(52 + 190 * v)
            d.ellipse([q0[0] - rx, q0[1] - ry, q0[0] + rx, q0[1] + ry], fill=(g, g, int(g * 0.97)))
    axes(z2, z1 - 1.2)
    base = to_linear(im.reduce(ss))
    # 1. Cover glass is transparent: drawn over everything at part strength.
    q = Image.new("L", (W * ss, H * ss), 0)
    dq = ImageDraw.Draw(q)
    top_ = [P(a, b, z1) for a, b in body]
    dq.polygon(top_, fill=255)
    glass = np.asarray(q.reduce(ss), F32) / 255
    y, x = grid()
    img = base
    img = over(img, "#9FB3C0", glass * (0.055 + 0.10 * smooth(0, 1, 1 - np.abs(x * 0.5 + y - 0.93) / 0.055) + 0.06 * smooth(0, 1, 1 - np.abs(x * 0.5 + y - 1.05) / 0.02)))
    q = Image.new("L", (W * ss, H * ss), 0)
    d = ImageDraw.Draw(q)
    hl = hull(top_ + [P(a, b, z1 - 1.4) for a, b in body])
    d.line(hl + hl[:2], fill=255, width=lw(3.8), joint="curve")
    d.line(top_ + top_[:2], fill=200, width=lw(2.0), joint="curve")
    c_ = [P(a, b, z1) for a, b in circ(LX / 2, 8, 2.1)]
    d.line(c_ + c_[:2], fill=230, width=lw(1.8), joint="curve")
    # Numbered callouts down the left side; words would only fight the line work.
    items = [(z1, "1"), (z2, "2"), (z3, "3"), (z4 - 6, "4"), (z5, "5"), (z6, "6")]
    img = over(img, LINE, np.asarray(q.reduce(ss), F32) / 255 * 0.95)
    q = Image.new("L", (W * ss, H * ss), 0)
    d = ImageDraw.Draw(q)
    for z, n in items:
        ex, ey = P({z5: 8, z4 - 6: 5}.get(z, 0), {z5: 132, z4 - 6: LY - 14}.get(z, LY - 11), z)
        lx, ly = 0.070 * K, ey + 0.090 * K
        d.line([(ex, ey), (lx, ly - 0.0185 * K)], fill=150, width=lw(1.5))
        d.ellipse([ex - 4 * ss, ey - 4 * ss, ex + 4 * ss, ey + 4 * ss], fill=230)
        d.ellipse([lx - 0.0185 * K, ly - 0.0185 * K, lx + 0.0185 * K, ly + 0.0185 * K], fill=0, outline=230, width=lw(1.8))
        write(d, K, lx / K, ly / K, n, 0.0185, anchor="mm")
    img = over(img, LINE, np.asarray(q.reduce(ss), F32) / 255 * 0.88)
    grit = ndimage.gaussian_filter(rng.normal(0, 1, (H, W)), 1.0)
    img *= (1 + 0.03 * grit / grit.std())[..., None]
    return finish(img * lamp(0.5, 1.3, 1.6, 0.82, 1.06)[..., None], 1.4, rng)


def style_tech(r, rng):
    return globals()["tech_" + r.p["kind"]](r, rng)


STYLES["tech"] = style_tech
CATEGORIES.append({"id": "tech", "label": "Blueprint",
                   "keywords": ["blueprint", "technical", "engineering", "schematic", "drawing", "tech", "diagram"]})
RECIPES += [
    R("tech_lens", "Double Gauss", "tech", "tech", ["lens", "camera", "optics", "photography", "blue"], kind="lens"),
    R("tech_watch_train", "Gear Train", "tech", "tech", ["watch", "gears", "clockwork", "mechanical", "ruby"], kind="gears"),
    R("tech_circuit", "Main Board", "tech", "tech", ["circuit", "pcb", "electronics", "traces", "green"], kind="circuit"),
    R("tech_exploded", "Exploded View", "tech", "tech", ["phone", "teardown", "parts", "isometric"], kind="exploded"),
    R("tech_city_map", "Shortest Way", "tech", "tech", ["map", "city", "streets", "river", "route"], kind="map"),
]


# --------------------------------------------------------------------------------------------
# Pixel: one 144 x 320 grid for the whole set, ten screen pixels to a cell, no smoothing anywhere
# --------------------------------------------------------------------------------------------

PW, PH = 144, 320
BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16 + 1 / 32


def rgb(c):
    return np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], np.uint8)


class Pixels:
    def __init__(self, base):
        self.a = np.empty((PH, PW, 3), np.uint8)
        self.a[:] = rgb(base)
        self.y, self.x = np.mgrid[0:PH, 0:PW]
        self.bayer = np.tile(BAYER, (PH // 4, PW // 4))

    def put(self, mask, c):
        self.a[mask] = rgb(c)

    def rect(self, x, y, w, h, c):
        self.a[max(y, 0):max(y + h, 0), max(x, 0):max(x + w, 0)] = rgb(c)

    def dot(self, x, y, c):
        if 0 <= x < PW and 0 <= y < PH:
            self.a[y, x] = rgb(c)

    def line(self, x0, y0, x1, y1, c):
        n = max(abs(x1 - x0), abs(y1 - y0), 1)
        for i in range(n + 1):
            self.dot(int(round(x0 + (x1 - x0) * i / n)), int(round(y0 + (y1 - y0) * i / n)), c)

    def ramp(self, mask, v, pal, soft=1.0):
        """Maps v in 0..1 onto a palette; soft is how much of each step is dithered into the next."""
        t = np.clip(v, 0, 1) * (len(pal) - 1)
        lo = np.floor(t)
        frac = np.clip((t - lo - 0.5) / max(soft, 1e-3) + 0.5, 0, 1)
        i = np.clip(lo + (frac > self.bayer), 0, len(pal) - 1).astype(int)
        self.a[mask] = np.array([rgb(c) for c in pal])[i][mask]

    def sprite(self, x, y, rows, key, flip=False):
        for j, row in enumerate(rows):
            for i, ch in enumerate(row[::-1] if flip else row):
                if ch in key:
                    self.dot(x + i, y + j, key[ch])

    def image(self):
        return Image.fromarray(self.a.repeat(10, 0).repeat(10, 1), "RGB")


def pixel_city(r, rng):
    p = Pixels("#0C1226")
    sky = ["#0B1022", "#101830", "#16213F", "#1F2F54", "#2D446D", "#456086", "#6B829C"]
    water = 262
    p.ramp(p.y < water, np.clip((p.y - 20) / 235.0, 0, 1) ** 1.35, sky, 0.9)
    for _ in range(46):
        x, y = int(rng.integers(PW)), int(rng.integers(4, 150))
        p.dot(x, y, "#5C7094" if rng.random() < 0.75 else "#C9D2DC")
    d = np.hypot(p.x - 103, p.y - 112)
    p.put(d < 13.4, "#EFE6C8")
    p.put((d < 13.4) & (np.hypot(p.x - 99, p.y - 109) > 13.2), "#D3C9AB")
    for (cx, cy, q) in ((99, 108, 2.2), (107, 115, 1.6), (104, 105, 1.1), (98, 116, 1.1)):
        p.put(np.hypot(p.x - cx, p.y - cy) < q, "#D9CFAF")
    warm = ["#F5C65B", "#F5C65B", "#E9963F", "#FBE6A6"]

    def tower(x, w, top, body, lit, dim, grid_, rate, roof):
        p.rect(x, top, w, water - top, body)
        p.rect(x, top, 1, water - top, lit)
        gx, gy, ww, wh = grid_
        floor_mood = rng.random(80)
        for j, wy in enumerate(range(top + 4, water - 4, gy)):
            for wx in range(x + 2, x + w - ww, gx):
                if rng.random() < rate * (0.35 + 1.3 * floor_mood[j % 80]):
                    p.rect(wx, wy, ww, wh, warm[int(rng.integers(4))] if rng.random() < 0.82 else "#9FC4C9")
                elif dim:
                    p.rect(wx, wy, ww, wh, dim)
        if roof == "mast":
            p.rect(x + w // 2, top - 14, 1, 14, body)
            p.rect(x + w // 2 - 1, top - 5, 3, 5, body)
            p.dot(x + w // 2, top - 15, "#E5382B")
        elif roof == "step":
            p.rect(x + 2, top - 4, w - 4, 4, body)
            p.rect(x + 4, top - 7, max(w - 8, 1), 3, body)
            p.rect(x + 2, top - 4, 1, 4, lit)
        elif roof == "tank":
            tx = x + w - 8
            p.rect(tx, top - 7, 5, 4, body)
            p.rect(tx + 1, top - 8, 3, 1, body)
            p.dot(tx, top - 3, body), p.dot(tx + 4, top - 3, body)
            p.dot(tx, top - 2, body), p.dot(tx + 4, top - 2, body), p.dot(tx, top - 1, body), p.dot(tx + 4, top - 1, body)
        elif roof == "slant":
            for i in range(w):
                p.rect(x + i, top - (w - i) // 2, 1, (w - i) // 2, body)
            p.dot(x, top - w // 2, lit)
    # Far row: haze-coloured, hardly any light on.
    x = -3
    while x < PW:
        w = int(rng.integers(7, 15))
        tower(x, w, int(rng.integers(186, 222)), "#33496F", "#3D5680", None, (3, 4, 1, 1), 0.10, None)
        x += w
    # Middle row.
    for (x, w, top, roof) in ((-4, 15, 196, "step"), (12, 13, 178, "mast"), (27, 17, 210, None), (46, 12, 188, "slant"), (60, 19, 204, "tank"),
                              (81, 13, 170, "mast"), (96, 16, 199, "step"), (114, 14, 184, None), (130, 18, 206, "tank")):
        tower(x, w, top, "#1B2950", "#263867", "#22325C", (3, 5, 2, 3) if w % 2 else (4, 4, 2, 2), 0.36, roof)
    # Near row, almost black, big windows.
    for (x, w, top, roof) in ((-2, 20, 226, "tank"), (20, 24, 238, None), (46, 18, 220, "step"), (66, 27, 241, "tank"), (95, 20, 228, None), (117, 30, 236, "tank")):
        tower(x, w, top, "#0D1430", "#151F42", "#131C3C", (4, 6, 2, 3), 0.42, roof)
    # One neon sign.
    p.rect(88, 240, 5, 19, "#1A0D18")
    for k, rows in enumerate((["##.", "#.#", "##.", "#.#", "##."], [".#.", "#.#", "###", "#.#", "#.#"], ["##.", "#.#", "##.", "#.#", "#.#"])):
        p.sprite(89, 241 + k * 6, rows, {"#": "#F0483A"})
    p.rect(0, water - 2, PW, 2, "#0A0F24")
    for x in range(2, PW, 11):
        p.dot(x, water - 3, "#F5C65B")
        p.dot(x, water - 2, "#6A5638")
    # The river keeps the colours and loses the shapes.
    up = p.a[:water][::-1].copy()
    for y in range(water, PH):
        dep = y - water
        src = up[min(int(dep * 1.55), water - 1)].copy()
        sh = int(round(1.6 * math.sin(y * 0.9) + rng.normal(0, 0.4 + dep * 0.012)))
        src = np.roll(src, sh, 0).astype(float)
        smear = (src + np.roll(src, 1, 0) + np.roll(src, -1, 0)) / 3
        keep = 0.86 - 0.0085 * dep
        col = smear * keep + rgb("#0B1328") * (1 - keep)
        if (y * 7 + 3) % 5 == 0 or (dep > 22 and y % 2):
            col = col * 0.42 + rgb("#0B1328") * 0.58
        pal = np.array([rgb(c) for c in ("#0A1023", "#0E1730", "#16213F", "#1F2F54", "#33496F", "#5A4A3C", "#A3703A", "#E0A94C", "#8E9AA0")]).astype(float)
        idx = np.argmin(((col[:, None] - pal[None]) ** 2).sum(-1), 1)
        p.a[y] = pal[idx].astype(np.uint8)
    return p.image()


PALM = ["......gg.....gg.....", "...gggGGg...gGGggg..", "..gGGGgGGg.gGGgGGGg.", ".gGg..ggGGgGGgg..gGg", "gGg..gggGGGGGggg..gg", "gg..gGGGgGGGgGGGg..g",
        "g..gGGgg.dGd.ggGGg..", "..gGg...dddd...gGg..", "..gg....d.dd....gg..", "..g........dd...g..."]


def pixel_island(r, rng):
    p = Pixels("#CFE8E2")
    hz = 196
    p.ramp(p.y < hz, (p.y / hz) ** 1.2, ["#8CC4D2", "#A3D1D8", "#BADDDD", "#D3E8DF", "#EDF1DD"], 0.8)

    def cloud(cx, cy, puffs, light="#FAFBF1", mid="#DFEBE4"):
        m = np.zeros((PH, PW), bool)
        for (dx, dy, q) in puffs:
            m |= (np.hypot((p.x - cx - dx), (p.y - cy - dy) * 1.12) < q)
        m &= p.y <= cy + 1
        p.put(m, light)
        low = m & ~np.roll(m, -3, 0)
        p.put(m & ((p.y > cy - 2) | low) & (p.y > cy - 4), mid)
    cloud(114, 140, ((-14, -1, 5), (-6, -5, 8), (5, -8, 10), (16, -3, 7), (24, 0, 4)))
    cloud(26, 168, ((-12, 0, 4), (-4, -3, 6), (6, -4, 7), (15, 0, 4)))
    cloud(82, 184, ((-8, 0, 3), (0, -2, 5), (9, 0, 3)), "#F4F6EC", "#DDE9E1")
    # Sea: flat bands that get deeper towards you, broken by dashes of light.
    p.ramp(p.y >= hz, np.clip((p.y - hz) / (PH - hz), 0, 1) ** 0.8, ["#7CC8C8", "#54B0BD", "#3795AE", "#28789A", "#1E5F84", "#184C6E"], 0.55)
    p.rect(0, hz, PW, 1, "#A6DAD5")
    ix, iy = 70, 240
    ell = lambda a, b, cx=ix, cy=iy: ((p.x - cx) / a) ** 2 + ((p.y - cy) / b) ** 2 < 1
    wob = 1.2 * np.sin(p.x * 0.55) + 0.8 * np.sin(p.x * 0.23 + 2)
    lag = lambda a, b: ((p.x - ix) / a) ** 2 + ((p.y - iy - wob * 0.6) / b) ** 2 < 1
    p.put(lag(61, 24), "#54B0BD")
    p.put(lag(56, 20.5), "#7CC8C8")
    p.put(lag(50, 17), "#F6F7EC")
    p.put(lag(48, 15.6), "#A9DED2")
    p.put(lag(45.5, 14.2), "#D3B174")
    p.put(ell(45.5, 13) & lag(45.5, 14.2), "#EFD79C")
    for _ in range(50):
        x, y = int(rng.integers(28, 112)), int(rng.integers(230, 254))
        if tuple(p.a[y, x]) == tuple(rgb("#EFD79C")):
            p.dot(x, y, "#DDBF80")
    # Hill, lit from the left.
    hill = (((p.x - 62) / 32.0) ** 2 + ((p.y - 233) / 20.0) ** 2 < 1) & (p.y < 239 + np.round(1.2 * np.sin(p.x * 0.7)))
    v = np.clip(0.72 - (p.x - 48) / 58.0 - (p.y - 222) / 60.0, 0, 1)
    p.ramp(hill, v, ["#2C5F3F", "#3C7D48", "#589A50", "#84B85C"], 0.6)
    for _ in range(26):
        x, y = int(rng.integers(36, 88)), int(rng.integers(220, 238))
        if hill[y, x]:
            p.dot(x, y, "#2C5F3F"), p.dot(x + 1, y - 1, "#84B85C")

    def palm(bx, by, h, lean, flip):
        for i in range(h):
            x = bx + int(round(lean * (i / h) ** 1.7))
            p.rect(x, by - i, 2, 1, "#A97B4C" if i % 3 else "#7E5636")
            p.dot(x + 1, by - i, "#7E5636")
        tx = bx + int(round(lean))
        p.sprite(tx - 9, by - h - 7, PALM, {"g": "#3C7D48", "G": "#68AE58", "d": "#24513A"}, flip)
    palm(44, 226, 27, -7, False)
    palm(84, 236, 36, 9, True)
    palm(77, 240, 22, 3, False)
    # Hut with a red roof, step and porch light.
    hx, hy = 52, 214
    p.rect(hx, hy + 9, 19, 13, "#E9D2A4")
    p.rect(hx + 14, hy + 9, 5, 13, "#CDAE78")
    p.rect(hx, hy + 21, 19, 1, "#8C5E3C")
    for i in range(10):
        p.rect(hx - 3 + i, hy + 9 - i, 25 - 2 * i, 1, "#D2382B" if i % 3 else "#A92A22")
    p.rect(hx + 13, hy + 1, 3, 5, "#CDAE78")
    p.rect(hx + 4, hy + 13, 5, 9, "#6B4530")
    p.dot(hx + 8, hy + 17, "#F3CF6B")
    p.rect(hx + 11, hy + 13, 4, 4, "#2F6F88")
    p.rect(hx + 11, hy + 15, 4, 1, "#E9D2A4")
    # Jetty and rowing boat.
    for i in range(20):
        p.rect(103 + i, 246 + i // 5, 1, 2, "#A97B4C" if i % 4 else "#7E5636")
    for i in (4, 11, 18):
        p.rect(103 + i, 248 + i // 5, 1, 4, "#5D3E2A")
    p.sprite(112, 256, ["w................w", "wwrrrrrrrrrrrrrrww", ".wwwwwwwwwwwwwwww.", "..ssssssssssssss..", "...ssssssssssss..."], {"w": "#F6F0DC", "r": "#8C5E3C", "s": "#C7B68E"})
    p.rect(113, 261, 16, 1, "#28789A")
    # Reflections and glints: only horizontal runs, denser near the island.
    for _ in range(210):
        y = int(hz + 2 + (PH - hz - 3) * rng.random() ** 0.9)
        x, ln = int(rng.integers(-4, PW)), int(rng.integers(2, 4 + (y - hz) // 14))
        if ((x + ln / 2 - ix) / 64.0) ** 2 + ((y - iy) / 27.0) ** 2 < 1:
            continue
        t = (y - hz) / (PH - hz)
        p.rect(x, y, ln, 1, "#A6DAD5" if t < 0.25 else ("#54B0BD" if t < 0.6 else "#3795AE"))
    # Someone large is passing underneath.
    whale = (((p.x - 40) / 19.0) ** 2 + ((p.y - 293) / 5.4) ** 2 < 1) | ((np.abs(p.y - 292 + (p.x - 62) * 0.12) < 2.2) & (p.x > 54) & (p.x < 67))
    whale |= (np.abs(np.abs(p.y - 290.5) - (p.x - 64) * 0.75) < 1.7) & (p.x >= 65) & (p.x < 73)
    whale |= (np.abs(p.x - 40 + (p.y - 298) * 0.9) < 2.4) & (p.y > 296) & (p.y < 304)
    p.put(whale, "#15425F")
    return p.image()


def pixel_starship(r, rng):
    p = Pixels("#0E1117")
    # Outside first.
    space = np.ones((PH, PW), bool)
    p.put(space, "#080A12")
    for _ in range(170):
        x, y = int(rng.integers(PW)), int(rng.integers(0, 250))
        q = rng.random()
        p.dot(x, y, "#2E3546" if q < 0.62 else ("#77839A" if q < 0.92 else "#E8E6DA"))
    for (x, y) in ((38, 66), (108, 41), (84, 118)):
        p.dot(x, y, "#F3EFE0")
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            p.dot(x + dx, y + dy, "#77839A")
    cx, cy, R0 = 92, 206, 47
    X, Y = (p.x - cx) / R0, (p.y - cy) / R0
    d = np.hypot(X, Y)
    disc_ = d < 1
    Z = np.sqrt(np.clip(1 - d ** 2, 0, 1))
    lam = np.clip(-0.74 * X - 0.42 * Y + 0.50 * Z, 0, 1)
    band = 0.10 * np.sin((Y * 0.94 + X * 0.30) * 13) + 0.06 * np.sin((Y * 0.94 + X * 0.30) * 29 + 1)
    # Ring behind, planet, ring in front with the planet's shadow on it.
    a = math.radians(-20)
    u, v = (p.x - cx) * math.cos(a) + (p.y - cy) * math.sin(a), -(p.x - cx) * math.sin(a) + (p.y - cy) * math.cos(a)
    q = np.hypot(u / 1.0, v / 0.215)
    ring = (q > 58) & (q < 84) & ~((q > 71) & (q < 74))
    shade_ = (u > 4) & (v < 0) & (np.abs(v + (u - 4) * 0.02) < 40) & (u < 60)
    for m, back in ((ring & (v < 0), True), (ring & (v >= 0), False)):
        if not back:
            p.ramp(disc_, lam ** 0.8 + band * (lam > 0.06), ["#14151C", "#2B2A33", "#54444A", "#8C6656", "#C4926A", "#EBC890", "#F8E8C2"], 0.8)
        p.ramp(m, 0.35 + 0.5 * ((q - 58) / 26) + 0.12 * np.sin(q * 1.7) - (0.55 if back else 0.0) * shade_, ["#23222A", "#54444A", "#8C7A70", "#CDB797", "#EFE2C4"], 0.5)
    p.put(np.hypot(p.x - 30, p.y - 158) < 5.2, "#77839A")
    p.put((np.hypot(p.x - 30, p.y - 158) < 5.2) & (np.hypot(p.x - 27.5, p.y - 156.5) > 5.0), "#2E3546")
    # Hull: a tall window with chamfered corners and one strut.
    bx, by = np.abs(p.x - 71.5) - 62, np.abs(p.y - 126) - 126
    inside = (np.maximum(bx, by) < 0) & (bx + by < -13)
    frame = ~inside
    p.put(frame, "#1A1F29")
    e1 = frame & ((np.maximum(bx, by) < 2) & (bx + by < -10))
    p.put(e1, "#39424F")
    p.put(e1 & (p.y > 200), "#566070")
    p.put(frame & (np.maximum(bx, by) < 3.0) & (bx + by < -8.6) & ~e1, "#0D1016")
    for y in range(18, 250, 26):
        for x in (4, 139):
            p.rect(x - 1, y, 2, 2, "#39424F")
            p.dot(x, y + 1, "#0D1016")
    # Console.
    top = 254
    for y in range(top, PH):
        ins = max(0, 10 - (y - top) // 2)
        p.rect(ins, y, PW - 2 * ins, 1, "#222834" if y < top + 14 else "#171B24")
    p.rect(10, top, 124, 1, "#566070")
    p.rect(0, top + 14, PW, 1, "#39424F")
    p.rect(0, top + 15, PW, 1, "#0D1016")
    scr = [(16, 257, 26, 9), (47, 257, 50, 9), (102, 257, 26, 9)]
    for (x, y, w, h) in scr:
        p.rect(x - 1, y - 1, w + 2, h + 2, "#0D1016")
        p.rect(x, y, w, h, "#16333A")
    for i in range(24):
        p.dot(17 + i, 261 + int(round(2.6 * math.sin(i * 0.62))), "#7FD1B9")
    for i in range(0, 48, 3):
        hh = 1 + int(rng.integers(0, 7))
        p.rect(48 + i, 265 - hh, 2, hh, "#7FD1B9" if i != 27 else "#E5382B")
    d2 = np.hypot(p.x - 115, p.y - 261)
    p.put((d2 < 4.4) & (d2 > 3.3), "#7FD1B9")
    p.dot(115, 261, "#F3EFE0"), p.dot(120, 259, "#E5382B")
    for (x, y, w, h) in scr:  # screens spill a little light on the lip
        p.rect(x + 2, top + 14, w - 4, 1, "#4E7F7C")
    for j, y in enumerate((274, 279, 284)):
        for i in range(17):
            x = 12 + i * 7 + (j % 2) * 3
            if 50 < x < 92:
                continue
            c = ["#39424F", "#566070", "#C99A45", "#7FD1B9"][int(rng.choice(4, p=[0.45, 0.3, 0.17, 0.08]))]
            p.rect(x, y, 4, 2, c)
            p.rect(x, y + 2, 4, 1, "#0D1016")
    p.rect(19, 274, 4, 2, "#E5382B")
    # Pilot's chair from behind, and a mug that should not be on the console.
    def pad(x0, y0, x1, y1, cut):
        m = (p.x >= x0) & (p.x <= x1) & (p.y >= y0) & (p.y <= y1) & (np.minimum(p.x - x0, x1 - p.x) + (p.y - y0) >= cut)
        p.put(m, "#11141B")
        p.put(m & ~np.roll(m, 1, 0), "#566070")
        p.put(m & ~np.roll(m, 1, 1) & (p.y > y0 + 1), "#39424F")
    p.rect(66, 277, 2, 8, "#39424F"), p.rect(76, 277, 2, 8, "#39424F")
    pad(63, 270, 80, 279, 2)
    pad(54, 284, 89, PH, 5)
    for y in (293, 302, 311):
        p.rect(60, y, 24, 1, "#222834")
    p.rect(60, 287, 24, 2, "#A92A22"), p.rect(66, 274, 12, 1, "#222834")
    for x0, x1 in ((46, 52), (91, 97)):
        pad(x0, 300, x1, PH, 1)
    p.sprite(28, 247, ["wwwww..", "wwwwwww", "wwwww.w", "wrrrwww", "wwwww..", ".www..."], {"w": "#E8E6DA", "r": "#E5382B"})
    for (x, y) in ((30, 244), (31, 242), (30, 240), (32, 239)):
        p.dot(x, y, "#566070")
    return p.image()


CAT = ["....................kk...kk.", "....................kpk.kpk.", "..........kkkkkkkk..kkkkkkk.", ".......kkkooooooookkkoooooko", "....kkkoooooooooooookekoekok", "..kkooooooooooooooookooonook",
       ".kooooooooooooooooooookoook.", ".koooooooooooooooooooookkkk.", "kooookkkkoooooooookkoooook..", "kooookkkkkkkkkkkkkkkkkkkkk..", ".kkkoooooooooooooooooook....", "...kkkkkkkkkkkkkkkkkkkk....."]


def pixel_room(r, rng):
    p = Pixels("#1B2233")
    floor = 286
    lx, ly = 25, 226
    dl = np.hypot((p.x - lx) * 1.0, (p.y - ly) * 0.92)
    glow_ = np.clip(1.02 - dl / 98.0, 0, 1) ** 1.25
    wall = ["#161C2B", "#1D2536", "#272F42", "#38394A", "#544850", "#7C6152", "#A87F56"]
    p.ramp(p.y < floor, 0.10 + 0.86 * glow_, wall, 0.75)
    # Wallpaper stripe, one shade, every ninth column; skirting board.
    st = (p.x % 9 == 4) & (p.y < floor) & (p.y > 96) & (p.y % 2 == 0)
    p.a[st] = (p.a[st] * 0.90).astype(np.uint8)
    # Window: snow over roofs.
    wx, wy, ww, wh = 53, 146, 44, 58
    p.rect(wx - 3, wy - 3, ww + 6, wh + 6, "#5A4236")
    p.rect(wx - 3, wy - 3, ww + 6, 1, "#7C5E48")
    p.rect(wx - 1, wy - 1, ww + 2, wh + 2, "#33251F")
    pane = (p.x >= wx) & (p.x < wx + ww) & (p.y >= wy) & (p.y < wy + wh)
    p.ramp(pane, (p.y - wy) / wh, ["#0F1B33", "#16284A", "#223B63", "#35557F"], 0.8)
    m = pane & (np.hypot(p.x - 84, p.y - 160) < 6.2)
    p.put(m, "#F1EAD0")
    p.put(m & (np.hypot(p.x - 81.5, p.y - 158.5) > 6.2), "#CFC9B6")
    for (x, w, h) in ((53, 13, 12), (66, 10, 18), (76, 12, 9), (88, 9, 15)):
        p.rect(x, wy + wh - h, w, h, "#111A2E")
        for i in range((w + 1) // 2):
            p.rect(x + i, wy + wh - h - 1 - i // 2, w - 2 * i, 1, "#DCE4EA")
    for (x, y) in ((57, 197), (70, 194), (70, 199), (91, 196), (81, 200)):
        p.rect(x, y, 2, 2, "#F0B54E")
    for _ in range(34):
        x, y = int(rng.integers(wx, wx + ww)), int(rng.integers(wy, wy + wh))
        p.dot(x, y, "#DCE4EA")
    p.rect(wx + ww // 2 - 1, wy, 2, wh, "#5A4236")
    p.rect(wx, wy + 24, ww, 2, "#5A4236")
    p.rect(wx - 6, wy + wh + 2, ww + 12, 3, "#7C5E48")
    p.rect(wx - 6, wy + wh + 5, ww + 12, 1, "#33251F")
    for x in range(wx, wx + ww):  # snow on the outer sill
        p.rect(x, wy + wh - 1 - (x * 7 % 5 == 0), 1, 1 + (x * 7 % 5 == 0), "#F4F6F4")
    # Curtains.
    for x0 in (wx - 14, wx + ww + 4):
        for i in range(10):
            c = ["#8E2A26", "#B2352D", "#8E2A26", "#6B1F20", "#8E2A26"][i % 5]
            p.rect(x0 + i, wy - 7, 1, wh + 26 + (i % 3 == 1), c)
    p.rect(wx - 17, wy - 9, ww + 34, 2, "#A87F56")
    p.rect(wx - 18, wy - 10, 2, 4, "#A87F56"), p.rect(wx + ww + 16, wy - 10, 2, 4, "#A87F56")
    # Plant on the sill.
    p.sprite(56, 192, ["..g..g..", ".gGg.Gg.", "gGgGgGg.", ".gGGGg.g", "..gGg.gg", ".tttttt.", ".tTTTTt.", "..tTTt..", "..tttt.."], {"g": "#3F6B4A", "G": "#5F9160", "t": "#9B5438", "T": "#BE6E48"})
    # Shelf with books.
    sx, sy = 114, 176
    p.rect(sx, sy, 30, 2, "#7C5E48")
    p.rect(sx, sy + 2, 30, 1, "#33251F")
    x = sx + 2
    for (w, h, c) in ((3, 13, "#B2352D"), (2, 15, "#D9C79E"), (3, 11, "#4D6B7A"), (3, 14, "#C98F45"), (2, 12, "#D9C79E"), (4, 13, "#3F6B4A"), (2, 15, "#8E2A26")):
        p.rect(x, sy - h, w, h, c)
        p.rect(x, sy - h + 3, w, 1, "#EADFC4" if c != "#D9C79E" else "#A87F56")
        x += w
    p.sprite(x + 2, sy - 9, ["..bb..", ".bbBb.", "bBBbbb", "bBbbBb", ".bbBb.", "..aa..", ".a..a.", "..aa..", ".aaaa."], {"b": "#4D6B7A", "B": "#7FA06A", "a": "#C98F45"})
    # Floorboards, catching the lamp.
    fl = np.clip(0.95 - np.hypot((p.x - 34) * 0.8, (p.y - 290) * 1.6) / 80.0, 0.10, 1)
    p.ramp(p.y >= floor, fl, ["#241A1C", "#332426", "#4A3330", "#6B4A3C", "#8C6248"], 0.7)
    for i, y in enumerate((292, 299, 308)):
        p.rect(0, y, PW, 1, "#1D1517")
        for x in range((i * 17) % 23, PW, 31):
            p.rect(x, y - 6, 1, 6, "#1D1517")
    p.rect(0, floor - 4, PW, 4, "#3A2C2C")
    p.rect(0, floor - 4, PW, 1, "#5A4236")
    # Rug.
    rug = ((p.x - 62) / 38.0) ** 2 + ((p.y - 304) / 8.0) ** 2
    p.put(rug < 1, "#C9B68E"), p.put(rug < 0.80, "#8E2A26"), p.put(rug < 0.52, "#C9B68E"), p.put(rug < 0.40, "#7C2624")
    # Desk, lamp, open book, mug, chair.
    p.rect(4, 244, 62, 3, "#A8754B"), p.rect(4, 244, 62, 1, "#D09A62"), p.rect(4, 247, 62, 2, "#5A3A2A")
    p.rect(7, 249, 3, 41, "#5A3A2A"), p.rect(60, 249, 3, 41, "#5A3A2A"), p.rect(7, 249, 1, 41, "#7C5438"), p.rect(60, 249, 1, 41, "#7C5438")
    p.rect(12, 249, 20, 9, "#7C5438"), p.rect(12, 257, 20, 1, "#33251F"), p.rect(20, 252, 4, 1, "#D09A62")
    p.rect(20, 242, 11, 2, "#2B2B33"), p.rect(25, 224, 1, 18, "#2B2B33")
    for i in range(9):
        p.rect(21 - i // 2 - 1, 218 + i, 10 + 2 * (i // 2), 1, "#C9443A" if i < 8 else "#F6D27A")
    p.rect(18, 227, 16, 1, "#FFF0C0")
    p.sprite(38, 239, ["..wwww.wwww..", ".wWWWWwWWWWw.", "wWllWWwWllWWw", "wWWWWWwWWWWWw", "bbbbbbbbbbbbb"], {"w": "#D9CBA8", "W": "#F6EDD6", "l": "#A89A80", "b": "#4D6B7A"})
    p.sprite(55, 238, ["cccc..", "cCCccc", "cCCc.c", "cCCccc", "cccc..", ".cc..."], {"c": "#D9E0DC", "C": "#F4F6F4"})
    for (x, y) in ((56, 235), (57, 233), (56, 231), (58, 229)):
        p.dot(x, y, "#8A7768")
    p.rect(44, 262, 17, 3, "#A8754B"), p.rect(44, 265, 17, 1, "#5A3A2A"), p.rect(45, 266, 2, 26, "#7C5438"), p.rect(58, 266, 2, 26, "#5A3A2A")
    # Bed, blanket and the owner of the room.
    p.rect(138, 246, 6, 44, "#5A3A2A"), p.rect(138, 246, 6, 1, "#A8754B")
    p.rect(80, 270, 60, 8, "#5A3A2A"), p.rect(80, 270, 60, 1, "#7C5438"), p.rect(82, 278, 3, 12, "#3A2620"), p.rect(134, 278, 3, 12, "#3A2620")
    p.rect(80, 262, 58, 8, "#C9C2B2"), p.rect(80, 262, 58, 1, "#E8E1CF")
    p.rect(122, 254, 17, 9, "#DDD6C6"), p.rect(122, 254, 17, 1, "#F6F0E0"), p.rect(122, 262, 17, 1, "#9A9488")
    for x in range(78, 122):
        h = 258 + (x < 81) * (81 - x)
        p.rect(x, h, 1, 17 + (x * 5 % 7 == 0), "#2F5561" if (x - 78) % 11 not in (0, 1) else "#D9C79E")
        p.dot(x, h, "#4D7F8A")
    p.rect(78, 264, 44, 1, "#D9C79E"), p.rect(78, 271, 44, 1, "#D9C79E")
    p.sprite(88, 247, CAT, {"k": "#2A2024", "o": "#D98A45", "p": "#E8A79A", "e": "#2A2024", "n": "#E8A79A"})
    for (x, y) in ((116, 238), (119, 233), (123, 227)):
        s_ = ["zzz", "..z", ".z.", "zzz"]
        p.sprite(x, y, s_, {"z": "#77808E"})
    return p.image()


def pixel_mountain(r, rng):
    p = Pixels("#26475A")
    hz = 262
    p.ramp(p.y < hz, np.clip((p.y - 18) / 205.0, 0, 1) ** 1.1, ["#2B4C5E", "#446871", "#6F8A85", "#A9A78A", "#DDBE86", "#F3CF8C", "#FBE3AE"], 0.9)
    d = np.hypot(p.x - 47, p.y - 176)
    p.put(d < 15.2, "#FFF6D8")
    p.put((d >= 15.2) & (d < 17.2) & (p.bayer > 0.5), "#FFF0C4")
    for (x0, y0, ln) in ((84, 134, 34), (92, 137, 40), (78, 140, 20), (6, 156, 26), (0, 159, 40), (98, 164, 30), (110, 167, 40), (30, 181, 40), (22, 184, 30)):
        p.rect(x0, y0, ln, 1, "#FBE3AE" if y0 < 150 else "#FFF0C4")
        p.rect(x0 + 3, y0 + 1, ln - 9, 1, "#E9B877")

    def skyline(pts, rough, seed):
        g = np.random.default_rng(seed)
        xs = np.arange(PW)
        y = np.interp(xs, *zip(*pts))
        knots = np.arange(0, PW + 3, 3)
        step = np.interp(xs, knots, g.normal(0, rough, len(knots)))
        return np.round(y + step).astype(int)
    far = skyline([(0, 214), (18, 204), (34, 212), (52, 198), (70, 214), (100, 206), (124, 194), (143, 204)], 1.2, 5)
    p.put((p.y >= far[p.x]) & (p.y < hz), "#B79C83")
    p.put((p.y >= far[p.x] + 10 + (p.x % 7)) & (p.y < hz), "#A88F7D")
    # The peak: light face and shadow face split along a wandering ridge.
    pk = [(0, 262), (22, 244), (40, 226), (55, 209), (66, 194), (76, 178), (84, 163), (90, 155), (94, 160), (102, 172), (112, 184), (124, 202), (143, 226)]
    top = skyline(pk, 1.0, 11)
    m = (p.y >= top[p.x]) & (p.y < hz)
    g = np.random.default_rng(23)
    path_ = np.interp(np.arange(PH), [155, 168, 178, 190, 204, 220, 240, 262], [90, 93, 89, 95, 92, 99, 95, 103])
    path_ = np.round(path_ + g.integers(-1, 2, PH)).astype(int)
    left = p.x < path_[p.y]
    p.put(m & left, "#8C6A63"), p.put(m & ~left, "#4D4E5C")
    # Rock planes: runs of lighter and darker stone following the fall line.
    for _ in range(150):
        x0, y0 = int(g.integers(0, PW)), int(g.integers(160, 262))
        ln = int(g.integers(3, 12))
        l_ = x0 < path_[y0]
        for i in range(ln):
            x, y = x0 + (-i if l_ else i) * 2 // 3, y0 + i
            if 0 <= x < PW and y < hz and m[y, x] and (x < path_[y]) == l_:
                p.dot(x, y, ("#A47F6C" if g.random() < 0.5 else "#775A5B") if l_ else ("#5C5E6A" if g.random() < 0.45 else "#3F4150"))
    snow_y = 193 + 6 * np.sin(p.x * 0.55) + 5 * np.sin(p.x * 1.27 + 1) + (np.abs(p.x - 90) * 0.12)
    sn = m & (p.y < snow_y)
    streak = m & (p.y < snow_y + 17) & ((p.x * 3 + p.y) % 11 < 2) & (p.y > snow_y - 2)
    p.put((sn | streak) & left, "#FBE9C6"), p.put((sn | streak) & ~left, "#8D97A6")
    p.put(sn & left & ((p.x + p.y * 2) % 9 < 2) & (p.y > 172), "#EBC79B")
    p.put(sn & ~left & ((p.x * 2 - p.y) % 9 < 2) & (p.y > 168), "#737E90")
    # Foothills and pines.
    h1 = skyline([(0, 240), (26, 247), (60, 253), (96, 250), (143, 238)], 0.8, 31)
    p.put((p.y >= h1[p.x]) & (p.y < hz), "#4A5A53")
    pines = np.random.default_rng(77)

    def pine(x, base, h, dark, lit):
        for i in range(h):
            w = int(i * 0.42 + (i % 4) * 0.7)
            p.rect(x - w, base - h + i, 2 * w + 1, 1, dark)
            if w > 0:
                p.rect(x - w, base - h + i, max(1, w // 2), 1, lit)
        p.rect(x, base, 1, 2, "#2A2320")
    for x in range(-2, PW + 3, 5):
        pine(x + int(pines.integers(-1, 2)), int(h1[min(max(x, 0), PW - 1)]) + 6, int(pines.integers(7, 13)), "#37483F" if x % 2 else "#33443D", "#5E6E58")
    # Lake: mirror the bank, then break it with ripples.
    up = p.a[:hz][::-1].copy()
    for y in range(hz, PH):
        dep = y - hz
        row = up[min(int(dep * 1.75), hz - 1)].astype(float)
        row = np.roll(row, int(round(1.3 * math.sin(y * 1.1))), 0)
        if dep % 5 == 3 or (dep > 20 and dep % 3 == 0):
            row = np.roll(row, 2, 0) * 0.86 + rgb("#2B4C5E") * 0.14
        row = row * 0.84 + rgb("#3A5F6B") * 0.16
        p.a[y] = row.astype(np.uint8)
    pal = np.array([rgb(c) for c in ("#22333B", "#33443D", "#4A5A53", "#4D4E5C", "#446871", "#6F8A85", "#8C6A63", "#8D97A6", "#A9A78A", "#B79C83", "#DDBE86", "#F3CF8C", "#FBE9C6")]).astype(float)
    sub = p.a[hz:].astype(float)
    p.a[hz:] = pal[np.argmin(((sub[:, :, None] - pal[None, None]) ** 2).sum(-1), -1)].astype(np.uint8)
    for _ in range(34):
        y = int(rng.integers(hz + 3, PH - 8))
        x = int(47 + rng.normal(0, 7 + (y - hz) * 0.10))
        p.rect(x, y, int(rng.integers(3, 9)), 1, "#FFF0C4")
    p.rect(0, hz, PW, 1, "#22333B")
    # Near bank with a tent and its fire.
    bank_ = skyline([(0, 306), (40, 309), (80, 306), (112, 299), (143, 294)], 0.6, 41)
    p.put(p.y >= bank_[p.x], "#1E2B2B")
    p.put((p.y >= bank_[p.x]) & (p.y < bank_[p.x] + 1), "#3C5046")
    for x in (2, 9, 17):
        pine(x, 312, 34 - x, "#17211F", "#283A34")
    tx, ty = 116, 299
    for i in range(12):
        p.rect(tx - i, ty - 12 + i, 2 * i + 1, 1, "#C6382C")
        p.rect(tx, ty - 12 + i, i + 1, 1, "#8F2721")
    for i in range(8):
        p.rect(tx - 4 + 0 * i - i // 2 + 2, ty - 8 + i, i // 2 + 1, 1, "#F6D27A")
    p.rect(tx - 13, ty, 27, 1, "#17211F")
    p.sprite(95, 296, ["..y..", ".yo..", ".yoy.", "yooy.", "bbbbb"], {"y": "#F6D27A", "o": "#E9803A", "b": "#4A3228"})
    for (x, y) in ((97, 291), (98, 287), (96, 283), (98, 278)):
        p.dot(x, y, "#8A8F88")
    return p.image()


def pixel_dungeon(r, rng):
    p = Pixels("#0B0C10")
    floor = 276
    torches = ((31, 206), (112, 206))
    light = np.zeros((PH, PW))
    for (tx, ty) in torches:
        light += 1.02 * np.exp(-(np.hypot((p.x - tx), (p.y - ty) * 0.90) / 40.0) ** 1.35)
    # Coursed stone: each block has its own tone, a lit top edge and a dark joint.
    v = np.zeros((PH, PW))
    y, row = -4, 0
    while y < floor:
        h = int(rng.integers(10, 14))
        x = -int(rng.integers(0, 14))
        while x < PW:
            w = int(rng.integers(13, 25))
            tone = rng.normal(0, 0.055)
            y0, y1, x0, x1 = max(y, 0), min(y + h, floor), max(x, 0), min(x + w, PW)
            if y1 > y0 and x1 > x0:
                v[y0:y1, x0:x1] = tone + 0.02
                v[y0:min(y0 + 1, y1), x0:x1] = tone + 0.15
                v[y0:y1, x0:x0 + 1] = tone + 0.08
                v[y1 - 1:y1, x0:x1] = -0.34
                v[y0:y1, x1 - 1:x1] = -0.34
                for _ in range(int(rng.integers(0, 4))):
                    a, b = int(rng.integers(x0, x1)), int(rng.integers(y0, y1))
                    v[b, a] -= 0.16
            x += w
        y, row = y + h, row + 1
    stone = ["#0A0B0F", "#12141A", "#1C1F27", "#2A2C33", "#413C3C", "#625245", "#8E6E4C", "#C2955A"]
    p.ramp(p.y < floor, np.clip(0.10 + 0.72 * light + v * (0.30 + 0.9 * np.clip(light, 0, 1)), 0, 1), stone, 0.85)
    # Floor slabs in perspective.
    f = np.zeros((PH, PW))
    for i, yy in enumerate((276, 281, 288, 298, 311)):
        nx = (281, 288, 298, 311, 326)[i]
        f[yy:min(nx, PH)] += rng.normal(0, 0.03)
        f[yy:yy + 1] += 0.10
        if nx - 1 < PH:
            f[nx - 1] = -0.30
    for k in range(-9, 10):
        for yy in range(floor, PH):
            x = int(round(71.5 + k * (13 + (yy - floor) * 0.52)))
            if 0 <= x < PW:
                f[yy, x] = -0.30
    fl = np.clip(0.80 * light[250][None, :] * np.exp(-(p.y - floor) / 26.0) + 0.09, 0, 1)
    p.ramp(p.y >= floor, np.clip(fl + f * (0.25 + fl), 0, 1), stone, 0.85)
    # Doorway: dressed arch around an oak door with iron straps.
    cx, half, spring = 71.5, 23, 214
    dx = np.abs(p.x - cx)
    arch = lambda q: ((dx < q) & (p.y >= spring) & (p.y < floor)) | (np.hypot(p.x - cx, p.y - spring) < q)
    outer, inner = arch(half + 9.5), arch(half)
    ang = np.degrees(np.arctan2(spring - p.y, p.x - cx))
    vs = np.where(p.y < spring, np.floor(ang / 15.0), 100 + (p.y - spring) // 12)
    tone = {k_: t_ for k_, t_ in zip(np.unique(vs), rng.normal(0, 0.05, 200))}
    tv = np.vectorize(tone.get)(vs)
    joint = (np.where(p.y < spring, (ang % 15.0) < 1.7, (p.y - spring) % 12 == 0))
    p.ramp(outer & ~inner, np.clip(0.24 + 0.66 * light + tv - 0.30 * joint, 0, 1), stone, 0.8)
    rim = outer & ~arch(half + 8.4)
    p.ramp(rim, np.clip(0.34 + 0.70 * light, 0, 1), stone, 0.6)
    p.put(inner & ~arch(half - 2.2), "#0A0B0F")
    door = arch(half - 2.2) & (p.y < floor)
    wood = ["#120D0C", "#20160F", "#352214", "#50331B", "#6F4825", "#926333"]
    plank = (p.x - 50) // 7
    pt_ = rng.normal(0, 0.07, 9)[np.clip(plank, 0, 8)]
    grain_ = 0.06 * np.sin(p.y * 0.8 + plank * 2.1) * (((p.x * 5 + p.y // 6) % 7) < 2)
    side = np.clip(light + 0.12, 0, 1)
    p.ramp(door, np.clip(0.22 + 0.55 * side + pt_ + grain_ - 0.34 * ((p.x - 50) % 7 == 0), 0, 1), wood, 0.8)
    iron = ["#0C0D11", "#1A1C22", "#30333B", "#555962", "#8C8F94"]
    for yy in (206, 231, 257):
        st_ = door & (p.y >= yy) & (p.y < yy + 5)
        p.ramp(st_, np.clip(0.16 + 0.55 * side + 0.22 * (p.y == yy) - 0.3 * (p.y == yy + 4), 0, 1), iron, 0.6)
        for x in range(53, 92, 6):
            p.dot(x, yy + 2, "#A9A59A")
    p.sprite(82, 238, [".iii.", "i...i", "i...i", "i...i", ".iii."], {"i": "#8C8F94"})
    p.rect(83, 236, 3, 2, "#C2955A")
    p.rect(76, 239, 3, 6, "#0A0B0F"), p.dot(77, 240, "#F6C453"), p.dot(77, 241, "#F6C453"), p.dot(77, 243, "#E98A35")
    # Light leaking under the door.
    p.rect(52, floor - 1, 40, 1, "#E98A35")
    for x in range(50, 94):
        for yy in range(floor, floor + 7):
            if p.bayer[yy, x] > 0.18 + (yy - floor) * 0.13 + abs(x - 71.5) * 0.008:
                p.dot(x, yy, "#8E6E4C" if yy > floor + 1 else "#C2955A")
    # Torches.
    flame = ["....r....", "....rr...", "...rro...", "..rroor..", "..roooor.", ".rooyyor.", ".rooyyoor", ".royyyyor", ".royywyor", "..oywwyo.", "..oywwyo.", "...yyyy.."]
    for (tx, ty), fl_ in zip(torches, (False, True)):
        p.sprite(tx - 4, ty - 13, flame, {"r": "#D7352A", "o": "#F08A33", "y": "#F9C952", "w": "#FFF3C9"}, fl_)
        p.rect(tx - 3, ty - 1, 7, 2, "#555962"), p.rect(tx - 2, ty + 1, 5, 9, "#6F4825"), p.rect(tx - 2, ty + 1, 1, 9, "#926333")
        p.rect(tx - 1, ty + 10, 3, 5, "#50331B"), p.rect(tx - 3, ty + 6, 7, 2, "#30333B"), p.dot(tx - 3, ty + 6, "#8C8F94")
        for _ in range(9):
            p.dot(tx + int(rng.normal(0, 4)), ty - 16 - int(rng.integers(0, 26)), "#F08A33" if rng.random() < 0.5 else "#8E3A22")
    # Worn banner above the arch, and moss creeping in from the dark.
    p.rect(66, 150, 12, 1, "#8E6E4C")
    for i in range(24):
        for x in range(67, 77):
            if i > 18 and abs(x - 71.5) < (i - 18) * 1.0:
                continue
            p.dot(x, 151 + i, "#8E2620" if (x < 73) else "#6E1C1A")
    p.sprite(69, 157, ["..kk..", ".kkkk.", ".k..k.", ".kkkk.", "..kk..", "..k...", "..kk..", "..k...", "..kk.."], {"k": "#E3C07A"})
    for _ in range(150):
        x, yy = int(rng.integers(0, PW)), int(rng.integers(100, floor))
        if min(x, PW - x) < 14 and not outer[yy, x]:
            p.rect(x, yy, int(rng.integers(1, 3)), 1, "#27382C" if rng.random() < 0.7 else "#3D5238")
    p.sprite(108, 279, ["..kkkk..", ".kwwwwk.", ".wdwwdw.", ".wwddww.", "..wwww..", "..w.w..."], {"k": "#A9A08A", "w": "#CFC6AC", "d": "#17150F"})
    return p.image()


def style_pixel(r, rng):
    return globals()["pixel_" + r.p["kind"]](r, rng)


STYLES["pixel"] = style_pixel
CATEGORIES.append({"id": "pixel", "label": "Pixel",
                   "keywords": ["pixel art", "8 bit", "16 bit", "retro game", "pixels", "scene"]})
RECIPES += [
    R("pixel_night_city", "Night City", "pixel", "pixel", ["city", "skyline", "night", "moon"], kind="city"),
    R("pixel_island", "Small Island", "pixel", "pixel", ["island", "sea", "palm", "beach", "summer"], kind="island"),
    R("pixel_starship", "Window Seat", "pixel", "pixel", ["spaceship", "planet", "space", "stars"], kind="starship"),
    R("pixel_room", "Snowed In", "pixel", "pixel", ["cozy", "room", "cat", "winter", "night"], True, kind="room"),
    R("pixel_mountain", "Camp Fire", "pixel", "pixel", ["mountain", "sunset", "lake", "camping"], kind="mountain"),
    R("pixel_dungeon", "Locked Door", "pixel", "pixel", ["dungeon", "torch", "door", "castle"], kind="dungeon"),
]


# --------------------------------------------------------------------------------------------

def main() -> int:
    wanted = set(sys.argv[1:])
    chosen = [r for r in RECIPES if not wanted or r.id in wanted or r.style in wanted or wanted & set(r.categories)]
    if not chosen:
        print(f"nothing matches {sorted(wanted)}")
        return 1
    MASTERS.mkdir(exist_ok=True)
    for r in chosen:
        image = STYLES[r.style](r, np.random.default_rng(r.seed))
        assert image.size == (W, H), image.size
        image.save(MASTERS / f"{r.id}.png", optimize=True)
        print(f"  {r.id:<28} {r.style}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
