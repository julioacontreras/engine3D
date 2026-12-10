#!/usr/bin/env python3
"""Paints the game UI icons and art of a fantasy RPG HUD and title screen as PNG files
(Python standard library only).

Everything is drawn here from signed distance functions (circles, rounded boxes, capsules,
polygons, rings, unions and differences): nothing is downloaded, so the images are original
and free of licensing questions (CC0, like the other generated assets). The output is
deterministic (fixed random seeds).

Icons are glyphs on a transparent background (the UI draws the button frames itself), centered
with about 10% margin, flat shaded with a subtle top-to-bottom light gradient and a thin darker
outline so they read on dark backgrounds. Edges are anti-aliased from the signed distance
(coverage = clamp(0.5 - distance_in_pixels, 0, 1)).

    python3 -I tools/paint_ui_icons.py OUTPUT_FOLDER

Writes (128 x 128 unless noted):
    skills/  sword bow fire ice shield lightning heal dash ultimate
    menu/    character backpack shop dungeon quests friends
    side/    settings mail map
    hud/     crystal coin heart mana energy (64 x 64)
    portrait.png (256 x 256, opaque): a fox head on a dusk gradient, for a circular frame
    minimap.png  (256 x 256, opaque): a top-down forest with a path and a pond
"""
import math
import pathlib
import random
import struct
import sys
import time
import zlib


def write_png(path, width, height, pixels):
    """RGBA8 PNG from a bytearray of width * height * 4 bytes (no external libraries)."""
    raw = bytearray()
    stride = width * 4
    for y in range(height):
        raw.append(0)
        raw.extend(pixels[y * stride:(y + 1) * stride])

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b"")
    path.write_bytes(png)


# ---------------------------------------------------------------------------------------------
# SDF toolkit. Unit coordinates: x to the right, y down, the image spans 0..1 on both axes.
# Every function returns a distance (negative inside) in the same unit.

def circle(cx, cy, r):
    return lambda x, y: math.hypot(x - cx, y - cy) - r


def ellipse(cx, cy, rx, ry):
    """Approximate distance (exact on the axes), good enough for anti-aliasing."""
    m = min(rx, ry)
    return lambda x, y: (math.hypot((x - cx) / rx, (y - cy) / ry) - 1.0) * m


def box(cx, cy, hw, hh, r=0.0):
    """Rounded box of half extents hw, hh and corner radius r."""
    def f(x, y):
        qx = abs(x - cx) - hw + r
        qy = abs(y - cy) - hh + r
        return math.hypot(max(qx, 0.0), max(qy, 0.0)) + min(max(qx, qy), 0.0) - r
    return f


def seg(ax, ay, bx, by, r):
    """Capsule: the segment a-b thickened by r."""
    ex, ey = bx - ax, by - ay
    ee = ex * ex + ey * ey or 1e-12

    def f(x, y):
        wx, wy = x - ax, y - ay
        t = min(max((wx * ex + wy * ey) / ee, 0.0), 1.0)
        return math.hypot(wx - ex * t, wy - ey * t) - r
    return f


def polyline(pts, r):
    return union(*[seg(a[0], a[1], b[0], b[1], r) for a, b in zip(pts, pts[1:])])


def poly(pts):
    """Exact distance to a closed polygon (any winding)."""
    edges = []
    n = len(pts)
    for i in range(n):
        vx, vy = pts[i]
        ux, uy = pts[i - 1]
        ex, ey = ux - vx, uy - vy
        edges.append((vx, vy, ex, ey, ex * ex + ey * ey or 1e-12))

    def f(x, y):
        d = 1e9
        s = 1.0
        for vx, vy, ex, ey, ee in edges:
            wx, wy = x - vx, y - vy
            t = min(max((wx * ex + wy * ey) / ee, 0.0), 1.0)
            bx, by = wx - ex * t, wy - ey * t
            d = min(d, bx * bx + by * by)
            c1 = y >= vy
            c2 = y < vy + ey
            c3 = ex * wy > ey * wx
            if (c1 and c2 and c3) or not (c1 or c2 or c3):
                s = -s
        return s * math.sqrt(d)
    return f


def ring(cx, cy, r, w):
    """Annulus of radius r and half thickness w."""
    return lambda x, y: abs(math.hypot(x - cx, y - cy) - r) - w


def halfplane(nx, ny, c):
    """Inside where nx * x + ny * y < c (n need not be normalized)."""
    k = math.hypot(nx, ny)
    return lambda x, y: (nx * x + ny * y - c) / k


def star(cx, cy, r_out, r_in, points, phase_deg=-90.0):
    pts = []
    for i in range(points * 2):
        a = math.radians(phase_deg) + i * math.pi / points
        r = r_out if i % 2 == 0 else r_in
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return poly(pts)


def teardrop(cx, cy, r, ax, ay):
    """A circle joined by tangent lines to the apex (ax, ay): drops and map pins."""
    dx, dy = ax - cx, ay - cy
    dist = math.hypot(dx, dy)
    base = math.atan2(dy, dx)
    phi = math.acos(r / dist)
    t1 = (cx + r * math.cos(base + phi), cy + r * math.sin(base + phi))
    t2 = (cx + r * math.cos(base - phi), cy + r * math.sin(base - phi))
    return union(circle(cx, cy, r), poly([(ax, ay), t1, (cx, cy), t2]))


def union(*fs):
    return lambda x, y: min(f(x, y) for f in fs)


def intersect(*fs):
    return lambda x, y: max(f(x, y) for f in fs)


def subtract(a, *bs):
    return lambda x, y: max(a(x, y), -min(b(x, y) for b in bs))


def smooth_union(a, b, k):
    def f(x, y):
        da, db = a(x, y), b(x, y)
        h = min(max(0.5 + 0.5 * (db - da) / k, 0.0), 1.0)
        return db + (da - db) * h - k * h * (1.0 - h)
    return f


def offset(f, k):
    """Grows the shape by k (shrinks when k is negative)."""
    return lambda x, y: f(x, y) - k


def rot(f, deg, cx=0.5, cy=0.5):
    """Rotates the shape by deg (clockwise on screen) around (cx, cy)."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return lambda x, y: f(cx + (x - cx) * c + (y - cy) * s, cy - (x - cx) * s + (y - cy) * c)


def scaled(f, k, cx=0.5, cy=0.5):
    """Scales the shape by k around (cx, cy)."""
    return lambda x, y: f(cx + (x - cx) / k, cy + (y - cy) / k) * k


def moved(f, dx, dy):
    return lambda x, y: f(x - dx, y - dy)


def mirror_x(f, cx=0.5):
    return lambda x, y: f(cx - abs(x - cx), y)


def polar_repeat(f, count, cx=0.5, cy=0.5):
    """Repeats the shape drawn around angle 0 (to the right of the center) count times."""
    step = 2.0 * math.pi / count

    def g(x, y):
        dx, dy = x - cx, y - cy
        a = math.atan2(dy, dx)
        a = (a + step / 2) % step - step / 2
        r = math.hypot(dx, dy)
        return f(cx + r * math.cos(a), cy + r * math.sin(a))
    return g


# ---------------------------------------------------------------------------------------------
# Colors (0..255 tuples) and the painter.

def shade(c, k):
    return tuple(min(255.0, v * k) for v in c[:3])


def mix(a, b, t):
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))


def clamp01(v):
    return 0.0 if v < 0.0 else 1.0 if v > 1.0 else v


class Painter:
    """Float RGBA canvas (straight alpha) painted with SDF shapes, composited 'over'."""

    def __init__(self, size, background=None):
        self.n = size
        count = size * size
        self.r = [0.0] * count
        self.g = [0.0] * count
        self.b = [0.0] * count
        self.a = [0.0] * count
        if background is not None:
            for y in range(size):
                for x in range(size):
                    c = background((x + 0.5) / size, (y + 0.5) / size)
                    i = y * size + x
                    self.r[i], self.g[i], self.b[i], self.a[i] = c[0] / 255, c[1] / 255, c[2] / 255, 1.0

    def blend(self, i, c, a):
        if a <= 0.0:
            return
        da = self.a[i]
        oa = a + da * (1.0 - a)
        k = da * (1.0 - a)
        self.r[i] = (c[0] / 255 * a + self.r[i] * k) / oa
        self.g[i] = (c[1] / 255 * a + self.g[i] * k) / oa
        self.b[i] = (c[2] / 255 * a + self.b[i] * k) / oa
        self.a[i] = oa

    def fill(self, sdf, color, outline=None, width=2.2, grad=0.12, opacity=1.0, glow=0.0, bbox=None):
        """Paints a shape.

        color: an RGB tuple or a function (x, y) -> RGB. outline: an RGB tuple for a darker
        border of `width` pixels (measured at 128 px, scaled with the image) around the shape.
        grad: the light gradient, +grad at the top of the image, -grad at the bottom.
        glow: instead of a hard edge, the alpha fades out over this distance (unit) outside.
        bbox: optional (x0, y0, x1, y1) in unit coordinates to limit the work.
        """
        n = self.n
        ow = width * n / 128.0 if outline is not None else 0.0
        x0, y0, x1, y1 = bbox if bbox else (0.0, 0.0, 1.0, 1.0)
        px0, py0 = max(0, int(x0 * n) - 2), max(0, int(y0 * n) - 2)
        px1, py1 = min(n, int(x1 * n) + 3), min(n, int(y1 * n) + 3)
        fn = color if callable(color) else None
        for py in range(py0, py1):
            v = (py + 0.5) / n
            light = 1.0 + grad * (1.0 - 2.0 * v)
            row = py * n
            for px in range(px0, px1):
                u = (px + 0.5) / n
                d = sdf(u, v) * n
                i = row + px
                if glow:
                    a = opacity if d <= 0 else opacity * clamp01(1.0 - d / (glow * n)) ** 2
                    if a > 0.0:
                        self.blend(i, fn(u, v) if fn else color, a)
                    continue
                if ow:
                    ao = clamp01(0.5 - (d - ow))
                    if ao > 0.0:
                        self.blend(i, outline, ao * opacity)
                af = clamp01(0.5 - d)
                if af > 0.0:
                    c = fn(u, v) if fn else color
                    self.blend(i, shade(c, light), af * opacity)

    def save(self, path):
        out = bytearray(self.n * self.n * 4)
        for i in range(self.n * self.n):
            out[i * 4] = int(clamp01(self.r[i]) * 255 + 0.5)
            out[i * 4 + 1] = int(clamp01(self.g[i]) * 255 + 0.5)
            out[i * 4 + 2] = int(clamp01(self.b[i]) * 255 + 0.5)
            out[i * 4 + 3] = int(clamp01(self.a[i]) * 255 + 0.5)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_png(path, self.n, self.n, out)


INK = (28, 22, 34)  # the default outline: a very dark violet-grey


# ---------------------------------------------------------------------------------------------
# Skill icons.

def paint_sword(p):
    def r(f):
        return rot(scaled(f, 1.14), 45)
    steel_dark, steel, steel_light = (95, 110, 130), (178, 192, 210), (236, 242, 250)
    gold, gold_dark = (240, 190, 70), (120, 80, 20)
    blade = poly([(0.5, 0.04), (0.565, 0.15), (0.565, 0.62), (0.435, 0.62), (0.435, 0.15)])
    p.fill(r(blade), steel, outline=shade(steel_dark, 0.45), width=2.4)
    p.fill(r(poly([(0.5, 0.04), (0.5, 0.62), (0.435, 0.62), (0.435, 0.15)])), steel_light, grad=0.0)
    p.fill(r(box(0.5, 0.40, 0.009, 0.19, 0.009)), steel_dark, grad=0.0)
    guard = union(box(0.5, 0.655, 0.16, 0.028, 0.026), circle(0.335, 0.655, 0.042), circle(0.665, 0.655, 0.042))
    p.fill(r(guard), gold, outline=gold_dark, width=2.0)
    p.fill(r(box(0.5, 0.645, 0.12, 0.008, 0.008)), (255, 235, 160), grad=0.0)
    leather = (120, 70, 40)
    p.fill(r(box(0.5, 0.765, 0.034, 0.085, 0.016)), leather, outline=(50, 26, 14), width=2.0)
    for k in range(4):
        y = 0.71 + k * 0.035
        p.fill(r(seg(0.47, y, 0.53, y + 0.018, 0.006)), shade(leather, 0.65), grad=0.0)
    p.fill(r(circle(0.5, 0.885, 0.05)), gold, outline=gold_dark, width=2.0)
    p.fill(r(circle(0.488, 0.873, 0.017)), (255, 240, 180), grad=0.0)


def paint_bow(p):
    def r(f):
        return rot(f, 135)
    wood, wood_dark = (165, 100, 50), (60, 32, 14)
    # The bow belly bulges to the left in the local frame, the arrow points left; rotated so the
    # arrow points up-right.
    tip_y = 0.15
    string = seg(0.62, tip_y, 0.62, 1.0 - tip_y, 0.011)
    p.fill(r(string), (235, 228, 205), outline=(70, 60, 50), width=1.2, grad=0.0)
    shaft = seg(0.12, 0.5, 0.78, 0.5, 0.02)
    p.fill(r(shaft), (205, 170, 120), outline=wood_dark, width=1.8)
    head = poly([(0.04, 0.5), (0.18, 0.425), (0.155, 0.5), (0.18, 0.575)])
    p.fill(r(head), (200, 210, 225), outline=(50, 55, 70), width=1.8)
    feather = (210, 60, 55)
    for sgn in (-1, 1):
        p.fill(r(poly([(0.70, 0.5), (0.80, 0.5 + sgn * 0.075), (0.86, 0.5 + sgn * 0.075), (0.79, 0.5)])),
               feather, outline=(90, 20, 20), width=1.6)
    # Limbs: an arc of a circle with recurved tips, thicker at the grip.
    cx, cy, rad = 0.84, 0.5, 0.5
    limb_arc = intersect(ring(cx, cy, rad, 0.032), halfplane(1, 0, 0.62))
    ang = math.asin((0.5 - tip_y) / rad)
    ex = cx - rad * math.cos(ang)
    tips = union(seg(ex, tip_y, ex + 0.07, tip_y - 0.035, 0.02), seg(ex, 1.0 - tip_y, ex + 0.07, 1.0 - tip_y + 0.035, 0.02))
    limbs = union(limb_arc, tips)
    p.fill(r(limbs), wood, outline=wood_dark, width=2.2)
    p.fill(r(intersect(ring(cx, cy, rad - 0.012, 0.007), halfplane(1, 0, 0.6))), (215, 150, 85), grad=0.0)
    p.fill(r(box(0.345, 0.5, 0.034, 0.075, 0.02)), (90, 50, 30), outline=wood_dark, width=1.8)


def flame_shape(s, cx, cy):
    body = circle(cx, cy, 0.30 * s)
    tongues = union(
        poly([(cx - 0.2 * s, cy - 0.12 * s), (cx + 0.02 * s, cy - 0.56 * s), (cx + 0.2 * s, cy - 0.12 * s)]),
        poly([(cx - 0.3 * s, cy), (cx - 0.24 * s, cy - 0.42 * s), (cx - 0.05 * s, cy - 0.2 * s)]),
        poly([(cx + 0.3 * s, cy), (cx + 0.27 * s, cy - 0.38 * s), (cx + 0.08 * s, cy - 0.2 * s)]),
    )
    return smooth_union(body, tongues, 0.07 * s)


def paint_fire(p):
    p.fill(flame_shape(0.94, 0.5, 0.6), (225, 45, 30), outline=(90, 10, 10), width=2.6)
    p.fill(flame_shape(0.75, 0.5, 0.66), (250, 130, 30), grad=0.0)
    p.fill(flame_shape(0.48, 0.5, 0.72), (255, 210, 60), grad=0.0)
    p.fill(circle(0.5, 0.75, 0.085), (255, 248, 200), grad=0.0)


def paint_ice(p):
    light, mid, deep, edge = (225, 250, 255), (110, 210, 245), (50, 150, 215), (15, 55, 105)

    def shard(f_rot, scale, length):
        top, w, sy, bot = 0.88 - length, 0.1, 0.88 - length * 0.55, 0.9
        whole = poly([(0.5, top), (0.5 + w, sy), (0.5, bot), (0.5 - w, sy)])
        left = poly([(0.5, top), (0.5, bot), (0.5 - w, sy)])
        tip = poly([(0.5, top), (0.5 + w, sy), (0.5, sy + 0.04), (0.5 - w, sy)])

        def t(f):
            return rot(scaled(f, scale, 0.5, 0.9), f_rot, 0.5, 0.9)
        p.fill(t(whole), mid, outline=edge, width=2.4)
        p.fill(t(left), light, grad=0.0)
        p.fill(t(intersect(tip, halfplane(-1, 0, -0.5))), deep, grad=0.0, opacity=0.55)
    shard(-34, 0.8, 0.62)
    shard(34, 0.8, 0.62)
    shard(0, 1.0, 0.8)
    p.fill(star(0.4, 0.3, 0.045, 0.012, 4), (255, 255, 255), grad=0.0)


def heater_points(x0, x1, top, side_end, bottom, steps=16):
    cx = (x0 + x1) / 2
    pts = [(x0, top), (x1, top), (x1, side_end)]
    for i in range(1, steps):
        t = i / steps  # quadratic curve from the side down to the point
        qx = (1 - t) ** 2 * x1 + 2 * (1 - t) * t * x1 + t * t * cx
        qy = (1 - t) ** 2 * side_end + 2 * (1 - t) * t * (bottom - 0.12) + t * t * bottom
        pts.append((qx, qy))
    pts.append((cx, bottom))
    for qx, qy in reversed(pts[3:-1]):
        pts.append((2 * cx - qx, qy))
    pts.append((x0, side_end))
    return pts


def paint_shield(p):
    gold, gold_dark = (238, 188, 66), (110, 70, 15)
    outer = poly(heater_points(0.15, 0.85, 0.1, 0.42, 0.93))
    p.fill(offset(outer, 0.0), gold, outline=gold_dark, width=2.6)
    inner = poly(heater_points(0.205, 0.795, 0.155, 0.43, 0.86))
    blue = (45, 95, 200)
    p.fill(inner, blue, outline=shade(blue, 0.45), width=1.5)
    p.fill(intersect(inner, halfplane(1, 0, 0.5)), (75, 130, 230), grad=0.0)
    p.fill(star(0.5, 0.47, 0.17, 0.07, 4), (250, 215, 110), outline=gold_dark, width=1.8)
    p.fill(circle(0.5, 0.47, 0.035), (255, 245, 200), grad=0.0)
    p.fill(box(0.5, 0.125, 0.3, 0.008, 0.008), (255, 230, 150), grad=0.0)


BOLT = [(0.60, 0.08), (0.25, 0.55), (0.47, 0.55), (0.38, 0.92), (0.77, 0.41), (0.55, 0.41), (0.71, 0.08)]


def paint_lightning(p):
    bolt = poly(BOLT)
    p.fill(bolt, (150, 90, 255), glow=0.08, opacity=0.35)
    p.fill(bolt, (140, 80, 235), outline=(45, 15, 90), width=2.6)
    p.fill(offset(bolt, -0.035), (255, 245, 160), grad=0.0)
    p.fill(offset(bolt, -0.055), (255, 255, 240), grad=0.0)


def paint_heal(p):
    cross = union(box(0.5, 0.5, 0.13, 0.36, 0.05), box(0.5, 0.5, 0.36, 0.13, 0.05))
    p.fill(cross, (120, 255, 140), glow=0.07, opacity=0.4)
    p.fill(cross, (55, 195, 85), outline=(15, 70, 30), width=2.6)
    p.fill(offset(cross, -0.04), (90, 225, 110), grad=0.0)
    hi = union(box(0.5, 0.26, 0.05, 0.08, 0.03), box(0.28, 0.46, 0.09, 0.03, 0.03))
    p.fill(hi, (235, 255, 235), grad=0.0, opacity=0.85)


def paint_dash(p):
    cols = [(40, 150, 150), (60, 200, 195), (200, 255, 250)]
    for k, x0 in enumerate((0.13, 0.35, 0.57)):
        chevron = polyline([(x0, 0.24), (x0 + 0.22, 0.5), (x0, 0.76)], 0.06)
        p.fill(chevron, cols[k], outline=(10, 55, 60), width=2.4, opacity=0.6 + 0.2 * k)
    for y, x0 in ((0.36, 0.04), (0.64, 0.04)):
        p.fill(seg(x0, y, x0 + 0.09, y, 0.012), (120, 220, 215), grad=0.0, opacity=0.6)


def paint_ultimate(p):
    big = star(0.5, 0.5, 0.44, 0.19, 8)
    p.fill(circle(0.5, 0.5, 0.2), (255, 150, 40), glow=0.22, opacity=0.5)
    p.fill(big, (230, 70, 30), outline=(95, 20, 10), width=2.4)
    p.fill(star(0.5, 0.5, 0.31, 0.15, 8, phase_deg=-90 + 22.5), (255, 150, 40), grad=0.0)
    p.fill(circle(0.5, 0.5, 0.15), (255, 215, 70), outline=(200, 90, 20), width=1.5, grad=0.0)
    p.fill(circle(0.5, 0.5, 0.08), (255, 250, 210), grad=0.0)


# ---------------------------------------------------------------------------------------------
# Menu and side icons.

def paint_character(p):
    steel, dark = (170, 180, 195), (40, 45, 58)
    p.fill(seg(0.5, 0.12, 0.5, 0.03, 0.035), (205, 50, 50), outline=(80, 15, 20), width=2.0)
    shell = union(circle(0.5, 0.42, 0.32), box(0.5, 0.64, 0.32, 0.25, 0.07))
    shell = intersect(shell, halfplane(0, 1, 0.9))
    p.fill(shell, steel, outline=dark, width=2.6)
    p.fill(intersect(shell, halfplane(1, 0, 0.36)), (205, 212, 225), grad=0.0)
    p.fill(box(0.5, 0.42, 0.045, 0.3, 0.03), (195, 203, 218), outline=(110, 118, 135), width=1.2)
    p.fill(box(0.5, 0.52, 0.29, 0.045, 0.03), (25, 25, 35), outline=(90, 96, 110), width=1.5)
    for k in range(3):
        y = 0.65 + k * 0.065
        p.fill(box(0.36, y, 0.05, 0.012, 0.012), (40, 42, 55), grad=0.0)
        p.fill(box(0.64, y, 0.05, 0.012, 0.012), (40, 42, 55), grad=0.0)
    for x in (0.25, 0.75):
        p.fill(circle(x, 0.8, 0.02), (230, 235, 245), grad=0.0)


def paint_backpack(p):
    leather, dark = (150, 92, 50), (55, 30, 15)
    p.fill(ring(0.5, 0.2, 0.09, 0.022), (115, 70, 38), outline=dark, width=2.0)
    body = box(0.5, 0.56, 0.3, 0.34, 0.1)
    p.fill(body, leather, outline=dark, width=2.6)
    p.fill(box(0.5, 0.72, 0.19, 0.13, 0.05), (130, 78, 42), outline=dark, width=1.8)
    p.fill(box(0.5, 0.64, 0.19, 0.01, 0.01), (90, 55, 30), grad=0.0)
    flap = intersect(box(0.5, 0.36, 0.32, 0.2, 0.12), halfplane(0, 1, 0.5))
    flap = union(flap, box(0.5, 0.36, 0.32, 0.14, 0.12))
    p.fill(flap, (175, 108, 58), outline=dark, width=2.2)
    for x in (0.36, 0.64):
        p.fill(box(x, 0.47, 0.03, 0.17, 0.01), (100, 58, 30), outline=dark, width=1.4)
        p.fill(box(x, 0.56, 0.042, 0.03, 0.008), (235, 190, 80), outline=(110, 75, 20), width=1.4)
        p.fill(box(x, 0.56, 0.02, 0.012, 0.004), (100, 58, 30), grad=0.0)
    p.fill(box(0.5, 0.27, 0.26, 0.01, 0.01), (205, 140, 85), grad=0.0)


def paint_shop(p):
    cloth, dark = (150, 105, 70), (55, 32, 18)
    sack = smooth_union(ellipse(0.46, 0.63, 0.31, 0.27), box(0.46, 0.35, 0.09, 0.08, 0.03), 0.08)
    p.fill(sack, cloth, outline=dark, width=2.6)
    p.fill(intersect(sack, ellipse(0.38, 0.58, 0.16, 0.2)), (175, 128, 88), grad=0.0)
    ruffle = poly([(0.28, 0.12), (0.38, 0.2), (0.46, 0.13), (0.54, 0.2), (0.64, 0.12), (0.58, 0.3), (0.34, 0.3)])
    p.fill(ruffle, (165, 118, 80), outline=dark, width=2.2)
    p.fill(box(0.46, 0.32, 0.14, 0.03, 0.03), (200, 60, 50), outline=(80, 20, 15), width=1.8)
    p.fill(circle(0.6, 0.345, 0.035), (200, 60, 50), outline=(80, 20, 15), width=1.6)
    gold, gold_dark = (245, 195, 60), (120, 75, 10)
    p.fill(circle(0.69, 0.72, 0.17), gold, outline=gold_dark, width=2.4)
    p.fill(ring(0.69, 0.72, 0.13, 0.012), (200, 140, 30), grad=0.0)
    p.fill(star(0.69, 0.72, 0.08, 0.035, 5), (255, 235, 140), outline=(190, 130, 25), width=1.2, grad=0.0)


def paint_dungeon(p):
    stone, dark = (140, 135, 150), (40, 36, 48)
    gate = union(circle(0.5, 0.45, 0.37), box(0.5, 0.68, 0.37, 0.23))
    gate = intersect(gate, halfplane(0, 1, 0.91))
    p.fill(gate, stone, outline=dark, width=2.6)
    opening = union(circle(0.5, 0.5, 0.2), box(0.5, 0.71, 0.2, 0.21))
    opening = intersect(opening, halfplane(0, 1, 0.91))
    mortar = (95, 90, 105)
    stones_area = subtract(gate, offset(opening, 0.01))
    lines = [seg(0.5, 0.5, 0.5 + 0.5 * math.cos(math.radians(a)), 0.5 + 0.5 * math.sin(math.radians(a)), 0.006)
             for a in (-160, -130, -105, -75, -50, -20)]
    lines += [seg(0.0, y, 0.33, y, 0.006) for y in (0.62, 0.77)] + [seg(0.67, y, 1.0, y, 0.006) for y in (0.62, 0.77)]
    lines += [seg(0.0, 0.5, 0.33, 0.5, 0.006), seg(0.67, 0.5, 1.0, 0.5, 0.006)]
    lines += [seg(0.22, 0.62, 0.22, 0.77, 0.006), seg(0.78, 0.62, 0.78, 0.77, 0.006),
              seg(0.2, 0.77, 0.2, 0.92, 0.006), seg(0.8, 0.77, 0.8, 0.92, 0.006),
              seg(0.21, 0.5, 0.21, 0.62, 0.006), seg(0.79, 0.5, 0.79, 0.62, 0.006)]
    p.fill(intersect(union(*lines), stones_area), mortar, grad=0.0)
    p.fill(intersect(ring(0.5, 0.45, 0.33, 0.012), halfplane(0, 1, 0.45)), (175, 170, 185), grad=0.0)

    def deep(x, y):
        return mix((70, 40, 110), (10, 8, 20), clamp01((0.95 - y) / 0.5))
    p.fill(opening, deep, outline=(25, 22, 32), width=2.0, grad=0.0)
    p.fill(box(0.5, 0.29, 0.045, 0.045, 0.01), (175, 170, 185), outline=dark, width=1.8)
    for x in (0.38, 0.5, 0.62):
        p.fill(seg(x, 0.35, x, 0.9, 0.009), (70, 66, 80), grad=0.0, opacity=0.8)


def paint_quests(p):
    paper, edge = (240, 222, 178), (95, 70, 40)
    p.fill(box(0.5, 0.5, 0.29, 0.33, 0.01), paper, outline=edge, width=2.4)
    for y in (0.17, 0.83):
        p.fill(seg(0.17, y, 0.83, y, 0.055), (220, 195, 145), outline=edge, width=2.2)
        p.fill(seg(0.2, y - 0.02, 0.8, y - 0.02, 0.012), (250, 238, 205), grad=0.0)
        for x in (0.12, 0.88):
            p.fill(circle(x, y, 0.04), (150, 95, 50), outline=edge, width=1.8)
    ink = (120, 95, 70)
    for k, w in enumerate((0.36, 0.38, 0.30, 0.37, 0.22)):
        y = 0.31 + k * 0.08
        p.fill(seg(0.3, y, 0.3 + w, y, 0.011), ink, grad=0.0)
    p.fill(poly([(0.6, 0.72), (0.57, 0.92), (0.63, 0.88), (0.66, 0.92), (0.67, 0.74)]), (175, 30, 35), outline=(70, 10, 12), width=1.5)
    p.fill(poly([(0.7, 0.72), (0.74, 0.91), (0.77, 0.86), (0.81, 0.89), (0.76, 0.72)]), (175, 30, 35), outline=(70, 10, 12), width=1.5)
    seal = star(0.68, 0.68, 0.1, 0.085, 10)
    p.fill(seal, (205, 40, 45), outline=(80, 10, 15), width=2.0)
    p.fill(circle(0.68, 0.68, 0.055), (170, 25, 32), grad=0.0)
    p.fill(star(0.68, 0.68, 0.04, 0.018, 5), (230, 90, 90), grad=0.0)


def person(cx, top, s):
    head = circle(cx, top + 0.13 * s, 0.13 * s)
    body = intersect(box(cx, top + 0.5 * s, 0.25 * s, 0.24 * s, 0.2 * s), halfplane(0, 1, top + 0.62 * s))
    return head, body


def paint_friends(p):
    back, front, dark = (195, 160, 125), (240, 205, 160), (70, 45, 30)
    for col, (cx, top, s) in ((back, (0.64, 0.14, 1.0)), (front, (0.37, 0.24, 1.05))):
        head, body = person(cx, top, s)
        both = union(head, body)
        p.fill(both, col, outline=dark, width=2.6)
        p.fill(intersect(body, offset(head, 0.03)), dark, grad=0.0)
        p.fill(head, col)
        p.fill(circle(cx - 0.04 * s, top + 0.09 * s, 0.035 * s), shade(col, 1.12), grad=0.0)


def paint_settings(p):
    grey, dark = (190, 196, 206), (45, 50, 62)
    teeth = polar_repeat(box(0.86, 0.5, 0.075, 0.06, 0.02), 8)
    gear = subtract(union(circle(0.5, 0.5, 0.3), teeth), circle(0.5, 0.5, 0.12))
    p.fill(gear, grey, outline=dark, width=2.6)
    p.fill(ring(0.5, 0.5, 0.21, 0.025), (155, 162, 175), grad=0.0)
    p.fill(intersect(ring(0.5, 0.5, 0.27, 0.012), halfplane(1, 1, 0.9)), (232, 236, 242), grad=0.0)


def paint_mail(p):
    cream, edge = (245, 232, 200), (95, 75, 50)
    env = box(0.5, 0.53, 0.39, 0.27, 0.04)
    p.fill(env, cream, outline=edge, width=2.6)
    p.fill(intersect(env, poly([(0.1, 0.81), (0.43, 0.56), (0.57, 0.56), (0.9, 0.81)])), (230, 212, 172), grad=0.0)
    p.fill(polyline([(0.13, 0.8), (0.44, 0.57)], 0.008), (190, 165, 120), grad=0.0)
    p.fill(polyline([(0.87, 0.8), (0.56, 0.57)], 0.008), (190, 165, 120), grad=0.0)
    flap = poly([(0.12, 0.27), (0.88, 0.27), (0.5, 0.6)])
    p.fill(flap, (238, 222, 185), outline=edge, width=1.8)
    p.fill(circle(0.5, 0.58, 0.085), (205, 40, 45), outline=(80, 10, 15), width=2.0)
    p.fill(star(0.5, 0.58, 0.045, 0.02, 5), (240, 110, 105), grad=0.0)


def paint_map(p):
    gold, dark = (240, 180, 60), (100, 60, 10)
    p.fill(ellipse(0.5, 0.92, 0.17, 0.04), (0, 0, 0), grad=0.0, opacity=0.35)
    pin = teardrop(0.5, 0.39, 0.29, 0.5, 0.92)
    p.fill(pin, gold, outline=dark, width=2.6)
    p.fill(intersect(pin, halfplane(1, 0, 0.5)), (250, 205, 100), grad=0.0)
    p.fill(circle(0.5, 0.39, 0.115), (55, 35, 20), outline=(150, 100, 30), width=1.6, grad=0.0)
    p.fill(intersect(ring(0.5, 0.39, 0.235, 0.014), halfplane(1, 1, 0.75)), (255, 235, 170), grad=0.0)


# ---------------------------------------------------------------------------------------------
# HUD icons (64 x 64).

def paint_crystal(p):
    edge = (15, 30, 90)
    top_l, top_r, mid_l, mid_r = (0.31, 0.18), (0.69, 0.18), (0.11, 0.4), (0.89, 0.4)
    bottom = (0.5, 0.92)
    tl, tr = (0.38, 0.4), (0.62, 0.4)
    gem = poly([top_l, top_r, mid_r, bottom, mid_l])
    p.fill(gem, (60, 120, 230), outline=edge, width=3.2)
    p.fill(poly([top_l, top_r, tr, tl]), (170, 215, 255), grad=0.0)
    p.fill(poly([top_l, tl, mid_l]), (110, 170, 250), grad=0.0)
    p.fill(poly([top_r, mid_r, tr]), (70, 130, 235), grad=0.0)
    p.fill(poly([mid_l, tl, bottom]), (90, 150, 245), grad=0.0)
    p.fill(poly([tl, tr, bottom]), (55, 110, 225), grad=0.0)
    p.fill(poly([tr, mid_r, bottom]), (35, 80, 190), grad=0.0)
    p.fill(star(0.4, 0.28, 0.07, 0.02, 4), (255, 255, 255), grad=0.0)


def paint_coin(p):
    gold, dark = (245, 195, 60), (110, 70, 10)
    p.fill(circle(0.5, 0.5, 0.4), gold, outline=dark, width=3.2)
    p.fill(circle(0.5, 0.5, 0.3), (225, 160, 35), grad=0.15)
    p.fill(circle(0.5, 0.5, 0.27), (250, 205, 80))
    p.fill(star(0.5, 0.5, 0.16, 0.07, 5), (255, 240, 160), outline=(190, 125, 20), width=2.4, grad=0.0)
    p.fill(intersect(ring(0.5, 0.5, 0.35, 0.025), halfplane(1, 1, 0.75)), (255, 240, 180), grad=0.0)


def heart_sdf(cx, top, s):
    """The heart of Inigo Quilez's 2D SDF collection, flipped to y down."""
    def f(x, y):
        px = abs(x - cx) / s
        py = (top + 1.05 * s - y) / s  # y up from the bottom point
        if py + px > 1.0:
            return (math.hypot(px - 0.25, py - 0.75) - math.sqrt(2.0) / 4.0) * s
        d1 = px * px + (py - 1.0) ** 2
        t = 0.5 * max(px + py, 0.0)
        d2 = (px - t) ** 2 + (py - t) ** 2
        return math.sqrt(min(d1, d2)) * (1 if px - py > 0 else -1) * s
    return f


def paint_heart(p):
    heart = heart_sdf(0.5, 0.15, 0.66)
    p.fill(heart, (225, 40, 60), outline=(85, 10, 20), width=3.2)
    p.fill(ellipse(0.35, 0.35, 0.07, 0.045), (255, 170, 175), grad=0.0)


def paint_mana(p):
    drop = teardrop(0.5, 0.62, 0.28, 0.5, 0.08)
    p.fill(drop, (45, 110, 230), outline=(12, 30, 90), width=3.2)
    p.fill(circle(0.54, 0.66, 0.17), (70, 150, 250), grad=0.0)
    p.fill(ellipse(0.39, 0.57, 0.05, 0.09), (200, 230, 255), grad=0.0)


def paint_energy(p):
    bolt = poly(BOLT)
    p.fill(bolt, (180, 225, 40), outline=(45, 70, 10), width=3.2)
    p.fill(offset(bolt, -0.045), (240, 255, 130), grad=0.0)


# ---------------------------------------------------------------------------------------------
# Portrait and minimap (256 x 256, opaque).

def paint_portrait(p):
    orange, dark = (235, 120, 40), (55, 25, 15)
    white = (250, 245, 235)
    p.fill(box(0.5, 1.02, 0.36, 0.2, 0.15), orange, outline=dark, width=2.0)
    p.fill(poly([(0.36, 0.86), (0.5, 1.02), (0.64, 0.86), (0.6, 1.02), (0.4, 1.02)]), white)
    for sgn in (-1, 1):
        def mx(x):
            return 0.5 + sgn * (x - 0.5)
        ear = poly([(mx(0.15), 0.08), (mx(0.2), 0.44), (mx(0.44), 0.3)])
        p.fill(ear, orange, outline=dark, width=2.2)
        p.fill(intersect(ear, circle(mx(0.15), 0.08, 0.13)), (60, 35, 30), grad=0.0)
        p.fill(poly([(mx(0.2), 0.2), (mx(0.24), 0.4), (mx(0.37), 0.32)]), (255, 220, 200), grad=0.0)
    head = smooth_union(ellipse(0.5, 0.5, 0.3, 0.27),
                        poly([(0.1, 0.62), (0.3, 0.42), (0.7, 0.42), (0.9, 0.62), (0.5, 0.88)]), 0.06)
    p.fill(head, orange, outline=dark, width=2.2)
    p.fill(intersect(head, ellipse(0.5, 0.34, 0.17, 0.1)), (245, 140, 60), grad=0.0, glow=0.04, opacity=0.6)
    face = intersect(head, poly([(0.08, 0.6), (0.34, 0.56), (0.5, 0.66), (0.66, 0.56), (0.92, 0.6), (0.5, 0.95)]))
    p.fill(face, white, grad=0.05)
    for x in (0.37, 0.63):
        p.fill(ellipse(x, 0.52, 0.04, 0.05), (30, 20, 25), grad=0.0)
        p.fill(circle(x + 0.013, 0.505, 0.014), (255, 255, 255), grad=0.0)
    p.fill(box(0.5, 0.735, 0.05, 0.03, 0.028), (25, 18, 22), grad=0.0)
    p.fill(circle(0.488, 0.723, 0.01), (120, 110, 120), grad=0.0)
    mouth = (90, 60, 55)
    p.fill(seg(0.5, 0.765, 0.5, 0.795, 0.006), mouth, grad=0.0)
    for sgn in (-1, 1):
        p.fill(polyline([(0.5, 0.795), (0.5 + sgn * 0.022, 0.808), (0.5 + sgn * 0.045, 0.8), (0.5 + sgn * 0.058, 0.786)], 0.006),
               mouth, grad=0.0)


def portrait_background(x, y):
    t = clamp01(math.hypot(x - 0.5, y - 0.45) / 0.72)
    return mix((60, 150, 150), (18, 24, 60), t)


def hash2(ix, iy, seed):
    h = (ix * 374761393 + iy * 668265263 + seed * 2246822519) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFF) / 65535.0


def value_noise(x, y, seed):
    ix, iy = math.floor(x), math.floor(y)
    fx, fy = x - ix, y - iy
    sx, sy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    a, b = hash2(ix, iy, seed), hash2(ix + 1, iy, seed)
    c, d = hash2(ix, iy + 1, seed), hash2(ix + 1, iy + 1, seed)
    return (a + (b - a) * sx) + ((c + (d - c) * sx) - (a + (b - a) * sx)) * sy


def fbm(x, y, seed, octaves=4):
    total, amp, norm = 0.0, 0.5, 0.0
    for o in range(octaves):
        total += amp * value_noise(x, y, seed + o * 17)
        norm += amp
        x, y, amp = x * 2.03, y * 2.03, amp * 0.5
    return total / norm


def path_x(y):
    return 0.5 + 0.17 * math.sin(y * 5.0 + 0.6) + 0.05 * math.sin(y * 13.0)


def path_distance(x, y):
    dx = (0.17 * 5.0 * math.cos(y * 5.0 + 0.6) + 0.05 * 13.0 * math.cos(y * 13.0))
    return abs(x - path_x(y)) / math.sqrt(1.0 + dx * dx)


POND = (0.25, 0.3, 0.11)


def pond_distance(x, y):
    cx, cy, r = POND
    wobble = (fbm(x * 9, y * 9, 91, 2) - 0.5) * 0.06
    return math.hypot(x - cx, (y - cy) * 1.2) - r + wobble


def minimap_ground(x, y):
    n = fbm(x * 6, y * 6, 7)
    fine = value_noise(x * 40, y * 40, 3)
    grass = mix((60, 120, 50), (125, 175, 70), clamp01((n - 0.3) * 1.8))
    grass = shade(grass, 0.94 + 0.1 * fine)
    pd = path_distance(x, y) - 0.03 - (fbm(x * 12, y * 12, 41, 2) - 0.5) * 0.02
    if pd < 0.012:
        sand = shade((215, 185, 125), 0.92 + 0.12 * fine)
        edge = shade(sand, 0.8)
        t = clamp01((pd + 0.012) / 0.012)
        inside = mix(sand, edge, t * t)
        grass = mix(inside, grass, clamp01((pd - 0.008) / 0.004))
    w = pond_distance(x, y)
    if w < 0.02:
        water = mix((40, 110, 175), (75, 160, 210), clamp01(-w / 0.08))
        shore = (190, 175, 120)
        c = mix(shore, grass, clamp01(w / 0.02 * 2.0 - 1.0)) if w > 0 else mix(shore, water, clamp01(-w / 0.006))
        grass = c
    return grass


def paint_minimap(p):
    rng = random.Random(1234)
    trees = []
    for _ in range(4000):
        x, y = rng.random(), rng.random()
        if fbm(x * 4, y * 4, 55, 3) < 0.55:
            continue
        r = rng.uniform(0.022, 0.04)
        if path_distance(x, y) < 0.045 + r or pond_distance(x, y) < 0.02 + r:
            continue
        if any((x - tx) ** 2 + (y - ty) ** 2 < (0.6 * (r + tr)) ** 2 for tx, ty, tr in trees):
            continue
        trees.append((x, y, r))
    trees.sort(key=lambda t: t[1])
    for x, y, r in trees:
        p.fill(circle(x + 0.012, y + 0.016, r), (10, 30, 10), grad=0.0, opacity=0.45,
               bbox=(x - r, y - r, x + r + 0.02, y + r + 0.02))
    for x, y, r in trees:
        green = mix((22, 68, 32), (60, 120, 50), rng.random())
        bb = (x - r, y - r, x + r, y + r)
        p.fill(circle(x, y, r), green, outline=(15, 45, 20), width=1.6, grad=0.0, bbox=(x - r - 0.01, y - r - 0.01, x + r + 0.01, y + r + 0.01))
        p.fill(circle(x - r * 0.25, y - r * 0.25, r * 0.55), shade(green, 1.35), grad=0.0, opacity=0.8, bbox=bb)


# ---------------------------------------------------------------------------------------------

ICONS = [
    ("skills/sword.png", 128, paint_sword),
    ("skills/bow.png", 128, paint_bow),
    ("skills/fire.png", 128, paint_fire),
    ("skills/ice.png", 128, paint_ice),
    ("skills/shield.png", 128, paint_shield),
    ("skills/lightning.png", 128, paint_lightning),
    ("skills/heal.png", 128, paint_heal),
    ("skills/dash.png", 128, paint_dash),
    ("skills/ultimate.png", 128, paint_ultimate),
    ("menu/character.png", 128, paint_character),
    ("menu/backpack.png", 128, paint_backpack),
    ("menu/shop.png", 128, paint_shop),
    ("menu/dungeon.png", 128, paint_dungeon),
    ("menu/quests.png", 128, paint_quests),
    ("menu/friends.png", 128, paint_friends),
    ("side/settings.png", 128, paint_settings),
    ("side/mail.png", 128, paint_mail),
    ("side/map.png", 128, paint_map),
    ("hud/crystal.png", 64, paint_crystal),
    ("hud/coin.png", 64, paint_coin),
    ("hud/heart.png", 64, paint_heart),
    ("hud/mana.png", 64, paint_mana),
    ("hud/energy.png", 64, paint_energy),
]


def paint_ui_icons(dest: pathlib.Path):
    """Writes every UI image into dest (subfolders are created). Returns the written paths."""
    dest = pathlib.Path(dest)
    written = []
    for name, size, painter in ICONS:
        p = Painter(size)
        painter(p)
        p.save(dest / name)
        written.append(dest / name)
    p = Painter(256, background=portrait_background)
    paint_portrait(p)
    p.save(dest / "portrait.png")
    written.append(dest / "portrait.png")
    p = Painter(256, background=minimap_ground)
    paint_minimap(p)
    p.save(dest / "minimap.png")
    written.append(dest / "minimap.png")
    return written


def main():
    if len(sys.argv) != 2:
        print("usage: python3 -I tools/paint_ui_icons.py OUTPUT_FOLDER", file=sys.stderr)
        return 2
    start = time.perf_counter()
    written = paint_ui_icons(pathlib.Path(sys.argv[1]))
    print(f"wrote {len(written)} images to {sys.argv[1]} in {time.perf_counter() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
