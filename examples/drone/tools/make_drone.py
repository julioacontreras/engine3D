#!/usr/bin/env python3
"""Generates assets/drone/drone.glb: a spherical sentinel drone (original design inspired by
sci-fi survey drones), with procedural PBR textures and node animations.

Pure Python (no numpy/PIL): python3 tools/make_drone.py  (from examples/drone)

Model: glTF 2.0, Y up, front +Z, metres (body diameter 1.2 m).
Materials: painted hull (base color + ORM + normal 2048x1024), face plate (1024^2 set),
gunmetal (tiling ORM), emissive eye / LEDs / thrusters (KHR_materials_emissive_strength),
glossy black lenses.
Animated nodes (rigid parts): arm_L, arm_R, barrel_*, top_sensor.
Clips: Idle (loop, 4 s), Deploy (arms unfold, 1.6 s), Fire (alternating recoil, 0.8 s).
"""
import json
import math
import os
import random
import struct
import sys
import zlib

R = 0.6  # hull radius (m)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "drone", "drone.glb")
TEX_SCALE = 1 if "--small" not in sys.argv else 2  # --small: quarter-size textures for quick iterations

# ----------------------------------------------------------------------------------------------
# math helpers
# ----------------------------------------------------------------------------------------------

def mat_mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def ident():
    return [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]


def translate(x, y, z):
    m = ident()
    m[0][3], m[1][3], m[2][3] = x, y, z
    return m


def scale(x, y=None, z=None):
    y = x if y is None else y
    z = x if z is None else z
    m = ident()
    m[0][0], m[1][1], m[2][2] = x, y, z
    return m


def rot_x(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return [[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]]


def rot_y(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return [[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]]


def rot_z(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return [[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]


def chain(*ms):
    m = ident()
    for x in ms:
        m = mat_mul(m, x)
    return m


def xform_p(m, p):
    return tuple(m[i][0] * p[0] + m[i][1] * p[1] + m[i][2] * p[2] + m[i][3] for i in range(3))


def xform_n(m, n):
    # rotations, uniform scales and mirrors only: the linear part works for normals
    v = [m[i][0] * n[0] + m[i][1] * n[1] + m[i][2] * n[2] for i in range(3)]
    l = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2) or 1.0
    return (v[0] / l, v[1] / l, v[2] / l)


def norm2(x, y):
    l = math.hypot(x, y) or 1.0
    return x / l, y / l


def quat_axis(axis, deg):
    h = math.radians(deg) / 2
    s = math.sin(h)
    return [axis[0] * s, axis[1] * s, axis[2] * s, math.cos(h)]


def smoothstep(e0, e1, x):
    t = min(1.0, max(0.0, (x - e0) / (e1 - e0)))
    return t * t * (3 - 2 * t)


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------

class Mesh:
    """Primitives bucketed by material: material -> [positions, normals, uvs, indices]."""

    def __init__(self, name):
        self.name = name
        self.prims = {}

    def bucket(self, mat):
        return self.prims.setdefault(mat, [[], [], [], []])

    def add(self, mat, verts, tris, m=None):
        """verts: [(p, n, uv)], tris: [(a, b, c)]. Winding is fixed to face the normals."""
        m = m or ident()
        P, N, U, I = self.bucket(mat)
        base = len(P)
        for p, n, uv in verts:
            P.append(xform_p(m, p))
            N.append(xform_n(m, n))
            U.append(uv)
        for a, b, c in tris:
            pa, pb, pc = P[base + a], P[base + b], P[base + c]
            e1 = [pb[i] - pa[i] for i in range(3)]
            e2 = [pc[i] - pa[i] for i in range(3)]
            fn = (e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0])
            vn = [N[base + a][i] + N[base + b][i] + N[base + c][i] for i in range(3)]
            if fn[0] * vn[0] + fn[1] * vn[1] + fn[2] * vn[2] < 0:
                b, c = c, b
            I.extend((base + a, base + b, base + c))


def lathe(mesh, strips, m=None, segments=48, v_scale=1.0, flip_v=False):
    """Surface of revolution about +Y. strips: [(material, [(r, y), ...])]; each strip is smooth,
    strips meet at hard edges. Profile goes bottom -> outside -> top (outside on the right).
    u = angle / 2pi (0 at +Z), v = arc length * v_scale."""
    total = 0.0
    for _, pts in strips:
        for i in range(1, len(pts)):
            total += math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])
    s_acc = 0.0
    for mat, pts in strips:
        seg_n = []
        for i in range(1, len(pts)):
            dr, dy = pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]
            seg_n.append(norm2(dy, -dr))
        pn = []
        for i in range(len(pts)):
            a = seg_n[max(0, i - 1)]
            b = seg_n[min(len(seg_n) - 1, i)]
            pn.append(norm2(a[0] + b[0], a[1] + b[1]))
        svals = [s_acc]
        for i in range(1, len(pts)):
            s_acc += math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1])
            svals.append(s_acc)
        verts, tris = [], []
        cols = segments + 1
        for i, (r, y) in enumerate(pts):
            nr, ny = pn[i]
            v = svals[i] / total if total > 0 else 0
            v = (1 - v) if flip_v else v
            for j in range(cols):
                t = 2 * math.pi * j / segments
                st, ct = math.sin(t), math.cos(t)
                verts.append(((r * st, y, r * ct), (nr * st, ny, nr * ct), (j / segments, v * v_scale)))
        for i in range(len(pts) - 1):
            for j in range(segments):
                a, b = i * cols + j, i * cols + j + 1
                c, d = a + cols, b + cols
                # skip degenerate triangles at the axis
                if pts[i][0] > 1e-6 or pts[i + 1][0] > 1e-6:
                    if pts[i][0] > 1e-6:
                        tris.append((a, b, d))
                    if pts[i + 1][0] > 1e-6:
                        tris.append((a, d, c))
        mesh.add(mat, verts, tris, m)


def rounded_rect(w, h, r, per_corner=8):
    """Outline (counter-clockwise) and outward normals of a rounded rectangle centred at 0."""
    pts, nrm = [], []
    corners = [(w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)]
    for cx, cy, a0 in corners:
        for k in range(per_corner + 1):
            a = math.radians(a0 + 90 * k / per_corner)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
            nrm.append((math.cos(a), math.sin(a)))
    return pts, nrm


def rounded_box(mesh, mat, w, h, d, r, bevel, m=None, front_mat=None, back_mat=None, uv_rect=None):
    """Box with rounded vertical edges and chamfered front/back, extruded along +Z from z=0 to z=d.
    Front cap UVs map the outline's bounding box to [0,1] (v down)."""
    outer, onrm = rounded_rect(w, h, r)
    inner, _ = rounded_rect(w - 2 * bevel, h - 2 * bevel, max(r - bevel, 0.002))
    n = len(outer)
    # perimeter parameter for side UVs
    per = [0.0]
    for i in range(1, n + 1):
        a, b = outer[i - 1], outer[i % n]
        per.append(per[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))

    def strip(ring_a, za, ring_b, zb, nfun, m_):
        verts, tris = [], []
        for i in range(n + 1):
            k = i % n
            nn = nfun(k)
            verts.append(((ring_a[k][0], ring_a[k][1], za), nn, (per[i] / per[-1] * 4, za * 2)))
            verts.append(((ring_b[k][0], ring_b[k][1], zb), nn, (per[i] / per[-1] * 4, zb * 2)))
        for i in range(n):
            a, b, c, e = 2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3
            tris += [(a, c, e), (a, e, b)]
        mesh.add(m_, verts, tris, m)

    k45 = 1 / math.sqrt(2)
    strip(outer, bevel, outer, d - bevel, lambda k: (onrm[k][0], onrm[k][1], 0.0), mat)
    strip(outer, d - bevel, inner, d, lambda k: (onrm[k][0] * k45, onrm[k][1] * k45, k45), mat)
    strip(inner, 0.0, outer, bevel, lambda k: (onrm[k][0] * k45, onrm[k][1] * k45, -k45), mat)

    def cap(z, nz, m_):
        verts = [((0, 0, z), (0, 0, nz), (0.5, 0.5))]
        for x, y in inner:
            u = (x + w / 2) / w
            v = 0.5 - y / h
            if uv_rect:
                u = uv_rect[0] + u * uv_rect[2]
                v = uv_rect[1] + v * uv_rect[3]
            verts.append(((x, y, z), (0, 0, nz), (u, v)))
        tris = [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)]
        mesh.add(m_, verts, tris, m)

    cap(d, 1.0, front_mat or mat)
    cap(0.0, -1.0, back_mat or mat)


def sphere(mesh, mat, r, m=None, rings=64, segments=128, flip_v=True):
    pts = [(r * math.sin(math.pi * i / rings), -r * math.cos(math.pi * i / rings)) for i in range(rings + 1)]
    lathe(mesh, [(mat, pts)], m, segments=segments, flip_v=flip_v)


def dome(r, h, y0, n=10):
    """Profile of a spherical cap of base radius r and height h sitting at y0 (outside -> axis)."""
    return [(r * math.cos(math.pi / 2 * i / n), y0 + h * math.sin(math.pi / 2 * i / n)) for i in range(n + 1)]


# ----------------------------------------------------------------------------------------------
# textures (pure python)
# ----------------------------------------------------------------------------------------------

def png_bytes(w, h, rows):
    """rows: list of bytearrays (RGB, w*3 each)."""
    raw = b"".join(b"\x00" + bytes(r) for r in rows)

    def chunk(t, data):
        return struct.pack(">I", len(data)) + t + data + struct.pack(">I", zlib.crc32(t + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


class Noise:
    """Tileable fbm value noise sampled on a w x h image."""

    def __init__(self, w, h, cells, octaves, seed, tile_x=True):
        rng = random.Random(seed)
        self.layers = []
        for o in range(octaves):
            cx, cy = cells[0] * 2 ** o, cells[1] * 2 ** o
            grid = [[rng.random() for _ in range(cx + 1)] for _ in range(cy + 1)]
            if tile_x:
                for row in grid:
                    row[cx] = row[0]
            self.layers.append((cx, cy, grid, 0.5 ** o))
        self.norm = sum(l[3] for l in self.layers)

    def at(self, u, v):
        s = 0.0
        for cx, cy, g, amp in self.layers:
            x, y = u * cx, v * cy
            ix, iy = int(x), int(y)
            ix = min(ix, cx - 1)
            iy = min(iy, cy - 1)
            fx, fy = x - ix, y - iy
            fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
            r0, r1 = g[iy], g[iy + 1]
            a = r0[ix] + (r0[ix + 1] - r0[ix]) * fx
            b = r1[ix] + (r1[ix + 1] - r1[ix]) * fx
            s += (a + (b - a) * fy) * amp
        return s / self.norm


def scratch_mask(w, h, count, seed, max_len, region=None, wrap=True):
    rng = random.Random(seed)
    mask = bytearray(w * h)
    for _ in range(count):
        x, y = rng.random() * w, rng.random() * h
        if region and not region(x / w, y / h):
            continue
        a = rng.random() * math.pi
        if rng.random() < 0.6:
            a = rng.gauss(0.0, 0.35)  # mostly horizontal-ish wear
        length = rng.random() ** 2 * max_len + 3
        steps = int(length)
        dx, dy = math.cos(a), math.sin(a)
        bend = rng.gauss(0, 0.004)
        for s in range(steps):
            xi, yi = int(x) % w if wrap else int(x), int(y)
            if 0 <= yi < h and 0 <= xi < w:
                mask[yi * w + xi] = 255
            x += dx
            y += dy
            dx, dy = dx - dy * bend, dy + dx * bend
    return mask


def height_to_normal(hgt, w, h, texel_x, texel_y, wrap_x=True):
    rows = []
    for y in range(h):
        row = bytearray(w * 3)
        ym, yp = max(0, y - 1), min(h - 1, y + 1)
        tx = texel_x(y)
        ty = texel_y
        for x in range(w):
            xm = (x - 1) % w if wrap_x else max(0, x - 1)
            xp = (x + 1) % w if wrap_x else min(w - 1, x + 1)
            dx = (hgt[y * w + xp] - hgt[y * w + xm]) / (2 * tx)
            dy = (hgt[yp * w + x] - hgt[ym * w + x]) / (2 * ty)
            nx, ny, nz = -dx, dy, 1.0  # image y down; green = up (glTF / OpenGL convention)
            l = math.sqrt(nx * nx + ny * ny + 1.0)
            i = x * 3
            row[i] = int((nx / l * 0.5 + 0.5) * 255 + 0.5)
            row[i + 1] = int((ny / l * 0.5 + 0.5) * 255 + 0.5)
            row[i + 2] = int((nz / l * 0.5 + 0.5) * 255 + 0.5)
        rows.append(row)
    return rows


def lin_to_srgb(c):
    c = min(1.0, max(0.0, c))
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def hull_textures():
    """Equirectangular hull: u = angle around Y (0 = +Z front), v = 0 top .. 1 bottom."""
    W, H = 2048 // TEX_SCALE, 1024 // TEX_SCALE
    print(f"  hull textures {W}x{H} ...", flush=True)
    lat_seams = [0.13, 0.31, 0.69, 0.87]          # latitude panel joints (equator is the belt)
    lon_bands = [(0.13, 0.31, 8, 0.0), (0.31, 0.5, 12, 0.5), (0.5, 0.69, 12, 0.0), (0.69, 0.87, 8, 0.5)]
    groove_hw = 0.0025                            # groove half width (m)
    grime = Noise(W, H, (16, 8), 5, 11)
    paint_var = Noise(W, H, (6, 3), 3, 12)
    wear_n = Noise(W, H, (40, 20), 3, 13)
    scr = scratch_mask(W, H, 260 // TEX_SCALE, 14, 40 // TEX_SCALE)
    hgt = [0.0] * (W * H)
    base_rows, orm_rows = [], []
    for y in range(H):
        v = (y + 0.5) / H
        phi = math.pi * v
        sinp = max(math.sin(phi), 0.02)
        circ = 2 * math.pi * R * sinp
        brow, orow = bytearray(W * 3), bytearray(W * 3)
        # latitude seam distance (m) for this row
        d_lat = min(abs(v - s) * math.pi * R for s in lat_seams)
        band = None
        for b0, b1, cnt, off in lon_bands:
            if b0 <= v < b1:
                band = (cnt, off, b0, b1)
        rivet_row = any(abs(abs(v - s) * math.pi * R - 0.012) < 0.0035 for s in lat_seams)
        vent_row = 0.36 < v < 0.46
        for x in range(W):
            u = (x + 0.5) / W
            d = d_lat
            cell_u = 0.0
            if band:
                cnt, off, b0, b1 = band
                f = u * cnt + off
                du = abs(f - round(f)) / cnt
                d = min(d, du * circ)
                cell_u = f
            # height: grooves, rivets, vents
            hv = 0.0
            g = 1.0 - smoothstep(groove_hw * 0.4, groove_hw, d)
            hv -= 0.0016 * g
            if rivet_row and band is None or rivet_row:
                spacing = 0.045
                along = (u * circ) % spacing
                if abs(along - spacing / 2) < 0.0035:
                    rr = math.hypot(along - spacing / 2, (min(abs(abs(v - s) * math.pi * R - 0.012) for s in lat_seams)))
                    if rr < 0.0035:
                        hv += 0.0012 * math.sqrt(max(0.0, 1 - (rr / 0.0035) ** 2))
            vent = False
            if vent_row and 0.40 < u < 0.60:      # rear vent grille
                ly = (v - 0.36) * math.pi * R
                if abs(u - 0.5) * circ < 0.11:
                    slot = (ly % 0.012)
                    if 0.003 < slot < 0.009:
                        hv -= 0.003
                        vent = True
            hgt[y * W + x] = hv
            # colour
            halo = 1.0 - smoothstep(0.0, 0.02, d)
            gn = grime.at(u, v)
            pv = paint_var.at(u, v)
            dirt = max(0.0, gn - 0.45) * 1.6 + halo * 0.35 + (0.25 if v > 0.75 else 0.0) * gn
            dirt = min(1.0, dirt + (0.5 if vent else 0.0))
            # accent panels: a darker warm-grey panel every few cells in the upper/lower bands
            accent = band is not None and band[0] == 8 and int(math.floor(cell_u)) % 4 == 1
            base = (0.70, 0.68, 0.63) if not accent else (0.36, 0.34, 0.31)
            base = tuple(c * (0.94 + 0.1 * pv) for c in base)
            col = tuple(c * (1 - 0.55 * dirt) + 0.05 * dirt for c in base)
            # edge wear near grooves + scratches -> bare metal
            if scr[y * W + x] and d >= 0.006:
                col = tuple(min(1.0, c * 1.12) for c in col)
                dirt = min(1.0, dirt + 0.25)
            wear = d < 0.006 and wear_n.at(u, v) > 0.66
            if wear:
                col = (0.55, 0.55, 0.56)
                metal, rough = 1.0, 0.42
            else:
                metal, rough = 0.0, 0.26 + 0.35 * dirt + 0.05 * pv
            ao = 1.0 - 0.75 * g - 0.25 * halo - (0.5 if vent else 0.0)
            i = x * 3
            brow[i] = int(lin_to_srgb(col[0]) * 255 + 0.5)
            brow[i + 1] = int(lin_to_srgb(col[1]) * 255 + 0.5)
            brow[i + 2] = int(lin_to_srgb(col[2]) * 255 + 0.5)
            orow[i] = int(max(0.0, ao) * 255)
            orow[i + 1] = int(min(1.0, rough) * 255)
            orow[i + 2] = int(metal * 255)
        base_rows.append(brow)
        orm_rows.append(orow)
    nrm = height_to_normal(hgt, W, H, lambda y: 2 * math.pi * R * max(math.sin(math.pi * (y + 0.5) / H), 0.05) / W,
                           math.pi * R / H)
    return [png_bytes(W, H, base_rows), png_bytes(W, H, orm_rows), png_bytes(W, H, nrm)]


# seven-segment glyphs: segments a b c d e f g
SEG = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd", "6": "afgedc",
       "7": "abc", "8": "abcdefg", "9": "abcdfg", "-": "g"}


def in_glyph(ch, x, y, w, h, t):
    """Stencil seven-segment glyph in box [0,w]x[0,h] (y up), stroke t, with stencil gaps."""
    gap = t * 0.6
    segs = {
        "a": (gap, h - t, w - gap, h), "g": (gap, h / 2 - t / 2, w - gap, h / 2 + t / 2), "d": (gap, 0, w - gap, t),
        "f": (0, h / 2 + gap / 2, t, h - gap), "b": (w - t, h / 2 + gap / 2, w, h - gap),
        "e": (0, gap, t, h / 2 - gap / 2), "c": (w - t, gap, w, h / 2 - gap / 2),
    }
    for s in SEG.get(ch, ""):
        x0, y0, x1, y1 = segs[s]
        if x0 <= x <= x1 and y0 <= y <= y1:
            return True
    return False


PLATE_W, PLATE_H = 0.62, 0.50
EYE_POS = (-0.12, 0.075)
SENSORS = [(0.13, 0.125, 0.026), (0.205, 0.07, 0.018)]
LED_POS = (0.215, 0.165)


def plate_textures():
    S = 1024 // TEX_SCALE
    print(f"  face plate textures {S}x{S} ...", flush=True)
    grime = Noise(S, S, (8, 8), 4, 21, tile_x=False)
    wear_n = Noise(S, S, (32, 32), 3, 22, tile_x=False)
    scr = scratch_mask(S, S, 70 // TEX_SCALE, 23, 30 // TEX_SCALE, wrap=False)
    texel = PLATE_W / S
    hgt = [0.0] * (S * S)
    base_rows, orm_rows = [], []
    for py in range(S):
        brow, orow = bytearray(S * 3), bytearray(S * 3)
        for px in range(S):
            u, v = (px + 0.5) / S, (py + 0.5) / S
            x = (u - 0.5) * PLATE_W
            y = (0.5 - v) * PLATE_H
            hv = 0.0
            # inset border groove
            ex = PLATE_W / 2 - abs(x)
            ey = PLATE_H / 2 - abs(y)
            edge = min(ex, ey)
            g = 1 - smoothstep(0.0012, 0.0025, abs(edge - 0.028))
            # divider groove under the eye row
            hv -= 0.0012 * g
            # corner screws
            for sx in (-1, 1):
                for sy in (-1, 1):
                    rr = math.hypot(x - sx * (PLATE_W / 2 - 0.045), y - sy * (PLATE_H / 2 - 0.045))
                    if rr < 0.009:
                        hv += 0.0015 * math.sqrt(1 - (rr / 0.009) ** 2)
                        if abs(x - sx * (PLATE_W / 2 - 0.045)) < 0.0012:
                            hv -= 0.0012
            # speaker grille, lower left
            grille = False
            if -0.255 < x < -0.03 and -0.215 < y < -0.055:
                cx, cy = (x + 0.255) % 0.016 - 0.008, (y + 0.215) % 0.016 - 0.008
                if math.hypot(cx, cy) < 0.0045:
                    hv -= 0.002
                    grille = True
            hgt[py * S + px] = hv
            # markings: designation "07" (stencil, white paint) lower right, small label bars
            paint = False
            gx, gy, gw, gh = 0.045, -0.205, 0.07, 0.13
            for k, ch in enumerate("07"):
                if in_glyph(ch, x - (gx + k * (gw + 0.022)), y - gy, gw, gh, 0.017):
                    paint = True
            label = 0.04 < x < 0.24 and any(abs(y - ly) < 0.0035 for ly in (-0.035, -0.047)) and ((x * 180) % 3 < 2.3)
            hazard = 0.255 < x < 0.285 and -0.21 < y < -0.06 and ((x + y) * 70) % 2 < 1
            gn = grime.at(u, v)
            dirt = min(1.0, max(0.0, gn - 0.4) * 1.5 + 0.4 * g)
            if paint or label:
                col = (0.80, 0.78, 0.72)
                rough = 0.5
            elif hazard:
                col = (0.75, 0.38, 0.05)
                rough = 0.5
            else:
                col = (0.045, 0.042, 0.04)
                rough = 0.34
            col = tuple(c * (1 - 0.5 * dirt) + 0.03 * dirt for c in col)
            rough = min(1.0, rough + 0.3 * dirt)
            metal = 0.0
            if scr[py * S + px] or (edge < 0.012 and wear_n.at(u, v) > 0.6):
                col, metal, rough = (0.5, 0.48, 0.46), 1.0, 0.4
            ao = 1 - 0.7 * g - (0.6 if grille else 0)
            i = px * 3
            brow[i:i + 3] = bytes(int(lin_to_srgb(c) * 255 + 0.5) for c in col)
            orow[i], orow[i + 1], orow[i + 2] = int(max(0, ao) * 255), int(rough * 255), int(metal * 255)
        base_rows.append(brow)
        orm_rows.append(orow)
    nrm = height_to_normal(hgt, S, S, lambda y: texel, PLATE_H / S, wrap_x=False)
    return [png_bytes(S, S, base_rows), png_bytes(S, S, orm_rows), png_bytes(S, S, nrm)]


def metal_texture():
    S = 512 // TEX_SCALE
    print(f"  gunmetal ORM {S}x{S} ...", flush=True)
    n = Noise(S, S, (8, 8), 5, 31)
    brushed = Noise(S, S, (2, 64), 2, 32)
    scr = scratch_mask(S, S, 200 // TEX_SCALE, 33, 30 // TEX_SCALE)
    rows = []
    for y in range(S):
        row = bytearray(S * 3)
        for x in range(S):
            u, v = (x + 0.5) / S, (y + 0.5) / S
            r = 0.32 + 0.25 * n.at(u, v) + 0.08 * brushed.at(u, v)
            if scr[y * S + x]:
                r = 0.18
            row[x * 3] = 255
            row[x * 3 + 1] = int(min(1, r) * 255)
            row[x * 3 + 2] = 255
        rows.append(row)
    return [png_bytes(S, S, rows)]


# ----------------------------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------------------------

MATERIALS = [
    # name, base color (linear), metallic, roughness, emissive, strength, textures
    ("hull_paint", (1, 1, 1), 1.0, 1.0, None, 0, "hull"),
    ("face_plate", (1, 1, 1), 1.0, 1.0, None, 0, "plate"),
    ("gunmetal", (0.045, 0.043, 0.042), 0.9, 1.0, None, 0, "metal"),
    ("eye_glow", (0.02, 0.02, 0.02), 0.0, 0.3, (0.35, 0.72, 1.0), 90.0, None),
    ("lens_black", (0.008, 0.008, 0.01), 0.0, 0.04, None, 0, None),
    ("led_red", (0.05, 0.0, 0.0), 0.0, 0.3, (1.0, 0.08, 0.03), 30.0, None),
    ("thruster_glow", (0.02, 0.02, 0.02), 0.0, 0.5, (0.45, 0.75, 1.0), 12.0, None),
    ("bore", (0.01, 0.01, 0.01), 0.0, 0.85, None, 0, None),
    ("rubber", (0.025, 0.025, 0.025), 0.0, 0.75, None, 0, None),
]
MI = {m[0]: i for i, m in enumerate(MATERIALS)}
FRONT = rot_x(90)  # lathe axis +Y -> +Z


def build():
    nodes = []  # dicts: name, mesh (Mesh or None), translation, rotation, children

    def node(name, mesh=None, t=(0, 0, 0), r=(0, 0, 0, 1), children=None):
        nodes.append({"name": name, "mesh": mesh, "t": list(t), "r": list(r), "children": children or []})
        return len(nodes) - 1

    # --- hull ------------------------------------------------------------------------------
    hull = Mesh("hull")
    sphere(hull, "hull_paint", R)
    # equatorial belt (gunmetal band)
    lathe(hull, [("gunmetal", [(R - 0.006, -0.032), (R + 0.012, -0.026), (R + 0.012, 0.026), (R - 0.006, 0.032)])],
          segments=128, v_scale=4)
    # shoulder mounts (left/right)
    for sx in (-1, 1):
        lathe(hull, [("gunmetal", [(0.15, 0.0), (0.15, 0.035), (0.13, 0.05), (0.0, 0.05)])],
              chain(translate(sx * (R - 0.04), 0, 0), rot_z(-90 * sx)), segments=48)
    # ventral thruster: collar, nozzle bell, glowing core
    lathe(hull, [("gunmetal", [(0.17, 0.0), (0.17, -0.03), (0.15, -0.045)]),
                 ("gunmetal", [(0.15, -0.045), (0.12, -0.05), (0.11, -0.09), (0.13, -0.13), (0.125, -0.135)]),
                 ("bore", [(0.125, -0.135), (0.1, -0.1), (0.085, -0.08)]),
                 ("thruster_glow", [(0.085, -0.08), (0.0, -0.075)])],
          translate(0, -R + 0.03, 0), segments=64, v_scale=4)
    # rear thrusters (pointing -Z)
    for sx in (-1, 1):
        lathe(hull, [("gunmetal", [(0.07, 0.0), (0.07, 0.04), (0.06, 0.05), (0.055, 0.09), (0.05, 0.092)]),
                     ("bore", [(0.05, 0.092), (0.04, 0.06)]),
                     ("thruster_glow", [(0.04, 0.06), (0.0, 0.06)])],
              chain(translate(sx * 0.16, -0.12, -R + 0.07), rot_x(-90 - 12), rot_z(sx * -8)), segments=40, v_scale=4)
    hull_node = node("hull", hull)

    # --- face plate + eye + sensors ------------------------------------------------------------
    face = Mesh("face")
    z0, z1 = 0.38, 0.635
    rounded_box(face, "face_plate", PLATE_W, PLATE_H, z1 - z0, 0.075, 0.012, translate(0, 0, z0))
    ex, ey = EYE_POS
    # main eye: bezel, inner cone, glowing iris, black glossy lens dome
    lathe(face, [("gunmetal", [(0.105, -0.01), (0.105, 0.025)]),
                 ("gunmetal", [(0.105, 0.025), (0.097, 0.035)]),
                 ("gunmetal", [(0.097, 0.035), (0.074, 0.035)]),
                 ("gunmetal", [(0.074, 0.035), (0.068, 0.005), (0.064, -0.006)]),
                 ("eye_glow", [(0.064, -0.006), (0.034, -0.006)]),
                 ("lens_black", dome(0.034, 0.022, -0.006, 12))],
          chain(translate(ex, ey, z1), FRONT), segments=72, v_scale=4)
    # aperture ring (rubber) between bezel and iris
    lathe(face, [("rubber", [(0.07, 0.0), (0.07, 0.006), (0.064, 0.008)])], chain(translate(ex, ey, z1), FRONT), segments=72)
    for sx_, sy_, sr in SENSORS:
        lathe(face, [("gunmetal", [(sr + 0.01, -0.01), (sr + 0.01, 0.014), (sr + 0.004, 0.02), (sr, 0.02)]),
                     ("bore", [(sr, 0.02), (sr * 0.9, 0.004)]),
                     ("lens_black", dome(sr * 0.9, sr * 0.45, 0.004, 8))],
              chain(translate(sx_, sy_, z1), FRONT), segments=40, v_scale=4)
    lathe(face, [("gunmetal", [(0.014, -0.01), (0.014, 0.008)]), ("led_red", dome(0.009, 0.007, 0.008, 6))],
          chain(translate(LED_POS[0], LED_POS[1], z1), FRONT), segments=24)
    face_node = node("face", face)

    # --- top sensor (rotating) ---------------------------------------------------------------
    top = Mesh("top_sensor")
    lathe(top, [("gunmetal", [(0.1, -0.04), (0.1, 0.01), (0.085, 0.025)]),
                ("gunmetal", [(0.085, 0.025)] + dome(0.075, 0.05, 0.025, 10)[1:])], segments=48, v_scale=4)
    rounded_box(top, "gunmetal", 0.03, 0.06, 0.12, 0.01, 0.004, chain(translate(0, 0.06, -0.15)))
    lathe(top, [("gunmetal", [(0.008, 0.0), (0.008, 0.22)]), ("led_red", dome(0.012, 0.012, 0.22, 6))],
          translate(0.04, 0.04, -0.03), segments=12)
    lathe(top, [("lens_black", dome(0.016, 0.01, 0.0, 6))], chain(translate(0, 0.045, 0.07), rot_x(70)), segments=24)
    top_node = node("top_sensor", top, t=(0, R - 0.02, -0.05))

    # --- weapon arms -------------------------------------------------------------------------
    arm_nodes = []
    barrel_nodes = {}
    for side, sx in (("L", -1), ("R", 1)):
        arm = Mesh(f"arm_{side}")
        # hinge drum along X
        lathe(arm, [("gunmetal", [(0.0, -0.06), (0.085, -0.06), (0.095, -0.05), (0.095, 0.05), (0.085, 0.06), (0.0, 0.06)])],
              chain(translate(sx * 0.07, 0, 0), rot_z(90)), segments=40, v_scale=4)
        # housing
        rounded_box(arm, "gunmetal", 0.17, 0.33, 0.50, 0.05, 0.015, translate(sx * 0.13, 0, -0.16))
        # top rail + side armour plate (painted like the hull)
        rounded_box(arm, "gunmetal", 0.06, 0.03, 0.3, 0.01, 0.005, translate(sx * 0.13, 0.175, -0.05))
        # muzzle shroud collar
        rounded_box(arm, "rubber", 0.15, 0.30, 0.03, 0.04, 0.006, translate(sx * 0.13, 0, 0.34))
        arm_n = node(f"arm_{side}", arm, t=(sx * (R - 0.02), 0, 0))
        for b_name, by in (("top", 0.08), ("bottom", -0.08)):
            br = Mesh(f"barrel_{side}_{b_name}")
            lathe(br, [("gunmetal", [(0.0, 0.0), (0.045, 0.0)]),
                       ("gunmetal", [(0.045, 0.0), (0.045, 0.07), (0.035, 0.08)]),
                       ("gunmetal", [(0.03, 0.08), (0.03, 0.15), (0.034, 0.155), (0.034, 0.17), (0.03, 0.175),
                                     (0.03, 0.2), (0.034, 0.205), (0.034, 0.22), (0.03, 0.225), (0.03, 0.36)]),
                       ("gunmetal", [(0.03, 0.36), (0.042, 0.365), (0.042, 0.45), (0.038, 0.46)]),
                       ("gunmetal", [(0.038, 0.46), (0.02, 0.46)]),
                       ("bore", [(0.02, 0.46), (0.02, 0.39), (0.0, 0.39)])],
                  FRONT, segments=40, v_scale=4)
            # muzzle brake ports
            for k in range(3):
                rounded_box(br, "bore", 0.088, 0.012, 0.014, 0.004, 0.002, translate(0, 0, 0.38 + k * 0.024))
            bn = node(f"barrel_{side}_{b_name}", br, t=(sx * 0.13, by, 0.30))
            nodes[arm_n]["children"].append(bn)
            barrel_nodes[(side, b_name)] = bn
        arm_nodes.append(arm_n)

    root = node("Drone", None, children=[hull_node, face_node, top_node] + arm_nodes)

    # --- animations --------------------------------------------------------------------------
    anims = []
    # Idle: arms sway a little, top sensor turns, barrels rest
    t = [i * 0.25 for i in range(17)]
    idle = []
    for an, sx in zip(arm_nodes, (-1, 1)):
        idle.append((an, "rotation", t, [quat_axis((1, 0, 0), 3.0 * math.sin(2 * math.pi * k / 4 + (sx > 0) * 0.8)) for k in t]))
    idle.append((top_node, "rotation", t, [quat_axis((0, 1, 0), 30 * math.sin(2 * math.pi * k / 4)) for k in t]))
    anims.append(("Idle", idle))
    # Deploy: arms swing up from stowed (barrels down) with overshoot; sensor snaps forward
    td = [0, 0.3, 0.9, 1.2, 1.4, 1.6]
    ang = [95, 95, -8, 3, -1, 0]
    dep = [(an, "rotation", td, [quat_axis((1, 0, 0), a) for a in ang]) for an in arm_nodes]
    for (side, b), bn in barrel_nodes.items():
        base = nodes[bn]["t"]
        tz = [-0.12, -0.12, -0.12, 0.0, 0.0, 0.0]
        dep.append((bn, "translation", td, [[base[0], base[1], base[2] + z] for z in tz]))
    anims.append(("Deploy", dep))
    # Fire: alternating recoil, top barrels then bottom
    tf = [0, 0.05, 0.25, 0.4, 0.45, 0.65, 0.8]
    fire = []
    for (side, b), bn in barrel_nodes.items():
        base = nodes[bn]["t"]
        rec = [0, -0.07, 0, 0, 0, 0, 0] if b == "top" else [0, 0, 0, 0, -0.07, 0, 0]
        fire.append((bn, "translation", tf, [[base[0], base[1], base[2] + z] for z in rec]))
    for an in arm_nodes:
        fire.append((an, "rotation", tf, [quat_axis((1, 0, 0), a) for a in (0, -2, 0, 0, -2, 0, 0)]))
    anims.append(("Fire", fire))
    return nodes, root, anims


# ----------------------------------------------------------------------------------------------
# GLB writer
# ----------------------------------------------------------------------------------------------

def write_glb(nodes, root, anims, textures):
    buf = bytearray()
    views, accessors = [], []

    def add_view(data, target=None):
        while len(buf) % 4:
            buf.append(0)
        off = len(buf)
        buf.extend(data)
        v = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target:
            v["target"] = target
        views.append(v)
        return len(views) - 1

    def add_acc(fmt, ctype, typ, values, count, target=None, minmax=None):
        data = struct.pack("<" + fmt * len(values), *values)
        a = {"bufferView": add_view(data, target), "componentType": ctype, "count": count, "type": typ}
        if minmax:
            a["min"], a["max"] = minmax
        accessors.append(a)
        return len(accessors) - 1

    gl_meshes = []
    mesh_index = {}
    for i, n in enumerate(nodes):
        m = n["mesh"]
        if not m:
            continue
        prims = []
        for mat, (P, N, U, I) in m.prims.items():
            if not I:
                continue
            flatP = [c for p in P for c in p]
            mn = [min(p[k] for p in P) for k in range(3)]
            mx = [max(p[k] for p in P) for k in range(3)]
            pa = add_acc("f", 5126, "VEC3", flatP, len(P), 34962, (mn, mx))
            na = add_acc("f", 5126, "VEC3", [c for p in N for c in p], len(N), 34962)
            ua = add_acc("f", 5126, "VEC2", [c for p in U for c in p], len(U), 34962)
            big = len(P) > 65535
            ia = add_acc("I" if big else "H", 5125 if big else 5123, "SCALAR", I, len(I), 34963)
            prims.append({"attributes": {"POSITION": pa, "NORMAL": na, "TEXCOORD_0": ua}, "indices": ia,
                          "material": MI[mat]})
        gl_meshes.append({"name": m.name, "primitives": prims})
        mesh_index[i] = len(gl_meshes) - 1

    images = []
    for name, pngs in textures.items():
        for k, data in enumerate(pngs):
            images.append({"name": f"{name}_{k}", "bufferView": add_view(data), "mimeType": "image/png"})
    img_idx = {}
    idx = 0
    for name, pngs in textures.items():
        img_idx[name] = list(range(idx, idx + len(pngs)))
        idx += len(pngs)
    gl_textures = [{"source": i, "sampler": 0} for i in range(len(images))]

    materials = []
    for name, col, metal, rough, emis, strength, tex in MATERIALS:
        pbr = {"baseColorFactor": [col[0], col[1], col[2], 1.0], "metallicFactor": metal, "roughnessFactor": rough}
        mat = {"name": name, "pbrMetallicRoughness": pbr}
        if tex in ("hull", "plate"):
            b, orm, nrm = img_idx[tex]
            pbr["baseColorTexture"] = {"index": b}
            pbr["metallicRoughnessTexture"] = {"index": orm}
            mat["occlusionTexture"] = {"index": orm, "strength": 1.0}
            mat["normalTexture"] = {"index": nrm, "scale": 1.0}
        elif tex == "metal":
            pbr["metallicRoughnessTexture"] = {"index": img_idx["metal"][0]}
        if emis:
            mat["emissiveFactor"] = list(emis)
            mat["extensions"] = {"KHR_materials_emissive_strength": {"emissiveStrength": strength}}
        materials.append(mat)

    gl_nodes = []
    for i, n in enumerate(nodes):
        g = {"name": n["name"]}
        if any(n["t"]):
            g["translation"] = n["t"]
        if n["r"] != [0, 0, 0, 1]:
            g["rotation"] = n["r"]
        if i in mesh_index:
            g["mesh"] = mesh_index[i]
        if n["children"]:
            g["children"] = n["children"]
        gl_nodes.append(g)

    gl_anims = []
    for name, channels in anims:
        samplers, chans = [], []
        for node_i, path, times, values in channels:
            ti = add_acc("f", 5126, "SCALAR", times, len(times), None, ([min(times)], [max(times)]))
            flat = [c for v in values for c in v]
            oi = add_acc("f", 5126, "VEC4" if path == "rotation" else "VEC3", flat, len(values))
            samplers.append({"input": ti, "output": oi, "interpolation": "LINEAR"})
            chans.append({"sampler": len(samplers) - 1, "target": {"node": node_i, "path": path}})
        gl_anims.append({"name": name, "samplers": samplers, "channels": chans})

    while len(buf) % 4:
        buf.append(0)
    gltf = {
        "asset": {"version": "2.0", "generator": "make_drone.py"},
        "extensionsUsed": ["KHR_materials_emissive_strength"],
        "scene": 0, "scenes": [{"name": "Drone", "nodes": [root]}],
        "nodes": gl_nodes, "meshes": gl_meshes, "materials": materials,
        "textures": gl_textures, "images": images,
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
        "animations": gl_anims, "accessors": accessors, "bufferViews": views,
        "buffers": [{"byteLength": len(buf)}],
    }
    js = json.dumps(gltf, separators=(",", ":")).encode()
    while len(js) % 4:
        js += b" "
    out = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(buf))
    out += struct.pack("<II", len(js), 0x4E4F534A) + js
    out += struct.pack("<II", len(buf), 0x004E4942) + bytes(buf)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "wb") as f:
        f.write(out)
    tris = sum(len(I) // 3 for n in nodes if n["mesh"] for (_, _, _, I) in n["mesh"].prims.values())
    print(f"wrote {os.path.normpath(OUT)}: {len(out) / 1e6:.1f} MB, {tris} triangles, "
          f"{len(gl_meshes)} meshes, {len(materials)} materials, clips {[a[0] for a in anims]}")


def main():
    print("building geometry ...", flush=True)
    nodes, root, anims = build()
    print("generating textures ...", flush=True)
    textures = {"hull": hull_textures(), "plate": plate_textures(), "metal": metal_texture()}
    write_glb(nodes, root, anims, textures)


if __name__ == "__main__":
    main()
