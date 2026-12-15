#!/usr/bin/env python3
"""Generates assets/models/reference-3/: a futuristic sci-fi metal building (building.glb), traced
from the side-view sketch reference-3-sketch.png, and a wide floor for its viewer scene (ground.glb).

Pure Python: python3 -I tools/make_reference_3.py  (from examples/hello)

glTF 2.0, Y up, metres. The sketch's side view is the XY plane (its right is +X); depth is Z.
About 16 m long and 15 m tall.
"""
import json
import math
import os
import random
import struct
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_reference_2 import Mesh, lathe, normalize, translate, write_glb  # noqa: E402

TILE = 4.0  # metres covered by one repeat of the metal textures

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "models", "reference-3")

PX = 0.02  # metres per sketch pixel
CX, GY = 546, 862  # sketch x of the building's centre, sketch y of the ground line

MATERIALS = {
    # name: base color factor (linear), metallic, roughness, emissive, strength, texture set
    # Textured materials multiply these factors with the plated-metal textures.
    "hull": ((0.86, 0.87, 0.89), 0.72, 1.1, None, 0, "plates"),
    "panel": ((0.62, 0.64, 0.67), 0.72, 1.2, None, 0, "plates"),
    "dark": ((0.16, 0.165, 0.175), 1.0, 1.05, None, 0, "plates"),
    "glass": ((0.01, 0.012, 0.016), 0.0, 0.03, None, 0, None),
    "window": ((0.2, 0.23, 0.28), 0.0, 0.08, (0.55, 0.72, 0.95), 1.8, None),
    "light": ((0.05, 0.08, 0.1), 0.0, 0.3, (0.4, 0.85, 1.0), 25.0, None),
    "beacon": ((0.1, 0.02, 0.02), 0.0, 0.3, (1.0, 0.15, 0.08), 40.0, None),
}
BEVEL = 0.07  # chamfer on the edges of the big volumes (m)


def P(x, y):
    """Sketch pixel -> metres in the side plane."""
    return ((x - CX) * PX, (GY - y) * PX)


def _inset(poly, s, b):
    """Convex polygon offset inward by b, or None when it collapses."""
    n = len(poly)
    lines = []
    for i in range(n):
        (ax, ay), (bx, by) = poly[i], poly[(i + 1) % n]
        nx, ny = normalize((s * (by - ay), -s * (bx - ax), 0))[:2]
        lines.append((nx, ny, nx * ax + ny * ay - b))
    out = []
    for i in range(n):
        (n1x, n1y, c1), (n2x, n2y, c2) = lines[i - 1], lines[i]
        det = n1x * n2y - n1y * n2x
        if abs(det) < 1e-9:
            return None
        out.append(((c1 * n2y - c2 * n1y) / det, (n1x * c2 - n2x * c1) / det))
    for i in range(n):  # every edge must keep its direction
        oa, ob = poly[i], poly[(i + 1) % n]
        ia, ib = out[i], out[(i + 1) % n]
        if (ob[0] - oa[0]) * (ib[0] - ia[0]) + (ob[1] - oa[1]) * (ib[1] - ia[1]) <= 0:
            return None
    return out


def prism(mesh, mat, poly, z0, z1, cap_mat=None, bevel=0.0):
    """Convex polygon in XY (metres) extruded from z0 to z1, flat shaded, with an optional 45 degree
    chamfer of size `bevel` around both caps. UVs are in metres / TILE (world-scale textures)."""
    if z1 < z0:  # decals on the back faces are built toward -Z: keep the caps facing outward
        z0, z1 = z1, z0
    n = len(poly)
    area = sum(poly[i][0] * poly[(i + 1) % n][1] - poly[(i + 1) % n][0] * poly[i][1] for i in range(n))
    s = 1 if area > 0 else -1
    inner = _inset(poly, s, bevel) if bevel > 0 and (z1 - z0) > 3 * bevel else None
    b = bevel if inner else 0.0
    k = 1 / math.sqrt(2)
    T = TILE
    for i in range(n):
        (ax, ay), (bx, by) = poly[i], poly[(i + 1) % n]
        nx, ny = normalize((s * (by - ay), -s * (bx - ax), 0))[:2]
        L = math.hypot(bx - ax, by - ay)
        za, zb = z0 + b, z1 - b
        verts = [((ax, ay, za), (nx, ny, 0), (0, za / T)), ((bx, by, za), (nx, ny, 0), (L / T, za / T)),
                 ((bx, by, zb), (nx, ny, 0), (L / T, zb / T)), ((ax, ay, zb), (nx, ny, 0), (0, zb / T))]
        mesh.add(mat, verts, [(0, 1, 2), (0, 2, 3)])
        if inner:
            (iax, iay), (ibx, iby) = inner[i], inner[(i + 1) % n]
            for zo, zi, nz in ((z1 - b, z1, 1), (z0 + b, z0, -1)):
                cn = (nx * k, ny * k, nz * k)
                verts = [((ax, ay, zo), cn, (0, zo / T)), ((bx, by, zo), cn, (L / T, zo / T)),
                         ((ibx, iby, zi), cn, (L / T, zi / T)), ((iax, iay, zi), cn, (0, zi / T))]
                mesh.add(mat, verts, [(0, 1, 2), (0, 2, 3)])
    cap = inner or poly
    for z, nz in ((z0, -1), (z1, 1)):
        verts = [((x, y, z), (0, 0, nz), (x / T, -y / T)) for x, y in cap]
        mesh.add(cap_mat or mat, verts, [(0, i, i + 1) for i in range(1, n - 1)])


def box(mesh, mat, x0, y0, z0, x1, y1, z1, bevel=0.0):
    prism(mesh, mat, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], z0, z1, bevel=bevel)


def sk_prism(mesh, mat, pts, depth, z_center=0.0, cap_mat=None, bevel=BEVEL):
    prism(mesh, mat, [P(x, y) for x, y in pts], z_center - depth / 2, z_center + depth / 2, cap_mat, bevel)


def beam(mesh, mat, p0, p1, r, segments=10):
    """Round bar from p0 to p1 (3D points)."""
    d = [p1[i] - p0[i] for i in range(3)]
    L = math.sqrt(sum(c * c for c in d))
    d = normalize(d)
    a = (0, 0, 1) if abs(d[2]) < 0.9 else (1, 0, 0)
    u = normalize((a[1] * d[2] - a[2] * d[1], a[2] * d[0] - a[0] * d[2], a[0] * d[1] - a[1] * d[0]))
    v = (d[1] * u[2] - d[2] * u[1], d[2] * u[0] - d[0] * u[2], d[0] * u[1] - d[1] * u[0])
    m = [[u[0], d[0], v[0], p0[0]], [u[1], d[1], v[1], p0[1]], [u[2], d[2], v[2], p0[2]], [0, 0, 0, 1]]
    lathe(mesh, [(mat, [(0.0, 0.0), (r, 0.0), (r, L), (0.0, L)])], m, segments=segments)


def on_sides(depth, fn):
    """Calls fn(z, sign) for the front (+Z) and back (-Z) faces of a part of the given depth."""
    for s in (1, -1):
        fn(s * (depth / 2), s)


def build():
    mesh = Mesh()

    # plinth the whole building stands on
    x0, _ = P(140, 0)
    x1, _ = P(960, 0)
    box(mesh, "dark", x0, 0.0, -5.2, x1, 0.12, 5.2, bevel=0.04)

    # main hall: a long wedge whose roof ramps up toward the tower
    HALL = 8.0
    sk_prism(mesh, "hull", [(230, 862), (790, 862), (790, 625), (745, 598), (390, 752), (230, 830)], HALL)
    # roof edge trim along the ramp
    a, b = P(390, 752), P(745, 598)
    for z in (-HALL / 2 - 0.05, HALL / 2 + 0.05):
        beam(mesh, "dark", (a[0], a[1], z), (b[0], b[1], z), 0.12)
    # steel skirt along the bottom of the hall
    hx0, _ = P(230, 0)
    hx1, _ = P(790, 0)
    box(mesh, "panel", hx0 + 0.3, 0.12, -HALL / 2 - 0.08, hx1, 1.0, HALL / 2 + 0.08, bevel=0.05)

    def hall_side(z, s):
        e = s * 0.03
        # big trapezoid window on the slope, like the sketch
        prism(mesh, "glass", [P(585, 700), P(600, 632), P(720, 652), P(705, 696)], z, z + e)
        # door near the tower end
        prism(mesh, "dark", [P(762, 862), P(788, 862), P(788, 718), P(775, 712), P(762, 718)], z, z + e)
        # glowing light strip just above the steel skirt
        prism(mesh, "light", [P(440, 808), P(755, 808), P(755, 802), P(440, 802)], z, z + e * 1.5)
        # vertical panel seams under the sloped roof, as drawn
        for sx, top in ((480, 815), (535, 790), (600, 762), (660, 738), (745, 705)):
            prism(mesh, "dark", [P(sx, 858), P(sx + 3, 858), P(sx + 3, top), P(sx, top)], z, z + e)
        # small dark vents along the roof edge
        for vx, vy in ((600, 752), (685, 718)):
            prism(mesh, "dark", [P(vx, vy + 14), P(vx + 14, vy + 14), P(vx + 14, vy), P(vx, vy)], z, z + e)

    on_sides(HALL, hall_side)

    # tower: a tall fin with a slanted face and a straight back, standing on the hall
    TOWER = 5.0
    sk_prism(mesh, "hull", [(420, 712), (780, 712), (780, 228), (612, 248)], TOWER, cap_mat="hull")
    # dark rib running up the tower's straight back
    sk_prism(mesh, "panel", [(764, 712), (784, 712), (784, 228), (764, 228)], TOWER + 0.3)
    for z in (-TOWER / 2 - 0.15, TOWER / 2 + 0.15):
        a, b = P(786, 712), P(786, 232)
        beam(mesh, "dark", (a[0], a[1], z), (b[0], b[1], z), 0.1)
    # base collar where the tower meets the hall roof
    sk_prism(mesh, "dark", [(404, 716), (790, 616), (790, 600), (746, 590), (398, 706)], TOWER + 0.4)

    def tower_side(z, s):
        e = s * 0.03
        # plain flush metal hatch where the sketch's markings were painted over
        prism(mesh, "panel", [P(650, 528), P(710, 528), P(710, 330), P(650, 330)], z, z + e)
        # panel lines across the slanted face (they start at the slanted edge)
        for y in (262, 555):
            xl = 612 - (y - 248) * 192 / 464 + 6
            prism(mesh, "dark", [P(xl, y), P(762, y), P(762, y - 3), P(xl, y - 3)], z, z + e)
        # vertical seams up the tower, as drawn
        for sx in (712, 752):
            prism(mesh, "dark", [P(sx, 600), P(sx + 3, 600), P(sx + 3, 265), P(sx, 265)], z, z + e)

    on_sides(TOWER, tower_side)

    # crown: cap, dark band, little dome and antennas
    sk_prism(mesh, "dark", [(612, 252), (782, 252), (782, 232), (612, 232)], TOWER + 0.25)
    sk_prism(mesh, "panel", [(628, 232), (776, 232), (776, 212), (640, 205)], TOWER - 0.6)
    cx, cy = P(735, 205)
    lathe(mesh, [("panel", [(0.75, 0.0), (0.75, 0.6), (0.62, 1.0), (0.35, 1.2), (0.0, 1.25)])],
          translate(cx, cy, 0.0), segments=32)
    lathe(mesh, [("glass", [(0.77, 0.2), (0.77, 0.55)])], translate(cx, cy, 0.0), segments=32)
    for ax, top, z in ((720, 108, 0.6), (748, 125, -0.5), (655, 168, 1.2), (680, 180, -1.0)):
        bx, by = P(ax, 210)
        tx, ty = P(ax, top)
        beam(mesh, "dark", (bx, by, z), (tx, ty, z), 0.05, segments=8)
    tx, ty = P(720, 108)
    lathe(mesh, [("beacon", [(0.0, -0.1), (0.1, 0.0), (0.0, 0.1)])], translate(tx, ty, 0.6), segments=12)

    # small block at the far end, with its own antenna
    SMALL = 4.0
    sk_prism(mesh, "hull", [(152, 862), (240, 862), (292, 790), (230, 700), (215, 688), (152, 688)], SMALL)
    sk_prism(mesh, "dark", [(148, 694), (220, 694), (215, 684), (148, 684)], SMALL + 0.2)

    def small_side(z, s):
        prism(mesh, "window", [P(165, 740), P(205, 740), P(205, 715), P(165, 715)], z, z + s * 0.03)

    on_sides(SMALL, small_side)
    bx, by = P(207, 688)
    tx, ty = P(207, 648)
    beam(mesh, "dark", (bx, by, 0), (tx, ty, 0), 0.05, segments=8)
    lathe(mesh, [("beacon", [(0.0, -0.08), (0.08, 0.0), (0.0, 0.08)])], translate(tx, ty, 0), segments=12)

    # diagonal support struts on the low end, both sides
    struts = [((170, 858), (395, 742)), ((268, 858), (390, 752)), ((330, 858), (420, 772)),
              ((175, 848), (290, 815)), ((290, 815), (380, 858))]
    for z in (-HALL / 2 - 0.25, HALL / 2 + 0.25):
        for p0, p1 in struts:
            a, b = P(*p0), P(*p1)
            beam(mesh, "dark", (a[0], a[1], z), (b[0], b[1], z), 0.11)
        a, b = P(170, 858), P(380, 858)
        beam(mesh, "dark", (a[0], 0.2, z), (b[0], 0.2, z), 0.11)

    # low annex behind the tower
    sk_prism(mesh, "hull", [(788, 862), (940, 862), (940, 850), (905, 826), (830, 808), (788, 805)], 5.0)
    sk_prism(mesh, "dark", [(830, 810), (905, 828), (905, 822), (830, 804)], 5.2)
    return mesh


# ------------------------------------------------------------------------------------------------
# plated metal textures (pure Python, tile seamlessly; one repeat covers TILE metres)
# ------------------------------------------------------------------------------------------------

def png_bytes(w, h, rows):
    raw = b"".join(b"\x00" + bytes(r) for r in rows)

    def chunk(t, data):
        return struct.pack(">I", len(data)) + t + data + struct.pack(">I", zlib.crc32(t + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


class Noise:
    """Tileable fbm value noise on [0,1)^2."""

    def __init__(self, cells, octaves, seed):
        rng = random.Random(seed)
        self.layers = []
        for o in range(octaves):
            cx, cy = cells[0] * 2 ** o, cells[1] * 2 ** o
            g = [[rng.random() for _ in range(cx)] for _ in range(cy)]
            self.layers.append((cx, cy, g, 0.5 ** o))
        self.norm = sum(l[3] for l in self.layers)

    def at(self, u, v):
        t = 0.0
        for cx, cy, g, amp in self.layers:
            x, y = u * cx, v * cy
            ix, iy = int(x), int(y)
            fx, fy = x - ix, y - iy
            fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
            ix0, ix1, iy0, iy1 = ix % cx, (ix + 1) % cx, iy % cy, (iy + 1) % cy
            a = g[iy0][ix0] + (g[iy0][ix1] - g[iy0][ix0]) * fx
            b = g[iy1][ix0] + (g[iy1][ix1] - g[iy1][ix0]) * fx
            t += (a + (b - a) * fy) * amp
        return t / self.norm


def lin_to_srgb(c):
    c = min(1.0, max(0.0, c))
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def plate_textures(size=512):
    """Base color, ORM (occlusion, roughness, metallic) and normal map of riveted metal plates:
    rows 2 m high of plates 2 m wide, staggered by 1 m, with recessed seams, brushed grain, grime and wear."""
    S = size
    ppm = S / TILE  # pixels per metre
    rng = random.Random(7)
    rows_n, cols_n = int(TILE / 2), int(TILE / 2)
    tint = [[1.0 + rng.uniform(-0.05, 0.05) for _ in range(cols_n)] for _ in range(rows_n)]
    rough_v = [[rng.uniform(-0.06, 0.06) for _ in range(cols_n)] for _ in range(rows_n)]
    grime_n = Noise((4, 4), 4, 11)
    grain_n = Noise((2, 64), 3, 12)  # stretched: horizontal brushing
    fine_n = Noise((32, 32), 2, 13)
    # scratches
    scratch = bytearray(S * S)
    for _ in range(55):
        x, y = rng.random() * S, rng.random() * S
        a = rng.gauss(0, 0.5) if rng.random() < 0.7 else rng.random() * math.pi
        L = int(rng.random() ** 2 * 60 + 4)
        dx, dy = math.cos(a), math.sin(a)
        for _ in range(L):
            scratch[(int(y) % S) * S + int(x) % S] = 255
            x += dx
            y += dy
    seam_w = 2.2  # pixels (half width)
    rivet_r = 2.6
    height = [0.0] * (S * S)
    base_rows, orm_rows = [], []
    for py in range(S):
        brow, orow = bytearray(S * 3), bytearray(S * 3)
        v = py / S
        ym = py / ppm  # metres
        fr = (ym / 2.0) % 1.0
        r = int(ym / 2.0) % rows_n
        dy = min(fr, 1 - fr) * 2.0 * ppm  # px to nearest horizontal seam
        off = 1.0 if r % 2 else 0.0  # stagger
        for px in range(S):
            u = px / S
            xm = (px / ppm + off) % TILE
            c = int(xm / 2) % cols_n
            fx = (xm % 2.0)
            dx = min(fx, 2.0 - fx) * ppm
            d = min(dx, dy)
            seam = max(0.0, 1.0 - max(0.0, d - seam_w) / 2.5)  # 1 in the seam, fades over 2.5 px
            # rivets 6 cm in from each plate corner, along the top and bottom edges every 50 cm
            rv = 0.0
            ry = dy - 0.06 * ppm
            if abs(ry) < rivet_r + 1:
                rx = ((fx + 0.25) % 0.5 - 0.25) * ppm
                dd = math.hypot(rx, ry)
                if dd < rivet_r:
                    rv = math.sqrt(1 - (dd / rivet_r) ** 2)
            grain = grain_n.at(u, v)
            fine = fine_n.at(u, v)
            h = -1.6 * seam + 0.9 * rv + 0.12 * grain + 0.05 * fine
            height[py * S + px] = h
            g = grime_n.at(u, v)
            grime = max(0.0, g - 0.45) * 1.6 + seam * 0.5
            sc = scratch[py * S + px] / 255.0
            col = 0.93 * tint[r][c] * (1 - 0.32 * min(1.0, grime)) * (1 - 0.45 * seam) * (0.96 + 0.08 * grain)
            col = col * (1 - 0.3 * sc) + 0.3 * sc
            ao = 1.0 - 0.55 * seam
            rough = 0.3 + rough_v[r][c] + 0.1 * grain + 0.22 * min(1.0, grime) - 0.12 * sc + 0.15 * rv
            metal = 1.0 - 0.35 * seam
            i = px * 3
            cs = int(lin_to_srgb(col) * 255 + 0.5)
            brow[i], brow[i + 1], brow[i + 2] = cs, cs, min(255, cs + 2)
            orow[i] = int(max(0, min(1, ao)) * 255 + 0.5)
            orow[i + 1] = int(max(0.04, min(1, rough)) * 255 + 0.5)
            orow[i + 2] = int(max(0, min(1, metal)) * 255 + 0.5)
        base_rows.append(brow)
        orm_rows.append(orow)
    nrm_rows = []
    strength = 0.55
    for py in range(S):
        row = bytearray(S * 3)
        for px in range(S):
            hx = height[py * S + (px + 1) % S] - height[py * S + (px - 1) % S]
            hy = height[((py + 1) % S) * S + px] - height[((py - 1) % S) * S + px]
            nx, ny, nz = -hx * strength, hy * strength, 1.0  # image y down, green = up
            l = math.sqrt(nx * nx + ny * ny + nz * nz)
            i = px * 3
            row[i] = int((nx / l * 0.5 + 0.5) * 255 + 0.5)
            row[i + 1] = int((ny / l * 0.5 + 0.5) * 255 + 0.5)
            row[i + 2] = int((nz / l * 0.5 + 0.5) * 255 + 0.5)
        nrm_rows.append(row)
    return [png_bytes(S, S, base_rows), png_bytes(S, S, orm_rows), png_bytes(S, S, nrm_rows)]


def write_glb_textured(path, name, mesh, materials, textures):
    """Like make_reference_2.write_glb, plus PNG texture sets: textures = {set name: [base, orm, normal]}."""
    buf = bytearray()
    views, accessors = [], []

    def add_view(data, target=None):
        while len(buf) % 4:
            buf.append(0)
        v = {"buffer": 0, "byteOffset": len(buf), "byteLength": len(data)}
        if target:
            v["target"] = target
        buf.extend(data)
        views.append(v)
        return len(views) - 1

    def add_acc(fmt, ctype, typ, values, count, target, minmax=None):
        a = {"bufferView": add_view(struct.pack("<" + fmt * len(values), *values), target),
             "componentType": ctype, "count": count, "type": typ}
        if minmax:
            a["min"], a["max"] = minmax
        accessors.append(a)
        return len(accessors) - 1

    mat_names = list(materials)
    prims = []
    for mat, (Pp, N, U, I) in mesh.prims.items():
        mn = [min(q[k] for q in Pp) for k in range(3)]
        mx = [max(q[k] for q in Pp) for k in range(3)]
        pa = add_acc("f", 5126, "VEC3", [c for q in Pp for c in q], len(Pp), 34962, (mn, mx))
        na = add_acc("f", 5126, "VEC3", [c for q in N for c in q], len(N), 34962)
        ua = add_acc("f", 5126, "VEC2", [c for q in U for c in q], len(U), 34962)
        big = len(Pp) > 65535
        ia = add_acc("I" if big else "H", 5125 if big else 5123, "SCALAR", I, len(I), 34963)
        prims.append({"attributes": {"POSITION": pa, "NORMAL": na, "TEXCOORD_0": ua}, "indices": ia,
                      "material": mat_names.index(mat)})

    images, tex_index = [], {}
    for set_name, pngs in textures.items():
        tex_index[set_name] = []
        for k, data in enumerate(pngs):
            images.append({"name": f"{set_name}_{('base', 'orm', 'normal')[k]}", "bufferView": add_view(data),
                           "mimeType": "image/png"})
            tex_index[set_name].append(len(images) - 1)

    gl_mats = []
    for mname, (col, metal, rough, emis, strength, tex) in materials.items():
        pbr = {"baseColorFactor": [*col, 1.0], "metallicFactor": metal, "roughnessFactor": rough}
        m = {"name": mname, "pbrMetallicRoughness": pbr}
        if tex:
            b, orm, nrm = tex_index[tex]
            pbr["baseColorTexture"] = {"index": b}
            pbr["metallicRoughnessTexture"] = {"index": orm}
            m["occlusionTexture"] = {"index": orm, "strength": 1.0}
            m["normalTexture"] = {"index": nrm, "scale": 1.0}
        if emis:
            m["emissiveFactor"] = list(emis)
            m["extensions"] = {"KHR_materials_emissive_strength": {"emissiveStrength": strength}}
        gl_mats.append(m)

    while len(buf) % 4:
        buf.append(0)
    gltf = {
        "asset": {"version": "2.0", "generator": "make_reference_3.py"},
        "scene": 0, "scenes": [{"name": name, "nodes": [0]}],
        "nodes": [{"name": name, "mesh": 0}],
        "meshes": [{"name": name, "primitives": prims}],
        "materials": gl_mats, "accessors": accessors, "bufferViews": views,
        "buffers": [{"byteLength": len(buf)}],
    }
    if images:
        gltf["images"] = images
        gltf["textures"] = [{"source": i, "sampler": 0} for i in range(len(images))]
        gltf["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]
    if any(m.get("extensions") for m in gl_mats):
        gltf["extensionsUsed"] = ["KHR_materials_emissive_strength"]
    js = json.dumps(gltf, separators=(",", ":")).encode()
    while len(js) % 4:
        js += b" "
    out = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(buf))
    out += struct.pack("<II", len(js), 0x4E4F534A) + js
    out += struct.pack("<II", len(buf), 0x004E4942) + bytes(buf)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(out)
    tris = sum(len(I) // 3 for (_, _, _, I) in mesh.prims.values())
    print(f"wrote {os.path.normpath(path)}: {len(out) / 1e3:.0f} kB, {tris} triangles, {len(images)} textures")


def build_ground():
    mesh = Mesh()
    segs, R = 128, 40.0
    verts = [((0, 0, 0), (0, 1, 0), (0.5, 0.5))]
    for j in range(segs):
        t = 2 * math.pi * j / segs
        verts.append(((R * math.sin(t), 0, R * math.cos(t)), (0, 1, 0), (0.5 + 0.5 * math.sin(t), 0.5 + 0.5 * math.cos(t))))
    mesh.add("floor", verts, [(0, 1 + j, 1 + (j + 1) % segs) for j in range(segs)])
    return mesh


def main():
    building = build()
    print("generating metal textures ...", flush=True)
    write_glb_textured(os.path.join(OUT_DIR, "building.glb"), "SciFiBuilding", building,
                       {k: MATERIALS[k] for k in building.prims}, {"plates": plate_textures()})
    write_glb(os.path.join(OUT_DIR, "ground.glb"), "Ground", build_ground(),
              {"floor": ((0.2, 0.205, 0.21), 0.0, 0.9, None, 0)})


if __name__ == "__main__":
    main()
