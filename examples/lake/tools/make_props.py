#!/usr/bin/env python3
"""Generates the props of "Embalse" as glTF 2.0 binaries (.glb, PBR materials, procedural textures):

    python3 -I examples/lake/tools/make_props.py            (writes examples/lake/assets/props/)

Y up, metres, an object faces its local -Z. Origins:
  dam.glb          base of the wall, centred on its length (x +-75); upstream face at z = 0, toe at z = 34;
                   height 46 m (crest). Gravity profile, parapets, lamps, a valve house.
  spillway.glb     base centre of the bell-mouth ("morning glory") spillway: shaft to y = -4, rim at y = 29.2.
  house_a..d.glb   stone houses with tiled roofs (base centre; door on the -Z face).
  church.glb       nave and a bell tower with a bronze bell (base centre; tower on the -Z end; 15.5 m tall).
  bridge.glb       stone arch bridge, two arches, long axis X, 29 m long, 5 m wide, deck 4.6 m (base y = 0).
  jetty.glb        wooden jetty, deck top at y = 0, long axis +X (from x = 0 to 22), posts down to y = -8.
  motorboat.glb    6 m outboard boat, waterline at y = 0, bow -Z.
  kayak.glb        4.6 m sea kayak with a paddle (node "paddle"), waterline at y = 0, bow -Z.
  paper_boat.glb   1 m folded red paper boat (about 40 triangles), waterline at y = 0, bow -Z.
Pure Python (no numpy or PIL).
"""
import base64
import json
import math
import os
import random
import struct
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "assets", "props"))

# ----------------------------------------------------------------------------------------------
# small vector helpers
# ----------------------------------------------------------------------------------------------


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def mul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def unit(a):
    l = math.sqrt(dot(a, a)) or 1.0
    return (a[0] / l, a[1] / l, a[2] / l)


def rot_y(p, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return (c * p[0] + s * p[2], p[1], -s * p[0] + c * p[2])


# ----------------------------------------------------------------------------------------------
# textures (RGBA8 PNG, painted here)
# ----------------------------------------------------------------------------------------------


def png_bytes(w, h, pixels):
    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        raw += pixels[y * w * 4:(y + 1) * w * 4]
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b""))


def _vn(x, y, seed):
    h = (int(x) * 374761393 + int(y) * 668265263 + seed * 144665) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFF) / 65535.0


def noise2(x, y, seed, period):
    """Tileable value noise with `period` cells across the image."""
    ix, iy = math.floor(x), math.floor(y)
    fx, fy = x - ix, y - iy
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    a, b = _vn(ix % period, iy % period, seed), _vn((ix + 1) % period, iy % period, seed)
    c, d = _vn(ix % period, (iy + 1) % period, seed), _vn((ix + 1) % period, (iy + 1) % period, seed)
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def paint(size, fn):
    px = bytearray(size * size * 4)
    for y in range(size):
        for x in range(size):
            r, g, b = fn(x, y)
            o = (y * size + x) * 4
            px[o] = max(0, min(255, int(r * 255)))
            px[o + 1] = max(0, min(255, int(g * 255)))
            px[o + 2] = max(0, min(255, int(b * 255)))
            px[o + 3] = 255
    return png_bytes(size, size, px)


def tex_stone(size=256):
    rng = random.Random(5)
    rows, row_h = 8, size // 8
    blocks = []
    for r in range(rows):
        x = -rng.randrange(0, 40)
        while x < size:
            w = rng.randrange(36, 70)
            blocks.append((r, x, w, 0.78 + rng.random() * 0.34, rng.random() * 0.1 - 0.05))
            x += w
    def fn(x, y):
        r = y // row_h
        n = 0.8 + 0.4 * noise2(x / 8.0, y / 8.0, 3, size // 8)
        for (br, bx, bw, br_l, tint) in blocks:
            for off in (0, size):
                if br == r and bx + off <= x < bx + off + bw:
                    ex = min(x - bx - off, bx + off + bw - 1 - x)
                    ey = min(y - r * row_h, (r + 1) * row_h - 1 - y)
                    edge = 0.45 if min(ex, ey) < 2 else 1.0
                    l = br_l * n * edge
                    return (0.55 * l + tint, 0.53 * l + tint * 0.5, 0.49 * l)
        return (0.2, 0.19, 0.18)
    return paint(size, fn)


def tex_tiles(size=256):
    rng = random.Random(9)
    rows, cols = 8, 8
    th, tw = size // rows, size // cols
    shade = {}
    def fn(x, y):
        r = y // th
        off = (tw // 2) if r % 2 else 0
        c = ((x + off) % size) // tw
        key = (r, c)
        if key not in shade:
            shade[key] = 0.78 + rng.random() * 0.4
        yy = y % th
        xx = (x + off) % tw
        l = shade[key] * (0.72 + 0.28 * (1 - yy / th))
        if yy >= th - 2 or xx < 1:
            l *= 0.45
        n = 0.9 + 0.2 * noise2(x / 6.0, y / 6.0, 8, size // 6)
        return (0.62 * l * n, 0.24 * l * n, 0.14 * l * n)
    return paint(size, fn)


def tex_concrete(size=256):
    def fn(x, y):
        n = 0.6 * noise2(x / 32.0, y / 32.0, 1, size // 32) + 0.3 * noise2(x / 8.0, y / 8.0, 2, size // 8) \
            + 0.1 * noise2(x / 2.0, y / 2.0, 4, size // 2)
        streak = noise2(x / 6.0, y / 96.0, 6, size // 6)
        l = 0.52 + 0.22 * n - 0.10 * streak
        if y % (size // 4) < 2:
            l *= 0.7  # horizontal pour joints
        if x % (size // 2) < 1:
            l *= 0.85
        return (l, l * 0.99, l * 0.95)
    return paint(size, fn)


def tex_wood(size=256):
    def fn(x, y):
        plank = x // (size // 8)
        g = noise2(x / 3.0 + plank * 11, y / 40.0, 12 + plank, size // 3 + 1)
        l = 0.30 + 0.18 * g + 0.06 * ((plank * 37) % 7) / 7.0
        if x % (size // 8) < 2:
            l *= 0.5
        return (l * 1.15, l * 0.8, l * 0.5)
    return paint(size, fn)


# ----------------------------------------------------------------------------------------------
# geometry containers
# ----------------------------------------------------------------------------------------------


class Model:
    def __init__(self, name):
        self.name = name
        self.materials = []
        self.images = []   # png bytes
        self.nodes = []    # (name, translation, {mat: [P, N, U, I]}, children)

    def material(self, name, color, rough=0.8, metal=0.0, tex=None, emissive=None, alpha=None, double=False):
        m = {"name": name, "pbrMetallicRoughness": {"baseColorFactor": list(color) + [1.0 if alpha is None else alpha],
                                                      "roughnessFactor": rough, "metallicFactor": metal}}
        if tex is not None:
            if tex not in self.images:
                self.images.append(tex)
            m["pbrMetallicRoughness"]["baseColorTexture"] = {"index": self.images.index(tex)}
            m["pbrMetallicRoughness"]["baseColorFactor"] = [1.0, 1.0, 1.0, 1.0 if alpha is None else alpha]
            if color != (1, 1, 1):
                m["pbrMetallicRoughness"]["baseColorFactor"] = list(color) + [1.0 if alpha is None else alpha]
        if emissive:
            m["emissiveFactor"] = list(emissive)
        if alpha is not None:
            m["alphaMode"] = "BLEND"
        if double:
            m["doubleSided"] = True
        self.materials.append(m)
        return len(self.materials) - 1

    def geo(self, name=None, translation=None):
        g = Geo()
        self.nodes.append((name or self.name, translation, g))
        return g

    def write(self, path):
        buf = bytearray()
        views, accessors, meshes, nodes = [], [], [], []

        def add_view(data, target=None):
            while len(buf) % 4:
                buf.append(0)
            v = {"buffer": 0, "byteOffset": len(buf), "byteLength": len(data)}
            if target:
                v["target"] = target
            views.append(v)
            buf.extend(data)
            return len(views) - 1

        for name, tr, g in self.nodes:
            prims = []
            for mat, (P, N, U, I) in g.prims.items():
                if not I:
                    continue
                lo = [min(p[a] for p in P) for a in range(3)]
                hi = [max(p[a] for p in P) for a in range(3)]
                base = len(accessors)
                accessors.append({"bufferView": add_view(b"".join(struct.pack("<3f", *p) for p in P), 34962),
                                  "componentType": 5126, "count": len(P), "type": "VEC3", "min": lo, "max": hi})
                accessors.append({"bufferView": add_view(b"".join(struct.pack("<3f", *n) for n in N), 34962),
                                  "componentType": 5126, "count": len(N), "type": "VEC3"})
                accessors.append({"bufferView": add_view(b"".join(struct.pack("<2f", *u) for u in U), 34962),
                                  "componentType": 5126, "count": len(U), "type": "VEC2"})
                accessors.append({"bufferView": add_view(b"".join(struct.pack("<I", i) for i in I), 34963),
                                  "componentType": 5125, "count": len(I), "type": "SCALAR"})
                prims.append({"attributes": {"POSITION": base, "NORMAL": base + 1, "TEXCOORD_0": base + 2},
                              "indices": base + 3, "material": mat})
            meshes.append({"name": name, "primitives": prims})
            n = {"name": name, "mesh": len(meshes) - 1}
            if tr:
                n["translation"] = list(tr)
            nodes.append(n)
        images, textures = [], []
        for i, png in enumerate(self.images):
            images.append({"bufferView": add_view(png), "mimeType": "image/png"})
            textures.append({"source": i, "sampler": 0})
        gltf = {"asset": {"version": "2.0", "generator": "examples/lake/tools/make_props.py"},
                "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes, "meshes": meshes,
                "materials": self.materials, "accessors": accessors, "bufferViews": views,
                "buffers": [{"byteLength": len(buf)}]}
        if images:
            gltf["images"], gltf["textures"] = images, textures
            gltf["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]
        js = json.dumps(gltf, separators=(",", ":")).encode()
        js += b" " * (-len(js) % 4)
        data = bytes(buf) + b"\0" * (-len(buf) % 4)
        total = 12 + 8 + len(js) + 8 + len(data)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(struct.pack("<4sII", b"glTF", 2, total))
            f.write(struct.pack("<I4s", len(js), b"JSON") + js)
            f.write(struct.pack("<I4s", len(data), b"BIN\0") + data)
        tris = sum(len(g_I) // 3 for _, _, g in self.nodes for (_, _, _, g_I) in g.prims.values())
        print("  %-16s %6d triangles, %7d bytes" % (os.path.basename(path), tris, total))


class Geo:
    def __init__(self):
        self.prims = {}

    def bucket(self, mat):
        return self.prims.setdefault(mat, [[], [], [], []])

    def tri(self, mat, a, b, c, uvs=None, out=None):
        n = unit(cross(sub(b, a), sub(c, a)))
        if out is not None and dot(n, out) < 0:
            b, c = c, b
            n = mul(n, -1)
            if uvs:
                uvs = (uvs[0], uvs[2], uvs[1])
        P, N, U, I = self.bucket(mat)
        base = len(P)
        for k, p in enumerate((a, b, c)):
            P.append(p)
            N.append(n)
            U.append(uvs[k] if uvs else (0.0, 0.0))
        I.extend((base, base + 1, base + 2))

    def quad(self, mat, p, uvs=None, out=None):
        u = uvs or [None] * 4
        self.tri(mat, p[0], p[1], p[2], (u[0], u[1], u[2]) if uvs else None, out)
        self.tri(mat, p[0], p[2], p[3], (u[0], u[2], u[3]) if uvs else None, out)


def planar_uv(p, n, tile):
    ax = max(range(3), key=lambda a: abs(n[a]))
    if ax == 0:
        return (p[2] / tile, p[1] / tile)
    if ax == 1:
        return (p[0] / tile, p[2] / tile)
    return (p[0] / tile, p[1] / tile)


def hexa(g, mat, c, tile=2.0):
    """A box from 8 corners; index = ix | iy << 1 | iz << 2."""
    centre = mul(c[0], 0)
    for p in c:
        centre = add(centre, p)
    centre = mul(centre, 1 / 8.0)
    faces = [(0, 2, 6, 4), (1, 5, 7, 3), (0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6)]
    for f in faces:
        pts = [c[i] for i in f]
        fc = mul(add(add(pts[0], pts[1]), add(pts[2], pts[3])), 0.25)
        n = unit(cross(sub(pts[1], pts[0]), sub(pts[3], pts[0])))
        g.quad(mat, pts, [planar_uv(p, n, tile) for p in pts], sub(fc, centre))


def box(g, mat, centre, half, tile=2.0, yaw=0.0):
    c = []
    for iz in (-1, 1):
        for iy in (-1, 1):
            for ix in (-1, 1):
                p = rot_y((ix * half[0], iy * half[1], iz * half[2]), yaw)
                c.append(add(centre, p))
    hexa(g, mat, c, tile)


def prism(g, mat, profile, z0, z1, tile=2.0, cap=True):
    """Convex polygon profile in (x, y), extruded from z0 to z1."""
    n = len(profile)
    cx = sum(p[0] for p in profile) / n
    cy = sum(p[1] for p in profile) / n
    mid = (cx, cy, (z0 + z1) / 2)
    for k in range(1, n - 1):
        for z in (z0, z1):
            a, b, c = [(profile[i][0], profile[i][1], z) for i in (0, k, k + 1)]
            g.tri(mat, a, b, c, tuple((p[0] / tile, p[1] / tile) for p in (a, b, c)),
                  (0, 0, 1) if z == z1 else (0, 0, -1))
    run = 0.0
    for k in range(n):
        a, b = profile[k], profile[(k + 1) % n]
        ln = math.hypot(b[0] - a[0], b[1] - a[1])
        pts = [(a[0], a[1], z0), (b[0], b[1], z0), (b[0], b[1], z1), (a[0], a[1], z1)]
        g.quad(mat, pts, [(run / tile, z0 / tile), ((run + ln) / tile, z0 / tile), ((run + ln) / tile, z1 / tile),
                          (run / tile, z1 / tile)], sub(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (z0 + z1) / 2), mid))
        run += ln


def lathe(g, mat, strips, segs=24, centre=(0, 0, 0), tile=3.0):
    """Surface of revolution about +Y. strips: polylines of (r, y) that go up the outside (outside on the right).
    Smooth normals along each strip."""
    for pts in strips:
        sn = []
        for i in range(len(pts) - 1):
            dr, dy = pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]
            l = math.hypot(dr, dy) or 1.0
            sn.append((dy / l, -dr / l))
        vn = []
        for i in range(len(pts)):
            a = sn[max(0, i - 1)]
            b = sn[min(len(sn) - 1, i)]
            nr, ny = a[0] + b[0], a[1] + b[1]
            l = math.hypot(nr, ny) or 1.0
            vn.append((nr / l, ny / l))
        arc = [0.0]
        for i in range(1, len(pts)):
            arc.append(arc[-1] + math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))
        P, N, U, I = g.bucket(mat)
        base = len(P)
        for s in range(segs + 1):
            a = 2 * math.pi * s / segs
            ca, sa = math.cos(a), math.sin(a)
            for i, (r, y) in enumerate(pts):
                P.append((centre[0] + r * ca, centre[1] + y, centre[2] + r * sa))
                N.append((vn[i][0] * ca, vn[i][1], vn[i][0] * sa))
                U.append((s / segs * 2 * math.pi * max(pts[i][0], 0.5) / tile, arc[i] / tile))
        m = len(pts)
        for s in range(segs):
            for i in range(m - 1):
                a = base + s * m + i
                b = base + (s + 1) * m + i
                # winding: (a, a+1, b) has the outward normal for a profile with the outside on the right
                I.extend((a, a + 1, b, b, a + 1, b + 1))


def hf_solid(g, mat, xs, yb, yt, z0, z1, tile=2.0):
    """A solid under the curve yt(x) and over yb(x), over x samples xs, between z0 and z1."""
    out_back, out_front = (0, 0, 1), (0, 0, -1)
    for k in range(len(xs) - 1):
        x0, x1 = xs[k], xs[k + 1]
        t0, t1, b0, b1 = yt[k], yt[k + 1], yb[k], yb[k + 1]
        g.quad(mat, [(x0, t0, z0), (x1, t1, z0), (x1, t1, z1), (x0, t0, z1)],
               [(x0 / tile, z0 / tile), (x1 / tile, z0 / tile), (x1 / tile, z1 / tile), (x0 / tile, z1 / tile)], (0, 1, 0))
        if t0 - b0 > 1e-4 or t1 - b1 > 1e-4:
            for z, out in ((z0, out_front), (z1, out_back)):
                g.quad(mat, [(x0, b0, z), (x1, b1, z), (x1, t1, z), (x0, t0, z)],
                       [(x0 / tile, b0 / tile), (x1 / tile, b1 / tile), (x1 / tile, t1 / tile), (x0 / tile, t0 / tile)], out)
            g.quad(mat, [(x0, b0, z0), (x1, b1, z0), (x1, b1, z1), (x0, b0, z1)],
                   [(x0 / tile, z0 / tile), (x1 / tile, z0 / tile), (x1 / tile, z1 / tile), (x0 / tile, z1 / tile)], (0, -1, 0))
    for k, out in ((0, (-1, 0, 0)), (len(xs) - 1, (1, 0, 0))):
        if yt[k] - yb[k] > 1e-4:
            g.quad(mat, [(xs[k], yb[k], z0), (xs[k], yt[k], z0), (xs[k], yt[k], z1), (xs[k], yb[k], z1)],
                   [(z0 / tile, yb[k] / tile), (z0 / tile, yt[k] / tile), (z1 / tile, yt[k] / tile), (z1 / tile, yb[k] / tile)], out)


# ----------------------------------------------------------------------------------------------
# shared textures
# ----------------------------------------------------------------------------------------------
STONE = CONCRETE = TILES = WOOD = None


def textures():
    global STONE, CONCRETE, TILES, WOOD
    STONE, CONCRETE, TILES, WOOD = tex_stone(), tex_concrete(), tex_tiles(), tex_wood()


# ----------------------------------------------------------------------------------------------
# the dam and the spillway
# ----------------------------------------------------------------------------------------------

def make_dam():
    m = Model("dam")
    conc = m.material("concrete", (1, 1, 1), 0.92, tex=CONCRETE)
    dark = m.material("concrete_dark", (0.55, 0.55, 0.55), 0.95, tex=CONCRETE)
    steel = m.material("steel", (0.30, 0.32, 0.34), 0.45, 0.9)
    lamp = m.material("lamp", (1.0, 0.9, 0.6), 0.3, emissive=(1.0, 0.85, 0.5))
    roof = m.material("roof", (0.15, 0.17, 0.2), 0.7)
    g = m.geo()
    L = 150.0
    prism_pts = [(0, 0), (0, 46), (7.5, 46), (34, 7), (34, 0)]
    # extrude the (z, y) profile along x: build with prism in (x=z, y) then swap axes
    # (use a custom loop: the prism helper extrudes along z, so rotate coordinates after)
    tmp = Geo()
    prism(tmp, conc, prism_pts, -L / 2, L / 2, tile=8.0)
    P, N, U, I = tmp.prims[conc]
    P2, N2, U2, I2 = g.bucket(conc)
    for p, n, u in zip(P, N, U):
        P2.append((p[2], p[1], p[0]))   # (x, y, z) <- (profile.y?, ...) swap: prism x -> world z, prism z -> world x
        N2.append((n[2], n[1], n[0]))
        U2.append(u)
    for k in range(0, len(I), 3):  # swapping two axes flips the winding
        I2.extend((I[k], I[k + 2], I[k + 1]))
    # parapets on the crest
    box(g, dark, (0, 46.55, 0.25), (L / 2, 0.55, 0.25), 2.0)
    box(g, dark, (0, 46.55, 7.25), (L / 2, 0.55, 0.25), 2.0)
    # a service lamp every 25 m and the control house at the east end
    for i in range(-3, 4):
        x = i * 22.0
        box(g, steel, (x, 48.2, 7.0), (0.06, 1.6, 0.06))
        box(g, lamp, (x, 50.0, 7.0), (0.2, 0.12, 0.2))
    box(g, conc, (-58, 49.0, 3.75), (3.5, 2.2, 3.0), 3.0)
    box(g, roof, (-58, 51.4, 3.75), (3.9, 0.25, 3.4), 3.0)
    box(g, steel, (-58, 48.2, 0.72), (1.0, 1.3, 0.05))
    # gate-hoist gantry rails on the upstream face (decoration)
    for i in range(-2, 3):
        box(g, dark, (i * 28.0, 23.0, -0.25), (0.5, 23.0, 0.25), 2.0)
    m.write(os.path.join(OUT, "dam.glb"))


def make_spillway():
    m = Model("spillway")
    conc = m.material("concrete", (1, 1, 1), 0.9, tex=CONCRETE)
    dark = m.material("concrete_wet", (0.5, 0.52, 0.5), 0.6, tex=CONCRETE)
    paint_ = m.material("hazard", (0.9, 0.45, 0.05), 0.6)
    g = m.geo()
    outer = [(6.5, -4.0), (5.6, 0.0), (5.4, 11.0), (6.4, 16.0), (8.2, 21.0), (10.5, 25.4), (12.2, 28.6), (12.2, 29.2)]
    rim = [(12.2, 29.2), (9.8, 29.2)]
    inner = [(9.8, 29.2), (8.4, 24.0), (6.4, 19.0), (4.6, 15.0), (3.3, 12.0), (3.2, 4.0)]
    lathe(g, conc, [outer], 48)
    lathe(g, conc, [rim], 48)
    lathe(g, dark, [inner], 48)
    # a shaft floor at the bottom of the throat
    lathe(g, dark, [[(3.2, 4.0), (0.0, 4.0)]], 24)
    # buttresses between the pier and the bell, bollards on the rim
    for k in range(8):
        a = k * 45.0
        box(g, conc, rot_y((7.0, 7.5, 0), -a), (0.7, 7.5, 1.6), 2.0, yaw=-a)
    for k in range(12):
        a = math.radians(k * 30.0 + 7.5)
        box(g, paint_, (11.1 * math.cos(a), 29.8, 11.1 * math.sin(a)), (0.25, 0.6, 0.25), 1.0)
    m.write(os.path.join(OUT, "spillway.glb"))


# ----------------------------------------------------------------------------------------------
# houses and the church
# ----------------------------------------------------------------------------------------------

def gable_house(m, g, stone, tiles, wood, glass, w, d, wh, rh, centre=(0, 0, 0), yaw=0.0, chimney=True):
    """A house with a gable roof along z; door on the -z face. Added to geo g at `centre`, turned by yaw."""
    def T(p):
        return add(centre, rot_y(p, yaw))
    sub_g = Geo()
    prism(sub_g, stone, [(-w / 2, 0), (w / 2, 0), (w / 2, wh), (0, wh + rh), (-w / 2, wh)], -d / 2, d / 2, 2.0)
    ov, th = 0.55, 0.16
    slope = rh / (w / 2)
    ln = math.sqrt(1 + slope * slope)
    nrm_up = (slope / ln, 1.0 / ln)   # normal of the right roof plane (x, y)
    for side in (-1, 1):
        # plane through the ridge (0, wh + rh) down to the eave (side * (w / 2 + ov), wh + rh - slope * (w / 2 + ov))
        ex = side * (w / 2 + ov)
        ey = wh + rh - slope * (w / 2 + ov)
        nx, ny = side * nrm_up[0], nrm_up[1]
        zz = d / 2 + ov
        corners = []
        for iz in (-1, 1):
            for iy in (0, 1):
                for ix in (0, 1):
                    px, py = (0.0, wh + rh) if ix == 0 else (ex, ey)
                    off = th if iy == 1 else 0.0
                    corners.append((px + nx * off, py + ny * off, iz * zz))
        # reorder to hexa index order (ix | iy << 1 | iz << 2): already ix fastest, then iy, then iz
        tmp = Geo()
        hexa(tmp, tiles, corners, 1.6)
        for mat, (P, N, U, I) in tmp.prims.items():
            P2, N2, U2, I2 = sub_g.bucket(mat)
            base = len(P2)
            P2.extend(P); N2.extend(N); U2.extend(U); I2.extend(i + base for i in I)
    # ridge cap
    box(sub_g, tiles, (0, wh + rh + 0.12, 0), (0.18, 0.1, d / 2 + ov), 1.0)
    # door and windows on the -z face, windows on the sides
    box(sub_g, wood, (0.0, 1.05, -d / 2 - 0.03), (0.55, 1.05, 0.05), 1.0)
    for sx in (-1, 1):
        box(sub_g, glass, (sx * w * 0.32, wh * 0.62, -d / 2 - 0.02), (0.38, 0.45, 0.04), 1.0)
        box(sub_g, wood, (sx * w * 0.32, wh * 0.62, -d / 2 - 0.045), (0.46, 0.52, 0.02), 1.0)
    for sz in (-1, 1):
        for sx in (-1, 1):
            box(sub_g, glass, (sx * (w / 2 + 0.02), wh * 0.62, sz * d * 0.22), (0.04, 0.42, 0.34), 1.0)
    if chimney:
        box(sub_g, stone, (w * 0.25, wh + rh * 0.8, d * 0.28), (0.35, 1.2, 0.35), 1.5)
    for mat, (P, N, U, I) in sub_g.prims.items():
        P2, N2, U2, I2 = g.bucket(mat)
        base = len(P2)
        for p, n in zip(P, N):
            P2.append(T(p))
            N2.append(rot_y(n, yaw))
        U2.extend(U)
        I2.extend(i + base for i in I)


def make_houses():
    specs = {
        "house_a": [(7.0, 9.0, 3.2, 2.6, (0, 0, 0), 0)],
        "house_b": [(6.0, 6.5, 5.6, 3.3, (0, 0, 0), 0)],
        "house_c": [(8.0, 6.5, 3.4, 2.6, (0, 0, 0), 0), (5.0, 5.5, 3.0, 2.2, (1.5, 0, 6.0), 90)],
        "house_d": [(6.5, 13.0, 3.0, 2.0, (0, 0, 0), 0)],
    }
    for name, parts in specs.items():
        m = Model(name)
        stone = m.material("stone", (1, 1, 1), 0.95, tex=STONE)
        tiles = m.material("tiles", (0.62, 0.55, 0.5), 0.85, tex=TILES)
        wood = m.material("wood", (1, 1, 1), 0.8, tex=WOOD)
        glass = m.material("window", (0.06, 0.09, 0.12), 0.15, 0.1)
        g = m.geo()
        for i, (w, d, wh, rh, c, yaw) in enumerate(parts):
            gable_house(m, g, stone, tiles, wood, glass, w, d, wh, rh, c, yaw, chimney=(i == 0))
        m.write(os.path.join(OUT, name + ".glb"))


def make_church():
    m = Model("church")
    stone = m.material("stone", (1, 1, 1), 0.95, tex=STONE)
    tiles = m.material("tiles", (0.75, 0.75, 0.8), 0.85, tex=TILES)
    wood = m.material("wood", (1, 1, 1), 0.8, tex=WOOD)
    glass = m.material("window", (0.06, 0.09, 0.12), 0.15, 0.1)
    bronze = m.material("bronze", (0.62, 0.40, 0.14), 0.4, 0.9)
    slate = m.material("slate", (0.16, 0.17, 0.2), 0.7)
    dark = m.material("dark", (0.02, 0.02, 0.025), 1.0)
    g = m.geo()
    w, d, wh, rh = 7.5, 14.0, 5.6, 3.4
    gable_house(m, g, stone, tiles, wood, glass, w, d, wh, rh, (0, 0, 0), 0, chimney=False)
    # tower in front of the door end (-z): 5 x 5, body to 8.8, belfry to 12, spire to 14.8, cross to 15.5
    tz = -d / 2 - 2.5
    box(g, stone, (0, 4.4, tz), (2.5, 4.4, 2.5), 2.0)
    box(g, stone, (0, 10.4, tz), (2.3, 1.6, 2.3), 2.0)
    for side in (-1, 1):
        box(g, dark, (side * 2.31, 10.4, tz), (0.02, 1.0, 0.7), 1.0)
        box(g, dark, (0, 10.4, tz + side * 2.31), (0.7, 1.0, 0.02), 1.0)
    box(g, dark, (0, 2.0, tz - 2.52), (0.9, 1.8, 0.03), 1.0)     # tower door (dark)
    box(g, wood, (0, 1.9, tz - 2.54), (0.75, 1.7, 0.03), 1.0)
    # spire: four-sided pyramid
    base_y, top_y, r = 12.0, 14.9, 2.75
    apex = (0, top_y, tz)
    corners = [(-r, base_y, tz - r), (r, base_y, tz - r), (r, base_y, tz + r), (-r, base_y, tz + r)]
    for k in range(4):
        a, b = corners[k], corners[(k + 1) % 4]
        g.tri(slate, a, b, apex, ((0, 0), (1, 0), (0.5, 1)), sub(((a[0] + b[0]) / 2, 13.0, (a[2] + b[2]) / 2), (0, 13.0, tz)))
    g.quad(slate, corners, None, (0, -1, 0))
    box(g, bronze, (0, top_y + 0.45, tz), (0.05, 0.5, 0.05))
    box(g, bronze, (0, top_y + 0.65, tz), (0.25, 0.05, 0.05))
    # the bell, hung in the belfry
    lathe(g, bronze, [[(0.55, 9.55), (0.62, 9.9), (0.5, 10.7), (0.3, 11.0), (0.0, 11.05)]], 20, (0, 0, tz))
    box(g, wood, (0, 11.15, tz), (0.9, 0.08, 0.1))
    # south and north windows of the nave are in gable_house; add a rose window above the tower roof line
    m.write(os.path.join(OUT, "church.glb"))


# ----------------------------------------------------------------------------------------------
# bridge and jetty
# ----------------------------------------------------------------------------------------------

def make_bridge():
    m = Model("bridge")
    stone = m.material("stone", (1, 1, 1), 0.95, tex=STONE)
    g = m.geo()
    xs = [-14.5 + 0.25 * i for i in range(117)]
    yt, yb = [], []
    R, centres = 3.6, (-4.3, 4.3)
    for x in xs:
        t = 4.6 if abs(x) <= 10.0 else 4.6 - (abs(x) - 10.0) / 4.5 * 4.1
        b = 0.0
        for c in centres:
            if abs(x - c) < R:
                b = max(b, math.sqrt(R * R - (x - c) ** 2))
        yt.append(t)
        yb.append(min(b, t - 0.3) if b > 0 else 0.0)
    hf_solid(g, stone, xs, yb, yt, -2.5, 2.5, 2.0)
    for z0, z1 in ((-2.5, -2.0), (2.0, 2.5)):
        hf_solid(g, stone, xs, yt, [t + 0.9 for t in yt], z0, z1, 1.5)
    m.write(os.path.join(OUT, "bridge.glb"))


def make_jetty():
    m = Model("jetty")
    wood = m.material("planks", (1, 1, 1), 0.85, tex=WOOD)
    dark = m.material("posts", (0.45, 0.35, 0.28), 0.9, tex=WOOD)
    rope = m.material("rope", (0.55, 0.45, 0.28), 0.95)
    g = m.geo()
    length, width = 22.0, 3.0
    box(g, wood, (length / 2, -0.1, 0), (length / 2, 0.1, width / 2), 1.0)
    for i in range(8):
        x = 0.8 + i * 3.0
        for s in (-1, 1):
            lathe(g, dark, [[(0.22, -8.0), (0.22, 0.45)], [(0.22, 0.45), (0.0, 0.45)]], 10, (x, 0, s * (width / 2 - 0.1)))
    for s in (-1, 1):
        box(g, dark, (length / 2, -0.35, s * (width / 2 - 0.1)), (length / 2, 0.12, 0.1), 1.0)
    box(g, rope, (length - 0.4, 0.55, 1.4), (0.05, 0.05, 0.05))
    m.write(os.path.join(OUT, "jetty.glb"))


# ----------------------------------------------------------------------------------------------
# boats
# ----------------------------------------------------------------------------------------------

def loft(g, mat_lo, mat_hi, sections, break_y=None):
    """sections: [(z, [(x, y), ...])] where each profile runs from the keel (x = 0) outward to the gunwale on the
    +x side (mirrored). Flat-shaded quads between sections; the profile segments above break_y use mat_hi."""
    for k in range(len(sections) - 1):
        z0, p0 = sections[k]
        z1, p1 = sections[k + 1]
        for i in range(len(p0) - 1):
            mat = mat_hi if (break_y is not None and (p0[i][1] + p0[i + 1][1]) / 2 > break_y) else mat_lo
            for s in (1, -1):
                q = [(s * p0[i][0], p0[i][1], z0), (s * p0[i + 1][0], p0[i + 1][1], z0),
                     (s * p1[i + 1][0], p1[i + 1][1], z1), (s * p1[i][0], p1[i][1], z1)]
                cen = (0.0, p0[0][1] + 0.2, (z0 + z1) / 2)
                qc = mul(add(add(q[0], q[1]), add(q[2], q[3])), 0.25)
                # the hull is a shell: the outside faces away from the centre line
                g.quad(mat, q, [(0, 0), (1, 0), (1, 1), (0, 1)], sub(qc, cen))
    # the transom (stern) closes the shell
    z, prof = sections[-1]
    for s in (1, -1):
        for i in range(len(prof) - 1):
            g.quad(mat_lo, [(s * prof[i][0], prof[i][1], z), (s * prof[i + 1][0], prof[i + 1][1], z),
                            (0, prof[i + 1][1], z), (0, prof[i][1], z)], None, (0, 0, 1))


def make_motorboat():
    m = Model("motorboat")
    hull_lo = m.material("hull_blue", (0.04, 0.12, 0.3), 0.35, 0.1)
    hull_hi = m.material("hull_white", (0.9, 0.92, 0.94), 0.35, 0.05)
    seat = m.material("seat", (0.75, 0.72, 0.65), 0.7)
    deck = m.material("deck", (1, 1, 1), 0.85, tex=WOOD)
    black = m.material("motor", (0.03, 0.03, 0.035), 0.5, 0.4)
    glass = m.material("glass", (0.35, 0.5, 0.58), 0.05, 0.0, double=True)
    steel = m.material("steel", (0.7, 0.72, 0.75), 0.3, 1.0)
    g = m.geo()
    sections = []
    for k in range(13):
        t = k / 12.0
        z = -3.0 + 6.0 * t
        beam = 1.1 * (math.sin(min(1.0, t * 1.5) * math.pi / 2) ** 0.7)
        if t > 0.9:
            beam = 1.1
        keel = -0.45 * (0.55 + 0.45 * min(1.0, t * 2.2))
        gun = 0.55 + 0.35 * max(0.0, 1.0 - t * 4.0) ** 1.5      # bow sweeps up
        chine = (beam * 0.8, keel * 0.35 - 0.02 if t > 0.1 else gun - 0.1)
        sections.append((z, [(0.02, keel), (beam * 0.55, keel * 0.78), chine,
                             (beam * 0.97, 0.15), (beam, gun)]))
    loft(g, hull_lo, hull_hi, sections, break_y=0.05)
    # floor, seats, console, windshield, motor
    hull_floor = [(-0.9, -0.28, 2.6), (0.9, -0.28, 2.6)]
    box(g, deck, (0, -0.1, 0.3), (0.85, 0.03, 2.5), 1.0)
    box(g, seat, (0, 0.25, 2.1), (0.9, 0.18, 0.35))
    box(g, seat, (0, 0.5, 2.5), (0.9, 0.3, 0.06))
    box(g, hull_hi, (0.45, 0.45, -0.1), (0.35, 0.35, 0.45))
    box(g, black, (0.45, 0.82, -0.25), (0.22, 0.03, 0.1))
    hexa(g, glass, [(-0.9, 0.55, -0.7), (0.9, 0.55, -0.7), (-0.9, 1.15, -0.55), (0.9, 1.15, -0.55),
                    (-0.9, 0.57, -0.74), (0.9, 0.57, -0.74), (-0.9, 1.17, -0.59), (0.9, 1.17, -0.59)], 1.0)
    box(g, steel, (-0.9, 0.9, -0.62), (0.03, 0.35, 0.03))
    box(g, steel, (0.9, 0.9, -0.62), (0.03, 0.35, 0.03))
    box(g, black, (0, 0.55, 3.15), (0.18, 0.45, 0.25))
    box(g, black, (0, -0.15, 3.25), (0.1, 0.5, 0.12))
    box(g, black, (0, -0.55, 3.3), (0.05, 0.12, 0.2))
    m.write(os.path.join(OUT, "motorboat.glb"))


def make_kayak():
    m = Model("kayak")
    hull = m.material("hull_yellow", (0.95, 0.72, 0.05), 0.35)
    under = m.material("hull_dark", (0.12, 0.12, 0.14), 0.4)
    black = m.material("black", (0.04, 0.04, 0.045), 0.6)
    blade = m.material("blade", (0.85, 0.1, 0.08), 0.5)
    shaft = m.material("shaft", (0.1, 0.1, 0.12), 0.4, 0.6)
    g = m.geo()
    sections = []
    n = 16
    for k in range(n + 1):
        t = k / n
        z = -2.3 + 4.6 * t
        taper = math.sin(math.pi * t) ** 0.65
        beam = 0.31 * max(taper, 0.03)
        rise = 0.16 * (abs(2 * t - 1) ** 3)          # bow and stern sweep up
        keel = -0.12 + rise * 0.8
        gun = 0.18 + rise * 1.2
        sections.append((z, [(0.01, keel), (beam * 0.7, keel + 0.06 * (1 + taper)), (beam, 0.0 + rise * 0.4), (beam * 0.85, gun)]))
    loft(g, under, hull, sections, break_y=-0.01)
    # deck: close the top
    for k in range(n):
        z0, p0 = sections[k]
        z1, p1 = sections[k + 1]
        for s in (1, -1):
            g.quad(hull, [(s * p0[-1][0], p0[-1][1], z0), (s * p1[-1][0], p1[-1][1], z1),
                          (0, p1[-1][1] + 0.05, z1), (0, p0[-1][1] + 0.05, z0)], None, (0, 1, 0))
    # cockpit coaming and seat
    for k in range(20):
        a0, a1 = k / 20 * 2 * math.pi, (k + 1) / 20 * 2 * math.pi
        def pt(a, r_up):
            return (0.2 * math.cos(a), 0.2 + r_up, 0.0 + 0.45 * math.sin(a))
        g.quad(black, [pt(a0, 0), pt(a1, 0), pt(a1, 0.08), pt(a0, 0.08)], None, (math.cos(a0), 0, math.sin(a0)))
    box(g, black, (0, 0.05, 0.1), (0.14, 0.03, 0.2))
    # paddle on the deck (own node so a script can pick it up)
    p = m.geo("paddle", (0.0, 0.38, -0.25))
    box(p, shaft, (0, 0, 0), (1.1, 0.018, 0.018), yaw=0)
    for s in (-1, 1):
        hexa(p, blade, [(s * 1.05, -0.02, -0.11), (s * 1.45, -0.02, -0.09), (s * 1.05, 0.02, -0.11),
                        (s * 1.45, 0.02, -0.09), (s * 1.05, -0.02, 0.11), (s * 1.45, -0.02, 0.09),
                        (s * 1.05, 0.02, 0.11), (s * 1.45, 0.02, 0.09)], 1.0)
    m.write(os.path.join(OUT, "kayak.glb"))


def make_paper_boat():
    m = Model("paper_boat")
    red = m.material("paper_red", (0.9, 0.06, 0.05), 0.7, double=True)
    fold = m.material("paper_fold", (0.75, 0.04, 0.04), 0.7, double=True)
    g = m.geo()
    bl, br = (-0.17, 0.0, -0.3), (0.17, 0.0, -0.3)
    sl, sr = (-0.17, 0.0, 0.3), (0.17, 0.0, 0.3)
    fl, fr = (-0.30, 0.24, -0.44), (0.30, 0.24, -0.44)
    rl, rr = (-0.30, 0.24, 0.44), (0.30, 0.24, 0.44)
    bow, stern = (0.0, 0.42, -0.5), (0.0, 0.42, 0.5)
    mid = (0, 0.12, 0)
    g.quad(red, [bl, sl, rl, fl], None, (-1, 0.3, 0))
    g.quad(red, [br, fr, rr, sr], None, (1, 0.3, 0))
    g.quad(red, [bl, br, sr, sl], None, (0, -1, 0))
    g.quad(fold, [bl, br, fr, fl], None, (0, 0.5, -1))
    g.quad(fold, [sl, sr, rr, rl][::-1], None, (0, 0.5, 1))
    g.tri(fold, fl, fr, bow, None, (0, 0.5, -1))
    g.tri(fold, rl, rr, stern, None, (0, 0.5, 1))
    # the sail (the middle fold) as a double-sided triangle
    g.tri(red, bow, stern, (0.0, 0.78, 0.0), None, (1, 0, 0))
    g.tri(red, bow, (0.0, 0.78, 0.0), stern, None, (-1, 0, 0))
    m.write(os.path.join(OUT, "paper_boat.glb"))


def main():
    print("props ->", OUT)
    textures()
    make_dam()
    make_spillway()
    make_houses()
    make_church()
    make_bridge()
    make_jetty()
    make_motorboat()
    make_kayak()
    make_paper_boat()


if __name__ == "__main__":
    main()
