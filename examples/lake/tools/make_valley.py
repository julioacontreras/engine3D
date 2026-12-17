#!/usr/bin/env python3
"""Generates the valley of "Embalse": assets/terrain/height.png (16-bit grayscale heightmap),
assets/terrain/road.gltf (the old road, draped on the ground) and assets/terrain/valley.json (key
coordinates that tools/make_scene.py and the scripts use). Pure Python, no dependencies:

    python3 -I examples/lake/tools/make_valley.py [--preview out.png]

World (metres, terrain entity at the origin, y = height; the terrain is 2048 m square with height
scale HEIGHT, so the heightmap covers y 0..HEIGHT; the image is 1025 x 1025: one pixel = 2 m):
  * the river enters from the west (-x) edge in a meadow valley and runs east;
  * the reservoir (full level 120 m, about 560 x 430 m, 27 m deep at the dam) fills the basin;
  * a flat village terrace at 105 m (15 m under the full level) on the south shore;
  * an old road along the basin floor, crossing the old river bed on a stone bridge;
  * the concrete dam in a narrow notch at x = -14 .. 20 (its profile is also baked in the
    heightmap so the water cannot leak past it), a bell-mouth spillway 56 m upstream of it;
  * a gorge below the dam that runs east and leaves the map at x = +1024 (open border).
"""
import json
import math
import os
import struct
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
GAME = os.path.normpath(os.path.join(HERE, ".."))
OUT_DIR = os.path.join(GAME, "assets", "terrain")

SIZE = 2048.0          # metres (terrain `size`)
N = 1025               # image side: pixel i is local x = 2 i, world x = -1024 + 2 i
STEP = SIZE / (N - 1)
HALF = SIZE / 2
HEIGHT = 300.0         # terrain `height`: white = 300 m
LEVEL = 120.0          # full reservoir level
TERRACE = 105.0
DAM_X0, DAM_CREST, DAM_TOE, DAM_CREST_Y, DAM_BASE_Y = -14.0, -6.5, 20.0, 126.0, 80.0
SPILLWAY = (-70.0, 0.0)
BODY = (-390.0, 10.0, 255.0, 200.0)   # lake body ellipse: cx, cz, semi-axis x, semi-axis z


def smoothstep(a, b, x):
    t = min(1.0, max(0.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    return a + (b - a) * t


def smin(a, b, k):
    h = max(k - abs(a - b), 0.0) / k
    return min(a, b) - h * h * k * 0.25


def smax(a, b, k):
    return -smin(-a, -b, k)


# ---------------------------------------------------------------------------------------------
# value noise
# ---------------------------------------------------------------------------------------------

def _hash(ix, iz, seed):
    h = (ix * 374761393 + iz * 668265263 + seed * 144665) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFF) / 65535.0


def vnoise(x, z, seed):
    ix, iz = math.floor(x), math.floor(z)
    fx, fz = x - ix, z - iz
    fx, fz = fx * fx * (3 - 2 * fx), fz * fz * (3 - 2 * fz)
    a, b = _hash(ix, iz, seed), _hash(ix + 1, iz, seed)
    c, d = _hash(ix, iz + 1, seed), _hash(ix + 1, iz + 1, seed)
    return mix(mix(a, b, fx), mix(c, d, fx), fz)


def ridged(x, z, seed, octaves=5):
    amp, freq, total, norm = 1.0, 1.0, 0.0, 0.0
    for o in range(octaves):
        n = 1.0 - abs(2.0 * vnoise(x * freq, z * freq, seed + o) - 1.0)
        total += n * n * amp
        norm += amp
        amp *= 0.5
        freq *= 2.1
    return total / norm


def fbm(x, z, seed, octaves=4):
    amp, freq, total, norm = 1.0, 1.0, 0.0, 0.0
    for o in range(octaves):
        total += vnoise(x * freq, z * freq, seed + 31 * o) * amp
        norm += amp
        amp *= 0.5
        freq *= 2.0
    return total / norm


# coarse noise fields (8 m spacing), sampled bilinearly
CN = 257
CSTEP = SIZE / (CN - 1)


def build_coarse():
    mount = [[0.0] * CN for _ in range(CN)]
    shore = [[0.0] * CN for _ in range(CN)]
    for j in range(CN):
        z = -HALF + j * CSTEP
        for i in range(CN):
            x = -HALF + i * CSTEP
            mount[j][i] = ridged(x / 700.0 + 3.1, z / 700.0 - 1.7, 11)
            shore[j][i] = fbm(x / 140.0, z / 140.0, 71, 3)
    return mount, shore


def sample_coarse(field, x, z):
    fx = (x + HALF) / CSTEP
    fz = (z + HALF) / CSTEP
    i = min(CN - 2, max(0, int(fx)))
    j = min(CN - 2, max(0, int(fz)))
    tx, tz = fx - i, fz - j
    a = field[j][i] * (1 - tx) + field[j][i + 1] * tx
    b = field[j + 1][i] * (1 - tx) + field[j + 1][i + 1] * tx
    return a * (1 - tz) + b * tz


# ---------------------------------------------------------------------------------------------
# the valley
# ---------------------------------------------------------------------------------------------

def river_z(x):
    """Centre line of the river (upper valley and the old bed across the basin), z for x."""
    s = smoothstep(-780.0, -180.0, x)
    wiggle = 22.0 * math.sin(x / 85.0) * (1 - smoothstep(-700.0, -300.0, x))
    return mix(-120.0, -2.0, s) + wiggle


def river_bed(x):
    """Bed level of the upper river (x < -640): 119.2 at the lake, rising 5% upstream."""
    up = max(0.0, -640.0 - x)
    # 3% slope with two small rapids (1 m steps) at x = -780 and -880
    return 119.2 + 0.03 * up + 1.0 * (1 - smoothstep(-800.0, -770.0, x)) \
        + 1.0 * (1 - smoothstep(-900.0, -870.0, x))


def gorge_z(x):
    return 40.0 * math.sin((x + 14.0) / 170.0) * smoothstep(0.0, 160.0, x + 14.0)


def gorge_bed(x):
    return 88.0 - 0.047 * (x + 14.0)


def dam_top(x):
    """Height of the dam's profile (concrete) at x, or None outside it."""
    if x < DAM_X0 or x > DAM_TOE:
        return None
    if x <= DAM_CREST:
        return DAM_CREST_Y
    return mix(DAM_CREST_Y, 87.0, (x - DAM_CREST) / (DAM_TOE - DAM_CREST))


def height(x, z, mount, shore):
    # mountains
    rad = math.hypot(x + 300.0, z)
    ridge = sample_coarse(mount, x, z)
    m = 150.0 + 150.0 * max(0.0, ridge - 0.24) + 40.0 * smoothstep(250.0, 1000.0, rad)
    # reservoir basin: q > 0 inside the shore, depth by q
    cx, cz, ax, az = BODY
    sh = (sample_coarse(shore, x, z) - 0.5) * 0.22
    r = math.hypot((x - cx) / ax, (z - cz) / az) * (1.0 + sh)
    q_body = 1.0 - r
    hw = mix(74.0, 50.0, smoothstep(-190.0, 0.0, x))
    q_arm = min(1.0 - abs(z) / hw, (x + 215.0) / 70.0)
    q = smax(q_body, q_arm, 0.15)
    if q > 0:
        depth = 27.0 * smoothstep(0.0, 0.6, q) ** 0.9 * (0.5 + 0.5 * smoothstep(-640.0, -80.0, x))
        t = LEVEL - depth
    else:
        t = LEVEL + 190.0 * (-q) ** 1.35   # a gentle beach first, then the valley wall
    h = smin(m, t, 12.0)
    # village terrace on the south shore (flat, 15 m under the full level)
    tx = max(abs(x + 445.0) - 125.0, 0.0)
    tz = max(abs(z - 120.0) - 58.0, 0.0)
    w = 1.0 - smoothstep(0.0, 34.0, math.hypot(tx, tz))
    h = mix(h, TERRACE, w)
    # upper river valley (x < -560, fading into the basin)
    if x < -560.0:
        fade = smoothstep(-560.0, -640.0, x)
        d = abs(z - river_z(x))
        tv = river_bed(x) + 0.34 * max(0.0, d - 12.0) ** 1.15
        tv -= 2.6 * (1 - smoothstep(4.0, 9.0, d))  # the channel itself: 8-10 m wide, 2.6 m deep
        tv += 300.0 * (1 - fade)
        h = min(h, tv)
    # the old river bed across the basin floor (3 m channel)
    if -660.0 < x < -40.0:
        d = abs(z - river_z(x))
        h -= 3.0 * (1 - smoothstep(2.0, 15.0, d)) * smoothstep(-660.0, -600.0, x) * (1 - w)
    # gorge below the dam
    if x > DAM_X0 - 4.0:
        d = abs(z - gorge_z(x))
        tg = gorge_bed(x) + 1.0 * max(0.0, d - 7.0) ** 1.12
        k = smoothstep(DAM_X0 - 4.0, DAM_X0 + 6.0, x)
        h = min(h, mix(h, tg, k)) if k < 1 else min(h, tg)
    # the dam itself is part of the ground, so water can not leak past it
    dt = dam_top(x)
    if dt is not None:
        edge = 1.0 - smoothstep(60.0, 74.0, abs(z))
        if edge > 0:
            h = max(h, mix(h, dt - 0.4, edge))
    return h


# ---------------------------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------------------------

def write_png16(path, size, rows):
    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    raw = bytearray()
    for row in rows:
        raw.append(0)
        raw.extend(struct.pack(">%dH" % size, *row))
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 16, 0, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def write_png8(path, w, h, rows):
    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    raw = bytearray()
    for row in rows:
        raw.append(0)
        raw.extend(bytes(row))
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    mount, shore = build_coarse()
    grid = []
    for j in range(N):
        z = -HALF + j * STEP
        grid.append([height(-HALF + i * STEP, z, mount, shore) for i in range(N)])
    print("height range %.1f .. %.1f" % (min(min(r) for r in grid), max(max(r) for r in grid)))
    rows = [[min(65535, max(0, int(round(h / HEIGHT * 65535)))) for h in row] for row in grid]
    write_png16(os.path.join(OUT_DIR, "height.png"), N, rows)

    def ground(x, z):
        fx = (x + HALF) / STEP
        fz = (z + HALF) / STEP
        i = min(N - 2, max(0, int(fx)))
        j = min(N - 2, max(0, int(fz)))
        tx, tz = fx - i, fz - j
        a = grid[j][i] * (1 - tx) + grid[j][i + 1] * tx
        b = grid[j + 1][i] * (1 - tx) + grid[j + 1][i + 1] * tx
        return a * (1 - tz) + b * tz

    # lake volume: flood fill from the spillway below the full level (cells of STEP x STEP)
    si = int((SPILLWAY[0] + HALF) / STEP)
    sj = int((SPILLWAY[1] + HALF) / STEP)
    seen = {(si, sj)}
    todo = [(si, sj)]
    volume, area, deepest = 0.0, 0, 0.0
    while todo:
        i, j = todo.pop()
        d = LEVEL - grid[j][i]
        volume += d * STEP * STEP
        area += 1
        deepest = max(deepest, d)
        for ni, nj in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if 0 <= ni < N and 0 <= nj < N and (ni, nj) not in seen and grid[nj][ni] < LEVEL:
                seen.add((ni, nj))
                todo.append((ni, nj))
    xs = [HALF * 0 - HALF + i * STEP for (i, j) in seen]
    zs = [-HALF + j * STEP for (i, j) in seen]

    # the old road (draped on the ground): waypoints on the basin floor
    bridge_c = (-240.0, river_z(-240.0))
    road = [(-668, river_z(-668) + 40), (-640, 52), (-590, 92), (-545, 112), (-445, 117), (-345, 112),
            (-300, 90), (-270, 52), (-252, 22), (bridge_c[0] - 10, bridge_c[1] + 24),
            bridge_c, (bridge_c[0] + 6, bridge_c[1] - 24), (-205, -50), (-150, -66), (-100, -70), (-52, -72)]
    # a smooth curve through them (Catmull-Rom), 3 m apart
    pts = []
    for k in range(len(road) - 1):
        p0 = road[max(0, k - 1)]
        p1, p2 = road[k], road[k + 1]
        p3 = road[min(len(road) - 1, k + 2)]
        n = max(2, int(math.dist(p1, p2) / 3.0))
        for s in range(n):
            t = s / n
            t2, t3 = t * t, t * t * t
            pts.append(tuple(0.5 * ((2 * p1[a]) + (-p0[a] + p2[a]) * t + (2 * p0[a] - 5 * p1[a] + 4 * p2[a] - p3[a]) * t2
                                    + (-p0[a] + 3 * p1[a] - 3 * p2[a] + p3[a]) * t3) for a in range(2)))
    pts.append(road[-1])
    write_road(os.path.join(OUT_DIR, "road.gltf"), pts, ground, bridge_c)

    # jetty: on the north shore, where the ground crosses the full level going north at x = -300
    jx = -330.0
    jz = 0.0
    while ground(jx, jz) < LEVEL - 0.5 and jz > -400:
        jz -= 1.0
    info = {
        "terrain": {"size": SIZE, "resolution": 2048, "height": HEIGHT, "heightmap": "assets/terrain/height.png"},
        "level": LEVEL,
        "water": {"centre": [0, 0], "size": [2000, 560], "cell_size": 2},
        "dam": {"x_upstream_face": DAM_X0, "x_toe": DAM_TOE, "crest_y": DAM_CREST_Y, "base_y": DAM_BASE_Y,
                "z": 0.0, "length": 150.0, "ground_toe": gorge_bed(DAM_TOE)},
        "spillway": {"x": SPILLWAY[0], "z": SPILLWAY[1], "floor_y": round(ground(*SPILLWAY), 2),
                     "rim_y": LEVEL - 0.8},
        "village": {"terrace_y": TERRACE, "centre": [-445.0, 120.0], "half": [125.0, 58.0],
                    "inner_half": [100.0, 38.0]},
        "bridge": {"x": bridge_c[0], "z": bridge_c[1], "floor_y": round(ground(bridge_c[0], bridge_c[1] + 14), 2)},
        "river": {"source": [-985.0, round(river_z(-985.0), 1)], "bed_at_source": round(river_bed(-985.0), 1),
                  "mouth": [-640.0, round(river_z(-640.0), 1)]},
        "gorge": {"tailrace": [32.0, round(gorge_z(32.0), 1)], "bed_at_tailrace": round(gorge_bed(32.0), 1),
                  "exit_bed": round(gorge_bed(1000.0), 1)},
        "jetty": {"x": jx, "z": jz, "shore_y": round(ground(jx, jz), 2)},
        "lake": {"volume_m3": round(volume), "area_m2": area * STEP * STEP, "deepest_m": round(deepest, 1),
                 "x_range": [min(xs), max(xs)], "z_range": [min(zs), max(zs)]},
        "river_path": [[x, round(river_z(x), 1), round(river_bed(x), 1)] for x in range(-1000, -639, 20)],
        "road": [[round(p[0], 1), round(p[1], 1)] for p in pts[::4]],
    }
    with open(os.path.join(OUT_DIR, "valley.json"), "w") as f:
        json.dump(info, f, indent=1)
    print("height.png %dx%d (16-bit), terrain height scale %.0f m" % (N, N, HEIGHT))
    for k in ("dam", "spillway", "village", "bridge", "river", "gorge", "jetty"):
        print("  %-9s %s" % (k, info[k]))
    print("  lake      volume %.0f m3, area %.0f m2, deepest %.1f m, x %s z %s" % (
        volume, area * STEP * STEP, deepest, info["lake"]["x_range"], info["lake"]["z_range"]))
    print("  full level %.1f m; drain the lake in 75 s with a rate of about %.0f m3/s" % (LEVEL, volume / 75.0))
    if "--preview" in sys.argv:
        preview(sys.argv[sys.argv.index("--preview") + 1], grid)


def preview(path, grid):
    """A hill-shaded picture of the heightmap (water at the full level in blue), for checking."""
    rows = []
    for j in range(0, N - 1, 2):
        row = []
        for i in range(0, N - 1, 2):
            h = grid[j][i]
            dx = grid[j][i + 1] - grid[j][max(0, i - 1)]
            dz = grid[j + 1][i] - grid[max(0, j - 1)][i]
            lit = max(0.0, min(1.0, 0.6 - 0.12 * (dx + dz)))
            g = 0.25 + 0.6 * lit
            c = (g * 0.6 + h / 900.0, g * 0.65 + h / 1200.0, g * 0.5)
            if h < LEVEL and -700 < -HALF + i * STEP < 0 and abs(-HALF + j * STEP) < 300:
                c = (0.1, 0.3 + 0.2 * lit, 0.55 + 0.2 * lit)
            row.extend(int(255 * min(1, v)) for v in c)
        rows.append(row)
    write_png8(path, (N - 1) // 2, (N - 1) // 2, rows)


# ---------------------------------------------------------------------------------------------
# the road mesh
# ---------------------------------------------------------------------------------------------

def write_road(path, pts, ground, bridge_c):
    """A 5 m wide gravel ribbon laid on the ground (a glTF in world coordinates; entity at the origin)."""
    width = 2.6
    pos, nrm, uv, idx = [], [], [], []
    acc = 0.0
    for k, p in enumerate(pts):
        a = pts[max(0, k - 1)]
        b = pts[min(len(pts) - 1, k + 1)]
        dx, dz = b[0] - a[0], b[1] - a[1]
        ln = math.hypot(dx, dz) or 1.0
        dx, dz = dx / ln, dz / ln
        nx, nz = -dz, dx
        if k:
            acc += math.dist(pts[k - 1], p)
        for side in (-1.0, 1.0):
            x, z = p[0] + nx * width * side, p[1] + nz * width * side
            pos.append((x, ground(x, z) + 0.06, z))
            nrm.append((0.0, 1.0, 0.0))
            uv.append((0.5 + 0.5 * side, acc / 5.0))
    for k in range(len(pts) - 1):
        a = 2 * k
        idx += [a, a + 2, a + 1, a + 1, a + 2, a + 3]
    # the bridge replaces the ribbon between its ends: drop the quads whose centre is within 11 m
    keep = []
    for t in range(0, len(idx), 6):
        cx = sum(pos[i][0] for i in idx[t:t + 6]) / 6
        cz = sum(pos[i][2] for i in idx[t:t + 6]) / 6
        if math.dist((cx, cz), bridge_c) > 11.0:
            keep += idx[t:t + 6]
    pos_b = b"".join(struct.pack("<3f", *p) for p in pos)
    nrm_b = b"".join(struct.pack("<3f", *n) for n in nrm)
    uv_b = b"".join(struct.pack("<2f", *t) for t in uv)
    idx_b = b"".join(struct.pack("<I", i) for i in keep)
    blob = pos_b + nrm_b + uv_b + idx_b
    lo = [min(p[a] for p in pos) for a in range(3)]
    hi = [max(p[a] for p in pos) for a in range(3)]
    gltf = {
        "asset": {"version": "2.0", "generator": "examples/lake/tools/make_valley.py"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"name": "old_road", "mesh": 0}],
        "meshes": [{"name": "old_road", "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                                                          "indices": 3, "material": 0}]}],
        "materials": [{"name": "gravel", "doubleSided": True,
                       "pbrMetallicRoughness": {"baseColorFactor": [0.26, 0.23, 0.19, 1.0], "metallicFactor": 0.0,
                                                "roughnessFactor": 0.95}}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3", "min": lo, "max": hi},
            {"bufferView": 1, "componentType": 5126, "count": len(nrm), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": len(uv), "type": "VEC2"},
            {"bufferView": 3, "componentType": 5125, "count": len(keep), "type": "SCALAR"}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_b), "target": 34962},
            {"buffer": 0, "byteOffset": len(pos_b), "byteLength": len(nrm_b), "target": 34962},
            {"buffer": 0, "byteOffset": len(pos_b) + len(nrm_b), "byteLength": len(uv_b), "target": 34962},
            {"buffer": 0, "byteOffset": len(pos_b) + len(nrm_b) + len(uv_b), "byteLength": len(idx_b), "target": 34963}],
        "buffers": [{"uri": "road.bin", "byteLength": len(blob)}],
    }
    with open(path.replace(".gltf", ".bin"), "wb") as f:
        f.write(blob)
    with open(path, "w") as f:
        json.dump(gltf, f)


if __name__ == "__main__":
    main()
