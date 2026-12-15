#!/usr/bin/env python3
"""Generates assets/models/reference-2/: a flying war robot with a plasma cannon (robot.glb), all
polished silver metal with a black glass canopy, and a plain round floor for its viewer scene
(ground.glb).

Pure Python (no numpy): python3 -I tools/make_reference_2.py  (from examples/hello)

glTF 2.0, Y up, front +Z, metres. Body 1.6 m long; the cannon reaches 1.9 m ahead of the centre.
"""
import json
import math
import os
import struct

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "..", "assets", "models", "reference-2")

# ------------------------------------------------------------------------------------------------
# math
# ------------------------------------------------------------------------------------------------

def ident():
    return [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]


def mat_mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def translate(x, y, z):
    m = ident()
    m[0][3], m[1][3], m[2][3] = x, y, z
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


def normalize(v):
    l = math.sqrt(sum(c * c for c in v)) or 1.0
    return tuple(c / l for c in v)


def xform_n(m, n):  # rigid transforms only
    return normalize([m[i][0] * n[0] + m[i][1] * n[1] + m[i][2] * n[2] for i in range(3)])


def norm2(x, y):
    l = math.hypot(x, y) or 1.0
    return x / l, y / l


# ------------------------------------------------------------------------------------------------
# geometry
# ------------------------------------------------------------------------------------------------

class Mesh:
    def __init__(self):
        self.prims = {}

    def add(self, mat, verts, tris, m=None):
        """verts: [(p, n, uv)], tris: [(a, b, c)]; winding is fixed to face the normals."""
        m = m or ident()
        P, N, U, I = self.prims.setdefault(mat, [[], [], [], []])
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
            if sum(fn[i] * vn[i] for i in range(3)) < 0:
                b, c = c, b
            I.extend((base + a, base + b, base + c))


def ellipsoid(mesh, mat, rx, ry, rz, m=None, rings=48, segments=96):
    verts, tris = [], []
    cols = segments + 1
    for i in range(rings + 1):
        th = math.pi * i / rings
        st, ct = math.sin(th), math.cos(th)
        for j in range(cols):
            ph = 2 * math.pi * j / segments
            x, y, z = rx * st * math.sin(ph), -ry * ct, rz * st * math.cos(ph)
            n = normalize((x / (rx * rx), y / (ry * ry), z / (rz * rz)))
            verts.append(((x, y, z), n, (j / segments, i / rings)))
    for i in range(rings):
        for j in range(segments):
            a, b = i * cols + j, i * cols + j + 1
            c, d = a + cols, b + cols
            if i > 0:
                tris.append((a, b, d))
            if i < rings - 1:
                tris.append((a, d, c))
    mesh.add(mat, verts, tris, m)


def lathe(mesh, strips, m=None, segments=64):
    """Surface of revolution about +Y. strips: [(material, [(r, y), ...])]; strips meet at hard edges."""
    for mat, pts in strips:
        seg_n = [norm2(pts[i][1] - pts[i - 1][1], -(pts[i][0] - pts[i - 1][0])) for i in range(1, len(pts))]
        pn = []
        for i in range(len(pts)):
            a = seg_n[max(0, i - 1)]
            b = seg_n[min(len(seg_n) - 1, i)]
            pn.append(norm2(a[0] + b[0], a[1] + b[1]))
        verts, tris = [], []
        cols = segments + 1
        for i, (r, y) in enumerate(pts):
            nr, ny = pn[i]
            for j in range(cols):
                t = 2 * math.pi * j / segments
                st, ct = math.sin(t), math.cos(t)
                verts.append(((r * st, y, r * ct), (nr * st, ny, nr * ct), (j / segments, i / max(1, len(pts) - 1))))
        for i in range(len(pts) - 1):
            for j in range(segments):
                a, b = i * cols + j, i * cols + j + 1
                c, d = a + cols, b + cols
                if pts[i][0] > 1e-6:
                    tris.append((a, b, d))
                if pts[i + 1][0] > 1e-6:
                    tris.append((a, d, c))
        mesh.add(mat, verts, tris, m)


def ring_band(mesh, mat, rx, ry, z0, z1, m=None, segments=96):
    """Elliptical band around the Z axis between z0 and z1 (outward normals), with small lips."""
    verts, tris = [], []
    for j in range(segments + 1):
        t = 2 * math.pi * j / segments
        x, y = rx * math.cos(t), ry * math.sin(t)
        n = normalize((x / (rx * rx), y / (ry * ry), 0))
        verts.append(((x, y, z0), n, (j / segments, 0)))
        verts.append(((x, y, z1), n, (j / segments, 1)))
    for j in range(segments):
        a, b, c, d = 2 * j, 2 * j + 1, 2 * j + 2, 2 * j + 3
        tris += [(a, c, d), (a, d, b)]
    mesh.add(mat, verts, tris, m)


# ------------------------------------------------------------------------------------------------
# model
# ------------------------------------------------------------------------------------------------

MATERIALS = {
    # name: base color (linear), metallic, roughness, emissive, emissive strength
    "silver": ((0.95, 0.96, 0.97), 1.0, 0.28, None, 0),
    "steel": ((0.42, 0.43, 0.46), 1.0, 0.32, None, 0),
    "black_glass": ((0.004, 0.004, 0.006), 0.0, 0.03, None, 0),
    "bore": ((0.01, 0.01, 0.012), 0.6, 0.6, None, 0),
    "plasma": ((0.05, 0.1, 0.12), 0.0, 0.3, (0.35, 0.85, 1.0), 45.0),
    "thruster": ((0.05, 0.08, 0.12), 0.0, 0.4, (0.3, 0.6, 1.0), 18.0),
}

BODY = (0.5, 0.42, 0.8)  # ellipsoid radii x, y, z
FWD = rot_x(90)  # lathe axis +Y -> +Z (front)
BACK = rot_x(-90)  # lathe axis +Y -> -Z


def body_half(z):
    """Half width and half height of the hull's cross section at z."""
    k = math.sqrt(max(0.0, 1 - (z / BODY[2]) ** 2))
    return BODY[0] * k, BODY[1] * k


def build_robot():
    mesh = Mesh()

    # hull
    ellipsoid(mesh, "silver", *BODY)
    for z in (-0.42, 0.05):  # steel panel bands around the hull
        hx, hy = body_half(z)
        ring_band(mesh, "steel", hx * 1.012 + 0.004, hy * 1.012 + 0.004, z - 0.025, z + 0.025)

    # black glass canopy: a long teardrop bubble on the upper front, sloping down to the nose
    ellipsoid(mesh, "black_glass", 0.3, 0.17, 0.52, chain(translate(0, 0.3, 0.24), rot_x(15)))
    # steel frame under the canopy rim
    ellipsoid(mesh, "steel", 0.32, 0.06, 0.54, chain(translate(0, 0.245, 0.22), rot_x(15)))

    # dorsal fin (sensor) and antenna
    ellipsoid(mesh, "silver", 0.03, 0.16, 0.24, chain(translate(0, 0.4, -0.42), rot_x(-20)), rings=24, segments=48)
    lathe(mesh, [("steel", [(0.012, 0.0), (0.012, 0.28), (0.0, 0.29)])], translate(0.12, 0.33, -0.35), segments=16)
    ellipsoid(mesh, "plasma", 0.02, 0.02, 0.02, translate(0.12, 0.63, -0.35), rings=12, segments=24)

    # plasma cannon under the nose, pointing forward
    cy = -0.12
    gun = chain(translate(0, cy, 0), FWD)
    lathe(mesh, [
        ("silver", [(0.0, -0.05), (0.18, -0.05), (0.215, 0.1), (0.215, 0.68), (0.18, 0.8)]),
        ("steel", [(0.18, 0.8), (0.13, 0.82), (0.13, 1.74)]),
        ("silver", [(0.13, 1.74), (0.17, 1.77), (0.185, 1.88), (0.145, 1.92)]),
        ("bore", [(0.145, 1.92), (0.1, 1.9), (0.1, 1.8)]),
        ("plasma", [(0.1, 1.8), (0.0, 1.8)]),
    ], gun, segments=64)
    coils = (0.95, 1.15, 1.35, 1.55)
    for c in coils:  # accelerator coils
        lathe(mesh, [("silver", [(0.13, c - 0.04), (0.165, c - 0.035), (0.172, c), (0.165, c + 0.035), (0.13, c + 0.04)])],
              gun, segments=64)
    for a, b in zip(coils, coils[1:]):  # glowing plasma between the coils
        mid = (a + b) / 2
        lathe(mesh, [("plasma", [(0.131, mid - 0.012), (0.137, mid), (0.131, mid + 0.012)])], gun, segments=48)
    # side rails along the barrel
    for sx in (-1, 1):
        lathe(mesh, [("steel", [(0.0, 0.0), (0.025, 0.02), (0.025, 0.9), (0.0, 0.93)])],
              chain(translate(sx * 0.15, cy - 0.04, 0.75), FWD), segments=16)

    # stub wings with engine pods (it flies)
    for sx in (-1, 1):
        ellipsoid(mesh, "silver", 0.34, 0.045, 0.22, chain(translate(sx * 0.6, -0.02, -0.18), rot_z(sx * -8)),
                  rings=24, segments=64)
        pod = chain(translate(sx * 0.86, -0.07, -0.2), FWD)
        lathe(mesh, [
            ("thruster", [(0.0, -0.26), (0.09, -0.26)]),
            ("steel", [(0.09, -0.26), (0.11, -0.33), (0.135, -0.33), (0.135, -0.28)]),
            ("silver", [(0.135, -0.28), (0.145, -0.2), (0.145, 0.12), (0.12, 0.24), (0.07, 0.3), (0.0, 0.32)]),
        ], pod, segments=48)
        lathe(mesh, [("steel", [(0.15, -0.05), (0.155, -0.03), (0.155, 0.03), (0.15, 0.05)])], pod, segments=48)
        # lift thruster under the pod
        lathe(mesh, [("steel", [(0.07, 0.0), (0.075, 0.03)]), ("thruster", [(0.06, 0.0), (0.0, 0.0)])],
              chain(translate(sx * 0.86, -0.2, -0.2), rot_x(180)), segments=24)

    # main rear thruster
    lathe(mesh, [
        ("thruster", [(0.0, 0.76), (0.13, 0.76)]),
        ("steel", [(0.13, 0.76), (0.16, 0.86), (0.2, 0.86), (0.2, 0.7), (0.17, 0.62)]),
    ], BACK, segments=64)
    return mesh


def build_ground():
    mesh = Mesh()
    segs, R = 96, 7.0
    verts = [((0, 0, 0), (0, 1, 0), (0.5, 0.5))]
    for j in range(segs):
        t = 2 * math.pi * j / segs
        verts.append(((R * math.sin(t), 0, R * math.cos(t)), (0, 1, 0), (0.5 + 0.5 * math.sin(t), 0.5 + 0.5 * math.cos(t))))
    tris = [(0, 1 + j, 1 + (j + 1) % segs) for j in range(segs)]
    mesh.add("floor", verts, tris)
    return mesh


# ------------------------------------------------------------------------------------------------
# GLB writer
# ------------------------------------------------------------------------------------------------

def write_glb(path, name, mesh, materials):
    buf = bytearray()
    views, accessors = [], []

    def add_acc(fmt, ctype, typ, values, count, target, minmax=None):
        while len(buf) % 4:
            buf.append(0)
        data = struct.pack("<" + fmt * len(values), *values)
        views.append({"buffer": 0, "byteOffset": len(buf), "byteLength": len(data), "target": target})
        buf.extend(data)
        a = {"bufferView": len(views) - 1, "componentType": ctype, "count": count, "type": typ}
        if minmax:
            a["min"], a["max"] = minmax
        accessors.append(a)
        return len(accessors) - 1

    mat_names = list(materials)
    prims = []
    for mat, (P, N, U, I) in mesh.prims.items():
        mn = [min(p[k] for p in P) for k in range(3)]
        mx = [max(p[k] for p in P) for k in range(3)]
        pa = add_acc("f", 5126, "VEC3", [c for p in P for c in p], len(P), 34962, (mn, mx))
        na = add_acc("f", 5126, "VEC3", [c for p in N for c in p], len(N), 34962)
        ua = add_acc("f", 5126, "VEC2", [c for p in U for c in p], len(U), 34962)
        big = len(P) > 65535
        ia = add_acc("I" if big else "H", 5125 if big else 5123, "SCALAR", I, len(I), 34963)
        prims.append({"attributes": {"POSITION": pa, "NORMAL": na, "TEXCOORD_0": ua}, "indices": ia,
                      "material": mat_names.index(mat)})

    gl_mats = []
    for mname, (col, metal, rough, emis, strength) in materials.items():
        m = {"name": mname, "pbrMetallicRoughness": {"baseColorFactor": [*col, 1.0], "metallicFactor": metal,
                                                     "roughnessFactor": rough}}
        if emis:
            m["emissiveFactor"] = list(emis)
            m["extensions"] = {"KHR_materials_emissive_strength": {"emissiveStrength": strength}}
        gl_mats.append(m)

    while len(buf) % 4:
        buf.append(0)
    gltf = {
        "asset": {"version": "2.0", "generator": "make_reference_2.py"},
        "scene": 0, "scenes": [{"name": name, "nodes": [0]}],
        "nodes": [{"name": name, "mesh": 0}],
        "meshes": [{"name": name, "primitives": prims}],
        "materials": gl_mats, "accessors": accessors, "bufferViews": views,
        "buffers": [{"byteLength": len(buf)}],
    }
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
    print(f"wrote {os.path.normpath(path)}: {len(out) / 1e3:.0f} kB, {tris} triangles")


def main():
    robot = build_robot()
    write_glb(os.path.join(OUT_DIR, "robot.glb"), "WarRobot", robot,
              {k: MATERIALS[k] for k in robot.prims})
    write_glb(os.path.join(OUT_DIR, "ground.glb"), "Ground", build_ground(),
              {"floor": ((0.16, 0.165, 0.17), 0.0, 0.85, None, 0)})


if __name__ == "__main__":
    main()
