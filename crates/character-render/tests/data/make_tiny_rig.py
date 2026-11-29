#!/usr/bin/env python3
"""Writes tiny_rig.glb, the character-render test asset (a few KB, made by hand).

    python3 make_tiny_rig.py tiny_rig.glb    (from this folder)

Nodes (glTF Y up):
    rig (scene root, identity)
      root                      joint 0
        bone_a  t (0, 1, 0)     joint 1
          bone_b  t (0, 1, 0)   joint 2
            anchor_tip t (0, 0.5, 0)
              kit_box           rigid mesh, in anchor_tip's local space
      body                      skinned mesh (skin 0: root, bone_a, bone_b)
Materials: tint_body (opaque, factor 0.5 0.25 1.0), glass (BLEND, alpha 0.5),
           tint_kit (MASK, cutoff 0.4).
Clips: Bend (bone_b rotates 0 to 90 degrees about +Z over 1 s), Lift (root rises 1 m over 2 s).
"""
import json
import math
import struct
import sys


def pack(fmt, rows):
    return b"".join(struct.pack(fmt, *r) for r in rows)


def main(out):
    buf = bytearray()
    views = []
    accessors = []

    def add(data, target=None):
        while len(buf) % 4:
            buf.append(0)
        off = len(buf)
        buf.extend(data)
        v = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target:
            v["target"] = target
        views.append(v)
        return len(views) - 1

    def acc(rows, fmt, ctype, typ, target=None, minmax=False):
        view = add(pack(fmt, rows), target)
        a = {"bufferView": view, "componentType": ctype, "count": len(rows), "type": typ}
        if minmax:
            a["min"] = [min(r[i] for r in rows) for i in range(len(rows[0]))]
            a["max"] = [max(r[i] for r in rows) for i in range(len(rows[0]))]
        accessors.append(a)
        return len(accessors) - 1

    F, U16, U32 = 5126, 5123, 5125
    # Body: a thin column from y 0 to 2.5, four rings of 3 vertices, weights by height.
    pos, nrm, col, jn, wt = [], [], [], [], []
    for k, y in enumerate([0.0, 1.0, 2.0, 2.5]):
        for i in range(3):
            a = i / 3 * math.tau
            pos.append((0.1 * math.cos(a), y, 0.1 * math.sin(a)))
            nrm.append((math.cos(a), 0.0, math.sin(a)))
            col.append((1.0, 1.0, 1.0, 1.0) if k < 2 else (0.5, 0.5, 0.5, 1.0))
            j = [0, 1, 2, 2][k]
            jn.append((j, 0, 0, 0))
            wt.append((1.0, 0.0, 0.0, 0.0))
    idx = []
    for k in range(3):
        for i in range(3):
            a, b = k * 3 + i, k * 3 + (i + 1) % 3
            idx += [a, b, a + 3, b, b + 3, a + 3]
    # Glass: one triangle in front of the column at y 1.5, on bone_a.
    g0 = len(pos)
    for p in [(-0.2, 1.4, 0.3), (0.2, 1.4, 0.3), (0.0, 1.7, 0.3)]:
        pos.append(p)
        nrm.append((0.0, 0.0, 1.0))
        col.append((1.0, 1.0, 1.0, 1.0))
        jn.append((1, 0, 0, 0))
        wt.append((1.0, 0.0, 0.0, 0.0))
    gidx = [g0, g0 + 1, g0 + 2]

    a_pos = acc(pos, "<3f", F, "VEC3", 34962, True)
    a_nrm = acc(nrm, "<3f", F, "VEC3", 34962)
    a_col = acc(col, "<4f", F, "VEC4", 34962)
    a_jn = acc(jn, "<4H", U16, "VEC4", 34962)
    a_wt = acc(wt, "<4f", F, "VEC4", 34962)
    a_idx = acc([(i,) for i in idx], "<I", U32, "SCALAR", 34963)
    a_gidx = acc([(i,) for i in gidx], "<I", U32, "SCALAR", 34963)
    # Kit box: a single quad 0.2 m wide at its node's origin.
    kp = [(-0.1, 0.0, 0.0), (0.1, 0.0, 0.0), (0.1, 0.2, 0.0), (-0.1, 0.2, 0.0)]
    a_kpos = acc(kp, "<3f", F, "VEC3", 34962, True)
    a_kidx = acc([(i,) for i in [0, 1, 2, 0, 2, 3]], "<I", U32, "SCALAR", 34963)
    # Inverse binds: joints at y 0, 1, 2 with no rotation.
    ibm = []
    for y in [0.0, 1.0, 2.0]:
        ibm.append((1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, -y, 0, 1))
    a_ibm = acc(ibm, "<16f", F, "MAT4")
    # Clips.
    a_t1 = acc([(0.0,), (1.0,)], "<f", F, "SCALAR", None, True)
    s = math.sin(math.pi / 4)
    a_rot = acc([(0.0, 0.0, 0.0, 1.0), (0.0, 0.0, s, s)], "<4f", F, "VEC4")
    a_t2 = acc([(0.0,), (2.0,)], "<f", F, "SCALAR", None, True)
    a_tr = acc([(0.0, 0.0, 0.0), (0.0, 1.0, 0.0)], "<3f", F, "VEC3")

    doc = {
        "asset": {"version": "2.0", "generator": "make_tiny_rig.py"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [
            {"name": "rig", "children": [1, 6]},
            {"name": "root", "children": [2]},
            {"name": "bone_a", "translation": [0, 1, 0], "children": [3]},
            {"name": "bone_b", "translation": [0, 1, 0], "children": [4]},
            {"name": "anchor_tip", "translation": [0, 0.5, 0], "children": [5]},
            {"name": "kit_box", "mesh": 1},
            {"name": "body", "mesh": 0, "skin": 0},
        ],
        "skins": [{"joints": [1, 2, 3], "inverseBindMatrices": a_ibm}],
        "meshes": [
            {
                "name": "body",
                "primitives": [
                    {"attributes": {"POSITION": a_pos, "NORMAL": a_nrm, "COLOR_0": a_col, "JOINTS_0": a_jn, "WEIGHTS_0": a_wt}, "indices": a_idx, "material": 0},
                    {"attributes": {"POSITION": a_pos, "NORMAL": a_nrm, "COLOR_0": a_col, "JOINTS_0": a_jn, "WEIGHTS_0": a_wt}, "indices": a_gidx, "material": 1},
                ],
            },
            {"name": "kit_box", "primitives": [{"attributes": {"POSITION": a_kpos}, "indices": a_kidx, "material": 2}]},
        ],
        "materials": [
            {"name": "tint_body", "pbrMetallicRoughness": {"baseColorFactor": [0.5, 0.25, 1.0, 1.0]}},
            {"name": "glass", "alphaMode": "BLEND", "pbrMetallicRoughness": {"baseColorFactor": [0.6, 0.8, 1.0, 0.5]}},
            {"name": "tint_kit", "alphaMode": "MASK", "alphaCutoff": 0.4, "doubleSided": True, "pbrMetallicRoughness": {"baseColorFactor": [1.0, 0.5, 0.0, 1.0]}},
        ],
        "animations": [
            {"name": "Bend", "samplers": [{"input": a_t1, "output": a_rot, "interpolation": "LINEAR"}], "channels": [{"sampler": 0, "target": {"node": 3, "path": "rotation"}}]},
            {"name": "Lift", "samplers": [{"input": a_t2, "output": a_tr, "interpolation": "LINEAR"}], "channels": [{"sampler": 0, "target": {"node": 1, "path": "translation"}}]},
        ],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(buf)}],
    }
    while len(buf) % 4:
        buf.append(0)
    doc["buffers"][0]["byteLength"] = len(buf)
    js = json.dumps(doc, separators=(",", ":")).encode()
    while len(js) % 4:
        js += b" "
    total = 12 + 8 + len(js) + 8 + len(buf)
    with open(out, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(js), 0x4E4F534A))
        f.write(js)
        f.write(struct.pack("<II", len(buf), 0x004E4942))
        f.write(buf)


if __name__ == "__main__":
    main(sys.argv[1])
