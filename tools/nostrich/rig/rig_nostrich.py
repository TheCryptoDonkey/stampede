"""Nostrich rig: skeleton, skin weights and the Run / Idle / Jump clips for the approved round 3 bird.

    nice -n 19 blender -b --python-exit-code 1 -P rig_nostrich.py
    ... -- --no-render   build, export, seat check; no images
    ... -- --no-check    build, export, images; no seat check
    ... -- --quick       seat check on Run only, Run images only

Input (read only): round 3's saved output `../round3/nostrich_round3.blend` and its script
`../round3/build_nostrich.py`, which is executed here without its main() so its builders give the
part ranges and helpers (nothing is written beside it). Run round 3 first.

The rider is a third-party character and is never kept in the repository. Set NOSTRICH_RIDER_GLB to
its .glb for the seat check and the rider renders (it is removed before the .blend is saved).
Without it those steps are skipped with a printed note. NOSTRICH_CHARVIEW, if set, is the path of
the game's charview example binary; without it the charview step is skipped.

Output, all beside this script: nostrich_rigged.blend, nostrich_rigged.glb (the game's nostrich.glb),
rig_report.json, charview_log.txt and charview_*.png (when charview ran), and the images.

Axes as round 3: Blender Z up, the bird faces -Y, +X is the bird's left (glTF: +Z forward, +Y up, +X left).
Gait phase as the game's (race-render ostrich.rs): phase 0 = the LEFT foot (+X) touches down, ahead;
the right foot touches down at 0.5. One Run loop = one gait cycle = two steps = 24 frames.
"""
import bpy, math, os, sys, json, struct, time, subprocess
from mathutils import Vector, Matrix, Quaternion
from mathutils.bvhtree import BVHTree
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R3 = os.path.normpath(os.path.join(HERE, '..', 'round3'))
R3_SCRIPT = os.path.join(R3, 'build_nostrich.py')
R3_BLEND = os.path.join(R3, 'nostrich_round3.blend')
RIDER_GLB = os.environ.get('NOSTRICH_RIDER_GLB', '')      # optional; the rider is never in the repository
HAVE_RIDER = bool(RIDER_GLB) and os.path.isfile(RIDER_GLB)
CHARVIEW = os.environ.get('NOSTRICH_CHARVIEW', '')        # optional; a built charview example
ARGS = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
NO_RENDER, NO_CHECK, QUICK = '--no-render' in ARGS, '--no-check' in ARGS, '--quick' in ARGS
TILES = os.path.join(HERE, '_tiles')
GLB = os.path.join(HERE, 'nostrich_rigged.glb')
BLEND = os.path.join(HERE, 'nostrich_rigged.blend')
T0 = time.time()

FPS = 40
CLIPS = {'Run': 24, 'Idle': 100, 'Jump': 32}       # frames; Run and Idle loop (last frame = first)
RIDER_SCALE, RIDER_LIFT = 1.21, 0.344               # round 3: rider root = anchor_saddle + (0, 0.344, 0)
RIDER_LIFT = float(os.environ.get('RIG_RIDER_LIFT', RIDER_LIFT))   # sanity test of the seat check only
D2R = math.pi / 180


def log(*a):
    print('[rig %6.1fs]' % (time.time() - T0), *a, flush=True)


# ---------------------------------------------------------------- round 3 (read only)
bpy.ops.wm.open_mainfile(filepath=R3_BLEND)
_src = open(R3_SCRIPT).read().rstrip().splitlines()
assert _src[-1].strip() == 'main()', 'round 3 script no longer ends with main()'
R = {'__file__': R3_SCRIPT, '__name__': 'round3'}
_argv = sys.argv
sys.argv = [sys.argv[0]]                    # its own flags stay off
exec(compile('\n'.join(_src[:-1]), R3_SCRIPT, 'exec'), R)
sys.argv = _argv
with open(os.path.join(R3, 'tint.json')) as f:
    R['BODY_DETAIL_MEAN'] = json.load(f)['body_detail_mean']
R['MAT_DEF']['tint_feather']['col'] = R['feather_factor'](R['BIRD_COLOUR'])
for name in R['MAT_DEF']:
    m = bpy.data.materials.get(name)
    if m is None:                           # unused in round 3's saved file (the text label)
        m = bpy.data.materials.new(name)
        m.use_nodes = True
    R['MATS'][name] = m
R['IMAGES']['bird'] = bpy.data.images['nostrich_atlas.png']
R['IMAGES']['kit'] = bpy.data.images['nostrich_kit_atlas.png']
R['RIDER_GLB'] = RIDER_GLB
R['RIDER_SCALE'] = RIDER_SCALE
P, FWD, UP, LEFT = R['P'], R['FWD'], R['UP'], R['LEFT']
neck_at, neck_tan = R['neck_at'], R['neck_tan']
OB = bpy.data.objects
bird, root_e = OB['nostrich_body'], OB['nostrich']
kit = {k: OB[k] for k in ('kit_saddle', 'kit_goggles', 'kit_scarf')}
anchors = {k: OB[k] for k in ('anchor_head', 'anchor_eyes', 'anchor_neck', 'anchor_saddle')}
cam, sun = OB['cam'], OB['sun']
R['OUTLINED'][:] = [o for o in OB if o.type == 'MESH' and 'outline' in o.modifiers]

# the builders again (geometry only) for the part ranges; check they match the saved meshes
bird_mb = R['build_bird']()
sad_mb, _ = R['build_saddle']()
scarf_mb, _ = R['build_scarf']()
gog_mb = R['build_goggles']()
KIT_MB = {'kit_saddle': sad_mb, 'kit_scarf': scarf_mb, 'kit_goggles': gog_mb}


def check_same(ob, mb):
    me = ob.data
    assert len(me.vertices) == len(mb.v) and len(me.polygons) == len(mb.f), ob.name + ': topology differs'
    mw = ob.matrix_world
    err = max((mw @ v.co - mb.v[i]).length for i, v in enumerate(me.vertices))
    assert err < 1e-4, '%s: vertices differ by %.6f' % (ob.name, err)


check_same(bird, bird_mb)
for k, mb in KIT_MB.items():
    check_same(kit[k], mb)
log('round 3 loaded; builders match the saved meshes')
REST_ANCHORS = {k: e.matrix_world.translation.copy() for k, e in anchors.items()}


def uv(co):
    """Blender point -> (u forward, v up)."""
    return (-co.y, co.z)


# ---------------------------------------------------------------- skeleton
H_C = P(*R['HEAD_C'])
NECK_T = [0.0, 0.16, 0.33, 0.48, 0.62, 0.76, 0.88]       # neck joints along the bezier
LEG_W = R['LEG_W']
LEG_J = [(-0.03, 1.40), (0.05, 1.04), (-0.15, 0.55), (0.00, 0.07)]   # hip, knee, ankle, foot (round 3)
TOE_TIP = (0.25, 0.026)
L1, L2, L3 = [math.dist(LEG_J[i], LEG_J[i + 1]) for i in range(3)]
LTOE = math.dist(LEG_J[3], TOE_TIP)
WC, WA, WROT = R['WING_C'], R['WING_A'], R['WING_ROT']
WCS, WSN = math.cos(WROT), math.sin(WROT)


def wing_pt(x, side):
    """Point on the body surface under the wing's long axis, x in [-1 back, 1 front]."""
    u, v = WC[0] + WA * x * WCS, WC[1] + WA * x * WSN
    return P(u, v, side * R['body_half_w'](u, v))


def wing_x(co):
    u, v = uv(co)
    return ((u - WC[0]) * WCS + (v - WC[1]) * WSN) / WA


def eye_frame(side):
    d = R['eye_dir'](side)
    E = H_C + d * R['EYE_DIST']
    inner = (FWD - d * d.dot(FWD)).normalized()
    nc = (UP + FWD * 0.18 - inner * 0.22 - d * 0.10).normalized()      # the lid dome's axis (round 3)
    g = (d + FWD * 0.55 - UP * 0.10).normalized()                       # where the pupil looks
    return E, nc, g


def scarf_paths():
    """The two scarf tails' centre lines, exactly as round 3 builds them."""
    q = neck_at(R['SCARF_T'])
    C = P(q.x, q.y)
    tq = neck_tan(R['SCARF_T'])
    T = P(tq.x, tq.y).normalized()
    rn, rb = R['neck_radii'](R['SCARF_T'])
    back = (-FWD - T * (-FWD).dot(T)).normalized()
    gap = 0.022
    knot = C + back * (rn + gap + 0.040) - T * 0.02
    bw = lambda u, v, c: R['body_half_w'](u, v) + c
    out = []
    for path, ph in (([(0.66, 2.22, 0.19), (0.62, 2.06, 0.29), (0.58, 1.90, bw(0.58, 1.90, 0.07)),
                       (0.55, 1.74, bw(0.55, 1.74, 0.07)), (0.51, 1.58, bw(0.51, 1.58, 0.07)),
                       (0.45, 1.42, bw(0.45, 1.42, 0.075))], 0.0),
                     ([(0.67, 2.19, 0.23), (0.64, 2.04, 0.34), (0.61, 1.90, bw(0.61, 1.90, 0.10)),
                       (0.58, 1.76, bw(0.58, 1.76, 0.10)), (0.53, 1.64, bw(0.53, 1.64, 0.10)),
                       (0.47, 1.54, bw(0.47, 1.54, 0.10))], 1.7)):
        ctrl = [knot] + [P(u, v, w) for (u, v, w) in path]
        n = 18
        pts = R['catmull'](ctrl, n)
        for k in range(1, n):
            f = k / (n - 1)
            pts[k] = pts[k] + FWD * (-0.05 * math.sin(math.pi * 2.2 * f + ph) * f) \
                + LEFT * (0.030 * math.sin(math.pi * 1.6 * f + 0.6 + ph) * f)
        out.append(pts)
    return out


SCARF_PATHS = scarf_paths()


def bone_specs():
    """(name, head, tail, parent, connected)."""
    B = [('root', P(0, 0), P(0.4, 0), None, False),
         ('body', P(-0.03, 1.40), P(0.47, 1.40), 'root', False)]
    for i in range(6):
        a, b = neck_at(NECK_T[i]), neck_at(NECK_T[i + 1])
        B.append(('neck_%d' % (i + 1), P(a.x, a.y), P(b.x, b.y), 'body' if i == 0 else 'neck_%d' % i, i > 0))
    a = neck_at(NECK_T[-1])
    B.append(('head', P(a.x, a.y), H_C.copy(), 'neck_6', True))
    for side, S in ((1, 'L'), (-1, 'R')):
        E, nc, g = eye_frame(side)
        B.append(('lid_' + S, E, E + nc * 0.12, 'head', False))
    for side, S in ((1, 'L'), (-1, 'R')):
        w = LEG_W * side
        J = [P(u, v, w) for u, v in LEG_J] + [P(*TOE_TIP, w)]
        B += [('thigh_' + S, J[0], J[1], 'body', False), ('shin_' + S, J[1], J[2], 'thigh_' + S, True),
              ('tarsus_' + S, J[2], J[3], 'shin_' + S, True), ('toe_' + S, J[3], J[4], 'tarsus_' + S, True)]
    for side, S in ((1, 'L'), (-1, 'R')):
        B += [('wing_1_' + S, wing_pt(0.15, side), wing_pt(-0.40, side), 'body', False),
              ('wing_2_' + S, wing_pt(-0.40, side), wing_pt(-1.0, side), 'wing_1_' + S, True)]
    B += [('tail_1', P(-0.93, 1.83), P(-1.17, 2.05), 'body', False),
          ('tail_2', P(-1.17, 2.05), P(-1.45, 2.12), 'tail_1', True)]
    for k, pts in enumerate(SCARF_PATHS):
        n = 'scarf_%d' % (k + 1)
        B += [(n + 'a', pts[2], pts[9], 'body', False), (n + 'b', pts[9], pts[17], n + 'a', True)]
    return B


def build_armature():
    arm = bpy.data.armatures.new('nostrich_rig')
    ob = bpy.data.objects.new('nostrich_rig', arm)
    bpy.context.scene.collection.objects.link(ob)
    ob.parent = root_e
    arm.display_type = 'STICK'
    bpy.context.view_layer.objects.active = ob
    for o in bpy.context.selected_objects:
        o.select_set(False)
    ob.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    X = Vector((1, 0, 0))
    for name, h, t, par, con in bone_specs():
        eb = arm.edit_bones.new(name)
        eb.head, eb.tail = h, t
        y = (t - h).normalized()
        z = X.cross(y)
        if z.length > 0.2:
            eb.align_roll(z.normalized())        # local X = world X: pitch is a rotation about local X
        if par:
            eb.parent = arm.edit_bones[par]
            eb.use_connect = con
        eb.use_deform = True
    bpy.ops.object.mode_set(mode='OBJECT')
    for pb in ob.pose.bones:
        pb.rotation_mode = 'QUATERNION'
    return ob


# ---------------------------------------------------------------- weights
def smooth(e0, e1, x):
    t = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
    return t * t * (3 - 2 * t)


def chain_w(x, ctrl):
    """Piecewise-linear blend along a chain: ctrl = [(x, bone)...] sorted by x."""
    if x <= ctrl[0][0]:
        return {ctrl[0][1]: 1.0}
    for (x0, b0), (x1, b1) in zip(ctrl, ctrl[1:]):
        if x <= x1:
            f = (x - x0) / (x1 - x0)
            return {b0: 1 - f, b1: f} if b0 != b1 else {b0: 1.0}
    return {ctrl[-1][1]: 1.0}


# neck: t of the nearest point on the bezier, extended straight into the body below t = 0
_nt = np.linspace(-0.14, 1.0, 2281)
_t0 = neck_tan(0.0)
_nlen = sum((neck_at((k + 1) / 200) - neck_at(k / 200)).length for k in range(200))
_npts = np.array([tuple(neck_at(t)) if t >= 0 else tuple(neck_at(0) + _t0 * (t * _nlen)) for t in _nt])
NECK_CTRL = [(-0.06, 'body'), (0.08, 'neck_1'), (0.245, 'neck_2'), (0.405, 'neck_3'), (0.55, 'neck_4'),
             (0.69, 'neck_5'), (0.82, 'neck_6'), (0.93, 'head')]


def neck_t(co):
    q = np.array(uv(co))
    return float(_nt[np.argmin(((_npts - q) ** 2).sum(1))])


def neck_w(co):
    return chain_w(neck_t(co), NECK_CTRL)


def leg_w(co, S):
    """Thigh / shin / tarsus by the arc position along the leg's polyline, blended over 4.5 cm at each joint."""
    q = np.array(uv(co))
    best, sbest, acc = 1e9, 0.0, 0.0
    for k in range(3):
        a, b = np.array(LEG_J[k]), np.array(LEG_J[k + 1])
        ab = b - a
        L = np.linalg.norm(ab)
        f = float(np.clip((q - a) @ ab / (L * L), 0, 1))
        d = np.linalg.norm(q - (a + ab * f))
        if d < best - 1e-6:
            best, sbest = d, acc + f * L
        acc += L
    b = 0.045
    return chain_w(sbest, [(L1 - b, 'thigh_' + S), (L1 + b, 'shin_' + S),
                           (L1 + L2 - b, 'shin_' + S), (L1 + L2 + b, 'tarsus_' + S)])


def wing_w(co, S):
    x = wing_x(co)
    return chain_w(-x, [(-0.28, 'body'), (-0.08, 'wing_1_' + S), (0.35, 'wing_1_' + S), (0.55, 'wing_2_' + S)])


def islands(me, faces):
    par = {}

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for fi in faces:
        vs = list(me.polygons[fi].vertices)
        for v in vs:
            par.setdefault(v, v)
        for v in vs[1:]:
            ra, rb = find(vs[0]), find(v)
            if ra != rb:
                par[ra] = rb
    groups = {}
    for v in par:
        groups.setdefault(find(v), []).append(v)
    return list(groups.values())


def part_faces(mb, name):
    return [i for a, b in mb.franges[name] for i in range(a, b)]


def bird_weights(me):
    W = {}
    co = [v.co.copy() for v in me.vertices]          # bird object is at the origin
    side_of = lambda c: ('L', 1) if c.x > 0 else ('R', -1)

    def setw(vs, fn):
        for v in vs:
            W[v] = fn(v)

    def verts(faces):
        return sorted({v for fi in faces for v in me.polygons[fi].vertices})
    setw(verts(part_faces(bird_mb, 'body')), lambda v: {'body': 1.0})
    setw(verts(part_faces(bird_mb, 'neck')), lambda v: neck_w(co[v]))
    for p in ('head', 'beak', 'brows', 'smirk', 'tufts'):
        setw(verts(part_faces(bird_mb, p)), lambda v: {'head': 1.0})
    for fi in part_faces(bird_mb, 'eyes'):            # eye whites and pupils on the head, lids on lid bones
        lid = me.materials[me.polygons[fi].material_index].name == 'tint_feather'
        for v in me.polygons[fi].vertices:
            W[v] = {'lid_' + side_of(co[v])[0]: 1.0} if lid else {'head': 1.0}
    # legs: per side the chain is the largest island, the two toes are the others
    isl = islands(me, part_faces(bird_mb, 'legs'))
    for S in ('L', 'R'):
        mine = sorted([g for g in isl if side_of(co[g[0]])[0] == S], key=len, reverse=True)
        assert len(mine) == 3, 'expected a leg and two toes per side, got %d islands' % len(mine)
        setw(mine[0], lambda v, S=S: leg_w(co[v], S))
        for g in mine[1:]:
            setw(g, lambda v, S=S: {'toe_' + S: 1.0})
    # tail plume: each plume by the distance from its own base
    P0 = P(-0.93, 1.83)
    for g in islands(me, part_faces(bird_mb, 'plume')):
        d0 = min((co[v] - P0).length for v in g)
        base = sum((co[v] for v in g if (co[v] - P0).length < d0 + 0.03), Vector()) / \
            len([v for v in g if (co[v] - P0).length < d0 + 0.03])
        setw(g, lambda v, base=base: chain_w((co[v] - base).length, [(0.04, 'body'), (0.25, 'tail_1'),
                                                                    (0.32, 'tail_1'), (0.58, 'tail_2')]))
    for p in ('wings', 'wing ink'):
        setw(verts(part_faces(bird_mb, p)), lambda v: wing_w(co[v], side_of(co[v])[0]))
    # feather cards, in build order: per side 9 skirt cards then 4 wing primaries; then 4 on the rump
    cf = part_faces(bird_mb, 'feather cards')
    assert len(cf) % 30 == 0, 'feather cards no longer 30 equal cards'
    per = len(cf) // 30
    for k in range(30):
        vs = verts(cf[k * per:(k + 1) * per])
        prim = (9 <= k < 13) or (22 <= k < 26)
        setw(vs, (lambda v: {'wing_2_' + side_of(co[v])[0]: 1.0}) if prim else (lambda v: {'body': 1.0}))
    missing = [v for v in range(len(me.vertices)) if v not in W]
    assert not missing, '%d bird vertices without weights' % len(missing)
    return W


def scarf_weights(ob):
    me = ob.data
    mw = ob.matrix_world
    co = [mw @ v.co for v in me.vertices]
    W = {}
    for p in ('band', 'knot'):
        for fi in part_faces(scarf_mb, p):
            for v in me.polygons[fi].vertices:
                W[v] = neck_w(co[v])
    knot_w = neck_w(SCARF_PATHS[0][0])
    for g in islands(me, part_faces(scarf_mb, 'tails')):
        # which tail, then the arc fraction along it
        k = min(range(2), key=lambda k: sum(min((co[v] - p).length for p in SCARF_PATHS[k]) for v in g[::7]))
        pts = SCARF_PATHS[k]
        dense = R['catmull'](pts, 120)
        cum = [0.0]
        for a, b in zip(dense, dense[1:]):
            cum.append(cum[-1] + (b - a).length)
        n = 'scarf_%d' % (k + 1)
        for v in g:
            i = min(range(len(dense)), key=lambda i: (dense[i] - co[v]).length)
            f = cum[i] / cum[-1]
            w = chain_w(f, [(0.06, 'K'), (0.25, n + 'a'), (0.45, n + 'a'), (0.65, n + 'b')])
            out = {}
            for b, x in w.items():
                if b == 'K':
                    for bb, y in knot_w.items():
                        out[bb] = out.get(bb, 0) + x * y
                else:
                    out[b] = out.get(b, 0) + x
            W[v] = out
    assert len(W) == len(me.vertices), 'scarf vertices without weights'
    return W


def apply_weights(ob, W, bones):
    for b in bones:
        if b not in ob.vertex_groups:
            ob.vertex_groups.new(name=b)
    nmax = 0
    for v, w in W.items():
        w = {b: x for b, x in w.items() if x > 0.01}
        w = dict(sorted(w.items(), key=lambda kv: -kv[1])[:4])
        s = sum(w.values())
        nmax = max(nmax, len(w))
        for b, x in w.items():
            ob.vertex_groups[b].add([v], x / s, 'REPLACE')
    return nmax


def add_armature_mod(ob, arm_ob):
    md = ob.modifiers.new('armature', 'ARMATURE')
    md.object = arm_ob
    md.use_vertex_groups = True
    md.use_deform_preserve_volume = False
    i = list(ob.modifiers).index(md)
    try:
        ob.modifiers.move(i, 0)
    except Exception:
        with bpy.context.temp_override(object=ob):
            bpy.ops.object.modifier_move_to_index(modifier='armature', index=0)
    assert ob.modifiers[0].name == 'armature'


# ---------------------------------------------------------------- posing (armature space, Y-Z plane maths)
def dirv(th):
    """Leg angle -> (u, v) direction; 0 = straight down, + = forward (as the game's dleg)."""
    return np.array([math.sin(th), -math.cos(th)])


def ang(vec):
    return math.atan2(vec[0], -vec[1])


TH_REST = [ang(np.subtract(LEG_J[i + 1], LEG_J[i])) for i in range(3)]
TOE_REST = ang(np.subtract(TOE_TIP, LEG_J[3]))


def leg_ik(H, F, th1):
    """Hip H, foot joint target F (u, v), wanted thigh angle th1 -> thigh, shin, tarsus angles
    (ankle bending backwards). The thigh turns towards the foot if the target is out of reach."""
    H, F = np.array(H), np.array(F)
    reach = 0.995 * (L2 + L3)
    for _ in range(60):
        K = H + L1 * dirv(th1)
        if np.linalg.norm(F - K) <= reach:
            break
        th1 += (ang(F - H) - th1) * 0.12
    K = H + L1 * dirv(th1)
    d = float(np.clip(np.linalg.norm(F - K), abs(L2 - L3) + 0.02, reach))
    e = (F - K) / max(np.linalg.norm(F - K), 1e-6)
    a = (L2 * L2 - L3 * L3 + d * d) / (2 * d)
    h = math.sqrt(max(L2 * L2 - a * a, 0.0))
    A = K + e * a + np.array([e[1], -e[0]]) * h
    Fr = K + e * d
    return th1, ang(A - K), ang(Fr - A)


def ldir(th):
    s, c = math.sin(th), math.cos(th)
    return Vector((0.0, -s, -c))


def pose_bones(arm_ob, spec):
    """spec[bone] = {'loc': armature-space offset, 'rr': [(rest-frame axis, angle)...] carried by the
    parent's motion, 'dir': armature-space direction, 'leg': fn(H uv) -> {bone: angle}}. Sets the
    pose bones' basis and returns the armature-space pose matrices."""
    W = {}
    for bone in arm_ob.data.bones:            # parents come before children (creation order)
        n = bone.name
        Mr = bone.matrix_local
        B0 = (W[bone.parent.name] @ bone.parent.matrix_local.inverted() @ Mr) if bone.parent else Mr.copy()
        s = spec.get(n, {})
        if 'leg' in s:
            for b, th in s['leg'](uv(B0.translation)).items():
                spec.setdefault(b, {})['dir'] = ldir(th)
        R0 = B0.to_3x3()
        carry = R0 @ Mr.to_3x3().inverted()
        Q = Quaternion()
        if 'dir' in s:
            Q = (R0 @ Vector((0, 1, 0))).rotation_difference(s['dir'])
        for axis, a in s.get('rr', []):
            Q = Quaternion((carry @ Vector(axis)).normalized(), a) @ Q
        t = B0.translation + s.get('loc', Vector())
        W[n] = Matrix.Translation(t) @ (Q.to_matrix() @ R0).to_4x4()
        basis = B0.inverted() @ W[n]
        loc, rot, _ = basis.decompose()
        pb = arm_ob.pose.bones[n]
        pb.location = loc if not bone.use_connect else Vector()
        pb.rotation_quaternion = rot
    return W


AX, AY, AZ = (1, 0, 0), (0, 1, 0), (0, 0, 1)


def wing_axis():
    return (0.0, WSN, WCS)


def leg_fn(S, F, th1, toe):
    """F (u, v) foot joint target; th1 wanted thigh angle; toe absolute toe angle."""
    def fn(H):
        a1, a2, a3 = leg_ik(H, F, th1)
        return {'thigh_' + S: a1, 'shin_' + S: a2, 'tarsus_' + S: a3, 'toe_' + S: toe}
    return fn


def ease(keys, f):
    """Cosine ease between keys [(frame, value)...]."""
    if f <= keys[0][0]:
        return keys[0][1]
    for (f0, v0), (f1, v1) in zip(keys, keys[1:]):
        if f <= f1:
            t = (f - f0) / (f1 - f0)
            return v0 + (v1 - v0) * (0.5 - 0.5 * math.cos(math.pi * t))
    return keys[-1][1]


# Run ------------------------------------------------------------------------
RUN = dict(R=0.56, D=0.40, lift=0.40, dz=-0.13, bob=0.065)


def run_foot(p):
    """Foot joint (u, v), toe angle, fore-aft fraction and swing fraction (None in stance) at leg phase p."""
    g = RUN
    p %= 1.0
    if p < g['D']:
        u = p / g['D']
        tip = np.array([g['R'] * (1 - 2 * u) + (TOE_TIP[0] - LEG_J[3][0]), TOE_TIP[1]])
        th = TOE_REST - 40 * D2R * smooth(0.55, 1.0, u)          # heel lifts, the foot rolls onto the toe
        J = tip - LTOE * dirv(th)
        return J, th, (J[0] / g['R']), None
    s = (p - g['D']) / (1 - g['D'])
    J0, _, _, _ = run_foot(g['D'] - 1e-6)
    J1 = np.array([g['R'], LEG_J[3][1]])
    e = s * s * (3 - 2 * s)
    J = J0 + (J1 - J0) * e + np.array([0.10 * math.sin(math.pi * s), g['lift'] * math.sin(math.pi * s) ** 0.8])
    th = ease([(0, TOE_REST - 40 * D2R), (0.35, 15 * D2R), (0.85, 100 * D2R), (1.0, TOE_REST)], s)
    return J, th, J[0] / g['R'], s


def spec_run(f):
    phi = f / CLIPS['Run']
    # bob phase: 0 at the lowest point, phase 0.327 and 0.827 (frames 7.9 and 19.9), the same as the game's
    # procedural bob sin(4 pi phase + 0.6) and the rider's Ride clip (its hips are lowest at frame 8)
    bp = 4 * math.pi * (phi - 0.327)
    sp = {}
    dz = RUN['dz'] - RUN['bob'] * math.cos(bp)
    pitch = 1.2 * D2R * math.sin(bp - 0.5)
    sp['body'] = {'loc': Vector((0, 0, dz)), 'rr': [(AX, pitch)]}
    for S, off in (('L', 0.0), ('R', 0.5)):
        J, th_toe, zn, s = run_foot(phi + off)
        th1 = TH_REST[0] + 4 * D2R + 22 * D2R * max(-1.0, min(1.0, zn))
        if s is not None:
            th1 += 12 * D2R * math.sin(math.pi * s)
        sp['thigh_' + S] = {'leg': leg_fn(S, J, th1, th_toe)}
    pump = {'neck_4': (4.0, 0.3), 'neck_5': (12.0, 0.6), 'neck_6': (13.0, 0.9)}
    tot = pitch
    for b, (a, lag) in pump.items():
        x = a * D2R * math.cos(bp - lag)
        sp[b] = {'rr': [(AX, x)]}
        tot += x
    sp['head'] = {'rr': [(AX, -tot + 2 * D2R * math.cos(bp - 1.3))]}
    for S, side in (('L', 1), ('R', -1)):
        s1 = (8 + 3 * math.cos(bp - 0.6)) * D2R
        s2 = (5 + 4 * math.cos(bp - 1.0)) * D2R
        sp['wing_1_' + S] = {'rr': [(wing_axis(), -side * s1)]}
        sp['wing_2_' + S] = {'rr': [(wing_axis(), -side * s2), (AY, -side * 4 * D2R * math.sin(bp - 1.0))]}
    sp['tail_1'] = {'rr': [(AX, (6 - 9 * math.cos(bp - 0.5)) * D2R)]}
    sp['tail_2'] = {'rr': [(AX, (2 - 11 * math.cos(bp - 1.1)) * D2R)]}
    for k in (1, 2):
        # the rider's left boot sits just outside the tails' ends: they flutter fore and aft and a little in
        fa = -4 * D2R * math.cos(bp - 0.8 - 0.4 * k)
        sp['scarf_%da' % k] = {'rr': [(AX, fa), (AY, 2.5 * D2R)]}
        sp['scarf_%db' % k] = {'rr': [(AX, fa * 0.8)]}
    return sp


# Idle -----------------------------------------------------------------------
def spec_idle(f):
    tau = f / CLIPS['Idle']
    br = 2 * math.pi * 2 * tau            # two breaths a loop
    sp = {'body': {'loc': Vector((0, 0, 0.010 * math.sin(br))), 'rr': [(AX, -0.6 * D2R * math.sin(br))]}}
    for S, side in (('L', 1), ('R', -1)):
        sp['thigh_' + S] = {'leg': leg_fn(S, LEG_J[3], TH_REST[0], TOE_REST)}
        sp['wing_1_' + S] = {'rr': [(wing_axis(), -side * (1.5 + 1.5 * math.sin(br - 0.4)) * D2R)]}
        sp['wing_2_' + S] = {'rr': [(wing_axis(), -side * (1.0 + 1.0 * math.sin(br - 0.8)) * D2R)]}
    yaw = ease([(0, 0), (10, 0), (22, 20), (40, 20), (50, 0), (58, 0), (70, -16), (84, -16), (94, 0), (100, 0)], f) * D2R
    nod = ease([(0, 0), (22, 4), (40, 3), (50, 0), (70, 5), (84, 4), (94, 0), (100, 0)], f) * D2R
    tot = -0.6 * D2R * math.sin(br)
    for b, a, lag in (('neck_4', 0.8, 0.3), ('neck_5', 1.5, 0.6), ('neck_6', 1.8, 0.9)):
        x = a * D2R * math.sin(br - lag)
        sp[b] = {'rr': [(AX, x)]}
        tot += x
    sp['neck_5']['rr'].append((AZ, yaw * 0.25))
    sp['neck_6']['rr'].append((AZ, yaw * 0.30))
    sp['head'] = {'rr': [(AX, -tot + nod), (AZ, yaw * 0.45)]}
    blink = ease([(0, 0), (72, 0), (75, 1), (77, 1), (81, 0), (100, 0)], f)
    for S, side in (('L', 1), ('R', -1)):
        E, nc, g = eye_frame(side)
        ax = nc.cross(g).normalized()
        sp['lid_' + S] = {'rr': [(tuple(ax), blink * nc.angle(g) * 0.92)]}
    sp['tail_1'] = {'rr': [(AZ, 3 * D2R * math.sin(2 * math.pi * tau)), (AX, 1.5 * D2R * math.sin(br - 0.6))]}
    sp['tail_2'] = {'rr': [(AZ, 4 * D2R * math.sin(2 * math.pi * tau - 0.7))]}
    for k in (1, 2):
        b = 1.5 * D2R * math.sin(2 * math.pi * tau * 2 - k)
        sp['scarf_%da' % k] = {'rr': [(AX, b)]}
    return sp


# Jump -----------------------------------------------------------------------
def spec_jump(f):
    k = lambda keys: ease(keys, f)
    dz = k([(0, 0), (7, -0.34), (10, 0.04), (13, 0.02), (21, 0.02), (25, 0.0), (28, -0.20), (32, 0)])
    pitch = k([(0, 0), (7, 7), (10, -4), (14, -2), (21, 2), (25, 3), (28, 6), (32, 0)]) * D2R
    thoff = k([(0, 0), (7, 14), (10, -6), (13, 20), (21, 20), (25, 4), (28, 14), (32, 0)]) * D2R
    air = k([(0, 0), (10, 0), (14, 1), (20, 1), (25, 0), (32, 0)])
    toe = k([(0, TOE_REST), (7, TOE_REST), (10, 45 * D2R), (13, 20 * D2R), (20, 20 * D2R), (24, 95 * D2R),
             (25, TOE_REST), (32, TOE_REST)])
    sp = {'body': {'loc': Vector((0, 0, dz)), 'rr': [(AX, pitch)]}}
    tip = np.array(TOE_TIP)
    planted = tip - LTOE * dirv(min(toe, TOE_REST))      # heel lifts about the toe tip on push-off
    for S in ('L', 'R'):
        def fn(H, S=S):
            tuck = np.array(H) + np.array([0.12, -0.62])
            F = planted * (1 - air) + tuck * air
            a1, a2, a3 = leg_ik(H, F, TH_REST[0] + thoff)
            return {'thigh_' + S: a1, 'shin_' + S: a2, 'tarsus_' + S: a3, 'toe_' + S: toe}
        sp['thigh_' + S] = {'leg': fn}
    neck = k([(0, 0), (7, -14), (10, 14), (14, 8), (21, 6), (25, -4), (28, 16), (32, 0)]) * D2R
    sp['neck_4'] = {'rr': [(AX, neck * 0.2)]}
    sp['neck_5'] = {'rr': [(AX, neck * 0.35)]}
    sp['neck_6'] = {'rr': [(AX, neck * 0.45)]}
    sp['head'] = {'rr': [(AX, -neck - pitch * 0.8)]}
    w1 = k([(0, 0), (7, 10), (10, 18), (13, 28), (17, 20), (21, 28), (25, 16), (28, 8), (32, 0)]) * D2R
    for S, side in (('L', 1), ('R', -1)):
        sp['wing_1_' + S] = {'rr': [(wing_axis(), -side * w1)]}
        sp['wing_2_' + S] = {'rr': [(wing_axis(), -side * w1 * 0.6), (AY, -side * w1 * 0.25)]}
    tl = k([(0, 0), (7, -8), (10, 10), (14, 14), (21, 10), (25, -4), (28, -10), (32, 0)]) * D2R
    sp['tail_1'] = {'rr': [(AX, tl)]}
    sp['tail_2'] = {'rr': [(AX, tl * 0.8)]}
    # forward only (negative): the older rider's left boot sits just behind the tails' ends
    sc = k([(0, 0), (7, -3), (12, -8), (18, -2), (24, -6), (28, -1), (32, 0)]) * D2R
    for j in (1, 2):
        sp['scarf_%da' % j] = {'rr': [(AX, sc)]}
        sp['scarf_%db' % j] = {'rr': [(AX, sc * 0.6)]}
    return sp


SPEC = {'Run': spec_run, 'Idle': spec_idle, 'Jump': spec_jump}


def set_action(arm_ob, act):
    ad = arm_ob.animation_data or arm_ob.animation_data_create()
    ad.action = act
    if act is not None and hasattr(ad, 'action_slot') and len(getattr(act, 'slots', [])):
        ad.action_slot = act.slots[0]


def make_clips(arm_ob):
    acts = {}
    for name, n in CLIPS.items():
        act = bpy.data.actions.new(name)
        act.use_fake_user = True
        set_action(arm_ob, act)
        prev = {}
        for f in range(n + 1):
            spec = SPEC[name](f if name == 'Jump' else f % n)
            pose_bones(arm_ob, spec)
            for pb in arm_ob.pose.bones:
                q = pb.rotation_quaternion.copy()
                if pb.name in prev and prev[pb.name].dot(q) < 0:
                    q.negate()
                pb.rotation_quaternion = q
                prev[pb.name] = q
                pb.keyframe_insert('rotation_quaternion', frame=f, group=pb.name)
                if pb.name == 'body':
                    pb.keyframe_insert('location', frame=f, group=pb.name)
        act.use_frame_range = True
        act.frame_start, act.frame_end = 0, n
        acts[name] = act
        log('clip %s: %d frames, %.3f s' % (name, n, n / FPS))
    set_action(arm_ob, None)
    for pb in arm_ob.pose.bones:
        pb.location, pb.rotation_quaternion = Vector(), Quaternion()
    ad = arm_ob.animation_data
    for name, act in acts.items():
        tr = ad.nla_tracks.new()
        tr.name = name
        st = tr.strips.new(name, 0, act)
        tr.mute = True
    return acts


def check_fk(arm_ob, act, name):
    """Blender's own evaluation must give the pose maths' matrices."""
    set_action(arm_ob, act)
    err = 0.0
    for f in (0, CLIPS[name] // 3, CLIPS[name] // 2):
        bpy.context.scene.frame_set(f)
        bpy.context.view_layer.update()
        mine = pose_bones_dry(arm_ob, SPEC[name](f))
        for pb in arm_ob.pose.bones:
            err = max(err, (pb.matrix.translation - mine[pb.name].translation).length,
                      (pb.tail - (mine[pb.name] @ Vector((0, pb.bone.length, 0)))).length)
    set_action(arm_ob, None)
    assert err < 1e-3, 'pose maths and Blender disagree by %.4f m in %s' % (err, name)
    return err


def pose_bones_dry(arm_ob, spec):
    keep = {pb.name: (pb.location.copy(), pb.rotation_quaternion.copy()) for pb in arm_ob.pose.bones}
    W = pose_bones(arm_ob, spec)
    for pb in arm_ob.pose.bones:
        pb.location, pb.rotation_quaternion = keep[pb.name]
    return W


# ---------------------------------------------------------------- GLB read-back
def read_glb(path):
    with open(path, 'rb') as f:
        data = f.read()
    clen = struct.unpack('<I', data[12:16])[0]
    js = json.loads(data[20:20 + clen])
    return js


def glb_node_globals(js):
    nodes = js['nodes']
    par = {}
    for i, n in enumerate(nodes):
        for c in n.get('children', []):
            par[c] = i
    loc = {}

    def local(n):
        if 'matrix' in n:
            return Matrix([n['matrix'][i::4] for i in range(4)])
        t = Vector(n.get('translation', (0, 0, 0)))
        r = n.get('rotation', (0, 0, 0, 1))
        s = n.get('scale', (1, 1, 1))
        return Matrix.Translation(t) @ Quaternion((r[3], r[0], r[1], r[2])).to_matrix().to_4x4() @ \
            Matrix.Diagonal((*s, 1))

    def glob(i):
        if i not in loc:
            loc[i] = (glob(par[i]) if i in par else Matrix()) @ local(nodes[i])
        return loc[i]
    return {nodes[i].get('name'): glob(i) for i in range(len(nodes))}


def check_glb(path):
    js = read_glb(path)
    acc = js['accessors']
    anims = {}
    for a in js.get('animations', []):
        anims[a['name']] = max(acc[s['input']]['max'][0] for s in a['samplers'])
        interp = {s.get('interpolation', 'LINEAR') for s in a['samplers']}
        assert interp == {'LINEAR'}, 'clip %s has %s' % (a['name'], interp)
    assert set(anims) == set(CLIPS), 'GLB clips %s' % sorted(anims)
    for n, fr in CLIPS.items():
        assert abs(anims[n] - fr / FPS) < 1e-3, 'clip %s lasts %.4f s' % (n, anims[n])
    assert len(js['skins']) >= 1
    joints = sorted({j for s in js['skins'] for j in s['joints']})
    names = [js['nodes'][j]['name'] for j in joints]
    tris, attrs = {}, {}
    nodes = {n.get('name'): n for n in js['nodes']}
    for nm in ('nostrich_body', 'kit_saddle', 'kit_goggles', 'kit_scarf'):
        mesh = js['meshes'][nodes[nm]['mesh']]
        tris[nm] = sum(acc[p['indices']]['count'] // 3 for p in mesh['primitives'])
        attrs[nm] = sorted(set(a for p in mesh['primitives'] for a in p['attributes']))
        if nm in ('nostrich_body', 'kit_scarf'):
            assert 'skin' in nodes[nm], nm + ' is not skinned'
            assert 'JOINTS_0' in attrs[nm] and 'WEIGHTS_0' in attrs[nm] and 'JOINTS_1' not in attrs[nm]
    G = glb_node_globals(js)
    anc = {}
    for k, p in REST_ANCHORS.items():
        g = G[k].translation
        want = Vector((p.x, p.z, -p.y))
        anc[k] = [round(x, 4) for x in g]
        assert (g - want).length < 1e-3, '%s rest position %s, round 3 %s' % (k, tuple(g), tuple(want))
    par = {}
    for i, n in enumerate(js['nodes']):
        for c in n.get('children', []):
            par[js['nodes'][c].get('name')] = js['nodes'][i].get('name')
    return dict(clips_s={k: round(v, 4) for k, v in anims.items()}, joints=len(joints), joint_names=names,
                triangles=tris, attributes=attrs, anchors_rest_gltf=anc,
                parents={k: par.get(k) for k in list(REST_ANCHORS) + ['kit_saddle', 'kit_goggles', 'kit_scarf']},
                materials=[m['name'] for m in js['materials']], images=len(js.get('images', [])))


# ---------------------------------------------------------------- seat check
def eval_co(ob):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    m = ev.to_mesh()
    n = len(m.vertices)
    co = np.empty(n * 3, np.float32)
    m.vertices.foreach_get('co', co)
    ev.to_mesh_clear()
    mw = np.array(ob.matrix_world)
    return co.reshape(n, 3) @ mw[:3, :3].T + mw[:3, 3]


def polys_of(ob, faces=None):
    me = ob.data
    ids = range(len(me.polygons)) if faces is None else faces
    return [tuple(me.polygons[i].vertices) for i in ids]


RAY = Vector((0.267, 0.534, 0.802)).normalized()


def inside(bvh, v):
    n, o = 0, Vector(v)
    for _ in range(32):
        loc, nrm, idx, d = bvh.ray_cast(o, RAY)
        if loc is None:
            break
        n += 1
        o = loc + RAY * 1e-5
    return n % 2 == 1


class Seat:
    """The seated rider (cached per Ride frame in anchor_saddle space) against every bird and kit part."""
    def __init__(self, arm_ob, rig, rmesh):
        self.arm = arm_ob
        a = anchors['anchor_saddle']
        self.parts = {}
        for p in ('body', 'neck', 'head', 'beak', 'eyes', 'brows', 'tufts', 'legs', 'plume', 'wings',
                  'wing ink', 'feather cards'):
            self.parts[p] = (bird, polys_of(bird, part_faces(bird_mb, p)))
        for k, mb in KIT_MB.items():
            for p in mb.franges:
                self.parts[k + ':' + p] = (kit[k], polys_of(kit[k], part_faces(mb, p)))
        set_action(arm_ob, None)
        act = rig.animation_data.action
        self.ride_n = int(round(act.frame_range[1] - act.frame_range[0]))
        f0 = int(act.frame_range[0])
        self.ride = []
        R['outlines'](False)
        bpy.context.view_layer.update()
        ainv = np.array(a.matrix_world.inverted())
        for f in range(f0, f0 + self.ride_n):
            bpy.context.scene.frame_set(f)
            co = eval_co(rmesh)
            self.ride.append(co @ ainv[:3, :3].T + ainv[:3, 3])
        self.rtris = polys_of(rmesh)
        gn = {g.index: g.name for g in rmesh.vertex_groups}
        self.vbone = [gn.get(max(v.groups, key=lambda g: g.weight).group, '?') if len(v.groups) else '?'
                      for v in rmesh.data.vertices]
        # the hands: vertices near the hand bones at the first frame
        bpy.context.scene.frame_set(f0)
        co = eval_co(rmesh)
        self.hands = {}
        for S in ('L', 'R'):
            pb = rig.pose.bones.get('hand.' + S)
            if pb is None:
                continue
            h0, h1 = np.array(rig.matrix_world @ pb.head), np.array(rig.matrix_world @ pb.tail)
            seg = h1 - h0
            t = np.clip((co - h0) @ seg / (seg @ seg), 0, 1)
            self.hands[S] = np.where(np.linalg.norm(co - (h0 + t[:, None] * seg), axis=1) < 0.13)[0]
        log('seat check: %d Ride frames, %d rider triangles, hand vertices %s' % (
            self.ride_n, len(self.rtris), {k: len(v) for k, v in self.hands.items()}))

    def frame(self, ride_frames):
        """The bird at the current scene frame against the given Ride frames."""
        cos = {bird.name: eval_co(bird), 'kit_scarf': eval_co(kit['kit_scarf'])}
        for k in ('kit_saddle', 'kit_goggles'):
            cos[k] = eval_co(kit[k])
        bv = {}
        for p, (ob, polys) in self.parts.items():
            co = cos[ob.name]
            bv[p] = BVHTree.FromPolygons(co.tolist(), polys)
            ids = np.unique(np.concatenate([np.array(x) for x in polys]))
            bv[p] = (bv[p], co[ids].min(0), co[ids].max(0))
        A = np.array(anchors['anchor_saddle'].matrix_world)
        out = []
        for rf in ride_frames:
            rco = self.ride[rf] @ A[:3, :3].T + A[:3, 3]
            rb = BVHTree.FromPolygons(rco.tolist(), self.rtris)
            res = {}
            for p, (b, lo, hi) in bv.items():
                pairs = b.overlap(rb)
                if not pairs:
                    res[p] = (0.0, 0, None)
                    continue
                # candidates: rider vertices of the crossing triangles and any rider vertex near them
                cv = np.unique(np.concatenate([np.array(self.rtris[j]) for _, j in pairs]))
                c0, c1 = rco[cv].min(0) - 0.06, rco[cv].max(0) + 0.06
                cand = np.where(np.all((rco > c0) & (rco < c1), axis=1))[0]
                dmax, at = 0.0, None
                for v in cand:
                    loc, nrm, idx, d = b.find_nearest(Vector(rco[v]), 0.3)
                    if loc is not None and d > dmax and inside(b, rco[v]):
                        dmax, at = d, v
                res[p] = (dmax, len(pairs), None if at is None else
                          [round(-float(rco[at][1]), 3), round(float(rco[at][2]), 3), round(float(rco[at][0]), 3),
                           self.vbone[at]])
            # clearances: hands to the neck surface (signed), scarf and wings to the rider
            nb = bv['neck'][0]
            hand = {}
            for S, ids in self.hands.items():
                dm = 9.0
                for v in ids:
                    loc, nrm, idx, d = nb.find_nearest(Vector(rco[v]), 1.0)
                    if loc is not None:
                        dm = min(dm, d if (Vector(rco[v]) - loc).dot(nrm) > 0 else -d)
                hand[S] = dm
            clr = {}
            for p, ob in (('scarf', 'kit_scarf'), ('wings', bird.name)):
                co = cos[ob]
                ids = np.unique(np.concatenate([np.array(x) for x in self.parts['kit_scarf:tails' if p == 'scarf'
                                                                                else 'wings'][1]]))
                clr[p] = min(rb.find_nearest(Vector(co[v]), 2.0)[3] or 2.0 for v in ids[::2])
            out.append((rf, res, hand, clr))
        return out


def run_seat_check(arm_ob, acts, seat):
    sc = bpy.context.scene
    rep = {}
    jobs = [('rest', None, [0])] + [(n, acts[n], None) for n in (['Run'] if QUICK else CLIPS)]
    for name, act, frames_ in jobs:
        set_action(arm_ob, act)
        n = 1 if act is None else CLIPS[name] + (1 if name == 'Jump' else 0)
        worst = {}
        hands = {'L': 9.0, 'R': 9.0}
        clr = {'scarf': 9.0, 'wings': 9.0}
        perframe = []
        for f in range(n):
            sc.frame_set(f)
            if name == 'Run':
                rfs = [f % seat.ride_n]                  # Run and Ride share the gait phase
            else:
                rfs = list(range(seat.ride_n))           # not phase locked: every Ride frame
            fmax = 0.0
            for rf, res, hd, cl in seat.frame(rfs):
                for p, (d, npairs, at) in res.items():
                    w = worst.setdefault(p, [0.0, None, 0])
                    if d > w[0]:
                        w[0], w[1] = d, [f, rf, at]
                    w[2] = max(w[2], npairs)
                    if not p.startswith('kit_saddle'):
                        fmax = max(fmax, d)
                for S, v in hd.items():
                    hands[S] = min(hands[S], v)
                for k, v in cl.items():
                    clr[k] = min(clr[k], v)
            perframe.append(round(fmax * 1000, 1))
        rep[name] = {
            'max_mm_by_part': {p: round(w[0] * 1000, 1) for p, w in sorted(worst.items())},
            'worst_at_frame_ride_uvw_bone': {p: w[1] for p, w in worst.items() if w[0] > 0},
            'crossing_triangle_pairs_max': {p: w[2] for p, w in worst.items() if w[2]},
            'max_mm_per_frame_excluding_saddle': perframe,
            'hand_to_neck_min_mm': {S: round(v * 1000, 1) for S, v in hands.items()},
            'scarf_tails_to_rider_min_mm': round(clr['scarf'] * 1000, 1),
            'wings_to_rider_min_mm': round(clr['wings'] * 1000, 1),
            'ride_frames_tested_per_frame': 1 if name == 'Run' else seat.ride_n}
        m = max(rep[name]['max_mm_by_part'].values())
        log('seat %-4s: max %.1f mm %s' % (name, m, {p: v for p, v in rep[name]['max_mm_by_part'].items() if v}))
    set_action(arm_ob, None)
    return rep


# ---------------------------------------------------------------- feet on the ground
def foot_report(arm_ob, act, n):
    set_action(arm_ob, act)
    ids = sorted({v for fi in part_faces(bird_mb, 'legs') for v in bird.data.polygons[fi].vertices})
    lows = []
    for f in range(n + 1):
        bpy.context.scene.frame_set(f)
        co = eval_co(bird)[ids]
        lows.append(round(float(co[:, 2].min()) * 1000, 1))
    set_action(arm_ob, None)
    return lows


# ---------------------------------------------------------------- renders
def render(path, rx, ry):
    sc = bpy.context.scene
    sc.render.resolution_x, sc.render.resolution_y = rx, ry
    sc.render.resolution_percentage = 100
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)


def strip(arm_ob, act, frames_, name, views, cols, size=512, rider=None):
    set_action(arm_ob, act)
    paths = []
    for f in frames_:
        bpy.context.scene.frame_set(f)
        for vi, v in enumerate(views):
            tgt = v['target'](arm_ob) if callable(v['target']) else v['target']
            R['aim'](cam, sun, tgt, v['yaw'], v['elev'], v['dist'], ortho=v.get('ortho'), lens=v.get('lens', 50))
            p = os.path.join(TILES, '%s_%02d_%d.png' % (name, f, vi))
            render(p, size, size)
            paths.append(p)
    out = os.path.join(HERE, name + '.png')
    R['save_png'](R['grid'](paths, cols), out)
    log('wrote', name + '.png')
    for p in paths:
        os.remove(p)
    set_action(arm_ob, None)
    return name + '.png'


def bone_pt(arm_ob, b, f=0.0):
    pb = arm_ob.pose.bones[b]
    return arm_ob.matrix_world @ (pb.head.lerp(pb.tail, f))


def renders(arm_ob, acts, rig, rmesh):
    """rig and rmesh are None when there is no rider: the rider image is then skipped."""
    os.makedirs(TILES, exist_ok=True)
    R['outlines'](True)
    out = []
    side = dict(target=Vector((0, -0.05, 1.80)), yaw=0, elev=0, dist=14, ortho=4.7)

    def show_rider(on):
        if rig is not None:
            rig.hide_render = rmesh.hide_render = not on
    show_rider(False)
    run8 = [0, 3, 6, 9, 12, 15, 18, 21]
    out.append(strip(arm_ob, acts['Run'], run8, 'run_strip', [side], 4))
    if rig is not None:
        show_rider(True)
        out.append(strip(arm_ob, acts['Run'], run8, 'run_strip_rider', [side], 4))
    out.append(strip(arm_ob, acts['Run'], [0, 6, 12, 18], 'run_3q',
                     [dict(target=Vector((0, 0.2, 1.9)), yaw=300, elev=14, dist=6.2, lens=40)], 4))
    show_rider(False)
    if QUICK:
        return out
    out.append(strip(arm_ob, acts['Idle'], [0, 25, 40, 55, 70, 76, 84, 94], 'idle_strip',
                     [dict(target=Vector((0, -0.25, 1.95)), yaw=150, elev=8, dist=6.4, lens=50),
                      dict(target=lambda a: bone_pt(a, 'head', 1.0), yaw=125, elev=6, dist=1.9, lens=50)], 4))
    out.append(strip(arm_ob, acts['Jump'], [0, 4, 7, 10, 14, 21, 25, 28], 'jump_strip', [side], 4))
    # deformation close-ups, mid-stride and in the jump's crouch and tuck
    set_action(arm_ob, acts['Run'])
    paths = []
    close = [  # (clip, frame, target fn, yaw, elev, dist, lens, label)
        ('Run', 5, lambda a: bone_pt(a, 'shin_L', 0.5), 180, 4, 2.6, 45),       # left knee + ankle, from the left
        ('Run', 5, lambda a: bone_pt(a, 'shin_R', 0.6), 0, 4, 2.6, 45),         # right leg in swing, from the right
        ('Run', 22, lambda a: bone_pt(a, 'thigh_R', 1.0), 300, -14, 2.6, 40),   # hips from below behind, right thigh back
        ('Run', 2, lambda a: bone_pt(a, 'neck_1', 0.2), 120, 8, 2.4, 45),       # neck base, 3/4 front left
        ('Run', 14, lambda a: bone_pt(a, 'neck_1', 0.2), 60, 8, 2.4, 45),       # neck base, 3/4 front right
        ('Jump', 7, lambda a: bone_pt(a, 'shin_L', 0.6), 200, 4, 2.6, 45),      # crouch: knees and ankles
        ('Jump', 16, lambda a: bone_pt(a, 'tarsus_L', 0.0), 160, 6, 2.6, 45),   # tuck: ankle folded
        ('Run', 9, lambda a: bone_pt(a, 'tarsus_L', 0.0), 200, 0, 2.2, 45),     # left ankle at toe-off
        ('Run', 9, lambda a: bone_pt(a, 'wing_1_L', 0.8), 210, 10, 3.2, 45),    # wing, cards and skirt
    ]
    for i, (clip, f, tg, yaw, elev, dist, lens) in enumerate(close):
        set_action(arm_ob, acts[clip])
        bpy.context.scene.frame_set(f)
        bpy.context.view_layer.update()
        R['aim'](cam, sun, tg(arm_ob), yaw, elev, dist, lens=lens)
        p = os.path.join(TILES, 'close_%d.png' % i)
        render(p, 448, 448)
        paths.append(p)
    # test poses (not clips): the lower neck bent the way the game's look-back and head-bash will bend it
    set_action(arm_ob, None)
    for i, (pitch, yaw) in enumerate(((20, 0), (-20, 0), (0, 30))):
        sp = {b: {'rr': [(AX, pitch * D2R * w), (AZ, yaw * D2R * w)]}
              for b, w in (('neck_1', 0.35), ('neck_2', 0.35), ('neck_3', 0.30))}
        pose_bones(arm_ob, sp)
        bpy.context.view_layer.update()
        R['aim'](cam, sun, bone_pt(arm_ob, 'neck_2', 0.0), (120, 60, 140)[i], 8, 2.6, lens=45)
        p = os.path.join(TILES, 'neck_%d.png' % i)
        render(p, 448, 448)
        paths.append(p)
    for pb in arm_ob.pose.bones:
        pb.location, pb.rotation_quaternion = Vector(), Quaternion()
    R['save_png'](R['grid'](paths, 3), os.path.join(HERE, 'deform_closeups.png'))
    for p in paths:
        os.remove(p)
    set_action(arm_ob, None)
    out.append('deform_closeups.png')
    return out


# ---------------------------------------------------------------- charview (the game's loader and shader)
def charview():
    if not CHARVIEW or not os.path.isfile(CHARVIEW):
        log('note: NOSTRICH_CHARVIEW not set or not a file; skipping the charview step')
        return {'skipped': 'NOSTRICH_CHARVIEW not set'}
    d = os.path.join(HERE, '_cv')
    os.makedirs(d, exist_ok=True)
    cmd = ['nice', '-n', '10', CHARVIEW, GLB, d, 'cv', '--anim', 'Run', '--count', '1', 'info', 'strip', 'turntable']
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    txt = (r.stdout + r.stderr)[-6000:]
    with open(os.path.join(HERE, 'charview_log.txt'), 'w') as f:
        f.write(' '.join(cmd) + '\n' + txt)
    res = {'exit': r.returncode}
    for src, dst in (('cv_toon_strip_sheet.png', 'charview_run.png'),
                     ('cv_toon_turntable_sheet.png', 'charview_run_turntable.png')):
        s = os.path.join(d, src)
        if os.path.exists(s):
            os.replace(s, os.path.join(HERE, dst))
            res[dst] = True
    for f in os.listdir(d):
        os.remove(os.path.join(d, f))
    os.rmdir(d)
    if r.returncode != 0:
        res['error'] = txt[-1500:]
    log('charview exit %d' % r.returncode)
    return res


# ---------------------------------------------------------------- main
def main():
    sc = bpy.context.scene
    sc.render.fps, sc.render.fps_base = FPS, 1.0
    sc.frame_start, sc.frame_end = 0, CLIPS['Idle']
    for im in R['IMAGES'].values():
        if im.packed_file is None:
            im.pack()
    arm_ob = build_armature()
    bones = [b.name for b in arm_ob.data.bones]
    log('armature: %d bones' % len(bones))

    # skin the bird and the scarf; the anchors follow their bones
    bpy.context.view_layer.update()
    bird.parent = arm_ob
    bird.matrix_parent_inverse = Matrix()
    nb = apply_weights(bird, bird_weights(bird.data), bones)
    add_armature_mod(bird, arm_ob)
    sf = kit['kit_scarf']
    mw = sf.matrix_world.copy()
    sf.data.transform(mw)
    sf.parent = arm_ob
    sf.matrix_parent_inverse = Matrix()
    sf.matrix_basis = Matrix()
    bpy.context.view_layer.update()
    ns = apply_weights(sf, scarf_weights(sf), bones)
    add_armature_mod(sf, arm_ob)
    log('weights: at most %d influences on the bird, %d on the scarf' % (nb, ns))
    for k, b in (('anchor_saddle', 'body'), ('anchor_neck', 'neck_3'), ('anchor_eyes', 'head'), ('anchor_head', 'head')):
        e = anchors[k]
        w = e.matrix_world.copy()
        e.parent = arm_ob
        e.parent_type = 'BONE'
        e.parent_bone = b
        e.matrix_parent_inverse = Matrix()
        bpy.context.view_layer.update()
        e.matrix_world = w
    bpy.context.view_layer.update()
    for k, e in anchors.items():
        assert (e.matrix_world.translation - REST_ANCHORS[k]).length < 1e-4, k + ' moved'

    # rest check: the leg solver reproduces the rest pose
    sp = {'thigh_' + S: {'leg': leg_fn(S, LEG_J[3], TH_REST[0], TOE_REST)} for S in ('L', 'R')}
    Wr = pose_bones_dry(arm_ob, sp)
    err = max((Wr[b].translation - arm_ob.data.bones[b].head_local).length for b in bones)
    assert err < 1e-4, 'leg solver does not reproduce the rest pose (%.5f m)' % err

    acts = make_clips(arm_ob)
    # gait convention: Run frame 0 = left foot (+X) down ahead of the hip, frame 12 = right foot
    set_action(arm_ob, acts['Run'])
    feet = {}
    for f in (0, 12):
        sc.frame_set(f)
        for S in ('L', 'R'):
            pb = arm_ob.pose.bones['toe_' + S]
            hip = arm_ob.pose.bones['thigh_' + S].head
            feet['%d_%s' % (f, S)] = [round(-pb.head.y + hip.y, 3), round(pb.head.z, 3), round(pb.head.x, 3)]
    set_action(arm_ob, None)
    for f, down, up in ((0, 'L', 'R'), (12, 'R', 'L')):
        d, u = feet['%d_%s' % (f, down)], feet['%d_%s' % (f, up)]
        assert d[1] < 0.075 and d[0] > 0.4 and (d[2] > 0) == (down == 'L'), 'frame %d: %s foot %s' % (f, down, d)
        assert u[1] > 0.1, 'frame %d: %s foot should be lifted %s' % (f, up, u)
    log('gait: foot joint (ahead of hip, height, x) %s' % feet)
    fk = {n: check_fk(arm_ob, a, n) for n, a in acts.items()}
    log('pose maths = Blender evaluation (max %.2e m)' % max(fk.values()))
    report = {'bones': bones, 'bone_parents': {b.name: b.parent.name if b.parent else None for b in arm_ob.data.bones},
              'fps': FPS, 'clips_frames': CLIPS, 'run_feet_ahead_height_x': feet, 'rider_glb': os.path.basename(RIDER_GLB) if HAVE_RIDER else None,
              'anchors_on_bones': {'anchor_saddle': 'body', 'anchor_neck': 'neck_3', 'anchor_eyes': 'head',
                                   'anchor_head': 'head'},
              'feet_lowest_mm_run': foot_report(arm_ob, acts['Run'], CLIPS['Run']),
              'feet_lowest_mm_idle_min': min(foot_report(arm_ob, acts['Idle'], CLIPS['Idle'])),
              'feet_lowest_mm_jump': foot_report(arm_ob, acts['Jump'], CLIPS['Jump'])}

    # GLB: Principled materials, the bird and scarf skinned, saddle and goggles rigid on their anchors
    R['material_mode']('export')
    for o in bpy.context.selected_objects:
        o.select_set(False)
    for o in [root_e, arm_ob, bird] + list(anchors.values()) + list(kit.values()):
        o.select_set(True)
    for tr in arm_ob.animation_data.nla_tracks:
        tr.mute = False
    bpy.ops.export_scene.gltf(filepath=GLB, export_format='GLB', use_selection=True, export_apply=False,
                              export_vertex_color='ACTIVE', export_yup=True, export_extras=True,
                              export_materials='EXPORT', export_image_format='AUTO', export_skins=True,
                              export_animations=True, export_animation_mode='ACTIONS', export_frame_range=False,
                              export_force_sampling=True, export_optimize_animation_size=False,
                              export_def_bones=False, export_reset_pose_bones=True, export_influence_nb=4)
    for tr in arm_ob.animation_data.nla_tracks:
        tr.mute = True
    R['material_mode']('toon')
    report['glb'] = check_glb(GLB)
    report['glb_bytes'] = os.path.getsize(GLB)
    log('GLB ok: %d joints, clips %s, triangles %s' % (report['glb']['joints'], report['glb']['clips_s'],
                                                       report['glb']['triangles']))
    report['charview'] = charview()

    # the rider (read only), seated as in round 3; only when NOSTRICH_RIDER_GLB points at one
    rig = rmesh = None
    if HAVE_RIDER:
        sc.render.fps = 24                  # the rider's Ride clip is 25 keys over 1 s: import it as frames 0..24
        rig, rmesh = R['import_rider'](anchors['anchor_saddle'])
        a = rig.animation_data.action
        assert abs(a.frame_range[1] - a.frame_range[0] - CLIPS['Run']) < 1e-3, 'Ride is not a 24-frame loop here'
        rig.location = (0, 0, RIDER_LIFT)
        sc.render.fps, sc.render.fps_base = FPS, 1.0
        bpy.context.view_layer.update()
        if not NO_CHECK:
            seat = Seat(arm_ob, rig, rmesh)
            report['seat_check'] = run_seat_check(arm_ob, acts, seat)
    else:
        log('note: NOSTRICH_RIDER_GLB not set or not a file; skipping the seat check and run_strip_rider.png')
    with open(os.path.join(HERE, 'rig_report.json'), 'w') as f:
        json.dump(report, f, indent=1)
    if not NO_RENDER:
        report['images'] = renders(arm_ob, acts, rig, rmesh)
        os.rmdir(TILES)
    with open(os.path.join(HERE, 'rig_report.json'), 'w') as f:
        json.dump(report, f, indent=1)

    # tidy: the rider must not be saved; keep our clips
    if HAVE_RIDER:
        imgs = [n.image for m in rmesh.data.materials if m and m.node_tree for n in m.node_tree.nodes
                if n.type == 'TEX_IMAGE' and n.image]
        mats = [m for m in rmesh.data.materials if m and m.name not in R['MATS']]
        ride = rig.animation_data.action if rig.animation_data else None
        me, ad = rmesh.data, rig.data
        R['OUTLINED'].remove(rmesh)
        OB.remove(rmesh)
        OB.remove(rig)
        bpy.data.meshes.remove(me)
        bpy.data.armatures.remove(ad)
        for m in mats:
            bpy.data.materials.remove(m)
        for im in imgs:
            if im.name not in [i.name for i in R['IMAGES'].values()]:
                bpy.data.images.remove(im)
    for a in list(bpy.data.actions):
        if a.name not in CLIPS:
            bpy.data.actions.remove(a)
    bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    assert set(a.name for a in bpy.data.actions) == set(CLIPS)
    set_action(arm_ob, acts['Run'])
    sc.frame_set(0)
    bpy.ops.wm.save_as_mainfile(filepath=BLEND, compress=True)
    if os.path.exists(BLEND + '1'):
        os.remove(BLEND + '1')
    log('done:', os.path.basename(GLB), os.path.basename(BLEND), 'rig_report.json', report.get('images', []))


main()
