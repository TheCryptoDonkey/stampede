"""Nostrich kit, second version: the goggles, scarf and saddle girth refitted so that they no longer cut into the bird.

    v2 changes, all in the section "v2 refits" below and the three lines in assemble() that call it:
      goggles: cups turned 5 degrees outward and stood 5.5 cm further out along their axes (clear of the beak, head and
               eye bulges); strap ends run up to the cups' rims; strap rear lifted over the neck.
      scarf:   every skinned vertex is lifted (rest pose, along the outward direction) by the most any frame of Run, Idle
               or Jump needs to leave the bird, then smoothed over the mesh. Same topology and weights.
      saddle:  girth moved forward under the belly (clear of the legs' swing) and over the skirt feathers; cloth lifted 8 mm.
    `-- --v1` builds the three pieces as they were (for the before pictures). `-- --compare DIR` renders the
    close-ups for fix_compare.png into DIR and, when DIR already has the before tiles, composes it.
    Everything else (the other seven pieces, names, materials, anchors, triangle counts) is as in the first version.

Nostrich kit: the rest of the approved accessories, modelled in the style of the saddle, goggles and scarf.

    nice -n 19 blender -b --python-exit-code 1 -P build_kit.py
    ... -- --no-render    build, clash check, export; no images
    ... -- --no-check     build, export, images; no clash check
    ... -- --quick        clash check on Run only (all pieces), fewer images
    ... -- --probe        print the obstacle numbers the head pieces are fitted to, then stop

Input (read only): `../rig/nostrich_rigged.blend` (the approved, rigged bird with the saddle, goggles and scarf)
and round 3's script `../round3/build_nostrich.py`, executed without its main() for its builders and helpers.
Nothing is written beside either of them. Output, all beside this script: `nostrich_kit.glb`,
`nostrich_kit.blend`, `nostrich_kit_atlas.png`, `cloth_*.png`, `kit_report.json` and the review images.

Axes as round 3: Blender Z up, the bird faces -Y, +X is the bird's left (glTF: +Z forward, +Y up, +X left).
Rigid pieces are authored in their anchor's local space. At rest the anchors have no rotation, so a piece's
vertices are its world position minus the anchor's world position.
"""
import bpy, bmesh, math, os, sys, json, struct, time
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RIG = os.path.normpath(os.path.join(HERE, '..', 'rig'))
R3 = os.path.normpath(os.path.join(HERE, '..', 'round3'))
RIG_BLEND = os.path.join(RIG, 'nostrich_rigged.blend')
R3_SCRIPT = os.path.join(R3, 'build_nostrich.py')
ARGS = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
V1 = '--v1' in ARGS
NO_RENDER, NO_CHECK, QUICK, PROBE = '--no-render' in ARGS, '--no-check' in ARGS, '--quick' in ARGS, '--probe' in ARGS
TILES = os.path.join(HERE, '_tiles')
GLB = os.path.join(HERE, 'nostrich_kit.glb')
GLB_V1 = os.path.join(HERE, 'nostrich_kit_v1.glb')
BLEND = os.path.join(HERE, 'nostrich_kit.blend')
T0 = time.time()
CLIPS = {'Run': 24, 'Idle': 100, 'Jump': 32}
D2R = math.pi / 180
TRI_BUDGET = 1000


def log(*a):
    print('[kit %6.1fs]' % (time.time() - T0), *a, flush=True)


# ---------------------------------------------------------------- the rigged bird and round 3's helpers (read only)
bpy.ops.wm.open_mainfile(filepath=RIG_BLEND)
_src = open(R3_SCRIPT).read().rstrip().splitlines()
assert _src[-1].strip() == 'main()', 'round 3 script no longer ends with main()'
R = {'__file__': R3_SCRIPT, '__name__': 'round3'}
_argv = sys.argv
sys.argv = [sys.argv[0]]                    # its own flags stay off
exec(compile('\n'.join(_src[:-1]), R3_SCRIPT, 'exec'), R)
sys.argv = _argv
R['HERE'], R['TILES'] = HERE, TILES          # every helper that writes or logs a path now points here
with open(os.path.join(R3, 'tint.json')) as f:
    R['BODY_DETAIL_MEAN'] = json.load(f)['body_detail_mean']
R['MAT_DEF']['tint_feather']['col'] = R['feather_factor'](R['BIRD_COLOUR'])
for name in R['MAT_DEF']:
    m = bpy.data.materials.get(name)
    if m is None:
        m = bpy.data.materials.new(name)
        m.use_nodes = True
    R['MATS'][name] = m
R['IMAGES']['bird'] = bpy.data.images['nostrich_atlas.png']
R['IMAGES']['kit'] = bpy.data.images['nostrich_kit_atlas.png']
for im in R['IMAGES'].values():
    if im.packed_file is None:
        im.pack()

P, FWD, UP, LEFT = R['P'], R['FWD'], R['UP'], R['LEFT']
MB, loft, loft_rings, revolve, lens_slab, spheroid = R['MB'], R['loft'], R['loft_rings'], R['revolve'], R['lens_slab'], R['spheroid']
hexlin, MATS, MAT_DEF, REGS, uvrect = R['hexlin'], R['MATS'], R['MAT_DEF'], R['REGS'], R['uvrect']
neck_at, neck_tan, neck_radii = R['neck_at'], R['neck_tan'], R['neck_radii']
HEAD_R, HK, HS, EYE_DIST, EYE_R = R['HEAD_R'], R['HK'], R['HS'], R['EYE_DIST'], R['EYE_R']
head_r_along, eye_dir, fft_noise, smoothstep = R['head_r_along'], R['eye_dir'], R['fft_noise'], R['smoothstep']
catmull, bez = R['catmull'], R['bez']
OB = bpy.data.objects
bird = OB['nostrich_body']
arm_ob = OB['nostrich_rig']
anchors = {k: OB[k] for k in ('anchor_head', 'anchor_eyes', 'anchor_neck', 'anchor_saddle')}
cam, sun = OB['cam'], OB['sun']
R['OUTLINED'][:] = [o for o in OB if o.type == 'MESH' and 'outline' in o.modifiers]
SC = bpy.context.scene
KIT_COLOUR = R['KIT_COLOUR']

# the existing kit gets its final node names
RENAME = {'kit_goggles': 'kit_eyes_goggles', 'kit_scarf': 'kit_neck_scarf'}
for old, new in RENAME.items():
    OB[old].name = new
    OB[new].data.name = new


def set_action(act):
    ad = arm_ob.animation_data or arm_ob.animation_data_create()
    ad.action = act
    if act is not None and hasattr(ad, 'action_slot') and len(getattr(act, 'slots', [])):
        ad.action_slot = act.slots[0]


def to_rest():
    set_action(None)
    for pb in arm_ob.pose.bones:
        pb.location, pb.rotation_quaternion, pb.rotation_euler, pb.scale = (0, 0, 0), (1, 0, 0, 0), (0, 0, 0), (1, 1, 1)
    bpy.context.view_layer.update()


to_rest()
for k, e in anchors.items():
    m3 = e.matrix_world.to_3x3()
    assert max(abs(m3[i][j] - (1.0 if i == j else 0.0)) for i in range(3) for j in range(3)) < 1e-4, k + ' is rotated at rest'
ANCH = {k: e.matrix_world.translation.copy() for k, e in anchors.items()}
H = P(*R['HEAD_C'])                                  # head centre, Blender coordinates
log('bird loaded; anchors at rest', {k: tuple(round(x, 4) for x in v) for k, v in ANCH.items()})


# ---------------------------------------------------------------- the head frame
def ev(az, lat):
    """Unit direction from the head centre: az from forward towards the bird's left, lat above the horizon (radians)."""
    return FWD * (math.cos(lat) * math.cos(az)) + LEFT * (math.cos(lat) * math.sin(az)) + UP * math.sin(lat)


def hp(az, lat, off=0.0):
    """A point `off` outside the head ellipsoid, in direction (az, lat) from the head centre."""
    e = ev(az, lat)
    return H + e * (head_r_along(e) + off)


def to_azlat(p):
    d = p - H
    r = d.length
    return math.atan2(d.dot(LEFT), d.dot(FWD)), math.asin(max(-1, min(1, d.z / r))), r


BIRD_MB = R['build_bird']()


def smooth(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)




# ---------------------------------------------------------------- textures: kit atlas (one new region) and cloth patterns
REGS['shell'] = ('kit', 320, 384, 128, 64)       # tintable hard shell: smooth, a little speckle
srgb_encode = R['srgb_encode']
CLOTH_PATTERNS = ('plain', 'stripes', 'checks', 'zap')
CLOTH_PX = (512, 256)                              # width (along the bird), height (round it)


def new_image(name, arr_enc, path):
    """arr_enc: (h, w, 3 or 4) already sRGB-encoded, row 0 = bottom (UV v = 0). Saved as PNG, reloaded from disk."""
    h, w = arr_enc.shape[:2]
    rgba = np.ones((h, w, 4), np.float32)
    rgba[:, :, :3] = arr_enc[:, :, :3]
    im = bpy.data.images.new('_tmp_' + name, w, h, alpha=False)
    im.pixels.foreach_set(rgba.ravel())
    im.filepath_raw = path
    im.file_format = 'PNG'
    im.save()
    bpy.data.images.remove(im)
    log('wrote', os.path.relpath(path, HERE), '%dx%d' % (w, h))
    return bpy.data.images.load(path)


def extend_kit_atlas():
    """The saddle/goggles/scarf atlas with the shell region painted in; every other pixel unchanged."""
    old = R['IMAGES']['kit']
    A = ATL = 512
    px = np.empty(A * A * 4, np.float32)
    old.pixels.foreach_get(px)
    px = px.reshape(A, A, 4).copy()
    rng = np.random.default_rng(20261130)
    _, x0, y0, w, h = REGS['shell']
    y = ((np.arange(h) + 0.5) / h)[:, None]
    v = 0.965 + 0.022 * fft_noise(h, w, 2.0, 3.0, rng) + 0.012 * fft_noise(h, w, 0.8, 0.8, rng)
    v = v * (1 - 0.05 * np.abs(np.sin(math.pi * y * 2)))               # a faint band, like a moulded seam
    px[y0:y0 + h, x0:x0 + w, :3] = srgb_encode(np.clip(v, 0, 1))[:, :, None]
    old.name = '_old_kit_atlas'
    im = new_image('kit_atlas', px[:, :, :3], os.path.join(HERE, 'nostrich_kit_atlas.png'))
    im.pack()
    R['IMAGES']['kit'] = im
    bpy.data.images.remove(old)
    return im


def cloth_dims():
    """Rough size in metres of the saddle cloth: (along the bird, round it), from the saddle mesh."""
    ob = OB['kit_saddle']
    me = ob.data
    ni, nj = 9, 15
    bot = lambda i, j: me.vertices[i * nj + j].co
    along = sum((bot(i + 1, nj // 2) - bot(i, nj // 2)).length for i in range(ni - 1))
    rnd = sum((bot(ni // 2, j + 1) - bot(ni // 2, j)).length for j in range(nj - 1))
    return along, rnd


BOLT = [(0.18, 1.00), (-0.42, -0.06), (-0.04, -0.06), (-0.22, -1.00), (0.44, 0.12), (0.05, 0.12), (0.34, 1.00)]


def paint_cloth(kind, dims, rng_seed=20261201):
    """One cloth pattern, grey (the kit colour tints it): w x h px, x along the bird (forward +), y round the cloth
    (0 over the back, +-1 at the hems). Hem, piping, hanging folds and weave as the original cloth."""
    W, Hh = CLOTH_PX
    rng = np.random.default_rng(rng_seed)
    xs = ((np.arange(W) + 0.5) / W * 2 - 1)[None, :]
    ys = ((np.arange(Hh) + 0.5) / Hh * 2 - 1)[:, None]
    ax_, ay_ = np.abs(xs), np.abs(ys)
    mx, my = dims[0] / 2, dims[1] / 2               # metres per unit of x and y
    X, Y = xs * mx, ys * my
    v = np.full((Hh, W), 0.93, np.float32)
    if kind == 'stripes':                              # four bold bands round the cloth
        per = dims[0] / 4
        ph = (X % per) / per
        v = np.where(np.abs(ph - 0.5) < 0.19, 0.46, v)
        v = np.where(np.abs(ph - 0.5) < 0.19 + 0.035, np.minimum(v, 0.70), v)
    elif kind == 'checks':                             # square checks, about 11 cm
        sq = 0.11
        cx_, cy_ = np.floor(X / sq + 50).astype(int), np.floor(Y / sq + 50).astype(int)
        v = np.where((cx_ + cy_) % 2 == 0, 0.93, 0.50).astype(np.float32)
    elif kind == 'zap':                                # a lightning bolt on each flank
        poly = np.array(BOLT, np.float64)
        scale = 0.21                                   # half-height in metres
        for sgn in (-1, 1):
            cy = sgn * my * 0.56
            # bolt points up (towards the back, y = 0): flip the bolt for the side whose "up" is the other way
            px_ = X + 0 * Y
            py_ = (Y - cy) * (-sgn)
            Px, Py = px_ / (scale * 0.85), py_ / scale  # bolt unit coordinates
            inside = np.zeros_like(Px, bool)
            n = len(poly)
            for k in range(n):                         # even-odd rule
                (x1, y1), (x2, y2) = poly[k], poly[(k + 1) % n]
                cond = ((y1 > Py) != (y2 > Py)) & (Px < (x2 - x1) * (Py - y1) / (y2 - y1 + 1e-12) + x1)
                inside ^= cond
            # distance-ish outline: dilate the inside mask by a few pixels
            from numpy.lib.stride_tricks import sliding_window_view
            pad = 3
            ip = np.pad(inside, pad)
            dil = sliding_window_view(ip, (2 * pad + 1, 2 * pad + 1)).max(axis=(-1, -2))
            v = np.where(dil & ~inside, 1.0, v)
            v = np.where(inside, 0.22, v)
    v = np.where((ay_ > 0.84) | (ax_ > 0.88), 0.70, v)                                  # hem
    v = np.where(((ay_ > 0.80) & (ay_ < 0.84) & (ax_ < 0.88)) | ((ax_ > 0.84) & (ax_ < 0.88) & (ay_ < 0.84)), 1.0, v)  # piping
    v = v * (1 + 0.06 * fft_noise(Hh, W, 1.0, 14.0, rng, ang=math.pi / 2))             # folds hanging down the sides
    v = v * (1 + 0.025 * np.sin((np.arange(W)[None, :] + np.arange(Hh)[:, None]) * 1.3)
             * np.sin((np.arange(W)[None, :] - np.arange(Hh)[:, None]) * 1.3))            # weave
    v = v * (1 - 0.10 * smoothstep(0.3, 1.0, ay_))
    return np.clip(v, 0, 1)


def make_cloth_images():
    dims = cloth_dims()
    log('saddle cloth is about %.2f m along the bird by %.2f m round it' % dims)
    ims = {}
    for kind in CLOTH_PATTERNS:
        arr = paint_cloth(kind, dims)
        ims[kind] = new_image('cloth_' + kind, np.repeat(srgb_encode(arr)[:, :, None], 3, axis=2),
                              os.path.join(HERE, 'cloth_%s.png' % kind))
        ims[kind].name = 'cloth_' + kind
        ims[kind].pack()
        R['IMAGES']['cloth_' + kind] = ims[kind]
    return ims


# ---------------------------------------------------------------- materials for the new pieces
FIXED = {   # fixed-colour details (factor = colour, no atlas)
    'gem': '#e0304f', 'pad': '#2c2433', 'shade_lens': '#1b1730', 'visor': '#2b4a78', 'steel': '#b4bec8',
    'trim': '#f5ead0',
}
for k, hx in FIXED.items():
    MAT_DEF[k] = dict(col=hexlin(hx))
for kind in CLOTH_PATTERNS:
    MAT_DEF['tint_cloth_' + kind] = dict(col=hexlin(KIT_COLOUR), vc=True, tex='cloth_' + kind)
TINT_MATS = ('tint_kit',) + tuple('tint_cloth_' + k for k in CLOTH_PATTERNS)


def make_new_materials():
    for name in MAT_DEF:
        if name not in MATS:
            m = bpy.data.materials.new(name)
            m.use_nodes = True
            m.use_backface_culling = True
            MATS[name] = m


# ---------------------------------------------------------------- builders: shared helpers
MAT_REG = {'brass': 'brass', 'strap': 'strap', 'leather': 'leather', 'lens': 'lens'}
SQ = lambda th: (math.copysign(abs(math.cos(th)) ** 0.5, math.cos(th)), math.copysign(abs(math.sin(th)) ** 0.5, math.sin(th)))


def grid_shell(mb, O, I, mat_fn, reg, ow=0.8, shade=1.0, closed_j=True):
    """A closed annular shell: outer grid O[i][j] and inner grid I[i][j] (i across, from the hole edge i=0 to the rim
    i=ns; j round, periodic), joined by a strip at both edges. mat_fn(surface, i, j) -> material name."""
    ns, nt = len(O) - 1, len(O[0])
    R0 = uvrect(reg)

    def uv_of(m, s, t):
        r = uvrect(MAT_REG.get(m, reg if m.startswith('tint') else None))
        return (r[0] + s * (r[2] - r[0]), r[1] + t * (r[3] - r[1]))
    vo = [[mb.vert(p, ow) for p in row] for row in O]
    vi = [[mb.vert(p, ow) for p in row] for row in I]

    def face(vs, surf, i, j, st):
        m = mat_fn(surf, i, j)
        mb.face(vs, mb.mat(m), shade, [uv_of(m, *q) for q in st])
    for j in range(nt):
        j1 = (j + 1) % nt
        s0, s1 = j / nt, (j + 1) / nt
        for i in range(ns):
            t0, t1 = i / ns, (i + 1) / ns
            st = [(s0, t0), (s1, t0), (s1, t1), (s0, t1)]
            face([vo[i][j], vo[i][j1], vo[i + 1][j1], vo[i + 1][j]], 'out', i, j, st)
            face([vi[i][j], vi[i + 1][j], vi[i + 1][j1], vi[i][j1]], 'in', i, j, st)
        face([vo[ns][j], vi[ns][j], vi[ns][j1], vo[ns][j1]], 'rim', ns, j, [(s0, 1), (s0, 1), (s1, 1), (s1, 1)])
        face([vo[0][j], vo[0][j1], vi[0][j1], vi[0][j]], 'hole', 0, j, [(s0, 0), (s1, 0), (s1, 0), (s0, 0)])
    return vo, vi


def circ_smooth(vals, win_bins, how):
    n = len(vals)
    out = []
    for k in range(n):
        w = [vals[(k + d) % n] for d in range(-win_bins, win_bins + 1)]
        out.append(max(w) if how == 'max' else sum(w) / len(w))
    return out


def fit_rim(obstacles, floor_fn, r_in, margin_deg, win_deg=12.0, bins=72):
    """Rim latitude (radians) per azimuth bin, high enough to clear every obstacle point that would lie in the shell
    (the points more than r_in outside the head) by margin_deg, and never below floor_fn(az)."""
    req = [-1.6] * bins
    bw = 2 * math.pi / bins
    for p in obstacles:
        az, lat, r = to_azlat(p)
        if r - head_r_along((p - H).normalized()) < r_in - 0.004:
            continue
        k = int(round((az % (2 * math.pi)) / bw)) % bins
        req[k] = max(req[k], lat)
    wb = int(round(win_deg * D2R / bw))
    req = circ_smooth(circ_smooth(req, wb, 'max'), wb, 'avg')
    req = [q + margin_deg * D2R for q in req]
    return lambda az: max(floor_fn(abs(((az + math.pi) % (2 * math.pi)) - math.pi)),
                          interp_circ(req, az % (2 * math.pi), bw))


def interp_circ(vals, a, bw):
    n = len(vals)
    f = a / bw
    k = int(math.floor(f)) % n
    t = f - math.floor(f)
    return vals[k] * (1 - t) + vals[(k + 1) % n] * t


def knots(tab):
    """Piecewise smooth interpolation through (degrees, value-in-degrees) rows, returned in radians."""
    def f(d):
        d = d / D2R
        for (x0, y0), (x1, y1) in zip(tab, tab[1:]):
            if d <= x1:
                return (y0 + (y1 - y0) * smooth((d - x0) / (x1 - x0))) * D2R
        return tab[-1][1] * D2R
    return f


class ClearField:
    """Height (m, outside the head ellipsoid) of a set of obstacle points, on an (az, lat) grid: dilated and smoothed,
    so a shell that stays above it clears the obstacle with a margin."""
    def __init__(self, pts, dilate_deg=10.0, blur=0):
        self.da = 5 * D2R
        self.na, self.nl = 72, 37                       # az 0..355, lat -90..90 in 5 deg
        g = np.zeros((self.nl, self.na))
        for p in pts:
            az, lat, r = to_azlat(p)
            off = r - head_r_along((p - H).normalized())
            i = int(round((lat + math.pi / 2) / self.da))
            j = int(round((az % (2 * math.pi)) / self.da)) % self.na
            g[i, j] = max(g[i, j], off)
        k = int(round(dilate_deg * D2R / self.da))
        d = np.zeros_like(g)
        for di in range(-k, k + 1):
            for dj in range(-k, k + 1):
                if di * di + dj * dj <= k * k + 1:
                    sh = np.roll(g, (di, dj), axis=(0, 1))
                    if di > 0:
                        sh[:di] = 0
                    elif di < 0:
                        sh[di:] = 0
                    d = np.maximum(d, sh)
        for _ in range(blur):
            d = (d + np.roll(d, 1, 1) + np.roll(d, -1, 1)) / 3
        self.g = d

    def __call__(self, az, lat):
        f = (lat + math.pi / 2) / self.da
        i = min(max(int(math.floor(f)), 0), self.nl - 2)
        t = min(max(f - i, 0.0), 1.0)
        a = (az % (2 * math.pi)) / self.da
        j = int(math.floor(a)) % self.na
        u = a - math.floor(a)
        j1 = (j + 1) % self.na
        v0 = self.g[i, j] * (1 - u) + self.g[i, j1] * u
        v1 = self.g[i + 1, j] * (1 - u) + self.g[i + 1, j1] * u
        return v0 * (1 - t) + v1 * t


BROW_FIELD = None


def surface_samples(ob, part, n=6):
    """Dense points on the faces of one part of the bird (rest pose, world coordinates)."""
    me = ob.data
    mw = ob.matrix_world
    pts = []
    for a_, b_ in BIRD_MB.franges[part]:
        for fi in range(a_, b_):
            vs = [mw @ me.vertices[i].co for i in me.polygons[fi].vertices]
            if len(vs) == 4:
                for u in range(n):
                    for v in range(n):
                        fu, fv = u / (n - 1), v / (n - 1)
                        pts.append(vs[0] * (1 - fu) * (1 - fv) + vs[1] * fu * (1 - fv) + vs[2] * fu * fv + vs[3] * (1 - fu) * fv)
            else:
                pts.extend(vs)
                c = sum(vs, Vector()) / len(vs)
                pts.append(c)
                pts.extend((v + c) / 2 for v in vs)
    return pts


def brow_field():
    """The bird's brow ridges and eye bulges (they stand up to 6 cm off the head)."""
    global BROW_FIELD
    if BROW_FIELD is None:
        BROW_FIELD = ClearField(surface_samples(bird, 'brows') + surface_samples(bird, 'eyes'))
    return BROW_FIELD


CREST = None      # crest vertices in head-centred coordinates, filled from the bird mesh


def crest_points():
    global CREST
    if CREST is None:
        me = bird.data
        mbp = R['build_bird']()
        ids = set()
        for a, b in mbp.franges['tufts']:
            ids.update(v for fi in range(a, b) for v in me.polygons[fi].vertices)
        CREST = [bird.matrix_world @ me.vertices[i].co - H for i in sorted(ids)]
    return CREST


def crest_hole(off_mid, margin):
    """Hole in a shell over the head for the crest: an ellipse in plan, (cx, ax, ay), grown until it holds every crest
    vertex between the head's surface and the shell's top, plus `margin`. Returns lat_hole(az)."""
    pts = [p for p in crest_points() if HEAD_R * 0.85 < p.z < HEAD_R + off_mid + 0.06]
    xs = [-p.y for p in pts]
    ys = [p.x for p in pts]
    cx = 0.5 * (max(xs) + min(xs))
    hx, hy = 0.5 * (max(xs) - min(xs)), max(abs(y) for y in ys)
    k = 1.0
    while not all(((x - cx) / (hx * k + margin)) ** 2 + (y / (hy * k + margin)) ** 2 < 1 for x, y in zip(xs, ys)):
        k += 0.02
    ax, ay = hx * k + margin, hy * k + margin

    def rho(th):                       # distance from the head's vertical axis to the ellipse along direction th
        c, s = math.cos(th), math.sin(th)
        a = (c / ax) ** 2 + (s / ay) ** 2
        b = -2 * cx * c / ax ** 2
        cc = (cx / ax) ** 2 - 1
        return (-b + math.sqrt(b * b - 4 * a * cc)) / (2 * a)

    def lat_hole(az):
        target = rho(az)
        lo, hi = 0.2, math.pi / 2          # lat where the horizontal distance of the shell's mid-surface equals target
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            e = ev(az, mid)
            h = (head_r_along(e) + off_mid) * math.cos(mid)
            lo, hi = (mid, hi) if h > target else (lo, mid)
        return 0.5 * (lo + hi)
    return lat_hole, (cx, ax, ay)


def dome_shell(mb, lat_hole, lat_rim, off_in, thick, nt, ns, mat_fn, reg='shell', ow=0.8, ease=lambda s: s, off_prof=None):
    """A shell over the head between lat_hole(az) and lat_rim(az). Its inner surface is off_in outside the head's
    ellipsoid, lifted wherever the brow ridges and eyes stand higher; `thick` thick; off_prof adds to the outside."""
    fld = brow_field()
    O, I = [], []
    for i in range(ns + 1):
        ro, ri = [], []
        for j in range(nt):
            az = -math.pi + 2 * math.pi * j / nt
            la0, la1 = lat_hole(az), lat_rim(az)
            lat = la0 + (la1 - la0) * ease(i / ns)
            oi = max(off_in, fld(az, lat) + 0.012)
            add = off_prof(i / ns, az) if off_prof else 0.0
            ro.append(hp(az, lat, oi + thick + add))
            ri.append(hp(az, lat, oi))
        O.append(ro); I.append(ri)
    return grid_shell(mb, O, I, mat_fn, reg, ow), O, I


def surface_dir(az, lat, pk):
    """Unit direction leaving the head's surface at (az, lat), downhill along the meridian and tilted up by pk."""
    e = ev(az, lat)
    down = (FWD * (math.sin(lat) * math.cos(az)) + LEFT * (math.sin(lat) * math.sin(az)) - UP * math.cos(lat))
    return (down * math.cos(pk) + e * math.sin(pk)).normalized(), e


# ---------------------------------------------------------------- eyes: shades
SHADE_D = 0.352            # lens centre's distance from the head centre along the eye direction
SHADE_RX, SHADE_RY = 0.128, 0.108     # lens half width (across) and half height


def eye_axes(side):
    d = eye_dir(side)
    n = (UP - d * d.dot(UP)).normalized()
    b = d.cross(n).normalized()
    if b.dot(LEFT * side) < 0:
        b = -b
    return d, n, b          # axis, up in the lens plane, outwards in the lens plane


def build_shades():
    """Rounded-square sunglasses: a tinted frame, dark lenses, a bridge over the beak and two arms along the head."""
    mb = MB()
    cents = {}
    with mb.part('lenses'):
        for side in (1, -1):
            d, n, b = eye_axes(side)
            C = H + d * SHADE_D
            cents[side] = (C, d, n, b)
            spheroid(mb, C, d, n, 0.008, SHADE_RY, SHADE_RX, 4, 14, 'shade_lens', 1.0, 0.0, reg=None)
            # a glint: a slim bar across the upper outer corner of the lens front
            gn = (n * 0.8 - b * 0.6).normalized()
            spheroid(mb, C + d * 0.0072 + n * (SHADE_RY * 0.42) + b * (SHADE_RX * 0.38), d, gn, 0.0035, 0.050, 0.011, 3, 4, 'trim', 1.0, 0.0)
    with mb.part('frames'):
        for side in (1, -1):
            C, d, n, b = cents[side]
            m = 20
            pts = [C + n * ((SHADE_RY + 0.007) * math.cos(2 * math.pi * k / m) * (1 + 0.04 * math.cos(4 * math.pi * k / m)))
                   + b * ((SHADE_RX + 0.007) * math.sin(2 * math.pi * k / m)) for k in range(m)]
            loft(mb, pts, [(0.0085, 0.0085)] * m, 4, 'tint_kit', 1.0, 0.8, n0=d, closed=True, profile=SQ, reg='shell')
        # bridge: over the beak's root between the inner edges of the lenses
        (CL, dL, nL, bL), (CR, dR, nR, bR) = cents[1], cents[-1]
        pl = CL - bL * (SHADE_RX + 0.004) + nL * 0.025
        pr = CR - bR * (SHADE_RX + 0.004) + nR * 0.025
        mid = (pl + pr) / 2 + UP * 0.022 + FWD * 0.012
        pts = catmull([pl, mid, pr], 7)
        loft(mb, pts, [(0.010, 0.010)] * 7, 4, 'tint_kit', 1.0, 0.8, n0=UP, profile=SQ, reg='shell')
        # arms: from the outer edge of each lens, back along the side of the head, ending in a small hook
        for side in (1, -1):
            C, d, n, b = cents[side]
            p0 = C + b * (SHADE_RX + 0.004) + n * 0.02
            ctrl = [p0, hp(side * 70 * D2R, 22 * D2R, 0.016), hp(side * 98 * D2R, 16 * D2R, 0.012),
                    hp(side * 124 * D2R, 8 * D2R, 0.010), hp(side * 140 * D2R, -2 * D2R, 0.010)]
            pts = catmull(ctrl, 10)
            loft(mb, pts, [(0.012, 0.0065)] * 10, 4, 'tint_kit', 1.0, 0.8, n0=UP, profile=SQ, reg='shell')
    return mb


# ---------------------------------------------------------------- head: helmet, cap, crown, headphones
def build_helmet(obstacles):
    """A racing helmet: thick shell with a slot for the crest, ear flaps, a smoked peak, two cream stripes, rivets."""
    mb = MB()
    OFF_IN, THICK = 0.034, 0.030
    OFF_OUT = OFF_IN + THICK
    floor = knots([(0, 56), (70, 54), (125, -12), (150, -14), (172, 4), (180, 8)])
    rim = fit_rim(obstacles, floor, OFF_IN, 6.0, win_deg=18.0)
    lat_hole, hole = crest_hole((OFF_IN + OFF_OUT) / 2, 0.022)

    def mat_fn(surf, i, j):
        return 'steel' if (surf == 'rim' or (surf == 'out' and i == NS - 1)) else 'tint_kit'
    NT, NS = 28, 5
    with mb.part('shell'):
        dome_shell(mb, lat_hole, rim, OFF_IN, THICK, NT, NS, mat_fn, off_prof=lambda s, az: 0.016 * math.sin(math.pi * min(1, s * 1.3)))
    # peak: a smoked visor leaving the front rim, tilted up
    with mb.part('peak'):
        ni, nj = 7, 3
        TH = 40 * D2R

        def peak(u, v, thick):
            th = u * TH
            la = rim(th)
            dirv, e = surface_dir(th, la, 48 * D2R)
            base = hp(th, la, max(OFF_IN, brow_field()(th, la) + 0.012) + THICK - 0.004)
            Lb = 0.10 * (1 - 0.50 * u * u)
            return base + dirv * (Lb * (v + 1) / 2) + e * thick
        lens_slab(mb, ni, nj, lambda u, v: peak(u, v, 0.0), lambda u, v: peak(u, v, 0.010), 'visor', ow=0.8)
    # rivets on the ear flaps
    with mb.part('rivets'):
        for side in (1, -1):
            az, la = side * 112 * D2R, -2 * D2R
            C = hp(az, la, OFF_OUT + 0.004)
            e = ev(az, la)
            spheroid(mb, C, e, UP, 0.010, 0.020, 0.020, 3, 8, 'brass', 1.0, 0.6, reg='brass')
    return mb, rim


def build_cap(obstacles):
    """A baseball cap: soft dome with a slot for the crest, a cream band and grommet, a long curved brim."""
    mb = MB()
    OFF_IN, THICK = 0.030, 0.014
    OFF_OUT = OFF_IN + THICK
    floor = knots([(0, 56), (70, 50), (125, 14), (180, 12)])
    rim = fit_rim(obstacles, floor, OFF_IN, 6.0)
    lat_hole, hole = crest_hole((OFF_IN + OFF_OUT) / 2, 0.024)
    NT, NS = 24, 6

    def mat_fn(surf, i, j):
        if surf == 'hole' or (surf == 'out' and i in (0, NS - 1)):
            return 'trim'
        return 'tint_kit'
    with mb.part('crown'):
        dome_shell(mb, lat_hole, rim, OFF_IN, THICK, NT, NS, mat_fn,
                   off_prof=lambda s, az: 0.016 * math.sin(math.pi * s) ** 0.8)
    with mb.part('brim'):
        ni, nj = 9, 4
        TH = 62 * D2R

        def brim(u, v, thick):
            th = u * TH
            la = rim(th)
            dirv, e = surface_dir(th, la, 48 * D2R)
            base = hp(th, la, max(OFF_IN, brow_field()(th, la) + 0.012) + THICK - 0.002)
            Lb = 0.13 * (1 - 0.60 * abs(u) ** 1.7)
            side_bend = UP * (-0.04 * u * u * ((v + 1) / 2))       # the brim curves down at the edges
            return base + dirv * (Lb * (v + 1) / 2) + e * thick + side_bend
        lens_slab(mb, ni, nj, lambda u, v: brim(u, v, 0.0), lambda u, v: brim(u, v, 0.009), 'tint_kit', ow=0.8, reg='shell')
    return mb, rim


def build_crown(obstacles):
    """A small gold crown on a velvet band, tilted back, five points with a gem each. Open top: the crest comes through."""
    mb = MB()
    OFF_IN, OFF_OUT = 0.022, 0.040
    NP, NC = 5, 6                # points, columns per point
    nt = NP * NC
    # ring base latitude: high at the front, lower at the back (the crown sits pushed back on the head)
    rim = fit_rim(obstacles, lambda a: (62 - 26 * 0.5 * (1 - math.cos(a))) * D2R, OFF_IN, 5.0)
    hband, hspike = 0.038, 0.070
    rows = 3
    fld = brow_field()

    def tri(j):
        k = (j % NC) / NC
        return 1 - abs(2 * ((k + 0.5) % 1) - 1)          # 0 in the valleys, 1 at the tips

    O, I = [], []
    for i in range(rows + 1):
        ro, ri = [], []
        for j in range(nt):
            az = -math.pi + 2 * math.pi * j / nt
            top = hband + hspike * tri(j) ** 1.1
            f = i / rows
            oi = max(OFF_IN, fld(az, rim(az)) + 0.012)    # it rests on the brow ridges at the front
            ro.append(hp(az, rim(az), oi + 0.018) + UP * (top * f))
            ri.append(hp(az, rim(az), oi) + UP * (top * f))
        O.append(ro); I.append(ri)

    def mat_fn(surf, i, j):
        return 'tint_kit' if (i == 0 and surf in ('out', 'in', 'hole')) else 'brass'
    with mb.part('band'):
        grid_shell(mb, O, I, mat_fn, 'shell', 0.8)
    with mb.part('gems'):
        for p in range(NP):
            j = p * NC + NC // 2
            az = -math.pi + 2 * math.pi * j / nt
            C = hp(az, rim(az), max(OFF_IN, fld(az, rim(az)) + 0.012) + 0.021) + UP * 0.022
            e = (hp(az, rim(az), 0) - H)
            e = Vector((e.x, e.y, 0)).normalized()
            spheroid(mb, C, e, UP, 0.010, 0.016, 0.016, 3, 8, 'gem', 1.0, 0.6)
    return mb, rim


def build_headphones():
    """Over-ear headphones: a tilted-back band over the top (behind the crest), a tinted shell and dark pad on each ear."""
    mb = MB()
    AZ, LAT = 100 * D2R, -4 * D2R
    ALPHA = 34 * D2R
    top = UP * math.cos(ALPHA) - FWD * math.sin(ALPHA)

    def arch(phi, off):
        n = (LEFT * math.cos(phi) + top * math.sin(phi)).normalized()
        e_ = min(phi, math.pi - phi)
        off = off + 0.058 * smooth(1 - e_ / (30 * D2R))       # the ends swing out to the middle of each cup
        return H + n * (head_r_along(n) + off)
    with mb.part('band'):
        n = 17
        pts = [arch(math.pi * k / (n - 1), 0.044) for k in range(n)]
        loft(mb, pts, [(0.0085, 0.020)] * n, 4, 'tint_kit', 1.0, 0.8, n0=top, profile=SQ, reg='shell')
    for side in (1, -1):
        C = hp(side * AZ, LAT, 0.032)
        A = ev(side * AZ, LAT)
        # the cup axis follows the head's outward direction, flattened towards the lateral axis
        A = (A + LEFT * side * 0.8).normalized()
        with mb.part('pad'):
            prof = [(0.0, 0.080), (0.020, 0.096), (0.038, 0.100), (0.060, 0.096), (0.074, 0.088)]
            pts = [C + A * d for d, r in prof]
            loft(mb, pts, [(r, r) for d, r in prof], 12, 'pad', 1.0, 0.8, n0=UP, tip0=C - A * 0.002, tip1=None)
        with mb.part('cup'):
            prof = [(0.074, 0.092), (0.084, 0.090), (0.096, 0.080), (0.104, 0.060), (0.108, 0.034)]
            pts = [C + A * d for d, r in prof]
            loft(mb, pts, [(r, r) for d, r in prof], 12, 'tint_kit', 1.0, 0.8, n0=UP, tip1=C + A * 0.110, reg='shell')
        with mb.part('trim'):
            # a slim steel ring where pad meets shell
            prof = [(0.070, 0.0925), (0.078, 0.0935)]
            pts = [C + A * d for d, r in prof]
            loft(mb, pts, [(r, r) for d, r in prof], 12, 'steel', 1.0, 0.8, n0=UP)
    return mb


# ---------------------------------------------------------------- neck: bandana, bow tie
NECK_T0 = R['SCARF_T']


def neck_frame(t):
    q = neck_at(t)
    C = P(q.x, q.y)
    tq = neck_tan(t)
    T = P(tq.x, tq.y).normalized()
    back = (-FWD - T * (-FWD).dot(T)).normalized()
    side = T.cross(back).normalized()
    rn, rb = neck_radii(t)
    return C, T, back, side, rn, rb


def neck_pt(t, phi, off):
    """A point `off` outside the neck at bezier parameter t, phi round the neck from the front (+ to one side)."""
    C, T, back, side, rn, rb = neck_frame(t)
    return C - back * ((rn + off) * math.cos(phi)) + side * ((rb + off) * math.sin(phi))


def neck_n(t, phi, off):
    return (neck_pt(t, phi, off + 0.05) - neck_pt(t, phi, off)).normalized()


def build_bandana():
    """A bandana: a band round the neck at the scarf's height and a triangle hanging down the throat, with spots."""
    mb = MB()
    C, T, back, side, rn, rb = neck_frame(NECK_T0)
    gap = 0.018
    with mb.part('band'):
        n = 22
        pts = [neck_pt(NECK_T0, 2 * math.pi * k / n, gap) for k in range(n)]
        loft(mb, pts, [(0.045, 0.011)] * n, 4, 'tint_kit', 1.0, 0.8, n0=T, closed=True, profile=SQ, reg='scarf')
    with mb.part('flap'):
        DT = 0.150

        def flap(u, v, thick):
            y = (v + 1) / 2
            t = NECK_T0 - y * DT + 0.012
            half = (64 * (1 - y) + 4 * y) * D2R
            off = 0.019 + 0.010 * math.sin(math.pi * min(1.0, y * 0.9 + 0.1)) + 0.004 * y
            return neck_pt(t, u * half, off) + neck_n(t, u * half, off) * thick
        lens_slab(mb, 9, 7, lambda u, v: flap(u, v, 0.0), lambda u, v: flap(u, v, 0.009), 'tint_kit', ow=0.8, reg='scarf')
    with mb.part('spots'):
        def spot(t, phi, off):
            Cp = neck_pt(t, phi, off)
            nn = neck_n(t, phi, off)
            Tn = (neck_pt(t + 0.01, phi, off) - neck_pt(t - 0.01, phi, off)).normalized()
            spheroid(mb, Cp, nn, Tn, 0.0070, 0.023, 0.023, 3, 6, 'trim', 1.0, 0.0)
        for (u, y) in ((-0.55, 0.14), (0.55, 0.14), (0.0, 0.40), (-0.26, 0.66), (0.26, 0.66)):
            t = NECK_T0 - y * 0.115 + 0.012
            half = (64 * (1 - y) + 4 * y) * D2R
            off = 0.019 + 0.010 * math.sin(math.pi * min(1.0, y * 0.9 + 0.1)) + 0.004 * y
            spot(t, u * half * 0.8, off + 0.0105)
        for ph in (-38, 0, 38):
            spot(NECK_T0 + 0.004, ph * D2R, gap + 0.0115 + 0.004)
    return mb


def build_bowtie():
    """A bow tie on a cream collar, at the front of the neck."""
    mb = MB()
    t0 = NECK_T0 + 0.01
    C, T, back, side, rn, rb = neck_frame(t0)
    with mb.part('collar'):
        n = 20
        pts = [neck_pt(t0, 2 * math.pi * k / n, 0.012) for k in range(n)]
        loft(mb, pts, [(0.016, 0.006)] * n, 4, 'trim', 1.0, 0.8, n0=T, closed=True, profile=SQ)
    with mb.part('bow'):
        for s_ in (1, -1):
            n = 6
            pts, rad = [], []
            for k in range(n):
                f = k / (n - 1)
                pts.append(neck_pt(t0, s_ * (12 + 58 * f) * D2R, 0.044 + 0.010 * math.sin(math.pi * f)))
                rad.append((0.013 + 0.017 * math.sin(math.pi * (0.2 + 0.8 * f)) ** 0.8, 0.022 + 0.046 * f ** 1.2))
            loft(mb, pts, rad, 6, 'tint_kit', 1.0, 0.8, n0=-back, reg='scarf')
        Cn = neck_pt(t0, 0.0, 0.046)
        spheroid(mb, Cn, -back, T, 0.020, 0.034, 0.030, 3, 8, 'tint_kit', 1.0, 0.8, reg='scarf')
    with mb.part('stud'):
        Cn = neck_pt(t0, 0.0, 0.050) - back * 0.020
        spheroid(mb, Cn, -back, T, 0.006, 0.009, 0.009, 3, 6, 'brass', 1.0, 0.6, reg='brass')
    return mb


# ---------------------------------------------------------------- assemble the scene
HEAD_PIECES = ('kit_head_helmet', 'kit_head_cap', 'kit_head_crown', 'kit_head_headphones')
EYE_PIECES = ('kit_eyes_goggles', 'kit_eyes_shades')
NECK_PIECES = ('kit_neck_scarf', 'kit_neck_bandana', 'kit_neck_bowtie')
ALL_PIECES = HEAD_PIECES + EYE_PIECES + NECK_PIECES + ('kit_saddle',)
SLOT = {**{k: 'head' for k in HEAD_PIECES}, **{k: 'eyes' for k in EYE_PIECES}, **{k: 'neck' for k in NECK_PIECES}, 'kit_saddle': 'saddle'}
ANCHOR_OF = {**{k: 'anchor_head' for k in HEAD_PIECES}, **{k: 'anchor_eyes' for k in EYE_PIECES},
             **{k: 'anchor_neck' for k in NECK_PIECES}, 'kit_saddle': 'anchor_saddle'}
MBS = {}


def mesh_tris(ob):
    return sum(len(p.vertices) - 2 for p in ob.data.polygons)


def retarget_saddle():
    """The saddle's cloth becomes tint_cloth_plain, its UVs moved from the atlas rectangle to the whole cloth image."""
    ob = OB['kit_saddle']
    me = ob.data
    idx = [i for i, m in enumerate(me.materials) if m is not None and m.name == 'tint_kit']
    assert len(idx) == 1, 'saddle: expected one tint_kit slot'
    k = idx[0]
    r = uvrect('cloth')
    uvl = me.uv_layers.active.data
    n = 0
    for p in me.polygons:
        if p.material_index == k:
            for li in range(p.loop_start, p.loop_start + p.loop_total):
                u, v = uvl[li].uv
                uvl[li].uv = ((u - r[0]) / (r[2] - r[0]), (v - r[1]) / (r[3] - r[1]))
            n += 1
    me.materials[k] = MATS['tint_cloth_plain']
    log('saddle: %d cloth polygons moved to tint_cloth_plain' % n)
    return k


# ---------------------------------------------------------------- v2 refits: goggles, scarf, saddle girth
def rotz(v, a):
    c, s = math.cos(a), math.sin(a)
    return Vector((v.x * c - v.y * s, v.x * s + v.y * c, v.z))


def build_goggles_v2(daz=5.0, push=0.055, lift=0.45, off=0.014, lexp=1.2):
    """Round 3's goggles refitted: cups turned 5 degrees out and stood 5.5 cm further out along their axes (clear of the
    beak, the head and the eye bulges), strap ends rising from the head to the cups' rims, strap rear lifted over the neck."""
    mb = MB()
    H_ = P(*R['HEAD_C'])
    ds = {}
    with mb.part('cups+lenses'):
        for side in (1, -1):
            d = rotz(R['eye_dir'](side), side * daz * D2R)
            ds[side] = d
            prof = [(r * HK, z * HK + push) for r, z in
                    ((0.104, 0.205), (0.130, 0.205), (0.137, 0.255), (0.133, 0.272), (0.115, 0.276), (0.104, 0.264))]
            revolve(mb, H_, d, prof, 18, 'brass', 1.0, 0.8, reg='brass')
            spheroid(mb, H_ + d * (0.264 * HK + push), d, UP, 0.010 * HS, 0.108 * HK, 0.108 * HK, 4, 18, 'lens', 1.0, 0.0, reg='lens')
    with mb.part('strap'):
        dl, dr = ds[1], ds[-1]
        n_ = dl.cross(dr).normalized()
        e1 = (dl + dr).normalized()
        e2 = n_.cross(e1).normalized()
        al = math.acos(max(-1.0, min(1.0, dl.dot(e1))))
        sgn = 1.0 if dl.dot(e2) > 0 else -1.0       # which side of e1 the left cup lies on
        sq = lambda th: (math.copysign(abs(math.cos(th)) ** 0.5, math.cos(th)),
                         math.copysign(abs(math.sin(th)) ** 0.5, math.sin(th)))
        zb = 0.205 * HK + push + 0.018                 # just inside the cup ring's base
        rm = 0.118 * HK
        tperp = -e1 * math.sin(al) + e2 * (sgn * math.cos(al))     # in the strap plane, perpendicular to the left cup's axis
        # polar angle in the strap plane of the ring-base point on the rear side / the inner side of the left cup
        def polar(p):
            q = p - H_
            return math.atan2(q.dot(e2) * sgn, q.dot(e1)), q.length
        th_rear, r_rear = polar(H_ + dl * zb + tperp * rm)
        th_in, r_in = polar(H_ + dl * zb - tperp * rm)

        def surf(th, ramp_a, ramp_b, lft):
            e = e1 * math.cos(th) + e2 * (math.sin(th) * sgn)
            e = (e + UP * lft).normalized()
            return H_ + e * (head_r_along(e) + off + ramp_a)

        def arc_back(n, hh):
            t0, t1 = th_rear, 2 * math.pi - th_rear
            pts = []
            lift_r = r_rear - (head_r_along((e1 * math.cos(t0) + e2 * (math.sin(t0) * sgn))) + off)
            dlt = 0.5
            for k in range(n):
                th = t0 + (t1 - t0) * k / (n - 1)
                u = min(th - t0, t1 - th) / dlt
                u = min(max(u, 0.0), 1.0)
                ramp = lift_r * 0.5 * (1 + math.cos(math.pi * u))
                w = (th - t0) / (t1 - t0)
                lft = lift * math.sin(math.pi * w) ** lexp
                pts.append(surf(th, ramp, 0, lft))
            loft(mb, pts, [(hh, 0.011)] * n, 4, 'strap', 1.0, 0.6, n0=n_, profile=sq, reg='strap')

        def arc_bridge(n, hh):
            t0, t1 = -th_in, th_in
            pts = []
            lift_r = r_in - (head_r_along(e1 * math.cos(th_in) + e2 * (math.sin(th_in) * sgn)) + off)
            dlt = 0.30
            for k in range(n):
                th = t0 + (t1 - t0) * k / (n - 1)
                u = min(th - t0, t1 - th) / dlt
                u = min(max(u, 0.0), 1.0)
                ramp = lift_r * 0.5 * (1 + math.cos(math.pi * u))
                pts.append(surf(th, ramp, 0, 0.0))
            loft(mb, pts, [(hh, 0.011)] * n, 4, 'strap', 1.0, 0.6, n0=n_, profile=sq, reg='strap')
        arc_back(22, 0.034)
        arc_bridge(6, 0.018)
    return mb


# the saddle: round 3's build_saddle with a girth that runs forward under the belly and a cloth 8 mm higher.
# Defined inside round 3's namespace (R) because it uses that script's body_point, lens_slab and constants.
SAD_SRC = '''
def build_saddle_v2(girth_u=0.10, girth_off=0.010, girth_lift=0.016, cloth_extra=0.0, girth_fn=None,
                    u_lo=None, z_hi=1.45, z_lo=1.15, off_low=None, bump=(0.0, 0.0)):
    mb = MB()

    def cloth_pt(x, y, extra):
        u, phi = CLOTH_U0 + CLOTH_HL * x, (CLOTH_PHI + math.radians(16) * (1 - x * x)) * y
        p0 = body_point(u, phi, 0.0)
        wp = wing_protrusion(u, p0.z)
        return body_point(u, phi, 0.004 + wp + extra + cloth_extra)
    with mb.part('cloth'):
        lens_slab(mb, 9, 15, lambda x, y: cloth_pt(x, y, 0.0), lambda x, y: cloth_pt(x, y, 0.016),
                  'tint_kit', ow=0.7, reg='cloth')

    def seat_bottom(x, y):
        X, Y = x * math.sqrt(1 - 0.35 * y * y), y * math.sqrt(1 - 0.35 * x * x)
        u, w = SEAT_U0 + SEAT_L * X, SEAT_W * Y
        top = body_top_v(u, w)
        if top is None:
            top = body_sec(u)[0]
        return P(u, top + 0.020 - 0.004, w)

    def seat_thick(x, y):
        e = max(0.0, 1 - max(abs(x), abs(y)) ** 5) ** 0.35
        cantle = 0.13 * max(0.0, (-x - 0.45) / 0.55) ** 1.6
        pommel = 0.06 * max(0.0, (x - 0.55) / 0.45) ** 1.5
        return (0.032 + cantle + pommel) * e

    with mb.part('seat'):
        lens_slab(mb, 11, 8, seat_bottom, lambda x, y: seat_bottom(x, y) + UP * seat_thick(x, y),
                  'leather', ow=0.8, reg='leather')
    seat_top = seat_bottom(0, 0) + UP * seat_thick(0, 0)

    with mb.part('girth'):
        n = 24
        if u_lo is not None:
            pts = []
            for k in range(n):
                phi = 2 * math.pi * k / n
                lift = girth_lift * (math.cos(phi) > 0.2)
                z = body_point(girth_u, phi, 0.0).z
                t = min(1.0, max(0.0, (z_hi - z) / (z_hi - z_lo)))
                t = t * t * (3 - 2 * t)
                u = girth_u + (u_lo - girth_u) * t
                dphi = min(abs(phi - math.radians(118)), abs(phi - math.radians(242)))
                bmp = bump[0] * (0.5 + 0.5 * math.cos(math.pi * min(1.0, dphi / math.radians(bump[1])))) if bump[1] > 0 and dphi < math.radians(bump[1]) else 0.0
                pts.append(body_point(u, phi, girth_off + (off_low - girth_off) * t + lift + bmp))
        elif girth_fn is None:
            pts = [body_point(girth_u, 2 * math.pi * k / n, girth_off + girth_lift * (math.cos(2 * math.pi * k / n) > 0.2))
                   for k in range(n)]
        else:
            pts = girth_fn(n)
        loft(mb, pts, [(0.042, 0.007)] * n, 4, 'strap', 1.0, 0.6, n0=FWD, closed=True, reg='strap')
    return mb, seat_top
'''
exec(SAD_SRC, R)


SADDLE_V2 = dict(u_lo=0.32, girth_off=0.016, off_low=0.016, cloth_extra=0.008, bump=(0.02, 40))


# the scarf: lift each skinned vertex to clear the bird in every frame
SOLVE_PARTS = ('body', 'neck', 'wings', 'wing ink', 'feather cards', 'legs', 'head')

def solver_frames(stride_idle=4, stride_jump=2):
    out = [('rest', None, 0)]
    out += [('Run', bpy.data.actions['Run'], f) for f in range(CLIPS['Run'])]
    out += [('Idle', bpy.data.actions['Idle'], f) for f in range(0, CLIPS['Idle'], stride_idle)]
    out += [('Jump', bpy.data.actions['Jump'], f) for f in range(0, CLIPS['Jump'] + 1, stride_jump)]
    return out

def skin_mats():
    """Per vertex-group (bone) skinning matrix in world space at the current frame."""
    aw = arm_ob.matrix_world
    mats = {}
    for pb in arm_ob.pose.bones:
        mats[pb.name] = aw @ pb.matrix @ pb.bone.matrix_local.inverted() @ aw.inverted()
    return mats

def vertex_skin(ob):
    names = [vg.name for vg in ob.vertex_groups]
    return [[(names[g.group], g.weight) for g in v.groups if names[g.group] in arm_ob.pose.bones] for v in ob.data.vertices]

def solve_pass(pk, frames, margin=0.004, verbose=True):
    """Per vertex: the worst push (metres, rest-space direction) needed to leave every bird part in every frame."""
    ob = OB[pk]
    n = len(ob.data.vertices)
    skin = vertex_skin(ob)
    bp = {k: v for k, v in part_polys(bird, BIRD_MB.franges).items() if k in SOLVE_PARTS}
    best = np.zeros(n)
    bdir = np.zeros((n, 3))
    worst_frame = {}
    for jn, act, f in frames:
        set_action(act)
        SC.frame_set(f)
        cb = eval_co(bird)
        cs = eval_co(ob)
        lo, hi = cs.min(0) - 0.08, cs.max(0) + 0.08
        shells = {}
        for bn, polys in bp.items():
            ids = np.unique(np.concatenate([np.array(p) for p in polys]))
            pts = cb[ids]
            if np.any(pts.max(0) < lo) or np.any(pts.min(0) > hi):
                continue
            shells[bn] = Shell(cb, polys)
        if not shells:
            continue
        mats = skin_mats()
        for i in range(n):
            v = Vector(cs[i])
            bd, bv = 0.0, None
            for bn, sh in shells.items():
                if np.any(v < sh.lo - 0.01) or np.any(v > sh.hi + 0.01):
                    continue
                loc, nrm, idx, d = sh.bvh.find_nearest(v, 0.2)
                if loc is None:
                    continue
                if inside(sh.bvh, v):
                    if d > bd:
                        bd, bv = d, (loc - v)
                elif d < margin * 0.5 and False:
                    pass
            if bv is None or bd <= 0:
                continue
            dirw = bv.normalized()
            M = Matrix.Identity(3) * 0.0
            for b, w in skin[i]:
                m3 = mats[b].to_3x3()
                M = M + m3 * w
            try:
                dr = M.inverted() @ (dirw * (bd + margin))
            except ValueError:
                dr = dirw * (bd + margin)
            L = dr.length
            if L > best[i]:
                best[i] = L
                bdir[i] = np.array(dr / L)
                worst_frame[i] = (jn, f, round(bd * 1000, 1))
    set_action(None)
    to_rest()
    return best, bdir, worst_frame

def mesh_adj(ob):
    n = len(ob.data.vertices)
    adj = [set() for _ in range(n)]
    for e in ob.data.edges:
        a, b = e.vertices
        adj[a].add(b); adj[b].add(a)
    return [sorted(s) for s in adj]

def smooth_field(best, bdir, adj, dil=2, blur=2):
    s = best.copy()
    d = bdir * best[:, None]
    for _ in range(dil):
        s2, d2 = s.copy(), d.copy()
        for i, nb in enumerate(adj):
            for j in nb:
                if s[j] > s2[i]:
                    s2[i], d2[i] = s[j], d[j]
        s, d = s2, d2
    for _ in range(blur):
        s2, d2 = s.copy(), d.copy()
        for i, nb in enumerate(adj):
            if nb:
                s2[i] = 0.5 * s[i] + 0.5 * np.mean(s[nb])
                d2[i] = 0.5 * d[i] + 0.5 * np.mean(d[nb], axis=0)
        s, d = s2, d2
    # d holds magnitude-weighted directions: renormalise to the smoothed magnitude
    nrm = np.linalg.norm(d, axis=1)
    dirs = np.where(nrm[:, None] > 1e-9, d / np.maximum(nrm[:, None], 1e-9), 0.0)
    return s, dirs

def fit_skinned(pk, iters=3, margin=0.004, frames=None, log_=print):
    ob = OB[pk]
    me = ob.data
    adj = mesh_adj(ob)
    frames = frames or solver_frames()
    total = np.zeros((len(me.vertices), 3))
    for it in range(iters):
        best, bdir, wf = solve_pass(pk, frames, margin)
        hit = int((best > 0).sum())
        log_('%s fit pass %d: %d vertices need lifting, max %.1f mm' % (pk, it + 1, hit, best.max() * 1000))
        if hit == 0:
            break
        s, dirs = smooth_field(best, bdir, adj)
        mw = ob.matrix_world
        # rest displacement is in world axes (the skin matrices are world to world); the object sits at the origin
        for i, v in enumerate(me.vertices):
            v.co = v.co + Vector(dirs[i] * s[i])
            total[i] += dirs[i] * s[i]
        me.update()
        bpy.context.view_layer.update()
    return total


def replace_coords(pk, mb, anchor, old_mb, uv=False):
    """Give a rigid piece the vertices of `mb` (same topology as `old_mb`, which must match the mesh now)."""
    ob = OB[pk]
    me = ob.data
    org = ANCH[anchor]
    assert len(me.vertices) == len(mb.v) == len(old_mb.v) and mb.f == old_mb.f and mb.fm == old_mb.fm, pk + ': topology changed'
    err = max((Vector(me.vertices[i].co) - (old_mb.v[i] - org)).length for i in range(len(mb.v)))
    assert err < 1e-4, '%s: mesh is not the v1 geometry (%.6f)' % (pk, err)
    for i, v in enumerate(mb.v):
        me.vertices[i].co = v - org
    if uv:
        uvl = me.uv_layers.active.data
        for p in me.polygons:
            for k, li in enumerate(range(p.loop_start, p.loop_start + p.loop_total)):
                uvl[li].uv = mb.fuv[p.index][k]
    me.update()
    bpy.context.view_layer.update()


UPSHIFT = float(ARGS[ARGS.index('--upshift') + 1]) if '--upshift' in ARGS else 0.01


GOG_PARAMS = eval(ARGS[ARGS.index('--gog') + 1]) if '--gog' in ARGS else {}


def refit_kit():
    """goggles, saddle girth and scarf as v2. Returns the three new mesh builders; the objects hold the new vertices."""
    old_gog, old_sad = MBS['kit_eyes_goggles'], MBS['kit_saddle']
    new_gog = build_goggles_v2(**GOG_PARAMS)
    replace_coords('kit_eyes_goggles', new_gog, 'anchor_eyes', old_gog, uv=True)
    new_sad = R['build_saddle_v2'](**SADDLE_V2)[0]
    replace_coords('kit_saddle', new_sad, 'anchor_saddle', old_sad)
    lift = fit_skinned('kit_neck_scarf', iters=3, margin=0.008, log_=log)
    log('scarf lifted: %d of %d vertices, up to %.1f mm' % ((np.linalg.norm(lift, axis=1) > 0).sum(), len(lift), np.linalg.norm(lift, axis=1).max() * 1000))
    new_gog.parts, new_gog.franges = old_gog.parts, old_gog.franges
    return new_gog, new_sad


def assemble():
    extend_kit_atlas()
    make_cloth_images()
    make_new_materials()
    R['material_mode']('toon')
    retarget_saddle()
    R['MB_SADDLE'] = R['build_saddle']()[0]
    MBS['kit_saddle'] = R['MB_SADDLE']
    MBS['kit_eyes_goggles'] = R['build_goggles']()
    MBS['kit_neck_scarf'] = R['build_scarf']()[0]
    gog = OB['kit_eyes_goggles']
    shades_mb = build_shades()
    # the helmet and the crown stay fitted to round 3's goggle cups (unchanged, and clear of the v2 cups). The cap's brim
    # reaches over the cups, so its rim is fitted to the v1 cups and the v2 cups: the higher of the two.
    obst = [gog.matrix_world @ v.co for v in gog.data.vertices] + list(shades_mb.v)
    OBST_V1 = list(obst)
    if not V1:
        refit_kit()
        obst_cap = obst + [gog.matrix_world @ v.co + UP * UPSHIFT for v in gog.data.vertices]
    else:
        obst_cap = obst
    helmet_mb, rim_h = build_helmet(obst)
    cap_mb, rim_c = build_cap(obst_cap)
    crown_mb, rim_k = build_crown(obst)
    MBS.update({'kit_eyes_shades': shades_mb, 'kit_head_helmet': helmet_mb, 'kit_head_cap': cap_mb,
                'kit_head_crown': crown_mb, 'kit_head_headphones': build_headphones(),
                'kit_neck_bandana': build_bandana(), 'kit_neck_bowtie': build_bowtie()})
    if not V1:
        for nm_, (mb_new, mb_old) in {'helmet': (helmet_mb, build_helmet(OBST_V1)[0]), 'cap': (cap_mb, build_cap(OBST_V1)[0]), 'crown': (crown_mb, build_crown(OBST_V1)[0])}.items():
            dd = [(a - b).length for a, b in zip(mb_new.v, mb_old.v)]
            log('head piece %s vs its v1 fit: %d of %d vertices moved, max %.1f mm' % (nm_, sum(x > 1e-6 for x in dd), len(dd), max(dd) * 1000))
    for name in ('kit_eyes_shades',) + HEAD_PIECES[:] + ('kit_neck_bandana', 'kit_neck_bowtie'):
        a = ANCHOR_OF[name]
        ob = R['make_obj'](name, MBS[name], parent=anchors[a], origin=ANCH[a])
        ob.visible_shadow = False
    R['OUTLINED'][:] = [o for o in OB if o.type == 'MESH' and 'outline' in o.modifiers]
    bpy.context.view_layer.update()
    tri = {k: mesh_tris(OB[k]) for k in ALL_PIECES}
    for k, v in tri.items():
        log('%-22s %4d tris   %s' % (k, v, MBS[k].parts))
    return tri


# ---------------------------------------------------------------- preview renders
def show(names):
    for k in ALL_PIECES:
        OB[k].hide_render = OB[k].hide_viewport = k not in names


def snap(path, target, yaw, elev, dist, lens=50, res=512):
    R['aim'](cam, sun, target, yaw, elev, dist, lens=lens)
    R['render'](path, res, res)


VIEWS = {
    'head': dict(target=H + Vector((0, -0.05, 0.02)), yaw=128, elev=14, dist=1.9, lens=50),
    'headtop': dict(target=H + Vector((0, 0, 0.08)), yaw=150, elev=30, dist=1.9, lens=50),
    'headside': dict(target=H + Vector((0, -0.05, 0.02)), yaw=0, elev=6, dist=1.9, lens=50),
    'headback': dict(target=H + Vector((0, 0, 0.02)), yaw=235, elev=14, dist=1.9, lens=50),
    'neck': dict(target=P(*neck_at(0.30)) + Vector((0, 0, 0.02)), yaw=105, elev=10, dist=1.2, lens=50),
    'neckside': dict(target=P(*neck_at(0.30)) + Vector((0, 0, 0.02)), yaw=0, elev=6, dist=1.6, lens=50),
}


def preview(items):
    """items: list of (path, [pieces], view)."""
    os.makedirs(TILES, exist_ok=True)
    R['outlines'](True)
    for path, names, view in items:
        show(names)
        snap(path, res=512, **VIEWS[view])


if __name__ == '__main__' or True:
    pass


# ---------------------------------------------------------------- clash check
DBG = '--dbg' in ARGS
DBG_MIN = float(ARGS[ARGS.index('--dbgmin') + 1]) if '--dbgmin' in ARGS else 0.05


RAYS = [Vector(v).normalized() for v in ((0.267, 0.534, 0.802), (-0.61, 0.37, -0.70), (0.12, -0.83, 0.54))]


def inside(bvh, v):
    """Ray parity against one closed shell, in agreement along three directions (a ray along an edge can miscount)."""
    votes = 0
    for ray in RAYS:
        n, o = 0, Vector(v)
        for _ in range(32):
            loc, nrm, idx, d = bvh.ray_cast(o, ray)
            if loc is None:
                break
            n += 1
            o = loc + ray * 1e-5
        votes += n % 2
    return votes == len(RAYS)


def eval_co(ob):
    dg = bpy.context.evaluated_depsgraph_get()
    e = ob.evaluated_get(dg)
    m = e.to_mesh()
    n = len(m.vertices)
    co = np.empty(n * 3, np.float32)
    m.vertices.foreach_get('co', co)
    e.to_mesh_clear()
    mw = np.array(e.matrix_world)
    return co.reshape(n, 3).astype(np.float64) @ mw[:3, :3].T + mw[:3, 3]


class Shell:
    """One part of a piece (or of the bird) at one frame: a BVH, a box and sample points (vertices and face centres)."""
    def __init__(self, co, polys):
        self.bvh = BVHTree.FromPolygons(co.tolist(), polys)
        ids = np.unique(np.concatenate([np.array(p) for p in polys]))
        pc = np.array([co[list(p)].mean(0) for p in polys])
        self.pts = np.vstack([co[ids], pc])
        self.lo, self.hi = co[ids].min(0), co[ids].max(0)


def pair_depth(A, B, pad=0.004):
    """(crossing triangle pairs, deepest point of either shell inside the other, in metres)."""
    if np.any(A.lo > B.hi + pad) or np.any(B.lo > A.hi + pad):
        return 0, 0.0
    n = len(A.bvh.overlap(B.bvh))
    dmax = 0.0
    for X, Y in ((A, B), (B, A)):
        m = np.all((X.pts > Y.lo - pad) & (X.pts < Y.hi + pad), axis=1)
        for v in X.pts[m]:
            vv = Vector(v)
            loc, nrm, idx, d = Y.bvh.find_nearest(vv, 0.3)
            if loc is not None and d > dmax and inside(Y.bvh, vv):
                dmax = d
                if d > DBG_MIN and DBG:
                    print('DBG deep', 'A->B' if X is A else 'B->A', np.round(v, 3), 'depth', round(d, 3), 'nearest', loc, 'Y box', np.round(Y.lo, 3), np.round(Y.hi, 3))
    return n, dmax


def part_polys(ob, franges):
    me = ob.data
    out = {}
    for name, rngs in franges.items():
        out[name] = [tuple(me.polygons[i].vertices) for a, b in rngs for i in range(a, b)]
    return out




def combos():
    """Pairs of pieces a player could wear together: one head, one eye, one neck piece, plus the saddle."""
    pairs = []
    for a in HEAD_PIECES + EYE_PIECES + NECK_PIECES:
        for b in HEAD_PIECES + EYE_PIECES + NECK_PIECES + ('kit_saddle',):
            if a < b and (SLOT[a] != SLOT[b]):
                pairs.append((a, b))
    for a in HEAD_PIECES + EYE_PIECES + NECK_PIECES:
        pairs.append((a, 'kit_saddle')) if (a, 'kit_saddle') not in pairs and ('kit_saddle', a) not in pairs else None
    return sorted(set(tuple(sorted(p)) for p in pairs))


def clash_check(tri, quick=False, offset=None, label=''):
    """Every piece against every bird part, and every wearable pair of pieces, at the rest pose and every frame of
    Run, Idle and Jump. offset = {piece: Vector} moves a piece in its anchor's frame (positive control only)."""
    R['outlines'](False)
    show(ALL_PIECES)
    shifted = {}
    if offset:
        for k, v in offset.items():
            shifted[k] = OB[k].location.copy()
            OB[k].location = v
    bird_parts = part_polys(bird, BIRD_MB.franges)
    piece_parts = {k: part_polys(OB[k], MBS[k].franges) for k in ALL_PIECES}
    pairs = combos()
    acts = {n: bpy.data.actions[n] for n in CLIPS}
    jobs = [('rest', None, [0])] + [(n, acts[n], list(range(CLIPS[n] + (1 if n == 'Jump' else 0)))) for n in (['Run'] if quick else CLIPS)]
    if argval('--only'):
        n_, f_ = argval('--only').split(':')
        jobs = [(n_, acts[n_], [int(x) for x in f_.split(',')])]
    res_bird = {k: dict(depth=0.0, cross=0, at=None, rd=0.0, rc=0, rat=None) for k in ALL_PIECES}
    res_pair = {p: dict(depth=0.0, cross=0, at=None, rd=0.0, rc=0, rat=None) for p in pairs}
    t0 = time.time()
    nframes = 0
    for jname, act, frames_ in jobs:
        set_action(act)
        for f in frames_:
            SC.frame_set(f)
            nframes += 1
            cb = eval_co(bird)
            B = {p: Shell(cb, polys) for p, polys in bird_parts.items()}
            Pc = {}
            for k in ALL_PIECES:
                co = eval_co(OB[k])
                Pc[k] = {p: Shell(co, polys) for p, polys in piece_parts[k].items()}
            for k in ALL_PIECES:
                for pn, sh in Pc[k].items():
                    for bn, bs in B.items():
                        n, d = pair_depth(sh, bs)
                        r = res_bird[k]
                        if jname == 'rest':
                            if d >= r['rd'] and (d > 0 or n > r['rc']):
                                r['rat'] = '%s / bird %s' % (pn, bn)
                            r['rd'], r['rc'] = max(r['rd'], d), max(r['rc'], n)
                        r['cross'] = max(r['cross'], n)
                        if d > r['depth'] or (n and r['at'] is None):
                            r['depth'] = max(r['depth'], d)
                            r['at'] = '%s %d: %s / bird %s (%d crossings)' % (jname, f, pn, bn, n)
            for (a, b_) in pairs:
                r = res_pair[(a, b_)]
                for pa, sa in Pc[a].items():
                    for pb, sb in Pc[b_].items():
                        n, d = pair_depth(sa, sb)
                        if jname == 'rest':
                            if d >= r['rd'] and (d > 0 or n > r['rc']):
                                r['rat'] = '%s / %s' % (pa, pb)
                            r['rd'], r['rc'] = max(r['rd'], d), max(r['rc'], n)
                        r['cross'] = max(r['cross'], n)
                        if d > r['depth'] or (n and r['at'] is None):
                            r['depth'] = max(r['depth'], d)
                            r['at'] = '%s %d: %s / %s' % (jname, f, pa, pb)
    set_action(None)
    to_rest()
    for k, v in shifted.items():
        OB[k].location = v
    log('clash check %s: %d frames in %.0f s' % (label, nframes, time.time() - t0))
    out = {'frames': nframes,
           'vs_bird': {k: dict(max_depth_mm=round(v['depth'] * 1000, 2), max_crossings=v['cross'], rest_depth_mm=round(v['rd'] * 1000, 2), rest_crossings=v['rc'], rest_worst=v['rat'], worst=v['at']) for k, v in res_bird.items()},
           'vs_piece': {'%s + %s' % p: dict(max_depth_mm=round(v['depth'] * 1000, 2), max_crossings=v['cross'], rest_depth_mm=round(v['rd'] * 1000, 2), rest_crossings=v['rc'], rest_worst=v['rat'], worst=v['at'])
                        for p, v in res_pair.items()}}
    return out


def rest_gaps():
    """Closest approach (mm) of each piece's vertices to the bird's surface at rest (not a penetration test)."""
    to_rest()
    cb = eval_co(bird)
    bvh = BVHTree.FromPolygons(cb.tolist(), [tuple(p.vertices) for p in bird.data.polygons])
    out = {}
    for k in ALL_PIECES:
        co = eval_co(OB[k])
        out[k] = round(min(bvh.find_nearest(Vector(v), 1.0)[3] or 1.0 for v in co) * 1000, 1)
    return out


# ---------------------------------------------------------------- GLB: export, splice in the other cloth patterns, check
def read_glb(path):
    data = open(path, 'rb').read()
    assert struct.unpack('<I', data[:4])[0] == 0x46546C67, 'not a GLB'
    jl, _ = struct.unpack('<II', data[12:20])
    js = json.loads(data[20:20 + jl])
    off = 20 + jl
    bl, bt = struct.unpack('<II', data[off:off + 8])
    assert bt == 0x004E4942
    return js, bytearray(data[off + 8:off + 8 + bl])


def write_glb(path, js, binb):
    while len(binb) % 4:
        binb.append(0)
    js['buffers'][0]['byteLength'] = len(binb)
    jb = json.dumps(js, separators=(',', ':')).encode()
    jb += b' ' * ((4 - len(jb) % 4) % 4)
    total = 12 + 8 + len(jb) + 8 + len(binb)
    with open(path, 'wb') as f:
        f.write(struct.pack('<III', 0x46546C67, 2, total))
        f.write(struct.pack('<II', len(jb), 0x4E4F534A) + jb)
        f.write(struct.pack('<II', len(binb), 0x004E4942) + bytes(binb))


def export_glb():
    set_action(None)
    to_rest()
    show(ALL_PIECES)
    R['material_mode']('export')
    for o in bpy.context.selected_objects:
        o.select_set(False)
    for o in [OB['nostrich'], arm_ob] + list(anchors.values()) + [OB[k] for k in ALL_PIECES]:
        o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=GLB, export_format='GLB', use_selection=True, export_apply=False,
                              export_vertex_color='ACTIVE', export_yup=True, export_extras=True, export_materials='EXPORT',
                              export_image_format='AUTO', export_skins=True, export_animations=False,
                              export_def_bones=False, export_reset_pose_bones=True, export_influence_nb=4)
    R['material_mode']('toon')
    # the other three cloth patterns have no face using them, so the exporter drops them: add their materials,
    # textures and images to the file as copies of tint_cloth_plain's
    js, binb = read_glb(GLB)
    mats = js['materials']
    names = [m['name'] for m in mats]
    base = mats[names.index('tint_cloth_plain')]
    for kind in CLOTH_PATTERNS:
        if 'tint_cloth_' + kind in names:
            continue
        png = open(os.path.join(HERE, 'cloth_%s.png' % kind), 'rb').read()
        while len(binb) % 4:
            binb.append(0)
        bv = {'buffer': 0, 'byteOffset': len(binb), 'byteLength': len(png)}
        binb.extend(png)
        js['bufferViews'].append(bv)
        js['images'].append({'name': 'cloth_' + kind, 'mimeType': 'image/png', 'bufferView': len(js['bufferViews']) - 1})
        tex0 = js['textures'][base['pbrMetallicRoughness']['baseColorTexture']['index']]
        js['textures'].append({k: v for k, v in tex0.items() if k != 'source'} | {'source': len(js['images']) - 1})
        m = json.loads(json.dumps(base))
        m['name'] = 'tint_cloth_' + kind
        m['pbrMetallicRoughness']['baseColorTexture']['index'] = len(js['textures']) - 1
        mats.append(m)
    write_glb(GLB, js, binb)
    return check_kit_glb(tri_hint=None)


def check_kit_glb(tri_hint=None):
    js, binb = read_glb(GLB)
    nodes = js['nodes']
    byname = {n.get('name'): (i, n) for i, n in enumerate(nodes)}
    parent = {}
    for i, n in enumerate(nodes):
        for c in n.get('children', []):
            parent[c] = i
    need = list(ALL_PIECES)
    for k in need:
        assert k in byname, 'GLB lacks node ' + k
    rep = {'nodes': {}, 'materials': [m['name'] for m in js['materials']], 'images': [im.get('name') for im in js['images']]}
    acc = js['accessors']
    for k in need:
        i, n = byname[k]
        assert 'mesh' in n
        mesh = js['meshes'][n['mesh']]
        tris = sum(acc[p['indices']]['count'] // 3 for p in mesh['primitives'])
        pm = [js['materials'][p['material']]['name'] for p in mesh['primitives']]
        skinned = 'skin' in n
        rep['nodes'][k] = {'tris': tris, 'materials': pm, 'skinned': skinned,
                           'parent': nodes[parent[i]].get('name') if i in parent else None,
                           'transform': {kk: n[kk] for kk in ('translation', 'rotation', 'scale', 'matrix') if kk in n}}
        assert tris <= TRI_BUDGET, '%s has %d triangles' % (k, tris)
        assert k == 'kit_eyes_goggles' or any(m.startswith('tint_') for m in pm), k + ' has no tint_ material'   # the approved goggles are all fixed colour
        if not skinned:
            assert nodes[parent[i]].get('name') == ANCHOR_OF[k], '%s is not on %s' % (k, ANCHOR_OF[k])
            tr = rep['nodes'][k]['transform']
            assert not tr or (all(abs(x) < 1e-6 for x in tr.get('translation', [0, 0, 0])) and
                              all(abs(a - b) < 1e-6 for a, b in zip(tr.get('rotation', [0, 0, 0, 1]), [0, 0, 0, 1])) and
                              all(abs(x - 1) < 1e-6 for x in tr.get('scale', [1, 1, 1]))), k + ' has a local transform'
    for kind in CLOTH_PATTERNS:
        assert 'tint_cloth_' + kind in rep['materials'], 'no material for ' + kind
        assert 'cloth_' + kind in rep['images'], 'no image for ' + kind
    for n in ('anchor_head', 'anchor_eyes', 'anchor_neck', 'anchor_saddle'):
        assert n in byname
    # skinned pieces: joint names a subset of the bird's rig
    rig_bones = set(b.name for b in arm_ob.data.bones)
    for sk in js['skins']:
        jn = [nodes[j]['name'] for j in sk['joints']]
        assert set(jn) <= rig_bones, 'unknown joints: %s' % (set(jn) - rig_bones)
        rep['skin_joints'] = len(jn)
    assert 'outline' not in rep['materials']
    rep['bytes'] = os.path.getsize(GLB)
    return rep


# ---------------------------------------------------------------- review images
BIRD_HEX = {'Purple': '#8e4dc4', 'Teal': '#1fa39a', 'Red': '#e04848', 'Blue': '#3d7be0', 'Green': '#5bb04a', 'Pink': '#ec6fb0'}


def set_kit_colour(hexcol):
    for m in TINT_MATS:
        R['set_tint'](m, hexlin(hexcol))


def set_bird_colour(hexcol):
    R['set_tint']('tint_feather', R['feather_factor'](hexcol))


def make_label(text, lens):
    """Text in the corner of the frame: a flat dark font object one metre in front of the camera."""
    depth = 1.0
    half = depth * 18.0 / lens                      # half the view height at that depth (36 mm sensor)
    cu = bpy.data.curves.new('label', 'FONT')
    cu.body = text
    cu.align_x = 'LEFT'
    cu.size = half * 0.085
    ob = bpy.data.objects.new('label', cu)
    SC.collection.objects.link(ob)
    ob.data.materials.append(MATS['label'])
    ob.parent = cam
    ob.location = (-half * 0.92, -half * 0.90, -depth)
    ob.visible_shadow = False
    return ob


def render_tile(path, names, view, res, text=None, kit_hex=None, bird_hex=None, pose=None):
    show(names)
    if kit_hex:
        set_kit_colour(kit_hex)
    if bird_hex:
        set_bird_colour(bird_hex)
    if pose:
        set_action(bpy.data.actions[pose[0]])
        SC.frame_set(pose[1])
    else:
        set_action(None)
        to_rest()
    v = dict(view)
    if callable(v['target']):
        v['target'] = v['target']()
    lb = None
    R['aim'](cam, sun, v['target'], v['yaw'], v['elev'], v['dist'], lens=v.get('lens', 50))
    if text:
        lb = make_label(text, v.get('lens', 50))
    R['render'](path, res, res)
    if lb:
        bpy.data.objects.remove(lb)
    return path


def world_of(name):
    return lambda: anchors[name].matrix_world.translation.copy()


def sheets(tri):
    os.makedirs(TILES, exist_ok=True)
    R['outlines'](True)
    out = []
    # 1. kit_sheet: every piece on the bird, one per cell
    cells = []
    head_view = dict(target=H + Vector((0, -0.05, 0.02)), yaw=128, elev=14, dist=1.9, lens=50)
    neck_view = dict(target=P(*neck_at(0.30)) + Vector((0, 0, 0.02)), yaw=105, elev=10, dist=1.9, lens=50)
    sad_view = dict(target=ANCH['anchor_saddle'] + Vector((0, 0.0, -0.05)), yaw=150, elev=22, dist=3.6, lens=50)
    spec = [('kit_head_helmet', head_view), ('kit_head_cap', head_view), ('kit_head_crown', head_view),
            ('kit_head_headphones', head_view), ('kit_eyes_goggles', head_view), ('kit_eyes_shades', head_view),
            ('kit_neck_scarf', neck_view), ('kit_neck_bandana', neck_view), ('kit_neck_bowtie', neck_view),
            ('kit_saddle', sad_view)]
    set_kit_colour(KIT_COLOUR)
    set_bird_colour(R['BIRD_COLOUR'])
    for k, v in spec:
        p = os.path.join(TILES, 'ks_%s.png' % k)
        render_tile(p, [k], v, 420, text=k[4:].replace('_', ' '))
        cells.append(p)
    R['save_png'](R['grid'](cells, 5, gap=6), os.path.join(HERE, 'kit_sheet.png'))
    out.append('kit_sheet.png')
    for p in cells:
        os.remove(p)

    # 2. cloth_sheet: the four patterns on the saddle
    k = [i for i, m in enumerate(OB['kit_saddle'].data.materials) if m is not None and m.name.startswith('tint_cloth_')][0]
    cells = []
    cl_view = dict(target=ANCH['anchor_saddle'] + Vector((0, 0.0, -0.10)), yaw=165, elev=26, dist=2.6, lens=50)
    for kind in CLOTH_PATTERNS:
        OB['kit_saddle'].data.materials[k] = MATS['tint_cloth_' + kind]
        p = os.path.join(TILES, 'cl_%s.png' % kind)
        render_tile(p, ['kit_saddle'], cl_view, 500, text='cloth_' + kind)
        cells.append(p)
    OB['kit_saddle'].data.materials[k] = MATS['tint_cloth_plain']
    R['save_png'](R['grid'](cells, 4, gap=6), os.path.join(HERE, 'cloth_sheet.png'))
    out.append('cloth_sheet.png')
    for p in cells:
        os.remove(p)

    # 3. combos: six plausible full outfits, each bird a different colour
    combos_ = [('Purple', '#f08a24', 'plain', ('kit_head_helmet', 'kit_eyes_goggles', 'kit_neck_scarf')),
               ('Teal', '#f2c230', 'zap', ('kit_head_headphones', 'kit_eyes_shades', 'kit_neck_bowtie')),
               ('Red', '#2f6fd6', 'stripes', ('kit_head_cap', 'kit_eyes_shades', 'kit_neck_bandana')),
               ('Blue', '#f08a24', 'checks', ('kit_head_crown', 'kit_eyes_goggles', 'kit_neck_bowtie')),
               ('Green', '#e04848', 'zap', ('kit_head_helmet', 'kit_eyes_shades', 'kit_neck_bandana')),
               ('Pink', '#1fa39a', 'plain', ('kit_head_cap', 'kit_eyes_goggles', 'kit_neck_scarf'))]
    cells = []
    full = dict(target=Vector((0, -0.12, 2.05)), yaw=150, elev=10, dist=7.6, lens=55)
    for i, (bn, kh, pat, pcs) in enumerate(combos_):
        OB['kit_saddle'].data.materials[k] = MATS['tint_cloth_' + pat]
        p = os.path.join(TILES, 'cb_%d.png' % i)
        bird.hide_render = False
        show(pcs + ('kit_saddle',))
        render_tile(p, list(pcs) + ['kit_saddle'], full, 640, kit_hex=kh, bird_hex=BIRD_HEX[bn], text=bn.lower())
        cells.append(p)
    OB['kit_saddle'].data.materials[k] = MATS['tint_cloth_plain']
    set_kit_colour(KIT_COLOUR)
    set_bird_colour(R['BIRD_COLOUR'])
    R['save_png'](R['grid'](cells, 3, gap=6), os.path.join(HERE, 'combos.png'))
    out.append('combos.png')
    for p in cells:
        os.remove(p)

    # 4. run_check: two outfits, four frames of Run each, framed on the head and neck
    cells = []
    mid = lambda: (anchors['anchor_head'].matrix_world.translation + anchors['anchor_neck'].matrix_world.translation) / 2 + Vector((0, 0, 0.1))
    rv = dict(target=mid, yaw=118, elev=8, dist=3.1, lens=50)
    for pcs in (('kit_head_helmet', 'kit_eyes_goggles', 'kit_neck_scarf'), ('kit_head_headphones', 'kit_eyes_shades', 'kit_neck_bowtie')):
        for f in (0, 6, 12, 18):
            p = os.path.join(TILES, 'rc_%s_%d.png' % (pcs[0], f))
            render_tile(p, list(pcs), rv, 512, pose=('Run', f))
            cells.append(p)
    set_action(None)
    to_rest()
    R['save_png'](R['grid'](cells, 4, gap=6), os.path.join(HERE, 'run_check.png'))
    out.append('run_check.png')
    for p in cells:
        os.remove(p)
    show(ALL_PIECES)
    return out


# ---------------------------------------------------------------- main
def argval(flag, default=None):
    return ARGS[ARGS.index(flag) + 1] if flag in ARGS else default


def print_clash(rep):
    for k, v in rep['vs_bird'].items():
        print('BIRD  %-22s depth %6.2f mm crossings %3d (rest %5.2f mm %3d)  %s' % (k, v['max_depth_mm'], v['max_crossings'], v['rest_depth_mm'], v['rest_crossings'], v['worst']))
    for k, v in rep['vs_piece'].items():
        if v['max_depth_mm'] or v['max_crossings']:
            print('PAIR  %-46s depth %6.2f mm crossings %3d (rest %5.2f mm %3d)  %s' % (k, v['max_depth_mm'], v['max_crossings'], v['rest_depth_mm'], v['rest_crossings'], v['worst']))


def main():
    tri = assemble()
    report = {'triangles': tri}
    if '--preview' in ARGS:
        os.makedirs(TILES, exist_ok=True)
        names = argval('--show', '').split(',')
        views = argval('--views', 'head').split(',')
        R['outlines']('--nooutline' not in ARGS)
        show(names)
        paths = []
        for v in views:
            p = os.path.join(TILES, 'pv_%s.png' % v)
            snap(p, res=512, **VIEWS[v])
            paths.append(p)
        R['save_png'](R['grid'](paths, min(len(paths), 3), gap=4), os.path.join(HERE, '_tiles', argval('--out', 'preview') + '.png'))
        return
    if '--compare' in ARGS:
        cmp_dir = os.path.abspath(argval('--compare'))
        os.makedirs(cmp_dir, exist_ok=True)
        tag = 'before' if V1 else 'after'
        R['outlines'](True)
        set_kit_colour(KIT_COLOUR)
        set_bird_colour(R['BIRD_COLOUR'])
        head_now = lambda: anchors['anchor_head'].matrix_world.translation.copy()
        views = [   # name, piece, view, pose (the worst frame of the v1 clash check)
            ('goggles_cups', 'kit_eyes_goggles', dict(target=H + Vector((0, -0.12, 0.02)), yaw=115, elev=12, dist=1.5, lens=50), None),
            ('goggles_strap', 'kit_eyes_goggles', dict(target=lambda: head_now() + Vector((0, 0.10, -0.12)), yaw=235, elev=8, dist=1.6, lens=50), ('Run', 9)),
            ('scarf_tails', 'kit_neck_scarf', dict(target=lambda: Vector((0.25, -0.40, 1.62)) + (anchors['anchor_saddle'].matrix_world.translation - ANCH['anchor_saddle']), yaw=170, elev=8, dist=1.9, lens=50), ('Run', 4)),
            ('saddle_girth', 'kit_saddle', dict(target=lambda: Vector((0.20, -0.12, 1.05)) + (anchors['anchor_saddle'].matrix_world.translation - ANCH['anchor_saddle']), yaw=160, elev=-4, dist=2.0, lens=50), ('Run', 17)),
        ]
        paths = {}
        for name, pc, view, pose in views:
            pth = os.path.join(cmp_dir, '%s_%s.png' % (tag, name))
            render_tile(pth, [pc], view, 480, text='%s: %s%s' % (tag, name.replace('_', ' '), (' (%s %d)' % pose) if pose else ' (rest)'), pose=pose)
            paths[(tag, name)] = pth
        set_action(None)
        to_rest()
        ok = all(os.path.exists(os.path.join(cmp_dir, '%s_%s.png' % (t, v[0]))) for v in views for t in ('before', 'after'))
        if ok:
            cells = [os.path.join(cmp_dir, '%s_%s.png' % (t, v[0])) for v in views for t in ('before', 'after')]
            R['save_png'](R['grid'](cells, 2, gap=6), os.path.join(HERE, 'fix_compare.png'))
            log('wrote fix_compare.png')
        return
    if '--exec' in ARGS:
        exec(open(argval('--exec')).read(), globals())
        return
    if '--control' in ARGS:
        off = {'kit_head_helmet': Vector((0, 0, -0.02)), 'kit_head_crown': Vector((0, 0, -0.03)), 'kit_eyes_shades': Vector((0, 0.03, 0)),
               'kit_neck_bandana': Vector((0, 0.03, 0)), 'kit_neck_bowtie': Vector((0, 0.03, 0)), 'kit_head_cap': Vector((0, 0, -0.03)),
               'kit_head_headphones': Vector((0.06, 0, 0))}
        rep = clash_check(tri, quick=True, offset=off, label='positive control')
        for k in off:
            v = rep['vs_bird'][k]
            print('CONTROL %-22s depth %6.2f mm crossings %3d  %s' % (k, v['max_depth_mm'], v['max_crossings'], v['worst']))
        return
    if '--crossdbg' in ARGS:
        a_, b_ = argval('--crossdbg').split(':')
        ca, cb_ = eval_co(OB[a_]), eval_co(OB[b_])
        for pa, polysa in part_polys(OB[a_], MBS[a_].franges).items():
            for pb, polysb in part_polys(OB[b_], MBS[b_].franges).items():
                A, B = Shell(ca, polysa), Shell(cb_, polysb)
                pr = A.bvh.overlap(B.bvh)
                if pr:
                    print('CX', pa, pb, len(pr))
                    for i, j in pr[:6]:
                        for lab, co_, pl, ix in (('A', ca, polysa, i), ('B', cb_, polysb, j)):
                            vv = Vector(co_[list(pl[ix])].mean(0))
                            az, la, r = to_azlat(vv)
                            print('CX   ', lab, 'az %.0f lat %.0f off %.0f mm' % (az / D2R, la / D2R, (r - head_r_along((vv - H).normalized())) * 1000))
        return
    if '--pairdbg' in ARGS:
        pk_, bp_ = argval('--pairdbg').split(':')
        bps = part_polys(bird, BIRD_MB.franges)
        cb, cp = eval_co(bird), eval_co(OB[pk_])
        Bs = Shell(cb, bps[bp_])
        for pn, polys in part_polys(OB[pk_], MBS[pk_].franges).items():
            Ps = Shell(cp, polys)
            n, d = pair_depth(Ps, Bs)
            print('PD', pn, 'crossings', n, 'depth', round(d * 1000, 2))
            for X, Y, lab in ((Ps, Bs, 'piece pt in bird'), (Bs, Ps, 'bird pt in piece')):
                m = np.all((X.pts > Y.lo - 0.004) & (X.pts < Y.hi + 0.004), axis=1)
                rows = []
                for v in X.pts[m]:
                    vv = Vector(v)
                    loc, nrm, idx, dd = Y.bvh.find_nearest(vv, 0.3)
                    if loc is not None and dd > 0.0005 and inside(Y.bvh, vv):
                        az, la, r = to_azlat(vv)
                        rows.append((round(dd * 1000, 1), round(az / D2R), round(la / D2R), round((r - head_r_along((vv - H).normalized())) * 1000)))
                rows.sort(reverse=True)
                print('PD  ', lab, 'n', len(rows), '(depth mm, az, lat, off mm)', rows[:8])
        return
    if '--clash' in ARGS:
        rep = clash_check(tri, quick='--quick' in ARGS)
        print_clash(rep)
        return
    # full build
    if os.path.exists(GLB) and not os.path.exists(GLB_V1):
        import shutil
        shutil.copy(GLB, GLB_V1)           # the approved v1 file, kept before it is overwritten
    glb = export_glb()
    report['glb'] = glb
    log('GLB written: %d bytes; nodes %s' % (glb['bytes'], {k: v['tris'] for k, v in glb['nodes'].items()}))
    for k in ALL_PIECES:
        assert glb['nodes'][k]['tris'] == tri[k], '%s: GLB has %d triangles, mesh has %d' % (k, glb['nodes'][k]['tris'], tri[k])
    if not NO_CHECK:
        rep = clash_check(tri, quick=QUICK)
        print_clash(rep)
        report['clash'] = rep
        report['rest_min_gap_to_bird_mm'] = rest_gaps()
        log('closest approach to the bird at rest (mm):', report['rest_min_gap_to_bird_mm'])
        off = {'kit_head_helmet': Vector((0, 0, -0.02)), 'kit_eyes_shades': Vector((0, 0.03, 0)), 'kit_neck_bandana': Vector((0, 0.03, 0))}
        ctl = clash_check(tri, quick=True, offset=off, label='positive control')
        report['positive_control'] = {k: ctl['vs_bird'][k] for k in off}
        for k in off:
            v = ctl['vs_bird'][k]
            log('positive control %s moved 2-3 cm in: %.2f mm, %d crossings' % (k, v['max_depth_mm'], v['max_crossings']))
            assert v['max_crossings'] > 0, 'the clash check did not see %s pushed into the bird' % k
    if not NO_RENDER:
        report['images'] = sheets(tri)
    with open(os.path.join(HERE, 'kit_report.json'), 'w') as f:
        json.dump(report, f, indent=1)
    if os.path.isdir(TILES) and not os.listdir(TILES):
        os.rmdir(TILES)
    set_action(None)
    to_rest()
    show(ALL_PIECES)
    R['outlines'](True)
    bpy.ops.wm.save_as_mainfile(filepath=BLEND, compress=True)
    if os.path.exists(BLEND + '1'):
        os.remove(BLEND + '1')
    log('done')


main()
