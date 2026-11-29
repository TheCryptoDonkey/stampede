"""Nostrich, round 3: the shared rideable bird for Stampede (direction B, "Lanky comic").

Builds the bird and three kit pieces (saddle, goggles, scarf) from code, paints two texture
atlases with numpy (no downloaded or generated imagery), wraps them on with analytic UVs,
exports a GLB with the textures embedded, seats the real rider asset for fit checks, renders
review sheets and saves a .blend. Everything is written beside this script: nostrich_round3.glb,
nostrich_round3.blend, nostrich_atlas.png, nostrich_kit_atlas.png, tint.json, tri_counts.json,
and the review images (plus rider_fit.json and rider_fit.png when a rider is given).

    nice -n 19 blender -b --python-exit-code 1 -P build_nostrich.py
    ... -- --tex     paint the atlases only
    ... -- --fit     build, export, seat the rider and print the fit numbers; no renders
    ... -- --quick   hero, rider fit and distance only
    ... -- --scale X --du D   rider scale (default 1.21), saddle shift forward in metres (default 0)

The rider is a third-party character and is never kept in the repository. Set NOSTRICH_RIDER_GLB
to its .glb to run the fit checks and the rider images. Without it those steps are skipped with a
printed note; the bird, kit, atlases, GLB and .blend are built either way.

Axes: Blender Z up, the bird faces -Y, +X is the bird's left. Exported Y-up, that is glTF
+Z forward, +Y up, +X left. 1 unit = 1 m. Ground at z = 0.

Tint: feather faces use material `tint_feather`, base colour = atlas x factor x COLOR_0 (the
standard glTF product). The feather parts of the atlas are a near-neutral grey detail map.
Set the factor to linear(chosen colour) / BODY_DETAIL_MEAN (printed, and in tint.json) so the
body averages the chosen colour. Kit cloth uses `tint_kit` the same way with the kit atlas.
Every other material has factor 1 and takes its colours from the atlas.
"""
import bpy, bmesh, math, os, sys, json, struct, time, bisect
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ARGS = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
QUICK, FIT_ONLY, TEX_ONLY = '--quick' in ARGS, '--fit' in ARGS, '--tex' in ARGS
TILES = os.path.join(HERE, '_tiles')
RIDER_GLB = os.environ.get('NOSTRICH_RIDER_GLB', '')      # optional; see the docstring
HAVE_RIDER = bool(RIDER_GLB) and os.path.isfile(RIDER_GLB)
ROUND1_HERO = os.path.join(HERE, '..', 'round1', 'hero_3q.png')     # read only, for the comparison
ROUND2_HERO = os.path.join(HERE, '..', 'round2', 'hero_3q.png')     # read only, for the comparison
T0 = time.time()


def log(*a):
    print('[nostrich %5.1fs]' % (time.time() - T0), *a, flush=True)

# ---------------------------------------------------------------- frame and colour
FWD, UP, LEFT = Vector((0, -1, 0)), Vector((0, 0, 1)), Vector((1, 0, 0))


def P(u, v, w=0.0):
    """Bird side-view coordinates (u forward, v up, w left) to Blender."""
    return Vector((w, -u, v))


def lin1(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hexlin(h):
    h = h.lstrip('#')
    return tuple(lin1(int(h[i:i + 2], 16) / 255) for i in (0, 2, 4))


# per-face shade (COLOR_0), a multiplier in linear light on top of the atlas
SHADE_NECK, SHADE_BODY, SHADE_WING, SHADE_LID, SHADE_BROW = 1.0, 1.0, 0.66, 0.90, 0.50
SHADE_SKIRT, SHADE_PRIMARY = 0.90, 0.70
SHADE_KIT_TAIL = 0.92
BIRD_COLOUR, KIT_COLOUR = '#8e4dc4', '#f08a24'
OUTLINE = 0.022 * 2 / 3   # inverted-hull thickness in metres (preview only): 2/3 of round 1's 0.022
BODY_DETAIL_MEAN = 0.88   # replaced by the painted body region's measured mean
RIDER_SCALE = float(ARGS[ARGS.index('--scale') + 1]) if '--scale' in ARGS else 1.21   # 1.0 = 1.74 m standing; the game draws about 1.21


def feather_factor(hexcol):
    return tuple(c / BODY_DETAIL_MEAN for c in hexlin(hexcol))

# ---------------------------------------------------------------- atlas regions
ATLAS = {'bird': 1024, 'kit': 512}
REGS = {   # name: (atlas, x0, y0, w, h) in pixels, y up (Blender UV convention)
    'body': ('bird', 0, 0, 512, 512),
    'neck': ('bird', 512, 0, 512, 256),
    'head': ('bird', 512, 256, 256, 256),
    'legs': ('bird', 768, 256, 256, 256),
    'wing': ('bird', 0, 512, 512, 256),
    'plume': ('bird', 512, 512, 256, 256),
    'card': ('bird', 768, 512, 256, 256),
    'beak': ('bird', 0, 768, 256, 128),
    'eye': ('bird', 256, 768, 64, 64),
    'white': ('bird', 320, 768, 32, 32),
    'cloth': ('kit', 0, 0, 512, 256),
    'scarf': ('kit', 0, 256, 256, 128),
    'leather': ('kit', 256, 256, 256, 128),
    'brass': ('kit', 0, 384, 128, 128),
    'strap': ('kit', 128, 384, 128, 128),
    'lens': ('kit', 256, 384, 64, 64),
}


def uvrect(reg):
    if reg is None:
        reg = 'white'
    a, x0, y0, w, h = REGS[reg]
    A = ATLAS[a]
    e = 1.5
    return ((x0 + e) / A, (y0 + e) / A, (x0 + w - e) / A, (y0 + h - e) / A)

# ---------------------------------------------------------------- mesh builder
class MB:
    """Closed shells: vertices with outline weight; faces with material, shade and corner UVs."""
    def __init__(self):
        self.v, self.vw, self.f, self.fm, self.fs, self.fuv, self.mats = [], [], [], [], [], [], []
        self.parts, self.franges = {}, {}

    def mat(self, name):
        if name not in self.mats:
            self.mats.append(name)
        return self.mats.index(name)

    def vert(self, co, ow):
        self.v.append(Vector(co)); self.vw.append(ow)
        return len(self.v) - 1

    def face(self, idx, mi, shade, uv=None):
        self.f.append(idx); self.fm.append(mi); self.fs.append(shade)
        self.fuv.append(uv if uv is not None else [(0.0, 0.0)] * len(idx))

    def part(self, name):
        mb = self

        class _C:
            def __enter__(s):
                s.n = sum(len(f) - 2 for f in mb.f)
                s.f0 = len(mb.f)

            def __exit__(s, *e):
                mb.parts[name] = mb.parts.get(name, 0) + sum(len(f) - 2 for f in mb.f) - s.n
                mb.franges.setdefault(name, []).append((s.f0, len(mb.f)))
        return _C()

    def tris(self):
        return sum(len(f) - 2 for f in self.f)


def frames(pts, n0, closed=False):
    n = len(pts)
    T = []
    for i in range(n):
        if closed:
            a, b = pts[(i - 1) % n], pts[(i + 1) % n]
        else:
            a, b = pts[max(i - 1, 0)], pts[min(i + 1, n - 1)]
        T.append((b - a).normalized())
    nv = n0 - T[0] * n0.dot(T[0])
    if nv.length < 1e-6:
        nv = Vector((1, 0, 0)) - T[0] * T[0].x
    nv.normalize()
    N = []
    for t in T:
        nv = (nv - t * nv.dot(t)).normalized()
        N.append(nv.copy())
    B = [t.cross(nn) for t, nn in zip(T, N)]
    return T, N, B


def loft_rings(mb, rings_pts, mat, shade=1.0, ow=1.0, reg=None, tip0=None, tip1=None,
               cap0=True, cap1=True, closed=False, s_vals=None):
    """Quads between consecutive rings, fans to the tips. UV: s along (0..1), t = j/sides."""
    mi = mb.mat(mat)
    sh = shade if callable(shade) else (lambda i: shade)
    ows = ow if callable(ow) else (lambda i: ow)
    R = uvrect(reg)

    def UV(s, t):
        return (R[0] + s * (R[2] - R[0]), R[1] + t * (R[3] - R[1]))
    rings = [[mb.vert(p, ows(i)) for p in ring] for i, ring in enumerate(rings_pts)]
    nr, sides = len(rings), len(rings[0])
    cents = [sum(r, Vector()) / len(r) for r in rings_pts]
    if s_vals is None:
        chain_ = ([tip0] if (tip0 is not None and cap0 and not closed) else []) + cents + \
                 ([tip1] if (tip1 is not None and cap1 and not closed) else [])
        if closed:
            chain_ = cents + [cents[0]]
        d = [0.0]
        for a, b in zip(chain_, chain_[1:]):
            d.append(d[-1] + (b - a).length)
        d = [x / max(d[-1], 1e-9) for x in d]
        off = 1 if (tip0 is not None and cap0 and not closed) else 0
        s_r = d[off:off + nr + (1 if closed else 0)]
        s0, s1 = 0.0, 1.0
    else:
        s_r, s0, s1 = s_vals['rings'], s_vals.get('tip0', 0.0), s_vals.get('tip1', 1.0)
    for i in range(nr if closed else nr - 1):
        a, b = rings[i], rings[(i + 1) % nr]
        sa, sb = s_r[i], s_r[i + 1]
        for j in range(sides):
            k = (j + 1) % sides
            mb.face([a[j], a[k], b[k], b[j]], mi, sh(i),
                     [UV(sa, j / sides), UV(sa, (j + 1) / sides), UV(sb, (j + 1) / sides), UV(sb, j / sides)])
    if not closed:
        if cap0:
            c = mb.vert(tip0 if tip0 is not None else cents[0], ows(0))
            r = rings[0]
            for j in range(sides):
                mb.face([c, r[(j + 1) % sides], r[j]], mi, sh(0),
                        [UV(s0 if tip0 is not None else s_r[0], (j + 0.5) / sides),
                         UV(s_r[0], (j + 1) / sides), UV(s_r[0], j / sides)])
        if cap1:
            c = mb.vert(tip1 if tip1 is not None else cents[-1], ows(nr - 1))
            r = rings[-1]
            for j in range(sides):
                mb.face([c, r[j], r[(j + 1) % sides]], mi, sh(nr - 2),
                        [UV(s1 if tip1 is not None else s_r[-1], (j + 0.5) / sides),
                         UV(s_r[-1], j / sides), UV(s_r[-1], (j + 1) / sides)])


def loft(mb, pts, radii, sides, mat, shade=1.0, ow=1.0, n0=UP, profile=None,
         cap0=True, cap1=True, tip0=None, tip1=None, closed=False, twist=None, reg=None,
         th0=0.0, s_vals=None):
    """Rings of `sides` vertices around a spine. radii[i] = (along N, along B)."""
    _, N, B = frames(pts, n0, closed)
    rings = []
    for i, (c, (rn, rb)) in enumerate(zip(pts, radii)):
        ring = []
        for j in range(sides):
            th = th0 + 2 * math.pi * j / sides
            x, y = profile(th) if profile else (math.cos(th), math.sin(th))
            a_, b_ = rn * x, rb * y
            if twist:
                tw = twist(i)
                a_, b_ = a_ * math.cos(tw) - b_ * math.sin(tw), a_ * math.sin(tw) + b_ * math.cos(tw)
            ring.append(c + N[i] * a_ + B[i] * b_)
        rings.append(ring)
    start = len(mb.v)
    loft_rings(mb, rings, mat, shade, ow, reg, tip0, tip1, cap0, cap1, closed, s_vals)
    return start, len(mb.v)


def spheroid(mb, C, A, N, ra, rn, rb, rings, sides, mat, shade=1.0, ow=1.0, reg=None, th0=0.0):
    pts, radii = [], []
    for k in range(1, rings):
        t = math.pi * k / rings
        pts.append(C - A * (ra * math.cos(t)))
        radii.append((rn * math.sin(t), rb * math.sin(t)))
    s_vals = {'rings': [k / rings for k in range(1, rings)]}
    return loft(mb, pts, radii, sides, mat, shade, ow, n0=N, tip0=C - A * ra, tip1=C + A * ra,
                reg=reg, th0=th0, s_vals=s_vals)


def dome(mb, C, A, R, cut, rings, sides, mat, shade=1.0, ow=1.0, reg=None):
    tc = math.acos(max(-0.99, min(0.99, cut / R)))
    pts, radii = [], []
    for k in range(1, rings + 1):
        t = tc * k / rings
        pts.append(C + A * (R * math.cos(t)))
        radii.append((R * math.sin(t), R * math.sin(t)))
    n0 = UP if abs(A.dot(UP)) < 0.9 else FWD
    return loft(mb, pts, radii, sides, mat, shade, ow, n0=n0, tip0=C + A * R, reg=reg)


def chain(mb, joints, radii, segs, sides, mat, gap=0.03, n0=FWD, shade=1.0, ow=1.0, tip1=None, reg=None):
    """Tube through joints, with three close rings at every inner joint (edge loops to rig)."""
    pts, rs = [], []
    n = len(joints)
    for k in range(n - 1):
        a, b = joints[k], joints[k + 1]
        L = (b - a).length
        g = gap / L
        lo = g if k > 0 else 0.0
        hi = 1 - g if k < n - 2 else 1.0
        ts = [0.0] if k == 0 else [g]
        m = segs[k]
        ts += [lo + (hi - lo) * i / (m + 1) for i in range(1, m + 1)]
        ts += [1 - g, 1.0] if k < n - 2 else [1.0]
        for t in ts:
            pts.append(a.lerp(b, t))
            rs.append(radii[k] + (radii[k + 1] - radii[k]) * t)
    return loft(mb, pts, [(r, r) for r in rs], sides, mat, shade, ow, n0=n0, tip1=tip1, reg=reg)


def lens_slab(mb, ni, nj, bottom, top, mat, shade=lambda x, y: 1.0, ow=1.0, reg=None):
    """Closed shell over a (x, y) grid on [-1, 1]^2: bottom and top surfaces share the rim.
    UV: (x, y) mapped onto the region, the same on both faces."""
    mi = mb.mat(mat)
    R = uvrect(reg)

    def UV(x, y):
        return (R[0] + (x + 1) / 2 * (R[2] - R[0]), R[1] + (y + 1) / 2 * (R[3] - R[1]))
    xs = [-1 + 2 * i / (ni - 1) for i in range(ni)]
    ys = [-1 + 2 * j / (nj - 1) for j in range(nj)]
    bot = [[mb.vert(bottom(x, y), ow) for y in ys] for x in xs]
    tp = [[bot[i][j] if i in (0, ni - 1) or j in (0, nj - 1) else mb.vert(top(xs[i], ys[j]), ow)
           for j in range(nj)] for i in range(ni)]
    for i in range(ni - 1):
        for j in range(nj - 1):
            s = shade(0.5 * (xs[i] + xs[i + 1]), 0.5 * (ys[j] + ys[j + 1]))
            c = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]
            mb.face([bot[a][b] for a, b in c], mi, s, [UV(xs[a], ys[b]) for a, b in c])
            c = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            mb.face([tp[a][b] for a, b in c], mi, s, [UV(xs[a], ys[b]) for a, b in c])


def revolve(mb, C, A, profile_rd, segs, mat, shade=1.0, ow=1.0, reg=None):
    """Closed profile [(radius, depth along A)] spun around axis A through C (a ring shape)."""
    mi = mb.mat(mat)
    R = uvrect(reg)
    n0 = UP if abs(A.dot(UP)) < 0.9 else FWD
    N = (n0 - A * n0.dot(A)).normalized()
    B = A.cross(N)
    np_ = len(profile_rd)
    idx = []
    for s in range(segs):
        th = 2 * math.pi * s / segs
        d = N * math.cos(th) + B * math.sin(th)
        idx.append([mb.vert(C + d * r + A * z, ow) for r, z in profile_rd])

    def UV(s, k):
        return (R[0] + s / segs * (R[2] - R[0]), R[1] + k / np_ * (R[3] - R[1]))
    for s in range(segs):
        a, b = idx[s], idx[(s + 1) % segs]
        for k in range(np_):
            k2 = (k + 1) % np_
            mb.face([a[k], a[k2], b[k2], b[k]], mi, shade,
                    [UV(s, k), UV(s, k + 1), UV(s + 1, k + 1), UV(s + 1, k)])


def bez(p0, p1, p2, p3, t):
    u = 1 - t
    return p0 * u ** 3 + p1 * 3 * u * u * t + p2 * 3 * u * t * t + p3 * t ** 3


def interp(table, x):
    for (x0, y0), (x1, y1) in zip(table, table[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0) if x1 > x0 else y1
    return table[-1][1]


def cr_interp(tab, x):
    """Catmull-Rom (Hermite) through rows (x, y1, y2, ...) sorted by x; returns [y1, y2, ...]."""
    xs = [r[0] for r in tab]
    x = min(max(x, xs[0]), xs[-1])
    i = min(max(bisect.bisect_right(xs, x) - 1, 0), len(xs) - 2)
    x1, x2 = xs[i], xs[i + 1]
    t = (x - x1) / (x2 - x1)
    h00, h10, h01, h11 = 2 * t ** 3 - 3 * t ** 2 + 1, t ** 3 - 2 * t ** 2 + t, -2 * t ** 3 + 3 * t ** 2, t ** 3 - t ** 2
    out = []
    for k in range(1, len(tab[0])):
        y1, y2 = tab[i][k], tab[i + 1][k]
        if i > 0:
            x0, y0 = xs[i - 1], tab[i - 1][k]
        else:
            x0, y0 = x1 - (x2 - x1), y1 - (y2 - y1)
        if i + 2 < len(tab):
            x3, y3 = xs[i + 2], tab[i + 2][k]
        else:
            x3, y3 = x2 + (x2 - x1), y2 + (y2 - y1)
        m1 = (y2 - y0) / (x2 - x0) * (x2 - x1)
        m2 = (y3 - y1) / (x3 - x1) * (x2 - x1)
        out.append(h00 * y1 + h10 * m1 + h01 * y2 + h11 * m2)
    return out


def catmull(pts, n):
    """Sample a Catmull-Rom curve through Vector points, n samples."""
    P_ = [pts[0] * 2 - pts[1]] + list(pts) + [pts[-1] * 2 - pts[-2]]
    out = []
    segs = len(pts) - 1
    for k in range(n):
        f = k / (n - 1) * segs
        i = min(int(f), segs - 1)
        t = f - i
        p0, p1, p2, p3 = P_[i], P_[i + 1], P_[i + 2], P_[i + 3]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    return out

# ---------------------------------------------------------------- proportions
# body: rows (u, centre v, half height above, half height below, half width, top pinch)
BODY_TAB = [
    (-1.000, 1.775, 0.035, 0.030, 0.040, 0.00),
    (-0.970, 1.765, 0.085, 0.075, 0.095, 0.00),
    (-0.900, 1.740, 0.150, 0.130, 0.170, 0.00),
    (-0.780, 1.690, 0.240, 0.220, 0.270, 0.00),
    (-0.600, 1.630, 0.340, 0.340, 0.370, 0.05),
    (-0.400, 1.580, 0.420, 0.440, 0.410, 0.12),
    (-0.200, 1.550, 0.465, 0.495, 0.400, 0.22),
    (0.000, 1.535, 0.480, 0.510, 0.385, 0.26),
    (0.200, 1.528, 0.480, 0.510, 0.383, 0.24),
    (0.400, 1.520, 0.470, 0.505, 0.360, 0.14),
    (0.580, 1.505, 0.430, 0.470, 0.345, 0.06),
    (0.720, 1.488, 0.370, 0.410, 0.305, 0.02),
    (0.800, 1.475, 0.320, 0.355, 0.270, 0.00),
    (0.880, 1.460, 0.225, 0.250, 0.195, 0.00),
    (0.930, 1.450, 0.125, 0.135, 0.105, 0.00),
    (0.955, 1.448, 0.045, 0.048, 0.038, 0.00),
]
U_FRONT, U_BACK = 0.966, -1.012
HEAD_C = (0.96, 3.28)
HEAD_R = 0.275                           # round 1: 0.25, round 2: 0.29
HK = HEAD_R / 0.25                       # round 1 head features scale with the head
HS = HEAD_R / 0.29                       # round 2's absolute head details, rescaled
NECK = [Vector((0.55, 1.80)), Vector((1.22, 2.45)), Vector((0.36, 2.95)), Vector(HEAD_C)]
EYE_DIR = (0.70, 0.36, 0.62)             # (fwd, up, side) from the head centre: forward-set eyes
EYE_DIST, EYE_R = 0.185 * HK, 0.095 * HK
SCARF_T = 0.33                           # neck bezier parameter of the scarf
LEG_W = 0.15


def neck_at(t):
    return bez(*NECK, t)


def neck_tan(t):
    return (neck_at(min(1, t + 0.01)) - neck_at(max(0, t - 0.01))).normalized()


NECK_R2 = [(0.0, 0.225), (0.12, 0.200), (0.35, 0.166), (0.55, 0.130), (0.75, 0.116), (0.90, 0.108), (1.0, 0.112)]
# round 3: 70% of round 2 at the base, tapering to round 1's thickness (0.078 to 0.085) under the head
NECK_R3 = [(0.0, 0.158), (0.12, 0.142), (0.35, 0.116), (0.55, 0.094), (0.75, 0.085), (0.90, 0.082), (1.0, 0.086)]


NECK_BULGE = (0.56, 0.20, 0.36, 0.14)   # t of the hands, width, extra side width, front-back thinning


def neck_radius(t):
    return interp(NECK_R3, t)


def neck_radii(t):
    """(front-back, side) half-widths. Slim from the front and side, but a gentle sideways swell
    where the rider's hands rest, since the hands sit 0.2 to 0.25 m either side of the neck."""
    r = neck_radius(t)
    t0, wd, ks, kf = NECK_BULGE
    g = math.exp(-((t - t0) / wd) ** 2)
    return r / (1 + kf * g), r * (1 + ks * g)


def neck_circ(t):
    a, b = neck_radii(t)
    return math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))


def body_sec(u):
    vc, ht, hb, hw, K = cr_interp(BODY_TAB, u)
    return vc, max(ht, 0.0), max(hb, 0.0), max(hw, 0.0), max(K, 0.0)


def body_S(u, phi):
    """(u, v, w) of the body surface; phi 0 = top, +pi/2 = left side, pi = belly."""
    vc, ht, hb, hw, K = body_sec(u)
    c, s = math.cos(phi), math.sin(phi)
    h = ht if c > 0 else hb
    return u, vc + h * c, hw * s * (1 - K * max(c, 0.0) ** 2)


def body_normal(u, phi):
    du, dp = 0.004, 0.004
    Tu = P(*body_S(u + du, phi)) - P(*body_S(u - du, phi))
    Tp = P(*body_S(u, phi + dp)) - P(*body_S(u, phi - dp))
    n = Tu.cross(Tp)
    if n.length < 1e-9:
        return UP.copy()
    n.normalize()
    vc = body_sec(u)[0]
    if n.dot(P(*body_S(u, phi)) - P(u, vc, 0)) < 0:
        n = -n
    return n


def body_point(u, phi, off=0.0):
    return P(*body_S(u, phi)) + body_normal(u, phi) * off


def body_half_w(u, v):
    vc, ht, hb, hw, K = body_sec(u)
    if v >= vc + ht or v <= vc - hb or hw <= 0:
        return 0.0
    lo, hi = 0.0, math.pi            # v(phi) decreases on [0, pi]
    for _ in range(40):
        m = 0.5 * (lo + hi)
        if body_S(u, m)[1] > v:
            lo = m
        else:
            hi = m
    return abs(body_S(u, 0.5 * (lo + hi))[2])


def body_top_v(u, w):
    """Height of the upper body surface at (u, |w|), or None if w is outside the body."""
    vc, ht, hb, hw, K = body_sec(u)
    w = abs(w)
    lo, hi = 0.0, math.pi / 2
    if abs(body_S(u, hi)[2]) < w:
        return None
    for _ in range(40):
        m = 0.5 * (lo + hi)
        if abs(body_S(u, m)[2]) < w:
            lo = m
        else:
            hi = m
    return body_S(u, 0.5 * (lo + hi))[1]


def body_circ(u):
    pts = [P(*body_S(u, 2 * math.pi * k / 48)) for k in range(48)]
    return sum((pts[(k + 1) % 48] - pts[k]).length for k in range(48))


# wing: an ellipse on the body side, in the (u, v) plane, behind the rider's legs
WING_C, WING_A, WING_B, WING_ROT = (-0.47, 1.60), 0.37, 0.25, math.radians(9)


def wing_shape(x):
    """Half height and half thickness along the wing's long axis, x in [-1 (back), 1 (front)]."""
    q = max(0.0, 1 - x * x)
    h = WING_B * math.sqrt(q) * (1 - 0.30 * max(0.0, -x) ** 2)
    t = 0.040 * q ** 0.5 + 0.004
    return h, t


def wing_protrusion(u, v):
    du, dv = u - WING_C[0], v - WING_C[1]
    c, s = math.cos(WING_ROT), math.sin(WING_ROT)
    x = (du * c + dv * s) / WING_A
    y = -du * s + dv * c
    if abs(x) >= 1:
        return 0.0
    h, t = wing_shape(x)
    if h <= 1e-4 or abs(y) >= h:
        return 0.0
    return max(0.0, t * math.sqrt(1 - (y / h) ** 2) - 0.006)


def wing_uv(x, y):
    c, s = math.cos(WING_ROT), math.sin(WING_ROT)
    return WING_C[0] + WING_A * x * c - y * s, WING_C[1] + WING_A * x * s + y * c


def head_r_along(e):
    a, b, c = HEAD_R, HEAD_R * 0.97, HEAD_R * 0.93
    ef, eu, es = e.dot(FWD), e.dot(UP), e.dot(LEFT)
    return 1 / math.sqrt((ef / a) ** 2 + (eu / b) ** 2 + (es / c) ** 2)


def eye_dir(side):
    return (FWD * EYE_DIR[0] + UP * EYE_DIR[1] + LEFT * (EYE_DIR[2] * side)).normalized()


def card(mb, base, dirv, nrm, L, W, lift, mat, shade, reg='card', ow=0.6, thick=0.012, ni=6, nj=3, bend=0.0):
    """A thin closed feather: leaf outline, base at `base`, pointing along dirv, lying on the
    plane normal to nrm, its tip lifted off by `lift`. bend curls it round nrm (radians)."""
    dirv = (dirv - nrm * dirv.dot(nrm)).normalized()
    side = nrm.cross(dirv).normalized()

    def width(f):
        return W / 2 * max(0.0, math.sin(math.pi * min(1.0, 0.08 + 0.92 * f))) ** 0.6

    def pos(x, y, z):
        f = (x + 1) / 2
        ang = bend * f
        d = dirv * math.cos(ang) + side * math.sin(ang)
        sd = nrm.cross(d).normalized()
        return base + d * (L * f) + sd * (width(f) * y) + nrm * (lift * f * f + z)
    lens_slab(mb, ni, nj, lambda x, y: pos(x, y, 0.0),
              lambda x, y: pos(x, y, thick * (1 - y * y) * math.sin(math.pi * (x + 1) / 2) ** 0.5),
              mat, shade=lambda x, y: shade, ow=ow, reg=reg)

# ---------------------------------------------------------------- the bird
def build_bird():
    mb = MB()
    H = P(*HEAD_C)
    # body: lofted from the table, the seam on the belly
    with mb.part('body'):
        nr, sides = 22, 26
        fs = [(1 - math.cos(math.pi * k / (nr + 1))) / 2 for k in range(1, nr + 1)]
        L = U_FRONT - U_BACK
        us = [U_FRONT - L * f for f in fs]
        rings = [[P(*body_S(u, math.pi + 2 * math.pi * j / sides)) for j in range(sides)] for u in us]
        s_vals = {'rings': [(U_FRONT - u) / L for u in us], 'tip0': 0.0, 'tip1': 1.0}
        loft_rings(mb, rings, 'tint_feather', SHADE_BODY, 1.0, 'body',
                   tip0=P(U_FRONT, body_sec(U_FRONT)[0]), tip1=P(U_BACK, body_sec(U_BACK)[0]),
                   s_vals=s_vals)

    # neck: S-curve from inside the body to inside the head; thick base, tapering
    with mb.part('neck'):
        ts = [0.03 + 0.89 * i / 23 for i in range(24)]
        pts, rad = [], []
        t0 = neck_tan(0.0)
        start = neck_at(0.0) - t0 * 0.18
        pts.append(P(start.x, start.y)); rad.append((0.15, 0.15))
        for t in ts:
            q = neck_at(t)
            pts.append(P(q.x, q.y))
            rad.append(neck_radii(t))
        loft(mb, pts, rad, 14, 'tint_feather', SHADE_NECK, 0.9, n0=FWD, reg='neck',
             s_vals={'rings': [0.0] + ts})

    with mb.part('head'):
        spheroid(mb, H, FWD, UP, HEAD_R, HEAD_R * 0.97, HEAD_R * 0.93, 14, 18,
                 'tint_feather', SHADE_NECK, 1.0, reg='head')

    # beak: upper and lower mandible so the mouth line inks itself
    with mb.part('beak'):
        sup = lambda th: (math.copysign(abs(math.cos(th)) ** 0.6, math.cos(th)),
                          math.copysign(abs(math.sin(th)) ** 0.6, math.sin(th)))
        for (u0, L, vc, vdrop, hh, hw) in ((0.13, 0.36, 0.030, 0.030, 0.050, 0.105),
                                           (0.13, 0.29, -0.050, 0.012, 0.032, 0.090)):
            u0, L, vc, vdrop, hh, hw = (x * HK for x in (u0, L, vc, vdrop, hh, hw))
            pts, rad = [], []
            n = 9
            for k in range(n):
                s = k / (n - 1) * 0.96
                tipr = math.sqrt(max(0.0, 1 - ((s - 0.62) / 0.38) ** 2)) if s > 0.62 else 1.0
                pts.append(P(HEAD_C[0] + u0 + L * s, HEAD_C[1] + vc - vdrop * s * s))
                rad.append((hh * (1 - 0.30 * s) * max(tipr, 0.25), hw * (1 - 0.15 * s) * max(tipr, 0.12)))
            loft(mb, pts, rad, 12, 'beak', 1.0, 0.8, n0=UP, profile=sup, reg='beak',
                 tip1=P(HEAD_C[0] + u0 + L * 1.0, HEAD_C[1] + vc - vdrop))

    # eyes: white ball, pupil looking forward, heavy half-closed lid tilted into a scowl
    with mb.part('eyes'):
        for side in (1, -1):
            d = eye_dir(side)
            E = H + d * EYE_DIST
            spheroid(mb, E, d, UP, EYE_R, EYE_R, EYE_R, 8, 12, 'eye_white', 1.0, 0.55, reg='eye')
            g = (d + FWD * 0.55 - UP * 0.10).normalized()
            spheroid(mb, E + g * (EYE_R - 0.012 * HS), g, UP, 0.022 * HS, 0.050 * HS, 0.050 * HS, 5, 10, 'pupil', 1.0, 0.0)
            inner = (FWD - d * d.dot(FWD)).normalized()
            nc = (UP + FWD * 0.18 - inner * 0.22 - d * 0.10).normalized()
            dome(mb, E, nc, EYE_R + 0.012 * HS, 0.004 * HS, 5, 14, 'tint_feather', SHADE_LID, 0.6, reg='head')

    # brows: a short dark ridge over each eye, low at the inside (attitude)
    with mb.part('brows'):
        for side in (1, -1):
            d = eye_dir(side)
            up_p = (UP - d * d.dot(UP)).normalized()
            fw_p = d.cross(up_p).normalized()
            if fw_p.dot(FWD) < 0:
                fw_p = -fw_p
            pts = []
            for k in range(6):
                g = -0.85 + 1.75 * k / 5                    # + is towards the beak
                beta = 0.84 - 0.17 * g
                e = (d * math.cos(beta) + (up_p * math.cos(g) + fw_p * math.sin(g)) * math.sin(beta)).normalized()
                pts.append(H + e * (head_r_along(e) + 0.016 * HS))
            rad = [((0.040 * math.sin(math.pi * (0.15 + 0.7 * k / 5)) + 0.012) * HS, 0.022 * HS) for k in range(6)]
            nrm = (pts[2] - H).normalized()
            loft(mb, pts, rad, 6, 'tint_feather', SHADE_BROW, 0.7, n0=nrm, reg='head')

    # smirk: an ink tick at the left corner of the mouth, curling up the beak's side
    with mb.part('smirk'):
        pts = []
        for k in range(5):
            f = k / 4
            pts.append(P(HEAD_C[0] + HS * (0.395 - 0.085 * f), HEAD_C[1] + HS * (-0.026 + 0.050 * f * f),
                         HS * (0.116 + 0.004 * f)))
        loft(mb, pts, [(0.006 * HS, 0.010 * HS)] * 5, 4, 'ink', 1.0, 0.0, n0=LEFT)

    # crest: three small cream feathers on top of the head, flicking up and curling back
    # (cream with an ink edge, so they show on a black bird)
    with mb.part('tufts'):
        for i, (ang, L, side_off) in enumerate(((110, 0.20 * HS, -0.035 * HS), (88, 0.26 * HS, 0.0), (66, 0.21 * HS, 0.035 * HS))):
            a = math.radians(ang)
            dr = FWD * math.cos(a) + UP * math.sin(a)
            s0 = H + dr * (HEAD_R * 0.90) + LEFT * side_off
            c1 = s0 + UP * (L * 0.75) + FWD * (0.02 - 0.02 * i)
            e = s0 + UP * (L * 0.80) - FWD * (L * 0.70) + LEFT * (side_off * 1.5)
            pts = [bez(s0, s0 + dr * 0.05, c1, e, k / 7) for k in range(8)]
            rad = [(0.010 * HS, w_ * HS) for w_ in (0.018, 0.030, 0.038, 0.040, 0.036, 0.030, 0.020, 0.010)]
            loft(mb, pts, rad, 6, 'tuft', 1.0, 0.65, n0=LEFT, tip1=e + (e - pts[-2]).normalized() * 0.02,
                 reg='plume', s_vals={'rings': [k / 7 * 0.96 for k in range(8)]})

    # legs: hip (inside body), knee (just under the body), ankle bending back, foot; two toes
    with mb.part('legs'):
        for side in (1, -1):
            w = LEG_W * side
            J = [P(-0.03, 1.40, w), P(0.05, 1.04, w), P(-0.15, 0.55, w), P(0.00, 0.07, w)]
            chain(mb, J, [0.070, 0.048, 0.046, 0.036], [2, 6, 6], 10, 'leg', ow=0.75, reg='legs')
            for (fw, L, r0, r1) in ((-0.012, 0.25, 0.040, 0.020), (0.07, 0.16, 0.033, 0.016)):
                tj = [P(-0.02, 0.05, w), P(0.09 * L / 0.25, 0.032, w + side * fw * 0.6),
                      P(L, 0.026, w + side * fw)]
                tipv = P(L + 0.03, 0.018, w + side * fw * 1.1)
                chain(mb, tj, [r0, (r0 + r1) / 2 + 0.004, r1], [1, 2], 8, 'leg', gap=0.02,
                      ow=0.7, tip1=tipv, reg='legs')

    # tail plume: a bushy fountain of cream plumes from a spread base on the rump, arching
    # back and drooping at the tips, so from behind it reads as a mop of feathers
    with mb.part('plume'):
        BACK = -FWD
        spec = [  # (base across, base up, spread angle deg, elevation deg, length, droop, half width)
            (-0.13, 0.00, -62, 30, 0.70, 0.40, 0.085), (0.13, 0.00, 62, 30, 0.70, 0.40, 0.085),
            (-0.08, 0.05, -34, 42, 0.80, 0.36, 0.090), (0.08, 0.05, 34, 42, 0.80, 0.36, 0.090),
            (0.00, 0.08, 0, 50, 0.84, 0.30, 0.095),
            (-0.05, 0.12, -16, 62, 0.58, 0.22, 0.075), (0.05, 0.12, 16, 62, 0.58, 0.22, 0.075),
            (-0.16, -0.08, -88, 22, 0.56, 0.36, 0.070), (0.16, -0.08, 88, 22, 0.56, 0.36, 0.070),
            (-0.10, -0.04, -48, 24, 0.66, 0.46, 0.080), (0.10, -0.04, 48, 24, 0.66, 0.46, 0.080),
        ]
        for (bw_, bv, al, el, L, droop, hmax) in spec:
            base = P(-0.93, 1.80 + bv, bw_)
            a, e = math.radians(al), math.radians(el)
            rad_dir = UP * math.cos(a) + LEFT * math.sin(a)
            dr = (BACK * math.cos(e) + rad_dir * math.sin(e)).normalized()
            tg = (-UP * math.sin(a) + LEFT * math.cos(a)).normalized()
            nrm = dr.cross(tg).normalized()
            pts, rad = [], []
            n = 10
            for i in range(n):
                s = i / (n - 1) * 0.96
                pts.append(base + dr * (L * s) - UP * (droop * s * s))
                hw = 1.35 * hmax * interp([(0, 0.25), (0.3, 0.70), (0.62, 1.0), (0.85, 0.85), (0.96, 0.42)], s)
                rad.append((hw * 0.30, hw))
            tip = base + dr * L - UP * droop
            loft(mb, pts, rad, 6, 'plume', 1.0, 0.8, n0=nrm, tip1=tip, reg='plume')

    # folded wings: a teardrop pressed onto each side of the body, behind the rider's legs
    with mb.part('wings'):
        for side in (1, -1):
            c, s = math.cos(WING_ROT), math.sin(WING_ROT)
            pts, rad = [], []
            n = 14
            for i in range(n):
                x = -0.97 + 1.94 * i / (n - 1)
                h, t = wing_shape(x)
                pts.append(P(WING_C[0] + WING_A * x * c, WING_C[1] + WING_A * x * s, 0.0))
                rad.append((max(h, 0.01), max(t, 0.004)))
            nrm = P(-s, c, 0.0)
            v0, v1 = loft(mb, pts, rad, 10, 'tint_feather', SHADE_WING, 0.8, n0=nrm, reg='wing',
                          tip0=P(WING_C[0] - WING_A * c, WING_C[1] - WING_A * s),
                          tip1=P(WING_C[0] + WING_A * c, WING_C[1] + WING_A * s))
            for vi in range(v0, v1):
                co = mb.v[vi]
                u, v, l = -co.y, co.z, co.x
                bw = body_half_w(u, v)
                mb.v[vi] = P(u, v, side * (bw - 0.006 + l * side))

    # a painted-ink line round each wing (the hull outline cannot draw inside the silhouette)
    with mb.part('wing ink'):
        for side in (1, -1):
            pts = []
            for k in range(28):
                th = 2 * math.pi * k / 28
                x = math.cos(th)
                y = WING_B * math.sin(th) * (1 - 0.30 * max(0.0, -x) ** 2)
                u, v = wing_uv(x, y)
                pts.append(P(u, v, side * (body_half_w(u, v) + 0.003)))
            loft(mb, pts, [(0.008, 0.013)] * 28, 4, 'ink', 1.0, 0.0, n0=LEFT * side, closed=True)

    # feather cards: a skirt of loose feathers on the lower flanks and rump, and long
    # primaries off each wing tip, so the outline is feathered rather than a balloon
    with mb.part('feather cards'):
        for side in (1, -1):
            for k, u in enumerate(np.linspace(0.58, -0.70, 9)):
                u = float(u)
                phi = side * math.radians(116 + 6 * (k % 2))
                b = body_point(u, phi, -0.004)
                nrm = body_normal(u, phi)
                down = (body_point(u, phi + side * 0.05) - body_point(u, phi - side * 0.05)).normalized()
                back = (body_point(u - 0.03, phi) - body_point(u + 0.03, phi)).normalized()
                L = 0.27 + 0.04 * math.sin(k * 1.7)
                card(mb, b, down * 0.80 + back * 0.60, nrm, L, 0.17, 0.035, 'tint_feather',
                     SHADE_SKIRT, bend=side * 0.10 * ((k % 3) - 1))
            # wing primaries
            for k, (dv, L) in enumerate(((0.02, 0.42), (-0.05, 0.40), (-0.12, 0.36), (-0.19, 0.31))):
                u0 = WING_C[0] - WING_A * 0.62
                v0 = WING_C[1] - WING_A * 0.62 * math.sin(WING_ROT) + dv
                w0 = body_half_w(u0, v0) + wing_protrusion(u0, v0) - 0.004
                b = P(u0, v0, side * w0)
                nrm = (LEFT * side + FWD * -0.25).normalized()
                ang = math.radians(-10 - 9 * k)
                dirv = -FWD * math.cos(ang) + UP * math.sin(ang)
                card(mb, b, dirv, nrm, L, 0.12, 0.05, 'tint_feather', SHADE_PRIMARY, ow=0.6)
        for k, ph in enumerate((140, 165, 195, 220)):
            phi = math.radians(ph)
            u = -0.80
            b = body_point(u, phi, -0.004)
            nrm = body_normal(u, phi)
            back = (body_point(u - 0.03, phi) - body_point(u + 0.03, phi)).normalized()
            down = (body_point(u, phi + 0.05) - body_point(u, phi - 0.05)).normalized()
            card(mb, b, back * 0.8 + (down if ph < 180 else -down) * 0.35, nrm, 0.30, 0.17,
                 0.03, 'tint_feather', SHADE_SKIRT)
    return mb

# ---------------------------------------------------------------- kit
SADDLE_DU = float(ARGS[ARGS.index('--du') + 1]) if '--du' in ARGS else 0.0   # round 3: the saddle's shift forward
SEAT_U0, SEAT_L, SEAT_W = -0.09 + SADDLE_DU, 0.25, 0.20
CLOTH_U0, CLOTH_HL, CLOTH_PHI = -0.08 + SADDLE_DU, 0.33, math.radians(86)


def build_saddle():
    """Saddle cloth over the back and down both sides (under the rider's legs), a leather
    seat with a raised cantle and pommel, and a girth strap round the belly."""
    mb = MB()

    def cloth_pt(x, y, extra):
        u, phi = CLOTH_U0 + CLOTH_HL * x, (CLOTH_PHI + math.radians(16) * (1 - x * x)) * y
        p0 = body_point(u, phi, 0.0)
        wp = wing_protrusion(u, p0.z)
        return body_point(u, phi, 0.004 + wp + extra)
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
        u = 0.10
        n = 24
        pts = [body_point(u, 2 * math.pi * k / n, 0.010 + 0.016 * (math.cos(2 * math.pi * k / n) > 0.2))
               for k in range(n)]
        loft(mb, pts, [(0.042, 0.007)] * n, 4, 'strap', 1.0, 0.6, n0=FWD, closed=True, reg='strap')
    return mb, seat_top


def build_goggles():
    mb = MB()
    H = P(*HEAD_C)
    with mb.part('cups+lenses'):
        for side in (1, -1):
            d = eye_dir(side)
            prof = [(r * HK, z * HK) for r, z in
                    ((0.104, 0.205), (0.130, 0.205), (0.137, 0.255), (0.133, 0.272), (0.115, 0.276), (0.104, 0.264))]
            revolve(mb, H, d, prof, 18, 'brass', 1.0, 0.8, reg='brass')
            spheroid(mb, H + d * (0.264 * HK), d, UP, 0.010 * HS, 0.108 * HK, 0.108 * HK, 4, 18, 'lens', 1.0, 0.0,
                     reg='lens')
    with mb.part('strap'):
        dl, dr = eye_dir(1), eye_dir(-1)
        n_ = dl.cross(dr).normalized()
        e1 = (dl + dr).normalized()
        e2 = n_.cross(e1).normalized()
        al = math.acos(max(-1.0, min(1.0, dl.dot(e1))))
        sq = lambda th: (math.copysign(abs(math.cos(th)) ** 0.5, math.cos(th)),
                         math.copysign(abs(math.sin(th)) ** 0.5, math.sin(th)))

        def arc(t0, t1, n, hh):
            pts = []
            for k in range(n):
                th = t0 + (t1 - t0) * k / (n - 1)
                e = e1 * math.cos(th) + e2 * math.sin(th)
                pts.append(H + e * (head_r_along(e) + 0.012))
            loft(mb, pts, [(hh, 0.011)] * n, 4, 'strap', 1.0, 0.6, n0=n_, profile=sq, reg='strap')
        arc(al + 0.36, 2 * math.pi - al - 0.36, 22, 0.034)     # round the back of the head
        arc(-al + 0.36, al - 0.36, 6, 0.018)                   # bridge over the beak root
    return mb


def build_scarf():
    mb = MB()
    q = neck_at(SCARF_T)
    C = P(q.x, q.y)
    tq = neck_tan(SCARF_T)
    T = P(tq.x, tq.y).normalized()
    rn, rb = neck_radii(SCARF_T)              # front-back and side half-widths of the neck here
    back = (-FWD - T * (-FWD).dot(T)).normalized()
    side = T.cross(back).normalized()
    gap = 0.022
    with mb.part('band'):
        n = 24
        pts = [C + back * ((rn + gap) * math.cos(2 * math.pi * k / n)) + side * ((rb + gap) * math.sin(2 * math.pi * k / n))
               + T * (0.012 * math.sin(3 * 2 * math.pi * k / n)) for k in range(n)]
        loft(mb, pts, [(0.075, 0.032)] * n, 8, 'tint_kit', 1.0, 0.8, n0=T, closed=True, reg='scarf')
    knot = C + back * (rn + gap + 0.040) - T * 0.02
    with mb.part('knot'):
        spheroid(mb, knot, back, T, 0.050, 0.062, 0.068, 6, 10, 'tint_kit', SHADE_KIT_TAIL, 0.8, reg='scarf')

    def bw(u, v, c):                           # a point `c` outside the body's flank
        return body_half_w(u, v) + c

    with mb.part('tails'):
        # round 3: two tails leave the knot on the bird's left, drop over the shoulder and hang
        # down the flank in front of the rider's knee, swept back by the wind at the ends
        for s_, path, w0, ph in ((1, [(0.66, 2.22, 0.19), (0.62, 2.06, 0.29), (0.58, 1.90, bw(0.58, 1.90, 0.07)),
                                      (0.55, 1.74, bw(0.55, 1.74, 0.07)), (0.51, 1.58, bw(0.51, 1.58, 0.07)),
                                      (0.45, 1.42, bw(0.45, 1.42, 0.075))],
                                 0.15, 0.0),
                                (1, [(0.67, 2.19, 0.23), (0.64, 2.04, 0.34), (0.61, 1.90, bw(0.61, 1.90, 0.10)),
                                     (0.58, 1.76, bw(0.58, 1.76, 0.10)), (0.53, 1.64, bw(0.53, 1.64, 0.10)),
                                     (0.47, 1.54, bw(0.47, 1.54, 0.10))], 0.12, 1.7)):
            ctrl = [knot] + [P(u, v, w * s_) for (u, v, w) in path]
            n = 18
            pts = catmull(ctrl, n)
            for k in range(1, n):
                f = k / (n - 1)
                pts[k] = pts[k] + FWD * (-0.05 * math.sin(math.pi * 2.2 * f + ph) * f) \
                    + LEFT * (s_ * 0.030 * math.sin(math.pi * 1.6 * f + 0.6 + ph) * f)
            rad = [(0.009, w0 * (1 - 0.35 * k / (n - 1)) / 2 + 0.010) for k in range(n)]
            tip = pts[-1] + (pts[-1] - pts[-2]).normalized() * 0.06
            # the ribbon stands on edge (its face to the side), with a gentle flutter twist
            loft(mb, pts, rad, 6, 'tint_kit', SHADE_KIT_TAIL, 0.7, n0=LEFT * s_, tip1=tip, reg='scarf',
                 twist=lambda i: 0.40 * math.sin(i * 0.6 + ph) * min(1.0, 1.6 * i / n),
                 profile=lambda th: (math.cos(th), math.copysign(abs(math.sin(th)) ** 0.5, math.sin(th))))
    return mb, C

# ---------------------------------------------------------------- painting (numpy)
def fft_noise(h, w, sy, sx, rng, ang=0.0):
    """Periodic smooth noise, unit std. sx, sy: spatial sigma (px) along and across `ang`."""
    n = rng.standard_normal((h, w)).astype(np.float32)
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    ca, sa = math.cos(ang), math.sin(ang)
    fa, fb = fx * ca + fy * sa, -fx * sa + fy * ca
    G = np.exp(-2 * math.pi ** 2 * ((fa * sx) ** 2 + (fb * sy) ** 2))
    out = np.fft.irfft2(np.fft.rfft2(n) * G, s=(h, w)).astype(np.float32)
    return out / (out.std() + 1e-9)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def stamp(cv, cx, cy, ppx, ppy, d, La, Wb, tone=1.0, shadow=0.45, sh_off=0.025, sh_grow=0.018,
          rim=0.06, barbs=0.05, barb_p=0.03, shaft=0.0, base_dark=0.12, wrap=True):
    """Paint one feather (an ellipse in metres) into canvas cv[y, x] (grey multiplier).
    (cx, cy) centre in px, ppx/ppy pixels per metre, d = unit (dx, dy) tip direction in metres."""
    H, W = cv.shape
    R = La + sh_off + sh_grow + 0.01
    x0, x1 = int(math.floor(cx - R * ppx)), int(math.ceil(cx + R * ppx)) + 1
    y0, y1 = int(math.floor(cy - R * ppy)), int(math.ceil(cy + R * ppy)) + 1
    xs = np.arange(max(x0, 0), min(x1, W))
    if len(xs) == 0:
        return
    ys = np.arange(y0, y1)
    if not wrap:
        ys = ys[(ys >= 0) & (ys < H)]
        if len(ys) == 0:
            return
    yi = ys % H
    DX = ((xs - cx) / ppx)[None, :]
    DY = ((ys - cy) / ppy)[:, None]
    dx, dy = d
    a = DX * dx + DY * dy
    b = -DX * dy + DY * dx
    blk = cv[np.ix_(yi, xs)]
    aa = 1.2 / min(ppx, ppy)                      # anti-alias width in metres
    m = min(La, Wb)
    # cast shadow on what lies beneath, just past the tip edge
    if shadow > 0:
        e2 = np.sqrt(((a - sh_off) / (La + sh_grow)) ** 2 + (b / (Wb + sh_grow * 0.6)) ** 2)
        sa = np.clip((1 - e2) * (m + sh_grow) / 0.022, 0, 1)
        blk = blk * (1 - shadow * sa)
    e = np.sqrt((a / La) ** 2 + (b / Wb) ** 2)
    dist = (1 - e) * m                            # roughly metres inside the edge
    alpha = np.clip(dist / aa + 0.5, 0, 1)
    g = np.clip((a / La + 1) / 2, 0, 1)           # 0 base .. 1 tip
    val = tone * (1 - base_dark + base_dark * g)
    val = val + rim * np.clip(1 - dist / 0.028, 0, 1) * (a > 0) * (dist > 0)
    if barbs > 0:
        val = val * (1 + barbs * np.sin(2 * math.pi * (np.abs(b) * 0.9 - a * 0.55) / barb_p))
    if shaft > 0:
        val = val * (1 - shaft * np.clip(1 - np.abs(b) / 0.007, 0, 1) * (a < La * 0.55))
    blk = blk * (1 - alpha) + val * alpha
    cv[np.ix_(yi, xs)] = blk


def paint_body(rng):
    W, H = REGS['body'][3], REGS['body'][4]
    cv = np.full((H, W), 0.93, np.float32)
    Lb = U_FRONT - U_BACK
    ppx = W / Lb
    st = []
    for r, xm in enumerate(np.arange(0.03, Lb + 0.12, 0.165)):
        s = min(xm / Lb, 0.995)
        C = max(body_circ(U_FRONT - Lb * s), 0.25)
        n = max(5, int(round(C / 0.215)))
        off = 0.5 * (r % 2)
        for k in range(n):
            t = (k + off + rng.uniform(-0.10, 0.10)) / n
            st.append((xm + rng.uniform(-0.015, 0.015), t % 1.0, C))
    # back and low feathers first: the ones in front and above overlap them
    st.sort(key=lambda q: -(q[0] + 0.6 * abs(q[1] - 0.5) * q[2]))
    for xm, t, C in st:
        s = xm / Lb
        ppy = H / C
        down = 0.0 if abs(t - 0.5) < 0.03 else (-1.0 if t < 0.5 else 1.0)
        ang = math.radians(24) * down
        d = (math.cos(ang), math.sin(ang))
        k = 0.72 if (s < 0.10 or s > 0.90) else 1.0
        stamp(cv, xm * ppx, t * H, ppx, ppy, d, 0.150 * k * rng.uniform(0.92, 1.08),
              0.128 * k * rng.uniform(0.92, 1.08), tone=rng.uniform(0.95, 1.02), shadow=0.46,
              rim=0.07, barbs=0.045, barb_p=0.032, shaft=0.10, base_dark=0.10)
    # soften the poles (the loft pinches there) into fine down
    down = np.full((H, W), 0.95, np.float32)
    for k in range(700):
        x = rng.uniform(0, W)
        if 0.10 * W < x < 0.90 * W:
            continue
        stamp(down, x, rng.uniform(0, H), ppx, H / 0.9, (1.0, 0.0), 0.03, 0.025, tone=rng.uniform(0.95, 1.01),
              shadow=0.18, sh_off=0.008, sh_grow=0.006, rim=0.03, barbs=0.0, base_dark=0.04)
    sx = (np.arange(W) + 0.5) / W
    f = (smoothstep(0.03, 0.10, sx) * (1 - smoothstep(0.90, 0.97, sx)))[None, :]
    cv = cv * f + down * (1 - f)
    # painted shading: darker belly, a lighter rim along the top, brush strokes
    t = (np.arange(H) + 0.5) / H
    top = 1 - np.abs(t - 0.5) * 2                 # 1 on the top line, 0 on the belly
    shade = 0.84 + 0.16 * smoothstep(0.05, 0.75, top) + 0.05 * np.exp(-((t - 0.5) / 0.045) ** 2)
    cv *= shade[:, None]
    cv *= 1 + 0.035 * fft_noise(H, W, 1.2, 9.0, rng, ang=0.35)
    cv *= 1 + 0.025 * fft_noise(H, W, 6.0, 6.0, rng)
    return np.clip(cv, 0.0, 1.0)


def paint_neck(rng, radius=None):
    radius = radius or neck_circ
    W, H = REGS['neck'][3], REGS['neck'][4]
    cv = np.full((H, W), 0.96, np.float32)
    pts = [neck_at(k / 100) for k in range(101)]
    Ln = sum((b - a).length for a, b in zip(pts, pts[1:])) + 0.18
    ppx = W / Ln
    st = []
    xm = 0.0
    r = 0
    while xm < Ln + 0.05:
        tn = min(xm / Ln, 1.0)
        C = radius(tn)
        big = max(0.0, 1 - tn / 0.16)
        step = 0.048 + 0.07 * big
        n = max(8, int(round(C / (0.055 + 0.07 * big))))
        off = 0.5 * (r % 2)
        for k in range(n):
            st.append((xm + rng.uniform(-0.008, 0.008), ((k + off + rng.uniform(-0.15, 0.15)) / n) % 1.0, C, big))
        xm += step
        r += 1
    for xm, t, C, big in st:                      # base first: higher feathers lie over lower ones
        ppy = H / C
        stamp(cv, xm * ppx, t * H, ppx, ppy, (-1.0, 0.0), (0.038 + 0.09 * big) * rng.uniform(0.9, 1.1),
              (0.032 + 0.07 * big) * rng.uniform(0.9, 1.1), tone=rng.uniform(0.96, 1.02),
              shadow=0.24 + 0.2 * big, sh_off=0.012 + 0.012 * big, sh_grow=0.008 + 0.01 * big,
              rim=0.04, barbs=0.03, barb_p=0.018, base_dark=0.06)
    cv *= 1 + 0.03 * fft_noise(H, W, 1.0, 6.0, rng)
    return np.clip(cv, 0.0, 1.0)


def paint_head(rng):
    W, H = REGS['head'][3], REGS['head'][4]
    cv = np.full((H, W), 0.97, np.float32)
    # x: back pole -> front pole (0.58 m), y: round the head (~1.7 m at the middle)
    ppx, ppy = W / (0.58 * HS), H / (1.7 * HS)
    for k in range(420):
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        stamp(cv, x, y, ppx, ppy, (-1.0, 0.0), 0.032 * rng.uniform(0.8, 1.2), 0.027 * rng.uniform(0.8, 1.2),
              tone=rng.uniform(0.95, 1.02), shadow=0.30, sh_off=0.010, sh_grow=0.008, rim=0.04,
              barbs=0.0, base_dark=0.06)
    cv *= 1 + 0.025 * fft_noise(H, W, 2.0, 2.0, rng)
    return np.clip(cv, 0.0, 1.0)


def paint_wing(rng):
    """Half canvas over (s: back 0 .. front 1, h: top edge 0 .. bottom edge 1), mirrored."""
    W, H2 = REGS['wing'][3], REGS['wing'][4] // 2
    cv = np.full((H2, W), 0.94, np.float32)
    ppx, ppy = W / (2 * WING_A), H2 / 0.52
    # long flight feathers at the back, layered, lowest first
    for k, h in enumerate(np.linspace(0.92, 0.12, 6)):
        x = (0.30 + 0.03 * (k % 2)) * W
        stamp(cv, x, h * H2, ppx, ppy, (-math.cos(0.20), math.sin(0.20)), 0.26 * rng.uniform(0.95, 1.05), 0.062,
              tone=rng.uniform(0.95, 1.0), shadow=0.50, sh_off=0.02, sh_grow=0.012, rim=0.07,
              barbs=0.05, barb_p=0.025, shaft=0.22, base_dark=0.18, wrap=False)
    # coverts: two rows of rounded feathers over the primaries' roots
    for row, (xs_, La, Wb, n) in enumerate(((0.64, 0.085, 0.070, 6), (0.80, 0.060, 0.055, 7))):
        for k in range(n):
            h = (k + 0.5 + 0.5 * (row % 2) - 0.25) / n
            stamp(cv, xs_ * W + rng.uniform(-6, 6), h * H2, ppx, ppy, (-math.cos(0.25), math.sin(0.25)),
                  La, Wb, tone=rng.uniform(0.96, 1.02), shadow=0.45, sh_off=0.016, sh_grow=0.010,
                  rim=0.07, barbs=0.035, barb_p=0.022, base_dark=0.10, wrap=False)
    h = (np.arange(H2) + 0.5) / H2
    edge = np.clip(1 - np.minimum(h, 1 - h) / 0.14, 0, 1)
    cv *= (1 - 0.45 * edge ** 1.5)[:, None]
    cv *= (0.92 + 0.08 * (1 - h))[:, None]
    cv *= 1 + 0.03 * fft_noise(H2, W, 1.0, 8.0, rng)
    cv = np.clip(cv, 0.0, 1.0)
    return np.concatenate([cv, cv[::-1]], axis=0)


def paint_card(rng):
    """One loose feather: x base -> tip, y across. Grey."""
    W, H = REGS['card'][3], REGS['card'][4]
    x = ((np.arange(W) + 0.5) / W)[None, :]
    y = ((np.arange(H) + 0.5) / H * 2 - 1)[:, None]
    ay = np.abs(y)
    v = 0.78 + 0.22 * smoothstep(0.0, 0.55, x)
    v = v * (1 + 0.07 * np.sin(2 * math.pi * (ay * 1.6 - x * 1.1) * 9 + 1.5 * fft_noise(H, W, 3, 3, rng)))
    v = v * (1 - 0.30 * np.clip(1 - ay / 0.05, 0, 1) * (x < 0.92))       # shaft
    v = v * (1 - 0.38 * smoothstep(0.72, 1.0, ay))                     # edges
    v = v * (1 - 0.30 * smoothstep(0.90, 1.0, x))                      # tip
    v = v + 0.05 * np.exp(-((ay - 0.45) / 0.18) ** 2) * x
    return np.clip(v * (1 + 0.02 * fft_noise(H, W, 2, 2, rng)), 0, 1).astype(np.float32)


def paint_plume(rng):
    """Cream plumes in colour: x base -> tip, y round the flattened loft (q = sin(2 pi t))."""
    W, H = REGS['plume'][3], REGS['plume'][4]
    x = ((np.arange(W) + 0.5) / W)[None, :]
    t = ((np.arange(H) + 0.5) / H)[:, None]
    q = np.abs(np.sin(2 * math.pi * t))           # 0 at the face centres, 1 at the edges
    n = fft_noise(H, W, 2.0, 2.0, rng)
    strands = 0.5 + 0.5 * np.sin(2 * math.pi * (q * 5.0 - x * 3.0) * 2.2 + 1.2 * n)
    v = 0.50 + 0.42 * strands
    v = v + 0.20 * smoothstep(0.3, 1.0, x) * (1 - q)
    v = v * (1 - 0.22 * smoothstep(0.75, 1.0, q))
    v = v * (1 - 0.25 * np.clip(1 - q / 0.08, 0, 1) * (x < 0.9))         # quill
    v = v * (0.80 + 0.20 * smoothstep(0.0, 0.25, x))
    v = np.clip(v, 0, 1)
    hi, lo = np.array(hexlin('#fffaf0')), np.array(hexlin('#c9b2c4'))
    return (lo[None, None, :] + (hi - lo)[None, None, :] * v[:, :, None]).astype(np.float32)


def paint_legs(rng):
    """Scaly skin in colour: x hip -> foot, y round the leg (0 = front)."""
    W, H = REGS['legs'][3], REGS['legs'][4]
    Ll, C = 1.45, 0.30
    ppx, ppy = W / Ll, H / C
    X = (np.arange(W)[None, :] + 0.5) / ppx
    Y = (np.arange(H)[:, None] + 0.5) / ppy
    # reticulate scales: jittered-grid cells, borders where the two nearest centres tie
    cs = 0.032
    gx, gy = int(math.ceil(Ll / cs)) + 2, int(round(C / cs))
    jit = rng.uniform(0.15, 0.85, (gy, gx, 2))
    d1 = np.full((H, W), 9.0, np.float32)
    d2 = np.full((H, W), 9.0, np.float32)
    ix, iy = (X // cs).astype(int), (Y // cs).astype(int)
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            cx_ = ix + ox
            cy_ = iy + oy
            jx = jit[cy_ % gy, np.clip(cx_, 0, gx - 1), 0]
            jy = jit[cy_ % gy, np.clip(cx_, 0, gx - 1), 1]
            px, py = (cx_ + jx) * cs, (cy_ + jy) * cs
            dy_ = np.minimum(np.abs(Y - py), C - np.abs(Y - py))
            dd = np.sqrt((X - px) ** 2 + dy_ ** 2).astype(np.float32)
            d2 = np.where(dd < d1, d1, np.minimum(d2, dd))
            d1 = np.minimum(d1, dd)
    border = np.clip(1 - (d2 - d1) / 0.006, 0, 1)
    v = 1.0 - 0.26 * border + 0.05 * (1 - np.clip(d1 / (cs * 0.6), 0, 1))
    # big transverse plates down the front of the shin and foot
    t = (np.arange(H)[:, None] + 0.5) / H
    front = np.clip(1 - np.minimum(t, 1 - t) / 0.16, 0, 1) > 0
    xs = X + 0.25 * np.minimum(t, 1 - t) ** 2 * 3
    plate = (xs % 0.048) / 0.048
    pl = 1.0 - 0.32 * np.clip(1 - plate / 0.16, 0, 1) + 0.05 * plate
    shin = (X > 0.40)
    v = np.where(front & shin, pl, v)
    v = v * (1 - 0.18 * np.exp(-((X - 0.37) / 0.05) ** 2) - 0.15 * np.exp(-((X - 0.92) / 0.05) ** 2))
    v = v * (1 + 0.04 * fft_noise(H, W, 3, 3, rng))
    base = np.array(hexlin('#f3ab90'))
    dark = np.array(hexlin('#b9645a'))
    v = np.clip(v, 0, 1.05)[:, :, None]
    return np.clip(dark + (base - dark) * (v - 0.6) / 0.4, 0, 1).astype(np.float32)


def paint_beak(rng):
    W, H = REGS['beak'][3], REGS['beak'][4]
    x = ((np.arange(W) + 0.5) / W)[None, :, None]
    t = ((np.arange(H) + 0.5) / H)[:, None, None]
    c0, c1, c2 = (np.array(hexlin(h))[None, None, :] for h in ('#e58a2c', '#f6b13d', '#ffd36e'))
    col = np.where(x < 0.5, c0 + (c1 - c0) * (x / 0.5), c1 + (c2 - c1) * ((x - 0.5) / 0.5))
    under = np.exp(-((t - 0.5) / 0.16) ** 2)
    col = col * (1 - 0.16 * under)
    col = col * (1 + 0.05 * fft_noise(H, W, 1.0, 10.0, rng)[:, :, None])
    nos = np.zeros((H, W), np.float32)
    for tc in (0.10, 0.90):
        nos = np.maximum(nos, np.clip(1 - np.sqrt(((x[:, :, 0] - 0.22) / 0.05) ** 2 + ((t[:, :, 0] - tc) / 0.03) ** 2), 0, 1))
    col = col * (1 - 0.6 * np.clip(nos * 3, 0, 1)[:, :, None])
    return np.clip(col, 0, 1).astype(np.float32)


def paint_eye(rng):
    W, H = REGS['eye'][3], REGS['eye'][4]
    x = ((np.arange(W) + 0.5) / W)[None, :, None]
    c = np.array(hexlin('#fbf8f1'))[None, None, :]
    return np.repeat(np.clip(c * (0.80 + 0.20 * smoothstep(0.0, 0.6, x)), 0, 1), H, axis=0).astype(np.float32)


def paint_kit(rng):
    A = ATLAS['kit']
    atlas = np.ones((A, A, 3), np.float32)

    def put(reg, img):
        _, x0, y0, w, h = REGS[reg]
        if img.ndim == 2:
            img = np.repeat(img[:, :, None], 3, axis=2)
        atlas[y0:y0 + h, x0:x0 + w] = img
    # saddle cloth (grey, tinted by the kit colour): x along the bird, y round it
    _, _, _, W, H = REGS['cloth']
    x = ((np.arange(W) + 0.5) / W * 2 - 1)[None, :]
    y = ((np.arange(H) + 0.5) / H * 2 - 1)[:, None]
    ay, ax = np.abs(y), np.abs(x)
    v = np.full((H, W), 0.93, np.float32)
    v = np.where((ay > 0.50) & (ay < 0.60), 0.74, v)                    # two stripes
    v = np.where((ay > 0.84) | (ax > 0.88), 0.70, v)                     # hem
    v = np.where(((ay > 0.80) & (ay < 0.84) & (ax < 0.88)) | ((ax > 0.84) & (ax < 0.88) & (ay < 0.84)), 1.0, v)
    v = v * (1 + 0.06 * fft_noise(H, W, 1.0, 14.0, rng, ang=math.pi / 2))  # folds hanging down the sides
    v = v * (1 + 0.025 * np.sin((np.arange(W)[None, :] + np.arange(H)[:, None]) * 1.3)
             * np.sin((np.arange(W)[None, :] - np.arange(H)[:, None]) * 1.3))  # weave
    v = v * (1 - 0.10 * smoothstep(0.3, 1.0, ay))
    put('cloth', np.clip(v, 0, 1))
    # scarf: soft folds along its length
    _, _, _, W, H = REGS['scarf']
    t = ((np.arange(H) + 0.5) / H)[:, None]
    v = 0.92 + 0.07 * fft_noise(H, W, 1.2, 10.0, rng)
    v = v * (1 - 0.10 * np.abs(np.sin(2 * math.pi * t)))
    put('scarf', np.clip(v, 0, 1))
    # leather seat: grain, darker edges, stitching
    _, _, _, W, H = REGS['leather']
    x = ((np.arange(W) + 0.5) / W * 2 - 1)[None, :]
    y = ((np.arange(H) + 0.5) / H * 2 - 1)[:, None]
    g = 1 + 0.08 * fft_noise(H, W, 1.5, 1.5, rng) + 0.04 * fft_noise(H, W, 6, 6, rng)
    edge = smoothstep(0.80, 1.0, np.maximum(np.abs(x), np.abs(y)))
    g = g * (1 - 0.30 * edge)
    base = np.array(hexlin('#74462a'))[None, None, :]
    col = base * g[:, :, None]
    st = ((np.abs(np.abs(y) - 0.74) < 0.035) & (np.abs(x) < 0.74) & ((np.arange(W)[None, :] // 5) % 2 == 0)) | \
         ((np.abs(np.abs(x) - 0.74) < 0.02) & (np.abs(y) < 0.74) & ((np.arange(H)[:, None] // 3) % 2 == 0))
    col = np.where(st[:, :, None], np.array(hexlin('#e3c08f'))[None, None, :], col)
    put('leather', np.clip(col, 0, 1))
    # brass: bright bands on the rim, darker inside
    _, _, _, W, H = REGS['brass']
    k = ((np.arange(H) + 0.5) / H)[:, None, None]
    c0, c1 = np.array(hexlin('#9a6526')), np.array(hexlin('#ffe2a0'))
    band = np.exp(-((k - 0.42) / 0.10) ** 2) + 0.5 * np.exp(-((k - 0.72) / 0.06) ** 2)
    col = c0 + (c1 - c0) * np.clip(0.35 + 0.65 * band, 0, 1)
    col = np.repeat(col, W, axis=1) * (1 + 0.05 * fft_noise(H, W, 2, 6, rng)[:, :, None])
    put('brass', np.clip(col, 0, 1))
    # strap: dark leather with a stitched edge
    _, _, _, W, H = REGS['strap']
    t = ((np.arange(H) + 0.5) / H)[:, None]
    col = np.array(hexlin('#5b3a24'))[None, None, :] * (1 + 0.07 * fft_noise(H, W, 1, 5, rng))[:, :, None]
    sth = (np.abs(np.abs(np.sin(2 * math.pi * t)) - 0.75) < 0.06) & ((np.arange(W)[None, :] // 4) % 2 == 0)
    col = np.where(sth[:, :, None], np.array(hexlin('#c9a070'))[None, None, :], col)
    put('strap', np.clip(col, 0, 1))
    _, x0, y0, W, H = REGS['lens']
    atlas[y0:y0 + H, x0:x0 + W] = np.array(hexlin('#bfe6ff'))
    return atlas


def srgb_encode(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def save_atlas(arr, path):
    """arr: (h, w, 3) linear, row 0 = bottom (UV v = 0). Written 8-bit sRGB."""
    h, w, _ = arr.shape
    rgba = np.ones((h, w, 4), np.float32)
    rgba[:, :, :3] = srgb_encode(arr)
    im = bpy.data.images.new(os.path.basename(path), w, h, alpha=False)
    im.pixels.foreach_set(rgba.ravel())
    im.filepath_raw = path
    im.file_format = 'PNG'
    im.save()
    bpy.data.images.remove(im)
    log('wrote', os.path.relpath(path, HERE), '%dx%d' % (w, h))


def paint_atlases():
    global BODY_DETAIL_MEAN
    rng = np.random.default_rng(20261129)
    A = ATLAS['bird']
    atlas = np.ones((A, A, 3), np.float32)

    def put(reg, img):
        _, x0, y0, w, h = REGS[reg]
        if img.ndim == 2:
            img = np.repeat(img[:, :, None], 3, axis=2)
        atlas[y0:y0 + h, x0:x0 + w] = img
    body = paint_body(rng)
    BODY_DETAIL_MEAN = float(body.mean())
    put('body', body)
    # the neck is painted twice: once with round 2's radii and thrown away, so that the shared
    # random stream reaches every later region exactly as in round 2; then for real, on its own copy
    st = rng.bit_generator.state
    paint_neck(rng, lambda t: 2 * math.pi * interp(NECK_R2, t))
    rng_n = np.random.default_rng()
    rng_n.bit_generator.state = st
    put('neck', paint_neck(rng_n))
    put('head', paint_head(rng))
    put('wing', paint_wing(rng))
    put('card', paint_card(rng))
    put('plume', paint_plume(rng))
    put('legs', paint_legs(rng))
    put('beak', paint_beak(rng))
    put('eye', paint_eye(rng))
    kit = paint_kit(rng)
    pb, pk = os.path.join(HERE, 'nostrich_atlas.png'), os.path.join(HERE, 'nostrich_kit_atlas.png')
    save_atlas(atlas, pb)
    save_atlas(kit, pk)
    means = {k: float(atlas[REGS[k][2]:REGS[k][2] + REGS[k][4], REGS[k][1]:REGS[k][1] + REGS[k][3]].mean())
             for k in ('body', 'neck', 'head', 'wing', 'card')}
    log('detail means (linear):', {k: round(v, 3) for k, v in means.items()})
    with open(os.path.join(HERE, 'tint.json'), 'w') as f:
        json.dump({'body_detail_mean': round(BODY_DETAIL_MEAN, 4), 'region_means': means,
                   'rule': 'tint_feather factor = linear(colour) / body_detail_mean',
                   'shades': {'neck_head': SHADE_NECK, 'body': SHADE_BODY, 'wing': SHADE_WING,
                              'lid': SHADE_LID, 'brow': SHADE_BROW, 'skirt': SHADE_SKIRT,
                              'primaries': SHADE_PRIMARY}}, f, indent=1)
    return pb, pk

# ---------------------------------------------------------------- materials
MAT_DEF = {
    'tint_feather': dict(col=None, vc=True, tex='bird'),
    'tint_kit': dict(col=hexlin(KIT_COLOUR), vc=True, tex='kit'),
    'leg': dict(col=(1, 1, 1), tex='bird'), 'beak': dict(col=(1, 1, 1), tex='bird'),
    'eye_white': dict(col=(1, 1, 1), tex='bird'), 'pupil': dict(col=hexlin('#24182b'), flat=True),
    'plume': dict(col=(1, 1, 1), tex='bird'), 'tuft': dict(col=hexlin('#fff2d8'), tex='bird'),
    'leather': dict(col=(1, 1, 1), tex='kit'), 'brass': dict(col=(1, 1, 1), tex='kit'),
    'strap': dict(col=(1, 1, 1), tex='kit'), 'lens': dict(col=hexlin('#bfe6ff'), alpha=0.28),
    'ground': dict(col=hexlin('#ead3a4')),
    'outline': dict(col=hexlin('#1d1322'), flat=True), 'ink': dict(col=hexlin('#1d1322'), flat=True),
    'hull_skip': dict(col=(0, 0, 0), alpha=0.0, flat=True), 'label': dict(col=hexlin('#2a2030'), flat=True),
}
MATS, IMAGES = {}, {}
# toon bands: (Shader to RGB level at which a band starts, multiplier). Lighter than round 1's
# (0.60, 0.84, 1.0) for the brighter, easier-to-read look.
BANDS = [(0.0, (0.76, 0.74, 0.84)), (0.30, (0.91, 0.90, 0.95)), (0.62, (1.0, 1.0, 1.0))]


def make_materials():
    MAT_DEF['tint_feather']['col'] = feather_factor(BIRD_COLOUR)
    for name in MAT_DEF:
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        m.use_backface_culling = True
        MATS[name] = m
    MATS['outline'].use_backface_culling_shadow = True
    for k in ('lens', 'hull_skip'):
        MATS[k].surface_render_method = 'BLENDED'
    MATS['hull_skip'].use_backface_culling_shadow = True


def set_tint(name, rgb):
    MAT_DEF[name]['col'] = tuple(rgb)
    n = MATS[name].node_tree.nodes.get('tint')
    if n:
        n.outputs[0].default_value = (*rgb, 1)


def toon_ramp(nt, colour_socket):
    N, Lk = nt.nodes.new, nt.links.new
    dif = N('ShaderNodeBsdfDiffuse')
    s2r = N('ShaderNodeShaderToRGB')
    ramp = N('ShaderNodeValToRGB')
    ramp.color_ramp.interpolation = 'CONSTANT'
    els = ramp.color_ramp.elements
    while len(els) < len(BANDS):
        els.new(0.5)
    for e, (pos, c) in zip(els, BANDS):
        e.position = pos
        e.color = (*c, 1)
    Lk(dif.outputs[0], s2r.inputs[0]); Lk(s2r.outputs['Color'], ramp.inputs['Fac'])
    mul = N('ShaderNodeMix'); mul.data_type = 'RGBA'; mul.blend_type = 'MULTIPLY'
    mul.inputs['Factor'].default_value = 1.0
    Lk(colour_socket, mul.inputs[6]); Lk(ramp.outputs['Color'], mul.inputs[7])
    em = N('ShaderNodeEmission')
    Lk(mul.outputs[2], em.inputs['Color'])
    return em.outputs[0]


def material_mode(mode):
    """'toon' (atlas x tint x shade x bands, emission) or 'export' (Principled: atlas x factor)."""
    for name, d in MAT_DEF.items():
        m = MATS[name]
        nt = m.node_tree
        nt.nodes.clear()
        N, Lk = nt.nodes.new, nt.links.new
        out = N('ShaderNodeOutputMaterial')
        col = d['col']
        alpha = d.get('alpha')
        tex = None
        if d.get('tex'):
            tex = N('ShaderNodeTexImage')
            tex.image = IMAGES[d['tex']]
            tex.interpolation = 'Linear'
        if mode == 'export':
            b = N('ShaderNodeBsdfPrincipled')
            b.inputs['Roughness'].default_value = 0.6
            if tex is not None and tuple(col) != (1, 1, 1):
                mx = N('ShaderNodeMix'); mx.data_type = 'RGBA'; mx.blend_type = 'MULTIPLY'
                mx.inputs['Factor'].default_value = 1.0
                Lk(tex.outputs['Color'], mx.inputs[6])
                mx.inputs[7].default_value = (*col, 1)
                Lk(mx.outputs[2], b.inputs['Base Color'])
            elif tex is not None:
                Lk(tex.outputs['Color'], b.inputs['Base Color'])
            else:
                b.inputs['Base Color'].default_value = (*col, 1)
            if alpha is not None:
                b.inputs['Alpha'].default_value = alpha
            Lk(b.outputs[0], out.inputs['Surface'])
            continue
        rgb = N('ShaderNodeRGB'); rgb.name = 'tint'; rgb.outputs[0].default_value = (*col, 1)
        colour = rgb.outputs[0]
        if tex is not None:
            mt = N('ShaderNodeMix'); mt.data_type = 'RGBA'; mt.blend_type = 'MULTIPLY'
            mt.inputs['Factor'].default_value = 1.0
            Lk(colour, mt.inputs[6]); Lk(tex.outputs['Color'], mt.inputs[7])
            colour = mt.outputs[2]
        if d.get('vc'):
            vc = N('ShaderNodeVertexColor'); vc.layer_name = 'shade'
            mul = N('ShaderNodeMix'); mul.data_type = 'RGBA'; mul.blend_type = 'MULTIPLY'
            mul.inputs['Factor'].default_value = 1.0
            Lk(colour, mul.inputs[6]); Lk(vc.outputs['Color'], mul.inputs[7])
            colour = mul.outputs[2]
        if d.get('flat'):
            em = N('ShaderNodeEmission')
            Lk(colour, em.inputs['Color'])
            surf = em.outputs[0]
        else:
            surf = toon_ramp(nt, colour)
        if alpha is not None:
            tr = N('ShaderNodeBsdfTransparent')
            mx = N('ShaderNodeMixShader')
            mx.inputs[0].default_value = alpha
            Lk(tr.outputs[0], mx.inputs[1]); Lk(surf, mx.inputs[2])
            surf = mx.outputs[0]
        Lk(surf, out.inputs['Surface'])

# ---------------------------------------------------------------- objects
OUTLINED = []
KIT_MB = {}


def orient_shells(bm):
    """Flip any closed shell whose signed volume is negative (thin slabs can fool recalc)."""
    bm.faces.ensure_lookup_table()
    seen = set()
    for f0 in bm.faces:
        if f0.index in seen:
            continue
        shell, stack = [], [f0]
        seen.add(f0.index)
        while stack:
            f = stack.pop()
            shell.append(f)
            for e in f.edges:
                for g in e.link_faces:
                    if g.index not in seen:
                        seen.add(g.index); stack.append(g)
        if any(len(e.link_faces) != 2 for f in shell for e in f.edges):
            continue
        vol = 0.0
        for f in shell:
            vs = [v.co for v in f.verts]
            for i in range(1, len(vs) - 1):
                vol += vs[0].dot(vs[i].cross(vs[i + 1]))
        if vol < 0:
            bmesh.ops.reverse_faces(bm, faces=shell)


def make_obj(name, mb, parent=None, origin=Vector((0, 0, 0)), outline=True, ow_scale=1.0):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v - origin) for v in mb.v], [], mb.f)
    me.update()
    for mname in mb.mats:
        me.materials.append(MATS[mname])
    me.polygons.foreach_set('material_index', mb.fm)
    ca = me.color_attributes.new('shade', 'FLOAT_COLOR', 'CORNER')
    cols = np.zeros((len(me.loops), 4), dtype=np.float32)
    uvs = np.zeros((len(me.loops), 2), dtype=np.float32)
    for p in me.polygons:
        s = mb.fs[p.index]
        cols[p.loop_start:p.loop_start + p.loop_total] = (s, s, s, 1.0)
        uvs[p.loop_start:p.loop_start + p.loop_total] = mb.fuv[p.index]
    ca.data.foreach_set('color', cols.ravel())
    me.color_attributes.active_color = ca
    me.color_attributes.render_color_index = 0
    uvl = me.uv_layers.new(name='UVMap')
    uvl.data.foreach_set('uv', uvs.ravel())
    bm = bmesh.new(); bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    orient_shells(bm)
    bm.to_mesh(me); bm.free()
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(70))
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    if parent:
        ob.parent = parent
    ob.location = origin if parent is None else Vector((0, 0, 0))
    if outline:
        vg = ob.vertex_groups.new(name='outline')
        byw = {}
        for i, w in enumerate(mb.vw):
            byw.setdefault(round(w * ow_scale, 3), []).append(i)
        for w, ids in byw.items():
            vg.add(ids, w, 'REPLACE')
        nbase = len(me.materials)
        for mname in mb.mats:
            me.materials.append(MATS['hull_skip' if MAT_DEF[mname].get('alpha') else 'outline'])
        add_hull(ob, nbase, 'outline')
    return ob


def add_hull(ob, offset, vgroup=None, thick=None):
    md = ob.modifiers.new('outline', 'SOLIDIFY')
    md.thickness = thick if thick is not None else OUTLINE
    md.offset = 1.0
    md.use_flip_normals = True
    md.use_rim = False
    md.use_quality_normals = True
    md.material_offset = offset
    if vgroup:
        md.vertex_group = vgroup
        md.thickness_vertex_group = 0.0
    OUTLINED.append(ob)


def empty(name, loc, parent):
    e = bpy.data.objects.new(name, None)
    e.empty_display_type = 'ARROWS'
    e.empty_display_size = 0.12
    bpy.context.scene.collection.objects.link(e)
    e.parent = parent
    e.location = loc
    return e


def mesh_tris(ob):
    return sum(len(p.vertices) - 2 for p in ob.data.polygons)

# ---------------------------------------------------------------- rider (fit checks only)
def import_rider(a_sad):
    """Import the real rider asset (read only), pose it with its Ride clip, give it the same
    toon bands and outline. Returns (rig, mesh object)."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=RIDER_GLB)
    new = [o for o in bpy.data.objects if o not in before]
    for o in new:
        if o.name.startswith('Icosphere'):
            bpy.data.objects.remove(o)
    rig = next(o for o in bpy.data.objects if o.type == 'ARMATURE' and o.name.startswith('rig'))
    mesh = next(o for o in bpy.data.objects if o.type == 'MESH' and o.parent == rig)
    act = bpy.data.actions.get('Ride')
    if rig.animation_data is None:
        rig.animation_data_create()
    rig.animation_data.action = act
    rig.parent = a_sad
    rig.matrix_parent_inverse = Matrix.Identity(4)
    rig.location = (0, 0, 0)
    rig.rotation_mode = 'XYZ'
    rig.rotation_euler = (0, 0, 0)
    rig.scale = (RIDER_SCALE,) * 3
    # toon look with the rider's own base colour texture
    m = mesh.data.materials[0]
    img = next(n.image for n in m.node_tree.nodes if n.type == 'TEX_IMAGE')
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    tx = nt.nodes.new('ShaderNodeTexImage'); tx.image = img
    nt.links.new(toon_ramp(nt, tx.outputs['Color']), out.inputs['Surface'])
    m.use_backface_culling = True
    mesh.data.materials.append(MATS['outline'])
    add_hull(mesh, 1, None, OUTLINE * 0.9)
    return rig, mesh


def remove_rider(rig, mesh):
    imgs = [n.image for m in mesh.data.materials if m and m.node_tree for n in m.node_tree.nodes
            if n.type == 'TEX_IMAGE' and n.image]
    mats = [m for m in mesh.data.materials if m and m.name not in MATS]
    if mesh in OUTLINED:
        OUTLINED.remove(mesh)
    me, arm = mesh.data, rig.data
    bpy.data.objects.remove(mesh)
    bpy.data.objects.remove(rig)
    bpy.data.meshes.remove(me)
    bpy.data.armatures.remove(arm)
    for m in mats:
        bpy.data.materials.remove(m)
    for im in imgs:
        if im.name not in [i.name for i in IMAGES.values()]:
            bpy.data.images.remove(im)
    for a in list(bpy.data.actions):
        bpy.data.actions.remove(a)
    bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)


def rider_verts(mesh, frame):
    bpy.context.scene.frame_set(frame)
    dg = bpy.context.evaluated_depsgraph_get()
    ev = mesh.evaluated_get(dg)
    m = ev.to_mesh()
    mw = mesh.matrix_world
    vs = [mw @ v.co for v in m.vertices]
    tris = [tuple(p.vertices) for p in m.polygons]
    ev.to_mesh_clear()
    return vs, tris


def part_bvh(ob, ranges=None):
    me, mw = ob.data, ob.matrix_world
    verts = [mw @ v.co for v in me.vertices]
    if ranges is None:
        polys = [tuple(p.vertices) for p in me.polygons]
    else:
        polys = [tuple(me.polygons[i].vertices) for a, b in ranges for i in range(a, b)]
    return BVHTree.FromPolygons(verts, polys)


RAY = Vector((0.267, 0.534, 0.802)).normalized()


def is_inside(bvh, v):
    """Ray parity against one closed shell (or several that do not overlap)."""
    n, o = 0, v.copy()
    for _ in range(32):
        loc, nrm, idx, d = bvh.ray_cast(o, RAY)
        if loc is None:
            break
        n += 1
        o = loc + RAY * 1e-5
    return n % 2 == 1


def depths(bvh, vs, maxd=0.25):
    """Penetration depth (distance to the surface) of each point that is inside the shell."""
    out = []
    for v in vs:
        loc, nrm, idx, d = bvh.find_nearest(v, maxd)
        if loc is not None and is_inside(bvh, v):
            out.append(d)
    return out


def fit_rider(rig, mesh, bird, bird_mb, kit):
    """Seat the rider: lower it onto the saddle until the seat contact is 6 mm at the bottom of
    the Ride clip's bob, then measure every penetration, the hands' distance to the neck and the
    scarf's clearance over every frame of the clip."""
    rig.location = (0, 0, 0)
    bpy.context.view_layer.update()
    act = rig.animation_data.action
    f0, f1 = int(act.frame_range[0]), int(act.frame_range[1])
    hz = {}
    for f in range(f0, f1):
        bpy.context.scene.frame_set(f)
        hz[f] = (rig.matrix_world @ rig.pose.bones['hips'].head).z
    low, high = min(hz, key=hz.get), max(hz, key=hz.get)
    frames_ = (low, high)
    base = {f: rider_verts(mesh, f)[0] for f in frames_}
    seat = [part_bvh(kit['kit_saddle'], KIT_MB['kit_saddle'].franges[k]) for k in ('cloth', 'seat', 'girth')] + \
        [part_bvh(bird, bird_mb.franges['body'])]
    mesh.modifiers['outline'].show_viewport = False
    lo, hi = 0.0, 0.6
    for _ in range(22):
        dz = 0.5 * (lo + hi)
        off = Vector((0, 0, dz))
        worst = 0.0
        for f in frames_:
            for b in seat:
                dd = depths(b, [v + off for v in base[f]])
                worst = max([worst] + dd)
        if worst > 0.006:
            lo = dz
        else:
            hi = dz
    dz = round(hi + 0.0005, 3)
    rig.location = (0, 0, dz)
    bpy.context.view_layer.update()
    report = {'rider_scale': RIDER_SCALE, 'hips_above_anchor': dz, 'frames_checked': [f0, f1 - 1],
              'seat_solved_at_frame': low, 'hips_bob_in_clip_m': round(hz[high] - hz[low], 4), 'parts': {}}
    frames_ = list(range(f0, f1))
    checks = {k: part_bvh(bird, r) for k, r in bird_mb.franges.items()
              if k in ('body', 'neck', 'head', 'wings', 'feather cards', 'plume', 'legs')}
    for k in ('kit_saddle', 'kit_scarf', 'kit_goggles'):
        for pn, r in KIT_MB[k].franges.items():
            checks[k + ':' + pn] = part_bvh(kit[k], r)
    worst = {}
    for f in frames_:
        vs, tris = rider_verts(mesh, f)
        for k, b in checks.items():
            dd = depths(b, vs)
            if '--debug' in ARGS and dd and max(dd) > 0.003:
                deep = []
                for v in vs:
                    loc, nrm, idx, d_ = b.find_nearest(v, 0.25)
                    if loc is not None and d_ > 0.003 and is_inside(b, v):
                        deep.append((round(d_, 3), tuple(round(x, 3) for x in v)))
                deep.sort(reverse=True)
                log('DEBUG', k, 'frame', f, len(deep), deep[:3], deep[-1:])
            n = sum(1 for x in dd if x > 0.003)
            w = max(dd) if dd else 0.0
            c = worst.setdefault(k, [0, 0.0])
            c[0] = max(c[0], n); c[1] = max(c[1], w)
        # how close the legs come to the body and wings (outside)
        hz = (rig.matrix_world @ rig.pose.bones['hips'].head).z
        legs = [v for v in vs if v.z < hz - 0.28]
        for k in ('body', 'wings'):
            cl = min(checks[k].find_nearest(v, 2.0)[3] for v in legs)
            report.setdefault('leg_clearance_m', {}).setdefault(k, []).append(round(cl, 3))
        # hands to the neck: the hand bones' vertices
        pb = rig.pose.bones
        rbv = BVHTree.FromPolygons(vs, tris)
        for side in ('L', 'R'):
            hb = pb['hand.' + side]
            a = rig.matrix_world @ hb.head
            b = rig.matrix_world @ hb.tail
            seg = b - a
            hv = [v for v in vs if (v - (a + seg * max(0, min(1, (v - a).dot(seg) / seg.length_squared)))).length < 0.13]
            dmin = 9.0
            for v in hv:
                loc, nrm, idx, d = checks['neck'].find_nearest(v, 1.0)
                if loc is not None:
                    dmin = min(dmin, d if (v - loc).dot(nrm) > 0 else -d)
            report.setdefault('hand_to_neck_m', {}).setdefault(side, []).append(round(dmin, 3))
            if f == f0:
                cen = sum(hv, Vector()) / len(hv)
                loc, nrm, idx, d = checks['neck'].find_nearest(cen, 1.0)
                report.setdefault('hand_debug_uvw', {})[side] = {
                    'hand_centroid': [round(-cen.y, 3), round(cen.z, 3), round(cen.x, 3)],
                    'nearest_neck': [round(-loc.y, 3), round(loc.z, 3), round(loc.x, 3)], 'dist': round(d, 3)}
        # scarf clearance to the rider's surface
        sv = [kit['kit_scarf'].matrix_world @ v.co for v in kit['kit_scarf'].data.vertices]
        cl = min((rbv.find_nearest(v, 2.0)[3], tuple(round(x, 2) for x in v)) for v in sv)
        report.setdefault('scarf_clearance_m', []).append(round(cl[0], 3))
        report.setdefault('scarf_closest_at', []).append(cl[1])
    mesh.modifiers['outline'].show_viewport = True
    for k in ('scarf_clearance_m',):
        report[k] = min(report[k])
    report['scarf_closest_at'] = report['scarf_closest_at'][0]
    report['hand_to_neck_m'] = {sd: [min(v), max(v)] for sd, v in report['hand_to_neck_m'].items()}
    report['leg_clearance_m'] = {k: min(v) for k, v in report['leg_clearance_m'].items()}
    report['parts'] = {k: {'verts_inside_over_3mm': v[0], 'max_depth_m': round(v[1], 4)} for k, v in worst.items()}
    return report

# ---------------------------------------------------------------- scene, cameras, rendering
def setup_scene():
    sc = bpy.context.scene
    sc.render.engine = 'BLENDER_EEVEE_NEXT'
    sc.eevee.taa_render_samples = 16
    if hasattr(sc.eevee, 'use_raytracing'):
        sc.eevee.use_raytracing = False
    sc.view_settings.view_transform = 'Standard'
    sc.view_settings.look = 'None'
    sc.render.image_settings.file_format = 'PNG'
    sc.render.image_settings.color_mode = 'RGB'
    sc.render.film_transparent = False
    w = bpy.data.worlds.new('world'); sc.world = w
    w.use_nodes = True
    lp = w.node_tree.nodes.new('ShaderNodeLightPath')
    amb = w.node_tree.nodes.new('ShaderNodeBackground')
    amb.inputs[0].default_value = (1, 1, 1, 1); amb.inputs[1].default_value = 0.30
    vis = w.node_tree.nodes.new('ShaderNodeBackground')
    vis.inputs[0].default_value = (*hexlin('#f4ecdc'), 1); vis.inputs[1].default_value = 1.0
    mx = w.node_tree.nodes.new('ShaderNodeMixShader')
    w.node_tree.links.new(lp.outputs['Is Camera Ray'], mx.inputs[0])
    w.node_tree.links.new(amb.outputs[0], mx.inputs[1])
    w.node_tree.links.new(vis.outputs[0], mx.inputs[2])
    w.node_tree.links.new(mx.outputs[0], w.node_tree.nodes['World Output'].inputs[0])
    cam_d = bpy.data.cameras.new('cam')
    cam = bpy.data.objects.new('cam', cam_d); sc.collection.objects.link(cam); sc.camera = cam
    sun_d = bpy.data.lights.new('sun', 'SUN')
    sun_d.energy = 1.25
    sun_d.angle = math.radians(1.0)
    sun_d.use_shadow = True
    sun = bpy.data.objects.new('sun', sun_d); sc.collection.objects.link(sun)
    gm = MB()
    gm.mat('ground')
    r = 14.0
    ring = [gm.vert(Vector((r * math.cos(a), r * math.sin(a), -0.002)), 0.0)
            for a in [2 * math.pi * k / 32 for k in range(32)]]
    gm.face(ring, 0, 1.0)
    g = make_obj('ground', gm, outline=False)
    return cam, sun, g


def aim(cam, sun, target, yaw_deg, elev_deg, dist, ortho=None, lens=50):
    """Camera on a circle around target. yaw 0 = looking at the bird's right side (head to screen
    right), 90 = from the front, 270 = from behind."""
    y, e = math.radians(yaw_deg), math.radians(elev_deg)
    d = Vector((-math.cos(y) * math.cos(e), -math.sin(y) * math.cos(e), math.sin(e)))
    cam.location = target + d * dist
    q = (-d).to_track_quat('-Z', 'Y')
    cam.rotation_euler = q.to_euler()
    if ortho:
        cam.data.type = 'ORTHO'; cam.data.ortho_scale = ortho
    else:
        cam.data.type = 'PERSP'; cam.data.lens = lens
    cam.data.clip_end = 100
    light_cam = Vector((-0.55, -0.75, -0.45)).normalized()
    sun.rotation_euler = (q.to_matrix() @ light_cam).to_track_quat('-Z', 'Y').to_euler()


def render(path, rx, ry):
    sc = bpy.context.scene
    sc.render.resolution_x, sc.render.resolution_y = rx, ry
    sc.render.resolution_percentage = 100
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    log('rendered', os.path.relpath(path, HERE), '%dx%d' % (rx, ry))


def outlines(on):
    for ob in OUTLINED:
        ob.modifiers['outline'].show_render = on
        ob.modifiers['outline'].show_viewport = on


def label(cam, text, ortho):
    cu = bpy.data.curves.new('label', 'FONT')
    cu.body = text
    cu.align_x = 'CENTER'
    cu.size = ortho * 0.062
    ob = bpy.data.objects.new('label', cu)
    bpy.context.scene.collection.objects.link(ob)
    ob.data.materials.append(MATS['label'])
    ob.parent = cam
    ob.location = (0, -ortho * 0.465, -3.0)
    ob.visible_shadow = False
    return ob

# ---------------------------------------------------------------- image sheets (numpy, no PIL)
def load_png(path):
    im = bpy.data.images.load(path)
    w, h = im.size
    a = np.empty(w * h * 4, dtype=np.float32)
    im.pixels.foreach_get(a)
    bpy.data.images.remove(im)
    return a.reshape(h, w, 4)[::-1, :, :3].copy()     # top row first


def save_png(arr, path):
    h, w, _ = arr.shape
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = np.clip(arr, 0, 1)
    im = bpy.data.images.new('sheet', w, h, alpha=False)
    im.pixels.foreach_set(rgba[::-1].ravel())
    im.filepath_raw = path
    im.file_format = 'PNG'
    im.save()
    bpy.data.images.remove(im)
    log('wrote', os.path.relpath(path, HERE), '%dx%d' % (w, h))


def resize(a, W, H):
    h, w, c = a.shape
    S = np.zeros((h + 1, w + 1, c), dtype=np.float64)
    S[1:, 1:] = a.cumsum(0).cumsum(1)
    ys = np.linspace(0, h, H + 1).astype(int); xs = np.linspace(0, w, W + 1).astype(int)
    y0, x0 = ys[:-1], xs[:-1]
    y1, x1 = np.maximum(ys[1:], y0 + 1), np.maximum(xs[1:], x0 + 1)
    tot = S[y1][:, x1] - S[y0][:, x1] - S[y1][:, x0] + S[y0][:, x0]
    return (tot / ((y1 - y0)[:, None, None] * (x1 - x0)[None, :, None])).astype(np.float32)


def nearest(a, k):
    return np.repeat(np.repeat(a, k, axis=0), k, axis=1)


def grid(ims, cols, gap=6, bg=(1, 1, 1)):
    ims = [load_png(p) if isinstance(p, str) else p for p in ims]
    h = max(i.shape[0] for i in ims)
    w = max(i.shape[1] for i in ims)
    rows = (len(ims) + cols - 1) // cols
    out = np.empty((rows * h + (rows + 1) * gap, cols * w + (cols + 1) * gap, 3), dtype=np.float32)
    out[:] = bg
    for i, im in enumerate(ims):
        r, c = divmod(i, cols)
        y, x = gap + r * (h + gap), gap + c * (w + gap)
        out[y:y + im.shape[0], x:x + im.shape[1]] = im
    return out


def figure_px(cam, obs, res):
    """Projected height in pixels of the given objects' evaluated vertices."""
    from bpy_extras.object_utils import world_to_camera_view
    sc = bpy.context.scene
    dg = bpy.context.evaluated_depsgraph_get()
    ys = []
    for ob in obs:
        ev = ob.evaluated_get(dg)
        m = ev.to_mesh()
        mw = ob.matrix_world
        for v in list(m.vertices)[::3]:
            ys.append(world_to_camera_view(sc, cam, mw @ v.co).y)
        ev.to_mesh_clear()
    return (max(ys) - min(ys)) * res

# ---------------------------------------------------------------- GLB check
def check_glb(path):
    with open(path, 'rb') as f:
        data = f.read()
    magic, _, _ = struct.unpack('<III', data[:12])
    assert magic == 0x46546C67, 'not a GLB'
    clen, _ = struct.unpack('<II', data[12:20])
    js = json.loads(data[20:20 + clen])
    nodes = {n.get('name'): n for n in js['nodes']}
    for need in ('nostrich', 'nostrich_body', 'anchor_head', 'anchor_eyes', 'anchor_neck',
                 'anchor_saddle', 'kit_saddle', 'kit_goggles', 'kit_scarf'):
        assert need in nodes, 'GLB lacks node ' + need
    mats = [m['name'] for m in js['materials']]
    assert 'outline' not in mats, 'outline material leaked into GLB'
    assert 'tint_feather' in mats and 'tint_kit' in mats
    assert len(js.get('images', [])) == 2, 'expected the two atlases embedded, got %s' % js.get('images')
    assert all('bufferView' in im for im in js['images']), 'images not embedded'
    fm = js['materials'][mats.index('tint_feather')]
    pbr = fm['pbrMetallicRoughness']
    assert 'baseColorTexture' in pbr, 'tint_feather lacks its atlas'
    assert 'baseColorFactor' in pbr, 'tint_feather lacks the tint factor'
    fi = mats.index('tint_feather')
    body_mesh = js['meshes'][nodes['nostrich_body']['mesh']]
    prim = [p for p in body_mesh['primitives'] if p.get('material') == fi]
    assert prim and 'COLOR_0' in prim[0]['attributes'], 'feather primitive lacks COLOR_0'
    assert 'TEXCOORD_0' in prim[0]['attributes'], 'feather primitive lacks TEXCOORD_0'
    log('GLB ok: %d nodes; materials %s; images %s; tint_feather factor %s' % (
        len(js['nodes']), mats, [im.get('name') for im in js['images']],
        [round(x, 3) for x in pbr['baseColorFactor']]))
    return js

# ---------------------------------------------------------------- main
def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    os.makedirs(TILES, exist_ok=True)
    pb, pk = paint_atlases()
    log('body detail mean %.4f -> tint factor = linear(colour) / %.4f' % (BODY_DETAIL_MEAN, BODY_DETAIL_MEAN))
    if TEX_ONLY:
        return
    for k, p in (('bird', pb), ('kit', pk)):
        IMAGES[k] = bpy.data.images.load(p)
    make_materials()
    material_mode('toon')
    cam, sun, ground = setup_scene()

    root = bpy.data.objects.new('nostrich', None)
    bpy.context.scene.collection.objects.link(root)
    bird_mb = build_bird()
    bird = make_obj('nostrich_body', bird_mb, parent=root)

    H = P(*HEAD_C)
    d = Vector(EYE_DIR).normalized()
    eyes_mid = H + FWD * (EYE_DIST * d.x) + UP * (EYE_DIST * d.y)
    a_head = empty('anchor_head', H + UP * (HEAD_R * 0.97), bird)
    a_eyes = empty('anchor_eyes', eyes_mid, bird)
    sad_mb, seat_top = build_saddle()
    scarf_mb, neck_pt = build_scarf()
    a_neck = empty('anchor_neck', neck_pt, bird)
    a_sad = empty('anchor_saddle', seat_top, bird)
    gog_mb = build_goggles()
    kit = {
        'kit_saddle': make_obj('kit_saddle', sad_mb, parent=a_sad, origin=a_sad.location),
        'kit_goggles': make_obj('kit_goggles', gog_mb, parent=a_eyes, origin=a_eyes.location),
        'kit_scarf': make_obj('kit_scarf', scarf_mb, parent=a_neck, origin=a_neck.location),
    }
    kit['kit_goggles'].visible_shadow = False
    KIT_MB.update({'kit_saddle': sad_mb, 'kit_goggles': gog_mb, 'kit_scarf': scarf_mb})
    bpy.context.view_layer.update()
    if '--debug' in ARGS:
        for ob in [bird] + list(kit.values()):
            me = ob.data
            vol = 0.0
            for p in me.polygons:
                vs = [me.vertices[i].co for i in p.vertices]
                for i in range(1, len(vs) - 1):
                    vol += vs[0].dot(vs[i].cross(vs[i + 1]))
            top = max(me.polygons, key=lambda p: p.center.z)
            log('DEBUG vol', ob.name, round(vol / 6, 4), 'top normal', tuple(round(x, 2) for x in top.normal),
                'mw', tuple(round(x, 3) for x in ob.matrix_world.translation))

    log('--- triangle counts (base meshes; the preview outline is not counted) ---')
    nb = mesh_tris(bird)
    cards = bird_mb.parts.get('feather cards', 0)
    log('nostrich_body: %d tris (%d bird + %d feather cards), %d verts' % (nb, nb - cards, cards, len(bird.data.vertices)))
    for k, v in bird_mb.parts.items():
        log('    %-14s %5d' % (k, v))
    tri_report = {'nostrich_body': nb, 'bird_without_cards': nb - cards, 'feather_cards': cards,
                  'parts': dict(bird_mb.parts)}
    for k, ob in kit.items():
        n = mesh_tris(ob)
        tri_report[k] = n
        tri_report[k + '_parts'] = dict({'kit_saddle': sad_mb, 'kit_goggles': gog_mb, 'kit_scarf': scarf_mb}[k].parts)
        log('%s: %d tris %s' % (k, n, tri_report[k + '_parts']))
    assert nb - cards <= 8000, 'bird over budget'
    assert cards <= 2000, 'feather cards over budget'
    for k in kit:
        assert tri_report[k] <= 1000, k + ' over budget'
    with open(os.path.join(HERE, 'tri_counts.json'), 'w') as f:
        json.dump(tri_report, f, indent=1)

    # GLB: bird, anchors, kit; Principled with the atlases, shade as COLOR_0, no outline, no rider
    material_mode('export')
    bpy.ops.object.select_all(action='DESELECT')
    for ob in [root, bird, a_head, a_eyes, a_neck, a_sad] + list(kit.values()):
        ob.select_set(True)
    glb = os.path.join(HERE, 'nostrich_round3.glb')
    bpy.ops.export_scene.gltf(filepath=glb, export_format='GLB', use_selection=True,
                              export_apply=False, export_vertex_color='ACTIVE',
                              export_yup=True, export_extras=True, export_materials='EXPORT',
                              export_image_format='AUTO')
    check_glb(glb)
    material_mode('toon')

    # the real rider, seated and measured (only when NOSTRICH_RIDER_GLB points at one)
    rig = rmesh = None
    if HAVE_RIDER:
        rig, rmesh = import_rider(a_sad)
        fit = fit_rider(rig, rmesh, bird, bird_mb, kit)
        sw = a_sad.matrix_world.translation
        fit['anchor_saddle_blender'] = [round(x, 4) for x in sw]
        fit['anchor_saddle_gltf_yup'] = [round(sw.x, 4), round(sw.z, 4), round(-sw.y, 4)]
        fit['rider_root_in_anchor_gltf_yup'] = [0.0, fit['hips_above_anchor'], 0.0]
        for nm, e in (('anchor_neck', a_neck), ('anchor_eyes', a_eyes), ('anchor_head', a_head)):
            t = e.matrix_world.translation
            fit[nm + '_gltf_yup'] = [round(t.x, 4), round(t.z, 4), round(-t.y, 4)]
        log('rider fit:', json.dumps(fit, indent=1))
        with open(os.path.join(HERE, 'rider_fit.json'), 'w') as f:
            json.dump(fit, f, indent=1)
    else:
        log('note: NOSTRICH_RIDER_GLB not set or not a file; skipping the rider fit check, rider_fit.png and distance.png')
    bpy.context.scene.frame_set(0)
    if FIT_ONLY:
        return

    # ---------------- renders
    if HAVE_RIDER:
        rig.hide_render = rmesh.hide_render = True
    target = Vector((0, -0.03, 1.80))
    ORTHO = 4.3
    finals = []
    outlines(True)
    hero = os.path.join(HERE, 'hero_3q.png')
    aim(cam, sun, Vector((0, -0.15, 1.75)), 152, 10, 8.2, lens=55)     # round 1's hero camera
    render(hero, 1024, 1024)
    finals.append('hero_3q.png')
    if os.path.exists(ROUND1_HERO) and os.path.exists(ROUND2_HERO):
        r1, r2, r3 = load_png(ROUND1_HERO), load_png(ROUND2_HERO), load_png(hero)
        save_png(grid([resize(r1, 640, 640), resize(r2, 640, 640), resize(r3, 640, 640)], 3, gap=8),
                 os.path.join(HERE, 'compare_r1_r2_r3.png'))
        finals.append('compare_r1_r2_r3.png')

    if not QUICK:
        paths = []
        for k in range(8):
            aim(cam, sun, target, k * 45, 10, 14, ortho=ORTHO)
            p = os.path.join(TILES, 'toon_%d.png' % k)
            render(p, 512, 512)
            paths.append(p)
        save_png(grid(paths, 4), os.path.join(HERE, 'turntable_toon.png'))
        finals.append('turntable_toon.png')
        paths = []
        for name, hx in [('Purple', '#8e4dc4'), ('Orange', '#f08a24'), ('Teal', '#1fa39a'),
                         ('Red', '#e04848'), ('Blue', '#3d7be0'), ('Green', '#5bb04a'),
                         ('Pink', '#ec6fb0'), ('Black', '#3a3440')]:
            set_tint('tint_feather', feather_factor(hx))
            aim(cam, sun, target + Vector((0, 0, -0.12)), 150, 10, 14, ortho=ORTHO + 0.35)
            lb = label(cam, name, ORTHO + 0.35)
            p = os.path.join(TILES, 'colour_%s.png' % name.lower())
            render(p, 512, 512)
            bpy.data.objects.remove(lb)
            paths.append(p)
        set_tint('tint_feather', feather_factor(BIRD_COLOUR))
        save_png(grid(paths, 4), os.path.join(HERE, 'colour_sheet.png'))
        finals.append('colour_sheet.png')

    if HAVE_RIDER:
        # rider fit: side, front, 3/4, close-up of the legs against the body
        rig.hide_render = rmesh.hide_render = False
        paths = []
        for nm, args in (('side', dict(target=Vector((0, -0.10, 1.85)), yaw=0, elev=0, dist=14, ortho=4.4)),
                         ('front', dict(target=Vector((0, 0, 1.85)), yaw=90, elev=4, dist=14, ortho=4.4)),
                         ('3q', dict(target=Vector((0, -0.1, 1.85)), yaw=150, elev=12, dist=8.6, lens=50)),
                         ('back', dict(target=Vector((0, 0, 1.85)), yaw=270, elev=10, dist=14, ortho=4.4)),
                         ('close', dict(target=P(0.10, 1.85, 0.36), yaw=200, elev=6, dist=2.3, lens=45, noscarf=True)),
                         ('close_front', dict(target=P(0.10, 1.85, 0.30), yaw=118, elev=-4, dist=2.4, lens=45,
                                              noscarf=True))):
            kit['kit_scarf'].hide_render = bool(args.get('noscarf'))
            aim(cam, sun, args['target'], args['yaw'], args['elev'], args['dist'], ortho=args.get('ortho'),
                lens=args.get('lens', 50))
            p = os.path.join(TILES, 'fit_%s.png' % nm)
            render(p, 640, 640)
            paths.append(p)
        kit['kit_scarf'].hide_render = False
        save_png(grid(paths, 3), os.path.join(HERE, 'rider_fit.png'))
        finals.append('rider_fit.png')

        # distance: chase camera behind and above, figure 128 and 256 px tall, rendered at that size
        obs = [bird, rmesh] + list(kit.values())
        tgt = Vector((0, 0.1, 1.95))
        dist = 7.0
        for _ in range(3):
            aim(cam, sun, tgt, 276, 15, dist, lens=35)
            bpy.context.view_layer.update()
            hpx = figure_px(cam, obs, 256)
            dist *= hpx / 128
        log('distance camera %.2f m from the bird, figure %.1f px at 256' % (dist, hpx))
        aim(cam, sun, tgt, 276, 15, dist, lens=35)
        p128, p256 = os.path.join(TILES, 'dist_128.png'), os.path.join(TILES, 'dist_256.png')
        render(p128, 256, 256)
        render(p256, 512, 512)
        a, b = load_png(p128), load_png(p256)
        top = np.ones((512, 256 + 512 + 8, 3), np.float32)
        top[128:384, :256] = a
        top[:, 264:] = b
        bot = np.ones((768, 1536 + 8, 3), np.float32)
        bot[:, :768] = nearest(a, 3)                     # the 128 px figure, each pixel x3
        bot[:, 776:] = nearest(b[64:448, 64:448], 2)     # the 256 px figure's middle, each pixel x2
        sheet = np.ones((512 + 768 + 8, 1536 + 8, 3), np.float32)
        sheet[:512, :top.shape[1]] = top
        sheet[520:, :] = bot
        save_png(sheet, os.path.join(HERE, 'distance.png'))
        finals.append('distance.png')

    # tidy: the rider asset must not be saved anywhere here
    if HAVE_RIDER:
        remove_rider(rig, rmesh)
    for f in os.listdir(TILES):
        os.remove(os.path.join(TILES, f))
    os.rmdir(TILES)
    blend = os.path.join(HERE, 'nostrich_round3.blend')
    bpy.ops.wm.save_as_mainfile(filepath=blend, compress=True)
    if os.path.exists(blend + '1'):
        os.remove(blend + '1')
    log('done: GLB, .blend and', ', '.join(finals))


main()
