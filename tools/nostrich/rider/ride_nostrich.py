# Seated rider for the rigged Nostrich: the spike's automatic rig (autorig.py, steps 1-3
# unchanged), a "Ride" clip posed on the Nostrich, and a reduced game copy.
# peck-blender --background --python ride_nostrich.py -- <in.glb> <out.glb> [target_tris] [max_tex] [lift] [scale]
#
# Placement (the game's convention, glTF): M_rider = W_anchor_saddle(t) . T(0, lift, 0) . S(scale), with the
# rider's own glTF coordinates; lift and scale default to the values the pose was fitted for (below).
#
# 1. import, join, merge doubles, decimate to about target_tris triangles
# 2. build a simple humanoid armature from the mesh bounds (proportions are
#    guessed for an A-pose figure; hands found as the extreme-x vertices)
# 3. parent with automatic (bone heat) weights
# 4. key a 1 s looping seated "Ride" clip on the Nostrich: hips on the saddle, thighs out over the back,
#    knees outside the flanks, shins down the flanks in front of the wings, hands resting on the sides of
#    the neck at its swell (feet and hands placed by two-bone IK at points measured on the rigged bird, in
#    anchor_saddle space), two small bobs per loop timed with the bird's Run bob (lowest at phase 0.327
#    and 0.827; the game samples Ride by gait phase: one loop = two steps). Keyed on every frame.
# 5. drop every texture except base colour, scale that to at most max_tex px,
#    export .glb (JPEG)
import sys
import bpy
import bmesh
from mathutils import Vector, Euler
import math

argv = sys.argv[sys.argv.index("--") + 1:]
src, dst = argv[0], argv[1]
target = int(argv[2]) if len(argv) > 2 else 10000
max_tex = int(argv[3]) if len(argv) > 3 else 1024

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']
bpy.ops.object.select_all(action='DESELECT')
for o in meshes:
    o.select_set(True)
bpy.context.view_layer.objects.active = meshes[0]
if len(meshes) > 1:
    bpy.ops.object.join()
obj = bpy.context.view_layer.objects.active
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)


def tris(o):
    o.data.calc_loop_triangles()
    return len(o.data.loop_triangles)


print("SPIKE original triangles", tris(obj), "vertices", len(obj.data.vertices))
bm = bmesh.new()
bm.from_mesh(obj.data)
before = len(bm.verts)
bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
print("SPIKE merged doubles", before - len(bm.verts))
bm.to_mesh(obj.data)
bm.free()

ratio = min(1.0, target / max(1, tris(obj)))
mod = obj.modifiers.new("decimate", 'DECIMATE')
mod.ratio = ratio
bpy.ops.object.modifier_apply(modifier=mod.name)
print("SPIKE decimated ratio %.3f -> triangles %d" % (ratio, tris(obj)))

# Non-manifold edges hurt bone heat weighting: report how many.
bm = bmesh.new()
bm.from_mesh(obj.data)
nm = sum(1 for e in bm.edges if not e.is_manifold)
islands = 0
seen = set()
for v in bm.verts:
    if v.index in seen:
        continue
    islands += 1
    stack = [v]
    while stack:
        x = stack.pop()
        if x.index in seen:
            continue
        seen.add(x.index)
        stack.extend(e.other_vert(x) for e in x.link_edges)
print("SPIKE non-manifold edges", nm, "of", len(bm.edges), "loose parts", islands)
bm.free()

# Bounds (Blender is Z up; glTF +Z forward imports as -Y forward).
vs = [obj.matrix_world @ v.co for v in obj.data.vertices]
mn = Vector((min(v.x for v in vs), min(v.y for v in vs), min(v.z for v in vs)))
mx = Vector((max(v.x for v in vs), max(v.y for v in vs), max(v.z for v in vs)))
H = mx.z - mn.z
cy = (mn.y + mx.y) * 0.5
print("SPIKE bounds", tuple(mn), tuple(mx))


def P(x, z, y=0.0):
    return Vector((x * H, cy + y * H, mn.z + z * H))


# Hands: the extreme-x vertex on each side.
tip_r = max(vs, key=lambda v: v.x)
tip_l = min(vs, key=lambda v: v.x)
print("SPIKE hand tips", tuple(tip_l), tuple(tip_r))

arm = bpy.data.armatures.new("rig")
rig = bpy.data.objects.new("rig", arm)
bpy.context.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode='EDIT')
eb = arm.edit_bones


def bone(name, head, tail, parent=None, connect=False):
    b = eb.new(name)
    b.head, b.tail = head, tail
    if parent:
        b.parent = eb[parent]
        b.use_connect = connect
    return b


bone("hips", P(0, 0.50), P(0, 0.58))
bone("spine", P(0, 0.58), P(0, 0.68), "hips", True)
bone("chest", P(0, 0.68), P(0, 0.77), "spine", True)
bone("neck", P(0, 0.77), P(0, 0.81), "chest", True)
bone("head", P(0, 0.81), P(0, 1.0), "neck", True)
for side, s, tip in (("L", 1, tip_r), ("R", -1, tip_l)):
    # Blender's +X is the character's left when it faces -Y.
    sh = P(s * 0.12, 0.755)
    tipv = Vector(tip)
    elbow = sh.lerp(tipv, 0.45) + Vector((0, 0.02 * H, 0))
    wrist = sh.lerp(tipv, 0.82)
    bone("shoulder." + side, P(s * 0.03, 0.75), sh, "chest")
    bone("upper_arm." + side, sh, elbow, "shoulder." + side, True)
    bone("forearm." + side, elbow, wrist, "upper_arm." + side, True)
    bone("hand." + side, wrist, tipv, "forearm." + side, True)
    bone("thigh." + side, P(s * 0.065, 0.50), P(s * 0.07, 0.27, -0.01), "hips")
    bone("shin." + side, P(s * 0.07, 0.27, -0.01), P(s * 0.07, 0.06, 0.01), "thigh." + side, True)
    bone("foot." + side, P(s * 0.07, 0.06, 0.01), P(s * 0.07, 0.01, -0.09), "shin." + side, True)
bpy.ops.object.mode_set(mode='OBJECT')

# Automatic weights.
bpy.ops.object.select_all(action='DESELECT')
obj.select_set(True)
rig.select_set(True)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.parent_set(type='ARMATURE_AUTO')
unweighted = sum(1 for v in obj.data.vertices if not any(g.weight > 1e-4 for g in v.groups))
print("SPIKE vertices without any weight", unweighted, "of", len(obj.data.vertices))


# ---------------------------------------------------------------- the Ride clip
from mathutils import Matrix, Quaternion

LIFT = float(argv[4]) if len(argv) > 4 else 0.3189
SCALE = float(argv[5]) if len(argv) > 5 else 1.21

scene = bpy.context.scene
scene.render.fps = 24
scene.frame_start, scene.frame_end = 0, 24
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode='POSE')
pb = rig.pose.bones
for b in pb:
    b.rotation_mode = 'QUATERNION'


def aim(name, d, up=None):
    """Point bone `name` along armature-space direction d (its parent already posed). With `up`, also roll
    it so that the rest-pose direction up[0] (armature space) turns to face up[1]."""
    b = pb[name]
    rest = b.bone.matrix_local.to_3x3()
    y0 = rest @ Vector((0, 1, 0))
    y1 = Vector(d).normalized()
    q = y0.rotation_difference(y1)
    if up is not None:
        u0 = q @ (Vector(up[0]) - y0 * Vector(up[0]).dot(y0))
        u1 = Vector(up[1]) - y1 * Vector(up[1]).dot(y1)
        if u0.length > 1e-6 and u1.length > 1e-6:
            ang = u0.normalized().angle(u1.normalized())
            if u0.cross(u1).dot(y1) < 0:
                ang = -ang
            q = Quaternion(y1, ang) @ q
    head = b.head.copy()
    b.matrix = Matrix.Translation(head) @ (q.to_matrix() @ rest).to_4x4()
    bpy.context.view_layer.update()


# Targets on the Nostrich, in metres, in anchor_saddle space with Blender axes (-Y is the bird's forward,
# +X its left, Z up), for the left side (the right mirrors x). They were measured on the rigged bird
# (`nostrich_rigged.blend`, rest pose) with seat_check.py --probe: the saddle top is at z = 0 on the centre
# line and falls to -0.11 at x = 0.2 and -0.22 at x = 0.3; the flank (saddle cloth) is 0.40 to 0.42 out
# at z = -0.4 to -0.6; the wings start at y = +0.015; the scarf tails hang at y < -0.48 on the left; the
# neck at its swell (z = 0.55 to 0.65) is centred at y = -0.87 and 0.129 wide each side.
KNEE = Vector((0.45, -0.26, -0.04))          # outside the flank, forward of the hips
SHIN = Vector((0.07, 0.25, -1.0))            # down the flank, outward, the foot back under the knee
TOES = Vector((0.10, -1.0, -0.35))           # boots pointing forward and a little down
WRIST = Vector((0.256, -0.78, 0.63))        # behind the side of the neck at its swell
HAND = Vector((-0.05, -1.0, -0.20))          # along the side of the neck, forward, palm in
ELBOW = Vector((1.0, 0.3, -0.6))             # elbows out and down
WRIST_TRIM = {"L": 0.0075, "R": 0.0050}   # x trim per side: the figure's hands are not quite symmetric
SPINE, CHEST = 0.25, 0.45                    # forward lean (dy per unit up) of spine and chest
BOB_HIPS = 0.002                             # hips rise 0 .. 2 x this off the saddle (m)
BOB_LEAN = 0.06                              # the upper body dips forward at the bottom of each bob

HIPS_REST = rig.data.bones["hips"].head_local.copy()
H_LEN = {n: rig.data.bones[n].length for n in ("thigh.L", "shin.L")}


def J(p):
    """A point in anchor_saddle space (metres) -> the rider's armature space."""
    return (Vector(p) - Vector((0.0, 0.0, LIFT))) / SCALE


def two_bone(upper, lower, target, pole):
    """Point upper and lower so lower's tail reaches target, bending towards pole."""
    bpy.context.view_layer.update()
    s = pb[upper].head.copy()
    la, lb = pb[upper].bone.length, pb[lower].bone.length
    d = target - s
    dist = min(d.length, (la + lb) * 0.999)
    u = d.normalized()
    pv = Vector(pole) - u * Vector(pole).dot(u)
    pv.normalize()
    ca = max(-1.0, min(1.0, (la * la + dist * dist - lb * lb) / (2 * la * dist)))
    elbow = s + u * la * ca + pv * la * math.sqrt(1 - ca * ca)
    aim(upper, elbow - s)
    aim(lower, target - pb[lower].head)


def mir(v, s):
    return Vector((v.x * s, v.y, v.z))


# The feet: from the knee target and the shin direction (the shin's length is the rider's own).
FOOT = {}
POLE = {}
for side, s in (("L", 1), ("R", -1)):
    hip = HIPS_REST + Vector((rig.data.bones["thigh." + side].head_local - HIPS_REST))
    k = J(mir(KNEE, s))
    f = k + mir(SHIN, s).normalized() * H_LEN["shin.L"]
    u = (f - hip).normalized()
    pole = (k - hip) - u * (k - hip).dot(u)
    FOOT[side], POLE[side] = f, pole
    print("SPIKE %s knee %s foot %s (anchor_saddle space)" % (
        side, tuple(round(x, 3) for x in mir(KNEE, s)),
        tuple(round(x, 3) for x in (f * SCALE + Vector((0, 0, LIFT))))))
print("SPIKE thigh %.3f m, shin %.3f m in the bird" % (H_LEN["thigh.L"] * SCALE, H_LEN["shin.L"] * SCALE))

# Directions in Blender space: the character faces -Y, +X is its left (L).
for f in range(0, 25):
    p = f / 24.0                                 # gait phase
    bob = math.sin(4 * math.pi * p + 0.6)        # -1 at phase 0.327 and 0.827, as the Run clip's body
    sway = math.sin(4 * math.pi * p + 0.6 - 0.9)  # the upper body lags the bob a little
    for b in pb:
        b.location = (0, 0, 0)
        b.rotation_quaternion = (1, 0, 0, 0)
    bpy.context.view_layer.update()
    pb["hips"].location = (0, BOB_HIPS * (1 + bob) / SCALE, 0)  # bone-local Y is up for the hips
    bpy.context.view_layer.update()
    dip = -BOB_LEAN * sway                       # forward at the bottom of the bob
    aim("spine", (0, -SPINE - 0.5 * dip, 1))
    aim("chest", (0, -CHEST - dip, 1))
    aim("neck", (0, -0.05 + 0.5 * dip, 1))
    aim("head", (0, 0.08 + dip, 1))
    for side, s in (("L", 1), ("R", -1)):
        two_bone("thigh." + side, "shin." + side, FOOT[side], POLE[side])
        aim("foot." + side, mir(TOES, s))
        two_bone("upper_arm." + side, "forearm." + side,
                 J(mir(WRIST + Vector((WRIST_TRIM[side], 0, 0)), s)), mir(ELBOW, s))
        aim("hand." + side, mir(HAND, s), up=((-s, 0, 0), (-s, 0, 0)))
    for b in pb:
        b.keyframe_insert("rotation_quaternion", frame=f)
    pb["hips"].keyframe_insert("location", frame=f)
if rig.animation_data and rig.animation_data.action:
    rig.animation_data.action.name = "Ride"
bpy.ops.object.mode_set(mode='OBJECT')

# ------------------------------------------------------- textures: base colour only
kept = set()
for mat in bpy.data.materials:
    if not mat.use_nodes:
        continue
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf is None:
        continue
    base = bsdf.inputs["Base Color"]
    for link in list(nt.links):
        if link.to_node == bsdf and link.to_socket != base:
            nt.links.remove(link)
    for link in base.links:
        if link.from_node.type == 'TEX_IMAGE' and link.from_node.image:
            kept.add(link.from_node.image.name)
    for n in list(nt.nodes):
        if n.type == 'TEX_IMAGE' and (n.image is None or n.image.name not in kept):
            nt.nodes.remove(n)
        elif n.type == 'NORMAL_MAP':
            nt.nodes.remove(n)
for img in list(bpy.data.images):
    if img.name in kept:
        w, h = img.size
        k = min(1.0, max_tex / max(w, h, 1))
        if k < 1.0:
            img.scale(max(1, int(w * k)), max(1, int(h * k)))
        print("SPIKE base colour", img.name, (w, h), "->", tuple(img.size))
    elif img.users == 0 or img.name not in kept:
        bpy.data.images.remove(img)

bpy.ops.export_scene.gltf(filepath=dst, export_format='GLB', export_animations=True, export_skins=True,
                          export_image_format='JPEG', export_jpeg_quality=85)
print("SPIKE exported", dst)
