"""Assemble the Royal Enfield Classic 350 in BlenderCLI.

blender model/build.py PARTS_DIR OUT_DIR [decimate_ratio]

Loads the polygonised panels from mesh.py, adds the turned and boxed trim
(spoked wheels, forks, mudguards, exhaust, frame, chain and controls), sets the
steering and axle pivots, checks steering and wheel clearance, then saves
classic.blend and exports classic.glb.
"""
import json
import sys
from math import copysign, cos, sin, pi, radians, sqrt
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.kdtree import KDTree

args = sys.argv[sys.argv.index(__file__) + 1:] if __file__ in sys.argv else sys.argv[1:]
parts, out = Path(args[0]), Path(args[1])
ratio = float(args[2]) if len(args) > 2 else 1.0
out.mkdir(parents=True, exist_ok=True)
anchors = json.loads((parts / 'anchors.json').read_text())

AXLE_X, RF, RR, RAKE = .685, .322, .327, .45
fork_x = lambda z: .535 - (z - .589) * RAKE


def at(side, *p):
    """Side-view point to its true place, `side` metres from the centre line (see field.py)."""
    x, z = p
    y = abs(side)
    return Vector((x - .0009 - .0056 * z - y * (.0203 + .0752 * x), side, z - .0056 + .0053 * x + y * (.062 - .0752 * z)))



for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob)
scene = bpy.context.scene
scene.unit_settings.system = 'METRIC'
car = bpy.data.collections.new('Classic')
scene.collection.children.link(car)


def material(name, rgb, metal=0., rough=.4, coat=0., alpha=1., transmission=0., glow=0.):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.diffuse_color = (*rgb, alpha)
    p = m.node_tree.nodes['Principled BSDF']
    p.inputs['Base Color'].default_value = (*rgb, 1)
    p.inputs['Metallic'].default_value = metal
    p.inputs['Roughness'].default_value = rough
    p.inputs['Coat Weight'].default_value = coat
    p.inputs['Coat Roughness'].default_value = .05
    p.inputs['Transmission Weight'].default_value = transmission
    p.inputs['Alpha'].default_value = alpha
    if glow:
        p.inputs['Emission Color'].default_value = (*rgb, 1)
        p.inputs['Emission Strength'].default_value = glow
    if alpha < 1:
        m.surface_render_method = 'BLENDED'
    return m


M = {
    'paint': material('Classic paint', (.115, .004, .009), 0, .20, .95),
    'chrome': material('Chrome', (.93, .93, .95), 1, .06),
    'gold': material('Gold line', (.72, .47, .14), .6, .32),
    'seat': material('Seat leather', (.36, .155, .060), 0, .50),
    'alloy': material('Polished alloy', (.62, .62, .62), .95, .24),
    'cast': material('Cast alloy', (.40, .40, .40), .85, .42),
    'polish': material('Polished cover', (.72, .72, .73), 1, .15),
    'panel': material('Tank panel', (.012, .013, .016), 0, .16, .9),
    'disc': material('Brake disc', (.55, .55, .56), 1, .30),
    'iron': material('Cast iron', (.022, .022, .023), .35, .58),
    'black': material('Satin black', (.012, .012, .014), .2, .42),
    'frame': material('Frame enamel', (.010, .010, .011), 0, .28, .6),
    'tyre': material('Tyre rubber', (.009, .009, .01), 0, .7),
    'rubber': material('Moulded rubber', (.016, .016, .017), 0, .6),
    'steel': material('Spoke steel', (.72, .72, .74), 1, .22),
    'chain': material('Chain', (.16, .15, .14), .9, .45),
    'lens': material('Headlamp glass', (.92, .94, .96), 0, .03, 0, .30, 1),
    'reflector': material('Reflector', (.95, .95, .95), 1, .18),
    'lampglass': material('Headlamp', (.60, .63, .66), .75, .20, .8, 1, 0, .05),
    'tail': material('Tail lamp', (.42, .006, .005), 0, .12, 0, 1, 0, .1),
    'amber': material('Indicator', (.85, .20, .004), 0, .14, 0, 1, 0, .1),
    'plate': material('Number plate', (.92, .92, .90), 0, .35),
    'ink': material('Plate lettering', (.02, .02, .025), 0, .5),
    'dial': material('Dial face', (.88, .86, .80), 0, .4),
    'red': material('Badge red', (.45, .012, .015), 0, .3),
}


def link(ob, parent=None):
    car.objects.link(ob)
    if parent:
        ob.parent = parent
        ob.matrix_parent_inverse = parent.matrix_world.inverted()
    return ob


def empty(name, loc, parent=None):
    e = bpy.data.objects.new(name, None)
    e.empty_display_size = .12
    e.location = loc
    link(e)
    bpy.context.view_layer.update()
    if parent:
        e.parent = parent
        e.matrix_parent_inverse = parent.matrix_world.inverted()
    return e


def sharpen(bm, angle=38):
    limit = radians(angle)
    for e in bm.edges:
        e.smooth = not (e.is_manifold and e.calc_face_angle(0) > limit) and e.is_manifold
    for f in bm.faces:
        f.smooth = True


def load_part(name, mats, parent=None, sharp=38, keep=1.0):
    """A polygonised part, thinned out but shaded with the field's exact normals."""
    d = np.load(parts / f'{name}.npz')
    v, f, fm, n = d['v'], d['f'], d['fm'].astype(int), d['n']
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(v))
    mesh.vertices.foreach_set('co', v.ravel())
    mesh.loops.add(f.size)
    mesh.loops.foreach_set('vertex_index', f.ravel())
    mesh.polygons.add(len(f))
    mesh.polygons.foreach_set('loop_start', np.arange(0, f.size, 3))
    mesh.update()
    for k in mats:
        mesh.materials.append(M[k])
    mesh.polygons.foreach_set('material_index', fm)
    ob = link(bpy.data.objects.new(name, mesh), parent)
    if ratio * keep < 1:
        lo, hi = np.full(len(v), 99), np.full(len(v), -1)
        np.minimum.at(lo, f.ravel(), np.repeat(fm, 3))
        np.maximum.at(hi, f.ravel(), np.repeat(fm, 3))
        edge = lo != hi
        group = ob.vertex_groups.new(name='decimate')
        group.add(np.flatnonzero(~edge).tolist(), 1.0, 'REPLACE')
        mod = ob.modifiers.new('Decimate', 'DECIMATE')
        fixed = int(edge[f].any(1).sum())
        mod.ratio = min(1, (fixed + (len(f) - fixed) * ratio * keep) / len(f))
        mod.vertex_group = group.name
        bpy.context.view_layer.objects.active = ob
        with bpy.context.temp_override(object=ob, active_object=ob):
            bpy.ops.object.modifier_apply(modifier=mod.name)
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    sharpen(bm, sharp)
    bm.to_mesh(ob.data)
    bm.free()
    field_normals(ob.data, v, n)
    return ob


def field_normals(me, v, n, k=4, agree=.8):
    """Shade with the field's exact normals instead of the facets': each corner takes
    the gradient normal of the nearest full-resolution vertices that face its way,
    and keeps its own normal on folds and cut edges where none of them do."""
    kd = KDTree(len(v))
    for i, co in enumerate(v.tolist()):
        kd.insert(co, i)
    kd.balance()
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3)
    near = np.array([[i for _, i, _ in kd.find_n(p, k)] for p in co.tolist()])
    dist = np.linalg.norm(v[near] - co[:, None], axis=2)
    loops = np.empty(len(me.loops), np.int64)
    me.loops.foreach_get('vertex_index', loops)
    own = np.empty(len(me.loops) * 3, np.float32)
    me.corner_normals.foreach_get('vector', own)
    own = own.reshape(-1, 3)
    cand = n[near[loops]]                                   # corners x k x 3
    w = (np.einsum('ckj,cj->ck', cand, own) > agree) / (dist[loops] + 2e-4)
    out = np.einsum('ck,ckj->cj', w, cand)
    ln = np.linalg.norm(out, axis=1, keepdims=True)
    out = np.where(ln > 1e-6, out / np.maximum(ln, 1e-9), own)
    me.normals_split_custom_set(out.tolist())


def path_frames(pts, up):
    """Tangent, side and up axes along a path; up may be one vector or one per point."""
    P = [Vector(p) for p in pts]
    U = [Vector(up)] * len(P) if len(up) == 3 and not hasattr(up[0], '__len__') else [Vector(u) for u in up]
    out = []
    for i in range(len(P)):
        t = (P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]).normalized()
        b = (U[i] - t * U[i].dot(t)).normalized()
        out.append((P[i], t, t.cross(b), b))
    return out


def smooth_path(pts, sub=4, closed=False):
    """Catmull-Rom through the points, sub segments per span."""
    P = [Vector(p) for p in pts]
    n = len(P)
    res = []
    spans = n if closed else n - 1
    for i in range(spans):
        p0, p1 = P[(i - 1) % n if closed else max(i - 1, 0)], P[i]
        p2, p3 = P[(i + 1) % n], P[(i + 2) % n if closed else min(i + 2, n - 1)]
        for j in range(sub):
            t = j / sub
            res.append(.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    if not closed:
        res.append(P[-1])
    return res


def superellipse(a, b, p=3., n=24, bulge=0.):
    """Closed rounded-rectangle section, half sizes a (side) by b (up)."""
    pts = []
    for i in range(n):
        th = 2 * pi * i / n
        c, s_ = cos(th), sin(th)
        x = a * copysign(abs(c) ** (2 / p), c)
        y = b * copysign(abs(s_) ** (2 / p), s_)
        pts.append((x + bulge * max(c, 0) * (1 - (y / b) ** 2), y))
    return pts


def sweep(pts, profile, up=(0, 0, 1), closed=False, scale=None, offset=(0, 0)):
    """One continuous tube: the profile, drawn in (side, up), carried along the path.
    No joints, so chrome trim reads as a single smooth piece."""
    def build(bm):
        frames = path_frames(pts, up)
        if closed:   # tangents wrap round the loop
            P = [f[0] for f in frames]
            fr = []
            for i, (p, _, _, b0) in enumerate(frames):
                t = (P[(i + 1) % len(P)] - P[i - 1]).normalized()
                b = (b0 - t * b0.dot(t)).normalized()
                fr.append((p, t, t.cross(b), b))
            frames = fr
        rings = []
        for i, (p, t, sd, b) in enumerate(frames):
            sa, sb = scale[i] if scale else (1, 1)
            rings.append([bm.verts.new(p + sd * (offset[0] + x * sa) + b * (offset[1] + y * sb)) for x, y in profile])
        m = len(profile)
        for i in range(len(rings) - (0 if closed else 1)):
            r0, r1 = rings[i], rings[(i + 1) % len(rings)]
            for j in range(m):
                k = (j + 1) % m
                bm.faces.new((r0[j], r0[k], r1[k], r1[j]))
        if not closed:
            bm.faces.new(rings[0][::-1])
            bm.faces.new(rings[-1])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return build


def end_taper(pts, length, floor=.12, both=True):
    """Per-point scale that rounds a sweep off over the given length at its ends."""
    P = [Vector(p) for p in pts]
    d = [0.]
    for i in range(1, len(P)):
        d.append(d[-1] + (P[i] - P[i - 1]).length)
    L = d[-1]
    out = []
    for s_ in d:
        e = min(s_, L - s_) if both else L - s_
        f = 1 if e >= length else max(floor, sqrt(max(0, 1 - (1 - e / length) ** 2)))
        out.append((f, f))
    return out


def mesh_object(name, build, mat, parent=None, smooth=True, sharp=40):
    bm = bmesh.new()
    build(bm)
    if smooth:
        sharpen(bm, sharp)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for k in ([mat] if isinstance(mat, str) else mat):
        me.materials.append(M[k])
    ob = bpy.data.objects.new(name, me)
    return link(ob, parent)


def lathe(profile, segments=64, frame=Matrix(), mats=None, cap=True):
    """Revolve (radius, axial) points about local z, transformed by frame."""
    def build(bm):
        rings = []
        for r, a in profile:
            ring = []
            for i in range(segments):
                t = 2 * pi * i / segments
                ring.append(bm.verts.new(frame @ Vector((r * cos(t), r * sin(t), a))))
            rings.append(ring)
        for k in range(len(rings) - 1):
            for i in range(segments):
                j = (i + 1) % segments
                if profile[k][0] < 1e-6 and profile[k + 1][0] < 1e-6:
                    continue
                f = bm.faces.new((rings[k][i], rings[k][j], rings[k + 1][j], rings[k + 1][i]))
                f.material_index = mats[k] if mats else 0
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-7)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return build


def rbox(size, radius=.01, frame=Matrix(), segments=3):
    def build(bm):
        bmesh.ops.create_cube(bm, size=1)
        for v in bm.verts:
            v.co = Vector((v.co.x * size[0], v.co.y * size[1], v.co.z * size[2]))
        if radius > 0:
            bmesh.ops.bevel(bm, geom=list(bm.edges), offset=min(radius, min(size) * .49), segments=segments,
                            profile=.5, affect='EDGES', clamp_overlap=True)
        bmesh.ops.transform(bm, matrix=frame, verts=bm.verts)
    return build


def merged(*builders):
    """Several builders in one mesh: each runs in its own bmesh, then is appended."""
    def build(bm):
        for b in builders:
            tmp = bmesh.new()
            b(tmp)
            me = bpy.data.meshes.new('tmp')
            tmp.to_mesh(me)
            tmp.free()
            bm.from_mesh(me)
            bpy.data.meshes.remove(me)
    return build


def bar(p0, p1, width, height, radius=.002, up=(0, 0, 1)):
    """A rounded box from p0 to p1: width across, height along up."""
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    x = d.normalized()
    z = Vector(up)
    z = (z - x * z.dot(x)).normalized()
    y = z.cross(x)
    frame = Matrix((x, y, z)).transposed().to_4x4()
    frame.translation = (p0 + p1) / 2
    return rbox((d.length, width, height), radius, frame)


def prism(outline, depth, frame=Matrix(), bevel=.003):
    """A flat shape drawn in local (y, z), extruded back along local -x by depth."""
    def build(bm):
        front = [bm.verts.new((0, a, b)) for a, b in outline]
        back = [bm.verts.new((-depth, a, b)) for a, b in outline]
        bm.faces.new(front)
        bm.faces.new(back[::-1])
        n = len(outline)
        for i in range(n):
            j = (i + 1) % n
            bm.faces.new((front[j], front[i], back[i], back[j]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        if bevel:
            ring = [e for e in bm.edges if all(abs(v.co.x) < 1e-9 for v in e.verts)]
            bmesh.ops.bevel(bm, geom=ring, offset=bevel, segments=2, profile=.5, affect='EDGES', clamp_overlap=True)
        bmesh.ops.transform(bm, matrix=frame, verts=bm.verts)
    return build


def stadium(w, h, z0=-1e9, z1=1e9, n=14):
    """Outline (y, z) of a pill w wide and h tall, clipped to z0 < z < z1."""
    r, c = w / 2, h / 2 - w / 2
    pts = [(r * cos(t), c + r * sin(t)) for t in np.linspace(0, pi, n)] + \
          [(r * cos(t), -c + r * sin(t)) for t in np.linspace(pi, 2 * pi, n)]
    out = []
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        if z0 <= a[1] <= z1:
            out.append(a)
        cuts = sorted(((zc - a[1]) / (b[1] - a[1]), zc) for zc in (z0, z1) if (a[1] - zc) * (b[1] - zc) < 0)
        out += [(a[0] + t * (b[0] - a[0]), zc) for t, zc in cuts]
    return out


def text_object(name, body, size, frame, mat, depth=.0012, parent=None):
    """Raised lettering: a Blender text curve turned into a mesh."""
    cu = bpy.data.curves.new(name, 'FONT')
    cu.body = body
    cu.size = size
    cu.extrude = depth
    cu.align_x, cu.align_y = 'CENTER', 'CENTER'
    cu.space_character = 1.05
    tmp = bpy.data.objects.new(name + ' tmp', cu)
    scene.collection.objects.link(tmp)
    bpy.context.view_layer.update()
    me = bpy.data.meshes.new_from_object(tmp.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(tmp)
    bpy.data.curves.remove(cu)
    me.transform(frame)
    me.materials.append(M[mat])
    return link(bpy.data.objects.new(name, me), parent)


def face_frame(origin, normal, up=(0, 0, 1)):
    """Local x along the outward normal, y across, z as near to up as the normal allows."""
    x = Vector(normal).normalized()
    y = Vector(up).cross(x).normalized()
    z = x.cross(y)
    m = Matrix((x, y, z)).transposed().to_4x4()
    m.translation = origin
    return m


def axis_frame(origin, direction, up=(0, 0, 1)):
    z = Vector(direction).normalized()
    x = Vector(up).cross(z)
    if x.length < 1e-6:
        x = Vector((1, 0, 0))
    x.normalize()
    y = z.cross(x)
    m = Matrix((x, y, z)).transposed().to_4x4()
    m.translation = origin
    return m


def oval(a, b, z0=-1e9, z1=1e9, n=40):
    """Outline (y, z) of an ellipse with half sizes a by b, clipped to z0 < z < z1."""
    pts = [(a * cos(t), b * sin(t)) for t in np.linspace(0, 2 * pi, n, endpoint=False)]
    out = []
    for i in range(len(pts)):
        p, q = pts[i], pts[(i + 1) % len(pts)]
        if z0 <= p[1] <= z1:
            out.append(p)
        cuts = sorted(((zc - p[1]) / (q[1] - p[1]), zc) for zc in (z0, z1) if (p[1] - zc) * (q[1] - zc) < 0)
        out += [(p[0] + t * (q[0] - p[0]), zc) for t, zc in cuts]
    return out


def rounded_rect(hy, z0, z1, r, step=.006):
    """Closed outline (y, z) of a rectangle with radius-r corners, densely sampled."""
    pts = []
    for cy, cz, a0 in ((hy - r, z1 - r, 0), (-hy + r, z1 - r, 90), (-hy + r, z0 + r, 180), (hy - r, z0 + r, 270)):
        for a in np.linspace(a0, a0 + 90, 8):
            pts.append((cy + r * cos(radians(a)), cz + r * sin(radians(a))))
    out = []
    for i in range(len(pts)):
        p, q = pts[i], pts[(i + 1) % len(pts)]
        k = max(1, int(np.hypot(q[0] - p[0], q[1] - p[1]) / step))
        out += [(p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t) for t in np.linspace(0, 1, k, endpoint=False)]
    return out




def tube(pts, r, sub=6, closed=False, n=16, up=(0, 1, 0), scale=None):
    """A round tube through the points."""
    p = smooth_path(pts, sub, closed) if sub else [Vector(q) for q in pts]
    return sweep(p, superellipse(r, r, 2, n), up, closed, scale)


def rod(a, b, r, n=14):
    return lathe([(0, 0), (r, 0), (r, (Vector(b) - Vector(a)).length), (0, (Vector(b) - Vector(a)).length)], n, axis_frame(Vector(a), Vector(b) - Vector(a), (0, 1, 0) if abs((Vector(b) - Vector(a)).normalized().y) < .9 else (1, 0, 0)))


def conform(ob, target, normal, lift=.0008):
    """Lay flat lettering on a curved panel, keeping its thickness."""
    from mathutils.bvhtree import BVHTree
    me = target.data
    t = BVHTree.FromPolygons([target.matrix_world @ v.co for v in me.vertices], [list(p.vertices) for p in me.polygons])
    n = Vector(normal).normalized()
    # Fine enough to bend: cut long faces up first.
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    for _ in range(3):
        long = [e for e in bm.edges if e.calc_length() > .006]
        if long:
            bmesh.ops.subdivide_edges(bm, edges=long, cuts=1)
            bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
    lo = min(v.co.dot(n) for v in bm.verts)
    for v in bm.verts:
        h = v.co.dot(n) - lo
        hit = t.ray_cast(v.co + n * .08, -n)[0]
        if hit:
            v.co = hit + n * (lift + h)
    bm.to_mesh(ob.data)
    bm.free()


mirror_y = lambda p, s: Vector((p[0], s * p[1], p[2]))

# The steering pivot leans back with the forks: its own z axis is the steering axis.
axis = Vector((-RAKE, 0, 1)).normalized()
head = Vector((fork_x(.85) - .058, 0, .85))
steer = empty('Steering pivot', head)
steer.rotation_mode = 'QUATERNION'
steer.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(axis)
bpy.context.view_layer.update()

# --- Wheels: 19 inch front, 18 inch rear, thirty-six crossed spokes each ---


def tyre_profile(R, W, r0):
    h = R - r0
    half = [(0, .62), (.10, .80), (.30, .97), (.48, 1.0), (.66, .94), (.80, .80), (.90, .61), (.965, .38), (1.0, .13), (1.0, 0)]
    left = [(r0 + h * a, -W / 2 * b) for a, b in half]
    return left + [(r, -w) for r, w in left[-2::-1]]


def tread(profile, frame, front, segments=360):
    """Road tyres: slanted sipes either side of a plain centre band."""
    rmax, wmax = max(p[0] for p in profile), max(p[1] for p in profile)
    fine = []
    for (r0, a0), (r1, a1) in zip(profile, profile[1:]):
        k = 5 if min(r0, r1) > rmax - .030 else 1
        fine += [(r0 + (r1 - r0) * i / k, a0 + (a1 - a0) * i / k) for i in range(k)]
    fine.append(profile[-1])
    N = 40 if front else 30

    def build(bm):
        rings = []
        for r, a in fine:
            ring = []
            q = a / wmax
            for i in range(segments):
                t = 2 * pi * i / segments
                cut = 0
                if r > rmax - .026:
                    band = max(0, min(1, (abs(q) - .16) / .08))
                    phase = N * t + abs(q) * 3.4 + (pi / 2 if q > 0 else 0)
                    cut = .0042 * band * max(0, min(1, (sin(phase) - .55) / .25))
                    cut = max(cut, .0035 * max(0, 1 - abs(abs(q) - .13) / .05))
                ring.append(bm.verts.new(frame @ Vector(((r - cut) * cos(t), (r - cut) * sin(t), a))))
            rings.append(ring)
        for k in range(len(rings) - 1):
            for i in range(segments):
                j = (i + 1) % segments
                bm.faces.new((rings[k][i], rings[k][j], rings[k + 1][j], rings[k + 1][i]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return build


def rim_section(b, w):
    """Chrome rim: b is the bead radius, w half the width over the lips."""
    half = [(b - .0010, -w + .002), (b + .0075, -w), (b + .0100, -w + .002), (b + .0095, -w + .005), (b + .0010, -w + .0075), (b - .0065, -w * .64), (b - .0110, -w * .32), (b - .0125, 0)]
    out = half + [(r, -a) for r, a in half[-2::-1]]
    return out + [(b - .006, w * .7), (b - .007, w * .3), (b - .007, -w * .3), (b - .006, -w * .7), out[0]]


def disc(radius, inner, y, x, z, holes, rings, name, parent):
    """Drilled brake disc on a five-armed carrier."""
    f = axis_frame(Vector((x, y, z)), (0, 1, 0), (1, 0, 0))
    mesh_object(name, lathe([(inner, -.0024), (radius, -.0024), (radius, .0024), (inner, .0024), (inner, -.0024)], 120, f), 'disc', parent)
    spots = [lathe([(.0042, .0025), (0, .0025)], 10, f @ Matrix.Translation((rr * cos(a), rr * sin(a), s))) for s in (0,) for q, rr in enumerate(rings) for a in np.linspace(0, 2 * pi, holes, endpoint=False) + q * .09]
    back = [lathe([(.0042, -.0025), (0, -.0025)], 10, f @ Matrix.Translation((rr * cos(a), rr * sin(a), 0))) for q, rr in enumerate(rings) for a in np.linspace(0, 2 * pi, holes, endpoint=False) + q * .09]
    mesh_object(name + ' holes', merged(*spots, *back), 'black', parent)
    arms = [bar(f @ Vector((.045 * cos(a), .045 * sin(a), -.001)), f @ Vector(((inner + .006) * cos(a + .25), (inner + .006) * sin(a + .25), -.001)), .020, .004, .001, (0, 1, 0)) for a in np.linspace(0, 2 * pi, 5, endpoint=False)]
    mesh_object(name + ' carrier', merged(*arms), 'black', parent)


axles = {}
for tag, x, parent, R, W, bead, lip in (('F', AXLE_X, steer, RF, .090, .2395, .030), ('R', -AXLE_X, None, RR, .110, .2275, .035)):
    axle = axles[tag] = empty('Axle ' + tag, (x, 0, R), parent)
    frame = axis_frame(Vector((x, 0, R)), (0, 1, 0), (1, 0, 0))
    mesh_object('Tyre ' + tag, tread(tyre_profile(R, W, bead + .003), frame, tag == 'F'), 'tyre', axle, sharp=50)
    mesh_object('Rim ' + tag, lathe(rim_section(bead, lip), 120, frame), 'chrome', axle)
    if tag == 'F':
        hub = [(.018, -.060), (.066, -.060), (.078, -.054), (.080, -.048), (.080, -.040), (.052, -.032), (.036, -.022), (.034, .020), (.050, .034), (.062, .038), (.062, .046), (.050, .050), (.018, .052)]
        flange, ry = (.0745, .058), (.044, .041)
    else:
        hub = [(.020, -.050), (.046, -.050), (.072, -.044), (.074, -.034), (.050, -.028), (.038, -.018), (.038, .018), (.056, .028), (.074, .032), (.074, .042), (.050, .050), (.020, .052)]
        flange, ry = (.069, .069), (.039, .037)
    mesh_object('Hub ' + tag, lathe(hub, 72, frame), 'cast', axle)
    if tag == 'F':
        ring = [lathe([(.0032, -.0612), (.0032, -.0602), (0, -.0612)], 8, frame @ Matrix.Translation((.071 * cos(a), .071 * sin(a), .0))) for a in np.linspace(0, 2 * pi, 18, endpoint=False)]
        mesh_object('Hub rivets', merged(*ring), 'steel', axle)
    spokes, nipples = [], []
    for k in range(36):
        side = 1 if k % 2 else -1
        lean = 1 if (k // 2) % 2 else -1
        a1 = 2 * pi * k / 36
        a0 = a1 - lean * radians(46)
        fl, sy = flange[side > 0], ry[side > 0]
        p0 = frame @ Vector((fl * cos(a0), fl * sin(a0), side * sy))
        p1 = frame @ Vector(((bead - .009) * cos(a1), (bead - .009) * sin(a1), side * .007))
        spokes.append(rod(p0, p1, .0018, 6))
        nipples.append(rod(p1 - (p1 - p0).normalized() * .015, p1, .0033, 6))
    mesh_object('Spokes ' + tag, merged(*spokes), 'steel', axle)
    mesh_object('Spoke nipples ' + tag, merged(*nipples), 'chrome', axle)
    mesh_object('Valve ' + tag, rod(frame @ Vector((bead - .010, 0, 0)), frame @ Vector((bead - .045, 0, 0)), .004), 'black', axle)
disc(.140, .100, .0560, AXLE_X, RF, 24, (.108, .119, .130), 'Front disc', axles['F'])
disc(.120, .088, .066, -AXLE_X, RR, 20, (.096, .108), 'Rear disc', axles['R'])

# Final drive on the right: the sprocket turns with the wheel.
teeth = []
for k in range(38 * 4):
    t = 2 * pi * k / (38 * 4)
    teeth.append(((.0985 if k % 4 in (0, 1) else .0925) * cos(t), (.0985 if k % 4 in (0, 1) else .0925) * sin(t)))
mesh_object('Rear sprocket', prism(teeth, .005, face_frame(Vector((-AXLE_X, -.0635, RR)), (0, 1, 0)), 0), 'chain', axles['R'], smooth=False)

# --- Front end: everything here turns with the bars ---
load_part('Casquette', ['frame'], steer, keep=2)
FY = .088
for s, k in (('L', 1), ('R', -1)):
    a, b, c = (Vector((fork_x(z), k * FY, z)) for z in (.318, .575, .60))
    d = (c - a).normalized()
    f = axis_frame(a, d)
    L = (b - a).length
    # Alloy slider with a square axle lug ahead of the leg.
    mesh_object('Fork slider ' + s, lathe([(0, -.030), (.016, -.029), (.023, -.020), (.0255, .0), (.0255, L * .55), (.0245, L * .62), (.0245, L - .022), (.0268, L - .018), (.0268, L), (.0, L)], 44, f), 'alloy', steer)
    lug = Vector((AXLE_X + .002, k * .096, RF))
    mesh_object('Axle clamp ' + s, merged(rbox((.066, .034, .052), .012, Matrix.Translation(lug + Vector((-.006, 0, .002))) @ Matrix.Rotation(-.12, 4, 'Y'), 4), rbox((.040, .032, .020), .006, Matrix.Translation(lug + Vector((.0, 0, -.030)))),
                                          rbox((.034, .024, .150), .010, Matrix.Translation((fork_x(.40) + .013, k * FY, .40)) @ Matrix.Rotation(-.423, 4, 'Y'), 4)), 'alloy', steer)
    mesh_object('Axle nut ' + s, merged(lathe([(0, .016), (.007, .016), (.0125, .012), (.0125, 0)], 28, axis_frame(Vector((AXLE_X, k * .112, RF)), (0, k, 0))), lathe([(.017, 0), (.017, .003), (.013, .004)], 28, axis_frame(Vector((AXLE_X, k * .1115, RF)), (0, k, 0)))), 'steel', steer)
    # Flat black mudguard stays, bolted to the slider.
    y = .112
    A = {n: at(k * y, *p) for n, p in dict(a=(.704, .352), b=(.616, .320), c=(.585, .372), d=(.645, .274)).items()}
    T = [at(k * .070, *p) for p in ((.768, .572), (.502, .500), (.446, .250))]
    stays = [bar(A['a'], T[0], .012, .016, .003, (0, 1, 0)), bar(A['b'], A['c'] + Vector((-.012, 0, .020)), .010, .026, .003, (0, 1, 0)), bar(A['c'] + Vector((-.006, 0, .010)), T[1], .012, .015, .003, (0, 1, 0)), bar(A['d'], T[2], .012, .016, .003, (0, 1, 0))]
    mesh_object('Front stays ' + s, merged(*stays), 'frame', steer)
    mesh_object('Front stay bolts ' + s, merged(*[merged(rod(p + Vector((0, -k * .020, 0)), p + Vector((0, k * .010, 0)), .0085, 20), rod(p + Vector((0, k * .008, 0)), p + Vector((0, k * .014, 0)), .0060, 6)) for p in A.values()]), 'steel', steer)
mesh_object('Front spindle', rod((AXLE_X, -.112, RF), (AXLE_X, .112, RF), .009), 'steel', steer)
mesh_object('Lower yoke', rbox((.075, .150, .036), .012, Matrix.Translation((fork_x(.725) - .030, 0, .712)) @ Matrix.Rotation(-.423, 4, 'Y'), 4), 'frame', steer)
mesh_object('Lower yoke collars', merged(*[lathe([(.030, -.016), (.0345, -.014), (.0345, .014), (.030, .016)], 36, axis_frame(Vector((fork_x(.725), k * FY, .725)), (-RAKE, 0, 1))) for k in (1, -1)]), 'frame', steer)
# Front caliper, on the left behind the leg, and its hose.
mesh_object('Front caliper', merged(rbox((.050, .020, .105), .008, Matrix.Translation((.563, .0730, .338)) @ Matrix.Rotation(-.10, 4, 'Y'), 4), rbox((.044, .010, .095), .004, Matrix.Translation((.563, .0465, .338)) @ Matrix.Rotation(-.10, 4, 'Y'), 4), rbox((.012, .038, .095), .004, Matrix.Translation((.5310, .0590, .336)) @ Matrix.Rotation(-.10, 4, 'Y'), 3), rod((.560, .078, .362), (.560, .092, .362), .019, 28), rod((.565, .078, .314), (.565, .092, .314), .019, 28), rbox((.050, .010, .060), .004, Matrix.Translation((.598, .090, .345)))), 'black', steer)
mesh_object('Front brake hose', tube([(.548, .080, .392), (.500, .092, .480), (.446, .100, .600), (.420, .080, .700), (.385, .060, .800), (.352, .060, .930)], .0048, 8, n=10), 'rubber', steer)
mesh_object('Speedometer cable', tube([(AXLE_X - .010, -.072, RF + .016), (.615, -.078, .318), (.535, -.110, .385), (.462, -.116, .500), (.449, -.110, .640), (.430, -.066, .760), (.392, -.040, .900)], .0042, 8, n=10), 'rubber', steer)
mesh_object('Front stay clip', bar((.440, -.1125, .472), (.474, -.1125, .482), .008, .014, .002, (0, 1, 0)), 'rubber', steer)


def guard(name, centre, r, a0, a1, half, drop, parent, skew=(0, 0), rib=None):
    """A deep-sided mudguard: a rounded crown with straight skirts, a rolled edge,
    and ends cut on the slant (skew degrees shorter at the skirt than at the crown)."""
    sec = []
    for i in range(25):
        u = i / 12 - 1
        t = u * pi / 2
        q = 2.45
        y = half * copysign(abs(sin(t)) ** (2 / q), t) if u else 0
        sec.append((y, r - drop * (1 - abs(cos(t)) ** (2 / q))))
    th = .0016
    N = 96

    def angle(i, q):
        dep = (r - q) / drop
        lo, hi = a0 + skew[0] * dep, a1 + skew[1] * dep
        return radians(lo + (hi - lo) * i / N)

    def build(bm):
        rows = []
        for i in range(N + 1):
            ring = [Vector((centre[0] + q * cos(angle(i, q)), y, centre[1] + q * sin(angle(i, q)))) for y, q in sec]
            inner = [Vector((centre[0] + (q - th) * cos(angle(i, q)), y * (1 - th / half), centre[1] + (q - th) * sin(angle(i, q)))) for y, q in sec][::-1]
            rows.append([bm.verts.new(p) for p in ring + inner])
        m = len(rows[0])
        for i in range(N):
            for j in range(m):
                bm.faces.new((rows[i][j], rows[i][(j + 1) % m], rows[i + 1][(j + 1) % m], rows[i + 1][j]))
        n = len(sec)
        for row in (rows[0], rows[-1]):
            for j in range(n - 1):
                bm.faces.new((row[j], row[j + 1], row[2 * n - 2 - j], row[2 * n - 1 - j]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    ob = mesh_object(name, build, 'paint', parent, sharp=50)
    beads = []
    for sg in (1, -1):
        y, q = sec[-1]
        beads.append(sweep([Vector((centre[0] + (q + .001) * cos(angle(i, q)), sg * y, centre[1] + (q + .001) * sin(angle(i, q)))) for i in range(N + 1)], superellipse(.0030, .0030, 2, 10), (0, 1, 0)))
    for i in (0, N):
        beads.append(sweep([Vector((centre[0] + q * cos(angle(i, q)), y, centre[1] + q * sin(angle(i, q)))) for y, q in sec], superellipse(.0022, .0022, 2, 8), [Vector((cos(angle(i, r)), 0, sin(angle(i, r)))) + Vector((0, 1e-3, 0))] * len(sec)))
    mesh_object(name + ' edge', merged(*beads), 'paint', parent)
    if rib:
        lines = []
        for sg in (1, -1):
            depth, b0, b1 = rib
            y, q = next(((y, q) for y, q in sec[12:] if r - q >= depth))
            path = [Vector((centre[0] + (q + .001) * cos(radians(a)), sg * (y + .0012), centre[1] + (q + .001) * sin(radians(a)))) for a in np.linspace(b0, b1, 90)]
            lines.append(sweep(path, superellipse(.0042, .0022, 2.5, 10), (0, 1, 0)))
        mesh_object(name + ' bead', merged(*lines), 'black', parent)
    return ob


# Circles fitted to the traced outlines.
guard('Front mudguard', (AXLE_X + .001, .3125), .3495, 52.5, 206, .063, .068, steer, (8, -9))
guard('Rear mudguard', (-.701, .3745), .3700, 40, 183.5, .080, .074, None, (0, -7), (.050, 47, 172))
mesh_object('Front mudguard bolts', merged(*[lathe([(.0075, -.002), (.0075, .002), (.005, .004), (0, .0045)], 20, axis_frame(at(k * .0625, *p), (0, k, 0))) for k in (1, -1) for p in ((.775, .600), (.490, .524), (.414, .246))]), 'chrome', steer)

# Headlamp: broad two-piece chrome rim with a peak, domed lens and pressed reflector.
n = Vector((.995, 0, -.075)).normalized()
c = at(0, .470, .940)
f = axis_frame(c, n)
mesh_object('Headlamp rim', lathe([(.0915, -.032), (.0935, -.030), (.0940, .003), (.0925, .0045), (.0940, .006), (.0935, .022), (.0885, .031), (.0835, .033), (.0815, .030), (.0820, .018)], 96, f), 'chrome', steer)
mesh_object('Headlamp lens', lathe([(.0825, .028), (.078, .035), (.062, .044), (.036, .051), (.0, .053)], 96, f), 'lens', steer)
mesh_object('Headlamp bowl', lathe([(.0820, .024), (.076, .014), (.060, -.006), (.034, -.022), (.012, -.028), (.0, -.028)], 72, f), 'reflector', steer)
mesh_object('Headlamp bulb', lathe([(0, .016), (.009, .014), (.012, .006), (.012, -.020)], 24, f), 'lampglass', steer)
mesh_object('Headlamp flutes', merged(*[bar(f @ Vector((y, -sqrt(max(0, .074 ** 2 - y * y)), .024)), f @ Vector((y, sqrt(max(0, .074 ** 2 - y * y)), .024)), .0010, .0010, 0, n) for y in np.linspace(-.068, .068, 18)]), 'reflector', steer)


def peak(bm):
    rows = []
    for t in np.linspace(-1.15, 1.15, 49):
        reach = .050 * cos(t * pi / 2.36) ** .8 + .003
        o = Vector((0, 0, 1)) * cos(t) + Vector((0, 1, 0)) * sin(t)
        o = (o - n * o.dot(n)).normalized()
        rows.append([bm.verts.new(c + o * q + n * w) for q, w in ((.0925, .018), (.0915 + .004 * cos(t), .018 + reach), (.0900 + .004 * cos(t), .018 + reach), (.0905, .018))])
    for p, q in zip(rows, rows[1:]):
        for j in range(4):
            bm.faces.new((p[j], p[(j + 1) % 4], q[(j + 1) % 4], q[j]))
    bm.faces.new(rows[0][::-1])
    bm.faces.new(rows[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)


mesh_object('Headlamp peak', peak, 'chrome', steer)
for s, k in (('L', 1), ('R', -1)):
    g = axis_frame(at(k * .076, .383, 1.012), (1, k * .10, -.06))
    mesh_object('Pilot lamp rim ' + s, lathe([(0, -.046), (.010, -.042), (.0165, -.028), (.0195, -.008), (.0195, .003), (.016, .005), (.0155, .002)], 36, g), 'chrome', steer)
    mesh_object('Pilot lamp ' + s, lathe([(.0158, .002), (.0125, .009), (.006, .012), (0, .013)], 32, g), 'lens', steer)
up = Vector((-.28, 0, 1)).normalized()
g = axis_frame(Vector((.3645, 0, 1.0400)), up)
mesh_object('Speedometer rim', lathe([(.046, -.030), (.0475, .004), (.0445, .009), (.041, .006)], 64, g), 'chrome', steer)
mesh_object('Speedometer', lathe([(.0415, .004), (0, .004)], 64, g), 'dial', steer)
mesh_object('Speedometer marks', merged(*[bar(g @ Vector((q * cos(a), q * sin(a), .0046)), g @ Vector((.037 * cos(a), .037 * sin(a), .0046)), .0012, .0006, 0, up) for i, a in enumerate(np.linspace(-2.2, 2.2, 25)) for q in (.030 if i % 2 == 0 else .034,)],
                                        bar(g @ Vector((0, 0, .0054)), g @ Vector((-.018, -.024, .0054)), .0018, .0006, 0, up), lathe([(.004, .004), (.004, .006), (0, .006)], 16, g)), 'ink', steer)
for nm, y, mat in (('Ammeter', -.048, 'dial'), ('Ignition lock', .048, 'black')):
    up = Vector((-.40, 0, 1)).normalized()
    g = axis_frame(Vector((.314, y, 1.0165)), up)
    mesh_object(nm + ' rim', lathe([(.0205, -.016), (.0205, .003), (.018, .006), (.0165, .004)], 40, g), 'chrome', steer)
    mesh_object(nm, lathe([(.0168, .003), (0, .003)], 40, g), mat, steer)
mesh_object('Ammeter needle', bar((.316, -.055, 1.0212), (.318, -.044, 1.0220), .0012, .0006, 0, up), 'red', steer)
mesh_object('Ignition key slot', bar((.308, .048, 1.0180), (.320, .048, 1.0228), .0022, .0014, 0, up), 'steel', steer)

# Handlebar, grips, levers, switches and round mirrors.
half = [(.262, .0, .996), (.262, .052, .997), (.268, .095, 1.022), (.264, .140, 1.052), (.246, .176, 1.062), (.215, .230, 1.058), (.176, .312, 1.0465), (.141, .386, 1.036)]
full = [Vector((p[0], -p[1], p[2])) for p in half[:0:-1]] + [Vector(p) for p in half]
mesh_object('Handlebar', tube(full, .0111, 6, up=(0, 0, 1)), 'black', steer)
mesh_object('Bar clamps', merged(*[rbox((.038, .026, .046), .009, Matrix.Translation((.264, k * .045, .990)) @ Matrix.Rotation(-.42, 4, 'Y'), 3) for k in (1, -1)], rbox((.060, .130, .018), .006, Matrix.Translation((.292, 0, .970)) @ Matrix.Rotation(-.42, 4, 'Y'), 3)), 'chrome', steer)
for s, k in (('L', 1), ('R', -1)):
    p0, p1 = (mirror_y(p, k) for p in ((.2035, .254, 1.0550), (.139, .390, 1.0355)))
    d = (p1 - p0).normalized()
    f = axis_frame(p0, d)
    L = (p1 - p0).length
    ribs = [(.0112, -.004), (.0195, -.003), (.0195, .003), (.0165, .005)]
    for i in range(10):
        z = .010 + (L - .046) * i / 10
        ribs += [(.0172, z), (.0160, z + (L - .046) / 20)]
    ribs += [(.0172, L - .034), (.0200, L - .030), (.0202, L - .004), (.0180, L), (.006, L), (.005, L - .003), (0, L - .003)]
    mesh_object('Grip ' + s, lathe(ribs, 32, f), 'rubber', steer)
    mesh_object('Switch pod ' + s, merged(rbox((.050, .046, .044), .012, f @ Matrix.Translation((0, 0, -.026)), 4), rbox((.024, .020, .020), .005, f @ Matrix.Translation((.004, .026, -.026)), 3)), 'black', steer)
    if k < 0:
        mesh_object('Kill switch', rbox((.014, .018, .010), .003, Matrix.Translation(p0 - d * .028 + Vector((-.006, 0, .026)))), 'red', steer)
        mesh_object('Brake reservoir', merged(rbox((.044, .058, .034), .006, Matrix.Translation(at(-.200, .262, 1.070)), 3), rbox((.047, .061, .007), .002, Matrix.Translation(at(-.200, .262, 1.088)), 2), rbox((.030, .050, .024), .006, Matrix.Translation(at(-.200, .254, 1.048)), 3)), 'black', steer)
    lev = [p0 + d * -.050 + Vector((.034, 0, -.006)), p0 + d * -.010 + Vector((.056, 0, -.012)), p0 + d * .045 + Vector((.064, 0, -.018)), p0 + d * .118 + Vector((.052, 0, -.018))]
    mesh_object('Lever ' + s, merged(sweep(smooth_path(lev, 6), superellipse(.0080, .0034, 3, 12), (0, 0, 1)), lathe([(0, -.008), (.007, -.006), (.0085, 0), (.007, .006), (0, .008)], 16, Matrix.Translation(lev[-1])),
                                     rbox((.030, .028, .020), .005, Matrix.Translation(lev[0] - Vector((.012, 0, 0))))), 'black', steer)
    q = p0 + d * -.030
    stalk = [q + Vector((0, 0, .030)), q + Vector((.0, k * .010, .070)), q + Vector((-.012, k * .036, .130)), q + Vector((-.022, k * .054, .160)), q + Vector((-.042, k * .062, .171))]
    mesh_object('Mirror stalk ' + s, tube(stalk, .0050, 6, n=14, up=(1, .2, 0)), 'chrome', steer)
    mesh_object('Mirror boot ' + s, lathe([(.0125, -.004), (.0125, .010), (.009, .034), (0, .034)], 24, axis_frame(stalk[0] - Vector((0, 0, .010)), stalk[1] - stalk[0])), 'rubber', steer)
    g = axis_frame(stalk[-1] + Vector((-.018, 0, .004)), (-1, -k * .16, .10))
    mesh_object('Mirror ' + s, lathe([(0, -.026), (.020, -.023), (.040, -.014), (.050, -.003), (.0535, .004), (.052, .008), (.049, .007)], 56, g), 'chrome', steer)
    mesh_object('Mirror glass ' + s, lathe([(.0495, .0065), (0, .0065)], 56, g), 'reflector', steer)
    cab = [p0 + d * -.052 + Vector((.028, 0, -.004)), Vector((.292, k * .150, 1.040)), Vector((.318, k * .098, 1.004)), Vector((.322, k * .056, .950)), Vector((.350, k * .042, .880))]
    mesh_object('Control cable ' + s, tube(cab, .0034, 8, n=8, up=(0, 0, 1)), 'rubber', steer)

# --- Frame and tank ---
tank = load_part('Tank', ['paint', 'panel', 'rubber'], keep=1.5)
lip = [Vector(p) for p in anchors['lip']]


def shrink(poly, d):
    """Move a closed outline inwards."""
    P = [Vector((*p, 0)) for p in poly]
    out = []
    for i, p in enumerate(P):
        a_, b_ = (p - P[i - 1]).normalized(), (P[(i + 1) % len(P)] - p).normalized()
        n_ = (Vector((-a_.y, a_.x, 0)) + Vector((-b_.y, b_.x, 0)))
        n_ = n_ / max(n_.length_squared / 2, .6)
        out.append(tuple((p + n_ * d)[:2]))
    return out


def word(name, body, wide, cap, frame, mat, depth, space):
    """Heavy lettering fitted to a measured width and capital height."""
    cu = bpy.data.curves.new(name, 'FONT')
    cu.body, cu.size, cu.space_character, cu.resolution_u = body, 1, space, 6
    cu.offset = .022
    cu.align_x, cu.align_y = 'CENTER', 'CENTER'
    tmp = bpy.data.objects.new(name + ' tmp', cu)
    scene.collection.objects.link(tmp)
    bpy.context.view_layer.update()
    me = bpy.data.meshes.new_from_object(tmp.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(tmp)
    bpy.data.curves.remove(cu)
    xs, ys = [v.co.x for v in me.vertices], [v.co.y for v in me.vertices]
    fx, fy = wide / (max(xs) - min(xs)), cap / (max(ys) - min(ys))
    for v in me.vertices:
        v.co = Vector(((v.co.x - (max(xs) + min(xs)) / 2) * fx, (v.co.y - (max(ys) + min(ys)) / 2) * fy, 0))
    bm = bmesh.new()
    bm.from_mesh(me)
    face = bmesh.ops.extrude_face_region(bm, geom=list(bm.faces))
    bmesh.ops.translate(bm, vec=(0, 0, depth), verts=[v for v in face['geom'] if isinstance(v, bmesh.types.BMVert)])
    bmesh.ops.transform(bm, matrix=frame, verts=bm.verts)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(M[mat])
    return link(bpy.data.objects.new(name, me))


def pinstripe(name, pts, half, mat='gold'):
    """A thin painted line that follows points traced on a surface."""
    P = [Vector(p[:3]) + Vector(p[3:6]) * .0002 for p in pts]
    sec = [(-half, 0), (half, 0), (half * .9, .0005), (-half * .9, .0005)]
    mesh_object(name, sweep(P, sec, [Vector(p[3:6]) for p in pts], closed=True), mat, sharp=60)


for s in 'LR':
    pinstripe('Tank border ' + s, anchors['border'][s], .0026)
    pinstripe('Tank fine line ' + s, anchors['fine'][s], .0006)
mesh_object('Tank flange', merged(*[sweep(smooth_path([mirror_y(p, k) for p in lip], 5), superellipse(.0058, .0024, 3, 12), (0, 0, 1), scale=None) for k in (1, -1)]), 'paint')
mesh_object('Headstock', rod(head - axis * .088, head + axis * .058, .027, 32), 'frame')
downtube = [(.330, 0, .800), (.262, 0, .660), (.226, 0, .540), (.196, 0, .440), (.174, 0, .350), (.162, 0, .295)]
mesh_object('Down tube', tube(downtube, .0185), 'frame')
mesh_object('Top tube', tube([(.325, 0, .845), (.20, 0, .800), (.0, 0, .770), (-.150, 0, .752), (-.200, 0, .735)], .0175), 'frame')
gusset = [at(.018, *p) for p in ((.292, .800), (.330, .800), (.316, .752), (.306, .690), (.286, .668), (.262, .672), (.262, .745))]
mesh_object('Headstock gusset', merged(*[prism([(p.x * -1, p.z) for p in gusset][::-1], .004, face_frame(Vector((0, .020, 0)), (0, 1, 0)), .0), prism([(p.x, p.z) for p in gusset], .004, face_frame(Vector((0, -.020, 0)), (0, -1, 0)), .0)]), 'frame')
mesh_object('Seat tube', tube([(-.190, 0, .738), (-.205, 0, .600), (-.225, 0, .450), (-.245, 0, .330)], .0175), 'frame')
for s, k in (('L', 1), ('R', -1)):
    plate = [at(.050, *p) for p in ((.150, .268), (.176, .284), (.212, .430), (.200, .448), (.146, .446), (.138, .300))]
    mesh_object('Front engine plate ' + s, prism([(k * -p.x, p.z) for p in plate][::-k], .005, face_frame(Vector((0, k * .050, 0)), (0, k, 0)), 0), 'frame')
    B = lambda y, pts: [at(k * y, *p) for p in pts]
    mesh_object('Seat rail ' + s, tube(B(.112, ((-.150, .737), (-.200, .727), (-.300, .697), (-.400, .662), (-.480, .636), (-.545, .625))), .0125), 'frame')
    mesh_object('Rear loop ' + s, tube(B(.126, ((-.545, .632), (-.572, .596), (-.578, .555), (-.555, .505), (-.500, .458), (-.440, .412), (-.400, .384), (-.340, .400), (-.290, .456), (-.225, .488), (-.170, .513))), .0110), 'frame')
    mesh_object('Shock mount ' + s, prism([(k * -p.x, p.z) for p in B(.118, ((-.600, .684), (-.560, .690), (-.500, .660), (-.480, .640), (-.520, .622), (-.585, .640)))][::k], .006, face_frame(Vector((0, k * .120, 0)), (0, k, 0)), 0), 'frame')
    mesh_object('Peg hanger ' + s, tube(B(.150, ((-.410, .396), (-.470, .380), (-.505, .356))), .0095), 'frame')
    plate = B(.135, ((-.290, .455), (-.232, .472), (-.214, .415), (-.222, .310), (-.262, .288), (-.290, .330)))
    mesh_object('Pivot plate ' + s, prism([(k * -p.x, p.z) for p in plate][::k], .026, face_frame(Vector((0, k * .136, 0)), (0, k, 0)), .004), 'frame')
    mesh_object('Pivot cap ' + s, lathe([(.0265, -.002), (.0265, .003), (.024, .0055), (.007, .0065), (.006, .008), (0, .008)], 40, axis_frame(at(k * .136, -.255, .377), (0, k, 0))), 'chrome')
    mesh_object('Swinging arm ' + s, tube([(-.255, k * .100, .370), (-.360, k * .100, .366), (-.520, k * .100, .356), (-.700, k * .100, .330)], .0165), 'frame')
    mesh_object('Axle plate ' + s, prism([(k * -p.x, p.z) for p in B(.108, ((-.735, .345), (-.725, .300), (-.640, .300), (-.560, .330), (-.600, .372), (-.640, .382), (-.700, .385)))][::k], .008, face_frame(Vector((0, k * .110, 0)), (0, k, 0)), 0), 'frame')
    # Gas shock absorber: chrome collar, open spring, black body with its gas bottle behind.
    top, bot = at(k * .140, -.580, .671), at(k * .140, -.688, .352)
    f = axis_frame(top, bot - top)
    L = (bot - top).length
    mesh_object('Shock collar ' + s, lathe([(.012, .012), (.026, .014), (.0275, .018), (.0275, .068), (.0255, .070), (.012, .070)], 40, f), 'chrome')
    coil = [f @ Vector((.0225 * cos(t), .0225 * sin(t), .072 + .148 * t / (2 * pi * 9))) for t in np.linspace(0, 2 * pi * 9, 220)]
    mesh_object('Shock spring ' + s, sweep(coil, superellipse(.0042, .0042, 2, 8), f.to_3x3() @ Vector((0, 0, 1))), 'chrome')
    mesh_object('Shock body ' + s, merged(lathe([(.0, .060), (.0165, .060), (.0165, .222), (.0265, .224), (.0265, .236), (.0165, .240), (.0165, L - .010), (0, L - .008)], 32, f)), 'black')
    mesh_object('Shock eyes ' + s, merged(rod(top - Vector((0, k * .022, 0)), top + Vector((0, k * .014, 0)), .0155, 28), rod(bot - Vector((0, k * .022, 0)), bot + Vector((0, k * .014, 0)), .0150, 28)), 'black')
    mesh_object('Shock bolts ' + s, merged(rod(top - Vector((0, k * .030, 0)), top + Vector((0, k * .022, 0)), .009, 6), rod(bot - Vector((0, k * .028, 0)), bot + Vector((0, k * .022, 0)), .009, 6)), 'steel')
    can = [at(k * .150, *p) for p in ((-.692, .520), (-.718, .424))]
    mesh_object('Gas bottle ' + s, merged(lathe([(0, -.004), (.016, -.002), (.0195, .006), (.0195, (can[1] - can[0]).length), (0, (can[1] - can[0]).length)], 32, axis_frame(can[0], can[1] - can[0])), bar(can[1] + Vector((.004, 0, .004)), bot + Vector((-.010, 0, .030)), .018, .022, .004, (0, 1, 0))), 'black')
    # Mudguard stay, bent flat at the ends.
    path = [at(k * y, *p) for y, p in ((.083, (-.972, .541)), (.104, (-.900, .512)), (.152, (-.740, .449)), (.160, (-.640, .410)), (.158, (-.552, .376)))]
    mesh_object('Rear stay ' + s, sweep(smooth_path(path, 6), superellipse(.0070, .0070, 2.6, 14), (0, 1, 0)), 'frame')
    mesh_object('Rear stay bolts ' + s, merged(*[rod(p - Vector((0, k * .012, 0)), p + Vector((0, k * .011, 0)), .0085, 20) for p in (path[0], path[-1])]), 'steel')
    # Side box: painted lid, knurled knob, winged badge.
    load_part('Side box ' + s, ['paint'], keep=1.5)
    pinstripe('Side box line ' + s, anchors['box line'][s], .0013)
    a = anchors['knob'][s]
    g = axis_frame(Vector(a[:3]), (0, k, 0))
    mesh_object('Side box knob ' + s, merged(lathe([(.0145, -.006), (.0145, .007), (.012, .010), (0, .010)], 32, g), bar(g @ Vector((-.007, 0, .0102)), g @ Vector((.007, 0, .0102)), .003, .0012, 0, (0, k, 0))), 'chrome')
    a = anchors['badge'][s]
    o = Vector(a[:3])
    g = face_frame(o + Vector((0, k * .0010, 0)), (0, k, 0))
    # Drawn as seen from outside, wing to the rear on both sides.
    fwd = -k
    wing = [(-.0466, .0252), (-.0458, .0192), (-.0432, .0124), (-.0372, .0089), (-.0235, .0086), (-.0221, .0029), (-.0183, -.0039), (-.0123, -.0062), (-.0055, -.0065), (-.0038, -.0125), (.0022, -.0211),
            (.0108, -.0260), (.0202, -.0274), (.0314, -.0250), (.0400, -.0185), (.0454, -.0082), (.0465, .0004), (.0442, .0098), (.0382, .0184), (.0297, .0235), (.0202, .0252)]
    side = bpy.data.objects['Side box ' + s]
    band = [(-.0232, .0076), (.0305, .0080), (.0352, .0045), (.0360, -.0015), (.0335, -.0050), (.0300, -.0062), (-.0123, -.0062), (-.0183, -.0039), (-.0218, .0029)]
    for nm, mat, poly, up_ in (('rim', 'gold', wing, .0004), ('field', 'ink', shrink(wing, .0011), .0008), ('band', 'gold', band, .0012)):
        poly = [(y * fwd, z) for y, z in poly]
        ob = mesh_object(f'Badge {nm} {s}', prism(poly if fwd > 0 else poly[::-1], .0006, g, 0), mat, smooth=False)
        conform(ob, side, (0, k, 0), up_)
    t = axis_frame(o, (0, k, 0))
    swoosh = [(-.0380, .0137), (-.010, .0137), (.0322, .0137), (.0400, .0072), (.0412, -.0014), (.0382, -.0117), (.0297, -.0194), (.0202, -.0213), (.0091, -.0168), (.0014, -.0083)]
    ob = mesh_object(f'Badge line {s}', sweep(smooth_path([g @ Vector((0, y * fwd, z)) for y, z in swoosh], 5), superellipse(.0006, .0003, 3, 8), (0, 1, 0)), 'gold')
    conform(ob, side, (0, k, 0), .0012)
    for txt, dx, dz, wide, cap, mat, up_ in (('CLASSIC', .0082, .0012, .0440, .0062, 'ink', .0016), ('350', .0207, -.0121, .0190, .0058, 'gold', .0012)):
        ob = word(f'Badge {txt} {s}', txt, wide, cap, t @ Matrix.Translation((dx * fwd, dz, 0)), mat, .0003, 1.25)
        conform(ob, side, (0, k, 0), up_)
    # Tank lettering.
    a = anchors['word'][s]
    t = axis_frame(Vector(a[:3]) + Vector(a[3:6]) * .0010, a[3:6])
    for txt, dx, dy, wide, cap, mat in (('ROYAL', -.002 * fwd, .0150, .090, .0195, 'plate'), ('ENFIELD', .0005 * fwd, -.0095, .109, .0180, 'gold')):
        ob = word(f'Tank name {txt} {s}', txt, wide, cap, t @ Matrix.Translation((dx, dy, 0)), mat, .0006, 1.0)
        conform(ob, tank, a[3:6], .0004)
    # Foot rests.
    peg = at(k * .160, -.020, .280)
    mesh_object('Foot rest ' + s, merged(lathe([(.012, 0), (.021, .004), (.0225, .020), (.0225, .090), (.021, .100), (0, .102)], 28, axis_frame(peg, (0, k, .03))), rbox((.052, .085, .012), .004, Matrix.Translation(peg + Vector((0, k * .052, .020))), 3)), 'rubber')
    mesh_object('Foot rest bar ' + s, tube([(-.120, k * .060, .236), (-.060, k * .085, .238), (peg.x, k * .118, .262), (peg.x, k * .165, peg.z)], .0100), 'frame')
    q = at(k * .160, -.505, .356)
    mesh_object('Pillion peg mount ' + s, merged(lathe([(.018, -.030), (.0205, -.028), (.0205, .012), (.018, .015), (0, .015)], 32, axis_frame(q, (0, k, 0)))), 'cast')
    r = [q + Vector((.0, k * .004, .0)), q + Vector((.012, k * .018, .062))]
    mesh_object('Pillion peg ' + s, lathe([(.0, .012), (.012, .012), (.0155, .016), (.0155, .086), (.013, .092), (0, .092)], 24, axis_frame(r[0], r[1] - r[0])), 'rubber')
    # Teardrop indicators.
    pts = [(0, -.066), (.008, -.062), (.018, -.048), (.028, -.028), (.0345, -.008), (.0365, .010), (.0355, .012)]
    q = at(k * .165, -1.092, .583)
    mesh_object('Indicator shell ' + s, lathe(pts, 44, axis_frame(q, (-1, 0, .02))), 'chrome')
    mesh_object('Indicator lens ' + s, lathe([(.0350, .011), (.0335, .018), (.020, .023), (0, .0245)], 44, axis_frame(q, (-1, 0, .02))), 'amber')
    mesh_object('Indicator stalk ' + s, rod(q + Vector((.020, -k * .100, .004)), q + Vector((.020, -k * .020, .002)), .0070), 'chrome')
    q = at(k * .165, .404, .788)
    mesh_object('Front indicator shell ' + s, lathe(pts, 44, axis_frame(q, (1, 0, .02))), 'chrome', steer)
    mesh_object('Front indicator lens ' + s, lathe([(.0350, .011), (.0335, .018), (.020, .023), (0, .0245)], 44, axis_frame(q, (1, 0, .02))), 'amber', steer)
    mesh_object('Front indicator stalk ' + s, rod(Vector((fork_x(.725), k * .100, .735)), q + Vector((-.020, -k * .022, -.004)), .0070), 'black', steer)

# --- Tank top, seat and its springs ---
g = axis_frame(at(0, .098, .930), (-.03, 0, 1))
mesh_object('Fuel cap', merged(lathe([(.042, -.008), (.0455, .000), (.0455, .008), (.040, .014), (.026, .018), (.0215, .024), (.018, .027), (0, .028)], 60, g), bar(g @ Vector((-.018, 0, .029)), g @ Vector((.018, 0, .029)), .008, .006, .002, g.to_3x3() @ Vector((0, 0, 1)))), 'chrome')
load_part('Seat', ['seat'], keep=1.2)
mesh_object('Seat base', sweep(smooth_path([(-.530, 0, .757), (-.460, 0, .748), (-.405, 0, .728), (-.340, 0, .714), (-.250, 0, .733), (-.190, 0, .744)], 6), superellipse(.070, .006, 6, 16), (0, 0, 1)), 'black')
for s, k in (('L', 1), ('R', -1)):
    a, b = at(k * .075, -.447, .752), at(k * .075, -.452, .683)
    f = axis_frame(b, a - b)
    L = (a - b).length
    r_ = lambda t: .0205 + .0035 * abs(t - .5)
    coil = [f @ Vector((r_(u) * cos(2 * pi * 6 * u), r_(u) * sin(2 * pi * 6 * u), L * u)) for u in np.linspace(0, 1, 150)]
    mesh_object('Seat spring ' + s, sweep(coil, superellipse(.0032, .0032, 2, 8), f.to_3x3() @ Vector((0, 0, 1))), 'chrome')
    p = at(k * .075, -.453, .664)
    mesh_object('Seat spring mount ' + s, merged(rod(p - Vector((0, k * .020, 0)), p + Vector((0, k * .020, 0)), .013, 24), rod(p, b, .010, 16), bar(p + Vector((0, 0, -.004)), Vector((p.x + .010, k * .108, .640)), .012, .012, .002)), 'black')
mesh_object('Seat hinge', merged(rod((-.205, -.045, .738), (-.205, .045, .738), .009, 20), *[bar((-.205, k * .036, .736), (-.255, k * .036, .728), .006, .018, .001, (0, 1, 0)) for k in (1, -1)]), 'black')

# --- Engine ---
load_part('Engine case', ['cast'], keep=2)
load_part('Right cover', ['polish'], keep=1.7)
load_part('Left cover', ['polish'], keep=1.7)
load_part('Rocker cover inlet', ['chrome'], keep=1.3)
load_part('Rocker cover exhaust', ['chrome'], keep=1.3)
load_part('Air filter', ['frame'], keep=1.3)
mesh_object('Air filter mount', rbox((.110, .090, .150), .012, Matrix.Translation((-.225, -.045, .600)), 3), 'black')
mesh_object('Cover screws', merged(*[lathe([(.0072, -.004), (.0072, .0030), (.0060, .0045), (.0036, .0045), (.0034, .0020), (0, .0020)], 18, axis_frame(Vector(a[:3]), (0, a[1] / abs(a[1]), 0))) for a in anchors['screws'] + anchors['left screws']]), 'steel')


def monogram(name, o, radius, sign, mat_field, mat_letter):
    """The round RE badge."""
    n = (0, sign, 0)
    f = axis_frame(o, n)
    mesh_object(name + ' field', lathe([(radius, .0), (radius, .0006), (0, .0006)], 48, f), mat_field)
    mesh_object(name + ' ring', lathe([(radius, .0), (radius, .0026), (radius - .0030, .0026), (radius - .0030, .0004)], 48, f), mat_letter)
    k = radius / .0275
    w = .0036 * k
    # Local x runs to the viewer's right, y up.
    u = lambda X, Y: ((X - 358) * .000108, (332 - Y) * .000108)
    paths = [((205, 455), (193, 330), (195, 190), (265, 110), (325, 108), (325, 285), (205, 318)), ((262, 325), (322, 535)),
             ((560, 240), (510, 165), (425, 110), (425, 545), (505, 495), (558, 412), (495, 412)), ((560, 240), (495, 240)), ((425, 325), (500, 325)), ((500, 295), (500, 358))]
    strokes = [(u(*p), u(*q)) for path in paths for p, q in zip(path, path[1:])]
    letters = [bar(f @ Vector((a[0] * k, a[1] * k, .0014)), f @ Vector((b[0] * k, b[1] * k, .0014)), w, .0024, .0004, n) for a, b in strokes]
    mesh_object(name + ' letters', merged(*letters), mat_letter)


a = anchors['logo']
monogram('Cover badge', Vector(a[:3]) + Vector((0, -.0002, 0)), .0262, -1, 'iron', 'chrome')
o = at(-.104, -.025, .505)
mesh_object('Starter cover', merged(lathe([(.031, -.160), (.034, -.150), (.034, -.010), (.0365, -.006), (.0365, .0)], 48, axis_frame(o, (0, -1, 0)))), 'black')
monogram('Starter badge', o, .0355, -1, 'black', 'chrome')


def fins(cx, z0, z1, n, hx, hy, corner, th, taper=1.0):
    """A stack of thin cooling fins with rounded corners, drawing in towards the bottom."""
    out = []
    for z in np.linspace(z0, z1, n):
        k = taper + (1 - taper) * (z - z0) / max(z1 - z0, 1e-6)
        a_, b_ = hx * k, hy * k
        pts = [(cx + sx * (a_ - corner) + corner * cos(a), sy * (b_ - corner) + corner * sin(a)) for sx, sy, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270))
               for a in np.radians(np.linspace(a0, a0 + 90, 7))]

        def build(bm, z=z, pts=pts):
            lo = [bm.verts.new((x, y, z - th / 2)) for x, y in pts]
            hi = [bm.verts.new((x, y, z + th / 2)) for x, y in pts]
            bm.faces.new(lo[::-1])
            bm.faces.new(hi)
            for i in range(len(pts)):
                j = (i + 1) % len(pts)
                bm.faces.new((lo[i], lo[j], hi[j], hi[i]))
        out.append(build)
    return out


CX = .071
# Alloy push-rod block, black barrel, finned alloy head.
mesh_object('Cylinder block', merged(rbox((.108, .146, .100), .012, Matrix.Translation((CX, 0, .487)), 4), rbox((.140, .130, .040), .014, Matrix.Translation((CX + .010, 0, .452)), 4), *fins(CX, .452, .528, 7, .068, .0755, .012, .0040, 1.0)), 'cast', sharp=30)
mesh_object('Barrel', lathe([(.056, .530), (.056, .598), (0, .598)], 48, Matrix.Translation((CX, 0, 0))), 'iron')
mesh_object('Barrel fins', merged(*fins(CX, .541, .586, 6, .088, .084, .030, .0030, .97)), 'iron', sharp=30)
mesh_object('Cylinder head', merged(lathe([(.0, .592), (.060, .592), (.060, .686), (0, .686)], 48, Matrix.Translation((CX, 0, 0))), rbox((.150, .100, .030), .010, Matrix.Translation((CX + .004, 0, .672)), 3)), 'cast')
mesh_object('Cylinder head fins', merged(*fins(CX + .008, .598, .672, 8, .098, .088, .024, .0028, .74)), 'cast', sharp=30)
pads = []
for k in (1, -1):
    for x, z0, z1 in ((.024, .600, .668), (.075, .592, .646), (.126, .600, .668), (.068, .543, .586)):
        pads.append(rbox((.011, .006, z1 - z0), .002, Matrix.Translation((x, k * (.0865 if z0 > .55 else .0835), (z0 + z1) / 2)), 2))
mesh_object('Fin dampers', merged(*pads), 'rubber')
mesh_object('Rocker valley', rbox((.040, .110, .040), .008, Matrix.Translation((CX + .003, 0, .700)), 3), 'iron')
g = at(-.078, .068, .497)
mesh_object('Push rod cover', merged(rbox((.074, .012, .060), .006, Matrix.Translation(g + Vector((0, .001, 0))), 4), rbox((.068, .004, .054), .0015, Matrix.Translation(g + Vector((0, -.0055, 0))), 2)), 'alloy')
mesh_object('Push rod cover screws', merged(*[lathe([(.0052, -.002), (.0052, .003), (.0028, .003), (.0026, .001), (0, .001)], 16, axis_frame(g + Vector((dx, -.0075, dz)), (0, -1, 0))) for dx in (-.027, .027) for dz in (-.019, .019)]), 'steel')
t = axis_frame(g + Vector((0, -.0078, 0)), (0, -1, 0))
word('Twinspark', 'TWINSPARK', .050, .0085, t @ Matrix.Translation((.0, .003, 0)), 'ink', .0003, 1.0)
word('Twinspark 350', '350', .015, .0066, t @ Matrix.Translation((.002, -.009, 0)), 'ink', .0003, 1.0)
for s, k in (('L', 1), ('R', -1)):
    base = Vector((.112, k * .070, .640))
    mesh_object('Spark plug ' + s, lathe([(.009, 0), (.009, .016), (.011, .018), (.011, .024), (.008, .026), (.0095, .030), (.0095, .054), (.007, .058), (0, .058)], 20, axis_frame(base, (.05, k, .20))), 'rubber')
    mesh_object('Spark lead ' + s, tube([base + Vector((.003, k * .052, .012)), base + Vector((.0, k * .058, .050)), Vector((.080, k * .080, .725)), Vector((.040, k * .035, .752))], .0036, 8, n=8), 'rubber')
# Constant-velocity carburettor between the head and the filter.
cb = Vector((-.107, -.012, 0))
mesh_object('Inlet stub', lathe([(0, 0), (.024, 0), (.024, .010), (.019, .014), (.019, .050), (.023, .052), (.023, .064), (0, .064)], 32, axis_frame(Vector((-.012, -.006, .652)), (-1, -.06, -.03))), 'rubber')
mesh_object('Carburettor', merged(lathe([(0, .600), (.018, .602), (.022, .612), (.022, .640), (.0, .640)], 32, Matrix.Translation(cb + Vector((-.002, -.018, 0)))), lathe([(.024, .640), (.026, .646), (.026, .690), (.034, .698), (.034, .712), (.030, .720), (.012, .724), (0, .724)], 40, Matrix.Translation(cb)),
                                  rod(cb + Vector((-.040, 0, .652)), cb + Vector((.040, 0, .652)), .024, 32), rbox((.030, .044, .030), .006, Matrix.Translation(cb + Vector((.012, -.012, .650))), 3), rod(cb + Vector((.010, -.034, .650)), cb + Vector((.010, -.044, .650)), .009, 16)), 'cast')
mesh_object('Carburettor clamps', merged(*[lathe([(.0245, -.004), (.0262, -.004), (.0262, .004), (.0245, .004)], 32, axis_frame(cb + Vector((dx, 0, .652)), (1, 0, 0))) for dx in (-.038, .040)]), 'steel')
mesh_object('Air hose', tube([cb + Vector((-.034, 0, .652)), cb + Vector((-.060, -.006, .652)), Vector((-.188, -.030, .640))], .026, 4, n=22), 'rubber')
mesh_object('Fuel tap', merged(rod((-.045, .060, .665), (-.045, .060, .742), .008), bar((-.045, .070, .672), (-.110, .074, .690), .005, .012, .001)), 'cast')
mesh_object('Fuel pipe', tube([(-.045, .060, .668), (-.050, .052, .640), (-.075, .030, .640), (-.098, .012, .660)], .0045, 6, n=8), 'rubber')
mesh_object('Horn', merged(lathe([(.0, -.050), (.016, -.048), (.018, -.030), (.028, -.022), (.040, -.004), (.0455, .000), (.0455, .004), (.040, .005), (.012, .001), (.010, .006), (0, .007)], 52, axis_frame(Vector((.226, .070, .508)), (.99, .10, .04)))), 'black')
mesh_object('Horn rim', lathe([(.044, .001), (.0468, .001), (.0468, .0055), (.044, .0055)], 52, axis_frame(Vector((.226, .070, .508)), (.99, .10, .04))), 'chrome')
mesh_object('Horn bracket', bar((.205, .016, .480), (.200, .062, .500), .018, .004, .001), 'frame')

# --- Exhaust, right-hand side ---
pt = lambda y, x, z: at(-y, x, z)
pipe = [Vector((.150, -.004, .628)), Vector((.188, -.012, .628)), pt(.030, .222, .625), pt(.044, .252, .611), pt(.060, .273, .584), pt(.074, .278, .548), pt(.092, .262, .490), pt(.114, .236, .412), pt(.136, .206, .336), pt(.150, .183, .296), pt(.160, .148, .267), pt(.166, .100, .254), pt(.172, .030, .250), pt(.182, -.120, .250), pt(.190, -.310, .250)]
mesh_object('Exhaust pipe', tube(pipe, .0205, 8, n=32), 'chrome')
collar = axis_frame(Vector((.156, -.006, .628)), (1, -.18, 0))
mesh_object('Exhaust collar', merged(lathe([(.021, -.012), (.031, -.010), (.031, .030), (.021, .032)], 40, collar), *[rbox((.010, .0034, .030), .0010, collar @ Matrix.Rotation(2 * pi * k / 14, 4, 'Z') @ Matrix.Translation((.034, 0, .010)), 1) for k in range(14)]), 'cast')
a, b = pt(.176, .0, .2505), pt(.191, -.300, .2505)
f = axis_frame(a, b - a)
L = (b - a).length
mesh_object('Exhaust sleeve', lathe([(.0208, -.030), (.0270, .006), (.0275, .020), (.0275, L + .006), (.021, L + .008)], 48, f), 'chrome')
a, b = pt(.192, -.300, .2505), pt(.186, -1.030, .2505)
f = axis_frame(a, b - a)
L = (b - a).length
prof = [(.0275, -.004), (.0330, -.001), (.0410, .006), (.0455, .017), (.0472, .034), (.0474, .300), (.0462, .312), (.0462, L - .050), (.0450, L - .030), (.0400, L - .014), (.0310, L - .004), (.0235, L), (.0228, L + .004), (.0228, L + .083), (.0205, L + .083), (.0205, L + .020), (0, L + .020)]
mesh_object('Silencer', lathe(prof, 72, f), 'chrome')
# Edge of the heat shield, sweeping down across the silencer.
edge = [(-.708, 1.52), (-.690, 1.20), (-.650, .92), (-.618, .55), (-.602, .10), (-.596, -.50), (-.600, -1.1)]
path = []
for x, t in edge:
    s_ = (at(-.19, x, .25).x - a.x) / (b.x - a.x) * L
    p = a + (b - a).normalized() * s_
    path.append(p + Vector((0, -cos(t) * .0466, sin(t) * .0466)))
mesh_object('Heat shield edge', sweep(smooth_path(path, 6), superellipse(.0022, .0022, 2, 8), (0, 1, .01)), 'chrome')
o = pt(.2365, -.444, .2435)
mesh_object('Silencer bolt', merged(lathe([(.0135, -.006), (.0135, .003), (.011, .005), (.008, .005), (.007, .002), (0, .002)], 32, axis_frame(o, (0, -1, 0)))), 'steel')
mesh_object('Silencer bracket', merged(bar(at(-.150, -.355, .300), at(-.146, -.330, .345), .006, .030, .001, (0, 1, 0)), rod(at(-.156, -.345, .332), at(-.140, -.345, .332), .010, 20), bar(at(-.152, -.600, .300), at(-.140, -.520, .340), .006, .050, .001, (0, 1, 0))), 'cast')

# --- Controls ---
kp = [(.196, (-.110, .306)), (.200, (-.088, .318)), (.200, (-.066, .336)), (.198, (-.060, .358)), (.194, (-.074, .410)), (.190, (-.100, .480)), (.190, (-.122, .535)), (.196, (-.122, .553))]
mesh_object('Kick starter', merged(tube([at(-y, *p) for y, p in kp], .0085, 6, n=16), rbox((.046, .030, .036), .008, Matrix.Translation(at(-.192, -.104, .311)) @ Matrix.Rotation(-.6, 4, 'Y'), 3), rod(at(-.150, -.112, .303), at(-.206, -.112, .303), .014, 28)), 'chrome')
r0, r1 = at(-.194, -.118, .553), at(-.262, -.060, .578)
mesh_object('Kick starter rubber', lathe([(0, 0), (.012, 0)] + [(q, z) for i in range(9) for q, z in ((.0165, .003 + i * .0085), (.0145, .008 + i * .0085))] + [(.015, .082), (0, .083)], 24, axis_frame(r0, r1 - r0)), 'rubber')
bp = [(.150, (-.230, .222)), (.172, (-.150, .204)), (.184, (-.060, .198)), (.190, (-.010, .208)), (.196, (.040, .238)), (.200, (.085, .268))]
mesh_object('Brake pedal', tube([at(-y, *p) for y, p in bp], .0088, 6, n=16), 'chrome')
mesh_object('Brake pedal pad', rbox((.056, .050, .016), .005, Matrix.Translation(at(-.212, .108, .279)) @ Matrix.Rotation(.16, 4, 'Y'), 3), 'rubber')
mesh_object('Brake linkage', merged(rod(at(-.146, -.312, .360), at(-.146, -.500, .308), .0045, 10), bar(at(-.146, -.318, .362), at(-.146, -.268, .288), .008, .018, .002, (0, 1, 0)), rod(at(-.138, -.316, .361), at(-.156, -.316, .361), .010, 20)), 'steel')
mesh_object('Gear lever', merged(rod((-.125, .150, .310), (-.125, .190, .310), .012), tube([(-.125, .182, .310), (-.060, .186, .292), (.010, .188, .276), (.065, .190, .272)], .0068, 6, n=14), tube([(-.125, .182, .310), (-.175, .186, .318), (-.215, .188, .322)], .0068, 6, n=14)), 'chrome')
mesh_object('Gear lever rubbers', merged(rod((.065, .186, .272), (.065, .236, .274), .0100, 20), rod((-.215, .184, .322), (-.215, .230, .324), .0100, 20)), 'rubber')
# Rear axle, chain adjusters, caliper on the left.
mesh_object('Rear spindle', merged(rod((-AXLE_X, -.124, RR), (-AXLE_X, .124, RR), .0095), *[lathe([(0, .014), (.015, .013), (.0165, .010), (.0165, 0), (.022, 0), (.022, -.003)], 6, axis_frame(Vector((-AXLE_X, k * .112, RR)), (0, k, 0))) for k in (1, -1)]), 'steel')
mesh_object('Torque link', merged(bar(at(-.118, -.735, .362), at(-.118, -.742, .300), .008, .024, .003, (0, 1, 0)), rod(at(-.110, -.735, .362), at(-.128, -.735, .362), .011, 24)), 'alloy')
mesh_object('Rear caliper', merged(*[rbox((.095, .011, .046), .005, Matrix.Translation((-.625, y, .425)) @ Matrix.Rotation(.45, 4, 'Y'), 4) for y in (.0560, .0800)], rbox((.095, .034, .012), .004, Matrix.Translation((-.616, .068, .444)) @ Matrix.Rotation(.45, 4, 'Y'), 3), bar((-.640, .092, .400), (-.690, .092, .350), .008, .036, .003, (0, 1, 0))), 'black')
mesh_object('Rear brake hose', tube([(-.595, .080, .430), (-.520, .092, .430), (-.420, .092, .420), (-.330, .085, .440), (-.270, .070, .500)], .0045, 8, n=10), 'rubber')
cy = -.066
cx, cz, r0, r1 = -.150, .350, .036, .096
loop = [Vector((cx + r0 * sin(t), cy, cz + r0 * cos(t))) for t in np.linspace(.0, pi, 9)] + [Vector((-AXLE_X - r1 * sin(t), cy, RR - r1 * cos(t))) for t in np.linspace(0, pi, 25)]
dense = []
for i in range(len(loop)):
    p, q = loop[i], loop[(i + 1) % len(loop)]
    k = max(1, round((q - p).length / .0080))
    dense += [p.lerp(q, j / k) for j in range(k)]
mesh_object('Chain', sweep(dense, superellipse(.0052, .0062, 5, 8), (0, 1, 0), closed=True, scale=[(1, 1.0 if i % 2 else .62) for i in range(len(dense))]), 'chain', sharp=20)
fend = [Vector((-AXLE_X + .150 * cos(t), -.090, RR + .150 * sin(t))) for t in np.linspace(radians(162), radians(75), 20)]
mesh_object('Chain guard', sweep(fend, superellipse(.014, .0016, 5, 12), (0, 1, 0), scale=[(.35 + .65 * min(1, i / 9), 1) for i in range(20)]), 'black')
mesh_object('Chain guard stay', bar(fend[-1] + Vector((0, 0, -.006)), Vector((-.600, -.100, .372)), .006, .016, .001, (0, 1, 0)), 'black')
# Battery case on the left, under the seat.
mesh_object('Battery case', merged(rbox((.136, .070, .170), .010, Matrix.Translation((-.203, .100, .618)), 4), rbox((.142, .074, .012), .004, Matrix.Translation((-.203, .100, .699)), 2)), 'black')
mesh_object('Battery bracket', merged(rbox((.120, .060, .014), .004, Matrix.Translation((-.205, .100, .524))), rod((-.244, .100, .514), (-.244, .142, .514), .013, 24)), 'cast')
# Stands.
mesh_object('Centre stand', merged(*[tube([(-.235, k * .092, .222), (-.300, k * .100, .206), (-.400, k * .104, .204), (-.440, k * .112, .206)], .0110) for k in (1, -1)], rod((-.235, -.105, .222), (-.235, .105, .222), .012), rod((-.330, -.102, .205), (-.330, .102, .205), .009)), 'frame')
mesh_object('Side stand lug', merged(bar((-.046, .052, .227), (-.046, .114, .212), .034, .012, .003), rod((-.046, .110, .222), (-.046, .110, .196), .0085)), 'frame')
mesh_object('Side stand', tube([(-.046, .110, .206), (-.110, .122, .190), (-.250, .136, .184), (-.300, .150, .196), (-.345, .162, .222)], .0095), 'chrome')
mesh_object('Frame cradle', merged(rbox((.30, .120, .022), .006, Matrix.Translation((-.110, 0, .232))), rbox((.060, .170, .120), .012, Matrix.Translation((-.252, 0, .330)), 3)), 'frame')

# --- Tail ---
box = [(-.935, .660), (-1.090, .672), (-1.100, .662), (-1.100, .560), (-1.040, .540), (-1.010, .560), (-.960, .620)]
pts = [at(.045, *p) for p in box]
mesh_object('Tail bracket', merged(prism([(-p.x, p.z) for p in pts][::1], .100, face_frame(Vector((0, .050, 0)), (0, 1, 0)), .004)), 'black')
g = axis_frame(at(0, -1.100, .611), (-1, 0, .01))
mesh_object('Tail lamp rim', lathe([(.036, -.010), (.0420, -.006), (.0425, .004), (.040, .006)], 52, g), 'black')
mesh_object('Tail lamp', lathe([(.0405, .002), (.0400, .020), (.0370, .030), (.028, .036), (0, .038)], 52, g), 'tail')
g = face_frame(at(0, -1.107, .492), (-1, 0, .02))
t = axis_frame(at(0, -1.107, .492), (-1, 0, .02))
mesh_object('Plate rear', rbox((.003, .200, .100), .0012, g), 'plate')
mesh_object('Plate rear bracket', merged(rbox((.004, .206, .200), .002, g @ Matrix.Translation((-.0035, 0, .010))), rbox((.050, .040, .060), .006, g @ Matrix.Translation((-.028, 0, .010)))), 'black')
pts = [at(.040, *p) for p in ((-1.100, .600), (-1.103, .440), (-1.075, .440), (-1.050, .520), (-1.020, .600))]
mesh_object('Plate carrier', prism([(-p.x, p.z) for p in pts], .090, face_frame(Vector((0, .045, 0)), (0, 1, 0)), .003), 'black')
mesh_object('Rear reflector', rbox((.006, .060, .032), .003, Matrix.Translation(at(0, -1.103, .400)), 2), 'tail')
mesh_object('Reflector bracket', rbox((.004, .030, .070), .001, Matrix.Translation(at(0, -1.098, .420)), 1), 'black')
text_object('Plate rear text 1', 'TN 07', .040, t @ Matrix.Translation((0, .021, .0022)), 'ink', .0008)
text_object('Plate rear text 2', 'C 2016', .040, t @ Matrix.Translation((0, -.025, .0022)), 'ink', .0008)
a, b = at(0, .458, .838), at(0, .492, .770)
nrm = Vector((1, 0, .50)).normalized()
o = (a + b) / 2 + nrm * .004
g, t = face_frame(o, nrm), axis_frame(o, nrm)
mesh_object('Plate front', rbox((.003, .285, .045), .0012, g), 'plate', steer)
mesh_object('Plate front bracket', merged(rbox((.004, .290, .070), .002, g @ Matrix.Translation((-.0035, 0, .0))), rbox((.060, .040, .014), .004, g @ Matrix.Translation((-.030, 0, -.010)))), 'black', steer)
text_object('Plate front text', 'TN 07 C 2016', .036, t @ Matrix.Translation((0, -.001, .0022)), 'ink', .0008, steer)

bpy.context.view_layer.update()
# Clearance: turn the bars and spin the wheels, testing against everything that stays put.
from mathutils.bvhtree import BVHTree


def family(root):
    out = set()
    for o in car.objects:
        p = o
        while p:
            if p == root:
                out.add(o)
                break
            p = p.parent
    return out


def tree(o, mat):
    return BVHTree.FromPolygons([mat @ (o.matrix_world @ v.co) for v in o.data.vertices], [list(p.vertices) for p in o.data.polygons])


def check(root, direction, angles, skip=()):
    moving = [o for o in family(root) if o.type == 'MESH']
    fixed = [o for o in car.objects if o.type == 'MESH' and o not in moving and o.name not in skip]
    still = {o.name: tree(o, Matrix()) for o in fixed}
    at, hits = root.matrix_world.translation.copy(), {}
    for a in angles:
        m = Matrix.Translation(at) @ Matrix.Rotation(radians(a), 4, direction) @ Matrix.Translation(-at)
        for o in moving:
            if o.name in skip:
                continue
            t = tree(o, m)
            for nm, s in still.items():
                if s.overlap(t):
                    hits.setdefault(f'{o.name} x {nm}', []).append(a)
    return {'ok': not hits, 'positions': len(angles), 'failures': hits}


hub_touch = ('Front spindle', 'Rear spindle', 'Headstock')
report = {'Steering': check(steer, axis, list(range(-28, 29, 7)), hub_touch),
          'Axle F': check(axles['F'], Vector((0, 1, 0)), [0, 4, 9], hub_touch),
          'Axle R': check(axles['R'], Vector((0, 1, 0)), [0, 4, 9], hub_touch + ('Chain',))}
print('CLEARANCE', json.dumps(report))
(out / 'clearance.json').write_text(json.dumps(report, indent=1))
tris = sum(len(o.data.polygons) for o in car.objects if o.type == 'MESH')
print('TRIANGLES', tris, 'OBJECTS', len(car.objects))
bpy.ops.wm.save_as_mainfile(filepath=str(out / 'classic.blend'))
bpy.ops.export_scene.gltf(filepath=str(out / 'classic.glb'), export_format='GLB', export_apply=True,
                          export_yup=True, export_cameras=False, export_lights=False)
print('saved', out)
