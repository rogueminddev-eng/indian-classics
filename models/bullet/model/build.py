"""Assemble the Royal Enfield Bullet in BlenderCLI.

blender model/build.py PARTS_DIR OUT_DIR [decimate_ratio]

Loads the polygonised panels from mesh.py, adds the turned and boxed trim
(spoked wheels, forks, mudguards, exhaust, frame, chain and controls), sets the
steering and axle pivots, checks steering and wheel clearance, then saves
bullet.blend and exports bullet.glb.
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

AXLE_X, AXLE_Z, RAKE = .685, .320, .44
fork_x = lambda z: .668 - (z - AXLE_Z) * RAKE


for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob)
scene = bpy.context.scene
scene.unit_settings.system = 'METRIC'
car = bpy.data.collections.new('Bullet')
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
    'paint': material('Bullet paint', (.010, .010, .012), 0, .22, .9),
    'chrome': material('Chrome', (.93, .93, .95), 1, .06),
    'gold': material('Gold line', (.72, .47, .14), .6, .32),
    'seat': material('Seat vinyl', (.013, .013, .014), 0, .48),
    'alloy': material('Polished alloy', (.62, .62, .62), .95, .24),
    'cast': material('Cast alloy', (.40, .40, .40), .85, .42),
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
head = Vector((.600 - (.85 - AXLE_Z) * RAKE, 0, .85))
steer = empty('Steering pivot', head)
steer.rotation_mode = 'QUATERNION'
steer.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(axis)
bpy.context.view_layer.update()

# --- Wheels: chrome 19 inch rims, forty crossed spokes, full-width drums ---


def tyre_profile(R, W):
    r0, h = .2435, R - .2435
    half = [(0, .60), (.10, .78), (.30, .97), (.48, 1.0), (.66, .93), (.80, .80), (.90, .62), (.965, .40), (1.0, .14), (1.0, 0)]
    left = [(r0 + h * a, -W / 2 * b) for a, b in half]
    return left + [(r, -w) for r, w in left[-2::-1]]


def tread(profile, frame, ribbed, segments=300):
    """Ribbed front tyre, block-pattern rear."""
    rmax, wmax = max(p[0] for p in profile), max(p[1] for p in profile)
    fine = []
    for (r0, a0), (r1, a1) in zip(profile, profile[1:]):
        k = 5 if min(r0, r1) > rmax - .022 else 1
        fine += [(r0 + (r1 - r0) * i / k, a0 + (a1 - a0) * i / k) for i in range(k)]
    fine.append(profile[-1])

    def build(bm):
        rings = []
        for r, a in fine:
            ring = []
            for i in range(segments):
                t = 2 * pi * i / segments
                cut = 0
                if r > rmax - .017:
                    if ribbed:
                        cut = .0035 * max(0, cos(a / wmax * pi * 3.2)) ** 6
                        if abs(a) > wmax * .55:
                            cut = max(cut, .003 * max(0, sin(75 * t)) ** 2)
                    else:
                        g = sin(50 * t + (0 if int((a / wmax + 1) * 2.5) % 2 else pi))
                        cut = .0045 * min(1, max(0, (g - .2) / .4)) + .004 * max(0, cos(a / wmax * pi * 2.5)) ** 10
                ring.append(bm.verts.new(frame @ Vector(((r - cut) * cos(t), (r - cut) * sin(t), a))))
            rings.append(ring)
        for k in range(len(rings) - 1):
            for i in range(segments):
                j = (i + 1) % segments
                bm.faces.new((rings[k][i], rings[k][j], rings[k + 1][j], rings[k + 1][i]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return build


rim = [(.2400, -.036), (.2505, -.0385), (.2535, -.0365), (.2530, -.0335), (.2440, -.031), (.2375, -.024), (.2330, -.012), (.2315, 0)]
rim = rim + [(r, -a) for r, a in rim[-2::-1]]
rim += [(.2360, .026), (.2350, .012), (.2350, -.012), (.2360, -.026), rim[0]]
axles = {}
for tag, x, parent, R, W in (('F', AXLE_X, steer, .321, .084), ('R', -AXLE_X, None, .321, .092)):
    axle = axles[tag] = empty('Axle ' + tag, (x, 0, AXLE_Z), parent)
    frame = axis_frame(Vector((x, 0, AXLE_Z)), (0, 1, 0), (1, 0, 0))
    mesh_object('Tyre ' + tag, tread(tyre_profile(R, W), frame, tag == 'F'), 'tyre', axle, sharp=50)
    mesh_object('Rim ' + tag, lathe(rim, 120, frame), 'chrome', axle)
    # Hub: drum with cooling ribs and a flange each side for the spokes.
    if tag == 'F':
        hub = [(.026, -.058), (.074, -.058), (.082, -.050), (.088, -.048), (.088, -.042), (.080, -.040), (.079, .040), (.088, .042), (.088, .048), (.082, .050), (.074, .058), (.026, .058)]
        flange, ry = .083, .045
    else:
        hub = [(.030, -.072), (.080, -.072), (.090, -.064), (.093, -.060), (.093, -.034), (.060, -.028), (.036, -.020), (.034, .020), (.060, .030), (.092, .034), (.092, .042), (.040, .046), (.030, .050)]
        flange, ry = .088, .038
    mesh_object('Hub ' + tag, lathe(hub, 72, frame), 'cast', axle)
    spokes, nipples = [], []
    for k in range(40):
        side = 1 if k % 2 else -1
        lean = 1 if (k // 2) % 2 else -1
        a1 = 2 * pi * k / 40
        a0 = a1 - lean * radians(38)
        p0 = frame @ Vector((flange * cos(a0), flange * sin(a0), side * ry))
        p1 = frame @ Vector((.2345 * cos(a1), .2345 * sin(a1), side * .006))
        spokes.append(rod(p0, p1, .0017, 6))
        nipples.append(rod(p1 - (p1 - p0).normalized() * .014, p1, .0031, 6))
    mesh_object('Spokes ' + tag, merged(*spokes), 'steel', axle)
    mesh_object('Spoke nipples ' + tag, merged(*nipples), 'chrome', axle)
    mesh_object('Valve ' + tag, rod(frame @ Vector((.232, 0, 0)), frame @ Vector((.198, 0, 0)), .004), 'black', axle)

# Rear sprocket turns with the wheel.
frame = axis_frame(Vector((-AXLE_X, 0, AXLE_Z)), (0, 1, 0), (1, 0, 0))
teeth = []
for k in range(38 * 4):
    t = 2 * pi * k / (38 * 4)
    teeth.append(((.0835 if k % 4 in (0, 1) else .0775) * cos(t), (.0835 if k % 4 in (0, 1) else .0775) * sin(t)))
mesh_object('Rear sprocket', prism(teeth, .005, face_frame(Vector((-AXLE_X, .064, AXLE_Z)), (0, 1, 0)), 0), 'chain', axles['R'], smooth=False)

# --- Front end: everything here turns with the bars ---
load_part('Nacelle', ['paint'], steer, keep=2)
for s, k in (('L', 1), ('R', -1)):
    a, b, c = (Vector((fork_x(z), k * .090, z)) for z in (.352, .565, .60))
    d = (c - a).normalized()
    f = axis_frame(a, d)
    L = (b - a).length
    # Alloy slider: rounded foot, straight leg, collar under the painted cover.
    mesh_object('Fork slider ' + s, lathe([(0, -.030), (.014, -.029), (.022, -.018), (.0245, .0), (.0245, L - .035), (.0265, L - .030), (.0265, L - .004), (.024, L), (.0, L)], 40, f), 'alloy', steer)
    mesh_object('Fork gaiter ' + s, lathe([(.0245, L - .002), (.0295, L), (.0295, L + .012), (.0255, L + .014)], 40, f), 'chrome', steer)
    foot = Vector((AXLE_X, k * .083, AXLE_Z))
    mesh_object('Axle clamp ' + s, merged(rbox((.052, .030, .050), .012, Matrix.Translation((AXLE_X - .004, k * .086, AXLE_Z + .012)), 4),
                                          lathe([(0, .030), (.010, .029), (.013, .024), (.013, -.010)], 6, axis_frame(Vector((AXLE_X, k * .094, AXLE_Z)), (0, k, 0)))), 'alloy', steer)
    # Mudguard stays.
    for q in ((.846, .049, .560), (.352, .049, .262)):
        mesh_object('Front stay ' + s + ('a' if q[0] > .6 else 'b'), rod((AXLE_X - .004, k * .074, AXLE_Z + .012), mirror_y(q, k), .0045, 10), 'frame', steer)
mesh_object('Front brake plate', lathe([(.080, .0), (.078, .006), (.060, .011), (.030, .013), (.018, .020), (.0, .020)], 60, axis_frame(Vector((AXLE_X, .0575, AXLE_Z)), (0, 1, 0))), 'alloy', steer)
mesh_object('Front brake lever', merged(bar((AXLE_X - .035, .078, AXLE_Z + .035), (AXLE_X - .095, .080, AXLE_Z + .062), .008, .014, .003, (0, 1, 0)),
                                        rod((AXLE_X - .035, .062, AXLE_Z + .035), (AXLE_X - .035, .084, AXLE_Z + .035), .008)), 'chrome', steer)
mesh_object('Front spindle', rod((AXLE_X, -.10, AXLE_Z), (AXLE_X, .10, AXLE_Z), .008), 'steel', steer)
mesh_object('Lower yoke', rbox((.10, .235, .036), .012, Matrix.Translation((fork_x(.725) - .028, 0, .715)) @ Matrix.Rotation(-.414, 4, 'Y'), 4), 'frame', steer)


def guard(name, centre, r, a0, a1, half, drop, parent, tip=.0):
    """A mudguard: a shallow arched section carried round the wheel, with a rolled edge."""
    sec_out = [(half * sin(t), r - drop * (1 - cos(t)) / (1 - cos(1.25))) for t in [1.25 * (i / 9 * 2 - 1) for i in range(10)]]
    k = half / max(p[0] for p in sec_out)
    sec = [(y * k, q) for y, q in sec_out]
    th = .0016

    def build(bm):
        rows = []
        N = 72
        for i in range(N + 1):
            a = radians(a0 + (a1 - a0) * i / N)
            e = min(i, N - i) / N * abs(radians(a1 - a0)) * r
            w = 1 if e > .05 or not tip else (1 - tip) + tip * sqrt(max(0, 1 - (1 - e / .05) ** 2))
            ring = [Vector((centre[0] + q * cos(a), y * w, centre[1] + q * sin(a))) for y, q in sec]
            inner = [Vector((centre[0] + (q - th) * cos(a), y * w * .975, centre[1] + (q - th) * sin(a))) for y, q in sec][::-1]
            rows.append([bm.verts.new(p) for p in ring + inner])
        m = len(rows[0])
        for i in range(N):
            for j in range(m):
                bm.faces.new((rows[i][j], rows[i][(j + 1) % m], rows[i + 1][(j + 1) % m], rows[i + 1][j]))
        bm.faces.new(rows[0][::-1])
        bm.faces.new(rows[-1])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh_object(name, build, 'paint', parent, sharp=50)
    lines, beads = [], []
    for sg in (1, -1):
        y, q = sec[-1]
        path = [Vector((centre[0] + (q - .001) * cos(radians(a)), sg * y, centre[1] + (q - .001) * sin(radians(a)))) for a in np.linspace(a0, a1, 73)]
        beads.append(sweep(path, superellipse(.0028, .0028, 2, 8), (0, 1, 0)))
        y, q = sec[7]
        path = [Vector((centre[0] + (q + .0004) * cos(radians(a)), sg * y, centre[1] + (q + .0004) * sin(radians(a)))) for a in np.linspace(a0 + (2 if a1 > a0 else -2), a1 - (2 if a1 > a0 else -2), 73)]
        lines.append(sweep(path, superellipse(.0013, .0006, 2, 6), [(p - Vector((centre[0], 0, centre[1]))) for p in path]))
    mesh_object(name + ' edge', merged(*beads), 'paint', parent)
    mesh_object(name + ' gold line', merged(*lines), 'gold', parent)


guard('Front mudguard', (AXLE_X, AXLE_Z), .347, 52, 207, .056, .026, steer)
guard('Rear mudguard', (-.716, .345), .352, 48, 186, .074, .034, None)

# Headlamp: deep chrome rim, domed lens, pressed reflector, and the two pilot lamps above.
n = Vector((1, 0, -.12)).normalized()
f = axis_frame(Vector((.492, 0, .910)), n)
mesh_object('Headlamp rim', lathe([(.094, -.012), (.0975, -.004), (.0965, .010), (.092, .020), (.086, .024), (.0835, .021), (.084, .012)], 96, f), 'chrome', steer)
mesh_object('Headlamp lens', lathe([(.085, .017), (.080, .024), (.062, .034), (.036, .041), (.0, .043)], 96, f), 'lens', steer)
mesh_object('Headlamp bowl', lathe([(.0845, .014), (.078, .004), (.060, -.018), (.034, -.034), (.012, -.040), (.0, -.040)], 72, f), 'reflector', steer)
mesh_object('Headlamp bulb', lathe([(0, .004), (.009, .002), (.012, -.006), (.012, -.030)], 24, f), 'lampglass', steer)
mesh_object('Headlamp flutes', merged(*[bar(f @ Vector((y, -sqrt(max(0, .076 ** 2 - y * y)), .012)), f @ Vector((y, sqrt(max(0, .076 ** 2 - y * y)), .012)), .0010, .0010, 0, n) for y in np.linspace(-.068, .068, 18)]), 'reflector', steer)
mesh_object('Headlamp peak', sweep([f @ Vector((-.0985 * cos(t), .0985 * sin(t), .010)) for t in np.linspace(-1.15, 1.15, 40)], superellipse(.022, .0014, 4, 12), [f.to_3x3() @ Vector((-cos(t), sin(t), 0)) for t in np.linspace(-1.15, 1.15, 40)], offset=(-.012, 0)), 'chrome', steer)
for s, k in (('L', 1), ('R', -1)):
    g = axis_frame(Vector((.472, k * .070, .976)), (1, k * .22, .15))
    mesh_object('Pilot lamp rim ' + s, lathe([(.017, -.022), (.0205, -.006), (.0195, .003), (.016, .005), (.0155, .002)], 36, g), 'chrome', steer)
    mesh_object('Pilot lamp ' + s, lathe([(.0158, .002), (.012, .008), (0, .011)], 32, g), 'amber', steer)
g = axis_frame(Vector((.375, 0, 1.000)), (-.42, 0, 1))
mesh_object('Speedometer rim', lathe([(.043, -.030), (.045, .004), (.042, .008), (.039, .006)], 60, g), 'chrome', steer)
mesh_object('Speedometer', lathe([(.0395, .004), (0, .004)], 60, g), 'dial', steer)
mesh_object('Speedometer marks', merged(*[bar(g @ Vector((.028 * cos(a), .028 * sin(a), .0046)), g @ Vector((.036 * cos(a), .036 * sin(a), .0046)), .0014, .0006, 0, g.to_3x3() @ Vector((0, 0, 1))) for a in np.linspace(-2.2, 2.2, 13)],
                                         bar(g @ Vector((0, 0, .0054)), g @ Vector((-.018, -.024, .0054)), .0018, .0006, 0, g.to_3x3() @ Vector((0, 0, 1)))), 'ink', steer)
mesh_object('Ignition switch', merged(lathe([(.014, -.010), (.014, .004), (.011, .008), (0, .008)], 28, axis_frame(Vector((.392, -.062, .985)), (-.3, -.25, 1))),
                                      lathe([(.014, -.010), (.014, .004), (.011, .008), (0, .008)], 28, axis_frame(Vector((.392, .062, .985)), (-.3, .25, 1)))), 'chrome', steer)

# Handlebar, grips, levers, switches and round mirrors.
half = [(.338, .0, .995), (.336, .070, .997), (.322, .135, 1.004), (.290, .195, 1.006), (.236, .255, .999), (.180, .310, .993), (.126, .362, .988)]
full = [Vector((p[0], -p[1], p[2])) for p in half[:0:-1]] + [Vector(p) for p in half]
mesh_object('Handlebar', tube(full, .0111, 6, up=(0, 0, 1)), 'chrome', steer)
mesh_object('Bar clamps', merged(*[rbox((.036, .024, .040), .008, Matrix.Translation((.338, k * .045, .990)), 3) for k in (1, -1)]), 'chrome', steer)
for s, k in (('L', 1), ('R', -1)):
    p0, p1 = (mirror_y(p, k) for p in ((.216, .275, .9963), (.1235, .3645, .9878)))
    d = (p1 - p0).normalized()
    f = axis_frame(p0, d)
    L = (p1 - p0).length
    ribs = [(.0112, -.004), (.021, -.003), (.021, .003), (.0165, .005)]
    for i in range(14):
        z = .008 + (L - .020) * i / 14
        ribs += [(.0168, z), (.0158, z + (L - .020) / 28)]
    ribs += [(.0168, L - .010), (.0185, L - .007), (.0175, L), (0, L + .001)]
    mesh_object('Grip ' + s, lathe(ribs, 32, f), 'rubber', steer)
    mesh_object('Switch pod ' + s, rbox((.038, .034, .036), .010, f @ Matrix.Translation((0, 0, -.026)), 4), 'black', steer)
    lev = [p0 + d * -.045 + Vector((.030, 0, -.004)), p0 + d * -.010 + Vector((.052, 0, -.008)), p0 + d * .045 + Vector((.056, 0, -.012)), p0 + d * .110 + Vector((.044, 0, -.012))]
    mesh_object('Lever ' + s, merged(sweep(smooth_path(lev, 6), superellipse(.0075, .0032, 3, 12), (0, 0, 1)), lathe([(0, -.007), (.006, -.005), (.0075, 0), (.006, .005), (0, .007)], 16, Matrix.Translation(lev[-1])),
                                     rbox((.030, .026, .018), .005, Matrix.Translation(lev[0] - Vector((.010, 0, 0))))), 'chrome', steer)
    stalk = [mirror_y(p, k) for p in ((.262, .222, 1.004), (.262, .240, 1.050), (.268, .268, 1.105), (.262, .292, 1.142), (.232, .305, 1.160), (.205, .308, 1.163))]
    mesh_object('Mirror stalk ' + s, tube(stalk, .0045, 6, n=12, up=(1, .2, 0)), 'chrome', steer)
    g = axis_frame(mirror_y((.196, .308, 1.163), k), (-1, -k * .16, .02))
    mesh_object('Mirror ' + s, lathe([(0, -.022), (.020, -.020), (.040, -.012), (.052, -.002), (.0555, .004), (.054, .008), (.051, .007)], 56, g), 'chrome', steer)
    mesh_object('Mirror glass ' + s, lathe([(.0515, .0065), (0, .0065)], 56, g), 'reflector', steer)
    # Clutch and throttle cables loop over into the top of the lamp cowl.
    cab = [p0 + d * -.050 + Vector((.024, 0, 0)), Vector((.325, k * .165, 1.026)), Vector((.392, k * .120, 1.026)), Vector((.438, k * .075, 1.004)), Vector((.448, k * .055, .965))]
    mesh_object('Control cable ' + s, tube(cab, .0032, 8, n=8, up=(0, 0, 1)), 'rubber', steer)

# --- Frame and tank ---
tank = load_part('Tank', ['paint', 'chrome', 'gold'], keep=1.5)
mesh_object('Headstock', rod(head - axis * .085, head + axis * .055, .026, 32), 'frame')
downtube = [(.372, 0, .790), (.281, 0, .601), (.197, 0, .373), (.158, 0, .268)]
mesh_object('Down tube', tube(downtube, .0175), 'frame')
mesh_object('Top tube', tube([(.350, 0, .838), (.20, 0, .790), (.0, 0, .765), (-.150, 0, .745)], .0165), 'frame')
mesh_object('Seat tube', tube([(-.150, 0, .748), (-.200, 0, .560), (-.245, 0, .400), (-.262, 0, .255)], .0165), 'frame')
for s, k in (('L', 1), ('R', -1)):
    front_plate = [(.150, .262), (.196, .262), (.224, .392), (.150, .402)]
    mesh_object('Front engine plate ' + s, prism([(k * -x, z) for x, z in front_plate][::-k], .005, face_frame(Vector((0, k * .046, 0)), (0, k, 0)), 0), 'frame')
mesh_object('Engine plates', merged(rbox((.05, .09, .040), .008, Matrix.Translation((.176, 0, .285))), rbox((.10, .13, .055), .008, Matrix.Translation((-.250, 0, .260)))), 'frame')
for s, k in (('L', 1), ('R', -1)):
    mesh_object('Swinging arm ' + s, tube([mirror_y(p, k) for p in ((-.262, .070, .288), (-.330, .098, .292), (-.500, .104, .305), (-.690, .104, .320))], .0155), 'frame')
    mesh_object('Axle plate ' + s, prism([(k * y, z) for y, z in ((-.045, -.026), (.040, -.024), (.050, .0), (.040, .040), (.012, .060), (-.018, .052), (-.050, .016))][::k], .007,
                                         face_frame(Vector((-.680, k * .112, .320)), (0, k, 0)) @ Matrix.Scale(-k, 4, (0, 1, 0)), 0), 'frame')
    mesh_object('Seat rail ' + s, tube([mirror_y(p, k) for p in ((-.150, .020, .730), (-.200, .078, .716), (-.320, .108, .650), (-.450, .114, .650), (-.560, .114, .700), (-.700, .114, .722), (-.815, .100, .718))], .0115), 'frame')
    mesh_object('Rear stay ' + s, tube([mirror_y(p, k) for p in ((-.262, .085, .262), (-.330, .118, .302), (-.560, .130, .420), (-.780, .110, .540), (-.880, .080, .590))], .0100), 'frame')
    mesh_object('Lower rail ' + s, tube([mirror_y(p, k) for p in ((-.262, .070, .262), (-.150, .072, .216), (.050, .068, .212), (.150, .030, .245))], .0115), 'frame')
    # Rear shock absorber: chrome shroud, spring and body.
    top, bot = Vector((-.566, k * .130, .612)), Vector((-.655, k * .130, .372))
    f = axis_frame(top, bot - top)
    L = (bot - top).length
    mesh_object('Shock shroud ' + s, lathe([(.0, -.012), (.016, -.010), (.0275, .004), (.0285, .012), (.0285, L * .56), (.0265, L * .57), (.024, L * .57)], 40, f), 'chrome')
    coil = [f @ Vector((.0205 * cos(t), .0205 * sin(t), L * .50 + (L * .34) * t / (2 * pi * 5))) for t in np.linspace(0, 2 * pi * 5, 120)]
    mesh_object('Shock spring ' + s, sweep(coil, superellipse(.0032, .0032, 2, 8), f.to_3x3() @ Vector((0, 0, 1))), 'chrome')
    mesh_object('Shock body ' + s, lathe([(.015, L * .45), (.015, L * .82), (.024, L * .83), (.024, L * .87), (.014, L * .90), (.014, L + .010), (0, L + .014)], 32, f), 'black')
    mesh_object('Shock bolts ' + s, merged(rod(top - Vector((0, k * .030, 0)), top + Vector((0, k * .034, 0)), .008, 12), rod(bot - Vector((0, k * .028, 0)), bot + Vector((0, k * .030, 0)), .008, 12)), 'steel')
    # Pressed side box with its screw knob and winged badge.
    load_part('Tool box ' + s, ['paint'], keep=1.5)
    a = anchors['knob'][s]
    g = axis_frame(Vector(a[:3]), a[3:6])
    mesh_object('Tool box knob ' + s, merged(lathe([(.013, -.002), (.013, .005), (.011, .008), (0, .008)], 28, g), bar(g @ Vector((-.009, 0, .0085)), g @ Vector((.009, 0, .0085)), .0022, .001, 0, g.to_3x3() @ Vector((0, 0, 1)))), 'chrome')
    a = anchors['tool'][s]
    g = face_frame(Vector(a[:3]) + Vector(a[3:6]) * .0006, a[3:6])
    t = axis_frame(Vector(a[:3]) + Vector(a[3:6]) * .0010, a[3:6])
    text_object('Tool box name ' + s, 'BULLET', .020, t, 'gold', .0006)
    wing = [(.040, .009), (.082, .013), (.076, .008), (.070, .006), (.066, .002), (.058, 0), (.054, -.004), (.044, -.006)]
    mesh_object('Tool box wings ' + s, merged(prism(wing, .0012, g, 0), prism([(-y, z) for y, z in wing][::-1], .0012, g, 0)), 'gold', smooth=False)
    # Tank badge, foot rests.
    a = anchors['badge'][s]
    t = axis_frame(Vector(a[:3]) + Vector(a[3:6]) * .0010, a[3:6])
    for q, (txt, dy) in enumerate((('ROYAL', .016), ('ENFIELD', -.015))):
        ob = text_object(f'Tank name {s}{q + 1}', txt, .034, t @ Matrix.Translation((-.016 + .034 * q, dy, .0)), 'gold', .0009)
        conform(ob, tank, a[3:6])
    peg = [Vector((-.072, k * .120, .238)), Vector((-.072, k * .258, .250))]
    mesh_object('Foot rest ' + s, merged(lathe([(.012, 0), (.019, .004), (.0205, .020), (.0205, .100), (.019, .112), (0, .114)], 28, axis_frame(peg[0] + Vector((0, k * .024, .002)), peg[1] - peg[0]))), 'rubber')
    mesh_object('Foot rest bar ' + s, tube([mirror_y(p, k) for p in ((-.110, .050, .218), (-.090, .090, .224), (-.072, .122, .238), (-.072, .150, .241))], .0085), 'frame')
    peg = Vector((-.470, k * .120, .300))
    mesh_object('Pillion rest ' + s, merged(lathe([(.010, 0), (.016, .004), (.016, .082), (0, .084)], 24, axis_frame(peg + Vector((0, k * .010, 0)), (0, k, .06)))), 'rubber')
    mesh_object('Battery box ' + s, merged(rbox((.120, .046, .152), .007, Matrix.Translation((-.224, k * .098, .570)), 3), rbox((.124, .050, .010), .003, Matrix.Translation((-.224, k * .098, .632)))), 'black')
    mesh_object('Battery strap ' + s, bar((-.224, k * .1225, .494), (-.224, k * .1225, .646), .016, .0014, .0004, (0, k, 0)), 'chrome')
    # Rear indicators and front ones on short stalks.
    q = Vector((-.905, k * .070, .640))
    mesh_object('Indicator stalk ' + s, rod(q, q + Vector((-.004, k * .062, .004)), .006), 'chrome')
    g = axis_frame(q + Vector((-.004, k * .078, .004)), (-1, 0, 0))
    mesh_object('Indicator shell ' + s, lathe([(0, -.030), (.014, -.026), (.024, -.012), (.0265, .0), (.0245, .002)], 36, g), 'chrome')
    mesh_object('Indicator lens ' + s, lathe([(.0245, .001), (.021, .010), (.010, .015), (0, .016)], 36, g), 'amber')
    q = mirror_y((fork_x(.745) + .018, .112, .745), k)
    mesh_object('Front indicator stalk ' + s, rod(q - Vector((.02, k * .015, 0)), q + Vector((0, k * .040, 0)), .006), 'chrome', steer)
    g = axis_frame(q + Vector((0, k * .055, 0)), (1, 0, 0))
    mesh_object('Front indicator shell ' + s, lathe([(0, -.030), (.014, -.026), (.024, -.012), (.0265, .0), (.0245, .002)], 36, g), 'chrome', steer)
    mesh_object('Front indicator lens ' + s, lathe([(.0245, .001), (.021, .010), (.010, .015), (0, .016)], 36, g), 'amber', steer)

# --- Tank and seat ---
g = axis_frame(Vector((.110, 0, .905)), (-.09, 0, 1))
mesh_object('Fuel cap', lathe([(.034, -.006), (.036, .002), (.036, .010), (.033, .015), (.022, .018), (0, .019)], 60, g), 'chrome')
load_part('Seat', ['seat'], keep=1.2)
bead = [Vector((x, 0, z)) for x, z in ((-.842, .745), (-.790, .733), (-.700, .740), (-.612, .741), (-.552, .714), (-.492, .670), (-.412, .650), (-.322, .648), (-.232, .682))]
for s, k in (('L', 1), ('R', -1)):
    ys = (.100, .118, .127, .127, .124, .124, .122, .115, .094)
    mesh_object('Seat trim ' + s, tube([Vector((p.x, k * y, p.z + .004)) for p, y in zip(bead, ys)], .0032, 6, n=10, up=(0, 0, 1)), 'chrome')
rail = [(-.660, .136, .742), (-.760, .140, .752), (-.850, .134, .778), (-.905, .100, .842), (-.918, .0, .872)]
rail = [Vector((p[0], -p[1], p[2])) for p in rail[:-1]] + [Vector(rail[-1])] + [Vector(p) for p in rail[-2::-1]]
mesh_object('Grab rail', tube(rail, .0080, 8, n=14, up=(0, 0, 1)), 'chrome')

# --- Engine ---
load_part('Engine case', ['cast'], keep=2.2)
load_part('Primary cover', ['alloy'], keep=1.5)
for x, z, r in ((-.170, .372, .012), (-.060, .372, .010)):
    mesh_object(f'Primary screw {x:.2f}', lathe([(r + .002, -.004), (r + .002, .002), (r, .004), (0, .0042)], 32, axis_frame(Vector((x, .1318, z)), (0, 1, 0))), 'chrome')

a = anchors['chest']
t = axis_frame(Vector(a[:3]) + Vector(a[3:6]) * .0004, a[3:6])
text_object('Engine name 1', 'ROYAL', .0135, t @ Matrix.Translation((-.006, .007, 0)), 'red', .0006)
text_object('Engine name 2', 'ENFIELD', .0135, t @ Matrix.Translation((.006, -.007, 0)), 'red', .0006)
mesh_object('Cover screws', merged(*[lathe([(.0052, -.003), (.0052, .0025), (.0045, .0033), (0, .0033)], 16, axis_frame(Vector(a[:3]), (0, -1, 0))) for a in anchors['screws']]), 'chrome')


def fins(cx, z0, z1, n, hx, hy, corner, th, taper=1.0):
    """A stack of thin cooling fins with rounded corners, drawing in towards the bottom."""
    out = []
    for z in np.linspace(z0, z1, n):
        k = taper + (1 - taper) * (z - z0) / (z1 - z0)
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


mesh_object('Cylinder barrel', lathe([(.052, .425), (.052, .590), (0, .590)], 48, Matrix.Translation((.080, 0, 0))), 'iron')
mesh_object('Cylinder base', rbox((.118, .112, .085), .016, Matrix.Translation((.090, 0, .466)), 4), 'iron')
mesh_object('Cylinder fins', merged(*fins(.080, .513, .581, 9, .074, .073, .046, .0028, .88)), 'iron', sharp=30)
mesh_object('Cylinder head', lathe([(.0, .587), (.062, .587), (.062, .668), (0, .668)], 48, Matrix.Translation((.080, 0, 0))), 'cast')
mesh_object('Cylinder head fins', merged(*fins(.080, .593, .666, 8, .084, .081, .034, .0034, .90)), 'cast', sharp=30)
for nm, x in (('inlet', .035), ('exhaust', .131)):
    mesh_object('Rocker cover ' + nm, merged(rbox((.064, .122, .062), .016, Matrix.Translation((x, 0, .690)), 5), rbox((.070, .128, .008), .003, Matrix.Translation((x, 0, .671)), 2)), 'alloy')
# Flat tappet cover with its little lever, on the right below the barrel.
mesh_object('Tappet cover', merged(rbox((.072, .010, .052), .005, Matrix.Translation((.094, -.0665, .472)), 4), rbox((.080, .010, .060), .005, Matrix.Translation((.094, -.060, .472)), 3)), 'alloy')
mesh_object('Tappet cover lever', merged(lathe([(.0095, 0), (.0095, .004), (.006, .008), (0, .009)], 20, axis_frame(Vector((.094, -.071, .470)), (0, -1, 0))), bar((.094, -.077, .470), (.084, -.077, .484), .005, .003, .001, (0, 1, 0))), 'chrome')
# Oil feed: one pipe up from the timing chest, forked to both rockers.
mesh_object('Rocker oil pipe', merged(tube([(.152, -.088, .425), (.152, -.092, .480), (.142, -.092, .515), (.092, -.092, .556), (.086, -.092, .600)], .0030, 8, n=10),
                                      tube([(.086, -.092, .600), (.088, -.092, .640), (.104, -.090, .668), (.131, -.082, .684), (.131, -.056, .690)], .0026, 8, n=10),
                                      tube([(.086, -.092, .600), (.084, -.092, .640), (.066, -.090, .668), (.035, -.082, .684), (.035, -.056, .690)], .0026, 8, n=10),
                                      rod((.086, -.092, .588), (.086, -.092, .612), .0055, 12), rod((.152, -.088, .418), (.152, -.089, .440), .0065, 6)), 'chrome')
# Oil pump housing along the foot of the timing chest.
mesh_object('Oil pump housing', merged(rbox((.108, .040, .034), .007, Matrix.Translation((.112, -.110, .272)), 4), lathe([(0, -.062), (.010, -.060), (.0125, -.054), (.0125, .054), (.010, .060), (0, .062)], 28, axis_frame(Vector((.100, -.108, .246)), (1, 0, 0)))), 'alloy')
mesh_object('Oil pump screws', merged(*[lathe([(.0045, -.002), (.0045, .0025), (.0038, .0032), (0, .0032)], 14, axis_frame(Vector((x, -.1300, z)), (0, -1, 0))) for x in (.066, .112, .158) for z in (.2635, .2805)]), 'chrome')
mesh_object('Head steady', bar((.080, 0, .715), (.080, 0, .775), .030, .006, .001, (1, 0, 0)), 'frame')
mesh_object('Spark plug', merged(lathe([(.008, 0), (.008, .018), (.010, .019), (.010, .028), (.006, .030), (.006, .050), (.009, .052), (.009, .078), (0, .080)], 20, axis_frame(Vector((.083, .060, .640)), (.15, 1, .35)))), 'rubber')
mesh_object('Spark lead', tube([(.095, .134, .668), (.090, .128, .715), (.040, .070, .752), (-.060, .040, .742)], .0035, 8, n=8), 'rubber')
# Carburettor, its float bowl and the hose to the air filter.
f = axis_frame(Vector((.010, -.012, .632)), (-1, 0, -.06))
mesh_object('Inlet pipe', lathe([(.0, 0), (.024, 0), (.024, .010), (.017, .014), (.017, .040)], 28, f), 'cast')
mesh_object('Carburettor', merged(rod((-.050, -.012, .575), (-.050, -.012, .705), .021, 28), rod((-.082, -.012, .630), (-.020, -.012, .630), .022, 28), rod((-.050, -.052, .572), (-.050, -.052, .640), .024, 28),
                                  rod((-.050, -.012, .705), (-.050, -.012, .712), .024, 28)), 'cast')
mesh_object('Air hose', tube([(-.080, -.012, .630), (-.120, -.012, .625), (-.170, -.010, .615)], .026, 4, n=20), 'rubber')
mesh_object('Fuel pipe', tube([(-.050, -.060, .640), (-.040, -.085, .672), (-.060, -.075, .712)], .0045, 6, n=8), 'rubber')
mesh_object('Fuel tap', merged(rod((-.060, -.075, .690), (-.060, -.075, .722), .007), bar((-.060, -.075, .700), (-.060, -.108, .700), .010, .004, .001)), 'chrome')
# Exhaust: one bend from the head to the long silencer on the right.
pipe = [(.150, -.016, .612), (.187, -.030, .616), (.232, -.044, .604), (.268, -.051, .570), (.288, -.056, .516), (.284, -.064, .448), (.252, -.090, .362), (.212, -.120, .314), (.166, -.142, .279), (.098, -.149, .240), (.0, -.153, .224), (-.144, -.155, .223), (-.300, -.156, .227), (-.448, -.157, .232)]
mesh_object('Exhaust pipe', tube(pipe, .0195, 8, n=28), 'chrome')
collar = axis_frame(Vector((.158, -.019, .615)), (.93, -.33, .02))
mesh_object('Exhaust collar', merged(lathe([(.020, -.002), (.0265, 0), (.0265, .024), (.020, .026)], 36, collar),
                                     *[rbox((.010, .0030, .024), .0008, collar @ Matrix.Rotation(2 * pi * k / 16, 4, 'Z') @ Matrix.Translation((.030, 0, .012)), 1) for k in range(16)]), 'chrome')
a, b = Vector((-.438, -.157, .231)), Vector((-.768, -.160, .243))
f = axis_frame(a, b - a)
L = (b - a).length
mesh_object('Silencer', lathe([(.0205, -.026), (.0240, -.022), (.0240, -.002), (.0300, .008), (.0365, .024), (.0375, .040), (.0375, L - .030), (.0360, L - .014), (.0300, L), (.0220, L + .008), (.0205, L + .010), (.0205, L + .170), (.0185, L + .170), (.0185, L + .120), (0, L + .120)], 56, f), 'chrome')
mesh_object('Silencer bracket', bar((-.600, -.128, .262), (-.560, -.118, .330), .026, .004, .001, (0, 1, 0)), 'frame')
# Kick starter, gear and brake pedals.
mesh_object('Kick starter', merged(rod((-.150, -.112, .352), (-.150, -.152, .352), .013), tube([(-.150, -.146, .352), (-.158, -.150, .400), (-.176, -.156, .450), (-.196, -.162, .486)], .0075, 6, n=14)), 'chrome')
mesh_object('Kick starter rubber', rod((-.196, -.150, .490), (-.196, -.222, .492), .0115, 20), 'rubber')
mesh_object('Gear pedal', merged(rod((-.108, -.118, .292), (-.108, -.150, .292), .010), tube([(-.108, -.146, .292), (-.060, -.152, .282), (-.010, -.156, .268), (.030, -.160, .262)], .0062, 6, n=12)), 'chrome')
mesh_object('Gear pedal rubber', rod((.030, -.158, .262), (.030, -.212, .264), .0095, 18), 'rubber')
mesh_object('Brake pedal', tube([(-.135, .110, .222), (-.090, .152, .218), (-.020, .168, .232), (.040, .172, .262)], .0070, 6, n=12), 'chrome')
mesh_object('Brake pedal pad', rbox((.050, .046, .010), .004, Matrix.Translation((.050, .186, .270)) @ Matrix.Rotation(-.35, 4, 'Y')), 'rubber')
mesh_object('Brake rod', rod((-.140, .118, .226), (-.660, .122, .262), .0034, 8), 'steel')
mesh_object('Rear brake arm', merged(bar((-AXLE_X + .024, -.099, .345), (-AXLE_X + .060, -.099, .262), .006, .016, .002, (0, 1, 0)), rod((-AXLE_X + .024, -.080, .345), (-AXLE_X + .024, -.106, .345), .008)), 'steel')
mesh_object('Rear brake plate', lathe([(.084, .0), (.082, .005), (.060, .008), (.022, .010), (.018, .018), (0, .018)], 60, axis_frame(Vector((-AXLE_X, -.0725, AXLE_Z)), (0, -1, 0))), 'alloy')
mesh_object('Rear spindle', merged(rod((-AXLE_X, -.135, AXLE_Z), (-AXLE_X, .135, AXLE_Z), .009), lathe([(0, .012), (.013, .012), (.015, .008), (.015, 0)], 6, axis_frame(Vector((-AXLE_X, -.118, AXLE_Z)), (0, -1, 0))), lathe([(0, .012), (.013, .012), (.015, .008), (.015, 0)], 6, axis_frame(Vector((-AXLE_X, .118, AXLE_Z)), (0, 1, 0)))), 'steel')
# Final drive chain on the left, and its guard.
cx, r0, r1 = -.170, .032, .081
loop = [Vector((cx + r0 * sin(t), .0615, .352 + r0 * cos(t))) for t in np.linspace(.0, pi, 9)] + [Vector((-AXLE_X - r1 * sin(t), .0615, AXLE_Z - r1 * cos(t))) for t in np.linspace(0, pi, 25)]
dense = []
for i in range(len(loop)):
    p, q = loop[i], loop[(i + 1) % len(loop)]
    k = max(1, round((q - p).length / .0080))
    dense += [p.lerp(q, j / k) for j in range(k)]
mesh_object('Chain', sweep(dense, superellipse(.0050, .0056, 5, 8), (0, 1, 0), closed=True, scale=[(1, 1.0 if i % 2 else .62) for i in range(len(dense))]), 'chain', sharp=20)
guard_path = [Vector(p) for p in ((-.300, .0660, .398), (-.420, .0660, .410), (-.560, .0660, .420), (-.690, .0660, .424), (-.775, .0660, .400), (-.800, .0660, .350))]
mesh_object('Chain guard', sweep(smooth_path(guard_path, 8), superellipse(.0135, .0016, 5, 12), (0, 0, 1)), 'frame')
# Centre stand, folded up under the engine.
mesh_object('Centre stand', merged(*[tube([mirror_y(p, k) for p in ((-.225, .075, .205), (-.290, .090, .176), (-.400, .100, .152), (-.455, .118, .150))], .0100) for k in (1, -1)],
                                   rod((-.225, -.095, .205), (-.225, .095, .205), .011), rod((-.310, -.092, .170), (-.310, .092, .170), .009), bar((-.440, .110, .150), (-.500, .150, .150), .022, .006, .002)), 'frame')
mesh_object('Side stand', tube([(-.130, .095, .206), (-.200, .115, .176), (-.330, .135, .172), (-.380, .140, .172)], .0080), 'frame')
# Horn, coil, tail lamp and plates.
mesh_object('Horn', merged(lathe([(.0, -.030), (.024, -.028), (.036, -.012), (.041, 0), (.041, .006), (.036, .008), (.012, .004), (.010, .010), (0, .011)], 48, axis_frame(Vector((.300, .064, .560)), (1, .15, .05))), rod((.284, .010, .566), (.284, .064, .560), .006)), 'chrome')
c = Vector((-.716, 0, .345))
u = Vector((cos(radians(139)), 0, sin(radians(139))))
base = c + u * .352
mesh_object('Tail lamp bracket', rbox((.070, .075, .050), .012, Matrix.Translation(base + Vector((-.022, 0, .052))), 4), 'paint')
g = axis_frame(base + Vector((-.054, 0, .054)), (-1, 0, 0))
mesh_object('Tail lamp body', lathe([(.030, -.012), (.0385, -.006), (.0395, .010), (.0365, .012)], 48, g), 'chrome')
mesh_object('Tail lamp', lathe([(.0370, .011), (.0360, .026), (.030, .034), (0, .037)], 48, g), 'tail')
g = face_frame(base + Vector((-.085, 0, -.052)), (-1, 0, .10))
t = axis_frame(base + Vector((-.085, 0, -.052)), (-1, 0, .10))
mesh_object('Plate rear', rbox((.003, .200, .100), .0012, g), 'plate')
mesh_object('Plate rear bracket', merged(rbox((.004, .206, .106), .002, g @ Matrix.Translation((-.0035, 0, 0))), rbox((.050, .030, .030), .006, g @ Matrix.Translation((-.026, 0, 0)))), 'black')
text_object('Plate rear text 1', 'TN 07', .040, t @ Matrix.Translation((0, .021, .0022)), 'ink', .0008)
text_object('Plate rear text 2', 'B 1955', .040, t @ Matrix.Translation((0, -.025, .0022)), 'ink', .0008)
g = face_frame(Vector((.560, 0, .764)), (1, 0, .22))
t = axis_frame(Vector((.560, 0, .764)), (1, 0, .22))
mesh_object('Plate front', rbox((.003, .285, .045), .0012, g), 'plate', steer)
mesh_object('Plate front bracket', rbox((.080, .040, .012), .004, Matrix.Translation((.520, 0, .756))), 'black', steer)
text_object('Plate front text', 'TN 07 B 1955', .036, t @ Matrix.Translation((0, -.001, .0022)), 'ink', .0008, steer)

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


hub_touch = ('Front spindle', 'Rear spindle', 'Headstock', 'Front brake plate', 'Rear brake plate')
report = {'Steering': check(steer, axis, list(range(-28, 29, 7)), hub_touch),
          'Axle F': check(axles['F'], Vector((0, 1, 0)), [0, 4, 9], hub_touch),
          'Axle R': check(axles['R'], Vector((0, 1, 0)), [0, 4, 9], hub_touch + ('Chain',))}
print('CLEARANCE', json.dumps(report))
(out / 'clearance.json').write_text(json.dumps(report, indent=1))
tris = sum(len(o.data.polygons) for o in car.objects if o.type == 'MESH')
print('TRIANGLES', tris, 'OBJECTS', len(car.objects))
bpy.ops.wm.save_as_mainfile(filepath=str(out / 'bullet.blend'))
bpy.ops.export_scene.gltf(filepath=str(out / 'bullet.glb'), export_format='GLB', export_apply=True,
                          export_yup=True, export_cameras=False, export_lights=False)
print('saved', out)
