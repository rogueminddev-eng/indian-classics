"""Assemble the Royal Enfield Himalayan 450 in BlenderCLI.

blender model/build.py PARTS_DIR OUT_DIR [decimate_ratio]

Loads the polygonised panels from mesh.py, adds the turned and boxed trim
(spoked wheels, forks, crash bars, exhaust, frame, chain and controls), sets the
steering and axle pivots, checks steering and wheel clearance, then saves
himalayan.blend and exports himalayan.glb.
"""
import json
import sys
from math import atan, copysign, cos, sin, pi, radians, sqrt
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import marks as F

AXLE_X, RF, RR, RAKE, fork_x = F.AXLE_X, F.RF, F.RR, F.RAKE, F.fork_x


def P(tile, y, X, Y):
    """A mark on the side picture, at its true place y metres to the left of centre."""
    x, z = F.one(tile, y, X, Y)
    return Vector((x, y, z))


for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob)
scene = bpy.context.scene
scene.unit_settings.system = 'METRIC'
car = bpy.data.collections.new('Himalayan')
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
    'paint': material('Himalayan paint', (.0055, .0055, .0065), 0, .16, .95),
    'gold': material('Gold trim', (.44, .23, .055), .55, .36),
    'rim': material('Gold rim', (.52, .29, .085), .85, .33),
    'matte': material('Matt plastic', (.024, .025, .027), 0, .52),
    'black': material('Satin black', (.013, .013, .015), .25, .40),
    'frame': material('Frame enamel', (.016, .017, .019), .2, .36, .3),
    'engine': material('Engine grey', (.034, .035, .038), .45, .42),
    'seat': material('Seat fabric', (.021, .022, .024), 0, .72),
    'panel': material('Dial screen', (.008, .009, .012), 0, .10, .9),
    'chrome': material('Chrome', (.93, .93, .95), 1, .06),
    'mirror': material('Mirror glass', (.80, .83, .86), 1, .03),
    'alloy': material('Bright alloy', (.46, .46, .47), .95, .33),
    'guard': material('Grey guard', (.115, .118, .122), .45, .42),
    'satin': material('Satin steel', (.29, .27, .25), .95, .36),
    'bronze': material('Heated steel', (.30, .235, .165), 1, .30),
    'disc': material('Brake disc', (.58, .58, .60), 1, .28),
    'steel': material('Spoke steel', (.72, .72, .74), 1, .22),
    'spring': material('White spring', (.78, .78, .77), 0, .30, .5),
    'fluid': material('Fluid pot', (.42, .34, .25), 0, .30, .3),
    'tyre': material('Tyre rubber', (.011, .011, .012), 0, .74),
    'rubber': material('Moulded rubber', (.016, .016, .017), 0, .6),
    'chain': material('Chain', (.20, .19, .17), .9, .42),
    'screen': material('Fly screen', (.10, .11, .12), 0, .05, .3, .30),
    'lens': material('Headlamp glass', (.92, .94, .96), 0, .03, 0, .28, 1),
    'clear': material('Lamp cover', (.90, .92, .94), 0, .05, 0, .34),
    'reflector': material('Reflector', (.95, .95, .95), 1, .18),
    'lampglass': material('Headlamp', (.72, .75, .78), .55, .16, .8, 1, 0, .05),
    'tail': material('Tail lamp', (.42, .006, .005), 0, .12, 0, 1, 0, .1),
    'amber': material('Indicator', (.85, .20, .004), 0, .14, 0, 1, 0, .1),
    'plate': material('Number plate', (.92, .92, .90), 0, .35),
    'ink': material('Plate lettering', (.012, .012, .014), 0, .45),
    'red': material('Stop switch', (.50, .02, .05), 0, .35),
    'yellow': material('Horn button', (.75, .55, .02), 0, .35),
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


mirror_y = lambda p, s: Vector((p[0], s * p[1], p[2]))

# The steering pivot leans back with the forks: its own z axis is the steering axis.
axis = Vector((-RAKE, 0, 1)).normalized()
head = Vector((fork_x(.90) - .055, 0, .90))
steer = empty('Steering pivot', head)
steer.rotation_mode = 'QUATERNION'
steer.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(axis)
bpy.context.view_layer.update()

# --- Wheels: 21 inch front, 17 inch rear, tubeless rims with spokes to the edges ---


def tyre_profile(R, W, r0):
    h = R - r0
    half = [(0, .66), (.10, .82), (.30, .97), (.50, 1.0), (.68, .96), (.80, .87), (.89, .70), (.955, .46), (.99, .20), (1.0, 0)]
    left = [(r0 + h * a, -W / 2 * b) for a, b in half]
    return left + [(r, -w) for r, w in left[-2::-1]]


def tread(profile, frame, front, segments=680):
    """Block-pattern dual-purpose tyre: a stepped centre row between staggered shoulder blocks."""
    rmax, wmax = max(p[0] for p in profile), max(p[1] for p in profile)
    fine = []
    for (r0, a0), (r1, a1) in zip(profile, profile[1:]):
        k = max(1, int(np.hypot(r1 - r0, a1 - a0) / .0034)) if min(r0, r1) > rmax - .046 else 2
        fine += [(r0 + (r1 - r0) * i / k, a0 + (a1 - a0) * i / k) for i in range(k)]
    fine.append(profile[-1])
    N = 34 if front else 28
    ts = 2 * pi * np.arange(segments) / segments
    width = .0026 if front else .0036

    def groove(r, a):
        """Depth of the cut at every angle for one ring: cup-shaped blocks, the same on both sides."""
        aq = abs(a) / wmax
        step = 2 * pi * r / N
        ph = -N * ts / (2 * pi)
        near = lambda s: np.abs((ph - s + .5) % 1 - .5) * step
        u = ph % 1
        wall = .20 + .20 * np.clip(u / .42, 0, 1)
        inner, outer = near(0), near(.42 - .30 * np.clip((aq - .40) / .60, 0, 1))
        d = np.minimum(np.hypot(inner, max(aq - .20, 0) * wmax), np.hypot(outer, max(.40 - aq, 0) * wmax))
        off = np.maximum(np.maximum(-u, u - .42), 0) * step
        d = np.minimum(d, np.hypot((aq - wall) * wmax, off))
        fade = np.clip((r - (rmax - (.034 if front else .043))) / .010, 0, 1)
        return (.0065 if front else .0080) * np.clip((width - d) / .0016 + .5, 0, 1) * fade

    def build(bm):
        rings = []
        for r, a in fine:
            cut = groove(r, a) if r > rmax - .046 else np.zeros(segments)
            rings.append([bm.verts.new(frame @ Vector(((r - c) * cos(t), (r - c) * sin(t), a * (1 - c / wmax * .6)))) for t, c in zip(ts, cut)])
        for k in range(len(rings) - 1):
            for i in range(segments):
                j = (i + 1) % segments
                bm.faces.new((rings[k][i], rings[k][j], rings[k + 1][j], rings[k + 1][i]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return build


def rim_section(b, w):
    """Gold rim: b is the bead radius, w half the width over the lips."""
    half = [(b - .0010, -w + .002), (b + .0075, -w), (b + .0102, -w + .0015), (b + .0100, -w + .004), (b + .0010, -w + .0055), (b - .0070, -w + .0060), (b - .0125, -w * .74), (b - .0125, -w * .45), (b - .0190, -w * .20), (b - .0200, 0)]
    out_ = half + [(r, -a) for r, a in half[-2::-1]]
    return out_ + [(b - .004, w * .7), (b - .012, w * .2), (b - .012, -w * .2), (b - .004, -w * .7), out_[0]]


def disc(radius, inner, y, x, z, holes, rings, name, parent, arms, hub_r, twist):
    """Floating brake disc: drilled ring on a black spider."""
    f = axis_frame(Vector((x, y, z)), (0, 1, 0), (1, 0, 0))
    mesh_object(name, lathe([(inner, -.0025), (radius, -.0025), (radius, .0025), (inner, .0025), (inner, -.0025)], 120, f), 'disc', parent)
    spots = [rod(f @ Vector((rr * cos(a), rr * sin(a), -.0028)), f @ Vector((rr * cos(a), rr * sin(a), .0028)), .0023, 8) for q, rr in enumerate(rings) for a in np.linspace(0, 2 * pi, holes, endpoint=False) + q * pi / holes]
    mesh_object(name + ' holes', merged(*spots), 'black', parent)
    parts_ = [lathe([(inner - .012, -.002), (inner + .002, -.002), (inner + .002, .002), (inner - .012, .002), (inner - .012, -.002)], 96, f)]
    for a in np.linspace(0, 2 * pi, arms, endpoint=False):
        for t in (-twist, twist):
            parts_.append(bar(f @ Vector((hub_r * cos(a), hub_r * sin(a), 0)), f @ Vector(((inner - .006) * cos(a + t), (inner - .006) * sin(a + t), 0)), .014, .004, .001, (0, 1, 0)))
    mesh_object(name + ' carrier', merged(*parts_), 'matte', parent)
    mesh_object(name + ' buttons', merged(*[rod(f @ Vector((inner * cos(a), inner * sin(a), -.0036)), f @ Vector((inner * cos(a), inner * sin(a), .0036)), .0065, 16) for a in np.linspace(0, 2 * pi, arms * 2, endpoint=False) + .2]), 'steel', parent)


axles = {}
for tag, x, parent, R, W, bead, lip, count in (('F', AXLE_X, steer, RF, .090, .2715, .0330, 36), ('R', -AXLE_X, None, RR, .1425, .2210, .0480, 32)):
    axle = axles[tag] = empty('Axle ' + tag, (x, 0, R), parent)
    frame = axis_frame(Vector((x, 0, R)), (0, 1, 0), (1, 0, 0))
    mesh_object('Tyre ' + tag, tread(tyre_profile(R, W, bead + .003), frame, tag == 'F'), 'tyre', axle, sharp=42)
    mesh_object('Rim ' + tag, lathe(rim_section(bead, lip), 144, frame), 'rim', axle)
    if tag == 'F':
        hub = [(.016, -.072), (.030, -.072), (.034, -.064), (.066, -.062), (.0735, -.060), (.0735, -.050), (.062, -.044), (.036, -.030), (.034, .012), (.046, .026), (.060, .032), (.060, .040), (.052, .046), (.050, .060), (.016, .060)]
        flange, ry = (.070, .058), (.055, .036)
    else:
        hub = [(.018, -.084), (.040, -.084), (.050, -.078), (.056, -.060), (.064, -.056), (.064, -.046), (.044, -.034), (.042, .030), (.060, .040), (.084, .046), (.086, .080), (.060, .090), (.018, .090)]
        flange, ry = (.060, .072), (.051, .044)
    mesh_object('Hub ' + tag, lathe(hub, 72, frame), 'matte', axle)
    if tag == 'F':
        mesh_object('Hub ribs', merged(*[bar(frame @ Vector((.030 * cos(a), .030 * sin(a), -.064)), frame @ Vector((.069 * cos(a), .069 * sin(a), -.062)), .007, .010, .002, (0, 1, 0)) for a in np.linspace(0, 2 * pi, 9, endpoint=False)]), 'matte', axle)
    else:
        mesh_object('Speed sensor ring', lathe([(.040, -.0855), (.048, -.0855), (.048, -.0825), (.040, -.0825), (.040, -.0855)], 60, frame), 'steel', axle)
    spokes, nipples = [], []
    for k in range(count):
        side = 1 if k % 2 else -1
        lean = 1 if (k // 2) % 2 else -1
        a1 = 2 * pi * (k + (.18 * lean)) / count
        a0 = a1 - lean * radians(58 if tag == 'F' else 50)
        fl, sy = flange[side > 0], ry[side > 0]
        p0 = frame @ Vector((fl * cos(a0), fl * sin(a0), side * sy))
        p1 = frame @ Vector(((bead - .010) * cos(a1), (bead - .010) * sin(a1), side * lip * .60))
        d_ = (p1 - p0).normalized()
        spokes.append(rod(p0, p1, .0018, 6))
        nipples.append(rod(p1 - d_ * .018, p1 + d_ * .002, .0032, 6))
        nipples.append(lathe([(0, -.004), (.006, -.003), (.0085, .003), (0, .003)], 12, axis_frame(p1 + d_ * .003, d_)))
    mesh_object('Spokes ' + tag, merged(*spokes), 'steel', axle)
    mesh_object('Spoke seats ' + tag, merged(*nipples[1::2]), 'rim', axle)
    mesh_object('Spoke nipples ' + tag, merged(*nipples[::2]), 'steel', axle)
    mesh_object('Valve ' + tag, rod(frame @ Vector((bead - .014, .010, 0)), frame @ Vector((bead - .050, .010, 0)), .004), 'black', axle)
disc(.160, .118, .0630, AXLE_X, RF, 24, (.129, .143, .152), 'Front disc', axles['F'], 6, .046, .26)
disc(.135, .100, -.0905, -AXLE_X, RR, 20, (.110, .126), 'Rear disc', axles['R'], 6, .052, .24)
teeth = []
for k in range(45 * 4):
    t = 2 * pi * k / (45 * 4)
    q = .1155 if k % 4 in (0, 1) else .1090
    teeth.append((q * cos(t), q * sin(t)))
mesh_object('Rear sprocket', prism(teeth, .007, face_frame(Vector((-AXLE_X, .1085, RR)), (0, 1, 0)), 0), 'frame', axles['R'], smooth=False)

# --- Front end: everything here turns with the bars ---
FY = .100
for sd, k in (('L', 1), ('R', -1)):
    leg = lambda z: Vector((fork_x(z), k * FY, z))
    f = axis_frame(leg(.60), (-RAKE, 0, 1))
    lean = sqrt(1 + RAKE ** 2)
    L = (1.066 - .60) * lean
    mesh_object('Fork tube ' + sd, lathe([(.0225, -.004), (.0285, -.003), (.0290, .012), (.0262, .016), (.0262, .10), (.0285, .14), (.0285, .27), (.0262, .30), (.0262, L), (.020, L), (.0, L)], 48, f), 'black', steer)
    mesh_object('Fork stanchion ' + sd, rod(leg(.385), leg(.61), .0215, 36), 'chrome', steer)
    mesh_object('Fork seal ' + sd, lathe([(.0216, -.012), (.0262, -.010), (.0275, -.002), (.0275, .004), (.0225, .004)], 40, f), 'rubber', steer)
    load_part('Fork guard ' + sd, ['matte'], steer)
    load_part('Fork lug ' + sd, ['matte'], steer)
    mesh_object('Fork cap ' + sd, merged(lathe([(.0, L + .010), (.017, L + .010), (.0195, L + .007), (.0215, L), (.0215, L - .004)], 40, f), lathe([(0, L + .016), (.0105, L + .016), (.0105, L + .009)], 6, f)), 'black', steer)
    mesh_object('Fork bolt ' + sd, merged(*[merged(lathe([(.0092, -.004), (.0092, .001), (.0075, .003), (.0040, .003), (.0036, .000), (0, .000)], 24, axis_frame(Vector((x, k * y, z)), (0, k, 0)))) for x, y, z in ((.725, .1475, .402),)]), 'steel', steer)
    mesh_object('Axle end ' + sd, lathe([(.0165, -.004), (.0165, .002), (.0145, .004), (.0095, .004), (.0085, -.002), (0, -.002)], 32, axis_frame(Vector((AXLE_X, k * .127, RF)), (0, k, 0))), 'steel', steer)
    # Mudguard stay, bolted to the lug.
    out_ = [P('s6', -.108, *q) for q in ((366, 398), (420, 420), (598, 484), (618, 505), (612, 612), (560, 545), (395, 482), (340, 420))]
    mesh_object('Mudguard stay ' + sd, prism([(-p.x, p.z) for p in out_], .006, face_frame(Vector((0, k * .108, 0)), (0, 1, 0)), .002) if k > 0 else prism([(-p.x, p.z) for p in out_], .006, face_frame(Vector((0, -.102, 0)), (0, 1, 0)), .002), 'matte', steer)
    mesh_object('Mudguard bracket ' + sd, merged(bar((.640, k * .105, .428), (.700, k * .106, .372), .010, .030, .003, (0, 1, 0)), bar((.690, k * .105, .395), (.715, k * .106, .345), .010, .024, .003, (0, 1, 0))), 'matte', steer)
    mesh_object('Mudguard bolts ' + sd, merged(*[lathe([(.0085 * q, -.004), (.0085 * q, .001), (.007 * q, .003), (.0035, .003), (.003, .001), (0, .001)], 20, axis_frame(Vector((x, k * .1115, z)), (0, k, 0))) for x, z, q in ((.617, .419, 1), (.686, .366, .7), (.670, .401, .7))]), 'steel', steer)
    # Clamp collars of both yokes.
    for nm, z0, h in (('Top', 1.040, .020), ('Lower', .868, .022)):
        g = axis_frame(leg(z0), (-RAKE, 0, 1))
        mesh_object(f'{nm} yoke collar {sd}', merged(lathe([(.027, -h), (.0345, -h + .003), (.0345, h - .003), (.027, h)], 40, g), rbox((.030, .018, h * 1.7), .004, g @ Matrix.Translation((.0, 0, 0)) @ Matrix.Translation((0, 0, 0)))), 'black', steer)
    mesh_object('Yoke bolt ' + sd, rod(Vector((.431, k * .078, 1.067 - .012)), Vector((.445, k * .086, 1.061 - .012)), .0055, 6), 'steel', steer)
top, low = Vector((fork_x(1.040), 0, 1.040)), Vector((fork_x(.868), 0, .868))
tilt = Matrix.Rotation(-atan(RAKE), 4, 'Y')
mesh_object('Top yoke', merged(rbox((.066, .160, .026), .010, Matrix.Translation(top + Vector((-.022, 0, .010))) @ tilt, 4), lathe([(0, .016), (.018, .016), (.021, .012), (.021, 0)], 36, axis_frame(top + Vector((-.040, 0, .018)), (-RAKE, 0, 1)))), 'black', steer)
mesh_object('Lower yoke', rbox((.066, .160, .032), .010, Matrix.Translation(low + Vector((-.026, 0, -.013))) @ tilt, 4), 'black', steer)
mesh_object('Steering stem', rod(low + Vector((-.055, 0, -.02)), top + Vector((-.055, 0, 0)), .016), 'black', steer)
mesh_object('Ignition lock', merged(lathe([(.017, 0), (.0215, .002), (.0215, .010), (.018, .012), (0, .012)], 40, axis_frame(top + Vector((-.012, -.002, .022)), (-RAKE, 0, 1)))), 'black', steer)
mesh_object('Ignition face', lathe([(.0165, .0125), (0, .0125)], 40, axis_frame(top + Vector((-.012, -.002, .022)), (-RAKE, 0, 1))), 'steel', steer)
mesh_object('Front spindle', rod((AXLE_X, -.120, RF), (AXLE_X, .120, RF), .010), 'steel', steer)
for sd, k in (('L', 1), ('R', -1)):
    # Reflector and name on each guard, both running down the leg.
    q0, q1 = P('s6', -.150, 670, 294), P('s6', -.150, 794, 524)
    down = (q1 - q0).normalized()
    fr = Matrix((down, Vector((0, k, 0)).cross(down), Vector((0, k, 0)))).transposed().to_4x4()
    mid = (q0 + q1) / 2
    fr.translation = Vector((mid.x, k * .1480, mid.z))
    ob = word('Fork name ' + sd, 'HIM\u039bL\u039bY\u039bN', (q1 - q0).length, .0185, fr, 'gold', .0004, 1.04)
    conform(ob, bpy.data.objects['Fork guard ' + sd], (0, k, 0), .0003)
    ob.parent, ob.matrix_parent_inverse = steer, steer.matrix_world.inverted()
    mesh_object('Fork reflector ' + sd, prism(stadium(.026, .080), .008, Matrix((Vector((0, k, 0)), Vector((0, k, 0)).cross(down) * -1, down)).transposed().to_4x4(), .002), 'amber', steer)
    ob_ = bpy.data.objects['Fork reflector ' + sd]
    ob_.data.transform(Matrix.Translation((.670, k * .1520, .501)))
# Front caliper, on the left behind the leg.
cc = [P('s6', .07, *q) for q in ((515, 612), (575, 612), (600, 650), (600, 780), (515, 790), (500, 700), (498, 650))]
cal = [(-p.x, p.z) for p in cc]
mesh_object('Front caliper', merged(prism(cal, .024, face_frame(Vector((0, .1000, 0)), (0, 1, 0)), .005), prism(cal, .012, face_frame(Vector((0, .0560, 0)), (0, 1, 0)), .004), rbox((.014, .040, .085), .003, Matrix.Translation((P('s6', .07, 505, 710).x - .008, .076, P('s6', .07, 505, 710).z)))), 'black', steer)
mesh_object('Front caliper bracket', merged(bar(P('s6', .092, 590, 620), P('s6', .098, 690, 560), .008, .030, .003, (0, 1, 0)), bar(P('s6', .092, 590, 760), P('s6', .098, 700, 680), .008, .024, .003, (0, 1, 0))), 'matte', steer)
hose = [P('s6', y, *q) for y, q in ((.092, (560, 600)), (.110, (480, 545)), (.112, (470, 460)), (.108, (430, 350)), (.098, (400, 200)), (.085, (375, 60)))]
mesh_object('Front brake hose', tube(hose + [Vector((.440, .066, .93)), Vector((.418, .050, 1.02))], .0040, 8, n=10), 'rubber', steer)
wire = [P('s6', y, *q) for y, q in ((-.110, (505, 290)), (-.114, (470, 300)), (-.114, (440, 285)), (-.112, (400, 190)), (-.108, (378, 95)), (-.100, (400, 70)), (-.100, (430, 130)), (-.106, (455, 215)), (-.110, (490, 285)))]
mesh_object('Wheel sensor wire', tube(wire, .0020, 6, n=8), 'guard', steer)
mesh_object('Sensor wire clip', rbox((.022, .008, .012), .002, Matrix.Translation(P('s6', -.112, 505, 292)), 2), 'steel', steer)


def guard(name, centre, r, a0, a1, half, drop, parent, mat, skew=(0, 0), depth=None, q=2.6, th=.0022):
    """A mudguard round the tyre whose skirt depth can change along its length."""
    N, depth = 72, depth or (lambda a: 1)

    def build(bm):
        rows = []
        for i in range(N + 1):
            a = a0 + (a1 - a0) * i / N
            sec = []
            for j in range(25):
                u = j / 12 - 1
                t = u * pi / 2
                sec.append((half * copysign(abs(sin(t)) ** (2 / q), t) if u else 0, r - drop * depth(a) * (1 - abs(cos(t)) ** (2 / q))))
            place = lambda y, rr: Vector((centre[0] + rr * cos(radians(a + (skew[0] * (1 - i / N) + skew[1] * i / N) * (r - rr) / drop)), y, centre[1] + rr * sin(radians(a + (skew[0] * (1 - i / N) + skew[1] * i / N) * (r - rr) / drop))))
            rows.append([bm.verts.new(place(y, rr)) for y, rr in sec] + [bm.verts.new(place(y * (1 - th / half), rr - th)) for y, rr in sec[::-1]])
        m = len(rows[0])
        for i in range(N):
            for j in range(m):
                bm.faces.new((rows[i][j], rows[i][(j + 1) % m], rows[i + 1][(j + 1) % m], rows[i + 1][j]))
        n = m // 2
        for row in (rows[0], rows[-1]):
            for j in range(n - 1):
                bm.faces.new((row[j], row[j + 1], row[2 * n - 2 - j], row[2 * n - 1 - j]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return mesh_object(name, build, mat, parent, sharp=50)


wc = (AXLE_X, RF + .001)
guard('Front mudguard', wc, .384, 87, 162, .066, .060, steer, 'matte', (12, 0), lambda a: .55 + .70 * min(1, max(0, (a - 96) / 14)) - .35 * min(1, max(0, (a - 135) / 20)))
guard('Front mudguard flap', wc, .387, 159, 197, .064, .056, steer, 'matte', (0, -7), lambda a: .80 + .20 * (a - 159) / 38, 3.0)
mesh_object('Mudguard rivets', merged(*[lathe([(.006, -.004), (.006, .001), (.004, .002), (0, .002)], 16, axis_frame(Vector((P('s6', -.066, 254, 582).x, k * .0660, P('s6', -.066, 254, 582).z)), (0, k, 0))) for k in (1, -1)]), 'steel', steer)
load_part('Beak', ['paint', 'gold'], steer, keep=.6)
mesh_object('Beak bracket', merged(rbox((.090, .070, .010), .003, Matrix.Translation((.560, 0, .826)) @ Matrix.Rotation(.10, 4, 'Y')), bar((.470, 0, .835), (.545, 0, .826), .060, .014, .003)), 'black', steer)

# --- Handlebar and controls ---
bars = [(.372, 0, 1.100), (.372, -.050, 1.100), (.370, -.082, 1.100), (.360, -.112, 1.112), (.345, -.146, 1.142), (.332, -.178, 1.155), (.318, -.215, 1.153), (.292, -.282, 1.149), (.238, -.418, 1.144)]
half = smooth_path(bars, 5)
full = [Vector((p.x, -p.y, p.z)) for p in half[:0:-1]] + half
mesh_object('Handlebar', sweep(full, superellipse(1, 1, 2, 20), (0, 0, 1), scale=[(max(.0111, .0145 - .10 * max(0, abs(p.y) - .10)),) * 2 for p in full]), 'black', steer)
mesh_object('Bar clamps', merged(*[rbox((.046, .030, .066), .012, Matrix.Translation((.376, k * .052, 1.090)) @ tilt, 4) for k in (1, -1)]), 'black', steer)
mesh_object('Bar clamp bolts', merged(*[rod(Vector((.372 + dx, k * .052, 1.122 - dx * .35)), Vector((.370 + dx, k * .052, 1.1275 - dx * .35)), .0050, 12) for k in (1, -1) for dx in (-.011, .011)]), 'steel', steer)
for sd, k in (('L', 1), ('R', -1)):
    mir = lambda v: Vector((v[0], -k * v[1], v[2]))
    g0, g1 = mir((.2885, -.290, 1.1487)), mir((.241, -.411, 1.1441))
    d_ = g1 - g0
    prof = [(.0112, 0), (.0185, .001), (.0185, .005), (.0160, .007)]
    prof += [(.0160 + .0008 * (i % 2), .008 + i * .0026) for i in range(44)] + [(.0165, .124), (.0112, .125)]
    mesh_object('Grip ' + sd, lathe(prof, 32, axis_frame(g0, d_)), 'rubber', steer)
    mesh_object('Bar end ' + sd, lathe([(.0112, -.004), (.0170, -.003), (.0185, .003), (.0185, .010), (.0160, .014), (.0080, .014), (.0070, .010), (0, .010)], 32, axis_frame(g1 + d_.normalized() * .003, d_)), 'black', steer)
    sw = mir((.303, -.258, 1.151))
    gf = axis_frame(sw, d_)
    mesh_object('Switch block ' + sd, merged(rbox((.056, .060, .052), .013, gf @ Matrix.Translation((0, -.004, 0)), 4), rbox((.036, .022, .034), .006, gf @ Matrix.Translation((0, -.030, .0)), 3)), 'matte', steer)
    mesh_object('Switch buttons ' + sd, merged(rbox((.012, .010, .012), .002, Matrix.Translation(sw + Vector((-.024, 0, .008)))), rbox((.012, .016, .008), .002, Matrix.Translation(sw + Vector((-.022, 0, -.014))))), 'rubber', steer)
    base = mir((.309, -.200, 1.157))
    mesh_object('Lever perch ' + sd, merged(rbox((.040, .026, .034), .008, Matrix.Translation(base + Vector((.004, 0, 0))), 3), rbox((.034, .024, .014), .004, Matrix.Translation(base + Vector((.032, 0, .002))))), 'black', steer)
    lv = [base + mir((.036, .004, .002)) - Vector((0, 0, 0)), mir((.366, -.235, 1.150)), mir((.366, -.300, 1.141)), mir((.360, -.360, 1.132)), mir((.347, -.405, 1.126))]
    mesh_object('Lever ' + sd, sweep(smooth_path(lv, 6), superellipse(.0070, .0042, 2.4, 12), (0, 0, 1)), 'black', steer)
    mesh_object('Lever ball ' + sd, lathe([(0, -.0085), (.006, -.006), (.0085, 0), (.006, .006), (0, .0085)], 20, axis_frame(lv[-1], (0, 1, 0))), 'black', steer)
    # Round mirrors on cranked stalks.
    st = [mir(v) for v in ((.300, -.199, 1.170), (.290, -.199, 1.215), (.287, -.199, 1.240), (.282, -.207, 1.276), (.268, -.252, 1.318), (.252, -.302, 1.366), (.246, -.323, 1.380))]
    mesh_object('Mirror stalk ' + sd, tube(st[1:], .0052, 6, n=14), 'black', steer)
    mesh_object('Mirror boot ' + sd, lathe([(0, 0), (.0110, .001), (.0110, .042), (.0095, .046), (0, .046)], 24, axis_frame(st[0], st[2] - st[0])), 'rubber', steer)
    mc = mir((.223, -.3335, 1.3770))
    nf = axis_frame(mc, mir((-1, .06, -.02)))
    mesh_object('Mirror shell ' + sd, lathe([(.0500, .006), (.0515, .003), (.0510, -.002), (.0450, -.012), (.030, -.020), (.012, -.023), (0, -.023)], 56, nf), 'black', steer)
    mesh_object('Mirror glass ' + sd, lathe([(.0495, .0055), (0, .0055)], 56, nf), 'mirror', steer)
    mesh_object('Mirror joint ' + sd, rod(mc + Vector((.016, 0, .004)), st[-1], .0085, 18), 'black', steer)
rs = Vector((.366, -.176, 1.170))
mesh_object('Brake reservoir', merged(rbox((.052, .056, .030), .006, Matrix.Translation(rs) @ Matrix.Rotation(.04, 4, 'Y'), 3), rbox((.056, .060, .008), .003, Matrix.Translation(rs + Vector((0, 0, .018))) @ Matrix.Rotation(.04, 4, 'Y'), 2)), 'black', steer)
mesh_object('Stop switch', rbox((.012, .026, .008), .003, Matrix.Translation((.298, -.258, 1.180)), 2), 'red', steer)
mesh_object('Horn button', rbox((.006, .020, .009), .002, Matrix.Translation((.271, .262, 1.132)), 2), 'yellow', steer)
for nm, pts in (('Brake line', [(.360, -.150, 1.150), (.405, -.110, 1.140), (.440, -.070, 1.125), (.458, -.045, 1.085), (.440, -.030, 1.040), (.420, -.020, 1.000)]),
                ('Clutch cable', [(.352, .185, 1.152), (.392, .140, 1.142), (.424, .090, 1.120), (.436, .060, 1.080), (.436, .045, 1.060)]),
                ('Switch wiring', [(.310, .235, 1.140), (.350, .160, 1.128), (.405, .100, 1.110), (.440, .060, 1.080), (.425, .030, 1.030)])):
    mesh_object(nm, tube(pts, .0042, 8, n=10), 'rubber', steer)

# --- Lamp, dial and screen, carried by the frame ---
n = Vector((.998, 0, -.030)).normalized()
lc = P('s3', 0, 962, 858)
f = axis_frame(lc, n)
mesh_object('Headlamp shell', lathe([(0, -.092), (.040, -.090), (.062, -.080), (.074, -.050), (.0835, -.040), (.0865, -.004), (.0865, .004), (.0835, .008), (.0815, .004)], 96, f), 'black')
mesh_object('Headlamp fins', merged(*[lathe([(.060, a), (.0800 - abs(i - 3) * .001, a), (.0800 - abs(i - 3) * .001, a + .0026), (.060, a + .0026)], 60, f) for i, a in enumerate(np.linspace(-.088, -.052, 6))]), 'black')
mesh_object('Headlamp lens', lathe([(.0815, .003), (.078, .010), (.064, .0165), (.040, .0215), (.0, .0235)], 96, f), 'lens')
mesh_object('Headlamp bowl', lathe([(.0810, .002), (.072, -.006), (.050, -.020), (.030, -.028), (.0, -.030)], 72, f), 'reflector')
mesh_object('Headlamp cells', merged(*[lathe([(0, .004), (.006, .003), (.0145, -.004), (.017, -.014)], 20, f @ Matrix.Translation((.045 * cos(a), .045 * sin(a), -.004))) for a in np.linspace(0, 2 * pi, 6, endpoint=False) + .52]), 'lampglass')
mesh_object('Headlamp bars', merged(rbox((.150, .008, .012), .002, f @ Matrix.Translation((0, 0, .001))), *[bar(f @ Vector((.024 * cos(a), .024 * sin(a), 0)), f @ Vector((.076 * cos(a), .076 * sin(a), 0)), .005, .012, .001, n) for a in (pi / 3, 2 * pi / 3, 4 * pi / 3, 5 * pi / 3)]), 'chrome')
ln = [P('s3', -.10, 655, 670), P('s3', -.10, 735, 470)]
dn = Vector((-(ln[1].z - ln[0].z), 0, ln[1].x - ln[0].x)).normalized()
dc = (P('s3', 0, 658, 672) + P('s3', 0, 740, 472)) / 2
f = axis_frame(dc, dn)
mesh_object('Dial case', lathe([(0, -.040), (.044, -.040), (.052, -.034), (.056, -.014), (.0610, -.012), (.0615, .002), (.0590, .005), (.0565, .003)], 72, f), 'black')
mesh_object('Dial glass', lathe([(.0568, .0028), (0, .0028)], 72, f), 'panel')
up_ = Vector((0, 0, 1))
gf = face_frame(dc + dn * .0031, dn)
mesh_object('Dial arc', merged(*[bar(gf @ Vector((0, .047 * cos(a), .047 * sin(a))), gf @ Vector((0, .053 * cos(a), .053 * sin(a))), .0016, .0004, 0, dn) for a in np.linspace(radians(-30), radians(210), 33)]), 'steel')
mesh_object('Dial strip', prism([(-.050, -.018), (.050, -.018), (.046, -.029), (-.046, -.029)], .0004, gf, 0), 'gold')
tf = axis_frame(dc + dn * .0032, dn)
text_object('Dial speed', '0', .036, tf @ Matrix.Translation((0, .010, 0)), 'plate', .0003)
text_object('Dial unit', 'km/h', .009, tf @ Matrix.Translation((0, -.010, 0)), 'plate', .0003)
mesh_object('Dial mounts', merged(*[rod(dc + Vector((.018, k * .048, z)), dc + Vector((.062, k * .044, z - .008)), .0075, 16) for k in (1, -1) for z in (.020, -.040)]), 'rubber')
rows = [[Vector(p) for p in r] for r in F.screen_grid()]


def sheet(rows, th):
    def build(bm):
        ny, nx = len(rows), len(rows[0])
        fr = [[bm.verts.new(p) for p in r] for r in rows]
        bk = [[bm.verts.new(p + Vector((-th, 0, 0))) for p in r] for r in rows]
        for i in range(ny - 1):
            for j in range(nx - 1):
                bm.faces.new((fr[i][j], fr[i][j + 1], fr[i + 1][j + 1], fr[i + 1][j]))
                bm.faces.new((bk[i][j], bk[i + 1][j], bk[i + 1][j + 1], bk[i][j + 1]))
        ring = [(0, j) for j in range(nx)] + [(i, nx - 1) for i in range(1, ny)] + [(ny - 1, j) for j in range(nx - 2, -1, -1)] + [(i, 0) for i in range(ny - 2, 0, -1)]
        for a, b in zip(ring, ring[1:] + ring[:1]):
            bm.faces.new((fr[a[0]][a[1]], bk[a[0]][a[1]], bk[b[0]][b[1]], fr[b[0]][b[1]]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return build


# Resample the marks smoothly up the screen.
cols = list(zip(*rows))
fine = [smooth_path(c, 5) for c in cols]
mesh_object('Screen', sheet([list(r) for r in zip(*fine)], .003), 'screen', sharp=60)
edge = [r[0] for r in rows][::-1] + rows[0][1:-1] + [r[-1] for r in rows]
mesh_object('Screen edge', tube([p + Vector((-.0015, 0, 0)) for p in edge], .0022, 3, n=8), 'screen')
br = [(700, 712), (735, 690), (790, 655), (842, 598), (868, 612), (905, 700), (900, 745), (870, 725), (820, 740), (780, 780), (700, 800), (678, 790)]
for sd, k in (('L', 1), ('R', -1)):
    pts = [P('s3', -.045, *q) for q in br]
    mesh_object('Lamp bracket ' + sd, prism([(-p.x, p.z) for p in pts], .005, face_frame(Vector((0, k * .045, 0)), (0, 1, 0)), .001), 'matte')
    mesh_object('Lamp arm ' + sd, merged(rod(P('s3', k * .045, 755, 780), Vector((.500, k * .016, .952)), .010, 18), rod(Vector((.500, k * .016, .952)), Vector((.400, k * .012, .945)), .009, 18)), 'black')
    mesh_object('Screen bolts ' + sd, merged(*[lathe([(.0065, -.003), (.0065, .002), (.0045, .004), (0, .004)], 18, axis_frame(P('s3', k * .048, *q), (0, k, 0))) for q in ((835, 622), (868, 706), (755, 750))]), 'steel')
    mesh_object('Screen rubbers ' + sd, merged(*[rod(P('s3', k * .055, X - 30, Y + 8), P('s3', k * .058, X + 6, Y - 4), .0090, 20) for X, Y in ((877, 507), (936, 650))]), 'rubber')
    mesh_object('Lamp side bolt ' + sd, merged(rod(P('s3', k * .070, 908, 852), P('s3', k * .092, 908, 852), .010, 24)), 'black')

# --- Tank, seats, plastics ---
load_part('Tank', ['paint', 'gold'], keep=1.2)
load_part('Tank skirt', ['black'])
load_part('Seat', ['seat'], keep=9)
load_part('Pillion seat', ['seat'], keep=9)
load_part('Tail cowl', ['paint'], keep=1.3)
load_part('Tail stalk', ['matte'])
load_part('Rear hugger', ['matte'])
tank = bpy.data.objects['Tank']
# Gold name and peak line across the front of the tank top.
fr = Matrix((Vector((0, -1, 0)), Vector((1, 0, 0)), Vector((0, 0, 1)))).transposed().to_4x4()
fr.translation = Vector((.272, 0, 1.2))
conform(word('Tank top name', 'HIM\u039bL\u039bY\u039bN', .066, .0092, fr, 'gold', .0003, 1.04), tank, (0, 0, 1), .0004)
ridge = [(-.030, .0085), (-.018, .0120), (-.012, .0108), (-.004, .0165), (.002, .0140), (.008, .0170), (.017, .0112), (.022, .0125), (.031, .0085)]
conform(mesh_object('Tank top peaks', merged(*[bar(fr @ Vector((*p, 0)), fr @ Vector((*q, 0)), .0012, .0003, 0) for p, q in zip(ridge, ridge[1:])]), 'gold'), tank, (0, 0, 1), .0004)
for sd, k in (('L', 1), ('R', -1)):
    load_part('Side panel ' + sd, ['paint', 'gold'])
    a = anchors['word'][sd]
    # The name runs down along the gold band.
    q0, q1 = P('s2', -.18, 632.3, 395.0), P('s2', -.18, 832.2, 423.7)
    run = (q1 - q0).normalized() * -k
    fr = Matrix((run, Vector((0, k, 0)).cross(run), Vector((0, k, 0)))).transposed().to_4x4()
    fr.translation = Vector(a[:3])
    ob = word(f'Himalayan {sd}', 'HIM\u039bL\u039bY\u039bN', (q1 - q0).length, .0158, fr, 'ink', .0004, 1.04)
    conform(ob, tank, (0, k, 0), .0003)
    # The dark line that parts the band.
    pts = [Vector(a_[:3]) + Vector(a_[3:]) * .0001 for a_ in anchors['stripe'][sd]]
    mesh_object('Band line ' + sd, sweep(pts, superellipse(.0016, .0004, 3, 8), [Vector((0, 0, 1))] * len(pts)), 'ink')
    # Badge box inside the crash bars.
    pts = [(x, z - (.005 if z < .905 else 0)) for x, z in F.PANEL_PTS]
    y0 = .232
    mesh_object('Badge box ' + sd, prism([(-p[0], p[1]) for p in pts] if k > 0 else [(p[0], p[1]) for p in pts], .034, face_frame(Vector((0, k * (y0 + .010), 0)), (0, k, 0)), .004), 'matte')
    g = face_frame(Vector((0, k * (y0 + .0102), 0)), (0, k, 0))
    ring = [Vector((x, k * (y0 + .0103), z)) for x, z in F.rounded(F.PANEL_LINE)]
    mesh_object('Badge outline ' + sd, tube(ring, .0014, 1, closed=True, n=8), 'gold')
    q0, q1 = P('s3', -.243, 447.0, 1012.2), P('s3', -.243, 603.0, 1027.8)
    run = (q1 - q0).normalized() * -k
    fr = Matrix((run, Vector((0, k, 0)).cross(run), Vector((0, k, 0)))).transposed().to_4x4()
    mid = P('s3', -.243, 525.0, 1020.0)
    fr.translation = Vector((mid.x, k * (y0 + .0102), mid.z))
    word('Royal Enfield ' + sd, 'ROYAL ENFIELD', (q1 - q0).length, .0125, fr, 'gold', .0005, 1.06)
    for (a_, b_), h_ in [(((613.2, 1024.2), (681.0, 1032.6)), 0.0062), (((613.2, 1035.6), (660.0, 1040.4)), 0.0014), (((420.0, 1007.4), (439.2, 1009.8)), 0.004), (((414.0, 1015.2), (439.2, 1017.6)), 0.0028)]:
        u, v = P('s3', -.243, *a_), P('s3', -.243, *b_)
        u.y = v.y = k * (y0 + .0104)
        mesh_object(f'Badge flash {sd} {a_[1]}', bar(u, v, .0008, h_, 0), 'gold')
    # Crash bars.
    rail = [Vector((x, -k * y, z)) for x, y, z in F.RAIL]
    mesh_object('Crash bar ' + sd, tube(rail[:-1], .0112, 6, closed=True, n=18), 'black')
    mesh_object('Crash bar strut ' + sd, merged(rod(Vector((.330, k * .222, .738)), Vector((.300, k * .150, .700)), .010, 16), bar(Vector((.296, k * .205, .748)), Vector((.292, k * .165, .690)), .010, .040, .003, (1, 0, 0)), rod(Vector((.606, k * .152, .946)), Vector((.612, k * .050, .960)), .010, 16)), 'black')
    loops = []
    for (X0, Y0), (X1, Y1), y in (((452, 1050), (505, 1062), .246), ((565, 1062), (612, 1068), .240), ((492, 955), (540, 965), .244), ((600, 975), (636, 985), .238)):
        u, v = P('s3', -y, X0, Y0), P('s3', -y, X1, Y1)
        h = -.012 if Y0 > 1000 else .012
        u.y = v.y = k * .236
        loops.append(tube([u, u + Vector((.004, k * .004, h)), v + Vector((-.004, k * .004, h)), v], .0024, 3, n=8))
    mesh_object('Strap loops ' + sd, merged(*loops), 'black')
    # Front indicators sit in the nose of the bars.
    ic = Vector((.590, k * .186, .921))
    tw = Matrix.Rotation(-k * .12, 4, 'Z')
    mesh_object('Indicator front ' + sd, rbox((.020, .064, .027), .009, Matrix.Translation(ic + Vector((.012, 0, 0))) @ tw, 4), 'clear')
    mesh_object('Indicator bulb ' + sd, rbox((.007, .040, .008), .003, Matrix.Translation(ic + Vector((.010, 0, 0))) @ tw, 2), 'amber')
    mesh_object('Indicator front base ' + sd, merged(rbox((.032, .070, .033), .010, Matrix.Translation(ic + Vector((-.010, 0, 0))) @ tw, 3), rod(ic + Vector((-.012, 0, -.004)), Vector((.560, k * .150, .915)), .012, 18), rbox((.040, .030, .034), .006, Matrix.Translation((.560, k * .155, .912)), 3)), 'matte')

# --- Luggage rack ---
R1 = [(285, 65, 0), (285, 65, .050), (288, 65, .085), (330, 68, .100), (430, 77, .132), (560, 84, .172), (640, 90, .187), (690, 108, .189), (820, 158, .184), (950, 205, .179), (1077, 291, .173)]
right = [P('s1', -y, X, Y) for X, Y, y in R1]
mesh_object('Rack rail', tube([Vector((p.x, -p.y, p.z)) for p in right[:0:-1]] + right, .0112, 5, n=18), 'black')
pl = [P('s1', 0, 310, 42), P('s1', 0, 655, 80)]
mid, d_ = (pl[0] + pl[1]) / 2, pl[1] - pl[0]
g = Matrix((Vector((0, 1, 0)).cross(Vector((d_.z, 0, -d_.x)).normalized()), Vector((0, 1, 0)), Vector((-d_.z, 0, d_.x)).normalized())).transposed().to_4x4()
g.translation = mid
L = d_.length
ring = [(-L / 2, -.070), (-L / 2 + .02, -.088), (L / 2 - .05, -.120), (L / 2, -.105), (L / 2, .105), (L / 2 - .05, .120), (-L / 2 + .02, .088), (-L / 2, .070)]
mesh_object('Rack plate', merged(sweep([g @ Vector((a, b, 0)) for a, b in ring], superellipse(.010, .0028, 4, 12), g.to_3x3().col[2], closed=True), *[bar(g @ Vector((-L / 2 + .005, y, 0)), g @ Vector((L / 2 - .005, y * 1.15, 0)), .016, .005, .001, g.to_3x3().col[2]) for y in (-.045, 0, .045)], bar(g @ Vector((0, -.095, 0)), g @ Vector((0, .095, 0)), .018, .005, .001, g.to_3x3().col[2])), 'matte')
for sd, k in (('L', 1), ('R', -1)):
    a, b, c = P('s1', k * .108, 435, 92), P('s1', k * .130, 680, 223), P('s1', k * .173, 1077, 291)
    mesh_object('Rack brace ' + sd, merged(rod(a, b, .0100, 18), rod(b - Vector((0, k * .022, 0)), b + Vector((0, k * .010, 0)), .0155, 28), rod(c - Vector((0, k * .060, 0)), c + Vector((0, k * .010, 0)), .0155, 28)), 'black')
    mesh_object('Rack bolts ' + sd, merged(*[lathe([(.0095, -.002), (.0095, .003), (.008, .005), (.0045, .005), (.004, .002), (0, .002)], 24, axis_frame(p + Vector((0, k * .010, 0)), (0, k, 0))) for p in (b, c)]), 'steel')

# --- Tail lamps, plate ---
for sd, k in (('L', 1), ('R', -1)):
    a, b = Vector((-.968, k * .118, .800)), Vector((-.975, k * .224, .802))
    st = Vector((-.952, k * .085, .797))
    mesh_object('Indicator stem ' + sd, merged(rod(st, a, .0125, 22), lathe([(.0125, 0), (.018, .004), (.018, .012), (.0125, .016)], 28, axis_frame(st + Vector((0, k * .010, 0)), (0, k, 0)))), 'rubber')
    sec = superellipse(.0185, .0135, 3, 20)
    pth = [a.lerp(b, t) for t in np.linspace(0, 1, 12)]
    mesh_object('Rear indicator housing ' + sd, sweep([p + Vector((.008, 0, 0)) for p in pth], superellipse(.0225, .0160, 3, 20), (0, 0, 1), scale=[(1 - .28 * i / 11,) * 2 for i in range(12)]), 'black')
    mesh_object('Rear indicator lens ' + sd, sweep([p + Vector((-.004, 0, 0)) for p in pth], superellipse(.0185, .0152, 3, 20), (0, 0, 1), scale=[(1 - .28 * i / 11,) * 2 for i in range(12)]), 'clear')
    mesh_object('Indicator strip ' + sd, bar(a + Vector((-.012, k * .012, .005)), b + Vector((-.010, -k * .012, .004)), .010, .0030, .001), 'amber')
    mesh_object('Tail lamp strip ' + sd, bar(a + Vector((-.012, k * .012, -.005)), b + Vector((-.010, -k * .012, -.004)), .010, .0030, .001), 'tail')
mesh_object('Plate lamp', rbox((.060, .070, .026), .009, Matrix.Translation(P('s1', 0, 135, 378)) @ Matrix.Rotation(-.12, 4, 'Y'), 4), 'matte')
top_, bot_ = P('s1', 0, 150, 414), P('s1', 0, 68, 575)
along = (top_ - bot_).normalized()
nrm = Vector((-along.z, 0, along.x))
o = (top_ + bot_) / 2
fr = Matrix((nrm, Vector((0, -1, 0)), along)).transposed().to_4x4()
fr.translation = o
mesh_object('Plate rear', rbox((.0024, .194, .098), .0011, fr @ Matrix.Translation((.004, 0, 0))), 'plate')
mesh_object('Plate rear backing', merged(rbox((.004, .200, .104), .0018, fr), rbox((.030, .050, .060), .008, fr @ Matrix.Translation((-.016, 0, 0)), 3)), 'black')
tf = Matrix((Vector((0, -1, 0)), along, nrm)).transposed().to_4x4()
tf.translation = o + nrm * .0054
text_object('Plate rear text 1', 'TN 07', .040, tf @ Matrix.Translation((0, .022, 0)), 'ink', .0006)
text_object('Plate rear text 2', 'H 0450', .040, tf @ Matrix.Translation((0, -.022, 0)), 'ink', .0006)
rc = P('s1', 0, 57, 652)
mesh_object('Rear reflector', lathe([(0, .004), (.0225, .004), (.0245, .002), (.0250, -.002)], 40, axis_frame(rc, (-1, 0, .04))), 'tail')
mesh_object('Reflector holder', merged(lathe([(.0275, -.006), (.0275, .001), (.0250, .003)], 40, axis_frame(rc, (-1, 0, .04))), rbox((.012, .036, .046), .004, Matrix.Translation(rc + Vector((.016, 0, .018))), 2)), 'matte')

# --- Frame ---
SPAR, RAILS = .0190, .0150
for sd, k in (('L', 1), ('R', -1)):
    p = lambda t, y, X, Y: P(t, k * y, X, Y)
    mesh_object('Main spar ' + sd, tube([p('s4', .096, 345, 680), p('s4', .100, 400, 575), p('s4', .098, 560, 370), p('s4', .092, 700, 215), p('s4', .085, 860, 60), Vector((.250, k * .070, .870)), Vector((.335, k * .045, .930))], .0225, 6, n=20), 'frame')
    mesh_object('Seat rail ' + sd, tube([p('s1', .072, 1130, 372), p('s1', .076, 1270, 440), p('s2', .084, 190, 590), p('s2', .098, 395, 742), p('s4', .102, 250, 480)], RAILS, 5, n=18), 'frame')
    mesh_object('Upper rail ' + sd, tube([p('s2', .086, 160, 525), p('s2', .094, 330, 502), p('s2', .100, 450, 520), p('s2', .106, 610, 568)], RAILS, 5, n=18), 'frame')
    mesh_object('Seat rail link ' + sd, rod(p('s2', .092, 540, 640), p('s2', .084, 330, 560), .010, 14), 'frame')
    mesh_object('Rail bolt boss ' + sd, rod((-.469, 0, .709), (-.469, k * .086, .709), .0165, 24), 'frame')
    # Pillion peg hanger: a bent tube standing out round the silencer.
    mesh_object('Peg hanger ' + sd, merged(tube([p('s1', .100, 1480, 595), p('s1', .130, 1430, 720), p('s1', .176, 1388, 815), p('s1', .190, 1372, 880), p('s1', .190, 1365, 960)], .0125, 6, n=16), tube([p('s5', .105, 1375, 88), p('s5', .140, 1250, 160), p('s5', .178, 1160, 205), p('s5', .188, 1140, 260)], .0115, 6, n=16)), 'frame')
    mesh_object('Peg mount ' + sd, bar(p('s5', .200, 1085, 245), p('s5', .200, 1110, 330), .012, .040, .003, (0, 1, 0)), 'frame')
    pg = p('s5', .222, 1085, 290)
    mesh_object('Pillion peg ' + sd, merged(rbox((.024, .020, .108), .006, Matrix.Translation(p('s5', .226, 1082, 218)) @ Matrix.Rotation(-.22, 4, 'Y') @ Matrix.Rotation(-k * .06, 4, 'X'), 3), rbox((.034, .030, .026), .005, Matrix.Translation(pg + Vector((.004, 0, -.012))), 3)), 'black')
    # Pivot plate and head bracket with their bolts.
    pts = F.PIVOT_PLATE
    mesh_object('Pivot plate ' + sd, prism([(-x, z) for x, z in pts], .022, face_frame(Vector((0, .113 if k > 0 else -.091, 0)), (0, 1, 0)), .004), 'frame')
    brk = [p('s2', .104, *q) for q in ((640, 640), (690, 590), (820, 600), (815, 660), (740, 690), (680, 700))]
    mesh_object('Engine bracket ' + sd, prism([(-q.x, q.z) for q in brk], .008, face_frame(Vector((0, .106 if k > 0 else -.098, 0)), (0, 1, 0)), .002), 'frame')
    mesh_object('Front bracket ' + sd, merged(bar(p('s4', .098, 1293, 286), p('s4', .098, 1233, 436), .014, .034, .005, (0, 1, 0)), rod(p('s4', .080, 1233, 436), p('s4', .108, 1233, 436), .019, 28), bar(p('s4', .092, 1293, 286), Vector((.300, k * .070, .800)), .012, .030, .004, (0, 1, 0))), 'frame')
    side = [p('s2', .100, *q) for q in ((1130, 512), (1215, 505), (1200, 580), (1165, 640), (1140, 700), (1105, 735), (1085, 700), (1105, 610))]
    mesh_object('Engine hanger ' + sd, prism([(-q.x, q.z) for q in side], .016, face_frame(Vector((0, .104 if k > 0 else -.088, 0)), (0, 1, 0)), .004), 'frame')
    bolt = lambda q, y, r: lathe([(r * 1.35, -.003), (r * 1.35, .001), (r, .002), (r, .007), (r * .8, .009), (r * .45, .009), (r * .4, .006), (0, .006)], 12, axis_frame(Vector((q[0], k * y, q[1])), (0, k, 0)))
    mesh_object('Frame bolts ' + sd, merged(bolt((-.057, .698), .114, .0095), bolt((-.193, .585), .113, .0095), bolt((.057, .658), .106, .0085), bolt((.026, .660), .106, .0070), bolt((.001, .635), .106, .0070), bolt((.266, .669), .112, .0072), bolt(p('s4', .108, 1233, 436).xz, .108, .0070), bolt((-.469, .709), .090, .0085)), 'steel')
    mesh_object('Rider peg ' + sd, merged(rbox((.046, .072, .014), .004, Matrix.Translation((-.156, k * .256, .322)), 2), *[rbox((.006, .070, .006), .001, Matrix.Translation((-.156 + dx, k * .256, .331)), 1) for dx in (-.018, -.006, .006, .018)], rbox((.040, .030, .030), .006, Matrix.Translation((-.160, k * .210, .316)), 3), bar((-.186, k * .150, .280), (-.158, k * .206, .312), .026, .018, .004)), 'black')
    foot = [p('s4', .150, *q) for q in ((200, 1000), (262, 958), (420, 1015), (400, 1070), (330, 1050), (275, 1050), (240, 1100), (205, 1200), (170, 1212), (130, 1190), (165, 1100))]
    mesh_object('Foot plate ' + sd, prism([(-q.x, q.z) for q in foot], .008, face_frame(Vector((0, .160 if k > 0 else -.152, 0)), (0, 1, 0)), .002), 'black')
    mesh_object('Foot plate posts ' + sd, merged(*[rod(Vector((x, k * .092, z)), Vector((x, k * .156, z)), .010, 16) for x, z in ((-.191, .392), (-.211, .284), (-.184, .262))]), 'black')
    mesh_object('Foot plate bolts ' + sd, merged(*[lathe([(.0135 * q, -.003), (.0135 * q, .002), (.0105 * q, .005), (.005 * q, .005), (.0045 * q, .002), (0, .002)], 28, axis_frame(Vector((x, k * .160, z)), (0, k, 0))) for x, z, q in ((-.191, .392, .7), (-.211, .284, 1), (-.184, .262, .7))]), 'steel')
mesh_object('Frame cross tubes', merged(rod(P('s2', -.09, 380, 725), P('s2', .09, 380, 725), .013), rod(P('s1', -.07, 1258, 440), P('s1', .07, 1258, 440), .010), rod((-.215, -.095, .305), (-.215, .095, .305), .015), rod(P('s4', -.095, 480, 460), P('s4', .095, 480, 460), .016), rod((.300, -.07, .800), (.300, .07, .800), .014)), 'frame')
mesh_object('Headstock', rod(low + Vector((-.055, 0, .02)), top + Vector((-.050, 0, -.030)), .027, 28), 'frame')
under = [P('s1', 0, *q) for q in ((1200, 455), (1300, 555), (1350, 625), (1420, 672), (1500, 680))] + [P('s2', 0, *q) for q in ((270, 690), (330, 640), (420, 660), (470, 700), (560, 640), (560, 560), (300, 520), (0, 470))]
mesh_object('Under-seat tray', prism([(-q.x, q.z) for q in under], .130, face_frame(Vector((0, .065, 0)), (0, 1, 0)), .012), 'matte')

# --- Swinging arm, spring unit, stands ---
for sd, k in (('L', 1), ('R', -1)):
    arm = [P('s5', -.137, *q) for q in ((390, 540), (600, 468), (800, 380), (925, 268), (1330, 262), (1430, 268), (1500, 300), (1480, 350), (1380, 362), (1090, 385), (820, 500), (620, 575), (450, 630), (400, 622), (385, 585))]
    if k > 0:
        # The left arm is a low straight beam under the chain.
        arm = [Vector((x, 0, z)) for x, z in ((-.884, .338), (-.870, .348), (-.755, .362), (-.640, .386), (-.480, .398), (-.330, .470), (-.255, .515), (-.215, .512), (-.198, .474), (-.218, .438), (-.330, .388), (-.460, .345), (-.600, .330), (-.755, .298), (-.872, .290), (-.884, .300))]
    mesh_object('Swinging arm ' + sd, prism([(-q.x, q.z) for q in arm], .026, face_frame(Vector((0, .150 if k > 0 else -.124, 0)), (0, 1, 0)), .006), 'frame')
    mesh_object('Chain adjuster ' + sd, merged(lathe([(.0245, -.002), (.0245, .0022), (.018, .0026)], 40, axis_frame(Vector((-AXLE_X, k * .1510, RR)), (0, k, 0)))), 'steel')
    mesh_object('Axle nut ' + sd, merged(lathe([(.0205, 0), (.0205, .003), (.0165, .0035), (.0165, .014), (.014, .016), (.010, .016), (.009, .020), (0, .020)], 6, axis_frame(Vector((-AXLE_X, k * .1530, RR)), (0, k, 0)))), 'steel')
    mesh_object('Arm end bolt ' + sd, lathe([(.0085, 0), (.0085, .006), (.004, .006), (.003, .003), (0, .003)], 20, axis_frame(Vector((P('s5', 0, 392, 590).x - .004, k * .137, P('s5', 0, 392, 590).z)), (-1, 0, 0))), 'steel')
    mesh_object('Swinging arm pivot ' + sd, lathe([(.030, -.012), (.030, .008), (.026, .012), (.018, .012), (.016, .008), (0, .008)], 40, axis_frame(P('s4', k * .150, 238, 755), (0, k, 0))), 'black')
mesh_object('Swinging arm bridge', merged(rbox((.085, .270, .062), .020, Matrix.Translation(P('s5', 0, 1240, 312)), 4), rod((-.238, -.150, .474), (-.238, .150, .474), .016)), 'frame')
mesh_object('Rear spindle', rod((-AXLE_X, -.150, RR), (-AXLE_X, .150, RR), .0100), 'steel')
s0, s1 = P('s5', 0, 1185, 175), P('s5', 0, 1425, 95)
d_ = (s1 - s0)
turns, coil = 6.0, []
for i in range(int(turns * 20) + 1):
    t = i / (turns * 20)
    g = axis_frame(s0, d_)
    coil.append(g @ Vector((.0300 * cos(2 * pi * turns * t), .0300 * sin(2 * pi * turns * t), d_.length * (.06 + .80 * t))))
mesh_object('Shock spring', sweep(coil, superellipse(.0058, .0058, 2, 10), [d_.normalized()] * len(coil)), 'spring')
g = axis_frame(s0, d_)
mesh_object('Shock body', merged(lathe([(0, -.030), (.012, -.030), (.012, .0), (.034, .002), (.034, .010), (.016, .014), (.016, d_.length * .45), (.024, d_.length * .47), (.024, d_.length * .88), (.036, d_.length * .89), (.036, d_.length * .95), (.014, d_.length * .97), (.014, d_.length + .02), (0, d_.length + .02)], 32, g)), 'black')
stand = [P('s5', -.140, *q) for q in ((868, 612), (1000, 632), (1200, 648), (1330, 652))]
mesh_object('Centre stand', merged(*[tube([Vector((q.x, k * (.140 - .004 * i), q.z)) for i, q in enumerate(stand)], .0125, 5, n=16) for k in (1, -1)], rod(Vector((stand[2].x, -.132, stand[2].z)), Vector((stand[2].x, .132, stand[2].z)), .010)), 'frame')
mesh_object('Side stand', merged(tube([(-.045, .118, .262), (-.110, .150, .256), (-.260, .160, .262), (-.345, .166, .268)], .0105, 6, n=16), rbox((.050, .034, .008), .003, Matrix.Translation((-.352, .172, .262)))), 'black')

# --- Engine ---
load_part('Engine case', ['engine'])
load_part('Clutch cover', ['engine'], keep=2)
load_part('Alternator cover', ['engine'], keep=1.5)
load_part('Cylinder', ['engine'], keep=1.3)
load_part('Cylinder head', ['engine'], keep=1.3)
cover = bpy.data.objects['Clutch cover']
dome = Vector((anchors['dome'][0], -.178, anchors['dome'][2]))
tf = axis_frame(dome, (0, -1, 0))
for body, dz, w in (('ROYAL', .0125, .0610), ('ENFIELD', -.0115, .0800)):
    ob = word('Cover name ' + body, body, w, .0165, tf @ Matrix.Translation((0, dz, 0)), 'engine', .0010, 1.0)
    conform(ob, cover, (0, -1, 0), .0002)
cap = Vector((F.CAPR[0], -.186, F.CAPR[1]))
mesh_object('Cover cap key', merged(lathe([(.0140, -.001), (.0140, .0016), (.0118, .0022), (.0090, .0022)], 36, axis_frame(cap, (0, -1, 0))), lathe([(.0088, .0004), (0, .0004)], 6, axis_frame(cap, (0, -1, 0)))), 'black')
for sd, y, pts in (('right', -.1430, ((426, 631), (570, 580), (713, 629), (810, 684), (918, 758), (912, 895), (841, 1035), (727, 1106), (582, 1124), (440, 1112), (295, 902), (346, 760), (958, 893), (1039, 811), (1071, 930), (1016, 1058), (885, 1028))),
                   ('left', .1300, ((430, 640), (570, 595), (735, 628), (880, 710), (960, 810), (940, 940), (850, 1045), (735, 1102), (565, 1112), (415, 1045), (340, 925), (345, 770)))):
    k = 1 if y > 0 else -1
    mesh_object(f'Cover bolts {sd}', merged(*[lathe([(.0066, -.010), (.0066, .003), (.0055, .0045), (.0032, .0045), (.0028, .002), (0, .002)], 18, axis_frame(P('s4', y, *q), (0, k, 0))) for q in pts]), 'steel')
fc = P('s4', -.128, 495, 600)
mesh_object('Oil filler cap', merged(lathe([(.0165, -.020), (.0165, .006), (.014, .010), (0, .010)], 32, axis_frame(P('s4', -.110, 495, 600), (-.15, -.35, .93))), bar(P('s4', -.120, 470, 592), P('s4', -.120, 520, 580), .006, .010, .002)), 'black')
mesh_object('Water pump pipe', tube([P('s4', -.146, 1068, 848), P('s4', -.152, 1040, 880), P('s4', -.152, 1000, 930), P('s4', -.146, 960, 985)], .0170, 5, n=20, scale=None), 'engine')
mesh_object('Clutch arm', merged(rod(P('s4', -.135, 640, 670), P('s4', -.140, 660, 590), .0200, 28), rod(P('s4', -.140, 662, 600), P('s4', -.140, 672, 545), .0120, 20), bar(P('s4', -.140, 678, 555), P('s4', -.142, 760, 592), .010, .010, .002)), 'black')
mesh_object('Clutch arm spring', merged(*[lathe([(.0125, -.0015), (.0145, 0), (.0125, .0015)], 20, axis_frame(P('s4', -.140, 652 + i * 4.5, 608 - i * 13), (.3, 0, .95))) for i in range(5)], rod(P('s4', -.150, 760, 592), P('s4', -.136, 760, 592), .009, 18)), 'steel')
mesh_object('Head plug', merged(lathe([(.0135, -.004), (.0135, .002), (.0105, .004), (.005, .004), (.0045, .001), (0, .001)], 28, axis_frame(P('s4', -.104, 1020, 380), (0, -1, 0)))), 'steel')
mesh_object('Throttle body', merged(rod((.085, 0, .640), (.010, 0, .640), .030, 32), rod((.010, 0, .640), (-.060, 0, .650), .036, 32), rbox((.050, .090, .050), .010, Matrix.Translation((.030, .010, .640)), 3)), 'black')
mesh_object('Water hose', tube([P('s4', -.075, 740, 450), P('s4', -.085, 780, 470), P('s4', -.090, 835, 478)], .0130, 5, n=18), 'rubber')
mesh_object('Engine hose lower', tube([P('s4', -.085, 1190, 640), P('s4', -.095, 1130, 740), P('s4', -.110, 1080, 820), P('s4', -.130, 1062, 850)], .0155, 6, n=18), 'rubber')
mesh_object('Gearbox cover', rbox((.110, .180, .110), .020, Matrix.Translation(P('s4', 0, 380, 900)), 4), 'engine')

# --- Radiator with its shrouds ---
sh = [P('s2', -.165, *q) for q in ((1218, 528), (1292, 522), (1250, 640), (1192, 788), (1145, 810), (1112, 772), (1125, 735))]
face = [P('s2', -.165, 1290, 524), P('s2', -.165, 1190, 790)]
d_ = face[0] - face[1]
rn = Vector((d_.z, 0, -d_.x)).normalized()
rc = (face[0] + face[1]) / 2 - rn * .030
rc.y = 0
rf = face_frame(rc, rn)
Lr = d_.length
flare = lambda z: .150 + .30 * (z - face[1].z)
for sd, k in (('L', 1), ('R', -1)):
    # Each shroud leans out towards the top.
    lean = Matrix(((1, 0, 0, 0), (0, 1, k * .30, k * -.30 * face[1].z), (0, 0, 1, 0), (0, 0, 0, 1)))
    mesh_object('Radiator shroud ' + sd, prism([(-q.x, q.z) for q in sh], .010, lean @ face_frame(Vector((0, .160 if k > 0 else -.150, 0)), (0, 1, 0)), .004), 'matte')
    post = [rf @ Vector((.018, k * (y + .30 * (z + Lr / 2)), z)) for y, z in ((.146, -Lr * .47), (.146, Lr * .48))]
    mesh_object('Radiator post ' + sd, bar(post[0], post[1], .018, .034, .004, rn), 'matte')
mesh_object('Radiator core', rbox((.036, .290, Lr * .94), .004, rf), 'black')
mesh_object('Radiator fins', merged(*[rbox((.003, .280, .0016), 0, rf @ Matrix.Translation((.0195, 0, z)), 1) for z in np.linspace(-Lr * .44, Lr * .44, 60)]), 'black')
grid = [rbox((.010, .010, Lr * .92), .002, rf @ Matrix.Translation((.026, y, 0)), 2) for y in np.linspace(-.075, .075, 9)]
grid += [rbox((.010, .300 + .3 * (z + Lr / 2) * 2, .014), .003, rf @ Matrix.Translation((.026, 0, z)), 2) for z in (-Lr * .47, Lr * .47)]
for k in (1, -1):
    # Open net on both sides of the slats: slanted bars, stepped from column to column.
    for i, y in enumerate((.092, .112, .132)):
        grid.append(rbox((.007, .004, Lr * .92), .001, rf @ Matrix.Translation((.026, k * (y + .010), 0)), 1))
        for z in np.arange(-Lr * .44 + (i % 2) * .013, Lr * .45, .026):
            grid.append(bar(rf @ Vector((.026, k * (y - .010), z)), rf @ Vector((.026, k * (y + .010), z + .009)), .004, .007, .001, rn))
mesh_object('Radiator grille', merged(*grid), 'matte')
mesh_object('Horn', merged(lathe([(0, -.030), (.022, -.028), (.034, -.010), (.0400, -.004), (.0400, .004), (.036, .007), (.030, .005), (.024, .007), (.018, .005), (.010, .008), (0, .008)], 48, axis_frame(Vector((.236, .094, .508)), (.98, -.15, .05)))), 'black')
mesh_object('Horn bracket', merged(tube([(.200, .104, .510), (.185, .100, .480), (.170, .090, .450)], .008, 5, n=14)), 'black')

# --- Exhaust ---
hd = [P('s4', y, *q) for y, q in ((-.040, (1180, 520)), (-.075, (1225, 530)), (-.112, (1262, 600)), (-.122, (1258, 700)), (-.126, (1225, 820)), (-.127, (1190, 940)), (-.127, (1165, 1050)), (-.127, (1110, 1140)), (-.127, (1010, 1195)), (-.127, (880, 1218)), (-.127, (700, 1222)), (-.128, (500, 1226)), (-.132, (380, 1228)))] + [P('s5', y, *q) for y, q in ((-.142, (1500, 655)), (-.158, (1400, 648)), (-.172, (1340, 628)), (-.184, (1240, 575)), (-.194, (1160, 520)))]
mesh_object('Exhaust pipe', tube(hd, .0205, 6, n=24), 'bronze')
mesh_object('Exhaust flange', lathe([(.0215, -.006), (.031, -.004), (.031, .006), (.0215, .008)], 32, axis_frame(P('s4', -.112, 1262, 595), (0, -.25, -1))), 'steel')
mesh_object('Exhaust sensor', merged(rod(P('s4', -.128, 1268, 625), P('s4', -.146, 1268, 610), .0075, 6), rod(P('s4', -.146, 1268, 610), P('s4', -.150, 1268, 540), .0050, 14)), 'steel')
mesh_object('Exhaust clamp', lathe([(.0205, -.012), (.0235, -.011), (.0235, .011), (.0205, .012)], 32, axis_frame(P('s4', -.131, 388, 1228), (1, 0, 0))), 'bronze')
bx = [P('s5', -.196, *q) for q in ((1160, 545), (1168, 470), (1182, 455), (1215, 460), (1330, 535), (1348, 560), (1345, 615), (1312, 655), (1290, 652), (1130, 588), (1105, 568))]
mesh_object('Heat shield', prism([(q.x, q.z) for q in bx], .056, face_frame(Vector((0, -.222, 0)), (0, -1, 0)), .010), 'bronze')
ribs = []
for (X0, Y0), (X1, Y1) in (((1200, 480), (1190, 535)), ((1232, 498), (1222, 552)), ((1264, 516), (1254, 570)), ((1296, 535), (1286, 588)), ((1175, 568), (1160, 595)), ((1215, 588), (1200, 615)), ((1255, 605), (1240, 632))):
    ribs.append(bar(P('s5', -.2232, X0, Y0), P('s5', -.2232, X1, Y1), .003, .009, .001, (1, 0, .4)))
mesh_object('Heat shield ribs', merged(*ribs), 'bronze')
load_part('Silencer', ['satin'], keep=1.5)
load_part('Silencer shield', ['alloy'], keep=1.5)
mesh_object('Silencer outlet', lathe([(.0, -.062), (.024, -.062)], 32, axis_frame(Vector((F.TAIL[0], F.CAN_Y, F.TAIL[1])), (F.CAN_DIR[0], 0, F.CAN_DIR[1]))), 'black')
mesh_object('Silencer bolts', merged(*[lathe([(.0105, -.006), (.0105, .001), (.0085, .003), (.0050, .003), (.0045, .000), (0, .000)], 28, axis_frame(P('s5', y, *q), (0, -1, 0))) for q, y in (((946, 377), -.2440), ((978, 508), -.2360))]), 'steel')
gd = [P('s4', -.150, *q) for q in ((468, 1252), (500, 1240), (530, 1216), (640, 1206), (700, 1185), (800, 1166), (850, 1182), (890, 1200), (930, 1175), (1000, 1132), (1060, 1122), (1098, 1132), (1100, 1080), (1105, 1015), (1150, 998), (1205, 985), (1215, 940), (1242, 965), (1235, 1040), (1205, 1115), (1130, 1188), (1010, 1238), (880, 1272), (740, 1278), (490, 1275))]
mesh_object('Exhaust guard', merged(prism([(q.x, q.z) for q in gd], .034, face_frame(Vector((0, -.156, 0)), (0, -1, 0)), .008)), 'guard')
gd2 = [P('s4', -.150, *q) for q in ((690, 1222), (800, 1200), (890, 1228), (1000, 1180), (1100, 1160), (1135, 1110), (1150, 1040), (1190, 1025), (1190, 1080), (1120, 1165), (1000, 1218), (890, 1246), (700, 1246))]
mesh_object('Exhaust guard rib', prism([(q.x, q.z) for q in gd2], .004, face_frame(Vector((0, -.1585, 0)), (0, -1, 0)), .0015), 'alloy')
mesh_object('Exhaust guard bolts', merged(*[lathe([(.0080, -.003), (.0080, .002), (.006, .004), (.0035, .004), (.003, .002), (0, .002)], 24, axis_frame(P('s4', -.1590, *q), (0, -1, 0))) for q in ((1001, 1222), (1180, 1062))]), 'steel')
bl = [(-.110, .240), (.000, .232), (.085, .234), (.165, .258), (.222, .304), (.243, .366), (.236, .378), (.212, .332), (.150, .274), (.080, .250), (-.110, .256)]
mesh_object('Skid plate', prism([(-x, z) for x, z in bl], .228, face_frame(Vector((0, .114, 0)), (0, 1, 0)), .016), 'matte')
mesh_object('Skid plate ribs', merged(*[tube([(.000, y, .2315), (.085, y, .2325), (.168, y, .257), (.225, y, .303), (.245, y, .360)], .0040, 5, n=8) for y in (-.080, -.040, 0, .040, .080)]), 'matte')

# --- Brakes, chain and foot controls ---
mesh_object('Rear caliper', merged(rbox((.080, .016, .052), .006, Matrix.Translation((-.640, -.1080, .425)) @ Matrix.Rotation(.75, 4, 'Y'), 4), rbox((.074, .010, .046), .004, Matrix.Translation((-.640, -.0790, .425)) @ Matrix.Rotation(.75, 4, 'Y'), 3), rbox((.080, .044, .012), .003, Matrix.Translation((-.6235, -.0930, .4430)) @ Matrix.Rotation(.75, 4, 'Y'), 2)), 'black')
mesh_object('Rear brake hose', tube([(-.610, -.112, .432), (-.560, -.118, .470), (-.470, -.118, .485), (-.340, -.118, .480), (-.262, -.126, .440)], .0042, 8, n=10), 'rubber')
mc_ = [P('s4', -.160, *q) for q in ((60, 800), (110, 765), (150, 762), (172, 800), (170, 960), (100, 990), (30, 990), (48, 900))]
mesh_object('Brake cylinder plate', prism([(-q.x, q.z) for q in mc_], .007, face_frame(Vector((0, -.156, 0)), (0, 1, 0)), .002), 'black')
mesh_object('Brake cylinder', merged(rod(P('s4', -.146, 88, 1060), P('s4', -.146, 100, 900), .0125, 24), rod(P('s4', -.146, 80, 1000), P('s4', -.146, 80, 1020), .0150, 24), rod(P('s4', -.146, 60, 1170), P('s4', -.146, 80, 1080), .0055, 14)), 'black')
mesh_object('Brake cylinder rod', merged(bar(P('s4', -.150, 56, 1180), P('s4', -.150, 64, 1125), .010, .013, .002, (0, 1, 0)), *[lathe([(.0075, -.004), (.0075, .002), (.006, .004), (0, .004)], 18, axis_frame(P('s4', -.166, *q), (0, -1, 0))) for q in ((66, 880), (48, 970))]), 'steel')
rv = P('s5', -.120, 1368, 170)
mesh_object('Brake fluid pot', merged(rod(rv + Vector((0, 0, -.022)), rv + Vector((0, 0, .008)), .0230, 32)), 'fluid')
mesh_object('Brake fluid lid', merged(lathe([(.0265, .008), (.0265, .024), (.022, .027), (0, .027)], 32, axis_frame(rv, (0, 0, 1)))), 'black')
mesh_object('Brake fluid hose', tube([rv + Vector((0, 0, -.022)), P('s4', -.128, 160, 640), P('s4', -.140, 172, 700), P('s4', -.146, 160, 760), P('s4', -.146, 130, 880)], .0050, 8, n=10), 'rubber')
pd = [P('s4', y, *q) for y, q in ((-.175, (330, 1160)), (-.180, (400, 1080)), (-.190, (450, 1100)), (-.205, (560, 1165)), (-.215, (610, 1180)))]
mesh_object('Brake pedal', merged(sweep(smooth_path(pd, 6), superellipse(.0050, .0130, 3, 14), (0, 0, 1)), rod(pd[0] + Vector((0, .030, 0)), pd[0] + Vector((0, -.012, 0)), .012, 24)), 'black')
mesh_object('Brake pedal pad', merged(rbox((.050, .044, .016), .004, Matrix.Translation(P('s4', -.222, 632, 1170)), 2), *[rbox((.006, .042, .006), .001, Matrix.Translation(P('s4', -.222, 632, 1170) + Vector((dx, 0, .010))), 1) for dx in (-.018, -.006, .006, .018)]), 'black')
mesh_object('Gear lever', merged(tube([(-.150, .172, .300), (-.080, .182, .300), (.000, .190, .306), (.045, .195, .312)], .0065, 6, n=14), rod((-.150, .150, .300), (-.150, .182, .300), .010), rod((.045, .190, .312), (.045, .240, .313), .0090, 20)), 'black')
cy = .1050
cx, cz, r0, r1 = -.150, .398, .036, .112
Df = Vector((cx + AXLE_X, 0, cz - RR))
ph = np.arcsin((r1 - r0) / Df.length)
be = np.arctan2(Df.z, Df.x)
A0 = be + pi / 2 + ph
A1 = be - pi / 2 - ph
loop = [Vector((cx + r0 * cos(t), cy, cz + r0 * sin(t))) for t in np.linspace(A0, A1, 11)] + [Vector((-AXLE_X + r1 * cos(t), cy, RR + r1 * sin(t))) for t in np.linspace(A1, A0 - 2 * pi, 27)]
dense = []
for i in range(len(loop)):
    p_, q_ = loop[i], loop[(i + 1) % len(loop)]
    k = max(1, round((q_ - p_).length / .0080))
    dense += [p_.lerp(q_, j / k) for j in range(k)]
mesh_object('Chain', sweep(dense, superellipse(.0062, .0070, 5, 8), (0, 1, 0), closed=True, scale=[(1, 1.0 if i % 2 else .62) for i in range(len(dense))]), 'chain', sharp=20)
cg = lambda q: [(-(-.755 - (X - 705) / 1155), .326 + (745 - Y + .03 * (X - 705)) / 1520) for X, Y in q]
plate_at = face_frame(Vector((0, .150, 0)), (0, 1, 0))
mesh_object('Chain guard', merged(prism(cg([(410, 440), (560, 455), (800, 495), (925, 520), (928, 532), (880, 552), (780, 545), (620, 525), (585, 495), (540, 505), (430, 510), (400, 462)]), .030, plate_at, .004),
                                  prism(cg([(618, 520), (682, 535), (716, 600), (742, 690), (672, 690), (655, 640)]), .020, plate_at, .003),
                                  prism(cg([(800, 540), (872, 548), (790, 600), (742, 650), (736, 690), (690, 690), (705, 610)]), .020, plate_at, .003)), 'matte')
mesh_object('Chain guard bolt', lathe([(.010, -.003), (.010, .002), (.007, .004), (0, .004)], 20, axis_frame(Vector((cg([(692, 655)])[0][0] * -1, .150, cg([(692, 655)])[0][1])), (0, 1, 0))), 'steel')
mesh_object('Front sprocket cover', rbox((.110, .040, .120), .018, Matrix.Translation((-.150, .128, .405)), 4), 'engine')

# Small fixings brought to the surface they sit on.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from settle import settle  # noqa: E402
bpy.context.view_layer.update()
for sd, k in (('L', 1), ('R', -1)):
    settle('Arm end bolt ' + sd, (-1, 0, 0), .006)
for nm in [o.name for o in bpy.data.objects if o.name.startswith('Cover bolts ')]:
    settle(nm, (0, 1 if nm.lower().endswith((' l', 'left')) else -1, 0), .0045, reach=.016)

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


hub_touch = ('Front spindle', 'Rear spindle', 'Headstock', 'Steering stem')
report = {'Steering': check(steer, axis, list(range(-28, 29, 7)), hub_touch),
          'Axle F': check(axles['F'], Vector((0, 1, 0)), [0, 4, 9], hub_touch),
          'Axle R': check(axles['R'], Vector((0, 1, 0)), [0, 4, 9], hub_touch + ('Chain',))}
print('CLEARANCE', json.dumps(report))
(out / 'clearance.json').write_text(json.dumps(report, indent=1))
tris = sum(len(o.data.polygons) for o in car.objects if o.type == 'MESH')
print('TRIANGLES', tris, 'OBJECTS', len(car.objects))
bpy.ops.wm.save_as_mainfile(filepath=str(out / 'himalayan.blend'))
bpy.ops.export_scene.gltf(filepath=str(out / 'himalayan.glb'), export_format='GLB', export_apply=True,
                          export_yup=True, export_cameras=False, export_lights=False)
print('saved', out)
