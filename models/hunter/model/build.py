"""Assemble the Royal Enfield Hunter 350 in BlenderCLI.

blender model/build.py PARTS_DIR OUT_DIR [decimate_ratio]

Loads the polygonised panels from mesh.py, adds the turned and boxed trim
(cast wheels, forks, exhaust, frame, chain and controls), sets the
steering and axle pivots, checks steering and wheel clearance, then saves
hunter.blend and exports hunter.glb.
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
car = bpy.data.collections.new('Hunter')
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
    'paint': material('Hunter paint', (.012, .072, .235), 0, .30, .75),
    'white': material('Tank white', (.72, .74, .76), 0, .30, .6),
    'flash': material('Flash roof paint', (.02, .20, .80), 0, .32, .4),
    'badge': material('Badge blue', (.014, .040, .36), 0, .35),
    'gloss': material('Gloss black', (.0055, .0055, .0065), 0, .14, .95),
    'wheel': material('Wheel enamel', (.012, .012, .013), .25, .36, .2),
    'band': material('Wheel band', (.105, .107, .112), .3, .42),
    'gaiter': material('Fork gaiter', (.042, .043, .046), 0, .55),
    'matte': material('Matt plastic', (.021, .022, .024), 0, .50),
    'black': material('Satin black', (.013, .013, .015), .25, .38),
    'frame': material('Frame enamel', (.011, .011, .013), .2, .34, .3),
    'cast': material('Cast alloy black', (.030, .031, .034), .5, .42),
    'engine': material('Engine cover', (.026, .027, .030), .45, .44),
    'iron': material('Engine black', (.013, .013, .014), .3, .46),
    'pipe': material('Exhaust black', (.020, .020, .022), .45, .38),
    'seat': material('Seat cover', (.013, .0135, .0145), 0, .62),
    'panel': material('Dial face', (.008, .009, .011), 0, .10, .9),
    'screen': material('Dial window', (.62, .68, .66), 0, .22, .5),
    'chrome': material('Chrome', (.93, .93, .95), 1, .06),
    'mirror': material('Mirror glass', (.80, .83, .86), 1, .03),
    'alloy': material('Bright alloy', (.50, .50, .52), .95, .30),
    'satin': material('Grab rail grey', (.115, .118, .124), .6, .40),
    'disc': material('Brake disc', (.60, .59, .58), 1, .28),
    'steel': material('Bright steel', (.72, .72, .74), 1, .22),
    'bolt': material('Cover bolts', (.17, .17, .18), .9, .34),
    'fluid': material('Fluid', (.46, .36, .20), 0, .25, .3),
    'tyre': material('Tyre rubber', (.011, .011, .012), 0, .74),
    'rubber': material('Moulded rubber', (.016, .016, .017), 0, .6),
    'chain': material('Chain', (.20, .19, .17), .9, .42),
    'lens': material('Headlamp glass', (.92, .94, .96), 0, .03, 0, .28, 1),
    'reflector': material('Reflector', (.95, .95, .95), 1, .18),
    'lampglass': material('Headlamp', (.72, .75, .78), .55, .16, .8, 1, 0, .05),
    'tail': material('Tail lamp', (.42, .006, .005), 0, .12, 0, 1, 0, .1),
    'amber': material('Indicator', (.85, .20, .004), 0, .14, 0, 1, 0, .1),
    'plate': material('Number plate', (.92, .92, .90), 0, .35),
    'ink': material('Plate lettering', (.012, .012, .014), 0, .45),
    'red': material('Stop switch', (.50, .02, .03), 0, .35),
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
head = Vector((fork_x(.90) - .052, 0, .90))
steer = empty('Steering pivot', head)
steer.rotation_mode = 'QUATERNION'
steer.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(axis)
bpy.context.view_layer.update()

# --- Wheels: 17 inch cast wheels, five arms splitting into ten spokes ---


def tyre_profile(R, W, r0):
    h = R - r0
    half = [(0, .70), (.10, .84), (.28, .97), (.46, 1.0), (.62, .97), (.76, .87), (.87, .69), (.945, .46), (.985, .22), (1.0, 0)]
    left = [(r0 + h * a, -W / 2 * b) for a, b in half]
    return left + [(r, -w) for r, w in left[-2::-1]]


def tread(profile, frame, front, segments=1320):
    """Road tyre with lightning-shaped cuts leading back from the middle."""
    rmax, wmax = max(p[0] for p in profile), max(p[1] for p in profile)
    fine = []
    for (r0, a0), (r1, a1) in zip(profile, profile[1:]):
        k = max(1, int(np.hypot(r1 - r0, a1 - a0) / .0026)) if min(r0, r1) > rmax - .036 else 2
        fine += [(r0 + (r1 - r0) * i / k, a0 + (a1 - a0) * i / k) for i in range(k)]
    fine.append(profile[-1])
    N = 46 if front else 34
    pitch = 2 * pi * rmax / N
    ts = 2 * pi * np.arange(segments) / segments
    # Each cut in (distance back, distance out) as shares of the pitch and half width, with its width.
    cuts = [((.00, .10), (.80, .60), .0009, .0042), ((.80, .60), (.58, .40), .0036, .0018), ((.58, .40), (1.36, .98), .0018, .0032)]
    if not front:
        cuts = [((.00, .02), (.52, .50), .0015, .0044), ((.52, .50), (.42, .34), .0036, .0018), ((.42, .34), (.95, .96), .0018, .0044)]

    def groove(r, a):
        q = abs(a) / wmax
        out_ = np.zeros(segments)
        ph = ((ts if front else -ts) * N / (2 * pi) + (0 if front or a > 0 else .5)) % 1
        for (u0, v0), (u1, v1), w0, w1 in cuts:
            for turn_ in (-1, 0, 1, 2):
                p = np.stack([(ph + turn_) * pitch, np.full(segments, q * wmax)], 1)
                a_, b_ = np.array([u0 * pitch, v0 * wmax]), np.array([u1 * pitch, v1 * wmax])
                t = np.clip(((p - a_) @ (b_ - a_)) / ((b_ - a_) @ (b_ - a_)), 0, 1)
                d = np.linalg.norm(p - a_ - t[:, None] * (b_ - a_), axis=1)
                out_ = np.maximum(out_, np.clip((w0 + (w1 - w0) * t - d) / .0012 + .5, 0, 1))
        if front:
            out_ = np.maximum(out_, np.clip((.0011 - abs(abs(a) - .0042)) / .0008 + .5, 0, 1))
        return .0058 * out_ * np.clip((r - (rmax - .036)) / .004, 0, 1)

    def build(bm):
        rings = []
        for r, a in fine:
            cut = groove(r, a) if r > rmax - .036 else np.zeros(segments)
            rings.append([bm.verts.new(frame @ Vector(((r - c) * cos(t), (r - c) * sin(t), a))) for t, c in zip(ts, cut)])
        for k in range(len(rings) - 1):
            for i in range(segments):
                j = (i + 1) % segments
                bm.faces.new((rings[k][i], rings[k][j], rings[k + 1][j], rings[k + 1][i]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return build


def thin(name, share, angle=42):
    """Drop the triangles that lie on smooth rubber and keep the cuts."""
    ob = bpy.data.objects[name]
    mod = ob.modifiers.new('Thin', 'DECIMATE')
    mod.ratio = share
    with bpy.context.temp_override(object=ob, active_object=ob):
        bpy.ops.object.modifier_apply(modifier=mod.name)
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    sharpen(bm, angle)
    bm.to_mesh(ob.data)
    bm.free()


def rim_section(b, w):
    """Cast rim: a flat painted band stands beside the tyre, then the barrel."""
    half = [(b + .0005, -w + .005), (b + .0085, -w + .0015), (b + .0095, -w), (b + .0085, -w - .0015), (b - .0050, -w - .0005), (b - .0100, -w + .0015), (b - .0125, -w + .005), (b - .0165, -w + .008), (b - .0200, -w * .62), (b - .0215, 0)]
    out_ = half + [(r, -a) for r, a in half[-2::-1]]
    return out_ + [(b - .010, w * .6), (b - .013, w * .2), (b - .013, -w * .2), (b - .010, -w * .6), out_[0]]


def disc(radius, inner, y, x, z, holes, name, parent, ring_r, bolts, carrier):
    """Drilled brake disc on a dark carrier with a slotted speed ring."""
    f = axis_frame(Vector((x, y, z)), (0, 1, 0), (1, 0, 0))
    mesh_object(name, lathe([(inner, -.0024), (radius, -.0024), (radius, .0024), (inner, .0024), (inner, -.0024)], 128, f), 'disc', parent)
    wide = radius - inner
    spots = [rod(f @ Vector((rr * cos(a), rr * sin(a), -.0027)), f @ Vector((rr * cos(a), rr * sin(a), .0027)), .0032, 10)
             for k in range(holes) for a, rr in [(2 * pi * k / holes, inner + wide * (.28, .52, .76, .52)[k % 4])]]
    mesh_object(name + ' holes', merged(*spots), 'black', parent)
    mesh_object(name + ' speed ring', merged(lathe([(ring_r - .011, -.006), (inner + .003, -.006), (inner + .003, -.0035), (ring_r - .011, -.0035), (ring_r - .011, -.006)], 120, f)), 'matte', parent)
    mesh_object(name + ' speed slots', merged(*[bar(f @ Vector(((ring_r - .006) * cos(a), (ring_r - .006) * sin(a), -.0061)), f @ Vector(((ring_r + .001) * cos(a), (ring_r + .001) * sin(a), -.0061)), .0030, .0008, 0, (0, 1, 0)) for a in np.linspace(0, 2 * pi, 50, endpoint=False)]), 'steel', parent)
    tabs, heads = [], []
    for a in bolts:
        c = f @ Vector((carrier * cos(a), carrier * sin(a), -.001))
        for t in (-.34, .34):
            tabs.append(bar(c, f @ Vector(((ring_r - .003) * cos(a + t), (ring_r - .003) * sin(a + t), -.003)), .020, .004, .001, (0, 1, 0)))
        tabs.append(bar(c, f @ Vector(((ring_r - .003) * cos(a), (ring_r - .003) * sin(a), -.003)), .034, .004, .001, (0, 1, 0)))
        heads.append(lathe([(.0088, -.0060), (.0088, -.0083), (.0070, -.0094), (0, -.0094)], 24, axis_frame(f @ Vector((carrier * cos(a), carrier * sin(a), 0)), (0, 1, 0))))
        tabs.append(lathe([(0, -.0065), (.0135, -.0065), (.0150, -.005), (.0150, .004), (0, .004)], 24, axis_frame(f @ Vector((carrier * cos(a), carrier * sin(a), 0)), (0, 1, 0))))
    mesh_object(name + ' carrier', merged(*tabs), 'matte', parent)
    mesh_object(name + ' bolts', merged(*heads), 'steel', parent)


def joined(name, obs, mat, parent):
    """Many small objects made into one that turns with its parent."""
    bm = bmesh.new()
    for o in obs:
        bm.from_mesh(o.data)
        bpy.data.objects.remove(o)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(M[mat])
    return link(bpy.data.objects.new(name, me), parent)


# A steering point's axis passes just behind the fork legs.
axles = {}
for tag, x, parent, R, W, bead, lip, turn_ in (('F', AXLE_X, steer, RF, .1220, .2195, .0400, 0), ('R', -AXLE_X, None, RR, .1470, .2195, .0540, radians(36))):
    axle = axles[tag] = empty('Axle ' + tag, (x, 0, R), parent)
    frame = axis_frame(Vector((x, 0, R)), (0, 1, 0), (1, 0, 0))
    mesh_object('Tyre ' + tag, tread(tyre_profile(R, W, bead + .003), frame, tag == 'F'), 'tyre', axle, sharp=42)
    thin('Tyre ' + tag, .42)
    mesh_object('Rim ' + tag, lathe(rim_section(bead, lip), 160, frame), 'wheel', axle)
    # Painted band, with the blue and white flash at the bottom.
    for k in (1, -1):
        band = lambda a0, a1, r0, r1, n: sweep([frame @ Vector(((r0 + r1) / 2 * cos(a), (r0 + r1) / 2 * sin(a), k * (lip + .0011))) for a in np.linspace(a0, a1, n)], superellipse((r1 - r0) / 2, .0007, 6, 8), (0, 1, 0))
        base = pi
        mesh_object(f'Rim band {tag} {k}', lathe([(.2115, k * (lip + .0003)), (.2115, k * (lip + .0011)), (.2275, k * (lip + .0011)), (.2275, k * (lip + .0003))], 160, frame), 'band', axle)
        mesh_object(f'Rim flash blue {tag} {k}', band(base - k * .06, base - k * .42, .2150, .2240, 24), 'flash', axle)
        mesh_object(f'Rim flash white {tag} {k}', band(base + k * .02, base + k * .46, .2170, .2222, 24), 'white', axle)
    wide = lip * .55
    arms = [lathe([(.016, -.052), (.030, -.052), (.036, -.046), (.040, -.026), (.040, .026), (.036, .046), (.030, .052), (.016, .052), (.016, -.052)], 60, frame)]
    ribs = []
    r_in, r_out = .084 if tag == 'F' else .092, bead - .0170
    for i in range(5):
        a = turn_ + 2 * pi * i / 5
        at_ = lambda r, t, d=0: frame @ Vector((r * cos(t), r * sin(t), d))
        for t in (-1, 1):
            # Two legs leave the hub, meet the spoke at a node and run out to the rim.
            path = [at_(.034, a + t * .13), at_(.058, a + t * .12), at_(r_in, a + t * .185), at_(r_in + .024, a + t * .258), at_(.150, a + t * .300), at_(r_out - .012, a + t * .314), at_(r_out + .004, a + t * .314)]
            pth = smooth_path(path, 4)
            n = len(pth)
            sc = [(.82 - .16 * min(1, i_ / (n * .45)) + (.9 * max(0, (i_ - n * .84) / (n * .16)) ** 2), 1.0) for i_ in range(n)]
            arms.append(sweep(pth, superellipse(.0118, wide * .82, 5, 20), (0, 1, 0), scale=sc))
            for sgn in (1, -1):
                q = [p_ + Vector((0, sgn * wide * .80, 0)) for p_ in pth[8:-3]]
                ribs.append(sweep(q, superellipse(.0032, .0030, 3, 8), (0, 1, 0)))
        arms.append(bar(at_(.034, a), at_(.070, a), .022, wide * 1.5, .004, (0, 1, 0)))
    mesh_object('Spokes ' + tag, merged(*arms), 'wheel', axle)
    mesh_object('Spoke ribs ' + tag, merged(*ribs), 'wheel', axle)
    va = radians(106 if tag == 'F' else 1)
    mesh_object('Valve ' + tag, merged(rod(frame @ Vector(((bead - .018) * cos(va), (bead - .018) * sin(va), -.004)), frame @ Vector(((bead - .038) * cos(va), (bead - .038) * sin(va), -.010)), .0040), rod(frame @ Vector(((bead - .034) * cos(va), (bead - .034) * sin(va), -.009)), frame @ Vector(((bead - .046) * cos(va), (bead - .046) * sin(va), -.0125)), .0052)), 'black', axle)
    # Names on the tyre walls, each letter turned to follow the wheel.
    ty = bpy.data.objects['Tyre ' + tag]
    letters = []
    for k in (1, -1):
        for body, mid_a, cap_, rr in (('ZOOM XL', 137, .0125 if tag == 'F' else .0190, .2400), ('CEAT', 50, .0125 if tag == 'F' else .0160, .2420), ('CEAT', -138, .0125 if tag == 'F' else .0170, .2420)):
            for i_, ch in enumerate(body):
                if ch == ' ':
                    continue
                a = radians(mid_a) - (i_ - (len(body) - 1) / 2) * cap_ * 1.02 / rr
                up__ = Vector((-k * cos(a), 0, sin(a)))
                fr = Matrix((up__.cross(Vector((0, k, 0))), up__, Vector((0, k, 0)))).transposed().to_4x4()
                fr.translation = Vector((x, k * W * .62, R)) + up__ * rr
                letters.append(word(f'Tyre name {tag}{k}{body}{mid_a}{i_}', ch, cap_ * (.35 if ch == 'I' else .78), cap_, fr, 'band', .0002, 1.0))
                conform(letters[-1], ty, (0, k, 0), .0003)
    joined(f'Tyre names {tag}', letters, 'band', axle)
YD, YDR = -.0600, -.0860
disc(.1490, .1175, YD, AXLE_X, RF, 40, 'Front disc', axles['F'], .1130, [radians(72 * i) for i in range(5)], .0860)
disc(.1175, .0840, YDR, -AXLE_X, RR, 32, 'Rear disc', axles['R'], .0790, [radians(36 + 72 * i) for i in range(5)], .0590)
teeth = []
for k in range(40 * 4):
    t = 2 * pi * k / 160
    q = .1010 if k % 4 in (0, 1) else .0950
    teeth.append((q * cos(t), q * sin(t)))
CY = .0920
mesh_object('Rear sprocket', prism(teeth, .006, face_frame(Vector((-AXLE_X, CY + .003, RR)), (0, 1, 0)), 0), 'frame', axles['R'], smooth=False)
rf_ = axis_frame(Vector((-AXLE_X, 0, RR)), (0, 1, 0), (1, 0, 0))
mesh_object('Sprocket hub', merged(lathe([(.018, .050), (.060, .054), (.074, .062), (.074, .086), (.030, .090), (.018, .100)], 60, rf_)), 'matte', axles['R'])
mesh_object('Sprocket bolts', merged(*[lathe([(.0085, .094), (.0085, .099), (.0065, .101), (0, .101)], 20, rf_ @ Matrix.Translation((.068 * cos(a), .068 * sin(a), 0))) for a in np.linspace(0, 2 * pi, 5, endpoint=False) - pi / 2]), 'steel', axles['R'])

# --- Front end: everything here turns with the bars ---
FY = .0960
lean = sqrt(1 + RAKE ** 2)
Z = lambda tile, X, Y, y=-.10: P(tile, y, X, Y).z
z_cup0, z_cup1, z_ring = Z('z2', 350, 60), Z('z2', 370, 260), Z('s6', 700, 640)
z_step, z_low, z_boot, z_clamp = Z('s6', 770, 790), Z('s6', 800, 915), Z('z1', 700, 990), Z('z1', 700, 850)
z_sleeve, z_top = Z('z1', 390, 262), Z('z1', 330, 85)
for sd, k in (('L', 1), ('R', -1)):
    leg = lambda z: Vector((fork_x(z), k * FY, z))
    f = axis_frame(leg(RF), (-RAKE, 0, 1))
    h = lambda z: (z - RF) * lean
    mesh_object('Fork leg ' + sd, lathe([(0, h(z_low) + .003), (.017, h(z_low)), (.0205, h(z_low) + .006), (.0215, h(z_step) - .006), (.0262, h(z_step)), (.0268, h(z_ring) - .004), (.0250, h(z_ring) + .004), (.0248, h(z_cup1) - .050), (.0262, h(z_cup1) - .012), (.0285, h(z_cup1) - .002), (.0322, h(z_cup1)), (.0325, h(z_cup0) - .004), (.0305, h(z_cup0)), (0, h(z_cup0))], 56, f), 'black', steer)
    ob = bpy.data.objects['Fork leg ' + sd]
    ob.data.transform(Matrix.Translation((0, k * FY, 0)) @ Matrix.Diagonal((1, .96, 1, 1)) @ Matrix.Translation((0, -k * FY, 0)))
    bel, n = [(.0230, h(z_cup0) - .004)], 8
    for i in range(n):
        a, b = h(z_cup0) + (h(z_boot) - h(z_cup0)) * i / n, h(z_cup0) + (h(z_boot) - h(z_cup0)) * (i + 1) / n
        bel += [(.0268, a + (b - a) * .02), (.0272, a + (b - a) * .14), (.0338, a + (b - a) * .44), (.0342, a + (b - a) * .56), (.0276, a + (b - a) * .88)]
    mesh_object('Fork gaiter ' + sd, lathe(bel + [(.0270, h(z_boot)), (.0230, h(z_boot))], 56, f), 'gaiter', steer, sharp=60)
    mesh_object('Fork cover ' + sd, lathe([(.0215, h(z_clamp) - .01), (.0242, h(z_clamp) - .004), (.0242, h(z_sleeve)), (.0215, h(z_sleeve) + .004)], 48, f), 'black', steer)
    mesh_object('Fork cover rings ' + sd, merged(*[lathe([(.0240, a), (.0262, a + .0010), (.0262, a + .0075), (.0240, a + .0085)], 48, f) for a in (h(z_clamp) + .001, h(z_sleeve) - .009)]), 'rubber', steer)
    mesh_object('Lower yoke clamp ' + sd, lathe([(.0240, h(z_boot) - .002), (.0310, h(z_boot)), (.0322, h(z_boot) + .003), (.0322, h(z_clamp) - .003), (.0310, h(z_clamp)), (.0240, h(z_clamp))], 48, f), 'black', steer)
    mesh_object('Top yoke clamp ' + sd, lathe([(.0230, h(z_sleeve) + .003), (.0262, h(z_sleeve) + .004), (.0280, h(z_sleeve) + .008), (.0280, h(z_top) - .006), (.0258, h(z_top)), (.0225, h(z_top) + .001), (.0215, h(z_top) - .003), (0, h(z_top) - .003)], 48, f), 'black', steer)
    mesh_object('Fork cap ' + sd, merged(lathe([(.0205, h(z_top) - .004), (.0205, h(z_top) + .002), (.0190, h(z_top) + .0045), (0, h(z_top) + .0045)], 40, f), lathe([(.0125, h(z_top) + .004), (.0125, h(z_top) + .010), (.011, h(z_top) + .012), (0, h(z_top) + .012)], 6, f)), 'alloy', steer)
    # The flat foot that holds the axle, and its nut.
    foot = [P('s6', -.110, *q) for q in ((700, 700), (740, 760), (800, 772), (822, 800), (858, 888), (840, 905), (790, 925), (765, 910), (725, 820))]
    mesh_object('Fork foot ' + sd, prism([(-p.x, p.z) for p in foot], .036, face_frame(Vector((0, .1135 if k > 0 else -.0775, 0)), (0, 1, 0)), .006), 'black', steer)
    ax_ = axis_frame(Vector((AXLE_X, k * .1130, RF)), (0, k, 0))
    mesh_object('Axle washer ' + sd, lathe([(.0165, -.004), (.0165, .0015), (.0145, .0030), (0, .0030)], 36, ax_), 'black', steer)
    mesh_object('Axle nut ' + sd + ' front', lathe([(.0120, 0), (.0120, .010), (.0105, .0125), (.0055, .0125), (.0050, .008), (0, .008)], 6, ax_), 'steel', steer)
    q0, q1 = P('z2', -.128, 465, 370), P('z2', -.128, 620, 830)
    down = (q1 - q0).normalized()
    pill = prism(stadium(.0270, (q1 - q0).length), .0060, Matrix((Vector((0, k, 0)), Vector((0, k, 0)).cross(down) * -1, down)).transposed().to_4x4(), .0015)
    ob = mesh_object('Fork reflector ' + sd, pill, 'amber', steer)
    mid = (q0 + q1) / 2
    ob.data.transform(Matrix.Translation((mid.x, k * .1290, mid.z)))
    ob = mesh_object('Fork reflector seat ' + sd, prism(stadium(.0300, (q1 - q0).length + .004), .012, Matrix((Vector((0, k, 0)), Vector((0, k, 0)).cross(down) * -1, down)).transposed().to_4x4(), .0015), 'black', steer)
    ob.data.transform(Matrix.Translation((mid.x, k * .1262, mid.z)))
    # Mudguard lugs either side of the leg.
    for i, pts in enumerate((((495, 260), (560, 245), (600, 265), (605, 300), (580, 330), (520, 350)), ((370, 360), (300, 350), (255, 385), (250, 420), (285, 460), (360, 430)))):
        g = [P('z2', -.090, *q) for q in pts]
        mesh_object(f'Mudguard lug {sd}{i}', prism([(-p.x, p.z) for p in g], .018, face_frame(Vector((0, .0850 if k > 0 else -.0670, 0)), (0, 1, 0)), .004), 'black', steer)
mesh_object('Front spindle', rod((AXLE_X, -.112, RF), (AXLE_X, .112, RF), .0095), 'steel', steer)
mesh_object('Wheel spacers', merged(*[lathe([(.0165, 0), (.0165, .022), (0, .022)], 28, axis_frame(Vector((AXLE_X, k * .0530, RF)), (0, k, 0))) for k in (1, -1)]), 'black', steer)
tilt = Matrix.Rotation(-atan(RAKE), 4, 'Y')
top, low = Vector((fork_x(z_top - .014), 0, z_top - .014)), Vector((fork_x((z_boot + z_clamp) / 2), 0, (z_boot + z_clamp) / 2))
mesh_object('Top yoke', merged(rbox((.074, .165, .018), .007, Matrix.Translation(top + Vector((-.026, 0, -.004))) @ tilt, 4), rbox((.050, .190, .018), .008, Matrix.Translation(top + Vector((-.006, 0, -.002))) @ tilt, 4)), 'black', steer)
mesh_object('Lower yoke', merged(rbox((.060, .190, .032), .009, Matrix.Translation(low + Vector((-.012, 0, .002))) @ tilt, 4), rbox((.075, .084, .030), .013, Matrix.Translation(low + Vector((-.038, 0, -.006))) @ tilt, 4), lathe([(0, -.018), (.0150, -.018), (.0200, -.012), (.0200, .012)], 32, axis_frame(low + Vector((-.026, 0, -.020)), (-RAKE, 0, 1)))), 'black', steer)
mesh_object('Steering stem', rod(low + Vector((-.052, 0, -.024)), top + Vector((-.052, 0, .004)), .0150), 'black', steer)
nut = Vector(F.at('tt', 285, 565, z=top.z + .014))
nut.y = 0
mesh_object('Stem nut', merged(lathe([(.0165, -.012), (.0165, .002), (.0150, .005), (0, .005)], 36, axis_frame(nut, (-RAKE, 0, 1)))), 'alloy', steer)
key = Vector(F.at('tt', 535, 590, z=top.z + .012))
mesh_object('Ignition lock', lathe([(.0200, -.020), (.0200, .004), (.0180, .007), (.0165, .007)], 40, axis_frame(key, (-RAKE, 0, 1))), 'black', steer)
mesh_object('Ignition face', lathe([(.0166, .0066), (0, .0066)], 40, axis_frame(key, (-RAKE, 0, 1))), 'steel', steer)
mesh_object('Key slot', rbox((.010, .0030, .0010), .0003, axis_frame(key, (-RAKE, 0, 1)) @ Matrix.Translation((0, 0, .0070))), 'black', steer)

# Front caliper on the right, behind the leg, with its mounting plate.
cal = lambda pts, y: [(q.x, q.z) for q in (P('z2', y, *p) for p in pts)]
yc = -.0840
mesh_object('Front caliper', merged(prism(cal(((205, 1080), (230, 890), (300, 880), (350, 850), (400, 815), (440, 850), (445, 930), (475, 1000), (470, 1060), (420, 1130), (400, 1200), (340, 1240), (270, 1240), (215, 1200)), yc), .030, face_frame(Vector((0, -.0980, 0)), (0, -1, 0)), .005),
                                    prism(cal(((205, 1080), (230, 890), (400, 850), (440, 930), (400, 1200), (270, 1240)), yc), .016, face_frame(Vector((0, -.0520, 0)), (0, -1, 0)), .004),
                                    rbox((.026, .062, .075), .006, Matrix.Translation(P('z2', -.067, 188, 1062)) @ Matrix.Rotation(.35, 4, 'Y'), 3)), 'matte', steer)
mesh_object('Caliper pistons', merged(*[lathe([(r, -.006), (r, .004), (r - .003, .007), (0, .007)], 40, axis_frame(P('z2', -.0980, *q), (0, -1, 0))) for q, r in (((392, 1035), .0200), ((330, 1170), .0190))]), 'matte', steer)
mesh_object('Caliper plate', prism(cal(((490, 740), (560, 850), (590, 980), (650, 1120), (735, 1290), (690, 1255), (560, 1200), (490, 1120), (530, 1050), (475, 940), (470, 850)), yc), .008, face_frame(Vector((0, -.0815, 0)), (0, -1, 0)), .002), 'black', steer)
bolt = lambda r, y0=0.: [(r, y0 - .003), (r, y0 + .0025), (r * .82, y0 + .0045), (r * .48, y0 + .0045), (r * .42, y0 + .0015), (0, y0 + .0015)]
mesh_object('Caliper bolts', merged(*[lathe(bolt(r), 24, axis_frame(P('z2', -.0850, *q), (0, -1, 0))) for q, r in (((500, 905), .0090), ((525, 1150), .0090), ((430, 1340), .0065))]), 'steel', steer)
mesh_object('Caliper bolt seats', merged(*[rod(P('z2', -.0850, *q), P('z2', -.0740, *q), .0135, 28) for q in ((500, 905), (525, 1150))]), 'black', steer)
u = [P('z2', y, *q) for y, q in ((-.100, (200, 1040)), (-.106, (240, 1040)), (-.108, (255, 980)), (-.106, (235, 920)), (-.104, (215, 885)))]
mesh_object('Brake union', merged(tube(u[1:], .0042, 6, n=12), rod(u[0], u[1], .0080, 18)), 'steel', steer)
hose = [u[-1]] + [P('z2', y, *q) for y, q in ((-.106, (150, 780)), (-.112, (80, 660)), (-.115, (50, 500)), (-.116, (20, 200)))] + [P('z1', y, *q) for y, q in ((-.114, (625, 1330)), (-.112, (600, 1150)), (-.110, (560, 1000)), (-.108, (510, 880)), (-.106, (440, 780)), (-.104, (375, 640)), (-.104, (372, 500)))]
mesh_object('Front brake hose', tube(hose, .0040, 6, n=10), 'rubber', steer)
wire = [P('z2', y, *q) for y, q in ((-.090, (420, 1275)), (-.096, (300, 1250)), (-.104, (200, 1180)), (-.110, (130, 1020)), (-.114, (95, 800)), (-.116, (60, 620)), (-.118, (42, 480)))]
mesh_object('Wheel sensor wire', tube(wire, .0022, 6, n=8), 'rubber', steer)
mesh_object('Hose clips', merged(*[rbox((.014, .010, .012), .002, Matrix.Translation(P(*q)), 2) for q in (('z2', -.116, 45, 520), ('z2', -.116, 22, 90))]), 'rubber', steer)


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


skirt = lambda a: float(np.interp(a, [71, 76, 84, 98, 104, 124, 139, 159, 172], [.30, .50, .82, .90, .92, 1.12, 1.08, .90, .80]))
guard('Front mudguard', (AXLE_X, RF), .3150, 71, 168, .0705, .0420, steer, 'gloss', (5, 0), skirt)
guard('Front mudguard flap', (AXLE_X, RF), .3158, 163, 190.5, .0700, .0420, steer, 'matte', (3, 1.5), lambda a: 1.0 - .42 * max(0, (a - 172) / 18.5), 3.0)
mesh_object('Mudguard stay', merged(*[bar((.622, k * .0690, RF + .285), (.622, k * .0800, RF + .262), .030, .004, .001, (0, 1, 0)) for k in (1, -1)]), 'black', steer)

# --- Handlebar and controls ---
bars = [(.3660, 0, .9720), (.3660, -.050, .9720), (.3655, -.078, .9738), (.3600, -.100, .9830), (.3480, -.124, .9980), (.3330, -.146, 1.0075), (.3100, -.180, 1.0110), (.2740, -.255, 1.0095), (.2210, -.366, 1.0060)]
half = smooth_path(bars, 5)
full = [Vector((p.x, -p.y, p.z)) for p in half[:0:-1]] + half
mesh_object('Handlebar', sweep(full, superellipse(1, 1, 2, 20), (0, 0, 1), scale=[(max(.0111, .0140 - .09 * max(0, abs(p.y) - .085)),) * 2 for p in full]), 'black', steer)
for sd, k in (('L', 1), ('R', -1)):
    a = [Vector(F.at('tt', X, 750 if k < 0 else 372, z=.990)) for X in (258, 390)]
    for v in a:
        v.y = k * .0512
    mesh_object('Bar clamp ' + sd, merged(sweep([a[0] + Vector((-.004, 0, -.012)), a[1] + Vector((.004, 0, -.012))], superellipse(.0148, .0125, 5, 20), (0, 0, 1)), rbox((.034, .026, .040), .008, Matrix.Translation(a[1] + Vector((-.012, 0, -.036))) @ tilt, 3)), 'black', steer)
    mesh_object('Bar clamp bolts ' + sd, merged(*[lathe(bolt(.0072), 20, axis_frame(v + Vector((0, 0, -.0005)), (0, 0, 1))) for v in a]), 'steel', steer)
    mir = lambda v: Vector((v[0], -k * v[1], v[2]))
    g0, g1 = mir((.2660, -.2715, 1.0091)), mir((.2215, -.3650, 1.0061))
    d_ = (g1 - g0).normalized()
    L = (g1 - g0).length
    prof = [(.0112, 0), (.0205, .001), (.0205, .005), (.0165, .008)] + [(.0162 + .0007 * (i % 2), .010 + i * .0032) for i in range(int((L - .018) / .0032))] + [(.0170, L - .004), (.0112, L)]
    mesh_object('Grip ' + sd, lathe(prof, 36, axis_frame(g0, d_)), 'rubber', steer)
    mesh_object('Bar end ' + sd, lathe([(.0112, -.002), (.0185, 0), (.0190, .004), (.0175, .009), (.0070, .0105), (.0065, .008), (0, .008)], 36, axis_frame(g1, d_)), 'black', steer)
    sw = mir((.2790, -.2430, 1.0060))
    gf = axis_frame(sw, d_)
    mesh_object('Switch block ' + sd, merged(rbox((.050, .058, .046), .014, gf @ Matrix.Translation((0, -.003, 0)), 4), lathe([(.0165, .016), (.0240, .018), (.0245, .030), (.0205, .034)], 32, gf), rbox((.034, .026, .034), .007, gf @ Matrix.Translation((.004, -.030, -.004)), 3)), 'matte', steer)
    mesh_object('Switch buttons ' + sd, merged(rbox((.010, .010, .012), .002, Matrix.Translation(sw + Vector((-.026, 0, .006)))), rbox((.010, .018, .008), .002, Matrix.Translation(sw + Vector((-.022, 0, -.016))))), 'rubber', steer)
    # Lever, traced from above.
    tl = [Vector(F.at('t2', X, Y, z=z)) for X, Y, z in ((772, 335, .998), (762, 290, .997), (742, 245, .995), (727, 205, .993), (726, 170, .991), (733, 118, .988), (744, 88, .986))]
    lv = [Vector((p.x, k * p.y, p.z)) for p in tl]
    sm = smooth_path(lv, 6)
    mesh_object('Lever ' + sd, sweep(sm, superellipse(1, 1, 2.6, 14), (0, 0, 1), scale=[(.0085 - .0040 * min(1, i_ / len(sm) * 1.8), .0050 - .0008 * i_ / len(sm)) for i_ in range(len(sm))]), 'satin', steer)
    mesh_object('Lever ball ' + sd, lathe([(0, -.0078), (.0052, -.0058), (.0076, 0), (.0052, .0058), (0, .0078)], 20, axis_frame(lv[-1] + Vector((.004, k * .004, 0)), (0, 1, 0))), 'satin', steer)
    pv = lv[0] + Vector((-.012, -k * .006, 0))
    mesh_object('Lever perch ' + sd, merged(rbox((.050, .034, .022), .006, Matrix.Translation(pv + Vector((-.012, 0, .001))), 3), rod(pv + Vector((0, k * .010, -.013)), pv + Vector((0, k * .010, .013)), .0110, 24), rod(Vector((.312, k * .176, 1.0108)) - d_ * .010, Vector((.312, k * .176, 1.0108)) + d_ * .012, .0185, 28)), 'black', steer)
    mesh_object('Lever pivot ' + sd, lathe(bolt(.0062, .013), 20, axis_frame(pv + Vector((0, k * .010, 0)), (0, 0, 1))), 'steel', steer)
    # Round mirrors on cranked stalks.
    st = [Vector((q.x, k * abs(q.y), q.z)) for q in (P('s3', -y, X, Y) for y, X, Y in ((.340, 292, 206), (.3275, 335, 206), (.306, 368, 226), (.280, 379, 285), (.245, 389, 360), (.200, 402, 465), (.184, 410, 530), (.182, 414, 575)))]
    for q in st:
        q.y = k * float(np.interp(q.z, [1.050, 1.078, 1.150], [.182, .196, .338]))
    mesh_object('Mirror stalk ' + sd, tube(st, .0058, 6, n=16), 'black', steer)
    mesh_object('Mirror foot ' + sd, lathe([(0, -.006), (.0130, -.005), (.0130, .012), (.0095, .016), (0, .016)], 24, axis_frame(st[-1] - Vector((0, 0, .010)), (0, 0, 1))), 'black', steer)
    mc = mir((.2030, -.3515, 1.1585 + (.0055 if k < 0 else -.0050)))
    nf = axis_frame(mc, mir((-1, .10, -.14)))
    mesh_object('Mirror shell ' + sd, lathe([(.0505, .008), (.0535, .005), (.0535, .000), (.0500, -.010), (.0400, -.019), (.0230, -.025), (0, -.027)], 60, nf), 'black', steer)
    mesh_object('Mirror glass ' + sd, lathe([(.0505, .0075), (0, .0075)], 60, nf), 'mirror', steer)
    mesh_object('Mirror joint ' + sd, rod(mc + Vector((.020, 0, .003)), st[0] + Vector((.004, 0, 0)), .0095, 22), 'black', steer)
def fin(x0, x1, z, hy, th, corner=.020):
    pts = [((x0 + x1) / 2 + sx * ((x1 - x0) / 2 - corner) + corner * cos(a), sy * (hy - corner) + corner * sin(a)) for sx, sy, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)) for a in np.radians(np.linspace(a0, a0 + 90, 7))]

    def build(bm):
        lo = [bm.verts.new((x, y, z - th / 2)) for x, y in pts]
        hi = [bm.verts.new((x, y, z + th / 2)) for x, y in pts]
        bm.faces.new(lo[::-1])
        bm.faces.new(hi)
        for i in range(len(pts)):
            j = (i + 1) % len(pts)
            bm.faces.new((lo[i], lo[j], hi[j], hi[i]))
    return build


rs = Vector((.3560, -.1660, 1.0250))
mesh_object('Brake reservoir', merged(fin(-.0225, .0225, -.0040, .0315, .0290, .012), fin(-.0212, .0212, .0110, .0302, .0020, .012), fin(-.0230, .0230, .0165, .0320, .0090, .012), fin(-.0205, .0205, .0215, .0295, .0020, .011), fin(-.0190, .0190, -.0190, .0280, .0030, .010)), 'black', steer)
bpy.data.objects['Brake reservoir'].data.transform(Matrix.Translation(rs))
mesh_object('Reservoir window', lathe([(.0085, 0), (.0085, .0010), (0, .0010)], 24, axis_frame(rs + Vector((.0228, -.007, -.001)), (1, 0, 0))), 'fluid', steer)
mesh_object('Stop switch', merged(rbox((.016, .026, .009), .003, Matrix.Translation((.268, -.236, 1.0310)), 2)), 'red', steer)
for nm, pts in (('Brake line', [(.352, -.140, 1.004), (.395, -.110, .996), (.420, -.085, .970), (.412, -.070, .930), (.395, -.062, .890)]),
                ('Clutch cable', [(.340, .175, 1.000), (.392, .135, .992), (.420, .098, .965), (.405, .070, .920), (.380, .060, .880)]),
                ('Switch wiring', [(.285, .215, .995), (.330, .140, .978), (.385, .085, .950), (.385, .060, .905)])):
    mesh_object(nm, tube(pts, .0042, 8, n=10), 'rubber', steer)

# --- Headlamp, dials and front indicators ---
n = Vector((.9998, 0, -.018)).normalized()
lc = Vector((.5450, 0, .8290))
f = axis_frame(lc, n)
shell = [(0, -.101), (.030, -.099), (.052, -.088), (.068, -.072), (.0810, -.045), (.0900, -.020), (.0945, -.004), (.0932, -.003), (.0932, -.0015), (.0960, 0), (.0962, .012), (.0940, .027), (.0915, .0290), (.0800, .0275), (.0790, .020)]
mesh_object('Headlamp shell', lathe(shell, 112, f), 'black', steer)
mesh_object('Headlamp lens', lathe([(.0900, .0285), (.0820, .0345), (.0660, .0415), (.0450, .0462), (.0220, .0488), (0, .0495)], 96, f), 'lens', steer)
mesh_object('Headlamp bowl', lathe([(.0790, .0230), (.0700, .012), (.0480, -.004), (.0260, -.012), (0, -.014)], 80, f), 'reflector', steer)
lay = f @ Matrix.Translation((0, 0, .020))
# In the lamp's own frame x is across and y is up.
bits = [rbox((.150, .0230, .006), .003, lay, 2)]
for sx in (-1, 0, 1):
    for sy in (-1, 1):
        bits.append(rbox((.036 if sx else .040, .036 if sx else .044, .010), .008, lay @ Matrix.Translation((sx * .044, sy * (.033 if sx else .037), -.004)), 3))
mesh_object('Headlamp cells', merged(*bits), 'lampglass', steer)
mesh_object('Headlamp badge', merged(lathe([(.0190, .0030), (.0190, .0062), (.0170, .0070), (.0165, .0050), (0, .0050)], 48, lay)), 'chrome', steer)
sb = P('z1', -.092, 850, 768)
mesh_object('Yoke screws', merged(*[lathe(bolt(.0070), 18, axis_frame(Vector((fork_x(.738) + .0345, k * .0845, .738)), (1, 0, .1))) for k in (1, -1)], *[rod((fork_x(.738) - .01, k * .0845, .736), (fork_x(.738) + .030, k * .0845, .738), .0120, 24) for k in (1, -1)]), 'steel', steer)
mesh_object('Headlamp screws', merged(*[lathe(bolt(.0062), 18, axis_frame(Vector((sb.x, k * .0790, sb.z)), (0, k, 0))) for k in (1, -1)]), 'steel', steer)
for sd, k in (('L', 1), ('R', -1)):
    mesh_object('Lamp bracket ' + sd, merged(rbox((.056, .012, .050), .005, Matrix.Translation((.480, k * .1000, .830)), 3), rbox((.050, .030, .034), .007, Matrix.Translation((.460, k * .092, .832)), 3)), 'black', steer)
    b0, b1 = Vector((.4980, k * .1000, .8300)), Vector((.4930, k * .1640, .8300))
    mesh_object('Indicator stem ' + sd, sweep([b0.lerp(b1, t) for t in np.linspace(0, 1, 6)], superellipse(.0165, .0085, 3, 18), (0, 0, 1), scale=[(1 - .12 * t, 1 - .05 * t) for t in np.linspace(0, 1, 6)]), 'black', steer)
    c = axis_frame(Vector((.5030, k * .1885, .8300)), (1, 0, 0))
    mesh_object('Front indicator housing ' + sd, lathe([(0, -.0380), (.008, -.0365), (.017, -.0300), (.0250, -.0180), (.0300, -.004), (.0318, .0080), (.0305, .0090)], 48, c), 'chrome', steer)
    mesh_object('Front indicator lens ' + sd, lathe([(.0312, .0070), (.0315, .0120), (.0300, .0190), (.0240, .0240), (.0120, .0265), (0, .0270)], 48, c), 'amber', steer)


def dial(tag, face, r, depth, nd):
    """An instrument pod: cup, glass and a pale window."""
    f = axis_frame(face, nd)
    mesh_object(tag + ' case', lathe([(0, -depth), (r * .74, -depth), (r * .92, -depth * .80), (r * .985, -depth * .56), (r * .97, -depth * .54), (r * .97, -depth * .50), (r, -depth * .48), (r, -.004), (r * .965, 0), (r * .92, -.001), (r * .90, -.006)], 72, f), 'black', steer)
    mesh_object(tag + ' glass', lathe([(r * .905, -.0045), (0, -.0045)], 72, f), 'panel', steer)
    return f


nd = Vector((-.756, 0, .655))
mc, sc_ = P('s3', .049, 905, 730) + Vector((0, 0, .004)), P('s3', -.053, 872, 765) + Vector((0, 0, .002))
f = dial('Speedometer', Vector((mc.x, .049, mc.z)), .0550, .048, nd)
up_ = face_frame(Vector((mc.x, .049, mc.z)) - nd * .0042, nd)
mesh_object('Speed marks', merged(*[bar(up_ @ Vector((0, .0405 * cos(a), .0405 * sin(a))), up_ @ Vector((0, .0455 * cos(a), .0455 * sin(a))), .0014 if i % 3 else .0024, .0004, 0, nd) for i, a in enumerate(np.linspace(radians(-10), radians(190), 25))]), 'white', steer)
tf = lambda o: Matrix((Vector((0, -1, 0)), nd.cross(Vector((0, -1, 0))), nd)).transposed().to_4x4()
g = tf(0)
g.translation = Vector((mc.x, .049, mc.z)) - nd * .0041
mesh_object('Speedometer window', lathe([(.0230, 0), (.0230, .0003), (0, .0003)], 48, g @ Matrix.Translation((0, .004, 0))), 'screen', steer)
for body, dx, dy, size in (('0', 0, .006, .020), ('km/h', 0, -.008, .006), ('ROYAL ENFIELD', 0, -.026, .0052)):
    text_object('Dial ' + body, body, size, g @ Matrix.Translation((dx, dy, .0005)), 'ink' if dy > -.02 else 'white', .0002, steer)
mesh_object('Speed needle', bar(up_ @ Vector((.0006, -.030, .006)), up_ @ Vector((.0006, -.046, .010)), .0022, .0008, 0, nd), 'red', steer)
f = dial('Navigation pod', Vector((sc_.x, -.053, sc_.z)), .0308, .040, nd)
g = tf(0)
g.translation = Vector((sc_.x, -.053, sc_.z)) - nd * .0041
mesh_object('Navigation window', lathe([(.0205, 0), (.0205, .0003), (0, .0003)], 40, g @ Matrix.Translation((0, .003, 0))), 'screen', steer)
br0 = P('z1', 0, 640, 170)
mesh_object('Dial bracket', merged(*[bar(Vector((mc.x, y, mc.z)) + Vector((.028, 0, -.030)), Vector((.452, y * .7, .925)), .018, .040, .004, (0, 1, 0)) for y in (.049, -.050)], rbox((.050, .130, .012), .004, Matrix.Translation((.452, 0, .927)) @ Matrix.Rotation(.35, 4, 'Y'), 2), rod((.452, -.040, .925), (.452, .040, .925), .010, 18)), 'black', steer)
mesh_object('Bracket bolts', merged(*[lathe(bolt(.0068), 18, axis_frame(P('z1', k * .062, 470, 145), (0, k, 0))) for k in (1, -1)]), 'steel', steer)

# --- Tank and its lettering, seat, side covers ---
load_part('Tank', ['paint', 'white'])
tank = bpy.data.objects['Tank']


def lettering(name, shapes, k, mat, lift=.0005, depth=.0004):
    """Flat shapes traced on the side view, laid on the tank. Each is an outline followed by its holes."""
    cu = bpy.data.curves.new(name, 'CURVE')
    cu.dimensions, cu.fill_mode = '2D', 'BOTH'
    for ring in (r for shape in shapes for r in shape):
        sp = cu.splines.new('POLY')
        sp.points.add(len(ring) - 1)
        for p, (x, z) in zip(sp.points, ring):
            p.co = (x, z, 0, 1)
        sp.use_cyclic_u = True
    tmp = bpy.data.objects.new(name + ' tmp', cu)
    scene.collection.objects.link(tmp)
    bpy.context.view_layer.update()
    me = bpy.data.meshes.new_from_object(tmp.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(tmp)
    bpy.data.curves.remove(cu)
    bm = bmesh.new()
    bm.from_mesh(me)
    # Cut into small pieces so the shapes can follow the creases underneath.
    lo_, hi_ = ([f([v.co[i] for v in bm.verts]) for i in (0, 1)] for f in (min, max))
    for i in (0, 1):
        for c in np.arange(lo_[i] + .003, hi_[i], .003):
            bmesh.ops.bisect_plane(bm, geom=list(bm.verts) + list(bm.edges) + list(bm.faces), dist=1e-6, plane_co=(c, 0, 0) if i == 0 else (0, c, 0), plane_no=(1 - i, i, 0))
    face = bmesh.ops.extrude_face_region(bm, geom=list(bm.faces))
    bmesh.ops.translate(bm, vec=(0, 0, depth), verts=[v for v in face['geom'] if isinstance(v, bmesh.types.BMVert)])
    for v in bm.verts:
        v.co = Vector((v.co.x, k * (.19 + v.co.z), v.co.y))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(M[mat])
    ob = link(bpy.data.objects.new(name, me))
    conform(ob, tank, (0, k, 0), lift)
    return ob


def rounded_run(pts, curved, sub=5):
    """Straight between plain marks and curved through runs flagged as such."""
    out_ = []
    for run, c in zip(pts, curved):
        out_ += [tuple(p) for p in (smooth_path([(a, b, 0) for a, b in run], sub) if c else [Vector((a, b, 0)) for a, b in run])]
    return [(p[0], p[1]) for p in out_]


tl_ = lambda pts: [(p.x, p.z) for p in (P('tl', -.158, *q) for q in pts)]
R_ = [rounded_run([tl_([(40, 610), (45, 135), (175, 138)]), tl_([(175, 138), (240, 148), (300, 183), (333, 235), (340, 280), (325, 340), (290, 380), (242, 406)]), tl_([(242, 406), (275, 460), (320, 510), (376, 557)]), tl_([(376, 557), (270, 606)]), tl_([(270, 606), (215, 560), (165, 500), (123, 447)]), tl_([(123, 447), (105, 447), (104, 540)]), tl_([(104, 540), (108, 580), (115, 611)])], [0, 1, 1, 0, 1, 0, 1]),
      rounded_run([tl_([(110, 211), (150, 212)]), tl_([(150, 212), (190, 225), (215, 255), (219, 290), (208, 335), (180, 372), (140, 386)]), tl_([(106, 385)])], [0, 1, 0])]
O1 = [rounded_run([tl_([(736, 309), (690, 262), (630, 233), (565, 226), (490, 238), (420, 278), (378, 335), (363, 405), (374, 465), (400, 505), (428, 532)]), tl_([(503, 488)]), tl_([(503, 488), (485, 450), (478, 400), (487, 340), (520, 302), (565, 289), (610, 302), (638, 335), (653, 386)])], [1, 0, 1])]
O2 = [rounded_run([tl_([(760, 354), (773, 400), (772, 455), (750, 530), (700, 600), (630, 650), (550, 672), (470, 674), (390, 662), (316, 635)]), tl_([(428, 585)]), tl_([(428, 585), (480, 596), (540, 593), (600, 562), (638, 515), (655, 443)])], [1, 0, 1])]
Y_ = [rounded_run([tl_([(858, 242), (880, 243), (954, 405), (1004, 305)]), tl_([(1004, 305), (1014, 275), (1005, 245)]), tl_([(1111, 247), (994, 470), (992, 560)]), tl_([(992, 560), (995, 600), (1005, 630)]), tl_([(855, 627)]), tl_([(855, 627), (866, 595), (869, 555)]), tl_([(869, 465), (795, 318)])], [0, 1, 0, 1, 0, 1, 0])]
A_ = [rounded_run([tl_([(1184, 248), (1312, 250), (1425, 575)]), tl_([(1425, 575), (1438, 610), (1455, 637)]), tl_([(1300, 634)]), tl_([(1300, 634), (1306, 605), (1290, 543)]), tl_([(1174, 540)]), tl_([(1174, 540), (1157, 595), (1165, 633)]), tl_([(1057, 631)]), tl_([(1057, 631), (1080, 595), (1100, 545)]), tl_([(1180, 330)]), tl_([(1180, 330), (1191, 285), (1184, 248)])], [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]), tl_([(1234, 371), (1270, 479), (1196, 477)])]
L_ = [rounded_run([tl_([(1490, 254), (1638, 256)]), tl_([(1638, 256), (1627, 290), (1624, 340)]), tl_([(1622, 560)]), tl_([(1622, 560), (1690, 567), (1767, 556)]), tl_([(1755, 642), (1483, 637)]), tl_([(1483, 637), (1494, 600), (1497, 560)]), tl_([(1501, 320)]), tl_([(1501, 320), (1500, 290), (1490, 254)])], [0, 1, 0, 1, 0, 1, 0, 1])]
lettering('Royal', [R_, O1, O2, Y_, A_, L_], -1, 'white')
ql = lambda pts: [(p[0], p[2]) for p in (F.at('q19', X, Y, y=.158) for X, Y in pts)]
EN = [[ql([(361, 413), (455, 412), (457, 442), (396, 442), (396, 469), (446, 469), (448, 499), (397, 499), (398, 548), (440, 545), (482, 531), (530, 526), (545, 541), (500, 549), (455, 566), (415, 574), (371, 568)])],
      [ql([(466, 412), (513, 412), (560, 488), (557, 412), (597, 411), (599, 542), (562, 542), (502, 448), (505, 503), (472, 516)])],
      [ql([(607, 411), (694, 410), (696, 440), (645, 441), (645, 469), (689, 469), (689, 498), (646, 499), (648, 542), (611, 543)])],
      [ql([(710, 410), (760, 409), (763, 541), (722, 542)])],
      [ql([(777, 409), (868, 408), (869, 437), (817, 438), (818, 464), (862, 463), (863, 490), (819, 491), (820, 514), (878, 511), (880, 537), (783, 541)])],
      [ql([(883, 408), (926, 407), (930, 508), (964, 505), (960, 405), (1040, 404), (1074, 410), (1074, 553), (1030, 562), (975, 558), (925, 545), (886, 541)]), ql([(1004, 434), (1034, 438), (1052, 458), (1057, 482), (1045, 504), (1025, 514), (1007, 508)])]]
lettering('Enfield', EN, 1, 'white')
for sd, k in (('L', 1), ('R', -1)):
    for body, x0, x1, y0, y1 in (('ROYAL', 1198, 1387, 248, 303), ('ENFIELD', 1180, 1413, 312, 362)):
        a, b, c = P('tb', -.150, x0, (y0 + y1) / 2), P('tb', -.150, x1, (y0 + y1) / 2), P('tb', -.150, x0, y0)
        fr = Matrix((Vector((-k, 0, 0)), Vector((0, 0, 1)), Vector((0, k, 0)))).transposed().to_4x4()
        fr.translation = Vector(((a.x + b.x) / 2, k * .19, (a.z + b.z) / 2))
        conform(word(f'Tank name {body} {sd}', body, b.x - a.x, (y1 - y0) / 3280, fr, 'flash', .0003, 1.0), tank, (0, k, 0), .0007)
# Fine edge of the blue where it meets the white: one line over the tank, broken by the letters.
from mathutils.bvhtree import BVHTree as _B
tr = _B.FromPolygons([v.co for v in tank.data.vertices], [list(p.vertices) for p in tank.data.polygons])
runs = [[]]
for a in np.radians(np.linspace(-38, 218, 260)):
    d_, z_ = Vector((0, cos(a), sin(a))), .80
    for _ in range(4):
        hit, nn, _, _ = tr.ray_cast(Vector((anchors['white'] + .02 * (z_ - .76) + .0030, 0, .79)) + d_ * .4, -d_)
        z_ = hit.z if hit else z_
    gap = hit is None or z_ < .702 or (.748 < z_ < .794 if d_.y > 0 else .7265 < z_ < .8045) and abs(hit.y) > .08
    if gap:
        runs.append([])
    else:
        runs[-1].append((hit + nn * .0002, nn))
mesh_object('Tank edge line', merged(*[sweep([p for p, _ in q], superellipse(.0030, .0004, 4, 10), [n_ for _, n_ in q]) for q in runs if len(q) > 3]), 'flash')
cp = [Vector(F.at('t2', X, Y, z=.905)) for X, Y in ((376, 622), (382, 600), (410, 580), (440, 566), (470, 562), (500, 570), (519, 592), (526, 622), (519, 652), (500, 674), (470, 682), (440, 678), (410, 664), (382, 644))]
ring = smooth_path(cp, 4, closed=True)
cc_ = Vector((cp[4].x, 0, 0))


def cap_shape(bm):
    """The teardrop fuel cap: a low dome that follows its outline."""
    levels = [(1.0, .8860), (1.0, .9010), (.985, .9055), (.93, .9085), (.80, .9110), (.62, .9125), (.60, .9160), (.40, .9172), (.0, .9176)]
    rows = []
    for q, z in levels:
        rows.append([bm.verts.new((cc_.x + (p.x - cc_.x) * q, p.y * q, z - .16 * max(0, cc_.x - .01 - (cc_.x + (p.x - cc_.x) * q)) - .05 * max(0, (p.x - cc_.x) * q))) for p in ring] if q else [bm.verts.new((cc_.x, 0, z))])
    m = len(ring)
    for a, b in zip(rows, rows[1:]):
        for i in range(m):
            j = (i + 1) % m
            bm.faces.new((a[i], a[j], b[j], b[i]) if len(b) > 1 else (a[i], a[j], b[0]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)


mesh_object('Fuel cap', cap_shape, 'alloy', sharp=50)
load_part('Seat', ['seat'], keep=2.2)
seat_ = bpy.data.objects['Seat']
tr = _B.FromPolygons([v.co for v in seat_.data.vertices], [list(p.vertices) for p in seat_.data.polygons])
pipe_ = []
for k in (1, -1):
    run = [h_[0] - Vector((0, k * .0006, 0)) for h_ in (tr.ray_cast(Vector((x_, k * .3, z_)), Vector((0, -k, 0))) for x_, z_ in anchors['seam']) if h_[0]]
    pipe_.append(tube(run[::2] + [run[-1]], .0017, 2, n=8))
mesh_object('Seat piping', merged(*pipe_), 'seat')
for sd, k in (('L', 1), ('R', -1)):
    load_part('Air box frame ' + sd, ['matte'], keep=1.4)
    load_part('Side insert ' + sd, ['gloss'], keep=1.6)
    ins = bpy.data.objects['Side insert ' + sd]
    c = P('s2', -.170, 362, 688)
    fr = Matrix((Vector((-k, 0, 0)), Vector((0, 0, 1)), Vector((0, k, 0)))).transposed().to_4x4()
    fr.translation = Vector((c.x, k * .20, c.z))
    arcs = []
    for a0, a1 in ((radians(22), radians(158)), (radians(202), radians(338))):
        arcs.append([fr @ Vector((.0415 * cos(a), .0415 * sin(a), 0)) for a in np.linspace(a0, a1, 40)])
    ob = mesh_object('Badge ring ' + sd, merged(*[sweep(p_, superellipse(.0030, .0002, 6, 8), (0, k, 0)) for p_ in arcs]), 'badge')
    conform(ob, ins, (0, k, 0), .0003)
    for body, dy, w, cap_ in (('ROYAL ENFIELD', .0185, .042, .0058), ('HUNTER', .0010, .094, .0200), ('350', -.0190, .030, .0115)):
        conform(word(f'Badge {body} {sd}', body, w, cap_, fr @ Matrix.Translation((0, dy, 0)), 'white', .0003, 1.0), ins, (0, k, 0), .0004)
    lk = P('s5', -.172, 1288, 325)
    mesh_object('Side cover lock ' + sd, merged(lathe([(.0205, -.016), (.0205, .001), (.0175, .003), (.0145, .001), (.0140, .0025), (0, .0025)], 40, axis_frame(Vector((lk.x, k * .1490, lk.z)), (0, k, 0)))), 'steel' if k < 0 else 'matte')

# --- Grab rails, tail lamp, rear mudguard and plate ---
mm = lambda tile, y, X, Y, k: Vector(((lambda q: (q.x, k * y, q.z))(P(tile, -y, X, Y))))
for sd, k in (('L', 1), ('R', -1)):
    pth = [mm('s1', y, X, Y, k) for y, X, Y in ((.080, 542, 293), (.112, 590, 306), (.141, 680, 327), (.153, 760, 342), (.152, 850, 362), (.144, 920, 384), (.139, 968, 398))]
    sm = smooth_path(pth, 6)
    mesh_object('Grab rail ' + sd, sweep(sm, superellipse(1, 1, 3.2, 20), (0, 0, 1), scale=[(float(np.interp(i_ / (len(sm) - 1), [0, .06, .35, .7, 1], [.006, .0110, .0140, .0165, .0030])), float(np.interp(i_ / (len(sm) - 1), [0, .06, .35, .8, 1], [.006, .0105, .0115, .0105, .0035]))) for i_ in range(len(sm))]), 'satin')
    br = [P('s1', -.130, *q) for q in ((800, 382), (908, 402), (890, 470), (878, 482), (800, 470), (725, 460), (713, 430), (755, 432), (785, 405))]
    mesh_object('Grab rail bracket ' + sd, prism([(-p.x, p.z) for p in br], .030, face_frame(Vector((0, .140 if k > 0 else -.110, 0)), (0, 1, 0)), .004), 'satin')
t0 = Vector((-.8450, 0, .7690))
f = axis_frame(t0, (-1, 0, 0))
mesh_object('Tail lamp housing', lathe([(0, -.014), (.030, -.012), (.0385, -.002), (.0415, .012), (.0425, .026), (.0415, .0275)], 64, f), 'chrome')
mesh_object('Tail lamp lens', lathe([(.0418, .024), (.0415, .032), (.0385, .044), (.0320, .053), (.0200, .0585), (0, .0605)], 64, f), 'tail')
mesh_object('Tail lamp reflector', lathe([(.0300, .0562), (.0285, .0580), (.0275, .0562)], 48, f), 'tail')
mesh_object('Tail lamp stay', merged(rod((-.838, 0, .769), (-.795, 0, .772), .0140, 24), rbox((.040, .060, .050), .010, Matrix.Translation((-.790, 0, .762)), 3)), 'black')
for sd, k in (('L', 1), ('R', -1)):
    c = axis_frame(Vector((-.8620, k * .1335, .7690)), (-1, 0, 0))
    mesh_object('Rear indicator housing ' + sd, lathe([(0, -.0440), (.008, -.0425), (.016, -.0365), (.0235, -.0250), (.0285, -.010), (.0305, .0045), (.0292, .0055)], 48, c), 'chrome')
    mesh_object('Rear indicator lens ' + sd, lathe([(.0300, .0035), (.0302, .0090), (.0285, .0155), (.0220, .0205), (.0110, .0230), (0, .0235)], 48, c), 'amber')
    mesh_object('Rear indicator stem ' + sd, sweep([Vector((-.842, k * y, .7690)) for y in (.036, .070, .110)], superellipse(.0120, .0085, 3, 18), (0, 0, 1)), 'chrome')
crest = [(236, 592), (300, 546), (400, 492), (500, 457), (640, 437), (800, 432), (950, 447), (1040, 492), (1105, 572)]
lower = [(262, 604), (335, 604), (430, 597), (540, 579), (650, 575), (760, 580), (900, 604), (1010, 634), (1095, 648)]
wide_ = [.030, .052, .068, .079, .083, .085, .085, .085, .084]
cr = smooth_path([P('s1', 0, *q) for q in crest], 6)
lo_ = smooth_path([mm('s1', w, *q, 1) for w, q in zip(wide_, lower)], 6)


def tail_guard(bm):
    """The rear mudguard: an arched section between its traced crest and hem."""
    rows, th = [], .0022
    for c_, l_ in zip(cr, lo_):
        sec = []
        for j in range(25):
            t = (j / 12 - 1) * pi / 2
            s_, c2 = copysign(abs(sin(t)) ** .75, t) if j != 12 else 0, abs(cos(t)) ** .75
            sec.append(Vector((l_.x + (c_.x - l_.x) * c2, l_.y * s_, l_.z + (c_.z - l_.z) * c2)))
        mid_ = Vector((c_.x, 0, l_.z - .02))
        rows.append([bm.verts.new(p) for p in sec] + [bm.verts.new(p + (mid_ - p).normalized() * th) for p in sec[::-1]])
    m = len(rows[0])
    for a, b in zip(rows, rows[1:]):
        for j in range(m):
            bm.faces.new((a[j], a[(j + 1) % m], b[(j + 1) % m], b[j]))
    for row in (rows[0], rows[-1]):
        for j in range(24):
            bm.faces.new((row[j], row[j + 1], row[m - 2 - j], row[m - 1 - j]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)


mesh_object('Rear mudguard', tail_guard, 'gloss', sharp=50)
arm = [P('s1', 0, *q) for q in ((285, 598), (400, 594), (345, 650), (285, 703), (225, 735), (165, 812), (100, 905), (80, 928), (75, 980), (46, 1002), (52, 900), (120, 770), (165, 700), (210, 660))]
mesh_object('Plate arm', prism([(-p.x, p.z) for p in arm], .062, face_frame(Vector((0, .031, 0)), (0, 1, 0)), .008), 'matte')
mesh_object('Plate lamp', merged(rbox((.050, .058, .022), .009, Matrix.Translation(P('s1', 0, 132, 655)) @ Matrix.Rotation(.14, 4, 'Y'), 4), rbox((.030, .044, .020), .007, Matrix.Translation(P('s1', 0, 195, 655)), 3)), 'matte')
top_, bot_ = P('s1', 0, 138, 712), P('s1', 0, 40, 885)
along = (top_ - bot_).normalized()
nrm = Vector((-along.z, 0, along.x))
o = (top_ + bot_) / 2
fr = Matrix((nrm, Vector((0, -1, 0)), along)).transposed().to_4x4()
fr.translation = o
mesh_object('Plate rear', rbox((.0024, .196, (top_ - bot_).length), .0011, fr @ Matrix.Translation((.004, 0, 0))), 'plate')
mesh_object('Plate rear backing', merged(rbox((.005, .202, (top_ - bot_).length + .006), .0022, fr), rbox((.016, .236, .040), .008, fr @ Matrix.Translation((-.010, 0, .026)), 3)), 'black')
tf_ = Matrix((Vector((0, -1, 0)), along, nrm)).transposed().to_4x4()
tf_.translation = o + nrm * .0054
text_object('Plate rear text 1', 'TN 07', .038, tf_ @ Matrix.Translation((0, .022, 0)), 'ink', .0006)
text_object('Plate rear text 2', 'H 0350', .038, tf_ @ Matrix.Translation((0, -.022, 0)), 'ink', .0006)
rc = P('s1', 0, 27, 960)
mesh_object('Rear reflector', lathe([(0, .004), (.0235, .004), (.0255, .002), (.0260, -.002)], 40, axis_frame(rc, (-1, 0, .10))), 'tail')
mesh_object('Reflector holder', merged(lathe([(.0275, -.012), (.0275, -.001), (.0255, .001)], 40, axis_frame(rc, (-1, 0, .10)))), 'matte')

# --- Frame ---
for sd, k in (('L', 1), ('R', -1)):
    q = lambda tile, y, X, Y: mm(tile, y, X, Y, k)
    mesh_object('Seat rail ' + sd, tube([q('s2', .118, 60, 610), q('s2', .112, 200, 565), q('s2', .100, 330, 530), q('s2', .086, 470, 494), q('s2', .070, 590, 455), Vector((.060, k * .046, .735)), Vector((.220, k * .036, .790)), Vector((.325, k * .030, .835))], .0145, 6, n=18), 'frame')
    gus = [P('s1', -.140, *p_) for p_ in ((1128, 642), (1134, 618), (1152, 605), (1200, 598), (1320, 648), (1420, 690), (1500, 688))] + [P('s2', -.140, *p_) for p_ in ((66, 595), (92, 640), (90, 700), (118, 770), (190, 850), (170, 880), (60, 775))] + [P('s1', -.140, *p_) for p_ in ((1400, 885), (1310, 810), (1212, 742), (1190, 695), (1150, 690))]
    mesh_object('Frame plate ' + sd, prism([(-p_.x, p_.z) for p_ in gus], .012, face_frame(Vector((0, .1400 if k > 0 else -.1280, 0)), (0, 1, 0)), .004), 'frame')
    ci = P('s1', -.145, 1262, 707)
    mesh_object('Frame plate disc ' + sd, lathe([(.0170, -.004), (.0170, .0012), (.0158, .0018), (0, .0018)], 40, axis_frame(Vector((ci.x, k * .1400, ci.z)), (0, k, 0))), 'frame')
    mesh_object('Rear loop ' + sd, tube([q('s1', .130, 1180, 640), q('s1', .124, 1060, 520), q('s1', .100, 960, 440), q('s1', .085, 800, 415), q('s1', .070, 660, 385)], .0120, 6, n=16), 'frame')
    mesh_object('Seat tube ' + sd, tube([q('s5', .134, 1015, 200), q('s5', .126, 1130, 320), q('s5', .116, 1250, 440), q('s5', .108, 1340, 540), q('s5', .102, 1410, 625)], .0140, 5, n=18), 'frame')
    mesh_object('Cross stay ' + sd, tube([q('s5', .122, 1145, 440), q('s5', .150, 1085, 400), q('s5', .125, 1190, 383), q('s5', .115, 1290, 395)], .0095, 5, n=14), 'frame')
    # Pillion peg: a bent tube standing out over the silencer.
    mesh_object('Peg hanger ' + sd, merged(tube([q('s5', .128, 1148, 290), q('s5', .172, 1100, 345), q('s5', .204, 1040, 402), q('s5', .206, 1012, 460)], .0110, 6, n=16), tube([q('s5', .118, 1250, 400), q('s5', .160, 1150, 378), q('s5', .200, 1070, 425), q('s5', .204, 1030, 480)], .0100, 6, n=16)), 'frame')
    a, b = q('s5', .218, 1000, 478), q('s5', .236, 885, 312)
    fd = (b - a).normalized()
    mesh_object('Pillion peg ' + sd, merged(bar(a + fd * .010, b, .020, .030, .006, (0, k, 0)), bar(a - fd * .012, a + fd * .022, .030, .026, .004, (0, k, 0))), 'black')
    mesh_object('Pillion peg pin ' + sd, lathe(bolt(.0070), 20, axis_frame(q('s5', .234, 1012, 488), (0, k, 0))), 'steel')
    hb = q('s5', .150, 1077, 488)
    mesh_object('Hanger boss ' + sd, merged(rod(Vector((hb.x, k * .095, hb.z)), Vector((hb.x, k * .146, hb.z)), .0200, 32)), 'frame')
    mesh_object('Hanger bolt ' + sd, lathe(bolt(.0115), 28, axis_frame(Vector((hb.x, k * .1470, hb.z)), (0, k, 0))), 'steel')
    mesh_object('Silencer stay ' + sd, bar(hb, q('s5', .140, 1190, 505), .014, .034, .004, (0, 1, 0)), 'frame')
    # Pivot plate and the rider's peg hanger.
    piv = [P('s4', -.108, *p_) for p_ in ((-60, 540), (110, 532), (232, 565), (242, 700), (226, 850), (250, 960), (330, 1070), (335, 1140), (180, 1160), (90, 1120), (40, 1000), (-20, 880), (-70, 700))]
    mesh_object('Pivot plate ' + sd, prism([(-p_.x, p_.z) for p_ in piv], .014, face_frame(Vector((0, .1080 if k > 0 else -.0940, 0)), (0, 1, 0)), .004), 'frame')
    pl_ = [P('s5', -.170, *p_) for p_ in ((1118, 460), (1128, 450), (1150, 447), (1268, 448), (1290, 462), (1306, 505), (1340, 540), (1395, 600), (1482, 662), (1478, 682), (1432, 726), (1408, 712), (1386, 690), (1352, 612), (1318, 601), (1248, 592), (1182, 520))]
    mesh_object('Peg plate ' + sd, prism([(-p_.x, p_.z) for p_ in pl_], .010, face_frame(Vector((0, .1700 if k > 0 else -.1600, 0)), (0, 1, 0)), .003), 'cast')
    mesh_object('Peg plate posts ' + sd, merged(*[rod(q('s5', .098, *p_), q('s5', .164, *p_), .0110, 18) for p_ in ((1288, 532), (1361, 636))]), 'frame')
    mesh_object('Peg plate bolts ' + sd, merged(*[lathe(bolt(.0085), 24, axis_frame(q('s5', .1705, *p_), (0, k, 0))) for p_ in ((1288, 532), (1361, 636))]), 'steel')
    g = Vector((-.1810, k * .2520, .2680))
    mesh_object('Rider peg ' + sd, merged(rbox((.031, .084, .017), .005, Matrix.Translation(g) @ Matrix.Rotation(k * .07, 4, 'X'), 3), rbox((.027, .082, .012), .004, Matrix.Translation(g + Vector((0, 0, -.010))) @ Matrix.Rotation(k * .07, 4, 'X'), 2)), 'rubber')
    mesh_object('Rider peg joint ' + sd, merged(rbox((.030, .026, .034), .006, Matrix.Translation((-.181, k * .205, .264)), 3), bar((-.181, k * .160, .262), (-.181, k * .200, .264), .028, .026, .005), rod((-.181, k * .165, .248), (-.181, k * .190, .248), .0190, 30)), 'black')
    pv = P('s5', -.123, 1405, 487)
    mesh_object('Swinging arm pivot ' + sd, merged(lathe([(.0300, -.016), (.0300, .002), (.0270, .004), (.0175, .004)], 44, axis_frame(Vector((pv.x, k * .1120, pv.z)), (0, k, 0)))), 'black')
    mesh_object('Swinging arm nut ' + sd, lathe([(.0165, -.004), (.0165, .008), (.0140, .0105), (.0065, .0105), (.006, .007), (0, .007)], 6 if k < 0 else 32, axis_frame(Vector((pv.x, k * .1160, pv.z)), (0, k, 0))), 'steel')
    dn = [P('s4', -.055, *p_) for p_ in ((1345, 40), (1290, 200), (1225, 400), (1140, 610), (1062, 770))]
    run = [Vector((p_.x, k * y, p_.z)) for y, p_ in zip((.040, .048, .056, .064, .070), dn)] + [Vector((v[0], k * .074, v[2])) for v in (F.at('z3', X, Y, y=.074) for X, Y in ((228, 800), (285, 940), (345, 1003), (430, 1022), (520, 1030), (700, 1034), (860, 1030), (930, 985)))]
    mesh_object('Cradle tube ' + sd, tube([Vector((.352, k * .030, .800))] + run, .0145, 6, n=20), 'frame')
    web = [P('z1', -.045, *p_) for p_ in ((30, 480), (120, 340), (215, 302), (330, 318), (385, 560), (412, 700), (425, 830), (380, 900), (300, 960), (235, 1100), (170, 1230), (70, 1480), (-10, 1720), (-20, 1480), (-77, 1302), (-181, 1115), (-170, 900))]
    mesh_object('Head plate ' + sd, prism([(-p_.x, p_.z) for p_ in web], .006, face_frame(Vector((0, .046 if k > 0 else -.040, 0)), (0, 1, 0)), .002), 'frame')
    mesh_object('Head plate rib ' + sd, tube([P('z1', -k * -.0465, 385, 930) if 0 else Vector((v.x, k * .0465, v.z)) for v in (P('z1', -.0465, *p_) for p_ in ((390, 900), (280, 1000), (190, 1180), (110, 1390), (40, 1570)))], .0050, 6, n=10), 'frame')
    mesh_object('Head brace ' + sd, tube([Vector((v.x, k * y, v.z)) for v, y in ((P('z1', -.066, *p_), y) for p_, y in (((30, 905), .072), (120, 820) and ((120, 820), .070), ((220, 700), .066), ((290, 640), .060), ((345, 628), .050), ((395, 645), .034)))], .0135, 6, n=18), 'frame')
    hb_ = Vector(F.at('z3', 172, 665, y=.084))
    mesh_object('Engine mount ' + sd, merged(rod(Vector((hb_.x, k * .050, hb_.z)), Vector((hb_.x, k * .088, hb_.z)), .0145, 28), prism([(-v[0], v[2]) for v in (F.at('z3', X, Y, y=.080) for X, Y in ((165, 690), (230, 640), (275, 660), (285, 760), (310, 860), (285, 868), (235, 815)))], .008, face_frame(Vector((0, .088 if k > 0 else -.080, 0)), (0, 1, 0)), .002)), 'frame')
    mesh_object('Engine mount bolts ' + sd, merged(*[lathe(bolt(r), 22, axis_frame(Vector((v[0], k * .0885, v[2])), (0, k, 0))) for v, r in ((F.at('z3', 202, 716, y=.088), .0085), (F.at('z3', 236, 752, y=.088), .0062), (F.at('z3', 231, 652, y=.088), .0062))]), 'steel')
mesh_object('Headstock', rod(low + Vector((-.052, 0, .020)), top + Vector((-.052, 0, -.020)), .0270, 32), 'frame')
mesh_object('Frame cross tubes', merged(rod((-.500, -.128, .640), (-.500, .128, .640), .011), rod((-.735, -.100, .735), (-.735, .100, .735), .011), rod((-.262, -.100, .230), (-.262, .100, .230), .013), rod((.240, -.064, .400), (.240, .064, .400), .012), rod((-.178, -.108, .362), (-.178, .108, .362), .014)), 'frame')
mesh_object('Head plate web', rbox((.006, .080, .200), .002, Matrix.Translation((.318, 0, .700)) @ Matrix.Rotation(-.42, 4, 'Y'), 2), 'frame')
under = [P('s1', 0, *p_) for p_ in ((640, 395), (780, 412), (900, 440), (1000, 480), (1120, 560), (1300, 650), (1450, 690))] + [P('s2', 0, *p_) for p_ in ((90, 600), (200, 560), (340, 510), (300, 460), (120, 480), (0, 450))] + [P('s1', 0, *p_) for p_ in ((1300, 540), (1100, 450), (900, 380), (700, 360))]
mesh_object('Under-seat tray', prism([(-p_.x, p_.z) for p_ in under], .190, face_frame(Vector((0, .095, 0)), (0, 1, 0)), .012), 'matte')
mesh_object('Inner mudguard', prism([(-v[0], v[2]) for v in (F.at('S', X, Y, y=0) for X, Y in ((1370, 1230), (1500, 1255), (1640, 1330), (1700, 1430), (1690, 1520), (1668, 1530), (1640, 1440), (1560, 1360), (1470, 1300), (1360, 1262)))], .150, face_frame(Vector((0, .075, 0)), (0, 1, 0)), .010), 'matte')
mesh_object('Battery box', rbox((.150, .170, .150), .012, Matrix.Translation((-.225, 0, .600)), 3), 'matte')

# --- Swinging arm, shock absorbers, stands ---
for sd, k in (('L', 1), ('R', -1)):
    a = [Vector((x, k * y, z)) for x, y, z in ((-.7750, .1360, .3030), (-.6850, .1360, .3105), (-.5200, .1350, .3250), (-.3600, .1220, .3400), (-.2350, .1040, .3560), (-.1780, .0985, .3625))]
    mesh_object('Swinging arm ' + sd, sweep(smooth_path(a, 5), superellipse(.0150, .0315, 7, 28), (0, 0, 1)), 'frame', sharp=30)
    ax_ = axis_frame(Vector((-AXLE_X, k * .1512, RR)), (0, k, 0))
    mesh_object('Axle slot ' + sd, prism(stadium(.0230, .0560), .002, Matrix((Vector((0, k, 0)), Vector((0, 0, 1)), Vector((k * -1, 0, 0)))).transposed().to_4x4(), .0008), 'steel')
    bpy.data.objects['Axle slot ' + sd].data.transform(Matrix.Translation((-AXLE_X - .002, k * .1524, RR + .001)))
    mesh_object('Axle nut ' + sd, lathe([(.0145, 0), (.0145, .006), (.0125, .009), (.0060, .009), (.0055, .004), (0, .004)], 32, ax_), 'steel')
    tz = [P('z5', -.150, *p_) for p_ in ((690, 640), (692, 605), (735, 560), (790, 465), (820, 455), (850, 475), (880, 595), (885, 625))]
    mesh_object('Shock mount ' + sd, prism([(-p_.x, p_.z) for p_ in tz], .008, face_frame(Vector((0, .1590 if k > 0 else -.1510, 0)), (0, 1, 0)), .002), 'frame')
    s0, s1 = mm('z5', .1420, 800, 510, k), mm('s1', .1420, 1160, 645, k)
    d_ = (s1 - s0)
    L = d_.length
    g = axis_frame(s0, d_)
    mesh_object('Shock bolts ' + sd, merged(lathe(bolt(.0105), 26, axis_frame(Vector((s0.x, k * .1600, s0.z)), (0, k, 0))), lathe(bolt(.0120), 26, axis_frame(Vector((s1.x, k * .1560, s1.z)), (0, k, 0))), lathe(bolt(.0078), 22, axis_frame(mm('z5', .1600, 729, 493, k), (0, k, 0)))), 'steel')
    mesh_object('Shock eyes ' + sd, merged(rod(s1 - Vector((0, k * .012, 0)), s1 + Vector((0, k * .013, 0)), .0170, 30), rod(s0 - Vector((0, k * .012, 0)), s0 + Vector((0, k * .010, 0)), .0150, 30)), 'black')
    mesh_object('Shock body ' + sd, merged(lathe([(0, .004), (.0170, .010), (.0178, .020), (.0178, .070), (.0215, .073), (.0215, .079), (.0165, .082), (.0165, L * .60), (.0120, L * .61), (0, L * .61)], 36, g), lathe([(.0100, L * .905), (.0225, L * .910), (.0235, L * .935), (.0190, L * .955), (.0110, L * .96)], 36, g)), 'black')
    mesh_object('Shock rod ' + sd, rod(g @ Vector((0, 0, L * .55)), g @ Vector((0, 0, L * .97)), .0062, 20), 'chrome')
    turns, coil = 11.0, []
    for i in range(int(turns * 18) + 1):
        t = i / (turns * 18)
        # Closer turns at the bottom.
        h_ = .084 + (L * .905 - .084) * (t ** 1.12)
        coil.append(g @ Vector((.0222 * cos(2 * pi * turns * t), .0222 * sin(2 * pi * turns * t), h_)))
    mesh_object('Shock spring ' + sd, sweep(coil, superellipse(.0036, .0036, 2, 9), [d_.normalized()] * len(coil)), 'cast')
mesh_object('Rear spindle', rod((-AXLE_X, -.151, RR), (-AXLE_X, .151, RR), .0095), 'steel')
mesh_object('Rear spacers', merged(rod((-AXLE_X, -.122, RR), (-AXLE_X, -.053, RR), .0165, 24), rod((-AXLE_X, .101, RR), (-AXLE_X, .122, RR), .0165, 24)), 'black')
mesh_object('Swinging arm bridge', rod((-.300, -.112, .350), (-.300, .112, .350), .0190, 26), 'frame')
mesh_object('Centre stand', merged(*[tube([(-.200, k * .088, .235), (-.300, k * .098, .206), (-.400, k * .112, .198), (-.440, k * .120, .190)], .0105, 5, n=14) for k in (1, -1)], rod((-.300, -.098, .206), (-.300, .098, .206), .0090), *[rbox((.030, .024, .010), .003, Matrix.Translation((-.448, k * .122, .186)), 2) for k in (1, -1)]), 'frame')
mesh_object('Side stand', merged(tube([(-.150, .112, .215), (-.215, .140, .222), (-.330, .176, .236), (-.392, .196, .245)], .0085, 6, n=14), rbox((.046, .030, .008), .003, Matrix.Translation((-.398, .200, .242)) @ Matrix.Rotation(.5, 4, 'X')), rod((-.150, .098, .215), (-.150, .122, .215), .0130, 24)), 'black')

# --- Engine ---
load_part('Engine case', ['iron'], keep=1.2)
load_part('Clutch cover', ['engine'], keep=2)
load_part('Alternator cover', ['engine'], keep=1.7)
load_part('Sprocket cover', ['engine'], keep=1.5)
load_part('Rocker cover', ['iron'], keep=1.4)
cover = bpy.data.objects['Clutch cover']
fr = Matrix((Vector((1, 0, 0)), Vector((0, 0, 1)), Vector((0, -1, 0)))).transposed().to_4x4()
for body, X, Y, w, cap_ in (('ROYAL', 440, 798, 158, 46), ('ENFIELD', 443, 845, 200, 46)):
    c = P('s4', -.178, X, Y)
    fr.translation = Vector((c.x, -.20, c.z))
    conform(word('Cover name ' + body, body, w / 2 / 1163, cap_ / 2 / 1163, fr, 'engine', .0011, 1.0), cover, (0, -1, 0), .0001)
mesh_object('Cover bolts right', merged(*[lathe(bolt(.0074), 20, axis_frame(P('s4', -.1345, *p_), (0, -1, 0))) for p_ in ((370, 627), (508, 610), (619, 630), (708, 655), (833, 705), (911, 750), (974, 822), (962, 950), (866, 1022), (806, 1114), (285, 695), (243, 817), (280, 935))]), 'bolt')
mesh_object('Cover cap bolts', merged(*[merged(rod(P('s4', -.150, *p_), P('s4', -.1755, *p_), .0092, 22), lathe(bolt(.0070), 20, axis_frame(P('s4', -.1760, *p_), (0, -1, 0)))) for p_ in ((670, 703), (817, 757), (694, 857))]), 'bolt')
gl = Vector((F.GLASS[0], -.1405, F.GLASS[1]))
mesh_object('Oil window ring', lathe([(.0145, -.004), (.0145, .0015), (.0135, .002), (.0118, .0008)], 40, axis_frame(gl, (0, -1, 0))), 'steel')
mesh_object('Oil window', lathe([(.0120, .0008), (0, .0008)], 32, axis_frame(gl, (0, -1, 0))), 'fluid')
z3 = lambda y, X, Y: Vector(F.at('z3', X, Y, y=y))
mesh_object('Cover bolts left', merged(*[lathe(bolt(.0072), 20, axis_frame(z3(.1272, *p_), (0, 1, 0))) for p_ in ((289, 583), (289, 625), (387, 576), (491, 562), (581, 499), (670, 437), (722, 481), (686, 581), (656, 688), (647, 791), (610, 887), (513, 903), (420, 901), (338, 831), (295, 731))]), 'bolt')
mesh_object('Sump bolts', merged(*[lathe(bolt(.0066), 20, axis_frame(z3(.1060, *p_), (0, 1, 0))) for p_ in ((353, 936), (438, 990), (538, 985), (668, 978), (768, 971), (564, 1008), (652, 1005))]), 'bolt')
sump = [z3(.09, *p_) for p_ in ((300, 850), (345, 905), (640, 905), (850, 880), (880, 960), (860, 1000), (700, 1012), (430, 1010), (360, 960))]
mesh_object('Sump', prism([(-v.x, v.z) for v in sump], .190, face_frame(Vector((0, .102, 0)), (0, 1, 0)), .008), 'iron')
mesh_object('Sump ribs', merged(*[bar(z3(.1030, 380, Y), z3(.1030, 640, Y - 14), .004, .006, .001) for Y in (938, 958)]), 'iron')
st = Vector((F.STARTER[0], 0, F.STARTER[1]))
mesh_object('Starter lugs', merged(*[rod(P('s4', -.060, *p_), P('s4', -.1200, *p_), .0112, 24) for p_ in ((384, 572), (336, 560), (536, 535))]), 'iron')
mesh_object('Starter bolts', merged(*[lathe(bolt(.0070), 20, axis_frame(P('s4', -.1230, *p_), (0, -1, 0))) for p_ in ((480, 488), (536, 535), (384, 572), (336, 560))]), 'bolt')
fins_ = []


for grp, HY, th, rows in (('Cylinder head fins', .0900, .0034, ((505, 930, 173), (502, 935, 193), (498, 940, 214), (500, 948, 236), (506, 950, 257), (506, 947, 278), (497, 944, 300), (494, 940, 322), (502, 925, 344))), ('Barrel fins', .0820, .0036, ((531, 958, 372), (533, 952, 398), (528, 946, 424), (535, 942, 449), (537, 936, 474), (546, 926, 499)))):
    out_ = []
    for x0, x1, Y in rows:
        a, b = P('s4', -HY, x0, Y), P('s4', -HY, x1, Y)
        out_.append(fin(a.x, b.x, (a.z + b.z) / 2, HY, th))
    mesh_object(grp, merged(*out_), 'iron', sharp=30)
a, b = P('s4', -.07, 575, 345), P('s4', -.07, 885, 165)
mesh_object('Cylinder head', rbox((b.x - a.x, .150, b.z - a.z), .014, Matrix.Translation(((a.x + b.x) / 2, 0, (a.z + b.z) / 2)), 3), 'iron')
a, b = P('s4', -.07, 590, 520), P('s4', -.07, 880, 350)
mesh_object('Cylinder', rbox((b.x - a.x, .140, b.z - a.z), .016, Matrix.Translation(((a.x + b.x) / 2, 0, (a.z + b.z) / 2)), 3), 'iron')
a, b = P('s4', -.08, 574, 552), P('s4', -.08, 872, 503)
c = P('s4', -.08, 918, 552)
mesh_object('Cylinder foot', merged(rbox((b.x - a.x, .166, b.z - a.z), .006, Matrix.Translation(((a.x + b.x) / 2, 0, (a.z + b.z) / 2)), 3), *[fin(P('s4', -.08, X0, Y).x, P('s4', -.08, X1, Y).x, P('s4', -.08, X0, Y).z, .078, .004, .010) for X0, X1, Y in ((560, 918, 552), (600, 920, 575), (690, 915, 592), (720, 918, 605), (800, 916, 620))]), 'iron')
pads = []
for k in (1, -1):
    for X, Y0, Y1, hy in ((580, 180, 340, .0905), (700, 180, 340, .0905), (795, 180, 340, .0905), (900, 200, 335, .0905), (695, 372, 500, .0825), (800, 372, 500, .0825), (850, 372, 500, .0825)):
        a, b = P('s4', -hy, X, Y0), P('s4', -hy, X, Y1)
        pads.append(rbox((.0060, .008, a.z - b.z), .002, Matrix.Translation((a.x, k * (hy - .0060), (a.z + b.z) / 2)), 2))
mesh_object('Fin dampers', merged(*pads), 'rubber')
pg = P('s4', -.090, 750, 235)
mesh_object('Spark plug', merged(lathe([(.0155, -.060), (.0160, .010), (.0140, .018), (0, .018)], 28, axis_frame(pg + Vector((0, 0, .018)), (0, -1, .25))), rbox((.030, .016, .075), .008, Matrix.Translation(pg + Vector((0, .002, .004))), 3)), 'rubber')
mesh_object('Plug lead', tube([P('s4', -.098, 752, 190), P('s4', -.102, 765, 150), P('s4', -.098, 768, 100), P('s4', -.080, 745, 62), Vector((.080, -.045, .705))], .0040, 6, n=10), 'rubber')
mesh_object('Rocker cover bolts', merged(*[lathe(bolt(.0078), 20, axis_frame(z3(.0930, *p_), (0, 1, 0))) for p_ in ((397, 164), (475, 162))]), 'steel')
mesh_object('Plug cover plate', rbox((.044, .006, .020), .003, Matrix.Translation(z3(.0905, 436, 176)), 2), 'iron')
a, b = P('s4', -.03, 445, 245), P('s4', -.03, 580, 245)
f = axis_frame(Vector((a.x - .035, 0, a.z)), (1, 0, 0))
L = b.x - a.x + .035
mesh_object('Inlet boot', lathe([(0, 0), (.0300, 0), (.0330, .010), (.0330, .034), (.0370, .036), (.0370, .046), (.0310, .048), (.0290, .060), (.0360, .062), (.0360, .074), (.0290, .076), (.0290, L), (0, L)], 44, f), 'rubber')
mesh_object('Throttle body', merged(rbox((.034, .074, .070), .009, Matrix.Translation((a.x + .008, .004, a.z)), 3), rod((a.x + .010, .030, a.z + .004), (a.x + .010, .066, a.z + .004), .0200, 24)), 'iron')
mesh_object('Inlet bolts', merged(*[lathe(bolt(.0065), 18, axis_frame(P('s4', -.052, *p_), (0, -1, 0))) for p_ in ((497, 188), (470, 322))]), 'steel')
mesh_object('Temperature sensor', merged(rod(P('s4', -.055, 440, 380), P('s4', -.055, 600, 380), .0060, 16), rod(P('s4', -.055, 440, 380), P('s4', -.055, 478, 380), .0080, 6)), 'rubber')
mesh_object('Breather pipe', tube([P('s4', -.030, 1010, 200), P('s4', -.032, 1045, 175), P('s4', -.032, 1070, 135), P('s4', -.032, 1052, 95), P('s4', -.032, 1055, 50)], .0085, 6, n=14), 'rubber')
# Clutch lever and cable, on top of the right cover.
cl = P('s4', -.150, 432, 655)
mesh_object('Clutch post', lathe([(.0150, -.018), (.0170, -.006), (.0170, .012), (.0150, .015), (0, .015)], 32, axis_frame(cl, (0, 0, 1))), 'engine')
mesh_object('Clutch spring', merged(*[lathe([(.0070, -.0014), (.0095, 0), (.0070, .0014)], 20, axis_frame(cl + Vector((0, 0, .018 + .0042 * i)), (.12, 0, 1))) for i in range(5)], rbox((.024, .012, .013), .003, Matrix.Translation(cl + Vector((.002, 0, .042))), 2), rod(cl + Vector((0, -.010, .042)), cl + Vector((0, .010, .042)), .0065, 16)), 'steel')
mesh_object('Clutch cable end', merged(rod(P('s4', -.148, 460, 570), P('s4', -.146, 770, 580), .0022, 10), rod(P('s4', -.146, 590, 573), P('s4', -.146, 650, 576), .0042, 14), rod(P('s4', -.146, 690, 578), P('s4', -.146, 768, 581), .0046, 14)), 'steel')
mesh_object('Clutch cable lower', tube([P('s4', -.146, 768, 581), P('s4', -.142, 900, 592), P('s4', -.128, 1050, 594), P('s4', -.105, 1140, 588), Vector((.330, -.070, .560)), Vector((.352, -.050, .680))], .0050, 6, n=10), 'rubber')
mesh_object('Cable bracket', merged(bar(P('s4', -.146, 664, 668), P('s4', -.146, 666, 568), .010, .017, .002, (0, 1, 0)), rbox((.018, .018, .016), .002, Matrix.Translation(P('s4', -.146, 666, 575)), 2)), 'black')
hn = Vector((.2980, .0000, .5150))
mesh_object('Horn', merged(lathe([(0, -.026), (.018, -.024), (.030, -.008), (.0370, -.003), (.0370, .003), (.032, .006), (.022, .004), (.014, .006), (0, .006)], 44, axis_frame(hn, (.98, 0, .1))), bar(hn + Vector((-.020, 0, 0)), hn + Vector((-.045, .052, .005)), .020, .004, .001)), 'black')

# --- Exhaust ---
pi_ = [(-.040, 955, 285), (-.062, 1000, 294), (-.088, 1050, 296), (-.108, 1110, 305), (-.122, 1170, 334), (-.131, 1212, 385), (-.136, 1230, 450), (-.139, 1216, 530), (-.141, 1180, 620), (-.143, 1135, 735), (-.144, 1090, 845), (-.144, 1050, 945), (-.143, 1012, 1040), (-.141, 965, 1120), (-.140, 900, 1185), (-.140, 830, 1215), (-.140, 760, 1222), (-.141, 600, 1222), (-.142, 400, 1222), (-.143, 250, 1221), (-.145, 150, 1213), (-.149, 60, 1187)]
pp = [P('s4', y, X, Y) for y, X, Y in pi_]
mesh_object('Exhaust pipe', tube(pp + [Vector(F.CAN_B) + Vector(F.CAN_DIR) * .02, Vector(F.CAN_B) - Vector(F.CAN_DIR) * .03], .0232, 6, n=32), 'pipe')
fg = P('s4', -.070, 970, 292)
mesh_object('Exhaust flange', merged(lathe([(.0225, -.010), (.0300, -.008), (.0300, .004), (.0235, .010)], 40, axis_frame(fg + Vector((0, .012, 0)), (.88, -.47, 0))), bar(P('s4', -.055, 955, 238), P('s4', -.078, 1000, 350), .012, .022, .004, (1, 0, 0))), 'iron')
mesh_object('Exhaust flange bolts', merged(*[merged(rod(P('s4', -.070, X - 14, Y), P('s4', -.080, X + 14, Y), .0060, 6), lathe(bolt(.0085), 18, axis_frame(P('s4', -.080, X, Y), (.5, -.85, 0)))) for X, Y in ((967, 240), (1002, 350))]), 'steel')
sh = [P('s4', y, X, Y) for y, X, Y in ((-.140, 772, 1222), (-.141, 600, 1222), (-.142, 400, 1222), (-.143, 250, 1221), (-.145, 150, 1213), (-.149, 60, 1187))]
mesh_object('Exhaust sleeve', tube(sh + [Vector(F.CAN_B)], .0252, 6, n=32), 'pipe')
mesh_object('Exhaust sleeve screws', merged(*[lathe([(.0095, -.006), (.0095, .0008), (.0080, .0030), (0, .0040)], 24, axis_frame(P('s4', -.1645, X, Y), (0, -1, .1))) for X, Y in ((768, 1186), (32, 1148))]), 'steel')
mesh_object('Exhaust box', rbox((.215, .062, .016), .007, Matrix.Translation(P('s4', -.138, 490, 1279)), 3), 'pipe')
load_part('Silencer', ['pipe'], keep=1.5)
load_part('Silencer shield', ['pipe'], keep=1.6)
fsi = Vector(F.CAN_A)
mesh_object('Silencer outlet', lathe([(0, .055), (.0195, .055)], 32, axis_frame(fsi, F.CAN_DIR)), 'ink')
sil = bpy.data.objects['Silencer shield']
from mathutils.bvhtree import BVHTree as _B2
tr = _B2.FromPolygons([v.co for v in sil.data.vertices], [list(p.vertices) for p in sil.data.polygons])
sb_ = []
for X, Y in ((927, 518), (1157, 628)):
    a, b = Vector((0, -.42, 0)), Vector((0, -.2, 0))
    a.x, a.z = F.one('s5', -.42, X, Y)
    b.x, b.z = F.one('s5', -.2, X, Y)
    hit, nn, _, _ = tr.ray_cast(a, (b - a).normalized())
    sb_ += [lathe([(.0110, -.006), (.0110, .0012), (.0090, .0036), (.0050, .0036), (.0045, .0010), (0, .0010)], 28, axis_frame(hit, nn))]
mesh_object('Silencer bolts', merged(*sb_), 'steel')

# --- Brakes, chain and foot controls ---
rcal = lambda pts, y: [(v.x, v.z) for v in (P('z5', y, *p_) for p_ in pts)]
mesh_object('Rear caliper', merged(prism(rcal(((395, 215), (465, 180), (560, 135), (625, 175), (630, 250), (610, 330), (590, 390), (540, 405), (480, 380), (455, 320), (415, 290)), -.100), .018, face_frame(Vector((0, -.1160, 0)), (0, -1, 0)), .004), prism(rcal(((395, 215), (560, 135), (630, 250), (590, 390), (455, 320)), -.090), .014, face_frame(Vector((0, -.0640, 0)), (0, -1, 0)), .003),
                                   rbox((.070, .052, .020), .005, Matrix.Translation(P('z5', -.0900, 500, 195)) @ Matrix.Rotation(-.55, 4, 'Y'), 3), lathe([(.0225, -.006), (.0225, .006), (.0200, .009), (0, .009)], 40, axis_frame(P('z5', -.1160, 535, 330), (0, -1, 0)))), 'matte')
mesh_object('Rear caliper stay', prism([(v.x, v.z) for v in (P('zr', -.105, *p_) for p_ in ((660, 350), (690, 338), (720, 350), (800, 405), (800, 440), (770, 520), (790, 560), (700, 640), (660, 620), (640, 560), (650, 500), (690, 470), (690, 420), (672, 400)))], .008, face_frame(Vector((0, -.1100, 0)), (0, -1, 0)), .002), 'black')
mesh_object('Rear caliper pins', merged(*[lathe([(r, -.006), (r, .004), (r - .002, .006), (0, .006)], 24, axis_frame(P('z5', -.1130, *p_), (0, -1, 0))) for p_, r in (((571, 448), .0072), ((665, 185), .0085))]), 'steel')
mesh_object('Rear brake hose', tube([P('z5', y, *p_) for y, p_ in ((-.118, (580, 215)), (-.122, (650, 222)), (-.124, (690, 270)), (-.122, (670, 350)), (-.118, (655, 410)), (-.117, (640, 500)), (-.117, (665, 580)), (-.117, (590, 610)), (-.117, (520, 570)), (-.117, (530, 520)))], .0042, 6, n=10), 'rubber')
rv = P('s5', -.150, 1000, 312)
mesh_object('Brake fluid pot', rod(rv + Vector((0, 0, -.018)), rv + Vector((0, 0, .010)), .0190, 32), 'fluid')
mesh_object('Brake fluid lid', lathe([(.0210, .009), (.0210, .018), (.0185, .020), (0, .020)], 32, axis_frame(rv, (0, 0, 1))), 'black')
mesh_object('Brake fluid hose', tube([rv + Vector((.004, 0, -.018)), P('s5', -.146, 1030, 360), P('s5', -.140, 1080, 430), P('s5', -.140, 1180, 560), P('s5', -.140, 1240, 640)], .0050, 6, n=10), 'rubber')
mcp = [P('s5', -.146, *p_) for p_ in ((1205, 600), (1245, 655))]
mesh_object('Brake cylinder', merged(rod(P('s5', -.146, 1130, 440), P('s5', -.146, 1200, 590), .0125, 24), rod(P('s5', -.146, 1225, 580), P('s5', -.146, 1295, 650), .0095, 20)), 'black')
mesh_object('Brake cylinder rod', rod(P('s5', -.146, 1200, 600), P('s5', -.146, 1262, 668), .0038, 14), 'steel')
pd = [P('s4', y, *p_) for y, p_ in ((-.180, (-20, 900)), (-.182, (60, 880)), (-.184, (130, 890)), (-.186, (200, 930)), (-.188, (260, 1010)), (-.190, (310, 1068)), (-.192, (355, 1090)), (-.194, (430, 1094)))]
mesh_object('Brake pedal', sweep(smooth_path(pd, 6), superellipse(.0035, .0135, 5, 16), (0, 0, 1), scale=[(1, float(np.interp(i_, [0, 8, 20, 34, 42], [.9, 1.25, 1.35, 1.0, .75]))) for i_ in range(43)]), 'cast')
pdp = P('s4', -.216, 462, 1092)
mesh_object('Brake pedal pad', merged(rbox((.044, .050, .012), .004, Matrix.Translation(pdp), 2), *[rbox((.005, .048, .007), .001, Matrix.Translation(pdp + Vector((dx, 0, .008))), 1) for dx in (-.016, -.0055, .0055, .016)]), 'cast')
mesh_object('Exhaust hanger', merged(rbox((.032, .014, .052), .006, Matrix.Translation(P('s4', -.128, 300, 1125)), 3), lathe([(.0165, -.006), (.0165, .002), (.0145, .004), (0, .004)], 6, axis_frame(P('s4', -.136, 298, 1114), (0, -1, 0)))), 'black')
mesh_object('Exhaust hanger bolt', lathe(bolt(.0100, .004), 26, axis_frame(P('s4', -.136, 298, 1114), (0, -1, 0))), 'steel')
gp = z3(.180, 856, 876)
mesh_object('Gear lever', merged(tube([gp, z3(.184, 770, 892), z3(.188, 700, 912), Vector((-.060, .195, .243)), Vector((-.043, .197, .242))], .0060, 5, n=14), rod(gp - Vector((0, .040, 0)), gp + Vector((0, .008, 0)), .0165, 30), rod((-.043, .194, .242), (-.043, .236, .240), .0075, 18)), 'black')
mesh_object('Gear pedal rubber', lathe([(.0075, 0), (.0100, .001)] + [(.0100 if i % 2 else .0088, .003 + i * .0028) for i in range(12)] + [(.0100, .037), (.0075, .038), (0, .038)], 24, axis_frame(Vector((-.043, .199, .242)), (0, 1, -.03))), 'rubber')
mesh_object('Gear link', merged(rod(z3(.176, 660, 945), z3(.176, 862, 945), .0042, 14), *[rod(z3(.172, X, Y), z3(.181, X, Y), .0085, 20) for X, Y in ((660, 868), (678, 928), (858, 945))], bar(z3(.176, 660, 868), z3(.176, 678, 940), .008, .014, .003, (0, 1, 0)), bar(z3(.172, 856, 876), z3(.176, 860, 945), .008, .016, .003, (0, 1, 0))), 'steel')
cx, cz = -.1130, .3640
r0, r1 = .0340, .0980
Df = Vector((cx + AXLE_X, 0, cz - RR))
ph = np.arcsin((r1 - r0) / Df.length)
be = np.arctan2(Df.z, Df.x)
A0, A1 = be + pi / 2 + ph, be - pi / 2 - ph
loop = [Vector((cx + r0 * cos(t), CY, cz + r0 * sin(t))) for t in np.linspace(A0, A1, 11)] + [Vector((-AXLE_X + r1 * cos(t), CY, RR + r1 * sin(t))) for t in np.linspace(A1, A0 - 2 * pi, 27)]
dense = []
for i in range(len(loop)):
    p_, q_ = loop[i], loop[(i + 1) % len(loop)]
    k = max(1, round((q_ - p_).length / .0080))
    dense += [p_.lerp(q_, j / k) for j in range(k)]
mesh_object('Chain', sweep(dense, superellipse(.0060, .0066, 5, 8), (0, 1, 0), closed=True, scale=[(1, 1.0 if i % 2 else .62) for i in range(len(dense))]), 'chain', sharp=20)
r9 = lambda y, pts: [(-v[0], v[2]) for v in (F.at('r19', X, Y, y=y) for X, Y in pts)]
at_ = lambda y: face_frame(Vector((0, y, 0)), (0, 1, 0))
mesh_object('Chain guard', merged(prism(r9(.108, ((925, 712), (1262, 710), (1300, 760), (1292, 772), (1255, 748), (1230, 742), (1000, 744), (985, 748), (940, 735))), .007, at_(.1110), .002),
                                  prism(r9(.108, ((1345, 712), (1415, 704), (1440, 708), (1474, 738), (1440, 748), (1425, 770), (1360, 772), (1346, 750))), .007, at_(.1110), .002),
                                  prism(r9(.108, ((925, 712), (1262, 710), (1262, 716), (925, 718))), .032, at_(.1110), .001)), 'matte')


# Small fixings brought to the surface they sit on.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from settle import settle  # noqa: E402
bpy.context.view_layer.update()
for sd, k in (('L', 1), ('R', -1)):
    settle('Side cover lock ' + sd, (0, k, 0), .0032)
    settle('Axle slot ' + sd, (0, k, 0), .0015)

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
bpy.ops.wm.save_as_mainfile(filepath=str(out / 'hunter.blend'))
bpy.ops.export_scene.gltf(filepath=str(out / 'hunter.glb'), export_format='GLB', export_apply=True,
                          export_yup=True, export_cameras=False, export_lights=False)
print('saved', out)
