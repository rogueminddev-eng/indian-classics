"""Assemble the Harley-Davidson X440 in BlenderCLI.

blender model/build.py PARTS_DIR OUT_DIR [decimate_ratio]

Loads the polygonised panels from mesh.py, adds the turned and boxed trim
(cast wheels, forks, exhaust, frame, chain and controls), sets the
steering and axle pivots, checks steering and wheel clearance, then saves
x440.blend and exports x440.glb.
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
car = bpy.data.collections.new('Harley-Davidson X440')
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
    'paint': material('X440 paint', (.150, .147, .145), .70, .42, .9),
    'skin': material('Panel graphite', (.012, .013, .016), .1, .34, .3),
    'line': material('Pinstripe', (.27, .28, .29), .1, .34, .3),
    'comb': material('Honeycomb print', (.085, .088, .094), .2, .38),
    'badge': material('Badge silver', (.72, .73, .75), .9, .24),
    'orange': material('Badge orange', (.80, .17, .015), 0, .36),
    'white': material('Lettering white', (.80, .80, .78), 0, .4),
    'cover': material('Side cover black', (.016, .017, .019), .1, .30, .3),
    'wheel': material('Wheel enamel', (.014, .014, .016), .3, .38, .1),
    'band': material('Tyre lettering', (.026, .028, .030), 0, .55),
    'matte': material('Matt plastic', (.021, .022, .024), 0, .50),
    'black': material('Satin black', (.013, .013, .015), .25, .38),
    'frame': material('Frame enamel', (.010, .010, .012), .2, .28, .5),
    'engine': material('Engine cover', (.034, .035, .037), .55, .46),
    'iron': material('Engine black', (.013, .013, .014), .3, .46),
    'pipe': material('Silencer black', (.022, .022, .023), .35, .46),
    'titan': material('Exhaust steel', (.27, .24, .21), 1, .40),
    'steelcover': material('Brushed steel', (.20, .20, .20), 1, .36),
    'seat': material('Seat cover', (.018, .0185, .0195), 0, .58),
    'panel': material('Dial face', (.008, .009, .011), 0, .10, .9),
    'screen': material('Dial window', (.62, .68, .70), 0, .22, .5),
    'chrome': material('Chrome', (.93, .93, .95), 1, .07),
    'mirror': material('Mirror glass', (.80, .83, .86), 1, .03),
    'alloy': material('Bright alloy', (.50, .50, .52), .95, .30),
    'satin': material('Lamp lettering', (.30, .31, .32), .6, .40),
    'zinc': material('Zinc plate', (.62, .64, .67), 1, .36),
    'disc': material('Brake disc', (.60, .59, .58), 1, .28),
    'steel': material('Bright steel', (.72, .72, .74), 1, .22),
    'brass': material('Bolt cores', (.62, .44, .12), .9, .35),
    'gold': material('Bump stop', (.42, .23, .06), 0, .5),
    'fluid': material('Fluid', (.62, .44, .16), 0, .25, .3),
    'tyre': material('Tyre rubber', (.011, .011, .012), 0, .74),
    'rubber': material('Moulded rubber', (.016, .016, .017), 0, .6),
    'chain': material('Chain', (.14, .15, .17), .9, .42),
    'lens': material('Headlamp glass', (.92, .94, .96), 0, .03, 0, .28, 1),
    'reflector': material('Reflector', (.80, .81, .83), 1, .22),
    'lampglass': material('Headlamp', (.72, .75, .78), .55, .16, .8, 1, 0, .05),
    'tail': material('Tail lamp', (.42, .006, .012), 0, .12, 0, 1, 0, .1),
    'amber': material('Reflector amber', (.85, .26, .004), 0, .14, 0, 1, 0, .1),
    'clear': material('Indicator', (.80, .82, .84), .3, .12, .6),
    'plate': material('Display plate', (.014, .014, .015), 0, .4),
    'ink': material('Dark lettering', (.012, .012, .014), 0, .45),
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


def dial(tag, face, r, depth, nd):
    """An instrument pod: cup, glass and a pale window."""
    f = axis_frame(face, nd)
    mesh_object(tag + ' case', lathe([(0, -depth), (r * .74, -depth), (r * .92, -depth * .80), (r * .985, -depth * .56), (r * .97, -depth * .54), (r * .97, -depth * .50), (r, -depth * .48), (r, -.004), (r * .965, 0), (r * .92, -.001), (r * .90, -.006)], 72, f), 'black', steer)
    mesh_object(tag + ' glass', lathe([(r * .905, -.0045), (0, -.0045)], 72, f), 'panel', steer)
    return f


def lettering(name, shapes, k, mat, target, lift=.0005, depth=.0004, step=.003):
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
        for c in np.arange(lo_[i] + step, hi_[i], step):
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
    conform(ob, target, (0, k, 0), lift)
    return ob


def rounded_run(pts, curved, sub=5):
    """Straight between plain marks and curved through runs flagged as such."""
    out_ = []
    for run, c in zip(pts, curved):
        out_ += [tuple(p) for p in (smooth_path([(a, b, 0) for a, b in run], sub) if c else [Vector((a, b, 0)) for a, b in run])]
    return [(p[0], p[1]) for p in out_]


# Measured marks to places. y is the distance from the middle; k = 1 is the rider's left, -1 the right.
def V(pic, X, Y, y):
    return Vector(F.at(pic, X, Y, y=y))


def sym(k, X, Y, y, pic='R'):
    """A mark on one side, taken to side k."""
    p = V(pic, X, Y, -y if pic == 'R' else y)
    return Vector((p.x, k * y, p.z))


def slab(pts, face, depth, k=1, bevel=.003):
    """A flat shape from (x, z) points: its outer face at y = k * face, its thickness inward."""
    return prism([(-k * a, c) for a, c in pts], depth, face_frame(Vector((0, k * face, 0)), (0, k, 0)), bevel)


def cut(pic, pts, face, depth, k=None, bevel=.003, soft=False):
    """slab() from picture marks."""
    q = F.s(pic, -face if pic == 'R' else face, pts)
    return slab([tuple(p) for p in F.smooth(q, 5)] if soft else q, face, depth, k or (-1 if pic == 'R' else 1), bevel)


BOLT = lambda r, y0=0.: [(r, y0 - .003), (r, y0 + .0025), (r * .82, y0 + .0045), (r * .48, y0 + .0045), (r * .42, y0 + .0015), (0, y0 + .0015)]


def studs(name, spots, k, mat='steel', parent=None, washer=None):
    """Bolt heads on a side: (point, radius) pairs."""
    mesh_object(name, merged(*[lathe(BOLT(r), 22, axis_frame(p, (0, k, 0))) for p, r in spots]), mat, parent)
    if washer:
        mesh_object(name + ' seats', merged(*[lathe([(r * 1.55, -.012), (r * 1.55, -.0025), (r * 1.4, -.0012), (0, -.0012)], 28, axis_frame(p, (0, k, 0))) for p, r in spots]), washer, parent)


def side_frame(p, k):
    f = Matrix((Vector((-k, 0, 0)), Vector((0, 0, 1)), Vector((0, k, 0)))).transposed().to_4x4()
    f.translation = p
    return f


def cast_wheel(tag, x, parent, R, W, bead, lip, count, phase, hub, hub_w, root, tip, deep, pads=True, blade=5, inset=.62, pattern=None):
    """Tyre, rim and straight cast spokes that widen at both ends."""
    axle = empty('Axle ' + tag, (x, 0, R), parent)
    f = axis_frame(Vector((x, 0, R)), (0, 1, 0), (1, 0, 0))
    mesh_object('Tyre ' + tag, cut_tread(tyre_profile(R, W, bead + .003), f, *pattern) if pattern else tread(tyre_profile(R, W, bead + .003), f, tag == 'F'), 'tyre', axle, sharp=42)
    thin('Tyre ' + tag, .42)
    mesh_object('Rim ' + tag, lathe(rim_section(bead, lip), 160, f), 'wheel', axle)
    at_ = lambda r, t, d=0: f @ Vector((r * sin(t), r * cos(t), d))
    arms, ribs = [lathe([(.016, -hub_w), (hub * .72, -hub_w), (hub * .84, -hub_w * .9), (hub, -hub_w * .55), (hub, hub_w * .55), (hub * .84, hub_w * .9), (hub * .72, hub_w), (.016, hub_w), (.016, -hub_w)], 60, f)], []
    r1 = bead - .0165
    for i in range(count):
        t = radians(phase + 360 * i / count)
        rs = np.linspace(hub * .8, r1 + .004, 22)
        u = (rs - rs[0]) / (rs[-1] - rs[0])
        wide = root + (tip - root) * np.minimum(1, u * 1.15) + .55 * tip * np.maximum(0, (u - .86) / .14) ** 2 + .35 * root * np.maximum(0, (.16 - u) / .16) ** 2
        thick = deep + (lip * inset - deep) * u
        arms.append(sweep([at_(r, t) for r in rs], superellipse(1, 1, blade, 20), (0, 1, 0), scale=list(zip(wide, thick))))
        if pads:
            for sgn in (1, -1):
                arms.append(bar(at_(r1 - .002, t, sgn * lip * .74), at_(bead - .001, t, sgn * lip * .90), tip * 2.1, .006, .002, (0, sgn, 0)))
    mesh_object('Spokes ' + tag, merged(*arms), 'wheel', axle)
    return axle, f


def side_text(tag, axle, x, R, W, words, mat='band', side=(1, -1)):
    """Raised words round a tyre wall: (text, middle angle, height, radius)."""
    ty, letters = bpy.data.objects['Tyre ' + tag], []
    for k in side:
        for body, mid_a, cap_, rr in words:
            for i_, ch in enumerate(body):
                if ch == ' ':
                    continue
                a = radians(mid_a) - (i_ - (len(body) - 1) / 2) * cap_ * 1.02 / rr
                up_ = Vector((-k * cos(a), 0, sin(a)))
                fr = Matrix((up_.cross(Vector((0, k, 0))), up_, Vector((0, k, 0)))).transposed().to_4x4()
                fr.translation = Vector((x, k * W * .62, R)) + up_ * rr
                letters.append(word(f'Tyre name {tag}{k}{body}{mid_a}{i_}', ch, cap_ * (.35 if ch == 'I' else .78), cap_, fr, mat, .0002, 1.0))
                conform(letters[-1], ty, (0, k, 0), .0003)
    joined(f'Tyre names {tag}', letters, mat, axle)


def coil(p0, p1, r, wire, turns, power=1.0):
    d = p1 - p0
    g = axis_frame(p0, d)
    n = int(turns * 18)
    return sweep([g @ Vector((r * cos(2 * pi * turns * i / n), r * sin(2 * pi * turns * i / n), d.length * (i / n) ** power)) for i in range(n + 1)], superellipse(wire, wire, 2, 9), [d.normalized()] * (n + 1))


def round_box(x0, x1, r, a):
    """Outline helper: a pill of half length a along x."""
    return [(x0 + r * cos(t), x1 + r * sin(t)) for t in np.linspace(0, 2 * pi, 40, endpoint=False)]


def chain_loop(cx, cz, r0, x1, z1, r1, y, back=0.0):
    """Outline of a chain round two sprockets (front first)."""
    D = Vector((cx - x1, 0, cz - z1))
    ph, be = np.arcsin((r1 - r0) / D.length), np.arctan2(D.z, D.x)
    A0, A1 = be + pi / 2 - ph, be - pi / 2 + ph
    loop = [Vector((cx + r0 * cos(t), y, cz + r0 * sin(t))) for t in np.linspace(A0, A1, 11)] + [Vector((x1 + r1 * cos(t), y, z1 + r1 * sin(t))) for t in np.linspace(A1, A0 - 2 * pi, 27)]
    dense = []
    for i in range(len(loop)):
        p_, q_ = loop[i], loop[(i + 1) % len(loop)]
        n = max(1, round((q_ - p_).length / .0080))
        dense += [p_.lerp(q_, j / n) for j in range(n)]
    mesh_object('Chain', sweep(dense, superellipse(.0060, .0066, 5, 8), (0, 1, 0), closed=True, scale=[(1, 1.0 if i % 2 else .62) for i in range(len(dense))]), 'chain', sharp=20)


def grip(sd, k, g0, g1, end=.020):
    """Rubber grip with its collars and the metal end piece."""
    d = (g1 - g0).normalized()
    L = (g1 - g0).length
    prof = [(.0112, 0), (.0205, .001), (.0205, .005), (.0165, .008)] + [(.0162 + .0006 * (i % 2), .010 + i * .0032) for i in range(int((L - .018) / .0032))] + [(.0205, L - .005), (.0205, L - .001), (.0112, L)]
    mesh_object('Grip ' + sd, lathe(prof, 36, axis_frame(g0, d)), 'rubber', steer)
    mesh_object('Bar end ' + sd, lathe([(.0112, -.002), (.0150, 0), (.0172, .004), (.0168, end * .5), (.0148, end - .002), (.0100, end), (.0095, end - .006), (0, end - .006)], 36, axis_frame(g1, d)), 'black', steer)
    return d


FONTS = {'bold': '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf', 'italic': '/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf'}


def word(name, body, wide, cap, frame, mat, depth, space, font='bold', heavy=.012):
    """Lettering fitted to a measured width and capital height."""
    cu = bpy.data.curves.new(name, 'FONT')
    face = bpy.data.fonts.load(FONTS[font], check_existing=True) if Path(FONTS[font]).exists() else None
    if face:
        cu.font = face
    cu.body, cu.size, cu.space_character, cu.resolution_u = body, 1, space, 5
    cu.offset = heavy
    cu.align_x, cu.align_y = 'CENTER', 'CENTER'
    tmp = bpy.data.objects.new(name + ' tmp', cu)
    scene.collection.objects.link(tmp)
    bpy.context.view_layer.update()
    me = bpy.data.meshes.new_from_object(tmp.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(tmp)
    bpy.data.curves.remove(cu)
    if face and not face.users:
        bpy.data.fonts.remove(face)
    xs, ys = [v.co.x for v in me.vertices], [v.co.y for v in me.vertices]
    fx, fy = wide / (max(xs) - min(xs)), cap / (max(ys) - min(ys))
    for v in me.vertices:
        v.co = Vector(((v.co.x - (max(xs) + min(xs)) / 2) * fx, (v.co.y - (max(ys) + min(ys)) / 2) * fy, 0))
    bm = bmesh.new()
    bm.from_mesh(me)
    grown = bmesh.ops.extrude_face_region(bm, geom=list(bm.faces))
    bmesh.ops.translate(bm, vec=(0, 0, depth), verts=[v for v in grown['geom'] if isinstance(v, bmesh.types.BMVert)])
    bmesh.ops.transform(bm, matrix=frame, verts=bm.verts)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(M[mat])
    return link(bpy.data.objects.new(name, me))


def cut_tread(profile, frame, N, lines, back=1, depth=.0055, segments=1320, band=.040, step=.0021):
    """Road tyre with a pattern of grooves. lines: (points as (pitch share, signed half-width share), half groove in metres); the pattern repeats N times round."""
    rmax, wmax = max(p[0] for p in profile), max(p[1] for p in profile)
    fine = []
    for (r0, a0), (r1, a1) in zip(profile, profile[1:]):
        k = max(1, int(np.hypot(r1 - r0, a1 - a0) / step)) if min(r0, r1) > rmax - band else 2
        fine += [(r0 + (r1 - r0) * i / k, a0 + (a1 - a0) * i / k) for i in range(k)]
    fine.append(profile[-1])
    pitch, ts = 2 * pi * rmax / N, 2 * pi * np.arange(segments) / segments
    ph = (back * ts * N / (2 * pi)) % 1

    def groove(r, a):
        out_ = np.full(segments, -1.)
        for pts, w in lines:
            for (u0, v0), (u1, v1) in zip(pts, pts[1:]) if len(pts) > 1 else [(pts[0], pts[0])]:
                a_, b_ = np.array([u0 * pitch, v0 * wmax]), np.array([u1 * pitch, v1 * wmax])
                if min(v0, v1) * wmax - .006 > a or max(v0, v1) * wmax + .006 < a:
                    continue
                for turn_ in range(-2, 3):
                    p = np.stack([(ph + turn_) * pitch, np.full(segments, a)], 1)
                    t = np.clip(((p - a_) @ (b_ - a_)) / max((b_ - a_) @ (b_ - a_), 1e-12), 0, 1)
                    out_ = np.maximum(out_, w - np.linalg.norm(p - a_ - t[:, None] * (b_ - a_), axis=1))
        return depth * np.clip(out_ / .0012 + .5, 0, 1) * np.clip((r - (rmax - band)) / .004, 0, 1)

    def build(bm):
        rings = []
        for r, a in fine:
            c_ = groove(r, a) if r > rmax - band else np.zeros(segments)
            rings.append([bm.verts.new(frame @ Vector(((r - c) * cos(t), (r - c) * sin(t), a))) for t, c in zip(ts, c_)])
        for k in range(len(rings) - 1):
            for i in range(segments):
                j = (i + 1) % segments
                bm.faces.new((rings[k][i], rings[k][j], rings[k + 1][j], rings[k + 1][i]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return build


def inset(ring, d):
    """A closed outline moved inwards by d, corners mitred."""
    p = np.array(ring, float)
    area = np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    e = np.roll(p, -1, 0) - p
    n = np.stack([-e[:, 1], e[:, 0]], 1) / np.linalg.norm(e, axis=1)[:, None] * np.sign(area)
    m = np.roll(n, 1, 0)
    return [tuple(q) for q in p + d * (n + m) / (1 + np.sum(n * m, 1))[:, None]]

# --- Wheels: ten straight cast spokes, 18 inch front and 17 inch rear ---
F_TREAD = (24, [([(0, 0), (.127, .52), (.20, .62), (.254, .636), (.32, .60), (.37, .50), (.46, 0), (.55, -.46), (.62, -.60), (.73, -.656), (.83, -.60), (.89, -.50), (1, 0)], .0015), ([(-.27, .09), (.24, -.10), (.73, .09), (1.24, -.10)], .0014),
                ([(.74, -.31)], .0022), ([(.24, .28)], .0022), ([(.62, .47), (.73, .37), (.86, .48)], .0016), ([(.14, -.50), (.24, -.41), (.37, -.53)], .0016),
                ([(.73, .64), (.86, .82), (1.08, .84)], .0014), ([(1.08, .84), (1.33, .88)], .0008), ([(.25, -.68), (.37, -.85), (.57, -.87)], .0014), ([(.57, -.87), (.85, -.92)], .0008)], 1)
R_TREAD = (25, [([(0, .10), (.52, -.08), (1, .10)], .0017), ([(-.17, -.42), (-.02, -.29), (.19, -.47)], .0024), ([(.35, .44), (.52, .32), (.70, .46)], .0024), ([(0, .40)], .0022), ([(.52, -.37)], .0022),
                ([(-.01, -.63), (.10, -.83), (.38, -.86)], .0019), ([(.38, -.86), (.68, -.90)], .0009), ([(.51, .67), (.62, .86), (.87, .89)], .0019), ([(.87, .89), (1.16, .94)], .0009)], -1)
axles = {}
axles['F'], fF = cast_wheel('F', AXLE_X, steer, RF, .1000, .2322, .0330, 10, -9, .058, .046, .0125, .0100, .0190, pattern=F_TREAD)
axles['R'], fR = cast_wheel('R', -AXLE_X, None, RR, .1430, .2195, .0540, 10, 26, .064, .060, .0130, .0105, .0230, pattern=R_TREAD)
side_text('F', axles['F'], AXLE_X, RF, .1000, (('ZAPPER HYKE', 205, .0205, .2745), ('MRF', 85, .0205, .2745), ('MRF', -85, .0205, .2745)))
side_text('R', axles['R'], -AXLE_X, RR, .1430, (('ZAPPER HYKE', 200, .0230, .2640), ('MRF', 90, .0230, .2640), ('MRF', -82, .0230, .2640)))
for tag, x, R, a, b in (('F', AXLE_X, RF, 9, .2322), ('R', -AXLE_X, RR, -90, .2195)):
    f = axis_frame(Vector((x, 0, R)), (0, 1, 0), (1, 0, 0))
    e = Vector((sin(radians(a)), cos(radians(a)), 0))
    mesh_object('Valve ' + tag, merged(rod(f @ (e * (b - .018)), f @ (e * (b - .034)), .0056), rod(f @ (e * (b - .034)), f @ (e * (b - .050)), .0036)), 'black', axles[tag])


def petal_disc(name, x, R, y, radius, inner, holes, parent, count, twist, bolts, carrier, ring):
    """Drilled disc on a carrier of curved arms."""
    k = 1 if y > 0 else -1
    f = axis_frame(Vector((x, y, R)), (0, k, 0), (1, 0, 0))
    mesh_object(name, lathe([(inner, -.0024), (radius, -.0024), (radius, .0024), (inner, .0024), (inner, -.0024)], 128, f), 'disc', parent)
    w = radius - inner
    mesh_object(name + ' holes', merged(*[rod(f @ Vector((q * cos(a), q * sin(a), -.0027)), f @ Vector((q * cos(a), q * sin(a), .0027)), .0036, 10) for i in range(holes) for a, q in [(2 * pi * i / holes, inner + w * (.30, .70, .52)[i % 3])]]), 'black', parent)
    parts_ = [lathe([(inner - .008, .0030), (inner + .003, .0030), (inner + .003, -.0030), (inner - .008, -.0030), (inner - .008, .0030)], 120, f)]
    if ring:
        parts_.append(lathe([(ring - .015, .0050), (ring - .003, .0050), (ring - .003, .0026), (carrier - .002, .0026), (carrier - .002, .0010), (ring - .015, .0010), (ring - .015, .0050)], 90, f))
        parts_.append(lathe([(.034, .0040), (.044, .0040), (.044, 0), (.034, 0), (.034, .0040)], 60, f))
    for i in range(count):
        a0 = 2 * pi * i / count
        pts = [f @ Vector((q * cos(a0 + twist * t ** 1.4), q * sin(a0 + twist * t ** 1.4), .0008)) for t in np.linspace(0, 1, 9) for q in [carrier - .004 + (inner + .002 - carrier) * t if ring else carrier + (inner - .003 - carrier) * t]]
        parts_.append(sweep(pts, superellipse(1, 1, 5, 12), (0, 1, 0), scale=[(.0056 + .0040 * abs(2 * t - 1) ** 2.6, .0024) for t in np.linspace(0, 1, 9)]))
    mesh_object(name + ' carrier', merged(*parts_), 'matte', parent)
    mesh_object(name + ' bolt cores', merged(*[lathe([(.0046, .0062), (0, .0062)], 6, f @ Matrix.Translation((carrier * cos(a), carrier * sin(a), 0))) for a in bolts]), 'brass', parent)
    mesh_object(name + ' bolts', merged(*[lathe([(.0092, -.0020), (.0092, .0072), (.0074, .0086), (.0050, .0086), (.0045, .0060), (0, .0060)], 24, f @ Matrix.Translation((carrier * cos(a), carrier * sin(a), 0))) for a in bolts]), 'steel', parent)
    if ring:
        mesh_object(name + ' speed slots', merged(*[bar(f @ Vector(((ring - .0125) * cos(a), (ring - .0125) * sin(a), .0051)), f @ Vector(((ring - .0045) * cos(a), (ring - .0045) * sin(a), .0051)), .0026, .0006, 0, (0, 1, 0)) for a in np.linspace(0, 2 * pi, 60, endpoint=False)]), 'ink', parent)


petal_disc('Front disc', AXLE_X, RF, -.0585, .1600, .1310, 48, axles['F'], 15, .80, [radians(72 * i + 45) for i in range(5)], .0735, .0560)
petal_disc('Rear disc', -AXLE_X, RR, -.0800, .1200, .0900, 36, axles['R'], 10, .5, [radians(72 * i + 58) for i in range(5)], .0620, .0430)
CY = .0990
teeth = [((.1000 if i % 4 in (0, 1) else .0940) * cos(2 * pi * i / 164), (.1000 if i % 4 in (0, 1) else .0940) * sin(2 * pi * i / 164)) for i in range(164)]
sprk = face_frame(Vector((-AXLE_X, CY + .003, RR)), (0, 1, 0))


def toothed(bm):
    """Rear sprocket with five windows."""
    a = np.linspace(0, 2 * pi, 165)[:-1]
    out_ = [bm.verts.new(sprk @ Vector((0, *p))) for p in teeth]
    inn = [bm.verts.new(sprk @ Vector((0, .0780 * cos(t), .0780 * sin(t)))) for t in a]
    out2, inn2 = [bm.verts.new(sprk @ Vector((-.006, *p))) for p in teeth], [bm.verts.new(sprk @ Vector((-.006, .0780 * cos(t), .0780 * sin(t)))) for t in a]
    for i in range(164):
        j = (i + 1) % 164
        for q in ((out_[i], out_[j], inn[j], inn[i]), (out2[j], out2[i], inn2[i], inn2[j]), (out_[j], out_[i], out2[i], out2[j]), (inn[i], inn[j], inn2[j], inn2[i])):
            bm.faces.new(q)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)


hub_ = axis_frame(Vector((-AXLE_X, 0, RR)), (0, 1, 0), (1, 0, 0))
arms_ = [lathe([(.036, CY - .003), (.058, CY - .003), (.058, CY + .003), (.036, CY + .003), (.036, CY - .003)], 60, hub_)]
for i in range(10):
    a = 2 * pi * (i // 2) / 5 + (.30 if i % 2 else -.30) + .3
    b = 2 * pi * (i // 2) / 5 + (.52 if i % 2 else -.52) + .3
    arms_.append(bar(hub_ @ Vector((.050 * cos(a), .050 * sin(a), CY)), hub_ @ Vector((.0795 * cos(b), .0795 * sin(b), CY)), .0130, .0058, .0004, (0, 1, 0)))
mesh_object('Rear sprocket', merged(toothed, *arms_), 'zinc', axles['R'], sharp=30)
mesh_object('Sprocket hub', lathe([(.018, .056), (.066, .058), (.074, .066), (.074, .090), (.040, .0955), (.030, .100), (.018, .104)], 60, hub_), 'matte', axles['R'])
mesh_object('Sprocket bolts', merged(*[lathe([(.0085, CY), (.0085, CY + .008), (.0065, CY + .010), (0, CY + .010)], 6, hub_ @ Matrix.Translation((.050 * cos(a), .050 * sin(a), 0))) for a in np.linspace(0, 2 * pi, 5, endpoint=False) + .93]), 'steel', axles['R'])

# --- Front end: everything here turns with the bars ---
lean = sqrt(1 + RAKE ** 2)
FY = .0970
leg = lambda k, z, off=0: Vector((fork_x(z) + off, k * FY, z))
z_foot, z_low, z_col, z_yoke0, z_yoke1, z_clamp0, z_clamp1 = .3900, .5420, .5800, .7300, .7880, .9520, .9830
for sd, k in (('L', 1), ('R', -1)):
    f = axis_frame(leg(k, RF), (-RAKE, 0, 1))
    h = lambda z: (z - RF) * lean
    mesh_object('Fork slider ' + sd, rod(leg(k, .345), leg(k, .60), .0188, 40), 'chrome', steer)
    mesh_object('Fork tube ' + sd, lathe([(.0190, h(z_low) + .004), (.0190, h(z_low)), (.0262, h(z_low)), (.0272, h(z_low) + .003), (.0272, h(z_low) + .020), (.0262, h(z_col) - .012), (.0262, h(z_col) - .010), (.0268, h(z_col) - .008), (.0268, h(z_col) - .002), (.0248, h(z_col)), (.0245, h(z_col) + .006), (.0245, h(.9010)), (.0240, h(.9012)), (.0240, h(.9022)), (.0245, h(.9024)), (.0245, h(.990)), (.0225, h(.992)), (.0225, h(.9945)), (.0195, h(.9965)), (0, h(.9965))], 56, f), 'black', steer)
    mesh_object('Fork cap ' + sd, lathe([(.0120, h(.996)), (.0120, h(1.0020)), (.0105, h(1.0035)), (0, h(1.0035))], 6, f), 'alloy', steer)
    # The foot that clamps the axle.
    foot = [(5757, 2976), (5790, 2966), (5880, 2945), (5945, 2932), (5968, 2958), (6060, 3140), (6102, 3215), (6100, 3230), (6040, 3258), (6010, 3250), (5925, 3140), (5890, 3105), (5830, 2990)]
    q = [tuple(p) for p in F.s('R', -.110, foot)]
    mesh_object('Fork foot ' + sd, merged(slab(q, .1170, .040, k, .010), rod(leg(k, .4170), leg(k, .3450), .0238, 40)), 'black', steer)
    ax_ = axis_frame(Vector((AXLE_X, k * .1170, RF)), (0, k, 0))
    mesh_object('Axle end ' + sd, lathe([(.0125, -.004), (.0125, .0030), (.0110, .0048), (.0058, .0048), (.0052, .0010), (0, .0010)], 30, ax_), 'steel', steer)
    # Clamps: forged yokes grip each tube.
    for nm, z0, z1, r in (('Lower', z_yoke0, z_yoke1, .0340), ('Top', z_clamp0, z_clamp1, .0310)):
        mesh_object(f'{nm} yoke clamp {sd}', merged(lathe([(.0246, h(z0)), (r - .002, h(z0)), (r, h(z0) + .003), (r, h(z1) - .003), (r - .002, h(z1)), (.0246, h(z1))], 48, f),
                                                   rbox((.026, .030, h(z1) - h(z0)), .005, f @ Matrix.Translation((0, 0, (h(z0) + h(z1)) / 2)) @ Matrix.Translation(f.to_3x3().inverted() @ Vector((.032, k * .006, 0))), 3)), 'black', steer)
    q0, q1 = V('R', 5576, 2186, -.1235), V('R', 5653, 2382, -.1235)
    q0.y = q1.y = 0
    down = (q1 - q0).normalized()
    mt = Matrix((Vector((0, k, 0)), Vector((0, k, 0)).cross(down) * -1, down)).transposed().to_4x4()
    for nm, w, d_, y_, m_ in (('Fork reflector', .0255, .0050, .1275, 'amber'), ('Reflector seat', .0290, .0120, .1245, 'black')):
        ob = mesh_object(f'{nm} {sd}', prism(stadium(w, (q1 - q0).length + w), d_, mt, .0014), m_, steer)
        ob.data.transform(Matrix.Translation(((q0.x + q1.x) / 2, k * y_, (q0.z + q1.z) / 2)))
    # Mudguard arm, standing clear of the tyre.
    arm = [sym(k, X, Y, y) for X, Y, y in ((5800, 2385, .0790), (5828, 2440, .0830), (5880, 2545, .0930), (5930, 2640, .1030), (5975, 2735, .1080), (6020, 2830, .1080), (6058, 2905, .1070))]
    mesh_object('Mudguard arm ' + sd, merged(sweep(smooth_path(arm, 5), superellipse(.0160, .0065, 5, 20), (0, 1, 0)), *[rod(sym(k, X, Y, y - .008), sym(k, X, Y, y + .0055), .0170, 30) for X, Y, y in ((5815, 2415, .082), (5965, 2700, .1075), (6052, 2893, .1070))]), 'black', steer)
    studs('Mudguard arm bolts ' + sd, [(sym(k, X, Y, y + .0060), .0072) for X, Y, y in ((5815, 2415, .082), (5965, 2700, .1075), (6052, 2893, .1070))], k, parent=steer)
    mesh_object('Mudguard arm lug ' + sd, bar(sym(k, 5968, 2705, .098), leg(k, .4600, .018), .026, .012, .004, (0, 1, 0)), 'black', steer)
mesh_object('Front spindle', rod((AXLE_X, -.112, RF), (AXLE_X, .112, RF), .0095), 'steel', steer)
mesh_object('Wheel spacers', merged(*[lathe([(.0170, 0), (.0170, .026), (0, .026)], 28, axis_frame(Vector((AXLE_X, k * .0500, RF)), (0, k, 0))) for k in (1, -1)]), 'alloy', steer)
tilt = Matrix.Rotation(-atan(RAKE), 4, 'Y')
top, low = Vector((fork_x(.968), 0, .968)), Vector((fork_x(.758), 0, .758))
mesh_object('Top yoke', merged(rbox((.060, .190, .024), .008, Matrix.Translation(top + Vector((-.010, 0, 0))) @ tilt, 4), rbox((.070, .110, .022), .010, Matrix.Translation(top + Vector((-.034, 0, -.010))) @ tilt, 4)), 'black', steer)
mesh_object('Lower yoke', merged(rbox((.062, .190, .046), .010, Matrix.Translation(low + Vector((-.006, 0, 0))) @ tilt, 4), rbox((.080, .090, .038), .012, Matrix.Translation(low + Vector((-.034, 0, -.010))) @ tilt, 4)), 'black', steer)
mesh_object('Steering stem', rod(low + Vector((-.0510, 0, -.020)), top + Vector((-.0510, 0, .002)), .0150), 'black', steer)
sn = top + Vector((-.0510 - .002, 0, .004))
mesh_object('Stem nut', merged(lathe([(.0170, -.004), (.0170, .010), (.0150, .013), (0, .013)], 6, axis_frame(sn, (-RAKE, 0, 1))), lathe([(.0215, -.006), (.0215, -.002), (0, -.002)], 32, axis_frame(sn, (-RAKE, 0, 1)))), 'alloy', steer)
key = V('B', 4092, 1392, .012 * -1) if 0 else Vector((fork_x(.985) - .010, -.012, .985))
mesh_object('Ignition lock', lathe([(.0195, -.030), (.0195, .010), (.0175, .013), (.0155, .0125), (0, .0125)], 40, axis_frame(key, (-RAKE - .5, 0, 1))), 'black', steer)
mesh_object('Key slot', rbox((.011, .0030, .0010), .0003, axis_frame(key, (-RAKE - .5, 0, 1)) @ Matrix.Translation((0, 0, .0128))), 'steel', steer)

# Front brake.
cal = lambda pts, face, depth, bev=.004: cut('R', pts, face, depth, -1, bev)
mesh_object('Front caliper', merged(cal([(5570, 3060), (5575, 2990), (5600, 2950), (5640, 2930), (5700, 2960), (5735, 3010), (5725, 3080), (5690, 3140), (5640, 3160), (5590, 3150)], .1090, .034, .008), cal([(5570, 3060), (5600, 2950), (5700, 2960), (5735, 3010), (5690, 3140), (5600, 3150)], .0450, .010),
                                    rbox((.018, .062, .070), .005, Matrix.Translation(V('R', 5566, 3050, -.074)) @ Matrix.Rotation(.12, 4, 'Y'), 3), cal([(5635, 2900), (5650, 2880), (5700, 2885), (5745, 2905), (5760, 2960), (5700, 2960), (5640, 2935)], .0940, .012)), 'matte', steer)
mesh_object('Caliper bracket', merged(cal([(5720, 2905), (5745, 2895), (5770, 2905), (5900, 2985), (5900, 3100), (5870, 3110), (5790, 3075), (5770, 3050), (5745, 2985), (5725, 2935)], .0860, .010), cal([(5750, 2860), (5800, 2820), (5840, 2850), (5830, 2920), (5760, 2905)], .0900, .006)), 'black', steer)
studs('Caliper bolts', [(V('R', X, Y, -.0865), .0085) for X, Y in ((5743, 2915), (5800, 3057))], -1, 'black', steer)
cw = side_frame(V('R', 5672, 3052, -.13), -1) @ Matrix.Rotation(radians(78), 4, 'Z')
conform(word('Caliper name', 'BYBRE', .049, .0095, cw, 'white', .0003, 1.0), bpy.data.objects['Front caliper'], (0, -1, 0), .0004)
for ob in (bpy.data.objects['Caliper name'],):
    ob.parent = steer
    ob.matrix_parent_inverse = steer.matrix_world.inverted()
hose = [V('R', X, Y, y) for X, Y, y in ((5600, 2990, -.092), (5570, 2920, -.098), (5555, 2850, -.104), (5540, 2700, -.108), (5530, 2550, -.110), (5525, 2450, -.110), (5480, 2310, -.108), (5420, 2210, -.104), (5340, 2135, -.092), (5290, 2150, -.070), (5290, 2090, -.066), (5330, 2000, -.050))]
mesh_object('Front brake hose', tube(hose, .0042, 6, n=10), 'rubber', steer)
wire = [V('R', X, Y, y) for X, Y, y in ((5880, 3150, -.078), (5760, 3158, -.084), (5650, 3140, -.112), (5575, 3060, -.116), (5552, 2960, -.114), (5545, 2850, -.112), (5520, 2600, -.116), (5512, 2450, -.117), (5465, 2310, -.114), (5405, 2215, -.110), (5330, 2140, -.098))]
mesh_object('Wheel sensor wire', tube(wire, .0024, 6, n=8), 'rubber', steer)
mesh_object('Hose clips', merged(*[rbox((.016, .014, .012), .002, Matrix.Translation(V('R', *q)), 2) for q in ((5520, 2445, -.113), (5555, 2895, -.108))]), 'rubber', steer)

# Mudguard: painted, with a black flap behind.
skirt = lambda a: float(np.interp(a, [73, 78, 86, 96, 110, 126, 140, 150, 160, 169], [.12, .55, .88, 1.0, 1.02, 1.02, 1.05, 1.02, .75, .10]))
g_c = (AXLE_X, RF)
guard('Front mudguard', g_c, .3425, 74, 169, .0660, .0470, steer, 'paint', (6, 0), skirt, 2.9)
guard('Front mudguard flap', g_c, .3415, 158, 184, .0650, .0560, steer, 'matte', (0, 2), lambda a: float(np.interp(a, [158, 169, 175, 180, 184], [.55, .72, .95, .92, .78])), 3.0)
mesh_object('Mudguard buttons', merged(*[lathe([(.0110, -.006), (.0110, .0020), (.0090, .0034), (0, .0034)], 26, axis_frame(sym(k, X, Y, .0660), (0, k, 0))) for k in (1, -1) for X, Y in ((5427, 2670),)]), 'black', steer)
studs('Mudguard bolts', [(sym(k, 5427, 2670, .0695), .0062) for k in (1,)], 1, parent=steer)
studs('Mudguard bolts right', [(sym(-1, 5427, 2670, .0695), .0062)], -1, parent=steer)

# --- Handlebar and controls ---
bars = [(.2520, 0, 1.0500), (.2520, -.060, 1.0500), (.2515, -.085, 1.0510), (.2490, -.105, 1.0560), (.2440, -.128, 1.0690), (.2400, -.145, 1.0760), (.2330, -.170, 1.0795), (.2140, -.240, 1.0800), (.1720, -.392, 1.0795)]
half = smooth_path(bars, 5)
full = [Vector((p.x, -p.y, p.z)) for p in half[:0:-1]] + half
mesh_object('Handlebar', sweep(full, superellipse(1, 1, 2, 20), (0, 0, 1), scale=[(max(.0111, .0141 - .06 * max(0, abs(p.y) - .100)),) * 2 for p in full]), 'black', steer)
for sd, k in (('L', 1), ('R', -1)):
    # Riser: a flat forged arm from the top yoke back to the bar.
    ris = [(5168, 1455), (5150, 1405), (5085, 1370), (4950, 1325), (4915, 1300), (4880, 1290), (4850, 1308), (4848, 1345), (4880, 1385), (5000, 1455), (5110, 1525), (5160, 1540), (5185, 1510)]
    q = [tuple(p) for p in F.s('R', -.055, ris)]
    mesh_object('Bar riser ' + sd, merged(slab(q, .0620, .020, k, .003), rbox((.040, .024, .044), .008, Matrix.Translation((.2520, k * .0520, 1.0500)) @ Matrix.Rotation(-.5, 4, 'Y'), 3)), 'black', steer)
    studs('Riser bolts ' + sd, [], k) if 0 else None
    mesh_object('Riser cap bolts ' + sd, merged(*[lathe(BOLT(.0066), 20, axis_frame(Vector((.2520, k * .0520, 1.0500)) + Vector((dx, 0, .0205 + dz)), (-.48, 0, .88))) for dx, dz in ((-.021, -.008), (.002, .004))]), 'steel', steer)
    mir = lambda v: Vector((v[0], -k * v[1], v[2]))
    g0, g1 = mir((.2030, -.2790, 1.0798)), mir((.1715, -.3935, 1.0795))
    d_ = grip(sd, k, g0, g1, .0230)
    sw = mir((.2155, -.2370, 1.0800))
    gf = axis_frame(sw, d_)
    mesh_object('Switch block ' + sd, merged(rbox((.048, .064, .046), .014, gf @ Matrix.Translation((0, -.004, .008)), 4), lathe([(.0165, .026), (.0235, .028), (.0240, .038), (.0205, .042)], 32, gf), rbox((.036, .040, .036), .008, gf @ Matrix.Translation((.004, -.022, -.002)), 3)), 'matte', steer)
    mesh_object('Switch buttons ' + sd, merged(*[rbox((.005, .0105, .0095), .0018, Matrix.Translation(sw + Vector((-.0345, k * a, b)))) for a, b in (((.006, .016), (-.006, .016), (.000, .006), (.002, -.012), (-.010, -.012)) if k > 0 else ((-.012, .004), (.000, -.016)))]), 'rubber', steer)
    lv = [mir(v) for v in ((.2700, -.1930, 1.0620), (.2860, -.2130, 1.0570), (.2960, -.2450, 1.0535), (.2985, -.2700, 1.0545), (.2935, -.3000, 1.0560), (.2885, -.3350, 1.0520), (.2830, -.3720, 1.0465))]
    sm = smooth_path(lv, 6)
    mesh_object('Lever ' + sd, sweep(sm, superellipse(1, 1, 2.6, 14), (0, 0, 1), scale=[(.0085 - .0040 * min(1, i_ / len(sm) * 1.8), .0052 - .0008 * i_ / len(sm)) for i_ in range(len(sm))]), 'black', steer)
    mesh_object('Lever ball ' + sd, lathe([(0, -.0080), (.0054, -.0060), (.0078, 0), (.0054, .0060), (0, .0080)], 20, axis_frame(lv[-1] + Vector((-.001, k * .006, -.0005)), (0, 1, 0))), 'black', steer)
    pv = mir((.2620, -.1930, 1.0640))
    mesh_object('Lever perch ' + sd, merged(rbox((.040, .040, .022), .006, Matrix.Translation(pv), 3), rod(mir((.2380, -.158, 1.0795)), mir((.2290, -.194, 1.0800)), .0185, 28), bar(mir((.2340, -.180, 1.0780)), pv, .030, .022, .005)), 'black', steer)
    mesh_object('Lever pivot ' + sd, lathe(BOLT(.0070, .013), 20, axis_frame(pv + Vector((.006, k * .008, 0)), (0, 0, 1))), 'steel', steer)
    # Mirrors.
    st = [Vector((x, k * y, z)) for x, y, z in ((.2390, .1745, 1.098), (.2390, .1745, 1.140), (.2385, .1755, 1.154), (.2350, .1840, 1.166), (.2230, .2200, 1.182), (.2080, .2650, 1.2030), (.1960, .3000, 1.2190))]
    mesh_object('Mirror stalk ' + sd, tube(st, .0062, 6, n=16), 'black', steer)
    mesh_object('Mirror foot ' + sd, lathe([(0, -.014), (.0125, -.012), (.0130, .012), (.0110, .030), (.0090, .034), (0, .034)], 24, axis_frame(Vector((.2390, k * .1745, 1.0980)), (0, 0, 1))), 'black', steer)
    shift_ = Vector(((.0120 if k < 0 else -.0270), 0, (-.004 if k < 0 else .004)))
    st = [p + shift_ * max(0, (p.z - 1.166) / .053) for p in st]
    mc = Vector((.1820, k * .3385, 1.2395)) + shift_
    nf = axis_frame(mc, Vector((-1, -k * .10, .02)))
    mesh_object('Mirror shell ' + sd, lathe([(.0490, .0065), (.0520, .0050), (.0525, .0000), (.0505, -.0100), (.0430, -.0220), (.0290, -.0300), (.0270, -.0290), (.0250, -.0300), (0, -.0305)], 60, nf), 'black', steer)
    mesh_object('Mirror glass ' + sd, lathe([(.0492, .0060), (0, .0060)], 60, nf), 'mirror', steer)
    mesh_object('Mirror joint ' + sd, rod(st[-1] - (st[-1] - st[-2]).normalized() * .004, st[-1] + (st[-1] - st[-2]).normalized() * .016, .0095, 22), 'black', steer)
rs = Vector((.2790, -.1640, 1.0880))
mesh_object('Brake reservoir', merged(fin(-.0225, .0225, 0, .0310, .0340, .010), fin(-.0240, .0240, .0195, .0325, .0070, .010), fin(-.0200, .0200, .0240, .0285, .0020, .009), fin(-.0190, .0190, -.0190, .0280, .0050, .010)), 'black', steer)
bpy.data.objects['Brake reservoir'].data.transform(Matrix.Translation(rs))
mesh_object('Clutch perch cover', merged(rbox((.034, .072, .030), .010, Matrix.Translation((.2700, .2030, 1.0600)) @ Matrix.Rotation(.10, 4, 'X'), 4), rod((.2760, .160, 1.0560), (.2740, .180, 1.0580), .0090, 20)), 'black', steer)
mesh_object('Stop switch', rbox((.010, .010, .022), .003, Matrix.Translation((.1815, -.2350, 1.0860)), 2), 'red', steer)
for nm, pts, r in (('Brake line', [(.275, -.142, 1.066), (.310, -.115, 1.045), (.360, -.085, 1.015), (.405, -.066, .975), (.412, -.058, .930), (.402, -.050, .880)], .0045),
                   ('Clutch cable', [(.276, .165, 1.056), (.325, .125, 1.040), (.385, .085, 1.010), (.414, .064, .970), (.408, .056, .900)], .0050),
                   ('Throttle cable 1', [(.215, -.228, 1.100), (.218, -.222, 1.125), (.239, -.215, 1.146), (.278, -.200, 1.151), (.337, -.170, 1.142), (.396, -.132, 1.121), (.426, -.104, 1.088), (.434, -.084, 1.050), (.426, -.066, .995), (.412, -.054, .930), (.405, -.046, .880)], .0042),
                   ('Throttle cable 2', [(.232, -.214, 1.100), (.238, -.208, 1.120), (.262, -.198, 1.133), (.320, -.168, 1.128), (.380, -.128, 1.108), (.414, -.098, 1.076), (.424, -.078, 1.040), (.416, -.058, .985), (.404, -.046, .930), (.398, -.038, .880)], .0042),
                   ('Switch wiring', [(.240, .165, 1.078), (.258, .110, 1.050), (.300, .080, 1.030), (.380, .064, .990), (.415, .055, .930)], .0045)):
    mesh_object(nm, tube(pts, r, 8, n=10), 'rubber', steer)

# --- Headlamp, dial, indicators, front plate ---
lc = Vector((.5370, 0, .8880))
f = axis_frame(lc, (1, 0, 0))
mesh_object('Headlamp shell', lathe([(0, -.128), (.030, -.127), (.054, -.120), (.068, -.106), (.0780, -.080), (.0835, -.050), (.0850, -.030), (.0850, -.016)], 112, f), 'black', steer)
mesh_object('Headlamp ring', lathe([(.0840, -.0190), (.0868, -.0180), (.0872, -.0060), (.0860, .0020), (.0820, .0056), (.0770, .0044), (.0740, -.0010), (.0735, -.0060)], 128, f), 'chrome', steer)
mesh_object('Headlamp lens', lathe([(.0742, -.0010), (.0700, .0030), (.0560, .0075), (.0380, .0105), (.0190, .0118), (0, .0122)], 96, f), 'lens', steer)
mesh_object('Headlamp bowl', lathe([(.0738, -.0060), (.0690, -.0160), (.0480, -.024), (0, -.026)], 80, f), 'reflector', steer)
lay = f @ Matrix.Translation((0, 0, -.004))
mesh_object('Headlamp bezel', lathe([(.0738, -.0010), (.0665, -.0010), (.0665, -.0060), (.0738, -.0060)], 90, f), 'panel', steer)
mesh_object('Headlamp bar', merged(rbox((.128, .0230, .010), .009, lay @ Matrix.Translation((0, .001, -.003)), 4)), 'lampglass', steer)
mesh_object('Headlamp cells', merged(*[rbox((.044, .017, .012), .006, lay @ Matrix.Translation((s_ * .026, .035, -.006)), 3) for s_ in (1, -1)], *[rbox((.017, .030, .012), .005, lay @ Matrix.Translation((s_ * .0195, -.034, -.006)), 3) for s_ in (-1, 0, 1)]), 'lampglass', steer)
mesh_object('Headlamp cell frames', merged(rbox((.130, .0045, .008), .001, lay @ Matrix.Translation((0, .0185, -.003))), rbox((.066, .042, .004), .002, lay @ Matrix.Translation((0, -.034, -.012))), rbox((.118, .003, .008), .001, lay @ Matrix.Translation((0, -.0150, -.003)))), 'panel', steer)
word('Headlamp name', 'HARLEY-DAVIDSON', .072, .0052, lay @ Matrix.Translation((0, .001, .0024)), 'satin', .0004, 1.0).parent = steer
bpy.data.objects['Headlamp name'].matrix_parent_inverse = steer.matrix_world.inverted()
load_part('Headlamp cowl', ['matte'], steer, keep=2)
mesh_object('Lamp brackets', merged(*[rbox((.060, .010, .050), .004, Matrix.Translation((.470, k * .070, .860)), 3) for k in (1, -1)], rbox((.070, .150, .012), .004, Matrix.Translation((.500, 0, .806)), 3)), 'black', steer)
nd = Vector((-.733, 0, .680)).normalized()
face = Vector((.4510, .0025, 1.0600))
f = axis_frame(face, nd)
mesh_object('Dial case', lathe([(0, -.0680), (.0440, -.0670), (.0530, -.0600), (.0565, -.0300), (.0572, -.0290), (.0572, -.0280), (.0580, -.0270), (.0600, -.0040)], 80, f), 'black', steer)
shield_ = [(-.0585, .012), (-.0585, -.030), (-.0560, -.044), (-.0470, -.0600), (-.0400, -.0645), (.0400, -.0645), (.0470, -.0600), (.0560, -.044), (.0585, -.030), (.0585, .012), (.040, .030), (-.040, .030)]
tf = Matrix((Vector((0, -1, 0)), nd.cross(Vector((0, -1, 0))), nd)).transposed().to_4x4()
tf.translation = face
flat = lambda dz: Matrix((nd * -1, tf.to_3x3().col[0], tf.to_3x3().col[1])).transposed().to_4x4()
bk = flat(0)
bk.translation = face - nd * .0670
mesh_object('Dial back', prism(shield_, .050, bk, .006), 'black', steer)
bk = flat(0)
bk.translation = face - nd * .0695
mesh_object('Dial back rib', prism([(-.026, -.022), (.026, -.022), (.016, -.0600), (-.016, -.0600)], .006, bk, .002), 'black', steer)
mesh_object('Dial back screws', merged(*[lathe([(.0070, .004), (.0070, -.0005), (.0060, -.0015), (.0035, -.0015), (.0030, .001), (0, .001)], 6, axis_frame(tf @ Vector((sx, -.044, -.0670)), nd)) for sx in (-.0385, .0385)]), 'matte', steer)
mesh_object('Dial ring', lathe([(.0600, -.0045), (.0606, -.0010), (.0590, .0020), (.0560, .0024), (.0545, .0006), (.0540, -.0020)], 90, f), 'chrome', steer)
mesh_object('Dial glass', lathe([(.0545, -.0006), (0, -.0006)], 80, f), 'panel', steer)
tf = Matrix((Vector((0, -1, 0)), nd.cross(Vector((0, -1, 0))), nd)).transposed().to_4x4()
tf.translation = face
mesh_object('Dial window', rbox((.054, .062, .0008), .0003, tf @ Matrix.Translation((0, -.004, .0002))), 'screen', steer)
mesh_object('Dial arcs', merged(*[sweep([tf @ Vector((.0460 * cos(a), .0460 * sin(a), .0002)) for a in np.linspace(a0, a1, 24)], superellipse(.0008, .0003, 4, 8), nd) for a0, a1 in ((radians(105), radians(195)), (radians(-15), radians(75)))]), 'white', steer)
for body, dx, dy, size in (('0', 0, .004, .022), ('km/h', 0, -.012, .0065)):
    text_object('Dial ' + body, body, size, tf @ Matrix.Translation((dx, dy, .0008)), 'ink', .0002, steer)
mesh_object('Dial stay', merged(rbox((.050, .070, .010), .003, Matrix.Translation((.470, 0, 1.012)) @ Matrix.Rotation(-.3, 4, 'Y'), 2), bar((.470, 0, 1.012), (.430, 0, .985), .060, .012, .003)), 'black', steer)
for sd, k in (('L', 1), ('R', -1)):
    c = Vector((.5170, k * .2020, .8050))
    f = axis_frame(c, (1, 0, 0))
    mesh_object('Front indicator housing ' + sd, lathe([(0, -.0560), (.0100, -.0550), (.0165, -.0500), (.0220, -.0340), (.0265, -.0120), (.0282, .0040), (.0276, .0055), (.0262, .0045)], 48, f), 'black', steer)
    mesh_object('Front indicator lens ' + sd, lathe([(.0274, .0040), (.0268, .0095), (.0230, .0128), (.0140, .0146), (0, .0150)], 48, f), 'clear', steer)
    mesh_object('Front indicator core ' + sd, lathe([(.0120, .0148), (.0120, .0156), (0, .0156)], 32, f), 'panel', steer)
    mesh_object('Indicator stem ' + sd, merged(rod((.4950, k * .1880, .8130), (.4950, k * .1080, .8130), .0072, 20), *[lathe([(.0072, -.0016), (.0112, 0), (.0072, .0016)], 24, axis_frame(Vector((.4950, k * (.146 + .0062 * i), .8130)), (0, 1, 0))) for i in range(5)], rbox((.040, .040, .026), .006, Matrix.Translation((.490, k * .1150, .8080)), 3)), 'black', steer)
a, b = V('R', 5640, 1935, -.147), V('R', 5712, 2003, -.147)
a.y = b.y = 0
up_ = (a - b).normalized()
nr = Vector((-up_.z, 0, up_.x)) * (1 if -up_.z > 0 else -1)


# The big X of the badge, as one outline.
EX = [(-1.75, -1.15), (-.75, -1.15), (-.0264, -.484), (.35, -1.15), (1.25, -1.15), (.566, .061), (1.75, 1.15), (.75, 1.15), (.2239, .666), (-.05, 1.15), (-.95, 1.15), (-.3685, .121)]


def show_plate(name, centre, up_, nr, wide, tall, parent, cap_, screws=()):
    """The maker's display plate: black, with white and orange lettering."""
    across = up_.cross(nr)
    fr = Matrix((across, up_, nr)).transposed().to_4x4()
    fr.translation = centre
    mesh_object(name, rbox((wide, tall, .0030), .0012, fr), 'plate', parent)
    w0, rows_, (xx, xy, xh), (nx, ny, nw, nh), left = cap_
    for body, wd, dy in zip(('HARLEY-', 'DAVIDSON'), w0, rows_):
        o = word(name + ' ' + body, body, wd, xh * .34, fr @ Matrix.Translation((left - wd / 2, dy, .0016)), 'white', .0005, 1.0, 'italic')
        o.parent, o.matrix_parent_inverse = parent, parent.matrix_world.inverted() if parent else Matrix()
    s_ = xh / 2.25
    x_ = fr @ Matrix.Translation((xx, xy, .0016))
    strokes = [bar(x_ @ Vector((s_ * p[0], s_ * p[1], 0)), x_ @ Vector((s_ * q[0], s_ * q[1], 0)), .0018, .0008, 0, nr) for p, q in zip(EX, EX[1:] + EX[:1])]
    mesh_object(name + ' X', merged(*strokes), 'orange', parent)
    o = word(name + ' 440', '440', nw, nh, fr @ Matrix.Translation((nx, ny, .0016)), 'orange', .0005, 1.0, 'italic')
    o.parent, o.matrix_parent_inverse = parent, parent.matrix_world.inverted() if parent else Matrix()
    if screws:
        mesh_object(name + ' screws', merged(*[lathe([(.0072, .0010), (.0072, .0026), (.0050, .0042), (0, .0046)], 24, fr @ Matrix.Translation((sx, sy, 0))) for sx, sy in screws]), 'steel', parent)
    return fr


show_plate('Plate front', (a + b) / 2, up_, nr, .2790, (a - b).length + .006, steer, ((.0860, .0990), (.0125, .0030), (.0480, .0080, .0215), (.0400, -.0120, .0450, .0074), .0270))
mesh_object('Plate front stay', merged(rbox((.050, .060, .004), .001, Matrix.Translation((.5480, 0, .7830)) @ Matrix.Rotation(.2, 4, 'Y'), 1), bar((.5300, 0, .7800), (.4800, 0, .7700), .050, .010, .002)), 'black', steer)

# --- Tank, badge, seat, side covers ---
tank = load_part('Tank', ['paint', 'skin', 'line'], keep=1.2)
from mathutils.bvhtree import BVHTree as _B


def comb(name, region, target, k, mat, size, fade, y_):
    """A fine honeycomb print inside a traced region, fading out towards the back."""
    x0, z0 = region.pts_lo
    shapes, w = [], size * .070


def hexes(name, inside, x0, x1, z0, z1, target, k, mat, size, start):
    """Outlined honeycomb cells laid on a side panel, thinning out towards the back."""
    shapes = []
    n = 0
    for i in range(int((x1 - x0) / (size * 1.5)) + 1):
        for j in range(int((z1 - z0) / (size * 1.732 * .72)) + 1):
            cx, cz = x0 + i * size * 1.5, z0 + (j + (i % 2) / 2) * size * 1.732 * .72
            grow = min(1, max(0, (cx - start[0]) / (start[1] - start[0])))
            if grow <= .02:
                continue
            ring = [(cx + size * .93 * cos(a), cz + size * .93 * .72 * sin(a)) for a in np.radians(range(0, 360, 60))]
            if not all(inside(px, pz) for px, pz in ring):
                continue
            q = 1 - (.03 + .17 * grow)
            hole = [(cx + (px - cx) * q, cz + (pz - cz) * q) for px, pz in ring]
            shapes.append([ring, hole])
            shapes.append([[(cx - size * .50, cz - size * .07), (cx + size * .50, cz - size * .07), (cx + size * .50, cz + size * .07), (cx - size * .50, cz + size * .07)]])
    return lettering(name, shapes, k, mat, target, .0003, .0002, .02)


def poly_in(pts):
    p = np.array(pts)

    def ok(x, z):
        c = False
        for i in range(len(p)):
            a, b = p[i], p[i - 1]
            if (a[1] > z) != (b[1] > z) and x < (b[0] - a[0]) * (z - a[1]) / (b[1] - a[1]) + a[0]:
                c = not c
        return c
    return ok


T_IN = [(3772, 1905), (3800, 1853), (3842, 1784), (3860, 1770), (3905, 1743), (4000, 1707), (4100, 1679), (4200, 1656), (4300, 1632), (4400, 1613), (4500, 1601), (4600, 1597), (4665, 1605), (4705, 1625), (4724, 1655), (4720, 1690), (4698, 1735), (4655, 1795), (4605, 1845), (4560, 1880), (4520, 1898), (4480, 1906), (4400, 1905), (4100, 1898), (3900, 1902)]
S_IN = [(3349, 2272), (3362, 2246), (3396, 2215), (3424, 2206), (3460, 2206), (3700, 2222), (4090, 2255), (4118, 2263), (4125, 2276), (4112, 2300), (4030, 2388), (3930, 2486), (3908, 2496), (3750, 2492), (3600, 2482), (3574, 2474), (3548, 2456), (3448, 2372), (3356, 2288)]
B_PTS = [(4108, 1793), (4116, 1770), (4135, 1725), (4150, 1706), (4175, 1699), (4522, 1697), (4545, 1712), (4612, 1707), (4622, 1720), (4588, 1752), (4582, 1800), (4568, 1824), (4442, 1820), (4430, 1799), (4114, 1799)]
tp, bp_ = F.s('R', -.178, T_IN), F.s('R', -.178, B_PTS)
inT, inS = poly_in(tp), poly_in(F.s('R', -.168, S_IN))
m0 = V('R', 4365, 1760, -.183).x
inB = {k: poly_in([((x if k < 0 else 2 * m0 - x), z) for x, z in bp_]) for k in (1, -1)}
for sd, k in (('L', 1), ('R', -1)):
    hexes('Tank honeycomb ' + sd, lambda x, z: inT(x, z) and not inB[k](x, z), -.17, .24, .80, .97, tank, k, 'comb', .0062, (-.13, .10))
    # The plate is the same way round to a reader on either side.
    mid = V('R', 4365, 1760, -.183)
    rx = lambda dx: mid.x + (dx if k < 0 else -dx)
    here = [(rx(x - mid.x), z) for x, z in bp_]
    ob = lettering('Tank badge ' + sd, [[here]], k, 'badge', tank, .0006, .0038, .004)
    up_t = lambda dx, z: side_frame(Vector((rx(dx), k * .21, z)), k)
    for body, X, Y, w_, h_ in (('HARLEY-', 4322, 1729, 283, 23), ('DAVIDSON', 4297, 1763, 325, 23)):
        p0 = V('R', X, Y, -.183)
        conform(word(f'Tank name {body} {sd}', body, w_ / 2440, h_ / 2440, up_t(p0.x - mid.x, p0.z), 'ink', .0003, 1.0, 'italic'), tank, (0, k, 0), .0052)
    c_ = V('R', 4545, 1744, -.183)
    s_ = .0142
    shp = lambda ring: [(rx(c_.x - mid.x + s_ * a), c_.z + s_ * b) for a, b in ring]
    lettering('Tank badge X ' + sd, [[shp(EX), shp(inset(EX, .16))]], k, 'orange', tank, .0050, .0003, .003)
    p0 = V('R', 4512, 1806, -.183)
    conform(word(f'Tank badge 440 {sd}', '440', .044, .0080, up_t(p0.x - mid.x, p0.z), 'orange', .0003, 1.0, 'italic'), tank, (0, k, 0), .0052)
cp = Vector((.168, 0, 0))
tr = _B.FromPolygons([v.co for v in tank.data.vertices], [list(p.vertices) for p in tank.data.polygons])
hit, nn, _, _ = tr.ray_cast(Vector((cp.x, 0, 1.3)), Vector((0, 0, -1)))
f = axis_frame(hit - Vector((0, 0, .0045)), Vector((nn.x, 0, nn.z)))
mesh_object('Fuel cap ring', lathe([(.0500, -.004), (.0490, .0030), (.0455, .0048), (.0400, .0050), (.0385, .0036)], 72, f), 'chrome')
mesh_object('Fuel cap', lathe([(.0388, .0030), (.0380, .0060), (.0350, .0080), (.0230, .0086), (.0220, .0078), (0, .0078)], 64, f), 'black')
mesh_object('Fuel cap lock', merged(rbox((.034, .012, .0030), .002, f @ Matrix.Translation((0, 0, .0088)), 2)), 'steel')
load_part('Seat', ['seat'], keep=1.6)
for sd, k in (('L', 1), ('R', -1)):
    sc_ = load_part('Side cover ' + sd, ['cover', 'skin', 'line'], keep=1.8)
    hexes('Cover honeycomb ' + sd, inS, -.32, .06, .57, .72, sc_, k, 'comb', .0062, (-.30, -.02))
    lk = sym(k, 3727, 2637, .163)
    mesh_object('Cover lock ' + sd, merged(lathe([(.0180, -.040), (.0180, .001), (.0160, .003), (.0135, .001), (.0130, .0025), (0, .0025)], 40, axis_frame(Vector((lk.x, k * .1560, lk.z)), (0, k, 0)))), 'steel')
    mesh_object('Cover lock slot ' + sd, rbox((.0030, .001, .009), .0004, Matrix.Translation((lk.x, k * .1588, lk.z))), 'ink')
    mesh_object('Cover lock bezel ' + sd, lathe([(.0180, -.004), (.0225, -.003), (.0235, 0), (.0215, .0012), (.0182, .0012)], 40, axis_frame(Vector((lk.x, k * .1555, lk.z)), (0, k, 0))), 'black')

# --- Tail: painted mudguard, lamp, hanger and plate ---
load_part('Rear mudguard', ['paint'], keep=1.3)
tc = Vector((-.9800, 0, .8200))
pill = lambda w, h: [tuple(p) for p in stadium(h, w)]
tail_f = lambda x: Matrix((Vector((-1, 0, 0)), Vector((0, 0, 1)), Vector((0, 1, 0)))).transposed().to_4x4()


def pod(name, levels, mat, z0=.8200):
    """A pill-shaped body swept backwards through (x, width, height, z shift) levels."""
    def build(bm):
        rows = [[bm.verts.new((x, a, z0 + dz + c)) for c, a in stadium(h, w, n=16)] for x, w, h, dz in levels]
        n = len(rows[0])
        for a, b in zip(rows, rows[1:]):
            for i in range(n):
                bm.faces.new((a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]))
        bm.faces.new(rows[0])
        bm.faces.new(rows[-1][::-1])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return mesh_object(name, build, mat, sharp=50)


pod('Tail lamp body', [(-.9030, .060, .034, -.004), (-.9080, .092, .046, -.002), (-.9200, .114, .056, 0), (-.9400, .126, .0610, 0), (-.9640, .1300, .0625, 0)], 'black')
pod('Tail lamp', [(-.9640, .1300, .0625, 0), (-.9720, .1290, .0615, 0), (-.9775, .1240, .0570, 0), (-.9800, .1120, .0460, 0)], 'tail')
pod('Tail lamp core', [(-.9795, .0960, .0300, 0), (-.9806, .0940, .0280, 0)], 'red')
neck = [(1874, 2028), (1900, 2100), (1935, 2125), (1985, 2110), (2035, 2065), (2044, 2010), (2015, 1992), (1960, 1990)]
mesh_object('Tail lamp neck', merged(slab(F.s('R', 0, neck), .0430, .0860, 1, .008)), 'paint')
fl = [(1835, 2178), (1900, 2215), (1955, 2225), (1998, 2243), (1960, 2262), (1905, 2290), (1880, 2320), (1700, 2555), (1610, 2635), (1570, 2680), (1535, 2760), (1520, 2795), (1468, 2795), (1478, 2755), (1545, 2620), (1610, 2520), (1640, 2440), (1600, 2400), (1572, 2390), (1572, 2325), (1600, 2300), (1620, 2222), (1790, 2192)]
q = F.s('R', 0, fl)


def hanger(bm):
    """The plate hanger: narrower towards its tip."""
    tmp = slab(q, 1.0, 2.0, 1, .0)
    tmp(bm)
    for v in bm.verts:
        half = float(np.interp(v.co.z, [.47, .60, .66, .72, .80], [.046, .052, .078, .088, .092]))
        v.co.y = half if v.co.y > 0 else -half
    bmesh.ops.bevel(bm, geom=[e for e in bm.edges if (e.verts[0].co.y > 0) == (e.verts[1].co.y > 0)], offset=.016, segments=5, profile=.5, affect='EDGES', clamp_overlap=True)


mesh_object('Plate hanger', hanger, 'matte')
q_ = F.s('R', 0, [(1845, 2182), (1905, 2212), (1860, 2300), (1640, 2355), (1560, 2370), (1576, 2318), (1650, 2300), (1790, 2215)])
mesh_object('Hanger spine', slab(q_, .0300, .0600, 1, .006), 'matte')
rfl = V('R', 1561, 2355, 0)
pod('Rear reflector', [(rfl.x + .010, .110, .0270, 0), (rfl.x, .1070, .0240, 0), (rfl.x - .0012, .1040, .0210, 0)], 'tail', rfl.z)
pod('Reflector holder', [(rfl.x + .050, .118, .0340, 0), (rfl.x + .006, .1200, .0360, 0), (rfl.x + .003, .1160, .0320, 0)], 'matte', rfl.z)
for sd, k in (('L', 1), ('R', -1)):
    c = Vector((-1.0270, k * .1510, .6860))
    f = axis_frame(c, (-1, 0, 0))
    mesh_object('Rear indicator housing ' + sd, lathe([(0, -.0560), (.0100, -.0550), (.0165, -.0500), (.0220, -.0340), (.0265, -.0120), (.0282, .0040), (.0276, .0055), (.0262, .0045)], 48, f), 'black')
    mesh_object('Rear indicator lens ' + sd, lathe([(.0274, .0040), (.0268, .0095), (.0230, .0128), (.0140, .0146), (0, .0150)], 48, f), 'clear')
    mesh_object('Rear indicator core ' + sd, lathe([(.0120, .0148), (.0120, .0156), (0, .0156)], 32, f), 'panel')
    mesh_object('Rear indicator stem ' + sd, merged(rod((-1.004, k * .1360, .6950), (-1.004, k * .0600, .6950), .0072, 20), *[lathe([(.0072, -.0016), (.0112, 0), (.0072, .0016)], 24, axis_frame(Vector((-1.004, k * (.104 + .0062 * i), .6950)), (0, 1, 0))) for i in range(5)], rod((-1.004, k * .0700, .6950), (-1.004, k * .1000, .6950), .0130, 26)), 'black')
a, b = V('R', 1548, 2408, -.1), V('R', 1462, 2620, -.1)
a.y = b.y = 0
up_ = (a - b).normalized()
nr = Vector((-up_.z, 0, up_.x)) * (1 if -up_.z < 0 else -1)
show_plate('Plate rear', (a + b) / 2 - up_ * .005, up_, nr, .2000, (a - b).length + .004, None, ((.0900, .1050), (.0060, -.0055), (.0510, .0020, .0290), (.0400, -.0195, .0440, .0090), .0290), ((-.080, .037), (.080, .037)))
mesh_object('Plate rear stay', bar(Vector((-1.050, 0, .600)), (a + b) / 2 - nr * .006, .070, .030, .003), 'matte')
for sd, k in (('L', 1), ('R', -1)):
    # Grab rail: flat blade that turns down into its bracket.
    q = [sym(k, X, Y, y) for X, Y, y in ((2038, 1938, .082), (2080, 1928, .096), (2150, 1920, .118), (2280, 1918, .142), (2400, 1919, .158), (2500, 1925, .168), (2580, 1942, .1720), (2640, 1990, .1720), (2700, 2065, .1720), (2760, 2140, .1720), (2800, 2196, .1720))]
    sm = smooth_path(q, 5)
    n = len(sm)
    w_ = [float(np.interp(i_ / (n - 1), [0, .05, .16, .35, .55, .75, .95, 1], [.004, .008, .0115, .0125, .0150, .018, .018, .012])) for i_ in range(n)]
    ups = [Vector((0, 0, 1)).lerp(Vector((.6, k * .0, .8)), min(1, max(0, (i_ / n - .5) * 5))) for i_ in range(n)]
    mesh_object('Grab rail ' + sd, sweep(sm, superellipse(1, 1, 4.5, 24), (0, 1, 0), scale=[(a_, float(np.interp(i_ / (n - 1), [0, .05, .3, .55, 1], [.006, .015, .020, .0095, .0085]))) for i_, a_ in enumerate(w_)]), 'cover')
    ob = bpy.data.objects['Grab rail ' + sd]
    studs('Grab rail bolts ' + sd, [(sym(k, 2772, 2198, .1815), .0090)], k)
    rail = [(2305, 2150), (2340, 2125), (2380, 2132), (2580, 2140), (2620, 2155), (2760, 2160), (2900, 2165), (3000, 2175), (3060, 2160), (3150, 2150), (3290, 2160), (3290, 2262), (3210, 2262), (3160, 2290), (3050, 2262), (2960, 2245), (2820, 2235), (2480, 2215), (2350, 2205), (2310, 2185)]
    mesh_object('Seat rail plate ' + sd, slab(F.s('R', -.135, rail), .1330, .016, k, .004), 'frame')
    mesh_object('Seat rail boss ' + sd, lathe([(.0165, -.010), (.0165, .004), (.0145, .006), (0, .006)], 30, axis_frame(sym(k, 2337, 2171, .1330), (0, k, 0))), 'black')
    studs('Seat rail bolts ' + sd, [(sym(k, 2337, 2171, .1400), .0085)], k)
    mesh_object('Seat rail block ' + sd, bar(sym(k, 2772, 2198, .136), sym(k, 2772, 2198, .1660), .030, .030, .004), 'frame')
    mesh_object('Seat rail stay ' + sd, bar(sym(k, 2337, 2171, .100), sym(k, 2337, 2171, .124), .024, .024, .004), 'frame')
under = [(2100, 1950), (2600, 1985), (2900, 2100), (3300, 2145), (3600, 2130), (3700, 2060), (3800, 2030), (4300, 2060), (3950, 2380), (3860, 2480), (3700, 2560), (3560, 2480), (3340, 2250), (3000, 2160), (2600, 2060), (2200, 2000)]
mesh_object('Under-seat tray', slab(F.s('R', 0, under), .095, .190, 1, .008), 'matte')
ig = [(3095, 2300), (3300, 2290), (3560, 2500), (3700, 2640), (3650, 2730), (3560, 2640), (3480, 2560), (3380, 2560), (3290, 2510), (3095, 2470)]
mesh_object('Inner mudguard', slab(F.s('R', 0, ig), .070, .140, 1, .008), 'matte')

# --- Frame ---
for sd, k in (('L', 1), ('R', -1)):
    q = lambda y, *pts: [sym(k, X, Y, y) for X, Y in pts]
    mesh_object('Main spar ' + sd, tube([Vector((.330, k * .040, .858)), sym(k, 4840, 1880, .070), sym(k, 4640, 2020, .098), sym(k, 4400, 2230, .118), sym(k, 4100, 2470, .126), sym(k, 3860, 2660, .128), sym(k, 3700, 2780, .128)], .0175, 6, n=22), 'frame')
    mesh_object('Spar sleeve ' + sd, merged(lathe([(.0180, -.024), (.0200, -.022), (.0200, .022), (.0180, .024)], 30, axis_frame(sym(k, 3915, 2622, .1280), sym(k, 4000, 2553, .128) - sym(k, 3860, 2660, .128)))), 'frame')
    mesh_object('Down tube ' + sd, tube([Vector((.385, k * .034, .790)), sym(k, 5140, 2075, .050), sym(k, 5010, 2165, .062), sym(k, 4950, 2290, .068), sym(k, 4900, 2450, .072), sym(k, 4860, 2620, .074), sym(k, 4825, 2790, .074)], .0145, 6, n=20), 'frame')
    mesh_object('Top tube ' + sd, tube([sym(k, 5190, 1690, .030), sym(k, 5060, 1760, .046), sym(k, 4900, 1850, .066)], .0135, 5, n=18), 'frame')
    mesh_object('Head stay ' + sd, tube(q(.046, (5230, 1960), (5100, 2070), (4980, 2160)), .0120, 5, n=16), 'frame')
    mesh_object('Cylinder tube ' + sd, tube([sym(k, 4400, 2240, .112), sym(k, 4600, 2272, .098), sym(k, 4900, 2335, .074)], .0135, 5, n=18), 'frame')
    mesh_object('Frame brace ' + sd, tube([sym(k, 4690, 2030, .092), sym(k, 4790, 2170, .084), sym(k, 4890, 2310, .074)], .0095, 5, n=16), 'frame')
    mesh_object('Rear tube ' + sd, tube([sym(k, 3080, 2250, .118), sym(k, 3300, 2430, .122), sym(k, 3595, 2690, .126), sym(k, 3720, 2790, .126)], .0135, 6, n=20), 'frame')
    ho = [(4790, 2760), (4860, 2740), (4900, 2790), (4895, 2830), (4860, 2860), (4870, 2960), (4880, 3100), (4850, 3180), (4800, 3210), (4720, 3150), (4720, 3060), (4800, 2900), (4760, 2820)]
    mesh_object('Engine mount plate ' + sd, slab(F.s('R', -.082, ho), .0860, .006, k, .002), 'frame')
    m0 = sym(k, 4812, 2790, .087)
    mesh_object('Engine mount boss ' + sd, lathe([(.0205, -.012), (.0205, .006), (.0180, .010), (.0090, .010), (.0085, .006), (0, .006)], 36, axis_frame(m0, (0, k, 0))), 'black')
    studs('Engine mount bolts ' + sd, [(sym(k, 4864, 2620, .0905), .0100)], k, washer='black')
    # Pillion peg hanger: two bars and their bolts.
    p0, p1, p2 = sym(k, 3408, 2525, .137), sym(k, 3595, 2690, .137), sym(k, 3222, 2890, .150)
    mesh_object('Peg hanger ' + sd, merged(bar(p0, p2, .012, .020, .004, (0, k, 0)) if 0 else sweep([p0, p0.lerp(p2, .5), p2], superellipse(.0115, .0070, 5, 18), (0, 1, 0)), sweep([p1, p1.lerp(p2, .5), p2 + Vector((-.012, 0, -.006))], superellipse(.0115, .0070, 5, 18), (0, 1, 0)), *[rod(p - Vector((0, k * .012, 0)), p + Vector((0, k * .008, 0)), .0165, 30) for p in (p0, p1)]), 'frame')
    studs('Peg hanger bolts ' + sd, [(p + Vector((0, k * .0085, 0)), .0095) for p in (p0, p1)], k)
    hp = [(2945, 2795), (2975, 2775), (3130, 2815), (3165, 2850), (3175, 2900), (3130, 2925), (3000, 2850)]
    mesh_object('Heel plate ' + sd, slab(F.s('R', -.160, hp), .1640, .005, k, .0015), 'matte')
    jn = sym(k, 3155, 2945, .170)
    mesh_object('Pillion peg joint ' + sd, merged(rbox((.040, .036, .034), .009, Matrix.Translation(jn), 3), bar(p2, jn, .030, .024, .006, (0, 0, 1)), rod(jn + Vector((-.004, k * .010, 0)), jn + Vector((-.012, k * .052, .010)), .0115, 22)), 'black')
    ppc = Vector((-.4180, k * .2650, .4470))
    mesh_object('Pillion peg ' + sd, merged(rbox((.034, .094, .013), .005, Matrix.Translation(ppc + Vector((0, 0, .007))) @ Matrix.Rotation(k * .04, 4, 'X'), 3), *[rbox((.004, .070, .004), .001, Matrix.Translation(ppc + Vector((dx, k * .004, .0150))) @ Matrix.Rotation(k * .04, 4, 'X')) for dx in (-.011, -.0037, .0037, .011)]), 'rubber')
    mesh_object('Pillion peg base ' + sd, rbox((.030, .096, .012), .004, Matrix.Translation(ppc + Vector((0, -k * .002, -.005))) @ Matrix.Rotation(k * .04, 4, 'X'), 3), 'black')
    # Pivot plate behind the engine.
    pv = [(3700, 2790), (3790, 2755), (3860, 2690), (3930, 2650), (3950, 2720), (3990, 2900), (4060, 3180), (4090, 3280), (4060, 3360), (3990, 3375), (3920, 3370), (3890, 3300), (3850, 3100), (3780, 2960), (3700, 2850)]
    mesh_object('Pivot plate ' + sd, slab(F.s('R', -.118, pv), .1220, .010, k, .004), 'frame')
    pc = sym(k, 3914, 2903, .126)
    mesh_object('Pivot boss ' + sd, slab([(pc.x + .036 * cos(a) * (1 + .16 * max(0, cos(a - .9))), pc.z + .030 * sin(a) * (1 + .3 * max(0, cos(a - .9)))) for a in np.linspace(0, 2 * pi, 36, endpoint=False)], .1280, .012, k, .004), 'frame')
    mesh_object('Pivot nut ' + sd, merged(lathe([(.0165, -.003), (.0165, .0015), (0, .0015)], 36, axis_frame(Vector((pc.x, k * .1285, pc.z)), (0, k, 0))), lathe([(.0132, 0), (.0132, .0090), (.0112, .0115), (0, .0115)], 6, axis_frame(Vector((pc.x, k * .1290, pc.z)), (0, k, 0)))), 'steel')
    # Rider's peg, heel guard and carrier.
    hg = [(3630, 2990), (3690, 2990), (3760, 2935), (3790, 2950), (3850, 3030), (3985, 3120), (3990, 3200), (3930, 3180), (3700, 3120), (3650, 3040)]
    mesh_object('Heel guard ' + sd, slab(F.s('R', -.165, hg), .1680, .005, k, .002), 'matte')
    studs('Heel guard bolts ' + sd, [(sym(k, X, Y, .1690), .0062) for X, Y in ((3848, 3078), (3940, 3155))], k, 'black')
    mesh_object('Heel guard posts ' + sd, merged(*[rod(sym(k, X, Y, .118), sym(k, X, Y, .164), .0085, 18) for X, Y in ((3848, 3078), (3940, 3155))]), 'frame')
    jr = Vector((-.1230, k * .1650, .3050))
    mesh_object('Rider peg joint ' + sd, merged(rbox((.034, .044, .044), .008, Matrix.Translation(jr), 3), rod(jr + Vector((0, -k * .050, .004)), jr, .0120, 24), rod(jr + Vector((0, 0, -.006)), jr + Vector((0, k * .040, .002)), .0120, 24)), 'black')
    rp = Vector((-.1230, k * .2320, .3150))
    mesh_object('Rider peg ' + sd, merged(rbox((.034, .096, .013), .005, Matrix.Translation(rp + Vector((0, 0, .006))) @ Matrix.Rotation(k * .05, 4, 'X'), 3), *[rbox((.004, .072, .004), .001, Matrix.Translation(rp + Vector((dx, k * .004, .0140))) @ Matrix.Rotation(k * .05, 4, 'X')) for dx in (-.011, -.0037, .0037, .011)]), 'rubber')
    mesh_object('Rider peg base ' + sd, merged(rbox((.030, .096, .012), .004, Matrix.Translation(rp + Vector((0, -k * .002, -.006))) @ Matrix.Rotation(k * .05, 4, 'X'), 3)), 'black')
    mesh_object('Rider peg feeler ' + sd, rod(rp + Vector((0, k * .036, -.030)), rp + Vector((0, k * .036, -.010)), .0060, 14), 'steel')
    # Dark panels under the front of the tank.
    p1_ = [(4740, 2000), (4830, 1925), (5040, 1815), (5055, 1830), (5052, 2050), (5030, 2085), (4990, 2100), (4830, 2065)]
    p2_ = [(5092, 1800), (5150, 1765), (5170, 1775), (5235, 1960), (5215, 1990), (5130, 2035), (5095, 2042), (5088, 2030)]
    mesh_object('Frame cover rear ' + sd, slab(F.s('R', -.078, p1_), .0800, .020, k, .006), 'matte')
    mesh_object('Frame cover front ' + sd, slab(F.s('R', -.062, p2_), .0660, .016, k, .006), 'matte')
    studs('Frame cover bolts ' + sd, [(sym(k, 5145, 1953, .0665), .0060)], k, 'black')
hs0, hs1 = low + Vector((-.0510, 0, .026)), top + Vector((-.0510, 0, -.022))
mesh_object('Headstock', rod(hs0, hs1, .0265, 32), 'frame')
mesh_object('Frame cross tubes', merged(rod((-.420, -.120, .690), (-.420, .120, .690), .012), rod((-.230, -.120, .500), (-.230, .120, .500), .012), rod((-.127, -.110, .434), (-.127, .110, .434), .014), rod((.040, -.100, .735), (.040, .100, .735), .012), rod((.248, -.072, .640), (.248, .072, .640), .012), rod((-.110, -.110, .270), (-.110, .110, .270), .013)), 'frame')
mesh_object('Harness cover', slab([(.345, .925), (.392, .815), (.372, .775), (.300, .800), (.285, .860), (.300, .905)], .032, .064, 1, .008), 'matte')
mesh_object('Backbone', bar(hs1 + Vector((-.030, 0, -.040)), (.080, 0, .790), .052, .060, .008), 'frame')
box_ = [(4380, 2150), (4440, 2110), (4600, 2060), (4900, 2130), (4880, 2230), (4760, 2280), (4420, 2230)]
mesh_object('Air box', slab(F.s('R', -.05, box_), .072, .144, 1, .010), 'matte')

# --- Swinging arm, shocks, stand ---
for sd, k in (('L', 1), ('R', -1)):
    a = [Vector((x, k * y, z)) for x, y, z in ((-.8010, .1460, .3080), (-.7000, .1460, .3230), (-.5600, .1440, .3480), (-.4000, .1360, .3800), (-.2500, .1160, .4110), (-.1500, .1040, .4300))]
    mesh_object('Swinging arm ' + sd, sweep(smooth_path(a, 5), superellipse(.0165, .0270, 8, 28), (0, 0, 1)), 'frame', sharp=30)
    ax_ = axis_frame(Vector((-AXLE_X, k * .1640, RR + .006)), (0, k, 0))
    mesh_object('Axle plate ' + sd, slab([(-AXLE_X + dx, RR + .006 + dz) for dx, dz in ((-.020, .023), (.016, .023), (.020, .018), (.020, -.020), (.010, -.031), (-.004, -.031), (-.020, -.026))], .1650, .0030, k, .0008), 'alloy')
    mesh_object('Axle nut ' + sd, lathe([(.0165, 0), (.0165, .0085), (.0140, .0110), (0, .0110)] if k > 0 else [(.0150, 0), (.0150, .010), (.0125, .012), (.0085, .012), (.0085, .019), (0, .019)], 6, ax_), 'steel')
    mesh_object('Chain adjuster ' + sd, merged(rod((-.800, k * .1460, .3060), (-.838, k * .1460, .3010), .0032, 12), rod((-.8015, k * .1460, .3060), (-.8120, k * .1460, .3045), .0068, 6)), 'black')
    s0, s1 = V('L', 5665, 3045, .172), sym(k, 3105, 2230, .150)
    s0 = Vector((s0.x, k * .1520, s0.z))
    s1 = Vector((s1.x, k * .1500, s1.z))
    mesh_object('Shock mount ' + sd, slab([(s0.x + dx, s0.z + dz) for dx, dz in ((-.062, -.010), (-.060, .006), (-.020, .020), (.012, .022), (.034, -.022), (.036, -.034), (-.055, -.040))], .1640, .007, k, .002), 'frame')
    studs('Shock lower bolts ' + sd, [(s0 + Vector((0, k * .0150, 0)), .0140)], k)
    mesh_object('Shock top washer ' + sd, merged(lathe([(.0200, -.004), (.0200, .002), (.0180, .003), (0, .003)], 36, axis_frame(s1 + Vector((0, k * .0170, 0)), (0, k, 0)))), 'black')
    studs('Shock top bolts ' + sd, [(s1 + Vector((0, k * .0225, 0)), .0125)], k)
    d_ = s1 - s0
    L = d_.length
    g = axis_frame(s0, d_)
    mesh_object('Shock eyes ' + sd, merged(rod(s1 - Vector((0, k * .0135, 0)), s1 + Vector((0, k * .0150, 0)), .0215, 34), rod(s0 - Vector((0, k * .012, 0)), s0 + Vector((0, k * .010, 0)), .0165, 30), lathe([(.0110, L * .860), (.0190, L * .864), (.0190, L * .900), (.0150, L * .960), (0, L * .960)], 32, g)), 'black')
    mesh_object('Shock body ' + sd, lathe([(0, .008), (.0170, .012), (.0225, .020), (.0225, .072), (.0205, .075), (.0205, L * .50), (.0165, L * .510), (0, L * .510)], 40, g), 'black')
    mesh_object('Shock collar ' + sd, merged(lathe([(.0230, .076), (.0262, .078), (.0262, .090), (.0290, .092), (.0290, .0975), (.0205, .0985)], 40, g), *[rod(g @ Vector((.0262 * cos(a), .0262 * sin(a), .077)), g @ Vector((.0262 * cos(a), .0262 * sin(a), .091)), .0032, 8) for a in np.linspace(0, 2 * pi, 9)[:-1]]), 'chrome')
    mesh_object('Shock rod ' + sd, rod(g @ Vector((0, 0, L * .48)), g @ Vector((0, 0, L * .90)), .0070, 22), 'chrome')
    mesh_object('Shock bump stop ' + sd, lathe([(.0075, L * .72), (.0160, L * .725), (.0170, L * .80), (.0170, L * .86), (.0075, L * .865)], 32, g), 'gold')
    lo_, hi_ = g @ Vector((0, 0, .099)), g @ Vector((0, 0, L * .862))
    mesh_object('Shock spring ' + sd, coil(lo_, hi_, .0285, .0038, 10.5, 1.0 / 1.25), 'black')
    # Gas reservoir behind.
    r0, r1 = Vector((s0.x - .034, k * .1520, s0.z + .062)), Vector((s0.x + .008, k * .1520, s0.z + .136))
    mesh_object('Shock reservoir ' + sd, merged(lathe([(0, -.004), (.0180, -.003), (.0195, .002), (.0195, .058), (.0185, .060), (.0195, .062), (.0195, (r1 - r0).length), (.0175, (r1 - r0).length + .004), (0, (r1 - r0).length + .004)], 36, axis_frame(r0, r1 - r0)), bar(s0 + Vector((-.004, 0, .034)), r0 + (r1 - r0) * .25, .018, .020, .004)), 'black')
mesh_object('Rear spindle', rod((-AXLE_X, -.163, RR), (-AXLE_X, .163, RR), .0095), 'steel')
mesh_object('Rear spacers', merged(rod((-AXLE_X, -.130, RR), (-AXLE_X, -.064, RR), .0165, 24), rod((-AXLE_X, .1045, RR), (-AXLE_X, .130, RR), .0165, 24)), 'alloy')
mesh_object('Swinging arm bridge', rod((-.310, -.118, .398), (-.310, .118, .398), .0190, 26), 'frame')
stp = [V('L', X, Y, y) for X, Y, y in ((4420, 3330, .150), (4520, 3345, .160), (4700, 3340, .175), (4850, 3325, .188), (5020, 3330, .200))]
mesh_object('Side stand', merged(tube(stp, .0095, 5, n=16), rbox((.030, .034, .020), .005, Matrix.Translation(stp[-1] + Vector((-.006, .004, -.002))), 2), rbox((.050, .022, .040), .006, Matrix.Translation(V('L', 4465, 3320, .146)), 3)), 'black')
mesh_object('Side stand bolt', lathe(BOLT(.0100), 22, axis_frame(V('L', 4475, 3315, .1580), (0, 1, 0))), 'steel')
mesh_object('Side stand spring', coil(V('L', 4545, 3385, .140), V('L', 4665, 3392, .160), .0055, .0014, 14), 'steel')
mesh_object('Stand bracket', cut('L', [(4240, 3120), (4270, 3100), (4500, 3110), (4545, 3240), (4550, 3390), (4390, 3420), (4300, 3370), (4240, 3300)], .1420, .012, 1, .004), 'frame')

# --- Engine ---
load_part('Engine case', ['iron'], keep=1.4)
load_part('Clutch cover', ['engine'], keep=1.6)
load_part('Alternator cover', ['engine'], keep=1.6)
load_part('Sprocket cover', ['engine'], keep=1.6)


def shield(name, c, k, r, h_):
    """Round black cap with the maker's outline badge and two screws."""
    fr = side_frame(c, k)
    mesh_object(name, lathe([(r, -.003), (r, .0004), (r - .0012, .0014), (0, .0014)], 72, axis_frame(c, (0, k, 0))), 'black')
    ring = [(-.50, .22), (-.30, .55), (-.12, .52), (0, .62), (.12, .52), (.30, .55), (.50, .22)]
    bot = [(.46, -.24), (.30, -.42), (.12, -.55), (0, -.62), (-.12, -.55), (-.30, -.42), (-.46, -.24)]
    ln = lambda pts: sweep([fr @ Vector((h_ * a, h_ * b, .0016)) for a, b in pts], superellipse(h_ * .035, .0004, 5, 8), (0, k, 0))
    barp = [(-.75, .20), (.75, .20), (.75, -.20), (-.75, -.20)]
    mesh_object(name + ' badge', merged(ln(ring), ln(bot), *[bar(fr @ Vector((h_ * a[0], h_ * a[1], .0016)), fr @ Vector((h_ * b[0], h_ * b[1], .0016)), h_ * .07, .0008, 0, (0, k, 0)) for a, b in zip(barp, barp[1:] + barp[:1])]), 'badge')
    mesh_object(name + ' screws', merged(*[lathe([(.0045, 0), (.0045, .0026), (.0030, .0034), (0, .0034)], 18, axis_frame(c + Vector((0, 0, s_ * r * .80)), (0, k, 0))) for s_ in (1, -1)]), 'steel')


shield('Clutch cap', Vector((F.CLUTCH_[0], -.1800, F.CLUTCH_[1])), -1, .0355, .0235)
shield('Alternator cap', Vector((F.ALT_[0], .1640, F.ALT_[1])), 1, .0350, .0235)
studs('Right cover bolts', [(V('R', X, Y, -.1290), .0066) for X, Y in ((4075, 2698), (4215, 2607), (4372, 2611), (4508, 2696), (4614, 2778), (4735, 2845), (4836, 2966), (4820, 3126), (4697, 3238), (4640, 3283), (4574, 3298), (4423, 3308), (4168, 3243), (4110, 3127), (4068, 2982), (4030, 2838))], -1)
mesh_object('Oil cap', merged(lathe([(.0135, 0), (.0150, .001), (.0150, .006), (.0130, .008), (0, .008)], 36, axis_frame(V('R', 4320, 2682, -.1730), (0, -1, 0))), rbox((.026, .006, .006), .0015, Matrix.Translation(V('R', 4320, 2682, -.1830)) @ Matrix.Rotation(.35, 4, 'Y'))), 'black')
gl = V('R', 4381, 3147, -.1556)
mesh_object('Oil window', lathe([(.0125, 0), (.0110, .0012), (0, .0012)], 32, axis_frame(gl, (0, -1, 0))), 'fluid')
mesh_object('Oil window ring', lathe([(.0124, -.002), (.0145, .001), (.0125, .002)], 40, axis_frame(gl, (0, -1, 0))), 'black')
studs('Oil filter bolts', [(V('R', 4559, 3132, -.1585), .0062)], -1)
studs('Left cover bolts', [(V('L', X, Y, .1230), .0066) for X, Y in ((3787, 2722), (3923, 2620), (4070, 2676), (4007, 2817), (4005, 2971), (3650, 2827), (3551, 2955), (3456, 2957), (3518, 3108), (3474, 3115), (3818, 3221), (3595, 3224), (4045, 3063))], 1)
studs('Sprocket cover bolts', [(V('L', X, Y, .1360), .0058) for X, Y in ((4168, 2711), (4123, 3029))], 1)
studs('Engine bolts left', [(V('L', X, Y, .1100), r) for X, Y, r in ((3567, 2867, .0085), (3494, 3193, .0095), (4220, 3192, .0090), (4214, 3313, .0085))], 1)
tiltc = Matrix.Rotation(radians(13), 4, 'Y')
c0 = Vector((.1640, 0, .5760))
fr = Matrix.Translation(c0) @ tiltc
rows, th = [], .0030
for i, z_ in enumerate(np.linspace(-.066, .070, 12)):
    rows.append((z_, .0850 if z_ > .0 else .0800, .0860))
outs = []
for z_, hy, hx in rows:
    pts_ = fin(-hx, hx, z_, hy, th, .014)
    outs.append((lambda b_: (lambda bm: (b_(bm), bmesh.ops.transform(bm, matrix=fr, verts=bm.verts))))(pts_))
mesh_object('Cylinder fins', merged(*outs), 'iron', sharp=30)
mesh_object('Cylinder', merged(rbox((.146, .138, .150), .014, fr, 3), rbox((.150, .150, .020), .005, fr @ Matrix.Translation((0, 0, .004)), 2), rbox((.150, .154, .030), .006, fr @ Matrix.Translation((0, 0, -.082)), 3)), 'iron')
mesh_object('Fin edges', merged(*[rbox((.018, .1705 if z_ > 0 else .1605, .0006), 0, fr @ Matrix.Translation((.0, 0, z_ + .0016))) for z_, _, _ in rows[:0] or [rows[6]]]), 'alloy')
mesh_object('Cylinder head cover', merged(rbox((.150, .150, .046), .014, fr @ Matrix.Translation((0, 0, .094)), 4), rbox((.100, .110, .024), .010, fr @ Matrix.Translation((0, 0, .120)), 4)), 'iron')
mesh_object('Head bolts', merged(*[lathe(BOLT(.0095), 24, axis_frame(V('R', *p, -.088), (0, -1, 0))) for p in ((4555, 2345),)]), 'steel')
mesh_object('Fin dampers', merged(*[rbox((.0060, .008, .100), .002, fr @ Matrix.Translation((dx, k * .0795, .020)), 2) for k in (1, -1) for dx in (-.045, .010, .052)]), 'rubber')
mesh_object('Spark plug', merged(lathe([(.0145, -.050), (.0150, .006), (.0120, .014), (0, .014)], 28, axis_frame(V('R', 4712, 2430, -.092), (0, -1, .15))), tube([V('R', 4712, 2430, -.104), V('R', 4745, 2430, -.108), V('R', 4800, 2470, -.092), V('R', 4830, 2500, -.070)], .0050, 5, n=10)), 'rubber')
mesh_object('Head sensor', merged(rod(V('R', 4632, 2330, -.090), V('R', 4632, 2385, -.092), .0075, 6), rod(V('R', 4632, 2300, -.088), V('R', 4632, 2335, -.090), .0095, 18)), 'steel')
mesh_object('Inlet', merged(rod((.080, 0, .600), (-.010, 0, .650), .0300, 34), rod((.020, -.050, .634), (.020, .050, .634), .0200, 26), rbox((.050, .080, .070), .010, Matrix.Translation((.030, 0, .628)) @ Matrix.Rotation(.5, 4, 'Y'), 3)), 'rubber')
mesh_object('Starter motor', merged(rod(V('L', 4000, 2560, .070), V('L', 4000, 2560, -.040), .0320, 36), rod(V('L', 3875, 2490, .086), V('L', 3875, 2490, .040), .0230, 28)), 'iron')
mesh_object('Cylinder pipe union', merged(bar(V('L', 3860, 2450, .092), V('L', 3885, 2580, .088), .010, .024, .003, (0, 1, 0)), rod(V('L', 3870, 2510, .094), V('L', 3960, 2490, .094), .0110, 22)), 'alloy')
mesh_object('Clutch arm', merged(lathe([(.0170, -.030), (.0170, .004), (.0145, .012), (0, .012)], 30, axis_frame(V('R', 4130, 2640, -.128), (0, 0, 1))), lathe([(.0130, .014), (.0150, .016), (.0130, .018), (.0150, .020), (.0130, .022), (.0150, .024), (.0120, .026), (0, .026)], 26, axis_frame(V('R', 4118, 2640, -.128), (-.1, 0, 1))), bar(V('R', 4110, 2570, -.128), V('R', 4170, 2530, -.128), .016, .006, .002)), 'steel')
mesh_object('Clutch cable lower', tube([V('R', 4150, 2560, -.128), V('R', 4250, 2495, -.128), V('R', 4330, 2450, -.126), V('R', 4450, 2370, -.120), V('R', 4600, 2300, -.112), V('R', 4800, 2220, -.095), V('R', 5000, 2170, -.080), Vector((.350, -.055, .720))], .0052, 6, n=12), 'rubber')
mesh_object('Clutch cable end', merged(rod(V('R', 4290, 2473, -.128), V('R', 4395, 2410, -.124), .0062, 14)), 'steel')
mesh_object('Breather hose', tube([V('R', 4020, 2690, -.080), V('R', 4100, 2640, -.090), V('R', 4170, 2560, -.085), V('R', 4240, 2530, -.070), V('R', 4300, 2590, -.080)], .0110, 6, n=16), 'rubber')
hn = V('R', 5075, 2280, -.045)
mesh_object('Horn', merged(lathe([(0, -.030), (.018, -.028), (.034, -.010), (.0430, -.004), (.0430, .004), (.036, .008), (.024, .005), (.014, .008), (0, .008)], 44, axis_frame(hn, (.98, -.05, .16))), bar(hn + Vector((-.022, 0, 0)), hn + Vector((-.040, .030, .030)), .022, .005, .001)), 'black')

# Oil cooler on the left inside its long guard.
gd = [(3185, 2212), (3245, 2205), (3262, 2230), (3290, 2350), (3340, 2560), (3420, 2790), (3490, 2840), (3485, 2870), (3440, 2915), (3390, 2930), (3280, 2925), (3255, 2895), (3090, 2300), (3084, 2262), (3110, 2228)]
mesh_object('Cooler guard', merged(cut('L', gd, .1760, .052, 1, .012)), 'matte')
g0, g1 = V('L', 3115, 2330, .150), V('L', 3260, 2830, .150)
d_ = (g1 - g0)
fr = Matrix((Vector((0, 1, 0)), d_.normalized(), Vector((0, 1, 0)).cross(d_.normalized()))).transposed().to_4x4()
fr.translation = (g0 + g1) / 2
if fr.to_3x3().col[2].x < 0:
    fr = fr @ Matrix.Rotation(pi, 4, 'Y')
mesh_object('Cooler core', rbox((.150, d_.length * 1.0, .030), .006, fr @ Matrix.Translation((.058, 0, -.022)), 2), 'iron')
mesh_object('Cooler fins', merged(*[rbox((.142, .0016, .034), 0, fr @ Matrix.Translation((.058, y_, -.021))) for y_ in np.linspace(-d_.length * .47, d_.length * .47, 38)]), 'black')
mesh_object('Cooler mesh frame', rbox((.038, d_.length * .94, .006), .006, fr @ Matrix.Translation((.004, 0, -.0005)), 3), 'black')
hx = []
for i in range(5):
    for j in range(38):
        hx.append(lathe([(.0036, .0028), (.0036, .0034), (0, .0034)], 6, fr @ Matrix.Translation(((i - 2) * .0066, (j - 18.5) * .0052 + (.0026 if i % 2 else 0), 0))))
mesh_object('Cooler mesh', merged(*hx), 'ink')
studs('Cooler guard bolts', [(V('L', 3225, 2570, .1768), .0062)], 1, 'steel')
mesh_object('Cooler stays', merged(rod((.300, .070, .640), (.300, .150, .640), .009, 16), rod((.262, .070, .470), (.262, .150, .470), .009, 16)), 'black')

# --- Exhaust ---
pp = [Vector(v) for v in ((.215, -.030, .604), (.243, -.046, .609), (.268, -.074, .606), (.290, -.104, .592), (.304, -.124, .566), (.309, -.136, .525), (.308, -.142, .470), (.302, -.144, .400), (.295, -.144, .335), (.286, -.141, .298), (.271, -.130, .268), (.257, -.100, .256), (.252, -.050, .257), (.250, .000, .261), (.247, .040, .266), (.234, .070, .267), (.205, .090, .262), (.150, .096, .257), (.080, .095, .250), (.015, .090, .247), (-.045, .078, .250), (-.095, .056, .264), (-.150, .030, .290))]
mesh_object('Exhaust pipe', tube(pp, .0225, 6, n=32), 'titan')
mesh_object('Exhaust flange', merged(lathe([(.0230, -.010), (.0310, -.008), (.0310, .004), (.0240, .010)], 40, axis_frame(pp[0] + Vector((.012, -.003, .004)), (1, -.2, .1))), bar(pp[0] + Vector((.012, -.034, .02)), pp[0] + Vector((.012, .030, -.02)), .012, .020, .004, (1, 0, 0))), 'iron')
mesh_object('Exhaust seams', merged(*[lathe([(.0225, -.0016), (.0236, 0), (.0225, .0016)], 40, axis_frame(pp[i], pp[i + 1] - pp[i - 1])) for i in (9, 16)]), 'titan')
hs = [(4960, 2720), (5030, 2695), (5110, 2705), (5135, 2730), (5140, 2760), (5120, 2850), (5075, 3130), (5045, 3190), (5000, 3215), (4960, 3215), (4905, 3190), (4900, 3150), (4940, 2900)]
hp_ = [tuple(p) for p in F.smooth(F.s('R', -.175, hs), 4)]
mesh_object('Heat shield', slab(hp_, .1810, .0100, -1, .005), 'matte')
studs('Heat shield bolts', [(V('R', X, Y, -.1815), .0078) for X, Y in ((5080, 2822), (5026, 3095))], -1)
mesh_object('Heat shield stays', merged(*[rod(V('R', X, Y, -.150), V('R', X, Y, -.172), .0085, 18) for X, Y in ((5080, 2822), (5026, 3095))]), 'black')
load_part('Exhaust box', ['titan'], keep=1.5)
mesh_object('Exhaust box seam', cut('L', [(4445, 3410), (4480, 3403), (4750, 3408), (4806, 3400), (4826, 3370), (4840, 3300), (4896, 3262), (4938, 3190), (4934, 3128), (4945, 3120), (4950, 3195), (4908, 3275), (4850, 3310), (4842, 3375), (4816, 3420), (4752, 3428), (4478, 3424)], .0170, .0040, 1, .001), 'titan')
A, B = Vector(F.CAN_A), Vector(F.CAN_B)
f = axis_frame(A, B - A)
L = F.CAN_L
mesh_object('Silencer', lathe([(.0250, .045), (.0255, .010), (.0280, .003), (.0300, .0030), (.0330, .0045), (.0470, .0040), (.0560, .0010), (.0605, .0030), (.0622, .0090), (.0622, .0160), (.0612, .0175), (.0612, .0195), (.0628, .0210), (.0628, .060), (.0600, L * .40), (.0545, L * .75), (.0505, L * .945), (.0490, L * .950), (.0490, L * .965), (.0500, L * .970), (.0480, L * .995), (.0400, L)], 96, f), 'pipe', sharp=30)
mesh_object('Silencer outlet', lathe([(0, .040), (.0252, .040)], 32, f), 'ink')
# The brushed steel cover over the link pipe.
lk_ = [B + (B - A).normalized() * -.016, B, V('R', 3400, 3205, -.176), V('R', 3480, 3225, -.166), V('R', 3560, 3232, -.150), V('R', 3625, 3235, -.120), V('R', 3660, 3240, -.080), Vector((-.215, -.020, .300))]
sm = smooth_path(lk_, 6)
n = len(sm)
mesh_object('Link pipe cover', sweep(sm, superellipse(1, 1, 2, 48), (0, 0, 1), scale=[(float(np.interp(i_ / n, [0, .12, .16, .45, .70, .85, 1], [.036, .036, .0485, .0480, .0440, .036, .030])),) * 2 for i_ in range(n)]), 'steelcover')
lp = bpy.data.objects['Link pipe cover']
tr = _B.FromPolygons([v.co for v in lp.data.vertices], [list(p.vertices) for p in lp.data.polygons])
sb = []
for X, Y in ((3450, 3158), (3548, 3172)):
    a, b = V('R', X, Y, -.40), V('R', X, Y, -.05)
    hit, nn, _, _ = tr.ray_cast(a, (b - a).normalized())
    if hit:
        sb += [lathe([(.0120, -.006), (.0120, .0004), (.0100, .0024), (.0050, .0024), (.0045, .0002), (0, .0002)], 28, axis_frame(hit, nn))]
mesh_object('Link cover bolts', merged(*sb), 'steel')
mesh_object('Silencer hanger', merged(bar(V('R', 3140, 2990, -.150), V('R', 3150, 3060, -.170), .040, .010, .003, (0, 1, 0)), lathe([(.0170, 0), (.0170, .004), (0, .004)], 32, axis_frame(V('R', 2997, 2930, -.1660), (0, -1, 0)))), 'black')
hb = [(2800, 2950), (2830, 2920), (2990, 2880), (3040, 2905), (3080, 2935), (3180, 2990), (3200, 3040), (3080, 3030), (2900, 2985)]
mesh_object('Silencer bracket', cut('R', hb, .1660, .006, -1, .002), 'frame')
studs('Silencer bracket bolt', [(V('R', 2997, 2930, -.1705), .0125), (V('R', 3112, 2882, -.1660), .0075)], -1)

# --- Brakes, chain and foot controls ---
mesh_object('Rear caliper', merged(cut('R', [(2560, 3320), (2570, 3260), (2620, 3240), (2700, 3230), (2760, 3240), (2700, 3310), (2640, 3350)], .1080, .018, -1, .005), rbox((.060, .020, .040), .006, Matrix.Translation(V('R', 2650, 3100, -.103)) @ Matrix.Rotation(-.35, 4, 'Y'), 3)), 'matte')
mesh_object('Caliper carrier', cut('R', [(2300, 3190), (2460, 3170), (2640, 3000), (2760, 3010), (2740, 3110), (2560, 3280), (2470, 3290), (2330, 3240)], .1080, .008, -1, .003), 'black')
mesh_object('Rear brake hose', tube([V('R', X, Y, y) for X, Y, y in ((2680, 3060, -.112), (2820, 2990, -.122), (3000, 2975, -.118), (3200, 2965, -.112), (3480, 2990, -.128), (3560, 2985, -.140), (3500, 2900, -.146), (3465, 2820, -.146), (3480, 2750, -.140))], .0045, 6, n=10), 'rubber')
rv = V('R', 3435, 2690, -.142)
mesh_object('Brake fluid pot', lathe([(0, -.034), (.0190, -.032), (.0205, -.026), (.0205, .010), (0, .010)], 34, axis_frame(rv, (.10, 0, 1))), 'fluid')
mesh_object('Brake fluid lid', lathe([(.0225, .008), (.0225, .024), (.0205, .027), (0, .027)], 34, axis_frame(rv, (.10, 0, 1))), 'black')
mc_ = [V('R', 3690, 2870, -.146), V('R', 3760, 3000, -.146)]
mesh_object('Brake cylinder', merged(rod(mc_[0], mc_[1], .0130, 24), rod(mc_[1], V('R', 3790, 3060, -.146), .0060, 16), rbox((.030, .026, .034), .005, Matrix.Translation(V('R', 3640, 2835, -.146)), 2)), 'black')
mesh_object('Brake switch', rod(V('R', 3683, 2845, -.146), V('R', 3697, 2905, -.146), .0070, 18), 'steel')
pd = [V('R', X, Y, y) for X, Y, y in ((3835, 3330, -.148), (3930, 3318, -.160), (4040, 3305, -.176), (4150, 3290, -.192), (4240, 3278, -.205), (4300, 3270, -.215))]
pd2 = [Vector((v.x, v.y, v.z)) for v in pd]
mesh_object('Brake pedal', merged(sweep(smooth_path(pd2, 6), superellipse(.0045, .0110, 5, 16), (0, 0, 1)), rbox((.036, .056, .011), .004, Matrix.Translation((.0240, -.2160, .2960)) @ Matrix.Rotation(.12, 4, 'X'), 2), *[rbox((.004, .050, .006), .001, Matrix.Translation((.0240 + dx, -.2160, .3020)) @ Matrix.Rotation(.12, 4, 'X')) for dx in (-.013, -.0045, .0045, .013)]), 'black')
mesh_object('Pedal spring', coil(V('R', 4062, 3140, -.140), V('R', 4072, 3275, -.140), .0060, .0016, 18), 'steel')
gp = V('L', 4095, 3155, .150)
mesh_object('Gear lever', merged(tube([V('L', 4230, 3285, .172), V('L', 4100, 3290, .176), V('L', 3990, 3315, .184), V('L', 3930, 3322, .192)], .0065, 5, n=14), rod(gp - Vector((0, .040, 0)), gp + Vector((0, .006, 0)), .0165, 30), bar(gp, V('L', 4150, 3200, .150), .010, .016, .003, (0, 1, 0)), rod(V('L', 3930, 3322, .188), V('L', 3930, 3322, .196), .0100, 18)), 'black')
gpp = V('L', 3930, 3322, .194)
mesh_object('Gear pedal rubber', lathe([(.0075, 0), (.0115, .001)] + [(.0115 if i % 2 else .0098, .003 + i * .0032) for i in range(12)] + [(.0100, .044), (.0075, .046), (0, .046)], 24, axis_frame(gpp, (0, 1, .05))), 'rubber')
mesh_object('Gear link', merged(rod(V('L', 4170, 3150, .156), V('L', 4215, 3270, .166), .0045, 14), rod(V('L', 4160, 3140, .150), V('L', 4160, 3140, .162), .0085, 20)), 'steel')
chain_loop(-.0060, .4410, .0340, -AXLE_X, RR, .0980, CY)
mesh_object('Chain guard', merged(cut('L', [(4960, 2740), (5000, 2728), (5180, 2738), (5280, 2742), (5320, 2745), (5500, 2775), (6120, 2806), (6118, 2822), (5960, 2870), (5880, 3040), (5840, 3045), (5800, 3000), (5780, 2920), (5400, 2830), (5380, 2920), (5340, 2985), (5300, 2990), (5250, 2900), (5000, 2850), (4900, 2850)], .1140, .004, 1, .0015),
                                  cut('L', [(4960, 2736), (5180, 2734), (5320, 2741), (5500, 2771), (6120, 2802), (6120, 2808), (5500, 2779), (5320, 2749), (5180, 2742), (4960, 2744)], .1140, .032, 1, .001)), 'matte')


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
bpy.ops.wm.save_as_mainfile(filepath=str(out / 'x440.blend'))
bpy.ops.export_scene.gltf(filepath=str(out / 'x440.glb'), export_format='GLB', export_apply=True,
                          export_yup=True, export_cameras=False, export_lights=False)
print('saved', out)
