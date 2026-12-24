"""Assemble the Honda Hness CB350 in BlenderCLI.

blender model/build.py PARTS_DIR OUT_DIR [decimate_ratio]

Loads the polygonised panels from mesh.py, adds the turned and boxed trim
(cast wheels, forks, exhaust, frame, chain and controls), sets the
steering and axle pivots, checks steering and wheel clearance, then saves
hness.blend and exports hness.glb.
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
car = bpy.data.collections.new('Honda Hness CB350')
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
    'smoke': material('Tail lens', (.30, .27, .27), .35, .16, .7),
    'bezel': material('Lamp surround', (.26, .26, .27), .3, .35),
    'silver': material('Silver enamel', (.58, .58, .60), .85, .32),
    'spring': material('Spring silver', (.62, .62, .64), .7, .30),
    'gloss': material('Gloss black', (.010, .010, .011), .2, .16, .6),
    'needle': material('Needle red', (.75, .03, .02), 0, .4),
    'yellow': material('Script yellow', (.78, .58, .06), .1, .4),
    'paint': material('Hness paint', (.115, .008, .012), .45, .32, .9),
    'badge': material('Badge silver', (.72, .73, .75), .9, .24),
    'white': material('Lettering white', (.80, .80, .78), 0, .4),
    'cover': material('Side cover black', (.016, .017, .019), .1, .30, .3),
    'wheel': material('Wheel enamel', (.014, .014, .016), .3, .38, .1),
    'band': material('Tyre lettering', (.026, .028, .030), 0, .55),
    'matte': material('Matt plastic', (.021, .022, .024), 0, .50),
    'black': material('Satin black', (.013, .013, .015), .25, .38),
    'frame': material('Frame enamel', (.010, .010, .012), .2, .28, .5),
    'engine': material('Engine cover', (.034, .035, .037), .55, .46),
    'iron': material('Engine black', (.013, .013, .014), .3, .46),
    'seat': material('Seat cover', (.058, .029, .024), 0, .52),
    'panel': material('Dial face', (.008, .009, .011), 0, .10, .9),
    'screen': material('Dial window', (.02, .04, .22), 0, .22, .5),
    'chrome': material('Chrome', (.93, .93, .95), 1, .07),
    'mirror': material('Mirror glass', (.80, .83, .86), 1, .03),
    'alloy': material('Bright alloy', (.50, .50, .52), .95, .30),
    'satin': material('Lamp lettering', (.30, .31, .32), .6, .40),
    'zinc': material('Zinc plate', (.62, .64, .67), 1, .36),
    'disc': material('Brake disc', (.60, .59, .58), 1, .28),
    'steel': material('Bright steel', (.72, .72, .74), 1, .22),
    'brass': material('Bolt cores', (.45, .45, .46), .9, .35),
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

# --- Wheels: seven forked cast spokes, 19 inch front and 18 inch rear ---
P = lambda v, X, Y, y: V(v, X * 10, Y * 10, y)
W_ = lambda k, X, Y, y, v='R': sym(k, X * 10, Y * 10, y, v)
T10 = lambda pts: [(10 * a, 10 * b) for a, b in pts]


def fork_wheel(tag, x, parent, R, W, bead, lip, phase, hub, hub_w, pattern, split=12.9, deep=.0150):
    """Tyre, rim and seven spokes that each part into two."""
    axle, f = cast_wheel(tag, x, parent, R, W, bead, lip, 0, 0, hub, hub_w, .02, .01, .01, pattern=pattern)
    at_ = lambda r, t, d=0.: f @ Vector((r * sin(t), r * cos(t), d))
    r1, arms = bead - .0165, []
    for i in range(7):
        t = radians(phase + 360 * i / 7)
        for s_ in (-1, 1):
            rs = np.linspace(hub * .75, r1 + .004, 34)
            u = (rs - rs[0]) / (rs[-1] - rs[0])
            apart = np.interp(rs / r1, [.18, .30, .42, .52, .65, 1], [0, .26, .58, .73, .80, 1])
            apart[3:-3] = np.convolve(apart, np.ones(7) / 7, 'valid')
            an = t + s_ * np.arcsin(np.sin(radians(split)) * r1 * apart / rs)
            wide = .0118 - .0060 * np.minimum(1, u * 1.35) + .0060 * np.maximum(0, (u - .84) / .16) ** 2
            thick = deep + (lip * .52 - deep) * u
            arms.append(sweep([at_(r, a) for r, a in zip(rs, an)], superellipse(1, 1, 4, 18), (0, 1, 0), scale=list(zip(wide, thick))))
    mesh_object('Spoke pairs ' + tag, merged(*arms), 'wheel', axle)
    return axle, f


herring = lambda n, k: [([(0, k * .10), (.60, k * .46), (1.05, k * .68)], .0017), ([(.45, k * .30), (1.05, k * .56), (1.75, k * .93)], .0016), ([(.20, k * .60), (.75, k * .82), (1.10, k * .95)], .0015)]
F_TREAD = (58, [([(0, 0), (1, 0)], .0013)] + herring(0, 1) + [([(u + .5, v) for u, v in p], w) for p, w in herring(0, -1)], 1)
R_TREAD = (50, [([(0, k * .08), (.5, k * .34), (1.0, k * .56)], .0023) for k in (1, -1)] + [([(.40, k * .44), (1.0, k * .70), (1.6, k * .93)], .0021) for k in (1, -1)] + [([(.05, k * .20), (.45, k * .40)], .0016) for k in (1, -1)], -1)
axles = {}
axles['F'], fF = fork_wheel('F', AXLE_X, steer, RF, .1030, .2455, .0335, 180 - 11.0, .050, .040, F_TREAD)
axles['R'], fR = fork_wheel('R', -AXLE_X, None, RR, .1330, .2330, .0460, 180 - 16.5, .062, .055, R_TREAD)
side_text('F', axles['F'], AXLE_X, RF, .1030, (('MRF', 60, .0200, .2880), ('NYLOGRIP ZAPPER', 200, .0140, .2880)))
side_text('R', axles['R'], -AXLE_X, RR, .1330, (('MRF', 65, .0220, .2830), ('NYLOGRIP ZAPPER', 205, .0150, .2830)))
for tag, x, R, a, b in (('F', AXLE_X, RF, 175, .2455), ('R', -AXLE_X, RR, 100, .2330)):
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


petal_disc('Front disc', AXLE_X, RF, -.0600, .1550, .1180, 48, axles['F'], 0, 0, [radians(-360 * i / 7 - 38.5) for i in range(7)], .1010, 0)
mesh_object('Front carrier blades', merged(*[bar(fF @ Vector((.036 * cos(a), .036 * sin(a), -.060)), fF @ Vector((.1115 * cos(a), .1115 * sin(a), -.060)), .023, .006, .002, (0, 1, 0)) for a in [radians(360 * i / 7 + 38.5) for i in range(7)]], lathe([(.020, -.064), (.046, -.064), (.050, -.056), (.050, -.036), (.020, -.036), (.020, -.064)], 50, fF)), 'matte', axles['F'])
petal_disc('Rear disc', -AXLE_X, RR, -.0760, .1200, .0860, 36, axles['R'], 9, .2, [radians(72 * i + 20) for i in range(5)], .0680, .0560)
mesh_object('Rear disc plate', lathe([(.030, -.0740), (.088, -.0740), (.088, -.0725), (.030, -.0725), (.030, -.0740)], 80, fR), 'matte', axles['R'])
CY = .0960
teeth = [((.0960 if i % 4 in (0, 1) else .0900) * cos(2 * pi * i / 164), (.0960 if i % 4 in (0, 1) else .0900) * sin(2 * pi * i / 164)) for i in range(164)]
sprk = face_frame(Vector((-AXLE_X, CY + .003, RR)), (0, 1, 0))


def toothed(bm):
    """Rear sprocket with five windows."""
    a = np.linspace(0, 2 * pi, 165)[:-1]
    out_ = [bm.verts.new(sprk @ Vector((0, *p))) for p in teeth]
    inn = [bm.verts.new(sprk @ Vector((0, .0740 * cos(t), .0740 * sin(t)))) for t in a]
    out2, inn2 = [bm.verts.new(sprk @ Vector((-.006, *p))) for p in teeth], [bm.verts.new(sprk @ Vector((-.006, .0740 * cos(t), .0740 * sin(t)))) for t in a]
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
    arms_.append(bar(hub_ @ Vector((.050 * cos(a), .050 * sin(a), CY)), hub_ @ Vector((.0755 * cos(b), .0755 * sin(b), CY)), .0130, .0058, .0004, (0, 1, 0)))
mesh_object('Rear sprocket', merged(toothed, *arms_), 'zinc', axles['R'], sharp=30)
mesh_object('Sprocket hub', lathe([(.018, .056), (.066, .058), (.074, .066), (.074, .090), (.040, .0955), (.030, .100), (.018, .104)], 60, hub_), 'matte', axles['R'])
mesh_object('Sprocket bolts', merged(*[lathe([(.0085, CY), (.0085, CY + .008), (.0065, CY + .010), (0, CY + .010)], 6, hub_ @ Matrix.Translation((.050 * cos(a), .050 * sin(a), 0))) for a in np.linspace(0, 2 * pi, 5, endpoint=False) + .93]), 'steel', axles['R'])


# --- Front end: everything here turns with the bars ---
lean = sqrt(1 + RAKE ** 2)
FY = .0970
leg = lambda k, z, off=0: Vector((fork_x(z) + off, k * FY, z))
zt = lambda X, Y: P('R', X, Y, -FY).z
z_top, z_low0, z_low1, z_cap, z_t0 = zt(599, 316), zt(577, 262), zt(565, 239), zt(541, 187), zt(543, 198)
for sd, k in (('L', 1), ('R', -1)):
    f = axis_frame(leg(k, RF), (-RAKE, 0, 1))
    h = lambda z: (z - RF) * lean
    mesh_object('Fork slider ' + sd, lathe([(0, h(RF) + .070), (.0245, h(RF) + .070), (.0245, h(z_top) - .040), (.0262, h(z_top) - .036), (.0268, h(z_top) - .006), (.0250, h(z_top)), (.0200, h(z_top) + .002)], 56, f), 'black', steer)
    mesh_object('Fork tube ' + sd, lathe([(.0205, h(z_top) - .01), (.0205, h(z_cap) - .004), (.0190, h(z_cap)), (0, h(z_cap))], 56, f), 'chrome', steer)
    mesh_object('Fork cap ' + sd, merged(lathe([(.0175, h(z_cap) - .001), (.0175, h(z_cap) + .003), (.0155, h(z_cap) + .005), (0, h(z_cap) + .005)], 40, f), lathe([(.0095, h(z_cap) + .004), (.0095, h(z_cap) + .009), (0, h(z_cap) + .009)], 6, f)), 'chrome', steer)
    e_ = Vector((AXLE_X - .003, k * FY, RF))
    fd = (e_ - leg(k, RF + .110)).normalized()
    ff_ = axis_frame(e_, fd)
    lf_ = (e_ - leg(k, RF + .110)).length
    mesh_object('Fork foot ' + sd, lathe([(0, .0270), (.0150, .0250), (.0225, .0160), (.0250, .0040), (.0250, -.030), (.0244, -.044), (.0243, -lf_), (0, -lf_)], 56, ff_), 'black', steer)
    ax_ = axis_frame(Vector((AXLE_X, k * .1190, RF)), (0, k, 0))
    mesh_object('Axle end ' + sd, lathe([(.0165, -.004), (.0165, .0020), (.0140, .0050), (.0070, .0060), (.0060, .0020), (0, .0020)], 30, ax_), 'steel', steer)
    # Yokes grip each tube; the lower one also carries the indicators.
    mesh_object('Lower yoke clamp ' + sd, merged(lathe([(.0208, h(z_low0)), (.0310, h(z_low0)), (.0330, h(z_low0) + .004), (.0330, h(z_low1) - .004), (.0310, h(z_low1)), (.0208, h(z_low1))], 48, f), rbox((.040, .034, .058), .008, Matrix.Translation(leg(k, (z_low0 + z_low1) / 2, -.024) + Vector((0, -k * .010, 0))) @ Matrix.Rotation(-atan(RAKE), 4, 'Y'), 3)), 'black', steer)
    studs('Lower yoke bolts ' + sd, [], k) if 0 else mesh_object('Lower yoke bolts ' + sd, merged(*[lathe(BOLT(.0085), 22, axis_frame(leg(k, z_, .030) + Vector((.004, -k * .020, 0)), (1, 0, .45))) for z_ in (z_low0 + .016, z_low0 + .042)]), 'steel', steer)
    mesh_object('Top yoke clamp ' + sd, lathe([(.0208, h(z_t0) - .012), (.0290, h(z_t0) - .012), (.0315, h(z_t0) - .008), (.0315, h(z_cap) - .008), (.0290, h(z_cap) - .004), (.0208, h(z_cap) - .004)], 48, f), 'silver', steer)
    q0, q1 = P('R', 599.5, 344, -.131), P('R', 609, 361.5, -.131)
    q0.y = q1.y = 0
    down = (q1 - q0).normalized()
    mt = Matrix((Vector((0, k, 0)), Vector((0, k, 0)).cross(down) * -1, down)).transposed().to_4x4()
    for nm, w, dp, y_, m_ in (('Fork reflector', .0300, .0060, .1310, 'amber'), ('Reflector seat', .0330, .0080, .1260, 'black')):
        ob = mesh_object(f'{nm} {sd}', rbox((dp, w, (q1 - q0).length + .012 + (w - .030)), .0016, mt, 2), m_, steer)
        ob.data.transform(Matrix.Translation(((q0.x + q1.x) / 2, k * y_, (q0.z + q1.z) / 2)))
    mesh_object('Reflector stay ' + sd, bar(Vector(((q0.x + q1.x) / 2, k * .122, (q0.z + q1.z) / 2)), leg(k, (q0.z + q1.z) / 2 - .01), .020, .008, .002), 'black', steer)
    studs('Reflector bolt ' + sd, [(W_(k, 612, 368, .1200), .0085)], k, parent=steer)
    mesh_object('Mudguard mount ' + sd, merged(*[rod(W_(k, X, Y, .062), W_(k, X, Y, .0755), .0125, 26) for X, Y in ((610, 309), (616, 327), (597, 337))], bar(W_(k, 612, 312, .070), leg(k, z_top - .02), .030, .020, .006)), 'matte', steer)
    studs('Mudguard mount bolts ' + sd, [(W_(k, X, Y, .0770), .0075) for X, Y in ((610, 309), (616, 327), (597, 337))], k, parent=steer)
mesh_object('Front spindle', rod((AXLE_X, -.110, RF), (AXLE_X, .110, RF), .0085), 'steel', steer)
mesh_object('Wheel spacers', merged(*[lathe([(.0170, 0), (.0170, .030), (0, .030)], 28, axis_frame(Vector((AXLE_X, k * (.0405 if k > 0 else .0645), RF)), (0, k, 0))) for k in (1, -1)]), 'matte', steer)
tilt = Matrix.Rotation(-atan(RAKE), 4, 'Y')
ztop = (z_t0 + z_cap) / 2 - .002
top, low = Vector((fork_x(ztop), 0, ztop)), Vector((fork_x((z_low0 + z_low1) / 2), 0, (z_low0 + z_low1) / 2))
yk = [(fork_x(ztop) + dx, y_) for dx, y_ in ((.030, .096), (.012, .060), (.006, 0), (.012, -.060), (.030, -.096), (.012, -.118), (-.018, -.120), (-.050, -.070), (-.078, -.044), (-.088, 0), (-.078, .044), (-.050, .070), (-.018, .120), (.012, .118))]
mesh_object('Top yoke', prism([(y_, x_ - fork_x(ztop)) for x_, y_ in yk], .022, Matrix((Vector((-RAKE, 0, 1)).normalized(), Vector((0, 1, 0)), Vector((1, 0, RAKE)).normalized())).transposed().to_4x4(), .006), 'silver', steer)
bpy.data.objects['Top yoke'].data.transform(Matrix.Translation(top + Vector((-RAKE, 0, 1)).normalized() * .010))
mesh_object('Lower yoke', merged(rbox((.056, .180, .046), .010, Matrix.Translation(low + Vector((-.012, 0, 0))) @ tilt, 4), rbox((.080, .090, .038), .012, Matrix.Translation(low + Vector((-.038, 0, -.012))) @ tilt, 4)), 'black', steer)
mesh_object('Steering stem', rod(low + Vector((-.055, 0, -.020)), top + Vector((-.055, 0, -.004)), .0150), 'black', steer)
sn = top + Vector((-.055, 0, .012))
mesh_object('Stem nut', merged(lathe([(.0160, -.004), (.0160, .009), (.0140, .013), (0, .014)], 40, axis_frame(sn, (-RAKE, 0, 1)))), 'chrome', steer)
kf = axis_frame(top + Vector((-.020, 0, .008)), (-RAKE, 0, 1))
mesh_object('Ignition lock', lathe([(.0205, -.030), (.0205, .008), (.0185, .010), (.0165, .0095), (0, .0095)], 40, kf), 'black', steer)
mesh_object('Key slot', rbox((.011, .0030, .0010), .0003, kf @ Matrix.Translation((0, 0, .0098))), 'steel', steer)

# Front brake.
cal = lambda pts, face, depth, bev=.004: cut('R', T10(pts), face, depth, -1, bev)
mesh_object('Front caliper', merged(cal([(590.5, 398), (593, 387), (598, 379), (607, 376), (615, 377), (618, 382), (614, 398), (608, 409), (600, 411.5), (592, 408)], .1020, .034, .009), cal([(590.5, 398), (598, 379), (615, 377), (616, 390), (608, 409), (592, 408)], .0500, .012), rbox((.016, .060, .066), .005, Matrix.Translation(P('R', 592.6, 394, -.070)) @ Matrix.Rotation(.12, 4, 'Y'), 3)), 'matte', steer)
mesh_object('Caliper bracket', cal([(611, 371), (618, 372), (626, 390), (630, 404), (621, 402), (612, 386), (607, 377)], .0900, .010), 'black', steer)
studs('Caliper bolts', [(P('R', X, Y, -.0920), .0090) for X, Y in ((622, 393), (616, 374))], -1, 'steel', steer)
cw = side_frame(P('R', 602.5, 394, -.13), -1) @ Matrix.Rotation(radians(62), 4, 'Z')
conform(word('Caliper name', 'NISSIN', .040, .0085, cw, 'band', .0003, 1.0), bpy.data.objects['Front caliper'], (0, -1, 0), .0004)
bpy.data.objects['Caliper name'].parent = steer
bpy.data.objects['Caliper name'].matrix_parent_inverse = steer.matrix_world.inverted()
hose = [P('R', X, Y, y) for X, Y, y in ((604, 380, -.092), (598, 368, -.104), (588, 350, -.108), (578, 328, -.108), (573.5, 312, -.104), (574, 295, -.098), (574, 280, -.090), (570, 269, -.084), (564, 265, -.074), (560, 260, -.060))]
mesh_object('Front brake hose', tube(hose, .0044, 6, n=10), 'rubber', steer)
wire = [P('R', X, Y, y) for X, Y, y in ((636, 408, -.080), (622, 398, -.086), (610, 378, -.098), (596, 358, -.112), (582, 332, -.110), (571.5, 312, -.108), (571.5, 294, -.104), (571, 280, -.096), (569, 268, -.090), (564, 262, -.078))]
mesh_object('Wheel sensor wire', tube(wire, .0026, 6, n=8), 'rubber', steer)
load_part('Front mudguard', ['paint'], steer, keep=1.3)
load_part('Mudguard flap', ['matte'], steer, keep=1.3)
load_part('Mudguard brace', ['matte'], steer, keep=1.3)
for k in (1, -1):
    studs('Flap bolt ' + ('L' if k > 0 else 'R'), [(W_(k, 536.8, 393, .0680) + Vector((.016, 0, 0)), .0070)], k, parent=steer)

# --- Handlebar and controls ---
bars = [(.3080, 0, 1.0370), (.3080, -.058, 1.0370), (.3060, -.078, 1.0400), (.2980, -.100, 1.0560), (.2880, -.126, 1.0790), (.2800, -.150, 1.0890), (.2680, -.180, 1.0920), (.2440, -.230, 1.0920), (.1700, -.378, 1.0870)]
half = smooth_path(bars, 5)
full = [Vector((p.x, -p.y, p.z)) for p in half[:0:-1]] + half
mesh_object('Handlebar', sweep(full, superellipse(.0111, .0111, 2, 20), (0, 0, 1)), 'chrome', steer)
for sd, k in (('L', 1), ('R', -1)):
    r0 = Vector((.3080, k * .0420, 1.0370))
    mesh_object('Bar riser ' + sd, merged(bar(r0 + Vector((.006, 0, -.004)), Vector((fork_x(ztop) - .036, k * .0420, ztop + .010)), .030, .026, .006, (0, 1, 0)), rbox((.044, .026, .036), .008, Matrix.Translation(r0) @ Matrix.Rotation(-.5, 4, 'Y'), 4)), 'silver', steer)
    mesh_object('Riser bolts ' + sd, merged(*[lathe(BOLT(.0068), 20, axis_frame(r0 + Vector((dx, 0, .0185 + dz)), (-.48, 0, .88))) for dx, dz in ((-.022, -.007), (.004, .006))]), 'steel', steer)
    mir = lambda v: Vector((v[0], -k * v[1], v[2]))
    g0, g1 = mir((.2260, -.2660, 1.0908)), mir((.1700, -.3780, 1.0870))
    d_ = grip(sd, k, g0, g1, .0120)
    sw = mir((.2440, -.2320, 1.0912))
    gf = axis_frame(sw, d_)
    mesh_object('Switch block ' + sd, merged(rbox((.050, .060, .044), .013, gf @ Matrix.Translation((0, .000, .004)), 4), lathe([(.0165, .022), (.0225, .024), (.0230, .034), (.0185, .040)], 32, gf)), 'matte', steer)
    mesh_object('Switch buttons ' + sd, merged(*[rbox((.005, .0120, .0095), .0018, Matrix.Translation(sw + Vector((-.0295, k * a, b)))) for a, b in (((.002, .014), (.000, .000), (.004, -.014)) if k > 0 else ((.000, -.012),))]), 'rubber' if k > 0 else 'red', steer)
    lv = [mir(v) for v in ((.2920, -.2020, 1.0760), (.3020, -.2220, 1.0720), (.3060, -.2500, 1.0680), (.3030, -.2800, 1.0660), (.2950, -.3120, 1.0630), (.2840, -.3460, 1.0590), (.2720, -.3720, 1.0530))]
    sm = smooth_path(lv, 6)
    mesh_object('Lever ' + sd, sweep(sm, superellipse(1, 1, 2.6, 14), (0, 0, 1), scale=[(.0085 - .0042 * min(1, i_ / len(sm) * 1.6), .0062 - .0018 * i_ / len(sm)) for i_ in range(len(sm))]), 'alloy', steer)
    mesh_object('Lever ball ' + sd, lathe([(0, -.0085), (.0058, -.0063), (.0085, 0), (.0058, .0063), (0, .0085)], 20, axis_frame(lv[-1] + Vector((-.001, k * .006, -.0005)), (0, 1, 0))), 'alloy', steer)
    pv = mir((.2860, -.2000, 1.0770))
    mesh_object('Lever perch ' + sd, merged(rbox((.034, .044, .022), .007, Matrix.Translation(pv), 3), rod(mir((.2690, -.1780, 1.0920)), mir((.2560, -.2050, 1.0920)), .0175, 28), bar(mir((.2620, -.1920, 1.0900)), pv, .030, .022, .005)), 'black', steer)
    st = [Vector(v) for v in ((.2700, k * .2070, 1.1240), (.2700, k * .2070, 1.1420), (.2690, k * .2090, 1.1490), (.2620, k * .2300, 1.1680), (.2500, k * .2660, 1.2010), (.2420, k * .2900, 1.2230))]
    mesh_object('Mirror stalk ' + sd, tube(st, .0046, 6, n=16), 'chrome', steer)
    mesh_object('Mirror foot ' + sd, lathe([(0, -.022), (.0120, -.020), (.0125, .012), (.0105, .016), (.0100, .040), (.0080, .044), (0, .044)], 24, axis_frame(Vector((.2700, k * .2070, 1.1040)), (0, 0, 1))), 'black', steer)
    mc = Vector((.2390 if k < 0 else .2560, k * .3290, 1.2685 if k < 0 else 1.2570))
    nf = axis_frame(mc, Vector((-1, -k * .06, .02)))
    mesh_object('Mirror shell ' + sd, lathe([(.0500, .0065), (.0545, .0050), (.0555, .0000), (.0535, -.0080), (.0450, -.0170), (.0290, -.0240), (.0120, -.0262), (0, -.0265)], 60, nf), 'chrome', steer)
    mesh_object('Mirror rim ' + sd, lathe([(.0502, .0062), (.0552, .0050), (.0560, .0010), (.0552, -.0010)], 60, nf), 'black', steer)
    mesh_object('Mirror glass ' + sd, lathe([(.0502, .0060), (0, .0060)], 60, nf), 'mirror', steer)
    j0, j1 = st[-1] + (st[-1] - st[-2]).normalized() * -.004, mc + Vector((.022, -k * .004, -.004))
    e_ = mc + Vector((.012, -k * .043, -.030))
    mesh_object('Mirror joint ' + sd, merged(bar(e_, j1, .030, .013, .005, (1, 0, 0)), rod(st[-1], e_, .0080, 20)), 'black', steer)
rs = Vector((.2990, -.1620, 1.1040))
mesh_object('Brake reservoir', merged(fin(-.0225, .0225, 0, .0300, .0300, .008), fin(-.0240, .0240, .0170, .0320, .0070, .008), fin(-.0200, .0200, .0215, .0280, .0020, .007)), 'black', steer)
bpy.data.objects['Brake reservoir'].data.transform(Matrix.Translation(rs))
for nm, pts, r in (('Brake line', [(.300, -.150, 1.080), (.330, -.128, 1.066), (.375, -.105, 1.040), (.410, -.092, 1.000), (.425, -.080, .940), (.420, -.065, .880), (.410, -.050, .840)], .0045),
                   ('Clutch cable', [(.296, .184, 1.074), (.330, .140, 1.052), (.375, .108, 1.022), (.410, .092, .985), (.428, .080, .940), (.424, .068, .890), (.418, .056, .850)], .0052),
                   ('Throttle cable 1', [(.262, -.214, 1.108), (.290, -.196, 1.128), (.330, -.172, 1.124), (.375, -.142, 1.088), (.412, -.118, 1.030), (.436, -.100, .960), (.430, -.080, .890), (.405, -.055, .830)], .0044),
                   ('Throttle cable 2', [(.268, -.206, 1.104), (.296, -.188, 1.118), (.336, -.160, 1.110), (.378, -.130, 1.074), (.410, -.108, 1.018), (.428, -.090, .950), (.418, -.070, .880), (.396, -.050, .830)], .0044),
                   ('Switch wiring', [(.262, .200, 1.074), (.300, .150, 1.054), (.350, .112, 1.030), (.392, .088, .990), (.402, .072, .930)], .0046)):
    mesh_object(nm, tube(pts, r, 8, n=10), 'rubber', steer)

# --- Headlamp, dial, indicators, front plate ---
lc = Vector((.5870, -.001, .9190))
f = axis_frame(lc, (1, 0, -.035))
mesh_object('Headlamp shell', lathe([(0, -.112), (.030, -.110), (.056, -.100), (.0740, -.082), (.0860, -.056), (.0910, -.030), (.0915, -.012), (.0880, -.008)], 112, f), 'cover', steer)
mesh_object('Headlamp ring', lathe([(.0900, -.0170), (.0955, -.0165), (.0970, -.0140), (.0975, .0040), (.0950, .0120), (.0890, .0155), (.0850, .0130), (.0840, .0060)], 128, f), 'chrome', steer)
mesh_object('Headlamp lens', lathe([(.0845, .0085), (.0800, .0120), (.0640, .0180), (.0440, .0215), (.0220, .0232), (0, .0238)], 96, f), 'lens', steer)
mesh_object('Headlamp bowl', lathe([(.0843, .0040), (.0790, -.0060), (.0550, -.016), (0, -.020)], 80, f), 'panel', steer)
lay = f @ Matrix.Translation((0, 0, .004))
mesh_object('Headlamp bezel', lathe([(.0842, .0040), (.0705, .0045), (.0695, -.0040), (.0842, -.0040)], 90, f), 'bezel', steer)


def segment(y0, y1, r, z_, t):
    """A slice of a round lamp between two heights."""
    a = [asin(y0 / r), asin(y1 / r)]
    arc = [(r * cos(t_), r * sin(t_)) for t_ in np.linspace(a[0], a[1], 12)]
    pts = arc + [(-x_, y_) for x_, y_ in arc[::-1]]

    def build(bm):
        lo = [bm.verts.new(lay @ Vector((x_, y_, z_ - t))) for x_, y_ in pts]
        hi = [bm.verts.new(lay @ Vector((x_, y_, z_))) for x_, y_ in pts]
        bm.faces.new(hi)
        for i in range(len(pts)):
            j = (i + 1) % len(pts)
            bm.faces.new((lo[i], lo[j], hi[j], hi[i]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return build


from math import asin
mesh_object('Headlamp cells', merged(segment(.0125, .0460, .0660, .0010, .008), segment(-.0460, -.0125, .0660, .0010, .008), segment(.0510, .0610, .0660, .0030, .006), segment(-.0610, -.0510, .0660, .0030, .006)), 'lampglass', steer)
mesh_object('Headlamp cell lines', merged(*[rbox((.0010, .0320, .0008), 0, lay @ Matrix.Translation((x_, s_ * .0290, .0016))) for s_ in (1, -1) for x_ in (-.044, -.026, -.009, .009, .026, .044)]), 'reflector', steer)
mesh_object('Headlamp bar', rbox((.150, .0230, .008), .003, lay @ Matrix.Translation((0, 0, .0020)), 3), 'bezel', steer)
mesh_object('Headlamp name', merged(rbox((.018, .0022, .0004), 0, lay @ Matrix.Translation((0, -.0680, .0030)))), 'satin', steer)
mesh_object('Lamp brackets', merged(*[bar(Vector((.560, k * .0820, .870)), leg(k, .840, .010), .030, .008, .003, (0, 1, 0)) for k in (1, -1)], rbox((.060, .150, .010), .003, Matrix.Translation((.545, 0, .818)), 3)), 'black', steer)
nd = Vector((-.690, 0, .724)).normalized()
face = P('R', 560.5, 168.5, .0270)
print('DIAL', face)
f = axis_frame(face, nd)
mesh_object('Dial case', lathe([(0, -.0560), (.0400, -.0550), (.0500, -.0480), (.0530, -.0260), (.0545, -.0040)], 80, f), 'black', steer)
mesh_object('Dial ring', lathe([(.0530, -.0160), (.0560, -.0150), (.0568, -.0030), (.0555, .0020), (.0520, .0030), (.0475, -.0030), (.0465, -.0060)], 90, f), 'chrome', steer)
mesh_object('Dial glass', lathe([(.0475, -.0045), (0, -.0045)], 80, f), 'panel', steer)
tf = Matrix((Vector((0, -1, 0)), nd.cross(Vector((0, -1, 0))), nd)).transposed().to_4x4()
tf.translation = face
side_ = [(.020, .046), (.058, .038), (.078, .020), (.084, -.004), (.078, -.030), (.060, -.046), (.020, -.050)]
mesh_object('Dial side panel', merged(rbox((.060, .086, .040), .012, tf @ Matrix.Translation((.054, -.002, -.0290)), 4)), 'black', steer)
mesh_object('Dial side box', rbox((.030, .034, .026), .006, tf @ Matrix.Translation((.090, .006, -.040)), 3), 'matte', steer)
mesh_object('Dial window', rbox((.024, .040, .0006), .0002, tf @ Matrix.Translation((.022, -.014, -.0040))), 'screen', steer)
ticks = []
for i in range(41):
    a = radians(262 - i * 172 / 40)
    l_ = .0065 if i % 5 == 0 else .0030
    ticks.append(bar(tf @ Vector((.0450 * cos(a), .0450 * sin(a), -.0040)), tf @ Vector(((.0450 - l_) * cos(a), (.0450 - l_) * sin(a), -.0040)), .0011 if i % 5 == 0 else .0006, .0004, 0, nd))
mesh_object('Dial marks', merged(*ticks), 'white', steer)
for i in range(9):
    a = radians(262 - i * 172 / 8)
    text_object(f'Dial number {i}', str(i * 20), .0070, tf @ Matrix.Translation((.0335 * cos(a), .0335 * sin(a), -.0040)), 'white', .0002, steer)
text_object('Dial unit', 'km/h', .0060, tf @ Matrix.Translation((-.004, .015, -.0040)), 'white', .0002, steer)
text_object('Dial gear', 'N', .0140, tf @ Matrix.Translation((.022, -.020, -.0035)), 'white', .0002, steer)
nl = radians(258)
mesh_object('Dial needle', merged(bar(tf @ Vector((-.008 * cos(nl), -.008 * sin(nl), -.0030)), tf @ Vector((.0390 * cos(nl), .0390 * sin(nl), -.0030)), .0020, .0008, 0, nd)), 'needle', steer)
mesh_object('Dial hub', lathe([(.0052, -.0040), (.0052, -.0018), (0, -.0015)], 30, f), 'black', steer)
mesh_object('Dial lamps', merged(*[rbox((.0050, .0036, .0004), .0001, tf @ Matrix.Translation((x_, y_, -.0088))) for x_, y_ in ((.066, .030), (.068, .017), (.070, .004), (.071, -.009))]), 'amber', steer)
mesh_object('Dial stay', merged(bar(face - nd * .050, top + Vector((.020, 0, .004)), .060, .014, .004), rbox((.050, .120, .012), .004, Matrix.Translation(face - nd * .060 + Vector((0, -.027, 0))) @ Matrix.Rotation(-.76, 4, 'Y'), 2)), 'black', steer)
for sd, k in (('L', 1), ('R', -1)):
    c = Vector((.5030, k * .1900, .8440))
    f = axis_frame(c, (1, 0, 0))
    mesh_object('Front indicator housing ' + sd, lathe([(0, -.0560), (.0080, -.0540), (.0160, -.0450), (.0225, -.0280), (.0265, -.0080), (.0280, .0040), (.0270, .0050)], 48, f), 'matte', steer)
    mesh_object('Front indicator lens ' + sd, lathe([(.0275, .0040), (.0270, .0080), (.0230, .0110), (.0140, .0130), (0, .0135)], 48, f), 'clear', steer)
    mesh_object('Front indicator core ' + sd, merged(lathe([(.0110, .0128), (.0110, .0140), (.0085, .0142), (.0085, .0130)], 32, f), lathe([(.0050, .0132), (.0050, .0146), (0, .0148)], 24, f)), 'reflector', steer)
    mesh_object('Indicator stem ' + sd, merged(rod((.4800, k * .1780, .8460), (.4700, k * .1100, .8460), .0095, 20), rod((.476, k * .150, .8460), (.472, k * .125, .8460), .0125, 22)), 'black', steer)


BADGE = [(-1, .24), (-.80, .36), (-.42, .47), (0, .52), (.42, .47), (.80, .36), (1, .24), (.90, -.06), (.74, -.26), (.40, -.44), (0, -.56), (-.40, -.44), (-.74, -.26), (-.90, -.06)]


def show_badge(name, fr, w, parent=None, lift=0.):
    """The CB350 H'ness shield: bright rim, black field, two lines of lettering."""
    s_ = w / 2
    body = lambda ring, z0, z1: (lambda bm: _plate(bm, [(s_ * a, s_ * b) for a, b in ring], fr, z0, z1))
    mesh_object(name + ' rim', body(BADGE, lift, lift + .0030), 'silver', parent)
    mesh_object(name + ' field', body(inset(BADGE, .11), lift + .001, lift + .0034), 'plate', parent)
    for t_, body_, wd, cap, dy, m_, ft in (('number', 'CB350', 1.38, .27, .115, 'chrome', 'bold'), ('script', "H'ness", .66, .17, -.170, 'yellow', 'italic')):
        o = word(name + ' ' + t_, body_, wd * s_, cap * s_, fr @ Matrix.Translation((0, dy * s_, lift + .0034)), m_, .0008, 1.0, ft, .02)
        o.parent, o.matrix_parent_inverse = parent, parent.matrix_world.inverted() if parent else Matrix()


def _plate(bm, ring, fr, z0, z1):
    lo = [bm.verts.new(fr @ Vector((a, b, z0))) for a, b in ring]
    hi = [bm.verts.new(fr @ Vector((a * .985, b * .985, z1))) for a, b in ring]
    bm.faces.new(hi)
    bm.faces.new(lo[::-1])
    for i in range(len(ring)):
        j = (i + 1) % len(ring)
        bm.faces.new((lo[i], lo[j], hi[j], hi[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)


a, b = P('F', 401, 275, 0), None
a, b = V('F', 4010, 2750, 0) if 0 else Vector(F.at('F', 4010, 2752, x=.612)), Vector(F.at('F', 4010, 2900, x=.622))
a.y = b.y = -.004
up_ = (a - b).normalized()
nr = Vector((up_.z, 0, -up_.x))
fr = Matrix((up_.cross(nr), up_, nr)).transposed().to_4x4()
fr.translation = (a + b) / 2
mesh_object('Plate front', rbox((.2740, (a - b).length, .0030), .0010, fr), 'plate', steer)
show_badge('Plate front badge', fr, .0850, steer, .0010)
mesh_object('Plate front stay', merged(rbox((.052, .060, .004), .001, Matrix.Translation((.590, 0, .8020)) @ Matrix.Rotation(.1, 4, 'Y'), 1), bar((.575, 0, .803), (.520, 0, .815), .060, .008, .002)), 'black', steer)

# --- Tank, seats, side covers ---
from mathutils.bvhtree import BVHTree as _B


def _sup(cx, cy, a, b, n=2.6, m=30):
    return [(cx + a * copysign(abs(cos(t)) ** (2 / n), cos(t)), cy + b * copysign(abs(sin(t)) ** (2 / n), sin(t))) for t in np.linspace(0, 2 * pi, m, endpoint=False)]


_arc = lambda cx, cy, a, b: [(cx + a * cos(t), cy + b * sin(t)) for t in np.linspace(-pi / 2, pi / 2, 12)]
# The maker's slab-serif capitals, drawn as outlines with their holes; each has its width first.
GLYPHS = [(1.20, [[(0, 0), (.55, 0), (.55, .2), (.44, .2), (.44, .4), (.76, .4), (.76, .2), (.65, .2), (.65, 0), (1.2, 0), (1.2, .2), (1.09, .2), (1.09, .8), (1.2, .8), (1.2, 1), (.65, 1), (.65, .8), (.76, .8), (.76, .6), (.44, .6), (.44, .8), (.55, .8), (.55, 1), (0, 1), (0, .8), (.11, .8), (.11, .2), (0, .2)]]),
          (1.10, [_sup(.55, .5, .55, .51), _sup(.55, .5, .21, .31)]),
          (1.22, [[(0, 0), (.5, 0), (.5, .2), (.38, .2), (.38, .68), (.84, 0), (1.11, 0), (1.11, .8), (1.22, .8), (1.22, 1), (.72, 1), (.72, .8), (.84, .8), (.84, .36), (.42, 1), (0, 1), (0, .8), (.11, .8), (.11, .2), (0, .2)]]),
          (1.12, [[(0, 0)] + _arc(.60, .5, .52, .5) + [(0, 1), (0, .8), (.11, .8), (.11, .2), (0, .2)], [(.43, .2)] + _arc(.56, .5, .22, .3) + [(.43, .8)]]),
          (1.28, [[(0, 0), (.48, 0), (.48, .2), (.37, .2), (.41, .30), (.80, .30), (.84, .2), (.72, .2), (.72, 0), (1.28, 0), (1.28, .2), (1.18, .2), (.84, 1), (.43, 1), (.10, .2), (0, .2)], [(.48, .46), (.74, .46), (.61, .78)]])]
_W = sum(g[0] for g in GLYPHS) + .07 * 4


def honda(name, wide, cap, fr, mat, depth, parent=None):
    """The maker's name on a flat frame, centred."""
    cu = bpy.data.curves.new(name, 'CURVE')
    cu.dimensions, cu.fill_mode, cu.extrude = '2D', 'BOTH', depth / 2
    x_ = 0
    for w, rings in GLYPHS:
        for ring in rings:
            sp = cu.splines.new('POLY')
            sp.points.add(len(ring) - 1)
            for p, (a, b) in zip(sp.points, ring):
                p.co = ((x_ + a - _W / 2) * wide / _W, (b - .5) * cap, 0, 1)
            sp.use_cyclic_u = True
        x_ += w + .07
    tmp = bpy.data.objects.new(name + ' tmp', cu)
    scene.collection.objects.link(tmp)
    bpy.context.view_layer.update()
    me = bpy.data.meshes.new_from_object(tmp.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(tmp)
    bpy.data.curves.remove(cu)
    me.transform(fr @ Matrix.Translation((0, 0, depth / 2)))
    me.materials.clear()
    me.materials.append(M[mat])
    return link(bpy.data.objects.new(name, me), parent)


def meets(ob):
    return _B.FromPolygons([ob.matrix_world @ v.co for v in ob.data.vertices], [list(p.vertices) for p in ob.data.polygons])


def on_side(tree, x, z, k):
    """The point and normal of a side surface."""
    hit, nn, _, _ = tree.ray_cast(Vector((x, k * .5, z)), Vector((0, -k, 0)))
    return hit, nn


def upright(p, n):
    """A frame on a surface: x to the reader's right, y up, z outwards."""
    n = n.normalized()
    r_ = Vector((0, 0, 1)).cross(n).normalized()
    f_ = Matrix((r_, n.cross(r_), n)).transposed().to_4x4()
    f_.translation = p
    return f_


tank = load_part('Tank', ['paint'], keep=1.2)
tt = meets(tank)
nb = P('R', 470.5, 236, -.186)
for sd, k in (('L', 1), ('R', -1)):
    fr = upright(Vector((nb.x, k * .25, nb.z)), Vector((0, k, 0)))
    bx = [(-.0915, -.0125), (-.0905, -.0165), (.0905, -.0165), (.0925, -.0125), (.0800, .0165), (-.0900, .0165), (-.0915, .0125), (-.0860, .0085), (-.0860, -.0085)]
    lettering('Tank badge ' + sd, [[[(nb.x - k * a, nb.z + b) for a, b in bx]]], k, 'ink', tank, .0004, .0024, .006)
    conform(honda('Tank name ' + sd, .1720, .0250, fr, 'badge', .0016), tank, (0, k, 0), .0030)
cx = P('R', 471, 192, 0).x
hit, nn, _, _ = tt.ray_cast(Vector((cx, 0, 1.3)), Vector((0, 0, -1)))
f = axis_frame(hit - Vector((0, 0, .0030)), Vector((nn.x, 0, nn.z)))
mesh_object('Fuel cap', lathe([(.0480, -.004), (.0485, .0060), (.0465, .0100), (.0400, .0125), (.0300, .0150), (.0215, .0170), (.0195, .0215), (.0165, .0235), (0, .0240)], 72, f), 'chrome')
mesh_object('Fuel cap grip', merged(rbox((.046, .017, .010), .005, f @ Matrix.Translation((0, 0, .0225)), 3)), 'chrome')
hit, nn, _, _ = tt.ray_cast(Vector((.092, 0, 1.3)), Vector((0, 0, -1)))
tl = axis_frame(hit + Vector((0, 0, .0004)), nn)
mesh_object('Tank label print', merged(*[rbox((.0011, w_, .0002), 0, tl @ Matrix.Translation((x_, y_, .0004))) for x_, y_, w_ in ((-.0045, -.004, .042), (-.0022, 0, .050), (.0001, -.002, .046), (.0024, .001, .048), (.0047, -.006, .034))]), 'ink')
mesh_object('Tank label', rbox((.014, .058, .0006), .0002, axis_frame(hit + Vector((0, 0, .0004)), nn)), 'white')
load_part('Rider seat', ['seat'], keep=1.6)
ps = load_part('Pillion seat', ['seat'], keep=1.6)
fr = Matrix((Vector((0, -1, 0)), Vector((0, 0, 1)), Vector((-1, 0, 0)))).transposed().to_4x4()
fr.translation = Vector((-1.0, 0, F.at('B', 3985, 2710, x=-.825)[2]))
conform(honda('Seat name', .1080, .0165, fr, 'white', .0008), ps, (-1, 0, 0), .0004)
for sd, k in (('L', 1), ('R', -1)):
    sc_ = load_part('Side cover ' + sd, ['paint'], keep=1.6)
    st_ = meets(sc_)
    c = P('R', 310, 303.2, -.172)
    p_, n_ = on_side(st_, c.x, c.z, k)
    show_badge('Side badge ' + sd, upright(p_ + n_ * .0006, n_), .1130)
    c = P('R', 337.5, 337, -.165) if k < 0 else P('L', 463.5, 343.5, .165)
    p_, n_ = on_side(st_, c.x, c.z, k)
    r_ = .0085 if k < 0 else .0140
    mesh_object('Cover lock ' + sd, lathe([(r_, -.010), (r_, .0014), (r_ * .85, .0030), (r_ * .45, .0030), (r_ * .40, .0010), (0, .0010)], 40, axis_frame(p_, Vector((0, k, 0)))), 'steel')

# --- Tail ---
load_part('Rear mudguard', ['paint'], keep=1.3)
rail = [P('R', X, Y, y) for X, Y, y in ((206, 273.5, -.138), (185, 272, -.138), (165, 270.2, -.136), (148, 268.2, -.130), (136, 265, -.123), (128.5, 259, -.116), (124.5, 251, -.111), (120.5, 238, -.103))]
tp_ = Vector(F.at('B', 3980, 2475, x=-.859))
rail += [Vector((-.8560, -.0920, tp_.z - .034)), Vector((-.8585, -.0850, tp_.z - .013)), Vector((-.8600, -.0690, tp_.z - .001)), Vector((-.8600, -.0400, tp_.z)), Vector((-.8600, -.0130, tp_.z))]
rail = rail + [Vector((p.x, -p.y, p.z)) for p in rail[::-1]]
rl = smooth_path(rail, 6)
ups = [Vector((0, 1, 0))]
for i in range(1, len(rl)):
    t_ = (rl[min(i + 1, len(rl) - 1)] - rl[i - 1]).normalized()
    ups.append((ups[-1] - t_ * ups[-1].dot(t_)).normalized())
mesh_object('Grab rail', sweep(rl, superellipse(.0095, .0095, 2, 20), ups), 'cover')
lz = F.at('B', 3985, 3110, x=-1.030)[2]
wing = [(-.0825, .010), (-.0800, .022), (-.060, .035), (-.030, .044), (0, .046), (.030, .044), (.060, .035), (.0800, .022), (.0825, .010), (.0820, -.012), (.0760, -.022), (.040, -.027), (-.040, -.027), (-.0760, -.022), (-.0820, -.012)]


def lampbody(name, levels, mat, z0):
    """A lamp outline swept along x through (x, scale, z shift) levels."""
    def build(bm):
        ring = [(p[0], p[1]) for p in smooth_path([(a, b, 0) for a, b in wing], 3)]
        rows = [[bm.verts.new((x_, a * s_, z0 + dz + b * s_ * q)) for a, b in ring] for x_, s_, q, dz in levels]
        n = len(rows[0])
        for a, b in zip(rows, rows[1:]):
            for i in range(n):
                bm.faces.new((a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]))
        bm.faces.new(rows[0])
        bm.faces.new(rows[-1][::-1])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return mesh_object(name, build, mat, sharp=50)


lampbody('Tail lamp body', [(-.9150, .30, .8, .006), (-.9250, .55, .9, .005), (-.9420, .78, .95, .003), (-.9650, .94, 1, .001), (-.9920, 1.0, 1, 0), (-.9960, 1.0, 1, 0)], 'chrome', lz)
lampbody('Tail lamp', [(-.9960, .985, .98, 0), (-1.0170, .965, .95, 0), (-1.0240, .92, .90, 0), (-1.0260, .86, .82, 0)], 'smoke', lz)
f = axis_frame(Vector((-1.0240, 0, lz - .003)), (-1, 0, 0))
mesh_object('Tail lamp eye', lathe([(.0350, -.010), (.0350, .0100), (.0330, .0140), (.0300, .0150), (.0285, .0130), (.0180, .0170), (0, .0185)], 60, f), 'smoke')
mesh_object('Tail lamp rings', merged(*[lathe([(r_ - .0010, .0140 + .0030 * (1 - r_ / .03)), (r_, .0156 + .0030 * (1 - r_ / .03)), (r_ + .0010, .0140 + .0030 * (1 - r_ / .03))], 50, f) for r_ in (.010, .017, .024)]), 'tail')
mesh_object('Tail lamp cells', merged(*[rbox((.0008, .0036, .0036), .0001, Matrix.Translation((-1.0262, s_ * (.040 + .0056 * i), lz + .014 - .0056 * j))) for s_ in (1, -1) for i in range(6) for j in range(5)]), 'tail')
mesh_object('Tail lamp neck', merged(rbox((.070, .078, .030), .010, Matrix.Translation((-.945, 0, lz - .030)) @ Matrix.Rotation(-.5, 4, 'Y'), 3)), 'black')
hd = T10([(47, 292.5), (50, 287), (66, 284), (86, 279), (93, 281), (88, 290), (76, 301), (68, 300), (60, 296)])
mesh_object('Number lamp hood', merged(slab(F.s('R', -.045, hd), .0480, .0960, 1, .008)), 'matte')
hg = T10([(62, 311), (68, 309), (86, 300), (90, 306), (72, 314), (64, 325), (57, 337), (47, 352), (41.5, 354.5), (39.5, 350), (48, 337), (56, 321)])
mesh_object('Plate hanger', slab(F.s('R', -.040, hg), .0580, .1160, 1, .006), 'matte')
for sd, k in (('L', 1), ('R', -1)):
    c = Vector((-.9900, k * .1310, F.at('B', 4500, 3158, x=-.99)[2]))
    f = axis_frame(c, (-1, 0, 0))
    mesh_object('Rear indicator housing ' + sd, lathe([(0, -.0660), (.0080, -.0640), (.0160, -.0540), (.0230, -.0340), (.0275, -.0100), (.0290, .0040), (.0280, .0050)], 48, f), 'matte')
    mesh_object('Rear indicator lens ' + sd, lathe([(.0285, .0040), (.0280, .0080), (.0240, .0110), (.0140, .0130), (0, .0135)], 48, f), 'clear')
    mesh_object('Rear indicator core ' + sd, merged(lathe([(.0110, .0128), (.0110, .0140), (.0085, .0142), (.0085, .0130)], 32, f), lathe([(.0050, .0132), (.0050, .0146), (0, .0148)], 24, f)), 'reflector')
    mesh_object('Rear indicator stem ' + sd, merged(rod(c + Vector((.028, -k * .010, 0)), Vector((-.945, k * .030, c.z + .004)), .0095, 20), rod(c + Vector((.026, -k * .024, 0)), c + Vector((.034, -k * .060, .002)), .0125, 22)), 'black')
c4 = [F.meet(('B', a * 10, b * 10), ('LB', 10 * (160 + X_ / 2.9), 10 * (69 + Y_ / 2.9)))[0] for a, b, X_, Y_ in ((357, 366, 1390, 810), (444, 366, 1550, 790), (357, 403, 1440, 915), (444, 403, 1595, 885))]
print('PLATE', [p.round(3).tolist() for p in c4])
a, b = (Vector(c4[0]) + Vector(c4[1])) / 2, (Vector(c4[2]) + Vector(c4[3])) / 2
a.y = b.y = 0
up_ = (a - b).normalized()
nr = Vector((-up_.z, 0, up_.x))
fr = Matrix((up_.cross(nr), up_, nr)).transposed().to_4x4()
fr.translation = (a + b) / 2
mesh_object('Plate rear', rbox((.2180, (a - b).length, .0030), .0010, fr), 'plate')
show_badge('Plate rear badge', fr, .1400, None, .0010)
rf = Vector(F.at('B', 4010, 4110, x=b.x - .008))
mesh_object('Rear reflector', rbox((.0060, .0880, .0330), .002, Matrix.Translation(rf), 2), 'tail')
mesh_object('Rear reflector seat', rbox((.0060, .0920, .0380), .002, Matrix.Translation(rf + Vector((.004, 0, 0))), 2), 'black')

# --- Frame ---
for sd, k in (('L', 1), ('R', -1)):
    mesh_object('Seat rail ' + sd, tube([W_(k, X, Y, y) for X, Y, y in ((352, 281, .100), (320, 281, .122), (270, 281, .130), (240, 279.5, .130), (215, 276.5, .128), (190, 273.5, .122), (165, 270.5, .118))], .0135, 6, n=20), 'frame')
    rp = T10([(222, 270), (244, 274), (250, 284), (246, 293), (236, 296), (226, 281), (206, 279), (196, 276), (198, 270)])
    mesh_object('Seat rail plate ' + sd, slab(F.s('R', -.128, rp), .1310, .010, k, .003), 'frame')
    studs('Seat rail bolts ' + sd, [(W_(k, X, Y, .1330), .0085) for X, Y in ((215.5, 277.5), (206.5, 275.5))], k, 'black')
    mesh_object('Rail bolts ' + sd, merged(*[rod(W_(k, X, Y, .110), W_(k, X, Y, .1430), .0100, 22) for X, Y in ((152, 269.5), (206, 274.5))]), 'black')
    mesh_object('Rear tube ' + sd, tube([W_(k, X, Y, y) for X, Y, y in ((240, 281, .134), (248, 298, .136), (258, 319, .138), (267, 331, .138), (274, 339, .138), (285, 344.5, .137), (300, 348.5, .135), (320, 352, .132), (340, 354, .128), (352, 354, .126))], .0125, 6, n=20), 'frame')
    mesh_object('Rear stay ' + sd, bar(W_(k, 280, 344, .122), W_(k, 281, 386, .118), .020, .010, .003, (0, 1, 0)), 'frame')
    mesh_object('Middle tube ' + sd, tube([W_(k, X, Y, y) for X, Y, y in ((366, 280, .098), (363, 300, .108), (359, 330, .112), (354, 355, .114), (350, 385, .114), (349, 405, .114))], .0135, 6, n=20), 'frame')
    dt = [Vector((fork_x(.80) - .098, k * .030, .772)), W_(k, 522, 285, .040), W_(k, 512, 320, .046), W_(k, 503, 360, .052), W_(k, 494, 400, .060), W_(k, 487, 425, .070), W_(k, 476, 442, .082), W_(k, 460, 447.5, .090), W_(k, 420, 448, .094), W_(k, 380, 447, .098), W_(k, 352, 438, .104), W_(k, 347, 420, .110)]
    mesh_object('Cradle tube ' + sd, tube(dt, .0140, 6, n=20), 'frame')
    mesh_object('Top tube ' + sd, tube([Vector((fork_x(.90) - .085, k * .020, .895)), Vector((.250, k * .060, .815)), Vector((.05, k * .085, .775)), Vector((-.10, k * .095, .755)), W_(k, 366, 280, .098)], .0135, 5, n=18), 'frame')
    mesh_object('Head brace ' + sd, tube([Vector((fork_x(.84) - .100, k * .030, .800)), Vector((.300, k * .046, .768)), Vector((.200, k * .066, .775))], .0105, 5, n=16), 'frame')
    em = T10([(498, 363), (488, 366), (478, 372), (478, 384), (486, 396), (494, 400), (500, 380)])
    mesh_object('Engine mount plate ' + sd, slab(F.s('R', -.070, em), .0740, .006, k, .002), 'frame')
    studs('Engine mount bolts ' + sd, [(W_(k, X, Y, .0760), .0090) for X, Y in ((484, 376), (488, 390))], k, 'black')
    hm = T10([(408, 262), (418, 262), (432, 290), (436, 300), (424, 303), (410, 285)]) if 0 else None
    mesh_object('Head mount ' + sd, bar(W_(k, 452, 284, .050), W_(k, 470, 276, .056), .024, .010, .003, (0, 1, 0)), 'frame')
    # Horns, one each side of the cylinder head.
    hc = Vector((.3500, k * .1100, .6740))
    hf = axis_frame(hc, (1, k * .18, .10))
    mesh_object('Horn body ' + sd, lathe([(0, -.044), (.016, -.042), (.024, -.026), (.040, -.020), (.0450, -.010), (.0450, .004)], 48, hf), 'black')
    mesh_object('Horn ring ' + sd, lathe([(.0445, -.006), (.0485, -.004), (.0490, .006), (.0465, .0100), (.0400, .0100), (.0385, .0060)], 64, hf), 'chrome')
    mesh_object('Horn face ' + sd, lathe([(.0395, .0050), (.0200, .0050)], 48, hf), 'ink')
    mesh_object('Horn cap ' + sd, merged(lathe([(.0290, .004), (.0290, .0120), (.0255, .0150), (0, .0165)], 48, hf), *[bar(hf @ Vector((.022 * cos(a), .022 * sin(a), .0075)), hf @ Vector((.041 * cos(a), .041 * sin(a), .0075)), .0070, .003, .001, hf.to_3x3().col[2]) for a in np.linspace(0, 2 * pi, 7)[:-1]]), 'chrome')
    mesh_object('Horn stay ' + sd, bar(hc + Vector((-.030, -k * .010, 0)), W_(k, 516, 305, .046), .024, .005, .001, (0, 0, 1)), 'black')
hs0, hs1 = low + Vector((-.055, 0, .026)), top + Vector((-.055, 0, -.018))
mesh_object('Headstock', rod(hs0, hs1, .0280, 32), 'frame')
mesh_object('Backbone', bar(hs1 + Vector((-.030, 0, -.050)), (.050, 0, .800), .050, .060, .008), 'frame')
mesh_object('Frame cross tubes', merged(rod((-.420, -.130, .745), (-.420, .130, .745), .012), rod((-.130, -.120, .620), (-.130, .120, .620), .012), rod((-.182, -.118, .396), (-.182, .118, .396), .0150), rod((-.180, -.104, .300), (-.180, .104, .300), .013), rod((.240, -.068, .300), (.240, .068, .300), .012), rod((-.640, -.120, .775), (-.640, .120, .775), .010)), 'frame')
mesh_object('Harness cover', slab([(.338, .880), (.352, .800), (.340, .765), (.300, .775), (.288, .830), (.305, .880)], .036, .072, 1, .008), 'matte')
bb = T10([(256, 290), (352, 290), (352, 335), (345, 347), (335, 350), (300, 346), (275, 336)])
mesh_object('Battery box', slab(F.s('R', -.110, bb), .108, .216, 1, .010), 'matte')
tr_ = T10([(140, 262.5), (228, 272), (250, 280), (340, 280), (340, 284), (250, 285), (222, 277), (180, 272), (140, 268)])
mesh_object('Under-seat tray', slab(F.s('R', 0, tr_), .098, .196, 1, .004), 'matte')
ig = T10([(262, 330), (290, 335), (320, 352), (352, 366), (352, 395), (300, 396), (286, 378), (278, 352)])
mesh_object('Inner mudguard', slab(F.s('R', 0, ig), .080, .160, 1, .008), 'matte')

# --- Swinging arm, shocks, stands, saree guard ---
for sd, k in (('L', 1), ('R', -1)):
    a = [Vector((x, k * y, z)) for x, y, z in ((-.7900, .1250, .3220), (-.7000, .1250, .3300), (-.5600, .1240, .3480), (-.4200, .1190, .3680), (-.3000, .1080, .3830), (-.1900, .1000, .3950))]
    mesh_object('Swinging arm ' + sd, sweep(smooth_path(a, 5), superellipse(.0150, .0275, 7, 28), (0, 0, 1)), 'frame', sharp=30)
    ax_ = axis_frame(Vector((-AXLE_X, k * .1410, RR)), (0, k, 0))
    ad = [(-AXLE_X + a_, RR + b_) for a_, b_ in ((-.075, .008), (-.075, -.010), (-.050, -.016), (.015, -.024), (.028, 0), (.015, .024), (-.045, .014))]
    mesh_object('Axle plate ' + sd, slab(ad, .1440, .0040, k, .001), 'alloy')
    mesh_object('Axle nut ' + sd, merged(lathe([(.0165, 0), (.0165, .0040), (0, .0040)], 36, ax_), lathe([(.0140, .002), (.0140, .0130), (.0120, .0150), (0, .0150)], 6, ax_)), 'steel')
    mesh_object('Chain adjuster ' + sd, merged(rod((-.785, k * .1300, .3300), (-.812, k * .1300, .3290), .0036, 12), rod((-.800, k * .1300, .3295), (-.806, k * .1300, .3293), .0070, 6)), 'steel')
    s0, s1 = P('L', 608.5, 390, .152), P('L', 570.7, 285, .150)
    s0, s1 = Vector((s0.x, k * .1520, s0.z)), Vector((s1.x, k * .1500, s1.z))
    d_ = s1 - s0
    L = d_.length
    g = axis_frame(s0, d_)
    mesh_object('Shock eye ' + sd, merged(rod(s1 - Vector((0, k * .015, 0)), s1 + Vector((0, k * .0150, 0)), .0215, 36), lathe([(.0130, L * .885), (.0165, L * .89), (.0165, L * .955), (0, L * .955)], 30, g)), 'alloy')
    studs('Shock top bolts ' + sd, [(s1 + Vector((0, k * .0170, 0)), .0135)], k, 'black')
    mesh_object('Shock clevis ' + sd, merged(*[bar(g @ Vector((0, s_ * .0110, -.006)), g @ Vector((0, s_ * .0110, L * .13)), .032, .008, .003, (0, 1, 0)) for s_ in (1, -1)]), 'chrome')
    studs('Shock lower bolts ' + sd, [(s0 + Vector((0, k * .0165, 0)), .0115)], k)
    mesh_object('Shock mount ' + sd, merged(rod(s0 - Vector((0, k * .040, 0)), s0 + Vector((0, k * .014, 0)), .0110, 24), bar(s0 - Vector((0, k * .030, 0)), Vector((s0.x + .004, k * .122, .345)), .030, .014, .004)), 'frame')
    mesh_object('Shock body ' + sd, lathe([(0, L * .10), (.0190, L * .10), (.0195, L * .23), (.0165, L * .235), (.0165, L * .60), (.0125, L * .61), (0, L * .61)], 40, g), 'chrome')
    mesh_object('Shock seat ' + sd, lathe([(.0170, L * .215), (.0330, L * .220), (.0335, L * .232), (.0170, L * .240)], 44, g), 'chrome')
    mesh_object('Shock rod ' + sd, rod(g @ Vector((0, 0, L * .58)), g @ Vector((0, 0, L * .88)), .0070, 22), 'chrome')
    mesh_object('Shock sleeve ' + sd, lathe([(.0315, L * .800), (.0335, L * .803), (.0335, L * .892), (.0310, L * .902), (.0180, L * .915), (0, L * .915)], 48, g), 'chrome')
    mesh_object('Shock bump stop ' + sd, lathe([(.0075, L * .66), (.0150, L * .665), (.0160, L * .80), (0, L * .80)], 32, g), 'rubber')
    mesh_object('Shock spring ' + sd, coil(g @ Vector((0, 0, L * .242)), g @ Vector((0, 0, L * .805)), .0285, .0043, 11.5, .78), 'spring')
mesh_object('Rear spindle', rod((-AXLE_X, -.142, RR), (-AXLE_X, .142, RR), .0085), 'steel')
mesh_object('Rear spacers', merged(rod((-AXLE_X, -.112, RR), (-AXLE_X, -.056, RR), .0165, 24), rod((-AXLE_X, .1020, RR), (-AXLE_X, .112, RR), .0165, 24)), 'alloy')
mesh_object('Swinging arm bridge', rod((-.300, -.108, .383), (-.300, .108, .383), .0190, 26), 'frame')
G3 = lambda *p: [Vector(v) for v in p]
hoop = G3((-.7480, .1826, .4664), (-.7380, .1800, .4900), (-.7050, .1620, .5750), (-.6720, .1445, .6540), (-.6750, .1410, .6680), (-.6900, .1380, .6720), (-.7656, .1330, .6750), (-.8300, .1360, .6560), (-.8950, .1420, .6180), (-.9569, .1480, .5690), (-1.0050, .1420, .5050), (-1.0340, .1360, .4500), (-1.0360, .1350, .4280), (-1.0160, .1400, .4080), (-.9695, .1450, .3950), (-.8450, .2780, .3970), (-.8180, .2905, .3990), (-.7900, .2915, .3990), (-.4900, .2840, .3990), (-.4620, .2740, .3990), (-.4550, .2500, .3990), (-.4550, .1650, .3980))
mesh_object('Saree guard hoop', tube(hoop, .0050, 6, n=14), 'cover')
shelf = G3((-.7480, .1826, .4664), (-.7550, .1840, .4560), (-.7800, .1780, .4500), (-.9000, .1560, .4490), (-1.0330, .1370, .4490))
mid = G3((-.7421, .1302, .7413), (-.7480, .1320, .7100), (-.7650, .1340, .6750), (-.8000, .1420, .5800), (-.8300, .1500, .5000), (-.8493, .1640, .4500))
mesh_object('Saree guard bars', merged(tube(shelf, .0045, 6, n=12), tube(mid, .0045, 6, n=12), *[tube(G3(p, q), .0035, 2, n=10) for p, q in (((-.6870, .1520, .6180), (-.8950, .1420, .6180)), ((-.7800, .1390, .5690), (-.9569, .1480, .5690)), ((-.7170, .1690, .5400), (-.9820, .1450, .5400)), ((-.7300, .1760, .5030), (-1.0060, .1420, .5030)))]), 'cover')
rung = lambda y: tube(G3((-.9695 + (y - .1450) * .93, y, .3965), (-.4560, y, .3985)), .0040, 2, n=10)
mesh_object('Saree guard step', merged(*[rung(y) for y in (.1780, .2160, .2540)], rod((-.560, .1300, .3985), (-.560, .2860, .3985), .0040, 12)), 'cover')
mesh_object('Saree guard mounts', merged(bar((-.7421, .1200, .7450), (-.7440, .1310, .7250), .020, .008, .002, (0, 1, 0)), rod((-.7421, .100, .7430), (-.7421, .136, .7430), .0095, 20), bar((-.4550, .1700, .3980), (-.4550, .1100, .3780), .022, .006, .002, (0, 0, 1))), 'cover')
st = [P('L', X, Y, y) for X, Y, y in ((465, 440, .128), (500, 446, .150), (540, 446, .172), (566, 447, .186))]
mesh_object('Side stand', merged(tube(st, .0090, 5, n=16), rbox((.030, .030, .018), .005, Matrix.Translation(st[-1]), 2), rbox((.040, .024, .040), .006, Matrix.Translation(P('L', 466, 437, .124)), 3)), 'black')
cs = lambda k: [Vector((x, k * y, z)) for x, y, z in ((-.2200, .070, .2450), (-.3200, .090, .2300), (-.4600, .118, .2250), (-.5350, .134, .2150))]
mesh_object('Centre stand', merged(tube(cs(1), .0110, 5, n=16), tube(cs(-1), .0110, 5, n=16), rod((-.330, -.092, .2290), (-.330, .092, .2290), .0090, 18), *[rbox((.046, .034, .014), .004, Matrix.Translation(cs(k)[-1] + Vector((-.006, 0, -.008))) @ Matrix.Rotation(-.5, 4, 'Y'), 2) for k in (1, -1)], tube([cs(1)[-1], Vector((-.548, .150, .250)), Vector((-.522, .186, .290)), Vector((-.515, .205, .306))], .0070, 5, n=12)), 'black')
mesh_object('Stand spring', coil(P('L', 480, 446, .140), P('L', 548, 443, .150), .0060, .0015, 22), 'steel')
mesh_object('Stand bracket', merged(rbox((.070, .190, .030), .006, Matrix.Translation((-.205, 0, .258)), 2), rbox((.110, .012, .080), .004, Matrix.Translation((-.180, .108, .300)), 2), rbox((.110, .012, .080), .004, Matrix.Translation((-.180, -.108, .300)), 2)), 'frame')

# --- Footrests ---
for sd, k in (('L', 1), ('R', -1)):
    load_part('Footrest hanger ' + sd, ['alloy'], keep=1.6)
    pc = W_(k, 349, 397.5, .1720)
    mesh_object('Pivot cap ' + sd, lathe([(.0215, -.006), (.0215, .0004), (.0195, .0016), (0, .0016)], 48, axis_frame(pc, (0, k, 0))), 'black')
    studs('Hanger bolts ' + sd, [(W_(k, X, Y, .1690), r) for X, Y, r in ((338, 425.5, .0125), (356.5, 429.5, .0105), (252, 397, .0080))], k, washer='alloy')
    mesh_object('Hanger lower lug ' + sd, merged(rod(W_(k, 338, 425.5, .120), W_(k, 338, 425.5, .1670), .0170, 30), bar(W_(k, 338, 425.5, .158), W_(k, 342, 416, .158), .030, .014, .004, (0, k, 0))), 'alloy')
    # The pillion peg, folded up against its hanger.
    q0, q1 = W_(k, 262, 398, .182), W_(k, 238, 367, .224)
    mesh_object('Pillion peg ' + sd, merged(tube([q0 + Vector((-.030, 0, .000)), q0.lerp(q1, .55) + Vector((-.030, 0, .004)), q1 + Vector((-.012, 0, .004)), q1 + Vector((.004, 0, 0)), q0.lerp(q1, .5) + Vector((.006, 0, 0)), q0 + Vector((.004, 0, 0))], .0062, 5, n=14), bar(q0 + Vector((.010, k * .004, .004)), q0.lerp(q1, .66) + Vector((.014, k * .002, .002)), .026, .011, .003, (0, k, 0)), rbox((.050, .034, .024), .006, Matrix.Translation(q0 + Vector((-.010, -k * .010, -.006))), 3)), 'alloy')
    jr = Vector((-.1080, k * .1780, .3080))
    mesh_object('Rider peg joint ' + sd, merged(rbox((.034, .040, .034), .008, Matrix.Translation(jr), 3), bar(jr + Vector((0, -k * .070, -.010)), jr, .030, .016, .004, (0, 0, 1))), 'black')
    rp = Vector((-.1080, k * .2540, .3180))
    mesh_object('Rider peg ' + sd, merged(rbox((.034, .118, .012), .005, Matrix.Translation(rp + Vector((0, 0, .004))) @ Matrix.Rotation(k * .06, 4, 'X'), 3), *[rbox((.026, .005, .005), .001, Matrix.Translation(rp + Vector((0, k * (-.048 + .012 * i), .0115 + .06 * (-.048 + .012 * i)))) @ Matrix.Rotation(k * .06, 4, 'X')) for i in range(9)]), 'rubber')
    mesh_object('Rider peg base ' + sd, merged(rbox((.030, .116, .014), .005, Matrix.Translation(rp + Vector((0, 0, -.008))) @ Matrix.Rotation(k * .06, 4, 'X'), 3)), 'alloy')
    mesh_object('Rider peg feeler ' + sd, rod(rp + Vector((0, k * .030, -.032)), rp + Vector((0, k * .034, -.010)), .0055, 14), 'steel')

# --- Engine ---
load_part('Engine case', ['iron'], keep=1.4)
load_part('Clutch cover', ['gloss'], keep=1.6)
load_part('Alternator cover', ['engine'], keep=1.6)
load_part('Sprocket cover', ['engine'], keep=1.6)
for sd, k, cx, cz, y_ in (('R', -1, F.CX, F.CZ, .1620), ('L', 1, F.AX, F.AZ, .1470)):
    c = Vector((cx, k * y_, cz))
    f = axis_frame(c, (0, k, 0))
    fr = side_frame(c, k)
    mesh_object('Chrome cover ' + sd, lathe([(.0660, -.004), (.0660, .0030), (.0630, .0070), (.0540, .0105), (.0300, .0135), (0, .0145)], 90, f), 'chrome')
    pl_ = [tuple(p) for p in stadium(.0170, .0580)] if 0 else [(sx * .0310 + .0050 * cos(t), sy * .0040 + .0050 * sin(t)) for sx, sy, t0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)) for t in np.radians(np.linspace(t0, t0 + 90, 6))]
    mesh_object('Cover plate ' + sd, lambda bm: _plate(bm, pl_, fr, .010, .0162), 'ink')
    honda('Cover name ' + sd, .0560, .0085, fr @ Matrix.Translation((0, 0, .0162)), 'badge', .0006)
    mesh_object('Chrome cover screws ' + sd, merged(*[lathe([(.0095, -.002), (.0095, .0035), (.0075, .0050), (.0045, .0050), (.0040, .0025), (0, .0025)], 26, f @ Matrix.Translation(f.inverted() @ (c + Vector((-k * .050 * sin(t), 0, .050 * cos(t)))) + Vector((0, 0, .0085)))) for t in (0, 2 * pi / 3, -2 * pi / 3)]), 'steel')
c2 = lambda a, b: (3960 + (a - 1460) / .428, 3975 + (b - 470) / .428)
studs('Right cover bolts', [(V('R', *c2(a, b), -.1350), .0066) for a, b in ((1418, 325), (1503, 330), (1345, 375), (1320, 468), (1412, 598), (1495, 607), (1590, 607), (1675, 605), (1762, 590), (1826, 465), (1822, 530), (1595, 352), (1677, 372), (1757, 405))], -1)
studs('Boss bolts', [(V('R', *c2(a, b), -.1560), .0064) for a, b in ((1667, 410), (1743, 462), (1737, 345))], -1)
mesh_object('Boss cap', lathe([(.0240, -.004), (.0240, .0020), (.0220, .0036), (0, .0036)], 50, axis_frame(Vector((F.BX, -.1560, F.BZ)), (0, -1, 0))), 'gloss')
studs('Left cover bolts', [(P('L', X, Y, .1240), .0068) for X, Y in ((321, 392), (340, 379.5), (318, 415), (337, 427), (363, 371.5), (384, 425), (399, 398), (381, 384), (361, 433), (383, 437))], 1)
studs('Sprocket cover bolts', [(P('L', X, Y, .1350), .0060) for X, Y in ((422, 379), (438, 380), (398, 407), (400, 383))], 1)
xa, xb = P('R', 409, 314, -.085).x, P('R', 481, 314, -.085).x
xm = (xa + xb) / 2
zf = lambda v: P('R', 445, v, -.085).z
heads = [(zf(v), (xb - xa) / 2, .0880) for v in (302, 308, 314, 320, 326)]
mesh_object('Head fins', merged(*[fin(xm - hx, xm + hx, z_, hy, .0032, .022) for z_, hx, hy in heads]), 'iron', sharp=30)
mesh_object('Head fin edges', merged(*[(lambda z_, hx, hy: (lambda bm: [bmesh.ops.delete(bm, geom=[f_ for f_ in bm.faces if abs(f_.normal.z) > .5], context='FACES') for _ in [fin(xm - hx - .0006, xm + hx + .0006, z_, hy + .0006, .0026, .022)(bm), bm.normal_update()][:1]]))(z_, hx, hy) for z_, hx, hy in heads]), 'alloy', sharp=30)
bar_ = [(zf(v), float(np.interp(v, [330, 364], [.092, .076])), float(np.interp(v, [330, 364], [.082, .072]))) for v in np.linspace(331, 363, 11)]
mesh_object('Cylinder fins', merged(*[fin(xm - hx, xm + hx, z_, hy, .0030, .020) for z_, hx, hy in bar_]), 'iron', sharp=30)
z0, z1, z2, z3 = zf(371), zf(328), zf(299), zf(283)
mesh_object('Cylinder', merged(rbox((.140, .130, z1 - z0 + .01), .014, Matrix.Translation((xm, 0, (z0 + z1) / 2)), 3), rbox((.162, .150, z2 - z1 + .01), .014, Matrix.Translation((xm, 0, (z1 + z2) / 2)), 3), rbox((.170, .150, .020), .005, Matrix.Translation((xm, 0, z0 + .004)), 3)), 'iron')
# The rocker cover, traced from the right side: domed corners, sunk panels and a rib down the middle.
crown_ = [(3950 + (X * 1.048 - 900) / 900 * 1200, 2650 + Y * 1.048 / 900 * 1200) for X, Y in ((972, 268), (975, 215), (985, 178), (1005, 150), (1040, 132), (1090, 124), (1350, 124), (1405, 130), (1440, 150), (1460, 185), (1470, 230), (1474, 268))]
mesh_object('Head cover', merged(slab(F.s('R', -.080, crown_), .0800, .160, 1, .016)), 'iron')
cu = lambda X: V('R', 3950 + (X * 1.048 - 900) / 900 * 1200, 2900, -.080).x
cw = lambda Y: V('R', 4400, 2650 + Y * 1.048 / 900 * 1200, -.080).z
for sd, k in (('L', 1), ('R', -1)):
    mid = (cu(1160) + cu(1300)) / 2
    mesh_object('Head rib ' + sd, merged(rbox((cu(1300) - cu(1160), .018, cw(150) - cw(365)), .007, Matrix.Translation((mid, k * .0815, (cw(150) + cw(365)) / 2)), 3), *[rbox((cu(b_) - cu(a_), .008, cw(172) - cw(240)), .0035, Matrix.Translation((mid + s_ * abs((cu(a_) + cu(b_)) / 2 - mid), k * .0805, (cw(172) + cw(240)) / 2)), 3) for a_, b_, s_ in ((1030, 1140, -1), (1320, 1425, 1))], *[rod((x_, k * .070, cw(150)), (x_, k * .0850, cw(150)), .0105, 24) for x_ in (cu(1090), cu(1382))], *[rbox((.012, .010, cw(150) - cw(255)), .004, Matrix.Translation((x_, k * .0815, (cw(150) + cw(255)) / 2)), 2) for x_ in (cu(1090), cu(1382))]), 'iron')
    mesh_object('Barrel rib ' + sd, merged(*[bar((mid, k * float(np.interp(v, [330, 364], [.0800, .0700])), zf(v + 1.45)), (mid, k * float(np.interp(v, [330, 364], [.0800, .0700])), zf(v - 1.45)), cu(1290) - cu(1120), .010, .003, (0, k, 0)) for v in np.linspace(332.5, 361.5, 10)]), 'iron')
    studs('Head bolts ' + sd, [(Vector((x_, k * .0860, cw(150))), .0062) for x_ in (cu(1090), cu(1382))], k, 'steel')
for sd, k in (('L', 1), ('R', -1)):
    tc = Vector((-.0590, k * .0850, .6560))
    mesh_object('Throttle cover ' + sd, merged(rbox((.100, .036, .030), .010, Matrix.Translation(tc + Vector((0, 0, .015))), 4), rbox((.100, .036, .030), .012, Matrix.Translation(tc + Vector((0, 0, -.014))), 4)), 'chrome')
    mesh_object('Throttle cover slot ' + sd, merged(rbox((.052, .002, .006), .0008, Matrix.Translation(tc + Vector((.010, k * .0178, -.017))))), 'ink')
    studs('Throttle cover bolt ' + sd, [(tc + Vector((-.034, k * .0170, .017)), .0080)], k)
    bc = P('R', 379, 332, -.092) if k < 0 else P('L', 421, 331, .092)
    f = axis_frame(bc, (0, k, 0))
    mesh_object('Air valve ' + sd, merged(lathe([(.030, -.060), (.0405, -.050), (.0405, -.003), (.0385, 0), (.0290, 0), (.0280, -.003), (0, -.003)], 50, f), bar(bc + Vector((-.024, 0, -.020)), bc + Vector((.024, 0, .020)), .012, .006, .002, (0, k, 0))), 'matte')
mesh_object('Inlet', merged(rod((.030, 0, .655), (-.130, 0, .655), .0300, 34), rbox((.080, .130, .060), .010, Matrix.Translation((-.050, 0, .655)), 3), rod((-.080, -.060, .570), (-.080, .060, .570), .0300, 30), rod((-.110, 0, .570), (-.150, 0, .600), .030, 26)), 'rubber')
mesh_object('Starter motor', merged(rod(P('L', 415, 356, .080), P('L', 415, 356, -.030), .0300, 36), rod(P('L', 395, 353, .086), P('L', 395, 353, .040), .0230, 28)), 'iron')
mesh_object('Fluid pot', rbox((.050, .040, .056), .008, Matrix.Translation(P('R', 353, 357, -.140)), 3), 'matte')
mesh_object('Fluid window', rbox((.012, .002, .026), .002, Matrix.Translation(P('R', 358, 357, -.1605)), 2), 'fluid')
mesh_object('Fluid hose', tube([P('R', 353, 365, -.140), P('R', 350, 372, -.140), P('R', 338, 373, -.138), P('R', 322, 376, -.134), P('R', 312, 390, -.126), P('R', 318, 410, -.122)], .0055, 6, n=12), 'rubber')
mesh_object('Clutch cable lower', tube([P('L', 377, 356, .092), P('L', 350, 357, .098), P('L', 325, 356, .100), P('L', 308, 348, .096), P('L', 297, 335, .086), P('L', 288, 315, .070), P('L', 283, 290, .058), Vector((.352, .054, .770))], .0052, 6, n=12), 'rubber')
mesh_object('Clutch arm', merged(rod(P('L', 377, 356, .092), P('L', 362, 356.5, .096), .0062, 14), lathe([(.0150, -.030), (.0150, .004), (.0125, .012), (0, .012)], 30, axis_frame(P('L', 379, 362, .090), (0, 0, 1))), bar(P('L', 380, 357, .092), P('L', 372, 356, .092), .016, .006, .002)), 'steel')
mesh_object('Plug lead', tube([P('L', 352, 316, .085), P('L', 350, 306, .098), P('L', 344, 292, .092), P('L', 330, 284, .060)], .0055, 6, n=12), 'rubber')
mesh_object('Wiring', merged(tube([P('R', 320, 352, -.100), P('R', 308, 362, -.118), P('R', 310, 380, -.112), P('R', 322, 392, -.100)], .0060, 6, n=12), tube([P('R', 340, 352, -.100), P('R', 330, 366, -.112), P('R', 334, 384, -.110)], .0050, 6, n=10), tube([P('L', 455, 352, .112), P('L', 440, 345, .108), P('L', 425, 352, .100), P('L', 405, 350, .090)], .0070, 6, n=12)), 'rubber')

# --- Exhaust ---
pp = [P('R', X, Y, y) for X, Y, y in ((477, 322, -.045), (486, 321, -.066), (495, 321.8, -.084), (505, 327, -.100), (512.5, 338, -.113), (515, 352, -.121), (512, 370, -.128), (505.5, 398, -.137), (499.5, 420, -.143), (493, 434, -.148), (484, 443, -.153), (472, 448, -.160), (455, 449, -.166), (420, 448.8, -.176), (380, 448.6, -.186), (350, 447.8, -.194), (338, 445.5, -.197))]
mesh_object('Exhaust pipe', tube(pp, .0185, 6, n=36), 'chrome')
mesh_object('Exhaust flange', merged(lathe([(.0190, -.008), (.0300, -.006), (.0300, .006), (.0195, .010)], 40, axis_frame(pp[0], pp[1] - pp[0])), *[rod(pp[0] + Vector((-.02, s_ * .034, s_ * .018)), pp[0] + Vector((.014, s_ * .034, s_ * .018)), .0060, 6) for s_ in (1, -1)]), 'steel')
sh = [P('R', X, Y, y) for X, Y, y in ((463, 447.4, -.166), (440, 447.2, -.172), (400, 447, -.182), (360, 446.6, -.193), (342, 445, -.198))]
mesh_object('Pipe cover', sweep(smooth_path(sh, 5), superellipse(.0235, .0235, 2, 40), (0, 0, 1)), 'chrome')
mesh_object('Pipe cover groove', cut('R', T10([(350, 443.4), (456, 443.8), (456, 445.4), (350, 445)]), .1930, .010, -1, .001), 'ink') if 0 else None
A, B = Vector(F.CAN_A), Vector(F.CAN_B)
f = axis_frame(A, B - A)
L = F.CAN_L
mesh_object('Silencer', lathe([(.0250, .060), (.0255, .012), (.0275, .004), (.0305, .0020), (.0400, .0000), (.0430, .0030), (.0450, .0090), (.0555, .0400), (.0565, .0440), (.0565, .0560), (.0552, .0575), (.0552, .070), (.0530, L * .35), (.0480, L * .65), (.0425, L * .955), (.0405, L * .962), (.0405, L * .980), (.0425, L * .985), (.0400, L * 1.01), (.0300, L * 1.02)], 96, f), 'chrome', sharp=30)
mesh_object('Silencer outlet', lathe([(0, .050), (.0252, .050)], 32, f), 'ink')
lk_ = [B + (B - A).normalized() * -.010, B + (B - A).normalized() * .02, P('R', 285, 431, -.214), P('R', 310, 438.6, -.206), P('R', 332, 444.6, -.199), P('R', 344, 446.4, -.196)]
sm = smooth_path(lk_, 6)
n = len(sm)
mesh_object('Link pipe', sweep(sm, superellipse(1, 1, 2, 48), (0, 0, 1), scale=[(float(np.interp(i_ / (n - 1), [0, .1, .4, .7, .92, 1], [.0385, .0385, .0320, .0260, .0215, .0200])),) * 2 for i_ in range(n)]), 'chrome')
mesh_object('Link clamp', merged(lathe([(.0236, -.007), (.0262, -.006), (.0262, .006), (.0236, .007)], 40, axis_frame(P('R', 331, 444.2, -.1995), sm[-1] - sm[-8])), rod(P('R', 349, 443.8, -.215), P('R', 349, 443.8, -.224), .0085, 20)), 'steel')
mesh_object('Silencer bracket', merged(bar(P('R', 250, 398, -.160), P('R', 246, 412, -.205), .040, .006, .002, (0, 1, 0)), rod(P('R', 249, 402, -.150), P('R', 249, 402, -.180), .0100, 20)), 'alloy')

# --- Brakes, chain and foot controls ---
mesh_object('Rear caliper', merged(cut('R', T10([(146, 377), (150, 364), (160, 360), (172, 363), (180, 372), (184, 384), (176, 388), (160, 384), (150, 384)]), .1080, .026, -1, .006), cut('R', T10([(150, 372), (160, 366), (172, 368), (180, 376), (176, 388), (155, 386)]), .0690, .010, -1, .003), rbox((.060, .050, .016), .005, Matrix.Translation(P('R', 165, 366.5, -.084)), 3)), 'matte')
mesh_object('Caliper carrier', cut('R', T10([(150, 380), (178, 384), (186, 402), (184, 420), (172, 424), (163, 414), (156, 396)]), .0980, .008, -1, .003), 'black')
mesh_object('Rear brake hose', tube([P('R', X, Y, y) for X, Y, y in ((160, 362, -.116), (150, 366, -.128), (142, 371, -.130), (152, 374, -.128), (190, 379, -.120), (240, 384, -.118), (290, 392, -.120), (315, 400, -.128))], .0045, 6, n=10), 'rubber')
mc_ = [P('R', 303, 366, -.130), P('R', 311, 392, -.130)]
mesh_object('Brake cylinder', merged(rod(mc_[0], mc_[1], .0120, 24), rod(mc_[1], P('R', 326, 415, -.134), .0055, 16)), 'black')
pd = [P('R', X, Y, y) for X, Y, y in ((342, 427, -.176), (349, 436, -.186), (360, 441.5, -.200), (375, 443, -.214), (392, 440.5, -.224), (408, 434, -.230), (416, 430, -.232))]
mesh_object('Brake pedal', merged(sweep(smooth_path(pd, 6), superellipse(.0050, .0085, 5, 16), (0, 0, 1)), rbox((.044, .040, .012), .004, Matrix.Translation(pd[-1] + Vector((.012, 0, .004))) @ Matrix.Rotation(-.25, 4, 'Y'), 2), *[rbox((.004, .036, .004), .001, Matrix.Translation(pd[-1] + Vector((.012 + dx, 0, .011 + .25 * dx))) @ Matrix.Rotation(-.25, 4, 'Y')) for dx in (-.014, -.005, .005, .014)]), 'black')
gl = [P('L', X, Y, y) for X, Y, y in ((473, 411, .172), (474, 421, .176), (468, 428.5, .182), (456, 429, .188), (440, 424.5, .194), (420, 421.5, .200), (400, 421.5, .206), (385, 425, .210))]
mesh_object('Gear lever', merged(tube(gl, .0070, 6, n=16), rod(P('L', 473, 411, .120), P('L', 473, 411, .178), .0130, 26)), 'black')
for nm, p in (('front', gl[-1]),):
    mesh_object('Gear pedal rubber ' + nm, lathe([(.0075, 0), (.0115, .001)] + [(.0115 if i % 2 else .0098, .003 + i * .0032) for i in range(12)] + [(.0100, .044), (.0075, .046), (0, .046)], 24, axis_frame(p, (0, 1, .05))), 'rubber')
chain_loop(-.0800, .3920, .0340, -AXLE_X, RR, .0935, CY)
cg = T10([(444, 366), (470, 364.8), (520, 364.4), (575, 364.8), (622, 367.5), (642, 372), (655, 382), (661, 392), (655, 395), (640, 390), (610, 386), (560, 383), (500, 382), (450, 383)])
mesh_object('Chain guard', merged(cut('L', cg, .1200, .004, 1, .0015), cut('L', T10([(444, 365.4), (520, 363.8), (575, 364.2), (622, 366.9), (642, 371.4), (655, 381.6), (661, 391.6), (659, 393), (653, 383.5), (641, 374), (621, 369.6), (575, 366.8), (520, 366.4), (444, 368)]), .1200, .040, 1, .001)), 'matte')
mesh_object('Chain guard boss', merged(rod(P('L', 488, 374, .100), P('L', 488, 374, .124), .0085, 20)), 'black')


# Small fixings brought to the surface they sit on.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from settle import settle  # noqa: E402
bpy.context.view_layer.update()
settle('Boss bolts', (0, -1, 0), .0045)
settle('Sprocket cover bolts', (0, 1, 0), .0045)
for sd, k in (('L', 1), ('R', -1)):
    settle('Flap bolt ' + sd, (0, k, 0), .0045)
    settle('Seat rail bolts ' + sd, (0, k, 0), .0045)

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
bpy.ops.wm.save_as_mainfile(filepath=str(out / 'hness.blend'))
bpy.ops.export_scene.gltf(filepath=str(out / 'hness.glb'), export_format='GLB', export_apply=True,
                          export_yup=True, export_cameras=False, export_lights=False)
print('saved', out)
