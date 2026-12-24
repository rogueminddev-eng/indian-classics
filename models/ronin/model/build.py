"""Assemble the TVS Ronin in BlenderCLI.

blender model/build.py PARTS_DIR OUT_DIR [decimate_ratio]

Loads the polygonised panels from mesh.py, adds the turned and boxed trim
(cast wheels, fork, exhaust, frame, chain and controls), sets the
steering and axle pivots, checks steering and wheel clearance, then saves
ronin.blend and exports ronin.glb.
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
car = bpy.data.collections.new('TVS Ronin')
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
    'paint': material('Ronin paint', (.62, .285, .018), .30, .32, .55),
    'graphic': material('Tank name roof paint', (.200, .070, .012), .1, .40, .3),
    'band': material('Rim line red', (.50, .015, .030), 0, .38),
    'wheel': material('Wheel black', (.014, .014, .015), .4, .34, .3),
    'cut': material('Machined spoke', (.62, .62, .63), 1, .26),
    'white': material('Lettering white', (.80, .80, .79), 0, .4),
    'ink': material('Dark lettering', (.010, .010, .011), 0, .45),
    'matte': material('Matt plastic', (.024, .025, .026), 0, .52),
    'guard': material('Guard plastic', (.022, .0225, .0235), 0, .46),
    'fender': material('Mudguard black', (.018, .018, .019), .2, .30, .4),
    'black': material('Satin black', (.016, .016, .018), .25, .40),
    'frame': material('Frame enamel', (.014, .014, .015), .2, .36, .3),
    'gloss': material('Gloss black', (.010, .010, .011), .2, .16, .6),
    'shade': material('Cover graphic', (.050, .051, .053), .3, .36, .3),
    'engine': material('Engine cover', (.028, .028, .029), .4, .48),
    'iron': material('Engine black', (.017, .017, .018), .3, .48),
    'seat': material('Seat cover', (.020, .020, .021), 0, .62),
    'stitch': material('Seat piping', (.24, .020, .024), 0, .6),
    'panel': material('Dial face', (.008, .009, .011), 0, .10, .9),
    'screen': material('Dial window', (.74, .77, .79), 0, .22, .5),
    'chrome': material('Chrome', (.93, .93, .95), 1, .07),
    'mirror': material('Mirror glass', (.80, .83, .86), 1, .03),
    'alloy': material('Bright alloy', (.60, .60, .61), .92, .30),
    'fork': material('Fork black', (.018, .018, .019), .45, .30, .3),
    'gold': material('Caliper gold', (.52, .36, .13), .75, .36),
    'pipe': material('Exhaust black', (.020, .020, .021), .6, .42),
    'can': material('Silencer black', (.026, .0265, .027), .5, .42),
    'disc': material('Brake disc', (.60, .59, .58), 1, .28),
    'steel': material('Bright steel', (.72, .72, .74), 1, .22),
    'spring': material('Shock spring', (.70, .70, .71), .2, .34, .4),
    'fluid': material('Fluid pot', (.22, .22, .21), 0, .35, .3),
    'tyre': material('Tyre rubber', (.011, .011, .012), 0, .74),
    'rubber': material('Moulded rubber', (.016, .016, .017), 0, .6),
    'chain': material('Chain', (.14, .14, .145), .8, .38),
    'lens': material('Headlamp glass', (.92, .94, .96), 0, .03, 0, .16, 1),
    'reflector': material('Reflector', (.55, .56, .58), 1, .18),
    'drl': material('Daytime lamp', (.90, .92, .95), 0, .28, .5, 1, 0, .22),
    'tail': material('Tail lamp', (.34, .006, .008), 0, .22, .3, 1, 0, .05),
    'reflex': material('Rear reflex', (.30, .012, .014), 0, .20, .4),
    'amber': material('Side reflector', (.62, .19, .012), 0, .22, .4, 1, 0, .03),
    'clear': material('Indicator', (.80, .82, .84), .3, .12, .6),
    'plate': material('Number plate', (.78, .78, .77), 0, .40),
    'red': material('Stop switch', (.60, .03, .03), 0, .35),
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

from math import atan2
def tyre_profile(R, W, r0):
    h = R - r0
    half = [(0, .70), (.10, .84), (.28, .97), (.46, 1.0), (.62, .97), (.76, .87), (.87, .69), (.945, .46), (.985, .22), (1.0, 0)]
    left = [(r0 + h * a, -W / 2 * b) for a, b in half]
    return left + [(r, -w) for r, w in left[-2::-1]]


def tread(profile, frame, front, segments=1320):
    """Road tyre with lightning-shaped cuts leading back from the middle."""
    # wrap carries the grooves over the shoulder and down the side wall, cut square to the surface there.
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
        t = radians(phase + 360 * i / count) if np.isscalar(phase) else (lambda w: atan2(w.dot(f.to_3x3().col[0]), w.dot(f.to_3x3().col[1])))(Vector((cos(radians(phase[i])), 0, sin(radians(phase[i])))))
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


def word(name, body, wide, cap, frame, mat, depth, space, font='bold', heavy=.012, small=()):
    """Lettering fitted to a measured width and capital height."""
    cu = bpy.data.curves.new(name, 'FONT')
    face = bpy.data.fonts.load(FONTS[font], check_existing=True) if Path(FONTS[font]).exists() else None
    if face:
        cu.font = face
    cu.body, cu.size, cu.space_character, cu.resolution_u = body, 1, space, 5
    cu.offset = heavy
    cu.small_caps_scale = .78
    for i in small:
        cu.body_format[i].use_small_caps = True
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


def cut_tread(profile, frame, N, lines, back=1, depth=.0055, segments=1320, band=.040, step=.0021, wrap=0):
    """Road tyre with a pattern of grooves. lines: (points as (pitch share, signed half-width share), half groove in metres); the pattern repeats N times round."""
    # wrap carries the grooves over the shoulder and down the side wall, cut square to the surface there.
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
            over = max(0., rmax - .016 - r) * wrap
            c_ = groove(r, a + (over if a > 0 else -over)) if r > rmax - band else np.zeros(segments)
            q = min(1., over / .010)
            nr, na = cos(q * 1.2), (sin(q * 1.2) if a > 0 else -sin(q * 1.2))
            rings.append([bm.verts.new(frame @ Vector(((r - c * nr) * cos(t), (r - c * nr) * sin(t), a - c * na * .6))) for t, c in zip(ts, c_)])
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

from math import atan2, hypot
from mathutils.bvhtree import BVHTree as _B


def P(pic, X, Y, y):
    """A mark at its true place, y metres to the left of centre."""
    return Vector(F.at(pic, X, Y, y=y))


def W_(k, X, Y, y):
    """A mark of the right-hand picture taken to side k, y metres from the middle."""
    p = F.at('F', X, Y, y=-y)
    return Vector((p[0], k * y, p[2]))


mir = lambda k: (lambda v: Vector((v[0], k * v[1], v[2])))
ro = lambda pts, y, r=.004, n=5: soften(F.s('F', -y, pts), r, n)
lo_ = lambda pts, y, r=.004, n=5: soften(F.s('C', y, pts), r, n)


def meets(ob):
    return _B.FromPolygons([ob.matrix_world @ v.co for v in ob.data.vertices], [list(p.vertices) for p in ob.data.polygons])


def soften(tri, r, n=5):
    """An outline with rounded corners."""
    out_ = []
    for i in range(len(tri)):
        a, b, c = Vector((*map(float, tri[i - 1]), 0)), Vector((*map(float, tri[i]), 0)), Vector((*map(float, tri[(i + 1) % len(tri)]), 0))
        rr = min(r, (a - b).length * .48, (c - b).length * .48)
        p, q = b + (a - b).normalized() * rr, b + (c - b).normalized() * rr
        for t in map(float, np.linspace(0, 1, n)):
            v = (1 - t) ** 2 * p + 2 * t * (1 - t) * b + t * t * q
            out_.append((v.x, v.y))
    return out_


def skin(name, rings, reach, th, k, mat, step=.008, back=None, parent=None, sharp=35):
    """A panel cut from (x, z) outlines (the first is the edge, the rest are holes) and bent to stand reach(x, z) from the middle."""
    cu = bpy.data.curves.new(name, 'CURVE')
    cu.dimensions, cu.fill_mode = '2D', 'BOTH'
    for ring in rings:
        sp = cu.splines.new('POLY')
        sp.points.add(len(ring) - 1)
        for p, (a_, b_) in zip(sp.points, ring):
            p.co = (a_, b_, 0, 1)
        sp.use_cyclic_u = True
    tmp = bpy.data.objects.new(name + ' tmp', cu)
    scene.collection.objects.link(tmp)
    bpy.context.view_layer.update()
    me = bpy.data.meshes.new_from_object(tmp.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(tmp)
    bpy.data.curves.remove(cu)
    bm = bmesh.new()
    bm.from_mesh(me)
    lo_, hi_ = ([f([v.co[i] for v in bm.verts]) for i in (0, 1)] for f in (min, max))
    for i in (0, 1):
        for c in np.arange(lo_[i] + step, hi_[i], step):
            bmesh.ops.bisect_plane(bm, geom=list(bm.verts) + list(bm.edges) + list(bm.faces), dist=1e-6, plane_co=(c, 0, 0) if i == 0 else (0, c, 0), plane_no=(1 - i, i, 0))
    grown = bmesh.ops.extrude_face_region(bm, geom=list(bm.faces))
    up = {v for v in grown['geom'] if isinstance(v, bmesh.types.BMVert)}
    for v in bm.verts:
        x, z = v.co.x, v.co.y
        y = reach(x, z)
        v.co = Vector((x, k * (y if v in up else y - (back(x, z) if back else th)), z))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    sharpen(bm, sharp)
    bm.to_mesh(me)
    bm.free()
    me.name = name
    me.materials.clear()
    me.materials.append(M[mat])
    return link(bpy.data.objects.new(name, me), parent)


PERM = Matrix(((0, 1, 0, 0), (0, 0, 1, 0), (1, 0, 0, 0), (0, 0, 0, 1)))
plate_of = lambda outline, depth, fr, bevel=.003: prism(outline, depth, fr @ PERM, bevel)  # drawn on the frame's first two axes, its face at the origin
spot = lambda pic, reach, pts: [tuple(float(q) for q in F.on(pic, X, Y, reach)[[0, 2]]) for X, Y in pts]
ring_ = lambda cx, cz, r, n=20: [(cx + r * cos(t), cz + r * sin(t)) for t in np.linspace(0, 2 * pi, n + 1)[:-1]]


def flat_shape(name, rings, fr, z, t, mat, parent=None):
    """Outlines with holes, extruded on a flat frame."""
    cu = bpy.data.curves.new(name, 'CURVE')
    cu.dimensions, cu.fill_mode, cu.extrude = '2D', 'BOTH', t / 2
    for ring in rings:
        sp = cu.splines.new('POLY')
        sp.points.add(len(ring) - 1)
        for p, (a_, b_) in zip(sp.points, ring):
            p.co = (a_, b_, 0, 1)
        sp.use_cyclic_u = True
    tmp = bpy.data.objects.new(name + ' tmp', cu)
    scene.collection.objects.link(tmp)
    bpy.context.view_layer.update()
    me = bpy.data.meshes.new_from_object(tmp.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(tmp)
    bpy.data.curves.remove(cu)
    me.name = name
    me.transform(fr @ Matrix.Translation((0, 0, z)))
    me.materials.clear()
    me.materials.append(M[mat])
    return link(bpy.data.objects.new(name, me), parent)


def brake_disc(name, x, R, y, radius, inner, holes, parent, ring, bolt, arms, reach):
    """Drilled disc facing the right, floating on a black star, with five silver bolt tabs and a slotted speed ring."""
    f = axis_frame(Vector((x, y, R)), (0, -1, 0), (1, 0, 0))
    w = radius - inner
    ff = Matrix((Vector((1, 0, 0)), Vector((0, 0, 1)), Vector((0, -1, 0)))).transposed().to_4x4()
    ff.translation = Vector((x, y, R))
    ringed = lambda r, n: [(r * cos(t), r * sin(t)) for t in np.linspace(0, 2 * pi, n, endpoint=False)]
    bores = []
    for i in range(holes):
        a, q = 2 * pi * i / holes, inner + w * (.24, .74, .30, .68, .24, .80)[i % 6]
        bores.append([(q * cos(a) + .0036 * cos(t), q * sin(a) + .0036 * sin(t)) for t in np.linspace(0, 2 * pi, 12, endpoint=False)])
    flat_shape(name, [ringed(radius, 180), ringed(inner, 150)] + bores, ff, 0, .0044, 'disc', parent)
    # Black carrier: a solid middle and spreading arms, each with one rounded three-sided window.
    off = radians(16)
    edge_ = []
    for t in np.linspace(0, 2 * pi, 480, endpoint=False):
        q = abs(((t - off) / (2 * pi) * arms + .5) % 1 - .5) * 2
        dip = bolt + .0130
        edge_.append((t, inner + .0030 - (inner + .0030 - dip) * float(np.interp(q, [0, .62, .70, .80, .90, 1], [0, 0, .25, .75, .96, 1]))))
    lobes = [[(r * cos(t), r * sin(t)) for t, r in edge_], ringed(reach, 90)]
    heads, pins = [], []
    span = inner - bolt
    for i in range(arms):
        a = off + 2 * pi * i / arms
        p = lambda r, da: (r * cos(a + da), r * sin(a + da))
        half = .36 * pi / arms * 2 * .80
        lobes.append(soften([p(bolt + span * .36, -.03), p(inner - .0100, -half * .86), p(inner - .0088, 0), p(inner - .0100, half * .86), p(bolt + span * .36, .03)], .0032, 4))
        c_ = ff @ Vector((*p(bolt, 0), .0030))
        heads.append(lathe([(.0070, -.002), (.0070, .0032), (.0054, .0044), (.0030, .0044), (.0028, .0014), (0, .0014)], 20, axis_frame(c_, (0, -1, 0))))
        for da in (-half * .95, half * .95):
            c_ = ff @ Vector((*p(inner - .0035, da), .0030))
            pins.append(lathe([(.0048, -.002), (.0048, .0008), (.0038, .0016), (0, .0016)], 18, axis_frame(c_, (0, -1, 0))))
    flat_shape(name + ' star', lobes, ff, -.0005, .0070, 'black', parent)
    mesh_object(name + ' bolts', merged(*heads), 'steel', parent)
    mesh_object(name + ' pins', merged(*pins), 'black', parent)
    r0_, r1_ = ring
    mesh_object(name + ' speed ring', merged(lathe([(r0_, .0040), (r0_ + .0025, .0040), (r0_ + .0025, .0065), (r0_, .0065), (r0_, .0040)], 90, f), lathe([(r1_ - .0025, .0040), (r1_, .0040), (r1_, .0065), (r1_ - .0025, .0065), (r1_ - .0025, .0040)], 90, f), *[bar(f @ Vector((r0_ * cos(a), r0_ * sin(a), .0055)), f @ Vector((r1_ * cos(a), r1_ * sin(a), .0055)), .0036, .0014, 0, (0, 1, 0)) for a in np.linspace(0, 2 * pi, 50, endpoint=False)]), 'matte', parent)


def logo(shapes, p0, p1, cap, k, drop=0.):
    """A traced word between two (x, z) points of its foot line, reading forwards on side k. cap is the height of one unit."""
    w = max(p[0] for g in shapes for r in g for p in r)
    a, b = np.array(p0, float), np.array(p1, float)
    u = (b - a) / np.linalg.norm(b - a)
    n = np.array([-u[1], u[0]])
    n = n if n[1] > 0 else -n
    s = np.linalg.norm(b - a) / w
    return [[[tuple(a + u * s * q[0] + n * cap * (q[1] - drop)) for q in r] for r in g] for g in shapes]


rr_ = lambda w, h_, r: soften([(-w / 2, -h_ / 2), (w / 2, -h_ / 2), (w / 2, h_ / 2), (-w / 2, h_ / 2)], r)

# --- Wheels: nine straight cast spokes, 17 inch at both ends ---


def blocks(k):
    """Arrow-shaped blocks: a groove from the middle to the shoulder with one kink, and two thin rings."""
    return [([(0, 0), (.46, k * .40), (.10, k * .72), (.42, k * 1.02), (.10, k * 1.42)], .0034), ([(.46, k * .40), (1.46, k * .40)], .0011), ([(.10, k * .72), (1.10, k * .72)], .0011)]


axles = {}
axles['F'], fF = cast_wheel('F', AXLE_X, steer, RF, .1120, .2205, .0390, 9, [16 + 40 * i for i in range(9)], .050, .047, .0125, .0085, .0190, pattern=(50, blocks(1) + blocks(-1), 1, .0055, 1800, .044, .0021, 1))
axles['R'], fR = cast_wheel('R', -AXLE_X, None, RR, .1400, .2205, .0520, 9, [35 + 40 * i for i in range(9)], .058, .060, .0135, .0090, .0230, pattern=(50, blocks(1) + blocks(-1), -1, .0055, 1800, .046, .0021, 1))
side_text('F', axles['F'], AXLE_X, RF, .1120, (('110/70 17 M/C 54P', 200, .0110, .2500), ('TUBELESS', 80, .0110, .2500), ('EXPLO R', -60, .0150, .2500)), 'tyre')
side_text('R', axles['R'], -AXLE_X, RR, .1400, (('130/70 17 M/C 62P', 200, .0120, .2540), ('TUBELESS', 70, .0120, .2540), ('EXPLO R', 110, .0160, .2540)), 'tyre')
for tag, x, R, a, w in (('F', AXLE_X, RF, -47, .0390), ('R', -AXLE_X, RR, -57, .0520)):
    e = Vector((cos(radians(a)), 0, sin(radians(a))))
    c = Vector((x, 0, R))
    mesh_object('Valve ' + tag, merged(rod(c + e * .2010, c + e * .1840, .0056), rod(c + e * .1840, c + e * .1640 + Vector((-.004, 0, .002)), .0038)), 'black', axles[tag])
    # The thin coloured line along the foot of the rim.
    rim = bpy.data.objects['Rim ' + tag]
    for sd, k in (('L', 1), ('R', -1)):
        fr = Matrix((Vector((1, 0, 0)), Vector((0, 0, 1)), Vector((0, k, 0)))).transposed().to_4x4()
        fr.translation = Vector((x, k * (w + .0004), R))
        t = np.radians(np.linspace(-112, -54, 40) if tag == 'F' else np.linspace(-118, -58, 40))
        lo_r, hi_r = .2222 + 0 * t, np.interp(t, [t[0], t[-14], t[-1]], [.2232, .2262, .2270])
        band = [(r * cos(b), r * sin(b)) for r, b in zip(hi_r, t)] + [(r * cos(b), r * sin(b)) for r, b in zip(lo_r[::-1], t[::-1])]
        ob = mesh_object(f'Rim line {tag}{sd}', plate_of([(q[0], q[1]) for q in band], .0004, fr, 0), 'band', axles[tag])
        conform(ob, rim, (0, k, 0), .0003)

# Machined flats along the outer ends of the spokes.
for tag, x, R, w in (('F', AXLE_X, RF, .0170), ('R', -AXLE_X, RR, .0230)):
    fl = []
    for i in range(9):
        a = radians((16 if tag == 'F' else 35) + 40 * i)
        e, n_ = Vector((cos(a), 0, sin(a))), Vector((-sin(a), 0, cos(a)))
        for s_ in (1, -1):
            fl.append(bar(Vector((x, 0, R)) + e * .150 + n_ * s_ * .0050 + Vector((0, s_ * 0, 0)), Vector((x, 0, R)) + e * .2000 + n_ * s_ * .0078, .0020, .0004, 0, (0, 1, 0)))
    for sd, k in (('L', 1), ('R', -1)):
        ob = mesh_object(f'Spoke flats {tag}{sd}', merged(*fl), 'cut', axles[tag])
        ob.data.transform(Matrix.Translation((0, k * .09, 0)))
        conform(ob, bpy.data.objects['Spokes ' + tag], (0, k, 0), .0003)

DY, CY = -.0640, .0920
brake_disc('Front disc', AXLE_X, RF, DY, .1500, .1210, 60, axles['F'], (.0480, .0640), .0770, 6, .040)
brake_disc('Rear disc', -AXLE_X, RR, -.0850, .1200, .0880, 48, axles['R'], (.0420, .0540), .0670, 5, .038)
mesh_object('Hub caps F', merged(lathe([(.016, -.060), (.044, -.060), (.047, -.054), (.047, -.044)], 60, fF), lathe([(.016, .070), (.034, .070), (.036, .066), (.036, .046)], 60, fF)), 'matte', axles['F'])
mesh_object('Hub ring L', lathe([(.030, .0705), (.030, .0790), (.0270, .0810), (.0165, .0810), (.0165, .070)], 60, fF), 'alloy', axles['F'])
mesh_object('Hub caps R', merged(lathe([(.018, -.080), (.042, -.080), (.046, -.074), (.046, -.056)], 60, fR), lathe([(.018, .084), (.060, .084), (.066, .078), (.066, .056)], 60, fR)), 'matte', axles['R'])
hub_ = axis_frame(Vector((-AXLE_X, 0, RR)), (0, 1, 0), (1, 0, 0))
N_T = 38 * 4
teeth = [((.1035 if i % 4 in (0, 1) else .0970), 2 * pi * i / N_T) for i in range(N_T)]


def toothed(bm):
    """Rear sprocket's toothed ring."""
    rows = [[bm.verts.new(hub_ @ Vector((r * cos(t), r * sin(t), z))) for r, t in ring] for ring, z in ((teeth, CY + .003), ([(.0780, t) for _, t in teeth], CY + .003), ([(.0780, t) for _, t in teeth], CY - .003), (teeth, CY - .003))]
    for a in range(4):
        for i in range(N_T):
            j = (i + 1) % N_T
            bm.faces.new((rows[a][i], rows[a][j], rows[(a + 1) % 4][j], rows[(a + 1) % 4][i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)


arms_ = [lathe([(.036, CY - .003), (.056, CY - .003), (.056, CY + .003), (.036, CY + .003), (.036, CY - .003)], 60, hub_)]
for i in range(5):
    for s_ in (-1, 1):
        a = 2 * pi * i / 5 + s_ * .13
        arms_.append(bar(hub_ @ Vector((.058 * cos(a), .058 * sin(a), CY)), hub_ @ Vector((.0800 * cos(a), .0800 * sin(a), CY)), .0300, .0058, .0004, (0, 1, 0)))
mesh_object('Rear sprocket', merged(toothed, *arms_), 'matte', axles['R'], sharp=30)
mesh_object('Sprocket hub', lathe([(.018, .080), (.058, .080), (.058, CY - .003), (.040, CY - .002), (.040, CY + .008), (.018, CY + .009)], 60, hub_), 'black', axles['R'])
mesh_object('Sprocket bolts', merged(*[lathe([(.0085, CY + .002), (.0085, CY + .007), (.0065, CY + .009), (0, CY + .009)], 6, hub_ @ Matrix.Translation((.0500 * cos(a), .0500 * sin(a), 0))) for a in np.linspace(0, 2 * pi, 5, endpoint=False)]), 'steel', axles['R'])
# --- Front end: everything here turns with the bars ---
lean = sqrt(1 + RAKE ** 2)
FY = F.FY
leg = lambda k, z, off=0: Vector((fork_x(z) + off, k * FY, z))
zt = lambda X, Y: P('F', X, Y, -FY).z
h = lambda z: (z - RF) * lean
z_t1, z_t0 = zt(546, 109), zt(557, 127)
z_l1, z_l0 = zt(579, 183), zt(589, 202)
z_c1, z_c0 = zt(623, 268), zt(630, 281)
z_s0 = zt(650, 329)
out_ = lambda k: Vector((0, k, 0))
for sd, k in (('L', 1), ('R', -1)):
    f = axis_frame(leg(k, RF), (-RAKE, 0, 1))
    mesh_object('Fork tube ' + sd, lathe([(0, h(z_c1) - .020), (.0262, h(z_c1) - .020), (.0262, h(z_t1) + .006), (.0250, h(z_t1) + .010), (.0205, h(z_t1) + .010), (.0195, h(z_t1) + .006), (0, h(z_t1) + .006)], 56, f), 'fork', steer)
    mesh_object('Fork cap ' + sd, lathe([(.0170, h(z_t1) + .004), (.0170, h(z_t1) + .014), (.0150, h(z_t1) + .016), (.0060, h(z_t1) + .016), (.0055, h(z_t1) + .012), (0, h(z_t1) + .012)], 6, f), 'black', steer)
    mesh_object('Fork collar ' + sd, lathe([(.0205, h(z_c0)), (.0278, h(z_c0) + .001), (.0290, h(z_c0) + .006), (.0290, h(z_c1) - .006), (.0278, h(z_c1)), (.0262, h(z_c1) + .001)], 56, f), 'black', steer)
    mesh_object('Fork stanchion ' + sd, lathe([(0, h(z_s0) - .030), (.0205, h(z_s0) - .030), (.0205, h(z_c0) + .010), (0, h(z_c0) + .010)], 56, f), 'chrome', steer)
    mesh_object('Fork foot ' + sd, lathe([(0, h(z_s0) - .062), (.0230, h(z_s0) - .062), (.0252, h(z_s0) - .040), (.0262, h(z_s0) - .010), (.0262, h(z_s0) + .002), (.0230, h(z_s0) + .0035), (.0205, h(z_s0) + .0035)], 48, f), 'fork', steer)
    boss = [(648, 341), (660, 337), (668, 343), (671.6, 350), (677, 357), (679, 366), (675.6, 373.4), (668, 376.6), (659.6, 375.6), (655, 369), (652.6, 357)]
    mesh_object('Axle lug ' + sd, slab(ro(boss, FY, .005), .1240, .0400, k, .008), 'fork', steer)
    ax_ = axis_frame(Vector((AXLE_X, k * .1240, RF)), (0, k, 0))
    if k < 0:
        mesh_object('Axle nut R', merged(lathe([(.0165, -.002), (.0165, .0030), (0, .0030)], 34, ax_), lathe([(.0140, .002), (.0140, .0110), (.0120, .0130), (.0072, .0130), (.0068, .0100), (0, .0100)], 6, ax_)), 'steel', steer)
    else:
        mesh_object('Axle end L', lathe([(.0130, -.002), (.0130, .0040), (.0110, .0055), (.0070, .0055), (.0065, -.001), (0, -.001)], 34, ax_), 'steel', steer)
    g = [axis_frame(leg(k, z), (-RAKE, 0, 1)) for z in ((z_l0 + z_l1) / 2, (z_t0 + z_t1) / 2)]
    for nm, q, hl in (('Lower', g[0], (z_l1 - z_l0) / 2 * lean), ('Top', g[1], (z_t1 - z_t0) / 2 * lean)):
        mesh_object(f'{nm} yoke clamp ' + sd, lathe([(.0262, -hl), (.0315, -hl), (.0335, -hl + .003), (.0335, hl - .003), (.0315, hl), (.0262, hl)], 48, q), 'black', steer)
        lug = q.translation + Vector((.034, 0, .015 if nm == 'Lower' else .020))
        mesh_object(f'{nm} yoke lug ' + sd, bar(lug + Vector((RAKE * .016, 0, -.016)), lug + Vector((-RAKE * .016, 0, .016)), .030, .022, .005, (1, 0, 0)), 'black', steer)
        studs(f'{nm} yoke bolts ' + sd, [(lug + Vector((-RAKE * d + .004, k * .0150, d)), .0062) for d in (.009, -.009)], k, 'steel', steer)
    # Plates either side of the leg carry the mudguard.
    fp = [(629, 259), (636, 254.6), (644, 252), (649, 258), (654, 268), (666, 278), (672, 293), (678, 320), (678, 326), (671, 332), (667, 330), (652, 303), (638, 274)]
    rp_ = [(594, 277), (606, 271), (612, 278), (620, 293), (629, 313), (630, 321), (622, 324), (615, 320), (609, 309), (608, 290)]
    mesh_object('Mudguard plates ' + sd, merged(slab(ro(fp, .125, .003), .1310, .0100, k, .003), slab(ro(rp_, .125, .003), .1290, .0100, k, .003)), 'guard', steer)
    mesh_object('Mudguard plate ridge ' + sd, slab(ro([(633, 259), (643, 255), (652, 270), (674, 322), (669, 326)], .131, .003), .1335, .0060, k, .002), 'guard', steer)
    mesh_object('Mudguard plate bridge ' + sd, merged(slab(ro([(612, 292), (650, 288), (668, 322), (626, 322)], .118, .004), .0765, .0045, k, .001), slab(ro([(607, 271), (636, 257), (650, 262), (640, 282), (614, 288)], .118, .004), .1230, .0520, k, .003)), 'guard', steer)
    studs('Mudguard plate bolts ' + sd, [(W_(k, 654.8, 288, .1340), .0074), (W_(k, 670, 319.6, .1340), .0074), (W_(k, 621, 317, .1295), .0074)], k, 'steel', steer)
mesh_object('Front spindle', rod((AXLE_X, -.120, RF), (AXLE_X, .120, RF), .0085), 'steel', steer)
mesh_object('Wheel spacers', merged(rod((AXLE_X, .0820, RF), (AXLE_X, .088, RF), .0170, 28), rod((AXLE_X, -.0610, RF), (AXLE_X, -.088, RF), .0170, 28)), 'matte', steer)
tilt = Matrix.Rotation(-atan(RAKE), 4, 'Y')
ztop, zlow = (z_t0 + z_t1) / 2, (z_l0 + z_l1) / 2
top, low = Vector((fork_x(ztop), 0, ztop)), Vector((fork_x(zlow), 0, zlow))
yo = [(-.045, .100), (-.020, .1230), (.012, .1270), (.028, .110), (.022, .076), (-.004, .052), (-.030, .034), (-.062, .030)]
yk_ = soften([(a, b) for a, b in yo] + [(a, -b) for a, b in yo[::-1]], .012, 5)
flat_f = lambda c, t: (lambda m: (setattr(m, 'translation', c), m)[1])(Matrix((Vector((1, 0, RAKE)).normalized(), Vector((0, 1, 0)), Vector((-RAKE, 0, 1)).normalized())).transposed().to_4x4())
mesh_object('Top yoke', plate_of(yk_, .030, flat_f(top + Vector((-RAKE, 0, 1)).normalized() * .015, 0), .006), 'black', steer)
mesh_object('Lower yoke', merged(rbox((.046, .180, .044), .010, Matrix.Translation(low + Vector((-.004, 0, 0))) @ tilt, 4), rbox((.080, .084, .040), .012, Matrix.Translation(low + Vector((-.036, 0, -.006))) @ tilt, 4)), 'black', steer)
mesh_object('Steering stem', rod(low + Vector((-.052, 0, -.020)), top + Vector((-.052, 0, -.0257)), .0150), 'black', steer)
nf = axis_frame(top + Vector((-.052, 0, -.0257)) + Vector((-RAKE, 0, 1)).normalized() * .0150, (-RAKE, 0, 1))
mesh_object('Steering nut', merged(lathe([(.0200, -.001), (.0200, .003), (0, .003)], 40, nf), lathe([(.0160, .002), (.0160, .012), (.0140, .0145), (0, .0145)], 6, nf), lathe([(.0100, .014), (.0100, .020), (.0080, .022), (.0045, .022), (.004, .018), (0, .018)], 28, nf)), 'chrome', steer)
# Front brake on the right leg.
cal = lambda pts, face, depth, bev=.004: slab(ro(pts, .085, .005), face, depth, -1, bev)
c_o = [(612.4, 328), (619, 328.4), (621.6, 336), (625.4, 345), (623.4, 356), (621, 365), (612, 367), (601, 363), (598, 355), (600, 347), (606, 338)]
mesh_object('Front caliper', merged(cal(c_o, .1020, .0290, .005), cal(c_o, .0560, .0100, .003), cal([(612, 329), (617, 330), (606, 343), (603, 362), (598.6, 356), (600.6, 346)], .0880, .0400, .003),
                                   *[lathe([(.0142, -.004), (.0142, .0040), (.0125, .0055), (0, .0055)], 36, axis_frame(P('F', X, Y, -.1020), (0, -1, 0))) for X, Y in ((617.4, 344.4), (614.2, 359))]), 'gold', steer)
mesh_object('Caliper bracket', merged(cal([(620, 331), (628, 331), (640, 341), (650, 352), (652, 366), (644, 372), (632, 366), (622, 366), (621, 350)], .1000, .0100), rod(P('F', 628, 336.6, -.0860), P('F', 628, 336.6, -.1100), .0120, 24), rod(P('F', 641, 363, -.0900), P('F', 641, 363, -.1120), .0110, 24)), 'black', steer)
studs('Caliper bolts', [(P('F', 628, 336.6, -.1105), .0090), (P('F', 641, 363, -.1125), .0085), (P('F', 625.6, 362.6, -.1000), .0060)], -1, 'steel', steer)
mesh_object('Bleed screws', merged(rod(P('F', 606.6, 334, -.090), P('F', 605.4, 329, -.092), .0052, 14), rod(P('F', 602, 350, -.095), P('F', 598.4, 344, -.100), .0060, 14)), 'black', steer)
hose = [P('F', X, Y, y) for X, Y, y in ((568, 204, -.098), (579, 216, -.122), (590, 232, -.138), (600, 255, -.144), (608, 278, -.144), (606.6, 300, -.140), (602, 325, -.128), (601, 340, -.108))]
mesh_object('Front brake hose', tube([Vector((.4100, -.080, .980)), Vector((.4500, -.078, .870))] + hose, .0036, 6, n=10), 'rubber', steer)
mesh_object('Sensor wire', tube([P('F', X, Y, y) for X, Y, y in ((612, 282, -.140), (621, 326, -.120), (640, 352, -.112), (652, 372, -.108), (655, 374, -.090))], .0026, 6, n=8), 'rubber', steer)
load_part('Front mudguard', ['fender'], steer, keep=1.3)
studs('Mudguard bolts R', [(P('F', 635, 246, -.0640), .0060), (P('F', 595, 266, -.0640), .0060), (P('F', 552.6, 322.6, -.0640), .0055)], -1, 'steel', steer)
studs('Mudguard bolts L', [(W_(1, 635, 246, .0640), .0060), (W_(1, 595, 266, .0640), .0060), (W_(1, 552.6, 322.6, .0640), .0055)], 1, 'steel', steer)
mesh_object('Mudguard mount', merged(*[slab(ro([(606, 262), (636, 246), (648, 256), (634, 268), (612, 280)], .066, .004), .0720, .0100, k, .003) for k in (1, -1)]), 'guard', steer)

# --- Handlebar and controls ---
bars = [(.3130, 0, 1.0180), (.3130, .055, 1.0180), (.3110, .085, 1.0250), (.3020, .125, 1.0560), (.2820, .160, 1.0800), (.2620, .200, 1.0910), (.2150, .285, 1.0880), (.1560, .3850, 1.0810)]
half = smooth_path(bars, 6)
full = [Vector((p.x, -p.y, p.z)) for p in half[:0:-1]] + half
mesh_object('Handlebar', sweep(full, superellipse(.0111, .0111, 2, 20), (0, 0, 1)), 'black', steer)
ytop = top + Vector((-RAKE, 0, 1)).normalized() * .014
for sd, k in (('L', 1), ('R', -1)):
    foot, head_ = Vector((ytop.x - .010, k * .0480, ytop.z - .004)), Vector((.3130, k * .0450, 1.0180))
    mesh_object('Bar riser ' + sd, merged(sweep([foot, foot.lerp(head_, .55) + Vector((-.002, 0, 0)), head_], superellipse(1, 1, 3.4, 24), (0, 1, 0), scale=[(.0230, .0220), (.0165, .0190), (.0190, .0170)]), rod(head_ + Vector((0, -.0130, 0)), head_ + Vector((0, .0130, 0)), .0195, 30)), 'black', steer)
    n_ = Vector((-.62, 0, .78))
    t_ = Vector((.78, 0, .62))
    studs_ = [lathe(BOLT(.0068), 20, axis_frame(head_ + n_ * .0215 + t_ * d, n_)) for d in (-.0150, .0150)]
    mesh_object('Bar cap ' + sd, bar(head_ + n_ * .013 - t_ * .024, head_ + n_ * .013 + t_ * .024, .024, .016, .005, n_), 'black', steer)
    mesh_object('Bar cap bolts ' + sd, merged(*studs_), 'steel', steer)


def mirror_shell(sd, k):
    """Six-sided mirror: a flat glass in a square-edged shell with a creased back."""
    c = np.array([.3930, 1.2430])
    q0 = [(.0600, .0270), (.0450, .0370), (-.0440, .0340), (-.0610, .0060), (-.0570, -.0280), (-.0390, -.0410), (.0340, -.0340), (.0600, 0)]
    rim = np.array(soften(q0, .012, 5))
    rows = []
    x0 = lambda y: .1905 + (.384 - y) * .20
    for d, s, bk in ((.0, .955, 0), (.0025, .985, 0), (.0060, 1.0, 0), (.0170, 1.0, 0), (.0200, .980, 0), (.0330, .76, 1), (.0380, .55, 1), (.0390, .25, 1)):
        q = c + rim * s + (np.array([-.010, -.004]) * (1 - s) if bk else 0)
        rows.append([Vector((x0(y) + d, k * y, z)) for y, z in q])

    def build(bm):
        R_v = [[bm.verts.new(p) for p in r] for r in rows]
        n = len(R_v[0])
        for a, b in zip(R_v, R_v[1:]):
            for i in range(n):
                bm.faces.new((a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]))
        bm.faces.new(R_v[0])
        bm.faces.new(R_v[-1])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh_object('Mirror shell ' + sd, build, 'matte', steer, sharp=26)

    def glass(bm):
        bm.faces.new([bm.verts.new((x0(y) - .0006, k * y, z)) for y, z in c + rim * .94])
        bmesh.ops.triangulate(bm, faces=bm.faces)
        bm.normal_update()
        for g_ in bm.faces:
            if g_.normal.x > 0:
                g_.normal_flip()
    mesh_object('Mirror glass ' + sd, glass, 'mirror', steer)


bar_at = lambda y: Vector(tuple(float(np.interp(y, [p.y for p in half], [p[i] for p in half])) for i in range(3)))
for sd, k in (('L', 1), ('R', -1)):
    m = mir(k)
    g0, g1 = m(bar_at(.2620)), m(bar_at(.3780))
    d_ = (g1 - g0).normalized()
    L_ = (g1 - g0).length
    prof = [(.0112, 0), (.0200, .001), (.0205, .004), (.0190, .010), (.0172, .014)] + [(.0166 + .0006 * (i % 2), .018 + i * .0040) for i in range(int((L_ - .030) / .0040))] + [(.0172, L_ - .010), (.0178, L_ - .002), (.0112, L_)]
    mesh_object('Grip ' + sd, lathe(prof, 40, axis_frame(g0, d_)), 'rubber', steer)
    mesh_object('Bar end ' + sd, lathe([(.0112, .000), (.0170, .001), (.0182, .003), (.0182, .0200), (.0165, .0220), (.0090, .0220), (.0085, .0170), (0, .0170)], 40, axis_frame(g1, d_)), 'black', steer)
    sw = m(bar_at(.2360))
    side_ = Matrix((d_, Vector((0, 0, 1)).cross(d_), Vector((0, 0, 1)))).transposed().to_4x4()
    side_.translation = sw
    mesh_object('Switch block ' + sd, merged(rbox((.048, .044, .048), .013, side_ @ Matrix.Translation((0, 0, -.002)), 4), rbox((.040, .036, .020), .006, side_ @ Matrix.Translation((.002, 0, -.030)), 3)), 'black', steer)
    if k > 0:
        mesh_object('Switch buttons L', merged(rbox((.0110, .006, .0090), .0018, side_ @ Matrix.Translation((-.006, .0230, .010))), rbox((.0140, .007, .0080), .0018, side_ @ Matrix.Translation((.002, .0230, -.006))), rbox((.0100, .006, .0070), .0018, side_ @ Matrix.Translation((.012, .0225, .009)))), 'matte', steer)
        mesh_object('Turn switch', rbox((.0150, .008, .0080), .0025, side_ @ Matrix.Translation((.002, .0245, .0170)), 2), 'amber', steer)
        mesh_object('Horn button', rbox((.0150, .008, .0110), .0025, side_ @ Matrix.Translation((0, .0195, -.0290)), 2), 'matte', steer)
    else:
        mesh_object('Switch buttons R', rbox((.0180, .0110, .0100), .0025, side_ @ Matrix.Translation((-.006, -.010, .0220)), 2), 'red', steer)
        mesh_object('Start button', merged(lathe([(.0060, 0), (.0060, .0040), (0, .0044)], 20, axis_frame(side_ @ Vector((-.012, .0215, .004)), side_.to_3x3() @ Vector((0, 1, 0))))), 'matte', steer)
    lv = [m(v) for v in ((.2820, .1900, 1.0720), (.2960, .2140, 1.0680), (.3010, .2500, 1.0640), (.2930, .3000, 1.0600), (.2760, .3500, 1.0560), (.2570, .4000, 1.0510))]
    sm = smooth_path(lv, 6)
    mesh_object('Lever ' + sd, sweep(sm, superellipse(1, 1, 2.6, 14), (0, 0, 1), scale=[(.0088 - .0044 * min(1, i_ / len(sm) * 1.5), .0066 - .0020 * i_ / len(sm)) for i_ in range(len(sm))]), 'black', steer)
    mesh_object('Lever ball ' + sd, lathe([(0, -.0088), (.0060, -.0065), (.0088, 0), (.0060, .0065), (0, .0088)], 20, axis_frame(lv[-1] + Vector((-.001, k * .003, 0)), (0, 1, 0))), 'black', steer)
    pv = m((.2800, .1880, 1.0740))
    mesh_object('Lever perch ' + sd, merged(rbox((.036, .040, .026), .007, Matrix.Translation(pv), 3), rod(m(bar_at(.1750)), m(bar_at(.2020)), .0175, 28)), 'black', steer)
    b_ = bar_at(.1860)
    post = [m(Vector((.2600, .2030, 1.0980))), m(Vector((.2560, .2030, 1.1640)))]
    mesh_object('Mirror post ' + sd, merged(lathe([(0, -.004), (.0125, -.004), (.0135, .004), (.0115, .012), (.0100, .022), (.0095, .046), (.0105, .050), (.0105, .072), (.0088, .076), (0, .076)], 28, axis_frame(post[0], post[1] - post[0]))), 'black', steer)
    e0, e1 = post[1] + Vector((0, 0, -.004)), m((.2230, .3380, 1.2320))
    mesh_object('Mirror stalk ' + sd, merged(sweep([e0, e0.lerp(e1, .5), e1], superellipse(1, 1, 3, 20), (1, 0, .3), scale=[(.0125, .0070), (.0095, .0060), (.0072, .0052)]), lathe([(0, -.012), (.0080, -.010), (.0125, -.002), (.0125, .004), (0, .012)], 24, axis_frame(e1, (e1 - e0)))), 'black', steer)
    mirror_shell(sd, k)
    mesh_object('Mirror neck ' + sd, sweep(smooth_path([e1, m((.2180, .3560, 1.2370)), m((.2080, .3780, 1.2420))], 5), superellipse(1, 1, 2.6, 20), (1, 0, 0), scale=[(a, b) for a, b in zip(np.linspace(.0090, .0170, 11), np.linspace(.0085, .0170, 11))]), 'matte', steer)
rs = Vector((.2870, -.1720, 1.1010))
mesh_object('Brake reservoir', merged(rbox((.044, .062, .036), .005, Matrix.Translation(rs + Vector((0, 0, -.002))), 3), rbox((.047, .065, .008), .003, Matrix.Translation(rs + Vector((0, 0, .0190))), 3)), 'black', steer)
mesh_object('Reservoir window', lathe([(.0085, 0), (.0085, .0012), (.0060, .0018), (0, .0010)], 26, axis_frame(rs + Vector((-.0222, .006, -.004)), (-1, 0, 0))), 'panel', steer)
mesh_object('Reservoir screws', merged(*[lathe([(.0040, -.001), (.0040, .0010), (0, .0012)], 16, axis_frame(rs + Vector((0, d, .0230)), (0, 0, 1))) for d in (-.022, .022)]), 'steel', steer)
mesh_object('Reservoir stay', bar(rs + Vector((.004, -.004, -.018)), Vector((.2820, -.1860, 1.0760)), .024, .014, .003), 'black', steer)
for nm, pts, r in (('Brake line', [(.296, -.160, 1.076), (.330, -.128, 1.052), (.372, -.104, 1.006), (.400, -.085, .975), (.4050, -.080, .960)], .0040),
                   ('Clutch cable', [(.292, .172, 1.070), (.345, .136, 1.050), (.400, .100, 1.000), (.420, .060, .950), (.428, .048, .900)], .0045),
                   ('Throttle cable', [(.226, -.232, 1.056), (.262, -.195, 1.050), (.316, -.142, 1.036), (.372, -.098, .996), (.405, -.060, .955)], .0036),
                   ('Switch wiring', [(.228, .228, 1.056), (.268, .185, 1.050), (.322, .130, 1.026), (.390, .085, .985), (.412, .050, .945)], .0040)):
    mesh_object(nm, tube(pts, r, 8, n=10), 'rubber', steer)

# --- Headlamp with its T-shaped daytime lamp ---
lc = Vector(F.LAMP)
f = axis_frame(lc, (1, 0, 0))
LR = .0935
mesh_object('Headlamp shell', lathe([(0, -.0900), (.0420, -.0890), (.0600, -.0800), (.0740, -.0640), (.0830, -.0460), (.0882, -.0260), (.0890, -.0225), (.0915, -.0220), (LR, -.0190), (LR, .0010), (.0905, .0045), (.0880, .0052), (.0800, .0030), (.0790, .0000)], 110, f), 'gloss', steer)
mesh_object('Headlamp lens', lathe([(.0800, .0026), (.0740, .0056), (.0540, .0102), (.0280, .0130), (0, .0138)], 100, f), 'lens', steer)
mesh_object('Headlamp bowl', lathe([(.0800, .0010), (.0790, -.0080), (.0760, -.0160), (0, -.0170)], 90, f), 'panel', steer)
lf = Matrix((Vector((0, 1, 0)), Vector((0, 0, 1)), Vector((1, 0, 0)))).transposed().to_4x4()
lf.translation = lc
# Seen from the front the T spans the upper glass and its stem narrows downwards.
tee = soften([(.0430, .0570), (-.0430, .0570), (-.0400, .0440), (-.0170, .0330), (-.0125, .0230), (-.0062, -.0440), (.0062, -.0440), (.0125, .0230), (.0170, .0330), (.0400, .0440)], .0012, 2)
arc_ = [(.0745 * cos(t), .0745 * sin(t)) for t in np.radians(np.linspace(54, 126, 15))]
mesh_object('Lamp brow', plate_of(arc_ + [(-.0440, .0585), (.0440, .0585)], .0080, lf @ Matrix.Translation((0, 0, -.0060)), .001), 'matte', steer)
mesh_object('Daytime lamp', plate_of(tee, .0100, lf @ Matrix.Translation((0, 0, -.0040)), .0015), 'drl', steer)
cup = lambda s_, pts: [(s_ * a, b) for a, b in pts][::s_]
up_c, dn_c = [(.0200, .0280), (.0420, .0390), (.0600, .0330), (.0715, .0100), (.0715, -.0080), (.0155, -.0080)], [(.0150, -.0120), (.0710, -.0120), (.0610, -.0370), (.0400, -.0560), (.0115, -.0520)]
mesh_object('Headlamp mirrors', merged(*[plate_of(soften(cup(s_, q), .003), .0100, lf @ Matrix.Translation((0, 0, -.0070)), .003) for s_ in (1, -1) for q in (up_c, dn_c)]), 'reflector', steer)
mesh_object('Headlamp ribs', merged(*[bar(lf @ Vector((s_ * a, b0, -.0066)), lf @ Vector((s_ * a, b1, -.0066)), .0012, .0014, 0, (1, 0, 0)) for s_ in (1, -1) for a in np.arange(.0230, .0660, .0050) for b0, b1 in ((-.0050, .0270), (-.0360, -.0150))]), 'chrome', steer)
mesh_object('Lamp bracket', merged(*[bar((.4800, k * .0660, .8700), (fork_x(.880) + .010, k * .0720, .8780), .040, .010, .003, (0, 1, 0)) for k in (1, -1)]), 'black', steer)
IB = Vector((.4640, 0, .9600))
mesh_object('Indicator bar', merged(rbox((.060, .150, .030), .010, Matrix.Translation(IB) @ Matrix.Rotation(.20, 4, 'Y'), 4), rbox((.040, .182, .022), .008, Matrix.Translation(IB + Vector((-.012, 0, -.006))), 4), bar(IB + Vector((-.020, 0, -.004)), top + Vector((.030, 0, .004)), .110, .020, .005)), 'black', steer)


def pod(name, c, k, parent, back=1):
    """Blade-shaped indicator: blunt tip, a light tube wrapped round the outer half, body tapering away behind. c is the middle of its face."""
    o = [(-.0570, .0065), (-.0400, .0095), (.0100, .0150), (.0480, .0105), (.0560, .0085), (.0570, -.0070), (.0480, -.0100), (.0100, -.0135), (-.0400, -.0100), (-.0570, -.0065)]
    fr = Matrix((Vector((0, 1, 0)), Vector((0, 0, 1)), Vector((1, 0, 0)))).transposed().to_4x4()
    fr.translation = c
    rows = []
    for d, sx, sz in ((0, .95, .88), (-.0020, 1, 1), (-.0100, 1, 1), (-.0240, .93, .80), (-.0330, .80, .42), (-.0350, .74, .25)):
        rows.append([fr @ Vector((k * (a * sx - .003 * (1 - sx)), b_ * sz, back * d)) for a, b_ in soften(o, .003)])

    def build(bm):
        R_v = [[bm.verts.new(p) for p in r] for r in rows]
        n = len(R_v[0])
        for a, b_ in zip(R_v, R_v[1:]):
            for i in range(n):
                bm.faces.new((a[i], a[(i + 1) % n], b_[(i + 1) % n], b_[i]))
        bm.faces.new(R_v[0])
        bm.faces.new(R_v[-1])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh_object(name, build, 'matte', parent, sharp=28)
    q = [(-.0100, .0108), (.0100, .0126), (.0470, .0086), (.0525, .0064), (.0530, -.0050), (.0460, -.0080), (.0100, -.0114), (-.0360, -.0086), (-.0340, -.0056), (.0080, -.0066), (.0330, -.0042), (.0400, .0008), (.0330, .0044), (.0080, .0066), (-.0100, .0070)]
    q = [(k * a, b_) for a, b_ in soften(q, .0012, 2)][::k]
    mesh_object(name + ' lens', plate_of(q, .0030, fr @ Matrix.Translation((0, 0, back * (.0016 if back > 0 else -.0014))), .0006), 'clear', parent)


for sd, k in (('L', 1), ('R', -1)):
    pod('Front indicator ' + sd, Vector((.4560, k * .1810, .9490)), k, steer)
    mesh_object('Front indicator stem ' + sd, rod((.4470, k * .0850, .9495), (.4470, k * .1330, .9495), .0095, 24), 'rubber', steer)

# --- Dial, on an arm to the rider's left of the bar clamps ---
pf = P('F', 534.6, 43.4, .103)
pb = P('F', 563.8, 59.2, .103)
nd = (pf - pb).normalized()
f = axis_frame(pf, nd)
D_ = (pf - pb).length
r = F.POD_R
mesh_object('Dial case', lathe([(0, -D_), (r * .62, -D_), (r * .84, -D_ * .84), (r * .93, -D_ * .62), (r * .955, -D_ * .60), (r * .955, -D_ * .40), (r * .985, -D_ * .38), (r, -D_ * .30), (r, -.003), (r * .975, 0), (r * .93, 0), (r * .92, -.003)], 90, f), 'matte', steer)
mesh_object('Dial ribs', merged(*[bar(f @ Vector((r * .960 * cos(a), r * .960 * sin(a), -D_ * .60)), f @ Vector((r * .960 * cos(a), r * .960 * sin(a), -D_ * .41)), .0042, .0030, .0004, f.to_3x3() @ Vector((cos(a), sin(a), 0))) for a in np.linspace(0, 2 * pi, 40, endpoint=False)]), 'matte', steer)
bp = lambda q, z_: f @ Vector((q[0], q[1], -D_ - z_))
hx_ = [(.030 * cos(a), .030 * sin(a)) for a in np.radians(np.arange(30, 390, 60))]
hb = Matrix.Translation(f.to_3x3() @ Vector((0, 0, -D_ - .0010))) @ f
mesh_object('Dial back plate', merged(plate_of(soften(hx_, .004), .0050, hb, .0015), plate_of(soften([(a * .72, b * .72) for a, b in hx_], .003), .0050, Matrix.Translation(f.to_3x3() @ Vector((0, 0, -.0022))) @ hb, .001)), 'black', steer)
mesh_object('Dial back screws', merged(*[lathe([(.0042, -.002), (.0042, .0012), (0, .0014)], 18, axis_frame(f @ Vector((.0345 * cos(a), .0345 * sin(a), -D_ * .985)), -nd)) for a in np.radians((0, 180))]), 'steel', steer)
mesh_object('Dial glass', lathe([(r * .930, -.0022), (0, -.0022)], 80, f), 'panel', steer)
ud = Vector((0, 0, 1))
ud = (ud - nd * ud.dot(nd)).normalized()
tf = Matrix((ud.cross(nd), ud, nd)).transposed().to_4x4()
tf.translation = pf + nd * (-.0018)
circ = lambda q, a0, a1, n: [(q * cos(t), q * sin(t)) for t in np.radians(np.linspace(a0, a1, n))]
seg = [p for p in circ(.0350, -62, 242, 60)]
flat_shape('Dial screen', [seg], tf @ Matrix.Translation((0, .0010, 0)), 0, .0004, 'screen', steer)
T_ = lambda nm, body, size, x_, y_, mat='ink': text_object(nm, body, size, tf @ Matrix.Translation((x_, y_, .0004)), mat, .0002, steer)
T_('Dial speed', '24', .0200, -.003, .0080)
T_('Dial unit', 'km/h', .0046, .0160, .0060)
T_('Dial gear', 'N', .0090, -.0230, -.0090)
T_('Dial trip', '130.6 km', .0052, .0080, -.0080)
T_('Dial mode', 'URBAN', .0050, 0, -.0220)
T_('Dial clock', '8:30', .0046, -.004, .0220)
mesh_object('Dial scale', merged(*[bar(tf @ Vector((q0 * cos(a), q0 * sin(a) + .0010, .0004)), tf @ Vector((.0335 * cos(a), .0335 * sin(a) + .0010, .0004)), .0006, .0003, 0, nd) for i, a in enumerate(np.radians(np.linspace(200, 20, 49))) for q0 in [.0305 if i % 4 else .0285]]), 'ink', steer)
hs_ = [[tuple((np.array(p) - (1.2, .5)) * .0095) for p in F.HORSE]]
flat_shape('Dial horse', hs_, tf @ Matrix.Translation((0, -.0430, .0002)), 0, .0003, 'white', steer)
arm0, arm1 = Vector((.3170, .0580, 1.0220)), pf - nd * (D_ * .62) - ud * (r * .70)
mesh_object('Dial arm', merged(sweep([arm0, arm0.lerp(arm1, .5), arm1, pf - nd * (D_ * .7)], superellipse(1, 1, 5, 24), (nd.x, nd.y, nd.z), scale=[(.0140, .0060), (.0200, .0065), (.0300, .0070), (.0340, .0070)]), rod(arm0 + Vector((-.004, -.010, 0)), arm0 + Vector((-.004, .016, 0)), .0110, 24)), 'black', steer)
studs('Dial arm bolts', [(arm0 + Vector((-.006, .010, .012)), .0050)], 1, 'steel', steer)
# Number plate under the lamp.
fr = Matrix((Vector((0, 1, 0)), Vector((-.10, 0, .995)), Vector((.995, 0, .10)))).transposed().to_4x4()
fr.translation = Vector((.5650, 0, .7480))
mesh_object('Plate front', plate_of(rr_(.2850, .0450, .008), .0040, fr, .0010), 'plate', steer)
flat_shape('Plate front field', [rr_(.2720, .0330, .003)], fr @ Matrix.Translation((0, 0, .0004)), 0, .0008, 'plate', steer)
mesh_object('Plate front screws', merged(*[lathe([(.0042, -.002), (.0042, .0012), (0, .0014)], 18, fr @ Matrix.Translation((y_, 0, .0004))) for y_ in (-.0500, .0500)]), 'steel', steer)
mesh_object('Plate front stays', merged(rbox((.160, .026, .010), .003, fr @ Matrix.Translation((0, 0, -.0095)), 2), *[bar((.5530, k * .050, .7480), (low.x + .016, k * .050, low.z), .026, .012, .003) for k in (1, -1)]), 'black', steer)

# --- Tank and seat ---
tank = load_part('Tank', ['paint'], keep=1.7)
tt = meets(tank)
p0, p1 = F.one('F', -.166, 340.0, 178.6), F.one('F', -.186, 485.0, 184.0)
R_, O_, N1_, I_, N2_ = F.RONIN
# On the tank the R has no tail and the O is open below, so all five letters stand on one line.
flat_r = [[(a, max(b, .19)) for a, b in R_[0]]]
flat_r = [[q for i, q in enumerate(flat_r[0]) if i == 0 or q != flat_r[0][i - 1]]]
word_ = [flat_r, [F.OPEN_O], N1_, I_, N2_]
q0, q1 = F.one('F', -.186, 450.6, 169.8), F.one('F', -.190, 487.6, 170.2)
for sd, k in (('L', 1), ('R', -1)):
    if k < 0:
        a_, b_ = p0, p1
        h0, h1 = q0, q1
    else:
        a_, b_ = p1, p0
        h0, h1 = q0, q1
    big = logo(word_, a_, b_, .0540, k, .19)
    lettering('Tank name ' + sd, big, k, 'graphic', tank, .0003, .0002, .006)
    # The running horse faces forwards on both sides.
    horse = logo([[F.HORSE]], h0, h1, .0415, k)
    lettering('Tank horse ' + sd, horse, k, 'gloss', tank, .0006, .0022, .005)
cap_a, cap_b = P('F', 444, 98.3, 0), P('F', 485, 106, 0)
mid = (cap_a + cap_b) / 2
hit, nn, _, _ = tt.ray_cast(Vector((mid.x, 0, 1.3)), Vector((0, 0, -1)))
f = axis_frame(hit - Vector((0, 0, .0040)), Vector((nn.x, 0, nn.z)))
mesh_object('Fuel cap ring', lathe([(.0520, -.008), (.0520, .0040), (.0500, .0060), (.0400, .0062), (.0385, .0040), (.0385, -.002)], 90, f), 'alloy')
mesh_object('Fuel cap', lathe([(.0385, .0030), (.0375, .0056), (.0340, .0062), (.0240, .0062), (.0238, .0050), (0, .0050)], 72, f), 'black')
mesh_object('Fuel cap key plate', lathe([(.0290, .0050), (.0290, .0086), (.0275, .0100), (0, .0104)], 64, f), 'alloy')
mesh_object('Fuel cap lock', merged(rbox((.034, .0120, .0024), .001, f @ Matrix.Translation((0, 0, .0104)), 2)), 'steel')
mesh_object('Fuel cap screws', merged(*[lathe([(.0036, .0050), (.0036, .0072), (.0024, .0080), (0, .0080)], 14, f @ Matrix.Translation((.0452 * cos(a), .0452 * sin(a), 0))) for a in np.linspace(0, 2 * pi, 7, endpoint=False) + .2]), 'steel')
seat_ = load_part('Seat', ['seat'], keep=1.6)


def piping(name, pts, y):
    """The red thread line, laid on both sides of the seat."""
    q = smooth_path([Vector((a, 0, b)) for a, b in F.s('F', -y, pts)], 8)
    dense = []
    for a, b in zip(q, q[1:]):
        n = max(1, int((b - a).length / .0011))
        dense += [a.lerp(b, i / n) for i in range(n)]
    segs = [(dense[i], dense[min(i + 4, len(dense) - 1)]) for i in range(0, len(dense) - 5, 5)]
    for sd, k in (('L', 1), ('R', -1)):
        ob = mesh_object(f'{name} {sd}', merged(*[bar(Vector((a.x, k * .19, a.z)), Vector((b.x, k * .19, b.z)), .0010, .0005, 0, (0, k, 0)) for a, b in segs]), 'stitch')
        conform(ob, seat_, (0, k, 0), .0002)


piping('Seat piping', F.SEAT_LINE[1:-1], .11)
st_ = meets(seat_)
cross = []
for i in range(120):
    y = -.108 + .216 * i / 119
    hit = st_.ray_cast(Vector((-.560 - .030 * (1 - (y / .11) ** 2), y, 1.2)), Vector((0, 0, -1)))[0]
    if hit:
        cross.append(hit + Vector((0, 0, .0004)))
mesh_object('Seat cross seam', merged(*[bar(a, b, .0012, .0006, 0) for a, b in zip(cross[::2], cross[1::2])]), 'stitch')
# The name sewn on the seat behind the seam.
sf = Matrix((Vector((0, -1, 0)), Vector((1, 0, 0)), Vector((0, 0, 1)))).transposed().to_4x4()
cu_ = logo(F.RONIN, (-.040, 0), (.040, 0), .0118, 1, .5)
ob = flat_shape('Seat name', [r for g in cu_ for r in g], sf @ Matrix.Translation((0, -.622, .95)), 0, .0004, 'stitch')
conform(ob, seat_, (0, 0, 1), .0003)

# --- Side covers, body and scoops ---
rc_ = lambda x, z: float(F.cover_y(x, z))
for sd, k in (('L', 1), ('R', -1)):
    load_part('Side body ' + sd, ['guard'], keep=1.5)
    cov = load_part('Side cover ' + sd, ['black', 'gloss'], keep=1.6)
    sc = load_part('Air scoop ' + sd, ['alloy', 'matte'], keep=1.6)
    # Broad R on the sunken panel.
    r_big = [[(330, 223.6), (359.6, 223.6), (366.6, 229), (361.6, 240), (353, 243.2), (361, 253.6), (343, 253.8), (333.6, 242.2), (328, 247), (322, 258.8), (307.4, 258.8), (318, 233.8), (348, 233.6), (349.6, 230.8), (330, 230.8)],
             [(280.6, 238), (311.4, 238.2), (303.6, 257), (301, 257)]]
    if k > 0:       # the left cover, from the left-hand picture: here too the R reads forwards
        cut = lambda pts: [(480 + X * .1611, 310 + Y * .1613) for X, Y in pts]
        r_big = [cut([(163, 162), (515, 150), (531, 178), (497, 262), (456, 272), (504, 334), (398, 334), (366, 292), (332, 292), (302, 334), (196, 334), (236, 220), (438, 212), (450, 200), (196, 208)]),
                 cut([(466, 274), (530, 238), (706, 240), (668, 288), (500, 312)])]
    for i, q in enumerate(r_big):
        ob = skin(f'Cover graphic {i + 1} {sd}', [F.s('F', -.160, q) if k < 0 else F.s('C', .160, q)], lambda x, z: .20, .0004, k, 'shade', .010)
        conform(ob, cov, (0, k, 0), .0003)
    a_, b_ = F.one('F', -.164, 286.6, 231.6), F.one('F', -.170, 328.0, 230.6)
    if k > 0:
        a_, b_ = b_, a_
    lettering('Cover name ' + sd, logo(F.RONIN, a_, b_, .0190, k), k, 'white', cov, .0006, .0006, .004)
    dots = [W_(k, X, Y, .2) for X, Y in ((404.6, 226.4), (407.8, 226.4), (411, 226.4), (403.2, 230.4), (406.4, 230.4), (409.6, 230.4))]
    ob = mesh_object('Scoop ribs ' + sd, merged(*[rbox((.0070, .0016, .0034), .0006, Matrix.Translation(p)) for p in dots]), 'black')
    conform(ob, sc, (0, k, 0), .0003)
    # Lower fairing with its three pressed bars.
    box_ = ro([(300, 282), (357, 281.6), (358, 303), (357, 312), (350, 319.6), (341, 319), (329, 313), (313, 298.6), (301, 287)], .160, .008, 6)
    skin('Lower fairing ' + sd, [box_], lambda x, z: .1680 - .0060 * max(0, (z - .490) / .02), .040, k, 'guard', .010)
    for i, (x0, x1, y0) in enumerate(((315.6, 341, 299.4), (320, 336, 303.4), (338, 351.6, 303.9), (333, 351.6, 307.8))):
        skin(f'Fairing bar {i + 1} {sd}', [F.s('F', -.158, [(x0, y0), (x1, y0), (x1, y0 + 1.1), (x0, y0 + 1.1)])], lambda x, z: .1686, .0012, k, 'black')
    # Grille of the inner body beside the scoop.
    skin('Body vent ' + sd, [ro([(387, 251), (404, 252), (400.6, 262), (391, 269.6), (382.6, 270), (384.6, 262)], .150, .004)], lambda x, z: .1500, .040, k, 'guard', .012)
    for i in range(3):
        skin(f'Body vent slat {i + 1} {sd}', [F.s('F', -.150, [(388.6 - .9 * i, 255 + 4.6 * i), (401 - 1.6 * i, 255 + 4.6 * i), (400 - 1.6 * i, 257.6 + 4.6 * i), (387.6 - .9 * i, 257.6 + 4.6 * i)])], lambda x, z: .1506, .002, k, 'ink')

# --- Tail ---
load_part('Tail unit', ['guard', 'tail'], keep=1.6)
load_part('Rear mudguard', ['fender'], keep=1.5)
tl = [P('F', X, Y, 0) for X, Y in ((58, 199.6), (50, 203.6), (43, 210), (36, 218), (30, 228), (25.4, 240))]
wd = [(.0580, .0080), (.0520, .0100), (.0480, .0115), (.0440, .0120), (.0420, .0120), (.0400, .0110)]
sm = smooth_path(tl, 5)
uu = np.linspace(0, 5, len(sm))
mesh_object('Tail arm', sweep(sm, superellipse(1, 1, 4, 24), (0, 0, 1), scale=[(float(np.interp(q, range(6), [a[0] for a in wd])), float(np.interp(q, range(6), [a[1] for a in wd]))) for q in uu]), 'guard')
mesh_object('Tail arm top', merged(slab(ro([(56, 204), (40, 204), (22, 204.4), (22, 215.6), (31, 218), (44, 213)], .040, .003), .0400, .0800, 1, .004), slab(ro([(24, 206), (8, 207), (6, 213.6), (24, 214)], .030, .002), .0600, .1200, 1, .003)), 'guard')
mesh_object('Tail arm cheeks', merged(*[slab(ro([(56, 201), (74, 205), (62, 213), (50, 219), (42, 227), (38, 236), (26, 238), (24, 218), (38, 209)], .056, .004), k * .0560 if False else .0560, .0120, k, .003) for k in (1, -1)]), 'guard')
bk = lambda c, d=Vector((-1, 0, .22)): (lambda n: (lambda u: (lambda m: (setattr(m, 'translation', c), m)[1])(Matrix((u.cross(n), u, n)).transposed().to_4x4()))((Vector((0, 0, 1)) - n * n.z).normalized()))(d.normalized())
rx_ = P('F', 20.4, 225.6, 0)
mesh_object('Rear reflex', plate_of(rr_(.0760, .0320, .003), .0100, bk(rx_, Vector((-1, 0, 0)))), 'reflex')
mesh_object('Rear reflex seat', plate_of(rr_(.0860, .0420, .004), .0200, bk(rx_ + Vector((.0050, 0, 0)), Vector((-1, 0, 0)))), 'guard')
hg = [(20, 236), (34, 236), (34, 246), (22, 260), (12, 268), (3, 279.6), (0, 278), (10, 256), (15, 243)]
mesh_object('Plate hanger', merged(*[slab(ro(hg, k_, .003), k_, .0060, 1, .0015) for k_ in (.0860, .0060, -.0800)], slab(F.s('F', 0, [(18, 240), (22, 240), (3, 279), (0, 278)]), .0880, .1760, 1, .001), rbox((.030, .176, .024), .006, Matrix.Translation(P('F', 25, 240, 0)), 3)), 'guard')
c4 = [P('F', 16.4, 236.5, 0) + Vector((-.006, 0, 0)), P('F', -1.6, 272.5, 0) + Vector((-.006, 0, 0))]
up_ = (c4[0] - c4[1]).normalized()
pr_ = bk((c4[0] + c4[1]) / 2, Vector((-up_.z, 0, up_.x)))
hp = (c4[0] - c4[1]).length
mesh_object('Plate rear', plate_of(rr_(.2000, hp, .008), .0040, pr_, .001), 'plate')
flat_shape('Plate rear field', [rr_(.1880, hp - .012, .003)], pr_ @ Matrix.Translation((0, 0, .0004)), 0, .0008, 'plate')
mesh_object('Plate rear screws', merged(*[lathe([(.0042, 0), (.0042, .0016), (0, .0020)], 18, pr_ @ Matrix.Translation((s_ * .0750, hp / 2 - .014, 0))) for s_ in (1, -1)]), 'steel')
for sd, k in (('L', 1), ('R', -1)):
    c = W_(k, 45, 213.6, .1400) + Vector((-.012, 0, 0))
    pod('Rear indicator ' + sd, c, k, None, -1)
    mesh_object('Rear indicator stem ' + sd, rod(Vector((c.x + .010, k * .050, c.z)), Vector((c.x + .010, k * .0920, c.z)), .0100, 24), 'rubber')
    c = W_(k, 24.2, 250, .0960)
    f = axis_frame(c, (0, k, 0))
    mesh_object('Side reflector ' + sd, lathe([(.0258, -.004), (.0258, .0020), (.0240, .0034), (0, .0038)], 48, f), 'amber')
    mesh_object('Side reflector seat ' + sd, lathe([(0, -.012), (.0274, -.012), (.0274, .0008), (.0258, .0008)], 48, f), 'black')
    c = W_(k, 42.4, 244, .0560)
    mesh_object('Plate lamp boss ' + sd, merged(lathe([(0, -.030), (.0220, -.030), (.0255, -.026), (.0255, .0010), (.0235, .0030), (.0120, .0030), (.0110, .0010), (0, .0010)], 40, axis_frame(c, (0, k, 0))), bar(c + Vector((0, -k * .014, 0)), Vector((W_(k, 28, 236, .05).x, k * .042, W_(k, 28, 236, .05).z)), .020, .016, .003, (0, k, 0))), 'black')
mesh_object('Plate lamp', rbox((.018, .040, .012), .003, Matrix.Translation(P('F', 18.6, 235.4, 0)), 2), 'black')

# --- Frame ---
for sd, k in (('L', 1), ('R', -1)):
    m = mir(k)
    tp = [W_(k, X, Y, y) for X, Y, y in ((116, 187, .0720), (150, 192.6, .0880), (184, 199.6, .1000), (202, 206.4, .1070), (225, 220, .1120), (250, 240.6, .1160), (283, 272.6, .1160), (300, 288, .1120))]
    mesh_object('Rear frame tube ' + sd, tube(tp, .0135, 6, n=24), 'frame')
    gs = [(213, 199), (240, 203), (252, 206), (246, 214), (249, 226), (258, 240), (250, 240), (232, 224), (214, 207)]
    mesh_object('Seat gusset ' + sd, slab(ro(gs, .118, .003), .1240, .0080, k, .002), 'frame')
    mesh_object('Seat gusset plug ' + sd, lathe([(.0150, -.006), (.0150, .0020), (.0130, .0036), (0, .0040)], 34, axis_frame(W_(k, 238, 213.4, .1240), (0, k, 0))), 'alloy' if k > 0 else 'frame')
    tp = [W_(k, X, Y, y) for X, Y, y in ((238, 206, .1080), (280, 203, .1020), (320, 200, .0960), (380, 200, .0840), (440, 200, .0700))]
    mesh_object('Seat tube ' + sd, tube(tp, .0120, 6, n=22), 'frame')
    # Two bent tubes carry the pillion footrest.
    o1 = [W_(k, X, Y, y) for X, Y, y in ((253.6, 247, .1240), (251.6, 256, .1420), (249, 275, .1560), (247, 300, .1620), (246.4, 314, .1640), (249, 322, .1640), (255, 324, .1640), (259, 319, .1640))]
    o2 = [W_(k, X, Y, y) for X, Y, y in ((284, 273, .1240), (279, 281, .1420), (270.6, 296, .1560), (263, 312, .1620), (256.4, 329, .1640), (251, 344, .1640))]
    mesh_object('Footrest hanger ' + sd, merged(tube(o1, .0085, 6, n=18), tube(o2, .0085, 6, n=18), slab(ro([(246, 326), (255, 322), (258, 332), (254, 345), (244, 338)], .164, .003), .1700, .0100, k, .002)), 'frame')
    ph = W_(k, 250, 336, .1760)
    e_ = W_(k, 227, 305, .1880)
    d_ = (e_ - ph).normalized()
    mesh_object('Pillion peg ' + sd, merged(bar(ph, e_, .020, .024, .005, (0, k, 0)), *[bar(ph.lerp(e_, t) + Vector((0, k * .0120, 0)) - d_ * .002, ph.lerp(e_, t) + Vector((0, k * .0120, 0)) + d_ * .002, .018, .004, .001, (0, k, 0)) for t in np.linspace(.2, .9, 9)]), 'rubber')
    mesh_object('Pillion peg joint ' + sd, merged(rbox((.024, .024, .024), .005, Matrix.Translation(ph + d_ * -.004), 3)), 'black')
    # Twin tubes in front of the engine, with the engine plates.
    dn = [Vector((fork_x(.84) - .072, k * .030, .840)), W_(k, 543, 198, .0620), W_(k, 524, 222, .0800), W_(k, 503, 252, .0900), W_(k, 478, 301, .0940), W_(k, 470, 318, .0940)]
    mesh_object('Down tube ' + sd, tube(dn, .0130, 6, n=20), 'frame')
    ep = [(503, 263), (509, 268), (511, 276), (500, 292), (488, 311), (479, 309), (478, 302), (490, 282)]
    mesh_object('Engine plate ' + sd, slab(ro(ep, .100, .003), .1060, .0060, k, .001), 'black')
    studs('Engine plate bolts ' + sd, [(W_(k, X, Y, .1070), r) for X, Y, r in ((502.2, 275.4, .0092), (495.2, 287.4, .0092), (482, 305.6, .0060))], k, 'steel')
    tt_ = [Vector((fork_x(.86) - .066, k * .026, .855)), m((.2300, .0420, .8300)), m((.1000, .0480, .7900)), m((-.0500, .0600, .7600)), m((-.2000, .0850, .7400))]
    mesh_object('Top tube ' + sd, tube(tt_, .0140, 6, n=18), 'frame')
    nose = [(533, 146), (538, 147), (556, 153.4), (556, 176), (546, 181), (538, 184), (536, 187.6), (541, 178), (543, 167), (540, 157)]
    mesh_object('Head shroud ' + sd, slab(ro(nose, .070, .004), .0760, .0200, k, .005), 'guard')
    mesh_object('Middle tube ' + sd, tube([W_(k, 322, 200, .0880), W_(k, 334, 230, .0900), W_(k, 345, 262, .0960), W_(k, 356, 296, .1000), W_(k, 362, 330, .1020), W_(k, 368, 360, .1020)], .0140, 6, n=20), 'frame')
    pv = [(350, 316), (358, 307), (370, 309), (371, 322), (368, 338), (374, 346), (384, 352), (387, 366), (379, 384), (366, 380), (355, 364), (351, 345)]
    mesh_object('Pivot plate ' + sd, slab(ro(pv, .140, .006), .1460, .0200, k, .004), 'black')
    pc = W_(k, 361, 320, .1460)
    mesh_object('Pivot cap ' + sd, merged(lathe([(.0215, -.004), (.0215, .0050), (.0190, .0068), (.0150, .0050), (.0120, .0050), (0, .0050)], 44, axis_frame(pc, (0, k, 0)))), 'rubber')
    studs('Pivot bolt ' + sd, [(pc + Vector((0, k * .0055, 0)), .0085)], k, 'steel')
    mesh_object('Lower frame rail ' + sd, tube([W_(k, 370, 362, .0880), W_(k, 390, 372, .0820), W_(k, 440, 374, .0800), W_(k, 474, 364, .0820), W_(k, 486, 340, .0880), W_(k, 480, 312, .0920)], .0120, 6, n=18), 'frame')
    # Heel plate with its slot.
    hp_ = ro([(312.4, 321), (316, 316), (331, 315.4), (338, 321), (345, 327), (350.6, 330), (351, 352), (343, 356.6), (333, 355), (313.4, 336)], .170, .004)
    sl_ = ro([(319, 324), (327, 323.4), (327.4, 343.6), (325, 343.6), (319, 337)], .170, .0015)
    skin('Heel plate ' + sd, [hp_, sl_], lambda x, z: .1700, .0060, k, 'matte', .010)
    skin('Heel plate rim ' + sd, [hp_, inset(hp_, .0085)], lambda x, z: .1730, .0040, k, 'matte', .010)
    studs('Heel plate bolts ' + sd, [(W_(k, X, Y, .1735), .0076) for X, Y in ((349.6, 332.4), (349.6, 350.4))] + [(W_(k, 341.6, 319, .1695), .0076)], k, 'steel')
    mesh_object('Heel plate posts ' + sd, merged(*[rod(W_(k, X, Y, .1100), W_(k, X, Y, .1690), .0085, 18) for X, Y in ((349.6, 332.4), (349.6, 350.4))]), 'black')
hs0, hs1 = low + Vector((-.052, 0, .026)), top + Vector((-.052, 0, -.0437))
mesh_object('Headstock', rod(hs0, hs1, .0280, 32), 'frame')
mesh_object('Backbone', bar(hs1 + Vector((-.030, 0, -.050)), (.020, 0, .790), .050, .050, .008), 'frame')
mesh_object('Frame cross tubes', merged(rod((-.540, -.112, .712), (-.540, .112, .712), .0110), rod((-.350, -.112, .570), (-.350, .112, .570), .0120), rod((-.110, -.135, .412), (-.110, .135, .412), .0170), rod((-.090, -.100, .300), (-.090, .100, .300), .0120), rod((.190, -.094, .450), (.190, .094, .450), .0120)), 'frame')
mesh_object('Airbox', slab(ro([(262, 212), (320, 200), (420, 202), (424, 212), (398, 262), (372, 280), (312, 280), (286, 250)], .10, .010), .1080, .2160, 1, .010), 'matte')
mesh_object('Seat base', slab(ro([(118, 171), (190, 197), (250, 206), (322, 200), (322, 190), (200, 186), (130, 166)], .07, .004), .0850, .170, 1, .004), 'matte')
mesh_object('Tail tray', slab(ro([(112, 186), (150, 194), (190, 206), (216, 224), (222, 218), (196, 200), (150, 186), (120, 180)], .07, .003), .0800, .160, 1, .003), 'matte')

# --- Swinging arm, shock, chain ---
for sd, k in (('L', 1), ('R', -1)):
    a = [Vector((x, k * y, z)) for x, y, z in ((-.7450, .1280, .3010), (-.6785, .1280, .3090), (-.5600, .1260, .3260), (-.4000, .1200, .3500), (-.2500, .1140, .3780), (-.1100, .1060, .4080))]
    sm = smooth_path(a, 5)
    mesh_object('Swinging arm ' + sd, sweep(sm, superellipse(1, 1, 6, 28), (0, 0, 1), scale=[(.0130, float(np.interp(i, [0, 5, 12, 25], [.0200, .0270, .0290, .0310]))) for i in range(len(sm))]), 'black', sharp=30)
    ax_ = axis_frame(Vector((-AXLE_X, k * .1410, RR)), (0, k, 0))
    slope = Matrix.Rotation((-1 if k > 0 else 1) * -.14, 4, 'Z')
    mesh_object('Axle block ' + sd, merged(rbox((.0880, .0060, .0520), .003, Matrix.Translation((-.6950, k * .1420, .3060)) @ Matrix.Rotation(-.14, 4, 'Y'), 2), rbox((.0300, .0120, .0200), .003, Matrix.Translation((-.7020, k * .1450, .3050)) @ Matrix.Rotation(-.14, 4, 'Y'), 2)), 'black')
    ax_ = axis_frame(Vector((-AXLE_X, k * .1480, RR)), (0, k, 0))
    mesh_object('Axle nut ' + sd, merged(lathe([(.0165, -.004), (.0165, .0030), (0, .0030)], 34, ax_), lathe([(.0130, .002), (.0130, .0100), (.0112, .0120), (0, .0120)], 6 if k < 0 else 34, ax_)), 'steel')
mesh_object('Rear spindle', rod((-AXLE_X, -.148, RR), (-AXLE_X, .148, RR), .0085), 'steel')
mesh_object('Rear spacers', merged(rod((-AXLE_X, -.118, RR), (-AXLE_X, -.0810, RR), .0170, 24), rod((-AXLE_X, .1030, RR), (-AXLE_X, .118, RR), .0170, 24)), 'black')
mesh_object('Swinging arm bridge', merged(rod((-.318, -.116, .366), (-.318, .116, .366), .0260, 28), rod((-.110, -.100, .408), (-.110, .100, .408), .0240, 28)), 'black')
gu = [(179, 322), (206, 301.4), (214, 298.6), (252, 298.6), (262, 303.6), (276, 314), (313, 314.6), (313, 326), (270, 332), (252, 339), (222, 336), (200, 330)]
mesh_object('Swinging arm gusset', merged(slab(ro(gu, .118, .005), .1210, .0100, -1, .003)), 'black')
mesh_object('Gusset rim', slab(ro([(179, 322), (206, 301.4), (214, 298.6), (252, 298.6), (262, 303.6), (258, 306), (250, 303), (214, 303), (186, 324)], .121, .001), .1240, .0060, -1, .002), 'black')
c = P('F', 217, 322.6, -.1210)
mesh_object('Gusset bush', lathe([(.0240, -.004), (.0240, .0060), (.0205, .0085), (.0185, .0060), (.0120, .0060), (.0110, .0085), (.0060, .0085), (.0055, .0060), (0, .0060)], 40, axis_frame(c, (0, -1, 0))), 'rubber')
s0, s1 = Vector((-.2330, 0, .4320)), Vector((-.3900, 0, .5700))
d_ = s1 - s0
g, L = axis_frame(s0, d_), d_.length
mesh_object('Shock body', lathe([(0, -.012), (.0160, -.012), (.0160, .016), (.0340, .020), (.0340, .030), (.0210, .031), (.0210, L * .60), (.0100, L * .61), (.0100, L * .86), (.0340, L * .87), (.0340, L * .94), (.0180, L * .95), (.0180, L + .010), (0, L + .010)], 40, g), 'iron')
mesh_object('Shock spring', coil(g @ Vector((0, 0, .032)), g @ Vector((0, 0, L * .865)), .0345, .0056, 7.0), 'spring')
sx, sz = F.one('C', CY, 505, 441)
chain_loop(sx, sz, .0330, -AXLE_X, RR, .1000, CY)
cg = [(604, 404), (650, 403.6), (700, 407), (740, 411), (783, 414.4), (770, 417), (740, 418.4), (726, 420.6), (722, 436), (716, 450), (706, 452.6), (692, 446), (680, 430), (650, 427), (604, 429)]
cl_ = ro
cgd = lo_(cg, .118, .003)
skin('Chain guard', [cgd], lambda x, z: .1180, .0030, 1, 'guard', .02)
mesh_object('Chain guard top', slab(F.s('C', .118, [(604, 403.4), (650, 402.8), (700, 406.2), (740, 410.2), (783, 414), (782, 415.4), (740, 412), (700, 408), (650, 404.8), (604, 405.2)]), .1180, .0420, 1, .0008), 'guard')
skin('Chain guard rib', [F.s('C', .118, [(606, 408), (650, 407.6), (700, 411), (760, 415), (740, 416.4), (700, 413.4), (650, 410.4), (606, 411)])], lambda x, z: .1192, .0018, 1, 'guard', .02)
cb = Vector((F.one('C', .118, 710, 446)[0], .1200, F.one('C', .118, 710, 446)[1]))
studs('Chain guard bolt', [(cb, .0085)], 1, 'steel', washer='black')
rcx = P('F', 137, 305, -.0860)
mesh_object('Rear caliper', merged(*[rbox((.066, w_, .050), .008, Matrix.Translation((rcx.x, y_, rcx.z - .006)) @ Matrix.Rotation(-.10, 4, 'Y'), 3) for w_, y_ in ((.0200, -.1030), (.0100, -.0740))], rbox((.050, .040, .014), .005, Matrix.Translation((rcx.x, -.0890, rcx.z + .020)), 3)), 'black')
mesh_object('Rear caliper bracket', merged(slab(ro([(118, 300), (134, 296), (150, 302), (158, 316), (154, 330), (140, 326), (124, 316)], .10, .004), .1140, .0050, -1, .001)), 'black')
mesh_object('Rear brake hose', tube([Vector(p) for p in ((rcx.x + .03, -.1050, rcx.z + .012), (-.5900, -.1180, .4600), (-.5000, -.1360, .4500), (-.4000, -.1380, .4250), (-.3000, -.1360, .4050), (-.2000, -.1340, .3600))], .0040, 6, n=10), 'rubber')
load_part('Hugger', ['guard'], keep=1.3)
mesh_object('Hugger stays', merged(*[bar(Vector((-.4100, k * .0700, .4620)), Vector((-.3600, k * .0900, .3860)), .030, .006, .002, (0, k, 0)) for k in (1, -1)]), 'guard')
fp_ = W_(-1, 264, 272, .1180)
mesh_object('Fluid pot', merged(rbox((.030, .030, .044), .006, Matrix.Translation(fp_), 3)), 'fluid')
mesh_object('Fluid pot lid', merged(rbox((.034, .034, .012), .004, Matrix.Translation(fp_ + Vector((0, 0, .026))), 3)), 'black')
mesh_object('Fluid hose', tube([fp_ + Vector((0, 0, -.020)), fp_ + Vector((.010, -.004, -.060)), Vector((-.3000, -.1300, .4600)), Vector((-.2000, -.1300, .4000))], .0040, 6, n=8), 'rubber')

# --- Engine ---
load_part('Engine case', ['iron'], keep=1.4)
rc = load_part('Clutch cover', ['engine'], keep=1.8)
lcov = load_part('Alternator cover', ['engine'], keep=1.8)
rtree, ltree = meets(rc), meets(lcov)
# Letters on both covers.
a_, b_ = F.one('F', -.166, 386.6, 327.0), F.one('F', -.166, 417.6, 327.0)
lettering('Clutch name', logo(F.TVS, a_, b_, .0290, -1), -1, 'white', rc, .0004, .0012, .005)
a_, b_ = F.one('C', .190, 459.6, 434.6), F.one('C', .190, 487.4, 433.8)
lettering('Alternator name', logo(F.TVS, a_, b_, .0265, 1), 1, 'alloy', lcov, .0004, .0010, .005)
f = axis_frame(Vector((F.TVS_C[0], -.1740, F.TVS_C[1])), (0, -1, 0))
mesh_object('Clutch badge ring', lathe([(.0520, -.0010), (.0520, .0008), (.0545, .0008), (.0545, -.0010)], 80, f), 'iron')
bc = Vector((F.BTN_C[0], .1900, F.BTN_C[1]))
f = axis_frame(bc, (0, 1, 0))
mesh_object('Alternator button', lathe([(.0270, -.002), (.0270, .0030), (.0255, .0044), (0, .0046)], 60, f), 'cut')
studs('Alternator button bolts', [(bc + Vector((.0365 * cos(a), .0006, .0365 * sin(a))), .0056) for a in np.radians([0, 90, 180, 270])], 1, 'steel')
rim_r = [(376.6, 304.6), (398, 288.4), (456, 299.6), (469.4, 326.4), (462, 339), (440, 348), (416.6, 350.6), (400, 350), (384.6, 344), (373.6, 325)]
studs('Clutch rim bolts', [(P('F', X, Y, -.1420), .0062) for X, Y in rim_r], -1, 'steel')
mesh_object('Clutch rim lugs', merged(*[rod(P('F', X, Y, -.095), P('F', X, Y, -.1420), .0095, 20) for X, Y in rim_r]), 'iron')
rim_l = [(405, 433), (412, 410), (433, 397), (464, 396), (423, 454), (448, 462), (470, 464)]
studs('Alternator rim bolts', [(P('C', X, Y, .1560), .0060) for X, Y in rim_l], 1, 'steel')
mesh_object('Alternator rim lugs', merged(*[rod(P('C', X, Y, .095), P('C', X, Y, .1560), .0090, 20) for X, Y in rim_l]), 'iron')
# The cylinder leans forward; this frame stands along the bore.
bc_ = P('F', 466, 256, 0)
bore = Matrix.Translation(bc_) @ Matrix.Rotation(radians(16.0), 4, 'Y')


def laid(build):
    return lambda bm: (build(bm), bmesh.ops.transform(bm, matrix=bore, verts=bm.verts))


fz = [.0720 - .0118 * i for i in range(14)]
hw = lambda i: .0830 if i < 6 else .0740
mesh_object('Cylinder fins', merged(*[laid(fin(-hw(i), hw(i), z_, .0980 if i < 6 else .0860, .0036, .014)) for i, z_ in enumerate(fz)]), 'iron', sharp=30)


def edges_only(hx0, hx1, z_, hy, t, c_):
    def build(bm):
        fin(hx0, hx1, z_, hy, t, c_)(bm)
        bm.normal_update()
        bmesh.ops.delete(bm, geom=[q for q in bm.faces if abs(q.normal.z) > .5 or abs(q.normal.x) > .92], context='FACES')
        bmesh.ops.transform(bm, matrix=bore, verts=bm.verts)
    return build


mesh_object('Cylinder fin edges', merged(*[edges_only(-hw(i) - .0004, hw(i) + .0004, z_, .0986, .0028, .014) for i, z_ in enumerate(fz[:6])]), 'cut', sharp=30)
mesh_object('Cylinder', merged(laid(rbox((.128, .140, .200), .012, Matrix.Translation((0, 0, -.020)), 3)), *[laid(rbox((.012, .176, .070), .003, Matrix.Translation((x_, 0, -.050)), 2)) for x_ in (-.040, 0, .040)]), 'iron')
mesh_object('Head block', laid(rbox((.158, .176, .040), .010, Matrix.Translation((0, 0, .0960)), 3)), 'iron')
mesh_object('Head nose', merged(rod(P('F', 499, 219, -.088), P('F', 499, 219, .088), .0270, 40)), 'iron')
hc = [(440, 217), (443, 205), (452, 199.4), (470, 199.4), (492, 203), (506, 211), (510, 220), (508, 231), (490, 227.6), (462, 220.6)]
mesh_object('Head cover', slab(ro(hc, .09, .008), .0860, .1720, 1, .014), 'iron')
for sd, k in (('L', 1), ('R', -1)):
    ch = [(444, 215), (447, 207), (456, 203.6), (490, 207), (503, 213), (506, 221), (504, 228), (488, 224.6), (462, 218.6)]
    mesh_object('Head cover cap ' + sd, slab(ro(ch, .095, .008), .1000, .0400, k, .008), 'iron')
    cc = Vector((F.one('C', .104, 406, 343)[0], k * .1000, F.one('C', .104, 406, 343)[1]))
    if k > 0:
        mesh_object('Cam cap', lathe([(.0260, -.010), (.0260, .0060), (.0230, .0085), (0, .0085)], 44, axis_frame(cc, (0, k, 0))), 'iron')
    else:
        # The plug lead leaves the head on this side in a loop.
        lead = [P('F', X, Y, y) for X, Y, y in ((463, 200, -.060), (457, 206, -.096), (455.6, 216, -.110), (460, 225, -.114), (469, 228, -.112), (474, 223, -.104))]
        mesh_object('Plug lead', merged(tube(lead, .0042, 6, n=12), rod(lead[-1] + Vector((-.012, 0, -.006)), lead[-1] + Vector((.010, .004, .010)), .0085, 20)), 'rubber')
    studs('Head bolts ' + sd, [(Vector((W_(k, X, Y, .1).x, k * .1000, W_(k, X, Y, .1).z)), .0070) for X, Y in ((487.6, 249.4), (434, 234.6))], k, 'steel')
mesh_object('Inlet', merged(rod(P('F', 440, 232, 0), P('F', 405, 240, 0), .0260, 30), rbox((.070, .080, .080), .014, Matrix.Translation(P('F', 418, 236, 0)), 3)), 'rubber')
sm_ = P('F', 424, 276, 0)
mesh_object('Starter motor', merged(rod(sm_ + Vector((0, -.080, 0)), sm_ + Vector((0, .080, 0)), .0290, 40), rod(sm_ + Vector((0, -.088, 0)), sm_ + Vector((0, -.078, 0)), .0200, 30)), 'iron')
ca = [P('F', X, Y, y) for X, Y, y in ((408, 285, -.120), (425, 281, -.124), (450, 278, -.124), (480, 273, -.124), (512, 268, -.122), (536, 256, -.104), (549, 236, -.080), (560, 206, -.050))]
mesh_object('Engine cable', tube(ca, .0040, 6, n=10), 'rubber')
mesh_object('Cable ends', merged(rod(ca[1], ca[2], .0068, 16), rbox((.016, .012, .022), .003, Matrix.Translation(P('F', 408.6, 285.6, -.124)), 2)), 'steel')
mesh_object('Clutch arm', merged(slab(ro([(422, 284), (430, 279.6), (442, 283), (444, 291), (438, 292.6), (432, 288), (422, 288)], .12, .003), .1300, .0100, -1, .002)), 'engine')
mesh_object('Case crown', merged(rbox((.110, .180, .060), .014, Matrix.Translation(P('F', 446, 291, 0)), 3)), 'iron')

# --- Belly pan ---
pan_ = load_part('Belly pan', ['guard'], keep=1.7)
mesh_object('Belly pan lining', slab(ro([(440, 372), (470, 360), (492, 342), (512, 344), (517, 350), (508, 364), (494, 377), (480, 386), (466, 389), (440, 389)], .05, .003), .0560, .1120, 1, .003), 'ink')
for sd, k in (('L', 1), ('R', -1)):
    ob = skin('Pan crease ' + sd, [F.s('F', -.13, [(494, 345.4), (483, 346.6), (476, 359.4), (480, 366), (481.4, 365.6), (478, 359.6), (484.4, 348), (494, 347)])], lambda x, z: .20, .0012, k, 'black', .008)
    conform(ob, pan_, (0, k, 0), .0004)

# --- Oil cooler and horn ---
r1_, r0_ = P('F', 550, 211, 0), P('F', 535.6, 243, 0)
rd = (r1_ - r0_).normalized()
rn = Vector((rd.z, 0, -rd.x))
rf = Matrix((Vector((0, 1, 0)), rn, rd)).transposed().to_4x4()
rf.translation = (r0_ + r1_) / 2 - rn * .010
RL = (r1_ - r0_).length
mesh_object('Oil cooler', merged(rbox((.150, .018, RL * .94), .002, rf), *[rbox((.150, .026, .0032), .0006, rf @ Matrix.Translation((0, 0, z_))) for z_ in np.arange(-RL / 2 + .008, RL / 2 - .004, .0074)]), 'iron')
mesh_object('Oil cooler tanks', merged(*[rbox((.018, .030, RL), .005, rf @ Matrix.Translation((s_ * .084, 0, 0)), 3) for s_ in (1, -1)]), 'black')
mesh_object('Oil cooler stays', merged(*[bar(rf @ Vector((s_ * .070, -.010, RL / 2 - .010)), Vector((.3300, s_ * .0520, .7000)), .016, .006, .001) for s_ in (1, -1)]), 'black')
mesh_object('Oil hoses', merged(*[tube([rf @ Vector((s_ * .084, -.010, -RL / 2 + .004)), rf @ Vector((s_ * .080, -.030, -RL / 2 - .020)), Vector((.2500, s_ * .0600, .5100)), Vector((.1900, s_ * .0700, .4700))], .0062, 6, n=14) for s_ in (1, -1)]), 'rubber')
hf = axis_frame(Vector((.3280, .0660, .5350)), (.9, .25, -.1))
mesh_object('Horn', lathe([(0, -.030), (.016, -.028), (.024, -.018), (.036, -.013), (.0385, -.006), (.0385, .004), (.0360, .0060), (.0300, .0060), (.0280, .0030), (.016, .0030), (0, .0060)], 50, hf), 'black')
mesh_object('Horn stay', bar((.3160, .0660, .5350), (.3000, .0600, .6000), .026, .005, .001, (1, 0, 0)), 'black')

# --- Exhaust ---
pp = [Vector(p) for p in ((.2300, -.0200, .6000), (.2680, -.0280, .5940), tuple(P('F', 527, 254, -.045)), tuple(P('F', 520, 276, -.058)), tuple(P('F', 513, 300, -.070)), tuple(P('F', 505, 323, -.080)), (.2150, -.0900, .3420), (.1500, -.0980, .3050), (.0600, -.1080, .2800), (-.0400, -.1120, .2620), (-.1400, -.1180, .2650), (-.2400, -.1270, .2735), (-.3200, -.1420, .2810), (-.3560, -.1540, .2910))]
mesh_object('Exhaust pipe', tube(pp, .0235, 6, n=36), 'pipe')
mesh_object('Exhaust sleeve', merged(tube([pp[2], pp[3], pp[4], pp[5]], .0275, 6, n=36)), 'pipe')
mesh_object('Exhaust joint', lathe([(.0275, -.004), (.0305, -.003), (.0305, .003), (.0275, .004)], 48, axis_frame(P('F', 513, 301, -.062), (P('F', 524, 285, -.055) - P('F', 509, 309, -.066)))), 'pipe')
gf = axis_frame(pp[1], pp[2] - pp[0])
mesh_object('Exhaust clamp', lathe([(.0235, -.022), (.0340, -.020), (.0360, -.014), (.0360, .000), (.0245, .006), (.0235, -.022)], 48, gf), 'iron')
hs_ = smooth_path([Vector(p) for p in ((-.0800, -.1140, .2610), (-.1500, -.1180, .2650), (-.2300, -.1250, .2720), (-.3000, -.1360, .2780), (-.3580, -.1530, .2825))], 6)


def shield_(bm):
    """The link pipe's cover, square-shouldered."""
    prof = [(-.0330, -.006), (-.0330, .018), (-.0240, .0300), (.0220, .0310), (.0320, .0220), (.0330, -.006)]
    rows = []
    n = len(hs_)
    for i, p in enumerate(hs_):
        t = (hs_[min(i + 1, n - 1)] - hs_[max(i - 1, 0)]).normalized()
        o = Vector((0, -1, 0))
        o = (o - t * o.dot(t)).normalized()
        u = t.cross(o).normalized()
        u = u if u.z > 0 else -u
        rows.append([[p + u * a * e + o * b * e for a, b in prof] for e in (1, .93)])
    V_ = [[[bm.verts.new(q) for q in r] for r in rr] for rr in rows]
    m = len(prof)
    for a, b in zip(V_, V_[1:]):
        for j in range(m - 1):
            bm.faces.new((a[0][j], a[0][j + 1], b[0][j + 1], b[0][j]))
            bm.faces.new((a[1][j], b[1][j], b[1][j + 1], a[1][j + 1]))
        for j in (0, m - 1):
            bm.faces.new((a[0][j], b[0][j], b[1][j], a[1][j]))
    for r in (V_[0], V_[-1]):
        for j in range(m - 1):
            bm.faces.new((r[0][j], r[0][j + 1], r[1][j + 1], r[1][j]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)


ps_ = mesh_object('Pipe shield', shield_, 'can', sharp=20)
ptree = meets(ps_)


def on_right(tree, X, Y, y, r, extra=0.):
    p = P('F', X, Y, -y)
    hit = tree.ray_cast(Vector((p.x, -.5, p.z)), Vector((0, 1, 0)))[0]
    return Vector((p.x, (hit.y if hit else -y) - extra, p.z)), r


studs('Pipe shield bolts', [on_right(ptree, X, Y, .155, .0078, .0006) for X, Y in ((286, 371), (315, 373))], -1, 'steel')
can = load_part('Silencer', ['can'], keep=1.9)
sh_ = load_part('Silencer shield', ['can'], keep=1.7)
stree, ctree = meets(sh_), meets(can)
studs('Silencer shield bolts', [on_right(stree, X, Y, .255, .0084, -.0004) for X, Y in ((124, 311), (214, 340))], -1, 'steel', washer='can')
studs('Silencer cap bolts', [on_right(ctree, X, Y, .255, .0050, 0) for X, Y in ((98, 311), (90, 335))], -1, 'steel')
ob = skin('Silencer recess', [ro([(72, 322), (80.6, 321), (77, 337), (68, 335)], .26, .003)], lambda x, z: .32, .0004, -1, 'ink', .008)
conform(ob, can, (0, -1, 0), .0003)
cd = Vector((F.CAN_D[0], 0, F.CAN_D[1]))
base = Vector((F.CAN_A[0], -.2210, F.CAN_A[1]))
side_v = Vector((-cd.z, 0, cd.x))
side_v = side_v if side_v.z > 0 else -side_v
f = axis_frame(base + side_v * .002 - cd * .0220, -cd)
mesh_object('Silencer outlet', lathe([(.0215, -.030), (.0215, .0050), (.0235, .0060), (.0235, -.002), (.0300, -.0040), (.0310, -.012)], 48, f), 'pipe')
mesh_object('Silencer outlet bore', lathe([(.0215, -.020), (0, -.020)], 32, f), 'ink')
c = P('F', 217, 322.6, -.1210)
mesh_object('Silencer hanger', bar(c + Vector((0, -.004, -.010)), Vector((c.x + .010, -.1700, .3860)), .030, .008, .002, (0, 1, 0)), 'black')

# --- Rests, pedals, stands ---
for sd, k in (('L', 1), ('R', -1)):
    hx = W_(k, 372, 372, .1460)
    mesh_object('Rider peg hanger ' + sd, merged(rod(hx, hx + Vector((0, k * .0300, 0)), .0200, 34), bar(hx + Vector((0, k * .016, -.004)), hx + Vector((.002, k * .050, -.012)), .030, .026, .005)), 'black')
    rp = hx + Vector((.0040, k * .0980, -.0120))
    mesh_object('Rider peg ' + sd, merged(rbox((.034, .088, .012), .004, Matrix.Translation(rp + Vector((0, 0, -.006))), 3), *[rbox((.036, .0090, .012), .002, Matrix.Translation(rp + Vector((0, k * (-.034 + .0170 * i), .004)))) for i in range(5)]), 'rubber')
    studs('Rider peg end ' + sd, [(rp + Vector((0, k * .0450, -.004)), .0055)], k, 'steel')
    studs('Peg plate bolts ' + sd, [(W_(k, X, Y, .1465), .0090) for X, Y in ((375.6, 353.4),)] + [(W_(k, 361.6, 357.6, .1465), .0075)], k, 'steel' if k < 0 else 'black')
pd = [Vector(p) for p in ((-.0850, -.1520, .2500), (-.0500, -.1660, .2360), (.0000, -.1840, .2360), (.0380, -.2000, .2660))]
mesh_object('Brake pedal', merged(sweep(smooth_path(pd, 6), superellipse(.0050, .0090, 5, 16), (0, 0, 1)), rbox((.044, .036, .008), .002, Matrix.Translation((.0420, -.2060, .2740)), 2), *[rbox((.040, .004, .008), .001, Matrix.Translation(Vector((.0420, -.2060 + dy, .2800)))) for dy in (-.012, -.004, .004, .012)]), 'black')
gl = [P('C', X, Y, y) for X, Y, y in ((497, 489, .172), (482, 492, .184), (466, 484, .204), (459, 476, .216), (455.6, 473, .224))]
ls = [P('C', 470, 455, .204), P('C', 456, 474, .212)]
mesh_object('Gear lever', merged(tube(gl, .0062, 6, n=16), rod(P('C', 497, 489, .120), P('C', 497, 489, .180), .0120, 26), rod(P('C', 484, 494, .120), P('C', 484, 494, .174), .0110, 24)), 'black')
mesh_object('Gear linkage', merged(bar(ls[0], P('C', 456, 475, .206), .010, .006, .001, (0, 1, 0)), rod(P('C', 470, 455, .130), P('C', 470, 455, .208), .0085, 22)), 'alloy')
mesh_object('Gear pedal rubber', lathe([(.0070, 0), (.0110, .001)] + [(.0110 if i % 2 else .0094, .003 + i * .0032) for i in range(10)] + [(.0100, .038), (.0075, .040), (0, .040)], 24, axis_frame(gl[-1], (0, 1, .02))), 'rubber')
ss = [Vector(p) for p in ((-.1050, .1080, .2560), (-.1700, .1240, .2380), (-.2500, .1420, .2220), (-.3350, .1600, .2120))]
mesh_object('Side stand', merged(tube(ss, .0098, 5, n=18), rbox((.046, .032, .008), .003, Matrix.Translation(ss[-1] + Vector((-.012, .006, 0))) @ Matrix.Rotation(-.1, 4, 'Y'), 2), rbox((.044, .030, .050), .006, Matrix.Translation((-.0980, .1000, .2660)), 3)), 'black')
mesh_object('Stand spring', coil(Vector((-.1000, .1180, .2620)), Vector((-.1950, .1420, .2400)), .0062, .0014, 16), 'steel')
mesh_object('Under engine box', merged(rbox((.150, .150, .070), .012, Matrix.Translation((-.0700, 0, .2700)), 3), slab(ro([(330, 372), (372, 372), (388, 384), (386, 392), (350, 390), (330, 384)], 0, .004), .0500, .1000, 1, .004)), 'black')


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
report = {'Steering': check(steer, axis, [-22, -16.5, -11, -5.5, 0, 5.5, 11, 16.5, 22], hub_touch),
          'Axle F': check(axles['F'], Vector((0, 1, 0)), [0, 4, 9], hub_touch),
          'Axle R': check(axles['R'], Vector((0, 1, 0)), [0, 4, 9], hub_touch + ('Chain',))}
print('CLEARANCE', json.dumps(report))
(out / 'clearance.json').write_text(json.dumps(report, indent=1))
tris = sum(len(o.data.polygons) for o in car.objects if o.type == 'MESH')
print('TRIANGLES', tris, 'OBJECTS', len(car.objects))
bpy.ops.wm.save_as_mainfile(filepath=str(out / 'ronin.blend'))
bpy.ops.export_scene.gltf(filepath=str(out / 'ronin.glb'), export_format='GLB', export_apply=True,
                          export_yup=True, export_cameras=False, export_lights=False)
print('saved', out)
