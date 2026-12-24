"""Assemble the Triumph Scrambler 400 X in BlenderCLI.

blender model/build.py PARTS_DIR OUT_DIR [decimate_ratio]

Loads the polygonised panels from mesh.py, adds the turned and boxed trim
(cast wheels, forks, exhaust, frame, chain and controls), sets the
steering and axle pivots, checks steering and wheel clearance, then saves
scrambler.blend and exports scrambler.glb.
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
car = bpy.data.collections.new('Triumph Scrambler 400 X')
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
    'paint': material('Scrambler paint', (.054, .058, .036), .12, .50, .12),
    'stripe': material('Stripe roof paint', (.66, .66, .63), .1, .36, .3),
    'silver': material('Silver enamel', (.60, .60, .59), .55, .36, .3),
    'gold': material('Fork gold', (.66, .38, .075), .95, .28),
    'gloss': material('Gloss black', (.010, .010, .011), .2, .16, .6),
    'badge': material('Badge silver', (.72, .73, .75), .9, .24),
    'white': material('Lettering white', (.80, .80, .78), 0, .4),
    'cover': material('Side cover black', (.020, .021, .022), .1, .42),
    'panel2': material('Cover panel grey', (.065, .067, .068), .4, .42),
    'wheel': material('Wheel enamel', (.014, .014, .016), .3, .36, .15),
    'band': material('Tyre lettering', (.026, .028, .030), 0, .55),
    'matte': material('Matt plastic', (.024, .025, .026), 0, .52),
    'guard': material('Guard plastic', (.024, .0245, .0255), 0, .55),
    'black': material('Satin black', (.016, .016, .018), .25, .40),
    'frame': material('Frame enamel', (.010, .010, .012), .2, .30, .4),
    'rail': material('Rear frame grey', (.125, .127, .125), .6, .42),
    'engine': material('Engine cover', (.036, .037, .038), .5, .48),
    'iron': material('Engine black', (.017, .017, .018), .3, .48),
    'seat': material('Seat cover', (.034, .019, .0155), 0, .58),
    'stitch': material('Stitching', (.62, .58, .54), 0, .6),
    'panel': material('Dial face', (.008, .009, .011), 0, .10, .9),
    'screen': material('Dial window', (.02, .05, .08), 0, .22, .5),
    'chrome': material('Chrome', (.93, .93, .95), 1, .07),
    'mirror': material('Mirror glass', (.80, .83, .86), 1, .03),
    'alloy': material('Bright alloy', (.56, .56, .57), .92, .34),
    'pipe': material('Exhaust steel', (.50, .49, .47), 1, .32),
    'can': material('Silencer black', (.030, .031, .032), .5, .44),
    'mesh': material('Grille mesh', (.30, .31, .31), .6, .45),
    'disc': material('Brake disc', (.60, .59, .58), 1, .28),
    'steel': material('Bright steel', (.72, .72, .74), 1, .22),
    'brass': material('Bolt cores', (.45, .45, .46), .9, .35),
    'fluid': material('Fluid', (.30, .13, .05), 0, .25, .3),
    'tyre': material('Tyre rubber', (.011, .011, .012), 0, .74),
    'rubber': material('Moulded rubber', (.018, .018, .019), 0, .6),
    'chain': material('Chain', (.42, .42, .41), .9, .38),
    'lens': material('Headlamp glass', (.92, .94, .96), 0, .03, 0, .20, 1),
    'reflector': material('Reflector', (.80, .81, .83), 1, .22),
    'lampglass': material('Headlamp', (.72, .75, .78), .55, .16, .8, 1, 0, .05),
    'tail': material('Tail lamp', (.30, .010, .010), 0, .12, .6, 1, 0, .06),
    'amber': material('Fork reflector', (.85, .26, .06), 0, .20, 0, 1, 0, .1),
    'clear': material('Indicator', (.80, .82, .84), .3, .12, .6),
    'plate': material('Display plate', (.045, .046, .047), 0, .45),
    'ink': material('Dark lettering', (.012, .012, .014), 0, .45),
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

from math import atan2, hypot

# --- Wheels: ten cast spokes, 19 inch front and 17 inch rear, block-tread tyres ---
Q_ = lambda v, a: a if v == 'R' else a * 10
P = lambda v, X, Y, y: V(v, Q_(v, X), Q_(v, Y), y)
W_ = lambda k, X, Y, y, v='R': sym(k, Q_(v, X), Q_(v, Y), y, v)


def block(k, u, s):
    """Grooves of one tyre side: a transverse channel that sweeps back to the shoulder, a shoulder wedge and thin sipes."""
    return [([(u, 0), (u + .05, k * .20), (u + .16, k * .40), (u + .35, k * .60)], .0017), ([(u + .35, k * .60), (u + .60, k * .80), (u + .92, k * 1.0)], .0030), ([(u + .72, k * s), (u + 1.10, k * .90), (u + 1.22, k * 1.0)], .0014), ([(0, k * s), (.5, k * (s + .012)), (1, k * s)], .0005)]


F_TREAD = (46, block(1, 0, .66) + block(-1, 0, .66) + [([(.12, -.16), (.88, .14)], .0009)], 1, .0070)
R_TREAD = (46, block(1, 0, .72) + block(-1, 0, .72) + [([(.12, .16), (.88, -.14)], .0010)], -1, .0075)
pairs = lambda c, h: [c + 72 * i + s * h for i in range(5) for s in (1, -1)]
axles = {}
axles['F'], fF = cast_wheel('F', AXLE_X, steer, RF, .1060, .2505, .0345, 10, pairs(5.3, 15.4), .0600, .0420, .0084, .0076, .0150, True, 4, .48, F_TREAD)
axles['R'], fR = cast_wheel('R', -AXLE_X, None, RR, .1400, .2245, .0500, 10, pairs(-4.3, 15.9), .0640, .0560, .0084, .0078, .0170, True, 4, .42, R_TREAD)
side_text('F', axles['F'], AXLE_X, RF, .1060, (('METZELER', 62, .0170, .2790), ('KAROO STREET', 340, .0150, .2790), ('100/90-19 M/C', 245, .0120, .2790)))
side_text('R', axles['R'], -AXLE_X, RR, .1400, (('METZELER', 110, .0200, .2700), ('KAROO STREET', 215, .0160, .2700), ('140/80 R17 M/C 69V', 300, .0130, .2700)))
for tag, x, R, a, b in (('F', AXLE_X, RF, 13, .2505), ('R', -AXLE_X, RR, 100, .2245)):
    f = axis_frame(Vector((x, 0, R)), (0, 1, 0), (1, 0, 0))
    e = Vector((sin(radians(a)), cos(radians(a)), 0))
    mesh_object('Valve ' + tag, merged(rod(f @ (e * (b - .018)), f @ (e * (b - .034)), .0056), rod(f @ (e * (b - .034)), f @ (e * (b - .050)), .0036)), 'black', axles[tag])


def brake_disc(name, x, R, y, radius, inner, holes, parent, ring, slots, hub, arms):
    """Drilled disc on ten stubs, a thin carrier ring, spokes and a slotted speed ring; it faces the left."""
    f = axis_frame(Vector((x, y, R)), (0, 1, 0), (1, 0, 0))
    n = 160

    def plate(bm):
        ts = 2 * pi * np.arange(n) / n
        r_in = [inner + .007 * max(0., cos(5 * t)) ** .5 for t in ts]
        rows = [[bm.verts.new(f @ Vector((r * cos(t), r * sin(t), z))) for t, r in zip(ts, rr)] for rr, z in ((r_in, -.0022), ([radius] * n, -.0022), ([radius] * n, .0022), (r_in, .0022))]
        for a in range(4):
            for i in range(n):
                j = (i + 1) % n
                bm.faces.new((rows[a][i], rows[a][j], rows[(a + 1) % 4][j], rows[(a + 1) % 4][i]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh_object(name, plate, 'disc', parent)
    w = radius - inner
    mesh_object(name + ' holes', merged(*[rod(f @ Vector((q * cos(a), q * sin(a), -.0025)), f @ Vector((q * cos(a), q * sin(a), .0025)), .0032, 10) for i in range(holes) for a, q in [(2 * pi * i / holes, inner + w * (.42, .72, .55)[i % 3])]]), 'black', parent)
    parts_ = [lathe([(ring - .004, -.004), (ring + .004, -.004), (ring + .004, .004), (ring - .004, .004), (ring - .004, -.004)], 100, f)]
    for i in range(10):
        a = 2 * pi * (i + .5) / 10
        d = lambda r, z=0.: f @ Vector((r * cos(a), r * sin(a), z))
        parts_.append(bar(d(ring), d(inner + .010), .013, .0050, .001, (0, 1, 0)))
        if i % 2 == 0:
            parts_.append(bar(d(hub, -.004), d(ring), .012, .0060, .001, (0, 1, 0)))
    mesh_object(name + ' carrier', merged(*parts_), 'matte', parent)
    mesh_object(name + ' speed ring', merged(lathe([(slots[0], -.0045), (slots[0] + .004, -.0045), (slots[0] + .004, -.0060), (slots[0], -.0060), (slots[0], -.0045)], 90, f), lathe([(slots[1] - .002, -.0045), (slots[1], -.0045), (slots[1], -.0060), (slots[1] - .002, -.0060), (slots[1] - .002, -.0045)], 90, f), *[bar(f @ Vector((slots[0] * cos(a), slots[0] * sin(a), -.0052)), f @ Vector((slots[1] * cos(a), slots[1] * sin(a), -.0052)), .0034, .0014, 0, (0, 1, 0)) for a in np.linspace(0, 2 * pi, 48, endpoint=False)]), 'satin' if 'satin' in M else 'rail', parent)


brake_disc('Front disc', AXLE_X, RF, .0680, .1560, .1190, 45, axles['F'], .1055, (.0600, .0770), .040, 10)
brake_disc('Rear disc', -AXLE_X, RR, .0775, .1220, .0880, 36, axles['R'], .0800, (.0480, .0640), .036, 10)
mesh_object('Front disc hub', lathe([(.020, .036), (.050, .036), (.052, .050), (.046, .066), (.020, .070), (.020, .036)], 50, fF), 'matte', axles['F'])
mesh_object('Rear disc hub', lathe([(.020, .050), (.058, .050), (.056, .066), (.044, .078), (.020, .080), (.020, .050)], 50, fR), 'matte', axles['R'])
CY = .0985
hub_ = axis_frame(Vector((-AXLE_X, 0, RR)), (0, -1, 0), (1, 0, 0))
N_T = 46 * 4
teeth = [((.1085 if i % 4 in (0, 1) else .1015), 2 * pi * i / N_T) for i in range(N_T)]


def toothed(bm):
    """Rear sprocket's toothed ring."""
    rows = [[bm.verts.new(hub_ @ Vector((r * cos(t), r * sin(t), z))) for r, t in ring] for ring, z in ((teeth, CY + .003), ([(.0830, t) for _, t in teeth], CY + .003), ([(.0830, t) for _, t in teeth], CY - .003), (teeth, CY - .003))]
    for a in range(4):
        for i in range(N_T):
            j = (i + 1) % N_T
            bm.faces.new((rows[a][i], rows[a][j], rows[(a + 1) % 4][j], rows[(a + 1) % 4][i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)


arms_ = [lathe([(.036, CY - .003), (.064, CY - .003), (.064, CY + .003), (.036, CY + .003), (.036, CY - .003)], 60, hub_)]
for i in range(6):
    for s_ in (-1, 1):
        a, b = 2 * pi * i / 6 + s_ * .16, 2 * pi * i / 6 + s_ * .34
        arms_.append(bar(hub_ @ Vector((.058 * cos(a), .058 * sin(a), CY)), hub_ @ Vector((.0850 * cos(b), .0850 * sin(b), CY)), .0130, .0058, .0004, (0, 1, 0)))
mesh_object('Rear sprocket', merged(toothed, *arms_), 'matte', axles['R'], sharp=30)
mesh_object('Sprocket hub', lathe([(.018, .056), (.070, .058), (.078, .066), (.078, .086), (.066, .0945), (.044, .0945), (.040, .1005), (.030, .1015), (.018, .104)], 60, hub_), 'black', axles['R'])
mesh_object('Sprocket bolts', merged(*[lathe([(.0095, CY + .002), (.0095, CY + .008), (.0075, CY + .010), (.0040, CY + .010), (.0035, CY + .007), (0, CY + .007)], 20, hub_ @ Matrix.Translation((.0585 * cos(a), .0585 * sin(a), 0))) for a in np.linspace(0, 2 * pi, 6, endpoint=False) + .04]), 'steel', axles['R'])
# --- Front end: everything here turns with the bars ---
lean = sqrt(1 + RAKE ** 2)
FY = F.FY
leg = lambda k, z, off=0: Vector((fork_x(z) + off, k * FY, z))
zt = lambda X, Y: P('R', X, Y, -FY).z
z_cap, z_t1, z_t0, z_l1, z_l0 = zt(2370, 902), zt(2374, 912), zt(2388, 950), zt(2450, 1087), zt(2480, 1158)
z_step, z_gold, z_chr = zt(2556, 1342), zt(2572, 1378), zt(2631, 1514)
h = lambda z: (z - RF) * lean
for sd, k in (('L', 1), ('R', -1)):
    f = axis_frame(leg(k, RF), (-RAKE, 0, 1))
    mesh_object('Fork tube ' + sd, lathe([(.0225, h(z_gold) + .004), (.0225, h(z_gold)), (.0250, h(z_gold) + .001), (.0256, h(z_gold) + .004), (.0256, h(z_step) - .004), (.0247, h(z_step)), (.0247, h(z_l0) + .01), (.0236, h(z_l1) - .01), (.0236, h(z_cap) - .002), (.0226, h(z_cap)), (.0190, h(z_cap)), (0, h(z_cap) - .001)], 60, f), 'gold', steer)
    mesh_object('Fork cap ' + sd, merged(lathe([(.0185, h(z_cap) - .002), (.0185, h(z_cap) + .0020), (.0165, h(z_cap) + .0040), (0, h(z_cap) + .0040)], 40, f), lathe([(.0095, h(z_cap) + .003), (.0095, h(z_cap) + .008), (0, h(z_cap) + .008)], 6, f)), 'alloy', steer)
    mesh_object('Fork slider ' + sd, lathe([(0, h(z_chr) - .02), (.0215, h(z_chr) - .02), (.0215, h(z_gold) + .02), (0, h(z_gold) + .02)], 48, f), 'chrome', steer)
    e_ = Vector((AXLE_X, k * FY, RF))
    l0 = leg(k, RF + .095)
    fd = (e_ - l0).normalized()
    ff_, lf_ = axis_frame(e_, fd), (e_ - l0).length
    mesh_object('Fork foot ' + sd, merged(lathe([(0, .0300), (.0150, .0280), (.0240, .0180), (.0270, .0040), (.0260, -.030), (.0260, -lf_), (0, -lf_)], 50, ff_), lathe([(0, h(RF + .090)), (.0262, h(RF + .090)), (.0268, h(z_chr) - .010), (.0258, h(z_chr) - .001), (.0220, h(z_chr)), (0, h(z_chr))], 50, f)), 'black', steer)
    ax_ = axis_frame(Vector((AXLE_X, k * .1240, RF)), (0, k, 0))
    mesh_object('Axle boss ' + sd, lathe([(0, -.030), (.0310, -.030), (.0310, -.004), (.0280, 0), (0, 0)], 44, ax_), 'black', steer)
    mesh_object('Axle end ' + sd, merged(lathe([(.0150, -.002), (.0150, .0020), (.0135, .0040), (.0085, .0040), (.0080, -.001), (0, -.001)], 6 if k < 0 else 30, ax_), lathe([(.0050, -.001), (.0050, .0055), (0, .0055)], 20, ax_)), 'steel', steer)
    mesh_object('Axle pinch ' + sd, bar(Vector((AXLE_X + .010, k * FY, RF - .010)), Vector((AXLE_X + .036, k * FY, RF - .024)), .034, .026, .006), 'black', steer)
    # Yokes: clamps round each tube, with two pinch bolts at the front.
    mesh_object('Lower yoke clamp ' + sd, merged(lathe([(.0240, h(z_l0)), (.0320, h(z_l0)), (.0345, h(z_l0) + .004), (.0345, h(z_l1) - .004), (.0320, h(z_l1)), (.0240, h(z_l1))], 48, f), rbox((.046, .036, .052), .008, Matrix.Translation(leg(k, (z_l0 + z_l1) / 2, .036) + Vector((0, -k * .018, -.004))) @ Matrix.Rotation(-atan(RAKE), 4, 'Y'), 3)), 'black', steer)
    mesh_object('Lower yoke bolts ' + sd, merged(*[lathe(BOLT(.0075), 22, axis_frame(leg(k, z_, .0585) + Vector((.0, -k * .020, 0)), (1, 0, .43))) for z_ in (z_l0 + .012, z_l0 + .036)]), 'steel', steer)
    mesh_object('Top yoke clamp ' + sd, merged(lathe([(.0240, h(z_t0)), (.0310, h(z_t0)), (.0340, h(z_t0) + .004), (.0340, h(z_t1) - .004), (.0310, h(z_t1)), (.0240, h(z_t1))], 48, f), rbox((.050, .034, .036), .007, Matrix.Translation(leg(k, (z_t0 + z_t1) / 2, .036) + Vector((0, -k * .018, 0))) @ Matrix.Rotation(-atan(RAKE), 4, 'Y'), 3)), 'black', steer)
    mesh_object('Top yoke bolts ' + sd, merged(*[lathe(BOLT(.0075), 22, axis_frame(leg(k, z_, .0605) + Vector((0, -k * .018, 0)), (1, 0, .43))) for z_ in (z_t0 + .008, z_t0 + .028)]), 'steel', steer)
    # Fork reflectors.
    q0, q1 = P('R', 2506, 1230, -.131), P('R', 2542, 1322, -.131)
    down = (q1 - q0).normalized()
    out_y = Vector((0, k, 0))
    mt = Matrix((out_y, down.cross(out_y), down)).transposed().to_4x4()
    mt.translation = Vector(((q0.x + q1.x) / 2, 0, (q0.z + q1.z) / 2))
    L_ = (q1 - q0).length
    mesh_object('Fork reflector ' + sd, rbox((.0060, .0225, L_), .0025, Matrix.Translation((0, k * .1305, 0)) @ mt, 3), 'amber', steer)
    mesh_object('Reflector seat ' + sd, rbox((.0070, .0240, L_ + .003), .0020, Matrix.Translation((0, k * .1255, 0)) @ mt, 2), 'black', steer)
    # Leg covers stand in front of the bright tubes.
    lc_ = [(2558, 1257), (2575, 1250), (2596, 1247), (2606, 1262), (2620, 1291), (2660, 1392), (2700, 1498), (2719, 1534), (2714, 1546), (2697, 1549), (2676, 1546), (2664, 1524), (2640, 1470), (2612, 1398), (2588, 1337), (2584, 1318), (2572, 1280)]
    mesh_object('Leg cover ' + sd, slab(F.s('R', -.110, lc_), .1235, .0490, k, .012), 'guard', steer, sharp=50)
    studs('Leg cover bolts ' + sd, [(W_(k, X, Y, .1215), .0085) for X, Y in ((2643, 1402), (2692, 1518))], k, parent=steer)
    studs('Mudguard bolts ' + sd, [(W_(k, X, Y, y_), .0078) for X, Y, y_ in ((2580, 1257, .0980 if 0 else .1215), (2495, 1288, .0720), (2370, 1418, .0750))], k, parent=steer)
    mesh_object('Mudguard bridge ' + sd, merged(slab(F.s('R', -.066, [(2478, 1290), (2500, 1278), (2560, 1254), (2590, 1250), (2596, 1262), (2560, 1284), (2505, 1310), (2484, 1308)]), .0700, .0060, k, .002), bar(W_(k, 2532, 1280, .068), leg(k, zt(2545, 1300)), .040, .010, .003)), 'matte', steer)
    st_ = [(2333, 1436), (2340, 1420), (2357, 1412), (2366, 1395), (2358, 1385), (2366, 1380), (2390, 1408), (2420, 1423), (2548, 1450), (2556, 1462), (2552, 1473), (2540, 1476), (2420, 1455), (2370, 1451), (2336, 1446)]
    q = F.s('R', -.085, st_)
    mesh_object('Mudguard stay ' + sd, slab(q, .0730, .0045, k, .0015), 'guard', steer)
    # The stay leans outwards to reach the leg.
    ob = bpy.data.objects['Mudguard stay ' + sd]
    x0_, x1_ = P('R', 2430, 1430, -.08).x, P('R', 2540, 1462, -.10).x
    for v in ob.data.vertices:
        v.co.y += k * .0300 * min(1, max(0, (v.co.x - x0_) / (x1_ - x0_)))
    studs('Stay bolts ' + sd, [(W_(k, 2539, 1462, .1040), .0085)], k, parent=steer)
    mesh_object('Stay foot ' + sd, bar(W_(k, 2539, 1462, .0980), leg(k, zt(2606, 1462)), .024, .012, .003), 'black', steer)
mesh_object('Front spindle', rod((AXLE_X, -.120, RF), (AXLE_X, .120, RF), .0085), 'steel', steer)
mesh_object('Wheel spacers', merged(*[lathe([(.0170, 0), (.0170, .0480 if k < 0 else .024), (0, .0480 if k < 0 else .024)], 28, axis_frame(Vector((AXLE_X, k * (.0445 if k < 0 else .0715), RF)), (0, k, 0))) for k in (1, -1)]), 'matte', steer)
tilt = Matrix.Rotation(-atan(RAKE), 4, 'Y')
ztop = (z_t0 + z_t1) / 2
top, low = Vector((fork_x(ztop), 0, ztop)), Vector((fork_x((z_l0 + z_l1) / 2), 0, (z_l0 + z_l1) / 2))
yk = [(fork_x(ztop) + dx, y_) for dx, y_ in ((.018, .090), (-.004, .060), (-.010, 0), (-.004, -.060), (.018, -.090), (.004, -.116), (-.022, -.120), (-.036, -.080), (-.062, -.040), (-.078, -.020), (-.078, .020), (-.062, .040), (-.036, .080), (-.022, .120), (.004, .116))]
mesh_object('Top yoke', prism([(y_, x_ - fork_x(ztop)) for x_, y_ in yk], .022, Matrix((Vector((-RAKE, 0, 1)).normalized(), Vector((0, 1, 0)), Vector((1, 0, RAKE)).normalized())).transposed().to_4x4(), .006), 'black', steer)
bpy.data.objects['Top yoke'].data.transform(Matrix.Translation(top + Vector((-RAKE, 0, 1)).normalized() * .010))
mesh_object('Lower yoke', merged(rbox((.050, .190, .050), .010, Matrix.Translation(low + Vector((-.012, 0, 0))) @ tilt, 4), rbox((.080, .084, .038), .012, Matrix.Translation(low + Vector((-.040, 0, -.012))) @ tilt, 4)), 'black', steer)
mesh_object('Steering stem', rod(low + Vector((-.055, 0, -.020)), top + Vector((-.055, 0, -.004)), .0150), 'black', steer)
sn = top + Vector((-.055, 0, .012))
mesh_object('Stem nut', merged(lathe([(.0165, -.004), (.0165, .009), (.0145, .013), (0, .014)], 40, axis_frame(sn, (-RAKE, 0, 1)))), 'alloy', steer)

# Front brake, on the left leg.
cal = lambda pts, face, depth, bev=.004: slab(F.s('R', .085, pts), face, depth, 1, bev)
mesh_object('Front caliper', merged(cal([(2494, 1510), (2512, 1503), (2535, 1510), (2552, 1540), (2553, 1572), (2548, 1604), (2530, 1622), (2512, 1614), (2503, 1585), (2505, 1553), (2490, 1530)], .1080, .034, .008), cal([(2500, 1512), (2540, 1520), (2552, 1560), (2545, 1604), (2520, 1618), (2505, 1585), (2506, 1545)], .0620, .012)), 'black', steer)
mesh_object('Caliper bracket', merged(cal([(2484, 1520), (2498, 1505), (2516, 1512), (2522, 1535), (2505, 1550), (2488, 1540)], .1020, .014), cal([(2478, 1625), (2496, 1600), (2518, 1612), (2512, 1636), (2488, 1648), (2476, 1642)], .1020, .014), bar(P('R', 2520, 1532, .0950), leg(1, .44), .020, .012, .003), bar(P('R', 2520, 1624, .0950), Vector((AXLE_X - .020, .0990, RF - .004)), .024, .012, .003)), 'black', steer)
studs('Caliper bolts', [(P('L', X, Y, .1040), .0085) for X, Y in ((381, 445.5), (384.5, 470))], 1, 'steel', steer)
hose = [P('L', X, Y, y) for X, Y, y in ((386, 452, .100), (389, 440, .112), (397, 432, .112), (410, 437, .100), (419, 430, .090), (420, 415, .088), (411, 398, .092), (403, 380, .100), (400, 360, .108), (401, 346, .106), (404, 330, .100), (408, 312, .070), (408, 296, .050))]
mesh_object('Front brake hose', tube(hose, .0042, 6, n=10), 'rubber', steer)
hose2 = [P('L', X, Y, y) for X, Y, y in ((376, 446, .092), (384, 434, .104), (396, 428, .104), (412, 424, .096), (416, 408, .090), (406, 384, .098), (403, 362, .101), (404, 345, .098), (410, 320, .070), (412, 300, .050))]
mesh_object('Wheel sensor wire', tube(hose2, .0028, 6, n=8), 'rubber', steer)
load_part('Front mudguard', ['silver'], steer, keep=1.3)

# --- Handlebar and controls ---
bars = [(.3520, 0, 1.0380), (.3520, .054, 1.0380), (.3500, .076, 1.0410), (.3400, .100, 1.0600), (.3180, .142, 1.1100), (.3060, .165, 1.1290), (.2920, .203, 1.1380), (.2640, .290, 1.1390), (.2230, .4200, 1.1370)]
half = smooth_path(bars, 5)
full = [Vector((p.x, -p.y, p.z)) for p in half[:0:-1]] + half
mesh_object('Handlebar', sweep(full, superellipse(.0111, .0111, 2, 20), (0, 0, 1)), 'black', steer)
pad_c = Vector((.3260, 0, 1.0900))
mesh_object('Crossbar', rod(pad_c + Vector((-.002, -.116, -.002)), pad_c + Vector((-.002, .116, -.002)), .0062, 18), 'black', steer)
mesh_object('Crossbar pad', prism([(p[0], p[1]) for p in superellipse(.0200, .0250, 3.4, 36)], .2020, Matrix((Vector((0, 1, 0)), Vector((.62, 0, -.78)), Vector((.78, 0, .62)))).transposed().to_4x4(), .004), 'matte', steer)
bpy.data.objects['Crossbar pad'].data.transform(Matrix.Translation(pad_c + Vector((0, .1010, 0))))
pn = Vector((-.72, 0, .69)).normalized()
pf = Matrix((Vector((0, -1, 0)), pn.cross(Vector((0, -1, 0))), pn)).transposed().to_4x4()
pf.translation = pad_c + pn * .030


def arc_word(name, wide, cap, fr, mat, target, direction, lift=.0004, parent=None):
    """The maker's name with the curved tail that runs from its R to its H."""
    o = word(name, 'TRIUMPH', wide, cap, fr, mat, .0003, 1.02, 'bold', .010)
    pts = [Vector((wide * u, -cap * (.62 + .52 * (1 - (u / .30) ** 2)), 0)) for u in np.linspace(-.30, .34, 15)]
    s = mesh_object(name + ' tail', sweep([fr @ p for p in pts], superellipse(1, 1, 4, 8), fr.to_3x3().col[2], scale=[(cap * .11 * (1 - .75 * abs(u) ** 3), .0004) for u in np.linspace(-1, 1, 15)]), mat)
    for ob in (o, s):
        conform(ob, target, direction, lift)
        if parent:
            ob.parent, ob.matrix_parent_inverse = parent, parent.matrix_world.inverted()


arc_word('Pad name', .0940, .0125, pf, 'white', bpy.data.objects['Crossbar pad'], pn, .0004, steer)
for sd, k in (('L', 1), ('R', -1)):
    mesh_object('Crossbar clamp ' + sd, merged(rod(pad_c + Vector((-.002, k * .108, -.002)), pad_c + Vector((-.002, k * .122, -.002)), .0110, 20), bar(pad_c + Vector((-.002, k * .115, -.002)), Vector((.3315, k * .1160, 1.0800)), .018, .014, .003), rod((.3360, k * .1070, 1.0690), (.3230, k * .1320, 1.0990), .0155, 24)), 'black', steer)
    r0 = Vector((.3520, k * .0420, 1.0380))
    foot = Vector((fork_x(ztop) - .034, k * .0420, ztop + .012))
    mesh_object('Bar riser ' + sd, merged(bar(r0 + Vector((-.002, 0, -.006)), foot, .032, .030, .006, (0, 1, 0)), rbox((.050, .028, .040), .008, Matrix.Translation(r0) @ Matrix.Rotation(-.62, 4, 'Y'), 4), lathe([(.0210, -.006), (.0210, .006), (.0180, .012), (0, .012)], 32, axis_frame(foot, (-RAKE, 0, 1)))), 'alloy', steer)
    mesh_object('Riser bolts ' + sd, merged(*[lathe(BOLT(.0062), 20, axis_frame(r0 + Vector((-.58 * .0205 + dx * .81, 0, .81 * .0205 + dx * .58)), (-.58, 0, .81))) for dx in (-.0170, .0170)]), 'steel', steer)
    mir = lambda v: Vector((v[0], k * v[1], v[2]))
    g0, g1 = mir((.2570, .3120, 1.1388)), mir((.2240, .4170, 1.1370))
    d_ = grip(sd, k, g0, g1, .0100)
    sw = mir((.2700, .2700, 1.1390))
    gf = axis_frame(sw, d_)
    mesh_object('Switch block ' + sd, merged(rbox((.052, .050, .048), .013, gf @ Matrix.Translation((0, 0, .002)), 4), lathe([(.0165, .022), (.0230, .024), (.0230, .036), (.0185, .040)], 32, gf)), 'matte', steer)
    if k > 0:
        mesh_object('Switch buttons L', merged(*[rbox((.006, .0120, .0100), .0018, Matrix.Translation(sw + Vector((-.0270, a, b)))) for a, b in ((-.004, .014), (.008, .015), (.002, .002))]), 'mesh', steer)
        mesh_object('Horn button', rbox((.008, .0160, .0130), .0025, Matrix.Translation(sw + Vector((-.0265, .004, -.0190))), 2), 'red', steer)
    else:
        mesh_object('Switch buttons R', merged(rbox((.010, .0100, .0060), .0018, Matrix.Translation(sw + Vector((-.012, .002, .0265)))), lathe([(.0075, 0), (.0075, .0040), (.0060, .0052), (0, .0052)], 26, axis_frame(sw + Vector((-.0245, 0, .003)), (-1, 0, 0)))), 'red', steer)
        mesh_object('Lamp button', rbox((.006, .0130, .0110), .0018, Matrix.Translation(sw + Vector((-.0265, -.010, -.0150)))), 'mesh', steer)
    lv = [mir(v) for v in ((.3080, .2300, 1.1260), (.3200, .2480, 1.1230), (.3220, .2760, 1.1190), (.3170, .3080, 1.1150), (.3060, .3440, 1.1110), (.2930, .3780, 1.1070), (.2840, .4000, 1.1040))]
    sm = smooth_path(lv, 6)
    mesh_object('Lever ' + sd, sweep(sm, superellipse(1, 1, 2.6, 14), (0, 0, 1), scale=[(.0085 - .0042 * min(1, i_ / len(sm) * 1.6), .0062 - .0018 * i_ / len(sm)) for i_ in range(len(sm))]), 'black', steer)
    mesh_object('Lever ball ' + sd, lathe([(0, -.0085), (.0058, -.0063), (.0085, 0), (.0058, .0063), (0, .0085)], 20, axis_frame(lv[-1] + Vector((-.001, k * .004, -.0005)), (0, 1, 0))), 'black', steer)
    pv = mir((.3040, .2260, 1.1270))
    mesh_object('Lever perch ' + sd, merged(rbox((.034, .044, .022), .007, Matrix.Translation(pv), 3), rod(mir((.2950, .1960, 1.1370)), mir((.2850, .2240, 1.1390)), .0175, 28), bar(mir((.2900, .2100, 1.1380)), pv, .030, .022, .005)), 'black', steer)
    st = [mir(v) for v in ((.2920, .2038, 1.1500), (.2918, .2038, 1.2120), (.2926, .2110, 1.2240), (.2950, .2320, 1.2340), (.3010, .3100, 1.2650), (.3055, .3800, 1.2930), (.3040, .3960, 1.3000), (.2960, .3990, 1.3040), (.2800, .3980, 1.3070))]
    mesh_object('Mirror stalk ' + sd, tube(st, .0048, 6, n=16), 'black', steer)
    mesh_object('Mirror foot ' + sd, lathe([(0, -.018), (.0120, -.016), (.0125, .006), (.0112, .010), (.0100, .034), (.0080, .038), (0, .038)], 24, axis_frame(mir((.2920, .2038, 1.1560)), (0, 0, 1))), 'black', steer)
    mc = mir((.2540, .3980, 1.3110))
    nf = axis_frame(mc, Vector((-1, -k * .14, -.10)))
    mesh_object('Mirror shell ' + sd, lathe([(.0457, .0060), (.0482, .0050), (.0490, .0000), (.0482, -.0080), (.0425, -.0190), (.0345, -.0250), (.0300, -.0265), (0, -.0265)], 60, nf), 'matte', steer)
    mesh_object('Mirror cap ' + sd, lathe([(.0310, -.0255), (.0305, -.0275), (.0280, -.0290), (0, -.0310)], 50, nf), 'alloy', steer)
    mesh_object('Mirror glass ' + sd, lathe([(.0458, .0056), (0, .0056)], 60, nf), 'mirror', steer)
    # Hand guard: a creased shell from the bar end round to the bar's inner bend.
    secs = [(0.216, 0.438, 1.157, 1.141, 1.127), (0.24, 0.4415, 1.1525, 1.137, 1.113), (0.27, 0.443, 1.1495, 1.133, 1.1), (0.302, 0.442, 1.15, 1.128, 1.09), (0.334, 0.435, 1.1595, 1.122, 1.077), (0.36, 0.421, 1.17, 1.117, 1.065), (0.384, 0.396, 1.1715, 1.115, 1.0595), (0.396, 0.365, 1.161, 1.113, 1.06), (0.402, 0.32, 1.1485, 1.1095, 1.0625), (0.402, 0.27, 1.135, 1.105, 1.0655), (0.399, 0.23, 1.124, 1.1, 1.069), (0.394, 0.2, 1.114, 1.094, 1.074)]

    def shield(bm, k=k):
        pts = [Vector((a, b, 0)) for a, b, *_ in secs]
        dense, zz = [], []
        for i in range(len(secs) - 1):
            for t in np.linspace(0, 1, 5)[: 5 if i == len(secs) - 2 else 4]:
                p0, p1, p2, p3 = pts[max(i - 1, 0)], pts[i], pts[i + 1], pts[min(i + 2, len(pts) - 1)]
                dense.append(.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3))
                zz.append([a + (b - a) * t for a, b in zip(secs[i][2:], secs[i + 1][2:])])
        rows = []
        for i, (p, (zt_, zm, zb)) in enumerate(zip(dense, zz)):
            d = (dense[min(i + 1, len(dense) - 1)] - dense[max(i - 1, 0)]).normalized()
            n = Vector((-d.y, d.x, 0))
            n = n if n.dot(p - Vector((.28, .28, 0))) > 0 else -n
            grow = .0110 * min(1, i / 14)
            ring = [(zt_, -.010 * min(1, i / 14)), ((zt_ + zm) / 2 + .002, .55 * grow), (zm, grow), ((zm + zb) / 2, .70 * grow), (zb, -.004)]
            out_ = [p + n * o + Vector((0, 0, z)) for z, o in ring]
            back = [q - n * .0035 for q in out_[::-1]]
            rows.append([bm.verts.new((q.x, k * q.y, q.z)) for q in out_ + back])
        m = len(rows[0])
        for a, b in zip(rows, rows[1:]):
            for j in range(m):
                bm.faces.new((a[j], a[(j + 1) % m], b[(j + 1) % m], b[j]))
        for r_ in (rows[0], rows[-1]):
            for j in range(4):
                bm.faces.new((r_[j], r_[j + 1], r_[m - 2 - j], r_[m - 1 - j]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh_object('Hand guard ' + sd, shield, 'guard', steer, sharp=24)
    be = axis_frame(mir((.2200, .4240, 1.1370)), mir((-.30, .95, 0)))
    mesh_object('Hand guard end ' + sd, lathe([(.0120, -.006), (.0180, -.004), (.0195, .0060), (.0190, .0185), (.0165, .0215), (.0110, .0215), (.0105, .0170), (0, .0170)], 40, be), 'black', steer)
    mesh_object('Hand guard bolt ' + sd, lathe([(.0088, .0165), (.0088, .0205), (.0070, .0220), (.0042, .0220), (.0038, .0190), (0, .0190)], 26, be), 'steel', steer)
    mesh_object('Hand guard mount ' + sd, merged(bar(mir((.3120, .1540, 1.1190)), mir((.3900, .2050, 1.0900)), .024, .010, .003), rod(mir((.3170, .1440, 1.1110)), mir((.3070, .1630, 1.1270)), .0170, 26)), 'black', steer)
rs = Vector((.3350, -.1900, 1.1420))
mesh_object('Brake reservoir', merged(fin(-.0225, .0225, 0, .0250, .0300, .006), fin(-.0240, .0240, .0170, .0265, .0070, .006), fin(-.0200, .0200, .0215, .0230, .0020, .005)), 'black', steer)
bpy.data.objects['Brake reservoir'].data.transform(Matrix.Translation(rs))
mesh_object('Reservoir stay', bar(rs + Vector((-.006, -.006, -.012)), Vector((.2990, -.2100, 1.1300)), .024, .010, .003), 'black', steer)
for nm, pts, r in (('Brake line', [(.330, -.204, 1.126), (.352, -.176, 1.096), (.372, -.140, 1.060), (.396, -.106, 1.016), (.420, -.070, .985), (.440, -.050, .960)], .0045),
                   ('Clutch cable', [(.330, .222, 1.122), (.380, .190, 1.098), (.440, .150, 1.072), (.500, .110, 1.040), (.522, .085, 1.000), (.512, .066, .965), (.480, .056, .930), (.458, .052, .900)], .0050),
                   ('Throttle cable 1', [(.300, -.245, 1.112), (.330, -.205, 1.088), (.362, -.160, 1.052), (.392, -.120, 1.008), (.424, -.086, .982), (.440, -.060, .950)], .0044),
                   ('Throttle cable 2', [(.292, -.240, 1.108), (.318, -.198, 1.078), (.352, -.152, 1.040), (.384, -.112, .998), (.416, -.078, .972), (.432, -.052, .942)], .0044),
                   ('Switch wiring', [(.280, .240, 1.112), (.312, .196, 1.082), (.346, .150, 1.046), (.384, .108, 1.000), (.420, .072, .968)], .0046)):
    mesh_object(nm, tube(pts, r, 8, n=10), 'rubber', steer)

# --- Headlamp with its grille, dial, indicators ---
lz = F.at('R', 2560, 1000, y=0)[2]
lx = lambda X: P('R', X, 1000, 0).x
lc = Vector((lx(2554), 0, lz))
f = axis_frame(lc, (1, 0, -.020))
R0, D0, D1 = .0935, lx(2583) - lx(2554), lx(2597) - lx(2554)
mesh_object('Headlamp shell', lathe([(0, -.125), (.030, -.122), (.055, -.111), (.0740, -.090), (.0860, -.060), (.0915, -.030), (.0930, -.006), (.0930, 0), (.0890, .001)], 112, f), 'matte', steer)
mesh_object('Headlamp ring', lathe([(.0900, .0005), (R0, .0010), (.0942, .0030), (.0940, D0 - .004), (.0920, D0), (.0885, D0 + .0005), (.0870, D0 - .003), (.0865, D0 - .012)], 128, f), 'silver', steer)
mesh_object('Headlamp lens', lathe([(.0868, D0 - .010), (.0800, D0 - .005), (.0600, D0 + .001), (.0300, D0 + .005), (0, D0 + .006)], 96, f), 'lens', steer)
mesh_object('Headlamp bowl', lathe([(.0866, D0 - .012), (.0780, D0 - .024), (.0500, D0 - .034), (0, D0 - .036)], 80, f), 'panel', steer)
at_l = lambda y, z, d: f @ Vector((y, z, d))
probe = f.inverted().to_3x3() @ Vector((0, 0, 1))
UP, SIDE = f.to_3x3() @ Vector((probe.x, probe.y, 0)).normalized(), Vector((0, 1, 0))
lamp = lambda y, z, d: f.translation + SIDE * y + UP * z + f.to_3x3().col[2] * d
lf = Matrix((SIDE, UP, f.to_3x3().col[2])).transposed().to_4x4()
lf.translation = f.translation
mesh_object('Headlamp cells', merged(*[rbox((.0210, .0300, .010), .003, lf @ Matrix.Translation((y_, .040, D0 - .020)), 2) for y_ in (-.0350, -.0118, .0118, .0350)], *[rbox((.0310, .0260, .010), .004, lf @ Matrix.Translation((y_, -.036, D0 - .020)), 2) for y_ in (-.0180, .0180)]), 'lampglass', steer)
mesh_object('Headlamp running lights', merged(*[bar(lamp(s_ * .012, .004, D0 - .016), lamp(s_ * .070, .014, D0 - .014), .0045, .006, .001, f.to_3x3().col[2]) for s_ in (1, -1)]), 'clear', steer)
mesh_object('Headlamp centre', prism([(-.0120, .012), (.0120, .012), (0, -.016)], .006, lf @ Matrix.Translation((0, 0, D0 - .012)), .001), 'mesh', steer)
mesh_object('Headlamp bezel', merged(rbox((.140, .008, .010), .002, lf @ Matrix.Translation((0, -.013, D0 - .020)), 2), lathe([(.0866, D0 - .012), (.0760, D0 - .013), (.0750, D0 - .022), (.0866, D0 - .022)], 90, f)), 'matte', steer)
wires = []
bulge = lambda y, z: D1 + .001 - (y * y + z * z) / .0870 ** 2 * (D1 - D0 - .001)


def wire(p, q, r=.0014, n=22):
    pts = []
    for t in np.linspace(0, 1, n):
        y_, z_ = p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t
        pts.append(lamp(y_, z_, bulge(y_, z_)))
    return sweep(pts, superellipse(r, r, 2, 8), f.to_3x3().col[2])


Rg = .0860
for i in range(-3, 4):
    c = i * .0215 + .010
    for s_ in (1, -1):
        # Slanting wires of the lower half, clipped to the ring and to the cross bars above.
        ts = np.linspace(-.13, .13, 400)
        ok = [(c + t * .7071, s_ * t * .7071 - .010) for t in ts if hypot(c + t * .7071, s_ * t * .7071 - .010) < Rg and s_ * t * .7071 - .010 < .008 - .10 * abs(c + t * .7071) * 0]
        if len(ok) > 30:
            wires.append(wire(ok[0], ok[-1]))
for y_ in (-.050, -.025, 0, .025, .050):
    wires.append(wire((y_ * .75, .010), (y_, sqrt(Rg ** 2 - y_ ** 2)), .0014))
for z_ in (.034, .058):
    w_ = sqrt(Rg ** 2 - z_ ** 2)
    wires.append(wire((-w_, z_), (w_, z_), .0014))
wires += [wire((-Rg * .985, .014), (0, -.004), .0020), wire((0, -.004), (Rg * .985, .014), .0020)]
circ = [lamp(Rg * cos(t), Rg * sin(t), bulge(Rg, 0) + .0005) for t in np.linspace(0, 2 * pi, 97)[:-1]]
wires.append(sweep(circ, superellipse(.0020, .0020, 2, 8), f.to_3x3().col[2], closed=True))
mesh_object('Headlamp grille', merged(*wires), 'black', steer)
tab = lambda a: merged(bar(lamp(.0955 * cos(a), .0955 * sin(a), D0 * .45), lamp(.0950 * cos(a), .0950 * sin(a), D0 + .004), .013, .0030, .001, (0, cos(a), sin(a))), bar(lamp(.0950 * cos(a), .0950 * sin(a), D0 + .003), lamp(.0850 * cos(a), .0850 * sin(a), D0 + .005), .010, .003, .001, f.to_3x3().col[2]))
GA = [radians(90), radians(-19), radians(199)]
mesh_object('Grille clips', merged(*[tab(a) for a in GA]), 'black', steer)
mesh_object('Grille screws', merged(*[lathe(BOLT(.0052), 18, axis_frame(lamp(.0975 * cos(a), .0975 * sin(a), D0 * .42), (0, cos(a), sin(a)))) for a in GA[1:]]), 'steel', steer)
for sd, k in (('L', 1), ('R', -1)):
    br = lambda *p: [W_(k, X, Y, y_) for X, Y, y_ in p]
    boss = W_(k, 2532, 998, .1040)
    mesh_object('Lamp bracket ' + sd, merged(tube(br((2412, 962, .0920), (2436, 954, .0930), (2462, 955, .0950), (2500, 970, .0990), (2526, 982, .1020)), .0088, 6, n=16), tube(br((2528, 1014, .1020), (2512, 1034, .0990), (2496, 1062, .0950), (2484, 1085, .0920), (2474, 1096, .0900)), .0088, 6, n=16), sweep(smooth_path(br((2434, 958, .0910), (2450, 988, .0910), (2470, 1030, .0910), (2492, 1062, .0920)), 5), superellipse(.0050, .0095, 3, 14), (0, 1, 0)), lathe([(0, -.012), (.0195, -.012), (.0205, -.008), (.0205, .006), (.0180, .0090), (0, .0090)], 44, axis_frame(boss, (0, k, 0)))), 'silver', steer)
    mesh_object('Lamp pivot ' + sd, merged(lathe([(.0125, .0080), (.0125, .0100), (.0100, .0100), (.0095, .0085), (.0075, .0085), (.0070, .0110), (.0040, .0110), (.0036, .0095), (0, .0095)], 36, axis_frame(boss, (0, k, 0)))), 'steel', steer)
    # Leaf-shaped indicators on the lower yoke: pale lens in front, dark shell behind.
    zc, xc = .7965, P('R', 2447, 1108, -.158).x
    leaf = lambda r_, s_, dx: (lambda bm: _leaf(bm, r_, s_, dx, k, zc, xc))
    prof = [(.1530, .30), (.1600, .62), (.1720, .86), (.1880, 1.0), (.2040, .97), (.2180, .80), (.2290, .55), (.2370, .28), (.2400, .06)]

    def _leaf(bm, r_, s_, dx, k, zc, xc):
        rows = [[bm.verts.new((xc + dx + s_ * 1.45 * r_ * w_ * cos(t), k * y_, zc + r_ * w_ * sin(t))) for t in np.linspace(-pi / 2, pi / 2, 13)] for y_, w_ in prof]
        for a, b in zip(rows, rows[1:]):
            for i in range(12):
                bm.faces.new((a[i], a[i + 1], b[i + 1], b[i]))
            bm.faces.new((a[0], b[0], b[-1], a[-1]))
        bm.faces.new(rows[0])
        bm.faces.new(rows[-1])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh_object('Front indicator housing ' + sd, leaf(.0158, -1, 0), 'matte', steer)
    mesh_object('Front indicator lens ' + sd, leaf(.0150, .8, .0002), 'clear', steer)
    mesh_object('Indicator stem ' + sd, merged(rod((xc, k * .1300, zc), (xc, k * .1580, zc), .0062, 18), lathe([(.0170, 0), (.0170, .012), (.0120, .017), (0, .017)], 30, axis_frame(Vector((xc, k * .1230, zc)), (0, k, 0)))), 'black', steer)
    mesh_object('Indicator lamp ' + sd, merged(*[rod((xc + .014, k * y_, zc), (xc + .018, k * y_, zc), .0050, 14) for y_ in (.176, .190, .204)]), 'reflector', steer)
nd = Vector((-.70, 0, .714)).normalized()
face = P('R', 2447, 840, 0)
face.y = .0300
tf = Matrix((Vector((0, -1, 0)), nd.cross(Vector((0, -1, 0))), nd)).transposed().to_4x4()
tf.translation = face
f = axis_frame(face, nd)
mesh_object('Dial case', lathe([(0, -.0840), (.0300, -.0820), (.0460, -.0740), (.0560, -.0580), (.0600, -.0400), (.0610, -.0080), (.0600, -.0010), (.0560, 0), (.0530, -.0030), (.0520, -.0060)], 80, f), 'matte', steer)
mesh_object('Dial glass', lathe([(.0530, -.0045), (0, -.0045)], 80, f), 'panel', steer)
mesh_object('Dial side pod', merged(rbox((.066, .062, .056), .012, tf @ Matrix.Translation((.0600, .010, -.0300)), 4)), 'matte', steer)
mesh_object('Dial side glass', rbox((.044, .040, .0006), .0002, tf @ Matrix.Translation((.0660, .010, -.0016))), 'screen', steer)
ticks = []
for i in range(51):
    a = radians(225 - i * 270 / 50)
    l_ = .0070 if i % 5 == 0 else .0032
    ticks.append(bar(tf @ Vector((.0500 * cos(a), .0500 * sin(a), -.0040)), tf @ Vector(((.0500 - l_) * cos(a), (.0500 - l_) * sin(a), -.0040)), .0012 if i % 5 == 0 else .0006, .0004, 0, nd))
mesh_object('Dial marks', merged(*ticks), 'white', steer)
for i in range(11):
    a = radians(225 - i * 27)
    text_object(f'Dial number {i}', str(i), .0085, tf @ Matrix.Translation((.0365 * cos(a), .0365 * sin(a), -.0040)), 'white', .0002, steer)
text_object('Dial unit', 'x1000 r/min', .0050, tf @ Matrix.Translation((0, .016, -.0040)), 'white', .0002, steer)
text_object('Dial speed', '88', .0190, tf @ Matrix.Translation((.0640, .014, -.0010)), 'white', .0002, steer)
text_object('Dial gear', 'N', .0100, tf @ Matrix.Translation((.0640, -.004, -.0010)), 'white', .0002, steer)
nl = radians(222)
mesh_object('Dial needle', merged(bar(tf @ Vector((-.008 * cos(nl), -.008 * sin(nl), -.0030)), tf @ Vector((.0420 * cos(nl), .0420 * sin(nl), -.0030)), .0022, .0008, 0, nd)), 'red', steer)
mesh_object('Dial hub', lathe([(.0070, -.0040), (.0070, -.0018), (0, -.0015)], 30, f), 'black', steer)
mesh_object('Dial stay', merged(bar(face - nd * .070, top + Vector((.010, .010, .004)), .060, .016, .004), rbox((.052, .110, .040), .008, Matrix.Translation(P('R', 2450, 925, 0)) @ Matrix.Rotation(-.40, 4, 'Y'), 3)), 'black', steer)
# --- Tank, seats, side covers ---
from mathutils.bvhtree import BVHTree as _B


def meets(ob):
    return _B.FromPolygons([ob.matrix_world @ v.co for v in ob.data.vertices], [list(p.vertices) for p in ob.data.polygons])


def soften(tri, r, n=5):
    """Triangle or other outline with rounded corners."""
    out_ = []
    for i in range(len(tri)):
        a, b, c = Vector((*tri[i - 1], 0)), Vector((*tri[i], 0)), Vector((*tri[(i + 1) % len(tri)], 0))
        p, q = b + (a - b).normalized() * r, b + (c - b).normalized() * r
        for t in map(float, np.linspace(0, 1, n)):
            v = (1 - t) ** 2 * p + 2 * t * (1 - t) * b + t * t * q
            out_.append((v.x, v.y))
    return out_


FLAG = [[(163, 624), (237, 626), (233, 652), (219, 755), (206, 735), (215, 657), (188, 680), (181, 667), (205, 648), (171, 641)],
        [(305, 643), (379, 653), (369, 666), (332, 660), (353, 681), (342, 693), (315, 666), (301, 742), (286, 762), (299, 672)]]
r2 = lambda pts, y=-.16: [tuple(p) for p in F.s('R', y, pts)]
tank = load_part('Tank', ['paint', 'stripe', 'rubber'], keep=1.6)
tt = meets(tank)
zpx = lambda pts: r2([(2100 + a / 4.5, 900 + b / 4.5) for a, b in pts])
for sd, k in (('L', 1), ('R', -1)):
    lettering('Tank badge ' + sd, [[soften(zpx([(130, 546), (429, 590), (240, 832)]), .0050)]], k, 'ink', tank, .0004, .0010, .005)
    lettering('Tank badge flag ' + sd, [[zpx(p)] for p in FLAG], k, 'white', tank, .0013, .0004, .004)
    a, b = P('R', 2100 + 188 / 4.5, 900 + 583 / 4.5, -.165), P('R', 2100 + 365 / 4.5, 900 + 607 / 4.5, -.165)
    d = b - a
    run = Vector((d.x, 0, d.z)).normalized() if k < 0 else Vector((-d.x, 0, -d.z)).normalized()
    nn = Vector((0, k, 0))
    fr = Matrix((run, nn.cross(run), nn)).transposed().to_4x4()
    fr.translation = Vector(((a.x + b.x) / 2, k * .20, (a.z + b.z) / 2))
    arc_word('Tank name ' + sd, d.length, .0066, fr, 'white', tank, (0, k, 0), .0014)
    # The pads carry a raised maker's mark and two rows of dots.
    dots = [(1893 + 13.7 * i, 1050 + 2.2 * i) for i in range(7)] + [(1885 + 13.9 * i, 1061 + 1.8 * i) for i in range(6)]
    lettering('Pad dots ' + sd, [[[(cx + .0032 * cos(t), cz + .0032 * sin(t)) for t in np.linspace(0, 2 * pi, 14)[:-1]]] for cx, cz in r2(dots, -.13)], k, 'rubber', tank, .0002, .0008, .006)
    lettering('Pad mark ' + sd, [[r2([(1862, 1039), (1888, 1042), (1872, 1063)], -.13), r2([(1866, 1042), (1882, 1044), (1872, 1057)], -.13)]], k, 'rubber', tank, .0002, .0008, .006)
cx = P('R', 2147, 912, 0).x
hit, nn, _, _ = tt.ray_cast(Vector((cx, 0, 1.3)), Vector((0, 0, -1)))
f = axis_frame(hit - Vector((0, 0, .0010)), Vector((nn.x, 0, nn.z)))
mesh_object('Fuel cap', lathe([(.0425, -.008), (.0425, .0020), (.0430, .0060), (.0425, .0120), (.0395, .0150), (.0340, .0162), (.0325, .0150), (0, .0160)], 72, f), 'chrome')
mesh_object('Fuel cap flap', merged(rbox((.018, .034, .0040), .0018, f @ Matrix.Translation((.006, 0, .0170)), 3)), 'chrome')
seat_ = load_part('Rider seat', ['seat'], keep=1.6)
ps = load_part('Pillion seat', ['seat'], keep=1.6)


def stitches(name, target, pts, y):
    """A dashed thread line laid on both sides of a seat."""
    q = smooth_path([Vector((a, 0, b)) for a, b in F.s('R', -y, pts)], 6)
    d_, runs, L_ = 0, [], 0
    dense = []
    for a, b in zip(q, q[1:]):
        n = max(1, int((b - a).length / .0012))
        dense += [a.lerp(b, i / n) for i in range(n)]
    segs = [(dense[i], dense[min(i + 4, len(dense) - 1)]) for i in range(0, len(dense) - 5, 6)]
    for sd, k in (('L', 1), ('R', -1)):
        ob = mesh_object(f'{name} {sd}', merged(*[bar(Vector((a.x, k * .19, a.z)), Vector((b.x, k * .19, b.z)), .0013, .0006, 0, (0, k, 0)) for a, b in segs]), 'stitch')
        conform(ob, target, (0, k, 0), .0002)


stitches('Rider seat stitching', seat_, F.WELT_F[1:-1], .13)
stitches('Pillion seat stitching', ps, F.WELT_R[1:-1], .10)
stitches('Pillion seam stitching', ps, F.SEAM[:], .10)
fr = Matrix((Vector((0, -1, 0)), Vector((0, 0, 1)), Vector((-1, 0, 0)))).transposed().to_4x4()
fr.translation = Vector((-1.0, 0, F.at('B', 5505, 2750, x=-.800)[2]))
arc_word('Seat name', .1080, .0150, fr, 'white', ps, (-1, 0, 0), .0004)
tail_ = load_part('Tail cowl', ['silver', 'tail'], keep=1.6)
for sd, k in (('L', 1), ('R', -1)):
    sc_ = load_part('Side cover ' + sd, ['cover'], keep=1.6)
    up_ = [(1520, 1181), (1562, 1173), (1640, 1167), (1740, 1168), (1793, 1177), (1819, 1192), (1822, 1206), (1787, 1234), (1769, 1243), (1746, 1242), (1650, 1219), (1562, 1196)]
    lettering('Cover panel ' + sd, [[r2(up_, -.147)]], k, 'panel2', sc_, .0002, .0006, .005)
    if k < 0:
        plate = [(1584, 1169), (1592, 1163), (1625, 1160.5), (1660, 1160), (1720, 1167), (1780, 1180), (1796, 1187), (1797, 1194), (1788, 1210), (1773, 1225), (1758, 1229), (1732, 1221), (1722, 1204), (1710, 1197), (1600, 1172)]
        holes = [[(hx_ + 8.6 * cos(t), hy_ + 7.4 * sin(t)) for t in np.linspace(0, 2 * pi, 22)[:-1]] for hx_, hy_ in ((1678, 1177), (1711, 1185), (1743, 1193))]
        lettering('Name plate', [[r2(plate, -.150)] + [r2(h_, -.150) for h_ in holes]], k, 'alloy', sc_, .0009, .0022, .005)
        a, b = P('R', 1594, 1177, -.150), P('R', 1716, 1209, -.150)
        d = b - a
        run = Vector((d.x, 0, d.z)).normalized()
        fr = Matrix((run, Vector((0, -1, 0)).cross(run), Vector((0, -1, 0)))).transposed().to_4x4()
        fr.translation = Vector(((a.x + b.x) / 2, -.2, (a.z + b.z) / 2))
        conform(word('Side name', 'SCRAMBLER 400 X', d.length, .0088, fr, 'white', .0003, 1.0, 'italic', .012), sc_, (0, -1, 0), .0010)
        for i, (x0, y0, x1, y1, r_) in enumerate(((1614, 1241, 1704, 1270, 9.5), (1637, 1276, 1685, 1291, 7.5))):
            u = Vector((x1 - x0, y1 - y0, 0)).normalized()
            t0 = np.arctan2(u.y, u.x)
            ring = [(x1 + r_ * cos(t0 + t), y1 + r_ * sin(t0 + t)) for t in np.linspace(-pi / 2, pi / 2, 9)] + [(x0 + r_ * cos(t0 + t), y0 + r_ * sin(t0 + t)) for t in np.linspace(pi / 2, 3 * pi / 2, 9)]
            lettering(f'Cover grille {i}', [[r2(ring, -.150)]], k, 'mesh', sc_, .0004, .0005, .005)
            nh = int((Vector((x1 - x0, y1 - y0)).length + r_) / 5.2)
            hs = [(x0 - 3 + u.x * 5.2 * j + v_ * 4.6 * -u.y + (j_ % 2) * 2.6 * u.x, y0 + u.y * 5.2 * j + v_ * 4.6 * u.x + (j_ % 2) * 2.6 * u.y) for j_, v_ in enumerate((-1, 0, 1)) for j in range(nh + 1)]
            lettering(f'Cover grille holes {i}', [[r2([(a_ + 1.75 * cos(t), b_ + 1.75 * sin(t)) for t in np.linspace(0, 2 * pi, 7)[:-1]], -.150)] for a_, b_ in hs], k, 'ink', sc_, .0009, .0002, .02)
    thr = load_part('Throttle cover ' + sd, ['alloy'], keep=1.6)
    lettering('Throttle cover slot ' + sd, [[r2([(1866, 1293), (1883, 1292), (1893, 1287), (1911, 1268), (1909, 1264), (1897, 1262), (1914, 1263.5), (1914, 1269), (1896, 1291), (1884, 1295.5), (1867, 1296)], -.112)]], k, 'ink', thr, .0003, .0004, .005)
    studs('Throttle cover bolts ' + sd, [(W_(k, 1812, 1317, .1080), .0062)], k, washer='alloy')
ov_ = load_part('Oval cover', ['silver'], keep=1.6)
ov_.data.transform(Matrix.Translation((0, .0060, 0)))      # stands clear of the cover beside it, so its whole outline shows
ov_.data.update()
mesh_object('Oval cover holes', merged(*[lathe([(.0036, -.004), (.0036, .0006), (0, .0006)], 16, axis_frame(Vector((P('L', X, Y, .152).x, .1599, P('L', X, Y, .152).z)), (0, 1, 0))) for X, Y in ((650, 353), (656, 351.2), (662, 349.4), (655, 357), (661.5, 355.4))]), 'ink')

# --- Tail ---
rail = [P('R', X, Y, y) for X, Y, y in ((1262, 1064, -.1010), (1235, 1059, -.1030), (1180, 1045, -.1045), (1120, 1027, -.1050), (1086, 1008, -.1040), (1058, 976, -.0975), (1036, 946, -.0905), (1018, 924, -.0820))]
gz = F.at('B', 5500, 2635, x=-.8620)[2]
rail += [Vector((-.8500, -.0690, gz - .0115)), Vector((-.8585, -.0520, gz - .0080)), Vector((-.8620, -.0280, gz - .0080)), Vector((-.8625, 0, gz - .0080))]
rl = smooth_path(rail + [Vector((p.x, -p.y, p.z)) for p in rail[-2::-1]], 6)
ups = [Vector((0, 1, 0))]
for i in range(1, len(rl)):
    t_ = (rl[min(i + 1, len(rl) - 1)] - rl[i - 1]).normalized()
    ups.append((ups[-1] - t_ * ups[-1].dot(t_)).normalized())
n = len(rl)
flat = [abs(i / (n - 1) - .5) * 2 for i in range(n)]
mesh_object('Grab rail', sweep(rl, superellipse(1, 1, 3, 20), ups, scale=[(float(np.interp(q, [0, .30, .55, 1], [.0085, .0110, .0170, .0165])), float(np.interp(q, [0, .30, .55, 1], [.0085, .0085, .0060, .0055]))) for q in flat]), 'guard')
for sd, k in (('L', 1), ('R', -1)):
    studs('Grab rail bolts ' + sd, [(W_(k, X, Y, .1110), .0105) for X, Y in ((1111, 1029), (1235, 1064))], k)
    mesh_object('Grab rail seats ' + sd, merged(*[rod(W_(k, X, Y, .085), W_(k, X, Y, .1090), .0125, 26) for X, Y in ((1111, 1029), (1235, 1064))]), 'black')
arm = [(1160, 1066, .0420, .010), (1080, 1066, .0420, .013), (1030, 1072, .0400, .014), (980, 1082, .0340, .0135), (930, 1096, .0260, .0125), (890, 1109, .0180, .0120), (860, 1120, .0150, .0120), (838, 1124, .0150, .0110)]
pts = [P('R', X, Y, 0) for X, Y, _, _ in arm]
sm = smooth_path(pts, 6)
u_ = np.linspace(0, len(arm) - 1, len(sm))
mesh_object('Tail arm', sweep(sm, superellipse(1, 1, 3.2, 24), (0, 0, 1), scale=[(float(np.interp(q, range(len(arm)), [a_[2] for a_ in arm])), float(np.interp(q, range(len(arm)), [a_[3] for a_ in arm]))) for q in u_]), 'matte')
rz = .7815
rx_ = -.9930
mesh_object('Rear indicator bar', merged(rod((rx_, -.108, rz), (rx_, .108, rz), .0075, 20), rbox((.050, .058, .026), .010, Matrix.Translation((rx_ + .004, 0, rz + .002)), 4)), 'matte')
for sd, k in (('L', 1), ('R', -1)):
    prof = [(.0960, .42), (.1060, .72), (.1180, .92), (.1320, 1.0), (.1480, .95), (.1620, .78), (.1720, .52), (.1790, .25), (.1810, .06)]

    def leaf_(r_, s_, dx, k=k):
        def build(bm):
            rows = [[bm.verts.new((rx_ + dx + s_ * 1.7 * r_ * w_ * cos(t), k * y_, rz + r_ * w_ * sin(t))) for t in np.linspace(-pi / 2, pi / 2, 13)] for y_, w_ in prof]
            for a, b in zip(rows, rows[1:]):
                for i in range(12):
                    bm.faces.new((a[i], a[i + 1], b[i + 1], b[i]))
                bm.faces.new((a[0], b[0], b[-1], a[-1]))
            bm.faces.new(rows[0])
            bm.faces.new(rows[-1])
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        return build
    mesh_object('Rear indicator housing ' + sd, leaf_(.0150, 1, 0), 'matte')
    mesh_object('Rear indicator lens ' + sd, leaf_(.0143, -.9, -.0002), 'clear')
    mesh_object('Rear indicator lamp ' + sd, merged(*[rod((rx_ - .015, k * y_, rz), (rx_ - .019, k * y_, rz), .0046, 14) for y_ in (.124, .138, .152)]), 'reflector')
c4 = [F.meet(*q)[0] for q in ((('B', 5110, 3430), ('RB', 2750, 3435), ('LB', 7380, 3440)), (('B', 5890, 3430), ('RB', 3190, 3440), ('LB', 7920, 3440)), (('B', 5110, 3800), ('RB', 2595, 3780), ('LB', 7510, 3795)), (('B', 5890, 3800), ('RB', 3030, 3790), ('LB', 8045, 3790)))]
print('PLATE', [p.round(3).tolist() for p in c4])
a, b = (Vector(c4[0]) + Vector(c4[1])) / 2, (Vector(c4[2]) + Vector(c4[3])) / 2
a.y = b.y = 0
up_ = (a - b).normalized()
nr = Vector((-up_.z, 0, up_.x))
pr_ = Matrix((up_.cross(nr), up_, nr)).transposed().to_4x4()
pr_.translation = (a + b) / 2
mesh_object('Plate rear', rbox((abs(c4[0][1] - c4[1][1]), (a - b).length, .0030), .0010, pr_), 'plate')


def flat_shape(name, rings, fr, z, t, mat):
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
    return link(bpy.data.objects.new(name, me))


tri = lambda w: soften([(-w / 2, w * .40), (w / 2, w * .40), (0, -w * .43)], w * .07)
S_ = .052 / 299
flag_ = [[((a_ - 250) * S_, -((b_ - .147 * (a_ - 130)) - 668) * S_) for a_, b_ in p] for p in FLAG]
mk = pr_ @ Matrix.Translation((0, .020, 0))
flat_shape('Plate mark', [tri(.058), tri(.051)], mk, .0019, .0006, 'white')
flat_shape('Plate mark flag', flag_, mk, .0019, .0006, 'white')
word('Plate words', 'FOR THE RIDE', .072, .0085, pr_ @ Matrix.Translation((0, -.0210, .0017)), 'white', .0004, 1.0, 'bold', .012)
rr_ = P('R', 822, 1151, 0)
mesh_object('Rear reflector', rbox((.0080, .1120, .0230), .0040, Matrix.Translation(rr_ + Vector((-.003, 0, 0))), 3), 'tail')
mesh_object('Rear reflector seat', rbox((.0100, .1160, .0270), .0040, Matrix.Translation(rr_ + Vector((.005, 0, 0))), 3), 'black')
hg = [(872, 1134), (873, 1144), (850, 1172), (832, 1206), (818, 1222), (808, 1240), (800, 1236), (806, 1200), (816, 1184), (828, 1176), (838, 1164), (836, 1140)]
mesh_object('Plate hanger', merged(slab(F.s('R', -.025, hg), .0250, .0500, 1, .005), slab(F.s('R', -.06, [(812, 1186), (822, 1190), (812, 1210), (804, 1206)]), .0700, .1400, 1, .003)), 'black')

# --- Frame: black cradle in front, grey loop behind ---
for sd, k in (('L', 1), ('R', -1)):
    tp = [W_(k, X, Y, y) for X, Y, y in ((1607, 1372, .1290), (1578, 1328, .1290), (1540, 1276, .1270), (1500, 1224, .1240), (1455, 1174, .1200), (1405, 1131, .1160), (1345, 1095, .1110), (1280, 1066, .1040), (1210, 1046, .0980), (1150, 1032, .0920))]
    mesh_object('Rear frame tube ' + sd, tube(tp, .0155, 6, n=24), 'rail')
    mesh_object('Rear frame boss ' + sd, lathe([(0, -.030), (.0340, -.030), (.0345, .0080), (.0325, .0110), (.0230, .0110), (.0220, .0070), (0, .0070)], 48, axis_frame(W_(k, 1607, 1375, .1370), (0, k, 0))), 'rail')
    studs('Rear frame bolt ' + sd, [(W_(k, 1607, 1375, .1450), .0165)], k)
    lo_ = [W_(k, X, Y, y) for X, Y, y in ((1500, 1236, .1080), (1470, 1212, .1070), (1400, 1166, .1040), (1320, 1124, .1000), (1240, 1090, .0950), (1160, 1064, .0900))]
    mesh_object('Rear frame lower rail ' + sd, sweep(smooth_path(lo_, 6), superellipse(.0045, .0110, 4, 16), (0, 0, 1)), 'rail')
    studs('Undertray bolts ' + sd, [(W_(k, X, Y, .1120), .0070) for X, Y in ((1424, 1196), (1440, 1207))], k)
    mid_ = [W_(k, X, Y, y) for X, Y, y in ((1893, 1192, .1040), (1840, 1245, .1130), (1770, 1306, .1180), (1700, 1358, .1180), (1664, 1410, .1160), (1650, 1470, .1120))]
    mesh_object('Middle tube ' + sd, tube(mid_, .0135, 6, n=20), 'frame')
    in_ = [W_(k, X, Y, y) for X, Y, y in ((1862, 1192, .0850), (1810, 1236, .0920), (1744, 1290, .0960), (1684, 1338, .0960))]
    mesh_object('Middle inner tube ' + sd, tube(in_, .0100, 6, n=16), 'frame')
    pl = [(1625, 1352), (1660, 1338), (1722, 1336), (1748, 1350), (1744, 1385), (1722, 1420), (1716, 1470), (1720, 1546), (1700, 1562), (1660, 1560), (1650, 1500), (1640, 1430), (1618, 1396)]
    mesh_object('Pivot plate ' + sd, slab(F.s('R', -.112, pl), .1180, .012, k, .004), 'frame')
    mesh_object('Swinging arm pivot ' + sd, lathe([(.0340, -.030), (.0340, .0030), (.0300, .0060), (.0250, .0060), (.0240, .0020), (.0150, .0020), (.0140, .0050), (0, .0050)], 44, axis_frame(W_(k, 1712, 1490, .1230), (0, k, 0))), 'matte')
    tt_ = [Vector((fork_x(.90) - .088, k * .022, .905)), Vector((.330, k * .050, .868)), Vector((.250, k * .072, .800)), Vector((.120, k * .086, .745)), W_(k, 1970, 1160, .0920), W_(k, 1893, 1190, .1020)]
    mesh_object('Top tube ' + sd, tube(tt_, .0140, 6, n=18), 'frame')
    dn = [Vector((fork_x(.80) - .096, k * .024, .806)), W_(k, 2330, 1138, .0420), W_(k, 2290, 1174, .0560), W_(k, 2268, 1215, .0660), W_(k, 2246, 1285, .0740), W_(k, 2215, 1360, .0820), W_(k, 2170, 1440, .0880), W_(k, 2125, 1505, .0920), W_(k, 2110, 1560, .0900)]
    mesh_object('Down tube ' + sd, tube(dn, .0145, 6, n=20), 'frame')
    mesh_object('Down brace ' + sd, tube([W_(k, 2178, 1172, .0800), W_(k, 2202, 1235, .0800), W_(k, 2232, 1312, .0770)], .0115, 5, n=16), 'frame')
    gus = [(2214, 1205), (2262, 1205), (2240, 1290)]
    mesh_object('Down gusset ' + sd, slab(F.s('R', -.072, gus), .0745, .005, k, .002), 'frame')
    mesh_object('Gusset holes ' + sd, merged(*[lathe([(r_, -.001), (r_, .0008), (0, .0008)], 20, axis_frame(W_(k, X, Y, .0745), (0, k, 0))) for X, Y, r_ in ((2231, 1224, .0062), (2231, 1249, .0040))]), 'alloy')
    em = [(2098, 1448), (2125, 1440), (2146, 1462), (2150, 1500), (2160, 1530), (2148, 1562), (2128, 1556), (2118, 1510), (2098, 1484)]
    mesh_object('Engine mount plate ' + sd, slab(F.s('R', -.100, em), .1060, .007, k, .002), 'frame')
    studs('Engine mount bolts ' + sd, [(W_(k, 2118, 1472, .1090), .0120), (W_(k, 2142, 1537, .1070), .0075)], k)
    # Panel between the tank and the side cover.
    pn_ = [(1700, 1146), (1770, 1130), (1800, 1118), (1850, 1123), (1940, 1141), (1972, 1147), (1976, 1154), (1950, 1168), (1928, 1184), (1900, 1190), (1860, 1188), (1800, 1172), (1750, 1156)]
    mesh_object('Under-tank panel ' + sd, slab(F.s('R', -.120, pn_), .1230, .030, k, .007), 'guard')
hs0, hs1 = low + Vector((-.055, 0, .026)), top + Vector((-.055, 0, -.018))
mesh_object('Headstock', rod(hs0, hs1, .0280, 32), 'frame')
mesh_object('Backbone', merged(bar(hs1 + Vector((-.030, 0, -.040)), (.060, 0, .800), .050, .060, .008), slab(F.s('R', -.03, [(2360, 985), (2330, 992), (2310, 1060), (2320, 1110), (2380, 1104), (2404, 1080), (2380, 1020)]), .030, .060, 1, .006)), 'frame')
mesh_object('Frame cross tubes', merged(rod((-.300, -.112, .545), (-.300, .112, .545), .0130), rod((-.030, -.098, .712), (-.030, .098, .712), .0120), rod((-.194, -.118, .437), (-.194, .118, .437), .0160), rod((-.225, -.112, .372), (-.225, .112, .372), .0130), rod((-.500, -.110, .770), (-.500, .110, .770), .0100), rod((-.410, -.125, .566), (-.410, .125, .566), .0190, 26)), 'frame')
ab = [(1530, 1162), (1700, 1158), (1900, 1190), (1870, 1230), (1760, 1330), (1700, 1345), (1620, 1335), (1550, 1262)]
mesh_object('Airbox', slab(F.s('R', -.095, ab), .0900, .180, 1, .012), 'matte')
sb = [(1330, 1062), (1420, 1140), (1500, 1158), (1700, 1147), (1780, 1115), (1800, 1140), (1700, 1165), (1500, 1190), (1430, 1180), (1310, 1100)]
mesh_object('Seat base', slab(F.s('R', -.080, sb), .0850, .170, 1, .006), 'matte')
mesh_object('Pillion base', slab(F.s('R', -.080, [(1085, 994), (1200, 1024), (1290, 1042), (1330, 1062), (1310, 1078), (1200, 1050), (1100, 1022)]), .0830, .166, 1, .005), 'matte')
ut = [(1100, 1058), (1180, 1068), (1260, 1090), (1340, 1126), (1420, 1168), (1474, 1206), (1474, 1240), (1490, 1244), (1500, 1236), (1500, 1200), (1420, 1150), (1340, 1106), (1240, 1066), (1140, 1046)]
mesh_object('Undertray', slab(F.s('R', -.085, ut), .0900, .180, 1, .004), 'rail')
mesh_object('Undertray end', slab(F.s('R', -.07, [(1462, 1222), (1500, 1226), (1520, 1262), (1512, 1312), (1494, 1316), (1484, 1248), (1466, 1244)]), .0740, .148, 1, .005), 'matte')
mesh_object('Tank tail cover', slab(F.s('R', -.05, [(1770, 1056), (1800, 1056), (1850, 1110), (1790, 1112)]), .0600, .120, 1, .004), 'matte')
mesh_object('Head cover panel', slab(F.s('R', -.05, [(2290, 1090), (2330, 1078), (2400, 1086), (2392, 1104), (2300, 1140), (2272, 1160), (2262, 1140)]), .0560, .112, 1, .005), 'matte')

# --- Swinging arm, shock, stand, inner mudguard ---
for sd, k in (('L', 1), ('R', -1)):
    a = [W_(k, X, Y, y) for X, Y, y in ((1218, 1604, .1230), (1300, 1587, .1230), (1400, 1562, .1220), (1500, 1537, .1180), (1590, 1515, .1090), (1680, 1494, .0980))]
    mesh_object('Swinging arm ' + sd, sweep(smooth_path(a, 5), superellipse(1, 1, 6, 28), (0, 0, 1), scale=[(.0120, float(np.interp(i, [0, 25], [.0320, .0390]))) for i in range(len(smooth_path(a, 5)))]), 'frame' if 0 else 'matte', sharp=30)
    ep = [(1112, 1622), (1120, 1604), (1140, 1598), (1230, 1572), (1248, 1580), (1248, 1634), (1230, 1644), (1130, 1650), (1118, 1642)]
    mesh_object('Swinging arm end ' + sd, slab(F.s('R', -.123, ep), .1340, .0210, k, .004), 'matte')
    ax_ = axis_frame(Vector((-AXLE_X, k * .1385, RR)), (0, k, 0))
    ad = [(1112, 1626), (1118, 1611), (1140, 1604), (1200, 1593), (1210, 1601), (1210, 1622), (1200, 1631), (1130, 1646), (1118, 1642)]
    mesh_object('Axle plate ' + sd, slab(F.s('R', -.137, ad), .1370, .0050, k, .001), 'alloy')
    mesh_object('Axle slots ' + sd, merged(slab(F.s('R', -.137, [(1125, 1620), (1134, 1614), (1142, 1614), (1136, 1631), (1128, 1632)]), .1374, .001, k, 0), slab(F.s('R', -.137, [(1182, 1605), (1200, 1602), (1204, 1608), (1202, 1618), (1184, 1622)]), .1374, .001, k, 0)), 'ink')
    mesh_object('Axle nut ' + sd, merged(rbox((.034, .034, .0060), .003, ax_ @ Matrix.Rotation(.2, 4, 'Z'), 2), lathe([(.0125, .002), (.0125, .0100), (.0105, .0115), (.0070, .0115), (.0065, .0060), (0, .0060)], 30, ax_)), 'steel')
    mesh_object('Chain adjuster ' + sd, merged(rod(W_(k, 1196, 1609, .1370), W_(k, 1219, 1604, .1370), .0040, 14), rod(W_(k, 1212, 1605.5, .1370), W_(k, 1222, 1603.5, .1370), .0072, 6)), 'steel')
mesh_object('Rear spindle', rod((-AXLE_X, -.140, RR), (-AXLE_X, .140, RR), .0085), 'steel')
mesh_object('Rear spacers', merged(rod((-AXLE_X, -.125, RR), (-AXLE_X, -.1060, RR), .0165, 24), rod((-AXLE_X, .0820, RR), (-AXLE_X, .125, RR), .0165, 24)), 'alloy')
br_x = P('R', 1590, 1515, 0)
mesh_object('Swinging arm bridge', merged(rod((br_x.x, -.108, br_x.z), (br_x.x, .108, br_x.z), .0300, 28), rod(W_(1, 1700, 1490, -.105), W_(1, 1700, 1490, .105), .0260, 28)), 'matte')
s0, s1 = P('R', 1612, 1545, 0), P('R', 1545, 1290, 0)
d_ = s1 - s0
g, L = axis_frame(s0, d_), d_.length
mesh_object('Shock body', lathe([(0, -.012), (.0160, -.012), (.0160, .020), (.0225, .025), (.0225, L * .52), (.0100, L * .53), (.0100, L * .84), (.0300, L * .85), (.0300, L + .010), (0, L + .010)], 36, g), 'iron')
mesh_object('Shock spring', coil(g @ Vector((0, 0, L * .20)), g @ Vector((0, 0, L * .845)), .0315, .0050, 7.5), 'gloss')
sg = [P('L', X, Y, y) for X, Y, y in ((601, 479, .108), (625, 478.5, .116), (660, 478, .125), (697, 477.7, .130))]
mesh_object('Side stand', merged(tube(sg, .0092, 5, n=16), rbox((.030, .026, .016), .005, Matrix.Translation(sg[-1] + Vector((.004, 0, 0))), 2), rbox((.044, .026, .044), .008, Matrix.Translation(P('L', 598, 478, .102)), 3), bar(P('L', 598, 476, .100), P('L', 600, 456, .100), .034, .012, .004, (0, 1, 0))), 'black')
mesh_object('Stand spring', coil(P('L', 606, 474.5, .122), P('L', 650, 475, .130), .0052, .0014, 18), 'steel')
guard('Inner mudguard', (-AXLE_X, RR), RR + .0240, 15, 66, .0800, .030, None, 'matte')

# --- Heel plates and footrests ---
for sd, k in (('L', 1), ('R', -1)):
    hp_ = load_part('Heel plate ' + sd, ['alloy'], keep=1.6)
    studs('Heel plate bolts ' + sd, [(W_(k, 1674, 1537, .1720), .0070), (W_(k, 1651, 1463, .1610), .0065)], k, washer='alloy')
    hb = [(1560, 1412), (1640, 1436), (1690, 1480), (1712, 1545), (1716, 1620), (1698, 1660), (1660, 1650), (1652, 1590), (1640, 1540), (1600, 1470)]
    mesh_object('Footrest hanger ' + sd, slab(F.s('R', -.150, hb), .1500, .0140, k, .004), 'frame')
    mesh_object('Hanger spacers ' + sd, merged(rod(W_(k, 1660, 1470, .112), W_(k, 1660, 1470, .145), .0140, 20), rod(W_(k, 1690, 1560, .112), W_(k, 1690, 1560, .145), .0140, 20)), 'frame')
    studs('Hanger bolts ' + sd, [(W_(k, X, Y, .1530), .0095) for X, Y in ((1686, 1574), (1725 if 0 else 1704, 1602))], k)
    jr = Vector((-.1520, k * .1880, .3060))
    mesh_object('Rider peg joint ' + sd, merged(rbox((.034, .040, .034), .008, Matrix.Translation(jr), 3), bar(W_(k, 1690, 1630, .150), jr + Vector((0, -k * .010, 0)), .034, .020, .004, (0, 0, 1))), 'black')
    rp = Vector((-.1500, k * .2480, .3060))
    mesh_object('Rider peg ' + sd, merged(rbox((.040, .092, .018), .005, Matrix.Translation(rp), 3), *[rbox((.040, .0055, .010), .001, Matrix.Translation(rp + Vector((0, k * (-.038 + .0127 * i), .011)))) for i in range(7)], *[rbox((.0055, .088, .009), .001, Matrix.Translation(rp + Vector((dx, 0, .0105)))) for dx in (-.0172, .0172)]), 'matte')
    mesh_object('Rider peg feeler ' + sd, rod(rp + Vector((0, k * .030, -.022)), rp + Vector((0, k * .032, -.006)), .0050, 14), 'steel')
    # The pillion peg, folded up, on its hanger.
    q0, q1 = W_(k, 1492, 1432, .1930), W_(k, 1467, 1348, .2060)
    mesh_object('Pillion peg ' + sd, merged(bar(q0, q1, .024, .022, .006, (0, 1, 0)), *[bar(q0.lerp(q1, t) + Vector((-.012, 0, .002)), q0.lerp(q1, t) + Vector((.012, 0, -.004)), .005, .026, .001, (0, 1, 0)) for t in np.linspace(.15, .9, 7)]), 'matte')
    ph_ = [(1482, 1420), (1505, 1424), (1520, 1450), (1560, 1456), (1600, 1480), (1590, 1500), (1545, 1478), (1500, 1476), (1480, 1448)]
    mesh_object('Pillion hanger ' + sd, merged(slab(F.s('R', -.160, ph_), .1640, .012, k, .004), rbox((.032, .036, .026), .006, Matrix.Translation(W_(k, 1496, 1440, .1740)), 3)), 'black')
    studs('Pillion peg bolts ' + sd, [(W_(k, X, Y, .2150), .0070) for X, Y in ((1476, 1414),)], k)
mesh_object('Silencer mount', merged(rod(P('R', 1443, 1446, -.120), P('R', 1443, 1446, -.186), .0190, 32), bar(P('R', 1443, 1446, -.150), P('R', 1545, 1472, -.158), .030, .008, .003, (0, 1, 0))), 'black')
studs('Silencer mount bolt', [(P('R', 1443, 1446, -.1880), .0125)], -1, washer='rubber')

# --- Engine ---
load_part('Engine case', ['iron'], keep=1.4)
rc = load_part('Clutch cover', ['engine'], keep=1.8)
load_part('Sprocket cover', ['engine'], keep=1.6)
load_part('Sprocket cover insert', ['alloy'], keep=1.6)
lcov = load_part('Alternator cover', ['engine'], keep=1.8)
load_part('Sump guard', ['guard'], keep=1.6)
mk_ = soften(r2([(1945, 1507), (1995, 1521), (1960, 1557)], -.168), .0040)
lettering('Clutch badge', [[mk_]], -1, 'badge', rc, .0002, .0012, .006)
lettering('Clutch badge field', [[inset(mk_, .0022)]], -1, 'ink', rc, .0013, .0002, .006)
S2 = 50 / 299
lettering('Clutch badge flag', [[r2([(1945 + (a_ - 130) * S2 * .93 + (b_ - 560) * S2 * .02, 1507 + (b_ - 546) * S2 * 1.02 + (a_ - 130) * S2 * .10) for a_, b_ in p], -.168)] for p in FLAG], -1, 'badge', rc, .0016, .0004, .006)
bolt_y = {}
rtree = meets(rc)


def seated(tree, X, Y, v, k, r, extra=.0008):
    p = P(v, X, Y, k * .150)
    hit, _, _, _ = tree.ray_cast(Vector((p.x, k * .4, p.z)), Vector((0, -k, 0)))
    y = hit.y if hit else k * .140
    return Vector((p.x, y + k * extra, p.z)), r


studs('Clutch cover bolts', [seated(rtree, X, Y, 'R', -1, .0072) for X, Y in ((1911, 1363), (1857, 1378), (1857, 1425), (1954, 1412), (1922, 1435), (1988, 1446), (1867, 1461), (2049, 1467), (2085, 1518), (1870, 1541), (1893, 1602), (2042, 1586), (1991, 1628), (1935, 1642), (2101, 1485), (2124, 1538), (2100, 1600), (2043, 1638), (2057, 1443))], -1, washer='engine')
stree = meets(bpy.data.objects['Sprocket cover'])
studs('Sprocket cover bolts', [seated(stree, X, Y, 'R', -1, .0070) for X, Y in ((1806, 1403), (1826, 1586), (1775, 1602))], -1, washer='engine')
mesh_object('Oil filler', merged(lathe([(.0165, -.004), (.0165, .0040), (.0145, .0060), (0, .0060)], 34, axis_frame(P('R', 1980, 1424, -.1400), (0, -1, .25))), rbox((.006, .008, .020), .002, Matrix.Translation(P('R', 1980, 1421, -.1470)), 2)), 'engine')
mesh_object('Oil gauge', lathe([(.0165, -.004), (.0165, .0020), (.0140, .0034), (.0125, .0010), (0, .0010)], 36, axis_frame(P('R', 1862, 1586, -.1290), (0, -1, 0))), 'iron')
ltree = meets(lcov)
studs('Alternator cover bolts', [seated(ltree, X, Y, 'L', 1, .0066) for X, Y in ((495.5, 452), (497, 437), (511, 424), (525.5, 416), (542, 409), (559, 404.5), (577.5, 404.5), (591.5, 415), (598, 431), (595.5, 447), (590.5, 455), (578.5, 463.5), (570, 471), (540, 469), (535, 471.5), (509.5, 468))], 1, washer='engine')
c = Vector((F.AX, .1770, F.AZ))
f = axis_frame(c, (0, 1, 0))
mesh_object('Alternator ring', lathe([(.0320, -.002), (.0325, .0042), (.0350, .0052), (.0405, .0052), (.0430, .0036), (.0436, -.002)], 80, f), 'engine')
mesh_object('Alternator disc', lathe([(.0318, -.002), (.0318, .0022), (.0300, .0034), (0, .0040)], 80, f), 'chrome')
fr = side_frame(c + Vector((0, .0040, 0)), 1)
o = word('Alternator name', 'TRIUMPH', .0400, .0062, fr, 'ink', .0004, 1.02, 'bold', .010)
mesh_object('Alternator screws', merged(*[lathe(BOLT(.0042), 16, axis_frame(P('L', X, Y, .1835), (0, 1, 0))) for X, Y in ((518, 436), (523.5, 458))]), 'steel')
mesh_object('Alternator rim', lathe([(.0436, .0016), (.0441, .0026), (.0441, -.002)], 80, f), 'brass')
# Cylinder and head lean forward; this frame stands along the bore.
cf = Matrix.Translation(P('R', 2006, 1315, -.078) * 1) @ Matrix.Rotation(radians(15.2), 4, 'Y')
cf.translation.y = 0
sp_ = .0132


def laid(build):
    return lambda bm: (build(bm), bmesh.ops.transform(bm, matrix=cf, verts=bm.verts))


levels = [(sp_ * (1.5 - i)) for i in range(4)]
mesh_object('Cylinder fins', merged(*[laid(fin(-.0760, .0760, z_, .0780, .0044, .016)) for z_ in levels], laid(fin(.0400, .0780, sp_ * 2.5, .0760, .0044, .012))), 'iron', sharp=30)


def edges_only(hx0, hx1, z_, hy, t, c_):
    def build(bm):
        fin(hx0, hx1, z_, hy, t, c_)(bm)
        bm.normal_update()
        bmesh.ops.delete(bm, geom=[q for q in bm.faces if abs(q.normal.z) > .5 or abs(q.normal.x) > .92], context='FACES')
        bmesh.ops.transform(bm, matrix=cf, verts=bm.verts)
    return build


mesh_object('Cylinder fin edges', merged(*[edges_only(-.0766, .0766, z_, .0786, .0036, .016) for z_ in levels], edges_only(.0394, .0786, sp_ * 2.5, .0766, .0036, .012)), 'steel', sharp=30)
mesh_object('Cylinder', merged(laid(lambda bm: rbox((.138, .138, .062), .012, Matrix.Translation((0, 0, .002)), 3)(bm)), slab(F.s('R', -.070, [(1948, 1318), (2084, 1354), (2064, 1452), (2050, 1470), (1930, 1440), (1936, 1380)]), .0700, .140, 1, .010), *[bar(P('R', 1952 - i * 1.5, 1348 + i * 11, 0) + Vector((0, .0, 0)), P('R', 2060 - i * 1.5, 1376 + i * 11, 0), .146, .0040, .001, (.25, 0, 1)) for i in range(2)]), 'iron')
hc = [(1962, 1252), (1959, 1215), (1964, 1184), (1978, 1177), (2010, 1181), (2060, 1187), (2098, 1198), (2122, 1212), (2136, 1230), (2140, 1252), (2134, 1272), (2112, 1288), (2090, 1289), (2072, 1284), (2058, 1275), (2020, 1264), (1994, 1258), (1980, 1262)]
mesh_object('Head cover', merged(slab(F.s('R', -.066, hc), .0660, .132, 1, .012)), 'engine')
mesh_object('Cylinder head', slab(F.s('R', -.060, [(1948, 1240), (2130, 1284), (2112, 1318), (1936, 1276)]), .0640, .128, 1, .006), 'iron')
for sd, k in (('L', 1), ('R', -1)):
    rib = [(1970, 1206), (2000, 1192), (2020, 1194), (2036, 1206), (2062, 1218), (2080, 1220), (2092, 1212), (2110, 1218), (2126, 1236), (2130, 1254), (2092, 1246), (2052, 1244), (2030, 1240), (2012, 1250), (1996, 1252), (1968, 1240)]
    mesh_object('Head cover boss ' + sd, slab(F.s('R', -.068, rib), .0690, .012, k, .004), 'engine')
    mesh_object('Cam plugs ' + sd, merged(*[lathe([(.0125, -.010), (.0125, .0010), (.0112, .0022), (.0098, .0022), (.0092, .0006), (.0030, .0006), (.0026, -.0006), (0, -.0006)], 36, axis_frame(W_(k, X, Y, .0705 if Y < 1250 else .0690), (0, k, 0))) for X, Y in ((1979, 1238), (2104, 1272))]), 'iron')
    mesh_object('Cam boss ' + sd, merged(*[lathe([(.0165, -.012), (.0165, -.0005), (.0150, .0008), (0, .0008)], 36, axis_frame(W_(k, X, Y, .0690 if Y < 1250 else .0675), (0, k, 0))) for X, Y in ((1979, 1238), (2104, 1272))]), 'engine')
    tag = [(1964, 1371), (2050, 1392), (2046, 1399), (2035, 1402), (1984, 1390), (1976, 1384)]
    fr_ = F.s('R', -.0705, tag)
    mesh_object('Cylinder tag ' + sd, slab(fr_, .0725, .003, k, .0006), 'badge')
    mesh_object('Cylinder tag line ' + sd, slab(F.s('R', -.0705, [(1972, 1375), (2042, 1392), (2040, 1396), (1974, 1380)]), .0729, .001, k, 0), 'amber')
    q = W_(k, 2010, 1391, .0727)
    ang_ = atan2(-(1402 - 1390), 2035 - 1984) if 0 else -.235
    run = Vector((cos(ang_), 0, sin(ang_))) * (1 if k < 0 else -1)
    nn = Vector((0, k, 0))
    fr = Matrix((run, nn.cross(run), nn)).transposed().to_4x4()
    fr.translation = q + Vector((0, 0, -.0025))
    word('Cylinder tag name ' + sd, '400', .0180, .0052, fr, 'panel2', .0003, 1.0, 'italic', .01)
mesh_object('Inlet', merged(rod(P('R', 1965, 1255, 0), P('R', 1860, 1285, 0), .0290, 30), rbox((.070, .150, .060), .010, Matrix.Translation(P('R', 1880, 1272, 0)), 3), rod(P('R', 1885, 1320, -.050), P('R', 1885, 1320, .050), .0270, 30)), 'rubber')
mesh_object('Starter motor', merged(rod(P('R', 1905, 1395, -.030), P('R', 1905, 1395, .095), .0290, 34), rod(P('R', 1860, 1405, -.040), P('R', 1860, 1405, .060), .0200, 28), rbox((.090, .120, .040), .008, Matrix.Translation(P('R', 1840, 1425, 0)), 2)), 'iron')
mesh_object('Throttle linkage', merged(coil(P('R', 1824, 1390, -.080), P('R', 1846, 1390, -.080), .0100, .0014, 5), bar(P('R', 1790, 1375, -.085), P('R', 1830, 1382, -.085), .010, .004, .001), rod(P('R', 1850, 1340, -.080), P('R', 1846, 1405, -.070), .0060, 14)), 'steel')
mesh_object('Wiring', merged(tube([P('R', 1750, 1345, -.090), P('R', 1755, 1380, -.095), P('R', 1790, 1400, -.085), P('R', 1850, 1380, -.080), P('R', 1850, 1340, -.075)], .0050, 6, n=12), tube([P('R', 2090, 1430, -.060), P('R', 2120, 1400, -.070), P('R', 2145, 1360, -.070), P('R', 2150, 1310, -.060)], .0050, 6, n=12), tube([P('L', 494, 398, .070), P('L', 500, 412, .090), P('L', 520, 414, .100), P('L', 545, 403, .105), P('L', 570, 397, .105), P('L', 590, 397, .095)], .0055, 6, n=12)), 'rubber')
mesh_object('Water hoses', merged(tube([P('R', 2128, 1290, -.010), P('R', 2165, 1275, -.010), P('R', 2190, 1240, .010), P('R', 2230, 1215, .040), P('R', 2290, 1210, .070)], .0165, 6, n=20), tube([P('L', 462, 368, .066), P('L', 478, 385, .088), P('L', 490, 400, .092), P('L', 492, 415, .086), P('L', 478, 420, .074)], .0140, 6, n=20)), 'rubber')
mesh_object('Fluid pot', merged(rbox((.034, .034, .046), .006, Matrix.Translation(P('R', 1529, 1370, -.1330)), 3), rbox((.040, .040, .014), .004, Matrix.Translation(P('R', 1529, 1348, -.1330)), 2)), 'matte')
mesh_object('Fluid window', rbox((.026, .002, .026), .002, Matrix.Translation(P('R', 1529, 1372, -.1505)), 2), 'fluid')
mesh_object('Skid plate slots', merged(*[lathe([(.0055, -.002), (.0055, .0006), (0, .0006)], 18, axis_frame(P('L', X, Y, .0832), (0, 1, 0))) for X, Y in ((519.5, 494.5), (529, 495.5), (539.5, 495.5))], *[lathe([(.0055, -.002), (.0055, .0006), (0, .0006)], 18, axis_frame(W_(-1, X, Y, .0832, 'L'), (0, -1, 0))) for X, Y in ((519.5, 494.5), (529, 495.5), (539.5, 495.5))]), 'alloy')

# --- Radiator and horn ---
r1_, r0_ = Vector((.3520, .0200, .6900)), Vector((.2580, .0200, .3680))
rd = (r1_ - r0_).normalized()
rn = Vector((rd.z, 0, -rd.x))
rf = Matrix((Vector((0, 1, 0)), rn, rd)).transposed().to_4x4()
rf.translation = (r0_ + r1_) / 2 - rn * .012
RL = (r1_ - r0_).length
mesh_object('Radiator core', rbox((.176, .024, RL - .070), .001, rf), 'ink')
mesh_object('Radiator fins', merged(*[rbox((.176, .0262, .0012), 0, rf @ Matrix.Translation((0, 0, z_))) for z_ in np.linspace(-(RL - .075) / 2, (RL - .075) / 2, 60)], *[rbox((.0020, .0268, RL - .072), 0, rf @ Matrix.Translation((y_, 0, 0))) for y_ in np.linspace(-.084, .084, 18)]), 'iron')
mesh_object('Radiator tanks', merged(rbox((.206, .036, .040), .008, rf @ Matrix.Translation((0, 0, RL / 2 - .020)), 3), rbox((.206, .036, .040), .008, rf @ Matrix.Translation((0, 0, -RL / 2 + .020)), 3), *[rbox((.014, .036, RL - .04), .004, rf @ Matrix.Translation((s_ * .0960, 0, 0)), 2) for s_ in (1, -1)]), 'black')
mesh_object('Radiator cap', merged(rod(rf @ Vector((-.050, 0, RL / 2 - .004)), rf @ Vector((-.050, 0, RL / 2 + .012)), .0150, 24)), 'black')
mesh_object('Radiator fan', merged(rod(rf @ Vector((0, -.018, .02)), rf @ Vector((0, -.045, .02)), .0700, 40), rbox((.120, .020, .180), .010, rf @ Matrix.Translation((0, -.024, .02)), 2)), 'matte')
mesh_object('Radiator mounts', merged(bar(rf @ Vector((.080, 0, RL / 2 - .02)), W_(1, 2290, 1174, .056), .018, .006, .002), bar(rf @ Vector((-.070, 0, RL / 2 - .02)), W_(-1, 2290, 1174, .056), .018, .006, .002)), 'black')
hf = axis_frame(Vector((.3900, 0, .7180)), (1, 0, -.22))
mesh_object('Horn', merged(lathe([(0, -.040), (.018, -.038), (.026, -.022), (.042, -.016), (.0460, -.008), (.0460, .004), (.0430, .0080), (.0360, .0080), (.0340, .0040), (.020, .0040), (.018, .0075), (0, .0085)], 56, hf)), 'black')
mesh_object('Horn stay', bar((.352, 0, .722), (.318, 0, .775), .030, .005, .001), 'black')

# --- Exhaust ---
pp = [P('R', X, Y, y) for X, Y, y in ((2098, 1322, -.042), (2130, 1330, -.056), (2168, 1338, -.080), (2204, 1354, -.104), (2228, 1382, -.122), (2236, 1415, -.129), (2230, 1452, -.129), (2202, 1512, -.126), (2150, 1604, -.125), (2122, 1646, -.128), (2090, 1676, -.131), (2055, 1693, -.131), (2000, 1699, -.129), (1900, 1699, -.128), (1800, 1694, -.130), (1725, 1677, -.140), (1655, 1652, -.158), (1592, 1622, -.178), (1545, 1592, -.193), (1508, 1566, -.202))]
mesh_object('Exhaust pipe', tube(pp, .0205, 6, n=36), 'pipe')
pd_ = pp[2] - pp[0]
gf = axis_frame(pp[1], pd_)
mesh_object('Exhaust clamp', merged(lathe([(.0205, -.024), (.0400, -.022), (.0420, -.016), (.0420, .010), (.0390, .015), (.0215, .018), (.0205, -.024)], 48, gf), *[bar(gf @ Vector((.0410 * cos(a), .0410 * sin(a), -.018)), gf @ Vector((.0410 * cos(a), .0410 * sin(a), .012)), .0070, .0050, .0015, gf.to_3x3() @ Vector((cos(a), sin(a), 0))) for a in np.linspace(0, 2 * pi, 15)[:-1]]), 'alloy')
mesh_object('Exhaust studs', merged(*[rod(pp[0] + Vector((-.01, s_ * .030, s_ * .032)), pp[0] + Vector((.036, s_ * .030, s_ * .026)), .0065, 6) for s_ in (1, -1)]), 'steel')
sh = [P('R', X, Y, y) for X, Y, y in ((2072, 1692, -.1300), (2062, 1695, -.1290), (2030, 1699, -.1280), (1950, 1700, -.1270), (1880, 1700, -.1270), (1815, 1698, -.1290), (1798, 1696, -.1300))]
sm = smooth_path(sh, 6)
n = len(sm)
mesh_object('Pipe shield', sweep(sm, superellipse(1, 1, 2.8, 40), (0, 0, 1), scale=[(float(np.interp(min(i, n - 1 - i), [0, 3, 8], [.0230, .0275, .0290])), float(np.interp(min(i, n - 1 - i), [0, 3, 8], [.0230, .0305, .0325]))) for i in range(n)]), 'pipe')
shield_ = bpy.data.objects['Pipe shield']
lettering('Pipe shield slots', [[r2([(x_ + dx + 5.2 * cos(t + t0), y_ + 5.2 * sin(t + t0)) for x_, y_, t0 in ((x0 + 29, 1674, -2.35 + .1), (x0, 1702, .78 + .1)) for dx in (0,) for t in np.linspace(0, pi, 9)], -.156)] for x0 in (1880, 1919, 1958)], -1, 'ink', shield_, .0003, .0003, .005)
studs('Pipe shield bolts', [(P('R', X, Y, -.1575), .0080) for X, Y in ((1849, 1698), (2028, 1705))], -1, washer='pipe')
mesh_object('Collector', merged(rbox((.185, .120, .050), .018, Matrix.Translation((-.235, -.020, .2690)) @ Matrix.Rotation(-.06, 4, 'Y'), 4), rod((-.150, -.110, .2700), (-.150, .040, .2700), .0200, 24)), 'pipe')
can = load_part('Silencer', ['can', 'pipe'], keep=1.9)
load_part('Silencer shield', ['alloy', 'ink'], keep=1.6)
cd = Vector((F.CAN_D[0], 0, F.CAN_D[1]))
for i, (p_, q_) in enumerate((((1172.5, 1307.7), (1143.6, 1348)), ((1136.4, 1368.4), (1106, 1410.3)))):
    c = (P('R', *p_, -.2120) + P('R', *q_, -.2120)) / 2
    c.y = -.2120 - .0260 * .15
    f = axis_frame(c, -cd)
    mesh_object(f'Silencer outlet {i + 1}', lathe([(.0127, -.0112), (.0127, -.0040), (.0112, -.0040), (.0105, -.0112)], 40, f), 'black')
    mesh_object(f'Silencer outlet {i + 1} bore', lathe([(.0127, -.0112), (0, -.0112)], 32, f), 'ink')
ctree = meets(bpy.data.objects['Silencer shield'])
studs('Silencer shield bolts', [(Vector((P('R', X, Y, -.25).x, ctree.ray_cast(Vector((P('R', X, Y, -.25).x, -.5, P('R', X, Y, -.25).z)), Vector((0, 1, 0)))[0].y - .0010, P('R', X, Y, -.25).z)), .0062) for X, Y in ((1348, 1423), (1451, 1500))], -1, washer='alloy')
mesh_object('Silencer clamp', merged(lathe([(.0205, -.010), (.0245, -.009), (.0245, .009), (.0205, .010)], 40, axis_frame(P('R', 1534, 1585, -.1960), pp[-1] - pp[-2])), rbox((.026, .022, .030), .004, Matrix.Translation(P('R', 1532, 1668, -.150)), 2)), 'pipe')

# --- Brakes, chain and foot controls ---
rcal = lambda pts, face, depth, bev=.004: cut('L', T10_(pts), face, depth, 1, bev)
T10_ = lambda pts: [(10 * a, 10 * b) for a, b in pts]
mesh_object('Rear caliper', merged(rcal([(741, 433), (748, 427), (758, 426), (769, 431), (776, 440), (772, 449), (762, 446), (752, 444), (744, 441)], .1080, .0240, .003), rcal([(746, 436), (756, 430), (770, 436), (772, 448), (756, 446)], .0690, .010, .002), rbox((.050, .020, .016), .005, Matrix.Translation(P('L', 758, 428, .0980)), 3)), 'black')
mesh_object('Caliper carrier', rcal([(748, 442), (775, 447), (782, 460), (778, 476), (766, 480), (756, 472), (752, 458)], .1040, .008, .002), 'black')
mesh_object('Rear brake hose', tube([P('L', X, Y, y) for X, Y, y in ((744, 437, .112), (728, 432, .116), (712, 428, .118), (695, 422, .118), (680, 417, .118), (668, 412, .118))], .0045, 6, n=10), 'rubber')
mc_ = [P('R', 1590, 1520, -.1330), P('R', 1630, 1592, -.1330)]
mesh_object('Brake cylinder', merged(rod(mc_[0], mc_[1], .0090, 20), rod(P('R', 1560, 1470, -.1330), mc_[0], .0130, 22)), 'black')
pd = [P('R', X, Y, y) for X, Y, y in ((1674, 1604, -.1640), (1686, 1640, -.1700), (1705, 1662, -.1760), (1760, 1666, -.1860), (1820, 1667, -.1940), (1862, 1672, -.1990), (1885, 1673, -.2040))]
mesh_object('Brake pedal', merged(sweep(smooth_path(pd, 6), superellipse(.0050, .0085, 5, 16), (0, 0, 1)), tube([P('R', X, Y, -.2140) for X, Y in ((1868, 1672), (1856, 1632), (1862, 1625), (1882, 1629), (1894, 1642), (1900, 1674))], .0052, 5, n=12), rbox((.044, .042, .010), .003, Matrix.Translation(P('R', 1882, 1674, -.2140)), 2), *[rbox((.004, .042, .006), .001, Matrix.Translation(P('R', 1882, 1674, -.2140) + Vector((dx, 0, .007)))) for dx in (-.018, -.006, .006, .018)]), 'black')
mesh_object('Brake pivot', lathe([(.0225, -.014), (.0225, .0010), (.0200, .0030), (0, .0030)], 40, axis_frame(P('R', 1674, 1604, -.1660), (0, -1, 0))), 'black')
studs('Brake pivot bolt', [(P('R', 1674, 1604, -.1700), .0125)], -1)
gl = [P('L', X, Y, y) for X, Y, y in ((605, 467, .160), (600, 473, .172), (592, 479, .186), (580, 481, .196), (568, 481.5, .202))]
mesh_object('Gear lever', merged(tube(gl, .0062, 6, n=16), rod(P('L', 605, 467, .140), P('L', 605, 467, .168), .0120, 26), rod(P('L', 603, 456, .152), P('L', 592, 440, .150), .0050, 14)), 'black')
mesh_object('Gear pedal rubber', lathe([(.0075, 0), (.0115, .001)] + [(.0115 if i % 2 else .0098, .003 + i * .0032) for i in range(10)] + [(.0100, .038), (.0075, .040), (0, .040)], 24, axis_frame(gl[-1], (0, 1, .02))), 'rubber')
sx, sz = F.one('R', -CY, 1780, 1497)
chain_loop(sx, sz, .0420, -AXLE_X, RR, .1080, -CY)
cg = [(1040, 1452), (1062, 1444), (1150, 1440), (1290, 1424), (1420, 1398), (1440, 1404), (1430, 1428), (1300, 1470), (1180, 1484), (1110, 1488), (1060, 1470)]
mesh_object('Chain guard', merged(slab(F.s('R', -.116, cg), .1160, .003, -1, .001), slab(F.s('R', -.105, [(1040, 1450), (1062, 1441), (1150, 1437), (1290, 1421), (1420, 1395), (1424, 1399), (1291, 1425.5), (1150, 1441.5), (1064, 1445.5), (1042, 1454)]), .1160, .034, -1, .0008)), 'matte')


# Small fixings brought to the surface they sit on.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from settle import settle  # noqa: E402
bpy.context.view_layer.update()
settle('Oval cover holes', (0, 1, 0), .0007, only=['Oval cover'])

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
bpy.ops.wm.save_as_mainfile(filepath=str(out / 'scrambler.blend'))
bpy.ops.export_scene.gltf(filepath=str(out / 'scrambler.glb'), export_format='GLB', export_apply=True,
                          export_yup=True, export_cameras=False, export_lights=False)
print('saved', out)
