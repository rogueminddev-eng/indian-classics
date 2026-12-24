"""Assemble the Yezdi Adventure in BlenderCLI.

blender model/build.py PARTS_DIR OUT_DIR [decimate_ratio]

Loads the polygonised panels from mesh.py, adds the turned and boxed trim
(wire wheels, fork, exhaust, frame, chain and controls), sets the
steering and axle pivots, checks steering and wheel clearance, then saves
yezdi.blend and exports yezdi.glb.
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
car = bpy.data.collections.new('Yezdi Adventure')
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
    'paint': material('Adventure paint', (.020, .036, .105), .25, .34, .55),
    'second': material('Lower tank roof paint', (.80, .80, .79), 0, .34, .5),
    'stripe': material('Tank band red', (.30, .018, .024), 0, .34, .5),
    'cowl': material('Tank cowl black', (.020, .021, .022), .1, .46),
    'rim': material('Rim black', (.012, .012, .013), .35, .30, .35),
    'spoke': material('Spoke steel', (.70, .70, .71), 1, .24),
    'white': material('Lettering white', (.80, .80, .78), 0, .4),
    'ink': material('Dark lettering', (.012, .012, .014), 0, .45),
    'matte': material('Matt plastic', (.024, .025, .026), 0, .52),
    'guard': material('Guard plastic', (.020, .0205, .0215), 0, .48),
    'black': material('Satin black', (.016, .016, .018), .25, .40),
    'frame': material('Frame enamel', (.014, .014, .015), .2, .36, .3),
    'gloss': material('Gloss black', (.010, .010, .011), .2, .16, .6),
    'engine': material('Engine cover', (.030, .030, .031), .4, .48),
    'iron': material('Engine black', (.017, .017, .018), .3, .48),
    'seat': material('Seat cover', (.018, .018, .019), 0, .62),
    'stitch': material('Stitching', (.045, .045, .047), 0, .6),
    'panel': material('Dial face', (.008, .009, .011), 0, .10, .9),
    'screen': material('Dial window', (.020, .027, .015), 0, .22, .5),
    'neutral': material('Neutral light', (.10, .75, .30), 0, .3),
    'fuel': material('Fuel light', (.90, .42, .03), 0, .3),
    'chrome': material('Chrome', (.93, .93, .95), 1, .07),
    'mirror': material('Mirror glass', (.80, .83, .86), 1, .03),
    'alloy': material('Bright alloy', (.56, .56, .57), .92, .34),
    'fork': material('Fork black', (.018, .018, .019), .35, .38, .2),
    'pipe': material('Exhaust black', (.020, .020, .021), .6, .42),
    'can': material('Silencer black', (.024, .0245, .025), .5, .40),
    'mesh': material('Grille mesh', (.060, .060, .063), .5, .42),
    'disc': material('Brake disc', (.60, .59, .58), 1, .28),
    'steel': material('Bright steel', (.72, .72, .74), 1, .22),
    'fluid': material('Fluid pot', (.70, .70, .67), 0, .35, .3),
    'tyre': material('Tyre rubber', (.011, .011, .012), 0, .74),
    'rubber': material('Moulded rubber', (.016, .016, .017), 0, .6),
    'chain': material('Chain', (.050, .050, .052), .7, .40),
    'lens': material('Headlamp glass', (.92, .94, .96), 0, .03, 0, .20, 1),
    'shield': material('Wind screen', (.90, .92, .94), 0, .04, 0, .16, 1),
    'reflector': material('Reflector', (.42, .43, .45), 1, .24),
    'lampglass': material('Projector', (.78, .82, .85), .45, .10, .8, 1, 0, .05),
    'tail': material('Tail lamp', (.26, .010, .012), 0, .12, .6, 1, 0, .03),
    'amber': material('Fork reflector', (.42, .016, .014), 0, .20, 0, 1, 0, .04),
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
from mathutils.bvhtree import BVHTree as _B

P = V
W_ = lambda k, X, Y, y, v='R': sym(k, X, Y, y, v)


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
# The maker's capitals, drawn as slanted block letters one unit high.
LETTERS = {'Y': [[(0, 1), (.27, 1), (.42, .66), (.64, 1), (.95, 1), (.55, .40), (.52, 0), (.26, 0), (.28, .40)]],
           'E': [[(0, 0), (0, 1), (.82, 1), (.82, .78), (.26, .78), (.26, .61), (.76, .61), (.76, .40), (.26, .40), (.26, .22), (.84, .22), (.84, 0)]],
           'Z': [[(.02, 1), (.86, 1), (.86, .80), (.38, .22), (.88, .22), (.88, 0), (0, 0), (0, .19), (.49, .78), (.02, .78)]],
           'D': [[(0, 0), (0, 1), (.62, 1), (.84, .86), (.90, .62), (.90, .36), (.80, .12), (.58, 0)], [(.25, .21), (.52, .21), (.62, .32), (.64, .50), (.62, .68), (.52, .79), (.25, .79)]],
           'I': [[(0, 0), (0, 1), (.26, 1), (.26, 0)]]}


def maker(p0, p1, cap, slant=.22, gap=.09):
    """YEZDI between two (x, z) points of its foot line; returns shapes for lettering()."""
    adv, shapes = 0, []
    for ch in 'YEZDI':
        shapes.append((adv, LETTERS[ch]))
        adv += max(p[0] for p in LETTERS[ch][0]) + gap
    adv -= gap
    a, b = np.array(p0, float), np.array(p1, float)
    u = (b - a) / np.linalg.norm(b - a)
    n = np.array([-u[1], u[0]])
    n = n if n[1] > 0 else -n
    s = np.linalg.norm(b - a) / adv
    return [[[tuple(a + u * s * (o + q[0]) + (n * q[1] + u * slant * q[1]) * cap) for q in r] for r in L_] for o, L_ in shapes]


# --- Wheels: black rims, crossed wire spokes, 21 inch in front and 17 behind ---
def rim_section(b, w):
    """Aluminium rim whose spokes enter the edges, so that the bed stays airtight."""
    half = [(b - .0010, -w + .002), (b + .0080, -w), (b + .0105, -w + .0015), (b + .0100, -w + .004), (b + .0010, -w + .0055), (b - .0050, -w + .0060), (b - .0085, -w * .78), (b - .0090, -w * .50), (b - .0150, -w * .24), (b - .0160, 0)]
    out_ = half + [(r, -a) for r, a in half[-2::-1]]
    return out_ + [(b - .003, w * .7), (b - .009, w * .2), (b - .009, -w * .2), (b - .003, -w * .7), out_[0]]


def lugs(k, u):
    """One tyre side: a zigzag beside the middle blocks, a channel to the shoulder and a short sipe."""
    w = .22 if u else .04
    return [([(0, k * .38), (w * .6, k * .70), (w, k * 1.0)], .0019), ([(0, k * .38), (-.27, k * .27), (-.36, k * .14), (-.36, 0)], .0014), ([(0, k * .38), (.32, k * .36), (.73, k * .27)], .0009), ([(.50, k * .66), (.50 + w * .5, k * 1.0)], .0011), ([(.08, k * .66), (.50, k * .66)], .0010), ([(.52, k * .82), (1.04, k * .82)], .0010)]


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


axles = {}
for tag, x, parent, R, W, bead, lip, count, NT in (('F', AXLE_X, steer, RF, .0980, .2735, .0290, 36, 44), ('R', -AXLE_X, None, RR, .1410, .2265, .0460, 36, 40)):
    axle = axles[tag] = empty('Axle ' + tag, (x, 0, R), parent)
    frame = axis_frame(Vector((x, 0, R)), (0, 1, 0), (1, 0, 0))
    mesh_object('Tyre ' + tag, cut_tread(tyre_profile(R, W, bead + .003), frame, NT, lugs(1, tag == 'F') + lugs(-1, tag == 'F'), 1 if tag == 'F' else -1, .0055, 1320, .036), 'tyre', axle, sharp=42)
    thin('Tyre ' + tag, .42)
    mesh_object('Rim ' + tag, lathe(rim_section(bead, lip), 144, frame), 'rim', axle)
    # The axle frame's third direction points left.
    if tag == 'F':
        hub = [(.016, -.058), (.040, -.058), (.056, -.055), (.058, -.046), (.040, -.040), (.034, -.026), (.034, .020), (.060, .036), (.0800, .040), (.0820, .044), (.0820, .056), (.0780, .060), (.050, .062), (.046, .063), (.016, .064)]
        flange, ry = (.050, .075), (.052, .042)
    else:
        hub = [(.018, -.082), (.046, -.082), (.056, -.074), (.060, -.058), (.044, -.046), (.042, .030), (.070, .044), (.088, .050), (.090, .084), (.066, .092), (.018, .094)]
        flange, ry = (.056, .080), (.060, .050)
    mesh_object('Hub ' + tag, lathe(hub, 72, frame), 'matte', axle)
    if tag == 'F':
        mesh_object('Hub bolts F', merged(*[lathe([(.0058, .0585), (.0058, .0620), (.0040, .0630), (0, .0630)], 16, frame @ Matrix.Translation((.0700 * cos(a), .0700 * sin(a), 0))) for a in np.linspace(0, 2 * pi, 8, endpoint=False)]), 'steel', axle)
    spokes, nipples, seats_ = [], [], []
    for k in range(count):
        side = 1 if k % 2 else -1
        lean_ = 1 if (k // 2) % 2 else -1
        a1 = 2 * pi * (k + (.20 * lean_)) / count
        a0 = a1 - lean_ * radians(52 if tag == 'F' else 50)
        fl, sy = flange[side > 0], ry[side > 0]
        p0 = frame @ Vector((fl * cos(a0), fl * sin(a0), side * sy))
        p1 = frame @ Vector(((bead - .0085) * cos(a1), (bead - .0085) * sin(a1), side * lip * .62))
        d_ = (p1 - p0).normalized()
        spokes.append(rod(p0, p1, .0018, 6))
        nipples.append(rod(p1 - d_ * .019, p1 + d_ * .001, .0033, 6))
        seats_.append(lathe([(0, -.004), (.0055, -.003), (.0078, .003), (0, .003)], 12, axis_frame(p1 + d_ * .002, d_)))
    mesh_object('Spokes ' + tag, merged(*spokes), 'spoke', axle)
    mesh_object('Spoke seats ' + tag, merged(*seats_), 'rim', axle)
    mesh_object('Spoke nipples ' + tag, merged(*nipples), 'spoke', axle)
    e = Vector((sin(radians(8)), cos(radians(8)), 0))
    q = frame @ (e * (bead - .034))
    mesh_object('Valve ' + tag, merged(rod(frame @ (e * (bead - .014)), q, .0045), rod(q, q + Vector((0, -.022, 0)), .0042)), 'black', axle)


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
    # The black carrier reaches out to the disc in broad scalloped lobes.
    edge_ = []
    for t in np.linspace(0, 2 * pi, 360, endpoint=False):
        q = ((t / (2 * pi) * arms - .80 + .5) % 1 - .5) * 2
        edge_.append((t + .10 * max(0, 1 - abs(q)), bolt + .004 + (inner + .0030 - bolt - .004) * (1 - min(1, max(0, (abs(q) - .50) / .22)) ** 1.5)))
    lobes = [[(r * cos(t), r * sin(t)) for t, r in edge_], ringed(reach, 90)]
    pins = []
    for i in range(arms):
        a = 2 * pi * (i + .80) / arms
        for da, r, q in ((-.24, bolt + .010, .0062), (.02, bolt + .013, .0052), (.28, bolt + .010, .0062)):
            lobes.append([(r * cos(a + da + .06) + q * cos(t), r * sin(a + da + .06) + q * sin(t)) for t in np.linspace(0, 2 * pi, 16, endpoint=False)])
        for da in (-.16, .20):
            c_ = ff @ Vector(((inner - .0050) * cos(a + da), (inner - .0050) * sin(a + da), .0030))
            pins.append(lathe([(.0052, -.002), (.0052, .0010), (.0040, .0020), (0, .0020)], 18, axis_frame(c_, (0, -1, 0))))
    flat_shape(name + ' star', lobes, ff, -.0005, .0070, 'matte', parent)
    tabs = []
    for i in range(arms):
        a = 2 * pi * (i + .3) / arms
        d = lambda r, z=0., b=0.: f @ Vector((r * cos(a + b), r * sin(a + b), z))
        tabs.append(lathe([(0, .001), (.0120, .001), (.0120, .0062), (0, .0062)], 24, axis_frame(d(bolt), (0, -1, 0))))
        tabs.append(bar(d(ring[1] - .002, .0055), d(bolt, .0050), .018, .0020, .0005, (0, 1, 0)))
        tabs.append(lathe([(.0070, .006), (.0070, .0088), (.0054, .0100), (.0030, .0100), (.0028, .0070), (0, .0070)], 20, axis_frame(d(bolt), (0, -1, 0))))
    mesh_object(name + ' tabs', merged(*tabs), 'disc', parent)
    r0_, r1_ = ring
    mesh_object(name + ' speed ring', merged(lathe([(r0_, .0045), (r0_ + .0025, .0045), (r0_ + .0025, .0065), (r0_, .0065), (r0_, .0045)], 90, f), lathe([(r1_ - .0025, .0045), (r1_, .0045), (r1_, .0065), (r1_ - .0025, .0065), (r1_ - .0025, .0045)], 90, f), *[bar(f @ Vector((r0_ * cos(a), r0_ * sin(a), .0055)), f @ Vector((r1_ * cos(a), r1_ * sin(a), .0055)), .0036, .0014, 0, (0, 1, 0)) for a in np.linspace(0, 2 * pi, 50, endpoint=False)]), 'disc', parent)


brake_disc('Front disc', AXLE_X, RF, -.0570, .1600, .1185, 96, axles['F'], (.0610, .0735), .0885, 5, .050)
brake_disc('Rear disc', -AXLE_X, RR, -.0880, .1200, .0860, 72, axles['R'], (.0480, .0600), .0700, 5, .044)
CY = .1080
hub_ = axis_frame(Vector((-AXLE_X, 0, RR)), (0, 1, 0), (1, 0, 0))
N_T = 45 * 4
teeth = [((.1165 if i % 4 in (0, 1) else .1100), 2 * pi * i / N_T) for i in range(N_T)]


def toothed(bm):
    """Rear sprocket's toothed ring."""
    rows = [[bm.verts.new(hub_ @ Vector((r * cos(t), r * sin(t), z))) for r, t in ring] for ring, z in ((teeth, CY + .003), ([(.0880, t) for _, t in teeth], CY + .003), ([(.0880, t) for _, t in teeth], CY - .003), (teeth, CY - .003))]
    for a in range(4):
        for i in range(N_T):
            j = (i + 1) % N_T
            bm.faces.new((rows[a][i], rows[a][j], rows[(a + 1) % 4][j], rows[(a + 1) % 4][i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)


arms_ = [lathe([(.036, CY - .003), (.062, CY - .003), (.062, CY + .003), (.036, CY + .003), (.036, CY - .003)], 60, hub_)]
for i in range(5):
    for s_ in (-1, 1):
        a = 2 * pi * i / 5 + s_ * .13
        arms_.append(bar(hub_ @ Vector((.058 * cos(a), .058 * sin(a), CY)), hub_ @ Vector((.0910 * cos(a), .0910 * sin(a), CY)), .0300, .0058, .0004, (0, 1, 0)))
mesh_object('Rear sprocket', merged(toothed, *arms_), 'matte', axles['R'], sharp=30)
mesh_object('Sprocket hub', lathe([(.018, .088), (.072, .088), (.080, .094), (.078, .102), (.060, .1045), (.044, .1045), (.040, .1130), (.018, .114)], 60, hub_), 'black', axles['R'])
mesh_object('Sprocket bolts', merged(*[lathe([(.0085, CY + .002), (.0085, CY + .007), (.0065, CY + .009), (0, CY + .009)], 6, hub_ @ Matrix.Translation((.0640 * cos(a), .0640 * sin(a), 0))) for a in np.linspace(0, 2 * pi, 5, endpoint=False)]), 'steel', axles['R'])
# --- Front end: everything here turns with the bars ---
lean = sqrt(1 + RAKE ** 2)
FY = F.FY
axis_ = Vector((-RAKE, 0, 1)).normalized()
leg = lambda k, z, off=0: Vector((fork_x(z) + off, k * FY, z))
zt = lambda X, Y: P('R', X, Y, -FY).z
z_cap, z_t1, z_t0 = 1.052, 1.046, 1.020
z_l1, z_l0 = zt(566, 206.5), zt(570, 218)
z_g0, z_foot = zt(590, 260), .2640
h = lambda z: (z - RF) * lean
mir = lambda k: (lambda v: Vector((v[0], k * v[1], v[2])))
for sd, k in (('L', 1), ('R', -1)):
    f = axis_frame(leg(k, RF), (-RAKE, 0, 1))
    mesh_object('Fork tube ' + sd, lathe([(0, h(z_g0) - .05), (.0205, h(z_g0) - .05), (.0205, h(z_l0) + .004), (.0250, h(z_l0) + .006), (.0250, h(z_cap) - .003), (.0235, h(z_cap)), (0, h(z_cap))], 48, f), 'fork', steer)
    mesh_object('Fork cap ' + sd, lathe([(.0150, h(z_cap) - .002), (.0150, h(z_cap) + .003), (.0120, h(z_cap) + .005), (.0110, h(z_cap) + .002), (0, h(z_cap) + .002)], 6, f), 'steel', steer)
    # Ten rubber folds, a little wider at the foot.
    lo, hi, n_ = h(z_g0) - .004, h(z_l0) + .002, 11
    fold = [(.0225, lo - .004), (.0300, lo - .003), (.0300, lo + .004)]
    for i in range(n_):
        t0, t1 = lo + .006 + (hi - lo - .010) * i / n_, lo + .006 + (hi - lo - .010) * (i + .5) / n_
        w = 1 - .10 * i / n_
        fold += [(.0275 * w, t0), (.0350 * w, t1 - .0018), (.0356 * w, t1), (.0350 * w, t1 + .0018)]
    fold += [(.0262, hi - .003), (.0275, hi), (.0225, hi + .002)]
    mesh_object('Fork gaiter ' + sd, lathe(fold, 56, f), 'rubber', steer, sharp=60)
    # Slider with a thicker foot that carries the axle in front of it.
    mesh_object('Fork slider ' + sd, lathe([(0, h(z_foot)), (.0190, h(z_foot)), (.0230, h(z_foot) + .004), (.0245, h(z_foot) + .020), (.0290, h(z_foot) + .034), (.0305, h(z_foot) + .060), (.0305, h(RF) + .040), (.0292, h(RF) + .060), (.0288, h(z_g0) - .050), (.0300, h(z_g0) - .046), (.0318, h(z_g0) - .040), (.0318, h(z_g0) - .008), (.0300, h(z_g0) - .002), (.0210, h(z_g0))], 60, f), 'fork', steer)
    mesh_object('Slider clamp ' + sd, merged(rbox((.024, .020, .020), .006, Matrix.Translation(leg(k, z_g0 - .026) + Vector((.036, -k * .004, .010))), 3), rbox((.022, .018, .018), .006, Matrix.Translation(leg(k, z_g0 - .030) + Vector((-.034, -k * .004, -.006))), 3)), 'fork', steer)
    studs('Slider clamp bolts ' + sd, [(leg(k, z_g0 - .026) + Vector((.040, k * .0060, .010)), .0060), (leg(k, z_g0 - .030) + Vector((-.036, k * .0050, -.006)), .0055)], k, 'black', steer)
    ax_ = axis_frame(Vector((AXLE_X, k * .1200, RF)), (0, k, 0))
    boss = [(622, 322), (631, 326.6), (640.6, 331), (645.6, 336), (645.8, 343), (641.6, 348.4), (640, 355), (633, 358), (625, 350)]
    mesh_object('Axle lug ' + sd, slab(soften(F.s('R', -FY, boss), .008), .1190, .0400, k, .009), 'fork', steer)
    if k < 0:
        mesh_object('Axle nut R', merged(lathe([(.0165, -.002), (.0165, .0030), (0, .0030)], 34, ax_), lathe([(.0140, .002), (.0140, .0110), (.0120, .0130), (0, .0130)], 6, ax_), lathe([(.0070, .012), (.0070, .0200), (.0055, .0215), (0, .0215)], 24, ax_)), 'steel', steer)
    else:
        mesh_object('Axle end L', merged(lathe([(.0130, -.002), (.0130, .0040), (.0110, .0055), (.0070, .0055), (.0065, -.001), (0, -.001)], 34, ax_)), 'steel', steer)
    g = [axis_frame(leg(k, z), (-RAKE, 0, 1)) for z in ((z_l0 + z_l1) / 2, (z_t0 + z_t1) / 2)]
    hl = (z_l1 - z_l0) / 2 * lean
    mesh_object('Lower yoke clamp ' + sd, merged(lathe([(.0245, -hl), (.0335, -hl), (.0360, -hl + .004), (.0360, hl - .004), (.0335, hl), (.0245, hl)], 48, g[0]), rbox((.030, .034, hl * 1.8), .007, Matrix.Translation(leg(k, (z_l0 + z_l1) / 2, .034) + Vector((0, -k * .012, -.004))) @ Matrix.Rotation(-atan(RAKE), 4, 'Y'), 3)), 'black', steer)
    studs('Lower yoke bolts ' + sd, [(leg(k, z_, .036) + Vector((0, k * .0055, 0)), .0070) for z_ in (z_l0 + .012, z_l1 - .012)], k, 'black', steer)
    # Bar clamps stand over the fork tubes.
    ro = [(532.5, 158.6), (546, 153.6), (553, 156), (560, 160.5), (556, 168.5), (551, 171), (539, 171)]
    mesh_object('Bar clamp ' + sd, slab(soften(F.s('R', -.12, ro), .006), .1330, .0480, k, .006), 'black', steer)
    studs('Bar clamp bolts ' + sd, [(W_(k, X, Y, .1330), .0068) for X, Y in ((549.6, 157.6), (552.4, 161.6))], k, 'black', steer)
    q0, q1 = W_(k, 548, 155, .1100), W_(k, 556.5, 144.6, .1100)
    mesh_object('Bar cap ' + sd, merged(bar(q0, q1 - (q1 - q0) * .1, .036, .034, .008, (0, 1, 0)), rod(q1 - (q1 - q0) * .15, q1 + (q1 - q0) * .05, .0085, 20)), 'black', steer)
    # Lamp brackets with a sunken triangle.
    br_ = [(546, 168), (560, 169.6), (575, 171), (583, 173.4), (586.6, 178), (584.6, 184), (578, 188.6), (567, 193), (562, 198), (556, 198), (551, 184)]
    tri_ = [(552.4, 174.4), (568, 176.4), (573, 178), (572.4, 180.6), (560, 185.4), (554.6, 187)]
    mesh_object('Lamp bracket ' + sd, slab(soften(F.s('R', -.130, br_), .008), .1340, .0100, k, .003), 'black', steer)
    ob = skin('Lamp bracket rim ' + sd, [soften(F.s('R', -.134, br_), .008), soften(F.s('R', -.134, [(551, 171.6), (560, 172.8), (572, 174.6), (577.4, 177), (576.6, 182), (572, 185), (560, 189.6), (554.6, 191)]), .005)], lambda x, z: .1372, .0040, k, 'black', parent=steer)
    skin('Lamp bracket inset ' + sd, [soften(F.s('R', -.134, tri_), .004)], lambda x, z: .1346, .0010, k, 'ink', parent=steer)
    skin('Lamp bracket plate ' + sd, [soften(F.s('R', -.134, [(554, 176), (567.6, 177.6), (570.4, 178.8), (570, 180), (560, 184), (556.4, 185)]), .003)], lambda x, z: .1352, .0010, k, 'black', parent=steer)
    studs('Lamp bracket bolt ' + sd, [(W_(k, 581.6, 178.2, .1385), .0090)], k, 'black', steer)
    # Vertical fins of the bracket stand beside the tubes.
    mesh_object('Bracket web ' + sd, slab(F.s('R', -.12, [(546, 166), (554, 170), (566, 200), (561, 204), (555, 196)]), .1240, .0060, k, .002), 'black', steer)
    # Round indicators.
    c_ = mir(k)((.4680, .1690, .8850))
    f = axis_frame(c_, (1, 0, 0))
    mesh_object('Front indicator ' + sd, lathe([(0, -.0420), (.0165, -.0420), (.0185, -.0400), (.0192, -.022), (.0200, -.020), (.0192, -.018), (.0192, -.016), (.0200, -.014), (.0192, -.012), (.0205, -.008), (.0205, 0), (.0190, 0)], 40, f), 'matte', steer)
    mesh_object('Front indicator lens ' + sd, lathe([(.0196, -.002), (.0196, .0035), (.0170, .0062), (0, .0075)], 40, f), 'clear', steer)
    mesh_object('Front indicator stem ' + sd, merged(rod(c_ + Vector((-.012, -k * .015, 0)), Vector((c_.x - .012, k * .118, c_.z)), .0062, 20), rod(Vector((c_.x - .012, k * .128, c_.z)), Vector((c_.x - .012, k * .110, c_.z)), .0100, 24)), 'black', steer)
    # Long fork reflectors.
    q0, q1 = P('R', 610.6, 303.4, -.1310), P('R', 618.2, 320.6, -.1310)
    down = (q1 - q0).normalized()
    out_y = Vector((0, k, 0))
    mt = Matrix((out_y, down.cross(out_y), down)).transposed().to_4x4()
    mc_ = (q0 + q1) / 2
    L_ = (q1 - q0).length + .016
    pl = Matrix((down.cross(out_y), down, out_y)).transposed().to_4x4()
    for nm, w_, l_, y_, d_, m_ in (('Reflector seat ', .0270, L_ + .010, .1265, .012, 'black'), ('Fork reflector ', .0185, L_ + .0015, .1285, .006, 'amber')):
        pl.translation = Vector((mc_.x, k * (y_ + .004), mc_.z))
        mesh_object(nm + sd, plate_of(stadium(w_, l_), d_, pl, .0015), m_, steer)
mesh_object('Front spindle', rod((AXLE_X, -.120, RF), (AXLE_X, .120, RF), .0085), 'steel', steer)
mesh_object('Wheel spacers', merged(rod((AXLE_X, .0650, RF), (AXLE_X, .082, RF), .0170, 28), rod((AXLE_X, -.0590, RF), (AXLE_X, -.082, RF), .0170, 28)), 'matte', steer)
tilt = Matrix.Rotation(-atan(RAKE), 4, 'Y')
ztop, zlow = (z_t0 + z_t1) / 2, (z_l0 + z_l1) / 2
top, low = Vector((fork_x(ztop), 0, ztop)), Vector((fork_x(zlow), 0, zlow))
mesh_object('Top yoke', merged(rbox((.074, .235, .030), .012, Matrix.Translation(top + Vector((-.020, 0, 0))) @ tilt, 4)), 'black', steer)
mesh_object('Lower yoke', merged(rbox((.046, .190, .046), .010, Matrix.Translation(low + Vector((-.006, 0, 0))) @ tilt, 4), rbox((.080, .084, .040), .012, Matrix.Translation(low + Vector((-.036, 0, -.006))) @ tilt, 4)), 'black', steer)
mesh_object('Steering stem', rod(low + Vector((-.052, 0, -.020)), top + Vector((-.052, 0, .010)), .0150), 'black', steer)
mesh_object('Yoke posts', merged(rod((fork_x(.95) + .030, -.045, .905), (fork_x(1.0) + .040, -.045, 1.02), .008), rod((fork_x(.95) + .030, .045, .905), (fork_x(1.0) + .040, .045, 1.02), .008), rbox((.030, .200, .040), .008, Matrix.Translation(low + Vector((-.012, 0, .052))) @ tilt, 3)), 'black', steer)
# Front brake, on the right leg.
cal = lambda pts, face, depth, bev=.004: slab(soften(F.s('R', -.085, pts), .006), face, depth, -1, bev)
mesh_object('Front caliper', merged(cal([(592, 326), (598, 323.6), (604, 326.4), (607.6, 331), (607, 340), (603, 346.6), (597, 350.4), (591.6, 347), (590.4, 336)], .1060, .0360, .006), *[lathe([(.0125, -.004), (.0125, .0030), (.0110, .0042), (.0050, .0042), (.0045, .0030), (0, .0030)], 26, axis_frame(P('R', X, Y, -.1060), (0, -1, 0))) for X, Y in ((602.6, 330.6), (601.4, 341.6))], *[lathe(BOLT(.0060), 16, axis_frame(P('R', X, Y, -.1060), (0, -1, 0))) for X, Y in ((594.2, 329), (592.8, 346), (598.6, 348))], cal([(592, 326), (606, 329), (606, 342), (598, 350), (591, 346)], .0515, .0060)), 'black', steer)
mesh_object('Caliper bracket', merged(cal([(598, 313), (604, 307.6), (612, 310), (616, 322), (614, 334), (606, 334), (598, 324)], .0960, .012), cal([(604, 344), (612, 336), (624, 340), (628, 350), (620, 356), (608, 352)], .0960, .012)), 'black', steer)
studs('Caliper bolts', [(P('R', X, Y, -.1000), .0085) for X, Y in ((609, 325), (612.8, 338.8))], -1, 'steel', steer)
q0, q1 = P('R', 594.4, 331.6, -.1066), P('R', 597.0, 345.0, -.1066)
d_ = (q1 - q0).normalized()
fr = Matrix((d_, Vector((0, -1, 0)).cross(d_), Vector((0, -1, 0)))).transposed().to_4x4()
fr.translation = (q0 + q1) / 2
word('Caliper name', 'BYBRE', .0440, .0085, fr, 'engine', .0010, 1.0).parent = steer
bpy.data.objects['Caliper name'].matrix_parent_inverse = steer.matrix_world.inverted()
hose = [P('R', X, Y, y) for X, Y, y in ((560, 220, -.110), (566.6, 231, -.118), (569.8, 243, -.122), (566, 254, -.124), (560.6, 268, -.124), (560, 282, -.120), (565.6, 294.6, -.116), (577, 304, -.110), (585.6, 314.6, -.106), (590.6, 324, -.104), (593.6, 330, -.102))]
mesh_object('Front brake hose', tube([Vector((.420, -.085, .960)), Vector((.425, -.100, .880))] + hose, .0032, 6, n=10), 'rubber', steer)
mesh_object('Sensor wire', tube([P('R', X, Y, y) for X, Y, y in ((592, 262, -.070), (604, 290, -.070), (616, 304, -.076), (622, 306, -.076), (630, 316, -.0760), (632, 324, -.0760))], .0028, 6, n=8), 'rubber', steer)
yl = lambda X, Y: tuple(float(q) for q in F.at('F', X, Y, x=.470)[1:])
bl = soften([yl(X, Y) for X, Y in ((423, 224), (465.6, 224), (461.4, 237.4), (427, 237.4))], .004)
bf = Matrix((Vector((0, 1, 0)), Vector((-.80, 0, .60)), Vector((.60, 0, .80)))).transposed().to_4x4()
bf.translation = Vector((.4600, 0, .7950))
mesh_object('Beak lower panel', plate_of([(a, (b - .7950) / .60) for a, b in bl], .0060, bf, .002), 'second', steer)
load_part('Front mudguard', ['guard'], steer, keep=1.3)
mesh_object('Mudguard bridge', merged(*[slab(soften(F.s('R', -.066, [(588, 254), (598, 252), (606, 256), (603, 268), (596, 274), (588, 268)]), .006), .0800, .0220, k, .004) for k in (1, -1)]), 'black', steer)

# --- Handlebar and controls ---
bars = [(.3880, 0, 1.0920), (.3880, .060, 1.0920), (.3870, .105, 1.0930), (.3720, .128, 1.0980), (.3250, .150, 1.1180), (.2930, .178, 1.1340), (.2650, .215, 1.1420), (.2250, .278, 1.1465), (.1480, .4000, 1.1480)]
half = smooth_path(bars, 6)
full = [Vector((p.x, -p.y, p.z)) for p in half[:0:-1]] + half
mesh_object('Handlebar', sweep(full, superellipse(.0111, .0111, 2, 20), (0, 0, 1)), 'black', steer)


def mirror_shell(sd, k):
    """Angular mirror: glass, a square-edged shell and a creased back that leads into the neck."""
    out_ = [(.4180, 1.3410), (.3920, 1.3650), (.3600, 1.3600), (.3050, 1.3430), (.2560, 1.3080), (.2320, 1.2780), (.2360, 1.2660), (.2640, 1.2740), (.2900, 1.2790), (.3270, 1.2630), (.3450, 1.2680), (.3970, 1.2860)]
    out_ = soften(out_, .009, 4)
    c = np.array([.330, 1.312])
    rim = np.array(out_)
    levels = [(.0, .0, .955, 0), (.0025, 0, .985, 0), (.0060, 0, 1.0, 0), (.0260, 0, 1.0, 0), (.0290, 0, .985, 0), (.0500, .0, .80, 1), (.0565, 0, .62, 1), (.0575, 0, .30, 1)]
    x0 = lambda y: .1350 + (.418 - y) * .14
    rows = []
    for d, _, s, bk in levels:
        # The back is highest towards the neck.
        cc = c + (np.array([-.035, -.006]) * (1 - s) if bk else 0)
        q = cc + (rim - cc) * s
        rows.append([Vector((x0(y) + d * (1 if d < .03 else 1 - .55 * max(0, (y - .34) / .078)), k * y, z)) for y, z in q])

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
        q = c + (rim - c) * .94
        bm.faces.new([bm.verts.new((x0(y) - .0006, k * y, z)) for y, z in q])
        bmesh.ops.triangulate(bm, faces=bm.faces)
        bm.normal_update()
        for g_ in bm.faces:
            if g_.normal.x > 0:
                g_.normal_flip()
    mesh_object('Mirror glass ' + sd, glass, 'mirror', steer)
    return x0


for sd, k in (('L', 1), ('R', -1)):
    m = mir(k)
    g0, g1 = m((.2180, .2880, 1.1468)), m((.1620, .3780, 1.1478))
    d_ = (g1 - g0).normalized()
    prof = [(.0112, 0), (.0200, .001), (.0205, .004), (.0185, .012), (.0168, .020), (.0160, .040), (.0160, (g1 - g0).length - .012), (.0168, (g1 - g0).length - .002), (.0112, (g1 - g0).length)]
    mesh_object('Grip ' + sd, lathe(prof, 40, axis_frame(g0, d_)), 'rubber', steer)
    mesh_object('Grip ribs ' + sd, merged(*[lathe([(.0158, a), (.0167, a + .0008), (.0167, a + .0016), (.0158, a + .0024)], 32, axis_frame(g0, d_)) for a in np.arange(.040, .092, .0040)]), 'rubber', steer)
    mesh_object('Bar end ' + sd, lathe([(.0112, .001), (.0165, .002), (.0176, .004), (.0176, .0470), (.0160, .0500), (.0062, .0500), (.0058, .0460), (0, .0460)], 40, axis_frame(g1, d_)), 'black', steer)
    sw = m((.2380, .2620, 1.1440))
    gf = axis_frame(sw, d_)
    side_ = Matrix((d_, Vector((0, 0, 1)).cross(d_), Vector((0, 0, 1)))).transposed().to_4x4()
    side_.translation = sw
    mesh_object('Switch block ' + sd, merged(rbox((.046, .046, .046), .014, side_ @ Matrix.Translation((0, 0, .003)), 4), rbox((.050, .046, .026), .007, side_ @ Matrix.Translation((0, 0, -.030)), 3), lathe([(.0215, .020), (.0230, .026), (.0205, .032), (.0112, .034)], 32, gf)), 'matte', steer)
    if k > 0:
        mesh_object('Switch buttons L', merged(*[rbox((.0110, .006, .0090), .0018, side_ @ Matrix.Translation((a, .0235 * 1, b))) for a, b in ((-.006, .012), (.008, .012), (.001, -.001))]), 'mesh', steer)
        mesh_object('Horn button', rbox((.0150, .008, .0110), .0025, side_ @ Matrix.Translation((0, .0240, -.0300)), 2), 'mesh', steer)
    else:
        mesh_object('Switch buttons R', merged(rbox((.0120, .0110, .0060), .0018, side_ @ Matrix.Translation((.004, 0, .0265))), rbox((.0120, .006, .0100), .0018, side_ @ Matrix.Translation((0, -.0235, .002)))), 'red', steer)
    lv = [m(v) for v in ((.2850, .2050, 1.1310), (.2990, .2250, 1.1280), (.3080, .2550, 1.1255), (.3060, .2950, 1.1245), (.2920, .3400, 1.1235), (.2750, .3800, 1.1195), (.2660, .3960, 1.1170))]
    sm = smooth_path(lv, 6)
    mesh_object('Lever ' + sd, sweep(sm, superellipse(1, 1, 2.6, 14), (0, 0, 1), scale=[(.0088 - .0044 * min(1, i_ / len(sm) * 1.5), .0066 - .0020 * i_ / len(sm)) for i_ in range(len(sm))]), 'black', steer)
    mesh_object('Lever ball ' + sd, lathe([(0, -.0088), (.0060, -.0065), (.0088, 0), (.0060, .0065), (0, .0088)], 20, axis_frame(lv[-1] + Vector((-.001, k * .003, 0)), (0, 1, 0))), 'black', steer)
    pv = m((.2820, .2060, 1.1310))
    mesh_object('Lever perch ' + sd, merged(rbox((.038, .046, .026), .007, Matrix.Translation(pv), 3), rod(m((.2820, .1920, 1.1390)), m((.2620, .2200, 1.1425)), .0175, 28)), 'black', steer)
    st = [m(v) for v in ((.2300, .1900, 1.1460), (.2240, .1860, 1.1900), (.2160, .1830, 1.2300), (.2100, .1870, 1.2500), (.2060, .2040, 1.2620), (.2030, .2280, 1.2720), (.2020, .2460, 1.2800))]
    mesh_object('Mirror stalk ' + sd, tube(st, .0052, 6, n=16), 'black', steer)
    mesh_object('Mirror foot ' + sd, merged(lathe([(0, -.020), (.0115, -.018), (.0115, .004), (.0100, .008), (.0100, .040), (.0080, .052), (0, .052)], 24, axis_frame(m((.2290, .1892, 1.1520)), Vector((-.13, -k * .08, 1)))), bar(m((.2300, .1900, 1.1420)), m((.2700, .2020, 1.1380)), .026, .018, .005)), 'black', steer)
    nk = [m((.2040, .2180, 1.2680)), m((.2010, .2500, 1.2840)), m((.1970, .2720, 1.2960))]
    mesh_object('Mirror neck ' + sd, sweep(smooth_path(nk, 5), superellipse(1, 1, 2.6, 24), (1, 0, 0), scale=[(a, b) for a, b in zip(np.linspace(.0085, .0150, 11), np.linspace(.0090, .0220, 11))]), 'matte', steer)
    x0 = mirror_shell(sd, k)
    # A dark slot with the name on each mirror's back.
    sh = bpy.data.objects['Mirror shell ' + sd]
    slot = [P('F', X, Y, 0) for X, Y in ()]
    sl = [m((0, y, z)) for y, z in ((.4040, 1.3120), (.4020, 1.3200), (.3370, 1.3040), (.3240, 1.2920), (.3260, 1.2880))]

    def slot_(bm, sl=sl, k=k):
        a = [bm.verts.new((.30, p.y, p.z)) for p in sl]
        bm.faces.new(a)
        for i, axis in ((1, (0, 1, 0)), (2, (0, 0, 1))):
            vals = [v.co[i] for v in bm.verts]
            for c in np.arange(min(vals) + .004, max(vals), .004):
                bmesh.ops.bisect_plane(bm, geom=list(bm.verts) + list(bm.edges) + list(bm.faces), dist=1e-6, plane_co=Vector(axis) * float(c), plane_no=axis)
    ob = mesh_object('Mirror slot ' + sd, slot_, 'ink', steer)
    conform(ob, sh, (1, 0, 0), .0005)
rs = Vector((.2890, -.1780, 1.1480))
mesh_object('Brake reservoir', merged(rbox((.046, .050, .038), .005, Matrix.Translation(rs + Vector((0, 0, -.002))), 3), rbox((.049, .053, .008), .003, Matrix.Translation(rs + Vector((0, 0, .0190))), 3)), 'black', steer)
mesh_object('Reservoir stay', bar(rs + Vector((-.004, -.010, -.020)), Vector((.2760, -.2040, 1.1330)), .024, .012, .003), 'black', steer)
for nm, pts, r in (('Brake line', [(.300, -.190, 1.122), (.330, -.168, 1.108), (.366, -.140, 1.086), (.400, -.115, 1.050), (.418, -.095, 1.000), (.420, -.085, .960)], .0040),
                   ('Clutch cable', [(.300, .205, 1.128), (.336, .185, 1.122), (.380, .160, 1.112), (.420, .120, 1.085), (.440, .080, 1.030), (.430, .060, .950)], .0045),
                   ('Throttle cable', [(.236, -.268, 1.112), (.250, -.262, 1.076), (.276, -.236, 1.064), (.330, -.180, 1.068), (.380, -.135, 1.070), (.420, -.090, 1.040), (.430, -.060, .970)], .0036),
                   ('Switch wiring', [(.246, .250, 1.120), (.290, .200, 1.112), (.340, .150, 1.092), (.390, .108, 1.040), (.420, .072, .968)], .0040)):
    mesh_object(nm, tube(pts, r, 8, n=10), 'rubber', steer)

# --- Lamps: a large round one and a small projector in one body ---
lb = load_part('Lamp body', ['black'], steer, keep=1.8)
lc, sc = Vector(F.LAMP), Vector(F.SPOT)
f = axis_frame(lc, (1, 0, 0))
mesh_object('Headlamp ring', lathe([(.0600, -.012), (.0655, -.012), (.0665, .0010), (.0650, .0030), (.0625, .0030), (.0610, 0)], 110, f), 'black', steer)
mesh_object('Headlamp lens', lathe([(.0625, -.0020), (.0560, .0040), (.0400, .0085), (.0200, .0110), (0, .0120)], 96, f), 'lens', steer)
mesh_object('Headlamp bowl', lathe([(.0625, -.0050), (.0560, -.0180), (.0300, -.0260), (0, -.0270)], 80, f), 'panel', steer)
lf = Matrix((Vector((0, 1, 0)), Vector((0, 0, 1)), Vector((1, 0, 0)))).transposed().to_4x4()
lf.translation = lc
sect = lambda a0, a1, r0, r1: [(r1 * cos(t), r1 * sin(t)) for t in np.radians(np.linspace(a0, a1, 12))] + [(r0 * cos(t), r0 * sin(t)) for t in np.radians(np.linspace(a1, a0, 8))]
mesh_object('Headlamp mirrors', merged(*[plate_of(sect(a0, a1, .012, .050), .006, lf @ Matrix.Translation((0, 0, -.018)), .002) for a0, a1 in ((8, 172), (188, 352))]), 'gloss', steer)
mesh_object('Headlamp bar', rbox((.112, .012, .006), .002, lf @ Matrix.Translation((0, 0, -.014)), 2), 'matte', steer)
wing = [[(.0004, .0004), (.0046, .0060), (.0200, .0060), (.0170, .0036), (.0094, .0036), (.0080, .0018), (.0140, .0018), (.0115, -.0004), (.0064, -.0004), (.0024, -.0044), (.0024, -.0110)]]
wing_all = [(x, y) for x, y in wing[0]] + [(-x, y) for x, y in wing[0][::-1]]


def winged(name, fr, s, mat, d=.0010, parent=None):
    """The maker's winged Y."""
    ob = mesh_object(name, plate_of([(x * s, y * s) for x, y in wing_all if (x, y) != (0, -.0100)], d, fr, 0), mat, parent)
    return ob


winged('Lamp badge', lf @ Matrix.Translation((0, .002, .0148)), 1.25, 'chrome', .0020, steer)
f = axis_frame(sc, (1, 0, 0))
mesh_object('Projector lens', lathe([(.0302, -.0220), (.0290, -.0140), (.0240, -.0060), (.0140, -.0010), (0, .0005)], 64, f), 'lampglass', steer)
mesh_object('Projector ring', lathe([(.0300, -.0260), (.0330, -.0260), (.0330, -.0180), (.0300, -.0160), (.0300, -.0260)], 64, f), 'gloss', steer)
mesh_object('Projector cup', lathe([(.0420, .0040), (.0400, -.0060), (.0330, -.0220), (.0300, -.0260), (0, -.0260)], 64, f), 'matte', steer)
hr = .0585
loop = [Vector((.5520, .0120, .9810 + hr)), Vector((.5660, .0260, .9810 + hr)), Vector((.5720, .0420, .9810 + hr)), Vector((.5740, .0660, .9810 + hr))]
loop += [Vector((.5740 - .0020 * sin(t), .0660 + hr * sin(t), .9810 + hr * cos(t))) for t in np.linspace(0, pi, 13)[1:-1]]
loop += [Vector((p.x, p.y, 2 * .9810 - p.z)) for p in loop[3::-1]]
mesh_object('Lamp loop', tube(loop, .0072, 5, n=20, up=(1, 0, 0)), 'second', steer)
mesh_object('Lamp loop feet', merged(*[rod((.5000, .0100, .9810 + s_ * (hr - .004)), (.5560, .0140, .9810 + s_ * hr), .0060, 16) for s_ in (1, -1)]), 'black', steer)
mesh_object('Lamp mounts', merged(*[rod((.5050, k * .1340, .9800), (.5000, k * .080, .9800), .0120, 24) for k in (1, -1)], rbox((.060, .110, .028), .010, Matrix.Translation((.470, 0, 1.050)), 3), rbox((.040, .080, .040), .008, Matrix.Translation((.480, 0, .905)), 3)), 'black', steer)

# --- Wind screen, its struts, the plate and the dial ---
SCR = [(1.3840, .0580, .474, .4660), (1.3730, .0740, .4785, .4660), (1.3580, .0865, .484, .4660), (1.3355, .0955, .492, .4680), (1.3020, .1015, .504, .4720), (1.2640, .1060, .517, .4760), (1.2340, .1105, .526, .4780), (1.2150, .1170, .532, .4770), (1.1890, .1300, .5405, .4690), (1.1590, .1380, .550, .4640), (1.1220, .1420, .561, .4640), (1.1000, .1360, .567, .4700), (1.0820, .1280, .572, .4800), (1.0660, .1180, .577, .4920)]
SCR = SCR[::-1]


def scr(z):
    """Half width, middle x and edge x of the screen at a height."""
    zs = [s[0] for s in SCR]
    return [float(np.interp(z, zs, [s[i] for s in SCR])) for i in (1, 2, 3)]


SCR_P, SCR_B = 5.5, .022
sstep_ = lambda a, b, v: (lambda t: t * t * (3 - 2 * t))(min(1, max(0, (v - a) / (b - a))))


def on_screen(u, z, lift=0.):
    hw, cx, ex = scr(z)
    q = lambda u: Vector((cx - (cx - ex) * abs(u) ** SCR_P - SCR_B * sstep_(1.25, 1.12, z) * u * u, hw * u, z))
    p = q(u)
    d = q(min(u + .02, 1.02)) - q(max(u - .02, -1.02))
    n = Vector((d.y, -d.x, 0)).normalized()
    return p + (n if n.x > 0 else -n) * lift


arch = lambda u: .0085 * max(0, 1 - ((u * .13 + .0515) / .050) ** 2) - .006 * abs(u) ** 3 * -1


def screen_part(z0, z1, lift, th, foot=False):
    def build(bm):
        us, zs = np.linspace(-1, 1, 41), np.linspace(z0, z1, max(3, int((z1 - z0) / .006)))
        g = {}
        for s_, o in ((0, lift), (1, lift - th)):
            for i, z in enumerate(zs):
                for j, u in enumerate(us):
                    zz = z + (arch(u) * (1 - i / (len(zs) - 1)) if foot else 0)
                    g[s_, i, j] = bm.verts.new(on_screen(float(u), float(zz), o))
        n, m = len(zs), len(us)
        for i in range(n - 1):
            for j in range(m - 1):
                bm.faces.new((g[0, i, j], g[0, i, j + 1], g[0, i + 1, j + 1], g[0, i + 1, j]))
                bm.faces.new((g[1, i, j], g[1, i + 1, j], g[1, i + 1, j + 1], g[1, i, j + 1]))
        for j in range(m - 1):
            bm.faces.new((g[0, 0, j], g[1, 0, j], g[1, 0, j + 1], g[0, 0, j + 1]))
            bm.faces.new((g[0, n - 1, j], g[0, n - 1, j + 1], g[1, n - 1, j + 1], g[1, n - 1, j]))
        for i in range(n - 1):
            bm.faces.new((g[0, i, 0], g[0, i + 1, 0], g[1, i + 1, 0], g[1, i, 0]))
            bm.faces.new((g[0, i, m - 1], g[1, i, m - 1], g[1, i + 1, m - 1], g[0, i + 1, m - 1]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return build


mesh_object('Wind screen', screen_part(1.0980, 1.3840, 0, .0030), 'shield', steer)
mesh_object('Screen skirt', screen_part(1.0660, 1.0985, .0002, .0034, True), 'gloss', steer)


def dots(bm):
    """Printed dots that shrink with height until the glass is clear."""
    z = 1.0990
    row = 0
    while z < 1.2300:
        t = (z - 1.099) / .131
        r = .00430 * (1 - t) ** .75 + .0004
        hw = scr(z)[0]
        n = int(hw / .0082)
        for i in range(-n - 1, n + 2):
            y = (i + .5 * (row % 2)) * .0082
            if abs(y) > hw - .002:
                continue
            q = [on_screen((y + r * cos(a)) / hw, z + r * sin(a), .0003) for a in np.linspace(0, 2 * pi, 9)[:-1]]
            bm.faces.new([bm.verts.new(p) for p in q])
        z += .0071
        row += 1


mesh_object('Screen dots', dots, 'gloss', steer)
for sd, k in (('L', 1), ('R', -1)):
    p = on_screen(k * .0880 / scr(1.276)[0], 1.2760)
    d_ = Vector((1, k * .25, .28)).normalized()
    mesh_object('Screen bolt ' + sd, merged(lathe([(0, -.010), (.0115, -.010), (.0125, -.004), (.0125, .0020), (.0100, .0040), (.0075, .0040), (.0070, .0080), (.0050, .0095), (0, .0095)], 34, axis_frame(p, d_))), 'gloss', steer)
# A dark plate with two horns stands just behind the glass and holds it.
horns = [(418.2, 98.4), (425.6, 97.6), (430, 104), (435, 112.6), (454.6, 112.6), (459.4, 104), (464, 97.6), (471, 98.4), (470.4, 110), (472.6, 122), (475.6, 134), (475.6, 143), (414.4, 143), (414.4, 134), (417, 122), (419, 110)]
hy = [(float(F.at('F', X, Y, x=.510)[1]), float(F.at('F', X, Y, x=.510)[2])) for X, Y in horns]
hs = soften(hy, .004, 4)
hx = lambda y, z: on_screen(max(-.97, min(.97, y / scr(z)[0])), z, -.0075).x


def horn_plate(bm):
    # A grid clipped to the outline keeps the plate bent like the glass.
    from mathutils.geometry import delaunay_2d_cdt
    ys, zs = [q[0] for q in hs], [q[1] for q in hs]
    pts = [Vector(q) for q in hs]
    n = len(pts)
    pts += [Vector((a, b)) for a in np.arange(min(ys), max(ys), .008) for b in np.arange(min(zs), max(zs), .008)]
    vs, _, fs, _, _, _ = delaunay_2d_cdt(pts, [], [list(range(n))], 2, 1e-6)
    A = [[bm.verts.new((hx(v.x, v.y) - d, v.x, v.y)) for v in vs] for d in (0, .0050)]
    fc = [bm.faces.new([A[0][i] for i in f]) for f in fs]
    for f in fs:
        bm.faces.new([A[1][i] for i in reversed(f)])
    bm.edges.ensure_lookup_table()
    for e in [e for f in fc for e in f.edges if len(e.link_faces) == 1]:
        i, j = (A[0].index(v) for v in e.verts)
        bm.faces.new((A[0][i], A[0][j], A[1][j], A[1][i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)


mesh_object('Screen plate', horn_plate, 'black', steer)
mesh_object('Screen plate foot', rbox((.050, .100, .060), .008, Matrix.Translation((.500, 0, 1.100)), 3), 'black', steer)
fr = Matrix((Vector((0, 1, 0)), Vector((-.29, 0, .957)), Vector((.957, 0, .29)))).transposed().to_4x4()
fr.translation = Vector((hx(0, 1.1950) + .0004, 0, 1.1950))
for i, (w_, dz) in enumerate(((.062, .016), (.046, .003))):
    mesh_object(f'Screen plate rib {i + 1}', rbox((w_, .0040, .0030), .001, fr @ Matrix.Translation((0, dz - .004, .0010))), 'mesh', steer)
bm_ = [[[(a_, b_) for a_, b_ in r] for r in sh] for sh in maker((-.030, 0), (.026, 0), .0140)]
cu_ = [r for sh in bm_ for r in sh]


flat_shape('Screen plate name', cu_, fr @ Matrix.Translation((0, -.026, .0020)), 0, .0010, 'mesh', steer)
# Number plate.
p_ = Vector((.5860, 0, 1.1365))
fr = Matrix((Vector((0, 1, 0)), Vector((0, 0, 1)), Vector((1, 0, 0)))).transposed().to_4x4()
fr.translation = p_
rr_ = lambda w, h_, r: soften([(-w / 2, -h_ / 2), (w / 2, -h_ / 2), (w / 2, h_ / 2), (-w / 2, h_ / 2)], r)
mesh_object('Plate front', plate_of(rr_(.2880, .0480, .008), .0060, fr, .0015), 'plate', steer)
flat_shape('Plate front field', [rr_(.2720, .0330, .003)], fr @ Matrix.Translation((0, 0, .0004)), 0, .0008, 'plate', steer)
mesh_object('Plate front screws', merged(*[lathe([(.0042, -.002), (.0042, .0012), (0, .0014)], 18, fr @ Matrix.Translation((y_, 0, .0004))) for y_ in (-.0520, .0520)]), 'steel', steer)
mesh_object('Plate front stays', merged(*[rod((.5560, y_, 1.1365), (.5830, y_, 1.1365), .0070, 18) for y_ in (-.052, .052)]), 'black', steer)
# Rectangular colour dial.
face = (P('R', 558.5, 136, 0) + P('R', 567, 116.6, 0)) / 2
ud = (P('R', 567, 116.6, 0) - P('R', 558.5, 136, 0))
hd = ud.length
ud.normalize()
nd = Vector((-ud.z, 0, ud.x))
tf = Matrix((Vector((0, -1, 0)), ud, nd)).transposed().to_4x4()
tf.translation = face
mesh_object('Dial case', plate_of(rr_(.1360, hd, .012), .0340, tf, .005), 'matte', steer)
flat_shape('Dial glass', [rr_(.1240, hd - .010, .008)], tf @ Matrix.Translation((0, 0, .0003)), 0, .0006, 'panel', steer)
sh = hd - .014
flat_shape('Dial screen', [rr_(.1170, sh, .003)], tf @ Matrix.Translation((0, 0, .0008)), 0, .0004, 'screen', steer)
at_ = lambda x, y, z=.0012: tf @ Matrix.Translation((x, y, z))
disc = lambda r: [(r * cos(a), r * sin(a)) for a in np.linspace(0, 2 * pi, 49)[:-1]]
lr, lx, ly = sh * .385, -.0265, -.0045
flat_shape('Dial round', [disc(lr)], at_(lx, ly, .0011), 0, .0003, 'panel', steer)
flat_shape('Dial name disc', [disc(sh * .20)], at_(.0385, -.0015, .0011), 0, .0003, 'panel', steer)
arc = [Vector((lx + lr * .86 * cos(a), ly + lr * .86 * sin(a), .0016)) for a in np.linspace(radians(205), radians(-15), 41)]
mesh_object('Dial scale', merged(*[bar(tf @ p, tf @ q, .0007, .0002, 0, nd) for p, q in zip(arc, arc[1:])],
                                 *[bar(tf @ Vector((lx + lr * .86 * cos(a), ly + lr * .86 * sin(a), .0016)), tf @ Vector((lx + lr * .93 * cos(a), ly + lr * .93 * sin(a), .0016)), .0012, .0002, 0, nd) for a in np.linspace(radians(205), radians(-15), 7)],
                                 bar(tf @ Vector((lx - lr * .62, ly - lr * .30, .0016)), tf @ Vector((lx + lr * .70, ly - lr * .30, .0016)), .0006, .0002, 0, nd)), 'white', steer)
for i_, a in enumerate(np.linspace(radians(205), radians(-15), 7)):
    text_object(f'Dial rpm {2 * i_}', str(2 * i_), .0042, at_(lx + lr * .72 * cos(a), ly + lr * .72 * sin(a), .0015), 'white', .0002, steer)
text_object('Dial speed', '0', .0200, at_(lx, ly + lr * .28, .0015), 'white', .0002, steer)
text_object('Dial unit', 'km/h', .0036, at_(lx + lr * .44, ly + lr * .10, .0015), 'white', .0002, steer)
text_object('Dial clock', '05:03', .0062, at_(lx + lr * .10, ly - lr * .62, .0015), 'white', .0002, steer)
text_object('Dial mode', 'ROAD', .0034, at_(lx + lr * .30, ly - lr * .13, .0015), 'white', .0002, steer)
text_object('Dial name', 'YEZDI', .0056, at_(.0385, -.0015, .0015), 'white', .0002, steer)
text_object('Dial neutral', 'N', .0052, at_(0, sh / 2 - .0052, .0013), 'neutral', .0002, steer)
mesh_object('Dial fuel light', rbox((.0032, .0044, .0004), .0001, at_(.0460, sh / 2 - .0052, .0014)), 'fuel', steer)
mesh_object('Dial stay', merged(bar(face - nd * .030 - ud * .030, Vector((.4650, 0, 1.0700)), .070, .020, .004), bar(face - nd * .034, Vector((.5060, 0, 1.1700)), .060, .014, .003)), 'black', steer)
# Arms from the lamp brackets up to the screen.
for sd, k in (('L', 1), ('R', -1)):
    arm_ = [(561.6, 157.6), (567, 153.6), (575, 152), (580.6, 155), (577, 161), (572, 168.6), (561, 167.6)]
    mesh_object('Screen arm ' + sd, slab(soften(F.s('R', -.115, arm_), .006), .1200, .0300, k, .006), 'black', steer)
    skin('Screen arm inset ' + sd, [soften(F.s('R', -.12, [(564.4, 158.6), (568.4, 155.6), (574.6, 155), (575.4, 157), (571, 165), (564, 164.6)]), .004)], lambda x, z: .1206, .0010, k, 'ink', parent=steer)
    skin('Screen arm bar ' + sd, [soften(F.s('R', -.12, [(566.4, 159.6), (572, 156.6), (573, 158), (569.4, 164), (566, 163.4)]), .003)], lambda x, z: .1212, .0010, k, 'black', parent=steer)
beak = load_part('Beak', ['second', 'guard'], steer, keep=1.8)
mesh_object('Beak mount', rbox((.060, .110, .024), .006, Matrix.Translation((.500, 0, .858)), 3), 'black', steer)

# --- Tank, seats, side covers ---
tank = load_part('Tank', ['paint', 'stripe', 'second', 'cowl'], keep=1.7)
tt = meets(tank)
r2 = lambda pts, y=-.16, pic='R': [tuple(p) for p in F.s(pic, y, pts)]
b0, b1 = r2([(421.2, 192.0), (442.6, 190.6)], -.1650, 'RF')
for sd, k in (('L', 1), ('R', -1)):
    # Both sides read forwards for the rider's right and backwards for the left.
    if k < 0:
        lettering('Tank name ' + sd, maker(b0, b1, .0275, .20), k, 'white', tank, .0004, .0004, .005)
    else:
        a_, b_ = r2([(449.6, 191.2), (471.6, 191.6)], .1650, 'LF')
        lettering('Tank name ' + sd, maker(a_, b_, .0275, .20), k, 'white', tank, .0004, .0004, .005)
cx = .1370
hit, nn, _, _ = tt.ray_cast(Vector((cx, 0, 1.3)), Vector((0, 0, -1)))
f = axis_frame(hit - Vector((0, 0, .0010)), Vector((nn.x * .6, 0, nn.z)))
mesh_object('Fuel cap', lathe([(.0390, -.012), (.0405, .0010), (.0415, .0030), (.0415, .0100), (.0390, .0125), (.0290, .0140), (.0280, .0165), (.0250, .0180), (0, .0190)], 72, f), 'chrome')
mesh_object('Fuel cap grips', merged(*[rbox((.0050, .0260, .0070), .0015, f @ Matrix.Rotation(a, 4, 'Z') @ Matrix.Translation((.0400, 0, .0065)), 2) for a in np.linspace(0, 2 * pi, 5, endpoint=False) + .3]), 'chrome')
seat_ = load_part('Rider seat', ['seat'], keep=1.6)
ps = load_part('Pillion seat', ['seat'], keep=1.6)


def stitches(name, target, pts, y):
    """A dashed thread line laid on both sides of a seat."""
    q = smooth_path([Vector((a, 0, b)) for a, b in F.s('R', -y, pts)], 6)
    dense = []
    for a, b in zip(q, q[1:]):
        n = max(1, int((b - a).length / .0012))
        dense += [a.lerp(b, i / n) for i in range(n)]
    segs = [(dense[i], dense[min(i + 4, len(dense) - 1)]) for i in range(0, len(dense) - 5, 6)]
    for sd, k in (('L', 1), ('R', -1)):
        ob = mesh_object(f'{name} {sd}', merged(*[bar(Vector((a.x, k * .19, a.z)), Vector((b.x, k * .19, b.z)), .0012, .0005, 0, (0, k, 0)) for a, b in segs]), 'stitch')
        conform(ob, target, (0, k, 0), .0002)


stitches('Rider seat stitching', seat_, F.PIPE_F[1:-1], .13)
stitches('Pillion seat stitching', ps, [(296, 198), (296.6, 206), (297.4, 214), (303, 217), (309, 214)], .11)
tail_ = load_part('Tail cap', ['second'], keep=1.6)

SCREWS = [(-.180, .700), (-.451, .690), (-.2515, .5555), (-.332, .5555)]
plate_ = soften(r2([(412.6, 246), (338, 247.4), (331.8, 254.4), (362.6, 291.6), (394.6, 291.8)], -.1420), .016, 7)
body_ = soften(r2([(331, 243), (338, 242.4), (396, 240.6), (404, 233), (409, 231.6), (421, 234.6), (417.6, 247), (406, 286), (398, 296), (362, 296), (352, 287), (329, 255), (327.6, 250)], -.1350), .010, 5)
box_ = soften(r2([(364, 291), (402.6, 291), (403, 305.6), (382, 306.4), (374.6, 299.6)], -.1300), .010, 5)
band_ = [(332.6, 256.8), (381.6, 256.1), (379.0, 263.8), (337.6, 264.4)]
rc_ = F.cover_y
for sd, k in (('L', 1), ('R', -1)):
    skin('Side body ' + sd, [body_], lambda x, z: rc_(x, z) - .0085, .030, k, 'guard', .010)
    skin('Side cover seat ' + sd, [soften(r2([(415.6, 243.6), (336.4, 245.2), (329.2, 254.4), (361.2, 294), (396.4, 294.2)], -.1400), .018, 7)], lambda x, z: rc_(x, z) - .0050, .012, k, 'guard', .010)
    skin('Side cover ' + sd, [plate_], rc_, .0060, k, 'second', .008)
    c_ = np.array(plate_).mean(0)
    skin('Side body foot ' + sd, [box_], lambda x, z: rc_(x, z) - .0120, .060, k, 'guard', .010)
    skin('Side body ribs ' + sd, [r2([(368 + 1.2 * i, 296.4 + 3 * i), (401.6, 296.4 + 3 * i), (401.6, 297.3 + 3 * i), (368.6 + 1.2 * i, 297.3 + 3 * i)], -.13) for i in (0,)], lambda x, z: rc_(x, z) - .0108, .002, k, 'black')
    for i in (1, 2):
        skin(f'Side body ribs {i + 1} {sd}', [r2([(368 + 3 * i, 296.4 + 3 * i), (401.6, 296.4 + 3 * i), (401.6, 297.3 + 3 * i), (369 + 3 * i, 297.3 + 3 * i)], -.13)], lambda x, z: rc_(x, z) - .0108, .002, k, 'black')
    co = bpy.data.objects['Side cover ' + sd]
    studs('Side cover screws ' + sd, [(Vector((x, k * (rc_(x, z) + .0002), z)), .0064) for x, z in SCREWS], k, 'black')
    mesh_object('Side cover dimples ' + sd, merged(*[lathe([(.0110, -.001), (.0110, .0005), (.0095, .0012), (.0080, .0005), (0, .0005)], 28, axis_frame(Vector((x, k * rc_(x, z), z)), (0, k, 0))) for x, z in SCREWS]), 'second')
    bd = spot('RF', rc_, band_)
    if k > 0:
        # The band leans the same way on both sides, as do the letters.
        pass
    skin('Cover band ' + sd, [bd], lambda x, z: rc_(x, z) + .0005, .0010, k, 'paint', .012)
    p0, p1 = [np.array(p) for p in spot('RF', rc_, [(337.0, 262.4), (377.2, 261.4)])]
    d = Vector((p1[0] - p0[0], 0, p1[1] - p0[1]))
    run = (d if k < 0 else -d).normalized()
    nn = Vector((0, k, 0))
    fr = Matrix((run, nn.cross(run), nn)).transposed().to_4x4()
    m_ = (p0 + p1) / 2
    fr.translation = Vector((m_[0], k * .20, m_[1] + .0098))
    ob = word('Cover name ' + sd, 'adventure', d.length, .0170, fr, 'white', .0004, 1.0, 'italic', .022, small=(1, 5, 7))
    conform(ob, bpy.data.objects['Cover band ' + sd], (0, k, 0), .0004)

# --- Crash bars with their coloured panels ---
ry, py = F.rail_y, F.panel_y
rail = spot('RF', lambda x, z: ry(z), [(448.4, 194.6), (456, 192.7), (464, 193.2), (470, 197.4), (473.8, 206), (475.2, 216), (474.2, 225), (470.6, 236), (464.6, 252), (458.6, 268), (456.6, 273.4)])
back_ = spot('RF', lambda x, z: ry(z), [(448.4, 194.6), (441.6, 203.4), (434.4, 213), (428.2, 220.6), (426.2, 226), (426.2, 236), (426.6, 252), (427.2, 265), (430, 272.6), (435.6, 277.6), (442, 278.8), (449.3, 278.9)])
frame_in = lambda k: [Vector((.2390, k * .1880, .6020)), Vector((.2200, k * .1500, .6020)), Vector((.2050, k * .1180, .6000))]
panel = soften(spot('RF', lambda x, z: py(z), [(451, 195.6), (462, 195.6), (467.4, 208.6), (471.2, 221), (452.8, 270.8), (433.8, 271.4), (432.2, 260), (432.1, 224.4)]), .017, 7)
clipx = lambda poly, f_: poly


def between(poly, lo, hi):
    """The part of an outline that lies between two sloping lines z = a + b x."""
    def cut_(poly, a, b, keep):
        out_ = []
        for p, q in zip(poly, poly[1:] + poly[:1]):
            s, t = (p[1] - a - b * p[0]) * keep, (q[1] - a - b * q[0]) * keep
            if s >= 0:
                out_.append(p)
            if s * t < 0:
                u = s / (s - t)
                out_.append((p[0] + (q[0] - p[0]) * u, p[1] + (q[1] - p[1]) * u))
        return out_
    return cut_(cut_(poly, *lo, 1), *hi, -1)


def line_(p, q):
    b = (q[1] - p[1]) / (q[0] - p[0])
    return p[1] - b * p[0], b


L1, L2, L3 = (line_(*spot('RF', lambda x, z: py(z), m)) for m in (((445, 205.6), (466, 204.6)), ((441.6, 209.5), (467, 208.5)), ((434, 222.8), (470, 221.8))))
face_ = inset(panel, .0009)
edge = spot('RF', lambda x, z: py(z), [(462.6, 196), (465.4, 208.6), (468.7, 222)])
ex_ = lambda z: float(np.interp(z, [p[1] for p in edge[::-1]], [p[0] for p in edge[::-1]]))
trim = lambda poly: [(min(a, ex_(b)), b) for a, b in [(p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t) for p, q in zip(poly, poly[1:] + poly[:1]) for t in np.linspace(0, 1, 9)[:-1]]]
slots = [soften(spot('RF', lambda x, z: py(z), [(435.6, a), (437.3, a), (437.3, b), (435.6, b)]), .0026, 4) for a, b in ((230, 240), (243.4, 253.2), (256.6, 266.2))]


def digits(k):
    """'69 with squared bowls, as shapes in millimetres on a slanted grid; the origin is the foot of the first figure."""
    def loop(x0, y0, x1, y1, r, w):
        o = soften([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], r, 5)
        return o, soften([(x0 + w, y0 + w), (x1 - w, y0 + w), (x1 - w, y1 - w), (x0 + w, y1 - w)], max(r - w, 1), 5)
    six = [soften([(0, 0), (31, 0), (31, 21), (5.4, 21), (5.4, 31.6), (30, 31.6), (30, 36.5), (0, 36.5)], 4.6, 5), soften([(5.4, 4.9), (25.8, 4.9), (25.8, 16.2), (5.4, 16.2)], 2.4, 4)]
    nine = [[(31 - a, 36.5 - b) for a, b in r] for r in six]
    return [([(a, b) for a, b in r], 0) for r in six], [([(a + 38, b) for a, b in r], 0) for r in nine]


for sd, k in (('L', 1), ('R', -1)):
    m = mir(k)
    put = lambda q, r=lambda x, z: ry(z): [Vector((x, k * r(x, z), z)) for x, z in q]
    a_, b_ = put(rail), put(back_)
    loop_ = a_[::-1] + b_[1:]
    mesh_object('Crash bar ' + sd, merged(tube(loop_, .0108, 5, n=22), rod(a_[-1] + Vector((.004, k * .0, .010)), Vector((b_[-1].x + .012, b_[-1].y, b_[-1].z)), .0106, 20), tube([b_[-2], b_[-1]] + frame_in(k)[0:], .0112, 5, n=20)), 'second')
    p = b_[-1]
    mesh_object('Crash bar boss ' + sd, lathe([(0, .004), (.0125, .004), (.0125, .0120), (.0110, .0135), (0, .0135)], 32, axis_frame(p, (0, k, 0))), 'second')
    mesh_object('Crash bar clamp ' + sd, merged(rod(m((.2100, .1220, .6010)), m((.2230, .1560, .6020)), .0150, 26), rbox((.040, .024, .040), .006, Matrix.Translation(m((.2080, .1120, .6000))), 3)), 'black')
    # Upper stay to the frame.
    u0 = m((.1080, .1900, .7560))
    mesh_object('Crash bar stay ' + sd, merged(rbox((.034, .034, .046), .004, Matrix.Translation(m((.1120, .1840, .7560))), 2), rod(m((.1160, .100, .7560)), m((.1160, .172, .7560)), .0130, 24)), 'black')
    skin('Crash panel ' + sd, [panel] + slots, lambda x, z: py(z), .0070, k, 'paint', .007)
    skin('Crash panel rim ' + sd, [panel, inset(panel, .0060)], lambda x, z: py(z) - .0065, .0060, k, 'paint', .007)
    skin('Panel red ' + sd, [trim(between(face_, L2, L1))], lambda x, z: py(z) + .0004, .0008, k, 'stripe', .006)
    skin('Panel white ' + sd, [trim(between(face_, L3, L2))], lambda x, z: py(z) + .0004, .0008, k, 'second', .006)
    mesh_object('Crash panel clips ' + sd, merged(*[bar(Vector((x_, k * (py(z_) - .004), z_)), Vector((x2, k * ry(z_), z_)), .016, .005, .001, (0, k, 0)) for x_, x2, z_ in ((.150, .118, .700), (.262, .286, .700), (.300, .262, .900))]), 'black')
    # The year, printed in outline style figures.
    org, end = [np.array(p) for p in spot('RF', lambda x, z: py(z), [(443.4, 221.2), (462.4, 220.7)])]
    if k > 0:
        org, end = end, org
    u = (end - org) / np.linalg.norm(end - org)
    n = np.array([-u[1], u[0]])
    n = n if n[1] > 0 else -n
    s = np.linalg.norm(end - org) / 69
    shift = u * (-.006 if k > 0 else 0)
    at_ = lambda q: tuple(org + shift + u * s * (q[0] + .16 * q[1]) + n * .00096 * q[1])
    rings = [[[at_(p) for p in r] for r, _ in g] for g in digits(k)]
    for i, g in enumerate(rings):
        skin(f'Year {i + 1} {sd}', g, lambda x, z: py(z) + .0009, .0008, k, 'ink', .006)
    skin(f'Year mark {sd}', [[at_(p) for p in ((-8, 26), (-5.4, 26), (-4.4, 36), (-8, 36))]], lambda x, z: py(z) + .0009, .0008, k, 'ink', .006)
    e0 = np.array(at_((22, 43)))
    run = Vector((u[0], 0, u[1]))
    nn = Vector((0, k, 0))
    fr = Matrix((run, nn.cross(run), nn)).transposed().to_4x4()
    fr.translation = Vector((float(e0[0]), k * .26, float(e0[1])))
    conform(word('Year word ' + sd, 'EST.', .0250, .0066, fr, 'ink', .0003, 1.1, 'bold', -.004), bpy.data.objects['Panel white ' + sd], (0, k, 0), .0003)

# --- Tail: lamps, arm, plate, rack, grab rails ---
lampc = [Vector((-.9350, k * .0285, .8310)) for k in (1, -1)]
mesh_object('Tail lamp body', merged(plate_of(stadium(.0600, .1180), .0460, Matrix((Vector((0, 0, 1)), Vector((0, 1, 0)), Vector((-1, 0, 0)))).transposed().to_4x4() @ Matrix.Translation((.8310, 0, .9340)), .004), rbox((.090, .104, .036), .010, Matrix.Translation((-.880, 0, .8380)), 3)), 'matte')
for i, c in enumerate(lampc):
    f = axis_frame(c, (-1, 0, .06))
    mesh_object(f'Tail lamp {i + 1}', lathe([(.0270, -.004), (.0270, .0040), (.0245, .0080), (.0160, .0112), (0, .0124)], 48, f), 'tail')
    mesh_object(f'Tail lamp ring {i + 1}', lathe([(.0270, -.002), (.0284, -.002), (.0284, .0052), (.0270, .0052)], 48, f), 'black')
back_frame = lambda x: Matrix((Vector((0, -1, 0)), Vector((0, 0, 1)), Vector((-1, 0, 0)))).transposed().to_4x4() @ Matrix.Translation((0, 0, -x))
bp_ = lambda pts, x: [(-float(F.at('B', X, Y, x=x)[1]), float(F.at('B', X, Y, x=x)[2])) for X, Y in pts]
mesh_object('Tail housing', plate_of(soften(bp_([(424, 214), (464, 214), (466, 226), (459, 240), (430, 240), (422, 226)], -.90), .006), .0120, back_frame(-.8960), .004), 'guard')
mesh_object('Tail stop lens', plate_of(soften(bp_([(431, 231), (456, 231), (452.6, 239.6), (434, 239.6)], -.905), .003), .0100, back_frame(-.9050), .002), 'tail')
mesh_object('Tail housing brow', plate_of(soften(bp_([(431, 240), (456, 240), (458, 247), (429, 247)], -.91), .004), .0300, back_frame(-.9100), .005), 'guard')
arm = [(252, 212.6, .1000, .0130), (240, 217.6, .0920, .0125), (226, 223.4, .0640, .0120), (212, 229, .0470, .0110), (200, 233.6, .0400, .0095), (190, 236.6, .0340, .0070), (183.5, 239, .0280, .0030)]
sm = smooth_path([P('R', X, Y + 1.5, 0) for X, Y, _, _ in arm], 6)
u_ = np.linspace(0, len(arm) - 1, len(sm))
mesh_object('Tail arm', sweep(sm, superellipse(1, 1, 4, 24), (0, 0, 1), scale=[(float(np.interp(q, range(len(arm)), [a_[2] for a_ in arm])), float(np.interp(q, range(len(arm)), [a_[3] for a_ in arm]))) for q in u_]), 'guard')
under = [(249, 210.6), (274, 215.6), (293, 221.6), (318, 238), (330, 250), (326, 256), (316, 250.6), (305, 243), (292, 234), (279, 227), (266, 221.6), (252, 219.4), (240, 220.6)]
for sd, k in (('L', 1), ('R', -1)):
    mesh_object('Tail under side ' + sd, slab(soften(F.s('R', -.10, under), .006), .1000, .0160, k, .004), 'guard')
mesh_object('Tail under', slab(soften(F.s('R', -.06, [(249, 211), (276, 216.6), (296, 224), (324, 246), (322, 250), (300, 235), (278, 223), (252, 217)]), .005), .0900, .1800, 1, .003), 'guard')
mesh_object('Tail under ribs', merged(*[slab(F.s('R', -.03, [(252, 216.6), (276, 222.6), (298, 233), (297, 236), (276, 227), (254, 221)]), y_ + .003, .0060, 1, .001) for y_ in (-.080, -.054, -.027, 0, .027, .054, .080)]), 'guard')
ic = lambda k: Vector((-1.0170, k * .1180, .7360))
mesh_object('Rear indicator bar', merged(rod((-1.006, -.096, .7370), (-1.006, .096, .7370), .0085, 20), rbox((.052, .100, .034), .009, Matrix.Translation(P('R', 203, 238.6, 0)), 3)), 'guard')
for sd, k in (('L', 1), ('R', -1)):
    f = axis_frame(ic(k) + Vector((-.0140, 0, 0)), (-1, 0, 0))
    mesh_object('Rear indicator ' + sd, lathe([(0, -.0380), (.0170, -.0380), (.0190, -.0360), (.0192, -.010), (.0200, -.008), (.0192, -.006), (.0205, -.003), (.0205, .0020), (.0190, .0020)], 40, f), 'matte')
    mesh_object('Rear indicator lens ' + sd, lathe([(.0196, 0), (.0196, .0050), (.0170, .0075), (0, .0088)], 40, f), 'clear')
c4 = [Vector((-1.0350, 0, .7160)), Vector((-1.0820, 0, .6280))]
up_ = (c4[0] - c4[1]).normalized()
nr = Vector((-up_.z, 0, up_.x))
pr_ = Matrix((up_.cross(nr), up_, nr)).transposed().to_4x4()
pr_.translation = (c4[0] + c4[1]) / 2
hp = (c4[0] - c4[1]).length
mesh_object('Plate rear', plate_of(rr_(.2020, hp, .006), .0050, pr_ @ Matrix.Translation((0, 0, .0025)), .001), 'plate')
flat_shape('Plate rear field', [rr_(.1900, hp - .012, .003)], pr_ @ Matrix.Translation((0, 0, .0028)), 0, .0008, 'plate')
mesh_object('Plate rear screws', merged(*[lathe([(.0042, 0), (.0042, .0040), (0, .0044)], 18, pr_ @ Matrix.Translation((s_ * .0780, hp / 2 - .014, 0))) for s_ in (1, -1)]), 'steel')
# One tapered bracket with three ribs and two ears carries the plate.
hb = pr_ @ Matrix.Translation((0, 0, -.0060)) @ Matrix.Rotation(pi, 4, 'Y')
mesh_object('Plate hanger', merged(plate_of(soften([(-.048, hp / 2 + .020), (.048, hp / 2 + .020), (.040, -.010), (.032, -hp / 2 - .012), (-.032, -hp / 2 - .012), (-.040, -.010)], .005), .0050, hb @ Matrix.Translation((0, 0, .0120)), .0015), *[bar(hb @ Vector((s_ * .022, hp / 2 + .016, .0120)), hb @ Vector((s_ * .016, -hp / 2 + .010, .0120)), .0050, .0090, .001, hb.to_3x3() @ Vector((0, 0, 1))) for s_ in (-1, 0, 1)], *[plate_of(soften([(s_ * .036, hp / 2 - .002), (s_ * .078, hp / 2 - .010), (s_ * .078, hp / 2 - .044), (s_ * .066, hp / 2 - .050), (s_ * .036, hp / 2 - .036)][::s_], .003), .0040, hb @ Matrix.Translation((0, 0, .0050)), .001) for s_ in (1, -1)]), 'black')
mesh_object('Plate hanger bolts', merged(*[lathe(BOLT(.0050), 16, hb @ Matrix.Translation((s_ * .014, -hp / 2 + .002, .0120))) for s_ in (1, -1)], *[lathe(BOLT(.0050), 16, hb @ Matrix.Translation((s_ * .066, hp / 2 - .020, .0050))) for s_ in (1, -1)]), 'steel')
f = axis_frame(Vector((-1.0890, 0, .5930)), (-1, 0, .05))
mesh_object('Rear reflector', lathe([(.0258, -.001), (.0258, .0030), (.0240, .0050), (0, .0056)], 48, f), 'tail')
mesh_object('Rear reflector seat', merged(lathe([(0, -.008), (.0272, -.008), (.0272, .0010), (0, .0010)], 48, f), rod(f.translation + Vector((.004, 0, .010)), c4[1] + Vector((.010, 0, .004)), .0080, 16)), 'black')
# Rack: a flat loop on two pairs of struts.
top_ = [(-1.0170, .0300), (-1.0100, .0440), (-.9000, .0470), (-.8830, .0430), (-.8790, .0300)]
o_ = soften([(a, b) for a, b in top_] + [(a, -b) for a, b in top_[::-1]], .010, 5)
i_ = soften([(-.9950, .0230), (-.9000, .0270), (-.9000, -.0270), (-.9950, -.0230)], .008, 5)
z0_, z1_ = P('R', 198, 180, 0).z, P('R', 230, 181.6, 0).z
sl_ = (z1_ - z0_) / (P('R', 230, 181.6, 0).x - P('R', 198, 180, 0).x)
rf_ = Matrix((Vector((1, 0, sl_)).normalized(), Vector((0, 1, 0)), Vector((-sl_, 0, 1)).normalized())).transposed().to_4x4()
rf_.translation = Vector((-.9500, 0, z0_ + sl_ * (-.95 - P('R', 198, 180, 0).x) - .0030))
flat_shape('Rack top', [[(a + .95, b) for a, b in o_], [(a + .95, b) for a, b in i_]], rf_, 0, .0060, 'guard')
for sd, k in (('L', 1), ('R', -1)):
    mesh_object('Rack side ' + sd, slab(soften(F.s('R', -.044, [(198, 181.6), (229.6, 182), (229, 187), (222.4, 189.6), (210, 186.6), (199, 183.4)]), .004), .0470, .0060, k, .0015), 'guard')
    mesh_object('Rack strut ' + sd, merged(bar(P('R', 213, 187.6, k * .0400), P('R', 233.4, 205.6, k * .0230), .012, .016, .003, (0, 1, 0)), bar(P('R', 226, 187.6, k * .0380), P('R', 238, 205.6, k * .0270), .010, .012, .003, (0, 1, 0))), 'guard')
    gr = [m_ for m_ in [Vector((x, k * y, z)) for x, y, z in ((-.9620, .0420, .9620), (-.9400, .0560, .9430), (-.9120, .0660, .9280), (-.8710, .0890, .9160), (-.8190, .1090, .9090), (-.7590, .1300, .8910), (-.7110, .1500, .8730), (-.6750, .1640, .8480), (-.6520, .1660, .8230), (-.6360, .1600, .8030))]]
    sm = smooth_path(gr, 3)
    n = len(sm)
    mesh_object('Grab rail ' + sd, sweep(sm, superellipse(1, 1, 3.4, 20), (0, k * .75, .66), scale=[(float(np.interp(i / (n - 1), [0, .15, .9, 1], [.0120, .0165, .0185, .0190])), .0070) for i in range(n)]), 'guard')
    c = Vector((-.6400, k * .1670, .8040))
    mesh_object('Grab rail boss ' + sd, merged(rod(c + Vector((0, -k * .060, 0)), c + Vector((0, k * .0010, 0)), .0170, 30)), 'guard')
    studs('Grab rail bolt ' + sd, [(c + Vector((0, k * .0010, 0)), .0100)], k, 'black')

# --- Frame ---
for sd, k in (('L', 1), ('R', -1)):
    m = mir(k)
    # The plate under the seat corner with its hooks.
    pl = [(294, 219.6), (302, 221.6), (318, 232), (331.4, 241.6), (331, 247), (326.6, 256), (320, 251), (316, 254.6), (314, 250), (306, 245.6), (303, 236), (297, 230)]
    mesh_object('Seat rail plate ' + sd, slab(soften(F.s('R', -.13, pl), .004), .1420, .0060, k, .002), 'frame')
    studs('Seat rail bolts ' + sd, [(W_(k, X, Y, .1420), .0070) for X, Y in ((306.6, 231.8), (315.6, 238.6), (297.2, 228.6))], k, 'black')
    tp = [W_(k, X, Y, y) for X, Y, y in ((286, 226, .1100), (300, 232, .1140), (320, 246, .1180), (336, 262, .1180), (352, 282, .1150), (366, 304, .1120), (378, 322, .1080))]
    mesh_object('Rear frame tube ' + sd, tube(tp, .0135, 6, n=24), 'frame')
    tp = [W_(k, X, Y, y) for X, Y, y in ((262, 214, .0980), (300, 226, .1100), (340, 242, .1080), (400, 238, .0960), (420, 236, .0900))]
    mesh_object('Seat tube ' + sd, tube(tp, .0125, 6, n=22), 'frame')
    # Two bent tubes carry the pillion footrest.
    o1 = [W_(k, X, Y, y) for X, Y, y in ((344.6, 270, .1220), (341, 278, .1400), (338, 287, .1680), (336.4, 295, .1880), (335.8, 304, .1960), (335.6, 316, .1980))]
    o2 = [W_(k, X, Y, y) for X, Y, y in ((361, 285.6, .1260), (354, 292, .1500), (349, 299.6, .1760), (346, 308, .1900), (343.6, 316, .1950), (341, 324, .1980))]
    mesh_object('Footrest hanger ' + sd, merged(tube(o1, .0092, 6, n=18), tube(o2, .0092, 6, n=18), slab(soften(F.s('R', -.195, [(331, 311.6), (348.6, 310.8), (344.4, 325.4), (333.4, 325.8)]), .004), .2030, .0070, k, .002)), 'frame')
    ph = Vector((-.4520, k * .2160, .4440))
    mesh_object('Pillion peg joint ' + sd, merged(rbox((.030, .030, .028), .006, Matrix.Translation(ph), 3), rod(ph + Vector((0, -k * .020, 0)), ph + Vector((0, k * .016, 0)), .0110, 20)), 'black')
    pp_ = ph + Vector((0, k * .0600, .0020))
    mesh_object('Pillion peg ' + sd, merged(rbox((.034, .096, .016), .005, Matrix.Translation(pp_), 3), *[rbox((.030, .0060, .0080), .001, Matrix.Translation(pp_ + Vector((0, k * (-.036 + .0120 * i), .0085)))) for i in range(7)]), 'rubber')
    # Twin tubes beside the radiator.
    dn = [Vector((fork_x(.86) - .080, k * .030, .860)), m((.2900, .0800, .8000)), m((.2560, .0990, .7430)), m((.2190, .1080, .5870)), m((.1880, .1050, .4700)), m((.1760, .1000, .4100)), m((.1660, .0920, .3700))]
    mesh_object('Down tube ' + sd, tube(dn, .0150, 6, n=20), 'frame')
    tt_ = [Vector((fork_x(.90) - .076, k * .026, .905)), m((.3000, .0560, .880)), m((.180, .0700, .8000)), m((.030, .0820, .7750)), m((-.100, .0900, .7660)), m((-.200, .0950, .7480))]
    mesh_object('Top tube ' + sd, tube(tt_, .0140, 6, n=18), 'frame')
    mesh_object('Tank side tube ' + sd, tube([m((.3500, .0560, .7940)), m((.2600, .0980, .7700)), m((.1700, .1050, .7560)), m((.0900, .1040, .7560))], .0120, 5, n=18), 'frame')
    mesh_object('Middle tube ' + sd, tube([m((-.200, .0960, .7440)), W_(k, 412, 262, .1000), W_(k, 404.6, 284, .1060), W_(k, 398, 304, .1080), W_(k, 388, 324, .1060), W_(k, 384, 344, .1020)], .0140, 6, n=20), 'frame')
    pv = [(378, 306), (394, 304), (398, 318), (394, 346), (384, 356), (372, 354), (374, 330)]
    mesh_object('Pivot plate ' + sd, slab(soften(F.s('R', -.105, pv), .006), .1100, .0120, k, .003), 'frame')
    mesh_object('Lower frame rail ' + sd, tube([W_(k, 384, 350, .0900), W_(k, 400, 358, .0880), W_(k, 440, 359, .0880), W_(k, 476, 358, .0880), W_(k, 492, 348, .0900), W_(k, 500, 326, .0940)], .0125, 6, n=18), 'frame')
hs0, hs1 = low + Vector((-.052, 0, .026)), top + Vector((-.052, 0, -.018))
mesh_object('Headstock', rod(hs0, hs1, .0280, 32), 'frame')
mesh_object('Backbone', merged(bar(hs1 + Vector((-.030, 0, -.040)), (.060, 0, .810), .050, .050, .008)), 'frame')
mesh_object('Frame cross tubes', merged(rod((-.600, -.110, .800), (-.600, .110, .800), .0110), rod((-.300, -.112, .600), (-.300, .112, .600), .0120), rod((.115, -.105, .756), (.115, .105, .756), .0120), rod((-.290, -.108, .425), (-.290, .108, .425), .0170), rod((-.290, -.104, .300), (-.290, .104, .300), .0140), rod((.176, -.100, .400), (.176, .100, .400), .0130)), 'frame')
ab = [(336, 244), (400, 240), (416, 244), (404, 288), (392, 300), (366, 298), (344, 268)]
mesh_object('Airbox', slab(F.s('R', -.095, ab), .1000, .2000, 1, .010), 'matte')
mesh_object('Seat base', slab(F.s('R', -.080, [(302, 219), (334, 240.6), (398, 238), (404, 231), (396, 226), (330, 226)]), .0900, .180, 1, .005), 'matte')
mesh_object('Pillion base', slab(F.s('R', -.080, [(240, 205), (268, 212), (292, 219.6), (302, 224), (306, 218), (270, 206)]), .0900, .180, 1, .004), 'matte')
mesh_object('Tail tray', slab(F.s('R', -.080, [(246, 209), (270, 214), (296, 223), (300, 219), (250, 203), (236, 204)]), .0850, .170, 1, .003), 'matte')
mesh_object('Tank underside', slab(F.s('R', -.050, [(420, 233), (520, 227), (526, 214), (520, 208), (420, 226)]), .0520, .104, 1, .004), 'matte')

# --- Swinging arm, shock, brakes, chain ---
for sd, k in (('L', 1), ('R', -1)):
    a = [Vector((x, k * y, z)) for x, y, z in ((-.7800, .1360, .3120), (-.7300, .1360, .3180), (-.6300, .1340, .3400), (-.5000, .1280, .3680), (-.3800, .1160, .3970), (-.2900, .0980, .4200))]
    sm = smooth_path(a, 5)
    mesh_object('Swinging arm ' + sd, sweep(sm, superellipse(1, 1, 6, 28), (0, 0, 1), scale=[(.0130, float(np.interp(i, [0, 6, 25], [.0250, .0300, .0330]))) for i in range(len(sm))]), 'black', sharp=30)
    ax_ = axis_frame(Vector((-AXLE_X, k * .1490, RR)), (0, k, 0))
    mesh_object('Axle plate ' + sd, plate_of(stadium(.0300, .0600), .0050, ax_ @ Matrix.Rotation(-.2, 4, 'Z') @ Matrix.Translation((0, 0, .0010)), .0008), 'black')
    mesh_object('Axle nut ' + sd, merged(lathe([(.0180, -.002), (.0180, .0040), (.0160, .0050), (0, .0050)], 34, ax_), lathe([(.0145, .004), (.0145, .0140), (.0125, .0160), (.0070, .0160), (.0065, .0120), (0, .0120)], 6 if k < 0 else 34, ax_)), 'steel')
mesh_object('Rear spindle', rod((-AXLE_X, -.148, RR), (-AXLE_X, .148, RR), .0085), 'steel')
mesh_object('Rear spacers', merged(rod((-AXLE_X, -.128, RR), (-AXLE_X, -.0820, RR), .0170, 24), rod((-AXLE_X, .114, RR), (-AXLE_X, .128, RR), .0170, 24)), 'black')
mesh_object('Swinging arm bridge', merged(rod((-.375, -.112, .398), (-.375, .112, .398), .0280, 28), rod((-.290, -.092, .420), (-.290, .092, .420), .0240, 28)), 'black')
s0, s1 = Vector((-.4100, 0, .4300)), Vector((-.3150, 0, .6900))
d_ = s1 - s0
g, L = axis_frame(s0, d_), d_.length
mesh_object('Shock body', lathe([(0, -.012), (.0160, -.012), (.0160, .020), (.0230, .025), (.0230, L * .45), (.0100, L * .46), (.0100, L * .84), (.0320, L * .85), (.0320, L + .010), (0, L + .010)], 36, g), 'iron')
mesh_object('Shock spring', coil(g @ Vector((0, 0, L * .14)), g @ Vector((0, 0, L * .845)), .0330, .0055, 7.5), 'gloss')
sx, sz = F.one('L', CY, 507, 322)
chain_loop(sx, sz, .0400, -AXLE_X, RR, .1130, CY)
cgd = soften(F.s('L', .128, [(520, 310), (560, 306.4), (600, 306.8), (669.6, 309.2), (657, 317.6), (640, 322.6), (616, 324.6), (592, 325.4), (560, 326), (524, 322)]), .003)
gap_ = [soften(F.s('L', .128, q), .003) for q in ([(594, 313.4), (606, 313.4), (611, 318), (590, 318)], [(620, 313.6), (640, 313.6), (636, 317), (627, 317.4), (622, 316)], [(590, 324), (613, 323.6), (613.6, 324.6), (590, 325)])]
skin('Chain guard', [cgd, gap_[0], gap_[1]], lambda x, z: .1290, .0030, 1, 'guard', .02)
mesh_object('Chain guard top', slab(F.s('L', .12, [(520, 309.4), (560, 305.8), (600, 306.2), (669.6, 308.6), (669, 309.8), (600, 307.4), (560, 307), (521, 310.6)]), .1290, .0360, 1, .0008), 'guard')
lp = [(620, 325), (636, 320.6), (645, 322.4), (636, 340), (628, 339), (616, 332)]
mesh_object('Chain guard tail', slab(soften(F.s('L', .128, lp), .004), .1310, .0030, 1, .001), 'guard')
studs('Chain guard bolts', [(P('L', X, Y, .1320), .0060) for X, Y in ((627.6, 330.4), (636.4, 327))], 1, 'black')
rb = lambda pts, face, depth, bev=.004: slab(soften(F.s('RB', -.10, pts), .006), face, depth, -1, bev)
mesh_object('Rear caliper', merged(*[rbox((.075, w_, .062), .008, Matrix.Translation((-.6900, y_, .4260)) @ Matrix.Rotation(.18, 4, 'Y'), 3) for w_, y_ in ((.0220, -.1080), (.0110, -.0760))], rbox((.050, .040, .016), .006, Matrix.Translation((-.6860, -.0950, .4540)), 3), rbox((.034, .020, .036), .006, Matrix.Translation((-.6500, -.1080, .4060)), 3), rbox((.024, .010, .080), .004, Matrix.Translation((-.690, -.1120, .3700)), 2)), 'black')
mesh_object('Rear caliper bolts', merged(*[lathe(BOLT(.0068), 20, axis_frame(Vector((x, -.1160, z)), (0, -1, 0))) for x, z in ((-.708, .438), (-.672, .424))]), 'steel')
mesh_object('Rear brake hose', tube([Vector(p) for p in ((-.6500, -.1100, .4300), (-.6000, -.1180, .4500), (-.5400, -.1200, .4300), (-.4700, -.1220, .4100), (-.4000, -.1200, .3950), (-.3300, -.1200, .3700))], .0040, 6, n=10), 'rubber')
fp = Vector((-.4870, -.1120, .5890))
mesh_object('Fluid pot', lathe([(0, -.030), (.0120, -.030), (.0165, -.024), (.0165, .0120), (0, .0120)], 34, axis_frame(fp + Vector((0, 0, -.004)), (0, 0, 1))), 'fluid')
mesh_object('Fluid pot lid', lathe([(.0165, .010), (.0185, .012), (.0185, .0240), (.0170, .0260), (0, .0260)], 34, axis_frame(fp + Vector((0, 0, -.004)), (0, 0, 1))), 'black')
mesh_object('Fluid hose', merged(tube([fp + Vector((0, 0, -.030)), fp + Vector((.002, -.004, -.070)), Vector((-.4640, -.1200, .4700)), Vector((-.4000, -.1260, .4200)), Vector((-.3300, -.1260, .3700))], .0040, 6, n=8), bar(fp + Vector((.010, 0, 0)), fp + Vector((.042, .004, .004)), .014, .004, .001)), 'black')

# --- Engine ---
load_part('Engine case', ['iron'], keep=1.4)
rc = load_part('Clutch cover', ['engine'], keep=1.8)
lcov = load_part('Alternator cover', ['engine'], keep=1.8)
load_part('Starter cover', ['engine'], keep=1.8)
rtree, ltree = meets(rc), meets(lcov)


def seated(tree, X, Y, v, k, r, extra=.0002, d_y=.170):
    p = P(v, X, Y, k * d_y)
    hit, _, _, _ = tree.ray_cast(Vector((p.x, k * .4, p.z)), Vector((0, -k, 0)))
    y = hit.y if hit else k * .150
    return Vector((p.x, y + k * extra, p.z)), r


def wells(name, spots, k):
    """Deep bolt holes in a cover."""
    mesh_object(name, merged(*[lathe([(r, -.002), (r, .0004), (r * .62, .0004), (r * .6, .0010), (0, .0010)], 26, axis_frame(p, (0, k, 0))) for p, r in spots]), 'ink')


wells('Clutch cover holes', [seated(rtree, X, Y, 'R', -1, .0075) for X, Y in ((408.3, 317.6), (405, 332.5), (449.6, 321))], -1)
wells('Alternator cover holes', [seated(ltree, X, Y, 'L', 1, .0062) for X, Y in ((432.6, 311), (433.6, 323.6), (441.8, 338.2), (467, 316.6), (467.4, 337.6))], 1)
bp, _ = seated(rtree, 428.4, 309, 'R', -1, 1, 0)
nrm = rtree.ray_cast(Vector((bp.x, -.4, bp.z)), Vector((0, 1, 0)))[1]
f = axis_frame(bp + nrm * .0006, nrm)
mesh_object('Clutch badge', merged(lathe([(.0212, 0), (.0212, .0010), (.0240, .0010), (.0240, 0)], 60, f)), 'white')
wf = Matrix((Vector((1, 0, 0)), nrm.cross(Vector((1, 0, 0))).normalized(), nrm)).transposed().to_4x4()
wf.translation = bp + nrm * .0010
winged('Clutch badge wings', wf @ Matrix.Translation((0, .002, 0)), .84, 'white', .0008)
for sd, k, tree, cov, v, m0, m1 in (('R', -1, rtree, rc, 'R', (449, 325.6), (459.6, 324.6)), ('L', 1, ltree, lcov, 'L', (445.8, 325.2), (457, 324.4))):
    a, _ = seated(tree, *m0, v, k, 1)
    b, _ = seated(tree, *m1, v, k, 1)
    run = Vector((b.x - a.x, 0, b.z - a.z)).normalized()
    nn = Vector((0, k, 0))
    fr = Matrix((run, nn.cross(run), nn)).transposed().to_4x4()
    fr.translation = Vector(((a.x + b.x) / 2, k * .25, (a.z + b.z) / 2))
    conform(word('Engine name ' + sd, 'yezdi', (b - a).length, .0150, fr, 'white', .0005, .92, 'italic', .03), cov, (0, k, 0), .0003)
mesh_object('Engine rim bolts', merged(*[lathe(BOLT(.0055), 16, axis_frame(Vector((P('R', X, Y, -.13).x, -.1270, P('R', X, Y, -.13).z)), (0, -1, 0))) for X, Y in ((418, 300), (446, 301.6), (451, 303.6), (456.6, 305), (482, 325), (480, 341), (462, 344), (444, 345), (424, 343))]), 'engine')
mesh_object('Case lugs', merged(rod((-.020, -.100, .5100), (-.020, .120, .5100), .0110, 20), rod((.045, -.100, .5080), (.045, .120, .5080), .0100, 20), rod(P('L', 454, 308, .10), P('L', 454, 308, .150), .0120, 24), rod(P('L', 482, 307.6, .10), P('L', 482, 307.6, .150), .0100, 24)), 'iron')
# The cylinder leans forward a little; this frame stands along the bore.
bore = Matrix.Translation(Vector((.0420, 0, .6100))) @ Matrix.Rotation(radians(13.0), 4, 'Y')


def laid(build):
    return lambda bm: (build(bm), bmesh.ops.transform(bm, matrix=bore, verts=bm.verts))


fz = [.052 - .0115 * i for i in range(13)]
mesh_object('Cylinder fins', merged(*[laid(fin(-.0740, .0740 if i > 1 else .0300, z_, .0800 if i < 7 else .0760, .0040, .016)) for i, z_ in enumerate(fz)]), 'iron', sharp=30)


def edges_only(hx0, hx1, z_, hy, t, c_):
    def build(bm):
        fin(hx0, hx1, z_, hy, t, c_)(bm)
        bm.normal_update()
        bmesh.ops.delete(bm, geom=[q for q in bm.faces if abs(q.normal.z) > .5 or abs(q.normal.x) > .92], context='FACES')
        bmesh.ops.transform(bm, matrix=bore, verts=bm.verts)
    return build


mesh_object('Cylinder fin edges', merged(*[edges_only(-.0746, .0746 if i > 1 else .0306, z_, .0806, .0032, .016) for i, z_ in enumerate(fz[:7])]), 'steel', sharp=30)
mesh_object('Cylinder', merged(laid(rbox((.132, .136, .200), .012, Matrix.Translation((0, 0, -.030)), 3)), *[laid(rbox((.012, .156, .092), .003, Matrix.Translation((x_, 0, -.052)), 2)) for x_ in (-.040, 0, .036)]), 'iron')
hc = [(446, 247), (449, 241.4), (456, 238.6), (464, 238.8), (478, 241.6), (490, 246), (496, 252), (497, 262), (492, 269), (482, 268), (466, 264), (450, 260.6), (445, 256)]
mesh_object('Head cover', slab(soften(F.s('R', -.09, hc), .006), .0900, .1800, 1, .018), 'engine')
for sd, k in (('L', 1), ('R', -1)):
    ch = [(449.6, 247), (452.6, 242.8), (458, 241.4), (470, 243), (484, 247.2), (488.6, 252), (488.8, 263), (485, 266), (470, 263.6), (453, 260), (449, 255.6)]
    mesh_object('Head cover cap ' + sd, slab(soften(F.s('R', -.105, ch), .010), .1140, .0400, k, .008), 'engine')
    studs('Head cover bolts ' + sd, [(W_(k, X, Y, .1140), .0072) for X, Y in ((456.5, 248.4), (482.4, 253.6))], k, 'black')
    ib = [(420.4, 239.6), (431.6, 242), (434, 250), (441.6, 254.6), (442, 270.6), (434, 270.4), (428, 272.4), (410.6, 269.6), (412.6, 261)]
    mesh_object('Inlet cover ' + sd, slab(soften(F.s('R', -.105, ib), .005), .1130, .0300, k, .005), 'guard')
    skin('Inlet cover crease ' + sd, [F.s('R', -.112, [(413.6, 262), (442, 267.4), (442, 268.2), (413.4, 262.8)])], lambda x, z: .1134, .0008, k, 'ink')
    studs('Inlet cover bolts ' + sd, [(W_(k, X, Y, .1130), .0062) for X, Y in ((424, 258.3), (434.8, 261))], k, 'black')
    # Finned box behind the cylinder.
    gb = [(410, 290), (414, 281.4), (420, 279), (441.6, 280), (443, 303), (430, 304), (411.6, 305.4), (408.6, 300)]
    mesh_object('Finned box ' + sd, slab(soften(F.s('R', -.095, gb), .005), .0980, .0500, k, .005), 'iron')
    mesh_object('Finned box ribs ' + sd, merged(*[bar(W_(k, 411, 285.4 + 3.2 * i, .0985), W_(k, 441.6, 287.6 + 3.2 * i if i < 5 else 302, .0985), .0024, .0030, .0004, (0, k, 0)) for i in range(5)]), 'engine')
mesh_object('Inlet', merged(rod(P('R', 448, 262, 0), P('R', 414, 268, 0), .0290, 30), rod(P('R', 428, 262, -.080), P('R', 428, 262, .080), .0260, 30)), 'rubber')
mesh_object('Water hoses', merged(tube([Vector(p) for p in ((.0600, -.0900, .5250), (.1050, -.1080, .5080), (.1510, -.1240, .4980), (.1850, -.1260, .5200), (.1950, -.1250, .5700), (.1800, -.1100, .6200))], .0088, 6, n=16), tube([P('L', X, Y, y) for X, Y, y in ((452, 281, .080), (470, 279, .098), (486, 281, .104), (493, 290, .104), (497, 303, .098))], .0120, 6, n=18), tube([P('L', X, Y, y) for X, Y, y in ((398, 262, .080), (410, 276, .095), (415, 290, .1020), (416, 310, .1040), (420, 326, .100), (428, 338, .090))], .0115, 6, n=18)), 'rubber')
mesh_object('Wiring', merged(tube([W_(-1, X, Y, y) for X, Y, y in ((404, 262, .112), (403, 280, .114), (404, 296, .114), (412, 304, .112), (430, 300, .108))], .0050, 6, n=12), tube([W_(-1, X, Y, y) for X, Y, y in ((397, 300, .118), (380, 312, .122), (352, 321, .128))], .0050, 6, n=12), tube([P('L', X, Y, y) for X, Y, y in ((468, 236, .08), (480, 244, .096), (490, 262, .100), (498, 284, .110), (500, 302, .110))], .0056, 6, n=12), tube([P('R', X, Y, -.090) for X, Y in ((474, 238), (468, 234), (450, 233), (441, 238), (436, 246))], .0045, 6, n=12)), 'rubber')
# Belly pan.
pan_ = load_part('Belly pan', ['second'], keep=1.7)
for sd, k in (('L', 1), ('R', -1)):
    ptree = meets(pan_)
    spots = []
    for x, z in ((.182, .3550), (.020, .2550)):
        hit = ptree.ray_cast(Vector((x, k * .4, z)), Vector((0, -k, 0)))[0]
        spots.append((Vector((x, hit.y if hit else k * .133, z)), .0066))
    studs('Belly pan bolts ' + sd, spots, k, 'steel')
hit, nn, _, _ = ptree.ray_cast(Vector((.6, .054, .390)), Vector((-1, 0, 0)))
nn = Vector((nn.x, 0, nn.z)).normalized()
for sd, k in (('L', 1), ('R', -1)):
    mesh_object('Belly pan front bolt ' + sd, merged(lathe([(.0110, -.002), (.0110, .0008), (.0090, .0020), (0, .0020)], 30, axis_frame(Vector((hit.x, k * .054, hit.z)), nn)), lathe(BOLT(.0066, .001), 20, axis_frame(Vector((hit.x, k * .054, hit.z)), nn))), 'steel')
upp = Vector((-nn.z, 0, nn.x))
upp = upp if upp.z > 0 else -upp
hit = ptree.ray_cast(Vector((.6, 0, .3700)), Vector((-1, 0, 0)))[0]
fr = Matrix((upp.cross(nn), upp, nn)).transposed().to_4x4()
fr.translation = hit
flat_shape('Belly pan name', [[(a, b) for a, b in r] for s_ in maker((-.036, -.0080), (.030, -.0080), .0160) for r in s_], fr, .0004, .0014, 'second')
mesh_object('Belly pan lining', slab(F.s('R', -.05, [(484, 304), (500, 306), (508, 320), (505, 336), (499, 347), (491, 356), (480, 361), (446, 363), (446, 359), (476, 357), (490, 340)]), .0800, .1600, 1, .004), 'ink')
fl = [(485.4, 308), (491, 308.4), (489.4, 330), (485, 346), (478, 354.4), (470, 356.6), (452, 357), (446, 362), (440, 363), (444, 356), (468, 353), (479, 347), (484, 332)]
for sd, k in (('L', 1), ('R', -1)):
    mesh_object('Belly pan bracket ' + sd, slab(soften(F.s('R', -.12, fl), .003), .1210, .0040, k, .001), 'frame')

# --- Radiator ---
r1_, r0_ = Vector((.3050, 0, .7060)), Vector((.2300, 0, .4270))
rd = (r1_ - r0_).normalized()
rn = Vector((rd.z, 0, -rd.x))
rf = Matrix((Vector((0, 1, 0)), rn, rd)).transposed().to_4x4()
rf.translation = (r0_ + r1_) / 2 - rn * .016
RL = (r1_ - r0_).length
t1, t0 = RL / 2 - .042, -RL / 2 + .036
mid_, hh = (t1 + t0) / 2, t1 - t0
mesh_object('Radiator core', rbox((.176, .022, hh), .001, rf @ Matrix.Translation((0, 0, mid_))), 'ink')


def mesh_wire(bm):
    """Pressed grille over the core: upright strands that weave from side to side."""
    for n, y in enumerate(np.arange(-.0840, .0841, .0056)):
        zs = np.arange(t0 + .006, t1 - .005, .0062)
        pts = [rf @ Vector((y + (.0017 if i % 2 else -.0017), .0150, z)) for i, z in enumerate(zs)]
        for a, b in zip(pts, pts[1:]):
            bar(a, b + (b - a) * .08, .0019, .0014, 0, rn)(bm)


mesh_object('Radiator mesh', mesh_wire, 'mesh', sharp=30)
mesh_object('Radiator frame', merged(*[rbox((.014, .034, hh + .012), .003, rf @ Matrix.Translation((s_ * .0940, .001, mid_)), 2) for s_ in (1, -1)], rbox((.200, .034, .014), .003, rf @ Matrix.Translation((0, .001, t1)), 2), rbox((.200, .034, .014), .003, rf @ Matrix.Translation((0, .001, t0)), 2), *[rbox((.050, .006, .010), .002, rf @ Matrix.Translation((0, .0170, z_)), 2) for z_ in (t1 - .004, t0 + .002)]), 'black')
mesh_object('Radiator tanks', merged(rbox((.196, .046, .044), .010, rf @ Matrix.Translation((0, 0, RL / 2 - .022)), 4), rbox((.190, .046, .038), .010, rf @ Matrix.Translation((0, 0, -RL / 2 + .015)), 4), *[rbox((.026, .008, .040), .003, rf @ Matrix.Translation((.004, .0240, z_)), 2) for z_ in (RL / 2 - .020,)], rbox((.030, .006, .010), .002, rf @ Matrix.Translation((-.030, .0240, -RL / 2 + .028)), 2)), 'black')
mesh_object('Radiator ears', merged(*[lathe([(.0070, -.003), (.0140, -.003), (.0140, .003), (.0070, .003), (.0070, -.003)], 26, axis_frame(rf @ Vector((s_ * .108, .006, z_)), rn)) for s_ in (1, -1) for z_ in (t1 - .020, t0 + .030)]), 'black')
rc0 = rf @ Vector((-.066, -.004, RL / 2 - .006))
mesh_object('Radiator cap', merged(lathe([(.0170, -.010), (.0170, .008), (.0230, .010), (.0245, .014), (.0245, .024), (.0220, .027), (0, .028)], 40, axis_frame(rc0, rd))), 'black')
mesh_object('Radiator fan', merged(rod(rf @ Vector((0, -.018, .0)), rf @ Vector((0, -.040, .0)), .0720, 40), rbox((.150, .016, .200), .010, rf @ Matrix.Translation((0, -.020, 0)), 2)), 'matte')
mesh_object('Horn', lathe([(0, -.034), (.018, -.032), (.026, -.018), (.040, -.014), (.0430, -.007), (.0430, .004), (.0400, .0070), (.0340, .0070), (.0320, .0040), (.018, .0040), (0, .0070)], 50, axis_frame(Vector((.3340, .0200, .7720)), (1, 0, -.2))), 'black')
mesh_object('Horn stay', bar((.300, .020, .775), (.250, .020, .800), .030, .006, .001), 'black')

# --- Exhaust ---
pp = [Vector(p) for p in ((.1050, -.0300, .6050), (.1400, -.0420, .5900), (.1680, -.0600, .5500), (.1740, -.0760, .5000), (.1620, -.0800, .4300), (.1420, -.0800, .3600), (.1100, -.0820, .3100), (.0600, -.0900, .2760), (-.0100, -.1050, .2640), (-.0900, -.1300, .2620), (-.1600, -.1600, .2660), (-.2200, -.1900, .2730), (-.3000, -.2140, .2780), (-.3700, -.2280, .2830), (-.4150, -.2320, .2920), (-.4500, -.2310, .3080), (-.4820, -.2305, .3300))]
mesh_object('Exhaust pipe', tube(pp, .0205, 6, n=36), 'pipe')
gf = axis_frame(pp[1], pp[2] - pp[0])
mesh_object('Exhaust clamp', lathe([(.0205, -.022), (.0340, -.020), (.0360, -.014), (.0360, .004), (.0215, .010), (.0205, -.022)], 48, gf), 'iron')
hs_ = smooth_path([Vector(p) for p in ((-.2160, -.1880, .2720), (-.2600, -.2030, .2750), (-.3400, -.2220, .2800), (-.3980, -.2310, .2880))], 6)


def shield_(bm):
    """Three flat faces fold round the link pipe."""
    prof = [(-.030, .004), (-.030, .022), (-.020, .033), (.014, .034), (.027, .022), (.027, .004)]
    rows = []
    n = len(hs_)
    for i, p in enumerate(hs_):
        t = (hs_[min(i + 1, n - 1)] - hs_[max(i - 1, 0)]).normalized()
        o = Vector((0, -1, 0))
        o = (o - t * o.dot(t)).normalized()
        u = t.cross(o).normalized()
        u = u if u.z > 0 else -u
        rows.append([[p + u * a + o * b * e for a, b in prof] for e in (1, .93)])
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


mesh_object('Pipe shield', shield_, 'can', sharp=20)
studs('Pipe shield bolts', [(Vector((-.3480, -.2580, .2800)), .0070), (Vector((-.2280, -.2270, .2790)), .0070)], -1, 'black', washer='can')
can = load_part('Silencer', ['can'], keep=1.9)
sh_ = load_part('Silencer shield', ['can'], keep=1.7)
cd = Vector((F.CAN_D[0], 0, F.CAN_D[1]))
stree = meets(sh_)
spots = []
for x, z in ((-.635, .479), (-.488, .359)):
    hit = stree.ray_cast(Vector((x, -.5, z)), Vector((0, 1, 0)))[0]
    spots.append((Vector((x, (hit.y if hit else -.300) - .0006, z)), .0070))
studs('Silencer shield bolts', spots, -1, 'black', washer='can')
base = Vector((F.CAN_A[0], -.2420, F.CAN_A[1]))
side_v = Vector((-cd.z, 0, cd.x))
side_v = side_v if side_v.z > 0 else -side_v
f = axis_frame(base + side_v * .004 - cd * .0420, -cd)
mesh_object('Silencer outlet', lathe([(.0205, -.030), (.0205, .0040), (.0225, .0050), (.0225, -.002), (.0300, -.0040), (.0310, -.012)], 48, f), 'pipe')
mesh_object('Silencer outlet bore', lathe([(.0205, -.020), (0, -.020)], 32, f), 'ink')
q = base + cd * (F.CAN_LEN * .80) + side_v * .070
mesh_object('Silencer hanger', merged(bar(q + Vector((0, .020, -.010)), Vector((-.4420, -.2020, .4150)), .024, .008, .002, (0, 1, 0)), rod(q + Vector((0, .034, -.006)), q + Vector((0, .010, -.006)), .0120, 22)), 'black')
mesh_object('Exhaust hanger tube', tube([Vector(p) for p in ((-.4440, -.2010, .4100), (-.4250, -.2020, .3850), (-.3900, -.2020, .3600), (-.3500, -.1980, .3480), (-.3000, -.1700, .3460), (-.2800, -.1200, .3500))], .0078, 6, n=14), 'frame')

# --- Rests, pedals, stand ---
for sd, k in (('L', 1), ('R', -1)):
    hx = Vector((-.2600, k * .1500, .3360))
    mesh_object('Rider peg hanger ' + sd, merged(slab(soften(F.s('R', -.13, [(376, 334), (392, 332), (398, 342), (396, 354), (382, 356), (374, 348)]), .006), .1300, .0160, k, .004), bar(Vector((-.2300, k * .1260, .3360)), Vector((-.1920, k * .2060, .3370)), .030, .022, .005)), 'black')
    rp = Vector((-.1900, k * .2540, .3420))
    mesh_object('Rider peg ' + sd, merged(rbox((.046, .094, .012), .004, Matrix.Translation(rp + Vector((0, 0, -.006))), 3), *[rbox((.052, .0100, .014), .002, Matrix.Translation(rp + Vector((0, k * (-.036 + .0180 * i), .006)))) for i in range(5)], *[rbox((.0060, .092, .012), .001, Matrix.Translation(rp + Vector((dx, 0, .004)))) for dx in (-.0210, .0210)]), 'black')
pd = [Vector(p) for p in ((-.2500, -.1420, .3100), (-.2300, -.1620, .2960), (-.1900, -.1800, .2920), (-.1400, -.1950, .2980), (-.0900, -.2100, .3120))]
mesh_object('Brake pedal', merged(sweep(smooth_path(pd, 6), superellipse(.0050, .0090, 5, 16), (0, 0, 1)), rbox((.050, .040, .006), .002, Matrix.Translation((-.0850, -.2140, .3200)), 2), *[rbox((.050, .004, .010), .001, Matrix.Translation(Vector((-.0850, -.2140 + dy, .3240)))) for dy in (-.018, .018)], *[rbox((.0050, .040, .009), .001, Matrix.Translation(Vector((-.0850 + dx, -.2140, .3235)))) for dx in (-.022, -.007, .008, .022)]), 'black')
mesh_object('Brake pivot', rod((-.2500, -.1300, .3100), (-.2500, -.1500, .3100), .0160, 30), 'black')
mesh_object('Brake cylinder', merged(rod((-.2850, -.1360, .3500), (-.3000, -.1360, .4100), .0100, 20), rbox((.028, .020, .040), .004, Matrix.Translation((-.2900, -.1360, .3750)), 2)), 'black')
gl = [Vector(p) for p in ((-.2200, .1500, .3080), (-.1700, .1640, .2940), (-.1100, .1800, .2960), (-.0700, .1920, .3040))]
mesh_object('Gear lever', merged(tube(gl, .0062, 6, n=16), rod((-.2200, .1300, .3080), (-.2200, .1560, .3080), .0120, 26), rod((-.2150, .1500, .3100), (-.1500, .1420, .3600), .0048, 14)), 'black')
mesh_object('Gear pedal rubber', lathe([(.0075, 0), (.0115, .001)] + [(.0115 if i % 2 else .0098, .003 + i * .0032) for i in range(10)] + [(.0100, .038), (.0075, .040), (0, .040)], 24, axis_frame(gl[-1], (0, 1, .02))), 'rubber')
mesh_object('Side stand', merged(tube([Vector(p) for p in ((-.1900, .1000, .2660), (-.2500, .1180, .2600), (-.3400, .1400, .2560), (-.4300, .1560, .2560))], .0092, 5, n=16), rbox((.040, .030, .012), .004, Matrix.Translation((-.4380, .1600, .2540)), 2), rbox((.048, .028, .060), .008, Matrix.Translation((-.1880, .0960, .2820)), 3)), 'black')
under_ = [(376, 356), (396, 357), (401, 361.6), (399, 368), (390, 372), (384, 377), (372, 377.6), (367, 373), (369, 366), (373, 360)]
mesh_object('Under engine box', merged(slab(soften(F.s('R', 0, under_), .006), .0420, .0840, 1, .006), slab(F.s('R', 0, [(367, 372), (392, 369.6), (392, 372.4), (367, 375)]), .0500, .1000, 1, .002), rbox((.130, .150, .050), .012, Matrix.Translation((-.150, 0, .2760)), 3)), 'black')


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
bpy.ops.wm.save_as_mainfile(filepath=str(out / 'yezdi.blend'))
bpy.ops.export_scene.gltf(filepath=str(out / 'yezdi.glb'), export_format='GLB', export_apply=True,
                          export_yup=True, export_cameras=False, export_lights=False)
print('saved', out)
