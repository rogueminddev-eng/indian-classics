"""Assemble the Premier Padmini in BlenderCLI.

blender model/build.py PARTS_DIR OUT_DIR [decimate_ratio]

Loads the polygonised panels from mesh.py, adds the turned and boxed trim
(wheels, lamps, grille, mirrors, handles, wipers, cabin), sets the hinge and
axle pivots, checks door and wheel clearance with bl_shape.sweep, then saves
padmini.blend and exports padmini.glb.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cabin  # noqa: E402
import lids  # noqa: E402

args = sys.argv[sys.argv.index(__file__) + 1:] if __file__ in sys.argv else sys.argv[1:]
parts, out = Path(args[0]), Path(args[1])
ratio = float(args[2]) if len(args) > 2 else 1.0
out.mkdir(parents=True, exist_ok=True)
anchors = json.loads((parts / 'anchors.json').read_text())

AXLE_X, AXLE_Z, TRACK_Y = 1.17, .295, .615
AXLE_OFFSET = 0.  # matches field.AXLE_OFFSET
_XD, _XA = anchors['xmap']


def ax(xd):
    """Actual x of a design-space x (field.actual_x): the rear overhang is squeezed."""
    return float(np.interp(xd, _XD, _XA))


BUMPER_X, BUMPER_Z = {1: 1.770, -1: -2.062}, {1: .385, -1: .448}  # matches field.BUMPER (actual x)

for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob)
scene = bpy.context.scene
scene.unit_settings.system = 'METRIC'
car = bpy.data.collections.new('Padmini')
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
    'paint': material('Padmini paint', (.012, .012, .013), .0, .2, .9),
    'roof': material('Padmini roof paint', (.86, .50, .0), .0, .22, .85),
    'trim': material('Cabin trim', (.16, .15, .14), 0, .6),
    'seal': material('Window rubber', (.018, .018, .02), 0, .55),
    'chrome': material('Chrome', (.93, .93, .95), 1, .06),
    'black': material('Satin black', (.012, .012, .014), .2, .45),
    'glass': material('Glass', (.62, .70, .69), 0, .02, 0, .3, 1),
    'under': material('Underbody', (.02, .02, .022), 0, .8),
    'tyre': material('Tyre rubber', (.009, .009, .01), 0, .7),
    'wheel': material('Wheel silver', (.24, .25, .26), .5, .38),
    'lens': material('Headlamp glass', (.92, .94, .96), 0, .03, 0, .35, 1),
    'reflector': material('Reflector', (.95, .95, .95), 1, .12),
    'tail': material('Tail lamp', (.5, .012, .008), 0, .12, 0, 1, 0, .25),
    'amber': material('Indicator', (.92, .34, .01), 0, .14, 0, 1, 0, .2),
    'clear': material('Reversing lens', (.88, .87, .84), 0, .12, 0, 1, 0, .05),
    'ink': material('Plate lettering', (.02, .02, .025), 0, .5),
    'rib': material('Overrider rib', (.05, .05, .052), 0, .5),
    'seat': material('Seat vinyl', (.20, .035, .03), 0, .45),
    'floor': material('Floor rubber', (.055, .052, .048), 0, .85),
    'bakelite': material('Bakelite', (.03, .028, .025), .1, .3),
    'dial': material('Dial face', (.88, .86, .80), 0, .4),
    'plate': material('Number plate', (.85, .62, .02), 0, .35),
    'rubber': material('Bumper rubber', (.02, .02, .021), 0, .6),
}
M.update({
    'gauge': material('Gauge black', (.012, .012, .014), 0, .35),
    'marks': material('Dial marks', (.82, .82, .78), 0, .5),
    'needle': material('Dial needle', (.75, .06, .015), 0, .4),
    'pipe': material('Exhaust steel', (.20, .18, .165), .85, .48),
})
IDS = ['paint', 'trim', 'seal', 'chrome', 'black', 'glass']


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


def load_part(name, parent=None, sharp=38):
    d = np.load(parts / f'{name}.npz')
    v, f, m = d['v'], d['f'], d['m']
    field_n = d['n'] if 'n' in d.files else None
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(v))
    mesh.vertices.foreach_set('co', v.ravel())
    mesh.loops.add(f.size)
    mesh.loops.foreach_set('vertex_index', f.ravel())
    mesh.polygons.add(len(f))
    mesh.polygons.foreach_set('loop_start', np.arange(0, f.size, 3))
    mesh.update()
    a, b, c = m[f[:, 0]], m[f[:, 1]], m[f[:, 2]]
    if 'fm' in d.files:
        # mesh.py already cut the triangles along the material borders.
        fm = d['fm'].astype(int)
    else:
        fm = np.where((b == c) & (a != b), b, a)  # most common vertex class per triangle
    cen = v[f].mean(1)
    e1, e2 = v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]
    n = np.cross(e1, e2)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    ax = np.where(cen[:, 0] > AXLE_OFFSET, AXLE_X, -AXLE_X) + AXLE_OFFSET
    rx, rz = cen[:, 0] - ax, cen[:, 2] - .34
    d = np.hypot(rx, rz) + 1e-9
    inward = -(n[:, 0] * rx + n[:, 2] * rz) / d
    wheelhouse = (d < .43) & ((np.abs(cen[:, 1]) < .7) | (inward > .45))
    under = (fm == 0) & (n[:, 2] < -.55) & (cen[:, 2] < .52)   # true underbody only, not ledges under the lamps
    slots = [M[k] for k in IDS] + [M['roof'], M['under']]
    fm = np.where(under, 7, fm)
    used = sorted(set(fm.tolist()))
    for s in used:
        mesh.materials.append(slots[s])
    remap = np.zeros(8, int)
    remap[used] = np.arange(len(used))
    mesh.polygons.foreach_set('material_index', remap[fm])
    ob = bpy.data.objects.new(name, mesh)
    link(ob, parent)
    if ratio < 1 and len(f) > 20000:
        # Material borders and trim bands keep full resolution so edges stay clean.
        lo_c, hi_c = np.full(len(v), 99), np.full(len(v), -1)
        np.minimum.at(lo_c, f.ravel(), np.repeat(fm, 3))
        np.maximum.at(hi_c, f.ravel(), np.repeat(fm, 3))
        protect = lo_c != hi_c
        protect |= (m == 2) | (m == 3)
        # So do creases: shut lines, arch lips and lamp cut-outs fold if decimated.
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        owner = np.tile(np.arange(len(f)), 3)
        order = np.lexsort((e[:, 1], e[:, 0]))
        e, owner = e[order], owner[order]
        pair = np.flatnonzero((e[1:] == e[:-1]).all(1))
        crease = (n[owner[pair]] * n[owner[pair + 1]]).sum(1) < .82
        protect[e[pair[crease]].ravel()] = True
        group = ob.vertex_groups.new(name='decimate')
        free = np.flatnonzero(~protect).tolist()
        if free:
            group.add(free, 1.0, 'REPLACE')
        mod = ob.modifiers.new('Decimate', 'DECIMATE')
        mod.ratio = min(1, ratio * (2.4 if name.startswith(('Door', 'Bonnet', 'Tailgate', 'Boot')) else 1))
        mod.vertex_group = group.name
        mod.vertex_group_factor = 1.0
        mod.use_symmetry = bool(abs(cen[:, 1].mean()) < .1)
        mod.symmetry_axis = 'Y'
        bpy.context.view_layer.objects.active = ob
        with bpy.context.temp_override(object=ob, active_object=ob):
            bpy.ops.object.modifier_apply(modifier=mod.name)
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    sharpen(bm, sharp)
    bm.to_mesh(ob.data)
    bm.free()
    if field_n is not None:
        field_normals(ob.data, v, field_n)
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


# Panels from the field.
body = load_part('Body')
load_part('Glass', sharp=60)
x, y, z = anchors['bonnet_hinge'][:3]
bonnet = lids.hang(globals(), 'Bonnet', (x, 0, z + .002), -50, ['Bonnet'])
x, y, z = anchors['boot_hinge'][:3]
boot = lids.hang(globals(), 'Boot', (x, 0, z + .002), 52, ['Boot'])
# Bumper blades: a slim chrome bar swept along the plan line that mesh.py traced
# from the field (straight across the end, round the corners and a short way
# back along the sides), with a slightly bulging face and rounded ends.
for sx, key, nm in ((1, 'bumper_front', 'F'), (-1, 'bumper_rear', 'R')):
    path = [(x, y, BUMPER_Z[sx]) for x, y in anchors[key]]
    sect = [(sx * a, b) for a, b in superellipse(.022, .050, 3.0, 28, bulge=.004)]
    mesh_object('Bumper ' + nm, sweep(path, sect, (0, 0, 1), scale=end_taper(path, .03)), 'chrome', sharp=70)

hinges = {}
for name, key in (('Door FL', 'hinge_front'), ('Door FR', 'hinge_front'), ('Door RL', 'hinge_rear'), ('Door RR', 'hinge_rear')):
    x, y, z = anchors[key]
    side = 1 if name.endswith('L') else -1
    hinge = empty(name + ' hinge', (x - .004, side * (y + .014), z))
    hinges[name] = hinge
    load_part(name, hinge)
    load_part(name + ' glass', hinge, sharp=60)
    hx, hy, hz = anchors['handle_front' if name[5] == 'F' else 'handle_rear']
    mesh_object(name + ' handle', rbox((.115, .018, .022), .008, Matrix.Translation((hx, side * (hy + .007), hz))), 'chrome', hinge)
    mesh_object(name + ' button', lathe([(0, .0), (.008, 0), (.008, .006), (0, .007)], 20,
                                        axis_frame(Vector((hx - .052, side * (hy + .012), hz)), (0, side, 0))), 'chrome', hinge)

# Wheels: 5.20-14 cross-ply tyre, pressed-steel wheel and a broad domed chrome hub cap.
tyre = [(.18, -.058), (.21, -.068), (.255, -.067), (.278, -.06), (.29, -.05), (.295, -.038), (.295, -.024), (.2915, -.019),
        (.2915, -.013), (.295, -.008), (.295, 0), (.295, .008), (.2915, .013), (.2915, .019), (.295, .024), (.295, .038),
        (.29, .05), (.278, .06), (.255, .067), (.21, .068), (.18, .058)]


def treaded(profile, segments=240, frame=Matrix(), blocks=44, depth=.004):
    """Lathe the tyre, cutting chevron grooves across the tread."""
    def build(bm):
        rings = []
        for r, a in profile:
            ring = []
            for i in range(segments):
                t = 2 * pi * i / segments
                rr = r
                if r > .2935 and abs(a) < .045:
                    g = sin(blocks * t + 30 * abs(a) + (1.3 if a > 0 else 0))
                    k = min(1, max(0, (g - .35) / .4))
                    rr = r - depth * k * k * (3 - 2 * k)
                ring.append(bm.verts.new(frame @ Vector((rr * cos(t), rr * sin(t), a))))
            rings.append(ring)
        for k in range(len(rings) - 1):
            for i in range(segments):
                j = (i + 1) % segments
                bm.faces.new((rings[k][i], rings[k][j], rings[k + 1][j], rings[k + 1][i]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return build


# Pressed-steel wheel: a rim, a flat ring pierced by eight slots, and a domed chrome cap in the middle.
wheel = [(.177, .062), (.175, .054), (.166, .049), (.158, .046), (.152, .039), (.147, .036), (.108, .036), (.1, .034), (.0, .034)]
cap = [(.096, .035), (.098, .041), (.094, .051), (.082, .06), (.062, .067), (.036, .072), (.016, .0735), (0, .074)]


def slots(frame, n=8, r=.128, a=.0362):
    """Dark oblong slots round the wheel's flat ring (drawn as inlays a hair proud of the steel)."""
    out = []
    for k in range(n):
        t = 2 * pi * (k + .5) / n
        f = frame @ Matrix.Rotation(t, 4, 'Z') @ Matrix.Translation((r, 0, a)) @ Matrix.Rotation(-pi / 2, 4, 'Y')
        out.append(prism([(b, c) for c, b in stadium(.017, .042)], .0012, f, 0))
    return merged(*out)
for name, sx, sy in (('FL', 1, 1), ('FR', 1, -1), ('RL', -1, 1), ('RR', -1, -1)):
    axle = empty('Axle ' + name, (sx * AXLE_X + AXLE_OFFSET, sy * TRACK_Y, AXLE_Z))
    frame = axis_frame(axle.location, (0, sy, 0), (1, 0, 0))
    mesh_object('Tyre ' + name, treaded(tyre, 240, frame), 'tyre', axle, sharp=50)
    mesh_object('Wheel ' + name, lathe(wheel, 64, frame), 'wheel', axle)
    mesh_object('Hub cap ' + name, lathe(cap, 72, frame), 'chrome', axle)
    mesh_object('Wheel slots ' + name, slots(frame), 'tyre', axle)

LAMP_X, LAMP_Y, LAMP_Z = 1.775, .53, .784            # matches field.py
TAIL_X, TAIL_Y, TAIL_Z = ax(-2.045), .558, .785    # field.TAIL_* in actual x
for sy in (1, -1):
    s = 'L' if sy > 0 else 'R'
    # Headlamps: 7 inch lamps in chrome rims at the ends of the wing nacelles.
    f = axis_frame(Vector((LAMP_X - .016, sy * LAMP_Y, LAMP_Z)), (1, 0, 0))
    mesh_object('Headlamp bezel ' + s, lathe([(.092, -.004), (.098, -.004), (.1, .008), (.102, .018), (.106, .025), (.107, .031),
                                               (.104, .036), (.096, .038), (.089, .034), (.086, .028)], 72, f), 'chrome')
    mesh_object('Headlamp reflector ' + s, lathe([(.086, .028), (.070, .014), (.045, .004), (.02, .0005), (0, .0002)], 48, f), 'reflector')
    mesh_object('Headlamp bulb ' + s, lathe([(.0125, .0005), (.0125, .016), (.0105, .021), (.005, .0245), (0, .025)], 28, f), 'reflector')
    mesh_object('Headlamp lens ' + s, lathe([(.087, .028), (.082, .037), (.064, .045), (.034, .05), (0, .051)], 64, f), 'lens')
    # Indicators: amber capsules standing out of the front panel in chrome cups, under the headlamps.
    x, y, z = anchors['indicator']
    mesh_object('Indicator bezel ' + s, rbox((.05, .092, .058), .026, Matrix.Translation((x + .008, sy * y, z))), 'chrome')
    mesh_object('Indicator ' + s, rbox((.03, .074, .043), .02, Matrix.Translation((x + .028, sy * y, z))), 'amber')
    # Round amber repeater in a chrome ring on the side of each front wing.
    x, y, z = anchors['repeater']
    nx, ny, nz = anchors['repeater_n']
    f = axis_frame(Vector((x, sy * y, z)), (nx, sy * ny, nz))
    mesh_object('Repeater ring ' + s, lathe([(.016, -.004), (.0225, 0), (.0235, .006), (.021, .010), (.016, .009)], 40, f), 'chrome')
    mesh_object('Repeater ' + s, lathe([(.0165, .008), (.013, .015), (.006, .019), (0, .02)], 32, f), 'amber')
    # Tail lamps: upright ovals on the ends of the rear wing fins, amber over red, in chrome rims.
    # Slim and tall, they stand out behind the fin tips like bullets.
    f = face_frame(Vector((TAIL_X - .006, sy * TAIL_Y, TAIL_Z)), (-1, 0, 0))
    mesh_object('Tail bezel ' + s, prism(oval(.048, .126, n=48), .03, f, .008), 'chrome')
    g = face_frame(Vector((TAIL_X - .02, sy * TAIL_Y, TAIL_Z)), (-1, 0, 0))
    mesh_object('Tail indicator ' + s, prism(oval(.041, .109, -.012, 1, n=48), .034, g, .014), 'amber')
    mesh_object('Tail lamp ' + s, prism(oval(.041, .109, -1, -.02, n=48), .034, g, .014), 'tail')
    # Reversing lamp: a small round lens in the end panel below.
    x, y, z = anchors['reverse']
    f = axis_frame(Vector((x, sy * y, z)), (-1, 0, 0))
    mesh_object('Reversing rim ' + s, lathe([(.026, -.004), (.032, 0), (.034, .008), (.03, .012), (.025, .01)], 40, f), 'chrome')
    mesh_object('Reversing lamp ' + s, lathe([(.026, .009), (.02, .014), (0, .016)], 40, f), 'clear')
    # Round chrome mirror on the front door's leading corner; it swings with the door.
    x, y, z = anchors['mirror']
    door = hinges['Door F' + s]
    mesh_object('Mirror arm ' + s, merged(bar((x, sy * (y - .006), z + .005), (x - .01, sy * (y + .06), z + .08), .018, .014, .006)),
                'chrome', door)
    head = axis_frame(Vector((x - .02, sy * (y + .07), z + .1)), (-1, sy * .25, 0))
    mesh_object('Mirror ' + s, lathe([(0, .028), (.03, .026), (.05, .018), (.058, .006), (.058, -.004), (.052, -.008)], 48, head), 'chrome', door)
    mesh_object('Mirror glass ' + s, lathe([(.051, -.007), (.03, -.0085), (0, -.009)], 48, head), 'reflector', door)
    # Wiper arm parked along the base of the windscreen.
    ends = [Vector(anchors['wiper'][i]) + Vector((.012, 0, .006)) for i in ((0, 1) if sy > 0 else (2, 3))]
    mid, d = (ends[0] + ends[1]) / 2, ends[1] - ends[0]
    arm = Matrix.Translation(mid) @ Matrix.Rotation(-d.to_2d().angle_signed(Vector((0, 1))), 4, 'Z') @ Matrix.Rotation(radians(-40), 4, 'Y')
    mesh_object('Wiper ' + s, rbox((.012, d.length, .008), .003, arm), 'black')

# Grille: a wide rectangle of fine chrome bars, horizontals over thinner uprights,
# in a chrome surround, set back in the opening between the lamps.
GY, GZ0, GZ1, GR, NOSE_X = .402, .538, .768, .03, 1.765   # matches field.py
GF = NOSE_X - .028


def gx(y, dx=0.):
    return GF - .009 * (y / GY) ** 2 + dx


# An egg-crate of square cells about 2.6 cm across, bars of equal depth both ways.
rails = [sweep([(gx(y, -.008), y, zr) for y in np.linspace(-GY + .01, GY - .01, 48)], superellipse(.0026, .0095, 4, 12), (1, 0, 0))
         for zr in np.linspace(GZ0 + .022, GZ1 - .022, 9)]
mesh_object('Grille bars', merged(*rails), 'chrome')
ups = [sweep([(gx(yb, -.008), yb, z) for z in np.linspace(GZ0 + .01, GZ1 - .01, 6)], superellipse(.0026, .0095, 4, 10), (1, 0, 0))
       for yb in np.linspace(-GY + .022, GY - .022, 31) if abs(yb) > .012]
mesh_object('Grille uprights', merged(*ups), 'chrome')
mesh_object('Grille centre bar', sweep([(gx(0, -.002), 0, z) for z in np.linspace(GZ0 + .01, GZ1 - .01, 6)],
                                       superellipse(.007, .011, 3, 14), (1, 0, 0)), 'chrome')
mesh_object('Grille surround', sweep([(gx(y, .004), y, z) for y, z in rounded_rect(GY + .006, GZ0 - .006, GZ1 + .006, GR + .006)],
                                     superellipse(.012, .011, 3.4, 20), (1, 0, 0), closed=True), 'chrome', sharp=70)
badge = axis_frame(Vector((gx(0, .006), 0, .66)), (1, 0, 0))
mesh_object('Grille badge', lathe([(0, .012), (.028, .011), (.034, .006), (.035, -.002), (.03, -.004)], 40, badge), 'chrome')
mesh_object('Grille badge centre', lathe([(0, .0128), (.022, .0118), (.0225, .011)], 40, badge), 'tail')

# Chrome strip along the side crease, in four pieces: front wing, both doors, rear wing.
for key, door in (('strip_wing_f', None), ('strip_door_f', 'Door F'), ('strip_door_r', 'Door R'), ('strip_wing_r', None)):
    g = anchors[key]
    for sy, nm in ((1, 'L'), (-1, 'R')):
        pts = smooth_path([Vector((p[0], sy * p[1], p[2])) + Vector((p[3], sy * p[4], p[5])) * .0015 for p in g], 2)
        mesh_object(f'Side strip {key[6:]} {nm}', sweep(pts, superellipse(.0045, .0068, 3, 14), (0, 0, 1), scale=end_taper(pts, .01)),
                    'chrome', hinges[door + nm] if door else None, sharp=70)

# Chrome mouldings along the bottom of the doors.
for key, door in (('sill_front', 'Door F'), ('sill_rear', 'Door R')):
    g = anchors[key]
    for sy, nm in ((1, 'L'), (-1, 'R')):
        pts = [Vector((p[0], sy * p[1], p[2])) + Vector((0, sy * p[4], p[5])) * .003 for p in g]
        upv = [Vector((0, sy * p[4], p[5])) for p in g]
        pts, upv = smooth_path(pts, 3), smooth_path(upv, 3)
        mesh_object(f'Sill moulding {door[-1]}{nm}', sweep(pts, superellipse(.007, .0035, 3, 16), upv, scale=end_taper(pts, .012)),
                    'chrome', hinges[door + nm], sharp=70)

# Rain gutters: a small drip rail where the cabin side turns into the roof.
g = anchors['gutter']
for sy, nm in ((1, 'L'), (-1, 'R')):
    pts = smooth_path([Vector((p[0], sy * p[1], p[2])) + Vector((0, sy * p[4], p[5])) * .008 for p in g], 3)
    upv = smooth_path([Vector((0, sy * p[4], p[5])) for p in g], 3)
    mesh_object('Rain gutter ' + nm, sweep(pts, superellipse(.0055, .004, 3, 16), upv, scale=end_taper(pts, .02)), 'chrome', sharp=70)

# Louvred vent panels on the C-pillars: bright slats between two rails.
for sy, nm in ((1, 'L'), (-1, 'R')):
    rows = [[Vector((p[0], sy * p[1], p[2])) + Vector((p[3], sy * p[4], p[5])) * .002 for p in row] for row in anchors['louvre']]
    nrm = [Vector((row[0][3], sy * row[0][4], row[0][5])) for row in anchors['louvre']]
    slats = [bar(a, b, .02, .004, .0015, n) for (a, b), n in zip(rows, nrm)]
    rails = [sweep(smooth_path([r[k] for r in rows], 3), superellipse(.004, .004, 3, 10), (1, 0, 0)) for k in (0, 1)]
    mesh_object('C-pillar louvres ' + nm, merged(*slats, *rails), 'chrome')

# Fuel filler lock on the left rear wing's flap.
x, y, z = anchors['flap']
mesh_object('Fuel flap lock', lathe([(0, .004), (.008, .0035), (.0085, 0)], 20, axis_frame(Vector((x - .036, y, z - .016)), anchors['flap_n'])), 'chrome')

# Overriders: tall chrome posts on both bumpers with black rubber faces.
for sx, nm, oy0 in ((1, 'front', .385), (-1, 'rear', .41)):
    face = BUMPER_X[sx] + sx * .022
    for oy in (oy0, -oy0):
        # A flared horn: broad across the bar, narrowing to a rounded tip above and below it.
        zs = np.linspace(-.112, .112, 23)
        fat = [max(.12, (1 - abs(q / .1125) ** 2.6) ** .5 * (1 - .22 * max(q, 0) / .112)) for q in zs]
        horn = [(face + sx * (-.008 - .012 * (q / .112) ** 2), oy, BUMPER_Z[sx] + .015 + q) for q in zs]
        tag = f'Overrider {nm} {"L" if oy > 0 else "R"}'
        mesh_object(tag, sweep(horn, superellipse(.034, .04, 2.6, 28), (1, 0, 0), scale=[(k, k ** .5) for k in fat]), 'chrome', sharp=70)
        mesh_object(tag + ' pad', rbox((.010, .030, .13), .006, Matrix.Translation((face + sx * .026, oy, BUMPER_Z[sx] + .015))), 'rubber')

# Number plates, yellow for a commercial taxi: one under the front bar, a
# two-line plate on the boot's end panel under a chrome lamp hood.
fz = BUMPER_Z[1] - .042 - .066
fx = BUMPER_X[1] - .012
f = axis_frame(Vector((fx, 0, fz)), (1, 0, 0))
mesh_object('Plate front', rbox((.006, .5, .12), .006, Matrix.Translation((fx, 0, fz))), 'plate')
mesh_object('Plate front rim', rbox((.004, .515, .135), .007, Matrix.Translation((fx - .003, 0, fz))), 'black')
text_object('Plate front text', 'MH 01 T 1964', .07, f @ Matrix.Translation((0, -.004, .0045)), 'ink')
x, y, z = anchors['plate_rear']
nx, ny, nz = anchors['plate_rear_n']
f = axis_frame(Vector((x, 0, z)), (nx, 0, nz))
g = face_frame(Vector((x, 0, z)), (nx, 0, nz))
mesh_object('Plate rear rim', prism([(-.178, -.105), (.178, -.105), (.178, .105), (-.178, .105)], .012, g @ Matrix.Translation((.006, 0, 0)), .006), 'black')
mesh_object('Plate rear', prism([(-.17, -.097), (.17, -.097), (.17, .097), (-.17, .097)], .008, g @ Matrix.Translation((.009, 0, 0)), .004), 'plate')
text_object('Plate rear text top', 'MH 01', .078, f @ Matrix.Translation((0, .042, .0095)), 'ink')
text_object('Plate rear text bottom', 'T 1964', .078, f @ Matrix.Translation((0, -.044, .0095)), 'ink')
# Two chrome torpedoes point outward from the top of the plate and light it.
for sy, s in ((1, 'L'), (-1, 'R')):
    tip = axis_frame(Vector((x - .012, sy * .15, z + .064)), (.03, sy, -.02))
    mesh_object('Plate lamp ' + s, lathe([(0, -.004), (.02, -.002), (.026, .006), (.0275, .03), (.026, .07), (.022, .115), (.0155, .16),
                                          (.008, .2), (.003, .216), (0, .218)], 40, tip), 'chrome')
script = axis_frame(Vector((x + .0005, -.3, z - .045)), (nx, 0, nz))
text_object('Boot script', 'Premier', .05, script, 'chrome', depth=.0018)

# Cabin: floor, two bench seats, dashboard and a right-hand-drive wheel.
mesh_object('Floor', rbox((1.75, .98, .03), .01, Matrix.Translation((-.27, 0, .32))), 'floor')
for name, cx, w in (('Front bench', .0, .98), ('Rear bench', -.74, .98)):
    mesh_object(name + ' cushion', rbox((.46, w, .14), .05, Matrix.Translation((cx, 0, .54))), 'seat')
    mesh_object(name + ' base', rbox((.4, w - .06, .18), .02, Matrix.Translation((cx, 0, .41))), 'floor')
    back = Matrix.Translation((cx - .25, 0, .82)) @ Matrix.Rotation(radians(-14), 4, 'Y')
    mesh_object(name + ' back', rbox((.12, w, .46), .05, back), 'seat')
mesh_object('Parcel shelf', rbox((.16, .94, .02), .005, Matrix.Translation((-1.09, 0, .955))), 'trim')
mesh_object('Dashboard', rbox((.18, 1.08, .14), .04, Matrix.Translation((.63, 0, .95))), 'paint')
mesh_object('Dash top', rbox((.2, 1.08, .03), .012, Matrix.Translation((.635, 0, 1.025))), 'black')
dial = axis_frame(Vector((.537, -.33, .965)), (-1, 0, 0))
steer = axis_frame(Vector((.39, -.33, .97)), (-cos(radians(32)), 0, sin(radians(32))))
rim = [(.19 + .011 * cos(2 * pi * k / 16), .011 * sin(2 * pi * k / 16)) for k in range(17)]
mesh_object('Steering wheel', lathe(rim, 72, steer), 'bakelite')
mesh_object('Steering hub', lathe([(0, .03), (.03, .028), (.04, .0), (.022, -.03)], 32, steer), 'bakelite')
for t in (pi * .5, pi * 1.5):
    sp = steer @ Matrix.Rotation(t, 4, 'Z') @ Matrix.Translation((.105, 0, 0))
    mesh_object(f'Steering spoke {t:.1f}', rbox((.17, .02, .008), .004, sp), 'bakelite')
col_start = steer @ Vector((0, 0, -.03))
mesh_object('Steering column', lathe([(.022, 0), (.022, .28), (0, .28)], 24, axis_frame(col_start, (1, 0, -.62))), 'bakelite')


# Moulded rubber seals round the windscreen and rear window, covering the cut edges inside and out.
seals = json.loads((parts / 'seals.json').read_text())
for key, nm in (('screen', 'Windscreen seal'), ('backlight', 'Rear window seal')):
    q = seals[key]
    ups = [Vector(a[3:6]) for a in q]
    mesh_object(nm, sweep([Vector(a[:3]) + n * .0005 for a, n in zip(q, ups)], superellipse(1, .0036, 2.6, 14), ups, closed=True, scale=[(a[6], 1) for a in q]), 'seal', sharp=70)
    mesh_object(nm + ' inner', sweep([Vector(a[7:10]) for a in q], superellipse(1, .0050, 2.6, 12), ups, closed=True, scale=[(a[10], 1) for a in q]), 'seal', sharp=70)

bpy.context.view_layer.update()

def under_y(x, y):
    """Lowest skin above the ground at (x, y)."""
    hit = cabin.tree('Body').ray_cast(Vector((x, y, -.1)), Vector((0, 0, 1)))[0]
    return hit.z if hit else .32


def tail_pipe(name, y, x0, x1, r=.019, drop=.030):
    """Exhaust tail pipe slung under the floor, with its hanger, turned slightly down at the end."""
    lift = lambda a, b: min(under_y(x, y) for x in np.linspace(a, b, 7)) - r - drop * .4
    xm = x0 + (x1 - x0) * .55
    z0, z = lift(x0, xm), lift(xm, x1 + .10)      # low under the floor, then up to the tail panel's edge
    path = smooth_path([(x0, y, z0), (xm, y, z0), (xm + (x1 - xm) * .45, y, max(z0, z)), (x1 + .06, y, z), (x1, y, z - .010)], 6)
    mesh_object(name, sweep(path, superellipse(r, r, 2, 24), (0, 0, 1)), 'pipe')
    mesh_object(name + ' bore', lathe([(0, 0), (r * .84, 0)], 24, axis_frame(path[-1] + (path[-1] - path[-2]).normalized() * .0006, path[-1] - path[-2])), 'black')
    top = under_y(x1 + .12, y)
    mesh_object(name + ' hanger', merged(bar((x1 + .12, y, z + r - .004), (x1 + .12, y, top + .006), .022, .006, .002, (1, 0, 0))), 'rubber')


# Black instrument binnacle with three dials, as in the later cars.
mesh_object('Instrument binnacle', rbox((.075, .315, .128), .030, Matrix.Translation((.548, -.33, .978)) @ Matrix.Rotation(radians(6), 4, 'Y'), 5), 'black')
face = axis_frame(Vector((.5085, -.33, .980)), (-cos(radians(6)), 0, sin(radians(6))))
cabin.gauge(globals(), 'Speedometer', face, .050, 160, 20, unit='km/h')
cabin.gauge(globals(), 'Fuel gauge', face @ Matrix.Translation((-.098, 0, 0)), .031, 4, 1, .8, labels=['E', '', '1/2', '', 'F'], sweep=200)
cabin.gauge(globals(), 'Temperature gauge', face @ Matrix.Translation((.098, 0, 0)), .031, 4, 1, 1.4, labels=['C', '', '', '', 'H'], sweep=200)
mesh_object('Glovebox outline', sweep([Vector((.5385, y, z)) for y, z in ((.14, .912), (.14, .985), (.16, 1.000), (.44, 1.000), (.46, .985), (.46, .912), (.44, .900), (.16, .900))], superellipse(.0016, .0012, 2, 8), (-1, 0, 0), closed=True), 'black')
mesh_object('Glovebox lock', lathe([(.009, 0), (.009, .004), (.006, .007), (0, .0075)], 20, axis_frame(Vector((.5405, .30, .978)), (-1, 0, 0))), 'chrome')
mesh_object('Dash switches', merged(*[lathe([(.0070, 0), (.0080, .004), (.0045, .006), (.0045, .013), (.0085, .016), (.0085, .022), (0, .024)], 18, axis_frame(Vector((.5415, y, z)), (-1, 0, 0))) for y, z in ((-.10, .975), (-.10, .930), (-.06, .930))]), 'chrome')
cabin.fit(globals(), steer, .335, .605, .830, .98, .53, -.33, column=(.23, .15), mirror=(.352, 0, 1.335))
tail_pipe('Exhaust', -.27, -1.45, BUMPER_X[-1] - .010, r=.017)

bpy.context.view_layer.update()

# What is fixed to the boot lid opens with it; an engine bay and carpet lie under the lids.
lids.ride(boot, 'Plate rear*', 'Plate lamp*', 'Boot script')
lids.engine(globals(), bonnet, .86, 1.55, .30, .40, kind='inline', size=(.48, .28, .40))
lids.boot_floor(globals(), -1.18, -1.90, .46, .48)
bpy.context.view_layer.update()
# Clearance checks with BlenderCLI's assembly tools.
report = {}
try:
    import bl_shape as shape
    for name, hinge in hinges.items():
        side = 1 if name.endswith('L') else -1
        r = shape.sweep(pivot=hinge.name, axis=[0, 0, 1], angles=[-side * a for a in range(0, 66, 5)], minimum=.0015)
        report[name] = {k: r.get(k) for k in ('ok', 'failures')}
        if not r.get('ok'):
            report[name]['contacts'] = r.get('contacts', [])[:4]
    for name in ('Axle FL', 'Axle RL'):
        r = shape.sweep(pivot=name, axis=[0, 1, 0], angles=list(range(0, 360, 30)), minimum=.005)
        report[name] = {k: r.get(k) for k in ('ok', 'failures')}
        if not r.get('ok'):
            report[name]['contacts'] = r.get('contacts', [])[:4]
except Exception as exc:  # report and continue: the asset is still useful
    report['error'] = repr(exc)
report.update(lids.check(globals(), [bonnet, boot]))
print('CLEARANCE', json.dumps(report))
(out / 'clearance.json').write_text(json.dumps(report, indent=1))

tris = sum(len(o.data.polygons) for o in car.objects if o.type == 'MESH')
print('TRIANGLES', tris, 'OBJECTS', len(car.objects))
bpy.ops.wm.save_as_mainfile(filepath=str(out / 'padmini.blend'))
bpy.ops.export_scene.gltf(filepath=str(out / 'padmini.glb'), export_format='GLB', export_apply=True,
                          export_yup=True, export_cameras=False, export_lights=False)
print('saved', out)
