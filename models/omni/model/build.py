"""Assemble the Maruti Omni in BlenderCLI.

blender model/build.py PARTS_DIR OUT_DIR [decimate_ratio]

Loads the polygonised panels from mesh.py, adds the turned and boxed trim
(wheels, lamps, grille, bumpers, mirrors, handles, wipers, cabin), sets the hinge and
axle pivots, checks door and wheel clearance with bl_shape.sweep, then saves
omni.blend and exports omni.glb.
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

AXLE_X, AXLE_Z, TRACK_Y = .920, (.256, .256), (.6025, .600)   # front, rear
AXLE_OFFSET = 0.


for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob)
scene = bpy.context.scene
scene.unit_settings.system = 'METRIC'
car = bpy.data.collections.new('Omni')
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
    'paint': material('Omni paint', (.80, .80, .77), .0, .30, .8),
    'roof': material('Omni roof paint', (.80, .80, .77), .0, .32, .8),
    'trim': material('Cabin trim', (.16, .15, .14), 0, .6),
    'seal': material('Window rubber', (.018, .018, .02), 0, .55),
    'chrome': material('Chrome', (.93, .93, .95), 1, .06),
    'black': material('Satin black', (.012, .012, .014), .2, .45),
    'glass': material('Glass', (.62, .70, .69), 0, .02, 0, .3, 1),
    'under': material('Underbody', (.02, .02, .022), 0, .8),
    'tyre': material('Tyre rubber', (.009, .009, .01), 0, .7),
    'wheel': material('Wheel silver', (.42, .43, .44), .7, .36),
    'lens': material('Headlamp glass', (.92, .94, .96), 0, .03, 0, .35, 1),
    'lampglass': material('Headlamp', (.60, .63, .66), .75, .20, .8, 1, 0, .05),
    'badge': material('Badge metal', (.72, .66, .55), .7, .3),
    'reflector': material('Reflector', (.95, .95, .95), 1, .22),
    'tail': material('Tail lamp', (.36, .006, .005), 0, .12, 0, 1, 0, .1),
    'amber': material('Indicator', (.85, .20, .004), 0, .14, 0, 1, 0, .1),
    'clear': material('Reversing lens', (.88, .87, .84), 0, .12, 0, 1, 0, .05),
    'ink': material('Plate lettering', (.02, .02, .025), 0, .5),
    'rib': material('Overrider rib', (.05, .05, .052), 0, .5),
    'seat': material('Seat vinyl', (.20, .035, .03), 0, .45),
    'floor': material('Floor rubber', (.055, .052, .048), 0, .85),
    'bakelite': material('Bakelite', (.03, .028, .025), .1, .3),
    'dial': material('Dial face', (.88, .86, .80), 0, .4),
    'plate': material('Number plate', (.92, .92, .90), 0, .35),
    'rubber': material('Bumper plastic', (.026, .026, .028), 0, .5),
    'seat_cloth': material('Seat cloth', (.06, .06, .07), 0, .9),
    'dash': material('Dash plastic', (.035, .035, .038), 0, .7),
    'surround': material('Lamp surround', (.085, .083, .080), 0, .5),
    'lamp_red': material('Tail lamp red', (.55, .01, .01), 0, .15, 0, 1, 0, .2),
}
M.update({
    'gauge': material('Gauge black', (.012, .012, .014), 0, .35),
    'marks': material('Dial marks', (.82, .82, .78), 0, .5),
    'needle': material('Dial needle', (.75, .06, .015), 0, .4),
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


def load_part(name, parent=None, sharp=38, swap={}):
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
    rx, rz = cen[:, 0] - ax, cen[:, 2] - .285
    d = np.hypot(rx, rz) + 1e-9
    inward = -(n[:, 0] * rx + n[:, 2] * rz) / d
    wheelhouse = (d < .40) & ((np.abs(cen[:, 1]) < .64) | (inward > .45))
    under = (fm == 0) & (n[:, 2] < -.55) & (cen[:, 2] < .45)   # true underbody only, not ledges under the lamps
    slots = [M[swap.get(k, k)] for k in IDS] + [M['roof'], M['amber'], M['lampglass'], M['tail'], M['black'], M['under'], M['surround'], M['rubber'], M['clear']]
    fm = np.where(under, 11, fm)
    used = sorted(set(fm.tolist()))
    for s in used:
        mesh.materials.append(slots[s])
    remap = np.zeros(15, int)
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
        # The hidden inner skin needs none of that.
        hidden = lo_c == 1
        hidden &= hi_c == 1
        protect[hidden] = False
        # And a narrow band beside them, so tilted edge normals never spread over long triangles.
        for _ in range(1):
            grow = protect[f].any(1)
            protect[f[grow].ravel()] = True
        group = ob.vertex_groups.new(name='decimate')
        free = np.flatnonzero(~protect).tolist()
        if free:
            group.add(free, 1.0, 'REPLACE')
        mod = ob.modifiers.new('Decimate', 'DECIMATE')
        kept = int(protect[f].any(1).sum())
        # The budget applies to the open panels only; the protected bands stay as they are.
        mod.ratio = min(1, (kept + (len(f) - kept) * ratio * (4 if name.endswith('lass') else 1.6 if name.startswith(('Door', 'Bonnet', 'Tailgate', 'Boot')) else 1)) / len(f))
        print('PART', name, 'faces', len(f), 'kept', kept, 'ratio', round(mod.ratio, 3))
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
load_part('Body')
load_part('Glass', sharp=60)
x, y, z = anchors['tailgate_hinge'][:3]
tailgate = lids.hang(globals(), 'Tailgate', (x - .002, 0, z), 80, ['Tailgate', 'Tailgate glass'])
load_part('Bumper front')
load_part('Bumper rear')
hinges = {}
for name in ('Door FL', 'Door FR', 'Door RL', 'Door RR'):
    front, side = name[5] == 'F', 1 if name.endswith('L') else -1
    if front:
        x, y, z = anchors['hinge_front'][:3]
        hinge = hinges[name] = empty(name + ' hinge', (x - .004, side * (y + .012), z))
    else:   # the rear doors slide back along the rail: this node is moved, not turned
        hinge = hinges[name] = empty(name + ' hinge', (-.553, side * .705, .834))
    load_part(name, hinge)
    load_part(name + ' glass', hinge, sharp=60)
    hx, hy, hz, nx, ny, nz = anchors['handle_front' if front else 'handle_rear']
    f = face_frame(Vector((hx, side * hy, hz)), (nx, side * ny, nz))
    if front:
        mesh_object(name + ' handle', merged(rbox((.010, .136, .040), .004, f @ Matrix.Translation((.003, 0, 0))),
                                             rbox((.016, .118, .020), .006, f @ Matrix.Translation((.010, 0, .006)), 4)), 'black', hinge)
        lx, ly, lz, lnx, lny, lnz = anchors['lock']
        mesh_object(name + ' lock', lathe([(0, .004), (.007, .004), (.010, .003), (.012, .0), (.012, -.004)], 24,
                                          axis_frame(Vector((lx, side * ly, lz)), (lnx, side * lny, lnz))), 'chrome', hinge)
    else:
        mesh_object(name + ' handle', merged(rbox((.020, .020, .150), .008, f @ Matrix.Translation((.018, 0, .004)), 4),
                                             rbox((.022, .026, .030), .008, f @ Matrix.Translation((.010, 0, .070))),
                                             rbox((.022, .022, .026), .008, f @ Matrix.Translation((.010, 0, -.064)))), 'black', hinge)
        pts = [Vector((a[0], side * (a[1] - .006), a[2])) for a in anchors['divider']]
        mesh_object(name + ' window divider', sweep(pts, superellipse(.010, .004, 3, 12), (0, side, 0)), 'seal', hinge)

# Wheels: 145 R12 on ventilated silver steel rims.


def tyre_profile(R, W):
    r0 = .152
    h = R - r0
    half = [(0, .82), (.10, .93), (.32, 1.0), (.58, .985), (.80, .93), (.93, .82), (.985, .64), (1.0, .36), (1.0, 0)]
    left = [(r0 + h * a, -W / 2 * b) for a, b in half]
    return left + [(r, -w) for r, w in left[-2::-1]]


def treaded(profile, segments=240, frame=Matrix(), blocks=52, depth=.0035):
    rmax, wmax = max(p[0] for p in profile), max(p[1] for p in profile)

    def build(bm):
        rings = []
        for r, a in profile:
            ring = []
            for i in range(segments):
                t = 2 * pi * i / segments
                rr = r
                if r > rmax - .001 and abs(a) < wmax * .7:
                    g = sin(blocks * t + 34 * abs(a) + (1.3 if a > 0 else 0))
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


# Rolled rim lip, deep well, then the pressed disc with its raised bolt ring.
wheel = [(.164, .052), (.1625, .057), (.158, .0585), (.1535, .056), (.151, .050), (.148, .040), (.144, .030), (.139, .022), (.131, .018),
         (.122, .021), (.113, .030), (.102, .038), (.092, .041), (.082, .038), (.070, .031), (.058, .028), (.040, .028), (.0, .028)]
for name, sx, sy in (('FL', 1, 1), ('FR', 1, -1), ('RL', -1, 1), ('RR', -1, -1)):
    e = 0 if sx > 0 else 1
    axle = empty('Axle ' + name, (sx * AXLE_X, sy * TRACK_Y[e], AXLE_Z[e]))
    frame = axis_frame(axle.location, (0, sy, 0), (1, 0, 0))
    mesh_object('Tyre ' + name, treaded(tyre_profile(.256, .148), 240, frame), 'tyre', axle, sharp=50)
    mesh_object('Wheel ' + name, lathe(wheel, 72, frame), 'wheel', axle)
    holes, bolts = [], []
    for k in range(8):
        f = frame @ Matrix.Rotation(2 * pi * (k + .5) / 8, 4, 'Z') @ Matrix.Translation((.1215, 0, .0225)) @ Matrix.Rotation(-pi / 2 - .42, 4, 'Y')
        holes.append(prism([(b, c) for c, b in oval(.0085, .0145, n=20)], .003, f, 0))
    for k in range(4):
        f = frame @ Matrix.Rotation(2 * pi * k / 4 + pi / 4, 4, 'Z') @ Matrix.Translation((.057, 0, 0))
        bolts.append(lathe([(0, .044), (.006, .0435), (.0092, .041), (.0098, .036), (.0098, .029), (.014, .028)], 6, f))
    mesh_object('Wheel holes ' + name, merged(*holes), 'tyre', axle)
    mesh_object('Wheel bolts ' + name, merged(*bolts), 'reflector', axle)
    mesh_object('Wheel centre ' + name, lathe([(.031, .027), (.0305, .046), (.027, .052), (.019, .054), (0, .055)] if e == 0 else
                                              [(.030, .027), (.029, .036), (.024, .040), (0, .041)], 32, frame), 'black', axle)
    # Moulded mud flap behind each wheel.
    flap = Matrix.Translation((sx * AXLE_X - (.300 if e == 0 else .310), sy * .585, .285 if e == 0 else .30)) @ Matrix.Rotation(radians(5), 4, 'Y')
    mesh_object('Mud flap ' + name, rbox((.006, .17, .20 if e == 0 else .19), .002, flap), 'rubber')

# Lamps: mesh.py cut the lenses out of the body's own skin, so they sit flush.
for s, sy in (('L', 1), ('R', -1)):
    load_part('Headlamp back ' + s, sharp=60)
    bpy.data.objects['Headlamp back ' + s].data.materials[0] = M['reflector']
    load_part('Headlamp lens ' + s, sharp=60, swap={'glass': 'lens'})
    load_part('Tail lamp ' + s, sharp=60)
    load_part('Indicator ' + s, sharp=60)
    a = anchors['bowl']
    p = Vector((a[0], sy * a[1], a[2]))
    f = axis_frame(p + Vector((-.034, 0, 0)), (1, sy * .10, .02))
    bowl = lathe([(.052, .026), (.050, .028), (.049, .024), (.038, .014), (.022, .010), (.0, .009)], 48, f)
    mesh_object('Headlamp bowl ' + s, bowl, 'reflector')
    mesh_object('Headlamp bulb ' + s, lathe([(0, .027), (.007, .026), (.010, .022), (.010, .010)], 24, f), 'lampglass')
    # Moulded flutes to either side of the bowl.
    fl = []
    for col in anchors['flutes']:
        pts = [Vector((q[0] - .0150, sy * q[1], q[2])) for q in col]
        fl.append(sweep(pts, superellipse(.0055, .003, 2, 10), (1, 0, 0)))
    mesh_object('Headlamp flutes ' + s, merged(*fl), 'reflector')

# Amber repeaters high on the pillar between the doors.
x, y, z, nx, ny, nz = anchors['marker']
for sy, s in ((1, 'L'), (-1, 'R')):
    f = face_frame(Vector((x, sy * y, z)), (nx, sy * ny, nz))
    mesh_object('Side repeater ' + s, rbox((.018, .036, .078), .008, f @ Matrix.Translation((.006, 0, 0)), 4), 'amber')
    x1, y1, z1, a1, b1, c1 = anchors['fuel']
    if sy < 0:
        mesh_object('Fuel cap', lathe([(0, .012), (.022, .011), (.029, .006), (.032, .0), (.034, -.006)], 36,
                                      axis_frame(Vector((x1, sy * y1, z1)), (a1, sy * b1, c1))), 'chrome')

# Grille: a dark bar across the painted opening and the Suzuki 'S'.
row = [Vector((p[0] - .006, p[1], p[2])) for p in anchors['grille'][0]]
mesh_object('Grille bar', sweep(row, superellipse(.0048, .008, 3, 14), (1, 0, 0), scale=end_taper(row, .012, .3)), 'surround')
a = anchors['badge']
f = face_frame(Vector(a[:3]) + Vector((.001, 0, 0)), a[3:6])
half = [(0, .040), (.044, .010), (.008, -.0135), (.022, -.0135 - .006), (.001, -.040 + .012), (-.012, -.018), (.018, .008), (-.0, .021), (-.030, .002), (-.044, .010)]
mark = [(0, .040), (-.043, .012), (-.004, -.014), (-.018, -.0135), (-.043, -.004), (-.043, -.012), (0, -.040), (.043, -.012), (.004, .014), (.018, .0135), (.043, .004), (.043, .012)]
mesh_object('Badge front', prism(mark, .010, f @ Matrix.Translation((.008, 0, 0)), .003), 'chrome', sharp=30)

# Number plates.
x, y, z, nx, ny, nz = anchors['plate_front']
g = face_frame(Vector((x, 0, z)), (1, 0, .04))
f = axis_frame(Vector((x, 0, z)), (1, 0, .04))
mesh_object('Plate front rim', rbox((.004, .473, .130), .006, g @ Matrix.Translation((.0106, 0, 0))), 'black')
mesh_object('Plate front', rbox((.006, .455, .112), .005, g @ Matrix.Translation((.012, 0, 0))), 'plate')
text_object('Plate front text', 'DL 3C Z 6993', .066, f @ Matrix.Translation((0, -.002, .0155)), 'ink')
x, y, z, nx, ny, nz = anchors['plate_rear']
g = face_frame(Vector((x + .012, 0, z)), (nx, 0, nz))
f = axis_frame(Vector((x + .012, 0, z)), (nx, 0, nz))
mesh_object('Plate rear rim', rbox((.004, .473, .130), .006, g @ Matrix.Translation((.0036, 0, 0))), 'black')
mesh_object('Plate rear', rbox((.006, .455, .112), .005, g @ Matrix.Translation((.005, 0, 0))), 'plate')
text_object('Plate rear text', 'DL 3C Z 6993', .066, f @ Matrix.Translation((0, -.002, .0085)), 'ink')

# Tailgate: black grab bar over the plate, lock and lettering.
row = [Vector((p[0] - .006, p[1], p[2] - .004)) for p in anchors['gate_bar']]
mesh_object('Tailgate bar', sweep(row, superellipse(.021, .016, 4, 20), (-1, 0, 0)), 'rubber')
x, y, z, nx, ny, nz = anchors['gate_lock']
mesh_object('Tailgate lock', lathe([(0, .010), (.009, .010), (.012, .008), (.015, .0), (.015, -.004)], 28, axis_frame(Vector((x, 0, z)), (nx, 0, nz))), 'chrome')
for nm, txt, size in (('maruti', 'MARUTI', .030), ('omni', 'OMNI', .046)):
    a = anchors[nm]
    text_object('Badge ' + nm, txt, size, axis_frame(Vector(a[:3]) + Vector(a[3:6]) * .0050, a[3:6]), 'black', depth=.002)

# Side trim: bright strips inside the slide rail and the drip moulding along the roof.
for sy, s in ((1, 'L'), (-1, 'R')):
    for q, dz in enumerate((-.0055, .0055)):
        pts = [Vector((p[0], sy * (p[1] - .006), p[2] + dz)) for p in anchors['rail']]
        mesh_object(f'Slide rail {s}{q}', sweep(pts, superellipse(.0025, .004, 3, 10), (0, sy, 0)), 'chrome')
    pts = [Vector((p[0], sy * (p[1] + .001), p[2])) for p in anchors['drip'][0]]
    mesh_object('Drip moulding ' + s, sweep(pts, superellipse(.0045, .006, 3, 12), (0, sy, 0), scale=end_taper(pts, .03)), 'roof')

# Rear-view mirrors on the front doors.
x, y, z = anchors['mirror'][:3]
for nm, sy in (('Door FL', 1), ('Door FR', -1)):
    door = hinges[nm]
    head = Matrix.Translation((x - .030, sy * (y + .100), z + .112)) @ Matrix.Rotation(radians(-sy * 10), 4, 'Z')
    foot = Vector((x - .012, sy * (y + .006), z + .008))
    mesh_object(nm + ' mirror arm', merged(rbox((.085, .026, .036), .010, Matrix.Translation((x - .012, sy * (y + .006), z + .006)), 4),
                                           bar(foot, foot + Vector((-.008, sy * .058, .012)), .026, .018, .007),
                                           bar(foot + Vector((-.008, sy * .054, .006)), head @ Vector((.004, 0, -.060)), .028, .020, .007, (1, 0, 0))), 'black', door)
    mesh_object(nm + ' mirror', rbox((.046, .108, .165), .020, head, 6), 'black', door, sharp=50)
    mesh_object(nm + ' mirror glass', rbox((.003, .092, .146), .0014, head @ Matrix.Translation((-.0238, 0, 0))), 'reflector', door)

# Two wipers, both parked towards the car's left.
for q, (w, bl) in enumerate(zip(anchors['wiper'], anchors['blade'])):
    n = Vector(w[3:6])
    a = Vector(w[:3]) + n * .018
    c = Vector(bl[1][:3]).lerp(Vector(bl[2][:3]), .3) + n * .029
    mesh_object(f'Wiper pivot {q}', lathe([(.017, -.018), (.017, .010), (.013, .018), (0, .020)], 28, axis_frame(a, n)), 'black')
    mesh_object(f'Wiper arm {q}', bar(a, c, .013, .008, .003, n), 'black')
    pts = smooth_path([Vector(p[:3]) + Vector(p[3:6]) * .017 for p in bl], 6)
    mesh_object(f'Wiper blade {q}', sweep(pts, superellipse(.0048, .0085, 3, 12), n, scale=end_taper(pts, .02)), 'tyre')
mesh_object('Washer jet', rbox((.020, .022, .014), .006, Matrix.Translation(Vector(anchors['wiper'][1][:3]) + Vector((.012, .095, -.012)))), 'black')

# Underneath: floor pan, axles, springs, exhaust and tank.
mesh_object('Floor pan', merged(rbox((1.90, .92, .05), .02, Matrix.Translation((-.37, 0, .375))), rbox((.74, .74, .05), .02, Matrix.Translation((.91, 0, .375)))), 'under')
mesh_object('Engine tray', rbox((.55, .42, .12), .03, Matrix.Translation((.42, 0, .30))), 'under')
mesh_object('Fuel tank', rbox((.50, .40, .11), .04, Matrix.Translation((-.36, .22, .31))), 'under')
mesh_object('Rear axle', lathe([(.030, -.52), (.030, -.10), (.075, -.05), (.075, .05), (.030, .10), (.030, .52)], 24, axis_frame(Vector((-AXLE_X, 0, .256)), (0, 1, 0))), 'under')
mesh_object('Front beam', rbox((.08, .88, .06), .02, Matrix.Translation((AXLE_X, 0, .275))), 'under')
mesh_object('Propeller shaft', lathe([(.026, 0), (.026, 1.10)], 20, axis_frame(Vector((.18, 0, .30)), (-1, 0, -.03))), 'under')
for sy in (1, -1):
    mesh_object('Leaf spring ' + 'LR'[sy < 0], bar((-1.30, sy * .44, .325), (-.52, sy * .44, .315), .05, .025, .006), 'under')
mesh_object('Exhaust', lathe([(.016, 0), (.019, 0), (.019, .50), (.016, .50)], 24, axis_frame(Vector((-1.50, -.30, .295)), (1, 0, 0))), 'under')

# Cabin: seats over the front axle, a middle bench, dashboard and a right-hand-drive wheel.
# Narrow between the front wheels, so that they have room to steer.
mesh_object('Floor', merged(rbox((1.875, .98, .02), .008, Matrix.Translation((-.3575, 0, .425))), rbox((.70, .74, .02), .008, Matrix.Translation((.905, 0, .425)))), 'floor')
mesh_object('Bulkhead', rbox((.03, 1.16, .55), .01, Matrix.Translation((1.36, 0, .70))), 'floor')
mesh_object('Engine cover', rbox((.62, .98, .24), .04, Matrix.Translation((.50, 0, .54))), 'floor')
for nm, cy in (('Seat L', .33), ('Seat R', -.33)):
    mesh_object(nm + ' cushion', rbox((.46, .46, .12), .045, Matrix.Translation((.62, cy, .72))), 'seat_cloth')
    back = Matrix.Translation((.375, cy, 1.02)) @ Matrix.Rotation(radians(-10), 4, 'Y')
    mesh_object(nm + ' back', rbox((.11, .44, .54), .045, back), 'seat_cloth')
    rest = Matrix.Translation((.310, cy, 1.365)) @ Matrix.Rotation(radians(-10), 4, 'Y')
    mesh_object(nm + ' headrest', rbox((.09, .27, .19), .042, rest), 'seat_cloth')
mesh_object('Bench cushion', rbox((.44, 1.12, .13), .045, Matrix.Translation((-.62, 0, .74))), 'seat_cloth')
mesh_object('Bench base', rbox((.36, 1.02, .26), .02, Matrix.Translation((-.62, 0, .56))), 'floor')
mesh_object('Bench back', rbox((.11, 1.12, .50), .045, Matrix.Translation((-.885, 0, 1.00)) @ Matrix.Rotation(radians(-12), 4, 'Y')), 'seat_cloth')
mesh_object('Dashboard', rbox((.24, 1.18, .20), .06, Matrix.Translation((1.26, 0, .965))), 'dash')
mesh_object('Dash top', rbox((.22, 1.14, .04), .018, Matrix.Translation((1.30, 0, 1.055))), 'dash')
mesh_object('Instrument binnacle', rbox((.10, .34, .10), .03, Matrix.Translation((1.17, -.33, 1.065))), 'dash')
dial = axis_frame(Vector((1.118, -.33, 1.068)), (-1, 0, .25))
steer = axis_frame(Vector((1.02, -.33, 1.00)), (-cos(radians(52)), 0, sin(radians(52))))
rim = [(.185 + .012 * cos(2 * pi * k / 16), .012 * sin(2 * pi * k / 16)) for k in range(17)]
mesh_object('Steering wheel', lathe(rim, 72, steer), 'bakelite')
mesh_object('Steering hub', lathe([(0, .020), (.045, .018), (.055, .0), (.025, -.03)], 32, steer), 'bakelite')
for t in (pi * .5, pi * 1.5, pi * 1.0):
    sp = steer @ Matrix.Rotation(t, 4, 'Z') @ Matrix.Translation((.115, 0, 0))
    mesh_object(f'Steering spoke {t:.1f}', rbox((.14, .024, .008), .004, sp), 'bakelite')
mesh_object('Steering column', lathe([(.024, 0), (.024, .30), (0, .30)], 24, axis_frame(steer @ Vector((0, 0, -.03)), (cos(radians(52)), 0, -sin(radians(52))))), 'bakelite')

# Moulded rubber seals round the windscreen and rear window, covering the cut edges inside and out.
seals = json.loads((parts / 'seals.json').read_text())
for key, nm in (('screen', 'Windscreen seal'), ('backlight', 'Rear window seal')):
    q = seals[key]
    ups = [Vector(a[3:6]) for a in q]
    mesh_object(nm, sweep([Vector(a[:3]) + n * .0005 for a, n in zip(q, ups)], superellipse(1, .0036, 2.6, 14), ups, closed=True, scale=[(a[6], 1) for a in q]), 'seal', sharp=70)
    mesh_object(nm + ' inner', sweep([Vector(a[7:10]) for a in q], superellipse(1, .0050, 2.6, 12), ups, closed=True, scale=[(a[10], 1) for a in q]), 'seal', sharp=70)

bpy.context.view_layer.update()


def slide_check(name, hinge, travel=.78, lift=.052):
    """Move a sliding door out and back in steps, testing its panels against everything fixed."""
    from mathutils.bvhtree import BVHTree
    deps = bpy.context.evaluated_depsgraph_get()
    moving = [o for o in car.objects if o.type == 'MESH' and o.parent == hinge]
    fixed = [o for o in car.objects if o.type == 'MESH' and o.parent != hinge]

    def tree(obs, off=Vector((0, 0, 0))):
        vs, ps = [], []
        for o in obs:
            n = len(vs)
            vs += [o.matrix_world @ v.co + off for v in o.data.vertices]
            ps += [[n + i for i in p.vertices] for p in o.data.polygons]
        return BVHTree.FromPolygons(vs, ps)
    still, sy, hits = tree(fixed), 1 if name.endswith('L') else -1, []
    path = [(0, lift * t) for t in (.25, .5, .75, 1)] + [(-travel * t / 9, lift) for t in range(1, 10)]
    for dx, dy in path:
        n = len(still.overlap(tree(moving, Vector((dx, sy * dy, 0)))))
        if n:
            hits.append([round(dx, 3), dy, n])
    return {'ok': not hits, 'failures': hits, 'positions': len(path)}



# Two dials in the binnacle.
face = axis_frame(Vector((1.1190, -.33, 1.068)), (-1, 0, 0))
mesh_object('Instrument panel', rbox((.235, .082, .003), .0014, face), 'gauge')
cabin.gauge(globals(), 'Speedometer', face @ Matrix.Translation((.052, 0, .0020)), .036, 140, 20, bezel='black', unit='km/h')
cabin.gauge(globals(), 'Fuel and temperature gauge', face @ Matrix.Translation((-.052, 0, .0020)), .036, 4, 1, .8, labels=['E', '', '', '', 'F'], sweep=200, bezel='black')
cabin.fit(globals(), steer, .435, 1.255, 1.345, .98, .55, -.33, lever=((.96, 0, .435), (.885, 0, .755)), mirror=(1.005, 0, 1.485), bulkhead=False,
          posts=[((.335, cy, 1.24), (.306, cy, 1.385)) for cy in (.33, -.33)])

bpy.context.view_layer.update()
# The tailgate carries its bar, badges, plate and seal. The Omni has no bonnet: its engine is under the front seats.
lids.ride(tailgate, 'Rear window seal*', 'Plate rear*', 'Tailgate bar*', 'Tailgate lock', 'Badge maruti*', 'Badge omni*', 'Badge Maruti*', 'Badge Omni*')
bpy.context.view_layer.update()
# Clearance checks with BlenderCLI's assembly tools.
report = {}
try:
    import bl_shape as shape
    for name, hinge in hinges.items():
        if name[5] == 'R':
            report[name] = slide_check(name, hinge)
            continue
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
report.update(lids.check(globals(), [tailgate]))
print('CLEARANCE', json.dumps(report))
(out / 'clearance.json').write_text(json.dumps(report, indent=1))

tris = sum(len(o.data.polygons) for o in car.objects if o.type == 'MESH')
print('TRIANGLES', tris, 'OBJECTS', len(car.objects))
bpy.ops.wm.save_as_mainfile(filepath=str(out / 'omni.blend'))
bpy.ops.export_scene.gltf(filepath=str(out / 'omni.glb'), export_format='GLB', export_apply=True,
                          export_yup=True, export_cameras=False, export_lights=False)
print('saved', out)
