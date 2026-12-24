"""Assemble the Tata Nano in BlenderCLI.

blender model/build.py PARTS_DIR OUT_DIR [decimate_ratio]

Loads the polygonised panels from mesh.py, adds the turned and boxed trim
(wheels, lamps, grille, bumpers, mirrors, handles, wipers, cabin), sets the hinge and
axle pivots, checks door and wheel clearance with bl_shape.sweep, then saves
nano.blend and exports nano.glb.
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

AXLE_X, AXLE_Z, TRACK_Y = 1.115, (.238, .243), (.6625, .6575)   # front, rear
AXLE_OFFSET = 0.


for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob)
scene = bpy.context.scene
scene.unit_settings.system = 'METRIC'
car = bpy.data.collections.new('Nano')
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
    'paint': material('Nano paint', (.78, .36, .004), .0, .30, .8),
    'roof': material('Nano roof paint', (.78, .36, .004), .0, .32, .8),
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
    'rubber': material('Bumper plastic', (.05, .05, .053), 0, .55),
    'seat_cloth': material('Seat cloth', (.06, .06, .07), 0, .9),
    'dash': material('Dash plastic', (.035, .035, .038), 0, .7),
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
    rx, rz = cen[:, 0] - ax, cen[:, 2] - .268
    d = np.hypot(rx, rz) + 1e-9
    inward = -(n[:, 0] * rx + n[:, 2] * rz) / d
    wheelhouse = (d < .40) & ((np.abs(cen[:, 1]) < .69) | (inward > .45))
    under = (fm == 0) & (n[:, 2] < -.55) & (cen[:, 2] < .45)   # true underbody only, not ledges under the lamps
    slots = [M[swap.get(k, k)] for k in IDS] + [M['roof'], M['amber'], M['lampglass'], M['tail'], M['black'], M['under']]
    fm = np.where(under, 11, fm)
    used = sorted(set(fm.tolist()))
    for s in used:
        mesh.materials.append(slots[s])
    remap = np.zeros(12, int)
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
# The cowl is bowed, so the hinge line runs behind its middle, level with the bonnet's rear corners.
x, y, z = anchors['bonnet_hinge'][:3]
bonnet = lids.hang(globals(), 'Bonnet', (1.012, 0, 1.090), -48, ['Bonnet'])
hinges = {}
for name in ('Door FL', 'Door FR', 'Door RL', 'Door RR'):
    front, side = name[5] == 'F', 1 if name.endswith('L') else -1
    x, y, z = anchors['hinge_front' if front else 'hinge_rear'][:3]
    hinge = hinges[name] = empty(name + ' hinge', (x - .004, side * (y + .012), z))
    load_part(name, hinge)
    load_part(name + ' glass', hinge, sharp=60)
    hx, hy, hz, nx, ny, nz = anchors['handle_front' if front else 'handle_rear']
    f = face_frame(Vector((hx, side * hy, hz)), (nx, side * ny, nz))
    # A pull grip over a dished finger recess.
    mesh_object(name + ' handle', rbox((.030, .122, .040), .013, f @ Matrix.Translation((.004, 0, .014)), 5), 'paint', hinge)
    if front:
        lx, ly, lz, lnx, lny, lnz = anchors['lock']
        mesh_object(name + ' lock', lathe([(0, .004), (.007, .004), (.010, .003), (.013, .0), (.013, -.004)], 24,
                                          axis_frame(Vector((lx, side * ly, lz)), (lnx, side * lny, lnz))), 'black', hinge)
    else:
        # Louvred air intake for the rear engine, let into the door's trailing edge.
        p, q = anchors['vent']
        bars = []
        for u in (.24, .5, .76):
            pts = [Vector((a[0] + (b[0] - a[0]) * u, side * (a[1] + (b[1] - a[1]) * u - .006), a[2] + (b[2] - a[2]) * u)) for a, b in zip(p, q)]
            bars.append(sweep(pts, superellipse(.0045, .005, 3, 10), (0, side, 0), scale=end_taper(pts, .01)))
        mesh_object(name + ' vent slats', merged(*bars), 'black', hinge)
    # Rubber weatherstrip along the foot of the glass.
    pts = [Vector((a[0], side * (a[1] - .001), a[2])) for a in anchors['belt'][0 if front else 1]]
    mesh_object(name + ' waist seal', sweep(pts, superellipse(.0095, .0035, 3, 14), [Vector((0, side * a[4], a[5])) for a in anchors['belt'][0 if front else 1]],
                                            scale=end_taper(pts, .01)), 'seal', hinge)

# Wheels: 135/70 R12 in front and 155/65 R12 behind, on silver three-bolt wheels.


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


# Rolled rim lip, deep well, then the large flat dish that carries the bolts.
wheel = [(.164, .050), (.1625, .055), (.158, .0565), (.1535, .054), (.151, .049), (.147, .043), (.141, .040), (.136, .035), (.132, .027),
         (.126, .022), (.118, .021), (.112, .024), (.108, .031), (.104, .0355), (.096, .0375), (.070, .040), (.040, .0415), (.0, .042)]
for name, sx, sy in (('FL', 1, 1), ('FR', 1, -1), ('RL', -1, 1), ('RR', -1, -1)):
    e = 0 if sx > 0 else 1
    axle = empty('Axle ' + name, (sx * AXLE_X, sy * TRACK_Y[e], AXLE_Z[e]))
    frame = axis_frame(axle.location, (0, sy, 0), (1, 0, 0))
    R, W = ((.243, .135), (.247, .155))[e]
    mesh_object('Tyre ' + name, treaded(tyre_profile(R, W), 240, frame), 'tyre', axle, sharp=50)
    off = frame @ Matrix.Translation((0, 0, .006 if e else 0))
    mesh_object('Wheel ' + name, lathe(wheel, 72, off), 'wheel', axle)
    holes, bolts, pits = [], [], []
    for k in range(6):
        f = off @ Matrix.Rotation(2 * pi * (k + .3) / 6, 4, 'Z') @ Matrix.Translation((.1195, 0, .0222)) @ Matrix.Rotation(-pi / 2, 4, 'Y')
        holes.append(prism([(b, c) for c, b in oval(.0065, .0095, n=20)], .003, f, 0))
    for k in range(3):
        f = off @ Matrix.Rotation(2 * pi * k / 3 + .35, 4, 'Z') @ Matrix.Translation((.050, 0, 0))
        pits.append(lathe([(.0165, .0425), (.0150, .0428), (.0135, .0416), (0, .0412)], 28, f))
        bolts.append(lathe([(0, .0500), (.006, .0495), (.0092, .047), (.0095, .041)], 6, f))
    mesh_object('Wheel holes ' + name, merged(*holes), 'tyre', axle)
    mesh_object('Wheel bolt seats ' + name, merged(*pits), 'reflector', axle)
    mesh_object('Wheel bolts ' + name, merged(*bolts), 'wheel', axle)
    mesh_object('Wheel centre ' + name, lathe([(.017, .0420), (.0165, .0440), (.014, .0436), (0, .0438)], 28, off), 'reflector', axle)


def tata_badge(name, a, w, h):
    """The Tata oval: a chrome ring round a split 'T' that opens downwards."""
    p, n = Vector(a[:3]), Vector(a[3:6])
    f = face_frame(p, n)
    ring = [f @ Vector((.003, w * cos(t), h * sin(t))) for t in np.linspace(0, 2 * pi, 64, endpoint=False)]
    parts_ = [sweep(ring, superellipse(.0042, .0035, 2.4, 12), n, closed=True)]
    for sd in (1, -1):
        arc = [f @ Vector((.003, sd * w * u, h * v)) for u, v in ((.80, .50), (.55, .45), (.30, .42), (.17, .30), (.13, .05), (.12, -.35), (.125, -.80))]
        arc = smooth_path(arc, 4)
        parts_.append(sweep(arc, superellipse(.0050, .0030, 3, 12), n, scale=end_taper(arc, .006, .5)))
    mesh_object(name, merged(*parts_), 'chrome', sharp=60)


tata_badge('Badge front', anchors['badge'], .050, .038)
tata_badge('Badge rear', anchors['badge_rear'], .048, .040)
for nm, txt, size in (('tata', 'TATA', .044), ('nano', 'nano', .050), ('lx', 'LX', .026)):
    a = anchors[nm]
    text_object('Badge ' + nm, txt, size, axis_frame(Vector(a[:3]) + Vector(a[3:6]) * .002, a[3:6]), 'chrome', depth=.002)

# Lamps: mesh.py cut the lenses out of the body's own skin, so they sit flush.
for s, sy in (('L', 1), ('R', -1)):
    load_part('Headlamp back ' + s, sharp=60)
    load_part('Headlamp lens ' + s, sharp=60, swap={'glass': 'lens'})
    load_part('Tail lamp ' + s, sharp=60)
    load_part('Fog lens ' + s, sharp=60, swap={'glass': 'lens'})
    # The round reflector bowl and its bulb shroud, low in the lamp.
    a = anchors['lamp_bowl'][0]
    p = Vector((a[0], sy * a[1], a[2]))
    f = axis_frame(p + Vector((-.046, 0, 0)), (1, sy * .12, .05))
    mesh_object('Headlamp bowl ' + s, lathe([(.056, .034), (.0535, .036), (.052, .032), (.040, .016), (.024, .005), (.0, .002)], 48, f), 'reflector')
    mesh_object('Headlamp bulb ' + s, lathe([(0, .030), (.007, .029), (.010, .024), (.010, .004)], 24, f), 'lampglass')
    a = anchors['fog_front']
    p = Vector((a[0] - .018, sy * a[1], a[2]))
    mesh_object('Fog lamp ' + s, lathe([(.029, .012), (.027, .014), (.018, .004), (0, .0)], 36, axis_frame(p, (1, sy * .25, 0))), 'reflector')

# Amber repeaters on the front wings.
x, y, z, nx, ny, nz = anchors['marker']
for sy, s in ((1, 'L'), (-1, 'R')):
    f = face_frame(Vector((x, sy * y, z)), (nx, sy * ny, nz))
    leaf = [(.052 * cos(t) * (1 if True else 0), .020 * sin(t) * (1 - .45 * abs(cos(t)) ** 3)) for t in np.linspace(0, 2 * pi, 40, endpoint=False)]
    mesh_object('Side repeater ' + s, prism(leaf, .010, f @ Matrix.Translation((.006, 0, 0)), .004), 'amber')

# Number plates, front on its moulded boss and rear in the bumper's recess.
FX = 1.586
f = axis_frame(Vector((FX + .008, 0, .499)), (1, 0, 0))
mesh_object('Plate front', rbox((.006, .50, .12), .006, Matrix.Translation((FX + .005, 0, .499))), 'plate')
mesh_object('Plate front rim', rbox((.004, .512, .130), .007, Matrix.Translation((FX + .002, 0, .499))), 'black')
text_object('Plate front text', 'MH 01 NA 2009', .066, f @ Matrix.Translation((0, -.003, .0005)), 'ink')
x, y, z, nx, ny, nz = anchors['plate_rear']
g = face_frame(Vector((x - .004, 0, z)), (nx, 0, nz))
f = axis_frame(Vector((x - .004, 0, z)), (nx, 0, nz))
mesh_object('Plate rear rim', prism([(-.256, -.065), (.256, -.065), (.256, .065), (-.256, .065)], .008, g, .003), 'black')
mesh_object('Plate rear', prism([(-.25, -.06), (.25, -.06), (.25, .06), (-.25, .06)], .008, g @ Matrix.Translation((.003, 0, 0)), .003), 'plate')
text_object('Plate rear text', 'MH 01 NA 2009', .066, f @ Matrix.Translation((0, -.003, .0035)), 'ink')

# Honeycomb either side of the rear plate, in body colour as on the photographed cars.
grid = np.array(anchors['recess'])           # rows by height, columns by y
ry, rz = grid[0, :, 1], grid[:, 0, 2]


def recess_x(y, z):
    j = np.clip((y - ry[0]) / (ry[1] - ry[0]), 0, len(ry) - 1.001)
    i = np.clip((z - rz[0]) / (rz[1] - rz[0]), 0, len(rz) - 1.001)
    a, b = int(i), int(j)
    u, v = i - a, j - b
    X = grid[:, :, 0]
    return (X[a, b] * (1 - u) + X[a + 1, b] * u) * (1 - v) + (X[a, b + 1] * (1 - u) + X[a + 1, b + 1] * u) * v


def recess_edge(z):
    return float(np.interp(z, [.460, .482, .608, .621], [.495, .452, .384, .20]))


cells, c = [], .0135                        # hexagon circumradius
for sy in (1, -1):
    for i in range(-2, 34):
        for j in range(14):
            cy, cz = .245 + i * c * 1.5, .462 + (j + .5 * (i % 2)) * c * sqrt(3)
            hexa = [(cy + c * cos(k * pi / 3), cz + c * sin(k * pi / 3)) for k in range(6)]
            for k in (0, 1, 2):
                (y0, z0), (y1, z1) = hexa[k], hexa[k + 1]
                if min(z0, z1) < .464 or max(z0, z1) > .616 or max(y0 - recess_edge(z0), y1 - recess_edge(z1)) > -.004:
                    continue
                p0, p1 = (Vector((recess_x(sy * yy, zz) + .012, sy * yy, zz)) for yy, zz in ((y0, z0), (y1, z1)))
                cells.append(bar(p0, p1, .0032, .006, 0, (-1, 0, 0)))
mesh_object('Rear mesh', merged(*cells), 'paint', smooth=False)

# Two body-coloured slats across the opening under the rear bumper; the lower one steps up round the tow eye.
for k, row in enumerate(anchors['slats']):
    pts = [Vector((p[0] + .010, p[1], p[2])) for p in row if abs(p[1]) > (.085 if k == 0 else -1)]
    runs = [pts] if k else [[p for p in pts if p.y < 0], [p for p in pts if p.y > 0]]
    for m, r in enumerate(runs):
        mesh_object(f'Rear slat {k}{m}', sweep(r, superellipse(.0095 if k else .007, .011, 3.4, 16), (-1, 0, 0)), 'paint', sharp=50)
ties = []
for y in (-.36, -.18, .18, .36):
    a, b = (min(r, key=lambda p: abs(p[1] - y)) for r in anchors['slats'])
    ties.append(bar((a[0] + .014, y, a[2] + .035), (b[0] + .014, y, b[2]), .007, .012, .002, (-1, 0, 0)))
mesh_object('Rear slat ties', merged(*ties), 'paint')

# Two body-coloured bars and three short posts across the front intake.
bars = []
for row in anchors['grille']:
    pts = [Vector((p[0] - .007, p[1], p[2])) for p in row]
    bars.append(sweep(pts, superellipse(.0085, .009, 3.2, 16), (1, 0, 0)))
for a, b in anchors['grille_posts']:
    bars.append(bar((a[0] - .010, a[1], a[2]), (b[0] - .010, b[1], b[2]), .012, .014, .003, (1, 0, 0)))
mesh_object('Grille bars', merged(*bars), 'paint', sharp=50)

# Red fog lamp under the plate.
x, y, z, nx, ny, nz = anchors['fog_rear']
g = face_frame(Vector((x, 0, z)), (nx, 0, nz))
mesh_object('Rear fog lamp', prism([(-.108, .020), (-.078, -.022), (.078, -.022), (.108, .020)], .012, g @ Matrix.Translation((.004, 0, 0)), .003), 'tail')

# Driver's door mirror only (right-hand drive), as the base car was sold.
x, y, z = anchors['mirror'][:3]
door = hinges['Door FR']
foot = Vector((x - .062, -(y + .014), z - .070))
top = Vector((x - .080, -(y + .066), z + .035))
mesh_object('Mirror arm', bar(foot, top, .040, .024, .008, (0, -1, .4)), 'black', door)
head = Matrix.Translation((x - .075, -(y + .115), z + .072)) @ Matrix.Rotation(radians(8), 4, 'Z')


def mirror_shell(bm):
    bmesh.ops.create_uvsphere(bm, u_segments=40, v_segments=24, radius=1)
    for v in bm.verts:
        p = v.co
        q = [copysign(abs(c) ** .62, c) for c in p]
        v.co = Vector((max(q[0] * .055, -.022), q[1] * .092, q[2] * .056 * (1 - .10 * q[1])))
    bmesh.ops.transform(bm, matrix=head, verts=bm.verts)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)


mesh_object('Mirror', mirror_shell, 'paint', door, sharp=50)
mesh_object('Mirror glass', rbox((.004, .150, .085), .0019, head @ Matrix.Translation((-.023, 0, 0))), 'reflector', door)

# The single windscreen wiper: pivot on the car's right, arm to the middle of a long blade.
a, b = (Vector(p[:3]) + Vector(p[3:6]) * h for p, h in zip(anchors['wiper'], (.016, .024)))
n = Vector(anchors['wiper'][0][3:6])
mesh_object('Wiper pivot', lathe([(.024, -.022), (.022, .0), (.014, .010), (0, .012)], 28, axis_frame(a, n)), 'black')
mesh_object('Wiper arm', bar(a, b, .016, .009, .003, n), 'black')
pts = smooth_path([Vector(p[:3]) + Vector(p[3:6]) * .012 for p in anchors['blade']], 6)
ups = [Vector(anchors['blade'][min(4, i // 6)][3:6]) for i in range(len(pts))]
mesh_object('Wiper blade', sweep(pts, superellipse(.0055, .0085, 3, 12), ups, scale=end_taper(pts, .02)), 'tyre')

# Exhaust tail pipe at the rear left.
mesh_object('Exhaust', lathe([(.016, 0), (.018, 0), (.018, .16), (.016, .16)], 24, axis_frame(Vector((-1.46, .30, .235)), (1, 0, 0))), 'under')
mesh_object('Engine tray', rbox((.55, .90, .10), .03, Matrix.Translation((-1.13, 0, .30))), 'under')

# Cabin: floor, two tall front seats, a rear bench, dashboard and a right-hand-drive wheel.
mesh_object('Floor', rbox((1.75, 1.02, .03), .01, Matrix.Translation((-.10, 0, .30))), 'floor')
mesh_object('Bulkhead', rbox((.03, 1.02, .55), .01, Matrix.Translation((.98, 0, .55))), 'floor')
for nm, cy in (('Seat L', .30), ('Seat R', -.30)):
    mesh_object(nm + ' cushion', rbox((.46, .44, .12), .045, Matrix.Translation((.12, cy, .60))), 'seat_cloth')
    mesh_object(nm + ' base', rbox((.36, .36, .24), .02, Matrix.Translation((.12, cy, .43))), 'floor')
    back = Matrix.Translation((-.14, cy, .93)) @ Matrix.Rotation(radians(-14), 4, 'Y')
    mesh_object(nm + ' back', rbox((.11, .44, .60), .045, back), 'seat_cloth')
    rest = Matrix.Translation((-.235, cy, 1.29)) @ Matrix.Rotation(radians(-14), 4, 'Y')
    mesh_object(nm + ' headrest', rbox((.09, .27, .20), .042, rest), 'seat_cloth')
mesh_object('Rear bench cushion', rbox((.44, 1.06, .13), .045, Matrix.Translation((-.66, 0, .62))), 'seat_cloth')
back = Matrix.Translation((-.93, 0, .92)) @ Matrix.Rotation(radians(-16), 4, 'Y')
mesh_object('Rear bench back', rbox((.11, 1.06, .52), .045, back), 'seat_cloth')
mesh_object('Parcel shelf', rbox((.26, .96, .015), .005, Matrix.Translation((-1.15, 0, 1.07))), 'trim')
mesh_object('Dashboard', rbox((.30, 1.14, .20), .07, Matrix.Translation((.76, 0, .95))), 'dash')
mesh_object('Dash top', rbox((.40, 1.10, .04), .018, Matrix.Translation((.82, 0, 1.045))), 'dash')
dial = axis_frame(Vector((.625, 0, 1.030)), (-1, 0, .35))
steer = axis_frame(Vector((.47, -.30, .96)), (-cos(radians(30)), 0, sin(radians(30))))
rim = [(.175 + .012 * cos(2 * pi * k / 16), .012 * sin(2 * pi * k / 16)) for k in range(17)]
mesh_object('Steering wheel', lathe(rim, 72, steer), 'bakelite')
mesh_object('Steering hub', lathe([(0, .035), (.04, .033), (.05, .0), (.025, -.03)], 32, steer), 'bakelite')
for t in (pi * .5, pi * 1.5, pi * 1.0):
    sp = steer @ Matrix.Rotation(t, 4, 'Z') @ Matrix.Translation((.11, 0, 0))
    mesh_object(f'Steering spoke {t:.1f}', rbox((.14, .022, .008), .004, sp), 'bakelite')
col_start = steer @ Vector((0, 0, -.03))
mesh_object('Steering column', lathe([(.022, 0), (.022, .26), (0, .26)], 24, axis_frame(col_start, (1, 0, -.55))), 'bakelite')


# Central instrument pod standing on the dash: large speedometer with the fuel gauge in it.
pod = Matrix.Translation((.655, 0, 1.075)) @ Matrix.Rotation(radians(16), 4, 'Y')
mesh_object('Instrument pod', rbox((.11, .235, .150), .045, pod, 6), 'dash')
face = axis_frame(pod @ Vector((-.0555, 0, .004)), pod.to_3x3() @ Vector((-1, 0, 0)))
cabin.gauge(globals(), 'Speedometer', face, .058, 140, 20, bezel='black', unit='km/h')
mesh_object('Fuel display', rbox((.030, .012, .0008), .0003, face @ Matrix.Translation((0, -.0385, .0014))), 'marks')
mesh_object('Centre vents', merged(*[rbox((.010, .085, .0045), .0018, Matrix.Translation((.6085, y, z))) for y in (-.055, .055) for z in (.935, .945, .955, .965)]), 'black')
cabin.fit(globals(), steer, .315, .775, .975, 1.02, .50, -.30, lever=((.44, 0, .315), (.375, 0, .60)), mirror=(.388, 0, 1.412), bulkhead=False,
          posts=[((-.200, cy, 1.18), (-.236, cy, 1.31)) for cy in (.30, -.30)])


# Moulded rubber seals round the windscreen and rear window, covering the cut edges inside and out.
seals = json.loads((parts / 'seals.json').read_text())
for key, nm in (('screen', 'Windscreen seal'), ('backlight', 'Rear window seal')):
    q = seals[key]
    ups = [Vector(a[3:6]) for a in q]
    mesh_object(nm, sweep([Vector(a[:3]) + n * .0005 for a, n in zip(q, ups)], superellipse(1, .0036, 2.6, 14), ups, closed=True, scale=[(a[6], 1) for a in q]), 'seal', sharp=70)
    mesh_object(nm + ' inner', sweep([Vector(a[7:10]) for a in q], superellipse(1, .0050, 2.6, 12), ups, closed=True, scale=[(a[10], 1) for a in q]), 'seal', sharp=70)

bpy.context.view_layer.update()
bpy.context.view_layer.update()
# The bonnet carries its badge. Under it are the spare wheel and bottles; the engine sits behind the rear seat.
# The first Nanos had a fixed rear panel, so there is no opening tailgate.
lids.ride(bonnet, 'Badge front*')
lids.front_store(globals(), bonnet, 1.235, .60, .235, 10, .36)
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
report.update(lids.check(globals(), [bonnet]))
print('CLEARANCE', json.dumps(report))
(out / 'clearance.json').write_text(json.dumps(report, indent=1))

tris = sum(len(o.data.polygons) for o in car.objects if o.type == 'MESH')
print('TRIANGLES', tris, 'OBJECTS', len(car.objects))
bpy.ops.wm.save_as_mainfile(filepath=str(out / 'nano.blend'))
bpy.ops.export_scene.gltf(filepath=str(out / 'nano.glb'), export_format='GLB', export_apply=True,
                          export_yup=True, export_cameras=False, export_lights=False)
print('saved', out)
