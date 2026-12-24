"""Assemble the Maruti 800 in BlenderCLI.

blender model/build.py PARTS_DIR OUT_DIR [decimate_ratio]

Loads the polygonised panels from mesh.py, adds the turned and boxed trim
(wheels, lamps, grille, bumpers, mirrors, handles, wipers, cabin), sets the hinge and
axle pivots, checks door and wheel clearance with bl_shape.sweep, then saves
maruti.blend and exports maruti.glb.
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

AXLE_X, AXLE_Z, TRACK_Y = 1.0875, .247, .6075
AXLE_OFFSET = 0.  # matches field.AXLE_OFFSET
_XD, _XA = anchors['xmap']


def ax(xd):
    """Actual x of a design-space x (field.actual_x): the rear overhang is squeezed."""
    return float(np.interp(xd, _XD, _XA))


for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob)
scene = bpy.context.scene
scene.unit_settings.system = 'METRIC'
car = bpy.data.collections.new('Maruti')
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
    'paint': material('Maruti paint', (.70, .70, .69), .55, .28, .8),
    'roof': material('Maruti roof paint', (.70, .70, .69), .55, .3, .8),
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
    'tail': material('Tail lamp', (.5, .012, .008), 0, .12, 0, 1, 0, .25),
    'amber': material('Indicator', (.92, .34, .01), 0, .14, 0, 1, 0, .2),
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
    rx, rz = cen[:, 0] - ax, cen[:, 2] - .268
    d = np.hypot(rx, rz) + 1e-9
    inward = -(n[:, 0] * rx + n[:, 2] * rz) / d
    wheelhouse = (d < .40) & ((np.abs(cen[:, 1]) < .69) | (inward > .45))
    under = (fm == 0) & (n[:, 2] < -.55) & (cen[:, 2] < .45)   # true underbody only, not ledges under the lamps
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




def panel(rows, front=0., back=-.012, bulge=0., inset=0.):
    """A closed slab over a grid of skin points (x, y, z, nx, ny, nz): its face lies `front`
    along the normals (plus `bulge` towards the middle), its back at `back`. `inset` pulls
    the edges in across the skin so a lens sits inside its pocket's rim."""
    R = [[(Vector(p[:3]), Vector(p[3:6])) for p in r] for r in rows]
    nr, nc = len(R), len(R[0])

    def place(i, j, off):
        p, n = R[i][j]
        u, v = (i / (nr - 1)) * 2 - 1, (j / (nc - 1)) * 2 - 1
        b = bulge * (1 - u * u) * (1 - v * v)
        q = p + n * (off + (b if off > back else 0))
        if inset:
            c = R[nr // 2][nc // 2][0]
            d = c - p
            d -= n * d.dot(n)
            q += d.normalized() * inset * (abs(u) ** 8 + abs(v) ** 8) ** .125 if d.length > 1e-6 else Vector()
        return q

    def build(bm):
        F_ = [[bm.verts.new(place(i, j, front)) for j in range(nc)] for i in range(nr)]
        B_ = [[bm.verts.new(place(i, j, back)) for j in range(nc)] for i in range(nr)]
        for i in range(nr - 1):
            for j in range(nc - 1):
                bm.faces.new((F_[i][j], F_[i][j + 1], F_[i + 1][j + 1], F_[i + 1][j]))
                bm.faces.new((B_[i][j], B_[i + 1][j], B_[i + 1][j + 1], B_[i][j + 1]))
        ring = [(0, j) for j in range(nc)] + [(i, nc - 1) for i in range(1, nr)] + \
               [(nr - 1, j) for j in range(nc - 2, -1, -1)] + [(i, 0) for i in range(nr - 2, 0, -1)]
        for k in range(len(ring)):
            a, b = ring[k], ring[(k + 1) % len(ring)]
            bm.faces.new((F_[a[0]][a[1]], B_[a[0]][a[1]], B_[b[0]][b[1]], F_[b[0]][b[1]]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return build


def mirror_rows(rows):
    return [[(p[0], -p[1], p[2], p[3], -p[4], p[5]) for p in r[::-1]] for r in rows]


# Panels from the field.
body = load_part('Body')
load_part('Glass', sharp=60)
x, y, z = anchors['bonnet_hinge']
bonnet = lids.hang(globals(), 'Bonnet', (x, 0, z + .002), -52, ['Bonnet'])
x, y, z = anchors['tailgate_hinge']
tailgate = lids.hang(globals(), 'Tailgate', (x, 0, z + .002), 68, ['Tailgate', 'Tailgate glass'])

# Bumpers: black plastic mouldings lofted over the rows that mesh.py traced, with a rounded
# upper ledge, a groove and slanted ends that follow the wheel arches.
def loft(rows, back=.03):
    def build(bm):
        # Close the section behind with a set-in copy of the first and last rows.
        R_ = [[Vector(p) for p in r] for r in rows]
        V = [[bm.verts.new(p) for p in r] for r in R_]
        n = len(V)
        for i in range(n):
            a, b = V[i], V[(i + 1) % n]
            for j in range(len(a) - 1):
                bm.faces.new((a[j], a[j + 1], b[j + 1], b[j]))
        for e in (0, -1):
            bm.faces.new([r[e] for r in V])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return build


for sx, key, nm in ((1, 'bumper_front', 'F'), (-1, 'bumper_rear', 'R')):
    mesh_object('Bumper ' + nm, loft(anchors[key]), 'rubber', sharp=32)


def bumper_at(y, z, key='bumper_front'):
    """Point and outward normal on a bumper's face."""
    row = min(anchors[key], key=lambda r: abs(r[0][2] - z) + (0 if r is not anchors[key][0] and r is not anchors[key][-1] else 1))
    k = min(range(1, len(row) - 1), key=lambda i: abs(row[i][1] - y))
    a, b = Vector(row[k - 1]), Vector(row[k + 1])
    t = (b - a).normalized()
    n = Vector((t.y, -t.x, 0))
    if n.x * row[k][0] < 0:
        n = -n
    return Vector((row[k][0], y, z)), n


for sy, s in ((1, 'L'), (-1, 'R')):
    # Two-part lamps let into the bumper: amber inboard, clear at the outer end.
    p, n = bumper_at(.506 * sy, .405)
    f = face_frame(p, n)
    out_ = 1 if (f.to_3x3() @ Vector((0, 1, 0))).y * sy > 0 else -1
    mesh_object('Indicator rim ' + s, rbox((.012, .178, .066), .005, f @ Matrix.Translation((-.003, 0, 0))), 'black')
    mesh_object('Indicator ' + s, rbox((.012, .108, .054), .004, f @ Matrix.Translation((0, -out_ * .030, 0))), 'amber')
    mesh_object('Front side lamp ' + s, rbox((.012, .058, .054), .004, f @ Matrix.Translation((0, out_ * .055, 0))), 'clear')
FX = bumper_at(0, .40)[0].x
# Air intake either side of the plate, with body-coloured ribs of the same plastic.
mesh_object('Bumper slot', rbox((.02, .70, .085), .008, Matrix.Translation((FX - .0165, 0, .372))), 'tyre')
for k in (-1, 0, 1):
    mesh_object(f'Bumper slot rib {k}', rbox((.022, .70, .009), .003, Matrix.Translation((FX - .013, 0, .372 + .024 * k))), 'rubber')

hinges = {}
for name, key in (('Door FL', 'hinge_front'), ('Door FR', 'hinge_front'), ('Door RL', 'hinge_rear'), ('Door RR', 'hinge_rear')):
    x, y, z = anchors[key]
    side = 1 if name.endswith('L') else -1
    hinge = empty(name + ' hinge', (x - .004, side * (y + .012), z))
    hinges[name] = hinge
    load_part(name, hinge)
    load_part(name + ' glass', hinge, sharp=60)
    hx, hy, hz = anchors['handle_front' if name[5] == 'F' else 'handle_rear']
    mesh_object(name + ' handle', merged(rbox((.108, .020, .036), .008, Matrix.Translation((hx, side * (hy + .006), hz))),
                                          rbox((.096, .006, .020), .0025, Matrix.Translation((hx, side * (hy + .000), hz - .026)))), 'black', hinge)
    if name[5] == 'F':
        mesh_object(name + ' lock', lathe([(0, .0), (.012, 0), (.012, .005), (0, .006)], 20,
                                          axis_frame(Vector((hx - .048, side * (hy + .002), hz - .072)), (0, side, 0))), 'chrome', hinge)
    if name[5] == 'R':
        # Division bar between the rear door's drop glass and its fixed glass.
        a, b = anchors['division']
        mesh_object(name + ' division bar', bar((a[0], side * (a[1] + .003), a[2]), (b[0], side * (b[1] + .003), b[2]), .016, .012, .003,
                                                (0, side, 0)), 'black', hinge)

# Wheels: 145/70 R12 radials on pressed-steel wheels with small centre caps.
tyre = [(.152, -.055), (.163, -.062), (.185, -.0655), (.212, -.0655), (.234, -.061), (.2475, -.053), (.2532, -.041), (.254, -.022),
        (.254, 0), (.254, .022), (.2532, .041), (.2475, .053), (.234, .061), (.212, .0655), (.185, .0655), (.163, .062), (.152, .055)]


def treaded(profile, segments=240, frame=Matrix(), blocks=52, depth=.0035, rmax=.254):
    def build(bm):
        rings = []
        for r, a in profile:
            ring = []
            for i in range(segments):
                t = 2 * pi * i / segments
                rr = r
                if r > rmax - .001 and abs(a) < .04:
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


wheel = [(.166, .052), (.163, .056), (.158, .057), (.153, .053), (.147, .049), (.141, .045), (.128, .044), (.10, .046), (.075, .05), (.06, .052), (.0, .052)]
cap = [(.034, .052), (.035, .055), (.032, .059), (.023, .0615), (.012, .063), (0, .0635)]


def slots(frame, n=6, r=.112, a=.0458):
    out = []
    for k in range(n):
        t = 2 * pi * (k + .5) / n
        f = frame @ Matrix.Rotation(t, 4, 'Z') @ Matrix.Translation((r, 0, a)) @ Matrix.Rotation(-pi / 2, 4, 'Y')
        out.append(prism([(b, c) for c, b in stadium(.016, .036)], .0012, f, 0))
    return merged(*out)


def nuts(frame, n=4, r=.052, a=.052):
    out = []
    for k in range(n):
        t = 2 * pi * k / n + pi / 4
        f = frame @ Matrix.Translation((r * cos(t), r * sin(t), a))
        out.append(lathe([(0, .012), (.008, .011), (.009, .0), (0, 0)], 6, f))
    return merged(*out)


for name, sx, sy in (('FL', 1, 1), ('FR', 1, -1), ('RL', -1, 1), ('RR', -1, -1)):
    axle = empty('Axle ' + name, (sx * AXLE_X + AXLE_OFFSET, sy * TRACK_Y, AXLE_Z))
    frame = axis_frame(axle.location, (0, sy, 0), (1, 0, 0))
    mesh_object('Tyre ' + name, treaded(tyre, 240, frame), 'tyre', axle, sharp=50)
    mesh_object('Wheel ' + name, lathe(wheel, 64, frame), 'wheel', axle)
    mesh_object('Hub cap ' + name, lathe(cap, 48, frame), 'chrome', axle)
    mesh_object('Wheel nuts ' + name, nuts(frame), 'chrome', axle)
    mesh_object('Wheel slots ' + name, slots(frame), 'tyre', axle)

# Headlamps: rectangular lamps that wrap a little round the front corners, a clear
# lens over a bright reflector set back in the pocket.
hl = anchors['headlamp']
for rows, s in ((hl, 'L'), (mirror_rows(hl), 'R')):
    mesh_object('Headlamp reflector ' + s, panel(rows, -.011, -.016, inset=.004), 'lampglass')
    mesh_object('Headlamp lens ' + s, panel(rows, -.001, -.006, bulge=.003, inset=.0025), 'lens', sharp=60)
    # Prism ribs moulded into the lens, read through it as fine vertical lines.
    ribs = []
    for j in range(2, len(rows[0]) - 2, 2):
        top, bot = rows[1][j], rows[-2][j]
        a = Vector(top[:3]) + Vector(top[3:6]) * -.0062
        z = Vector(bot[:3]) + Vector(bot[3:6]) * -.0062
        ribs.append(bar(a, z, .0016, .0016, .0005, Vector(top[3:6])))
    mesh_object('Headlamp ribs ' + s, merged(*ribs), 'clear')

# Grille: a black panel between the lamps with two rows of slats and the Suzuki 'S'.
gr = [[p + normal for p, normal in zip(row, [[1, 0, 0]] * len(row))] for row in anchors['grille']]
mesh_object('Grille panel', panel(gr, -.012, -.018), 'tyre')
GZ = [r[0][2] for r in anchors['grille']]
for k, zf in enumerate(np.linspace(GZ[0] + .012, GZ[-1] - .012, 5)):
    row = min(anchors['grille'], key=lambda r: abs(r[0][2] - zf))
    pts = [(p[0] - .006, p[1], zf) for p in row[1:-1]]
    mesh_object(f'Grille slat {k}', sweep(pts, superellipse(.0035, .0075, 3, 12), (0, 0, 1), scale=end_taper(pts, .01)), 'black')
# 'MARUTI 800' in the grille, a little to the car's right of centre, and the slanted emblem on the bonnet.
mid = min(anchors['grille'][4], key=lambda p: abs(p[1] + .15))
for txt, dz in (('MARUTI', .632), ('800', .606)):
    text_object('Grille badge ' + txt, txt, .036, axis_frame(Vector((mid[0] + .0005, -.15, dz)), (1, 0, 0)), 'badge', depth=.002)
lip, ln = Vector(anchors['badge']), Vector(anchors['badge_n'])
g = face_frame(lip, ln, (-1, 0, 0)) @ Matrix((((1, 0, 0, 0), (0, 1, .45, 0), (0, 0, 1, 0), (0, 0, 0, 1))))
mesh_object('Bonnet emblem', rbox((.007, .034, .072), .003, g), 'black')
mesh_object('Bonnet emblem inlay', rbox((.004, .020, .030), .001, g @ Matrix.Translation((.003, 0, -.008))), 'badge')

# Amber side markers on the front wings.
x, y, z = anchors['marker']
for sy, s in ((1, 'L'), (-1, 'R')):
    f = face_frame(Vector((x, sy * y, z)), (0, sy, 0))
    f = face_frame(Vector((x, sy * y, z)), Vector((anchors['marker_n'][0], sy * anchors['marker_n'][1], anchors['marker_n'][2])))
    mesh_object('Side marker rim ' + s, rbox((.012, .112, .052), .005, f @ Matrix.Translation((.001, 0, 0))), 'black')
    mesh_object('Side marker ' + s, rbox((.014, .100, .040), .005, f @ Matrix.Translation((.004, 0, 0))), 'amber')

# Tail lamps: tall units filling the rear corners, amber over clear over red.
tl = anchors['tail']
for rows, s in ((tl, 'L'), (mirror_rows(tl), 'R')):
    for nm, mat, sl in (('Tail lamp', 'tail', slice(0, 4)), ('Reversing lamp', 'clear', slice(4, 7)), ('Tail indicator', 'amber', slice(7, 11))):
        mesh_object(f'{nm} {s}', panel(rows[sl], .001, -.012, bulge=.002, inset=.0025), mat, sharp=60)
    mesh_object('Tail lamp back ' + s, panel(rows, -.006, -.016), 'black', sharp=60)

# Number plates: white front, on the bumper; the rear on the tailgate's lower panel.
fz = .372
f = axis_frame(Vector((FX + .008, 0, fz)), (1, 0, 0))
mesh_object('Plate front', rbox((.006, .50, .12), .006, Matrix.Translation((FX + .006, 0, fz))), 'plate')
mesh_object('Plate front rim', rbox((.004, .512, .132), .007, Matrix.Translation((FX + .003, 0, fz))), 'black')
text_object('Plate front text', 'MH 01 AB 8008', .066, f @ Matrix.Translation((0, -.003, .0055)), 'ink')
x, y, z = anchors['plate_rear']
nx, ny, nz = anchors['plate_rear_n']
f = axis_frame(Vector((x, 0, z)), (nx, 0, nz))
g = face_frame(Vector((x, 0, z)), (nx, 0, nz))
mesh_object('Plate rear rim', prism([(-.262, -.068), (.262, -.068), (.262, .068), (-.262, .068)], .012, g @ Matrix.Translation((.006, 0, 0)), .006), 'black')
mesh_object('Plate rear', prism([(-.25, -.06), (.25, -.06), (.25, .06), (-.25, .06)], .008, g @ Matrix.Translation((.009, 0, 0)), .004), 'plate')
text_object('Plate rear text', 'MH 01 AB 8008', .066, f @ Matrix.Translation((0, -.003, .0095)), 'ink')
# Black plate-lamp housings either side of the rear plate.
for sy in (1, -1):
    mesh_object('Plate lamp ' + ('L' if sy > 0 else 'R'), rbox((.045, .055, .07), .012, g @ Matrix.Translation((.018, sy * .295, -.035))), 'black')
# Rear wiper: pivot over the plate, parked up across the tailgate glass.
a, z = (Vector(p) for p in anchors['rear_wiper'])
nrm = Vector((-.97, 0, .25)).normalized()
mesh_object('Rear wiper pivot', lathe([(0, 0), (.014, 0), (.014, .014), (.008, .02), (0, .02)], 20, axis_frame(a, nrm)), 'black')
a2, z2 = a + nrm * .016, z + nrm * .012
mesh_object('Rear wiper arm', bar(a2, z2, .012, .007, .003, nrm), 'black')
mesh_object('Rear wiper blade', bar(a2 + (z2 - a2) * .15 + nrm * .006, z2 + nrm * .006, .018, .012, .003, nrm), 'tyre')
# Tailgate handle and lock over the plate, badges either side.
x, y, z = anchors['tail_handle']
nx, ny, nz = anchors['tail_handle_n']
g = face_frame(Vector((x, 0, z)), (nx, 0, nz))
mesh_object('Tailgate handle', prism([(-.055, -.014), (.055, -.014), (.055, .014), (-.055, .014)], .014, g @ Matrix.Translation((.008, 0, 0)), .006), 'black')
mesh_object('Tailgate lock', lathe([(0, .0), (.011, 0), (.011, .006), (0, .007)], 24, axis_frame(Vector((x - .006, 0, z)), (nx, 0, nz))), 'chrome')
script = axis_frame(Vector((x + .006, .34, z + .002)), (nx, 0, nz))
text_object('Badge Maruti', 'MARUTI', .036, script, 'black', depth=.0015)
text_object('Badge 800', '800', .04, axis_frame(Vector((x + .006, -.36, z + .002)), (nx, 0, nz)), 'black', depth=.0015)

# Black door mirrors on the front doors' window sails; they swing with the doors.
x, y, z = anchors['mirror']
for sy, s in ((1, 'L'), (-1, 'R')):
    door = hinges['Door F' + s]
    mesh_object('Mirror base ' + s, rbox((.10, .022, .07), .012, Matrix.Translation((x, sy * (y + .008), z))), 'black', door)
    mesh_object('Mirror arm ' + s, bar((x - .01, sy * (y + .01), z + .005), (x - .03, sy * (y + .075), z + .02), .018, .022, .006), 'black', door)
    head = Matrix.Translation((x - .035, sy * (y + .135), z + .02)) @ Matrix.Rotation(sy * radians(-8), 4, 'Z')
    mesh_object('Mirror ' + s, rbox((.075, .175, .115), .028, head), 'black', door)
    mesh_object('Mirror glass ' + s, rbox((.004, .155, .095), .016, head @ Matrix.Translation((-.037, 0, 0))), 'reflector', door)

# Wipers parked along the base of the windscreen (right-hand drive: both sweep from the left).
for i, s in ((0, 'L'), (1, 'R')):
    a, b = (Vector(anchors['wiper'][k]) + Vector((.01, 0, .006)) for k in ((0, 1) if i == 0 else (2, 3)))
    mid, d = (a + b) / 2, b - a
    arm = Matrix.Translation(mid) @ Matrix.Rotation(-d.to_2d().angle_signed(Vector((0, 1))), 4, 'Z') @ Matrix.Rotation(radians(-48), 4, 'Y')
    mesh_object('Wiper ' + s, rbox((.012, d.length, .008), .003, arm), 'black')
    mesh_object('Wiper blade ' + s, rbox((.008, d.length * .95, .016), .003, arm @ Matrix.Translation((0, 0, -.008))), 'tyre')

# Drip rails along the roof edges.
g = anchors['gutter']
for sy, nm in ((1, 'L'), (-1, 'R')):
    pts = smooth_path([Vector((p[0], sy * p[1], p[2])) + Vector((0, sy * p[4], p[5])) * .006 for p in g], 3)
    upv = smooth_path([Vector((0, sy * p[4], p[5])) for p in g], 3)
    mesh_object('Drip rail ' + nm, sweep(pts, superellipse(.005, .0035, 3, 16), upv, scale=end_taper(pts, .02)), 'seal', sharp=70)

# Rubber mudflaps behind the wheels.
for nm, xf, tilt in (('F', AXLE_X - .345, 6), ('R', -AXLE_X - .345, 10)):
    for sy, s in ((1, 'L'), (-1, 'R')):
        mesh_object(f'Mudflap {nm}{s}', rbox((.006, .15, .19), .002, Matrix.Translation((xf, sy * .615, .235)) @ Matrix.Rotation(radians(tilt), 4, 'Y')), 'tyre')

# Exhaust tail pipe under the rear bumper, right side.
mesh_object('Exhaust', lathe([(.019, 0), (.021, 0), (.021, .16), (.019, .16)], 24,
                             axis_frame(Vector((-1.64, -.42, .235)), (1, 0, 0))), 'under')

# Cabin: floor, two front seats, a rear bench, dashboard and a right-hand-drive wheel.
mesh_object('Floor', rbox((1.85, .98, .03), .01, Matrix.Translation((-.25, 0, .27))), 'floor')
for nm, cy in (('Seat L', .30), ('Seat R', -.30)):
    mesh_object(nm + ' cushion', rbox((.44, .42, .1), .04, Matrix.Translation((-.12, cy, .44))), 'seat_cloth')
    mesh_object(nm + ' base', rbox((.36, .36, .14), .02, Matrix.Translation((-.12, cy, .33))), 'floor')
    back = Matrix.Translation((-.36, cy, .74)) @ Matrix.Rotation(radians(-16), 4, 'Y')
    mesh_object(nm + ' back', rbox((.1, .42, .5), .04, back), 'seat_cloth')
    rest = Matrix.Translation((-.45, cy, 1.07)) @ Matrix.Rotation(radians(-16), 4, 'Y')
    mesh_object(nm + ' headrest', rbox((.08, .24, .14), .035, rest), 'seat_cloth')
mesh_object('Rear bench cushion', rbox((.42, 1.0, .11), .04, Matrix.Translation((-.86, 0, .45))), 'seat_cloth')
back = Matrix.Translation((-1.09, 0, .72)) @ Matrix.Rotation(radians(-18), 4, 'Y')
mesh_object('Rear bench back', rbox((.1, 1.0, .46), .04, back), 'seat_cloth')
mesh_object('Parcel shelf', rbox((.26, 1.0, .015), .005, Matrix.Translation((-1.32, 0, .90))), 'trim')
mesh_object('Dashboard', rbox((.24, 1.16, .16), .05, Matrix.Translation((.55, 0, .86))), 'dash')
mesh_object('Dash top', rbox((.26, 1.16, .035), .015, Matrix.Translation((.56, 0, .94))), 'dash')
dial = axis_frame(Vector((.43, -.33, .885)), (-1, 0, .25))
steer = axis_frame(Vector((.30, -.33, .87)), (-cos(radians(30)), 0, sin(radians(30))))
rim = [(.175 + .012 * cos(2 * pi * k / 16), .012 * sin(2 * pi * k / 16)) for k in range(17)]
mesh_object('Steering wheel', lathe(rim, 72, steer), 'bakelite')
mesh_object('Steering hub', lathe([(0, .035), (.04, .033), (.05, .0), (.025, -.03)], 32, steer), 'bakelite')
for t in (pi * .5, pi * 1.5, pi * 1.0):
    sp = steer @ Matrix.Rotation(t, 4, 'Z') @ Matrix.Translation((.11, 0, 0))
    mesh_object(f'Steering spoke {t:.1f}', rbox((.14, .022, .008), .004, sp), 'bakelite')
col_start = steer @ Vector((0, 0, -.03))
mesh_object('Steering column', lathe([(.022, 0), (.022, .26), (0, .26)], 24, axis_frame(col_start, (1, 0, -.55))), 'bakelite')


# Hooded instrument pod: speedometer, and fuel and temperature beside it.
mesh_object('Instrument binnacle', rbox((.10, .33, .125), .028, Matrix.Translation((.452, -.33, .918)) @ Matrix.Rotation(radians(12), 4, 'Y'), 5), 'dash')
face = axis_frame(Vector((.4015, -.33, .925)), (-cos(radians(12)), 0, sin(radians(12))))
mesh_object('Instrument panel', rbox((.27, .100, .004), .0018, face), 'gauge')
cabin.gauge(globals(), 'Speedometer', face @ Matrix.Translation((.045, 0, .0025)), .044, 140, 20, bezel='black', unit='km/h')
cabin.gauge(globals(), 'Fuel gauge', face @ Matrix.Translation((-.052, .022, .0025)), .021, 4, 1, .8, labels=['E', '', '', '', 'F'], sweep=180, bezel='black')
cabin.gauge(globals(), 'Temperature gauge', face @ Matrix.Translation((-.052, -.024, .0025)), .021, 4, 1, 1.4, labels=['C', '', '', '', 'H'], sweep=180, bezel='black')
mesh_object('Radio', rbox((.012, .18, .052), .004, Matrix.Translation((.432, 0, .845))), 'black')
mesh_object('Radio knobs', merged(*[lathe([(.0095, 0), (.0095, .012), (0, .013)], 20, axis_frame(Vector((.427, y, .845)), (-1, 0, 0))) for y in (-.072, .072)]), 'chrome')
mesh_object('Face vents', merged(*[rbox((.010, .10, .0045), .0018, Matrix.Translation((.431, y, z))) for y in (-.055, .055, .50) for z in (.888, .897, .906, .915)]), 'black')
cabin.fit(globals(), steer, .285, .675, .780, .98, .50, -.33, lever=((.24, 0, .285), (.175, 0, .545)), mirror=(.268, 0, 1.293),
          posts=[((-.405, cy, .94), (-.442, cy, 1.05)) for cy in (.30, -.30)])
mesh_object('Exhaust hangers', merged(bar((-1.56, -.42, .250), (-1.56, -.42, .300), .020, .006, .002, (1, 0, 0))), 'tyre')


# Moulded rubber seals round the windscreen and rear window, covering the cut edges inside and out.
seals = json.loads((parts / 'seals.json').read_text())
for key, nm in (('screen', 'Windscreen seal'), ('backlight', 'Rear window seal')):
    q = seals[key]
    ups = [Vector(a[3:6]) for a in q]
    mesh_object(nm, sweep([Vector(a[:3]) + n * .0005 for a, n in zip(q, ups)], superellipse(1, .0036, 2.6, 14), ups, closed=True, scale=[(a[6], 1) for a in q]), 'seal', sharp=70)
    mesh_object(nm + ' inner', sweep([Vector(a[7:10]) for a in q], superellipse(1, .0050, 2.6, 12), ups, closed=True, scale=[(a[10], 1) for a in q]), 'seal', sharp=70)

# The bonnet and tailgate carry what is fixed to them. An engine bay and a boot floor lie under them.
lids.ride(bonnet, 'Bonnet emblem*')
lids.ride(tailgate, 'Rear window seal*', 'Plate rear*', 'Plate lamp*', 'Rear wiper*', 'Tailgate handle', 'Tailgate lock', 'Badge Maruti', 'Badge 800')
lids.engine(globals(), bonnet, .80, 1.46, .26, .575, size=(.34, .42, .36))
lids.boot_floor(globals(), -1.14, -1.50, .46, .50)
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
report.update(lids.check(globals(), [bonnet, tailgate]))
print('CLEARANCE', json.dumps(report))
(out / 'clearance.json').write_text(json.dumps(report, indent=1))

tris = sum(len(o.data.polygons) for o in car.objects if o.type == 'MESH')
print('TRIANGLES', tris, 'OBJECTS', len(car.objects))
bpy.ops.wm.save_as_mainfile(filepath=str(out / 'maruti.blend'))
bpy.ops.export_scene.gltf(filepath=str(out / 'maruti.glb'), export_format='GLB', export_apply=True,
                          export_yup=True, export_cameras=False, export_lights=False)
print('saved', out)
