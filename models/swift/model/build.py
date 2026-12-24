"""Assemble the Maruti Suzuki Swift in BlenderCLI.

blender model/build.py PARTS_DIR OUT_DIR [decimate_ratio]

Loads the polygonised panels from mesh.py, adds the turned and boxed trim
(wheels, lamps, grille, bumpers, mirrors, handles, wipers, cabin), sets the hinge and
axle pivots, checks door and wheel clearance with bl_shape.sweep, then saves
swift.blend and exports swift.glb.
"""
import json
import sys
from math import copysign, cos, hypot, sin, pi, radians, sqrt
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

AXLE_X, AXLE_Z, TRACK_Y = 1.225, (.302, .302), (.757, .760)   # front, rear
AXLE_OFFSET = 0.


for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob)
scene = bpy.context.scene
scene.unit_settings.system = 'METRIC'
car = bpy.data.collections.new('Swift')
scene.collection.children.link(car)


def material(name, rgb, metal=0., rough=.4, coat=0., alpha=1., transmission=0., glow=0., sheen=.5):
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
    p.inputs['Specular IOR Level'].default_value = sheen
    if glow:
        p.inputs['Emission Color'].default_value = (*rgb, 1)
        p.inputs['Emission Strength'].default_value = glow
    if alpha < 1:
        m.surface_render_method = 'BLENDED'
    return m


M = {
    'paint': material('Swift paint', (.50, .008, .006), .60, .36, 1.),
    'roof': material('Swift roof paint', (.010, .011, .014), .2, .20, 1.),
    'trim': material('Cabin trim', (.045, .045, .048), 0, .65),
    'seal': material('Window rubber', (.018, .018, .02), 0, .55),
    'chrome': material('Chrome', (.93, .93, .95), 1, .06),
    'black': material('Satin black', (.012, .012, .014), .2, .45),
    'glass': material('Glass', (.36, .42, .42), 0, .02, 0, .38, 1),
    'under': material('Underbody', (.02, .02, .022), 0, .8),
    'tyre': material('Tyre rubber', (.009, .009, .01), 0, .7),
    'wheel': material('Machined alloy', (.80, .80, .81), .9, .24),
    'lens': material('Headlamp glass', (.93, .95, .97), 0, .03, 0, .10, 1, sheen=.15),
    'lampglass': material('Headlamp', (.24, .25, .27), .6, .34, .2, 1, 0, .02),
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
M.update({
    'smoke': material('Lamp housing', (.008, .009, .011), 0, .70, sheen=.06),
    'gloss': material('Gloss black', (.008, .008, .009), .1, .16, 1.),
    'flasher': material('Lamp reflector', (.34, .35, .37), .80, .20, .2, 1, 0, .01),
    'drl': material('Daytime lamp', (.90, .93, .96), 0, .18, 0, 1, 0, .25),
    'silver': material('Satin silver', (.55, .56, .58), .85, .30),
    'grey': material('Skid plate grey', (.10, .102, .108), .4, .42),
    'disc': material('Brake disc', (.40, .40, .41), .9, .38),
    'screen': material('Touch screen', (.004, .010, .018), 0, .12, .6),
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
    rx, rz = cen[:, 0] - ax, cen[:, 2] - .302
    d = np.hypot(rx, rz) + 1e-9
    inward = -(n[:, 0] * rx + n[:, 2] * rz) / d
    wheelhouse = (d < .40) & ((np.abs(cen[:, 1]) < .82) | (inward > .45))
    under = (fm == 0) & (n[:, 2] < np.where(cen[:, 0] > 1.55, -.86, -.55)) & (cen[:, 2] < np.where(cen[:, 0] > 1.55, .26, .45))   # true underbody only, not ledges under the lamps
    slots = [M[swap.get(k, k)] for k in IDS] + [M['roof'], M['amber'], M['lampglass'], M['tail'], M['smoke'], M['under']]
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
        mod.ratio = min(1, (kept + (len(f) - kept) * ratio * (4 if name.endswith('lass') else 5 if name.startswith(('Door', 'Bonnet', 'Tailgate', 'Boot')) else 1)) / len(f))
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
    cu.offset = size * .036 if body in ('SWIFT', *'SWIFT') and globals().get('HEAVY') else 0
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
bonnet = lids.hang(globals(), 'Bonnet', (1.075, 0, .945), -44, ['Bonnet'])
tailgate = lids.hang(globals(), 'Tailgate', (-1.203, 0, 1.466), 72, ['Tailgate', 'Tailgate glass'])
hinges = {}
for name in ('Door FL', 'Door FR', 'Door RL', 'Door RR'):
    front, side = name[5] == 'F', 1 if name.endswith('L') else -1
    x, y, z = anchors['hinge_front' if front else 'hinge_rear'][:3]
    hinge = hinges[name] = empty(name + ' hinge', (x - .004, side * (y + .014), z))
    load_part(name, hinge)
    load_part(name + ' glass', hinge, sharp=60)
    # Body-coloured pull handle over a dished finger recess.
    hx, hy, hz, nx, ny, nz = anchors['handle_front' if front else 'handle_rear']
    f = face_frame(Vector((hx, side * hy, hz)), (nx, side * ny, nz))
    grip = [f @ Vector((q, v, .004)) for v, q in ((-.098, .004), (-.082, .016), (-.055, .026), (0, .030), (.055, .026), (.082, .016), (.098, .004))]
    grip = smooth_path(grip, 5)
    mesh_object(name + ' handle', merged(sweep(grip, superellipse(.0075, .0145, 3, 18), (0, 0, 1), scale=end_taper(grip, .02, .45)),
                                         rbox((.012, .020, .024), .005, f @ Matrix.Translation((.001, .094, .004))),
                                         rbox((.012, .020, .024), .005, f @ Matrix.Translation((.001, -.094, .004)))), 'paint', hinge, sharp=60)
    pts = [Vector((a[0], side * (a[1] + .001), a[2])) for a in anchors['belt'][0 if front else 1]]
    mesh_object(name + ' waist seal', sweep(pts, superellipse(.0100, .0032, 3, 14), [Vector((0, side * a[4], a[5])) for a in anchors['belt'][0 if front else 1]],
                                            scale=end_taper(pts, .01)), 'seal', hinge)


# Wheels: 185/65 R15 on eight-spoke machined alloys.
def tyre_profile(R, W):
    r0 = .1905
    h = R - r0
    half = [(0, .84), (.10, .93), (.32, 1.0), (.58, .985), (.80, .93), (.93, .84), (.985, .68), (1.0, .40), (1.0, 0)]
    left = [(r0 + h * a, -W / 2 * b) for a, b in half]
    return left + [(r, -w) for r, w in left[-2::-1]]


def treaded(profile, segments=256, frame=Matrix(), blocks=64, depth=.0040):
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


# The Suzuki S in a unit square (right, up), traced from the maker's photograph of the tailgate.
_HALF = [(.013, .500), (-.260, .335), (-.545, .205), (.148, -.237), (.113, -.261), (-.147, -.102), (-.268, -.072), (-.390, -.090), (-.544, -.146)]
S_FULL = _HALF + [(-a, -b) for a, b in _HALF]


def suzuki(size, frame, depth=.004):
    """Badge in the frame's local (y, z), standing along x."""
    return prism([(a * size, b * size) for a, b in S_FULL], depth, frame @ Matrix.Translation((depth, 0, 0)), depth * .3)


TO_Z = Matrix(((0, 1, 0, 0), (0, 0, 1, 0), (1, 0, 0, 0), (0, 0, 0, 1)))      # local x to z, y to x, z to y


barrel = [(.1885, -.070), (.196, -.072), (.196, -.064), (.186, -.058), (.176, -.030), (.172, .010), (.176, .044), (.184, .060), (.190, .066), (.1965, .067), (.1965, .060), (.1905, .058)]
for name, sx, sy in (('FL', 1, 1), ('FR', 1, -1), ('RL', -1, 1), ('RR', -1, -1)):
    e = 0 if sx > 0 else 1
    axle = empty('Axle ' + name, (sx * AXLE_X, sy * TRACK_Y[e], AXLE_Z[e]))
    frame = axis_frame(axle.location, (0, sy, 0), (1, 0, 0))
    mesh_object('Tyre ' + name, treaded(tyre_profile(.3095, .185), 256, frame), 'tyre', axle, sharp=50)
    mesh_object('Wheel rim ' + name, lathe(barrel, 96, frame, cap=False), 'gloss', axle)
    mesh_object('Wheel lip ' + name, lathe([(.1845, .0600), (.1900, .0668), (.1962, .0676), (.1968, .0610)], 96, frame, cap=False), 'wheel', axle)
    spokes, faces = [], []
    for k in range(8):
        # Each spoke has a straight leading edge and a flared trailing one, so the wheel looks as if it turns.
        a = frame @ Matrix.Rotation(2 * pi * k / 8 + .12, 4, 'Z') @ Matrix.Rotation(-pi / 2, 4, 'Y')
        flat = [(.0175, .070), (.0145, .115), (.0165, .186), (-.0520, .184), (-.0390, .150), (-.0235, .110), (-.0165, .070)]
        tilt = Matrix.Translation((.050, 0, .125)) @ Matrix.Rotation(radians(-5), 4, 'Y') @ Matrix.Translation((0, 0, -.125))
        f = a @ tilt
        spokes.append(prism(flat, .026, f, .0030))
        inner = [(.0150, .092), (.0125, .116), (.0142, .184), (-.0498, .182), (-.0368, .150), (-.0212, .110), (-.0140, .092)]
        faces.append(prism(inner, .0030, f @ Matrix.Translation((.0012, 0, 0)), .0008))
    mesh_object('Wheel spokes ' + name, merged(*spokes), 'gloss', axle)
    mesh_object('Wheel faces ' + name, merged(*faces), 'wheel', axle)
    mesh_object('Wheel hub ' + name, lathe([(.060, .012), (.078, .018), (.081, .040), (.076, .0450), (.060, .0455), (.034, .0450), (.031, .0500), (.027, .0520), (0, .0525)], 72, frame), 'gloss', axle)
    mesh_object('Wheel badge ' + name, suzuki(.036, frame @ Matrix.Translation((0, 0, .0520)) @ TO_Z, .0020), 'silver', axle)
    bolts = []
    for k in range(4):
        f = frame @ Matrix.Rotation(pi / 2 * k + .12, 4, 'Z') @ Matrix.Translation((.050, 0, 0))
        bolts.append(lathe([(0, .0600), (.0060, .0595), (.0092, .0565), (.0098, .044)], 6, f))
    mesh_object('Wheel bolts ' + name, merged(*bolts), 'silver', axle)
    mesh_object('Brake ' + name, lathe([(0, .004), (.075, .004), (.080, -.004), (.121 if not e else .100, -.004), (.121 if not e else .100, -.018), (0, -.018)], 72, frame), 'disc' if not e else 'under', axle)

# Grille: an open net of wide, flattened cells, inside a dark surround with a bright lower edge.
grid = np.array(anchors['grille'])           # rows by height, columns by y
ry, rz = grid[0, :, 1], grid[:, 0, 2]


def skin_x(y, z):
    j = np.clip((y - ry[0]) / (ry[1] - ry[0]), 0, len(ry) - 1.001)
    i = np.clip((z - rz[0]) / (rz[1] - rz[0]), 0, len(rz) - 1.001)
    a, b = int(i), int(j)
    u, v = i - a, j - b
    X = grid[:, :, 0]
    return float((X[a, b] * (1 - u) + X[a + 1, b] * u) * (1 - v) + (X[a, b + 1] * (1 - u) + X[a + 1, b + 1] * u) * v)


rimpts = [Vector(p[:3]) for p in anchors['grille_rim']]
ring2 = np.array([(p.y, p.z) for p in rimpts])


def inside(y, z):
    c, j = False, len(ring2) - 1
    for i in range(len(ring2)):
        (y0, z0), (y1, z1) = ring2[i], ring2[j]
        if (z0 > z) != (z1 > z) and y < (y1 - y0) * (z - z0) / (z1 - z0) + y0:
            c = not c
        j = i
    return c


# Each column steps up from the one inside it, so the bright edges run as stairs from the middle outwards; the
# slopes that would close the hexagons are there too, but set back and dark.
blades, webs = [], []
PW, PH, RISE = .080, .0540, .0275


def run(q0, q1, back, *shape):
    n = max(1, round(hypot(q1[0] - q0[0], q1[1] - q0[1]) / .012))
    for i in range(n):
        q = [(q0[0] + (q1[0] - q0[0]) * t, q0[1] + (q1[1] - q0[1]) * t) for t in (i / n, (i + 1) / n)]
        if all(inside(*w) for w in q):
            p0, p1 = (Vector((skin_x(*w) - back, *w)) for w in q)
            d = (p1 - p0).normalized() * .0009
            yield bar(p0 - d, p1 + d, *shape, (1, 0, 0))


for c in range(-6, 7):
    side = 1 if c >= 0 else -1
    for k in range(-6, 5):
        cy, cz = c * PW, .612 + k * PH + abs(c) * RISE
        flat = (cy - .030, cz), (cy + .030, cz)
        slopes = [((cy + .030 * o, cz), (cy + .050 * o, cz + RISE)) for o in ((1, -1) if c == 0 else (side,))]
        falls = [((cy + .030 * o, cz), (cy + .050 * o, cz + RISE - PH)) for o in ((1, -1) if c == 0 else (side,))]
        for q in [flat] + slopes:
            webs += run(*q, .026, .0042, .034, .0012)
            blades += run(*q, .0085, .0036, .0030, .0010)
        for q in falls:
            webs += run(*q, .034, .0060, .022, .0012)
mesh_object('Grille net', merged(*webs), 'gloss', sharp=50)
mesh_object('Grille edges', merged(*blades), 'grey', sharp=50)
mesh_object('Grille surround', sweep([p + Vector((-.002, 0, 0)) for p in rimpts], superellipse(.0085, .0075, 3, 14), (1, 0, 0), closed=True), 'grey', sharp=60)
low = [p + Vector((.0050, 0, 0)) for p in rimpts if p.z < .630]
cut = max(range(len(low)), key=lambda i: (low[(i + 1) % len(low)] - low[i]).length)
low = low[cut + 1:] + low[:cut + 1]
mesh_object('Grille bright edge', sweep(low, superellipse(.0070, .0062, 3, 14), (1, 0, 0), scale=end_taper(low, .10, .15)), 'silver', sharp=60)
mesh_object('Radiator', rbox((.02, .80, .34), .004, Matrix.Translation((1.880, 0, .58))), 'black')
# Lower intake: two bars and upright ties, over the grey skid edge.
row = [Vector(p[:3]) for p in anchors['intake']]
bars = [sweep([p + Vector((-.030, 0, dz)) for p in row if abs(p.y) < w], superellipse(.0045, .010, 3, 12), (1, 0, 0)) for dz, w in ((-.020, .33),)]
bars += [rbox((.012, .006, .080), .002, Matrix.Translation((skin_x(y, .43) - .036, y, .339))) for y in (-.27, -.135, 0, .135, .27)]
mesh_object('Intake bars', merged(*bars), 'black')
lip = [Vector(p[:3]) + Vector((.001, 0, 0)) for p in anchors['lip']]
mesh_object('Skid edge', sweep(lip, superellipse(.0110, .0075, 2.8, 16), (1, 0, 0), scale=end_taper(lip, .10, .15)), 'silver', sharp=60)

# Badges. The name is set in wide, leaning capitals.
BOLD = Matrix(((1.42, .42, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)))
HEAVY = True
a = anchors['badge']
mesh_object('Badge front', suzuki(.088, face_frame(Vector(a[:3]), a[3:6]), .008), 'chrome')
a = anchors['badge_rear']
mesh_object('Badge rear', suzuki(.076, face_frame(Vector(a[:3]), a[3:6]), .007), 'chrome')
q = anchors['swift']


def along(t):
    i = min(max(t, 0), .9999) * (len(q) - 1)
    k = int(i)
    A, B = (np.array(q[j]) for j in (k, k + 1))
    m = A + (B - A) * (i - k)
    return Vector(m[:3]), Vector(m[3:6])


cabin.glyphs(globals(), 'Badge swift', [(c, .033, axis_frame(along(t)[0] + along(t)[1] * .0015, along(t)[1]) @ BOLD) for c, t in zip('SWIFT', (.09, .37, .59, .74, .93))], 'chrome', .0020)

# Lamps: mesh.py cut the lenses out of the body's own skin, so they sit flush.
for s, sy in (('L', 1), ('R', -1)):
    load_part('Headlamp back ' + s, sharp=60)
    load_part('Headlamp DRL ' + s, sharp=60)
    load_part('Headlamp bezel ' + s, sharp=60, swap={'glass': 'gloss'})
    ob = bpy.data.objects['Headlamp DRL ' + s]
    ob.data.materials.clear()
    ob.data.materials.append(M['drl'])
    load_part('Headlamp lens ' + s, sharp=60, swap={'glass': 'lens'})
    load_part('Tail lamp ' + s, sharp=60)
    load_part('Reflector ' + s, sharp=60)
    # Projector: a lens in a dark tunnel, in the corner of the L.
    a = anchors['projector']
    p = Vector((a[0] + .004, sy * a[1], a[2]))
    f = axis_frame(p, (1, sy * .10, 0))
    mesh_object('Headlamp projector ' + s, lathe([(0, .0120), (.008, .0110), (.0145, .0080), (.0185, .0030), (.0190, -.006)], 40, f), 'reflector')
    mesh_object('Headlamp shroud ' + s, lathe([(.0195, -.006), (.0205, .0040), (.0225, .0060), (.0240, .0040), (.0245, -.020)], 40, f, cap=False), 'gloss')
    # The clear strip under the L is a field of small tilted mirrors, which light up as the indicator.
    def tiles(bm, q=np.array(anchors['strip']) * ([1, sy, 1] * 2)):
        rng = np.random.default_rng(7)
        for i in range(q.shape[0] - 1):
            for j in range(q.shape[1] - 1):
                c = [q[i, j], q[i, j + 1], q[i + 1, j + 1], q[i + 1, j]]
                mid = sum(k[:3] for k in c) / 4
                n = Vector(c[0][3:6])
                vs = [bm.verts.new(Vector(mid + (k[:3] - mid) * .93) + n * float(rng.uniform(-.0016, .0024))) for k in c]
                top = bm.verts.new(Vector(mid) + n * float(rng.uniform(.0010, .0036)))
                for u in range(4):
                    v = (vs[u], vs[(u + 1) % 4], top)
                    bm.faces.new(v if sy > 0 else v[::-1])
    mesh_object('Headlamp indicator ' + s, tiles, 'flasher', smooth=False)
    # Fog lamp: a rounded square of cut glass between two ribs, in a framed black pocket.
    a = anchors['fog_front']
    p = Vector((a[0] - .024, sy * a[1], a[2]))
    f = axis_frame(p, (1, sy * .30, 0))

    def cut_glass(bm, f=f):
        rng, n, g = np.random.default_rng(3), 7, {}
        for i in range(n + 1):
            for j in range(n + 1):
                a_, b_ = 2 * i / n - 1, 2 * j / n - 1
                k = 1 / (1 + (abs(a_) ** 4 + abs(b_) ** 4) ** .25 - max(abs(a_), abs(b_))) if a_ or b_ else 1
                a_, b_ = a_ * k, b_ * k
                r = min(1, max(abs(a_), abs(b_)))
                g[i, j] = bm.verts.new(f @ Vector((.0235 * a_, .0225 * b_, .0125 - .008 * r ** 3 + (float(rng.uniform(-.0014, .0014)) if r < .9 else -.004))))
        for i in range(n):
            for j in range(n):
                q = g[i, j], g[i + 1, j], g[i + 1, j + 1], g[i, j + 1]
                for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3])) if (i + j) % 2 else ((q[0], q[1], q[3]), (q[1], q[2], q[3])):
                    bm.faces.new(t)
    mesh_object('Fog lamp ' + s, cut_glass, 'flasher', smooth=False)
    ring = [f @ Vector((.0255 * copysign(abs(cos(t)) ** .5, cos(t)), .0245 * copysign(abs(sin(t)) ** .5, sin(t)), .003)) for t in np.linspace(0, 2 * pi, 48, endpoint=False)]
    mesh_object('Fog lamp ring ' + s, sweep(ring, superellipse(.0022, .0075, 3, 10), (1, 0, 0), closed=True), 'black')
    rim = [Vector((q[0] - .007, sy * q[1], q[2])) for q in anchors['fog_rim']]
    ribs = []
    for r in anchors['fog_ribs']:
        w = [Vector((q[0] - .015, sy * q[1], q[2])) for q in r]
        ribs.append(sweep(w, superellipse(.0034, .0060, 2.6, 12), (1, 0, 0)))
    mesh_object('Fog lamp frame ' + s, merged(sweep(rim, superellipse(.0034, .0050, 2.6, 12), (1, 0, 0), closed=True), *ribs), 'black')
a = anchors['stop']
f = face_frame(Vector(a[:3]), a[3:6])
mesh_object('High stop lamp', prism([(-.098, -.010), (.098, -.010), (.084, .010), (-.084, .010)], .014, f @ Matrix.Translation((.0035, 0, 0)), .003), 'tail')
a = anchors['gate_button']
f = face_frame(Vector(a[:3]), a[3:6])
mesh_object('Tailgate button', rbox((.012, .036, .026), .005, f @ Matrix.Translation((.003, 0, 0)), 4), 'gloss')
mesh_object('Parking sensors', merged(*[lathe([(0, .0022), (.0085, .0020), (.0098, .0008), (.0100, -.004)], 28, axis_frame(Vector(p[:3]), p[3:6])) for p in anchors['sensors']]), 'paint')

# Number plates.
a = anchors['plate_front']
px = max(skin_x(y, z) for y in (-.25, -.12, 0, .12, .25) for z in (.46, .57)) + .006
mesh_object('Plate front rim', rbox((.008, .512, .132), .003, Matrix.Translation((px, 0, .515))), 'black')
mesh_object('Plate front', rbox((.004, .50, .12), .0019, Matrix.Translation((px + .0045, 0, .515))), 'plate')
text_object('Plate front text', 'SWIFT', .090, axis_frame(Vector((px + .0068, 0, .512)), (1, 0, 0)) @ BOLD, 'ink')
x, y, z, nx, ny, nz = anchors['plate_rear']
g = face_frame(Vector((x + .016, 0, z)), (nx, 0, nz))
f = axis_frame(Vector((x + .016, 0, z)), (nx, 0, nz))
mesh_object('Plate rear rim', prism([(-.256, -.066), (.256, -.066), (.256, .066), (-.256, .066)], .014, g @ Matrix.Translation((.004, 0, 0)), .003), 'black')
mesh_object('Plate rear', prism([(-.25, -.06), (.25, -.06), (.25, .06), (-.25, .06)], .008, g @ Matrix.Translation((.007, 0, 0)), .002), 'plate')
text_object('Plate rear text', 'SWIFT', .090, f @ Matrix.Translation((0, -.003, .0072)) @ BOLD, 'ink')
for s, sy in (('L', 1), ('R', -1)):
    mesh_object('Plate lamp ' + s, rbox((.012, .034, .008), .003, Matrix.Translation((x + .010, sy * .085, .5800))), 'lampglass')

# Door mirrors: gloss black shells with an indicator strip, on a foot at the waist.
for s, sy in (('L', 1), ('R', -1)):
    door_ = hinges['Door F' + s]
    x, y, z = anchors['mirror'][:3]
    head = Matrix.Translation((.560, sy * .872, 1.092)) @ Matrix.Rotation(radians(-10 * sy), 4, 'Z')
    foot, top = Vector((.612, sy * (y - .004), z - .006)), Vector((.575, sy * .815, 1.050))
    mesh_object('Mirror foot ' + s, sweep(smooth_path([foot, foot * .5 + top * .5 + Vector((0, 0, -.006)), top], 5), superellipse(.030, .012, 2.6, 20), (0, 0, 1)), 'gloss', door_)

    def mirror_shell(bm, head=head, sy=sy):
        bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=28, radius=1)
        for v in bm.verts:
            p = v.co
            q_ = [copysign(abs(c) ** .66, c) for c in p]
            u = q_[1] * sy
            v.co = Vector((max(q_[0] * (.084 - .018 * u), -.026), q_[1] * .104, q_[2] * (.073 - .008 * u) + .006 * u))
        bmesh.ops.transform(bm, matrix=head, verts=bm.verts)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh_object('Mirror ' + s, mirror_shell, 'roof', door_, sharp=50)
    mesh_object('Mirror glass ' + s, rbox((.003, .166, .102), .0014, head @ Matrix.Translation((-.0270, 0, .002))), 'reflector', door_)
    strip = [head @ Vector((.085 * (1 - abs(t) ** 2.6 * .42) - .010 * t + .0005, sy * .099 * t, -.012 + .006 * t)) for t in np.linspace(.10, .97, 14)]
    mesh_object('Mirror indicator ' + s, sweep(strip, superellipse(.0045, .0045, 3, 12), (0, 0, 1), scale=end_taper(strip, .012, .3)), 'amber', door_)

# Windscreen wipers, parked towards the car's left, and the single rear wiper.
for i, (pv, bl) in enumerate(zip(anchors['wiper'], anchors['blade'])):
    n = Vector(pv[0][3:6])
    pts = [Vector(p[:3]) + Vector(p[3:6]) * .013 for p in bl]
    a, b = Vector(pv[0][:3]) + n * .014, pts[2] + Vector(bl[2][3:6]) * .010
    mesh_object(f'Wiper pivot {i}', lathe([(.020, -.022), (.019, .0), (.013, .010), (0, .012)], 28, axis_frame(a, n)), 'black')
    mesh_object(f'Wiper arm {i}', bar(a, b, .015, .008, .003, n), 'black')
    ups = [Vector(bl[min(4, k // 6)][3:6]) for k in range(25)]
    pts = smooth_path(pts, 6)
    mesh_object(f'Wiper blade {i}', sweep(pts, superellipse(.0055, .0085, 3, 12), ups, scale=end_taper(pts, .02)), 'tyre')
p0 = anchors['rear_wiper'][0]
n = Vector(p0[3:6])
a = Vector(p0[:3]) + n * .012
bl = anchors['rear_blade']
pts = smooth_path([Vector(p[:3]) + Vector(p[3:6]) * .010 for p in bl], 6)
mid = pts[len(pts) // 2] + n * .012
mesh_object('Rear wiper pivot', lathe([(.024, -.014), (.024, .008), (.018, .018), (0, .020)], 32, axis_frame(a, n)), 'black')
mesh_object('Rear wiper arm', bar(a + n * .008, mid, .020, .010, .004, n), 'black')
mesh_object('Rear wiper blade', sweep(pts, superellipse(.0055, .0080, 3, 12), n, scale=end_taper(pts, .03)), 'tyre')

# Roof aerial.
a = Vector(anchors['antenna'][:3])
mesh_object('Aerial base', lathe([(0, .020), (.010, .018), (.019, .008), (.022, -.003)], 32, Matrix.Translation(a)), 'gloss')
mesh_object('Aerial', lathe([(.0045, 0), (.0035, .08), (.0022, .20), (0, .203)], 14, axis_frame(a + Vector((0, 0, .012)), (-.55, 0, 1))), 'black')

# Exhaust and what shows underneath.
mesh_object('Exhaust', lathe([(.016, 0), (.019, 0), (.019, .12), (.016, .12)], 24, axis_frame(Vector((-1.700, -.38, .318)), (1, 0, 0))), 'silver')
mesh_object('Silencer', rbox((.24, .42, .14), .05, Matrix.Translation((-1.50, -.22, .330)), 5), 'under')
mesh_object('Rear axle beam', rbox((.09, 1.10, .07), .025, Matrix.Translation((-1.225, 0, .300))), 'under')

# Cabin: all-black, right-hand drive.
FL = .275
mesh_object('Floor', rbox((1.72, 1.30, .03), .01, Matrix.Translation((-.09, 0, FL))), 'floor')
for nm, cy in (('Seat L', .36), ('Seat R', -.36)):
    mesh_object(nm + ' cushion', rbox((.50, .48, .13), .05, Matrix.Translation((.08, cy, .53)), 5), 'seat_cloth')
    mesh_object(nm + ' bolsters', merged(*[rbox((.44, .085, .10), .04, Matrix.Translation((.07, cy + q_ * .205, .575)), 5) for q_ in (1, -1)]), 'dash')
    mesh_object(nm + ' base', rbox((.40, .40, .19), .02, Matrix.Translation((.08, cy, .38))), 'floor')
    back = Matrix.Translation((-.225, cy, .83)) @ Matrix.Rotation(radians(-18), 4, 'Y')
    mesh_object(nm + ' back', rbox((.11, .46, .60), .05, back, 5), 'seat_cloth')
    mesh_object(nm + ' wings', merged(*[rbox((.14, .075, .46), .034, back @ Matrix.Translation((.020, q_ * .205, -.02)), 5) for q_ in (1, -1)]), 'dash')
    mesh_object(nm + ' headrest', rbox((.09, .26, .17), .042, Matrix.Translation((-.345, cy, 1.205)) @ Matrix.Rotation(radians(-14), 4, 'Y'), 5), 'seat_cloth')
mesh_object('Rear bench cushion', rbox((.48, 1.16, .14), .05, Matrix.Translation((-.76, 0, .56)), 5), 'seat_cloth')
back = Matrix.Translation((-1.045, 0, .85)) @ Matrix.Rotation(radians(-22), 4, 'Y')
mesh_object('Rear bench back', merged(rbox((.11, .46, .56), .045, back @ Matrix.Translation((0, .345, 0)), 5), rbox((.11, .67, .56), .045, back @ Matrix.Translation((0, -.225, 0)), 5)), 'seat_cloth')
for nm, cy in (('L', .36), ('R', -.36)):
    mesh_object('Rear headrest ' + nm, rbox((.075, .25, .14), .035, Matrix.Translation((-1.165, cy, 1.165)) @ Matrix.Rotation(radians(-18), 4, 'Y'), 5), 'seat_cloth')
mesh_object('Parcel shelf', rbox((.30, 1.02, .014), .005, Matrix.Translation((-1.36, 0, 1.030))), 'trim')
lids.boot_floor(globals(), -1.16, -1.70, .52, .455)

# Dashboard with the satin strip, floating screen, vents and hooded dials.
mesh_object('Dashboard', rbox((.36, 1.30, .24), .07, Matrix.Translation((.735, 0, .860)), 5), 'dash')
mesh_object('Dash top', rbox((.50, 1.28, .07), .03, Matrix.Translation((.815, 0, .960)), 5), 'dash')
mesh_object('Dash strip', rbox((.012, .74, .022), .005, Matrix.Translation((.556, .265, .872))), 'silver')
mesh_object('Touch screen', rbox((.026, .245, .148), .010, Matrix.Translation((.565, .015, 1.010)) @ Matrix.Rotation(radians(8), 4, 'Y'), 4), 'gloss')
mesh_object('Touch screen display', rbox((.0016, .205, .115), .0007, Matrix.Translation((.565, .015, 1.010)) @ Matrix.Rotation(radians(8), 4, 'Y') @ Matrix.Translation((-.0135, 0, .008))), 'screen')
vents = []
for cy in (.52, .080, -.055, -.575):
    vents += [rbox((.010, .105 if abs(cy) > .3 else .100, .006), .002, Matrix.Translation((.556, cy, .905 + k * .014))) for k in range(3)]
mesh_object('Vents', merged(*vents), 'black')
mesh_object('Climate panel', rbox((.016, .235, .052), .010, Matrix.Translation((.560, .015, .800)) @ Matrix.Rotation(radians(-10), 4, 'Y'), 4), 'gloss')
mesh_object('Centre console', merged(rbox((.62, .21, .22), .04, Matrix.Translation((.33, .0, .395)), 5), rbox((.26, .23, .40), .05, Matrix.Translation((.640, .0, .585)), 5)), 'dash')
steer = axis_frame(Vector((.455, -.36, .905)), (-cos(radians(24)), 0, sin(radians(24))))
R_ = .182


def wheel_point(t, flat=.80):
    return steer @ Vector((R_ * cos(t), max(R_ * sin(t), -R_ * flat), 0))


loop = [wheel_point(t) for t in np.linspace(0, 2 * pi, 72, endpoint=False)]
mesh_object('Steering wheel', sweep(loop, superellipse(.0145, .0155, 2.2, 18), steer.to_3x3() @ Vector((0, 0, 1)), closed=True), 'bakelite')
mesh_object('Steering hub', lathe([(0, .030), (.045, .028), (.058, .020), (.062, .0), (.030, -.030)], 40, steer), 'dash')
mesh_object('Steering badge', suzuki(.040, steer @ Matrix.Translation((0, 0, .0285)) @ TO_Z, .0025), 'silver')
mesh_object('Steering ring', lathe([(.050, .0262), (.0515, .0285), (.0535, .0262)], 48, steer, cap=False), 'silver')
for i, (ang, ln, wd) in enumerate(((0, .125, .046), (pi, .125, .046), (-pi / 2, .100, .060))):
    mesh_object(f'Steering spoke {i}', rbox((ln, wd, .014), .006, steer @ Matrix.Rotation(ang, 4, 'Z') @ Matrix.Translation((.052 + ln / 2, 0, .004))), 'dash')
mesh_object('Steering column', lathe([(.026, 0), (.026, .22), (0, .22)], 24, axis_frame(steer @ Vector((0, 0, -.03)), (1, 0, -.45))), 'dash')
# Two dials either side of a colour display, under one hood.
pod = Matrix.Translation((.625, -.36, 1.000)) @ Matrix.Rotation(radians(14), 4, 'Y')
mesh_object('Instrument hood', rbox((.15, .345, .024), .010, pod @ Matrix.Translation((.0, 0, .078)), 4), 'dash')
mesh_object('Instrument pod', rbox((.10, .335, .150), .030, pod @ Matrix.Translation((.045, 0, -.004)), 5), 'dash')
to_driver = pod.to_3x3() @ Vector((-1, 0, 0))
for nm, cy, top_, step, unit in (('Tachometer', .098, 8, 1, 'x1000'), ('Speedometer', -.098, 220, 20, 'km/h')):
    cabin.gauge(globals(), nm, axis_frame(pod @ Vector((-.0065, cy, -.004)), to_driver), .054, top_, step, bezel='silver', unit=unit)
mesh_object('Driver display', rbox((.003, .068, .092), .0014, pod @ Matrix.Translation((-.0065, 0, -.004))), 'screen')
cabin.fit(globals(), steer, .290, .775, .985, .90, .50, -.265, lever=((.385, 0, .505), (.355, 0, .690)), mirror=(.500, 0, 1.300), bulkhead=True,
          posts=[((-.300, cy, 1.10), (-.340, cy, 1.21)) for cy in (.36, -.36)])

# Moulded rubber seals round the windscreen and rear window, covering the cut edges inside and out.
seals = json.loads((parts / 'seals.json').read_text())
for key, nm in (('screen', 'Windscreen seal'), ('backlight', 'Rear window seal')):
    q = seals[key]
    ups = [Vector(a[3:6]) for a in q]
    mesh_object(nm, sweep([Vector(a[:3]) + n * .0004 for a, n in zip(q, ups)], superellipse(1, .0022, 2.6, 14), ups, closed=True, scale=[(a[6], 1) for a in q]), 'seal', sharp=70)
    mesh_object(nm + ' inner', sweep([Vector(a[7:10]) for a in q], superellipse(1, .0050, 2.6, 12), ups, closed=True, scale=[(a[10], 1) for a in q]), 'seal', sharp=70)

bpy.context.view_layer.update()
lids.ride(tailgate, 'Rear window seal*', 'Badge rear', 'Badge swift', 'High stop lamp', 'Tailgate button', 'Rear wiper*')
lids.engine(globals(), bonnet, 1.01, 1.80, .26, .44, 'transverse', (.36, .56, .40), 'case', drum=False)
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
bpy.ops.wm.save_as_mainfile(filepath=str(out / 'swift.blend'))
bpy.ops.export_scene.gltf(filepath=str(out / 'swift.glb'), export_format='GLB', export_apply=True,
                          export_yup=True, export_cameras=False, export_lights=False)
print('saved', out)
