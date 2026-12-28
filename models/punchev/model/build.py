"""Assemble the Tata Punch EV in BlenderCLI.

blender model/build.py PARTS_DIR OUT_DIR [decimate_ratio]

Loads the polygonised panels from mesh.py, adds the turned and boxed trim
(wheels, lamps, grille, bumpers, mirrors, handles, wipers, cabin), sets the hinge and
axle pivots, checks door and wheel clearance with bl_shape.sweep, then saves
punchev.blend and exports punchev.glb.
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

AXLE_X, AXLE_Z, TRACK_Y = 1.2225, (.3165, .3165), (.757, .757)   # front, rear
AXLE_OFFSET = 0.
MIRROR = (.576, .862, 1.139)          # middle of the left mirror's head


for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob)
scene = bpy.context.scene
scene.unit_settings.system = 'METRIC'
car = bpy.data.collections.new('Punch EV')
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
    'paint': material('Punch paint', (.205, .180, .118), .60, .36, 1.),
    'roof': material('Charcoal plastic', (.026, .027, .029), .05, .50),
    'top': material('Punch roof paint', (.009, .010, .012), .2, .20, 1.),
    'trim': material('Cabin trim', (.045, .045, .048), 0, .65),
    'seal': material('Window rubber', (.018, .018, .02), 0, .55),
    'chrome': material('Chrome', (.93, .93, .95), 1, .06),
    'black': material('Satin black', (.012, .012, .014), .2, .45),
    'glass': material('Glass', (.36, .42, .42), 0, .02, 0, .38, 1),
    'under': material('Underbody', (.02, .02, .022), 0, .8),
    'tyre': material('Tyre rubber', (.009, .009, .01), 0, .7),
    'wheel': material('Machined alloy', (.78, .79, .81), .55, .30, .3),
    'lens': material('Headlamp glass', (.93, .95, .97), 0, .03, 0, .10, 1, sheen=.15),
    'lampglass': material('Headlamp', (.24, .25, .27), .6, .34, .2, 1, 0, .02),
    'badge': material('Badge metal', (.72, .66, .55), .7, .3),
    'reflector': material('Reflector', (.95, .95, .95), 1, .22),
    'tail': material('Tail lamp', (.36, .006, .005), 0, .12, 0, 1, 0, .1),
    'amber': material('Indicator', (.85, .20, .004), 0, .14, 0, 1, 0, .1),
    'clear': material('Reversing lens', (.88, .87, .84), 0, .12, 0, 1, 0, .05),
    'ink': material('Plate lettering', (.90, .90, .88), 0, .5),
    'rib': material('Overrider rib', (.05, .05, .052), 0, .5),
    'seat': material('Seat vinyl', (.20, .035, .03), 0, .45),
    'floor': material('Floor rubber', (.055, .052, .048), 0, .85),
    'bakelite': material('Bakelite', (.03, .028, .025), .1, .3),
    'dial': material('Dial face', (.88, .86, .80), 0, .4),
    'plate': material('Number plate green', (.030, .300, .060), 0, .35),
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
    'tooth': material('Grille black', (.022, .023, .026), .1, .22, 1.),
    'tail_clear': material('Tail lamp clear', (.52, .53, .55), .35, .16, .5),
    'dish': material('Headlamp dish', (.16, .17, .19), .85, .22),
    'wine': material('Tail lamp dark red', (.085, .003, .004), 0, .10, .6),
    'housing': material('Headlamp housing', (.050, .055, .062), .55, .38, sheen=.2),
    'gloss': material('Gloss black', (.008, .008, .009), .1, .16, 1.),
    'flasher': material('Lamp reflector', (.34, .35, .37), .80, .20, .2, 1, 0, .01),
    'drl': material('Daytime lamp', (.90, .93, .96), 0, .18, 0, 1, 0, .25),
    'silver': material('Satin silver', (.55, .56, .58), .85, .30),
    'grey': material('Skid plate grey', (.20, .204, .212), .35, .42),
    'disc': material('Brake disc', (.40, .40, .41), .9, .38),
    'cells': material('Daytime lamp cells', (.90, .92, .94), 0, .18, 0, 1, 0, .25),
    'light_trim': material('Cabin light grey', (.36, .36, .35), 0, .75),
    'mood': material('Screen picture', (.05, .16, .30), 0, .2, .5, glow=.5),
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
    rx, rz = cen[:, 0] - ax, cen[:, 2] - .3165
    d = np.hypot(rx, rz) + 1e-9
    inward = -(n[:, 0] * rx + n[:, 2] * rz) / d
    wheelhouse = (d < .40) & ((np.abs(cen[:, 1]) < .80) | (inward > .45))
    under = ((fm == 0) | (fm == 6)) & (n[:, 2] < -.86) & (cen[:, 2] < np.where(np.abs(cen[:, 0]) > 1.0, .30, .295))   # true underbody only
    slots = [M[swap.get(k, k)] for k in IDS] + [M[swap.get(k, k)] for k in ('roof', 'amber', 'lampglass', 'tail', 'smoke', 'under', 'top', 'grey', 'gloss')]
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


def text_object(name, body, size, frame, mat, depth=.0012, parent=None, bold=0.):
    """Raised lettering: a Blender text curve turned into a mesh."""
    cu = bpy.data.curves.new(name, 'FONT')
    cu.body = body
    cu.size = size
    cu.extrude = depth
    cu.offset = bold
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
bonnet = lids.hang(globals(), 'Bonnet', (1.045, 0, 1.085), -40, ['Bonnet'])
tailgate = lids.hang(globals(), 'Tailgate', (-1.250, 0, 1.535), 72, ['Tailgate', 'Tailgate glass'])
hinges = {}
for name in ('Door FL', 'Door FR', 'Door RL', 'Door RR'):
    front, side = name[5] == 'F', 1 if name.endswith('L') else -1
    x, y, z = anchors['hinge_front' if front else 'hinge_rear'][:3]
    hinge = hinges[name] = empty(name + ' hinge', (x - .004, side * (y + .012), z))
    load_part(name, hinge)
    load_part(name + ' glass', hinge, sharp=60)
    if not front:         # the rear handle hides in the black panel behind the window: field.py cut its bowl
        continue
    # Body-coloured pull handle over a dished finger recess.
    hx, hy, hz, nx, ny, nz = anchors['handle_front']
    f = face_frame(Vector((hx, side * hy, hz)), (nx, side * ny, nz), (.07, 0, 1))
    grip = [f @ Vector((q, v, .002)) for v, q in ((-.112, .001), (-.098, .010), (-.070, .021), (0, .026), (.070, .021), (.098, .010), (.112, .001))]
    grip = smooth_path(grip, 5)
    mesh_object(name + ' handle', merged(sweep(grip, superellipse(.0070, .0120, 2.6, 18), (0, 0, 1), scale=end_taper(grip, .035, .35)),
                                         rbox((.014, .022, .018), .005, f @ Matrix.Translation((.001, .100, .002))),
                                         rbox((.014, .022, .018), .005, f @ Matrix.Translation((.001, -.100, .002)))), 'paint', hinge, sharp=60)


# Wheels: 195/60 R16 on two-tone machined alloys; mesh.py cut the face from its traced openings.
def tyre_profile(R, W):
    r0 = .2085
    h = R - r0
    half = [(0, .82), (.08, .92), (.30, 1.0), (.55, .99), (.78, .94), (.92, .86), (.985, .72), (1.0, .44), (1.0, 0)]
    left = [(r0 + h * a, -W / 2 * b) for a, b in half]
    return left + [(r, -w) for r, w in left[-2::-1]]


def treaded(profile, segments=256, frame=Matrix(), blocks=64, depth=.0050):
    rmax, wmax = max(p[0] for p in profile), max(p[1] for p in profile)

    def build(bm):
        rings = []
        for r, a in profile:
            ring = []
            for i in range(segments):
                t = 2 * pi * i / segments
                rr = r
                if r > rmax - .001 and abs(a) < wmax * .75:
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


def tata(size, frame, depth=.004):
    """The maker's mark in the frame's local (y, z), standing along x: an oval ring round two arches that rise from the
    foot and spread to the sides. size is the oval's width."""
    a, b = size / 2, size * .345
    d = frame @ Matrix.Translation((depth, 0, 0))
    ring = [frame @ Vector((depth * .5, a * .95 * cos(t), b * .94 * sin(t))) for t in np.linspace(0, 2 * pi, 72, endpoint=False)]
    out_ = [sweep(ring, superellipse(size * .040, depth * .5, 3, 12), frame.to_3x3() @ X_, closed=True)]
    for sy in (1, -1):
        # One half: the stem's outer edge curves out under the crossbar to a point at the side.
        t = np.linspace(0, 1, 12)
        inner = [(sy * a * .055, -b * .80), (sy * a * .055, b * .30)]
        top = [(sy * a * (.055 + .74 * q), b * (.52 - .22 * q ** 2)) for q in t]
        low = [(sy * a * (.80 - .56 * q ** .55), b * (.22 + .06 * sin(pi * q) - 1.00 * q ** 3.2)) for q in t[1:]]
        pts = inner[:1] + [(sy * a * .055, b * .42)] + top + low
        out_.append(prism(pts if sy > 0 else pts[::-1], depth, d, 0))
    return merged(*out_)


X_ = Vector((1, 0, 0))
TO_Z = Matrix(((0, 1, 0, 0), (0, 0, 1, 0), (1, 0, 0, 0), (0, 0, 0, 1)))      # local x to z, y to x, z to y


barrel = [(.2060, -.078), (.2145, -.080), (.2145, -.072), (.2040, -.066), (.194, -.036), (.191, .020), (.196, .068), (.203, .082), (.2080, .0870), (.2150, .0880), (.2150, .080), (.2080, .078)]
for name, sx, sy in (('FL', 1, 1), ('FR', 1, -1), ('RL', -1, 1), ('RR', -1, -1)):
    e = 0 if sx > 0 else 1
    axle = empty('Axle ' + name, (sx * AXLE_X, sy * TRACK_Y[e], AXLE_Z[e]))
    frame = axis_frame(axle.location, (0, sy, 0), (0, 0, 1))
    mesh_object('Tyre ' + name, treaded(tyre_profile(.3202, .195), 256, frame), 'tyre', axle, sharp=50)
    mesh_object('Wheel rim ' + name, lathe(barrel, 96, frame, cap=False), 'gloss', axle)
    mesh_object('Wheel lip ' + name, lathe([(.2040, .0800), (.2080, .0880), (.2146, .0898), (.2158, .0840)], 96, frame, cap=False), 'wheel', axle)
    if name == 'FL':
        ob = load_part('Wheel', None, 40, {'chrome': 'wheel', 'black': 'gloss'})
        face, ob.name = ob.data, 'Wheel face FL'
        ob.parent, ob.matrix_parent_inverse = axle, axle.matrix_world.inverted()
    else:
        ob = link(bpy.data.objects.new('Wheel face ' + name, face), axle)
    ob.matrix_world = frame
    mesh_object('Wheel hub ' + name, lathe([(0, .0850), (.0230, .0848), (.0250, .0838), (.0255, .0770), (.0255, .060)], 60, frame), 'gloss', axle)
    mesh_object('Wheel badge ' + name, tata(.044, frame @ Matrix.Translation((0, 0, .0846)) @ TO_Z, .0024), 'silver', axle)
    bolts = []
    for k in range(4):
        f = frame @ Matrix.Rotation(radians(90 * k), 4, 'Z') @ Matrix.Translation((.0500, 0, 0))
        bolts.append(lathe([(0, .0800), (.0052, .0790), (.0078, .0750), (.0084, .066), (.0084, .040)], 6, f))
    mesh_object('Wheel bolts ' + name, merged(*bolts), 'silver', axle)
    disc = [(0, .020), (.075, .020), (.080, .008), (.140, .008), (.140, -.012), (0, -.012)] if not e else [(0, .012), (.120, .012), (.128, .004), (.128, -.030), (0, -.030)]
    mesh_object('Brake ' + name, lathe(disc, 72, frame), 'disc' if not e else 'under', axle)

# Positions on the skin low on the nose, for the grille mesh and the strips.
grid = np.array(anchors['mesh'])           # rows by height, columns by y
ry, rz = grid[0, :, 1], grid[:, 0, 2]


def skin_x(y, z):
    j = np.clip((y - ry[0]) / (ry[1] - ry[0]), 0, len(ry) - 1.001)
    i = np.clip((z - rz[0]) / (rz[1] - rz[0]), 0, len(rz) - 1.001)
    a, b = int(i), int(j)
    u, v = i - a, j - b
    G_ = grid[:, :, 0]
    return float((G_[a, b] * (1 - u) + G_[a + 1, b] * u) * (1 - v) + (G_[a, b + 1] * (1 - u) + G_[a + 1, b + 1] * u) * v)


def both(points):
    """A traced half line carried across to the other side, as (points, normals), left to right."""
    half = [(Vector(p[:3]), Vector(p[3:6])) for p in points]
    other = [(Vector((p.x, -p.y, p.z)), Vector((n.x, -n.y, n.z))) for p, n in half if abs(p.y) > .004]
    run_ = other[::-1] + half
    if run_[0][0].y > run_[-1][0].y:
        run_ = run_[::-1]
    return [p for p, _ in run_], [n for _, n in run_]


X = Vector((1, 0, 0))
# Grille: upright fins that follow the hollow of the nose, taller where they stand before the open middle.
fins, ribs = [], []
for k, col in enumerate(anchors['fins']):
    for sy in ((1, -1) if k else (1,)):
        q = [Vector((a[0] - a[3], sy * a[1] if k else 0, a[2])) for a in col]
        if len(q) < 3:
            continue
        q = smooth_path(q, 4)
        (fins if k <= 6 else ribs).append(sweep([p - X * (.010 if k <= 6 else .0010) for p in q], superellipse(.0062 if k <= 6 else .0022, .016 if k <= 6 else .0034, 3, 12), X, scale=end_taper(q, .010, .4)))
mesh_object('Grille fins', merged(*fins), 'rib', sharp=50)
mesh_object('Grille ribs', merged(*ribs), 'black', sharp=50)
a = Vector(anchors['camera'][:3])
mesh_object('Front camera', merged(rbox((.012, .030, .022), .004, Matrix.Translation(a - X * .0045)), lathe([(0, .0040), (.0052, .0032), (.0066, 0), (.0070, -.004)], 24, axis_frame(a + X * .0015, X))), 'gloss')
mesh_object('Radiator', rbox((.02, .84, .30), .004, Matrix.Translation((1.860, 0, .53))), 'black')


def lettering(word, height, frame, depth, weight, W=1.42, pitch=2.02):
    """The name in wide square capitals: strokes in the frame's x (right) and y (up), standing along z."""
    glyph = {'P': [[(0, 0), (0, 1), (W, 1), (W, .42), (0, .42)]], 'U': [[(0, 1), (0, 0), (W, 0), (W, 1)]], 'N': [[(0, 0), (0, 1)], [(0, 1), (W, 0)], [(W, 0), (W, 1)]],
             'C': [[(W, 1), (0, 1), (0, 0), (W, 0)]], 'H': [[(0, 0), (0, 1)], [(W, 0), (W, 1)], [(0, .5), (W, .5)]], '.': [[(W * .42, .04), (W * .58, .04)]],
             'E': [[(W, 1), (0, 1), (0, 0), (W, 0)], [(.10, .5), (W * .94, .5)]], 'V': [[(0, 1), (W / 2, 0), (W, 1)]]}
    out_ = []
    for k, c in enumerate(word):
        for line in glyph[c]:
            q = [(a_ - W / 2 + (k - (len(word) - 1) / 2) * pitch, b_ - .5) for a_, b_ in line]
            for (a0, b0), (a1, b1) in zip(q[:-1], q[1:]):
                d = Vector((a1 - a0, b1 - b0, 0)).normalized() * weight / 2 * (1 if len(q) > 2 else .3)
                p0, p1 = Vector((a0, b0, 0)) - d, Vector((a1, b1, 0)) + d
                out_.append(bar(frame @ (p0 * height), frame @ (p1 * height), weight * height, depth, 0, frame.to_3x3() @ Vector((0, 0, 1))))
    return merged(*out_)


# Badges. The name is set in wide capitals.
a = anchors['badge']
f = face_frame(Vector(a[:3]) - Vector(a[3:6]) * .006, a[3:6])
mesh_object('Badge front pad', prism(oval(.063, .044, n=56), .016, f @ Matrix.Translation((.004, 0, 0)), .003), 'gloss')
mesh_object('Badge front', tata(.124, f @ Matrix.Translation((.004, 0, 0)), .008), 'chrome')
a = anchors['badge_rear']
f = face_frame(Vector(a[:3]) + Vector(a[3:6]) * .004, a[3:6])
mesh_object('Badge rear pad', prism(oval(.062, .044, n=56), .022, f @ Matrix.Translation((.004, 0, 0)), .003), 'gloss')
mesh_object('Badge rear', tata(.122, f @ Matrix.Translation((.004, 0, 0)), .008), 'chrome')
a = Vector(anchors['plate_rear'][:3])
mesh_object('Rear camera', merged(rbox((.050, .036, .030), .006, Matrix.Translation((a.x + .010, 0, a.z + .090))), lathe([(0, .006), (.0065, .0052), (.0085, .002), (.0090, -.004)], 24, axis_frame(Vector((a.x - .012, 0, a.z + .084)), (-1, 0, -.5)))), 'gauge')
q = anchors['name'][0]
f = axis_frame(Vector((q[0], 0, q[2])), (q[3], 0, q[5]))
mesh_object('Badge name', lettering('PUNCH.EV', .0170, f, .005, .17, 1.45, 3.75), 'silver')
p, n = both(anchors['gate_strip'])
mesh_object('Tailgate strip', sweep([a + b * .0050 for a, b in zip(p, n)], superellipse(.0035, .0022, 2.4, 10), n), 'silver', sharp=60)
# The maker's electric badge low on the front doors: TATA and a ring round 'ev'.
for s, sy in (('L', 1), ('R', -1)):
    (a, na), (b, nb) = ((Vector((q[0], sy * q[1], q[2])), Vector((q[3], sy * q[4], q[5]))) for q in anchors['door_badge'])
    if sy < 0:
        a, na, b, nb = b, nb, a, na    # it reads from left to right on both sides
    fa, fb = axis_frame(a + na * .0002, na), axis_frame(b + nb * .0002, nb)
    text_object('Door badge name ' + s, 'TATA', .026, fa, 'silver', .0008, hinges['Door F' + s], .0006)
    ring = [fb @ Vector((.0255 * cos(t), .0255 * sin(t), .0004)) for t in np.linspace(0, 2 * pi, 48, endpoint=False)]
    mesh_object('Door badge ring ' + s, sweep(ring, superellipse(.0013, .0010, 2.4, 8), nb, closed=True), 'silver', hinges['Door F' + s])
    text_object('Door badge ev ' + s, 'ev', .026, fb @ Matrix.Translation((0, .002, 0)), 'silver', .0008, hinges['Door F' + s], .0005)

# Lamps: mesh.py cut the lenses out of the body's own skin, so they sit flush.
low = load_part('Rear bumper lamp', sharp=60)
low.data.materials.clear()
low.data.materials.append(M['tail_clear'])
for s, sy in (('L', 1), ('R', -1)):
    for nm in ('Headlamp DRL ', 'Headlamp branch '):
        ob = load_part(nm + s, sharp=60)
        ob.data.materials.clear()
        ob.data.materials.append(M['drl'])
    load_part('Headlamp lens ' + s, sharp=60, swap={'glass': 'lens'})
    load_part('Projector lens ' + s, sharp=60, swap={'glass': 'lens'})
    load_part('Tail lamp ' + s, sharp=60, swap={'smoke': 'gloss', 'amber': 'gloss', 'lampglass': 'tail_clear'})
    load_part('Tail lamp gate ' + s, sharp=60, swap={'smoke': 'gloss'})
    load_part('Reflector ' + s, sharp=60)
    mirror = lambda a, sy=sy: (Vector((a[0], sy * a[1], a[2])), Vector((a[3], sy * a[4], a[5])))
    # Projector: a lens in a bright ring at the outer end of its pocket, with a sloping reflector beside it.
    p, n = mirror(anchors['projector'])
    aim = (1, sy * .34, 0)
    f = axis_frame(p - X * .016, aim)
    mesh_object('Headlamp projector ' + s, lathe([(0, .0120), (.008, .0108), (.0135, .0075), (.0168, .0020), (.0172, -.010)], 40, f), 'reflector')
    mesh_object('Headlamp shroud ' + s, lathe([(.0176, -.010), (.0182, .0050), (.0200, .0072), (.0220, .0050), (.0230, -.012)], 56, f, cap=False), 'dish')
    p, n = mirror(anchors['reflector_front'])
    g_ = face_frame(p - X * .012, aim)
    mesh_object('Headlamp reflector ' + s, rbox((.008, .034, .040), .003, g_ @ Matrix.Rotation(radians(24 * sy), 4, 'Z')), 'gloss')
    # Two ledges across the pod, a pair of cornering lamps between them and upright ribs below.
    shelves = []
    for q in anchors['pod_ledges']:
        c = [mirror(w) for w in q]
        shelves.append(sweep([a - b * .008 for a, b in c], superellipse(.0038, .014, 4, 14), [b for _, b in c]))
    mesh_object('Lamp pod ledges ' + s, merged(*shelves), 'roof')
    mesh_object('Lamp pod ribs ' + s, merged(*[sweep([a - b * .004 for a, b in (mirror(w) for w in q)], superellipse(.0024, .008, 3, 10), mirror(q[0])[1]) for q in anchors['pod_ribs']]), 'roof')
    mesh_object('Vent bars ' + s, merged(*[bar(*[mirror(w)[0] for w in q], .012, .0045, .0015, (0, 0, 1)) for q in anchors['vents']]), 'roof')
    c = [face_frame(mirror(w)[0] - X * .002, aim) for w in anchors['fog_front']]
    mesh_object('Fog lamp ring ' + s, merged(*[rbox((.016, .034, .034), .005, f @ Matrix.Translation((-.006, 0, 0)), 4) for f in c]), 'gloss')
    mesh_object('Fog lamp ' + s, merged(*[rbox((.008, .024, .024), .0035, f @ Matrix.Translation((.0015, 0, 0)), 3) for f in c]), 'flasher')
a = anchors['stop']
f = face_frame(Vector(a[:3]) + Vector((-.002, 0, 0)), a[3:6])
mesh_object('High stop lamp', prism([(-.120, -.0045), (.120, -.0045), (.117, .0045), (-.117, .0045)], .014, f @ Matrix.Translation((.0030, 0, 0)), .003), 'tail')
eyes = [lathe([(0, .0022), (.0095, .0020), (.0108, .0008), (.0110, -.004)], 28, axis_frame(Vector((p[0] + .020, q_ * p[1], p[2])), (p[3], q_ * p[4], p[5]))) for p in anchors['sensors'] for q_ in (1, -1)]
mesh_object('Parking sensors', merged(*eyes), 'black')

# Number plates: green ground and white lettering, as on Indian electric cars and in the maker's pictures.
z0 = anchors['plate_front'][2]
px = max(skin_x(y, z) for y in (-.23, -.12, 0, .12, .23) for z in (z0 - .045, z0 + .045)) - .003
mesh_object('Plate front rim', rbox((.040, .500, .108), .004, Matrix.Translation((px - .014, 0, z0))), 'gauge')
mesh_object('Plate front', rbox((.004, .474, .096), .0019, Matrix.Translation((px + .0075, 0, z0))), 'plate')
text_object('Plate front text', 'Punch.ev', .080, axis_frame(Vector((px + .0096, 0, z0 + .002)), (1, 0, 0)), 'ink', .0008, None, .0022)
x, y, z, nx, ny, nz = anchors['plate_rear']
g = face_frame(Vector((x + .018, 0, z)), (nx, 0, nz))
f = axis_frame(Vector((x + .018, 0, z)), (nx, 0, nz))
mesh_object('Plate rear rim', prism([(-.250, -.060), (.250, -.060), (.250, .060), (-.250, .060)], .034, g @ Matrix.Translation((.006, 0, 0)), .003), 'black')
mesh_object('Plate rear', prism([(-.243, -.054), (.243, -.054), (.243, .054), (-.243, .054)], .008, g @ Matrix.Translation((.009, 0, 0)), .002), 'plate')
text_object('Plate rear text', 'Punch.ev', .088, f @ Matrix.Translation((0, .002, .0094)), 'ink', .0008, None, .0024)
for s, sy in (('L', 1), ('R', -1)):
    mesh_object('Plate lamp ' + s, rbox((.014, .040, .009), .003, g @ Matrix.Translation((.006, sy * .10, .067))), 'lampglass')

# Black roof rails.
for s, sy in (('L', 1), ('R', -1)):
    p = [Vector((a[0], sy * a[1], a[2])) for a in anchors['rail']]
    run_ = smooth_path(p, 6)
    mesh_object('Roof rail ' + s, sweep(run_, superellipse(.0200, .0150, 3.4, 20), (0, sy * .30, 1), scale=end_taper(run_, .05, .50)), 'black', sharp=60)
    # A black foot closes the space under each end and the middle.
    feet = []
    for k0, k1 in ((3, 10), (22, 26), (len(run_) - 15, len(run_) - 4)):
        q = [run_[k] - Vector((0, sy * .002, .022)) for k in range(k0, min(k1, len(run_)))]
        feet.append(sweep(q, superellipse(.0170, .018, 3, 16), (0, sy * .30, 1)))
    mesh_object('Roof rail feet ' + s, merged(*feet), 'black')

# Door mirrors: black shells with an indicator strip, on a foot at the waist.
for s, sy in (('L', 1), ('R', -1)):
    door_ = hinges['Door F' + s]
    x, y, z = anchors['mirror'][:3]
    head = Matrix.Translation((MIRROR[0] - .035, sy * MIRROR[1], MIRROR[2])) @ Matrix.Rotation(radians(-9 * sy), 4, 'Z')
    foot, top = Vector((x, sy * (y - .006), z - .004)), Vector((x - .004, sy * (MIRROR[1] - .045), MIRROR[2] - .046))
    mesh_object('Mirror foot ' + s, sweep(smooth_path([foot, foot * .5 + top * .5 + Vector((0, 0, -.004)), top], 5), superellipse(.040, .015, 2.6, 20), (0, 0, 1)), 'black', door_)

    def mirror_shell(bm, head=head, sy=sy):
        bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=28, radius=1)
        for v in bm.verts:
            p = v.co
            q_ = [copysign(abs(c) ** .62, c) for c in p]
            u = q_[1] * sy
            v.co = Vector((max(q_[0] * (.128 - .034 * u), -.052), q_[1] * .092, q_[2] * (.066 - .006 * u) + .004 * u))
        bmesh.ops.transform(bm, matrix=head, verts=bm.verts)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh_object('Mirror ' + s, mirror_shell, 'top', door_, sharp=50)

    def pane(bm, grow, x0, x1, head=head, sy=sy):
        rows = []
        for x_ in (x0, x1):
            row = []
            for t in np.linspace(0, 2 * pi, 64, endpoint=False):
                c_, s_ = (copysign(abs(v) ** .50, v) for v in (cos(t), sin(t)))
                row.append(bm.verts.new(head @ Vector((x_, sy * (.080 + grow) * c_, (.055 + grow - .005 * c_) * s_ + .004 * c_))))
            rows.append(row)
        for k in range(64):
            bm.faces.new((rows[0][k], rows[0][k - 1], rows[1][k - 1], rows[1][k]))
        bm.faces.new(rows[0])
        bm.faces.new(rows[1][::-1])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh_object('Mirror rim ' + s, lambda bm: pane(bm, .0035, -.0535, -.046), 'black', door_, sharp=40)
    mesh_object('Mirror glass ' + s, lambda bm: pane(bm, 0, -.0545, -.048), 'reflector', door_, sharp=40)

    def strip_(bm, head=head, sy=sy):          # a clear band that follows the shell across its front and round the end
        rows = []
        for t in np.linspace(.02, .985, 26):
            row = []
            for dz, out_ in ((-.0062, 0), (-.0050, .0016), (.0050, .0016), (.0062, 0)):
                c = Vector(((1 - t * t) ** .5, t, 0))
                q_ = [abs(w) ** .62 for w in c]
                v = q_[1]
                row.append(bm.verts.new(head @ Vector((q_[0] * (.128 - .034 * v) * .985 + .0012 + out_ * c.x, sy * (v * .092 * .985 + .0012 + out_ * c.y), .010 + .006 * v + dz))))
            rows.append(row)
        for r0, r1 in zip(rows[:-1], rows[1:]):
            for k in range(3):
                bm.faces.new((r0[k], r0[k + 1], r1[k + 1], r1[k]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh_object('Mirror indicator ' + s, strip_, 'clear', door_)

# Windscreen wipers, parked towards the car's left. The rear one lies along the foot of its glass.
for i, (pv, bl) in enumerate(zip(anchors['wiper'], anchors['blade'])):
    n = Vector(pv[0][3:6])
    pts = [Vector(p[:3]) + Vector(p[3:6]) * .013 for p in bl]
    a, b = Vector(pv[0][:3]) + n * .014, pts[2] + Vector(bl[2][3:6]) * .010
    mesh_object(f'Wiper pivot {i}', lathe([(.020, -.022), (.019, .0), (.013, .010), (0, .012)], 28, axis_frame(a, n)), 'black')
    mesh_object(f'Wiper arm {i}', bar(a, b, .015, .008, .003, n), 'black')
    ups = [Vector(bl[min(4, k // 6)][3:6]) for k in range(25)]
    pts = smooth_path(pts, 6)
    mesh_object(f'Wiper blade {i}', sweep(pts, superellipse(.0055, .0085, 3, 12), ups, scale=end_taper(pts, .02)), 'tyre')

bl = [Vector(p[:3]) + Vector(p[3:6]) * .014 for p in anchors['rear_blade']]
nb = [Vector(p[3:6]) for p in anchors['rear_blade']]
pv = Vector(anchors['rear_pivot'][:3]); pn = Vector(anchors['rear_pivot'][3:6])
mesh_object('Rear wiper pivot', lathe([(.024, -.010), (.023, .012), (.016, .024), (0, .026)], 28, axis_frame(pv, pn)), 'black')
mesh_object('Rear wiper arm', bar(pv + pn * .020, bl[2] + nb[2] * .010, .016, .009, .003, pn), 'black')
ps = smooth_path(bl, 5)
mesh_object('Rear wiper blade', sweep(ps, superellipse(.0070, .0080, 3, 12), smooth_path(nb, 5), scale=end_taper(ps, .02)), 'tyre')

# Shark-fin aerial.
a = Vector(anchors['antenna'][:3])


def fin(bm):
    rows = []
    for t in np.linspace(0, 1, 13):                 # from the foot to the tip: a bowed front edge, a blunt top that droops to the back
        x0, x1 = .065 - .126 * t ** 1.25, -.112 - .022 * t ** 3
        w = .026 * (1 - t) ** .75 + .0034
        ring = []
        for q_ in np.linspace(0, 2 * pi, 28, endpoint=False):
            back = (1 - cos(q_)) / 2
            ring.append(bm.verts.new(a + Vector(((x0 + x1) / 2 + (x0 - x1) / 2 * cos(q_), w * copysign(abs(sin(q_)) ** .9, sin(q_)) * (1 - .35 * cos(q_)), -.008 + .078 * t - .013 * back * t ** 3 - .012 * back * (1 - t)))))
        rows.append(ring)
    for r0, r1 in zip(rows[:-1], rows[1:]):
        for i in range(28):
            bm.faces.new((r0[i], r0[(i + 1) % 28], r1[(i + 1) % 28], r1[i]))
    bm.faces.new(rows[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)


mesh_object('Aerial fin', fin, 'top', sharp=60)

# The glass roof panel: a thin pane lying on the roof skin with a rubber edge round it.
def roof_pane(rings, seal=False):
    def fill(bm):
        q = anchors['sunroof']
        c = sum((Vector(p[:3]) for p in q[0]), Vector()) / len(q[0])
        rows = [[bm.verts.new(Vector(p[:3]) + (Vector(p[:3]) - c).normalized() * out_ + Vector(p[3:]) * d) for p in q[k]] for k, out_, d in rings]
        for r0, r1 in zip(rows[:-1], rows[1:]):
            for i in range(len(r0)):
                bm.faces.new((r0[i], r0[(i + 1) % len(r0)], r1[(i + 1) % len(r0)], r1[i]))
        if not seal:
            bm.faces.new(rows[-1])
        bm.normal_update()
        if sum(f.normal.z for f in bm.faces) < 0:
            bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
    return fill


mesh_object('Roof glass', roof_pane([(0, 0, -.0010), (0, 0, .0018)] + [(k, 0, .0022) for k in range(1, 14)]), 'gloss', sharp=60)
mesh_object('Roof glass seal', roof_pane([(0, .0055, -.0015), (0, .0055, .0006), (0, -.002, .0006)], True), 'seal', sharp=60)


# The battery pack under the floor, the rubber deflectors ahead of the wheels and the rear axle. There is no exhaust.
mesh_object('Battery pack', merged(rbox((1.30, .92, .080), .020, Matrix.Translation((-.02, 0, .262)), 4), rbox((.42, .84, .060), .018, Matrix.Translation((-.02, 0, .235)), 4)), 'under')
mesh_object('Rear axle beam', rbox((.09, 1.10, .07), .025, Matrix.Translation((-AXLE_X, 0, .320))), 'under')
flaps = []
for sy in (1, -1):
    flaps += [rbox((.012, .190, z1_ - .205), .004, Matrix.Translation((x_, sy * .745, (z1_ + .205) / 2)) @ Matrix.Rotation(radians(r_), 4, 'Y')) for x_, z1_, r_ in ((AXLE_X + .375, .33, -4), (-AXLE_X + .385, .36, -4))]
mesh_object('Air deflectors', merged(*flaps), 'tyre')

# Cabin: dark lower half, pale pillars and roof lining, right-hand drive. Seats stand higher than in a hatchback.
FL = .315
mesh_object('Floor', rbox((1.72, 1.30, .03), .01, Matrix.Translation((-0.140, 0, FL))), 'floor')
for nm, cy in (('Seat L', .36), ('Seat R', -.36)):
    mesh_object(nm + ' cushion', rbox((.50, .49, .13), .05, Matrix.Translation((0.010, cy, .620)), 5), 'seat_cloth')
    mesh_object(nm + ' bolsters', merged(*[rbox((.44, .085, .10), .04, Matrix.Translation((0.000, cy + q_ * .210, .665)), 5) for q_ in (1, -1)]), 'dash')
    mesh_object(nm + ' base', rbox((.40, .40, .24), .02, Matrix.Translation((0.010, cy, .445))), 'floor')
    back = Matrix.Translation((-0.295, cy, .920)) @ Matrix.Rotation(radians(-18), 4, 'Y')
    mesh_object(nm + ' back', rbox((.11, .47, .60), .05, back, 5), 'seat_cloth')
    mesh_object(nm + ' wings', merged(*[rbox((.14, .075, .46), .034, back @ Matrix.Translation((.020, q_ * .210, -.02)), 5) for q_ in (1, -1)]), 'dash')
    mesh_object(nm + ' headrest', rbox((.09, .26, .17), .042, Matrix.Translation((-0.415, cy, 1.290)) @ Matrix.Rotation(radians(-14), 4, 'Y'), 5), 'seat_cloth')
mesh_object('Rear bench cushion', rbox((.48, 1.18, .14), .05, Matrix.Translation((-0.770, 0, .650)), 5), 'seat_cloth')
back = Matrix.Translation((-1.085, 0, .940)) @ Matrix.Rotation(radians(-22), 4, 'Y')
mesh_object('Rear bench back', merged(rbox((.11, .46, .56), .045, back @ Matrix.Translation((0, .345, 0)), 5), rbox((.11, .67, .56), .045, back @ Matrix.Translation((0, -.225, 0)), 5)), 'seat_cloth')
for nm, cy in (('L', .36), ('R', -.36)):
    mesh_object('Rear headrest ' + nm, rbox((.075, .25, .14), .035, Matrix.Translation((-1.205, cy, 1.255)) @ Matrix.Rotation(radians(-18), 4, 'Y'), 5), 'seat_cloth')
mesh_object('Parcel shelf', rbox((.32, 1.02, .014), .005, Matrix.Translation((-1.46, 0, 1.080))), 'trim')
lids.boot_floor(globals(), -1.22, -1.70, .50, .620)

DX = -.105            # the scuttle lies further back than in a longer car
# Dashboard in three tones: dark top, carbon-look band, pale lower half; wide screen, slim vents, touch panel.
mesh_object('Dashboard', rbox((.36, 1.34, .20), .06, Matrix.Translation((DX + .735, 0, .865)), 5), 'light_trim')
mesh_object('Dash band', rbox((.20, 1.33, .070), .012, Matrix.Translation((DX + .650, 0, .955)), 3), 'dash')
mesh_object('Dash top', rbox((.50, 1.32, .07), .03, Matrix.Translation((DX + .805, 0, 1.015)), 5), 'dash')
mesh_object('Dash shelf', rbox((.215, 1.27, .012), .004, Matrix.Translation((.982, 0, 1.040))), 'dash')     # closes the view from the windscreen's foot down to the bulkhead
mesh_object('Dash strip', rbox((.008, 1.28, .006), .002, Matrix.Translation((DX + .5485, 0, .924))), 'silver')
mesh_object('Touch screen', rbox((.022, .262, .150), .010, Matrix.Translation((DX + .545, .025, 1.055)) @ Matrix.Rotation(radians(8), 4, 'Y'), 4), 'gloss')
mesh_object('Touch screen display', rbox((.0016, .240, .128), .0007, Matrix.Translation((DX + .545, .025, 1.055)) @ Matrix.Rotation(radians(8), 4, 'Y') @ Matrix.Translation((-.0115, 0, 0))), 'screen')
mesh_object('Touch screen picture', rbox((.0010, .110, .070), .0004, Matrix.Translation((DX + .545, .025, 1.055)) @ Matrix.Rotation(radians(8), 4, 'Y') @ Matrix.Translation((-.0126, .030, 0))), 'mood')
vents = []
for cy in (.565, .100, -.055, -.600):
    vents += [rbox((.010, .125 if abs(cy) > .3 else .140, .004), .0015, Matrix.Translation((DX + .546, cy, .940 + k * .010))) for k in range(4)]
mesh_object('Vents', merged(*vents), 'black')
mesh_object('Climate panel', rbox((.016, .250, .070), .010, Matrix.Translation((DX + .545, .015, .830)) @ Matrix.Rotation(radians(-14), 4, 'Y'), 4), 'gloss')
mesh_object('Centre console', merged(rbox((.66, .20, .26), .04, Matrix.Translation((DX + .31, .0, .455)), 5), rbox((.24, .24, .40), .05, Matrix.Translation((DX + .650, .0, .640)), 5)), 'dash')
mesh_object('Console rails', merged(*[rbox((.012, .010, .36), .003, Matrix.Translation((DX + .530, q_ * .118, .680)) @ Matrix.Rotation(radians(14), 4, 'Y')) for q_ in (1, -1)]), 'silver')
mesh_object('Drive selector', lathe([(.030, 0), (.030, .016), (.026, .020), (0, .020)], 40, Matrix.Translation((DX + .315, -.045, .585))), 'silver')
steer = axis_frame(Vector((DX + .425, -.36, .985)), (-cos(radians(24)), 0, sin(radians(24))))
R_ = .182


def wheel_point(t, flat=.80):
    return steer @ Vector((R_ * cos(t), min(max(R_ * sin(t), -R_ * flat), R_ * .90), 0))


loop = [wheel_point(t) for t in np.linspace(0, 2 * pi, 72, endpoint=False)]
mesh_object('Steering wheel', sweep(loop, superellipse(.0145, .0155, 2.2, 18), steer.to_3x3() @ Vector((0, 0, 1)), closed=True), 'bakelite')
# Two spokes and a wide gloss boss with a lit badge.
mesh_object('Steering hub', rbox((.150, .092, .040), .018, steer @ Matrix.Translation((0, .004, .012)), 5), 'dash')
mesh_object('Steering boss', rbox((.126, .050, .008), .0035, steer @ Matrix.Translation((0, .012, .0330)), 4), 'gloss')
mesh_object('Steering badge', tata(.044, steer @ Matrix.Translation((0, .012, .0365)) @ TO_Z, .0018), 'marks')
for i, sx in enumerate((1, -1)):
    mesh_object(f'Steering spoke {i}', rbox((.110, .050, .016), .006, steer @ Matrix.Translation((sx * .120, .004, .004)), 4), 'gloss')
mesh_object('Steering spoke 2', rbox((.060, .100, .010), .004, steer @ Matrix.Translation((0, -.090, .002)), 3), 'dash')
mesh_object('Steering column', lathe([(.030, 0), (.030, .20), (0, .20)], 24, axis_frame(steer @ Vector((0, 0, -.03)), (1, 0, -.45))), 'dash')
# A single wide driver's display under a low hood.
pod = Matrix.Translation((DX + .605, -.36, 1.075)) @ Matrix.Rotation(radians(14), 4, 'Y')
mesh_object('Instrument hood', rbox((.14, .350, .020), .009, pod @ Matrix.Translation((.0, 0, .070)), 4), 'dash')
mesh_object('Instrument pod', rbox((.10, .340, .132), .030, pod @ Matrix.Translation((.045, 0, -.002)), 5), 'dash')
to_driver = pod.to_3x3() @ Vector((-1, 0, 0))
mesh_object('Driver display', rbox((.003, .262, .102), .0014, pod @ Matrix.Translation((-.0065, 0, -.002))), 'screen')
for nm, cy, top_, step, unit in (('Power meter', .080, 100, 20, '%'), ('Speedometer', -.080, 180, 20, 'km/h')):
    cabin.gauge(globals(), nm, axis_frame(pod @ Vector((-.0085, cy, -.004)), to_driver), .044, top_, step, bezel='silver', unit=unit)
cabin.fit(globals(), steer, .330, .690, .925, .88, .58, -.265, lever=None, mirror=(.235, 0, 1.390), bulkhead=True,
          posts=[((-.370, cy, 1.175), (-.410, cy, 1.280)) for cy in (.36, -.36)])

for n_ in ('Clutch pedal', 'Clutch pedal rubber'):            # one-speed drive: two pedals and no lever
    bpy.data.objects.remove(bpy.data.objects[n_])

# Moulded rubber seals round the windscreen and rear window, covering the cut edges inside and out.
seals = json.loads((parts / 'seals.json').read_text())
for key, nm in (('screen', 'Windscreen seal'), ('backlight', 'Rear window seal')):
    q = seals[key]
    ups = [Vector(a[3:6]) for a in q]
    mesh_object(nm, sweep([Vector(a[:3]) + n * .0004 for a, n in zip(q, ups)], superellipse(1, .0022, 2.6, 14), ups, closed=True, scale=[(a[6], 1) for a in q]), 'seal', sharp=70)
    mesh_object(nm + ' inner', sweep([Vector(a[7:10]) for a in q], superellipse(1, .0050, 2.6, 12), ups, closed=True, scale=[(a[10], 1) for a in q]), 'seal', sharp=70)

# A dark rubber strip closes each door gap from inside, just behind the panels, as the real seal does.
for key, nm in (('door_front', 'Door seal front'), ('door_rear', 'Door seal rear')):
    for sy, s in ((1, ' L'), (-1, ' R')):
        ups = [Vector((a[3], sy * a[4], a[5])) for a in seals[key]]
        mesh_object(nm + s, sweep([Vector((a[0], sy * a[1], a[2])) for a in seals[key]], superellipse(1, .0026, 3, 12), ups, closed=True, scale=[(a[6], 1) for a in seals[key]]), 'tyre', sharp=60)


def front_bay():
    """Under the bonnet: a small luggage tub with a lid, the motor's power electronics behind it, orange cables, battery and bottles."""
    lids.bay_materials(globals())
    M['cable'] = material('High-voltage cable', (.80, .16, .008), 0, .45)
    g = globals()
    g['_lidtree'] = lids.tree([o for o in lids.family(bonnet) if 'glass' not in o.name])
    top = lambda x, y, gap=.03: (lids.under_height(g, bonnet, x, y) or 1.0) - gap
    T = Matrix.Translation
    # Tub: rim, lid with a raised field and grip, set just under the bonnet towards the nose.
    x0, x1, hy = 1.36, 1.70, .36
    zt = min(top(x, y, .040) for x in (x0, x1) for y in (-hy, 0, hy))
    mesh_object('Front boot tub', rbox((x1 - x0, 2 * hy, .24), .04, T(((x0 + x1) / 2, 0, zt - .135)), 5), 'case')
    mesh_object('Front boot rim', rbox((x1 - x0 + .040, 2 * hy + .040, .020), .008, T(((x0 + x1) / 2, 0, zt - .024)), 4), 'hose')
    mesh_object('Front boot lid', merged(rbox((x1 - x0 + .010, 2 * hy + .010, .022), .010, T(((x0 + x1) / 2, 0, zt - .010)), 4), *[rbox((x1 - x0 - .09, .012, .006), .0025, T(((x0 + x1) / 2, q_ * .085, zt + .002))) for q_ in (-3, -2, -1, 1, 2, 3)]), 'case')
    mesh_object('Front boot latch', rbox((.030, .11, .014), .005, T((x1 - .022, 0, zt + .003)), 4), 'cable')
    # Power electronics on the motor, close to the bulkhead.
    zp = min(top(x, y, .045) for x in (1.06, 1.30) for y in (-.22, .20))
    mesh_object('Power electronics', merged(rbox((.22, .44, .130), .018, T((1.18, -.01, zp - .075)), 4), *[rbox((.200, .008, .012), .002, T((1.18, -.19 + .04 * k, zp - .006))) for k in range(10)]), 'alloy')
    mesh_object('Drive motor', lathe([(0, 0), (.115, 0), (.125, .012), (.125, .34), (.115, .352), (0, .352)], 40, axis_frame(Vector((1.18, -.18, zp - .29)), (0, 1, 0))), 'iron')
    tube = lambda pts, r_: sweep(smooth_path([Vector(p) for p in pts], 6), superellipse(r_, r_, 2, 14))
    mesh_object('High-voltage cables', merged(*[tube([(1.12 + .045 * k, .200, zp - .060), (1.12 + .045 * k, .250, zp - .055), (1.11 + .045 * k, .300, zp - .110), (1.09 + .03 * k, .300, zp - .26)], .0095) for k in range(3)]), 'cable')
    bx, by = 1.20, .47
    bt = min(top(bx + dx, by + dy, .05) for dx in (-.09, .09) for dy in (-.06, .06))
    mesh_object('Battery', merged(rbox((.19, .13, .165), .006, T((bx, by, bt - .10))), rbox((.196, .136, .022), .004, T((bx, by, bt - .020)))), 'case')
    for nm, k, m in (('positive', 1, 'pos'), ('negative', -1, 'alloy')):
        mesh_object('Battery terminal ' + nm, merged(lathe([(0, .020), (.008, .020), (.0095, 0), (0, 0)], 16, T((bx + k * .066, by - .03, bt - .009))), rbox((.032, .026, .012), .004, T((bx + k * .066, by - .03, bt - .001)))), m)
    ry = -.47
    rt = min(top(1.12 + a_, ry + b_, .045) for a_ in (-.04, .04) for b_ in (-.03, .03))
    mesh_object('Brake reservoir', rbox((.085, .060, .055), .014, T((1.12, ry, rt - .042)), 4), 'bottle')
    mesh_object('Brake reservoir cap', lathe([(0, .014), (.019, .013), (.020, 0), (0, 0)], 24, T((1.12, ry, rt - .0145))), 'case')
    ct = min(top(1.27 + a_, ry + b_, .04) for a_ in (-.05, .05) for b_ in (-.05, .05))
    mesh_object('Coolant bottle', rbox((.12, .10, .14), .022, T((1.27, ry, ct - .090)), 4), 'bottle')
    mesh_object('Coolant cap', lathe([(0, .016), (.022, .014), (.023, 0), (0, 0)], 24, T((1.27, ry, ct - .020))), 'hose')


bpy.context.view_layer.update()
lids.ride(tailgate, 'Rear window seal*', 'Tail lamp gate*', 'Badge rear*', 'Badge name', 'Tailgate strip', 'High stop lamp', 'Rear wiper*')
front_bay()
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
bpy.ops.wm.save_as_mainfile(filepath=str(out / 'punchev.blend'))
bpy.ops.export_scene.gltf(filepath=str(out / 'punchev.glb'), export_format='GLB', export_apply=True,
                          export_yup=True, export_cameras=False, export_lights=False)
print('saved', out)
