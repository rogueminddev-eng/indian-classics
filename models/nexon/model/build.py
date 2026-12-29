"""Assemble the Tata Nexon in BlenderCLI.

blender model/build.py PARTS_DIR OUT_DIR [decimate_ratio]

Loads the polygonised panels from mesh.py, adds the turned and boxed trim
(wheels, lamps, grille, bumpers, mirrors, handles, wipers, cabin), sets the hinge and
axle pivots, checks door and wheel clearance with bl_shape.sweep, then saves
nexon.blend and exports nexon.glb.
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

AXLE_X, AXLE_Z, TRACK_Y = 1.249, (.319, .319), (.779, .779)   # front, rear
AXLE_OFFSET = 0.
MIRROR = (.615, .905, 1.140)          # middle of the left mirror's head


for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob)
scene = bpy.context.scene
scene.unit_settings.system = 'METRIC'
car = bpy.data.collections.new('Nexon')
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
    'paint': material('Nexon paint', (.205, .180, .118), .60, .36, 1.),
    'roof': material('Charcoal plastic', (.026, .027, .029), .05, .50),
    'top': material('Nexon roof paint', (.009, .010, .012), .2, .20, 1.),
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
    'tooth': material('Grille black', (.022, .023, .026), .1, .22, 1.),
    'tail_clear': material('Tail lamp clear', (.52, .53, .55), .35, .16, .5),
    'dish': material('Headlamp dish', (.16, .17, .19), .85, .22),
    'wine': material('Tail lamp dark red', (.085, .003, .004), 0, .10, .6),
    'housing': material('Headlamp housing', (.050, .055, .062), .55, .38, sheen=.2),
    'gloss': material('Gloss black', (.008, .008, .009), .1, .16, 1.),
    'flasher': material('Lamp reflector', (.34, .35, .37), .80, .20, .2, 1, 0, .01),
    'drl': material('Daytime lamp', (.90, .93, .96), 0, .18, 0, 1, 0, .25),
    'silver': material('Satin silver', (.55, .56, .58), .85, .30),
    'grey': material('Skid plate grey', (.10, .102, .108), .4, .42),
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
    rx, rz = cen[:, 0] - ax, cen[:, 2] - .319
    d = np.hypot(rx, rz) + 1e-9
    inward = -(n[:, 0] * rx + n[:, 2] * rz) / d
    wheelhouse = (d < .40) & ((np.abs(cen[:, 1]) < .84) | (inward > .45))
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
bonnet = lids.hang(globals(), 'Bonnet', (1.075, 0, 1.080), -40, ['Bonnet'])
tailgate = lids.hang(globals(), 'Tailgate', (-1.420, 0, 1.530), 72, ['Tailgate', 'Tailgate glass'])
hinges = {}
for name in ('Door FL', 'Door FR', 'Door RL', 'Door RR'):
    front, side = name[5] == 'F', 1 if name.endswith('L') else -1
    x, y, z = anchors['hinge_front' if front else 'hinge_rear'][:3]
    hinge = hinges[name] = empty(name + ' hinge', (x - .004, side * (y + .012), z))
    load_part(name, hinge)
    load_part(name + ' glass', hinge, sharp=60)
    # Body-coloured pull handle over a dished finger recess.
    hx, hy, hz, nx, ny, nz = anchors['handle_front' if front else 'handle_rear']
    f = face_frame(Vector((hx, side * hy, hz)), (nx, side * ny, nz), (.07, 0, 1))
    grip = [f @ Vector((q, v, .002)) for v, q in ((-.112, .001), (-.098, .010), (-.070, .021), (0, .026), (.070, .021), (.098, .010), (.112, .001))]
    grip = smooth_path(grip, 5)
    mesh_object(name + ' handle', merged(sweep(grip, superellipse(.0070, .0120, 2.6, 18), (0, 0, 1), scale=end_taper(grip, .035, .35)),
                                         rbox((.014, .022, .018), .005, f @ Matrix.Translation((.001, .100, .002))),
                                         rbox((.014, .022, .018), .005, f @ Matrix.Translation((.001, -.100, .002)))), 'paint', hinge, sharp=60)


# Wheels: 215/60 R16 on two-tone machined alloys; mesh.py cut the face from its traced openings.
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
    mesh_object('Tyre ' + name, treaded(tyre_profile(.3265, .215), 256, frame), 'tyre', axle, sharp=50)
    mesh_object('Wheel rim ' + name, lathe(barrel, 96, frame, cap=False), 'gloss', axle)
    mesh_object('Wheel lip ' + name, lathe([(.2040, .0800), (.2080, .0880), (.2146, .0898), (.2158, .0840)], 96, frame, cap=False), 'wheel', axle)
    if name == 'FL':
        ob = load_part('Wheel', None, 40, {'chrome': 'wheel', 'black': 'gloss'})
        face, ob.name = ob.data, 'Wheel face FL'
        ob.parent, ob.matrix_parent_inverse = axle, axle.matrix_world.inverted()
    else:
        ob = link(bpy.data.objects.new('Wheel face ' + name, face), axle)
    ob.matrix_world = frame
    mesh_object('Wheel hub ' + name, lathe([(0, .0880), (.0230, .0878), (.0250, .0868), (.0255, .0790), (.0255, .060)], 60, frame), 'gloss', axle)
    mesh_object('Wheel hub ring ' + name, lathe([(.0250, .0860), (.0260, .0895), (.0305, .0890), (.0320, .0840), (.0320, .070)], 60, frame, cap=False), 'wheel', axle)
    mesh_object('Wheel badge ' + name, tata(.036, frame @ Matrix.Translation((0, 0, .0876)) @ TO_Z, .0020), 'silver', axle)
    bolts = []
    for k in range(5):
        f = frame @ Matrix.Rotation(radians(117 + 72 * k), 4, 'Z') @ Matrix.Translation((.0590, 0, 0))
        bolts.append(lathe([(0, .0750), (.0060, .0735), (.0092, .0690), (.0100, .060), (.0100, .040)], 6, f))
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
# The gloss bar across the nose carries a raised rib along its middle.
p, n = both(anchors['bar_ridge'][0])
p, n = smooth_path([a - b * .0085 for a, b in zip(p, n)], 6), smooth_path(n, 6)
mesh_object('Nose bar rib', sweep(p, superellipse(.0042, .0060, 2.4, 14), n, scale=end_taper(p, .10, .1)), 'gloss', sharp=60)
# Upper intake: upright ribs before the radiator, with the camera between.
ribs = []
for col in anchors['slats']:
    for sy in (1, -1):
        q = [Vector((a[0], sy * a[1], a[2])) - X * .052 for a in col]
        ribs.append(sweep(q, superellipse(.0050, .022, 3, 12), X))
mesh_object('Intake ribs', merged(*ribs), 'rib')
a = Vector((skin_x(0, .690), 0, .690))
mesh_object('Front camera', merged(rbox((.030, .034, .040), .005, Matrix.Translation(a - X * .034)), lathe([(0, .0040), (.0060, .0032), (.0078, 0), (.0082, -.004)], 24, axis_frame(a - X * .019 + Vector((0, 0, .006)), X))), 'gloss')
mesh_object('Radiator', rbox((.02, .84, .36), .004, Matrix.Translation((1.850, 0, .56))), 'black')
# Lower grille: rows of open hexagons, each with a raised brow along its top.
cells_, brows = [], []
PY, PZ = .0660, .0290
lo_y = lambda z: .463 - (z - .420) * .62           # the slanting end of the panel, frame 33
for r_ in range(-1, 8):
    for c_ in range(-9, 10):
        cy, cz = (c_ + .5 * (r_ % 2)) * PY, .418 + r_ * PZ
        if not (.400 < cz < .580) or abs(cy) > lo_y(cz) + .075:
            continue
        if abs(cy) > lo_y(cz) - .012:             # past the opening only the brows go on, moulded in the bumper
            if abs(cy) > lo_y(cz) + .022:
                b0, b1 = (Vector((skin_x(cy + q_ * PY * .20, cz + .2 * PZ) + .001, cy + q_ * PY * .20, cz + .2 * PZ)) for q_ in (-1, 1))
                brows.append(bar(b0, b1, .0050, .008, .0018, X))
            continue
        ring = []
        for dy, dz in ((-.50, 0), (-.27, .60), (.27, .60), (.50, 0), (.27, -.60), (-.27, -.60)):
            y_, z_ = cy + dy * PY * .98, cz + dz * PZ * .98
            ring.append(Vector((skin_x(y_, z_) - .014, y_, z_)))
        cells_.append(sweep(ring, superellipse(.0024, .0085, 3, 8), X, closed=True))
        b0, b1 = (Vector((skin_x(cy + q_ * PY * .20, cz + .58 * PZ) - .004, cy + q_ * PY * .20, cz + .58 * PZ)) for q_ in (-1, 1))
        brows.append(bar(b0, b1, .0052, .010, .0018, X))
mesh_object('Lower grille', merged(*cells_), 'black', sharp=50)
mesh_object('Lower grille brows', merged(*brows), 'roof', sharp=50)
# Satin strips along the lower lips, front and rear.
for nm, key in (('Front', 'skid_front'), ('Rear', 'skid_rear')):
    q = anchors[key]
    p, n = both(q)
    p = smooth_path([a + b * .0008 for a, b in zip(p, n)], 4)
    n = smooth_path(n, 4)
    mesh_object(nm + ' skid strip', sweep(p, superellipse(.0042, .0040, 2.6, 12), n, scale=end_taper(p, .03, .3)), 'silver', sharp=60)

def lettering(height, frame, depth, weight=.24, pitch=2.05):
    """NEXON in the maker's wide square capitals: strokes in the frame's x (right) and y (up), standing along z."""
    W = 1.42
    glyph = {'N': [[(0, 0), (0, .62)], [(0, 1), (W, 0)], [(W, .38), (W, 1)]], 'E': [[(W, 1), (0, 1), (0, 0), (W, 0)], [(.10, .5), (W * .94, .5)]],
             'X': [[(0, 0), (W, 1)], [(0, 1), (W * .40, .60)], [(W * .60, .40), (W, 0)]], 'O': [[(0, 0), (W, 0), (W, 1), (0, 1), (0, 0)]]}
    out_ = []
    for k, c in enumerate('NEXON'):
        for line in glyph[c]:
            q = [(a_ - W / 2 + (k - 2) * pitch, b_ - .5) for a_, b_ in line]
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
# The rear camera and release sit under the badge, on a black foot.
m_ = anchors['badge_mount']
f = face_frame(Vector(m_[:3]) - Vector(m_[3:6]) * .004, m_[3:6])
mesh_object('Badge rear foot', prism([(-.050, .048), (-.044, -.012), (-.026, -.036), (.026, -.036), (.044, -.012), (.050, .048)], .016, f @ Matrix.Translation((.014, 0, 0)), .004), 'gloss')
mesh_object('Rear camera', lathe([(0, .006), (.0065, .0052), (.0085, .002), (.0090, -.004)], 24, axis_frame(f @ Vector((.012, 0, -.022)), Vector(m_[3:6]) + Vector((0, 0, -.6)))), 'gauge')
q = anchors['name'][6]
f = axis_frame(Vector((q[0], 0, q[2])), (q[3], 0, q[5]))
mesh_object('Badge nexon', lettering(.0190, f @ Matrix.Diagonal((1.30, 1, 1, 1)), .005, .19, 2.75), 'chrome')

# Lamps: mesh.py cut the lenses out of the body's own skin, so they sit flush.
for s, sy in (('L', 1), ('R', -1)):
    for nm, mat in (('Headlamp DRL ', 'drl'), ('Rear bumper lamp ', 'tail_clear')):
        ob = load_part(nm + s, sharp=60)
        ob.data.materials.clear()
        ob.data.materials.append(M[mat])
    load_part('Headlamp lens ' + s, sharp=60, swap={'glass': 'lens'})
    load_part('Projector lens ' + s, sharp=60, swap={'glass': 'lens'})
    load_part('Tail lamp ' + s, sharp=60, swap={'smoke': 'gloss'})
    load_part('Tail lamp gate ' + s, sharp=60, swap={'smoke': 'gloss'})
    load_part('Reflector ' + s, sharp=60)
    mirror = lambda a, sy=sy: (Vector((a[0], sy * a[1], a[2])), Vector((a[3], sy * a[4], a[5])))
    slat = lambda q, w: (lambda p, n: sweep([a + b * .0012 for a, b in zip(p, n)], superellipse(w, .0026, 3, 10), n))(*zip(*[mirror(a) for a in q]))
    mesh_object('Headlamp cells ' + s, merged(*[slat(q, .0040) for q in anchors['cells']]), 'cells', sharp=50)
    mesh_object('Tail lamp slats ' + s, merged(*[slat(q, .0024) for q in anchors['tail_slats']]), 'tail', sharp=50)
    # Projector: a lens in a bright ring at the outer end of its pocket, with a stepped reflector beside it.
    p, n = mirror(anchors['projector'])
    aim = (1, sy * .30, 0)
    f = axis_frame(p - X * .018 - Vector((0, sy * .006, 0)), aim)
    mesh_object('Headlamp projector ' + s, lathe([(0, .0100), (.009, .0090), (.0150, .0062), (.0186, .0020), (.0190, -.010)], 40, f), 'reflector')
    mesh_object('Headlamp shroud ' + s, lathe([(.0194, -.010), (.0200, .0050), (.0220, .0072), (.0240, .0050), (.0250, -.012)], 56, f, cap=False), 'dish')
    g_ = face_frame(p - X * .020 + Vector((.004, -sy * .046, 0)), aim)
    mesh_object('Headlamp reflector ' + s, merged(*[rbox((.010, .022, .034), .002, g_ @ Matrix.Translation((.004 * k, sy * -.013 * k, -.004)) @ Matrix.Rotation(radians(18 * sy), 4, 'Z')) for k in (0, 1)]), 'flasher')
    # Ledges across the pod, the fog lamp on the first of them.
    shelves = []
    for q in anchors['pod_ledges']:
        (a, na), (b, nb) = mirror(q[0]), mirror(q[1])
        d = b - a
        shelves.append(bar(a + d * .02 - na * .006, b - d * .02 - nb * .006, .026, .0075, .002, (0, 0, 1)))
    mesh_object('Lamp pod ledges ' + s, merged(*shelves), 'roof')
    p, n = mirror(anchors['fog_front'])
    f = face_frame(p - X * .004, aim)
    mesh_object('Fog lamp ring ' + s, rbox((.016, .074, .032), .006, f @ Matrix.Translation((-.006, 0, 0)), 4), 'gloss')
    mesh_object('Fog lamp ' + s, merged(*[rbox((.008, .030, .022), .0035, f @ Matrix.Translation((.0015, q_ * .0165, 0)), 3) for q_ in (1, -1)]), 'flasher')
a = anchors['stop']
f = face_frame(Vector(a[:3]) + Vector((.004, 0, -.002)), a[3:6])
mesh_object('High stop lamp', prism([(-.120, -.0045), (.120, -.0045), (.117, .0045), (-.117, .0045)], .014, f @ Matrix.Translation((.0030, 0, 0)), .003), 'tail')
eyes = [lathe([(0, .0022), (.0095, .0020), (.0108, .0008), (.0110, -.004)], 28, axis_frame(Vector((p[0], q_ * p[1], p[2])), (p[3], q_ * p[4], p[5]))) for p in [anchors['sensor_front']] + anchors['sensors'] for q_ in (1, -1)]
mesh_object('Parking sensors', merged(*eyes), 'black')

# Number plates, silver with the car's name, as in the maker's pictures.
z0 = anchors['plate_front'][2]
px = max(skin_x(y, z) for y in (-.25, -.12, 0, .12, .25) for z in (z0 - .045, z0 + .045)) - .003
mesh_object('Plate front rim', rbox((.040, .512, .112), .004, Matrix.Translation((px - .014, 0, z0))), 'gauge')
mesh_object('Plate front', rbox((.004, .500, .100), .0019, Matrix.Translation((px + .0075, 0, z0))), 'plate')
mesh_object('Plate front text', lettering(.040, axis_frame(Vector((px + .0096, 0, z0)), (1, 0, 0)), .0016), 'ink')
x, y, z, nx, ny, nz = anchors['plate_rear']
g = face_frame(Vector((x, 0, z)), (nx, 0, nz))
f = axis_frame(Vector((x, 0, z)), (nx, 0, nz))
mesh_object('Plate rear rim', prism([(-.258, -.058), (.258, -.058), (.258, .058), (-.258, .058)], .034, g @ Matrix.Translation((.006, 0, 0)), .003), 'black')
mesh_object('Plate rear', prism([(-.250, -.050), (.250, -.050), (.250, .050), (-.250, .050)], .008, g @ Matrix.Translation((.009, 0, 0)), .002), 'plate')
mesh_object('Plate rear text', lettering(.040, f @ Matrix.Translation((0, 0, .0094)), .0016), 'ink')
for s, sy in (('L', 1), ('R', -1)):
    mesh_object('Plate lamp ' + s, rbox((.014, .040, .009), .003, g @ Matrix.Translation((.006, sy * .10, .066))), 'lampglass')

loop = [Vector(p[:3]) + Vector(p[3:6]) * .0001 for p in anchors['flap']]
mesh_object('Fuel flap line', sweep(loop, superellipse(.0013, .0007, 2.2, 8), [Vector(p[3:6]) for p in anchors['flap']], closed=True), 'black')

# Satin roof rails on black feet.
for s, sy in (('L', 1), ('R', -1)):
    p = [Vector((a[0], sy * a[1], a[2])) for a in anchors['rail']]
    run_ = smooth_path(p, 6)
    mesh_object('Roof rail ' + s, sweep(run_, superellipse(.0300, .0160, 5, 24), (0, sy * .22, 1), scale=end_taper(run_, .022, .72)), 'silver', sharp=60)
    # A black foot closes the space under each end and the middle.
    feet = []
    for k0, k1 in ((3, 10), (22, 26), (len(run_) - 15, len(run_) - 4)):
        q = [run_[k] - Vector((0, sy * .002, .026)) for k in range(k0, k1)]
        feet.append(sweep(q, superellipse(.0200, .022, 3, 16), (0, sy * .30, 1)))
    mesh_object('Roof rail feet ' + s, merged(*feet), 'black')

# Door mirrors: black shells with an indicator strip, on a foot at the waist.
for s, sy in (('L', 1), ('R', -1)):
    door_ = hinges['Door F' + s]
    x, y, z = anchors['mirror'][:3]
    head = Matrix.Translation((MIRROR[0], sy * MIRROR[1], MIRROR[2])) @ Matrix.Rotation(radians(-9 * sy), 4, 'Z')
    foot, top = Vector((x, sy * (y - .006), z - .004)), Vector((x - .004, sy * (MIRROR[1] - .045), MIRROR[2] - .052))
    mesh_object('Mirror foot ' + s, sweep(smooth_path([foot, foot * .5 + top * .5 + Vector((0, 0, -.004)), top], 5), superellipse(.040, .015, 2.6, 20), (0, 0, 1)), 'black', door_)

    def mirror_shell(bm, head=head, sy=sy):
        bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=28, radius=1)
        for v in bm.verts:
            p = v.co
            q_ = [copysign(abs(c) ** .62, c) for c in p]
            u = q_[1] * sy
            v.co = Vector((max(q_[0] * (.090 - .016 * u), -.030), q_[1] * .114, q_[2] * (.074 - .008 * u) + .008 * u))
        bmesh.ops.transform(bm, matrix=head, verts=bm.verts)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh_object('Mirror ' + s, mirror_shell, 'top', door_, sharp=50)

    def pane(bm, grow, x0, x1, head=head, sy=sy):
        rows = []
        for x_ in (x0, x1):
            row = []
            for t in np.linspace(0, 2 * pi, 64, endpoint=False):
                c_, s_ = (copysign(abs(v) ** .50, v) for v in (cos(t), sin(t)))
                row.append(bm.verts.new(head @ Vector((x_, sy * (.101 + grow) * c_, (.062 + grow - .007 * c_) * s_ + .007 * c_))))
            rows.append(row)
        for k in range(64):
            bm.faces.new((rows[0][k], rows[0][k - 1], rows[1][k - 1], rows[1][k]))
        bm.faces.new(rows[0])
        bm.faces.new(rows[1][::-1])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh_object('Mirror rim ' + s, lambda bm: pane(bm, .0035, -.0315, -.024), 'black', door_, sharp=40)
    mesh_object('Mirror glass ' + s, lambda bm: pane(bm, 0, -.0325, -.026), 'reflector', door_, sharp=40)

    def strip_(bm, head=head, sy=sy):          # a clear band that follows the shell across its front and round the end
        rows = []
        for t in np.linspace(.02, .985, 26):
            row = []
            for dz, out_ in ((-.0062, 0), (-.0050, .0016), (.0050, .0016), (.0062, 0)):
                c = Vector(((1 - t * t) ** .5, t, 0))
                q_ = [abs(w) ** .62 for w in c]
                v = q_[1]
                row.append(bm.verts.new(head @ Vector((q_[0] * (.090 - .016 * v) * .985 + .0012 + out_ * c.x, sy * (v * .114 * .985 + .0012 + out_ * c.y), .004 + .012 * v + dz))))
            rows.append(row)
        for r0, r1 in zip(rows[:-1], rows[1:]):
            for k in range(3):
                bm.faces.new((r0[k], r0[k + 1], r1[k + 1], r1[k]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh_object('Mirror indicator ' + s, strip_, 'clear', door_)

# Windscreen wipers, parked towards the car's left. The rear one hides under the spoiler.
for i, (pv, bl) in enumerate(zip(anchors['wiper'], anchors['blade'])):
    n = Vector(pv[0][3:6])
    pts = [Vector(p[:3]) + Vector(p[3:6]) * .013 for p in bl]
    a, b = Vector(pv[0][:3]) + n * .014, pts[2] + Vector(bl[2][3:6]) * .010
    mesh_object(f'Wiper pivot {i}', lathe([(.020, -.022), (.019, .0), (.013, .010), (0, .012)], 28, axis_frame(a, n)), 'black')
    mesh_object(f'Wiper arm {i}', bar(a, b, .015, .008, .003, n), 'black')
    ups = [Vector(bl[min(4, k // 6)][3:6]) for k in range(25)]
    pts = smooth_path(pts, 6)
    mesh_object(f'Wiper blade {i}', sweep(pts, superellipse(.0055, .0085, 3, 12), ups, scale=end_taper(pts, .02)), 'tyre')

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

# Exhaust, the rubber deflectors ahead of the wheels and what shows underneath.
mesh_object('Exhaust', lathe([(.018, 0), (.022, 0), (.022, .14), (.018, .14)], 24, axis_frame(Vector((-1.690, -.36, .310)), (1, 0, .10))), 'under')
mesh_object('Silencer', rbox((.22, .46, .14), .05, Matrix.Translation((-1.60, -.18, .345)), 5), 'under')
mesh_object('Rear axle beam', rbox((.09, 1.10, .07), .025, Matrix.Translation((-AXLE_X, 0, .320))), 'under')
flaps = []
for sy in (1, -1):
    flaps += [rbox((.012, .190, z1_ - .205), .004, Matrix.Translation((x_, sy * .770, (z1_ + .205) / 2)) @ Matrix.Rotation(radians(r_), 4, 'Y')) for x_, z1_, r_ in ((AXLE_X + .375, .33, -4), (-AXLE_X + .385, .36, -4))]
mesh_object('Air deflectors', merged(*flaps), 'tyre')

# Cabin: dark lower half, pale pillars and roof lining, right-hand drive. Seats stand higher than in a hatchback.
FL = .315
mesh_object('Floor', rbox((1.72, 1.30, .03), .01, Matrix.Translation((-.09, 0, FL))), 'floor')
for nm, cy in (('Seat L', .36), ('Seat R', -.36)):
    mesh_object(nm + ' cushion', rbox((.50, .49, .13), .05, Matrix.Translation((.06, cy, .620)), 5), 'seat_cloth')
    mesh_object(nm + ' bolsters', merged(*[rbox((.44, .085, .10), .04, Matrix.Translation((.05, cy + q_ * .210, .665)), 5) for q_ in (1, -1)]), 'dash')
    mesh_object(nm + ' base', rbox((.40, .40, .24), .02, Matrix.Translation((.06, cy, .445))), 'floor')
    back = Matrix.Translation((-.245, cy, .920)) @ Matrix.Rotation(radians(-18), 4, 'Y')
    mesh_object(nm + ' back', rbox((.11, .47, .60), .05, back, 5), 'seat_cloth')
    mesh_object(nm + ' wings', merged(*[rbox((.14, .075, .46), .034, back @ Matrix.Translation((.020, q_ * .210, -.02)), 5) for q_ in (1, -1)]), 'dash')
    mesh_object(nm + ' headrest', rbox((.09, .26, .17), .042, Matrix.Translation((-.365, cy, 1.290)) @ Matrix.Rotation(radians(-14), 4, 'Y'), 5), 'seat_cloth')
mesh_object('Rear bench cushion', rbox((.48, 1.18, .14), .05, Matrix.Translation((-.79, 0, .650)), 5), 'seat_cloth')
back = Matrix.Translation((-1.085, 0, .940)) @ Matrix.Rotation(radians(-22), 4, 'Y')
mesh_object('Rear bench back', merged(rbox((.11, .46, .56), .045, back @ Matrix.Translation((0, .345, 0)), 5), rbox((.11, .67, .56), .045, back @ Matrix.Translation((0, -.225, 0)), 5)), 'seat_cloth')
for nm, cy in (('L', .36), ('R', -.36)):
    mesh_object('Rear headrest ' + nm, rbox((.075, .25, .14), .035, Matrix.Translation((-1.205, cy, 1.255)) @ Matrix.Rotation(radians(-18), 4, 'Y'), 5), 'seat_cloth')
mesh_object('Parcel shelf', rbox((.32, 1.02, .014), .005, Matrix.Translation((-1.46, 0, 1.080))), 'trim')
lids.boot_floor(globals(), -1.24, -1.80, .52, .640)

# Dashboard in three tones: dark top, carbon-look band, pale lower half; wide screen, slim vents, touch panel.
mesh_object('Dashboard', rbox((.36, 1.34, .20), .06, Matrix.Translation((.735, 0, .865)), 5), 'light_trim')
mesh_object('Dash band', rbox((.20, 1.33, .070), .012, Matrix.Translation((.650, 0, .955)), 3), 'dash')
mesh_object('Dash top', rbox((.50, 1.32, .07), .03, Matrix.Translation((.805, 0, 1.015)), 5), 'dash')
mesh_object('Dash strip', rbox((.008, 1.28, .006), .002, Matrix.Translation((.5485, 0, .924))), 'silver')
mesh_object('Touch screen', rbox((.022, .262, .150), .010, Matrix.Translation((.545, .025, 1.055)) @ Matrix.Rotation(radians(8), 4, 'Y'), 4), 'gloss')
mesh_object('Touch screen display', rbox((.0016, .240, .128), .0007, Matrix.Translation((.545, .025, 1.055)) @ Matrix.Rotation(radians(8), 4, 'Y') @ Matrix.Translation((-.0115, 0, 0))), 'screen')
mesh_object('Touch screen picture', rbox((.0010, .110, .070), .0004, Matrix.Translation((.545, .025, 1.055)) @ Matrix.Rotation(radians(8), 4, 'Y') @ Matrix.Translation((-.0126, .030, 0))), 'mood')
vents = []
for cy in (.565, .100, -.055, -.600):
    vents += [rbox((.010, .125 if abs(cy) > .3 else .140, .004), .0015, Matrix.Translation((.546, cy, .940 + k * .010))) for k in range(4)]
mesh_object('Vents', merged(*vents), 'black')
mesh_object('Climate panel', rbox((.016, .250, .070), .010, Matrix.Translation((.545, .015, .830)) @ Matrix.Rotation(radians(-14), 4, 'Y'), 4), 'gloss')
mesh_object('Centre console', merged(rbox((.66, .20, .26), .04, Matrix.Translation((.31, .0, .455)), 5), rbox((.24, .24, .40), .05, Matrix.Translation((.650, .0, .640)), 5)), 'dash')
mesh_object('Console rails', merged(*[rbox((.012, .010, .36), .003, Matrix.Translation((.530, q_ * .118, .680)) @ Matrix.Rotation(radians(14), 4, 'Y')) for q_ in (1, -1)]), 'silver')
mesh_object('Drive selector', lathe([(.030, 0), (.030, .016), (.026, .020), (0, .020)], 40, Matrix.Translation((.315, -.045, .585))), 'silver')
steer = axis_frame(Vector((.425, -.36, .985)), (-cos(radians(24)), 0, sin(radians(24))))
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
pod = Matrix.Translation((.605, -.36, 1.075)) @ Matrix.Rotation(radians(14), 4, 'Y')
mesh_object('Instrument hood', rbox((.14, .350, .020), .009, pod @ Matrix.Translation((.0, 0, .070)), 4), 'dash')
mesh_object('Instrument pod', rbox((.10, .340, .132), .030, pod @ Matrix.Translation((.045, 0, -.002)), 5), 'dash')
to_driver = pod.to_3x3() @ Vector((-1, 0, 0))
mesh_object('Driver display', rbox((.003, .262, .102), .0014, pod @ Matrix.Translation((-.0065, 0, -.002))), 'screen')
for nm, cy, top_, step, unit in (('Tachometer', .080, 7, 1, 'x1000'), ('Speedometer', -.080, 220, 20, 'km/h')):
    cabin.gauge(globals(), nm, axis_frame(pod @ Vector((-.0085, cy, -.004)), to_driver), .044, top_, step, bezel='silver', unit=unit)
cabin.fit(globals(), steer, .330, .775, 1.030, .90, .59, -.265, lever=((.400, .035, .575), (.375, .035, .700)), mirror=(.352, 0, 1.405), bulkhead=True,
          posts=[((-.320, cy, 1.185), (-.360, cy, 1.295)) for cy in (.36, -.36)])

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

bpy.context.view_layer.update()
lids.ride(tailgate, 'Rear window seal*', 'Tail lamp gate*', 'Badge rear*', 'Rear camera', 'Badge nexon', 'High stop lamp')
lids.engine(globals(), bonnet, 1.04, 1.78, .30, .44, 'transverse', (.36, .56, .42), 'case', drum=False)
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
bpy.ops.wm.save_as_mainfile(filepath=str(out / 'nexon.blend'))
bpy.ops.export_scene.gltf(filepath=str(out / 'nexon.glb'), export_format='GLB', export_apply=True,
                          export_yup=True, export_cameras=False, export_lights=False)
print('saved', out)
