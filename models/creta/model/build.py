"""Assemble the Hyundai Creta in BlenderCLI.

blender model/build.py PARTS_DIR OUT_DIR [decimate_ratio]

Loads the polygonised panels from mesh.py, adds the turned and boxed trim
(wheels, lamps, grille, rails, mirrors, handles, wipers, cabin), sets the hinge and
axle pivots, checks door and wheel clearance with bl_shape.sweep, then saves
creta.blend and exports creta.glb.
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

AXLE_X, AXLE_Z, TRACK_Y = 1.305, (.337, .337), (.780, .782)   # front, rear
AXLE_OFFSET = 0.


for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob)
scene = bpy.context.scene
scene.unit_settings.system = 'METRIC'
car = bpy.data.collections.new('Creta')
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
    'paint': material('Creta paint', (.006, .032, .185), .60, .36, 1.),
    'roof': material('Black cladding', (.022, .023, .025), .05, .55),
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
    'amber': material('Indicator', (.36, .095, .006), 0, .14, 0, 1, 0, .1),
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
    'silver': material('Satin silver', (.40, .41, .42), .65, .36),
    'grey': material('Sill grey', (.13, .132, .138), .55, .36),
    'disc': material('Brake disc', (.42, .42, .43), .55, .42),
    'screen': material('Touch screen', (.004, .010, .018), 0, .12, .6),
})
M.update({
    'roofpaint': material('Creta roof paint', (.006, .032, .185), .60, .36, 1.),
    'garnish': material('Pillar garnish', (.62, .63, .65), .80, .30, .3),
    'cloth_light': material('Seat cover grey', (.30, .30, .31), 0, .75),
    'blade': material('Wheel gunmetal', (.030, .031, .034), .45, .30, .6),
    'bars': material('Dark chrome', (.105, .108, .115), .75, .30, .4),
    'light': material('Light bar', (.86, .89, .92), 0, .20, 0, 1, 0, .25),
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
    rx, rz = cen[:, 0] - ax, cen[:, 2] - .337
    d = np.hypot(rx, rz) + 1e-9
    inward = -(n[:, 0] * rx + n[:, 2] * rz) / d
    wheelhouse = (d < .43) & ((np.abs(cen[:, 1]) < .84) | (inward > .45))
    under = (fm == 0) & (n[:, 2] < -.86) & (cen[:, 2] < np.where(cen[:, 0] > 1.0, .285, np.where(cen[:, 0] < -1.4, .36, .31)))   # true underbody only
    slots = [M[swap.get(k, k)] for k in IDS] + [M[swap.get(k, k)] for k in ('roof', 'amber', 'lampglass', 'tail', 'smoke', 'under', 'roofpaint', 'silver', 'grey')]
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
    cu.offset = size * .036 if body in ('CRETA', *'CRETA') and globals().get('HEAVY') else 0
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
bonnet = lids.hang(globals(), 'Bonnet', (1.085, 0, 1.118), -44, ['Bonnet'])
tailgate = lids.hang(globals(), 'Tailgate', (-1.530, 0, 1.590), 72, ['Tailgate', 'Tailgate glass'])
hinges = {}
for name in ('Door FL', 'Door FR', 'Door RL', 'Door RR'):
    front, side = name[5] == 'F', 1 if name.endswith('L') else -1
    x, y, z = anchors['hinge_front' if front else 'hinge_rear'][:3]
    hinge = hinges[name] = empty(name + ' hinge', (x - .004, side * (y + .014), z))
    load_part(name, hinge)
    load_part(name + ' glass', hinge, sharp=60)
    # Bright pull handle over a dished finger recess.
    hx, hy, hz, nx, ny, nz = anchors['handle_front' if front else 'handle_rear']
    f = face_frame(Vector((hx, side * hy, hz)), (nx, side * ny, nz)) @ Matrix.Rotation(radians(-3.5 * side), 4, 'X')
    grip = [f @ Vector((q, v, .002)) for v, q in ((-.128, .004), (-.108, .018), (-.070, .029), (0, .034), (.070, .029), (.108, .018), (.128, .004))]
    grip = smooth_path(grip, 5)
    mesh_object(name + ' handle', merged(sweep(grip, superellipse(.0075, .0150, 3, 18), (0, 0, 1), scale=end_taper(grip, .02, .45)),
                                         rbox((.014, .024, .024), .005, f @ Matrix.Translation((.001, .122, .002))),
                                         rbox((.014, .024, .024), .005, f @ Matrix.Translation((.001, -.122, .002)))), 'garnish', hinge, sharp=60)


# Wheels: 215/60 R17 on machined alloys with five twisted dark blades; mesh.py cut the face from its traced outlines.
def tyre_profile(R, W):
    r0 = .2262
    h = R - r0
    half = [(0, .84), (.10, .93), (.32, 1.0), (.58, .985), (.80, .93), (.93, .84), (.985, .68), (1.0, .40), (1.0, 0)]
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


# The maker's leaning H in an oval, in a unit of the oval's half width (right, up).
_STROKE = [(-.74, -.33), (-.52, -.415), (-.36, -.10), (-.17, .06), (.06, .20), (.02, .475), (-.20, .455), (-.33, .20), (-.50, -.02)]
_LINK = [(-.30, -.10), (.14, .02), (.30, .10), (-.14, -.02)]


def hyundai(size, frame, depth=.004):
    """Badge in the frame's local (y, z), standing along x."""
    f = frame @ Matrix.Translation((depth, 0, 0))
    ring = [f @ Vector((-depth * .5, size * .925 * cos(t), size * .455 * sin(t))) for t in np.linspace(0, 2 * pi, 64, endpoint=False)]
    n = f.to_3x3() @ Vector((1, 0, 0))
    left = [(-.72, -.30), (-.46, -.41), (-.24, -.05), (-.02, .43), (-.24, .435), (-.42, .12)]
    link_ = [(-.34, -.13), (.27, -.015), (.34, .13), (-.27, .015)]
    return merged(sweep(ring, superellipse(size * .062, depth * .5, 3, 12), n, closed=True),
                  *[prism([(q * a * size, q * b * size) for a, b in left], depth, f, depth * .25) for q in (1, -1)],
                  prism([(a * size, b * size) for a, b in link_], depth * .9, f, depth * .2))


TO_Z = Matrix(((0, 1, 0, 0), (0, 0, 1, 0), (1, 0, 0, 0), (0, 0, 0, 1)))      # local x to z, y to x, z to y


barrel = [(.2200, -.082), (.229, -.084), (.229, -.076), (.217, -.070), (.206, -.034), (.204, .008), (.210, .050), (.217, .060), (.224, .062), (.2300, .0630), (.2300, .056), (.2220, .054)]
for name, sx, sy in (('FL', 1, 1), ('FR', 1, -1), ('RL', -1, 1), ('RR', -1, -1)):
    e = 0 if sx > 0 else 1
    axle = empty('Axle ' + name, (sx * AXLE_X, sy * TRACK_Y[e], AXLE_Z[e]))
    frame = axis_frame(axle.location, (0, sy, 0), (0, 0, 1))
    mesh_object('Tyre ' + name, treaded(tyre_profile(.3440, .215), 256, frame), 'tyre', axle, sharp=50)
    mesh_object('Wheel rim ' + name, lathe(barrel, 96, frame, cap=False), 'gloss', axle)
    mesh_object('Wheel lip ' + name, lathe([(.2245, .0590), (.2262, .0640), (.2298, .0655), (.2310, .0600)], 96, frame, cap=False), 'wheel', axle)
    if name == 'FL':
        ob = load_part('Wheel', None, 40, {'chrome': 'wheel', 'black': 'blade'})
        face, ob.name = ob.data, 'Wheel face FL'
        ob.parent, ob.matrix_parent_inverse = axle, axle.matrix_world.inverted()
    else:
        ob = link(bpy.data.objects.new('Wheel face ' + name, face), axle)
    ob.matrix_world = frame
    mesh_object('Wheel hub ' + name, lathe([(0, .0605), (.027, .0600), (.0310, .0580), (.0330, .0510), (.0330, .036)], 60, frame), 'gloss', axle)
    mesh_object('Wheel badge ' + name, hyundai(.0225, frame @ Matrix.Translation((0, 0, .0600)) @ TO_Z, .0020), 'silver', axle)
    bolts = []
    for k in range(5):
        f = frame @ Matrix.Rotation(2 * pi * k / 5 + .74, 4, 'Z') @ Matrix.Translation((.0530, 0, 0))
        bolts.append(lathe([(0, .0500), (.0055, .0490), (.0088, .0460), (.0096, .036), (.0096, .028)], 6, f))
    mesh_object('Wheel bolts ' + name, merged(*bolts), 'silver', axle)
    mesh_object('Brake ' + name, lathe([(0, .012), (.080, .012), (.085, .004), (.142 if not e else .134, .004), (.142 if not e else .134, -.014), (0, -.014)], 72, frame), 'disc', axle)

X = Vector((1, 0, 0))
grid = np.array(anchors['grille'])           # rows by height, columns by y
ry, rz = grid[0, :, 1], grid[:, 0, 2]


def skin_x(y, z):
    j = np.clip((y - ry[0]) / (ry[1] - ry[0]), 0, len(ry) - 1.001)
    i = np.clip((z - rz[0]) / (rz[1] - rz[0]), 0, len(rz) - 1.001)
    a, b = int(i), int(j)
    u, v = i - a, j - b
    G = grid[:, :, 0]
    return float((G[a, b] * (1 - u) + G[a + 1, b] * u) * (1 - v) + (G[a, b + 1] * (1 - u) + G[a + 1, b + 1] * u) * v)


def strip_on(points, height, deep, back, step=.03):
    """A flat bar lying `back` behind the nose along (y, z) points; height may vary from point to point."""
    pts, hs = [], []
    hh = height if isinstance(height, (list, tuple)) else [height] * len(points)
    for (a, b), (h0, h1) in zip(zip(points[:-1], points[1:]), zip(hh[:-1], hh[1:])):
        n = max(1, int(hypot(b[0] - a[0], b[1] - a[1]) / step))
        for i in range(n):
            t = i / n
            pts.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
            hs.append(h0 + (h1 - h0) * t)
    pts.append(points[-1])
    hs.append(hh[-1])
    P = [Vector((skin_x(y, z) - back, y, z)) for y, z in pts]
    # A faceted section: broad sloping face above, a narrower one below, as on the car.
    sec = [(-.5, -deep), (-.5, -.006), (-.30, 0), (.12, 0), (.5, -.012), (.5, -deep)]

    def make(bm):
        rows = [[bm.verts.new(p + Vector((d, 0, s_ * h))) for s_, d in sec] for p, h in zip(P, hs)]
        for r0, r1 in zip(rows[:-1], rows[1:]):
            for k in range(6):
                bm.faces.new((r0[k], r0[(k + 1) % 6], r1[(k + 1) % 6], r1[k]))
        bm.faces.new(rows[0][::-1])
        bm.faces.new(rows[-1])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return make


# Grille: three rows of faceted dark-chrome bars between uprights, over fine horizontal slats; sizes from the maker's
# straight-on pictures. The rows below the badge run out into the bumper in points.
COLS = (.129, .353)
rows = [(.887, .024, .447), (.850 - .024, .036, .455), (.735, .034, .455)]
bars = []
for z, h, end in rows:
    cells = [(-end, -COLS[1]), (-COLS[1], -COLS[0]), (-COLS[0], COLS[0]), (COLS[0], COLS[1]), (COLS[1], end)]
    for a, b in cells:
        c = min(.045, (b - a) * .30)
        lo_, hi_ = (.62 if abs(a) < end - .001 else .8), (.62 if abs(b) < end - .001 else .8)
        bars.append(strip_on([(a, z), (a + c * .35, z), (a + c, z), (b - c, z), (b - c * .35, z), (b, z)], [h * lo_, h * lo_, h, h, h * hi_, h * hi_], .024, .012))
for z0, z1, h in ((.826, .838, .032), (.735, .742, .031)):
    for sy in (1, -1):
        bars.append(strip_on([(sy * .455, z0), (sy * .490, (z0 + z1) / 2), (sy * .533, z1)], [h * .9, h, h * .45], .024, .004))
bars.append(strip_on([(-.44, .648), (.44, .648)], .010, .024, .010))
for y in (-COLS[1], -COLS[0], COLS[0], COLS[1]):
    z = np.linspace(.905, .648, 8)
    bars.append(sweep([Vector((skin_x(y, q) - .020, y, q)) for q in z], superellipse(.0085, .014, 4, 12), (1, 0, 0)))
mesh_object('Grille bars', merged(*bars), 'bars', sharp=25)
slats = [sweep([Vector((skin_x(y, z) - .052, y, z)) for y in np.linspace(-.452, .452, 25)], superellipse(.0024, .008, 3, 8), (1, 0, 0)) for z in np.arange(.650, .905, .0092)]
mesh_object('Grille slats', merged(*slats), 'black', sharp=60)
mesh_object('Radiator', rbox((.02, .92, .46), .004, Matrix.Translation((1.950, 0, .68))), 'black')
a = Vector(anchors['camera'][:3])
mesh_object('Front camera', merged(rbox((.026, .034, .026), .004, Matrix.Translation(a - X * .014)), lathe([(0, .0040), (.0050, .0032), (.0066, 0), (.0070, -.004)], 24, axis_frame(a, X))), 'gloss')
# Lower intake: framed by the silver skid plate, two bars, uprights and the radar cover in the middle.
bars = [sweep([Vector((skin_x(y, z) - .034, y, z)) for y in np.linspace(-.436, .436, 41)], superellipse(.0055, .014, 3, 12), (1, 0, 0)) for z in (.480, .428)]
bars += [sweep([Vector((skin_x(y, z) - .030, y, z)) for z in np.linspace(.515, .385, 6)], superellipse(.0050, .012, 3, 12), (1, 0, 0)) for y in (-.344, -.129, .129, .344)]
bars += [sweep([Vector((skin_x(y, z) - .062, y, z)) for y in np.linspace(-.436, .436, 25)], superellipse(.0024, .008, 3, 8), (1, 0, 0)) for z in np.arange(.388, .520, .012)]
mesh_object('Intake bars', merged(*bars), 'black')
mesh_object('Radar cover', rbox((.018, .165, .118), .006, Matrix.Translation((skin_x(0, .45) - .030, 0, .452))), 'gauge')

# Badges. The name is set in wide, leaning capitals.
BOLD = Matrix(((1.55, .30, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)))
HEAVY = True
a = anchors['badge']
f = face_frame(Vector((skin_x(0, .824) - .004, 0, .824)), (1, 0, .02))
mesh_object('Badge front back', prism(oval(.103, .050), .030, f, .002), 'gloss')
mesh_object('Badge front', hyundai(.104, f, .008), 'chrome')
a = anchors['badge_rear']
mesh_object('Badge rear', hyundai(.070, face_frame(Vector((a[0] - .002, 0, a[2])), a[3:6]), .006), 'chrome')


def lettering(name, word, key, size, at):
    q = anchors[key]

    def along(t):
        i = min(max(t, 0), .9999) * (len(q) - 1)
        k = int(i)
        A, B = (np.array(q[j]) for j in (k, k + 1))
        m = A + (B - A) * (i - k)
        return Vector(m[:3]), Vector(m[3:6])
    if key == 'trim':                    # the other side of the tailgate
        q = [[p[0], -abs(p[1]), p[2], p[3], -abs(p[4]), p[5]] for p in q]
    cabin.glyphs(globals(), name, [(c, size, axis_frame(along(t)[0] + along(t)[1] * .0012, along(t)[1]) @ BOLD) for c, t in zip(word, at)], 'chrome', .0018)


lettering('Badge creta', 'CRETA', 'name', .0290, (.09, .30, .50, .70, .91))
lettering('Badge trim', 'SX', 'trim', .0270, (.22, .78))

# Lamps: mesh.py cut the lenses out of the body's own skin, so they sit flush.
def recolour(name, mat):
    ob = bpy.data.objects[name]
    ob.data.materials.clear()
    ob.data.materials.append(M[mat])


for s, sy in (('L', 1), ('R', -1)):
    load_part('Headlamp back ' + s, sharp=60, swap={'smoke': 'housing'})
    for n, mat in (('Headlamp DRL ', 'drl'), ('Headlamp indicator ', 'flasher')):
        load_part(n + s, sharp=60)
        recolour(n + s, mat)
    load_part('Headlamp lens ' + s, sharp=60, swap={'glass': 'lens'})
    load_part('Low lamp back ' + s, sharp=60, swap={'smoke': 'housing'})
    load_part('Low lamp lens ' + s, sharp=60, swap={'glass': 'lens'})
    load_part('Tail lamp ' + s, sharp=60, swap={'smoke': 'gloss'})
    load_part('Tail lamp gate ' + s, sharp=60, swap={'smoke': 'gloss'})
    load_part('Reflector ' + s, sharp=60)
    # Two dark dividers make the indicator's three cells.
    ribs = []
    for c in anchors['cells']:
        a_, b_ = (Vector((q[0], sy * q[1], q[2])) for q in c)
        ribs.append(bar(a_, b_ + (b_ - a_) * .1, .0035, .022, .001, (1, 0, 0)))
    mesh_object('Headlamp cells ' + s, merged(*ribs), 'gloss')
    # The square headlamp: two wide projector lenses, one above the other, in faceted bright bowls.
    for (nm, k) in (('Headlamp low ', 0), ('Headlamp high ', 1)):
        a = anchors['low'][k]
        d_ = Vector((1, sy * .80, .02)).normalized()
        f = axis_frame(Vector((a[0], sy * a[1], a[2])) - d_ * .004, d_)

        def optic(bm, f=f, seed=k):
            rng, nu, nv, g_ = np.random.default_rng(5 + seed), 12, 6, {}
            for i in range(nu + 1):
                for j in range(nv + 1):
                    a_, b_ = 2 * i / nu - 1, 2 * j / nv - 1
                    dish = .021 * (abs(a_) ** 2.5 + abs(b_) ** 3) / 2
                    g_[i, j] = bm.verts.new(f @ Vector((.080 * a_, .0415 * b_, dish - .004 + float(rng.uniform(-.0022, .0022)))))
            for i in range(nu):
                for j in range(nv):
                    q_ = g_[i, j], g_[i + 1, j], g_[i + 1, j + 1], g_[i, j + 1]
                    for t in ((q_[0], q_[1], q_[2]), (q_[0], q_[2], q_[3])) if (i + j) % 2 else ((q_[0], q_[1], q_[3]), (q_[1], q_[2], q_[3])):
                        bm.faces.new(t)
        mesh_object(nm + s, optic, 'flasher', smooth=False)
    a, b = (Vector((q[0], sy * q[1], q[2])) for q in anchors['low'])
    c_ = axis_frame((a + b) / 2 - Vector((1, sy * .80, .02)).normalized() * .004, (1, sy * .80, .02))
    mesh_object('Headlamp divider ' + s, rbox((.158, .005, .020), .002, c_ @ Matrix.Translation((0, 0, .008))), 'chrome')
    # Two bars across the vent under each headlamp.
    blades = []
    for row in anchors['vent']:
        p = [Vector((q[0], sy * q[1], q[2])) - Vector((q[3], sy * q[4], q[5])) * .010 for q in row]
        blades.append(sweep(p, superellipse(.0060, .012, 3, 12), [Vector((q[3], sy * q[4], q[5])) for q in row]))
    mesh_object('Vent bars ' + s, merged(*blades), 'black')
    load_part('Pillar garnish ' + s, sharp=60)
    recolour('Pillar garnish ' + s, 'garnish')
load_part('Nose light bar', sharp=60)
recolour('Nose light bar', 'light')
a = anchors['stop']
f = face_frame(Vector((a[0] + .010, 0, a[2])), (-1, 0, -.10))
mesh_object('High stop lamp', prism([(-.228, -.015), (.228, -.015), (.252, .015), (-.252, .015)], .030, f @ Matrix.Translation((.0160, 0, 0)), .003), 'tail')
a = anchors['camera_rear']
f = face_frame(Vector(a[:3]), (-1, 0, 0))
mesh_object('Rear camera', merged(rbox((.030, .040, .024), .004, f @ Matrix.Translation((.004, 0, 0))), lathe([(0, .0035), (.0060, .0030), (.0072, 0), (.0075, -.004)], 24, axis_frame(Vector(a[:3]) - X * .0195, -X))), 'gloss')
q = anchors['sensors']
mesh_object('Parking sensors', merged(*[lathe([(0, .0022), (.0085, .0020), (.0098, .0008), (.0100, -.004)], 28, axis_frame(Vector(p[:3]), p[3:6])) for q_ in q for p in (q_, [q_[0], -q_[1], q_[2], q_[3], -q_[4], q_[5]])]), 'gauge')

# Rear skid plate: three rows of short dark slots either side of a silver tie.
slots = []
for row in anchors['tail_skid']:
    y_, x_ = [p[1] for p in row], [p[0] for p in row]
    for c in (.135, .215, .295, .375):
        for sy in (1, -1):
            c0, c1 = sy * (c - .033), sy * (c + .033)
            slots.append(bar(Vector((np.interp(c0, y_, x_) + .004, c0, row[0][2])), Vector((np.interp(c1, y_, x_) + .004, c1, row[0][2])), .010, .012, .003))
mesh_object('Rear slots', merged(*slots), 'bars')
row = anchors['tail_skid'][1]
mesh_object('Rear skid tie', rbox((.012, .150, .030), .006, Matrix.Translation((np.interp(0, [p[1] for p in row], [p[0] for p in row]) + .001, 0, row[0][2]))), 'silver')

# Number plates, white with the car's name, as in the maker's pictures.
z0 = .598
px = max(skin_x(y, z) for y in (-.25, -.1, 0, .1, .25) for z in (z0 - .05, z0 + .05)) + .004
mesh_object('Plate front rim', rbox((.030, .512, .122), .004, Matrix.Translation((px - .010, 0, z0))), 'black')
mesh_object('Plate front', rbox((.004, .500, .110), .0019, Matrix.Translation((px + .0065, 0, z0))), 'plate')
text_object('Plate front text', 'CRETA', .058, axis_frame(Vector((px + .0088, 0, z0 - .002)), (1, 0, 0)), 'ink')
x, y, z, nx, ny, nz = anchors['plate_rear']
g = face_frame(Vector((x, 0, z)), (nx, 0, nz))
f = axis_frame(Vector((x, 0, z)), (nx, 0, nz))
mesh_object('Plate rear rim', prism([(-.256, -.061), (.256, -.061), (.256, .061), (-.256, .061)], .034, g @ Matrix.Translation((.004, 0, 0)), .003), 'black')
mesh_object('Plate rear', prism([(-.250, -.055), (.250, -.055), (.250, .055), (-.250, .055)], .008, g @ Matrix.Translation((.007, 0, 0)), .002), 'plate')
text_object('Plate rear text', 'CRETA', .058, f @ Matrix.Translation((0, -.003, .0072)), 'ink')
for s, sy in (('L', 1), ('R', -1)):
    mesh_object('Plate lamp ' + s, rbox((.014, .034, .008), .003, Matrix.Translation((x - .004, sy * .085, .9930))), 'lampglass')

loop = [Vector(p[:3]) + Vector(p[3:6]) * .0001 for p in anchors['flap']]
mesh_object('Fuel flap line', sweep(loop, superellipse(.0013, .0007, 2.2, 8), [Vector(p[3:6]) for p in anchors['flap']], closed=True), 'black')

# Roof rails: a flat bright bar on each side, on feet that close the gap at both ends.
for s, sy in (('L', 1), ('R', -1)):
    base = [Vector((p[0], sy * p[1], p[2])) for p in anchors['rail']]
    n = len(base)
    rise = [.034 * min(1, sin(pi / 2 * min(1, i / 4)), sin(pi / 2 * min(1, (n - 1 - i) / 5))) for i in range(n)]
    top_ = smooth_path([p + Vector((0, 0, .004 + r)) for p, r in zip(base, rise)], 3)
    mesh_object('Roof rail ' + s, sweep(top_, superellipse(.017, .009, 3, 18), (0, 0, 1), scale=end_taper(top_, .10, .35)), 'garnish', sharp=60)

    def web(bm, base=base, rise=rise, sy=sy):
        a_ = [bm.verts.new(p - Vector((0, 0, .004))) for p in base]
        b_ = [bm.verts.new(p + Vector((0, 0, max(r - .002, 0)))) for p, r in zip(base, rise)]
        c_ = [bm.verts.new(p - Vector((0, sy * .008, .004))) for p in base]
        d_ = [bm.verts.new(p + Vector((0, -sy * .008, max(r - .002, 0)))) for p, r in zip(base, rise)]
        for i in range(len(base) - 1):
            for u, v in ((a_, b_), (b_, d_), (d_, c_), (c_, a_)):
                bm.faces.new((u[i], u[i + 1], v[i + 1], v[i]))
        for i in (0, -1):
            bm.faces.new((a_[i], b_[i], d_[i], c_[i]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh_object('Roof rail foot ' + s, web, 'garnish', sharp=40)

# Door mirrors: body-coloured shells with a clear indicator strip over a black base, on a foot at the waist.
for s, sy in (('L', 1), ('R', -1)):
    door_ = hinges['Door F' + s]
    x, y, z = anchors['mirror'][:3]
    head = Matrix.Translation((.585, sy * .918, 1.180)) @ Matrix.Rotation(radians(-10 * sy), 4, 'Z')
    foot, top = Vector((.690, sy * (y - .006), z + .012)), Vector((.605, sy * .862, 1.122))
    mesh_object('Mirror foot ' + s, sweep(smooth_path([foot, foot * .5 + top * .5 + Vector((0, 0, -.006)), top], 5), superellipse(.036, .016, 2.6, 20), (0, 0, 1)), 'black', door_)

    def mirror_shell(part, head=head, sy=sy):
        def make(bm):
            bmesh.ops.create_uvsphere(bm, u_segments=56, v_segments=36, radius=1)
            for v in bm.verts:
                q_ = [copysign(abs(c) ** .62, c) for c in v.co]
                u = q_[1] * sy
                v.co = Vector((max(q_[0] * (.098 - .020 * u), -.026), q_[1] * .108, q_[2] * (.080 - .014 * u) - .008 * u))
            cut = .020
            low = part == 'low'
            bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=(0, 0, -cut), plane_no=(0, sy * -.06, -1 if not low else 1), clear_outer=True)
            if low:
                for v in bm.verts:
                    v.co = Vector((v.co.x * .97, v.co.y * .97, v.co.z))
            edge = [e for e in bm.edges if e.is_boundary]
            bmesh.ops.contextual_create(bm, geom=edge)
            bmesh.ops.transform(bm, matrix=head, verts=bm.verts)
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        return make

    mesh_object('Mirror ' + s, mirror_shell('top'), 'paint', door_, sharp=50)
    mesh_object('Mirror base ' + s, mirror_shell('low'), 'gloss', door_, sharp=50)

    def pane(bm, grow, x0, x1, head=head, sy=sy):
        ring_ = []
        for x_ in (x0, x1):
            row = []
            for t in np.linspace(0, 2 * pi, 64, endpoint=False):
                c_, s_ = (copysign(abs(v) ** .50, v) for v in (cos(t), sin(t)))
                row.append(bm.verts.new(head @ Vector((x_, sy * (.094 + grow) * c_, (.065 + grow - .012 * c_) * s_ - .007 * c_))))
            ring_.append(row)
        for k in range(64):
            bm.faces.new((ring_[0][k], ring_[0][k - 1], ring_[1][k - 1], ring_[1][k]))
        bm.faces.new(ring_[0])
        bm.faces.new(ring_[1][::-1])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh_object('Mirror rim ' + s, lambda bm: pane(bm, .0035, -.0275, -.020), 'black', door_, sharp=40)
    mesh_object('Mirror glass ' + s, lambda bm: pane(bm, 0, -.0285, -.022), 'reflector', door_, sharp=40)
    strip = [head @ Vector((.0985 * (1 - abs(t) ** 2.8 * .42) - .012 * t, sy * .105 * t, -.022 + .004 * t)) for t in np.linspace(-.30, .97, 18)]
    mesh_object('Mirror indicator ' + s, sweep(strip, superellipse(.0045, .0050, 3, 12), (0, 0, 1), scale=end_taper(strip, .012, .3)), 'clear', door_)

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

# Shark-fin aerial.
a = Vector(anchors['antenna'][:3]) + Vector((-.030, 0, -.004))


def fin(bm):
    rows = []
    for t in np.linspace(0, 1, 9):                 # from the foot to the tip
        x0, x1 = .088 - .082 * t ** 1.2, -.076 - .006 * t
        w = .020 * (1 - t) ** .7 + .0022
        rows.append([bm.verts.new(a + Vector(((x0 + x1) / 2 + (x0 - x1) / 2 * cos(q_), w * copysign(abs(sin(q_)) ** .8, sin(q_)), -.006 + .064 * t))) for q_ in np.linspace(0, 2 * pi, 28, endpoint=False)])
    for r0, r1 in zip(rows[:-1], rows[1:]):
        for i in range(28):
            bm.faces.new((r0[i], r0[(i + 1) % 28], r1[(i + 1) % 28], r1[i]))
    bm.faces.new(rows[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)


mesh_object('Aerial fin', fin, 'roofpaint', sharp=60)

# Exhaust and what shows underneath.
mesh_object('Exhaust', lathe([(.018, 0), (.021, 0), (.021, .12), (.018, .12)], 24, axis_frame(Vector((-1.950, -.42, .345)), (1, 0, 0))), 'silver')
mesh_object('Silencer', rbox((.24, .42, .14), .05, Matrix.Translation((-1.76, -.22, .400)), 5), 'under')
for s, sy in (('L', 1), ('R', -1)):          # what closes the gap between the doors from inside
    mesh_object('Door post ' + s, rbox((.090, .010, .66), .004, Matrix.Translation((-.215, sy * .752, .72))), 'black')
mesh_object('Rear axle beam', rbox((.09, 1.10, .07), .025, Matrix.Translation((-1.305, 0, .335))), 'under')

# Cabin: dark lower half with light grey seats, right-hand drive.
FL = .345
mesh_object('Floor', rbox((1.80, 1.34, .03), .01, Matrix.Translation((-.09, 0, FL))), 'floor')
U = .085            # everything in the cabin sits this much higher than in a hatchback
for nm, cy in (('Seat L', .37), ('Seat R', -.37)):
    mesh_object(nm + ' cushion', rbox((.50, .49, .13), .05, Matrix.Translation((.04, cy, .55 + U)), 5), 'cloth_light')
    mesh_object(nm + ' bolsters', merged(*[rbox((.44, .085, .10), .04, Matrix.Translation((.03, cy + q_ * .210, .595 + U)), 5) for q_ in (1, -1)]), 'dash')
    mesh_object(nm + ' base', rbox((.40, .40, .20), .02, Matrix.Translation((.04, cy, .40 + U))), 'floor')
    back = Matrix.Translation((-.265, cy, .86 + U)) @ Matrix.Rotation(radians(-18), 4, 'Y')
    mesh_object(nm + ' back', rbox((.11, .47, .62), .05, back, 5), 'cloth_light')
    mesh_object(nm + ' wings', merged(*[rbox((.14, .075, .46), .034, back @ Matrix.Translation((.020, q_ * .210, -.02)), 5) for q_ in (1, -1)]), 'dash')
    mesh_object(nm + ' headrest', rbox((.09, .26, .17), .042, Matrix.Translation((-.385, cy, 1.245 + U)) @ Matrix.Rotation(radians(-14), 4, 'Y'), 5), 'cloth_light')
mesh_object('Rear bench cushion', rbox((.48, 1.20, .14), .05, Matrix.Translation((-.83, 0, .59 + U)), 5), 'cloth_light')
back = Matrix.Translation((-1.115, 0, .87 + U)) @ Matrix.Rotation(radians(-24), 4, 'Y')
mesh_object('Rear bench back', merged(rbox((.11, .47, .56), .045, back @ Matrix.Translation((0, .355, 0)), 5), rbox((.11, .69, .56), .045, back @ Matrix.Translation((0, -.235, 0)), 5)), 'cloth_light')
for nm, cy in (('L', .37), ('R', -.37)):
    mesh_object('Rear headrest ' + nm, rbox((.075, .25, .14), .035, Matrix.Translation((-1.245, cy, 1.180 + U)) @ Matrix.Rotation(radians(-18), 4, 'Y'), 5), 'cloth_light')
mesh_object('Parcel shelf', rbox((.42, 1.04, .014), .005, Matrix.Translation((-1.58, 0, 1.120))), 'trim')
lids.boot_floor(globals(), -1.28, -1.95, .52, .640)

# Dashboard with one long glass panel for both screens, vents and a satin strip.
mesh_object('Dashboard', rbox((.36, 1.34, .24), .07, Matrix.Translation((.715, 0, .870 + U)), 5), 'dash')
mesh_object('Dash top', rbox((.52, 1.32, .07), .03, Matrix.Translation((.800, 0, .970 + U)), 5), 'dash')
mesh_object('Dash strip', rbox((.012, .74, .022), .005, Matrix.Translation((.536, .280, .862 + U))), 'silver')
vents = []
for cy in (.54, .090, -.060, -.595):
    vents += [rbox((.010, .105 if abs(cy) > .3 else .125, .006), .002, Matrix.Translation((.536, cy, .905 + U + k * .012))) for k in range(3)]
mesh_object('Vents', merged(*vents), 'black')
mesh_object('Climate panel', rbox((.016, .290, .056), .010, Matrix.Translation((.540, .015, .800 + U)) @ Matrix.Rotation(radians(-10), 4, 'Y'), 4), 'gloss')
mesh_object('Centre console', merged(rbox((.64, .22, .24), .04, Matrix.Translation((.30, .0, .420 + U)), 5), rbox((.26, .24, .42), .05, Matrix.Translation((.620, .0, .600 + U)), 5)), 'dash')
steer = axis_frame(Vector((.415, -.37, .925 + U)), (-cos(radians(24)), 0, sin(radians(24))))
R_ = .184


def wheel_point(t, flat=.80):
    return steer @ Vector((R_ * cos(t), max(R_ * sin(t), -R_ * flat), 0))


loop = [wheel_point(t) for t in np.linspace(0, 2 * pi, 72, endpoint=False)]
mesh_object('Steering wheel', sweep(loop, superellipse(.0145, .0155, 2.2, 18), steer.to_3x3() @ Vector((0, 0, 1)), closed=True), 'bakelite')
mesh_object('Steering hub', lathe([(0, .030), (.045, .028), (.058, .020), (.062, .0), (.030, -.030)], 40, steer), 'dash')
# Four dots in place of a badge, as on this car's steering wheel.
mesh_object('Steering badge', merged(*[lathe([(0, .0315), (.0030, .0310), (.0034, .0270)], 16, steer @ Matrix.Translation((q_ * .011, 0, 0))) for q_ in (-1.5, -.5, .5, 1.5)]), 'silver')
for i, (ang, ln, wd) in enumerate(((0, .127, .046), (pi, .127, .046), (-pi / 2, .102, .060))):
    mesh_object(f'Steering spoke {i}', rbox((ln, wd, .014), .006, steer @ Matrix.Rotation(ang, 4, 'Z') @ Matrix.Translation((.052 + ln / 2, 0, .004))), 'dash')
mesh_object('Steering column', lathe([(.026, 0), (.026, .22), (0, .22)], 24, axis_frame(steer @ Vector((0, 0, -.03)), (1, 0, -.45))), 'dash')
# Twin 10.25-inch screens under one sheet of glass, curved round the driver.
pod = Matrix.Translation((.590, -.37, 1.020 + U)) @ Matrix.Rotation(radians(12), 4, 'Y')
centre = Matrix.Translation((.590, -.030, 1.020 + U)) @ Matrix.Rotation(radians(12), 4, 'Y')
mesh_object('Screen panel', rbox((.022, .700, .150), .010, Matrix.Translation((.592, -.195, 1.020 + U)) @ Matrix.Rotation(radians(12), 4, 'Y'), 4), 'gloss')
mesh_object('Instrument pod', rbox((.09, .60, .070), .030, Matrix.Translation((.650, -.195, .985 + U)), 5), 'dash')
mesh_object('Touch screen display', rbox((.0016, .245, .112), .0007, centre @ Matrix.Translation((-.0115, 0, .004))), 'screen')
to_driver = pod.to_3x3() @ Vector((-1, 0, 0))
for nm, cy, top_, step, unit in (('Tachometer', .098, 8, 1, 'x1000'), ('Speedometer', -.098, 220, 20, 'km/h')):
    cabin.gauge(globals(), nm, axis_frame(pod @ Vector((-.0115, cy, .002)), to_driver), .054, top_, step, bezel='silver', unit=unit)
mesh_object('Driver display', rbox((.0016, .068, .100), .0007, pod @ Matrix.Translation((-.0115, 0, .002))), 'screen')
cabin.fit(globals(), steer, .360, .775, .970, .92, .58, -.255, lever=((.345, 0, .530 + U), (.315, 0, .710 + U)), mirror=(.310, 0, 1.440), bulkhead=True,
          posts=[((-.340, cy, 1.13 + U), (-.380, cy, 1.25 + U)) for cy in (.37, -.37)])

# Moulded rubber seals round the windscreen and rear window, covering the cut edges inside and out.
seals = json.loads((parts / 'seals.json').read_text())
for key, nm in (('screen', 'Windscreen seal'), ('backlight', 'Rear window seal')):
    q = seals[key]
    ups = [Vector(a[3:6]) for a in q]
    mesh_object(nm, sweep([Vector(a[:3]) + n * .0004 for a, n in zip(q, ups)], superellipse(1, .0022, 2.6, 14), ups, closed=True, scale=[(a[6], 1) for a in q]), 'seal', sharp=70)
    mesh_object(nm + ' inner', sweep([Vector(a[7:10]) for a in q], superellipse(1, .0050, 2.6, 12), ups, closed=True, scale=[(a[10], 1) for a in q]), 'seal', sharp=70)

bpy.context.view_layer.update()
lids.ride(tailgate, 'Rear window seal*', 'Tail lamp gate*', 'Badge rear', 'Badge creta', 'Badge trim', 'High stop lamp', 'Rear camera', 'Rear wiper*', 'Plate rear*', 'Plate lamp*')
lids.engine(globals(), bonnet, 1.06, 1.90, .33, .45, 'transverse', (.38, .58, .42), 'case', drum=False)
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
bpy.ops.wm.save_as_mainfile(filepath=str(out / 'creta.blend'))
bpy.ops.export_scene.gltf(filepath=str(out / 'creta.glb'), export_format='GLB', export_apply=True,
                          export_yup=True, export_cameras=False, export_lights=False)
print('saved', out)
