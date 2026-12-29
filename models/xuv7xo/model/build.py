"""Assemble the Mahindra XUV 7XO in BlenderCLI.

blender model/build.py PARTS_DIR OUT_DIR [decimate_ratio]

Loads the polygonised panels from mesh.py, adds the turned and boxed trim
(wheels, lamps, grille, bumpers, mirrors, handles, wipers, cabin), sets the hinge and
axle pivots, checks door and wheel clearance with bl_shape.sweep, then saves
xuv7xo.blend and exports xuv7xo.glb.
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

AXLE_X, AXLE_Z, TRACK_Y = 1.375, (.362, .362), (.800, .800)   # front, rear
AXLE_OFFSET = 0.


for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob)
scene = bpy.context.scene
scene.unit_settings.system = 'METRIC'
car = bpy.data.collections.new('XUV 7XO')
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
    'paint': material('XUV 7XO paint', (.150, .004, .010), .55, .34, 1.),
    'roof': material('Charcoal plastic', (.028, .028, .029), 0, .48),
    'trim': material('Cabin trim', (.045, .045, .048), 0, .65),
    'seal': material('Window rubber', (.022, .022, .024), 0, .80, sheen=.2),
    'chrome': material('Chrome', (.93, .93, .95), 1, .06),
    'black': material('Satin black', (.012, .012, .014), .2, .45),
    'glass': material('Smoked glass', (.012, .015, .017), 0, .05, 0, .70, 0, sheen=.22),
    'under': material('Underbody', (.014, .014, .015), 0, .9, sheen=.1),
    'bright': material('Bright badge', (.92, .92, .93), .10, .20, .4),
    'blade': material('Wheel dark', (.016, .016, .018), .35, .34),
    'tyre': material('Tyre rubber', (.009, .009, .01), 0, .7),
    'wheel': material('Machined alloy', (.78, .79, .81), .55, .30, .3),
    'lens': material('Headlamp glass', (.03, .035, .045), 0, .03, 0, .12, 0, sheen=.5),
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
    'tooth': material('Grille black', (.012, .013, .015), 0, .34, .15),
    'tail_clear': material('Tail lamp clear', (.27, .28, .30), .40, .18, .5),
    'slat': material('Bright slat', (.80, .81, .82), .30, .20, .4),
    'eye': material('Projector lens', (.60, .64, .70), .85, .07),
    'dish': material('Headlamp dish', (.045, .048, .055), .75, .24),
    'wine': material('Tail lamp dark red', (.085, .003, .004), 0, .10, .6),
    'housing': material('Headlamp housing', (.010, .011, .013), .2, .40, sheen=.25),
    'gloss': material('Gloss black', (.006, .006, .007), .0, .20, .30),
    'flasher': material('Lamp reflector', (.24, .25, .27), .70, .28, .2, 1, 0, .005),
    'drl': material('Daytime lamp', (.90, .93, .96), 0, .18, 0, 1, 0, .25),
    'silver': material('Satin silver', (.55, .56, .58), .85, .30),
    'grey': material('Skid plate grey', (.10, .102, .108), .4, .42),
    'disc': material('Brake disc', (.40, .40, .41), .9, .38),
    'dusk': material('Dark chrome', (.075, .078, .083), .90, .30),
    'skid': material('Skid plate silver', (.50, .51, .53), .70, .36),
    'panel_grey': material('Skid plate panel', (.21, .215, .225), .55, .40),
    'leather': material('Seat leather', (.115, .095, .078), 0, .60),
    'leather2': material('Seat leather dark', (.060, .050, .045), 0, .55),
    'glow_screen': material('Screen picture', (.030, .075, .115), 0, .20, .6, glow=.35),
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


WELLS = (((1.362, 0.439, 0.366), .480), ((-1.38, 0.46, 0.392), .600))      # wheel arches (x, radius, z) and their inner walls, as in field.py


def load_part(name, parent=None, sharp=38, swap={}):
    d = np.load(parts / f'{name}.npz')
    v, f, m = d['v'], d['f'], d['m']
    field_n = d['n'] if 'n' in d.files else None
    if name == 'Body':                                       # the floor's edges show as thin ledges on the wheel-well walls: flatten them
        v = v.copy()
        for (ax, ar, az), wall in WELLS:
            side = np.sign(v[:, 1])
            on = (np.hypot(v[:, 0] - ax, v[:, 2] - az) < ar + .01) & (field_n[:, 1] * side > .15) & (np.abs(np.abs(v[:, 1]) - wall + .012) < .018)
            v[on, 1] = side[on] * wall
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
    rx, rz = cen[:, 0] - ax, cen[:, 2] - .362
    d = np.hypot(rx, rz) + 1e-9
    inward = -(n[:, 0] * rx + n[:, 2] * rz) / d
    wheelhouse = (d < .43) & ((np.abs(cen[:, 1]) < .84) | (inward > .45))
    under = ((fm == 0) | (fm == 6)) & (n[:, 2] < -.86) & (cen[:, 2] < .42)   # true underbody only
    slots = [M[swap.get(k, k)] for k in IDS] + [M[swap.get(k, k)] for k in ('roof', 'amber', 'lampglass', 'tail', 'smoke', 'under', 'skid', 'gloss', 'dusk', 'panel_grey')]
    fm = np.where(under | ((fm == 4) & (d < .53) & (np.abs(cen[:, 1]) < .93) & (np.abs(cen[:, 1]) > .30) & (cen[:, 2] > .15)), 11, fm)      # and the wheel wells, dull black
    if name == 'Body':
        for (ax, ar, az), wall in WELLS:
            y = np.abs(cen[:, 1])
            fm[(np.hypot(cen[:, 0] - ax, cen[:, 2] - az) < ar + .012) & (y > wall - .075) & (y < .85)] = 11
            fm[(fm == 12) & (np.hypot(cen[:, 0] - ax, cen[:, 2] - az) < ar + .07) & (y > wall - .075) & (y < .85)] = 11      # no silver from the skid plate in there
    used = sorted(set(fm.tolist()))
    for s in used:
        mesh.materials.append(slots[s])
    remap = np.zeros(16, int)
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
        protect |= m == 3
        # So do creases: shut lines, arch lips and lamp cut-outs fold if decimated.
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        owner = np.tile(np.arange(len(f)), 3)
        order = np.lexsort((e[:, 1], e[:, 0]))
        e, owner = e[order], owner[order]
        pair = np.flatnonzero((e[1:] == e[:-1]).all(1))
        crease = (n[owner[pair]] * n[owner[pair + 1]]).sum(1) < .82
        folds = np.zeros(len(v), bool)
        folds[e[pair[crease]].ravel()] = True
        if name == 'Wheel':                                  # decimation keeps these large folds well by itself
            folds[:] = False
        folds[(lo_c == 4) & (hi_c == 4)] = False             # black behind lamps and grille, and in the wheel wells
        protect |= folds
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
        mod.ratio = min(1, (kept + (len(f) - kept) * ratio * (3.2 if name == 'Wheel' else 4 if name.endswith('lass') else 5 if name.startswith(('Door', 'Bonnet', 'Tailgate', 'Boot')) else 1.9 if name == 'Body' else 1)) / len(f))
        print('PART', name, 'faces', len(f), 'kept', kept, 'ratio', round(mod.ratio, 3))
        mod.vertex_group = group.name
        mod.vertex_group_factor = 1.0
        mod.use_symmetry = False              # with it on, flat areas fold over themselves
        bpy.context.view_layer.objects.active = ob
        with bpy.context.temp_override(object=ob, active_object=ob):
            bpy.ops.object.modifier_apply(modifier=mod.name)
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    sharpen(bm, sharp)
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.validate()
    if field_n is not None:
        unfold(name, ob.data, v, field_n)
        field_normals(ob.data, v, field_n)
    return ob


def unfold(name, me, v, n, k=6):
    """Decimation sometimes folds a flat area over itself, which shows as a dark splinter. The middle layer of such a
    fold faces inwards, against the field's normal: take those triangles out, the layers above and below stay."""
    kd = KDTree(len(v))
    for i, co in enumerate(v.tolist()):
        kd.insert(co, i)
    kd.balance()
    c, f = (np.empty(len(me.polygons) * 3, np.float32) for _ in range(2))
    me.polygons.foreach_get('center', c)
    me.polygons.foreach_get('normal', f)
    c, f = c.reshape(-1, 3), f.reshape(-1, 3)
    near = np.array([[i for _, i, _ in kd.find_n(p, k)] for p in c.tolist()])
    bad = np.flatnonzero(np.einsum('fkj,fj->fk', n[near], f).max(1) < -.6)
    if len(bad):
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.faces.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.faces[i] for i in bad.tolist()], context='FACES')
        bm.to_mesh(me)
        bm.free()
    print('UNFOLD', name, len(bad))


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
    cu.offset = size * .036 if globals().get('HEAVY') else 0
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
bonnet = lids.hang(globals(), 'Bonnet', (1.060, 0, 1.172), -42, ['Bonnet'])
tailgate = lids.hang(globals(), 'Tailgate', (-1.797, 0, 1.712), 72, ['Tailgate', 'Tailgate glass'])
hinges = {}


def closed_line(points, sy, r=.0013, lift=.0002):
    q = [(Vector((p[0], sy * p[1], p[2])), Vector((p[3], sy * p[4], p[5]))) for p in points]
    return sweep([p + n * lift for p, n in q], superellipse(r, r * .6, 2.2, 8), [n for _, n in q], closed=True)


for name in ('Door FL', 'Door FR', 'Door RL', 'Door RR'):
    front, side = name[5] == 'F', 1 if name.endswith('L') else -1
    x, y, z = anchors['hinge_front' if front else 'hinge_rear'][:3]
    hinge = hinges[name] = empty(name + ' hinge', (x - .004, side * (y + .014), z))
    load_part(name, hinge)
    load_part(name + ' glass', hinge, sharp=60)
    # Flush handle: a body-coloured blade that lies in the door skin, shown by the line round it.
    mesh_object(name + ' handle', closed_line(anchors['handle_lines'][0 if front else 1], side, .0016), 'black', hinge)


# Wheels: 235/55 R19 on two-tone machined alloys; mesh.py cut the face from its traced openings.
def tyre_profile(R, W):
    r0 = .2540
    h = R - r0
    half = [(0, .86), (.05, .905), (.10, .915), (.12, .900), (.17, .945), (.38, .992), (.60, 1.0), (.78, .985), (.87, .955), (.885, .930), (.935, .895), (.968, .830), (.988, .745), (.993, .600), (.930, .585), (.930, .515), (.998, .500), (1.0, .240), (.930, .225), (.930, .150), (1.0, .135), (1.0, 0)]
    left = [(r0 + h * a, -W / 2 * b) for a, b in half]
    return left + [(r, -w) for r, w in left[-2::-1]]


def treaded(profile, segments=256, frame=Matrix(), blocks=60, depth=.0055):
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


# The maker's twin peaks in a square two units wide (right, up), traced from its photograph of the grille.
PEAKS = [[(-1.0, .70), (0, -.13), (0, -.39), (-.78, .32)], [(-1.0, .70), (-.78, .32), (-.65, -.11), (-.26, -.38), (-.15, -.31), (0, -.39), (-.32, -.70), (-.58, -.69), (-.74, -.04)]]


def peaks(size, frame, depth=.004):
    """Badge `size` wide in the frame's local (y, z), standing along x."""
    k = size / 2
    out = []
    for sy in (1, -1):
        for i, p in enumerate(PEAKS):
            q = [(sy * a * k, b * k) for a, b in p]
            out.append(prism(q if sy > 0 else q[::-1], depth, frame @ Matrix.Translation((depth * (1 - .25 * i), 0, 0)), depth * .22))
    return merged(*out)


TO_Z = Matrix(((0, 1, 0, 0), (0, 0, 1, 0), (1, 0, 0, 0), (0, 0, 0, 1)))      # local x to z, y to x, z to y
BOLT_R, BOLT_A = .0550, .7200

barrel = [(.2500, -.092), (.2590, -.094), (.2590, -.084), (.246, -.076), (.234, -.040), (.230, .010), (.236, .056), (.246, .074), (.2570, .0840), (.2620, .0850), (.2620, .076), (.2520, .070)]
for name, sx, sy in (('FL', 1, 1), ('FR', 1, -1), ('RL', -1, 1), ('RR', -1, -1)):
    e = 0 if sx > 0 else 1
    axle = empty('Axle ' + name, (sx * AXLE_X, sy * TRACK_Y[e], AXLE_Z[e]))
    frame = axis_frame(axle.location, (0, sy, 0), (0, 0, 1))
    mesh_object('Tyre ' + name, treaded(tyre_profile(.3705, .235), 256, frame), 'tyre', axle, sharp=50)
    mesh_object('Wheel ' + name, lathe(barrel, 160, frame, cap=False), 'gloss', axle)
    if name == 'FL':
        ob = load_part('Wheel', None, 40, {'chrome': 'wheel', 'black': 'blade'})
        face, ob.name = ob.data, 'Wheel face FL'
        ob.parent, ob.matrix_parent_inverse = axle, axle.matrix_world.inverted()
    else:
        ob = link(bpy.data.objects.new('Wheel face ' + name, face), axle)
    ob.matrix_world = frame
    mesh_object('Wheel hub ' + name, lathe([(0, .0725), (.026, .0722), (.0305, .0712), (.0320, .0660), (.0320, .050)], 60, frame), 'gloss', axle)
    mesh_object('Wheel badge ' + name, peaks(.040, frame @ Matrix.Translation((0, 0, .0724)) @ TO_Z, .0020), 'silver', axle)
    bolts = []
    for k in range(5):
        t = BOLT_A + 2 * pi * k / 5
        f = frame @ Matrix.Translation((BOLT_R * cos(t), BOLT_R * sin(t), 0))
        bolts.append(lathe([(0, .0670), (.0065, .0660), (.0098, .0620), (.0105, .050), (.0105, .040)], 6, f))
    mesh_object('Wheel bolts ' + name, merged(*bolts), 'silver', axle)
    mesh_object('Brake ' + name, lathe([(0, .012), (.085, .012), (.092, .000), (.160 if not e else .152, .000), (.160 if not e else .152, -.024), (0, -.024)], 72, frame), 'disc', axle)
    cal = frame @ Matrix.Rotation(radians(155 if sx > 0 else 25), 4, 'Z') @ Matrix.Translation((.140, 0, -.010))
    if e:
        mesh_object('Caliper ' + name, rbox((.052, .130, .070), .014, cal, 4), 'grey', axle)

# Grille: four slanted bright slats a side with a thin bright hook beside three of them, fine dark ribs behind, all traced nose on.
grid = np.array(anchors['grille'])           # rows by height, columns by y
ry, rz = grid[0, :, 1], grid[:, 0, 2]


def skin_x(y, z):
    j = np.clip((y - ry[0]) / (ry[1] - ry[0]), 0, len(ry) - 1.001)
    i = np.clip((z - rz[0]) / (rz[1] - rz[0]), 0, len(rz) - 1.001)
    a, b = int(i), int(j)
    u, v = i - a, j - b
    X = grid[:, :, 0]
    return float((X[a, b] * (1 - u) + X[a + 1, b] * u) * (1 - v) + (X[a, b + 1] * (1 - u) + X[a + 1, b + 1] * u) * v)


def dense(points, step=.02):
    """More points along a traced line, laid back on the grille's own skin."""
    out = []
    for a, b in zip(points[:-1], points[1:]):
        n = max(1, int((b - a).length / step))
        out += [a.lerp(b, i / n) for i in range(n)]
    out.append(points[-1])
    return [Vector((skin_x(p.y, p.z), p.y, p.z)) for p in out]


X = Vector((1, 0, 0))
rim2 = [Vector(p[:3]) for p in anchors['grille_rim']]
ring2 = np.array([(p.y, p.z) for p in rim2])


def inside(y, z):
    c, j = False, len(ring2) - 1
    for i in range(len(ring2)):
        (y0, z0), (y1, z1) = ring2[i], ring2[j]
        if (z0 > z) != (z1 > z) and y < (y1 - y0) * (z - z0) / (z1 - z0) + y0:
            c = not c
        j = i
    return c


slats, hooks, ribs, lines = [], [], [], []
for q in anchors['slats']:
    lines.append([(p[1], p[2]) for p in q])


def at_z(line, z):
    a = sorted(line, key=lambda p: p[1])
    if z > a[-1][1]:
        a = a[-2:]
        return a[0][0] + (a[1][0] - a[0][0]) * (z - a[0][1]) / (a[1][1] - a[0][1])
    return float(np.interp(z, [p[1] for p in a], [p[0] for p in a]))


zk = float(np.mean([l[1][1] for l in lines]))                 # where the slats fold
for sy in (1, -1):
    for l in lines:
        top, kink, foot = ([Vector((skin_x(y, min(z, .885)), sy * y, z)) for y, z in l])
        for a, b, w, d0, d1 in ((top, kink, .0170, .004, .003), (kink, foot, .0135, .003, .008)):
            q = [a.lerp(b, t) for t in np.linspace(0, 1, 9)]          # straight, as on the car
            n_ = len(q)
            slats.append(sweep([v - X * (.011 + d0 + (d1 - d0) * i / (n_ - 1)) for i, v in enumerate(q)], [(-.5 * w, -.011), (.5 * w, -.011), (.5 * w, .006), (.18 * w, .011), (-.5 * w, .007)], (1, 0, 0)))
    for q in anchors['hooks']:
        p = [Vector((skin_x(v[1], min(v[2], .885)) - .012, sy * v[1], v[2])) for v in q]
        hooks.append(sweep(p, superellipse(.0027, .0070, 2.6, 10), (1, 0, 0)))
    # Ribs run between the slats down to the fold; the mouth below it has level bars.
    edge = [(.018, .895), (.018, .70)]
    walls = [lines[0]] + lines[1:] + [edge]
    first = [(lines[0][k][0] + .075, lines[0][k][1]) for k in range(3)]
    for a_, b_ in zip([first] + walls[:-1], walls):
        for t in np.linspace(0, 1, 18 if b_ is not edge else 15)[1:-1]:
            pts = []
            for z in np.linspace(zk + .004, .912, 7):
                y = at_z(a_, z) * (1 - t) + at_z(b_, z) * t
                if inside(y, z):
                    pts.append(Vector((skin_x(y, z) - .030, sy * y, z)))
            if len(pts) > 2:
                ribs.append(sweep(pts, superellipse(.0012, .0100, 3, 8), (1, 0, 0)))
mesh_object('Grille slats', merged(*slats), 'slat', sharp=30)
mesh_object('Grille hooks', merged(*hooks), 'slat', sharp=50)
mesh_object('Grille ribs', merged(*ribs), 'tooth', sharp=50)
low = []
for z in np.arange(zk - .004, .690, -.0105):
    ys = [y for y in np.linspace(-.66, .66, 133) if inside(y, z)]
    if len(ys) > 4:
        low.append(sweep([Vector((skin_x(y, z) - .032, y, z)) for y in ys], superellipse(.0022 if abs(z - zk) > .006 else .0032, .012, 3, 8), (1, 0, 0)))
mesh_object('Grille bars', merged(*low), 'tooth', sharp=50)
a = Vector(anchors['camera'][:3])
mesh_object('Front camera', merged(rbox((.030, .044, .034), .010, Matrix.Translation(a - X * .020), 4), lathe([(0, .0040), (.0060, .0032), (.0080, 0), (.0085, -.004)], 24, axis_frame(a - X * .004, X))), 'gloss')
mesh_object('Radiator', rbox((.02, 1.00, .50), .004, Matrix.Translation((2.090, 0, .64))), 'black')
# Lower intake: level bars and upright ties, the radar's cover in the middle.
bars = []
for z in (.398, .420, .442):
    w = .405 + (z - .398) * 1.3
    bars.append(sweep([Vector((skin_x(y, z) - .036, y, z)) for y in np.linspace(-w, w, 61)], superellipse(.0022, .012, 3, 8), (1, 0, 0)))
bars += [rbox((.012, .004, .076), .0015, Matrix.Translation((skin_x(y, .418) - .040, y, .417))) for y in (-.36, -.27, -.18, .18, .27, .36)]
mesh_object('Intake bars', merged(*bars), 'black')
mesh_object('Radar cover', rbox((.012, .150, .076), .004, Matrix.Translation((skin_x(0, .418) - .022, 0, .417))), 'gauge')
# Fine level grooves in the dark band beside the plate.
grooves = []
for sy in (1, -1):
    for z in np.linspace(.480, .572, 7):
        ya, yb = .262, .600 - max(0, .545 - z) * .9
        n_ = 3
        for i in range(n_):
            y0_, y1_ = ya + (yb - ya) * (i + (.03 if z * 1000 % 2 else .06)) / n_, ya + (yb - ya) * (i + .90) / n_
            grooves.append(sweep([Vector((skin_x(y, z) - .0036, sy * y, z)) for y in np.linspace(y0_, y1_, 8)], superellipse(.0014, .0016, 2.4, 8), (1, 0, 0)))
mesh_object('Bumper grooves', merged(*grooves), 'gauge')

# The car's own wide letters, as strokes in a box one unit high (right, up).
LETTERS = {
    'X': [[(0, 0), (1.35, 1)], [(0, 1), (1.35, 0)]],
    'U': [[(0, 1.06), (0, .24), (.24, 0), (1.06, 0), (1.30, .24), (1.30, 1.06)]],
    'V': [[(-.05, 1.05), (.66, 0), (1.37, 1.05)]],
    '7': [[(0, 1), (1.32, 1), (.30, -.05)]],
    'A': [[(0, -.05), (.66, 1), (1.32, -.05)], [(.30, .30), (1.02, .30)]],
    'L': [[(0, 1.06), (0, 0), (1.05, 0)]],
    'O': [[(0, 0), (1.25, 0), (1.25, 1), (0, 1), (0, 0)]],
}


def stroke(points, w, depth, frame):
    p = [Vector((a, b)) for a, b in points]
    closed = (p[0] - p[-1]).length < 1e-6
    p = p[:-1] if closed else p
    n, L, R = len(p), [], []
    for i, v in enumerate(p):
        a = p[i - 1] if i or closed else None
        c = p[(i + 1) % n] if i < n - 1 or closed else None
        t0 = (v - a).normalized() if a is not None else (c - v).normalized()
        t1 = (c - v).normalized() if c is not None else t0
        m = Vector((-t0.y - t1.y, t0.x + t1.x)).normalized()
        k = w / 2 / max(.45, m.dot(Vector((-t0.y, t0.x))))
        L.append(v + m * k)
        R.append(v - m * k)

    def make(bm):
        idx = list(range(n)) + ([0] if closed else [])
        ring = [[bm.verts.new(frame @ Vector((q.x, q.y, h))) for q, h in ((L[i], -.3 * depth), (L[i], depth), (R[i], depth), (R[i], -.3 * depth))] for i in range(n)]
        for i, j in zip(idx[:-1], idx[1:]):
            for k in range(4):
                bm.faces.new((ring[i][k], ring[i][(k + 1) % 4], ring[j][(k + 1) % 4], ring[j][k]))
        if not closed:
            bm.faces.new(ring[0])
            bm.faces.new(ring[-1][::-1])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return make


def wide_word(name, word, height, frame, mat, depth=.0008, gap=.36, weight=.17, wide=1.):
    out, x = [], 0
    for c in word:
        if c == ' ':
            x += .62
            continue
        for q in LETTERS[c]:
            out.append((x, q))
        x += max(a for q in LETTERS[c] for a, _ in q) + gap
    x -= gap
    g_ = frame @ Matrix.Diagonal((height * wide, height, height, 1))
    return mesh_object(name, merged(*[stroke([(a + o_ - x / 2, b_ - .5) for a, b_ in q], weight, depth / height, g_) for o_, q in out]), mat, sharp=20)


# Badges. The name stands in six separate wide capitals across the tailgate.
BOLD = Matrix(((1.55, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)))
HEAVY = False
a = anchors['badge']
f = face_frame(Vector((skin_x(0, .853), 0, .853)) - X * .014, (1, 0, .04))
mesh_object('Badge front', peaks(.150, f, .016), 'bright', sharp=20)
a = anchors['badge_rear']
f = face_frame(Vector((a[0], 0, a[2])), (a[3], 0, a[5]))
mesh_object('Badge rear', peaks(.112, f, .009), 'bright', sharp=20)
for i, (c, p) in enumerate(zip('XUV7XO', anchors['name'])):
    wide_word(f'Badge name {i}', c, .027, axis_frame(Vector(p[:3]), p[3:6]), 'chrome', .0025)
p = anchors['trim_badge']
wide_word('Badge name trim', 'AX7 L', .017, axis_frame(Vector(p[:3]), p[3:6]), 'bright', .0018, .30, .19)

# Lamps: mesh.py cut the lenses out of the body's own skin, so they sit flush.
for s, sy in (('L', 1), ('R', -1)):
    flip = lambda q: (Vector((q[0], sy * q[1], q[2])), Vector((q[3], sy * q[4], q[5])))
    load_part('Headlamp back ' + s, sharp=60, swap={'smoke': 'housing'})
    load_part('Headlamp DRL ' + s, sharp=60, swap={'lampglass': 'drl'})
    load_part('Headlamp indicator ' + s, sharp=60, swap={'lampglass': 'flasher'})
    load_part('Headlamp lens ' + s, sharp=60, swap={'glass': 'lens'})
    load_part('Tail lamp ' + s, sharp=60, swap={'smoke': 'wine', 'lampglass': 'tail_clear'})
    load_part('Tail lamp gate ' + s, sharp=60, swap={'smoke': 'wine', 'lampglass': 'tail_clear'})
    load_part('Reflector ' + s, sharp=60)
    # Two projectors, each in a dark box with a bright U beneath: dipped beam outside, main beam inside.
    rings = []
    for c in anchors['cells']:
        q = [flip(v) for v in c]
        rings.append(sweep([p for p, _ in q], superellipse(.0046, .0040, 2.6, 10), [n for _, n in q], scale=end_taper([p for p, _ in q], .008, .4)))
    mesh_object('Headlamp cells ' + s, merged(*rings), 'drl', sharp=60)
    for nm, c in (('high', anchors['cell_mid'][0]), ('projector', anchors['cell_mid'][1])):
        p, _ = flip(c)
        f = axis_frame(p, (1, sy * .10, 0))
        square = lambda r, k_=.30: [(r * copysign(abs(cos(t)) ** k_, cos(t)) * 1.06, r * copysign(abs(sin(t)) ** k_, sin(t))) for t in np.linspace(0, 2 * pi, 48, endpoint=False)]

        def loft(rows, cap=True, f=f):
            def make(bm):
                rings_ = [[bm.verts.new(f @ Vector((a_, b_, h_))) for a_, b_ in square(r_, k_)] for r_, h_, k_ in rows]
                for r0, r1 in zip(rings_[:-1], rings_[1:]):
                    for i in range(48):
                        bm.faces.new((r0[i], r0[(i + 1) % 48], r1[(i + 1) % 48], r1[i]))
                if cap:
                    bm.faces.new(rings_[-1])
                bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            return make
        mesh_object(f'Headlamp {nm} {s}', loft([(.0165, -.012, .34), (.0162, -.002, .34), (.0140, .0030, .40), (.0090, .0060, .55), (.0030, .0070, .9)]), 'eye')
        mesh_object(f'Headlamp shroud {nm} {s}', loft([(.0180, -.014, .30), (.0184, .0020, .30), (.0205, .0045, .30), (.0225, .0030, .30), (.0255, .0070, .28), (.0275, .0060, .28), (.0290, -.010, .28)], False), 'dish')
    # Fog lamps: two square cubes of cut glass in the silver corner.
    cubes, frames = [], []
    for k, c in enumerate(anchors['fogs']):
        p, _ = flip(c)
        f = axis_frame(p - X * .010, (1, sy * .25, 0))

        def cut_glass(bm, f=f, k=k):
            rng, n, g_ = np.random.default_rng(3 + k), 6, {}
            for i in range(n + 1):
                for j in range(n + 1):
                    a_, b_ = 2 * i / n - 1, 2 * j / n - 1
                    r = max(abs(a_), abs(b_))
                    g_[i, j] = bm.verts.new(f @ Vector((.0165 * a_, .0180 * b_, .012 - .006 * r ** 3 + (float(rng.uniform(-.0013, .0013)) if r < .9 else -.004))))
            for i in range(n):
                for j in range(n):
                    q = g_[i, j], g_[i + 1, j], g_[i + 1, j + 1], g_[i, j + 1]
                    for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3])) if (i + j) % 2 else ((q[0], q[1], q[3]), (q[1], q[2], q[3])):
                        bm.faces.new(t)
        cubes.append(cut_glass)
        ring = [f @ Vector((.0195 * copysign(abs(cos(t)) ** .35, cos(t)), .0210 * copysign(abs(sin(t)) ** .35, sin(t)), .002)) for t in np.linspace(0, 2 * pi, 48, endpoint=False)]
        frames.append(sweep(ring, superellipse(.0026, .0080, 3, 10), (1, 0, 0), closed=True))
    mesh_object('Fog lamp ' + s, merged(*cubes), 'flasher', smooth=False)
    mesh_object('Fog lamp ring ' + s, merged(*frames), 'grey')
q = anchors['stop']
mesh_object('High stop lamp', sweep([Vector(p[:3]) + Vector(p[3:6]) * .0005 for p in q], [(-.011, -.004), (.011, -.004), (.010, .0030), (-.010, .0030)], [p[3:6] for p in q]), 'tail', sharp=30)
mesh_object('Parking sensors', merged(*[lathe([(0, .0022), (.0085, .0020), (.0098, .0008), (.0100, -.004)], 28, axis_frame(Vector(p[:3]), p[3:6])) for p in anchors['sensors_front'] + anchors['sensors_rear']]), 'gauge')

# Honeycomb in the rear bumper: raised dark cells.
cells = []
for p in anchors['hex']:
    f = face_frame(Vector(p[:3]) + X * .009, p[3:6])
    cells.append(prism([(.0215 * cos(t) * (1 if abs(cos(t)) > .9 else 1.15), .0068 * copysign(1, sin(t)) if abs(sin(t)) > .1 else 0) for t in np.linspace(0, 2 * pi, 6, endpoint=False)], .004, f, .0015))
mesh_object('Bumper honeycomb', merged(*cells), 'gauge', sharp=20)

# Number plates, black with the car's name, as in the maker's pictures.
z0 = anchors['plate_front'][2]
px = max(skin_x(y, z) for y in (-.24, -.1, 0, .1, .24) for z in (z0 - .05, z0 + .05)) - .002
mesh_object('Plate front rim', rbox((.030, .502, .122), .004, Matrix.Translation((px - .010, 0, z0))), 'gauge')
mesh_object('Plate front', rbox((.004, .490, .110), .0019, Matrix.Translation((px + .0065, 0, z0))), 'gauge')
wide_word('Plate front text', 'XUV 7XO', .0295, axis_frame(Vector((px + .0088, 0, z0 - .001)), (1, 0, 0)), 'marks', weight=.15, wide=1.32)
x, y, z, nx, ny, nz = anchors['plate_rear']
g = face_frame(Vector((x, 0, z)), (nx, 0, nz))
f = axis_frame(Vector((x, 0, z)), (nx, 0, nz))
mesh_object('Plate rear rim', prism([(-.242, -.062), (.242, -.062), (.242, .062), (-.242, .062)], .034, g @ Matrix.Translation((.004, 0, 0)), .003), 'black')
mesh_object('Plate rear', prism([(-.236, -.056), (.236, -.056), (.236, .056), (-.236, .056)], .008, g @ Matrix.Translation((.007, 0, 0)), .002), 'gloss')
wide_word('Plate rear text', 'XUV 7XO', .0295, f @ Matrix.Translation((0, -.001, .0114)), 'marks', weight=.15, wide=1.32)
top_ = g @ Vector((.004, 0, .070))
mesh_object('Gate button', rbox((.016, .110, .020), .006, Matrix.Translation(top_ + Vector((.006, 0, .012))), 4), 'gloss')
for s, sy in (('L', 1), ('R', -1)):
    mesh_object('Plate lamp ' + s, rbox((.012, .034, .008), .003, Matrix.Translation(top_ + Vector((-.006, sy * .110, .002)))), 'lampglass')

# The bright strip under the side glass, cut at the shut lines so each door carries its own piece.
def ribbon(low, up, sy):
    def make(bm):
        rows = []
        for a_, b_ in zip(low, up):
            row = []
            for t, h in ((0, -.005), (0, .0006), (.12, .0020), (.5, .0028), (.88, .0020), (1, .0006), (1, -.005)):
                p = Vector(a_[:3]).lerp(Vector(b_[:3]), t) + Vector(a_[3:6]).lerp(Vector(b_[3:6]), t).normalized() * h
                row.append(bm.verts.new((p.x, sy * p.y, p.z)))
            rows.append(row)
        for r0, r1 in zip(rows[:-1], rows[1:]):
            for k in range(7):
                bm.faces.new((r0[k - 1], r0[k], r1[k], r1[k - 1]))
        bm.faces.new(rows[0])
        bm.faces.new(rows[-1][::-1])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return make


for s, sy in (('L', 1), ('R', -1)):
    for key, holder in (('front', hinges['Door F' + s]), ('rear', hinges['Door R' + s]), ('body', None), ('wing', None)):
        if key in anchors['belt']:
            mesh_object(f'Belt trim {key} {s}', ribbon(*anchors['belt'][key], sy), 'chrome', holder, sharp=40)
mesh_object('Fuel flap line', closed_line(anchors['flap'], 1), 'black')

# Roof rails: a slim bar lying close along the roof, its ends running down into it.
for s, sy in (('L', 1), ('R', -1)):
    q = [Vector((p[0], sy * p[1], p[2])) for p in anchors['rail']]
    n_ = len(q) - 1
    hump = [min(1, i / 4, (n_ - i) / 4) for i in range(n_ + 1)]
    hump = [t * t * (3 - 2 * t) for t in hump]
    path = [v + Vector((0, 0, -.004 + .012 * h)) for v, h in zip(q, hump)]
    mesh_object('Roof rail ' + s, sweep(path, superellipse(.0190, .0130, 3, 20), (0, 0, 1), scale=[(.45 + .55 * h, .45 + .55 * h) for h in hump]), 'gloss')
    mesh_object('Roof rail top ' + s, sweep([v + Vector((0, sy * .010, .0118)) for v in path[2:-2]], superellipse(.0050, .0022, 3, 14), (0, 0, 1), scale=end_taper(path[2:-2], .06, .3)), 'gauge')

# Door mirrors: gloss black shells with an indicator strip, on a foot at the waist.
for s, sy in (('L', 1), ('R', -1)):
    door_ = hinges['Door F' + s]
    x, y, z = anchors['mirror'][:3]
    head = Matrix.Translation((.640, sy * .955, 1.228)) @ Matrix.Rotation(radians(-10 * sy), 4, 'Z')
    foot, top = Vector((.700, sy * (y - .010), z - .006)), Vector((.655, sy * .892, 1.172))
    mesh_object('Mirror foot ' + s, sweep(smooth_path([foot, foot * .5 + top * .5 + Vector((0, 0, -.004)), top], 5), superellipse(.050, .026, 2.8, 20), (0, 0, 1)), 'gloss', door_)

    def mirror_shell(bm, head=head, sy=sy):
        bmesh.ops.create_uvsphere(bm, u_segments=56, v_segments=32, radius=1)
        for v in bm.verts:
            p = v.co
            q_ = [copysign(abs(c) ** .62, c) for c in p]
            u = q_[1] * sy
            v.co = Vector((max(q_[0] * (.098 - .020 * u), -.030), q_[1] * .104, q_[2] * (.077 - .012 * u) - .004 * u))
        bmesh.ops.transform(bm, matrix=head, verts=bm.verts)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh_object('Mirror ' + s, mirror_shell, 'gloss', door_, sharp=50)

    def pane(bm, grow, x0, x1, head=head, sy=sy):
        rows = []
        for x_ in (x0, x1):
            row = []
            for t in np.linspace(0, 2 * pi, 64, endpoint=False):
                c_, s_ = (copysign(abs(v) ** .5, v) for v in (cos(t), sin(t)))
                row.append(bm.verts.new(head @ Vector((x_, sy * (.090 + grow) * c_, (.064 + grow - .009 * c_) * s_ - .004 * c_))))
            rows.append(row)
        for k in range(64):
            bm.faces.new((rows[0][k], rows[0][k - 1], rows[1][k - 1], rows[1][k]))
        bm.faces.new(rows[0])
        bm.faces.new(rows[1][::-1])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh_object('Mirror rim ' + s, lambda bm: pane(bm, .0035, -.0315, -.024), 'black', door_, sharp=40)
    mesh_object('Mirror glass ' + s, lambda bm: pane(bm, 0, -.0325, -.026), 'reflector', door_, sharp=40)
    strip = [head @ Vector((.0985 * (1 - abs(t) ** 2.8 * .44) - .012 * t + .0005, sy * .0990 * t, -.014 - .004 * t)) for t in np.linspace(.30, .985, 14)]
    mesh_object('Mirror indicator ' + s, sweep(strip, superellipse(.0050, .0050, 3, 12), (0, 0, 1), scale=end_taper(strip, .012, .3)), 'clear', door_)

# Windscreen wipers, and the single rear wiper.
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
a = Vector(anchors['antenna'][:3])


def fin(bm):
    rows = []
    for t in np.linspace(0, 1, 9):                 # from the foot to the tip
        x0, x1 = .088 - .082 * t ** 1.2, -.076 - .006 * t
        w = .020 * (1 - t) ** .7 + .0022
        rows.append([bm.verts.new(a + Vector(((x0 + x1) / 2 + (x0 - x1) / 2 * cos(q_), w * copysign(abs(sin(q_)) ** .8, sin(q_)), -.006 + .058 * t))) for q_ in np.linspace(0, 2 * pi, 28, endpoint=False)])
    for r0, r1 in zip(rows[:-1], rows[1:]):
        for i in range(28):
            bm.faces.new((r0[i], r0[(i + 1) % 28], r1[(i + 1) % 28], r1[i]))
    bm.faces.new(rows[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)


mesh_object('Aerial fin', fin, 'paint', sharp=60)

# Exhaust and what shows underneath.
mesh_object('Exhaust', lathe([(.022, 0), (.026, 0), (.026, .14), (.022, .14)], 24, axis_frame(Vector((-2.060, -.30, .330)), (1, 0, .10))), 'silver')
mesh_object('Silencer', rbox((.24, .62, .15), .05, Matrix.Translation((-2.02, -.12, .395)), 5), 'under')
mesh_object('Rear axle beam', rbox((.10, 1.14, .08), .025, Matrix.Translation((-1.375, 0, .355))), 'under')

# Cabin: right-hand drive, three rows, tan and dark leather.
FL = .400
mesh_object('Floor', merged(rbox((1.74, 1.52, .03), .01, Matrix.Translation((-.05, 0, FL))), rbox((.60, 1.16, .03), .01, Matrix.Translation((-1.15, 0, FL)))), 'floor')


def seat(nm, cx, cy, cz, w, lean=20, tall=.62, rest=True):
    """Cushion, bolsters and backrest; cz is the top of the cushion."""
    mesh_object(nm + ' cushion', rbox((.50, w - .10, .13), .05, Matrix.Translation((cx, cy, cz - .065)), 5), 'leather')
    mesh_object(nm + ' bolsters', merged(*[rbox((.47, .085, .12), .042, Matrix.Translation((cx - .01, cy + q_ * (w / 2 - .035), cz - .045)), 5) for q_ in (1, -1)]), 'leather2')
    back = Matrix.Translation((cx - .305, cy, cz + tall / 2 - .02)) @ Matrix.Rotation(radians(-lean), 4, 'Y')
    mesh_object(nm + ' back', rbox((.11, w - .10, tall), .05, back, 5), 'leather')
    mesh_object(nm + ' wings', merged(*[rbox((.15, .080, tall * .84), .036, back @ Matrix.Translation((.020, q_ * (w / 2 - .035), -.03)), 5) for q_ in (1, -1)]), 'leather2')
    top = back @ Vector((-.004, 0, tall / 2))
    if rest:
        mesh_object(nm + ' headrest', rbox((.10, .27, .17), .045, Matrix.Translation(top + Vector((-.028, 0, .125))) @ Matrix.Rotation(radians(-lean * .7), 4, 'Y'), 5), 'leather')
    return top


posts = []
for nm, cy in (('Seat L', .38), ('Seat R', -.38)):
    t = seat(nm, .16, cy, .745, .53)
    posts.append((tuple(t + Vector((0, 0, -.03))), tuple(t + Vector((-.026, 0, .08)))))
    mesh_object(nm + ' base', rbox((.42, .42, .22), .02, Matrix.Translation((.14, cy, .51))), 'floor')
for nm, cy, w in (('Rear bench L', .44, .48), ('Rear bench M', 0, .40), ('Rear bench R', -.44, .48)):
    t = seat(nm, -.70, cy, .765, w, 22, .60)
    posts.append((tuple(t + Vector((0, 0, -.03))), tuple(t + Vector((-.026, 0, .08)))))
mesh_object('Rear bench base', rbox((.44, 1.30, .22), .02, Matrix.Translation((-.72, 0, .53))), 'floor')
for nm, cy in (('Third row L', .28), ('Third row R', -.28)):
    t = seat(nm, -1.42, cy, .815, .50, 20, .50)
    posts.append((tuple(t + Vector((0, 0, -.03))), tuple(t + Vector((-.026, 0, .08)))))
mesh_object('Third row base', rbox((.42, 1.00, .24), .02, Matrix.Translation((-1.44, 0, .56))), 'floor')
lids.boot_floor(globals(), -1.62, -2.12, .56, .690)

# Dashboard: three screens in one long glass, a tan band with the vents, a bridge console.
mesh_object('Dashboard', rbox((.40, 1.46, .25), .07, Matrix.Translation((.860, 0, 1.000)), 5), 'dash')
mesh_object('Dash top', rbox((.46, 1.42, .07), .03, Matrix.Translation((.830, 0, 1.105)), 5), 'leather2')
mesh_object('Dash band', rbox((.030, 1.40, .085), .012, Matrix.Translation((.662, 0, 1.010)), 4), 'leather')
mesh_object('Dash strip', rbox((.012, 1.38, .010), .003, Matrix.Translation((.645, 0, .962))), 'silver')
panel = Matrix.Translation((.700, -.075, 1.160)) @ Matrix.Rotation(radians(9), 4, 'Y')
mesh_object('Screen panel', rbox((.022, .990, .140), .009, panel, 4), 'gloss')
for nm, cy in (('Driver display', -.325), ('Touch screen display', 0), ('Passenger display', .325)):
    mesh_object(nm, rbox((.0016, .300, .118), .0007, panel @ Matrix.Translation((-.0116, cy, 0))), 'glow_screen')
bits = [rbox((.0012, w_, h_), .0004, panel @ Matrix.Translation((-.0128, cy, cz))) for cy, cz, w_, h_ in ((-.415, .020, .060, .030), (-.255, .020, .060, .030), (-.325, -.036, .200, .004), (-.075, .010, .085, .060), (.050, .030, .120, .012), (.050, .005, .120, .012), (.050, -.020, .120, .012), (.260, .010, .110, .070), (.400, .010, .090, .070))]
mesh_object('Screen marks', merged(*bits), 'marks')
vents = []
for cy, w_ in ((.60, .15), (.10, .13), (-.10, .13), (-.60, .15)):
    vents += [rbox((.010, w_, .005), .002, Matrix.Translation((.642, cy, .990 + k * .013))) for k in range(4)]
mesh_object('Vents', merged(*vents), 'black')
mesh_object('Climate panel', rbox((.016, .250, .040), .008, Matrix.Translation((.640, 0, .925)) @ Matrix.Rotation(radians(-10), 4, 'Y'), 4), 'gloss')
mesh_object('Centre console', merged(rbox((.74, .23, .26), .04, Matrix.Translation((.30, .0, .550)), 5), rbox((.30, .23, .46), .05, Matrix.Translation((.730, .0, .700)), 5)), 'dash')
mesh_object('Console lid', rbox((.30, .21, .05), .02, Matrix.Translation((.06, .0, .700)), 5), 'leather')
mesh_object('Console top', rbox((.34, .19, .010), .004, Matrix.Translation((.43, .0, .684))), 'gloss')
mesh_object('Gear selector', merged(rbox((.060, .036, .050), .014, Matrix.Translation((.46, -.035, .715)) @ Matrix.Rotation(radians(-14), 4, 'Y'), 5), lathe([(.030, 0), (.028, .006), (0, .007)], 28, Matrix.Translation((.46, -.035, .688)))), 'bakelite')
mesh_object('Drive knob', lathe([(.026, 0), (.026, .016), (.023, .020), (0, .020)], 40, Matrix.Translation((.36, .035, .688))), 'silver')
steer = axis_frame(Vector((.520, -.38, 1.035)), (-cos(radians(25)), 0, sin(radians(25))))
R_ = .185


def wheel_point(t, flat=.82):
    return steer @ Vector((R_ * cos(t), min(max(R_ * sin(t), -R_ * flat), R_ * .93), 0))


loop = [wheel_point(t) for t in np.linspace(0, 2 * pi, 72, endpoint=False)]
mesh_object('Steering wheel', sweep(loop, superellipse(.0150, .0165, 2.2, 18), steer.to_3x3() @ Vector((0, 0, 1)), closed=True), 'bakelite')
mesh_object('Steering hub', rbox((.150, .110, .044), .020, steer @ Matrix.Translation((0, 0, .004)), 5), 'dash')
mesh_object('Steering badge', peaks(.052, steer @ Matrix.Translation((0, 0, .0262)) @ TO_Z, .0025), 'silver')
for i, ang in enumerate((0, pi)):
    mesh_object(f'Steering spoke {i}', rbox((.115, .052, .016), .007, steer @ Matrix.Rotation(ang, 4, 'Z') @ Matrix.Translation((.115, 0, .004))), 'dash')
    mesh_object(f'Steering spoke pad {i}', rbox((.070, .032, .004), .0018, steer @ Matrix.Rotation(ang, 4, 'Z') @ Matrix.Translation((.108, 0, .0125))), 'gloss')
mesh_object('Steering column', lathe([(.030, 0), (.030, .26), (0, .26)], 24, axis_frame(steer @ Vector((0, 0, -.03)), (1, 0, -.45))), 'dash')
cabin.fit(globals(), steer, .415, .760, 1.050, .92, .62, -.305, clutch=False, mirror=(.405, 0, 1.500), bulkhead=True, posts=posts)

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
        mesh_object(nm + s, sweep([Vector((a[0], sy * a[1], a[2])) for a in seals[key]], superellipse(.0115, .0026, 3, 12), ups, closed=True), 'tyre', sharp=60)

bpy.context.view_layer.update()
lids.ride(tailgate, 'Rear window seal*', 'Tail lamp gate*', 'Badge rear', 'Badge name*', 'High stop lamp', 'Gate button', 'Plate rear*', 'Plate lamp*', 'Rear wiper*')
lids.engine(globals(), bonnet, 1.10, 2.02, .37, .46, 'transverse', (.40, .62, .42), 'case', drum=False)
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
bpy.ops.wm.save_as_mainfile(filepath=str(out / 'xuv7xo.blend'))
bpy.ops.export_scene.gltf(filepath=str(out / 'xuv7xo.glb'), export_format='GLB', export_apply=True,
                          export_yup=True, export_cameras=False, export_lights=False)
print('saved', out)
