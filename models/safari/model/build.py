"""Assemble the Tata Safari in BlenderCLI.

blender model/build.py PARTS_DIR OUT_DIR [decimate_ratio]

Loads the polygonised panels from mesh.py, adds the turned and boxed trim
(wheels, lamps, grille, bumpers, mirrors, handles, wipers, cabin), sets the hinge and
axle pivots, checks door and wheel clearance with bl_shape.sweep, then saves
safari.blend and exports safari.glb.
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

AXLE_X, AXLE_Z, TRACK_Y = 1.3705, (.362, .362), (.812, .812)   # front, rear
AXLE_OFFSET = 0.
MIRROR = (.560, .940, 1.208)          # middle of the left mirror's head


for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob)
scene = bpy.context.scene
scene.unit_settings.system = 'METRIC'
car = bpy.data.collections.new('Safari')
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
    'paint': material('Safari paint', (.590, .413, .202), .60, .36, 1.),
    'roof': material('Charcoal plastic', (.026, .027, .029), .05, .50),
    'top': material('Safari roof paint', (.009, .010, .012), .2, .20, 1.),
    'trim': material('Cabin trim', (.27, .26, .25), 0, .75),
    'seal': material('Window rubber', (.018, .018, .02), 0, .55),
    'chrome': material('Chrome', (.93, .93, .95), 1, .06),
    'black': material('Satin black', (.012, .012, .014), .2, .45),
    'glass': material('Glass', (.36, .42, .42), 0, .02, 0, .38, 1),
    'smoked': material('Smoked glass', (.012, .015, .017), 0, .03, 0, .72),
    'privacy': material('Dark glass', (.010, .013, .015), 0, .03, 0, .84),
    'under': material('Underbody', (.02, .02, .022), 0, .8),
    'tyre': material('Tyre rubber', (.009, .009, .01), 0, .7),
    'wheel': material('Machined alloy', (.56, .57, .59), .85, .30),
    'lens': material('Headlamp glass', (.93, .95, .97), 0, .03, 0, .10, 1, sheen=.15),
    'lampglass': material('Headlamp', (.24, .25, .27), .6, .34, .2, 1, 0, .02),
    'badge': material('Badge metal', (.72, .66, .55), .7, .3),
    'reflector': material('Reflector', (.95, .95, .95), 1, .22),
    'tail': material('Tail lamp', (.36, .006, .005), 0, .12, 0, 1, 0, .1),
    'amber': material('Indicator', (.85, .20, .004), 0, .14, 0, 1, 0, .1),
    'clear': material('Reversing lens', (.88, .87, .84), 0, .12, 0, 1, 0, .05),
    'ink': material('Plate lettering', (.02, .02, .025), 0, .5),
    'rib': material('Overrider rib', (.11, .11, .115), 0, .5),
    'seat': material('Seat vinyl', (.20, .035, .03), 0, .45),
    'floor': material('Floor rubber', (.055, .052, .048), 0, .85),
    'bakelite': material('Bakelite', (.03, .028, .025), .1, .3),
    'dial': material('Dial face', (.88, .86, .80), 0, .4),
    'plate': material('Number plate', (.92, .92, .90), 0, .35),
    'rubber': material('Bumper plastic', (.05, .05, .053), 0, .55),
    'seat_cloth': material('Seat leather', (.26, .245, .22), 0, .55),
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
    'grey': material('Skid plate grey', (.50, .51, .52), .55, .40),
    'disc': material('Brake disc', (.10, .10, .105), .7, .45),
    'cells': material('Daytime lamp cells', (.90, .92, .94), 0, .18, 0, 1, 0, .25),
    'light_trim': material('Cabin light grey', (.50, .49, .46), 0, .75),
    'brown': material('Cabin brown', (.055, .036, .026), 0, .62),
    'wood': material('Dash wood', (.050, .026, .015), 0, .28, .6),
    'glowline': material('Ambient light', (.90, .42, .05), 0, .4, glow=1.2),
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
    level = d['level'] if 'level' in d.files else None
    folded = d['fold'] if 'fold' in d.files else None
    facemat = d['fm'] if 'fm' in d.files else None
    if name in ('Body', 'Bonnet', 'Tailgate') or name.startswith('Door'):       # crumbs left floating beside a cut are dropped
        same = np.unique(np.round(v / 2e-5).astype(np.int64), axis=0, return_inverse=True)[1].ravel()
        g = same[f]
        tag = np.arange(g.max() + 1)
        while True:
            low = tag[g].min(1)
            new = tag.copy()
            np.minimum.at(new, g.ravel(), np.repeat(low, 3))
            new = new[new]
            if (new == tag).all():
                break
            tag = new
        size = np.bincount(tag[g[:, 0]], minlength=len(tag))
        good = size[tag[g[:, 0]]] > 900
        print('CRUMBS', name, int((~good).sum()))
        f = f[good]
        facemat = facemat[good] if facemat is not None else None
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
        fm = facemat.astype(int)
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
    wheelhouse = (d < .46) & ((np.abs(cen[:, 1]) < .88) | (inward > .45))
    under = ((fm == 0) | (fm == 6)) & (n[:, 2] < -.86) & (cen[:, 2] < np.where(np.abs(cen[:, 0]) > 1.0, .34, .29))   # true underbody only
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
    if ratio < 1 and len(f) > 20000 and not name.endswith('lass'):
        # Material borders and trim bands keep full resolution so edges stay clean.
        lo_c, hi_c = np.full(len(v), 99), np.full(len(v), -1)
        np.minimum.at(lo_c, f.ravel(), np.repeat(fm, 3))
        np.maximum.at(hi_c, f.ravel(), np.repeat(fm, 3))
        protect = lo_c != hi_c
        protect |= (m == 2) | (m == 3)
        # A wide band beside the paint's edges, and the crease along the doors, where thinned triangles would show.
        paint = np.zeros(len(v), bool)
        paint[f[fm == 0].ravel()] = True
        other = np.zeros(len(v), bool)
        other[f[(fm == 6) | (fm == 12) | (fm == 14)].ravel()] = True
        wide = paint & other
        for _ in range(3):
            wide[f[wide[f].any(1)].ravel()] = True
        wide |= (np.abs(v[:, 1]) > .80) & (v[:, 0] > -.95) & (v[:, 0] < .92) & (np.abs(v[:, 2] - np.interp(v[:, 0], [-1.0, -.70, -.20, .30, .70, .95], [.704, .698, .686, .672, .661, .655]) + .007) < .024) & (hi_c == 0)
        wide |= (np.abs(v[:, 1]) > .60) & (v[:, 0] > 1.68) & (v[:, 0] < 2.0) & (v[:, 2] > .84) & (v[:, 2] < 1.02) & (hi_c == 0)
        protect |= wide
        if folded is not None:
            protect |= folded
        # So do creases: shut lines, arch lips and lamp cut-outs fold if decimated.
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        owner = np.tile(np.arange(len(f)), 3)
        order = np.lexsort((e[:, 1], e[:, 0]))
        e, owner = e[order], owner[order]
        pair = np.flatnonzero((e[1:] == e[:-1]).all(1))
        crease = (n[owner[pair]] * n[owner[pair + 1]]).sum(1) < (.60 if name == 'Wheel' else .82)
        protect[e[pair[crease]].ravel()] = True
        # The hidden inner skin needs none of that.
        hidden = (lo_c >= 1) & (hi_c <= 2)
        protect[hidden] = False
        murk = np.ones(len(v), bool)              # nor do borders between linings, rubber, wheel housings and floor
        murk[f[~np.isin(fm, (1, 2, 4, 11))].ravel()] = False
        if name == 'Body':
            protect[murk & (np.abs(v[:, 0]) < 1.95)] = False
        if name == 'Body':
            protect[(lo_c == hi_c) & np.isin(lo_c, (4, 11)) & (np.abs(v[:, 0]) < 1.95)] = False      # wheel housings and floor
        # And a narrow band beside them, so tilted edge normals never spread over long triangles.
        for _ in range(1):
            grow = protect[f].any(1)
            protect[f[grow].ravel()] = True
        # Each kind of surface is thinned by itself: hidden lining hard, painted skin gently, so highlights stay calm.
        free = ~protect
        lining = free & (lo_c == 1) & (hi_c == 1)
        dark = free & (lo_c == hi_c) & np.isin(lo_c, (4, 11))
        walls = free & ~lining & ~dark & murk
        skin_ = free & ~lining & ~dark & ~walls
        if name == 'Wheel':
            dark[:], skin_[:] = False, free
        panel = name.startswith(('Door', 'Bonnet', 'Tailgate'))
        jobs = []
        for key, sel, keep in (('lining', lining, .012), ('dark', dark, .020), ('walls', walls, .12), ('skin', skin_, .10 if name == 'Wheel' else ratio * (6.5 if panel else 4.8))):
            n_free = int(sel[f].all(1).sum())
            if n_free > 500:
                ob.vertex_groups.new(name=key).add(np.flatnonzero(sel).tolist(), 1.0, 'REPLACE')
                jobs.append((key, n_free, keep))
        print('PART', name, 'faces', len(f), 'kept', len(f) - sum(j[1] for j in jobs), jobs)
        bpy.context.view_layer.objects.active = ob
        for key, n_free, keep in jobs:
            mod = ob.modifiers.new('Decimate', 'DECIMATE')
            mod.ratio = max(0., 1 - n_free * (1 - keep) / len(ob.data.polygons))
            mod.vertex_group = key
            mod.vertex_group_factor = 1.0
            mod.use_symmetry = bool(abs(cen[:, 1].mean()) < .1)
            mod.symmetry_axis = 'Y'
            with bpy.context.temp_override(object=ob, active_object=ob):
                bpy.ops.object.modifier_apply(modifier=mod.name)
        for g in list(ob.vertex_groups):
            ob.vertex_groups.remove(g)
        print('  now', len(ob.data.polygons))
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    sharpen(bm, sharp)
    bm.to_mesh(ob.data)
    bm.free()
    if field_n is not None:
        field_normals(ob.data, v, field_n, level=level)
    return ob


def field_normals(me, v, n, k=4, agree=.8, level=None):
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
    # Where the nearest ones all agree, the surface is plain there, however the thinned triangle lies.
    mean = cand.mean(1)
    face = np.where(np.linalg.norm(mean, axis=1) > .985, .1, agree)
    w = (np.einsum('ckj,cj->ck', cand, own) > face[:, None]) / (dist[loops] + 2e-4)
    out = np.einsum('ck,ckj->cj', w, cand)
    ln = np.linalg.norm(out, axis=1, keepdims=True)
    out = np.where(ln > 1e-6, out / np.maximum(ln, 1e-9), own)
    if level is not None:   # on the plain skin its own exact normal, whatever groove or step lies beside it
        first = near[loops, 0]
        skin_ = level[first] & (np.einsum('cj,cj->c', n[first], own) > .3)
        out[skin_] = n[first[skin_]]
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
bonnet = lids.hang(globals(), 'Bonnet', (1.050, 0, 1.205), -40, ['Bonnet'])
tailgate = lids.hang(globals(), 'Tailgate', (-1.840, 0, 1.765), 72, ['Tailgate', 'Tailgate glass'])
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
    grip = [f @ Vector((q, v, .002)) for v, q in ((-.131, .001), (-.115, .010), (-.082, .020), (0, .025), (.082, .020), (.115, .010), (.131, .001))]
    grip = smooth_path(grip, 5)
    mesh_object(name + ' handle', merged(sweep(grip, superellipse(.0070, .0130, 2.6, 18), (0, 0, 1), scale=end_taper(grip, .035, .35)),
                                         rbox((.014, .024, .019), .005, f @ Matrix.Translation((.001, .117, .002))),
                                         rbox((.014, .024, .019), .005, f @ Matrix.Translation((.001, -.117, .002)))), 'paint', hinge, sharp=60)


# Wheels: 245/55 R19 on dark alloys; mesh.py cut the face from its traced outlines.
def tyre_profile(R, W):
    r0 = .2465
    h = R - r0
    half = [(0, .82), (.08, .92), (.30, 1.0), (.55, .99), (.78, .94), (.92, .86), (.985, .72), (1.0, .44), (1.0, 0)]
    left = [(r0 + h * a, -W / 2 * b) for a, b in half]
    return left + [(r, -w) for r, w in left[-2::-1]]


def treaded(profile, segments=256, frame=Matrix(), blocks=72, depth=.0065):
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


barrel = [(.2450, -.088), (.2540, -.090), (.2540, -.082), (.2430, -.076), (.232, -.040), (.229, .020), (.234, .068), (.241, .082), (.2465, .0870), (.2540, .0885), (.2540, .080), (.2465, .078)]
for name, sx, sy in (('FL', 1, 1), ('FR', 1, -1), ('RL', -1, 1), ('RR', -1, -1)):
    e = 0 if sx > 0 else 1
    axle = empty('Axle ' + name, (sx * AXLE_X, sy * TRACK_Y[e], AXLE_Z[e]))
    frame = axis_frame(axle.location, (0, sy, 0), (0, 0, 1))
    mesh_object('Tyre ' + name, treaded(tyre_profile(.3700, .245), 288, frame), 'tyre', axle, sharp=50)
    mesh_object('Wheel rim ' + name, lathe(barrel, 96, frame, cap=False), 'gloss', axle)
    mesh_object('Wheel lip ' + name, lathe([(.2440, .0800), (.2480, .0880), (.2535, .0905), (.2552, .0890), (.2560, .0830)], 96, frame, cap=False), 'gloss', axle)
    if name == 'FL':
        ob = load_part('Wheel', None, 40, {'chrome': 'wheel', 'black': 'gloss'})
        face, ob.name = ob.data, 'Wheel face FL'
        ob.parent, ob.matrix_parent_inverse = axle, axle.matrix_world.inverted()
    else:
        ob = link(bpy.data.objects.new('Wheel face ' + name, face), axle)
    ob.matrix_world = frame
    mesh_object('Wheel hub ' + name, lathe([(0, .0850), (.0270, .0848), (.0295, .0836), (.0302, .0770), (.0302, .060)], 60, frame), 'gloss', axle)
    mesh_object('Wheel badge ' + name, tata(.040, frame @ Matrix.Translation((0, 0, .0846)) @ TO_Z, .0020), 'silver', axle)
    bolts = []
    for k in range(5):
        f = frame @ Matrix.Rotation(radians(90 + 72 * k), 4, 'Z') @ Matrix.Translation((.0572, 0, 0))
        bolts.append(lathe([(0, .0800), (.0060, .0785), (.0095, .0735), (.0105, .064), (.0105, .040)], 6, f))
    mesh_object('Wheel bolts ' + name, merged(*bolts), 'silver', axle)
    disc = [(0, .024), (.080, .024), (.085, .010), (.165, .010), (.165, -.016), (0, -.016)]
    mesh_object('Brake ' + name, lathe(disc, 72, frame), 'disc', axle)

# Positions on the skin of the nose, for the grille dashes and the ribs.
grid = np.array(anchors['nose'])           # rows by height, columns by y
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
marks = json.loads((Path(__file__).resolve().parent / 'marks.json').read_text())


def dash(poly, sy, sink, depth=.010):
    """A bright dash of the grille: a traced outline (y, z) that follows the nose, sunk a little below its skin."""
    def build(bm):
        q = [(sy * a, b_) for a, b_ in poly]
        front = [bm.verts.new((skin_x(a, b_) - sink, a, b_)) for a, b_ in q]
        back = [bm.verts.new((v.co.x - depth, v.co.y, v.co.z)) for v in front]
        bm.faces.new(front)
        bm.faces.new(back[::-1])
        for i in range(len(q)):
            j = (i + 1) % len(q)
            bm.faces.new((front[j], front[i], back[i], back[j]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        ring = [e_ for e_ in bm.edges if all(v in front for v in e_.verts)]
        bmesh.ops.bevel(bm, geom=ring, offset=.0010, segments=1, profile=.5, affect='EDGES', clamp_overlap=True)
        bmesh.ops.triangulate(bm, faces=[f_ for f_ in bm.faces if len(f_.verts) > 4])
    return build


for nm, key, sink in (('Grille dashes', 'upper', .0085), ('Lower grille dashes', 'lower', .0075)):
    mesh_object(nm, merged(*[dash(q, sy, sink) for q in marks[key] for sy in ((1, -1) if min(p[0] for p in q) > .001 else (1,))]), 'silver' if key == 'upper' else 'roof', sharp=50)
# Thin black slats run behind the dashes.
slats = []
for z_, half in [(z_, float(np.interp(z_, [.745, .750, .768, .793, .849, .905, .93], [.38, .42, .460, .485, .504, .526, .530]))) for z_ in np.arange(.7520, .915, .0163)] \
        + [(z_, float(np.interp(z_, [.424, .550, .571, .587], [.576, .498, .482, .45]))) for z_ in np.arange(.4400, .580, .0101)]:
    q = [Vector((skin_x(y_, z_) - .0165, y_, z_)) for y_ in np.linspace(-half, half, 41)]
    slats.append(sweep(q, superellipse(.0052, .0016, 3, 8), (0, 0, 1)))
mesh_object('Grille slats', merged(*slats), 'tooth')
mesh_object('Radar panel', dash([(-.073, .483), (.073, .483), (.073, .574), (-.073, .574)], 1, .0050, .014), 'roof')
f = face_frame(Vector((skin_x(0, .806) - .006, 0, .806)), (1, 0, 0))
mesh_object('Front camera', merged(rbox((.016, .040, .026), .005, f), lathe([(0, .0120), (.0060, .0112), (.0078, .008), (.0082, .002)], 24, axis_frame(f.translation, X))), 'gloss')
# Ribs along the lower edge of the front skid plate and the upper edge of the rear one.
rows = np.array(anchors['stern'])
ribs, front_ = [], []
for k in range(-13, 14):
    y_ = k * .036
    if not .125 < abs(y_) < .245:
        front_.append(bar(Vector((skin_x(y_, .377) + .0010, y_, .377)), Vector((skin_x(y_, .356) + .0010, y_, .356)), .016, .010, .003, X))
    if not .125 < abs(y_) < .290:
        i = [int(np.argmin(abs(rows[:, 33, 2] - z_))) for z_ in (.525, .475)]
        j = int(round((y_ + .66) / .02))
        p0, p1 = (Vector((rows[a, j, 0] - .0002, y_, rows[a, j, 2])) for a in i)
        ribs.append(bar(p0, p1, .016, .006, .002, X))
mesh_object('Skid plate ribs', merged(*ribs), 'grey')
mesh_object('Front skid plate ribs', merged(*front_), 'rib')


# SAFARI in the maker's wide capitals: strokes in a unit box, and where each letter stands on plate and tailgate (mm).
GLYPH = {'S': [[(1, 1), (.14, 1), (0, .86), (0, .62), (.14, .5), (.86, .5), (1, .38), (1, .14), (.86, 0), (0, 0)]], 'F': [[(0, 0), (0, 1), (1, 1)], [(.20, .5), (.88, .5)]], 'A': [[(0, 0), (.5, 1), (1, 0)]], 'I': [[(.5, 0), (.5, 1)]],
         'R': [[(0, 0), (0, 1), (.86, 1), (1, .86), (1, .62), (.86, .47), (.34, .47)], [(.56, .44), (.98, 0)]]}
PLATE_ROW = [('S', -208, -152), ('A', -129, -64), ('F', -40, 13), ('A', 33, 98), ('R', 120, 172), ('I', 199, 208)]
GATE_ROW = [('S', -256, -214), ('A', -158, -116), ('F', -60, -22), ('A', 36, 76), ('R', 134, 172), ('I', 234, 244)]


def lettering(row, scale, height, weight, frame, depth):
    """A row of letters in the frame's x (right) and y (up), standing along z; row in millimetres before scaling."""
    out_ = []
    for c, a0_, a1_ in row:
        w0, w1 = a0_ * scale / 1000 + weight / 2, a1_ * scale / 1000 - weight / 2
        if c == 'I':
            w0 = w1 = (w0 + w1) / 2
        for line in GLYPH[c]:
            q = [Vector((w0 + (w1 - w0) * u_, (v_ - .5) * (height - weight), 0)) for u_, v_ in line]
            for p0, p1 in zip(q[:-1], q[1:]):
                d = (p1 - p0).normalized() * weight / 2 * (1 if c != 'A' else .6)
                out_.append(bar(frame @ (p0 - d), frame @ (p1 + d), weight, depth, 0, frame.to_3x3() @ Vector((0, 0, 1))))
    return merged(*out_)


# Badges.
a = anchors['badge']
f = face_frame(Vector(a[:3]) - Vector(a[3:6]) * .006, a[3:6])
mesh_object('Badge front pad', prism(oval(.061, .041, n=56), .016, f @ Matrix.Translation((.004, 0, 0)), .003), 'gloss')
mesh_object('Badge front', tata(.126, f @ Matrix.Translation((.004, 0, 0)), .008), 'chrome')
a = anchors['badge_rear']
f = face_frame(Vector(a[:3]) - Vector(a[3:6]) * .001, a[3:6])
mesh_object('Badge rear pad', prism(oval(.050, .034, n=56), .012, f @ Matrix.Translation((.004, 0, 0)), .003), 'gloss')
mesh_object('Badge rear', tata(.104, f @ Matrix.Translation((.004, 0, 0)), .007), 'chrome')
a = anchors['camera_rear']
f = axis_frame(Vector(a[:3]), Vector(a[3:6]) + Vector((0, 0, -.5)))
mesh_object('Rear camera', merged(lathe([(0, .012), (.0060, .0112), (.0085, .008), (.0090, -.004)], 24, f), rbox((.075, .016, .014), .004, f @ Matrix.Translation((0, .004, -.002)))), 'gauge')
q = anchors['name'][7]
f = axis_frame(Vector(q[:3]), (q[3], 0, q[5]))
mesh_object('Badge name', lettering(GATE_ROW, 1, .0260, .0046, f @ Matrix.Translation((0, 0, .0008)), .0052), 'paint')
for s, sy in (('L', 1), ('R', -1)):
    q = anchors['side_name'][7]
    f = axis_frame(Vector((q[0], sy * q[1], q[2])), (q[3], sy * q[4], q[5]))
    mesh_object('Badge side ' + s, lettering(GATE_ROW, .474, .0125, .0026, f, .0040), 'chrome', hinges['Door F' + s])

# Lamps: mesh.py cut the lenses out of the body's own skin, so they sit flush.
for s, sy in (('L', 1), ('R', -1)):
    for nm, mat in (('Headlamp DRL ', 'drl'), ('Headlamp indicator ', 'cells'), ('Rear bumper lamp ', 'tail_clear')):
        ob = load_part(nm + s, sharp=60)
        ob.data.materials.clear()
        ob.data.materials.append(M[mat])
    load_part('Headlamp lens ' + s, sharp=60, swap={'glass': 'lens'})
    load_part('Tail lamp ' + s, sharp=60, swap={'smoke': 'gloss'})
    load_part('Tail lamp gate ' + s, sharp=60, swap={'smoke': 'gloss'})
    load_part('Reflector ' + s, sharp=60)
    mirror = lambda a, sy=sy: (Vector((a[0], sy * a[1], a[2])), Vector((a[3], sy * a[4], a[5])))
    # Projector: a lens in a bright ring, set back in the dark metal of its housing.
    p, n = mirror(anchors['projector'])
    aim = (1, sy * .12, 0)
    f = axis_frame(p - X * .030, aim)
    mesh_object('Headlamp projector ' + s, lathe([(0, .0110), (.0072, .0100), (.0138, .0068), (.0182, .0022), (.0186, -.012)], 48, f), 'reflector')
    mesh_object('Headlamp shroud ' + s, lathe([(.0190, -.010), (.0195, .0036), (.0212, .0056), (.0226, .0036), (.0230, -.016)], 64, f, cap=False), 'dish')
    g_ = face_frame(p - X * .030, aim)
    mesh_object('Headlamp housing ' + s, prism([(-sy * .0420, -.026), (-sy * .0420, .026), (sy * .0420, .026), (sy * .0420, -.026)][::sy], .006, g_ @ Matrix.Translation((-.010, 0, 0)), .001), 'flasher')
    # Fog lamp: two cells in a dark frame.
    p, n = mirror(anchors['fog_front'])
    f = face_frame(p - X * .012, aim)
    mesh_object('Fog lamp ring ' + s, rbox((.016, .086, .032), .005, f @ Matrix.Translation((-.006, 0, 0)), 4), 'gloss')
    mesh_object('Fog lamp ' + s, merged(*[rbox((.008, .034, .023), .0040, f @ Matrix.Translation((.0015, q_ * .0190, 0)), 3) for q_ in (1, -1)]), 'flasher')
    bar_ = [mirror(a) for a in anchors['lamp_bar']]
    mesh_object('Lamp bar ' + s, sweep([p_ - n_ * .0035 for p_, n_ in bar_], superellipse(.0034, .0046, 3.5, 12), [n_ for _, n_ in bar_]), 'silver')
    # Louvres of the air vent below it.
    louvres = []
    for q0, q1 in anchors['vent_bars']:
        (a, _), (b, _) = mirror(q0), mirror(q1)
        louvres.append(bar(a - X * .012, a.lerp(b, .22) - X * .012, .016, .006, .0015, (.5, 0, 1)))
    mesh_object('Air vent louvres ' + s, merged(*louvres), 'roof')
a = anchors['stop']
low = [Vector(p[:3]) for p in anchors['spoiler']]
mesh_object('High stop lamp', sweep([p + Vector((-.0015, 0, 0)) for p in low], superellipse(.0045, .0150, 4, 16), (0, 0, 1)), 'tail')
eyes = [lathe([(0, .0022), (.0095, .0020), (.0108, .0008), (.0110, -.004)], 28, axis_frame(Vector((p[0], q_ * p[1], p[2])) - Vector((p[3], q_ * p[4], p[5])) * .003, (p[3], q_ * p[4], p[5]))) for p in [anchors['sensor_front']] + anchors['sensors'] for q_ in (1, -1)]
mesh_object('Parking sensors', merged(*eyes), 'black')

# White number plates with the car's name, as in the maker's pictures.
z0 = anchors['plate_front'][2]
px = max(skin_x(y, z) for y in (-.24, -.12, 0, .12, .24) for z in (z0 - .045, z0 + .045)) - .004
mesh_object('Plate front rim', rbox((.030, .470, .090), .004, Matrix.Translation((px - .012, 0, z0))), 'gauge')
mesh_object('Plate front', rbox((.004, .500, .110), .0019, Matrix.Translation((px + .0075, 0, z0))), 'plate')
mesh_object('Plate front text', lettering(PLATE_ROW, 1, .0390, .0085, axis_frame(Vector((px + .0096, 0, z0)), (1, 0, 0)), .0016), 'ink')
x, y, z, nx, ny, nz = anchors['plate_rear']
g = face_frame(Vector((x, 0, z)), (nx, 0, nz))
f = axis_frame(Vector((x, 0, z)), (nx, 0, nz))
mesh_object('Plate rear rim', prism([(-.238, -.042), (.238, -.042), (.238, .042), (-.238, .042)], .020, g @ Matrix.Translation((.007, 0, 0)), .003), 'black')
mesh_object('Plate rear', prism([(-.250, -.050), (.250, -.050), (.250, .050), (-.250, .050)], .008, g @ Matrix.Translation((.010, 0, 0)), .002), 'plate')
mesh_object('Plate rear text', lettering(PLATE_ROW, 1.03, .0390, .0085, f @ Matrix.Translation((0, .006, .0104)), .0016), 'ink')
for s, sy in (('L', 1), ('R', -1)):
    mesh_object('Plate lamp ' + s, rbox((.014, .040, .008), .003, g @ Matrix.Translation((.006, sy * .10, .0615))), 'lampglass')

q = [(Vector(p[:3]), Vector(p[3:6])) for p in anchors['sunroof']]
mesh_object('Sunroof joint', sweep([a for a, _ in q], superellipse(.0022, .0007, 2.2, 8), [b for _, b in q], closed=True), 'black')
# The joints between the wings and the bumpers, as fine dark lines.
for key, nm in (('seam_front', 'Wing joint front'), ('seam_rear', 'Wing joint rear')):
    for sy, s in ((1, ' L'), (-1, ' R')):
        q = [(Vector((p[0], sy * p[1], p[2])), Vector((p[3], sy * p[4], p[5]))) for p in anchors[key]]
        mesh_object(nm + s, sweep([a for a, _ in q], superellipse(.0013, .0006, 2.2, 8), [b for _, b in q]), 'black')
# The fuel flap is on the car's right.
loop = [Vector((p[0], -p[1], p[2])) + Vector((p[3], -p[4], p[5])) * .0001 for p in anchors['flap']]
mesh_object('Fuel flap line', sweep(loop, superellipse(.0013, .0007, 2.2, 8), [Vector((p[3], -p[4], p[5])) for p in anchors['flap']], closed=True), 'black')

# Raised roof rails: a black beam from the windscreen's corner back to the pillar, with a silver strip let into its flank.
# The edges were worked out from pairs of the maker's pictures: (x, y, z) of the beam's upper and lower outer edge.
UP = [(.335, .5895, 1.545), (.30, .5875, 1.567), (.20, .5825, 1.612), (.10, .577, 1.641), (0, .572, 1.664), (-.10, .567, 1.683), (-.25, .559, 1.703), (-.45, .5485, 1.722), (-.575, .542, 1.732), (-.64, .5385, 1.7475),
      (-.70, .5353, 1.754), (-.85, .529, 1.758), (-1.0, .5225, 1.7605), (-1.25, .5115, 1.7612), (-1.45, .503, 1.7588), (-1.61, .496, 1.7550), (-1.665, .490, 1.7390), (-1.712, .474, 1.7110)]
LO = [(.40, .620, 1.515), (.335, .617, 1.540), (.25, .612, 1.577), (.17, .607, 1.602), (0, .593, 1.636), (-.20, .582, 1.6605), (-.40, .570, 1.674), (-.587, .559, 1.681), (-1.54, .511, 1.687), (-1.62, .505, 1.684), (-1.72, .492, 1.690)]


def along(table, x):
    t = np.array(sorted(table))
    return [float(np.interp(x, t[:, 0], t[:, k])) for k in (1, 2)]


def loft(rows):
    """A closed skin through sections that share one number of points, with flat ends."""
    def build(bm):
        vs = [[bm.verts.new(p) for p in row] for row in rows]
        n_ = len(vs[0])
        for a_, b_ in zip(vs[:-1], vs[1:]):
            for k in range(n_):
                bm.faces.new((a_[k], a_[(k + 1) % n_], b_[(k + 1) % n_], b_[k]))
        bm.faces.new(vs[0])
        bm.faces.new(vs[-1][::-1])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return build


stations = sorted({round(v_[0], 4) for v_ in UP} | set(np.arange(-1.60, .30, .05).round(4)), reverse=True)
for s, sy in (('L', 1), ('R', -1)):
    rows_ = []
    for x in stations:
        (yu, zu), (yl, zl) = along(UP, x), along(LO, x)
        rows_.append([(x, sy * a_, b_) for a_, b_ in ((yu - .056, zu - .046), (yu - .030, zu - .0050), (yu - .024, zu - .0012), (yu - .0070, zu), (yu - .0015, zu - .0018), (yu, zu - .0055), (yl, zl), (yl - .004, zl - .012), (yl - .030, zl - .035))])
    mesh_object('Roof rail ' + s, loft(rows_), 'black', sharp=28)
    rows_ = []
    for xl, xu, zt in [(-.588, -.592, 1.6845), (-.645, -.700, 1.7200)] + [(a_, a_ - .02 * (1 - k / 14) + .029 * k / 14, 1.720 + .006 * k / 14) for k, a_ in enumerate(np.linspace(-.72, -1.540, 15))]:
        (yu, zu), (yl, zl) = along(UP, xu), along(LO, xu)
        t = (zt - zl) / (zu - zl)
        top_ = Vector((xu, yl + (yu - yl) * t, zt))
        (yu, zu), (yl, zl) = along(UP, xl), along(LO, xl)
        low_ = Vector((xl, yl + (yu - yl) * .02, zl + .0014))
        o_ = Vector((0, .0034, .0008))
        sec = [low_ - o_, low_ + o_, low_.lerp(top_, .86) + o_ * 1.25, top_ + o_ * .4, top_ - o_]
        rows_.append([(p_.x, sy * p_.y, p_.z) for p_ in sec])
    mesh_object('Roof rail strip ' + s, loft(rows_), 'silver', sharp=28)

# Door mirrors: black shells with an indicator strip, on a foot at the waist.
for s, sy in (('L', 1), ('R', -1)):
    door_ = hinges['Door F' + s]
    x, y, z = anchors['mirror'][:3]
    head = Matrix.Translation((MIRROR[0], sy * MIRROR[1], MIRROR[2])) @ Matrix.Rotation(radians(-9 * sy), 4, 'Z')
    foot, top = Vector((x, sy * (y - .006), z - .004)), Vector((x - .004, sy * (MIRROR[1] - .040), MIRROR[2] - .052))
    mesh_object('Mirror foot ' + s, sweep(smooth_path([foot, foot * .5 + top * .5 + Vector((0, 0, -.004)), top], 5), superellipse(.040, .015, 2.6, 20), (0, 0, 1)), 'black', door_)

    def mirror_shell(bm, head=head, sy=sy):
        bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=28, radius=1)
        for v in bm.verts:
            p = v.co
            q_ = [copysign(abs(c) ** .62, c) for c in p]
            u = q_[1] * sy
            v.co = Vector((max(q_[0] * (.106 - .018 * u), -.046), q_[1] * .100, q_[2] * (.074 - .008 * u) + .008 * u))
        bmesh.ops.transform(bm, matrix=head, verts=bm.verts)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh_object('Mirror ' + s, mirror_shell, 'top', door_, sharp=50)

    def pane(bm, grow, x0, x1, head=head, sy=sy):
        rows = []
        for x_ in (x0, x1):
            row = []
            for t in np.linspace(0, 2 * pi, 64, endpoint=False):
                c_, s_ = (copysign(abs(v) ** .50, v) for v in (cos(t), sin(t)))
                row.append(bm.verts.new(head @ Vector((x_, sy * (.088 + grow) * c_, (.062 + grow - .007 * c_) * s_ + .007 * c_))))
            rows.append(row)
        for k in range(64):
            bm.faces.new((rows[0][k], rows[0][k - 1], rows[1][k - 1], rows[1][k]))
        bm.faces.new(rows[0])
        bm.faces.new(rows[1][::-1])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh_object('Mirror rim ' + s, lambda bm: pane(bm, .0035, -.0475, -.040), 'black', door_, sharp=40)
    mesh_object('Mirror glass ' + s, lambda bm: pane(bm, 0, -.0485, -.042), 'reflector', door_, sharp=40)

    def strip_(bm, head=head, sy=sy):          # a clear band that follows the shell across its front and round the end
        rows = []
        for t in np.linspace(.02, .985, 26):
            row = []
            for dz, out_ in ((-.0062, 0), (-.0050, .0016), (.0050, .0016), (.0062, 0)):
                c = Vector(((1 - t * t) ** .5, t, 0))
                q_ = [abs(w) ** .62 for w in c]
                v = q_[1]
                row.append(bm.verts.new(head @ Vector((q_[0] * (.106 - .018 * v) * .985 + .0012 + out_ * c.x, sy * (v * .100 * .985 + .0012 + out_ * c.y), .004 + .012 * v + dz))))
            rows.append(row)
        for r0, r1 in zip(rows[:-1], rows[1:]):
            for k in range(3):
                bm.faces.new((r0[k], r0[k + 1], r1[k + 1], r1[k]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh_object('Mirror indicator ' + s, strip_, 'clear', door_)

# Windscreen wipers, parked towards the car's left. 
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
a = Vector(p0[:3]) + n * .005
bl = anchors['rear_blade']
pts = smooth_path([Vector(p[:3]) + Vector(p[3:6]) * .005 for p in bl], 6)
mid = pts[len(pts) // 2] + n * .008
mesh_object('Rear wiper pivot', lathe([(.024, -.014), (.024, .008), (.018, .018), (0, .020)], 32, axis_frame(a, n)), 'black')
mesh_object('Rear wiper arm', bar(a + n * .008, mid, .026, .012, .005, n), 'black')
mesh_object('Rear wiper blade', sweep(pts, superellipse(.0065, .0085, 3, 12), n, scale=end_taper(pts, .03)), 'tyre')

# Shark-fin aerial.
a = Vector(anchors['antenna'][:3])


def fin(bm):
    rows = []
    for t in np.linspace(0, 1, 9):                 # from the foot to the tip
        x0, x1 = .115 - .085 * min(1, t * 1.15), -.100 - .004 * t        # a sloping front, a level top and an upright back
        w = .027 * (1 - t) ** .6 + .0026
        rows.append([bm.verts.new(a + Vector(((x0 + x1) / 2 + (x0 - x1) / 2 * cos(q_), w * copysign(abs(sin(q_)) ** .8, sin(q_)), -.008 + .060 * t))) for q_ in np.linspace(0, 2 * pi, 28, endpoint=False)])
    for r0, r1 in zip(rows[:-1], rows[1:]):
        for i in range(28):
            bm.faces.new((r0[i], r0[(i + 1) % 28], r1[(i + 1) % 28], r1[i]))
    bm.faces.new(rows[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)


mesh_object('Aerial fin', fin, 'top', sharp=60)

# Exhaust, the rubber deflectors ahead of the wheels and what shows underneath.
mesh_object('Exhaust', lathe([(.024, 0), (.028, 0), (.028, .16), (.024, .16)], 24, axis_frame(Vector((-2.080, -.44, .390)), (1, 0, .06))), 'silver')
mesh_object('Silencer', rbox((.24, .60, .15), .05, Matrix.Translation((-1.92, -.16, .400)), 5), 'under')
mesh_object('Rear axle beam', rbox((.10, 1.10, .08), .025, Matrix.Translation((-AXLE_X, 0, .366))), 'under')
flaps = []
for sy in (1, -1):
    flaps += [rbox((.012, .200, z1_ - .215), .004, Matrix.Translation((x_, sy * .790, (z1_ + .215) / 2)) @ Matrix.Rotation(radians(r_), 4, 'Y')) for x_, z1_, r_ in ((AXLE_X + .435, .37, -4), (-AXLE_X + .455, .36, -4))]
mesh_object('Air deflectors', merged(*flaps), 'tyre')

# Cabin: oyster white seats and doors, a dark brown and wood dashboard with an amber light line, right-hand drive.
FL = .400
mesh_object('Floor', merged(rbox((1.78, 1.40, .03), .01, Matrix.Translation((-.055, 0, FL))), rbox((1.10, 1.10, .03), .01, Matrix.Translation((-1.45, 0, FL + .03)))), 'floor')


def seat(nm, x, y, z, w=.52, wings=True):
    """A front seat whose cushion top lies at z over x."""
    mesh_object(nm + ' cushion', rbox((.52, w - .02, .14), .05, Matrix.Translation((x, y, z)), 5), 'seat_cloth')
    mesh_object(nm + ' base', rbox((.44, w - .06, z - FL - .06), .02, Matrix.Translation((x, y, (z + FL - .05) / 2))), 'dash')
    b_ = Matrix.Translation((x - .305, y, z + .315)) @ Matrix.Rotation(radians(-17), 4, 'Y')
    mesh_object(nm + ' back', rbox((.12, w - .03, .64), .05, b_, 5), 'seat_cloth')
    mesh_object(nm + ' bolsters', merged(*[rbox((.46, .085, .11), .04, Matrix.Translation((x - .01, y + q_ * (w / 2 - .035), z + .045)), 5) for q_ in (1, -1)],
                                         *[rbox((.15, .078, .50), .035, b_ @ Matrix.Translation((.022, q_ * (w / 2 - .035), -.02)), 5) for q_ in (1, -1)]), 'seat_cloth')
    mesh_object(nm + ' headrest', rbox((.095, .27, .18), .042, Matrix.Translation((x - .432, y, z + .715)) @ Matrix.Rotation(radians(-13), 4, 'Y'), 5), 'seat_cloth')
    return [(Vector((x - .390, y, z + .60)), Vector((x - .428, y, z + .72)))]


POSTS = seat('Seat L', .060, .385, .700) + seat('Seat R', .060, -.385, .700)
# Two armchairs in the second row, and the third row over the raised floor behind them.
POSTS += seat('Second seat L', -.700, .390, .720) + seat('Second seat R', -.700, -.390, .720)
mesh_object('Seat arm rests', merged(*[rbox((.30, .055, .050), .022, Matrix.Translation((x_, y_, z_)) @ Matrix.Rotation(radians(-6), 4, 'Y'), 4) for x_, y_, z_ in ((-.800, .100, .930), (-.800, -.100, .930))]), 'seat_cloth')
mesh_object('Rear floor', rbox((1.16, 1.12, .03), .01, Matrix.Translation((-1.640, 0, .545))), 'floor')
mesh_object('Rear floor step', rbox((.03, 1.12, .15), .008, Matrix.Translation((-1.065, 0, .480))), 'floor')
for nm, cy in (('L', .270), ('R', -.270)):
    mesh_object('Third seat cushion ' + nm, rbox((.46, .52, .13), .05, Matrix.Translation((-1.490, cy, .800)) @ Matrix.Rotation(radians(-6), 4, 'Y'), 5), 'seat_cloth')
    mesh_object('Third seat base ' + nm, rbox((.36, .42, .18), .02, Matrix.Translation((-1.500, cy, .650))), 'dash')
    b_ = Matrix.Translation((-1.760, cy, 1.080)) @ Matrix.Rotation(radians(-17), 4, 'Y')
    mesh_object('Third seat back ' + nm, merged(rbox((.11, .52, .58), .045, b_, 5), *[rbox((.13, .080, .44), .035, b_ @ Matrix.Translation((.020, q_ * .215, -.02)), 5) for q_ in (1, -1)]), 'seat_cloth')
    mesh_object('Third headrest ' + nm, rbox((.085, .24, .17), .040, Matrix.Translation((-1.862, cy, 1.430)) @ Matrix.Rotation(radians(-13), 4, 'Y'), 5), 'seat_cloth')
    POSTS.append((Vector((-1.838, cy, 1.340)), Vector((-1.858, cy, 1.420))))
mesh_object('Side trims', merged(*[rbox((.80, .050, .28), .02, Matrix.Translation((-1.640, q_ * .625, 1.030)) @ Matrix.Rotation(radians(q_ * 5), 4, 'X'), 3) for q_ in (1, -1)]), 'brown')
lids.boot_floor(globals(), -1.92, -2.22, .55, .640)

mesh_object('Dashboard', rbox((.38, 1.46, .22), .06, Matrix.Translation((.850, 0, .950)), 5), 'light_trim')
mesh_object('Dash top', rbox((.54, 1.44, .10), .040, Matrix.Translation((.925, 0, 1.085)), 5), 'brown')
mesh_object('Dash wood', rbox((.030, 1.18, .042), .010, Matrix.Translation((.656, .10, 1.052)) @ Matrix.Rotation(radians(-12), 4, 'Y'), 4), 'wood')
mesh_object('Dash band', rbox((.030, 1.36, .062), .010, Matrix.Translation((.655, 0, 1.000)), 3), 'gloss')
line_ = smooth_path([Vector((.640, y_, z_)) for y_, z_ in ((.66, .972), (.40, .966), (.24, .945), (.14, .905), (0, .898), (-.14, .905), (-.24, .945), (-.40, .966), (-.66, .972))], 6)
mesh_object('Ambient line', sweep(line_, superellipse(.0030, .0030, 2, 10), X), 'glowline')
tilt = Matrix.Translation((.628, .055, 1.135)) @ Matrix.Rotation(radians(8), 4, 'Y')
mesh_object('Touch screen', rbox((.022, .312, .182), .008, tilt, 4), 'gloss')
mesh_object('Touch screen display', rbox((.0016, .294, .164), .0007, tilt @ Matrix.Translation((-.0115, 0, 0))), 'screen')
mesh_object('Touch screen picture', rbox((.0010, .110, .080), .0004, tilt @ Matrix.Translation((-.0126, .060, 0))), 'mood')
vents = []
for cy, w_ in ((.600, .15), (.095, .13), (-.050, .13), (-.640, .13)):
    vents += [rbox((.010, w_, .004), .0015, Matrix.Translation((.638, cy, .980 + k * .012))) for k in range(4)]
mesh_object('Vents', merged(*vents), 'silver')
mesh_object('Climate panel', rbox((.018, .300, .075), .012, Matrix.Translation((.643, .015, .935)) @ Matrix.Rotation(radians(-14), 4, 'Y'), 4), 'gloss')
mesh_object('Centre console', merged(rbox((.72, .22, .27), .04, Matrix.Translation((.38, .0, .540)), 5), rbox((.26, .25, .42), .05, Matrix.Translation((.760, .0, .720)), 5)), 'dash')
mesh_object('Arm rest', rbox((.30, .20, .10), .035, Matrix.Translation((.060, .0, .735)), 5), 'seat_cloth')
mesh_object('Console rails', merged(*[rbox((.44, .012, .010), .003, Matrix.Translation((.460, q_ * .108, .680)) @ Matrix.Rotation(radians(-5), 4, 'Y')) for q_ in (1, -1)]), 'silver')
mesh_object('Drive selector', lathe([(.034, 0), (.034, .022), (.030, .026), (0, .026)], 48, Matrix.Translation((.500, .0, .672))), 'silver')
mesh_object('Drive selector dial', lathe([(0, .0268), (.026, .0266), (.027, .0255)], 40, Matrix.Translation((.500, .0, .672))), 'screen')
steer = axis_frame(Vector((.505, -.385, 1.040)), (-cos(radians(24)), 0, sin(radians(24))))
R_ = .185


def wheel_point(t, flat=.84):
    return steer @ Vector((R_ * cos(t), min(max(R_ * sin(t), -R_ * flat), R_ * .92), 0))


loop = [wheel_point(t) for t in np.linspace(0, 2 * pi, 72, endpoint=False)]
mesh_object('Steering wheel', sweep(loop, superellipse(.0150, .0160, 2.2, 18), steer.to_3x3() @ Vector((0, 0, 1)), closed=True), 'light_trim')
# Two spokes and a wide gloss boss with a lit badge; the lower spoke is an open bright-edged loop.
mesh_object('Steering hub', rbox((.150, .100, .040), .018, steer @ Matrix.Translation((0, .000, .012)), 5), 'dash')
mesh_object('Steering boss', rbox((.260, .058, .010), .0045, steer @ Matrix.Translation((0, .014, .0320)), 4), 'gloss')
mesh_object('Steering badge', tata(.050, steer @ Matrix.Translation((0, .014, .0365)) @ TO_Z, .0018), 'marks')
for i, sx in enumerate((1, -1)):
    mesh_object(f'Steering spoke {i}', rbox((.110, .046, .018), .007, steer @ Matrix.Translation((sx * .122, .008, .004)), 4), 'light_trim')
ring = [steer @ Vector((a_, b_, .006)) for a_, b_ in ((-.105, -.070), (.105, -.070), (.080, -.128), (-.080, -.128))]
mesh_object('Steering spoke 2', merged(sweep(smooth_path(ring, 6, True), superellipse(.0050, .0060, 2.4, 12), steer.to_3x3() @ Vector((0, 0, 1)), closed=True),
                                       *[rbox((.022, .040, .010), .004, steer @ Matrix.Translation((q_ * .085, -.056, .004)), 3) for q_ in (1, -1)]), 'silver')
mesh_object('Steering column', lathe([(.030, 0), (.030, .20), (0, .20)], 24, axis_frame(steer @ Vector((0, 0, -.03)), (1, 0, -.45))), 'dash')
# A wide driver's display under a low hood.
pod = Matrix.Translation((.690, -.385, 1.140)) @ Matrix.Rotation(radians(14), 4, 'Y')
mesh_object('Instrument hood', rbox((.15, .370, .020), .009, pod @ Matrix.Translation((.0, 0, .076)), 4), 'brown')
mesh_object('Instrument pod', rbox((.10, .360, .142), .030, pod @ Matrix.Translation((.045, 0, -.002)), 5), 'dash')
to_driver = pod.to_3x3() @ Vector((-1, 0, 0))
mesh_object('Driver display', rbox((.003, .282, .110), .0014, pod @ Matrix.Translation((-.0065, 0, -.002))), 'screen')
for nm, cy, top_, step, unit in (('Tachometer', .088, 5, 1, 'x1000'), ('Speedometer', -.088, 220, 20, 'km/h')):
    cabin.gauge(globals(), nm, axis_frame(pod @ Vector((-.0085, cy, -.004)), to_driver), .047, top_, step, bezel='silver', unit=unit)
cabin.fit(globals(), steer, .415, .840, 1.095, 1.00, .60, -.290, lever=None, mirror=(.398, 0, 1.490), bulkhead=True, posts=POSTS)
mesh_object('Gear selector', merged(rbox((.105, .062, .040), .017, Matrix.Translation((.395, .0, .745)) @ Matrix.Rotation(radians(-10), 4, 'Y'), 5), rbox((.055, .034, .070), .012, Matrix.Translation((.400, .0, .705)), 4)), 'gloss')

# Moulded rubber seals round the windscreen and rear window, covering the cut edges inside and out.
seals = json.loads((parts / 'seals.json').read_text())
for key, nm in (('screen', 'Windscreen seal'), ('backlight', 'Rear window seal')):
    q = seals[key]
    ups = [Vector(a[3:6]) for a in q]
    mesh_object(nm, sweep([Vector(a[:3]) + n * .0004 for a, n in zip(q, ups)], superellipse(1, .0022, 2.6, 14), ups, closed=True, scale=[(a[6], 1) for a in q]), 'seal', sharp=70)
    mesh_object(nm + ' inner', sweep([Vector(a[7:10]) for a in q], superellipse(1, .0050, 2.6, 12), ups, closed=True, scale=[(a[10], 1) for a in q]), 'seal', sharp=70)

bpy.context.view_layer.update()
lids.ride(tailgate, 'Rear window seal*', 'Tail lamp gate*', 'Plate rear*', 'Plate lamp*', 'Rear wiper*', 'Badge rear*', 'Rear camera', 'Badge name', 'High stop lamp')
lids.engine(globals(), bonnet, 1.12, 1.93, .36, .46, 'transverse', (.40, .60, .46), 'case', drum=False)
bpy.context.view_layer.update()
# A dark rubber strip closes each door gap from inside, just behind the panels, as the real seal does.
for key, nm in (('door_front', 'Door seal front'), ('door_rear', 'Door seal rear')):
    for sy, s in ((1, ' L'), (-1, ' R')):
        ups = [Vector((a[3], sy * a[4], a[5])) for a in seals[key]]
        mesh_object(nm + s, sweep([Vector((a[0], sy * a[1], a[2])) for a in seals[key]], superellipse(1, .0026, 3, 12), ups, closed=True, scale=[(a[6], 1) for a in seals[key]]), 'tyre', sharp=60)

# The centre pillar itself, dark, behind that strip.
q = sorted((a for a in seals['door_front'] if a[6] > .030), key=lambda a: a[2])
for sy, s in ((1, ' L'), (-1, ' R')):
    ups = [Vector((a[3], sy * a[4], a[5])) for a in q]
    mesh_object('Centre pillar' + s, sweep([Vector((a[0], sy * a[1], a[2])) - u * .0215 for a, u in zip(q, ups)], superellipse(.040, .0205, 5, 24), ups), 'tyre', sharp=50)
# Smoked glass, darker behind the front doors.
for o in list(car.all_objects):
    if o.type != 'MESH' or 'glass' not in {m.name.lower() for m in o.data.materials if m}:
        continue
    k = [m.name for m in o.data.materials].index('Glass')
    o.data.materials[k] = M['privacy' if o.name.startswith(('Door R', 'Tailgate')) else 'smoked']
    if o.name == 'Glass':
        o.data.materials.append(M['privacy'])
        for p in o.data.polygons:
            if p.center.x < -.2:
                p.material_index = len(o.data.materials) - 1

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
bpy.ops.wm.save_as_mainfile(filepath=str(out / 'safari.blend'))
bpy.ops.export_scene.gltf(filepath=str(out / 'safari.glb'), export_format='GLB', export_apply=True,
                          export_yup=True, export_cameras=False, export_lights=False)
print('saved', out)
