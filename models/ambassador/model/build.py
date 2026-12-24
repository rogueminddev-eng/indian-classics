"""Assemble the Ambassador in BlenderCLI.

blender model/build.py PARTS_DIR OUT_DIR [decimate_ratio]

Loads the polygonised panels from mesh.py, adds the turned and boxed trim
(wheels, lamps, grille, mirrors, handles, wipers, cabin), sets the hinge and
axle pivots, checks door and wheel clearance with bl_shape.sweep, then saves
ambassador.blend and exports ambassador.glb.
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

AXLE_X, AXLE_Z, TRACK_Y = 1.232, .322, .68
AXLE_OFFSET = .10  # wheels sit forward in the body; matches field.AXLE_OFFSET
_XD, _XA = anchors['xmap']
BUMPER_X, BUMPER_Z = {1: 1.98, -1: -2.22}, {1: .485, -1: .462}  # matches field.BUMPER


def ax(xd):
    """Actual x of a design-space x (field.actual_x): the nose is squeezed, the tail stretched."""
    return float(np.interp(xd, _XD, _XA))

for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob)
scene = bpy.context.scene
scene.unit_settings.system = 'METRIC'
car = bpy.data.collections.new('Ambassador')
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
    'paint': material('Ambassador paint', (.80, .79, .74), .0, .22, .85),
    'trim': material('Cream trim', (.22, .2, .18), 0, .6),
    'seal': material('Window rubber', (.018, .018, .02), 0, .55),
    'chrome': material('Chrome', (.93, .93, .95), 1, .06),
    'black': material('Satin black', (.012, .012, .014), .2, .45),
    'glass': material('Glass', (.62, .70, .69), 0, .02, 0, .3, 1),
    'under': material('Underbody', (.02, .02, .022), 0, .8),
    'tyre': material('Tyre rubber', (.009, .009, .01), 0, .7),
    'wheel': material('Wheel silver', (.30, .31, .32), .45, .42),
    'lens': material('Headlamp glass', (.92, .94, .96), 0, .03, 0, .35, 1),
    'reflector': material('Reflector', (.95, .95, .95), 1, .12),
    'tail': material('Tail lamp', (.5, .012, .008), 0, .12, 0, 1, 0, .25),
    'amber': material('Indicator', (.92, .34, .01), 0, .14, 0, 1, 0, .2),
    'clear': material('Reversing lens', (.88, .87, .84), 0, .12, 0, 1, 0, .05),
    'ink': material('Plate lettering', (.02, .02, .025), 0, .5),
    'rib': material('Overrider rib', (.05, .05, .052), 0, .5),
    'seat': material('Seat vinyl', (.11, .06, .045), 0, .45),
    'floor': material('Floor rubber', (.055, .052, .048), 0, .85),
    'bakelite': material('Bakelite', (.03, .028, .025), .1, .3),
    'dial': material('Dial face', (.88, .86, .80), 0, .4),
    'plate': material('Number plate', (.86, .86, .83), 0, .35),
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
    rx, rz = cen[:, 0] - ax, cen[:, 2] - .36
    d = np.hypot(rx, rz) + 1e-9
    inward = -(n[:, 0] * rx + n[:, 2] * rz) / d
    wheelhouse = (d < .43) & ((np.abs(cen[:, 1]) < .7) | (inward > .45))
    under = (fm == 0) & (n[:, 2] < -.55) & (cen[:, 2] < .52)   # true underbody only, not ledges under the lamps
    slots = [M[k] for k in IDS] + [M['under']]
    fm = np.where(under, 6, fm)
    used = sorted(set(fm.tolist()))
    for s in used:
        mesh.materials.append(slots[s])
    remap = np.zeros(7, int)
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


# Panels from the field.
body = load_part('Body')
load_part('Glass', sharp=60)
x, y, z = anchors['bonnet_hinge'][:3]
bonnet = lids.hang(globals(), 'Bonnet', (x, 0, z + .002), -50, ['Bonnet'])
x, y, z = anchors['boot_hinge'][:3]
boot = lids.hang(globals(), 'Boot', (x, 0, z + .002), 60, ['Boot'])
# Bumper bars: one heavy chrome blade swept along the plan line that mesh.py traced
# from the field (bowed across the end, round the corners, back along the sides),
# with a slightly bulging face and rounded ends.
for sx, key, nm in ((1, 'bumper_front', 'F'), (-1, 'bumper_rear', 'R')):
    path = [(x, y, BUMPER_Z[sx]) for x, y in anchors[key]]
    sect = [(sx * a, b) for a, b in superellipse(.034, .058, 3.2, 32, bulge=.007)]
    mesh_object('Bumper ' + nm, sweep(path, sect, (0, 0, 1), scale=end_taper(path, .04)), 'chrome', sharp=70)

hinges = {}
for name, key in (('Door FL', 'hinge_front'), ('Door FR', 'hinge_front'), ('Door RL', 'hinge_rear'), ('Door RR', 'hinge_rear')):
    x, y, z = anchors[key]
    side = 1 if name.endswith('L') else -1
    hinge = empty(name + ' hinge', (x - .004, side * (y + .014), z))
    hinges[name] = hinge
    load_part(name, hinge)
    load_part(name + ' glass', hinge, sharp=60)
    hx, hy, hz = anchors['handle_front' if 'F' in name[5] else 'handle_rear']
    hx = hx + (.07 if name[5] == 'F' else .075)
    mesh_object(name + ' handle', rbox((.135, .022, .026), .009, Matrix.Translation((hx, side * (hy + .008), hz))), 'chrome', hinge)

# Wheels: tyre, steel wheel and the familiar domed hub cap.
tyre = [(.205, -.07), (.24, -.083), (.29, -.081), (.312, -.072), (.321, -.06), (.322, -.045), (.322, -.03), (.317, -.025),
        (.317, -.018), (.322, -.013), (.322, 0), (.322, .013), (.317, .018), (.317, .025), (.322, .03), (.322, .045),
        (.321, .06), (.312, .072), (.29, .081), (.24, .083), (.205, .07)]


def treaded(profile, segments=240, frame=Matrix(), blocks=40, depth=.0045):
    """Lathe the tyre, cutting chevron grooves across the tread."""
    def build(bm):
        rings = []
        for r, a in profile:
            ring = []
            for i in range(segments):
                t = 2 * pi * i / segments
                rr = r
                if r > .3205 and abs(a) < .062:
                    g = sin(blocks * t + 26 * abs(a) + (1.3 if a > 0 else 0))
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
# Painted pressed-steel wheel: rim lip, a stepped dish and a small chrome cap.
wheel = [(.198, .074), (.196, .064), (.185, .058), (.172, .056), (.165, .046), (.15, .036), (.118, .038),
         (.108, .052), (.095, .056), (.0, .056)]
cap = [(.088, .058), (.084, .07), (.07, .079), (.045, .085), (.02, .087), (0, .0875)]
for name, sx, sy in (('FL', 1, 1), ('FR', 1, -1), ('RL', -1, 1), ('RR', -1, -1)):
    axle = empty('Axle ' + name, (sx * AXLE_X + AXLE_OFFSET, sy * TRACK_Y, AXLE_Z))
    frame = axis_frame(axle.location, (0, sy, 0), (1, 0, 0))
    mesh_object('Tyre ' + name, treaded(tyre, 240, frame), 'tyre', axle, sharp=50)
    mesh_object('Wheel ' + name, lathe(wheel, 64, frame), 'wheel', axle)
    mesh_object('Hub cap ' + name, lathe(cap, 64, frame), 'chrome', axle)

# Headlamps: deep chrome buckets standing proud of the wing nacelles, as on the real car.
LAMP_FACE = ax(1.975 + .05)  # flat face of the nacelle round the lamp
for sy in (1, -1):
    s = 'L' if sy > 0 else 'R'
    f = axis_frame(Vector((LAMP_FACE - .042, sy * .59, .82)), (1, 0, 0))
    mesh_object('Headlamp bezel ' + s, lathe([(.098, -.02), (.112, -.02), (.114, .0), (.115, .03), (.119, .041), (.124, .05),
                                               (.122, .058), (.112, .062), (.1, .058), (.092, .052)], 72, f), 'chrome')
    mesh_object('Headlamp reflector ' + s, lathe([(.094, .05), (.07, .02), (.035, -.004), (.012, -.012), (0, -.013)], 48, f), 'reflector')
    mesh_object('Headlamp lens ' + s, lathe([(.094, .05), (.09, .06), (.075, .07), (.05, .077), (.025, .08), (0, .081)], 64, f), 'lens')
    x, y, z = anchors['indicator']
    f = axis_frame(Vector((x - .002, sy * y, z)), (1, 0, 0))
    mesh_object('Indicator ' + s, rbox((.03, .098, .036), .01, Matrix.Translation((x + .008, sy * y, z - .019))), 'amber')
    mesh_object('Sidelamp ' + s, rbox((.03, .098, .036), .01, Matrix.Translation((x + .008, sy * y, z + .019))), 'clear')
    mesh_object('Indicator bezel ' + s, rbox((.022, .118, .094), .016, Matrix.Translation((x - .001, sy * y, z))), 'chrome')
    # Tail lamps: one tall pill on the rear face of each wing tip, amber over a
    # clear reversing band over red, in a chrome rim; a chrome strip below.
    x, y, z = anchors['tail_lamp']
    nx, ny, nz = anchors['tail_lamp_n']
    f = face_frame(Vector((x, sy * y, z)), (nx, sy * ny * .4, nz))
    mesh_object('Tail bezel ' + s, prism(stadium(.124, .272), .03, f @ Matrix.Translation((.012, 0, 0)), .005), 'chrome')
    for part, mat, z0, z1 in (('Tail indicator', 'amber', .026, 1), ('Tail reverse', 'clear', -.016, .02), ('Tail lamp', 'tail', -1, -.022)):
        mesh_object(part + ' ' + s, prism(stadium(.104, .252, z0, z1), .026, f @ Matrix.Translation((.03, 0, 0)), .01), mat)
    x, y, z = anchors['tail_strip']
    nx, ny, nz = anchors['tail_strip_n']
    f = face_frame(Vector((x, sy * y, z)), (nx, sy * ny * .4, nz))
    mesh_object('Tail strip ' + s, prism(stadium(.014, .15), .008, f @ Matrix.Translation((.006, 0, 0)), .003), 'chrome')
    # Door mirror on the front door's leading corner; it swings with the door.
    x, y, z = anchors['mirror']
    door = hinges['Door F' + s]
    mesh_object('Mirror arm ' + s, merged(bar((x, sy * (y - .01), z + .01), (x - .01, sy * (y + .06), z + .07), .03, .02, .008)), 'black', door)
    mesh_object('Mirror ' + s, rbox((.05, .13, .085), .03, Matrix.Translation((x - .02, sy * (y + .1), z + .1))), 'black', door)
    mesh_object('Mirror glass ' + s, rbox((.004, .115, .07), .025, Matrix.Translation((x - .047, sy * (y + .1), z + .1))), 'reflector', door)
    # Wiper arm parked along the base of the windscreen.
    ends = [Vector(anchors['wiper'][i]) + Vector((.012, 0, .006)) for i in ((0, 1) if sy > 0 else (2, 3))]
    mid, d = (ends[0] + ends[1]) / 2, ends[1] - ends[0]
    arm = Matrix.Translation(mid) @ Matrix.Rotation(-d.to_2d().angle_signed(Vector((0, 1))), 4, 'Z') @ Matrix.Rotation(radians(-40), 4, 'Y')
    mesh_object('Wiper ' + s, rbox((.012, d.length, .008), .003, arm), 'black')

# Grille: convex and arched at the top, a deep chrome egg-crate in a heavy
# chrome surround. Drawn in design x like the field.
GRILLE_TOP, GRILLE_ARCH, GRILLE_POW, GRILLE_BASE = .858, .078, 2.6, .555  # matches field.py


def grille_top(y):
    return GRILLE_TOP - GRILLE_ARCH * (abs(y) / .44) ** GRILLE_POW


def grille_face(y, z):
    return 2.062 - .05 * (y / .44) ** 2 - .02 * ((z - .67) / .14) ** 2


def gpt(dx, y, z):
    return (ax(grille_face(y, z) + dx), y, z)


def grille_half(z):
    """Half width of the opening at height z: straight sides under the arched top."""
    edge = GRILLE_TOP - GRILLE_ARCH
    if z >= edge:
        return .44 * max(0, (GRILLE_TOP - z) / GRILLE_ARCH) ** (1 / GRILLE_POW)
    return .43 + .01 * (z - GRILLE_BASE) / (edge - GRILLE_BASE)


# Egg-crate: nine heavy upright bars over six slimmer cross bars set further back,
# each one continuous sweep following the grille's convex face.
DEPTH = (1, 0, 0)
bars = []
for yb in np.linspace(-.36, .36, 9):
    pts = [gpt(-.008, yb, z) for z in np.linspace(GRILLE_BASE + .008, grille_top(yb) - .01, 12)]
    bars.append(sweep(pts, superellipse(.011, .016, 4, 16), DEPTH))
mesh_object('Grille bars', merged(*bars), 'chrome')
rails = []
for zr in np.linspace(.595, .805, 6):
    w = grille_half(zr) - .01
    rails.append(sweep([gpt(-.016, y, zr) for y in np.linspace(-w, w, 40)], superellipse(.004, .013, 4, 12), DEPTH))
mesh_object('Grille rails', merged(*rails), 'chrome')


def grille_rim(step=.008):
    """The surround's outline in (y, z): straight base and sides under the arched
    top, densely sampled and corner-rounded so the chrome sweeps round in one piece."""
    edge = grille_top(.44)
    seg = lambda p, q: [(p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)
                        for t in np.linspace(0, 1, max(2, int(np.hypot(q[0] - p[0], q[1] - p[1]) / step)), endpoint=False)]
    arch = [(y, grille_top(y)) for y in np.linspace(.44, -.44, int(.88 / step) + 1)]
    pts = seg((-.43, GRILLE_BASE), (.43, GRILLE_BASE)) + seg((.43, GRILLE_BASE), (.44, edge)) + arch[:-1] + seg((-.44, edge), (-.43, GRILLE_BASE))
    for _ in range(3):   # Chaikin: round the corners a little
        n = len(pts)
        pts = [q for i in range(n) for q in (
            (.75 * pts[i][0] + .25 * pts[(i + 1) % n][0], .75 * pts[i][1] + .25 * pts[(i + 1) % n][1]),
            (.25 * pts[i][0] + .75 * pts[(i + 1) % n][0], .25 * pts[i][1] + .75 * pts[(i + 1) % n][1]))]
    return pts


mesh_object('Grille surround', sweep([gpt(.006, y, z) for y, z in grille_rim()], superellipse(.018, .015, 3.4, 24), DEPTH,
                                     closed=True), 'chrome', sharp=70)

# Chrome mouldings along the bottom of the doors, as on the real car's sills.
for key, door in (('sill_front', 'Door F'), ('sill_rear', 'Door R')):
    g = anchors[key]
    for sy, nm in ((1, 'L'), (-1, 'R')):
        pts = [Vector((p[0], sy * p[1], p[2])) + Vector((0, sy * p[4], p[5])) * .004 for p in g]
        ups = [Vector((0, sy * p[4], p[5])) for p in g]
        pts, ups = smooth_path(pts, 3), smooth_path(ups, 3)
        mesh_object(f'Sill moulding {door[-1]}{nm}', sweep(pts, superellipse(.008, .004, 3, 16), ups, scale=end_taper(pts, .012)),
                    'chrome', hinges[door + nm], sharp=70)

# Rain gutters: a small body-coloured drip rail where the cabin side turns into
# the roof, over both doors on each side.
g = anchors['gutter']
for sy, nm in ((1, 'L'), (-1, 'R')):
    pts = smooth_path([Vector((p[0], sy * p[1], p[2])) + Vector((0, sy * p[4], p[5])) * .0075 for p in g], 3)
    ups = smooth_path([Vector((0, sy * p[4], p[5])) for p in g], 3)
    mesh_object('Rain gutter ' + nm, sweep(pts, superellipse(.006, .0045, 3, 16), ups, scale=end_taper(pts, .02)), 'paint', sharp=70)

# Chrome spear along the bonnet's spine, as on the later cars.
# A raised blade, broad at its rear end and drawn to a point at the front.
spear = smooth_path([Vector(p) + Vector((0, 0, .003)) for p in anchors['spear']], 4)
dome = [(.015 * cos(t), .009 * sin(t) ** .7) for t in np.linspace(0, pi, 15)] + [(-.015, -.002), (.015, -.002)]
taper = [(1 - .85 * (i / (len(spear) - 1)) ** 1.3, 1 - .5 * i / (len(spear) - 1)) for i in range(len(spear))]
mesh_object('Bonnet spear', sweep(spear, dome, (0, 0, 1), scale=taper), 'chrome', sharp=70)

# Black rubber overriders on both bumpers, with ribbed faces.
for sx, nm in ((1, 'front'), (-1, 'rear')):
    face = sx * (abs(BUMPER_X[sx]) + .034)
    for oy in (.34, -.34):
        tag = f'Overrider {nm} {"L" if oy > 0 else "R"}'
        cx = face + sx * (.03 - .042)
        mesh_object(tag, rbox((.084, .095, .175), .03, Matrix.Translation((cx, oy, BUMPER_Z[sx]))), 'rubber')
        mesh_object(tag + ' ribs', merged(*[rbox((.008, .012, .12), .003, Matrix.Translation((cx + sx * .042, oy + dy, BUMPER_Z[sx])))
                                            for dy in (-.03, -.01, .01, .03)]), 'rib')

# Number plates with lettering: below the front bar and high on the boot lid.
fz = BUMPER_Z[1] - .058 - .066
f = axis_frame(Vector((BUMPER_X[1] - .006, 0, fz)), (1, 0, 0))
mesh_object('Plate front', rbox((.006, .5, .12), .006, Matrix.Translation((BUMPER_X[1] - .006, 0, fz))), 'plate')
mesh_object('Plate front rim', rbox((.004, .515, .135), .007, Matrix.Translation((BUMPER_X[1] - .009, 0, fz))), 'black')
text_object('Plate front text', 'WBK 1957', .075, f @ Matrix.Translation((0, -.004, .0045)), 'ink')
x, y, z = anchors['plate_rear']
nx, ny, nz = anchors['plate_rear_n']
f = axis_frame(Vector((x, 0, z)), (nx, 0, nz))
g = face_frame(Vector((x, 0, z)), (nx, 0, nz))
mesh_object('Plate rear rim', prism([(-.178, -.1), (.178, -.1), (.178, .1), (-.178, .1)], .012, g @ Matrix.Translation((.006, 0, 0)), .006), 'black')
mesh_object('Plate rear', prism([(-.17, -.092), (.17, -.092), (.17, .092), (-.17, .092)], .008, g @ Matrix.Translation((.009, 0, 0)), .004), 'plate')
text_object('Plate rear text top', 'WBK', .078, f @ Matrix.Translation((0, .04, .0095)), 'ink')
text_object('Plate rear text bottom', '1957', .078, f @ Matrix.Translation((0, -.042, .0095)), 'ink')
mesh_object('Plate lamp', rbox((.05, .22, .032), .012, g @ Matrix.Translation((.012, 0, .108))), 'chrome')

# Cabin: floor, two bench seats, dashboard and a right-hand-drive wheel.
mesh_object('Floor', rbox((1.95, 1.06, .03), .01, Matrix.Translation((-.22, 0, .345))), 'floor')
for name, cx, w in (('Front bench', .1, 1.06), ('Rear bench', -.64, 1.06)):
    mesh_object(name + ' cushion', rbox((.5, w, .15), .05, Matrix.Translation((cx, 0, .57))), 'seat')
    mesh_object(name + ' base', rbox((.42, w - .06, .2), .02, Matrix.Translation((cx, 0, .42))), 'floor')
    back = Matrix.Translation((cx - .27, 0, .86)) @ Matrix.Rotation(radians(-14), 4, 'Y')
    mesh_object(name + ' back', rbox((.13, w, .5), .05, back), 'seat')
mesh_object('Parcel shelf', rbox((.2, 1.2, .02), .005, Matrix.Translation((-1.1, 0, 1.035))), 'trim')
mesh_object('Dashboard', rbox((.2, 1.16, .15), .04, Matrix.Translation((.70, 0, .985))), 'trim')
mesh_object('Dash top', rbox((.22, 1.16, .03), .012, Matrix.Translation((.705, 0, 1.065))), 'black')
dial = axis_frame(Vector((.597, -.36, .995)), (-1, 0, 0))
steer = axis_frame(Vector((.45, -.36, 1.0)), (-cos(radians(32)), 0, sin(radians(32))))
rim = []
for k in range(17):
    t = 2 * pi * k / 16
    rim.append((.2 + .012 * cos(t), .012 * sin(t)))
mesh_object('Steering wheel', lathe(rim, 72, steer), 'bakelite')
mesh_object('Steering hub', lathe([(0, .03), (.03, .028), (.04, .0), (.022, -.03)], 32, steer), 'bakelite')
for t in (pi * .5, pi * 1.5):
    sp = steer @ Matrix.Rotation(t, 4, 'Z') @ Matrix.Translation((.11, 0, 0))
    mesh_object(f'Steering spoke {t:.1f}', rbox((.18, .022, .008), .004, sp), 'bakelite')
col_start = steer @ Vector((0, 0, -.03))
mesh_object('Steering column', lathe([(.022, 0), (.022, .3), (0, .3)], 24, axis_frame(col_start, (1, 0, -.62))), 'bakelite')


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


# Instruments: speedometer in front of the driver, a smaller four-in-one gauge towards the middle.
cabin.gauge(globals(), 'Speedometer', axis_frame(Vector((.5985, -.36, .990)), (-1, 0, 0)), .060, 140, 20, unit='km/h')
cabin.gauge(globals(), 'Fuel and temperature gauge', axis_frame(Vector((.5985, -.21, .990)), (-1, 0, 0)), .038, 4, 1, .8, labels=['E', '', '', '', 'F'], sweep=200)
mesh_object('Glovebox lid', rbox((.010, .36, .085), .006, Matrix.Translation((.5990, .32, .985))), 'trim')
mesh_object('Glovebox knob', lathe([(.004, 0), (.004, .010), (.009, .013), (.009, .019), (0, .021)], 20, axis_frame(Vector((.594, .32, 1.010)), (-1, 0, 0))), 'chrome')
mesh_object('Dash switches', merged(*[lathe([(.0075, 0), (.0085, .004), (.0045, .006), (.0045, .013), (.0085, .016), (.0085, .022), (0, .024)], 18, axis_frame(Vector((.6005, y, .957)), (-1, 0, 0))) for y in (-.13, -.095, -.060, -.025)]), 'chrome')
cabin.fit(globals(), steer, .360, .755, .900, 1.06, .58, -.36, column=(.24, .155), mirror=(.455, 0, 1.415))

# Tail pipe on the left, mudflaps behind the rear wheels.
tail_pipe('Exhaust', .27, -1.55, BUMPER_X[-1] - .012)
for sy, s in ((1, 'L'), (-1, 'R')):
    flap = Matrix.Translation((-AXLE_X + AXLE_OFFSET - .385, sy * .665, .255)) @ Matrix.Rotation(radians(5), 4, 'Y')
    mesh_object('Mudflap ' + s, rbox((.006, .20, .26), .002, flap), 'rubber')
    text_object('Mudflap lettering ' + s, 'AMBASSADOR', .022, axis_frame(flap @ Vector((-.0034, 0, -.07)), (-1, 0, -.09)), 'marks', depth=.0004)

# Name on the bonnet's leading edge and on the boot; T-handle under the number plate.
skin_ = cabin.tree('Body', 'Bonnet', 'Boot')


def on_skin(y, z, sign):
    p, n = skin_.ray_cast(Vector((sign * 3, y, z)), Vector((-sign, 0, 0)))[:2]
    return p, n if n.x * sign > 0 else -n


cabin.letters(globals(), 'Bonnet lettering', 'AMBASSADOR', .036, lambda t: on_skin(-.165 + .33 * t, .905, 1), 'chrome', .002, .001)
p, n = on_skin(-.36, .60, -1)
g = face_frame(p, n)
mesh_object('Boot badge', rbox((.004, .150, .034), .0018, g @ Matrix.Translation((.002, 0, 0))), 'black')
text_object('Boot badge lettering', 'AMBASSADOR', .019, axis_frame(p + n * .0042, n), 'chrome', depth=.0006)
p, n = on_skin(0, .592, -1)
g = face_frame(p, n)
mesh_object('Boot handle', merged(lathe([(.020, -.004), (.020, .003), (.013, .007), (.009, .020), (.0085, .030)], 28, axis_frame(p, n)),
                                  sweep([g @ Vector((.030, y, -.004 * (y / .05) ** 2)) for y in np.linspace(-.052, .052, 9)], superellipse(.0085, .0075, 2.4, 16), (0, 0, 1), scale=[(k, k) for k in (.6, .85, 1, 1, 1.05, 1, 1, .85, .6)])), 'chrome')

bpy.context.view_layer.update()

# What is fixed to the bonnet and boot lid opens with them; an engine bay and carpet lie under them.
lids.ride(bonnet, 'Bonnet spear', 'Bonnet lettering*')
lids.ride(boot, 'Plate rear*', 'Plate lamp*', 'Boot badge*', 'Boot handle')
lids.engine(globals(), bonnet, .93, 1.72, .32, .42, kind='inline', size=(.56, .30, .44))
lids.boot_floor(globals(), -1.22, -2.05, .50, .50)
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
bpy.ops.wm.save_as_mainfile(filepath=str(out / 'ambassador.blend'))
bpy.ops.export_scene.gltf(filepath=str(out / 'ambassador.glb'), export_format='GLB', export_apply=True,
                          export_yup=True, export_cameras=False, export_lights=False)
print('saved', out)
