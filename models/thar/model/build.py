"""Assemble the Mahindra Thar in BlenderCLI.

blender model/build.py PARTS_DIR OUT_DIR [decimate_ratio]

Loads the polygonised panels from mesh.py, adds the turned and boxed trim
(wheels, lamps, grille, hinges, mirrors, handles, spare wheel, steps, frame, cabin), sets the hinge and
axle pivots, checks door and wheel clearance with bl_shape.sweep, then saves
thar.blend and exports thar.glb.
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

AXLE_X, AXLE_Z, TRACK_Y = 1.225, (.383, .383), (.790, .790)   # front, rear
AXLE_OFFSET = 0.


for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob)
scene = bpy.context.scene
scene.unit_settings.system = 'METRIC'
car = bpy.data.collections.new('Thar')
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
    'paint': material('Thar paint', (.018, .045, .032), .45, .36, 1.),
    'roof': material('Grained black', (.024, .025, .027), .05, .58),
    'trim': material('Cabin trim', (.045, .045, .048), 0, .65),
    'seal': material('Window rubber', (.018, .018, .02), 0, .55),
    'chrome': material('Chrome', (.93, .93, .95), 1, .06),
    'black': material('Satin black', (.012, .012, .014), .2, .45),
    'glass': material('Glass', (.36, .42, .42), 0, .02, 0, .38, 1),
    'privacy': material('Dark glass', (.012, .016, .018), 0, .03, 0, .80),
    'under': material('Underbody', (.02, .02, .022), 0, .8),
    'tyre': material('Tyre rubber', (.018, .018, .019), 0, .72),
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
    'tooth': material('Grille mesh', (.085, .088, .092), .3, .38),
    'tail_clear': material('Tail lamp clear', (.52, .53, .55), .35, .16, .5),
    'dish': material('Headlamp dish', (.16, .17, .19), .85, .22),
    'wine': material('Tail lamp dark red', (.085, .003, .004), 0, .10, .6),
    'housing': material('Headlamp housing', (.050, .055, .062), .55, .38, sheen=.2),
    'gloss': material('Gloss black', (.008, .008, .009), .1, .16, 1.),
    'flasher': material('Lamp reflector', (.34, .35, .37), .80, .20, .2, 1, 0, .01),
    'fogface': material('Fog lamp reflector', (.66, .68, .71), .35, .32, .2, 1, 0, .01),
    'drl': material('Daytime lamp', (.90, .93, .96), 0, .18, 0, 1, 0, .25),
    'silver': material('Satin silver', (.55, .56, .58), .85, .30),
    'dusk': material('Bumper silver', (.27, .275, .27), .70, .42),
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
    under = (fm == 0) & (n[:, 2] < -.86) & (cen[:, 2] < .66)          # the floor, not the sills' lower lips
    under &= cen[:, 2] < .47
    slots = [M[swap.get(k, k)] for k in IDS] + [M[swap.get(k, k)] for k in ('roof', 'amber', 'lampglass', 'tail', 'smoke', 'under')]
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
        if name == 'Body':                         # nor do the low ribs on the roof survive it
            ay, x_ = np.abs(v[:, 1]), v[:, 0]
            rib = np.min([np.abs(np.abs(ay - r) - .025) for r in (.0, .275, .535)], axis=0) < .0085
            inside = np.min([np.abs(ay - r) for r in (.0, .275, .535)], axis=0) < .0335
            ends = np.min([np.abs(x_ - q) for q in (-1.685, -.715, -.585, .035)], axis=0) < .019
            protect |= (v[:, 2] > 1.75) & (((rib) & (x_ > -1.71) & (x_ < .06)) | (inside & ends))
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
        mod.ratio = min(1, (kept + (len(f) - kept) * ratio * (4 if name.endswith('lass') else 4 if name.startswith(('Door', 'Bonnet', 'Tailgate', 'Boot')) else 1)) / len(f))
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


HEAVY = 0.


def text_object(name, body, size, frame, mat, depth=.0012, parent=None):
    """Raised lettering: a Blender text curve turned into a mesh."""
    cu = bpy.data.curves.new(name, 'FONT')
    cu.body = body
    cu.size = size
    cu.extrude = depth
    cu.align_x, cu.align_y = 'CENTER', 'CENTER'
    cu.space_character = 1.05
    cu.offset = size * HEAVY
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




from math import atan2  # noqa: E402

X, Y, Z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))
T, R = Matrix.Translation, lambda deg, ax: Matrix.Rotation(radians(deg), 4, ax)
A = lambda a, sy=1: (Vector((a[0], sy * a[1], a[2])), Vector((a[3], sy * a[4], a[5])))
SIDES = (('L', 1), ('R', -1))
DARK_AS_GLOSS = {'smoke': 'gloss'}


def slab(points, normal, thick, bevel=.0015):
    """A plate over a closed run of points, standing `thick` proud along the normal."""
    n = Vector(normal).normalized()

    def build(bm):
        top = [bm.verts.new(Vector(p) + n * thick) for p in points]
        low = [bm.verts.new(Vector(p) - n * .004) for p in points]
        bm.faces.new(top)
        bm.faces.new(low[::-1])
        k = len(points)
        for i in range(k):
            bm.faces.new((top[i], top[(i + 1) % k], low[(i + 1) % k], low[i]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        if bevel:
            edge = [e for e in bm.edges if e.verts[0] in top and e.verts[1] in top]
            bmesh.ops.bevel(bm, geom=edge, offset=bevel, segments=2, profile=.5, affect='EDGES', clamp_overlap=True)
    return build


def corners(pts, r, n=6):
    """Round the corners of a flat outline."""
    out = []
    for i in range(len(pts)):
        a, b, c = (Vector(pts[(i + k) % len(pts)]) for k in (-1, 0, 1))
        u, v = (a - b), (c - b)
        q = min(r, u.length * .48, v.length * .48)
        p0, p1 = b + u.normalized() * q, b + v.normalized() * q
        out += [tuple(p0 * (1 - t) ** 2 + b * 2 * t * (1 - t) + p1 * t * t) for t in np.linspace(0, 1, n)]
    return out


def bolt(p, n, r=.007, h=.004, sides=6):
    return lathe([(0, h), (r * .8, h), (r, h * .7), (r, -.004)], sides, axis_frame(Vector(p), n))


# The car's own letters: slab-serif capitals between two rules, each letter a set of strokes in a 1 x 1 cell.
def thar_mark(name, frame, width, mat, depth=.0025, rules=True, parent=None):
    """The word mark THAR, `width` wide, centred on frame (its z is outward, x to the reader's right)."""
    h = width * .285
    cells = {
        'T': [(0, .80, 1, 1), (0, .56, .20, .85), (.80, .56, 1, .85), (.36, .12, .64, .9), (.22, 0, .78, .17)],
        'H': [(0, .83, .46, 1), (.54, .83, 1, 1), (0, 0, .46, .17), (.54, 0, 1, .17), (.10, .1, .36, .9), (.64, .1, .90, .9), (.3, .41, .7, .58)],
        'A': [(0, 0, .40, .17), (.56, 0, 1, .17), (.30, .83, .72, 1), (.28, .27, .72, .42)],
        'R': [(0, .83, .80, 1), (0, 0, .48, .17), (.12, .1, .38, .9), (.3, .44, .80, .60), (.70, .52, .94, .92), (.72, 0, 1.0, .17)],
    }
    bits = []
    w = width * .235
    for i, c in enumerate('THAR'):
        x0 = -width / 2 + i * width * .25 + width * .008
        for a, b_, c_, d_ in cells[c]:
            bits.append(rbox(((c_ - a) * w, (d_ - b_) * h, depth), depth * .2, frame @ T((x0 + (a + c_) / 2 * w, ((b_ + d_) / 2 - .5) * h, depth / 2)), 1))
        for p0, p1 in {'A': [((.20, .10), (.46, .92)), ((.80, .10), (.56, .92))], 'R': [((.55, .5), (.84, .08))]}.get(c, []):
            u, v = (Vector((x0 + p[0] * w, (p[1] - .5) * h, depth / 2)) for p in (p0, p1))
            bits.append(bar(frame @ u, frame @ v, w * .23, depth, depth * .2, frame.to_3x3() @ Z))
    if rules:
        for s in (1, -1):
            bits.append(rbox((width * 1.02, h * .10, depth), depth * .2, frame @ T((0, s * h * .72, depth / 2)), 1))
    return mesh_object(name, merged(*bits), mat, parent, sharp=30)


# Panels from the field.
load_part('Body', swap=DARK_AS_GLOSS)
ob = load_part('Glass', sharp=60)
ob.data.materials.append(M['privacy'])           # the hard top's side windows are darkened
for p in ob.data.polygons:
    if p.center.x < -.62 and ob.data.materials[p.material_index] == M['glass']:
        p.material_index = len(ob.data.materials) - 1
for s, sy in SIDES:
    load_part('Flare front ' + s, sharp=50)
    load_part('Flare rear ' + s, sharp=50)
    load_part('Wing lamp housing ' + s, sharp=35)
load_part('Bumper front', sharp=35, swap={'chrome': 'dusk'})
load_part('Bumper rear', sharp=35, swap={'chrome': 'dusk'})
bonnet = lids.hang(globals(), 'Bonnet', (.606, 0, 1.268), -48, ['Bonnet'])
# The tailgate swings sideways on two outside hinges on the car's right; the rear glass lifts by itself.
tailgate = lids.hang(globals(), 'Tailgate', (-1.945, -.580, .950), 85, ['Tailgate'], upright=True)
hatch = lids.hang(globals(), 'Hatch', (-1.835, 0, 1.752), 78, ['Hatch glass'])
hatch['after'] = 'Tailgate'            # the spare wheel has to swing away first
bpy.data.objects['Hatch glass'].data.materials.clear()
bpy.data.objects['Hatch glass'].data.materials.append(M['privacy'])
bpy.data.objects['Hatch glass'].data.materials.append(M['gloss'])
hinges = {}
for s, sy in SIDES:
    name = 'Door F' + s
    hinge = hinges[name] = empty(name + ' hinge', (.3935, sy * .8420, .870))
    ob = load_part(name, hinge)
    load_part(name + ' glass', hinge, sharp=60)
    # Black pull handle on a plate, with the lock beside it.
    p, n = A(anchors['handle'], sy)
    f = face_frame(p, n)            # local y runs backwards on the left side, forwards on the right
    plate = corners([(0, sy * .100, .032), (0, -sy * .078, .032), (0, -sy * .100, .010), (0, -sy * .098, -.002), (0, -sy * .055, -.010), (0, -sy * .046, -.062), (0, sy * .060, -.062), (0, sy * .072, -.010), (0, sy * .100, -.004)], .012)
    mesh_object(name + ' handle plate', slab([f @ Vector(q) for q in plate], n, .0055, .002), 'black', hinge, sharp=40)
    grip = smooth_path([f @ Vector((x_, -sy * y_, .010)) for y_, x_ in ((-.094, .006), (-.082, .020), (-.045, .029), (.02, .030), (.060, .025), (.076, .014), (.082, .006))], 5)
    mesh_object(name + ' handle', sweep(grip, superellipse(.0065, .0185, 3.4, 20), (0, 0, 1), scale=end_taper(grip, .02, .55)), 'gauge', hinge, sharp=60)
    p, n = A(anchors['lock'], sy)
    mesh_object(name + ' lock', lathe([(0, .0040), (.0095, .0036), (.0112, .002), (.0112, -.004)], 28, axis_frame(p, n)), 'silver', hinge)
    # Outside hinges: a leaf bolted to the door, its knuckle turning on the body's bracket.
    for i, a in enumerate(anchors['hinges']):
        p, n = A(a, sy)
        f = face_frame(p, n)
        leaf = corners([(0, sy * .078, .012), (0, sy * .058, .036), (0, sy * .008, .048), (0, -sy * .010, .048), (0, -sy * .010, -.034), (0, sy * .058, -.034), (0, sy * .078, -.020)], .010)
        # Its foot follows the door's curve.
        mesh_object(f'{name} hinge leaf {i}', merged(slab([f @ Vector(q) for q in leaf], n, .0075, .002), *[bolt(f @ Vector((.0075, -sy * u, v)), n, .0085, .004) for u, v in ((-.050, .004), (-.020, .006))]), 'black', hinge, sharp=35)
        c = Vector((hinge.location.x, hinge.location.y, p.z + .007))
        mesh_object(f'{name} hinge knuckle {i}', lathe([(0, .043), (.0062, .042), (.0078, .039), (.0078, -.039), (.0062, -.042), (0, -.043)], 28, axis_frame(c, Z)), 'black', sharp=50)
        q, m = A(anchors['hinges'][i], sy)
        mesh_object(f'{name} hinge bracket {i}', rbox((.030, .020, .078), .004, T((hinge.location.x + .0185, sy * .8290, p.z + .007))), 'black')


# Wheels: 255/65 R18 on five-armed two-tone alloys; mesh.py cut the face from its traced openings.
def tyre_profile(Rt, W):
    r0 = .2540
    h = Rt - r0
    half = [(0, .80), (.08, .90), (.26, .970), (.48, .985), (.68, .965), (.81, .915), (.905, .82), (.965, .70), (1.0, .55), (1.0, 0)]
    left = [(r0 + h * a, -W / 2 * b) for a, b in half]
    return left + [(r, -w) for r, w in left[-2::-1]]


def tread(Rt, W, frame, seed=4):
    """All-terrain blocks: five staggered rows with notched edges, and lugs that run over the shoulder."""
    rng = np.random.default_rng(seed)
    n = 42
    out_ = []
    for i in range(n):
        for row, (w0, wd, ln, ph, skew) in enumerate(((-.078, .035, .80, .0, 14), (-.041, .037, .82, .45, -18), (0, .036, .80, .15, 20), (.041, .037, .82, .65, -18), (.078, .035, .80, .30, 14))):
            a = 2 * pi * (i + ph) / n
            L_ = 2 * pi * Rt / n * ln
            out_.append(rbox((L_, wd, .012), .0015, frame @ Matrix.Rotation(a, 4, 'Z') @ T((Rt - .0062, 0, w0)) @ R(90, 'Y') @ R(90, 'Z') @ R(90, 'Z') @ R(skew + float(rng.uniform(-3, 3)), 'Z'), 1))
        for sg in (1, -1):
            a = 2 * pi * (i + (.52 if sg > 0 else .02)) / n
            ln = .026 if i % 2 else .034
            out_.append(rbox((ln, 2 * pi * Rt / n * .66, .012), .0015, frame @ Matrix.Rotation(a, 4, 'Z') @ T((Rt - .0185 - ln * .28, 0, sg * (W / 2 - .0235))) @ R(sg * 55, 'Y'), 1))
    return merged(*out_)


def side_text(name, body, size, r, frame, mid, mat, parent, depth=.0016, w=0., spread=1.):
    """Raised letters round the tyre's outer wall, centred on the angle mid."""
    items = []
    k = len(body)
    for i, c in enumerate(body):
        a = mid - (i - (k - 1) / 2) * size * .92 * spread / r
        items.append((c, size, frame @ Matrix.Rotation(a, 4, 'Z') @ T((r, 0, w)) @ R(-90, 'Z')))
    return cabin.glyphs(globals(), name, items, mat, depth, parent)


TO_Z = Matrix(((0, 1, 0, 0), (0, 0, 1, 0), (1, 0, 0, 0), (0, 0, 0, 1)))      # local x to z, y to x, z to y
FACE = .034          # how far the wheel's face stands out from the middle of the tyre
barrel = [(.2505, -.105), (.2590, -.107), (.2590, -.098), (.2480, -.090), (.2370, -.050), (.2340, .000), (.2360, .050), (.2440, .078), (.2530, .088), (.2590, .0880), (.2590, .080), (.2530, .076)]
RT, WT = .3945, .255
faces = {}


def road_wheel(name, axle, frame, spare=False):
    w = .235 if spare else WT
    mesh_object('Tyre ' + name, lathe(tyre_profile(RT - .0065, w), 160, frame, cap=False), 'tyre', axle, sharp=50)
    if 'tread' not in faces:
        faces['tread'] = mesh_object('Tyre tread ' + name, tread(RT, WT, Matrix()), 'tyre', None, sharp=30).data
        ob = bpy.data.objects['Tyre tread ' + name]
        ob.parent, ob.matrix_parent_inverse = axle, axle.matrix_world.inverted()
    else:
        ob = link(bpy.data.objects.new('Tyre tread ' + name, faces['tread']), axle)
    ob.matrix_world = frame @ Matrix.Diagonal((1, 1, w / WT, 1))
    # The wall bulges between the bead and the shoulder: letters sit on its widest part.
    side_text('Tyre lettering ' + name, 'ALL TERRAIN', .032, .3230, frame, pi / 2, 'under', axle, .0022, w / 2 - .0014, .95)
    mesh_object('Wheel rim ' + name, lathe(barrel, 96, frame, cap=False), 'rimgrey', axle)
    rim = frame @ T((0, 0, FACE))
    mesh_object('Wheel lip ' + name, lathe([(.2470, .0480), (.2530, .0550), (.2595, .0575), (.2625, .0540), (.2630, .046)], 96, rim, cap=False), 'rimgrey', axle)
    if 'wheel' not in faces:
        ob = load_part('Wheel', None, 40, {'chrome': 'wheel', 'black': 'rimgrey'})
        faces['wheel'], ob.name = ob.data, 'Wheel face ' + name
        ob.parent, ob.matrix_parent_inverse = axle, axle.matrix_world.inverted()
    else:
        ob = link(bpy.data.objects.new('Wheel face ' + name, faces['wheel']), axle)
    ob.matrix_world = rim
    mesh_object('Wheel hub ' + name, lathe([(0, .0520), (.026, .0515), (.0310, .0490), (.0330, .0430), (.0335, .026)], 60, rim), 'rimgrey', axle)
    wing = [(0, -.020), (.030, .020), (.026, .024), (.004, -.004), (-.004, -.004), (-.026, .024), (-.030, .020)]
    mesh_object('Wheel badge ' + name, prism([(a * .62, b * .62) for a, b in wing], .0018, rim @ T((0, 0, .0533)) @ TO_Z, 0), 'silver', axle)
    nuts = []
    for k in range(5):
        f = rim @ Matrix.Rotation(2 * pi * k / 5 + pi / 2, 4, 'Z') @ T((.0535, 0, 0))
        nuts.append(lathe([(0, .0510), (.0060, .0500), (.0092, .0460), (.0100, .036), (.0100, .024)], 6, f))
    mesh_object('Wheel nuts ' + name, merged(*nuts), 'silver', axle)


M['steelgrey'] = material('Cast metal', (.10, .10, .105), .6, .5)
M['rimgrey'] = material('Wheel dark grey', (.095, .096, .100), .55, .40, .3)
for name, sx, sy in (('FL', 1, 1), ('FR', 1, -1), ('RL', -1, 1), ('RR', -1, -1)):
    e = 0 if sx > 0 else 1
    axle = empty('Axle ' + name, (sx * AXLE_X, sy * TRACK_Y[e], AXLE_Z[e]))
    frame = axis_frame(axle.location, (0, sy, 0), (0, 0, 1))
    road_wheel(name, axle, frame)
    disc = .160 if not e else .150
    mesh_object('Brake ' + name, lathe([(0, .012), (.080, .012), (.086, .002), (disc, .002), (disc, -.018), (0, -.018)], 72, frame), 'disc' if not e else 'under', axle)
# The spare rides on the tailgate.
SPARE_AT = Vector((-1.9675, -.014, 1.102))
frame = axis_frame(SPARE_AT, (-1, 0, 0), (0, 0, 1))
holder = empty('Spare holder', SPARE_AT, tailgate)
road_wheel('spare', holder, frame, True)
mesh_object('Spare carrier', lathe([(0, .030), (.085, .030), (.095, .020), (.095, -.055), (0, -.055)], 48, frame), 'black', holder)

# Grille: a honeycomb behind five upright slots.
grid = np.array(anchors['grille'])           # rows by height, columns by y
ry, rz = grid[0, :, 1], grid[:, 0, 2]


def skin_x(y, z):
    j = np.clip((y - ry[0]) / (ry[1] - ry[0]), 0, len(ry) - 1.001)
    i = np.clip((z - rz[0]) / (rz[1] - rz[0]), 0, len(rz) - 1.001)
    a, b = int(i), int(j)
    u, v = i - a, j - b
    Q = grid[:, :, 0]
    return float((Q[a, b] * (1 - u) + Q[a + 1, b] * u) * (1 - v) + (Q[a, b + 1] * (1 - u) + Q[a + 1, b + 1] * u) * v)


def honeycomb(bm, cell=.0135, wall=.0021, back=.036, deep=.009):
    """Hexagonal openings in a sheet that follows the panel, only behind the slots."""
    pitch = cell + wall
    rows_ = int(.30 / (pitch * .866))
    for r in range(rows_ + 1):
        z = .755 + r * pitch * .866
        for k in range(-26, 27):
            y = (k + (r % 2) / 2) * pitch
            if not any(a - .010 < abs(y) < b + .010 for a, b in ((-1, .058), (.087, .200), (.227, .341))):
                continue
            x = skin_x(max(-.36, min(.36, y)), min(1.05, max(.76, z))) - back
            ring = []
            for rad, dx in ((cell * .5774, 0), (pitch * .5774 * 1.01, 0), (cell * .5774, -deep)):
                ring.append([bm.verts.new((x + dx, y + rad * cos(radians(60 * q + 30)), z + rad * sin(radians(60 * q + 30)))) for q in range(6)])
            for q in range(6):
                p = (q + 1) % 6
                bm.faces.new((ring[0][q], ring[0][p], ring[1][p], ring[1][q])[::-1])
                bm.faces.new((ring[0][p], ring[0][q], ring[2][q], ring[2][p])[::-1])


mesh_object('Grille mesh', honeycomb, 'tooth', smooth=False)
mesh_object('Radiator', rbox((.02, .82, .36), .004, T((1.575, 0, .890))), 'black')
a, b_ = (Vector(p[:3]) for p in anchors['badge_front'])
mid = (a + b_) / 2
f = axis_frame(mid + X * .004, Vector((1, .025, .02)))
mesh_object('Badge front plate', rbox((.236, .056, .016), .008, f @ T((0, 0, .003)), 4), 'dusk')
thar_mark('Badge front', f @ T((0, 0, .0112)), .165, 'plate', .0030, rules=False)
HEAVY = .012
cabin.glyphs(globals(), 'Badge maker', [(c, .030, axis_frame(Vector(p[:3]) + Vector(p[3:6]) * .0004, p[3:6]) @ Matrix(((1.35, .28, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)))) for c, p in zip('mahindra', [anchors['name'][k] for k in (15, 13, 11, 9, 8, 6, 4, 2)])], 'gauge', .0012)
HEAVY = 0.

# Headlamps: a round LED unit in a black bowl, its white ring open towards the grille.
for s, sy in SIDES:
    p = Vector((skin_x(sy * .4845, .976), sy * .4845, .976))
    f = axis_frame(p - X * .004, X)                                # local x points to the car's left, y up
    mesh_object('Headlamp housing ' + s, lathe([(.1045, .001), (.1025, .002), (.1005, -.004), (.0990, -.034), (.0, -.050)], 72, f, cap=False), 'housing', sharp=50)
    arc_ = [p + Vector((-.014, sy * .0890 * cos(t), .0890 * sin(t))) for t in np.linspace(radians(-154), radians(154), 72)]        # open towards the grille
    mesh_object('Headlamp DRL ' + s, sweep(arc_, superellipse(.0092, .0080, 4, 18), X, scale=end_taper(arc_, .004, .5)), 'drl', sharp=50)
    mesh_object('Headlamp bezel ' + s, lathe([(.0715, -.004), (.0700, -.002), (.0670, -.010), (.0560, -.030), (.0540, -.044)], 72, f, cap=False), 'gloss', sharp=60)
    pill = lambda a_, b__, z_, f=f: [f @ Vector((a_ * copysign(abs(cos(t)) ** .62, cos(t)), b__ * copysign(abs(sin(t)) ** .62, sin(t)), z_)) for t in np.linspace(0, 2 * pi, 56, endpoint=False)]
    mesh_object('Headlamp projector ' + s, slab(pill(.0390, .0225, -.026), X, .0060, .003), 'reflector', sharp=50)
    mesh_object('Headlamp cells ' + s, merged(*[rbox((.0010, .042, .0012), .0004, f @ T((q, 0, -.0192)) @ R(90, 'Y'), 1) for q in (-.018, 0, .018)], rbox((.066, .0016, .0010), .0004, f @ T((0, .003, -.0195)), 1)), 'housing')
    mesh_object('Headlamp rim ' + s, sweep(pill(.0435, .0270, -.018), superellipse(.0026, .0050, 3, 10), X, closed=True), 'chrome', sharp=60)
    mesh_object('Headlamp lens ' + s, lathe([(0, .0125), (.035, .0115), (.065, .0085), (.088, .0040), (.0985, .0000), (.1000, -.006)], 72, f, cap=False), 'lens', sharp=60)
    # Corner lamp in the painted wing: a clear bar over two fins, in a black frame.
    p, n = A(anchors['wing_lamp'], sy)
    f = face_frame(p, n)                                          # local y across, z up the slope
    frame_ = [f @ Vector((.004, q[0], q[1])) for q in corners([(-.0655, .036), (.0655, .036), (.0655, -.036), (-.0655, -.036)], .006)]
    mesh_object('Wing lamp frame ' + s, sweep(frame_, superellipse(.0052, .0050, 3, 10), n, closed=True), 'black', sharp=50)
    mesh_object('Wing lamp tray ' + s, merged(rbox((.004, .124, .066), .001, f @ T((-.008, 0, 0)), 1), *[rbox((.012, .118, .0045), .0012, f @ T((-.002, 0, q))) for q in (-.0085, -.0170, -.0255)]), 'gloss')
    mesh_object('Wing lamp ' + s, merged(*[rbox((.0095, .0185, .0215), .0020, f @ T((-.0005, (k - 2) * .0190, .0140)), 2) for k in range(5)]), 'clear', sharp=50)
    # Twin fog lamps, square as ice cubes.
    for k, (yy, nm) in enumerate(((.7750, 'outer'), (.6850, 'inner'))):
        c = Vector((1.6905, sy * yy, .7905))
        f = axis_frame(c, (1, 0, .10))
        mesh_object(f'Fog lamp ring {nm} {s}', sweep([f @ Vector(q) for q in corners([(.0225, .0215, .004), (-.0225, .0215, .004), (-.0225, -.0215, .004), (.0225, -.0215, .004)], .005)], superellipse(.0022, .0100, 3, 10), (1, 0, .1), closed=True), 'gloss')

        def cube(bm, f=f):
            n_, g_ = 6, {}
            for i in range(n_ + 1):
                for j in range(n_ + 1):
                    u, v = 2 * i / n_ - 1, 2 * j / n_ - 1
                    g_[i, j] = bm.verts.new(f @ Vector((.0205 * u, .0195 * v, .0050 + (.0035 if (i + j) % 2 else 0) - .002 * max(abs(u), abs(v)) ** 4)))
            for i in range(n_):
                for j in range(n_):
                    q = g_[i, j], g_[i + 1, j], g_[i + 1, j + 1], g_[i, j + 1]
                    bm.faces.new((q[0], q[1], q[2]))
                    bm.faces.new((q[0], q[2], q[3]))
        mesh_object(f'Fog lamp {nm} {s}', cube, 'fogface', smooth=False)
    # Black apron between the lamp block and the grille panel.
    ap = corners([(.632, .834), (.468, .834), (.420, .812), (.372, .737), (.372, .728), (.632, .728)], .014)
    pts = [Vector((1.668, sy * a_, b__)) for a_, b__ in ap]
    mesh_object('Apron ' + s, slab(pts, (1, 0, .12), .036, .010), 'roof', sharp=40)
    # Bonnet catch: a rubber strap over a post on the wing's inner edge.
    p, n = A(anchors['latch'], sy)
    base = Vector((1.575, sy * .672, 1.060))
    out_n = Vector((.12, sy * .80, .50)).normalized()
    f = face_frame(base, out_n)
    mesh_object('Bonnet catch ' + s, merged(rbox((.028, .040, .046), .008, f @ T((.004, 0, -.004)), 3), rbox((.018, .034, .072), .007, f @ T((.020, 0, .034)) @ R(-8, 'Y'), 3), rbox((.010, .022, .034), .003, f @ T((.030, 0, .046)) @ R(-8, 'Y'), 2)), 'black', sharp=40)
    # Side indicator on top of the flare.
    f = Matrix.Translation((1.2300, sy * .8945, .9985)) @ R(-sy * 24, 'X')
    mesh_object('Side indicator base ' + s, rbox((.126, .034, .026), .006, f @ T((0, 0, -.004)), 3), 'black')
    mesh_object('Side indicator ' + s, rbox((.112, .026, .024), .006, f @ T((0, sy * .002, .003)), 3), 'amber')
    # Overrider pads in bright frames.
    ol = corners([(.350, .682), (.508, .682), (.508, .553), (.478, .511), (.380, .511), (.350, .553)], .016)
    pts = [Vector((1.880, sy * a_, b__)) for a_, b__ in ol]
    mesh_object('Overrider frame ' + s, slab(pts, X, .046, .006), 'dusk', sharp=35)
    ol = corners([(.3605, .674), (.4975, .674), (.4975, .557), (.4700, .5205), (.3880, .5205), (.3605, .557)], .013)
    mesh_object('Overrider pad ' + s, slab([Vector((1.915, sy * a_, b__)) for a_, b__ in ol], X, .021, .008), 'roof', sharp=50)
    mesh_object('Front sensor ' + s, lathe([(0, .0022), (.0085, .0020), (.0098, .0008), (.0100, -.004)], 28, axis_frame(Vector((1.8660, sy * .690, .592)), (1, sy * .16, 0))), 'dusk')
    # Moulded side step with rubber studs, and its brackets.
    st = [(-.748, .392, .8), (-.700, .405, 1), (-.560, .402, 1), (.440, .402, 1), (.510, .418, 1), (.585, .428, 1), (.715, .424, .9)]
    path = smooth_path([(q[0], sy * .826, q[1]) for q in st], 4)
    mesh_object('Side step ' + s, sweep(path, superellipse(.092, .026, 5, 28), (0, 0, 1), scale=end_taper(path, .035, .7)), 'roof', sharp=40)
    mesh_object('Side step tread ' + s, merged(rbox((.96, .100, .006), .002, T((-.06, sy * .848, .4285))), *[rbox((.014, .010, .005), .0015, T((-.53 + i * .0245, sy * (.814 + .0225 * j + .011 * (i % 2)), .4325)), 1) for i in range(39) for j in range(3)]), 'tyre')
    mesh_object('Side step brackets ' + s, merged(*[bar((q, sy * .52, .440), (q, sy * .78, .405), .050, .022, .006) for q in (-.45, .02, .44)]), 'under')
    # Badges on the sides, and the tail lamp.
    (a, n), (b_, _), (c, _) = (A(q, sy) for q in anchors['badge'])
    f = axis_frame((a + b_) / 2, n)
    thar_mark('Badge Thar ' + s, f, .205, 'silver', .0024)
    HEAVY = .02
    WIDE = Matrix(((1.45, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)))
    text_object('Badge OG ' + s, 'OG', .060, axis_frame(c, n) @ WIDE, 'silver', .0024)
    (a, n), (b_, _) = (A(q, sy) for q in anchors['four'])
    f = axis_frame((a + b_) / 2, n)
    HEAVY = .05
    cabin.glyphs(globals(), 'Badge four ' + s, [('4', .098, f @ T((-.056, .004, 0))), ('4', .098, f @ T((.056, .004, 0)))], 'silver', .0024)
    text_object('Badge cross ' + s, 'x', .100, f @ T((0, -.012, .0006)), 'lamp_red', .0026)
    HEAVY = 0.
    # Tail lamp: a red C round two clear cells with an amber bar between them.
    x0 = -1.8985
    f = Matrix(((-1, 0, 0, x0), (0, sy, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)))        # local x to the rear, y outwards from the middle
    P = lambda pts: [f @ Vector((0, a_, b__)) for a_, b__ in pts]
    mesh_object('Tail lamp base ' + s, slab(P(corners([(.6015, 1.1005), (.7745, 1.1005), (.7745, .8715), (.6015, .8715)], .012)), -X, .022, .004), 'gloss', sharp=40)
    loop = [f @ Vector((.026, a_, b__)) for a_, b__ in [(.604, 1.0865)] + corners([(.604, 1.0865), (.7600, 1.0865), (.7600, .8855), (.604, .8855)], .010)[6:18] + [(.604, .8855)]]
    mesh_object('Tail lamp ' + s, merged(sweep(loop, superellipse(.0135, .0085, 3.4, 18), -X), rbox((.090, .0060, .205), .0025, f @ T((-.035, .7755, .986)))), 'tail', sharp=50)
    cells = lambda z0, z1: merged(rbox((.010, .102, z1 - z0), .003, f @ T((.024, .6785, (z0 + z1) / 2)), 2), *[rbox((.004, .0024, z1 - z0 - .008), .0008, f @ T((.0295, .6785 + k * .0082, (z0 + z1) / 2)), 1) for k in (-5, -4, -3, 3, 4, 5)], rbox((.007, .014, z1 - z0 - .004), .002, f @ T((.0285, .6785, (z0 + z1) / 2)), 2))
    mesh_object('Tail lamp upper cell ' + s, cells(1.0085, 1.0650), 'tail_clear', sharp=35)
    mesh_object('Tail lamp lower cell ' + s, cells(.9070, .9640), 'tail_clear', sharp=35)
    mesh_object('Tail lamp indicator ' + s, rbox((.012, .106, .0205), .003, f @ T((.0255, .6785, .9860)), 2), 'amber')
    pts = corners([(.7375, .7305), (.7825, .7305), (.7795, .612), (.7640, .5940), (.7410, .5910)], .004)
    mesh_object('Reflector ' + s, slab([Vector((-1.930, sy * a_, b__)) for a_, b__ in pts], (-1, sy * .10, 0), .0135, .002), 'lamp_red', sharp=40)
    for i, a in enumerate(anchors['gate_hinges'] if sy < 0 else []):
        z = a[2]
        c = Vector((tailgate.location.x, tailgate.location.y, z))
        mesh_object(f'Tailgate hinge leaf {i}', rbox((.012, .050, .082), .004, T((-1.925 if i else -1.914, -.548, z))), 'black', tailgate)
        mesh_object(f'Tailgate hinge link {i}', rbox((.020, .026, .060), .004, T((-1.933, -.566, z))), 'black', tailgate)
        mesh_object(f'Tailgate hinge knuckle {i}', lathe([(0, .042), (.0075, .041), (.0085, .038), (.0085, -.038), (.0075, -.041), (0, -.042)], 24, axis_frame(c, Z)), 'black')
        mesh_object(f'Tailgate hinge bracket {i}', rbox((.028, .014, .030), .003, T((-1.926, -.594, z + .024))), 'black')

# Front plate panel and the plates, which carry the car's name in place of a registration.
mesh_object('Plate front', rbox((.012, .622, .122), .003, T((1.9035, 0, .5985))), 'gauge')
thar_mark('Plate front text', axis_frame(Vector((1.9097, 0, .5985)), X), .168, 'plate', .0016)
mesh_object('Plate rear', rbox((.012, .560, .106), .003, T((-1.9200, 0, .5560))), 'gauge')
thar_mark('Plate rear text', axis_frame(Vector((-1.9262, 0, .5560)), -X), .176, 'plate', .0016)
for s, sy in SIDES:
    mesh_object('Plate lamp ' + s, rbox((.016, .046, .012), .004, T((-1.9260, sy * .150, .6340))), 'lampglass')
    mesh_object('Rear sensor ' + s, lathe([(0, .0022), (.0085, .0020), (.0098, .0008), (.0100, -.004)], 28, axis_frame(Vector((-1.9445, sy * .435, .618)), (-1, 0, 0))), 'dusk')

# Tailgate: handle, lock and badge; stop lamp over the rear glass.
p = Vector((-1.8835, .434, .980))
mesh_object('Tailgate handle bowl', slab([p + Vector((0, a_, b_)) for a_, b_ in corners([(-.022, .114), (.022, .114), (.022, .046), (.056, .036), (.056, -.052), (.022, -.062), (.022, -.108), (-.022, -.108), (-.022, -.062), (-.056, -.052), (-.056, .036), (-.022, .046)], .012)], -X, .010, .003), 'gauge', tailgate, sharp=40)
grip = smooth_path([p + Vector((-q, 0, h)) for h, q in ((-.100, .010), (-.080, .024), (-.03, .034), (.03, .034), (.080, .026), (.104, .010))], 5)
mesh_object('Tailgate handle', sweep(grip, superellipse(.0145, .0070, 3.2, 20), X, scale=end_taper(grip, .02, .6)), 'black', tailgate, sharp=60)
q, n = A(anchors['gate_lock'])
mesh_object('Tailgate lock', lathe([(0, .0045), (.0115, .0040), (.0132, .002), (.0132, -.004)], 28, axis_frame(q, n)), 'silver', tailgate)
(a, n), (b_, _) = (A(q) for q in anchors['og'])
HEAVY = .02
text_object('Badge rear', 'OG', .052, axis_frame((a + b_) / 2, n) @ Matrix(((1.55, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))), 'silver', .0024, tailgate)
HEAVY = 0.
mesh_object('High stop lamp', rbox((.016, .250, .016), .004, T((-1.7700, 0, 1.6420)) @ R(-8, 'Y')), 'tail')
for i, a in enumerate(anchors['hatch_hinge']):
    q, n = A(a)
    f = face_frame(Vector((-1.800, q.y, 1.735)), (-1, 0, .10))
    mesh_object(f'Hatch hinge bracket {i}', rbox((.050, .094, .040), .006, f @ T((-.004, 0, .034)), 3), 'black')
    mesh_object(f'Hatch hinge arm {i}', merged(rbox((.022, .084, .060), .006, f @ T((.020, 0, -.018)), 3), rbox((.012, .076, .060), .005, f @ T((.0135, 0, -.056)), 3)), 'black', hatch)
mesh_object('Hatch studs', merged(*[lathe([(0, .004), (.0075, .003), (.009, -.003)], 20, axis_frame(Vector((-1.8150 - (1.60 - z) * .10, y, z)), (-1, 0, .08))) for y in (.462, -.462) for z in (1.585, 1.548)]), 'black', hatch)

# Lines of the bonnet: two outside hinges, washer nozzles, rubber stops and the cowl's vent.
h = [Vector(a[:3]) for a in anchors['bonnet_hinges']]
hn = [Vector(a[3:6]) for a in anchors['bonnet_hinges']]
for i, k in enumerate((0, 2)):
    c, d = h[k], h[k + 1]
    n = (hn[k] + hn[k + 1]).normalized()
    run = (d - c).normalized()
    across = n.cross(run)
    leaf = corners([c + run * .016 - across * .046, c + run * .062 - across * .046, d - run * .012 - across * .030, d - across * .014, d + across * .016, d - run * .012 + across * .030, c + run * .062 + across * .046, c + run * .016 + across * .046], .010)
    mesh_object(f'Bonnet hinge leaf {i}', merged(slab(leaf, n, .0065, .002), *[bolt(c + run * u + n * .0065, n, .0085, .004) for u in (.066, .108)]), 'black', bonnet, sharp=35)
    mesh_object(f'Bonnet hinge barrel {i}', lathe([(0, .046), (.0085, .045), (.0095, .042), (.0095, -.042), (.0085, -.045), (0, -.046)], 24, axis_frame(Vector((c.x - .002, c.y, c.z + .0075)), Y)), 'black')
    mesh_object(f'Bonnet hinge foot {i}', rbox((.030, .086, .008), .002, T((c.x - .022, c.y, c.z + .0035))), 'black')
mesh_object('Bonnet stops', merged(*[lathe([(0, .016), (.007, .014), (.011, .002), (.011, -.004)], 20, axis_frame(Vector(a[:3]), a[3:6])) for a in anchors['bumpers']]), 'tyre', bonnet)
v = [Vector(a[:3]) for a in anchors['cowl']]
mesh_object('Cowl vent', rbox((.128, .168, .004), .0015, T((v[0] + v[3]) / 2 + Z * .0010) @ R(1, 'Y')), 'paint')
mesh_object('Cowl vent slots', merged(*[rbox((.098, .0125, .0030), .0012, T((v[0].x + .058, -.075 + (k - 2) * .0290, v[0].z + .0026)), 1) for k in range(5)]), 'gauge')

# Wipers, parked across the screen's foot.
for i, (pv, bl) in enumerate(zip(anchors['wiper'], anchors['blade'])):
    n = Vector(pv[0][3:6])
    pts = [Vector(p[:3]) + Vector(p[3:6]) * .011 for p in bl]
    a, b_ = Vector(pv[0][:3]) + n * .018, pts[2] + Vector(bl[2][3:6]) * .012
    mesh_object(f'Wiper pivot {i}', lathe([(.024, -.022), (.022, .0), (.015, .012), (0, .014)], 28, axis_frame(a, n)), 'black')
    knee = a.lerp(b_, .28) + n * .012
    mesh_object(f'Wiper arm {i}', merged(bar(a + n * .006, knee, .018, .010, .003, n), bar(knee, b_, .011, .007, .002, (n + X).normalized())), 'black')
    ups = [Vector(bl[min(4, k // 6)][3:6]) for k in range(25)]
    pts = smooth_path(pts, 6)
    mesh_object(f'Wiper blade {i}', sweep(pts, superellipse(.0055, .0085, 3, 12), ups, scale=end_taper(pts, .02)), 'tyre')
(a, n), (t_, _) = (A(q) for q in anchors['rear_wiper'])
off = Vector((-.006, 0, 0))
a = a + off
mesh_object('Rear wiper pivot', lathe([(.022, -.006), (.022, .010), (.016, .018), (0, .020)], 32, axis_frame(a, n)), 'black')
bl = smooth_path([Vector(p[:3]) + off + Vector(p[3:6]) * .010 for p in anchors['rear_blade']], 6)
mid = bl[len(bl) // 2] + n * .012
mesh_object('Rear wiper arm', bar(a + n * .012, mid, .018, .009, .003, n), 'black')
mesh_object('Rear wiper blade', sweep(bl, superellipse(.0050, .0075, 3, 12), n, scale=end_taper(bl, .03)), 'tyre')

# Door mirrors: square black heads on an arm from the door's front corner.
for s, sy in SIDES:
    door_ = hinges['Door F' + s]
    p, n = A(anchors['mirror'], sy)
    head = T((.196, sy * .8930, 1.3330)) @ R(-sy * 6, 'Z')

    def shell_(bm, head=head, sy=sy):
        """A deep rounded box, flat behind, its outer lower corner cut away."""
        rows = []
        prof = [(-.072, .80), (-.074, .97), (-.060, 1.0), (.010, 1.0), (.045, .955), (.066, .86), (.074, .70)]
        for x_, k in prof:
            row = []
            for t in np.linspace(0, 2 * pi, 72, endpoint=False):
                c_, s_ = (copysign(abs(v) ** .42, v) for v in (cos(t), sin(t)))
                y_, z_ = .0870 * c_, .0980 * s_
                z_ += .012 * max(0, -s_) * (1 if c_ < 0 else 1 - .8 * c_)
                row.append(bm.verts.new(head @ Vector((x_, sy * y_ * k, z_ * k + .004))))
            rows.append(row)
        for r0, r1 in zip(rows[:-1], rows[1:]):
            for k in range(72):
                bm.faces.new((r0[k], r0[k - 1], r1[k - 1], r1[k]))
        bm.faces.new(rows[0])
        bm.faces.new(rows[-1][::-1])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh_object('Mirror ' + s, shell_, 'roof', door_, sharp=40)
    arm = smooth_path([p - n * .010 + Vector((-.004, 0, -.030)), p + n * .022 + Vector((-.012, 0, .004)), Vector((.225, sy * .862, 1.225)), Vector((.205, sy * .872, 1.290))], 6)
    mesh_object('Mirror arm ' + s, sweep(arm, superellipse(.042, .030, 3, 24), Y * sy, scale=[(1.12 - .2 * t, 1 + .15 * t) for t in np.linspace(0, 1, len(arm))]), 'roof', door_, sharp=50)
    mesh_object('Mirror inlay ' + s, rbox((.012, .118, .070), .006, head @ T((.0705, sy * .004, -.018)) @ R(3, 'Y'), 3), 'black', door_)
    f = axis_frame(head @ Vector((.0772, sy * .004, -.018)), head.to_3x3() @ X)
    thar_mark('Mirror lettering ' + s, f, .078, 'gauge', .0016, rules=False, parent=door_)
    pane = [head @ Vector((-.0735, sy * a_, b_)) for a_, b_ in corners([(-.067, .088), (.067, .088), (.067, -.080), (-.067, -.090)], .020)]
    mesh_object('Mirror glass ' + s, slab(pane, head.to_3x3() @ -X, .0024, .0006), 'reflector', door_, sharp=40)

# Aerial on the cowl's left, seals and lines.
a = Vector(anchors['antenna'][:3])
mesh_object('Aerial', merged(lathe([(.012, -.006), (.011, .012), (.0060, .040), (.0030, .046), (.0026, .100), (.0026, .235), (0, .238)], 20, T(a))), 'black')
seals = json.loads((parts / 'seals.json').read_text())
q = seals['screen']
ups = [Vector(a[3:6]) for a in q]
mesh_object('Windscreen seal inner', sweep([Vector(a[7:10]) for a in q], superellipse(1, .0050, 2.6, 12), ups, closed=True, scale=[(a[10], 1) for a in q]), 'seal', sharp=70)

# Below: ladder frame, axles, transfer case, skid plate, exhaust.
rails = []
for sy in (1, -1):
    path = smooth_path([(1.700, sy * .400, .560), (1.42, sy * .400, .560), (1.10, sy * .405, .600), (.72, sy * .410, .440), (.2, sy * .420, .400), (-.62, sy * .420, .405), (-.98, sy * .440, .590), (-1.45, sy * .440, .600), (-1.870, sy * .440, .570)], 6)
    rails.append(sweep(path, superellipse(.034, .056, 5, 20), (0, 0, 1)))
cross = [bar((x_, -.42, z_), (x_, .42, z_), .070, .060, .010) for x_, z_ in ((1.66, .560), (.55, .425), (-.30, .400), (-.80, .480), (-1.84, .575))]
mesh_object('Chassis frame', merged(*rails, *cross), 'under', sharp=40)
axle_ = [lathe([(.040, -.62), (.040, .62)], 28, axis_frame(Vector((-AXLE_X, 0, .383)), Y), cap=False), lathe([(0, -.125), (.070, -.115), (.125, -.050), (.135, 0), (.125, .050), (.070, .080), (0, .085)], 40, axis_frame(Vector((-AXLE_X, .0, .383)), (-1, 0, 0)))]
mesh_object('Rear axle', merged(*axle_), 'under')
mesh_object('Propeller shafts', merged(lathe([(.026, 0), (.026, .66)], 24, axis_frame(Vector((-1.10, 0, .400)), (1, 0, .02)), cap=False), lathe([(.022, 0), (.022, .78)], 24, axis_frame(Vector((.32, .14, .400)), (1, 0, .02)), cap=False)), 'steelgrey')
mesh_object('Gearbox', merged(rbox((.62, .30, .26), .06, T((.10, 0, .470)), 4), rbox((.26, .46, .20), .06, T((-.32, .06, .430)), 4)), 'steelgrey')
mesh_object('Front differential', merged(lathe([(0, -.11), (.07, -.10), (.105, -.03), (.105, .03), (.07, .10), (0, .11)], 36, axis_frame(Vector((AXLE_X, 0, .383)), X)), *[lathe([(.020, 0), (.020, .52)], 20, axis_frame(Vector((AXLE_X, sy * .10, .383)), (0, sy, 0)), cap=False) for sy in (1, -1)]), 'under')
arms = []
for sy in (1, -1):
    for dx in (.16, -.16):
        arms.append(bar((AXLE_X + dx, sy * .36, .330), (AXLE_X + dx * .15, sy * .655, .290), .055, .034, .012))
        arms.append(bar((AXLE_X + dx * .8, sy * .44, .560), (AXLE_X + dx * .1, sy * .650, .545), .040, .026, .010))
    arms.append(lathe([(.034, 0), (.034, .40)], 24, axis_frame(Vector((AXLE_X - .02, sy * .600, .340)), (0, -sy * .22, 1)), cap=False))
    arms.append(bar((-AXLE_X + .06, sy * .52, .383), (-.62, sy * .47, .420), .045, .050, .012))
    arms.append(lathe([(.045, 0), (.052, .03), (.045, .06), (.052, .09), (.045, .12), (.052, .15), (.045, .18), (.040, .20)], 24, axis_frame(Vector((-AXLE_X + .02, sy * .47, .410)), Z), cap=False))
    arms.append(lathe([(.026, 0), (.026, .20), (.018, .20), (.018, .36)], 20, axis_frame(Vector((-1.38, sy * .56, .360)), (0, -sy * .12, 1)), cap=False))
mesh_object('Suspension arms', merged(*arms), 'under')
plate_ = [Vector(q) for q in ((1.800, -.36, .470), (1.800, .36, .470), (1.700, .33, .395), (1.560, .24, .290), (1.560, -.24, .290), (1.700, -.33, .395))]


def skid(bm):
    top = [bm.verts.new(q) for q in plate_]
    low = [bm.verts.new(q + Vector((-.030, 0, .030))) for q in plate_]
    a_, b_, c_, d_, e_, f_ = range(6)
    for fc in ((a_, b_, c_, f_), (f_, c_, d_, e_)):
        bm.faces.new([top[i] for i in fc])
        bm.faces.new([low[i] for i in fc][::-1])
    for i in range(6):
        bm.faces.new((top[i], low[i], low[(i + 1) % 6], top[(i + 1) % 6]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)


mesh_object('Skid plate', skid, 'roof', sharp=25)
# Four framed windows of mesh in its upper face.
UP, OUT_ = Vector((.8, 0, .6)), Vector((.6, 0, -.8))
on_plate = lambda y, s_, h: Vector((1.800, y, .470)) - UP * s_ + OUT_ * h
dark, frames, wires = [], [], []
for y in (-.246, -.082, .082, .246):
    box = [(y - .052, .024), (y + .052, .024), (y + .046, .096), (y - .046, .096)]
    dark.append(rbox((.096, .066, .002), .0004, Matrix.Translation(on_plate(y, .060, .0006)) @ Matrix((( 0, UP.x, OUT_.x, 0), (1, 0, 0, 0), (0, UP.z, OUT_.z, 0), (0, 0, 0, 1))), 1))
    frames.append(sweep([on_plate(a_, b_, .003) for a_, b_ in corners(box, .006)], superellipse(.0050, .0050, 2.6, 8), OUT_, closed=True))
    for k in range(-5, 11):
        for sg in (1, -1):              # crossed wires, cut off at the frame
            lo, hi = max(.026, .026 + max(0, -k) * .0136), min(.094, .026 + (7.2 - k) * .0136)
            if hi - lo > .006:
                at_ = lambda s_: on_plate(y + sg * (-.049 + (k + (s_ - .026) / .0136) * .0136), s_, .0022)
                wires.append(sweep([at_(lo), at_(hi)], superellipse(.0011, .0011, 2, 6), OUT_))
mesh_object('Skid plate windows', merged(*dark), 'gauge')
mesh_object('Skid plate frames', merged(*frames), 'roof', sharp=50)
mesh_object('Skid plate mesh', merged(*wires), 'grey')
mesh_object('Sump guard', rbox((.86, .44, .016), .005, T((1.120, 0, .285)) @ R(2, 'Y')), 'under')
mesh_object('Exhaust', merged(sweep(smooth_path([(-.42, -.30, .400), (-.80, -.32, .42), (-1.02, -.36, .56), (-1.45, -.36, .56), (-1.60, -.52, .52), (-1.660, -.66, .470), (-1.700, -.74, .455)], 6), superellipse(.024, .024, 2, 20), (0, 0, 1)), rbox((.42, .16, .15), .06, T((-.20, -.30, .400)), 4)), 'steelgrey')
mesh_object('Tow hooks', merged(*[sweep(smooth_path([(1.70, sy * .30, .455), (1.790, sy * .30, .452), (1.815, sy * .32, .450), (1.790, sy * .34, .448), (1.70, sy * .34, .445)], 5), superellipse(.009, .009, 2, 12), (0, 0, 1)) for sy in (1, -1)]), 'black')

# Cabin: black, right-hand drive, after the brochure's photograph of the dashboard.
FL = .500
mesh_object('Floor', merged(rbox((1.17, 1.40, .03), .01, T((-.155, 0, FL - .015))), rbox((.96, 1.12, .03), .01, T((-1.17, 0, FL + .150)))), 'floor')
mesh_object('Rear wheel boxes', merged(*[rbox((.92, .10, .34), .04, T((-1.21, sy * .530, .83)), 4) for sy in (1, -1)]), 'trim')
for nm, cy in (('Seat L', .385), ('Seat R', -.385)):
    mesh_object(nm + ' cushion', rbox((.50, .40, .13), .05, T((-.170, cy, .830)) @ R(-4, 'Y'), 5), 'seat_cloth')
    mesh_object(nm + ' bolsters', merged(*[rbox((.48, .075, .12), .035, T((-.170, cy + q_ * .215, .845)) @ R(-4, 'Y'), 5) for q_ in (1, -1)]), 'dash')
    mesh_object(nm + ' base', rbox((.42, .36, .26), .02, T((-.17, cy, .640))), 'floor')
    back = T((-.480, cy, 1.130)) @ R(-15, 'Y')
    mesh_object(nm + ' back', rbox((.11, .38, .60), .05, back, 5), 'seat_cloth')
    mesh_object(nm + ' wings', merged(*[rbox((.14, .070, .50), .033, back @ T((.022, q_ * .195, -.02)), 5) for q_ in (1, -1)]), 'dash')
    mesh_object(nm + ' headrest', rbox((.085, .25, .17), .040, T((-.590, cy, 1.515)) @ R(-10, 'Y'), 5), 'seat_cloth')
for nm, cy in (('L', .29), ('R', -.29)):
    mesh_object('Rear seat cushion ' + nm, rbox((.44, .50, .13), .05, T((-1.10, cy, .840)) @ R(-4, 'Y'), 5), 'seat_cloth')
    mesh_object('Rear seat back ' + nm, rbox((.10, .50, .54), .045, T((-1.365, cy, 1.110)) @ R(-14, 'Y'), 5), 'seat_cloth')
    mesh_object('Rear headrest ' + nm, rbox((.075, .24, .13), .035, T((-1.460, cy, 1.450)) @ R(-10, 'Y'), 5), 'seat_cloth')
mesh_object('Rear seat frame', rbox((.40, 1.02, .24), .02, T((-1.12, 0, .640))), 'floor')
mesh_object('Load floor', rbox((.26, 1.08, .014), .005, T((-1.600, 0, .705))), 'floor')

# Dashboard: a flat black board with round vents, a wide screen and a centre stack between two bright strips.
DX = .20
mesh_object('Dashboard', rbox((.34, 1.42, .27), .06, T((DX + .22, 0, 1.055)), 5), 'dash')
mesh_object('Dash top', rbox((.36, 1.42, .05), .02, T((DX + .20, 0, 1.190)), 4), 'dash')
mesh_object('Dash lower', rbox((.22, 1.38, .22), .05, T((DX + .22, 0, .860)), 4), 'dash')
mesh_object('Grab handle', rbox((.030, .34, .040), .014, T((DX + .036, .430, 1.105)), 4), 'gauge')
mesh_object('Dash plate', rbox((.006, .13, .048), .004, T((DX + .048, .560, 1.020))), 'dusk')
mesh_object('Glove box', rbox((.012, .30, .125), .010, T((DX + .108, .370, .885)), 3), 'gauge')
mesh_object('Centre stack', merged(rbox((.20, .30, .52), .03, T((DX + .150, 0, .900)), 4), rbox((.62, .25, .24), .04, T((-.050, 0, .620)), 4)), 'dash')
mesh_object('Stack strips', merged(*[bar((DX + .046, sy * .145, 1.120), (DX + .036, sy * .145, .690), .012, .014, .004, X) for sy in (1, -1)]), 'dusk')
mesh_object('Touch screen', rbox((.030, .300, .186), .010, T((DX + .022, .0, 1.225)) @ R(6, 'Y'), 4), 'gloss')
mesh_object('Touch screen display', rbox((.0016, .268, .118), .0007, T((DX + .022, .0, 1.225)) @ R(6, 'Y') @ T((-.0158, 0, .022))), 'screen')
for i, (cy, cz) in enumerate(((.620, 1.155), (.105, 1.080), (-.105, 1.080), (-.655, 1.155))):
    f = axis_frame(Vector((DX + .046, cy, cz)), (-1, 0, .10))
    mesh_object(f'Vent {i}', merged(lathe([(.046, 0), (.050, .006), (.053, .004), (.054, -.012)], 40, f, cap=False)), 'silver')
    mesh_object(f'Vent slats {i}', merged(lathe([(0, -.004), (.047, -.004)], 40, f), *[rbox((2 * sqrt(max(.0001, .045 ** 2 - q ** 2)), .003, .010), .001, f @ T((0, q, .000)), 1) for q in (-.030, -.015, 0, .015, .030)]), 'gauge')
f = T((DX + .040, 0, .975))
mesh_object('Climate panel', rbox((.018, .240, .062), .008, f, 3), 'gloss')
mesh_object('Climate knobs', merged(*[lathe([(0, .020), (.017, .019), (.020, .004), (.021, 0)], 32, axis_frame(f @ Vector((-.008, sy * .092, 0)), -X)) for sy in (1, -1)]), 'silver')
mesh_object('Switch row', merged(*[rbox((.014, .025, .020), .003, T((DX + .040, (k - 3) * .031, .918)), 2) for k in range(7)]), 'gauge')
mesh_object('Handbrake', merged(sweep([(-.30, .035, .735), (-.10, .035, .770), (-.02, .035, .790)], superellipse(.013, .016, 2.6, 14), (0, 0, 1))), 'bakelite')
base = Vector((.075, .062, .745))
mesh_object('Transfer lever', merged(sweep(smooth_path([base, base + Vector((-.006, 0, .06)), base + Vector((-.012, 0, .115))], 4), superellipse(.007, .007, 2, 12), Y), lathe([(.012, 0), (.021, .010), (.022, .030), (.014, .042), (0, .044)], 24, T(base + Vector((-.012, 0, .110))))), 'bakelite')
steer = axis_frame(Vector((.045, -.385, 1.120)), (-cos(radians(24)), 0, sin(radians(24))))
R_ = .185


def wheel_point(t, flat=.80):
    return steer @ Vector((R_ * cos(t), max(R_ * sin(t), -R_ * flat), 0))


loop = [wheel_point(t) for t in np.linspace(0, 2 * pi, 72, endpoint=False)]
mesh_object('Steering wheel', sweep(loop, superellipse(.0150, .0160, 2.2, 18), steer.to_3x3() @ Vector((0, 0, 1)), closed=True), 'bakelite')
mesh_object('Steering hub', merged(rbox((.150, .118, .044), .020, steer @ T((0, -.006, .006)), 4), lathe([(0, .020), (.045, .018), (.050, .0), (.030, -.030)], 32, steer)), 'dash')
wing = [(0, -.020), (.030, .020), (.026, .024), (.004, -.004), (-.004, -.004), (-.026, .024), (-.030, .020)]
mesh_object('Steering badge', prism([(a_ * .62, b_ * .62) for a_, b_ in wing], .0020, steer @ T((0, .004, .0298)) @ TO_Z, 0), 'silver')
for i, (ang, ln, wd) in enumerate(((0, .115, .048), (pi, .115, .048), (-pi / 2, .092, .070))):
    mesh_object(f'Steering spoke {i}', rbox((ln, wd, .014), .006, steer @ Matrix.Rotation(ang, 4, 'Z') @ T((.062 + ln / 2, 0, .004))), 'dash')
mesh_object('Steering column', lathe([(.026, 0), (.026, .22), (0, .22)], 24, axis_frame(steer @ Vector((0, 0, -.03)), (1, 0, -.45))), 'dash')
pod = T((.205, -.385, 1.218)) @ R(12, 'Y')
mesh_object('Instrument hood', sweep([pod @ Vector((.0, .172 * copysign(abs(cos(t)) ** .5, cos(t)), -.030 + .098 * abs(sin(t)) ** .5)) for t in np.linspace(0, pi, 30)], superellipse(.055, .010, 4, 16), X), 'dash', sharp=50)
mesh_object('Instrument pod', rbox((.08, .335, .130), .028, pod @ T((.045, 0, -.004)), 5), 'dash')
to_driver = pod.to_3x3() @ Vector((-1, 0, 0))
for nm, cy, top_, step, unit in (('Tachometer', .102, 8, 1, 'x1000'), ('Speedometer', -.102, 200, 20, 'km/h')):
    cabin.gauge(globals(), nm, axis_frame(pod @ Vector((.0040, cy, -.004)), to_driver), .052, top_, step, bezel='needle', unit=unit)
mesh_object('Driver display', rbox((.003, .088, .096), .0014, pod @ T((.0040, 0, -.004))), 'screen')
mesh_object('Pillar handles', merged(*[sweep(smooth_path([(.330, sy * .690, 1.330), (.285, sy * .668, 1.360), (.225, sy * .652, 1.500), (.170, sy * .650, 1.625), (.165, sy * .672, 1.668)], 5), superellipse(.013, .013, 2.4, 14), X) for sy in (1, -1)]), 'gauge')
mesh_object('Roll bar', merged(*[sweep(smooth_path([(-.74, sy * .700, 1.20), (-.74, sy * .672, 1.62), (-.74, sy * .600, 1.735), (-.74, sy * .30, 1.752), (-.74, 0, 1.755)], 6), superellipse(.026, .026, 2.4, 16), X) for sy in (1, -1)]), 'dash')
for s, sy in SIDES:           # door cards
    d_ = hinges['Door F' + s]
    mesh_object('Door card ' + s, merged(rbox((.86, .022, .56), .010, T((-.125, sy * .752, .860)), 3), rbox((.52, .060, .060), .022, T((-.190, sy * .725, .930)), 4)), 'dash', d_)
    mesh_object('Door pull ' + s, rbox((.120, .012, .050), .006, T((.150, sy * .738, 1.055)), 3), 'gauge', d_)
cabin.fit(globals(), steer, FL, .30, .560, 1.36, .64, -.385, lever=((.075, -.040, .745), (.050, -.040, .905)), mirror=(.130, 0, 1.620), bulkhead=True,
          posts=[((-.545, cy, 1.40), (-.585, cy, 1.51)) for cy in (.385, -.385)])
bpy.context.view_layer.update()
lids.ride(hatch, 'Rear wiper*')
lids.engine(globals(), bonnet, .60, 1.585, .56, .50, 'inline', (.50, .42, .42), 'case', drum=False)
bpy.context.view_layer.update()
# Clearance checks with BlenderCLI's assembly tools.
report = {}
try:
    import bl_shape as shape
    for name, hinge in hinges.items():
        side = 1 if name.endswith('L') else -1
        r = shape.sweep(pivot=hinge.name, axis=[0, 0, 1], angles=[-side * a for a in range(0, 66, 5)], minimum=.0012)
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
report.update(lids.check(globals(), [bonnet, tailgate, hatch]))
print('CLEARANCE', json.dumps(report))
(out / 'clearance.json').write_text(json.dumps(report, indent=1))

tris = sum(len(o.data.polygons) for o in car.objects if o.type == 'MESH')
print('TRIANGLES', tris, 'OBJECTS', len(car.objects))
bpy.ops.wm.save_as_mainfile(filepath=str(out / 'thar.blend'))
bpy.ops.export_scene.gltf(filepath=str(out / 'thar.glb'), export_format='GLB', export_apply=True,
                          export_yup=True, export_cameras=False, export_lights=False)
print('saved', out)
