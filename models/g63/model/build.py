"""Assemble the Mercedes-AMG G 63 in BlenderCLI.

blender model/build.py PARTS_DIR OUT_DIR [decimate_ratio]

Loads the polygonised panels from mesh.py, adds the turned and boxed trim
(wheels, lamps, grille, hinges, mirrors, handles, spare wheel, steps, frame, cabin), sets the hinge and
axle pivots, checks door and wheel clearance with bl_shape.sweep, then saves
g63.blend and exports g63.glb.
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

AXLE_X, AXLE_Z, TRACK_Y = 1.445, (.390, .390), (.826, .826)   # front, rear
AXLE_OFFSET = 0.


for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob)
scene = bpy.context.scene
scene.unit_settings.system = 'METRIC'
car = bpy.data.collections.new('G 63')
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
    'paint': material('G 63 paint', (.010, .075, .30), .50, .32, 1.),
    'roof': material('Trim gloss black', (.010, .010, .011), .1, .18, 1.),
    'trim': material('Cabin trim', (.045, .045, .048), 0, .65),
    'seal': material('Window rubber', (.018, .018, .02), 0, .55),
    'chrome': material('Chrome', (.93, .93, .95), 1, .06),
    'black': material('Satin black', (.012, .012, .014), .2, .45),
    'glass': material('Smoked glass', (.006, .008, .009), 0, .03, 0, .80, sheen=.20),
    'privacy': material('Dark glass', (.006, .008, .009), 0, .03, 0, .92, sheen=.20),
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
    'dish': material('Headlamp dish', (.085, .090, .105), .85, .20),
    'wine': material('Tail lamp dark red', (.085, .003, .004), 0, .10, .6),
    'housing': material('Headlamp housing', (.022, .024, .028), .55, .34, sheen=.2),
    'gloss': material('Gloss black', (.008, .008, .009), .1, .16, 1.),
    'flasher': material('Lamp reflector', (.34, .35, .37), .80, .20, .2, 1, 0, .01),
    'fogface': material('Fog lamp reflector', (.66, .68, .71), .35, .32, .2, 1, 0, .01),
    'drl': material('Daytime lamp', (.90, .93, .96), 0, .18, 0, 1, 0, .25),
    'silver': material('Satin silver', (.55, .56, .58), .85, .30),
    'dusk': material('Bumper silver', (.21, .215, .21), .70, .42),
    'grey': material('Skid plate grey', (.10, .102, .108), .4, .42),
    'disc': material('Brake disc', (.40, .40, .41), .9, .38),
    'screen': material('Touch screen', (.004, .010, .018), 0, .12, .6),
})
M.update({
    'plastic': material('Grained black', (.024, .025, .027), .05, .58),
    'wheel_black': material('Wheel black', (.040, .041, .045), .6, .32, .5),
    'caliper': material('Caliper red', (.50, .012, .010), .3, .35, .8),
    'leather': material('Black leather', (.030, .030, .032), 0, .48),
    'steelgrey': material('Cast metal', (.10, .10, .105), .6, .5),
    'projector': material('Projector lens', (.050, .056, .068), .55, .06, 1.),
    'wire': material('Intake mesh', (.050, .052, .055), .45, .36),
    'halo': material('Daytime ring', (.62, .64, .67), 0, .18, 0, 1, 0, .06),
    'house': material('Indicator glass', (.10, .11, .13), .20, .04, .3, .55, 1),
    'innards': material('Indicator reflector', (.15, .16, .18), .85, .20, .2),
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
    if ratio < 1 and len(f) > 20000 and 'even' not in d.files:          # simplify.py has done it otherwise
        # Material borders and trim bands keep full resolution so edges stay clean.
        lo_c, hi_c = np.full(len(v), 99), np.full(len(v), -1)
        np.minimum.at(lo_c, f.ravel(), np.repeat(fm, 3))
        np.maximum.at(hi_c, f.ravel(), np.repeat(fm, 3))
        protect = lo_c != hi_c
        protect |= (m == 2) & ~d['deep'] if 'deep' in d.files else m == 3
        # So do creases: shut lines, arch lips and lamp cut-outs fold if decimated.
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        owner = np.tile(np.arange(len(f)), 3)
        order = np.lexsort((e[:, 1], e[:, 0]))
        e, owner = e[order], owner[order]
        pair = np.flatnonzero((e[1:] == e[:-1]).all(1))
        crease = (n[owner[pair]] * n[owner[pair + 1]]).sum(1) < .82
        protect[e[pair[crease]].ravel()] = True
        # And tight bends, such as the crease under the windows: long triangles across them would show as streaks.
        if field_n is not None:
            outer_ = (lo_c[e[pair, 0]] == 0) & (hi_c[e[pair, 1]] == 0)          # paint only, not the hidden side
            q_ = (field_n[e[pair, 0]] * field_n[e[pair, 1]]).sum(1)
            bend = outer_ & (q_ < (.989 if name == 'Bonnet' else .985)) & (not name.startswith('Wheel'))
            bent = np.zeros(len(v), bool)
            if name.startswith('Bumper'):          # only the upper edge, which shows
                bend &= (field_n[e[pair, 0]][:, 2] > .06) & (field_n[e[pair, 0]][:, 0] * (1 if 'front' in name else -1) > .02) & (v[e[pair, 0]][:, 2] > .61)
            bent[e[pair[bend]].ravel()] = True
            for _ in range(1 if name.startswith('Bumper') else 2):          # and the first of the flat beside them, or the bend's shading bleeds across the panel
                bent[f[bent[f].any(1) & (fm == 0)].ravel()] = True
            protect |= bent
        # The hidden inner skin needs none of that.
        hidden = lo_c == 1
        hidden &= hi_c == 1
        protect[hidden] = False
        if 'deep' in d.files:
            protect[d['deep'] & (m != 2) & (v[:, 0] > 1.15)] = False
        if 'covered' in d.files:
            protect[d['covered']] = False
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
        mod.ratio = min(1, (kept + (len(f) - kept) * ratio * (.4 if name == 'Body' else 4 if name.endswith('lass') else 4 if name.startswith(('Door', 'Bonnet', 'Tailgate', 'Bumper')) else 1)) / len(f))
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
        field_normals(ob.data, v, field_n, d['even'] if 'even' in d.files else None)
    return ob


def field_normals(me, v, n, sure=None, k=6, agree=.8):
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
    # On an even stretch the thinned triangles' own direction does not matter: slivers and folds must not show.
    even = np.linalg.norm(cand.mean(1), axis=1, keepdims=True) > .985
    w = ((np.einsum('ckj,cj->ck', cand, own) > agree) | even) / (dist[loops] + 2e-4)
    if sure is not None:          # simplify.py keeps original vertices: there the field's own normal is exact
        w *= dist[loops] < .012
        w[sure[near[loops][:, 0]]] = np.eye(k)[0]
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


WIDE = Matrix.Scale(1.22, 4, (1, 0, 0))
SLANT = Matrix(((1, .22, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)))


def star(name, r, frame, mat='chrome', back='gloss', parent=None, ring=True):
    """The three-pointed star in its ring, about local z."""
    if back:
        mesh_object(name + ' disc', lathe([(0, r * .02), (r * .93, r * .02), (r * .95, -r * .06)], 64, frame), back, parent)
    if ring:
        pts = [frame @ Vector((r * .945 * cos(t), r * .945 * sin(t), r * .055)) for t in np.linspace(0, 2 * pi, 72, endpoint=False)]
        mesh_object(name + ' ring', sweep(pts, superellipse(r * .055, r * .060, 2.4, 14), frame.to_3x3() @ Z, closed=True), mat, parent, sharp=60)

    def build(bm):
        z0, z1 = r * .02, r * .13
        top = bm.verts.new(frame @ Vector((0, 0, z1)))
        rim = []
        for q in range(6):
            a = pi / 2 + q * pi / 3
            k = r * .93 if q % 2 == 0 else r * .125
            rim.append(bm.verts.new(frame @ Vector((k * cos(a), k * sin(a), z0 + (r * .03 if q % 2 == 0 else 0)))))
        for q in range(6):
            bm.faces.new((top, rim[q], rim[(q + 1) % 6]))
    mesh_object(name, build, mat, parent, smooth=False)


# Panels from the field.
load_part('Body', swap={'smoke': 'gloss'})
ob = load_part('Glass', sharp=60)
ob.data.materials.append(M['privacy'])           # darker glass behind the front seats
for p in ob.data.polygons:
    if p.center.x < -.30 and ob.data.materials[p.material_index] == M['glass']:
        p.material_index = len(ob.data.materials) - 1
load_part('Bumper front', sharp=35, swap={'black': 'gauge'})
load_part('Bumper rear', sharp=35, swap={'tail': 'lamp_red'})
bonnet = lids.hang(globals(), 'Bonnet', (.895, 0, 1.262), -46, ['Bonnet'])
# The tailgate swings sideways on two outside hinges on the car's left, with the spare wheel on it.
tailgate = lids.hang(globals(), 'Tailgate', (-2.215, .590, 1.080), -92, ['Tailgate'], upright=True)
ob = load_part('Tailgate glass', tailgate, sharp=60, swap={'glass': 'privacy'})
hinges = {}
for s, sy in SIDES:
    for w, x_, y_ in (('F', .7300, .8930), ('R', -.2820, .8975)):
        name = 'Door ' + w + s
        hinge = hinges[name] = empty(name + ' hinge', (x_ + .0015, sy * y_, .918))
        load_part(name, hinge, swap={'smoke': 'gloss'})
        load_part(name + ' glass', hinge, sharp=60, swap={'glass': 'glass' if w == 'F' else 'privacy'})
        # Square push-button handle: a bar over a round hollow, the button at its rear end.
        p, n = A(anchors['handle_front' if w == 'F' else 'handle_rear'], sy)
        f = face_frame(p, n)            # local y runs backwards on the left side, forwards on the right
        u = lambda a_: -sy * a_         # a_ metres towards the nose
        mesh_object(name + ' handle', merged(rbox((.017, .172, .026), .005, f @ T((.027, u(-.012), 0)), 3), rbox((.030, .034, .032), .004, f @ T((.014, u(.082), 0)), 3)), 'black', hinge, sharp=40)
        mesh_object(name + ' handle button', merged(rbox((.036, .050, .036), .005, f @ T((.017, u(-.098), 0)), 3), rbox((.004, .026, .020), .0015, f @ T((.0365, u(-.100), 0)), 2)), 'gauge', hinge, sharp=40)
        mesh_object(name + ' lock', lathe([(0, .0025), (.0070, .0022), (.0080, .0005), (.0080, -.002)], 24, f @ T((.0385, u(-.100), 0)) @ R(90, 'Y')), 'silver', hinge)
        # Outside hinges: the knuckle stands in the shut line, half on the door and half on the pillar.
        for i, a in enumerate(anchors['hinge_front' if w == 'F' else 'hinge_rear']):
            p, n = A(a, sy)
            c = Vector((hinge.location.x, hinge.location.y, p.z))
            mesh_object(f'{name} hinge knuckle {i}', lathe([(0, .020), (.0070, .019), (.0080, .016), (.0080, -.052), (.0070, -.055), (0, -.055)], 24, axis_frame(c, Z)), 'paint', hinge, sharp=50)
            mesh_object(f'{name} hinge bracket {i}', lathe([(0, .056), (.0070, .055), (.0080, .052), (.0080, .0225), (.0070, .0215), (0, .0215)], 24, axis_frame(c, Z)), 'paint', sharp=50)
            mesh_object(f'{name} hinge leaf {i}', rbox((.024, .0060, .050), .002, T((c.x - .018, sy * (y_ - .0050), c.z - .024)), 2), 'paint', hinge)

# Protective mouldings: a black insert in a satin frame along both sides.
for s, sy in SIDES:
    owner = {1: hinges['Door F' + s], 2: hinges['Door R' + s]}
    for i, line_ in enumerate(anchors['strips']):
        q = [Vector((a[0], sy * a[1], a[2])) + Vector((a[3], sy * a[4], a[5])) * .003 for a in line_]
        ups = [Vector((0, sy, 0))] * len(q)
        mesh_object(f'Side moulding {i} {s}', sweep(q, superellipse(.0180, .0085, 4.5, 24), ups), 'silver', owner.get(i), sharp=40)
        q = [v + Vector((0, sy * .0062, 0)) for v in q[:1] + q[1:-1] + q[-1:]]
        q[0], q[-1] = q[0] + (q[1] - q[0]).normalized() * .004, q[-1] + (q[-2] - q[-1]).normalized() * .004
        mesh_object(f'Side moulding insert {i} {s}', sweep(q, superellipse(.0112, .0055, 4, 20), ups), 'black', owner.get(i), sharp=40)
    # The drip rail runs up the pillar, along the roof's side and across the back in one piece.
    q = [Vector((a[0], sy * a[1], a[2])) + Vector((a[3], sy * a[4], a[5])) * .004 for a in anchors['rail']]
    n_ = [Vector((a[3], sy * a[4], a[5])) for a in anchors['rail']]
    path = smooth_path(q, 3)
    ups = [n_[min(len(n_) - 1, k // 3)] for k in range(len(path))]
    if sy > 0:
        body_rail = path
    mesh_object('Drip rail ' + s, sweep(path, superellipse(.0125, .0130, 3, 16), ups, scale=end_taper(path, .02, .6)[:len(path) // 2] + [(1, 1)] * (len(path) - len(path) // 2)), 'black', sharp=60)
    q = [Vector((a[0], sy * a[1], a[2])) + Vector((a[3], 0, a[5])) * .004 for a in anchors['rail_front']]
    corner = min(anchors['rail'], key=lambda a: abs(a[0] - .455) + abs(a[2] - 1.826))
    q = [Vector((corner[0], sy * corner[1], corner[2]))] + q
    path = smooth_path(q, 3)
    mesh_object('Header rail ' + s, sweep(path, superellipse(.0110, .0135, 3, 16), (.8, 0, .6)), 'black', sharp=60)
    # Badges on the wings.
    HEAVY = .02
    a, n = A(anchors['badge_wing'][0], sy)
    f = axis_frame(a, n)
    mesh_object('Wing badge plate ' + s, rbox((.078, .026, .003), .0014, f @ T((0, 0, .0010))), 'gloss')
    text_object('Wing badge ' + s, 'AMG', .0205, f @ T((.004, 0, .0024)) @ WIDE @ SLANT, 'silver', .0010)
    a, n = A(anchors['badge_wing'][1], sy)
    text_object('Wing badge V8 ' + s, 'V8', .036, axis_frame(a, n) @ WIDE @ SLANT, 'silver', .0014)
    a, n = A(anchors['badge_wing'][2], sy)
    text_object('Wing badge biturbo ' + s, 'BITURBO', .0145, axis_frame(a, n) @ WIDE @ SLANT, 'silver', .0012)
    HEAVY = 0.


# Wheels: 285/45 R21 on five twin spokes; mesh.py cut the face.
def tyre_profile(Rt, W):
    r0 = .2690
    h = Rt - r0
    half = [(0, .82), (.08, .92), (.26, .985), (.48, 1.0), (.68, .985), (.82, .940), (.91, .86), (.965, .74), (1.0, .56), (1.0, 0)]
    left = [(r0 + h * a, -W / 2 * b) for a, b in half]
    return left + [(r, -w) for r, w in left[-2::-1]]


def tread(Rt, W, frame, n=72):
    """Four ribs cut by slanting grooves, and shoulder blocks."""
    out_ = []
    for i in range(n):
        for w0, wd, ph, skew in ((-.071, .040, 0, 18), (-.024, .042, .5, -20), (.024, .042, .2, 20), (.071, .040, .7, -18)):
            a = 2 * pi * (i + ph) / n
            out_.append(rbox((2 * pi * Rt / n * .95, wd, .008), .0010, frame @ Matrix.Rotation(a, 4, 'Z') @ T((Rt - .0040, 0, w0)) @ R(90, 'Y') @ R(90, 'Z') @ R(90, 'Z') @ R(skew, 'Z'), 1))
        for sg in (1, -1):
            out_.append(rbox((.022, 2 * pi * Rt / n * .95, .007), .0010, frame @ Matrix.Rotation(2 * pi * i / n, 4, 'Z') @ T((Rt - .0098, 0, sg * (W / 2 - .0220))) @ R(sg * 24, 'Y') @ R(90, 'Y'), 1))
    return merged(*out_)


FACE = .012          # the wheel's own plane, from the middle of the tyre
barrel = [(.2560, -.125), (.2720, -.128), (.2720, -.118), (.2560, -.108), (.2430, -.060), (.2400, .020), (.2460, .070), (.2560, .100), (.2690, .112)]
RT, WT = .3930, .285
faces = {}
for name, sx, sy in (('FL', 1, 1), ('FR', 1, -1), ('RL', -1, 1), ('RR', -1, -1)):
    e = 0 if sx > 0 else 1
    axle = empty('Axle ' + name, (sx * AXLE_X, sy * TRACK_Y[e], AXLE_Z[e]))
    frame = axis_frame(axle.location, (0, sy, 0), (0, 0, 1))
    mesh_object('Tyre ' + name, lathe(tyre_profile(RT - .0042, WT), 192, frame, cap=False), 'tyre', axle, sharp=50)
    if 'tread' not in faces:
        faces['tread'] = mesh_object('Tyre tread ' + name, tread(RT, WT, Matrix()), 'tyre', None, sharp=30).data
        ob = bpy.data.objects['Tyre tread ' + name]
        ob.parent, ob.matrix_parent_inverse = axle, axle.matrix_world.inverted()
    else:
        ob = link(bpy.data.objects.new('Tyre tread ' + name, faces['tread']), axle)
    ob.matrix_world = frame
    mesh_object('Wheel rim ' + name, lathe(barrel, 96, frame, cap=False), 'wheel_black', axle)
    rim = frame @ T((0, 0, FACE))
    mesh_object('Wheel lip ' + name, lathe([(.2700, .1060), (.2740, .1150), (.2800, .1175), (.2840, .1140), (.2850, .1040)], 96, rim, cap=False), 'wheel_black', axle)
    if 'wheel' not in faces:
        ob = load_part('Wheel', None, 40, {'black': 'wheel_black'})
        faces['wheel'], ob.name = ob.data, 'Wheel face ' + name
        ob.parent, ob.matrix_parent_inverse = axle, axle.matrix_world.inverted()
    else:
        ob = link(bpy.data.objects.new('Wheel face ' + name, faces['wheel']), axle)
    ob.matrix_world = rim
    mesh_object('Wheel hub ' + name, lathe([(0, .0800), (.0330, .0795), (.0360, .0770), (.0365, .050)], 60, rim), 'wheel_black', axle)
    star('Wheel badge ' + name, .0310, rim @ T((0, 0, .0798)), 'silver', 'gloss', axle)
    nuts = []
    for k in range(5):
        f = rim @ Matrix.Rotation(2 * pi * k / 5 + pi / 2 + pi / 5, 4, 'Z') @ T((.0560, 0, 0))
        nuts.append(lathe([(0, .0520), (.0065, .0510), (.0095, .0480), (.0102, .040), (.0102, .028)], 6, f))
    mesh_object('Wheel nuts ' + name, merged(*nuts), 'steelgrey', axle)
    # Drilled discs and red calipers; the calipers stand still.
    Rd = (.200, .185)[e]
    mesh_object('Brake ' + name, lathe([(0, .030), (.090, .030), (.096, .012), (Rd, .012), (Rd, -.022), (0, -.022)], 96, frame), 'disc', axle)
    holes = [lathe([(0, .0127), (.0036, .0127), (.0036, .011)], 8, frame @ T((r_ * cos(a_), r_ * sin(a_), 0))) for k in range(48) for r_, a_ in ((Rd * (.58 + .09 * (k % 4)), 2 * pi * k / 48),)]
    mesh_object('Brake holes ' + name, merged(*holes), 'black', axle)
    turn = (-1 if sx > 0 else 1) * sy
    r0, r1, half_a = ((.118, .222, 34), (.118, .205, 26))[e]

    def caliper(bm, frame=frame, turn=turn, r0=r0, r1=r1, half_a=half_a, R_=Rd):
        rows = []
        for a_ in np.linspace(-half_a, half_a, 15):
            k = min(1, (half_a - abs(a_)) / 9 + .45)
            c_, s_ = cos(radians(a_)), sin(radians(a_))
            section = [(r0, .019), (r0, .019 + .010 * k), (r0 + .016, .019 + .016 * k), (r1 - .020, .019 + .016 * k), (r1, .019 + .010 * k), (r1, -.055), (R_ + .007, -.055), (R_ + .007, .019)]
            rows.append([bm.verts.new(frame @ Vector((turn * r * c_, r * s_, w))) for r, w in section])
        for a_, b_ in zip(rows[:-1], rows[1:]):
            for i in range(8):
                bm.faces.new((a_[i], a_[(i + 1) % 8], b_[(i + 1) % 8], b_[i]))
        bm.faces.new(rows[0])
        bm.faces.new(rows[-1][::-1])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh_object('Caliper ' + name, caliper, 'caliper', sharp=30)

# The spare rides on the tailgate in a black drum with a painted lid.
SY, SZ = .158, 1.172
frame = axis_frame(Vector((-2.235, SY, SZ)), (-1, 0, 0), (0, 0, 1))
mesh_object('Spare cover', lathe([(.300, .000), (.366, .004), (.378, .016), (.382, .060), (.382, .200), (.377, .222), (.366, .232)], 96, frame, cap=False), 'gloss', tailgate, sharp=60)
mesh_object('Spare cover lip', lathe([(.3660, .2300), (.3700, .2330), (.3700, .2370), (.3640, .2390)], 96, frame, cap=False), 'gloss', tailgate, sharp=60)
mesh_object('Spare cover lid', lathe([(.3640, .2380), (.3560, .2460), (.3300, .2580), (.2920, .2660), (.2820, .2640), (.2700, .2660), (.1500, .2700), (0, .2710)], 96, frame), 'paint', tailgate, sharp=60)
mesh_object('Spare cover back', lathe([(0, .010), (.300, .004)], 72, frame), 'black', tailgate)
f = frame @ T((0, 0, .2690))                                     # local x to the reader's right, y up
ln = [(0, -.056), (.300, -.056), (.303, -.053), (.303, .053), (.300, .056), (0, .056)]
mesh_object('Spare cover plate', slab([f @ Vector((a_, b_, 0)) for a_, b_ in ln], (-1, 0, 0), .0045, .0015), 'chrome', tailgate, sharp=40)
star('Spare cover star', .0580, f @ T((0, 0, .0045)), 'chrome', 'gloss', tailgate)
mesh_object('Spare lock', merged(rbox((.018, .110, .020), .004, T((-2.262, .195, .779))), rbox((.024, .034, .030), .005, T((-2.262, .130, .784)))), 'silver', tailgate)
ring = [Vector((-2.1835, -.008 + .0290 * cos(t), .806 + .0290 * sin(t))) for t in np.linspace(0, 2 * pi, 40, endpoint=False)]
mesh_object('Tow eye cap', sweep(ring, superellipse(.0010, .0014, 2, 8), X, closed=True), 'seal', tailgate)
for i, a in enumerate(anchors['gate_hinges']):
    c = Vector((tailgate.location.x, tailgate.location.y, a[2]))
    mesh_object(f'Tailgate hinge knuckle {i}', lathe([(0, .012), (.0090, .011), (.0100, .008), (.0100, -.045), (.0090, -.048), (0, -.048)], 24, axis_frame(c, Z)), 'paint', tailgate, sharp=50)
    mesh_object(f'Tailgate hinge leaf {i}', rbox((.018, .066, .046), .004, T((c.x + .012, c.y - .036, c.z - .021))), 'paint', tailgate)
    mesh_object(f'Tailgate hinge bracket {i}', merged(lathe([(0, .050), (.0090, .049), (.0100, .046), (.0100, .017), (.0090, .015), (0, .015)], 24, axis_frame(c, Z)), rbox((.026, .034, .030), .004, T((c.x + .014, c.y + .020, c.z + .032)))), 'paint', sharp=50)
p, n = A(anchors['gate_handle'])
f = face_frame(p, n)                                              # local y towards the car's right
plate = [f @ Vector((0, a_, b_)) for a_, b_ in corners([(-.114, .064), (.114, .064), (.112, -.062), (-.112, -.062)], .012)]
mesh_object('Tailgate handle plate', slab(plate[::-1], n, .0055, .002), 'paint', tailgate, sharp=40)
mesh_object('Tailgate handle hollow', lathe([(0, .0060), (.047, .0060), (.049, .0058)], 40, f @ R(90, 'Y')), 'paint', tailgate)
mesh_object('Tailgate handle', merged(rbox((.018, .165, .030), .005, f @ T((.030, -.012, 0)), 3), rbox((.034, .044, .036), .005, f @ T((.020, .086, 0)), 3), rbox((.026, .026, .030), .004, f @ T((.016, -.082, 0)), 3)), 'black', tailgate, sharp=40)
mesh_object('Tailgate lock', lathe([(0, .0030), (.0110, .0026), (.0122, .0005), (.0122, -.003)], 28, f @ T((.0375, .060, 0)) @ R(90, 'Y')), 'silver', tailgate)
HEAVY = .02
a, n = A(anchors['name_rear'])
text_object('Badge rear', 'G 63', .046, axis_frame(a, n) @ Matrix.Scale(1.5, 4, (1, 0, 0)), 'chrome', .0022)
a, n = A(anchors['amg_rear'])
f = axis_frame(a, n)
mesh_object('Badge rear stripes', merged(*[rbox((.0075, .024, .0024), .0006, f @ T((-.055 + k * .0115, 0, .0010)) @ SLANT, 1) for k in range(4)]), 'chrome')
text_object('Badge rear AMG', 'AMG', .032, f @ T((.026, 0, 0)) @ WIDE @ SLANT, 'chrome', .0022)
HEAVY = 0.
# Stop lamp in a black pod over the rear glass; wiper beneath the glass.
p, n = A(anchors['stop'])
f = face_frame(p, n)
mesh_object('High stop lamp pod', rbox((.030, .480, .022), .007, f @ T((.004, 0, .002)), 3), 'black', tailgate)
mesh_object('High stop lamp', rbox((.008, .400, .013), .003, f @ T((.0195, 0, .001)), 2), 'tail', tailgate)
a, b_ = Vector((-2.170, .10, 1.262)), Vector((-2.140, .435, 1.372))
mesh_object('Rear wiper', merged(lathe([(.020, -.020), (.019, .018), (.012, .026), (0, .027)], 28, axis_frame(a, (-1, 0, .1))), bar(a + Vector((-.020, 0, 0)), b_ + Vector((-.020, 0, 0)), .016, .010, .003, (-1, 0, .1)), bar(b_ + Vector((-.006, -.13, -.0420)), b_ + Vector((-.006, .010, .0034)), .010, .014, .003, (-1, 0, .1))), 'black', tailgate)

# Grille: twelve upright chromed bars and the star, over a black grid.
grid = np.array(anchors['grille'])           # rows by height, columns by y
ry, rz = grid[0, :, 1], grid[:, 0, 2]


def skin_x(y, z):
    j = np.clip((y - ry[0]) / (ry[1] - ry[0]), 0, len(ry) - 1.001)
    i = np.clip((z - rz[0]) / (rz[1] - rz[0]), 0, len(rz) - 1.001)
    a, b = int(i), int(j)
    u, v = i - a, j - b
    Q = grid[:, :, 0]
    return float((Q[a, b] * (1 - u) + Q[a + 1, b] * u) * (1 - v) + (Q[a, b + 1] * (1 - u) + Q[a + 1, b + 1] * u) * v)


bars, blades = [], []
for k in range(6):
    for sy in (1, -1):
        y = sy * (.080 + .0610 * k)
        zs = np.linspace(.800, .994, 9)
        face = [Vector((skin_x(y, z) - .010 + .010 * (1 - ((z - .897) / .097) ** 2), y, z)) for z in zs]
        bars.append(sweep(face, superellipse(.0052, .0060, 3, 14), X, scale=end_taper(face, .012, .5)))
        blades.append(sweep([v - X * .026 for v in face], superellipse(.0042, .022, 4, 12), X))
mesh_object('Grille bars', merged(*bars), 'chrome', sharp=60)
mesh_object('Grille blades', merged(*blades), 'gloss', sharp=50)
rows_ = [bar((skin_x(0, z) - .046, -.430, z), (skin_x(0, z) - .046, .430, z), .012, .010, .002) for z in (.830, .873, .917, .961)]
mesh_object('Grille grid', merged(*rows_), 'black')
fine = [bar((2.052, -.43, z), (2.052, .43, z), .004, .0030, .0006) for z in np.arange(.790, 1.006, .0085)] + [bar((2.050, y, .785), (2.050, y, 1.006), .004, .0030, .0006, X) for y in np.arange(-.425, .43, .0170)]
mesh_object('Grille mesh', merged(*fine), 'tooth', smooth=False)
mesh_object('Radiator', rbox((.02, .90, .38), .004, T((2.030, 0, .860))), 'black')
rim_ = [A(a)[0] - X * .001 for a in anchors['grille_rim']]
mesh_object('Grille surround', sweep(rim_, superellipse(.0040, .0050, 3, 12), X, closed=True), 'black', sharp=60)
xs = skin_x(0, .882)
f = axis_frame(Vector((xs + .006, 0, .882)), Vector((1, 0, .10)))
star('Badge front', .1050, f, 'chrome', 'gloss')
mesh_object('Badge front stem', lathe([(.094, -.060), (.096, .002)], 48, f, cap=False), 'black')
mesh_object('Front camera', merged(rbox((.040, .044, .022), .006, T((xs - .012, 0, .9985)), 3), lathe([(0, .004), (.0065, .003), (.0080, 0)], 24, axis_frame(Vector((xs + .008, 0, .9985)), X))), 'gauge')
HEAVY = .02
f = axis_frame(Vector((skin_x(.340, .848) + .006, .340, .848)), X)
mesh_object('Grille badge rule', rbox((.092, .0045, .004), .001, f @ T((-.004, -.012, .001))), 'chrome')
text_object('Grille badge', 'AMG', .021, f @ T((.010, .003, 0)) @ WIDE @ SLANT, 'chrome', .0020)
HEAVY = 0.
a, n = A(anchors['badge_bonnet'])
f = axis_frame(a, n, Vector((1, 0, 0)))
mesh_object('Badge bonnet', lathe([(0, .0022), (.0210, .0022), (.0222, .0034), (.0275, .0034), (.0290, .0010), (.0290, -.002)], 48, f, mats=[1, 0, 0, 0, 0]), ['silver', 'gauge'], bonnet)
star('Badge bonnet star', .0195, f @ T((0, 0, .0022)), 'silver', None, bonnet)
bpy.data.objects['Badge bonnet star'].name = 'Badge bonnet emblem'

# Headlamps: a round clear lens over a ring of light, split at both sides, and the projector unit.
for s, sy in SIDES:
    a, n = A(anchors['lamp'], sy)
    p = Vector((a.x - .010, a.y, a.z))
    f = axis_frame(p, Vector((1, sy * .16, .02)))
    mesh_object('Headlamp bezel ' + s, lathe([(.1085, -.004), (.1075, .0045), (.1040, .0060), (.1025, .0010), (.1025, -.010)], 80, f, cap=False), 'gauge', sharp=60)
    mesh_object('Headlamp housing ' + s, lathe([(.1020, -.004), (.0830, -.012), (.0800, -.030), (.0700, -.055), (0, -.062)], 72, f, cap=False), 'housing', sharp=50)
    halves = []
    for a0 in (5, 185):
        q = [f @ Vector((.0945 * cos(radians(t)), .0945 * sin(radians(t)), -.0030)) for t in np.linspace(a0, a0 + 170, 44)]
        halves.append(sweep(q, superellipse(.0052, .0050, 3, 16), f.to_3x3() @ Z, scale=end_taper(q, .003, .6)))
    mesh_object('Headlamp DRL ' + s, merged(*halves), 'halo', sharp=50)
    mesh_object('Headlamp bridges ' + s, merged(*[rbox((.034, .0090, .010), .002, f @ T((k * .0880, 0, -.004))) for k in (1, -1)]), 'gauge')
    mesh_object('Headlamp carrier ' + s, merged(rbox((.150, .0100, .024), .003, f @ T((0, .004, -.026))), rbox((.052, .030, .020), .006, f @ T((.044, .026, -.030)), 3), rbox((.052, .026, .020), .006, f @ T((-.044, .026, -.030)), 3), rbox((.110, .020, .016), .005, f @ T((0, -.046, -.030)), 3)), 'dish', sharp=40)
    mesh_object('Headlamp reflectors ' + s, merged(*[rbox((.022, .017, .006), .002, f @ T((k * .026, .036, -.0170)) @ R(-12, 'X'), 2) for k in (-2, -1, 1, 2)]), 'flasher', sharp=30)
    c = f @ T((0, .002, -.020))
    mesh_object('Headlamp projector ' + s, lathe([(0, .0200), (.014, .0184), (.0240, .0130), (.0300, .0050), (.0310, -.010)], 48, c), 'projector', sharp=60)
    mesh_object('Headlamp rim ' + s, lathe([(.0310, -.006), (.0340, .0040), (.0365, .0030), (.0370, -.012)], 48, c, cap=False), 'chrome', sharp=60)
    mesh_object('Headlamp lens ' + s, lathe([(0, .0200), (.040, .0180), (.070, .0135), (.092, .0075), (.1015, .0030), (.1025, -.004)], 72, f, cap=False), 'lens', sharp=60)
    mesh_object('Nose sensor ' + s, lathe([(0, .0022), (.0085, .0020), (.0098, .0008), (.0100, -.004)], 28, axis_frame(Vector((skin_x(sy * .505, .905) + .000, sy * .505, .905)), X)), 'gauge')
    # Turn signals: glass houses on the wings.
    q0, n0 = A(anchors['ind'][0], sy)
    q1, n1 = A(anchors['ind'][1], sy)
    mid = Vector((1.8900, sy * .7300, (q0.z + q1.z) / 2 + .004))
    ax = (Vector((q1.x, sy * .7300, q1.z)) - Vector((q0.x, sy * .7300, q0.z))).normalized()
    w_ = (n0 + n1).normalized()
    f = Matrix((ax, w_.cross(ax), w_)).transposed().to_4x4()
    f.translation = mid

    def house(z0, grow, top_, f=f, sy=sy):
        """A block that narrows upwards, its long sides running with the wing."""
        base = [(.112, -.052), (.112, .040), (.070, .060), (-.112, .052), (-.112, -.052)]
        crown = [(.032, -.030), (.032, .026), (.020, .032), (-.046, .030), (-.046, -.030)]

        def build(bm):
            lo_ = [bm.verts.new(f @ Vector((a_ + copysign(grow, a_), sy * (b_ + copysign(grow, b_)), z0))) for a_, b_ in base]
            hi_ = [bm.verts.new(f @ Vector((a_ + copysign(grow, a_) * .6, sy * (b_ + copysign(grow, b_) * .6), top_))) for a_, b_ in crown]
            for i_ in range(5):
                k_ = (i_ + 1) % 5
                bm.faces.new((lo_[i_], lo_[k_], hi_[k_], hi_[i_]))
            bm.faces.new(hi_)
            bm.faces.new(lo_[::-1])
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            bmesh.ops.bevel(bm, geom=list(bm.edges), offset=.004, segments=2, profile=.5, affect='EDGES', clamp_overlap=True)
        return build
    mesh_object('Side indicator base ' + s, house(-.014, .010, .012), 'black', sharp=40)
    mesh_object('Side indicator ' + s, merged(*[rbox((.030, .070 - .004 * abs(k), .020 + .006 * (k == 0)), .003, f @ T((k * .034 - .006, 0, .020)) @ R(8 * k, 'Y'), 2) for k in (-1, 0, 1)]), 'innards', sharp=40)
    mesh_object('Side indicator glass ' + s, house(-.006, .0, .056), 'house', sharp=30)
    # Washer jets on the scuttle.
    a, n = A(anchors['jet'], sy)
    mesh_object('Washer jet ' + s, rbox((.018, .040, .010), .003, T(a + Z * .003) @ R(28, 'Y')), 'black')

# Scuttle: the joint behind the bonnet, the air grille.
v = [Vector(a[:3]) for a in anchors['vent']]
mesh_object('Bonnet vent', merged(*[bar(p_ - X * .022 + Z * .0012, p_ + X * .022 + Z * -.0008, .034, .004, .001) for p_ in v]), 'gauge', bonnet)

# Bumper mouths: diamond mesh in black, two bars across each side intake.
def bumper_x(y, z, table):
    pts = sorted((a[1], a[0]) for a in table)
    return float(np.interp(y, [p_[0] for p_ in pts], [p_[1] for p_ in pts]))


def diamonds(y0, y1, z0, z1, x_of, keep, dy=.0300, dz=.0190):
    """Crossing slanting wires, broken where keep() says they leave the opening."""
    out_ = []
    for sgn in (1, -1):
        for k in range(int((y1 - y0) / dy) + 14):
            a_ = np.array([y0 - .20 + k * dy, z0])
            pts = [a_ + np.array([sgn * dy / 2, dz / 2]) * i_ + (np.array([.20 + (y1 - y0) * 0, 0]) if sgn < 0 else 0) for i_ in range(int((z1 - z0) / dz * 2) + 2)]
            run = []
            for q_ in pts + [None]:
                if q_ is not None and y0 < q_[0] < y1 and q_[1] < z1 and keep(q_[0], q_[1]):
                    run.append(Vector((x_of(q_[0], q_[1]), q_[0], q_[1])))
                else:
                    if len(run) > 1:
                        out_.append(sweep(run, superellipse(.0024, .0060, 4, 8), X))
                    run = []
    return out_


mouth = lambda y, z: bumper_x(y, z, anchors['mouth']) - .030
mesh_object('Intake mesh', merged(*diamonds(-.372, .372, .480, .606, mouth, lambda y, z: abs(y) < .352 + (.606 - z) * .15)), 'wire', smooth=False)
for s, sy in SIDES:
    x_of = lambda y, z: bumper_x(abs(y), z, anchors['side_mouth']) - .034
    zl = lambda y: max(.434, .497 - (y - .520) * 1.0, .431 + (y - .852) * .95)
    wires = diamonds(.524, .905, .434, .610, x_of, lambda y, z: z > zl(y) and not .497 < z < .562)
    if sy < 0:
        def flip(b):
            def build(bm):
                b(bm)
                bmesh.ops.transform(bm, matrix=Matrix.Diagonal((1, -1, 1, 1)), verts=bm.verts)
                bmesh.ops.reverse_faces(bm, faces=bm.faces)
            return build
        wires = [flip(b) for b in wires]
    mesh_object('Side intake mesh ' + s, merged(*wires), 'wire', smooth=False)
    fins_ = []
    for z in (.4975, .5625):
        q = [Vector((x_of(y, z) + .020, sy * y, z)) for y in np.linspace(.528, .900, 12)]
        fins_.append(sweep(q, superellipse(.0055, .0190, 4, 14), X))
    mesh_object('Side intake fins ' + s, merged(*fins_), 'plastic', sharp=50)
    mesh_object('Side intake back ' + s, rbox((.012, .43, .22), .003, T((2.120, sy * .715, .520)) @ R(26 * sy, 'Z')), 'black')
    mesh_object('Side intake sensor ' + s, merged(rbox((.030, .040, .034), .005, T((x_of(.858, .53) + .010, sy * .858, .530)) @ R(-30 * sy, 'Z')), lathe([(0, .0030), (.0090, .0026), (.0100, .000)], 24, axis_frame(Vector((x_of(.858, .53) + .026, sy * .860, .530)), (1, sy * .5, 0)))), 'gauge')
    for i, a in enumerate(anchors['sensors_front']):
        p, n = A(a, sy)
        mesh_object(f'Front sensor {i} {s}', lathe([(0, .0018), (.0095, .0016), (.0108, .0005), (.0110, -.004)], 28, axis_frame(p, n)), 'paint')
    for i, a in enumerate(anchors['sensors_rear']):
        p, n = A(a, sy)
        mesh_object(f'Rear sensor {i} {s}', lathe([(0, .0018), (.0095, .0016), (.0108, .0005), (.0110, -.004)], 28, axis_frame(p, n)), 'paint')
    # Tail lamps: mesh.py cut the lens from the body's own skin.
    load_part('Tail lamp ' + s, sharp=60, swap={'smoke': 'wine', 'lampglass': 'tail_clear'})
mesh_object('Intake back', rbox((.012, .80, .16), .003, T((2.245, 0, .545))), 'black')
sk = [Vector(a[:3]) for a in anchors['fb_low']]
lip = [Vector((v_.x - .045, v_.y, .398)) for v_ in sk]
lip = lip + [Vector((2.225, .545, .372))]
lip = [Vector((v_.x, -v_.y, v_.z)) for v_ in lip[::-1]] + lip[1:]
mesh_object('Front skid plate', sweep(lip, superellipse(.055, .012, 4, 18), Z), 'gloss', sharp=50)
mesh_object('Rear skid plate', merged(slab([Vector((-2.262, a_, b_)) for a_, b_ in ((-.655, .512), (.655, .512), (.740, .452), (-.740, .452))], (-1, 0, -.12), .012, .004), rbox((.30, 1.30, .014), .004, T((-2.110, 0, .458)))), 'plastic', sharp=35)
mesh_object('Tow socket cover', rbox((.012, .034, .100), .004, T((anchors['plate_rear'][0] - .001, .352, .590))), 'gauge')

# Number plates carry the car's name.
p = Vector(anchors['plate_front'][:3])
mesh_object('Plate front rim', rbox((.030, .526, .118), .004, T((p.x - .002, 0, .575))), 'gauge')
HEAVY = .03
text_object('Plate front text', 'AMG G 63', .066, axis_frame(Vector((p.x + .0142, 0, .574)), X) @ WIDE, 'marks')
p = Vector(anchors['plate_rear'][:3])
mesh_object('Plate rear', rbox((.018, .526, .114), .004, T((p.x - .004, -.052, .604))), 'gauge')
text_object('Plate rear text', 'AMG G 63', .066, axis_frame(Vector((p.x - .0142, -.052, .603)), -X) @ WIDE, 'marks')
HEAVY = 0.
for s, sy in SIDES:
    mesh_object('Plate lamp ' + s, rbox((.016, .046, .010), .003, T((p.x - .006, -.052 + sy * .150, .672))), 'lampglass')

# Running boards with bright ribs, black ends rising into the flares, and the exhausts under them.
for s, sy in SIDES:
    path = [Vector((x_, sy * .862, .434)) for x_ in np.linspace(-.80, .77, 20)]
    mesh_object('Side step ' + s, sweep(path, [(-.105, -.026), (.098, -.030), (.108, -.018), (.108, .006), (.098, .018), (-.105, .030)] if sy < 0 else [(-.098, .018), (-.108, .006), (-.108, -.018), (-.098, -.030), (.105, -.026), (.105, .030)], Z), 'plastic', sharp=30)
    ribs = [rbox((1.50, .0105, .0070), .0025, T((-.015, sy * (.820 + .0200 * k), .4600 - .0011 * k)), 2) for k in range(7)]
    mesh_object('Side step ribs ' + s, merged(*ribs, rbox((1.56, .012, .034), .004, T((-.015, sy * .9695, .432)), 2)), 'silver', sharp=40)
    ends = []
    for x0, x1, x2 in ((.755, .850, .890), (-.785, -.875, -.925)):
        def end(bm, x0=x0, x1=x1, x2=x2, sy=sy):
            rows = []
            for y_ in (.760, .952, .972):
                k = 0 if y_ < .96 else .006
                rows.append([bm.verts.new(Vector((a_, sy * y_, b_))) for a_, b_ in ((x0, .403 + k), (x1, .385 + k), (x2, .500), (x2 - copysign(.020, x2), .530 - k), (x0 + copysign(.030, x0), .480 - k), (x0, .466 - k))])
            for r0, r1 in zip(rows[:-1], rows[1:]):
                for i_ in range(6):
                    k_ = (i_ + 1) % 6
                    bm.faces.new((r0[i_], r0[k_], r1[k_], r1[i_]))
            bm.faces.new(rows[0])
            bm.faces.new(rows[-1][::-1])
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        ends.append(end)
    mesh_object('Side step ends ' + s, merged(*ends), 'plastic', sharp=30)
    mesh_object('Side step brackets ' + s, merged(*[bar((q_, sy * .52, .450), (q_, sy * .80, .425), .050, .022, .006) for q_ in (-.55, .02, .55)]), 'under')
    tips = []
    for x_ in (-.722, -.568):
        d = Vector((-.42, sy * .90, -.02)).normalized()
        f = axis_frame(Vector((x_, sy * .915, .327)), d)
        tip = lathe([(.0350, -.140), (.0360, -.010), (.0390, .0000), (.0412, .0008), (.0428, -.0040), (.0428, -.150)], 48, f @ Matrix.Diagonal((1.20, .92, 1, 1)), cap=False)
        tips.append(tip)
    mesh_object('Exhaust tips ' + s, merged(*tips), 'chrome', sharp=50)
    mesh_object('Exhaust tip bores ' + s, merged(*[lathe([(0, -.070), (.0362, -.070)], 32, axis_frame(Vector((x_, sy * .915, .327)), (-.42, sy * .90, -.02)) @ Matrix.Diagonal((1.20, .92, 1, 1))) for x_ in (-.722, -.568)]), 'black')
    pipe = [(-.55, sy * .62, .345), (-.40, sy * .52, .37), (-.05, sy * .40, .38), (.5, sy * .28, .40)]
    mesh_object('Exhaust pipe ' + s, merged(sweep(smooth_path(pipe, 6), superellipse(.030, .030, 2, 18), Z), rbox((.42, .20, .10), .04, T((-.42, sy * .62, .345)), 4)), 'under')

# The fuel flap is on the car's right.
loop = [A(a, -1)[0] + A(a, -1)[1] * .0001 for a in anchors['flap']]
mesh_object('Fuel flap line', sweep(loop, superellipse(.0015, .0007, 2.2, 8), [A(a, -1)[1] for a in anchors['flap']], closed=True), 'seal')

# Door mirrors: rounded heads on a foot that fills the door's front corner.
for s, sy in SIDES:
    door_ = hinges['Door F' + s]
    head = T((.528, sy * 1.000, 1.342)) @ R(-sy * 8, 'Z')

    def shell_(bm, head=head, sy=sy):
        rows = []
        prof = [(-.046, .90), (-.048, .975), (-.040, 1.0), (.000, .985), (.040, .90), (.070, .72), (.086, .48), (.091, .20)]
        for x_, k in prof:
            row = []
            for t in np.linspace(0, 2 * pi, 72, endpoint=False):
                c_, s_ = (copysign(abs(v_) ** .66, v_) for v_ in (cos(t), sin(t)))
                y_ = .1080 * c_
                z_ = (.0820 - .0140 * c_) * s_ + .006 * c_
                row.append(bm.verts.new(head @ Vector((x_ - .020 * max(c_, 0) * k, sy * y_ * k, z_ * k))))
            rows.append(row)
        for r0, r1 in zip(rows[:-1], rows[1:]):
            for k in range(72):
                bm.faces.new((r0[k], r0[k - 1], r1[k - 1], r1[k]))
        bm.faces.new(rows[0])
        bm.faces.new(rows[-1][::-1])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh_object('Mirror ' + s, shell_, 'roof', door_, sharp=40)
    p, n = A(anchors['mirror'], sy)
    foot = corners([(.700, 0, 1.165), (.645, 0, 1.345), (.610, 0, 1.345), (.560, 0, 1.250), (.575, 0, 1.160)], .010)
    mesh_object('Mirror foot ' + s, slab([Vector((a_[0], sy * (.8955 - .150 * max(0, a_[2] - 1.170)), a_[2])) for a_ in foot], (0, sy, .14), .014, .005), 'black', door_, sharp=40)
    arm = smooth_path([Vector((.640, sy * .890, 1.215)), Vector((.610, sy * .930, 1.232)), Vector((.560, sy * .965, 1.262)), Vector((.545, sy * .985, 1.290))], 5)
    mesh_object('Mirror arm ' + s, sweep(arm, superellipse(.018, .040, 3, 20), X, scale=[(1.0, 1.15 - .3 * t) for t in np.linspace(0, 1, len(arm))]), 'black', door_, sharp=50)
    pane = [head @ Vector((-.0480, sy * a_, b_)) for a_, b_ in corners([(-.088, .070), (.080, .056), (.088, -.040), (-.080, -.070)], .030)]
    mesh_object('Mirror glass ' + s, slab(pane, head.to_3x3() @ -X, .0024, .0006), 'reflector', door_, sharp=40)
    strip = [head @ Vector((.0895 * (1 - abs(t) ** 2.8 * .62) - .012 * max(t, 0) + .003, sy * .098 * t, .000 + .005 * t)) for t in np.linspace(-.35, .97, 22)]
    mesh_object('Mirror indicator ' + s, sweep(strip, superellipse(.0045, .0045, 3, 12), Z, scale=end_taper(strip, .012, .3)), 'clear', door_)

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
seals = json.loads((parts / 'seals.json').read_text())
q = seals['screen']
ups = [Vector(a[3:6]) for a in q]
mesh_object('Windscreen seal inner', sweep([Vector(a[7:10]) for a in q], superellipse(1, .0050, 2.6, 12), ups, closed=True, scale=[(a[10], 1) for a in q]), 'seal', sharp=70)

# Rubber surrounds: one clean run from the paint down to the glass, over the edge of each opening.
def surround(name, q, parent=None, sy=1, half=.0046, deep=.0052):
    n = [Vector((a[-3], sy * a[-2], a[-1])) for a in q]
    n, q = n[::2], q[::2]
    mesh_object(name, sweep([Vector((a[0], sy * a[1], a[2])) - n_ * (deep - .0007) for a, n_ in zip(q, n)], superellipse(half, deep, 5, 10), n, closed=True), 'seal', parent, sharp=50)


for sy, s in ((1, 'L'), (-1, 'R')):
    surround('Quarter window surround ' + s, seals['pane_quarter'], None, sy)
    surround('Rear window surround ' + s, seals['pane_rear'], hinges['Door R' + s], sy)
    surround('Front window surround ' + s, seals['pane_front'], hinges['Door F' + s], sy)
surround('Windscreen surround', [a[:3] + a[4:7] for a in seals['screen_rim']])
surround('Tailgate window surround', [a[:3] + a[4:7] for a in seals['backlight']], tailgate)

for key, nm in (('door_front', 'Door seal front'), ('door_rear', 'Door seal rear')):
    for sy, s in ((1, ' L'), (-1, ' R')):
        ups = [Vector((a[3], sy * a[4], a[5])) for a in seals[key]]
        mesh_object(nm + s, sweep([Vector((a[0], sy * a[1], a[2])) for a in seals[key]], superellipse(1, .0026, 3, 12), ups, closed=True, scale=[(a[6], 1) for a in seals[key]]), 'tyre', sharp=60)


# The sliding roof's glass.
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

# Below: ladder frame, axles, skid plate.
rails = []
for sy in (1, -1):
    path = smooth_path([(2.12, sy * .42, .600), (1.75, sy * .42, .600), (1.35, sy * .42, .640), (.92, sy * .43, .480), (.2, sy * .44, .440), (-.80, sy * .44, .450), (-1.12, sy * .46, .640), (-1.70, sy * .46, .640), (-2.08, sy * .46, .600)], 6)
    rails.append(sweep(path, superellipse(.034, .056, 5, 20), (0, 0, 1)))
cross = [bar((x_, -.44, z_), (x_, .44, z_), .070, .060, .010) for x_, z_ in ((2.02, .600), (.72, .460), (-.30, .440), (-.95, .520), (-2.02, .600))]
mesh_object('Chassis frame', merged(*rails, *cross), 'under', sharp=40)
mesh_object('Rear axle', merged(lathe([(.042, -.64), (.042, .64)], 28, axis_frame(Vector((-AXLE_X, 0, .390)), Y), cap=False), lathe([(0, -.13), (.075, -.12), (.130, -.050), (.140, 0), (.130, .050), (.075, .085), (0, .090)], 40, axis_frame(Vector((-AXLE_X, 0, .390)), X))), 'under')
mesh_object('Propeller shafts', merged(lathe([(.030, 0), (.030, .90)], 24, axis_frame(Vector((-1.32, 0, .410)), (1, 0, .02)), cap=False), lathe([(.024, 0), (.024, .95)], 24, axis_frame(Vector((.38, .14, .420)), (1, 0, .02)), cap=False)), 'steelgrey')
mesh_object('Gearbox', merged(rbox((.70, .32, .22), .06, T((.18, 0, .455)), 4), rbox((.28, .46, .18), .06, T((-.28, .06, .440)), 4)), 'steelgrey')
arms = []
for sy in (1, -1):
    for dx in (.20, -.20):
        arms.append(bar((AXLE_X + dx, sy * .36, .340), (AXLE_X + dx * .15, sy * .62, .300), .055, .034, .012))
        arms.append(bar((AXLE_X + dx * .8, sy * .44, .600), (AXLE_X + dx * .1, sy * .62, .580), .040, .026, .010))
    arms.append(lathe([(.045, 0), (.045, .42)], 24, axis_frame(Vector((AXLE_X - .02, sy * .560, .350)), (0, -sy * .15, 1)), cap=False))
    arms.append(bar((-AXLE_X + .06, sy * .52, .390), (-.72, sy * .47, .440), .045, .050, .012))
    arms.append(lathe([(.045, 0), (.052, .03), (.045, .06), (.052, .09), (.045, .12), (.052, .15), (.045, .18), (.040, .22)], 24, axis_frame(Vector((-AXLE_X + .02, sy * .50, .420)), Z), cap=False))
mesh_object('Suspension arms', merged(*arms), 'under')
mesh_object('Skid plate', merged(rbox((.50, .72, .014), .004, T((1.98, 0, .392)) @ R(8, 'Y')), rbox((1.00, .60, .016), .005, T((1.25, 0, .355)))), 'under')

# Cabin: black leather, right-hand drive, two screens under one glass and round vents.
FL = .600
mesh_object('Floor', merged(rbox((1.72, 1.52, .03), .01, T((-.075, 0, FL - .015))), rbox((1.14, 1.16, .03), .01, T((-1.50, 0, .790)))), 'floor')
mesh_object('Rear wheel boxes', merged(*[rbox((1.10, .18, .24), .05, T((-1.45, sy * .620, .950)), 4) for sy in (1, -1)]), 'trim')
for nm, cy in (('Seat L', .40), ('Seat R', -.40)):
    mesh_object(nm + ' cushion', rbox((.52, .44, .14), .05, T((.120, cy, .935)) @ R(-4, 'Y'), 5), 'leather')
    mesh_object(nm + ' bolsters', merged(*[rbox((.48, .085, .13), .040, T((.115, cy + q_ * .225, .960)) @ R(-4, 'Y'), 5) for q_ in (1, -1)]), 'leather')
    mesh_object(nm + ' base', rbox((.44, .40, .26), .02, T((.12, cy, .740))), 'floor')
    back = T((-.205, cy, 1.255)) @ R(-15, 'Y')
    mesh_object(nm + ' back', rbox((.11, .42, .64), .05, back, 5), 'leather')
    mesh_object(nm + ' wings', merged(*[rbox((.15, .080, .52), .038, back @ T((.026, q_ * .215, -.02)), 5) for q_ in (1, -1)]), 'leather')
    mesh_object(nm + ' headrest', rbox((.090, .26, .18), .042, T((-.315, cy, 1.665)) @ R(-10, 'Y'), 5), 'leather')
mesh_object('Rear seat cushion', rbox((.48, 1.30, .14), .05, T((-.710, 0, .945)) @ R(-4, 'Y'), 5), 'leather')
mesh_object('Rear seat back', merged(*[rbox((.11, .43, .60), .045, T((-.990, cy, 1.235)) @ R(-14, 'Y'), 5) for cy in (.435, 0, -.435)]), 'leather')
for nm, cy in (('L', .42), ('R', -.42)):
    mesh_object('Rear headrest ' + nm, rbox((.080, .25, .15), .036, T((-1.095, cy, 1.600)) @ R(-10, 'Y'), 5), 'leather')
mesh_object('Rear seat frame', rbox((.44, 1.20, .26), .02, T((-.73, 0, .740))), 'floor')
mesh_object('Load floor', rbox((.96, 1.12, .014), .005, T((-1.610, 0, .815))), 'floor')

DX = .52
mesh_object('Dashboard', rbox((.32, 1.52, .26), .06, T((DX + .165, 0, 1.115)), 5), 'dash')
mesh_object('Dash top', rbox((.34, 1.46, .05), .02, T((DX + .170, 0, 1.262)), 4), 'dash')
mesh_object('Dash lower', rbox((.24, 1.44, .22), .05, T((DX + .22, 0, .940)), 4), 'dash')
mesh_object('Grab handle', merged(bar((DX - .035, .56, 1.085), (DX - .035, .28, 1.085), .030, .030, .012), bar((DX - .03, .55, 1.085), (DX + .04, .55, 1.085), .026, .026, .008), bar((DX - .03, .29, 1.085), (DX + .04, .29, 1.085), .026, .026, .008)), 'silver')
mesh_object('Dash strip', rbox((.006, .42, .060), .003, T((DX + .008, .440, 1.170))), 'gloss')
mesh_object('Centre stack', merged(rbox((.20, .32, .50), .03, T((DX + .110, 0, 1.000)), 4), rbox((.86, .28, .26), .05, T((.120, 0, .740)), 4), rbox((.30, .24, .10), .035, T((-.080, 0, .905)), 4)), 'dash')
screen_ = T((DX - .010, -.215, 1.318)) @ R(8, 'Y')
mesh_object('Screen glass', rbox((.020, .740, .150), .010, screen_, 4), 'gloss')
mesh_object('Touch screen display', rbox((.0016, .300, .116), .0007, screen_ @ T((-.0108, .190, 0))), 'screen')
mesh_object('Driver display', rbox((.0016, .080, .100), .0007, screen_ @ T((-.0108, -.170, 0))), 'screen')
to_driver = screen_.to_3x3() @ Vector((-1, 0, 0))
for nm, cy, top_, step, unit in (('Tachometer', -.098, 8, 1, 'x1000'), ('Speedometer', -.242, 320, 40, 'km/h')):
    cabin.gauge(globals(), nm, axis_frame(screen_ @ Vector((-.0104, cy, 0)), to_driver), .054, top_, step, bezel='silver', unit=unit)
for i, (cy, cz) in enumerate(((.690, 1.165), (.110, 1.165), (-.110, 1.165), (-.690, 1.165))):
    f = axis_frame(Vector((DX + .004, cy, cz)), (-1, 0, .10))
    mesh_object(f'Vent {i}', merged(lathe([(.046, 0), (.050, .008), (.054, .006), (.055, -.012)], 40, f, cap=False)), 'chrome')
    mesh_object(f'Vent vanes {i}', merged(lathe([(0, .006), (.012, .005), (.013, -.004), (.047, -.004)], 40, f), *[rbox((.034, .004, .008), .001, f @ R(q_, 'Z') @ T((.029, 0, .001)), 1) for q_ in range(0, 360, 45)]), 'gauge')
mesh_object('Climate panel', rbox((.018, .280, .050), .008, T((DX - .002, 0, 1.060)), 3), 'gloss')
mesh_object('Switch row', merged(*[rbox((.016, .032, .022), .003, T((DX - .006, (k - 3) * .038, 1.062)), 2) for k in range(7)]), 'silver')
mesh_object('Diff lock switches', merged(*[rbox((.014, .046, .030), .004, T((DX - .002, (k - 1) * .056, 1.115)), 2) for k in range(3)]), 'gauge')
mesh_object('Clock', lathe([(0, .004), (.026, .004), (.030, .008), (.032, .002), (.032, -.004)], 40, axis_frame(Vector((DX + .000, 0, 1.180)), (-1, 0, .08)), mats=[1, 0, 0, 0]), ['silver', 'gauge'])
steer = axis_frame(Vector((.375, -.40, 1.205)), (-cos(radians(26)), 0, sin(radians(26))))
R_ = .185


def wheel_point(t, flat=.86):
    return steer @ Vector((R_ * cos(t), max(R_ * sin(t), -R_ * flat), 0))


loop = [wheel_point(t) for t in np.linspace(0, 2 * pi, 72, endpoint=False)]
mesh_object('Steering wheel', sweep(loop, superellipse(.0155, .0160, 2.2, 18), steer.to_3x3() @ Vector((0, 0, 1)), closed=True), 'leather')
mesh_object('Steering hub', lathe([(0, .028), (.044, .026), (.058, .018), (.062, .0), (.030, -.030)], 40, steer), 'dash')
star('Steering badge', .0290, steer @ T((0, 0, .0272)), 'silver', None)
for i, (ang, ln, wd) in enumerate(((0, .125, .044), (pi, .125, .044), (-pi / 2, .110, .050))):
    mesh_object(f'Steering spoke {i}', rbox((ln, wd, .014), .006, steer @ Matrix.Rotation(ang, 4, 'Z') @ T((.052 + ln / 2, 0, .004))), 'gauge' if i < 2 else 'silver')
mesh_object('Steering column', lathe([(.028, 0), (.028, .22), (0, .22)], 24, axis_frame(steer @ Vector((0, 0, -.03)), (1, 0, -.45))), 'dash')
for s, sy in SIDES:           # door cards
    for w, x0, x1 in (('F', -.18, .60), ('R', -.86, -.36)):
        d_ = hinges['Door ' + w + s]
        mesh_object(f'Door card {w}{s}', merged(rbox((x1 - x0, .022, .52), .010, T(((x0 + x1) / 2, sy * .822, .900)), 3), rbox(((x1 - x0) * .62, .060, .060), .022, T(((x0 + x1) / 2 - .03, sy * .795, 1.000)), 4)), 'dash', d_)
cabin.fit(globals(), steer, FL, .66, .900, 1.36, .62, -.40, lever=((.100, .040, .945), (.085, .040, 1.020)), mirror=(.395, 0, 1.690), bulkhead=True,
          posts=[((-.270, cy, 1.53), (-.310, cy, 1.64)) for cy in (.40, -.40)])
bpy.context.view_layer.update()
# Camera and rain sensor behind the top of the windscreen.
mesh_object('Screen camera', rbox((.060, .130, .085), .014, T((.462, 0, 1.752)) @ R(-27, 'Y'), 3), 'gauge')
lids.engine(globals(), bonnet, .92, 2.020, .62, .54, 'inline', (.62, .60, .40), 'case', drum=False)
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
report.update(lids.check(globals(), [bonnet, tailgate]))
print('CLEARANCE', json.dumps(report))
(out / 'clearance.json').write_text(json.dumps(report, indent=1))

tris = sum(len(o.data.polygons) for o in car.objects if o.type == 'MESH')
print('TRIANGLES', tris, 'OBJECTS', len(car.objects))
bpy.ops.wm.save_as_mainfile(filepath=str(out / 'g63.blend'))
bpy.ops.export_scene.gltf(filepath=str(out / 'g63.glb'), export_format='GLB', export_apply=True,
                          export_yup=True, export_cameras=False, export_lights=False)
print('saved', out)
