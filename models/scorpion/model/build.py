"""Assemble the Mahindra Scorpio-N in BlenderCLI.

blender model/build.py PARTS_DIR OUT_DIR [decimate_ratio]

Loads the polygonised panels from mesh.py, adds the turned and boxed trim
(wheels, lamps, grille, mirrors, handles, roof rails, side steps, frame, cabin), sets the hinge and
axle pivots, checks door and wheel clearance with bl_shape.sweep, then saves
scorpion.blend and exports scorpion.glb.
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

AXLE_X, AXLE_Z, TRACK_Y = 1.375, (.376, .376), (.803, .803)   # front, rear
AXLE_OFFSET = 0.


for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob)
scene = bpy.context.scene
scene.unit_settings.system = 'METRIC'
car = bpy.data.collections.new('Scorpio-N')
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
    'paint': material('Scorpio paint', (.010, .040, .068), .45, .34, 1.),
    'roof': material('Grained black', (.024, .025, .027), .05, .58),
    'trim': material('Cabin lining', (.22, .20, .175), 0, .8),
    'seal': material('Window rubber', (.014, .014, .016), 0, .62, sheen=.15),
    'chrome': material('Chrome', (.93, .93, .95), 1, .06),
    'black': material('Satin black', (.012, .012, .014), .2, .45),
    'glass': material('Smoked glass', (.010, .014, .015), 0, .03, 0, .88),
    'screen_glass': material('Windscreen glass', (.010, .014, .015), 0, .03, 0, .89),
    'privacy': material('Dark glass', (.010, .014, .015), 0, .03, 0, .88),
    'under': material('Underbody', (.02, .02, .022), 0, .8),
    'tyre': material('Tyre rubber', (.018, .018, .019), 0, .72),
    'wheel': material('Machined alloy', (.78, .79, .81), .55, .30, .3),
    'lens': material('Headlamp cover', (.020, .022, .025), 0, .03, 0, .10, sheen=.5),
    'lampglass': material('Headlamp', (.24, .25, .27), .6, .34, .2, 1, 0, .02),
    'badge': material('Badge metal', (.72, .66, .55), .7, .3),
    'reflector': material('Reflector', (.95, .95, .95), 1, .22),
    'tail': material('Tail lamp ruby', (.25, .004, .005), 0, .22, 0, 1, 0, .10, sheen=.22),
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
    'dish': material('Headlamp dish', (.050, .052, .057), .55, .28),
    'tail_dark': material('Tail lamp lower red', (.17, .005, .005), 0, .12, .5, 1, 0, .06),
    'wine': material('Tail lamp dark red', (.085, .003, .004), 0, .10, .6),
    'housing': material('Headlamp housing', (.010, .010, .012), 0, .38, sheen=.25),
    'projector': material('Projector glass', (.15, .16, .18), .85, .07, 1.),
    'crystal': material('Lamp crystal', (.52, .53, .56), .90, .14, .6),
    'bezel': material('Lamp bezel', (.24, .25, .27), .85, .25),
    'slot': material('Skid slot', (.20, .205, .21), .55, .48),
    'gloss': material('Gloss black', (.008, .008, .009), .1, .16, 1.),
    'flasher': material('Lamp reflector', (.34, .35, .37), .80, .20, .2, 1, 0, .01),
    'cut': material('Lamp cut glass', (.30, .31, .33), .55, .28, .3, 1, 0, .01),
    'drl': material('Daytime lamp', (.90, .93, .96), 0, .18, 0, 1, 0, .25),
    'silver': material('Satin silver', (.55, .56, .58), .85, .30),
    'dusk': material('Bumper silver', (.33, .335, .34), .70, .38),
    'leather': material('Brown leather', (.020, .013, .0100), 0, .65, sheen=.15),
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
    lamp = name.startswith(('Tail lamp', 'Headlamp'))
    if ratio < 1 and len(f) > (3000 if lamp else 20000):
        # Material borders and trim bands keep full resolution so edges stay clean.
        lo_c, hi_c = np.full(len(v), 99), np.full(len(v), -1)
        np.minimum.at(lo_c, f.ravel(), np.repeat(fm, 3))
        np.maximum.at(hi_c, f.ravel(), np.repeat(fm, 3))
        protect = lo_c != hi_c
        if lamp:                                   # an open sheet keeps its outline
            ends = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
            rim_e, times = np.unique(ends, axis=0, return_counts=True)
            protect[rim_e[times == 1].ravel()] = True
        protect |= (m == 3) & (v[:, 2] > (.60 if name == 'Body' else 1.0))   # bright lines; the flat silver plates need it only at their edges
        # So do creases: shut lines, arch lips and lamp cut-outs fold if decimated.
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        owner = np.tile(np.arange(len(f)), 3)
        order = np.lexsort((e[:, 1], e[:, 0]))
        e, owner = e[order], owner[order]
        pair = np.flatnonzero((e[1:] == e[:-1]).all(1))
        crease = (n[owner[pair]] * n[owner[pair + 1]]).sum(1) < .82
        protect[e[pair[crease]].ravel()] = True
        if name == 'Bonnet':                       # nor does the soft fold on either side of its raised panel
            fold = np.interp(v[:, 0], [.80, 1.2, 1.6, 2.1], [.470, .415, .350, .262])
            protect |= np.abs(np.abs(v[:, 1]) - fold - .012) < .034
        if name == 'Body' or name.startswith('Door'):       # nor the sharp shoulder fold
            fold = np.interp(v[:, 0], [-1.95, -1.82, -1.62, -1.48, -1.38, -1.30, -.812, -.279, .165, .75, .875, 1.008, 1.168, 1.353, 1.53, 1.70, 1.81, 1.86],
                             [1.140, 1.082, 1.062, 1.080, 1.108, 1.126, 1.108, 1.088, 1.069, 1.050, 1.057, 1.076, 1.099, 1.105, 1.091, 1.046, .990, .938])
            protect |= (np.abs(v[:, 2] - fold) < .016) & (np.abs(v[:, 1]) > .80)
        if name == 'Body':                         # nor the modelled corners of the bumper and the top of the wing
            ay = np.abs(v[:, 1])
            protect |= (v[:, 0] > 1.75) & (ay > .48) & (v[:, 2] > .46) & (v[:, 2] < .93) & (lo_c == 0)
            protect |= (v[:, 0] > .84) & (v[:, 0] < 1.95) & (ay > .80) & (v[:, 2] > .97) & (v[:, 2] < 1.18) & (lo_c == 0)
            protect |= (v[:, 0] > 1.66) & (v[:, 0] < 1.95) & (ay > .80) & (v[:, 2] > .86) & (v[:, 2] < .98) & (lo_c == 0)
            protect |= (v[:, 0] < -1.72) & (ay > .60) & (v[:, 2] > .66) & (v[:, 2] < 1.45) & (lo_c == 0)       # the rear corner
        # The hidden inner skin needs none of that.
        hidden = lo_c == 1
        hidden &= hi_c == 1
        if name == 'Body':                         # nor do the borders deep inside, nor the edges underneath
            hidden |= (lo_c == 1) & ((hi_c == 2) | (hi_c == 4)) & (v[:, 2] < 1.2)
            hidden |= (lo_c == 4) & (hi_c == 4) & (v[:, 2] < .60) & (np.abs(v[:, 0]) < 1.95)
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
        mod.ratio = min(1, (kept + (len(f) - kept) * ratio * (12 if lamp else 2 if name.endswith('lass') else 2.8 if name.startswith(('Door', 'Bonnet', 'Tailgate', 'Boot')) else 1)) / len(f))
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


# The maker's twin-peaks badge: two facetted wings, drawn in a cell from -1 to 1.
WING = [(1.0, .72), (.07, .06), (.07, -.10), (.33, -.58), (.60, -.58)]


def peaks(size, frame, depth=.004):
    """Badge `size` half wide in the frame's local (x, y), rising along z to a ridge down each wing."""
    def build(bm):
        for sg in (1, -1):
            low = [bm.verts.new(frame @ Vector((sg * a * size, b * size, 0))) for a, b in WING]
            rim_ = [bm.verts.new(frame @ Vector((sg * a * size, b * size, depth * .35))) for a, b in WING]
            top_ = bm.verts.new(frame @ Vector((sg * .42 * size, -.02 * size, depth)))
            for i in range(5):
                j = (i + 1) % 5
                bm.faces.new((low[i], low[j], rim_[j], rim_[i]))
                bm.faces.new((rim_[i], rim_[j], top_))
            bm.faces.new(low[::-1])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return build


# SCORPIO in square strokes, each letter in a 1 x 1 cell, inside an open frame with a red N.
CELLS = {
    'S': [(0, .80, 1, 1), (0, .42, .24, 1), (0, .42, 1, .60), (.76, 0, 1, .60), (0, 0, 1, .20)],
    'C': [(0, 0, .24, 1), (0, .80, 1, 1), (0, 0, 1, .20), (.76, .64, 1, 1), (.76, 0, 1, .34)],
    'O': [(0, 0, .24, 1), (.76, 0, 1, 1), (0, .80, 1, 1), (0, 0, 1, .20)],
    'R': [(0, 0, .24, 1), (0, .80, 1, 1), (.76, .36, 1, 1), (0, .34, 1, .52), (.62, -.22, .86, .42)],
    'P': [(0, 0, .24, 1), (0, .80, 1, 1), (.76, .30, 1, 1), (0, .30, 1, .48)],
    'I': [(.30, 0, .62, 1)],
}


def word_mark(name, frame, width, mat, depth=.0022, box=True, parent=None):
    """The word mark, `width` wide over its frame, centred; local x to the reader's right, y up, z outward."""
    h = width * .118
    w = width * .098
    bits, x_ = [], -width * .455
    for c in 'SCORPIO':
        k = w * (.62 if c == 'I' else 1)
        for a, b_, c_, d_ in CELLS[c]:
            dp = depth * (1 + .06 * (len(bits) % 5))        # overlapping strokes must not share a face
            bits.append(rbox(((c_ - a) * k, (d_ - b_) * h, dp), depth * .2, frame @ T((x_ + (a + c_) / 2 * k, ((b_ + d_) / 2 - .5) * h, dp / 2)), 1))
        x_ += k + width * .014
    t = width * .012
    if box:
        l, r_, u = -width * .5, width * .5, h * .98
        bits += [rbox((width * .84, t, depth), depth * .2, frame @ T((l + width * .42, u, depth / 2)), 1), rbox((width, t, depth), depth * .2, frame @ T((0, -u, depth / 2)), 1),
                 rbox((t, 2 * u, depth), depth * .2, frame @ T((l, 0, depth / 2)), 1), rbox((t, u * 1.0, depth), depth * .2, frame @ T((r_, -u * .5, depth / 2)), 1)]
    ob = mesh_object(name, merged(*bits), mat, parent, sharp=30)
    a, b_ = width * .400, width * .475                # the small red N at the upper right corner
    q0, q1 = -h * .02, h * .80
    n_ = [bar(frame @ Vector(p + (depth / 2,)), frame @ Vector(q + (depth / 2,)), t * .85, depth, depth * .2, frame.to_3x3() @ Z) for p, q in (((a, q0), (a, q1)), ((a, q1), (b_, q0)), ((b_, q0), (b_, q1)))]
    if box:
        n_ += [rbox((width * .15, t, depth), depth * .2, frame @ T((width * .425, h * .98, depth / 2)), 1), rbox((t, h * .9, depth), depth * .2, frame @ T((width * .5, h * .55, depth / 2)), 1)]
    mesh_object(name + ' N', merged(*n_), 'lamp_red', parent, sharp=30)
    return ob


# Panels from the field.
SILVER_AS_SATIN = {'chrome': 'dusk', 'smoke': 'gloss'}
load_part('Body', swap=SILVER_AS_SATIN)
ob = load_part('Glass', sharp=60)
ob.data.materials.append(M['privacy'])           # the last side windows are darkened, as in the brochure
for p in ob.data.polygons:
    if p.center.x < -1.19 and ob.data.materials[p.material_index] == M['glass']:
        p.material_index = len(ob.data.materials) - 1
ob.data.materials.append(M['screen_glass'])
for p in ob.data.polygons:
    if p.center.x > .2 and ob.data.materials[p.material_index] == M['glass']:
        p.material_index = len(ob.data.materials) - 1
bonnet = lids.hang(globals(), 'Bonnet', (.770, 0, 1.240), -46, ['Bonnet'])
# The tailgate swings sideways, hung on the car's right, and takes its glass and spoiler along.
tailgate = lids.hang(globals(), 'Tailgate', (-2.322, -.676, 1.100), 82, ['Tailgate', 'Tailgate glass'], upright=True)
bpy.data.objects['Tailgate glass'].data.materials.clear()
bpy.data.objects['Tailgate glass'].data.materials.append(M['privacy'])
for o in [bpy.data.objects['Tailgate']]:
    for i, m_ in enumerate(o.data.materials):
        if m_ == M['smoke']:
            o.data.materials[i] = M['gloss']
hinges = {}
for name in ('Door FL', 'Door FR', 'Door RL', 'Door RR'):
    front, side = name[5] == 'F', 1 if name.endswith('L') else -1
    x, y, z = anchors['hinge_front' if front else 'hinge_rear'][:3]
    hinge = hinges[name] = empty(name + ' hinge', (x - .004, side * (y + .014), z))
    load_part(name, hinge, swap={'chrome': 'dusk', 'smoke': 'gloss'})
    load_part(name + ' glass', hinge, sharp=60)
    # A straight bright bar over a dished recess, on two feet.
    p, n = A(anchors['handle_front' if front else 'handle_rear'], side)
    f = face_frame(p, n)
    grip = smooth_path([f @ Vector((q, v, .004)) for v, q in ((-.104, .010), (-.092, .0235), (-.055, .029), (0, .030), (.055, .029), (.092, .0235), (.104, .010))], 5)
    mesh_object(name + ' handle', sweep(grip, superellipse(.0065, .0135, 4, 20), (0, 0, 1), scale=end_taper(grip, .012, .6)), 'chrome', hinge, sharp=60)
    mesh_object(name + ' handle feet', merged(*[rbox((.030, .026, .034), .007, f @ T((.006, q * .096, .004)), 3) for q in (1, -1)]), 'paint', hinge)


# Wheels: 255/60 R18 on five-bladed two-tone alloys; mesh.py cut the face from its traced openings.
def tyre_profile(Rt, W):
    r0 = .2540
    h = Rt - r0
    half = [(0, .80), (.08, .90), (.26, .975), (.48, 1.0), (.70, .985), (.85, .945), (.945, .86), (.985, .76), (1.0, .60), (1.0, 0)]
    left = [(r0 + h * a, -W / 2 * b) for a, b in half]
    return left + [(r, -w) for r, w in left[-2::-1]]


def tread(Rt, W, frame):
    """Road tread: two centre ribs with slanted sipes, blocks beside them and plain shoulder blocks."""
    n = 84
    out_ = []
    for i in range(n):
        for w0, wd, ln, ph, skew in ((-.071, .034, .84, .0, 22), (-.026, .044, .92, .45, -26), (.026, .044, .92, .15, -26), (.071, .034, .84, .65, 22)):
            a = 2 * pi * (i + ph) / n
            out_.append(rbox((2 * pi * Rt / n * ln, wd, .009), .0010, frame @ Matrix.Rotation(a, 4, 'Z') @ T((Rt - .0046, 0, w0)) @ R(90, 'Y') @ R(90, 'Z') @ R(90, 'Z') @ R(skew, 'Z'), 1))
        for sg in (1, -1):
            a = 2 * pi * (i + (.52 if sg > 0 else .02)) / n
            out_.append(rbox((.028, 2 * pi * Rt / n * .90, .007), .0008, frame @ Matrix.Rotation(a, 4, 'Z') @ T((Rt - .0130, 0, sg * (W / 2 - .0170))) @ R(sg * 58, 'Y'), 1))
    return merged(*out_)


def side_text(name, body, size, r, frame, mid, mat, parent, depth=.0016, w=0., spread=1.):
    """Raised letters round the tyre's outer wall, centred on the angle mid."""
    items = []
    k = len(body)
    for i, c in enumerate(body):
        a = mid - (i - (k - 1) / 2) * size * .92 * spread / r
        items.append((c, size, frame @ Matrix.Rotation(a, 4, 'Z') @ T((r, 0, w)) @ R(-90, 'Z')))
    return cabin.glyphs(globals(), name, items, mat, depth, parent)


FACE = .032          # how far the wheel's face stands out from the middle of the tyre
barrel = [(.2505, -.105), (.2590, -.107), (.2590, -.098), (.2480, -.090), (.2370, -.050), (.2340, .000), (.2360, .050), (.2440, .078), (.2530, .088), (.2590, .0880), (.2590, .080), (.2530, .076)]
RT, WT = .3810, .255
M['steelgrey'] = material('Cast metal', (.10, .10, .105), .6, .5)
M['rimgrey'] = material('Wheel dark grey', (.060, .061, .064), .55, .36, .4)
shared = {}
for name, sx, sy in (('FL', 1, 1), ('FR', 1, -1), ('RL', -1, 1), ('RR', -1, -1)):
    e = 0 if sx > 0 else 1
    axle = empty('Axle ' + name, (sx * AXLE_X, sy * TRACK_Y[e], AXLE_Z[e]))
    frame = axis_frame(axle.location, (0, sy, 0), (0, 0, 1))
    rim = frame @ T((0, 0, FACE))
    mesh_object('Tyre ' + name, lathe(tyre_profile(RT - .0050, WT), 160, frame, cap=False), 'tyre', axle, sharp=50)
    for key, make, at in (('Tyre tread ', lambda: mesh_object('Tyre tread FL', tread(RT, WT, Matrix()), 'tyre', None, sharp=30), frame),
                          ('Wheel face ', lambda: load_part('Wheel', None, 40, {'chrome': 'wheel', 'black': 'rimgrey'}), rim)):
        if key not in shared:
            ob = make()
            ob.name, shared[key] = key + name, ob.data
            ob.parent, ob.matrix_parent_inverse = axle, axle.matrix_world.inverted()
        else:
            ob = link(bpy.data.objects.new(key + name, shared[key]), axle)
        ob.matrix_world = at
    side_text('Tyre lettering ' + name, 'HIGHWAY', .024, .3170, frame, pi / 2, 'under', axle, .0018, WT / 2 - .0014, 1.05)
    mesh_object('Wheel rim ' + name, lathe(barrel, 96, frame, cap=False), 'rimgrey', axle)
    mesh_object('Wheel lip ' + name, lathe([(.2470, .0480), (.2530, .0600), (.2595, .0620), (.2625, .0580), (.2630, .046)], 96, rim, cap=False), 'rimgrey', axle)
    mesh_object('Wheel hub ' + name, lathe([(0, .0520), (.028, .0515), (.0330, .0490), (.0350, .0430), (.0355, .026)], 60, rim), 'gloss', axle)
    mesh_object('Wheel badge ' + name, peaks(.0230, rim @ T((0, 0, .0516)), .0026), 'silver', axle, smooth=False)
    nuts = []
    for k in range(5):
        f = rim @ Matrix.Rotation(2 * pi * k / 5 + radians(44), 4, 'Z') @ T((.0535, 0, 0))
        nuts.append(lathe([(0, .0510), (.0060, .0500), (.0092, .0460), (.0100, .036), (.0100, .020)], 6, f))
    mesh_object('Wheel nuts ' + name, merged(*nuts), 'silver', axle)
    disc = .165 if not e else .150
    mesh_object('Brake ' + name, lathe([(0, .012), (.080, .012), (.086, .002), (disc, .002), (disc, -.018), (0, -.018)], 72, frame), 'disc', axle)

# The nose: everything on it is placed on the surface mesh.py measured, at a given depth below it.
grid = np.array(anchors['grille'])           # rows by height, columns by y
ry, rz = grid[0, :, 1], grid[:, 0, 2]
GX = grid[:, :, 0]


def skin_x(y, z):
    j = np.clip((y - ry[0]) / (ry[1] - ry[0]), 0, len(ry) - 1.001)
    i = np.clip((z - rz[0]) / (rz[1] - rz[0]), 0, len(rz) - 1.001)
    a, b = int(i), int(j)
    u, v = i - a, j - b
    return float((GX[a, b] * (1 - u) + GX[a + 1, b] * u) * (1 - v) + (GX[a, b + 1] * (1 - u) + GX[a + 1, b + 1] * u) * v)


def nose(y, z, depth=0.):
    """A point `depth` under the nose's surface, and the surface's outward normal there."""
    e, y = .012, max(-.888, min(.888, y))
    n = Vector((1, -(skin_x(y + e, z) - skin_x(y - e, z)) / (2 * e), -(skin_x(y, z + e) - skin_x(y, z - e)) / (2 * e))).normalized()
    return Vector((skin_x(y, z), y, z)) - n * depth, n


def on_nose(pts, depth, sub=0, closed=False):
    """A run of (y, z) laid on the nose: points and normals, optionally smoothed first."""
    q = [Vector((0, a, b)) for a, b in pts]
    q = smooth_path(q, sub, closed) if sub else q
    r = [nose(p.y, p.z, depth) for p in q]
    return [a for a, _ in r], [b for _, b in r]


def sheet(points, normals, thick, bevel=.0012):
    """A curved plate over a closed run of points, each pushed out along its own normal."""
    def build(bm):
        top = [bm.verts.new(p + n * thick) for p, n in zip(points, normals)]
        low = [bm.verts.new(p - n * .003) for p, n in zip(points, normals)]
        k = len(points)
        c = bm.verts.new(sum(((p + n * thick) for p, n in zip(points, normals)), Vector()) / k)
        for i in range(k):
            bm.faces.new((c, top[i], top[(i + 1) % k]))
            bm.faces.new((top[i], top[(i + 1) % k], low[(i + 1) % k], low[i]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return build


def flat_corners(pts, r, n=6):
    return [(q[1], q[2]) for q in corners([(0, a, b) for a, b in pts], r, n)]


# Grille: seven dark slats, six bright slanted uprights, a chrome bar above and the badge in its black shield.
slats = []
for z, w in ((1.022, .440), (.985, .458), (.945, .453), (.905, .448), (.865, .405)):
    p, _ = on_nose([(y, z) for y in np.linspace(-w, w, 41)], .034)
    slats.append(sweep(p, superellipse(.0070, .016, 3, 14), X))
mesh_object('Grille slats', merged(*slats), 'tooth', sharp=50)
bars = []
for sy in (1, -1):
    for y0, y1, z1 in ((.398, .372, .838), (.268, .250, .824), (.140, .124, .822)):
        path = [(sy * (y0 + .020), 1.036), (sy * (y0 + .010), 1.024), (sy * (y0 + .001), 1.008), (sy * (y0 * .72 + y1 * .28), .965), (sy * (y0 * .35 + y1 * .65), .905), (sy * y1, z1)]
        p, n = on_nose(path, .010, 5)
        bars.append(sweep(p, superellipse(.0085, .0085, 2.8, 16), n, scale=[(1.25 - .55 * t, 1.1 - .3 * t) for t in np.linspace(0, 1, len(p))]))
mesh_object('Grille bars', merged(*bars), 'chrome', sharp=50)
rim_ = [Vector(p[:3]) for p in anchors['grille_rim']]
mesh_object('Grille surround', sweep([p - X * .004 for p in rim_], superellipse(.0050, .0070, 3, 12), (1, 0, 0), closed=True), 'gloss', sharp=60)
p, n = on_nose([(-.436, .867), (-.420, .853), (-.368, .8125), (-.340, .8075), (0, .8060), (.340, .8075), (.368, .8125), (.420, .853), (.436, .867)], -.0005, 4)
mesh_object('Grille lower trim', sweep(p, superellipse(.0032, .0030, 2.6, 12), n, scale=end_taper(p, .03, .3)), 'chrome', sharp=60)
p, n = [Vector(q[:3]) for q in anchors['bright']], [Vector(q[3:6]) for q in anchors['bright']]
half_ = [.0165 - .0110 * max(0, (abs(q.y) - .40) / .115) for q in p]
mesh_object('Grille chrome bar', sweep([a_ - b_ * .001 for a_, b_ in zip(p, n)], superellipse(1, 1, 3.2, 20), n, scale=[(h, .0075) for h in half_]), 'chrome', sharp=60)
mesh_object('Radiator', rbox((.02, .86, .34), .004, T((2.080, 0, .890))), 'black')
c, n = nose(0, .975, -.004)
f = axis_frame(c, n)
shield = [(-.066, .058), (.066, .058), (.034, -.052), (.026, -.075), (-.026, -.075), (-.034, -.052)]
mesh_object('Badge shield', slab([f @ Vector((a_, b_, -.018)) for a_, b_ in shield], n, .018, .003), 'gauge', sharp=35)
mesh_object('Badge front', peaks(.060, f @ T((0, .006, .0002)), .010), 'chrome', smooth=False)
mesh_object('Front camera', lathe([(0, .0040), (.0050, .0032), (.0066, 0), (.0070, -.004)], 24, f @ T((0, -.062, .001))), 'gloss')


def honeycomb(bm, cell=.0290, wide=1.90, wall=.0042, back=.016, deep=.012):
    """Wide hexagonal openings in a sheet that follows the bumper, behind the lower intake."""
    pz = cell + wall
    pyy = pz * wide
    for r in range(6):
        z = .574 + r * pz * .866
        for k in range(-14, 15):
            y = (k + (r % 2) / 2) * pyy
            w = .462 - (z - .576) * .70
            if abs(y) > w + .02 or abs(y) < .128 or z > .705:
                continue
            c_, n_ = nose(y, z, back)
            ring = []
            for rad, d_ in ((cell * .5774, 0), (pz * .5774 * 1.01, 0), (cell * .5774, deep)):
                at = [(rad * wide * cos(radians(60 * q + 30)), rad * sin(radians(60 * q + 30))) for q in range(6)]
                ring.append([bm.verts.new(c_ - n_ * d_ + Vector((-(n_.y * a_ + n_.z * b_) / n_.x, a_, b_))) for a_, b_ in at])
            for q in range(6):
                p_ = (q + 1) % 6
                bm.faces.new((ring[0][q], ring[0][p_], ring[1][p_], ring[1][q])[::-1])
                bm.faces.new((ring[0][p_], ring[0][q], ring[2][q], ring[2][p_])[::-1])


mesh_object('Intake mesh', honeycomb, 'tooth', smooth=False)
p, n = on_nose(flat_corners([(-.140, .6930), (.140, .6930), (.140, .5810), (-.140, .5810)], .010), .024)
mesh_object('Radar cover', sheet(p, n, .010), 'gauge', sharp=40)
mesh_object('Intake back', rbox((.012, .90, .13), .004, T((2.110, 0, .637))), 'black')
for i, y in enumerate((-.43, 0, .43)):         # three shallow slots in the silver skid plate
    c = Vector((skin_x(y, .400) - .014, y, .363))
    mesh_object(f'Skid slot {i}', prism([(-.112, .015), (.112, .015), (.094, -.015), (-.094, -.015)], .016, T(c + X * .0135) @ R(-14, 'Y'), .003), 'slot', sharp=40)

# Front lamps. Each has two square barrels in bright rings over a bent light guide, a ribbed strip along its foot and a bright brow.
for s, sy in SIDES:
    load_part('Headlamp back ' + s, sharp=60, swap={'smoke': 'housing'})
    load_part('Headlamp lens ' + s, sharp=60, swap={'glass': 'lens'})
    rings, cups, guide = [], [], []
    for (cy, cz, hy, hz), nm in (((.7940, 1.0020, .0540, .0470), 'outer'), ((.6370, .9930, .0590, .0510), 'inner')):
        square = lambda k, sq=.36, dy=0., cy=cy, cz=cz, hy=hy, hz=hz: [(sy * (cy + dy + k * hy * copysign(abs(cos(t)) ** sq, cos(t))), cz + k * hz * copysign(abs(sin(t)) ** sq, sin(t))) for t in np.linspace(0, 2 * pi, 64, endpoint=False)]

        def cup(bm, rows):
            v_ = [[bm.verts.new(q) for q in r] for r in rows]
            for r0, r1 in zip(v_, v_[1:]):
                for i in range(64):
                    bm.faces.new((r0[i], r0[i - 1], r1[i - 1], r1[i]))
            return v_
        p, n = on_nose(square(1.), .018)
        rings.append(sweep(p, superellipse(.0030, .0042, 3, 12), n, closed=True))      # a slim squarish frame
        if nm == 'outer':
            # A small round projector, set towards the outside, at the bottom of a square faceted cup.
            rows = [on_nose(square(.95), .019)[0], on_nose(square(.80, .42), .034)[0], on_nose(square(.52, .62, .006), .056)[0]]
            cups.append(lambda bm, rows=rows: cup(bm, rows) and None)
            c, n = nose(sy * (cy + .006), cz, .050)
            f = axis_frame(c, (n + X * 1.3).normalized())
            r_ = .0215
            mesh_object('Headlamp projector outer ' + s, lathe([(0, .0130), (r_ * .45, .0115), (r_ * .78, .0072), (r_, .0010), (r_, -.012)], 44, f), 'projector')
            mesh_object('Headlamp shroud outer ' + s, lathe([(r_ + .0004, -.010), (r_ + .0010, .0030), (r_ + .0034, .0040), (r_ + .0060, .0010), (r_ + .0066, -.012)], 48, f, cap=False), 'dish')
        else:
            # The inner lamp is one square cut-glass block that fills its frame.
            rows = [on_nose(square(k, sq_), d_)[0] for k, sq_, d_ in ((.90, .36, .034), (.86, .38, .0285), (.70, .42, .0245), (.40, .55, .0220))]

            def block(bm, rows=rows):
                v_ = cup(bm, rows)
                bm.faces.new(v_[-1])
                bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            mesh_object('Headlamp projector inner ' + s, block, 'crystal', sharp=60)
            rows = [on_nose(square(.95), .019)[0], on_nose(square(.90), .036)[0]]
            cups.append(lambda bm, rows=rows: cup(bm, rows) and None)
            ribs_ = []
            for k in range(5):                    # upright flutes in the glass
                p, n = on_nose([(sy * (cy + (k - 2) * .0165), cz + q * .036) for q in (-1, -.5, 0, .5, 1)], .0240)
                ribs_.append(sweep(p, superellipse(.0011, .0016, 2, 8), n, scale=end_taper(p, .012, .3)))
            mesh_object('Headlamp flutes ' + s, merged(*ribs_), 'crystal')
        # The light line: a thin L under each unit, square at its inner foot, hooked round the outer side.
        run = [(sy * (cy + a * hy), cz + b * hz) for a, b in ((-1.10, .10), (-1.36, -.62), (-1.32, -1.10), (-1.22, -1.24), (-1.06, -1.29), (-.30, -1.31)) + (((.40, -1.27), (.74, -1.10), (.98, -.78), (1.12, -.36), (1.16, .06), (1.22, .15), (1.40, .16)) if nm == 'outer' else ((.62, -1.29), (.94, -1.12), (1.10, -.80), (1.15, -.40), (1.15, .06), (1.17, .14), (1.27, .16)))]
        q_ = []
        for u_, w_ in zip(run[:-1], run[1:]):
            q_ += [(u_[0] + (w_[0] - u_[0]) * t, u_[1] + (w_[1] - u_[1]) * t) for t in (0, .34, .67)]
        p, n = on_nose(q_ + [run[-1]], .0165)
        guide.append(sweep(p, superellipse(.0024, .0034, 3, 10), n, scale=end_taper(p, .006, .5)))
    mesh_object('Headlamp rings ' + s, merged(*rings), 'bezel', sharp=50)
    mesh_object('Headlamp cups ' + s, merged(*cups), 'dish', sharp=40)
    mesh_object('Headlamp guide ' + s, merged(*guide), 'drl', sharp=50)
    # Indicator: a long, finely divided strip on the lower edge, tapering outwards.
    a_ = [(sy * y, z) for y, z in zip(np.linspace(.850, .618, 13), np.linspace(.9330, .8890, 13))]
    cells = []
    for k, (q, w) in enumerate(zip(a_[:-1], a_[1:])):
        c, n = nose((q[0] + w[0]) / 2, (q[1] + w[1]) / 2 + .004, .0135)
        g_ = face_frame(c, n, Vector((0, sy * .19, 1)))
        cells.append(rbox((.005, .0265, .0050 + .0045 * k / 11), .0012, g_, 2))
    mesh_object('Headlamp indicator ' + s, merged(*cells), 'flasher', sharp=40)
    p, n = on_nose([(sy * y, z) for y, z in ((.880, 1.0540), (.860, 1.0610), (.800, 1.0650), (.700, 1.0620), (.600, 1.0560), (.548, 1.0515))], .010, 6)
    mesh_object('Headlamp brow ' + s, sweep(p, superellipse(.0050, .0035, 3, 12), n, scale=end_taper(p, .06, .2)), 'silver', sharp=50)
    fins = []
    for k in range(7):                       # ribbed reflector beside the grille
        p, n = on_nose([(sy * .556, 1.036 - k * .0115), (sy * .533, 1.0335 - k * .0115)], .018)
        fins.append(sweep(p, superellipse(.0030, .0030, 2.4, 10), n))
    mesh_object('Headlamp fins ' + s, merged(*fins), 'dish', sharp=50)
    # Fog lamp bay: a glossy black plate, a square C of light and the projector in its bright trapezium.
    plate_ = flat_corners([(sy * a, b) for a, b in ((.808, .716), (.742, .716), (.596, .686), (.576, .660), (.636, .536), (.658, .526), (.778, .534), (.808, .562))], .012)
    p, n = on_nose(plate_, .027)
    mesh_object('Fog lamp plate ' + s, sheet(p, n, .003), 'gauge', sharp=40)
    q = [Vector(a[:3]) for a in anchors['drl_fog']]
    path = smooth_path([(0, v.y, v.z) for v in q], 2)
    p, n = on_nose([(sy * v.y, v.z) for v in path], .012)
    mesh_object('Daytime lamp ' + s, sweep(p, superellipse(.0078, .0070, 3.4, 16), n, scale=end_taper(p, .012, .4)), 'drl', sharp=50)
    p, n = on_nose(flat_corners([(sy * a, b) for a, b in ((.722, .690), (.600, .676), (.592, .652), (.612, .626), (.676, .626))], .004), .020)
    mesh_object('Fog lamp housing ' + s, sheet(p, n, .006), 'cut', sharp=35)
    c, n = nose(sy * .645, .653, .0125)
    f = axis_frame(c, (n + X * 1.2).normalized())
    mesh_object('Fog lamp ' + s, lathe([(0, .0125), (.0085, .0110), (.0150, .0070), (.0185, .0015), (.0185, -.006)], 36, f), 'projector')
    mesh_object('Fog lamp ring ' + s, lathe([(.0190, -.006), (.0195, .0025), (.0225, .0035), (.0240, .0010), (.0245, -.006)], 40, f, cap=False), 'dish')
    c, n = nose(sy * .690, .572, .0235)
    mesh_object('Front sensor ' + s, lathe([(0, .0020), (.0065, .0018), (.0075, .0006), (.0078, -.003)], 24, axis_frame(c, n)), 'rib')
    # Tail lamps were cut out of the body's own skin, so they sit flush.
    load_part('Tail lamp glass ' + s, sharp=60, swap={'smoke': 'wine'})
    load_part('Tail lamp ' + s, sharp=60, swap={'smoke': 'wine'})
    load_part('Tail lamp brake ' + s, sharp=60, swap={'tail': 'tail_dark'})
    load_part('Tail lamp bar ' + s, sharp=60, swap={'lampglass': 'tail_clear'})
    bpy.data.objects['Tail lamp bar ' + s].data.materials.clear()
    bpy.data.objects['Tail lamp bar ' + s].data.materials.append(M['tail_clear'])
    # Reversing lamp and red reflector in the bumper's foot.
    (a, n), (b_, m_) = (A(q, sy) for q in anchors['foot'])

    def foot(y, z, d, a=a, b_=b_, n=n, sy=sy):
        """A point at (y, z), y counted outwards, d under the bumper's surface."""
        t = (abs(a.y) - y) / (abs(a.y) - abs(b_.y))
        return Vector((a.x + (b_.x - a.x) * t, sy * y, z)) - n * d
    lamp_ = flat_corners([(.704, .592), (.583, .5885), (.583, .505), (.688, .501), (.698, .514)], .005)
    red_ = flat_corners([(.578, .5885), (.527, .5885), (.534, .5065), (.578, .5050)], .005)
    mesh_object('Reversing lamp ' + s, slab([foot(y, z, .013) for y, z in lamp_], n, .009, .002), 'tail_clear', sharp=40)
    mesh_object('Reversing lamp ribs ' + s, merged(*[bar(foot(.590, z, .0035), foot(.690, z, .0035), .0022, .002, .0006, n) for z in np.linspace(.520, .578, 5)]), 'tail_clear')
    mesh_object('Reflector ' + s, slab([foot(y, z, .013) for y, z in red_], n, .009, .002), 'lamp_red', sharp=40)

# Rear bumper: a bright line that bends round the lamps, and the plate lamps, handle and badges of the tailgate.
p, n = [Vector(q[:3]) for q in anchors['chrome_rear']], [Vector(q[3:6]) for q in anchors['chrome_rear']]
mesh_object('Rear bumper trim', sweep([a_ + b_ * .0005 for a_, b_ in zip(p, n)], superellipse(.0058, .0050, 2.6, 14), n, scale=end_taper(p, .03, .2)), 'chrome', sharp=60)
(a, n) = A(anchors['gate_handle'])
f = face_frame(a, n)
grip = smooth_path([f @ Vector((q, v, .004)) for v, q in ((-.104, .006), (-.092, .0190), (-.055, .0245), (0, .0255), (.055, .0245), (.092, .0190), (.104, .006))], 5)
mesh_object('Tailgate handle', sweep(grip, superellipse(.0065, .0125, 4, 20), (0, 0, 1), scale=end_taper(grip, .012, .6)), 'chrome', tailgate, sharp=60)
mesh_object('Tailgate handle feet', merged(*[rbox((.028, .026, .032), .007, f @ T((.004, q * .096, .004)), 3) for q in (1, -1)]), 'paint', tailgate)
(a, n) = A(anchors['badge_rear'])
mesh_object('Badge rear', peaks(.055, axis_frame(a, n), .008), 'chrome', tailgate, smooth=False)
q = [A(v) for v in anchors['name']]
c, n = (q[0][0] + q[-1][0]) / 2, (q[0][1] + q[-1][1]).normalized()
word_mark('Badge name', axis_frame(c + n * .0030, n), .205, 'marks', .0026, parent=tailgate)
q = [A(v) for v in anchors['explor']]
HEAVY = .015
LEAN = Matrix(((1.55, .22, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)))
items = []
for i, ch in enumerate('4XPLOR'):
    t = (i + .5) / 6 * (len(q) - 1)
    k = int(t)
    pp = q[k][0].lerp(q[k + 1][0], t - k)
    nn = q[k][1].lerp(q[k + 1][1], t - k).normalized()
    items.append((ch, .042 if i else .050, axis_frame(pp, nn) @ LEAN))
ob = cabin.glyphs(globals(), 'Badge drive', items, 'silver', .0020)
lids.ride(tailgate, 'Badge drive')
HEAVY = 0.
a, n = A(anchors['stop'])
mesh_object('High stop lamp', rbox((.014, .300, .0125), .004, face_frame(a - X * .001, n)), 'tail', tailgate)
for i, (a, s) in enumerate(zip(anchors['plate_lamps'], 'LR')):
    mesh_object('Plate lamp ' + s, rbox((.016, .040, .010), .003, T(Vector(a[:3]) + Vector((-.004, 0, .006)))), 'lampglass', tailgate)
a, n = A(anchors['camera_rear'])
mesh_object('Rear camera', merged(rbox((.022, .032, .020), .005, T(a + Vector((-.002, 0, .006)))), lathe([(0, .0040), (.0050, .0032), (.0066, 0), (.0070, -.004)], 24, axis_frame(a + Vector((-.0125, 0, .002)), (-1, 0, -.6)))), 'gauge', tailgate)

# Number plates, black with the car's name in place of a registration.
px = max(skin_x(y, z) for y in (-.24, -.12, 0, .12, .24) for z in (.430, .555)) + .001
mesh_object('Plate front rim', rbox((.030, .515, .138), .005, T((px - .010, 0, .4950))), 'gauge')
mesh_object('Plate front', rbox((.004, .500, .122), .0019, T((px + .0060, 0, .4950))), 'gloss')
word_mark('Plate front text', axis_frame(Vector((px + .0080, 0, .4950)), X), .400, 'marks', .0014)
a, n = A(anchors['plate_rear'])
f, g_ = axis_frame(a, n), face_frame(a, n)
mesh_object('Plate rear rim', rbox((.022, .512, .122), .004, g_ @ T((-.002, 0, 0))), 'gauge', tailgate)
mesh_object('Plate rear', rbox((.004, .498, .108), .0019, g_ @ T((.0105, 0, 0))), 'gloss', tailgate)
word_mark('Plate rear text', f @ T((0, 0, .0126)), .390, 'marks', .0014, parent=tailgate)


# The bright strip under the side glass, cut at the shut lines so each door carries its own piece.
def ribbon(low, up, sy):
    def make(bm):
        rows = []
        for a_, b_ in zip(low, up):
            row = []
            for t, h in ((0, -.005), (0, .0006), (.12, .0026), (.5, .0036), (.88, .0026), (1, .0006), (1, -.005)):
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


rail_ = [A(q) for q in anchors['rails'][0]]
rail_x = np.array([p.x for p, _ in rail_])[::-1]
rail_z = np.array([p.z for p, _ in rail_])[::-1]
roof_at = lambda x_: float(np.interp(x_, rail_x, rail_z))
for s, sy in SIDES:
    for key, holder in (('front', hinges['Door F' + s]), ('rear', hinges['Door R' + s]), ('body', None)):
        mesh_object(f'Belt trim {key} {s}', ribbon(*anchors['belt'][key], sy), 'chrome', holder, sharp=40)
    # Roof rail: a broad front foot, a long flat bow and a thin tail that comes back down to the roof.
    path = smooth_path([(x_, sy * y_, roof_at(x_) + h) for x_, y_, h in ((.140, .598, .002), (.070, .598, .024), (-.040, .597, .042), (-.200, .596, .050), (-.500, .594, .046), (-.900, .592, .043), (-1.300, .588, .036), (-1.560, .584, .022), (-1.690, .581, .003))], 6)
    wide = np.interp([p.x for p in path], [-1.69, -1.4, -.2, .02, .14], [.55, .85, 1., 1.35, 1.1])
    mesh_object('Roof rail ' + s, sweep(path, superellipse(.0165, .0135, 3.4, 18), (0, 0, 1), scale=[(float(w), float(.6 + .4 * w)) for w in wide]), 'dusk', sharp=60)
    feet = []
    for x_, ln in ((.040, .130), (-1.560, .110)):
        z_ = roof_at(x_)
        feet.append(rbox((ln, .017, .048 if x_ < 0 else .036), .006, T((x_, sy * (.594 if x_ > -1 else .584), z_ + (.012 if x_ > -1.2 else .001))), 3))
    mesh_object('Roof rail feet ' + s, merged(*feet), 'black')
    # Side step: a flat board with a ribbed top, its ends cut back, on three brackets.
    st = [(-.905, .345), (-.850, .325), (-.500, .324), (.300, .324), (.880, .326), (.955, .338)]
    path = smooth_path([(q_[0], sy * .868, q_[1]) for q_ in st], 4)
    mesh_object('Side step ' + s, sweep(path, superellipse(.090, .0175, 5, 28), (0, 0, 1), scale=end_taper(path, .05, .55)), 'roof', sharp=40)
    mesh_object('Side step tread ' + s, merged(*[rbox((1.62, .0045, .0040), .0015, T((.02, sy * (.838 + .0165 * j), .3425)), 1) for j in range(7)]), 'rib')
    mesh_object('Side step edge ' + s, rbox((1.70, .004, .010), .0015, T((.02, sy * .9575, .3260))), 'gauge')
    mesh_object('Side step brackets ' + s, merged(*[bar((q_, sy * .52, .400), (q_, sy * .80, .318), .055, .022, .006) for q_ in (-.70, .02, .74)]), 'under')
    # Air deflector ahead of each front wheel.
    mesh_object('Wheel deflector ' + s, rbox((.012, .230, .085), .004, T((1.880, sy * .705, .262)) @ R(-8, 'Y')), 'roof')

# Door mirrors: a body-coloured shell on a black foot, a bright strip with the indicator along its lower edge.
for s, sy in SIDES:
    door_ = hinges['Door F' + s]
    p, n = A(anchors['mirror'], sy)
    head = T((.452, sy * .9980, 1.3400)) @ R(-sy * 7, 'Z')

    def shell_(z0, z1, grow=0., head=head, sy=sy):
        """The upper or lower part of a rounded box, flat behind and bowed in front."""
        def build(bm):
            rows = []
            for v in np.linspace(z0, z1, 15):
                k = (1 - abs(v) ** 3.4) ** (1 / 3.4) if abs(v) < 1 else 0.
                row = []
                for t in np.linspace(0, 2 * pi, 56, endpoint=False):
                    c_, s_ = (copysign(abs(q_) ** .62, q_) for q_ in (cos(t), sin(t)))
                    x_ = (.078 if c_ > 0 else .058) * c_ * (k if c_ > 0 else 1) * (1 - .22 * max(0, s_) ** 2 * (c_ > 0))
                    y_ = (.1090 + grow) * s_ * (.25 + .75 * k)
                    row.append(bm.verts.new(head @ Vector((x_ + grow * c_, sy * y_, .0900 * v + .010 * s_ * k))))
                rows.append(row)
            for r0, r1 in zip(rows[:-1], rows[1:]):
                for k in range(56):
                    bm.faces.new((r0[k], r0[k - 1], r1[k - 1], r1[k]))
            bm.faces.new(rows[0])
            bm.faces.new(rows[-1][::-1])
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        return build
    mesh_object('Mirror ' + s, shell_(-.62, .995), 'paint', door_, sharp=50)
    mesh_object('Mirror foot shell ' + s, shell_(-.995, -.62, -.002), 'gauge', door_, sharp=50)
    strip = []
    for t in np.linspace(.02 * pi, .40 * pi, 20):
        c_, s_ = (copysign(abs(q_) ** .62, q_) for q_ in (cos(t), sin(t)))
        k = (1 - .60 ** 3.4) ** (1 / 3.4)
        strip.append(head @ Vector((.078 * c_ * k * (1 - .22 * max(0, s_) ** 2), sy * .1090 * s_ * (.25 + .75 * k), .0900 * -.60 + .010 * s_ * k)))
    mesh_object('Mirror indicator ' + s, sweep(strip, superellipse(.0050, .0060, 3, 12), (0, 0, 1), scale=end_taper(strip, .012, .3)), 'clear', door_)
    arm = smooth_path([p - n * .012 + Vector((.010, 0, -.004)), p + n * .020 + Vector((-.030, 0, .004)), Vector((.545, sy * .905, 1.262)), Vector((.480, sy * .955, 1.272))], 6)
    mesh_object('Mirror arm ' + s, sweep(arm, superellipse(.046, .0125, 3, 24), (0, 0, 1), scale=[(1.25 - .45 * t, 1.1) for t in np.linspace(0, 1, len(arm))]), 'gauge', door_, sharp=50)
    pane = [head @ Vector((-.0585, sy * a_, b_)) for a_, b_ in corners([(-.088, .066), (.094, .068), (.096, -.050), (-.084, -.052)], .024)]
    mesh_object('Mirror glass ' + s, slab([Vector(q_) for q_ in pane], head.to_3x3() @ -X, .0026, .0006), 'reflector', door_, sharp=40)

# Wipers, parked across the screen's foot, and one on the rear glass.
for i, (pv, bl) in enumerate(zip(anchors['wiper'], anchors['blade'])):
    n = Vector(pv[0][3:6])
    pts = [Vector(p[:3]) + Vector(p[3:6]) * .012 for p in bl]
    a, b_ = Vector(pv[0][:3]) + n * .014, pts[2] + Vector(bl[2][3:6]) * .011
    mesh_object(f'Wiper pivot {i}', lathe([(.021, -.022), (.020, .0), (.014, .010), (0, .012)], 28, axis_frame(a, n)), 'black')
    knee = a.lerp(b_, .28) + n * .010
    mesh_object(f'Wiper arm {i}', merged(bar(a + n * .006, knee, .017, .009, .003, n), bar(knee, b_, .011, .007, .002, (n + X).normalized())), 'black')
    ups = [Vector(bl[min(4, k // 6)][3:6]) for k in range(25)]
    pts = smooth_path(pts, 6)
    mesh_object(f'Wiper blade {i}', sweep(pts, superellipse(.0055, .0085, 3, 12), ups, scale=end_taper(pts, .02)), 'tyre')
(a, n), (t_, _) = (A(q) for q in anchors['rear_wiper'])
bl = smooth_path([Vector(p[:3]) + Vector(p[3:6]) * .012 for p in anchors['rear_blade']], 6)
mid = bl[len(bl) // 2] + n * .010
mesh_object('Rear wiper pivot', lathe([(.024, -.012), (.024, .010), (.017, .018), (0, .020)], 32, axis_frame(a, n)), 'black')
mesh_object('Rear wiper arm', bar(a + n * .012, mid, .020, .010, .003, n), 'black')
mesh_object('Rear wiper blade', sweep(bl, superellipse(.0050, .0080, 3, 12), n, scale=end_taper(bl, .03)), 'tyre')

# Shark-fin aerial, the split in the roof glass and the fixed windows' seals.
a = Vector(anchors['antenna'][:3])


def fin(bm):
    rows = []
    for t in np.linspace(0, 1, 11):                 # from the foot to the tip
        x0, x1 = .092 - .098 * t ** 1.25, -.082 - .010 * t
        w = .026 * (1 - t) ** .7 + .0024
        rows.append([bm.verts.new(a + Vector(((x0 + x1) / 2 + (x0 - x1) / 2 * cos(q_), w * copysign(abs(sin(q_)) ** .8, sin(q_)), -.008 + .080 * t))) for q_ in np.linspace(0, 2 * pi, 28, endpoint=False)])
    for r0, r1 in zip(rows[:-1], rows[1:]):
        for i in range(28):
            bm.faces.new((r0[i], r0[(i + 1) % 28], r1[(i + 1) % 28], r1[i]))
    bm.faces.new(rows[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)


mesh_object('Aerial fin', fin, 'gloss', sharp=60)
q = anchors['sky_split']
mesh_object('Roof glass split', sweep([Vector(p[:3]) for p in q], superellipse(.0060, .0012, 2.6, 10), [Vector(p[3:6]) for p in q]), 'seal')
seals = json.loads((parts / 'seals.json').read_text())
# A rubber strip behind each door gap, so no light comes through; between the doors it is the door pillar.
for key, nm in (('door_front', 'Door seal front'), ('door_rear', 'Door seal rear')):
    for sy, s in ((1, ' L'), (-1, ' R')):
        ups = [Vector((a[3], sy * a[4], a[5])) for a in seals[key]]
        mesh_object(nm + s, sweep([Vector((a[0], sy * a[1], a[2])) for a in seals[key]], superellipse(1, .0026, 3, 12), ups, closed=True, scale=[(a[6], 1) for a in seals[key]]), 'tyre', sharp=60)
q = seals['screen']
mesh_object('Windscreen seal inner', sweep([Vector(a[7:10]) for a in q], superellipse(1, .0050, 2.6, 12), [Vector(a[3:6]) for a in q], closed=True, scale=[(a[10], 1) for a in q]), 'seal', sharp=70)

# Below: ladder frame, coil-sprung rear axle, front arms, shafts, exhaust and tank.
rails = []
for sy in (1, -1):
    path = smooth_path([(1.900, sy * .420, .520), (1.60, sy * .420, .560), (1.20, sy * .425, .600), (.80, sy * .430, .440), (.2, sy * .440, .395), (-.76, sy * .440, .400), (-1.12, sy * .450, .570), (-1.62, sy * .450, .590), (-2.080, sy * .450, .520)], 6)
    rails.append(sweep(path, superellipse(.034, .056, 5, 20), (0, 0, 1)))
cross = [bar((x_, -.44, z_), (x_, .44, z_), .070, .060, .010) for x_, z_ in ((1.86, .525), (.60, .420), (-.30, .395), (-.90, .455), (-2.05, .525))]
mesh_object('Chassis frame', merged(*rails, *cross), 'under', sharp=40)
mesh_object('Rear axle', merged(lathe([(.040, -.62), (.040, .62)], 28, axis_frame(Vector((-AXLE_X, 0, .376)), Y), cap=False), lathe([(0, -.125), (.070, -.115), (.125, -.050), (.135, 0), (.125, .050), (.070, .080), (0, .085)], 40, axis_frame(Vector((-AXLE_X, .0, .376)), (-1, 0, 0)))), 'under')
mesh_object('Propeller shafts', merged(lathe([(.030, 0), (.030, .86)], 24, axis_frame(Vector((-1.25, 0, .390)), (1, 0, .02)), cap=False), lathe([(.022, 0), (.022, .86)], 24, axis_frame(Vector((.40, .14, .390)), (1, 0, .0)), cap=False)), 'steelgrey')
mesh_object('Gearbox', merged(rbox((.66, .30, .24), .06, T((.20, 0, .440)), 4), rbox((.26, .44, .18), .06, T((-.26, .06, .420)), 4)), 'steelgrey')
mesh_object('Front differential', merged(lathe([(0, -.11), (.07, -.10), (.105, -.03), (.105, .03), (.07, .10), (0, .11)], 36, axis_frame(Vector((AXLE_X, 0, .376)), X)), *[lathe([(.020, 0), (.020, .52)], 20, axis_frame(Vector((AXLE_X, sy * .10, .376)), (0, sy, 0)), cap=False) for sy in (1, -1)]), 'under')
arms = []
for sy in (1, -1):
    for dx in (.16, -.16):
        arms.append(bar((AXLE_X + dx, sy * .36, .325), (AXLE_X + dx * .15, sy * .665, .285), .055, .034, .012))
        arms.append(bar((AXLE_X + dx * .8, sy * .44, .560), (AXLE_X + dx * .1, sy * .660, .545), .040, .026, .010))
    arms.append(lathe([(.034, 0), (.034, .40)], 24, axis_frame(Vector((AXLE_X - .02, sy * .610, .335)), (0, -sy * .22, 1)), cap=False))
    arms.append(bar((-AXLE_X + .06, sy * .53, .376), (-.72, sy * .48, .410), .045, .050, .012))
    arms.append(lathe([(.045, 0), (.052, .03), (.045, .06), (.052, .09), (.045, .12), (.052, .15), (.045, .18), (.040, .20)], 24, axis_frame(Vector((-AXLE_X + .02, sy * .48, .400)), Z), cap=False))
    arms.append(lathe([(.026, 0), (.026, .20), (.018, .20), (.018, .36)], 20, axis_frame(Vector((-1.53, sy * .57, .350)), (0, -sy * .12, 1)), cap=False))
mesh_object('Suspension arms', merged(*arms), 'under')
mesh_object('Sump guard', rbox((.90, .60, .014), .005, T((1.400, 0, .300)) @ R(-2, 'Y')), 'under')
mesh_object('Fuel tank', rbox((.62, .34, .20), .05, T((-.52, .20, .440)), 4), 'under')
mesh_object('Exhaust', merged(sweep(smooth_path([(-.10, -.30, .370), (-.80, -.32, .38), (-1.12, -.36, .53), (-1.60, -.36, .53), (-1.85, -.40, .44), (-2.10, -.44, .372), (-2.200, -.45, .352)], 6), superellipse(.026, .026, 2, 20), (0, 0, 1)), rbox((.44, .17, .15), .06, T((-.60, -.30, .400)), 4)), 'steelgrey')

# Cabin: brown and black leather with a pale lining, right-hand drive, three rows, after the brochure's photographs.
FL = .470
mesh_object('Floor', merged(rbox((1.59, 1.46, .03), .01, T((-.165, 0, FL - .015))), rbox((1.22, 1.16, .03), .01, T((-1.565, 0, FL + .190))), rbox((.03, 1.16, .22), .01, T((-.965, 0, FL + .09)))), 'floor')


def seat(tag, x_, cy, z_, w, tilt=-16, tall=.62, arm=None, head=True, deep=.50):
    """A leather seat: brown centre panels between black bolsters, with its head restraint."""
    mesh_object(tag + ' cushion', merged(rbox((deep, w * .66, .125), .05, T((x_, cy, z_)) @ R(-5, 'Y'), 5), rbox((.10, w * .66, .130), .05, T((x_ + deep / 2 - .055, cy, z_ - .002)), 5)), 'leather')
    mesh_object(tag + ' bolsters', merged(*[rbox((deep * .97, w * .20, .135), .045, T((x_, cy + q_ * w * .405, z_ + .006)) @ R(-5, 'Y'), 5) for q_ in (1, -1)]), 'leather')
    back = T((x_ - deep / 2 - .055, cy, z_ + .315)) @ R(tilt, 'Y')
    mesh_object(tag + ' back', rbox((.105, w * .64, tall), .05, back, 5), 'leather')
    mesh_object(tag + ' wings', merged(*[rbox((.135, w * .20, tall * .88), .045, back @ T((.014, q_ * w * .40, -.02)), 5) for q_ in (1, -1)], rbox((.060, w * .92, tall * .98), .028, back @ T((-.040, 0, 0)), 4)), 'dash')
    if head:
        top_ = back @ Vector((-.004, 0, tall / 2 + .115))
        mesh_object(tag + ' headrest', rbox((.095, .255, .175), .042, T(top_) @ R(tilt * .5, 'Y'), 5), 'dash')
        mesh_object(tag + ' headrest pad', rbox((.020, .165, .120), .009, T(top_) @ R(tilt * .5, 'Y') @ T((.0430, 0, 0)), 4), 'leather')
        POSTS.append((tuple(back @ Vector((-.004, 0, tall / 2 - .03))), tuple(top_)))


POSTS = []
for nm, cy in (('Seat L', .400), ('Seat R', -.400)):
    seat(nm, -.030, cy, .800, .54)
    mesh_object(nm + ' base', merged(rbox((.46, .40, .20), .02, T((-.03, cy, .600))), *[rbox((.40, .045, .115), .02, T((-.05, cy + q_ * .250, .735)), 3) for q_ in (1, -1)]), 'dash')
seat('Second seat L', -.850, .345, .800, .60, tall=.60)
seat('Second seat R', -.850, -.345, .800, .60, tall=.60)
mesh_object('Second seat middle', merged(rbox((.46, .13, .110), .04, T((-.850, 0, .800)) @ R(-5, 'Y'), 4), rbox((.095, .13, .55), .04, T((-1.155, 0, 1.105)) @ R(-16, 'Y'), 4)), 'leather')
mesh_object('Second seat base', rbox((.40, 1.10, .24), .02, T((-.87, 0, .610))), 'dash')
seat('Third seat L', -1.600, .285, .865, .50, tilt=-10, tall=.46, deep=.40)
seat('Third seat R', -1.600, -.285, .865, .50, tilt=-10, tall=.46, deep=.40)
mesh_object('Third seat base', rbox((.36, .98, .14), .02, T((-1.62, 0, .735))), 'dash')
mesh_object('Rear wheel boxes', merged(*[rbox((.98, .06, .30), .025, T((-1.40, sy * .582, .84)), 4) for sy in (1, -1)]), 'dash')

# Dashboard: brown board, wide screen in the middle over a stack held by two bright struts.
DX = .52
mesh_object('Dashboard', rbox((.32, 1.44, .22), .06, T((DX + .22, 0, 1.030)), 5), 'dash')
mesh_object('Dash top', rbox((.36, 1.44, .06), .025, T((DX + .22, 0, 1.150)), 5), 'dash')
mesh_object('Dash board', rbox((.030, .520, .135), .014, T((DX + .056, .390, 1.060)), 4), 'leather')
mesh_object('Dash board right', rbox((.030, .110, .150), .014, T((DX + .056, -.655, 1.060)), 4), 'leather')
mesh_object('Dash lower', rbox((.24, 1.40, .24), .06, T((DX + .22, 0, .850)), 4), 'dash')
mesh_object('Glove box', rbox((.012, .36, .150), .012, T((DX + .098, .380, .880)), 3), 'gauge')
mesh_object('Centre stack', merged(rbox((.22, .28, .50), .03, T((DX + .150, 0, .880)), 4), rbox((.86, .25, .26), .04, T((.090, 0, .610)), 4)), 'dash')
mesh_object('Stack struts', merged(*[sweep(smooth_path([(DX + .034, sy * .172, 1.110), (DX + .028, sy * .158, 1.000), (DX + .020, sy * .142, .880), (DX - .040, sy * .136, .770)], 5), superellipse(.0120, .0085, 3, 14), X) for sy in (1, -1)]), 'silver', sharp=50)
mesh_object('Screen housing', rbox((.034, .320, .196), .012, T((DX + .024, 0, 1.178)) @ R(6, 'Y'), 4), 'gloss')
mesh_object('Touch screen display', rbox((.0016, .290, .128), .0007, T((DX + .024, 0, 1.178)) @ R(6, 'Y') @ T((-.0178, 0, .020))), 'screen')
mesh_object('Screen keys', merged(lathe([(0, .0080), (.0085, .0075), (.0095, 0)], 24, axis_frame(T((DX + .024, 0, 1.178)) @ R(6, 'Y') @ Vector((-.017, 0, -.070)), -X)), *[rbox((.003, .012, .007), .001, T((DX + .024, 0, 1.178)) @ R(6, 'Y') @ T((-.0175, k * .034, -.070)), 1) for k in (-3, -2, -1, 1, 2, 3)]), 'rib')
vents = [rbox((.012, .125, .005), .0015, T((DX + .030, sy * .072, 1.018 + k * .015)), 1) for sy in (1, -1) for k in range(4)]
vents += [rbox((.012, .005, .105), .0015, T((DX + .038, cy + k * .013, 1.060)), 1) for cy in (.665, -.665) for k in (-1.5, -.5, .5, 1.5)]
mesh_object('Vents', merged(*vents), 'gauge')
mesh_object('Vent frames', merged(*[sweep([(DX + .036, cy + a_, 1.060 + b_) for a_, b_ in flat_corners([(.032, .062), (-.032, .062), (-.032, -.062), (.032, -.062)], .012)], superellipse(.0030, .0040, 2.6, 10), X, closed=True) for cy in (.665, -.665)]), 'silver')
mesh_object('Climate panel', rbox((.018, .250, .060), .008, T((DX + .030, 0, .948)), 3), 'gloss')
mesh_object('Climate knobs', merged(*[lathe([(0, .020), (.017, .019), (.020, .004), (.021, 0)], 32, axis_frame(Vector((DX + .022, sy * .096, .948)), -X)) for sy in (1, -1)]), 'silver')
mesh_object('Switch row', merged(*[rbox((.014, .030, .020), .003, T((DX + .028, (k - 2.5) * .036, .890)), 2) for k in range(6)]), 'gauge')
mesh_object('Console plate', rbox((.30, .190, .012), .005, T((.290, 0, .7440)), 3), 'gloss')
mesh_object('Console knob', merged(lathe([(0, .030), (.022, .028), (.026, .010), (.028, 0)], 32, T((.185, -.055, .749)))), 'silver')
mesh_object('Armrest', rbox((.36, .235, .10), .035, T((-.130, 0, .800)), 5), 'leather')
base = Vector((.335, .030, .748))
mesh_object('Gear selector', merged(sweep(smooth_path([base, base + Vector((-.004, 0, .05)), base + Vector((-.012, 0, .095))], 4), superellipse(.011, .009, 2.4, 14), Y), lathe([(.014, 0), (.024, .012), (.026, .040), (.020, .062), (0, .068)], 28, T(base + Vector((-.012, 0, .080))))), 'bakelite')
steer = axis_frame(Vector((.385, -.400, 1.070)), (-cos(radians(24)), 0, sin(radians(24))))
R_ = .188


def wheel_point(t, flat=.86):
    return steer @ Vector((R_ * cos(t), max(R_ * sin(t), -R_ * flat), 0))


loop = [wheel_point(t) for t in np.linspace(0, 2 * pi, 72, endpoint=False)]
mesh_object('Steering wheel', sweep(loop, superellipse(.0150, .0160, 2.2, 18), steer.to_3x3() @ Vector((0, 0, 1)), closed=True), 'bakelite')
mesh_object('Steering hub', merged(rbox((.150, .118, .044), .020, steer @ T((0, -.006, .006)), 4), lathe([(0, .020), (.045, .018), (.050, .0), (.030, -.030)], 32, steer)), 'dash')
mesh_object('Steering badge', peaks(.026, steer @ T((0, .004, .0282)), .0030), 'silver', smooth=False)
for i, (ang, ln, wd) in enumerate(((0, .118, .050), (pi, .118, .050))):
    mesh_object(f'Steering spoke {i}', rbox((ln, wd, .014), .006, steer @ Matrix.Rotation(ang, 4, 'Z') @ T((.062 + ln / 2, 0, .004))), 'dash')
mesh_object('Steering spoke 2', merged(*[bar(steer @ Vector((sg * .050, -.060, .002)), steer @ Vector((sg * .036, -.158, .000)), .012, .012, .004, steer.to_3x3() @ Z) for sg in (1, -1)]), 'silver')
mesh_object('Steering keys', merged(*[rbox((.052, .034, .005), .002, steer @ T((sg * .108, .002, .0130)), 2) for sg in (1, -1)]), 'gauge')
mesh_object('Steering column', lathe([(.026, 0), (.026, .22), (0, .22)], 24, axis_frame(steer @ Vector((0, 0, -.03)), (1, 0, -.45))), 'dash')
pod = T((.545, -.400, 1.168)) @ R(12, 'Y')
mesh_object('Instrument hood', sweep([pod @ Vector((.0, .172 * copysign(abs(cos(t)) ** .5, cos(t)), -.030 + .092 * abs(sin(t)) ** .5)) for t in np.linspace(0, pi, 30)], superellipse(.055, .010, 4, 16), X), 'dash', sharp=50)
mesh_object('Instrument pod', rbox((.08, .335, .120), .028, pod @ T((.045, 0, -.004)), 5), 'dash')
to_driver = pod.to_3x3() @ Vector((-1, 0, 0))
for nm, cy, top_, step, unit in (('Speedometer', .102, 200, 40, 'km/h'), ('Tachometer', -.102, 6, 1, 'x1000')):
    cabin.gauge(globals(), nm, axis_frame(pod @ Vector((.0040, cy, -.004)), to_driver), .048, top_, step, bezel='needle', unit=unit)
mesh_object('Driver display', rbox((.003, .100, .092), .0014, pod @ T((.0040, 0, -.004))), 'screen')
mesh_object('Pillar handles', merged(*[sweep(smooth_path([(.640, sy * .720, 1.300), (.585, sy * .695, 1.345), (.500, sy * .675, 1.430), (.440, sy * .665, 1.500), (.425, sy * .690, 1.525)], 5), superellipse(.012, .012, 2.4, 14), X) for sy in (1, -1)]), 'trim')
mesh_object('Roof console', rbox((.20, .190, .035), .014, T((.170, 0, 1.690)) @ R(8, 'Y'), 4), 'trim')
for s, sy in SIDES:           # door cards: brown panel, black arm rest and a bright pull
    for key, x0, x1, xp in (('F', -.215, .745, .30), ('R', -.835, -.335, -.560)):
        d_ = hinges['Door ' + key + s]
        xm, ln = (x0 + x1) / 2, x1 - x0
        mesh_object(f'Door card {key}{s}', rbox((ln, .022, .60), .010, T((xm, sy * .800, .860)), 3), 'dash', d_)
        mesh_object(f'Door panel {key}{s}', rbox((ln * .80, .016, .165), .010, T((xm - .01, sy * .787, 1.050)), 3), 'leather', d_)
        mesh_object(f'Door armrest {key}{s}', rbox((ln * .62, .070, .060), .024, T((xm - .06, sy * .768, .925)), 4), 'leather', d_)
        mesh_object(f'Door pull {key}{s}', sweep(smooth_path([(xp + .02, sy * .782, 1.075), (xp + .005, sy * .752, 1.045), (xp - .005, sy * .748, .960), (xp - .02, sy * .760, .900)], 5), superellipse(.0095, .0080, 2.8, 14), X), 'silver', d_)
cabin.fit(globals(), steer, FL, .600, .890, 1.40, .66, -.400, mirror=(.285, 0, 1.655), bulkhead=True, posts=POSTS)
bpy.context.view_layer.update()
lids.ride(tailgate, 'Rear wiper*')
lids.engine(globals(), bonnet, .930, 1.900, .50, .50, 'inline', (.50, .44, .42), 'case', drum=False)
bpy.context.view_layer.update()


def stretch(x):
    """Both ends were traced a little short; ahead of the front arches and behind the rear ones all grows to the published length."""
    ease = lambda t: np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1))
    return x + .036 * ease((x - 1.86) / .22) - .030 * ease((-1.90 - x) / .20)


placed = {}
for o in car.objects:
    if o.type == 'MESH' and len(o.data.vertices):
        q = np.empty(len(o.data.vertices) * 3)
        o.data.vertices.foreach_get('co', q)
        w_ = np.array(o.matrix_world)
        placed[o.name] = q.reshape(-1, 3) @ w_[:3, :3].T + w_[:3, 3]
for o in car.objects:
    if o.type == 'EMPTY' and abs(o.matrix_world.translation.x) > 1.86:
        w_ = o.matrix_world.copy()
        w_.translation.x = float(stretch(w_.translation.x))
        o.matrix_world = w_
        bpy.context.view_layer.update()
for name, q in placed.items():
    o = bpy.data.objects[name]
    if np.abs(q[:, 0]).max() > 1.86:
        q[:, 0] = stretch(q[:, 0])
        w_ = np.array(o.matrix_world.inverted())
        if o.data.users > 1:
            o.data = o.data.copy()
        o.data.vertices.foreach_set('co', (q @ w_[:3, :3].T + w_[:3, 3]).ravel())
        o.data.update()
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
bpy.ops.wm.save_as_mainfile(filepath=str(out / 'scorpion.blend'))
bpy.ops.export_scene.gltf(filepath=str(out / 'scorpion.glb'), export_format='GLB', export_apply=True,
                          export_yup=True, export_cameras=False, export_lights=False)
print('saved', out)
