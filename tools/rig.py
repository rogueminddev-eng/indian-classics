"""Turn one finished vehicle into a working one: lamps, lights, pivots, animation clips and collision hulls.

    blender -b --python tools/rig.py -- ID SOURCE.blend OUTDIR

Writes OUTDIR/ID.blend, ID.fbx, ID-raw.glb, ID-collision-raw.glb and ID-rig.json. tools/rig.sh runs this and then
rig-pack.mjs, which makes the web, light and collision GLB files. The source .blend is only read.
Nothing here moves or reshapes a visible part: at rest the result looks the same as the source.
What differs between vehicles is in rig_vehicles.py. Names and clips are explained in docs/USING.md.
"""
import json
import logging
import re
import sys
from math import asin, atan, cos, degrees, pi, radians, sin, tan
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rig_vehicles import VEHICLES  # noqa: E402

FPS = 30
BLINK = 22            # frames in one flash: 1.36 a second, inside the legal 1 to 2
CAR_LOCK = 36         # widest front-wheel angle tried on a car, degrees
DOOR = 62


def planckian(k):
    """Linear sRGB of a black body, brightest channel 1."""
    x = (-.2661239e9 / k**3 - .2343589e6 / k**2 + .8776956e3 / k + .179910) if k <= 4000 else \
        (-3.0258469e9 / k**3 + 2.1070379e6 / k**2 + .2226347e3 / k + .240390)
    y = (-.9549476 * x**3 - 1.37418593 * x**2 + 2.09137015 * x - .16748867) if k <= 4000 else \
        (3.0817580 * x**3 - 5.8733867 * x**2 + 3.75112997 * x - .37001483)
    X, Z = x / y, (1 - x - y) / y
    rgb = np.clip([3.2406 * X - 1.5372 - .4986 * Z, -.9689 * X + 1.8758 + .0415 * Z, .0557 * X - .2040 + 1.0570 * Z], 0, None)
    return tuple(float(v) for v in rgb / rgb.max())


AMBER, RED = (1., .20, .002), (1., .012, .004)

# kind: function, colour, glow for a bulb and for LEDs, stand-off (mm), spread pattern, light source
# light: (type, real candela for a bulb and for LEDs, half angle, tilt down), angles in degrees
KINDS = {
    'low': ('low_beam', 'white', 7, 9, 2.0, 'bulb', ('SPOT', 9000, 15000, 36, 4)),
    'high': ('high_beam', 'white', 15, 20, 2.6, 'bulb', ('SPOT', 20000, 32000, 15, .5)),
    'city': ('position', 'white', 2.5, 3, .4, 'core', None),
    'bulb': ('position', 'white', 3, 3, .4, None, None),
    'position': ('position', 'white', 2.2, 3, .5, 'soft', None),
    'pilot': ('position', 'amber', 1.8, 2, .5, 'soft', None),
    'drl': ('position', 'white', 3, 4.5, .5, None, None),
    'ring': ('position', 'amber', 2, 2.4, .5, None, None),
    'fog': ('front_fog', 'white', 5, 5, .6, 'bulb', None),
    'tail': ('tail', 'red', 1.0, 1.1, .5, 'soft', None),
    'brake': ('brake', 'red', 1.9, 2.0, .9, 'soft', ('POINT', 40, 40, 180, 0)),
    'indicator': ('indicator', 'amber', 1.7, 1.8, .6, 'soft', None),
    'reverse': ('reverse', 'white', 3.4, 3.4, .6, 'soft', ('SPOT', 250, 250, 60, 8)),
    'plate': ('number_plate', 'white', 2.5, 2.5, .4, None, ('POINT', 3, 3, 180, 0)),
    'dialface': ('instruments', 'white', .5, .5, .25, None, None),
    'window': ('instruments', 'white', .9, .9, .15, None, None),
    'dial': ('instruments', 'white', 1, 1.1, .1, None, None),
}
# Real lamps are far brighter than an ordinary viewer's scene. These suit a scene lit at about 1.
SUGGESTED = {'low_beam': 45, 'high_beam': 90, 'brake': .8, 'reverse': 5, 'number_plate': .015}

logging.disable(logging.INFO)
args = sys.argv[sys.argv.index('--') + 1:]
ID, SRC, OUT = args[0], args[1], Path(args[2])
OUT.mkdir(parents=True, exist_ok=True)
V = VEHICLES[ID]
CAR = V['kind'] == 'car'
bpy.ops.wm.open_mainfile(filepath=SRC)
scene = bpy.context.scene
scene.render.fps, scene.render.fps_base = FPS, 1
report = {'id': ID, 'kind': V['kind'], 'warnings': [], 'moving': {}}
objects = bpy.data.objects
warn = lambda s: (report['warnings'].append(s), print('WARN', s))


def free(n):
    """A plain name no other object has. Blender would add a dot and a number, and dots get lost in some programs."""
    k, m = 2, n
    while m in objects:
        m, k = f'{n}_{k}', k + 1
    return m


def safe(n):
    n = re.sub(r'\W+', '_', n).strip('_')
    # Godot turns nodes whose names end in these words into physics bodies.
    return n + '_part' if re.search(r'_(col|occ|wheel|vehicle|rigid|loop|cycle|navmesh|noimp)$', n, re.I) else n


def world_of(o):
    return np.array(o.matrix_world)


def points(o, m=None):
    a = np.empty(len(o.data.vertices) * 3)
    o.data.vertices.foreach_get('co', a)
    m = world_of(o) if m is None else m
    return a.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]


def claim(name, me=None):
    """The documented nodes keep their names: a part of the model that has one of them is renamed."""
    part = objects.get(name)
    if part and part != me:
        part.name = free(name + '_part')
        warn(f'{name} is a name this step needs, so that part is now {part.name}')
        if name in W:
            W[part.name] = W.pop(name)
    return name


def empty(name, matrix, parent=None, size=.1, show='PLAIN_AXES'):
    o = objects.new(claim(name), None)
    o.empty_display_size, o.empty_display_type = size, show
    scene.collection.objects.link(o)
    o.rotation_mode = 'QUATERNION'
    place(o, matrix, parent)
    return o


W = {}                                         # world matrix of every node, by name


def place(o, matrix, parent):
    o.parent = parent
    o.matrix_parent_inverse = Matrix()
    o.matrix_basis = (W[parent.name].inverted() if parent else Matrix()) @ matrix
    W[o.name] = matrix.copy()


# --- Tidy the tree: one root, plain names, no hidden offsets -------------------------------------------------------
bpy.context.view_layer.update()
for o in list(objects):
    if o.type in ('CURVE', 'FONT', 'SURFACE', 'META') or (o.type == 'MESH' and o.modifiers):
        # Text, curves and modifiers become plain meshes that look the same.
        me = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get()))
        name, m, par, col, kids = o.name, o.matrix_world.copy(), o.parent, o.users_collection[0], [(c, c.matrix_world.copy()) for c in o.children]
        objects.remove(o)
        o = objects.new(name, me)
        col.objects.link(o)
        o.parent = par
        o.matrix_world = m
        for c, w in kids:
            c.parent = o
            c.matrix_world = w
    elif o.type not in ('MESH', 'EMPTY'):
        objects.remove(o)
bpy.context.view_layer.update()
for o in objects:
    if o.type == 'MESH' and not any(s.material for s in o.material_slots):
        warn(f'{o.name} has no material, so it gets a plain grey one')
        o.data.materials.clear()
        o.data.materials.append(bpy.data.materials.get('Plain grey') or bpy.data.materials.new('Plain grey'))
old_world = {o: o.matrix_world.copy() for o in objects}
old_parent = {o: o.parent for o in objects}
root = empty('Vehicle', Matrix(), size=.4)
N = {}                                         # objects by the name they had in the source
depth = lambda o: 0 if not old_parent[o] else 1 + depth(old_parent[o])
for o in sorted(old_world, key=depth):
    N[o.name] = o
for o in sorted(old_world, key=depth):
    if safe(o.name) != o.name:
        o.name = claim(safe(o.name)) if o.type == 'EMPTY' else free(safe(o.name))
    par = old_parent[o] or root
    if o.type == 'EMPTY':
        o.rotation_mode = 'QUATERNION'
        place(o, old_world[o], par)
        o.empty_display_size = .08
        continue
    if o.data.users > 1:
        o.data = o.data.copy()
    if o.data.validate():
        report.setdefault('repaired', []).append(o.name)
    o.data.transform(W[par.name].inverted() @ old_world[o])
    o.data.name = o.name
    place(o, W[par.name], par)
bpy.context.view_layer.update()


def pivot(name, matrix, parts, parent, size=.08):
    """A new node to turn some parts about. The parts stay where they are."""
    p = empty(name, matrix, parent, size)
    for o in parts:
        o.data.transform(matrix.inverted() @ W[o.name])
        place(o, matrix, p)
    return p


# --- Meshes for lit lamps ------------------------------------------------------------------------------------------
def cut_faces(ob, cut):
    """World triangles of part of an object."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bm.transform(W[ob.name])
    if 'mat' in cut:
        ids = {i for i, s in enumerate(ob.material_slots) if s.material.name.split('.')[0] == cut['mat']}
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.material_index not in ids], context='FACES')
    for k, axis in zip('xyz', ((1, 0, 0), (0, 1, 0), (0, 0, 1))):
        if k in cut:
            for limit, sign in zip(cut[k], (-1, 1)):
                n = Vector(axis) * sign
                bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=Vector(axis) * limit, plane_no=n, clear_outer=True)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    if 'face' in cut:
        d = Vector(cut['face']).normalized()
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.normal.dot(d) < cut.get('min', .35)], context='FACES')
    t = np.array([[v.co[:] for v in f.verts] for f in bm.faces]).reshape(-1, 3, 3)
    bm.free()
    return t


def basis_for(d):
    """Axes with +Y along d and +Z as upright as it can be. +Y in Blender is -Z in glTF, the way its lights shine."""
    d = Vector(d).normalized()
    up = Vector((0, 0, 1)) if abs(d.z) < .95 else Vector((1, 0, 0))
    x = d.cross(up).normalized()
    return Matrix((x, d, x.cross(d))).transposed()


def direction_of(name, kind, tris):
    c = tris.reshape(-1, 3).mean(0)
    if '_S' in name and kind == 'indicator':
        return Vector((0, 1 if c[1] > 0 else -1, 0))
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    if kind in ('plate', 'dialface', 'window', 'dial'):
        return Vector(n.sum(0)).normalized() if np.linalg.norm(n.sum(0)) > 1e-9 else Vector((0, 0, 1))
    return Vector((1 if c[0] > 0 else -1, 0, 0))


def overlay(tris, d, lift, base):
    """A thin copy just in front of the lens: front faces only, welded, pushed out along its own normals."""
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    ln = np.linalg.norm(n, axis=1)
    keep = (ln > 1e-12) & (n @ np.array(d) > base * ln)
    tris, n = tris[keep], n[keep]
    flat = np.round(tris.reshape(-1, 3), 6)
    P, idx = np.unique(flat, axis=0, return_inverse=True)
    idx = idx.reshape(-1, 3)
    good = (idx[:, 0] != idx[:, 1]) & (idx[:, 1] != idx[:, 2]) & (idx[:, 0] != idx[:, 2])
    idx, n = idx[good], n[good]
    vn = np.zeros_like(P)
    for k in range(3):
        np.add.at(vn, idx[:, k], n)
    vn /= np.maximum(np.linalg.norm(vn, axis=1), 1e-12)[:, None]
    return P + vn * lift, idx


def ring_only(P, F, d, inner, outer):
    B = np.array(basis_for(d))
    q = (P - (P.min(0) + P.max(0)) / 2) @ B[:, [0, 2]]
    r = np.linalg.norm(q / np.abs(q).max(0), axis=1)
    m = r[F].mean(1)
    F = F[(m >= inner) & (m <= outer)]
    used, inv = np.unique(F, return_inverse=True)
    return P[used], inv.reshape(-1, 3)


def srgb(v):
    v = np.clip(v, 0, 1)
    return np.where(v <= .0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - .055)


def glow_image(colour, pattern):
    """The spread of light over a lens: hot where the bulb is, tinted towards the rim."""
    name = f'glow_{colour}_{pattern}'
    if name in bpy.data.images:
        return bpy.data.images[name]
    n = 64
    g = (np.arange(n) + .5) / n * 2 - 1
    x, y = np.meshgrid(g, g)
    r = np.hypot(x, y)
    hot, level = {'bulb': (np.exp(-(r / .42) ** 2), .42 + .58 * np.exp(-(r / .55) ** 2)),
                  'core': (np.exp(-(r / .5) ** 2), np.exp(-(r / .55) ** 2)),
                  'soft': (np.exp(-(r / .6) ** 2) * .5, .5 + .5 * np.exp(-(r / .7) ** 2))}[pattern]
    tint = np.array({'white': WHITE, 'amber': AMBER, 'red': RED}[colour])
    pale = {'white': 1 - (1 - tint) * .55, 'amber': tint + np.array([0, .08, .0]), 'red': tint + np.array([0, .02, .01])}[colour]
    rgb = (tint[None, None] * (1 - hot[..., None]) + pale * hot[..., None]) * level[..., None]
    im = bpy.data.images.new(name, n, n, alpha=False)
    px = np.ones((n, n, 4), np.float32)
    px[..., :3] = srgb(rgb)
    im.pixels.foreach_set(px.ravel())
    im.file_format = 'PNG'
    im.pack()
    return im


# Eyes and cameras adapt: beside daylight a 2900 K bulb looks cream, not orange. So bulbs are seen from a 4300 K white.
WHITE = planckian(V['kelvin'])
if V['kelvin'] < 5000:
    WHITE = tuple(a / b for a, b in zip(WHITE, planckian(4300)))


def lit_material(name, kind, tech, own):
    fn, colour, bulb, led, _, pattern, _ = KINDS[kind]
    rgb = {'white': WHITE, 'amber': AMBER, 'red': RED}[colour]
    if own and kind in ('window', 'dial'):       # a display glows in its own colour
        rgb = tuple(v / max(own) for v in own)
        if tech == 'filament':                   # printed marks with a bulb behind them
            rgb = tuple(a * b for a, b in zip(rgb, WHITE))
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    b.inputs['Base Color'].default_value = {'white': (.3, .3, .3, 1), 'amber': (.2, .05, .002, 1), 'red': (.1, .003, .002, 1)}[colour]
    b.inputs['Roughness'].default_value = .4
    b.inputs['Emission Strength'].default_value = bulb if tech == 'filament' else led
    b.inputs['Emission Color'].default_value = (*rgb, 1)
    if pattern and (tech == 'filament' or colour != 'white'):
        t = nt.nodes.new('ShaderNodeTexImage')
        t.image = glow_image(colour, pattern)
        t.extension = 'EXTEND'
        nt.links.new(t.outputs['Color'], b.inputs['Emission Color'])
    return m, rgb


def tech_for(kind):
    return V.get('tech_of', {}).get(kind, V['tech'])


lamps = {}
plans, owns = [], {}
for L in V['lamps']:
    if isinstance(L, dict):
        bits = []
        for name, cut in L['src']:
            t = cut_faces(N[name], cut) if name in N else []
            if len(t):
                bits.append((t, cut, N[name]))
            else:
                warn(f'lamp {L["name"]}: {"no such part as" if name not in N else "nothing left of"} {name} {cut or ""}; check rig_vehicles.py')
        # Displays and number-plate lamps are extras; a vehicle must not lose any other lamp unnoticed.
        assert bits or L['kind'] in ('dial', 'dialface', 'window', 'plate'), f'{L["name"]} has no parts left'
        if not bits:
            continue
        plans.append((L, bits))
        ob = bits[0][2]
        node = ob.material_slots[0].material.node_tree.nodes if ob.material_slots[0].material.node_tree else []
        base = next((n.inputs['Base Color'].default_value[:3] for n in node if n.type == 'BSDF_PRINCIPLED'), None)
        owns[L['name']] = base if base and max(base) > .02 else None

# Cut the daylight parts free, so that every lamp has its own node and its own material.
lens_node = {}
for L in V['lamps']:
    if isinstance(L, dict):
        continue
    lname, obname, cut = L
    assert obname in N, f'lens {lname}: no such part as {obname}; check rig_vehicles.py'
    ob = N[obname]
    keys = {k: v for k, v in cut.items() if k in ('mat', 'x', 'y', 'z')}
    new = 'Lamp_' + lname
    M = W[ob.name]
    sel = np.ones(len(ob.data.polygons), bool)
    if keys:
        c = np.empty(len(sel) * 3)
        ob.data.polygons.foreach_get('center', c)
        c = c.reshape(-1, 3) @ np.array(M)[:3, :3].T + np.array(M)[:3, 3]
        mi = np.empty(len(sel), int)
        ob.data.polygons.foreach_get('material_index', mi)
        if 'mat' in keys:
            ids = [i for i, s in enumerate(ob.material_slots) if s.material.name.split('.')[0] == keys['mat']]
            sel &= np.isin(mi, ids)
        for k, ax in zip('xyz', range(3)):
            if k in keys:
                sel &= (c[:, ax] >= keys[k][0]) & (c[:, ax] < keys[k][1])
    assert sel.any(), f'{lname}: empty lens'
    if sel.all():
        ob.name = ob.data.name = claim(new, ob)
        W[new] = M
        node = ob
    else:
        node = ob.copy()
        node.data = ob.data.copy()
        node.name = node.data.name = claim(new, node)
        scene.collection.objects.link(node)
        W[new] = M
        for o, drop in ((node, ~sel), (ob, sel)):
            bm = bmesh.new()
            bm.from_mesh(o.data)
            bm.faces.ensure_lookup_table()
            bmesh.ops.delete(bm, geom=[bm.faces[i] for i in np.flatnonzero(drop)], context='FACES')
            bm.to_mesh(o.data)
            bm.free()
    used = sorted({p.material_index for p in node.data.polygons})
    assert len(used) == 1, f'{lname}: more than one material'
    old_mat = node.data.materials[used[0]]
    mat = old_mat.copy()
    mat['source_material'] = old_mat.name
    mat.name = new
    node.data.materials.clear()
    node.data.materials.append(mat)
    node.data.polygons.foreach_set('material_index', np.zeros(len(node.data.polygons), int))
    lens_node[lname] = node

for L, bits in plans:
    key, kind = L['name'], L['kind']
    fn, colour, _, _, lift, pattern, light = KINDS[kind]
    tech = tech_for(kind)
    d = direction_of(key, kind, np.concatenate([t for t, _, _ in bits]))
    PP, FF, n0 = [], [], 0
    for t, cut, _ in bits:
        P, F = overlay(t, d, lift / 1000, -.3 if kind not in ('plate',) else -2)
        if 'ring' in cut:
            P, F = ring_only(P, F, d, *cut['ring'])
        if kind == 'city':
            P, F = ring_only(P, F, d, 0, .34)
        PP.append(P)
        FF.append(F + n0)
        n0 += len(P)
    P, F = np.concatenate(PP), np.concatenate(FF)
    lo, hi = P.min(0), P.max(0)
    centre = Vector((lo + hi) / 2)
    parent = bits[0][2].parent
    name = f'Lamp_{key}'
    on = name + '_On'
    me = bpy.data.meshes.new(on)
    home = Matrix.Translation(centre) @ W[parent.name].to_3x3().normalized().to_4x4()
    inv = np.array(home.inverted())
    me.from_pydata((P @ inv[:3, :3].T + inv[:3, 3]).tolist(), [], F.tolist())
    me.polygons.foreach_set('use_smooth', np.ones(len(F), bool))
    B = np.array(basis_for(d))
    q = (P - np.array(centre)) @ B[:, [0, 2]]
    q = q / np.maximum(np.abs(q).max(0), 1e-6) * .5 + .5
    if kind in ('tail', 'brake', 'indicator') and len(bits) > 1:          # each separate bulb glows on its own
        q = np.concatenate([(lambda z: (z - (z.min(0) + z.max(0)) / 2) / np.maximum(np.ptp(z, axis=0), 1e-6) + .5)((p - np.array(centre)) @ B[:, [0, 2]]) for p in PP])
    uv = me.uv_layers.new(name='Glow')
    uv.data.foreach_set('uv', q[F.ravel()].astype(np.float32).ravel())
    own = owns[key]
    mat, rgb = lit_material(on, kind, tech, own)
    me.materials.append(mat)
    o = objects.new(claim(on), me)
    scene.collection.objects.link(o)
    o.rotation_mode = 'QUATERNION'
    place(o, home, parent)
    # The mount marks the middle of the lit face; its -Z axis in glTF (+Y in Blender) is the way the lamp shines.
    face = centre.copy()
    if abs(d.x) == 1:
        face.x = hi[0] if d.x > 0 else lo[0]
    elif abs(d.y) == 1:
        face.y = hi[1] if d.y > 0 else lo[1]
    aim = d.copy()
    if light and light[4]:
        aim = Vector((d.x * cos(radians(light[4])), 0, -sin(radians(light[4]))))
    mount = empty('Mount_' + key, Matrix.Translation(face) @ basis_for(aim).to_4x4(), parent, .06, 'SINGLE_ARROW')
    info = {'function': fn, 'technology': tech, 'on_node': on, 'mount_node': mount.name,
            'colour_linear': [round(v, 4) for v in rgb], 'position': [round(v, 4) for v in (face.x, face.z, -face.y)],
            'direction': [round(v, 4) for v in (aim.x, aim.z, -aim.y)]}
    if colour == 'white':
        info['kelvin'] = V['kelvin']
    lenses = [n for n in (L['lens'] or [key]) if n in lens_node]
    if lenses:
        info['lens_nodes'] = ['Lamp_' + n for n in lenses]
    if light:
        kind_, bulb, led, half, _ = light
        cd = bulb if tech == 'filament' else led
        ld = bpy.data.lights.new('Light_' + key, kind_)
        ld.color = rgb
        ld.energy = SUGGESTED[fn] * 4 * pi
        ld.shadow_soft_size = max(.005, float(np.ptp(P[:, 1])) / 2)
        if kind_ == 'SPOT':
            ld.spot_size, ld.spot_blend = radians(half * 2), .45
        lo_ = objects.new(claim('Light_' + key), ld)
        scene.collection.objects.link(lo_)
        lo_.rotation_mode = 'QUATERNION'
        place(lo_, W[mount.name] @ Matrix.Rotation(pi / 2, 4, 'X'), mount)
        info.update(light_node=lo_.name, real_candela=cd, suggested_intensity=SUGGESTED[fn])
    lamps[key] = info
bpy.context.view_layer.update()


# Anything that looks like a lamp but is not in the table is probably new. Reflectors and badges are left dark on purpose.
used = {n for L in V['lamps'] for n in ([s[0] for s in L['src']] if isinstance(L, dict) else [L[1]])}
for name, o in N.items():
    if o.type == 'MESH' and name not in used and not re.search(r'eflector|badge|Headlamp', name):
        found = [m.name for m in o.data.materials if m and re.match(r'(Headlamp|Tail|Indicator|Daytime|Reversing|Brake) ?(lamp|lens|light)?$', m.name.split('.')[0])]
        if found:
            warn(f'{name} has the lamp material {found} but no lamp is set up for it')


# --- Does anything touch when it moves? ----------------------------------------------------------------------------
def under(o):
    return [o] + [c for k in o.children for c in under(k)]


def tree(obs, move=None):
    """A search tree over the triangles of some objects, and which object each triangle belongs to."""
    vs, fs, who, n = [], [], [], 0
    for o in obs:
        if o.type != 'MESH' or o.name.endswith('_On') or not len(o.data.polygons):
            continue
        P = points(o, np.array(W[o.name]))
        o.data.calc_loop_triangles()
        t = np.empty(len(o.data.loop_triangles) * 3, int)
        o.data.loop_triangles.foreach_get('vertices', t)
        vs.append(P)
        fs.append(t.reshape(-1, 3) + n)
        who += [o.name] * (len(t) // 3)
        n += len(P)
    if not vs:
        return None, []
    P = np.concatenate(vs)
    if move is not None:
        m = np.array(move)
        P = P @ m[:3, :3].T + m[:3, 3]
    return BVHTree.FromPolygons(P.tolist(), np.concatenate(fs).tolist(), all_triangles=True), who


def near(moving, others, reach=.05):
    """Only the parts that the moving ones could possibly meet, to keep this quick."""
    P = np.concatenate([points(o, np.array(W[o.name])) for o in moving if o.type == 'MESH' and not o.name.endswith('_On')])
    r = max(np.linalg.norm(P.max(0) - P.min(0)), .1)
    c = (P.max(0) + P.min(0)) / 2
    out = []
    for o in others:
        if o.type != 'MESH' or o.name.endswith('_On') or not len(o.data.vertices):
            continue
        q = points(o, np.array(W[o.name]))
        if np.all(q.min(0) < c + r) and np.all(q.max(0) > c - r):
            out.append(o)
    return out


def hits(moving, still, moves):
    """Triangles that newly cross at each move. Parts that are joined at rest, such as a lever and its bolt, do not count."""
    fixed, fw = tree(still)
    a, aw = tree(moving)
    if not fixed or not a:
        return [0] * len(moves), []
    joined = {(aw[i], fw[j]) for i, j in a.overlap(fixed)}
    out = []
    for m in moves:
        b, _ = tree(moving, m)
        new = [(aw[i], fw[j]) for i, j in b.overlap(fixed)]
        new = [p for p in new if p not in joined]
        touched.update(new)
        out.append(len(new))
    return out, sorted({f'{x}+{y}' for x, y in joined})


touched = set()


def about(point, axis, deg):
    p = Vector(point)
    return Matrix.Translation(p) @ Matrix.Rotation(radians(deg), 4, Vector(axis)) @ Matrix.Translation(-p)


def widest(moving, still, point, axis, angles, allow=0):
    """The last angle in the list reached without touching anything new."""
    angles = [float(a) for a in angles]
    n, rest = hits(moving, still, [about(point, axis, a) for a in angles])
    best = 0
    for a, k in zip(angles, n):
        if k > allow:
            break
        best = a
    return best, dict(zip([round(a, 1) for a in angles], n)), rest


# --- Clips ---------------------------------------------------------------------------------------------------------
clips = {}


def clip(name, length, channels, loop=False):
    """channels: (object, 'q' | 'l' | 's', function of time 0..1) or (object, 's', [(frame, value)...]) for switches."""
    clips[name] = (length, channels, loop)


ease = lambda t: t * t * t * (t * (6 * t - 15) + 10)
rest_q = lambda o: o.matrix_basis.to_quaternion()
rest_l = lambda o: o.matrix_basis.to_translation()


def swing(o, axis, deg, shape=ease):
    q, ax = rest_q(o), Vector(axis)
    return o, 'q', lambda t: q @ Quaternion(ax, radians(deg) * shape(t))


def switch(key, frames):
    return objects[f'Lamp_{key}_On'], 's', frames


lids = {}
everything = [o for o in objects if o.type == 'MESH' and not o.name.endswith('_On')]
wheels, wheel_info = {}, {}
steer_nodes = []
if CAR:
    for c in ('FL', 'FR', 'RL', 'RR'):
        ax = objects[f'Axle_{c}']
        wheels[c] = ax
        at = W[ax.name].copy()
        hub = pivot(f'Suspension_{c}', at, [], root)
        if c[0] == 'F':
            hub = pivot(f'Steer_{c}', at, [], hub)
            steer_nodes.append(hub)
        place(ax, at, hub)
        if objects.get(f'Caliper_{c}'):          # stays put while the wheel rolls, but steers and rides with its hub
            cal = objects[f'Caliper_{c}']
            cal.data.transform(at.inverted() @ W[cal.name])
            place(cal, at, hub)
else:
    for c in ('F', 'R'):
        wheels[c] = objects[f'Axle_{c}']
for c, ax in wheels.items():
    tyre = [o for o in under(ax) if o.type == 'MESH' and not o.name.endswith('_On')]
    P = np.concatenate([points(o, np.array(W[o.name])) for o in tyre])
    at = W[ax.name].translation
    r = float(np.hypot(P[:, 0] - at.x, P[:, 2] - at.z).max())
    wheel_info[c] = {'node': ax.name, 'radius': round(r, 4), 'width': round(float(np.ptp(P[:, 1])), 4),
                     'centre': [round(v, 4) for v in (at.x, at.z, -at.y)]}
    # The parts that turn with a wheel must not meet the ones that do not.
    mine = under(ax)
    others = near(mine, [o for o in everything if o not in mine])
    n, rest = hits(mine, others, [about(at, (0, 1, 0), a) for a in (15, 40, 75, 130, 200, 290)])
    report['moving'][ax.name] = {'turn': 360, 'new_contacts': n, 'at_rest': rest}
base_r = wheel_info[next(iter(wheel_info))]['radius']
roll = [(o, 'q', (lambda o: (lambda q: (lambda t: q @ Quaternion((0, 1, 0), 2 * pi * t)))(rest_q(o)))(o)) for o in wheels.values()]
clip('Wheels_Roll', FPS, roll, True)

front, rear = [wheel_info[c]['centre'] for c in (('FL', 'RL') if CAR else ('F', 'R'))]
wheelbase = front[0] - rear[0]
track = 2 * abs(front[2]) if CAR else 0
lock = V.get('lock', 28)
if CAR:
    still = [o for o in everything if not any(o in under(s) for s in steer_nodes)]
    best = CAR_LOCK
    for s in steer_nodes:
        mine = under(s)
        at = W[s.name].translation
        for sg in (1, -1):
            a, n, rest = widest(mine, near(mine, still), at, (0, 0, 1), [sg * x for x in np.arange(4, CAR_LOCK + 1, 2)])
            report['moving'].setdefault(s.name, {})['left' if sg > 0 else 'right'] = n
            best = min(best, abs(a))
            if abs(a) < CAR_LOCK:
                touched.clear()
                hits(mine, near(mine, still), [about(at, (0, 0, 1), sg * (abs(a) + 4))])
                report['moving'][s.name]['stops ' + ('left' if sg > 0 else 'right')] = sorted(f'{x}+{y}' for x, y in touched)
    lock = float(best)
    if lock < 20:
        warn(f'front wheels meet the body beyond {lock} degrees')
    # Inner wheel turns further than the outer one, so both roll about one point.
    inner = radians(lock)
    outer = atan(1 / (1 / tan(inner) + track / wheelbase))
    wheel_parts = [o for n, o in N.items() if n.startswith(('Steering wheel', 'Steering hub', 'Steering spoke'))]
    rim = points(N['Steering wheel'], np.array(W[N['Steering wheel'].name]))
    mid = rim.mean(0)
    axis = Vector(np.linalg.svd((rim - mid)[::3], full_matrices=False)[2][2])
    if axis.x > 0:
        axis.negate()                          # towards the driver
    hubm = Matrix.Translation(mid) @ axis.to_track_quat('Z', 'Y').to_matrix().to_4x4()
    sw = pivot('Steering_wheel_pivot', hubm, wheel_parts, root)
    turns = 1.25 * 360 * lock / CAR_LOCK
    n, rest = hits(under(sw), near(under(sw), [o for o in everything if o not in wheel_parts and not o.name.startswith('Steering')]), [about(mid, axis, a) for a in (30, 60, 90, 135, 180, 270)])
    report['moving'][sw.name] = {'turn': turns, 'new_contacts': n}
    for name, sg in (('Steer_Left', 1), ('Steer_Right', -1)):
        fl, fr = (inner, outer) if sg > 0 else (outer, inner)
        # Turned to the driver's left the wheel goes anticlockwise as the driver sees it.
        clip(name, 36, [swing(objects['Steer_FL'], (0, 0, 1), sg * degrees(fl)), swing(objects['Steer_FR'], (0, 0, 1), sg * degrees(fr)),
                        swing(sw, (0, 0, 1), sg * turns)])
    # Doors, by the same angles as the website.
    opened = []
    for d in V['doors'] + V.get('slide', {}).get('doors', []):
        h = objects[f'Door_{d}_hinge']
        side = 1 if d[1] == 'L' else -1
        mine = under(h)
        others = near(mine, [o for o in everything if o not in mine and not o.name.startswith(('Tyre', 'Wheel', 'Hub'))])
        if d in V['doors']:
            ch = [swing(h, (0, 0, 1), -side * DOOR)]
            n, rest = hits(mine, others, [about(W[h.name].translation, (0, 0, 1), -side * a) for a in (6, 15, 30, 45, DOOR)])
            report['moving'][h.name] = {'turn': DOOR, 'new_contacts': n, 'at_rest': rest}
        else:
            s, l0 = V['slide'], rest_l(h)
            smooth = lambda t, a, b: (lambda u: u * u * (3 - 2 * u))(min(1, max(0, (t - a) / (b - a))))
            path = lambda t, l0=l0, side=side, s=s, step=smooth: l0 + Vector((-s['back'] * ease(min(1, max(0, (t - .2) / .8))), side * s['out'] * step(t, 0, .3), 0))
            ch = [(h, 'l', path)]
            n, rest = hits(mine, others, [Matrix.Translation(path(t) - l0) for t in (.15, .3, .5, .75, 1)])
            report['moving'][h.name] = {'slide': [s['back'], s['out']], 'new_contacts': n, 'at_rest': rest}
        clip(f'Door_{d}_Open', 30, ch)
        opened += ch
    clip('Doors_Open', 30, opened)
    # Bonnet, boot, tailgate or rear-glass hatch: the model says how far each one opens. It turns about the y axis of its own
    # hinge node, which lies across the car unless the model stood it upright for a side-hinged tailgate.
    for o in [o for n, o in objects.items() if n in ('Bonnet_hinge', 'Boot_hinge', 'Tailgate_hinge', 'Hatch_hinge')]:
        label, turn = o.name[:-6], float(o['turn'])
        del o['turn']
        mine = under(o)
        # A lid marked 'after' another may only open once that one is out of the way, as a rear glass behind a spare wheel.
        after, away = o.get('after'), []
        if after:
            del o['after']
            away = under(objects[after + '_hinge'])
        a, n, rest = widest(mine, near(mine, [k for k in everything if k not in mine and k not in away]), W[o.name].translation, W[o.name].to_3x3().normalized() @ Vector((0, 1, 0)),
                            [turn * f for f in (.06, .15, .3, .45, .6, .75, .9, 1)])
        report['moving'][o.name] = {'turn': a, 'new_contacts': n, 'at_rest': rest}
        if abs(a) < 30:
            warn(f'{label} left shut: only {a} degrees before it touches')
            continue
        lids[label] = {'node': o.name, 'turn': round(a, 1), **({'after': after} if after else {})}
        clip(label + '_Open', 36, [swing(o, (0, 1, 0), a)])
    # Suspension: how far each wheel can rise before the tyre meets the body.
    travel = .06
    for c in wheels:
        h = objects[f'Suspension_{c}']
        mine = under(h)
        others = near(mine, [o for o in everything if o not in mine])
        n, rest = hits(mine, others, [Matrix.Translation((0, 0, z)) for z in (.02, .04, .06)])
        report['moving'][h.name] = {'rise': [.02, .04, .06], 'new_contacts': n}
        for z, k in zip((.02, .04, .06), n):
            if k > 2:
                travel = min(travel, z - .02)
                break
    report['suspension_travel'] = travel
    if travel >= .02:
        bounce = lambda o, ph: (o, 'l', (lambda l0: lambda t: l0 + Vector((0, 0, travel * .5 * sin(2 * pi * t + ph) * sin(pi * t))))(rest_l(o)))
        clip('Suspension_Bounce', 60, [bounce(objects[f'Suspension_{c}'], 0 if c[0] == 'F' else .9) for c in wheels])
    # Foot pedals hang from their upper ends and swing towards the bulkhead.
    for label in ('Clutch', 'Brake', 'Accelerator'):
        obs = [N[n] for n in (f'{label} pedal', f'{label} pedal rubber') if n in N]
        if not obs:
            continue
        P = points(obs[0], np.array(W[obs[0].name]))
        top = Vector(P[P[:, 2] > P[:, 2].max() - .01].mean(0))
        a, n, rest = widest(obs, near(obs, [o for o in everything if o not in obs]), top, (0, 1, 0), [-x for x in range(2, 15, 2)])
        report['moving'][label + '_pedal'] = {'press': a, 'new_contacts': n, 'at_rest': rest}
        if a > -6:
            warn(f'{label} pedal left fixed: only {a} degrees before it touches')
            continue
        p = pivot(label + '_pedal_pivot', Matrix.Translation(top), obs, root, .04)
        clip(label + '_pedal_Press', 12, [swing(p, (0, 1, 0), a)])
    # Wipers sweep in the plane of the glass, but only as far as they stay clear of glass and body.
    sweeps, tried = [], []
    for k, names in enumerate(V.get('wipers', [])):
        obs = [N[n] for n in names]
        P = np.concatenate([points(o, np.array(W[o.name])) for o in obs])
        behind = P[:, 0].mean() < 0
        glass = [o for o in everything if re.match('Glass|Tailgate_glass|Hatch_glass', o.name)]
        G = np.concatenate([points(o, np.array(W[o.name])) for o in glass])
        lo, hi = P.min(0), P.max(0)
        g = G[(G[:, 0] < -.3 if behind else G[:, 0] > .1) & (G[:, 1] > lo[1] - .05) & (G[:, 1] < hi[1] + .05) & (np.abs(G[:, 1]) < .45)]
        if len(g) < 20:
            warn(f'wiper {k}: no glass found')
            continue
        normal = Vector(np.linalg.svd(g - g.mean(0), full_matrices=False)[2][2])
        if normal.x * (-1 if behind else 1) < 0:
            normal.negate()
        ends = [Vector(points(N[names[-1]], np.array(W[N[names[-1]].name])).mean(0))] if 'pivot' in names[-1] else \
            [Vector(P[P[:, 1] < lo[1] + .01].mean(0)), Vector(P[P[:, 1] > hi[1] - .01].mean(0))]
        still = near(obs, [o for o in everything if o not in obs and 'iper' not in o.name], .5)
        options, on_glass = [], tree(glass)[0]
        for e in ends:
            dist = np.linalg.norm(P - np.array(e), axis=1)
            far = Vector(P[np.argmax(dist)])
            blade = P[dist > dist.max() * .45][::7]
            off = lambda q: float(np.percentile([on_glass.find_nearest(Vector(x))[3] for x in q], 75))
            limit = max(.03, off(blade) + .015)
            along = (far - e).normalized()
            # The glass is curved, so when the plain sweep is short try leaning the axle a little, as a fitter would.
            leans = [(0, 0)] + [(u, v) for u in (0, -4, 4, -8, 8, -12, 12, -16, 16) for v in (0, -4, 4, -8, 8, -12, 12) if u or v]
            top = None
            for u, v in leans:
                if top and abs(top[0]) >= 80:
                    break
                axle = Quaternion(along, radians(u)) @ (Quaternion(normal.cross(along), radians(v)) @ normal)
                sg = 1 if normal.cross(far - e).z > 0 else -1
                a, n, rest = widest([o for o in obs if 'pivot' not in o.name], still, e, axle, [sg * x for x in range(5, 91, 5)], 12)   # rubber may just press on the glass
                # Stop where the blade would stand further off the glass than a real one could follow.
                # The inner end may sit below the glass, on the scuttle.
                gap = 0
                while a:
                    m = np.array(about(e, axle, a))
                    gap = off(blade @ m[:3, :3].T + m[:3, 3])
                    if gap <= limit:
                        break
                    a = float(a - sg * 5)
                if not top or abs(a) > abs(top[0]) + 4:
                    top = (a, e, gap, n, axle)
            options.append(top)
        tried.append((k, behind, normal, obs, options))
    # Both front wipers of a car like these swing the same way, so turn both about the same end if that works.
    two = [t[4] for t in tried if not t[1]]
    same = max(range(len(two[0])), key=lambda i: (min(min(abs(o[i][0]), 80) for o in two), -max(o[i][2] for o in two))) if two and len({len(o) for o in two}) == 1 else 0
    together = two and all(len(o) > same and abs(o[same][0]) >= 35 for o in two)
    for k, behind, normal, obs, options in tried:
        a, e, gap, n, axle = options[same] if together and not behind else max(options, key=lambda o: (min(abs(o[0]), 80), -o[2]))
        touched.clear()
        hits([o for o in obs if 'pivot' not in o.name], near(obs, [o for o in everything if o not in obs and 'iper' not in o.name], .5), [about(e, axle, a + (5 if a >= 0 else -5))])
        report['moving'][f'Wiper_{k + 1}'] = {'stops': sorted(f'{x}+{y}' for x, y in touched), 'sweep': a, 'gap_mm': round(gap * 1000), 'new_contacts': n}
        if abs(a) < 35:
            warn(f'wiper {k + 1} left fixed: only {a} degrees before it touches or leaves the glass')
            continue
        sweeps.append(('Rear_wiper_pivot_node' if behind else f'Wiper_{k + 1}_pivot_node', a, e, axle, obs))
    fronts = [n for n in V.get('wipers', []) if not n[0].startswith('Rear')]
    if 0 < sum(not s[0].startswith('Rear') for s in sweeps) < len(fronts):
        warn('both front wipers left fixed, because one of them cannot sweep')
        sweeps = [s for s in sweeps if s[0].startswith('Rear')]
    sweeps = [[pivot(n, Matrix.Translation(e) @ normal.to_track_quat('Z', 'Y').to_matrix().to_4x4(), obs, obs[0].parent or root), a] for n, a, e, normal, obs in sweeps]
    if sweeps:
        front_a = min([abs(a) for p, a in sweeps if not p.name.startswith('Rear')] or [0])
        ch = []
        for p, a in sweeps:
            a = a if p.name.startswith('Rear') else np.sign(a) * front_a
            ch.append(swing(p, (0, 0, 1), a, lambda t: .5 - .5 * cos(2 * pi * t)))
        clip('Wipers_Sweep', 40, ch, True)
else:
    sp = objects['Steering_pivot']
    mine = under(sp)
    others = [o for o in everything if o not in mine]
    at, ax = W[sp.name].translation, W[sp.name].to_3x3() @ Vector((0, 0, 1))
    angles = [a for a in (-lock, -lock * .75, -lock / 2, lock / 2, lock * .75, lock)]
    n, rest = hits(mine, others, [about(at, ax, a) for a in angles])
    report['moving'][sp.name] = {'lock': lock, 'new_contacts': n, 'at_rest': rest}
    clip('Steer_Left', 30, [swing(sp, (0, 0, 1), lock)])
    clip('Steer_Right', 30, [swing(sp, (0, 0, 1), -lock)])

    # --- Suspension: fork legs slide, the rear arm swings, and springs, gaiters and hoses shorten to suit. ---
    RISE = re.compile(r'(Axle|Fork (slider|stanchion|foot|leg|lug|guard|name|bolt)|Front (spindle|caliper|mudguard|stay|brake (plate|lever))|Caliper|Wheel spacers|Bleed'
                      r'|Mudguard|Flap bolt|Brake union|Leg cover|Slider clamp|Stay (bolt|foot))')
    ARM = re.compile(r'(Swinging arm|Axle|Arm end|Chain|Rear (spindle|spacers|caliper|brake|hugger)|Hugger|Gusset (bush|rim)|Caliper carrier|Torque link|Brake rod)')
    SHORTEN = re.compile(r'(Fork gaiter|Front brake hose|Hose clip|Speedometer cable|(Wheel s|S)ensor wire)')
    if V.get('arm_also'):
        ARM = re.compile(ARM.pattern + '|' + V['arm_also'])
    if V.get('gaiter_rides'):
        RISE, SHORTEN = re.compile(RISE.pattern + '|Fork gaiter'), re.compile(SHORTEN.pattern.replace('Fork gaiter|', ''))
    P_of = lambda o: points(o, np.array(W[o.name]))
    mid = lambda o: (P_of(o).min(0) + P_of(o).max(0)) / 2
    on_bars = set(under(sp))
    mesh_parts = [(n, o) for n, o in N.items() if o.type == 'MESH' and not o.name.endswith('_On')]
    front = [o for n, o in mesh_parts if o.parent == sp and (RISE.match(n) or ('eflector' in n and mid(o)[2] < .58))]
    short = [o for n, o in mesh_parts if o.parent == sp and SHORTEN.match(n)]
    arm = [o for n, o in mesh_parts if o.parent == root and ARM.match(n)]
    shocks = [(n, o) for n, o in mesh_parts if n.startswith(('Shock ', 'Gas bottle'))]
    mounts = [(n, o) for n, o in shocks if n.startswith('Shock mount')]
    shocks = [x for x in shocks if x not in mounts]
    half = np.mean([mid(o)[2] for n, o in shocks if 'spring' in n])
    arm += [o for n, o in mounts if mid(o)[2] < half]
    if 'Swinging arm pivot L' in N:
        hinge = mid(N['Swinging arm pivot L'])
    else:
        q = P_of(N['Swinging arm L'])
        hinge = q[q[:, 0] > q[:, 0].max() - .03].mean(0)
    hinge = Vector((hinge[0], 0, hinge[2]))
    slide = (W[sp.name].to_3x3() @ Vector((0, 0, 1))).normalized()
    if slide.z < 0:
        slide.negate()
    front_all, arm_all = front + under(wheels['F']), arm + under(wheels['R'])
    loose = {o for n, o in shocks} | set(short)
    heights = [.015, .03, .045, .06, .075]
    reach = (W[wheels['R'].name].translation - hinge).to_2d().length
    angle_for = lambda z: degrees(asin(max(-1, min(1, z / reach))))

    def rise_of(label, mine, moves, tops):
        # Fork legs slide inside one another, and hoses give way.
        still = near(mine, [o for o in everything if o not in mine and o not in loose and not re.search('hose|wire|cable', o.name) and not (label[-1] == 'F' and re.match('Fork_|Reflector|Nacelle', o.name))])
        touched.clear()
        firsts = {}
        for z, m in zip(tops, moves):
            touched.clear()
            hits(mine, still, [m])
            for a, b in touched:
                firsts.setdefault(f'{a}+{b}', z)
        n, rest = hits(mine, still, moves)
        # Brackets beside the pivot that the arm may brush by a few millimetres, but then only over a short travel.
        brush = V.get('brushes')
        brushed = brush and any(re.search(rf'\+({brush})', k) for k in firsts)
        if brushed:
            n, _ = hits(mine, [o for o in still if not re.match(brush, o.name)], moves)
        best = 0
        for z, k in zip(tops, n):
            if k > 6 or (brushed and z > .03):
                break
            best = z
        report['moving'][label] = {'rise': tops, 'new_contacts': n, 'at_rest': rest, 'touches': sorted(f'{a}+{b}' for a, b in touched), 'first': firsts}
        return best

    travel = {'F': rise_of('Suspension_F', front_all, [Matrix.Translation(slide * z) for z in heights], heights),
              'R': rise_of('Suspension_R', arm_all, [about(hinge, (0, 1, 0), angle_for(z)) for z in heights], heights)}
    report['suspension_travel'] = travel
    if min(travel.values()) < .03:
        warn(f'little suspension travel: {travel}')
    along = slide.to_track_quat('Z', 'Y').to_matrix().to_4x4()
    # These two nodes keep their parents' directions, so that the wheels still roll about the same axes.
    sus_f = pivot('Suspension_F', Matrix.Translation(W[wheels['F'].name].translation) @ W[sp.name].to_3x3().to_4x4(), front, sp)
    place(wheels['F'], W[wheels['F'].name].copy(), sus_f)
    sus_r = pivot('Suspension_R', Matrix.Translation(hinge), arm, root)
    place(wheels['R'], W[wheels['R'].name].copy(), sus_r)
    # How far each wheel is pushed up over one bounce: two dips, the second smaller, never below rest.
    up_f = lambda t: travel['F'] * .9 * sin(2 * pi * t) ** 2 * (1 - t)
    up_r = lambda t: travel['R'] * .9 * sin(2 * pi * max(0, t - .08) / .92) ** 2 * (1 - t)
    motion = [(sus_f, 'l', (lambda l0, ax: lambda t: l0 + ax * up_f(t))(rest_l(sus_f), W[sp.name].to_3x3().inverted() @ slide)),
              (sus_r, 'q', (lambda q: lambda t: q @ Quaternion((0, 1, 0), radians(angle_for(up_r(t)))))(rest_q(sus_r)))]
    for k, o in enumerate(short):
        q = P_of(o) @ np.array(slide)
        top = P_of(o)[np.argmax(q)]
        node = pivot(f'{o.name}_stretch', Matrix.Translation(Vector(top)) @ along, [o], sp, .04)
        motion.append((node, 's', (lambda n: lambda t: (1, 1, 1 - up_f(t) / n))(float(np.ptp(q)))))
    for side in ('L', 'R', ''):
        mine = [(n, o) for n, o in shocks if (n[-2:] == ' ' + side if side else n[-2:] not in (' L', ' R'))]
        if not mine:
            continue
        coil = P_of(next(o for n, o in mine if 'spring' in n))
        c0 = coil.mean(0)
        ax = Vector(np.linalg.svd(coil - c0, full_matrices=False)[2][0])
        ax = Vector((ax.x, 0, ax.z)).normalized() * (1 if ax.z > 0 or V.get('shock_flat') else -1)
        if ax.z < 0:
            ax.negate()
        every = np.concatenate([P_of(o) for n, o in mine if 'Gas' not in n])
        t_of = lambda q: (q - c0) @ np.array(ax)
        ends = V.get('shock_ends', (.012, .010))
        lo, hi = t_of(every).min() + ends[0], t_of(every).max() - ends[1]
        if (Vector(c0) + ax * lo).z > (Vector(c0) + ax * hi).z:
            lo, hi, ax = -hi, -lo, -ax
            t_of = lambda q: (q - c0) @ np.array(ax)
        top, foot = Vector(c0) + ax * hi, Vector(c0) + ax * lo
        frame = Matrix.Translation(top) @ ax.to_track_quat('Z', 'Y').to_matrix().to_4x4()
        s_ = f'_{side}' if side else ''
        upper = pivot(f'Shock{s_}', frame, [], root)
        lower = pivot(f'Shock{s_}_lower', frame, [], upper, .05)
        cut = V.get('shock_cut')
        for n, o in mine:
            if 'spring' in n:
                t = t_of(P_of(o))
                node = pivot(f'Shock{s_}_spring', Matrix.Translation(ax * (t.max() - hi)) @ frame, [o], upper, .05)
                length = float(np.ptp(t))
                coil_node = node, length
                continue
            # Eyes and bolts at both ends can be one object: give each loose piece to the end it belongs to.
            bm = bmesh.new()
            bm.from_mesh(o.data)
            bm.faces.ensure_lookup_table()
            m, seen, low = W[o.name], set(), []
            for f in bm.faces:
                if f.index in seen:
                    continue
                piece, stack = [], [f]
                seen.add(f.index)
                while stack:
                    g = stack.pop()
                    piece.append(g)
                    for e in g.edges:
                        for h in e.link_faces:
                            if h.index not in seen:
                                seen.add(h.index)
                                stack.append(h)
                ts = [((m @ v.co) - Vector(c0)).dot(ax) for g in piece for v in g.verts]
                f0, f1 = (min(ts) - lo) / (hi - lo), (max(ts) - lo) / (hi - lo)
                if cut and f0 < .2 and f1 > .8:
                    low += [g.index for g in piece if (((m @ g.calc_center_median()) - Vector(c0)).dot(ax) - lo) / (hi - lo) < cut]
                elif (f0 + f1) / 2 < .5:
                    low += [g.index for g in piece]
            bm.free()
            low = set(low)
            count = len(o.data.polygons)
            parts = [(o, lower if len(low) == count else upper)]
            if 0 < len(low) < count:
                other = o.copy()
                other.data = o.data.copy()
                scene.collection.objects.link(other)
                other.name = other.data.name = free(o.name + '_low')
                W[other.name] = W[o.name].copy()
                for ob, keep_low in ((o, False), (other, True)):
                    bm = bmesh.new()
                    bm.from_mesh(ob.data)
                    bm.faces.ensure_lookup_table()
                    bmesh.ops.delete(bm, geom=[f for f in bm.faces if (f.index in low) != keep_low], context='FACES')
                    bm.to_mesh(ob.data)
                    bm.free()
                parts.append((other, lower))
                everything.append(other)
            for ob, node in parts:
                ob.data.transform(frame.inverted() @ W[ob.name])
                place(ob, frame, node)
        v0 = foot - top

        def now(t, v0=v0, foot=foot, top=top):
            v = about(hinge, (0, 1, 0), angle_for(up_r(t))) @ foot - top
            return v0.length - v.length, v0.to_track_quat('Z', 'Y').inverted(), v

        def aim(t, q=rest_q(upper), v0=v0, now=now):
            v = now(t)[2]
            turn = v0.rotation_difference(v)
            return turn @ q
        motion += [(upper, 'q', aim), (lower, 'l', lambda t, now=now: Vector((0, 0, now(t)[0]))),
                   (coil_node[0], 's', lambda t, now=now, n=coil_node[1]: (1, 1, 1 - now(t)[0] / n))]
        report['moving'][upper.name] = {'length_mm': round(v0.length * 1000), 'squeeze_mm': round(max(now(t / 60)[0] for t in range(61)) * 1000)}
    clip('Suspension_Bounce', 60, motion)

    # --- Chain: two straight runs slide by one link pair and the parts round the sprockets turn by one, then repeat. ---
    o = N['Chain']
    Q = P_of(o)
    assert len(Q) % 8 == 0, 'the chain is not made of eight-sided rings'
    rings = Q.reshape(-1, 8, 3)
    C = rings.mean(1)
    count = len(C)
    if count % 2:
        # Big and small links take turns, so an odd number leaves two alike side by side: space out one more.
        gap = np.linalg.norm(np.roll(C, -1, 0) - C, axis=1)
        at, count = np.r_[0, np.cumsum(gap)], count + 1
        want = np.linspace(0, at[-1], count, endpoint=False)
        C2 = np.stack([np.interp(want, at, np.r_[C[:, k], C[0, k]]) for k in range(3)], 1)
        big = max(range(4, 12), key=lambda k: np.ptp((rings[k] - C[k]) @ np.cross([0, 1, 0], C[k + 1] - C[k - 1])))
        side = np.cross([0, 1, 0], C[big + 1] - C[big - 1])
        side /= np.linalg.norm(side)
        off = np.stack([(rings[big] - C[big]) @ [0, 1, 0], (rings[big] - C[big]) @ side], 1)
        out_ = np.cross([0, 1, 0], np.roll(C2, -1, 0) - np.roll(C2, 1, 0))
        out_ /= np.linalg.norm(out_, axis=1)[:, None]
        size_ = np.where(np.arange(count) % 2, 1, .62)
        rings = C2[:, None] + off[None, :, :1] * [0, 1, 0] + (off[None, :, 1:] * size_[:, None, None]) * out_[:, None]
        C = C2
    assert count % 2 == 0 and np.linalg.norm(C - np.roll(C, -1, 0), axis=1).max() < .02, 'the chain rings are out of order'
    # Number the rings the way the chain moves when riding forwards: the upper run goes to the front.
    step = np.roll(C, -1, 0) - C
    heading = 1 if step[np.argsort(-C[:, 2] - .0)[:count // 5], 0].sum() > 0 else -1
    order = list(range(count)) if heading > 0 else list(range(count))[::-1]
    c = C[order]
    d = np.roll(c, -1, 0) - c
    way = np.unwrap(np.arctan2(d[:, 2], d[:, 0]))
    bend = np.abs((np.roll(way, -1) - way + pi) % (2 * pi) - pi)      # turn between piece i and piece i+1
    straight = [bend[i] < .02 and bend[i - 1] < .02 for i in range(count)]
    runs, i0 = [], next(i for i in range(count) if not straight[i])
    seg = None
    for k in range(1, count + 1):
        i = i0 + k
        if straight[i % count]:
            seg = seg or [i, i]
            seg[1] = i
        elif seg:
            runs.append(seg)
            seg = None
    runs = sorted(sorted(runs, key=lambda r: r[0] - r[1])[:2])
    (a0, a1), (b0, b1) = runs
    pieces = {('u' if d[a0 % count][0] > 0 else 'l'): (a0, a1), ('u' if d[b0 % count][0] > 0 else 'l'): (b0, b1)}
    assert set(pieces) == {'u', 'l'}, 'no upper and lower chain run found'
    ends_ = sorted(pieces.values())
    arcs = [(ends_[0][1] + 1, ends_[1][0] - 1), (ends_[1][1] + 1, ends_[0][0] - 1 + count)]
    named = {'Chain_upper': pieces['u'], 'Chain_lower': pieces['l']}
    for a in arcs:
        named['Chain_front' if c[[i % count for i in range(a[0], a[1] + 2)], 0].mean() > c[:, 0].mean() else 'Chain_rear'] = a
    mat = o.data.materials[0]
    chain_info, channels = {}, []
    for name, (i, j) in named.items():
        # One link pair more at the back, which moves up to fill the gap.
        ids = [order[k % count] for k in range(i - 2, j + 2)]
        R = rings[ids]
        me = bpy.data.meshes.new(name + '_links')
        n = len(ids)
        flip = heading < 0
        faces = [(a * 8 + k, a * 8 + (k + 1) % 8, a * 8 + 8 + (k + 1) % 8, a * 8 + 8 + k) for a in range(n - 1) for k in range(8)]
        me.from_pydata(R.reshape(-1, 3).tolist(), [], faces)
        me.materials.append(mat)
        links = objects.new(claim(name + '_links'), me)
        scene.collection.objects.link(links)
        # Face outwards.
        k0 = me.polygons[(n // 2) * 8]
        if (np.array(k0.center) - R[n // 2].mean(0)) @ np.array(k0.normal) < 0:
            me.flip_normals()
        W[links.name] = Matrix()
        if name in ('Chain_upper', 'Chain_lower'):
            move = Vector(c[(j) % count] - c[(j - 2) % count])
            node = pivot(name, Matrix.Translation(Vector(R.reshape(-1, 3).mean(0))), [links], sus_r, .04)
            channels.append((node, 'l', (lambda l0, m: lambda t: l0 + m * t)(rest_l(node), move)))
            chain_info[name] = {'move': [round(x, 5) for x in (move.x, move.z, -move.y)]}
        else:
            if name == 'Chain_rear':
                hub = W[wheels['R'].name].translation
            else:
                A = np.c_[2 * R.mean(1)[2:][:, [0, 2]], np.ones(n - 2)]
                sol = np.linalg.lstsq(A, (R.mean(1)[2:][:, [0, 2]] ** 2).sum(1), rcond=None)[0]
                hub = Vector((sol[0], 0, sol[1]))
            h = (i + j) // 2
            v0, v1 = (Vector((c[(h + e) % count][0] - hub.x, 0, c[(h + e) % count][2] - hub.z)) for e in (0, 2))
            turn = degrees(v0.angle(v1))                      # +y turns from up (+z) to the front (+x)
            node = pivot(name, Matrix.Translation(hub), [links], sus_r, .04)
            channels.append((node, 'q', (lambda q, a: lambda t: q @ Quaternion((0, 1, 0), radians(a * t)))(rest_q(node), turn)))
            chain_info[name] = {'turn': round(turn, 4)}
    everything[:] = [e for e in everything if e != o]
    del N['Chain'], W[o.name]
    objects.remove(o)
    clip('Chain_Run', 8, channels, True)
    chain = {'clip': 'Chain_Run', 'wheel_degrees': chain_info['Chain_rear']['turn'], 'parts': chain_info}

    # Hand levers close towards the grips about the bolt in their perch.
    for s, name in (('L', 'Clutch'), ('R', 'Front_brake')):
        obs = [N[n] for n in (f'Lever {s}', f'Lever ball {s}', f'Lever pivot {s}') if n in N]
        grips = [o for n, o in N.items() if re.fullmatch(rf'(Hand)?[Gg]rip.* {s}|Grip {s}.*', n)]
        if not obs or not grips:
            warn(f'{name} lever not found')
            continue
        P = points(obs[0], np.array(W[obs[0].name]))
        G = np.concatenate([points(o, np.array(W[o.name])) for o in grips])
        out = 1 if s == 'L' else -1
        inner, tip = P[P[:, 1] * out < (P[:, 1] * out).min() + .012].mean(0), P[P[:, 1] * out > (P[:, 1] * out).max() - .02].mean(0)
        to_grip = Vector(G.mean(0)) - Vector((inner + tip) / 2)
        axis = Vector(tip - inner).cross(to_grip).normalized()
        still = near(obs, [o for o in everything if o not in obs])
        a, n, rest = widest(obs, still, inner, axis, [2, 4, 6, 8, 10, 12, 14, 16])
        report['moving'][name + '_lever'] = {'pull': a, 'new_contacts': n, 'at_rest': rest}
        if a < 6:
            warn(f'{name} lever left fixed: only {a} degrees before it touches')
            continue
        p = pivot(name + '_lever_pivot', Matrix.Translation(inner) @ axis.to_track_quat('Z', 'Y').to_matrix().to_4x4(), obs, sp, .04)
        clip(name + '_Lever_Pull', 12, [swing(p, (0, 0, 1), a)])

    # Pedals turn about the end nearest the engine, where their shaft is. Those with a modelled rod stay fixed (rig_vehicles.py).
    for label, main, deg in (('Brake_pedal', r'Brake pedal', 7), ('Gear_pedal', r'Gear (pedal|lever)', 9)):
        obs = sorted((o for n, o in N.items() if re.fullmatch(main + r'( (pad|rubber|rubbers|toe|tip|peg|ribs))?', n)), key=lambda o: len(o.name))
        if not obs or label in V.get('fixed', []):
            continue
        P = points(obs[0], np.array(W[obs[0].name]))
        y = np.abs(P[:, 1])
        axle = Vector(P[y < y.min() + .008].mean(0))
        a, n, rest = widest(obs, near(obs, [o for o in everything if o not in obs]), axle, (0, 1, 0), [1, 2, 3, 4, 5, 6, 7, 8, 9][:deg])
        report['moving'][label] = {'press': a, 'new_contacts': n, 'at_rest': rest}
        tied = [x for x in rest if re.search(r'inkage|_rod|Spring|spring|ylinder', x)]
        if tied:
            warn(f'{label} left fixed: it is tied to {tied}')
            continue
        if a < 4:
            warn(f'{label} left fixed: only {a} degrees before it touches')
            continue
        p = pivot(label + '_pivot', Matrix.Translation(axle), obs, root, .04)
        clip(label + '_Press', 12, [swing(p, (0, 1, 0), a)])

    # Side stand: modelled folded back. It may only move if it can swing well down, clear of the road, without a spring to stretch.
    if 'Side stand' in N:
        ob = N['Side stand']
        spring = N.get('Side stand spring') or N.get('Stand spring')
        P = points(ob, np.array(W[ob.name]))
        end = P[P[:, 0] > P[:, 0].max() - .03].mean(0)
        foot = P[P[:, 0] < P[:, 0].min() + .02].mean(0)
        # Down, the foot rests just above the road, a little ahead of the bolt and out to the side.
        folded = Vector(foot - end)
        for clear in (.012, .02, .03, .04, .05):
            drop, ahead = end[2] - clear, .2 * folded.length
            aside = folded.length ** 2 - drop ** 2 - ahead ** 2
            down = Vector((ahead, (1 if folded.y > 0 else -1) * max(aside, 0) ** .5, -drop))
            axis, turn = folded.cross(down).normalized(), degrees(folded.angle(down))
            steps = [turn * k / 12 for k in range(1, 13)]
            lowest = min(points(ob, np.array(about(end, axis, a) @ W[ob.name]))[:, 2].min() for a in steps)
            if lowest > 0:
                break
        a, n, rest = widest([ob], near([ob], [o for o in everything if o not in (ob, spring)], .3), end, axis, steps)
        lean = degrees(atan(down.y / drop)) if drop > 0 else 90
        report['moving']['Side_stand'] = {'swing': round(a), 'wanted': round(turn), 'splay': round(lean), 'lowest': round(float(lowest), 3), 'new_contacts': n, 'at_rest': rest, 'spring': bool(spring)}
        if a >= turn - .1 and lowest > 0 and not spring and abs(lean) <= 50:
            p = pivot('Side_stand_pivot', Matrix.Translation(end) @ axis.to_track_quat('Z', 'X').to_matrix().to_4x4(), [ob], root, .05)
            clip('Side_Stand_Down', 24, [swing(p, (0, 0, 1), a)])
        else:
            warn(f'side stand left fixed: turns {a:.0f} of {turn:.0f} degrees, splay {abs(lean):.0f}, {"has a return spring" if spring else "no spring"}')

# --- Lamp clips ----------------------------------------------------------------------------------------------------
by = lambda *fn: [k for k, i in lamps.items() if i['function'] in fn]
left = [k for k in by('indicator') if k.endswith('L')]
right = [k for k in by('indicator') if k.endswith('R')]
blink = [(0, 1), (BLINK // 2, 0), (BLINK, 0)]
steady = [(0, 1), (FPS, 1)]
clip('Indicators_Left', BLINK, [switch(k, blink) for k in left], True)
clip('Indicators_Right', BLINK, [switch(k, blink) for k in right], True)
clip('Hazard', BLINK, [switch(k, blink) for k in left + right], True)
night = by('position', 'tail', 'number_plate', 'instruments')
clip('Lights_Position', FPS, [switch(k, steady) for k in night], True)
clip('Lights_Low', FPS, [switch(k, steady) for k in night + by('low_beam')], True)
clip('Lights_High', FPS, [switch(k, steady) for k in night + by('low_beam', 'high_beam')], True)
clip('Brake_Lights', FPS, [switch(k, steady) for k in by('brake') if k != 'FogRear'], True)
if by('reverse'):
    clip('Reverse_Lights', FPS, [switch(k, steady) for k in by('reverse')], True)
if 'FogRear' in lamps:
    lamps['FogRear']['function'] = 'rear_fog'
fog = by('front_fog', 'rear_fog')
if fog:
    clip('Fog_Lights', FPS, [switch(k, steady) for k in fog], True)

animated = {}
for n, (_, ch, _) in clips.items():
    for o, k, _ in ch:
        animated.setdefault(o, set()).add(k)
PATH = {'q': ('rotation_quaternion', 4), 'l': ('location', 3), 's': ('scale', 3)}
rest_value = lambda o, k: tuple(rest_q(o)) if k == 'q' else tuple(rest_l(o)) if k == 'l' else (0, 0, 0) if o.name.endswith('_On') else (1, 1, 1)
# Rest comes first: programs that start the first clip by themselves then show a parked vehicle with its lamps off.
clips = {'Rest': (1, [(o, k, [(0, rest_value(o, k)), (1, rest_value(o, k))]) for o, ks in animated.items() for k in sorted(ks)], False), **clips}

rests = {o: o.matrix_basis.copy() for o in animated}
for n, (_, ch, _) in clips.items():             # a clip made before its node was moved to a new parent would start in the wrong place
    for o, k, v in ch:
        if callable(v) and k != 's' and not n.startswith('Suspension'):
            now_ = rest_value(o, k)
            assert max(abs(a - b) for a, b in zip(v(0), now_)) < 1e-4 or max(abs(a + b) for a, b in zip(v(0), now_)) < 1e-4, f'{n} does not start from the rest pose of {o.name}'
for name, (length, channels, loop) in clips.items():
    act = bpy.data.actions.new(name)
    act.use_fake_user = True
    act.use_cyclic = loop
    layer = act.layers.new('Layer')
    st = layer.strips.new(type='KEYFRAME')
    slots = {}
    for o, kind, value in channels:
        slot = slots.get(o)
        if slot is None:
            slot = slots[o] = act.slots.new('OBJECT', o.name)
        bag = st.channelbag(slot, ensure=True)
        path, dim = PATH[kind]
        on_off = isinstance(value, list)
        if on_off:
            keys = [(f, v if isinstance(v, tuple) else (v,) * 3) for f, v in value]
        else:
            step = 2 if length > 12 else 1
            frames = list(range(0, length + 1, step))
            keys, last = [], None
            for f in frames:
                v = value(f / length)
                if kind == 'q' and last is not None and v.dot(last) < 0:
                    v = -v
                last = v
                keys.append((f, tuple(v)))
        for i in range(dim):
            fc = bag.fcurves.new(path, index=i)
            fc.keyframe_points.add(len(keys))
            fc.keyframe_points.foreach_set('co', [x for f, v in keys for x in (f, v[i])])
            for kp in fc.keyframe_points:
                kp.interpolation = 'CONSTANT' if on_off else 'LINEAR'
            fc.update()
    for o, slot in slots.items():
        ad = o.animation_data_create()
        tr = ad.nla_tracks.new()
        tr.name = name
        s = tr.strips.new(name, 0, act)
        s.name = name
        s.action_slot = slot
for o, m in rests.items():
    o.matrix_basis = m
for o in objects:
    if o.name.endswith('_On'):
        o.scale = (0, 0, 0)
scene.frame_start, scene.frame_end = 0, 60
scene.frame_set(0)

# --- Facts for programs ----------------------------------------------------------------------------------------------
ALL = np.concatenate([points(o, np.array(W[o.name])) for o in everything])
size = np.ptp(ALL, axis=0)
clip_info = {n: {'seconds': round(l / FPS, 4), 'loop': loop} for n, (l, _, loop) in clips.items()}
facts = {'id': ID, 'kind': V['kind'], 'units': 'metres', 'up': '+Y', 'forward': '+X', 'left': '-Z', 'origin': 'on the road, midway between the axles',
         'length': round(float(size[0]), 4), 'width': round(float(size[1]), 4), 'height': round(float(ALL[:, 2].max()), 4),
         'wheelbase': round(wheelbase, 4), 'steering_lock_degrees': round(lock, 2), 'wheels': wheel_info, **({'lids': lids} if lids else {}), 'lamps': lamps, 'clips': clip_info}
if CAR:
    facts['track'] = round(track, 4)
    facts['steering_wheel_turn_degrees'] = round(turns, 1)
    facts['suspension_travel'] = report['suspension_travel']
else:
    facts['suspension_travel'] = report['suspension_travel']
    facts['chain'] = chain
root['vehicle'] = json.dumps(facts, separators=(',', ':'))
for k, i in lamps.items():
    for n in (i['on_node'], i['mount_node'], i.get('light_node')):
        if n:
            objects[n]['lamp'], objects[n]['function'] = k, i['function']
    if 'light_node' in i:
        objects[i['light_node']]['suggested_intensity'] = i['suggested_intensity']
        objects[i['light_node']]['real_candela'] = i['real_candela']

# --- Collision hulls -------------------------------------------------------------------------------------------------
hulls = []


def hull(name, P, limit=60):
    P = np.round(P / .012) * .012 if len(P) > 4000 else P
    P = np.unique(P, axis=0)
    bm = bmesh.new()
    vs = [bm.verts.new(p) for p in P]
    r = bmesh.ops.convex_hull(bm, input=vs)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    if len(me.vertices) > limit:               # keep only corners that matter
        o = objects.new('tmp', me)
        scene.collection.objects.link(o)
        dirs = np.array([(cos(a) * cos(b), sin(a) * cos(b), sin(b)) for b in np.linspace(-pi / 2, pi / 2, 7) for a in np.linspace(0, 2 * pi, 12, endpoint=False)])
        Q = np.array([v.co for v in me.vertices])
        Q = Q[np.unique(np.argmax(Q @ dirs.T, axis=0))]
        objects.remove(o)
        return hull(name, Q, 10**6)
    o = objects.new(claim(name), me)
    scene.collection.objects.link(o)
    W[name] = Matrix()
    hulls.append(o)
    return o


grab = lambda obs: np.concatenate([points(o, np.array(W[o.name])) for o in obs if o.type == 'MESH' and not o.name.endswith('_On')])
turning = [m for w in wheels.values() for m in under(w)]
if CAR:
    B = grab([o for o in everything if o not in turning and 'irror' not in o.name])
    waist = float(facts['height']) * .62
    hull('Collision_Body_Lower', B[B[:, 2] <= waist])
    hull('Collision_Body_Upper', B[B[:, 2] >= waist - .02])
else:
    st = under(objects['Steering_pivot'])
    F = grab([o for o in st if o not in turning and 'irror' not in o.name])
    hull('Collision_Bars', F[F[:, 2] > .85])
    hull('Collision_Fork', F[F[:, 2] <= .85])
    B = grab([o for o in everything if o not in turning and o not in st])
    cut_ = wheel_info['R']['radius'] * 2 + .02
    hull('Collision_Body_Lower', B[(B[:, 2] <= cut_) & (B[:, 0] > wheel_info['R']['centre'][0] + wheel_info['R']['radius'] * .55)])
    hull('Collision_Body_Upper', B[B[:, 2] > cut_])
for c, i in wheel_info.items():
    x, z, y = i['centre'][0], i['centre'][1], -i['centre'][2]
    a = np.linspace(0, 2 * pi, 20, endpoint=False)
    hull(f'Collision_Wheel_{c}', np.array([(x + i['radius'] * cos(t), y + s * i['width'] / 2, z + i['radius'] * sin(t)) for t in a for s in (-1, 1)]), 100)
bpy.context.view_layer.update()

PLAY = """# Choose a clip and run this text (Alt P), then press play. 'Rest' parks the vehicle and switches the lamps off.
CLIP = 'Hazard'
# Clips in this file: CLIPS

import bpy


def play(clip):
    action = bpy.data.actions[clip]
    for slot in action.slots:
        part = bpy.data.objects.get(slot.name_display)
        if part:
            data = part.animation_data_create()
            data.action, data.action_slot = action, slot


play('Rest')
play(CLIP)
""".replace('CLIPS', ', '.join(clips))

# --- Save ----------------------------------------------------------------------------------------------------------
bpy.ops.object.select_all(action='DESELECT')
common = dict(export_yup=True, export_apply=False, export_extras=True, export_cameras=False, use_selection=True)
for o in hulls:
    o.select_set(True)
bpy.ops.export_scene.gltf(filepath=str(OUT / f'{ID}-collision-raw.glb'), export_animations=False, export_lights=False, **common)
for o in hulls:
    objects.remove(o)
for o in objects:
    o.select_set(True)
bpy.ops.export_scene.gltf(filepath=str(OUT / f'{ID}-raw.glb'), export_animations=True, export_animation_mode='NLA_TRACKS', export_force_sampling=False,
                          export_optimize_animation_size=False, export_lights=True, **common)

# FBX: one take for each clip. Blender's exporter makes one for each part of a clip, so group the parts here.
import io_scene_fbx.export_fbx_bin as fbx  # noqa: E402


def park():
    """Every part back at rest, with nothing playing."""
    for o in animated:
        o.animation_data.action = None
        o.matrix_basis = rests[o]
        if o.name.endswith('_On'):
            o.scale = (0, 0, 0)
    bpy.context.view_layer.update()


def takes(scene_data):
    out, touched, end = [], set(), 0
    strips = {}
    for o in animated:
        o.animation_data.use_nla = False
        for t in o.animation_data.nla_tracks:
            strips.setdefault(t.name, {})[o] = t.strips[0]
    for name, (length, _, _) in clips.items():
        park()
        for o, s in strips[name].items():
            o.animation_data.action, o.animation_data.action_slot = s.action, s.action_slot
        wrapped = {w for w in scene_data.objects if w.bdata in strips[name]}
        a = fbx.fbx_animations_do(scene_data, next(iter(strips[name].values())), 0, length, True, objects=wrapped, force_keep=True)
        assert a, f'FBX take {name} is empty'
        out.append(a)
        for elem, (_, nodes) in a[1].items():
            touched.update((elem, prop) for prop in nodes)
        end = max(end, length)
    park()
    for o in animated:
        o.animation_data.use_nla = True
    return out, touched, 0, end


fbx.fbx_animations = takes
# The glow pictures are inside the file. Give their bare names, not the folder this ran in.
fbx._gen_vid_path = lambda img, scene_data: (img.name + '.png', img.name + '.png')
plain_compound = fbx.elem_props_compound


def compound(elem, name, custom=False):
    """The same, but the header does not name the source file on this computer."""
    put = plain_compound(elem, name, custom)
    return lambda kind, key, value, **more: put(kind, key, '' if key == b'ApplicationNativeFile' else value, **more)


fbx.elem_props_compound = compound
energies = {l: l.energy for l in bpy.data.lights}
for l in energies:
    l.energy = 0                               # off until your program turns them up
bpy.ops.export_scene.fbx(filepath=str(OUT / f'{ID}.fbx'), object_types={'EMPTY', 'MESH', 'LIGHT'}, use_mesh_modifiers=True, use_custom_props=True,
                         apply_scale_options='FBX_SCALE_UNITS', bake_anim=True, bake_anim_use_nla_strips=True, bake_anim_use_all_actions=False,
                         bake_anim_simplify_factor=0.0, bake_anim_force_startend_keying=True, path_mode='COPY', embed_textures=True, use_metadata=False)
for l, e in energies.items():
    l.energy = e

# In the .blend the lights are ready at a usable power and only hidden; every clip is an action.
for o in objects:
    if o.type == 'LIGHT':
        o.hide_viewport = o.hide_render = True
# Each clip is one action with a slot for every part it moves. NLA tracks would be handier, but in this Blender they do not
# play reliably from one run to the next, so the file carries a short script that hands a clip to its parts instead.
for o in animated:
    ad = o.animation_data
    for t in list(ad.nla_tracks):
        ad.nla_tracks.remove(t)
    ad.action = None
text = bpy.data.texts.new('play_clip.py')
text.write(PLAY)
for o, m in rests.items():
    o.matrix_basis = m
for o in objects:
    if o.name.endswith('_On'):
        o.scale = (0, 0, 0)
    o.select_set(False)
scene.frame_set(0)
bpy.ops.wm.save_as_mainfile(filepath=str(OUT / f'{ID}.blend'), compress=True, copy=True)

report['switches'] = {n: {c[0].name: c[2] for c in ch} for n, (_, ch, _) in clips.items() if n != 'Rest' and all(isinstance(c[2], list) for c in ch)}
report.update(facts=facts, touched=sorted(f'{a} x {b}' for a, b in touched), triangles=int(sum(len(o.data.loop_triangles) or len(o.data.polygons) for o in objects if o.type == 'MESH')), nodes=len(objects),
              sure=V.get('sure', []), guess=V.get('guess', []))
(OUT / f'{ID}-rig.json').write_text(json.dumps(report, indent=1))
print('RIG', ID, 'lamps', len(lamps), 'clips', len(clips), 'lock', lock)
for k, v in report['moving'].items():
    print('  MOVE', k, v)
