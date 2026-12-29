"""Cabin fittings shared by the cars: gauges, pedals, levers, mirror and seat posts.

build.py calls fit(globals(), ...) after its seats, dashboard and steering wheel exist.
"""
from math import cos, pi, radians, sin

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree


def tree(*names):
    """Collision tree of named objects in world space."""
    vs, ps = [], []
    for n in names:
        o = bpy.data.objects[n]
        k = len(vs)
        vs += [o.matrix_world @ v.co for v in o.data.vertices]
        ps += [[k + i for i in p.vertices] for p in o.data.polygons]
    return BVHTree.FromPolygons(vs, ps)


def glyphs(g, name, items, mat, depth=.0004, parent=None):
    """Several short texts, each (body, size, frame), joined in one mesh."""
    bm = bmesh.new()
    for i, (body, size, frame) in enumerate(items):
        ob = g['text_object'](f'{name} {i}', body, size, frame, mat, depth)
        bm.from_mesh(ob.data)
        me = ob.data
        bpy.data.objects.remove(ob)
        bpy.data.meshes.remove(me)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(g['M'][mat])
    return g['link'](bpy.data.objects.new(name, me), parent)


def letters(g, name, text, size, points, mat, depth=.0012, lift=.0):
    """Lettering that follows a curved panel: points(t) gives a position and normal, t in 0..1."""
    n = len(text)
    items = []
    for i, c in enumerate(text):
        p, nrm = points((i + .5) / n)
        items.append((c, size, g['axis_frame'](p + nrm * lift, nrm)))
    return glyphs(g, name, items, mat, depth)


def gauge(g, name, frame, r, top, step, value=0, fine=2, labels=None, sweep=270, bezel='chrome', unit=''):
    """A round instrument: black face, white scale, red needle, raised rim. frame z faces the driver."""
    mo, lathe, rbox, merged = g['mesh_object'], g['lathe'], g['rbox'], g['merged']
    mo(name, lathe([(0, .0010), (r * .97, .0010), (r, -.002)], 48, frame), 'gauge')
    mo(name + ' bezel', lathe([(r * .95, .0012), (r * .965, .0060), (r * 1.02, .0068), (r * 1.06, .004), (r * 1.06, -.010)], 48, frame, cap=False), bezel)
    a0 = radians(90 + sweep / 2)
    count = int(round(top / step))
    ang = lambda v: a0 - radians(sweep) * v / top
    ticks, items = [], []
    for i in range(count * fine + 1):
        major = i % fine == 0
        a = ang(i * step / fine)
        ln, w = (r * .13, r * .030) if major else (r * .075, r * .018)
        ticks.append(rbox((ln, w, .0006), .0002, frame @ Matrix.Rotation(a, 4, 'Z') @ Matrix.Translation((r * .90 - ln / 2, 0, .0013)), 1))
        if major and labels is not False:
            t = labels[i // fine] if labels else f'{i // fine * step:g}'
            if t:
                items.append((t, r * .20, frame @ Matrix.Translation((r * .60 * cos(a), r * .60 * sin(a), .0011))))
    if unit:
        items.append((unit, r * .17, frame @ Matrix.Translation((0, -r * .40, .0011))))
    mo(name + ' scale', merged(*ticks), 'marks')
    if items:
        glyphs(g, name + ' figures', items, 'marks', .0003)
    a = ang(value)
    needle = frame @ Matrix.Rotation(a, 4, 'Z')
    mo(name + ' needle', merged(rbox((r * .80, r * .035, .0008), .0003, needle @ Matrix.Translation((r * .28, 0, .0032)), 1),
                                lathe([(0, .0052), (r * .08, .0048), (r * .10, .0010)], 20, frame)), 'needle')


def fit(g, steer, floor_z, floor_x, bulkhead_x, width, bulkhead_h, pedal_y, lever=None, column=None, mirror=None, posts=(), bulkhead=True, hub=.03, clutch=True):
    M, material = g['M'], g['material']
    mo, lathe, rbox, merged, bar = g['mesh_object'], g['lathe'], g['rbox'], g['merged'], g['bar']
    sweep, smooth_path, superellipse = g['sweep'], g['smooth_path'], g['superellipse']

    # Floor carried forward to a bulkhead, so the footwell is closed.
    mo('Footwell floor', rbox((bulkhead_x - floor_x + .04, width, .024), .008, Matrix.Translation(((bulkhead_x + floor_x) / 2 - .01, 0, floor_z - .0135))), 'floor')
    if bulkhead:
        mo('Bulkhead', rbox((.02, width, bulkhead_h), .008, Matrix.Translation((bulkhead_x, 0, floor_z + bulkhead_h / 2 - .02))), 'under')

    # Hanging pedals, throttle on the right.
    xb = bulkhead_x - .008
    for name, dy, w, h, long in (('Clutch pedal', .115, .052, .046, 0), ('Brake pedal', .0, .052, .046, 0), ('Accelerator pedal', -.105, .034, .085, .012))[0 if clutch else 1:]:
        y = pedal_y + dy
        pad = Vector((xb - .135, y, floor_z + .145 - long))
        arm = smooth_path([(xb, y, floor_z + .37), (xb - .035, y, floor_z + .33), (xb - .060, y, floor_z + .23), pad + Vector((.006, 0, .004))], 4)
        mo(name, merged(sweep(arm, superellipse(.0045, .0075, 3, 12), (0, 1, 0)),
                        rbox((.008, w, h), .003, Matrix.Translation(pad) @ Matrix.Rotation(radians(-32), 4, 'Y'))), 'black')
        mo(name + ' rubber', merged(*[rbox((.006, w * .9, .0045), .0018, Matrix.Translation(pad) @ Matrix.Rotation(radians(-32), 4, 'Y') @ Matrix.Translation((-.0045, 0, q)))
                                      for q in [(-.5 + (i + .5) / 5) * h * .86 for i in range(5)]]), 'tyre')

    if lever:       # floor change: gaiter, cranked lever and knob
        base, top = map(Vector, lever)
        up = Matrix.Translation(base)
        mo('Gear lever gaiter', lathe([(.052, -.004), (.050, .006), (.040, .012), (.041, .020), (.030, .028), (.031, .036), (.020, .046), (.020, .052), (.0085, .062)], 28, up, cap=False), 'rubber' if 'rubber' in M else 'tyre')
        d = top - base
        mo('Gear lever', sweep(smooth_path([base + Vector((0, 0, .01)), base + d * .35 + Vector((.012, 0, 0)), base + d * .75 + Vector((.010, 0, 0)), top], 5), superellipse(.0062, .0062, 2, 14), (0, 1, 0)), 'chrome')
        mo('Gear knob', lathe([(.010, -.014), (.019, -.004), (.0225, .012), (.019, .026), (.010, .033), (0, .035)], 28, Matrix.Translation(top)), 'bakelite')
    if column:      # column change on the left, lamp and horn stalk on the right
        for name, sy, ln, back in (('Gear lever', 1, column[0], .10), ('Indicator stalk', -1, column[1], .075)):
            root = steer @ Vector((0, 0, -back))
            tip = steer @ Vector((-sy * ln, .015, -back + .030))
            mo(name, sweep(smooth_path([root, root + (tip - root) * .5 + (steer.to_3x3() @ Vector((0, 0, -.006))), tip], 5), superellipse(.0045, .0045, 2, 12), (0, 0, 1)), 'chrome')
            mo(name + ' knob', lathe([(.005, -.014), (.0105, -.006), (.012, .008), (.008, .017), (0, .019)], 24, g['axis_frame'](tip, tip - root)), 'bakelite')
    else:           # two slim stalks behind the wheel
        for name, sy in (('Wiper stalk', 1), ('Indicator stalk', -1)):
            root = steer @ Vector((0, 0, -.062))
            tip = steer @ Vector((-sy * .125, .012, -.045))
            mo(name, sweep([root, root + (tip - root) * .4, root + (tip - root) * .7, tip], superellipse(.0065, .0045, 2.6, 14), (0, 0, 1), scale=[(.8, .8), (.9, .9), (1.1, 1.2), (1.1, 1.1)]), 'black')
        mo('Column shroud', lathe([(.034, -.048), (.040, -.060), (.041, -.12), (.034, -.17)], 28, steer), 'black')

    if mirror:      # inside mirror hung from the header above the screen
        c = Vector(mirror)
        hit = tree('Body').ray_cast(c + Vector((.012, 0, .02)), Vector((0, 0, 1)))[0]
        head = Matrix.Translation(c) @ Matrix.Rotation(radians(8), 4, 'Y')
        mo('Interior mirror', rbox((.020, .215, .056), .0095, head), 'black')
        mo('Interior mirror glass', rbox((.0024, .199, .043), .0011, head @ Matrix.Translation((-.0100, 0, 0))), 'reflector')
        if hit:
            mo('Interior mirror stem', merged(bar(c + Vector((.006, 0, .010)), hit + Vector((0, 0, .004)), .011, .008, .003, (1, 0, 0)),
                                              rbox((.030, .042, .008), .003, Matrix.Translation(hit - Vector((0, 0, .002))))), 'black')
        else:
            print('NO HEADER FOR MIRROR')
    if posts:       # chromed rods between seat back and head restraint
        rods = []
        for a, b in posts:
            a, b = Vector(a), Vector(b)
            for dy in (-.055, .055):
                rods.append(lathe([(0, 0), (.0055, 0), (.0055, (b - a).length), (0, (b - a).length)], 14, g['axis_frame'](a + Vector((0, dy, 0)), b - a)))
        mo('Headrest posts', merged(*rods), 'chrome')
