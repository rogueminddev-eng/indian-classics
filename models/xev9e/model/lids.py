"""Opening lids shared by the cars: hinged panels, what lies under them, and their clearance checks.

build.py calls hang() once the fixed parts exist, engine() to fill the bay, and check() at the end.
"""
from math import cos, pi, radians, sin

import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree


def tree(obs, move=None):
    vs, ps = [], []
    for o in obs:
        k, m = len(vs), (move @ o.matrix_world if move else o.matrix_world)
        vs += [m @ v.co for v in o.data.vertices]
        ps += [[k + i for i in p.vertices] for p in o.data.polygons]
    return BVHTree.FromPolygons(vs, ps)


def family(root):
    return [o for o in root.children_recursive if o.type == 'MESH']


def hang(g, name, at, turn, panels):
    """An empty '<name> hinge' at a point on the hinge line, which lies across the car.
    turn is the opening angle about +y in degrees."""
    bpy.context.view_layer.update()
    h = g['empty'](name + ' hinge', at)
    h['turn'] = turn
    for p in panels:
        g['load_part'](p, h, **({'sharp': 60} if 'glass' in p else {}))
    return h


def ride(h, *riders):
    """Fix finished objects to a lid, by name; a trailing * takes all that begin so."""
    bpy.context.view_layer.update()
    for r in riders:
        for o in [q for q in bpy.data.objects if q.name == r or (r.endswith('*') and q.name.startswith(r[:-1]))]:
            if o.parent is None:
                w = o.matrix_world.copy()
                o.parent = h
                o.matrix_parent_inverse = h.matrix_world.inverted()
                o.matrix_world = w
    bpy.context.view_layer.update()


def check(g, hinges, minimum_new=0):
    """Swing every lid through its travel against everything that stays put. Contacts already there when shut are not counted."""
    bpy.context.view_layer.update()
    report = {}
    for h in hinges:
        mine = family(h)
        lid = tree(mine)
        others = [o for o in g['car'].objects if o.type == 'MESH' and o not in mine]
        still = tree(others)
        rest = len(lid.overlap(still))
        at, bad = h.matrix_world.translation, {}
        for f in (.06, .15, .3, .5, .75, 1):
            m = Matrix.Translation(at) @ Matrix.Rotation(radians(h['turn'] * f), 4, 'Y') @ Matrix.Translation(-at)
            pairs = tree(mine, m).overlap(still)
            if len(pairs) > rest:
                # Name what was touched, so it can be put right.
                hit = [o.name for o in others if tree(mine, m).overlap(tree([o]))]
                bad[str(round(h['turn'] * f))] = [len(pairs), hit[:6]]
        report[h.name.replace(' hinge', '')] = {'ok': not bad, 'positions': 6, 'at_rest': rest, 'failures': bad}
    return report


def bay_materials(g):
    m = g['material']
    g['M'].update({
        'alloy': m('Engine alloy', (.46, .46, .45), .75, .42),
        'iron': m('Engine iron', (.055, .058, .062), .4, .55),
        'hose': m('Engine hose', (.014, .014, .015), 0, .5),
        'case': m('Battery case', (.030, .030, .034), 0, .45),
        'bottle': m('Coolant bottle', (.78, .80, .76), 0, .35),
        'copper': m('Radiator core', (.050, .046, .042), .5, .6),
        'pos': m('Battery terminal', (.60, .03, .02), 0, .4),
    })


def under_height(g, lid, x, y):
    """Height of the lid's underside over a point."""
    hit = g['_lidtree'].ray_cast(Vector((x, y, .30)), Vector((0, 0, 1)))
    return hit[0].z if hit[0] else None


def engine(g, bonnet, x0, x1, floor, half, kind='transverse', size=(.40, .52, .34), cover='iron', drum=True, seat=0.):
    """A plausible engine bay between the bulkhead x0 and the radiator x1: engine, radiator, fan, battery, bottles and hoses.
    size is the engine's length, width and height; half is the half-width between the wheel wells; seat shifts it sideways."""
    bay_materials(g)
    mo, lathe, rbox, merged, sweep = g['mesh_object'], g['lathe'], g['rbox'], g['merged'], g['sweep']
    smooth, ell, T, frame = g['smooth_path'], g['superellipse'], Matrix.Translation, g['axis_frame']
    g['_lidtree'] = tree([o for o in family(bonnet) if 'glass' not in o.name])
    top = lambda x, y, gap=.03: (under_height(g, bonnet, x, y) or 9) - gap
    made = []

    def add(name, build, mat, **k):
        made.append(mo(name, build, mat, **k))

    tube = lambda pts, r: sweep(smooth([Vector(p) for p in pts], 6), ell(r, r, 2, 14))
    lx, wy, hz = size
    # Radiator with its tanks and fan, behind the grille.
    rz = min(top(x1, y, .035) for y in (-.25, 0, .25))
    rw, rh = min(half * 1.5, .62), min(rz - floor - .03, .40)
    zc = rz - rh / 2
    add('Radiator core', rbox((.030, rw, rh), .004, T((x1, 0, zc))), 'copper')
    add('Radiator tanks', merged(*[rbox((.044, rw + .02, .034), .010, T((x1, 0, zc + s * (rh / 2 - .012)))) for s in (1, -1)]), 'case')
    add('Radiator cap', lathe([(0, .016), (.020, .014), (.022, 0), (0, 0)], 24, T((x1, rw * .28, zc + rh / 2))), 'alloy')
    ff = frame(Vector((x1 - .050, 0, zc)), (-1, 0, 0))
    fr = min(rh, rw) * .42
    add('Fan shroud', lathe([(fr, 0), (fr + .012, 0), (fr + .012, .022), (fr, .022), (fr, 0)], 48, ff, cap=False), 'case')
    blades = [rbox((fr * .74, fr * .30, .004), .0015, ff @ Matrix.Rotation(2 * pi * i / 5, 4, 'Z') @ T((fr * .56, 0, .010)) @ Matrix.Rotation(radians(24), 4, 'X')) for i in range(5)]
    add('Fan', merged(lathe([(0, .026), (fr * .20, .024), (fr * .22, -.002), (0, -.002)], 24, ff), *blades), 'case')
    # Engine: crankcase, head and ribbed cover, set along or across the car.
    xm = (x0 + x1 - .06) / 2
    if kind == 'inline':
        xm = x0 + .05 + lx / 2
    e = T((xm, seat, 0))
    reach = [(xm + a * lx * .45, seat + b * wy * .42) for a in (-1, 0, 1) for b in (-1, 0, 1)]
    zt = min(min(top(x, y, .045 + (.085 if drum else 0)) for x, y in reach), floor + hz + .12)
    zb = max(floor + .02, zt - hz)
    h = zt - zb
    add('Engine block', rbox((lx, wy, h * .56), .025, e @ T((0, 0, zb + h * .28))), 'iron')
    add('Engine head', rbox((lx * .80, wy * .96, h * .22), .012, e @ T((0, 0, zb + h * .66))), 'alloy')
    add('Engine cover', rbox((lx * .56, wy * .92, h * .24), .030, e @ T((0, 0, zb + h * .87)), 4), cover)
    along = kind == 'inline'
    L_ = lx * .56 if along else wy * .92
    ribs = [rbox((.006, wy * .60, .006) if along else (lx * .42, .006, .006), .002, e @ T(((-L_ / 2 + L_ * (i + 1) / 7, 0, zt) if along else (0, -L_ / 2 + L_ * (i + 1) / 7, zt)))) for i in range(6)]
    add('Engine cover ribs', merged(*ribs), cover)
    cap = (lx * .20, 0) if along else (0, wy * .36)
    add('Oil filler cap', lathe([(0, .020), (.021, .018), (.023, .003), (.023, -.004), (0, -.004)], 24, e @ T((cap[0], cap[1], zt + .002))), 'hose')
    # Belt pulleys at the engine's end.
    if along:
        pf = frame(Vector((xm + lx / 2 + .004, seat, zb + h * .34)), (1, 0, 0))
        pg = frame(Vector((xm + lx / 2 + .004, seat + wy * .34, zb + h * .62)), (1, 0, 0))
    else:
        pf = frame(Vector((xm, seat - wy / 2 - .002, zb + h * .30)), (0, -1, 0))
        pg = frame(Vector((xm + lx * .32, seat - wy / 2 - .002, zb + h * .55)), (0, -1, 0))
    pulley = lambda r, f: lathe([(0, .020), (r * .3, .020), (r * .35, .010), (r * .85, .010), (r, .022), (r * .93, .013), (r, .004), (0, .0)], 40, f)
    add('Pulleys', merged(pulley(.062, pf), pulley(.036, pg)), 'alloy')
    if drum:      # round air cleaner over the carburettor
        dz = zt + .012
        add('Air cleaner', lathe([(0, .058), (.030, .058), (.034, .052), (.104, .050), (.112, .044), (.112, .006), (.104, 0), (0, 0)], 48, e @ T((-lx * .06, -wy * .06, dz))), 'iron')
        add('Air cleaner nut', lathe([(0, .070), (.010, .069), (.012, .058), (0, .058)], 16, e @ T((-lx * .06, -wy * .06, dz))), 'alloy')
    # Battery on the vehicle's left, brake and clutch reservoir ahead of the driver on the right.
    bx, by = x0 + .14, half - .115
    bz = max(floor + .22, min(top(bx + dx, by + dy, .05) for dx in (-.09, .09) for dy in (-.06, .06)) - .01)
    bt = min(top(bx + dx, by + dy, .05) for dx in (-.09, .09) for dy in (-.06, .06))
    add('Battery', merged(rbox((.20, .13, .165), .006, T((bx, by, bt - .10))), rbox((.206, .136, .022), .004, T((bx, by, bt - .020)))), 'case')
    add('Battery tray', rbox((.23, .155, .012), .003, T((bx, by, bt - .188))), 'iron')
    post = lambda s: lathe([(0, .020), (.008, .020), (.0095, 0), (0, 0)], 16, T((bx + s * .068, by - .03, bt - .009)))
    add('Battery terminal positive', merged(post(1), rbox((.032, .026, .012), .004, T((bx + .068, by - .03, bt - .001)))), 'pos')
    add('Battery terminal negative', merged(post(-1), rbox((.032, .026, .012), .004, T((bx - .068, by - .03, bt - .001)))), 'alloy')
    ry = -(half - .10)
    rt = min(top(x0 + .10, ry, .045), bt)
    add('Brake reservoir', rbox((.085, .060, .055), .014, T((x0 + .10, ry, rt - .042)), 4), 'bottle')
    add('Brake reservoir cap', lathe([(0, .014), (.019, .013), (.020, 0), (0, 0)], 24, T((x0 + .10, ry, rt - .0145))), 'case')
    add('Master cylinder', lathe([(0, 0), (.017, 0), (.017, .13), (0, .13)], 24, frame(Vector((x0 + .012, ry, rt - .085)), (1, 0, 0))), 'alloy')
    wx = x1 - .13
    wt = min(top(wx + a, ry + b, .04) for a in (-.05, .05) for b in (-.05, .05))
    add('Washer bottle', rbox((.12, .10, .15), .022, T((wx, ry + .005, wt - .095)), 4), 'bottle')
    add('Washer cap', lathe([(0, .016), (.022, .014), (.023, 0), (0, 0)], 24, T((wx, ry + .005, wt - .020))), 'hose')
    # Hoses and leads.
    hd = (xm + (lx * .42 if along else lx * .40), seat + (0 if along else wy * .20))
    add('Radiator hoses', merged(tube([(x1 - .02, rw * .30, zc + rh / 2 - .015), (x1 - .07, rw * .30, zc + rh / 2 - .010), (hd[0] + .03, hd[1], zb + h * .70), (hd[0] - .02, hd[1], zb + h * .70)], .016),
                                 tube([(x1 - .02, -rw * .32, zc - rh / 2 + .03), (x1 - .07, -rw * .30, zc - rh / 2 + .03), (hd[0] + .02, seat - wy * .20, zb + h * .30), (hd[0] - .04, seat - wy * .20, zb + h * .30)], .017)), 'hose')
    add('Battery leads', merged(tube([(bx + .068, by - .03, bt + .001), (bx + .09, by - .08, bt - .01), (xm, seat + wy * .40, zb + h * .5)], .0045),
                                tube([(bx - .068, by - .03, bt + .001), (bx - .06, by - .09, bt - .03), (x0 + .025, by - .12, bt - .12)], .0045)), 'hose')
    return made


def boot_floor(g, x0, x1, half, z, name='Boot carpet', mat='floor'):
    """Carpet over the luggage floor, with a low sill at the back."""
    g['mesh_object'](name, g['rbox']((x0 - x1, half * 2, .014), .005, Matrix.Translation(((x0 + x1) / 2, 0, z))), mat)


def front_boot(g, bonnet, x0, x1, half, floor):
    """An electric car's front boot: a lined tub between x0 and x1 under the bonnet, with covers round it."""
    bay_materials(g)
    mo, lathe, rbox, merged, T = g['mesh_object'], g['lathe'], g['rbox'], g['merged'], Matrix.Translation
    g['_lidtree'] = tree([o for o in family(bonnet) if 'glass' not in o.name])
    rim = min(under_height(g, bonnet, x, y) or 9 for x in (x0, x1) for y in (-half, 0, half)) - .045
    xm, lx = (x0 + x1) / 2, x1 - x0
    t = .014
    wall = lambda sx, sy, cx, cy: rbox((sx, sy, rim - floor), .005, T((cx, cy, (rim + floor) / 2)))
    mo('Front boot tub', merged(rbox((lx, half * 2, t), .005, T((xm, 0, floor))), wall(t, half * 2, x0, 0), wall(t, half * 2, x1, 0), wall(lx, t, xm, half), wall(lx, t, xm, -half)), 'case')
    edge = [(x0 - .02, -half - .02), (x1 + .02, -half - .02), (x1 + .02, half + .02), (x0 - .02, half + .02)]
    mo('Front boot rim', merged(*[g['bar']((*a, rim), (*b, rim), .040, .016, .006) for a, b in zip(edge, edge[1:] + edge[:1])]), 'hose')
    mo('Front boot carpet', rbox((lx - .04, half * 2 - .04, .010), .004, T((xm, 0, floor + .012))), 'floor')
    mo('Front boot lamp', rbox((.030, .055, .006), .002, T((x0 + .010, 0, rim - .05)) @ Matrix.Rotation(radians(90), 4, 'Y')), 'chrome')
    ry = -(half + .10)
    top = lambda x, y: (under_height(g, bonnet, x, y) or rim + .06) - .05
    z = min(top(x0 + .06, ry), rim)
    mo('Brake reservoir', rbox((.085, .060, .055), .014, T((x0 + .06, ry, z - .042)), 4), 'bottle')
    mo('Brake reservoir cap', lathe([(0, .014), (.019, .013), (.020, 0), (0, 0)], 24, T((x0 + .06, ry, z - .0145))), 'case')
    z = min(top(x0 + .06, -ry), rim)
    mo('Washer cap', lathe([(0, .016), (.022, .014), (.023, 0), (.020, -.10), (0, -.10)], 24, T((x0 + .06, -ry, z - .020))), 'hose')
