"""Signed-distance description of a Hindustan Ambassador-style saloon.

Units are metres. +x points forward, +y to the car's left, +z up and the
ground is z = 0. The middle of the wheelbase sits at x = 0. Every function
accepts broadcastable NumPy arrays, so the same field drives marching cubes,
surface anchors for trim placement and the ground shadow.

Proportions follow the published Ambassador figures: 4.33 m long, 1.66 m wide,
1.59 m tall, with a 2.464 m wheelbase on 15 inch wheels. Everything else is
inferred from the familiar silhouette, so treat panel depths as approximate.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator

WHEELBASE = 2.464
AXLE_X = WHEELBASE / 2
# The wheels sit forward in the body: a long front wing behind the front wheel,
# a deep cut in the rear door round the back wheel and a long boot.
AXLE_OFFSET = 0.10
AXLES = (AXLE_X + AXLE_OFFSET, -AXLE_X + AXLE_OFFSET)
AXLE_Z = 0.322           # 165/80 R15 rolling radius
TRACK_Y = 0.68
ARCH_R, ARCH_Z = 0.39, 0.35
WHEELHOUSE = (.415, 0.545)   # inner walls, front and rear: the front ones leave room to steer
SHELL = 0.024            # sheet plus trim thickness
GAP = 0.004              # half of each shut line
EDGE = 0.007             # rounding of cut edges (door shuts, window openings)


def curve(xs, ys):
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    order = np.argsort(xs)
    f = PchipInterpolator(xs[order], ys[order], extrapolate=True)
    lo, hi = min(xs), max(xs)
    return lambda x: f(np.clip(x, lo, hi))


def smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k * .25


def smax(a, b, k):
    return -smin(-a, -b, k)


def sstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


# Plan half-width of the lower body, front to rear.
plan = curve([2.09, 2.04, 1.97, 1.85, 1.6, 1.2, .6, -.6, -1.2, -1.6, -1.9, -2.06, -2.16],
             [.66, .745, .785, .808, .82, .824, .824, .824, .824, .818, .795, .745, .68])
# Height along the centre line: domed bonnet, belt under the glass, falling boot.
centre = curve([2.1, 2.06, 2.0, 1.92, 1.8, 1.55, 1.1, .85, .6, -1.1, -1.3, -1.5, -1.7, -1.9, -2.02, -2.12, -2.19],
               [.83, .912, .972, 1.01, 1.033, 1.05, 1.056, 1.052, 1.048, 1.046, 1.025, .995, .958, .91, .862, .79, .71])
# Height of the wing crowns either side of the bonnet and boot lid.
crown = curve([2.09, 2.0, 1.85, 1.55, 1.2, .6, -.9, -1.25, -1.6, -1.85, -2.0, -2.1, -2.17, -2.2, -2.24],
              [.95, .99, 1.012, 1.022, 1.028, 1.036, 1.032, 1.058, 1.035, 1.01, .99, .975, .955, .90, .76])
# The ends were first drawn by eye. Photo measurements (a side-on shot, and
# vanishing-point reconstruction of a three-quarter view) put the headlamps and
# grille about 12 cm nearer the front wheels and the tail about 6 cm further back,
# with the cabin and doors already right. So the lower body is drawn in "design"
# x, which matches the actual x through the cabin and is squeezed ahead of the
# windscreen and stretched behind the rear doors.
NOSE_FROM, NOSE_GAIN = 1.15, .1645
TAIL_FROM, TAIL_GAIN = -1.30, .0659


def _ramp(t, w=.12):
    """max(t, 0) with a rounded knee, so the remap keeps the surface smooth."""
    t = np.asarray(t, float)
    return np.where(t > w, t, np.where(t < -w, 0., (t + w) ** 2 / (4 * w)))


def design_x(x):
    return x + NOSE_GAIN * _ramp(x - NOSE_FROM) + TAIL_GAIN * _ramp(TAIL_FROM - x)


_XA = np.linspace(-2.6, 2.6, 5201)
_XD = design_x(_XA)


def actual_x(xd):
    """Inverse of design_x: where a design-space x lands on the car."""
    return np.interp(xd, _XD, _XA)


floor_z = curve([2.12, 1.96, 1.6, -1.6, -1.98, -2.16], [.45, .37, .29, .29, .36, .44])


def lower(x, y, z):
    xa, x = x, design_x(x)
    ay = np.abs(y)
    # Tumble-under to the sill and a rounded shoulder up to the belt.
    width = plan(x) - .1 * sstep(.62, .28, z) ** 1.3 - .06 * sstep(.8, 1.07, z) ** 1.3
    # Rear wings swell slightly over the back wheels.
    width = width + .011 * np.exp(-((x + 1.42) / .42) ** 2) * np.exp(-((z - .74) / .16) ** 2)
    # A faint crease carries the front wing's top line back along the doors.
    width = width + .0032 * np.exp(-((z - .9) / .011) ** 2) * sstep(2.0, 1.85, x) * sstep(-2.1, -1.95, x)
    side = ay - width
    bonnet = sstep(.87, 1.07, x)         # 1 over the bonnet
    boot = sstep(-1.25, -1.45, x)        # 1 over the boot
    lid = bonnet + boot
    c = centre(x) - lid * (.032 + .014 * bonnet) * (ay / .5) ** 2
    # Valleys where the bonnet meets the wings;
    # the boot lid sits deeper between the rear wings.
    c = c - (bonnet * .03 + boot * .055) * np.exp(-((ay - .5) / .045) ** 2)
    top_z = c + (crown(x) - c) * sstep(.42 + .08 * boot, .64, ay) * lid
    top = z - top_z
    bottom = floor_z(x) - z
    # The rear wing tops keep a crisper edge: the hips that run to the tail lamps.
    f = smax(side, top, .11 - .06 * boot)
    f = smax(f, bottom, .05)
    # Front face: bowed in plan, tucked under below the bumper. Above the arched
    # grille top the bonnet's beak rolls back, and either side of the grille the
    # bonnet's front corners are cut back in a V towards the lamps.
    gt = grille_top(np.minimum(ay, .44))
    nose = x - (2.035 - .08 * (y / .8) ** 2 - .035 * sstep(.58, .38, z) - .022 * sstep(gt + .01, gt + .1, z)
                - .07 * sstep(gt - .005, gt + .07, z) * sstep(.12, .5, ay) * sstep(.64, .47, ay))
    # The rear wing tips stand out behind the boot lid as low fins that carry the
    # tail lamps, with a crisper edge than the rounded boot.
    fin = sstep(.47, .57, ay) * sstep(.45, .55, z)
    tail = (-2.15 + .075 * (y / .8) ** 2 * (1 - fin) + .005 * fin + .025 * sstep(.6, .36, z)) - x
    f = smax(f, nose, .1)
    f = smax(f, tail, .15 - .07 * fin)
    # Headlamp nacelles carried forward by the wings, cut flat for the lamp.
    for sy in (1, -1):
        px, py, pz = np.clip(x, 1.6, 2.1) - x, sy * LAMP_Y - y, LAMP_Z - z
        pod = np.sqrt(px * px + py * py + pz * pz) - .135
        # Cut flat round the lamp; the top runs further forward as a hood.
        pod = smax(pod, x - LAMP_X - .05 - .25 * np.maximum(z - LAMP_Z, 0), .01)
        f = smin(f, pod, .11)
        # The lamp's chrome bucket sits back in the nacelle under that hood.
        cup = np.maximum(np.sqrt((y - sy * LAMP_Y) ** 2 + (z - LAMP_Z) ** 2) - .114, LAMP_X - .01 - x)
        f = smax(f, -cup, .008)
    # Arched grille opening between the wings; the grille itself stands in front.
    opening = np.maximum(sd_poly(y, z, GRILLE) - .006, 1.96 - x)
    f = smax(f, -opening, .012)
    # Wheel arches run through the body as a tunnel, hidden in shadow.
    for ax, wall in zip(AXLES, WHEELHOUSE):
        arch = ARCH_R - np.sqrt((xa - ax) ** 2 + (z - ARCH_Z) ** 2)
        # Inner wheelhouse walls stop the arch at the tyre's inner face.
        arch = smin(arch, np.abs(y) - wall, .02)
        f = smax(f, arch, .02)
    return f


# The grille's top is a broad arch under the bonnet's beak, flat in the middle
# and rounding down to the corners (photo-fitted: about .86 m on the centre
# line, .78 m at the outer corners).
GRILLE_TOP, GRILLE_ARCH, GRILLE_POW, GRILLE_BASE = .858, .078, 2.6, .555


def grille_top(y):
    return GRILLE_TOP - GRILLE_ARCH * (np.abs(np.asarray(y)) / .44) ** GRILLE_POW


def grille_face(y, z):
    """Forward-most x of the convex grille."""
    return 2.062 - .05 * (np.asarray(y) / .44) ** 2 - .02 * ((np.asarray(z) - .67) / .14) ** 2


_gy = np.linspace(.44, -.44, 15)
GRILLE = np.array([(-.43, GRILLE_BASE), (.43, GRILLE_BASE)] + [(v, grille_top(v)) for v in _gy])
LAMP_X, LAMP_Y, LAMP_Z = 1.975, .59, .82


def wheelhouse(x, y, z):
    """Positive inside the arch cut, about zero on the wheelhouse surfaces."""
    c = -np.inf
    for ax, wall in zip(AXLES, WHEELHOUSE):
        arch = ARCH_R - np.sqrt((x - ax) ** 2 + (z - ARCH_Z) ** 2)
        c = np.maximum(c, smin(arch, np.abs(y) - wall, .02))
    return c


# Side profile of the glasshouse on the centre line: raked, curved screen,
# arched roof and a long sloping backlight that runs into the boot.
_ROOF = PchipInterpolator(
    [-1.52, -1.42, -1.3, -1.15, -1.0, -.85, -.6, -.3, .1, .35, .52, .62, .75, .9, 1.04],
    [1.0, 1.06, 1.19, 1.36, 1.485, 1.548, 1.585, 1.593, 1.584, 1.548, 1.475, 1.39, 1.24, 1.05, .98])
_DROOF = _ROOF.derivative()


def cabin_width(x, z):
    return .772 - .19 * sstep(1.04, 1.62, z) ** 1.1 - .028 * sstep(.25, .8, np.abs(x + .22))


def cabin(x, y, z):
    ay = np.abs(y)
    curv = (ay / .65) ** 2
    # Screen and backlight wrap round: their edges sit further back/forward at the sides.
    xw = np.clip(x + curv * (.035 * sstep(-.2, .4, x) - .07 * sstep(-.6, -1.1, x)), -1.52, 1.04)
    h = _ROOF(xw) - .072 * (ay / .62) ** 2.2
    top = (z - h) / np.sqrt(1 + _DROOF(xw) ** 2)
    f = smax(ay - cabin_width(x, z), top, .075)
    f = smax(f, np.maximum(x - 1.02, -1.5 - x), .02)
    return smax(f, .9 - z, .01)


def solid(x, y, z):
    # A tight fillet along the belt, opened up where the C-pillar lands on the
    # rear wings' hips so the two surfaces flow together without a fold.
    k = .018 + .03 * np.exp(-((x + 1.25) / .22) ** 2)
    return smin(lower(x, y, z), cabin(x, y, z), k)


def sd_poly(px, pz, pts):
    pts = np.asarray(pts, float)
    px, pz = np.broadcast_arrays(px, pz)
    d = (px - pts[0, 0]) ** 2 + (pz - pts[0, 1]) ** 2
    s = np.ones_like(d)
    j = len(pts) - 1
    for i in range(len(pts)):
        ex, ez = pts[j] - pts[i]
        wx, wz = px - pts[i, 0], pz - pts[i, 1]
        t = np.clip((wx * ex + wz * ez) / (ex * ex + ez * ez), 0, 1)
        bx, bz = wx - ex * t, wz - ez * t
        d = np.minimum(d, bx * bx + bz * bz)
        c1, c2, c3 = pz >= pts[i, 1], pz < pts[j, 1], ex * wz > ez * wx
        flip = (c1 & c2 & c3) | (~c1 & ~c2 & ~c3)
        s = np.where(flip, -s, s)
        j = i
    return s * np.sqrt(d)


def rounded(px, pz, pts, r):
    return sd_poly(px, pz, pts) - r


def outline(pts, r):
    """A side-view outline (x, z) given by its true edges, rounded by r at the corners.

    Each edge moves inward by r (mitred), so rounded() puts the edges back where
    they were drawn with radius-r corners.
    """
    p = np.asarray(pts, float)
    area = np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    d = np.roll(p, -1, 0) - p
    n = np.stack([-d[:, 1], d[:, 0]], 1) / np.hypot(*d.T)[:, None] * np.sign(area)
    out = []
    for i in range(len(p)):
        j = i - 1
        a0, n0, d0 = p[j] + n[j] * r, n[j], d[j]
        a1, n1, d1 = p[i] + n[i] * r, n[i], d[i]
        m = np.array([d0, -d1]).T
        t = np.linalg.solve(m, a1 - a0)[0] if abs(np.linalg.det(m)) > 1e-9 else 1
        out.append(a0 + d0 * t)
    return [tuple(q) for q in out], r


# Side-view outlines (x, z) of the openings and doors, as drawn on the car.
VENT_WINDOW = outline([(.706, 1.10), (.545, 1.10), (.545, 1.281)], .016)
FRONT_WINDOW = outline([(.515, 1.10), (.03, 1.10), (.03, 1.452), (.394, 1.452), (.515, 1.315)], .03)
REAR_WINDOW = outline([(-.085, 1.10), (-.9, 1.10), (-.715, 1.43), (-.085, 1.458)], .05)
FRONT_DOOR = outline([(.88, .37), (-.008, .37), (-.008, 1.492), (.392, 1.492), (.76, 1.078), (.88, 1.04)], .028)
REAR_DOOR = outline([(-.052, .37), (-.68, .37), (-.70, .45), (-.73, .53), (-.775, .60), (-.83, .665),
                     (-.895, .715), (-.95, .748), (-1.0, .77), (-1.005, 1.07), (-.775, 1.492), (-.052, 1.492)], .028)
SIDE_ONLY = .42


def side_cut(x, y, z, outline):
    pts, r = outline
    return np.maximum(rounded(x, z, pts, r), SIDE_ONLY - np.abs(y))


def screen_cut(x, y, z):
    q = rounded(y, z, [(-.62, 1.16), (.62, 1.16), (.47, 1.415), (-.47, 1.415)], .065)
    # Stay ahead of the A-pillar line, which is also the front door's leading edge.
    ahead = (x - .392) * .747 + (z - 1.492) * .664
    q = np.maximum(q, .016 - ahead - 8 * np.maximum(.4 - np.abs(y), 0))
    return np.maximum(q, .2 - x)


def backlight_cut(x, y, z):
    q = rounded(y, z, [(-.46, 1.15), (.46, 1.15), (.37, 1.375), (-.37, 1.375)], .07)
    return np.maximum(q, x + .9)


def windows(x, y, z):
    w = np.minimum(side_cut(x, y, z, FRONT_WINDOW), side_cut(x, y, z, REAR_WINDOW))
    w = np.minimum(w, side_cut(x, y, z, VENT_WINDOW))
    return np.minimum(w, np.minimum(screen_cut(x, y, z), backlight_cut(x, y, z)))


def door_region(x, y, z, outline, sign):
    # Keep only the outer side skin: inboard of this lies the cabin.
    # Above the belt the door frame curves inboard with the glass, most at the vent.
    reach = .07 + (.05 + .08 * sstep(.47, .72, x)) * sstep(1.0, 1.15, z) + .08 * sstep(1.22, 1.42, z) * sstep(-.06, -.01, x)
    inboard = np.where(z < 1.0, .64, cabin_width(x, z) - reach)
    return np.maximum(rounded(x, z, *outline), inboard - sign * y)


DOORS = {"Door FL": (FRONT_DOOR, 1), "Door FR": (FRONT_DOOR, -1),
         "Door RL": (REAR_DOOR, 1), "Door RR": (REAR_DOOR, -1)}


def bonnet_region(x, y, z):
    """The bonnet between the wing valleys, from the cowl over the beak to just above the grille."""
    ay = np.abs(y)
    lip = np.where(x > 1.74, grille_top(np.minimum(ay, .44)) + .02, .78)
    side = np.interp(x, [1.70, 1.82], [.5, .452])          # clear of the lamp rims
    return np.maximum(np.maximum(ay - side, 1.0 - x), lip - z)


def boot_region(x, y, z):
    return np.maximum(np.maximum(np.abs(y) - .5, x + 1.5), .552 - z)


LIDS = {'Bonnet': bonnet_region, 'Boot': boot_region}
LID_GAP = .003


def shell(x, y, z):
    f = solid(x, y, z)
    s = np.maximum(f, -f - SHELL)
    return smax(s, -windows(x, y, z), EDGE)


def body(x, y, z):
    s = shell(x, y, z)
    for outline, sign in DOORS.values():
        s = smax(s, GAP - door_region(x, y, z, outline, sign), EDGE)
    for region in LIDS.values():
        s = smax(s, LID_GAP - region(x, y, z), .004)
    return s


def lid(name):
    return lambda x, y, z: smax(shell(x, y, z), LIDS[name](x, y, z) + LID_GAP, .004)


def door(name):
    outline, sign = DOORS[name]
    return lambda x, y, z: smax(shell(x, y, z), door_region(x, y, z, outline, sign) + GAP, EDGE)


def glass(x, y, z):
    f = solid(x, y, z)
    pane = np.abs(f + SHELL * .45) - .0052
    return np.maximum(pane, windows(x, y, z) - .006)


# Bumper bars, in actual x: the centre line of the bar, where it ends along the
# sides, and its height.
BUMPER = {1: (1.98, 1.75, .485), -1: (-2.22, -1.9, .462)}
BUMPER_SIDE = .79


def bumper(sign):
    """Heavy chrome bar: a rounded section swept across the end of the car, round
    the corners and back along the sides towards the wheel arches."""
    fx, end, zc = BUMPER[sign]
    def f(x, y, z):
        ay = np.abs(y)
        u = sign * x
        # Plan of the bar's centre line: a bowed end line joined to the side line
        # by a rounded corner.
        g = smax(u - (sign * fx - .07 * (ay / .8) ** 2), ay - BUMPER_SIDE, .22)
        bar = smax(np.abs(g) - .034, np.abs(z - zc) - .058, .045)
        # A slight lip along the top edge catches the light like the real bar.
        bar = smin(bar, smax(np.abs(g + .004) - .03, np.abs(z - zc - .055) - .012, .01), .02)
        return smax(bar, sign * end - u, .03)
    return f


def surface(fn, start, direction, length=.6, steps=60):
    """Find the first zero crossing along a ray, for placing trim on the skin."""
    start, direction = np.asarray(start, float), np.asarray(direction, float)
    ts = np.linspace(0, length, steps)
    pts = start + ts[:, None] * direction
    v = fn(pts[:, 0], pts[:, 1], pts[:, 2])
    i = np.argmax(np.sign(v) != np.sign(v[0]))
    a, b = ts[i - 1], ts[i]
    for _ in range(40):
        m = (a + b) / 2
        p = start + m * direction
        if np.sign(fn(*p)) == np.sign(v[0]):
            a = m
        else:
            b = m
    return (start + (a + b) / 2 * direction).tolist()
