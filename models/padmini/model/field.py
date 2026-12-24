"""Signed-distance description of a Premier Padmini (the Indian-built Fiat 1100 D).

Units are metres. +x points forward, +y to the car's left, +z up and the
ground is z = 0. The middle of the wheelbase sits at x = 0. Every function
accepts broadcastable NumPy arrays, so the same field drives marching cubes,
surface anchors for trim placement and the ground shadow.

Proportions follow the published Padmini figures: 3.93 m long, 1.46 m wide,
1.47 m tall, with a 2.34 m wheelbase on 5.20-14 tyres. Side-view heights, the
overhangs, the door shut lines and the arches were read off photographs that
were rectified onto the side plane using the wheels (hub, tyre top and tyre
foot of both wheels against the known wheelbase and tyre size).
"""
import numpy as np
from scipy.interpolate import PchipInterpolator

WHEELBASE = 2.34
AXLE_X = WHEELBASE / 2
AXLE_OFFSET = 0.0        # x = 0 at mid-wheelbase; overhangs .68 front, .91 rear (to the bumpers)
AXLES = (AXLE_X + AXLE_OFFSET, -AXLE_X + AXLE_OFFSET)
AXLE_Z = 0.295           # 5.20-14 rolling radius
TRACK_Y = 0.615          # 1.23 m track
ARCH_R, ARCH_Z = 0.345, 0.325
ARCH_DX = .033          # the openings sit a little ahead of the hubs
LIP_W, LIP_H = .052, .010   # rolled flare round each opening
WHEELHOUSE = (.385, 0.50)   # inner walls, front and rear: the front ones leave room to steer
SHELL = 0.022            # sheet plus trim thickness
GAP = 0.004              # half of each shut line
EDGE = 0.006             # rounding of cut edges (door shuts, window openings)
CREASE_Z = 0.80          # the side crease that carries the chrome strip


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


def ramp(t, w=.01):
    """max(t, 0) with a rounded knee of half-width w: a crisp but smooth crease."""
    t = np.asarray(t, float)
    return np.where(t > w, t, np.where(t < -w, 0., (t + w) ** 2 / (4 * w)))


# The lower body is drawn in design x. Behind the rear wheel arch design x is
# squeezed into actual x: three cameras fitted to rear three-quarter photos
# (wheels, door handles and fuel flap as control points, the tail lamps solved
# as a symmetric pair) put the tail lamp lenses at x = -1.96 +- .03, which makes
# the car 3.93 m long over the overriders, its published length.
REAR_X0, REAR_K = -1.55, .94


def design_x(x):
    """Design x of an actual x."""
    x = np.asarray(x, float)
    return np.where(x < REAR_X0, REAR_X0 + (x - REAR_X0) / REAR_K, x)


def actual_x(xd):
    """Actual x of a design x."""
    xd = np.asarray(xd, float)
    return np.where(xd < REAR_X0, REAR_X0 + (xd - REAR_X0) * REAR_K, xd)


_XD = np.linspace(-2.6, 2.6, 5201)
_XA = actual_x(_XD)


# Plan half-width at the crease, front to rear: slab sides, the lamp corners
# held out nearly to full width at both ends.
plan = curve([1.79, 1.772, 1.745, 1.70, 1.6, 1.4, 1.17, .7, -.2, -1.0, -1.3, -1.66, -1.87, -1.985, -2.02, -2.05, -2.07],
             [.60, .622, .634, .652, .680, .704, .717, .725, .735, .723, .710, .676, .634, .600, .586, .566, .54])


# Height along the centre line: bonnet falling to its front lip over the grille,
# belt under the glass, long flat boot lid.
centre = curve([1.79, 1.772, 1.75, 1.71, 1.645, 1.5, 1.25, 1.0, .9, .7, 0, -1.2, -1.35, -1.55, -1.8, -1.93, -1.99, -2.03, -2.055],
               [.762, .795, .818, .838, .858, .888, .922, .948, .958, .985, 1.0, 1.0, .985, .965, .94, .918, .90, .872, .83])
# Height of the wing tops either side of the bonnet and boot lid: the front wings
# stand above the bonnet as brows over the lamps; the rear wings end in low fins.
crown = curve([1.80, 1.78, 1.735, 1.65, 1.45, 1.2, .9, .6, 0, -1.2, -1.4, -1.7, -1.9, -1.99, -2.04, -2.065],
              [.86, .887, .900, .912, .926, .944, .966, .99, 1.0, 1.0, .980, .945, .922, .911, .902, .87])
floor_z = curve([1.81, 1.73, 1.5, -1.6, -1.98, -2.08], [.32, .29, .26, .26, .32, .37])
# The side crease and its chrome strip: level along the doors, falling to the tail lamps.
crease = curve([1.75, .7, -.2, -1.0, -1.6, -2.03], [.798, .813, .814, .802, .788, .770])

LAMP_X, LAMP_Y, LAMP_Z = 1.775, .53, .784        # headlamp face centre, right out at the wing corners
TAIL_X, TAIL_Y, TAIL_Z = -2.045, .558, .785      # tail lamp pod centre (design x)
GRILLE_Y, GRILLE_Z0, GRILLE_Z1, GRILLE_R = .402, .538, .768, .03
NOSE_X, TAIL_PANEL_X = 1.765, -2.036


def seam_y(x):
    """Half-width of the bonnet and boot lid at design x: their shut lines beside the wings."""
    x = np.asarray(x, float)
    return np.where(x > 0, .475 + .035 * sstep(1.73, .72, x), .600 - .035 * sstep(-1.45, -2.0, x))


def rbox2(py, pz, hy, hz, r):
    """Signed distance to a rounded rectangle in the (y, z) plane."""
    qy, qz = np.abs(py) - hy + r, np.abs(pz) - hz + r
    return np.hypot(np.maximum(qy, 0), np.maximum(qz, 0)) + np.minimum(np.maximum(qy, qz), 0) - r


def grille_sd(y, z):
    zc, hz = (GRILLE_Z0 + GRILLE_Z1) / 2, (GRILLE_Z1 - GRILLE_Z0) / 2
    return rbox2(y, z - zc, GRILLE_Y, hz, GRILLE_R)


def nose_x(y, z):
    """Front face: gently bowed in plan, tucked under below the bumper and rolled
    back into the bonnet's front lip above the grille."""
    return (NOSE_X - .03 * (y / .66) ** 2 - .04 * sstep(.46, .32, z) - .012 * sstep(.80, .84, z))


def tail_x(y, z):
    return TAIL_PANEL_X + .028 * (y / .66) ** 2 + .035 * sstep(.47, .34, z)


def lower(x, y, z):
    x = design_x(x)
    ay = np.abs(y)
    # The side: widest along the crease, leaning in above it to the belt and
    # tucking under below it to the sill.
    cz = crease(x)
    width = plan(x) - .16 * ramp(z - cz) - .05 * ramp(cz - z) - .03 * sstep(.48, .3, z) ** 1.5
    # Each wheel opening has a rolled flare standing proud of the side.
    xa = actual_x(x)
    for ax in AXLES:
        d = np.sqrt((xa - ax - ARCH_DX) ** 2 + (z - ARCH_Z) ** 2) - ARCH_R
        width = width + LIP_H * sstep(-.02, .012, d) * sstep(LIP_W + .016, LIP_W - .010, d) + LIP_H * sstep(-.02, -.03, d)
    side = ay - width
    bonnet = sstep(.86, .98, x)          # 1 over the bonnet
    boot = sstep(-1.18, -1.3, x)         # 1 over the boot
    lid = bonnet + boot
    c = centre(x) - lid * .016 * (ay / .5) ** 2
    # Shallow valleys where the bonnet and boot lid meet the wings.
    c = c - (bonnet * .012 + .014 * sstep(-1.3, -1.6, x)) * np.exp(-((ay - seam_y(x)) / .035) ** 2)
    top_z = c + (crown(x) - c) * sstep(seam_y(x) - .05, seam_y(x) + .05, ay) * lid
    top = z - top_z
    bottom = floor_z(x) - z
    f = smax(side, top, .07 - .035 * boot)
    f = smax(f, bottom, .04)
    f = smax(f, x - nose_x(y, z), .05)
    # The rear wings carry the tail lamps a little past the boot's end panel.
    f = smax(f, tail_x(y, z) - x, .06)
    for sy in (1, -1):
        # Headlamps sit in the square ends of the front wings, nearly flush, under a slight brow.
        py, pz = y - sy * LAMP_Y, z - LAMP_Z
        pod = np.maximum(np.hypot(py, pz) - .111, np.maximum(x - LAMP_X, 1.45 - x))
        f = smin(f, pod, .03)
        cup = np.maximum(np.hypot(py, pz) - .096, LAMP_X - .018 - x)
        f = smax(f, -cup, .006)
        # Tail lamp pods: upright ovals at the ends of the rear wings.
        qy, qz = (y - sy * TAIL_Y) / .046, (z - TAIL_Z) / .125
        tp = (np.hypot(qy, qz) - 1) * .046
        tp = np.maximum(tp, np.maximum(TAIL_X - x, x + 1.84))
        f = smin(f, tp, .05)
    # Grille opening between the lamp pods; the grille itself stands inside it.
    opening = np.maximum(grille_sd(y, z) - .004, NOSE_X - .045 - x)
    f = smax(f, -opening, .01)
    # Wheel arches run through the body as a tunnel, hidden in shadow.
    for ax, wall in zip(AXLES, WHEELHOUSE):
        arch = ARCH_R - np.sqrt((x - ax - ARCH_DX) ** 2 + (z - ARCH_Z) ** 2)
        arch = smin(arch, ay - wall, .02)
        f = smax(f, arch, .015)
    return f


def wheelhouse(x, y, z):
    """Positive inside the arch cut, about zero on the wheelhouse surfaces."""
    c = -np.inf
    for ax, wall in zip(AXLES, WHEELHOUSE):
        arch = ARCH_R - np.sqrt((x - ax - ARCH_DX) ** 2 + (z - ARCH_Z) ** 2)
        c = np.maximum(c, smin(arch, np.abs(y) - wall, .02))
    return c


# Side profile of the glasshouse on the centre line: upright wrap-round screen,
# a flat roof and an upright wrap-round backlight.
_ROOF = PchipInterpolator(
    [-1.34, -1.25, -1.15, -1.05, -.96, -.88, -.78, -.6, -.3, 0, .25, .42, .52, .6, .7, .8, .88, .96],
    [.95, 1.0, 1.12, 1.24, 1.335, 1.40, 1.432, 1.452, 1.462, 1.464, 1.452, 1.415, 1.36, 1.29, 1.19, 1.085, 1.0, .955])
_DROOF = _ROOF.derivative()


def cabin_width(x, z):
    return .70 - .16 * sstep(1.0, 1.5, z) ** 1.1 - .016 * sstep(.3, .8, np.abs(x + .22))


def cabin(x, y, z):
    ay = np.abs(y)
    # Screen and backlight wrap round: at the sides their lower edges sit well
    # back (screen) or forward (backlight) of the centre line, as panoramic glass.
    curv = (ay / .66) ** 2
    t = sstep(1.0, 1.38, z)
    # The glass carries round the corners to slim pillars, so the corners stay fairly square in plan.
    wrap_f = (.10 * (1 - t) + .015 * t) * sstep(.1, .4, x)
    wrap_r = (.045 * (1 - t) + .012 * t) * sstep(-.5, -.9, x)
    xw = np.clip(x + curv * (wrap_f - wrap_r), -1.34, .96)
    # The roof is crowned side to side; the screen and backlight barely, or their corners would fall away
    # from the pillars and leave painted bulges where the glass should wrap round.
    flat = 1 / (1 + (_DROOF(xw) / .6) ** 2)
    h = _ROOF(xw) - .058 * (ay / .56) ** 2.2 * flat
    top = (z - h) / np.sqrt(1 + _DROOF(xw) ** 2)
    f = smax(ay - cabin_width(x, z) + .5 * ramp(.965 - z, .02), top, .035)   # tucked in below the belt, out of the side's way
    f = smax(smax(f, x - .95, .02), -1.33 - x + .10 * sstep(.45, .66, ay), .14)   # the C-pillars' feet run out into the rear wings
    return smax(f, .9 - z, .01)


def solid(x, y, z):
    k = .02 + .02 * np.exp(-((x + 1.1) / .2) ** 2)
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
    """A side-view outline (x, z) given by its true edges, rounded by r at the corners."""
    p = np.asarray(pts, float)
    area = np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    d = np.roll(p, -1, 0) - p
    n = np.stack([-d[:, 1], d[:, 0]], 1) / np.hypot(*d.T)[:, None] * np.sign(area)
    out = []
    for i in range(len(p)):
        j = i - 1
        a0, d0 = p[j] + n[j] * r, d[j]
        a1, d1 = p[i] + n[i] * r, d[i]
        m = np.array([d0, -d1]).T
        t = np.linalg.solve(m, a1 - a0)[0] if abs(np.linalg.det(m)) > 1e-9 else 1
        out.append(a0 + d0 * t)
    return [tuple(q) for q in out], r


# The A-pillar line (x, z): the windscreen's side edge and the front door's leading edge above the belt.
A_BASE, A_TOP = (.665, 1.0), (.482, 1.348)
# The C-pillar line: the backlight's side edge.
C_BASE, C_TOP = (-1.135, 1.0), (-.93, 1.33)


def a_line(z):
    return A_BASE[0] + (A_TOP[0] - A_BASE[0]) * (z - A_BASE[1]) / (A_TOP[1] - A_BASE[1])


# Side-view outlines (x, z) of the openings and doors, as drawn on the car.
VENT_WINDOW = outline([(a_line(1.015) - .03, 1.015), (.43, 1.015), (.43, 1.334), (a_line(1.334) - .03, 1.334)], .014)
FRONT_WINDOW = outline([(.405, 1.015), (-.147, 1.015), (-.147, 1.334), (.405, 1.334)], .028)
REAR_WINDOW = outline([(-.245, 1.015), (-.985, 1.015), (-.848, 1.328), (-.245, 1.334)], .04)
FRONT_DOOR = outline([(.695, .345), (-.187, .345), (-.187, 1.348), A_TOP, (.665, 1.0), (.695, .93)], .02)
REAR_DOOR = outline([(-.223, .345), (-.735, .345), (-.748, .433), (-.79, .521), (-.848, .60), (-.92, .672),
                     (-1.0, .728), (-1.012, 1.0), (-.878, 1.348), (-.223, 1.348)], .02)
SIDE_ONLY = .42


def side_cut(x, y, z, outline):
    pts, r = outline
    return np.maximum(rounded(x, z, pts, r), SIDE_ONLY - np.abs(y))


def screen_cut(x, y, z):
    q = rounded(y, z, [(-.72, 1.07), (.72, 1.07), (.60, 1.33), (-.60, 1.33)], .06)
    # Stay ahead of the A-pillar line, which is also the front door's leading edge.
    nx, nz = A_TOP[1] - A_BASE[1], A_BASE[0] - A_TOP[0]
    ahead = ((x - A_BASE[0]) * nx + (z - A_BASE[1]) * nz) / np.hypot(nx, nz)
    q = np.maximum(q, .012 - ahead - 8 * np.maximum(.4 - np.abs(y), 0))
    return np.maximum(q, .44 - x)


def backlight_cut(x, y, z):
    q = rounded(y, z, [(-.74, 1.065), (.74, 1.065), (.68, 1.285), (-.68, 1.285)], .06)
    nx, nz = C_TOP[1] - C_BASE[1], C_BASE[0] - C_TOP[0]
    behind = -((x - C_BASE[0]) * nx + (z - C_BASE[1]) * nz) / np.hypot(nx, nz)
    q = smax(q, -.006 - behind - 8 * np.maximum(.4 - np.abs(y), 0), .06)
    return np.maximum(q, x + .86)


def windows(x, y, z):
    w = np.minimum(side_cut(x, y, z, FRONT_WINDOW), side_cut(x, y, z, REAR_WINDOW))
    w = np.minimum(w, side_cut(x, y, z, VENT_WINDOW))
    return np.minimum(w, np.minimum(screen_cut(x, y, z), backlight_cut(x, y, z)))


def door_region(x, y, z, outline, sign):
    # Keep only the outer side skin: inboard of this lies the cabin.
    reach = .07 + .05 * sstep(1.0, 1.15, z) + .06 * sstep(1.22, 1.38, z) * sstep(-.245, -.195, x)
    inboard = np.where(z < 1.0, .62, cabin_width(x, z) - reach)
    if outline is REAR_DOOR:
        # Chamfer the hidden inner face so the top rear corner does not swing back into the C-pillar.
        depth = np.where(z < 1.0, 0, np.clip(cabin_width(x, z) - sign * y, 0, .2))
        x = x - .3 * depth * sstep(-.75, -.85, x)
    return np.maximum(rounded(x, z, *outline), inboard - sign * y)


DOORS = {"Door FL": (FRONT_DOOR, 1), "Door FR": (FRONT_DOOR, -1),
         "Door RL": (REAR_DOOR, 1), "Door RR": (REAR_DOOR, -1)}


def bonnet_region(x, y, z):
    """The bonnet between the wings; its rear edge curves round the foot of the screen."""
    ay = np.abs(y)
    side = np.minimum(seam_y(design_x(x)), np.interp(x, [1.60, 1.74], [.60, .422]))     # clear of the lamp rims
    r = np.maximum(ay - side, .964 - .22 * np.minimum(ay / .51, 1.2) ** 2.5 - x)
    return np.maximum(r, np.where(x > 1.60, .795, .76) - z)


def boot_region(x, y, z):
    lamps = .500 - .024 * sstep(.68, .64, z)                 # between the tail lamps
    side = np.minimum(seam_y(design_x(x)), lamps + (.60 - lamps) * np.interp(x, [-1.975, -1.90], [0, 1]))
    return np.maximum(np.maximum(np.abs(y) - side, x + 1.27), .545 - z)


LIDS = {'Bonnet': bonnet_region, 'Boot': boot_region}
LID_GAP = .003


def shell(x, y, z):
    f = solid(x, y, z)
    s = np.maximum(f, -f - SHELL)
    return smax(s, -windows(x, y, z), EDGE)


def body(x, y, z):
    s = shell(x, y, z)
    for outline, sign in DOORS.values():
        # A little more room where the rear door's top corner swings past the C-pillar.
        extra = .0018 * sstep(-.8, -.86, x) * sstep(1.2, 1.28, z) if outline is REAR_DOOR else 0
        s = smax(s, GAP + extra - door_region(x, y, z, outline, sign), EDGE)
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


# Bumper blades, in actual x: the centre line of the bar across the end, where it
# ends along the sides, and its height.
BUMPER = {1: (1.770, 1.615, .385), -1: (-2.062, -1.752, .448)}
BUMPER_SIDE = {1: .658, -1: .652}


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
