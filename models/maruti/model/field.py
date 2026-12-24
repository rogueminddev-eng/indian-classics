"""Signed-distance description of a Maruti 800 (the boxy SB308 hatchback with the
square headlamps, as built from 1986 to the late 1990s).

Units are metres. +x points forward, +y to the car's left, +z up and the
ground is z = 0. The middle of the wheelbase sits at x = 0. Every function
accepts broadcastable NumPy arrays, so the same field drives marching cubes,
surface anchors for trim placement and the ground shadow.

Published figures: 3.335 m long, 1.44 m wide, 1.405 m tall, 2.175 m wheelbase,
1.215 / 1.20 m track on 145/70 R12 tyres. Everything else was measured from six
photographs of this body style, solved together (cameras and symmetric 3D points)
without using the model.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator

WHEELBASE = 2.175
AXLE_X = WHEELBASE / 2
AXLE_OFFSET = 0.0
AXLES = (AXLE_X, -AXLE_X)
AXLE_Z = 0.247           # 145/70 R12 loaded radius
TRACK_Y = 0.6075         # 1.215 m front, 1.20 m rear
ARCHES = ((AXLE_X, .338, .257), (-AXLE_X, .328, .250))   # wheel arch: centre x, radius, centre z
WHEELHOUSE = (.385, .49)   # inner walls, front and rear: the front ones leave room to steer
SHELL = 0.02
GAP = 0.004
EDGE = 0.005
CREASE_Z = 0.79          # the shoulder crease along the whole side
STEP_Z = 0.508           # lower crease: the panels below it are set in slightly
BELT = 0.905
HALF_W = 0.72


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
    t = np.asarray(t, float)
    return np.where(t > w, t, np.where(t < -w, 0., (t + w) ** 2 / (4 * w)))


# No warp of the rear overhang here; kept so mesh.py and build.py share one interface.
def design_x(x):
    return np.asarray(x, float)


def actual_x(xd):
    return np.asarray(xd, float)


_XD = np.linspace(-2.6, 2.6, 5201)
_XA = _XD.copy()

NOSE_X = 1.603          # front panel on the centre line, at the lamps
# Rear face on the centre line, x as a function of z: lower tailgate, backlight, roof.
_BACK = PchipInterpolator([.20, .40, .55, .65, .75, .82, .90, 1.0, 1.1, 1.2, 1.28, 1.34, 1.38, 1.41],
                          [-1.52, -1.545, -1.560, -1.564, -1.559, -1.543, -1.505, -1.443, -1.373, -1.302, -1.235, -1.17, -1.11, -1.04])
_DBACK = _BACK.derivative()


def back_x(y, z):
    zc = np.clip(z, .2, 1.41)
    # The tail bows back a little in plan; the backlight less than the lower panel.
    bow = (.038 - .006 * sstep(.85, 1.1, z)) * (y / HALF_W) ** 2
    return _BACK(zc) + bow


plan = curve([1.60, 1.50, 1.40, 1.2, 0, -1.2, -1.4, -1.55], [.690, .704, .713, .72, .72, .72, .714, .700])
# Bonnet height on the centre line: a short flat bonnet falling to the lip over the lamps.
bonnet = curve([1.62, 1.60, 1.58, 1.55, 1.51, 1.43, 1.29, 1.11, .95, .80, .66, .55],
               [.665, .690, .716, .742, .764, .797, .840, .881, .909, .927, .936, .938])
floor_z = curve([1.62, 1.45, 1.35, -1.32, -1.45, -1.58], [.28, .25, .22, .22, .25, .28])

HEAD_Y0, HEAD_Y1, HEAD_Z0, HEAD_Z1 = .433, .622, .566, .706   # headlamp opening (outer end wraps)
GRILLE_Y, GRILLE_Z0, GRILLE_Z1 = .418, .554, .668
TAIL_Y0, TAIL_Z0, TAIL_Z1 = .385, .58, .803                 # tail lamps fill the rear corners


def nose_x(y, z):
    """Front panel: bowed back towards the corners, tucked under behind the bumper
    and rolled into the bonnet lip above the lamps."""
    return NOSE_X - .07 * (y / HALF_W) ** 2 - .05 * sstep(.575, .50, z)


def rbox2(py, pz, hy, hz, r):
    qy, qz = np.abs(py) - hy + r, np.abs(pz) - hz + r
    return np.hypot(np.maximum(qy, 0), np.maximum(qz, 0)) + np.minimum(np.maximum(qy, qz), 0) - r


def grille_sd(y, z):
    zc, hz = (GRILLE_Z0 + GRILLE_Z1) / 2, (GRILLE_Z1 - GRILLE_Z0) / 2
    return rbox2(y, z - zc, GRILLE_Y, hz, .012)


def headlamp_sd(y, z):
    yc, hy = (HEAD_Y0 + HEAD_Y1) / 2, (HEAD_Y1 - HEAD_Y0) / 2
    zc, hz = (HEAD_Z0 + HEAD_Z1) / 2, (HEAD_Z1 - HEAD_Z0) / 2
    return rbox2(np.abs(y) - yc, z - zc, hy, hz, .014)


def lower_outer(x, y, z):
    """The lower body without its lamp and grille recesses."""
    ay = np.abs(y)
    width = plan(x) - .2 * ramp(z - CREASE_Z, .008) - .04 * ramp(CREASE_Z - z, .008) - .035 * sstep(.40, .22, z) ** 1.5 - .003 * sstep(CREASE_Z, CREASE_Z + .006, z) - .007 * sstep(STEP_Z + .005, STEP_Z - .005, z)
    side = ay - width
    hood = sstep(.5, .62, x)
    top_z = np.where(x > .3, bonnet(x), .935)
    top_z = top_z * hood + BELT * (1 - hood)
    top_z = top_z - hood * .022 * (ay / .62) ** 2
    top = z - top_z
    f = smax(side, top, .028)
    f = smax(f, floor_z(x) - z, .04)
    f = smax(f, x - nose_x(y, z), .03)
    bx = back_x(y, z)
    f = smax(f, (bx - x) / np.sqrt(1 + _DBACK(np.clip(z, .2, 1.41)) ** 2), .08)
    for (ax, ar, az), wall in zip(ARCHES, WHEELHOUSE):
        arch = ar - np.sqrt((x - ax) ** 2 + (z - az) ** 2)
        arch = smin(arch, ay - wall, .02)
        f = smax(f, arch, .012)
    return f


def lower(x, y, z):
    """Lower body with shallow pockets for the headlamps and grille (and the tail lamps),
    which build.py fills with lenses lying on the uncut skin."""
    f = lower_outer(x, y, z)
    front, rear = 1.25 - x, x + 1.494
    pocket = np.minimum(np.maximum(headlamp_sd(y, z), front), np.maximum(grille_sd(y, z) + .004, front))
    pocket = np.minimum(pocket, np.maximum(tail_sd(y, z), rear))
    return smax(f, -np.maximum(pocket, -(f + .016)), .004)


def tail_sd(y, z):
    zc, hz = (TAIL_Z0 + TAIL_Z1) / 2, (TAIL_Z1 - TAIL_Z0) / 2
    return rbox2(np.abs(y) - .7, z - zc, .7 - TAIL_Y0, hz, .012)


def wheelhouse(x, y, z):
    c = -np.inf
    for (ax, ar, az), wall in zip(ARCHES, WHEELHOUSE):
        arch = ar - np.sqrt((x - ax) ** 2 + (z - az) ** 2)
        c = np.maximum(c, smin(arch, np.abs(y) - wall, .02))
    return c


ROOF_Z = 1.405
# Windscreen on the centre line, x as a function of z.
_SCREEN = PchipInterpolator([.90, .941, 1.05, 1.15, 1.25, 1.33, 1.358, 1.42], [.80, .761, .659, .560, .455, .365, .331, .25])
_DSCREEN = _SCREEN.derivative()


def screen_x(y, z):
    zc = np.clip(z, .9, 1.42)
    curv = .12 + .20 * sstep(.95, 1.38, z)
    return _SCREEN(zc) - curv * y * y


def cabin_width(x, z):
    t = np.clip((z - BELT) / .48, 0, 1.2)
    return .697 - .142 * t ** 1.25 - .02 * sstep(-.85, -1.3, x) * t


def cabin(x, y, z):
    ay = np.abs(y)
    roof = ROOF_Z - .028 * (ay / .55) ** 2.4
    f = smax(ay - cabin_width(x, z), z - roof, .032)
    zc = np.clip(z, .9, 1.42)
    front = (x - screen_x(y, z)) / np.sqrt(1 + _DSCREEN(zc) ** 2)
    f = smax(f, front, .035)
    back = (back_x(y, z) - x) / np.sqrt(1 + _DBACK(np.clip(z, .2, 1.41)) ** 2)
    f = smax(f, back, .04)
    return smax(f, .86 - z, .01)


def solid(x, y, z):
    return smin(lower(x, y, z), cabin(x, y, z), .025)


def outer(x, y, z):
    """The skin without lamp and grille recesses, for placing lenses that sit flush."""
    return smin(lower_outer(x, y, z), cabin(x, y, z), .025)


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


# The A-pillar's rear line on the side: the front door frame's leading edge.
A_BASE, A_TOP = (.650, .93), (.20, 1.345)
# The C-pillar line: the quarter glass's rear edge.
C_BASE, C_TOP = (-1.268, .965), (-1.062, 1.322)
WIN_Z0, WIN_Z1 = .912, 1.322


def a_line(z):
    return A_BASE[0] + (A_TOP[0] - A_BASE[0]) * (z - A_BASE[1]) / (A_TOP[1] - A_BASE[1])


FRONT_WINDOW = outline([(a_line(WIN_Z0) - .05, WIN_Z0), (-.172, WIN_Z0), (-.190, WIN_Z1), (a_line(WIN_Z1) - .045, WIN_Z1)], .02)
REAR_WINDOW = outline([(-.292, WIN_Z0), (-1.036, WIN_Z0), (-.872, WIN_Z1), (-.305, WIN_Z1)], .02)
QUARTER_WINDOW = outline([(-1.118, .925), (-1.278, .925), (C_BASE[0], C_BASE[1]), C_TOP, (-.984, WIN_Z1)], .018)
VENT_WINDOW = QUARTER_WINDOW            # name kept for mesh.py
DOOR_TOP = 1.352
FRONT_DOOR = outline([(.700, .287), (-.206, .287), (-.238, .905), (-.258, DOOR_TOP), (a_line(DOOR_TOP), DOOR_TOP), A_BASE, (.680, .895), (.698, .60)], .018)
_ARC = [(-AXLE_X + .383 * np.cos(np.radians(a)), .250 + .383 * np.sin(np.radians(a))) for a in (6, 15, 30, 45, 60, 75, 86)]
# The rear door's lower edge follows the rear arch, leaving a lip of body round it.
REAR_DOOR = outline([(-.226, .287), (_ARC[0][0], .287)] + _ARC[1:] + [(-1.092, .640), (-1.100, .905), (-.945, DOOR_TOP), (-.278, DOOR_TOP), (-.258, .905)], .018)
SIDE_ONLY = .45
# Windscreen and tailgate glass seen from the front and behind (y, z).
SCREEN = outline([(-.675, .940), (.675, .940), (.505, 1.358), (-.505, 1.358)], .045)
BACKLIGHT = outline([(-.552, .920), (.552, .920), (.435, 1.352), (-.435, 1.352)], .05)


def side_cut(x, y, z, outline):
    pts, r = outline
    return np.maximum(rounded(x, z, pts, r), SIDE_ONLY - np.abs(y))


def screen_cut(x, y, z):
    q = rounded(y, z, *SCREEN)
    nx, nz = A_TOP[1] - A_BASE[1], A_BASE[0] - A_TOP[0]
    ahead = ((x - A_BASE[0]) * nx + (z - A_BASE[1]) * nz) / np.hypot(nx, nz)
    q = np.maximum(q, .032 - ahead - 8 * np.maximum(.45 - np.abs(y), 0))
    return np.maximum(q, .2 - x)


def backlight_cut(x, y, z):
    q = rounded(y, z, *BACKLIGHT)
    nx, nz = C_TOP[1] - C_BASE[1], C_BASE[0] - C_TOP[0]
    behind = -((x - C_BASE[0]) * nx + (z - C_BASE[1]) * nz) / np.hypot(nx, nz)
    q = np.maximum(q, .06 - behind - 8 * np.maximum(.45 - np.abs(y), 0))
    return np.maximum(q, x + .95)


def windows(x, y, z):
    w = np.minimum(side_cut(x, y, z, FRONT_WINDOW), side_cut(x, y, z, REAR_WINDOW))
    w = np.minimum(w, side_cut(x, y, z, QUARTER_WINDOW))
    return np.minimum(w, np.minimum(screen_cut(x, y, z), backlight_cut(x, y, z)))


def door_region(x, y, z, outline, sign):
    reach = .07 + .05 * sstep(.95, 1.1, z) + .07 * sstep(1.2, 1.36, z)
    inboard = np.where(z < BELT, .6, cabin_width(x, z) - reach)
    if outline is REAR_DOOR:
        depth = np.where(z < BELT, 0, np.clip(cabin_width(x, z) - sign * y, 0, .2))
        x = x - .3 * depth * sstep(-.8, -.9, x)
    return np.maximum(rounded(x, z, *outline), inboard - sign * y)


DOORS = {"Door FL": (FRONT_DOOR, 1), "Door FR": (FRONT_DOOR, -1),
         "Door RL": (REAR_DOOR, 1), "Door RR": (REAR_DOOR, -1)}


TAILGATE_X = PchipInterpolator([.78, .871, .97, 1.115, 1.249, 1.356, 1.385], [-1.504, -1.480, -1.430, -1.337, -1.235, -1.120, -1.065])


def bonnet_rear(y):
    return .862 - .10 * y * y


def bonnet_side(x):
    return np.interp(x, [.80, .84, 1.01, 1.24, 1.43, 1.546], [.575, .583, .605, .615, .612, .586])


def bonnet_region(x, y, z):
    """The bonnet panel: between the wing tops, from the cowl down to the lamps and grille."""
    r = np.maximum(np.abs(y) - bonnet_side(x), bonnet_rear(y) - x)
    face = np.minimum(headlamp_sd(y, z), grille_sd(y, z) - .005)
    r = np.maximum(r, np.where(x > 1.40, .008 - face, -1.))
    return np.maximum(r, .69 - z)


_LID_Y = PchipInterpolator([.80, .87, .94, 1.03, 1.10, 1.20, 1.30, 1.385], [.655, .655, .645, .625, .604, .570, .535, .500])


def tailgate_region(x, y, z):
    """The tailgate: hinged on the roof, its sides just inside the rear corners, the foot between the lamps."""
    ay = np.abs(y)
    zc = np.clip(z, .80, 1.385)
    up = np.maximum(np.maximum(ay - _LID_Y(zc), .806 - z), x - np.minimum(TAILGATE_X(zc) + .08, -1.065))
    low = np.maximum(np.maximum(ay - TAIL_Y0 + .006, x + 1.40), .575 - z)
    return smin(up, low, .004)


LIDS = {'Bonnet': bonnet_region, 'Tailgate': tailgate_region}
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


# Bumpers: front face on the centre line. Section points are (set-in from the face, z): a
# rounded upper ledge, a groove, the main face and a tucked-in lower edge.
BUMPER = {1: 1.68, -1: -1.655}
BUMPER_SIDE = .732
BUMPER_SECTION = [(.110, .556), (.085, .557), (.055, .553), (.034, .545), (.019, .531), (.012, .512), (.009, .490), (.0085, .474),
                  (.013, .470), (.013, .464), (.002, .459), (.0, .445), (.0, .40), (.002, .35), (.006, .31), (.013, .275),
                  (.024, .255), (.040, .248), (.075, .248)]


def bumper_section(sign):
    """The rear moulding is a little shallower and tucks further under."""
    if sign > 0:
        return BUMPER_SECTION
    low = [max(.459 - z, 0) for _, z in BUMPER_SECTION]
    return [(d + .10 * q, z + .14 * q) for (d, z), q in zip(BUMPER_SECTION, low)]


def bumper_end(sign, z):
    """|x| at which the bumper stops along the side: it follows the wheel arch."""
    _, r, az = ARCHES[0 if sign > 0 else 1]
    return AXLE_X + np.sqrt(np.maximum((r + .012) ** 2 - (z - az) ** 2, 0)) - .0 * z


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
