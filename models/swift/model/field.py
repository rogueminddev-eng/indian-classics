"""Signed-distance description of the fourth-generation Maruti Suzuki Swift (2024).

Units are metres. +x points forward, +y to the car's left, +z up and the
ground is z = 0. The middle of the wheelbase sits at x = 0. Every function
accepts broadcastable NumPy arrays, so the same field drives marching cubes,
surface anchors for trim placement and the ground shadow.

Published figures: 3.860 m long, 1.735 m wide, 1.520 m tall, 2.450 m wheelbase on
185/65 R15 tyres. Outlines were measured from the maker's four-view drawing, with
details read from the maker's photographs.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import spline_filter, map_coordinates

WHEELBASE = 2.450
AXLE_X = WHEELBASE / 2
AXLES = (AXLE_X, -AXLE_X)
AXLE_Z = (.302, .302)            # loaded radii, front and rear
TRACK_Y = (.757, .760)
ARCHES = ((1.217, .362, .330), (-1.222, .360, .332))   # wheel arch: centre x, radius, centre z
WHEELHOUSE = (.455, .590)        # inner walls, front and rear: the front ones leave room to steer
SHELL = 0.02
GAP = 0.004
EDGE = 0.005
HALF_W = 0.8675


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


def rbox2(py, pz, hy, hz, r):
    qy, qz = np.abs(py) - hy + r, np.abs(pz) - hz + r
    return np.hypot(np.maximum(qy, 0), np.maximum(qz, 0)) + np.minimum(np.maximum(qy, qz), 0) - r


# Side silhouette on the centre line, from the chin over the roof to the tail.
_FRONT = [(1.860, .205), (1.950, .212), (1.990, .235), (2.006, .270), (2.000, .320), (2.004, .380), (2.006, .46), (2.005, .56), (2.003, .66), (1.998, .735),
          (1.972, .787), (1.930, .820), (1.880, .848), (1.812, .884), (1.726, .917), (1.620, .943), (1.520, .961), (1.314, .989), (1.249, .996),
          (1.170, 1.010), (1.040, 1.070), (.860, 1.182), (.690, 1.290), (.516, 1.392), (.379, 1.450), (.182, 1.488), (-.075, 1.506), (-.419, 1.510),
          (-.676, 1.503), (-.976, 1.484), (-1.190, 1.462), (-1.360, 1.440)]
_BACK = [(-1.388, 1.420), (-1.378, 1.392), (-1.398, 1.368), (-1.470, 1.300), (-1.545, 1.222), (-1.620, 1.135), (-1.665, 1.092), (-1.712, 1.060), (-1.752, 1.010), (-1.778, .945),
         (-1.796, .860), (-1.800, .770), (-1.806, .700), (-1.826, .640), (-1.840, .580), (-1.843, .500), (-1.832, .430), (-1.795, .375), (-1.714, .331)]


def _spline(p, step=.004):
    p = np.asarray(p, float)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    # Smoothed a little so measuring noise does not ripple the reflections.
    from scipy.interpolate import splprep, splev
    tck, _ = splprep(p.T, u=d, s=len(p) * .0022 ** 2, k=3)
    return np.stack(splev(np.linspace(0, d[-1], int(d[-1] / step)), tck), 1)


def _profile_grid():
    from skimage.measure import points_in_poly
    from scipy.spatial import cKDTree
    f, b = _spline(_FRONT), _spline(_BACK)
    ring = np.concatenate([f, b, [(-1.62, .10), (1.75, .10)]])
    G = .005
    xs, zs = np.arange(-2.2, 2.4 + G, G), np.arange(-.1, 2.0 + G, G)
    X, Z = np.meshgrid(xs, zs, indexing='ij')
    q = np.stack([X.ravel(), Z.ravel()], 1)
    d2 = np.full(len(q), 1e9)
    near = cKDTree(np.concatenate([np.linspace(ring[i], ring[(i + 1) % len(ring)], max(2, int(np.hypot(*(ring[(i + 1) % len(ring)] - ring[i])) / .0004)))
                                   for i in range(len(ring))]))
    d = near.query(q)[0]
    s = np.where(points_in_poly(q, ring), -1., 1.)
    return xs[0], zs[0], G, spline_filter((d * s).reshape(X.shape), 3)


_X0, _Z0, _G, _GRID = _profile_grid()


def profile(x, z):
    x, z = np.broadcast_arrays(x, z)
    c = np.stack([((x - _X0) / _G).ravel(), ((z - _Z0) / _G).ravel()])
    return map_coordinates(_GRID, c, order=3, prefilter=False, mode='nearest').reshape(x.shape)


# How far the ends sweep back towards the corners, seen from above.
_lo = curve([0, .15, .296, .454, .572, .710, .80, .90], [0, .002, .010, .038, .088, .168, .250, .40])
_hi = curve([0, .15, .276, .414, .612, .740, .90], [0, .006, .024, .085, .255, .440, .72])
_tail = curve([0, .20, .395, .572, .730, .80, .90], [0, .004, .018, .036, .080, .140, .27])


def bow(x, z, ay):
    f = _lo(ay) + (_hi(ay) - _lo(ay)) * sstep(.60, .86, z)
    f = f + (.52 * ay * ay - f) * sstep(.97, 1.05, z)
    r = _tail(ay) + (.37 * ay * ay - _tail(ay)) * sstep(.95, 1.10, z)
    r = r + (.24 * ay * ay - r) * sstep(1.30, 1.40, z)
    return sstep(-.1, .5, x) * f - sstep(-.6, -1.0, x) * r


# Half width of the side over the wheels, as a function of height.
flank = curve([.10, .20, .26, .35, .50, .62, .72, .80, .87, .92, .96, 1.00, 1.035, 1.08, 1.17, 1.28, 1.37, 1.44, 1.52, 1.75],
              [.760, .800, .832, .850, .8625, .8675, .866, .860, .848, .831, .806, .772, .744, .724, .686, .640, .598, .560, .515, .40])
belt_side = curve([1.9, 1.2, .8, .3, -.4, -.9, -1.3, -1.9], [.030, .012, .003, 0, 0, .004, .020, .055])


def half_width(x, z):
    waist = sstep(.98, .60, x) * sstep(-.98, -.45, x)      # the doors draw in between the haunches
    low = sstep(.27, .38, z) * sstep(1.04, .90, z)
    w = flank(z) - .026 * waist * low
    line = .435 - .055 * np.clip(x + .1, -.8, .8)               # pressed line low in the doors, rising to the back
    w = w - .013 * waist * sstep(.012, -.030, z - line) * sstep(.30, .36, z)
    return w - belt_side(x) * sstep(.86, 1.05, z)


def lower_outer(x, y, z):
    """The complete skin, without lamp, grille or plate recesses."""
    ay = np.abs(y)
    y2 = np.minimum(ay, .9) ** 2
    px = x + bow(x, z, np.minimum(ay, .9))
    crown = .16 * sstep(.88, .96, z) * sstep(.95, 1.2, x) + .095 * sstep(1.25, 1.42, z)
    end = profile(px, z + crown * y2)
    side = (ay - half_width(x, z)) * .97
    high = sstep(1.05, 1.32, z)
    k = (.085 * sstep(.9, 1.7, x) + .070 * sstep(-1.1, -1.6, x) + .050) * (1 - high) + .085 * high
    f = smax(side, end, k)
    # A flat lip round each wheel arch, standing a little proud of the wing.
    for ax, ar, az in ARCHES:
        r = np.sqrt((x - ax) ** 2 + (z - az) ** 2)
        f = f - .0045 * sstep(ar + .062, ar + .046, r) * sstep(.55, .65, ay) * sstep(.20, .27, z)
    f = smax(f, floor_z(x) - z, .03)
    for (ax, ar, az), wall in zip(ARCHES, WHEELHOUSE):
        arch = ar - np.sqrt((x - ax) ** 2 + (z - az) ** 2)
        arch = smin(arch, ay - wall, .02)
        f = smax(f, arch, .012)
    return f


floor_z = curve([2.1, 1.80, 1.62, 1.50, .95, .80, -.80, -.95, -1.55, -1.70, -1.95], [.212, .208, .205, .215, .220, .212, .222, .235, .300, .325, .335])


def wheelhouse(x, y, z):
    c = -np.inf
    for (ax, ar, az), wall in zip(ARCHES, WHEELHOUSE):
        arch = ar - np.sqrt((x - ax) ** 2 + (z - az) ** 2)
        c = np.maximum(c, smin(arch, np.abs(y) - wall, .02))
    return c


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


# --- Features: outlines on the front, rear and sides. ---
def poly_yz(pts, r=.006):
    q = outline(pts, r)
    return lambda y, z: rounded(np.abs(y), z, *q)


# Headlamp: its shape from the front, and its lower rear edge from the side.
_lampF = poly_yz([(.98, .850), (.640, .842), (.575, .772), (.502, .682), (.522, .660), (.600, .636), (.98, .600)], .006)
_lampL = curve([1.40, 1.451, 1.545, 1.640, 1.720, 1.795, 1.880, 2.0], [.890, .848, .778, .712, .668, .640, .622, .600])


def lamp_low(x, z):
    """Height above the lamp's lower edge, measured roughly square to it."""
    return (z - _lampL(x)) * (.80 + .18 * sstep(1.62, 1.80, x))


def headlamp_sd(x, y, z):
    f = np.maximum(_lampF(y, z), -lamp_low(x, z))
    return np.maximum(f, .016 - sd_poly(x, y, _BONNET))        # clear of the bonnet's edge


def drl_sd(x, y, z):
    """The boomerang daytime lamp inside the headlamp."""
    q = lamp_low(x, z)
    f = np.maximum(np.abs(q - .056) - .0125, headlamp_sd(x, y, z) + .016)
    return np.maximum(f, z - .815)


GRILLE = [(-.05, .752), (.20, .750), (.345, .740), (.425, .718), (.470, .672), (.472, .615), (.440, .545), (.372, .462), (.320, .428), (-.05, .422)]
grille_sd = poly_yz(GRILLE, .020)
INTAKE = [(-.05, .386), (.375, .386), (.445, .372), (.395, .312), (.30, .298), (-.05, .294)]
intake_sd = poly_yz(INTAKE, .010)
FOG = [(.526, .432), (.590, .500), (.650, .508), (.742, .494), (.758, .440), (.742, .376), (.610, .372)]
fog_sd = poly_yz(FOG, .010)
skid = curve([0, .43, .50, .585, .66, .72, .95], [.392, .390, .372, .326, .262, .215, .15])     # top of the black lower lip

# Tail lamps: from behind, and their slanted front edge on the side.
_tailF = poly_yz([(.582, 1.008), (.511, .802), (.520, .790), (.98, .776), (.98, 1.020)], .006)
_tailS = curve([.74, .780, .806, .848, .930, 1.012, 1.06], [-1.79, -1.740, -1.700, -1.645, -1.562, -1.474, -1.43])


def tail_sd(x, y, z):
    return np.maximum(_tailF(y, z), (x - _tailS(z)) * .75)


POCKET = [(-.05, .588), (.292, .588), (.318, .560), (.362, .500), (.350, .455), (.300, .404), (-.05, .402)]
pocket_sd = poly_yz(POCKET, .012)
REFLECTOR = [(.548, .458), (.745, .470), (.752, .428), (.556, .424)]
reflector_sd = poly_yz(REFLECTOR, .005)
shelf_sd = poly_yz([(.415, .410), (.465, .535), (.60, .546), (.790, .550), (.808, .500), (.790, .418), (.62, .405)], .012)


def belt_z(x):
    return 1.0360 - .0310 * np.asarray(x)


BZ = .012


def _w(x):
    return float(belt_z(x) + BZ)


DLO = outline([(.790, _w(.79) - .014), (.700, 1.120), (.525, 1.264), (.385, 1.366), (.262, 1.396), (.0, 1.402), (-.333, 1.402), (-.676, 1.396), (-.930, 1.374), (-1.035, 1.338),
               (-1.078, 1.270), (-1.112, _w(-1.11) - .014)], .010)
FRONT_WINDOW = outline([(.662, _w(.662)), (.473, 1.206), (.290, 1.354), (.200, 1.376), (.0, 1.380), (-.247, 1.380), (-.178, _w(-.178))], .010)
REAR_WINDOW = outline([(-.374, _w(-.374)), (-.408, 1.380), (-.676, 1.374), (-.890, 1.356), (-.940, 1.338), (-.916, _w(-.916))], .010)
QUARTER_WINDOW = outline([(-.964, _w(-.964)), (-.982, 1.332), (-1.020, 1.312), (-1.052, 1.262), (-1.086, _w(-1.086))], .008)
_B = [(-.196, .300), (-.213, .500), (-.230, .793), (-.250, .982), (-.281, 1.137), (-.324, 1.340), (-.340, 1.432)]
FRONT_DOOR = outline([(.700, .298)] + _B + [(.0, 1.432), (.250, 1.426), (.400, 1.392), (.545, 1.282), (.715, 1.142), (.800, 1.020),
                      (.822, .900), (.832, .780), (.832, .660), (.812, .520), (.765, .385)], .014)
REAR_DOOR = outline(_B[::-1] + [(-.752, .312), (-.812, .362), (-.865, .474), (-.950, .604), (-1.070, .735), (-1.156, .864), (-1.205, .985), (-1.212, 1.080),
                     (-1.190, 1.216), (-1.145, 1.328), (-1.060, 1.396), (-.930, 1.424), (-.676, 1.432)], .014)
FUEL = (-1.405, .862, .098)
SIDE_ONLY = .40


def pillar_y(z):
    """The windscreen's edge against the A-pillar."""
    return .690 - (z - 1.010) * .43


def cowl_x(y):
    return 1.249 - .50 * y * y


def roof_front(y):
    return .520 - .47 * y * y


def side_cut(x, y, z, outline):
    pts, r = outline
    return np.maximum(rounded(x, z, pts, r), SIDE_ONLY - np.abs(y))


def screen_edge(x, y, z):
    """The windscreen and its black cowl, out to the paint."""
    f = np.maximum((np.abs(y) - pillar_y(z)) * .92, np.maximum((x - cowl_x(y)) * .75, (roof_front(y) - x) * .95))
    return np.maximum(f, .90 - z)


def screen_cut(x, y, z):
    f = smax((np.abs(y) - pillar_y(z) + .030) * .92, np.maximum(x - (1.120 - .42 * y * y), roof_front(y) + .050 - x), .03)
    return np.maximum(f, .90 - z)


GATE_Z = 1.440
gate_y = curve([.60, .684, .700, .750, .800, .900, 1.012, 1.060, 1.10, 1.25, 1.38, 1.60], [.385, .395, .425, .470, .497, .534, .578, .612, .612, .572, .530, .47])


def backlight_edge(x, y, z):
    f = np.maximum(np.abs(y) - gate_y(z) + .004, 1.095 + .02 * y * y - z)
    return np.maximum(f, np.maximum(z - 1.372, x + 1.10))


def backlight_cut(x, y, z):
    f = smax(np.abs(y) - gate_y(z) + .070, np.maximum(1.126 + .04 * y * y - z, z - 1.350), .05)
    return np.maximum(f, x + 1.10)


def windows(x, y, z):
    w = np.minimum(side_cut(x, y, z, FRONT_WINDOW), side_cut(x, y, z, REAR_WINDOW))
    w = np.minimum(w, side_cut(x, y, z, QUARTER_WINDOW))
    return np.minimum(w, np.minimum(screen_cut(x, y, z), backlight_cut(x, y, z)))


def side_windows(x, y, z):
    w = np.minimum(side_cut(x, y, z, FRONT_WINDOW), side_cut(x, y, z, REAR_WINDOW))
    return np.minimum(w, side_cut(x, y, z, QUARTER_WINDOW))


def outer(x, y, z):
    """The skin without recesses, for placing lenses that sit flush."""
    return lower_outer(x, y, z)


def recess(f, region, depth, k=.004):
    return smax(f, -np.maximum(region, -(f + depth)), k)


HANDLES = ((-.095, .900), (-1.005, .935))
gutter_y = curve([.42, .30, .0, -.5, -1.0, -1.22], [.512, .507, .500, .492, .484, .480])


def solid(x, y, z):
    ay = np.abs(y)
    f = lower_outer(x, y, z)
    joint = sstep(1.38, 1.41, z) * sstep(.42, .38, x) * sstep(-1.205, -1.19, x)
    f = f + .005 * joint * np.exp(-((ay - gutter_y(x)) / .006) ** 2)
    front, rear = 1.0 - x, x + 1.0
    f = recess(f, np.maximum(headlamp_sd(x, y, z), front), .030)
    f = recess(f, np.maximum(grille_sd(y, z), front), .060, .008)
    f = recess(f, np.maximum(intake_sd(y, z), front), .060, .008)
    f = recess(f, np.maximum(fog_sd(y, z), front + .3), .026, .010)
    f = recess(f, np.maximum(tail_sd(x, y, z), rear + .2), .014)
    f = recess(f, np.maximum(pocket_sd(y, z), rear), .020, .010)
    f = recess(f, np.maximum(reflector_sd(y, z), rear), .020, .005)
    # Tail sculpting: the tailgate folds in below its crease, and the bumper has a shallow shelf round each reflector.
    f = f + .007 * sstep(.812, .776, z) * sstep(.02, .06, gate_y(z) - ay) * sstep(-1.5, -1.6, x) * sstep(.686, .700, z)
    f = f + .008 * sstep(.018, -.022, shelf_sd(y, z)) * sstep(-1.55, -1.65, x)
    for hx, hz in HANDLES:
        q = np.sqrt(((x - hx) / .062) ** 2 + ((z - hz) / .034) ** 2)
        f = f + np.where(ay > .5, .013 * sstep(1.0, .55, q), 0)
    fx, fz, fr = FUEL
    f = f + np.where(y > .5, .0035 * np.exp(-((np.sqrt((x - fx) ** 2 + (z - fz) ** 2) - fr) / .003) ** 2), 0)
    f = recess(f, side_cut(x, y, z, DLO), .004, .003)
    f = recess(f, screen_edge(x, y, z), .003, .003)
    f = recess(f, backlight_edge(x, y, z), .003, .003)
    return f


def door_region(x, y, z, outline, sign):
    reach = .085 + .055 * sstep(1.33, 1.42, z)
    return np.maximum(rounded(x, z, *outline), half_width(x, z) - reach - sign * y)


DOORS = {"Door FL": (FRONT_DOOR, 1), "Door FR": (FRONT_DOOR, -1),
         "Door RL": (REAR_DOOR, 1), "Door RR": (REAR_DOOR, -1)}


# The clamshell bonnet's shut line, seen from above.
_half = [(1.893, 0), (1.888, .150), (1.868, .276), (1.811, .414), (1.728, .520), (1.633, .612), (1.540, .682), (1.436, .737), (1.310, .764), (1.189, .769), (1.120, .735), (1.040, .682)]
_BONNET = _half + [(1.120, .507), (1.190, .343), (1.232, .185), (1.249, 0)]
_BONNET = np.array(_BONNET + [(a, -b) for a, b in _BONNET[::-1][1:-1]])


def bonnet_region(x, y, z):
    return np.maximum(sd_poly(x, y, _BONNET), .775 - z)


def tailgate_region(x, y, z):
    ay = np.abs(y)
    r = np.maximum((ay - gate_y(z)) * .92, .684 - .006 * np.cos(np.minimum(ay, .4) * 7.8) - z)
    return np.maximum(r, np.maximum(x + 1.205, (x + 1.05)))


LIDS = {'Bonnet': bonnet_region, 'Tailgate': tailgate_region}
LID_GAP = .0034


def shell(x, y, z):
    f = solid(x, y, z)
    s = np.maximum(f, -f - SHELL)
    return smax(s, -windows(x, y, z), EDGE)


def body(x, y, z):
    s = shell(x, y, z)
    for outline, sign in DOORS.values():
        s = smax(s, GAP - door_region(x, y, z, outline, sign), EDGE)
    for region in LIDS.values():
        s = smax(s, LID_GAP - region(x, y, z), .006)
    return s


def lid(name):
    return lambda x, y, z: smax(shell(x, y, z), LIDS[name](x, y, z) + LID_GAP, .006)


def door(name):
    outline, sign = DOORS[name]
    return lambda x, y, z: smax(shell(x, y, z), door_region(x, y, z, outline, sign) + GAP, EDGE)


# Seams between bumpers and body, in side view.
def seam_front(x, z):
    """From the lamp's lower edge back to the wheel arch."""
    return (z - (.700 - .44 * (1.640 - x))) * .92


def seam_rear(x, z):
    """From the tail lamp down to the rear arch."""
    return (z - (.800 - .71 * (x + 1.645))) * .82


def outline_points(half, step=.012, r=.020):
    """Points right round a symmetric front outline, following its rounded edge."""
    from skimage.measure import find_contours
    ys, zs = np.arange(-.60, .601, .004), np.arange(.20, .90, .004)
    Y, Z = np.meshgrid(ys, zs, indexing='ij')
    c = max(find_contours(rounded(np.abs(Y), Z, *outline(half, r)), 0), key=len)[:-1]
    p = np.stack([np.interp(c[:, 0], range(len(ys)), ys), np.interp(c[:, 1], range(len(zs)), zs)], 1)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(np.vstack([p, p[:1]]), axis=0).T))]
    t = np.linspace(0, d[-1], int(d[-1] / step) + 1)[:-1]
    q = np.vstack([p, p[:1]])
    return [(float(np.interp(a, d, q[:, 0])), float(np.interp(a, d, q[:, 1]))) for a in t]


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
