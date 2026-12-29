"""Signed-distance description of the Mahindra Scorpio-N (2026 face-lift, seven seats).

Units are metres. +x points forward, +y to the car's left, +z up and the
ground is z = 0. The middle of the wheelbase sits at x = 0. Every function
accepts broadcastable NumPy arrays, so the same field drives marching cubes,
surface anchors for trim placement and the ground shadow.

Published figures: 4.662 m long, 1.917 m wide, 1.857 m tall, 2.750 m wheelbase on 255/60 R18 tyres.
Every outline here was measured on eight pictures (front, rear, from above and three-quarter) whose cameras
were solved together from some thirty shared points, the wheelbase, the tyres and the published length.
"""
import numpy as np
from numba import njit
from scipy.interpolate import CubicSpline, PchipInterpolator

WHEELBASE = 2.750
AXLE_X = WHEELBASE / 2
AXLES = (AXLE_X, -AXLE_X)
AXLE_Z = (.376, .376)            # loaded radii, front and rear
TRACK_Y = (.803, .803)
WHEELHOUSE = (.500, .620)        # inner walls, front and rear: the front ones leave room to steer
SHELL = 0.02
GAP = 0.0030
EDGE = 0.0035
HALF_W = .9585


def curve(xs, ys):
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    order = np.argsort(xs)
    f = PchipInterpolator(xs[order], ys[order], extrapolate=True)
    lo, hi = min(xs), max(xs)
    return lambda x: f(np.clip(x, lo, hi))


def flowing(xs, ys, soft):
    """A curve whose bend also changes gradually, so reflections run across it without a break. `soft` is the smoothing length."""
    f, lo, hi = curve(xs, ys), min(xs), max(xs)
    t = np.linspace(lo, hi, 1200)
    k = np.arange(-4, 4.01, .1)
    w = np.exp(-k * k / 2)
    v = sum(a * f(t + b * soft) for a, b in zip(w, k)) / w.sum()
    return CubicSpline(t, v)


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


@njit(nogil=True, cache=True)
def _sd_poly(px, pz, q, out):
    n = len(q)
    for m in range(px.size):
        x, z = px[m], pz[m]
        d, s, j = 1e30, 1., n - 1
        for i in range(n):
            ex, ez = q[j, 0] - q[i, 0], q[j, 1] - q[i, 1]
            wx, wz = x - q[i, 0], z - q[i, 1]
            t = min(1., max(0., (wx * ex + wz * ez) / (ex * ex + ez * ez + 1e-18)))
            bx, bz = wx - ex * t, wz - ez * t
            d = min(d, bx * bx + bz * bz)
            c1, c2, c3 = z >= q[i, 1], z < q[j, 1], ex * wz > ez * wx
            if (c1 and c2 and c3) or not (c1 or c2 or c3):
                s = -s
            j = i
        out[m] = s * np.sqrt(d)


def sd_poly(px, pz, pts):
    """Signed distance to a closed outline (inside is negative)."""
    px, pz = np.broadcast_arrays(np.asarray(px, float), np.asarray(pz, float))
    out = np.empty(px.size)
    _sd_poly(px.ravel(), pz.ravel(), np.ascontiguousarray(pts, dtype=np.float64), out)
    return out.reshape(px.shape)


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


def arc(pts, step=14.):
    """Traced marks joined by one smooth curve (centripetal Catmull-Rom), a point every `step` pixels."""
    p = np.array(pts, float)
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(1, len(q) - 2):
        a = q[i - 1:i + 3]
        t = np.r_[0, np.cumsum(np.sqrt(np.linalg.norm(np.diff(a, axis=0), axis=1)) + 1e-6)]
        n = max(1, int(np.ceil(np.linalg.norm(a[2] - a[1]) / step)))
        for u in np.linspace(t[1], t[2], n, endpoint=False):
            l = [((t[k + 1] - u) * a[k] + (u - t[k]) * a[k + 1]) / (t[k + 1] - t[k]) for k in range(3)]
            m = [((t[k + 2] - u) * l[k] + (u - t[k]) * l[k + 1]) / (t[k + 2] - t[k]) for k in range(2)]
            out.append(tuple(((t[2] - u) * m[0] + (u - t[1]) * m[1]) / (t[2] - t[1])))
    return out + [tuple(p[-1])]



def seg(pts, x, z):
    """Signed distance from the straight line through two points; positive to the left of the way they run."""
    (x0, z0), (x1, z1) = pts
    n = np.hypot(x1 - x0, z1 - z0)
    return ((x1 - x0) * (z - z0) - (z1 - z0) * (x - x0)) / n


def smooth_steps(xs, ys, soft):
    """Like flowing(), but safe outside its range."""
    f, lo, hi = flowing(xs, ys, soft), min(xs), max(xs)
    return lambda x: f(np.clip(x, lo, hi))


# --- Sides: a plan curve plus a section that leans in above the line through the door handles. ---
plan = smooth_steps([-2.30, -2.10, -1.95, -1.75, -1.4, -.8, 0., .7, 1.3, 1.7, 1.9, 2.05], [-.068, -.037, -.026, -.014, -.004, .0, .0, -.003, -.006, -.010, -.018, -.040], .06)
_sec = smooth_steps([.28, .40, .55, .70, .85, .97, 1.055, 1.095, 1.14, 1.20, 1.26, 1.35, 1.50, 1.62, 1.74, 1.90], [.880, .897, .899, .900, .904, .908, .907, .900, .886, .871, .854, .823, .775, .732, .686, .610], .016)
_taper = smooth_steps([-.6, .0, .3, .5, .8, 1.0], [0., -.004, -.024, -.042, -.066, -.076], .08)      # the cabin draws in towards the windscreen


def half_width(x, z):
    """Half the body's width at the doors and quarters."""
    return plan(x) + _sec(z) + _taper(x) * sstep(1.10, 1.45, z)


roof_z = smooth_steps([-2.10, -2.02, -1.95, -1.80, -1.6, -1.2, -.7, -.35, 0., .15, .30, .45], [1.760, 1.774, 1.784, 1.803, 1.818, 1.829, 1.829, 1.819, 1.796, 1.773, 1.738, 1.690], .05)
SCREEN = ((.868, 1.285), (.350, 1.704))         # the windscreen on the middle line


def screen_plane(x, y, z):
    """Positive ahead of the windscreen; it bows back towards the pillars."""
    ay = np.abs(y)
    return -seg(SCREEN, x + .095 * ay * ay + .10 * np.maximum(ay - .55, 0) ** 2, z)


_ry_up = smooth_steps([0., .30, .55, .67, .75, .82, .90, .95], [0., .012, .034, .058, .110, .226, .46, .72], .012)
_ry_low = smooth_steps([0., .30, .55, .67, .75, .82, .88, .93, .96], [0., .004, .007, .012, .032, .082, .190, .385, .57], .012)
_rx = smooth_steps([.28, .36, .45, .56, .66, .76, .90, 1.02, 1.13, 1.20, 1.27, 1.33, 1.50, 1.66, 1.715, 1.735, 1.765, 1.80], [-2.210, -2.285, -2.328, -2.334, -2.322, -2.300, -2.306, -2.326, -2.345, -2.340, -2.322, -2.292, -2.170, -2.052, -2.012, -2.005, -1.985, -1.955], .012)


def rear_x(y, z):
    ay = np.abs(y)
    w = sstep(.60, 1.04, z)
    return _rx(z) + _ry_up(ay) * w + _ry_low(ay) * (1 - w) + (.055 * sstep(1.26, 1.42, z) + .022 + .014 * sstep(.82, .68, z)) * sstep(.42, .72, ay) + .55 * np.maximum(.50 - z, 0) * sstep(.60, .86, ay)


_fy = smooth_steps([0., .20, .37, .50, .60, .70, .80, .86, .91, .96], [2.236, 2.222, 2.186, 2.142, 2.098, 2.050, 2.002, 1.970, 1.920, 1.820], .02)
_fz = smooth_steps([.26, .31, .36, .43, .55, .70, .80, .90, 1.0, 1.06, 1.10, 1.16, 1.24], [-.110, -.050, -.022, -.004, 0., .004, -.004, -.016, -.036, -.056, -.085, -.17, -.35], .012)


def front_x(y, z):
    """The nose: bumper, grille and lamps lie on this one surface before their recesses are cut."""
    ay = np.abs(y)
    # A crisp fold runs from the outer end of the lamp to the foot of the grille; above it the bumper leans back to the lamp.
    d = z - np.interp(ay, [0., .37, .47, .60, .72, .86], [.772, .780, .812, .842, .860, .884])
    lean = np.clip(.5 * (d + np.sqrt(d * d + .004 ** 2)) / .055, 0, 1) * sstep(1.06, .95, z)
    wide = sstep(.62, .82, ay)
    return _fy(ay) + _fz(z) + .013 * wide * sstep(.38, .52, z) - .030 * sstep(.36, .56, ay) * lean - hollow(ay, z)


def hollow(ay, z):
    """How deep the fog lamp's bay lies: crisp at its rim, steep above, outside and below, and running in slowly from the middle."""
    k = lambda a, b, r=1.3: .5 * (a + b - np.sqrt((a - b) ** 2 + r * r))
    top = (.748 + .020 * sstep(.50, .74, ay) - z) / .026
    low = (z - .492 - .012 * sstep(.62, .84, ay)) / .032
    out = (.850 - .10 * np.maximum(.60 - z, 0) - ay) / .026
    into = (ay - .500 - .10 * np.maximum(.56 - z, 0)) / .095
    t = np.minimum(np.minimum(top, low), np.minimum(out, into))            # then with round corners
    t = np.minimum(t, k(k(top, low), k(out, into)))
    return .032 * np.clip(t, 0, 1)


# --- Bonnet: its height on the middle line, a flat raised panel and the fall to the wings. ---
hood_z = smooth_steps([.60, .80, 1.0, 1.3, 1.6, 1.8, 1.95, 2.05, 2.12, 2.2], [1.262, 1.252, 1.240, 1.221, 1.192, 1.163, 1.131, 1.105, 1.080, 1.045], .05)
ridge_y = curve([.80, 1.2, 1.6, 2.1], [.470, .415, .350, .262])


def hood_top(x, ay):
    d = ay - ridge_y(x)                      # one crisp edge, then a gentle run-out towards the wing
    swell = .020 * np.exp(-.5 * (d + np.sqrt(d * d + .004 ** 2)) / .024) * sstep(2.13, 1.95, x)
    shoulder = .034 * sstep(.48, .78, ay) * sstep(1.76, 1.35, x)          # the wings stand up beside the panel
    drop = .030 * sstep(.42, .80, ay) * sstep(1.50, 1.92, x)              # and fall away towards the lamps
    return hood_z(x) - .010 - .026 * ay * ay + swell + shoulder - drop


# --- Wheel openings and the black flares round them. ---
ARCH = ((1.362, .392, .478, .540), (-1.392, .392, .452, .512))          # centre x and z, inner and outer radius


def _ring(x, z, k, r):
    """Distance from an arch; below its centre it runs straight down, leaning out a little."""
    cx, cz, *_ = ARCH[k]
    low = np.maximum(cz - z, 0)
    return np.hypot(x - cx, np.maximum(z - cz, 0) * (1.0 if k else .985)) - r - .10 * low


def wheelhouse(x, y, z):
    """Positive inside the wheel openings."""
    ay = np.abs(y)
    a = smin(.010 - _ring(x, z, 0, ARCH[0][2]), ay - WHEELHOUSE[0], .03)
    b = smin(.010 - _ring(x, z, 1, ARCH[1][2]), ay - WHEELHOUSE[1], .03)
    return np.maximum(a, b)


def flare_sd(x, y, z):
    """Black plastic lips, standing proud of the wings."""
    ay = np.abs(y)
    f = None
    for k in (0, 1):
        out_ = _ring(x, z, k, ARCH[k][3])
        inn = _ring(x, z, k, ARCH[k][2])
        cx = ARCH[k][0]
        away = x - cx if k == 0 else cx - x            # the lip draws in round the corners of the car
        wide = .9520 - .60 * np.maximum(away - .22, 0) ** 1.6
        d = smax(np.maximum(out_, -inn), ay - wide + .22 * np.clip(out_ + .030, 0, .05), .012)
        d = np.maximum(d, .74 - ay)
        f = d if f is None else np.minimum(f, d)
    return f


def on_flare(x, z):
    """Negative on the flares, side on."""
    return np.minimum(np.maximum(_ring(x, z, 0, ARCH[0][3]), -_ring(x, z, 0, ARCH[0][2]) - .03), np.maximum(_ring(x, z, 1, ARCH[1][3]), -_ring(x, z, 1, ARCH[1][2]) - .03))


# --- Black sill cladding with its silver blade. ---
CLAD = np.array([(.86, .20), (.86, .385), (.82, .396), (.735, .428)] + arc([(.735, .428), (.640, .470), (.540, .492), (.40, .500)], .02) + [(0., .523), (-.28, .541)] + arc([(-.28, .541), (-.48, .561), (-.575, .566), (-.66, .550), (-.76, .508), (-.83, .485), (-.90, .490)], .02) + [(-.95, .50), (-.95, .20)])
BLADE = np.array(arc([(.790, .347), (.690, .372), (.570, .398), (.480, .411)], .02) + [(-.27, .437), (-.50, .446)] + arc([(-.50, .446), (-.570, .438), (-.630, .408), (-.690, .371)], .01) + [(-.20, .360), (.30, .351)])


def blade_sd(x, z):
    return sd_poly(x, z, BLADE)


floor_z = curve([2.3, 2.1, 1.9, 1.6, .85, .80, -.86, -.92, -1.85, -2.05, -2.35], [.300, .300, .300, .30, .330, .330, .330, .36, .37, .360, .345])


CREASE = curve([1.90, 1.86, 1.81, 1.70, 1.53, 1.353, 1.168, 1.008, .875, .75, .165, -.279, -.812, -1.300, -1.38, -1.48, -1.62, -1.82, -1.95],
               [.900, .938, .990, 1.046, 1.091, 1.105, 1.099, 1.076, 1.057, 1.050, 1.069, 1.088, 1.108, 1.126, 1.108, 1.080, 1.062, 1.082, 1.140])
CREASE_AT = smooth_steps([2.05, 1.88, 1.70, 1.0, .75, -1.2, -1.75, -2.06], [.880, .908, .921, .921, .914, .914, .915, .895], .04)


def crease(x, z):
    """How far the skin stands out to form the sharp shoulder fold: along the doors under the handles, over the front wheel
    to the lamp, and through the rear quarter. Above the fold the side leans in along a straight line."""
    d = z - CREASE(x)
    line = CREASE_AT(x) - .145 * d - .190 * np.sqrt(d * d + .006 ** 2)
    return smax(line - _sec(z), 0., .022)


def lower_outer(x, y, z):
    """The complete skin, without recesses."""
    ay = np.abs(y)
    side = (ay - half_width(x, z)) * .97
    # The doors draw in above the cladding, which stands a little proud.
    mid = sstep(1.05, .35, x) * sstep(-1.25, -.35, x)
    side = side + .015 * mid * np.exp(-((z - .66) / .10) ** 2) * sstep(.40, .55, z)
    # The wings swell over the wheels.
    side = side - crease(x, z) - .008 * sstep(.86, .50, np.hypot(x - 1.362, z - .44)) * sstep(1.16, .80, z) - .011 * sstep(.88, .50, np.hypot(x + 1.392, z - .42))
    clad = sd_poly(x, z, CLAD)
    side = side - .007 * sstep(.0065, -.0065, clad)
    top = z - roof_z(x) + .040 * ay * ay + .30 * np.maximum(ay - .52, 0) ** 2
    cabin = smax(side, top, .075)
    cabin = smax(cabin, screen_plane(x, y, z), .045)
    hood = smax(side, (z - hood_top(x, ay)) * .985, .046)
    f = smin(cabin, hood, .018)
    # On the side both are the same skin; blending them there would leave a step along the windscreen's line.
    beside = sstep(.72, .84, ay) * sstep(1.24, 1.14, z)
    f = f + (np.minimum(cabin, hood) - .0045 - f) * beside
    front = (x - front_x(y, z)) / np.sqrt(1 + np.clip((ay - .1) * 1.35, 0, 2.2) ** 2)
    f = smax(f, front, .030)
    rear = (rear_x(y, z) - x) * np.where(z > 1.28, .80, .97) / np.sqrt(1 + np.clip((ay - .66) * 8.0, 0, 3.0) ** 2)
    f = smax(f, rear, .028)
    f = smax(f, floor_z(x) - z, .03)
    f = smax(f, wheelhouse(x, y, z), .008)
    return np.minimum(f, np.maximum(flare_sd(x, y, z), floor_z(x) - z - .02))


def outer(x, y, z):
    return lower_outer(x, y, z)


# --- Glass. ---
_DOOR_TOP = [(.800, 1.216), (.735, 1.275), (.655, 1.340), (.520, 1.452), (.385, 1.556), (.270, 1.644), (.195, 1.690), (.105, 1.717), (-.05, 1.731), (-.300, 1.742)]
_BELT = [(.800, 1.203), (.565, 1.212), (.140, 1.231), (-.280, 1.250), (-.640, 1.262), (-.800, 1.267), (-.900, 1.281), (-1.037, 1.313), (-1.120, 1.329), (-1.210, 1.334), (-1.650, 1.340)]
_CHROME = arc([(-1.650, 1.340), (-1.745, 1.352), (-1.820, 1.397), (-1.866, 1.452), (-1.872, 1.505), (-1.838, 1.615), (-1.785, 1.690), (-1.720, 1.722), (-1.640, 1.734), (-1.470, 1.738)], .012)
DLO = np.array(arc(_DOOR_TOP, .03) + [(-.70, 1.748), (-1.20, 1.746), (-1.47, 1.740)] + _CHROME[::-1] + arc(_BELT[4:][::-1], .02) + _BELT[:4][::-1])
FRONT_WINDOW = (np.array(arc([(.690, 1.250), (.610, 1.332), (.500, 1.425), (.385, 1.514), (.235, 1.622), (.170, 1.662), (.090, 1.683), (-.05, 1.692), (-.232, 1.698)], .02) + [(-.243, 1.688), (-.186, 1.284), (-.176, 1.276)]), 0.)
REAR_WINDOW = (np.array([(-.418, 1.700), (-.404, 1.690), (-.374, 1.292), (-.385, 1.283), (-.690, 1.295)] + arc([(-.690, 1.295), (-.820, 1.300), (-.930, 1.318), (-1.040, 1.346), (-1.090, 1.352)], .02) + [(-1.100, 1.362), (-1.122, 1.692), (-1.112, 1.702)]), 0.)
QUARTER_WINDOW = (np.array([(-1.330, 1.366), (-1.640, 1.368)] + arc([(-1.640, 1.368), (-1.722, 1.376), (-1.795, 1.420), (-1.833, 1.468), (-1.838, 1.505), (-1.808, 1.600), (-1.760, 1.672), (-1.700, 1.701), (-1.640, 1.709)], .012) + [(-1.235, 1.716), (-1.224, 1.706), (-1.318, 1.374)]), 0.)
SIDE_ONLY = .40


def side_cut(x, y, z, ol):
    return np.maximum(rounded(x, z, *ol), SIDE_ONLY - np.abs(y))


def pillar_y(z):
    """The windscreen's edge against the A-pillar."""
    return .742 - .358 * (z - 1.285)


def cowl_x(y):
    return .955 - .24 * y * y + .055 * sstep(.48, .84, np.abs(y))


def screen_edge(x, y, z):
    """The windscreen and its black cowl, out to the paint."""
    ay = np.abs(y)
    f = smax((ay - pillar_y(z)) * .94, np.maximum((x - cowl_x(y)) * .75, (.345 - .095 * ay * ay - x) * .8), .02)
    return np.maximum(f, 1.10 - z)


def screen_cut(x, y, z):
    ay = np.abs(y)
    f = smax((ay - pillar_y(z) + .034) * .94, np.maximum(1.302 - .02 * ay - z, .400 - .095 * ay * ay - x), .04)
    return np.maximum(f, x - 1.0)


GATE_Y = curve([.50, .61, .75, 1.08, 1.20, 1.36, 1.47, 1.59, 1.70, 1.78, 1.84], [.655, .658, .668, .680, .672, .650, .633, .609, .586, .569, .560])
GLASS_LOW, GLASS_TOP = 1.318, 1.705


def backlight_edge(x, y, z):
    f = np.maximum(np.abs(y) - GATE_Y(z) + .006, GLASS_LOW + .02 * y * y - z)
    return np.maximum(f, np.maximum(z - GLASS_TOP, x + 1.60))


def backlight_cut(x, y, z):
    f = smax(np.abs(y) - GATE_Y(z) + .050, np.maximum(GLASS_LOW + .034 + .03 * y * y - z, z - GLASS_TOP + .022), .05)
    return np.maximum(f, x + 1.60)


def windows(x, y, z):
    w = np.minimum(side_windows(x, y, z), side_cut(x, y, z, QUARTER_WINDOW))
    return np.minimum(w, np.minimum(screen_cut(x, y, z), backlight_cut(x, y, z)))


def side_windows(x, y, z):
    return np.minimum(side_cut(x, y, z, FRONT_WINDOW), side_cut(x, y, z, REAR_WINDOW))


# --- The nose, all in (y, z) as seen from ahead. ---
def poly_yz(pts, r=.006):
    q = outline(pts, r)
    return lambda y, z: rounded(np.abs(y), z, *q)


LAMP = np.array(arc([(.940, 1.022), (.905, 1.056), (.868, 1.074), (.800, 1.0795), (.660, 1.0725), (.534, 1.0600)], .02) + [(.519, 1.022), (.492, .892)] + arc([(.560, .899), (.595, .884), (.627, .869), (.668, .879), (.738, .892), (.822, .915), (.875, .950), (.925, .998)], .015))
GRILLE = [(-.05, 1.043), (.440, 1.040), (.476, 1.030), (.464, .892), (.374, .817), (-.05, .811)]
BRIGHT = [(-.05, 1.079), (.410, 1.0765), (.523, 1.055), (.518, 1.040), (.430, 1.046), (-.05, 1.048)]             # bright bar over the grille
FOG = [(.803, .722), (.742, .722), (.590, .690), (.566, .662), (.630, .534), (.655, .521), (.780, .530), (.813, .560), (.823, .700)]
FOG_BAY = [(.838, .746), (.720, .750), (.560, .716), (.520, .690), (.590, .525), (.640, .496), (.800, .505), (.840, .545), (.852, .715)]
MESH = [(-.05, .698), (.345, .698), (.385, .684), (.462, .576), (-.05, .576)]
APRON = [(-.05, .573), (.400, .566), (.458, .553), (.508, .478), (.556, .428), (-.05, .420)]
SLOT = [(-.05, .452), (.330, .452), (.345, .424), (-.05, .424)]
SKID = [(-.05, .4155), (.570, .4085), (.632, .312), (.60, .20), (-.05, .20)]
grille_sd, bright_sd, fog_sd, bay_sd = poly_yz(GRILLE, .010), poly_yz(BRIGHT, .003), poly_yz(FOG, .014), poly_yz(FOG_BAY, .030)
mesh_sd, apron_sd, slot_sd, skid_sd = poly_yz(MESH, .012), poly_yz(APRON, .008), poly_yz(SLOT, .006), poly_yz(SKID, .004)
PAINT_LOW = .428                 # below this the front bumper is bare black plastic


def headlamp_sd(x, y, z):
    # On the side it runs out to a point well back on the wing, as traced.
    edge = np.interp(z, [.86, .896, .916, .950, .987, 1.029, 1.055, 1.075, 1.084, 1.11], [2.10, 2.013, 1.964, 1.924, 1.874, 1.800, 1.846, 1.872, 1.897, 1.97])
    return np.maximum(sd_poly(np.abs(y), z, LAMP), (edge - x) * .55)


# --- The tail, all in (y, z) as seen from behind. ---
TAIL = np.array([(.586, 1.704), (.652, 1.690), (.678, 1.655), (.695, 1.570)] + arc([(.695, 1.570), (.708, 1.500), (.722, 1.420), (.745, 1.362), (.785, 1.318), (.826, 1.280)], .02) + [(.840, 1.255), (.842, 1.170), (.835, 1.100), (.824, 1.086), (.683, 1.078)] + [(float(GATE_Y(q)) + .0045, q) for q in (1.10, 1.20, 1.30, 1.36, 1.47, 1.59)])
POCKET = [(-.05, 1.138), (.455, 1.135), (.440, 1.080), (.365, .905), (.330, .866), (.275, .852), (-.05, .850)]
PLATE = [(-.268, 1.052), (.268, 1.052), (.268, .922), (-.268, .922)]
FOOT = [(.712, .600), (.520, .596), (.527, .500), (.690, .492), (.706, .515)]            # reversing lamp and red reflector
TAILSKID = [(-.05, .470), (.500, .466), (.560, .420), (.520, .392), (-.05, .388)]
pocket_sd, plate_sd, foot_sd, tailskid_sd = poly_yz(POCKET, .030), poly_yz(PLATE, .010), poly_yz(FOOT, .010), poly_yz(TAILSKID, .008)
_BLACK_LINE = curve([0., .655, .665, .785, .829, .885, .97], [.748, .748, .747, .715, .565, .541, .535])


_tail_side = curve([1.05, 1.15, 1.22, 1.29, 1.36, 1.46], [2.170, 2.140, 2.115, 2.085, 1.93, 1.60])       # how far it runs round the corner


def tail_sd(x, y, z):
    return np.maximum(sd_poly(np.abs(y), z, TAIL), x + _tail_side(z))


def black_rear(x, y, z):
    """Negative on the bare plastic of the rear bumper and the tailgate's foot."""
    return np.maximum(z - _BLACK_LINE(np.abs(y)), x + 1.80)


# --- Doors and lids. ---
_B = [(-.300, 1.745), (-.286, 1.640), (-.270, 1.450), (-.268, 1.250), (-.271, 1.100), (-.274, .950), (-.270, .650), (-.267, .350)]
_R = [(-1.196, 1.748), (-1.245, 1.560), (-1.292, 1.340), (-1.311, 1.240), (-1.302, 1.100)]
_arch = [(-1.392 + (.512 + GAP * 2) * float(np.cos(t)), .392 + (.512 + GAP * 2) * float(np.sin(t))) for t in np.linspace(1.315, .03, 26)]
FRONT_DOOR = (np.array(arc([(.735, .350), (.770, .395), (.796, .470), (.806, .590), (.812, .760), (.812, .930), (.806, 1.080), (.800, 1.216)], .02)[:-1] + arc(_DOOR_TOP, .03) + arc(_B[1:], .02)), 0.)
REAR_DOOR = (np.array(arc(_B, .02)[::-1] + arc(_R, .02) + [(-1.274, .930)] + _arch + [(-.868, .350)]), 0.)
HANDLES = ((-.085, 1.108), (-1.105, 1.152))
FUEL = outline([(-1.555, 1.140), (-1.795, 1.140), (-1.795, .978), (-1.555, .978)], .034)


def door_region(x, y, z, ol, sign):
    reach = .100 + .050 * sstep(1.30, 1.60, z)
    return np.maximum(rounded(x, z, *ol), half_width(x, z) - reach - sign * y)


DOORS = {"Door FL": (FRONT_DOOR, 1), "Door FR": (FRONT_DOOR, -1),
         "Door RL": (REAR_DOOR, 1), "Door RR": (REAR_DOOR, -1)}
BONNET_LOW = 1.0835
hood_edge = curve([.70, .95, 1.35, 1.58, 1.77, 1.93, 2.00, 2.1], [.838, .846, .851, .846, .829, .800, .780, .74])


def bonnet_region(x, y, z):
    ay = np.abs(y)
    f = np.maximum((ay - hood_edge(x)) * .97, np.maximum(BONNET_LOW - z, cowl_x(y) + .004 - x))
    return np.maximum(f, -lower_outer(x, y, z) - .036)


GATE_LOW = .606
HINGE = (-2.322, -.676)            # the tailgate's upright hinge line, on the car's right, close under the skin


def tailgate_region(x, y, z):
    """The gate with its spoiler: cut in front of the spoiler across the roof. Its free edge is tapered so that it can swing out."""
    ay = np.abs(y)
    deep = np.maximum(x - HINGE[0], 0)
    edge = GATE_Y(z) - np.where(y > 0, .5 * deep * deep, 0)
    f = np.maximum((ay - edge) * .96, GATE_LOW - z)
    return np.maximum(f, x + 1.838 + .02 * ay)


LIDS = {'Bonnet': bonnet_region, 'Tailgate': tailgate_region}
LID_GAP = .0030


def recess(f, region, depth, k=.004):
    return smax(f, -np.maximum(region, -(f + depth)), k)


def groove(d, depth, width):
    return depth * np.exp(-(d / width) ** 2)


SKY = (-1.355, -.010, .447)            # panoramic roof glass: rear and front edge, half width


def sky_sd(x, y, z):
    return np.maximum(rbox2(x - (SKY[0] + SKY[1]) / 2, y, (SKY[1] - SKY[0]) / 2, SKY[2] - .015 * sstep(-.3, -1.35, x), .05), 1.60 - z)


def seam_front(x, z):
    """From the lamp's outer corner down to the wheel arch."""
    return seg(((1.835, .985), (1.690, .893)), x, z)


SEAM_R = np.array(arc([(-2.165, 1.112), (-2.110, 1.106), (-2.060, 1.070), (-2.038, .985), (-2.010, .930), (-1.955, .888), (-1.850, .840), (-1.760, .790)], .01))


def seam_rear(x, z):
    d = None
    for a, b in zip(SEAM_R[:-1], SEAM_R[1:]):
        t = np.clip(((x - a[0]) * (b[0] - a[0]) + (z - a[1]) * (b[1] - a[1])) / ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2), 0, 1)
        q = np.hypot(x - a[0] - t * (b[0] - a[0]), z - a[1] - t * (b[1] - a[1]))
        d = q if d is None else np.minimum(d, q)
    return d


def solid(x, y, z):
    ay = np.abs(y)
    f = lower_outer(x, y, z)
    if np.max(x) > 1.5:
        front = 1.60 - x
        f = recess(f, headlamp_sd(x, y, z), .085)
        f = recess(f, np.maximum(grille_sd(y, z), front), .075, .006)
        f = recess(f, np.maximum(bright_sd(y, z), front), .004, .003)
        f = recess(f, np.maximum(fog_sd(y, z), front), .030, .005)
        f = recess(f, np.maximum(mesh_sd(y, z), front), .070, .008)
        f = f + .006 * sstep(.003, -.003, np.maximum(apron_sd(y, z), front))
        f = recess(f, np.maximum(slot_sd(y, z), front), .040, .005)
        f = f - .006 * sstep(.004, -.004, np.maximum(skid_sd(y, z), front)) * sstep(.30, .33, z)
        f = f + np.where((x > 1.65) & (ay > .55), groove(z - PAINT_LOW, .004, .0035), 0)
        f = f + np.where((ay > .70) & (x > 1.60) & (z < 1.0), groove(np.abs(seam_front(x, z)), .0035, .0030), 0) * sstep(-.004, .006, headlamp_sd(x, y, z))
    if np.min(x) < -1.5:
        rear = x + 1.60
        f = recess(f, tail_sd(x, y, z), .016, .003)
        f = f + .020 * sstep(.012, -.030, np.maximum(pocket_sd(y, z) * .8, rear))
        f = f + .010 * sstep(.004, -.004, np.maximum(plate_sd(y, z), rear))
        f = recess(f, np.maximum(foot_sd(y, z), rear), .022, .004)
        f = f - .006 * sstep(.004, -.004, np.maximum(tailskid_sd(y, z), rear))
        f = recess(f, backlight_edge(x, y, z), .010, .003)
        f = f + np.where(x < -1.80, .0045 * sstep(.004, -.004, black_rear(x, y, z)) * sstep(.70, .64, ay), 0)
        q = np.maximum(np.abs(y - .478) / .100, np.abs(z - 1.206) / .034)
        f = f + np.where(x < -1.9, .014 * sstep(1.0, .75, q), 0)
        f = f + np.where((ay > .70) & (x < -1.70) & (z < 1.10), groove(seam_rear(x, z), .0035, .0030), 0)
        flap = np.where(y > .5, np.abs(rounded(x, z, *FUEL)), 1.)
        f = f + groove(flap, .0035, .0028)
    for hx, hz in HANDLES:
        q = np.sqrt(((x - hx) / .082) ** 2 + ((z - hz) / .044) ** 2)
        f = f + np.where(ay > .5, .016 * sstep(1.0, .45, q), 0)
    f = recess(f, np.maximum(sd_poly(x, z, DLO), SIDE_ONLY - ay), .0045, .003)
    f = f - .0035 * sstep(.007, -.007, np.maximum(blade_sd(x, z), .5 - ay))
    f = recess(f, screen_edge(x, y, z), .003, .003)
    f = recess(f, sky_sd(x, y, z), .003, .003)
    return f


def shell(x, y, z):
    f = solid(x, y, z)
    s = np.maximum(f, -f - SHELL)
    return smax(s, -windows(x, y, z), EDGE)


def body(x, y, z):
    s = shell(x, y, z)
    for ol, sign in DOORS.values():
        s = smax(s, GAP - door_region(x, y, z, ol, sign), EDGE)
    for region in LIDS.values():
        s = smax(s, LID_GAP - region(x, y, z), .006)
    return s


def lid(name):
    return lambda x, y, z: smax(shell(x, y, z), LIDS[name](x, y, z) + LID_GAP, .006)


def door(name):
    ol, sign = DOORS[name]
    return lambda x, y, z: smax(shell(x, y, z), door_region(x, y, z, ol, sign) + GAP, EDGE)


def outline_points(half, step=.012, r=.020):
    """Points right round a symmetric front outline, following its rounded edge."""
    from skimage.measure import find_contours
    ys, zs = np.arange(-.95, .951, .004), np.arange(.20, 1.20, .004)
    Y, Z = np.meshgrid(ys, zs, indexing='ij')
    c = max(find_contours(rounded(np.abs(Y), Z, *outline(half, r)), 0), key=len)[:-1]
    p = np.stack([np.interp(c[:, 0], range(len(ys)), ys), np.interp(c[:, 1], range(len(zs)), zs)], 1)
    q = np.vstack([p, p[:1]])
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    t = np.linspace(0, d[-1], int(d[-1] / step) + 1)[:-1]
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
