"""Signed-distance description of the Mercedes-AMG G 63 (the second-generation W463 with the face it wore from 2018 to 2023).

Units are metres. +x points forward, +y to the car's left, +z up and the
ground is z = 0. The middle of the wheelbase sits at x = 0. Every function
accepts broadcastable NumPy arrays, so the same field drives marching cubes,
surface anchors for trim placement and the ground shadow.

Published figures: 4.873 m long with its spare wheel, 1.984 m wide, 1.969 m tall, 2.890 m wheelbase, 285/45 R21 tyres.
Every outline here was measured on ten photographs whose cameras were solved together from some fifty shared points
and the wheelbase; points seen from two sides agree to about a centimetre.
"""
import numpy as np
from numba import njit
from scipy.interpolate import CubicSpline, PchipInterpolator

WHEELBASE = 2.890
AXLE_X = WHEELBASE / 2
AXLES = (AXLE_X, -AXLE_X)
AXLE_Z = (.390, .390)            # loaded radii, front and rear
TRACK_Y = (.826, .826)
WHEELHOUSE = (.500, .640)        # inner walls, front and rear: the front ones leave room to steer
SHELL = 0.02
GAP = 0.0030
EDGE = 0.0035
HALF_W = .992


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



# --- The box: a flat side, a sharp crease under the windows, and glass that leans in to the drip rail. ---
CREASE, LOW_CREASE = 1.176, .803
_sec = curve([.40, .55, .70, .796, .806, 1.00, 1.165, 1.178, 1.200, 1.265, 1.50, 1.76, 1.86, 2.0], [.866, .874, .878, .880, .885, .886, .886, .881, .862, .850, .815, .777, .763, .743])
_nip = smooth_steps([-2.3, -1.9, -1.45, -1.05, -.5, .5, .9, 1.35, 1.9, 2.3], [.050, .028, .009, .002, 0, 0, .003, .017, .050, .075], .06)       # the side draws in a little at both ends
roof_z = smooth_steps([-2.05, -1.90, -1.6, -1.1, -.5, 0., .25, .42, .55], [1.900, 1.926, 1.951, 1.963, 1.964, 1.952, 1.932, 1.898, 1.860], .06)
rail_z = curve([-1.90, -1.2, -.4, .43], [1.856, 1.852, 1.845, 1.834])         # the drip rail along the side
back_x = curve([.45, .70, 1.0, 1.17, 1.30, 1.50, 1.785, 1.89, 1.95], [-2.176, -2.180, -2.186, -2.187, -2.158, -2.112, -2.040, -2.013, -1.990])
SCREEN = ((.7380, 1.323), (.4890, 1.806))         # the windscreen's face, side on
SEAMS = (.107, .320, .540)                        # joints pressed along the roof


def half_width(x, z):
    """Half the body's width at the doors and quarters."""
    return _sec(z) - _nip(x)


def cabin_sd(x, y, z):
    ay = np.abs(y)
    side = (ay - half_width(x, z)) * .985
    top = z - roof_z(x) + .040 * ay * ay + .30 * np.maximum(ay - .50, 0) ** 2
    for r in SEAMS:
        top = top + .0045 * np.exp(-((ay - r) / .008) ** 2) * sstep(-1.93, -1.88, x) * sstep(-.42, -.50, x)
    back = back_x(z) + .030 * ay * ay - x
    front = -seg(SCREEN, x + .028 * ay * ay, z)
    f = smax(side, top, .055)
    f = smax(f, back, .070)
    return smax(f, front, .016)


# --- Bonnet, wings and the upright nose. ---
SHUT = [(.762, .862), (1.25, .717), (1.80, .555), (2.05, .478)]         # the bonnet's side shut line, from above
wing_z = smooth_steps([.60, .76, 1.30, 1.80, 2.00, 2.15, 2.25], [1.172, 1.166, 1.128, 1.086, 1.069, 1.058, 1.050], .05)
hood_z = smooth_steps([.60, .86, 1.0, 1.43, 1.80, 2.00, 2.06, 2.12, 2.20], [1.268, 1.262, 1.252, 1.213, 1.180, 1.161, 1.154, 1.146, 1.136], .02)
_ridge = curve([.80, .92, 1.43, 2.04, 2.2], [.475, .470, .402, .318, .300])
_shut_y = curve([q[0] for q in SHUT] + [2.20], [q[1] for q in SHUT] + [.440])
_nose = curve([.60, .70, .90, 1.005, 1.077, 1.10], [2.182, 2.180, 2.160, 2.143, 2.128, 2.122])


def face_x(y, z):
    """The nose, seen from above: nearly straight over the grille, falling back past the lamps."""
    ay = np.abs(y)
    return _nose(z) - .085 * ay * ay - .55 * np.maximum(ay - .60, 0) ** 2


def nose_sd(x, y, z):
    """Wings and grille panel."""
    ay = np.abs(y)
    f = smax(ay - half_width(x, np.minimum(z, 1.16)), z - wing_z(x) - .006, .022)
    f = smax(f, x - face_x(y, z), .055)
    return np.maximum(f, .60 - x)


def hood_sd(x, y, z):
    ay = np.abs(y)
    inside = _shut_y(x) - ay                      # metres inboard of the shut line
    top = wing_z(x) + (hood_z(x) - wing_z(x)) * np.clip(inside / (.055 + .13 * sstep(1.9, .95, x)), 0, 1.4) ** .62 * .93
    top = smin(top, hood_z(x) - .010 * ay * ay - .006 * sstep(.012, -.012, ay - _ridge(x)), .030)
    f = np.maximum((z - top) * .90, -inside * .95)
    lip = x - (2.180 - .10 * ay * ay)
    f = smax(f, lip + .9 * np.maximum(1.10 - z, 0), .045)
    return np.maximum(f, np.maximum(.60 - x, 1.02 - z))


# The scuttle between bonnet and glass.
def cowl_sd(x, y, z):
    ay = np.abs(y)
    f = smax(z - 1.262 - .74 * (.905 - x) + .02 * ay * ay, ay - half_width(x, z), .03)
    return np.maximum(np.maximum(f, x - .905), np.maximum(.50 - x, 1.0 - z))


floor_z = curve([2.4, 1.96, 1.94, .80, .70, -.82, -.92, -1.85, -1.95, -2.3], [.688, .688, .640, .445, .440, .440, .445, .640, .681, .681])      # nose and tail reach a little below the bumpers' tops

# --- Wheel openings and the painted flares over them, side on. ---
F_OUT = [(.794, .505), (.900, .645), (1.012, .797), (1.058, .857), (1.112, .900), (1.190, .930), (1.270, .942), (1.440, .945), (1.590, .941), (1.700, .932), (1.800, .910), (1.860, .870), (1.920, .790), (1.955, .709)]
F_IN = [(.852, .505), (.950, .640), (1.042, .755), (1.092, .814), (1.138, .850), (1.205, .869), (1.290, .875), (1.450, .875), (1.600, .868), (1.690, .844), (1.760, .790), (1.812, .709)]
R_OUT = [(-.900, .505), (-.978, .690), (-1.062, .860), (-1.120, .915), (-1.200, .950), (-1.300, .963), (-1.430, .968), (-1.640, .961), (-1.710, .945), (-1.770, .915), (-1.860, .828), (-1.935, .709)]
R_IN = [(-1.000, .505), (-1.095, .660), (-1.150, .780), (-1.190, .840), (-1.250, .876), (-1.330, .892), (-1.490, .897), (-1.660, .886), (-1.720, .862), (-1.770, .824), (-1.845, .709)]


def _loop(out, inn):
    return np.array(arc(out, .012) + arc(inn[::-1], .012))


F_LOOP, R_LOOP = _loop(F_OUT, F_IN), _loop(R_OUT, R_IN)
F_HOLE = np.array([(.852, .20)] + arc(F_IN, .012) + [(1.850, .600), (1.900, .20)])
R_HOLE = np.array([(-1.940, .20), (-1.905, .600)] + arc(R_IN[::-1], .012) + [(-1.000, .20)])

F_EDGE = np.array([(.794, 0.)] + arc(F_OUT, .012) + [(1.955, 0.)])         # everything inside a flare's outer edge
R_EDGE = np.array([(-1.935, 0.)] + arc(R_OUT[::-1], .012) + [(-.900, 0.)])
WING_JOINT = ((.812, 1.155), (1.020, .800))       # where the wing meets the panel ahead of the door


def wing_joint(x, y, z):
    return np.maximum(np.maximum(np.abs(seg(WING_JOINT, x, z)), z - 1.172), .60 - np.abs(y))


def wheelhouse(x, y, z):
    """Positive inside the wheel openings."""
    ay = np.abs(y)
    a = smin(.010 - sd_poly(x, z, F_HOLE), ay - WHEELHOUSE[0], .03)
    b = smin(.010 - sd_poly(x, z, R_HOLE), ay - WHEELHOUSE[1], .03)
    return np.maximum(a, b)


def _reach(d):
    """How far a flare stands out, d inside its outer edge: a flat bevel, then an upright lip."""
    return .884 + .105 * np.clip(d / .046, 0, 1)


def flare_sd(x, y, z):
    ay = np.abs(y)
    front = x > 0
    loop = np.where(front, sd_poly(x, z, F_LOOP), sd_poly(x, z, R_LOOP))
    out = np.clip(-np.where(front, sd_poly(x, z, F_EDGE), sd_poly(x, z, R_EDGE)), 0, .2)          # distance inside the outer edge
    f = smax(loop, (ay - _reach(out) + _nip(x) * .5) * .80, .010)
    f = smax(f, .70 - ay, .01)
    return f


# --- Glass. ---
_wq = [(-1.887, 1.763), (-1.185, 1.762), (-1.246, 1.273), (-1.980, 1.280)]
_wr = [(-1.008, 1.767), (-.365, 1.759), (-.403, 1.265), (-1.022, 1.270)]
_wf = [(-.172, 1.763), (.372, 1.756), (.604, 1.262), (-.162, 1.261)]
QUARTER, REAR_GLASS, FRONT_GLASS = outline(_wq, .060), outline(_wr, .050), outline(_wf, .045)
VENT = outline([(-1.931, 1.733), (-1.968, 1.733), (-2.050, 1.304), (-2.016, 1.304)], .012)
SCREEN_YZ, _sr = outline([(-.762, 1.330), (.762, 1.330), (.712, 1.800), (-.712, 1.800)], .050)
SCREEN_YZ = np.array(SCREEN_YZ)
GATE_YZ, _gr = outline([(-.503, 1.300), (.503, 1.300), (.468, 1.786), (-.468, 1.786)], .050)
GATE_YZ = np.array(GATE_YZ)
SIDE_ONLY = .55


def side_cut(x, y, z, ol):
    return np.maximum(rounded(x, z, *ol), SIDE_ONLY - np.abs(y))


def panes(x, y, z):
    """The black surrounds of the six side windows, out to the paint."""
    return np.minimum(np.minimum(side_cut(x, y, z, QUARTER), side_cut(x, y, z, REAR_GLASS)), side_cut(x, y, z, FRONT_GLASS))


def screen_edge(x, y, z):
    return np.maximum(rounded(y, z, SCREEN_YZ, _sr), .10 - x)


def screen_cut(x, y, z):
    return np.maximum(screen_edge(x, y, z) + .024, 1.372 - z)


def backlight_edge(x, y, z):
    return np.maximum(rounded(y, z, GATE_YZ, _gr), x + 1.60)


def backlight_cut(x, y, z):
    return backlight_edge(x, y, z) + .030


def side_windows(x, y, z):
    return panes(x, y, z) + .015


def windows(x, y, z):
    return np.minimum(side_windows(x, y, z), np.minimum(screen_cut(x, y, z), backlight_cut(x, y, z)))


# --- The nose's openings. ---
LAMP_AT, LAMP_R = (.635, .907), .108
GRILLE = outline([(-.432, 1.009), (.432, 1.009), (.436, .783), (-.436, .783)], .038)
SLOT = outline([(-.420, .735), (.420, .735), (.445, .715), (-.445, .715)], .004)          # the dark slot over the bumper


def grille_sd(y, z):
    return rounded(y, z, *GRILLE)


def slot_sd(y, z):
    return rounded(y, z, *SLOT)


def lamp_sd(y, z):
    return np.hypot(np.abs(y) - LAMP_AT[0], z - LAMP_AT[1]) - LAMP_R


# --- Doors and lids. ---
FRONT_DOOR = (np.array([(-.262, .620), (-.250, .560), (-.215, .537), (.640, .535), (.690, .552), (.716, .600), (.728, .720), (.732, .950), (.732, 1.120), (.700, 1.240), (.652, 1.352), (.520, 1.585), (.425, 1.745), (.392, 1.782), (.350, 1.798), (-.195, 1.799), (-.224, 1.788), (-.236, 1.762), (-.243, 1.600), (-.262, 1.300), (-.275, 1.150), (-.273, .800)]), 0.)
REAR_DOOR = (np.array([(-.268, .620), (-.275, .565), (-.310, .540), (-.830, .540), (-.880, .555), (-.915, .600), (-.985, .735), (-1.040, .838), (-1.100, .915), (-1.128, .985), (-1.140, 1.120), (-1.126, 1.250), (-1.082, 1.750), (-1.068, 1.788), (-1.040, 1.802), (-.345, 1.803), (-.310, 1.797), (-.290, 1.788), (-.246, 1.780), (-.243, 1.600), (-.262, 1.300), (-.275, 1.150), (-.273, .800)]), 0.)
DOORS = {"Door FL": (FRONT_DOOR, 1), "Door FR": (FRONT_DOOR, -1),
         "Door RL": (REAR_DOOR, 1), "Door RR": (REAR_DOOR, -1)}


def door_region(x, y, z, ol, sign):
    f = np.maximum(rounded(x, z, *ol), half_width(x, z) - .100 - sign * y)
    if np.max(x) > .2:
        f = np.maximum(f, .012 - screen_edge(x, y, z))
    return f


_BONNET = [(2.260, 0.), (2.260, .4735), (2.13, .4735), (2.05, .478)] + SHUT[::-1][1:] + [(.862, .800), (.876, .60), (.898, .30), (.905, 0.)]
_BONNET[-6:-4] = [(.884, .8185)]
_BONNET = np.array(_BONNET + [(a, -b) for a, b in _BONNET[::-1][1:-1]])
BONNET_LOW = 1.079


def bonnet_region(x, y, z):
    f = np.maximum(sd_poly(x, y, _BONNET), np.where(x > 2.0, BONNET_LOW - .10 * np.clip(2.13 - x, 0, .2) * 4 - z, 1.03 - z))
    return np.maximum(f, -lower_outer(x, y, z) - .034)


GATE_Y = curve([.60, .70, 1.17, 1.30, 1.88], [.562, .561, .556, .552, .535])
GATE_LOW, GATE_TOP = .701, 1.876


def tailgate_region(x, y, z):
    # Hinged on the car's left; its free edge is tapered, so that it can swing out.
    deep = np.maximum(x + 2.21, 0)
    f = np.maximum(np.abs(y) - GATE_Y(z) + np.where(y < 0, .60 * deep * deep, 0), np.maximum(GATE_LOW - z, z - GATE_TOP))
    return np.maximum(f, x + 1.930 + .15 * np.maximum(z - 1.2, 0) * -1)


# The line the two doors of a side share.
_B = [(-.268, .56), (-.270, .80), (-.273, 1.150), (-.262, 1.300), (-.243, 1.600), (-.240, 1.780)]
SUNROOF = (.185, -.335, .405)          # front, rear, half width of the glass panel, one photograph from above


def sunroof_outline(r=.05):
    """The panel's edge seen from above, evenly round its soft corners."""
    a, b, w = SUNROOF
    c, h, q = (a + b) / 2, (a - b) / 2, []
    for sx, sy, t0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
        t = np.radians(np.linspace(t0, t0 + 90, 9))
        q += list(zip(sx * (h - r) + r * np.cos(t), sy * (w - r) + r * np.sin(t)))
    q = np.array(q + q[:1])
    p = [q[:1]]
    for u, v in zip(q[:-1], q[1:]):
        k = max(1, int(np.ceil(np.linalg.norm(v - u) / .03)))
        p.append(u + (v - u) * np.arange(1, k + 1)[:, None] / k)
    p = np.concatenate(p)[:-1]
    return np.stack([p[:, 0] + c, p[:, 1]], 1), np.array([c, 0.])


LIDS = {'Bonnet': bonnet_region, 'Tailgate': tailgate_region}
LID_GAP = .0030
SPARE = (-2.330, .158, 1.172)
HANDLES = ((-.105, 1.000), (-.988, 1.000))
HANDLE_GATE = (-.433, 1.013)
FLAP = outline([(-1.615, 1.222), (-1.347, 1.222), (-1.347, 1.072), (-1.615, 1.072)], .034)
TAIL = outline([(.566, .815), (.900, .815), (.900, .733), (.566, .733)], .008)
TAIL_FRONT = -2.085                   # where the tail lamp ends, round the corner


def tail_sd(x, y, z):
    return np.maximum(rounded(np.abs(y), z, *TAIL), x - TAIL_FRONT)


def lower_outer(x, y, z):
    """The complete painted skin, without recesses."""
    f = np.minimum(cabin_sd(x, y, z), nose_sd(x, y, z))
    f = np.minimum(f, cowl_sd(x, y, z))
    f = np.minimum(f, hood_sd(x, y, z))
    f = smax(f, floor_z(x) - z, .02)
    f = smin(f, flare_sd(x, y, z), .010)
    return smax(f, wheelhouse(x, y, z), .008)


def outer(x, y, z):
    return lower_outer(x, y, z)


def recess(f, region, depth, k=.004):
    return smax(f, -np.maximum(region, -(f + depth)), k)


def groove(d, depth, width):
    return depth * np.exp(-(d / width) ** 2)


def solid(x, y, z):
    ay = np.abs(y)
    f = lower_outer(x, y, z)
    front, rear = 1.70 - x, x + 1.90
    if np.max(x) > 1.6:
        f = recess(f, np.maximum(grille_sd(y, z), front), .085, .006)
        f = recess(f, np.maximum(slot_sd(y, z), front), .050, .003)
        # Each lamp looks out of a shallow squarish dish.
        dish = np.maximum(rbox2(ay - .625, z - .905, .152, .150, .10), front)
        f = f + .022 * sstep(.030, -.055, dish) * (x > 1.9)
        f = recess(f, np.maximum(lamp_sd(y, z), front), .080, .005)
        # The grille panel's joint with the wings.
        f = f + np.where((x > 1.9) & (z < 1.078), groove(ay - (.4735 + .010 * sstep(1.0, .72, z)), .0040, .0035), 0)
    if np.min(x) < -1.7:
        f = recess(f, tail_sd(x, y, z), .012, .003)
        q = np.maximum(np.abs(y - HANDLE_GATE[0]) / .060, np.abs(z - HANDLE_GATE[1]) / .040)
        f = f + np.where(x < -1.8, .014 * sstep(1.0, .55, q), 0)
        f = recess(f, backlight_edge(x, y, z), .003, .003)
    for hx, hz in HANDLES:
        q = np.sqrt(((x - hx) / .056) ** 2 + ((z - hz) / .050) ** 2)
        f = f + np.where(ay > .5, .016 * sstep(1.0, .45, q), 0)
    f = recess(f, panes(x, y, z), .0060, .003)
    f = recess(f, side_cut(x, y, z, VENT), .008, .003)
    f = recess(f, np.maximum(screen_edge(x, y, z), 1.29 - z), .003, .003)
    if np.max(x) > .75:
        f = f + np.where((x > .78) & (x < 1.06) & (z > .80), groove(wing_joint(x, y, z), .0040, .0032), 0)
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
    if name == 'Bonnet':        # its hidden edge draws in towards the inside, so the rear corners swing clear of the wings
        return lambda x, y, z: smax(shell(x, y, z), LIDS[name](x, y, z) + LID_GAP + .5 * np.clip(-lower_outer(x, y, z) - .003, 0, .03) * (x < 1.3), .006)
    return lambda x, y, z: smax(shell(x, y, z), LIDS[name](x, y, z) + LID_GAP, .006)


def door(name):
    ol, sign = DOORS[name]
    return lambda x, y, z: smax(shell(x, y, z), door_region(x, y, z, ol, sign) + GAP, EDGE)


# --- Bumpers, seen from above and from the front. ---
FB_PLAN = np.array([(2.352, -.10)] + arc([(2.352, 0.), (2.349, .30), (2.332, .50), (2.293, .66), (2.232, .795), (2.150, .895), (2.050, .955), (1.930, .982), (1.820, .986)], .012) + [(1.820, .72), (2.080, .60), (2.110, -.10)])
FB_LOW = curve([0., .47, .50, .56, .75, 1.0], [.405, .405, .395, .362, .350, .372])
MOUTH = outline([(-.352, .606), (.352, .606), (.372, .478), (-.372, .478)], .008)
SIDE_MOUTH = outline([(.522, .612), (.905, .612), (.912, .575), (.905, .480), (.852, .431), (.588, .431), (.520, .497)], .010)
STAYS = (.402, .498)


def bumper_front_plain(x, y, z):
    """The front bumper before its openings are cut."""
    ay = np.abs(y)
    f = sd_poly(x + .32 * np.maximum(z - .640, 0) + .30 * np.maximum(.50 - z, 0), ay + .10 * np.maximum(.45 - z, 0), FB_PLAN)
    f = smax(f, z - .700 - .012 * sstep(.6, .9, ay), .030)
    f = smax(f, FB_LOW(ay) - z, .022)
    return smax(f, .012 - np.maximum(sd_poly(x, z, F_HOLE), .60 - ay), .01)


def bumper_front(x, y, z):
    ay = np.abs(y)
    f = bumper_front_plain(x, y, z)
    front = 1.95 - x
    f = recess(f, np.maximum(rounded(y, z, *MOUTH), front), .060, .008)
    f = recess(f, np.maximum(rounded(ay, z, *SIDE_MOUTH), front), .065, .008)
    stay = np.maximum(np.maximum(STAYS[0] - ay, ay - STAYS[1]), np.maximum(.470 - z, 2.05 - x))
    return recess(f, stay, .004, .002)


RB_PLAN = np.array([(-2.292, -.10)] + arc([(-2.292, 0.), (-2.290, .40), (-2.278, .60), (-2.250, .74), (-2.200, .845), (-2.120, .915), (-2.000, .950), (-1.860, .960)], .012) + [(-1.840, .72), (-2.060, .60), (-2.080, -.10)])
RB_LOW = curve([0., .64, .72, .80, 1.0], [.500, .500, .452, .446, .455])
REFLECTOR = outline([(.572, .640), (.772, .640), (.772, .616), (.572, .616)], .003)
SKID = outline([(-.655, .506), (.655, .506), (.735, .448), (-.735, .448)], .004)


def bumper_rear(x, y, z):
    ay = np.abs(y)
    f = sd_poly(x - .25 * np.maximum(z - .650, 0) - .25 * np.maximum(.53 - z, 0), ay + .08 * np.maximum(.52 - z, 0), RB_PLAN)
    f = smax(f, z - .694, .028)
    f = smax(f, RB_LOW(ay) - z, .020)
    f = smax(f, .012 - np.maximum(sd_poly(x, z, R_HOLE), .70 - ay), .01)
    stay = np.maximum(np.maximum(STAYS[0] - ay, ay - STAYS[1] + .012), np.maximum(.500 - z, x + 2.09))
    return recess(f, stay, .004, .002)


def bumpers(x, y, z):
    return np.minimum(bumper_front(x, y, z), bumper_rear(x, y, z))


def outline_points(ol, step=.012):
    """Even points right round an outline, following its rounded edge."""
    from skimage.measure import find_contours
    pts, r = np.array(ol[0]), ol[1]
    us, vs = (np.arange(pts[:, k].min() - r - .02, pts[:, k].max() + r + .02, .003) for k in (0, 1))
    U, V = np.meshgrid(us, vs, indexing='ij')
    c = max(find_contours(rounded(U, V, *ol), 0), key=len)
    p = np.stack([np.interp(c[:, 0], range(len(us)), us), np.interp(c[:, 1], range(len(vs)), vs)], 1)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    t = np.linspace(0, d[-1], int(d[-1] / step) + 1)[:-1]
    return [(float(np.interp(a, d, p[:, 0])), float(np.interp(a, d, p[:, 1]))) for a in t]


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
