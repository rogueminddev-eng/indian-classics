"""Signed-distance description of the Mahindra Thar (three-door, hard top, the Thar on sale from 2025).

Units are metres. +x points forward, +y to the car's left, +z up and the
ground is z = 0. The middle of the wheelbase sits at x = 0. Every function
accepts broadcastable NumPy arrays, so the same field drives marching cubes,
surface anchors for trim placement and the ground shadow.

Published figures: 3.995 m long, 1.870 m wide, 1.855 m tall, 2.450 m wheelbase on 255/65 R18 tyres.
Every outline here was measured on eight of the maker's pictures (front, side, rear, from above and three-quarter)
whose cameras were solved together from some thirty shared points, the wheelbase and the tyres.
"""
import numpy as np
from numba import njit
from scipy.interpolate import CubicSpline, PchipInterpolator

WHEELBASE = 2.450
AXLE_X = WHEELBASE / 2
AXLES = (AXLE_X, -AXLE_X)
AXLE_Z = (.383, .383)            # loaded radii, front and rear
TRACK_Y = (.790, .790)
WHEELHOUSE = (.470, .600)        # inner walls, front and rear: the front ones leave room to steer
SHELL = 0.02
GAP = 0.0030
EDGE = 0.0035
HALF_W = .935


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


# --- Tub and cabin. Width: a plan curve plus a section that leans in above the crease under the windows. ---
plan = smooth_steps([-2.0, -1.90, -1.2, -.3, .4, .9, 1.6, 1.8], [.799, .801, .813, .820, .819, .814, .810, .809], .05)
_sec = curve([.30, .45, .55, .80, .985, 1.0, 1.15, 1.17, 1.38, 1.65, 1.90], [-.035, -.024, -.012, -.003, .0, -.001, -.0345, -.0355, -.043, -.062, -.080])
crease_z = curve([-1.95, -.6, .4, .6], [1.133, 1.108, 1.092, 1.092])       # the sharp line under the windows
roof_z = smooth_steps([-1.95, -1.80, -1.6, -.94, -.44, 0., .15, .30], [1.815, 1.829, 1.839, 1.847, 1.843, 1.828, 1.819, 1.808], .06)
back_x = curve([.50, .69, .86, 1.10, 1.14, 1.27, 1.50, 1.75, 1.90], [-1.915, -1.915, -1.905, -1.888, -1.884, -1.842, -1.818, -1.790, -1.770])
SCREEN = ((.4190, 1.235), (.2090, 1.752))         # the windscreen frame's front face, side on
RIBS = (.0, .275, .535)


def half_width(x, z):
    """Half the body's width at the doors and quarters."""
    return plan(x) + _sec(z - crease_z(x) + 1.0)


def cabin_sd(x, y, z):
    ay = np.abs(y)
    side = (ay - half_width(x, z)) * .985
    top = z - roof_z(x) + .062 * ay * ay + .20 * np.maximum(ay - .55, 0) ** 2
    for r in RIBS:                                 # raised ribs along the roof, in a front and a rear length
        top = top - .0055 * sstep(.030, .020, np.abs(ay - r)) * np.maximum(sstep(-1.70, -1.67, x) * sstep(-.70, -.73, x), sstep(-.60, -.57, x) * sstep(.05, .02, x))
    back = back_x(z) + .035 * ay * ay - x
    front = -seg(SCREEN, x + .030 * ay * ay - .017, z)
    f = smax(side, top, .070)
    f = smax(f, back, .075)
    f = smax(f, front, .045)
    # The hard top sits a little inside the steel, behind a groove.
    return f + .0030 * hard_top(x, y, z, .004) + groove(hard_seam(x, y, z), .0045, .0040) * (z > 1.2)


def b_line(z):
    """The slanting front edge of the hard top's rear part."""
    return -.650 - (1.757 - z) * .268


HARD_Z = curve([-1.95, -.70], [1.262, 1.238])
DRIP = 1.758


def hard_seam(x, y, z):
    """Negative on the black hard top: the roof behind the screen frame, and all of the quarter part over the belt."""
    roof = np.maximum(DRIP - z, x - .140)
    rear = np.maximum(HARD_Z(x) - z, (x - b_line(z)) * .966)
    return np.minimum(roof, rear)


def hard_top(x, y, z, soft):
    return sstep(soft, -soft, hard_seam(x, y, z))


def groove(d, depth, width):
    return depth * np.exp(-(d / width) ** 2)


# --- Bonnet and cowl: a tapering box, raised in the middle. ---
_hw = smooth_steps([.30, .616, .9, 1.25, 1.45, 1.54, 1.62, 1.75], [.776, .776, .772, .751, .717, .690, .655, .600], .03)
hood_z = smooth_steps([.30, .45, .62, .96, 1.16, 1.30, 1.425, 1.52, 1.60, 1.66, 1.74], [1.258, 1.260, 1.260, 1.249, 1.235, 1.219, 1.196, 1.169, 1.138, 1.108, 1.06], .03)
_bulge = curve([.50, .78, 1.09, 1.315, 1.475, 1.60], [.625, .592, .521, .474, .430, .400])


def face_x(y, z):
    """The painted grille panel's front face."""
    return 1.697 - .11 * y * y + _rake(z)


_rake = smooth_steps([.60, .72, .90, 1.03, 1.09, 1.14, 1.2], [.018, .014, .006, -.010, -.028, -.055, -.09], .012)


def hood_sd(x, y, z):
    ay = np.abs(y)
    side = ay - _hw(x) + .06 * (z - 1.10)
    swell = .024 * sstep(.045, -.045, ay - _bulge(x)) * sstep(1.64, 1.50, x) * sstep(.55, .75, x)
    top = z - hood_z(x) + .020 * sstep(.55, .75, x) + .035 * ay * ay - swell
    f = smax(side, top * .97, .085)
    f = np.maximum(f, .30 - x)
    f = np.maximum(f, 1.02 - z)
    return smax(f, x - np.minimum(face_x(y, z) - .020, 1.655), .02)


_PANEL = [(0., 1.121), (.30, 1.121), (.485, 1.119), (.550, 1.107), (.592, 1.079), (.612, 1.035), (.616, .985), (.606, .913), (.585, .860), (.560, .800), (.540, .720), (0., .720)]


def panel_sd(x, y, z):
    ay = np.abs(y)
    f = sd_poly(ay, z, PANEL)
    f = smax(f, (x - face_x(y, z)) * .97, .022)
    return np.maximum(f, 1.50 - x)


# --- Wings: painted boxes between the bonnet and the black flares, ending in the lamp faces. ---
WING = [(.30, 1.094), (.60, 1.092), (.90, 1.083), (1.20, 1.070), (1.40, 1.058), (1.52, 1.045), (1.585, 1.022), (1.625, .980), (1.657, .925), (1.690, .848), (1.722, .728), (1.722, .62), (.30, .62)]


def wing_sd(x, y, z):
    ay = np.abs(y)
    side = sd_poly(x, z, WINGS)
    f = smax(side, ay - plan(x), .014)
    inner = np.maximum(f, x - 1.600)
    tip = smax(f, .640 - ay, .012)
    return np.minimum(inner, tip)


floor_z = curve([2.1, 1.75, 1.55, .80, .70, -1.60, -1.645, -1.95], [.725, .725, .640, .430, .430, .430, .672, .672])


# --- Wheel openings and the black flares over them, side on. ---
F_OUT = [(.606, .455), (.612, .500), (.628, .580), (.684, .727), (.762, .847), (.840, .932), (.905, .990), (.975, 1.022), (1.10, 1.032), (1.30, 1.031), (1.49, 1.026), (1.552, 1.014), (1.597, .982), (1.640, .925), (1.690, .848), (1.724, .726)]
F_IN = [(.752, .455), (.759, .486), (.780, .618), (.839, .751), (.892, .815), (.955, .857), (1.020, .881), (1.100, .891), (1.30, .893), (1.470, .891), (1.525, .880), (1.566, .848), (1.600, .785), (1.628, .726)]
F_MID = [(.690, .455), (.700, .540), (.740, .660), (.795, .775), (.860, .862), (.930, .916), (1.010, .947), (1.100, .955), (1.30, .956), (1.480, .952), (1.545, .930), (1.590, .880), (1.632, .800), (1.655, .726)]
R_OUT = [(-1.700, .690), (-1.640, .822), (-1.553, .926), (-1.455, 1.003), (-1.357, 1.049), (-1.209, 1.067), (-1.062, 1.050), (-.939, 1.004), (-.816, .911), (-.718, .780), (-.657, .636), (-.630, .455)]
R_IN = [(-1.625, .640), (-1.560, .735), (-1.495, .797), (-1.373, .883), (-1.250, .920), (-1.177, .924), (-1.055, .902), (-.957, .843), (-.860, .739), (-.799, .608), (-.760, .455)]
R_MID = [(-1.665, .660), (-1.610, .765), (-1.520, .862), (-1.395, .945), (-1.280, .980), (-1.190, .987), (-1.060, .968), (-.945, .915), (-.838, .820), (-.755, .690), (-.692, .455)]


def _loop(out, inn):
    return np.array(arc(out, .012) + arc(inn[::-1], .012))


def _open(inn, grow):
    """The opening in the body behind a flare, `grow` larger than the flare's inner edge and open below."""
    p = arc(inn, .012)
    return np.array([(p[0][0], .20)] + p + [(p[-1][0], .20)])


PANEL = np.array(arc(_PANEL[1:9], .012) + _PANEL[9:] + [_PANEL[0]])
PANEL = np.r_[[(-.05, 1.121)], PANEL[:-2], [(-.05, .720)]]
WINGS = np.array(arc(WING[:5], .05)[:-1] + arc(WING[4:11], .010) + WING[11:])
F_LOOP, R_LOOP = _loop(F_OUT, F_IN), _loop(R_OUT, R_IN)
F_HOLE = np.array([(.752, .20)] + arc(F_IN, .012) + [(1.80, .726), (1.80, .20)])
R_HOLE = np.array([(-1.640, .20)] + arc(R_IN, .012) + [(-.760, .20)])


def wheelhouse(x, y, z):
    """Positive inside the wheel openings."""
    ay = np.abs(y)
    a = smin(.012 - sd_poly(x, z, F_HOLE), ay - WHEELHOUSE[0], .03)
    b = smin(.012 - sd_poly(x, z, R_HOLE), ay - WHEELHOUSE[1], .03)
    return np.maximum(a, b)


def flare_sd(x, y, z):
    """Black plastic: an upper step level with the painted wing, and a wider lip round the opening."""
    ay = np.abs(y)
    front = x > 0
    drop = .42 * np.maximum(ay - .825, 0) + 2.2 * np.maximum(ay - .872, 0) ** 1.5       # the top falls away outwards
    d = np.where(front, sd_poly(x, z + drop, F_LOOP), sd_poly(x, z + drop, R_LOOP))
    lip = np.where(front, _side(x, z, F_MID_L), _side(x, z, R_MID_L))                  # positive outside the lip's edge
    pull = np.where(x > 1.50, .155 * (np.clip(x - 1.50, 0, .30) / .225) ** 2.2, 0) + np.where(x < -1.60, .6 * np.clip(-1.60 - x, 0, .2) ** 1.5, 0)
    wide = .899 + .036 * sstep(.007, -.007, lip) - pull
    f = smax(d, ay - wide, .012)
    # A straight joint across the front end, where the lower piece with the lamps begins.
    f = f + np.where(x > 1.45, .003 * np.exp(-((z - .847) / .0035) ** 2), 0)
    return np.maximum(f, .775 - ay)


def _side(x, z, loop):
    return sd_poly(x, z, loop)


F_MID_L = np.array([(.69, .20)] + arc(F_MID, .012) + [(1.655, .20)])
R_MID_L = np.array([(-1.665, .20)] + arc(R_MID, .012) + [(-.692, .20)])

# The black lower piece of each front wing: it carries a row of teeth and the twin fog lamps.
CHIN = np.array([(.640, .849), (.822, .849), (.836, .726), (.636, .726)])


def chin_sd(x, y, z):
    ay = np.abs(y)
    f = np.maximum(sd_poly(ay, z, CHIN), smax(sd_poly(x, z, WINGS), 1.60 - x, .004) - .0025)
    pocket = np.maximum(np.maximum(np.abs(ay - .730) - .0755, np.abs(z - .789) - .0268), 1.655 - x)
    f = smax(f, -pocket, .003)
    for k in range(8):
        c = .6685 + .0176 * k
        f = smax(f, -np.maximum(np.maximum(np.abs(ay - c) - .0066, np.abs(z - .8365) - .0088), 1.672 - x), .002)
    return f


# --- Screen, hatch and side glass. ---
SCREEN_YZ = np.array([(-0.753, 1.33), (-0.7535, 1.36), (-0.742, 1.55), (-0.729, 1.7), (-0.718, 1.728), (-0.69, 1.74), (0, 1.747), (0.69, 1.74), (0.718, 1.728), (0.729, 1.7), (0.742, 1.55), (0.7535, 1.36), (0.753, 1.33), (0.74, 1.302), (0.713, 1.289), (0, 1.285), (-0.713, 1.289), (-0.74, 1.302)])
HATCH_YZ, _hr = outline([(-.555, 1.283), (.555, 1.283), (.549, 1.722), (-.549, 1.722)], .045)
HATCH_YZ = np.array(HATCH_YZ)
_WR = outline([(-.548, 1.712), (.132, 1.712), (.156, 1.670), (.301, 1.243), (-.556, 1.243)], .012)
_WG = outline([(-.500, 1.682), (.122, 1.682), (.140, 1.650), (.277, 1.272), (-.503, 1.272)], .012)
_QR = outline([(-1.634, 1.323), (-1.606, 1.722), (-.735, 1.722), (-.861, 1.323)], .040)
_QG = outline([(-1.608, 1.345), (-1.582, 1.700), (-.768, 1.700), (-.882, 1.345)], .030)
SIDE_ONLY = .40


def side_cut(x, y, z, ol):
    return np.maximum(rounded(x, z, *ol), SIDE_ONLY - np.abs(y))


def door_band(x, y, z):
    return side_cut(x, y, z, _WR)


def quarter_band(x, y, z):
    return side_cut(x, y, z, _QR)


def screen_edge(x, y, z):
    return np.maximum(sd_poly(y, z, SCREEN_YZ), .10 - x)


def screen_cut(x, y, z):
    return smax(screen_edge(x, y, z) + .026, 1.312 - z, .02)


def backlight_edge(x, y, z):
    return np.maximum(rounded(y, z, HATCH_YZ, _hr), x + 1.60)


def backlight_cut(x, y, z):
    return backlight_edge(x, y, z) + .050


def windows(x, y, z):
    w = np.minimum(side_cut(x, y, z, _WG), side_cut(x, y, z, _QG))
    return np.minimum(w, np.minimum(screen_cut(x, y, z), backlight_cut(x, y, z)))


def side_windows(x, y, z):
    return side_cut(x, y, z, _WG)


# --- The nose. ---
LAMP_AT, LAMP_R = (.4845, .976), .1045
GRILLE = outline([(-.359, 1.051), (.359, 1.051), (.359, .818), (.307, .754), (-.307, .754), (-.359, .818)], .018)
SLOTS = [outline(p, .012) for p in ([(-.057, 1.032), (.057, 1.032), (.0565, .769), (-.0565, .769)], [(.0885, 1.032), (.1995, 1.032), (.1985, .769), (.0875, .769)],
                                    [(.2275, 1.032), (.3395, 1.032), (.3395, .809), (.3110, .770), (.2270, .770)])]
SLITS = outline([(.178, 1.098), (.336, 1.0965), (.322, 1.0815), (.195, 1.0815)], .004)


def slots_sd(y, z):
    f = None
    for s in SLOTS:
        d = rounded(np.abs(y), z, *s)
        f = d if f is None else np.minimum(f, d)
    return f


def lamp_sd(y, z):
    return np.hypot(np.abs(y) - LAMP_AT[0], z - LAMP_AT[1]) - LAMP_R


def slits_sd(y, z):
    return rounded(np.abs(y), z, *SLITS)


# --- Doors and lids. ---
DOOR = outline([(.379, .517), (.383, 1.084), (.348, 1.200), (.293, 1.393), (.256, 1.485), (.170, 1.750), (-.592, 1.750), (-.606, 1.083), (-.609, .528)], .0)
_d = [(.300, .5185)] + arc([(.300, .5185), (.352, .530), (.374, .556), (.380, .605)], .008) + [(.383, 1.084), (.345, 1.207), (.293, 1.393), (.256, 1.490), (.170, 1.750), (-.592, 1.752), (-.603, 1.300), (-.606, 1.083), (-.609, .640)] + arc([(-.609, .640), (-.600, .575), (-.570, .538), (-.510, .528)], .008)
DOOR = (np.array(_d[1:]), 0.)
DOORS = {"Door FL": (DOOR, 1), "Door FR": (DOOR, -1)}


def door_region(x, y, z, ol, sign):
    return np.maximum(rounded(x, z, *ol), half_width(x, z) - .105 - sign * y)


BONNET_LOW = 1.090
HOOD_FRONT = curve([0, .30, .50, .60, .70], [1.632, 1.624, 1.610, 1.594, 1.565])


def bonnet_region(x, y, z):
    f = np.maximum(.612 - x, np.maximum(BONNET_LOW - z, x - HOOD_FRONT(np.abs(y)) + .5 * np.maximum(1.14 - z, 0)))
    return np.maximum(f, -hood_sd(x, y, z) - .040)


GATE_Y = curve([.5, .68, 1.28, 1.74], [.559, .559, .555, .549])
GATE_LOW, GATE_TOP = .676, 1.279


def tailgate_region(x, y, z):
    # Its free edge is tapered, so that it can swing out about the hinges on the other side.
    deep = np.maximum(x + 1.945, 0)
    f = np.maximum(np.abs(y) - GATE_Y(z) + np.where(y > 0, .55 * deep * deep, 0), np.maximum(GATE_LOW - z, z - GATE_TOP))
    return np.maximum(f, x + 1.700 + .172 * sstep(.760, .725, z))          # the load floor stays with the body


LIDS = {'Bonnet': bonnet_region, 'Tailgate': tailgate_region}
LID_GAP = .0030
SPARE = (-1.965, -.014, 1.102)
HANDLE = (-.415, 1.004)
HANDLE_GATE = (.434, .985)
TAIL = outline([(.596, .866), (.780, .866), (.780, 1.106), (.596, 1.106)], .016)


def tail_sd(y, z):
    return rounded(np.abs(y), z, *TAIL)


def lower_outer(x, y, z):
    """The complete painted skin, without recesses."""
    ay = np.abs(y)
    tub = np.maximum(cabin_sd(x, y, z), floor_z(x) - z)
    # Ahead of the screen and below the bonnet line the tub runs on into the wings.
    f = np.minimum(tub, np.maximum(wing_sd(x, y, z), floor_z(x) - z))
    f = np.minimum(f, hood_sd(x, y, z))
    f = np.minimum(f, panel_sd(x, y, z))
    return smax(f, wheelhouse(x, y, z), .008)


def outer(x, y, z):
    return lower_outer(x, y, z)


def recess(f, region, depth, k=.004):
    return smax(f, -np.maximum(region, -(f + depth)), k)


def solid(x, y, z):
    ay = np.abs(y)
    f = lower_outer(x, y, z)
    front, rear = 1.45 - x, x + 1.45
    if np.max(x) > 1.4:
        f = f + .0045 * sstep(.0025, -.0025, np.maximum(rounded(y, z, *GRILLE), front))
        f = recess(f, np.maximum(slots_sd(y, z), front), .075, .006)
        f = recess(f, np.maximum(lamp_sd(y, z), front), .070, .006)
        f = f + np.where(x > 1.45, groove(np.hypot(ay - LAMP_AT[0], z - LAMP_AT[1]) - .132, .0030, .004) * sstep(1.09, 1.07, z), 0)
        f = recess(f, np.maximum(np.maximum(np.abs(ay - .730) - .0765, np.abs(z - .789) - .0278), front), .050, .002)      # room for the fog lamps
        f = recess(f, np.maximum(slits_sd(y, z), front), .012, .002)
        f = recess(f, np.maximum(np.maximum(np.abs(ay - .7345) - .0670, np.abs(z - .925) - .0345), front), .011, .003)      # position lamp's tray
    if np.min(x) < -1.4:
        f = recess(f, np.maximum(np.hypot(y - SPARE[1], z - SPARE[2]) - .425, rear), .050, .03)      # dish behind the spare wheel
        f = f + .0035 * sstep(.010, -.010, z - 1.139) * sstep(.862, .872, z) * (x < -1.6) * sstep(.70, .66, ay) * 0
        f = f + np.where(x < -1.70, groove(z - crease_z(-1.9) - .012, .0050, .007) + groove(z - .838, .0025, .006), 0) * sstep(.79, .74, ay)
        f = recess(f, np.maximum(tail_sd(y, z), rear), .012, .003)
        q = np.maximum(np.abs(y - HANDLE_GATE[0]) / .058, np.abs(z - .969) / .046)
        f = f + np.where(x < -1.6, .016 * sstep(1.0, .75, q), 0)
        f = recess(f, backlight_edge(x, y, z), .0075, .003)
    q = np.sqrt(((x - HANDLE[0] + .003) / .082) ** 2 + ((z - HANDLE[1] + .012) / .040) ** 2)
    f = f + np.where(ay > .5, .016 * sstep(1.0, .45, q), 0)
    f = recess(f, door_band(x, y, z), .008, .003)
    f = recess(f, quarter_band(x, y, z), .0045, .003)
    f = recess(f, np.maximum(screen_edge(x, y, z), 1.27 - z), .003, .003)
    # Joints: cowl to bonnet sides, and the wing seam below the bonnet.
    f = f + np.where((x > .47) & (x < .75) & (z > 1.03), 0, 0)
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


# --- Bumpers, seen from above and from the front. ---
_FB = [(1.900, 0.), (1.898, .33), (1.886, .58), (1.858, .725), (1.803, .818), (1.752, .870), (1.710, .905), (1.665, .920)]
_fb = arc(_FB, .012)
FB_PLAN = np.array([(1.900, -.10)] + _fb + [(1.665, .80), (1.710, .60), (1.735, -.10)])
SILVER = outline([(-.050, .668), (.528, .668), (.545, .694), (.846, .694), (.866, .672), (.846, .540), (.812, .507), (.508, .502), (-.050, .498)], .010)
FB_LOW = curve([0., .30, .36, .52, .60, .93, 1.], [.476, .474, .446, .446, .470, .472, .478])


def bumper_front(x, y, z):
    ay = np.abs(y)
    f = sd_poly(x + .30 * np.maximum(z - .672, 0) + .35 * np.maximum(.52 - z, 0), ay + .14 * np.maximum(.61 - z, 0), FB_PLAN)
    top = .717 - .020 * sstep(.530, .515, ay) * sstep(1.80, 1.83, x)
    f = smax(f, z - top, .022)
    f = smax(f, np.maximum(FB_LOW(ay) - .5 * np.clip(1.84 - x, 0, .06), .448) - z, .022)
    s = rounded(ay, z, *SILVER)
    f = f - .006 * sstep(.004, -.004, s) * (x > 1.7) + np.where(x > 1.7, groove(s, .003, .003), 0)
    return f


_RB = arc([(-1.946, .560), (-1.940, .690), (-1.917, .785), (-1.872, .848), (-1.821, .902), (-1.757, .927), (-1.612, .934)], .012)
RB_PLAN = np.array([(-1.944, -.10), (-1.946, .30)] + _RB + [(-1.612, .770), (-1.760, .600), (-1.840, .52), (-1.840, -.10)])
RB_SIDE = np.array([(-1.985, .766), (-1.985, .530), (-1.930, .500), (-1.880, .458), (-1.800, .444), (-1.640, .430), (-1.618, .560), (-1.622, .640), (-1.676, .728), (-1.688, .770)])
TRAY = outline([(-.298, .640), (.298, .640), (.316, .628), (.372, .552), (.372, .480), (-.372, .480), (-.372, .552), (-.316, .628)], .008)
CORNER = outline([(.600, .734), (.700, .738), (.800, .742), (.800, .620), (.758, .574), (.600, .572)], .012)
REFLECTOR = outline([(.734, .735), (.786, .735), (.783, .612), (.766, .590), (.738, .586)], .003)


def bumper_rear(x, y, z):
    ay = np.abs(y)
    corner = np.maximum(smax(sd_poly(x, ay, RB_PLAN), sd_poly(x, z, RB_SIDE), .020), .5625 - ay)
    s = rounded(ay, z, *CORNER)
    corner = corner + .006 * sstep(.003, -.003, s) * (x < -1.75)
    mid = np.maximum(np.maximum(sd_poly(x, ay, RB_PLAN), ay - .5600), np.maximum(z - .668 + .013 * sstep(.330, .315, ay), .549 - z))
    mid = smax(mid, -np.maximum(rounded(ay, z, *TRAY), x + 1.900), .004)
    tray = np.maximum(np.maximum(np.abs(x + 1.905) - .009, ay - .372), np.maximum(z - .640, .492 - z))
    return np.minimum(np.minimum(corner, mid), tray)


def seam_front(x, z):
    return np.full(np.broadcast(x, z).shape, 1.)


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
