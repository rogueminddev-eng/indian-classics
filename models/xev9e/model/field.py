"""Signed-distance description of the Mahindra XEV 9e (2025, 20-inch wheels).

Units are metres. +x points forward, +y to the car's left, +z up and the
ground is z = 0. The middle of the wheelbase sits at x = 0. Every function
accepts broadcastable NumPy arrays, so the same field drives marching cubes,
surface anchors for trim placement and the ground shadow.

Published figures: 4.789 m long, 1.907 m wide, 1.694 m tall, 2.775 m wheelbase. No turntable pictures of
this car exist. The cameras of six of the maker's studio pictures were solved together from some forty marks;
the skin (skin.py) is drawn through smoothed guide curves: the belt, the folds and the middle line, each seen in
two or more of them. Lamps, doors, glass and trim were traced on the pictures, in pixels, and are carried on to the
skin through the solved cameras.
"""
from pathlib import Path

import numpy as np
from numba import njit
from scipy.interpolate import CubicSpline, PchipInterpolator

from skin import half_width, skin

WHEELBASE = 2.775
AXLE_X = WHEELBASE / 2
AXLES = (AXLE_X, -AXLE_X)
AXLE_Z = (.368, .368)            # loaded radii, front and rear
TRACK_Y = (.812, .812)
WHEELHOUSE = (.480, .600)        # inner walls, front and rear: the front ones leave room to steer
SHELL = 0.02
GAP = 0.0021
EDGE = 0.0030
HALF_W = 0.9535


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


# --- The pictures' cameras: rows (right, down, forward), eye, focal length and middle of the picture in pixels, and the
# side of the car in view (1 left, -1 right). S: square to the left side; L: front left; B: rear right from above;
# R: from behind; D: right side; Q: front right.
_CAM = {
    'S': (*([[-0.997103, -0.075897, -0.004977], [0.006081, -0.014327, -0.999879], [0.075816, -0.997013, 0.014747]], [-2.287, 28.6141, 0.452], 12171.7, (1242.5, 2147.5)), 1),
    'L': (*([[-0.680967, 0.732314, 0.000223], [0.032961, 0.030954, -0.998977], [-0.731572, -0.680263, -0.045217]], [5.5285, 4.8797, 1.1139], 3916.0, (5021.3, 1896.1)), 1),
    'B': (*([[0.663571, -0.74808, 0.007134], [-0.345337, -0.314757, -0.884121], [0.663639, 0.584213, -0.467203]], [-9.0673, -7.6864, 6.7885], 5626.2, (1278.7, 1730.6)), -1),
    'R': (*([[0.007303, -0.999955, -0.006016], [-0.08155, 0.005401, -0.996655], [0.996643, 0.007769, -0.081507]], [-10.1679, -0.058, 1.7556], 11629.0, (6799.9, 1713.7)), 1),
    'D': (*([[0.998636, 0.052107, 0.003205], [0.004479, -0.024358, -0.999693], [-0.052013, 0.998344, -0.024558]], [1.0655, -25.7797, 1.5147], 7337.0, (848.2, 908.5)), -1),
    'Q': (*([[0.820485, 0.571489, 0.014311], [0.008741, 0.012489, -0.999884], [-0.571602, 0.820515, 0.005251]], [4.2774, -5.833, 0.8069], 1373.0, (516.6, 657.4)), -1)}


def shot(view, x, y, z):
    """Where a point shows in a photograph, and the metres one pixel covers there. Either side counts as the one in view."""
    R, e, f, m, s = _CAM[view]
    x, y, z = x - e[0], s * np.abs(y) - e[1], z - e[2]
    c = [r[0] * x + r[1] * y + r[2] * z for r in R]
    k = np.maximum(c[2], .5) / f
    return m[0] + c[0] / k, m[1] + c[1] / k, k


def shot_sd(view, x, y, z, pts, r):
    u, v, k = shot(view, x, y, z)
    return rounded(u, v, *outline(pts, r)) * k


def at(x0, y0, k, *pts):
    """Marks read off an enlargement: its corner in the photograph, its scale, and the marks."""
    return [(x0 + a / k, y0 + b / k) for a, b in pts]


_l = lambda *p: at(3900, 1740, 2.6, *p)
_l2 = lambda *p: at(4300, 1860, 5., *p)
_b = lambda *p: at(3930, 1460, 1.6, *p)
_r = lambda *p: at(5440, 1320, 1.6612, *p)
_r2 = lambda *p: at(5500, 1360, 3., *p)
_rt = lambda *p: at(5880, 820, 1.9, *p)
_rb = lambda *p: at(5440, 2400, 1.7, *p)
_s = lambda *p: at(200, 1980, 2., *p)
_t = lambda *p: at(1200, 1750, 2., *p)
_q = lambda *p: at(380, 1180, 1.5, *p)


def lift(view, pixels, depth=0., fn=None):
    """Points of a photograph carried back on to the skin, `depth` below it, given on the left side."""
    p = np.array(pixels, float)
    fn = fn or skin
    R, e, f, m, _ = _CAM[view]
    d = np.c_[(p - m) / f, np.ones(len(p))] @ np.array(R)
    d /= np.linalg.norm(d, axis=1)[:, None]
    e = np.array(e)
    t = -(d @ e) - 2.9
    for _ in range(420):
        q = e + d * t[:, None]
        t = t + np.clip((fn(q[:, 0], q[:, 1], q[:, 2]) + depth) * .7, -.02, .03)
    q = e + d * t[:, None]
    q[:, 1] = np.abs(q[:, 1])
    return q


@njit(nogil=True, cache=True)
def _sd_poly(px, pz, q, out):
    n = len(q)
    for m in range(px.size):
        x, z = px[m], pz[m]
        d, s, j = 1e30, 1., n - 1
        for i in range(n):
            ex, ez = q[j, 0] - q[i, 0], q[j, 1] - q[i, 1]
            wx, wz = x - q[i, 0], z - q[i, 1]
            t = min(1., max(0., (wx * ex + wz * ez) / (ex * ex + ez * ez)))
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


def bend(a, c, b, r, n=9):
    """A corner at c, between the lines to a and to b, turned into an arc of radius r."""
    a, c, b = (np.array(q, float) for q in (a, c, b))
    u, v = (a - c) / np.hypot(*(a - c)), (b - c) / np.hypot(*(b - c))
    half = np.arccos(np.clip(u @ v, -1, 1)) / 2
    mid = c + (u + v) / np.hypot(*(u + v)) * r / np.sin(half)
    p, q = c + u * r / np.tan(half) - mid, c + v * r / np.tan(half) - mid
    t = np.linspace(0, 1, n)[:, None]
    w = p * (1 - t) + q * t
    return [tuple(k) for k in mid + w / np.hypot(*w.T)[:, None] * r]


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


def side_px(pts, view='S'):
    """A side outline in (x, z) from pixels of a photograph."""
    return [(float(a), float(b)) for a, b in lift(view, pts)[:, [0, 2]]]


def yz_px(pts, view='L'):
    """A front or rear outline in (y, z); points on the middle line are pushed across it."""
    return [(-.05 if a < .025 else float(a), float(b)) for a, b in lift(view, pts)[:, [1, 2]]]


# Wheel arches: centre x, radius, centre z of the openings. Their mouldings are traced on the side picture.
ARCHES = ((1.3875, .455, .376), (-1.3875, .466, .378))
floor_z = curve([2.40, 2.300, 2.288, 2.193, 2.085, 1.962, 1.2, .966, -.071, -.977, -1.822, -1.844, -2.008, -2.418, -2.512, -2.60], [.43, .403, .344, .296, .278, .269, .240, .234, .240, .240, .245, .307, .342, .498, .544, .56])
MOULD_F = _s((285, 590), (300, 520), (318, 440), (345, 390), (430, 310), (480, 275), (530, 262), (700, 248), (880, 245), (910, 250), (940, 275), (1050, 370), (1085, 405), (1105, 450), (1125, 520), (1140, 570), (1150, 690), (1150, 900), (285, 900))
MOULD_R = _t((690, 1000), (705, 920), (725, 850), (750, 805), (800, 745), (880, 680), (920, 665), (1100, 652), (1240, 647), (1340, 650), (1380, 670), (1440, 715), (1500, 770), (1540, 840), (1570, 910), (1610, 1000), (1610, 1300), (690, 1300))
SILL = _s((1080, 700), (1130, 692), (1340, 600), (1400, 585), (2020, 540)) + _t((340, 977), (530, 972), (565, 981), (715, 1057), (790, 1052), (790, 1400), (0, 1400)) + _s((1080, 960))
BAND = _s((1130, 692), (1340, 600), (1400, 585), (2020, 540)) + _t((340, 977), (530, 972), (565, 981), (715, 1057), (0, 1100)) + _s((1500, 672))
REAR_LOW = _t((1560, 925), (1690, 832), (1800, 822), (1850, 820), (1870, 843), (2060, 846), (2500, 846), (2500, 1400), (1500, 1400), (1500, 980))
FRONT_LOW = _l((-200, 925), (30, 940), (250, 980), (560, 1030), (850, 1060), (1190, 1080), (1265, 1070), (1500, 1020), (1800, 955), (1845, 908), (1886, 905), (1908, 1062), (1965, 1112)) + at(4640, 1640, 2., (130, 1050), (138, 1025), (400, 1000), (400, 1500), (-1600, 1500))
INNER = ((1.3875, .512, .378), (-1.3875, .545, .378))      # the gloss part of each moulding lies outside this circle


def cladding_sd(x, y, z):
    """The black plastic round the arches, along the sills and under both ends."""
    f = np.minimum(shot_sd('S', x, y, z, MOULD_F, 1.), shot_sd('S', x, y, z, MOULD_R, 1.))
    f = np.minimum(f, shot_sd('S', x, y, z, SILL, 1.))
    f = np.where(np.abs(y) > .60, f, .5)
    if np.min(x) < -1.4:
        f = np.minimum(f, np.where(x < -1.5, shot_sd('S', x, y, z, REAR_LOW, 1.), .5))
    if np.max(x) > 1.4:
        f = np.minimum(f, np.where(x > 1.5, shot_sd('L', x, y, z, FRONT_LOW, 1.), .5))
    return f


def lower_outer(x, y, z):
    """The complete skin, without lamp, grille or plate recesses."""
    ay = np.abs(y)
    f = skin(x, y, z)
    c = cladding_sd(x, y, z)
    f = f - .0035 * sstep(-.0005, -.0050, c)           # the cladding stands proud of the paint; its colour starts just before the step
    f = smax(f, floor_z(x) - z, .03)
    for (ax, ar, az), wall in zip(ARCHES, WHEELHOUSE):
        arch = ar - np.sqrt((x - ax) ** 2 + (z - az) ** 2)
        arch = smin(arch, ay - wall, .02)
        f = smax(f, arch, .010)
    return f


def wheelhouse(x, y, z):
    c = -np.inf
    for (ax, ar, az), wall in zip(ARCHES, WHEELHOUSE):
        arch = ar - np.sqrt((x - ax) ** 2 + (z - az) ** 2)
        c = np.maximum(c, smin(arch, np.abs(y) - wall, .02))
    return c


def to_skin(x, y, z, e=.002):
    """The nearest point on the skin, so that an outline cuts square through it instead of along the camera's line of sight."""
    f = lower_outer(x, y, z)
    g = [(lower_outer(x + a, y + b, z + c) - f) / e for a, b, c in ((e, 0, 0), (0, e, 0), (0, 0, e))]
    k = np.clip(f, -.05, .05) / np.maximum(g[0] ** 2 + g[1] ** 2 + g[2] ** 2, .25)
    return x - g[0] * k, y - g[1] * k, z - g[2] * k


# --- Front, traced on picture L: the light bar across the nose, the upright daytime lamps and the lamp triangles. ---
_m = lambda *p: at(4640, 1640, 2., *p)
MIDBAR = _l((-300, 175), (60, 190), (150, 203), (260, 222), (450, 235), (700, 242), (1000, 242), (1170, 240), (1112, 292), (1000, 293), (700, 293), (400, 283), (140, 256), (40, 245), (-300, 225))
SIDEBAR = _l((1180, 240), (1400, 226), (1700, 201), (1900, 178), (2028, 165)) + _m((60, 332), (170, 322), (105, 350), (8, 455), (0, 500), (8, 640), (18, 800), (36, 1040), (30, 1048)) \
    + _l((1960, 1085), (1922, 1060), (1890, 900), (1860, 700), (1830, 500), (1800, 350), (1785, 297), (1860, 232), (1700, 240), (1400, 263), (1130, 288))
TRIANGLE = _l2((525, 116), (1440, 74), (1470, 180), (1500, 400), (1540, 650), (1570, 850), (1620, 1145), (1500, 1102), (1310, 1045), (1250, 1002), (1180, 930), (1000, 730), (820, 530), (650, 300))
CELLS = [_l2((770, 180), (1250, 152), (1320, 155), (1385, 187), (1415, 230), (1428, 340), (1395, 385), (1340, 427), (930, 430)), _l2((1015, 520), (1470, 520), (1530, 580), (1565, 800), (1540, 832), (1450, 870), (1255, 870))]
CUBES = _l2((1450, 622), (1450, 766), (1318, 622))
PROJECTOR = _l2((1310, 290))
RIBBED = _l((-300, 338), (105, 343), (500, 354), (1002, 364), (1080, 530), (1175, 740), (1255, 905), (900, 872), (200, 795), (-300, 735))
INTAKE = _l((-300, 915), (35, 952), (250, 990), (560, 1040), (850, 1070), (1165, 1090), (1160, 1150), (1050, 1318), (1000, 1328), (600, 1268), (130, 1195), (-300, 1115))
LIP = _l((-300, 1145), (55, 1200), (600, 1283), (1000, 1343), (1230, 1378), (1400, 1420), (1560, 1475), (1555, 1486), (1230, 1396), (1000, 1364), (600, 1304), (55, 1221), (-300, 1168))
CORNER = _l((1265, 1072), (1500, 1022), (1800, 957), (1845, 910), (1886, 907), (1908, 1062), (1965, 1112), (1600, 1130), (1290, 1135))
TOW = _l((1085, 945), (1145, 948), (1090, 1045), (1018, 1040))


def _far(x, y, z, limit):
    return np.maximum(limit - x, np.zeros(np.broadcast(x, y, z).shape)) + .002


def off_arch(x, y, z):
    """Above zero near the front wheel's arch, so nothing seen on the nose is carried on to the wheelhouse behind it."""
    ax, ar, az = ARCHES[0]
    return ar + .012 - np.sqrt((x - ax) ** 2 + (z - az) ** 2)


def lamp_parts(x, y, z):
    """Distances to the middle bar, to the side lamp (its arm and upright) and to the triangle."""
    if np.max(x) < 1.55:
        d = _far(x, y, z, 1.6)
        return d, d, d
    p = to_skin(x, y, z)
    low = np.maximum(np.maximum(1.62 - x, .02 - np.abs(y)), off_arch(x, y, z))
    return shot_sd('L', *p, MIDBAR, .5) + np.maximum(1.9 - x, 0), np.maximum(shot_sd('L', *p, SIDEBAR, .5), low), np.maximum(shot_sd('L', *p, TRIANGLE, 1.), low)


def headlamp_sd(x, y, z):
    a, b, c = lamp_parts(x, y, z)
    return np.minimum(np.minimum(a, b) - .0045, c)


_fo = np.array(_m((8, 455), (0, 500), (8, 640), (18, 800), (36, 1040)))


def flasher_sd(x, y, z):
    """The outer third of the upright lamp, which also flashes."""
    if np.max(x) < 1.55:
        return _far(x, y, z, 1.6)
    u, v, k = shot('L', x, y, z)
    return np.maximum(np.interp(v, _fo[:, 1], _fo[:, 0]) - 14 - u, 1872 - v) * k


def triangle_sd(x, y, z):
    a, b, c = lamp_parts(x, y, z)
    return np.maximum(c, .0065 - b)


def poly_view(view, pts, r, x0, sign):
    """A region drawn on one picture and used on the part of the car beyond x0 (sign 1 ahead of it, -1 behind it)."""
    q = [pts[0]] + pts[1:]

    def region(x, y, z):
        if (sign > 0 and np.max(x) < x0) or (sign < 0 and np.min(x) > x0):
            return np.maximum(sign * (x0 - x), np.zeros(np.broadcast(x, y, z).shape)) + .002
        f = np.maximum(shot_sd(view, *to_skin(x, y, z), q, r), sign * (x0 - x))
        return np.maximum(f, off_arch(x, y, z)) if sign > 0 else f
    return region


ribbed_sd, intake_sd, lip_sd, corner_sd = poly_view('L', RIBBED, 1., 1.9, 1), poly_view('L', INTAKE, 2., 1.8, 1), poly_view('L', LIP, .5, 1.6, 1), poly_view('L', CORNER, 1., 1.6, 1)

# --- Rear, traced on picture R. ---
_low = _r((2600, 222), (1928, 222), (1500, 238), (1140, 262), (1000, 280), (880, 312), (745, 352), (600, 405), (465, 468), (462, 490), (410, 760), (385, 940), (367, 1165), (340, 1205), (300, 1262))
TAIL = _r2((370, 625), (560, 530), (780, 432), (1040, 355), (1170, 325), (1500, 262)) + _r((1100, 186), (1350, 174), (1650, 162), (1928, 157), (2600, 157)) + _low + _r((268, 1287)) + _r2((315, 1910), (330, 1650), (350, 1360), (365, 1080), (355, 830))
TAIL_RED = _r((370, 437), (560, 352), (720, 290), (850, 248), (1000, 212), (1200, 192), (1928, 175), (2600, 175)) + _low + _r((285, 1258), (315, 1000), (335, 800), (350, 600))
TAIL_SIDE = _t((1652, 505), (1700, 490), (1950, 420), (2000, 417), (1962, 455), (1900, 505), (1840, 795), (1812, 812), (1818, 700), (1832, 592), (1815, 573), (1700, 520))
NOTCH = _r((2600, 200), (1928, 206), (1500, 222), (1140, 246), (1000, 264), (880, 296), (745, 336), (600, 389), (480, 440), (463, 490), (548, 502), (735, 547), (930, 587), (1014, 594), (1928, 600), (2600, 600))
_notch_top, _notch_low = np.array(_r((463, 470), (600, 405), (745, 352), (880, 312), (1000, 280), (1140, 262), (1500, 238), (1928, 222), (2600, 222))), np.array(_r((463, 485), (548, 500), (735, 545), (930, 585), (1014, 592), (1928, 598), (2600, 598)))
GLOSS_STRIP = _r((465, 468), (560, 425), (560, 490), (520, 640), (470, 850), (415, 1100), (355, 1287), (268, 1290), (340, 1205), (367, 1165), (385, 940), (410, 760), (455, 520))
POCKET = _r((345, 1287), (385, 1330), (740, 1371), (940, 1389), (1345, 1401), (1928, 1406), (2600, 1406), (2600, 1475), (1320, 1476), (940, 1476), (870, 1500), (790, 1597), (745, 1618), (600, 1611), (410, 1576), (385, 1556))
PLATE_WELL = _r((1325, 1440), (1390, 1600), (1470, 1790), (1540, 1818), (1928, 1824), (2600, 1824), (2600, 1440))
REVERSE = _r((445, 1350), (598, 1371), (598, 1470), (530, 1463), (505, 1445))
REFLECTOR = _r((602, 1371), (850, 1395), (873, 1401), (860, 1420), (760, 1480), (740, 1482), (602, 1471))
STRIP = _rb((740, 420), (797, 272), (850, 150), (950, 110), (1050, 97), (1200, 93), (2414, 98), (3200, 98), (3200, 130), (2414, 130), (1200, 124), (1050, 130), (900, 155), (870, 175), (815, 272), (762, 420))
STOP = _rt((1759, 330), (1440, 333), (1237, 345), (1212, 383), (1440, 379), (1759, 375))          # half of it, from the middle out and back
notch_sd, pocket_sd, plate_well_sd = poly_view('R', NOTCH, 1., -1.9, -1), poly_view('R', POCKET, 2., -1.9, -1), poly_view('R', PLATE_WELL, 4., -2.1, -1)
strip_sd, gloss_strip_sd = poly_view('R', STRIP, 1., -1.9, -1), poly_view('R', GLOSS_STRIP, 1., -1.9, -1)
reflector_sd, reverse_sd = poly_view('R', REFLECTOR, 1., -1.9, -1), poly_view('R', REVERSE, 1., -1.9, -1)
_G = lift('R', [(5881.7, v) for v in (1492, 1540, 1600, 1700, 1800, 1900, 2000, 2080, 2130)])
_gy = np.minimum.accumulate(_G[:, 1])          # never wider further down, so the lid can rise past the body
gate_y = curve(np.r_[.70, _G[::-1, 2], 1.40], np.r_[_gy[-1], _gy[::-1], _gy[0]])
_L = lift('R', _r((740, 1371), (940, 1389), (1345, 1401), (1700, 1404), (1900, 1405)))
gate_low = curve(np.r_[.75, _L[:, 1]], np.r_[_L[0, 2], _L[:, 2]])
GATE_LOW = float(_L[:, 2].min())
GATE_HINGE = (-1.366, 1.662)
gate_side = curve([.05, .116, .130, .155, .185, .25, .75, .95], [.545, .575, .605, .636, .655, .656, .654, .630])       # the shut line up the rear pillar, traced on R
_C = lift('B', _q((880, 470), (900, 490), (980, 530), (1060, 572), (1125, 620), (1140, 645)))
roof_cut = curve(np.r_[0, _C[1:, 1], .9], np.r_[_C[1, 0] - .01, _C[1:, 0], _C[-1, 0]])          # the tailgate's front edge across the roof
GATE_X = float(max(_C[:, 0])) + .02
BACK = _rt((338, 445), (330, 700), (325, 940), (345, 958), (750, 988), (1928, 970), (2600, 970), (2600, 250), (1928, 250), (1440, 260), (1080, 290), (700, 330), (560, 350), (345, 395))
BACK_CUT = _rt((440, 640), (505, 572), (640, 535), (900, 508), (1300, 490), (1930, 480), (2600, 480), (2600, 945), (1930, 942), (1200, 945), (820, 958), (480, 935), (455, 905), (440, 850))
BACK_LOW = float(lift('R', _rt((1928, 970)))[0, 2])


def tail_parts(x, y, z):
    """Distances to the lamp's whole glass and to its lit red band."""
    if np.min(x) > -1.85:
        d = np.maximum(x + 1.9, np.zeros(np.broadcast(x, y, z).shape)) + .002
        return d, d
    p = to_skin(x, y, z)
    back = x + 1.92
    side = np.maximum(np.maximum(shot_sd('S', *p, TAIL_SIDE, .6), .55 - np.abs(y)), back)
    return np.minimum(np.maximum(shot_sd('R', *p, TAIL, .8), back), side), np.maximum(shot_sd('R', *p, TAIL_RED, .8), back)


def tail_sd(x, y, z):
    return tail_parts(x, y, z)[0]


def notch_depth(x, y, z):
    """The hollow beneath the light bar: deepest just under it, running out to nothing at the crease below."""
    u, v, _ = shot('R', x, y, z)
    a, b = np.interp(u, *_notch_top.T), np.interp(u, *_notch_low.T)
    t = np.clip((b - v) / np.maximum(b - a, 1.), 0, 1)
    return .050 * np.clip(t / .80, 0, 1) * sstep(.80, .55, np.abs(y))


# --- Sides, traced on picture S. ---
_S1 = lambda *p: at(200, 1780, 1.9, *p)
_S2 = lambda *p: at(1150, 1780, 1.9, *p)
_TOP = _S1((1055, 470), (1100, 425), (1175, 372), (1290, 305), (1400, 235), (1500, 185), (1600, 145), (1700, 112), (1800, 97), (1900, 92)) + _S2((270, 86), (430, 90), (650, 105), (860, 128), (950, 138), (1100, 170), (1200, 200), (1320, 240), (1390, 263))
_BELT = _s((1096, 103), (1120, 113), (1250, 115), (1400, 105), (1500, 96), (1750, 80)) + _t((0, 522), (118, 513), (500, 487), (900, 460), (1000, 450), (1090, 435), (1200, 400), (1360, 345))
_belt = np.array(side_px(_BELT))
belt_z = flowing(_belt[:, 0], _belt[:, 1], .02)          # the lower edge of the bright strip
BELT_ENDS = (float(_belt[-1, 0]) + .012, float(_belt[0, 0]) - .006)
_bx = np.linspace(*BELT_ENDS, 70)
DLO = side_px(arc(_TOP, 16)) + [(a, float(belt_z(a)) + .001) for a in _bx], .001
_glass = lambda pts: outline(side_px(pts), .010)
FRONT_WINDOW = _glass([(838, 1988), (846, 1968), (900, 1934), (960, 1899), (1015, 1870), (1060, 1853), (1110, 1842), (1160, 1838), (1259, 1838), (1244, 1905), (1223, 1996), (1100, 2003), (960, 2011), (842, 2016)])
REAR_WINDOW = _glass([(1318, 1839), (1312, 1905), (1305, 1990), (1450, 1980), (1621, 1966), (1625, 1925), (1604, 1861), (1480, 1845), (1400, 1840)])
QUARTER_WINDOW = _glass([(1654, 1857), (1760, 1879), (1870, 1915), (1800, 1938), (1745, 1953), (1700, 1961), (1693, 1948), (1684, 1896), (1668, 1893)])
POD = _glass([(1667, 1893), (1685, 1896), (1706, 1946), (1697, 1950)])          # the rear door's handle hides in the corner of the quarter glass
_F = _s((1222, 80), (1215, 110), (1180, 200), (1165, 290), (1162, 420), (1168, 560), (1180, 660), (1183, 700), (1190, 780), (1192, 809))
_B = _t((186, 135), (182, 150), (165, 250), (118, 500), (85, 640), (75, 760), (73, 990), (48, 1100), (60, 1200), (64, 1243))
_R = _t((890, 190), (902, 205), (940, 300), (985, 430), (1020, 490), (1040, 535), (1030, 650), (1012, 760), (1001, 832))
_door_top = _S1((1185, 356), (1290, 294), (1400, 225), (1500, 175), (1600, 135), (1700, 103), (1800, 88), (1900, 83)) + _S2((150, 80))
_rear_top = _S2((282, 77), (340, 79), (430, 82), (650, 97), (780, 111))
_ax, _ar, _az = ARCHES[1]
_wheel = [(_ax + (_ar + .016) * np.cos(t), _az + (_ar + .016) * np.sin(t)) for t in np.linspace(1.30, -.27, 16)]
_bl = side_px(_B)
_fl = side_px(arc(_F, 14))
_foot_f, _foot_b = _fl[-1], _bl[-1]          # the doors' lower corners
FRONT_DOOR = outline([q for q in _fl if q[1] > _foot_f[1] + .06][::-1] + side_px([(822, 1964)]) + side_px(arc(_door_top[1:], 16)) + [q for q in _bl if q[1] > _foot_b[1] + .03] + bend(_bl[-2], _foot_b, _foot_f, .025) + bend(_foot_b, _foot_f, [q for q in _fl if q[1] > _foot_f[1] + .06][-1], .030), .006)
_rr = side_px(arc(_R, 12))
REAR_DOOR = outline(bend(side_px(_t((300, 1239)))[0], _foot_b, _bl[-2], .025) + [q for q in _bl if q[1] > _foot_b[1] + .03][::-1] + side_px(arc(_rear_top, 16)) + [p for p in _rr if (p[0] - _ax) ** 2 + (p[1] - _az) ** 2 > (_ar + .022) ** 2] + [p for p in _wheel if p[0] > _rr[-1][0] + .01 and p[1] > .368] + side_px(_t((640, 1232), (300, 1239))), .006)
FLAP_XZ = side_px(arc(_s((1176, 199), (1150, 201), (1122, 222), (1104, 247), (1101, 285), (1112, 315), (1135, 340), (1150, 347), (1158, 347)), 6))
HANDLE_XZ = [side_px(_s((1779, 250), (1800, 222), (1975, 211), (1979, 239)))]
SEAM_F = side_px(_s((362, 217), (400, 255), (447, 300)))
SIDE_ONLY = .40

# Roof and screens. The dark roof glass, the windscreen and the rear window share one outer edge, traced on B and R.
_E = np.vstack([lift('B', _q((1055, 690), (1230, 560), (1400, 455), (1600, 350), (1750, 288), (1850, 262))),
                lift('L', at(4980, 1380, 1.7, (510, 125)) + at(5080, 1540, 3., (318, 2), (215, 118), (110, 235), (0, 358)) + _b((1836, 320))), lift('R', _rt((338, 445), (330, 700), (325, 930)))])
_E = _E[np.argsort(_E[:, 0])]
top_y = flowing(np.r_[_E[0, 0] - .2, _E[:, 0], _E[-1, 0] + .15], np.r_[_E[0, 1] + .01, _E[:, 1], _E[-1, 1] + .06], .03)
_W = lift('B', _q((1700, 126), (1870, 152), (2060, 215), (2200, 282), (2275, 330)))
_w = np.polyfit(_W[:, 1] ** 2, _W[:, 0], 1)
_H = lift('B', _q((1700, 182), (1800, 222), (1890, 258)))
_h = np.polyfit(_H[:, 1] ** 2, _H[:, 0], 1)


def cowl_x(y):
    return _w[1] + _w[0] * y * y


def roof_front(y):
    return _h[1] + _h[0] * y * y


def roof_sd(x, y, z):
    """The dark glass from the cowl over the roof to the tailgate's lower window edge."""
    f = np.maximum((np.abs(y) - top_y(x)) * .9, (x - cowl_x(y)) * .75)
    return np.maximum(np.maximum(f, 1.10 - z), -1.75 - x)


def side_cut(x, y, z, outline):
    pts, r = outline
    x, y, z = np.broadcast_arrays(x, y, z)
    f = np.asarray(SIDE_ONLY - np.abs(y), float).reshape(np.shape(y))
    near = f < .02            # only the sides need the full sum
    if near.any():
        f[near] = np.maximum(rounded(x[near], z[near], pts, r), f[near])
    return f


def screen_edge(x, y, z):
    return np.maximum(roof_sd(x, y, z), (roof_front(y) - x) * .95)


def screen_cut(x, y, z):
    f = smax((np.abs(y) - top_y(x) + .045) * .92, np.maximum(x - (cowl_x(y) - .190), roof_front(y) + .060 - x), .03)
    return np.maximum(f, 1.10 - z)


def _hind(x, y, z, pts, r):
    if np.min(x) > -1.35:
        return np.maximum(x + 1.4, np.zeros(np.broadcast(x, y, z).shape)) + .002
    return np.maximum(np.maximum(shot_sd('R', *to_skin(x, y, z), pts, r), x + 1.38), 1.22 - z)


def backlight_edge(x, y, z):
    return _hind(x, y, z, BACK, 2.)


def backlight_cut(x, y, z):
    return _hind(x, y, z, BACK_CUT, 6.)


def side_windows(x, y, z):
    w = np.minimum(side_cut(x, y, z, FRONT_WINDOW), side_cut(x, y, z, REAR_WINDOW))
    return np.minimum(w, side_cut(x, y, z, QUARTER_WINDOW))


def windows(x, y, z):
    return np.minimum(side_windows(x, y, z), np.minimum(screen_cut(x, y, z), backlight_cut(x, y, z)))


def outer(x, y, z):
    """The skin without recesses, for placing lenses that sit flush."""
    return lower_outer(x, y, z)


def recess(f, region, depth, k=.004):
    return smax(f, -np.maximum(region, -(f + depth)), k)


def solid(x, y, z):
    f = lower_outer(x, y, z)
    if np.max(x) > 1.4:
        a, b, c = lamp_parts(x, y, z)
        f = recess(f, np.minimum(a, b) - .0045, .012)
        f = recess(f, c, .045)
        f = recess(f, intake_sd(x, y, z), .050, .006)
    if np.min(x) < -1.3:
        d = notch_depth(x, y, z)
        f = recess(f, notch_sd(x, y, z), d, np.clip(d * .4, 1e-5, .006))
        f = recess(f, tail_sd(x, y, z), .012)
        f = recess(f, pocket_sd(x, y, z), .036, .008)
        f = recess(f, plate_well_sd(x, y, z), .026, .012)
        f = recess(f, backlight_edge(x, y, z), .003, .003)
    f = recess(f, side_cut(x, y, z, DLO), .004, .003)
    f = recess(f, roof_sd(x, y, z), .0025, .003)
    return f


def door_region(x, y, z, outline, sign):
    reach = .10 + .070 * sstep(1.42, 1.56, z)
    return np.maximum(rounded(x, z, *outline), half_width(x, z) - reach - sign * y)


DOORS = {"Door FL": (FRONT_DOOR, 1), "Door FR": (FRONT_DOOR, -1),
         "Door RL": (REAR_DOOR, 1), "Door RR": (REAR_DOOR, -1)}

# The bonnet's shut line: above the light bar, along the side lamps and the wings, and in to the screen.
_BL = lift('L', _b((250, 592), (400, 596), (650, 597), (900, 576), (1150, 553), (1200, 531), (1350, 491), (1500, 474), (1640, 458), (1672, 438), (1720, 385), (1762, 330)))
BONNET_MARKS = _BL
_a = [tuple(p) for p in _BL[:, :2]]
_front = arc([(_a[1][0] + (_a[1][1] ** 2) * .12, 0.)] + _a[1:5], .02)
_half = _front + arc(_a[4:], .02)[1:]
_BONNET = _half + [(float(cowl_x(b)) + .012, b) for b in (.62, .45, .30, .15, 0.)]
_BONNET = np.array(_BONNET + [(a, -b) for a, b in _BONNET[::-1][1:-1]])
BONNET_LOW = float(_BL[1:, 2].min()) - .03


def bonnet_region(x, y, z):
    # The front edge is undercut, so the bonnet can swing up and forward off its shut line.
    back = .34 * np.clip(-lower_outer(x, y, z), 0, .05) * sstep(1.65, 1.90, x)
    return np.maximum(np.maximum(sd_poly(x + back, y, _BONNET), BONNET_LOW - z), -lower_outer(x, y, z) - .034)


def tailgate_region(x, y, z):
    """Below the lamp's top edge the cut runs straight down through it; above, it follows the shut line up the rear pillar and across the roof."""
    ay = np.abs(y)
    if np.min(x) > -1.1:
        return np.maximum(x + 1.15, np.zeros(np.broadcast(x, y, z).shape)) + .002
    low = np.maximum(np.maximum((ay - gate_y(z)) * .92, gate_low(ay) + .003 - z), z - 1.290)
    # Up the pillar the cut depends only on the distance from the hinge, so the lid slides past the body as it turns.
    up = np.maximum(np.maximum(ay - gate_side(np.hypot(x - GATE_HINGE[0], z - GATE_HINGE[1])), x - roof_cut(ay)), 1.282 - z)
    return np.maximum(np.minimum(low, up), x + 1.15)


LIDS = {'Bonnet': bonnet_region, 'Tailgate': tailgate_region}
LID_GAP = .0021


def shell(x, y, z):
    f = solid(x, y, z)
    s = np.maximum(f, -f - SHELL)
    return smax(s, -windows(x, y, z), EDGE)


def body(x, y, z):
    s = shell(x, y, z)
    for outline, sign in DOORS.values():
        s = smax(s, GAP - door_region(x, y, z, outline, sign), EDGE)
    for region in LIDS.values():
        s = smax(s, LID_GAP - region(x, y, z), .0045)
    return s


def lid(name):
    return lambda x, y, z: smax(shell(x, y, z), LIDS[name](x, y, z) + LID_GAP, .0045)


def door(name):
    outline, sign = DOORS[name]
    # The rear doors' top front corner swings close past the roof rail: a little more room there.
    more = .0020 if name in ('Door RL', 'Door RR') else 0.
    # Its rear edge narrows inwards, so that it clears the wheel arch as the door starts to turn.
    slim = .13 if more else 0.
    return lambda x, y, z: smax(shell(x, y, z), door_region(x, y, z, outline, sign) + GAP + more * sstep(1.54, 1.58, z) * sstep(-.62, -.50, x)
                                 + slim * np.clip(half_width(x, z) - np.abs(y) - .006, 0, .10) * sstep(-.80, -.90, x) * sstep(1.25, 1.15, z), EDGE)


def seam_front(x, z):
    """From the lamp's upper corner back and down to the wheel arch."""
    p = np.array(SEAM_F)
    d = np.full(np.broadcast(x, z).shape, 9.)
    for (a, b), (c, e) in zip(p[:-1], p[1:]):
        t = np.clip(((x - a) * (c - a) + (z - b) * (e - b)) / ((c - a) ** 2 + (e - b) ** 2), 0, 1)
        d = np.minimum(d, np.hypot(x - a - t * (c - a), z - b - t * (e - b)))
    return d


def outline_points(half, step=.012, r=.020):
    """Points right round a symmetric front outline, following its rounded edge."""
    from skimage.measure import find_contours
    ys, zs = np.arange(-.84, .841, .004), np.arange(.25, 1.0, .004)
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
