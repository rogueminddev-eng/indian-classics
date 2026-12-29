"""Signed-distance description of the Mahindra XUV 7XO (2026, AX7 L).

Units are metres. +x points forward, +y to the car's left, +z up and the
ground is z = 0. The middle of the wheelbase sits at x = 0. Every function
accepts broadcastable NumPy arrays, so the same field drives marching cubes,
surface anchors for trim placement and the ground shadow.

Published figures: 4.695 m long, 1.890 m wide, 1.755 m tall with its roof rails, 2.750 m wheelbase on
235/55 R19 tyres. No turntable pictures of this car exist. The cameras of five of the maker's brochure
photographs were solved together from some forty marks; the skin (skin.npz) is a smooth surface fitted to marks
seen in two or more of them and to the car's outline in all five. Lamps, doors, glass and trim were
traced on the photographs, in pixels, and are carried on to the skin through the solved cameras.
"""
from pathlib import Path

import numpy as np
from numba import njit
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter, spline_filter, map_coordinates

WHEELBASE = 2.750
AXLE_X = WHEELBASE / 2
AXLES = (AXLE_X, -AXLE_X)
AXLE_Z = (.362, .362)            # loaded radii, front and rear
TRACK_Y = (.800, .800)
WHEELHOUSE = (.480, .600)        # inner walls, front and rear: the front ones leave room to steer
SHELL = 0.02
GAP = 0.0030
EDGE = 0.0035
HALF_W = 0.945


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


# --- The photographs' cameras: rows (right, down, forward), eye, focal length and middle of the picture in pixels, and the
# side of the car in view (1 left, -1 right). A: front right; C: rear left; G: front left; F: nose on; T: from above.
_CAM = {
    'A': (*([[0.631226, 0.775565, -0.007339], [0.008543, -0.016415, -0.999829], [-0.775552, 0.631055, -0.016987]], [8.2877, -6.4973, 1.1029], 3839.3, (2605.7, 680.5)), -1),
    'C': (*([[-0.652248, -0.757845, 0.015596], [-0.033063, 0.007889, -0.999422], [0.757284, -0.652387, -0.030202]], [-6.6166, 5.0638, 1.0787], 2076.1, (733.9, 772.0)), 1),
    'G': (*([[-0.587732, 0.809041, 0.004957], [0.11144, 0.087021, -0.989954], [-0.801344, -0.581275, -0.141304]], [5.6088, 3.6826, 1.467], 2555.8, (2639.0, 733.6)), 1),
    'F': (*([[0.028619, 0.99959, 0.000885], [0.036744, -0.000167, -0.999325], [-0.998915, 0.028633, -0.036734]], [6.6755, -0.0754, 1.0526], 2579.3, (2680.1, 639.8)), -1),
    'T': (*([[-0.259148, 0.705388, 0.65975], [0.252701, 0.70881, -0.658582], [-0.932193, -0.003951, -0.361939]], [11.0997, 0.0397, 4.7424], 4104.2, (2538.7, 596.2)), 1)}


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


_f = lambda *p: at(2140, 540, 3.4, *p)
_g = lambda *p: at(1940, 580, 2.7, *p)
_a = lambda *p: at(2560, 560, 2.7, *p)
_r = lambda *p: at(690, 520, 2.6, *p)


# --- Skin: a grid of distances, 1 cm apart, for the left half. ---
_S = np.load(Path(__file__).with_name('skin.npz'))
_GRID = spline_filter(_S['f'].astype(np.float64) / 1e4, 3, mode='mirror').astype(np.float32)
_WIDE = spline_filter(_S['w'].astype(np.float64) / 1e4, 3, mode='mirror')
_SX, _SZ = float(_S['x0']), float(_S['z0'])


# The bonnet's middle, read again from the front picture F: its rear edge and the crest across it run level from side to
# side there, while the fitted skin sagged into a V. Between y = +-.5 it now follows the height found at y = .5.
_rx, _ry, _rz = (np.arange(n) * .01 + a for n, a in zip(_GRID.shape, (_SX, 0., _SZ)))


def _sag():
    out = np.zeros((len(_rx), len(_ry)))
    zs = np.linspace(.80, 1.50, 141)
    j = np.arange(0, 52)
    for i in np.flatnonzero((_rx > .74) & (_rx < 1.95)):
        c = np.stack([np.full((52, 141), float(i)), np.repeat(j[:, None], 141, 1), np.repeat((zs[None] - _SZ) / .01, 52, 0)])
        v = map_coordinates(_GRID, c, order=3, prefilter=False)
        k = v.shape[1] - 1 - np.argmax(v[:, ::-1] < 0, 1)                 # the highest point inside
        a, b = v[j, k], v[j, np.minimum(k + 1, 140)]
        top = zs[k] + .005 * a / np.minimum(a - b, -1e-9)
        out[i, :52] = np.maximum(0, top[50] - top)
    w = np.clip((_rx - .75) / .30, 0, 1) * np.clip((1.93 - _rx) / .16, 0, 1)
    out = gaussian_filter(out, (2.5, 2)) + .007 * (1 - np.clip(_ry / .5, 0, 1) ** 2)[None] * np.clip((1.78 - _rx) / .30, 0, 1)[:, None]
    return out * (w * w * (3 - 2 * w))[:, None]


_up = np.clip((_rz - .80) / .10, 0, 1)
_GRID = _GRID - (_sag()[:, :, None] * _up).astype(_GRID.dtype)
# The fit knew nothing of the right half, so its sheets met at the middle in a faint fold. Fill it.
_mid = gaussian_filter((_GRID[:, 1] - _GRID[:, 0]) / .01, (4, 1.5)) * np.clip((_rz - .95) / .08, 0, 1)
_GRID = _GRID + (_mid[:, None, :] * (.12 * np.exp(-_ry / .12))[None, :, None]).astype(_GRID.dtype)


def skin(x, y, z):
    x, y, z = np.broadcast_arrays(x, np.abs(y), z)
    c = np.stack([((x - _SX) / .01).ravel(), (y / .01).ravel(), ((z - _SZ) / .01).ravel()])
    return map_coordinates(_GRID, c, order=3, prefilter=False, mode='nearest', output=np.float64).reshape(x.shape)


def half_width(x, z):
    x, z = np.broadcast_arrays(x, z)
    c = np.stack([((x - _SX) / .01).ravel(), ((np.maximum(z, .30) - _SZ) / .01).ravel()])
    return map_coordinates(_WIDE, c, order=3, prefilter=False, mode='nearest').reshape(x.shape)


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


def side_px(pts, view='A'):
    """A side outline in (x, z) from pixels of a photograph."""
    return [(float(a), float(b)) for a, b in lift(view, pts)[:, [0, 2]]]


def yz_px(pts, view='F'):
    """A front or rear outline in (y, z); points on the middle line are pushed across it."""
    return [(-.05 if a < .025 else float(a), float(b)) for a, b in lift(view, pts)[:, [1, 2]]]


# Wheel arches: centre x, radius, centre z, fitted to points round their lips; and the outer edge of their cladding.
ARCHES = ((1.362, .439, .366), (-1.380, .460, .392))
CLAD = ((1.366, .509, .363), (-1.377, .520, .402))
floor_z = curve([2.3, 2.1, 1.9, 1.70, 1.0, .8, -.8, -1.0, -1.80, -2.10, -2.30, -2.45], [.310, .295, .275, .255, .250, .255, .265, .270, .310, .350, .400, .43])
sill_top = curve([-1.0, -.642, -.443, -.194, .099, .47, .746, .877, 1.1], [.455, .452, .448, .439, .424, .403, .377, .357, .350])
CORNER_Z = .5 * sum(lift('A', [(2712, 936), (2860, 938)])[:, 2])        # painted bumper above, dark plastic below, ahead of the front wheel
REAR_LOW = _r((140, 968), (290, 942), (425, 925), (450, 895), (500, 860), (640, 840), (800, 822), (1000, 812), (1320, 800), (1320, 1300), (140, 1300))


def cladding_sd(x, y, z):
    """The dark plastic round the arches, along the sills and under both ends."""
    f = np.full(np.broadcast(x, y, z).shape, .5)
    for ax, ar, az in CLAD:
        f = np.minimum(f, np.sqrt((x - ax) ** 2 + (z - az) ** 2) - ar)
    f = np.minimum(f, np.where(np.abs(x) < 1.1, z - sill_top(x), .5))
    f = np.minimum(f, np.where(x > 1.4, z - CORNER_Z, .5))
    if np.min(x) < -1.4:
        f = np.minimum(f, np.where(x < -1.5, shot_sd('C', x, y, z, REAR_LOW, 1.), .5))
    return np.where(np.abs(y) > .55, f, np.where(x < -1.5, f, .5))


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


# --- Front: the lamps on photograph G, grille and bumper on F. ---
LAMP = _g((1112, 238), (1150, 195), (1300, 180), (1500, 150), (1740, 113), (1868, 97), (1880, 110), (1830, 230), (1760, 370), (1700, 480), (1660, 550), (1600, 595), (1540, 612), (1518, 604), (1466, 540),
          (1292, 608), (1247, 592), (1275, 568), (1447, 494), (1345, 378), (1187, 388))
DRL = [_g((1140, 238), (1640, 184), (1678, 192), (1688, 220), (1688, 306), (1645, 314), (1650, 222), (1640, 212), (1156, 258)),
       _g((1645, 322), (1686, 316), (1668, 402), (1640, 446), (1605, 470), (1318, 582), (1308, 572), (1590, 446), (1622, 418))]
CELLS = [_g((1224, 282), (1240, 340), (1250, 360), (1268, 367), (1350, 367), (1372, 358), (1382, 338), (1392, 278)), _g((1417, 272), (1406, 338), (1412, 356), (1430, 362), (1570, 361), (1592, 352), (1602, 332), (1618, 264))]     # the bright U under each projector
FLASHER = [_g((1470, 536), (1528, 604), (1596, 588), (1654, 545), (1690, 480), (1645, 478), (1600, 496)), _g((1360, 382), (1590, 380), (1628, 350), (1606, 432), (1460, 488))]
GRILLE = _f((1740, 283), (1000, 276), (746, 274), (700, 352), (660, 466), (530, 442), (600, 545), (700, 635), (780, 690), (860, 712), (1000, 722), (1200, 733), (1400, 738), (1740, 742))
TOPBAR = _f((1740, 224), (1400, 222), (1000, 220), (737, 233), (747, 271), (1000, 275), (1400, 279), (1740, 283))
BAND = _f((1740, 934), (1240, 935), (900, 932), (680, 931), (620, 946), (560, 1010), (505, 1110), (640, 1190), (756, 1255), (860, 1310), (960, 1355), (1100, 1358), (1740, 1358))
INTAKE = _f((1740, 1195), (1200, 1192), (825, 1190), (792, 1203), (766, 1232), (860, 1296), (960, 1351), (1740, 1352))
FOGBOX = _f((508, 1117), (752, 1262), (728, 1306), (700, 1323), (415, 1294))
FOGS = _f((500, 1247), (656, 1263))
LIP = _f((410, 1300), (505, 1112), (640, 1192), (756, 1257), (860, 1312), (960, 1358), (1100, 1361), (1740, 1361), (1740, 1416), (885, 1416), (560, 1440), (410, 1440), (374, 1380))


def headlamp_sd(x, y, z):
    if np.max(x) < 1.0:
        return np.maximum(1.05 - x, np.zeros(np.broadcast(x, y, z).shape))
    f = np.maximum(shot_sd('G', *to_skin(x, y, z), LAMP, 1.5), .40 - np.abs(y))
    return np.maximum(f, .006 - sd_poly(x, y, _BONNET))        # clear of the bonnet's edge


def drl_sd(x, y, z):
    return np.maximum(np.minimum(*(shot_sd('G', x, y, z, c, 1.) for c in DRL)), .40 - np.abs(y))


def flasher_sd(x, y, z):
    return np.maximum(shot_sd('G', x, y, z, FLASHER[0], 1.), .40 - np.abs(y))


def poly_yz(pts, r=.006):
    q = outline(pts, r)
    return lambda y, z: rounded(np.abs(y), z, *q)


GRILLE_YZ, TOPBAR_YZ, BAND_YZ, INTAKE_YZ, FOGBOX_YZ, LIP_YZ = (yz_px(p) for p in (GRILLE, TOPBAR, BAND, INTAKE, FOGBOX, LIP))
grille_sd, topbar_sd, band_sd, intake_sd = poly_yz(GRILLE_YZ, .002), poly_yz(TOPBAR_YZ, .001), poly_yz(BAND_YZ, .004), poly_yz(INTAKE_YZ, .004)
fogbox_sd, lip_sd = poly_yz(FOGBOX_YZ, .003), poly_yz(LIP_YZ, .003)

# --- Rear, traced on photograph C. ---
TAIL = _r((306, 554), (332, 515), (383, 402), (397, 374), (415, 350), (490, 346), (512, 350), (650, 355), (765, 366), (700, 405), (640, 440), (590, 462), (495, 470), (470, 480), (430, 500), (385, 558))
TAIL_BARS = [_r((400, 376), (416, 351), (490, 347), (640, 356), (655, 372), (520, 380), (440, 378)), _r((307, 553), (384, 403), (420, 403), (362, 520), (392, 522), (384, 556))]      # the lit red arrow
_G = lift('C', _r((345, 30), (390, 160), (415, 250), (440, 318)))
_G2 = lift('C', _r((505, 400), (495, 470), (488, 565), (505, 640), (527, 703), (545, 760), (575, 808)))
_g_ = np.vstack([_G[:, 1:], [(.655, 1.262)], _G2[:, 1:]])
_g_ = _g_[np.argsort(_g_[:, 1])]
gate_y = curve(np.r_[.55, _g_[:, 1], 1.75], np.r_[_g_[0, 0] - .10, _g_[:, 0], _g_[-1, 0] - .03])
gate_x = curve(np.r_[1.10, _G[::-1, 2], 1.72], np.r_[-2.245, _G[::-1, 0], _G[0, 0] + .035])         # its front edge beside the window
GATE_LOW = float(_G2[-1, 2])
BACK_LOW = float(lift('C', _r((640, 326)))[0, 2])
BACK_TOP = float(lift('C', _r((700, 96)))[0, 2])
GATE_X = -1.800                  # the tailgate's front edge, across the roof
PANEL_LOW = float(lift('C', _r((600, 461)))[0, 2])         # gloss black above this on the tailgate
REFLECTOR = _r((514, 955), (558, 884), (585, 880), (705, 867), (640, 879), (574, 890), (546, 955))
BRACKET = _r((499, 958), (545, 958), (530, 1010), (540, 1022), (684, 1012), (664, 1031), (487, 1037), (489, 1012))
SKID = _r((745, 951), (985, 928), (945, 1033), (800, 1052), (652, 1067), (690, 1028))
HEX = _r((590, 888), (720, 868), (990, 839), (980, 908), (760, 930), (660, 938), (572, 912))
GARNISH = _r((262, 299), (470, 316), (560, 330), (560, 400), (500, 470), (430, 500), (385, 558), (199, 590), (240, 498), (286, 378))      # gloss black round the tail lamp
REFLECTOR_YZ, BRACKET_YZ, SKID_YZ, HEX_YZ = (yz_px(p, 'C') for p in (REFLECTOR, BRACKET, SKID, HEX))
for _q, _i in ((SKID_YZ, (1, 2)), (HEX_YZ, (2, 3))):          # both run through the middle
    for _k in _i:
        _q[_k] = (-.05, _q[_k][1])
reflector_sd, bracket_sd, skid_sd, hex_sd = poly_yz(REFLECTOR_YZ, .002), poly_yz(BRACKET_YZ, .002), poly_yz(SKID_YZ, .004), poly_yz(HEX_YZ, .004)



def skid_panel(y, z):
    """The two sunken panels of the rear skid plate, either side of its middle rib."""
    zs = [p[1] for p in SKID_YZ]
    return np.maximum(np.maximum(skid_sd(y, z) + .022, .030 - np.abs(y)), np.maximum(z - max(zs) + .034, np.abs(y) - .36))


def tail_sd(x, y, z):
    if np.min(x) > -1.6:
        return np.maximum(x + 1.65, np.zeros(np.broadcast(x, y, z).shape))
    return np.maximum(shot_sd('C', *to_skin(x, y, z), TAIL, 1.2), .26 - np.abs(y))


def garnish_sd(x, y, z):
    return np.maximum(np.maximum(shot_sd('C', x, y, z, GARNISH, 1.), x + 1.6), .45 - np.abs(y))


# --- Sides, traced on photograph A. ---
_TOP = [(2524, 616.7), (2503.3, 573.3), (2470, 518.3), (2436.7, 468.3), (2411.7, 438.3), (2393.3, 426), (2370, 417.7), (2330, 413.3), (2270, 411.3), (2203.3, 414), (2143.3, 420), (2070, 432.3), (2030, 444.3)]
_BELT = [(1933.3, 553.3), (1963.3, 551.7), (2000, 550), (2036.7, 552.3), (2066.7, 556.7), (2083.3, 563.3), (2103.3, 574.3), (2123.3, 579), (2170, 584), (2223.3, 589), (2286.7, 598.3), (2370, 607.3), (2436.7, 614.7), (2486.7, 618.5), (2520, 618.5)]
_belt = np.array(side_px(_BELT))
belt_z = flowing(_belt[:, 0], _belt[:, 1], .02)          # the lower edge of the bright strip
BELT_ENDS = (-2.075, .985)
_top = side_px(arc(_TOP, 16))
_pillar = side_px(_r((343, 41), (386, 160), (411, 250), (430, 304)), 'C')      # the black rear pillar, up to the tailgate
_bx = np.linspace(-1.96, .97, 60)
DLO = [(a, b) for a, b in _top] + [(-1.70, 1.622)] + _pillar + [(a, float(belt_z(a)) + .001) for a in _bx], .001
_glass = lambda pts: outline(side_px(pts), .010)
FRONT_WINDOW = _glass([(2470, 608), (2464, 560), (2461, 531), (2450, 513), (2434, 489), (2414, 463), (2398, 448), (2380, 438), (2350, 429), (2308, 424), (2300, 447), (2290, 492), (2280, 541), (2272, 585), (2300, 590), (2380, 600)])
REAR_WINDOW = _glass([(2232, 580), (2240, 545), (2250, 505), (2262, 462), (2272, 424), (2200, 427), (2146, 432), (2131, 461), (2118, 502), (2106, 554), (2114, 566), (2160, 574)])
QUARTER_WINDOW = outline(side_px([(671, 621), (667, 612), (669, 580), (672, 557), (678, 552), (720, 553), (755, 558), (760, 562), (763, 585), (766, 609), (760, 612), (720, 616)], 'C'), .010)
_Bl = side_px([(2222, 899), (2223.5, 850), (2224, 800), (2224.5, 760), (2221.5, 720), (2221, 680), (2223, 645), (2230, 611), (2246, 587), (2250, 577), (2256, 546), (2263, 515), (2272, 480), (2283, 441), (2290, 421), (2297, 404)])
FRONT_DOOR = outline(_Bl + side_px(arc([(2300, 404), (2350, 407), (2393, 417), (2417, 435), (2447, 471), (2478, 520), (2510, 578), (2511, 606), (2494, 628), (2471, 652)], 16)) + side_px(arc([(2465, 683), (2460, 723), (2457, 773), (2456, 820), (2456, 883)], 16)) + bend((.823, .457), (.806, .312), (0, .312), .050) + bend((0, .312), (-.214, .312), (-.207, .361), .030), .006)
REAR_DOOR = outline(_Bl[::-1] + bend((-.207, .361), (-.214, .312), (-.5, .312), .030) + bend((-.5, .312), (-.835, .312), (-.880, .50), .080) + [(-.895, .55), (-.945, .66), (-1.03, .775), (-1.13, .85), (-1.225, .895)]
                    + side_px(arc([(2008.3, 676), (2012, 650), (2020, 618), (2028, 587), (2047, 566)], 12)) + side_px([(640, 638), (642, 620), (645.5, 595), (649, 570), (652.5, 552)], 'C') + side_px([(2150, 412), (2203.3, 408), (2260, 405)]), .006)
FUEL = _r((37, 414), (186, 408), (179, 545), (17, 547))
FUEL_XZ = side_px(FUEL, 'C')
HANDLE_PX = [[(396, 728), (400, 720), (428, 714), (427, 724)], [(560, 709), (566, 700), (600, 694), (598, 705)]]
HANDLE_XZ = [side_px(h, 'C') for h in HANDLE_PX]
HANDLES = [tuple(np.mean(h, 0)) for h in HANDLE_XZ]
SIDE_ONLY = .40


# Windscreen: its side edge and header, on photograph F.
_E = lift('F', [(2318, 480), (2322, 460), (2349, 400), (2369, 360), (2391, 330)])
_fit = np.polyfit(_E[1:, 2], _E[1:, 1], 1)
_R = lift('F', [(2420, 318), (2460, 317), (2520, 316), (2600, 314.5), (2650, 314)])
_rf = np.polyfit(_R[:, 1] ** 2, _R[:, 0], 1)


def pillar_y(z):
    """The windscreen's edge against the A-pillar."""
    return _fit[0] * z + _fit[1]


def cowl_x(y):
    return 1.118 - .10 * y * y


def roof_front(y):
    return _rf[1] + _rf[0] * y * y


SUNROOF = [(.095, .425), (-.945, .402)]            # front and rear corners of the glass roof


def sunroof_sd(x, y, z):
    ay = np.abs(y)
    return np.maximum(rbox2(x - .5 * (SUNROOF[0][0] + SUNROOF[1][0]), ay, .5 * (SUNROOF[0][0] - SUNROOF[1][0]), .415, .04), 1.6 - z)


def side_cut(x, y, z, outline):
    pts, r = outline
    x, y, z = np.broadcast_arrays(x, y, z)
    f = np.asarray(SIDE_ONLY - np.abs(y), float).reshape(np.shape(y))
    near = f < .02            # only the sides need the full sum
    if near.any():
        f[near] = np.maximum(rounded(x[near], z[near], pts, r), f[near])
    return f


def screen_edge(x, y, z):
    """The windscreen and its black cowl, out to the paint."""
    f = np.maximum((np.abs(y) - pillar_y(z)) * .92, np.maximum((x - cowl_x(y)) * .75, (roof_front(y) - x) * .95))
    return np.maximum(f, 1.02 - z)


def screen_cut(x, y, z):
    f = smax((np.abs(y) - pillar_y(z) + .030) * .92, np.maximum(x - (1.000 - .08 * y * y), roof_front(y) + .050 - x), .03)
    return np.maximum(f, 1.02 - z)


def backlight_edge(x, y, z):
    f = np.maximum(tailgate_region(x, y, z) + .006, BACK_LOW + .01 * y * y - z)
    return np.maximum(f, np.maximum(z - BACK_TOP, x + 1.85))


def backlight_cut(x, y, z):
    f = smax(np.abs(y) - gate_y(z) + .070, np.maximum(BACK_LOW + .030 + .02 * y * y - z, z - BACK_TOP + .030), .05)
    return np.maximum(f, x + 1.85)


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


def under_lip(x, y, z):
    """The hollow side of the roof spoiler: skin that faces down or back beneath its edge."""
    return lower_outer(x, y, z - .006) > lower_outer(x, y, z) + .001


gutter_y = curve([.45, .30, .0, -.5, -1.0, -1.5, -1.8], [.548, .556, .560, .560, .548, .530, .515])         # under the roof rails


def glass_step(z):
    """The rear window lies deeper towards its top, beneath the edge of the spoiler."""
    return .003 + .026 * sstep(1.38, 1.565, z)


def solid(x, y, z):
    ay = np.abs(y)
    f = lower_outer(x, y, z)
    front, rear = 1.0 - x, x + 1.0
    f = recess(f, np.maximum(headlamp_sd(x, y, z), front), .045)
    f = recess(f, np.maximum(grille_sd(y, z), front), .012 + .038 * sstep(.56, .50, ay), .005)
    f = recess(f, np.maximum(band_sd(y, z), front + .3), .004, .003)
    f = recess(f, np.maximum(intake_sd(y, z), front), .060, .006)
    f = recess(f, np.maximum(fogbox_sd(y, z), front + .3), .013, .006)
    f = recess(f, tail_sd(x, y, z), .014)
    f = recess(f, np.maximum(hex_sd(y, z), rear), .010, .006)
    f = recess(f, np.maximum(bracket_sd(y, z), rear), .004, .003)
    f = recess(f, np.maximum(skid_panel(y, z), rear), .007, .006)
    f = recess(f, np.maximum(reflector_sd(y, z), rear), .008, .003)
    f = recess(f, side_cut(x, y, z, DLO), .004, .003)
    f = recess(f, screen_edge(x, y, z), .003, .003)
    f = recess(f, backlight_edge(x, y, z), glass_step(z), .003)
    f = recess(f, sunroof_sd(x, y, z), .0025, .002)
    return f


def door_region(x, y, z, outline, sign):
    reach = .10 + .070 * sstep(1.45, 1.60, z)
    return np.maximum(rounded(x, z, *outline), half_width(x, z) - reach - sign * y)


DOORS = {"Door FL": (FRONT_DOOR, 1), "Door FR": (FRONT_DOOR, -1),
         "Door RL": (REAR_DOOR, 1), "Door RR": (REAR_DOOR, -1)}


# The bonnet's shut line: across the nose above the grille, along the lamp, round over the wing and up to the screen.
_half = [(2.040, 0.), (2.047, .10), (2.048, .24), (2.040, .384), (2.020, .480), (1.985, .552), (1.890, .646), (1.800, .722), (1.752, .752), (1.722, .728), (1.691, .712), (1.630, .712), (1.532, .750), (1.393, .796), (1.290, .810), (1.215, .808), (1.165, .788), (1.110, .745), (1.090, .690), (1.092, .600)]
_BONNET = _half + [(cowl_x(b) + .012, b) for b in (.45, .30, .15, 0.)]
_BONNET = np.array(arc(_BONNET[:9], .02) + arc(_BONNET[9:], .02)[:-1])
_BONNET = np.array([tuple(p) for p in _BONNET] + [(a, -b) for a, b in _BONNET[::-1][:-1]])
BONNET_LOW = .885


def bonnet_region(x, y, z):
    # The front edge is undercut, so the bonnet can swing up and forward off its shut line.
    back = .34 * np.clip(-lower_outer(x, y, z), 0, .05) * sstep(1.65, 1.90, x)
    # Only the panel itself: the lamp bowls beneath its edge stay with the body.
    return np.maximum(np.maximum(sd_poly(x + back, y, _BONNET), BONNET_LOW - z), -lower_outer(x, y, z) - .034)


def tailgate_region(x, y, z):
    """Below the window the cut runs through the lamps at a set width; beside the window it follows the rear pillar."""
    ay = np.abs(y)
    low = np.maximum(smax((ay - gate_y(z)) * .92, GATE_LOW + .008 * np.clip(.6 - ay, 0, 1) - z, .05), z - 1.268)
    up = np.maximum((x - gate_x(z)) * .85, 1.262 - .10 * sstep(.645, .60, ay) - z)
    return np.maximum(np.minimum(low, up), x - GATE_X)


LIDS = {'Bonnet': bonnet_region, 'Tailgate': tailgate_region}
LID_GAP = .0028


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
    return lambda x, y, z: smax(shell(x, y, z), door_region(x, y, z, outline, sign) + GAP, EDGE)


_SF, _SR = np.array([(1.760, .915), (1.642, .808)]), side_px(_r((199, 590), (180, 625), (130, 650), (60, 680), (20, 690)), 'C')


def _line(p, x, z):
    """Signed distance from the straight line through two side-view points."""
    d = (p[1] - p[0]) / np.linalg.norm(p[1] - p[0])
    return (z - p[0, 1]) * d[0] - (x - p[0, 0]) * d[1]


def seam_front(x, z):
    """From the lamp's outer corner down to the wheel arch."""
    return _line(_SF, x, z)


def seam_rear(x, z):
    """From the tail lamp down to the rear arch."""
    d = np.full(np.broadcast(x, z).shape, 9.)
    for (a, b), (c, e) in zip(_SR[:-1], _SR[1:]):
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
