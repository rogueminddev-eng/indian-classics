"""Signed-distance description of the Tata Punch EV (2026 face-lift).

Units are metres. +x points forward, +y to the car's left, +z up and the
ground is z = 0. The middle of the wheelbase sits at x = 0. Every function
accepts broadcastable NumPy arrays, so the same field drives marching cubes,
surface anchors for trim placement and the ground shadow.

Published figures: 3.880 m long, 1.742 m wide, 1.622 m tall, 2.445 m wheelbase on 195/60 R16 tyres.
The skin (skin.npz) was carved from the outlines of the maker's 36-frame turntable pictures, and its flanks
were measured by matching the door gaps and wheel-arch edges between three of them. Lamps, doors, glass and
trim were traced on those pictures, in pixels, and are carried on to the skin through the solved cameras.
"""
from pathlib import Path

import numpy as np
from numba import njit
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import spline_filter, map_coordinates

WHEELBASE = 2.445
AXLE_X = WHEELBASE / 2
AXLES = (AXLE_X, -AXLE_X)
AXLE_Z = (.3165, .3165)            # loaded radii, front and rear
TRACK_Y = (.757, .757)
WHEELHOUSE = (.445, .590)        # inner walls, front and rear: the front ones leave room to steer
SHELL = 0.02
GAP = 0.0030
EDGE = 0.0035
HALF_W = 0.871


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


# --- The maker's turntable: 36 frames, ten degrees apart, frame 35 nose on. The camera's distance, sideways offset, aim
# height and elevation each vary smoothly round the circle: five Fourier terms (1, cos, sin, cos 2, sin 2) for each. ---
_F = 2317.127871
_ORBIT = np.array([[ 1.222216e+01,  1.591665e-02,  4.388921e-04,  8.133060e-03,
                    -2.783103e-03],
                   [ 1.702703e-03,  9.891686e-05, -1.035715e-01,  3.424040e-04,
                     4.122646e-06],
                   [ 7.595969e-01, -2.848387e-02, -6.148347e-05, -3.004421e-03,
                     6.203667e-05],
                   [ 1.060159e-01, -6.862840e-02,  2.207536e-03, -1.309761e-03,
                    -3.405714e-04]])
STEP, NOSE, CU, CV = 10., 35, 960., 324.


def pose(frame):
    a = np.radians(STEP * (frame - NOSE))
    d, s, h, p = _ORBIT @ np.array([1, np.cos(a), np.sin(a), np.cos(2 * a), np.sin(2 * a)])
    c, q = np.cos(p), np.sin(p)
    tw, rt, up = np.array([np.cos(a), np.sin(a), 0]), np.array([-np.sin(a), np.cos(a), 0]), np.array([0, 0, 1.])
    return up * h + rt * s + (tw * c + up * q) * d, rt, up * c - tw * q, -tw * c - up * q


def left(frame):
    """Whether the frame shows the car's left side."""
    return np.sin(np.radians(STEP * (frame - NOSE))) > -1e-6


def shot(frame, x, y, z):
    """Where a point shows in a frame, and the metres one pixel covers there. Either side counts as the one in view."""
    e, rt, up, fw = pose(frame)
    x, y, z = x - e[0], (np.abs(y) if left(frame) else -np.abs(y)) - e[1], z - e[2]
    k = np.maximum(x * fw[0] + y * fw[1] + z * fw[2], .5) / _F
    return CU + (x * rt[0] + y * rt[1]) / k, CV - (x * up[0] + y * up[1] + z * up[2]) / k, k


def shot_sd(frame, x, y, z, pts, r):
    u, v, k = shot(frame, x, y, z)
    return rounded(u, v, *outline(pts, r)) * k


# --- Skin: a grid of distances, 1 cm apart, for the left half. ---
_S = np.load(Path(__file__).with_name('skin.npz'))
_GRID = spline_filter(_S['f'].astype(np.float64) / 1e4, 3, mode='mirror').astype(np.float32)
_WIDE = spline_filter(_S['w'].astype(np.float64) / 1e4, 3, mode='mirror')
_SX, _SZ = float(_S['x0']), float(_S['z0'])


def skin(x, y, z):
    x, y, z = np.broadcast_arrays(x, np.abs(y), z)
    c = np.stack([((x - _SX) / .01).ravel(), (y / .01).ravel(), ((z - _SZ) / .01).ravel()])
    return map_coordinates(_GRID, c, order=3, prefilter=False, mode='nearest', output=np.float64).reshape(x.shape)


def half_width(x, z):
    x, z = np.broadcast_arrays(x, z)
    c = np.stack([((x - _SX) / .01).ravel(), ((np.maximum(z, .30) - _SZ) / .01).ravel()])
    return map_coordinates(_WIDE, c, order=3, prefilter=False, mode='nearest').reshape(x.shape)


def lift(frame, pixels, depth=0., fn=None, signed=False):
    """Points of a frame carried back on to the skin, `depth` below it, given on the left side."""
    p = np.array(pixels, float)
    fn = fn or skin
    e, rt, up, fw = pose(frame)
    d = ((p[:, :1] - CU) * rt - (p[:, 1:] - CV) * up) / _F + fw
    d /= np.linalg.norm(d, axis=1)[:, None]
    t = np.full(len(p), np.linalg.norm(e) - 2.6)
    for _ in range(500):
        q = e + d * t[:, None]
        t = t + np.clip((fn(q[:, 0], q[:, 1], q[:, 2]) + depth) * .6, -.02, .03)
    q = e + d * t[:, None]
    return q if signed else np.stack([q[:, 0], np.abs(q[:, 1]), q[:, 2]], 1)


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


def side_px(pts, frame=8):
    """A side outline in (x, z) from pixels of the side-on frame."""
    q = lift(frame, pts)
    return [(float(a), float(b)) for a, b in q[:, [0, 2]]]


def yz_px(pts, frame):
    """A front or rear outline in (y, z); points on the middle line are pushed across it."""
    q = lift(frame, pts)
    return [(-.05 if abs(u - 960) < 3 else float(a), float(b)) for (u, _), (a, b) in zip(pts, q[:, [1, 2]])]


def _circle(pts):
    p = np.array(side_px(pts))
    s = np.linalg.lstsq(np.c_[2 * p, np.ones(len(p))], (p ** 2).sum(1), rcond=None)[0]
    return float(s[0]), float(np.sqrt(s[2] + s[0] ** 2 + s[1] ** 2)), float(s[1])


# Wheel arches: centre x, radius, centre z, from points round the inner edge of the cladding.
ARCHES = (_circle([(657.5, 412), (661, 388), (669, 371), (681, 357), (715, 349), (765, 349.5), (779, 357), (791, 367), (800.5, 380), (806, 395), (808, 412)]),
          _circle([(1151, 428), (1153, 408), (1160.5, 385), (1170.5, 366), (1200, 351.5), (1230, 349.5), (1258, 350.5), (1283, 367), (1292, 382), (1297, 398), (1299, 422)]))
ARCH_F = [(648.5, 418), (651, 395), (655, 380), (662, 365), (670, 354), (680, 346), (692, 341.5), (710, 339), (740, 337.5), (765, 337.7), (775, 340), (785, 345), (800, 361), (809, 374), (815, 390), (819, 405), (821.5, 430)]
ARCH_R = [(1140.6, 434), (1143, 410), (1150, 389), (1158, 374), (1166, 361), (1180, 350), (1203, 344), (1220, 341), (1250, 339.5), (1265, 340), (1278, 344), (1290, 353), (1303, 366), (1309, 380), (1313, 395), (1317, 401)]
CLAD_F = outline(arc(ARCH_F, 10) + [(821.5, 470), (640, 470), (640, 418)], .5)
CLAD_R = outline(arc(ARCH_R, 10) + [(1321, 470), (1140.6, 470)], .5)
DOOR_CLAD = [(780, 402.5), (820, 402.2), (835, 402.3), (845, 400), (860, 396.5), (900, 391), (950, 386.5), (1000, 382.5), (1020, 381), (1050, 379.3), (1072, 378.8), (1085, 380), (1100, 383.5), (1115, 388), (1125, 391), (1135, 392), (1149, 391.5), (1190, 391)]
clad_v = curve(*zip(*DOOR_CLAD))
floor_z = curve([2.1, 1.98, 1.82, 1.62, 1.0, .8, -.8, -1.0, -1.50, -1.66, -1.85], [.265, .245, .225, .215, .262, .272, .272, .262, .235, .262, .32])

# Lines along the flank, frame 8: pixel rows against pixel columns.
crease_v = curve([700, 860, 900, 960, 1015, 1100, 1200, 1240, 1400], [318, 307, 304, 300.5, 297.2, 291.4, 285, 282.5, 272])
PANEL_LOW = [(822, 435.2), (980, 433.4), (1140, 431.6)]
_sill = np.array(side_px(PANEL_LOW))
sill_z = curve(_sill[:, 0], _sill[:, 1])


def door_clad_sd(x, y, z):
    """The dark lower part of the doors."""
    u, v, k = shot(8, x, y, z)
    return np.maximum(np.maximum(clad_v(u) - v, np.maximum(800 - u, u - 1170)) * k, .60 - np.abs(y))


def flank(x, y, z, f):
    """Relief of the doors: the fine shoulder line, the hollow under it, and the cladding that stands proud below."""
    ay = np.abs(y)
    m = (ay > .66) & (z > .30) & (z < 1.10) & (x < 1.0) & (x > -1.55) & (np.abs(f) < .06)
    if not m.any():
        return f
    f = np.array(f)
    x, z, ay = (np.broadcast_to(a, f.shape)[m] for a in (x, z, ay))
    u, v, _ = shot(8, x, ay, z)
    w = v - crease_v(u)
    g = .0016 * sstep(-.5, 1.8, w) * sstep(30, 4, w) * sstep(870, 910, u) * (1 - .5 * sstep(1150, 1250, u))
    d = v - clad_v(u)
    span = sstep(822, 880, u) * sstep(1115, 1060, u)
    g = g + .0060 * span * sstep(-62, -30, d) * sstep(-6, -24, d)
    g = g - .0050 * sstep(-.7, .7, d) * sstep(800, 822, u) * sstep(1150, 1138, u)
    f[m] = f[m] + g
    return f


FOLD_F = np.array([(690, 325), (845, 325.5), (880, 317), (920, 305.5), (945, 297)], float)


def tent(w, wide):
    """A narrow ridge with a slightly rounded top: 1 on the line, nothing beyond `wide`."""
    return np.maximum(0, 1 - (np.sqrt(w * w + 1.4) - 1.18) / wide) ** 1.5


FLARES = [np.array(p, float) for p in ([(676, 338), (684, 332.5), (700, 327), (727, 324), (766, 323.6), (784, 331), (800, 351), (810, 372), (816, 392)],
                                         [(1161, 368), (1172, 338.6), (1195, 326), (1228, 320.7), (1262, 318), (1296, 315.6)])]


SHELF = np.array([(970, 353), (1010, 357), (1042, 355), (1100, 350), (1160, 342.5), (1210, 335.5), (1300, 323)], float)          # the edge below the lamps, frame 14


def to_line(u, v, p):
    """Distance to a traced line, in pixels."""
    d = np.full(np.shape(u), 1e9)
    for (a, b), (c, e) in zip(p[:-1], p[1:]):
        t = np.clip(((u - a) * (c - a) + (v - b) * (e - b)) / ((c - a) ** 2 + (e - b) ** 2), 0, 1)
        d = np.minimum(d, np.hypot(u - a - t * (c - a), v - b - t * (e - b)))
    return d


def folds(x, y, z, f):
    """The crisp edges the smoothed skin rounds off: across the nose, and round the flares over the wheels."""
    m = (np.abs(f) < .05) & (z > .40) & (z < 1.0) & ((np.abs(y) > .60) | (np.abs(x) > 1.45))
    if not m.any():
        return f
    f = np.array(f)
    x, z, y = (np.broadcast_to(a, f.shape)[m] for a in (x, z, y))
    g = np.zeros(len(x))
    n = (x > 1.45) & (z > .70)
    u, v, _ = shot(2, x[n], y[n], z[n])
    g[n] = .0035 * tent(v - np.interp(u, *FOLD_F.T), 10) * sstep(945, 915, u)
    n = (x < -1.45) & (z > .72)
    u, v, _ = shot(14, x[n], y[n], z[n])
    g[n] = .0045 * np.maximum(0, 1 - (np.sqrt(to_line(u, v, SHELF) ** 2 + 1.4) - 1.18) / 13) * sstep(975, 1000, u)
    n = np.abs(y) > .60
    u, v, _ = shot(8, x[n], y[n], z[n])
    for p in FLARES:
        d = to_line(u, v, p)
        ends = sstep(0, 14, np.hypot(u - p[0, 0], v - p[0, 1])) * sstep(0, 14, np.hypot(u - p[-1, 0], v - p[-1, 1]))
        g[n] += .0042 * np.maximum(0, 1 - (np.sqrt(d * d + 1.4) - 1.18) / 13) * ends
    f[m] = f[m] - g
    return f


def lower_outer(x, y, z):
    """The complete skin, without lamp, grille or plate recesses."""
    ay = np.abs(y)
    f = skin(x, y, z)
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


def region(frame, pts, r, where, square=True):
    """An outline traced in a frame as a signed distance, kept to the points where `where` (x, |y|, z) is negative."""
    q = outline(pts, r)

    def sd(x, y, z):
        x, y, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
        g = np.array(where(x, np.abs(y), z), float).reshape(x.shape)
        m = g < .02
        if m.any():
            a = to_skin(x[m], y[m], z[m]) if square else (x[m], y[m], z[m])
            u, v, k = shot(frame, *a)
            g[m] = np.maximum(g[m], rounded(u, v, *q) * k)
        return g
    return sd


# --- Front, traced on frame 2 (30 degrees off the nose) and frame 35 (nose on). ---
_front = lambda x, ay, z: 1.40 - x
_lamp = lambda x, ay, z: np.maximum(1.40 - x, .30 - ay)
PANEL_F = arc([(690, 294.2), (745.5, 296.6), (800, 297), (845.5, 296.8), (870, 292.8), (890, 289.4), (920, 285.8), (946.5, 282.2)], 14) + [(943.6, 291.6), (939.6, 296.2), (930, 299.4), (921.4, 302), (918.8, 292.4)] + arc([(916, 292.6), (890, 295.7), (850, 300.4), (820, 301.3), (790, 301.4), (731, 301.4), (690, 299)], 14)
LAMP = [(844, 297), (870, 293), (890, 289.6), (920, 286), (945.6, 282.6), (943, 291.4), (939.2, 295.8), (930, 298.9), (921.8, 301.3), (919.2, 292), (890, 295.2), (846, 300.2)]
DRL = [(847.6, 297.4), (870, 294), (890, 290.8), (920, 287.4), (938.6, 285.2), (939.6, 287.4), (937.6, 290), (930.4, 291.4), (919.6, 291.6), (890, 294.8), (850, 299.6)]
BRANCH = [(921.6, 292.2), (929.6, 291.8), (935, 296.2), (929.4, 299)]
_nose = lambda pts: [(1920 - a, b) for a, b in pts] if pts[0][0] < 960 else pts
POD = [(1092, 325), (1094.5, 321.6), (1100, 320.4), (1129, 320.2), (1134, 322.6), (1136.6, 328), (1137.2, 340), (1136.4, 370), (1135.4, 388.6), (1127, 389.8), (1111, 370), (1096, 349)]
POD_IN = [(1099, 324), (1129, 323), (1132.4, 326), (1134, 332), (1133.8, 387), (1128, 387.6), (1101, 350), (1098, 338)]
GRILLE = [(930, 364.8), (1060, 364.8)] + arc([(1064, 365.4), (1072, 370), (1080, 377), (1087, 387), (1093.4, 399.4)], 8) + [(1086.2, 415.8), (930, 416)]
OPEN_LOW = [(930, 391.5), (1027.6, 391.5), (1027.6, 414.8), (930, 414.8)]
SLOT = [(964, 419), (1027.6, 419), (1022.4, 424), (964, 424)]
DARK_F = [(930, 416), (1086.2, 415.8), (1110, 412), (1141, 407.3), (1170, 402), (1170, 480), (930, 480)]
STRIP_F = [(930, 416.5), (1086.6, 416.2), (1110, 412.4), (1141, 407.7), (1160, 404.5), (1160, 407.5), (1141, 412.6), (1092, 425), (930, 425.4)]
SKID_F = [(930, 431), (1076, 431), (1076.6, 445.6), (930, 446.8)]
LID_LINE = [(921, 297), (999, 297), (994, 327.4), (926, 327.4)]
HEAD = [(1110, 326), (1124, 325.6), (1129, 330.6), (1131.6, 342.6), (1103.6, 342.6)]
HEAD_AT, FOG_AT = (1118, 333.5), (1121, 351)
panel_sd = region(2, PANEL_F, .5, _front)
headlamp_sd = region(2, LAMP, .4, _lamp)
_d, _b = region(2, DRL, .4, _lamp, False), region(2, BRANCH, .3, _lamp, False)
drl_sd = _d
cells_sd = _b
pod_sd = region(35, POD, 1.2, _front)
pod_in_sd = region(35, POD_IN, 1.2, _front)
grille_sd = region(35, GRILLE, .8, _front)
open_low_sd = region(35, OPEN_LOW, .8, _front)
slot_sd = region(35, SLOT, .5, lambda x, ay, z: np.maximum(1.40 - x, .012 - ay))
dark_front_sd = region(35, DARK_F, .5, _front)
strip_sd = region(35, STRIP_F, .3, _front)
skid_sd = region(35, SKID_F, .5, _front)
lid_line_sd = region(35, LID_LINE, .8, _front)
head_sd = region(35, HEAD, 1.0, lambda x, ay, z: np.maximum(1.40 - x, .40 - ay), False)

# --- Rear, traced on frames 14 (30 degrees off the tail) and 17 (tail on; the car's left is on the picture's left). ---
_rear = lambda x, ay, z: x + 1.20
_out = lambda x, ay, z: np.maximum(x + 1.20, .30 - ay)
FOOT = [(800, 180), (800, 262), (811, 283), (819, 289), (850, 300), (866, 305.4), (880, 309), (900, 312), (930, 313.6), (990, 314), (990, 180)]
TAIL = arc([(960.6, 321.6), (963, 317.2), (967, 315.4), (980, 315), (994, 313.8), (1004, 310.6), (1013.6, 308.4), (1022, 309.6), (1044.4, 313.9), (1062, 317.6), (1078, 319.4)], 14) + [(1078, 336.8), (1068, 337.6)] + arc([(1062, 345), (1056, 351), (1050, 353.6), (1038.9, 354.2), (1020, 353.8), (1010, 352.8), (1004.6, 350.4), (1000, 344.4), (992, 336.6), (983, 332), (972, 327.4), (962, 323.8)], 14)
BAND = [(842, 320), (850, 322.2), (862, 325.4), (880, 326.6), (990, 327.2), (990, 343), (850, 342), (842, 350)]
UNIT_C = [(1007.8, 342), (1034.4, 341.2), (1035, 347.8), (1016.6, 348)]
REFLECT = [(1019.8, 417.6), (1024, 414), (1030.5, 411.2), (1045, 410.2), (1064.6, 409.9), (1059.6, 416.6)]
DARK_R = [(1016.7, 419.4), (1022, 414), (1030.5, 410.4), (1051.7, 409), (1116.7, 401.4), (1155.5, 397), (1250, 385.5), (1300, 379), (1300, 520), (955, 520), (955, 440), (973.6, 419.4), (995.8, 433.3), (1002.8, 434.7)]
TRAY = [(1068, 411), (1116.7, 404), (1155.5, 399.6), (1250, 388), (1300, 381), (1300, 419), (1240, 429), (1228, 430.6), (1094.4, 444.4), (1086, 438.9)]
SKID_R = [(1063.9, 454), (1155, 441.6), (1248.6, 429), (1300, 421), (1300, 456), (1250, 461), (1150, 477), (1033, 493), (1040, 480)]
VENT = [(995, 433.6), (1001.6, 434.6), (1008.6, 456), (1005.4, 458)]
LOW_LAMP = [(938, 470), (990, 470), (990, 484), (946, 484)]
_foot = region(17, FOOT, 1.2, lambda x, ay, z: np.maximum(x + 1.20, 1.0 - z))
tail_sd = region(14, TAIL, .5, _out)
band_sd = region(17, BAND, .5, _rear)
unit_clear_sd = region(14, UNIT_C, .6, lambda x, ay, z: np.maximum(x + 1.35, .40 - ay), False)
unit_red_sd = region(14, REFLECT, .5, lambda x, ay, z: np.maximum(x + 1.35, .35 - ay), False)      # the reflector at the foot of the tailgate
reflect_sd = region(14, REFLECT, .5, lambda x, ay, z: np.maximum(x + 1.35, .35 - ay))
dark_rear_sd = region(14, DARK_R, .6, _rear)
tray_sd = region(14, TRAY, .8, _rear)
skid_rear_sd = region(14, SKID_R, 1.0, _rear)
vent_sd = region(14, VENT, .4, _out)
low_lamp_sd = region(17, LOW_LAMP, 1.0, _rear)

_G = lift(14, [(1008, 289), (1013.9, 308.3), (1024, 317), (1033, 325), (1036, 333), (1038.9, 354.2), (1044.4, 366.7), (1049.4, 391.7), (1051.2, 406)])
_g = _G[:, 1:][np.argsort(_G[:, 2])]
gate_y = curve(np.r_[.45, _g[:, 1]], np.r_[_g[0, 0] - .02, _g[:, 0]])
_edge = curve([200, 268, 275, 289, 308.3, 317, 325, 333, 354.2, 366.7, 391.7, 406, 440], [900, 940, 1003, 1008, 1013.9, 1024, 1033, 1036.4, 1038.9, 1044.4, 1049.4, 1051.2, 1053])


def gate_side(x, y, z):
    """Beyond the tailgate's side edge (positive): the line traced on frame 14. Above the lamp the side-on cut takes over."""
    x, y, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
    s = np.array((np.abs(y) - gate_y(z)) * .80, float)
    m = x < -1.15
    if m.any():
        u, v, k = shot(14, x[m], y[m], z[m])
        s[m] = (_edge(v) - u) * k
    return s


GATE_LOW = float(lift(17, [(900, 412)])[0, 2])
_X = np.array(side_px([(1277, 253), (1270, 246), (1255, 229), (1240, 213), (1230, 201.5), (1223, 193.5)]))
_x = _X[np.argsort(_X[:, 1])]
ROOF_CUT = float(lift(17, [(955, 216)])[0, 0])            # the gap across the roof ahead of the spoiler
gate_x = curve(np.r_[.3, _x[:, 1], _x[-1, 1] + .02, 1.7], np.r_[_x[0, 0] - .01, _x[:, 0], ROOF_CUT, ROOF_CUT])

# --- Sides, traced on frame 8 (side on). ---
BELT = [(760, 262), (763, 264.4), (770, 269), (780, 274), (790, 278), (800, 280.6), (815, 283.4), (830, 284), (860, 282), (900, 279.2), (950, 276.6), (1030, 273.8), (1100, 269.6), (1170, 267), (1190, 266), (1200, 262), (1212, 253), (1222, 248), (1230, 247.2), (1262, 247), (1290, 249)]
BLACK_TOP = outline(arc(BELT, 14) + [(1345, 252), (1345, 120), (760, 120)], .3)
_TOP_F = arc([(842, 274), (848, 260.5), (870, 243), (890, 230), (912, 215.6), (930, 206), (948, 199.4), (966, 196.6), (990, 196), (1022, 196.6)], 12)
FRONT_WINDOW = outline(side_px(_TOP_F + [(1011.4, 266.4)]), .006)
REAR_WINDOW = outline(side_px([(1049, 263.8)] + arc([(1055.4, 195.4), (1080, 195.6), (1110, 197), (1132, 199), (1148, 202.4), (1160, 208), (1168.4, 216), (1174, 228), (1177, 245), (1177.4, 257.6)], 12)), .006)
DARK_PANE = outline(side_px([(1199, 226), (1206, 221), (1216, 233), (1217.6, 240), (1211, 247), (1206, 245)]), .003)       # the rear door's handle sits here
DLO = outline(side_px([(822, 280.4)] + BELT[7:14] + [(1186, 262.6), (1196, 252), (1194, 232), (1180, 212), (1160, 201), (1130, 194.6), (1080, 191.6), (1020, 191.4), (960, 192), (930, 200), (880, 228.6), (846, 252.6)]), .004)
_B = side_px([(1020, 434), (1018, 425), (1016, 412), (1016.5, 400), (1019.5, 385), (1021, 368), (1020, 350), (1020.5, 325), (1024, 300), (1028, 285), (1031, 272), (1035, 242), (1038.4, 215), (1041.8, 187.6)])
FRONT_DOOR = outline(_B + side_px(arc([(1022, 187.8), (980, 188.2), (955, 190), (930, 196), (900, 211.6), (870, 230.6), (845, 248), (829, 262), (825, 273), (823.5, 283), (820, 297), (817, 315), (815, 335), (815, 352), (816, 372), (818, 395), (820.5, 415), (822.4, 434.6)], 16)), .004)
REAR_DOOR = outline(_B[::-1] + side_px(arc([(1140.4, 431.6), (1143, 410), (1150, 389), (1158, 374), (1166, 361), (1180, 350), (1203, 344), (1209, 325), (1214, 305), (1216.5, 285), (1216, 270), (1213, 255), (1207, 240), (1199, 225), (1188, 211), (1170, 201.6), (1140, 194), (1100, 190), (1060, 188)], 16)), .004)
_HF, _HR = lift(8, [(990, 304.5), (1208.6, 234)])
HANDLES = ((float(_HF[0]), float(_HF[2])),)
HANDLE_REAR = (float(_HR[0]), float(_HR[2]))
SIDE_ONLY = .40


def black_top_sd(x, y, z):
    """The black upper body: above the waistline seen from the side, and round the rear window seen from behind."""
    u, v, k = shot(8, x, np.maximum(np.abs(y), .5), z)
    side = np.maximum(np.maximum(rounded(u, v, *BLACK_TOP) * k, x - cowl_x(np.abs(y)) - .003), -1.62 - x)
    return np.minimum(side, _foot(x, y, z))


# Bonnet's rear edge; windscreen's side edge and header, on frame 35.
_cowl = curve([0, .15, .318, .393, .512, .60, .683, .727, .80], [1.165, 1.156, 1.121, 1.104, 1.059, 1.024, .990, .945, .890])            # points from frames 2, 5 and 8
_E = lift(35, [(1084.6, 250), (1079, 232), (1073.4, 214), (1067, 196), (1062.6, 184)])
_e = _E[np.argsort(_E[:, 2])]
_fit = np.polyfit(_e[:, 2], _e[:, 1], 1)
_R = lift(35, [(961, 175.6), (990, 175.8), (1020, 176.4), (1050, 178)])
_rf = np.polyfit(_R[:, 1] ** 2, _R[:, 0], 1)


def pillar_y(z):
    """The windscreen's edge against the A-pillar."""
    return _fit[0] * z + _fit[1]


def cowl_x(y):
    return _cowl(np.abs(y))


def roof_front(y):
    return _rf[1] + _rf[0] * y * y


def side_cut(x, y, z, outline):
    pts, r = outline
    x, y, z = np.broadcast_arrays(x, y, z)
    f = np.asarray(SIDE_ONLY - np.abs(y), float).reshape(np.shape(y))
    near = f < .02            # only the sides need the full sum
    if near.any():
        f[near] = np.maximum(rounded(x[near], z[near], pts, r), f[near])
    return f


def screen_edge(x, y, z):
    """The windscreen and its black cowl, out to the pillars."""
    f = np.maximum((np.abs(y) - pillar_y(z)) * .92, np.maximum((x - cowl_x(y)) * .75, (roof_front(y) - x) * .95))
    return np.maximum(f, 1.0 - z)


def screen_cut(x, y, z):
    f = smax((np.abs(y) - pillar_y(z) + .034) * .92, np.maximum(x - (cowl_x(y) - .115), roof_front(y) + .050 - x), .03)
    return np.maximum(f, 1.0 - z)


GLASS_R = arc([(990, 247.4), (880, 249), (866, 250.6), (859.6, 257), (857.6, 268), (856.6, 280), (857, 290), (862, 296), (876, 300), (900, 303), (990, 304.6)], 12)
GLASS_E = [(990, 241), (862, 243), (845, 251), (836, 266), (829, 286), (850, 296.6), (880, 305.6), (900, 308.6), (990, 310.4)]
_pane, _pane_e = (region(17, p, r, lambda x, ay, z: np.maximum(np.maximum(x + 1.35, 1.03 - z), z - 1.415), False) for p, r in ((GLASS_R, 1.), (GLASS_E, 3.)))


def backlight_edge(x, y, z):
    return _pane_e(x, y, z)


def backlight_cut(x, y, z):
    return _pane(x, y, z)


def windows(x, y, z):
    w = np.minimum(side_cut(x, y, z, FRONT_WINDOW), side_cut(x, y, z, REAR_WINDOW))
    return np.minimum(w, np.minimum(screen_cut(x, y, z), backlight_cut(x, y, z)))


def side_windows(x, y, z):
    return np.minimum(side_cut(x, y, z, FRONT_WINDOW), side_cut(x, y, z, REAR_WINDOW))


def outer(x, y, z):
    """The skin without recesses, for placing lenses that sit flush."""
    return lower_outer(x, y, z)


def clad_sd(x, y, z):
    """The dark wheel-arch cladding."""
    u, v, k = shot(8, x, y, z)
    return np.maximum(np.minimum(rounded(u, v, *CLAD_F), rounded(u, v, *CLAD_R)) * k, .60 - np.abs(y))


SUNROOF = (.12, -.37, .400)           # front, rear, half width of the glass panel, frames 8 and 17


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
    return np.stack([p[:, 0] + c + .10 * p[:, 1] ** 2, p[:, 1]], 1), np.array([c, 0.])


def grille_depth(v):
    """How far the grille lies behind the skin: it slopes in from the top edge and comes back out to the lower lip."""
    return float(np.interp(v, [364, 374, 399, 416], [.004, .012, .036, .006]))


def recess(f, region, depth, k=.004):
    return smax(f, -np.maximum(region, -(f + depth)), k)


def solid(x, y, z):
    ay = np.abs(y)
    f = lower_outer(x, y, z)
    f = folds(x, y, z, flank(x, y, z, f))
    near = np.broadcast_to(np.abs(f) < .12, np.broadcast(x, y, z).shape)
    X, Y, Z = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
    f = np.array(np.broadcast_to(f, X.shape), float)
    f0 = f.copy()

    def dig(m, fn, depth, k=.004):
        m = m & near
        if m.any():
            f[m] = recess(f[m], fn(X[m], Y[m], Z[m]), depth, k)
    nose, tail, flankm = X > 1.33, X < -1.33, np.abs(Y) > .55
    m = near & flankm & (Z < .84)
    if m.any():       # the cladding stands a little proud, with a crisp edge
        f[m] = f[m] - .0035 * sstep(.0012, -.0012, clad_sd(X[m], Y[m], Z[m]))
    dig(nose & (Z > .82), panel_sd, .006, .002)
    dig(nose & (Z > .60) & (Z < 1.0), lambda a, b, c: np.abs(lid_line_sd(a, b, c)) - .0014, .004, .002)
    m = nose & near & (Z < .90) & (np.abs(Y) > .40)
    if m.any():       # the pod: painted walls that slope in to the dark lamp panel
        q = (X[m], Y[m], Z[m])
        f[m] = smax(f[m], -np.maximum(pod_sd(*q), -(f[m] + .034 * sstep(.030, .0, pod_in_sd(*q)))), .004)
    m = nose & near & (Z < .80) & (Z > .40)
    if m.any():
        v = shot(35, X[m], Y[m], Z[m])[1]
        f[m] = smax(f[m], -np.maximum(grille_sd(X[m], Y[m], Z[m]), -(f[m] + np.interp(v, [364, 374, 399, 416], [.004, .012, .036, .006]))), .003)
    dig(nose & (Z < .70), open_low_sd, .070, .004)
    dig(nose & (Z < .60), slot_sd, .030, .003)
    dig(nose & (Z < .60), dark_front_sd, .0025, .002)
    dig(nose & (Z < .50), lambda a, b, c: np.maximum(dark_front_sd(a, b, c), -np.minimum(strip_sd(a, b, c), skid_sd(a, b, c))), .007, .003)
    dig(tail & (Z > .80), tail_sd, .009, .003)
    dig(tail & (Z > .80), band_sd, .009, .003)
    dig(tail & (Z < .85), dark_rear_sd, .0030, .002)
    dig(tail & (Z < .85), tray_sd, .022, .008)
    dig(tail & (Z < .70), lambda a, b, c: np.maximum(np.maximum(dark_rear_sd(a, b, c), -skid_rear_sd(a, b, c)), -tray_sd(a, b, c) - .004), .006, .003)
    dig(tail & (Z < .75), low_lamp_sd, .006, .003)
    dig(tail & (Z < .85), reflect_sd, .006, .002)
    dig(tail & (Z < .70), vent_sd, .020, .003)
    for hx, hz in HANDLES:            # an oval bowl behind the front door's bar
        t = z - hz + .05 * (x - hx)
        q = np.sqrt(((x - hx) / .116) ** 2 + (t / .064) ** 2)
        f = f + np.where(ay > .5, .0140 * sstep(1.0, .66, q), 0)
    f = recess(f, side_cut(x, y, z, DARK_PANE), .024, .003)
    f = recess(f, side_cut(x, y, z, DLO), .003, .003)
    f = recess(f, screen_edge(x, y, z), .003, .003)
    f = recess(f, backlight_edge(x, y, z), .003, .003)
    return f


def door_region(x, y, z, outline, sign):
    reach = .085 + .060 * sstep(1.33, 1.44, z)
    return np.maximum(rounded(x, z, *outline), half_width(x, z) - reach - sign * y)


DOORS = {"Door FL": (FRONT_DOOR, 1), "Door FR": (FRONT_DOOR, -1),
         "Door RL": (REAR_DOOR, 1), "Door RR": (REAR_DOOR, -1)}


# The bonnet's shut line: along the top of the black bar and the lamps, over the wing and up to the screen.
_N = lift(2, [(765, 296), (790, 296.2), (820, 296.4), (845, 296.2), (870, 292.2), (890, 288.8), (910, 286.3), (930, 283.6), (945, 281.8)], signed=True)
_L = lift(8, [(690, 291), (700, 290), (715, 288.7), (730, 287.5), (745, 286.3), (757, 285.2), (763, 283.4), (770, 277.5)])
_N = _N[_N[:, 1] > .01]
_half = [(float(_N[0, 0]) + .001, 0.)] + [(float(a), float(b)) for a, b in np.r_[_N, _L][:, :2]]
_BONNET = _half + [(float(cowl_x(b)) + .003, b) for b in (.64, .60, .512, .45, .393, .318, .23, .15, .08, 0.)]
_BONNET = np.array(_BONNET + [(a, -b) for a, b in _BONNET[::-1][1:-1]])
BONNET_LOW = float(np.min(_N[:, 2])) - .05


def bonnet_region(x, y, z):
    # The front edge is undercut, so the bonnet can swing up and forward off its shut line.
    back = .34 * np.clip(-lower_outer(x, y, z), 0, .05) * sstep(1.45, 1.70, x)
    # Only the panel itself: the lamp bowls beneath its edge stay with the body.
    return np.maximum(np.maximum(sd_poly(x + back, y, _BONNET), BONNET_LOW - z), -lower_outer(x, y, z) - .034)


def tailgate_region(x, y, z):
    ay = np.abs(y)
    r = smax(gate_side(x, y, z), GATE_LOW + .10 * np.maximum(ay - .35, 0) ** 1.5 - z, .06)
    # Behind the roof's cross member the opening keeps clear of the header; only the side cuts run further forward.
    front = np.minimum(gate_x(z), ROOF_CUT + 9 * sstep(.52, .64, ay))
    return np.maximum(r, (x - front) * .80)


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
        s = smax(s, LID_GAP - region(x, y, z), .006)
    return s


def lid(name):
    return lambda x, y, z: smax(shell(x, y, z), LIDS[name](x, y, z) + LID_GAP, .006)


def door(name):
    outline, sign = DOORS[name]
    return lambda x, y, z: smax(shell(x, y, z), door_region(x, y, z, outline, sign) + GAP, EDGE)


_SF, _SR = np.array(side_px([(676, 303), (710, 337)])), np.array(side_px([(1297, 303), (1290, 352)]))


def _line(p, x, z):
    """Signed distance from the straight line through two side-view points."""
    d = (p[1] - p[0]) / np.linalg.norm(p[1] - p[0])
    return (z - p[0, 1]) * d[0] - (x - p[0, 0]) * d[1]


def seam_front(x, z):
    """From the lamp's outer corner down to the wheel arch."""
    return _line(_SF, x, z)


def seam_rear(x, z):
    """From the tail lamp down to the rear arch."""
    return _line(_SR, x, z)


def outline_points(half, step=.012, r=.020):
    """Points right round a symmetric front outline, following its rounded edge."""
    from skimage.measure import find_contours
    ys, zs = np.arange(-.80, .801, .004), np.arange(.20, .90, .004)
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
