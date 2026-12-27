"""Signed-distance description of the Tata Nexon (petrol, 2023 face-lift).

Units are metres. +x points forward, +y to the car's left, +z up and the
ground is z = 0. The middle of the wheelbase sits at x = 0. Every function
accepts broadcastable NumPy arrays, so the same field drives marching cubes,
surface anchors for trim placement and the ground shadow.

Published figures: 3.995 m long, 1.804 m wide, 1.620 m tall, 2.498 m wheelbase on 215/60 R16 tyres.
The skin (skin.npz) was carved from the outlines of the maker's 36-frame turntable pictures, and its flanks
were measured by matching the door gaps and wheel-arch edges between three of them. Lamps, doors, glass and
trim were traced on those pictures, in pixels, and are carried on to the skin through the solved cameras.
"""
from pathlib import Path

import numpy as np
from numba import njit
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import spline_filter, map_coordinates

WHEELBASE = 2.498
AXLE_X = WHEELBASE / 2
AXLES = (AXLE_X, -AXLE_X)
AXLE_Z = (.319, .319)            # loaded radii, front and rear
TRACK_Y = (.775, .775)
WHEELHOUSE = (.455, .600)        # inner walls, front and rear: the front ones leave room to steer
SHELL = 0.02
GAP = 0.0030
EDGE = 0.0035
HALF_W = 0.902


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


# --- The maker's turntable: 36 frames, ten degrees apart, frame 33 nose on. The camera's distance, sideways offset, aim
# height and elevation each vary smoothly round the circle: five Fourier terms (1, cos, sin, cos 2, sin 2) for each. ---
_F = 2310.675089
_ORBIT = np.array([[ 1.220093e+01, -3.284376e-02,  1.005828e-03,  1.303509e-02,
                    -2.069057e-04],
                   [ 1.863509e-03,  6.506776e-05, -5.402794e-02,  2.505241e-04,
                    -3.306910e-04],
                   [ 7.608181e-01, -2.258208e-02, -1.373516e-04, -1.504268e-03,
                    -1.203208e-04],
                   [ 1.048110e-01, -7.261352e-02,  1.774197e-03, -2.428155e-03,
                    -4.982372e-04]])
STEP, NOSE, CU, CV = 10., 33, 960., 324.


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


def side_px(pts, frame=6):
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
ARCHES = (_circle([(638.5, 416), (645, 388), (663.5, 368), (692, 355), (720, 354), (744, 359.6), (765.7, 372.6), (781, 392), (789.6, 414)]),
          _circle([(1146, 426), (1151.7, 400), (1167, 376), (1191, 361), (1221, 357.6), (1252, 364), (1273.5, 378), (1291, 400), (1298, 424)]))
ARCH_F = [(624.8, 416.5), (632, 379), (650.4, 354), (672, 342), (700.4, 336.5), (720, 335.9), (744, 340.4), (765.7, 349.8), (783, 365), (796, 383.5), (805.9, 411.7), (808, 427)]
ARCH_R = [(1128.7, 421), (1131.5, 401), (1139, 381), (1150, 369), (1165, 357), (1182.6, 346.5), (1204, 340), (1225.6, 338.5), (1251.7, 341.3), (1273.5, 350), (1291, 363), (1303, 379), (1309, 395.6), (1311, 402.6)]
CLAD_F = outline(arc(ARCH_F, 10) + [(808, 470), (620, 470)], .5)
CLAD_R = outline(arc(ARCH_R, 10) + [(1313, 470), (1127, 470)], .5)
floor_z = curve([2.1, 1.95, 1.80, 1.62, 1.0, .8, -.8, -1.0, -1.60, -1.80, -1.98], [.255, .235, .222, .215, .262, .285, .285, .262, .225, .262, .33])

# Lines along the flank, frame 6: pixel rows against pixel columns.
crease_v = curve([700, 780, 806, 900, 1015, 1150, 1216, 1300, 1400], [337, 331, 329, 316.5, 304, 292, 285, 278.8, 272])
ridge_v = curve([780, 822, 1000, 1107, 1150], [399.5, 399, 397.5, 395.5, 395])
INSERT = arc([(824, 409), (960, 406.8), (1098, 403.6)], 30)[:-1] + arc([(1098, 403.6), (1091, 409), (1082, 412.8), (1068, 414.8), (1040, 415.3), (900, 416.3), (842, 416.8), (832, 415), (826, 411.5)], 6)
INSERT = outline(INSERT[:-1], .8)
PANEL_LOW = [(808, 425.2), (900, 423.8), (1010, 422.3), (1129, 420.8)]
_sill = np.array(side_px(PANEL_LOW))
sill_z = curve(_sill[:, 0], _sill[:, 1])


def flank(x, y, z, f):
    """Relief of the doors: the sharp shoulder line, and the ridge with its black insert along their foot."""
    ay = np.abs(y)
    m = (ay > .70) & (z > .33) & (z < 1.12) & (x < 1.05) & (x > -1.75) & (np.abs(f) < .06)
    if not m.any():
        return f
    f = np.array(f)
    x, z, ay = (np.broadcast_to(a, f.shape)[m] for a in (x, z, ay))
    u, v, _ = shot(6, x, ay, z)
    w = v - crease_v(u)
    g = .0075 * sstep(-.6, 2.2, w) * sstep(34, 4, w) * sstep(782, 850, u) * (1 - .55 * sstep(1190, 1300, u))
    r = v - ridge_v(u)
    span = sstep(812, 828, u) * sstep(1116, 1092, u)
    g = g - .015 * sstep(-24, -1.5, r) * sstep(8.5, .5, r) * span
    q = rounded(u, v, *INSERT)
    g = g + .006 * sstep(.8, -.8, q) - .0035 * sstep(1.9, 1.0, q) * sstep(.2, 1.0, q) * sstep(3, 7, r)
    f[m] = f[m] + g
    return f


FOLD_R = np.array([(780, 343), (800, 352), (822, 361), (850, 369.5), (870, 372.2), (900, 373), (990, 373)], float)
FOLD_F = np.array([(862, 325), (872, 327), (885, 330), (905, 334), (920, 339), (930, 346)], float)


def tent(w, wide):
    """A narrow ridge with a slightly rounded top: 1 on the line, nothing beyond `wide`."""
    return np.maximum(0, 1 - (np.sqrt(w * w + 1.4) - 1.18) / wide) ** 1.5


def folds(x, y, z, f):
    """The crisp edges the smoothed skin rounds off: across the tailgate, and over the lamp pods in the front bumper."""
    m = (np.abs(f) < .05) & (z > .70) & (z < 1.0) & ((x < -1.5) | (x > 1.45))
    if not m.any():
        return f
    f = np.array(f)
    x, z, y = (np.broadcast_to(a, f.shape)[m] for a in (x, z, y))
    u, v, _ = shot(15, x, y, z)
    w = v - np.interp(u, *FOLD_R.T)
    g = np.where(x < 0, .0055 * np.maximum(0, 1 - (np.sqrt(w * w + 1.4) - 1.18) / 20) * sstep(782, 815, u), 0)
    u, v, _ = shot(0, x, y, z)
    w = v - np.interp(u, *FOLD_F.T)
    g = g - np.where(x > 0, .008 * sstep(-.5, 2.5, w) * sstep(17, 3, w) * sstep(862, 884, u) * sstep(934, 922, u), 0)
    # Rear corner, frame 12: the edge that falls from the lamp, and the lip over the pod.
    u, v, _ = shot(12, x, y, z)
    for (u0, v0), (u1, v1), h, wide in (((1013, 350), (997, 384), .0036, 9), ((1046, 380), (1015, 396.5), .0042, 8)):
        n = np.hypot(u1 - u0, v1 - v0)
        t = ((u - u0) * (u1 - u0) + (v - v0) * (v1 - v0)) / n
        w = ((u - u0) * (v1 - v0) - (v - v0) * (u1 - u0)) / n
        g = g + np.where(x < 0, h * tent(w, wide) * sstep(-4, 6, t) * sstep(n + 3, n - 8, t), 0)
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


# --- Front, traced on frame 0 (30 degrees off the nose) and frame 33 (nose on). ---
_front = lambda x, ay, z: 1.35 - x
_BAR_TOP = arc([(690, 300.5), (750, 302.3), (800, 302.4), (830, 301.8), (850, 299.6), (890, 294), (928, 288.3)], 14)
PANEL_F = _BAR_TOP + [(942.5, 303.6), (928, 308.6), (918.3, 302.2)] + arc([(912, 303.6), (880, 311.5), (850, 319), (830, 323.8), (800, 325), (750, 324.6), (690, 322.5)], 14)
LAMP = [(840, 303.6), (853, 300.4), (890, 295), (927.5, 289.6), (941.2, 303.3), (928.2, 307.6), (918.8, 300.9), (900, 302.6), (853, 308.6), (842, 309.5)]
DRL = [(847.8, 304.4), (900, 296.4), (925.5, 292.4), (927.5, 296.0), (918, 298.4), (890, 302.2), (853, 307.3)]
CELLS = [(927.6, 293.0), (939.4, 303.2), (928.6, 306.6), (919.6, 300.2)]
_POD_IN = [(918, 408), (890, 374.8), (884, 364)]
POD = [(898, 336.4)] + arc([(908, 338), (915.5, 341), (920, 346.5), (921.8, 356), (923.4, 380), (923.8, 404)], 8) + [(921.5, 409.5)] + _POD_IN
FANG = [(841.5, 377), (888, 373.6), (919.5, 409.8), (922, 413.6), (920, 415.5), (935, 420.2), (878, 425), (875.6, 423.4)]
DARK_F = arc([(680, 346.6), (742, 348.4), (800, 349.4), (812, 351), (820, 354.5), (826, 360), (833.5, 366.3)], 8) + [(884, 364), (898, 336.4)] + POD[1:-3] + [(919.5, 409.8), (888, 373.6), (841.5, 377), (875.6, 423.4), (878, 425), (935, 420.2), (950, 417), (960, 480), (680, 480)]
OPEN_UP = [(1000, 344.6), (1027, 344.6), (1038.5, 363), (930, 363), (930, 344.6)]
OPEN_LOW = [(1050.5, 389), (1070.5, 421.6), (930, 421.6), (930, 389)]
HEAD = [(901.6, 340.4), (912, 341.2), (918, 345), (920.6, 352), (921.2, 356.6), (891.8, 356.6)]
HEAD_AT, FOG_AT = (912.3, 347.5), (914, 365.2)
FOG = [(906.5, 361), (920.5, 361.4), (921.3, 369), (907, 368.6)]
front_low = curve([1.55, 1.62, 1.70, 1.80, 1.95, 2.1], [.40, .398, .396, .392, .40, .41])
panel_sd = region(0, PANEL_F, .6, _front)
headlamp_sd = region(0, LAMP, .4, lambda x, ay, z: np.maximum(1.35 - x, .30 - ay))
drl_sd = region(0, DRL, .4, lambda x, ay, z: np.maximum(1.35 - x, .30 - ay), False)
cells_sd = region(0, CELLS, .2, lambda x, ay, z: np.maximum(1.35 - x, .30 - ay), False)
pod_sd = region(0, POD, 1.2, _front)
dark_front_sd = region(0, DARK_F, .8, _front)
fang_sd = region(0, FANG, .4, _front)
head_sd = region(0, HEAD, 1.2, lambda x, ay, z: np.maximum(1.35 - x, .40 - ay), False)
open_up_sd = region(33, OPEN_UP, 2., _front)
open_low_sd = region(33, OPEN_LOW, 1.5, _front)

# --- Rear, traced on frames 12 (30 degrees off the tail) and 15 (tail on; the car's left is on the picture's left). ---
_rear = lambda x, ay, z: x + 1.35
_BAND_LOW = [(1016, 348.4), (1034, 343.6), (1049, 340.2), (1075, 337.2), (1100, 335.2), (1160, 329.6), (1230, 323.5), (1300, 317.5)]
BAND = [(1003.4, 302.2), (1004.8, 326), (995, 347.4)] + _BAND_LOW + [(1300, 190), (1003, 190)]
TAIL = [(1003.4, 302.4), (1004.8, 326), (995, 347.4), (1016, 348.4), (1034, 343.6), (1049, 340.2), (1080, 336.8), (1084, 326.6), (1100, 325.2), (1100, 320.6), (1084, 319.6), (1062, 314.4), (1046, 309.6), (1024, 304.6)]
UNIT_R = [(1012.2, 437.5), (1012.2, 404), (1018.5, 397.6), (1021.5, 405), (1023.5, 416), (1023, 424), (1020, 437)]
UNIT_C = [(1019.6, 397), (1027, 394.8), (1029.6, 404.5), (1028.2, 415), (1024.6, 420), (1022.6, 405)]
POD_R = [(1010.6, 451.4), (1010.8, 404.5)] + arc([(1012.5, 399.5), (1018, 395.4), (1026, 391), (1034, 387.6)], 8) + [(1041, 404.5), (1034, 432), (1017.5, 451.2)]
FANG_R = [(1042.5, 424), (1079, 428.6), (1050, 461), (991, 462.4), (1010.6, 453)]
DARK_R = [(1010.6, 451.4), (1010.8, 404.5)] + arc([(1012.5, 399.5), (1018, 395.4), (1026, 391), (1034, 387.6)], 8) + [(1041, 404.3), (1055, 405.8), (1090, 405.3), (1160, 398.8), (1230, 391), (1300, 380), (1300, 520), (985, 520), (991, 462.4), (1050, 461), (1079, 428.6), (1042.5, 424), (1017.5, 451.2)]
PLATE_BAY = [(990, 431.2), (880, 431.2), (853, 457.6), (838, 462.4), (990, 465)]
GROOVE = [(990, 412.2), (858, 411.4), (828, 408.4), (827, 411.6), (858, 416.8), (990, 417.6)]
band_sd = region(12, BAND, .8, _rear)
tail_sd = region(12, TAIL, .8, lambda x, ay, z: np.maximum(x + 1.35, .30 - ay))
_unit = lambda x, ay, z: np.maximum(x + 1.62, .40 - ay)
unit_red_sd = region(12, UNIT_R, .8, _unit, False)
unit_clear_sd = region(12, UNIT_C, .8, _unit, False)
pod_rear_sd = region(12, POD_R, 1.0, lambda x, ay, z: np.maximum(x + 1.35, .40 - ay))
dark_rear_sd = region(12, DARK_R, .8, _rear)
plate_bay_sd = region(15, PLATE_BAY, 1.5, _rear)
groove_sd = region(15, GROOVE, .4, _rear)

_G = lift(15, [(824.6, 316), (824.4, 330), (824.4, 343), (825, 362), (826, 380), (827.2, 396), (828, 408)])
_g = _G[:, 1:][np.argsort(_G[:, 2])]
gate_y = curve(np.r_[.45, _g[:, 1], 1.7], np.r_[_g[0, 0] - .02, _g[:, 0], _g[-1, 0]])
_over = curve([990, 1003.4, 1024, 1046, 1053, 1070], [297.6, 301.2, 303.6, 308.4, 313, 330])


def gate_side(x, y, z):
    """Beyond the tailgate's side edge (positive): an upright cut beside the lamps, then a line along their top, frame 12."""
    x, y, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
    s = (np.abs(y) - gate_y(z)) * .80
    m = (z > 1.09) & (x < -1.2) & (s > -.02)
    if m.any():
        s = np.array(s)
        u, v, k = shot(12, x[m], y[m], z[m])
        s[m] = np.minimum(s[m], (v - _over(u)) * k * .9)
    return s
GATE_LOW = float(lift(15, [(900, 430)])[0, 2])
_X = np.array(side_px([(1291, 257), (1280, 241.5), (1270, 228), (1258, 213.5), (1248, 203)]))
_x = _X[np.argsort(_X[:, 1])]
ROOF_CUT = float(lift(15, [(955, 228.6)])[0, 0])            # the gap across the roof ahead of the spoiler
gate_x = curve(np.r_[.3, _x[:, 1], 1.47, 1.7], np.r_[_x[0, 0] - .01, _x[:, 0], ROOF_CUT, ROOF_CUT])

# --- Sides, traced on frame 6 (side on). ---
BELT = [(729, 260.8), (735, 265.6), (757, 272), (775, 278), (792, 285.5), (812, 289), (835, 292), (855, 292.2), (880, 290.4), (918, 286), (1019, 274.6), (1100, 266.4), (1160, 260.2), (1210, 256.6), (1238, 256.8), (1244, 258.6), (1256, 259), (1291, 257)]
BLACK_TOP = outline(arc(BELT, 14) + [(1345, 262), (1345, 120), (729, 120)], .3)
STRIP = arc([(840, 292.6), (880, 290.6), (918, 286.2), (1019, 274.8), (1100, 266.6), (1160, 260.4), (1208, 256.8)], 14), arc([(846, 283.6), (880, 280.6), (918, 277.2), (1010, 267.8), (1100, 260.3), (1160, 255.6), (1206, 252.2)], 14)
_TOP_F = arc([(846, 281), (845, 264), (858, 247.5), (880, 233.5), (905, 220.8), (930, 211.2), (955, 204.4), (985, 199), (1013, 197.2)], 12)
FRONT_WINDOW = outline(side_px(_TOP_F + [(1004.4, 268)]), .006)
REAR_WINDOW = outline(side_px([(1037.5, 265)] + arc([(1041.5, 198), (1062, 198), (1090, 200), (1120, 204.4), (1142, 210.4), (1157, 217)], 12) + [(1155.5, 255.6)]), .006)
DARK_PANE = outline(side_px([(1159.5, 255.3), (1161, 219), (1171, 224), (1180.5, 230), (1180.5, 253.6)]), .003)
DLO = outline(side_px(BELT[3:-4] + [(1186, 231), (1168, 213), (1140, 202), (1100, 194.5), (1040, 192), (980, 194), (920, 209), (860, 238), (815, 262)]), .004)
_B = side_px([(1009, 423.5), (1008, 408), (1007.6, 401), (1009.8, 379), (1010.9, 353), (1012.4, 327), (1015.2, 305), (1018, 292), (1019.8, 276), (1022.5, 250), (1026, 222), (1030.8, 189)])
FRONT_DOOR = outline(_B + side_px(arc([(1008, 189.4), (980, 191.8), (950, 197), (920, 206), (890, 219.5), (860, 236), (830, 254.5), (814, 267), (811.5, 278), (810, 289.5), (807.4, 311.7), (806.3, 333.5), (805.9, 355), (806.7, 379), (808.7, 401), (811.2, 423.6)], 16)), .004)
REAR_DOOR = outline(_B[::-1] + side_px(arc([(1137.2, 421.4), (1138.8, 401), (1145.6, 385), (1157, 371), (1172, 360.4), (1186, 353.4), (1200.5, 348.6), (1204.4, 339), (1210, 319.6), (1214.8, 300), (1216.5, 285), (1213.5, 271.7), (1209.3, 259.8), (1202, 243), (1190, 227), (1170, 211.5), (1150, 202.5), (1120, 194.6), (1080, 190.6), (1048, 189.4)], 16)), .004)
FUEL = outline(side_px([(1224.6, 302.2), (1268.5, 302.2), (1268.5, 336.3), (1224.6, 336.3)]), .028)
_HF, _HR = lift(6, [(972.5, 309.6), (1173, 291)])
HANDLES = ((float(_HF[0]), float(_HF[2])), (float(_HR[0]), float(_HR[2])))
SIDE_ONLY = .40


def black_top_sd(x, y, z):
    """The black upper body: everything above the waistline seen from the side, behind the bonnet."""
    u, v, k = shot(6, x, np.maximum(np.abs(y), .5), z)
    return np.maximum(rounded(u, v, *BLACK_TOP) * k, x - cowl_x(np.abs(y)) - .003)


# Bonnet's rear edge; windscreen's side edge and header, on frame 33.
_cowl = curve([0, .224, .434, .505, .571, .638, .690, .735, .80], [1.325, 1.298, 1.212, 1.170, 1.127, 1.078, 1.046, 1.018, .985])            # points from frames 0, 3, 6 and 33
_E = lift(33, [(1103, 246), (1097, 232), (1090, 217), (1082, 200), (1075, 187)])
_e = _E[np.argsort(_E[:, 2])]
_fit = np.polyfit(_e[:, 2], _e[:, 1], 1)
_R = lift(33, [(961, 177.4), (990, 177.8), (1020, 179), (1050, 181), (1066, 183)])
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


GLASS_R = arc([(990, 254.6), (880, 255.6), (862, 258.5), (854, 268), (852.6, 285), (854, 298), (860, 306.5), (872, 310.6), (990, 311.6)], 12)
GLASS_E = [(990, 251), (838, 254.5), (814, 274), (807, 299), (835, 313), (862, 325), (990, 326.5)]
_pane, _pane_e = (region(15, p, r, lambda x, ay, z: np.maximum(np.maximum(x + 1.55, 1.06 - z), z - 1.392), False) for p, r in ((GLASS_R, 1.), (GLASS_E, 3.)))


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
    """The black wheel-arch cladding."""
    u, v, k = shot(6, x, y, z)
    return np.maximum(np.minimum(rounded(u, v, *CLAD_F), rounded(u, v, *CLAD_R)) * k, .62 - np.abs(y))


def insert_sd(x, y, z):
    """The black insert along the foot of the doors."""
    u, v, k = shot(6, x, y, z)
    return rounded(u, v, *INSERT) * k


SUNROOF = (.15, -.86, .405)           # front, rear, half width of the glass panel, frames 12 and 15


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
    dig(nose & (Z > .82), panel_sd, .012, .003)
    dig(nose & (Z < .85), dark_front_sd, .0035, .002)
    dig(nose & (Z < .85), pod_sd, .024, .004)
    dig(nose & (Z < .80), open_up_sd, .075, .006)
    dig(nose & (Z < .75), open_low_sd, .045, .005)
    dig(tail, band_sd, .003, .002)
    dig(tail & (Z > .85), tail_sd, .010, .003)
    dig(tail & (Z < .85), dark_rear_sd, .0035, .002)
    dig(tail & (Z < .85), pod_rear_sd, .020, .004)
    dig(tail & (Z < .80), plate_bay_sd, .008, .008)
    dig(tail & (Z < .85), groove_sd, .012, .004)
    for hx, hz in HANDLES:
        t = z - hz + .07 * (x - hx)
        q = np.sqrt(((x - hx) / .092) ** 2 + (t / .044) ** 2)
        f = f + np.where(ay > .5, .013 * sstep(1.0, .45, q), 0)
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
_N = lift(0, [(750, 301.7), (775, 301.8), (800, 301.8), (830, 301.2), (850, 299), (870, 296.2), (890, 293.4), (910, 290.4), (926, 287.9)], signed=True)
_L = lift(3, [(757, 296.8), (780, 293), (800, 290), (825, 287.4), (846, 284.9), (854, 282)])
_N = _N[_N[:, 1] > .01]
_half = [(float(_N[0, 0]) + .001, 0.)] + [(float(a), float(b)) for a, b in np.r_[_N, _L][:, :2]]
_BONNET = _half + [(float(cowl_x(b)) + .003, b) for b in (.700, .670, .638, .571, .505, .434, .33, .224, .11, 0.)]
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


_SF, _SR = np.array(side_px([(654.3, 311.7), (678, 339.3)])), np.array(side_px([(1297, 297.8), (1282, 343.5)]))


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
