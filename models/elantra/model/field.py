"""Signed-distance description of the Hyundai Elantra (sixth generation, 2019 face-lift).

Units are metres. +x points forward, +y to the car's left, +z up and the
ground is z = 0. The middle of the wheelbase sits at x = 0. Every function
accepts broadcastable NumPy arrays, so the same field drives marching cubes,
surface anchors for trim placement and the ground shadow.

Published figures: 4.620 m long, 1.800 m wide, 1.465 m tall, 2.700 m wheelbase; 17-inch
wheels with 225/45 R17 tyres. The skin (skin.npz) was carved from the outlines of the maker's 36-frame
turntable pictures; the depth of the doors, which outlines cannot show, was triangulated from marks seen in
several frames. Lamps, doors, glass and trim were traced on those pictures, in pixels, and are carried on to
the skin through the solved camera.
"""
from pathlib import Path

import numpy as np
from numba import njit
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import spline_filter, map_coordinates

WHEELBASE = 2.700
AXLE_X = WHEELBASE / 2
AXLES = (AXLE_X, -AXLE_X)
AXLE_Z = (.309, .309)            # loaded radii, front and rear
TRACK_Y = (.782, .786)
WHEELHOUSE = (.480, .620)        # inner walls, front and rear: the front ones leave room to steer
SHELL = 0.02
GAP = 0.0021
EDGE = 0.0035
HALF_W = 0.900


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


# --- The maker's turntable: one camera, the car turned ten degrees a frame. The camera stood a little nearer in some
# frames than in others, which ZOOM takes up. ---
_F, _D, _H, _P, _X0 = [1522.298564, 9.782957, 1.370524, 0.066351, -0.097218]
ANGLE = {0: 89.600, 3: 59.963, 6: 29.589, 9: -0.082, 27: -180.011, 30: 150.355, 33: 119.992}
ZOOM = {0: 0.97953, 3: 1.00879, 6: 1.00938, 9: 0.97017, 27: 1.00367, 30: 1.01035, 33: 1.00453}
CX, CY = 565.88, 212.5
_c, _s = np.cos(_P), np.sin(_P)


def shot(frame, x, y, z):
    """Where a point shows in a frame, and the metres one pixel covers there. Either side counts as the one in view."""
    a = np.radians(ANGLE[frame])
    x, y = x - _X0, np.abs(y)
    d, h = _D - x * np.cos(a) - y * np.sin(a), z - _H
    k = np.maximum(d * _c - h * _s, .5) / (_F * ZOOM[frame])
    return CX + (y * np.cos(a) - x * np.sin(a)) / k, CY - (h * _c + d * _s) / k, k


def shot_sd(frame, x, y, z, pts, r):
    u, v, k = shot(frame, x, y, z)
    return rounded(u, v, *outline(pts, r)) * k


# --- Skin: a grid of distances, 1 cm apart, for the left half. ---
_S = np.load(Path(__file__).with_name('skin.npz'))
_GRID = spline_filter(_S['f'].astype(np.float64) * _S['unit'], 3, mode='mirror')
_WIDE = spline_filter(_S['w'].astype(np.float64) * _S['unit'], 3, mode='mirror')
_SX, _SZ = float(_S['x0']), float(_S['z0'])
_ALONG = spline_filter(_S['along'].astype(np.float64), 3, mode='mirror')      # way round the car, from the middle of the nose
_FOLDS = _S['folds']


def _ramp(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def pressed(u, v):
    """The pressed folds: how far the metal stands out at u along the car and height v. Kind 0: it goes in below the line and comes back
    slowly; 1: it swells out above the line to a crisp crest; 2: a facet standing further out below the line."""
    h = np.zeros(np.shape(u))
    for a, b, mid, half, c3, c2, c1, c0, kind, size, reach, lo, hi, r in _FOLDS:
        e = 1.
        if lo > 0:
            e = e * _ramp(a - .02, a + lo, u)
        if hi > 0:
            e = e * (1 - _ramp(b - hi, b + .02, u))
        d = v - np.polyval((c3, c2, c1, c0), np.clip((u - mid) / half, -1.15, 1.15))
        up = lambda q: .5 * (q + np.sqrt(q * q + r * r))
        if kind == 0:
            q = up(-d) / reach
            k = -q * np.exp(1 - q)
        elif kind == 1:
            k = np.exp(-up(d) / reach) * (1 - _ramp(0, .16, -d))
        else:
            q = up(-d) / reach
            k = (q - .5 * (q - 1 + np.sqrt((q - 1) ** 2 + .02))) * (1 - _ramp(.25, .60, -d))
        h = h + size * e * k
    return h


def skin(x, y, z):
    x, y, z = np.broadcast_arrays(x, np.abs(y), z)
    c = np.stack([((x - _SX) / .01).ravel(), (y / .01).ravel(), ((z - _SZ) / .01).ravel()])
    f = map_coordinates(_GRID, c, order=3, prefilter=False, mode='nearest', output=np.float64)
    near = np.abs(f) < .06
    if near.any():
        u = map_coordinates(_ALONG, c[:2, near], order=3, prefilter=False, mode='nearest')
        f[near] -= pressed(u, z.ravel()[near]) * _ramp(.06, .03, np.abs(f[near]))
    return f.reshape(x.shape)


def half_width(x, z):
    x, z = np.broadcast_arrays(x, z)
    c = np.stack([((x - _SX) / .01).ravel(), ((np.maximum(z, .24) - _SZ) / .01).ravel()])
    return map_coordinates(_WIDE, c, order=3, prefilter=False, mode='nearest').reshape(x.shape)


def _ray(frame, p):
    a = np.radians(ANGLE[frame])
    f = _F * ZOOM[frame]
    r, up = (p[:, 0] - CX) / f, (CY - p[:, 1]) / f
    dt, dh = _c + up * _s, up * _c - _s           # per metre of depth: towards the car, and up

    def at(t):
        w, q, z = _D - dt * t, r * t, _H + dh * t
        return w * np.cos(a) - q * np.sin(a) + _X0, w * np.sin(a) + q * np.cos(a), z
    return at


def lift(frame, pixels, depth=0., fn=None):
    """Points of a frame carried back on to the skin, `depth` below it, given on the left side."""
    p = np.array(pixels, float)
    fn = fn or skin
    at = _ray(frame, p)
    t = np.full(len(p), _D - 3.0)
    near, at_near = np.full(len(p), 9.), t.copy()
    for _ in range(400):
        x, y, z = at(t)
        f = fn(x, y, z) + depth
        near, at_near = np.minimum(near, np.abs(f)), np.where(np.abs(f) < near, t, at_near)
        t = t + np.clip(f * .6, -.02, .03)
    x, y, z = at(np.where(np.abs(f) > .01, at_near, t))          # a mark just off the outline: the closest pass
    return np.stack([x, np.abs(y), z], 1)


def on_plane(frame, pixels, y0):
    """Points of a frame carried on to the upright plane y = y0, for parts that stand clear of the skin."""
    p = np.array(pixels, float)
    at = _ray(frame, p)
    ya, yb = at(np.zeros(len(p)))[1], at(np.ones(len(p)))[1]
    x, y, z = at((y0 - ya) / (yb - ya))
    return np.stack([x, y, z], 1)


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


def side_px(pts, frame=0):
    """A side outline in (x, z) from pixels of the side-on frame."""
    q = lift(frame, pts)
    return [(float(a), float(b)) for a, b in q[:, [0, 2]]]


def side_plane(pts, y0=.868, frame=0):
    """The same for marks near the lower edge, where the skin turns under: read on a plane instead."""
    q = on_plane(frame, pts, y0)
    return [(float(a), float(b)) for a, b in q[:, [0, 2]]]


MID = CX


def yz_px(pts, frame):
    """A front or rear outline in (y, z); points on the middle line are pushed across it."""
    q = lift(frame, pts)
    return [(-.05 if abs(u - MID) < 1.5 else float(a), float(b)) for (u, _), (a, b) in zip(pts, q[:, [1, 2]])]


def _circle(pts):
    p = np.array(side_plane(pts, .895))
    s = np.linalg.lstsq(np.c_[2 * p, np.ones(len(p))], (p ** 2).sum(1), rcond=None)[0]
    return float(s[0]), float(np.sqrt(s[2] + s[0] ** 2 + s[1] ** 2)), float(s[1])


# Wheel arches: centre x, radius, centre z, from points round their lips.
ARCHES = (_circle([(264, 287), (266, 270), (272, 256), (282, 243), (296, 232), (310, 227), (325, 226), (340, 228), (355, 234), (368, 244), (378, 258), (384, 272), (387, 286)]),
          _circle([(713.5, 280), (718, 264), (726, 251), (738, 239), (752, 231.5), (770, 229), (785, 229.5), (800, 234), (815, 243), (825, 255), (832, 270), (835, 283)]))
floor_z = curve([2.4, 2.25, 2.10, 1.95, 1.70, 1.0, .85, -.85, -1.0, -1.70, -1.90, -2.10, -2.30], [.215, .205, .190, .180, .172, .200, .218, .218, .200, .215, .235, .265, .30])


def lower_outer(x, y, z):
    """The complete skin, without lamp, grille or plate recesses."""
    ay = np.abs(y)
    f = skin(x, y, z)
    # The foot of the sills: the outlines leave a stray lip there.
    f = smax(f, ay - half_width(x, z) - .001 - .3 * sstep(.235, .27, z) - .3 * sstep(1.05, 1.12, np.abs(x)), .006)
    f = smax(f, floor_z(x) - z, .03)
    for (ax, ar, az), wall in zip(ARCHES, WHEELHOUSE):
        arch = ar - np.sqrt((x - ax) ** 2 + (z - az) ** 2)
        arch = smin(arch, ay - wall, .02)
        f = smax(f, arch, .008)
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


def poly_yz(pts, r=.006):
    q = outline(pts, r)
    return lambda y, z: rounded(np.abs(y), z, *q)


def on_frame(frame, pts, r, x_side, inner):
    """A region traced on one frame, carried to the skin; `x_side` > 0 for the nose, < 0 for the tail."""
    def sd(x, y, z):
        if (np.max(x) < 1.35) if x_side > 0 else (np.min(x) > -1.35):
            return np.broadcast_to(np.abs(np.asarray(x) - x_side * 1.40) + .02, np.broadcast(x, y, z).shape).copy()
        return np.maximum(shot_sd(frame, *to_skin(x, y, z), pts, r), inner - np.abs(y))
    return sd


# --- Front, traced on frames 9 (nose on) and 6 (three-quarter). ---
LAMP = [(396, 254.6), (404, 250.2), (420, 245.2), (440, 239), (460, 233), (480, 227), (500, 221.3), (526, 215.8), (522, 226), (514, 240), (508.5, 251), (502, 253.4), (470, 255.2), (440, 256.6), (420, 257), (396, 256.6)]
DRL_BAR = [(401, 253.6), (423, 246.3), (447, 239.2), (470, 232.4), (490, 226.8), (511, 221.8), (509.5, 225.6), (489, 230.5), (470, 235.7), (447, 242.2), (424, 249.4), (419, 253.2)]      # the bright line above the lenses
DRL_IN = [(505.4, 226.4), (509.6, 225.4), (498.6, 249.8), (494, 250.2)]                                    # and the two upright bands beside them
DRL_OUT = [(513, 224.6), (523, 221.2), (508.6, 248.8), (501.8, 250.4)]
UNITS = [(440.5, 247.6), (456, 246.4), (474.5, 244.6), (493, 242.2)]
GRILLE = [(CX, 244.8), (636, 245), (645.5, 247), (630, 254.6), (660, 257.6), (676.3, 269.5), (650, 290.6), (641, 298), (628, 319.3), (CX, 319.3)]
FOG = [(480, 300.6), (505.4, 275.2), (510.4, 320.8), (505.5, 320.6)]                                       # the black corner with the fog lamp
FOG_LENS = [(483, 300.4), (497.8, 285), (499.4, 313)]
LIP_BLACK = [(CX, 319.6), (640, 315.6), (650, 316.6), (685, 322.3), (712, 315.2), (719, 309), (722, 311), (718, 318.5), (686, 327.2), (648, 321.6), (CX, 321.8)]      # the black line under grille and corners
LIP_LOW = [(CX + 2, 327.2), (645, 326.6), (686, 333), (720, 325.6)]                                        # everything below this is black

lamp_sd = on_frame(6, LAMP, .8, 1, .30)
fog_sd = on_frame(6, FOG, .8, 1, .40)
fog_lens_sd = on_frame(6, FOG_LENS, .8, 1, .40)
GRILLE_YZ, LIP_YZ = (yz_px(p, 9) for p in (GRILLE, LIP_BLACK))
grille_sd, lip_sd = poly_yz(GRILLE_YZ, .003), poly_yz(LIP_YZ, .001)
_low = lift(9, LIP_LOW)
low_z = curve(_low[:, 1], _low[:, 2])


def headlamp_sd(x, y, z):
    return np.maximum(lamp_sd(x, y, z), .0045 - sd_poly(x, y, _BONNET))        # clear of the bonnet's edge


# --- Rear, traced on frames 27 (straight on, right half mirrored) and 30 (three-quarter). ---
_m = lambda pts: [(2 * CX - u if u != CX else CX, v) for u, v in pts]
TAIL = [(584.5, 189.2), (602, 185.5), (633, 182), (657, 187), (690, 193.5), (724, 200.5), (724.8, 204), (719, 209.2), (690, 209.6), (667.3, 209.4), (672, 220), (630, 219.6), (613, 215.2), (597, 208.6), (588, 198)]
TAIL_RED = [(626, 191.4), (660, 193), (690, 200), (708, 206.4), (690, 207.8), (614, 207.8)]
TAIL_PALE = [(587, 191.2), (604, 188.6), (623, 190.4), (612, 204.4), (597, 200.5)]                         # the smoked outer end, with thin red bars
TAIL_TIP = [(668, 192.6), (690, 196.6), (721, 202.2), (715, 205.6), (690, 199.4)]                          # pale wedge towards the middle
TAIL_CLEAR = [(631, 209.8), (664.5, 209.8), (668.6, 218), (637, 218)]
WEDGE = [(608.5, 310), (626, 293.2), (634, 290.4), (704, 290.2), (704.5, 310)]                             # black corner of the rear bumper
FOG_RED = [(623.5, 306.8), (635, 296.2), (642, 294.4), (639.6, 301.4), (663.5, 303.2), (697, 304), (701.5, 307.2)]
REVERSE = [(640.4, 300), (644.6, 294.6), (668, 294.4), (663.2, 301.6)]
PLATE_RECESS = _m([(CX, 266.4), (617, 266.4), (628, 268.4), (651, 282.4), (659.4, 288.2), (651, 297), (645, 302), (636, 303.4), (CX, 303.8)])
BLACK_REAR = _m([(CX, 266), (618, 266), (629, 268), (650.5, 281.4), (659.4, 288), (686, 286.7), (686, 306.4), (650, 308.4), (CX, 309)])
tail_all = on_frame(30, TAIL, .8, -1, .28)
wedge_sd = on_frame(30, WEDGE, .8, -1, .40)
fogr_sd, reverse_sd = on_frame(30, FOG_RED, .5, -1, .40), on_frame(30, REVERSE, .4, -1, .40)
RECESS_YZ, BLACK_YZ = yz_px(PLATE_RECESS, 27), yz_px(BLACK_REAR, 27)
recess_sd, black_sd = poly_yz(RECESS_YZ, .004), poly_yz(BLACK_YZ, .003)

# The boot lid's shut line, from the deck beside the rear window down past the lamps and round under the badge.
LID = _m([(CX, 250.4), (600, 250.3), (640, 249.4), (650, 248.8), (657, 247.2), (663.5, 243.3), (668.5, 237.3), (673, 229), (677, 219), (680, 208.5), (682.5, 199), (685.6, 187), (686.2, 176)])
LID_YZ = yz_px(LID, 27)
_ly = LID_YZ[-1][0]
LID_YZ = LID_YZ + [(_ly - .002, 1.075), (_ly - .012, 1.10), (_ly - .030, 1.14), (_ly - .040, 1.20), (-.05, 1.20)]
gate_sd = lambda y, z: sd_poly(np.abs(y), z, np.array(LID_YZ))
GATE_LOW = min(p[1] for p in LID_YZ)


def tail_sd(x, y, z):
    if np.min(x) > -1.35:
        return np.broadcast_to(np.asarray(x) + 1.42, np.broadcast(x, y, z).shape).copy()
    return tail_all(x, y, z)


# --- Sides, traced on frame 0 (side on). ---
_TOP = [(600, 112.6), (580, 113), (560, 114.5), (540, 117), (520, 120.5), (500, 126.5), (480, 134.8), (460, 143.4), (440, 153), (420, 163.6), (411.5, 168)]
_FRONT = arc([(409.5, 171), (406, 179), (402.5, 188), (400, 197), (397.5, 209), (396.5, 222), (396, 235), (397, 247), (399, 259), (401.5, 272), (404, 284)], 10) + [(405.5, 291.8)]
_BPX = [(588.4, 290.6), (586, 275), (585, 260), (584.5, 240), (584.7, 215), (586, 200), (588, 185), (590.5, 170), (600, 112.6)]
_B = side_plane(_BPX[:1]) + side_px(_BPX[1:])
_ROOFR = [(640, 113), (670, 116), (700, 121), (730, 129.5), (750, 136)]
_REAR = arc([(772, 144.3), (777, 146.6), (779.6, 151), (778, 158), (773, 170), (766, 183), (758, 200), (750, 214), (744, 223), (738, 228), (730, 234), (720, 244), (712, 255), (707, 266), (702, 277), (697, 284.6)], 10) + [(690, 288.4), (680, 289.8)]
FRONT_DOOR = outline(_B + side_px(_TOP[1:] + _FRONT[:-1]) + side_plane(_FRONT[-1:]), .006)
REAR_DOOR = outline(_B + side_px(_ROOFR + _REAR[:-2]) + side_plane(_REAR[-2:], .872), .006)
BELT_PX = arc([(394, 177.3), (410, 179.4), (430, 180.2), (450, 179), (500, 176.5), (560, 173), (590, 171.2), (650, 168.6), (690, 167), (715, 165.4), (735, 161.4), (755, 153.8), (771.5, 144.3)], 14)
DLO = outline(side_px(BELT_PX[::-1] + [(410, 169)] + _TOP[::-1] + _ROOFR), .003)
FRONT_WINDOW = outline(side_px([(462, 168), (459, 153.8), (470, 148.6), (485, 142.2), (500, 136.5), (520, 130), (540, 125.6), (560, 123), (584, 122.4), (573.5, 164)]), .006)
REAR_WINDOW = outline(side_px([(606, 162.4), (613, 122), (640, 122.8), (670, 126.4), (694, 131), (711.5, 136), (708.5, 155.5), (690, 159.2)]), .006)
QUARTER_WINDOW = outline(side_px([(712.5, 154.4), (715.8, 137.4), (729, 142.4), (742, 147), (727, 151)]), .004)
FUEL = (793., 192.6, 14.1)
_HF, _HR = lift(0, [(557.5, 203.2), (727.6, 194.4)])
HANDLES = ((float(_HF[0]), float(_HF[2])), (float(_HR[0]), float(_HR[2])))
CUPS = [tuple(float(v) for v in q) for q in side_px([(556.5, 202.6), (727.5, 194.2)])]
SHOULDER = np.array(side_px([(360, 209.5), (400, 207.6), (440, 204.8), (500, 200), (560, 196), (650, 188.4), (720, 184), (780, 182), (826, 181.4)]))
shoulder_z = curve(SHOULDER[:, 0], SHOULDER[:, 1])
LEDGE = np.array(side_px([(405, 279.2), (450, 277.6), (560, 275), (650, 272.4), (697, 271)]))
ledge_z = curve(LEDGE[:, 0], LEDGE[:, 1])
SIDE_ONLY = .40


# Windscreen: its side edge and header, on frame 9; rear window on frame 27.
_e = lift(9, [(689, 177), (685, 166), (678, 150), (670, 133), (664, 119.5)])
_e = _e[np.argsort(_e[:, 2])]
_fit = np.polyfit(_e[:, 2], _e[:, 1], 2)
_R = lift(9, [(570, 112.4), (600, 113), (630, 114.6), (655, 117.4)])
_rf = np.polyfit(_R[:, 1] ** 2, _R[:, 0], 1)
_C = lift(9, [(575, 182.5), (597, 182.2), (640, 180.4), (670, 180.2), (688, 179.2)])
_cf = np.polyfit(_C[:, 1] ** 2, _C[:, 0], 1)
_k = lift(27, _m([(678, 158), (672, 139.5), (665, 121)]))
_kf = np.polyfit(_k[:, 2], _k[:, 1], 1)
_kt = lift(27, _m([(570, 112.6), (600, 113), (630, 115), (655, 118)]))
_ktf = np.polyfit(_kt[:, 1] ** 2, _kt[:, 0], 1)
_kb = lift(27, _m([(570, 158.6), (610, 158.5), (650, 158.3), (676, 158)]))
_kbf = np.polyfit(_kb[:, 1] ** 2, _kb[:, 0], 1)


def pillar_y(z):
    """The windscreen's edge against the A-pillar."""
    return np.polyval(_fit, z)


def cowl_x(y):
    return np.polyval(_cf, y * y)


def roof_front(y):
    return np.polyval(_rf, y * y)


def back_y(z):
    return np.polyval(_kf, z)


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
    f = np.maximum((np.abs(y) - pillar_y(z)) * .92, np.maximum((x - cowl_x(y)) * .75, (roof_front(y) - x) * .9))
    return np.maximum(f, .85 - z)


def screen_cut(x, y, z):
    f = smax((np.abs(y) - pillar_y(z) + .020) * .92, np.maximum(x - cowl_x(y) + .105, roof_front(y) + .030 - x), .03)
    return np.maximum(f, .85 - z)


def backlight_edge(x, y, z):
    f = np.maximum(np.abs(y) - back_y(z), np.maximum(x - np.polyval(_ktf, y * y), np.polyval(_kbf, y * y) - x) * .8)
    return np.maximum(f, 1.05 - z)


def backlight_cut(x, y, z):
    f = smax(np.abs(y) - back_y(z) + .022, np.maximum(x - np.polyval(_ktf, y * y) + .030, np.polyval(_kbf, y * y) + .040 - x) * .8, .04)
    return np.maximum(f, 1.05 - z)


def windows(x, y, z):
    w = np.minimum(side_windows(x, y, z), screen_cut(x, y, z))
    return np.minimum(w, backlight_cut(x, y, z))


def side_windows(x, y, z):
    w = np.minimum(side_cut(x, y, z, FRONT_WINDOW), side_cut(x, y, z, REAR_WINDOW))
    return np.minimum(w, side_cut(x, y, z, QUARTER_WINDOW))


def outer(x, y, z):
    """The skin without recesses, for placing lenses that sit flush."""
    return lower_outer(x, y, z)


def seg_dist(x, y, pts):
    """Distance from an open line in plan."""
    d = None
    for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
        t = np.clip(((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2), 0, 1)
        e = np.hypot(x - ax - t * (bx - ax), y - ay - t * (by - ay))
        d = e if d is None else np.minimum(d, e)
    return d


def _plan(pts):
    p = lift(6, arc(pts, 7))
    return [(float(a), float(abs(b))) for a, b in p[:, :2]]


BONNET_FOLDS = [_plan([(329, 236), (335, 222), (345, 211), (360, 200), (380, 189), (402, 181)]),
                _plan([(366, 239), (375, 227), (390, 213), (410, 201), (430, 192), (464, 180.6)])]


_rz = float(lift(27, _m([(666, 123)]))[0, 2])
_rx = float(np.polyval(_ktf, .25))
ditch_y = curve([_rx - .02, -.85, -.35, .11, .30], [back_y(_rz) + .012, .562, .548, .557, .580])


def ditch(x, y, z):
    """The dark channels along both edges of the roof."""
    return np.where((x > _rx) & (x < roof_front(y) + .02) & (z > 1.25), np.abs(np.abs(y) - ditch_y(x)), 1.)


def sunroof(x, y, z):
    """The glass panel at the front of the roof; its front edge and width as traced, its length a guess."""
    bow = x + .10 * y * y / .39
    return np.where(z > 1.3, rbox2(y, bow + .125, .385, .285, .05), 1.)


def recess(f, region, depth, k=.004):
    return smax(f, -np.maximum(region, -(f + depth)), k)


def solid(x, y, z):
    ay = np.abs(y)
    f = lower_outer(x, y, z)
    front, rear = 1.0 - x, x + 1.0
    nose, back = np.max(x) > 1.35, np.min(x) < -1.3
    if nose:
        f = recess(f, np.maximum(headlamp_sd(x, y, z), front), .040, .003)
        f = recess(f, np.maximum(grille_sd(y, z), front), .060, .005)
        f = recess(f, np.maximum(fog_sd(x, y, z), front), .034, .003)
        f = recess(f, np.maximum(lip_sd(y, z), front), .010, .003)
        up = z > .72                      # the fine folds that run up the bonnet
        if up.any() if np.ndim(up) else up:
            xx, yy = np.broadcast_arrays(x, ay)
            for line in BONNET_FOLDS:
                d = np.sqrt(seg_dist(xx, yy, line) ** 2 + .0025 ** 2)
                f = f - .0016 * np.exp(-d / .020) * sstep(.72, .76, z)
    if back:
        f = recess(f, tail_sd(x, y, z), .012, .003)
        f = recess(f, np.maximum(black_sd(y, z), rear), .006, .003)
        f = recess(f, np.maximum(recess_sd(y, z), rear), .034, .012)
        f = recess(f, np.maximum(wedge_sd(x, y, z), rear), .012, .004)
    for hx, hz in CUPS:
        q = np.sqrt(((x - hx) / .056) ** 2 + ((z - hz) / .050) ** 2)
        f = f + np.where(ay > .5, .011 * sstep(1.0, .15, q), 0)
    f = recess(f, side_cut(x, y, z, DLO), .004, .003)
    f = recess(f, screen_edge(x, y, z), .003, .003)
    f = recess(f, backlight_edge(x, y, z), .003, .003)
    return f


def door_region(x, y, z, outline, sign):
    reach = .085 + .060 * sstep(1.24, 1.34, z)
    return np.maximum(rounded(x, z, *outline), half_width(x, z) - reach - sign * y)


DOORS = {"Door FL": (FRONT_DOOR, 1), "Door FR": (FRONT_DOOR, -1),
         "Door RL": (REAR_DOOR, 1), "Door RR": (REAR_DOOR, -1)}


# The bonnet's shut line: across the nose above the grille, along the lamp, over the wing and up to the screen.
_NX = np.linspace(568, 652, 24)
_N = lift(9, np.c_[_NX, np.interp(_NX, [568, 590, 620, 650, 662], [232.2, 232.6, 234.5, 237.4, 238.6])])
_L = lift(6, arc([(444, 236.6), (470, 229.2), (500, 221.4), (521, 215.8)], 5))
_W = np.r_[lift(6, arc([(527.8, 213.6), (530.6, 210.4), (536, 207.8), (548, 203), (562, 197.8)], 6)),
           lift(0, [(300, 194.6), (320, 191.5), (345, 188.5)])][:, :2]            # two pictures, one calm line along the wing
_wx = np.linspace(_W[0, 0], _W[:, 0].min(), 14)
_ws = np.polyfit(_W[:, 0] - 1.4, _W[:, 1], 2)
_L = np.r_[_L[:, :2], np.c_[_wx, np.polyval(_ws, _wx - 1.4)], lift(0, [(355, 185), (362, 180.4)])[:, :2]]
_N[:, 0] = np.minimum.accumulate(_N[:, 0])
_half = [(float(_N[0, 0]) + .001, 0.)] + [(float(a), float(b)) for a, b in np.r_[_N[:, :2], _L]]
_BONNET = _half + [(cowl_x(b) + .012, b) for b in (.62, .45, .30, .15, 0.)]
_BONNET = np.array(_BONNET + [(a, -b) for a, b in _BONNET[::-1][1:-1]])
BONNET_LOW = float(np.min(_N[:, 2])) - .05


def along_skin(cut, x, y, z, reach=.09):
    """A shut line's distance measured along the skin, and the same all the way through the panel, so the gap cuts square
    through steep panels too instead of leaving slivers."""
    x, y, z = (np.array(a, float) for a in np.broadcast_arrays(x, y, z))
    d = cut(x, y, z)
    near = (np.abs(d) < reach) & (np.abs(lower_outer(x, y, z)) < .05)
    if not np.any(near):
        return d
    p = np.stack(to_skin(x[near], y[near], z[near]))
    e = .004
    n, g = (np.stack([fn(*(p + k[:, None])) - fn(*(p - k[:, None])) for k in np.eye(3) * e]) for fn in (skin, cut))
    n = n / np.maximum(np.linalg.norm(n, axis=0), 1e-6)
    g = g / (2 * e)
    run = np.linalg.norm(g - n * np.sum(g * n, 0), axis=0)
    d = d.copy()
    d[near] = cut(*p) / np.clip(run, .25, 1.5)
    return d


def bonnet_region(x, y, z):
    so = lower_outer(x, y, z)
    # The front edge is undercut, so the bonnet can swing up and forward off its shut line.
    back = .34 * np.clip(-so, 0, .05) * sstep(1.65, 1.95, x)
    low = BONNET_LOW + (.80 - BONNET_LOW) * (1 - sstep(1.65, 1.95, x))      # no scraps of the wing's inner side
    d = along_skin(lambda a, b, c: sd_poly(a, b, _BONNET), x, y, z) + back
    # Only the panel itself: the lamp bowls beneath its edge stay with the body.
    return np.maximum(np.maximum(d, low - z), -so - .034)


def boot_region(x, y, z):
    """The boot lid: the deck behind the rear window and the panel between the lamps."""
    f = along_skin(lambda a, b, c: gate_sd(b, c), x, y, z)
    f = np.maximum(f, x - np.polyval(_kbf, y * y) + .010)
    return np.maximum(f, -lower_outer(x, y, z) - .036)


LIDS = {'Bonnet': bonnet_region, 'Boot': boot_region}
LID_GAP = .0020


def shell(x, y, z):
    f = solid(x, y, z)
    s = np.maximum(f, -f - SHELL)
    return smax(s, -windows(x, y, z), EDGE)


def body(x, y, z):
    s = shell(x, y, z)
    for outline, sign in DOORS.values():
        s = smax(s, GAP - door_region(x, y, z, outline, sign), .0022)
    for region in LIDS.values():
        s = smax(s, LID_GAP - region(x, y, z), .0022)
    return s


def lid(name):
    return lambda x, y, z: smax(shell(x, y, z), LIDS[name](x, y, z) + LID_GAP, .0022)


def door(name):
    outline, sign = DOORS[name]
    return lambda x, y, z: smax(shell(x, y, z), door_region(x, y, z, outline, sign) + GAP, .0022)


_SF, _SR = np.array(side_px([(265, 213), (302, 232)])), np.array(side_px([(853, 197.5), (820, 245)]))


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
