"""Signed-distance description of the Tata Safari (diesel, 2023 face-lift, as sold in 2025-26).

Units are metres. +x points forward, +y to the car's left, +z up and the
ground is z = 0. The middle of the wheelbase sits at x = 0. Every function
accepts broadcastable NumPy arrays, so the same field drives marching cubes,
surface anchors for trim placement and the ground shadow.

Published figures: 4.668 m long, 1.922 m wide, 1.795 m tall, 2.741 m wheelbase on 245/55 R19 tyres.
The skin (skin.npz) was worked out from the maker's 36-frame turntable pictures: their outlines bound it
and what neighbouring frames show alike gives its depth. The pictures were then laid back on the skin and
read off square on, so every outline below is in metres: front and rear ones in (y, z), side ones in (x, z).
"""
from pathlib import Path

import numpy as np
from numba import njit
from scipy.interpolate import RectBivariateSpline, CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter, spline_filter, map_coordinates

WHEELBASE = 2.741
AXLE_X = WHEELBASE / 2
AXLES = (AXLE_X, -AXLE_X)
AXLE_Z = (.362, .362)            # loaded radii, front and rear
TRACK_Y = (.812, .812)
WHEELHOUSE = (.480, .610)        # inner walls, front and rear: the front ones leave room to steer
SHELL = 0.02
GAP = 0.0022
EDGE = 0.0035
HALF_W = 0.961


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


# --- Skin: a grid of distances, 1 cm apart, for the left half. ---
_S = np.load(Path(__file__).with_name('skin.npz'))
_WIDE = spline_filter(_S['w'].astype(np.float64) / 1e4, 3, mode='mirror')
_SX, _SZ = float(_S['x0']), float(_S['z0'])


def _calm(f):
    """Outlines ten degrees apart leave faint ripples of a millimetre or two in the bumpers and rear wings: they are
    averaged out over a few centimetres, away from the edges that are meant to be sharp."""
    x, y, z = (np.arange(n) * .01 + a for n, a in zip(f.shape, (_SX, 0, _SZ)))
    x, y, z = x[:, None, None], y[None, :, None], z[None, None, :]
    whole = np.concatenate([f[:, 1:13][:, ::-1], f], 1)       # both halves meet at the middle
    wing = sstep(-1.12, -1.40, x) * sstep(.62, .70, y) * sstep(.60, .68, z) * sstep(1.16, 1.09, z)
    shoulder = sstep(-1.12, -1.40, x) * sstep(-2.22, -2.10, x) * sstep(.62, .68, y) * sstep(1.09, 1.16, z) * sstep(1.45, 1.38, z)
    gate = sstep(-2.0, -2.1, x) * sstep(.66, .58, y) * sstep(.80, .84, z) * sstep(1.10, 1.04, z)
    glass = sstep(-1.94, -2.02, x) * sstep(.62, .54, y) * sstep(1.27, 1.31, z) * sstep(1.57, 1.51, z)
    nose = sstep(1.62, 1.75, x) * sstep(.46, .54, y) * sstep(.45, .52, z) * sstep(.96, .90, z)
    fender = sstep(.98, 1.12, x) * sstep(1.76, 1.62, x) * sstep(.62, .70, y) * sstep(.62, .72, z) * sstep(1.06, 1.0, z)
    lid = sstep(1.0, 1.2, x) * sstep(1.95, 1.80, x) * sstep(.72, .62, y) * sstep(.98, 1.02, z)
    sill = sstep(1.0, .85, x) * sstep(-1.0, -.85, x) * sstep(.60, .68, y) * sstep(.52, .47, z)
    for w, sigma in ((lid, 3.), (sill, (9., 0, 1.)), (fender, (5., 0, 3.)), (wing, 4.2), (gate, 4.), (glass, (3., 6., 3.)), (shoulder, (5., 0, 0)), (nose, 2.4)):
        f = f + (gaussian_filter(whole, sigma)[:, 12:] - f) * w
    # One long highlight along the doors and over the rear haunch; the folds are put back crisply in lower_outer().
    flank = sstep(-1.78, -1.60, x) * sstep(1.02, .80, x) * sstep(.62, .70, y) * sstep(.66, .74, z) * sstep(1.26, 1.18, z)
    return f + (gaussian_filter(f, (10., 0, 4.)) - f) * flank


_GRID = spline_filter(_calm(_S['f'].astype(np.float64) / 1e4), 3, mode='mirror').astype(np.float32)


def skin(x, y, z):
    x, y, z = np.broadcast_arrays(x, np.abs(y), z)
    c = np.stack([((x - _SX) / .01).ravel(), (y / .01).ravel(), ((z - _SZ) / .01).ravel()])
    return map_coordinates(_GRID, c, order=3, prefilter=False, mode='nearest', output=np.float64).reshape(x.shape)


def half_width(x, z):
    x, z = np.broadcast_arrays(x, z)
    c = np.stack([((x - _SX) / .01).ravel(), ((np.maximum(z, .30) - _SZ) / .01).ravel()])
    return map_coordinates(_WIDE, c, order=3, prefilter=False, mode='nearest').reshape(x.shape)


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


def mm(pts):
    return [(a / 1000, b / 1000) for a, b in pts]


def region(plane, pts, r, where, square=False):
    """An outline drawn square on ('yz' for front and rear, 'xz' for the sides) as a signed distance, kept to the points
    where `where` (x, |y|, z) is negative."""
    q = outline(pts, r)

    def sd(x, y, z):
        x, y, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
        g = np.array(where(x, np.abs(y), z), float).reshape(x.shape)
        m = g < .02
        if m.any():
            g[m] = np.maximum(g[m], rounded(np.abs(y[m]) if plane == 'yz' else x[m], z[m], *q))
        return g
    return sd


def meet(a, b, y0, y1):
    """One outline seen from two sides: `a` near the middle of the car, `b` out on the flank, passing over between y0 and y1."""
    def sd(x, y, z):
        t = sstep(y0, y1, np.abs(y))
        return a(x, y, z) * (1 - t) + b(x, y, z) * t
    return sd


# Wheel arches: centre x, radius, centre z of the opening; the cladding round it is .043 wide.
ARCHES = ((1.3715, .4385, .387), (-1.364, .4390, .395))
CLAD = ((1.3715, .4810, .387), (-1.364, .4820, .395))
floor_z = curve([2.25, 2.16, 2.07, 1.90, 1.75, 1.0, -1.0, -1.75, -1.91, -2.0, -2.1, -2.19, -2.30], [.375, .333, .300, .272, .248, .238, .238, .258, .288, .308, .333, .358, .395])
sill_z = curve([2.1, 1.845, .897, .78, .40, 0, -.20, -.50, -.90, -1.817, -1.85, -2.0, -2.16, -2.33, -2.42], [.477, .480, .478, .479, .488, .497, .500, .506, .516, .587, .592, .609, .631, .643, .650])
# The openings are not round: seen from the side their edge runs in softened flats. Growth over the circle, by angle.
_GROW = CubicSpline(np.radians([-90, -20, 8, 15, 22, 29, 36, 43, 50, 57, 64, 71, 78, 85, 92, 99, 106, 113, 120, 127, 134, 141, 148, 155, 162, 172, 200, 270]),
                    [0, 0, 0, 2, 6, 10, 16, 21.5, 24, 22.5, 18, 11, 5, 1, 0, 2.5, 8, 14.5, 21, 24.5, 23.5, 19, 13.5, 8.5, 4.5, 2, 0, 0], bc_type=((1, 0), (1, 0)))


def arch_grow(x, z, ax, az):
    a = np.arctan2(z - az, x - ax)
    return .001 * np.maximum(_GROW(np.where(a < -np.pi / 2, a + 2 * np.pi, a)), 0)


# Folds in the panels, measured to 2 mm in three square-on side views: the shoulder, and the brow over the front wheel.
shoulder_z = curve([-1.75, -1.6, -1.5, -1.4, -1.3, -1.2, -1.1, -.9, -.7, -.5, -.3, -.1, .1, .3, .4, .6, .7, .85, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8],
                   [1.178, 1.174, 1.168, 1.163, 1.158, 1.154, 1.148, 1.135, 1.122, 1.108, 1.095, 1.080, 1.066, 1.053, 1.046, 1.033, 1.026, 1.010, .998, 1.010, 1.032, 1.040, 1.041, 1.030, 1.008, .984, .960])
gate_fold = curve([0, .40, .47, .51, .55, .65, .72, .79, .9], [.903, .905, .907, .913, .935, .995, 1.045, 1.100, 1.120])
bonnet_fold = flowing([1.15, 1.35, 1.45, 1.55, 1.65, 1.85, 2.0], [.505, .478, .458, .4415, .431, .436, .445], .05)


def ridge(d, height, reach, r=.0025):
    """What a rounded edge lacks to be a crisp one: a cusp that dies out on both sides."""
    t = np.maximum(1 - (np.sqrt(d * d + r * r) - r) / reach, 0)
    return height * t * t


crease_z = curve([.95, .70, .30, -.20, -.70, -1.0], [.655, .661, .672, .686, .698, .704])


def folds(x, y, z, near=False):
    """How far the crisp folds stand out from the rounded skin; near=True: only whether a point lies right on one."""
    ay = np.abs(y)
    ridge = (lambda d, height, reach: height * (np.abs(d) < .014) * 1.) if near else globals()['ridge']
    out = np.zeros(np.broadcast_shapes(np.shape(x), np.shape(y), np.shape(z)))
    side_ = sstep(.66, .76, ay)
    along = sstep(-1.78, -1.62, x) * (1 - sstep(.45, .85, x)) + sstep(1.02, 1.25, x) * sstep(1.74, 1.60, x)
    out = out + ridge(z - shoulder_z(x), 1, .080) * side_ * along * (.0092 - .0012 * sstep(1.0, 1.2, x))
    for ax, ar, az in CLAD:                  # the painted lip round the wheel openings turns in under a fold
        w = np.hypot(x - ax, z - az) - ar - arch_grow(x, z, ax, az) - .052
        out = out + ridge(w, .0055, .050) * side_ * sstep(.50, .62, z)
    out = out + ridge(z - gate_fold(ay), .0072, .075) * sstep(-1.95, -2.08, x) * sstep(.90, .82, ay)
    out = out + ridge(ay - bonnet_fold(x), .0062, .075) * sstep(.92, .98, z) * sstep(1.14, 1.42, x) * sstep(1.98, 1.80, x)
    return out


def lower_outer(x, y, z):
    """The complete skin, without lamp, grille or plate recesses."""
    ay = np.abs(y)
    f = skin(x, y, z)
    # The rear wiper stood on the glass in the pictures: a smooth pane instead.
    if np.min(x) < -1.9:
        t = np.clip((z - 1.300) / .110, 0, 1)
        cap = _PANE[0](np.minimum(ay, .6)) * (1 - t) + _PANE[1](np.minimum(ay, .6)) * t - .002 * 4 * t * (1 - t)
        k = sstep(.50, .42, ay) * sstep(1.300, 1.313, z) * sstep(1.410, 1.397, z) * sstep(-1.98, -2.02, x)
        f = f * (1 - k) + (cap - x) * .74 * k
    # The roof is one clean curve; the grid's small ripples would show in its reflections. Beside the raised rails, which
    # build.py adds, it runs on at its own height: the turntable's outlines cannot show that step.
    if np.max(z) > 1.5:
        k = sstep(.40, .32, ay) * sstep(-2.08, -1.99, x) * sstep(.22, .14, x) * sstep(1.50, 1.56, z)
        if np.max(k) > 0:
            xb, yb = np.broadcast_arrays(np.clip(x, -2.12, .28), np.minimum(ay, .42))
            f = f * (1 - k) + (z - _HS.ev(xb, yb)) * .97 * k
        k = sstep(.44, .36, ay) * sstep(-1.80, -1.66, x) * sstep(.10, -.02, x) * sstep(1.50, 1.56, z)
        f = f * (1 - k) + (z - _roof(x, ay)) * .985 * k
        w = np.maximum(ay - .36, 0)
        k = sstep(.30, .37, ay) * sstep(-1.84, -1.74, x) * sstep(.12, -.05, x)
        f = f * (1 - k) + np.maximum(f, (z - _roof(x, np.minimum(ay, .36)) + .10 * w + .35 * w * w) * .97) * k
        k = sstep(-.40, -.62, x) * sstep(-1.72, -1.60, x)
        f = f * (1 - k) + smax(f, (z - 1.681 - (-.587 - x) * .0063 + .70 * (ay - .559 - (x + .587) * .0504)) * .82, .010) * k
        # Behind the rails the white pillar runs on to the roof over a low shoulder.
        k = sstep(-1.60, -1.72, x) * sstep(-2.00, -1.86, x)
        f = f * (1 - k) + smax(f, (z - 1.711 + .60 * (ay - .46)) * .85, .020) * k
    # The tailgate ends in a lip that stands out under a fold.
    f = f - .0055 * sstep(.757, .749, z) * sstep(.695, .706, z) * sstep(.60, .52, ay) * sstep(-2.0, -2.1, x)
    # The doors fall in to a crisp line above the sill, which the turntable's outlines cannot show.
    w = z - crease_z(x)
    f = f + .0080 * sstep(.005, -.019, w) * np.exp(np.minimum(w, 0) / .060) * sstep(.86, .62, x) * sstep(-.93, -.60, x) * sstep(.60, .75, ay)
    # The bumper is hollowed towards each lamp pod, under a crisp fold; below the slot the hollow ends on a bright ledge.
    e = sstep(.55, .69, ay) * sstep(.86, .81, ay) * sstep(1.75, 1.9, x)
    w = .859 - z
    f = f + .016 * e * sstep(-.0015, .004, w) * sstep(.160, .02, w)
    w = np.clip((z - .5165) / np.maximum(.52 * (np.minimum(ay, .73) - .604), .014), 0, 1)
    w = w * w * (3 - 2 * w)
    f = f + .024 * sstep(.605, .72, ay) * sstep(.850, .832, ay) * sstep(1.75, 1.9, x) * w * sstep(.700, .672, z)
    f = f - folds(x, y, z)
    f = smax(f, floor_z(x) - z, .03)
    for (ax, ar, az), wall in zip(ARCHES, WHEELHOUSE):
        arch = ar + arch_grow(x, z, ax, az) - np.sqrt((x - ax) ** 2 + (z - az) ** 2)
        arch = smin(arch, ay - wall, .02)
        f = smax(f, arch, .008)
    return f


def _back(ys, z):
    """How far back the bare skin reaches at a height."""
    out = []
    xs = np.linspace(-2.36, -1.5, 500)
    for y in ys:
        v = skin(xs, y, z)
        i = int(np.argmax(v < 0))
        out.append(xs[i - 1] + (xs[i] - xs[i - 1]) * v[i - 1] / (v[i - 1] - v[i]))
    return np.array(out)


_ys = np.linspace(0, .6, 25)
_PANE = tuple(CubicSpline(_ys, np.polyval(np.polyfit(np.r_[-_ys, _ys], np.r_[(_a := _back(_ys, _z)), _a], 6), _ys)) for _z in (1.300, 1.410))


def _top(x, y):
    zs = np.linspace(1.10, 1.80, 400)
    v = skin(x, y, zs)
    i = len(zs) - 1 - int(np.argmax(v[::-1] < 0))
    return zs[i] + (zs[i + 1] - zs[i]) * v[i] / (v[i] - v[i + 1])


_TERMS = [(i, j) for i in range(6) for j in (0, 2, 4)]
_rx, _ry = np.meshgrid(np.linspace(-1.80, .10, 48), np.linspace(0, .37, 11), indexing='ij')
_basis = lambda x, y: np.stack([(x + .8) ** i * (y * 2) ** j for i, j in _TERMS], -1)
_ROOF = np.linalg.lstsq(_basis(_rx.ravel(), _ry.ravel()), np.array([_top(a, b) for a, b in zip(_rx.ravel(), _ry.ravel())]), rcond=None)[0]

# In front of and behind that fit the measured heights themselves, with their small ripples smoothed out.
_hx, _hy = np.linspace(-2.14, .30, 245), np.linspace(-.44, .44, 89)
_H = np.array([[_top(a, b) for b in _hy[44:]] for a in _hx])
_H = np.concatenate([_H[:, :0:-1], _H], 1)
_HS = RectBivariateSpline(_hx, _hy, gaussian_filter(_H, (2.5, 5), mode='nearest'), kx=3, ky=3)


def _roof(x, y):
    x, y = np.broadcast_arrays(np.clip(x, -1.85, .15), np.minimum(y, .44))
    p = 0.
    for (i, j), c in zip(_TERMS, _ROOF):
        p = p + c * (x + .8) ** i * (y * 2) ** j
    return p


def wheelhouse(x, y, z):
    c = -np.inf
    for (ax, ar, az), wall in zip(ARCHES, WHEELHOUSE):
        arch = ar + arch_grow(x, z, ax, az) - np.sqrt((x - ax) ** 2 + (z - az) ** 2)
        c = np.maximum(c, smin(arch, np.abs(y) - wall, .02))
    return c


# --- Front, read off the nose-on frame. ---
_front = lambda x, ay, z: 1.60 - x
_BAR_TOP = arc([(0, 973), (232, 973), (300, 974), (338, 976), (486, 994), (631, 1015), (709, 1028), (789, 1045)], 20)
_MESH_END = arc([(547, 915), (540, 905), (532, 885), (518, 849), (505, 812), (497, 792), (488, 779), (470, 767), (436, 751), (420, 746), (402, 744)], 12)
BAR = mm([(-40, 973)] + _BAR_TOP + [(788, 1015), (785, 990), (776, 981), (556, 919)] + _MESH_END + [(198, 741), (0, 740), (-40, 740)])
MESH = mm([(-40, 918), (300, 922), (543, 927), (541, 916)] + arc([(536, 905), (528, 885), (514, 849), (501, 812), (493, 793), (485, 782), (468, 771), (434, 755), (419, 750), (402, 748)], 12) + [(198, 745), (0, 744), (-40, 744)])
DRL_MID = mm([(-40, 959.5), (231, 959.5), (304, 960), (368, 964.5), (451, 974.5), (458, 970), (449, 966.5), (400, 961), (325, 953.5), (-40, 952.5)])
DRL_OUT = mm([(765, 1029), (765, 1018), (756, 1010), (733, 1006), (703, 1001), (655, 989), (606, 983), (557, 974), (543, 976.5), (522, 977.5), (511, 975), (472, 969), (465, 973), (467, 979), (489, 981), (523, 984), (560, 990), (582, 994.5), (635, 996), (718, 1010), (733, 1016), (745, 1024), (757, 1029)])
SLOT = [(-40, 698), (400, 697), (690, 702)]
POD = mm(SLOT + [(691, 706), (692, 760), (690, 850), (697, 858)] + arc([(705, 860), (769, 861), (784, 858), (794, 853), (806, 844), (814, 835), (821, 822), (825, 790), (829, 719)], 10) + [(831, 653), (832, 576), (829, 565), (812, 561), (746, 566), (737, 571), (728, 580), (722, 588), (714, 609), (702, 660), (697, 666.5), (609, 668), (400, 670), (-40, 670)])
LAMP = mm([(712, 788)] + arc([(717, 780), (724, 776), (781, 776.5), (788, 780), (791, 787)], 8) + arc([(791, 811), (787, 819), (777, 823.5), (722, 824), (715, 820), (712, 813)], 8))
FOG = mm([(716, 726), (806, 726), (806, 691), (716, 691)])
VENT = mm([(714, 676), (818, 676), (820, 578), (744, 578), (728, 596)])
LOW = mm([(-40, 635)] + arc([(0, 635), (265, 634), (479, 630), (506, 625), (525, 616), (536, 607), (582, 553), (612, 513), (627, 503), (640, 494), (662, 488), (725, 485.5), (769, 484), (840, 482), (900, 479)], 12) + [(1000, 477), (1000, 150), (-40, 150)])
MESH_LOW = mm([(-40, 588), (440, 588)] + arc([(460, 587), (480, 581), (495, 571), (510, 552)], 10) + [(588, 424), (-40, 424)])
SKID = mm([(-40, 420), (587, 419.5), (595, 414.5), (612, 381), (616, 340), (617, 296), (572, 296), (520, 340), (505, 362), (497, 379), (-40, 379)])
CHIN = mm([(-40, 380), (497, 380), (505, 362), (520, 340), (572, 296), (617, 296), (640, 250), (-40, 250)])
OPEN_UP = MESH
bar_sd = region('yz', BAR, .0012, lambda x, ay, z: 1.55 - x)
mesh_sd = region('yz', MESH, .001, _front)
drl_mid_sd = region('yz', DRL_MID, .0006, _front)
drl_out_sd = region('yz', DRL_OUT, .0006, lambda x, ay, z: 1.55 - x)
pod_sd = region('yz', POD, .0015, _front)
head_sd = region('yz', LAMP, .003, _front)
fogbox_sd = region('yz', FOG, .004, _front)
vent_sd = region('yz', VENT, .003, _front)
mesh_low_sd = region('yz', MESH_LOW, .001, _front)
dark_front_sd = region('yz', LOW, .001, lambda x, ay, z: 1.80 - x)
skid_front_sd = region('yz', SKID, .001, _front)
chin_sd = region('yz', CHIN, .001, _front)

# --- Rear, read off the tail-on frame; what wraps round the corner off the side-on one. ---
_rear = lambda x, ay, z: x + 1.55
BAND = mm([(-40, 1198)] + arc([(0, 1198), (406, 1198), (462, 1201), (560, 1213), (656, 1225.5), (685, 1229.5), (742, 1232), (771, 1231), (785, 1223)], 20) + [(800, 1213), (860, 1180), (960, 1150), (960, 1088), (821, 1090)]
          + arc([(774, 1083), (674, 1084), (510, 1086), (207, 1088), (0, 1088)], 20) + [(-40, 1088)])
BAND_S = mm([(-1802, 1176)] + arc([(-1810, 1179), (-1880, 1182), (-1947, 1185.5), (-1965, 1189.5), (-1977, 1196)], 20) + arc([(-1990, 1210), (-2004, 1223), (-2015, 1229.5), (-2060, 1231.5), (-2123, 1231), (-2182, 1226), (-2240, 1218), (-2400, 1200)], 20)
            + [(-2400, 1086)] + arc([(-2300, 1086), (-2178, 1082), (-2057, 1081), (-1911, 1087), (-1892, 1090)], 20) + [(-1872, 1106), (-1826, 1148)])
LINE = mm([(-40, 1180), (386, 1180), (661, 1180.5), (741, 1181.5), (777, 1179), (802, 1174), (827, 1162), (850, 1148), (850, 1136), (827, 1150), (814, 1159), (766, 1168.5), (683, 1171), (551, 1171), (-40, 1171)])
LINE_S = mm([(-1972, 1177), (-2057, 1179), (-2158, 1181), (-2256, 1182), (-2310, 1182), (-2400, 1181), (-2400, 1171), (-2314, 1171), (-2193, 1168.5), (-2001, 1165), (-1985, 1168)])
WING = mm([(860, 1106), (560, 1107), (530, 1113), (560, 1119), (700, 1131), (735, 1137), (770, 1142), (797, 1150), (818, 1148), (830, 1135), (850, 1118)])
WING_S = mm([(-1845, 1165.5), (-1867, 1166), (-1945, 1167), (-1965, 1160), (-1996, 1149), (-2021, 1138), (-2032, 1131), (-2076, 1130), (-2156, 1130), (-2235, 1133), (-2400, 1125), (-2400, 1108), (-2230, 1106), (-2020, 1105), (-1991, 1104), (-1900, 1105), (-1888, 1112)])
PODR = mm([(780, 748), (786, 738), (799, 726), (843, 677), (851, 674), (855, 691), (859, 762), (862, 884), (860, 893)] + arc([(858, 899), (845, 920), (832, 932), (823, 936.5), (811, 939), (791, 940)], 10) + [(782, 938), (781, 923), (780, 771), (640, 772), (612, 768), (612, 750)])
PODR_RED = mm([(790, 934), (815, 934), (838, 911), (848, 889), (853, 870), (853, 805), (806, 816), (806, 795), (853, 756), (849, 722), (796, 772), (789, 790)])
PODR_CLEAR = mm([(807.5, 814), (853, 803.5), (853, 758), (807.5, 796)])
SKID_R = mm([(-40, 566)] + arc([(0, 565.5), (229, 564), (491, 557.5), (505, 553), (523, 542), (548, 521), (566, 502), (585, 474), (604, 430), (625, 370), (645, 312)], 16) + [(645, 290), (-40, 290)])
_rear_s = lambda x, ay, z: np.maximum(x + 1.55, .70 - ay)
band_sd = meet(region('yz', BAND, .001, _rear), region('xz', BAND_S, .001, _rear_s), .74, .80)
line_sd = meet(region('yz', LINE, .0005, _rear), region('xz', LINE_S, .0005, _rear_s), .74, .80)
wing_sd = meet(region('yz', WING, .0008, _rear), region('xz', WING_S, .0008, _rear_s), .755, .785)
podr_sd = region('yz', PODR, .001, lambda x, ay, z: x + 1.75)
_red = region('yz', PODR_RED, .001, lambda x, ay, z: x + 1.75)
podr_red_sd = lambda x, y, z: np.maximum(_red(x, y, z), np.maximum(podr_sd(x, y, z) + .0075, np.abs(y) - .838))
_clear = region('yz', PODR_CLEAR, .001, lambda x, ay, z: x + 1.75)
podr_clear_sd = lambda x, y, z: np.maximum(_clear(x, y, z), np.maximum(podr_sd(x, y, z) + .0095, np.abs(y) - .836))
skid_rear_sd = region('yz', SKID_R, .001, lambda x, ay, z: x + 2.0)
rear_low = curve([0, .416, .545, .600, .700, .782, .850, .900, .960], [.6515, .650, .652, .647, .640, .634, .621, .606, .585])


def tail_sd(x, y, z):
    return band_sd(x, y, z)


def dark_low_sd(x, y, z):
    """The black plastic low down: sills, bumpers and the lips of the arches."""
    x, y, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
    ay = np.abs(y)
    f = z - sill_z(x)
    f = np.where(x > 1.85, dark_front_sd(x, y, z) * sstep(.90, .84, ay) + f * sstep(.84, .90, ay), f)
    f = np.where(x < -1.85, (z - rear_low(ay)) * .8 * sstep(.90, .84, ay) + f * sstep(.84, .90, ay), f)
    for ax, ar, az in CLAD:
        ring = np.hypot(x - ax, z - az) - ar - arch_grow(x, z, ax, az)
        f = np.minimum(f, np.maximum(ring, .62 - ay))
    return f


# --- Sides. ---
_FRONT_B = [(1170, 1190), (1120, 1180), (1000, 1180), (896, 1176), (806, 1170), (722, 1160), (650, 1147), (592, 1137), (520, 1131), (440, 1129), (375, 1131.5), (185, 1146), (-37, 1164), (-263, 1181.5), (-500, 1198), (-700, 1214.5), (-874, 1229), (-1100, 1250), (-1244, 1265)]
_KICK = [(-1262, 1269), (-1440, 1287), (-1615, 1305), (-1638, 1311), (-1658, 1322), (-1688, 1352), (-1728, 1400), (-1763, 1448), (-1781, 1477), (-1787, 1503), (-1783, 1526), (-1770, 1564), (-1746, 1622), (-1723, 1677), (-1718, 1711)]
UPPER = outline(mm([(1400, 1900), (1400, 1190)] + arc(_FRONT_B, 60) + arc(_KICK, 25) + [(-1716, 1900)]), .001)
gate_edge = curve([1.20, 1.337, 1.341, 1.553, 1.560, 1.566, 1.573, 1.643, 1.681, 1.711, 1.80], [-2.10, -2.10, -2.122, -1.994, -1.988, -1.972, -1.963, -1.907, -1.881, -1.854, -1.852])      # where the white pillar meets the tailgate
rear_belt = curve([0, .157, .249, .316, .415, .525, .624, .631, .70], [1.2655, 1.2655, 1.2685, 1.2725, 1.2865, 1.3125, 1.3395, 1.341, 1.341])
_TOP_D = [(805, 1183), (704, 1238), (644, 1282), (556, 1341), (481, 1387), (407, 1431), (333, 1471), (259, 1505), (185, 1535), (111, 1560), (37, 1579), (-37, 1594), (-111, 1603), (-185, 1608), (-348, 1611)]
_B = [(-353, 1611), (-333, 1498), (-311, 1394), (-289, 1318), (-270, 1231), (-262, 1178), (-255, 1133), (-244, 1074), (-233, 1007), (-222, 933), (-212, 844), (-205, 756), (-199, 682), (-196, 607), (-194, 533), (-192.5, 392)]
FRONT_DOOR = outline(mm(arc(_TOP_D, 40)[:-1] + arc(_B, 40) + [(846, 392)] + arc([(850, 495), (856, 548), (862, 622), (866, 711), (869, 800), (867, 904), (863, 978), (856, 1022), (841, 1081), (826, 1133), (815, 1172)], 40)[1:]), .004)
_REAR_E = arc([(-1093, 1598), (-1115, 1550), (-1152, 1468), (-1189, 1394), (-1226, 1313), (-1244, 1268), (-1263, 1224), (-1281, 1187)], 40) + arc([(-1294, 1160), (-1293, 1127), (-1289, 1072), (-1280, 1004), (-1270, 930), (-1263, 879)], 40)
_ang = np.radians(np.linspace(78.5, .5, 26))
_arch = [(1000 * (CLAD[1][0] + r * np.cos(a)), 1000 * (CLAD[1][2] + r * np.sin(a))) for a in _ang for r in [CLAD[1][1] + .003 + float(arch_grow(CLAD[1][0] + np.cos(a), CLAD[1][2] + np.sin(a), CLAD[1][0], CLAD[1][2]))]]
REAR_DOOR = outline(mm(arc(_B, 40)[::-1] + arc([(-500, 1611.5), (-700, 1613), (-893, 1610), (-1041, 1604)], 60) + _REAR_E + _arch + [(-880, 392)]), .004)
_WT = arc([(752, 1186), (681, 1251), (556, 1315), (407, 1401), (333, 1441), (259, 1478), (185, 1508), (111, 1534), (37, 1555), (-37, 1569), (-111, 1578), (-185, 1583), (-283, 1586)], 40)
FRONT_WINDOW = outline(mm(_WT + [(-178, 1191)] + arc([(-37, 1181), (185, 1163), (340, 1152), (440, 1149), (520, 1151), (640, 1166)], 60)), .004)
REAR_WINDOW = outline(mm([(-367, 1208), (-411, 1580)] + arc([(-604, 1587), (-893, 1588), (-1041, 1582), (-1067, 1575)], 60) + arc([(-1104, 1505), (-1137, 1431), (-1181, 1335), (-1211, 1279)], 40) + arc([(-1100, 1269), (-874, 1248), (-700, 1233.5), (-500, 1217)], 60)), .004)
QUARTER = outline(mm(arc([(-1240, 1572), (-1250, 1590), (-1275, 1599), (-1450, 1599), (-1520, 1593), (-1572, 1566), (-1610, 1515), (-1640, 1448), (-1645, 1415), (-1628, 1380), (-1595, 1352), (-1520, 1341), (-1435, 1332), (-1379, 1331), (-1345, 1349), (-1302, 1432), (-1262, 1518), (-1244, 1556)], 20)), .002)
PANEL_Q = outline(mm([(-1257, 1271), (-1440, 1290), (-1612, 1308), (-1645, 1322), (-1702, 1385), (-1705, 1405), (-1652, 1520), (-1604, 1618), (-1590, 1625), (-1400, 1632), (-1180, 1633), (-1140, 1625), (-1104, 1601)]), .003)
DLO = outline(mm([(800, 1190)] + arc(_WT[3:-1], 60)[::1] + [(-348, 1600), (-700, 1601), (-1041, 1594), (-1080, 1588), (-1235, 1270), (-1100, 1256), (-874, 1236), (-500, 1205), (-263, 1188), (-37, 1171), (185, 1153), (375, 1138), (520, 1137), (650, 1153)]), .003)
_HF, _HR = (-.018, 1.0235), (-1.031, 1.0935)
HANDLES = (_HF, _HR)
FUEL = outline(mm([(-1461, 951), (-1669, 953), (-1669, 1115), (-1461, 1110)]), .034)
SIDE_ONLY = .40


def black_top_sd(x, y, z):
    """The black upper body: the cabin's sides back to the white pillar, the tailgate's glass and spoiler, and the roof between."""
    x, y, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
    ay = np.abs(y)
    side = np.maximum(rounded(x, z, *UPPER), .30 - ay)
    tail = np.maximum((x - gate_edge(z)) * .8, rear_belt(ay) - z)
    roof = np.maximum(ay - .455, 1.50 - z)
    return np.maximum(np.minimum(np.minimum(side, tail), roof), (x - cowl_x(ay)) * .9)


# Windscreen: its side edge read off the side-on frame, and the header.
_E = np.array([(.80, 1.25), (.704, 1.305), (.60, 1.379), (.4815, 1.453), (.407, 1.498), (.333, 1.5385)])
_fit = np.polyfit(_E[:, 1], half_width(_E[:, 0], _E[:, 1]), 2)


def pillar_y(z):
    """The windscreen's edge against the A-pillar."""
    return np.polyval(_fit, np.clip(z, 1.10, 1.60)) - .004


def cowl_x(y):
    return 1.285 - .300 * y * y


def roof_front(y):
    return .372 - .36 * y * y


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
    f = smax((np.abs(y) - pillar_y(z) + .045) * .92, np.maximum(x - (cowl_x(y) - .150), roof_front(y) + .055 - x), .05)
    return np.maximum(f, 1.0 - z)


GLASS_R = mm([(-40, 1310)] + arc([(0, 1310), (300, 1314), (400, 1326), (480, 1350), (520, 1376), (534, 1410), (530, 1460), (515, 1520), (490, 1556), (440, 1572), (300, 1582), (0, 1586)], 20) + [(-40, 1586)])
GLASS_E = mm([(-40, 1269)] + arc([(0, 1269), (249, 1272), (316, 1276), (415, 1290), (525, 1316), (622, 1342)], 20) + arc([(634, 1349), (623, 1415), (608, 1482), (594, 1545)], 20) + [(588, 1553), (480, 1580), (300, 1596), (0, 1602), (-40, 1602)])
_pane = region('yz', GLASS_R, .002, lambda x, ay, z: x + 1.70)
_pane_e = region('yz', GLASS_E, .002, lambda x, ay, z: np.maximum(x + 1.95, x - gate_edge(z) - .02))


def backlight_edge(x, y, z):
    return _pane_e(x, y, z)


def backlight_cut(x, y, z):
    return _pane(x, y, z)


def side_windows(x, y, z):
    w = np.minimum(side_cut(x, y, z, FRONT_WINDOW), side_cut(x, y, z, REAR_WINDOW))
    return np.minimum(w, side_cut(x, y, z, QUARTER))


def windows(x, y, z):
    return np.minimum(side_windows(x, y, z), np.minimum(screen_cut(x, y, z), backlight_cut(x, y, z)))


def outer(x, y, z):
    """The skin without recesses, for placing lenses that sit flush."""
    return lower_outer(x, y, z)


SUNROOF = (.200, -1.215, .435)           # front, rear, half width of the glass panel


def sunroof_sd(x, y, z):
    a, b, w = SUNROOF
    return np.maximum(rbox2(x - (a + b) / 2 + .14 * y * y * sstep(-.5, .2, x), y, (a - b) / 2, w, .035), 1.55 - z)


def recess(f, region, depth, k=.004):
    return smax(f, -np.maximum(region, -(f + depth)), k)


def solid(x, y, z):
    ay = np.abs(y)
    f = lower_outer(x, y, z)
    X, Y, Z = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
    f = np.array(np.broadcast_to(f, X.shape), float)
    near = np.abs(f) < .12
    AY = np.abs(Y)

    def dig(m, fn, depth, k=.004):
        m = m & near
        if m.any():
            f[m] = recess(f[m], fn(X[m], Y[m], Z[m]), depth, k)
    nose, tail = X > 1.55, X < -1.55
    m = near & (AY > .50) & (Z < .92)
    if m.any():       # the cladding stands a little proud of the paint, with a crisp edge
        f[m] = f[m] - .0035 * sstep(-.0002, -.0030, dark_low_sd(X[m], Y[m], Z[m])) * sstep(.62, .72, AY[m])
    dig(nose & (Z > .76), bar_sd, .0045, .002)
    dig(nose & (Z > .76), mesh_sd, .022, .003)
    dig(nose & (Z > .90), drl_mid_sd, .0085, .001)
    dig(nose & (Z > .90), drl_out_sd, .0090, .001)
    dig((X > 1.88) & (Z < .90) & (Z > .46), pod_sd, .0050, .002)
    dig((X > 1.88) & (Z < .88) & (Z > .74), head_sd, .055, .003)
    dig((X > 1.88) & (Z < .74) & (Z > .65), fogbox_sd, .032, .004)
    dig((X > 1.88) & (Z < .69) & (Z > .56), vent_sd, .034, .003)
    dig((X > 1.80) & (Z < .69), dark_front_sd, .0030, .002)
    dig((X > 1.90) & (Z < .69) & (Z > .41), mesh_low_sd, .024, .004)
    dig(tail & (Z > 1.03) & (Z < 1.25), band_sd, .0050, .002)
    dig((X < -1.75) & (Z < .96), podr_sd, .034, .003)
    dig((X < -1.85) & (Z < .76), dark_low_sd, .0040, .002)
    dig((X < -2.05) & (Z < .56) & (Z > .44), lambda a, b, c: np.maximum(skid_rear_sd(a, b, c) + .024, .450 - c), .006, .006)
    m = near & (X < 1.3)      # a fine step under the black roof, fading out along the sides, where the window trim follows at once
    if m.any():
        k = 1 - sstep(.62, .74, AY[m])
        f[m] = f[m] * (1 - k) + recess(f[m], black_top_sd(X[m], Y[m], Z[m]), .0015, .002) * k
    for hx, hz in HANDLES:
        t = Z - hz + .10 * (X - hx)
        q = np.sqrt(((X - hx - .018) / .062) ** 2 + (t / .040) ** 2)
        f = f + np.where(AY > .5, .014 * sstep(1.0, .45, q), 0)
    return f


def door_region(x, y, z, outline, sign):
    reach = .085 + .070 * sstep(1.42, 1.56, z)
    return np.maximum(rounded(x, z, *outline), half_width(x, z) - reach - sign * y)


DOORS = {"Door FL": (FRONT_DOOR, 1), "Door FR": (FRONT_DOOR, -1),
         "Door RL": (REAR_DOOR, 1), "Door RR": (REAR_DOOR, -1)}


def _nose(y, z, x0=2.4, x1=1.5):
    """Where a line drawn straight back first meets the skin."""
    xs = np.linspace(x0, x1, 700)
    v = skin(xs, y, z)
    i = int(np.argmax(v < 0))
    return float(xs[i - 1] + (xs[i] - xs[i - 1]) * v[i - 1] / (v[i - 1] - v[i]))


# The bonnet's shut line: along the top of the black bar, over the wing and up to the screen.
_t = np.array([(0, 975), (100, 975.2), (171, 975.5), (300, 977), (383, 982.5), (482, 995), (602, 1011), (700, 1027.5), (760, 1040)]) / 1000
_N = [(_nose(a, b + .0025), a) for a, b in _t]
_edge = CubicSpline([1.145, 1.25, 1.42, 1.58, 1.70, 1.725], [.794, .788, .7805, .7795, .7855, .787])
_half = _N + [(a, float(_edge(a))) for a in np.linspace(1.725, 1.145, 40)] + [(1.132, .792), (1.124, .785), (1.120, .772)]
_BONNET = _half + [(float(1.285 - .300 * b * b) + .008, b) for b in np.linspace(.72, 0., 25)]
_BONNET = np.array(_BONNET + [(a, -b) for a, b in _BONNET[::-1][1:-1]])
BONNET_LOW = .920


def bonnet_region(x, y, z):
    # The front edge is undercut, so the bonnet can swing up and forward off its shut line.
    back = .34 * np.clip(-lower_outer(x, y, z), 0, .05) * sstep(1.55, 1.80, x)
    # Only the panel itself: what lies beneath its edge stays with the body.
    return np.maximum(np.maximum(sd_poly(x + back, y, _BONNET), BONNET_LOW - z), -lower_outer(x, y, z) - .034)


gate_y = curve([.60, .703, .7055, .720, .750, .762, .771, .800, .870, .960, 1.010, 1.066, 1.190, 1.225, 1.250, 1.300, 1.341, 1.3425, 1.35, 1.36, 1.38, 1.75],
               [.50, .535, .560, .578, .612, .628, .640, .645, .655, .664, .668, .664, .667, .664, .660, .650, .642, .70, .90, 1.05, 1.10, 1.10])
# Slanted at the foot of the rear pillar, so the lid's corner lifts clear of it.
gate_x = curve([.30, 1.255, 1.270, 1.341, 1.553, 1.560, 1.566, 1.573, 1.643, 1.681, 1.705, 1.80], [-1.40, -1.40, -1.98, -2.122, -1.994, -1.988, -1.972, -1.963, -1.907, -1.881, -1.856, -1.852])
GATE_LOW = .7050


def tailgate_region(x, y, z):
    ay = np.abs(y)
    r = smax((ay - gate_y(z)) * .80, GATE_LOW - z, .012)
    return np.maximum(r, np.maximum((x - gate_x(z)) * .80, x + 1.70))


LIDS = {'Bonnet': bonnet_region, 'Tailgate': tailgate_region}
LID_GAP = .0022


def shell(x, y, z):
    f = solid(x, y, z)
    s = np.maximum(f, -f - SHELL)
    return smax(s, -windows(x, y, z), EDGE)


def body(x, y, z):
    s = shell(x, y, z)
    for outline, sign in DOORS.values():
        s = smax(s, GAP - door_region(x, y, z, outline, sign), EDGE)
    for region in LIDS.values():
        s = smax(s, LID_GAP - region(x, y, z), EDGE)
    return s


def lid(name):
    return lambda x, y, z: smax(shell(x, y, z), LIDS[name](x, y, z) + LID_GAP, EDGE)


def door(name):
    outline, sign = DOORS[name]
    return lambda x, y, z: smax(shell(x, y, z), door_region(x, y, z, outline, sign) + GAP, EDGE)


_SF, _SR = np.array([(1.750, .999), (1.602, .833)]), np.array([(-1.890, 1.088), (-1.655, .815)])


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
