"""Signed-distance description of the Tata Harrier (diesel, 2023 face-lift, as sold in 2025-26).

Units are metres. +x points forward, +y to the car's left, +z up and the
ground is z = 0. The middle of the wheelbase sits at x = 0. Every function
accepts broadcastable NumPy arrays, so the same field drives marching cubes,
surface anchors for trim placement and the ground shadow.

Published figures: 4.605 m long, 1.922 m wide, 1.718 m tall, 2.741 m wheelbase on 245/55 R19 tyres.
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
    nose = sstep(1.62, 1.75, x) * sstep(.46, .54, y) * sstep(.45, .52, z) * sstep(.96, .90, z)
    fender = sstep(.98, 1.12, x) * sstep(1.76, 1.62, x) * sstep(.62, .70, y) * sstep(.62, .72, z) * sstep(1.06, 1.0, z)
    lid = sstep(1.0, 1.2, x) * sstep(1.95, 1.80, x) * sstep(.72, .62, y) * sstep(.98, 1.02, z)
    sill = sstep(1.0, .85, x) * sstep(-1.0, -.85, x) * sstep(.60, .68, y) * sstep(.52, .47, z)
    for w, sigma in ((lid, 3.), (sill, (9., 0, 1.)), (fender, (5., 0, 3.)), (wing, 4.2), (gate, 4.), (shoulder, (5., 0, 0)), (nose, 2.4)):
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
sill_z = curve([2.1, 1.845, .897, .78, .40, 0, -.20, -.50, -.90, -1.817, -1.869, -1.944, -2.001, -2.085, -2.127, -2.154, -2.174, -2.261, -2.32], [.477, .482, .478, .479, .488, .497, .500, .506, .516, .577, .5775, .585, .592, .602, .608, .620, .637, .725, .725])
# The openings are not round: seen from the side their edge runs in softened flats. Growth over the circle, by angle.
_GROW = CubicSpline(np.radians([-90, -20, 8, 15, 22, 29, 36, 43, 50, 57, 64, 71, 78, 85, 92, 99, 106, 113, 120, 127, 134, 141, 148, 155, 162, 172, 200, 270]),
                    [0, 0, 0, 2, 6, 10, 16, 21.5, 24, 22.5, 18, 11, 5, 1, 0, 2.5, 8, 14.5, 21, 24.5, 23.5, 19, 13.5, 8.5, 4.5, 2, 0, 0], bc_type=((1, 0), (1, 0)))


def arch_grow(x, z, ax, az):
    a = np.arctan2(z - az, x - ax)
    return .001 * np.maximum(_GROW(np.where(a < -np.pi / 2, a + 2 * np.pi, a)), 0)


# Folds in the panels, measured to 2 mm in three square-on side views: the shoulder, and the brow over the front wheel.
shoulder_z = curve([-1.75, -1.6, -1.5, -1.4, -1.3, -1.2, -1.1, -.9, -.7, -.5, -.3, -.1, .1, .3, .4, .6, .7, .85, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8],
                   [1.178, 1.174, 1.168, 1.163, 1.158, 1.154, 1.148, 1.135, 1.122, 1.108, 1.095, 1.080, 1.066, 1.053, 1.046, 1.033, 1.026, 1.010, .998, 1.010, 1.032, 1.040, 1.041, 1.030, 1.008, .984, .960])
gate_fold = curve([0, .3, .5, .6, .7, .8, .9], [.960, .960, .964, .985, 1.014, 1.055, 1.095])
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
        t = np.clip((z - 1.262) / .148, 0, 1)
        cap = _PANE[0](np.minimum(ay, .6)) * (1 - t) + _PANE[1](np.minimum(ay, .6)) * t - .006 * 4 * t * (1 - t)
        k = sstep(.50, .42, ay) * sstep(1.262, 1.275, z) * sstep(1.410, 1.397, z) * sstep(-1.92, -1.96, x)
        f = f * (1 - k) + (cap - x) * .74 * k
    # The roof is one clean curve; the grid's small ripples would show in its reflections.
    if np.max(z) > 1.5:
        k = sstep(.50, .38, ay + .07 * sstep(-1.70, -1.84, x)) * sstep(-1.92, -1.83, x) * sstep(.22, .14, x) * sstep(1.50, 1.56, z)
        if np.max(k) > 0:
            xb, yb = np.broadcast_arrays(np.clip(x, -2.0, .28), np.minimum(ay, .58))
            f = f * (1 - k) + (z - _HS.ev(xb, yb)) * .97 * k
        k = sstep(.53, .43, ay) * sstep(-1.80, -1.66, x) * sstep(.10, -.02, x) * sstep(1.50, 1.56, z)
        f = f * (1 - k) + (z - _roof(x, ay)) * .985 * k
    # The tailgate ends in a lip that stands out under a fold.
    f = f - .0055 * sstep(.764, .756, z) * sstep(.700, .712, z) * sstep(.60, .52, ay) * sstep(-2.0, -2.1, x)
    # The doors fall in to a crisp line above the sill, which the turntable's outlines cannot show.
    w = z - crease_z(x)
    f = f + .0080 * sstep(.005, -.019, w) * np.exp(np.minimum(w, 0) / .060) * sstep(.86, .62, x) * sstep(-.93, -.60, x) * sstep(.60, .75, ay)
    # The bumper is hollowed towards each lamp pod, under a crisp fold.
    w = .853 + .010 * sstep(.55, .70, ay) - z
    f = f + .016 * sstep(.52, .69, ay) * sstep(-.0015, .004, w) * sstep(.115, .02, w) * sstep(1.75, 1.9, x) * sstep(.80, .72, ay)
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
_PANE = tuple(CubicSpline(_ys, np.polyval(np.polyfit(np.r_[-_ys, _ys], np.r_[(_a := _back(_ys, _z)), _a], 6), _ys)) for _z in (1.262, 1.410))


def _top(x, y):
    zs = np.linspace(1.10, 1.80, 400)
    v = skin(x, y, zs)
    i = len(zs) - 1 - int(np.argmax(v[::-1] < 0))
    return zs[i] + (zs[i + 1] - zs[i]) * v[i] / (v[i] - v[i + 1])


_TERMS = [(i, j) for i in range(6) for j in (0, 2, 4)]
_rx, _ry = np.meshgrid(np.linspace(-1.78, .10, 48), np.linspace(0, .50, 14), indexing='ij')
_basis = lambda x, y: np.stack([(x + .8) ** i * (y * 2) ** j for i, j in _TERMS], -1)
_ROOF = np.linalg.lstsq(_basis(_rx.ravel(), _ry.ravel()), np.array([_top(a, b) for a, b in zip(_rx.ravel(), _ry.ravel())]), rcond=None)[0]
print_roof = lambda: np.abs(_basis(_rx.ravel(), _ry.ravel()) @ _ROOF - np.array([_top(a, b) for a, b in zip(_rx.ravel(), _ry.ravel())]))

# In front of and behind that fit the measured heights themselves, with their small ripples smoothed out.
_hx, _hy = np.linspace(-2.02, .30, 233), np.linspace(-.60, .60, 121)
_H = np.array([[_top(a, b) for b in _hy[60:]] for a in _hx])
_H = np.concatenate([_H[:, :0:-1], _H], 1)
_HS = RectBivariateSpline(_hx, _hy, gaussian_filter(_H, (2.5, 5), mode='nearest'), kx=3, ky=3)


def _roof(x, y):
    x, y = np.broadcast_arrays(np.clip(x, -1.85, .15), np.minimum(y, .56))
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
_BAR_TOP = arc([(0, 975), (171, 975.5), (300, 977), (383, 982.5), (482, 995), (602, 1011), (726, 1032), (786, 1046)], 20)
_BAR_LOW = arc([(787, 996), (776, 984), (661, 954), (599, 940), (569, 931), (553, 923), (535, 899), (510, 857), (488, 823), (472, 805), (455, 795.5), (438, 791), (395, 788.5), (200, 787), (0, 786)], 12)
BAR = mm([(-40, 975)] + _BAR_TOP + [(790, 1020)] + _BAR_LOW + [(-40, 786)])
MESH = mm([(-40, 924), (548, 924)] + arc([(541, 912), (531, 899), (505, 856), (484, 824), (470, 809), (454, 799.5), (438, 795), (395, 792.5), (200, 791), (0, 790)], 12) + [(-40, 790)])
DRL_MID = mm([(-40, 964), (124, 964), (311, 966), (372, 971.5), (420, 976), (456, 981), (459, 970), (441, 967), (416, 965.5), (361, 959), (311, 956), (0, 955), (-40, 955)])
DRL_OUT = mm([(775, 1027), (774, 1014), (766, 1010), (727, 1004.5), (683, 997), (636, 989), (561, 977), (552, 975.5), (542, 979.5), (518, 979), (469, 971.5), (462, 978), (464, 983), (517, 990.5), (546, 995), (585, 1001), (594, 998), (620, 999), (675, 1009), (726, 1018), (735, 1027), (765, 1033), (773, 1033)])
SLOT = [(-40, 749), (396, 749.5), (659, 757)]
POD = mm(SLOT + [(666, 766), (687, 814), (700, 838), (704, 852)] + arc([(710, 862), (725, 865), (751, 866), (772, 862), (787, 855), (803, 842), (813, 829), (819, 813), (824, 785), (829, 718)], 10) + [(833, 680), (838, 496), (838, 486), (811, 486), (722, 648), (683, 711), (674, 719), (625, 720.5), (385, 716), (-40, 716)])
LAMP = mm([(684.5, 765), (717, 842)] + arc([(722, 844.5), (776, 845), (793, 838), (806, 822), (812, 803), (817, 765)], 8)[:-1] + [(816, 764)])
FOG = mm([(697, 721), (826, 721), (828, 676), (727, 675)])
VENT = mm([(735, 655), (830, 655), (834, 505), (816, 505)])
LOW = mm([(-40, 667)] + arc([(0, 667), (249, 666.5), (447, 663.5), (478, 656), (497, 647.5), (516, 634)], 20) + arc([(554, 600), (611, 545), (637, 520), (655, 504)], 20) + arc([(664, 498), (679, 493), (743, 489.5), (811, 488.5), (900, 486)], 14) + [(1000, 484), (1000, 150), (-40, 150)])
SKID = mm([(-40, 424.5), (0, 424.5), (300, 424.5)] + arc([(440, 424.5), (480, 426), (515, 430.5), (550, 441), (587, 456)], 14) + [(599, 445), (633, 405), (648, 383), (-40, 383)])
CHIN = mm([(-40, 384), (648, 384), (650, 300), (640, 250), (-40, 250)])
OPEN_UP = MESH
bar_sd = region('yz', BAR, .0012, lambda x, ay, z: 1.55 - x)
mesh_sd = region('yz', MESH, .001, _front)
drl_mid_sd = region('yz', DRL_MID, .0006, _front)
drl_out_sd = region('yz', DRL_OUT, .0006, lambda x, ay, z: 1.55 - x)
pod_sd = region('yz', POD, .0015, _front)
head_sd = region('yz', LAMP, .003, _front)
fogbox_sd = region('yz', FOG, .004, _front)
vent_sd = region('yz', VENT, .003, _front)
dark_front_sd = region('yz', LOW, .001, lambda x, ay, z: 1.80 - x)
skid_front_sd = region('yz', SKID, .001, _front)
chin_sd = region('yz', CHIN, .001, _front)

# --- Rear, read off the tail-on frame; what wraps round the corner off the side-on one. ---
_rear = lambda x, ay, z: x + 1.55
BAND = mm([(-40, 1202)] + arc([(0, 1202), (291, 1201), (445, 1203), (522, 1208), (607, 1219.5), (670, 1227), (720, 1231), (760, 1230), (790, 1222)], 20) + arc([(819, 1208), (860, 1195), (960, 1170)], 20) + [(960, 1090), (823, 1083)]
          + [(803, 1072)] + arc([(761, 1079), (707, 1084.5), (595, 1091), (444, 1095), (200, 1095.5), (0, 1094)], 20) + [(-40, 1094)])
BAND_S = mm([(-1661, 1173)] + arc([(-1667, 1176), (-1785, 1208), (-1834, 1219), (-1906, 1228), (-2004, 1232), (-2076, 1229), (-2155, 1218), (-2300, 1203)], 20)
            + [(-2400, 1190), (-2400, 1088)] + arc([(-2300, 1088), (-2137, 1086), (-2061, 1076), (-2001, 1072), (-1951, 1084)], 20) + [(-1954, 1100), (-1948, 1108), (-1674, 1151), (-1661, 1157)])
LINE = mm([(-40, 1191), (440, 1190), (632, 1188), (680, 1186), (754, 1181), (794, 1172), (838, 1161), (838, 1159), (785, 1164.5), (750, 1169.5), (668, 1172), (440, 1173), (200, 1175), (-40, 1176)])
LINE_S = mm([(-1700, 1171), (-1870, 1175), (-1901, 1178), (-2062, 1181), (-2146, 1186), (-2300, 1190), (-2300, 1174), (-2165, 1172), (-2051, 1170), (-2015, 1166.5), (-1961, 1167), (-1873, 1164.5), (-1700, 1166)])
WING = mm([(815, 1088), (811, 1083), (796, 1078), (762, 1088), (730, 1095), (666, 1102), (508, 1109.5), (503, 1113), (506, 1117.5), (586, 1124), (665, 1125), (747, 1130), (747, 1150), (788, 1150), (799, 1132)])
WING_S = mm([(-1964, 1089), (-1969, 1083), (-2000, 1076), (-2022, 1076), (-2109, 1093), (-2147, 1097), (-2300, 1108), (-2300, 1126), (-2166, 1122), (-2092, 1130), (-2105, 1147), (-2102, 1151), (-2030, 1150), (-2018, 1146)])
PODR = mm([(877, 588), (874, 611), (874, 735), (869, 831), (864, 847), (853, 864), (810, 921), (805, 925), (802, 917), (805, 739), (807, 712), (838, 616), (840, 588)])
PODR_RED = mm([(864, 687), (819, 725), (811, 736), (808, 841), (810, 892), (813, 899), (827, 886), (851, 853), (858, 831), (863, 805), (866, 740)])
PODR_CLEAR = mm([(863, 766), (830, 771), (824, 765), (823, 757), (850, 728), (863, 718)])
SKID_R = mm([(-40, 559)] + arc([(0, 559), (300, 557.5), (462, 555), (520, 548.5), (552, 542), (575, 533), (593, 514)], 16) + [(596, 431), (595, 414), (588, 397)] + arc([(566, 408), (500, 416), (429, 421.5), (316, 424.5), (0, 425)], 20) + [(-40, 425)])
_rear_s = lambda x, ay, z: np.maximum(x + 1.55, .70 - ay)
band_sd = meet(region('yz', BAND, .001, _rear), region('xz', BAND_S, .001, _rear_s), .74, .80)
line_sd = meet(region('yz', LINE, .0005, _rear), region('xz', LINE_S, .0005, _rear_s), .74, .80)
wing_sd = meet(region('yz', WING, .0008, _rear), region('xz', WING_S, .0008, _rear_s), .755, .785)
podr_sd = region('yz', PODR, .001, lambda x, ay, z: x + 1.75)
podr_red_sd = region('yz', PODR_RED, .001, lambda x, ay, z: x + 1.75)
podr_clear_sd = region('yz', PODR_CLEAR, .001, lambda x, ay, z: x + 1.75)
skid_rear_sd = region('yz', SKID_R, .001, lambda x, ay, z: x + 2.0)
rear_low = curve([0, .268, .419, .496, .516, .546, .552, .637, .704, .732, .758, .849, .882, .960], [.713, .713, .711, .713, .717, .732, .722, .667, .618, .602, .596, .587, .580, .570])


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
belt_z = curve([1.17, 1.12, 1.0, .896, .806, .722, .65, .592, .52, .44, .375, .185, -.037, -.263, -.5, -.7, -.874, -1.1, -1.244, -1.337, -1.411, -1.47, -1.53, -1.60, -1.70, -1.80, -1.87, -1.92, -1.97, -2.03, -2.08, -2.15],
               [1.190, 1.180, 1.180, 1.176, 1.170, 1.160, 1.147, 1.137, 1.131, 1.129, 1.1315, 1.146, 1.164, 1.1815, 1.198, 1.2145, 1.229, 1.250, 1.265, 1.292, 1.313, 1.332, 1.340, 1.343, 1.3475, 1.349, 1.346, 1.341, 1.333, 1.320, 1.307, 1.284])
rear_belt = curve([0, .235, .396, .423, .467, .548, .629, .661, .698, .748, .775], [1.267, 1.266, 1.271, 1.2755, 1.287, 1.311, 1.337, 1.344, 1.345, 1.324, 1.308])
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
QUARTER = outline(mm([(-1290, 1312), (-1345, 1330), (-1440, 1362), (-1508, 1386), (-1540, 1400), (-1500, 1440), (-1430, 1474), (-1340, 1498), (-1214, 1530)]), .012)
DLO = outline(mm([(800, 1190)] + arc(_WT[3:-1], 60)[::1] + [(-348, 1600), (-700, 1601), (-1041, 1594), (-1080, 1588), (-1235, 1270), (-1100, 1256), (-874, 1236), (-500, 1205), (-263, 1188), (-37, 1171), (185, 1153), (375, 1138), (520, 1137), (650, 1153)]), .003)
_HF, _HR = (-.018, 1.0235), (-1.031, 1.0935)
HANDLES = (_HF, _HR)
FUEL = outline(mm([(-1461, 951), (-1669, 953), (-1669, 1115), (-1461, 1110)]), .034)
SIDE_ONLY = .40


def black_top_sd(x, y, z):
    """The black upper body: everything above the waistline, behind the bonnet."""
    ay = np.abs(y)
    t = sstep(-1.80, -1.92, x)
    low = belt_z(x) * (1 - t) + rear_belt(ay) * t
    return np.maximum(low - z, (x - cowl_x(ay)) * .9)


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


GLASS_R = mm([(-40, 1326)] + arc([(0, 1326), (300, 1328), (400, 1337), (470, 1357), (515, 1390), (528, 1430), (518, 1475), (490, 1512), (440, 1533), (300, 1542), (0, 1545)], 20) + [(-40, 1545)])
GLASS_E = mm([(-40, 1269)] + arc([(0, 1269), (235, 1268), (396, 1273), (467, 1289), (548, 1313), (629, 1339)], 20) + arc([(637, 1345), (632, 1380), (622, 1420), (605, 1460), (585, 1490), (555, 1520)], 20) + [(520, 1575), (-40, 1598)])
_pane = region('yz', GLASS_R, .002, lambda x, ay, z: x + 1.70)
_pane_e = region('yz', GLASS_E, .002, lambda x, ay, z: np.maximum(x + 1.70, x - (-1.86 + (1.56 - z) * .9)))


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


roof_low = curve([.40, .259, .111, -.037, -.185, -.348, -.7, -1.04, -1.4, -1.68, -1.75], [1.50, 1.512, 1.567, 1.601, 1.615, 1.618, 1.620, 1.611, 1.579, 1.549, 1.549])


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
    dig((X > 1.88) & (Z < .67) & (Z > .48), vent_sd, .034, .003)
    dig((X > 1.80) & (Z < .69), dark_front_sd, .0030, .002)
    dig((X > 1.90) & (Z < .69) & (Z > .41), lambda a, b, c: np.maximum(np.maximum(dark_front_sd(a, b, c) + .004, .006 - skid_front_sd(a, b, c)), np.maximum(.428 - c, np.abs(b) + .55 * (c - .50) - .655)), .024, .004)
    dig(tail & (Z > 1.03) & (Z < 1.27), band_sd, .0050, .002)
    dig((X < -1.75) & (Z < .96), podr_sd, .020, .003)
    dig((X < -1.85) & (Z < .76), dark_low_sd, .0040, .002)
    dig((X < -2.05) & (Z < .705) & (Z > .50), lambda a, b, c: np.maximum(np.maximum(.012 - skid_rear_sd(a, b, c), c - .672 + .35 * np.maximum(np.abs(b) - .46, 0)), np.maximum(np.abs(b) - .60, .53 - c)), .014, .010)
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


gate_y = curve([.60, .715, .720, .732, .750, .770, .785, .800, .820, .850, .900, .950, 1.0, 1.05, 1.10, 1.20, 1.23, 1.26, 1.30, 1.34, 1.355, 1.375, 1.40, 1.70],
               [.50, .515, .530, .547, .565, .590, .607, .620, .629, .634, .640, .644, .647, .650, .653, .660, .665, .668, .673, .676, .682, .74, .90, 1.10])
# Slanted at the foot of the rear pillar, so the lid's corner lifts clear of it.
gate_x = curve([.30, 1.235, 1.255, 1.352, 1.385, 1.42, 1.468, 1.50, 1.54, 1.562, 1.59, 1.615, 1.64, 1.80], [-1.40, -1.40, -1.68, -1.872, -1.840, -1.800, -1.757, -1.720, -1.690, -1.672, -1.661, -1.656, -1.654, -1.654])
GATE_LOW = .7105


def tailgate_region(x, y, z):
    ay = np.abs(y)
    r = smax((ay - gate_y(z)) * .80, GATE_LOW - z, .012)
    return np.maximum(r, np.maximum((x - gate_x(z)) * .80, x + 1.62))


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


_SF, _SR = np.array([(1.750, .999), (1.602, .833)]), np.array([(-1.955, 1.082), (-1.688, .802)])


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
