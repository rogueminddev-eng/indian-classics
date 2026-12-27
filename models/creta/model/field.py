"""Signed-distance description of the Hyundai Creta (2024 face-lift, India).

Units are metres. +x points forward, +y to the car's left, +z up and the
ground is z = 0. The middle of the wheelbase sits at x = 0. Every function
accepts broadcastable NumPy arrays, so the same field drives marching cubes,
surface anchors for trim placement and the ground shadow.

Published figures: 4.330 m long, 1.790 m wide, 1.635 m tall with its roof rails, 2.610 m wheelbase; 17-inch
wheels with 215/60 R17 tyres. The skin (skin.npz) was carved from the outlines of the maker's 36-frame
turntable pictures; the depth of the doors, which outlines cannot show, was triangulated from marks seen in
several frames. Lamps, doors, glass and trim were traced on those pictures, in pixels, and are carried on to
the skin through the solved camera.
"""
from pathlib import Path

import numpy as np
from numba import njit
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import spline_filter, map_coordinates

WHEELBASE = 2.610
AXLE_X = WHEELBASE / 2
AXLES = (AXLE_X, -AXLE_X)
AXLE_Z = (.337, .337)            # loaded radii, front and rear
TRACK_Y = (.780, .782)
WHEELHOUSE = (.480, .610)        # inner walls, front and rear: the front ones leave room to steer
SHELL = 0.02
GAP = 0.0030
EDGE = 0.0035
HALF_W = 0.895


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


# --- The maker's turntable: one fixed camera, the car turned by the angle noted for each frame. The pictured car is a
# little wider and taller for its length than the published one, so heights and widths pass through a scale. ---
_F, _D, _H, _P, _X0, _T = [2272.954352, 11.940320, 1.379196, 0.054296, 0.005773, 0.000249]
SY, SZ, HUB = .978, .965, .337
ANGLE = {0: 82.180, 3: 56.449, 4: 47.930, 5: 39.392, 6: 30.889, 8: -0.029, 22: -144.502, 24: -163.629, 26: -182.780, 28: 157.965, 30: 138.953, 35: 90.689}
CX, CY = 560., 212.5
_c, _s, _ct, _st = np.cos(_P), np.sin(_P), np.cos(_T), np.sin(_T)


def shot(frame, x, y, z):
    """Where a point shows in a frame, and the metres one pixel covers there. Either side counts as the one in view."""
    a = np.radians(ANGLE[frame])
    y, z = np.abs(y) / SY, HUB + (z - HUB) / SZ
    x = x - _X0
    x, z = x * _ct - z * _st, x * _st + z * _ct
    d, h = _D - x * np.cos(a) - y * np.sin(a), z - _H
    k = np.maximum(d * _c - h * _s, .5) / _F
    return CX + (y * np.cos(a) - x * np.sin(a)) / k, CY - (h * _c + d * _s) / k, k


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


def _ray(frame, p):
    a = np.radians(ANGLE[frame])
    r, up = (p[:, 0] - CX) / _F, (CY - p[:, 1]) / _F
    dt, dh = _c + up * _s, up * _c - _s           # per metre of depth: towards the car, and up

    def at(t):
        w, q, z = _D - dt * t, r * t, _H + dh * t
        x, y = w * np.cos(a) - q * np.sin(a), w * np.sin(a) + q * np.cos(a)
        x, z = x * _ct + z * _st + _X0, z * _ct - x * _st
        return x, y * SY, HUB + (z - HUB) * SZ
    return at


def lift(frame, pixels, depth=0., fn=None):
    """Points of a frame carried back on to the skin, `depth` below it, given on the left side."""
    p = np.array(pixels, float)
    fn = fn or skin
    at = _ray(frame, p)
    t = np.full(len(p), _D - 3.0)
    for _ in range(400):
        x, y, z = at(t)
        t = t + np.clip((fn(x, y, z) + depth) * .6, -.02, .03)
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


#@@A
def side_px(pts, frame=35):
    """A side outline in (x, z) from pixels of the side-on frame."""
    q = lift(frame, pts)
    return [(float(a), float(b)) for a, b in q[:, [0, 2]]]


def side_plane(pts, y0=.862, frame=35):
    """The same for marks near the lower edge, where the skin turns under: read on a plane instead."""
    q = on_plane(frame, pts, y0)
    return [(float(a), float(b)) for a, b in q[:, [0, 2]]]


MIDDLE = {8: 560.25, 26: 584.}


def yz_px(pts, frame):
    """A front or rear outline in (y, z); points on the middle line are pushed across it."""
    q = lift(frame, pts)
    return [(-.05 if abs(u - MIDDLE[frame]) < 1.5 else float(a), float(b)) for (u, _), (a, b) in zip(pts, q[:, [1, 2]])]


def _circle(pts):
    p = np.array(side_plane(pts, .885))
    s = np.linalg.lstsq(np.c_[2 * p, np.ones(len(p))], (p ** 2).sum(1), rcond=None)[0]
    return float(s[0]), float(np.sqrt(s[2] + s[0] ** 2 + s[1] ** 2)), float(s[1])


# Wheel arches: centre x, radius, centre z, from points round their lips.
ARCHES = (_circle([(214.5, 266), (219, 250), (229, 233.6), (242.7, 222.7), (264.5, 215.8), (291.8, 213.6), (321, 215), (341, 221.8), (355.5, 235.5), (364.5, 251.8), (370, 268)]),
          _circle([(751, 253), (756.4, 238.6), (769, 224), (787, 214), (805.5, 210), (831, 209.2), (860, 212.3), (876.4, 218.3), (889, 228.6), (898, 244), (901, 251.4)]))
floor_z = curve([2.2, 2.10, 1.95, 1.75, 1.0, .85, -.85, -1.0, -1.65, -1.85, -2.0, -2.15], [.300, .290, .275, .268, .290, .305, .312, .320, .365, .385, .410, .44])


def lower_outer(x, y, z):
    """The complete skin, without lamp, grille or plate recesses."""
    ay = np.abs(y)
    f = skin(x, y, z)
    f = smax(f, floor_z(x) - z, .03)
    # Black cladding stands a little proud round the arches and along the sills; the bright sill strip further still.
    side = sstep(.55, .62, ay)
    f = f - .0050 * side * sstep(.0015, -.0035, sd_poly(x, z, CLAD))
    f = f - .0100 * side * sstep(.0030, -.0060, sd_poly(x, z, SILL))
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


CLAD = side_plane([(184, 277.5), (198, 277.5)] + arc([(199, 268), (204.5, 241), (212.7, 223.6), (230, 210), (257, 201), (290, 197), (322.7, 198), (344.5, 203.6), (361, 214.5), (373.6, 228), (384.5, 252), (387, 264.5), (389, 279)], 6)
                  + [(457, 277.6), (512, 275.5), (603, 272.7), (700, 270), (731, 268.6)]
                  + arc([(734.5, 249.5), (742, 227), (751, 214), (765.5, 204), (783.6, 195.5), (803, 189.5), (823.6, 187), (852.7, 187.7), (871, 191.4), (889, 198.6), (905.5, 207.7), (914.5, 216.8), (922, 230), (926, 249)], 6)
                  + [(985, 246), (985, 345), (130, 345), (130, 277.5)], .872)
SILL = side_plane([(401, 300), (408, 294.5), (421, 291.6), (512, 289), (603, 286.4), (690, 285), (697, 285.6), (706, 289), (715, 295), (722, 300.5), (723, 304), (403, 306)], .862)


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


# --- Front, traced on frames 8 (nose on) and 6 (three-quarter). ---
LAMP = [(386, 183), (436, 181), (480, 178), (518, 175.8), (511.7, 183.5), (505, 195), (500, 198.2), (480, 200.7), (452, 203.8), (430, 205.5), (406, 203.5), (409, 191), (386, 190)]
DRL_IN = [(389.5, 185), (435.8, 183.8), (430, 199.7), (408.8, 199.7), (412, 188.6), (389.5, 188)]        # daytime lamp: the inner L
DRL_OUT = [(439.7, 185), (507.5, 179.7), (500.3, 193.3), (473, 196), (477.3, 185.4), (439.7, 187.4)]      # and the outer C round the indicator
FLASHER = [(440.8, 189), (475, 186.6), (471, 197), (435.8, 198.2)]
STRIP = [(560.25, 184.5), (641, 184.7), (641, 190.6), (560.25, 190.6)]                                   # the light bar across the nose
BEZEL = [(500.3, 214.4), (451.7, 220), (447.4, 223.3), (445, 233.3), (445.5, 268), (450, 273), (461.7, 299), (507.5, 299), (500.8, 262)]
LENS = [(493.3, 220.8), (455, 223.8), (450.8, 229.5), (449, 264), (493.3, 261.7)]
VENT = [(452, 275.5), (496, 275), (505.5, 297), (463.5, 297)]
GRILLE = [(560.25, 191.8), (667, 191.8), (668.5, 203), (688, 205.5), (687, 249), (682, 255.2), (660, 257.8), (560.25, 258.4)]
BAND = [(560.25, 266.3), (703, 265.8), (705, 272), (560.25, 273)]                                         # dark strip that carries the plate
SKID = [(560.25, 272.6), (704.5, 271.6), (711, 293), (716.5, 317.5), (716.5, 330.5), (690, 332.5), (560.25, 334)]
HORN = [(672, 285.7), (692, 285.7), (701, 322), (695.5, 324), (687.5, 293.7), (677.5, 293.7)]
INTAKE = [(560.25, 285.6), (664.3, 285.6), (664.3, 319.6), (560.25, 319.6)]

CORNER = [(436, 270), (452, 270.5), (464, 300), (436, 300)]                                             # black between the skid plate and the vent
PLATE_Y = .457                                                                                         # the grille's grey end plates lie outside this
lamp_sd = on_frame(6, LAMP, 1.0, 1, .30)
bezel_sd = on_frame(6, BEZEL, 1.2, 1, .40)
low_sd = on_frame(6, LENS, 2.5, 1, .40)
vent_sd = on_frame(6, VENT, 1.0, 1, .40)
GRILLE_YZ, BAND_YZ, SKID_YZ, HORN_YZ, INTAKE_YZ, STRIP_YZ = (yz_px(p, 8) for p in (GRILLE, BAND, SKID, HORN, INTAKE, STRIP))
corner_sd = on_frame(6, CORNER, .8, 1, .40)
grille_sd, band_sd, skid_sd = poly_yz(GRILLE_YZ, .003), poly_yz(BAND_YZ, .002), poly_yz(SKID_YZ, .004)
horn_sd, intake_sd, strip_sd = poly_yz(HORN_YZ, .003), poly_yz(INTAKE_YZ, .004), poly_yz(STRIP_YZ, .001)
CLAD_FRONT = float(np.mean(lift(6, [(462, 299.5), (480, 299.5), (500, 299.3)])[:, 2]))      # below this the corners are black


def headlamp_sd(x, y, z):
    """The upper unit: daytime lamps and indicator, joined to the bar across the nose."""
    f = np.minimum(lamp_sd(x, y, z), np.maximum(strip_sd(y, z), 1.5 - x))
    return np.maximum(f, .006 - sd_poly(x, y, _BONNET))        # clear of the bonnet's edge


# --- Rear, traced on frames 26 (straight on) and 30 (three-quarter). ---
TAIL = [(682.2, 143.8), (688, 139.8), (706, 135.8), (744, 133), (800, 131), (800, 167.8), (762, 167.6), (696, 166.4), (690.5, 158)]
PANEL = [(584., 136.8), (440, 136.8), (440, 166.6), (584., 167.2)]             # the black panel right across the gate
RED_BAR = [(584., 143.8), (441.5, 144.3), (441.5, 160.5), (458, 160.5), (458, 148), (584., 147.4)]
RED_OUT = [(720, 145.4), (757.5, 143.8), (757.5, 147.2), (740.6, 149), (740, 160.4), (720, 160.4)]
FLASH_GATE = [(442.5, 161), (457.5, 161), (457.5, 163.8), (442.5, 163.8)]
FLASH_OUT = [(728, 161), (757, 160.8), (757, 163.5), (728, 163.8)]
RECESS = [(584., 168.5), (497, 168.4), (485.5, 168.2), (500, 206), (520, 210), (584., 210)]
REFLECTOR = [(718, 235.5), (727, 235.5), (721, 264.5), (707.6, 264)]
POD = [(713, 231.5), (755.5, 232), (749, 267), (703, 270)]
SKID_REAR = [(584., 243.8), (441, 244.2), (432.5, 247), (427, 260), (421.5, 277), (420.5, 309.5), (584., 309.8)]
MESH = [(584., 250), (477, 250), (477, 268.6), (584., 268.6)]
HORN_REAR = [(463, 255), (445, 255.3), (441.5, 258), (435, 285), (438.5, 286), (445, 263.5), (460, 263.5)]
tail_side = on_frame(30, TAIL, 1.0, -1, .58)
FOOTR = [(557.5, 281.5), (490, 281.5), (486, 285), (485, 309), (557.5, 309)]                              # one of the two dark panels in its foot
PANEL_YZ, RED_YZ, FLASH_YZ, RECESS_YZ, SKIDR_YZ, MESH_YZ, HORNR_YZ, FOOTR_YZ = (yz_px(p, 26) for p in (PANEL, RED_BAR, FLASH_GATE, RECESS, SKID_REAR, MESH, HORN_REAR, FOOTR))
panel_sd, red_sd, flash_sd, recess_sd = poly_yz(PANEL_YZ, .003), poly_yz(RED_YZ, .001), poly_yz(FLASH_YZ, .001), poly_yz(RECESS_YZ, .010)
skidr_sd, mesh_sd, hornr_sd, footr_sd = poly_yz(SKIDR_YZ, .005), poly_yz(MESH_YZ, .003), poly_yz(HORNR_YZ, .003), poly_yz(FOOTR_YZ, .004)
pod_sd, reflector_sd = on_frame(30, POD, 1.0, -1, .45), on_frame(30, REFLECTOR, .8, -1, .45)
CLAD_REAR = float(np.mean(lift(30, [(662, 266), (690, 266)])[:, 2]))
BAND_REAR = float(np.mean(lift(26, [(470, 227), (560, 227)])[:, 2]))      # top of the black band across the bumper
_br = lift(30, [(693, 266), (703, 246), (712.5, 229), (745, 225.4), (765, 223.8)])
rear_black = curve(_br[:, 1][::-1], _br[:, 2][::-1])                       # its edge, over the half width

# The tailgate's shut line: low part from frame 26, beside the glass and over the roof from frame 30.
_G = np.vstack([lift(26, [(440, 222), (440, 200), (440, 170), (440, 140), (436.5, 128)]), lift(30, [(720, 112.7), (711, 97), (702.7, 82.7), (695, 69)])])
_g = _G[:, 1:][np.argsort(_G[:, 2])]
gate_y = curve(np.r_[.35, _g[:, 1], 1.8], np.r_[_g[0, 0], _g[:, 0], _g[-1, 0] - .02])
GATE_LOW = float(lift(26, [(520, 242.3)])[0, 2])
BACK_LOW = float(lift(26, [(582, 119.4)])[0, 2])
GATE_FRONT = float(side_px([(860, 51.5)])[0][0])                              # where it crosses the roof


def tail_sd(x, y, z):
    if np.min(x) > -1.35:
        return np.broadcast_to(np.asarray(x) + 1.42, np.broadcast(x, y, z).shape).copy()
    return np.minimum(tail_side(x, y, z), np.maximum(panel_sd(y, z), x + 1.7))


# --- Sides, traced on frame 35 (side on). ---
_TOP = [(620, 48.3), (566, 48), (541, 48.2), (527, 51), (500.9, 65.8), (457.3, 93), (435.5, 106.6), (392, 138)]
_FRONT = arc([(389.6, 141.5), (387.4, 149), (384.5, 159), (381.3, 173.6), (380.4, 190), (380.9, 208), (383.3, 228), (386.7, 246.4), (390, 264.5), (393, 279)], 10) + [(399, 291.3)]
_BPX = [(603.6, 286.2), (600.9, 273.6), (600.6, 262), (601.6, 240), (601.8, 211.8), (602.4, 181), (605.1, 151.8), (608.2, 130), (611, 108), (615.5, 83), (620.9, 48.3)]
_B = side_px(_BPX[1:]);  _B = side_plane(_BPX[:1]) + _B
_REAR = arc([(751, 52.3), (769, 56.4), (780, 61), (790, 68.6), (804, 84.5), (815.5, 99), (821, 106), (824.6, 115), (825, 122.3), (822.7, 133.2), (818.2, 147.7), (810.9, 166), (803.6, 182.3), (799, 193.2), (795.5, 203.2)], 10)
_REAR2 = [(793.6, 206.8), (780, 212.3), (767.3, 219.5), (756.4, 229.5), (747.3, 242.3), (742.7, 256.8), (740.5, 270)]
FRONT_DOOR = outline(_B + side_px(_TOP[1:] + _FRONT[:-1]) + side_plane(_FRONT[-1:]), .006)
REAR_DOOR = outline(_B + side_px([(700, 49)] + _REAR) + side_plane(_REAR2 + [(740, 284.3)], .875), .006)
BELT_PX = [(392, 139.4), (453.6, 136), (530, 129.6), (600, 125.8), (626, 124.6), (660, 122.8), (700, 120.4), (747, 116.6), (769, 113), (787, 109), (802, 105), (817, 99.8)]
DLO = outline(side_px(BELT_PX[::-1] + _TOP[::-1] + [(700, 49)] + _REAR[:next(i for i, p in enumerate(_REAR) if p[1] > 98)]), .003)
FRONT_WINDOW = outline(side_px([(454, 133.5), (449.5, 106), (470, 91.5), (500, 73), (531, 57.3), (608, 55.8), (603, 90), (594, 124)]), .008)
REAR_WINDOW = outline(side_px([(630.5, 123), (634, 56), (700, 57), (757, 60), (755.5, 90), (754, 113.5), (700, 118.3)]), .008)
QUARTER_WINDOW = outline(side_px([(763, 111.5), (766.5, 62), (780, 67.5), (793, 80.5), (806, 98.5), (795, 104)]), .005)
FUEL = outline(side_px([(838.2, 138.4), (884.8, 138.4), (884.8, 170.6), (838.2, 170.6)]), .036)
# The bright strip over the doors that widens into the rear pillar.
GARNISH = outline(side_px([(527, 48.2), (548, 43.6), (584.5, 42), (639, 41.8), (700, 42.2), (751, 44), (787, 46.3), (811, 48.8), (820, 51.4), (831, 57.7), (842, 65), (850, 69.8), (871, 87), (902.7, 110.3), (878, 109.2), (842, 105.5), (821, 103.4)]
                         + [(816, 98.8), (804.5, 83.5), (791.5, 66.8), (782.5, 59.3), (770, 54.8), (751, 50.7), (700, 47.6), (640, 46.8), (566, 46.8)]), .0015)
QUARTER_BLACK = outline(side_px([(851, 69.6), (874.5, 62.8), (897, 58.4), (906, 70), (935, 112), (903.5, 110.6)]), .001)
ROOF = outline(side_px([(527, 48), (548, 43.2), (584.5, 41.6), (639, 41.4), (700, 41.8), (751, 43.6), (787, 45.9), (811, 48.4), (820, 51), (831, 57.3), (842, 64.6), (850.5, 69.4), (874.5, 62.8)]) + [(-1.70, 1.45), (-1.70, 1.80), (.75, 1.80), (.52, 1.52)], .001)
_HF, _HR = lift(35, [(566.8, 159.8), (778.3, 149.3)])
HANDLES = ((float(_HF[0]), float(_HF[2])), (float(_HR[0]), float(_HR[2])))
CUPS = [tuple(float(v) for v in q) for q in side_px([(562.5, 160.5), (775.5, 150)])]
CREASE = np.array(side_px([(425, 184.5), (450, 183.4), (530, 179.4), (603, 176), (660, 172.3), (688, 170.4)]))
crease_z = curve(CREASE[:, 0], CREASE[:, 1])
FLARES = [np.array(side_px(arc(p, 8))) for p in ([(203, 226), (208, 217), (224.5, 204.5), (253.6, 192), (290, 187.8), (322.7, 190), (344.5, 197), (362.7, 210), (382.7, 229)],
                                                 [(742, 222), (751, 209.5), (767, 198), (789, 187.5), (812, 182.8), (836, 181.4), (860, 183.4), (880, 189), (897, 199), (910, 212), (918, 225)])]
SIDE_ONLY = .40
_b = np.array(side_px(BELT_PX))
belt_z = curve(_b[:, 0], _b[:, 1])


# Windscreen: its side edge and header, on frame 8.
_e = lift(8, [(711, 138), (699, 114), (688, 93), (677, 72), (667.5, 53.5)])
_e = _e[np.argsort(_e[:, 2])]
_fit = np.polyfit(_e[:, 2], _e[:, 1], 1)
_R = lift(8, [(570, 49), (600, 49.2), (630, 49.8), (655, 50.8)])
_rf = np.polyfit(_R[:, 1] ** 2, _R[:, 0], 1)


def pillar_y(z):
    """The windscreen's edge against the A-pillar."""
    return _fit[0] * z + _fit[1]


def cowl_x(y):
    return 1.165 - .38 * y * y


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
    """The windscreen and its black cowl, out to the paint."""
    f = np.maximum((np.abs(y) - pillar_y(z)) * .92, np.maximum((x - cowl_x(y)) * .75, (roof_front(y) - x) * .9))
    return np.maximum(f, .95 - z)


def screen_cut(x, y, z):
    f = smax((np.abs(y) - pillar_y(z) + .022) * .92, np.maximum(x - (1.035 - .38 * y * y), roof_front(y) + .038 - x), .03)
    return np.maximum(f, .95 - z)


BACK_TOP = 1.468


def backlight_edge(x, y, z):
    f = np.maximum(np.abs(y) - gate_y(z) + .004, BACK_LOW + .03 * y * y - z)
    return np.maximum(f, np.maximum(z - BACK_TOP - .035, x + 1.50))


def backlight_cut(x, y, z):
    f = smax(np.abs(y) - gate_y(z) + .038, np.maximum(BACK_LOW + .030 + .05 * y * y - z, z - BACK_TOP + .030 + .10 * y * y), .05)
    return np.maximum(f, x + 1.50)


def windows(x, y, z):
    w = np.minimum(side_windows(x, y, z), screen_cut(x, y, z))
    return np.minimum(w, backlight_cut(x, y, z))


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


def solid(x, y, z):
    ay = np.abs(y)
    f = lower_outer(x, y, z)
    front, rear = 1.0 - x, x + 1.0
    nose, back = np.max(x) > 1.35, np.min(x) < -1.3
    if nose:
        f = recess(f, np.maximum(bezel_sd(x, y, z), front), .006, .003)
        f = recess(f, np.maximum(low_sd(x, y, z), front), .045, .003)
        f = recess(f, np.maximum(vent_sd(x, y, z), front), .030, .004)
        f = recess(f, np.maximum(headlamp_sd(x, y, z), front), .034, .003)
        f = recess(f, np.maximum(grille_sd(y, z), front), .016, .006)
        f = recess(f, np.maximum(np.maximum(grille_sd(y, z), ay - PLATE_Y), front), .070, .003)
        f = recess(f, np.maximum(band_sd(y, z), front), .006, .003)
        f = recess(f, np.maximum(intake_sd(y, z), front), .075, .006)
        f = recess(f, np.maximum(horn_sd(y, z), front), .010, .005)
        for q in (.115, .46):              # the two creases that run up the bonnet
            f = f - .0035 * np.exp(-((ay - q - .05 * (1.2 - x)) / .030) ** 2) * sstep(1.95, 1.75, x) * sstep(.95, 1.05, z) * sstep(1.10, 1.25, x)
    if back:
        f = recess(f, tail_sd(x, y, z), .012, .003)
        f = recess(f, np.maximum(recess_sd(y, z), rear), .020, .018)
        f = recess(f, np.maximum(pod_sd(x, y, z), rear), .012, .006)
        f = recess(f, np.maximum(reflector_sd(x, y, z), rear), .020, .003)
        f = recess(f, np.maximum(mesh_sd(y, z), rear), .012, .004)
        f = recess(f, np.maximum(hornr_sd(y, z), rear), .010, .005)
        f = recess(f, np.maximum(footr_sd(y, z), rear), .008, .004)
    for hx, hz in CUPS:
        q = np.sqrt(((x - hx) / .080) ** 2 + ((z - hz) / .048) ** 2)
        f = f + np.where(ay > .5, .015 * sstep(1.0, .45, q), 0)
    # A shallow groove under the handles, and the raised rim round each arch.
    on = sstep(.60, .70, ay)
    d = z - crease_z(x)
    f = f + on * .0045 * sstep(CREASE[-1, 0], CREASE[-1, 0] + .10, x) * sstep(CREASE[0, 0], CREASE[0, 0] - .10, x) * sstep(-.030, .004, d) * sstep(.016, .004, d)
    f = recess(f, side_cut(x, y, z, DLO), .004, .003)
    f = recess(f, side_cut(x, y, z, QUARTER_BLACK), .002, .002)
    f = recess(f, screen_edge(x, y, z), .003, .003)
    f = recess(f, backlight_edge(x, y, z), .003, .003)
    return f


def door_region(x, y, z, outline, sign):
    reach = .085 + .060 * sstep(1.42, 1.50, z)
    return np.maximum(rounded(x, z, *outline), half_width(x, z) - reach - sign * y)


DOORS = {"Door FL": (FRONT_DOOR, 1), "Door FR": (FRONT_DOOR, -1),
         "Door RL": (REAR_DOOR, 1), "Door RR": (REAR_DOOR, -1)}


# The bonnet's shut line: across the nose above the light bar, along the lamp, over the wing and up to the screen.
_NX = np.linspace(563, 722, 34)
_N = lift(8, np.c_[_NX, np.interp(_NX, [563, 640, 665, 690, 706, 722], [182.2, 182.0, 181.3, 180.0, 178.6, 176.6])])
_L = lift(35, [(202, 170.2), (221, 164.3), (239, 159.3), (266.4, 154.8), (293.6, 151.6), (319, 148.3), (333.6, 146.2), (340, 143.4)])
_N[:, 0] = np.minimum.accumulate(_N[:, 0])
_half = [(float(_N[0, 0]) + .001, 0.)] + [(float(a), float(b)) for a, b in np.r_[_N, _L][:, :2]]
_BONNET = _half + [(cowl_x(b) + .012, b) for b in (.60, .45, .30, .15, 0.)]
_BONNET = np.array(_BONNET + [(a, -b) for a, b in _BONNET[::-1][1:-1]])
BONNET_LOW = float(np.min(_N[:, 2])) - .06


def bonnet_region(x, y, z):
    # The front edge is undercut, so the bonnet can swing up and forward off its shut line.
    back = .34 * np.clip(-lower_outer(x, y, z), 0, .05) * sstep(1.55, 1.85, x)
    # Only the panel itself: the lamp bowls beneath its edge stay with the body.
    return np.maximum(np.maximum(sd_poly(x + back, y, _BONNET), BONNET_LOW - z), -lower_outer(x, y, z) - .034)


def tailgate_region(x, y, z):
    ay = np.abs(y)
    r = smax((ay - gate_y(z) - .30 * sstep(1.50, 1.56, z)) * .92, GATE_LOW - z, .008)
    return np.maximum(r, x - GATE_FRONT + .62 * np.clip(1.52 - z, 0, .45))      # only the door's own thickness, clear of the wheel arches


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


_SF, _SR = np.array(side_px([(197, 181), (243, 221)])), np.array(side_px([(928.5, 159.8), (876.4, 218)]))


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


def pillar_sd(x, y, z):
    """The windscreen pillars, black between the glass and the doors."""
    ay = np.abs(y)
    f = np.maximum(np.maximum(-sd_poly(x, z, ROOF[0]), np.maximum(1.118, belt_z(x) + .002) - z), np.maximum(.44 - ay, np.maximum(x - .99, .15 - x)))
    return np.maximum(f, sd_poly(x, z, FRONT_DOOR[0]) - .16)


#@@B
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
