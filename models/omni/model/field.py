"""Signed-distance description of the Maruti Omni (Suzuki Carry van body).

Units are metres. +x points forward, +y to the car's left, +z up and the
ground is z = 0. The middle of the wheelbase sits at x = 0. Every function
accepts broadcastable NumPy arrays, so the same field drives marching cubes,
surface anchors for trim placement and the ground shadow.

Published figures: 3.370 m long, 1.410 m wide, 1.640 m tall, 1.840 m wheelbase,
1.205 / 1.200 m track on 12-inch wheels. Everything else was measured from six
photographs of this body, solved together (cameras and symmetric 3D points)
without using the model.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import spline_filter, map_coordinates

WHEELBASE = 1.840
AXLE_X = WHEELBASE / 2
AXLES = (AXLE_X, -AXLE_X)
AXLE_Z = (.256, .256)            # loaded radii, front and rear
TRACK_Y = (.6025, .600)
ARCHES = ((.917, .292, .290), (-.888, .310, .275))   # wheel arch: centre x, radius, centre z
WHEELHOUSE = (.385, 0.47)   # inner walls, front and rear: the front ones leave room to steer
SHELL = 0.02
GAP = 0.004
EDGE = 0.005
HALF_W = 0.705


def curve(xs, ys):
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    order = np.argsort(xs)
    f = PchipInterpolator(xs[order], ys[order], extrapolate=True)
    lo, hi = min(xs), max(xs)
    return lambda x: f(np.clip(x, lo, hi))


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


# Side silhouette on the centre line, from the chin over the roof to the tail.
_FRONT = [(1.480, .275), (1.560, .285), (1.605, .330), (1.625, .45), (1.638, .58), (1.645, .70), (1.638, .80), (1.612, .890), (1.565, .985),
          (1.502, 1.080), (1.480, 1.105), (1.300, 1.330), (1.125, 1.548), (1.095, 1.577), (1.035, 1.600), (.900, 1.613), (.500, 1.626), (.0, 1.630),
          (-.50, 1.624), (-.90, 1.606), (-1.20, 1.578), (-1.262, 1.567)]
_BACK = [(-1.280, 1.545), (-1.318, 1.470), (-1.385, 1.290), (-1.432, 1.100), (-1.452, .95), (-1.465, .80), (-1.472, .60), (-1.468, .42), (-1.440, .350)]


def _spline(p, step=.004):
    p = np.asarray(p, float)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    # Smoothed a little so measuring noise does not ripple the reflections.
    from scipy.interpolate import splprep, splev
    tck, _ = splprep(p.T, u=d, s=len(p) * .0015 ** 2, k=3)
    return np.stack(splev(np.linspace(0, d[-1], int(d[-1] / step)), tck), 1)


def _profile_grid():
    from skimage.measure import points_in_poly
    from scipy.spatial import cKDTree
    f, b = _spline(_FRONT), _spline(_BACK)
    ring = np.concatenate([f, b, [(-1.38, .10), (1.38, .10)]])
    G = .005
    xs, zs = np.arange(-1.8, 1.9 + G, G), np.arange(-.1, 2.0 + G, G)
    X, Z = np.meshgrid(xs, zs, indexing='ij')
    q = np.stack([X.ravel(), Z.ravel()], 1)
    d2 = np.full(len(q), 1e9)
    near = cKDTree(np.concatenate([np.linspace(ring[i], ring[(i + 1) % len(ring)], max(2, int(np.hypot(*(ring[(i + 1) % len(ring)] - ring[i])) / .0004)))
                                   for i in range(len(ring))]))
    d = near.query(q)[0]
    s = np.where(points_in_poly(q, ring), -1., 1.)
    return xs[0], zs[0], G, spline_filter((d * s).reshape(X.shape), 3)


_X0, _Z0, _G, _GRID = _profile_grid()


def profile(x, z):
    x, z = np.broadcast_arrays(x, z)
    c = np.stack([((x - _X0) / _G).ravel(), ((z - _Z0) / _G).ravel()])
    return map_coordinates(_GRID, c, order=3, prefilter=False, mode='nearest').reshape(x.shape)


bow_front = curve([.3, .58, .90, 1.10, 1.55, 1.64], [.15, .15, .15, .15, .13, .10])
bow_rear = curve([.3, .80, 1.10, 1.50, 1.6], [.06, .06, .07, .08, .08])
# Half width of the side through the doors, as a function of height.
flank = curve([.20, .27, .31, .36, .45, .56, .66, .80, .90, .96, 1.01, 1.05, 1.10, 1.20, 1.35, 1.48, 1.56, 1.66],
              [.640, .672, .684, .690, .692, .694, .698, .7045, .7035, .699, .688, .676, .665, .6455, .618, .592, .574, .550])
tuck = curve([1.70, 1.60, 1.50, 1.40, 1.25, 1.0, -.8, -1.05, -1.25, -1.40, -1.50], [.050, .036, .022, .012, .004, 0, 0, .003, .010, .022, .034])


def swage(x):
    """Lower feature line: level along the doors, lifting over each wheel arch."""
    z = np.full(np.shape(x), .505)
    for ax, ar, az in ARCHES:
        z = smax(z, az + np.sqrt(np.maximum((ar + .062) ** 2 - ((np.asarray(x) - ax)) ** 2, 0)), .05)
    return z


CREASE_Z = .676                  # the pressed line that runs the whole length of the body


def half_width(x, z):
    sw = swage(x)
    out = .009 * sstep(.016, -.016, z - sw) * sstep(.30, .36, z)
    line = .0032 * np.exp(-((z - CREASE_Z) / .0045) ** 2)
    return flank(z) - tuck(x) + out - line


def lower_outer(x, y, z):
    """The complete skin, without lamp, grille or plate recesses."""
    ay = np.abs(y)
    fr, rr = sstep(-.1, .6, x), sstep(-.3, -.9, x)
    y2 = np.minimum(ay, .72) ** 2
    px = x + fr * bow_front(z) * y2 - rr * bow_rear(z) * y2
    pz = z + .075 * y2 * sstep(1.30, 1.54, z) + .20 * y2 * y2 * sstep(1.30, 1.54, z)
    end = profile(px, pz)
    side = (ay - half_width(x, z)) * .98
    high = sstep(1.38, 1.52, z)
    k = (.040 * sstep(.9, 1.3, x) + .030 * sstep(-.9, -1.2, x) + .035) * (1 - high) + .045 * high
    f = smax(side, end, k)
    f = smax(f, floor_z(x) - z, .025)
    for (ax, ar, az), wall in zip(ARCHES, WHEELHOUSE):
        arch = ar - np.sqrt((x - ax) ** 2 + (z - az) ** 2)
        arch = smin(arch, ay - wall, .02)
        f = smax(f, arch, .010)
    return f


floor_z = curve([1.70, 1.50, 1.20, .60, -.55, -1.15, -1.45, -1.55], [.300, .300, .305, .300, .305, .335, .350, .36])


def wheelhouse(x, y, z):
    c = -np.inf
    for (ax, ar, az), wall in zip(ARCHES, WHEELHOUSE):
        arch = ar - np.sqrt((x - ax) ** 2 + (z - az) ** 2)
        c = np.maximum(c, smin(arch, np.abs(y) - wall, .02))
    return c


def sd_poly(px, pz, pts):
    pts = np.asarray(pts, float)
    px, pz = np.broadcast_arrays(px, pz)
    d = (px - pts[0, 0]) ** 2 + (pz - pts[0, 1]) ** 2
    s = np.ones_like(d)
    j = len(pts) - 1
    for i in range(len(pts)):
        ex, ez = pts[j] - pts[i]
        wx, wz = px - pts[i, 0], pz - pts[i, 1]
        t = np.clip((wx * ex + wz * ez) / (ex * ex + ez * ez), 0, 1)
        bx, bz = wx - ex * t, wz - ez * t
        d = np.minimum(d, bx * bx + bz * bz)
        c1, c2, c3 = pz >= pts[i, 1], pz < pts[j, 1], ex * wz > ez * wx
        flip = (c1 & c2 & c3) | (~c1 & ~c2 & ~c3)
        s = np.where(flip, -s, s)
        j = i
    return s * np.sqrt(d)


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


# --- Features, traced from the photographs on to the skin above. ---
def poly_yz(pts, r=.006):
    q = outline(pts, r)
    return lambda y, z: rounded(np.abs(y), z, *q)


# One grey moulding carries both headlamps and the grille between them.
SURROUND = [(.314, .690), (.340, .676), (.640, .668), (.700, .672), (.700, .884), (.640, .898), (.500, .905), (.375, .898), (.330, .885), (.314, .866)]
surround_sd = poly_yz(SURROUND, .010)
BAND = [(-.05, .720), (.330, .716), (.330, .865), (-.05, .866)]
band_sd = poly_yz(BAND, .001)
OPENING = [(-.05, .766), (.10, .767), (.200, .774), (.279, .789), (.292, .840), (-.05, .842)]
opening_sd = poly_yz(OPENING, .003)
HEADLAMP = [(.385, .731), (.480, .722), (.590, .724), (.622, .744), (.634, .800), (.630, .853), (.412, .860), (.398, .800)]
headlamp_sd = poly_yz(HEADLAMP, .010)


def face_sd(y, z):
    return np.minimum(surround_sd(y, z), band_sd(y, z))


# Tail lamps, on the corners of the body beside the tailgate.
TAIL_Z = (.560, .845)
TAIL_Y = .559


def tail_sd(x, y, z):
    ay = np.abs(y)
    return np.maximum(np.maximum(TAIL_Y - ay, x + 1.405), np.maximum(TAIL_Z[0] - z, z - TAIL_Z[1]))


gate_y = curve([.44, .47, .505, .60, .835, .850, .92, 1.10, 1.20, 1.35, 1.50, 1.56], [.545, .552, .554, .555, .557, .572, .590, .578, .566, .537, .500, .485])
GATE_Z0 = .462
POCKET = [(-.05, .592), (.300, .592), (.303, .786), (-.05, .786)]
pocket_sd = poly_yz(POCKET, .010)
BACKLIGHT = [(-.05, 1.046), (.40, 1.046), (.470, 1.050), (.512, 1.064), (.526, 1.100), (.508, 1.250), (.484, 1.420), (.458, 1.486), (.415, 1.509), (.20, 1.517), (-.05, 1.519)]
backlight_sd = poly_yz(BACKLIGHT, .010)
SCREEN = [(-.05, 1.100), (.38, 1.096), (.612, 1.088), (.634, 1.100), (.600, 1.250), (.565, 1.420), (.536, 1.532), (.500, 1.548), (.305, 1.560), (-.05, 1.566)]
screen_sd = poly_yz(SCREEN, .010)

# Side windows, measured to the outer edge of their rubber.
FRONT_WINDOW = outline([(.480, 1.114), (.478, 1.518), (.900, 1.518), (.985, 1.506), (1.045, 1.470), (1.110, 1.392), (1.200, 1.268), (1.272, 1.166), (1.276, 1.114)], .012)
SLIDE_WINDOW = outline([(-.484, 1.058), (-.472, 1.484), (.284, 1.489), (.286, 1.058)], .028)
QUARTER_WINDOW = outline([(-.600, 1.060), (-.600, 1.490), (-1.135, 1.480), (-1.175, 1.440), (-1.232, 1.200), (-1.238, 1.100), (-1.215, 1.062)], .030)
WINDOWS = (FRONT_WINDOW, SLIDE_WINDOW, QUARTER_WINDOW)
RUBBER = (.012, .016, .016)

FRONT_DOOR = outline([(.468, .490), (.452, .620), (.450, .880), (.452, 1.060), (.462, 1.120), (.459, 1.543), (.968, 1.539), (1.035, 1.518), (1.093, 1.463), (1.211, 1.325),
                      (1.310, 1.195), (1.392, 1.085), (1.440, .975), (1.458, .820), (1.462, .672), (1.458, .500), (1.448, .371), (1.200, .364), (.690, .420), (.640, .468), (.500, .472)], .010)
REAR_DOOR = outline([(.342, .366), (.344, 1.543), (-.546, 1.536), (-.557, 1.080), (-.553, .680), (-.553, .372)], .016)
SIDE_ONLY = .36
# Slide rail for the rear doors, and three louvres pressed into the sill.
RAIL = [(-1.410, .823), (-.557, .823), (-.557, .845), (-1.410, .845)]
LOUVRES = [((.394, z0), (.514, z0 + .002), (.514, z0 + .022), (.394, z0 + .020)) for z0 in (.368, .400, .432)]


def side_cut(x, y, z, outline):
    pts, r = outline
    return np.maximum(rounded(x, z, pts, r), SIDE_ONLY - np.abs(y))


def screen_edge(x, y, z):
    return np.maximum(screen_sd(y, z), .95 - x)


def screen_cut(x, y, z):
    return np.maximum(screen_sd(y, z) + .022, .95 - x)


def backlight_edge(x, y, z):
    return np.maximum(backlight_sd(y, z), x + 1.15)


def backlight_cut(x, y, z):
    return np.maximum(backlight_sd(y, z) + .020, x + 1.15)


def window_edges(x, y, z):
    return np.minimum.reduce(np.broadcast_arrays(*[side_cut(x, y, z, w) for w in WINDOWS]))


def windows(x, y, z):
    w = np.minimum.reduce(np.broadcast_arrays(*[side_cut(x, y, z, o) + r for o, r in zip(WINDOWS, RUBBER)]))
    return np.minimum(w, np.minimum(screen_cut(x, y, z), backlight_cut(x, y, z)))


def outer(x, y, z):
    """The skin without recesses, for placing lenses that sit flush."""
    return lower_outer(x, y, z)


def recess(f, region, depth, k=.004):
    return smax(f, -np.maximum(region, -(f + depth)), k)


def raised(f, region, height, k=.004):
    return smin(f, smax(f - height, region, k), k)


def solid(x, y, z):
    ay = np.abs(y)
    f = lower_outer(x, y, z)
    # Roof: a drip channel along each side, and shallow stiffening ribs.
    gut = 1.548 + .010 * np.clip(x, -1.2, 0) - .030 * sstep(-.9, -1.25, x)
    f = f + .0055 * np.exp(-((z - gut) / .0045) ** 2) * sstep(.48, .50, ay) * sstep(1.06, 1.0, x) * sstep(-1.25, -1.2, x)
    top = sstep(1.57, 1.60, z) * sstep(.86, .78, x) * sstep(-1.10, -1.0, x)
    for yr in (.0, .16, .32):
        f = f - .0030 * top * np.exp(-((ay - yr) / .014) ** 2)
    front, rear = 1.1 - x, x + 1.1
    f = raised(f, np.maximum(face_sd(y, z), 1.500 - x), .006)
    f = recess(f, np.maximum(opening_sd(y, z), front), .016)
    f = recess(f, np.maximum(headlamp_sd(y, z), front), .030, .005)
    f = recess(f, tail_sd(x, y, z), .012)
    # Tailgate pressings: the plate pocket and the raised panels beside it.
    panel = np.maximum(np.maximum(.303 - ay, ay - gate_y(z) + .006), np.maximum(.680 - z, z - .826))
    f = raised(f, np.maximum(panel, rear), .0035, .004)
    f = recess(f, np.maximum(pocket_sd(y, z), rear), .012, .008)
    # Finger recess behind the sliding door's handle.
    q = np.sqrt(((x - .232) / .034) ** 2 + ((z - .876) / .088) ** 2)
    f = f + np.where(ay > .5, .012 * sstep(1.0, .60, q), 0)
    f = recess(f, np.maximum(sd_poly(x, z, RAIL), .5 - ay), .011, .003)
    for l in LOUVRES:
        d = sd_poly(x, z, l)
        f = f + np.where(ay > .5, .006 * sstep(.003, -.006, d), 0)
    f = recess(f, window_edges(x, y, z), .004, .003)
    f = recess(f, screen_edge(x, y, z), .003, .003)
    f = recess(f, backlight_edge(x, y, z), .003, .003)
    return f


def door_region(x, y, z, outline, sign):
    reach = .060 + .055 * sstep(1.05, 1.25, z) + .045 * sstep(1.3, 1.5, z)
    return np.maximum(rounded(x, z, *outline), half_width(x, z) - reach - sign * y)


DOORS = {"Door FL": (FRONT_DOOR, 1), "Door FR": (FRONT_DOOR, -1),
         "Door RL": (REAR_DOOR, 1), "Door RR": (REAR_DOOR, -1)}


def tailgate_region(x, y, z):
    """The tailgate, hinged under the roof's rear edge."""
    ay = np.abs(y)
    r = np.maximum(ay - gate_y(z), np.maximum(GATE_Z0 - z, z - 1.548 + .10 * ay ** 2))
    return np.maximum(r, x + 1.22)


LIDS = {'Tailgate': tailgate_region}
LID_GAP = .003


def shell(x, y, z):
    f = solid(x, y, z)
    s = np.maximum(f, -f - SHELL)
    return smax(s, -windows(x, y, z), EDGE)


def body(x, y, z):
    s = shell(x, y, z)
    for outline, sign in DOORS.values():
        s = smax(s, GAP - door_region(x, y, z, outline, sign), EDGE)
    for region in LIDS.values():
        s = smax(s, LID_GAP - region(x, y, z), .004)
    return s


def lid(name):
    return lambda x, y, z: smax(shell(x, y, z), LIDS[name](x, y, z) + LID_GAP, .004)


def door(name):
    outline, sign = DOORS[name]
    return lambda x, y, z: smax(shell(x, y, z), door_region(x, y, z, outline, sign) + GAP, EDGE)


# Bumpers: plain plastic mouldings, drawn as a section carried round the ends of the car.
_bf = curve([.325, .340, .362, .400, .420, .428, .436, .530, .560, .580, .594], [1.659, 1.679, 1.695, 1.708, 1.712, 1.713, 1.721, 1.718, 1.707, 1.688, 1.658])
_br = curve([.325, .345, .390, .446, .470, .486], [1.560, 1.588, 1.606, 1.610, 1.600, 1.570])


def bumper_front(x, y, z):
    ay = np.abs(y)
    y2 = np.minimum(ay, .75) ** 2
    end = (x + .135 * y2 - _bf(z)) * .95
    side = ay - .720 - .4 * np.minimum(z - .50, 0) * .12 + .010 * sstep(1.60, 1.46, x)
    f = smax(end, side, .165)
    top = z - .594 + .010 * sstep(.50, .70, ay)
    low = (.328 + .012 * sstep(.33, .37, ay)) - z
    f = smax(smax(f, top, .012), low, .012)
    f = np.maximum(f, 1.474 - x)
    return np.maximum(f, -(lower_outer(x, y, z) + .012))        # hollow, just let into the body


def bumper_rear(x, y, z):
    ay = np.abs(y)
    y2 = np.minimum(ay, .75) ** 2
    f = smax((-x + .10 * y2 - _br(z)) * .95, ay - .706, .070)
    f = smax(smax(f, z - .483, .014), .330 - z, .014)
    f = np.maximum(f, x + 1.362 - .50 * np.clip(.483 - z, 0, 1))
    return np.maximum(f, -(lower_outer(x, y, z) + .010))


INDICATOR = [(.425, .436), (.618, .434), (.618, .494), (.425, .504)]
indicator_sd = poly_yz(INDICATOR, .004)


def bumper_front_cut(x, y, z):
    return recess(bumper_front(x, y, z), np.maximum(indicator_sd(y, z), 1.3 - x), .008, .004)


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
