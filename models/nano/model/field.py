"""Signed-distance description of the original Tata Nano (the 2008-2014 body).

Units are metres. +x points forward, +y to the car's left, +z up and the
ground is z = 0. The middle of the wheelbase sits at x = 0. Every function
accepts broadcastable NumPy arrays, so the same field drives marching cubes,
surface anchors for trim placement and the ground shadow.

Published figures: 3.099 m long, 1.495 m wide, 1.652 m tall, 2.230 m wheelbase,
1.325 / 1.315 m track on 135/70 and 155/65 R12 tyres. Everything else was measured
from five photographs of this body, solved together (cameras and symmetric 3D
points) without using the model.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator, make_interp_spline
from scipy.ndimage import spline_filter, map_coordinates

WHEELBASE = 2.230
AXLE_X = WHEELBASE / 2
AXLES = (AXLE_X, -AXLE_X)
AXLE_Z = (.238, .243)            # loaded radii, front and rear
TRACK_Y = (.6625, .6575)
ARCHES = ((1.110, .318, .245), (-1.125, .310, .262))   # wheel arch: centre x, radius, centre z
WHEELHOUSE = (.450, 0.53)   # inner walls, front and rear: the front ones leave room to steer
SHELL = 0.02
GAP = 0.004
EDGE = 0.005
HALF_W = 0.7475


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
_FRONT = [(1.500, .185), (1.545, .215), (1.565, .30), (1.580, .42), (1.580, .51), (1.562, .585), (1.532, .645), (1.505, .715),
          (1.465, .806), (1.400, .905), (1.317, 1.000), (1.235, 1.070), (1.135, 1.130), (1.000, 1.206), (.830, 1.299),
          (.640, 1.398), (.500, 1.466), (.379, 1.520), (.200, 1.572), (.0, 1.609), (-.25, 1.632), (-.50, 1.628), (-.75, 1.606),
          (-.95, 1.577), (-1.055, 1.557)]
_BACK = [(-1.058, 1.533), (-1.103, 1.490), (-1.190, 1.405), (-1.270, 1.310), (-1.340, 1.210), (-1.380, 1.140), (-1.408, 1.060),
         (-1.430, .92), (-1.450, .775), (-1.488, .695), (-1.496, .60), (-1.495, .48), (-1.488, .37), (-1.470, .30)]


def _spline(p, step=.004):
    p = np.asarray(p, float)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    # Smoothed a little so measuring noise does not ripple the reflections.
    from scipy.interpolate import splprep, splev
    tck, _ = splprep(p.T, u=d, s=len(p) * .0025 ** 2, k=3)
    return np.stack(splev(np.linspace(0, d[-1], int(d[-1] / step)), tck), 1)


def _profile_grid():
    from skimage.measure import points_in_poly
    from scipy.spatial import cKDTree
    f, b = _spline(_FRONT), _spline(_BACK)
    ring = np.concatenate([f, b, [(-1.40, .10), (1.40, .10)]])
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


bow_front = curve([.2, .55, .74, 1.07, 1.2, 1.5, 1.7], [.28, .29, .455, .48, .39, .15, .10])
bow_rear = curve([.2, .54, .77, 1.2, 1.55, 1.7], [.075, .085, .235, .205, .135, .12])
# Half width of the side through the doors, as a function of height.
flank = curve([.10, .19, .25, .32, .345, .38, .55, .70, .80, .90, 1.00, 1.07, 1.155, 1.24, 1.35, 1.45, 1.57, 1.75],
              [.600, .668, .705, .726, .727, .722, .738, .7465, .7440, .732, .708, .690, .669, .645, .613, .581, .541, .48])
# How far the side tucks in towards the ends of the car.
tuck = curve([1.75, 1.50, 1.40, 1.30, 1.20, 1.0, .5, -.9, -1.15, -1.30, -1.42, -1.55], [.17, .060, .030, .010, .002, 0, 0, .004, .008, .016, .036, .08])
# Rising crease in the doors: the panel below it is pressed in.
crease = curve([.25, .114, -.267, -.60, -.88, -1.10, -1.30], [.505, .514, .553, .620, .708, .800, .880])


def half_width(x, z):
    d = crease(x) - z
    inset = .024 * sstep(-.002, .026, d) * sstep(.345, .375, z)
    inset = inset * sstep(.30, .02, x) * sstep(-1.16, -.95, x)
    low = np.where(x > 0, .5 * sstep(.79, .66, z), .85 * sstep(.74, .54, z))       # the bumpers carry their width right to the corners
    return flank(z + .085 * np.clip(x, 0, 1.1) * sstep(.78, .92, z) * sstep(1.4, 1.2, z)) - tuck(x) * (1 - low) - inset


def lower_outer(x, y, z):
    """The complete skin: one continuous egg, without lamp, grille or plate recesses."""
    ay = np.abs(y)
    fr, rr = sstep(-.1, .5, x), sstep(-.4, -.9, x)
    y2 = np.minimum(ay, .8) ** 2
    px = x + fr * bow_front(z) * y2 - rr * bow_rear(z) * y2
    pz = z + .075 * y2 * sstep(1.25, 1.5, z)
    end = profile(px, pz)
    side = (ay - half_width(x, z)) * .97
    high = sstep(1.05, 1.35, z)
    k = (.075 * sstep(.6, 1.2, x) + .065 * sstep(-.75, -1.15, x) + .050) * (1 - .25 * sstep(.79, .66, z)) * (1 - high) + (.065 + .025 * sstep(.4, -.1, x)) * high
    f = smax(side, end, k)
    # Underside: sills, front chin and rear corners.
    f = smax(f, floor_z(x) - z, .03)
    for (ax, ar, az), wall in zip(ARCHES, WHEELHOUSE):
        arch = ar - np.sqrt((x - ax) ** 2 + (z - az) ** 2)
        arch = smin(arch, ay - wall, .02)
        f = smax(f, arch, .012)
    return f


floor_z = curve([1.62, 1.50, 1.42, 1.36, .85, -.82, -1.36, -1.45, -1.55], [.185, .185, .20, .235, .240, .255, .275, .285, .30])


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


HEADLAMP = [(.365, .701), (.374, .757), (.390, .835), (.418, .912), (.455, .966), (.510, 1.000), (.563, 1.016), (.614, 1.026),
            (.622, .960), (.621, .890), (.614, .840), (.602, .804), (.580, .771), (.548, .746), (.485, .720), (.418, .707)]
headlamp_sd = poly_yz(HEADLAMP, .004)


def amber_z(ay):
    """Lower edge of the indicator in the top of the headlamp."""
    return .884 + .22 * (ay - .455)


FOG = [(.470, .421), (.624, .413), (.586, .356), (.549, .352)]
fog_sd = poly_yz(FOG, .005)
GRILLE = [(-.05, .391), (.10, .389), (.21, .383), (.37, .370), (.425, .350), (.500, .304), (.470, .293), (.26, .293), (.09, .297), (-.05, .299)]
grille_sd = poly_yz(GRILLE, .005)
GRILLE_BARS = (.354, .322)       # heights of the two body-coloured bars on the centre line
# Tail lamps: inner edge y(z) against the tailgate, outer edge x(z) on the side.
_TZ = [.762, .791, .839, .945, 1.073, 1.159, 1.246, 1.301, 1.340]
tail_y = curve([.74, .762, .839, .946, 1.053, 1.160, 1.268, 1.340, 1.55], [.602, .599, .587, .578, .568, .5535, .539, .527, .474])
tail_x = curve(_TZ, [-1.352, -1.325, -1.293, -1.266, -1.234, -1.212, -1.192, -1.182, -1.176])
TAIL_Z0, TAIL_Z1 = .765, 1.338


def tail_sd(x, y, z):
    ay = np.abs(y)
    f = np.maximum(tail_y(z) - ay, (x - tail_x(z)) * .95)
    return np.maximum(f, np.maximum((TAIL_Z0 + .12 * np.maximum(ay - .60, 0) - z), z - TAIL_Z1))


# Rear bumper: recess for the plate and its mesh, and the open slats underneath.
RECESS = [(-.05, .627), (.20, .621), (.385, .608), (.455, .482), (.500, .458), (.25, .460), (-.05, .460)]
recess_sd = poly_yz(RECESS, .008)
SLATS = [(-.05, .392), (.13, .390), (.49, .398), (.545, .20), (-.05, .20)]
slats_sd = poly_yz(SLATS, .008)

# Side glass: the single black-framed opening, then the individual panes.
DLO = outline([(1.004, 1.000), (.960, 1.058), (.900, 1.108), (.750, 1.236), (.600, 1.342), (.450, 1.424), (.300, 1.489), (.150, 1.533), (.0, 1.557),
               (-.200, 1.571), (-.400, 1.571), (-.600, 1.555), (-.750, 1.519), (-.850, 1.448), (-.920, 1.349), (-.968, 1.224),
               (-.992, 1.155), (-.128, 1.071), (.955, .987)], .008)


def belt_z(x):
    return 1.0615 - .0805 * np.asarray(x)


BZ = .026                        # weatherstrip under the drop glass


def _w(x):
    return float(belt_z(x) + BZ)


QUARTER_WINDOW = outline([(.925, _w(.925) + .004), (.725, _w(.725)), (.575, 1.262), (.468, 1.392), (.600, 1.318), (.750, 1.211), (.880, 1.098)], .006)
FRONT_WINDOW = outline([(.660, _w(.660)), (-.062, _w(-.062)), (-.140, 1.542), (.0, 1.529), (.150, 1.506), (.300, 1.463), (.398, 1.415), (.540, 1.204)], .008)
REAR_WINDOW = outline([(-.205, _w(-.205)), (-.815, _w(-.815)), (-.888, 1.385), (-.838, 1.433), (-.745, 1.492), (-.600, 1.526), (-.400, 1.542), (-.268, 1.543)], .010)
_B = [(-.088, .380), (-.102, .55), (-.122, .75), (-.131, .90), (-.130, 1.071), (-.158, 1.30), (-.196, 1.574)]
FRONT_DOOR = outline([(.655, .362)] + _B + [(.0, 1.560), (.150, 1.536), (.300, 1.492), (.424, 1.438), (.591, 1.180), (.707, .993),
                      (.738, .93), (.755, .80), (.757, .66), (.745, .50), (.712, .40)], .014)
REAR_DOOR = outline(_B[::-1] + [(-.640, .374), (-.700, .444), (-.800, .588), (-.905, .714), (-.975, .850), (-1.006, .934), (-1.010, 1.04), (-.992, 1.155),
                     (-.968, 1.224), (-.920, 1.351), (-.850, 1.451), (-.750, 1.522), (-.600, 1.558), (-.400, 1.574)], .014)
VENT = outline([(-.598, .392), (-.650, .372), (-.712, .452), (-.806, .588), (-.908, .714), (-.872, .722), (-.778, .614), (-.682, .488)], .004)
SIDE_ONLY = .40


def pillar_y(z):
    """The windscreen's black edge against the A-pillar."""
    return .608 - (z - 1.082) * .267


def cowl_x(y):
    return 1.235 - .60 * y * y


def roof_front(y):
    return .379 - .22 * y * y


def side_cut(x, y, z, outline):
    pts, r = outline
    return np.maximum(rounded(x, z, pts, r), SIDE_ONLY - np.abs(y))


def screen_edge(x, y, z):
    """The windscreen and its black cowl, out to the paint."""
    f = np.maximum((np.abs(y) - pillar_y(z)) * .95, np.maximum((x - cowl_x(y)) * .75, (roof_front(y) - x) * .95))
    return np.maximum(f, .97 - z)


def screen_cut(x, y, z):
    f = smax(np.abs(y) - pillar_y(z) + .034, np.maximum(x - (1.125 - .34 * y * y), roof_front(y) + .040 - x), .03)
    return np.maximum(f, .97 - z)


def backlight_edge(x, y, z):
    f = np.maximum(np.abs(y) - tail_y(z), 1.135 + .06 * y * y - z)
    return np.maximum(f, np.maximum(z - 1.530, x + 1.02))


def backlight_cut(x, y, z):
    f = smax(np.abs(y) - tail_y(z) + .036, np.maximum(1.170 + .06 * y * y - z, z - 1.478), .04)
    return np.maximum(f, x + 1.02)


def windows(x, y, z):
    w = np.minimum(side_cut(x, y, z, FRONT_WINDOW), side_cut(x, y, z, REAR_WINDOW))
    w = np.minimum(w, side_cut(x, y, z, QUARTER_WINDOW))
    return np.minimum(w, np.minimum(screen_cut(x, y, z), backlight_cut(x, y, z)))


def outer(x, y, z):
    """The skin without recesses, for placing lenses that sit flush."""
    return lower_outer(x, y, z)


def recess(f, region, depth, k=.004):
    return smax(f, -np.maximum(region, -(f + depth)), k)


ROOF_RIBS = (.093, .285)
gutter_y = curve([.40, .342, .221, .1, -.085, -.39, -.697, -.986, -1.06], [.505, .495, .469, .462, .458, .461, .463, .476, .482])


def solid(x, y, z):
    ay = np.abs(y)
    f = lower_outer(x, y, z)
    # Pressed grooves along the roof, and the joint between roof panel and side.
    top = sstep(1.50, 1.56, z) * sstep(.26, .14, x) * sstep(-.92, -.80, x)
    for yr in ROOF_RIBS:
        f = f + .0034 * top * np.exp(-((ay - yr) / .009) ** 2)
    joint = sstep(1.46, 1.49, z) * sstep(.36, .33, x) * sstep(-1.04, -1.0, x)
    f = f + .0045 * joint * np.exp(-((ay - gutter_y(x)) / .0045) ** 2)
    front, rear = 1.0 - x, x + 1.0
    f = recess(f, np.maximum(headlamp_sd(y, z), front), .016)
    f = recess(f, np.maximum(grille_sd(y, z), front), .045, .006)
    f = recess(f, np.maximum(fog_sd(y, z), front), .020, .007)
    f = recess(f, np.maximum(tail_sd(x, y, z), rear + .1), .014)
    f = recess(f, np.maximum(recess_sd(y, z), rear), .022, .008)
    f = recess(f, np.maximum(slats_sd(y, z), rear + .15), .055, .006)
    # Finger recesses behind the door handles.
    for hx, hz in ((.008, .892), (-.888, .972)):
        q = np.sqrt(((x - hx) / .066) ** 2 + ((z - hz) / .044) ** 2)
        f = f + np.where(ay > .5, .013 * sstep(1.0, .55, q), 0)
    # Moulded boss behind the front plate.
    boss = np.maximum(np.maximum(ay - .262, np.abs(z - .499) - .062), np.maximum(x - 1.586 + .15 * y * y, 1.45 - x))
    f = smin(f, boss, .012)
    # Glass and rubber sit a few millimetres under the paint.
    f = recess(f, side_cut(x, y, z, DLO), .004, .003)
    f = recess(f, side_cut(x, y, z, VENT), .008, .003)
    f = recess(f, screen_edge(x, y, z), .003, .003)
    f = recess(f, backlight_edge(x, y, z), .003, .003)
    return f


def door_region(x, y, z, outline, sign):
    reach = .075 + .05 * sstep(1.05, 1.25, z) + .05 * sstep(1.3, 1.5, z)
    return np.maximum(rounded(x, z, *outline), half_width(x, z) - reach - sign * y)


DOORS = {"Door FL": (FRONT_DOOR, 1), "Door FR": (FRONT_DOOR, -1),
         "Door RL": (REAR_DOOR, 1), "Door RR": (REAR_DOOR, -1)}


def bonnet_region(x, y, z):
    """The short bonnet: up from the bumper seam, between the lamps, back to the black cowl."""
    ay = np.abs(y)
    edge = np.interp(z, [.70, .701, .757, .835, .912, .966, 1.000, 1.022, 1.053, 1.081],
                     [.366, .3605, .3695, .3855, .4135, .4505, .5055, .600, .600, .591])
    r = np.maximum((ay - edge) * .85, .657 + .32 * y * y - z)
    return np.maximum(r, np.maximum(cowl_x(y) + .010 - x, 1.0 - x))


LIDS = {'Bonnet': bonnet_region}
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


# Seams between bumpers and body: x on the side as a function of height.
seam_front = curve([.50, .552, .607, .680, .755, .806], [1.188, 1.202, 1.222, 1.246, 1.266, 1.285])
seam_rear = curve([.50, .55, .60, .664, .763, .839], [-1.225, -1.245, -1.265, -1.281, -1.290, -1.292])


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
