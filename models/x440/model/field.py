"""Signed-distance shapes of the Harley-Davidson X440, built on the marks in marks.py."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import map_coordinates, spline_filter

from marks import *  # noqa: F401,F403 - the measurements
from marks import _R


def curve(xs, ys):
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    o = np.argsort(xs)
    f = PchipInterpolator(xs[o], ys[o])
    return lambda x: f(np.clip(x, xs.min(), xs.max()))


def smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k * .25


def smax(a, b, k):
    return -smin(-a, -b, k)


def sstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def sd_poly(px, pz, pts):
    pts = np.asarray(pts, float)
    px, pz = np.broadcast_arrays(px, pz)
    d, sg = np.full(px.shape, 1e9), np.ones(px.shape)
    j = len(pts) - 1
    for i in range(len(pts)):
        ex, ez = pts[j] - pts[i]
        wx, wz = px - pts[i, 0], pz - pts[i, 1]
        t = np.clip((wx * ex + wz * ez) / (ex * ex + ez * ez + 1e-15), 0, 1)
        d = np.minimum(d, (wx - ex * t) ** 2 + (wz - ez * t) ** 2)
        c1, c2, c3 = pz >= pts[i, 1], pz < pts[j, 1], ex * wz > ez * wx
        sg = np.where((c1 & c2 & c3) | (~c1 & ~c2 & ~c3), -sg, sg)
        j = i
    return sg * np.sqrt(d)


class Outline:
    """Fast lookup of an outline's distance, as a cubic grid. round=0 keeps straight edges."""

    def __init__(self, pts, soft=True, G=.002, pad=.10):
        q = smooth(pts) if soft else np.asarray(pts, float)
        self.pts, self.lo, self.hi, self.G = q, q.min(0), q.max(0), G
        lo, hi = q.min(0) - pad, q.max(0) + pad
        self.o = lo
        xs, zs = np.arange(lo[0], hi[0], G), np.arange(lo[1], hi[1], G)
        self.g = spline_filter(sd_poly(xs[:, None], zs[None, :], q), 3)

    def __call__(self, x, z):
        x, z = np.broadcast_arrays(x, z)
        return map_coordinates(self.g, np.stack([((x - self.o[0]) / self.G).ravel(), ((z - self.o[1]) / self.G).ravel()]), order=3, prefilter=False, mode='nearest').reshape(x.shape)


def capsule(x, y, z, a, b, r):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    t = np.clip(((x - a[0]) * d[0] + (y - a[1]) * d[1] + (z - a[2]) * d[2]) / (d @ d), 0, 1)
    return np.sqrt((x - a[0] - t * d[0]) ** 2 + (y - a[1] - t * d[1]) ** 2 + (z - a[2] - t * d[2]) ** 2) - r


class Trace:
    """A shape drawn on the right-hand picture. Points are taken into the picture first, so its edge lands exactly where it was marked."""

    def __init__(self, pts, soft=True, pic='R'):
        q = smooth(pts) if soft else np.asarray(pts, float)
        self.lo = q.min(0) - 90
        self.pic = pic
        X, Y = np.arange(self.lo[0], q[:, 0].max() + 90, 3.), np.arange(self.lo[1], q[:, 1].max() + 90, 3.)
        self.g = spline_filter(sd_poly(X[:, None], Y[None, :], q), 3)

    def __call__(self, x, y, z):
        e, _, f, c = CAM[self.pic]
        x, y, z = np.broadcast_arrays(x, -np.abs(y) if self.pic == 'R' else np.abs(y), z)
        p = np.stack([x.ravel() - e[0], y.ravel() - e[1], z.ravel() - e[2]])
        q = _R[self.pic] @ p
        u = (c[0] + f * q[0] / q[2] - self.lo[0]) / 3, (c[1] + f * q[1] / q[2] - self.lo[1]) / 3
        return (map_coordinates(self.g, np.stack(u), order=3, prefilter=False, mode='nearest') * q[2] / f).reshape(x.shape)


# --- Tank: slab sides that lean in to a raised crown, narrow at the seat ---
TANK = Outline(s('R', -.04, [(3737, 1905), (3757, 1855), (3790, 1800), (3830, 1755), (3880, 1717), (3950, 1681), (4000, 1657), (4100, 1612), (4200, 1571), (4300, 1531), (4360, 1507), (4400, 1488), (4450, 1476), (4530, 1467), (4620, 1461), (4700, 1465), (4765, 1477), (4830, 1501), (4890, 1541), (4930, 1590), (4955, 1650), (4962, 1700)]) +
               s('R', -.10, [(4956, 1758), (4932, 1808), (4890, 1862), (4830, 1920), (4770, 1968), (4710, 2008), (4650, 2034), (4590, 2045)]) + s('R', -.15, [(4480, 2043), (4300, 2036), (4100, 2027), (3950, 2021), (3800, 2018), (3745, 2010), (3724, 1990), (3722, 1950)]), False)


class TankSide:
    """Half width of the tank: five lines measured along it, joined smoothly from the foot to the crown."""

    def __init__(self):
        X = [-.20, -.186, -.162, -.106, -.060, .004, .080, .140, .200, .260, .300]
        self.x0, self.G = np.array([-.24, .72]), .003
        xs, zs = np.arange(-.24, .36, .003), np.arange(.72, 1.05, .003)
        L = lambda v: curve(X, v)(xs)
        top = np.array([zs[TANK(np.full_like(zs, x), zs) < 0].max() if (TANK(np.full_like(zs, x), zs) < 0).any() else np.nan for x in xs])
        top = np.interp(xs, xs[~np.isnan(top)], top[~np.isnan(top)])
        z1, z2 = np.full(len(xs), .806), L([.840, .852, .870, .898, .911, .925, .939, .947, .942, .925, .905])
        w1, w2 = L([.046, .062, .089, .126, .158, .182, .187, .187, .177, .146, .108]), L([.044, .050, .062, .088, .104, .125, .146, .152, .151, .136, .106])
        mid = (w1 + w2) / 2 + L([.001, .002, .003, .004, .005, .009, .015, .016, .014, .010, .006])
        zs_ = np.stack([np.full(len(xs), .752), z1, (z1 + z2) / 2, z2, np.maximum(top - .008, z2 + .014), np.maximum(top + .012, z2 + .034)])
        ws = np.stack([L([.030, .040, .058, .086, .108, .128, .134, .132, .122, .092, .056]), w1, mid, w2, L([.022, .026, .032, .046, .054, .066, .080, .086, .092, .092, .078]), L([.004, .006, .010, .018, .024, .030, .040, .044, .048, .050, .044])])
        W = np.stack([PchipInterpolator(zs_[:, i], ws[:, i], extrapolate=False)(np.clip(zs, zs_[0, i], zs_[-1, i])) for i in range(len(xs))])
        from scipy.ndimage import gaussian_filter
        W = gaussian_filter(W, 1.4, mode='nearest')
        gx, gz = np.gradient(W, .003)
        self.w, self.k = spline_filter(W, 3), spline_filter(1 / np.sqrt(1 + gx ** 2 + gz ** 2), 3)

    def __call__(self, x, y, z):
        x, y, z = np.broadcast_arrays(x, y, z)
        at_ = np.stack([((x - self.x0[0]) / self.G).ravel(), ((z - self.x0[1]) / self.G).ravel()])
        w, k = (map_coordinates(g, at_, order=3, prefilter=False, mode='nearest').reshape(x.shape) for g in (self.w, self.k))
        return (np.abs(y) - w) * k


TANK_SIDE = TankSide()
PANEL = Trace([(3755, 1912), (3760, 1898), (3790, 1849), (3829, 1780), (3848, 1762), (3900, 1733), (4000, 1697), (4100, 1667), (4200, 1642), (4300, 1617), (4400, 1597), (4500, 1584), (4600, 1580), (4680, 1590), (4725, 1611), (4748, 1645), (4747, 1690), (4722, 1740), (4682, 1800), (4632, 1855), (4582, 1895), (4532, 1915), (4480, 1922), (4400, 1919), (4100, 1909), (3900, 1909), (3765, 1914)])
PANEL_IN = Trace([(3772, 1905), (3800, 1853), (3842, 1784), (3860, 1770), (3905, 1743), (4000, 1707), (4100, 1679), (4200, 1656), (4300, 1632), (4400, 1613), (4500, 1601), (4600, 1597), (4665, 1605), (4705, 1625), (4724, 1655), (4720, 1690), (4698, 1735), (4655, 1795), (4605, 1845), (4560, 1880), (4520, 1898), (4480, 1906), (4400, 1905), (4100, 1898), (3900, 1902)])
BADGE = Trace([(4108, 1793), (4116, 1770), (4135, 1725), (4150, 1706), (4175, 1699), (4522, 1697), (4545, 1712), (4612, 1707), (4622, 1720), (4588, 1752), (4582, 1800), (4568, 1824), (4442, 1820), (4430, 1799), (4114, 1799)], False)


def tank(x, y, z):
    ay = np.abs(y)
    lift = .03 * sstep(TANK.lo[0] + .02, TANK.lo[0] + .11, x) * sstep(TANK.hi[0] - .02, TANK.hi[0] - .10, x)
    f = smax(TANK(x, z - lift * sstep(.80, .87, z)), TANK_SIDE(x, y, z), .022)
    # The side graphic sits in a shallow step.
    f = f + .0016 * sstep(.0015, -.0015, PANEL(x, y, z)) * (ay > .03)
    # A soft crease runs back from the filler on each side of the crown.
    f = f - .0016 * np.exp(-((ay - np.interp(x, [-.16, -.05, .06, .16], [.040, .050, .078, .080])) / .016) ** 2) * sstep(.86, .90, z) * sstep(.20, .12, x)
    head = smax(ay - .046, .268 + 5.5 * ay ** 2 - x, .014)
    f = smax(f, -np.maximum(head, z - 2), .008)
    return smax(f, -smax(smax(ay - .055, z - .80, .02), TANK.lo[0] + .085 - x, .02), .01)


def tank_mat(x, y, z):
    p = PANEL(x, y, z)
    return np.where((p > 0) | (np.abs(y) < .03), 0, np.where(PANEL_IN(x, y, z) < 0, 1, 2))


# --- Seat ---
SEAT = Outline(s('R', -.06, [(2108, 1895), (2130, 1832), (2145, 1800), (2165, 1780), (2195, 1769), (2300, 1763), (2600, 1760), (2870, 1755), (2920, 1760), (2960, 1775), (3000, 1794), (3100, 1838), (3200, 1862), (3300, 1878), (3400, 1888), (3450, 1890), (3500, 1888), (3600, 1868), (3660, 1845), (3700, 1833), (3725, 1840), (3743, 1866), (3735, 1895), (3715, 1960)]) +
               s('R', -.13, [(3690, 2010), (3640, 2060), (3580, 2095), (3500, 2116), (3350, 2131), (3200, 2138), (3100, 2138), (3000, 2126), (2900, 2096), (2800, 2052), (2700, 2012), (2600, 1978), (2400, 1956), (2115, 1950)]), False)
seat_w = curve([-.875, -.855, -.82, -.75, -.60, -.50, -.42, -.35, -.28, -.23, -.19, -.165], [.095, .112, .131, .146, .155, .157, .154, .147, .130, .105, .078, .058])
seat_h = curve([-.86, -.60, -.45, -.36, -.17], [.812, .806, .790, .768, .770])
SEAM = [(2060, 1836), (2126, 1831), (2200, 1823), (2370, 1817), (2470, 1820), (2530, 1838), (2600, 1872), (2650, 1922), (2690, 1986), (2703, 2012)]


def near(pts, x, y, z, pic='R'):
    """Distance from a line drawn on a side picture."""
    e, _, f, c = CAM[pic]
    x, y, z = np.broadcast_arrays(x, -np.abs(y), z)
    q = np.tensordot(_R[pic], np.stack([x - e[0], y - e[1], z - e[2]]), 1)
    u, v, d = c[0] + f * q[0] / q[2], c[1] + f * q[1] / q[2], np.full(x.shape, 1e9)
    for a, b in zip(np.array(pts, float), np.array(pts, float)[1:]):
        t = np.clip(((u - a[0]) * (b - a)[0] + (v - a[1]) * (b - a)[1]) / ((b - a) @ (b - a)), 0, 1)
        d = np.minimum(d, np.hypot(u - a[0] - t * (b - a)[0], v - a[1] - t * (b - a)[1]))
    return d * q[2] / f


def seat(x, y, z):
    ay = np.abs(y)
    f = smax(SEAT(x, z + .004 * np.exp(-(y / .06) ** 2) * sstep(-.45, -.36, x)), (ay - seat_w(x) + .30 * np.maximum(z - seat_h(x), 0) + .25 * np.maximum(seat_h(x) - .02 - z, 0)) * .92, .034)
    return f + .0016 * np.exp(-(near(SEAM, x, y, z) / .0020) ** 2) * ((ay > .06) | (x < -.80)) * (ay < .2)


# --- Side covers ---
COVER = Outline(s('R', -.155, [(3600, 2118), (3700, 2045), (3800, 2042), (4080, 2060), (4370, 2063), (4402, 2075), (4405, 2098), (4385, 2130), (3950, 2552), (3860, 2600), (3800, 2688), (3750, 2700), (3660, 2688), (3560, 2560), (3480, 2482), (3220, 2264), (3212, 2246), (3250, 2192), (3288, 2162), (3350, 2172), (3500, 2150)]), False)
SIDE = Trace([(3338, 2272), (3352, 2244), (3390, 2207), (3420, 2197), (3460, 2197), (3700, 2212), (4095, 2240), (4138, 2251), (4152, 2272), (4139, 2297), (4050, 2390), (3942, 2500), (3914, 2512), (3750, 2503), (3600, 2492), (3568, 2484), (3538, 2464), (3440, 2380), (3345, 2292)])
SIDE_IN = Trace([(3349, 2272), (3362, 2246), (3396, 2215), (3424, 2206), (3460, 2206), (3700, 2222), (4090, 2255), (4118, 2263), (4125, 2276), (4112, 2300), (4030, 2388), (3930, 2486), (3908, 2496), (3750, 2492), (3600, 2482), (3574, 2474), (3548, 2456), (3448, 2372), (3356, 2288)])
cover_y = curve([-.44, -.40, -.33, -.22, -.10, .0, .10], [.112, .124, .144, .164, .170, .166, .150])


def cover(x, y, z, k=1):
    y = k * y
    d = SIDE(x, y, z)
    face = cover_y(x) - .10 * np.maximum(.66 - z, 0) - .22 * np.maximum(z - .725, 0) + .004 * sstep(.030, .006, d) - .0030 * sstep(.001, -.0015, d)
    return smax(COVER(x, z), np.maximum(y - face, face - .055 - y), .009)


def cover_mat(x, y, z):
    return np.where((SIDE(x, y, z) > 0) | (np.abs(y) < cover_y(x) - .030), 0, np.where(SIDE_IN(x, y, z) < 0, 1, 2))


# --- Rear mudguard: painted, open underneath ---
GUARD = Outline(s('R', -.0, [(1818, 2172), (1855, 2138), (1905, 2098), (1960, 2060), (2050, 2010), (2150, 1972), (2300, 1945), (2450, 1938), (2600, 1945), (2800, 1985), (3000, 2070), (3200, 2200), (3330, 2330)]) + s('R', -.105, [(3345, 2500), (3270, 2508), (3095, 2484), (3000, 2446), (2930, 2394), (2870, 2358), (2800, 2326), (2730, 2311), (2500, 2289), (2200, 2263), (2000, 2243), (1920, 2225), (1862, 2196)]), False)
_top = s('R', 0, [(1818, 2172), (1855, 2138), (1905, 2098), (1960, 2060), (2050, 2010), (2150, 1972), (2300, 1945), (2450, 1938), (2600, 1945), (2800, 1985), (3000, 2070), (3200, 2200), (3330, 2330)])
guard_top = curve([p[0] for p in _top], [p[1] for p in _top])
guard_w = curve([-1.0, -.97, -.92, -.85, -.70, -.45], [.098, .106, .112, .115, .116, .116])


def rear_guard(x, y, z):
    ay = np.abs(y)
    drop = np.maximum(guard_top(x) - z, 0)
    w = guard_w(x) * np.maximum(1 - (1 - np.minimum(drop / .075, 1)) ** 2.7, 0) ** (1 / 2.7)
    f = smax(GUARD(x, z), (ay - w) * .80, .004)
    f = f + .0014 * np.exp(-((drop - .052) / .004) ** 2) * (ay > .05)
    return np.maximum(f, -np.maximum(ay - w + .008, z - guard_top(x) + .009))


# --- Headlamp cowl ---
COWL = Outline(s('R', -.06, [(5290, 1537), (5355, 1506), (5420, 1455), (5468, 1417), (5500, 1413), (5540, 1428), (5575, 1465), (5594, 1497), (5594, 1512), (5500, 1588), (5475, 1597), (5335, 1597)]), False)
LAMP = [.537, .8880]
cowl_w = curve([.950, .965, .985, 1.000, 1.013, 1.028], [.082, .089, .092, .082, .062, .046])


def cowl(x, y, z):
    ay = np.abs(y)
    f = smax(COWL(x, z), (ay - cowl_w(z)) * .8, .008)
    r = np.hypot(y, z - LAMP[1])
    f = smax(f, .0885 - r, .003)
    # Hollow behind, open to the forks.
    return smax(f, -np.maximum(COWL(x + .010, z + .008), ay - cowl_w(z) + .006), .003)


# --- Engine ---
CASE = Outline(s('L', .09, [(3440, 2930), (3480, 2820), (3560, 2760), (3700, 2690), (3800, 2620), (4060, 2590), (4330, 2680), (4345, 2900), (4290, 3080), (4200, 3190), (4000, 3275), (3850, 3280), (3700, 3270), (3600, 3225), (3490, 3150), (3450, 3050)]), False)
RFLANGE = Outline(s('R', -.125, [(4022, 2850), (4055, 2700), (4080, 2680), (4140, 2650), (4215, 2595), (4290, 2590), (4375, 2597), (4440, 2650), (4510, 2680), (4620, 2770), (4745, 2830), (4770, 2900), (4850, 2955), (4845, 3080), (4835, 3135), (4720, 3240), (4650, 3290), (4575, 3310), (4420, 3315), (4280, 3300), (4165, 3255), (4105, 3140), (4060, 2990)]))
RCOVER = Outline(s('R', -.145, [(4052, 2850), (4058, 2770), (4085, 2705), (4130, 2660), (4200, 2632), (4290, 2628), (4370, 2647), (4430, 2690), (4480, 2752), (4570, 2812), (4680, 2882), (4775, 2945), (4803, 3000), (4800, 3055), (4745, 3125), (4700, 3170), (4690, 3240), (4650, 3280), (4580, 3298), (4420, 3292), (4200, 3238), (4142, 3218), (4115, 3130), (4100, 3050), (4070, 2960)]))
RFACE = Outline(s('R', -.155, [(4300, 2960), (4420, 2880), (4470, 2780), (4570, 2850), (4690, 2925), (4735, 2965), (4735, 3010), (4680, 3050), (4500, 3058), (4300, 3055)]))
RLOW = Outline(s('R', -.150, [(4200, 3110), (4500, 3105), (4540, 3110), (4500, 3200), (4460, 3240), (4300, 3215), (4215, 3180)]))
CLUTCH, OILCAP, FILTER, WINDOW = one('R', -.175, 4256, 2838), one('R', -.165, 4320, 2682), one('R', -.160, 4605, 3207), one('R', -.152, 4381, 3147)


def right_cover(x, y, z):
    f = smax(RFLANGE(x, z), np.maximum(-y - .128, y + .100), .003)
    d = RCOVER(x, z)
    f = smin(f, smax(d, np.maximum(-y - .150 + .30 * np.maximum(d + .024, 0), y + .110), .012), .006)
    d = RFACE(x, z)
    f = smin(f, smax(d, np.maximum(-y - .158 + .5 * np.maximum(d + .016, 0), y + .120), .008), .014)
    r = np.hypot(x - CLUTCH[0], z - CLUTCH[1])
    f = smin(f, smax(r - .0868, np.maximum(-y - np.interp(r, [0, .034, .038, .046, .052, .060, .075, .086, .1], [.1800, .1800, .1825, .1822, .1775, .1745, .1715, .1640, .156]), y + .130), .003), .004)
    r = np.hypot(x - OILCAP[0], z - OILCAP[1])
    f = smin(f, smax(r - .0165, np.maximum(-y - .1735, y + .130), .003), .003)
    r = np.hypot(x - FILTER[0], z - FILTER[1])
    f = smin(f, smax(r - .0400, np.maximum(-y - .1580, y + .120), .004), .005)
    f = smax(f, -smax(r - .0300, np.maximum(.1560 + y, 0) * 0 + (y + .1555), .002), .002)
    d = RLOW(x, z)
    f = f + .0014 * np.exp(-(d / .003) ** 2) * (y < -.13)
    r = np.hypot(x - WINDOW[0], z - WINDOW[1])
    return smin(f, smax(r - .0185, np.maximum(-y - .1555, y + .120), .002), .003)


LFLANGE = Outline(s('L', .118, [(3463, 3020), (3470, 2950), (3520, 2920), (3565, 2935), (3640, 2820), (3720, 2740), (3780, 2690), (3850, 2620), (3920, 2592), (4010, 2600), (4060, 2650), (4085, 2690), (4030, 2800), (4010, 2900), (4010, 3000), (3975, 3140), (3900, 3215), (3820, 3245), (3700, 3245), (3610, 3205), (3520, 3130), (3475, 3090)]))
LCOVER = Outline(s('L', .135, [(3505, 3010), (3520, 2958), (3580, 2920), (3640, 2850), (3700, 2780), (3770, 2705), (3850, 2628), (3915, 2605), (3985, 2612), (4025, 2648), (4050, 2692), (4040, 2735), (4000, 2810), (3995, 2900), (3992, 3010), (3965, 3110), (3910, 3180), (3830, 3222), (3740, 3228), (3650, 3195), (3580, 3135), (3525, 3070)]))
SPEAR = Outline(s('L', .148, [(3702, 2880), (3760, 2790), (3835, 2688), (3900, 2682), (3980, 2698), (3992, 2720), (3960, 2790), (3910, 2930), (3850, 2900), (3780, 2870)]), False)
ALT, KNOB = one('L', .165, 3779, 3010), one('L', .155, 3725, 2888)
SPROCKET = Outline(s('L', .135, [(4012, 2860), (4040, 2745), (4075, 2690), (4120, 2672), (4200, 2662), (4290, 2668), (4335, 2695), (4338, 2730), (4310, 2900), (4282, 3055), (4245, 3080), (4180, 3065), (4100, 3050), (4020, 3045), (4005, 2990)]))


def left_cover(x, y, z):
    f = smax(LFLANGE(x, z), np.maximum(y - .122, .095 - y), .003)
    d = LCOVER(x, z)
    f = smin(f, smax(d, np.maximum(y - .146 + .30 * np.maximum(d + .024, 0), .105 - y), .014), .006)
    d = SPEAR(x, z)
    f = smin(f, smax(d, np.maximum(y - .151 + .5 * np.maximum(d + .010, 0), .110 - y), .006), .008)
    r = np.hypot(x - ALT[0], z - ALT[1])
    f = smin(f, smax(r - .0780, np.maximum(y - np.interp(r, [0, .034, .038, .048, .060, .078], [.1640, .1640, .1668, .1655, .158, .147]), .110 - y), .010), .010)
    r = np.hypot(x - KNOB[0], z - KNOB[1])
    return smin(f, smax(r - .0125, np.maximum(y - .1580, .110 - y), .003), .004)


def sprocket_cover(x, y, z):
    d = SPROCKET(x, z)
    c = one('L', .14, 4150, 2880)
    r = np.hypot(x - c[0], z - c[1])
    f = smax(d, np.maximum(y - .138 + .30 * np.maximum(d + .022, 0), .095 - y), .014)
    return f - .0012 * np.exp(-((r - .052) / .003) ** 2) * (y > .12)


def case(x, y, z):
    ay = np.abs(y)
    return smax(CASE(x, z), ay - .105, .014)


# --- Exhaust box under the engine ---
BOX = Outline(s('L', .05, [(4430, 3120), (4480, 3060), (4600, 3040), (4760, 3060), (4900, 3080), (4928, 3130), (4930, 3190), (4900, 3265), (4850, 3300), (4835, 3370), (4810, 3412), (4750, 3420), (4480, 3415), (4420, 3390), (4405, 3250)]))


def exhaust_box(x, y, z):
    return smax(BOX(x, z), np.abs(y - .015) - .095, .028)
