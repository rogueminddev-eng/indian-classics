"""Signed-distance shapes of the Triumph Scrambler 400 X, built on the marks in marks.py."""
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



X = lambda *p: [(10 * a, 10 * b) for a, b in p]

# --- Tank: one piece with sunk knee recesses, rubber pads and a slanting band ---
TANK = Outline(s('R', -.02, ((1762, 1052), (1768, 1026), (1784, 1000), (1810, 976), (1850, 951), (1900, 930), (1960, 914.5), (2010, 907), (2060, 904), (2110, 907), (2150, 914), (2200, 927), (2240, 945), (2274, 966))) +
               s('R', -.07, ((2292, 975), (2312, 1002), (2324, 1030), (2328, 1055), (2325, 1080), (2315, 1105), (2296, 1130))) + s('R', -.12, ((2270, 1150), (2240, 1168), (2205, 1180), (2180, 1186), (2150, 1186), (2120, 1182), (2080, 1174), (2040, 1166), (2000, 1158), (1985, 1150), (1970, 1145), (1940, 1140), (1880, 1127), (1830, 1117), (1788, 1109))) + s('R', -.07, ((1777, 1085), (1766, 1066))), False)
PAD = Trace(((1812, 1058), (1822, 1038), (1848, 1018), (1900, 1001), (1955, 994), (1995, 994.5), (2022, 1004), (2034, 1022), (2030, 1046), (2012, 1072), (1988, 1090), (1965, 1095), (1905, 1085), (1845, 1074), (1819, 1070)))
PAD_IN = Trace(((1830, 1057), (1845, 1038), (1880, 1022), (1925, 1013), (1965, 1009), (1998, 1010), (2014, 1020), (2010, 1042), (1994, 1064), (1972, 1078), (1950, 1079), (1890, 1069), (1840, 1062)))
RECESS = Trace(((1792, 1075), (1800, 1035), (1835, 1000), (1890, 975), (1960, 960), (2030, 956), (2075, 965), (2093, 988), (2088, 1020), (2065, 1060), (2025, 1098), (1985, 1118), (1930, 1116), (1860, 1102), (1810, 1092)))
SCOOP = ((2262, 968), (2281, 1000), (2293, 1035), (2299, 1068))


def picture(x, y, z):
    """Where places on either side show on the right-hand picture."""
    e, _, f, c = CAM['R']
    x, y, z = np.broadcast_arrays(x, -np.abs(y), z)
    q = np.tensordot(_R['R'], np.stack([x - e[0], y - e[1], z - e[2]]), 1)
    return c[0] + f * q[0] / q[2], c[1] + f * q[1] / q[2]


class TankSide:
    """Half width of the tank: one section shape stretched between its foot and crown along the length."""

    def __init__(self):
        L = curve([-.150, -.12, -.09, -.05, 0, .05, .10, .15, .20, .25, .29, .32, .345, .365, .38], [.088, .104, .114, .125, .1370, .1480, .1580, .1650, .1665, .1610, .1490, .1340, .1150, .0900, .0700])
        self.x0, self.G = np.array([-.18, .66]), .003
        xs, zs = np.arange(-.18, .42, .003), np.arange(.66, 1.02, .003)
        from scipy.ndimage import gaussian_filter, gaussian_filter1d
        fine = np.arange(.66, 1.02, .0002)
        ins = [np.nonzero(TANK(np.full_like(fine, x), fine) < 0)[0] for x in xs]
        ok = np.array([len(i) > 25 for i in ins])
        fill = lambda v: gaussian_filter1d(np.interp(xs, xs[ok], v), 2.5, mode='nearest')
        top, low = fill(np.array([fine[i[-1]] for i in ins if len(i) > 25])), fill(np.array([fine[i[0]] for i in ins if len(i) > 25]))
        shape = PchipInterpolator([-.2, 0, .08, .18, .30, .44, .58, .68, .77, .85, .91, .96, 1.0, 1.05], [.72, .74, .82, .90, .955, .99, 1.0, .985, .945, .870, .775, .64, .46, .38])
        W = np.stack([L(x) * shape(np.clip((zs - b) / max(t - b, .05), -.2, 1.05)) for x, t, b in zip(xs, top, low)])
        W = gaussian_filter(W, 1.8, mode='nearest')
        gx, gz = np.gradient(W, .003)
        self.w, self.k = spline_filter(W, 3), spline_filter(1 / np.sqrt(1 + gx ** 2 + gz ** 2), 3)

    def __call__(self, x, y, z):
        x, y, z = np.broadcast_arrays(x, y, z)
        at_ = np.stack([((x - self.x0[0]) / self.G).ravel(), ((z - self.x0[1]) / self.G).ravel()])
        w, k = (map_coordinates(g, at_, order=3, prefilter=False, mode='nearest').reshape(x.shape) for g in (self.w, self.k))
        return (np.abs(y) - w) * k


TANK_SIDE = TankSide()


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



def tank(x, y, z):
    ay = np.abs(y)
    d = TANK(x, z)
    f = smax(d, TANK_SIDE(x, y, z), .026)
    side = sstep(.045, .075, ay)
    f = f + .0060 * sstep(.012, -.016, RECESS(x, y, z)) * side
    p = PAD(x, y, z)
    f = f - (.0052 * sstep(.0020, -.0060, p) - .0014 * sstep(.0010, -.0010, PAD_IN(x, y, z))) * side
    f = f + .0014 * np.exp(-(p / .0012) ** 2) * side
    f = f + .0055 * np.exp(-(near(SCOOP, x, y, z) / .0075) ** 2) * side
    # The welded lower edge: a small step above a rolled lip.
    lip = sstep(.86, .78, z) * (ay > .05)
    f = f + .0030 * lip * np.exp(-((d + .015) / .0048) ** 2) - .0016 * lip * sstep(-.010, -.005, d)
    return smax(f, -smax(ay - .055, z - .80 - .12 * x, .02), .01)


def tank_mat(x, y, z):
    """0 paint, 1 the band with its two pin lines, 2 the knee pads."""
    u, v = picture(x, y, z)
    t = u - (2135.5 - .872 * (v - 1000))
    w = 113 - .012 * (v - 1000)
    band = (t > 0) & (t < w) & ~((t > 4.4) & (t < 9.6)) & ~((t > w - 9.6) & (t < w - 4.4))
    return np.where((PAD(x, y, z) < 0) & (np.abs(y) > .05), 2, np.where(band, 1, 0))


# --- Seats ---
SEAT_F = Outline(s('R', -.03, ((1338, 984), (1350, 977), (1372, 992), (1402, 1010), (1440, 1029), (1480, 1043), (1520, 1052), (1560, 1056), (1600, 1057), (1650, 1054), (1700, 1050), (1740, 1047.5), (1762, 1054))) + s('R', -.09, ((1773, 1076), (1782, 1097), (1780, 1112), (1766, 1124))) + s('R', -.13, ((1720, 1135), (1650, 1145.5), (1580, 1152.5), (1530, 1156), (1480, 1155), (1440, 1149), (1410, 1131), (1370, 1097), (1332, 1064), (1307, 1042))) + s('R', -.10, ((1318, 1016),)), False)
SEAT_R = Outline(s('R', -.02, ((1050, 957), (1062, 944), (1080, 933), (1102, 930), (1160, 933), (1220, 941), (1280, 953), (1318, 963), (1335, 972), (1341, 983))) + s('R', -.10, ((1334, 997), (1318, 1018), (1303, 1037), (1283, 1042), (1250, 1036.5), (1200, 1025), (1150, 1012), (1110, 1001), (1078, 992), (1058, 976))), False)
front_w = curve([-.58, -.54, -.50, -.44, -.37, -.30, -.24, -.18, -.13], [.112, .126, .138, .1440, .1440, .1370, .1230, .1060, .0900])
rear_w = curve([-.82, -.80, -.77, -.70, -.62, -.54], [.078, .088, .0935, .099, .105, .108])


def seat_front(x, y, z):
    ay = np.abs(y)
    crown = .785 + .30 * np.maximum(-.42 - x, 0)
    f = smax(SEAT_F(x, z + .008 * (1 - (y / .10) ** 2) * (ay < .10) * sstep(-.54, -.44, x) * 0), (ay - front_w(x) + .95 * np.maximum(z - crown, 0) + .30 * np.maximum(.765 - z, 0)) * .82, .034)
    return f + .0012 * np.exp(-(near(WELT_F, x, y, z) / .0020) ** 2) * (ay > .05)


def seat_rear(x, y, z):
    ay = np.abs(y)
    f = smax(SEAT_R(x, z), (ay - rear_w(x) + .55 * np.maximum(z - .915 - .10 * (-.70 - x), 0) + .25 * np.maximum(.885 - z, 0)) * .90, .030)
    return f + (.0012 * np.exp(-(near(WELT_R, x, y, z) / .0020) ** 2) + .0010 * np.exp(-(near(SEAM, x, y, z) / .0018) ** 2)) * (ay > .05)


# --- Tail: a pale cowl with the lamp let into its end ---
TAIL = Outline(s('R', -.02, ((958, 992), (961, 981), (968, 977), (1000, 979))) + s('R', -.07, ((1040, 988), (1080, 996), (1120, 1008), (1170, 1024), (1220, 1044), (1250, 1062), (1225, 1070), (1180, 1068), (1130, 1062), (1090, 1056))) + s('R', -.05, ((1040, 1060), (1012, 1055), (985, 1038), (966, 1016))), False)
LAMP = Trace(((950, 960), (962, 982), (978, 998), (1000, 1018), (1022, 1035), (1038, 1043), (1041, 1075), (950, 1075)), False)
tail_w = curve([-.905, -.897, -.888, -.875, -.86, -.84, -.81, -.75, -.65], [.010, .030, .0500, .0660, .0770, .0855, .0905, .0950, .0970])


def tail(x, y, z):
    ay = np.abs(y)
    d = TAIL(x, z + .020 * np.clip(ay / .085, 0, 1) ** 2.4 * sstep(.86, .91, z))
    f = smax(d, (ay - tail_w(x)) * .75, .022)
    return f - .0016 * sstep(.0010, -.0010, LAMP(x, y, z))


def tail_mat(x, y, z):
    return np.where(LAMP(x, y, z) < 0, 1, 0)


# --- Side covers ---
COVER = Outline(s('R', -.140, ((1493, 1190), (1503, 1173), (1530, 1163), (1590, 1159), (1660, 1156), (1740, 1158), (1795, 1168), (1825, 1186), (1833, 1203), (1826, 1222), (1785, 1262), (1735, 1306), (1705, 1328), (1665, 1337), (1630, 1328), (1595, 1302), (1552, 1260), (1515, 1218))), False)
UPPER = Outline(s('R', -.145, ((1510, 1180), (1560, 1170), (1640, 1164), (1740, 1165), (1795, 1174), (1822, 1191), (1826, 1206), (1790, 1236), (1770, 1246), (1745, 1245), (1650, 1222), (1560, 1198))), False)
cover_y = curve([-.41, -.37, -.33, -.27, -.20, -.14, -.08], [.118, .131, .1400, .1460, .1465, .1420, .1330])


def cover(x, y, z, k=1):
    y = k * y
    face = cover_y(x) - .9 * np.maximum(z - .725, 0) ** 1.3 - .16 * np.maximum(.66 - z, 0) + .0050 * sstep(.004, -.004, UPPER(x, z))
    return smax(COVER(x, z), np.maximum(y - face, face - .045 - y), .014)


OVAL = Outline([(-.2810 + .1140 * np.cos(t) * np.cos(.10) - .0760 * np.sin(t) * np.sin(.10), .6660 + .1140 * np.cos(t) * np.sin(-.10) + .0760 * np.sin(t) * np.cos(.10)) for t in np.linspace(0, 2 * np.pi, 72, endpoint=False)], False)


def oval(x, y, z):
    """The round-ended silver cover on the left."""
    d = OVAL(x, z)
    r2 = np.clip(1 + d / .076, 0, 1) ** 2
    face = .1530 + .0020 * (1 - r2) - .0045 * r2 ** 2
    return smax(d, np.maximum(y - face, .120 - y), .010)


BODY_COVER = Outline(s('R', -.110, ((1768, 1336), (1800, 1300), (1850, 1242), (1872, 1220), (1893, 1207), (1912, 1207), (1928, 1215), (1938, 1232), (1945, 1253), (1938, 1278), (1918, 1304), (1902, 1317), (1880, 1326), (1850, 1333), (1800, 1339))), False)


def throttle(x, y, z, k=1):
    y = k * y
    face = .1110 - .10 * np.abs(x + .045) - .5 * np.maximum(z - .665, 0)
    return smax(BODY_COVER(x, z), np.maximum(y - face, .045 - y), .012)


# --- Mudguards: open underneath, drawn round their wheels ---
class Guard:
    def __init__(self, C, top, foot, y, W, D=.050, q=2.5, extra=0., out=None):
        self.C, self.W, self.D, self.q = C, W, D, q
        t, u = s('R', 0, top), s('R', -y, foot)
        self.out = Outline(out or (t + u), False)
        p = np.array(t) - C
        a, r = np.unwrap(np.arctan2(p[:, 1], p[:, 0])), np.hypot(p[:, 0], p[:, 1]) + extra
        self.r = curve(a, r)
        self.flip = a.min() < -.5 and a.max() > 1

    def __call__(self, x, y, z):
        a, r = np.arctan2(z - self.C[1], x - self.C[0]), np.hypot(x - self.C[0], z - self.C[1])
        ay, drop = np.abs(y), self.r(np.where(a < -pi_ / 2, a + 2 * pi_, a)) - r
        e = np.clip(drop / self.D, 0, 1)
        w = self.W(x) * np.maximum(1 - (1 - e) ** self.q, 0) ** (1 / self.q)
        f = smax(smax(self.out(x, z), -drop, .002), (ay - w) * .80, .003)
        return f, ay, drop, w


pi_ = np.pi
FTOP = ((2302, 1605), (2305, 1570), (2314, 1525), (2329, 1472), (2350, 1420), (2382, 1364), (2415, 1323), (2455, 1289), (2500, 1262), (2550, 1242), (2600, 1233), (2650, 1230), (2700, 1231), (2745, 1238), (2792, 1255))
FFOOT = ((2760, 1272), (2742, 1276), (2710, 1273), (2660, 1270), (2610, 1272), (2560, 1282), (2505, 1302), (2462, 1330), (2425, 1366), (2393, 1408), (2368, 1455), (2350, 1505), (2340, 1550), (2336, 1578), (2320, 1594))
F_GUARD = Guard((AXLE_X, RF), FTOP, FFOOT, .060, lambda x: .0650 + 0 * x, .050, 2.4)
def shell(g, x, y, z, th=.0060, ridge=None):
    f, ay, drop, w = g(x, y, z)
    if ridge:
        f = f + .0016 * np.exp(-((drop - ridge) / .0040) ** 2) * (ay > .04)
    return np.maximum(f, -np.maximum(ay - w + th, th - drop))



def front_guard(x, y, z):
    return shell(F_GUARD, x, y, z, .0055)


# --- Engine ---
CASE = Outline(s('R', -.10, ((1730, 1395), (1800, 1405), (1860, 1420), (1940, 1430), (2060, 1442), (2110, 1455), (2122, 1500), (2120, 1580), (2090, 1625), (2010, 1660), (1880, 1660), (1780, 1645), (1735, 1600))), False)
RFLANGE = Outline(s('R', -.130, ((1857, 1440), (1856, 1385), (1868, 1360), (1890, 1348), (1912, 1350), (1930, 1364), (1950, 1392), (1968, 1414), (1992, 1424), (2050, 1436), (2078, 1450), (2098, 1470), (2114, 1495), (2126, 1525), (2126, 1555), (2116, 1583), (2098, 1608), (2070, 1632), (2030, 1650), (1985, 1657), (1935, 1657), (1905, 1642), (1885, 1615), (1868, 1575), (1860, 1530))), False)
RCOVER = Outline(s('R', -.158, ((1862, 1482), (1868, 1458), (1886, 1441), (1915, 1433), (1960, 1435), (2010, 1445), (2050, 1457), (2072, 1474), (2088, 1496), (2094, 1520), (2085, 1545), (2060, 1575), (2030, 1604), (1998, 1630), (1965, 1645), (1935, 1650), (1913, 1636), (1896, 1606), (1880, 1568), (1868, 1525))), False)
FACET = Outline(s('R', -.166, ((1890, 1462), (1990, 1468), (2048, 1482), (2060, 1510), (2010, 1562), (1962, 1605), (1942, 1604), (1915, 1545), (1898, 1500))), False)


def right_cover(x, y, z):
    f = smax(RFLANGE(x, z), np.maximum(-y - .1400, y + .100), .006)
    d = RCOVER(x, z)
    face = .1690 - .30 * np.maximum(FACET(x, z), 0) - 2.0 * np.maximum(d + .010, 0)
    return smin(f, smax(d, np.maximum(-y - face, y + .110), .006), .005)


SPROCKET = Outline(s('R', -.130, ((1727, 1412), (1735, 1392), (1750, 1383), (1775, 1390), (1805, 1402), (1840, 1420), (1856, 1436), (1861, 1470), (1866, 1530), (1866, 1558), (1845, 1572), (1800, 1590), (1770, 1602), (1752, 1598), (1746, 1570), (1738, 1540), (1733, 1470))), False)


def sprocket_cover(x, y, z):
    d = SPROCKET(x, z)
    return smax(d, np.maximum(-y - .1330 + .35 * np.maximum(d + .024, 0), y + .070), .010)


INSERT = Outline(s('R', -.133, ((1738, 1449), (1746, 1447), (1812, 1484), (1825, 1493), (1826, 1505), (1818, 1512), (1752, 1541), (1742, 1540), (1741, 1528), (1752, 1498), (1750, 1486), (1740, 1460))), False)
WINDOWS = [Outline(s('R', -.133, p), False) for p in (((1751, 1480), (1764, 1490), (1765, 1500), (1753, 1511)), ((1757, 1467), (1800, 1492), (1772, 1488)), ((1755, 1530), (1774, 1506), (1812, 1504)))]


def insert(x, y, z):
    f = smax(INSERT(x, z), np.maximum(-y - .1390, y + .125), .003)
    for h in WINDOWS:
        f = smax(f, -h(x, z), .003)
    return f


LCOVER = Outline(s('L', .150, X((493, 450), (495, 440), (501, 430), (510, 422), (524, 414), (543, 406), (560, 402), (577, 402.5), (589, 410), (596, 420), (599, 432), (598, 446), (594, 459), (587, 471), (577, 480), (562, 485), (552, 482), (540, 474), (530, 480), (518, 478.5), (506, 470), (497, 461))), False)
LDOME = Outline(s('L', .160, X((499, 449), (503, 436), (514, 425), (532, 419), (556, 416), (575, 418), (588, 428), (592, 442), (588, 456), (578, 468), (562, 474), (545, 471), (533, 466), (520, 468), (507, 461))), False)


def left_cover(x, y, z):
    d = LCOVER(x, z)
    f = smax(d, np.maximum(y - .1560 + .55 * np.maximum(d + .020, 0), .090 - y), .010)
    f = smin(f, smax(LDOME(x, z), np.maximum(y - .1640 + .45 * np.maximum(LDOME(x, z) + .030, 0), .110 - y), .012), .012)
    r = np.hypot(x - AX, z - AZ)
    return smin(f, smax(r - .0445, np.maximum(y - np.interp(r, [0, .0325, .0345, .0400, .0450, .06], [.1760, .1760, .1800, .1800, .1760, .165]), .110 - y), .004), .014)


def case(x, y, z):
    return smax(CASE(x, z), np.abs(y) - .108, .016)


# --- Heel plates and the sump guard ---
HEEL = Outline(s('R', -.165, ((1551, 1404), (1557, 1399.5), (1580, 1406), (1640, 1428), (1665, 1434), (1680, 1442), (1689, 1455), (1700, 1500), (1713, 1538), (1708, 1546), (1690, 1548.5), (1660, 1548), (1645, 1540), (1630, 1518), (1590, 1452))), False)
HEEL_HOLES = [Outline(s('R', -.165, p), False) for p in (((1615, 1453), (1640, 1450), (1660, 1451), (1674, 1457), (1682, 1470), (1660, 1478), (1633, 1479), (1624, 1470)), ((1645, 1501), (1685, 1501), (1695, 1514), (1690, 1517), (1657, 1516)))]


def heel(x, y, z, k=1):
    y = k * y
    f = smax(HEEL(x, z), np.maximum(y - .1660 - .10 * (.47 - z), .1560 - .10 * (z - .47) * 0 - y), .005)
    for h in HEEL_HOLES:
        f = smax(f, -h(x, z), .003)
    return f


PAN = Outline(s('L', .080, X((471, 461), (478, 462), (488, 468), (500, 476), (512, 483), (528, 486.5), (545, 487), (581, 487.5), (581, 498), (586, 499.5), (560, 501.8), (525, 504), (508, 501), (494, 492), (481, 478))), False)
PAN_IN = Outline(s('L', .080, X((478, 455), (489, 471), (500, 484), (512, 493), (526, 497.5), (560, 496.5), (590, 494.5), (590, 455))), False)


def pan(x, y, z):
    ay = np.abs(y)
    w = .0830 - .10 * np.maximum(x - .20, 0)
    f = smax(PAN(x, z), ay - w, .010)
    return smax(f, -smax(PAN_IN(x, z), ay - w + .0045, .012), .001)


# --- Silencer: two outlets in one body, with a slotted shield ---
CAN = Outline(s('R', -.215, ((1163, 1303), (1172, 1301.5), (1202, 1302), (1213, 1310), (1239, 1334), (1310, 1385), (1390, 1446), (1460, 1505), (1500, 1542), (1514, 1562), (1521, 1590), (1518, 1606), (1500, 1626), (1482, 1640), (1440, 1640), (1405, 1633), (1370, 1610), (1260, 1530), (1150, 1451.5), (1113, 1426), (1103, 1402), (1107, 1390), (1138, 1352), (1138, 1338))), False)


def can(x, y, z):
    t = (x - CAN_A[0]) * CAN_D[0] + (z - CAN_A[1]) * CAN_D[1]
    v = -(x - CAN_A[0]) * CAN_D[1] + (z - CAN_A[1]) * CAN_D[0]
    mid = -.2120 + .0260 * np.clip(t / CAN_LEN, -.3, 1.1)
    half = np.interp(t, [-.08, 0, .02, .20, .30, .36, .40], [.0385, .0385, .0392, .0390, .0370, .0335, .030])
    # Two round bodies side by side, bridged.
    r = np.interp(t, [-.08, 0, .20, .30, .36], [.034, .0375, .037, .034, .030])
    b = np.abs(np.abs(v) - r * .72)
    side = np.abs(y - mid) - half * np.sqrt(np.maximum(1 - np.clip(np.maximum(np.abs(v) - r * .80, 0) / (r * 1.10), 0, .985) ** 2, 0)) + .0050 * np.exp(-(v / .012) ** 2)
    body = np.maximum(smax(CAN(x, z), side * .75, .010) - .0012, .0025 - t)
    # The tail cap: two round barrels with bevelled noses, each bored for its outlet.
    cap = []
    for px in (((1172.5, 1307.7), (1143.6, 1348)), ((1136.4, 1368.4), (1106, 1410.3))):
        c = (np.array(one('R', -.2120, *px[0])) + np.array(one('R', -.2120, *px[1]))) / 2
        a = (x - c[0]) * CAN_D[0] + (z - c[1]) * CAN_D[1]
        rho = np.hypot(-(x - c[0]) * CAN_D[1] + (z - c[1]) * CAN_D[0], y - mid)
        q = smax(rho - .0385, (rho - .0215 - a * .62) * .85, .004)
        cap.append(np.maximum(smax(q, -a, .0025), -np.maximum(rho - .0128, a - .012)))
    cap = np.maximum(smin(*cap, .005), t - .0035)
    return np.minimum(body, cap)


CAN_CAP = Trace(((1080, 1280), (1239.5, 1280), (1239.5, 1333), (1150.5, 1452), (1080, 1452)), False)
HEAT = Trace(((1277, 1392), (1281, 1372), (1293, 1362), (1312, 1371), (1360, 1407), (1420, 1455), (1470, 1500), (1496, 1530), (1504, 1552), (1497, 1568), (1478, 1573), (1452, 1562), (1380, 1508), (1310, 1454), (1284, 1428)))
SLOTS = (((1305, 1385), (1330, 1403)), ((1362, 1433), (1392, 1455)), ((1408, 1465), (1435, 1487)), ((1469, 1512), (1488, 1530)), ((1309, 1421), (1322, 1430)), ((1347, 1448), (1361, 1459)), ((1385, 1477), (1398, 1488)), ((1424, 1506), (1437, 1516)), ((1463, 1535), (1474, 1544)))


def can_mat(x, y, z):
    return np.where(CAN_CAP(x, y, z) < 0, 1, 0)


def heat(x, y, z):
    return smax(HEAT(x, y, z), np.maximum(can(x, y, z) - .0060, y + .2150), .0035)


def heat_mat(x, y, z):
    d = np.full(np.shape(x), 1.)
    for q in SLOTS:
        d = np.minimum(d, near(q, x, y, z) - .0030)
    return np.where((d < 0) & (y < -.22), 1, 0)
