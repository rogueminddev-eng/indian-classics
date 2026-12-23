"""Signed-distance shapes of the Honda H'ness CB350, built on the marks in marks.py."""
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

# --- Tank: a raised middle band, round shoulders and a rolled lower edge ---
TANK = Outline(s('R', -.02, X((353, 247), (356.5, 241), (362.5, 232), (372.5, 219.5), (387.5, 209.5), (402.5, 204), (420, 199.7), (440, 196.7), (460, 195.4), (480, 195), (492.5, 196.5), (500, 199.7), (512.5, 206.5))) +
               s('R', -.06, X((521, 215), (527.5, 226), (530, 239), (527.8, 250))) + s('R', -.11, X((520, 262), (510, 272.5), (500, 278))) + s('R', -.145, X((487.5, 281), (470, 281.7), (455, 281.7), (420, 280.2), (385, 278))) + s('R', -.12, X((350, 276), (342, 275), (341, 271))) + s('R', -.09, X((346, 259),)), False)


class TankSide:
    """Half width of the tank: one section shape stretched between its foot and crown along the length."""

    def __init__(self):
        L = curve([-.215, -.17, -.12, -.06, 0, .05, .11, .17, .23, .28, .32, .345, .36], [.098, .118, .137, .156, .174, .1845, .1890, .1885, .1790, .1600, .1340, .1080, .0850])
        self.x0, self.G = np.array([-.24, .70]), .003
        xs, zs = np.arange(-.24, .40, .003), np.arange(.70, 1.05, .003)
        from scipy.ndimage import gaussian_filter, gaussian_filter1d
        fine = np.arange(.70, 1.05, .0002)
        ins = [np.nonzero(TANK(np.full_like(fine, x), fine) < 0)[0] for x in xs]
        ok = np.array([len(i) > 25 for i in ins])
        fill = lambda v: gaussian_filter1d(np.interp(xs, xs[ok], v), 2.5, mode='nearest')
        top, low = fill(np.array([fine[i[-1]] for i in ins if len(i) > 25])), fill(np.array([fine[i[0]] for i in ins if len(i) > 25]))
        shape = PchipInterpolator([-.2, 0, .10, .22, .40, .52, .62, .72, .81, .89, .95, 1.0, 1.05], [.78, .80, .915, .975, 1.0, .985, .945, .865, .745, .570, .395, .22, .16])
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


def tank(x, y, z):
    ay = np.abs(y)
    d = TANK(x, z)
    f = smax(d, TANK_SIDE(x, y, z), .020)
    # The middle band stands a little proud, edged by a crease on each side.
    edge = np.interp(x, [-.18, -.08, .05, .20, .30], [.074, .076, .078, .080, .070])
    f = f - .0030 * sstep(edge + .007, edge - .007, ay) * sstep(.85, .88, z) * sstep(.30, .22, x)
    # The welded lower edge: a small step above a rolled lip.
    lip = sstep(.93, .80, z) * (ay > .05)
    f = f + .0035 * lip * np.exp(-((d + .015) / .0050) ** 2) - .0020 * lip * sstep(-.010, -.005, d)
    f = smax(f, -smax(ay - .046, .322 + 5 * ay ** 2 - x, .014), .006)
    return smax(f, -smax(smax(ay - .070, z - .79, .02), TANK.lo[0] + .05 - x, .02), .01)


# --- Seats: rider and pillion ---
SEAT_F = Outline(s('R', -.02, X((231.5, 236), (234, 233.3), (240, 232.5), (248, 233.5), (258, 236.3), (268, 239.3), (280, 242), (295, 243.8), (312, 244), (327, 242.6), (340, 240.3), (349, 238.5), (353, 239.5))) + s('R', -.12, X((352, 247), (349, 256), (344, 266), (338.5, 273.5), (333, 277), (320, 278), (300, 278), (280, 277.8))) + s('R', -.14, X((262, 276.5), (250, 273.5), (240, 270), (230.8, 266), (230.8, 252))), False)
SEAT_R = Outline(s('R', -.02, X((133, 232), (135, 228.3), (140, 226.7), (150, 226), (170, 226.8), (200, 229.3), (222, 231.7), (229.5, 233.2), (231, 236))) + s('R', -.12, X((230.4, 250), (229.6, 262), (226, 267.5), (220, 268.2), (200, 266), (175, 262.8), (150, 260.5))) + s('R', -.10, X((139, 259), (134.5, 254.5), (132, 247))), False)
front_w = curve([-.56, -.50, -.43, -.36, -.28, -.22, -.17], [.136, .152, .159, .156, .138, .116, .094])
rear_w = curve([-.84, -.82, -.78, -.70, -.60, -.53], [.090, .099, .105, .114, .124, .130])
SEAM = X((233, 236), (240, 242), (250, 249), (262, 256.5), (274, 264.5), (285, 271.5), (294, 277.5))
WELT_F = X((236, 236), (246, 241.5), (258, 246.5), (272, 250.7), (290, 253.3), (310, 253.6), (330, 252), (344, 248.5), (352, 244.5))
WELT_R = X((133.5, 233), (140, 236.5), (150, 238.3), (175, 240.3), (205, 243.2), (230, 245.3))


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


def seat_front(x, y, z):
    ay = np.abs(y)
    f = smax(SEAT_F(x, z + .0035 * np.exp(-(y / .06) ** 2) * sstep(-.50, -.40, x)), (ay - front_w(x) + .55 * np.maximum(z - .800, 0) + .15 * np.maximum(.770 - z, 0)) * .90, .036)
    return f + (.0016 * np.exp(-(near(SEAM, x, y, z) / .0020) ** 2) + .0008 * np.exp(-(near(WELT_F, x, y, z) / .0024) ** 2)) * (ay > .06)


def seat_rear(x, y, z):
    ay = np.abs(y)
    f = smax(SEAT_R(x, z), (ay - rear_w(x) + .30 * np.maximum(z - .850, 0) + .10 * np.maximum(.825 - z, 0)) * .95, .028)
    return f + .0018 * np.exp(-(near(WELT_R, x, y, z) / .0022) ** 2) * ((ay > .06) | (x < -.78))


# --- Side covers ---
COVER = Outline(s('R', -.155, X((252.5, 293), (254.5, 288), (260, 285.3), (275, 284), (300, 283.2), (325, 283.2), (345, 284.5), (355, 286.3), (359, 290), (360, 297), (358.5, 308), (355, 325), (350.5, 337), (346, 344.5), (339, 348.3), (330, 349), (315, 346.8), (295, 342.3), (282, 339), (274.5, 334), (266, 321), (258, 307))), False)
cover_y = curve([-.50, -.46, -.40, -.33, -.25, -.18, -.13], [.118, .134, .154, .1675, .1715, .1690, .1600])
SWELL = Outline(s('R', -.165, X((366, 318), (345, 319.5), (328, 320.5), (314, 322), (306, 326), (299, 332.5), (292, 339), (287, 346), (290, 362), (366, 362))), False)


def cover(x, y, z, k=1):
    y = k * y
    d = COVER(x, z)
    low = sstep(.545, .520, z)
    face = cover_y(x) - 1.1 * np.maximum(z - .655, 0) ** 1.35 - .16 * np.maximum(.60 - z, 0) + .0055 * sstep(.007, -.004, SWELL(x, z)) - .002 * low
    return smax(d, np.maximum(y - face, face - .050 - y), .016)


# --- Mudguards: painted, open underneath, drawn round their wheels ---
class Guard:
    def __init__(self, C, top, foot, y, W, D=.050, q=2.5, extra=0., out=None):
        self.C, self.W, self.D, self.q = C, W, D, q
        t, u = s('R', 0, X(*top)), s('R', -y, X(*foot))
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
FTOP = ((697.7, 305), (690, 301.5), (680, 298.2), (665, 294.7), (650, 293), (632, 293.8), (615, 298), (600, 304.5), (580, 317), (569, 325), (555, 340), (545, 357), (537.5, 377), (534.7, 395), (534.2, 405.7))
FFOOT = ((545.5, 403), (549, 395), (555.5, 377.5), (565, 360), (580, 342), (592.5, 331), (606, 322.5), (620, 317.2), (645, 313.3), (665, 314.6), (675, 314.6), (684, 311.5))
F_GUARD = Guard((AXLE_X, RF), FTOP, FFOOT, .066, lambda x: .0680 + 0 * x)
FLAP = Guard((AXLE_X, RF), ((545, 357), (537.5, 377), (534.7, 395), (534.0, 405.7), (534.0, 420), (534.6, 432), (536.5, 446), (538.7, 458), (541, 463.5)), ((544.2, 457.5), (545.2, 445), (545.8, 430), (546, 415), (546.3, 401), (552, 385)), .060, lambda x: .0640 + 0 * x, extra=-.0015)
BRACE = Guard((AXLE_X, RF), FTOP, FFOOT, .066, lambda x: .0705 + 0 * x, extra=.0030, out=s('R', -.05, X((581, 316), (590, 306), (605, 297), (616, 295), (619, 301), (621, 318), (620, 336), (612, 339), (600, 340), (588, 333))))
RTOP = ((62.5, 309.3), (70, 300.5), (80, 290.5), (90, 282), (100, 274.7), (110, 268.3), (120, 263.2), (130, 259.8), (142, 257.3), (158, 256.8), (178, 258.5), (200, 264), (218, 272), (232, 282), (246, 296))
RFOOT = ((240, 312), (218, 298.5), (205, 293.3), (190, 289.5), (165, 288), (145, 289.5), (125, 294.5), (110, 301.3), (98, 308), (85, 312.3), (72, 313.8), (65, 313))
R_GUARD = Guard((-AXLE_X, RR), RTOP, RFOOT, .094, curve([-1.06, -1.02, -.95, -.85, -.5], [.088, .0945, .0965, .0970, .0970]), .058, 2.7)


def shell(g, x, y, z, th=.0060, ridge=None):
    f, ay, drop, w = g(x, y, z)
    if ridge:
        f = f + .0016 * np.exp(-((drop - ridge) / .0040) ** 2) * (ay > .04)
    return np.maximum(f, -np.maximum(ay - w + th, th - drop))


def front_guard(x, y, z):
    return shell(F_GUARD, x, y, z, .0060, .036)


def flap(x, y, z):
    return shell(FLAP, x, y, z, .0050)


def brace(x, y, z):
    return shell(BRACE, x, y, z, .0055)


def rear_guard(x, y, z):
    return shell(R_GUARD, x, y, z, .0070, .052)


# --- Engine ---
C2 = lambda *p: [(3960 + (a - 1460) / .428, 3975 + (b - 470) / .428) for a, b in p]
CASE = Outline(s('L', .09, X((316, 397), (322, 378), (335, 369), (355, 364), (400, 364), (425, 366), (440, 374), (446, 388), (446, 425), (432, 440), (400, 444), (350, 444), (330, 436), (320, 420))), False)
RFLANGE = Outline(s('R', -.130, C2((1310, 470), (1320, 400), (1350, 350), (1400, 315), (1460, 303), (1520, 310), (1570, 340), (1610, 352), (1660, 362), (1720, 362), (1770, 390), (1812, 430), (1837, 490), (1832, 560), (1795, 597), (1700, 614), (1600, 619), (1450, 611), (1380, 590), (1335, 540))))
RCOVER = Outline(s('R', -.150, C2((1337, 470), (1350, 410), (1395, 360), (1460, 342), (1520, 354), (1565, 388), (1640, 398), (1750, 428), (1800, 470), (1815, 520), (1795, 560), (1700, 582), (1560, 592), (1440, 590), (1375, 560), (1345, 515))))


def right_cover(x, y, z):
    f = smax(RFLANGE(x, z), np.maximum(-y - .134, y + .100), .003)
    d = RCOVER(x, z)
    f = smin(f, smax(d, np.maximum(-y - .152 + .35 * np.maximum(d + .022, 0), y + .110), .016), .006)
    r = np.hypot(x - CX, z - CZ)
    f = smin(f, smax(r - .0850, np.maximum(-y - np.interp(r, [0, .066, .070, .076, .085, .1], [.1620, .1620, .1665, .1660, .1600, .150]), y + .120), .004), .006)
    r = np.hypot(x - BX, z - BZ)
    return smin(f, smax(r - .0310, np.maximum(-y - .1560, y + .120), .004), .005)


LCOVER = Outline(s('L', .135, X((313.5, 402), (317, 392), (327, 387), (338, 382), (347, 376), (358, 372.5), (372, 373), (384, 377), (394, 384), (400, 396), (400, 418), (393, 432), (380, 441), (365, 444), (345, 441), (330, 432), (319, 420), (314.5, 411))))
SPROCKET = Outline(s('L', .135, X((399, 384), (404, 377), (425, 377.5), (436, 382), (440.5, 392), (440, 405), (433, 412.5), (415, 416), (402, 416), (397, 405))))


def left_cover(x, y, z):
    d = LCOVER(x, z)
    f = smax(d, np.maximum(y - .1300 + .40 * np.maximum(d + .020, 0), .090 - y), .010)
    r = np.hypot(x - AX, z - AZ)
    f = smin(f, smax(r - .0800, np.maximum(y - np.interp(r, [0, .064, .068, .074, .082, .1], [.1470, .1470, .1500, .1490, .142, .13]), .100 - y), .006), .012)
    for t in np.radians([20, 80, 140, 200, 265, 325]):
        f = smin(f, capsule(x, y, z, (AX + .075 * np.cos(t), .125, AZ + .075 * np.sin(t)), (AX + .108 * np.cos(t), .118, AZ + .108 * np.sin(t)), .010), .010)
    return f


def sprocket_cover(x, y, z):
    d = SPROCKET(x, z)
    return smax(d, np.maximum(y - .1340 + .30 * np.maximum(d + .022, 0), .080 - y), .014)


def case(x, y, z):
    return smax(CASE(x, z), np.abs(y) - .108, .016)


# --- Footrest hangers: open castings, the same on both sides ---
HANG = Outline(s('R', -.165, X((241, 398), (250, 393), (259, 387), (264, 384), (280, 385), (300, 386.3), (325, 386.3), (340, 385), (350, 384.5), (358, 388), (361, 396), (359, 403), (354, 410), (355.5, 418), (360, 426), (362.5, 431), (359, 434), (351, 432.5), (344, 423), (338, 419.5), (322, 417.5), (300, 411.5), (275, 404.5), (262, 401), (250, 401.5))), False)
HOLES = [Outline(s('R', -.165, X(*p)), False) for p in (((273.5, 397), (278, 392.3), (298.5, 392.2), (300, 394), (292.5, 401.5), (286, 401)), ((305.5, 403.5), (311.5, 395.5), (320.5, 395.5), (326, 413.5), (322, 414), (307, 408)))]


def hanger(x, y, z, k=1):
    y = k * y
    f = smax(HANG(x, z), np.maximum(y - .1660, .1480 - y), .006)
    for h in HOLES:
        f = smax(f, -h(x, z), .004)
    px, pz = one('R', -.166, 3490, 3975)
    r = np.hypot(x - px, z - pz)
    return smin(f, smax(r - .0300, np.maximum(y - .1720, .140 - y), .005), .008)
