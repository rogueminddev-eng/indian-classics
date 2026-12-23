"""Signed-distance shapes of the TVS Ronin, built on the marks in marks.py."""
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

    def __init__(self, pts, soft=True, pic='F'):
        q = smooth(pts) if soft else np.asarray(pts, float)
        self.lo, self.size = q.min(0) - 25, np.ptp(q, axis=0)
        self.pic = pic
        X, Y = np.arange(self.lo[0], q[:, 0].max() + 25, .5), np.arange(self.lo[1], q[:, 1].max() + 25, .5)
        self.g = spline_filter(sd_poly(X[:, None], Y[None, :], q), 3)

    def __call__(self, x, y, z):
        e, _, f, c = CAM[self.pic]
        x, y, z = np.broadcast_arrays(x, -np.abs(y) if self.pic != 'C' else np.abs(y), z)
        p = np.stack([x.ravel() - e[0], y.ravel() - e[1], z.ravel() - e[2]])
        q = _R[self.pic] @ p
        u = (c[0] + f * q[0] / q[2] - self.lo[0]) / .5, (c[1] + f * q[1] / q[2] - self.lo[1]) / .5
        return (map_coordinates(self.g, np.stack(u), order=3, prefilter=False, mode='nearest') * q[2] / f).reshape(x.shape)



def near(pts, x, y, z, pic='F'):
    """Distance from a line drawn on a side picture."""
    e, _, f, c = CAM[pic]
    x, y, z = np.broadcast_arrays(x, np.abs(y) if pic == 'C' else -np.abs(y), z)
    q = np.tensordot(_R[pic], np.stack([x - e[0], y - e[1], z - e[2]]), 1)
    u, v, d = c[0] + f * q[0] / q[2], c[1] + f * q[1] / q[2], np.full(x.shape, 1e9)
    for a, b in zip(np.array(pts, float), np.array(pts, float)[1:]):
        t = np.clip(((u - a[0]) * (b - a)[0] + (v - a[1]) * (b - a)[1]) / ((b - a) @ (b - a)), 0, 1)
        d = np.minimum(d, np.hypot(u - a[0] - t * (b - a)[0], v - a[1] - t * (b - a)[1]))
    return d * q[2] / f




def picture(x, y, z, pic='F'):
    """Where places on either side show on a right-hand picture."""
    e, _, f, c = CAM[pic]
    x, y, z = np.broadcast_arrays(x, -np.abs(y), z)
    q = np.tensordot(_R[pic], np.stack([x - e[0], y - e[1], z - e[2]]), 1)
    return c[0] + f * q[0] / q[2], c[1] + f * q[1] / q[2]


# --- Tank ---
TANK = Outline(s('F', 0, ((328.6, 172), (329, 168), (331, 162), (336, 153.4), (345, 143.4), (358, 133.4), (372, 124), (386, 115.6), (400, 108), (412, 103), (425, 99.7), (440, 98.4), (455, 99.9), (470, 102.6), (485, 106), (497, 111), (506, 118), (512, 126), (517.6, 134.6), (523, 141.4))) +
               s('F', -.12, ((529, 146.6), (535.4, 154), (541, 162), (542, 168), (540, 178), (536, 187), (530, 193))) + s('F', -.17, ((522, 198), (510, 199.5), (480, 199.6), (440, 199), (400, 197), (360, 194.5), (331, 192.2), (328.4, 189))), False)
CREASE = np.array(((432, 108), (441, 116), (448.6, 126), (452, 136), (450.6, 152), (446, 167), (441, 181)))


class TankSide:
    """Half width of the tank: one section shape stretched between its foot and crown along the length."""

    def __init__(self):
        L = curve([-.21, -.19, -.16, -.12, -.06, 0, .06, .12, .17, .21, .25, .285, .32, .345, .365], [.092, .108, .124, .138, .152, .163, .173, .183, .1905, .1920, .1880, .1770, .1570, .1370, .118])
        self.x0, self.G = np.array([-.24, .69]), .003
        xs, zs = np.arange(-.24, .40, .003), np.arange(.69, 1.02, .003)
        from scipy.ndimage import gaussian_filter, gaussian_filter1d
        fine = np.arange(.69, 1.02, .0002)
        ins = [np.nonzero(TANK(np.full_like(fine, x), fine) < 0)[0] for x in xs]
        ok = np.array([len(i) > 60 for i in ins])
        fill = lambda v: gaussian_filter1d(np.interp(xs, xs[ok], v), 2.5, mode='nearest')
        top = fill(np.array([fine[i[-1]] for i, k in zip(ins, ok) if k]))
        low = np.full(len(xs), .7320)
        shape = PchipInterpolator([-.2, 0, .07, .17, .30, .42, .55, .67, .76, .84, .91, .965, 1.0, 1.05], [.86, .90, .945, .985, 1.0, .992, .965, .915, .855, .765, .640, .490, .33, .28])
        W = np.stack([L(x) * shape(np.clip((zs - b) / max(t - b, .05), -.2, 1.05)) for x, t, b in zip(xs, top, low)])
        W = gaussian_filter(W, 1.5, mode='nearest')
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
    # Knee hollows: the side steps in behind a curved crease and runs out towards the seat.
    u, v = picture(x, y, z)
    d = np.interp(v, CREASE[:, 1], CREASE[:, 0]) - u
    dent = .0125 * sstep(-6, 20, d) * sstep(125, 25, d) * sstep(98, 136, v) * sstep(194, 160, v)
    o = TANK(x, z)
    f = smax(o, TANK_SIDE(x, y, z) + dent, .016)
    # The pressed seam along the foot and round the nose.
    seam = np.exp(-((o + .0135) / .0021) ** 2) * sstep(.09, .125, ay) * sstep(.765, .750, z) * sstep(.330, .290, x)
    f = f + .0024 * seam
    return smax(f, -smax(ay - .060, z - .815 - .10 * np.clip(x, 0, .3), .02), .01)


# --- Seat ---
SEAT = Outline(s('F', 0, ((99, 136), (104, 133.6), (115, 133), (132, 134.6), (150, 136.6), (180, 141), (200, 145), (217, 150), (235, 155), (255, 159), (280, 161.6), (300, 162), (318, 161), (326, 161.4), (329, 164))) +
               s('F', -.11, ((328.4, 175), (327, 190), (322, 196.4), (315, 200.6), (300, 203), (270, 202.6), (240, 201), (213, 198), (190, 194), (165, 185.4), (140, 175.6), (118, 168.4), (109, 165), (101, 160.4))) + s('F', -.05, ((96.6, 153), (95.6, 147), (96.6, 141))), False)
seat_w = curve([-.83, -.81, -.78, -.74, -.68, -.60, -.50, -.40, -.30, -.22, -.18], [.078, .098, .112, .1230, .1330, .1410, .1450, .1380, .1230, .1100, .1040])


def seat(x, y, z):
    ay = np.abs(y)
    crown = np.interp(x, [-.82, -.72, -.62, -.54, -.44, -.36, -.18], [.862, .858, .842, .822, .792, .780, .776])
    f = smax(SEAT(x, z), (ay - seat_w(x) + .95 * .010 * np.logaddexp(0, (z - crown) / .010) + .30 * .010 * np.logaddexp(0, (.765 + .10 * np.clip(-.40 - x, 0, 1) - z) / .010)) * .80, .034)
    return f + .0011 * np.exp(-(near(SEAT_LINE, x, y, z) / .0019) ** 2) * (ay > .05)


# --- Side covers and the plastic body round them ---
COVER = Trace(((249, 213.4), (253, 207.6), (262, 205), (300, 205.4), (340, 208), (372, 211), (382, 215.4), (387, 223), (386, 234), (377, 252), (366, 270), (359, 277), (350, 279), (320, 278.4), (307, 276.4), (298, 270), (281, 251), (263, 233), (251, 221.4)))
INNER = Trace(((267, 224), (272, 220.6), (285, 220), (330, 220), (368, 220.6), (377, 225.6), (377.4, 234), (366, 256), (358, 264), (348, 265.4), (316, 265), (306, 262.4), (286, 246), (270, 230)))


def side_covers(x, y, z):
    ay = np.abs(y)
    d, e = COVER(x, y, z), INNER(x, y, z)
    face = cover_y(x, z) - .0085 * np.clip(1 + d / .030, 0, 1) ** 2.4
    face = face - .0065 * sstep(.004, -.008, e)
    f = smax(d, np.maximum(ay - face, cover_y(x, z) - .034 - ay), .005)
    return f


def cover_mat(x, y, z):
    return np.where((INNER(x, y, z) < -.0062) & (np.abs(y) > cover_y(x, z) - .022), 1, 0)


BODY = Trace(((262, 204), (300, 204), (313, 203.6), (321, 194.4), (330, 193.6), (360, 195.4), (400, 198.6), (420, 200.4), (428, 204), (430.4, 211), (428, 214), (409, 214), (402, 223), (396, 238), (391, 250), (386, 262), (378, 274), (366, 283), (352, 286), (312, 284), (298, 279), (278, 258), (258, 236), (247, 222), (250, 209)), False)


def side_body(x, y, z):
    ay = np.abs(y)
    d = BODY(x, y, z)
    lid = np.interp(z, [.690, .745], [0, .022])
    face = cover_y(x, z) - .0065 - lid - .0100 * sstep(.004, -.010, COVER(x, y, z)) - .0060 * np.clip(1 + d / .014, 0, 1) ** 2
    f = smax(d, np.maximum(ay - face, cover_y(x, z) - .060 - ay), .004)
    # A shallow channel lets the cover sit in the body.
    return smax(f, -np.maximum(np.abs(COVER(x, y, z)) - .0022, face - .006 - ay), .001)


# --- Silver-edged air scoop beside the engine ---
SCOOP = Trace(((400, 224), (406, 215.6), (412, 213.4), (429, 212.8), (435.4, 215.4), (434, 221), (423, 240), (418, 245), (411, 246.4), (393, 246.4), (390, 244), (391.4, 239.6), (396, 237)))
SCOOP_IN = Trace(((401.6, 225), (404, 223.8), (419, 223.8), (420.4, 226), (415, 237), (412.6, 238.2), (397, 237.8), (396, 236)), False)


def scoop(x, y, z):
    ay = np.abs(y)
    d = SCOOP(x, y, z)
    skew = np.interp(x, [-.03, .07], [.1560, .1770])
    face = skew - .0060 * np.clip(1 + d / .010, 0, 1) ** 2 - .0050 * sstep(.0015, -.0015, SCOOP_IN(x, y, z))
    return smax(d, np.maximum(ay - face, skew - .035 - ay), .003)


def scoop_mat(x, y, z):
    return np.where(SCOOP_IN(x, y, z) < .0004, 1, 0)


# --- Tail unit with its lamp, and the rear mudguard ---
TAIL = Outline(s('F', 0, ((95.4, 171.4), (100, 168.6), (108, 168.4))) + s('F', -.09, ((120, 173), (146, 182.6), (184, 196), (184, 200.4), (160, 197), (140, 193), (118, 189.6), (108, 188.4), (102, 185.6), (98.6, 180))), False)
LAMP_ = Outline(s('F', -.03, ((90, 168), (97, 171), (111.6, 177.4), (112, 182.6), (104, 181.4), (97.6, 179.6), (90, 178))), False)


def tail_unit(x, y, z):
    ay = np.abs(y)
    X = x - 5.2 * np.minimum(ay, .11) ** 2
    w = np.interp(x, [-.82, -.76, -.70, -.60], [.1080, .1130, .1150, .1150])
    f = smax(TAIL(X, z + .10 * ay ** 1.5), (ay - w) * .9, .006)
    # A raised lip frames the lamp.
    return f + .0022 * sstep(.0015, -.0015, LAMP_(X, z + .10 * ay ** 1.5)) * (ay < .093)


def tail_mat(x, y, z):
    ay = np.abs(y)
    X = x - 5.2 * np.minimum(ay, .11) ** 2
    return np.where((LAMP_(X, z + .10 * ay ** 1.5) < 0) & (ay < .090) & (x < -.735), 1, 0)


FENDER = Outline(s('F', -.03, ((49, 200.6), (60, 196), (72, 192), (86, 189.4), (100, 188))) + s('F', -.08, ((118, 190.6), (150, 198), (175, 205), (195, 214), (206, 223), (213, 229.4), (195, 229.6), (183, 225.4), (165, 217.4), (140, 209.6), (120, 205.6), (100, 204.4), (75, 205.6), (60, 203.4))), False)
fender_w = curve([-.96, -.92, -.88, -.80, -.70, -.60, -.52], [.0600, .0720, .0800, .0880, .0950, .1010, .1040])


def fender(x, y, z):
    ay = np.abs(y)
    w = fender_w(x)
    q = np.clip(ay / w, 0, 1.1)
    d = FENDER(x, z + .0080 * (q ** 3 - 1))
    f = smax(d, (ay - w) * .9, .008)
    # Hollow underneath.
    return smax(f, -smax(FENDER(x, z + .0060), ay - w + .0040, .004), .001)


# --- Front mudguard and hugger ---
class Guard:
    """Drawn round the wheel: outer radius, skirt depth and width, open underneath."""

    def __init__(self, C, r, a0, a1, W, D, q, drop, slant=0., rear=0.):
        self.__dict__.update(C=C, r=r, a0=a0, a1=a1, W=W, D=D, q=q, drop=drop, slant=slant, rear=rear)
        t = np.radians(np.linspace(a0, a1, 40))
        P = np.array([[C[0] + (r + o) * np.cos(b), C[1] + (r + o) * np.sin(b)] for b in t for o in (.002, -drop)])
        self.lo, self.hi = P.min(0), P.max(0)

    def __call__(self, x, y, z, th=.0045):
        x, y, z = np.broadcast_arrays(x, y, z)
        a, rr = np.degrees(np.arctan2(z - self.C[1], x - self.C[0])), np.hypot(x - self.C[0], z - self.C[1])
        a = np.where(a < -90, a + 360, a)
        lip = .0035 * sstep(self.a0 + 14, self.a0, a)
        d, ay = self.r + lip - rr, np.abs(y)
        e = np.clip(d / self.D, 0, 1)
        w = self.W(a) * np.maximum(1 - (1 - e) ** self.q, 0) ** (1 / self.q)
        k = np.pi / 180 * self.r
        cut = np.maximum((self.a0 + self.slant * d / self.drop - a) * k, (a - self.a1 + self.rear * d / self.drop) * k)
        f = smax(np.maximum(np.maximum(-d, d - self.drop), cut), (ay - w) * .80, .003)
        return np.maximum(f, -np.maximum(ay - w + th, th - d))


F_GUARD = Guard((AXLE_X, RF), .3225, 66.5, 181.5, lambda a: .0600 + 0 * a, .030, 2.5, .0330, 11., 4.)
R_GUARD = Guard((-AXLE_X, RR), .3260, 24., 76.5, lambda a: .0720 + 0 * a, .034, 2.8, .0480, 6., -10.)


def front_guard(x, y, z):
    return F_GUARD(x, y, z)


def hugger(x, y, z):
    return R_GUARD(x, y, z)


# --- Engine covers ---
CASE = Outline(s('F', -.10, ((377, 300), (386, 290), (404, 284), (430, 284), (462, 292), (474, 302), (479, 322), (470, 340), (450, 350), (400, 352), (380, 346), (372, 330))), False)
RFACE = Outline(s('F', -.150, ((375, 326), (376.4, 309), (385, 296), (397, 288.6), (409, 288.6), (418, 293), (426, 297.6), (450, 299.6), (464, 303), (472.6, 313), (474, 326), (466, 335), (446, 341.6), (418, 344.6), (400, 346.6), (386, 342.6), (377.6, 335))), False)
LFACE = Outline(s('C', .175, ((410.6, 428), (416, 413), (428, 403), (446, 400), (480, 398.6), (500, 398.6), (512, 403.6), (519, 417), (520, 433), (514, 448), (506, 457), (494, 460), (468, 459), (440, 455), (420, 447), (412.4, 438))), False)


def case(x, y, z):
    return smax(CASE(x, z), np.abs(y) - .118, .016)


def right_cover(x, y, z):
    y = -y
    d, r = RFACE(x, z), np.hypot(x - TVS_C[0], z - TVS_C[1])
    e = np.clip(1 + d / .035, 0, 1)
    f = smax(d, np.maximum(y - (.1580 - .0050 * e ** 2 - .014 * e ** 8), .100 - y), .008)
    # The round badge housing stands proud; the forward lobe is dished.
    f = smin(f, smax(r - .0575, np.maximum(y - .1740, .100 - y), .006), .004)
    lobe = np.hypot((x - .150) / .034, (z - .418) / .042) - 1
    return f + .0050 * sstep(.05, -.10, lobe)


def left_cover(x, y, z):
    d, r = LFACE(x, z), np.hypot(x - BTN_C[0], z - BTN_C[1])
    e = np.clip(1 + d / .040, 0, 1)
    f = smax(d, np.maximum(y - (.1910 - .0040 * e ** 2 - .020 * e ** 9), .100 - y), .010)
    f = f + .0030 * np.exp(-((r - .0530) / .0020) ** 2)
    # A flat field with softened corners carries the letters.
    q = np.maximum(np.abs(x + .0850 - .0) - .0720, np.abs(z - .4160) - .0380)
    return f + .0014 * sstep(.004, -.002, q) * (r > .056)


# --- Belly pan, open on top with slots in its nose ---
PAN = Outline(s('F', -.125, ((392, 361), (420, 360), (446, 353), (466, 342.6), (478, 332), (489, 328), (512, 332), (522, 336.4), (525.6, 344), (520.6, 355), (511, 370), (501, 380), (490, 388), (478, 393.6), (465, 396.8), (430, 397.4), (390, 397.2), (386, 393), (397, 386.6), (403, 381), (388, 384), (385, 374))), False)
PAN_IN = Outline(s('F', -.05, ((392, 340), (478, 300), (516, 320), (520, 345), (506, 369), (497, 377), (486, 384), (475, 389.4), (464, 392.6), (430, 393.4), (408, 393))), False)
VENTS = [Trace(q, False) for q in (((517, 351), (508.5, 355), (505.4, 361.4), (508, 362.8), (514.6, 358)), ((512, 361.6), (504.4, 364.6), (500.2, 370.6), (503, 372), (508.6, 367.8)), ((506, 371.6), (498.6, 374), (493.6, 379), (495.4, 381.2), (501.6, 378)))]


def pan(x, y, z):
    ay = np.abs(y)
    w = np.interp(x, [-.04, .02, .12, .20, .26, .30, .33], [.1280, .1320, .1340, .1320, .1220, .1060, .0800]) - .32 * np.clip(.262 - z, 0, .1)
    f = smax(PAN(x, z), (ay - w) * .80, .012)
    f = smax(f, -smax(PAN_IN(x, z), ay - w + .0055, .014), .001)
    for v in VENTS:
        f = smax(f, -np.maximum(v(x, y, z), .064 - ay), .002)
    slot = np.maximum(np.abs(ay - .030) - .0120, np.abs(z - .300) - .0300)
    return smax(f, -np.maximum(slot, .16 - x), .002)


# --- Silencer: a slanting body with a stepped shield ---
CAN = Outline(s('F', -.225, ((74, 301.6), (84, 300.4), (100, 300.4), (113, 301.4), (135, 306.6), (170, 319.6), (205, 333.6), (235, 341.6), (255, 349.6), (266, 353.4), (268, 362), (267.4, 375), (265, 381.4), (250, 383.8), (215, 382.6), (190, 377.6), (160, 367), (120, 356.8), (100, 350), (80, 346.4), (65, 337), (66, 322), (70, 308))), False)
SHIELD = Trace(((103, 312), (106, 304.4), (112, 301.6), (135, 306.8), (170, 319.8), (205, 333.8), (234, 341.4), (231, 354), (226, 368.6), (200, 367.6), (170, 364), (157, 358), (146, 345), (133, 338.6), (99, 328.4)), False)
SLOT = Trace(((139, 317), (141, 312.8), (146, 313.4), (170, 321.6), (195, 330.6), (199, 333.6), (197.6, 338.6), (193, 339), (170, 331.6), (144, 322.6)))


def can_mid(t):
    return np.interp(t, [-.04, .10, .25, .40, .50], [-.2220, -.2170, -.2020, -.1780, -.1550])


def can_tv(x, z):
    return (x - CAN_A[0]) * CAN_D[0] + (z - CAN_A[1]) * CAN_D[1], -(x - CAN_A[0]) * CAN_D[1] + (z - CAN_A[1]) * CAN_D[0]


def can(x, y, z):
    t, v = can_tv(x, z)
    half = np.interp(t, [-.05, 0, .05, .30, .40, .48], [.0400, .0490, .0540, .0540, .0480, .0380])
    half = np.where(y > can_mid(t), half * .80, half)
    side = np.abs(y - can_mid(t)) - half * np.maximum(1 - np.clip(np.abs(v) / .0740, 0, .995) ** 2.3, 0) ** (1 / 2.3)
    f = smax(CAN(x, z), side * .75, .008)
    f = f + .0014 * np.exp(-((t - .0480) / .0018) ** 2) + .0010 * np.exp(-((t - .4050) / .0018) ** 2)
    r = np.hypot(v - .002, y - can_mid(t))
    return smax(f, -np.maximum(r - .0225, t + .0200), .003)


def heat(x, y, z):
    t, v = can_tv(x, z)
    out = can_mid(t) - .0590 - y
    half = .0596 * np.maximum(1 - np.clip(np.abs(v) / .0800, 0, .995) ** 2.3, 0) ** (1 / 2.3)
    face = (can_mid(t) - half - y) * .8
    f = smax(smax(SHIELD(x, y, z), face, .003), np.maximum(-(can(x, y, z)) - .0060, y - can_mid(t) + .0050), .001)
    return smax(f, -np.maximum(SLOT(x, y, z), out + .0045), .0015)
