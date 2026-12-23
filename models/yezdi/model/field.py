"""Signed-distance shapes of the Yezdi Adventure, built on the marks in marks.py."""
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
        self.lo = q.min(0) - 25
        self.pic = pic
        X, Y = np.arange(self.lo[0], q[:, 0].max() + 25, .5), np.arange(self.lo[1], q[:, 1].max() + 25, .5)
        self.g = spline_filter(sd_poly(X[:, None], Y[None, :], q), 3)

    def __call__(self, x, y, z):
        e, _, f, c = CAM[self.pic]
        x, y, z = np.broadcast_arrays(x, -np.abs(y) if self.pic in ('R', 'RF', 'RB') else np.abs(y), z)
        p = np.stack([x.ravel() - e[0], y.ravel() - e[1], z.ravel() - e[2]])
        q = _R[self.pic] @ p
        u = (c[0] + f * q[0] / q[2] - self.lo[0]) / .5, (c[1] + f * q[1] / q[2] - self.lo[1]) / .5
        return (map_coordinates(self.g, np.stack(u), order=3, prefilter=False, mode='nearest') * q[2] / f).reshape(x.shape)



def near(pts, x, y, z, pic='R'):
    """Distance from a line drawn on a side picture."""
    e, _, f, c = CAM[pic]
    x, y, z = np.broadcast_arrays(x, np.abs(y) if pic[0] == 'L' else -np.abs(y), z)
    q = np.tensordot(_R[pic], np.stack([x - e[0], y - e[1], z - e[2]]), 1)
    u, v, d = c[0] + f * q[0] / q[2], c[1] + f * q[1] / q[2], np.full(x.shape, 1e9)
    for a, b in zip(np.array(pts, float), np.array(pts, float)[1:]):
        t = np.clip(((u - a[0]) * (b - a)[0] + (v - a[1]) * (b - a)[1]) / ((b - a) @ (b - a)), 0, 1)
        d = np.minimum(d, np.hypot(u - a[0] - t * (b - a)[0], v - a[1] - t * (b - a)[1]))
    return d * q[2] / f




def picture(x, y, z, pic='RF'):
    """Where places on either side show on a right-hand picture."""
    e, _, f, c = CAM[pic]
    x, y, z = np.broadcast_arrays(x, -np.abs(y), z)
    q = np.tensordot(_R[pic], np.stack([x - e[0], y - e[1], z - e[2]]), 1)
    return c[0] + f * q[0] / q[2], c[1] + f * q[1] / q[2]


# --- Tank with its red band, white lower half and black front cowl ---
TANK = Outline(s('R', -.03, ((402.5, 217), (404.5, 211.5), (407, 206), (410, 199.8), (414, 194), (419, 189.8), (430, 184), (440, 179.6), (450, 175.2), (460, 171.2), (470, 168.4), (480, 167.4), (490, 167.6), (500, 169.4), (510, 170.8), (522, 171.6), (534, 172.8), (540, 176))) +
               [[.386, .945], [.411, .905], [.396, .872], [.373, .848], [.342, .820], [.308, .797], [.262, .781]] + s('R', -.13, ((512, 229.6), (490, 230.6), (470, 231.4), (450, 232), (430, 232.4), (415, 232.4), (408, 231.4), (404, 228), (402.5, 223))), False)


class TankSide:
    """Half width of the tank: one section shape stretched between its foot and crown along the length."""

    def __init__(self):
        L = curve([-.21, -.19, -.17, -.14, -.10, -.05, 0, .06, .12, .18, .24, .30, .35, .39, .43], [.085, .098, .110, .125, .1400, .1530, .1610, .1660, .1670, .1665, .1650, .1610, .1555, .1510, .149])
        self.x0, self.G = np.array([-.24, .73]), .003
        xs, zs = np.arange(-.24, .47, .003), np.arange(.73, 1.06, .003)
        from scipy.ndimage import gaussian_filter, gaussian_filter1d
        fine = np.arange(.73, 1.06, .0002)
        ins = [np.nonzero(TANK(np.full_like(fine, x), fine) < 0)[0] for x in xs]
        ok = np.array([len(i) > 60 for i in ins])
        fill = lambda v: gaussian_filter1d(np.interp(xs, xs[ok], v), 2.5, mode='nearest')
        top = fill(np.array([fine[i[-1]] for i, k in zip(ins, ok) if k]))
        low = np.where(xs > .20, np.interp(.20, xs, fill(np.array([fine[i[0]] for i, k in zip(ins, ok) if k]))), fill(np.array([fine[i[0]] for i, k in zip(ins, ok) if k])))
        shape = PchipInterpolator([-.2, 0, .05, .12, .24, .33, .44, .545, .63, .706, .79, .867, .93, 1.0, 1.05], [.70, .74, .81, .885, .965, .995, 1.0, .995, .960, .900, .805, .690, .52, .32, .26])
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
COWL = ((466, 172.2), (471, 173.6), (478, 177), (485, 188), (492, 200), (494, 206), (494.5, 214))


def tank(x, y, z):
    ay = np.abs(y)
    f = smax(TANK(x, z), TANK_SIDE(x, y, z), .020)
    # The front is a hollow shell in which the fork and the lamp brackets swing.
    ahead = x - fork_x(z) + .052
    f = smax(f, -smax(ay - .1455, -.040 - ahead, .008), .003)
    f = smax(f, -np.maximum(ay - .050, -.046 - ahead), .003)
    # The middle ridge of the crown, the shut line of the cowl and the rolled lower lip.
    f = f - .0022 * sstep(.0260, .0215, ay) * sstep(.90, .97, z) * sstep(.31, .28, x)
    f = f + .0016 * np.exp(-(near(COWL, x, y, z, 'RF') / .0016) ** 2) * (z > .84)
    return smax(f, -smax(ay - .055, z - .825 - .06 * x, .02), .01)


BAND = np.array(((386, 212.6), (393, 211), (433, 206), (460, 202.6), (487, 199.3), (500, 197.6)))
BAND_LOW = np.array(((386, 217.2), (392.3, 215.6), (433, 210), (460, 207), (487, 204.3), (500, 203)))


def tank_mat(x, y, z):
    """0 main colour, 1 red band, 2 second colour, 3 the black front cowl."""
    u, v = picture(x, y, z)
    a, b = np.interp(u, *BAND.T), np.interp(u, *BAND_LOW.T)
    c = np.interp(v, [p[1] for p in COWL], [p[0] for p in COWL])
    m = np.where(v < a, 0, np.where(v < b, 1, 2))
    m = np.where((u > c) & (v < 209), 3, m)
    m = np.where((x > fork_x(z) - .100) & (np.abs(y) < .1445) & (z < 1.0), 3, m)
    return np.where((np.abs(y) < .055) & (z < .815) & (x < .30), 2, m)


# --- Seats ---
SEAT_F = Outline(s('R', -.04, ((404.5, 214.6), (400, 216.4), (390, 218.4), (378, 219.5), (365, 219.6), (352, 218.6), (340, 216), (328, 212.2), (317, 207.6), (309, 206))) + s('R', -.13, ((301, 214), (303, 221.5), (310, 227), (320, 233.4), (331, 241), (337, 242.4), (360, 241.8), (394, 240.6), (398.5, 237), (403.5, 231.4), (405.4, 226))), False)
SEAT_R = Outline(s('R', -.03, ((239, 196), (241.6, 193), (246.6, 188.4), (252, 188.1), (262, 188.9), (280, 191), (296, 192.9), (304, 194.2), (308, 196.6), (312.5, 201.5))) + s('R', -.12, ((317, 209), (317.4, 213), (315, 216.6), (306.4, 224.8), (301, 223.2), (292, 219.2), (282, 215.4), (268, 212), (252, 208.2), (240, 205.6), (238.8, 200))), False)
front_w = curve([-.60, -.56, -.50, -.44, -.38, -.31, -.25, -.20], [.128, .138, .1480, .1480, .1410, .1260, .1110, .1000])
rear_w = curve([-.86, -.82, -.77, -.70, -.62, -.56, -.53], [.072, .092, .110, .1240, .1300, .1260, .1160])


def seat_front(x, y, z):
    ay = np.abs(y)
    crown = .806 + .22 * np.maximum(-.42 - x, 0)
    f = smax(SEAT_F(x, z), (ay - front_w(x) + .85 * np.maximum(z - crown, 0) + .34 * np.maximum(.775 - z, 0)) * .82, .030)
    return f + .0010 * np.exp(-(near(PIPE_F, x, y, z) / .0020) ** 2) * (ay > .06)


def seat_rear(x, y, z):
    ay = np.abs(y)
    edge = .905 - .11 * (x + .60)
    f = smax(SEAT_R(x, z), (ay - rear_w(x) + .62 * np.maximum(z - edge, 0) + .20 * np.maximum(.86 - z, 0)) * .86, .016)
    return f


# --- Tail cap ---
CAP = Outline(s('R', -.03, ((216.4, 206.6), (222, 205.8), (232, 205.4), (238, 206.6))) + s('R', -.08, ((247, 210.4), (240, 213.4), (230, 216.3), (222, 216.6), (219.4, 213))), False)


def tail_cap(x, y, z):
    ay = np.abs(y)
    w = np.interp(x, [-.96, -.93, -.90, -.86, -.82], [.0840, .0920, .0950, .0920, .0800])
    d = smax(CAP(x, z + .0130 * np.clip(ay / .09, 0, 1) ** 2.2), CAP(x, z - .0050 * np.clip(ay / .09, 0, 1) ** 2), .003)
    return smax(d, (ay - w) * .8, .010)


# --- Beak: a coloured blade over dark winglets ---
BEAK = Outline(s('R', 0, ((574, 205.8), (582, 204), (592, 202), (601, 201.2), (612, 202.2), (625, 205), (640, 208.6), (646, 209.8), (650.5, 208), (658, 211.2), (666.4, 217.2))) + s('R', -.09, ((656, 216.4), (640, 215.6), (626, 214.4), (614, 212.8), (600, 214), (588, 217), (580, 217.8), (574, 216.6))), False)
beak_w = curve([.47, .52, .58, .63, .68, .72, .76, .80, .84, .864], [.0820, .0860, .0920, .1000, .1050, .0980, .0860, .0730, .0570, .0440])
BEAK_LINE = ((560, 219), (612.5, 212.6), (621.5, 206.8), (634, 209.4), (646.5, 211.4), (650, 200))


def beak(x, y, z):
    ay = np.abs(y)
    w = beak_w(x)
    q = np.clip(ay / w, 0, 1.2)
    # Crowned on top, with a raised middle panel and drooping winglets.
    d = BEAK(x, z + (.0140 * q ** 2.4) * sstep(.50, .62, x) - .0020 * sstep(.62, .52, q))
    f = smax(d, (ay - w) * .85, .006)
    return smax(f, -smax(BEAK(x, z + .0140 * q ** 2.4 * sstep(.50, .62, x) + .0050), ay - w + .0040, .006), .001)


def beak_mat(x, y, z):
    """0 second colour, 1 dark winglets and tip."""
    u, v = picture(x, y, z, 'R')
    ay = np.abs(y)
    k = v - 6. * np.clip(ay / .1, 0, 1.1) ** 2.4 * sstep(.50, .62, x)
    line = np.interp(u, [p[0] for p in BEAK_LINE], [p[1] for p in BEAK_LINE])
    side = (x > .56) & (ay > np.interp(x, [.56, .62, .72, .80, .86], [.095, .080, .070, .050, .034]))
    return np.where((u > 612) & (k > line - .2) & (ay > .012) | (u > 648) | side, 1, 0)


# --- Front mudguard ---
pi_ = np.pi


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


F_GUARD = Guard((AXLE_X, RF), .3640, 80.5, 192.5, lambda a: .0585 + 0 * a, .034, 2.6, .0330, 15., 5.)


def front_guard(x, y, z):
    return F_GUARD(x, y, z)


# --- Lamp body ---
def lamp_body(x, y, z):
    a, b = np.array(LAMP[1:]), np.array(SPOT[1:])
    d = b - a
    t = np.clip(((y - a[0]) * d[0] + (z - a[1]) * d[1]) / (d @ d), 0, 1)
    r = .0735 - .0175 * t
    rho = np.hypot(y - a[0] - t * d[0], z - a[1] - t * d[1]) - r
    back = np.clip((.5450 - x) / .085, 0, 1)
    rho = rho + .030 * back ** 2.0
    front = .5790 - .010 * t
    f = smax(rho, np.maximum(x - front, .462 - x), .010)
    f = f + .0014 * np.exp(-((x - .5180) / .0020) ** 2)
    bore = np.maximum(np.hypot(y - SPOT[1], z - SPOT[2]) - .0430 + .32 * (front - x), front - .034 - x)
    big = np.maximum(np.hypot(y - LAMP[1], z - LAMP[2]) - .0655, front - .022 - x)
    return smax(smax(f, -bore, .003), -big, .001)


# --- Engine ---
CASE = Outline(s('R', -.12, ((398, 305), (420, 300), (445, 303), (468, 303), (478, 308), (482, 320), (481, 333), (470, 345), (446, 350), (412, 349), (396, 341), (392, 325))), False)
RFACE = Outline(s('R', -.175, ((395.2, 316), (399, 312.2), (408, 310.8), (418, 309.8), (420.4, 306), (421.6, 301.6), (425, 299.6), (434, 299.6), (438.6, 303.4), (443, 308.2), (452, 309.2), (468, 310), (475.4, 312.4), (479, 317.6), (479.6, 324), (478.8, 331.6), (475.6, 337), (469, 340.2), (452, 341), (434, 341), (420, 339.4), (406, 335), (397.6, 331), (394.8, 325))), False)
LFACE = Outline(s('L', .172, ((428.4, 330), (428, 319), (430.6, 313), (437, 310), (450, 309.2), (468, 309), (492, 310.2), (505, 313.4), (511.6, 318), (513, 324), (512, 331.6), (508, 336.4), (496, 339.4), (470, 341.4), (450, 341.6), (437, 340), (431, 336))), False)
R_LINES = [((395, y0), (420, y0 + .3), (478.5, y0 + 1.)) for y0 in (320.4, 322.6, 325.0, 327.4, 330.0)]
L_LINES = [((512, y0 - .8), (470, y0), (429, y0 + .6)) for y0 in (318.8, 321.0, 323.4, 325.8, 328.4)]


def engine_side(O, lines, joint, k, pic, bulge, x, y, z):
    y = k * y
    d = O(x, z)
    r = np.clip(1 + d / .055, 0, 1)
    face = bulge - .0060 * r ** 2 - .0170 * r ** 9
    f = smax(d, np.maximum(y - face, .100 - y), .012)
    # Shut line across the casting and five shallow ribs.
    f = f + .0014 * np.exp(-((x - joint - .03 * np.maximum(z - .45, 0)) / .0014) ** 2)
    for q in lines:
        f = f + .0011 * np.exp(-(near(q, x, y, z, pic) / .0013) ** 2)
    return f


def right_cover(x, y, z):
    return engine_side(RFACE, R_LINES, -.0340, -1, 'R', .1830, x, y, z)


def left_cover(x, y, z):
    return engine_side(LFACE, L_LINES, -.0280, 1, 'L', .1800, x, y, z)


PILL = Outline(s('L', .165, ((459.6, 296), (461, 291), (466, 288.4), (467.4, 286.4), (478, 286), (479.4, 292), (479, 303), (477, 308.4), (473, 311.6), (468.6, 312.2), (464, 310), (461, 305.4))), False)


def starter_cover(x, y, z):
    d = PILL(x, z)
    return smax(d, np.maximum(y - .1680 + .5 * np.maximum(d + .012, 0), .080 - y), .008)


def case(x, y, z):
    return smax(CASE(x, z), np.abs(y) - .125, .016)


# --- Belly pan: open on top, slotted in front ---
PAN = Outline(s('R', -.135, ((488, 309.8), (494, 310), (502, 316), (507.6, 320.2), (513.8, 320.6), (513.4, 324), (509, 336), (504, 348), (497, 358), (489, 364.4), (480, 367.4), (470, 368.8), (455, 369.2), (438.4, 369.4), (438.4, 363.6), (444, 361.4), (452, 356.8), (470, 356), (480, 353.4), (486, 347), (489.6, 336), (490, 322))), False)
PAN_IN = Outline(s('R', -.05, ((480, 296), (505, 300), (511.6, 318), (511, 324), (506.4, 336), (501.6, 347), (495, 356), (487, 362), (478, 364.6), (455, 366), (430, 366), (430, 340), (470, 330))), False)


def pan(x, y, z):
    ay = np.abs(y)
    w = np.interp(x, [-.06, .02, .10, .16, .20, .225, .25], [.1300, .1330, .1330, .1290, .1180, .1000, .0790]) + .10 * np.clip(z - .36, 0, .1) * (x < .2)
    f = smax(PAN(x, z), (ay - w) * .82, .010)
    f = smax(f, -smax(PAN_IN(x, z), ay - w + .0055, .014), .001)
    # Three slots run down the nose; two pictures place them 40 mm apart.
    slot = np.minimum(np.minimum(np.abs(y + .0425), np.abs(y)), np.abs(y - .0395)) - np.interp(z, [.247, .27, .335], [.0026, .0042, .0048])
    return smax(f, -np.maximum(np.maximum(slot, z - .3430), .10 - x), .0012)


# --- Silencer: a deep oval body, bevelled tail cap and long shield ---
CAN = Outline(s('R', -.245, ((243.4, 278.6), (250, 277.8), (258.6, 278.2), (266, 283), (276, 289.8), (300, 304.8), (324, 322.4), (338, 334), (343.4, 343), (344, 349), (341, 356.6), (335.6, 362.6), (330, 363.8), (321, 363), (313, 358), (290, 339.4), (262, 316.6), (245.6, 308.4), (239, 302), (235.6, 296), (235.4, 289), (239, 282.6))), False)


def can_mid(t):
    """The silencer leans in towards the wheel at its front end."""
    return np.interp(t, [-.02, .08, .18, .29, .37, .43], [-.2410, -.2430, -.2430, -.2380, -.2305, -.2275])


def can(x, y, z):
    t = (x - CAN_A[0]) * CAN_D[0] + (z - CAN_A[1]) * CAN_D[1]
    v = -(x - CAN_A[0]) * CAN_D[1] + (z - CAN_A[1]) * CAN_D[0]
    mid = can_mid(t)
    half = np.interp(t, [-.08, -.04, 0, .05, .30, .38, .43], [.0400, .0450, .0490, .0520, .0510, .0480, .036])
    side = np.abs(y - mid) - half * np.maximum(1 - np.clip(np.abs(v) / .0700, 0, .995) ** 2.15, 0) ** (1 / 2.15)
    f = smax(CAN(x, z), side * .72, .010)
    seam = t - .0560
    f = f + .0012 * np.exp(-(seam / .0016) ** 2)
    # The outlet is bored into the slanting end.
    r = np.hypot(v - .004, y + .2420)
    return smax(f, -np.maximum(r - .0215, t + .0300), .003)


def can_mat(x, y, z):
    return np.zeros(np.shape(x), int)


HEAT = Trace(((257.6, 299), (258.6, 294), (263, 289.6), (270, 287.4), (274.6, 288), (282, 293.8), (300, 311), (316, 330), (323.6, 344), (322.6, 351), (317, 356.6), (306, 356.8), (299, 353), (286, 341), (270, 323), (258.4, 309)), False, 'RF')


def heat(x, y, z):
    t = (x - CAN_A[0]) * CAN_D[0] + (z - CAN_A[1]) * CAN_D[1]
    v = -(x - CAN_A[0]) * CAN_D[1] + (z - CAN_A[1]) * CAN_D[0]
    # Three flat facets make the shield.
    out = can_mid(t) - .0535 - y
    face = np.maximum(np.maximum(out, out * .80 + (v - .0230) * .60), out * .80 - (v + .0230) * .60)
    return smax(smax(HEAT(x, y, z), face, .003), np.maximum(-(can(x, y, z) - .0002) - .0060, y - can_mid(t) + .0090), .001)
