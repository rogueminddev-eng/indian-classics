"""Signed-distance shapes of the Royal Enfield Himalayan 450, built on the marks in marks.py."""
import numpy as np
from scipy.interpolate import PchipInterpolator, RBFInterpolator
from scipy.ndimage import map_coordinates, spline_filter

from marks import *  # noqa: F401,F403 - the measurements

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


class Width:
    """Half-width over the side view: a thin-plate surface through measured widths."""

    def __init__(self, rows, smoothing=1e-6, G=.004):
        p, w = np.array([one(t, -v, X, Y) for t, X, Y, v in rows]), np.array([r[3] for r in rows])
        lo, hi = p.min(0) - .08, p.max(0) + .08
        self.o, self.G = lo, G
        xs, zs = np.arange(lo[0], hi[0], G), np.arange(lo[1], hi[1], G)
        X, Z = np.meshgrid(xs, zs, indexing='ij')
        v = RBFInterpolator(p, w, kernel='linear', smoothing=smoothing)(np.stack([X.ravel(), Z.ravel()], 1)).reshape(X.shape)
        from scipy.ndimage import gaussian_filter
        self.g = spline_filter(np.clip(gaussian_filter(v, 3.2), .015, .3), 3)

    def __call__(self, x, z):
        x, z = np.broadcast_arrays(x, z)
        return map_coordinates(self.g, np.stack([((x - self.o[0]) / self.G).ravel(), ((z - self.o[1]) / self.G).ravel()]), order=3, prefilter=False, mode='nearest').reshape(x.shape)


def capsule(x, y, z, a, b, r):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    t = np.clip(((x - a[0]) * d[0] + (y - a[1]) * d[1] + (z - a[2]) * d[2]) / (d @ d), 0, 1)
    return np.sqrt((x - a[0] - t * d[0]) ** 2 + (y - a[1] - t * d[1]) ** 2 + (z - a[2] - t * d[2]) ** 2) - r


# --- Tank: a slim spine with a scooped lobe standing out on each side ---
TANK = Outline(s('s2', -.03, [(594, 318), (616, 290), (640, 262), (700, 195), (760, 150), (830, 100), (880, 70), (905, 53)]) + s('s2', -.03, [(925, 47), (1040, 54), (1165, 65), (1180, 85), (1200, 118)]) +
               s('s2', -.12, [(1270, 140), (1340, 178), (1385, 230), (1408, 290), (1400, 335), (1370, 385), (1310, 440), (1220, 478), (1100, 505), (1000, 526), (820, 551), (655, 533), (520, 492), (503, 486), (520, 450), (560, 385)]), False)
TANK_W = Width([('s2', 600, 318, .062), ('s2', 560, 400, .110), ('s2', 512, 480, .128), ('s2', 700, 200, .060), ('s2', 700, 300, .108), ('s2', 700, 400, .140), ('s2', 660, 520, .152),
                ('s2', 830, 105, .056), ('s2', 830, 180, .094), ('s2', 850, 260, .122), ('s2', 850, 350, .158), ('s2', 830, 440, .180), ('s2', 820, 545, .172),
                ('s2', 920, 52, .048), ('s2', 950, 90, .080), ('s2', 960, 200, .140), ('s2', 960, 300, .160), ('s2', 1000, 420, .194), ('s2', 1000, 520, .178),
                ('s2', 1100, 58, .046), ('s2', 1100, 90, .078), ('s2', 1100, 130, .125), ('s2', 1100, 200, .176), ('s2', 1100, 300, .188), ('s2', 1100, 420, .194), ('s2', 1100, 500, .180),
                ('s2', 1180, 70, .044), ('s2', 1190, 112, .085), ('s2', 1200, 160, .135), ('s2', 1250, 250, .185), ('s2', 1250, 350, .188), ('s2', 1250, 450, .170), ('s2', 1380, 240, .140), ('s2', 1390, 330, .160)])
LOBE = Outline(s('s2', -.20, [(868, 268), (872, 215), (900, 160), (960, 118), (1060, 100), (1180, 118), (1290, 155), (1370, 220), (1410, 300), (1380, 380), (1290, 408), (1160, 415), (1060, 402), (980, 368), (915, 312)]))
PANEL_X = one('s2', -.03, 1055, 55)[0]


def tank_half(x, z):
    d = LOBE(x, z)
    return TANK_W(x, z) + .046 * sstep(.010, -.042, d) - .006 * np.exp(-((d - .008) / .010) ** 2)


def tank(x, y, z):
    ay = np.abs(y)
    f = smax(TANK(x, z), (ay - tank_half(x, z)) * .80, .022)
    # The filler panel's joint at the front of the spine.
    joint = np.maximum(np.abs(np.abs(x - PANEL_X - .055) - .050) - .0010, ay - .042)
    joint = np.minimum(joint, np.maximum(np.abs(ay - .042) - .0010, np.abs(x - PANEL_X - .055) - .050))
    f = np.where(z > 1.0, smax(f, -np.maximum(joint, -f - .003), .001), f)
    f = smax(f, -smax(ay - .055, z - .84, .02), .01)
    # The front is hollowed between the lobes, leaving room for the forks to swing.
    return smax(f, -smax(ay - .160, fork_x(z) - .105 - x, .03), .008)


BAND = s('s2', -.18, [(631.3, 352.2), (1157.2, 424.7), (1157.2, 428.9), (853.0, 484.2), (832.2, 488.3), (803.5, 486.8), (592.2, 455.0), (580.2, 448.7), (575.5, 438.3), (579.1, 425.2)])
STRIPE = [(617.7, 367.3), (1090.4, 437.2)]  # the dark line through the band, as marks
SKIRT = Outline(s('s2', -.15, [(512, 494), (655, 540), (820, 560), (1000, 533), (1100, 511), (1220, 484), (1220, 502), (1095, 526), (1000, 548), (830, 576), (655, 556), (530, 512)]), False)


def skirt(x, y, z):
    ay = np.abs(y)
    return smax(SKIRT(x, z), np.abs(ay - tank_half(x, z) + .010) - .006, .004)


# --- Seats ---
SEAT = Outline(s('s1', -.10, [(1112, 262), (1122, 243), (1150, 230), (1200, 223), (1260, 225)]) + s('s2', -.09, [(130, 345), (260, 368), (360, 372), (430, 358), (500, 326), (545, 302), (575, 297), (594, 303)]) +
               s('s2', -.10, [(575, 340), (520, 420), (470, 478), (400, 520), (300, 553), (250, 560), (195, 548), (100, 508)]) + s('s1', -.12, [(1330, 440), (1240, 400), (1165, 345), (1125, 300)]))
seat_w = curve([-.62, -.56, -.45, -.33, -.22, -.12, -.04, .02], [.105, .128, .150, .155, .140, .110, .086, .070])


def seat(x, y, z):
    ay = np.abs(y)
    top = curve([-.62, -.45, -.30, -.18, -.10, .02], [.85, .865, .835, .80, .80, .86])(x)
    w = seat_w(x) * (1 - .55 * np.clip((z - top + .10) / .16, 0, 1) ** 3)
    dish = .008 * np.exp(-(y / .06) ** 2) * np.exp(-((x + .30) / .16) ** 2)
    return smax(SEAT(x, z + dish), (ay - w) * .93, .050)


PILLION = Outline(s('s1', -.09, [(640, 170), (640, 145), (655, 122), (700, 110), (800, 104), (950, 105), (1100, 118), (1180, 131), (1217, 155), (1235, 190), (1232, 213), (1195, 225), (1110, 245), (950, 226), (720, 203), (655, 190)]))
pill_w = curve([-.92, -.86, -.78, -.68, -.60, -.55], [.085, .112, .130, .134, .118, .080])


def pillion(x, y, z):
    return smax(PILLION(x, z + .005 * np.exp(-(y / .05) ** 2)), (np.abs(y) - pill_w(x)) * .95, .040)


# --- Tail: a gloss cowl over a matt stalk that carries lamps and plate ---
COWL = Outline(s('s1', -.13, [(368, 246), (380, 234), (400, 232), (470, 238), (600, 205), (640, 215), (700, 240), (900, 258), (1000, 285), (1052, 310), (1068, 330), (1168, 402), (1165, 409), (1030, 402), (950, 382), (860, 343), (700, 316), (560, 291), (410, 278), (383, 262)]), False)
cowl_w = curve([-1.06, -1.0, -.90, -.78, -.62, -.50], [.130, .146, .150, .146, .131, .112])
STALK = Outline(s('s1', -.04, [(410, 278), (330, 318), (245, 366), (165, 418), (130, 470), (100, 545), (78, 600), (80, 655), (92, 655), (128, 568), (200, 494), (245, 432), (320, 402), (430, 380), (615, 355), (705, 318), (560, 285)]), False)
stalk_w = curve([-1.14, -1.09, -1.05, -1.0, -.93, -.80], [.022, .036, .060, .092, .100, .095])


def cowl(x, y, z):
    ay = np.abs(y)
    w = cowl_w(x)
    f = smax(COWL(x, z), ay - w, .010)
    # The deck dips between two side fins.
    deck = one('s1', 0, 470, 268)[1] - .0165 * (x + 1.0)
    fin = smax(ay - w + .030, -(z - deck), .012)
    return smax(f, -fin, .006)


def stalk(x, y, z):
    return smax(STALK(x, z), np.abs(y) - stalk_w(x), .014)


# --- Silencer: a satin canister behind a bright shield ---
CAN = Outline(s('s5', -.235, [(597, 355), (607, 212), (616, 204), (735, 196), (800, 222), (1000, 330), (1100, 520), (1000, 560), (921, 530), (890, 533), (645, 402), (605, 372)]), False)
SHIELD = Outline(s('s5', -.243, [(775, 262), (782, 238), (802, 220), (870, 234), (960, 290), (1040, 352), (1062, 380), (1085, 420), (1120, 440), (1160, 462), (1171, 490), (1170, 525), (1150, 552), (1112, 567), (1050, 545), (1000, 520), (940, 482), (820, 422), (795, 385), (780, 330)]))
def can(x, y, z):
    f = smax(CAN(x, z), np.abs(y - CAN_Y) - CAN_H, .030)
    # Oval outlet in the end face.
    u = (x - TAIL[0]) * CAN_DIR[0] + (z - TAIL[1]) * CAN_DIR[1]
    v = -(x - TAIL[0]) * CAN_DIR[1] + (z - TAIL[1]) * CAN_DIR[0]
    slot = np.sqrt((y - CAN_Y) ** 2 + np.maximum(np.abs(v + .012) - .015, 0) ** 2) - .0105
    f = smax(f, -np.maximum(slot, -u - .050), .004)
    seam = np.abs((x - one('s5', -.235, 690, 300)[0]) * CAN_DIR[0] + (z - one('s5', -.235, 690, 300)[1]) * CAN_DIR[1]) - .0008
    return smax(f, -np.maximum(seam, -f - .0012), .0006)


def shield(x, y, z):
    d = SHIELD(x, z)
    bulge = .006 * sstep(0, -.030, d)
    return smax(d, np.abs(y - CAN_Y - .002) - CAN_H - .001 - bulge, .030)


# --- Engine ---
RCOVER = Outline(s('s4', -.140, [(432, 612), (470, 588), (570, 564), (640, 574), (722, 608), (830, 668), (932, 740), (945, 830), (928, 900), (888, 990), (858, 1045), (800, 1100), (740, 1125), (585, 1142), (440, 1105), (400, 1060), (345, 1000), (292, 925), (285, 890), (315, 790), (335, 745), (385, 680)]))
LCOVER = Outline(s('s4', .13, [(330, 760), (420, 620), (570, 575), (740, 610), (900, 700), (980, 800), (960, 950), (860, 1060), (740, 1120), (560, 1130), (400, 1060), (320, 930)]))
CASE = Outline(s('s4', -.09, [(300, 760), (400, 610), (520, 560), (720, 590), (810, 640), (1070, 740), (1090, 860), (1075, 1000), (1010, 1100), (840, 1150), (560, 1160), (400, 1110), (310, 960)]))
PUMP = Outline(s('s4', -.135, [(897, 990), (905, 945), (950, 910), (955, 830), (985, 795), (1040, 798), (1062, 850), (1090, 905), (1088, 975), (1060, 1030), (1010, 1068), (950, 1060), (905, 1035)]))
SLOTS = [s('s4', -.142, p) for p in ([(460, 990), (800, 990)], [(470, 1027), (785, 1027)], [(478, 1062), (752, 1062)])]
_g = np.array(one('s4', -.08, 1130, 550)) - np.array(one('s4', -.08, 820, 430))
CYL_X = _g / np.linalg.norm(_g)                             # along the gasket faces
CYL_UP = np.array([-CYL_X[1], CYL_X[0]])
BARREL = Outline(s('s4', -.085, [(820, 430), (1130, 550), (1072, 742), (800, 640)]), False)
HEAD = Outline(s('s4', -.10, [(822, 428), (862, 230), (880, 190), (960, 150), (1160, 160), (1215, 210), (1232, 290), (1200, 410), (1132, 548)]), False)


def case(x, y, z):
    ay = np.abs(y)
    f = smax(CASE(x, z), ay - .096, .016)
    for c, side in ((RCOVER, -1), (LCOVER, 1)):
        f = np.minimum(f, smax(c(x, z) - .003, np.maximum(side * y - .122, .06 - side * y), .003))
    return smin(f, smax(PUMP(x, z), np.maximum(-y - .137, y + .07), .006), .006)


def right_cover(x, y, z):
    d = RCOVER(x, z)
    f = smax(d, np.maximum(-y - .147 + .10 * np.maximum(d + .030, 0), y + .114), .010)
    r = np.hypot(x - CLUTCH[0], z - CLUTCH[1])
    f = smin(f, smax(r - .0585, np.maximum(-y - .178, y + .125), .010), .016)
    r = np.hypot(x - CAPR[0], z - CAPR[1])
    f = smin(f, smax(r - .0370, np.maximum(-y - .186, y + .125), .009), .012)
    for a, b in SLOTS:
        f = smax(f, -(np.sqrt(np.maximum(np.maximum(a[0] - x, x - b[0]), 0) ** 2 + (z - a[1]) ** 2 + (y + .148) ** 2) - .0036), .002)
    return f


def left_cover(x, y, z):
    d = LCOVER(x, z)
    f = smax(d, np.maximum(y - .136, .114 - y), .012)
    c = one('s4', .15, 690, 850)
    r = np.hypot(x - c[0], z - c[1])
    f = smin(f, smax(r - .074, np.maximum(y - .166 + 1.2 * r ** 2, .12 - y), .014), .014)
    return smin(f, smax(np.hypot(x - c[0] + .125, z - c[1] - .002) - .040, np.maximum(y - .148, .11 - y), .010), .010)


def _uv(x, z, o):
    return (x - o[0]) * CYL_X[0] + (z - o[1]) * CYL_X[1], (x - o[0]) * CYL_UP[0] + (z - o[1]) * CYL_UP[1]


_o = one('s4', -.10, 975, 490)


def barrel(x, y, z):
    u, v = _uv(x, z, _o)
    f = smax(BARREL(x, z), np.abs(y) - .078, .014)
    # A stepped water jacket with a small ladder of cooling ribs let into its side.
    out = smax(smax(np.abs(u + .004) - .050, np.abs(v + .055) - .040, .010), np.abs(y) - .087, .006)
    f = smin(f, out, .006)
    ribs = np.abs((u / .0105 + .5) % 1 - .5) * .0105 - .0016
    pit = smax(smax(np.abs(u + .002) - .026, np.abs(v + .058) - .0085, .002), .081 - np.abs(y), .002)
    f = smax(f, -np.maximum(pit, -ribs), .001)
    lip = smax(smax(np.abs(u) - .076, np.abs(v) - .0045, .003), np.abs(y) - .0895, .003)
    low = smax(smax(np.abs(u + .002) - .068, np.abs(v + .105) - .0045, .003), np.abs(y) - .0895, .003)
    return np.minimum(f, np.minimum(lip, low))


def head(x, y, z):
    u, v = _uv(x, z, _o)
    ay = np.abs(y)
    f = smax(HEAD(x, z), ay - .088, .018)
    # Two raised plug wells and cam covers on each side, with short cooling ribs between.
    for c in (-.028, .040):
        f = smin(f, smax(capsule(x, ay * 0, z, (_o[0] + CYL_X[0] * c, 0, _o[1] + CYL_X[1] * c) + 0 * np.zeros(3), (_o[0] + CYL_X[0] * c + CYL_UP[0] * .125, 0, _o[1] + CYL_X[1] * c + CYL_UP[1] * .125), .021), ay - .101, .010), .010)
    ribs = np.abs((v / .017 + .5) % 1 - .5) * .017 - .0018
    f = smin(f, np.maximum(smax(smax(np.abs(u - .005) - .066, np.abs(v - .080) - .045, .004), ay - .094, .003), ribs), .002)
    return f


# --- Smaller plastic parts ---
BEAK = Outline(s('s3', 0, [(800, 1055), (870, 1050), (960, 1053), (1050, 1060), (1150, 1085), (1230, 1118), (1300, 1145), (1420, 1170), (1436, 1180), (1448, 1200), (1300, 1189), (1230, 1184), (1190, 1172), (1120, 1151), (1010, 1135), (880, 1166), (800, 1190), (770, 1120)]), False)
beak_w = curve([.54, .60, .66, .74, .82, .88, .935], [.075, .098, .108, .098, .082, .074, .060])
beak_top = curve([p[0] for p in s('s3', 0, [(800, 1055), (870, 1050), (960, 1053), (1050, 1060), (1150, 1085), (1230, 1118), (1300, 1145), (1420, 1170), (1448, 1192)])],
                 [p[1] for p in s('s3', 0, [(800, 1055), (870, 1050), (960, 1053), (1050, 1060), (1150, 1085), (1230, 1118), (1300, 1145), (1420, 1170), (1448, 1192)])])
beak_low = curve([p[0] for p in s('s3', -.08, [(800, 1190), (880, 1166), (1010, 1136), (1120, 1152), (1230, 1184), (1300, 1190), (1448, 1201)])],
                 [p[1] for p in s('s3', -.08, [(800, 1190), (880, 1166), (1010, 1136), (1120, 1152), (1230, 1184), (1300, 1190), (1448, 1201)])])
BEAK_GOLD = s('s3', -.085, [(882, 1152), (905, 1101), (1010, 1093), (1090, 1105), (1170, 1125), (1110, 1141), (1010, 1132), (950, 1140)])


def beak_mid(x, y):
    ay = np.abs(y)
    w, t, lo = beak_w(x), beak_top(x), beak_low(x)
    q = np.clip((ay - .040) / np.maximum(w - .040, .01), 0, 1.3)
    return t - .005 - (t - lo - .006) * q ** 1.5


def beak(x, y, z):
    """A thin folded blade: flat crown, then sides that drop to the traced lower edge."""
    ay = np.abs(y)
    f = smax(np.abs(z - beak_mid(x, y)) * .62 - .0021, ay - beak_w(x), .002)
    return smax(f, np.maximum(x - one('s3', 0, 1448, 1200)[0] + .35 * np.maximum(ay - .03, 0), one('s3', 0, 790, 1100)[0] - x), .002)


SIDE = Outline(s('s2', -.125, [(250, 612), (262, 590), (300, 568), (360, 553), (480, 568), (640, 608), (645, 620), (610, 650), (580, 667), (520, 680), (470, 692), (400, 692), (350, 668), (300, 640)]), False)
SIDE_GOLD = s('s2', -.128, [(328, 612), (375, 583), (480, 588), (622, 617), (590, 634), (430, 650), (395, 649)])


def side_panel(x, y, z, k=1):
    d = SIDE(x, z)
    return smax(d, np.abs(k * y - .095) - .030 - .008 * sstep(0, -.02, d), .008)


GUARD = Outline(s('s6', -.14, [(592, 250), (600, 215), (632, 166), (650, 172), (676, 215), (735, 330), (800, 470), (858, 590), (896, 698), (850, 688), (778, 645), (748, 612), (722, 580), (660, 435), (586, 290)]), False)
LUG = Outline(s('s6', -.115, [(700, 592), (722, 582), (780, 640), (850, 690), (896, 700), (908, 738), (862, 772), (842, 784), (805, 770), (750, 700)]))


def fork_guard(x, y, z, k=1):
    d = GUARD(x, z)
    c = np.abs(x - fork_x(z) - .012)
    face = .148 - 6.0 * np.clip(c - .012, 0, .1) ** 2
    return smax(d, np.maximum(k * y - face, face - .010 - k * y), .004)


def axle_lug(x, y, z, k=1):
    d = LUG(x, z)
    f = smax(d, np.abs(k * y - .104) - .024, .008)
    return smin(f, smax(np.hypot(x - AXLE_X, z - RF) - .024, np.abs(k * y - .110) - .018, .004), .006)


HUG = Outline(s('s1', -.05, [(990, 625), (992, 612), (1005, 606), (1050, 628), (1110, 655), (1170, 692), (1230, 750), (1290, 822), (1310, 850), (1312, 890), (1240, 896), (1165, 896), (1120, 840), (1060, 758), (1020, 690)]))


def hugger(x, y, z):
    ay = np.abs(y)
    r = np.hypot(x + AXLE_X, z - RR)
    f = smax(HUG(x, z), ay - .079, .020)
    return smax(f, -smax(r - .346, ay - .074, .02), .004)
