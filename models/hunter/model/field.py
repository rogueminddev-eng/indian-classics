"""Signed-distance shapes of the Royal Enfield Hunter 350, built on the marks in marks.py."""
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


# --- Tank: a teardrop with a pressed knee scoop on each side ---
TANK = Outline(s('tb', -.02, [(30, 600), (52, 510), (72, 462), (100, 418), (145, 368), (200, 322), (300, 262), (400, 208), (520, 163), (600, 134), (700, 105), (850, 78), (1000, 68), (1190, 67), (1290, 76), (1400, 101), (1480, 138), (1540, 170)]) +
               s('tb', -.07, [(1600, 235), (1640, 300), (1665, 370), (1680, 450), (1670, 530), (1640, 610), (1590, 680), (1530, 730), (1450, 766), (1350, 779)]) +
               s('tb', -.14, [(1250, 779), (1000, 771), (750, 762), (508, 755), (300, 751), (200, 742), (120, 720), (60, 680), (30, 640)]), False)
TANK_ROWS = [('tb', *r) for r in [
    (30, 600, .040), (96, 430, .030), (96, 500, .060), (96, 600, .078), (96, 690, .072),
    (260, 300, .040), (260, 370, .085), (260, 450, .108), (260, 560, .118), (260, 660, .115), (260, 735, .104),
    (457, 195, .042), (457, 250, .092), (457, 320, .122), (457, 420, .142), (457, 530, .147), (457, 650, .144), (457, 740, .133),
    (752, 100, .050), (752, 150, .106), (752, 210, .137), (752, 300, .158), (752, 395, .165), (752, 520, .165), (752, 650, .160), (752, 750, .147),
    (1014, 75, .048), (1014, 100, .080), (1014, 140, .123), (1014, 200, .148), (1014, 290, .167), (1014, 395, .172), (1014, 520, .170), (1014, 650, .163), (1014, 760, .150),
    (1240, 78, .044), (1240, 110, .078), (1240, 160, .118), (1240, 220, .142), (1240, 300, .158), (1240, 400, .164), (1240, 520, .163), (1240, 650, .156), (1240, 765, .143),
    (1408, 110, .045), (1408, 160, .094), (1408, 210, .121), (1408, 300, .141), (1408, 400, .149), (1408, 520, .149), (1408, 650, .143), (1408, 745, .130),
    (1572, 230, .066), (1572, 320, .100), (1572, 400, .117), (1572, 500, .120), (1572, 600, .115), (1572, 690, .098), (1670, 450, .068), (1655, 550, .072)]]


class TankSection:
    """The tank's cross-section: one closed curve whose size and fullness change slowly along its length, fitted to the measured widths. Returns the distance to its side."""

    def __init__(self, rows):
        from scipy.ndimage import gaussian_filter1d
        from scipy.optimize import least_squares
        P, w = np.array([one(t, -v, X, Y) for t, X, Y, v in rows]), np.array([r[3] for r in rows])
        self.xs, zz = np.linspace(TANK.lo[0] + .004, TANK.hi[0] - .004, 240), np.linspace(TANK.lo[1] - .01, TANK.hi[1] + .01, 1200)
        ends = []
        for x in self.xs:
            d = zz[TANK(np.full_like(zz, x), zz) < 0]
            ends.append((d.min(), d.max()))
        self.zb, self.zt = (gaussian_filter1d(v, 6, mode='nearest') for v in np.array(ends).T)
        start = np.r_[np.zeros(6), .16, 0, 0, 0, .45, 0, 0, 0, 2.2, 0, .15]
        self.q = least_squares(lambda q: self.side(q, P[:, 0], w, P[:, 1]) / .003, start, loss='soft_l1').x
        self.rms = float(np.sqrt(np.mean(self.side(self.q, P[:, 0], w, P[:, 1]) ** 2)))

    def side(self, q, x, ay, z):
        x = np.clip(x, self.xs[0], self.xs[-1])
        t = 2 * (x - self.xs[0]) / (self.xs[-1] - self.xs[0]) - 1
        W, um, p, low = np.polyval(q[:7], t), np.clip(np.polyval(q[7:11], t), .1, .9), np.clip(np.polyval(q[11:15], t), 1.6, 4), np.polyval(q[15:17], t)
        b, a = np.interp(x, self.xs, self.zb), np.interp(x, self.xs, self.zt)
        u = (z - b) / (a - b)
        v = np.maximum((u - um) / (1 - um), 0)
        W = W * (1 - low * np.clip((um - u) / um, 0, 1.3) ** 2)
        m = np.maximum(ay, 1e-4) / np.maximum(W, .01)
        g = (m ** p + v ** p) ** (1 / p)
        k = np.hypot((m / g) ** (p - 1) / W, (v / g) ** (p - 1) / ((a - b) * (1 - um)))
        return (g - 1) / k

    def __call__(self, x, y, z):
        x, y, z = np.broadcast_arrays(x, y, z)
        return self.side(self.q, x, np.abs(y), z)


TANK_SIDE = TankSection(TANK_ROWS)
SCOOP = Outline(s('tb', -.155, [(20, 560), (90, 470), (190, 390), (330, 322), (500, 270), (630, 240), (750, 231), (850, 243), (920, 280), (962, 328), (968, 380), (930, 445), (850, 515), (760, 568), (650, 612), (520, 642), (380, 652), (220, 650), (90, 630)]))
SEAM = s('tb', -.15, [(40, 600), (75, 655), (130, 692), (200, 710), (300, 717), (600, 722), (900, 732), (1150, 744), (1320, 751), (1410, 742), (1500, 708), (1580, 640), (1630, 540), (1648, 450), (1622, 330), (1585, 262), (1530, 192)])
CAP_POINT = [float(v) for v in at('t2', 462, 622, z=.905)]


def seam_distance(x, z):
    d = np.full(np.broadcast(x, z).shape, 9.)
    for a, b in zip(SEAM, SEAM[1:]):
        a, b = np.array(a), np.array(b)
        t = np.clip(((x - a[0]) * (b - a)[0] + (z - a[1]) * (b - a)[1]) / ((b - a) @ (b - a)), 0, 1)
        d = np.minimum(d, np.hypot(x - a[0] - t * (b - a)[0], z - a[1] - t * (b - a)[1]))
    return d


def hollow(x, z):
    """How far the knee scoops are pressed in."""
    d = SCOOP(x, z)
    low = sstep(.80, .74, z)                   # the scoop's lower edge is a crisp crease
    depth = .0125 * (sstep(.004, -.034, d) * (1 - low) + sstep(.003, -.012, d) * low)
    crest = .0026 * np.exp(-((d - .006) / .007) ** 2)
    return (depth - crest * low) * sstep(-.002, -.030, TANK(x, z))      # dies out before the rim


def tank(x, y, z):
    ay = np.abs(y)
    # The outline rounds the ends and the foot; over the crown it stands clear of the section.
    lift = .035 * sstep(TANK.lo[0] + .02, TANK.lo[0] + .11, x) * sstep(TANK.hi[0] - .02, TANK.hi[0] - .10, x)
    f = smax(TANK(x, z - lift * sstep(.77, .84, z)), TANK_SIDE(x, y, z) + hollow(x, z) * sstep(.02, .07, ay), .020)
    # The rolled seam round the edge.
    f = f + .0016 * np.exp(-(seam_distance(x, z) / .0022) ** 2) * (ay > .055)
    # The front curves round the steering head between two ears.
    head = smax(ay - .052, .295 + 6.5 * ay ** 2 - x, .014)
    f = smax(f, -np.maximum(head, z - 2), .006)
    # Tunnel for the frame underneath.
    return smax(f, -smax(smax(ay - .055, z - .775, .02), TANK.lo[0] + .085 - x, .02), .01)


# --- Seat: one long piece, stitched along its edge, with a ribbed rider's part ---
SEAT = Outline(s('s1', -.02, [(612, 248), (640, 215), (700, 204), (800, 201), (950, 205), (1080, 214), (1150, 230), (1210, 267), (1280, 300), (1350, 325), (1405, 340)]) +
               s('s2', -.02, [(100, 311), (200, 317), (300, 316), (400, 308), (470, 299), (512, 298)]) + s('s2', -.05, [(530, 312), (536, 335), (526, 372), (508, 405), (470, 435)]) +
               s('s2', -.13, [(400, 461), (300, 500), (200, 532), (120, 549), (75, 547)]) + s('s1', -.14, [(1400, 632), (1300, 597), (1160, 535), (985, 462), (880, 425), (780, 410), (700, 402)]) + s('s1', -.08, [(640, 385), (612, 360), (596, 310)]), False)
seat_w = curve([-.825, -.80, -.76, -.72, -.67, -.625, -.53, -.467, -.41, -.36, -.30, -.228, -.168, -.155], [.060, .076, .092, .101, .116, .127, .146, .161, .163, .155, .122, .095, .076, .070])
seam_w = curve([-.79, -.76, -.715, -.67, -.525, -.44, -.375, -.295, -.195, -.17], [.036, .062, .082, .093, .127, .139, .130, .090, .054, .036])
_p = [one('s1', -v, X, Y) for v, X, Y in ((.05, 640, 222), (.08, 760, 240), (.10, 900, 250), (.115, 1060, 270), (.128, 1180, 310), (.137, 1300, 375), (.139, 1390, 402))] + [one('s2', -v, X, Y) for v, X, Y in ((.139, 100, 368), (.13, 200, 363), (.10, 330, 350), (.072, 430, 328), (.05, 500, 309))]
seam_z = curve([p[0] for p in _p], [p[1] for p in _p])
RIBS = [float(at('t1', X, 730, z=.765)[0]) for X in (755, 811, 865, 919, 973, 1028, 1082, 1136, 1190)]


def seat(x, y, z):
    ay = np.abs(y)
    sw, sz = seam_w(x), seam_z(x)
    t = np.clip((z - sz) / .060, -1.6, 1)
    w = np.where(t < 0, sw + .003 + (seat_w(x) - sw - .003) * sstep(0, 1, -t), sw + .003 - .9 * np.maximum(z - sz, 0))
    f = smax(SEAT(x, z), (ay - w) * .80, .024)
    # Pressed ribs across the rider's part and the curved step behind them.
    top = z > sz + .002
    for r in RIBS:
        f = f + .0011 * np.exp(-((x - r) / .0017) ** 2) * top * (ay < sw)
    step = one('s1', 0, 1160, 232)[0] + 1.9 * y ** 2
    return f + .0014 * np.exp(-((x - step) / .0020) ** 2) * top * (ay < sw)


# --- Air box: a cast frame round a gloss insert, one each side ---
FRAME_PTS = [(92, 645), (100, 615), (135, 590), (200, 572), (300, 545), (420, 520), (520, 508), (585, 512), (625, 540), (642, 575), (650, 640), (668, 700), (705, 712), (690, 745), (655, 770), (590, 800), (530, 838), (455, 892), (395, 942), (350, 955), (322, 942), (240, 860), (150, 770), (104, 700)]
FRAME = Outline(s('s2', -.16, FRAME_PTS))
INSERT = Outline(s('s2', -.168, [(114, 695), (119, 662), (140, 636), (200, 607), (300, 576), (400, 553), (480, 548), (540, 561), (584, 590), (592, 615), (570, 655), (530, 710), (470, 775), (420, 822), (375, 842), (320, 843), (270, 830), (200, 785), (142, 738)]))
FILTER = Outline(s('s2', -.12, [(585, 512), (620, 497), (700, 498), (738, 505), (748, 540), (744, 690), (728, 706), (690, 712), (660, 690), (620, 640)]), False)
insert_y = curve([-.45, -.38, -.31, -.25, -.18, -.12, -.06], [.146, .157, .169, .1705, .158, .124, .100])


def box_frame(x, y, z, k=1):
    y = k * y
    d, e = FRAME(x, z), INSERT(x, z)
    face = insert_y(x) - .010 - .55 * np.maximum(.60 - z, 0) * 0 - .010 * sstep(-.020, 0, d)
    f = smax(d, np.maximum(y - face, .045 - y), .012)
    pocket = smax(e - .0030, insert_y(x) - .016 - y, .003)
    f = smax(f, -pocket, .005)
    return smin(f, smax(FILTER(x, z), np.maximum(y - .112, .02 - y), .012), .012)


def insert(x, y, z, k=1):
    y = k * y
    e = INSERT(x, z)
    face = insert_y(x) - .0055 * sstep(-.045, 0, e) - .16 * np.maximum(.565 - z, 0)
    return smax(e + .0008, np.maximum(y - face, face - .014 - y), .006)


# --- Silencer: a stubby cone end in a shield ---
can_r = curve([0, .010, .080, .094, .180, .300, .400, .45], [.0270, .0290, .0545, .0555, .0520, .0440, .0290, .0265])
SHIELD = Outline(s('s5', -.29, [(838, 520), (838, 462), (842, 442), (858, 438), (935, 450), (1000, 488), (1060, 530), (1130, 566), (1200, 600), (1290, 650), (1322, 672), (1332, 690), (1318, 706), (1262, 720), (1200, 738), (1140, 728), (1050, 700), (950, 672), (872, 640), (850, 598)]), False)
SCALLOP = Outline(s('s5', -.27, [(1195, 632), (1215, 622), (1300, 668), (1322, 688), (1305, 700), (1235, 692), (1200, 660)]))


def _axis(x, y, z):
    v = [x - CAN_A[0], y - CAN_A[1], z - CAN_A[2]]
    t = v[0] * CAN_DIR[0] + v[1] * CAN_DIR[1] + v[2] * CAN_DIR[2]
    return t, np.sqrt(np.maximum(v[0] ** 2 + v[1] ** 2 + v[2] ** 2 - t ** 2, 0))


def can(x, y, z):
    t, r = _axis(x, y, z)
    f = smax((r - can_r(t)) * .85, np.maximum(-t, t - CAN_L), .004)
    f = smax(f, -np.maximum(r - .0195, t - .060), .003)
    return f + .0012 * np.exp(-((t - .083) / .0014) ** 2)


def shield(x, y, z):
    t, r = _axis(x, y, z)
    d = SHIELD(x, z)
    skin = can_r(t) + .0065 + .0015 * sstep(0, -.010, d)
    f = smax(np.maximum((r - skin) * .85, (skin - .0075 - r)), np.maximum(d, y - CAN_A[1] - t * CAN_DIR[1] - .012), .004)
    return f + .0045 * sstep(.002, -.004, SCALLOP(x, z)) * (y < CAN_A[1] + t * CAN_DIR[1])


# --- Engine: the air-oil cooled 350 ---
RCOVER = Outline(s('s4', -.150, [(236, 790), (240, 735), (252, 692), (285, 655), (335, 622), (420, 600), (510, 597), (610, 610), (700, 632), (800, 672), (905, 735), (965, 785), (995, 835), (1002, 890), (990, 945), (955, 978), (880, 996), (700, 1002), (480, 1004), (345, 1002), (305, 985), (270, 930), (245, 860)]))
SUMP = Outline(s('s4', -.125, [(262, 930), (330, 985), (600, 985), (960, 975), (955, 1010), (905, 1045), (870, 1090), (830, 1142), (790, 1152), (420, 1150), (370, 1140), (330, 1070)]), False)
FLANGE = Outline(s('cv', -.134, [(75, 350), (110, 328), (200, 242), (300, 188), (400, 166), (540, 166), (740, 200), (900, 238), (1110, 312), (1250, 388), (1350, 490), (1400, 590), (1405, 680), (1372, 800), (1290, 895), (1195, 950), (1130, 1040), (1072, 1130), (1020, 1165), (320, 1165), (285, 1120), (280, 1020), (215, 910), (150, 800), (75, 680), (52, 600), (52, 480)]))
PANEL = Outline(s('cv', -.136, [(330, 935), (1060, 935), (1085, 965), (1040, 1090), (1000, 1125), (350, 1125), (320, 1080)]))
LCOVER = Outline(s('z3', .150, [(272, 700), (270, 655), (285, 618), (325, 595), (400, 580), (480, 572), (520, 556), (590, 480), (632, 432), (668, 416), (712, 430), (738, 470), (735, 520), (690, 590), (655, 655), (642, 760), (618, 870), (596, 898), (500, 908), (400, 906), (360, 880), (322, 820), (290, 760)]))
SPROCKET = Outline(s('z3', .140, [(700, 610), (735, 566), (795, 552), (865, 562), (893, 600), (876, 650), (874, 720), (860, 800), (825, 855), (750, 872), (700, 862), (688, 800), (692, 700)]))
CASE = Outline(s('s4', -.09, [(60, 700), (200, 640), (330, 600), (470, 560), (580, 548), (905, 550), (925, 580), (990, 700), (1060, 730), (1056, 790), (1010, 870), (975, 1000), (905, 1060), (830, 1150), (400, 1152), (200, 1140), (110, 1060), (50, 900)]), False)
CLUTCH, CAPR = one('s4', -.176, 450, 830), one('s4', -.178, 728, 771)
ALT = one('z3', .170, 478, 740)


def case(x, y, z):
    ay = np.abs(y)
    f = smax(CASE(x, z), ay - .092, .012)
    f = np.minimum(f, smax(FLANGE(x, z) + .002, np.maximum(-y - .110, y + .06), .003))
    f = np.minimum(f, smax(LCOVER(x, z) - .0045, np.maximum(y - .124, .06 - y), .003))
    f = smin(f, smax(SUMP(x, z), np.maximum(-y - .118, y + .05), .010), .006)
    # Starter motor behind the barrel, lying across.
    r = np.hypot(x - STARTER[0], z - STARTER[1])
    return smin(f, smax(r - .0320, np.maximum(-y - .122, y - .090), .006), .006)


def right_cover(x, y, z):
    """A bolted flange, the dome inside it, the clutch bulge and the lower panel."""
    f = smax(FLANGE(x, z), np.maximum(-y - .1340, y + .105), .003)
    d = RCOVER(x, z) + .0135
    f = smin(f, smax(d, np.maximum(-y - .160 + .30 * np.maximum(d + .030, 0), y + .110), .016), .010)
    f = smin(f, smax(PANEL(x, z), np.maximum(-y - .1385, y + .110), .007), .007)
    r = np.hypot(x - GLASS[0], z - GLASS[1])
    f = smin(f, smax(r - .0225, np.maximum(-y - .1405, y + .11), .002), .003)
    r = np.hypot(x - CLUTCH[0], z - CLUTCH[1])
    f = smin(f, smax(r - .0665, np.maximum(-y - .1800 + 1.0 * r ** 2, y + .135), .012), .010)
    r = np.hypot(x - CAPR[0], z - CAPR[1])
    f = smin(f, smax(r - .0385, np.maximum(-y - .172, y + .135), .006), .008)
    return smin(f, smax(r - .0335, np.maximum(-y - .1775, y + .135), .004), .002)


def left_cover(x, y, z):
    d = LCOVER(x, z)
    f = smax(d, np.maximum(y - .172 + .30 * np.maximum(d + .035, 0) + .25 * np.maximum(z - .475, 0), .120 - y), .022)
    r = np.hypot(x - ALT[0], z - ALT[1])
    f = f + .0014 * np.exp(-((r - .0205) / .0016) ** 2)
    return smax(f, -smax(r - .0085, .1665 - y, .002), .002)


def sprocket_cover(x, y, z):
    d = SPROCKET(x, z)
    return smax(d, np.maximum(y - .150 + .25 * np.maximum(d + .025, 0), .100 - y), .018)


ROCKER = Outline(s('s4', -.05, [(556, 160), (552, 128), (566, 98), (600, 74), (650, 62), (800, 58), (930, 62), (975, 82), (1000, 118), (1008, 160)]) + s('s4', -.05, [(1004, 172), (560, 172)]), False)


def rocker(x, y, z):
    ay = np.abs(y)
    top = one('s4', -.05, 800, 58)[1]
    f = smax(ROCKER(x, z), ay - .082 + .55 * np.maximum(z - top + .030, 0), .018)
    # Two raised bands over the top.
    for X in (703, 762):
        c = one('s4', -.08, X, 100)[0]
        f = smin(f, smax(ROCKER(x, z) - .0025, np.maximum(np.abs(x - c) - .004, ay - .0845 + .55 * np.maximum(z - top + .030, 0)), .003), .004)
    return f
