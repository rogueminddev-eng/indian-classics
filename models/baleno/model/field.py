"""Signed-distance description of the Maruti Suzuki Baleno (2026 face-lift).

Units are metres. +x points forward, +y to the car's left, +z up and the
ground is z = 0. The middle of the wheelbase sits at x = 0. Every function
accepts broadcastable NumPy arrays, so the same field drives marching cubes,
surface anchors for trim placement and the ground shadow.

Published figures: 3.990 m long, 1.745 m wide, 1.530 m tall with its aerial, 2.520 m wheelbase on
195/55 R16 tyres. The skin (skin.npz) was carved from the outlines of the maker's 72-frame turntable
pictures; lamps, doors, glass and trim were traced on those pictures, in pixels, and are carried on to
the skin through the solved camera.
"""
from pathlib import Path

import numpy as np
from numba import njit
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import spline_filter, map_coordinates

WHEELBASE = 2.520
AXLE_X = WHEELBASE / 2
AXLES = (AXLE_X, -AXLE_X)
AXLE_Z = (.309, .309)            # loaded radii, front and rear
TRACK_Y = (.757, .760)
WHEELHOUSE = (.455, .590)        # inner walls, front and rear: the front ones leave room to steer
SHELL = 0.02
GAP = 0.0030
EDGE = 0.0035
HALF_W = 0.8725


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


# --- The maker's turntable: one fixed camera, the car turning five degrees a frame on a table tilted a little along the car. ---
_F, _D, _H, _P, _X0, _T = [3164.989335, 9.813459, 1.004883, 0.016478, -0.042168, 0.011228]
_c, _s, _ct, _st = np.cos(_P), np.sin(_P), np.cos(_T), np.sin(_T)


def shot(frame, x, y, z):
    """Where a point shows in a frame, and the metres one pixel covers there. Either side counts as the one in view."""
    a = np.radians(5 * frame)
    y = np.abs(y) if frame < 36 else -np.abs(y)
    x = x - _X0
    x, z = x * _ct - z * _st, x * _st + z * _ct
    d, h = _D - x * np.cos(a) - y * np.sin(a), z - _H
    k = np.maximum(d * _c - h * _s, .5) / _F
    return 960 + (y * np.cos(a) - x * np.sin(a)) / k, 540 - (h * _c + d * _s) / k, k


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


def lift(frame, pixels, depth=0., fn=None):
    """Points of a frame carried back on to the skin, `depth` below it, given on the left side."""
    p = np.array(pixels, float)
    fn = fn or skin
    a = np.radians(5 * frame)
    r, up = (p[:, 0] - 960) / _F, (540 - p[:, 1]) / _F
    dt, dh = _c + up * _s, up * _c - _s           # per metre of depth: towards the car, and up
    t = np.full(len(p), _D - 2.9)
    for _ in range(400):
        w, q, z = _D - dt * t, r * t, _H + dh * t
        x, y = w * np.cos(a) - q * np.sin(a), w * np.sin(a) + q * np.cos(a)
        x, z = x * _ct + z * _st + _X0, z * _ct - x * _st
        t = t + np.clip((fn(x, y, z) + depth) * .6, -.02, .03)
    return np.stack([x, np.abs(y), z], 1)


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


def side_px(pts, frame=18):
    """A side outline in (x, z) from pixels of the side-on frame."""
    q = lift(frame, pts)
    return [(float(a), float(b)) for a, b in q[:, [0, 2]]]


def yz_px(pts, frame):
    """A front or rear outline in (y, z); points on the middle line are pushed across it."""
    q = lift(frame, pts)
    return [(-.05 if abs(u - 960) < 3 else float(a), float(b)) for (u, _), (a, b) in zip(pts, q[:, [1, 2]])]


def _circle(pts):
    p = np.array(side_px(pts))
    s = np.linalg.lstsq(np.c_[2 * p, np.ones(len(p))], (p ** 2).sum(1), rcond=None)[0]
    return float(s[0]), float(np.sqrt(s[2] + s[0] ** 2 + s[1] ** 2)), float(s[1])


# Wheel arches: centre x, radius, centre z, from points round their lips.
ARCHES = (_circle([(388, 655), (412, 622), (452, 595), (503, 586), (555, 597), (595, 627), (620, 668)]),
          _circle([(1272, 665), (1300, 624), (1345, 597), (1395, 590), (1445, 601), (1480, 632), (1500, 665)]))
floor_z = curve([2.1, 1.98, 1.85, 1.70, 1.0, .8, -.8, -1.0, -1.70, -1.80, -1.95], [.250, .240, .225, .212, .225, .225, .230, .240, .290, .300, .32])
ledge = curve([-1.0, -.46, .73, 1.0], [.462, .448, .372, .360])


def lower_outer(x, y, z):
    """The complete skin, without lamp, grille or plate recesses."""
    ay = np.abs(y)
    f = skin(x, y, z)
    # The turntable's outlines cannot see hollows: the doors draw in above a blade that runs along their foot.
    u = z - ledge(x)
    f = f + .011 * sstep(.95, .66, x) * sstep(-.92, -.50, x) * sstep(.0, .085, u) * sstep(.33, .11, u) * sstep(.55, .70, ay)
    f = smax(f, floor_z(x) - z, .03)
    for (ax, ar, az), wall in zip(ARCHES, WHEELHOUSE):
        arch = ar - np.sqrt((x - ax) ** 2 + (z - az) ** 2)
        arch = smin(arch, ay - wall, .02)
        f = smax(f, arch, .010)
    return f


def wheelhouse(x, y, z):
    c = -np.inf
    for (ax, ar, az), wall in zip(ARCHES, WHEELHOUSE):
        arch = ar - np.sqrt((x - ax) ** 2 + (z - az) ** 2)
        c = np.maximum(c, smin(arch, np.abs(y) - wall, .02))
    return c


def to_skin(x, y, z, e=.002):
    """The nearest point on the skin, so that an outline cuts square through it instead of along the camera's line of sight."""
    f = lower_outer(x, y, z)
    g = [(lower_outer(x + a, y + b, z + c) - f) / e for a, b, c in ((e, 0, 0), (0, e, 0), (0, 0, e))]
    k = np.clip(f, -.05, .05) / np.maximum(g[0] ** 2 + g[1] ** 2 + g[2] ** 2, .25)
    return x - g[0] * k, y - g[1] * k, z - g[2] * k


# --- Front, traced on frames 0 (nose on) and 7 (three-quarter). ---
LAMP = [(650, 630), (661.5, 613), (679, 586), (700, 579.5), (725, 569), (743, 560), (790, 543), (830, 531), (866, 523.5), (873, 528), (868, 542), (840, 570), (823, 590), (810, 604), (770, 612), (710, 621.5), (667, 628.5)]
BLADE = [(735, 571.5), (800, 556), (838, 547), (864, 537.5), (861, 545), (832, 568), (800, 559.5), (738, 573.5)]      # bright blade over the projector
CELLS = [[(674, 621), (683, 604), (697, 604), (695, 618)], [(718, 613), (728, 593), (741, 598), (741, 609.5)], [(771, 601), (779, 588), (796, 591), (794, 598)]]    # the three-point daytime lamp
PROJECTOR = (775, 573)
FLASHER = (711, 601)
GRILLE = [(960, 579), (1050, 578), (1130, 573.5), (1180, 568), (1212, 563), (1206, 571), (1183, 580), (1172, 592), (1158, 630), (1145, 653), (1130, 680), (960, 680)]
BAND = [(960, 680), (1205, 680), (1230, 695), (1252, 712), (1271, 741), (1262, 747), (1230, 751), (1201, 751.5), (1168, 731), (1111, 731.5), (1098, 748), (1084, 757), (1050, 761), (960, 763)]
INTAKE = [(960, 684), (1050, 684), (1072, 708), (1118, 709.5), (1108, 727), (1097, 744), (1086, 753), (1050, 757.5), (960, 758)]
FOG = [(1203, 716), (1240, 715), (1249, 722), (1246, 737), (1236, 743), (1207, 742), (1202, 734)]
FOG_AT = (1223, 730)


def headlamp_sd(x, y, z):
    if np.max(x) < 1.0:
        return np.maximum(1.05 - x, np.zeros(np.broadcast(x, y, z).shape))
    f = np.maximum(shot_sd(7, *to_skin(x, y, z), LAMP, 2.0), .40 - np.abs(y))
    return np.maximum(f, .010 - sd_poly(x, y, _BONNET))        # clear of the bonnet's edge


def blade_sd(x, y, z):
    return np.maximum(shot_sd(7, x, y, z, BLADE, .6), headlamp_sd(x, y, z) + .006)


def drl_sd(x, y, z):
    f = shot_sd(7, x, y, z, CELLS[0], 1.2)
    for c in CELLS[1:]:
        f = np.minimum(f, shot_sd(7, x, y, z, c, 1.2))
    return f


def poly_yz(pts, r=.006):
    q = outline(pts, r)
    return lambda y, z: rounded(np.abs(y), z, *q)


SCOOP = [(1153, 767.5), (1196, 754), (1262, 751), (1275, 742), (1266, 756), (1244, 767), (1203, 771)]                  # hollow in the bumper under each fog lamp
GRILLE_YZ, BAND_YZ, INTAKE_YZ, FOG_YZ, SCOOP_YZ = (yz_px(p, 0) for p in (GRILLE, BAND, INTAKE, FOG, SCOOP))
grille_sd, band_sd, intake_sd, fog_sd = poly_yz(GRILLE_YZ, .004), poly_yz(BAND_YZ, .006), poly_yz(INTAKE_YZ, .008), poly_yz(FOG_YZ, .008)
scoop_sd = poly_yz(SCOOP_YZ, .003)

# --- Rear, traced on frames 29 (three-quarter) and 36 (straight on). ---
TAIL = [(1040, 479.5), (1060, 469), (1127, 464), (1165, 466.5), (1185.5, 493.5), (1199, 521), (1203, 538), (1141, 543.5), (1092, 545), (1078.5, 540), (1058, 516)]
TAIL_GATE = [(1200, 514.5), (1265, 518), (1258, 527), (1247, 534.5), (1230, 537.5), (1204.5, 538)]
TAIL_CLEAR = [(1101, 496), (1113, 489), (1177, 491.7), (1191, 512), (1113, 512.4), (1105, 507)]
POCKET = [(960, 616), (1066, 616), (1080, 621), (1101, 640), (1124, 675), (1123, 683), (1106, 695.5), (1087, 698), (960, 699)]
REFLECTOR = [(1181, 622), (1242, 620.7), (1239, 631.5), (1181, 632)]
POD = [(1158, 619.8), (1246, 619.8), (1243, 634), (1171, 637), (1163, 630)]
_G = lift(36, [(1137, 334), (1150, 339), (1167, 371), (1180, 400), (1187, 433), (1193, 463), (1179, 471), (1172, 492), (1166, 513), (1155, 540), (1147, 560), (1138, 571), (1125, 575.5)])
_g = _G[:, 1:][np.argsort(_G[:, 2])]
gate_y = curve(np.r_[.55, _g[:, 1], 1.7], np.r_[_g[0, 0] - .05, _g[:, 0], _g[-1, 0]])
GATE_LOW = float(lift(36, [(1000, 580.5)])[0, 2])
BACK_LOW = float(lift(36, [(1000, 462)])[0, 2])
SHELF = [(960, 467.5), (1100, 467.5), (1150, 467), (1178, 470), (1168, 475), (1140, 480), (1080, 483), (960, 485)]       # hollow under the tailgate's lip
POCKET_YZ, REFLECTOR_YZ, POD_YZ, SHELF_YZ = (yz_px(p, 36) for p in (POCKET, REFLECTOR, POD, SHELF))
pocket_sd, reflector_sd, pod_sd = poly_yz(POCKET_YZ, .012), poly_yz(REFLECTOR_YZ, .003), poly_yz(POD_YZ, .005)
shelf_sd = poly_yz(SHELF_YZ, .003)
SHELF_TOP = max(p[1] for p in SHELF_YZ)


def tail_sd(x, y, z):
    if np.min(x) > -1.2:
        return np.maximum(x + 1.25, np.zeros(np.broadcast(x, y, z).shape))
    q = to_skin(x, y, z)
    return np.maximum(np.minimum(shot_sd(29, *q, TAIL, 1.5), shot_sd(29, *q, TAIL_GATE, 1.2)), .26 - np.abs(y))


# --- Sides, traced on frame 18 (side on). ---
DLO_PX = arc([(612, 473), (700, 414), (788, 361), (845, 361), (900, 355.5), (1020, 352), (1065, 352.5), (1160, 358), (1262, 371), (1328, 386), (1356, 398), (1386, 420), (1406, 447)], 16) + [ (1398, 453), (1374, 457), (1214, 465), (1020, 477.5), (748, 486), (676, 485), (656, 480), (645, 474)]
BELT = ([(734, 484), (748, 487), (1020, 478.2), (1214, 465.7), (1374, 458), (1405, 450), (1406, 443), (1386, 415), (1341, 387.5)],
        [(734, 481), (748, 481.2), (1020, 473.3), (1214, 460), (1351, 454.5), (1379, 450), (1384, 438), (1373, 418), (1340, 389.5)])      # lower and upper edge of the bright strip
FRONT_WINDOW = outline(side_px([(739, 478)] + arc([(736, 424), (790, 384), (835, 365.5), (880, 358.5), (1018, 355)], 25) + [(987, 472.5)]), .010)
REAR_WINDOW = outline(side_px([(1067, 469.5), (1074, 356), (1160, 361.5), (1254, 373.5), (1286, 421), (1287, 456)]), .010)
QUARTER_WINDOW = outline(side_px(arc([(1304, 384), (1335, 393), (1368, 420), (1378, 438), (1374, 448), (1351, 452.5)], 9)), .002)
DLO = outline(side_px(DLO_PX), .004)
_B = side_px([(1013, 731), (1013, 698), (1017.7, 644), (1023, 541), (1031, 481), (1041, 404), (1048.5, 343)])
FRONT_DOOR = outline(_B + side_px(arc([(983, 341.5), (868, 347), (800, 380), (738, 418), (681, 449), (667, 484), (654, 517), (648.5, 557), (648.6, 620), (654, 671), (664, 712), (680, 726), (700, 730)], 22)), .008)
REAR_DOOR = outline(_B[::-1] + side_px(arc([(1191, 731), (1228, 720), (1251, 692), (1271, 652), (1300, 614.5), (1334, 583), (1357, 554.5), (1370, 503), (1368.5, 482), (1346, 463), (1323, 420), (1294, 380), (1277, 366), (1214, 357), (1100, 348.6)], 22)), .008)
FUEL = outline(side_px([(1417, 503), (1491, 503), (1491, 559), (1417, 559)]), .028)
GARNISH = [(536, 495), (553, 482), (621, 480), (610, 488)]
_HF, _HR = lift(18, [(968, 527), (1289, 508)])
HANDLES = ((float(_HF[0]), float(_HF[2])), (float(_HR[0]), float(_HR[2])))
SIDE_ONLY = .40
_b = np.array(side_px([(748, 484), (1020, 475.7), (1214, 462.7), (1351, 456)]))
belt_z = curve(_b[:, 0], _b[:, 1])


def _corner(q):
    """Marks near a pillar can miss the skin by a pixel and land on the far side; report instead of guessing."""
    assert np.all(np.isfinite(q)), q
    return q


# Windscreen: its side edge and header, on frame 5.
_E = _corner(lift(5, [(1035, 470), (1044, 440), (1053, 410), (1062, 381), (1069, 360)]))
_e = _E[np.argsort(_E[:, 2])]
_fit = np.polyfit(_e[:, 2], _e[:, 1], 1)
_R = _corner(lift(5, [(900, 354), (960, 353.5), (1020, 355), (1060, 357)]))
_rf = np.polyfit(_R[:, 1] ** 2, _R[:, 0], 1)


def pillar_y(z):
    """The windscreen's edge against the A-pillar."""
    return _fit[0] * z + _fit[1]


def cowl_x(y):
    return 1.215 - .42 * y * y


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
    f = np.maximum((np.abs(y) - pillar_y(z)) * .92, np.maximum((x - cowl_x(y)) * .75, (roof_front(y) - x) * .95))
    return np.maximum(f, .90 - z)


def screen_cut(x, y, z):
    f = smax((np.abs(y) - pillar_y(z) + .030) * .92, np.maximum(x - (1.085 - .42 * y * y), roof_front(y) + .050 - x), .03)
    return np.maximum(f, .90 - z)


def backlight_edge(x, y, z):
    f = np.maximum(np.abs(y) - gate_y(z) + .006, BACK_LOW + .02 * y * y - z)
    return np.maximum(f, np.maximum(z - 1.392, x + 1.30))


def backlight_cut(x, y, z):
    f = smax(np.abs(y) - gate_y(z) + .060, np.maximum(BACK_LOW + .035 + .04 * y * y - z, z - 1.372), .05)
    return np.maximum(f, x + 1.30)


def windows(x, y, z):
    w = np.minimum(side_cut(x, y, z, FRONT_WINDOW), side_cut(x, y, z, REAR_WINDOW))
    w = np.minimum(w, side_cut(x, y, z, QUARTER_WINDOW))
    return np.minimum(w, np.minimum(screen_cut(x, y, z), backlight_cut(x, y, z)))


def side_windows(x, y, z):
    w = np.minimum(side_cut(x, y, z, FRONT_WINDOW), side_cut(x, y, z, REAR_WINDOW))
    return np.minimum(w, side_cut(x, y, z, QUARTER_WINDOW))


def outer(x, y, z):
    """The skin without recesses, for placing lenses that sit flush."""
    return lower_outer(x, y, z)


def recess(f, region, depth, k=.004):
    return smax(f, -np.maximum(region, -(f + depth)), k)


def roof_line(x, ay):
    """Where the black pillar gives way to the painted roof."""
    return 1.395 + .35 * np.clip(.52 - ay, -.1, .05)


def under_lip(x, y, z):
    """The hollow side of the roof spoiler: skin that faces down or back beneath its edge."""
    return lower_outer(x, y, z - .006) > lower_outer(x, y, z) + .001


gutter_y = curve([.45, .30, .0, -.5, -1.0, -1.30], [.500, .512, .520, .515, .500, .488])


def garnish_sd(x, y, z):
    return np.maximum(shot_sd(18, x, y, z, GARNISH, .8), .55 - np.abs(y))


def solid(x, y, z):
    ay = np.abs(y)
    f = lower_outer(x, y, z)
    joint = sstep(1.40, 1.43, z) * sstep(.38, .34, x) * sstep(-1.25, -1.23, x)
    f = f + .005 * joint * np.exp(-((ay - gutter_y(x)) / .006) ** 2)
    front, rear = 1.0 - x, x + 1.0
    f = recess(f, np.maximum(headlamp_sd(x, y, z), front), .040)
    f = recess(f, np.maximum(grille_sd(y, z), front), .070, .006)
    f = recess(f, np.maximum(band_sd(y, z), front + .3), .005, .004)
    f = recess(f, np.maximum(intake_sd(y, z), front), .070, .008)
    f = recess(f, np.maximum(fog_sd(y, z), front + .3), .030, .010)
    # Hollows with one sharp edge: under the fog lamps, and under the lip that closes the rear window.
    f = f + .008 * sstep(.007, -.018, scoop_sd(y, z)) * sstep(1.5, 1.6, x)
    f = f + .013 * sstep(.002, -.004, shelf_sd(y, z) + .5 * np.maximum(0, SHELF_TOP - .012 - z)) * sstep(-1.75, -1.80, x)
    f = recess(f, tail_sd(x, y, z), .014)
    f = recess(f, np.maximum(pocket_sd(y, z), rear), .022, .018)
    f = recess(f, np.maximum(pod_sd(y, z), rear), .008, .006)
    f = recess(f, np.maximum(reflector_sd(y, z), rear), .018, .004)
    for hx, hz in HANDLES:
        q = np.sqrt(((x - hx) / .070) ** 2 + ((z - hz) / .046) ** 2)
        f = f + np.where(ay > .5, .015 * sstep(1.0, .45, q), 0)
    f = recess(f, side_cut(x, y, z, DLO), .004, .003)
    f = recess(f, garnish_sd(x, y, z), .004, .003)
    f = recess(f, screen_edge(x, y, z), .003, .003)
    f = recess(f, backlight_edge(x, y, z), .003, .003)
    return f


def door_region(x, y, z, outline, sign):
    reach = .085 + .055 * sstep(1.33, 1.42, z)
    return np.maximum(rounded(x, z, *outline), half_width(x, z) - reach - sign * y)


DOORS = {"Door FL": (FRONT_DOOR, 1), "Door FR": (FRONT_DOOR, -1),
         "Door RL": (REAR_DOOR, 1), "Door RR": (REAR_DOOR, -1)}


# The bonnet's shut line: across the nose just above the grille, along the lamp, over the wing to the garnish and up to the screen.
_N = lift(7, [(556, 543.8), (603, 543.5), (650, 543), (703, 542), (760, 541)])
_L = lift(7, [(800, 538.8), (830, 529.5), (858, 523.5), (880, 517.5), (900, 514), (917, 510.5), (924, 503)])
_half = [(float(np.interp(0, _N[:, 1], _N[:, 0])), 0.)] + [(float(a), float(b)) for a, b in np.r_[_N, _L][:, :2]] + [(1.175, .748), (1.075, .712), (1.058, .660)]
_BONNET = _half + [(cowl_x(b) + .012, b) for b in (.60, .45, .30, .15, 0.)]
_BONNET = np.array(_BONNET + [(a, -b) for a, b in _BONNET[::-1][1:-1]])
BONNET_LOW = float(np.min(_N[:, 2])) - .06


def bonnet_region(x, y, z):
    # The front edge is undercut, so the bonnet can swing up and forward off its shut line.
    back = .34 * np.clip(-lower_outer(x, y, z), 0, .05) * sstep(1.45, 1.70, x)
    # Only the panel itself: the lamp bowls beneath its edge stay with the body.
    return np.maximum(np.maximum(sd_poly(x + back, y, _BONNET), BONNET_LOW - z), -lower_outer(x, y, z) - .034)


def tailgate_region(x, y, z):
    ay = np.abs(y)
    r = smax((ay - gate_y(z)) * .92, GATE_LOW - .02 * ay * ay - z, .10)
    return np.maximum(r, x + 1.300)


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


_SF, _SR = np.array(side_px([(361, 560), (437, 597)])), np.array(side_px([(1522, 526), (1471, 615)]))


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
