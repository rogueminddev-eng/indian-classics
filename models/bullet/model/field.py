"""Signed-distance shapes of the classic Royal Enfield Bullet 350 (cast-iron engine).

Units are metres. +x points forward, +y to the rider's left, +z up and the
ground is z = 0. The middle of the wheelbase sits at x = 0.

Published figures: 1.370 m wheelbase, 2.120 m long, 0.750 m wide, 19 inch tyres.
The outlines were traced from photographs of three Bullets whose cameras were
solved together with 30 shared points, each photo's handlebar angle and the
known outline of the tyres.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator

WHEELBASE = 1.370
AXLE_X, AXLE_Z, TYRE_R = WHEELBASE / 2, .320, .320
RAKE = .44                       # metres back per metre up, along the forks


def fork_x(z):
    return .668 - (z - AXLE_Z) * RAKE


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
    d = np.full(px.shape, 1e9)
    s = np.ones(px.shape)
    j = len(pts) - 1
    for i in range(len(pts)):
        ex, ez = pts[j] - pts[i]
        wx, wz = px - pts[i, 0], pz - pts[i, 1]
        t = np.clip((wx * ex + wz * ez) / (ex * ex + ez * ez), 0, 1)
        d = np.minimum(d, (wx - ex * t) ** 2 + (wz - ez * t) ** 2)
        c1, c2, c3 = pz >= pts[i, 1], pz < pts[j, 1], ex * wz > ez * wx
        s = np.where((c1 & c2 & c3) | (~c1 & ~c2 & ~c3), -s, s)
        j = i
    return s * np.sqrt(d)


def smooth(pts, n=8):
    """A closed Catmull-Rom curve through the traced points."""
    p = np.asarray(pts, float)
    out = []
    for i in range(len(p)):
        a, b, c, d = p[i - 1], p[i], p[(i + 1) % len(p)], p[(i + 2) % len(p)]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array(out)


def grid2(pts):
    """Fast lookup of a smooth outline's distance, as a cubic grid."""
    from scipy.ndimage import spline_filter, map_coordinates
    q = smooth(pts)
    lo, hi, G = q.min(0) - .12, q.max(0) + .12, .003
    xs, zs = np.arange(lo[0], hi[0], G), np.arange(lo[1], hi[1], G)
    g = spline_filter(sd_poly(xs[:, None], zs[None, :], q), 3)

    def f(x, z):
        x, z = np.broadcast_arrays(x, z)
        return map_coordinates(g, np.stack([((x - lo[0]) / G).ravel(), ((z - lo[1]) / G).ravel()]), order=3, prefilter=False, mode='nearest').reshape(x.shape)
    return f


def capsule(x, y, z, a, b, r):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    t = np.clip(((x - a[0]) * d[0] + (y - a[1]) * d[1] + (z - a[2]) * d[2]) / (d @ d), 0, 1)
    return np.sqrt((x - a[0] - t * d[0]) ** 2 + (y - a[1] - t * d[1]) ** 2 + (z - a[2] - t * d[2]) ** 2) - r


# --- Tank ---
TANK = grid2([(-.150, .735), (-.158, .775), (-.140, .818), (-.095, .852), (.0, .888), (.090, .906), (.180, .911), (.255, .899), (.303, .874), (.322, .830),
              (.317, .768), (.298, .724), (.240, .712), (.150, .712), (.030, .717), (-.080, .716), (-.135, .716)])
tank_w = curve([-.16, -.10, .0, .12, .21, .28, .325], [.072, .097, .118, .133, .135, .122, .100])
PANEL = grid2([(-.128, .742), (-.098, .782), (.010, .836), (.125, .864), (.226, .868), (.257, .842), (.262, .787), (.236, .744), (.155, .727), (.040, .727), (-.060, .729)])


def tank(x, y, z):
    ay = np.abs(y)
    w = tank_w(x) * (1 - .34 * np.clip((z - .800) / .11, 0, 2) ** 2 - .16 * np.clip((.785 - z) / .075, 0, 2) ** 2)
    f = smax(TANK(x, z), (ay - w) * .92, .060)
    # Tunnel over the frame, and the seam flange along the bottom edge.
    f = smax(f, -smax(ay - .030, z - .765, .02), .01)
    return f


# --- Dual seat ---
SEAT = grid2([(-.140, .765), (-.150, .795), (-.185, .806), (-.275, .794), (-.350, .792), (-.415, .803), (-.480, .830), (-.550, .848), (-.640, .854), (-.760, .869),
              (-.822, .871), (-.851, .848), (-.858, .800), (-.846, .745), (-.800, .728), (-.700, .737), (-.610, .738), (-.550, .712), (-.490, .668), (-.410, .648),
              (-.320, .646), (-.225, .682), (-.165, .728)])
seat_w = curve([-.87, -.80, -.70, -.50, -.36, -.25, -.14], [.105, .124, .130, .130, .124, .102, .080])


def seat(x, y, z):
    ay = np.abs(y)
    top = curve([-.86, -.70, -.55, -.42, -.30, -.14], [.870, .862, .848, .803, .792, .80])(x)
    w = seat_w(x) * (1 - .10 * np.clip((top - .055 - z) / .10, 0, 1) ** 2)
    f = smax(SEAT(x, z), ay - w, .045)
    # Raised welt round the edge of the cushion, and shallow pleats across the passenger half.
    welt = np.abs(z - (top - .036))
    f = f - .0035 * np.exp(-(welt / .0045) ** 2) * sstep(.05, .07, ay)
    return f


# --- Side boxes ---
TOOL = grid2([(-.545, .520), (-.525, .560), (-.385, .606), (-.342, .600), (-.322, .570), (-.328, .505), (-.344, .392), (-.366, .367), (-.402, .392), (-.527, .470)])


def toolbox(x, y, z, sign=1):
    d = TOOL(x, z)
    return smax(d, np.abs(sign * y - .128) - .029 + .30 * np.clip(d + .035, 0, .04) ** 1.0 * .25, .016)


# --- Lamp nacelle: a cowl that joins the headlamp to both fork covers ---
def nacelle(x, y, z):
    ay = np.abs(y)
    ax = x - .435 + .12 * (z - .91)
    q = np.sqrt((ax / .150) ** 2 + (y / .108) ** 2 + ((z - .908) / .102) ** 2)
    f = (q - 1) * .098
    f = smax(f, x - .505 + .16 * (z - .91), .006)              # flat face behind the lamp rim
    legs = capsule(x, ay, z, (fork_x(.60), .090, .60), (fork_x(.955), .090, .955), .0275)
    f = smin(f, legs, .035)
    f = np.maximum(f, .575 - z - (x - .55) * .44)              # square end at the bottom of the covers
    f = smax(f, z - 1.000 + .10 * (x - .40), .015)
    # Set back from the tank, and open underneath for the headstock and frame tube.
    f = smax(f, (.352 - .62 * (z - .86)) - x, .02)
    slot = np.maximum(np.maximum(ay - .046, z - .890), x - fork_x(z) - .005)
    return smax(f, -slot, .008)


# --- Engine ---
TIMING = grid2([(-.074, .505), (-.052, .522), (-.020, .512), (.000, .478), (.022, .444), (.082, .434), (.138, .390), (.186, .343), (.176, .294), (.126, .246), (.036, .240),
                (-.022, .270), (-.030, .330), (-.026, .390), (-.055, .440)])
GEARS = grid2([(-.232, .325), (-.222, .390), (-.162, .411), (-.092, .394), (-.058, .345), (-.058, .290), (-.092, .252), (-.160, .242), (-.217, .264)])
PRIMARY = grid2([(.122, .378), (.082, .432), (-.010, .456), (-.110, .464), (-.200, .454), (-.262, .410), (-.279, .345), (-.232, .280), (-.110, .260), (.010, .268), (.090, .298)])


def engine(x, y, z):
    """Crankcase, timing chest, gearbox shell and the polished covers on either side."""
    core = smax(smax(np.sqrt((x - .078) ** 2 + (z - .335) ** 2) - .112, np.abs(y) - .072, .012), .222 - z, .015)
    core = smin(core, smax(smax(np.abs(x - .092) - .068, np.abs(y) - .062, .02), np.abs(z - .420) - .030, .01), .02)
    box = smax(GEARS(x, z) - .004, np.abs(y + .010) - .080, .016)
    f = smin(core, box, .02)
    f = smin(f, smax(np.abs(x + .05) - .06, np.maximum(np.abs(y) - .055, np.abs(z - .33) - .085), .015), .015)
    chest = smax(TIMING(x, z), np.maximum(-y - .118 + .10 * np.maximum(TIMING(x, z) + .02, 0), y + .060), .016)
    f = smin(f, chest, .006)
    cover = smax(GEARS(x, z) + .003, np.maximum(-y - .124, y + .075), .014)
    f = smin(f, cover, .004)
    lobe = smax(np.sqrt((x + .040) ** 2 + (z - .490) ** 2) - .031, np.maximum(-y - .130, y + .06), .012)
    f = smin(f, lobe, .006)
    # Two round caps on the gearbox end cover.
    for bx, bz, r, yy in ((-.162, .345, .030, .130), (-.108, .292, .024, .130)):
        f = smin(f, smax(np.sqrt((x - bx) ** 2 + (z - bz) ** 2) - r, np.maximum(-y - yy, y + .07), .006), .005)
    return f


def primary(x, y, z):
    d = PRIMARY(x, z)
    f = smax(d, np.maximum(y - .132 + .16 * np.maximum(d + .045, 0), .070 - y), .020)
    return f
