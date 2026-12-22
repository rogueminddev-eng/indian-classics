"""Signed-distance shapes of the Royal Enfield Classic 350 (UCE twinspark, BS-IV).

Units are metres. +x points forward, +y to the rider's left, +z up and the
ground is z = 0. The middle of the wheelbase sits at x = 0.

Published figures: 1.370 m wheelbase, 2.160 m long, 0.790 m wide, 1.090 m high,
90/90-19 front and 110/90-18 rear tyres.
Outlines were traced on the maker's side view. Its camera was solved together
with two photographs (30-odd shared points and both wheels' rims), so every
traced point is moved to where it really sits for its distance from the centre.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator

WHEELBASE = 1.370
AXLE_X, RF, RR = WHEELBASE / 2, .322, .327
AXLE_Z = RF
RAKE = .45                       # metres back per metre up, along the forks


def fork_x(z):
    return .535 - (z - .589) * RAKE


def at(side, pts):
    """Side-view points to true (x, z) for something `side` metres from the centre."""
    p = np.asarray(pts, float)
    x, z = p[:, 0], p[:, 1]
    return np.stack([x - .0009 - .0056 * z - side * (.0203 + .0752 * x), z - .0056 + .0053 * x + side * (.062 - .0752 * z)], 1).tolist()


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
TANK_PTS = at(.09, [(-.176, .800), (-.166, .840), (-.130, .868), (-.080, .897), (-.020, .918), (.050, .931), (.120, .936), (.180, .932), (.232, .921), (.264, .899), (.287, .865),
                    (.297, .825), (.292, .785), (.274, .752), (.245, .731), (.205, .721), (.150, .722), (.050, .729), (-.030, .736), (-.070, .743), (-.110, .739), (-.150, .741), (-.177, .753), (-.183, .772)])
TANK = grid2(TANK_PTS)
tank_w = curve([-.19, -.15, -.08, .0, .08, .16, .23, .28, .30], [.070, .098, .125, .140, .143, .137, .120, .098, .085])
PANEL_PTS = at(.138, [(.020, .893), (.060, .903), (.105, .906), (.145, .901), (.176, .884), (.194, .855), (.197, .825), (.185, .797), (.160, .777), (.125, .769), (.060, .772), (.008, .778)])
PAD_PTS = at(.135, [(-.157, .800), (-.150, .817), (-.120, .842), (-.080, .864), (-.045, .878), (-.018, .882), (-.002, .872), (.005, .845), (.002, .810), (-.008, .783), (-.025, .770), (-.060, .768), (-.110, .772), (-.148, .781)])
PAD = grid2(PAD_PTS)


def panel_outline():
    """The painted panel: sharp at its two rear corners, curved elsewhere."""
    p = PANEL_PTS
    dense = smooth(p, 8)
    k = 8 * (len(p) - 1)
    q = np.concatenate([dense[8:k - 8], [p[-2], p[-1]], arc(p[-1], p[0], .010), [p[0]]])
    return q


def panel_sd(x, z):
    return sd_poly(x, z, panel_outline())


def arc(a, b, sag, n=12):
    a, b = np.asarray(a), np.asarray(b)
    d = b - a
    m = np.array([d[1], -d[0]]) / np.linalg.norm(d)
    return np.array([a + d * t + m * sag * 4 * t * (1 - t) for t in np.linspace(0, 1, n)[1:-1]])


def tank_shell(x, y, z):
    ay = np.abs(y)
    w = tank_w(x) * (1 - .40 * np.clip((z - .800) / .125, 0, 2) ** 2.2 - .10 * np.clip((.790 - z) / .07, 0, 2) ** 2)
    return smax(TANK(x, z), (ay - w) * .92, .075)


def tank(x, y, z):
    ay = np.abs(y)
    f = tank_shell(x, y, z)
    f = smax(f, -smax(ay - .030, z - .775, .02), .01)
    # Rubber knee pads stand proud, with five pressed grooves.
    d = PAD(x, z)
    pad = smax(f - .0045, d, .004)
    lines = np.abs(((z - .797) / .0150 + .5) % 1 - .5) * .0150
    groove = np.where((d < -.016) & (z < .858), .0022 * np.exp(-(lines / .0024) ** 2), 0)
    return np.where(ay > .05, np.minimum(f, pad + groove), f)


# --- Rider's seat, sprung ---
SEAT_PTS = at(.06, [(-.546, .800), (-.542, .824), (-.525, .831), (-.450, .827), (-.380, .8205), (-.300, .823), (-.230, .835), (-.190, .841), (-.174, .838), (-.171, .815), (-.180, .772), (-.196, .754),
                    (-.250, .745), (-.320, .726), (-.370, .722), (-.410, .735), (-.460, .755), (-.500, .761), (-.535, .765), (-.544, .780)])
SEAT = grid2(SEAT_PTS)
seat_w = curve([-.56, -.53, -.47, -.40, -.30, -.22, -.16], [.100, .128, .138, .135, .114, .092, .080])


def seat(x, y, z):
    ay = np.abs(y)
    dish = .006 * np.exp(-(y / .05) ** 2) * np.exp(-((x + .38) / .10) ** 2)
    w = seat_w(x) * (1 - .10 * np.clip((.775 - z) / .05, 0, 1) ** 2)
    f = smax(SEAT(x, z + dish), ay - w, .040)
    # Stitched seam that runs from the tail down the side.
    line = curve([-.54, -.50, -.45, -.41, -.385, -.372], [.829, .822, .805, .777, .745, .72])(x)
    on = (x > -.535) & (x < -.372)
    return f + np.where(on, .0020 * np.exp(-((z - line) / .0028) ** 2), 0) * sstep(.05, .08, ay)


# --- Pressed side boxes, one each side ---
TOOL_PTS = at(.185, [(-.567, .562), (-.553, .589), (-.500, .608), (-.420, .632), (-.372, .650), (-.345, .650), (-.327, .628), (-.322, .560), (-.327, .500), (-.344, .443), (-.364, .419), (-.390, .415), (-.420, .431), (-.480, .468), (-.542, .515)])
TOOL = grid2(TOOL_PTS)
TOOL_LINE = at(.19, [(-.547, .557), (-.535, .575), (-.500, .589), (-.440, .605), (-.402, .612), (-.392, .594), (-.375, .584), (-.353, .583), (-.357, .530), (-.366, .480), (-.380, .447), (-.397, .438), (-.425, .448), (-.480, .483), (-.535, .530)])
KNOB = at(.197, [(-.360, .6205)])[0]


def toolbox(x, y, z, sign=1):
    d = TOOL(x, z)
    face = .194 - .010 * np.clip(-(x + .36) / .2, 0, 1)
    f = smax(d, np.abs(sign * y - face / 2 - .0625) - face / 2 + .0625, .022)
    dimple = .006 * sstep(.034, .022, np.hypot(x - KNOB[0], z - KNOB[1]))
    return f + dimple * (sign * y > .15)


# --- Oval air filter on the right ---
AIR = at(.12, [(-.237, .617)])[0]


def airbox(x, y, z):
    ux = x - AIR[0] - .03 * (z - AIR[1])
    q = np.sqrt((ux / .0755) ** 2 + ((z - AIR[1]) / .104) ** 2)
    d = (q - 1) * .078
    dome = -y - .147 + .020 * np.clip(q, 0, 1.2) ** 4
    f = smax(d, np.maximum(dome, y + .058), .012)
    return f - .0022 * np.exp(-((-y - .118) / .003) ** 2)


# --- Casquette: lamp house, instrument top and both fork covers in one piece ---
LAMP = at(.0, [(.470, .940)])[0]
LAMP_N = np.array([.995, 0, -.075])


def casquette(x, y, z):
    ay = np.abs(y)
    ax = (x - LAMP[0]) * LAMP_N[0] + (z - LAMP[1]) * LAMP_N[2]
    rad = np.sqrt(y ** 2 + ((z - LAMP[1]) * LAMP_N[0] - (x - LAMP[0]) * LAMP_N[2]) ** 2)
    # Lamp bucket: a rounded bowl that closes up behind the rim.
    r = .0915 * np.sqrt(np.clip(1 - (np.clip(-ax - .030, 0, .2) / .118) ** 2.4, 0, 1))
    bowl = np.maximum((rad - r) * .7, ax + .029)
    # Instrument top: a hood that slopes down to the bars, open underneath.
    top = z - curve([.28, .33, .383, .41, .44], [1.003, 1.024, 1.043, 1.031, 1.024])(x)
    hood = smax(smax(top * .95, np.abs(x - .366) - .072, .024), smax(ay - .080 + .55 * np.clip(z - 1.000, 0, 1), curve([.29, .36, .41], [.985, .972, .940])(x) - z, .012), .016)
    f = smin(bowl, hood, .026)
    f = np.maximum(f, ax + .029)
    # Fork covers: straight tubes that curl over into the hood.
    legs = np.minimum(capsule(x, ay, z, (fork_x(.60), .088, .60), (fork_x(.955), .088, .955), .0295),
                      capsule(x, ay, z, (fork_x(.955), .088, .955), (fork_x(.985) - .004, .074, .987), .0285))
    legs = np.maximum(legs, .583 - z - (x - .53) * .45)
    legs = smax(legs, z - 1.013, .012)
    f = smin(f, legs, .014)
    slot = np.maximum(np.maximum(ay - .050, z - .935), x - fork_x(z) + .012)
    f = smax(f, -slot, .008)
    return smax(f, (.292 - .10 * (z - 1.0)) - x, .006)


# --- Engine ---
RCOVER_PTS = at(.17, [(-.196, .368), (-.187, .400), (-.155, .424), (-.100, .437), (-.040, .441), (.020, .441), (.080, .437), (.120, .430), (.148, .410), (.158, .375), (.155, .340), (.135, .310), (.100, .287), (.040, .276), (-.050, .278), (-.105, .292), (-.160, .320), (-.187, .342)])
RCOVER = grid2(RCOVER_PTS)
LCOVER_PTS = [(.166, .350), (.158, .398), (.125, .428), (.060, .447), (.005, .472), (-.060, .484), (-.130, .470), (-.176, .425), (-.193, .365), (-.182, .305), (-.140, .275), (-.060, .280), (.040, .290), (.125, .303), (.156, .322)]
LCOVER = grid2(LCOVER_PTS)
CASE = grid2([(.150, .345), (.148, .400), (.135, .445), (.060, .455), (-.060, .462), (-.140, .450), (-.190, .420), (-.205, .360), (-.190, .300), (-.140, .262), (-.060, .245), (.060, .235), (.115, .262), (.143, .300)])
CAP = at(.19, [(-.001, .405)])[0]
LOGO = at(.18, [(.117, .398)])[0]
FILTER = at(.185, [(-.101, .361)])[0]
STARTER = at(.10, [(-.025, .505)])[0]


def case(x, y, z):
    f = smax(CASE(x, z), np.abs(y) - .098, .014)
    # Cooling ribs under the sump.
    ribs = smax(smax(np.abs(x - .03) - .075, np.abs(z - .244) - .014, .006), np.abs(y) - .070, .006)
    f = smin(f, ribs + .003 * np.cos(x * 2 * np.pi / .014), .004)
    # Joint line down the middle, and the flanges both covers bolt to.
    lip = np.minimum(smax(RCOVER(x, z) - .004, np.maximum(-y - .112, y + .06), .003), smax(LCOVER(x, z) - .004, np.maximum(y - .104, .06 - y), .003))
    return np.minimum(f, lip)


def right_cover(x, y, z):
    d = RCOVER(x, z)
    f = smax(d, np.maximum(-y - .166 + .22 * np.maximum(d + .045, 0), y + .106), .018)
    q = np.sqrt(((x - FILTER[0]) / .047) ** 2 + ((z - FILTER[1]) / .0275) ** 2)
    f = smin(f, smax((q - 1) * .028, np.maximum(-y - .184 + .012 * np.clip(q, 0, 2) ** 2, y + .12), .010), .010)
    r = np.hypot(x - CAP[0], z - CAP[1])
    f = smin(f, smax(r - .0305, np.maximum(-y - .184 + 2.5 * r ** 2, y + .12), .005), .003)
    # A raised spear leads from the cap to the round badge.
    s = capsule(x, y * 0, z, (CAP[0] + .035, 0, CAP[1] + .004), (LOGO[0], 0, LOGO[1]), .006) - .020 * np.clip((x - CAP[0]) / .11, 0, 1)
    f = smin(f, smax(s, np.maximum(-y - .170, y + .12), .008), .006)
    r = np.hypot(x - LOGO[0], z - LOGO[1])
    return smin(f, smax(r - .0275, np.maximum(-y - .1735, y + .12), .004), .003)


def left_cover(x, y, z):
    d = LCOVER(x, z)
    f = smax(d, np.maximum(y - .148 + .25 * np.maximum(d + .040, 0), .098 - y), .020)
    r = np.hypot(x + .102, z - .362)
    clutch = smax(r - .084, np.maximum(y - .168 + 3.2 * r ** 2, .10 - y), .012)
    f = smin(f, clutch, .010)
    nose = smax(np.hypot(x - .085, z - .365) - .055, np.maximum(y - .156 + 3 * np.hypot(x - .085, z - .365) ** 2, .10 - y), .014)
    f = smin(f, nose, .020)
    dome = smax(np.sqrt((x + .033) ** 2 + (z - .485) ** 2) - .040, np.maximum(y - .120, .045 - y), .016)
    return smin(f, dome, .012)


def rocker(cx, half):
    """Domed chrome cover over one valve, narrower at the top."""
    def f(x, y, z):
        h = np.clip((z - .688) / .055, 0, 1.2)
        ax, ay = np.abs(x - cx) - half * (1 - .16 * h ** 2), np.abs(y) - .072 * (1 - .20 * h ** 2)
        g = smax(smax(ax, ay, .030), z - .742, .030)
        rim = smax(smax(np.abs(x - cx) - half - .003, np.abs(y) - .076, .016), np.abs(z - .688) - .004, .003)
        return np.minimum(smax(g, .684 - z, .003), rim)
    return f


IN_X, EX_X = at(.05, [(.010, .7)])[0][0], at(.05, [(.141, .7)])[0][0]
rocker_in, rocker_ex = rocker(IN_X, .052), rocker(EX_X, .046)
