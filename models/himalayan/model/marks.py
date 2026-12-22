"""Measurements and outline marks of the Royal Enfield Himalayan 450.

Units are metres. +x points forward, +y to the rider's left, +z up and the
ground is z = 0. The middle of the wheelbase sits at x = 0.

Published figures: 1.510 m wheelbase, 2.245 m long, 0.852 m wide, 1.316 m high,
90/90-21 front and 140/80 R17 rear tyres.
Three brochure pictures of one bike (side, front corner, rear) were solved
together from 45 shared points and both rims. Outlines were marked on enlarged
pieces of the side picture; `s` returns each mark to its true place for its
distance from the centre line.
"""
import numpy as np


def turn(v):
    """Rotation matrix of a rotation vector."""
    v = np.asarray(v, float)
    a = np.linalg.norm(v)
    x, y, z = v / a
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


AXLE_X, RF, RR, RAKE = .755, .3446, .3259, .478
EYE = np.array([.3720, -11.562, .8110])
TURN = turn((1.5780, .0280, -.0270)).T
FOCAL, MID = 13292., (2004.2, 1125.7)
TILE = {'s1': (700, 820, 1500 / 950), 's2': (1500, 720, 1500 / 1150), 's3': (2150, 250, 1.5), 's4': (1700, 1050, 2.), 's5': (780, 1200, 1500 / 1070), 's6': (2350, 1080, 1500 / 1020)}


def one(tile, y, X, Y):
    ox, oz, k = TILE[tile]
    d = TURN.dot([(ox + X / k - MID[0]) / FOCAL, (oz + Y / k - MID[1]) / FOCAL, 1])
    p = EYE + d * (y - EYE[1]) / d[1]
    return [float(p[0]), float(p[2])]


def s(tile, y, pts):
    return [one(tile, y, *p) for p in pts]


def fork_x(z):
    return FX0 - (z - .60) * RAKE


# The upper fork tube's middle, seen at two heights 0.10 m off centre.
_a, _b = one('s3', -.10, 531, 745), one('s6', -.10, 553, 190)
RAKE = (_b[0] - _a[0]) / (_a[1] - _b[1])
FX0 = _b[0] + (_b[1] - .60) * RAKE


def smooth(pts, n=8):
    """A closed Catmull-Rom curve through the traced points."""
    p = np.asarray(pts, float)
    out = []
    for i in range(len(p)):
        a, b, c, d = p[i - 1], p[i], p[(i + 1) % len(p)], p[(i + 2) % len(p)]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array(out)


PANEL_PTS = s('s3', -.24, [(398, 956), (410, 950), (520, 965), (640, 980), (775, 1000), (795, 1025), (755, 1072), (650, 1076), (560, 1060), (325, 1046), (318, 1038), (345, 1010)])
PANEL_LINE = s('s3', -.245, [(429.0, 982.2), (732.0, 1020.0), (734.4, 1027.8), (699.0, 1054.8), (393.0, 1033.2), (388.2, 1021.2)])
PIVOT_PLATE = s('s4', -.115, [(195, 455), (250, 440), (400, 420), (470, 412), (540, 420), (520, 480), (425, 580), (335, 745), (290, 880), (300, 960), (250, 965), (175, 1100), (130, 1185), (175, 1212), (110, 1205), (110, 1130), (190, 960), (205, 700), (215, 560)])
CLUTCH, CAPR = one('s4', -.178, 582, 795), one('s4', -.194, 814, 826)
CAN_Y, CAN_H = -.200, .0355
TAIL = np.array(one('s5', -.20, 604, 290))
CAN_DIR = np.array(one('s5', -.20, 640, 402)) - np.array(one('s5', -.20, 890, 533))
CAN_DIR /= np.linalg.norm(CAN_DIR)
RAIL = [(.640, -.150, .935), (.590, -.150, .952), (.544, -.150, .970), (.498, -.158, .986), (.441, -.188, .996), (.372, -.241, .982), (.324, -.272, .956), (.282, -.288, .905), (.255, -.279, .860), (.252, -.266, .821),
        (.265, -.254, .781), (.284, -.243, .754), (.317, -.230, .737), (.369, -.212, .736), (.415, -.196, .747), (.461, -.184, .763), (.500, -.177, .806), (.520, -.176, .832), (.555, -.170, .868), (.600, -.160, .885), (.640, -.150, .900)]
SCREEN = [  # height mark: front edge x, rear edge x, half-width
    (368, 822, 811, .060), (395, 836, 798, .070), (440, 856, 786, .081), (500, 883, 783, .094), (560, 911, 806, .104), (610, 930, 812, .115), (660, 951, 785, .127), (700, 960, 768, .134), (740, 967, 778, .134), (770, 968, 812, .118), (800, 967, 905, .075)]




def screen_grid(n=13):
    rows = []
    for Y, a, b, w in SCREEN:
        f, r = one('s3', 0, a, Y), one('s3', -w, b, Y)
        rows.append([[f[0] + (r[0] - f[0]) * abs(u) ** 1.9, w * u, f[1] + (r[1] - f[1]) * abs(u)] for u in np.linspace(-1, 1, n)])
    return rows


def rounded(pts, r=.004, n=5):
    """A closed outline with every corner cut to a small curve."""
    p, out = np.asarray(pts, float), []
    for i in range(len(p)):
        a, b, c = p[i - 1], p[i], p[(i + 1) % len(p)]
        u, v = (a - b) / np.linalg.norm(a - b), (c - b) / np.linalg.norm(c - b)
        k = min(r, .45 * np.linalg.norm(a - b), .45 * np.linalg.norm(c - b))
        for t in np.linspace(0, 1, n):
            out.append((1 - t) ** 2 * (b + u * k) + 2 * t * (1 - t) * b + t * t * (b + v * k))
    return np.array(out)
