"""Measurements and outline marks of the Yezdi Adventure.

Units are metres. +x points forward, +y to the rider's left, +z up and the
ground is z = 0. The middle of the wheelbase sits at x = 0.

Published figures: 1.465 m wheelbase, 0.815 m seat height, 0.220 m ground
clearance, 90/90-21 front and 130/80-17 rear tyres, 320 and 240 mm discs.
The maker's turntable pictures were solved together: one fixed camera, the
bike turned in even steps, held by shared points, the wheels and the
wheelbase. All marks are in the pixels of those pictures. `at` returns a mark
to its true place once one of its three coordinates is known.
"""
import numpy as np


def turn(v):
    """Rotation matrix of a rotation vector."""
    v = np.asarray(v, float)
    a = np.linalg.norm(v)
    x, y, z = v / a
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


AXLE_X, RF, RR = .7325, .3465, .3166
# Solved cameras: position, rotation, focal length and centre in pixels.
CAM = {
    'R': ([-0.24719, -12.00369, 1.1361], [1.609149, -0.002832, 0.001985], 3015.23, [399.11, 254.93]),
    'F': ([11.78639, -0.0431, 1.1361], [1.239226, 1.234872, -1.188964], 3015.23, [441.49, 254.9]),
    'L': ([-0.1742, 11.99049, 1.1361], [0.003982, 2.262348, -2.1772], 3015.23, [505.76, 255.15]),
    'B': ([-12.20778, 0.0299, 1.1361], [1.235553, -1.23991, 1.192675], 3015.23, [444.88, 255.29]),
    'RB': ([-8.71972, -8.46401, 1.1361], [1.51709, -0.63153, 0.607063], 3015.23, [444.46, 254.87]),
    'LB': ([-8.66811, 8.50243, 1.1361], [0.74199, -1.800277, 1.732178], 3015.23, [488.23, 254.85]),
    'LF': ([8.29834, 8.45081, 1.1361], [0.747694, 1.796146, -1.728887], 3015.23, [491.08, 255.13]),
    'RF': ([8.24672, -8.51563, 1.1361], [1.518889, 0.626015, -0.603152], 3015.23, [399.08, 254.91]),
}
_R = {k: turn(c[1]) for k, c in CAM.items()}


def at(pic, X, Y, x=None, y=None, z=None):
    """The point seen at (X, Y) of a picture, on the plane where one coordinate is given."""
    e, _, f, c = CAM[pic]
    e = np.array(e)
    d = _R[pic].T.dot([(X - c[0]) / f, (Y - c[1]) / f, 1])
    i, v = next((i, v) for i, v in enumerate((x, y, z)) if v is not None)
    return e + d * (v - e[i]) / d[i]


def seen(pic, p):
    """Where a point shows in a picture."""
    e, _, f, c = CAM[pic]
    q = _R[pic].dot(np.asarray(p, float) - e)
    return [float(c[0] + f * q[0] / q[2]), float(c[1] + f * q[1] / q[2])]


def one(pic, y, X, Y):
    p = at(pic, X, Y, y=y)
    return [float(p[0]), float(p[2])]


def s(pic, y, pts):
    return [one(pic, y, *p) for p in pts]


def smooth(pts, n=8):
    """A closed Catmull-Rom curve through the traced points."""
    p = np.asarray(pts, float)
    out = []
    for i in range(len(p)):
        a, b, c, d = p[i - 1], p[i], p[(i + 1) % len(p)], p[(i + 2) % len(p)]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array(out)



def meet(*rays):
    """Where marks of one point in several pictures meet: (picture, X, Y), ... Returns the point and the widest miss."""
    A, b, L = np.zeros((3, 3)), np.zeros(3), []
    for pic, X, Y in rays:
        e, _, f, c = CAM[pic]
        e = np.array(e)
        d = _R[pic].T.dot([(X - c[0]) / f, (Y - c[1]) / f, 1])
        d /= np.linalg.norm(d)
        K = np.eye(3) - np.outer(d, d)
        A, b, L = A + K, b + K @ e, L + [(e, K)]
    p = np.linalg.solve(A, b)
    return p, max(float(np.linalg.norm(K @ (p - e))) for e, K in L)


# The fork leg's middle line, from its red reflector and rubber gaiter.
FY = .1000
_a, _b = one('R', -FY, 564, 203), one('R', -FY, 610.5, 302.5)
RAKE = -(_b[0] - _a[0]) / (_b[1] - _a[1])


def fork_x(z):
    return _a[0] - (z - _a[1]) * RAKE


def rail_y(z):
    """How far out the crash bars stand at each height, from the front view."""
    return float(np.interp(z, [.600, .676, .733, .790, .830, .905, .935, .96], [.1600, .1730, .1915, .2085, .2185, .2095, .2050, .2020]))


def panel_y(z):
    """The same for the coloured panel's outer face."""
    return float(np.interp(z, [.60, .639, .715, .791, .829, .867, .921, .96], [.1780, .1875, .2115, .2295, .2370, .2285, .2195, .2130]))


def cover_y(x, z):
    """Outer face of the triangular side panel."""
    return .1370 - .092 * (x + .18) + .04 * (.70 - z)


def on(pic, X, Y, reach):
    """A mark on a right-hand surface whose distance from the middle follows its place."""
    y = -.2
    for _ in range(12):
        p = at(pic, X, Y, y=y)
        y = -reach(p[0], p[2])
    return p


# Silencer: the middle line of its body.
CAN_A, CAN_B = np.array(one('R', -.247, 247, 292)), np.array(one('R', -.240, 331, 350))
CAN_D = (CAN_B - CAN_A) / np.linalg.norm(CAN_B - CAN_A)
CAN_LEN = float(np.linalg.norm(CAN_B - CAN_A))
# Lamps, from three pictures: middle of each lens.
LAMP, SPOT = (.5850, -.0515, .9820), (.5720, .0730, .9810)
# Piping of the rider seat.
PIPE_F = ((318, 214), (326, 217.4), (340, 221), (360, 224), (376, 226.4), (386, 229), (393, 235), (396, 239))
