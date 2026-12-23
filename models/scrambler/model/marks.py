"""Measurements and outline marks of the Triumph Scrambler 400 X.

Units are metres. +x points forward, +y to the rider's left, +z up and the
ground is z = 0. The middle of the wheelbase sits at x = 0.

Published figures: 1.417 m wheelbase, 0.901 m wide at the bars, 1.169 m high
without mirrors, 0.835 m seat height, 100/90-19 front and 140/80-17 rear
tyres, 43 mm upside-down forks.
The maker's turntable pictures were solved together: one fixed camera, the
bike turned in even steps, held by shared points, the wheels and the
wheelbase. The large side view 'R' is the same view as the first of them and
is marked in its own pixels; the others are marked at ten times size. `at`
returns a mark to its true place once one of its three coordinates is known.
"""
import numpy as np


def turn(v):
    """Rotation matrix of a rotation vector."""
    v = np.asarray(v, float)
    a = np.linalg.norm(v)
    x, y, z = v / a
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


AXLE_X, RF, RR = .7085, .3294, .3294
# Solved cameras: position, rotation, focal length and centre in pixels.
CAM = {
    'R': ([-0.0098, -13.34992, 0.81737], [1.570383, -0.001038, 0.000118], 14344.5, [1921.1, 1080.7]),
    'F': ([13.34937, -0.01041, 0.81737], [1.209675, 1.208076, -1.209284], 40783.5, [5498.0, 3145.0]),
    'L': ([0.00987, 13.34875, 0.81737], [0.001469, 2.220907, -2.221825], 40783.5, [5498.0, 3145.0]),
    'B': ([-13.3493, 0.00925, 0.81737], [1.208116, -1.209714, 1.209506], 40783.5, [5498.0, 3145.0]),
    'RB': ([-8.58828, -10.22045, 0.81737], [1.500141, -0.54713, 0.546477], 40783.5, [5498.0, 3145.0]),
    'LB': ([-10.21983, 8.58773, 0.81737], [0.792419, -1.702285, 1.702524], 40783.5, [5498.0, 3145.0]),
    'LF': ([10.23254, 8.57267, 0.81737], [0.794631, 1.701154, -1.702323], 40783.5, [5498.0, 3145.0]),
    'RF': ([10.2199, -8.5889, 0.81737], [1.461293, 0.680236, -0.681374], 40783.5, [5498.0, 3145.0]),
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


# The fork leg's middle line, from its gold tube.
FY = .0990
_a, _b = one('R', -FY, 2387.5, 949), one('R', -FY, 2631, 1515)
RAKE = -(_b[0] - _a[0]) / (_b[1] - _a[1])


def fork_x(z):
    return _a[0] - (z - _a[1]) * RAKE


# Middles of the clutch cover's badge and the round cover on the left.
(CX, CZ), (AX, AZ) = one('R', -.168, 1962, 1526), one('L', .183, 5197, 4470)

# Thread lines on the seats, and the silencer's middle line.
WELT_F = ((1352, 980), (1400, 1012), (1440, 1033), (1480, 1048), (1520, 1058), (1560, 1065), (1600, 1067.5), (1650, 1066), (1700, 1060), (1740, 1055), (1768, 1052))
WELT_R = ((1078, 935), (1130, 942), (1200, 955), (1280, 969), (1338, 980))
SEAM = ((1132, 943), (1148, 980), (1164, 1013))
CAN_A, CAN_B = np.array(one('R', -.215, 1195, 1392)), np.array(one('R', -.215, 1500, 1600))
CAN_D = (CAN_B - CAN_A) / np.linalg.norm(CAN_B - CAN_A)
CAN_LEN = float(np.linalg.norm(CAN_B - CAN_A))
