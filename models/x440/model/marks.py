"""Measurements and outline marks of the Harley-Davidson X440 (2023).

Units are metres. +x points forward, +y to the rider's left, +z up and the
ground is z = 0. The middle of the wheelbase sits at x = 0.

Published figures: 1.418 m wheelbase, 2.168 m long, 0.858 m wide, 0.805 m
seat height, 100/90-18 front and 140/70-17 rear tyres.
The maker's right, front, left and rear pictures were solved together from 34
shared points, the wheel rims and the wheelbase. Outlines are marked in full
picture pixels; `at` returns a mark to its true place once one of its three
coordinates is known.
"""
import numpy as np


def turn(v):
    """Rotation matrix of a rotation vector."""
    v = np.asarray(v, float)
    a = np.linalg.norm(v)
    x, y, z = v / a
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


AXLE_X, RF, RR = .709, .3190, .3135
# Solved cameras: position, rotation, focal length and centre in pixels.
CAM = {
    'R': ([-0.00922, -4.24978, 0.78136], [1.691739, 0.011368, -0.029419], 10475.6, [3940.3, 3288.2]),
    'F': ([4.02881, -0.0334, 1.71266], [1.458925, 1.458473, -1.020465], 8609.3, [4038.7, 2700.4]),
    'L': ([0.0673, 4.60153, 0.90113], [0.002414, -2.395716, 2.031408], 11421.2, [3858.1, 3587.6]),
    'B': ([-4.43765, 0.01803, 1.72308], [1.357571, -1.345506, 1.104085], 8709.6, [3968.5, 1780.1]),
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


# The fork leg's middle line, from three marks on its edge.
RAKE = .485


def fork_x(z):
    return .5014 - (z - .74) * RAKE


# Silencer: middle of the open end and of the front joint.
CAN_A, CAN_B = np.array([-.838, -.2590, .4170]), np.array([-.378, -.1880, .3235])
_d = CAN_B - CAN_A
CAN_L = float(np.linalg.norm(_d))
CAN_DIR = _d / CAN_L

# Middles of the two round engine covers.
CLUTCH_, ALT_ = one('R', -.175, 4256, 2838), one('L', .165, 3779, 3010)
