"""Measurements and outline marks of the Honda H'ness CB350.

Units are metres. +x points forward, +y to the rider's left, +z up and the
ground is z = 0. The middle of the wheelbase sits at x = 0.

Published figures: 1.441 m wheelbase, 2.163 m long, 0.789 m wide, 1.107 m
high, 0.166 m ground clearance, 0.800 m seat height, 100/90-19 front and
130/70-18 rear tyres.
The maker's turntable pictures were solved together: one fixed camera, the
bike turned in even steps, held by shared points, the wheel rims and the
wheelbase. Outlines are marked in picture pixels at ten times size; `at`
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


AXLE_X, RF, RR = .7205, .3225, .3300
# Solved cameras: position, rotation, focal length and centre in pixels.
CAM = {
    'R': ([-0.04928, -6.93818, 1.61219], [1.706985, -0.00805, -0.002138], 23259.8, [4000, 3000]),
    'F': ([6.90457, -0.0298, 1.61219], [1.315377, 1.303028, -1.14366], 23259.8, [4000, 3000]),
    'L': ([-0.00381, 6.92405, 1.61219], [-0.011158, -2.366015, 2.063879], 23259.8, [4000, 3000]),
    'B': ([-6.95766, 0.01567, 1.61219], [1.302253, -1.314595, 1.139702], 23259.8, [4000, 3000]),
    'RB': ([-4.94366, -4.89203, 1.61219], [1.605787, -0.674029, 0.579322], 23259.8, [4000, 3000]),
    'LB': ([-4.91151, 4.91005, 1.61219], [0.775262, -1.896902, 1.650462], 23259.8, [4000, 3000]),
    'LF': ([4.89057, 4.8779, 1.61219], [0.793833, 1.891207, -1.653915], 23259.8, [4000, 3000]),
    'RF': ([4.85841, -4.92418, 1.61219], [1.612549, 0.659047, -0.583525], 23259.8, [4000, 3000]),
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


# The fork leg's middle line, from its chrome tube.
_a, _b = one('R', -.098, 5455, 2000), one('R', -.098, 5970, 3130)
RAKE = -(_b[0] - _a[0]) / (_b[1] - _a[1])


def fork_x(z):
    return _a[0] - (z - _a[1]) * RAKE


# Silencer: middle of the open end and of the front joint.
CAN_A, CAN_B = at('R', 1270, 3945, y=-.2540), at('R', 2545, 4220, y=-.2230)
_d = CAN_B - CAN_A
CAN_L = float(np.linalg.norm(_d))
CAN_DIR = _d / CAN_L

# Middles of the round engine covers and of the starter-side boss.
(CX, CZ), (BX, BZ), (AX, AZ) = one('R', -.165, 3958, 3975), one('R', -.150, 4539, 3886), one('L', .155, 3603, 4070)
