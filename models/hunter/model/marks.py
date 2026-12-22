"""Measurements and outline marks of the Royal Enfield Hunter 350 (2026).

Units are metres. +x points forward, +y to the rider's left, +z up and the
ground is z = 0. The middle of the wheelbase sits at x = 0.

Published figures: 1.370 m wheelbase, 2.055 m long, 0.810 m wide and 1.070 m
high without mirrors, 110/70-17 front and 140/70-17 rear tyres.
The maker's side, front and top pictures and three of its turntable pictures
were solved together from 42 shared points and both rims. Outlines were marked
on enlarged pieces of those pictures; `at` returns a mark to its true place once
one of its three coordinates is known.
"""
import numpy as np


def turn(v):
    """Rotation matrix of a rotation vector."""
    v = np.asarray(v, float)
    a = np.linalg.norm(v)
    x, y, z = v / a
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


AXLE_X, RF, RR = .685, .2925, .3115
# Solved cameras: position, rotation, focal length in pixels.
CAM = {
    'S': ([0.27854, -8.94497, 0.90419], [1.58989, 0.02669, -0.02529], 10213.5),
    'F': ([4.92415, 0.00183, 0.57756], [1.20234, 1.20376, -1.21263], 16701.9),
    'T': ([0.04965, 0.00138, 4.61088], [3.14124, -0.00158, -0.06096], 5466.8),
    'L': ([-0.24534, 10.16769, 0.83443], [-0.03519, 2.27165, -2.20567], 2941.9),
}
MID = {'S': (2000, 1125), 'F': (2614, 2265), 'T': (2000, 1125), 'L': (400, 250.5)}
SPIN = {'r19': -2.193, 'r13': -87.747, 'r17': -31.945}      # turntable angles, degrees
HUB = np.array([-0.12620, -0.07280, 0])                  # turntable axis
# Enlarged pieces: picture, left, top, scale.
TILE = {'S': ('S', 0, 0, 1), 's1': ('S', 780, 880, 1.875), 's2': ('S', 1480, 860, 1.5), 's3': ('S', 2180, 540, 2.5), 's4': ('S', 1750, 1150, 2.), 's5': ('S', 860, 1230, 1.5),
        's6': ('S', 2400, 1200, 1500 / 770), 'z1': ('S', 2380, 860, 1300 / 380), 'z2': ('S', 2560, 1260, 1200 / 340), 'z5': ('S', 1000, 1390, 3.25),
        'cv': ('S', 1850, 1400, 3.5), 'zr': ('S', 860, 1260, 2.), 'tb': ('S', 1825 - 40 / 6.03, 910 - 40 / 6.03, 6.03 / 2.1347), 'tl': ('S', 1825 + 991 / 6.03, 910 + 573 / 6.03, 6.03 * 1800 / 2130),
        'f1': ('F', 1100, 100, .5), 'f2': ('F', 1500, 1900, 1500 / 2200), 't1': ('T', 690, 440, 1500 / 1410), 't2': ('T', 1850, 440, 1500 / 1650), 'tt': ('T', 2550, 900, 2.5),
        'r19': ('r19', 95, 20, 1700 / 620), 'q19': ('r19', 260, 125, 1700 / 210), 'z3': ('r19', 290, 195, 1700 / 270), 'r13': ('r13', 260, 20, 1000 / 280), 'z6': ('r13', 330, 155, 1200 / 170), 'r17': ('r17', 120, 20, 1500 / 560)}
_R = {k: turn(c[1]) for k, c in CAM.items()}


def at(tile, X, Y, x=None, y=None, z=None):
    """The point seen at (X, Y) of a tile, on the plane where one coordinate is given."""
    pic, ox, oz, k = TILE[tile]
    cam = 'L' if pic in SPIN else pic
    e, f = np.array(CAM[cam][0]), CAM[cam][2]
    d = _R[cam].T.dot([(ox + X / k - MID[cam][0]) / f, (oz + Y / k - MID[cam][1]) / f, 1])
    if pic in SPIN:
        a = np.radians(SPIN[pic])
        B = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
        e, d = B @ e + HUB, B @ d
    i, v = next((i, v) for i, v in enumerate((x, y, z)) if v is not None)
    return e + d * (v - e[i]) / d[i]


def one(tile, y, X, Y):
    p = at(tile, X, Y, y=y)
    return [float(p[0]), float(p[2])]


def s(tile, y, pts):
    return [one(tile, y, *p) for p in pts]


# The right fork leg's middle, seen at two heights 0.105 m off centre.
_a, _b = one('z1', -.105, 402, 290), one('z2', -.105, 717, 1000)
RAKE = (_b[0] - _a[0]) / (_a[1] - _b[1])
FX0 = _b[0] + (_b[1] - .60) * RAKE


def fork_x(z):
    return FX0 - (z - .60) * RAKE


def smooth(pts, n=8):
    """A closed Catmull-Rom curve through the traced points."""
    p = np.asarray(pts, float)
    out = []
    for i in range(len(p)):
        a, b, c, d = p[i - 1], p[i], p[(i + 1) % len(p)], p[(i + 2) % len(p)]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array(out)

# Shared by the shape and the build: silencer ends, starter motor, oil window.
CAN_A, CAN_B = np.array([-.598, -.250, .3685]), np.array([-.215, -.168, .232])
_d = CAN_B - CAN_A
CAN_L = float(np.linalg.norm(_d))
CAN_DIR = _d / CAN_L
STARTER = one('s4', -.10, 433, 522)
GLASS = one('s4', -.140, 552, 1068)
