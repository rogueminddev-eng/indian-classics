"""The painted skin: calm low-order sheets, one for each face of the car, joined along the creases seen in the photographs.

Each sheet gives one coordinate as a polynomial of the other two. The coefficients (sheets.npz) were fitted to marks found
in two or more photographs and to the car's outline in all five.
"""
from pathlib import Path

import numpy as np
from numba import njit

_N = np.load(Path(__file__).with_name('sheets.npz'))
LOW, SHOULDER, GLASS, ROOF, SCREEN, OUTER, NOSE, CORNER, BUMPER, GATE, BACK, REAR_CORNER, CENTRE, FLARE, BELT, FRONT = (
    np.ascontiguousarray(_N[k]) for k in ('low', 'shoulder', 'glass', 'roof', 'screen', 'outer', 'nose', 'corner', 'bumper', 'gate', 'back', 'rear_corner', 'centre', 'flare', 'belt', 'front'))
S2 = 2 ** -.5
_u = np.arange(-2.3, 1.3, .01)                       # the belt line every centimetre, its corners rounded
_k = np.exp(-.5 * (np.arange(-15, 16) / 5.) ** 2)
BELT = np.ascontiguousarray(np.stack([_u, np.convolve(np.interp(np.r_[_u[0] - .15 + .01 * np.arange(15), _u, _u[-1] + .01 * np.arange(1, 16)], BELT[:, 0], BELT[:, 1]), _k / _k.sum(), 'valid')], 1))


@njit(nogil=True, cache=True)
def _poly(c, u, v):
    """Value and slopes of a polynomial in u (rows) and v (columns)."""
    p = pu = pv = 0.
    for i in range(c.shape[0] - 1, -1, -1):
        q = qv = 0.
        for j in range(c.shape[1] - 1, -1, -1):
            qv = qv * v + q
            q = q * v + c[i, j]
        pu = pu * u + p
        p = p * u + q
        pv = pv * u + qv
    return p, pu, pv


@njit(nogil=True, cache=True)
def _line(t, x):
    """Straight pieces between the marks (rows of position, value), with the slope."""
    n = t.shape[0]
    if x <= t[0, 0]:
        return t[0, 1]
    if x >= t[n - 1, 0]:
        return t[n - 1, 1]
    i = 0
    while t[i + 1, 0] < x:
        i += 1
    return t[i, 1] + (t[i + 1, 1] - t[i, 1]) * (x - t[i, 0]) / (t[i + 1, 0] - t[i, 0])


@njit(nogil=True, cache=True)
def _belt(x):
    q = (min(1.05, max(-2.05, x)) + 2.3) / .01
    i = int(q)
    return BELT[i, 1] + (BELT[i + 1, 1] - BELT[i, 1]) * (q - i)


@njit(nogil=True, cache=True)
def _smax(a, b, k):
    h = max(k - abs(a - b), 0.) / k
    return max(a, b) + h * h * k * .25


@njit(nogil=True, cache=True)
def _smin(a, b, k):
    h = max(k - abs(a - b), 0.) / k
    return min(a, b) - h * h * k * .25


@njit(nogil=True, cache=True)
def _step(a, b, x):
    t = min(1., max(0., (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


@njit(nogil=True, cache=True)
def _soft(t, w):
    """max(t, 0) with its corner rounded over +-w."""
    return t if t > w else 0. if t < -w else (t + w) * (t + w) / (4 * w)


@njit(nogil=True, cache=True)
def _side(x, z):
    """Half width of the lower side: a calm sheet, the flares round the arches, and the two folds along the doors."""
    x, z = min(1.80, max(-2.12, x)), max(.30, z)
    z -= _soft(z - 1.11, .07)                    # levels off gently above its last mark
    w = _poly(LOW, x, z)[0]
    for i in range(2):
        r = np.hypot(x - FLARE[i, 0], z - FLARE[i, 1]) - FLARE[i, 2]
        q = _soft(1 - max(r, 0.) / FLARE[i, 3], .22)
        w += FLARE[i, 4] * min(q, 1.) ** 1.5
    d = (.967 - .070 * x) - z                    # below the upper fold, just under the handles
    f = _step(-1.05, -.55, x) * _step(1.02, .55, x)
    w -= .0085 * f * (_soft(d, .014) / .035) * np.exp(1 - max(d, 0.) / .035) if d < .3 else 0.
    d = (.637 - .113 * x) - z                    # the swell along the bottom of the doors
    f = _step(-.98, -.60, x) * _step(.98, .62, x)
    w += .0095 * f * _step(-.015, .065, d)
    return w


@njit(nogil=True, cache=True)
def _width(x, z):
    w = _side(x, z)
    u = max(-2.05, x)
    u -= _soft(u - .98, .07)
    b = _belt(x)
    if z > b - .25:
        s = _poly(SHOULDER, u, z - b)[0]
        s += 9. * max(0., b - .13 - z) ** 2          # leaves the side well before its last mark
        g = _poly(GLASS, u, min(z, 1.62))[0]
        w = _smin(w, _smax(s, g, .006), .012 + .05 * _step(-1.15, -.55, x))
    return w


@njit(nogil=True, cache=True)
def _bonnet(x, y):
    """Height of the bonnet: a level centre between two folds, a step down beside them, and the outer panels."""
    x = max(x, 1.02)
    u = x + (.30 * y * y - .024 * _step(.30, .54, y)) * _step(1.55, 2.12, x)
    c = _poly(CENTRE, u - 1.7, 0.)[0]
    c -= .010 * (y / .42) ** 2
    o = _poly(OUTER, x - 1.7, y)[0]
    ridge = .395 + .16 * (2. - x) - .055 * (2. - x) ** 2 if x < 2. else .395 - .10 * (x - 2.)
    return c, o, ridge


@njit(nogil=True, cache=True)
def _sd(x, y, z):
    # sides
    e = .004
    w = _width(x, z)
    wx, wz = (_width(x + e, z) - _width(x - e, z)) / (2 * e), (_width(x, z + e) - _width(x, z - e)) / (2 * e)
    side = (y - w) / np.sqrt(1 + wx * wx + wz * wz)
    b = _belt(x)
    low = side
    # --- body below the glass
    if x > .55:
        c, o, ridge = _bonnet(x, y)
        fall = _step(2.12, 1.45, x)                      # the flank beside the fold widens towards the screen
        d = y - ridge
        top = c - (_soft(d, .006) * (.10 + (.32 + .28 * fall) * _step(2.12, 1.96, x)))  # flank
        h = _smax(o - 3. * _soft(-d - .012, .012), min(top, c), .010)      # the outer panel ends under the fold
        t = _step(.95, .60, x)                           # beside the cabin the glass stands on a ledge at the belt
        low = _smax(low, (z - h - (b + .02 - h) * t) * .96, .12 - .10 * t)
        if x > 1.40:
            xf = _line(FRONT, z) - .30 * y * y + .022 * _step(.910, .950, z) * _step(.30, .54, y)
            f = (x - xf) / np.sqrt(1 + (.60 * y) ** 2 + .02)
            s, t = (x + y) * S2, (y - x) * S2
            p, pt, pz = _poly(CORNER, t + .9, z - .7)
            q = (s - p) / np.sqrt(1 + pt * pt + pz * pz)
            f = _smax(f, q, .035)
            low = _smax(low, f - .15 * _step(1.60, 1.40, x), .05 - .02 * _step(.90, .95, z))
    else:
        low = _smax(low, z - b - .02 + (b - 1.225) * _step(-1.55, -1.95, x), .02)
    if x < -1.50:
        p, py, pz = _poly(GATE, y * y, min(1.22, max(.68, z)))
        p += .011 * _soft(z - .865, .004) / .045 * np.exp(1 - max(z - .865, 0.) / .045)      # hollow above the fold across the tailgate
        g = (p - x) / np.sqrt(1 + (2 * y * py) ** 2 + pz * pz)
        s, t = (y - x) * S2, (y + x) * S2
        p, pt, pz = _poly(REAR_CORNER, t + .9, max(z, .36) - .9)
        q = (s - p) / np.sqrt(1 + pt * pt + pz * pz)
        g = _smax(g, q, .05)
        low = _smax(low, g - .15 * _step(-1.62, -1.50, x), .05)
        if z < .80:
            p, py, pz = _poly(BUMPER, y * y, max(z, .37))
            g = (p - x) / np.sqrt(1 + (2 * y * py) ** 2 + pz * pz)
            g = _smax(_smax(g, q - .030, .05), side, .05)
            low = _smin(low, _smax(g, z - .668, .012), .008)
    if x < 1.4 and z > b - .16:
        u = max(x, -2.3)
        g, gx, gz = _poly(GLASS, max(-2.05, min(1.05, x)), min(z, 1.62))
        g = (y - g) / np.sqrt(1 + gz * gz)
        p, px, py = _poly(ROOF, max(u, -2.02), y * y)
        r = (z - p) * .995
        k = _smax(g, r, .13)
        if x > -.3:
            p, py, pz = _poly(SCREEN, y * y, z)
            k = _smax(k, (x - p) / np.sqrt(1 + (2 * y * py) ** 2 + pz * pz), .07)
        if x < -1.4:
            p, py, pz = _poly(BACK, y * y, max(z, 1.235))
            k = _smax(k, (p - x) / np.sqrt(1 + (2 * y * py) ** 2 + pz * pz), .035)
        low = _smin(low, k + .10 * _step(b - .04, b - .16, z), .010)
    return low


@njit(nogil=True, cache=True)
def _many(x, y, z, out):
    for i in range(x.size):
        out[i] = _sd(x[i], y[i], z[i])


@njit(nogil=True, cache=True)
def _widths(x, z, out):
    for i in range(x.size):
        out[i] = _width(x[i], max(z[i], .30))
        if z[i] > 1.48:                      # the roof's rounded edge
            a, b, u, v = .25, 1., min(.9, max(-2.0, x[i])), min(z[i], 1.72)
            for _ in range(22):
                m = (a + b) / 2
                if _sd(u, m, v) < 0:
                    a = m
                else:
                    b = m
            out[i] = a


def skin(x, y, z):
    x, y, z = np.broadcast_arrays(np.asarray(x, float), np.abs(y).astype(float), np.asarray(z, float))
    out = np.empty(x.size)
    _many(x.ravel(), y.ravel(), z.ravel(), out)
    return out.reshape(x.shape)


def half_width(x, z):
    x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
    out = np.empty(x.size)
    _widths(x.ravel(), z.ravel(), out)
    return out.reshape(x.shape)
