"""The painted skin: every cross-section is drawn through guide curves (belt, folds, wing line), and the nose and tail are
flat faces joined along their edges.

The guide curves (sheets.npz) come from marks found in two or more photographs, smoothed along the car.
"""
from pathlib import Path

import numpy as np
from numba import njit

_N = np.load(Path(__file__).with_name('sheets.npz'))
X0, Z0 = float(_N['x0']), float(_N['z0'])
_X = ('plan', 'by', 'bz', 'gs', 'uy', 'uz', 'us', 'uk', 'hs', 'hk', 'h2y', 'h2z', 'wy', 'wz', 'h1', 'roof', 'bonnet', 'roofc')
_Z = ('rise', 'front', 'rear', 'fe', 'fm', 'rm')
TX = np.ascontiguousarray(np.stack([_N[k] for k in _X]))
TZ = np.ascontiguousarray(np.stack([_N[k] for k in _Z]))
PLAN, BY, BZ, GS, UY, UZ, US, UK, HS, HK, H2Y, H2Z, WY, WZ, H1, ROOF, BONNET, ROOFC = range(len(_X))
RISE, FRONT, REAR, FE, FM, RM = range(len(_Z))
S2 = 2 ** -.5


@njit(nogil=True, cache=True)
def _at(t, k, q):
    """A curve between its samples, with a smooth slope (Catmull-Rom)."""
    n = t.shape[1]
    q = min(n - 2.001, max(1., q))
    i = int(q)
    u = q - i
    a, b, c, d = t[k, i - 1], t[k, i], t[k, i + 1], t[k, i + 2]
    return b + .5 * u * (c - a + u * (2 * a - 5 * b + 4 * c - d + u * (3 * (b - c) + d - a)))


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
def _width(x, z):
    q, r = (x - X0) / .01, (z - Z0) / .005
    w = _at(TX, PLAN, q) + _at(TZ, RISE, r)
    b, y = _at(TX, BZ, q), _at(TX, BY, q)
    if z > .10:
        up = _at(TX, UY, q) - _at(TX, US, q) * (z - _at(TX, UZ, q))
        w = _smin(w, up, _at(TX, UK, q))
        h = y + _at(TX, HS, q) * (b - z)
        w = _smin(w, h, _at(TX, HK, q))
        t = min(1., max(0., (z - b) / .40))
        u = z - b                                # the glass sheet only counts above its foot
        u = .5 * (u + np.sqrt(u * u + .0001)) - .005
        g = y - _at(TX, GS, q) * u + .040 * t * (1 - t) * _step(-1.75, -1.35, x)
        w = _smax(w, g, .010)
    return w


@njit(nogil=True, cache=True)
def _tops(x, y):
    """Heights of the roof with the screens, and of the bonnet with the wings."""
    q = (x - X0) / .01
    roof = _at(TX, ROOF, q) - _at(TX, ROOFC, q) * y * y
    if x < .85:
        return roof, -1.
    h2, z2 = _at(TX, H2Y, q), _at(TX, H2Z, q)
    c = _at(TX, BONNET, q)
    d = y - _at(TX, H1, q)
    c += .0065 * _step(-.018, .018, d) - .020 * y * y                 # the strips beside the middle stand a little higher
    m = (z2 - _at(TX, WZ, q)) / (_at(TX, WY, q) - h2)
    t = (y - h2) / (_at(TX, WY, q) - h2)
    o = z2 - m * (y - h2) - .030 * t * (1 - t)
    return roof, _smin(c, o, .012)


@njit(nogil=True, cache=True)
def _sd(x, y, z):
    e = .004
    w = _width(x, z)
    wx, wz = (_width(x + e, z) - _width(x - e, z)) / (2 * e), (_width(x, z + e) - _width(x, z - e)) / (2 * e)
    f = (y - w) / np.sqrt(1 + wx * wx + min(wz * wz, 6.))
    if z > .80:
        a, b = _tops(x, y)
        ax, ay = (_tops(x + e, y)[0] - _tops(x - e, y)[0]) / (2 * e), (_tops(x, y + e)[0] - _tops(x, y - e)[0]) / (2 * e)
        t = (z - a) / np.sqrt(1 + ax * ax + ay * ay)
        k = .055 - .035 * _step(.55, .95, x)
        if b > 0:
            bx, by = (_tops(x + e, y)[1] - _tops(x - e, y)[1]) / (2 * e), (_tops(x, y + e)[1] - _tops(x, y - e)[1]) / (2 * e)
            u = (z - b) / np.sqrt(1 + bx * bx + by * by) + .30 * _step(1.0, .85, x)
            t = _smin(t, u, .008)
        f = _smax(f, t, k)
    r = (z - Z0) / .005
    if x > 1.3:
        p = _at(TZ, FRONT, r)
        c = p - .25 * y * y
        ye, m = _at(TZ, FE, r), _at(TZ, FM, r)
        o = p - .25 * ye * ye - m * (y - ye)
        v = (_at(TZ, FRONT, r + 1) - _at(TZ, FRONT, r - 1)) / .01
        v = min(v * v, 25.)
        g = _smax((x - c) / np.sqrt(1 + v + .25 * y * y), (x - o) / np.sqrt(1 + v + m * m), .008)
        f = _smax(f, g, .022)
    if x < -1.3:
        p = _at(TZ, REAR, r)
        a = .25 - .08 * _step(.80, 1.0, z)
        c = p + a * y * y
        m = _at(TZ, RM, r)
        ye = .47
        o = p + a * ye * ye + m * (y - ye)
        v = (_at(TZ, REAR, r + 1) - _at(TZ, REAR, r - 1)) / .01
        v = min(v * v, 25.)
        g = _smax((c - x) / np.sqrt(1 + v + 4 * a * a * y * y), (o - x) / np.sqrt(1 + v + m * m), .080)
        d = max(1.185 - z, -.1)                                      # the lamps' slanting face at the corner
        g = _smax(g, ((y - .782 - .137 * d) - (x + 2.254 - .23 * d)) * S2, .016)
        f = _smax(f, g, .020)
    return f


@njit(nogil=True, cache=True)
def _many(x, y, z, out):
    for i in range(x.size):
        out[i] = _sd(x[i], y[i], z[i])


@njit(nogil=True, cache=True)
def _widths(x, z, out):
    for i in range(x.size):
        out[i] = _width(x[i], max(z[i], .30))
        if z[i] > 1.40:                      # the roof's rounded edge
            a, b, u, v = .25, 1., x[i], min(z[i], 1.72)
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
