"""Rubber seals for the windscreen and rear window, traced from field.py's own openings.

Usage: python3 model/seals.py out/parts   (writes seals.json: per window, points with skin normals)
"""
import json
import sys
from pathlib import Path

import numpy as np
from skimage.measure import find_contours

import field as F


def skin_x(y, z, x0, x1, n=70):
    """First skin crossing along x from x0 towards x1, per (y, z); nan where the ray misses."""
    xs = np.linspace(x0, x1, n)
    v = np.stack([F.solid(np.full_like(y, x), y, z) for x in xs])
    i = np.argmax(v < 0, axis=0)
    ok = (v.min(0) < 0) & (i > 0)
    i = np.maximum(i, 1)
    a, b = xs[i - 1], xs[i]
    for _ in range(9):
        m = (a + b) / 2
        out = F.solid(m, y, z) > 0
        a, b = np.where(out, m, a), np.where(out, b, m)
    return np.where(ok, (a + b) / 2, np.nan)


def skin_z(x, y, z0=1.70, z1=1.02, n=140):
    """The same looking down: the skin's height per (x, y)."""
    zs = np.linspace(z0, z1, n)
    v = np.stack([F.solid(x, y, np.full_like(y, z)) for z in zs])
    i = np.maximum(np.argmax(v < 0, axis=0), 1)
    a, b = zs[i - 1], zs[i]
    for _ in range(9):
        m = (a + b) / 2
        out = F.solid(x, y, m) > 0
        a, b = np.where(out, m, a), np.where(out, b, m)
    return (a + b) / 2


def normal(p, e=.003):
    x, y, z = p
    g = np.array([F.solid(x + e, y, z) - F.solid(x - e, y, z), F.solid(x, y + e, z) - F.solid(x, y - e, z), F.solid(x, y, z + e) - F.solid(x, y, z - e)], float).ravel()
    return g / np.linalg.norm(g)


def trace(cut, x0, x1, step=.012, plan=False):
    ys, zs = np.linspace(-.8, .8, 161), np.linspace(1.08, 1.68, 91)
    Y, Z = np.meshgrid(ys, zs, indexing='ij')
    X = skin_x(Y, Z, x0, x1)
    g = np.where(np.isnan(X), .05, cut(np.nan_to_num(X), Y, Z))
    loop = max(find_contours(g, 0), key=len)
    y, z = np.interp(loop[:, 0], range(161), ys), np.interp(loop[:, 1], range(91), zs)
    x = skin_x(y, z, x0, x1)
    if plan:               # the windscreen leans so far back that its foot is only sharp when seen from above
        xs = np.linspace(.15, 1.30, 231)
        X, Y = np.meshgrid(xs, ys, indexing='ij')
        g = cut(X, Y, skin_z(X, Y))
        loop = max(find_contours(g, 0), key=len)
        x, y = np.interp(loop[:, 0], range(231), xs), np.interp(loop[:, 1], range(161), ys)
        z = skin_z(x, y)
    keep = ~np.isnan(x)
    p = np.stack([x, y, z], 1)[keep]
    p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-6]]
    if np.linalg.norm(p[0] - p[-1]) < 1e-6:
        p = p[:-1]
    # Even spacing, then a light circular smoothing against grid steps.
    q = np.vstack([p, p[:1]])
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    s = np.linspace(0, d[-1], int(d[-1] / step) + 1)[:-1]
    p = np.stack([np.interp(s, d, q[:, k]) for k in range(3)], 1)
    for _ in range(4):
        p = (np.roll(p, 1, 0) + 2 * p + np.roll(p, -1, 0)) / 4
    p = np.array([a - normal(a) * float(F.solid(*a)) for a in p])
    nrm = np.array([normal(a) for a in p])
    run = np.roll(p, -1, 0) - np.roll(p, 1, 0)
    inward = np.cross(nrm, run)
    inward /= np.linalg.norm(inward, axis=1, keepdims=True)
    inward *= np.sign(((p.mean(0) - p) * inward).sum(1).mean())
    # Room to the nearest door, on the skin and on the inside of the panel: the seal narrows
    # there and steps into the glass, so the door still swings past it.
    rows = []
    for depth, want in ((0., .0036), (-F.SHELL - .001, .0120)):
        q = p + nrm * depth
        room = np.min([F.door_region(q[:, 0], q[:, 1], q[:, 2], *d) for d in F.DOORS.values()], axis=0) - F.GAP
        half = np.clip((room - .0025) / 1.15, .0030, want)
        step_in = np.maximum(0, half * 1.15 + .0025 - room)
        kernel = np.ones(5) / 5
        half, step_in = (np.convolve(np.r_[v[-2:], v, v[:2]], kernel, 'valid') for v in (half, step_in))
        rows += [q + inward * step_in[:, None], half[:, None]]
    return np.hstack([rows[0], nrm, rows[1], rows[2], rows[3]]).round(5).tolist()


def door_strip(ol, pillar=False, step=.012, depth=F.SHELL + .0115):
    """The middle line of the rubber strip that closes a door gap from inside: along the door's outline, behind both panels."""
    xs, zs = np.linspace(-1.5, 1.2, 676), np.linspace(.28, 1.70, 356)
    X, Z = np.meshgrid(xs, zs, indexing='ij')
    c = max(find_contours(F.rounded(X, Z, *ol), 0), key=len)
    q = np.stack([np.interp(c[:, 0], range(676), xs), np.interp(c[:, 1], range(356), zs)], 1)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    s = np.linspace(0, d[-1], int(d[-1] / step) + 1)[:-1]
    x, z = (np.interp(s, d, q[:, k]) for k in (0, 1))
    y = F.half_width(x, z)
    # Between the doors the strip widens into the door pillar, which shows when both stand open.
    wide = np.full(len(x), .0115)
    if pillar:
        b = np.array(sorted(F._B, key=lambda p: p[1])) / 1000
        on = np.abs(x - np.interp(z, b[:, 1], b[:, 0])) < .012
        wide = np.where(on & (z > .40) & (z < 1.53), .042, wide)
        for _ in range(6):
            wide = (np.roll(wide, 1) + 2 * wide + np.roll(wide, -1)) / 4
    # Where the doors are pressed inwards (the shoulder line, the handle bowls) the strip steps back with them.
    sunk = np.max([F.solid(x + a, F.half_width(x + a, z + b), z + b) for a in np.linspace(-1, 1, 9 if pillar else 5) * (.046 if pillar else .014) for b in (-.008, 0, .008)], axis=0)
    sunk = np.clip(np.max([np.roll(sunk, k) for k in range(-3, 4)], axis=0), 0, .02)
    for _ in range(4):
        sunk = np.maximum(sunk, (np.roll(sunk, 1) + 2 * sunk + np.roll(sunk, -1)) / 4)
    e = .004
    g = np.stack([F.lower_outer(x + a, y + b, z + c) - F.lower_outer(x - a, y - b, z - c) for a, b, c in np.eye(3) * e], 1)
    g /= np.linalg.norm(g, axis=1)[:, None]
    for _ in range(6):
        g = (np.roll(g, 1, 0) + 2 * g + np.roll(g, -1, 0)) / 4
        y = (np.roll(y, 1) + 2 * y + np.roll(y, -1)) / 4
    g /= np.linalg.norm(g, axis=1)[:, None]
    # The gap is cut straight across the car, so the strip sits straight behind it even where the frame leans in.
    y = y - np.minimum((depth + sunk) / np.maximum(g[:, 1], .3), .07)
    return np.hstack([np.stack([x, y, z], 1), g, wide[:, None]]).round(5).tolist()


out = {'screen': trace(F.screen_cut, 1.75, .1, plan=True), 'backlight': trace(F.backlight_cut, -2.45, -1.72),
       'door_front': door_strip(F.FRONT_DOOR, True), 'door_rear': door_strip(F.REAR_DOOR)}
for k in ('screen', 'backlight'):
    a = np.array(out[k])
    print(k, len(a), a[:, :3].min(0).round(3), a[:, :3].max(0).round(3), 'largest gap', np.linalg.norm(a[:, :3] - np.roll(a[:, :3], 1, 0), axis=1).max().round(4))
(Path(sys.argv[1]) / 'seals.json').write_text(json.dumps(out))
