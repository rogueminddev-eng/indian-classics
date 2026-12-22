"""Polygonise the Himalayan's sculpted parts for BlenderCLI.  python3 mesh.py OUT_DIR [voxel_m]"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imageio.v3 as iio
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

import field as F
from surface import normals, split_boundaries

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
H = float(sys.argv[2]) if len(sys.argv) > 2 else .003


def tank_mat(x, y, z):
    side = np.abs(y) > .06
    return np.where(side & (F.sd_poly(x, z, F.BAND) < 0), 1, 0)


def gold(poly, inner):
    return lambda x, y, z: np.where((F.sd_poly(x, z, poly) < 0) & (np.abs(y) > inner), 1, 0)


def box(o, y0, y1, pad=.012):
    return (o.lo[0] - pad, y0, o.lo[1] - pad), (o.hi[0] + pad, y1, o.hi[1] + pad)


SIDES = (('L', 1), ('R', -1))
JOBS = {
    'Tank': (F.tank, *box(F.TANK, -.26, .26), tank_mat, 1), 'Tank skirt': (F.skirt, *box(F.SKIRT, -.21, .21), None, 1),
    'Seat': (F.seat, *box(F.SEAT, -.17, .17), None, 2), 'Pillion seat': (F.pillion, *box(F.PILLION, -.15, .15), None, 2),
    'Tail cowl': (F.cowl, *box(F.COWL, -.16, .16), None, 1), 'Tail stalk': (F.stalk, *box(F.STALK, -.12, .12), None, 1),
    'Silencer': (F.can, *box(F.CAN, -.25, -.15), None, 1), 'Silencer shield': (F.shield, *box(F.SHIELD, -.26, -.14), None, 1),
    'Engine case': (F.case, *box(F.CASE, -.15, .14, .03), None, 1), 'Clutch cover': (F.right_cover, *box(F.RCOVER, -.20, -.10), None, .8), 'Alternator cover': (F.left_cover, *box(F.LCOVER, .10, .18), None, 1),
    'Cylinder': (F.barrel, *box(F.BARREL, -.10, .10, .02), None, .8), 'Cylinder head': (F.head, *box(F.HEAD, -.11, .11), None, .8),
    'Beak': (F.beak, (.535, -.12, .74), (.955, .12, .90), lambda x, y, z: gold(F.BEAK_GOLD, .035)(x, y, z) * (z > F.beak_mid(x, y)), .66), 'Rear hugger': (F.hugger, *box(F.HUG, -.09, .09), None, 1)}
for s, k in SIDES:
    a, b = sorted((k * .05, k * .145))
    JOBS['Side panel ' + s] = ((F.side_panel, k), *box(F.SIDE, a, b), gold(F.SIDE_GOLD, .11), 1)
    a, b = sorted((k * .085, k * .155))
    JOBS['Fork guard ' + s] = ((F.fork_guard, k), *box(F.GUARD, a, b), None, .8)
    a, b = sorted((k * .07, k * .135))
    JOBS['Fork lug ' + s] = ((F.axle_lug, k), *box(F.LUG, a, b), None, .8)


def work(name):
    fn, lo, hi, classify, fine = JOBS[name]
    if isinstance(fn, tuple):
        g, k = fn
        fn = lambda x, y, z: g(x, y, z, k)
    h = H * fine
    xs, ys, zs = (np.arange(a, b + h, h) for a, b in zip(lo, hi))
    vol = np.pad(fn(xs[:, None, None], ys[None, :, None], zs[None, None, :]), 1, constant_values=1)
    v, f, _, _ = marching_cubes(vol.astype(np.float32), 0, spacing=(h,) * 3, gradient_direction='ascent')
    v = (v + np.array([xs[0], ys[0], zs[0]]) - h).astype(np.float32)
    f = f[:, ::-1].copy()
    v, f, m, fm = split_boundaries(v, f, classify or (lambda x, y, z: np.zeros(x.shape, int)))
    np.savez_compressed(out / f'{name}.npz', v=v, f=f.astype(np.int32), m=m.astype(np.uint8), fm=fm.astype(np.uint8), n=normals(fn, v))
    return f'{name} {len(f)}'


def on(fn, x, z, sign):
    ys = np.linspace(.27, 0, 2701)
    v = fn(np.full(ys.shape, x), sign * ys, np.full(ys.shape, z))
    y = float(ys[np.argmax(v < 0)])
    e = .002
    g = np.array([float(np.ravel(fn(x + dx, sign * y + dy, z + dz) - fn(x - dx, sign * y - dy, z - dz))[0]) for dx, dy, dz in np.eye(3) * e])
    return [x, sign * y, z] + (g / np.linalg.norm(g)).tolist()


if __name__ == '__main__':
    with ProcessPoolExecutor(4) as pool:
        for line in pool.map(work, JOBS):
            print(line, flush=True)
    word, dome = F.one('s2', -.18, 732.0, 409.6), F.CLUTCH
    (a, b), (c, d) = F.STRIPE
    line = [F.one('s2', -.18, a + (c - a) * t, b + (d - b) * t) for t in np.linspace(0, 1, 90)]
    json.dump({'stripe': {s: [on(F.tank, *q, k) for q in line] for s, k in SIDES}, 'word': {s: on(F.tank, *word, k) for s, k in SIDES}, 'dome': on(F.right_cover, dome[0], dome[1], -1)}, open(out / 'anchors.json', 'w'))
    # Contact shadow under the tyres, with a soft one for the machine above.
    G = .01
    X, Y = np.meshgrid(np.arange(-3.2, 3.2, G), np.arange(-1.6, 1.6, G))
    shade = gaussian_filter(((np.abs(X) < .98) & (np.abs(Y) < .12)).astype(float), .14 / G) * .50
    for x in (F.AXLE_X, -F.AXLE_X):
        t = ((np.abs(X - x) < .10) & (np.abs(Y) < .045)).astype(float)
        shade += gaussian_filter(t, .05 / G) * .9 + gaussian_filter(t, .016 / G) * .6
    iio.imwrite(out / 'ground.png', (255 * (1 - np.clip(shade, 0, 1))).astype(np.uint8))
