"""Polygonise the Hunter's sculpted parts for BlenderCLI.  python3 mesh.py OUT_DIR [voxel_m]"""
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


WHITE_X = F.one('tl', -.145, 45, 135)[0]


def tank_mat(x, y, z):
    return np.where(x < WHITE_X + .02 * (z - .76), 1, 0)


def box(o, y0, y1, pad=.012):
    return (o.lo[0] - pad, y0, o.lo[1] - pad), (o.hi[0] + pad, y1, o.hi[1] + pad)


SIDES = (('L', 1), ('R', -1))
JOBS = {
    'Tank': (F.tank, *box(F.TANK, -.19, .19), tank_mat, 1), 'Seat': (F.seat, *box(F.SEAT, -.18, .18), None, 1),
    'Silencer': (F.can, (-.615, -.32, .19), (-.195, -.13, .44), None, 1), 'Silencer shield': (F.shield, *box(F.SHIELD, -.32, -.14), None, .8),
    'Engine case': (F.case, *box(F.CASE, -.15, .14, .03), None, 1), 'Clutch cover': (F.right_cover, *box(F.FLANGE, -.19, -.095), None, .8),
    'Alternator cover': (F.left_cover, *box(F.LCOVER, .11, .18), None, .8), 'Sprocket cover': (F.sprocket_cover, *box(F.SPROCKET, .09, .16), None, 1),
    'Rocker cover': (F.rocker, *box(F.ROCKER, -.10, .10), None, .8)}
for s, k in SIDES:
    a, b = sorted((k * .01, k * .185))
    JOBS['Air box frame ' + s] = ((F.box_frame, k), (min(F.FRAME.lo[0], F.FILTER.lo[0]) - .012, a, F.FRAME.lo[1] - .012), (F.FILTER.hi[0] + .012, b, F.FRAME.hi[1] + .02), None, 1)
    a, b = sorted((k * .085, k * .185))
    JOBS['Side insert ' + s] = ((F.insert, k), *box(F.INSERT, a, b), None, .8)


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
    seam = [[float(x), float(F.seam_z(x))] for x in np.linspace(-.786, -.178, 120)]
    json.dump({'white': WHITE_X, 'seam': seam}, open(out / 'anchors.json', 'w'))
    # Contact shadow under the tyres, with a soft one for the machine above.
    G = .01
    X, Y = np.meshgrid(np.arange(-3.2, 3.2, G), np.arange(-1.6, 1.6, G))
    shade = gaussian_filter(((np.abs(X) < .90) & (np.abs(Y) < .12)).astype(float), .14 / G) * .50
    for x in (F.AXLE_X, -F.AXLE_X):
        t = ((np.abs(X - x) < .10) & (np.abs(Y) < .045)).astype(float)
        shade += gaussian_filter(t, .05 / G) * .9 + gaussian_filter(t, .016 / G) * .6
    iio.imwrite(out / 'ground.png', (255 * (1 - np.clip(shade, 0, 1))).astype(np.uint8))
