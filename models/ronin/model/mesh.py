"""Polygonise the Ronin's sculpted parts for BlenderCLI.  python3 mesh.py OUT_DIR [voxel_m]"""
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


def box(o, y0, y1, pad=.012):
    return (o.lo[0] - pad, y0, o.lo[1] - pad), (o.hi[0] + pad, y1, o.hi[1] + pad)


def span(o, y0, y1, pad=.012, pic='F', y=-.18):
    """Box of a shape drawn on a picture."""
    q = np.array(F.s(pic, y, [(o.lo[0] + 25, o.lo[1] + 25), (o.lo[0] + 25 + o.size[0], o.lo[1] + 25 + o.size[1])]))
    lo, hi = q.min(0) - pad - .010, q.max(0) + pad + .010
    return (lo[0], y0, lo[1]), (hi[0], y1, hi[1])


JOBS = {'Tank': (F.tank, *box(F.TANK, -.205, .205), None, 1), 'Seat': (F.seat, *box(F.SEAT, -.155, .155), None, 1), 'Tail unit': (F.tail_unit, *box(F.TAIL, -.125, .125, .05), F.tail_mat, .7),
        'Rear mudguard': (F.fender, *box(F.FENDER, -.115, .115, .02), None, .7), 'Front mudguard': (F.front_guard, *box(F.F_GUARD, -.070, .070), None, .6), 'Hugger': (F.hugger, *box(F.R_GUARD, -.085, .085), None, .6),
        'Engine case': (F.case, *box(F.CASE, -.13, .13), None, 1.2), 'Clutch cover': (F.right_cover, *box(F.RFACE, -.18, -.09), None, .8), 'Alternator cover': (F.left_cover, *box(F.LFACE, .09, .205), None, .8),
        'Belly pan': (F.pan, *box(F.PAN, -.15, .15), None, .7), 'Silencer': (F.can, *box(F.CAN, -.295, -.12), None, .8), 'Silencer shield': (F.heat, *box(F.CAN, -.300, -.20), None, .6)}
for name, fn, o, y0, y1, mat, fine in (('Side cover', F.side_covers, F.COVER, .09, .20, F.cover_mat, .7), ('Side body', F.side_body, F.BODY, .06, .20, None, .8), ('Air scoop', F.scoop, F.SCOOP, .112, .19, F.scoop_mat, .5)):
    for sd, k in (('L', 1), ('R', -1)):
        JOBS[f'{name} {sd}'] = (fn, *span(o, *((y0, y1) if k > 0 else (-y1, -y0))), mat, fine)


def work(name):
    fn, lo, hi, classify, fine = JOBS[name]
    if isinstance(fn, tuple):
        g, k = fn
        fn = lambda x, y, z: g(x, y, z, k)
    h = H * fine
    xs, ys, zs = (np.arange(a, b + h, h) for a, b in zip(lo, hi))
    # Worked out in slices, so large parts stay small in memory.
    vol = np.pad(np.concatenate([fn(xs[i:i + 24, None, None], ys[None, :, None], zs[None, None, :]).astype(np.float32) for i in range(0, len(xs), 24)]), 1, constant_values=1)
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
    with ProcessPoolExecutor(3) as pool:
        for line in pool.map(work, JOBS):
            print(line, flush=True)
    json.dump({}, open(out / 'anchors.json', 'w'))
    # Contact shadow under the tyres, with a soft one for the machine above.
    G = .01
    X, Y = np.meshgrid(np.arange(-3.2, 3.2, G), np.arange(-1.6, 1.6, G))
    shade = gaussian_filter(((np.abs(X) < .90) & (np.abs(Y) < .12)).astype(float), .14 / G) * .50
    for x in (F.AXLE_X, -F.AXLE_X):
        t = ((np.abs(X - x) < .10) & (np.abs(Y) < .045)).astype(float)
        shade += gaussian_filter(t, .05 / G) * .9 + gaussian_filter(t, .016 / G) * .6
    iio.imwrite(out / 'ground.png', (255 * (1 - np.clip(shade, 0, 1))).astype(np.uint8))
