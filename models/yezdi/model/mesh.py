"""Polygonise the Yezdi's sculpted parts for BlenderCLI.  python3 mesh.py OUT_DIR [voxel_m]"""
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


JOBS = {
    'Tank': (F.tank, *box(F.TANK, -.18, .18), F.tank_mat, 1), 'Rider seat': (F.seat_front, *box(F.SEAT_F, -.165, .165), None, 1), 'Pillion seat': (F.seat_rear, *box(F.SEAT_R, -.145, .145), None, 1),
    'Tail cap': (F.tail_cap, *box(F.CAP, -.11, .11), None, .7), 'Beak': (F.beak, *box(F.BEAK, -.12, .12, .020), F.beak_mat, .7), 'Front mudguard': (F.front_guard, *box(F.F_GUARD, -.070, .070), None, .6),
    'Lamp body': (F.lamp_body, (.455, -.135, .895), (.59, .140, 1.066), None, .8), 'Engine case': (F.case, *box(F.CASE, -.14, .14), None, 1.2),
    'Clutch cover': (F.right_cover, *box(F.RFACE, -.195, -.09), None, .8), 'Alternator cover': (F.left_cover, *box(F.LFACE, .09, .195), None, .8), 'Starter cover': (F.starter_cover, *box(F.PILL, .07, .18), None, .8),
    'Belly pan': (F.pan, *box(F.PAN, -.15, .15), None, .7), 'Silencer': (F.can, *box(F.CAN, -.32, -.17), F.can_mat, .8), 'Silencer shield': (F.heat, *box(F.CAN, -.325, -.24), None, .6)}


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
