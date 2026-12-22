"""Polygonise the Bullet's sculpted parts for BlenderCLI.  python3 mesh.py OUT_DIR [voxel_m]"""
import json
import sys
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


def part(name, fn, lo, hi, classify=None):
    xs, ys, zs = (np.arange(a, b + H, H) for a, b in zip(lo, hi))
    vol = np.pad(fn(xs[:, None, None], ys[None, :, None], zs[None, None, :]), 1, constant_values=1)
    v, f, _, _ = marching_cubes(vol.astype(np.float32), 0, spacing=(H,) * 3, gradient_direction='ascent')
    v = (v + np.array([xs[0], ys[0], zs[0]]) - H).astype(np.float32)
    f = f[:, ::-1].copy()
    classify = classify or (lambda x, y, z: np.zeros(x.shape, int))
    v, f, m, fm = split_boundaries(v, f, classify)
    np.savez_compressed(out / f'{name}.npz', v=v, f=f.astype(np.int32), m=m.astype(np.uint8), fm=fm.astype(np.uint8), n=normals(fn, v))
    print(name, len(f), flush=True)


def tank_mat(x, y, z):
    d = F.PANEL(x, z)
    m = np.zeros(x.shape, int)
    side = np.abs(y) > .05
    m[side & (d < 0)] = 1                          # chrome panel
    m[side & (np.abs(d - .0025) < .0025)] = 2      # gold line round it
    return m


part('Tank', F.tank, (-.18, -.15, .69), (.37, .15, .93), tank_mat)
part('Seat', F.seat, (-.88, -.145, .63), (-.12, .145, .90))
for s, k in (('L', 1), ('R', -1)):
    lo, hi = sorted((k * .09, k * .165))
    part('Tool box ' + s, lambda x, y, z: F.toolbox(x, y, z, k), (-.56, lo, .35), (-.31, hi, .62))
part('Nacelle', F.nacelle, (.27, -.13, .55), (.62, .13, 1.02))
part('Engine case', F.engine, (-.25, -.14, .21), (.20, .09, .54))
part('Primary cover', F.primary, (-.30, .06, .24), (.14, .14, .48))


def on(fn, x, z, sign):
    ys = np.linspace(.20, 0, 2001)
    v = fn(np.full(ys.shape, x), sign * ys, np.full(ys.shape, z))
    y = float(ys[np.argmax(v < 0)])
    e = .002
    g = np.array([float(fn(x + dx, sign * y + dy, z + dz) - fn(x - dx, sign * y - dy, z - dz)) for dx, dy, dz in np.eye(3) * e])
    return [x, sign * y, z] + (g / np.linalg.norm(g)).tolist()


def screws(outline, pick):
    """Cheese-head screws just inside the edge of a cover on the right of the engine."""
    q = F.smooth(outline)
    d = F.sd_poly
    out = []
    for i in pick:
        a, b = q[(i * 8) % len(q)], q[(i * 8 + 1) % len(q)]
        n = np.array([-(b - a)[1], (b - a)[0]]) / np.linalg.norm(b - a) * .0125
        c = min((a + n, a - n), key=lambda r: float(d(np.array([r[0]]), np.array([r[1]]), q)[0]))
        out.append(on(F.engine, *c, -1))
    return out


TIMING_PTS = [(-.074, .505), (-.052, .522), (-.020, .512), (.000, .478), (.022, .444), (.082, .434), (.138, .390), (.186, .343), (.176, .294), (.126, .246), (.036, .240),
              (-.022, .270), (-.030, .330), (-.026, .390), (-.055, .440)]
GEAR_PTS = [(-.232, .325), (-.222, .390), (-.162, .411), (-.092, .394), (-.058, .345), (-.058, .290), (-.092, .252), (-.160, .242), (-.217, .264)]
json.dump({'chest': on(F.engine, .078, .372, -1), 'screws': screws(TIMING_PTS, (3, 5, 6, 7, 8, 9, 10, 11, 12, 13)) + screws(GEAR_PTS, (0, 1, 2, 3, 6, 7, 8)),
           'badge': {s: on(F.tank, .085, .795, k) for s, k in (('L', 1), ('R', -1))},
           'tool': {s: on(lambda x, y, z, k=k: F.toolbox(x, y, z, k), -.425, .497, k) for s, k in (('L', 1), ('R', -1))},
           'knob': {s: on(lambda x, y, z, k=k: F.toolbox(x, y, z, k), -.356, .575, k) for s, k in (('L', 1), ('R', -1))}},
          open(out / 'anchors.json', 'w'))

# Contact shadow under the tyres, with a soft one for the machine above.
G = .01
gx, gy = np.arange(-3.2, 3.2, G), np.arange(-1.6, 1.6, G)
X, Y = np.meshgrid(gx, gy)
body = ((np.abs(X) < .95) & (np.abs(Y) < .11)).astype(float)
shade = gaussian_filter(body, .13 / G) * .55
for x in (F.AXLE_X, -F.AXLE_X):
    t = ((np.abs(X - x) < .10) & (np.abs(Y) < .035)).astype(float)
    shade += gaussian_filter(t, .05 / G) * .9 + gaussian_filter(t, .016 / G) * .6
iio.imwrite(out / 'ground.png', (255 * (1 - np.clip(shade, 0, 1))).astype(np.uint8))
