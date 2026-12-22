"""Polygonise the Classic's sculpted parts for BlenderCLI.  python3 mesh.py OUT_DIR [voxel_m]"""
import json
import sys
from pathlib import Path

import imageio.v3 as iio
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import find_contours, marching_cubes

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
    ay = np.abs(y)
    m = np.zeros(x.shape, int)
    side = ay > .05
    d = F.panel_sd(x, z)
    m[side & (d < -.0022)] = 1                         # black panel, its edge hidden by the gold border
    m[side & (F.PAD(x, z) < .0008)] = 2                # rubber knee pad
    return m


part('Tank', F.tank, (-.21, -.16, .69), (.32, .16, .96), tank_mat)
part('Seat', F.seat, (-.57, -.15, .69), (-.15, .15, .86))
for s, k in (('L', 1), ('R', -1)):
    lo, hi = sorted((k * .11, k * .215))
    part('Side box ' + s, lambda x, y, z: F.toolbox(x, y, z, k), (-.60, lo, .39), (-.30, hi, .67))
part('Air filter', F.airbox, (-.34, -.165, .48), (-.14, -.04, .74))
part('Casquette', F.casquette, (.26, -.13, .55), (.58, .13, 1.07))
part('Engine case', F.case, (-.22, -.12, .21), (.18, .12, .49))
part('Right cover', F.right_cover, (-.22, -.20, .25), (.18, -.09, .46))
part('Left cover', F.left_cover, (-.22, .03, .25), (.19, .18, .54))
part('Rocker cover inlet', F.rocker_in, (F.IN_X - .07, -.09, .675), (F.IN_X + .07, .09, .76))
part('Rocker cover exhaust', F.rocker_ex, (F.EX_X - .07, -.09, .675), (F.EX_X + .07, .09, .76))


def on(fn, x, z, sign):
    ys = np.linspace(.24, 0, 2401)
    v = fn(np.full(ys.shape, x), sign * ys, np.full(ys.shape, z))
    y = float(ys[np.argmax(v < 0)])
    e = .002
    g = np.array([float(fn(x + dx, sign * y + dy, z + dz) - fn(x - dx, sign * y - dy, z - dz)) for dx, dy, dz in np.eye(3) * e])
    return [x, sign * y, z] + (g / np.linalg.norm(g)).tolist()


SIDES = (('L', 1), ('R', -1))
box = {s: (lambda x, y, z, k=k: F.toolbox(x, y, z, k)) for s, k in SIDES}
word = F.at(.138, [(.110, .841)])[0]
badge = F.at(.19, [(-.439, .5385)])[0]
# The rolled seam along the tank's bottom edge, on the finished surface.
lip = []
for x, z in F.at(.11, [(-.176, .768), (-.160, .7475), (-.110, .744), (-.070, .748), (-.030, .741), (.050, .734), (.150, .727), (.205, .726), (.245, .736), (.272, .756), (.288, .787), (.2925, .825), (.283, .862), (.262, .893)]):
    ys = np.linspace(.16, .02, 700)
    lip.append([x, float(ys[np.argmax(F.tank_shell(np.full(700, x), ys, np.full(700, z)) < .0005)]), z])


def strip(fn, pts, sign, inset=0.):
    """A closed outline laid on a surface: resampled, moved in, with points and normals."""
    q = np.asarray(pts, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[q, q[:1]], axis=0), axis=1))]
    q2 = np.r_[q, q[:1]]
    t = np.arange(0, d[-1], .004)
    r = np.stack([np.interp(t, d, q2[:, i]) for i in (0, 1)], 1)
    if inset:
        lo, G = q.min(0) - .004, .0005
        gx, gz = (np.arange(a, b, G) for a, b in zip(lo, q.max(0) + .004))
        c = max(find_contours(F.sd_poly(gx[:, None], gz[None, :], q), -inset), key=len)
        return strip(fn, lo + c[:-1] * G, sign)
    return [on(fn, *c, sign) for c in r]


PANEL = F.panel_outline()
LINE = F.smooth(F.TOOL_LINE)
json.dump({'lip': lip,
           'border': {s: strip(F.tank, PANEL, k, .0026) for s, k in SIDES}, 'fine': {s: strip(F.tank, PANEL, k, .0078) for s, k in SIDES},
           'box line': {s: strip(box[s], LINE, k) for s, k in SIDES}, 'word': {s: on(F.tank, *word, k) for s, k in SIDES}, 'badge': {s: on(box[s], *badge, k) for s, k in SIDES}, 'knob': {s: on(box[s], *F.KNOB, k) for s, k in SIDES},
           'logo': on(F.right_cover, *F.LOGO, -1),
           'screws': [on(F.right_cover, *p, -1) for p in F.at(.165, [(-.166, .391), (-.164, .351), (-.036, .423), (.030, .424), (-.001, .371), (-.045, .399), (-.044, .352), (.120, .300), (.030, .287), (-.058, .288)])],
           'left screws': [on(F.left_cover, *p, 1) for p in ((.150, .340), (.140, .395), (.060, .435), (.020, .300), (-.150, .292), (-.182, .330), (-.180, .395), (-.150, .445))]},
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
