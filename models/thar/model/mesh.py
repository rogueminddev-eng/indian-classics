"""Polygonise the Mahindra Thar field into named parts for BlenderCLI.

python3 mesh.py OUT_DIR [voxel_m]

Writes one .npz per part (vertices, faces, per-vertex material ids), an
anchors.json of surface points used to place trim, and ground.png, a soft
contact shadow derived from the same field.
"""
import json
import sys
import time
from pathlib import Path

from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes
import imageio.v3 as iio

import field as F

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
H = float(sys.argv[2]) if len(sys.argv) > 2 else .005

PAINT, TRIM, SEAL, CHROME, BLACK, GLASS, PANEL = range(7)      # PANEL: grained black of the hard top, flares and bumpers
DARK = 10
POOL = ThreadPoolExecutor(3)      # numpy lets go of the lock while it works


def sample(fn, lo, hi, reach=.030):
    """Values on the grid. A look at every sixth point first shows where the surface can be; only the points
    within reach of it are worked out in full, the rest keep the rough value (its sign is all that matters)."""
    xs, ys, zs = (np.arange(a, b + H, H) for a, b in zip(lo, hi))
    shape = len(xs), len(ys), len(zs)
    if max(shape) < 60:
        Y, Z = ys[None, :, None], zs[None, None, :]
        return np.asarray(np.broadcast_to(fn(xs[:, None, None], Y, Z), shape), np.float32), np.array([xs[0], ys[0], zs[0]])
    K = 6
    cx, cy, cz = (np.arange(0, n + K, K) * H + a[0] for n, a in zip(shape, (xs, ys, zs)))
    rough = np.empty((len(cx), len(cy), len(cz)), np.float32)

    def plane(i):
        rough[i:i + 6] = fn(cx[i:i + 6, None, None], cy[None, :, None], cz[None, None, :])
    list(POOL.map(plane, range(0, len(cx), 6)))
    near = np.abs(rough) < reach + K * H * .87
    sign = rough < 0
    for ax in range(3):                         # and wherever neighbours differ in sign
        d = np.diff(sign, axis=ax)
        a, b = [slice(None)] * 3, [slice(None)] * 3
        a[ax], b[ax] = slice(0, -1), slice(1, None)
        near[tuple(a)] |= d
        near[tuple(b)] |= d
    cell = near[:-1] | near[1:]
    cell = cell[:, :-1] | cell[:, 1:]
    cell = cell[:, :, :-1] | cell[:, :, 1:]
    iy, iz = np.arange(shape[1]) // K, np.arange(shape[2]) // K
    vol = np.empty(shape, np.float32)

    def slab(i):
        for k in range(i, min(i + K, shape[0])):
            vol[k] = rough[k // K][np.ix_(iy, iz)]
        c = cell[i // K][np.ix_(iy, iz)]
        q, r = np.nonzero(c)
        n = min(i + K, shape[0]) - i
        if len(q):
            x = np.repeat(xs[i:i + n], len(q))
            v = fn(x, np.tile(ys[q], n), np.tile(zs[r], n)).reshape(n, -1)
            for k in range(n):
                vol[i + k][q, r] = v[k]
    list(POOL.map(slab, range(0, shape[0], K)))
    return vol, np.array([xs[0], ys[0], zs[0]])


def chunked(fn, p, n=200000):
    return np.concatenate(list(POOL.map(lambda i: fn(p[i:i + n, 0], p[i:i + n, 1], p[i:i + n, 2]), range(0, len(p), n))))


def normals(fn, v, e=.0012):
    """Exact surface normals from the field's gradient, so the paint shades as one
    smooth surface however the mesh is later thinned out."""
    g = np.stack([chunked(fn, v + d) - chunked(fn, v - d) for d in np.eye(3) * e], 1)
    return (g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-12)).astype(np.float32)


def split_boundaries(v, f, classify, iters=8):
    """Cut the triangles along the borders between materials. Each edge whose ends
    differ gets a new vertex where the class actually changes (found by bisection),
    and its triangles are split there, so trim bands, seals and shut lines have
    clean edges instead of a staircase of whole voxel-sized triangles."""
    m = classify(v[:, 0], v[:, 1], v[:, 2])
    nf, nv = len(f), len(v)
    E = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    Es = np.sort(E, 1)
    mixed = m[Es[:, 0]] != m[Es[:, 1]]
    key = Es[:, 0].astype(np.int64) * nv + Es[:, 1]
    uk, inv = np.unique(key[mixed], return_inverse=True)
    i0, i1 = uk // nv, uk % nv
    a, b = np.zeros(len(uk)), np.ones(len(uk))
    for _ in range(iters):
        t = (a + b) / 2
        q = v[i0] + t[:, None] * (v[i1] - v[i0])
        same = classify(q[:, 0], q[:, 1], q[:, 2]) == m[i0]
        a, b = np.where(same, t, a), np.where(same, b, t)
    t = np.clip((a + b) / 2, .04, .96)
    nvert = (v[i0] + t[:, None] * (v[i1] - v[i0])).astype(np.float32)
    split = np.full(len(E), -1, np.int64)
    split[mixed] = nv + inv
    split = split.reshape(3, nf).T                     # per face: edges ab, bc, ca
    v = np.concatenate([v, nvert])
    m = np.concatenate([m, m[i0]])
    k = (split >= 0).sum(1)
    out_f = [f[k == 0]]
    out_c = [m[f[k == 0, 0]]]
    new = []
    # Two cut edges: the lone corner L between them, then the quad left behind.
    for lone, (e1, e2) in enumerate(((0, 2), (1, 0), (2, 1))):
        sel = (k == 2) & (split[:, e1] >= 0) & (split[:, e2] >= 0)
        if not sel.any():
            continue
        L, N1, N2 = f[sel, lone], f[sel, (lone + 1) % 3], f[sel, (lone + 2) % 3]
        P, Q = split[sel, e1], split[sel, e2]
        new.append(np.stack([L, P, Q], 1))
        diag = np.linalg.norm(v[P] - v[N2], axis=1) < np.linalg.norm(v[Q] - v[N1], axis=1)
        new.append(np.where(diag[:, None], np.stack([P, N1, N2], 1), np.stack([P, N1, Q], 1)))
        new.append(np.where(diag[:, None], np.stack([P, N2, Q], 1), np.stack([Q, N1, N2], 1)))
    sel = k == 3
    if sel.any():
        A, B, C = f[sel].T
        sab, sbc, sca = split[sel].T
        new += [np.stack(t, 1) for t in ((A, sab, sca), (B, sbc, sab), (C, sca, sbc), (sab, sbc, sca))]
    if new:
        new = np.concatenate(new)
        c = v[new].mean(1)
        out_f.append(new)
        out_c.append(classify(c[:, 0], c[:, 1], c[:, 2]))
    return v, np.concatenate(out_f), m, np.concatenate(out_c)


def polygonise(name, fn, lo, hi, classify, split=True):
    t = time.time()
    vol, origin = sample(fn, lo, hi)
    # Pad so every part closes even where it touches the box.
    vol = np.pad(vol, 1, constant_values=1)
    origin = origin - H
    v, f, _, _ = marching_cubes(vol, 0, spacing=(H, H, H), gradient_direction='ascent')
    v = (v + origin).astype(np.float32)
    f = f[:, ::-1].copy()  # skimage winds clockwise; glTF expects outward, counter-clockwise faces
    if split:
        v, f, mat, fm = split_boundaries(v, f, classify)
    else:
        mat = classify(v[:, 0], v[:, 1], v[:, 2])
        fm = mat[f[:, 0]]
    np.savez_compressed(out / f'{name}.npz', v=v, f=f.astype(np.int32), m=mat.astype(np.uint8),
                        fm=fm.astype(np.uint8), n=normals(fn, v))
    print(f'{name}: {len(v)} verts {len(f)} tris {time.time() - t:.1f}s', flush=True)


def patch(name, offset, region, lo, hi, classify, on=None):
    """A lens lying on the uncut skin: the iso-surface `offset` below it, cut cleanly to a region."""
    t = time.time()
    fn = lambda x, y, z: (on or F.outer)(x, y, z) + offset
    vol, origin = sample(fn, lo, hi)
    v, f, _, _ = marching_cubes(vol, 0, spacing=(H, H, H), gradient_direction='ascent')
    v = (v + origin).astype(np.float32)
    f = f[:, ::-1].copy()
    full = lambda x, y, z: np.where(region(x, y, z) < 0, classify(x, y, z), 255)
    v, f, m, fm = split_boundaries(v, f, full)
    f, fm = f[fm != 255], fm[fm != 255]
    used, f = np.unique(f, return_inverse=True)
    v, f = v[used], f.reshape(-1, 3)
    np.savez_compressed(out / f'{name}.npz', v=v, f=f.astype(np.int32), m=m[used].astype(np.uint8), fm=fm.astype(np.uint8), n=normals(fn, v))
    print(f'{name}: {len(v)} verts {len(f)} tris {time.time() - t:.1f}s', flush=True)


def skin(x, y, z):
    m = np.full(x.shape, PAINT)
    so = F.outer(x, y, z)
    inner = so < -F.SHELL * .5 - .006
    ay = np.abs(y)
    front, back = x > 1.45, x < -1.60
    seam = F.hard_seam(x, y, z)
    m[seam < 0] = PANEL
    m[(np.abs(seam) < .0028) & (z > 1.2)] = SEAL
    side = ay > .60
    m[side & (F.door_band(x, y, z) < .0005)] = SEAL
    m[side & (F.quarter_band(x, y, z) < .0005)] = SEAL
    cab = (x > .1) & (x < .55) & (z > 1.27)
    m[cab & (F.screen_edge(x, y, z) < .0005)] = DARK          # printed black border of the bonded glass
    m[back & (F.backlight_edge(x, y, z) < .0030)] = SEAL
    grille, lamp, slits = F.slots_sd(y, z), F.lamp_sd(y, z), F.slits_sd(y, z)
    m[front & (np.abs(F.rounded(y, z, *F.GRILLE)) < .0012)] = SEAL
    m[front & ((grille < .001) | (lamp < .001)) & (so < -.004)] = BLACK
    m[front & (slits < .0005)] = BLACK
    m[front & (np.abs(np.hypot(ay - F.LAMP_AT[0], z - F.LAMP_AT[1]) - .132) < .0014) & (z < 1.075) & (F.panel_sd(x, y, z) < .004)] = SEAL
    m[(x > 1.6) & (ay > .606) & (ay < .646) & (F.panel_sd(x, y, z) > .003) & (z < 1.09)] = BLACK
    m[(x > 1.60) & (ay > .640) & (z < .8485)] = BLACK
    m[back & (np.abs(z - F.crease_z(-1.9) - .012) < .0024) & (so > -.0075) & (so < -.002)] = SEAL
    gap = (so < -.0014) & (so > -.012)            # shut lines read as thin dark lines, not as bright edges
    m[gap & side & (np.abs(F.rounded(x, z, *F.DOOR)) < .0055) & (z < 1.70)] = SEAL
    m[gap & back & (np.abs(F.tailgate_region(x, y, z)) < .0055)] = SEAL
    m[gap & (x > .55) & (z > 1.05) & (np.abs(F.bonnet_region(x, y, z)) < .0055)] = SEAL
    m[(z > 1.0) & (x > .30) & (x < 1.62) & (np.abs(z - 1.0915) < .0017) & (ay > .60)] = SEAL
    m[F.wheelhouse(x, y, z) > -.010] = BLACK
    m[(so > -.010) & (z < F.floor_z(x) + .004)] = BLACK
    rim = inner & ~(front & ((grille < .010) | (lamp < .010) | (slits < .006))) & ~(back & (np.hypot(y - F.SPARE[1], z - F.SPARE[2]) < .46))
    m[rim] = TRIM
    m[rim & (x > .60) & (z > 1.05)] = PAINT       # under the bonnet
    return m


ONLY = set(sys.argv[3].split(',')) if len(sys.argv) > 3 else None


def want(k):
    return ONLY is None or k in ONLY


if want('body'):
    polygonise('Body', F.body, (-1.96, -.84, .40), (1.76, .84, 1.875), skin)

if want('lids'):
    polygonise('Bonnet', F.lid('Bonnet'), (.59, -.80, 1.04), (1.68, .80, 1.29), skin)
    polygonise('Tailgate', F.lid('Tailgate'), (-1.96, -.58, .65), (-1.68, .58, 1.30), skin)

AMBER, CLEAR, RED, DARK = 7, 8, 9, 10


def plastic(x, y, z):
    return np.full(x.shape, PANEL)


def bumper_mat(x, y, z):
    m = np.full(x.shape, PANEL)
    s = F.rounded(np.abs(y), z, *F.SILVER)
    m[(x > 1.70) & (s < -.0005) & (F.bumper_front(x, y, z + .004) > F.bumper_front(x, y, z) - .0036)] = CHROME
    return m


def rear_mat(x, y, z):
    m = np.full(x.shape, PANEL)
    m[(np.abs(y) < .5605) & (x < -1.90)] = CHROME
    return m


def wing_mat(x, y, z):
    m = np.full(x.shape, PANEL)
    ay = np.abs(y)
    m[(np.abs(ay - .730) < .0765) & (np.abs(z - .789) < .0278) & (F.wing_sd(x, y, z) < -.006)] = SEAL
    return m


if want('plastic'):
    keep, H = H, min(H, .004)
    for s, sy in (('L', 1), ('R', -1)):
        ys = lambda a, b: (a, b) if sy > 0 else (-b, -a)
        a, b = ys(.76, .95)
        polygonise('Flare front ' + s, lambda x, y, z: np.maximum(F.flare_sd(x, y, z), .30 - x), (.58, a, .44), (1.75, b, 1.06), plastic)
        polygonise('Flare rear ' + s, lambda x, y, z: np.maximum(F.flare_sd(x, y, z), x + .30), (-1.72, a, .44), (-.61, b, 1.09), plastic)
        a, b = ys(.62, .85)
        polygonise('Wing lamp housing ' + s, F.chin_sd, (1.58, a, .71), (1.75, b, .87), wing_mat)
    polygonise('Bumper front', F.bumper_front, (1.60, -.95, .41), (1.93, .95, .74), bumper_mat)
    polygonise('Bumper rear', F.bumper_rear, (-1.97, -.95, .41), (-1.59, .95, .79), rear_mat)
    H = keep


def fixed_glass(x, y, z):
    g = np.maximum(F.windows(x, y, z) - .012, -1.70 - x)      # the rear glass lifts by itself
    for ol, sign in F.DOORS.values():
        g = np.maximum(g, F.GAP - F.door_region(x, y, z, ol, sign))
    return g


glass_mat = lambda x, y, z: np.full(x.shape, GLASS)


def hatch_mat(x, y, z):
    """The frameless rear glass with its printed border."""
    return np.where(F.backlight_edge(x, y, z) > -.052, DARK, GLASS)


if want('glass'):
    patch('Glass', .0110, fixed_glass, (-1.68, -.80, 1.22), (.48, .80, 1.78), glass_mat)
    patch('Hatch glass', .0010, lambda x, y, z: F.backlight_edge(x, y, z) + .004, (-1.90, -.58, 1.27), (-1.74, .58, 1.74), hatch_mat)
for name, (ol, sign) in F.DOORS.items():
    if not want(name[-2:]):
        continue
    ylo, yhi = (.62, .85) if sign > 0 else (-.85, -.62)
    lo, hi = (-.65, ylo, .50), (.42, yhi, 1.77)
    polygonise(name, F.door(name), lo, hi, skin)
    patch(name + ' glass', .0130, lambda x, y, z, o=ol, s=sign: np.maximum(
        F.side_windows(x, y, z) - .003, F.door_region(x, y, z, o, s) + F.GAP), lo, hi, glass_mat)

# Wheel: five two-legged arms, traced on a square-on photograph of it. Local axes: u to the right as seen from
# outside, v up, w outwards along the axle.
WPX = .2545 / 170.
WHUB = np.array([1058.5, 489.])


def _flip(q):
    return (np.array(q, float) - WHUB) * (WPX, -WPX)


# One arm (the lower, upright one): the outside of its bright frame, the hollow inside it, and the hole through that hollow.
ARM = _flip([(1021, 556), (1007, 541), (1021, 529), (1058.5, 520), (1096, 529), (1110, 541), (1096, 556), (1097.5, 660), (1019.5, 660)])
HOLLOW = _flip([(1034, 556), (1058.5, 533), (1083, 556), (1082.5, 624), (1074, 640), (1043, 640), (1034.5, 624)])
HOLE = _flip([(1052, 556), (1077, 556), (1077, 610), (1073, 618), (1052, 604)])


def five(u, v, pts, r):
    d = None
    for k in range(5):
        c, s = np.cos(2 * np.pi * k / 5), np.sin(2 * np.pi * k / 5)
        q = F.rounded(u * c - v * s, u * s + v * c, *F.outline(pts, r))
        d = q if d is None else np.minimum(d, q)
    return d


# The bright frame between two neighbouring arms is one V: its foot lies on this circle of cut-outs.
GAPS = _flip([(1021, 662), (1021.5, 557), (1003, 540), (922, 566), (918, 580), (965, 640)])


def gaps_sd(u, v):
    return five(u, v, GAPS, .003)


def wheel_face(r):
    return .0560 + .0130 * F.sstep(.03, .18, r) - .003 * F.sstep(.230, .255, r)


def wheel(u, v, w):
    r = np.hypot(u, v)
    down = wheel_face(r) - w
    gap, hollow, hole = gaps_sd(u, v), five(u, v, HOLLOW, .003), five(u, v, HOLE, .003)
    hub = r - .0800
    sink = np.maximum(.026 * F.sstep(.002, -.016, hollow), .017 * F.sstep(.003, -.012, hub))
    f = F.smax(sink - down, down - .042, .003) * .85
    f = F.smax(f, -(gap + np.clip(down, 0, .05) * .30), .0025)
    f = F.smax(f, -(hole + np.clip(down - .020, 0, .03) * .25), .003)
    f = np.maximum(f, r - .2540)
    for a in range(5):
        c, s = np.cos(2 * np.pi * a / 5 + np.pi / 2), np.sin(2 * np.pi * a / 5 + np.pi / 2)
        f = F.smax(f, -np.maximum(np.hypot(u - .0535 * c, v - .0535 * s) - .0140, down - .030), .002)
    return f


def wheel_mat(u, v, w):
    r = np.hypot(u, v)
    m = np.full(u.shape, BLACK)
    m[(five(u, v, HOLLOW, .003) > .0008) & (r > .0790) & (gaps_sd(u, v) > .0010) & (wheel_face(r) - w < .0022)] = CHROME
    return m


if want('wheel'):
    keep, H = H, .0018
    polygonise('Wheel', wheel, (-.257, -.257, .012), (.257, .257, .072), wheel_mat)
    H = keep
if not want('anchors'):
    sys.exit()

O = F.outer


def normal(p, fn=O, e=.003):
    x, y, z = p
    g = np.array([fn(x + e, y, z) - fn(x - e, y, z), fn(x, y + e, z) - fn(x, y - e, z), fn(x, y, z + e) - fn(x, y, z - e)], float).ravel()
    return (g / np.linalg.norm(g)).round(4).tolist()


def on(start, d, length=1.2):
    p = F.surface(O, start, d, length=length, steps=240)
    return [float(v) for v in p] + normal(p)


side = lambda x, z: on((x, 1.0, z), (0, -1, 0))
ahead = lambda y, z: on((2.0, y, z), (-1, 0, 0))
behind = lambda y, z: on((-2.1, y, z), (1, 0, 0))
above = lambda x, y: on((x, y, 2.0), (0, 0, -1))
line = lambda a, b, n: [(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t) for t in np.linspace(0, 1, n)]

anchors = {
    'handle': side(-.413, 1.030), 'lock': side(-.547, 1.030),
    'hinges': [side(.372, 1.027), side(.366, .705)],
    'mirror': side(.262, 1.150), 'badge': [side(.468, 1.004), side(.674, 1.004), side(.640, .952)], 'four': [side(-1.707, 1.026), side(-1.534, 1.026)],
    'crease': [side(x, float(F.crease_z(x))) for x in np.linspace(-1.80, .36, 40)],
    'belt_door': [side(x, 1.243) for x in np.linspace(-.56, .30, 12)],
    'grille': [[ahead(y, z) for y in np.linspace(-.60, .60, 61)] for z in np.linspace(.73, 1.11, 20)],
    'name': [ahead(y, 1.089) for y in np.linspace(.160, -.160, 17)], 'badge_front': [ahead(y, .967) for y in (.118, .355)],
    'wing_lamp': ahead(.7345, .925), 'latch': above(1.585, .640),
    'wiper': [[above(.505, .139), above(.400, .46)], [above(.505, -.484), above(.400, -.12)]],
    'blade': [[on((1.0, y, z), (-1, 0, 0)) for y, z in q] for q in (line((.289, 1.331), (.635, 1.333), 5), line((-.294, 1.332), (.047, 1.334), 5))],
    'cowl': [above(x, y) for x in (.478, .594) for y in (-.150, 0.)], 'bonnet_hinges': [above(.612, .300), above(.745, .285), above(.612, -.405), above(.745, -.408)],
    'bumpers': [above(.86, .30), above(.86, -.22)],
    'hatch_hinge': [behind(y, 1.735) for y in (.345, -.340)], 'rear_wiper': [behind(.060, 1.330), behind(-.172, 1.670)],
    'rear_blade': [behind(y, z) for y, z in line((-.02, 1.400), (-.185, 1.695), 5)],
    'gate_hinges': [behind(-.585, 1.092), behind(-.585, .815)], 'gate_handle': behind(.434, 1.085), 'gate_lock': behind(.492, .800),
    'og': [behind(.523, 1.176), behind(.412, 1.176)], 'antenna': above(.531, .687), 'stop': behind(0, 1.765),
}
(out / 'anchors.json').write_text(json.dumps(anchors, indent=1))

# Contact shadow: occupancy below the sills, blurred more the higher it sits.
G = .01
gx, gy = np.arange(-3.4, 3.4, G), np.arange(-1.8, 1.8, G)
shade = np.zeros((len(gy), len(gx)))
yy = gy[:, None]
for z in np.arange(.26, .9, .04):
    occ = (F.solid(gx[None, :], gy[:, None], z) < 0).astype(float)
    shade += gaussian_filter(occ, (z * .55 + .03) / G) * np.exp(-(z - .26) / .28) * .22
for sx in (1, -1):
    for sy in (1, -1):
        tyre = ((np.abs(gx[None, :] - F.AXLES[0 if sx > 0 else 1]) < .17) & (np.abs(gy[:, None] - sy * F.TRACK_Y[0 if sx > 0 else 1]) < .125)).astype(float)
        shade += gaussian_filter(tyre, .05 / G) * .9 + gaussian_filter(tyre, .016 / G) * .6
shade = np.clip(shade, 0, 1)
img = (255 * (1 - shade) ** 1.0).astype(np.uint8)
iio.imwrite(out / 'ground.png', img)
print('ground.png', img.shape)
