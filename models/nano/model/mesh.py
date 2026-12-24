"""Polygonise the Tata Nano field into named parts for BlenderCLI.

python3 mesh.py OUT_DIR [voxel_m]

Writes one .npz per part (vertices, faces, per-vertex material ids), an
anchors.json of surface points used to place trim, and ground.png, a soft
contact shadow derived from the same field.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes
import imageio.v3 as iio

import field as F

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
H = float(sys.argv[2]) if len(sys.argv) > 2 else .005

PAINT, TRIM, SEAL, CHROME, BLACK, GLASS, ROOF = range(7)


def sample(fn, lo, hi):
    xs, ys, zs = (np.arange(a, b + H, H) for a, b in zip(lo, hi))
    vol = np.empty((len(xs), len(ys), len(zs)), np.float32)
    Y, Z = ys[None, :, None], zs[None, None, :]
    for i in range(0, len(xs), 24):
        X = xs[i:i + 24, None, None]
        vol[i:i + 24] = fn(X, Y, Z)
    return vol, np.array([xs[0], ys[0], zs[0]])


def chunked(fn, p, n=200000):
    return np.concatenate([fn(p[i:i + n, 0], p[i:i + n, 1], p[i:i + n, 2]) for i in range(0, len(p), n)])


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


def sheet(name, region, lo, hi):
    """Glass as one smooth sheet: the mid-shell iso-surface clipped to the openings."""
    t = time.time()
    fn = lambda x, y, z: F.outer(x, y, z) + .0075
    vol, origin = sample(fn, lo, hi)
    v, f, _, _ = marching_cubes(vol, 0, spacing=(H, H, H), gradient_direction='ascent')
    v = (v + origin).astype(np.float32)
    f = f[:, ::-1].copy()  # skimage winds clockwise; glTF expects outward, counter-clockwise faces
    c = v[f].mean(1)
    keep = region(c[:, 0], c[:, 1], c[:, 2]) < 0
    f = f[keep]
    used, f = np.unique(f, return_inverse=True)
    v, f = v[used], f.reshape(-1, 3)
    np.savez_compressed(out / f'{name}.npz', v=v, f=f.astype(np.int32), m=np.full(len(v), GLASS, np.uint8),
                        fm=np.full(len(f), GLASS, np.uint8), n=normals(fn, v))
    print(f'{name}: {len(v)} verts {len(f)} tris {time.time() - t:.1f}s', flush=True)


def patch(name, offset, region, lo, hi, classify):
    """A lens lying on the uncut skin: the iso-surface `offset` below it, cut cleanly to a region."""
    t = time.time()
    fn = lambda x, y, z: F.outer(x, y, z) + offset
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
    e = .003
    g = np.stack([F.outer(x + e, y, z) - F.outer(x - e, y, z),
                  F.outer(x, y + e, z) - F.outer(x, y - e, z),
                  F.outer(x, y, z + e) - F.outer(x, y, z - e)])
    g /= np.linalg.norm(g, axis=0) + 1e-12
    ay = np.abs(y)
    m[(z > 1.45) & (ay < F.gutter_y(x)) & (x < F.roof_front(y)) & (x > -1.05)] = ROOF
    t = .0038
    # Bonnet: across the front over the bumper, up round the lamps, then to the screen pillars.
    front = x > 1.0
    wing = (np.abs((z - 1.061) - (ay - .603) * -.70) < t) & (ay > .598) & (ay < .675) & (z > 1.0) & (x > .97)
    lampgap = np.abs(F.headlamp_sd(y, z)) < .0045
    bump = (ay > .597) & (z > .50) & (z < .806) & (np.abs(x - F.seam_front(z)) < t)
    m[front & (bump | lampgap)] = SEAL
    m[(x > .95) & wing] = SEAL
    # Tailgate and rear bumper.
    back = x < -1.0
    gate = (np.abs(z - .757) < t) & (ay < .603)
    edge = (np.abs(ay - F.tail_y(z)) < t) & (z > .757) & (z < 1.50)
    bumpr = (ay > .60) & (z > .50) & (z < .839) & (np.abs(x - F.seam_rear(z)) < t * .8)
    m[back & (gate | edge | bumpr)] = SEAL
    m[back & (np.abs(F.tail_sd(x, y, z)) < .003)] = SEAL
    # Everything inside the side glass outline is black: frames, B-pillar and seals.
    dlo = F.side_cut(x, y, z, F.DLO)
    m[dlo < .0015 + .0085 * F.sstep(.01, .05, z - F.belt_z(x))] = SEAL
    m[F.side_cut(x, y, z, F.VENT) < .001] = BLACK
    m[F.screen_edge(x, y, z) < .001] = SEAL
    m[F.backlight_edge(x, y, z) < .001] = SEAL
    # Dark recesses.
    deep = so < -.0085
    m[front & deep & ((F.headlamp_sd(y, z) < .006) | (F.grille_sd(y, z) < .006) | (F.fog_sd(y, z) < .006))] = BLACK
    m[back & deep & ((F.tail_sd(x, y, z) < .006) | (F.slats_sd(y, z) < .008))] = BLACK
    m[back & (so < -.016) & (F.recess_sd(y, z) < .008)] = BLACK
    # Black chin under the front bumper.
    m[(x > 1.2) & (z < .232 - .02 * (ay / .6) ** 2)] = BLACK
    joint = (z > 1.45) & (np.abs(ay - F.gutter_y(x)) < .0045) & (x < F.roof_front(y)) & (x > -1.04)
    m[joint] = SEAL
    m[F.wheelhouse(x, y, z) > -.009] = BLACK
    rim = inner & ~(front & ((F.grille_sd(y, z) < .006) | (F.fog_sd(y, z) < .006))) & ~(back & ((F.slats_sd(y, z) < .008) | (F.recess_sd(y, z) < .008)))
    m[rim] = TRIM
    m[rim & (x > .99) & (z < 1.03)] = PAINT       # under the bonnet
    return m


ONLY = set(sys.argv[3].split(',')) if len(sys.argv) > 3 else None


def want(k):
    return ONLY is None or k in ONLY


box_lo, box_hi = (-1.56, -.79, .16), (1.64, .79, 1.68)
if want('body'):
    polygonise('Body', F.body, box_lo, box_hi, skin)

if want('lids'):
    polygonise('Bonnet', F.lid('Bonnet'), (.98, -.66, .60), (1.62, .66, 1.14), skin)

AMBER, CLEAR, RED, DARK = 7, 8, 9, 10


def headlamp_mat(x, y, z):
    ay = np.abs(y)
    m = np.full(x.shape, CLEAR)
    m[z > F.amber_z(ay)] = AMBER
    return m


def tail_mat(x, y, z):
    ay = np.abs(y)
    m = np.full(x.shape, RED)
    m[(z < 1.067) & (z > .880 + .9 * np.maximum(ay - .592, 0))] = CLEAR
    return m


def fixed_glass(x, y, z):
    g = F.windows(x, y, z) - .003
    for outline, sign in F.DOORS.values():
        g = np.maximum(g, F.GAP - F.door_region(x, y, z, outline, sign))
    return g


glass_mat = lambda x, y, z: np.full(x.shape, GLASS)
if want('glass'):
    patch('Glass', .0075, fixed_glass, (-1.50, -.76, .90), (1.25, .76, 1.60), glass_mat)
for name, (ol, sign) in F.DOORS.items():
    if not want(name[-2:]):
        continue
    xs = [p[0] for p in ol[0]]
    ylo, yhi = (.3, .79) if sign > 0 else (-.79, -.3)
    lo, hi = (min(xs) - .05, ylo, .3), (max(xs) + .05, yhi, 1.64)
    polygonise(name, F.door(name), lo, hi, skin)
    patch(name + ' glass', .0075, lambda x, y, z, o=ol, s=sign: np.maximum(
        F.windows(x, y, z) - .003, F.door_region(x, y, z, o, s) + F.GAP), lo, hi, glass_mat)

if want('lamps'):
    for s, sy in (('L', 1), ('R', -1)):
        ys = (.33, .66) if sy > 0 else (-.66, -.33)
        lo, hi = (1.0, ys[0], .67), (1.50, ys[1], 1.05)
        patch('Headlamp lens ' + s, .0005, lambda x, y, z: F.headlamp_sd(y, z) + .0035, lo, hi, lambda x, y, z: np.full(x.shape, GLASS))
        patch('Headlamp back ' + s, .0095, lambda x, y, z: F.headlamp_sd(y, z) + .0040, lo, hi, headlamp_mat)
        ys = (.44, .70) if sy > 0 else (-.70, -.44)
        patch('Tail lamp ' + s, -.002, lambda x, y, z: F.tail_sd(x, y, z) + .0035, (-1.40, ys[0], .74), (-1.10, ys[1], 1.36), tail_mat)
        ys = (.44, .65) if sy > 0 else (-.65, -.44)
        patch('Fog lens ' + s, .004, lambda x, y, z: F.fog_sd(y, z) + .003, (1.38, ys[0], .33), (1.56, ys[1], .44), lambda x, y, z: np.full(x.shape, GLASS))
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
behind = lambda y, z: on((-2.0, y, z), (1, 0, 0))
above = lambda x, y: on((x, y, 2.0), (0, 0, -1))
anchors = {
    'bonnet_hinge': above(F.cowl_x(0) + .010, 0),
    'handle_front': side(.008, .899), 'handle_rear': side(-.888, .979), 'lock': side(-.067, .830),
    'hinge_front': side(.738, .62), 'hinge_rear': side(-.128, .62), 'marker': side(.870, .848),
    'mirror': side(.735, 1.030), 'badge': ahead(0, .805), 'plate_front': ahead(0, .499), 'plate_rear': behind(0, .545),
    'badge_rear': behind(0, 1.060), 'tata': behind(0, .990), 'nano': behind(-.500, .862), 'lx': behind(-.52, .822), 'fog_rear': behind(0, .428),
    'wiper': [above(1.150, -.290), above(.955, .063)],
    'blade': [above(x, y) for x, y in ((1.012, -.140), (.985, .02), (.957, .20), (.935, .35), (.921, .483))],
    'vent': [[side(float(np.interp(t, (0, .28, .70, 1), xs)), float(np.interp(t, (0, .28, .70, 1), zs))) for t in np.linspace(0, 1, 15)]
             for xs, zs in (((-.608, -.686, -.780, -.864), (.402, .492, .615, .708)), ((-.638, -.704, -.798, -.884), (.386, .456, .592, .704)))],
    'slats': [[behind(y, z + (.075 * (1 - F.sstep(.055, .105, abs(y))) if low else 0)) for y in np.linspace(-.505, .505, 81)] for z, low in ((.352, 0), (.308, 1))],
    'grille': [[ahead(y, z0 - q * y * y) for y in np.linspace(-e, e, 61)] for z0, q, e in ((F.GRILLE_BARS[0], .16, .445), (F.GRILLE_BARS[1], .10, .492))],
    'grille_posts': [[ahead(y, .392 - .15 * y * y), ahead(y, .352 - .16 * y * y)] for y in (-.205, 0, .205)],
    'fog_front': ahead(.548, .388),
    'lamp_bowl': [ahead(.470, .800), ahead(.535, .905)],
    'belt': [[side(x, F.belt_z(x) + .012) for x in np.linspace(a, b, 24)] for a, b in ((.690, -.120), (-.142, -.975))],
    'recess': [[behind(y, z) for y in np.linspace(-.50, .50, 41)] for z in np.linspace(.46, .63, 9)],
    'roof_rear': [above(-1.040, y) for y in np.linspace(-.46, .46, 41)],
}
(out / 'anchors.json').write_text(json.dumps(anchors, indent=1))

# Contact shadow: occupancy below the sills, blurred more the higher it sits.
G = .01
gx, gy = np.arange(-3.2, 3.2, G), np.arange(-1.6, 1.6, G)
shade = np.zeros((len(gy), len(gx)))
yy = gy[:, None]
for z in np.arange(.22, .9, .04):
    occ = (F.solid(gx[None, :], gy[:, None], z) < 0).astype(float)
    shade += gaussian_filter(occ, (z * .55 + .03) / G) * np.exp(-(z - .22) / .28) * .22
for sx in (1, -1):
    for sy in (1, -1):
        tyre = ((np.abs(gx[None, :] - F.AXLES[0 if sx > 0 else 1]) < .15) & (np.abs(gy[:, None] - sy * F.TRACK_Y[0 if sx > 0 else 1]) < .068)).astype(float)
        shade += gaussian_filter(tyre, .05 / G) * .9 + gaussian_filter(tyre, .016 / G) * .6
shade = np.clip(shade, 0, 1)
img = (255 * (1 - shade) ** 1.0).astype(np.uint8)
iio.imwrite(out / 'ground.png', img)
print('ground.png', img.shape)
