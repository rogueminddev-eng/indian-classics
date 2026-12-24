"""Polygonise the Maruti Omni field into named parts for BlenderCLI.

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
AMBER, CLEAR, RED, DARK = 7, 8, 9, 10
SURROUND, BUMPER = 12, 13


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


def patch(name, offset, region, lo, hi, classify, base=F.outer):
    """A lens lying on the uncut skin: the iso-surface `offset` below it, cut cleanly to a region."""
    t = time.time()
    fn = lambda x, y, z: base(x, y, z) + offset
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
    front, back = x > 1.1, x < -1.1
    t = .0034
    # The roof can be painted separately, above the drip channel.
    m[(z > 1.548 + .010 * np.clip(x, -1.2, 0) - .030 * F.sstep(-.9, -1.25, x)) & (x < 1.16 - .12 * (ay / .5) ** 2) & (F.screen_edge(x, y, z) > .010) & (F.backlight_edge(x, y, z) > .03)] = ROOF
    # Front moulding, grille opening and lamp wells.
    face = np.maximum(F.face_sd(y, z), 1.500 - x)
    m[front & (np.abs(face) < .002)] = SEAL
    m[front & (face <= -.002)] = SURROUND
    m[front & (F.opening_sd(y, z) < -.003) & (so < -.004)] = PAINT
    m[front & (F.headlamp_sd(y, z) < .004) & (so < -.010)] = BLACK
    # Black tail lamp wells.
    m[F.tail_sd(x, y, z) < .003] = BLACK
    m[(F.sd_poly(x, z, F.RAIL) < .001) & (ay > .5)] = BLACK
    m[F.window_edges(x, y, z) < .001] = SEAL
    m[F.screen_edge(x, y, z) < .001] = SEAL
    m[F.backlight_edge(x, y, z) < .001] = SEAL
    m[F.wheelhouse(x, y, z) > -.007] = BLACK
    m[inner] = TRIM
    m[inner & (x < -1.15) & (F.tailgate_region(x, y, z) < .05)] = PAINT
    return m


ONLY = set(sys.argv[3].split(',')) if len(sys.argv) > 3 else None


def want(k):
    return ONLY is None or k in ONLY


box_lo, box_hi = (-1.52, -.76, .25), (1.70, .76, 1.68)
if want('body'):
    polygonise('Body', F.body, box_lo, box_hi, skin)
if want('bumpers'):
    plastic = lambda x, y, z: np.full(x.shape, BUMPER)
    polygonise('Bumper front', F.bumper_front_cut, (1.44, -.76, .28), (1.79, .76, .62), plastic)
    polygonise('Bumper rear', F.bumper_rear, (-1.65, -.74, .30), (-1.25, .74, .50), plastic)


def lamp_mat(x, y, z):
    return np.full(x.shape, CLEAR)


def tail_mat(x, y, z):
    """Black cap, two red sections and a clear reversing lens, with thin dividers."""
    m = np.full(x.shape, RED)
    m[z > .795] = BLACK
    m[z < .628] = 14
    m[(np.abs(z - .690) < .0025) | (np.abs(z - .628) < .0035) | (z < .572)] = BLACK
    m[np.abs(y) < F.TAIL_Y + .010] = BLACK
    return m


def fixed_glass(x, y, z):
    g = F.windows(x, y, z) - .003
    for outline, sign in F.DOORS.values():
        g = np.maximum(g, F.GAP - F.door_region(x, y, z, outline, sign))
    return np.maximum(g, F.LID_GAP - F.tailgate_region(x, y, z))


glass_mat = lambda x, y, z: np.full(x.shape, GLASS)
if want('glass'):
    patch('Glass', .0075, fixed_glass, (-1.50, -.72, .98), (1.55, .72, 1.60), glass_mat)
if want('lids'):
    polygonise('Tailgate', F.lid('Tailgate'), (-1.56, -.64, .42), (-1.18, .64, 1.60), skin)
    patch('Tailgate glass', .0075, lambda x, y, z: np.maximum(F.windows(x, y, z) - .003, F.tailgate_region(x, y, z) + F.LID_GAP),
          (-1.56, -.64, .98), (-1.18, .64, 1.60), glass_mat)
for name, (ol, sign) in F.DOORS.items():
    if not want(name[-2:]):
        continue
    xs = [p[0] for p in ol[0]]
    ylo, yhi = (.34, .74) if sign > 0 else (-.74, -.34)
    lo, hi = (min(xs) - .05, ylo, .3), (max(xs) + .05, yhi, 1.62)
    polygonise(name, F.door(name), lo, hi, skin)
    patch(name + ' glass', .0075, lambda x, y, z, o=ol, s=sign: np.maximum(
        F.windows(x, y, z) - .003, F.door_region(x, y, z, o, s) + F.GAP), lo, hi, glass_mat)

if want('lamps'):
    for s, sy in (('L', 1), ('R', -1)):
        side_box = lambda a, b: (a, b) if sy > 0 else (-b, -a)
        ys = side_box(.36, .66)
        lo, hi = (1.45, ys[0], .70), (1.68, ys[1], .88)
        patch('Headlamp lens ' + s, .002, lambda x, y, z: F.headlamp_sd(y, z) + .002, lo, hi, glass_mat)
        patch('Headlamp back ' + s, .017, lambda x, y, z: F.headlamp_sd(y, z) + .001, lo, hi, lamp_mat)
        ys = side_box(.54, .72)
        patch('Tail lamp ' + s, -.002, lambda x, y, z: F.tail_sd(x, y, z) + .0025, (-1.50, ys[0], .54), (-1.36, ys[1], .87), tail_mat)
        ys = side_box(.40, .66)
        patch('Indicator ' + s, .001, lambda x, y, z: F.indicator_sd(y, z) + .0025, (1.60, ys[0], .41), (1.78, ys[1], .53),
              lambda x, y, z: np.full(x.shape, AMBER), base=F.bumper_front)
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
def bump(y, z, fn, d):
    p = F.surface(fn, (2.2 * d, y, z), (-d, 0, 0), length=1.2, steps=240)
    return [float(v) for v in p] + normal(p, fn)


anchors = {
    'tailgate_hinge': behind(0, 1.546),
    'handle_front': side(.593, .944), 'handle_rear': side(.232, .876), 'lock': side(.546, .876),
    'hinge_front': side(1.462, .72), 'marker': side(.386, 1.434),
    'mirror': side(1.250, 1.085), 'badge': ahead(0, .803), 'plate_front': bump(0, .458, F.bumper_front, 1), 'plate_rear': behind(0, .676),
    'maruti': behind(-.470, .806), 'omni': behind(.440, .808), 'gate_lock': behind(0, .856), 'fuel': side(-1.313, .463), 'dot': side(1.266, 1.242),
    'wiper': [ahead(-.515, 1.078), ahead(.009, 1.083)],
    'blade': [[ahead(y, z) for y, z in l] for l in (((-.385, 1.118), (-.26, 1.131), (-.10, 1.138), (.070, 1.140)), ((.135, 1.122), (.28, 1.135), (.45, 1.140), (.590, 1.140)))],
    'grille': [[ahead(y, z + .010 * (y / .28) ** 2 * k) for y in np.linspace(-e, e, 41)] for z, e, k in ((.806, .284, 0),)],
    'gate_bar': [behind(y, .808) for y in np.linspace(-.305, .305, 31)],
    'rail': [side(x, .834) for x in np.linspace(-1.395, -.562, 30)],
    'drip': [[side(x, 1.5545 + .010 * min(x, 0) - .030 * float(F.sstep(-.9, -1.25, x))) for x in np.linspace(-1.235, 1.02, 50)]],
    'bowl': ahead(.508, .790),
    'divider': [side(-.12, z) for z in np.linspace(1.070, 1.476, 12)],
    'flutes': [[ahead(y, z) for z in (.748, .775, .81, .838)] for y in (.418, .434, .568, .584, .600)],
    'repeater': side(1.36, .80),
}
(out / 'anchors.json').write_text(json.dumps(anchors, indent=1))

# Contact shadow: occupancy below the sills, blurred more the higher it sits.
G = .01
gx, gy = np.arange(-3.2, 3.2, G), np.arange(-1.6, 1.6, G)
shade = np.zeros((len(gy), len(gx)))
yy = gy[:, None]
for z in np.arange(.30, .9, .04):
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
