"""Polygonise the Maruti Suzuki Baleno field into named parts for BlenderCLI.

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

PAINT, TRIM, SEAL, CHROME, BLACK, GLASS, PANEL = range(7)      # PANEL: the charcoal plastic of the bumper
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
    ay = np.abs(y)
    front, back = x > .95, x < -1.0
    t = .0022
    lamp, tail = F.headlamp_sd(x, y, z), F.tail_sd(x, y, z)
    grille, band, intake, fog = F.grille_sd(y, z), F.band_sd(y, z), F.intake_sd(y, z), F.fog_sd(y, z)
    m[(ay > .60) & (x > 1.30) & (z < .80) & (np.abs(F.seam_front(x, z)) < t) & (lamp > 0)] = SEAL
    m[(ay > .60) & (x < -1.40) & (z < .90) & (np.abs(F.seam_rear(x, z)) < t) & (tail > 0)] = SEAL
    m[front & (band < .0015)] = PANEL
    m[front & (np.abs(lamp) < .0035)] = SEAL
    m[front & (z > F.BONNET_LOW + .03) & (lamp > 0) & (ay > .52) & (grille < .02) & (F.sd_poly(x, y, F._BONNET) > .001)] = SEAL        # the dark gap up to the bonnet
    m[back & (np.abs(tail) < .0014)] = SEAL
    m[F.side_cut(x, y, z, F.DLO) < .001] = DARK
    m[(F.garnish_sd(x, y, z) < .001)] = SEAL
    m[(x > .25) & (z > 1.03) & (F.screen_edge(x, y, z) < .10) & (F.screen_edge(x, y, z) > 0) & (F.side_cut(x, y, z, F.DLO) < .045) & (z < F.roof_line(x, ay)) & (x < .98) & (x > F.roof_front(y) + .004)] = DARK        # windscreen pillars
    m[F.screen_edge(x, y, z) < .001] = DARK        # printed black border of the bonded glass
    m[(F.screen_edge(x, y, z) < .001) & (x > 1.090 - .42 * y * y)] = SEAL
    m[F.backlight_edge(x, y, z) < .001] = DARK
    m[back & (z > 1.29) & (z < 1.43) & (x < -1.40) & (ay < .60) & (so > -.012) & F.under_lip(x, y, z) & (F.lower_outer(x, ay + .004, z) - F.lower_outer(x, ay - .004, z) < .0016)] = BLACK        # below the spoiler
    deep = so < -.0085
    m[front & deep & ((lamp < .006) | (grille < .006) | (intake < .008))] = BLACK
    m[front & (so < -.0015) & (lamp < .0010)] = BLACK
    m[front & (z > .72) & (so < -.0012) & (np.abs(F.bonnet_region(x, y, z)) < .007)] = SEAL        # the dark shut line
    m[front & (so < -.007) & (fog < .009)] = BLACK
    m[back & (so < -.003) & (tail < .004)] = BLACK
    m[front & (grille < .0050) & (so > -.012)] = BLACK
    m[(ay < .54) & (z > 1.38) & (np.abs(ay - F.gutter_y(x)) < .006) & (x < .36) & (x > -1.24)] = SEAL
    gap = (so < -.0014) & (so > -.012)            # shut lines read as thin dark lines, not as bright edges
    for ol in (F.FRONT_DOOR, F.REAR_DOOR):
        m[gap & (ay > .40) & (np.abs(F.rounded(x, z, *ol)) < .0055)] = SEAL
    m[gap & back & (np.abs(F.tailgate_region(x, y, z)) < .0055)] = SEAL
    m[F.wheelhouse(x, y, z) > -.007] = BLACK
    m[(z < .232) & (np.abs(x) < 1.0) & (ay < .80)] = BLACK
    rim = inner & ~(front & ((lamp < .008) | (grille < .008) | (intake < .010) | (fog < .010))) & ~(back & ((F.pocket_sd(y, z) < .010) | (F.pod_sd(y, z) < .008)))
    m[rim] = TRIM
    m[rim & (x > .95) & (z < 1.05)] = PAINT       # under the bonnet
    return m


ONLY = set(sys.argv[3].split(',')) if len(sys.argv) > 3 else None


def want(k):
    return ONLY is None or k in ONLY


box_lo, box_hi = (-1.95, -.91, .16), (2.11, .91, 1.56)
if want('body'):
    polygonise('Body', F.body, box_lo, box_hi, skin)

if want('lids'):
    polygonise('Bonnet', F.lid('Bonnet'), (.98, -.86, F.BONNET_LOW - .01), (2.08, .86, 1.12), skin)
    polygonise('Tailgate', F.lid('Tailgate'), (-1.95, -.68, F.GATE_LOW - .02), (-1.27, .68, 1.52), skin)

AMBER, CLEAR, RED, DARK = 7, 8, 9, 10


def tail_mat(x, y, z):
    """Dark lens with a bright red C round the clear centre, traced on frame 29."""
    m = np.full(x.shape, DARK)
    u, v, _ = F.shot(29, x, y, z)
    lens = F.tail_sd(x, y, z)
    loop = [(1050, 484), (1068, 474), (1175, 470), (1184, 487), (1110, 485), (1094, 492), (1092, 505), (1101, 520), (1102, 537), (1090, 541), (1077, 531), (1064, 510)]
    m[F.rounded(u, v, *F.outline(loop, 2.)) < 0] = RED
    foot = [(1103, 531), (1258, 528), (1247, 535), (1110, 540)]
    m[F.rounded(u, v, *F.outline(foot, 1.)) < 0] = RED
    for k in range(6):          # upright light bars in the lower wing
        w = u - (1118 + 16 * k) - (v - 526) * .5
        m[(np.abs(w) < 1.6) & (v > 517) & (v < 532)] = RED
    m[F.rounded(u, v, *F.outline(F.TAIL_CLEAR, 2.)) < 0] = CLEAR
    m[lens > -.0035] = DARK
    return m


def fixed_glass(x, y, z):
    g = np.maximum(F.windows(x, y, z) - .003, -1.30 - x)      # the rear window lifts with the tailgate
    for outline, sign in F.DOORS.values():
        g = np.maximum(g, F.GAP - F.door_region(x, y, z, outline, sign))
    return g


glass_mat = lambda x, y, z: np.full(x.shape, GLASS)
if want('glass'):
    patch('Glass', .0075, fixed_glass, (-1.27, -.80, .95), (1.25, .80, 1.50), glass_mat)
    patch('Tailgate glass', .0075, lambda x, y, z: F.backlight_cut(x, y, z) - .003, (-1.95, -.68, 1.06), (-1.27, .68, 1.43), glass_mat)
for name, (ol, sign) in F.DOORS.items():
    if not want(name[-2:]):
        continue
    xs = [p[0] for p in ol[0]]
    ylo, yhi = (.3, .91) if sign > 0 else (-.91, -.3)
    lo, hi = (min(xs) - .05, ylo, .24), (max(xs) + .05, yhi, 1.50)
    polygonise(name, F.door(name), lo, hi, skin)
    patch(name + ' glass', .0075, lambda x, y, z, o=ol, s=sign: np.maximum(
        F.side_windows(x, y, z) - .003, F.door_region(x, y, z, o, s) + F.GAP), lo, hi, glass_mat)

if want('lamps'):
    for s, sy in (('L', 1), ('R', -1)):
        ys = (.40, .90) if sy > 0 else (-.90, -.40)
        lo, hi = (1.45, ys[0], .56), (2.08, ys[1], 1.0)
        dark = lambda x, y, z: np.full(x.shape, GLASS)
        patch('Headlamp lens ' + s, .0005, lambda x, y, z: F.headlamp_sd(x, y, z) + .0025, lo, hi, dark)
        patch('Headlamp back ' + s, .0360, lambda x, y, z: F.headlamp_sd(x, y, z) + .0030, lo, hi, lambda x, y, z: np.full(x.shape, DARK))
        patch('Headlamp blade ' + s, .0080, F.blade_sd, lo, hi, lambda x, y, z: np.full(x.shape, CHROME))
        patch('Headlamp DRL ' + s, .0130, F.drl_sd, lo, hi, lambda x, y, z: np.full(x.shape, CLEAR))
        rl, rh = (-1.97, ys[0], .84), (-1.50, ys[1], 1.12)
        off = lambda x, y, z: np.abs(y) - F.gate_y(z)
        patch('Tail lamp ' + s, -.002, lambda x, y, z: np.maximum(F.tail_sd(x, y, z) + .0025, .0035 - off(x, y, z)), rl, rh, tail_mat)
        patch('Tail lamp gate ' + s, -.002, lambda x, y, z: np.maximum(F.tail_sd(x, y, z) + .0025, off(x, y, z) + .0035), (-1.97, .25 if sy > 0 else -.55, .84), (-1.50, .55 if sy > 0 else -.25, 1.12), tail_mat)
        patch('Reflector ' + s, .010, lambda x, y, z: F.reflector_sd(y, z) + .001, (-1.97, ys[0], .62), (-1.50, ys[1], .73), lambda x, y, z: np.full(x.shape, RED))
# Wheel: a machined face with five double openings, traced on the side-on frame about its hub. Local axes: u to the
# right as seen from outside, v up, w outwards along the axle.
PX = .002840
HUB = np.array([503., 728.])
_flip = lambda q: (np.array(q, float) - HUB) * (PX, -PX)
LOOP = _flip([(510, 763), (513, 755), (520, 751), (526, 755), (529, 766), (534, 792), (533, 798), (525, 800), (511, 802), (505, 799), (505, 790)])
ARM = _flip([(462, 790), (462, 781), (485, 767), (495, 752), (497, 742), (503, 735), (513, 741), (507, 758), (503, 770), (499, 788), (493, 795), (480, 799), (467, 794)])
HOLE = _flip([(469, 784), (475, 778), (498, 764), (499, 770), (492, 787), (482, 791), (471, 789)])


def wheel_plan(u, v, pts, grow=0.):
    d = None
    for k in range(5):
        c, s = np.cos(2 * np.pi * k / 5), np.sin(2 * np.pi * k / 5)
        q = F.rounded(u * c - v * s, u * s + v * c, *F.outline(pts, .004))
        d = q if d is None else np.minimum(d, q)
    return d + grow


def wheel(u, v, w):
    r = np.hypot(u, v)
    face = .0500 + .0120 * F.sstep(.04, .19, r) - .004 * F.sstep(.196, .214, r)
    loop, arm, hole = wheel_plan(u, v, LOOP), wheel_plan(u, v, ARM), wheel_plan(u, v, HOLE)
    down = face - w                                              # depth below the machined face
    dark = np.minimum(arm, r - .0560)
    top = np.minimum(np.maximum(-dark * .9, 0), .0065)             # the arms lie a step below it
    f = F.smax(top - down, down - (.030 - .010 * F.sstep(.05, .20, r)), .003) * .8
    f = F.smax(f, -(loop + np.clip(down, 0, .03) * .42), .0025)      # openings narrow as they go in
    f = F.smax(f, -(hole + np.clip(down - .0065, 0, .03) * .30), .0025)
    f = np.maximum(f, r - .2040)
    for a in range(4):
        c, s = np.cos(np.pi / 2 * a), np.sin(np.pi / 2 * a)
        bolt = np.hypot(u - .0505 * c, v - .0505 * s) - .0150
        f = F.smax(f, -np.maximum(bolt, down - .016), .002)
    return f


def wheel_mat(u, v, w):
    r = np.hypot(u, v)
    face = .0500 + .0120 * F.sstep(.04, .19, r) - .004 * F.sstep(.196, .214, r)
    m = np.full(u.shape, BLACK)
    bright = (np.minimum(wheel_plan(u, v, ARM), r - .0560) > .0008) & (wheel_plan(u, v, LOOP) > .0016) & (face - w < .0022)
    m[bright] = CHROME
    return m


if want('wheel'):
    keep, H = H, .0016
    polygonise('Wheel', wheel, (-.206, -.206, .015), (.206, .206, .066), wheel_mat)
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
ahead = lambda y, z: on((2.2, y, z), (-1, 0, 0))
behind = lambda y, z: on((-2.1, y, z), (1, 0, 0))
above = lambda x, y: on((x, y, 2.0), (0, 0, -1))


def px(frame, pts, depth=0.):
    """Points traced on a turntable frame, with skin normals, on the left side."""
    return [p.tolist() + normal(p) for p in F.lift(frame, pts, depth, O)]


def between(a, b, n):
    return [(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t) for t in np.linspace(0, 1, n)]


# Grille bars, traced nose on: the three bright lines and where each widens into a wedge at its outer end.
BARS = [([(960, 604), (1050, 603), (1110, 600)], [(1120, 595.5), (1172, 588)], [(1112, 601), (1166, 598.5)]),
        ([(960, 642.5), (1040, 641.5), (1090, 639)], [(1100, 635), (1151, 629.5)], [(1092, 640), (1146, 639)]),
        ([(960, 677.5), (1030, 677), (1070, 676)], [(1081, 671.5), (1129, 667.5)], [(1072, 677.5), (1123, 677.5)])]
TEETH = [[(975, 595), (992, 582.5), (1006, 582.5), (1001, 595)], [(1033, 595), (1051, 581), (1067, 581), (1062, 594)], [(1089, 593), (1109, 580), (1125, 579.5), (1121, 588)], [(1146, 585), (1163, 575.5), (1178, 574), (1174, 582)],
         [(1011, 632), (1040, 612.5), (1053, 612.5), (1044, 630)], [(1065, 632), (1096, 611), (1110, 611), (1098, 630)], [(1119, 627), (1148, 608), (1160, 607), (1150, 625)],
         [(996, 669), (1023, 651), (1035, 651), (1027, 668)], [(1048, 669), (1075, 650), (1087, 650), (1078, 667)], [(1098, 666), (1123, 649), (1136, 648), (1126, 664)]]
RAILS = [[(960, 598), (1050, 597), (1112, 594)], [(990, 636), (1050, 635.5), (1095, 634)], [(972, 672.5), (1040, 672), (1072, 671)]]

def belt():
    """The bright strip under the side glass: its two edges on the skin, one stretch for each door and one for the body."""
    low, up = (np.array(F.arc(e, 2.5)) for e in F.BELT)
    def even(e, n=1600):
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(e, axis=0), axis=1))]
        t = np.linspace(0, d[-1], n)
        return np.stack([np.interp(t, d, e[:, k]) for k in (0, 1)], 1)
    # Both edges share stations at the traced marks, so the strip never skews round the corner.
    def paired(marks):
        out = []
        for a, b in zip(marks[:-1], marks[1:]):
            c = np.array(F.arc(marks, 2.5))
            i, j = (int(np.argmin(np.linalg.norm(c - np.array(q), axis=1))) for q in (a, b))
            out.append(even(c[i:j + 1], 240))
        return np.concatenate(out)
    low, up = (F.lift(18, paired(e), 0., O) for e in F.BELT)
    parts = {}
    for name, ol in (('front', F.FRONT_DOOR), ('rear', F.REAR_DOOR), ('body', None)):
        cut = []
        for e in (low, up):
            d = [F.rounded(e[:, 0], e[:, 2], *o) for o in (F.FRONT_DOOR, F.REAR_DOOR)]
            keep = (F.rounded(e[:, 0], e[:, 2], *ol) < -.0035) if ol else (np.minimum(*d) > .0035) & (e[:, 0] < -.6)
            i = np.flatnonzero(keep)
            cut.append(e[np.linspace(i[0], i[-1], 90).round().astype(int)])
        parts[name] = [[p.tolist() + normal(p) for p in e] for e in cut]
    return parts


def flap():
    pts, r = F.FUEL
    c, h = np.mean(pts, 0), (np.max(pts, 0) - np.min(pts, 0)) / 2 + r
    t = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    sq = lambda v: np.sign(v) * np.abs(v) ** .30
    q = np.stack([c[0] + h[0] * sq(np.cos(t)), c[1] + h[1] * sq(np.sin(t))], 1)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[q, q[:1]], axis=0), axis=1))]
    u = np.linspace(0, d[-1], 96, endpoint=False)
    return [side(float(np.interp(a, d, np.r_[q[:, 0], q[0, 0]])), float(np.interp(a, d, np.r_[q[:, 1], q[0, 1]]))) for a in u]


anchors = {
    'belt': belt(), 'flap': flap(),
    'teeth': [px(0, t) for t in TEETH], 'rails': [px(0, t) for t in RAILS],
    'radar': px(0, [(960, 607), (997, 607), (989, 634), (960, 634)]), 'camera': px(0, [(960, 656)])[0],
    'ties': [ahead(y, z) for y in (.10, .20, .29) for z in (.335, .435)],
    'handle_front': side(*F.HANDLES[0]), 'handle_rear': side(*F.HANDLES[1]), 'lock': side(-.165, .905),
    'hinge_front': side(.838, .72), 'hinge_rear': side(-.215, .72),
    'mirror': side(.690, 1.000), 'badge': ahead(0, .845), 'plate_front': ahead(0, .420), 'plate_rear': behind(0, .610),
    'badge_rear': px(29, [(1368, 505)])[0], 'name': px(29, between((1206, 502.5), (1267, 502), 13)), 'gate_button': behind(0, 1.055), 'stop': px(36, [(960, 350)])[0],
    'wiper': [[above(1.070, .10), above(.985, -.19)], [above(1.020, .520), above(.985, .27)]],
    'blade': [[above(x, y) for x, y in zip(np.linspace(a, b, 5), np.linspace(c, d, 5))] for a, b, c, d in ((1.020, .895, .02, -.545), (.945, 1.035, .540, .13))],
    'rear_wiper': [behind(0, 1.130), behind(.18, 1.140)], 'rear_blade': [behind(y, z) for y, z in zip(np.linspace(.04, .36, 5), np.linspace(1.150, 1.140, 5))],
    'fog_front': px(0, [F.FOG_AT])[0], 'projector': px(7, [F.PROJECTOR], .030)[0], 'flasher': px(7, [F.FLASHER], .026)[0],
    'cells': [[px(7, between(c[0], c[3], 7), .014), px(7, between(c[1], c[2], 7), .014)] for c in F.CELLS],
    'fog_brow': px(0, [(1196, 716), (1214, 712), (1238, 709), (1250, 712), (1262, 725), (1270, 737)]),
    'garnish': px(18, between((551, 488.5), (616, 484.5), 14)),
    'grille': [[ahead(y, z) for y in np.linspace(-.66, .66, 133)] for z in np.linspace(.28, .82, 28)],
    'bars': [{'line': px(0, a), 'top': px(0, b), 'low': px(0, c)} for a, b, c in BARS],
    'grille_rim': [ahead(*p) for p in F.outline_points(F.GRILLE_YZ, r=.004)],
    'intake_rim': [ahead(*p) for p in F.outline_points(F.INTAKE_YZ, r=.008)],
    'sensors': [px(29, [(1161, 656)])[0], px(29, [(1265, 612)])[0]],
    'antenna': above(-.985, 0),
}
(out / 'anchors.json').write_text(json.dumps(anchors, indent=1))

# Contact shadow: occupancy below the sills, blurred more the higher it sits.
G = .01
gx, gy = np.arange(-3.4, 3.4, G), np.arange(-1.8, 1.8, G)
shade = np.zeros((len(gy), len(gx)))
yy = gy[:, None]
for z in np.arange(.22, .9, .04):
    occ = (F.solid(gx[None, :], gy[:, None], z) < 0).astype(float)
    shade += gaussian_filter(occ, (z * .55 + .03) / G) * np.exp(-(z - .22) / .28) * .22
for sx in (1, -1):
    for sy in (1, -1):
        tyre = ((np.abs(gx[None, :] - F.AXLES[0 if sx > 0 else 1]) < .15) & (np.abs(gy[:, None] - sy * F.TRACK_Y[0 if sx > 0 else 1]) < .092)).astype(float)
        shade += gaussian_filter(tyre, .05 / G) * .9 + gaussian_filter(tyre, .016 / G) * .6
shade = np.clip(shade, 0, 1)
img = (255 * (1 - shade) ** 1.0).astype(np.uint8)
iio.imwrite(out / 'ground.png', img)
print('ground.png', img.shape)
