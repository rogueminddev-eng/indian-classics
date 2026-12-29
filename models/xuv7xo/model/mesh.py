"""Polygonise the Mahindra XUV 7XO field into named parts for BlenderCLI.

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

PAINT, TRIM, SEAL, CHROME, BLACK, GLASS, PANEL = range(7)      # PANEL: the charcoal plastic of the cladding
SILVER, GLOSS, DUSK, GREY = 12, 13, 14, 15      # skid plates; gloss black; the darkened bright bar over the grille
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
    fn = lambda x, y, z: F.outer(x, y, z) + (offset(z) if callable(offset) else offset)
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


CORNER_WING = F.yz_px(F._f((150, 1352), (365, 1374), (262, 1396), (150, 1444)))
FIN = F._r((330, -30), (489, 6), (521, 44), (442, 108), (396, 160), (372, 110))


def skin(x, y, z):
    m = np.full(x.shape, PAINT)
    so = F.outer(x, y, z)
    inner = so < -F.SHELL * .5 - .006
    ay = np.abs(y)
    front, back = x > .95, x < -1.0
    t = .0020
    lamp, tail = F.headlamp_sd(x, y, z), F.tail_sd(x, y, z)
    grille, band, intake, fog = F.grille_sd(y, z), F.band_sd(y, z), F.intake_sd(y, z), F.fogbox_sd(y, z)
    clad = F.cladding_sd(x, y, z)
    m[(ay > .60) & (x > 1.30) & (z < .93) & (np.abs(F.seam_front(x, z)) < t) & (lamp > 0)] = SEAL
    m[(ay > .60) & (x < -1.60) & (z < .97) & (F.seam_rear(x, z) < t) & (tail > 0)] = SEAL
    m[F.garnish_sd(x, y, z) < .0008] = GLOSS
    m[(clad < 0) | ((x > 1.4) & (z < .345))] = PANEL
    m[front & (band < .0010)] = PANEL
    m[front & (F.lip_sd(y, z) < 0)] = SILVER
    m[front & (F.poly_yz(CORNER_WING, .001)(y, z) < 0)] = SILVER
    m[front & (fog < .0005)] = SILVER
    m[front & (np.abs(fog) < .0055) & (ay < .72)] = SEAL
    m[front & (intake < .0085) & (intake > -.0055)] = SEAL            # narrow dark borders, where the sunken parts begin
    m[front & (np.abs(grille) < .0042) & (lamp > .003)] = SEAL
    m[front & (x > 1.6) & (F.topbar_sd(y, z) < 0) & (z > .90)] = DUSK
    m[front & (np.abs(lamp) < .0045)] = SEAL
    if np.max(x) > 2.:
        m[(x > 2.0) & (z > .90) & (ay < .66) & (F.bonnet_region(x, y, z) > .001) & (lamp > 0) & (F.topbar_sd(y, z) > 0) & (F.topbar_sd(y, z) < .03) & (z > np.where(ay > .50, .912, .938))] = SEAL      # no painted sliver between the bonnet and the bar
    m[back & (np.abs(tail) < .0014)] = SEAL
    dlo = F.side_cut(x, y, z, F.DLO)
    m[dlo < .0045] = SEAL                    # a dark strip hides the step round the side glass
    m[dlo < -.0030] = GLOSS
    m[(dlo < 0) & (np.abs(F.side_windows(x, y, z)) < .0050)] = SEAL
    screen = F.screen_edge(x, y, z)
    m[screen < .001] = DARK                  # printed black border of the bonded glass
    m[(screen < .001) & (x > 1.012 - .08 * y * y)] = SEAL
    m[F.sunroof_sd(x, y, z) < .001] = GLOSS
    if np.min(x) < -1.6:
        gate = F.tailgate_region(x, y, z) < .001
        m[gate & (z > F.PANEL_LOW) & (z < F.BACK_LOW + .02)] = GLOSS
        pane = F.backlight_edge(x, y, z)
        m[pane < .0035] = SEAL
        m[pane < -.0035] = GLOSS
        m[(x < -1.72) & (z > 1.40) & (ay > .30) & (F.shot_sd('C', x, y, z, FIN, .5) < 0)] = GLOSS
        m[back & (F.skid_sd(y, z) < 0)] = SILVER
        br = F.bracket_sd(y, z)
        m[back & (br < .0025)] = SEAL
        m[back & (br < -.0025)] = SILVER
        m[(x < -1.88) & (z > F.BACK_LOW - .01) & (z < 1.585) & (ay > .42) & (so < .001)] = GLOSS       # the cut edges beside the rear window
        m[back & (F.hex_sd(y, z) < .002)] = BLACK
        m[back & (F.skid_panel(y, z) < 0)] = GREY
    deep = so < -.0085
    m[front & deep & ((lamp < .006) | (grille < .006) | (intake < .008))] = BLACK
    m[front & (so < -.0015) & (lamp < .0010)] = BLACK
    m[front & (z > .80) & (so < -.0012) & (np.abs(F.bonnet_region(x, y, z)) < .0042)] = SEAL        # the dark shut line
    m[back & (so < -.003) & (tail < .004)] = BLACK
    m[front & (grille < -.0042) & (so > -.012)] = GLOSS
    gap = (so < -.0006) & (so > -.022)            # shut lines read as thin dark lines, not as bright edges
    for ol in (F.FRONT_DOOR, F.REAR_DOOR):
        m[gap & (ay > .40) & (np.abs(F.rounded(x, z, *ol)) < .0036)] = SEAL
    m[gap & back & (np.abs(F.tailgate_region(x, y, z)) < np.where(z > F.BACK_LOW, .0055, .0032))] = SEAL
    m[F.wheelhouse(x, y, z) > -.006] = BLACK
    m[(z < F.floor_z(x) + .010) & (ay < .86)] = BLACK
    rim = inner & ~(front & ((lamp < .008) | (grille < .008) | (intake < .010) | (fog < .010)))
    m[rim] = TRIM
    m[rim & (x > 1.02) & (z < 1.16)] = PAINT       # under the bonnet
    return m


ONLY = set(sys.argv[3].split(',')) if len(sys.argv) > 3 else None


def want(k):
    return ONLY is None or k in ONLY


box_lo, box_hi = (-2.50, -.99, .20), (2.33, .99, 1.80)
if want('body'):
    polygonise('Body', F.body, box_lo, box_hi, skin)

if want('lids'):
    polygonise('Bonnet', F.lid('Bonnet'), (1.0, -.86, F.BONNET_LOW - .01), (2.23, .86, 1.22), skin)
    polygonise('Tailgate', F.lid('Tailgate'), (-2.42, -.73, F.GATE_LOW - .03), (-1.77, .73, 1.77), skin)

AMBER, CLEAR, RED, DARK = 7, 8, 9, 10


def tail_mat(x, y, z):
    """Two red bars across, a broad red arrow foot on the wing, and honeycomb cells between, as on the maker's close-up."""
    m = np.full(x.shape, DARK)
    u, v, _ = F.shot('C', x, y, z)
    u, v = (u - 690) * 2.6, (v - 520) * 2.6
    lens = F.tail_sd(x, y, z)
    inside = lambda pts, r=1.: F.rounded(u, v, *F.outline(pts, r)) < 0
    p, q = 25., 15.                                      # spacing of the cells across and down
    row = np.round((v - 392) / q)
    a = np.abs((u - 9.0 * np.sin(row * 0) + (row % 2) * p / 2 + p / 2) % p - p / 2) / p
    b = np.abs(v - 392 - row * q) / q
    cell = (b < .39) & (a + b * .55 < .46)
    m[cell & inside([(420, 396), (478, 396), (478, 460), (425, 492), (388, 520), (372, 520)])] = CLEAR
    m[cell & inside([(500, 392), (700, 392), (640, 432), (590, 452), (500, 462)])] = CLEAR
    m[inside([(400, 376), (415, 351), (490, 348), (650, 356), (735, 364), (722, 372), (520, 367), (432, 368), (424, 384), (396, 386)])] = RED
    m[inside([(390, 392), (398, 384), (520, 379), (700, 380), (688, 389), (520, 388), (392, 396)], .4)] = RED
    m[inside([(307, 552), (380, 401), (418, 400), (362, 520), (388, 526), (376, 556)])] = RED
    m[lens > -.0035] = DARK
    return m


def fixed_glass(x, y, z):
    g = np.maximum(F.windows(x, y, z) - .003, F.GATE_X - x)      # the rear window lifts with the tailgate
    for outline, sign in F.DOORS.values():
        g = np.maximum(g, F.GAP - F.door_region(x, y, z, outline, sign))
    return g


glass_mat = lambda x, y, z: np.full(x.shape, GLASS)
if want('glass'):
    patch('Glass', .0075, fixed_glass, (-1.90, -.90, 1.05), (1.10, .90, 1.72), glass_mat)
    patch('Tailgate glass', lambda z: .0045 + F.glass_step(z), lambda x, y, z: F.backlight_cut(x, y, z) - .003, (-2.25, -.72, 1.22), (-1.80, .72, 1.66), glass_mat)
for name, (ol, sign) in F.DOORS.items():
    if not want(name[-2:]):
        continue
    xs = [p[0] for p in ol[0]]
    ylo, yhi = (.36, .99) if sign > 0 else (-.99, -.36)
    lo, hi = (min(xs) - .05, ylo, .27), (max(xs) + .05, yhi, 1.74)
    polygonise(name, F.door(name), lo, hi, skin)
    patch(name + ' glass', .0075, lambda x, y, z, o=ol, s=sign: np.maximum(
        F.side_windows(x, y, z) - .003, F.door_region(x, y, z, o, s) + F.GAP), lo, hi, glass_mat)

if want('lamps'):
    for s, sy in (('L', 1), ('R', -1)):
        span = lambda a, b: (a, b) if sy > 0 else (-b, -a)
        ys = span(.40, .92)
        lo, hi = (1.55, ys[0], .63), (2.28, ys[1], 1.04)
        flat = lambda k: (lambda x, y, z: np.full(x.shape, k))

        def cells(x, y, z):
            """Small louvred reflectors in the lamp's lower corner, in slanting rows."""
            u, v, _ = F.shot('G', x, y, z)
            p, q = u * .94 + v * .34, v * .94 - u * .34
            row = np.floor(q / 9.)
            m = np.full(x.shape, DARK)
            m[((q / 9.) % 1 > .24) & (((p + (row % 2) * 6.) / 12.) % 1 > .20)] = CLEAR
            return m
        patch('Headlamp lens ' + s, .0005, lambda x, y, z: F.headlamp_sd(x, y, z) + .0025, lo, hi, flat(GLASS))
        patch('Headlamp back ' + s, .0410, lambda x, y, z: F.headlamp_sd(x, y, z) + .0030, lo, hi, flat(DARK))
        patch('Headlamp DRL ' + s, .0100, lambda x, y, z: np.maximum(F.drl_sd(x, y, z), F.headlamp_sd(x, y, z) + .003), lo, hi, flat(CLEAR))
        patch('Headlamp indicator ' + s, .0200, lambda x, y, z: np.where(cells(x, y, z) == CLEAR, np.maximum(F.flasher_sd(x, y, z), F.headlamp_sd(x, y, z) + .004), .001), lo, hi, flat(CLEAR))
        off = lambda x, y, z: np.abs(y) - F.gate_y(z)
        ys = span(.58, .92)
        patch('Tail lamp ' + s, -.002, lambda x, y, z: np.maximum(F.tail_sd(x, y, z) + .0025, .0035 - off(x, y, z)), (-2.36, ys[0], .94), (-1.85, ys[1], 1.30), tail_mat)
        ys = span(.28, .72)
        patch('Tail lamp gate ' + s, -.002, lambda x, y, z: np.maximum(F.tail_sd(x, y, z) + .0025, off(x, y, z) + .0035), (-2.38, ys[0], 1.06), (-1.95, ys[1], 1.30), tail_mat)
        ys = span(.44, .76)
        patch('Reflector ' + s, .003, lambda x, y, z: F.reflector_sd(y, z) + .001, (-2.46, ys[0], .53), (-2.10, ys[1], .68), flat(RED))
# Wheel: one fifth of the face, traced on the maker's close-up after turning it square to the eye and averaging its five
# repeats. Local axes: u to the right as seen from outside, v up, w outwards along the axle.
PX = .000636
_flip = lambda q: (np.array(q, float) - 450) * (PX, -PX)
_ring = lambda r, a, b: [(450 + r * np.sin(t), 450 - r * np.cos(t)) for t in np.linspace(a, b, 9)]
LOOP = _flip(_ring(404, .012, -1.020) + [(168, 294), (206, 286), (200, 262), (140, 234)] + _ring(378, -.945, -.07) + [(384, 296), (410, 296)])
RIBBED = _flip([(420, 84), (345, 100), (275, 143), (362, 262), (388, 280)])
HOLES = [_flip([(216, 197), (264, 152), (356, 262), (368, 296), (346, 316), (322, 300)]), _flip([(460, 112), (494, 110), (494, 160), (474, 246), (458, 300), (430, 306), (424, 288)])]
BOLT_R, BOLT_A = float(np.hypot(65, 57)) * PX, float(np.arctan2(57, 65))
RIM_R = .2585


def fifth(u, v, pts, r=.0015):
    d = None
    for k in range(5):
        c, s = np.cos(2 * np.pi * k / 5), np.sin(2 * np.pi * k / 5)
        q = F.rounded(u * c - v * s, u * s + v * c, *F.outline(pts, r))
        d = q if d is None else np.minimum(d, q)
    return d


FOLD = _flip([(150, 243), (345, 408)])


def ridge(u, v):
    """Distance from the fold along the nearest dark arm."""
    d = None
    for k in range(5):
        c, s = np.cos(2 * np.pi * k / 5), np.sin(2 * np.pi * k / 5)
        a, b = u * c - v * s - FOLD[0, 0], u * s + v * c - FOLD[0, 1]
        e = FOLD[1] - FOLD[0]
        t = np.clip((a * e[0] + b * e[1]) / (e @ e), 0, 1)
        q = np.hypot(a - t * e[0], b - t * e[1])
        d = q if d is None else np.minimum(d, q)
    return d


def wheel_face(r):
    return .0740 + .0120 * F.sstep(.05, .24, r)


def wheel(u, v, w):
    r = np.hypot(u, v)
    down = wheel_face(r) - w                                     # depth below the machined face
    loop, ribs = fifth(u, v, LOOP), fifth(u, v, RIBBED)
    hole = np.minimum(*(fifth(u, v, h, .004) for h in HOLES))
    a = np.arctan2(v, u)
    a = np.mod(a - np.arctan2(1., .30) + np.pi / 5, 2 * np.pi / 5) - np.pi / 5
    comb = .5 + .5 * np.cos(2 * np.pi * r * np.sin(a) / .0105)
    top = .0040 * F.sstep(-.0005, .0020, loop)                   # the dark arms lie a step below it
    top = top + np.where(loop > 0, .26 * np.clip(ridge(u, v), 0, .026) * F.sstep(.060, .095, r) * F.sstep(.232, .215, r), 0)      # and fall away from the fold along each
    top = top + (.0050 + .0030 * comb) * F.sstep(.001, -.002, ribs)
    f = F.smax(top - down, down - .032, .003) * .8
    f = F.smax(f, -(hole + np.clip(down - .004, 0, .03) * .25), .003)
    f = np.maximum(f, r - RIM_R)
    for k in range(5):
        t = BOLT_A + 2 * np.pi * k / 5
        f = F.smax(f, -np.maximum(np.hypot(u - BOLT_R * np.cos(t), v - BOLT_R * np.sin(t)) - .0175, down - .022), .002)
    return f


def wheel_mat(u, v, w):
    r = np.hypot(u, v)
    m = np.full(u.shape, BLACK)
    m[(fifth(u, v, LOOP) < -.0006) & (wheel_face(r) - w < .0020)] = CHROME
    return m


if want('wheel'):
    keep, H = H, .0018
    polygonise('Wheel', wheel, (-.261, -.261, .036), (.261, .261, .092), wheel_mat)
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


def many(starts, d, length=1.4, steps=240):
    """on() for many parallel rays at once."""
    p0, d = np.asarray(starts, float), np.asarray(d, float)
    t = np.linspace(0, length, steps)
    v = np.stack([O(*(p0 + a * d).T) for a in t], 1)
    i = np.maximum(np.argmax(v < 0, 1), 1)
    a, b = t[i - 1], t[i]
    for _ in range(30):
        m = (a + b) / 2
        neg = O(*(p0 + m[:, None] * d).T) < 0
        a, b = np.where(neg, a, m), np.where(neg, m, b)
    p = p0 + ((a + b) / 2)[:, None] * d
    g = np.stack([O(*(p + e).T) - O(*(p - e).T) for e in np.eye(3) * .003], 1)
    return np.hstack([p, g / np.linalg.norm(g, axis=1)[:, None]]).round(5).tolist()


side = lambda x, z: on((x, 1.1, z), (0, -1, 0))
ahead = lambda y, z: on((2.5, y, z), (-1, 0, 0))
behind = lambda y, z: on((-2.7, y, z), (1, 0, 0))
above = lambda x, y: on((x, y, 2.0), (0, 0, -1))


def px(view, pts, depth=0.):
    """Points traced on a photograph, with skin normals, on the left side."""
    return [p.tolist() + normal(p) for p in F.lift(view, pts, depth, O)]


def between(a, b, n):
    return [(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t) for t in np.linspace(0, 1, n)]


# Grille: the four slanted slats of each half, the thin bright hook beside three of them, and the badge.
SLATS = [F._f((750, 300), (805, 545), (852, 690)), F._f((1012, 293), (1075, 548), (1121, 706)), F._f((1262, 295), (1332, 548), (1376, 716)), F._f((1514, 295), (1592, 548), (1632, 719))]
HOOKS = [F._f((880, 293), (905, 390), (930, 480), (945, 512), (968, 531), (1005, 542), (1050, 550)), F._f((1126, 293), (1152, 390), (1180, 480), (1196, 515), (1220, 536), (1260, 547), (1310, 553)),
         F._f((1380, 295), (1410, 400), (1440, 500), (1456, 530), (1482, 547), (1520, 559), (1560, 566))]


def belt():
    """The bright strip under the side glass, as its two edges on the skin: one stretch for each door and one for the body."""
    xs = np.linspace(*F.BELT_ENDS, 700)
    z = F.belt_z(xs)
    dz = np.gradient(z, xs)
    n = np.stack([-dz, np.ones_like(dz)], 1) / np.sqrt(1 + dz * dz)[:, None]
    wide = .0125 * np.clip(np.minimum(xs - F.BELT_ENDS[0], F.BELT_ENDS[1] - xs) / .05, .15, 1) ** .5
    low, up = np.stack([xs, z], 1), np.stack([xs, z], 1) + n * wide[:, None]
    parts = {}
    for name, ol in (('front', F.FRONT_DOOR), ('rear', F.REAR_DOOR), ('body', None), ('wing', None)):
        d = [np.maximum(F.rounded(low[:, 0], low[:, 1], *o), F.rounded(up[:, 0], up[:, 1], *o)) for o in (F.FRONT_DOOR, F.REAR_DOOR)]
        e = [np.minimum(F.rounded(low[:, 0], low[:, 1], *o), F.rounded(up[:, 0], up[:, 1], *o)) for o in (F.FRONT_DOOR, F.REAR_DOOR)]
        keep = d[0] < -.003 if name == 'front' else d[1] < -.003 if name == 'rear' else (np.minimum(*e) > .003) & ((xs < -.9) if name == 'body' else (xs > .8))
        i = np.flatnonzero(keep)
        if len(i) < 4:
            continue
        i = i[np.linspace(0, len(i) - 1, 90 if name != 'wing' else 12).round().astype(int)]
        parts[name] = [many([(a, 1.1, b) for a, b in k[i]], (0, -1, 0)) for k in (low, up)]
    return parts


def panel_line(marks, power=.30, n=96):
    """A closed line round a flush flap given by its corners in (x, z): a rounded box fitted to them."""
    c = np.array(marks)
    if F.sd_poly(np.array([c[:, 0].mean()]), np.array([c[:, 1].mean()]), c)[0] > 0:
        c = c[::-1]
    o = F.outline([tuple(p) for p in c], .022 if np.ptp(c[:, 1]) > .08 else .006)
    lo, hi = c.min(0) - .02, c.max(0) + .02
    from skimage.measure import find_contours
    xs, zs = np.arange(lo[0], hi[0], .001), np.arange(lo[1], hi[1], .001)
    A, B = np.meshgrid(xs, zs, indexing='ij')
    k = max(find_contours(F.rounded(A, B, *o), 0), key=len)[:-1]
    q = np.stack([np.interp(k[:, 0], range(len(xs)), xs), np.interp(k[:, 1], range(len(zs)), zs)], 1)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[q, q[:1]], axis=0), axis=1))]
    u = np.linspace(0, d[-1], n, endpoint=False)
    q = np.r_[q, q[:1]]
    return many(np.stack([np.interp(u, d, q[:, 0]), np.full(n, 1.1), np.interp(u, d, q[:, 1])], 1), (0, -1, 0))


anchors = {
    'belt': belt(), 'flap': panel_line(F.FUEL_XZ),
    'handle_lines': [panel_line(h) for h in F.HANDLE_XZ],
    'slats': [px('F', q) for q in SLATS], 'hooks': [px('F', F.arc(q, 4.)) for q in HOOKS], 'camera': px('F', F._f((1737, 560)))[0],
    'handle_front': side(*F.HANDLES[0]), 'handle_rear': side(*F.HANDLES[1]),
    'hinge_front': side(.800, .72), 'hinge_rear': side(-.215, .72),
    'mirror': side(.690, 1.125), 'badge': ahead(0, .872), 'plate_front': ahead(0, .530), 'plate_rear': px('C', F._r((948, 540)))[0],
    'badge_rear': px('C', F._r((940, 405)))[0], 'name': [behind(y, z) for y, z in ((.44, .845), (.26, .845), (.09, .845), (-.09, .845), (-.26, .845), (-.42, .845))],
    'stop': [behind(y, px('C', F._r((770, 62)))[0][2]) for y in np.linspace(-.165, .165, 13)], 'trim_badge': behind(-.545, px('C', F._r((948, 540)))[0][2] + .040),
    'wiper': [[above(1.045, .56), above(1.0, .0)], [above(1.065, -.09), above(1.0, -.5)]],
    'blade': [[above(x, y) for x, y in zip(np.linspace(a, b, 5), np.linspace(c, d, 5))] for a, b, c, d in ((.985, 1.010, .54, -.08), (1.000, .960, -.12, -.60))],
    'rear_wiper': [px('C', F._r((930, 318)))[0]], 'rear_blade': [behind(y, z) for y, z in zip(np.linspace(-.02, -.36, 5), np.linspace(1.325, 1.300, 5))],
    'fogs': px('F', F.FOGS), 'cells': [px('G', F.arc(c, 3.), .016) for c in F.CELLS], 'cell_mid': [px('G', [c], .030)[0] for c in (F._g((1308, 322))[0], F._g((1508, 315))[0])],
    'grille': [many([(2.5, y, z) for y in np.linspace(-.70, .70, 141)], (-1, 0, 0)) for z in np.linspace(.30, .96, 34)],
    'grille_rim': many([(2.5, *p) for p in F.outline_points(F.GRILLE_YZ, r=.002)], (-1, 0, 0)),
    'intake_rim': many([(2.5, *p) for p in F.outline_points(F.INTAKE_YZ, r=.004)], (-1, 0, 0)),
    'hex': [behind(y, z) for r, z in enumerate(np.arange(.588, .672, .0165)) for y in np.arange(-.60, .601, .052) + (r % 2) * .026 if F.hex_sd(np.array(y), np.array(z)) < -.006],
    'sensors_front': [ahead(y, .505) for y in (.44, -.44)], 'sensors_rear': [behind(y, .70) for y in (.55, .20, -.20, -.55)],
    'rail': [above(x, F.gutter_y(x) - .004) for x in np.linspace(.08, -1.66, 40)],
    'antenna': above(-1.52, 0),
}
(out / 'anchors.json').write_text(json.dumps(anchors, indent=1, default=float))

# Contact shadow: occupancy below the sills, blurred more the higher it sits.
G = .01
gx, gy = np.arange(-3.8, 3.8, G), np.arange(-1.9, 1.9, G)
shade = np.zeros((len(gy), len(gx)))
yy = gy[:, None]
for z in np.arange(.22, .9, .04):
    occ = (F.solid(gx[None, :], gy[:, None], z) < 0).astype(float)
    shade += gaussian_filter(occ, (z * .55 + .03) / G) * np.exp(-(z - .22) / .28) * .22
for sx in (1, -1):
    for sy in (1, -1):
        tyre = ((np.abs(gx[None, :] - F.AXLES[0 if sx > 0 else 1]) < .15) & (np.abs(gy[:, None] - sy * F.TRACK_Y[0 if sx > 0 else 1]) < .115)).astype(float)
        shade += gaussian_filter(tyre, .05 / G) * .9 + gaussian_filter(tyre, .016 / G) * .6
shade = np.clip(shade, 0, 1)
img = (255 * (1 - shade) ** 1.0).astype(np.uint8)
iio.imwrite(out / 'ground.png', img)
print('ground.png', img.shape)
