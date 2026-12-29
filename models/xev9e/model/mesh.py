"""Polygonise the Mahindra XEV 9e field into named parts for BlenderCLI.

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
SILVER, GLOSS, PANE = 12, 13, 14      # skid plates; gloss black; the black glass and frames round the windows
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


HANDLES = [np.mean(h, 0) for h in F.HANDLE_XZ]


def skin(x, y, z):
    m = np.full(x.shape, PAINT)
    so = F.outer(x, y, z)
    inner = so < -F.SHELL * .5 - .006
    ay = np.abs(y)
    front, back = x > .95, x < -1.0
    lamp, tail = F.headlamp_sd(x, y, z), F.tail_sd(x, y, z)
    intake, pocket, well = F.intake_sd(x, y, z), F.pocket_sd(x, y, z), F.plate_well_sd(x, y, z)
    clad = F.cladding_sd(x, y, z)
    m[(ay > .60) & (x > 1.60) & (np.abs(F.seam_front(x, z)) < .0018)] = SEAL
    m[clad < .0008] = PANEL
    if np.max(x) > .8 or np.min(x) < -.8:
        for (ax, ar, az), ol, top in ((F.INNER[0], F.MOULD_F, .66), (F.INNER[1], F.MOULD_R, .70)):      # gloss band on each arch
            m[(clad < 0) & (ay > .60) & (F.shot_sd('S', x, y, z, ol, 1.) < 0) & (np.hypot(x - ax, z - az) > ar) & (z > top)] = GLOSS
    m[(ay > .60) & (F.shot_sd('S', x, y, z, F.BAND, 1.) < 0)] = GLOSS
    m[(clad > -.0062) & (clad < .0008) & (ay > .60)] = SEAL          # the step at the cladding's edge is matte, a clean dark line
    if front.any():
        m[front & (F.corner_sd(x, y, z) < .0010)] = GLOSS
        m[front & (F.lip_sd(x, y, z) < 0)] = SILVER
        m[front & (np.abs(lamp) < .0024)] = SEAL
        m[front & (so < -.0015) & (lamp < .0010)] = BLACK
        m[front & (intake < .0015)] = BLACK
        m[front & (z > .85) & (so < -.0012) & (np.abs(F.bonnet_region(x, y, z)) < .0045)] = SEAL
    if back.any():
        notch = (F.notch_sd(x, y, z) < 0)
        m[back & notch & (F.notch_depth(x, y, z) > .030)] = DARK
        m[back & (F.gloss_strip_sd(x, y, z) < 0) & (tail < .012)] = GLOSS
        m[back & (np.abs(tail) < .0016)] = SEAL
        m[back & (so < -.003) & (tail < .003)] = BLACK
        m[back & (pocket < .004)] = GLOSS
        m[back & (np.abs(pocket) < .004)] = SEAL
        m[back & (F.strip_sd(x, y, z) < 0)] = SILVER
    # Dark trim reaches a little past its step, and the fold itself is matte, so that it never mirrors the sky.
    for d, w in ((F.side_cut(x, y, z, F.DLO), .0045), (F.roof_sd(x, y, z), .0040)):
        m[d < w] = PANE
        m[np.abs(d) < w] = SEAL
    dlo = F.side_cut(x, y, z, F.DLO)
    for ol in (F.FRONT_DOOR, F.REAR_DOOR):                 # no sliver of paint between the windows' frame and the doors' upper shut line
        m[(dlo < .014) & (z > 1.20) & (ay > .4) & (np.abs(F.rounded(x, z, *ol)) < .014)] = SEAL
    screen = F.screen_edge(x, y, z)
    m[screen < .0032] = DARK                  # printed black border of the bonded glass
    m[(np.abs(screen) < .0032) | ((screen < .0032) & (x > F.cowl_x(y) - .150))] = SEAL
    if back.any():
        pane = F.backlight_edge(x, y, z)
        m[pane < .0032] = PANE
        m[np.abs(pane) < .0032] = SEAL
    m[F.wheelhouse(x, y, z) > -.006] = BLACK
    m[(z < F.floor_z(x) + .010) & (ay < .86)] = BLACK
    rim = inner & ~(front & ((lamp < .008) | (intake < .010))) & ~(back & ((pocket < .010) | (well < .010) | (F.notch_sd(x, y, z) < .010)))
    for hx, hz in HANDLES:                        # the handles' grooves keep the paint
        rim &= ~((ay > .6) & (so > -.026) & (np.hypot((x - hx) / .12, (z - hz) / .05) < 1))
    m[rim] = TRIM
    m[rim & (x > 1.12) & (z < 1.20)] = PAINT       # under the bonnet
    # Last: the walls of the shut lines are dark right through.
    for ol in (F.FRONT_DOOR, F.REAR_DOOR):
        m[(so < -.0008) & (so > -.034) & (ay > .40) & (np.abs(F.rounded(x, z, *ol)) < .0075)] = SEAL
    m[(so < -.0012) & (so > -.034) & (x > .95) & (z > .72) & (np.abs(F.bonnet_region(x, y, z)) < .0075)] = SEAL
    if back.any():
        gate = np.abs(F.tailgate_region(x, y, z))
        m[(so < -.0010) & (so > -.034) & back & (gate < .0075)] = SEAL
        m[back & (gate < .0065) & (z < .86) & (so > -.034)] = SEAL
        m[back & (gate < .0042) & (z < 1.29) & (so > -.034)] = SEAL
        m[back & (np.abs(well) < .0050) & (z > .60)] = SEAL
    return m


ONLY = set(sys.argv[3].split(',')) if len(sys.argv) > 3 else None


def want(k):
    return ONLY is None or k in ONLY


box_lo, box_hi = (-2.56, -.99, .20), (2.34, .99, 1.73)
if want('body'):
    polygonise('Body', F.body, box_lo, box_hi, skin)

if want('lids'):
    polygonise('Bonnet', F.lid('Bonnet'), (1.0, -.93, F.BONNET_LOW - .01), (2.28, .93, 1.24), skin)
    polygonise('Tailgate', F.lid('Tailgate'), (-2.53, -.68, F.GATE_LOW - .03), (-1.32, .68, 1.66), skin)

AMBER, CLEAR, RED, DARK = 7, 8, 9, 10


def tail_mat(x, y, z):
    """The lit red band; outside it a pale strip (the indicator) down the upright, and dark red glass on the flank."""
    m = np.full(x.shape, DARK)
    lens, red = F.tail_parts(x, y, z)
    u, v, _ = F.shot('R', x, y, z)
    m[(np.abs(y) > .60) & (x < -2.02) & (v > 1562) & (u < 5668)] = CLEAR
    m[(red < 0) & (x < -2.128 - .11 * np.clip(z - .89, 0, .18))] = RED      # seen from the side it is only a narrow band
    m[lens > -.0030] = DARK
    return m


def fixed_glass(x, y, z):
    g = np.maximum(np.minimum(F.side_windows(x, y, z), F.screen_cut(x, y, z)) - .003, -3 - x)
    for outline, sign in F.DOORS.values():
        g = np.maximum(g, F.GAP - F.door_region(x, y, z, outline, sign))
    return g


glass_mat = lambda x, y, z: np.full(x.shape, GLASS)
if want('glass'):
    patch('Glass', .0075, fixed_glass, (-1.66, -.90, 1.10), (1.16, .90, 1.70), glass_mat)
    patch('Tailgate glass', .0060, lambda x, y, z: F.backlight_cut(x, y, z) - .003, (-2.22, -.60, 1.30), (-1.45, .60, 1.64), glass_mat)
for name, (ol, sign) in F.DOORS.items():
    if not want(name[-2:]):
        continue
    xs = [p[0] for p in ol[0]]
    ylo, yhi = (.36, .99) if sign > 0 else (-.99, -.36)
    lo, hi = (min(xs) - .05, ylo, .27), (max(xs) + .05, yhi, 1.68)
    polygonise(name, F.door(name), lo, hi, skin)
    patch(name + ' glass', .0075, lambda x, y, z, o=ol, s=sign: np.maximum(
        F.side_windows(x, y, z) - .003, F.door_region(x, y, z, o, s) + F.GAP), lo, hi, glass_mat)

if want('lamps'):
    for s, sy in (('L', 1), ('R', -1)):
        span = lambda a, b: (a, b) if sy > 0 else (-b, -a)
        ys = span(-.004, .95)
        half = lambda x, y, z, k=sy: -.0005 - k * y
        lo, hi = (1.60, ys[0], .44), (2.36, ys[1], 1.10)
        flat = lambda k: (lambda x, y, z: np.full(x.shape, k))
        patch('Headlamp lens ' + s, .0005, lambda x, y, z: np.maximum(np.maximum(F.triangle_sd(x, y, z) + .0022, half(x, y, z)), .0010 - F.lamp_parts(x, y, z)[1]), lo, hi, flat(GLASS))
        patch('Headlamp back ' + s, .0410, lambda x, y, z: F.triangle_sd(x, y, z) + .0030, lo, hi, flat(DARK))
        patch('Light bar ' + s, .0050, lambda x, y, z: np.maximum(F.lamp_parts(x, y, z)[0], half(x, y, z)), lo, hi, flat(CLEAR))
        patch('Headlamp DRL ' + s, .0050, lambda x, y, z: np.maximum(F.lamp_parts(x, y, z)[1], F.flasher_sd(x, y, z) * -1 + .0012), lo, hi, flat(CLEAR))
        patch('Headlamp indicator ' + s, .0050, lambda x, y, z: np.maximum(F.lamp_parts(x, y, z)[1], F.flasher_sd(x, y, z)), lo, hi, flat(CLEAR))
        off = lambda x, y, z: np.abs(y) - F.gate_y(z)
        ys = span(.55, .95)
        patch('Tail lamp ' + s, -.0015, lambda x, y, z: np.maximum(F.tail_sd(x, y, z) + .0022, .0035 - off(x, y, z)), (-2.42, ys[0], .78), (-1.90, ys[1], 1.36), tail_mat)
        ys = span(-.004, .68)
        patch('Tail lamp gate ' + s, -.0015, lambda x, y, z: np.maximum(np.maximum(F.tail_sd(x, y, z) + .0022, off(x, y, z) + .0035), half(x, y, z)), (-2.48, ys[0], 1.16), (-2.15, ys[1], 1.40), tail_mat)
        ys = span(.42, .80)
        patch('Reflector ' + s, .024, lambda x, y, z: F.reflector_sd(x, y, z) + .001, (-2.46, ys[0], .70), (-2.05, ys[1], .88), flat(RED))
        patch('Reversing lamp ' + s, .024, lambda x, y, z: F.reverse_sd(x, y, z) + .001, (-2.46, ys[0], .70), (-2.05, ys[1], .88), flat(CLEAR))
# Wheel: one fifth of the face, traced on the side picture after averaging its five repeats.
# Local axes: u to the right as seen from outside, v up, w outwards along the axle.
PX = .277 / 421
_flip = lambda q: (np.array(q, float) - 450) * (PX, -PX)
_ring = lambda r, a, b: [(450 + r * np.sin(t), 450 - r * np.cos(t)) for t in np.linspace(a, b, 9)]
BLADE = _flip(_ring(424, .040, -.410) + [(400, 166), (493, 194), (536, 333), (549, 335)])
FRAME = _flip([(494, 80), (522, 77), (652, 132), (662, 150), (659, 342), (604, 400), (591, 398)])
HOLE = _flip([(519, 102), (550, 98), (637, 150), (642, 178), (642, 306), (546, 216)])
SCOOP = _flip([(541, 218), (645, 312), (644, 338), (603, 385), (594, 384)])
POCKET = _flip([(476, 44), (560, 56), (668, 108), (757, 178), (707, 300), (704, 395), (640, 440), (590, 425), (560, 340)])
BOLT_R, BOLT_A = float(np.hypot(19, 92)) * PX, float(np.arctan2(92, 19))
RIM_R = .2785


def fifth(u, v, pts, r=.0015):
    d = None
    for k in range(5):
        c, s = np.cos(2 * np.pi * k / 5), np.sin(2 * np.pi * k / 5)
        q = F.rounded(u * c - v * s, u * s + v * c, *F.outline(pts, r))
        d = q if d is None else np.minimum(d, q)
    return d


def wheel_face(r):
    return .0800 + .0110 * F.sstep(.05, .26, r)


def wheel(u, v, w):
    r = np.hypot(u, v)
    down = wheel_face(r) - w                                     # depth below the machined face
    blade, frame, hole = fifth(u, v, BLADE), fifth(u, v, FRAME, .004), fifth(u, v, HOLE, .003)
    pocket, scoop = fifth(u, v, POCKET, .003), fifth(u, v, SCOOP, .002)
    bright = np.minimum(blade, np.maximum(.2690 - r, r - .2785))
    comb = np.zeros(np.broadcast(u, v).shape)
    for k in range(5):
        c, s = np.cos(2 * np.pi * k / 5), np.sin(2 * np.pi * k / 5)
        a, b = u * c - v * s, u * s + v * c
        near = F.sd_poly(a, b, SCOOP) < .004
        comb = np.where(near, .5 + .5 * np.cos(2 * np.pi * (a * .955 + b * .295) / .0085), comb)
    top = .0040 * F.sstep(-.0005, .0020, bright)                   # black lies a step below the machined face
    top = top + .0100 * F.sstep(.0015, -.0045, pocket) * F.sstep(-.0005, .003, bright)       # the hollow round each frame
    top = top - .0060 * F.sstep(.0015, -.0025, frame)                                        # the frame stands up in it
    top = top + (.0110 * F.sstep(.0010, -.0100, scoop) + .0018 * comb) * F.sstep(.0005, -.002, scoop)
    f = F.smax(top - down, down - .036, .003) * .75
    f = F.smax(f, -hole, .003)
    f = np.maximum(f, r - RIM_R)
    for k in range(5):
        t = BOLT_A + 2 * np.pi * k / 5
        f = F.smax(f, -np.maximum(np.hypot(u - BOLT_R * np.cos(t), v - BOLT_R * np.sin(t)) - .0170, down - .024), .002)
    return f


def wheel_mat(u, v, w):
    r = np.hypot(u, v)
    m = np.full(u.shape, BLACK)
    down = wheel_face(r) - w
    m[(fifth(u, v, FRAME, .004) < .0010) & (down < .026) & (down > .003)] = TRIM
    bright = np.minimum(fifth(u, v, BLADE), np.maximum(.2690 - r, r - .2785))
    m[(bright < .0006) & (down < .0022)] = CHROME
    return m


if want('wheel'):
    keep, H = H, .0018
    polygonise('Wheel', wheel, (-.281, -.281, .040), (.281, .281, .098), wheel_mat)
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


def belt():
    """The bright strip under the side glass, as its two edges on the skin: one stretch for each door and one for the body."""
    xs = np.linspace(*F.BELT_ENDS, 700)
    z = F.belt_z(xs)
    dz = np.gradient(z, xs)
    n = np.stack([-dz, np.ones_like(dz)], 1) / np.sqrt(1 + dz * dz)[:, None]
    wide = .0125 * np.clip(np.minimum((xs - F.BELT_ENDS[0]) / .10, (F.BELT_ENDS[1] - xs) / .05), .12, 1) ** .7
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


def plane_px(view, pts, x0, bow):
    """Points of a picture on the upright sheet x = x0 + bow * y * y (for the spoiler's free edge)."""
    R, e, f, m, _ = F._CAM[view]
    out = []
    for q in pts:
        d = np.array([(q[0] - m[0]) / f, (q[1] - m[1]) / f, 1.]) @ np.array(R)
        t = (x0 - e[0]) / d[0]
        for _ in range(20):
            y = e[1] + t * d[1]
            t = (x0 + bow * y * y - e[0]) / d[0]
        p = np.array(e) + t * d
        out.append([float(p[0]), abs(float(p[1])), float(p[2])])
    return out


def open_line(marks, n=60):
    q = np.array(marks)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    u = np.linspace(0, d[-1], n)
    return many(np.stack([np.interp(u, d, q[:, 0]), np.full(n, 1.1), np.interp(u, d, q[:, 1])], 1), (0, -1, 0))


# The ribbed panel across the nose: upright grooves that lean out towards the corners.
_top, _foot = (F.lift('L', F._l(*q)) for q in (((500, 354), (750, 359), (1002, 364)), ((900, 872), (1080, 889), (1255, 905))))
ribs = []
_ot, _of = _top[np.argsort(_top[:, 1])], _foot[np.argsort(_foot[:, 1])]
for t in np.linspace(.004, 1, 74):
    ya, yb = t * _ot[-1, 1], t * _of[-1, 1]
    za, zb = np.interp(ya, _ot[:, 1], _ot[:, 2]), np.interp(yb, _of[:, 1], _of[:, 2])
    ribs += [(2.6, ya + (yb - ya) * a, za + (zb - za) * a) for a in np.linspace(0, 1, 9)]
ribs = np.array(many(ribs, (-1, 0, 0))).reshape(-1, 9, 6).tolist()
mouth = np.array(many([(2.6, y, z) for z in np.linspace(.36, .60, 49) for y in np.linspace(-.74, .74, 149)], (-1, 0, 0)))
mouth_in = F.intake_sd(mouth[:, 0], mouth[:, 1], mouth[:, 2]).reshape(49, 149)

LIP_EDGE = F._rt((338, 445), (450, 415), (560, 385), (700, 366), (880, 347), (1080, 330), (1190, 312), (1440, 297), (1700, 293))
anchors = {
    'belt': belt(), 'flap': open_line(F.FLAP_XZ), 'handle_lines': [panel_line(h) for h in F.HANDLE_XZ],
    'ribs': ribs, 'pod': panel_line(F.POD[0], n=40), 'tow': px('L', F.TOW),
    'hinge_front': side(.840, .72), 'hinge_rear': side(-.165, .72),
    'mirror': side(.735, 1.170), 'badge': px('L', F._l((740, 118)))[0], 'plate_front': ahead(0, .618),
    'plate_rear': px('R', [(6806, 2264)])[0], 'camera': px('L', F._l((484, 385)))[0], 'camera_rear': px('R', [(6806, 1548)])[0],
    'badge_rear': px('R', [(6806, 1783)])[0], 'name': [behind(y, z) for y, z in zip((.237, .119, 0., -.119, -.237), [float(px('R', [(6806, 1994)])[0][2])] * 5)],
    'spoiler_lip': [[a, b, c - .012 * (1 - min(1, b / .556))] for a, b, c in plane_px('R', LIP_EDGE, -1.660, .16)], 'spoiler_root': [above(float(F.roof_cut(y)) - .030, y) for y in np.linspace(0, .556, 9)],
    'spoiler_foot': [above(-1.622 + .16 * y * y, y) for y in np.linspace(0, .556, 9)],
    'stop': [[a, b, c - .009] for a, b, c in plane_px('R', F.STOP, -1.640, .16)],
    'wiper': [[above(1.095, .58), above(1.0, .0)], [above(1.150, -.09), above(1.0, -.5)]],
    'blade': [[above(x, y) for x, y in zip(np.linspace(a, b, 5), np.linspace(c, d, 5))] for a, b, c, d in ((1.040, 1.100, .56, -.08), (1.080, 1.030, -.12, -.60))],
    'cells': [px('L', F.arc(c, 5.), .014) for c in F.CELLS], 'cubes': px('L', F.CUBES, .022), 'projector': px('L', F.PROJECTOR, .026)[0],
    'intake': mouth.reshape(49, 149, 6).tolist(), 'intake_in': mouth_in.round(4).tolist(), 'radar': px('L', F._l((425, 1015), (555, 1030), (570, 1170), (425, 1150))),
    'sensors_front': px('L', F._l((1540, 1180))), 'sensors_rear': px('R', F._r((637, 1785), (1350, 1787))),
    'antenna': above(float(F.roof_cut(0.)) + .066, 0), 'diffuser': px('R', [(u, 2546) for u in np.linspace(5985, 6803, 40)]), 'corner_seam': px('R', F.arc(F._r((372, 1192), (550, 1214), (727, 1235)), 12.)),
    'roof_line': [above(-1.10 - .02 * (y / .5) ** 2, y) for y in np.linspace(-.54, .54, 25)],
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
