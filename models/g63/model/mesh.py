"""Polygonise the Mercedes-AMG G 63 field into named parts for BlenderCLI.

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

PAINT, TRIM, SEAL, CHROME, BLACK, GLASS, PANEL = range(7)      # PANEL: gloss black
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
                        fm=fm.astype(np.uint8), n=normals(fn, v),
                        **({'deep': chunked(F.outer, v) < -.012, 'covered': chunked(covered, v)} if classify is skin else {}))          # build.py thins out what lies hidden behind the skin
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


def covered(x, y, z):
    """What the rubber surrounds of the windows hide."""
    q = np.where(np.abs(y) > .60, F.panes(x, y, z), 1.)
    q = np.minimum(q, np.where((z > 1.27) & (x > .1) & (x < .95), F.screen_edge(x, y, z), 1.))
    q = np.minimum(q, np.where(x < -1.7, F.backlight_edge(x, y, z), 1.))
    return (q < .0042) & (q > -.05)


def skin(x, y, z):
    m = np.full(x.shape, PAINT)
    so = F.outer(x, y, z)
    inner = so < -F.SHELL * .5 - .006
    ay = np.abs(y)
    front, back, side = x > 1.70, x < -1.90, ay > .60
    pane = F.panes(x, y, z)
    m[side & (pane < .0036)] = SEAL
    m[side & (pane < -.0125) & (so < -.004)] = DARK
    m[side & (F.side_cut(x, y, z, F.VENT) < .0032)] = SEAL
    m[(z > 1.27) & (x > .1) & (x < .95) & (F.screen_edge(x, y, z) < .0032)] = SEAL          # printed black border of the bonded glass
    m[(x < -1.7) & (F.backlight_edge(x, y, z) < .0032)] = SEAL
    grille, lamp, slot = F.grille_sd(y, z), F.lamp_sd(y, z), F.slot_sd(y, z)
    deep = so < -.0045
    m[front & ((deep & (grille < .008)) | ((so < -.0008) & (slot < .0045)))] = BLACK
    m[front & (lamp < .004) & (so < -.026)] = BLACK
    m[front & (z < 1.0765) & (np.abs(ay - (.4735 + .010 * F.sstep(1.0, .72, z))) < .0016) & (so > -.02)] = SEAL
    m[(x < -1.7) & (F.tail_sd(x, y, z) < .0042)] = BLACK
    m[(x > .78) & (x < 1.06) & (z > .80) & (so > -.02) & (F.wing_joint(x, y, z) < .0014)] = SEAL
    # The painted flares meet the wings in a fine joint.
    loop = np.where(x > 0, F.sd_poly(x, z, F.F_LOOP), F.sd_poly(x, z, F.R_LOOP))
    m[side & (np.abs(loop) < .0011) & (ay > .85) & (z > .72)] = SEAL
    m[(F.wheelhouse(x, y, z) > -.007) & ((so < -.013) | (ay < .80))] = BLACK          # behind the painted lip
    m[(so > -.010) & (z < F.floor_z(x) + .004)] = BLACK
    m[side & (z < .530) & (ay < .884) & (np.abs(x) < 1.1)] = BLACK          # the sill under the doors
    rim = inner & ~(front & ((grille < .010) | (lamp < .010) | (slot < .008))) & ~((x < -1.7) & (F.tail_sd(x, y, z) < .010))
    rim &= ~(front & (np.abs(ay - .625) < .165) & (np.abs(z - .905) < .165) & (so > -.030))       # the lamps' shallow dishes are paint
    for hx, hz in F.HANDLES:
        rim &= ~((ay > .6) & (so > -.026) & (np.hypot((x - hx) / .060, (z - hz) / .054) < 1))
    q = np.maximum(np.abs(y - F.HANDLE_GATE[0]) / .064, np.abs(z - F.HANDLE_GATE[1]) / .044)
    rim &= ~(back & (so > -.024) & (q < 1))
    m[rim] = TRIM
    m[rim & (x > .80) & (z > 1.02)] = PAINT       # under the bonnet
    # Gap walls dark right through: shut lines read as thin dark lines, not as bright edges.
    wall = (so < -.0014) & (so > -.034)
    for ol in (F.FRONT_DOOR, F.REAR_DOOR):
        m[wall & side & (np.abs(F.rounded(x, z, *ol)) < .0075)] = SEAL
    m[wall & (x > .70) & (z > 1.03) & (np.abs(F.bonnet_region(x, y, z)) < .0075)] = SEAL
    m[wall & (x < -1.9) & (np.abs(F.tailgate_region(x, y, z)) < .0075)] = SEAL
    return m


ONLY = set(sys.argv[3].split(',')) if len(sys.argv) > 3 else None


def want(k):
    return ONLY is None or k in ONLY


if want('body'):
    polygonise('Body', F.body, (-2.24, -1.0, .42), (2.22, 1.0, 1.99), skin)

if want('lids'):
    polygonise('Bonnet', F.lid('Bonnet'), (.74, -.88, 1.02), (2.22, .88, 1.30), skin)
    polygonise('Tailgate', F.lid('Tailgate'), (-2.24, -.59, .68), (-1.86, .59, 1.90), skin)

AMBER, CLEAR, RED = 7, 8, 9


def bumper_mat(x, y, z):
    m = np.full(x.shape, PAINT)
    ay = np.abs(y)
    f = F.sd_poly(x, ay, F.FB_PLAN)
    mouth = np.minimum(F.rounded(y, z, *F.MOUTH), F.rounded(ay, z, *F.SIDE_MOUTH))
    m[(x > 1.95) & (mouth < .006) & (F.bumper_front_plain(x, y, z) < -.0045)] = BLACK
    stay = np.maximum(np.maximum(F.STAYS[0] - ay, ay - F.STAYS[1]), np.maximum(.470 - z, 2.05 - x))
    m[stay < .0005] = PANEL
    m[(ay < .5) & (z < .4085) & (x > 1.9)] = PANEL
    m[(x < 2.05) & (ay < .60)] = BLACK
    return m


def rear_mat(x, y, z):
    m = np.full(x.shape, PAINT)
    ay = np.abs(y)
    stay = np.maximum(np.maximum(F.STAYS[0] - ay, ay - F.STAYS[1] + .012), np.maximum(.500 - z, x + 2.09))
    m[stay < .0005] = PANEL
    m[(x < -2.0) & (F.rounded(ay, z, *F.REFLECTOR) < 0)] = RED
    m[(x > -2.05) & (ay < .60)] = BLACK
    return m


if want('plastic'):
    polygonise('Bumper front', F.bumper_front, (1.78, -1.01, .32), (2.38, 1.01, .73), bumper_mat)
    polygonise('Bumper rear', F.bumper_rear, (-2.32, -1.0, .42), (-1.80, 1.0, .72), rear_mat)


def fixed_glass(x, y, z):
    g = np.minimum(F.side_windows(x, y, z), F.screen_cut(x, y, z)) - .003      # the rear glass swings with its door
    for ol, sign in F.DOORS.values():
        g = np.maximum(g, F.GAP - F.door_region(x, y, z, ol, sign))
    return g


glass_mat = lambda x, y, z: np.full(x.shape, GLASS)
TAIL_IN = F.outline([(.592, .794), (.872, .794), (.872, .754), (.592, .754)], .010)
TAIL_MID = F.outline([(.622, .779), (.812, .779), (.812, .768), (.622, .768)], .002)


def tail_mat(x, y, z):
    """Dark red lens with a bright ring of light, and the clear bar of the reversing lamp in it."""
    m = np.full(x.shape, DARK)
    ay = np.abs(y)
    ring = np.abs(F.rounded(ay, z, *TAIL_IN)) - .0052
    m[ring < 0] = RED
    m[F.rounded(ay, z, *TAIL_MID) < 0] = CLEAR
    return m


if want('glass'):
    patch('Glass', .0080, fixed_glass, (-2.02, -.90, 1.24), (.80, .90, 1.82), glass_mat)
    patch('Tailgate glass', .0060, lambda x, y, z: F.backlight_cut(x, y, z) - .003, (-2.22, -.53, 1.28), (-1.95, .53, 1.80), glass_mat)
    for s, sy in (('L', 1), ('R', -1)):
        a, b = (.54, .92) if sy > 0 else (-.92, -.54)
        patch('Tail lamp ' + s, -.0030, lambda x, y, z: F.tail_sd(x, y, z) + .0025, (-2.24, a, .70), (-2.06, b, .85), tail_mat)
for name, (ol, sign) in F.DOORS.items():
    if not want(name[-2:]):
        continue
    xs = ol[0][:, 0]
    ylo, yhi = (.62, .94) if sign > 0 else (-.94, -.62)
    lo, hi = (xs.min() - .03, ylo, .50), (xs.max() + .03, yhi, 1.83)
    polygonise(name, F.door(name), lo, hi, skin)
    patch(name + ' glass', .0080, lambda x, y, z, o=ol, s=sign: np.maximum(
        F.side_windows(x, y, z) - .003, F.door_region(x, y, z, o, s) + F.GAP), lo, hi, glass_mat)

# Wheel: five twin spokes. The two legs of a pair run side by side to the rim; at the hub each joins its other
# neighbour, so five wide V shapes show. Local axes: u to the right as seen from outside, v up, w outwards along the axle.
SPOKES = 5
LEG = [(.050, .0400), (.090, .0415), (.150, .0405), (.200, .0385), (.275, .0370)]        # along the pair's middle line, half the distance between its legs


def wheel_plan(u, v):
    r = np.hypot(u, v)
    a = np.arctan2(u, v)
    a = (a + np.pi / SPOKES) % (2 * np.pi / SPOKES) - np.pi / SPOKES
    return r * np.cos(a), np.abs(r * np.sin(a)), r


_leg = F.smooth_steps([q[0] for q in LEG], [q[1] for q in LEG], .010)


def wheel(u, v, w):
    along, off, r = wheel_plan(u, v)
    face = .1010 - .030 * F.sstep(.20, .05, r) + .004 * F.sstep(.22, .26, r)
    half = .0190 - .0020 * F.sstep(.10, .24, along) + .002 * F.sstep(.24, .27, along)
    side = (np.abs(off - _leg(along)) - half) * .92
    t = off - _leg(along)
    down = face - .60 * F.ramp(t - .002, .002) - .30 * F.ramp(-t - .010, .002) - w          # a flat face, a sharp fold and a broad bevel towards the open V
    f = F.smax(side - np.clip(down, 0, .05) * .20, -down, .0030)
    f = np.maximum(f, np.maximum(down - .040, .065 - along))
    web = np.maximum(np.maximum(off - _leg(along), down - .034), np.maximum(along - .092, .016 - down))          # the web that joins a pair at its root
    f = F.smin(f, web, .006)
    hub = F.smax(np.maximum(r - .080, down - .046), .003 - down, .006)
    f = F.smin(f, hub, .012)
    band = np.maximum(np.maximum(.2650 - r, r - .2790), np.maximum(w - .1080 - .10 * (r - .265), .060 - w))
    f = F.smin(f, band, .010)
    for a in range(5):
        c, s = np.cos(2 * np.pi * a / 5 + np.pi / 2 + np.pi / 5), np.sin(2 * np.pi * a / 5 + np.pi / 2 + np.pi / 5)
        f = F.smax(f, -np.maximum(np.hypot(u - .0560 * c, v - .0560 * s) - .0125, down - .030), .002)
    return f


if want('wheel'):
    keep, H = H, .0029
    polygonise('Wheel', wheel, (-.282, -.282, .022), (.282, .282, .116), lambda u, v, w: np.full(u.shape, BLACK))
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


side = lambda x, z: on((x, 1.1, z), (0, -1, 0))
ahead = lambda y, z: on((2.6, y, z), (-1, 0, 0))
behind = lambda y, z: on((-2.6, y, z), (1, 0, 0))
above = lambda x, y: on((x, y, 2.1), (0, 0, -1))
line = lambda a, b, n: [(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t) for t in np.linspace(0, 1, n)]

fp = lambda y, z: [float(v) for v in F.surface(F.bumper_front_plain, (2.6, y, z), (-1, 0, 0), length=.9, steps=240)]
fb = lambda y, z: (lambda p: p + normal(p, F.bumper_front))([float(v) for v in F.surface(F.bumper_front, (2.6, y, z), (-1, 0, 0), length=.9, steps=240)])
rb = lambda y, z: (lambda p: p + normal(p, F.bumper_rear))([float(v) for v in F.surface(F.bumper_rear, (-2.6, y, z), (1, 0, 0), length=.9, steps=240)])
strip = lambda x0, x1, n=14: [side(x, 1.010) for x in np.linspace(x0, x1, n)]


def rail():
    """The drip rail: up the windscreen pillar, along the roof's side and across the back."""
    p = []
    for z in np.linspace(1.176, 1.812, 16):
        x = float(np.interp(z, [1.172, 1.323, 1.806], [.836, .748, .492]))
        p.append(on((x - .030, 1.1, z), (0, -1, 0)))
    for x in np.linspace(.428, -1.86, 30):
        p.append(side(x, float(F.rail_z(x))))
    for a in (25, 50, 70):          # round the corner
        t = np.radians(a)
        p.append(on((-1.80 - .4 * np.sin(t), .62 + .4 * np.cos(t), 1.8585 + .004 * a / 70), (np.sin(t), -np.cos(t), 0)))
    for y in (.690, .650, .590, .530, .450, .30, .15, 0.):
        p.append(behind(y, float(np.interp(y, [0, .45, .53, .65, .75], [1.893, 1.892, 1.890, 1.876, 1.859]))))
    return p


_o, _c = F.sunroof_outline()
anchors = {
    'rail': rail(), 'rail_front': [on((1.2, y, 1.838), (-1, 0, 0)) for y in np.linspace(.70, 0, 12)],
    'handle_front': side(*F.HANDLES[0]), 'handle_rear': side(*F.HANDLES[1]),
    'strips': [strip(1.905, .968), strip(.680, .030), strip(-.350, -.850), strip(-1.182, -2.020)],
    'hinge_front': [side(.728, 1.105), side(.728, .745)], 'hinge_rear': [side(-.280, 1.105), side(-.280, .745)],
    'flap': [side(x, z) for x, z in F.outline_points(F.FLAP)], 'badge_wing': [side(.830, 1.010), side(.835, .935), side(.835, .905)],
    'mirror': side(.660, 1.215), 'low_crease': [side(x, .803) for x in np.linspace(.88, -.98, 12)],
    'grille': [[ahead(y, z) for y in np.linspace(-.60, .60, 61)] for z in np.linspace(.70, 1.07, 20)],
    'grille_rim': [ahead(y, z) for y, z in F.outline_points(F.GRILLE)],
    'lamp': ahead(*F.LAMP_AT), 'ind': [above(1.835, .752), above(2.000, .725)], 'badge_bonnet': above(2.032, 0),
    'jet': on((.838, .49, 1.6), (0, 0, -1)), 'vent': [above(x, y) for x in (.930,) for y in np.linspace(-.29, .29, 13)],
    'wiper': [[on((1.6, y, z), (-1, 0, 0)) for y, z in q] for q in (((.552, 1.302), (.20, 1.36)), ((-.125, 1.300), (-.45, 1.36)))],
    'blade': [[on((1.6, y, z), (-1, 0, 0)) for y, z in q] for q in (line((.02, 1.392), (.36, 1.386), 5), line((-.62, 1.394), (-.26, 1.386), 5))],
    'cowl_shut': [on((.88, y, 1.6), (0, 0, -1)) for y in np.linspace(-.8, .8, 9)],
    'sunroof': [[above(*(_c + (q - _c) * s)) for q in _o] for s in np.r_[1., np.linspace(1, .06, 14)[1:]]],
    'plate_front': fp(0, .575), 'plate_rear': rb(0, .605), 'fb_low': [fb(y, .46) for y in np.linspace(0, .5, 6)],
    'mouth': [fp(y, .545) for y in np.linspace(-.36, .36, 13)], 'side_mouth': [fp(y, .52) for y in np.linspace(.52, .92, 9)],
    'sensors_front': [fb(.945, .575)], 'sensors_rear': [rb(.33, .585), rb(.69, .565)],
    'gate_handle': behind(*F.HANDLE_GATE), 'gate_hinges': [behind(.560, 1.265), behind(.560, .905)], 'stop': behind(0, 1.812),
    'name_rear': behind(-.665, 1.012), 'amg_rear': behind(.690, 1.012), 'camera': behind(0, .72), 'antenna': above(-1.62, 0),
}
(out / 'anchors.json').write_text(json.dumps(anchors, indent=1))

# Contact shadow: occupancy below the sills, blurred more the higher it sits.
G = .01
gx, gy = np.arange(-3.6, 3.6, G), np.arange(-1.8, 1.8, G)
shade = np.zeros((len(gy), len(gx)))
yy = gy[:, None]
for z in np.arange(.26, .9, .04):
    occ = (F.solid(gx[None, :], gy[:, None], z) < 0).astype(float)
    shade += gaussian_filter(occ, (z * .55 + .03) / G) * np.exp(-(z - .26) / .28) * .22
for sx in (1, -1):
    for sy in (1, -1):
        tyre = ((np.abs(gx[None, :] - F.AXLES[0 if sx > 0 else 1]) < .18) & (np.abs(gy[:, None] - sy * F.TRACK_Y[0 if sx > 0 else 1]) < .14)).astype(float)
        shade += gaussian_filter(tyre, .05 / G) * .9 + gaussian_filter(tyre, .016 / G) * .6
shade = np.clip(shade, 0, 1)
img = (255 * (1 - shade) ** 1.0).astype(np.uint8)
iio.imwrite(out / 'ground.png', img)
print('ground.png', img.shape)
