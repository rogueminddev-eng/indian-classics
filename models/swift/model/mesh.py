"""Polygonise the Maruti Suzuki Swift field into named parts for BlenderCLI.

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

PAINT, TRIM, SEAL, CHROME, BLACK, GLASS, ROOF = range(7)
DARK = 10
POOL = ThreadPoolExecutor(3)      # numpy lets go of the lock while it works


def sample(fn, lo, hi):
    xs, ys, zs = (np.arange(a, b + H, H) for a, b in zip(lo, hi))
    vol = np.empty((len(xs), len(ys), len(zs)), np.float32)
    Y, Z = ys[None, :, None], zs[None, None, :]

    def slab(i):
        vol[i:i + 12] = fn(xs[i:i + 12, None, None], Y, Z)
    list(POOL.map(slab, range(0, len(xs), 12)))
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
    # Two-tone: everything above the waist is black, from the screen pillars round to the tailgate glass.
    above = np.where(x > .60, F.screen_edge(x, y, z) < .10, True) & (x < 1.06) & (z > F.belt_z(np.maximum(x, -1.35)) + .003)
    m[above & (z > np.where(x < -1.35, 1.093 - .55 * np.clip(ay - .56, 0, .2), 0))] = ROOF
    t = .0036
    bump = (ay > .60) & (x > 1.50) & (z < .72) & (np.abs(F.seam_front(x, z)) < t) & (F.headlamp_sd(x, y, z) > 0)
    m[bump] = SEAL
    rseam = (ay > .60) & (x < -1.45) & (x > -1.670) & (np.abs(F.seam_rear(x, z)) < t) & (F.tail_sd(x, y, z) > 0)
    m[rseam] = SEAL
    lamp = F.headlamp_sd(x, y, z)
    m[front & (np.abs(lamp) < .0045)] = SEAL
    m[front & (lamp > 0) & (F.shot_sd(x, y, z, F.LAMP, 2.0) < 0) & (ay > .42) & (F.sd_poly(x, y, F._BONNET) > .001)] = SEAL        # the dark gap up to the bonnet
    m[back & (np.abs(F.tail_sd(x, y, z)) < .003)] = SEAL
    m[F.side_cut(x, y, z, F.DLO) < .001] = DARK
    m[(x > .42) & (z > 1.0) & (z < 1.415) & (ay > .45) & (m == ROOF) & (F.screen_edge(x, y, z) < .085)] = DARK        # windscreen pillars
    m[F.screen_edge(x, y, z) < .001] = DARK        # printed black border of the bonded glass
    m[(F.screen_edge(x, y, z) < .001) & (x > 1.125 - .42 * y * y)] = SEAL
    m[F.backlight_edge(x, y, z) < .001] = DARK
    deep = so < -.0085
    m[front & deep & ((F.headlamp_sd(x, y, z) < .006) | (F.grille_sd(y, z) < .008) | (F.intake_sd(y, z) < .008))] = BLACK
    m[front & (so < -.0015) & (lamp < .0010)] = BLACK
    m[front & (z > .72) & (so < -.0012) & (np.abs(F.bonnet_region(x, y, z)) < .007)] = SEAL        # the dark shut line
    m[front & (so < -.003) & (F.fog_sd(y, z) < .009)] = BLACK
    m[back & deep & (F.tail_sd(x, y, z) < .006)] = BLACK
    # Black lower lip, and the grille's dark surround.
    m[(x > 1.70) & (z < F.skid(ay))] = BLACK
    m[front & (F.grille_sd(y, z) < .0125) & (F.grille_sd(y, z) > -.001) & (so > -.006)] = BLACK
    m[(ay < .50) & (z > 1.36) & (np.abs(ay - F.gutter_y(x)) < .006) & (x < .40) & (x > -1.20)] = SEAL
    m[F.wheelhouse(x, y, z) > -.009] = BLACK
    m[(z < .245) & (np.abs(x) < 1.0) & (ay < .80)] = BLACK
    rim = inner & ~(front & ((lamp < .008) | (F.grille_sd(y, z) < .008) | (F.intake_sd(y, z) < .008) | (F.fog_sd(y, z) < .010))) & ~(back & ((F.pocket_sd(y, z) < .010) | (F.reflector_sd(y, z) < .008)))
    m[rim] = TRIM
    m[rim & (x > .95) & (z < 1.03)] = PAINT       # under the bonnet
    return m


ONLY = set(sys.argv[3].split(',')) if len(sys.argv) > 3 else None


def want(k):
    return ONLY is None or k in ONLY


box_lo, box_hi = (-1.90, -.91, .16), (2.06, .91, 1.56)
if want('body'):
    polygonise('Body', F.body, box_lo, box_hi, skin)

if want('lids'):
    polygonise('Bonnet', F.lid('Bonnet'), (.92, -.86, .78), (1.95, .86, 1.06), skin)
    polygonise('Tailgate', F.lid('Tailgate'), (-1.88, -.66, .64), (-1.16, .66, 1.52), skin)

AMBER, CLEAR, RED, DARK = 7, 8, 9, 10


def tail_mat(x, y, z):
    """Dark lens with a red loop along the inner edge and round the clear centre."""
    ay = np.abs(y)
    m = np.full(x.shape, DARK)
    e = F.gate_y(z)
    d = ay - e
    inside = F.tail_sd(x, y, z) < -.013
    loop = (d > .014) & (d < .042) & (z > .856) & (z < .998)
    loop |= (z > .972) & (z < .998) & (d > .014) & inside
    loop |= (np.abs(z - .869) < .0125) & (d > .014) & inside
    m[loop] = RED
    inside = F.tail_sd(x, y, z) < -.026
    m[(np.abs(z - .917) < .013) & (d > .058) & inside] = CLEAR
    m[(np.abs(z - .829) < .009) & (d > .030) & inside] = CLEAR
    return m


def fixed_glass(x, y, z):
    g = np.maximum(F.windows(x, y, z) - .003, -1.10 - x)      # the rear window lifts with the tailgate
    for outline, sign in F.DOORS.values():
        g = np.maximum(g, F.GAP - F.door_region(x, y, z, outline, sign))
    return g


glass_mat = lambda x, y, z: np.full(x.shape, GLASS)
if want('glass'):
    patch('Glass', .0075, fixed_glass, (-.2, -.76, .90), (1.25, .76, 1.50), glass_mat)
    patch('Tailgate glass', .0075, lambda x, y, z: F.backlight_cut(x, y, z) - .003, (-1.72, -.66, 1.06), (-1.15, .66, 1.42), glass_mat)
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
        ys = (.46, .90) if sy > 0 else (-.90, -.46)
        lo, hi = (1.36, ys[0], .58), (2.02, ys[1], .90)
        dark = lambda x, y, z: np.full(x.shape, GLASS)
        patch('Headlamp lens ' + s, .0005, lambda x, y, z: F.headlamp_sd(x, y, z) + .0035, lo, hi, dark)
        patch('Headlamp back ' + s, .0320, lambda x, y, z: F.headlamp_sd(x, y, z) + .0030, lo, hi, lambda x, y, z: np.full(x.shape, DARK))
        patch('Headlamp bezel ' + s, .0190, F.bezel_sd, lo, hi, dark)
        patch('Headlamp DRL ' + s, .0110, F.drl_sd, lo, hi, lambda x, y, z: np.full(x.shape, CLEAR))
        patch('Tail lamp ' + s, -.002, lambda x, y, z: F.tail_sd(x, y, z) + .0035, (-1.88, ys[0], .74), (-1.40, ys[1], 1.04), tail_mat)
        patch('Reflector ' + s, .012, lambda x, y, z: F.reflector_sd(y, z) + .002, (-1.88, ys[0], .40), (-1.50, ys[1], .50), lambda x, y, z: np.full(x.shape, RED))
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
    'handle_front': side(F.HANDLES[0][0], F.HANDLES[0][1]), 'handle_rear': side(F.HANDLES[1][0], F.HANDLES[1][1]), 'lock': side(-.165, .905),
    'hinge_front': side(.826, .72), 'hinge_rear': side(-.222, .72),
    'mirror': side(.610, 1.030), 'badge': ahead(0, .795), 'plate_front': ahead(0, .515), 'plate_rear': behind(0, .495),
    'badge_rear': behind(0, .945), 'swift': [behind(y, .965) for y in np.linspace(.500, .350, 13)], 'gate_button': behind(0, .845), 'stop': behind(0, 1.405),
    'wiper': [[above(1.105, .10), above(.985, -.19)], [above(1.030, .540), above(.985, .27)]],
    'blade': [[above(x, y) for x, y in zip(np.linspace(a, b, 5), np.linspace(c, d, 5))] for a, b, c, d in ((1.045, .885, .02, -.545), (.955, 1.060, .555, .13))],
    'rear_wiper': [behind(0, 1.160), behind(.18, 1.178)], 'rear_blade': [behind(y, z) for y, z in zip(np.linspace(.02, .335, 5), np.linspace(1.186, 1.172, 5))],
    'fog_front': ahead(.665, .435), 'projector': F.lift([(1080.5, 567.5)], .030)[0].tolist(),
    'strip': [[(p + 0.).tolist() + normal(p) for p in F.lift([(F.STRIP[0][0] * (1 - t) * (1 - h) + F.STRIP[1][0] * t * (1 - h) + F.STRIP[2][0] * t * h + F.STRIP[3][0] * (1 - t) * h,
                                                              F.STRIP[0][1] * (1 - t) * (1 - h) + F.STRIP[1][1] * t * (1 - h) + F.STRIP[2][1] * t * h + F.STRIP[3][1] * (1 - t) * h) for t in np.linspace(0, 1, 19)], .020)]
              for h in np.linspace(0, 1, 5)],
    'fog_rim': [ahead(.655 + (y - .655) * .87, .436 + (z - .436) * .84) for y, z in F.loop_points(F.FOG)],
    'fog_ribs': [[ahead(y, z) for y, z in r] for r in (((.722, .463), (.705, .468), (.660, .469), (.606, .465)), ((.716, .412), (.704, .407), (.665, .404), (.615, .400)))],
    'belt': [[side(x, F.belt_z(x) + .004) for x in np.linspace(a, b, 24)] for a, b in ((.770, -.232), (-.262, -1.185))],
    'grille': [[ahead(y, z) for y in np.linspace(-.48, .48, 97)] for z in np.linspace(.42, .755, 18)],
    'grille_rim': [ahead(*p) for p in F.outline_points(F.GRILLE)],
    'intake': [ahead(y, .335) for y in np.linspace(-.40, .40, 41)],
    'lip': [ahead(y, .297 + .55 * max(0, abs(y) - .38) ** 1.3) for y in np.linspace(-.52, .52, 61)],
    'sensors': [behind(y, z) for y, z in ((.700, .690), (.340, .625), (-.340, .625), (-.700, .690))],
    'antenna': above(-1.02, 0),
    'emblem_y': None,
}
del anchors['emblem_y']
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
