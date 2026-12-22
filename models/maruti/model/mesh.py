"""Polygonise the Maruti 800 field into named parts for BlenderCLI.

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
    fn = lambda x, y, z: F.solid(x, y, z) + F.SHELL * .45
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


TAILGATE_X = F.PchipInterpolator([.78, .871, .97, 1.115, 1.249, 1.356, 1.385], [-1.504, -1.480, -1.430, -1.337, -1.235, -1.120, -1.065])


def bonnet_rear(y):
    return .862 - .10 * y * y


def bonnet_side(x):
    return np.interp(x, [.80, .84, 1.01, 1.24, 1.43, 1.546], [.575, .583, .605, .615, .612, .586])


def skin(x, y, z):
    m = np.full(x.shape, PAINT)
    inner = F.solid(x, y, z) < -F.SHELL * .5
    e = .003
    g = np.stack([F.solid(x + e, y, z) - F.solid(x - e, y, z),
                  F.solid(x, y + e, z) - F.solid(x, y - e, z),
                  F.solid(x, y, z + e) - F.solid(x, y, z - e)])
    g /= np.linalg.norm(g, axis=0) + 1e-12
    side = np.minimum(np.minimum(F.side_cut(x, y, z, F.FRONT_WINDOW), F.side_cut(x, y, z, F.REAR_WINDOW)),
                      F.side_cut(x, y, z, F.QUARTER_WINDOW))
    ends = np.minimum(F.screen_cut(x, y, z), F.backlight_cut(x, y, z))
    side_w = side / np.maximum(np.abs(g[1]), .3)
    ends_w = ends / np.maximum(np.abs(g[0]), .3)
    ay = np.abs(y)
    # The roof panel inside the drip rails can take its own colour.
    roof = (z > 1.36) & (g[2] > .8) & (x < .2) & (x > -1.0)
    m[roof] = ROOF
    # Black rubber round all the glass, and a body-coloured frames between the doors.
    quarter = F.side_cut(x, y, z, F.QUARTER_WINDOW) / np.maximum(np.abs(g[1]), .3)
    m[(side_w < .007) & (side_w >= -.008)] = SEAL
    m[(quarter < .018) & (quarter >= -.008)] = SEAL
    m[(ends_w < .024) & (ends_w >= -.008)] = SEAL
    t = .0042
    # Bonnet: shut lines along the wing tops, across the front above the lamps and at the cowl.
    br = bonnet_rear(y)
    bs = bonnet_side(x)
    bon = ((np.abs(ay - bs) < t) & (x > bonnet_rear(.58)) & (z > .69) & (g[2] > .25)) | \
          ((np.abs(x - br) < t) & (ay < .578) & (z > .85))
    # Black cowl panel between the bonnet and the windscreen rubber.
    cowl = (x < br) & (x > .55) & (ay < .6) & (z > .88) & (z < .99) & (g[2] > .3) & (ends_w > .01)
    # Body-coloured cowl with two groups of black vent slits along its front edge.
    vent = cowl & (x > br - .062) & (x < br - .03) & (ay > .07) & (ay < .46) & (np.mod(ay * 55, 1) < .5)
    m[vent] = BLACK
    # Tailgate: hinge line on the roof, sides down the C-pillars, bottom over the bumper.
    # Its side shut lines run down the C-pillars to the outer ends of the lamps.
    tx = TAILGATE_X(np.clip(z, .78, 1.385))
    thin = np.maximum(np.sqrt(np.maximum(1 - g[0] ** 2, 0)), .2)
    tg = ((np.abs(x - tx) < t * thin) & (ay > .42) & (z > .803) & (x < -1.065)) | ((np.abs(x + 1.065) < t) & (ay < .47) & (z > 1.36))
    flap = (y > .5) & (np.abs(F.rbox2(x + 1.322, z - .772, .058, .056, .014)) < .0022)
    m[bon | tg | flap] = SEAL
    pocket = ((x > 1.3) & ((F.headlamp_sd(y, z) < .004) | (F.grille_sd(y, z) < .008))) | \
             ((x < -1.42) & (F.tail_sd(y, z) < .004))
    m[pocket & (F.lower_outer(x, y, z) < -.002)] = BLACK
    # The bonnet's front edge is cut round the lamps and dips between them: all black below it.
    face = (x > 1.45) & (np.minimum(F.headlamp_sd(y, z) - .003, F.grille_sd(y, z) - .008) < .004)
    m[face] = BLACK
    m[F.wheelhouse(x, y, z) > -.009] = BLACK
    m[inner] = TRIM
    return m


box_lo, box_hi = (-1.66, -.78, .18), (1.70, .78, 1.45)
polygonise('Body', F.body, box_lo, box_hi, skin)


def fixed_glass(x, y, z):
    g = F.windows(x, y, z) + .004
    for outline, sign in F.DOORS.values():
        g = np.maximum(g, F.GAP - F.door_region(x, y, z, outline, sign))
    return g


sheet('Glass', fixed_glass, (-1.6, -.76, .86), (.9, .76, 1.44))
for name, (outline, sign) in F.DOORS.items():
    xs = [p[0] for p in outline[0]]
    ylo, yhi = (.3, .78) if sign > 0 else (-.78, -.3)
    lo, hi = (min(xs) - .05, ylo, .2), (max(xs) + .05, yhi, 1.42)
    polygonise(name, F.door(name), lo, hi, skin)
    sheet(name + ' glass', lambda x, y, z, o=outline, s=sign: np.maximum(
        F.windows(x, y, z) + .004, F.door_region(x, y, z, o, s) + F.GAP), lo, hi)


def bumper_grid(sign, n=121):
    """Rows of points along a bumper, one per section point: each is the plan outline set in by
    that point's depth and cut off where the wheel arch crosses its height."""
    from skimage.measure import find_contours
    fx, G = abs(F.BUMPER[sign]), .002
    xs, ys = np.arange(1.0, fx + .06, G), np.arange(-.9, .9 + G, G)
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    ay = np.abs(Y)
    g = F.smax((X - (fx - .075 * (ay / .73) ** 2)) * .98, ay - F.BUMPER_SIDE + .02 * F.sstep(1.45, 1.25, X), .17)
    rows = []
    for depth, z in F.bumper_section(sign):
        c = max(find_contours(g, -depth * .9), key=len)
        p = np.stack([xs[0] + c[:, 0] * G, ys[0] + c[:, 1] * G], 1)
        p = p[p[:, 0] >= F.bumper_end(sign, z)]
        p = p[np.argsort(np.arctan2(p[:, 1], p[:, 0] - 1.0))]
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        t = np.linspace(0, d[-1], n)
        rows.append(np.stack([sign * np.interp(t, d, p[:, 0]), np.interp(t, d, p[:, 1]), np.full(n, z)], 1).round(5).tolist())
    return rows


S = F.solid
O = F.outer


def normal(p, fn=S, e=.003):
    x, y, z = p
    g = np.array([fn(x + e, y, z) - fn(x - e, y, z), fn(x, y + e, z) - fn(x, y - e, z), fn(x, y, z + e) - fn(x, y, z - e)], float)
    return (g / np.linalg.norm(g)).round(4).tolist()


def wrap_grid(centre, a0, a1, zs, keep, n=24, fn=O):
    """Lens surfaces that wrap round a corner: for each height, rays fanned out in plan from a
    point inside the body find the skin; the run of points that `keep` accepts is resampled evenly."""
    rows = []
    for z in zs:
        pts = []
        for a in np.linspace(a0, a1, 160):
            d = (np.cos(a), np.sin(a), 0)
            p = F.surface(fn, (centre[0], centre[1], z), d, length=.6, steps=120)
            pts.append(p)
        pts = np.array([p for p in pts if keep(*p)])
        d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        s = np.linspace(0, d[-1], n)
        row = np.stack([np.interp(s, d, pts[:, k]) for k in range(3)], 1)
        rows.append([list(map(float, q)) + normal(q, fn) for q in row])
    return rows


anchors = {
    'mirror': F.surface(S, (.52, 1.1, .955), (0, -1, 0)),
    'handle_front': F.surface(S, (-.052, 1.1, .803), (0, -1, 0)),
    'handle_rear': F.surface(S, (-.938, 1.1, .812), (0, -1, 0)),
    'hinge_front': F.surface(S, (.690, 1.1, .62), (0, -1, 0)),
    'hinge_rear': F.surface(S, (-.250, 1.1, .62), (0, -1, 0)),
    'marker': F.surface(S, (1.432, 1.1, .652), (0, -1, 0)),
    'wiper': [F.surface(S, (1.2, y, .985), (-1, 0, 0), length=1.0, steps=200) for y in (.06, .5, -.48, -.04)],
    'plate_rear': F.surface(S, (-2.0, 0, .735), (1, 0, 0), length=1.0),
    'tail_handle': F.surface(S, (-2.0, 0, .848), (1, 0, 0), length=1.0),
    'flap': F.surface(S, (-1.322, 1.1, .772), (0, -1, 0)),
    'badge': F.surface(S, (1.50, 0, 1.2), (0, 0, -1), length=1.0, steps=200),
    'rear_wiper': [F.surface(S, (-2.0, y, z), (1, 0, 0), length=1.0, steps=200) for y, z in ((-.08, .880), (.40, .962))],
    'division': [F.surface(S, (-.82, 1.1, z), (0, -1, 0)) for z in (F.WIN_Z0 - .004, F.WIN_Z1 + .004)],
    'cowl': [F.surface(S, (x, 0, 1.3), (0, 0, -1)) for x in (.86, .80)],
    'headlamp': wrap_grid((1.30, F.HEAD_Y0, 0), -.05, 1.5, np.linspace(F.HEAD_Z0 + .004, F.HEAD_Z1 - .004, 9),
                          lambda x, y, z: y >= F.HEAD_Y0 + .004 and y <= F.HEAD_Y1 - .002),
    'grille': [[F.surface(O, (2.0, y, z), (-1, 0, 0), length=1.0, steps=200) for y in np.linspace(-F.GRILLE_Y, F.GRILLE_Y, 25)]
               for z in np.linspace(F.GRILLE_Z0 + .006, F.GRILLE_Z1 - .006, 7)],
    'tail': wrap_grid((-1.30, .45, 0), np.pi + .40, np.pi / 2 - .1,
                      np.r_[np.linspace(F.TAIL_Z0 + .004, .652, 4), np.linspace(.657, .727, 3), np.linspace(.732, F.TAIL_Z1 - .004, 4)],
                      lambda x, y, z: y >= F.TAIL_Y0 + .004 and x <= -1.503, n=20),
}
for k in ('plate_rear', 'flap', 'marker', 'mirror', 'tail_handle', 'badge'):
    anchors[k + '_n'] = normal(anchors[k])


def shoulder(x, rise=.7):
    for z in np.arange(1.30, 1.42, .002):
        ys = np.linspace(1.0, 0, 500)
        v = S(np.full_like(ys, x), ys, np.full_like(ys, z))
        i = np.argmax(v < 0)
        if v[i] >= 0:
            return None
        p = [x, float(ys[i]), float(z)]
        n = normal(p)
        if n[2] / np.hypot(n[1], n[2]) > rise:
            return p + n
    return None


anchors['gutter'] = [q for q in (shoulder(x) for x in np.linspace(.22, -.98, 40)) if q]
anchors['xmap'] = [F._XD[::10].round(5).tolist(), F._XA[::10].round(5).tolist()]
anchors['bumper_front'] = bumper_grid(1)
anchors['bumper_rear'] = bumper_grid(-1)
(out / 'anchors.json').write_text(json.dumps(anchors, indent=1))
print(json.dumps({k: v for k, v in anchors.items() if k in ('mirror', 'handle_front', 'hinge_front', 'hinge_rear', 'plate_rear', 'wiper')}))

# Contact shadow: occupancy below the sills, blurred more the higher it sits.
G = .01
gx, gy = np.arange(-3.2, 3.2, G), np.arange(-1.6, 1.6, G)
shade = np.zeros((len(gy), len(gx)))
for z in np.arange(.22, .9, .04):
    occ = (F.solid(gx[None, :], gy[:, None], z) < 0).astype(float)
    shade += gaussian_filter(occ, (z * .55 + .03) / G) * np.exp(-(z - .22) / .28) * .22
for sx in (1, -1):
    for sy in (1, -1):
        tyre = ((np.abs(gx[None, :] - F.AXLES[0 if sx > 0 else 1]) < .15) & (np.abs(gy[:, None] - sy * F.TRACK_Y) < .068)).astype(float)
        shade += gaussian_filter(tyre, .05 / G) * .9 + gaussian_filter(tyre, .016 / G) * .6
shade = np.clip(shade, 0, 1)
img = (255 * (1 - shade) ** 1.0).astype(np.uint8)
iio.imwrite(out / 'ground.png', img)
print('ground.png', img.shape)
