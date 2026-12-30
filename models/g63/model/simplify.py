"""Thin the parts out with meshoptimizer: python3 model/simplify.py IN OUT ERROR_MM LIB

It drops vertices but never moves one, never flips a face and weighs the surface normals
as well as the shape, so bends stay fine, flat stretches become coarse and nothing folds.
Borders between two materials keep every vertex. Hidden surfaces get a looser limit."""
import ctypes
import shutil
import sys
from pathlib import Path

import numpy as np

src, out, err = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]) / 1000
sys.path.insert(0, sys.argv[4])
from meshoptimizer._loader import lib  # noqa: E402

P, Z = ctypes.c_void_p, ctypes.c_size_t
lib.meshopt_simplifyWithAttributes.restype = Z
lib.meshopt_simplifyWithAttributes.argtypes = [P, P, Z, P, Z, Z, P, Z, P, Z, P, Z, ctypes.c_float, ctypes.c_uint, P]


def simplify(tri, v, n, weight, lock, limit, count=0):
    i, w = tri.astype(np.uint32).ravel(), np.full(3, weight, np.float32)
    dst, v, n, lock = np.zeros_like(i), np.ascontiguousarray(v), np.ascontiguousarray(n), lock.astype(np.uint8)
    k = lib.meshopt_simplifyWithAttributes(dst.ctypes.data, i.ctypes.data, len(i), v.ctypes.data, len(v), 12, n.ctypes.data, 12,
                                           w.ctypes.data, 3, lock.ctypes.data, count, limit, ABSOLUTE, None)
    return dst[:k].astype(np.int64).reshape(-1, 3)


ABSOLUTE = 1 << 2                           # the error is in metres
WEIGHT = .010                              # a turn of one radian counts like this many metres
out.mkdir(exist_ok=True)
total = 0
for p in sorted(src.iterdir()):
    if p.suffix != '.npz':
        shutil.copy(p, out / p.name)
        continue
    d = dict(np.load(p))
    v, f, fm = d['v'].astype(np.float32), d['f'].astype(np.int64), d['fm']
    if 'n' not in d or len(f) < 5000:
        shutil.copy(p, out / p.name)
        continue
    n = d['n'].astype(np.float32)
    # Even: every face round the vertex looks its way, so its field normal can be used as it is.
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    size = np.linalg.norm(fn, axis=1)
    fn /= size[:, None] + 1e-20
    even = np.ones(len(v), bool)
    for k in range(3):
        even[f[(size > 1e-7) & ((fn * n[f[:, k]]).sum(1) < .88), k]] = False
    lo, hi = np.full(len(v), 255), np.full(len(v), -1)
    np.minimum.at(lo, f.ravel(), np.repeat(fm.astype(int), 3))
    np.maximum.at(hi, f.ravel(), np.repeat(fm.astype(int), 3))
    border = lo != hi
    # A wide soft limit for what lies hidden: the inside skin and the walls behind it.
    hidden_v = ((lo == 1) & (hi == 1)) | (d['deep'] if 'deep' in d else False)
    F, M = [], []
    for s in np.unique(fm):
        own = f[fm == s]
        hid = hidden_v[own].all(1)
        loose = 3 if s == 5 or p.stem == 'Body' and s == 4 else 1          # glass, wheel houses
        for part, limit, w in ((own[~hid], err * loose, WEIGHT / loose), (own[hid], err * (8 if p.stem == 'Body' else 5), WEIGHT * .5)):
            if not len(part):
                continue
            lock = border.copy()
            used = np.unique(part)
            if hid.any() and (~hid).any():              # and where the two halves meet
                a, b = np.zeros(len(v), bool), np.zeros(len(v), bool)
                a[own[hid]] = True
                b[own[~hid]] = True
                lock |= a & b
            job = np.searchsorted(used, part), v[used], n[used], w, lock[used]
            g = simplify(*job, limit)
            # The limit counts the shape only. For painted skin the first pass sets the budget, and the second
            # spends half as much again where the normals need it, so the reflections run evenly.
            if s == 0 and limit == err:
                g = simplify(*job, limit * 3, int(g.size * (1.3 if p.stem == 'Body' else 1.5)))
            g = used[g]
            F.append(g)
            M.append(np.full(len(g), s, np.uint8))
    F, M = np.concatenate(F), np.concatenate(M)
    keep, G = np.unique(F, return_inverse=True)
    r = {k: d[k][keep] for k in d if k not in ('f', 'fm')}
    np.savez_compressed(out / p.name, f=G.reshape(-1, 3).astype(np.int32), fm=M, even=even[keep], **r)
    total += len(F)
    print(f'{p.stem}: {len(f)} -> {len(F)} ', {int(s): int((M == s).sum()) for s in np.unique(M)}, flush=True)
print('total', total)
