"""Mesh every piece of the player with marching cubes.

Run with system Python (numpy, scikit-image):
    python3 blender/make_body_mesh.py build/body_hi.npz [piece ...]

The distance field is sampled coarse-to-fine: a grid 4x coarser first, then the fine grid only
in coarse cells near the surface (|d| under the coarse cell diagonal plus a margin). Far from the
surface the fine samples just take the sign, which is all marching cubes needs there.
"""
import sys, os, time
import numpy as np
from multiprocessing import Pool
from skimage.measure import marching_cubes

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sdf_body as B

K = 4   # coarse factor


def eval_points(args):
    name, p = args
    return B.PIECES[name][0](p).astype(np.float32)


def eval_grid(pool, name, xs, ys, zs):
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing='ij')
    p = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    parts = np.array_split(p, max(8, len(p) // 200000))
    return np.concatenate(pool.map(eval_points, [(name, q) for q in parts])).reshape(X.shape)


def mesh_piece(pool, name):
    fn, mat, lo, hi, step = B.PIECES[name]
    lo, hi = np.array(lo, float), np.array(hi, float)
    n = np.ceil((hi - lo) / step).astype(int) + 1
    n = ((n + K - 1) // K) * K + 1                      # fine grid aligned to the coarse one
    t = time.time()
    cs = [lo[i] + np.arange((n[i] - 1) // K + 1) * step * K for i in range(3)]
    coarse = eval_grid(pool, name, *cs)
    band = step * K * 1.8 + 0.02
    # a coarse cell is "near" if any of its 8 corners is within the band
    near_c = np.abs(coarse) < band
    cell = np.zeros(np.array(coarse.shape) - 1, bool)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                cell |= near_c[dx:dx + cell.shape[0], dy:dy + cell.shape[1], dz:dz + cell.shape[2]]
    # fine volume: default to the sign of the nearest coarse sample, refine near cells
    fine = np.repeat(np.repeat(np.repeat(np.sign(coarse), K, 0), K, 1), K, 2)[:n[0], :n[1], :n[2]].astype(np.float32)
    fine[fine == 0] = 1.0
    idx = np.argwhere(cell)
    pts, where = [], []
    off = np.stack(np.meshgrid(np.arange(K + 1), np.arange(K + 1), np.arange(K + 1), indexing='ij'), -1).reshape(-1, 3)
    fi = (idx[:, None, :] * K + off[None, :, :]).reshape(-1, 3)
    fi = np.unique(fi, axis=0)
    fi = fi[(fi < n).all(1)]
    p = lo + fi * step
    parts = np.array_split(p, max(8, len(p) // 200000))
    vals = np.concatenate(pool.map(eval_points, [(name, q) for q in parts]))
    fine[fi[:, 0], fi[:, 1], fi[:, 2]] = vals
    vol = np.pad(fine, 1, constant_values=1.0)
    v, f, _, _ = marching_cubes(vol, 0.0, spacing=(step, step, step))
    v += lo - step
    print(f'{name:11s} grid {tuple(n)} refined {len(fi)} pts -> {len(f)} tris in {time.time() - t:.1f}s', flush=True)
    return v.astype(np.float32), f.astype(np.int32)


def main(out, names):
    data = dict(np.load(out)) if os.path.exists(out) and names else {}
    with Pool(os.cpu_count()) as pool:
        for n in names or list(B.PIECES):
            v, f = mesh_piece(pool, n)
            data[n + '_v'], data[n + '_f'] = v, f
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    np.savez_compressed(out, **data)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
