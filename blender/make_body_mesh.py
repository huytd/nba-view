"""Mesh every piece of the stylized player with marching cubes.

Run with system Python (numpy, scikit-image):
    python3 blender/make_body_mesh.py build/body_hi.npz [piece ...]
"""
import sys, os, time
import numpy as np
from multiprocessing import Pool
from skimage.measure import marching_cubes

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sdf_body as B


def eval_slab(args):
    name, xs, ys, zs = args
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing='ij')
    p = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    return B.PIECES[name][0](p).reshape(X.shape).astype(np.float32)


def mesh_piece(pool, name):
    fn, mat, lo, hi, step = B.PIECES[name]
    lo, hi = np.array(lo), np.array(hi)
    xs, ys, zs = (np.arange(lo[i], hi[i] + step, step) for i in range(3))
    t = time.time()
    chunks = np.array_split(np.arange(len(zs)), max(8, len(zs) // 8))
    vol = np.concatenate(pool.map(eval_slab, [(name, xs, ys, zs[c]) for c in chunks]), axis=2)
    # close the volume so pieces touching the bounds stay watertight
    vol = np.pad(vol, 1, constant_values=1.0)
    v, f, _, _ = marching_cubes(vol, 0.0, spacing=(step, step, step))
    v += lo - step
    print(f'{name:11s} grid {vol.shape} -> {len(f)} tris in {time.time() - t:.1f}s')
    return v.astype(np.float32), f.astype(np.int32)


def main(out, names):
    data = dict(np.load(out)) if os.path.exists(out) and names else {}
    with Pool(os.cpu_count()) as pool:
        for n in names or list(B.PIECES):
            v, f = mesh_piece(pool, n)
            data[n + '_v'], data[n + '_f'] = v, f
    np.savez_compressed(out, **data)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
