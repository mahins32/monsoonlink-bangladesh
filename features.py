"""Cloud motion and the inputs of the simple forecasts for all towns. Runs once after the images are packed."""
import sys
from multiprocessing import Pool
import numpy as np
from scipy.ndimage import uniform_filter
from monsoonlink import fields as FI, table as T

_g = {}


def init():
    _g.update(b=np.load("work/blocked.npy", mmap_mode="r"), top=np.load("work/top.npy", mmap_mode="r"), thin=np.load("work/thin.npy", mmap_mode="r"),
              **dict(zip(("src", "age"), FI.newest(np.load("work/towns.npz")["seen"]))), seen=np.load("work/towns.npz")["seen"])


def mean4(k):
    return np.unpackbits(_g["b"][k], axis=-1).reshape(100, 4, 100, 4).mean((1, 3), dtype="f4")


def motion(year):
    init() if not _g else None
    k = T.rows_of(year)
    off = k[0]
    if not _g["seen"][k].any():
        return np.zeros((len(k), 2), "f4")
    return FI.flow(_g["top"][k[0]:k[-1] + 1], None, lambda i: mean4(i + off), np.maximum(_g["src"][k] - off, 0))


def rest(a):
    k0, k1, mot = a
    init() if not _g else None
    r, c = FI.cell(T.LAT, T.LON)
    i, j = np.rint(r).astype(int), np.rint(c).astype(int)
    rc = np.stack([(r + .5) / 4 - .5, (c + .5) / 4 - .5], -1)
    n, L = k1 - k0, np.array(T.LEADS)
    near, up = np.empty((n, len(i), 6), "f4"), np.empty((n, len(L), len(i), 2), "f4")
    for m in range(n):
        s = _g["src"][k0 + m]
        if _g["age"][k0 + m] > 12 or not _g["seen"][s]:
            near[m], up[m] = 0, 0
            continue
        f = mean4(s)
        g = [f, uniform_filter(f, 3, mode="nearest"), uniform_filter(f, 9, mode="nearest"), uniform_filter(f, (21, 13), mode="nearest")]
        ci, cj = i // 4, j // 4
        for q in range(4):
            near[m, :, q] = g[q][ci, cj]
        near[m, :, 4], near[m, :, 5] = _g["top"][s][ci, cj] / 255, _g["thin"][s][ci, cj] / 255
        p = rc[None] - mot[m] * L[:, None, None]
        a_, b_ = np.clip(np.rint(p[..., 0]), 0, 99).astype(int), np.clip(np.rint(p[..., 1]), 0, 99).astype(int)
        up[m, ..., 0], up[m, ..., 1] = g[1][a_, b_], g[2][a_, b_]
    return near, up


if __name__ == "__main__":
    with Pool(4) as p:
        mot = np.concatenate(p.map(motion, T.YEARS, chunksize=1))
        np.save("work/motion.npy", mot)
        cut = np.arange(0, T.ROWS + 1, 1098)
        out = p.map(rest, [(a, b, mot[a:b]) for a, b in zip(cut[:-1], cut[1:])], chunksize=1)
    np.savez("work/features.npz", near=np.concatenate([o[0] for o in out]), up=np.concatenate([o[1] for o in out]))
    print("motion", np.abs(mot).mean(0), "cells per step")
