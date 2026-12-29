"""Follow the laser path of every pixel and every town through each cloud image.

Writes for every image: the loss at the towns, a 400 x 400 map of blocked paths, and coarse maps of
cloud top height and thin ice cloud. Run it again while the download is going on: finished days are skipped.
"""
import glob, os, sys
from datetime import datetime
from multiprocessing import Pool
import numpy as np
from monsoonlink import clouds as C, table as T

_c = {}


def one_day(path):
    out = path.replace("raw", "day").replace("a.npz", ".npz")
    if not _c:
        la, lo = C.pixel_grid()
        _c.update(all=C.PathLoss(la.astype("f8"), lo), own=C.PathLoss(T.LAT, T.LON), naive=C.PathLoss(T.LAT, T.LON, slant=False))
    z = np.load(path)
    day = datetime.fromisoformat(os.path.basename(path)[:10])
    k, db, nv, bl, top, thin = [], [], [], [], [], []
    M, H, D = z["m"], z["h"], z["c"]
    for i, t in enumerate(z["t"]):
        m, h, c = M[i], H[i], D[i]
        if (m < 0).mean() > 0.2:
            continue
        k.append(T.row(day.replace(hour=int(t[:2]), minute=int(t[2:]))))
        full = _c["all"](m, h, c)
        own = _c["own"](m, h, c)
        db.append(own), nv.append(_c["naive"](m, h, c))
        bl.append(np.packbits(full > T.MARGIN, axis=-1))
        cloudy = (m >= 2) & (h != 255)
        f = np.stack([np.where(cloudy, h, 0) / 180.0, np.where(cloudy & (c != 255), np.minimum(c, 80), 0) / 80.0])
        f = np.rint(255 * np.clip(f.reshape(2, 100, 4, 100, 4).mean((2, 4)), 0, 1)).astype("u1")
        top.append(f[0]), thin.append(f[1])
    if k:
        np.savez(out + ".tmp.npz", k=np.array(k), db=np.stack(db).astype("f2"), naive=np.stack(nv).astype("f2"), blocked=np.stack(bl), top=np.stack(top), thin=np.stack(thin))
        os.replace(out + ".tmp.npz", out)
    return path


if __name__ == "__main__":
    os.makedirs("work/day", exist_ok=True)
    todo = [p for p in sorted(glob.glob("work/raw/????-??-??a.npz")) if not os.path.exists(p.replace("raw", "day").replace("a.npz", ".npz"))]
    todo = todo[:int(sys.argv[2])] if len(sys.argv) > 2 else todo
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as p:
        n = sum(1 for _ in p.imap_unordered(one_day, todo))
    print(n, "days done")
