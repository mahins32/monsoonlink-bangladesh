"""Cloud maps, cloud motion and the official weather forecast, ready for training."""
import glob, os
from datetime import datetime, timedelta
import numpy as np
from . import clouds as C, geometry as G, table as T

R0, R1, C0, C1 = 0, 100, 6, 78              # part of the coarse map that is used (cells of 4 x 4 pixels)


def pack(folder="work"):
    """Join the day files into arrays on disk that several processes can share."""
    n = T.ROWS
    a = {"blocked": np.lib.format.open_memmap(f"{folder}/blocked.npy", "w+", "u1", (n, 400, 50)),
         "top": np.lib.format.open_memmap(f"{folder}/top.npy", "w+", "u1", (n, 100, 100)),
         "thin": np.lib.format.open_memmap(f"{folder}/thin.npy", "w+", "u1", (n, 100, 100))}
    seen = np.zeros(n, bool)
    db = np.full((n, len(T.TOWNS)), np.nan, "f4")
    naive = db.copy()
    for f in sorted(glob.glob(f"{folder}/day/????-??-??.npz")):
        z = np.load(f)
        k = z["k"]
        seen[k] = True
        for v in a:
            a[v][k] = z[v]
        db[k], naive[k] = z["db"], z["naive"]
    np.savez(f"{folder}/towns.npz", seen=seen, db=db, naive=naive)
    return seen


def newest(seen):
    """Row of the newest image that had arrived at every step, and its age in steps. Never crosses a year."""
    n = np.arange(T.ROWS)
    last = np.where(seen, n, -1)
    last = np.maximum.accumulate(last)
    last = np.where(last // T.SEASON == n // T.SEASON, last, n)
    return last, n - last


def cell(lat, lon):
    """Position of a ground point in the pixel window (row, column)."""
    r, c = G.pixel(G.ecef(np.asarray(lat, float), np.asarray(lon, float)))
    return r - C.ROWS[0], c - C.COLS[0]


def flow(top, thin, blocked_mean, src, reach=6):
    """Cloud motion in coarse cells per step from two images 40 minutes apart (block matching over the country)."""
    r, c = cell(T.LAT, T.LON)
    ctr = int(round(r.mean() / 4)), int(round(c.mean() / 4))
    h, w = 30, 20
    r0, c0 = np.clip(ctr[0] - h, reach, 100 - reach - 2 * h), np.clip(ctr[1] - w, reach, 100 - reach - 2 * w)
    out = np.zeros((len(src), 2), "f4")
    img = lambda k: blocked_mean(k) + top[k].astype("f4") / 255
    keep = {}
    for k in range(2, len(src)):
        i1, i0 = src[k], src[k - 2]
        if k % T.SEASON < 2 or i1 == i0:
            out[k] = out[k - 1] * 0.9 if k % T.SEASON else 0
            continue
        new = keep.pop(i1, None) if i1 in keep else img(i1)
        old = keep[i0] if i0 in keep else img(i0)
        keep = {i1: new, i0: old, **{q: v for q, v in keep.items() if q >= i0}}
        a = new[r0:r0 + 2 * h, c0:c0 + 2 * w]
        if a.std() < 0.03:
            out[k] = out[k - 1] * 0.9
            continue
        a = (a - a.mean()).ravel()
        b = np.lib.stride_tricks.sliding_window_view(old[r0 - reach:r0 + 2 * h + reach, c0 - reach:c0 + 2 * w + reach], (2 * h, 2 * w))
        b = b[::-1, ::-1].reshape((2 * reach + 1) ** 2, -1)
        s = ((b @ a) / a.size / (b.std(1) + 1e-3)).reshape(2 * reach + 1, -1)
        i, j = np.unravel_index(s.argmax(), s.shape)
        d = np.array([i, j], float)
        if 0 < i < 2 * reach:
            l, u = s[i - 1, j], s[i + 1, j]; d[0] += 0.5 * (l - u) / (l - 2 * s[i, j] + u - 1e-9)
        if 0 < j < 2 * reach:
            l, u = s[i, j - 1], s[i, j + 1]; d[1] += 0.5 * (l - u) / (l - 2 * s[i, j] + u - 1e-9)
        out[k] = 0.5 * out[k - 1] + 0.5 * (d - reach) / 2
    return out


class Weather:
    """Newest official forecast (NOAA GFS) that was public when a decision was made: total, low and high cloud
    1, 2 and 3 hours after the image. A model run counts as public five hours after its start."""

    def __init__(self, folder="work"):
        self.cyc = {}
        for f in sorted(glob.glob(f"{folder}/gfs/*.npz")):
            z = np.load(f)
            for (d, h, lead), a in zip(z["k"], z["z"]):
                self.cyc.setdefault(datetime.fromisoformat(str(d)) + timedelta(hours=int(h)), {})[int(lead)] = a
        self.cache = {}

    def grid(self, k):
        """(9, 33, 45) fields for the image of row k, or None when no forecast is in the archive."""
        t = T.when(k)
        now = t + timedelta(minutes=25)
        c = now - timedelta(hours=5)
        c = c.replace(hour=c.hour // 6 * 6, minute=0, second=0)
        for back in range(4):
            q = c - timedelta(hours=6 * back)
            if len(self.cyc.get(q, ())) == 5:
                out = []
                for hour in (1, 2, 3):
                    lead = np.clip((t - q).total_seconds() / 3600 + hour, 5, 13)
                    a = int(min(5 + 2 * ((lead - 5) // 2), 11))
                    w = (lead - a) / 2
                    out.append((1 - w) * self.cyc[q][a].astype("f4") + w * self.cyc[q][a + 2])
                return np.stack(out, 1).reshape(9, 33, 45) / 100

    def at(self, k, lat, lon):
        """(rows, places, 9), nan when missing."""
        y, x = (28 - np.asarray(lat)) / 0.25, (np.asarray(lon) - 84) / 0.25
        i, j = y.astype(int), x.astype(int)
        u, v = y - i, x - j
        out = np.full((len(k), len(i), 9), np.nan, "f4")
        for n, q in enumerate(k):
            a = self.grid(q)
            if a is not None:
                out[n] = (a[:, i, j] * (1 - u) * (1 - v) + a[:, i + 1, j] * u * (1 - v) + a[:, i, j + 1] * (1 - u) * v + a[:, i + 1, j + 1] * u * v).T
        return out
