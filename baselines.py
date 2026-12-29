"""Simple forecasts to compare with, trained on the same monsoons.   python baselines.py 2021

last image     the present state, turned into a chance by logistic regression
moving clouds  the same plus the blocked share at the place from which the clouds arrive
boosted trees  all inputs of the network in tabular form
"""
import sys, time
import numpy as np, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from monsoonlink import fields as FI, table as T

rng = np.random.default_rng(0)


class Tab:
    def __init__(self):
        z = np.load("work/towns.npz")
        self.x = np.where(np.isnan(z["db"]), np.nan, z["db"] > T.MARGIN).astype("f4")
        self.seen = z["seen"]
        self.src, self.age = FI.newest(self.seen)
        f = np.load("work/features.npz")
        self.near, self.up, self.motion, self.weather = f["near"], f["up"], np.load("work/motion.npy"), FI.Weather()

    def times(self, years):
        k = np.arange(T.ROWS)
        return k[np.isin(T.year_of(k), years) & self.seen[self.src] & (self.age <= 2) & (k % T.SEASON >= 5) & (k % T.SEASON < T.SEASON - T.LEADS[-1])]

    def common(self, k):
        n = len(T.TOWNS)
        now = np.stack([self.x[self.src[k - l]] for l in range(4)], -1)
        rep = lambda a: np.broadcast_to(a[:, None], (len(k), n, a.shape[-1]))
        place = np.broadcast_to(np.stack([T.LAT, T.LON], -1), (len(k), n, 2))
        w = self.weather.at(k, T.LAT, T.LON)
        return now, self.near[self.src[k]], self.near[self.src[k - 2]], rep(T.clock(k)), rep(self.motion[k]), place, w

    def table(self, kind, c, k, l, live):
        now, near, old, clock, mot, place, w = c
        up = self.up[k, l]
        live = live[..., None]
        if kind == "trees":
            return np.concatenate([now, near, old, up, clock, mot, place, w, live], -1).astype("f4")
        now0, see = np.nan_to_num(now[..., :1], nan=1.0), (~np.isnan(live)).astype("f4")
        parts = [now0, clock[..., 4:], np.nan_to_num(live) * see, see] + ([near[..., :4], up] if kind == "motion" else [])
        return np.concatenate(parts, -1).astype("f4")


if __name__ == "__main__":
    leave = int(sys.argv[1])
    kinds = sys.argv[2].split(",") if len(sys.argv) > 2 else ["last", "motion", "trees"]
    threads = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    d = Tab()
    tr, te = d.times([y for y in T.YEARS if y != leave]), d.times([leave])
    tr = np.sort(rng.choice(tr, min(len(tr), 14000), replace=False))
    live = d.x[tr + 1].copy()
    live[rng.random(live.shape) > 0.4] = np.nan
    ctr, cte = d.common(tr), d.common(te)
    out = {q: np.empty((2, len(te), len(T.LEADS), len(T.TOWNS)), "f4") for q in kinds}
    for l, lead in enumerate(T.LEADS):
        y = d.x[tr + lead]
        ok = ~np.isnan(y)
        for q in kinds:
            a = d.table(q, ctr, tr, l, live)[ok]
            if q == "trees":
                m = lgb.LGBMClassifier(n_estimators=220, learning_rate=0.06, num_leaves=40, min_child_samples=300, subsample=0.5, subsample_freq=1,
                                       colsample_bytree=0.6, n_jobs=threads, verbose=-1, random_state=0).fit(a, y[ok])
                f = lambda v: m.booster_.predict(v, num_threads=threads)
            else:
                m = LogisticRegression(max_iter=200).fit(a[::3], y[ok][::3])
                f = lambda v: m.predict_proba(v)[:, 1]
            for use in (0, 1):
                lv = d.x[te + 1] if use else np.full((len(te), len(T.TOWNS)), np.nan, "f4")
                b = d.table(q, cte, te, l, lv)
                out[q][use, :, l] = f(b.reshape(-1, b.shape[-1])).reshape(len(te), -1)
    for q in kinds:
        t = np.stack([d.x[te + l] for l in T.LEADS], 1)
        print(leave, q, "Brier", np.round(np.nanmean((out[q][0] - t) ** 2, (0, 2)), 4)[[0, 3, 7]], flush=True)
        np.savez_compressed(f"work/pred_{q}_{leave}.npz", k=te, p=out[q].astype("f2"))
