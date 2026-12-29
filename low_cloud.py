"""How much low cloud does the satellite miss, and can that be predicted?

Every report of a weather observer is matched with the laser path of the same town and time. The model
sees only what an operator has at the moment of a decision: the image 40 minutes before the slot, the
official weather forecast, the clock, and ground reports that are at least one hour old.
Tests leave out a whole monsoon, and in a second run also the tested towns.
"""
import json
import numpy as np, pandas as pd, lightgbm as lgb
from monsoonlink import clouds as C, fields as FI, geometry as G, table as T

YEARS = (2020, 2023, 2024, 2025)            # monsoons with reports from nearly all towns
GROUPS = {"satellite": range(0, 14), "+ weather model": range(0, 23), "+ last ground report": range(0, 26), "+ habit of the town": range(0, 27)}


def reports():
    """(rows, towns) low cloud cover from 0 to 1 at the hours of the reports, nan elsewhere."""
    g = pd.read_pickle("work/low.pkl").dropna(subset=["low"])
    g = g[g.row >= 0]
    out = np.full((T.ROWS, len(T.TOWNS)), np.nan, "f4")
    out[g.row.values, g.town.values] = g.low.values
    return out


def between(h):
    """Low cloud cover at every step: a straight line between two reports three hours apart."""
    out = h.copy()
    a, b = h[:-9:9], h[9::9]
    for m in range(1, 9):
        q = out[m::9][:len(a)]
        q[:] = a + (b - a) * m / 9
    cross = np.arange(T.ROWS) // T.SEASON != (np.arange(T.ROWS) // 9 * 9 + 9) // T.SEASON
    out[cross & (np.arange(T.ROWS) % 9 > 0)] = np.nan
    return out


def last_report(h, k, wait=3):
    """Newest report of each town that is at least `wait` steps old, with its age in steps."""
    r = (k - wait) // 9 * 9
    val, age = np.full((len(k), h.shape[1]), np.nan, "f4"), np.full((len(k), h.shape[1]), np.nan, "f4")
    for back in range(3):
        q = r - 9 * back
        ok = (q >= 0) & (q // T.SEASON == k // T.SEASON)
        v = np.where(ok[:, None], h[np.maximum(q, 0)], np.nan)
        new = np.isnan(val) & ~np.isnan(v)
        val[new] = v[new]
        age[new] = np.broadcast_to((k - q)[:, None], v.shape)[new]
    return val, age


class Inputs:
    def __init__(self):
        z = np.load("work/towns.npz")
        self.db, self.src = z["db"], FI.newest(z["seen"])[0]
        self.near = np.load("work/features.npz")["near"]
        self.weather = FI.Weather()
        self.h = reports()

    def __call__(self, k, habit, towns=None):
        """Inputs for the slots k: (slots, towns, 27)."""
        s, n = self.src[np.maximum(k - T.AGE, 0)], len(T.TOWNS)
        clock = np.broadcast_to(T.clock(k)[:, None], (len(k), n, 6))
        place = np.broadcast_to(np.stack([T.LAT, T.LON - 90.4 + 0 * T.LAT], -1)[:, :1], (len(k), n, 1))
        w = self.weather.at(k - T.AGE, T.LAT, T.LON)
        v, age = last_report(self.h, k)
        other = np.nanmean(np.where(np.isnan(v), np.nan, v - habit), 1, keepdims=True) if np.isfinite(v).any() else np.nan
        return np.concatenate([np.nan_to_num(self.db[s], nan=-1)[..., None], self.near[s], clock, place, w, v[..., None], age[..., None],
                               np.broadcast_to(other, v.shape)[..., None], np.broadcast_to(habit, v.shape)[..., None]], -1).astype("f4")


def fit(x, y, rounds=300):
    return lgb.train(dict(objective="cross_entropy", learning_rate=0.04, num_leaves=24, min_data_in_leaf=300, feature_fraction=0.7, bagging_fraction=0.6,
                          bagging_freq=1, num_threads=4, verbose=-1, seed=0), lgb.Dataset(x, y), rounds)


def for_planner(I, rows, leave):
    """Share of the paths that low cloud will block, for every slot of a left-out monsoon, from ground reports at least one hour old."""
    tr, free, cols = rows[T.year_of(rows) != leave], I.db <= T.MARGIN, list(GROUPS["+ last ground report"])
    cover = np.where(free[tr], I.h[tr], np.nan)
    habit = np.nanmean(cover, 0).astype("f4")
    y = C.hidden_share(cover, G.elevation_azimuth(T.LAT, T.LON, G.BSAT)[0])
    m = ~np.isnan(cover)
    model = fit(I(tr, habit)[m][:, cols], y[m])
    k = T.rows_of(leave)[12:]
    out = np.full((T.SEASON, len(T.TOWNS)), y[m].mean(), "f4")
    for i in range(0, len(k), 1500):
        v = I(k[i:i + 1500], habit)
        out[12 + i:12 + i + len(v)] = model.predict(v[..., cols].reshape(-1, len(cols))).reshape(len(v), -1)
    np.save(f"work/low_pred_{leave}.npy", out)
    print("low cloud for the planner", leave, out.mean().round(3), flush=True)


if __name__ == "__main__":
    import sys, warnings
    warnings.filterwarnings("ignore", "Mean of empty")
    I = Inputs()
    h, free = I.h, (I.db <= T.MARGIN)
    hide = C.hidden_share(h, G.elevation_azimuth(T.LAT, T.LON, G.BSAT)[0])
    out = {"mean low cloud": {}, "test": []}
    ok = ~np.isnan(h) & ~np.isnan(I.db)
    yr = np.broadcast_to(T.year_of(np.arange(T.ROWS))[:, None], h.shape)
    for name, m in (("blocked", ok & (I.db > 6)), ("thin ice", ok & (I.db > 0.5) & free), ("clear", ok & (I.db <= 0.5)), ("free", ok & free)):
        wk = pd.DataFrame({"w": (np.nonzero(m)[0] // 504), "h": h[m]}).groupby("w").h.agg(["sum", "size"]).values
        g = np.random.default_rng(0)
        bs = [(lambda z: z[:, 0].sum() / z[:, 1].sum())(wk[g.integers(0, len(wk), len(wk))]) for _ in range(1000)]
        out["mean low cloud"][name] = dict(pairs=int(m.sum()), mean=float(h[m].mean()), blocks=float(hide[m].mean()), half=float((h[m] >= 0.5).mean()), low=float(np.percentile(bs, 2.5)), high=float(np.percentile(bs, 97.5)),
                                           years={int(y): float(h[m & (yr == y)].mean()) for y in YEARS})
    print(json.dumps(out["mean low cloud"], indent=0))
    rows = np.arange(0, T.ROWS, 9)
    rows = rows[(rows % T.SEASON > 9) & np.isin(T.year_of(rows), YEARS) & ~np.isnan(I.db[rows]).all(1)]
    town = np.arange(len(T.TOWNS))
    for leave in YEARS:
        for_planner(I, rows, leave)
    if "--planner" in sys.argv:
        sys.exit()
    for leave in YEARS:
        tr, te = rows[T.year_of(rows) != leave], rows[T.year_of(rows) == leave]
        for unseen in (False, True):
            pred, truth, models = {g: [] for g in GROUPS}, [], {}
            base = []
            for part in (range(4) if unseen else [None]):
                hold = town % 4 == part if unseen else np.zeros(len(town), bool)
                keep = ~hold
                mt = np.where(free[tr] & keep, h[tr], np.nan)
                mean = np.nanmean(mt)
                habit = np.where(keep, np.nan_to_num(np.nanmean(mt, 0), nan=mean), mean).astype("f4")
                a, b = I(tr, habit), I(te, habit)
                m = ~np.isnan(mt)
                q = free[te] & ~np.isnan(h[te]) & (hold if unseen else True)
                truth.append(h[te][q]), base.append(np.full(q.sum(), mean))
                for g, cols in GROUPS.items():
                    models[g] = fit(a[m][:, list(cols)], mt[m])
                    pred[g].append(models[g].predict(b[q][:, list(cols)]))
            y, b0 = np.concatenate(truth), np.concatenate(base)
            for g in ["constant"] + list(GROUPS):
                p = b0 if g == "constant" else np.concatenate(pred[g])
                out["test"].append(dict(year=leave, unseen_towns=unseen, model=g, n=len(y), rmse=float(np.sqrt(np.mean((p - y) ** 2))), bias=float(np.mean(p - y)),
                                        r2=float(1 - np.mean((p - y) ** 2) / np.var(y)), corr=float(np.corrcoef(p, y)[0, 1]) if g != "constant" else 0.0))
                print(out["test"][-1], flush=True)
    json.dump(out, open("results/low_cloud.json", "w"), indent=1)
