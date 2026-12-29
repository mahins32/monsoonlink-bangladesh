"""Does the older cloud product (file format until spring 2021) see the same sky as the newer one?

There is no overlap in time, so both are compared with the same third party: the weather observers.
"""
import json
import numpy as np, pandas as pd
from monsoonlink import table as T

if __name__ == "__main__":
    z = np.load("work/towns.npz")
    g = pd.read_pickle("work/low.pkl")
    g = g[(g.row >= 0) & g.total.notna()].copy()
    g["year"] = g.t.dt.year
    db = z["db"][g.row.values, g.town.values]
    g["cloudy"], g["blocked"] = np.where(np.isnan(db), np.nan, db > 0), np.where(np.isnan(db), np.nan, db > T.MARGIN)
    g = g.dropna(subset=["cloudy"])
    out = []
    for y, q in g.groupby("year"):
        if len(q) < 3000:
            continue
        hi, lo = q[q.total >= 7 / 8], q[q.total <= 3 / 8]
        out.append(dict(year=int(y), format="old" if y == 2020 else "new", pairs=len(q), observer_cover=q.total.mean(), blocked=q.blocked.mean(), correlation=q.total.corr(q.blocked),
                        blocked_when_overcast=hi.blocked.mean(), blocked_when_mostly_clear=lo.blocked.mean()))
    d = pd.DataFrame(out).round(4)
    d.to_csv("results/consistency.csv", index=False)
    print(d.to_string())
    s = z["seen"]
    b = np.where(np.isnan(z["db"]), np.nan, z["db"] > T.MARGIN)
    print("blocked share per monsoon", {y: round(float(np.nanmean(b[T.rows_of(y)])), 3) for y in T.YEARS if s[T.rows_of(y)].any()})
    print("images per monsoon", {y: int(s[T.rows_of(y)].sum()) for y in T.YEARS})
