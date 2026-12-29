"""Error of every forecast by lead time, and whether its chances can be taken at face value."""
import os, sys
import numpy as np, pandas as pd
from monsoonlink import table as T
from evaluate import forecasts

if __name__ == "__main__":
    z = np.load("work/towns.npz")["db"]
    x = np.where(np.isnan(z), np.nan, z > T.MARGIN)
    every, rows, cal = np.arange(len(T.TOWNS)), [], []
    for y in T.FULL:
        fc, k = forecasts(y, every, ("last", "motion", "trees", "net", "mix"))
        t = np.stack([x[k + l] for l in T.LEADS], 1)
        for v, p in fc.items():
            for i, l in enumerate(T.LEADS):
                rows.append(dict(method=v, year=y, lead=20 * l, brier=float(np.nanmean((p[0][:, i] - t[:, i]) ** 2))))
        p, q = fc.get("mix", fc[list(fc)[-1]])[0][:, 0].ravel(), t[:, 0].ravel()
        ok = ~np.isnan(q)
        b = np.minimum((p[ok] * 10).astype(int), 9)
        cal.append(pd.DataFrame(dict(b=b, p=p[ok], q=q[ok])).groupby("b").agg(["sum", "size"]))
    d = pd.DataFrame(rows)
    m = d.groupby(["method", "lead"]).brier.mean().reset_index()
    m["year"] = 0
    pd.concat([d, m]).to_csv("results/skill.csv", index=False, float_format="%.5f")
    s = sum(cal)
    pd.DataFrame(dict(said=s[("p", "sum")] / s[("p", "size")], happened=s[("q", "sum")] / s[("q", "size")], cases=s[("p", "size")])).to_csv("results/calibration.csv", index=False, float_format="%.4f")
    print(m.pivot(index="method", columns="lead", values="brier").round(4).to_string())
    print(d[d.lead == 40].pivot(index="method", columns="year", values="brier").round(4).to_string())
