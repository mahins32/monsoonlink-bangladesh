"""Join the six left-out monsoons into the main tables with 95% intervals.   python summarize.py

Intervals come from drawing whole weeks with replacement, because the weather of one hour is close to
that of the next.
"""
import glob, json
import numpy as np, pandas as pd
from monsoonlink import policy as P, table as T
from evaluate import LASER_GBPS, RADIO_GBPS

NAMES = {"fixed": "Fixed site(s)", "react": "Move when blocked", "last": "Last image", "motion": "Moving clouds", "trees": "Boosted trees", "net": "Our network",
         "mix": "Network and trees", "perfect": "Perfect foresight"}
DAY = 86400 / 8 / 1000                       # Gbit/s to TB per day


def load():
    return {int(f[-8:-4]): dict(np.load(f)) for f in sorted(glob.glob("results/runs/20??.npz"))}


def interval(values, weeks, n=2000, seed=0):
    """Mean and 95% interval. values: list of arrays (one per year), weeks: matching week numbers."""
    s = [pd.DataFrame({"w": w, "v": v}).dropna().groupby("w").v.agg(["sum", "size"]).values for v, w in zip(values, weeks)]
    a = np.concatenate(s)
    g = np.random.default_rng(seed)
    b = a[g.integers(0, len(a), (n, len(a)))].sum(1)
    return a[:, 0].sum() / a[:, 1].sum(), *np.percentile(b[:, 0] / b[:, 1], [2.5, 97.5])


if __name__ == "__main__":
    r = load()
    weeks = [o["k"] // 504 for o in r.values()]
    rows = []
    for links in (1, 2):
        for v, name in NAMES.items():
            if f"{v}_{links}_true" not in next(iter(r.values())):
                continue
            row = dict(links=links, method=name, key=v)
            for c in ("sat", "true"):
                row[c], row[c + "_lo"], row[c + "_hi"] = interval([o[f"{v}_{links}_{c}"] for o in r.values()], weeks)
            con = [P.connect(o[f"{v}_{links}_true"], o["radio"], 1.0) for o in r.values()]
            row["connected"], row["connected_lo"], row["connected_hi"] = interval(con, weeks)
            row["TB_per_day"] = DAY * (LASER_GBPS * row["true"] + RADIO_GBPS * (row["connected"] - row["true"]))
            row["moves_per_day"] = 72 * float(np.mean(np.concatenate([o[f"{v}_{links}_moves"] for o in r.values()])))
            for y, o in r.items():
                row[f"y{y}"] = float(np.nanmean(o[f"{v}_{links}_true"]))
            rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv("results/summary.csv", index=False, float_format="%.5f")
    diff = []
    for links in (1, 2):
        for a, b in (("mix", "react"), ("mix", "motion"), ("mix", "trees"), ("net", "trees"), ("net", "motion"), ("trees", "motion"), ("reports", "mix"), ("seer", "mix"), ("perfect", "seer"), ("mix", "trust")):
            use = [o for y, o in r.items() if f"{a}_{links}_true" in o and f"{b}_{links}_true" in o]
            if use:
                v = interval([o[f"{a}_{links}_true"] - o[f"{b}_{links}_true"] for o in use], [o["k"] // 504 for o in use])
                diff.append(dict(links=links, better=a, than=b, monsoons=len(use), points=100 * v[0], low=100 * v[1], high=100 * v[2], monsoons_won=sum(np.nanmean(o[f"{a}_{links}_true"]) > np.nanmean(o[f"{b}_{links}_true"]) for o in use)))
    pd.DataFrame(diff).to_csv("results/differences.csv", index=False, float_format="%.3f")
    print(pd.DataFrame(diff).round(2).to_string())
    print((d.set_index(["links", "method"]).drop(columns="key") * 1).round(3).to_string())
