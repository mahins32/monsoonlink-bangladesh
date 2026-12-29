"""Change one assumption at a time and run all left-out monsoons again.   python stress.py [method]"""
import sys
import evaluate as E                                       # first, it sets the number of threads
from multiprocessing import Pool
import numpy as np, pandas as pd
from monsoonlink import policy as P, table as T

METHOD = sys.argv[1] if len(sys.argv) > 1 else "mix"
CASES = ([("base", "8 sites, 6 dB, 2 min, 40 min", {})]
         + [("sites", str(n), dict(n_sites=n)) for n in (2, 3, 4, 5, 6, 10, 12)]
         + [("margin", f"{m} dB", dict(margin=m)) for m in (1.0, 3.0, 10.0, 15.0)]
         + [("delay", f"{40 + 20 * d} min", dict(delay=d)) for d in (1, 2)]
         + [("move", f"{int(20 * c)} min", dict(cost=c)) for c in (0.0, 0.25, 0.5)]
         + [("low cloud", n, k) for n, k in (("none", dict(thicker=0.0)), ("half", dict(thicker=0.5)), ("full cover", dict(cover=True)))])
RADIO = [("20 GHz, 10 dB", 20.0, 10.0), ("20 GHz, 5 dB", 20.0, 5.0), ("20 GHz, 15 dB", 20.0, 15.0), ("12 GHz, 5 dB", 12.0, 5.0), ("12 GHz, 10 dB", 12.0, 10.0)]
_w = {}


def one(job):
    (kind, label, kw), year = job
    w = _w.setdefault("w", None) or E.World()
    _w["w"] = w
    o = E.run(w, year, names=(METHOD,), **kw)
    r = dict(kind=kind, label=label, year=year)
    for links in (1, 2):
        for v in ("fixed", METHOD, "perfect"):
            s = o[f"{v}_{links}_true"]
            r[f"{v}_{links}"], r[f"{v}_{links}_sat"], r[f"{v}_{links}_con"] = np.nanmean(s), np.nanmean(o[f"{v}_{links}_sat"]), np.nanmean(P.connect(s, o["radio"], 1.0))
    if kind == "base":
        t = o["k"] + T.AGE - T.rows_of(year)[0]
        r["radio"] = [(n, float(np.nanmean(P.connect(o[f"{METHOD}_2_true"], w.radio(year, f, m)[t], 1.0))), float(w.radio(year, f, m)[t].mean())) for n, f, m in RADIO]
        db = w.db[o["k"] + T.AGE][:, o["sites"]]
        x = (db[~np.isnan(db).any(1)] <= T.MARGIN) * (1 - o["low"])                # best sites in every slot, moves cost nothing
        r["links"] = [float(E.coverage(x, list(range(len(o["sites"]))), n).mean()) for n in (1, 2, 3, 4)]
    return r


def run_all(years, workers=4):
    with Pool(workers) as p:
        return pd.DataFrame(p.map(one, [(c, y) for y in years for c in CASES], chunksize=1))


def tables(d):
    b = d[d.kind == "base"]
    print("radio", {RADIO[i][0]: [round(float(np.mean([r[i][j] for r in b.radio])), 4) for j in (1, 2)] for i in range(len(RADIO))})
    print("ceiling with 1 to 4 links", np.round(np.mean(b.links.tolist(), 0), 3))
    pd.DataFrame([dict(radio=RADIO[i][0], connected=np.mean([r[i][1] for r in b.radio]), radio_up=np.mean([r[i][2] for r in b.radio])) for i in range(len(RADIO))]).to_csv("results/radio.csv", index=False)
    pd.DataFrame(dict(links=[1, 2, 3, 4], ceiling=np.mean(b.links.tolist(), 0))).to_csv("results/links.csv", index=False)
    m = d.drop(columns=["radio", "links", "year"]).groupby(["kind", "label"], sort=False).mean()
    m.to_csv("results/stress.csv", float_format="%.5f")
    print((100 * m).round(1).to_string())


if __name__ == "__main__":
    tables(run_all(T.FULL))
