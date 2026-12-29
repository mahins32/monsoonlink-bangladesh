"""Turn the reports of weather observers into one table: how much of the sky low cloud covers, every three hours."""
import numpy as np, pandas as pd
from monsoonlink import table as T

LOW_BASE = 2500          # m, the usual limit between low and middle cloud


def parse(d):
    s = d.GF1.str.split(",", expand=True)
    n = lambda i: pd.to_numeric(s[i], errors="coerce")
    total, low, genus, base = n(0), n(3), n(5), n(7)
    is_low = (base <= LOW_BASE) | ((base >= 99999) & genus.between(1, 9))
    cover = pd.Series(np.nan, d.index)
    cover[total == 0] = 0.0
    seen = total.between(0, 8) & low.between(0, 8)
    cover[seen] = np.where(is_low[seen], low[seen] / 8, 0.0)
    cover[(total == 9) | (low == 9)] = 1.0                    # sky hidden by rain or fog
    return pd.DataFrame({"wmo": d.STATION.astype(str).str[:5].astype(int), "t": d.t, "low": cover, "total": np.where(total <= 8, total / 8, np.where(total == 9, 1, np.nan)),
                         "base": np.where(base < 99999, base, np.nan), "hidden_sky": (total == 9)})


if __name__ == "__main__":
    d = pd.read_pickle("work/ground.pkl")
    g = parse(d[(d.REPORT_TYPE == "FM-12") & d.GF1.notna()])
    r = d[(d.REPORT_TYPE == "FM-12") & d.AA1.notna()].copy()
    a = r.AA1.str.split(",", expand=True)
    r = pd.DataFrame({"wmo": r.STATION.astype(str).str[:5].astype(int), "t": r.t, "hours": pd.to_numeric(a[0]), "mm": pd.to_numeric(a[1]) / 10})
    r = r[r.mm < 900]
    g = g[g.wmo.isin(T.WMO) & g.t.dt.minute.eq(0) & (g.t.dt.hour % 3 == 0)].drop_duplicates(["wmo", "t"])
    g["town"] = g.wmo.map({w: i for i, w in enumerate(T.WMO)})
    g["row"] = [T.row(x) for x in g.t]
    g.to_pickle("work/low.pkl"), r.to_pickle("work/rain_gauge.pkl")
    print(len(g), "reports,", round(100 * g.low.notna().mean(), 1), "% usable, sky hidden", round(100 * g.hidden_sky.mean(), 2), "%")
