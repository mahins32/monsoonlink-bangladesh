"""Run every method over one left-out monsoon with one and two laser links and the radio backup.

python evaluate.py 2021 [--sites 8] [--margin ...]     writes results/runs/<year>.npz and prints a table
"""
import argparse, copy, os
os.environ.setdefault("OMP_NUM_THREADS", "1")              # small matrices are faster without extra threads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np, pandas as pd
from monsoonlink import clouds as C, fields as FI, geometry as G, policy as P, radio as R, table as T
from low_cloud import between, reports, YEARS as SEEN

RADIO_SITE = (23.99, 90.38)                 # Gazipur, control station of Bangladesh Satellite-1
FREQ, RADIO_MARGIN = 20.0, 10.0             # GHz, dB
LASER_GBPS, RADIO_GBPS = 10.0, 1.0
METHODS = {"last": "Last image", "motion": "Moving clouds", "trees": "Boosted trees", "net": "Our network", "mix": "Network and trees"}


class World:
    """What really happened: laser paths, low cloud and rain."""

    def __init__(self):
        z = np.load("work/towns.npz")
        self.db = z["db"]
        self.src = FI.newest(z["seen"])[0]
        self.cover = between(reports())                             # low cloud as seen by people, share of the sky
        self.h = C.hidden_share(self.cover, G.elevation_azimuth(T.LAT, T.LON, G.BSAT)[0]).astype("f4")
        a = np.load("work/era5_total_precipitation.npz")["z"] * 1000
        i, j = int(round((28 - RADIO_SITE[0]) / .25)), int(round((RADIO_SITE[1] - 84) / .25))
        self.rain = np.repeat(a[:, i, j], 3)                        # hour ending at t; rows are in season order
        self.rain = np.concatenate([self.rain[3:], self.rain[-3:]])
        self.elevation = float(G.elevation_azimuth(*RADIO_SITE, G.BSAT)[0])

    def low(self, year, sites, constant):
        """Share of the paths blocked by low cloud at every step of a monsoon. Gaps are filled with the mean of the other towns, then with `constant`."""
        h = self.h[T.rows_of(year)]
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = np.nanmean(h, 1, keepdims=True)
        m = np.where(np.isnan(h).mean(1, keepdims=True) > 0.7, np.nan, m)
        out = np.where(np.isnan(h), m, h)[:, sites]
        return np.where(np.isnan(out), constant, out), float(np.isnan(h[:, sites]).mean())

    def radio(self, year, freq=FREQ, margin=RADIO_MARGIN):
        rate = R.limit_rate(margin, freq, self.elevation)
        return 1 - R.chance_above(self.rain[T.rows_of(year)], rate)


def low_mean(w, leave):
    """Mean share of free paths that low cloud blocks, from the other monsoons with reports."""
    y = T.year_of(np.arange(T.ROWS))
    m = np.isin(y, [v for v in SEEN if v != leave]) & (np.arange(T.ROWS) % 9 == 0)
    h, d = w.h[m], w.db[m]
    return float(np.nanmean(h[(d <= T.MARGIN)]))


def coverage(f, chosen, links):
    s = -np.sort(-f[:, chosen], 1)[:, :links]
    return 1 - np.prod(1 - s, 1)


def choose_sites(w, leave, n, candidates, links=2):
    """Best set of n towns in the other monsoons: greedy start, then swaps until nothing improves."""
    y = T.year_of(np.arange(T.ROWS))
    k = np.nonzero((y != leave) & ~np.isnan(w.db).all(1))[0][::5]
    f = np.where(np.isnan(w.db[k]), 0, w.db[k] <= T.MARGIN).astype("f4") * (1 - low_mean(w, leave))
    val = lambda c: float(coverage(f, c, min(links, len(c))).mean())
    c = []
    while len(c) < n:
        c.append(max((v for v in candidates if v not in c), key=lambda v: val(c + [v])))
    best, better = val(c), True
    while better:
        better = False
        for i in range(n):
            for v in candidates:
                if v not in c and val(c[:i] + [v] + c[i + 1:]) > best + 1e-6:
                    c = c[:i] + [v] + c[i + 1:]
                    best, better = val(c), True
    return sorted(c), best


def candidates():
    s = pd.read_csv("results/site_facts.csv")
    ok = (s.river100 <= 1.0) & (s.coast100 <= 1.0) & (s.grid_km <= 5) & (s.road_km <= 5)
    return list(np.nonzero(ok.values)[0])


def forecasts(year, sites, names):
    out = {}
    for v in set(names) | ({"net", "trees"} if "mix" in names else set()):
        f = f"work/pred_{v}_{year}.npz"
        if v != "mix" and os.path.exists(f):
            z = np.load(f)
            out[v], k = z["p"][..., sites].astype("f4"), z["k"]
    if "mix" in names and {"net", "trees"} <= set(out):
        lo = lambda p: np.log(np.clip(p, .003, .997) / (1 - np.clip(p, .003, .997)))
        out["mix"] = 1 / (1 + np.exp(-(lo(out["net"]) + lo(out["trees"])) / 2))
    return {v: out[v] for v in names if v in out}, k


def on_duty(p, h):
    """Expected service of every site. The site on duty uses the live state of its own link."""
    def f(cut, on):
        q = p[0, cut].copy()
        q[..., on] = p[1, cut][..., on]
        return (1 - q) * (1 - (h[cut] if np.ndim(h) else h))
    return f


def run(w, year, n_sites=8, sites=None, names=tuple(METHODS) + ("reports",), cost=0.1, margin=None, delay=0, thicker=1.0, cover=False):
    """All methods for one monsoon. Returns step by step arrays.

    thicker: factor on the hidden low cloud. cover: cautious case, the path is blocked as often as the whole sky is covered.
    """
    if cover:
        w = copy.copy(w)
        w.h = w.cover
    low = low_mean(w, year)
    if sites is None:
        sites, _ = choose_sites(w, year, n_sites, candidates())
    fc, k = forecasts(year, sites, names)
    fc = {v: p[:, :, delay:] for v, p in fc.items()}          # a late image makes every forecast one step longer
    t = k + T.AGE + delay
    base = T.rows_of(year)[0]
    db = w.db[t][:, sites]
    x = np.where(np.isnan(db), np.nan, db > (margin or T.MARGIN))
    h, gap = w.low(year, sites, low)
    h = np.minimum(h[t - base] * thicker, 1)
    low = min(low * thicker, 1)
    sat, true = 1 - x, (1 - x) * (1 - h)
    y = T.year_of(np.arange(T.ROWS))
    past = np.where(np.isnan(w.db[y != year][:, sites]), np.nan, w.db[y != year][:, sites] <= T.MARGIN)
    out = dict(k=k, sites=np.array(sites), low=low, missing_low=gap, radio=w.radio(year)[t - base])
    img, live = 1 - np.nan_to_num(np.where(np.isnan(w.db[w.src[k]][:, sites]), np.nan, w.db[w.src[k]][:, sites] > T.MARGIN), nan=1.0), w.db[k + 1][:, sites]
    for links in (1, 2):
        net = P.Network(len(sites), links, cost)
        plans = {}
        cov = [np.nanmean(coverage(np.nan_to_num(past), list(s), links)) for s in net.sets]
        plans["fixed"] = np.full(len(k), int(np.argmax(cov)))
        rank, c = np.nanmean(past, 0), int(np.argmax(cov))
        idx = {tuple(s): i for i, s in enumerate(net.sets)}
        re = np.empty(len(k), int)
        for i in range(len(k)):
            s = list(net.sets[c])
            for q, a in enumerate(s):
                if live[i, a] > T.MARGIN:
                    good = [b for b in np.argsort(-rank) if img[i, b] and b not in s]
                    if good:
                        s[q] = good[0]
            c = re[i] = idx[tuple(sorted(s))]
        plans["react"] = re
        for v, p in fc.items():
            plans[v] = net.follow(net.plan(on_duty(p, low), len(k)), plans["fixed"][0])
        f = f"work/low_pred_{year}.npy"
        if "reports" in names and os.path.exists(f):                  # the same forecast, with low cloud from the last ground reports
            v = np.load(f)[np.minimum(t - base, T.SEASON - 1)][:, sites] * thicker
            plans["reports"] = net.follow(net.plan(on_duty(fc["mix"], v[:, None]), len(k)), plans["fixed"][0])
        plans["perfect"] = net.oracle(true)
        plans["seer"] = net.oracle(sat * (1 - low))            # foresees every image, but knows only the mean of the hidden low cloud
        if "mix" in fc:
            plans["trust"] = net.follow(net.plan(on_duty(fc["mix"], 0.0), len(k)), plans["fixed"][0])      # takes the satellite view as the truth
        for v, a in plans.items():
            s_sat, moves = net.service(a, sat)
            s_true, _ = net.service(a, true)
            out[f"{v}_{links}_sat"], out[f"{v}_{links}_true"], out[f"{v}_{links}_moves"], out[f"{v}_{links}_set"] = s_sat.astype("f4"), s_true.astype("f4"), moves.astype("i1"), a.astype("i2")
            u = v if v in fc else "mix" if v == "fixed" and "mix" in fc else None      # fixed sites may use our forecast to book the radio
            if u:                                          # what the operator expects for the coming slot, with and without low cloud
                prev = np.concatenate([a[:1], a[:-1]])
                duty = np.zeros((len(k), len(sites)), bool)
                duty[np.arange(len(k))[:, None], net.sets[prev]] = True
                q = 1 - np.where(duty, fc[u][1][:, 0], fc[u][0][:, 0])
                out[f"{v}_{links}_expect_sat"] = net.service(a, q)[0].astype("f4")
                out[f"{v}_{links}_expect"] = net.service(a, q * (1 - low))[0].astype("f4")
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("year", type=int)
    a.add_argument("--sites", type=int, default=8)
    a = a.parse_args()
    w = World()
    o = run(w, a.year, a.sites)
    os.makedirs("results/runs", exist_ok=True)
    np.savez_compressed(f"results/runs/{a.year}.npz", **o)
    print(a.year, [T.NAMES[i] for i in o["sites"]], "low cloud", round(o["low"], 3), "filled", round(o["missing_low"], 2), "radio", round(float(o["radio"].mean()), 4))
    for v in ("fixed", "react", "last", "motion", "trees", "net", "mix", "reports", "perfect"):
        if f"{v}_1_sat" in o:
            print(f"{v:8s}", *[f"{100 * np.nanmean(o[f'{v}_{l}_{c}']):6.1f}" for l in (1, 2) for c in ("sat", "true")], *[f"{72 * o[f'{v}_{l}_moves'].mean():5.1f}" for l in (1, 2)])
