"""Do two sites lose their paths to low cloud at the same time? Pairs of simultaneous reports over free paths."""
import json
import numpy as np
from evaluate import World
from monsoonlink import table as T

if __name__ == "__main__":
    w = World()
    k = np.arange(0, T.ROWS, 9)
    h = np.where(w.db[k] <= T.MARGIN, w.h[k], np.nan)
    la, lo = np.radians(T.LAT), np.radians(T.LON)
    r, both, alone, km, n = [], 0.0, 0.0, [], 0
    for i in range(len(la)):
        for j in range(i):
            m = ~np.isnan(h[:, i]) & ~np.isnan(h[:, j])
            if m.sum() > 200:
                a, b = h[m, i], h[m, j]
                r.append(np.corrcoef(a, b)[0, 1])
                km.append(6371 * np.arccos(np.sin(la[i]) * np.sin(la[j]) + np.cos(la[i]) * np.cos(la[j]) * np.cos(lo[i] - lo[j])))
                both, alone, n = both + (a * b).sum(), alone + a.mean() * b.mean() * m.sum(), n + int(m.sum())
    r, km = np.array(r), np.array(km)
    out = dict(town_pairs=len(r), report_pairs=n, correlation=float(r.mean()), correlation_below_100_km=float(r[km < 100].mean()), correlation_above_200_km=float(r[km > 200].mean()),
               both_blocked=float(both / n), both_blocked_if_independent=float(alone / n))
    json.dump(out, open("results/low_cloud_pairs.json", "w"), indent=1)
    print(out)
