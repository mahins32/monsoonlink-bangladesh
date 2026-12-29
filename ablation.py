"""Does it help to read the cloud maps upstream? Two networks are trained again without that step.

python train.py --leave 2021 --epochs 4 --no-look --name _nolook     (and 2025)
python ablation.py
"""
import json, os
import evaluate as E
import numpy as np
from monsoonlink import policy as P, table as T
from summarize import interval

if __name__ == "__main__":
    w, out = E.World(), {}
    x = np.where(np.isnan(w.db), np.nan, w.db > T.MARGIN)
    brier, gain, weeks = {"with": [], "without": []}, {1: [], 2: []}, []
    for y in (2021, 2025):
        o = dict(np.load(f"results/runs/{y}.npz"))
        k, sites, base = o["k"], list(o["sites"]), T.rows_of(y)[0]
        truth = np.stack([x[k + l] for l in T.LEADS], 1)
        for name, f in (("with", ""), ("without", "_nolook")):
            z = np.load(f"work/pred_net_{y}{f}.npz")
            assert (z["k"] == k).all()
            brier[name].append(np.nanmean((z["p"][0] - truth) ** 2, (0, 2)))
        p = z["p"][..., sites].astype("f4")
        true = (1 - x[k + T.AGE][:, sites]) * (1 - w.low(y, sites, float(o["low"]))[0][k + T.AGE - base])
        for links in (1, 2):
            net = P.Network(len(sites), links)
            a = net.follow(net.plan(E.on_duty(p, float(o["low"])), len(k)), int(o[f"fixed_{links}_set"][0]))
            gain[links].append(o[f"net_{links}_true"] - net.service(a, true)[0])
        weeks.append(k // 504)
        print(y, {n: np.round(v[-1], 4) for n, v in brier.items()}, [round(100 * float(np.nanmean(gain[l][-1])), 2) for l in (1, 2)])
    out = {n: np.mean(v, 0).round(5).tolist() for n, v in brier.items()}
    for l in (1, 2):
        out[f"service_gain_{l}"] = [round(100 * float(v), 3) for v in interval(gain[l], weeks)]
    json.dump(out, open("results/ablation.json", "w"), indent=1)
    print(json.dumps(out))
