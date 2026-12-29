"""When should the radio be booked? Every slot it is booked costs radio time that other users could have.

The operator books the radio when the expected service of the laser links falls below a limit. An
operator who trusts the satellite expects too much of the laser and books too little.
"""
import sys
import numpy as np, pandas as pd
from monsoonlink import policy as P
from summarize import load

METHOD = sys.argv[1] if len(sys.argv) > 1 else "mix"


def curve(r, links, kind, method=METHOD):
    e = [o[f"{method}_{links}_{kind}"] for o in r.values()]
    true, radio = [o[f"{method}_{links}_true"] for o in r.values()], [o["radio"] for o in r.values()]
    rows = []
    for lim in np.unique(np.concatenate([[0], np.quantile(np.concatenate(e), np.linspace(0, 1, 101)), [1.01]])):
        got, use, said = [], [], []
        for a, s, q in zip(e, true, radio):
            b = (a < lim).astype(float)
            ok = ~np.isnan(s)
            got.append(P.connect(s, q, b)[ok]), use.append(b[ok]), said.append(P.connect(a, 0.99, b)[ok])
        rows.append(dict(links=links, operator=kind, limit=lim, booked=np.concatenate(use).mean(), delivered=np.concatenate(got).mean(), promised=np.concatenate(said).mean()))
    return rows


def radio_time(r):
    """Share of time the radio has to be booked so that a goal is really delivered, for every way to run the laser links."""
    rows = []
    for links in (1, 2):
        s = np.concatenate([o[f"fixed_{links}_true"] for o in r.values()])
        q = np.concatenate([o["radio"] for o in r.values()])
        ok = ~np.isnan(s)
        for goal in (0.90, 0.95, 0.98):
            now, full = s[ok].mean(), P.connect(s, q, 1.0)[ok].mean()
            rows.append(dict(links=links, goal=goal, method="fixed, no forecast", booked=(goal - now) / (full - now)))      # no forecast: any slot is as good as another
            for v in ("fixed", "last", "motion", "trees", "net", "mix"):
                d = pd.DataFrame(curve(r, links, "expect", v)).sort_values("booked")
                rows.append(dict(links=links, goal=goal, method="fixed, our forecast" if v == "fixed" else v, booked=float(np.interp(goal, np.maximum.accumulate(d.delivered), d.booked))))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    r = load()
    t = radio_time(r)
    t.to_csv("results/radio_time.csv", index=False, float_format="%.4f")
    print(t.pivot(index=["links", "goal"], columns="method", values="booked").round(3).to_string())
    d = pd.DataFrame([q for links in (1, 2) for kind in ("expect_sat", "expect") for q in curve(r, links, kind)])
    d.to_csv("results/booking.csv", index=False, float_format="%.5f")
    seen = {y: o for y, o in r.items() if "reports_2_true" in o}          # the low cloud of these monsoons was really reported
    pd.DataFrame([q for kind in ("expect_sat", "expect") for q in curve(seen, 2, kind)]).to_csv("results/booking_reported.csv", index=False, float_format="%.5f")
    for links in (1, 2):
        for goal in (0.90, 0.95, 0.98):
            line = [links, goal]
            for kind in ("expect_sat", "expect"):
                q = d[(d.links == links) & (d.operator == kind)]
                q = q[q.promised >= goal].sort_values("booked")
                line += [kind, "booked %.2f promised %.3f delivered %.3f" % tuple(q.iloc[0][["booked", "promised", "delivered"]])] if len(q) else [kind, "never"]
            print(*line)
