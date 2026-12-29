"""Replay the monsoons on any computer. No download and no graphics card are needed.

  python replay.py                    all six monsoons, about 20 seconds
  python replay.py --year 2025        one monsoon
  python replay.py --limit 0.9        book the radio only when the expected laser service is below 90%
  python replay.py --margin 3         a laser that can lose only 3 dB in ice cloud
"""
import argparse, os
os.environ.setdefault("OMP_NUM_THREADS", "1")              # small matrices are faster without extra threads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from monsoonlink import policy as P

YEARS = (2020, 2021, 2022, 2024, 2025, 2026)


def monsoon(z, year, links, margin=6.0, limit=1.01, cost=0.1):
    """Plan every 20 minutes with the stored forecast and score it with the real sky, hidden low cloud and rain."""
    chance, loss = z[f"{year}_chance"] / 250.0, z[f"{year}_loss"].astype(float)
    low, mean_low, radio = z[f"{year}_low"] / 1000.0, float(z[f"{year}_mean_low"]), z[f"{year}_radio"] / 1e4
    free = np.where(loss == 255, np.nan, loss / 10 <= margin)
    net = P.Network(chance.shape[-1], links, cost)

    def expected(cut, on):                               # the sites on duty know the state of their own link
        q = chance[0, cut].copy()
        q[..., on] = chance[1, cut][..., on]
        return (1 - q) * (1 - mean_low)

    sets = net.follow(net.plan(expected, chance.shape[1]), int(z[f"{year}_start"][links - 1]))
    seen, moves = net.service(sets, free)
    true, _ = net.service(sets, free * (1 - low))
    before = net.sets[np.concatenate([sets[:1], sets[:-1]])]
    duty = np.zeros(free.shape, bool)
    duty[np.arange(len(sets))[:, None], before] = True
    promise = net.service(sets, (1 - np.where(duty, chance[1][:, 0], chance[0][:, 0])) * (1 - mean_low))[0]
    booked = (promise < limit).astype(float)
    ok = ~np.isnan(true)
    return dict(seen=seen[ok].mean(), laser=true[ok].mean(), booked=booked[ok].mean(), connected=P.connect(true, radio, booked)[ok].mean(), moves=72 * moves.mean())


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--year", type=int, choices=YEARS)
    a.add_argument("--margin", type=float, default=6.0)
    a.add_argument("--limit", type=float, default=1.01)
    a = a.parse_args()
    z = np.load("data/replay.npz")
    print("Share of the monsoon in %, sky seen every 20 minutes\n")
    print("year  links | laser, as the   laser, with     radio    laser or    moves")
    print("            | satellite sees  low cloud      booked      radio  per day")
    for links in (1, 2):
        rows = []
        for y in ([a.year] if a.year else YEARS):
            r = monsoon(z, y, links, a.margin, a.limit)
            rows.append(r)
            print(f"{y}    {links}   | {100 * r['seen']:10.1f} {100 * r['laser']:14.1f} {100 * r['booked']:13.1f} {100 * r['connected']:10.1f} {r['moves']:8.1f}")
        if len(rows) > 1:
            m = {k: np.mean([r[k] for r in rows]) for k in rows[0]}
            print(f"mean    {links}   | {100 * m['seen']:10.1f} {100 * m['laser']:14.1f} {100 * m['booked']:13.1f} {100 * m['connected']:10.1f} {m['moves']:8.1f}\n")
