"""Write data/replay.npz: forecasts, sky, low cloud and rain at the chosen sites, small enough for the repository."""
import sys
import numpy as np
from monsoonlink import table as T
import evaluate as E

METHOD = sys.argv[1] if len(sys.argv) > 1 else "mix"

if __name__ == "__main__":
    w, out = E.World(), {}
    for y in T.FULL:
        o = np.load(f"results/runs/{y}.npz")
        sites, k, base = o["sites"], o["k"], T.rows_of(y)[0]
        fc, _ = E.forecasts(y, sites, (METHOD,))
        db = w.db[k + T.AGE][:, sites]
        low = w.low(y, sites, float(o["low"]))[0][k + T.AGE - base]
        out.update({f"{y}_chance": np.rint(250 * fc[METHOD]).astype("u1"), f"{y}_loss": np.where(np.isnan(db), 255, np.rint(np.minimum(db, 25) * 10)).astype("u1"),
                    f"{y}_low": np.rint(low * 1000).astype("u2"), f"{y}_radio": np.rint(o["radio"] * 1e4).astype("u2"), f"{y}_k": k.astype("u4"),
                    f"{y}_sites": np.array([T.NAMES[i] for i in sites]), f"{y}_mean_low": np.float32(o["low"]), f"{y}_start": np.array([o[f"fixed_{l}_set"][0] for l in (1, 2)])})
    np.savez_compressed("data/replay.npz", **out)
    print("data/replay.npz", round(sum(v.nbytes for v in out.values()) / 1e6, 1), "MB before compression")
