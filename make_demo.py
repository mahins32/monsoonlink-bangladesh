"""Build demo/index.html: a replay of real days on a map, in one file that opens without a server."""
import argparse, base64, io, json
from datetime import datetime, timedelta
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
from evaluate import RADIO_SITE, World
from monsoonlink import clouds as C, fields as FI, policy as P, table as T

BOX, SIZE, COLS = (87.6, 93.2, 20.4, 26.8), (190, 236), 9      # west, east, south, north; frame in pixels
LEFT = {"Rajshahi", "Jashore", "Satkhira", "Dinajpur", "Saidpur", "Tetulia", "Bogura", "Khulna", "Madaripur"}


def veil(day):
    """Loss on the path of every place, as a soft grey picture: 6 dB is where the laser link stops."""
    z = np.load(f"work/raw/{day:%Y-%m-%d}a.npz")
    la, lo = C.pixel_grid()
    p = veil.p = getattr(veil, "p", None) or C.PathLoss(la, lo)
    w, h = SIZE
    X, Y = np.meshgrid(np.linspace(BOX[0], BOX[1], 2 * w + 1)[1::2], np.linspace(BOX[3], BOX[2], 2 * h + 1)[1::2])
    r, c = FI.cell(Y, X)
    out = {}
    M, H, D = z["m"], z["h"], z["c"]
    for i, t in enumerate(z["t"]):
        v = p(M[i], H[i], D[i])
        v = np.where(v > 6, 0.62 + 0.38 * np.clip((H[i] - 60.0) / 90, 0, 1) * (H[i] < 255), 0.30 * v / 6)
        out[T.row(day.replace(hour=int(t[:2]), minute=int(t[2:])))] = map_coordinates(gaussian_filter(v, 0.8), [r, c], order=1, mode="nearest")
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--days", nargs="*", default=["2025-07-05", "2024-07-20", "2026-08-12", "2021-08-01"])
    a.add_argument("--main", default="mix")
    a = a.parse_args()
    w, h = SIZE
    world, days = World(), []
    for s in a.days:
        day = datetime.fromisoformat(s)
        o = np.load(f"results/runs/{day.year}.npz")
        sites = list(o["sites"])
        net = P.Network(len(sites), 2)
        rows = T.row(day) - 18 + np.arange(72)                   # local midnight is 18:00 UTC of the day before
        pic = {**veil(day - timedelta(days=1)), **veil(day)}
        sheet = np.zeros((8 * h, COLS * w), "u1")
        last = None
        for n, k in enumerate(rows):
            last = pic.get(k, last)
            if last is not None:
                sheet[n // COLS * h:(n // COLS + 1) * h, n % COLS * w:(n % COLS + 1) * w] = np.rint(255 * np.clip(last, 0, 1))
        f = io.BytesIO()
        Image.fromarray(sheet).save(f, "WEBP", quality=52, method=6)
        at = {int(k) + T.AGE: i for i, k in enumerate(o["k"])}
        idx = np.array([at.get(int(k), -1) for k in rows])
        assert (idx >= 0).mean() > 0.9
        fill = np.maximum.accumulate(np.where(idx >= 0, idx, 0))
        fill = np.where(fill == 0, idx[idx >= 0][0], fill)
        low, gap = world.low(day.year, sites, float(o["low"]))
        x = world.db[rows][:, sites]
        base = T.rows_of(day.year)[0]
        days.append(dict(sites=[[T.NAMES[i], round(T.LAT[i], 3), round(T.LON[i], 3), -1 if T.NAMES[i] in LEFT else 1] for i in sites], label=f"{day.day} {day:%B %Y}", date=f"{day.day} {day:%b %Y}", time=[f"{n // 3:02d}:{n % 3 * 20:02d}" for n in range(72)], cols=COLS, w=w, h=h,
                         sheet="data:image/webp;base64," + base64.b64encode(f.getvalue()).decode(),
                         blocked=[[None if np.isnan(v) else int(v > T.MARGIN) for v in r] for r in x], low=np.round(low[rows - base], 2).tolist(),
                         radio=np.round(world.radio(day.year)[rows - base], 3).tolist(),
                         plan=dict(set=net.sets[o[f"{a.main}_2_set"][fill]].tolist()), fix=dict(set=net.sets[o["fixed_2_set"][fill]].tolist()),
                         lowsource="Low cloud comes from the reports of weather observers in the same towns." if gap < 0.5 else "There are too few ground reports for this day, so low cloud is the average of other years."))
        print(s, "sheet", len(days[-1]["sheet"]) // 1000, "kB", "missing low", round(gap, 2))
    border = json.load(open("data/bangladesh.json"))
    data = dict(box=BOX, days=days, border=border, radio=RADIO_SITE)
    page = open("demo/template.html").read().replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
    open("demo/index.html", "w").write(page)
    print("demo/index.html", len(page) // 1000, "kB")
