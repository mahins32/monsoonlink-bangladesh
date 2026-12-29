"""Compare the hourly rain of ERA5 with the rain gauges, and the radio outage with the full method of ITU-R P.618."""
import json
import itur, numpy as np, pandas as pd
from evaluate import FREQ, RADIO_MARGIN, RADIO_SITE, World
from monsoonlink import radio as R, table as T

if __name__ == "__main__":
    z = np.load("work/era5_total_precipitation.npz")
    t, p = pd.DatetimeIndex(z["t"].astype("datetime64[ns]")), z["z"] * 1000
    y, x = (28 - T.LAT) / 0.25, (T.LON - 84) / 0.25
    i, j = y.astype(int), x.astype(int)
    u, v = y - i, x - j
    s = p[:, i, j] * (1 - u) * (1 - v) + p[:, i + 1, j] * u * (1 - v) + p[:, i, j + 1] * (1 - u) * v + p[:, i + 1, j + 1] * u * v
    g = pd.read_pickle("work/rain_gauge.pkl")
    g = g[(g.hours == 24) & g.wmo.isin(T.WMO) & (g.t.dt.hour == 3)].drop_duplicates(["wmo", "t"])      # 03 UTC closes the rain day
    e = pd.DataFrame(s, index=t, columns=T.WMO).rolling(24).sum().stack()
    e.index.names = ["t", "wmo"]
    m = g.set_index(["t", "wmo"]).mm.to_frame("gauge").join(e.rename("era5")).dropna()
    w = World()
    out = 1 - float(np.mean([w.radio(y).mean() for y in T.YEARS]))
    p = np.geomspace(0.02, 3, 60)                      # share of a year in %, at which P.618 passes the reserve
    loss = np.array([itur.models.itu618.rain_attenuation(*RADIO_SITE, FREQ, w.elevation, p=q).value for q in p])
    year = float(np.interp(-RADIO_MARGIN, -loss, p)) / 100
    r = dict(days=len(m), gauge_mm_per_day=float(m.gauge.mean()), era5_mm_per_day=float(m.era5.mean()), correlation=float(m.corr().iloc[0, 1]),
             rate_limit=R.limit_rate(RADIO_MARGIN, FREQ, w.elevation), monsoon_outage=out,
             p618_yearly_outage=year, p618_if_all_in_the_monsoon=year * 365 / 122)
    json.dump(r, open("results/rain.json", "w"), indent=1)
    print(r)
