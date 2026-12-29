"""Flood depth, power line and main road near every town, from the open data kit for Bangladesh
(doi 10.5281/zenodo.23265234, unpacked to work/maps). Writes results/site_facts.csv."""
import geopandas as gpd, numpy as np, pandas as pd, rasterio
from shapely.geometry import Point
from monsoonlink import table as T

M = "work/maps/data/BGD/"


def depth(path):
    """Water depth in metres at the towns for a flood that comes once in 100 years."""
    with rasterio.open(path) as r:
        v = np.array([float(x[0]) for x in r.sample(zip(T.LON, T.LAT))])
    return np.where(np.isfinite(v) & (v > 0) & (v < 1e4), v, 0.0)


if __name__ == "__main__":
    p = gpd.GeoSeries([Point(a, b) for a, b in zip(T.LON, T.LAT)], crs=4326).to_crs(32646)
    grid = gpd.read_file(M + "gridfinder/grid__BGD.gpkg").to_crs(32646)
    road = gpd.read_file(M + "openstreetmap/openstreetmap_roads-tertiary__BGD.gpkg", layer="lines")
    road = road[road.highway.isin(["motorway", "trunk", "primary"])].to_crs(32646)
    d = pd.DataFrame({"town": T.NAMES, "lat": T.LAT, "lon": T.LON, "river100": depth(M + "jrc_floods/floodMapGL_rp100y__BGD.tif"),
                      "coast100": depth(M + "aqueduct_flood/inuncoast_historical_wtsub_hist_rp0100_0__BGD.tif"),
                      "grid_km": [grid.distance(q).min() / 1000 for q in p], "road_km": [road.distance(q).min() / 1000 for q in p]})
    d["candidate"] = (d.river100 <= 1.0) & (d.coast100 <= 1.0) & (d.grid_km <= 5) & (d.road_km <= 5)
    d.round(3).to_csv("results/site_facts.csv", index=False)
    print(d[d.candidate].town.tolist(), int(d.candidate.sum()), "of", len(d))
