"""From cloud products to the loss on a slanted laser path."""
import numpy as np
from . import geometry as G

ROWS, COLS = (1400, 1800), (400, 800)     # window of the AHI full disk around Bangladesh
HEIGHTS = np.arange(0.1, 18.0, 0.2)       # km
MISSING = 255
MAX_DB = 60.0


def pixel_grid(rows=ROWS, cols=COLS):
    """Latitude and longitude of the ground point drawn in every pixel of the window."""
    r, c = np.meshgrid(np.arange(*rows), np.arange(*cols), indexing="ij")
    ax = np.radians((c - (G.COFF - 1)) / G.CFAC)
    ay = np.radians(((G.COFF - 1) - r) / G.CFAC)
    d = np.stack([-np.cos(ay) * np.cos(ax), np.cos(ay) * np.sin(ax), np.sin(ay)], -1)
    k = np.array([1, 1, (G.A / G.B) ** 2])
    p = np.array([G.R_GEO, 0, 0.0])
    a, b, cc = (d * d * k).sum(-1), (d * p * k).sum(-1), G.R_GEO**2 - G.A**2
    t = (-b - np.sqrt(np.maximum(b * b - a * cc, 0))) / a
    q = p + t[..., None] * d
    lon = np.degrees(np.arctan2(q[..., 1], q[..., 0])) + G.HIMAWARI
    lat = np.degrees(np.arctan2(q[..., 2] * (G.A / G.B) ** 2, np.hypot(q[..., 0], q[..., 1])))
    return lat, lon


class PathLoss:
    """Cloud loss in dB of the path from fixed ground points to a geostationary satellite.

    The path is followed upwards. At height h it is drawn in pixel q(h). The cloud in that pixel
    lies between its top and `thickness` km below. The path crosses it when h is in this range.
    The largest optical depth met on the way sets the loss, 4.34 dB per unit of optical depth and
    1/sin(elevation) for the slant.

    Only high ice cloud gets a finite loss. The infrared depth of a warm pixel is low when small
    cumulus fills a part of it, which is not a thin cloud to a laser. Clouds with a top below
    `ice_top` km therefore block the path completely.
    """

    def __init__(self, lat, lon, sat_lon=G.BSAT, thickness=2.0, ice_top=8.0, heights=HEIGHTS, rows=ROWS, cols=COLS,
                 slant=True):
        lat, lon = np.asarray(lat, float), np.asarray(lon, float)
        self.h, self.dz, self.ice = heights, thickness, ice_top
        r, c = G.path_pixels(lat, lon, heights, sat_lon)
        if not slant:               # the common shortcut: read the pixel of the station itself
            r0, c0 = G.pixel(G.ecef(lat, lon))
            r, c = np.broadcast_to(r0[..., None], r.shape), np.broadcast_to(c0[..., None], c.shape)
        self.slant = slant
        nr, nc = rows[1] - rows[0], cols[1] - cols[0]
        r, c = np.rint(r).astype(int) - rows[0], np.rint(c).astype(int) - cols[0]
        self.inside = ((r >= 0) & (r < nr) & (c >= 0) & (c < nc)).all(-1)
        idx = np.moveaxis(np.clip(r, 0, nr - 1) * nc + np.clip(c, 0, nc - 1), -1, 0)
        # neighbouring heights fall into the same pixel: keep one entry per pixel with its height range
        step = np.cumsum(np.concatenate([np.zeros_like(idx[:1]), idx[1:] != idx[:-1]]), 0)
        half = (heights[1] - heights[0]) / 2
        self.parts = []
        for k in range(step.max() + 1):
            on = step == k
            first, last = on.argmax(0), len(heights) - 1 - on[::-1].argmax(0)
            use = on.any(0)
            self.parts.append((np.take_along_axis(idx, first[None], 0)[0], np.where(use, heights[first] - half, 1e3).astype("f4"),
                               np.where(use, heights[last] + half, -1e3).astype("f4")))
        self.low = idx[np.abs(heights - 1.0).argmin()]
        self.scale = 4.342945 / np.sin(np.radians(G.elevation_azimuth(lat, lon, sat_lon)[0]))

    def __call__(self, mask, top, depth):
        """mask: 0/1 clear, 2/3 cloudy, below 0 missing. top in 100 m and depth in 0.1 (255 missing)."""
        cloudy = mask >= 2
        z = np.where(cloudy & (top != MISSING), top, 0).astype("f4").reshape(-1) * 0.1
        tau = np.where(cloudy, np.where(depth != MISSING, depth * 0.1, 99.0), 0).astype("f4").reshape(-1)
        tau[(z > 0) & (z < self.ice)] = 99.0
        lost = (cloudy & (top == MISSING)).reshape(-1)       # cloudy but no height: block at any height
        if not self.slant:
            i = self.parts[0][0]
            return np.minimum(np.where(lost[i], 99.0, tau[i]) * self.scale, MAX_DB)
        best = np.zeros(self.low.shape, "f4")
        for i, lo, hi in self.parts:
            zi = z[i]
            np.maximum(best, np.where((zi > 0) & (zi >= lo) & (zi - self.dz <= hi), tau[i], 0), out=best)
        i = self.low                # no height retrieved: judge by the pixel at about 1 km
        best = np.where(lost[i], 99.0, best)
        return np.minimum(best * self.scale, MAX_DB)


def hidden_share(cover, elevation):
    """Chance that low cloud blocks a slanted path when a person on the ground sees it over the share `cover` of the sky.

    Model of Malick, Allen and Zakanycz (SPIE 195, 1979): the free share is [1 - s (1 + 3 s) / 4] ^ [1 + (0.55 - s / 2) tan z],
    with the zenith angle z.
    """
    s, t = np.asarray(cover, float), np.tan(np.radians(90 - np.asarray(elevation, float)))
    return 1 - (1 - s * (1 + 3 * s) / 4) ** (1 + (0.55 - s / 2) * t)
