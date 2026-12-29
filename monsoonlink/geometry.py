"""Where a laser path to a geostationary satellite appears in the image of another satellite.

A cloud image is a view from the weather satellite, not a map of the sky above each pixel.
A cloud at 12 km over Dhaka is drawn almost 20 km away from the ground point below it, and the
laser path itself leans towards its own satellite. Both shifts are computed here exactly on the
WGS84 ellipsoid, so a path becomes a list of (height, image row, image column).
"""
import numpy as np

A, B = 6378.137, 6356.7523          # Earth radii, km
R_GEO = 42164.0                     # orbit radius, km
HIMAWARI = 140.7                    # degrees east
BSAT = 119.1                        # orbital slot of Bangladesh Satellite-1
COFF, CFAC = 2750.5, 20466275 / 65536.0   # AHI 2 km full disk grid (pixels per degree)


def ecef(lat, lon, h=0.0):
    """Geodetic degrees and km to Earth-fixed coordinates in km."""
    p, l = np.radians(lat), np.radians(lon)
    e2 = 1 - (B / A) ** 2
    n = A / np.sqrt(1 - e2 * np.sin(p) ** 2)
    return np.stack([(n + h) * np.cos(p) * np.cos(l), (n + h) * np.cos(p) * np.sin(l),
                     (n * (1 - e2) + h) * np.sin(p)], -1)


def geo_position(lon):
    l = np.radians(lon)
    return R_GEO * np.array([np.cos(l), np.sin(l), 0.0])


def up(lat, lon):
    p, l = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(p) * np.cos(l), np.cos(p) * np.sin(l), np.sin(p) * np.ones_like(l)], -1)


def elevation_azimuth(lat, lon, sat_lon):
    """Look angles in degrees from the ground to a geostationary satellite."""
    d = geo_position(sat_lon) - ecef(lat, lon)
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    p, l = np.radians(lat), np.radians(lon)
    e = np.stack([-np.sin(l), np.cos(l), 0 * l], -1)
    n = np.stack([-np.sin(p) * np.cos(l), -np.sin(p) * np.sin(l), np.cos(p)], -1)
    el = np.degrees(np.arcsin((d * up(lat, lon)).sum(-1)))
    return el, np.degrees(np.arctan2((d * e).sum(-1), (d * n).sum(-1))) % 360


def pixel(point, view_lon=HIMAWARI):
    """Image row and column (AHI 2 km grid, from zero) of an Earth-fixed point as seen from orbit."""
    l = np.radians(view_lon)
    x = point[..., 0] * np.cos(l) + point[..., 1] * np.sin(l)
    y = -point[..., 0] * np.sin(l) + point[..., 1] * np.cos(l)
    z = point[..., 2]
    r = R_GEO - x
    ax, ay = np.degrees(np.arctan2(y, r)), np.degrees(np.arcsin(z / np.sqrt(r**2 + y**2 + z**2)))
    return COFF - 1 - ay * CFAC, COFF - 1 + ax * CFAC


def path_points(lat, lon, heights, sat_lon=BSAT):
    """Earth-fixed points of the path to `sat_lon` at the given heights above the ellipsoid."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    g = ecef(lat, lon)
    d = geo_position(sat_lon) - g
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    s = (d * up(lat, lon)).sum(-1)
    h = np.asarray(heights, float)
    t = h / s[..., None]
    for _ in range(3):              # the ground curves away under the path
        q = g[..., None, :] + t[..., None] * d[..., None, :]
        t = t + (h - height(q)) / s[..., None]
    return g[..., None, :] + t[..., None] * d[..., None, :]


def height(q):
    """Height above the ellipsoid in km (accurate to a metre below 100 km)."""
    rho = np.hypot(q[..., 0], q[..., 1])
    p = np.arctan2(q[..., 2] * A**2, rho * B**2)
    for _ in range(3):
        n = A / np.sqrt(1 - (1 - (B / A) ** 2) * np.sin(p) ** 2)
        p = np.arctan2(q[..., 2] + (1 - (B / A) ** 2) * n * np.sin(p), rho)
    n = A / np.sqrt(1 - (1 - (B / A) ** 2) * np.sin(p) ** 2)
    return rho * np.cos(p) + q[..., 2] * np.sin(p) - A**2 / n


def path_pixels(lat, lon, heights, sat_lon=BSAT, view_lon=HIMAWARI):
    return pixel(path_points(lat, lon, heights, sat_lon), view_lon)
