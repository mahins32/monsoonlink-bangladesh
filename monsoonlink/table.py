"""One clock and one list of places for the whole study.

The study covers June to September of 2020 to 2026. The table holds one row for every 20 minutes of
these months, so year y starts at row (y - 2020) * SEASON.
"""
from datetime import datetime, timedelta
import numpy as np

STEP = 20                                   # minutes
SEASON = 122 * 72                           # rows per year, 1 June to 30 September
YEARS = tuple(range(2020, 2027))
FULL = (2020, 2021, 2022, 2024, 2025, 2026) # 2023 has images only from 20 August
ROWS = len(YEARS) * SEASON
MARGIN = 6.0                                # dB that the laser link can lose in thin ice cloud
AGE = 2                                     # steps between the newest usable image and the slot it decides
LEADS = tuple(range(2, 10))                 # planned slots, in steps after the newest image

# name, ISD number, latitude, longitude: every town in Bangladesh with a weather observer in the open archive
TOWNS = [
    ("Tetulia", 41850, 26.350, 88.600), ("Saidpur", 41858, 25.750, 88.917), ("Rangpur", 41859, 25.733, 89.233),
    ("Kurigram", 41862, 25.800, 89.550), ("Dinajpur", 41863, 25.650, 88.683), ("Bogura", 41883, 24.850, 89.367),
    ("Mymensingh", 41886, 24.717, 90.433), ("Sylhet", 41891, 24.963, 91.867), ("Rajshahi", 41895, 24.437, 88.617),
    ("Ishwardi", 41907, 24.153, 89.049), ("Tangail", 41909, 24.250, 89.933), ("Sreemangal", 41915, 24.300, 91.733),
    ("Dhaka", 41923, 23.779, 90.383), ("Chuadanga", 41926, 23.650, 88.817), ("Faridpur", 41929, 23.600, 89.850),
    ("Cumilla", 41933, 23.433, 91.183), ("Jashore", 41936, 23.184, 89.161), ("Madaripur", 41939, 23.167, 90.183),
    ("Chandpur", 41941, 23.267, 90.700), ("Feni", 41943, 23.033, 91.417), ("Satkhira", 41946, 22.717, 89.083),
    ("Khulna", 41947, 22.783, 89.533), ("Barishal", 41950, 22.750, 90.367), ("Bhola", 41951, 22.683, 90.650),
    ("Maijdee", 41953, 22.867, 91.100), ("Mongla", 41958, 22.600, 89.500), ("Patuakhali", 41960, 22.333, 90.333),
    ("Hatiya", 41963, 22.433, 91.100), ("Sandwip", 41964, 22.483, 91.433), ("Sitakunda", 41965, 22.583, 91.700),
    ("Rangamati", 41966, 22.533, 92.200), ("Chattogram", 41978, 22.250, 91.813), ("Khepupara", 41984, 21.983, 90.233),
    ("Kutubdia", 41989, 21.817, 91.850), ("Cox's Bazar", 41992, 21.452, 91.964), ("Teknaf", 41998, 20.867, 92.300)]
NAMES = [t[0] for t in TOWNS]
WMO = [t[1] for t in TOWNS]
LAT = np.array([t[2] for t in TOWNS])
LON = np.array([t[3] for t in TOWNS])


def row(t):
    """Row of a datetime, or -1 outside the season."""
    if t.year not in YEARS or not 6 <= t.month <= 9:
        return -1
    return (t.year - 2020) * SEASON + int((t - datetime(t.year, 6, 1)).total_seconds() // (60 * STEP))


def when(k):
    y, r = divmod(int(k), SEASON)
    return datetime(2020 + y, 6, 1) + timedelta(minutes=STEP * r)


def rows_of(year):
    return np.arange((year - 2020) * SEASON, (year - 2019) * SEASON)


def year_of(k):
    return 2020 + np.asarray(k) // SEASON


def clock(k):
    """Local hour (UTC+6) and day of the season as smooth features."""
    r = np.asarray(k) % SEASON
    h = 2 * np.pi * ((r * STEP / 60.0 + 6) % 24) / 24
    d = 2 * np.pi * (151 + r / 72.0) / 365.25
    return np.stack([np.sin(h), np.cos(h), np.sin(2 * h), np.cos(2 * h), np.sin(d), np.cos(d)], -1).astype("f4")
