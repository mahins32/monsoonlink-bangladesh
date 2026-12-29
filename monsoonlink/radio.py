"""Rain on the radio backup, from hourly rain fields and the ITU-R models.

ITU-R P.837-7 describes the rain of a month by its total and its temperature: a share P0 of the time is
wet, and the rate inside the wet time is lognormal. We apply the same rule to every hour. With hourly
rain m (mm) and the monthly parameter r, the hour is wet for the share min(m / r, 1). The sum over a
month gives back the monthly model, so long-term statistics stay those of the recommendation, while the
timing comes from the weather record.
"""
import numpy as np
from math import log
from scipy.special import erfc

HEIGHT = 5.36                                 # km, mean rain height over Bangladesh (ITU-R P.839)


def specific(freq, elevation, tilt=45.0):
    """k and alpha of ITU-R P.838-3."""
    import itur
    k, a = itur.models.itu838.rain_specific_attenuation_coefficients(freq, elevation, tilt)
    return float(k), float(a)


def loss(rate, freq, elevation, tilt=45.0, height=HEIGHT):
    """Rain loss in dB of a slanted path when the station itself has the rain rate `rate` in mm/h.

    Heavy rain cells are small, so the path is shortened by the usual factor 1 / (1 + ground length / L0),
    L0 = 35 exp(-0.015 R) km with R limited to 100 mm/h.
    """
    k, a = specific(freq, elevation, tilt)
    rate = np.asarray(rate, float)
    e = np.radians(elevation)
    slant = height / np.sin(e)
    l0 = 35 * np.exp(-0.015 * np.minimum(rate, 100))
    return k * rate**a * slant / (1 + slant * np.cos(e) / l0)


def limit_rate(margin, freq, elevation, tilt=45.0):
    """Rain rate at which the loss reaches the margin."""
    r = np.geomspace(0.1, 300, 4000)
    return float(np.interp(margin, np.maximum.accumulate(loss(r, freq, elevation, tilt)), r))


def monthly_rate(temperature=28.5):
    """r of ITU-R P.837-7, mm/h."""
    return 0.5874 * np.exp(0.0883 * temperature)


def chance_above(rain, rate, temperature=28.5):
    """Share of an hour in which the one-minute rain rate is above `rate`, for the hourly rain in mm."""
    r = monthly_rate(temperature)
    rain = np.asarray(rain, float)
    wet = np.minimum(rain / r, 1.0)
    mean = np.maximum(rain, r)                # when the whole hour is wet, the rate itself goes up
    return wet * 0.5 * erfc((np.log(rate) + 0.7938 - np.log(mean)) / 1.26 / np.sqrt(2))
