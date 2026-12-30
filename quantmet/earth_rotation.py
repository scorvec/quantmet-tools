"""Length of day: what the atmosphere's angular momentum does to it, and what the measured rotation says once the zonal
Earth tides are taken out.

The solid Earth and the atmosphere exchange angular momentum, so when westerly winds strengthen the Earth turns more
slowly and the day gets longer (Barnes et al. 1983; Eubanks 1993):

    dLOD = 86 400 s x ( 0.998 dM_r + 0.756 dM_O ) / (C_m Omega)

M_r the angular momentum of the winds (conservation.relative_aam), M_O that of the mass distribution
(conservation.mass_aam) and C_m the polar moment of inertia of the mantle; 0.756 allows for the Earth yielding under
the load. 1e25 kg m^2/s of wind angular momentum is 0.166 ms, of the mass term 0.126 ms.

Numerical notes that matter in practice:
- USE DIFFERENCES OR ANOMALIES. The formula is for changes; the absolute M_O gives a meaningless offset.
- UNDER AN INVERTED BAROMETER THE SEA CARRIES NO LOAD. Over the ocean the mass term should use the ocean-mean surface
  pressure, or the atmosphere is credited with changes that the sea level cancels.
- TAKE THE TIDES OUT FIRST. The zonal tides change the length of day by several tenths of a millisecond at 9 to 28
  days, as much as the weather does. zonal_tides is the RG_ZONT2 model of the IERS Conventions (2010), chapter 8: 62
  terms, periods of 5 days to 18.6 years.
- LEAP SECONDS. UT1-UTC jumps up by 1 s at each; length_of_day removes the jumps before it differentiates.

The length-of-day test of https://scorvec.com/aam.html.

Requires: numpy only.
"""

from __future__ import annotations

import numpy as np

from .constants import OMEGA

__all__ = ["aam_to_lod", "zonal_tides", "length_of_day", "mjd", "C_MANTLE"]

DAY_S = 86400.0
C_MANTLE = 7.1236e37  # kg m^2, polar moment of inertia of the mantle (Eubanks 1993)
LOAD_MOTION, LOAD_MASS = 0.998, 0.756
_MJD_J2000 = 51544.5

# RG_ZONT2 (IERS Conventions 2010, Table 8.1): multipliers of l, l', F, D, Omega, then the UT1 sine and cosine
# (1e-4 s) and the LOD cosine and sine (1e-5 s) coefficients. The omega columns are not needed here.
_ZONT2 = np.array(
    [
        [1, 0, 2, 2, 2, -0.0235, 0.0000, 0.2617, 0.0000],
        [2, 0, 2, 0, 1, -0.0404, 0.0000, 0.3706, 0.0000],
        [2, 0, 2, 0, 2, -0.0987, 0.0000, 0.9041, 0.0000],
        [0, 0, 2, 2, 1, -0.0508, 0.0000, 0.4499, 0.0000],
        [0, 0, 2, 2, 2, -0.1231, 0.0000, 1.0904, 0.0000],
        [1, 0, 2, 0, 0, -0.0385, 0.0000, 0.2659, 0.0000],
        [1, 0, 2, 0, 1, -0.4108, 0.0000, 2.8298, 0.0000],
        [1, 0, 2, 0, 2, -0.9926, 0.0000, 6.8291, 0.0000],
        [3, 0, 0, 0, 0, -0.0179, 0.0000, 0.1222, 0.0000],
        [-1, 0, 2, 2, 1, -0.0818, 0.0000, 0.5384, 0.0000],
        [-1, 0, 2, 2, 2, -0.1974, 0.0000, 1.2978, 0.0000],
        [1, 0, 0, 2, 0, -0.0761, 0.0000, 0.4976, 0.0000],
        [2, 0, 2, -2, 2, 0.0216, 0.0000, -0.1060, 0.0000],
        [0, 1, 2, 0, 2, 0.0254, 0.0000, -0.1211, 0.0000],
        [0, 0, 2, 0, 0, -0.2989, 0.0000, 1.3804, 0.0000],
        [0, 0, 2, 0, 1, -3.1873, 0.2010, 14.6890, 0.9266],
        [0, 0, 2, 0, 2, -7.8468, 0.5320, 36.0910, 2.4469],
        [2, 0, 0, 0, -1, 0.0216, 0.0000, -0.0988, 0.0000],
        [2, 0, 0, 0, 0, -0.3384, 0.0000, 1.5433, 0.0000],
        [2, 0, 0, 0, 1, 0.0179, 0.0000, -0.0813, 0.0000],
        [0, -1, 2, 0, 2, -0.0244, 0.0000, 0.1082, 0.0000],
        [0, 0, 0, 2, -1, 0.0470, 0.0000, -0.2004, 0.0000],
        [0, 0, 0, 2, 0, -0.7341, 0.0000, 3.1240, 0.0000],
        [0, 0, 0, 2, 1, -0.0526, 0.0000, 0.2235, 0.0000],
        [0, -1, 0, 2, 0, -0.0508, 0.0000, 0.2073, 0.0000],
        [1, 0, 2, -2, 1, 0.0498, 0.0000, -0.1312, 0.0000],
        [1, 0, 2, -2, 2, 0.1006, 0.0000, -0.2640, 0.0000],
        [1, 1, 0, 0, 0, 0.0395, 0.0000, -0.0968, 0.0000],
        [-1, 0, 2, 0, 0, 0.0470, 0.0000, -0.1099, 0.0000],
        [-1, 0, 2, 0, 1, 0.1767, 0.0000, -0.4115, 0.0000],
        [-1, 0, 2, 0, 2, 0.4352, 0.0000, -1.0093, 0.0000],
        [1, 0, 0, 0, -1, 0.5339, 0.0000, -1.2224, 0.0000],
        [1, 0, 0, 0, 0, -8.4046, 0.2500, 19.1647, 0.5701],
        [1, 0, 0, 0, 1, 0.5443, 0.0000, -1.2360, 0.0000],
        [0, 0, 0, 1, 0, 0.0470, 0.0000, -0.1000, 0.0000],
        [1, -1, 0, 0, 0, -0.0555, 0.0000, 0.1169, 0.0000],
        [-1, 0, 0, 2, -1, 0.1175, 0.0000, -0.2332, 0.0000],
        [-1, 0, 0, 2, 0, -1.8236, 0.0000, 3.6018, 0.0000],
        [-1, 0, 0, 2, 1, 0.1316, 0.0000, -0.2587, 0.0000],
        [1, 0, -2, 2, -1, 0.0179, 0.0000, -0.0344, 0.0000],
        [-1, -1, 0, 2, 0, -0.0855, 0.0000, 0.1542, 0.0000],
        [0, 2, 2, -2, 2, -0.0573, 0.0000, 0.0395, 0.0000],
        [0, 1, 2, -2, 1, 0.0329, 0.0000, -0.0173, 0.0000],
        [0, 1, 2, -2, 2, -1.8847, 0.0000, 0.9726, 0.0000],
        [0, 0, 2, -2, 0, 0.2510, 0.0000, -0.0910, 0.0000],
        [0, 0, 2, -2, 1, 1.1703, 0.0000, -0.4135, 0.0000],
        [0, 0, 2, -2, 2, -49.7174, 0.4330, 17.1056, 0.1490],
        [0, 2, 0, 0, 0, -0.1936, 0.0000, 0.0666, 0.0000],
        [2, 0, 0, -2, -1, 0.0489, 0.0000, -0.0154, 0.0000],
        [2, 0, 0, -2, 0, -0.5471, 0.0000, 0.1670, 0.0000],
        [2, 0, 0, -2, 1, 0.0367, 0.0000, -0.0108, 0.0000],
        [0, -1, 2, -2, 1, -0.0451, 0.0000, 0.0082, 0.0000],
        [0, 1, 0, 0, -1, 0.0921, 0.0000, -0.0167, 0.0000],
        [0, -1, 2, -2, 2, 0.8281, 0.0000, -0.1425, 0.0000],
        [0, 1, 0, 0, 0, -15.8887, 0.1530, 2.7332, 0.0263],
        [0, 1, 0, 0, 1, -0.1382, 0.0000, 0.0225, 0.0000],
        [1, 0, 0, -1, 0, 0.0348, 0.0000, -0.0053, 0.0000],
        [2, 0, -2, 0, 0, -0.1372, 0.0000, -0.0079, 0.0000],
        [-2, 0, 2, 0, 1, 0.4211, 0.0000, -0.0203, 0.0000],
        [-1, 1, 0, 1, 0, -0.0404, 0.0000, 0.0008, 0.0000],
        [0, 0, 0, 0, 2, 7.8998, 0.0000, 0.1460, 0.0000],
        [0, 0, 0, 0, 1, -1617.2681, 0.0000, -14.9471, 0.0000],
    ]
)
# Delaunay arguments l, l', F, D, Omega (IERS 2010 FUNDARG, Simon et al. 1994): arcsec polynomials in T
_FUNDARG = np.array(
    [
        [485868.249036, 1717915923.2178, 31.8792, 0.051635, -0.00024470],
        [1287104.79305, 129596581.0481, -0.5532, 0.000136, -0.00001149],
        [335779.526232, 1739527262.8478, -12.7512, -0.001037, 0.00000417],
        [1072260.70369, 1602961601.2090, -6.3706, 0.006593, -0.00003169],
        [450160.398036, -6962890.5431, 7.4722, 0.007702, -0.00005939],
    ]
)
_ARCSEC = np.pi / 648000.0


def aam_to_lod(m_rel=0.0, m_mass=0.0):
    """Length-of-day change (ms) of changes in the wind term m_rel and the mass term m_mass of the atmosphere's angular
    momentum (kg m^2/s)."""
    chi = (LOAD_MOTION * np.asarray(m_rel, float) + LOAD_MASS * np.asarray(m_mass, float)) / (C_MANTLE * OMEGA)
    return DAY_S * 1e3 * chi


def mjd(dates) -> np.ndarray:
    """Modified Julian date of datetime64-like dates."""
    d = np.asarray(dates, dtype="datetime64[ms]") - np.datetime64("1970-01-01", "ms")
    return d.astype(np.int64) / 86400e3 + 40587.0


def zonal_tides(date_mjd) -> tuple[np.ndarray, np.ndarray]:
    """(dUT1 in s, dLOD in ms) of the zonal Earth tides at modified Julian dates (RG_ZONT2). Subtract them from
    measured values for the tide-free rotation, UT1R and LODR. The 69 s between UTC and terrestrial time are ignored."""
    t = (np.atleast_1d(np.asarray(date_mjd, float)) - _MJD_J2000) / 36525.0
    args = np.mod(_FUNDARG @ np.stack([t**k for k in range(5)]), 1296000.0) * _ARCSEC
    arg = _ZONT2[:, :5] @ args
    sin, cos = np.sin(arg), np.cos(arg)
    dut1 = (_ZONT2[:, 5:6] * sin + _ZONT2[:, 6:7] * cos).sum(0) * 1e-4
    dlod = (_ZONT2[:, 7:8] * cos + _ZONT2[:, 8:9] * sin).sum(0) * 1e-5
    return dut1, dlod * 1e3


def length_of_day(date_mjd, ut1_utc, tides: bool = True) -> np.ndarray:
    """Length of day in excess of 86 400 s (ms) from daily UT1-UTC (s): minus its rate, by centred differences over two
    days, NaN at both ends. date_mjd: consecutive days. tides=True removes the zonal Earth tides (zonal_tides)."""
    d, ut = np.asarray(date_mjd, float), np.asarray(ut1_utc, float)
    if d.shape != ut.shape or d.ndim != 1 or not np.allclose(np.diff(d), 1.0):
        raise ValueError("one UT1-UTC value a day, on consecutive days")
    ut = ut - np.r_[0.0, np.cumsum(np.diff(ut) > 0.5)]  # leap seconds
    if tides:
        ut = ut - zonal_tides(d)[0]
    out = np.full(ut.size, np.nan)
    out[1:-1] = -(ut[2:] - ut[:-2]) / 2.0 * 1e3
    return out
