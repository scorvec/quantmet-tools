"""Real-time multivariate MJO (RMM) style indices: projection of normalised, meridionally averaged OLR and zonal-wind
anomalies onto a pair of combined EOFs, and the Wheeler-Hendon phase of an (RMM1, RMM2) pair.

Wheeler & Hendon (2004, Mon. Wea. Rev. 132, 1917-1932) project the 15S-15N mean anomalies of OLR, u850 and u200,
each divided by its global (all-longitude) standard deviation and concatenated, onto the first two EOFs of that
combined field, and divide the two principal components by their standard deviations. rmm_project does that
arithmetic for EOFs and normalisation factors the caller supplies (the published WH04 set, or EOFs of another
reanalysis or model); removing the seasonal cycle, the interannual signal (WH04: ENSO regression and the previous 120
days' mean) and choosing the latitude band are the caller's preprocessing.

Numerical notes that matter in practice:
- OCTANT EDGES ARE HALF-OPEN. Phase k covers angles [-180 + 45 (k - 1), -180 + 45 k) degrees of atan2(RMM2, RMM1):
  phase 1 is [-180, -135), phase 5 [0, 45), and an angle of exactly 180 (RMM2 = 0, RMM1 < 0) is phase 1. rmm_phase
  decides the edges with exact comparisons of RMM1 and RMM2 rather than a rounded angle, so a point on an edge
  always lands in the same phase.
- NO MJO, NO PHASE. Below an amplitude of 1 (the usual threshold) the phase angle is noise; rmm_phase returns 0 (or
  NaN with below=np.nan) there instead of a phase.

Requires: numpy only.
"""

from __future__ import annotations

import numpy as np

__all__ = ["rmm_project", "rmm_phase"]


def _band_mean(f, lat):
    f = np.asarray(f, float)
    if lat is None:
        return f
    w = np.cos(np.deg2rad(np.asarray(lat, float)))
    if f.shape[-2] != w.size:
        raise ValueError("lat must match the second-to-last axis of each field")
    return np.tensordot(f, w / w.sum(), axes=([-2], [0]))


def rmm_project(olr, u850, u200, eofs, norms, pc_norm=None, lat=None):
    """(RMM1, RMM2) from anomalies of OLR, u850 and u200.

    olr, u850, u200 : (..., lon) meridionally averaged anomalies, or (..., lat, lon) with `lat` given (then averaged
                      here with cos(lat) weights over the latitudes passed; NaN propagates)
    eofs            : (neof >= 2, 3 nlon): the combined EOFs, in the order OLR, u850, u200 along the second axis, on
                      the fields' longitudes; only the first two are used
    norms           : (3,) the factors each field is divided by before projection (WH04: the global standard
                      deviation of each field's band-mean anomaly), scalars or (nlon,) arrays
    pc_norm         : optional (2,) standard deviations the two projections are divided by (WH04: those of the
                      EOF period's principal components), so that RMM1 and RMM2 have unit variance there
    Returns (rmm1, rmm2), each with the fields' leading shape."""
    fields = [_band_mean(f, lat) for f in (olr, u850, u200)]
    nlon = fields[0].shape[-1]
    if any(f.shape != fields[0].shape for f in fields):
        raise ValueError("olr, u850 and u200 must have the same shape")
    if len(norms) != 3:
        raise ValueError("norms: one factor per field (OLR, u850, u200)")
    x = np.concatenate([f / np.asarray(n, float) for f, n in zip(fields, norms)], axis=-1)
    e = np.asarray(eofs, float)
    if e.ndim != 2 or e.shape[0] < 2 or e.shape[1] != 3 * nlon:
        raise ValueError(f"eofs must be (neof >= 2, {3 * nlon}) for {nlon} longitudes")
    pcs = x @ e[:2].T
    if pc_norm is not None:
        pcs = pcs / np.asarray(pc_norm, float)
    return pcs[..., 0], pcs[..., 1]


def rmm_phase(rmm1, rmm2, min_amp: float = 1.0, below=0):
    """Wheeler-Hendon phase 1..8 of (RMM1, RMM2): phase k for atan2(RMM2, RMM1) in [-180 + 45 (k - 1), -180 + 45 k)
    degrees (phase 1: -180 to -135; enhanced convection over the Western Hemisphere and Africa in 8 and 1, the
    Indian Ocean in 2-3, the Maritime Continent in 4-5, the western Pacific in 6-7). Where the amplitude sqrt(RMM1^2 + RMM2^2) is below min_amp, or an input is not finite, the result is
    `below`: 0 (default, integer output) or np.nan (float output). The origin always gets `below`."""
    x, y = np.broadcast_arrays(np.asarray(rmm1, float), np.asarray(rmm2, float))
    ax, ay = np.abs(x), np.abs(y)
    phase = np.select(
        [
            (x < 0) & (y <= 0) & (ay < ax),  # [-180, -135)
            (x < 0) & (y < 0) & (ay >= ax),  # [-135, -90)
            (x >= 0) & (y < 0) & (ay > ax),  # [-90, -45)
            (x > 0) & (y < 0) & (ay <= ax),  # [-45, 0)
            (x > 0) & (y >= 0) & (ay < ax),  # [0, 45)
            (x > 0) & (y > 0) & (ay >= ax),  # [45, 90)
            (x <= 0) & (y > 0) & (ay > ax),  # [90, 135)
            (x < 0) & (y > 0) & (ay <= ax),  # [135, 180)
        ],
        np.arange(1, 9),
        0,
    )
    weak = ~(np.isfinite(x) & np.isfinite(y)) | ~(np.hypot(x, y) >= min_amp) | ((x == 0) & (y == 0))
    if isinstance(below, (int, np.integer)) and not isinstance(below, bool):
        out = np.where(weak, int(below), phase)
    else:
        out = np.where(weak, float(below), phase.astype(float))
    return out if out.ndim else out.item()
