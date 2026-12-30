"""Sudden stratospheric warmings and the shape of the polar vortex: the Charlton & Polvani (2007) reversal rule with its
separation and final-warming tests, and the centre, elongation, area and number of centres of the vortex on a map.

Charlton & Polvani (2007, J. Climate 20, 449-469) define a major midwinter warming by the zonal-mean zonal wind u at
60N and 10 hPa (ssw_cp07 takes any daily series, e.g. 60S for the southern hemisphere with a shifted season):

  1. ONSET: the first easterly day (u < 0) after a westerly day (u >= 0), between the first day of the season's first
     month and the last day of its last month (November-March). A vortex that is still easterly when the season opens
     (summer easterlies not yet replaced) has no onset until westerlies have set in and broken down again.
  2. SEPARATION: after an event, u must be westerly for `separation_days` (20) consecutive days before a new onset can
     count; a reversal that comes back sooner is the same event. The rule restarts each season.
  3. FINAL WARMING: an onset is a midwinter warming only if u then returns to westerly for `return_days` (10)
     consecutive days that end by `return_by` (30 April). Otherwise it is the spring final warming and is reported
     separately, not as an event.

Numerical notes that matter in practice:
- THE END OF THE RECORD. An onset whose return test is still open when the data stop (in March of the current
  winter, or at the end of a forecast) can be neither confirmed nor rejected. ``truncated`` says what to do with it:
  "drop" (default) leaves it out, so a climatology never counts a final warming in the making; "keep" reports it
  with ``truncated=True``, for a real-time monitor. Either way it blocks a second onset within the separation run.
- MISSING DAYS are neither westerly nor easterly: a NaN breaks a westerly run and cannot precede an onset. Dates may
  have gaps; they are placed on a daily calendar with NaN in between.

THE VORTEX ON A MAP (vortex_shape, vortex_state) is the region poleward of 30 degrees where a field lies beyond an edge
value: geopotential height below it, or potential vorticity above it. Its centre and aspect ratio are the moments of the
excess over the edge on an equal-area polar plane (Waugh 1997; Seviour et al. 2013), its centres the separate regions
inside a deeper contour.

- THE EDGE BELONGS TO THE DATASET. Two reanalyses differ by tens of metres in their mean 10 hPa height at 60N; take each
  one's own winter mean there (30145 m in MERRA-2, December-March), or a height bias reads as a stronger vortex.
- A MEAN OF MAPS HAS NO SHAPE. Two members with vortices displaced to opposite sides average to a centred one: classify
  each member and count.
- ASPECT RATIO ALONE MISSES SPLITS. Two centres of unequal size can have a modest aspect ratio; of 20 past
  warmings already typed as splits or displacements, a ratio of 2.4 typed 17 the same way, counting centres all 20.

Requires: numpy; scipy (scipy.ndimage) for the vortex centres.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass

import numpy as np

from .constants import A_EARTH

__all__ = ["ssw_cp07", "SSWEvents", "vortex_shape", "VortexShape", "vortex_centres", "vortex_state", "VORTEX_STATES"]

VORTEX_STATES = ("centred", "displaced", "split", "none")


@dataclass
class SSWEvents:
    """onsets (datetime64[D]) of the warmings found; truncated (bool, one per onset: the return test was cut off by
    the end of the record, only with truncated="keep"); final_warmings (datetime64[D]), onsets rejected by the
    final-warming rule; season (the season key of each onset: the year in which the season ends)."""

    onsets: np.ndarray
    truncated: np.ndarray
    final_warmings: np.ndarray
    season: np.ndarray


def ssw_cp07(
    u,
    dates,
    season=(11, 3),
    return_days: int = 10,
    separation_days: int = 20,
    return_by=(4, 30),
    truncated: str = "drop",
) -> SSWEvents:
    """Major sudden stratospheric warmings by the Charlton & Polvani (2007) rule (module docstring: onset,
    separation, final warming, end of record).

    u          : daily zonal-mean zonal wind (m/s) at 60N, 10 hPa (or any reversal index), one value per date
    dates      : daily dates (anything numpy.datetime64 accepts), increasing; gaps become NaN days
    season     : (first month, last month) in which onsets may fall, wrapping the year end when first > last
    return_days: consecutive westerly days that must follow an onset (10) ...
    return_by  : ... ending by this (month, day) (30 April), the first such date after the season closes
    separation_days : consecutive westerly days required between two events of one season (20)
    truncated  : "drop" or "keep" an onset whose return test the end of the record cuts off."""
    if truncated not in ("drop", "keep"):
        raise ValueError("truncated is 'drop' or 'keep'")
    d = np.asarray(dates, dtype="datetime64[D]")
    v = np.asarray(u, float).ravel()
    if d.shape != v.shape:
        raise ValueError("one date per value")
    if d.size and (np.diff(d) <= np.timedelta64(0, "D")).any():
        raise ValueError("dates must be strictly increasing")
    empty = np.array([], "datetime64[D]")
    if d.size < 2:
        return SSWEvents(empty, np.zeros(0, bool), empty, np.zeros(0, int))
    days = np.arange(d[0], d[-1] + 1)
    x = np.full(days.size, np.nan)
    x[(d - d[0]).astype(int)] = v
    fin = np.isfinite(x)
    east = fin & (x < 0)
    west = fin & (x >= 0)
    run = np.zeros(days.size, int)  # length of the westerly run ending on each day
    for i in range(days.size):
        run[i] = run[i - 1] + 1 if west[i] and i > 0 else int(west[i])

    m0, m1 = season
    month = days.astype("datetime64[M]").astype(int) % 12 + 1
    in_season = ((month >= m0) | (month <= m1)) if m0 > m1 else ((month >= m0) & (month <= m1))
    year = days.astype("datetime64[Y]").astype(int) + 1970
    key = np.where((month >= m0) & (m0 > m1), year + 1, year)  # the year in which the season ends

    def deadline(k):
        """Index of the return_by date of season k (may lie beyond the record)."""
        end_month = _dt.date(k + (m1 == 12), m1 % 12 + 1, 1) - _dt.timedelta(days=1)  # last day of the season
        rb = _dt.date(k, *return_by)
        if rb < end_month:
            rb = _dt.date(k + 1, *return_by)
        return int((np.datetime64(rb, "D") - days[0]).astype(int))

    onsets, trunc, finals, seasons = [], [], [], []
    last = {}  # season -> index of its last event (kept, dropped or truncated)
    for i in range(1, days.size):
        if not (in_season[i] and east[i] and west[i - 1]):
            continue
        k = int(key[i])
        if k in last and not (run[last[k] + 1 : i] >= separation_days).any():
            continue
        last[k] = i
        stop = deadline(k)
        window = run[i + 1 : min(stop, days.size - 1) + 1]
        if (window >= return_days).any():
            onsets.append(days[i])
            trunc.append(False)
            seasons.append(k)
        elif stop > days.size - 1:  # the record ends before the test can be decided
            if truncated == "keep":
                onsets.append(days[i])
                trunc.append(True)
                seasons.append(k)
        else:
            finals.append(days[i])
    return SSWEvents(
        np.array(onsets, "datetime64[D]"),
        np.array(trunc, bool),
        np.array(finals, "datetime64[D]"),
        np.array(seasons, int),
    )


# --------------------------------------------------------------------------
# The vortex on a map
# --------------------------------------------------------------------------
@dataclass
class VortexShape:
    """Per map: lat, lon (degrees; lon 0-360) of the vortex centre; aspect, the ratio of the axes of the ellipse with
    its moments (1 = round); area (m^2) inside the edge. NaN (area 0) where nothing lies beyond the edge."""

    lat: np.ndarray
    lon: np.ndarray
    aspect: np.ndarray
    area: np.ndarray


def _polar(field, lat, lon, inside, lat_min):
    """The rows poleward of |lat_min| on its side of the equator as the excess below 0, with their latitudes taken
    positive: (excess-ready field, |lat|, lon in radians, side)."""
    if inside not in ("below", "above"):
        raise ValueError("inside is 'below' or 'above'")
    lat, f = np.asarray(lat, float), np.asarray(field, float)
    if f.shape[-2:] != (lat.size, np.size(lon)):
        raise ValueError("field is (..., lat, lon)")
    side = 1.0 if lat_min > 0 else -1.0
    rows = side * lat >= abs(lat_min)
    return (f if inside == "below" else -f)[..., rows, :], side * lat[rows], np.deg2rad(np.asarray(lon, float)), side


def vortex_shape(field, lat, lon, edge: float, inside: str = "below", lat_min: float = 30.0) -> VortexShape:
    """Centre, aspect ratio and area of the polar vortex on each map of field (..., lat, lon), global in longitude.

    edge    : the field's value at the vortex edge; inside "below" (geopotential height) or "above" (PV; for the
              southern hemisphere pass -PV)
    lat_min : the search is poleward of this; negative for the southern hemisphere
    The moments weight each point by its excess over the edge, so the centre is that of the vortex's deficit, not of
    the outline. Coordinates are Lambert's equal-area polar plane, which stretches shapes away from the pole: a round
    vortex centred at 70 degrees has an aspect ratio of 1.03, at 60 degrees 1.07."""
    f, la, lo, side = _polar(field, lat, lon, inside, lat_min)
    e = edge if inside == "below" else -edge
    phi = np.deg2rad(la)[:, None]
    r = 2 * np.sin((np.pi / 2 - phi) / 2)
    x, y = r * np.cos(lo), r * np.sin(lo)
    cell = np.cos(phi) * np.ones(lo.size)
    q = np.where(f < e, e - f, 0.0) * cell
    m0 = q.sum((-2, -1))
    with np.errstate(invalid="ignore", divide="ignore"):
        xc, yc = ((q * c).sum((-2, -1)) / m0 for c in (x, y))
        dx, dy = x - xc[..., None, None], y - yc[..., None, None]
        a, b, c = ((q * s).sum((-2, -1)) / m0 for s in (dx**2, dy**2, dx * dy))
        s = np.hypot(a - b, 2 * c)
        aspect = np.sqrt((a + b + s) / np.maximum(a + b - s, 1e-12))
        clat = side * (90 - np.rad2deg(2 * np.arcsin(np.minimum(np.hypot(xc, yc) / 2, 1))))
        clon = np.rad2deg(np.arctan2(yc, xc)) % 360
    dlat, dlon = abs(la[1] - la[0]), 2 * np.pi / lo.size
    size = A_EARTH**2 * ((f < e) * cell).sum((-2, -1)) * np.deg2rad(dlat) * dlon
    return VortexShape(clat, clon, aspect, size)


def vortex_centres(field, lat, lon, level: float, inside: str = "below", lat_min: float = 30.0, frac: float = 0.25):
    """(count, ratio) per map of field (..., lat, lon): the separate regions beyond `level` poleward of lat_min whose area
    is at least `frac` of the largest's, and the area of the second as a share of the first (0 with one). Regions join
    across the date line and over the pole; diagonal neighbours do not join. Other arguments as vortex_shape."""
    from scipy.ndimage import label

    f, la, _, _ = _polar(field, lat, lon, inside, lat_min)
    lev = level if inside == "below" else -level
    w = np.cos(np.deg2rad(la)) + 1e-9
    top = int(np.argmax(la))
    at_pole = 90 - la[top] < abs(la[1] - la[0])  # a last row that rings the pole is one neighbourhood
    count, ratio = np.zeros(f.shape[:-2], int), np.zeros(f.shape[:-2])
    for i in np.ndindex(f.shape[:-2]):
        lab, n = label(f[i] < lev)
        if n == 0:
            continue
        root = np.arange(n + 1)
        joins = [(a, b) for a, b in zip(lab[:, 0], lab[:, -1]) if a and b]
        if at_pole:
            ring = np.unique(lab[top][lab[top] > 0])
            joins += [(ring[0], b) for b in ring[1:]]
        for a, b in joins:
            root[root == root[b]] = root[a]
        area = np.zeros(n + 1)
        np.add.at(area, root[lab], np.broadcast_to(w[:, None], lab.shape))
        area[0] = 0.0  # outside
        a = np.sort(area)[::-1]
        count[i], ratio[i] = (a >= frac * a[0]).sum(), a[1] / a[0]
    return count[()], ratio[()]


def vortex_state(
    field, lat, lon, edge: float, split_level: float, inside: str = "below", lat_min: float = 30.0,
    centre_lat: float = 66.0, frac: float = 0.25,
) -> np.ndarray:  # fmt: skip
    """The state of the vortex on each map, an index of VORTEX_STATES: "split" with two or more centres beyond
    split_level (vortex_centres), else "displaced" with its centre equatorward of centre_lat (vortex_shape), else
    "centred"; "none" where nothing lies beyond the edge. For 10 hPa height split_level = edge - 150 m is a tested
    choice (module docstring). The thresholds are winter ones: early in the season the vortex is small, so "none"
    and "displaced" then say little."""
    s = vortex_shape(field, lat, lon, edge, inside, lat_min)
    n, _ = vortex_centres(field, lat, lon, split_level, inside, lat_min, frac)
    state = np.where(n >= 2, 2, np.where(np.abs(s.lat) < abs(centre_lat), 1, 0))
    return np.where(np.isnan(s.lat), 3, state)
