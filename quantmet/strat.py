"""Sudden stratospheric warmings from the zonal-mean zonal wind at 60N, 10 hPa: the Charlton & Polvani (2007)
reversal rule with its separation and final-warming tests.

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

Requires: numpy only.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass

import numpy as np

__all__ = ["ssw_cp07", "SSWEvents"]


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
