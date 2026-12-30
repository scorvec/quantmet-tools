"""Degree days: the midpoint and integral conventions, degree hours by time of day, degree days from daily extremes and
a diurnal shape, expected degree days of a Gaussian temperature, weighted aggregation in the right order, local-day
assembly from UTC data, day-of-year calendars (366-slot and no-leap) with a harmonic seasonal cycle, and a two-hinge
balance-point fit.

Every degree-day function returns (hdd, cdd) in the units of its temperatures. The default base is 65 (degF, the
North American convention); pass base=18 (or 15.5, 18.3...) for degC.

Numerical notes that matter in practice:
- MIDPOINT AND INTEGRAL ARE DIFFERENT QUANTITIES. The midpoint degree day max(b - (hi + lo)/2, 0) is zero whenever
  the mean of the extremes clears the base, yet a cool dawn still sits below it for hours; the integral (the time
  mean of max(b - T(t), 0), i.e. degree hours / 24) sees that. They agree only when the whole day is on one side of
  the base. A day that swings 58-78 around a 65 base (mean 68, amplitude 10) has a midpoint HDD of 0 and an integral
  HDD of 1.83 -- shoulder seasons are where the conventions part. Totals over a winter barely move.
  Neither is "right": the midpoint is the traded and published convention, the integral is a second, complementary
  measure. Degree hours split into time-of-day blocks keep where in the day the heating or cooling falls.
- KINK FIRST, WEIGHT AFTER. A degree day is a convex (hinged) function of temperature, so by Jensen's inequality
  max(b - sum w T, 0) <= sum w max(b - T, 0): weighting temperatures across locations (or ensemble members) first
  and taking the degree day of the weighted mean UNDERSTATES both HDD and CDD, without exception, and the error is
  largest exactly when it matters -- a warm aggregate annihilates the heating of every cold location in it (a
  national mean above the base reads zero HDD while half the population heats). ``weighted_dd`` applies the kink per
  location (per member) and weights afterwards. The same holds for any time aggregation.
- EXPECTED DEGREE DAYS ARE NOT THE DEGREE DAYS OF THE EXPECTED TEMPERATURE. For T ~ N(mu, sigma^2),
  E[max(b - T, 0)] = (b - mu) Phi(z) + sigma phi(z), z = (b - mu)/sigma (Thom 1954), which exceeds max(b - mu, 0) by
  up to sigma/sqrt(2 pi) (0.4 sigma) at mu = b. Use it to turn an ensemble or seasonal mean and spread into degree
  days; HDD - CDD = b - mu exactly, as for the midpoint.
- LOCAL DAYS, NOT UTC DAYS. A calendar day is local, and a local day has 23 or 25 hours across a DST change.
  ``local_days`` assembles them from UTC timestamps with zoneinfo and, by default, drops days with fewer samples than
  that day really has -- a partial first or last day otherwise shows up as a spuriously mild (or hot) day.
- A NORMALISED SHAPE IS NOT A TYPICAL DAY. dd_from_extremes builds T(h) = lo + (hi - lo) w(h). If w is the mean of
  normalised daily curves it is flatter than any real day (days peak at different hours), which biases the integral
  degree days; take w from a model of the typical day, and treat the reconstruction as an approximation (a day's
  curve cannot be recovered from its two extremes).
- 366 SLOTS. A day-of-year climatology indexed 0..365 with 29 Feb in its own slot (59) keeps 1 March at 60 in every
  year; indexing by tm_yday shifts every day after February by one in leap years. The no-leap calendar (noleap_doy,
  365 slots, as most climate models write) instead folds 29 Feb onto 28 Feb's slot. Both are 0-based by default;
  ``base=1`` gives 1-based slots (1 March = 61 on the 366 calendar, 60 on the no-leap one).
- A HARMONIC SEASONAL CYCLE fills the thin 29 Feb slot and the noise of a day-by-day mean at once: fit_harmonics fits
  a mean and nh annual harmonics (3-4 resolve the seasonal cycle of temperature) by least squares on any calendar,
  skipping NaN, and evaluates the cycle on any dates.
- BALANCE POINTS ARE FITTED, NOT ASSUMED. Energy demand against temperature is a "smile": a heating hinge, a
  dead band, a cooling hinge. fit_balance_points finds both hinges by least squares over a grid (the five-parameter
  change-point model of Kissock, Haberl & Claridge 2003), optionally with extra regressors (day of week, trend).

References: Thom (1954, Mon. Wea. Rev. 82, 1-6) on degree days and the normal distribution; Kissock, Haberl &
Claridge (2003, ASHRAE Research Project 1050: Inverse Modeling Toolkit) on change-point models; PEP 615 (zoneinfo).

Requires: numpy, scipy (normal distribution); zoneinfo (standard library, Python >= 3.9) for local days.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass

import numpy as np

__all__ = [
    "midpoint_dd",
    "integral_dd",
    "degree_hours",
    "dd_from_extremes",
    "expected_dd",
    "weighted_dd",
    "local_days",
    "LocalDays",
    "day_length_hours",
    "doy366",
    "noleap_doy",
    "sel_doy",
    "harmonic_design",
    "fit_harmonics",
    "fit_month_means",
    "HarmonicFit",
    "fit_balance_points",
    "BalancePoints",
]

BASE = 65.0


def _as(x):
    return np.asarray(x, dtype=float)


def midpoint_dd(tmax, tmin, base: float = BASE):
    """Midpoint degree days from daily extremes: m = (tmax + tmin)/2, (max(base - m, 0), max(m - base, 0))."""
    m = 0.5 * (_as(tmax) + _as(tmin))
    return np.maximum(base - m, 0.0), np.maximum(m - base, 0.0)


def integral_dd(temps, base: float = BASE, axis: int = -1, method: str = "mean"):
    """Integral degree days from sub-daily temperatures along `axis` (one day per slice).

    method "mean"   : the mean of max(base - T, 0) over the samples, each standing for an equal share of the day
                      (hourly data: degree hours / 24);
    method "linear" : the exact time mean of the hinge of the piecewise-linear curve through the samples (trapezoid
                      with the base crossings solved inside each interval) -- better for 3- or 6-hourly samples.
                      Spans first to last sample; pass the next day's first sample appended to close the day.
    NaN in a slice -> NaN (strict)."""
    t = np.moveaxis(_as(temps), axis, -1)
    if method == "mean":
        return np.maximum(base - t, 0.0).mean(-1), np.maximum(t - base, 0.0).mean(-1)
    if method != "linear":
        raise ValueError("method is 'mean' or 'linear'")
    if t.shape[-1] < 2:
        raise ValueError("'linear' needs at least two samples")
    a, b = t[..., :-1], t[..., 1:]

    def seg(u, v):  # mean over [0, 1] of max(u + (v - u) s, 0) for a linear segment u -> v
        both = (u >= 0) & (v >= 0)
        none = (u <= 0) & (v <= 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            cross = np.where(u > 0, u * u, v * v) / (2.0 * np.abs(v - u))
        return np.where(both, 0.5 * (u + v), np.where(none, 0.0, cross))

    h = seg(base - a, base - b).mean(-1)
    c = seg(a - base, b - base).mean(-1)
    return h, c


def degree_hours(
    temps, hours, base: float = BASE, blocks=((0, 6), (6, 12), (12, 18), (18, 24)), step: float = 1.0, axis: int = -1
):
    """Heating and cooling degree hours by time-of-day block.

    temps : (..., n) samples along `axis`; hours : (n,) local hour of each sample (0 <= h < 24)
    blocks: [start, end) local-hour blocks; step: hours each sample represents (1 for hourly data).
    Returns (hdh, cdh), each (..., len(blocks)). Over blocks that tile the day, sum(hdh)/24 = integral_dd."""
    t = np.moveaxis(_as(temps), axis, -1)
    hr = _as(hours)
    if hr.shape != (t.shape[-1],):
        raise ValueError("one local hour per sample")
    hh = np.maximum(base - t, 0.0) * step
    cc = np.maximum(t - base, 0.0) * step
    H, C = [], []
    for lo, hi in blocks:
        m = (hr >= lo) & (hr < hi)
        H.append(hh[..., m].sum(-1))
        C.append(cc[..., m].sum(-1))
    return np.stack(H, -1), np.stack(C, -1)


def dd_from_extremes(tmax, tmin, shape, base: float = BASE):
    """Degree days from a day's extremes and a diurnal shape: T(h) = tmin + (tmax - tmin) w(h), with w = the shape
    rescaled to [0, 1] along its last axis (so any curve -- hourly climatology, a model's typical day -- can be passed).
    tmax/tmin broadcast against shape's leading axes. Returns the integral (hdd, cdd) of the reconstructed curve."""
    w = _as(shape)
    lo = w.min(-1, keepdims=True)
    rng = w.max(-1, keepdims=True) - lo
    if (rng <= 0).any():
        raise ValueError("the shape must vary over the day")
    w = (w - lo) / rng
    tmax = _as(tmax)[..., None]
    tmin = _as(tmin)[..., None]
    return integral_dd(tmin + (tmax - tmin) * w, base)


def expected_dd(mu, sigma, base: float = BASE):
    """Expected degree days of a Gaussian temperature N(mu, sigma^2) (Thom 1954):
        E[max(b - T, 0)] = (b - mu) Phi(z) + sigma phi(z),   E[max(T - b, 0)] = (mu - b) Phi(-z) + sigma phi(z),
    z = (b - mu)/sigma; sigma = 0 gives the degree days of mu, and a NaN mu or sigma gives NaN (before 0.4.6 a NaN
    sigma took the sigma = 0 branch). Returns (hdd, cdd)."""
    from scipy.stats import norm

    mu, sigma = np.broadcast_arrays(_as(mu), _as(sigma))
    if (sigma < 0).any():
        raise ValueError("sigma must be non-negative")
    zero = sigma == 0
    s = np.where(zero, 1.0, sigma)
    z = (base - mu) / s
    h = (base - mu) * norm.cdf(z) + s * norm.pdf(z)
    c = (mu - base) * norm.cdf(-z) + s * norm.pdf(z)
    return (np.where(zero, np.maximum(base - mu, 0.0), h), np.where(zero, np.maximum(mu - base, 0.0), c))


def weighted_dd(temps, weights, base: float = BASE, axis: int = -1, min_coverage: float = 1.0):
    """Weighted (e.g. population-weighted) degree days with the kink applied FIRST, per location, then weighted:
        hdd = sum_i w_i max(base - T_i, 0) / sum_i w_i     (and cdd likewise)
    temps : (..., nloc) daily temperatures (or midpoints) along `axis`; weights : (nloc,), any non-negative scale.
    NaN locations drop out with their weight renormalised only while the weight present is >= min_coverage of the
    total (default 1.0: any missing location makes the aggregate NaN). Weighting temperatures first and kinking the
    mean is biased low by Jensen's inequality (module docstring)."""
    t = np.moveaxis(_as(temps), axis, -1)
    w = _as(weights)
    if w.shape != (t.shape[-1],) or (w < 0).any():
        raise ValueError("weights: one non-negative weight per location")
    ok = np.isfinite(t)
    wv = np.where(ok, w, 0.0)
    have = wv.sum(-1)
    tot = w.sum()
    out = []
    for f in (np.maximum(base - t, 0.0), np.maximum(t - base, 0.0)):
        with np.errstate(invalid="ignore", divide="ignore"):
            v = (np.where(ok, f, 0.0) * wv).sum(-1) / have
        out.append(np.where(have >= min_coverage * tot - 1e-12 * tot, v, np.nan))
    return tuple(out)


# --------------------------------------------------------------------------
# Local days
# --------------------------------------------------------------------------
def _zone(tz):
    from zoneinfo import ZoneInfo

    return ZoneInfo(tz) if isinstance(tz, str) else tz


def _utc_seconds(times):
    t = np.asarray(times)
    if np.issubdtype(t.dtype, np.datetime64):
        return t.astype("datetime64[s]").astype(np.int64)
    out = []
    for x in t.ravel():
        if isinstance(x, _dt.datetime):
            naive = x.astimezone(_dt.timezone.utc).replace(tzinfo=None) if x.tzinfo is not None else x
            out.append(int((np.datetime64(naive, "s") - np.datetime64(0, "s")) / np.timedelta64(1, "s")))
        else:
            out.append(int(np.datetime64(x, "s").astype(np.int64)))
    return np.array(out, np.int64)


def day_length_hours(dates, tz) -> np.ndarray:
    """Length in hours of each local calendar day in time zone tz (IANA name or tzinfo): 24, or 23 / 25 across a DST
    change (other values for historical offset changes)."""
    z = _zone(tz)
    out = []
    for d in np.atleast_1d(np.asarray(dates, dtype="datetime64[D]")):
        day = d.astype(_dt.date)
        a = _dt.datetime(day.year, day.month, day.day, tzinfo=z)
        nx = day + _dt.timedelta(days=1)
        b = _dt.datetime(nx.year, nx.month, nx.day, tzinfo=z)
        out.append((b.astimezone(_dt.timezone.utc) - a.astimezone(_dt.timezone.utc)).total_seconds() / 3600.0)
    return np.array(out)


@dataclass
class LocalDays:
    """Local calendar days assembled from UTC samples: dates (datetime64[D]), index (one array of sample indices per
    day), n (samples present), expected (the fewest samples a gap-free day of that length holds at the sampling step,
    floor(hours / step)), hours (the day's length, 23/24/25) and local_hour (per sample, the local wall-clock hour,
    fractional; it repeats or skips an hour on DST days)."""

    dates: np.ndarray
    index: list
    n: np.ndarray
    expected: np.ndarray
    hours: np.ndarray
    local_hour: np.ndarray

    def reduce(self, values, func=np.mean, axis: int = -1):
        """Apply func (e.g. np.max, np.min, np.mean) per local day along `axis` (the sample axis): (..., nday)."""
        v = np.moveaxis(_as(values), axis, -1)
        if not self.index:
            return np.empty((*v.shape[:-1], 0))
        return np.stack([func(v[..., i], axis=-1) for i in self.index], -1)


def local_days(times_utc, tz, step_hours=None, complete: bool = True) -> LocalDays:
    """Group UTC timestamps into local calendar days of time zone tz (IANA name, e.g. "America/Chicago"), DST-safe.

    times_utc  : datetime64 (taken as UTC), naive datetimes (UTC) or aware datetimes
    step_hours : sampling interval; None = the median spacing
    complete   : keep only days with every sample the day really has (n >= floor(hours / step): 23, 24 or 25 for hourly
                 data), so a partial first or last day, or a gap, never yields a spuriously mild or hot day; False
                 keeps every day with any sample.
    Use LocalDays.reduce to take the daily max, min or mean of a series sampled at these times."""
    z = _zone(tz)
    sec = _utc_seconds(times_utc)
    if step_hours is None:
        step_hours = float(np.median(np.diff(np.sort(sec)))) / 3600.0 if sec.size > 1 else 1.0
    # The UTC offset is looked up once per 15-minute block (modern offsets and their changes fall on quarter hours) and the
    # local wall clock is s + offset; a per-hour lookup of the local date and hour misplaced the samples of :30 and
    # :45 zones (St John's, India, Nepal) at sub-hourly steps before 0.4.6.
    offset = {}
    loc = np.empty(sec.size, np.int64)
    for i, s in enumerate(sec):
        q = int(s // 900)
        if q not in offset:
            offset[q] = int(
                _dt.datetime.fromtimestamp(q * 900, _dt.timezone.utc).astimezone(z).utcoffset().total_seconds()
            )
        loc[i] = s + offset[q]
    loc_date = (loc // 86400).astype("datetime64[D]")
    loc_hour = (loc % 86400) / 3600.0
    days, inv = np.unique(loc_date, return_inverse=True)
    hours = day_length_hours(days, z) if days.size else np.zeros(0)
    expected = np.floor(hours / step_hours + 1e-9).astype(int)
    idx = [np.flatnonzero(inv == k) for k in range(days.size)]
    n = np.array([i.size for i in idx], int)
    keep = n >= expected if complete else n > 0
    return LocalDays(days[keep], [i for i, k in zip(idx, keep) if k], n[keep], expected[keep], hours[keep], loc_hour)


def _doy0(dates):
    """0-based day of year (0..365) and leap flag of each date."""
    d = np.asarray(dates, dtype="datetime64[D]")
    y = d.astype("datetime64[Y]")
    doy = (d - y.astype("datetime64[D]")).astype(int)
    yr = y.astype(int) + 1970
    return doy, (yr % 4 == 0) & ((yr % 100 != 0) | (yr % 400 == 0))


def _base(base):
    if base not in (0, 1):
        raise ValueError("base is 0 or 1")
    return base


def doy366(dates, base: int = 0) -> np.ndarray:
    """Day-of-year index 0..365 on a 366-slot calendar: 29 Feb is slot 59 and 1 March is 60 in EVERY year, so a
    climatology lines up across leap and common years (31 Dec is 365 always). Slot 59 holds only the leap years: fill
    it from them or from its neighbours, and smooth cyclically over the 366 slots (harmonics in 2 pi slot / 366;
    fit_harmonics). base=1 gives 1..366 (29 Feb = 60, 1 March = 61); the default is 0-based."""
    doy, leap = _doy0(dates)
    return np.where(~leap & (doy >= 59), doy + 1, doy) + _base(base)


def noleap_doy(dates, base: int = 0) -> np.ndarray:
    """Day-of-year index 0..364 on a 365-day (no-leap) calendar: 29 Feb shares 28 Feb's slot (58) and 1 March is 59 in
    every year (31 Dec is 364). Unlike doy366, which gives 29 Feb a slot of its own, two dates of a leap year map to
    slot 58. base=1 gives 1..365 (28/29 Feb = 59, 1 March = 60); the default is 0-based."""
    doy, leap = _doy0(dates)
    return np.where(leap & (doy >= 59), doy - 1, doy) + _base(base)


def sel_doy(dates, doy, window: int = 0, calendar: str = "366", base: int = 0) -> np.ndarray:
    """Boolean mask of the dates whose day-of-year slot lies within +-window slots of `doy` (one slot or an array of
    slots), cyclically: a window around 2 Jan reaches back into December. calendar "366" (doy366 slots, period 366) or
    "noleap" (noleap_doy slots, period 365); `doy` uses the same base as `base`. On the 366 calendar a common year has
    no slot 59, so a window spanning 29 Feb holds one date fewer in common years."""
    if calendar == "366":
        slots, period = doy366(dates, base), 366
    elif calendar == "noleap":
        slots, period = noleap_doy(dates, base), 365
    else:
        raise ValueError("calendar is '366' or 'noleap'")
    target = np.atleast_1d(np.asarray(doy, int))
    dist = np.abs(slots[..., None] - target) % period
    return (np.minimum(dist, period - dist) <= int(window)).any(-1)


_T0 = "2000-01-01"


def _days(dates, t0):
    """Fractional days since t0 (sub-daily times kept)."""
    d = np.asarray(dates, dtype="datetime64[s]")
    return (d - np.datetime64(t0, "s")).astype(np.int64) / 86400.0


def harmonic_design(dates, nh: int, calendar: str = "366", trend: bool = False, t0=_T0) -> np.ndarray:
    """Design matrix (n, 1 + 2 nh [+ 1]) for a seasonal cycle: a constant, then cos and sin of 2 pi k s / P for
    k = 1..nh, then (trend=True) years since t0.

    calendar "366"    : s = doy366 slot (0-based), P = 366 -- 29 Feb has its own phase, 1 March the same in every year
             "noleap" : s = noleap_doy slot, P = 365 -- 29 Feb repeats 28 Feb's phase
             "365.25" : s = days since t0 (fractional, so sub-daily times keep their phase), P = 365.25 -- a smooth
                        astronomical-style year that drifts against the calendar by a quarter day a year
    The trend column is (days since t0) / 365.25."""
    nh = int(nh)
    if nh < 0:
        raise ValueError("nh must be >= 0")
    if calendar == "366":
        s, period = doy366(dates).astype(float), 366.0
    elif calendar == "noleap":
        s, period = noleap_doy(dates).astype(float), 365.0
    elif calendar == "365.25":
        s, period = _days(dates, t0), 365.25
    else:
        raise ValueError("calendar is '366', 'noleap' or '365.25'")
    s = np.atleast_1d(s)
    cols = [np.ones(s.size)]
    for k in range(1, nh + 1):
        w = 2 * np.pi * k * s / period
        cols += [np.cos(w), np.sin(w)]
    if trend:
        cols.append(np.atleast_1d(_days(dates, t0)) / 365.25)
    return np.column_stack(cols)


@dataclass
class HarmonicFit:
    """coef (1 + 2 nh [+ 1], ...): mean, then (cos, sin) per harmonic, then the trend per year; NaN for a series with
    fewer finite values than coefficients. n (...): the finite values each series was fitted to. evaluate(dates)
    rebuilds the cycle on any dates; amplitude(k) and the other fields describe the fit."""

    coef: np.ndarray
    nh: int
    calendar: str
    trend: bool
    t0: str
    n: np.ndarray

    def evaluate(self, dates, include_trend: bool = True) -> np.ndarray:
        """Fitted values (len(dates), ...) on any dates; include_trend=False leaves the trend out (the seasonal cycle
        about the t0 level)."""
        X = harmonic_design(dates, self.nh, self.calendar, self.trend, self.t0)
        c = self.coef
        if self.trend and not include_trend:
            X, c = X[:, :-1], c[:-1]
        return np.tensordot(X, c, axes=(1, 0))

    def amplitude(self, k: int = 1) -> np.ndarray:
        """Amplitude sqrt(a_k^2 + b_k^2) of harmonic k (1 = annual)."""
        return np.hypot(self.coef[2 * k - 1], self.coef[2 * k])


def fit_harmonics(y, dates, nh: int = 3, calendar: str = "366", trend: bool = False, axis: int = 0, t0=_T0):
    """Least-squares mean + nh harmonics (+ a linear trend) of y along `axis` against the dates (see harmonic_design
    for the calendars), every other axis an independent series. NaN values are skipped per series (series that share
    a missing pattern are solved together); a series with fewer finite values than coefficients gets NaN. Returns a
    HarmonicFit whose evaluate(dates) gives the cycle on any dates, e.g. all 366 slots of a leap year."""
    X = harmonic_design(dates, nh, calendar, trend, t0)
    Y = np.moveaxis(np.asarray(y, float), axis, 0)
    if Y.shape[0] != X.shape[0]:
        raise ValueError("one date per value along `axis`")
    shape = Y.shape[1:]
    Y = Y.reshape(Y.shape[0], -1)
    ok = np.isfinite(Y)
    k = X.shape[1]
    coef = np.full((k, Y.shape[1]), np.nan)
    pats, inv = np.unique(ok.T, axis=0, return_inverse=True)
    for g, rows in enumerate(pats):
        if rows.sum() < k:
            continue
        cols = np.flatnonzero(inv.ravel() == g)
        coef[:, cols] = np.linalg.lstsq(X[rows], Y[np.ix_(rows, cols)], rcond=None)[0]
    return HarmonicFit(coef.reshape((k, *shape)), int(nh), calendar, bool(trend), str(t0), ok.sum(0).reshape(shape))


def fit_month_means(month_means, nh: int = 3, calendar: str = "noleap") -> HarmonicFit:
    """A smooth daily cycle from twelve monthly means (12, ...), January first: the mean and nh harmonics whose average
    over each month's DAYS comes closest to that month's mean (least squares; nh <= 5). A daily normal from a
    monthly archive. Interpolating between the monthly values placed at mid-month instead flattens the cycle, since
    a month's mean is not its mid-month value: the summer peak and the winter trough both come out too weak.
    calendar "noleap" or "366" (see harmonic_design). NaN where any month is missing. The result's evaluate(dates)
    gives the day's normal."""
    nh = int(nh)
    if not 0 <= nh <= 5:
        raise ValueError("nh is 0 to 5: twelve means carry no more")
    if calendar not in ("noleap", "366"):
        raise ValueError("calendar is 'noleap' or '366'")
    y = np.asarray(month_means, float)
    if y.shape[0] != 12:
        raise ValueError("twelve monthly means on the first axis")
    year = 2001 if calendar == "noleap" else 2000
    days = np.arange(f"{year}-01-01", f"{year + 1}-01-01", dtype="datetime64[D]")
    month = days.astype("datetime64[M]").astype(int) % 12
    daily = harmonic_design(days, nh, calendar)
    X = np.stack([daily[month == i].mean(0) for i in range(12)])
    flat = y.reshape(12, -1)
    ok = np.isfinite(flat).all(0)
    coef = np.full((X.shape[1], flat.shape[1]), np.nan)
    coef[:, ok] = np.linalg.lstsq(X, flat[:, ok], rcond=None)[0]
    n = np.isfinite(flat).sum(0).reshape(y.shape[1:])
    return HarmonicFit(coef.reshape((X.shape[1], *y.shape[1:])), nh, calendar, False, _T0, n)


# --------------------------------------------------------------------------
# Balance points
# --------------------------------------------------------------------------
@dataclass
class BalancePoints:
    """heat_base, cool_base (the hinges), intercept (load in the dead band, at zero extra regressors), heat_slope
    (load per degree below heat_base, >0 when heating adds load), cool_slope (per degree above cool_base), middle_slope
    (0 unless linear=True), extra (coefficients of X), sse, r2, n."""

    heat_base: float
    cool_base: float
    intercept: float
    heat_slope: float
    cool_slope: float
    middle_slope: float
    extra: np.ndarray
    sse: float
    r2: float
    n: int

    def predict(self, temp, X=None):
        t = _as(temp)
        y = (
            self.intercept
            + self.heat_slope * np.maximum(self.heat_base - t, 0.0)
            + self.cool_slope * np.maximum(t - self.cool_base, 0.0)
            + self.middle_slope * t
        )
        if X is not None and self.extra.size:
            y = y + np.asarray(X, float) @ self.extra
        return y


def fit_balance_points(
    temp, load, X=None, grid=None, step: float = 1.0, linear: bool = False, min_side: int = 10
) -> BalancePoints:
    """Two-hinge (five-parameter change-point) fit of load against temperature,
        load = b0 + a_h max(Th - T, 0) + a_c max(T - Tc, 0) [+ b1 T] [+ X beta],
    with (Th <= Tc) chosen by least squares over a grid of hinge pairs, every pair solved exactly by OLS.

    temp, load : (n,), non-finite pairs dropped; X : optional (n, k) extra regressors (day-of-week dummies, a trend)
    grid       : candidate hinge temperatures; None = from the 5th to the 95th percentile of temp in `step` units
    linear     : add a slope in the dead band (b1 T)
    min_side   : at least this many points must lie beyond each hinge."""
    t = _as(temp).ravel()
    y = _as(load).ravel()
    Xe = np.zeros((t.size, 0)) if X is None else np.asarray(X, float).reshape(t.size, -1)
    ok = np.isfinite(t) & np.isfinite(y) & np.isfinite(Xe).all(1)
    t, y, Xe = t[ok], y[ok], Xe[ok]
    n = t.size
    if grid is None:
        lo, hi = np.percentile(t, [5, 95])
        grid = np.arange(np.floor(lo / step) * step, np.ceil(hi / step) * step + step / 2, step)
    grid = np.unique(_as(grid))
    B = np.column_stack([np.ones(n)] + ([t] if linear else []) + [Xe])
    kb = B.shape[1]
    Hm = np.maximum(grid[None, :] - t[:, None], 0.0)  # heating hinge column for every candidate
    Cm = np.maximum(t[:, None] - grid[None, :], 0.0)  # cooling hinge column
    i, j = np.nonzero(np.triu(np.ones((grid.size, grid.size), bool), 1 if linear else 0))
    keep = ((Hm > 0).sum(0)[i] >= min_side) & ((Cm > 0).sum(0)[j] >= min_side)
    i, j = i[keep], j[keep]
    if not i.size:
        raise ValueError("no hinge pair leaves min_side points beyond both hinges")
    # every pair solved through its normal equations (batched); the winner is refitted by lstsq below
    BtH, BtC = B.T @ Hm, B.T @ Cm
    M = np.empty((i.size, kb + 2, kb + 2))
    M[:, :kb, :kb] = B.T @ B
    M[:, :kb, kb] = M[:, kb, :kb] = BtH[:, i].T
    M[:, :kb, kb + 1] = M[:, kb + 1, :kb] = BtC[:, j].T
    M[:, kb, kb] = (Hm * Hm).sum(0)[i]
    M[:, kb + 1, kb + 1] = (Cm * Cm).sum(0)[j]
    M[:, kb, kb + 1] = M[:, kb + 1, kb] = (Hm.T @ Cm)[i, j]
    yc = y - y.mean()  # the intercept absorbs it; better conditioned
    v = np.concatenate([np.broadcast_to(B.T @ yc, (i.size, kb)), (Hm.T @ yc)[i, None], (Cm.T @ yc)[j, None]], 1)
    try:
        beta = np.linalg.solve(M, v[..., None])[..., 0]
    except np.linalg.LinAlgError:  # collinear extra regressors
        beta = (np.linalg.pinv(M) @ v[..., None])[..., 0]
    k = int(np.argmin(yc @ yc - np.sum(beta * v, 1)))
    th, tc = grid[i[k]], grid[j[k]]
    A = np.column_stack([B[:, : 1 + linear], Hm[:, i[k]], Cm[:, j[k]], Xe])
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    sse = float(np.sum((y - A @ coef) ** 2))
    sst = float(yc @ yc)
    j = 2 if linear else 1
    return BalancePoints(
        float(th),
        float(tc),
        float(coef[0]),
        float(coef[j]),
        float(coef[j + 1]),
        float(coef[1]) if linear else 0.0,
        coef[j + 2 :].copy(),
        sse,
        float(1 - sse / sst) if sst > 0 else float("nan"),
        int(n),
    )
