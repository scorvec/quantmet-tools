"""Significance tools for geophysical time series and composites: false
discovery rate, regression with AR(1) errors, the variance inflation of a
mean of autocorrelated values and the effective sample size of AR(1)
series, event (cluster) bootstrap composites, block-bootstrap resampling,
the sign test, Welch-Satterthwaite tests, and permutation / bootstrap tests
for correlations and classifiers.

Numerical notes that matter in practice:
- FALSE DISCOVERY RATE, NOT PER-POINT 5 %. A map or section of p-values
  tested point by point at 5 % shades 5 % of a pure-noise field, in
  spatially coherent blobs that look like signal. Benjamini-Hochberg (as
  recommended for field significance by Wilks 2016, BAMS, with
  alpha_FDR = 0.10) controls the expected share of false discoveries and
  stays valid under the positive spatial correlation of geophysical fields.
  NaN p-values (masked points) are excluded from the count, not treated as
  1: a land mask should not make the ocean test stricter.
- AR(1) ERRORS (prais_winsten). Monthly or daily anomalies are persistent
  (lag-1 autocorrelation 0.8-0.95 for stratospheric age of air), so OLS
  standard errors are too small by a factor ~sqrt((1+rho)/(1-rho)). Prais-
  Winsten GLS keeps the first observation (scaled by sqrt(1 - rho^2))
  instead of dropping it as Cochrane-Orcutt does, and `start` marks rows
  that begin a new contiguous segment -- after an excluded volcanic window,
  say -- which are scaled like the first row instead of being differenced
  against a row that is not their predecessor.
- BARTLETT, NOT AR(1), FOR THE NOISE OF A MEAN (acf_inflation). The
  variance of an n-day mean is var/n x (1 + 2 sum_k (1 - k/n) rho_k). An
  AR(1) model fills that sum from rho_1 alone, which fails for oscillating
  series: a daily index with rho_1 = 0.59 but a ~6-day oscillation
  (rho_3 = -0.44, rho_6 = +0.31) has an AR(1) inflation of 3.9 and a
  Bartlett-window inflation (L = 10) of ~1.3 -- the AR(1) model overstates
  the noise of a 30-day mean about threefold. The Bartlett sum uses the
  measured autocorrelations with weights 1 - k/(L+1).
- RESAMPLE EVENTS, NOT DAYS (event_bootstrap). Days of one event (an MJO
  phase passage, an SSW) are not independent; a day bootstrap understates
  the composite's spread by the square root of the event length. Resampling
  whole events with replacement, each carrying all of its days, keeps the
  within-event correlation. The composite is the mean over resampled DAYS
  (events weighted by their length), as the composite itself is.
- FREEDMAN-LANE (partial_corr_test). To test x against y given covariates
  Z, permute the residuals of the REDUCED model (y on Z), add them back to
  its fitted values, and recompute the partial correlation. Permuting the
  residuals of x and correlating them with those of y (Kennedy 1995)
  ignores that the permuted residuals are no longer orthogonal to Z and is
  anti-conservative in small samples with correlated covariates.
- BLOCKS FOR SERIAL CORRELATION (block_bootstrap_indices). A bootstrap of
  single days from a persistent series understates the spread of a mean;
  resampling blocks of consecutive rows (moving blocks, Kuensch 1989, or
  circular blocks, Politis & Romano 1992) keeps the correlation within a
  block. The block should span the decorrelation time.
- EFFECTIVE SAMPLE SIZE DEPENDS ON THE STATISTIC (ar1_neff). For AR(1)
  series a correlation of two series behaves as if it had n (1 - r_x r_y) /
  (1 + r_x r_y) independent values (Bretherton et al. 1999, eq. 31), a
  variance n (1 - r^2) / (1 + r^2) (eq. 30), but a MEAN only n (1 - r) /
  (1 + r): at r = 0.7 that is 0.18 n against 0.34 n, so the correlation
  form overstates the significance of a mean almost twofold. The lag-1
  autocorrelations are clipped (default 0 to 0.9): a negative sample r_1
  would inflate n_eff above n, and r_1 near 1 makes it collapse on
  sampling noise.
- ONE AUTOCORRELATION FOR A WHOLE MAP (field_mean_test). A lag-1 value
  estimated from 30 maps at one grid point is mostly noise, and points
  that draw a low one pass the test by luck. Pooling it over the points
  and undoing Kendall's small-sample bias, E[r] = rho - (1 + 3 rho) / n,
  gives one stable inflation for the map; the false discovery rate then
  handles the number of points.
- THE SIGN TEST NEEDS A ZERO RULE. Ensemble members that agree exactly
  with the reference (precipitation zeros) are neither for nor against;
  sign_test drops them by default, or splits them evenly ("half"), or
  counts them against ("negative", conservative for a one-sided reading).

Consolidated from the significance code of the stratosphere, MJO and
age-of-air products on https://scorvec.com/stratosphere.html and
https://scorvec.com/mjo.html.

Requires: numpy, scipy (distributions, ranks).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

__all__ = [
    "fdr_adjust",
    "benjamini_hochberg",
    "bh_cut",
    "prais_winsten",
    "PraisWinsten",
    "segment_starts",
    "acf_inflation",
    "label_events",
    "event_bootstrap",
    "block_bootstrap_indices",
    "ar1_neff",
    "ttest_neff",
    "field_mean_test",
    "FieldMeanTest",
    "sign_test",
    "SignTest",
    "sign_test_k",
    "welch_satterthwaite",
    "pearson",
    "residualize",
    "partial_corr_test",
    "compare_r",
    "auc",
]


# --------------------------------------------------------------------------
# False discovery rate
# --------------------------------------------------------------------------
def fdr_adjust(p) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values), any shape; NaN stays
    NaN and is excluded from the count. Same as
    scipy.stats.false_discovery_control(p, method="bh") on the finite p."""
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    q = p[ok]
    n = q.size
    if n == 0:
        return out
    o = np.argsort(q)
    adj = q[o] * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    res = np.empty(n)
    res[o] = np.clip(adj, 0, 1)
    out[ok] = res
    return out


def bh_cut(p, alpha: float = 0.10) -> float:
    """Benjamini-Hochberg threshold: the largest finite p_(i) with
    p_(i) <= alpha i / n (n = the number of finite p; NaN excluded), NaN when
    none passes. benjamini_hochberg(p, alpha) is exactly `p <= bh_cut(p,
    alpha)` (a NaN cut makes every comparison False); the cut is the value
    to draw as a contour or print with a map."""
    p = np.asarray(p, float)
    s = np.sort(p[np.isfinite(p)])
    n = s.size
    if n == 0:
        return float("nan")
    below = s <= alpha * np.arange(1, n + 1) / n
    return float(s[np.flatnonzero(below).max()]) if below.any() else float("nan")


def benjamini_hochberg(p, alpha: float = 0.10) -> np.ndarray:
    """Boolean mask (p's shape) of discoveries at false discovery rate alpha:
    every finite p at or below the largest p_(i) with p_(i) <= alpha i / n
    (that p_(i) is bh_cut)."""
    p = np.asarray(p, float)
    cut = bh_cut(p, alpha)
    if np.isnan(cut):
        return np.zeros(p.shape, bool)
    return np.isfinite(p) & (p <= cut)


# --------------------------------------------------------------------------
# Regression with AR(1) errors
# --------------------------------------------------------------------------
@dataclass
class PraisWinsten:
    """beta (k, m), se (k, m), rho (m,), dof; m = number of series."""

    beta: np.ndarray
    se: np.ndarray
    rho: np.ndarray
    dof: int


def segment_starts(keep) -> np.ndarray:
    """For the retained rows of a boolean mask over a regular time axis:
    True where the previous time step was not retained (a new segment)."""
    idx = np.flatnonzero(np.asarray(keep, bool))
    return np.r_[True, np.diff(idx) > 1] if idx.size else np.zeros(0, bool)


def prais_winsten(y, X, start=None, iters: int = 2, rho_max: float = 0.97) -> PraisWinsten:
    """GLS with AR(1) errors (Prais-Winsten), iterated `iters` times.

    y     : (n,) or (n, m) -- m series sharing one design
    X     : (n, k) design matrix (include the intercept column yourself)
    start : (n,) bool, rows that begin a contiguous segment (row 0 always
            does); they are scaled by sqrt(1 - rho^2) like the first row
            instead of being quasi-differenced. See segment_starts.
    rho is estimated from residual pairs within segments only and clipped to
    +-rho_max. se is the GLS standard error with dof = n - k."""
    y = np.asarray(y, float)
    one = y.ndim == 1
    Y = y[:, None] if one else y
    X = np.asarray(X, float)
    n, k = X.shape
    st = np.zeros(n, bool) if start is None else np.asarray(start, bool).copy()
    st[0] = True
    pair = ~st[1:]
    nx = np.flatnonzero(~st)
    beta = np.linalg.lstsq(X, Y, rcond=None)[0]
    rho = np.zeros(Y.shape[1])
    se = np.zeros_like(beta)
    for _ in range(max(1, iters)):
        r = Y - X @ beta
        num = (r[1:][pair] * r[:-1][pair]).sum(0)
        den = (r[:-1][pair] ** 2).sum(0)
        rho = np.clip(np.divide(num, den, out=np.zeros_like(num), where=den > 0), -rho_max, rho_max)
        beta = np.empty((k, Y.shape[1]))
        se = np.empty((k, Y.shape[1]))
        for j in range(Y.shape[1]):
            c = np.sqrt(1 - rho[j] ** 2)
            ys = np.empty(n)
            Xs = np.empty_like(X)
            ys[st] = c * Y[st, j]
            Xs[st] = c * X[st]
            ys[nx] = Y[nx, j] - rho[j] * Y[nx - 1, j]
            Xs[nx] = X[nx] - rho[j] * X[nx - 1]
            b = np.linalg.lstsq(Xs, ys, rcond=None)[0]
            e = ys - Xs @ b
            s2 = (e @ e) / (n - k)
            beta[:, j] = b
            se[:, j] = np.sqrt(np.diag(s2 * np.linalg.inv(Xs.T @ Xs)))
    if one:
        return PraisWinsten(beta[:, 0], se[:, 0], rho[:1], n - k)
    return PraisWinsten(beta, se, rho, n - k)


# --------------------------------------------------------------------------
# Autocorrelation
# --------------------------------------------------------------------------
def acf_inflation(res, times=None, lags: int = 10, clip=(1.0, None)) -> np.ndarray:
    """Variance inflation of a mean of autocorrelated values,
    1 + 2 sum_{k=1..L} (1 - k/(L+1)) rho_k (Bartlett window, L = lags),
    per series along axis 0 of `res`.

    times : optional datetime64-like array (one per row); the rows are then
            placed on a daily grid with NaN gaps, so the lags are in days
            even when some days are missing. None: rows are consecutive.
            Two rows on the same day raise ValueError (before 0.4.6 the
            later one silently replaced the earlier).
    clip  : (lo, hi) bounds on the result (None = open).
    A series with no finite value gives NaN (1 before 0.4.6)."""
    R = np.asarray(res, float)
    if times is not None:
        d = np.asarray(times, dtype="datetime64[D]")
        if np.unique(d).size != d.size:
            raise ValueError("duplicate days in times")
        k = (d - d.min()).astype(int)
        full = np.full((k.max() + 1, *R.shape[1:]), np.nan)
        full[k] = R
        R = full
    empty = ~np.isfinite(R).any(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN series: NaN below
        R = R - np.nanmean(R, 0)
        v = np.nanmean(R * R, 0)
        infl = np.ones(R.shape[1:])
        for k in range(1, lags + 1):
            rk = np.nanmean(R[k:] * R[:-k], 0) / v
            infl = infl + 2 * (1 - k / (lags + 1)) * np.nan_to_num(rk)
    lo, hi = clip
    infl = np.clip(infl, lo, hi) if (lo is not None or hi is not None) else infl
    return np.where(empty, np.nan, infl)


# --------------------------------------------------------------------------
# Composites
# --------------------------------------------------------------------------
def label_events(key, active) -> np.ndarray:
    """Event id per time step: a run of consecutive active steps with the
    same key (e.g. the MJO phase) is one event; -1 where inactive."""
    key = np.asarray(key)
    active = np.asarray(active, bool)
    ev = np.full(key.shape[0], -1)
    k = -1
    for i in range(key.shape[0]):
        if active[i]:
            if i == 0 or not active[i - 1] or key[i] != key[i - 1]:
                k += 1
            ev[i] = k
    return ev


def event_bootstrap(X, events, nboot: int = 1000, rng=None, return_samples: bool = False):
    """Composite mean of X (ndays, ...) over its rows and its standard error
    from an EVENT bootstrap: events (one id per row) are resampled with
    replacement and carry all their rows. NaN in X is skipped per cell.
    Rows with a negative id (-1, inactive in label_events) belong to no
    event and are dropped from the mean and the resampling (before 0.4.6
    they were resampled together as one more event).

    Returns (mean, se), plus the (nboot, ...) bootstrap means if
    return_samples. se is NaN with fewer than two events."""
    X = np.asarray(X, float)
    ev = np.asarray(events)
    if ev.shape[0] != X.shape[0]:
        raise ValueError("one event id per row of X")
    if np.issubdtype(ev.dtype, np.number):
        inside = ev >= 0
        X, ev = X[inside], ev[inside]
    rng = np.random.default_rng(rng)
    flat = X.reshape(X.shape[0], -1)
    ok = np.isfinite(flat)
    with np.errstate(invalid="ignore"):
        mean = np.where(ok.any(0), np.nansum(flat, 0) / ok.sum(0), np.nan)
    ue, inv = np.unique(ev, return_inverse=True)
    ne = ue.size
    shape = X.shape[1:]
    if ne < 2:
        nan = np.full(shape, np.nan)
        return (mean.reshape(shape), nan) + ((np.full((0, *shape), np.nan),) if return_samples else ())
    S = np.zeros((ne, flat.shape[1]))
    C = np.zeros((ne, flat.shape[1]))
    np.add.at(S, inv, np.where(ok, flat, 0.0))
    np.add.at(C, inv, ok.astype(float))
    R = rng.integers(0, ne, size=(nboot, ne))
    W = np.zeros((nboot, ne))
    np.add.at(W, (np.repeat(np.arange(nboot), ne), R.ravel()), 1.0)
    den = W @ C
    with np.errstate(invalid="ignore", divide="ignore"):
        bm = (W @ S) / np.where(den > 0, den, np.nan)
    se = np.nanstd(bm, axis=0)
    out = (mean.reshape(shape), se.reshape(shape))
    return out + ((bm.reshape((nboot, *shape)),) if return_samples else ())


def block_bootstrap_indices(n: int, block: int, nboot: int, rng=None, circular: bool = True) -> np.ndarray:
    """Row indices for a block bootstrap of a series of length n: (nboot, n) ints, each row ceil(n / block) blocks
    of `block` consecutive indices with uniformly drawn starts, concatenated and cut to n.

    circular : True (Politis & Romano 1992) wraps blocks past the end around to the start, so every row is drawn
               equally often; False (moving blocks, Kuensch 1989) draws starts from 0..n - block only, which
               under-samples the first and last block - 1 rows.
    block is clipped to 1..n (a block longer than the series is the series itself: with circular=False every
    resample is then the original order; with circular=True a rotation of it). Apply the SAME indices to every
    series that must stay paired (a forecast and its reference)."""
    n = int(n)
    if n < 1:
        raise ValueError("n must be at least 1")
    block = int(min(max(int(block), 1), n))
    rng = np.random.default_rng(rng)
    nb = -(-n // block)
    hi = n if circular else n - block + 1
    starts = rng.integers(0, hi, size=(int(nboot), nb))
    idx = (starts[..., None] + np.arange(block)).reshape(int(nboot), nb * block)[:, :n]
    return idx % n if circular else idx


# --------------------------------------------------------------------------
# Effective sample size, t-tests, the sign test
# --------------------------------------------------------------------------
def _lag1(x):
    """Lag-1 autocorrelation about the mean of the finite values: the mean product over the pairs of consecutive
    finite values divided by the mean square (as acf_inflation), so gaps do not bias it toward zero."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    pair = ok[1:] & ok[:-1]
    if ok.sum() < 3 or not pair.any():
        return float("nan")
    a = x - x[ok].mean()
    den = np.mean(a[ok] ** 2)
    return float(np.mean(a[1:][pair] * a[:-1][pair]) / den) if den > 0 else float("nan")


def ar1_neff(x, y=None, clip=(0.0, 0.9), kind: str = "bretherton") -> float:
    """Effective sample size of AR(1) series, r_x and r_y their lag-1 autocorrelations.

    kind "bretherton" (default; Bretherton et al. 1999): n (1 - r_x r_y) / (1 + r_x r_y), their eq. 31, for a
         covariance or correlation of x with y; with y None, r_y = r_x, which is their eq. 30, n (1 - r^2) / (1 + r^2),
         for the variance of x.
    kind "mean": n (1 - r) / (1 + r) for the MEAN of x (y must be None): the AR(1) limit of the variance inflation of
         a mean (acf_inflation), much smaller than eq. 30 for persistent data (r = 0.7: 0.18 n against 0.34 n).
    n counts the rows where every series given is finite; a NaN row also breaks the lag-1 pairs around it. clip
    bounds each r (None = open): the default (0, 0.9) never lets n_eff exceed n and keeps a near-unit r from
    collapsing it on sampling noise. NaN when fewer than 3 rows remain."""
    if kind not in ("bretherton", "mean"):
        raise ValueError("kind is 'bretherton' or 'mean'")
    if kind == "mean" and y is not None:
        raise ValueError("kind='mean' takes one series")
    x = np.asarray(x, float).ravel()
    if y is None:
        ok = np.isfinite(x)
        rx = ry = _lag1(x)
    else:
        y = np.asarray(y, float).ravel()
        if y.shape != x.shape:
            raise ValueError("x and y must have the same length")
        ok = np.isfinite(x) & np.isfinite(y)
        rx, ry = _lag1(np.where(ok, x, np.nan)), _lag1(np.where(ok, y, np.nan))
    if not np.isfinite(rx * ry):
        return float("nan")
    lo, hi = clip if clip is not None else (None, None)
    if lo is not None or hi is not None:
        rx, ry = (float(np.clip(r, lo, hi)) for r in (rx, ry))
    rr = rx if kind == "mean" else rx * ry
    return float(ok.sum() * (1 - rr) / (1 + rr))


def ttest_neff(x, y=None, mu: float = 0.0, df="neff-1", clip=(0.0, 0.9)) -> dict:
    """t-test of a mean with the effective sample size of AR(1) data in place of n.

    x only : H0 mean(x) = mu; t = (mean - mu) / (s / sqrt(n_eff)), n_eff = ar1_neff(x, clip=clip, kind="mean"),
             s the sample standard deviation of the finite values.
    x, y   : two independent series, H0 mean(x) - mean(y) = mu, each with its own n_eff, combined by
             welch_satterthwaite (its df from the n_eff).
    df     : "neff-1" (default) the t distribution on n_eff - 1 degrees of freedom (Welch-Satterthwaite on n_eff for
             two series); "n-1" keeps the nominal n - 1 (n_i - 1) and uses n_eff only in the standard error, which is
             anti-conservative for persistent data; or a number.
    Returns {"t", "df", "p" (two-sided), "diff" (the tested mean or difference before mu), "neff" (one value, or a
    pair)}; p is NaN when the degrees of freedom are not positive and finite."""
    from scipy import stats

    def one(a):
        a = np.asarray(a, float).ravel()
        a = a[np.isfinite(a)]
        ne = ar1_neff(a, clip=clip, kind="mean")
        return a.mean() if a.size else np.nan, a.var(ddof=1) if a.size > 1 else np.nan, ne, a.size

    if isinstance(df, str) and df not in ("neff-1", "n-1"):
        raise ValueError("df is 'neff-1', 'n-1' or a number")
    mx, vx, nex, nx = one(x)
    if y is None:
        d = mx - mu
        se = np.sqrt(vx / nex) if nex > 0 else np.nan
        with np.errstate(invalid="ignore", divide="ignore"):
            t = d / se
        dof = nex - 1 if df == "neff-1" else nx - 1 if df == "n-1" else float(df)
        ok = np.isfinite(dof) and dof > 0 and np.isfinite(t)
        p = float(2 * stats.t.sf(abs(t), dof)) if ok else float("nan")
        return {"t": float(t), "df": float(dof), "p": p, "diff": float(mx), "neff": float(nex)}
    my, vy, ney, ny = one(y)
    if df == "neff-1":
        t, dof, p = welch_satterthwaite(mx - my - mu, (vx, vy), (nex, ney))
    else:
        t, _, _ = welch_satterthwaite(mx - my - mu, (vx, vy), (nex, ney))
        if df == "n-1":
            _, dof, _ = welch_satterthwaite(mx - my - mu, (vx, vy), (nx, ny))
        else:
            dof = float(df)
        ok = np.isfinite(dof) and dof > 0 and np.isfinite(t)
        p = float(2 * stats.t.sf(abs(t), dof)) if ok else float("nan")
    return {"t": float(t), "df": float(dof), "p": float(p), "diff": float(mx - my), "neff": (float(nex), float(ney))}


def welch_satterthwaite(diff, var_terms, n_terms):
    """Welch t-test of a difference built from independent terms with their own variances and sample sizes:
        se^2 = sum_i v_i / n_i,   t = diff / se,
        df = (sum_i v_i / n_i)^2 / sum_i (v_i / n_i)^2 / (n_i - 1)      (Welch 1947, Satterthwaite 1946)
    diff, each v_i and n_i broadcast (arrays give elementwise tests); n_i may be effective sample sizes. Returns
    (t, df, p), p two-sided from Student-t(df). Where df is not finite and positive (every v_i = 0, an n_i <= 1)
    df and p are NaN: the test is undefined there, not "not significant" (p = 1)."""
    from scipy import stats

    v = [np.asarray(a, float) for a in var_terms]
    n = [np.asarray(a, float) for a in n_terms]
    if len(v) != len(n) or not v:
        raise ValueError("one sample size per variance term")
    with np.errstate(invalid="ignore", divide="ignore"):
        w = [vi / ni for vi, ni in zip(v, n)]
        se2 = sum(w)
        t = np.asarray(diff, float) / np.sqrt(se2)
        df = se2**2 / sum(wi**2 / (ni - 1) for wi, ni in zip(w, n))
        bad = ~(np.isfinite(df) & (df > 0)) | np.isnan(t)
        df = np.where(bad, np.nan, df)
        p = np.where(bad, np.nan, 2 * stats.t.sf(np.abs(t), np.where(bad, 1.0, df)))
    if np.ndim(t) == 0 and np.ndim(df) == 0:
        return float(t), float(df), float(p)
    return t, df, p


@dataclass
class FieldMeanTest:
    """field_mean_test's result. mean and p (two-sided) per point, NaN where fewer than min_n values; n the values per
    point; rho the pooled lag-1 autocorrelation used. significant(alpha) masks the points that pass at the
    false discovery rate alpha."""

    mean: np.ndarray
    p: np.ndarray
    n: np.ndarray
    rho: float

    def significant(self, alpha: float = 0.05) -> np.ndarray:
        """True where the mean differs from zero at the false discovery rate alpha (benjamini_hochberg)."""
        return benjamini_hochberg(self.p, alpha)


def field_mean_test(
    x, axis: int = 0, min_n: int = 10, rho: float | None = None, rho_max: float = 0.9, df: str = "neff-1"
) -> FieldMeanTest:
    """Is the time mean different from zero, at each point of a map? A t-test of every series of x along `axis` (in
    time order, evenly spaced; NaN = missing), for forecast errors, differences of two forecasts, or anomalies.

    The variance of each mean is inflated by (1 + rho) / (1 - rho), rho one lag-1 autocorrelation for the whole field:
    the mean of the points' estimates with Kendall's small-sample correction, within 0..rho_max; or give rho (0 for
    independent values).
    df : degrees of freedom of the t distribution, "neff-1" (default) or "n-1". On independent points of AR(1) noise
         with rho = 0.6 and n = 20, "n-1" finds a false point somewhere on 45 % of maps at a false discovery rate of
         5 % (0.8 points of 3000 on average; 23 % at n = 40), "neff-1" on none; without autocorrelation both keep to
         5 %. "n-1" is the more powerful on short records, where n_eff - 1 can fall to one or two.
    A point with fewer than min_n values, or with no variance, has p NaN and is left out of the false discovery rate.
    Points whose persistence differs strongly (land and ocean) are better tested in separate calls."""
    from scipy.stats import t as student

    if df not in ("neff-1", "n-1"):
        raise ValueError("df is 'neff-1' or 'n-1'")
    y = np.moveaxis(np.asarray(x, float), axis, -1)
    shape, y = y.shape[:-1], y.reshape(-1, y.shape[-1])
    ok = np.isfinite(y)
    n = ok.sum(-1)
    use = n >= max(int(min_n), 2)
    mean, p = np.full(n.size, np.nan), np.full(n.size, np.nan)
    if not use.any():
        return FieldMeanTest(mean.reshape(shape), p.reshape(shape), n.reshape(shape), float("nan"))
    ok, k = ok[use], n[use]
    mean[use] = m = np.where(ok, y[use], 0.0).sum(-1) / k
    d = np.where(ok, y[use] - m[:, None], 0.0)
    ss = (d**2).sum(-1)
    live = ss > 0
    if rho is None:
        size = float(k.mean())
        rho = 0.0
        if live.any() and size > 3:
            r = (d[live, 1:] * d[live, :-1]).sum(-1) / ss[live]  # d is 0 at a gap: only pairs of consecutive values
            rho = float(np.clip((r.mean() + 1 / size) / (1 - 3 / size), 0.0, rho_max))
    k_eff = np.maximum(k * (1 - rho) / (1 + rho), 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        stat = np.abs(m) / np.sqrt(ss / (k - 1) / k_eff)
    dof = np.maximum((k if df == "n-1" else k_eff) - 1, 1.0)
    p[np.flatnonzero(use)[live]] = 2 * student.sf(stat[live], dof[live])
    return FieldMeanTest(mean.reshape(shape), p.reshape(shape), n.reshape(shape), float(rho))


@dataclass
class SignTest:
    """p (two-sided binomial p-value), k (the positive count, after the zero rule), n (the count tested)."""

    p: np.ndarray
    k: np.ndarray
    n: np.ndarray


def _binom_two_sided(k, n):
    from scipy.stats import binom

    k = np.asarray(k, float)
    n = np.asarray(n, float)
    with np.errstate(invalid="ignore"):
        p = 2 * np.minimum(binom.cdf(k, n, 0.5), binom.sf(k - 1, n, 0.5))
    return np.where(n > 0, np.minimum(p, 1.0), np.nan)


def sign_test(x, axis: int = 0, zeros: str = "drop") -> SignTest:
    """Two-sided sign test of a zero median along `axis` (e.g. members' anomalies, or paired differences): the
    number of positive values against Binomial(n, 1/2). NaN values are left out.

    zeros : "drop" (default) leaves exact zeros out of n; "half" splits them evenly between the two signs (an odd one
            out is dropped, keeping k an integer); "negative" counts them as negative, never helping the positive
            side.
    Returns SignTest(p, k, n) with the other axes' shape; p = min(1, 2 min(P(K <= k), P(K >= k))), NaN where n = 0.
    sign_test_k gives the agreement count a given n needs."""
    if zeros not in ("drop", "half", "negative"):
        raise ValueError("zeros is 'drop', 'half' or 'negative'")
    a = np.moveaxis(np.asarray(x, float), axis, -1)
    fin = np.isfinite(a)
    pos = ((a > 0) & fin).sum(-1)
    neg = ((a < 0) & fin).sum(-1)
    zer = ((a == 0) & fin).sum(-1)
    if zeros == "drop":
        k, n = pos, pos + neg
    elif zeros == "half":
        k, n = pos + zer // 2, pos + neg + 2 * (zer // 2)
    else:
        k, n = pos, pos + neg + zer
    return SignTest(_binom_two_sided(k, n), k, n)


def sign_test_k(n, alpha: float = 0.05):
    """The smallest count k (> n/2) of one sign out of n that the two-sided sign test calls significant at alpha:
    2 P(K >= k) <= alpha for K ~ Binomial(n, 1/2). n + 1 (unreachable) when even unanimity is not enough (two-sided
    alpha = 0.05 needs n >= 6). Accepts an int or an array of n."""
    from scipy.stats import binom

    n = np.asarray(n, int)
    out = np.empty(n.shape, int)
    for i, m in np.ndenumerate(n):
        ks = np.arange(m // 2 + 1, m + 1)
        okk = 2 * binom.sf(ks - 1, m, 0.5) <= alpha
        out[i] = ks[np.argmax(okk)] if okk.any() else m + 1
    return int(out) if out.ndim == 0 else out


# --------------------------------------------------------------------------
# Correlation tests
# --------------------------------------------------------------------------
def pearson(x, y) -> float:
    x = np.asarray(x, float) - np.mean(x)
    y = np.asarray(y, float) - np.mean(y)
    return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))


def _design(covs, n):
    cols = [np.ones(n)] + [np.asarray(c, float) for c in (covs or [])]
    return np.column_stack(cols)


def residualize(y, covs):
    """Residual of y after OLS on an intercept and the covariates."""
    y = np.asarray(y, float)
    Z = _design(covs, y.size)
    return y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]


def partial_corr_test(x, y, covs=(), nperm: int = 9999, nboot: int = 9999, rng=None) -> dict:
    """Partial correlation of x with y given covariates, with

    p_perm : two-sided Freedman-Lane permutation p (reduced-model
             residuals of y permuted, added back to its fitted values)
    ci     : 95 % bootstrap interval (rows resampled, covariates refit)
    p_F    : nested-OLS F-test p for adding x to the covariates
    dR2    : the R^2 that x adds.
    """
    from scipy import stats

    rng = np.random.default_rng(rng)
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = x.size
    covs = [np.asarray(c, float) for c in covs]
    Z = _design(covs, n)
    Hz = Z @ np.linalg.pinv(Z)  # hat matrix of the reduced model
    rx = x - Hz @ x
    yfit = Hz @ y
    ry = y - yfit
    r = pearson(rx, ry)
    count = 0
    for _ in range(nperm):
        ys = yfit + rng.permutation(ry)
        rs = pearson(rx, ys - Hz @ ys)
        count += abs(rs) >= abs(r) - 1e-12
    p_perm = (count + 1) / (nperm + 1)
    bs = []
    for _ in range(nboot):
        i = rng.integers(0, n, n)
        a = residualize(x[i], [c[i] for c in covs])
        b = residualize(y[i], [c[i] for c in covs])
        if a.std() > 0 and b.std() > 0:
            bs.append(pearson(a, b))
    k = len(covs)
    rss0 = (ry**2).sum()
    rss1 = (residualize(y, [*covs, x]) ** 2).sum()
    F = (rss0 - rss1) / (rss1 / (n - k - 2))
    return {
        "r": r,
        "p_perm": float(p_perm),
        "ci": (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))),
        "p_F": float(stats.f.sf(F, 1, n - k - 2)),
        "dR2": float((rss0 - rss1) / ((y - y.mean()) ** 2).sum()),
        "n": n,
    }


def compare_r(x1, x2, y, nboot: int = 9999, rng=None) -> dict:
    """Is x1 a better linear predictor of y than x2? d = |r(x1, y)| -
    |r(x2, y)| with a paired bootstrap (the same resampled rows for both, so
    their correlation is respected): 95 % interval and p = share of
    resamples with d <= 0 (one-sided, x1 not better)."""
    rng = np.random.default_rng(rng)
    x1, x2, y = (np.asarray(a, float) for a in (x1, x2, y))
    d0 = abs(pearson(x1, y)) - abs(pearson(x2, y))
    n = y.size
    ds = np.empty(nboot)
    for b in range(nboot):
        i = rng.integers(0, n, n)
        ds[b] = abs(pearson(x1[i], y[i])) - abs(pearson(x2[i], y[i]))
    ds = ds[np.isfinite(ds)]
    return {
        "diff_abs_r": float(d0),
        "ci": (float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))),
        "p_not_better": float(np.mean(ds <= 0)),
    }


def auc(score, label) -> float:
    """Area under the ROC curve of `score` for binary `label` (1 = event):
    the Mann-Whitney probability that an event outscores a non-event, ties
    counted half (average ranks). NaN when only one class is present."""
    from scipy.stats import rankdata

    score = np.asarray(score, float)
    label = np.asarray(label).astype(bool)
    n1 = label.sum()
    n0 = label.size - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
