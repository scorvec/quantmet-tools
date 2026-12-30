"""Area means on latitude-longitude grids: boxes (with longitude wrap across the prime meridian or the date line),
polar caps, and the latitude weights behind them.

Fields are (..., lat, lon), latitude in either order, longitude in degrees east on any convention (0..360 or
-180..180) with uniform spacing (every longitude carries the same weight).

Numerical notes that matter in practice:
- COS(LAT) OR CELL AREA. cos(phi) is the midpoint rule for the area of a grid cell; the exact area of a cell between
  latitudes phi_s and phi_n is proportional to sin(phi_n) - sin(phi_s). They agree to O(dphi^2) except at a pole
  row, where cos(90) = 0 drops a cell whose real area is the polar cap of half a grid step (on a 2.5 deg grid with
  pole rows, 0.16 % of the 60-90N cap's area; more on coarser grids and for smaller caps). weights="cell" uses the exact
  form from latitude edges the caller passes, or from the midpoints of a regular grid (outer edges half a step out,
  clipped at +-90).
- A BOX ACROSS THE PRIME MERIDIAN (340..20E) or the date line (170E..170W = 170..190 or 170..-170) is one box: a
  west bound greater than the east bound wraps. Longitudes are compared modulo 360, so the grid's own convention
  does not matter.
- MISSING VALUES. With skipna (default) NaN cells drop out and the remaining weights are renormalised; a box with no
  finite value is NaN. skipna=False makes any NaN in the box give NaN.

Requires: numpy only.
"""

from __future__ import annotations

import numpy as np

__all__ = ["lat_weights", "regular_lat_edges", "box_mean", "cap_mean"]


def regular_lat_edges(lat) -> np.ndarray:
    """Cell edges (nlat + 1,) of a regular latitude grid, in the grid's order: midpoints between rows, the outer
    edges half a step beyond the first and last rows, clipped to +-90. Raises ValueError for an irregular grid."""
    lat = np.asarray(lat, float)
    if lat.size < 2:
        raise ValueError("need at least two latitudes")
    d = np.diff(lat)
    if not np.allclose(d, d[0], rtol=1e-6, atol=1e-9):
        raise ValueError("latitudes are not regularly spaced: pass lat_edges")
    e = np.concatenate([[lat[0] - d[0] / 2], 0.5 * (lat[1:] + lat[:-1]), [lat[-1] + d[0] / 2]])
    return np.clip(e, -90.0, 90.0)


def _row_bounds(lat, lat_edges):
    """(south, north) edge of each row from (nlat + 1,) edges or (nlat, 2) bounds."""
    e = np.asarray(lat_edges, float)
    n = np.asarray(lat).size
    if e.shape == (n + 1,):
        a, b = e[:-1], e[1:]
    elif e.shape == (n, 2):
        a, b = e[:, 0], e[:, 1]
    else:
        raise ValueError(f"lat_edges must be ({n + 1},) edges or ({n}, 2) bounds")
    return np.minimum(a, b), np.maximum(a, b)


def lat_weights(lat, weights: str = "cos", lat_edges=None) -> np.ndarray:
    """Relative area weight of each latitude row, (nlat,): "cos" = cos(phi) (the default; lat_edges ignored), "cell" =
    sin(phi_n) - sin(phi_s) from lat_edges ((nlat + 1,) edges or (nlat, 2) bounds, degrees) or, without them, from the
    edges of a regular grid (regular_lat_edges)."""
    lat = np.asarray(lat, float)
    if weights == "cos":
        return np.clip(np.cos(np.deg2rad(lat)), 0.0, None)
    if weights != "cell":
        raise ValueError("weights is 'cos' or 'cell'")
    s, n = _row_bounds(lat, regular_lat_edges(lat) if lat_edges is None else lat_edges)
    return np.sin(np.deg2rad(n)) - np.sin(np.deg2rad(s))


def _lon_mask(lon, lon_bounds, closed):
    lon = np.asarray(lon, float)
    if lon_bounds is None:
        return np.ones(lon.size, bool)
    w, e = (float(x) for x in lon_bounds)
    span = e - w if e >= w else e - w + 360.0
    if span >= 360.0:
        return np.ones(lon.size, bool)
    span = span % 360.0
    d = (lon - w) % 360.0
    if closed == "both":
        return (d <= span + 1e-9) | (d >= 360.0 - 1e-9)
    if closed == "east-open":
        return (d < span - 1e-9) | (d >= 360.0 - 1e-9)
    raise ValueError("closed is 'both' or 'east-open'")


def box_mean(
    field,
    lat,
    lon,
    lat_bounds,
    lon_bounds=None,
    skipna: bool = True,
    closed: str = "both",
    weights: str = "cos",
    lat_edges=None,
):
    """Area-weighted mean of field (..., lat, lon) over a latitude-longitude box.

    lat_bounds : (lo, hi) degrees, both ends included, in any order
    lon_bounds : (west, east) degrees east; west > east wraps through 0 (340, 20) or the date line (170, -170);
                 None = every longitude
    closed     : "both" includes grid longitudes on either bound; "east-open" leaves out the east bound, so that boxes
                 sharing a bound (0..90, 90..180) never count a meridian twice
    skipna     : NaN cells drop out with the weights renormalised (an all-NaN box is NaN); False: any NaN gives NaN
    weights    : "cos" or "cell" (lat_weights; lat_edges for an irregular grid)
    Returns the mean with the field's leading shape. Whole cells count: a cell centred inside the box counts in full,
    one centred outside not at all."""
    f = np.asarray(field, float)
    lat = np.asarray(lat, float)
    if f.shape[-2:] != (lat.size, np.asarray(lon).size):
        raise ValueError("field must be (..., lat, lon) on the grid given")
    lo, hi = min(lat_bounds), max(lat_bounds)
    rows = (lat >= lo - 1e-9) & (lat <= hi + 1e-9)
    cols = _lon_mask(lon, lon_bounds, closed)
    if not rows.any() or not cols.any():
        raise ValueError("no grid point in the box")
    sub = f[..., rows, :][..., cols]
    w = np.broadcast_to(lat_weights(lat, weights, lat_edges)[rows][:, None], sub.shape[-2:])
    if not skipna:
        return ((sub * w).sum((-2, -1)) / w.sum())[()]
    ok = np.isfinite(sub)
    wv = np.where(ok, w, 0.0)
    den = wv.sum((-2, -1))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (np.where(ok, sub, 0.0) * wv).sum((-2, -1)) / den
    return np.where(den > 0, out, np.nan)[()]


def cap_mean(field, lat, lon, lat0: float, skipna: bool = True, weights: str = "cos", lat_edges=None):
    """Area-weighted mean over the polar cap poleward of lat0 (lat0 > 0: lat0..90N; lat0 < 0: 90S..lat0), every
    longitude; options as box_mean. With weights="cell" a pole row gets its true (nonzero) area."""
    if lat0 == 0:
        raise ValueError("lat0 must be nonzero: its sign picks the hemisphere")
    bounds = (lat0, 90.0) if lat0 > 0 else (-90.0, lat0)
    return box_mean(field, lat, lon, bounds, None, skipna=skipna, weights=weights, lat_edges=lat_edges)
