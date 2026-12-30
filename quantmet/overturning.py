"""Overturning circulations of the tropics: the mean meridional and the Walker mass streamfunctions, the two Hadley
cells (strength, core, edges) and the Walker circulation's strength and rising longitude.

    psi_m(phi, p) = (2 pi a cos phi / g) int_top^p [v] dp'            (kg/s; [v] the zonal-mean meridional wind)
    psi_w(lam, p) = (a dphi / g) int_top^p <u_div> dp'                (kg/s; <u_div> the divergent zonal wind averaged
                                                                      over an equatorial band dphi wide)

psi_m > 0 is northward flow aloft: air rises on the south side of the cell and sinks on the north side, the northern
Hadley cell. psi_w > 0 is eastward flow aloft in the same way; air rises where psi_w increases eastward.

Numerical notes that matter in practice:
- A COLUMN'S FLUX NEVER SUMS TO ZERO ON PRESSURE LEVELS. Some levels lie below the ground, the air above the top level
  is left out, and a forecast model need not conserve mass. Summed downward, the leftover grows into the lower half of
  the cells. balance=True (the default for the meridional circulation) takes the column-mean wind off every level, so
  psi is zero at the top and the bottom level. The Walker streamfunction is not balanced by default: a longitude's
  column has a real net flux when the band exchanges mass with the subtropics.
- A HADLEY CELL IS NOT A HEMISPHERE. Near a solstice the winter cell crosses the equator, so a maximum taken in each
  hemisphere finds the same cell twice. hadley_cells finds the two bands of opposite sign on either side of the rising
  branch, and names them by their sign.
- THE FERREL CELL HAS THE SIGN OF THE OTHER HADLEY CELL and in summer is the stronger of the two. The companion of the
  strongest cell is therefore looked for only across an edge where air RISES (psi increasing northward); with no such
  edge no second cell is reported.
- EDGES COME FROM THE LAYER MEAN, STRENGTH FROM THE MAXIMUM. The zero of the 300-700 hPa mean is a smooth, single
  valued edge; the largest |psi| is the usual strength.
- USE THE DIVERGENT WIND for the Walker circulation (quantmet.helmholtz). The full equatorial zonal wind is mostly
  rotational and gives a streamfunction that is not an overturning.

The Hadley and Walker cell products of https://scorvec.com/circulation.html.

Requires: numpy only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import A_EARTH, G

__all__ = [
    "meridional_streamfunction",
    "walker_streamfunction",
    "hadley_cells",
    "HadleyCell",
    "walker_index",
    "walker_ascent_lon",
]

MID = (300.0, 700.0)  # hPa, the layer of the cell edges and the Walker indices


def _integrate(x, plev, balance: bool) -> np.ndarray:
    """int_top^p x dp' (Pa) by the trapezoid rule along the level axis (-2), levels in any order; balance removes the
    column's net, spread evenly in pressure."""
    p = np.asarray(plev, float) * 100.0
    x = np.asarray(x, float)
    if x.ndim < 2 or x.shape[-2] != p.size:
        raise ValueError("the level axis is the second to last, one entry per plev")
    o = np.argsort(p)
    p, x = p[o], x[..., o, :]
    part = 0.5 * (x[..., 1:, :] + x[..., :-1, :]) * np.diff(p)[:, None]
    psi = np.concatenate([np.zeros_like(x[..., :1, :]), np.cumsum(part, axis=-2)], axis=-2)
    if balance:
        psi = psi - psi[..., -1:, :] * ((p - p[0]) / (p[-1] - p[0]))[:, None]
    out = np.empty_like(psi)
    out[..., o, :] = psi
    return out


def meridional_streamfunction(vbar, lat, plev, balance: bool = True) -> np.ndarray:
    """psi_m (kg/s) on (..., plev, lat) from the zonal-mean meridional wind vbar (m/s); plev in hPa and lat in degrees,
    each in any order. balance=True removes each column's net flux (see the module notes)."""
    return 2 * np.pi * A_EARTH * np.cos(np.deg2rad(np.asarray(lat, float))) / G * _integrate(vbar, plev, balance)


def walker_streamfunction(u_div, plev, band_width: float = 10.0, balance: bool = False) -> np.ndarray:
    """psi_w (kg/s) on (..., plev, lon) from the divergent zonal wind (m/s) averaged over an equatorial band
    band_width degrees of latitude wide (10 = 5S-5N); plev in hPa, in any order."""
    return A_EARTH * np.deg2rad(band_width) / G * _integrate(u_div, plev, balance)


@dataclass
class HadleyCell:
    """One cell. strength: its extreme psi (kg/s, > 0 northern, < 0 southern), found at latitude `lat` and level `plev`
    (hPa); south, north: its edges, the zeros of the layer-mean psi (degrees), NaN where there is none inside the
    search limit."""

    strength: float
    lat: float
    plev: float
    south: float
    north: float


def _band(row, j, eps):
    """First and last index of the run of row's sign that holds j; values within eps of zero do not end it."""
    s = 1.0 if row[j] >= 0 else -1.0
    a = b = j
    while a > 0 and row[a - 1] * s > -eps:
        a -= 1
    while b < row.size - 1 and row[b + 1] * s > -eps:
        b += 1
    return a, b


def _zero(prof, lat, j, step):
    """Latitude of the first zero of prof from index j in the direction of step, linearly interpolated, else NaN."""
    s = 1.0 if prof[j] >= 0 else -1.0
    while 0 <= j + step < prof.size:
        k = j + step
        if prof[k] * s <= 0:
            d = abs(prof[j]) + abs(prof[k])
            return float(lat[j] + (abs(prof[j]) / d if d else 0.0) * (lat[k] - lat[j]))
        j = k
    return float("nan")


def hadley_cells(
    psi, lat, plev, lat_max: float = 45.0, core_max: float = 38.0, p_range=(200.0, 900.0), noise: float = 3e9
) -> dict:
    """The Hadley cells of one meridional streamfunction psi (plev, lat), kg/s: {"nh": HadleyCell or None, "sh": ...}.

    lat_max  : the search stays within +-lat_max; an edge within 1 degree of it is NaN (the box's edge, not the cell's)
    core_max : a band whose extreme lies poleward of this is a Ferrel cell and is not reported
    p_range  : levels searched for the extreme (hPa): off the zero at the top and the shallow return flow at the ground
    noise    : psi of the wrong sign up to min(2 % of the peak, noise) does not end a cell (kg/s)"""
    psi = np.asarray(psi, float)
    lat, p = np.asarray(lat, float), np.asarray(plev, float)
    if psi.shape != (p.size, lat.size):
        raise ValueError("psi is (plev, lat)")
    o = np.argsort(lat)
    o = o[np.abs(lat[o]) <= lat_max]
    la = lat[o]
    rows = (p >= p_range[0]) & (p <= p_range[1])
    box, pb = psi[np.ix_(rows, o)], p[rows]
    mid = psi[(p >= MID[0]) & (p <= MID[1])].mean(0)[o]
    out: dict = {"nh": None, "sh": None}
    if not (np.isfinite(box).any() and np.isfinite(mid).any()):
        return out
    # the layer mean says which cell a latitude belongs to; the column's strongest psi of that sign, how strong it is
    sign = np.where(mid >= 0, 1.0, -1.0)
    row = sign * np.max(np.where(np.isfinite(box), box * sign, -np.inf), axis=0)
    row[~np.isfinite(row)] = np.nan
    top = int(np.nanargmax(np.abs(row)))
    eps = min(0.02 * abs(row[top]), noise)
    a, b = _band(row, top, eps)
    bands, rising = [(a, b)], []
    if a > 0 and row[a] > row[a - 1]:
        rising.append((abs(la[a]), a - 1))
    if b < row.size - 1 and row[b + 1] > row[b]:
        rising.append((abs(la[b]), b + 1))
    if rising:
        bands.append(_band(row, min(rising)[1], eps))
    for i0, i1 in bands:
        r = row[i0 : i1 + 1]
        s = 1.0 if r[np.nanargmax(np.abs(r))] >= 0 else -1.0
        sub = np.where(box[:, i0 : i1 + 1] * s < 0, np.nan, box[:, i0 : i1 + 1])
        if not np.isfinite(sub).any():
            continue
        i, j = np.unravel_index(np.nanargmax(np.abs(sub)), sub.shape)
        val, core = float(sub[i, j]), float(la[i0 + j])
        key = "nh" if val >= 0 else "sh"
        if abs(core) > core_max or (out[key] is not None and abs(val) <= abs(out[key].strength)):
            continue
        layer = mid[i0 : i1 + 1] * s
        south = north = float("nan")
        if np.nanmax(layer) > 0:
            start = i0 + int(np.nanargmax(layer))
            south, north = (
                e if abs(e) <= lat_max - 1.0 else float("nan") for e in (_zero(mid, la, start, d) for d in (-1, 1))
            )
        out[key] = HadleyCell(val, core, float(pb[i]), south, north)
    return out


def _layer(psi, plev, p_range):
    p = np.asarray(plev, float)
    use = (p >= p_range[0]) & (p <= p_range[1])
    if not use.any():
        raise ValueError("no level inside p_range")
    return np.asarray(psi, float)[..., use, :].mean(-2)


def walker_index(psi, lon, plev, lon_range=(140.0, 200.0), p_range=MID):
    """Mean psi_w (kg/s) over a longitude-pressure box, by default the Pacific cell (140E-160W, 300-700 hPa): positive
    in the mean, near zero or negative in a strong El Nino. A box mean separates the cell's strength from its eastward
    shift, which a maximum does not. psi (..., plev, lon), lon 0-360; levels count equally."""
    lon = np.asarray(lon, float)
    use = (lon >= lon_range[0]) & (lon <= lon_range[1])
    if not use.any():
        raise ValueError("no longitude inside lon_range")
    return _layer(psi, plev, p_range)[..., use].mean(-1)


def walker_ascent_lon(psi, lon, plev, lon_range=(90.0, 240.0), p_range=MID):
    """Longitude (degrees east) of the rising branch: the centroid of d psi_w / d lon where it is positive, in the
    layer mean and within lon_range (default the eastern Indian Ocean to the eastern Pacific). NaN without ascent.
    psi (..., plev, lon), lon ascending."""
    lon = np.asarray(lon, float)
    use = (lon >= lon_range[0]) & (lon <= lon_range[1])
    up = np.clip(np.gradient(_layer(psi, plev, p_range), lon, axis=-1)[..., use], 0.0, None)
    total = up.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, (up * lon[use]).sum(-1) / total, np.nan)[()]
