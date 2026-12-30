"""Global conservation diagnostics for gridded model output: dry-air mass, the column water budget, column total
energy, and atmospheric angular momentum (AAM) with its mountain and friction torques.

Used to test whether data-driven forecast models conserve what the equations do (dry mass, water, energy, angular
momentum), against a physics model and a reanalysis: https://scorvec.com/aifs-aam-budget.html.

Grids: regular latitude-longitude, global; latitude in either order; integration weights are cos(phi) dlam dphi
(midpoint rule), which on a regular grid that includes the poles gives the pole rows zero weight, as it should.
Irregular latitudes (a Gaussian grid): pass lat_bounds, the cell edges ((nlat + 1,) or (nlat, 2), degrees), to any
integral here; the area of each cell is then exact, (sin phi_n - sin phi_s) dlam, and its sum is 4 pi. Without
lat_bounds the results are exactly those of earlier versions.

Vertical integration on pressure levels: layer edges halfway between levels, the top edge at 0 hPa and the bottom
edge at 1100 hPa, then CLIPPED to the surface pressure p_s, so each column integrates exactly 0..p_s:
    dp_k = clip(min(edge_k+1, p_s) - min(edge_k, p_s), 0, inf).
Levels below the ground therefore get zero (or partial) weight -- the values a model extrapolates there never enter.
Stopping the top at the highest level instead (a common shortcut) drops the mass above it: 50 hPa of a 1000 hPa
column is 5 % of the mass.

Formulas (g = 9.80665, a = 6.371e6, Omega = 7.292115e-5):
  dry-air pressure      p_d = p_s - g * TCW                     (TCW: total column water, vapour + condensate, kg/m2)
  dry-air mass          M_d = (a^2/g) sum p_d cos(phi) dlam dphi          (kg; ~5.135e18)
  column water budget   dW/dt = E - P (no horizontal term globally) -> implied E = P + dW/dt
  column total energy   E = int (c_v T + Phi + L_v q + k) dp/g          (internal + potential + latent + kinetic, J/m2)
                          = int (c_p T + L_v q + k) dp/g + Phi_s p_s / g   (the same, for a hydrostatic column)
                        (k = (u^2+v^2)/2, ~0.05 % of the total). NOT int (c_p T + Phi + L_v q) dp/g: integrating
                        p dPhi by parts gives int Phi dp/g = Phi_s p_s/g + int R T dp/g, so adding Phi to c_p T counts
                        the pressure work R T twice (+28 % of the total; quantmet <= 0.3.0 did this, fixed in 0.3.1).
  relative AAM          M_r = (a^3/g) sum u cos^2(phi) dp dlam dphi       (kg m2/s; 1 "Hadley" unit = 1e18)
  mass (Omega) AAM      M_O = (Omega a^4/g) sum p_s cos^3(phi) dlam dphi
  mountain torque       T_m = a^2 sum h (dp_s/dlam) cos(phi) dlam dphi    (= -sum p_s dh/dlam dA; N m, + = adds
                                                                            westerly AAM to the atmosphere)
  friction torque       T_f = -a^3 sum tau_x cos^2(phi) dlam dphi         (tau_x: surface stress ON the surface, i.e.
                                                                            the same sign as the wind)
Hemispheric splits give the equator row half to each hemisphere, so NH + SH = global exactly. The *_density functions
give each integrand per unit area, for maps and for sums over latitude bands (band_integral) and boxes (box_integral);
torque_budget sets the change of angular momentum against the torques.

References: Trenberth & Smith (2005, J. Climate) on dry mass; Trenberth (1997, J. Climate 10) and Peixoto & Oort
(1992, ch. 13) on column energy; Egger, Weickmann & Hoinka (2007, Rev. Geophys.) on AAM and torques.

Requires: numpy only.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from .constants import A_EARTH, G, OMEGA, RD
from .constants import CPD as CP
from .constants import LV0 as LV

CV = CP - RD
__all__ = [
    "layer_thickness",
    "area_weights",
    "global_mean",
    "global_integral",
    "dry_air_pressure",
    "dry_air_mass",
    "implied_evaporation",
    "column_energy",
    "relative_aam",
    "mass_aam",
    "mountain_torque",
    "friction_torque",
    "relative_aam_density",
    "mass_aam_density",
    "mountain_torque_density",
    "friction_torque_density",
    "band_integral",
    "box_integral",
    "torque_budget",
    "aam_transport",
    "transport_into_bands",
]


def layer_thickness(p_pa, ps, top_pa: float = 0.0, bottom_pa: float = 110000.0) -> np.ndarray:
    """Layer thickness dp (Pa) per level, (lev, ...ps.shape), with edges midway between levels, the outer edges at
    top_pa / bottom_pa, all clipped to the surface pressure ps (Pa). Levels in any order (output in the input order)."""
    p = np.asarray(p_pa, float)
    o = np.argsort(p)
    ps = np.asarray(ps, float)
    q = p[o]
    edges = np.empty(len(q) + 1)
    edges[1:-1] = 0.5 * (q[1:] + q[:-1])
    edges[0] = top_pa
    edges[-1] = bottom_pa
    sh = (-1,) + (1,) * ps.ndim
    lo = np.minimum(edges[:-1].reshape(sh), ps[None])
    hi = np.minimum(edges[1:].reshape(sh), ps[None])
    dp = np.clip(hi - lo, 0.0, None)
    out = np.empty_like(dp)
    out[o] = dp
    return out


def area_weights(lat, lon, lat_bounds=None) -> np.ndarray:
    """Cell solid angle (sr) per cell of a global grid, (lat, lon): cos(phi) dlam dphi on a regular grid (sums to
    ~4 pi), or with lat_bounds (cell edges, (nlat + 1,) or (nlat, 2), degrees; any latitude spacing) the exact
    (sin phi_n - sin phi_s) dlam (sums to 4 pi). Longitudes are regular either way."""
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    dlam = np.deg2rad(abs(lon[1] - lon[0]))
    if lat_bounds is not None:
        from .grid import lat_weights

        return lat_weights(lat, "cell", lat_bounds)[:, None] * dlam * np.ones(len(lon))[None, :]
    dphi = np.deg2rad(abs(lat[1] - lat[0]))
    return np.cos(np.deg2rad(lat))[:, None] * dlam * dphi * np.ones(len(lon))[None, :]


def _hemi(field_w, lat):
    lat = np.asarray(lat, float)
    row = field_w.sum(axis=-1)
    eq = np.isclose(lat, 0.0)
    wN = (lat > 0) + 0.5 * eq
    wS = (lat < 0) + 0.5 * eq
    return {"global": float(row.sum()), "nh": float((row * wN).sum()), "sh": float((row * wS).sum())}


def global_integral(f, lat, lon, hemispheres: bool = False, lat_bounds=None):
    """sum f cos(phi) dlam dphi (per steradian -> multiply by a^2 for m^2); exact cell areas with lat_bounds
    (area_weights)."""
    fw = np.asarray(f, float) * area_weights(lat, lon, lat_bounds)
    return _hemi(fw, lat) if hemispheres else float(fw.sum())


def global_mean(f, lat, lon, lat_bounds=None) -> float:
    """Area-weighted global mean of f (lat, lon) (area_weights; lat_bounds for irregular latitudes)."""
    w = area_weights(lat, lon, lat_bounds)
    return float((np.asarray(f, float) * w).sum() / w.sum())


def dry_air_pressure(ps, tcw):
    """p_s - g * TCW (Pa); TCW in kg/m2 (vapour + condensate: use tcw, not tcwv, where both exist)."""
    return np.asarray(ps, float) - G * np.asarray(tcw, float)


def dry_air_mass(ps, tcw, lat, lon, hemispheres: bool = False, lat_bounds=None):
    """Dry-air mass (kg): (a^2/g) * integral of p_d."""
    r = global_integral(dry_air_pressure(ps, tcw), lat, lon, hemispheres, lat_bounds)
    k = A_EARTH**2 / G
    return {h: v * k for h, v in r.items()} if hemispheres else r * k


def implied_evaporation(precip_mm, tcw_start, tcw_end, days: float = 1.0):
    """Global water budget E = P + dW/dt (no horizontal convergence globally), mm/day; precip_mm = precipitation over
    the interval (mm = kg/m2), tcw in kg/m2, all global means (or any consistent area means)."""
    return (np.asarray(precip_mm, float) + (np.asarray(tcw_end, float) - np.asarray(tcw_start, float))) / days


def column_energy(t, phi, q, p_pa, ps, u=None, v=None, top_pa: float = 0.0, phis=None) -> dict:
    """Column-integrated energy (J/m2), each (lat, lon). Inputs (lev, lat, lon) on p_pa (Pa); ps (lat, lon) in Pa; phi
    the geopotential on the levels and phis the SURFACE geopotential (orography x g), both m2/s2.

    Components: 'cpT' (enthalpy), 'cvT' (internal energy), 'Phi' (int Phi dp/g, the potential energy), 'Lq', 'KE' (if
    u and v are given), and 'PhiS' = Phi_s p_s / g (if phis is given).

    'total' is the total energy I + P + LH + K:
      with phis:    cpT + Lq + KE + PhiS                  (Trenberth 1997 form; recommended: exact for any T profile,
                                                            no log-singular geopotential near the model top)
      without:      cvT + Phi + Lq + KE                   (Peixoto & Oort form; equal for a hydrostatic column, up to
                                                            the discretisation of int Phi dp across the top layer)
    The identity: int_0^ps Phi dp = Phi_s p_s - int p dPhi = Phi_s p_s + int R T_v dp (hydrostatic dPhi = -R T_v dlnp),
    so c_v T + Phi and c_p T integrate to the same thing apart from Phi_s p_s / g (and the virtual-temperature term
    int R (T_v - T) dp/g, ~0.2 % of the total, which the moist geopotential carries and the c_p form leaves out).

    Changed in 0.3.1: 'total' used to be cpT + Phi + Lq (+ KE), which counts the pressure work twice (+ int R T dp/g,
    ~28 % of the total). Its components are unchanged."""
    dp = layer_thickness(p_pa, ps, top_pa=top_pa) / G  # kg/m2 per layer
    t = np.asarray(t, float)
    out = {
        "cpT": (CP * t * dp).sum(0),
        "cvT": (CV * t * dp).sum(0),
        "Phi": (np.asarray(phi, float) * dp).sum(0),
        "Lq": (LV * np.asarray(q, float) * dp).sum(0),
    }
    ke = None
    if u is not None and v is not None:
        ke = out["KE"] = (0.5 * (np.asarray(u, float) ** 2 + np.asarray(v, float) ** 2) * dp).sum(0)
    if phis is not None:
        out["PhiS"] = np.asarray(phis, float) * np.asarray(ps, float) / G
        out["total"] = out["cpT"] + out["Lq"] + out["PhiS"]
    else:
        out["total"] = out["cvT"] + out["Phi"] + out["Lq"]
    if ke is not None:
        out["total"] = out["total"] + ke
    return out


def relative_aam_density(u, p_pa, ps, lat) -> np.ndarray:
    """Relative angular momentum per unit area (kg/s; (lat, lon)): a cos(phi) int u dp / g over the column down to ps.
    u (lev, lat, lon) in m/s, p_pa and ps in Pa."""
    lat = np.asarray(lat, float)
    uint = (np.asarray(u, float) * layer_thickness(p_pa, ps)).sum(0)  # Pa m/s
    return A_EARTH / G * uint * np.cos(np.deg2rad(lat))[:, None]


def mass_aam_density(ps, lat) -> np.ndarray:
    """Angular momentum of the column's solid-body rotation with the Earth, per unit area (kg/s; (lat, lon))."""
    lat = np.asarray(lat, float)
    return OMEGA * A_EARTH**2 / G * np.asarray(ps, float) * np.cos(np.deg2rad(lat))[:, None] ** 2


def mountain_torque_density(ps, h, lon, form: str = "height") -> np.ndarray:
    """Mountain torque per unit area (N/m; (lat, lon)), + = westerly momentum to the atmosphere; h the surface height
    (m), periodic centred differences along the array's longitude direction.

    form "height" : h dp_s/dlam  (what mountain_torque sums)
         "slope"  : -p_s dh/dlam, the pressure on each slope
    Around a latitude circle the two sums are identical (summation by parts). Over a box they differ by the h p_s of
    its western and eastern edges, so a box should reach low ground on both sides. A map of "slope" is a pair of large
    opposite values on every range, of which the torque is the small difference; "height" shows the net."""
    lon, ps, h = np.asarray(lon, float), np.asarray(ps, float), np.asarray(h, float)
    dlam = np.deg2rad(abs(lon[1] - lon[0])) * np.sign(lon[1] - lon[0])

    def ddlam(q):
        return (np.roll(q, -1, axis=-1) - np.roll(q, 1, axis=-1)) / (2 * dlam)

    if form == "height":
        return h * ddlam(ps)
    if form == "slope":
        return -ps * ddlam(h)
    raise ValueError("form is 'height' or 'slope'")


def friction_torque_density(tau_x, lat) -> np.ndarray:
    """Friction torque per unit area (N/m; (lat, lon)): -a cos(phi) tau_x, tau_x the eastward surface stress (N/m2) with
    the sign of the wind. The stress of unresolved gravity waves takes the same form."""
    return -A_EARTH * np.asarray(tau_x, float) * np.cos(np.deg2rad(np.asarray(lat, float)))[:, None]


def relative_aam(u, p_pa, ps, lat, lon, hemispheres: bool = False, lat_bounds=None):
    """M_r (kg m2/s) from zonal wind u (lev, lat, lon) on p_pa (Pa), surface pressure ps (Pa)."""
    return global_integral(A_EARTH**2 * relative_aam_density(u, p_pa, ps, lat), lat, lon, hemispheres, lat_bounds)


def mass_aam(ps, lat, lon, hemispheres: bool = False, lat_bounds=None):
    """M_O (kg m2/s): the angular momentum of the atmosphere's solid-body rotation with the Earth."""
    return global_integral(A_EARTH**2 * mass_aam_density(ps, lat), lat, lon, hemispheres, lat_bounds)


def mountain_torque(ps, h, lat, lon, hemispheres: bool = False, lat_bounds=None):
    """T_m (N m) = a^2 sum h dp_s/dlam cos(phi) dlam dphi; h surface height (m); periodic centred dlam that follows
    the array's longitude direction."""
    return global_integral(A_EARTH**2 * mountain_torque_density(ps, h, lon), lat, lon, hemispheres, lat_bounds)


def friction_torque(tau_x, lat, lon, hemispheres: bool = False, lat_bounds=None):
    """T_f (N m) = -a^3 sum tau_x cos^2(phi) dlam dphi; tau_x eastward surface stress (N/m2), same sign as the wind."""
    return global_integral(A_EARTH**2 * friction_torque_density(tau_x, lat), lat, lon, hemispheres, lat_bounds)


def _share(x, lo, hi, first, last):
    """1 inside (lo, hi), 1/2 on an edge (1 where nothing lies beyond it: first for lo, last for hi), 0 outside."""
    w = ((x > lo) & (x < hi)).astype(float)
    w[np.isclose(x, lo)] = 1.0 if first else 0.5
    w[np.isclose(x, hi)] = 1.0 if last else 0.5
    return w


def band_integral(density, lat, lon, edges, lat_bounds=None) -> np.ndarray:
    """Area integral of a density (per m2; (..., lat, lon)) over the latitude bands between consecutive edges (degrees,
    ascending): (..., nband). A row on an edge counts half to each side, so bands that run from pole to pole add up
    to the global integral. Angular momentum or torque by latitude, from the densities above."""
    lat, edges = np.asarray(lat, float), np.asarray(edges, float)
    if edges.ndim != 1 or edges.size < 2 or (np.diff(edges) <= 0).any():
        raise ValueError("edges ascend")
    w = np.stack([_share(lat, s, n, s <= -90, n >= 90) for s, n in pairwise(edges)])
    rows = (np.asarray(density, float) * area_weights(lat, lon, lat_bounds)).sum(-1) * A_EARTH**2
    return rows @ w.T


def box_integral(density, lat, lon, box, lat_bounds=None):
    """Area integral of a density (per m2; (..., lat, lon)) over box = (lon0, lon1, lat0, lat1), degrees, eastward from
    lon0 to lon1 (it may cross the prime meridian; 0, 360 = every longitude). Points on an edge count half, so boxes
    that share an edge add up; a pole counts whole. The torque of one mountain range, say. For the mountain torque see
    the note on boxes in mountain_torque_density."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    lon0, lon1, lat0, lat1 = map(float, box)
    if lat1 <= lat0:
        raise ValueError("box is (lon0, lon1, lat0, lat1) with lat0 < lat1")
    wy = _share(lat, lat0, lat1, lat0 <= -90, lat1 >= 90)
    width = lon1 - lon0
    if width >= 360:
        wx = np.ones(lon.size)
    else:
        width %= 360.0
        off = (lon - lon0) % 360.0
        off = np.where(np.isclose(off, 360.0), 0.0, off)
        wx = _share(off, 0.0, width, False, False)
    w = area_weights(lat, lon, lat_bounds) * wy[:, None] * wx
    return (np.asarray(density, float) * w).sum((-2, -1)) * A_EARTH**2


def torque_budget(times, aam, torques: dict) -> dict:
    """Does the angular momentum change by what the torques supply? dM/dt against their sum over each interval.

    times   : datetime64-like, (n,), ascending; gaps are fine, an interval is as long as it is
    aam     : (n, ...) total angular momentum (kg m2/s), relative PLUS mass: the torques change the sum of the two
    torques : {name: (n, ...) N m, + = westerly momentum to the atmosphere}: mountain, friction, gravity-wave drag
    Returns N m per interval, (n - 1, ...): "tendency", each torque's trapezoidal mean, "total" (their sum) and
    "residual" = tendency - total, with "mid" the interval midpoints. For the whole globe the residual is the error of
    the data, of the sampling and of any torque left out; for a band or a hemisphere it also holds the transport
    through its edges. Torques sampled twice a day alias the semidiurnal pressure tide: use at least four a day."""
    t = np.asarray(times, dtype="datetime64[ms]")
    m = np.asarray(aam, float)
    if t.ndim != 1 or t.size < 2 or m.shape[0] != t.size:
        raise ValueError("one angular momentum per time, two or more")
    dt = np.diff(t).astype(np.int64) / 1e3
    if (dt <= 0).any():
        raise ValueError("times ascend")
    out = {"mid": t[:-1] + np.diff(t) // 2, "tendency": np.diff(m, axis=0) / dt.reshape((-1,) + (1,) * (m.ndim - 1))}
    total = np.zeros_like(out["tendency"])
    for name, torque in torques.items():
        if name in ("mid", "tendency", "total", "residual"):
            raise ValueError(f"a torque cannot be called {name!r}")
        q = np.asarray(torque, float)
        if q.shape != m.shape:
            raise ValueError(f"{name}: one value per angular momentum")
        out[name] = 0.5 * (q[1:] + q[:-1])
        total = total + out[name]
    return out | {"total": total, "residual": out["tendency"] - total}


def aam_transport(u, v, p_pa, ps, lat) -> dict:
    """Northward transport of angular momentum across each latitude circle, N m, (lat,), from u, v (lev, lat, lon) in
    m/s on every longitude, p_pa and ps in Pa:

        F = (2 pi a^2 cos^2 phi / g) int [ (u + Omega a cos phi) v ] dp

    "mean"      : by the zonal-mean overturning, [u][v]
    "eddy"      : by the waves, [u'v'], the larger outside the deep tropics
    "relative"  : their sum, exactly the [u v] integral
    "planetary" : Omega a cos phi times the net mass flux. In a day's analysis on pressure levels this is mostly the
                  error of that mass flux, amplified: 1 cm/s of false column-mean [v] at 30 degrees is 8e18 N m, the size of a torque anomaly. Leave
                  it out of a budget of the relative angular momentum (there the Coriolis term is a torque of its own), or
                  balance the column's mass first.
    Columns are cut at ps (layer_thickness) and zonal means weighted by the mass of each layer, so nothing extrapolated
    below ground enters."""
    lat = np.asarray(lat, float)
    u, v = np.asarray(u, float), np.asarray(v, float)
    dp = layer_thickness(p_pa, ps)
    mass = dp.mean(-1)
    c = np.cos(np.deg2rad(lat))
    ring = 2 * np.pi * A_EARTH**2 * c**2 / G
    mu, mv, muv = ((q * dp).mean(-1) for q in (u, v, u * v))
    mean = np.divide(mu * mv, mass, out=np.zeros_like(mass), where=mass > 0).sum(0)
    out = {"mean": ring * mean, "eddy": ring * (muv.sum(0) - mean)}
    out["relative"] = out["mean"] + out["eddy"]
    out["planetary"] = ring * OMEGA * A_EARTH * c * mv.sum(0)
    return out


def transport_into_bands(flux, lat, edges) -> np.ndarray:
    """What a northward transport flux (..., lat) leaves in each latitude band, (..., nband): the inflow across its
    southern edge less the outflow across its northern one, linear between rows and zero at the poles. The bands from
    pole to pole add up to zero. N m, + = the band gains: in torque_budget it stands beside the torques of the band
    (band_integral)."""
    lat, f, e = np.asarray(lat, float), np.asarray(flux, float), np.asarray(edges, float)
    if e.ndim != 1 or e.size < 2 or (np.diff(e) <= 0).any():
        raise ValueError("edges ascend")
    o = np.argsort(lat)
    la, f = lat[o], f[..., o]
    if -90 < e[0] < la[0] or la[-1] < e[-1] < 90:
        raise ValueError("an edge lies beyond the outermost latitude")
    at = np.apply_along_axis(lambda row: np.interp(e, la, row), -1, f)
    at[..., np.abs(e) >= 90] = 0.0
    return at[..., :-1] - at[..., 1:]
