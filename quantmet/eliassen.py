"""The circulation that keeps a zonal-mean vortex in thermal wind balance while waves slow it or heating warms it: the
quasi-geostrophic Eliassen problem in the transformed Eulerian mean.

    u_t = f v* + F         T_t = S omega* + Q         f u_p = R / (a p) T_phi         S = kappa T / p - T_p

F is a zonal force (the E-P flux divergence of quantmet.epflux or quantmet.tem, a gravity-wave drag) and Q a heating.
Either alone would break the balance: a force slows the wind and leaves the temperature as it was. With
v* cos phi = psi_p and omega* cos phi = -psi_phi / a, balance at every moment requires, in x = ln p,

    f^2 / cos phi  d/dx( psi_x / p )  +  R / a^2  d/dphi( S / cos phi  psi_phi )  =  -f F_x  +  R / a  Q_phi

one elliptic equation with one answer, given psi = 0 on every side: at the outermost latitude rows, at the ground and
at the top. The problem is linear, so the circulations of several forces and heatings add up.

What it says that downward control (tem.downward_control) does not: downward control is the STEADY circulation, where
the force is balanced by the Coriolis force alone and the wind no longer changes. Here part of the force goes into
slowing the wind and the rest into the circulation, in the ratio set by the stability and the scale of the force; that
is the first response to a pulse of waves, the days of a sudden warming.

Numerical notes that matter in practice:
- GIVE THE FORCE TO THE POLE. A force that stops at the last latitude row with data drives a circulation of its own at
  that edge. taper_to_poles fills missing rows, falling to zero at the pole as a zonal force must.
- NOTHING IS KNOWN ABOVE THE TOP LEVEL. The force is zero there, so the top of the answer depends on the lid; read it
  a scale height or more below. The thermal structure is extended upward with a constant d ln theta / d ln p.
- STABILITY THROUGH LN THETA IN LN P, as in tem.theta_p, with a floor (s_min) so that the equation stays elliptic.
- THE EQUATOR. f = 0 there: a force cannot be balanced by the Coriolis force and the solution has little v* near it.
  The equation stays well posed because the stability term does not vanish. Quasi-geostrophic balance does not hold
  within ~20 degrees of it, so read the answer poleward of that.

The secondary circulation of the vortex forecasts on https://scorvec.com/stratosphere.html.

References: Eliassen (1951, Astrophys. Norv. 5); Andrews, Holton & Leovy (1987), section 3.5.

Requires: numpy, scipy (sparse direct solve).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import A_EARTH, KAPPA, OMEGA, P0, RD

__all__ = ["secondary_circulation", "SecondaryCirculation", "taper_to_poles"]


@dataclass
class SecondaryCirculation:
    """On the caller's (plev, lat) grid: vstar (m/s), omstar (Pa/s, > 0 down), the momentum the circulation brings,
    coriolis = f v* (m/s^2), and the balanced tendencies du_dt = f v* + F (m/s^2) and dt_dt = S omega* + Q (K/s)."""

    vstar: np.ndarray
    omstar: np.ndarray
    coriolis: np.ndarray
    du_dt: np.ndarray
    dt_dt: np.ndarray


def taper_to_poles(force, lat) -> np.ndarray:
    """A force (plev, lat) with the all-NaN rows next to each pole filled from the last row that has data, falling
    linearly to zero at the pole; any other NaN becomes 0."""
    force, lat = np.asarray(force, float), np.asarray(lat, float)
    out = np.nan_to_num(force)
    empty = np.isnan(force).all(0)
    for s in (1.0, -1.0):
        side = s * lat > 0
        if not (side & ~empty).any():
            continue
        edge = int(np.flatnonzero(side & ~empty)[np.argmax(s * lat[side & ~empty])])
        fill = empty & (s * lat > s * lat[edge])
        out[:, fill] = out[:, [edge]] * (90.0 - s * lat[fill]) / (90.0 - s * lat[edge])
    return out


def secondary_circulation(
    temp, lat, plev, force=None, heating=None, p_top: float = 0.2, p_bottom: float = 1000.0, nz: int = 90,
    s_min: float = 1e-8,
) -> SecondaryCirculation:  # fmt: skip
    """The balanced circulation of a zonal force (m/s^2) and/or a heating (K/s) in a zonal-mean state temp (K), all
    (plev, lat); plev in hPa, lat evenly spaced in degrees, each in any order. psi = 0 at the outermost rows, so give
    a global grid (pole to pole) unless a wall is meant.

    p_top, p_bottom, nz : the solver's own levels (hPa), even in ln p; force and heating are zero above plev's top and
                          held constant below its bottom
    s_min               : floor of the static stability S (K/Pa)"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    lat, plev, temp = np.asarray(lat, float), np.asarray(plev, float), np.asarray(temp, float)
    if temp.shape != (plev.size, lat.size):
        raise ValueError("temp is (plev, lat)")
    step = np.diff(np.sort(lat))
    if not np.allclose(step, step[0], rtol=1e-3):
        raise ValueError("lat must be evenly spaced")
    op, oy = np.argsort(plev), np.argsort(lat)
    inv_p, inv_y = np.argsort(op), np.argsort(oy)

    def ordered(q):
        if q is None:
            return np.zeros(temp.shape)
        q = np.asarray(q, float)
        if q.shape != temp.shape or not np.isfinite(q).all():
            raise ValueError("force and heating are finite and (plev, lat); see taper_to_poles")
        return q[op][:, oy]

    fs, qs, ts = ordered(force), ordered(heating), ordered(temp)
    xl, phi = np.log(plev[op] * 100.0), np.deg2rad(lat[oy])
    x = np.linspace(np.log(p_top * 100.0), np.log(p_bottom * 100.0), int(nz))
    dx, dy, p = x[1] - x[0], phi[1] - phi[0], np.exp(x)
    cos, f = np.maximum(np.cos(phi), 1e-6), 2 * OMEGA * np.sin(phi)

    def to_solver(q, above):
        """q's columns on x, with `above(column)` at the solver's top when that is higher than the data's."""
        if x[0] >= xl[0]:
            return np.stack([np.interp(x, xl, col) for col in q.T], 1)
        return np.stack([np.interp(x, np.r_[x[0], xl], np.r_[above(col), col]) for col in q.T], 1)

    def to_input(q):
        return np.stack([np.interp(xl, x, col) for col in q.T], 1)

    g, heat = to_solver(fs, lambda col: 0.0), to_solver(qs, lambda col: 0.0)
    lnth = to_solver(
        np.log(ts) - KAPPA * (xl[:, None] - np.log(P0)),
        lambda col: col[0] + (col[1] - col[0]) / (xl[1] - xl[0]) * (x[0] - xl[0]),
    )
    t = np.exp(lnth + KAPPA * (x[:, None] - np.log(P0)))
    s = np.maximum(-t * np.gradient(lnth, x, axis=0) / p[:, None], s_min)

    # five-point operator on the interior; coefficients on the faces between points
    n, m = x.size, phi.size
    ax = 1.0 / np.exp(0.5 * (x[1:] + x[:-1])) / dx**2
    ay = RD / A_EARTH**2 * 0.5 * (s[:, 1:] + s[:, :-1]) / np.cos(0.5 * (phi[1:] + phi[:-1])) / dy**2
    at = np.arange(n * m).reshape(n, m)[1:-1, 1:-1]
    fc = np.broadcast_to((f**2 / cos)[1:-1], at.shape)
    up, lo = fc * ax[:-1, None], fc * ax[1:, None]
    so, no = ay[1:-1, :-1], ay[1:-1, 1:]
    edge = np.setdiff1d(np.arange(n * m), at)
    vals = np.concatenate([v.ravel() for v in (-(up + lo + so + no), up, lo, so, no)])
    cols = np.concatenate([c.ravel() for c in (at, at - m, at + m, at - 1, at + 1)])
    mat = coo_matrix(
        (np.r_[vals, np.ones(edge.size)], (np.r_[np.tile(at.ravel(), 5), edge], np.r_[cols, edge])),
        shape=(n * m, n * m),
    ).tocsr()
    source = -f * np.gradient(g, x, axis=0) + RD / A_EARTH * np.gradient(heat, phi, axis=1)
    rhs = np.zeros((n, m))
    rhs[1:-1, 1:-1] = source[1:-1, 1:-1]
    psi = spsolve(mat, rhs.ravel()).reshape(n, m)

    v = np.gradient(psi, x, axis=0) / p[:, None] / cos
    om = -np.gradient(psi, phi, axis=1) / A_EARTH / cos
    for j, k in ((0, 1), (-1, -2)):  # at a pole cos phi = 0: no v*, and omega* of the next row
        if np.cos(phi[j]) < 1e-6:
            v[:, j], om[:, j] = 0.0, om[:, k]
    back = [to_input(q)[inv_p][:, inv_y] for q in (v, om, f * v, s * om)]
    return SecondaryCirculation(back[0], back[1], back[2], back[2] + fs[inv_p][:, inv_y], back[3] + qs[inv_p][:, inv_y])
