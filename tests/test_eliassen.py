import numpy as np
import pytest

from quantmet.constants import A_EARTH, KAPPA, OMEGA, RD
from quantmet.eliassen import secondary_circulation, taper_to_poles

LAT = np.arange(-90, 90.1, 1.0)
P = np.geomspace(1, 1000, 60)
PHI = np.deg2rad(LAT)


def _pulse(p0=20.0, lat0=60.0, amp=-10 / 86400, plev=P):
    y = np.exp(-(((LAT - lat0) / 10) ** 2)) * np.cos(PHI)
    return amp * np.exp(-((np.log(plev / p0) / 0.7) ** 2))[:, None] * y


def _iso(t=230.0):
    return np.full((P.size, LAT.size), t)


def test_manufactured_solution():
    """Choose psi, derive the force that must drive it (isothermal state between two walls), and get psi's winds back."""
    err = []
    for ny, nz in ((41, 60), (81, 120)):
        lat = np.linspace(30, 80, ny)
        phi, x = np.deg2rad(lat), np.linspace(np.log(100.0), np.log(1e5), nz)
        p, w, m = np.exp(x)[:, None], np.pi / (x[-1] - x[0]), np.pi / (phi[-1] - phi[0])
        s, c = np.sin(w * (x - x[0]))[:, None], np.cos(w * (x - x[0]))[:, None]
        sy, cy = np.sin(m * (phi - phi[0])), np.cos(m * (phi - phi[0]))
        f, cos, t0 = 2 * OMEGA * np.sin(phi), np.cos(phi), 230.0
        # psi = p s sy;  (psi_x / p)_x = (s + w c)_x sy;  S = kappa T / p, so p cancels in the second term
        stab = RD * KAPPA * t0 / A_EARTH**2 * (-(m**2) * sy + m * cy * np.tan(phi)) / cos
        # -f F_x = f^2/cos (w c - w^2 s) sy + stab s   ->   integrate over x; the constant is free
        force = -f / cos * sy * (s + w * c) + stab / f * (c / w)
        got = secondary_circulation(np.full(force.shape, t0), lat, p[:, 0] / 100, force, p_top=1.0, nz=nz)
        vstar, omstar = (s + w * c) * sy / cos, -p * s * m * cy / A_EARTH / cos
        inner = (slice(5, -5), slice(5, -5))
        err.append(np.abs(got.vstar - vstar)[inner].max() / np.abs(vstar).max())
        assert np.abs(got.omstar - omstar)[inner].max() < 0.01 * np.abs(omstar).max()
    assert err[1] < 0.3 * err[0]  # second order
    assert err[1] < 2e-3


def test_tendencies_stay_in_thermal_wind_balance():
    """The imbalance is only the differencing of the check itself: it shrinks with the level spacing."""
    f, err = 2 * OMEGA * np.sin(PHI), []
    for n in (60, 120, 240):
        p = np.geomspace(1, 1000, n)
        r = secondary_circulation(np.full((n, LAT.size), 230.0), LAT, p, _pulse(plev=p), nz=3 * n // 2)
        left = f * np.gradient(r.du_dt, np.log(p), axis=0)
        right = RD / A_EARTH * np.gradient(r.dt_dt, PHI, axis=1)
        use = np.ix_((p > 3) & (p < 200), (LAT > 35) & (LAT < 80))
        err.append(np.sqrt(((left - right)[use] ** 2).mean() / (left[use] ** 2).mean()))
    assert err[0] > 2 * err[1] > 4 * err[2]
    assert err[2] < 0.03


def test_braking_waves_drive_poleward_flow_and_polar_warming():
    force = _pulse()
    r = secondary_circulation(_iso(), LAT, P, force)
    i, j = np.unravel_index(np.argmin(force), force.shape)
    assert r.vstar[i, j] > 0
    assert force[i, j] < r.du_dt[i, j] < 0  # the circulation takes up part of the force, never more than all of it
    below = np.argmin(np.abs(P - 50))
    assert r.dt_dt[below, LAT > 80].min() > 0
    assert r.dt_dt[below, (LAT > 25) & (LAT < 40)].mean() < 0
    south = secondary_circulation(_iso(), LAT, P, force[:, ::-1])
    np.testing.assert_allclose(south.vstar[:, ::-1], -r.vstar, atol=1e-6 * np.abs(r.vstar).max())


def test_linear_and_free_of_grid_order():
    f1, q = _pulse(), 0.5 * _pulse(p0=50.0, lat0=80.0)
    a, b = secondary_circulation(_iso(), LAT, P, f1), secondary_circulation(_iso(), LAT, P, None, q)
    both = secondary_circulation(_iso(), LAT, P, f1, q)
    np.testing.assert_allclose(a.omstar + b.omstar, both.omstar, atol=1e-8 * np.abs(both.omstar).max())
    flip = secondary_circulation(_iso()[::-1, ::-1], LAT[::-1], P[::-1], f1[::-1, ::-1], q[::-1, ::-1])
    np.testing.assert_allclose(flip.dt_dt[::-1, ::-1], both.dt_dt, atol=1e-8 * np.abs(both.dt_dt).max())


def test_taper_to_poles_and_bad_input():
    force = _pulse()
    force[:, np.abs(LAT) > 80] = np.nan
    out = taper_to_poles(force, LAT)
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out[:, -1], 0.0, atol=1e-20)
    np.testing.assert_allclose(out[:, LAT == 85], out[:, LAT == 80] / 2)
    with pytest.raises(ValueError, match="taper_to_poles"):
        secondary_circulation(_iso(), LAT, P, force)
