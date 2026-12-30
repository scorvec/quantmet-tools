import numpy as np
import pytest

from quantmet import epflux
from quantmet.epflux import below_ground_share, ensemble_ep_flux, ep_flux

pytest.importorskip("scipy")


def _theta_profile(plev, N2=4e-4, H=7000.0, g=9.80665, th0=300.0):
    z = -H * np.log(plev / 1000.0)
    return th0 * np.exp(N2 * z / g)


def test_charney_drazin_uc_at_60N_is_about_28():
    plev = np.geomspace(1, 300, 40)
    lat = np.arange(-90.0, 90.1, 1.0)
    uc = epflux.charney_drazin_uc(lat, plev, _theta_profile(plev), k=1)
    j = int(np.argmin(np.abs(lat - 60)))
    i = int(np.argmin(np.abs(plev - 30)))
    assert 27.0 < uc[i, j] < 30.0
    np.testing.assert_allclose(uc[1:-1, j], uc[i, j], rtol=1e-6)  # constant N^2: no height dependence
    assert (
        uc[i, int(np.argmin(np.abs(lat - 60)))] > epflux.charney_drazin_uc(lat, plev, _theta_profile(plev), k=2)[i, j]
    )


def _jet(lat, plev, amp):
    return amp * np.exp(-(((lat[None, :] - 60) / 12.0) ** 2)) * np.log(1000 / plev)[:, None] / np.log(1000 / 10)


def test_member_axis_is_never_filtered():
    plev = np.geomspace(1, 500, 30)
    lat = np.arange(-89.5, 90, 0.5)
    th = _theta_profile(plev)
    members = np.stack([_jet(lat, plev, a) for a in (10.0, 40.0, 80.0)])
    ens = epflux.charney_drazin_excess(members, lat, plev, th)
    assert ens.shape == members.shape
    for m in range(3):
        one = epflux.charney_drazin_excess(members[m], lat, plev, th)
        np.testing.assert_array_equal(np.isnan(ens[m]), np.isnan(one))
        np.testing.assert_allclose(ens[m], one, rtol=0, atol=1e-12)
    # masks: tropics, poles, troposphere
    assert np.isnan(ens[:, :, np.abs(lat) < 20]).all()
    assert np.isnan(ens[:, plev > 400]).all()
    assert np.isfinite(ens[:, plev <= 400][:, :, (lat > 30) & (lat < 80)]).all()


def test_zonal_bandpass_filters_only_longitude():
    nlon = 64
    lam = np.arange(nlon) * 2 * np.pi / nlon
    rng = np.random.default_rng(3)
    offs = rng.normal(size=(4, 7, 1)) * 10  # member x latitude zonal means
    amp = rng.normal(size=(4, 7, 1))
    f = offs + amp * np.cos(2 * lam) + 0.5 * np.cos(9 * lam)
    out = epflux.zonal_bandpass(f, kmax=3)
    np.testing.assert_allclose(out, np.broadcast_to(amp * np.cos(2 * lam), f.shape), atol=1e-12)


def test_ensemble_of_one_equals_single_and_symmetric_state_is_quiet():
    nlev, nlat, nlon = 10, 37, 48
    plev = np.geomspace(1, 300, nlev)
    lat = np.linspace(-90, 90, nlat)
    lam = np.arange(nlon) * 2 * np.pi / nlon
    rng = np.random.default_rng(5)
    t = 220 + 5 * np.log(plev)[:, None, None] + rng.normal(size=(nlev, nlat, nlon))
    u = 20 + rng.normal(size=t.shape)
    v = rng.normal(size=t.shape) + np.cos(lam)
    a = epflux.ep_flux(u, v, t, lat, plev)
    b = epflux.ensemble_ep_flux([(u, v, t)], lat, plev)
    np.testing.assert_allclose(a.fp, b.fp)
    sym = np.broadcast_to(t.mean(-1, keepdims=True), t.shape)
    q = epflux.ep_flux(
        np.broadcast_to(u.mean(-1, keepdims=True), u.shape),
        np.broadcast_to(v.mean(-1, keepdims=True), v.shape),
        sym,
        lat,
        plev,
    )
    assert np.abs(q.fphi).max() < 1e-6 and np.abs(q.fp).max() < 1e-3


# ---- v0.3: zonal/global static stability, ln-p derivatives, below-ground masking ----

PLEV_V3 = np.array([1, 2, 5, 10, 20, 50, 100, 200, 300, 500, 700, 850, 1000], float)
LAT_V3 = np.arange(-90, 90.1, 2.5)
LON_V3 = np.arange(0, 360, 2.5)


def _fields_v3(wave=0.0):
    shape = (len(PLEV_V3), len(LAT_V3), len(LON_V3))
    lam = np.deg2rad(LON_V3)[None, None, :]
    u = np.broadcast_to((30 * np.cos(np.deg2rad(LAT_V3)))[None, :, None], shape) + wave * np.cos(lam)
    v = np.zeros(shape) + wave * np.sin(lam)
    t = np.broadcast_to((220 + 0.07 * PLEV_V3)[:, None, None], shape) + wave * 0.5 * np.cos(lam + 0.4)
    return u, v, t


def test_zonal_mean_flow_has_no_flux():
    u, v, t = _fields_v3(0.0)
    for tp in ("zonal", "global"):
        r = ep_flux(u, v, t, LAT_V3, PLEV_V3, theta_p=tp)
        assert np.allclose(r.fphi, 0) and np.allclose(r.fp, 0)
        assert np.allclose(np.nan_to_num(r.force), 0)


def test_ensemble_equals_single_for_identical_members():
    u, v, t = _fields_v3(5.0)
    a = ep_flux(u, v, t, LAT_V3, PLEV_V3)
    b = ensemble_ep_flux([(u, v, t)] * 3, LAT_V3, PLEV_V3)
    assert np.allclose(a.fp, b.fp, equal_nan=True) and np.allclose(a.force, b.force, equal_nan=True)


def test_below_ground_masks_fluxes():
    u, v, t = _fields_v3(5.0)
    ps = np.full((len(LAT_V3), len(LON_V3)), 101_000.0)
    ps[LAT_V3 < -70] = 65_000.0  # an Antarctic plateau
    share = below_ground_share(ps, PLEV_V3)
    assert share[PLEV_V3 == 850][0][LAT_V3 < -70].min() == 1.0
    r = ep_flux(u, v, t, LAT_V3, PLEV_V3, psfc=ps)
    assert np.isnan(r.fp[PLEV_V3 == 850][0][LAT_V3 < -72]).all()
    assert np.isfinite(r.fp[PLEV_V3 == 850][0][np.abs(LAT_V3) < 60]).all()


def test_ep_flux_carries_a_leading_member_axis():
    """(member, plev, lat, lon) in -> (member, plev, lat) out, each member identical to its own single call (0.3.0
    raised on the leading axis); with psfc per member, and with both static-stability choices and smoothing."""
    rng = np.random.default_rng(0)
    plev = np.array([10.0, 30, 50, 100, 200, 500, 850])
    lat = np.linspace(-90, 90, 37)
    lon = np.arange(0, 360, 10.0)
    sh = (3, plev.size, lat.size, lon.size)
    u = rng.normal(size=sh) * 10
    v = rng.normal(size=sh) * 5
    t = 220 + 30 * (plev / 850.0)[None, :, None, None] + rng.normal(size=sh)
    ps = 1e5 - 20000 * rng.random(size=(3, lat.size, lon.size))
    for theta_p in ("zonal", "global"):
        r = epflux.ep_flux(u, v, t, lat, plev, theta_p=theta_p, psfc=ps, smooth_deg=5.0)
        assert r.force.shape == (3, plev.size, lat.size) and r.fp.shape == r.force.shape
        for m in range(3):
            one = epflux.ep_flux(u[m], v[m], t[m], lat, plev, theta_p=theta_p, psfc=ps[m], smooth_deg=5.0)
            for a, b in ((r.fphi[m], one.fphi), (r.fp[m], one.fp), (r.force[m], one.force), (r.below[m], one.below)):
                assert np.allclose(a, b, equal_nan=True)


# ---- 0.4.6: static stability through ln theta in ln p ----
def _isothermal_eddies(plev, lat, nlon=72, t0=220.0, amp_t=2.0, amp_v=5.0):
    lon = np.linspace(0.0, 360.0, nlon, endpoint=False)
    wave = np.cos(np.deg2rad(lon))
    shape = (plev.size, lat.size, nlon)
    t = np.broadcast_to(t0 + amp_t * wave, shape).copy()
    v = np.broadcast_to(amp_v * wave, shape).copy()
    return np.zeros(shape), v, t


@pytest.mark.parametrize("theta_p", ["zonal", "global"])
def test_static_stability_on_sparse_top_levels_is_analytic(theta_p):
    """np.gradient(theta, ln p) / p gave 0.80 of d theta/dp at 10 hPa (the one-sided top level) on ECMWF's open-data
    levels for an isothermal profile; ln theta is linear in ln p there, so the 0.4.6 form is exact."""
    from quantmet.constants import A_EARTH, KAPPA, OMEGA

    plev = np.array([1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50, 10.0])
    lat = np.array([40.0, 50.0, 60.0, 70.0])
    u, v, t = _isothermal_eddies(plev, lat)
    r = ep_flux(u, v, t, lat, plev, kmax=3, theta_p=theta_p)
    p = plev * 100.0
    fac = (1000.0 / plev) ** KAPPA
    theta = 220.0 * fac
    vth = 0.5 * 5.0 * 2.0 * fac  # [v'theta'] of two cosines in phase
    dthdp = -KAPPA * theta / p
    latr = np.deg2rad(lat)
    fp = A_EARTH * np.cos(latr) * 2 * OMEGA * np.sin(latr) * vth[:, None] / dthdp[:, None]
    np.testing.assert_allclose(r.fp, fp, rtol=1e-9)


def test_ensemble_below_ground_share_uses_the_members_that_have_psfc():
    plev = np.array([1000.0, 850.0, 500.0])
    lat = np.array([40.0, 50.0, 60.0])
    u, v, t = _isothermal_eddies(plev, lat, nlon=8)
    ps = np.full((lat.size, 8), 900e2)  # 1000 hPa below ground everywhere: share 1
    for members in ([(u, v, t, ps), (u, v, t)], [(u, v, t), (u, v, t, ps)]):
        r = ensemble_ep_flux(members, lat, plev)
        np.testing.assert_array_equal(r.below, below_ground_share(ps, plev))
    assert ensemble_ep_flux([(u, v, t)] * 2, lat, plev).below is None


def test_refractive_index_of_solid_body_rotation():
    """u = U0 cos(phi), constant N^2: q_phi = 2 (Omega + U0/a) cos(phi), so a^2 n^2 has a closed form."""
    lat, plev, u0 = np.arange(-90, 90.1, 0.5), np.geomspace(1, 300, 50), 40.0
    phi, a, om = np.deg2rad(lat), epflux.A_EARTH, epflux.OMEGA
    u = np.broadcast_to(u0 * np.cos(phi), (plev.size, lat.size))
    for k, c in ((1, 0.0), (2, 10.0)):
        got = epflux.refractive_index(u, lat, plev, _theta_profile(plev), k=k, c=c, smooth_deg=0)
        with np.errstate(divide="ignore"):
            exact = (
                2 * a * (om + u0 / a) / (u0 - c)
                - (k / np.cos(phi)) ** 2
                - (a * 2 * om * np.sin(phi)) ** 2 / (4 * 4e-4 * 7000.0**2)
            )
        use = (np.abs(lat) >= 20) & (np.abs(lat) <= 82)
        np.testing.assert_allclose(got[2:-2][:, use], np.broadcast_to(exact[use], got[2:-2][:, use].shape), atol=0.1)
        assert np.isnan(got[:, ~use]).all()


def test_refractive_index_critical_line_and_member_axis():
    lat, plev = np.arange(-89.5, 90, 0.5), np.geomspace(1, 500, 30)
    th = _theta_profile(plev)
    m = np.stack([_jet(lat, plev, a) - 5.0 for a in (20.0, 60.0)])
    n2 = epflux.refractive_index(m, lat, plev, th)
    for i in range(2):
        np.testing.assert_allclose(n2[i], epflux.refractive_index(m[i], lat, plev, th))
    assert np.isnan(n2[0][:, np.abs(lat - 30) < 3]).all()  # easterly there
    assert np.isfinite(n2[1][10, np.abs(lat - 60) < 3]).all()
