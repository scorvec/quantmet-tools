import numpy as np

from quantmet.constants import G, OMEGA
from quantmet.pv import ertel_pv, dynamic_tropopause, on_isentrope, potential_temperature
from quantmet.tem import theta_p

LEV = np.array([1000, 850, 700, 500, 400, 300, 250, 200, 150, 100], float) * 100.0
LAT = np.arange(-80, 80.1, 2.0)
LON = np.arange(0, 360, 2.0)


def _resting(tz):
    """Resting atmosphere with T a function of pressure only."""
    shape = (len(LEV), len(LAT), len(LON))
    t = np.broadcast_to(tz[:, None, None], shape).copy()
    z = np.zeros(shape)
    return t, z, z.copy()


def test_resting_atmosphere_pv_is_f_times_stability():
    tz = np.maximum(288.0 - 6.5e-3 * 7000 * np.log(1e5 / LEV), 216.65)  # troposphere + isothermal stratosphere
    t, u, v = _resting(tz)
    pv, _th = ertel_pv(t, u, v, LEV, LAT, LON, smooth=False)
    f = 2 * OMEGA * np.sin(np.deg2rad(LAT))
    th_p = theta_p(potential_temperature(tz, LEV), LEV, axis=0)  # the function's own stability: ln theta in ln p
    expect = -G * f[None, :] * th_p[:, None] * 1e6
    assert np.allclose(pv[:, :, 0], expect, rtol=1e-6, atol=1e-9)
    assert (pv[:, LAT > 5] > 0).all() and (pv[:, LAT < -5] < 0).all()  # stable: PV has the sign of f


def test_pole_rows_are_bounded_and_match_the_next_row():
    """Solid-body rotation u = U cos(phi) on a grid with both poles: PV = -g (f + 2 U sin(phi) / a) d theta/dp.
    Before 0.4.6 the pole rows divided by the clipped cos(phi) and read thousands of PVU (smoothing then spread
    them into the next row)."""
    from quantmet.constants import A_EARTH

    lat = np.arange(90.0, -90.1, -2.5)
    tz = np.maximum(288.0 - 6.5e-3 * 7000 * np.log(1e5 / LEV), 216.65)
    shape = (len(LEV), len(lat), len(LON))
    t = np.broadcast_to(tz[:, None, None], shape).copy()
    u = np.broadcast_to(30.0 * np.cos(np.deg2rad(lat))[None, :, None], shape).copy()
    th_p = theta_p(potential_temperature(tz, LEV), LEV, axis=0)
    phi = np.deg2rad(lat)
    expect = -G * (2 * OMEGA * np.sin(phi) + 2 * 30.0 * np.sin(phi) / A_EARTH)[None, :] * th_p[:, None] * 1e6
    for smooth in (False, True):
        pv, _ = ertel_pv(t, u, np.zeros(shape), LEV, lat, LON, smooth=smooth)
        assert np.isfinite(pv).all()
        for j, nb in ((0, 1), (-1, -2)):
            np.testing.assert_allclose(pv[:, j], pv[:, nb], rtol=0.01)  # pole row ~ the row next to it
            np.testing.assert_allclose(pv[:, j, 0], expect[:, j], rtol=0.01)
        np.testing.assert_allclose(pv[:, 2:-2, 0], expect[:, 2:-2], rtol=0.01)


def test_dynamic_tropopause_interpolates_in_pv():
    pv = np.broadcast_to(np.linspace(0.2, 5.0, len(LEV))[:, None, None], (len(LEV), 3, 4)).copy()
    th = np.broadcast_to(np.linspace(290, 380, len(LEV))[:, None, None], pv.shape).copy()
    z = np.zeros_like(pv)
    dt = dynamic_tropopause(pv, th, z, z, LEV, thr=2.0)
    frac = (2.0 - pv[3, 0, 0]) / (pv[4, 0, 0] - pv[3, 0, 0])
    assert np.allclose(dt["theta"], th[3, 0, 0] + frac * (th[4, 0, 0] - th[3, 0, 0]))
    assert not dt["never"].any()


def test_dynamic_tropopause_never_reached_uses_top_level():
    pv = np.full((len(LEV), 2, 2), 0.5)
    th = np.broadcast_to(np.linspace(300, 370, len(LEV))[:, None, None], pv.shape)
    z = np.zeros_like(pv)
    dt = dynamic_tropopause(pv, th, z, z, LEV)
    assert dt["never"].all() and np.allclose(dt["p"], 100.0) and np.allclose(dt["theta"], 370.0)
    assert np.isnan(dynamic_tropopause(pv, th, z, z, LEV, fill_top=False)["theta"]).all()


def test_isentrope_linear_interpolation_and_out_of_range():
    th = np.broadcast_to(np.linspace(300, 390, len(LEV))[:, None, None], (len(LEV), 2, 2)).copy()
    pv = th / 100.0
    z = np.zeros_like(th)
    r = on_isentrope(pv, th, z, z, 345.0)
    assert np.allclose(r["pv"], 3.45)
    assert np.isnan(on_isentrope(pv, th, z, z, 400.0)["pv"]).all()


def _wavy(lat, lon):
    rng = np.random.default_rng(7)
    LA, LO = np.meshgrid(np.deg2rad(lat), np.deg2rad(lon), indexing="ij")
    tz = np.maximum(288.0 - 6.5e-3 * 7000 * np.log(1e5 / LEV), 216.65)
    wave = np.cos(3 * LO + 0.5) * np.cos(LA) ** 2
    t = tz[:, None, None] + 4.0 * wave[None] * rng.uniform(0.5, 1.5, size=(len(LEV), 1, 1))
    u = 20.0 * np.cos(LA)[None] + 5.0 * np.sin(2 * LO)[None] * np.linspace(0.5, 2, len(LEV))[:, None, None]
    v = 6.0 * np.sin(3 * LO + 0.5)[None] * np.cos(LA)[None] * np.ones((len(LEV), 1, 1))
    return t, u, v


def test_regional_window_matches_the_global_interior():
    t, u, v = _wavy(LAT, LON)
    r, c = slice(10, 40), slice(20, 60)
    for smooth, k in ((False, 1), (True, 2)):
        glob, _ = ertel_pv(t, u, v, LEV, LAT, LON, smooth=smooth)
        reg, _ = ertel_pv(t[:, r, c], u[:, r, c], v[:, r, c], LEV, LAT[r], LON[c], smooth=smooth, periodic=False)
        np.testing.assert_allclose(reg[:, k:-k, k:-k], glob[:, r, c][:, k:-k, k:-k], rtol=1e-12, atol=1e-12)
        assert np.isfinite(reg).all()
    # the default f is 2 Omega sin(lat); passing it changes nothing, passing another f changes the planetary term
    f = 2 * OMEGA * np.sin(np.deg2rad(LAT))[:, None] * np.ones(len(LON))
    np.testing.assert_array_equal(ertel_pv(t, u, v, LEV, LAT, LON, f=f)[0], ertel_pv(t, u, v, LEV, LAT, LON)[0])


def test_rotated_pole_resting_atmosphere_uses_the_true_latitude():
    """A resting atmosphere on a rotated grid: PV = -g f(true latitude) d theta/dp, wherever the rotated pole is."""
    lat_r = np.arange(-20.0, 20.1, 1.0)
    lon_r = np.arange(-30.0, 30.1, 1.0)
    true_lat = 50.0 + lat_r[:, None] + 0.1 * lon_r  # any map of true latitude: f is taken point by point
    f = 2 * OMEGA * np.sin(np.deg2rad(true_lat))
    tz = np.maximum(288.0 - 6.5e-3 * 7000 * np.log(1e5 / LEV), 216.65)
    shape = (len(LEV), lat_r.size, lon_r.size)
    t = np.broadcast_to(tz[:, None, None], shape).copy()
    pv, _ = ertel_pv(t, np.zeros(shape), np.zeros(shape), LEV, lat_r, lon_r, smooth=False, f=f, periodic=False)
    th_p = theta_p(potential_temperature(tz, LEV), LEV, axis=0)
    np.testing.assert_allclose(pv, -G * f[None] * th_p[:, None, None] * 1e6, rtol=1e-12)


def test_conformal_projection_mercator_solid_body():
    """Solid-body rotation u = U cos(phi) sampled on a Mercator grid (m = 1/cos phi): zeta = 2 U sin(phi) / a."""
    from quantmet.constants import A_EARTH

    from quantmet.pv import ertel_pv_xy

    dx = dy = 50e3
    Y = np.arange(-40, 41) * dy + A_EARTH * np.log(np.tan(np.pi / 4 + np.deg2rad(45.0) / 2))  # centred on 45N
    X = np.arange(-30, 31) * dx
    phi = 2 * np.arctan(np.exp(Y / A_EARTH)) - np.pi / 2
    m = (1 / np.cos(phi))[:, None] * np.ones(X.size)
    f = 2 * OMEGA * np.sin(phi)[:, None] * np.ones(X.size)
    tz = np.maximum(288.0 - 6.5e-3 * 7000 * np.log(1e5 / LEV), 216.65)
    shape = (len(LEV), Y.size, X.size)
    t = np.broadcast_to(tz[:, None, None], shape).copy()
    u = np.broadcast_to((30.0 * np.cos(phi))[None, :, None], shape).copy()
    pv, _ = ertel_pv_xy(t, u, np.zeros(shape), LEV, dx, dy, f, m, smooth=False)
    th_p = theta_p(potential_temperature(tz, LEV), LEV, axis=0)
    zeta = 2 * 30.0 * np.sin(phi) / A_EARTH
    expect = -G * (f + zeta[:, None])[None] * th_p[:, None, None] * 1e6
    np.testing.assert_allclose(pv[:, 1:-1], expect[:, 1:-1], rtol=1e-5)
    # flat grid, f-plane, solid rotation u = -w y, v = w x: zeta = 2 w
    w = 1e-5
    xx, yy = np.meshgrid(X, X, indexing="xy")
    sh = (len(LEV), X.size, X.size)
    t2 = np.broadcast_to(tz[:, None, None], sh).copy()
    pv2, _ = ertel_pv_xy(t2, np.broadcast_to(-w * yy, sh), np.broadcast_to(w * xx, sh), LEV, dx, dx, 1e-4)
    np.testing.assert_allclose(pv2, np.broadcast_to(-G * (1e-4 + 2 * w) * th_p[:, None, None] * 1e6, sh), rtol=1e-10)
