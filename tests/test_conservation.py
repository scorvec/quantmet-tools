import numpy as np

from quantmet import conservation as C

LAT = np.arange(-90, 90.1, 1.0)
LON = np.arange(0, 360, 1.0)


def test_area_weights_sum_to_sphere():
    assert abs(C.area_weights(LAT, LON).sum() - 4 * np.pi) / (4 * np.pi) < 1e-4


def test_uniform_surface_pressure_dry_mass():
    ps = np.full((len(LAT), len(LON)), 98_000.0)
    tcw = np.full_like(ps, 25.0)
    m = C.dry_air_mass(ps, tcw, LAT, LON)
    exact = 4 * np.pi * C.A_EARTH**2 * (98_000.0 - C.G * 25.0) / C.G
    assert abs(m / exact - 1) < 1e-4
    h = C.dry_air_mass(ps, tcw, LAT, LON, hemispheres=True)
    assert abs(h["nh"] + h["sh"] - h["global"]) < 1e-6 * h["global"]


def test_layer_thickness_spans_exactly_zero_to_ps():
    p = np.array([50, 100, 200, 300, 500, 700, 850, 925, 1000], float) * 100
    ps = np.array([[101_000.0, 60_000.0]])
    dp = C.layer_thickness(p, ps)
    assert np.allclose(dp.sum(0), ps)
    assert dp[-1, 0, 1] == 0.0  # 1000 hPa is underground at ps = 600 hPa


def test_solid_body_rotation_aam():
    """Solid-body rotation u = U0 cos(phi), uniform ps: M_r = (a^3/g) ps U0 2 pi int cos^3 dphi, int = 4/3."""
    u0, ps0 = 10.0, 100_000.0
    p = np.array([100, 300, 500, 700, 900], float) * 100
    ps = np.full((len(LAT), len(LON)), ps0)
    u = np.broadcast_to((u0 * np.cos(np.deg2rad(LAT)))[None, :, None], (len(p), len(LAT), len(LON)))
    mr = C.relative_aam(u, p, ps, LAT, LON)
    exact = (C.A_EARTH**3 / C.G) * ps0 * u0 * 2 * np.pi * (4 / 3)
    assert abs(mr / exact - 1) < 1e-3
    mo = C.mass_aam(ps, LAT, LON)
    exact_o = (C.OMEGA * C.A_EARTH**4 / C.G) * ps0 * 2 * np.pi * (4 / 3)  # int cos^3 dphi = 4/3
    assert abs(mo / exact_o - 1) < 1e-3


def test_torques_vanish_for_flat_or_still():
    ps = np.full((len(LAT), len(LON)), 1e5)
    h = np.random.default_rng(0).uniform(0, 3000, ps.shape)
    assert abs(C.mountain_torque(ps, h, LAT, LON)) < 1e-6
    assert C.friction_torque(np.zeros_like(ps), LAT, LON) == 0.0


def test_column_energy_and_water():
    p = np.array([200, 500, 850], float) * 100
    ps = np.full((2, 2), 1e5)
    t = np.full((3, 2, 2), 250.0)
    e = C.column_energy(t, np.zeros_like(t), np.zeros_like(t), p, ps)
    assert np.allclose(e["cpT"], C.CP * 250.0 * 1e5 / C.G)
    assert np.isclose(C.implied_evaporation(3.0, 25.0, 25.5), 3.5)


def _isothermal_column(nlev=100, t0=250.0, ps0=1.0e5, zs=500.0):
    """Hydrostatic isothermal column: Phi(p) = Phi_s + R T ln(ps/p); levels 1000 -> 10 hPa."""
    p = np.linspace(1000, 10, nlev) * 100.0
    ps = np.full((1, 1), ps0)
    phis = np.full((1, 1), C.G * zs)
    phi = (phis[0, 0] + C.RD * t0 * np.log(ps0 / p))[:, None, None]
    t = np.full((nlev, 1, 1), t0)
    exact = (C.CP * t0 + phis[0, 0]) * ps0 / C.G  # I + P = int c_p T dp/g + Phi_s p_s/g
    return p, ps, phis, phi, t, exact


def test_column_total_energy_hydrostatic_isothermal_is_analytic():
    p, ps, phis, phi, t, exact = _isothermal_column()
    q = np.zeros_like(t)
    e = C.column_energy(t, phi, q, p, ps, phis=phis)
    assert abs(e["total"].item() / exact - 1) < 1e-12  # Trenberth form: exact
    assert np.isclose(e["PhiS"].item(), phis.item() * ps.item() / C.G)
    e2 = C.column_energy(t, phi, q, p, ps)  # c_v T + Phi form: same energy, discretised
    assert abs(e2["total"].item() / exact - 1) < 5e-3  # (the top layer samples a log-singular Phi)
    # the 0.3.0 total (c_p T + Phi) overcounts by the pressure work int R T dp/g = R T p_s / g (+28 %)
    old = e["cpT"].item() + e["Phi"].item()
    assert abs((old - exact) / (C.RD * 250.0 * ps.item() / C.G) - 1) < 1e-2
    # kinetic energy adds (u^2 + v^2)/2 p_s/g; latent heat L q p_s/g
    u = np.full_like(t, 30.0)
    v = np.full_like(t, 40.0)
    qq = np.full_like(t, 1e-3)
    e3 = C.column_energy(t, phi, qq, p, ps, u, v, phis=phis)
    assert np.isclose(e3["total"].item(), exact + (0.5 * 2500.0 + C.LV * 1e-3) * ps.item() / C.G, rtol=1e-12)


def test_lat_bounds_on_an_irregular_grid():
    """A Gaussian-like grid: without bounds the regular-grid dphi is wrong; with lat_bounds the cell areas are exact."""
    from numpy.polynomial.legendre import leggauss

    x, _ = leggauss(64)
    lat = np.rad2deg(np.arcsin(x))[::-1]  # 64 Gaussian latitudes, north to south
    edges = np.r_[90.0, 0.5 * (lat[1:] + lat[:-1]), -90.0]
    lon = np.arange(0, 360, 5.625)
    w = C.area_weights(lat, lon, lat_bounds=edges)
    assert abs(w.sum() - 4 * np.pi) < 1e-12
    np.testing.assert_allclose(C.area_weights(lat, lon, lat_bounds=np.c_[edges[:-1], edges[1:]]), w)
    ps = np.full((lat.size, lon.size), 98_000.0)
    tcw = np.full_like(ps, 25.0)
    exact = 4 * np.pi * C.A_EARTH**2 * (98_000.0 - C.G * 25.0) / C.G
    assert abs(C.dry_air_mass(ps, tcw, lat, lon, lat_bounds=edges) / exact - 1) < 1e-12
    assert abs(C.dry_air_mass(ps, tcw, lat, lon) / exact - 1) > 1e-3  # the regular-grid weights do not fit
    assert abs(C.global_mean(ps, lat, lon, lat_bounds=edges) - 98_000.0) < 1e-9
    h = C.mass_aam(ps, lat, lon, hemispheres=True, lat_bounds=edges)
    exact_o = (C.OMEGA * C.A_EARTH**4 / C.G) * 98_000.0 * 2 * np.pi * (4 / 3)
    assert abs(h["global"] / exact_o - 1) < 2e-3 and abs(h["nh"] - h["sh"]) < 1e-9 * h["global"]


def test_default_weights_unchanged():
    """Without lat_bounds the weights are the 0.4.5 midpoint-rule ones, bit for bit."""
    dlam = dphi = np.deg2rad(1.0)
    ref = np.cos(np.deg2rad(LAT))[:, None] * dlam * dphi * np.ones(len(LON))[None, :]
    np.testing.assert_array_equal(C.area_weights(LAT, LON), ref)


def _state(seed=0):
    rng = np.random.default_rng(seed)
    lam, phi = np.deg2rad(LON), np.deg2rad(LAT)[:, None]
    ps = 1e5 + 1500 * np.sin(2 * lam + 1) * np.cos(phi) + rng.normal(0, 50, (LAT.size, LON.size))
    h = 3000 * np.exp(-(((LON - 250) / 8) ** 2) - ((LAT[:, None] - 45) / 12) ** 2)
    return ps, h, rng.normal(0, 0.1, ps.shape)


def test_bands_and_boxes_add_up_to_the_global_torque():
    ps, h, tau = _state()
    for density, total in (
        (C.mountain_torque_density(ps, h, LON), C.mountain_torque(ps, h, LAT, LON)),
        (C.friction_torque_density(tau, LAT), C.friction_torque(tau, LAT, LON)),
        (C.mass_aam_density(ps, LAT), C.mass_aam(ps, LAT, LON)),
    ):
        assert np.isclose(C.band_integral(density, LAT, LON, [-90, -60, -30, 0, 30, 60, 90]).sum(), total, rtol=1e-9)
        assert np.isclose(C.box_integral(density, LAT, LON, (0, 360, -90, 90)), total, rtol=1e-9)
        west, east = (C.box_integral(density, LAT, LON, b) for b in ((300, 40, 20, 60), (40, 300, 20, 60)))
        assert np.isclose(west + east, C.band_integral(density, LAT, LON, [20, 60])[0], rtol=1e-9)


def test_box_over_the_prime_meridian_equals_negative_longitudes():
    d = np.random.default_rng(1).normal(size=(3, LAT.size, LON.size))
    a, b = (C.box_integral(d, LAT, LON, b) for b in ((-20, 30, -10, 40), (340, 30, -10, 40)))
    assert a.shape == (3,)
    np.testing.assert_allclose(a, b)


def test_two_forms_of_the_mountain_torque():
    """Equal around the globe; equal over a box only where its west and east edges lie on low ground."""
    ps, h, _ = _state()
    height, slope = (C.mountain_torque_density(ps, h, LON, form=f) for f in ("height", "slope"))
    whole, box, cut = (0, 360, -90, 90), (200, 300, 0, 90), (250, 300, 0, 90)
    t = {b: [C.box_integral(d, LAT, LON, b) for d in (height, slope)] for b in (whole, box, cut)}
    assert np.isclose(*t[whole], rtol=1e-6)
    assert np.isclose(*t[box], rtol=1e-3)
    assert abs(t[cut][1] - t[cut][0]) > 10 * abs(t[cut][0])
    # higher pressure on the west side of a range pushes it east and takes westerly momentum from the air
    dp = np.broadcast_to(np.where(LON < 250, 1e5, 9.9e4), h.shape)
    assert C.mountain_torque(dp, h, LAT, LON) < 0


def test_torque_budget_closes_and_finds_a_missing_torque():
    hours = np.array([0, 6, 12, 24, 30, 36])
    times = np.datetime64("2020-01-01") + hours.astype("timedelta64[h]")
    s = hours * 3600.0
    a, b = 1e14, 3e18
    aam = 1.5e26 + 0.5 * a * s**2 + b * s  # torque = a t + b, linear, so the trapezoid is exact
    mtn, fric = a * s, np.full(s.size, b)
    full = C.torque_budget(times, aam, {"mountain": mtn, "friction": fric})
    assert np.abs(full["residual"]).max() < 1e-6 * b
    assert full["mid"][0] == np.datetime64("2020-01-01T03:00")
    np.testing.assert_allclose(C.torque_budget(times, aam, {"mountain": mtn})["residual"], b, rtol=1e-6)


def _rossby_haurwitz(u0=15.0, amp=3e7):
    """Nondivergent flow on the sphere, two tilted waves of wavenumber 3 (degrees 3 and 4) on a solid-body rotation:
    u, v and the relative vorticity (lat, lon), all exact."""
    phi, lam = np.deg2rad(LAT)[:, None], np.deg2rad(LON)[None, :]
    s, c = np.sin(phi), np.cos(phi)
    a = C.A_EARTH
    u = u0 * c - amp / a * ((c**4 - 3 * c**2 * s**2) * np.cos(3 * lam) - 3 * c**2 * s * np.sin(3 * lam))
    v = amp / a * 3 * c**2 * (-s * np.sin(3 * lam) + np.cos(3 * lam))
    zeta = 2 * u0 * s / a - amp / a**2 * (20 * c**3 * s * np.cos(3 * lam) + 12 * c**3 * np.sin(3 * lam))
    return u, v, zeta


def test_transport_convergence_is_the_vorticity_flux():
    """Without mountains, friction or divergence a band gains a cos(phi) [v zeta] per unit mass (the zonal momentum
    equation), computed here from the vorticity, and that must be what the transport brings in."""
    u, v, zeta = _rossby_haurwitz()
    p = np.array([100, 300, 500, 700, 900], float) * 100
    ps = np.full(u.shape, 1e5)
    three = [np.broadcast_to(q, (p.size, *q.shape)) for q in (u, v)]
    f = C.aam_transport(*three, p, ps, LAT)
    edges = [-90, -60, -30, 0, 20, 40, 65, 90]
    gain = C.transport_into_bands(f["relative"], LAT, edges)
    density = C.A_EARTH * np.cos(np.deg2rad(LAT))[:, None] * v * zeta * 1e5 / C.G
    np.testing.assert_allclose(gain, C.band_integral(density, LAT, LON, edges), atol=2e-3 * np.abs(gain).max())
    assert abs(gain.sum()) < 1e-9 * np.abs(gain).max()
    np.testing.assert_allclose(f["eddy"], f["relative"], atol=1e-6 * np.abs(f["eddy"]).max())  # no [v]
    np.testing.assert_allclose(f["planetary"], 0, atol=1e-6 * np.abs(f["eddy"]).max())


def test_transport_parts_add_up_over_mountains_and_the_planetary_term_scales():
    rng = np.random.default_rng(2)
    p = np.array([200, 400, 600, 800, 950], float) * 100
    ps = rng.uniform(6e4, 1.02e5, (LAT.size, LON.size))
    u, v = rng.normal(10, 5, (2, p.size, LAT.size, LON.size))
    f = C.aam_transport(u, v, p, ps, LAT)
    direct = (u * v * C.layer_thickness(p, ps)).sum(0).mean(-1)
    ring = 2 * np.pi * C.A_EARTH**2 * np.cos(np.deg2rad(LAT)) ** 2 / C.G
    np.testing.assert_allclose(f["relative"], ring * direct, rtol=1e-9)
    one = C.aam_transport(np.zeros_like(u), np.full_like(v, 1e-2), p, np.full_like(ps, 1e5), LAT)
    assert np.isclose(one["planetary"][LAT == 30][0] / 1e18, 7.86, rtol=0.01)
    many = C.transport_into_bands(np.stack([f["relative"], 2 * f["relative"]]), LAT, [-30, 0, 30])
    np.testing.assert_allclose(many[1], 2 * many[0])
