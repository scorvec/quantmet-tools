import numpy as np
import pytest

from quantmet import overturning as O
from quantmet.constants import A_EARTH, G

LAT = np.arange(-90, 90.1, 1.5)
P = np.array([50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000], float)


def test_streamfunction_of_a_two_layer_flow():
    """v = +V in the upper half, -V in the lower half: psi peaks at mid-column with 2 pi a cos(phi) V dp / g."""
    p = np.linspace(100, 1000, 901)
    v = np.where(p < 550, 1.0, -1.0)[:, None] * np.ones(LAT.size)
    psi = O.meridional_streamfunction(v, LAT, p)
    j = LAT.size // 2
    assert psi[:, j].max() == pytest.approx(2 * np.pi * A_EARTH * 450e2 / G, rel=3e-3)
    np.testing.assert_allclose(psi[[0, -1]], 0.0, atol=1.0)


def test_balance_removes_a_uniform_wind_and_level_order_does_not_matter():
    rng = np.random.default_rng(0)
    v = rng.normal(size=(3, P.size, LAT.size))
    psi = O.meridional_streamfunction(v, LAT, P)
    np.testing.assert_allclose(O.meridional_streamfunction(v + 2.0, LAT, P), psi, atol=1e-3 * np.abs(psi).max())
    np.testing.assert_allclose(O.meridional_streamfunction(v[:, ::-1], LAT, P[::-1])[:, ::-1], psi, rtol=1e-9)
    assert np.abs(O.meridional_streamfunction(v + 2.0, LAT, P, balance=False)[:, -1]).max() > 1e9


def _cells(parts):
    """A streamfunction of half-sine cells (south, north, peak in kg/s), each deepest at 500 hPa."""
    psi = np.zeros((P.size, LAT.size))
    shape = np.exp(-(((P - 500) / 300) ** 2))[:, None]
    for s, n, peak in parts:
        inside = np.abs(LAT - (s + n) / 2) < (n - s) / 2
        psi += shape * np.where(inside, peak * np.sin(np.pi * (LAT - s) / (n - s)), 0.0)
    return psi


def test_solstice_cells_with_a_winter_cell_across_the_equator():
    """Boreal winter: the northern cell spans 15S-30N; the weak southern one 36S-15S; Ferrel cells beyond."""
    psi = _cells([(-15, 30, 2e11), (-36, -15, -3e10), (30, 60, -4e10), (-60, -36, 9e10)])
    for order in (slice(None), slice(None, None, -1)):
        c = O.hadley_cells(psi[:, order], LAT[order], P)
        nh, sh = c["nh"], c["sh"]
        assert nh.strength == pytest.approx(2e11, rel=0.01)
        assert (nh.lat, nh.plev) == (7.5, 500.0)
        assert nh.south == pytest.approx(-15, abs=0.8)
        assert nh.north == pytest.approx(30, abs=0.8)
        assert sh.strength == pytest.approx(-3e10, rel=0.01)  # not the stronger Ferrel cell at 48S
        assert sh.south == pytest.approx(-36, abs=0.8)
        assert sh.north == pytest.approx(-15, abs=0.8)


def test_no_second_cell_without_a_rising_edge():
    """Only the northern cell and the Ferrel cell north of it: the Ferrel cell must not be named the southern cell."""
    c = O.hadley_cells(_cells([(-15, 30, 2e11), (30, 60, -9e10)]), LAT, P)
    assert c["nh"] is not None
    assert c["sh"] is None
    assert O.hadley_cells(np.full((P.size, LAT.size), np.nan), LAT, P) == {"nh": None, "sh": None}


def test_walker_strength_and_rising_branch():
    lon = np.arange(0, 360, 2.5)
    depth = np.sin(np.pi * (P - 50) / 950)[:, None]
    psi = 3e10 * depth * -np.cos(np.deg2rad(lon - 150))  # rises fastest eastward at 240E, falls at 60E
    assert O.walker_index(psi, lon, P, (100, 200)) < 0
    one = O.walker_ascent_lon(psi, lon, P, (180.0, 300.0))
    assert one == pytest.approx(240.0, abs=1e-6)
    many = O.walker_ascent_lon(np.stack([psi, -psi]), lon, P, (180.0, 300.0))
    assert many[0] == pytest.approx(240.0)
    assert np.isnan(many[1])
    u = np.ones((P.size, lon.size))
    np.testing.assert_allclose(O.walker_streamfunction(u, P)[-1], A_EARTH * np.deg2rad(10) / G * 950e2)
