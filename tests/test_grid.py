import numpy as np
import pytest

from quantmet.grid import box_mean, cap_mean, lat_weights, regular_lat_edges

LAT = np.arange(90.0, -90.1, -2.5)
LON = np.arange(0.0, 360.0, 2.5)


def _field(seed=0, lead=()):
    return np.random.default_rng(seed).normal(size=(*lead, LAT.size, LON.size))


def test_wrapped_box_equals_the_concatenated_box():
    f = _field()
    got = box_mean(f, LAT, LON, (30, 60), (340, 20))
    rows = (LAT >= 30) & (LAT <= 60)
    cols = (LON >= 340) | (LON <= 20)
    w = np.cos(np.deg2rad(LAT[rows]))[:, None] * np.ones(cols.sum())
    sub = f[rows][:, cols]
    assert got == pytest.approx((sub * w).sum() / w.sum(), rel=1e-12)
    # the same box on a -180..180 grid, and with the bounds given as -20..20
    lon2 = (LON + 180) % 360 - 180
    o = np.argsort(lon2)
    assert box_mean(f[:, o], LAT, lon2[o], (60, 30), (-20, 20)) == pytest.approx(got, rel=1e-12)
    assert box_mean(f, LAT, LON, (30, 60), (-20, 20)) == pytest.approx(got, rel=1e-12)
    # date line: 170E..170W
    dl = box_mean(f, LAT, LON, (-10, 10), (170, -170))
    cols = (LON >= 170) & (LON <= 190)
    rows = np.abs(LAT) <= 10
    w = np.cos(np.deg2rad(LAT[rows]))[:, None] * np.ones(cols.sum())
    assert dl == pytest.approx((f[rows][:, cols] * w).sum() / w.sum(), rel=1e-12)


def test_east_open_and_leading_axes():
    f = _field(1, lead=(3,))
    a = box_mean(f, LAT, LON, (0, 30), (0, 90), closed="east-open")
    b = box_mean(f, LAT, LON, (0, 30), (90, 180), closed="east-open")
    whole = box_mean(f, LAT, LON, (0, 30), (0, 180), closed="east-open")
    np.testing.assert_allclose((a + b) / 2, whole, rtol=1e-12)  # equal halves, no meridian twice
    assert a.shape == (3,)
    np.testing.assert_allclose(
        box_mean(f[::-1][..., ::-1, :], LAT[::-1], LON, (0, 30), (0, 90)), box_mean(f, LAT, LON, (0, 30), (0, 90))[::-1]
    )
    with pytest.raises(ValueError):
        box_mean(f, LAT, LON, (1, 2), (0, 90))  # no row inside


def test_cap_mean_of_a_constant_and_hemispheres():
    c = np.full((LAT.size, LON.size), 7.5)
    for w in ("cos", "cell"):
        assert cap_mean(c, LAT, LON, 60) == pytest.approx(7.5) and cap_mean(
            c, LAT, LON, -65, weights=w
        ) == pytest.approx(7.5)
    f = np.broadcast_to(LAT[:, None], c.shape)  # the field is the latitude
    n = cap_mean(f, LAT, LON, 60)
    s = cap_mean(f, LAT, LON, -60)
    assert n == pytest.approx(-s) and 60 < n < 75
    # the exact cell area mean of phi over 58.75..90N: the pole row counts with "cell", not with "cos"
    nc = cap_mean(f, LAT, LON, 60, weights="cell")
    assert nc > n
    with pytest.raises(ValueError):
        cap_mean(f, LAT, LON, 0)


def test_cell_weights_sum_to_two_and_irregular_grids():
    w = lat_weights(LAT, "cell")
    assert w.sum() == pytest.approx(2.0, rel=1e-12)  # sin(90) - sin(-90)
    e = regular_lat_edges(LAT)
    assert e[0] == 90.0 and e[-1] == -90.0 and e.size == LAT.size + 1
    gl = np.array([70.0, 20.0, -20.0, -70.0])  # irregular: edges required
    with pytest.raises(ValueError):
        lat_weights(gl, "cell")
    edges = np.array([90.0, 45.0, 0.0, -45.0, -90.0])
    w2 = lat_weights(gl, "cell", edges)
    a, b = 1 - np.sin(np.deg2rad(45)), np.sin(np.deg2rad(45))
    np.testing.assert_allclose(w2, [a, b, b, a])
    np.testing.assert_allclose(lat_weights(gl, "cell", np.c_[edges[1:], edges[:-1]]), w2)
    f = np.tile(np.array([1.0, 2.0, 3.0, 4.0])[:, None], (1, 8))
    lon = np.arange(0, 360, 45.0)
    assert box_mean(f, gl, lon, (-90, 90), weights="cell", lat_edges=edges) == pytest.approx(
        (w2 * [1, 2, 3, 4]).sum() / 2
    )


def test_partial_nan_renormalises():
    f = _field(2)
    g = f.copy()
    rows = (LAT >= 30) & (LAT <= 60)
    cols = (LON >= 340) | (LON <= 20)
    g[np.ix_(np.flatnonzero(rows)[:2], np.flatnonzero(cols)[:3])] = np.nan
    got = box_mean(g, LAT, LON, (30, 60), (340, 20))
    w = np.cos(np.deg2rad(LAT[rows]))[:, None] * np.ones(cols.sum())
    sub = g[rows][:, cols]
    ok = np.isfinite(sub)
    assert got == pytest.approx((sub[ok] * w[ok]).sum() / w[ok].sum(), rel=1e-12)
    assert np.isnan(box_mean(g, LAT, LON, (30, 60), (340, 20), skipna=False))
    g[rows] = np.nan
    assert np.isnan(box_mean(g, LAT, LON, (30, 60), (340, 20)))
