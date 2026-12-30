"""quantmet.mountain_wave against the answers known in closed form."""

import numpy as np

from quantmet import mountain_wave as W

X = np.arange(-4096, 4096) * 1000.0
Z = np.arange(0, 20001, 100.0)


def run(u, n, a, h0=100.0, z=Z, drag=W.DRAG):
    ones = np.ones(z.size)
    return W.mountain_wave(z, u * ones, (n * ones) ** 2, ones, X, h0 / (1 + (X / a) ** 2), drag)


def test_wide():
    """A wide ridge in even air: the rise is Queney's h0 a (a cos lz - x sin lz) / (a^2 + x^2), the drag pi/4 rho N U h0^2."""
    a, u, n = 60e3, 20.0, 0.01
    got = run(u, n, a, drag=1e-7)
    lz = n / u * Z[:, None]
    want = 100 * a * (a * np.cos(lz) - X * np.sin(lz)) / (a**2 + X**2)
    want -= want.mean(axis=1, keepdims=True)  # the model leaves the mean of the terrain out
    mid = np.abs(X) < 200e3
    assert np.abs(got["rise"] - want)[:, mid].max() < 6, np.abs(got["rise"] - want)[:, mid].max()
    flux = -(got["u"] * got["w"]).sum(axis=1) * 1000
    assert np.allclose(flux[:150], np.pi / 4 * n * u * 100**2, rtol=0.05), flux[::30]


def test_narrow():
    """A ridge too narrow for the air to carry its waves: they fade with height and hold no drag."""
    x = run(20.0, 0.01, 500.0)
    wide = run(20.0, 0.01, 20e3)
    top = Z.searchsorted(10000)
    assert np.abs(x["w"][top]).max() < 0.1 * np.abs(x["w"][0]).max()
    assert np.abs(wide["w"][top]).max() > 0.6 * np.abs(wide["w"][0]).max()


def test_leak():
    """Some of a wave leaks through a layer that turns it back, less through a deeper one; a thin one may be tuned."""
    high = Z.searchsorted(14000)
    got = []
    for deep in (0, 6000, 9000):
        n = np.where((Z > 4000) & (4000 + deep > Z), 0.003, 0.012)
        got.append(np.abs(run(20.0, n, 3000.0)["w"][high]).max())
    assert got[0] > got[1] > got[2] > 0.02 * got[0], got
