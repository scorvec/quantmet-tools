import numpy as np
import pytest

from quantmet.mjo import rmm_phase, rmm_project


def test_phase_octant_edges():
    pts = {
        (-1.0, 0.0): 1,  # 180 deg = -180: phase 1
        (-1.0, -1.0): 2,  # -135
        (0.0, -1.0): 3,  # -90
        (1.0, -1.0): 4,  # -45
        (1.0, 0.0): 5,  # 0
        (1.0, 1.0): 6,  # 45
        (0.0, 1.0): 7,  # 90
        (-1.0, 1.0): 8,  # 135
    }
    for (x, y), k in pts.items():
        assert rmm_phase(2 * x, 2 * y) == k, (x, y)
    assert rmm_phase(-2.0, -0.0) == 1  # -180 exactly
    # interiors: the phase changes every 45 degrees from -180
    ang = np.deg2rad(-180 + 22.5 + 45 * np.arange(8))
    np.testing.assert_array_equal(rmm_phase(2 * np.cos(ang), 2 * np.sin(ang)), np.arange(1, 9))
    # just either side of an edge
    eps = 1e-12
    assert rmm_phase(2.0, eps) == 5 and rmm_phase(2.0, -eps) == 4
    assert rmm_phase(-2.0, eps) == 8 and rmm_phase(-2.0, -eps) == 1


def test_phase_below_threshold():
    np.testing.assert_array_equal(rmm_phase([0.5, 1.5, np.nan, 0.0], [0.5, 0.0, 1.0, 0.0]), [0, 5, 0, 0])
    out = rmm_phase([0.5, 1.5], [0.5, 0.0], below=np.nan)
    assert np.isnan(out[0]) and out[1] == 5.0
    assert rmm_phase(0.0, 0.0, min_amp=0.0) == 0
    assert rmm_phase(1.0, 0.0) == 5  # amplitude exactly 1 counts


def test_projection_recovers_known_pcs():
    rng = np.random.default_rng(0)
    nlon, nt = 36, 50
    e = np.linalg.qr(rng.normal(size=(3 * nlon, 2)))[0].T  # two orthonormal combined EOFs
    pcs = rng.normal(size=(nt, 2))
    norms = (15.0, 1.8, 4.5)
    x = pcs @ e
    olr, u850, u200 = (x[:, k * nlon : (k + 1) * nlon] * n for k, n in enumerate(norms))
    r1, r2 = rmm_project(olr, u850, u200, e, norms)
    np.testing.assert_allclose(np.c_[r1, r2], pcs, atol=1e-12)
    r1n, r2n = rmm_project(olr, u850, u200, e, norms, pc_norm=(2.0, 4.0))
    np.testing.assert_allclose(np.c_[r1n, r2n], pcs / [2.0, 4.0], atol=1e-12)
    # (time, lat, lon) fields with lat: cos-weighted band mean first
    lat = np.array([-10.0, 0.0, 10.0])
    stack = [np.repeat(f[:, None, :], 3, axis=1) for f in (olr, u850, u200)]
    r1b, _ = rmm_project(*stack, e, norms, lat=lat)
    np.testing.assert_allclose(r1b, pcs[:, 0], atol=1e-12)
    with pytest.raises(ValueError):
        rmm_project(olr, u850, u200, e[:, :-1], norms)
