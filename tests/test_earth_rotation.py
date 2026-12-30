import numpy as np
import pytest

from quantmet import earth_rotation as E


def test_aam_to_lod_reference_values():
    assert E.aam_to_lod(1e25) == pytest.approx(0.166, abs=5e-4)
    assert E.aam_to_lod(0.0, 1e25) == pytest.approx(0.1257, abs=5e-4)


def test_mjd():
    assert E.mjd("2000-01-01T12:00") == 51544.5
    np.testing.assert_array_equal(E.mjd(["1970-01-01", "1970-01-02"]), [40587, 40588])


def test_tidal_lod_is_minus_the_rate_of_tidal_ut1():
    """The model's two tables were computed separately: dLOD must equal -86400 s x d(dUT1)/dt, here per day."""
    t = 60000 + np.arange(0, 400, 0.05)
    dut, dlod = E.zonal_tides(t)
    rate = -np.gradient(dut, t) * 1e3
    assert np.abs(rate - dlod)[2:-2].max() < 2e-3  # ms
    assert 0.3 < np.ptp(dlod) / 2 < 1.5  # a few tenths of a ms


def test_length_of_day_recovers_a_known_rate_through_a_leap_second_and_the_tides():
    d = np.arange(57700.0, 57900.0)
    slow = 1.5e-3  # s a day: LOD 1.5 ms
    ut = 0.3 - slow * (d - d[0]) + E.zonal_tides(d)[0]
    ut[100:] += 1.0
    lod = E.length_of_day(d, ut)
    assert np.isnan(lod[[0, -1]]).all()
    np.testing.assert_allclose(lod[1:-1], 1.5, atol=1e-6)
    assert np.std(E.length_of_day(d, ut, tides=False)[1:-1]) > 0.2
    with pytest.raises(ValueError, match="consecutive"):
        E.length_of_day(d[::2], ut[::2])
