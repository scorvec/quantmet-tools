import numpy as np
import pytest

from quantmet import strat as S
from quantmet.strat import ssw_cp07

days = np.arange("2000-10-01", "2001-06-01", dtype="datetime64[D]")


def _winter(*spells, base=20.0):
    """u = base on every day of Oct 2000 - May 2001, set to each spell's value from its first to its last date."""
    u = np.full(days.size, base)
    for a, b, val in spells:
        u[(days >= np.datetime64(a)) & (days <= np.datetime64(b))] = val
    return u


def _d(*s):
    return np.array(s, "datetime64[D]")


def test_a_midwinter_reversal_is_an_onset():
    r = ssw_cp07(_winter(("2001-01-10", "2001-01-20", -5.0)), days)
    np.testing.assert_array_equal(r.onsets, _d("2001-01-10"))
    assert list(r.season) == [2001] and not r.truncated.any() and r.final_warmings.size == 0


def test_still_easterly_when_the_season_opens_is_not_an_onset():
    u = _winter(("2000-10-01", "2000-11-05", -3.0))  # summer easterlies last into November
    assert ssw_cp07(u, days).onsets.size == 0
    u = _winter(("2000-11-01", "2000-11-05", -3.0))  # westerly on 31 Oct, easterly on 1 Nov: an onset
    np.testing.assert_array_equal(ssw_cp07(u, days).onsets, _d("2000-11-01"))
    u = _winter(("2001-04-05", "2001-04-08", -3.0))  # outside the season
    assert ssw_cp07(u, days).onsets.size == 0


@pytest.mark.parametrize("gap,expected", [(19, 1), (20, 2)])
def test_twenty_westerly_days_between_events(gap, expected):
    a = np.datetime64("2001-01-05")
    second = a + 5 + gap  # first spell 5 days, then `gap` westerly days
    u = _winter((str(a), str(a + 4), -5.0), (str(second), str(second + 4), -5.0))
    r = ssw_cp07(u, days)
    assert r.onsets.size == expected and r.onsets[0] == a
    if expected == 2:
        assert r.onsets[1] == second
    # a third reversal must clear its own separation from the second one
    if expected == 2:
        u2 = u.copy()
        u2[(days >= second + 10) & (days <= second + 12)] = -1.0  # only 5 westerly days after the second spell
        assert ssw_cp07(u2, days).onsets.size == 2


def test_final_warming_rule():
    # easterly from 20 March to the end: the final warming, not an event
    r = ssw_cp07(_winter(("2001-03-20", "2001-05-31", -5.0)), days)
    assert r.onsets.size == 0
    np.testing.assert_array_equal(r.final_warmings, _d("2001-03-20"))
    # westerlies back for 9 days only before 30 April: still the final warming
    u = _winter(("2001-03-20", "2001-04-10", -5.0), ("2001-04-20", "2001-05-31", -5.0))
    assert ssw_cp07(u, days).onsets.size == 0
    # 10 westerly days ending exactly on 30 April: a midwinter warming
    u = _winter(("2001-03-20", "2001-04-20", -5.0), ("2001-05-01", "2001-05-31", -5.0))
    np.testing.assert_array_equal(ssw_cp07(u, days).onsets, _d("2001-03-20"))
    # ... and 10 days ending 1 May are too late
    u = _winter(("2001-03-20", "2001-04-21", -5.0), ("2001-05-02", "2001-05-31", -5.0))
    assert ssw_cp07(u, days).onsets.size == 0


def test_return_test_cut_off_by_the_end_of_the_record():
    u = _winter(("2001-03-15", "2001-05-31", -5.0))
    end = days <= np.datetime64("2001-03-25")
    assert ssw_cp07(u[end], days[end]).onsets.size == 0  # "drop"
    r = ssw_cp07(u[end], days[end], truncated="keep")
    np.testing.assert_array_equal(r.onsets, _d("2001-03-15"))
    assert r.truncated.tolist() == [True] and r.final_warmings.size == 0
    # a return already complete before the record ends is decided, not truncated
    u = _winter(("2001-03-15", "2001-03-20", -5.0))
    end = days <= np.datetime64("2001-04-02")
    r = ssw_cp07(u[end], days[end], truncated="keep")
    assert r.onsets.tolist() == _d("2001-03-15").tolist() and r.truncated.tolist() == [False]
    # 9 westerly days so far at the end of the record: still open
    end = days <= np.datetime64("2001-03-29")
    assert ssw_cp07(u[end], days[end], truncated="keep").truncated.tolist() == [True]


def test_missing_days_and_several_winters():
    u = _winter(("2001-01-10", "2001-01-20", -5.0))
    u[(days >= np.datetime64("2001-01-21")) & (days <= np.datetime64("2001-03-31"))] = np.nan
    u[(days >= np.datetime64("2001-04-01")) & (days <= np.datetime64("2001-04-30"))] = 5.0
    r = ssw_cp07(u, days)  # NaN breaks the westerly runs, the April return still confirms it
    np.testing.assert_array_equal(r.onsets, _d("2001-01-10"))
    u[(days >= np.datetime64("2001-04-01")) & (days <= np.datetime64("2001-04-30"))] = np.nan
    assert ssw_cp07(u, days).final_warmings.size == 1
    # gaps in the dates become NaN days; two winters, each season on its own
    days2 = np.r_[days, days + 365]
    u2 = np.r_[_winter(("2001-02-01", "2001-02-03", -1.0)), _winter(("2001-01-10", "2001-01-12", -1.0))]
    keep = np.ones(days2.size, bool)
    keep[days.size + 300 :] = False  # the second record ends in late July 2002
    r = ssw_cp07(u2[keep], days2[keep])
    np.testing.assert_array_equal(r.onsets, _d("2001-02-01", "2002-01-10"))
    assert r.season.tolist() == [2001, 2002]
    with pytest.raises(ValueError):
        ssw_cp07(u2, days2[::-1])


# ---- the vortex on a map
LAT = np.arange(90, -90.1, -1.5)
LON = np.arange(0, 360, 1.5)
EDGE = 30145.0


def _low(*lows, base=30900.0):
    """Heights with a round low (lat, lon, depth in m, radius in degrees of arc) at each place."""
    z = np.full((LAT.size, LON.size), base)
    la, lo = np.deg2rad(LAT)[:, None], np.deg2rad(LON)
    for lat, lon, depth, radius in lows:
        p, m = np.deg2rad(lat), np.deg2rad(lon)
        arc = np.arccos(np.clip(np.sin(la) * np.sin(p) + np.cos(la) * np.cos(p) * np.cos(lo - m), -1, 1))
        z = z - depth * np.exp(-((np.rad2deg(arc) / radius) ** 2))
    return z


def test_vortex_shape_of_round_lows():
    z = np.stack([_low((90, 0, 2000, 20)), _low((70, 300, 2000, 12)), _low((90, 0, 100, 20))])
    s = S.vortex_shape(z, LAT, LON, EDGE)
    np.testing.assert_allclose(s.lat[:2], [90, 70], atol=0.2)
    assert s.lon[1] == pytest.approx(300, abs=0.2)
    stretch = 1 / np.cos(np.deg2rad(20 / 2)) ** 2  # of the equal-area projection 20 degrees from the pole
    np.testing.assert_allclose(s.aspect[:2], [1.0, stretch], atol=0.005)
    # inside where 755 = 2000 exp(-(r/12)^2): a cap of known radius (off the pole, where its rim cuts across rows)
    r = np.deg2rad(12 * np.sqrt(np.log(2000 / 755)))
    assert s.area[1] == pytest.approx(2 * np.pi * S.A_EARTH**2 * (1 - np.cos(r)), rel=0.02)
    assert np.isnan(s.lat[2])
    assert s.area[2] == 0


def test_vortex_states_in_both_hemispheres_and_for_a_field_that_is_high_inside():
    split = _low((65, 80, 2200, 11), (65, 260, 2000, 11))
    z = np.stack([_low((86, 40, 2000, 20)), _low((58, 0, 2000, 14)), split, _low((90, 0, 50, 20))])
    want = [S.VORTEX_STATES.index(k) for k in ("centred", "displaced", "split", "none")]
    assert list(S.vortex_state(z, LAT, LON, EDGE, EDGE - 150)) == want
    assert list(S.vortex_state(z[:, ::-1], LAT, LON, EDGE, EDGE - 150, lat_min=-30)) == want
    assert list(S.vortex_state(-z, LAT, LON, -EDGE, -EDGE + 150, inside="above")) == want
    assert S.vortex_shape(split, LAT, LON, EDGE).aspect > 1.8
    south = S.vortex_shape(z[1][::-1], LAT, LON, EDGE, lat_min=-30)
    assert south.lat == pytest.approx(-58, abs=0.5)


def test_vortex_centres_join_over_the_date_line_and_the_pole():
    for z in (_low((65, 0, 2000, 12)), _low((90, 0, 2000, 15))):
        assert S.vortex_centres(z, LAT, LON, EDGE)[0] == 1
    cells = LAT[:-1] - 0.75  # no row on the pole itself
    bar = np.full((cells.size, LON.size), 1.0)
    bar[(cells > 60)[:, None] & (np.abs((LON + 90) % 180 - 90) < 10)] = -1.0  # a band across the pole along 0 and 180E
    assert S.vortex_centres(bar, cells, LON, 0.0)[0] == 1
    two = _low((65, 80, 2200, 11), (65, 260, 1000, 8))
    n, ratio = S.vortex_centres(two, LAT, LON, EDGE)
    assert n == (2 if ratio >= 0.25 else 1)
    assert 0 < ratio < 1
    assert S.vortex_centres(two, LAT, LON, EDGE, frac=0.01)[0] == 2
