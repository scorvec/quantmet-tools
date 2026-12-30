import numpy as np
import pytest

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
