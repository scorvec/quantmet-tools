import numpy as np
import pytest

from quantmet import stats as S


def _pvals(seed=0):
    rng = np.random.default_rng(seed)
    p = np.concatenate([rng.uniform(size=180), rng.uniform(0, 0.004, size=20)])
    p = p.reshape(10, 20)
    p[3, 4] = np.nan
    p[7, 1] = np.nan
    return p


def test_bh_matches_scipy():
    sst = pytest.importorskip("scipy.stats")
    if not hasattr(sst, "false_discovery_control"):
        pytest.skip("scipy < 1.11 has no false_discovery_control")
    for seed in range(5):
        p = _pvals(seed)
        ok = np.isfinite(p)
        ref = sst.false_discovery_control(p[ok], method="bh")
        adj = S.fdr_adjust(p)
        np.testing.assert_allclose(adj[ok], ref, rtol=1e-12)
        assert np.isnan(adj[~ok]).all()
        for alpha in (0.05, 0.10):
            np.testing.assert_array_equal(S.benjamini_hochberg(p, alpha)[ok], ref <= alpha)
            assert not S.benjamini_hochberg(p, alpha)[~ok].any()


def test_bh_edge_cases():
    assert not S.benjamini_hochberg(np.array([np.nan, np.nan])).any()
    assert not S.benjamini_hochberg(np.array([0.5, 0.9])).any()
    np.testing.assert_array_equal(S.benjamini_hochberg(np.array([0.01, 0.02, 0.03]), 0.1), [True] * 3)


def _ar1(n, rho, rng, sd=1.0):
    e = rng.normal(scale=sd, size=n)
    x = np.empty(n)
    x[0] = e[0] / np.sqrt(1 - rho**2)
    for i in range(1, n):
        x[i] = rho * x[i - 1] + e[i]
    return x


def test_prais_winsten_recovers_trend_and_rho():
    rng = np.random.default_rng(42)
    n, rho, slope = 3000, 0.7, 0.002
    t = np.arange(n, dtype=float)
    y = 1.0 + slope * t + _ar1(n, rho, rng)
    X = np.column_stack([np.ones(n), t])
    r = S.prais_winsten(y, X)
    assert abs(r.rho[0] - rho) < 0.04
    assert abs(r.beta[1] - slope) < 3 * r.se[1]
    ols_se = np.sqrt(np.var(y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) / np.sum((t - t.mean()) ** 2))
    assert r.se[1] > 1.8 * ols_se  # OLS understates it ~ sqrt((1+rho)/(1-rho))


def test_prais_winsten_segments_and_many_series():
    rng = np.random.default_rng(7)
    n = 2400
    t = np.arange(n, dtype=float)
    Y = np.column_stack([0.001 * t + _ar1(n, 0.6, rng), -0.003 * t + _ar1(n, 0.3, rng)])
    keep = np.ones(n, bool)
    keep[800:900] = False  # an excluded window
    X = np.column_stack([np.ones(n), t])
    r = S.prais_winsten(Y[keep], X[keep], S.segment_starts(keep))
    assert r.beta.shape == (2, 2) and r.dof == keep.sum() - 2
    np.testing.assert_allclose(r.rho, [0.6, 0.3], atol=0.06)
    assert abs(r.beta[1, 0] - 0.001) < 3 * r.se[1, 0] and abs(r.beta[1, 1] + 0.003) < 3 * r.se[1, 1]
    st = S.segment_starts(keep)
    assert st.sum() == 2 and st[800]


def test_acf_inflation_bartlett():
    rng = np.random.default_rng(3)
    white = rng.normal(size=(20000, 2))
    np.testing.assert_allclose(S.acf_inflation(white), 1.0, atol=0.1)
    x = _ar1(40000, 0.5, rng)
    k = np.arange(1, 11)
    expect = 1 + 2 * np.sum((1 - k / 11) * 0.5**k)
    np.testing.assert_allclose(S.acf_inflation(x), expect, rtol=0.05)
    # an oscillating series: Bartlett stays near 1 where AR(1) from rho_1 would not
    tt = np.arange(40000)
    osc = np.cos(2 * np.pi * tt / 6.0) + 0.8 * rng.normal(size=tt.size)
    infl = S.acf_inflation(osc)
    r1 = np.corrcoef(osc[1:], osc[:-1])[0, 1]
    assert infl < (1 + r1) / (1 - r1) or r1 < 0
    # gaps: rows on a daily grid
    times = np.datetime64("2026-01-01") + np.r_[np.arange(100), np.arange(110, 300)]
    val = S.acf_inflation(rng.normal(size=times.size), times=times)
    assert 0.5 < float(val) < 1.5


def test_acf_inflation_lags_are_calendar_days_across_29_february():
    rng = np.random.default_rng(5)
    x = _ar1(60, 0.7, rng)[:, None]
    leap = np.arange("2024-02-01", "2024-04-01", dtype="datetime64[D]")  # 60 days through 29 Feb
    np.testing.assert_allclose(S.acf_inflation(x, times=leap), S.acf_inflation(x))
    # a series with 29 Feb dropped (a no-leap calendar written on real dates) leaves a one-day gap, not a shifted lag
    drop = leap != np.datetime64("2024-02-29")
    gapped = x.copy()
    gapped[~drop] = np.nan
    np.testing.assert_allclose(S.acf_inflation(x[drop], times=leap[drop]), S.acf_inflation(gapped))


def test_acf_inflation_empty_series_and_duplicate_days():
    """Before 0.4.6 an all-NaN series gave an inflation of 1 and a repeated day silently replaced the earlier row."""
    rng = np.random.default_rng(6)
    x = rng.normal(size=(50, 2))
    x[:, 1] = np.nan
    out = S.acf_inflation(x)
    assert np.isfinite(out[0]) and np.isnan(out[1])
    np.testing.assert_allclose(out[0], S.acf_inflation(x[:, 0]))
    times = np.datetime64("2026-01-01") + np.arange(50)
    times[10] = times[9]
    with pytest.raises(ValueError, match="duplicate"):
        S.acf_inflation(x[:, 0], times=times)


def test_event_bootstrap():
    rng = np.random.default_rng(11)
    ne, L = 60, 5
    ev_means = rng.normal(size=ne)
    X = np.repeat(ev_means, L)[:, None] + 0.0 * rng.normal(size=(ne * L, 1))
    events = np.repeat(np.arange(ne), L)
    mean, se = S.event_bootstrap(X, events, nboot=4000, rng=1)
    np.testing.assert_allclose(mean[0], ev_means.mean(), rtol=1e-12)
    np.testing.assert_allclose(se[0], ev_means.std() / np.sqrt(ne), rtol=0.1)
    # a day bootstrap would understate it by ~sqrt(L)
    day_se = np.std([X[rng.integers(0, ne * L, ne * L)].mean() for _ in range(2000)])
    assert se[0] > 1.8 * day_se
    m1, s1 = S.event_bootstrap(np.ones((4, 2)), np.zeros(4), nboot=10)
    assert np.isnan(s1).all() and (m1 == 1).all()


def test_event_bootstrap_drops_inactive_rows():
    """label_events marks inactive steps -1; before 0.4.6 those rows were averaged in and resampled as one event."""
    key = np.array([1, 1, 1, 0, 0, 0, 0, 0, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0])
    act = key > 0
    ev = S.label_events(key, act)
    X = np.where(act, 5.0, 0.0)[:, None] + np.arange(18.0)[:, None] * act[:, None]
    m_all, _, b_all = S.event_bootstrap(X, ev, nboot=200, rng=0, return_samples=True)
    m_act, _, b_act = S.event_bootstrap(X[act], ev[act], nboot=200, rng=0, return_samples=True)
    np.testing.assert_array_equal(m_all, m_act)
    np.testing.assert_array_equal(b_all, b_act)
    assert m_all[0] == X[act].mean()
    m, se = S.event_bootstrap(np.ones((3, 1)), np.array([-1, -1, 0]))
    assert m[0] == 1.0 and np.isnan(se[0])  # one event left


def test_label_events():
    key = np.array([1, 1, 2, 2, 2, 3, 3, 1])
    act = np.array([1, 1, 1, 0, 1, 1, 1, 1], bool)
    np.testing.assert_array_equal(S.label_events(key, act), [0, 0, 1, -1, 2, 3, 3, 4])


def test_partial_corr_test():
    rng = np.random.default_rng(5)
    n = 60
    z = rng.normal(size=n)
    x = z + 0.5 * rng.normal(size=n)
    y_null = 2 * z + rng.normal(size=n)  # related to x only through z
    y_alt = 2 * z + 0.8 * (x - z) + 0.5 * rng.normal(size=n)
    null = S.partial_corr_test(x, y_null, [z], nperm=1999, nboot=499, rng=0)
    alt = S.partial_corr_test(x, y_alt, [z], nperm=999, nboot=499, rng=0)
    assert alt["p_perm"] < 0.01 and alt["ci"][0] > 0 and alt["dR2"] > 0
    assert abs(null["p_perm"] - null["p_F"]) < 0.03  # permutation agrees with the exact F test
    assert abs(null["r"]) < abs(alt["r"])


def test_partial_corr_test_size():
    rng = np.random.default_rng(8)
    rej = 0
    nsim = 200
    for _ in range(nsim):
        z = rng.normal(size=30)
        x = z + 0.7 * rng.normal(size=30)
        y = 1.5 * z + rng.normal(size=30)
        rej += S.partial_corr_test(x, y, [z], nperm=199, nboot=10, rng=rng)["p_perm"] <= 0.05
    assert 0.015 <= rej / nsim <= 0.095


def test_compare_r_and_auc():
    rng = np.random.default_rng(9)
    y = rng.normal(size=200)
    res = S.compare_r(y + 0.5 * rng.normal(size=200), rng.normal(size=200), y, nboot=999, rng=0)
    assert res["diff_abs_r"] > 0.5 and res["p_not_better"] < 0.01 and res["ci"][0] > 0
    lab = np.r_[np.zeros(50), np.ones(50)]
    assert S.auc(np.arange(100), lab) == 1.0
    assert S.auc(-np.arange(100), lab) == 0.0
    sc = rng.normal(size=100) + lab
    brute = np.mean([(a > b) + 0.5 * (a == b) for a in sc[lab == 1] for b in sc[lab == 0]])
    np.testing.assert_allclose(S.auc(sc, lab), brute)
    np.testing.assert_allclose(S.auc(np.r_[1, 1, 2, 2], np.r_[0, 1, 0, 1]), 0.5)


# --------------------------------------------------------------------------
# 0.4.6 additions
# --------------------------------------------------------------------------
def test_bh_cut_is_the_benjamini_hochberg_threshold():
    for seed in range(5):
        p = _pvals(seed)
        for alpha in (0.05, 0.10):
            cut = S.bh_cut(p, alpha)
            np.testing.assert_array_equal(S.benjamini_hochberg(p, alpha), np.isfinite(p) & (p <= cut))
            if np.isfinite(cut):
                assert cut in p and np.nanmax(S.fdr_adjust(p)[p <= cut]) <= alpha
    assert np.isnan(S.bh_cut([0.5, 0.9])) and np.isnan(S.bh_cut([np.nan]))
    assert S.bh_cut([0.01, 0.02, 0.03, np.nan], 0.1) == 0.03


def test_block_bootstrap_indices():
    idx = S.block_bootstrap_indices(10, 3, 500, rng=0)
    assert idx.shape == (500, 10) and idx.min() >= 0 and idx.max() <= 9
    d = np.diff(idx, axis=1) % 10
    assert ((d == 1).sum(1) >= 6).all()  # 4 blocks of 3: at least 6 of the 9 steps are within a block
    np.testing.assert_allclose(np.bincount(idx.ravel(), minlength=10) / idx.size, 0.1, atol=0.01)  # circular: even
    mb = S.block_bootstrap_indices(10, 3, 2000, rng=0, circular=False)
    assert mb.max() <= 9 and np.bincount(mb.ravel(), minlength=10)[0] < np.bincount(mb.ravel(), minlength=10)[5]
    # block longer than the series: clipped to n
    np.testing.assert_array_equal(
        S.block_bootstrap_indices(4, 10, 3, rng=0, circular=False), np.tile(np.arange(4), (3, 1))
    )
    rot = S.block_bootstrap_indices(4, 10, 3, rng=0)
    assert all(((r - r[0]) % 4 == np.arange(4)).all() for r in rot)
    np.testing.assert_array_equal(
        S.block_bootstrap_indices(5, 1, 7, rng=1), np.random.default_rng(1).integers(0, 5, (7, 5))
    )


def test_ar1_neff_forms():
    rng = np.random.default_rng(8)
    x = _ar1(20000, 0.7, rng)
    y = _ar1(20000, 0.5, rng)
    n = x.size
    assert S.ar1_neff(x) == pytest.approx(n * (1 - 0.49) / (1 + 0.49), rel=0.03)
    assert S.ar1_neff(x, kind="mean") == pytest.approx(n * 0.3 / 1.7, rel=0.05)
    assert S.ar1_neff(x, y) == pytest.approx(n * (1 - 0.35) / (1 + 0.35), rel=0.03)
    assert S.ar1_neff(_ar1(20000, 0.97, rng), kind="mean") == pytest.approx(n * 0.1 / 1.9, rel=0.01)  # clipped
    assert S.ar1_neff(_ar1(20000, -0.5, rng)) == n  # negative r clipped to 0
    xn = x.copy()
    xn[::10] = np.nan
    assert S.ar1_neff(xn) == pytest.approx(0.9 * S.ar1_neff(x), rel=0.03)
    assert np.isnan(S.ar1_neff([1.0, np.nan]))
    with pytest.raises(ValueError):
        S.ar1_neff(x, y, kind="mean")


def test_ttest_neff_size_on_persistent_noise():
    """On AR(1) noise with r = 0.7 a plain t-test rejects a true zero mean far too often; with n_eff for the mean it
    holds its level."""
    from scipy import stats

    rng = np.random.default_rng(9)
    rej = naive = 0
    for _ in range(400):
        x = _ar1(200, 0.7, rng)
        rej += S.ttest_neff(x)["p"] < 0.05
        naive += stats.ttest_1samp(x, 0.0).pvalue < 0.05
    assert rej / 400 < 0.09 and naive / 400 > 0.25
    x = rng.normal(size=300)
    r = S.ttest_neff(x, clip=(0.0, 0.0))  # no autocorrelation allowed: the ordinary one-sample t-test
    ref = stats.ttest_1samp(x, 0.0)
    assert r["t"] == pytest.approx(ref.statistic) and r["p"] == pytest.approx(ref.pvalue) and r["neff"] == 300
    y = rng.normal(0.5, 2.0, size=150)
    r2 = S.ttest_neff(x, y, clip=(0.0, 0.0))
    ref2 = stats.ttest_ind(x, y, equal_var=False)
    assert r2["t"] == pytest.approx(ref2.statistic) and r2["p"] == pytest.approx(ref2.pvalue)
    assert S.ttest_neff(x, df="n-1", clip=(0.0, 0.0))["df"] == 299
    with pytest.raises(ValueError):
        S.ttest_neff(x, df="n")


def test_welch_satterthwaite_matches_scipy_and_undefined_is_nan():
    from scipy import stats

    rng = np.random.default_rng(10)
    a, b = rng.normal(0, 1, 30), rng.normal(0.4, 3, 12)
    t, df, p = S.welch_satterthwaite(a.mean() - b.mean(), (a.var(ddof=1), b.var(ddof=1)), (a.size, b.size))
    ref = stats.ttest_ind(a, b, equal_var=False)
    assert t == pytest.approx(ref.statistic) and p == pytest.approx(ref.pvalue)
    assert df == pytest.approx(ref.df)
    t, df, p = S.welch_satterthwaite(1.0, (0.0, 0.0), (5, 5))  # zero variance: undefined, never p = 1
    assert np.isnan(df) and np.isnan(p)
    _, df, p = S.welch_satterthwaite(np.array([0.5, 0.5]), (np.array([1.0, 1.0]), 1.0), (np.array([10, 1]), 10))
    assert np.isfinite(p[0]) and np.isnan(p[1]) and np.isnan(df[1])  # n = 1 has no variance estimate


def test_sign_test_and_threshold():
    from scipy.stats import binomtest

    x = np.array([1.0, 2, 3, -1, 4, 5, 0, 0, 0, np.nan, 6, 7])
    r = S.sign_test(x)
    assert (r.k, r.n) == (7, 8) and r.p == pytest.approx(binomtest(7, 8).pvalue)
    h = S.sign_test(x, zeros="half")
    assert (h.k, h.n) == (8, 10) and h.p == pytest.approx(binomtest(8, 10).pvalue)
    g = S.sign_test(x, zeros="negative")
    assert (g.k, g.n) == (7, 11) and g.p == pytest.approx(binomtest(7, 11).pvalue)
    m = np.random.default_rng(3).normal(size=(5, 4, 20))
    rr = S.sign_test(m, axis=-1)
    assert rr.p.shape == (5, 4)
    assert rr.p[2, 1] == pytest.approx(binomtest(int((m[2, 1] > 0).sum()), 20).pvalue)
    assert np.isnan(S.sign_test(np.zeros(4)).p)
    assert S.sign_test_k(20, 0.05) == 15 and S.sign_test_k(5, 0.05) == 6 and S.sign_test_k(6, 0.05) == 6
    for n in range(1, 60):
        k = S.sign_test_k(n, 0.10)
        if k <= n:
            assert S.sign_test(np.r_[np.ones(k), -np.ones(n - k)]).p <= 0.10
            assert S.sign_test(np.r_[np.ones(k - 1), -np.ones(n - k + 1)]).p > 0.10
    np.testing.assert_array_equal(S.sign_test_k(np.array([20, 5]), 0.05), [15, 6])


def test_auc_one_class_is_nan():
    assert np.isnan(S.auc([0.1, 0.5, 0.9], [1, 1, 1])) and np.isnan(S.auc([0.1, 0.5], [0, 0]))


def _ar1_maps(rng, n, points, rho):
    e = rng.normal(size=(n, points))
    x = np.empty_like(e)
    x[0] = e[0]
    for i in range(1, n):
        x[i] = rho * x[i - 1] + np.sqrt(1 - rho**2) * e[i]
    return x


def test_field_mean_test_equals_the_t_test_without_autocorrelation():
    from scipy.stats import ttest_1samp

    x = np.random.default_rng(3).normal(0.2, 1, (25, 4, 6))
    r = S.field_mean_test(x, rho=0.0)
    np.testing.assert_allclose(r.p, ttest_1samp(x, 0.0).pvalue)
    np.testing.assert_allclose(r.mean, x.mean(0))
    np.testing.assert_allclose(S.field_mean_test(np.moveaxis(x, 0, -1), axis=-1, rho=0.0).p, r.p)


def test_field_mean_test_holds_its_level_on_persistent_noise():
    rng = np.random.default_rng(4)
    x = _ar1_maps(rng, 40, 6000, 0.6)
    r = S.field_mean_test(x)
    assert abs(r.rho - 0.6) < 0.06
    assert (r.p < 0.05).mean() < 0.06
    assert (S.field_mean_test(x, df="n-1").p <= r.p).all()
    assert (S.field_mean_test(x, rho=0.0).p < 0.05).mean() > 0.25  # what ignoring the persistence costs
    assert not r.significant(0.05).any()
    x[:, :300] += 2.0
    sig = S.field_mean_test(x).significant(0.05)
    assert sig[:300].mean() > 0.9
    assert sig[300:].mean() < 0.01


def test_field_mean_test_gaps_short_and_constant_series():
    x = np.random.default_rng(5).normal(1, 1, (30, 4))
    x[5:, 1] = np.nan
    x[:, 2] = 3.0
    x[7, 0] = np.nan
    r = S.field_mean_test(x)
    assert list(r.n) == [29, 5, 30, 30]
    assert np.isfinite(r.p[[0, 3]]).all()
    assert np.isnan(r.p[[1, 2]]).all()
    assert np.isnan(r.mean[1])
    assert r.mean[2] == 3.0
    assert np.isnan(S.field_mean_test(np.full((20, 3), np.nan)).p).all()
