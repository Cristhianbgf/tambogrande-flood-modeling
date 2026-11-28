"""Tests of the forecast module: no future information, non-overlapping split, persistence skill,
relative levels, rain handling, conformal calibration and event onsets."""
import numpy as np
import pandas as pd

from tambogrande_flood import forecast as fc


def synthetic(n=24 * 120, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-12-01", periods=n, freq="h")
    level = pd.DataFrame({fc.GAUGE: 2 + np.cumsum(rng.normal(0, 0.05, n)),
                          "UP1": 3 + np.cumsum(rng.normal(0, 0.05, n))}, index=idx)
    rain = pd.DataFrame({"R1": rng.gamma(0.3, 1.0, n), "R2": rng.gamma(0.3, 1.0, n),
                         "R3": rng.gamma(0.3, 1.0, n)}, index=idx)
    level.iloc[500:520] = np.nan   # a gap must stay a gap
    return level, rain


def test_features_do_not_use_future_data():
    level, rain = synthetic()
    lags = {"UP1": 7}
    base = fc.build_features(level, rain, lags)
    t0 = level.index[2000]
    marker_l, marker_r = level.copy(), rain.copy()
    marker_l.loc[marker_l.index > t0] = 1e6     # a marker only in the future
    marker_r.loc[marker_r.index > t0] = 1e6
    pert = fc.build_features(marker_l, marker_r, lags)
    past = base.index <= t0
    pd.testing.assert_frame_equal(base[past], pert[past])
    assert not np.allclose(base[~past].fillna(0).to_numpy(), pert[~past].fillna(0).to_numpy())  # marker is visible later


def test_features_do_not_fill_gaps():
    level, rain = synthetic()
    X = fc.build_features(level, rain, {"UP1": 7})
    assert X["h"].iloc[500:520].isna().all()
    assert X["dh_1h"].iloc[500:521].isna().all()          # change needs both ends observed
    assert X["dh_6h"].iloc[500:526].isna().all()


def test_target_is_future_minus_now():
    level, _ = synthetic()
    h = level[fc.GAUGE]
    y = fc.make_target(h, 6)
    i = 100
    assert np.isclose(y.iloc[i], h.iloc[i + 6] - h.iloc[i])
    assert y.iloc[-6:].isna().all()


def test_split_periods_do_not_overlap():
    idx = pd.date_range("2015-01-01", "2025-12-31 23:00", freq="h")
    for H in (6, 12):
        m = fc.split_masks(idx, H)
        assert not (m["development"] & m["test"]).any()
        # targets stay inside the period of their origin
        t_end = idx + pd.Timedelta(hours=H)
        assert t_end[m["development"]].max() < pd.Timestamp("2022-01-01")
        assert idx[m["test"]].min() >= pd.Timestamp("2023-01-01")


def test_cv_blocks_never_mix_origin_and_target():
    idx = pd.date_range("2015-01-01", "2025-12-31 23:00", freq="h")
    for H in (6, 12):
        masks = {k: fc.split_masks(idx, H, {"b": v})["b"] for k, v in fc.DEFAULT_BLOCKS.items()}
        t_end = idx + pd.Timedelta(hours=H)
        for k, (y0, y1) in fc.DEFAULT_BLOCKS.items():
            m = masks[k]
            lo, hi = pd.Timestamp(f"{y0}-01-01"), pd.Timestamp(f"{y1 + 1}-01-01")
            assert ((idx[m] >= lo) & (idx[m] < hi) & (t_end[m] >= lo) & (t_end[m] < hi)).all()
        stack = np.vstack(list(masks.values()))
        assert stack.sum(axis=0).max() == 1                           # no row in two blocks
        edge = pd.Timestamp("2017-01-01") - pd.Timedelta(hours=1)     # last hour of 2016: target in 2017
        assert not any(m[idx.get_loc(edge)] for m in masks.values())
        dev = fc.split_masks(idx, H)["development"]
        assert dev[idx.get_loc(edge)] and stack.sum(axis=0)[dev].min() == 0   # boundary rows stay in development only


def test_persistence_has_zero_skill():
    rng = np.random.default_rng(1)
    obs = rng.normal(2, 1, 500)
    pers = obs + rng.normal(0, 0.2, 500)
    assert fc.skill_vs_persistence(obs, pers, pers) == 0.0
    assert fc.level_metrics(obs, pers, pers)["skill"] == 0.0
    perfect = fc.skill_vs_persistence(obs, obs, pers)
    assert perfect == 1.0


def test_nse_kge_perfect():
    x = np.linspace(0, 5, 50)
    assert fc.nse(x, x) == 1.0
    assert abs(fc.kge(x, x) - 1.0) < 1e-12


# ---------------------------------------------------------------- second round
def test_tau_zero_gets_no_lag_features():
    level, rain = synthetic()
    X = fc.build_features(level, rain, {"UP1": 0})
    assert not [c for c in X.columns if "_lag" in c]
    assert "uUP1_h" in X.columns and "uUP1_dh_1h" in X.columns      # level and changes at t remain
    X7 = fc.build_features(level, rain, {"UP1": 7})
    assert {"uUP1_h_lag4", "uUP1_h_lag7", "uUP1_h_lag10"} <= set(X7.columns)
    X2 = fc.build_features(level, rain, {"UP1": 2})                  # max(tau-3, 0) = 0 is skipped
    assert "uUP1_h_lag0" not in X2.columns and "uUP1_h_lag2" in X2.columns


def test_relative_level_is_causal_and_correct():
    level, rain = synthetic()
    X = fc.build_features(level, rain, {"UP1": 7})
    h = level[fc.GAUGE]
    i = 2000
    expect = h.iloc[i] - h.iloc[i - 719: i + 1].min()
    assert np.isclose(X["h_rel"].iloc[i], expect)
    assert X["h_rel"].iloc[:71].isna().all()                          # min_periods = 72
    t0 = level.index[i]
    pert = level.copy()
    pert.loc[pert.index > t0] = -50.0                                 # a future dip must not change the past
    Xp = fc.build_features(pert, rain, {"UP1": 7})
    cols = [c for c in X.columns if c.endswith("rel") or "_hrel" in c]
    assert cols
    pd.testing.assert_frame_equal(X.loc[:t0, cols], Xp.loc[:t0, cols])
    assert set(fc.absolute_level_columns(X.columns)) == {"h", "uUP1_h", "uUP1_h_lag4", "uUP1_h_lag7", "uUP1_h_lag10"}


def test_basin_rain_needs_three_stations():
    idx = pd.date_range("2023-01-01", periods=4, freq="h")
    rain = pd.DataFrame({"a": [1.0, 1, 1, np.nan], "b": [1.0, 1, np.nan, np.nan], "c": [1.0, np.nan, np.nan, np.nan]}, index=idx)
    br = fc.basin_rain(rain)
    assert br["rain_mean"].notna().tolist() == [True, False, False, False]
    assert br["rain_n"].tolist() == [3, 2, 1, 0]


def test_rescaled_antecedent_sum_with_gaps():
    n = 24 * 40
    idx = pd.date_range("2023-01-01", periods=n, freq="h")
    rain = pd.DataFrame({k: np.ones(n) for k in "abc"}, index=idx)
    level = pd.DataFrame({fc.GAUGE: np.linspace(1, 2, n)}, index=idx)
    rain.iloc[100:130] = np.nan                                       # 30 h gap, under 20 % of 168 h
    X = fc.build_features(level, rain, {})
    assert np.isclose(X["rain_7d"].iloc[200], 168.0)                  # 1 mm/h over a 168 h window
    assert np.isclose(X["rain_7d"].iloc[190], 168.0)                  # window holds the gap and is rescaled
    assert np.isclose(X["rain_30d"].iloc[n - 1], 720.0)
    rain.iloc[300:500] = np.nan                                       # 200 h gap: coverage below 80 % of 7 d
    X = fc.build_features(level, rain, {})
    assert np.isnan(X["rain_7d"].iloc[450])
    assert np.isnan(X["rain_3h"].iloc[400])                           # short windows need every hour


def test_rain_shift_is_applied():
    level, rain = synthetic()
    X0 = fc.build_features(level, rain, {"UP1": 7}, rain_shift_h=0)
    X1 = fc.build_features(level, rain, {"UP1": 7}, rain_shift_h=1)
    for c in ("rain_3h", "rain_24h", "rain_7d", "rain_n"):
        pd.testing.assert_series_equal(X1[c].iloc[1:], X0[c].shift(1).iloc[1:])
    assert X1["rain_3h"].isna().iloc[0]
    assert not np.allclose(X1["rain_3h"].fillna(0), X0["rain_3h"].fillna(0))
    pd.testing.assert_series_equal(X1["h"], X0["h"])                  # levels are not shifted


def test_rain_shift_rule():
    mk = lambda a, b, c: pd.DataFrame({"offset_h": [-1, 0, 1], "correlation": [a, b, c], "n": 100})
    assert fc.choose_rain_shift(mk(0.5, 0.80, 0.70)) == 0
    assert fc.choose_rain_shift(mk(0.5, 0.70, 0.80)) == 1             # clearly the next hour
    assert fc.choose_rain_shift(mk(0.5, 0.770, 0.773)) == 1           # ambiguous, best is not (t-1, t]
    assert fc.choose_rain_shift(mk(0.5, 0.775, 0.770)) == 0           # best is (t-1, t]


def test_imerg_hourly_windows():
    t = pd.date_range("2023-03-01 00:00", periods=12, freq="30min")
    imerg = pd.DataFrame({"time_local": t, "depth_mm": np.arange(12, dtype=float)})
    s0 = fc.imerg_hourly(imerg, 0)       # (t-1, t] = half hours starting t-1h and t-30min
    assert s0.loc[pd.Timestamp("2023-03-01 02:00")] == 2.0 + 3.0
    s1 = fc.imerg_hourly(imerg, 1)       # (t, t+1]
    assert s1.loc[pd.Timestamp("2023-03-01 02:00")] == 4.0 + 5.0


def test_cqr_reaches_nominal_coverage():
    rng = np.random.default_rng(3)

    def draw(n):
        x = rng.uniform(-1, 1, n)
        sd = np.where(x > 0, 1.0, 0.2)                                # heteroscedastic, group by sign of x
        y = rng.normal(0, sd)
        lo, hi = np.full(n, -0.15), np.full(n, 0.15)                  # intervals that are far too narrow
        return x, y, lo, hi

    xc, yc, loc_, hic = draw(4000)
    edges = fc.mondrian_edges(xc, [0.0], 50)
    assert edges == [0.0]
    g = fc.mondrian_group(xc, edges)
    corr = fc.cqr_corrections(loc_, hic, yc, g, 2, alpha=0.2)
    xt, yt, lot, hit = draw(20000)
    gt = fc.mondrian_group(xt, edges)
    raw = np.mean((yt >= lot) & (yt <= hit))
    lo2, hi2 = fc.cqr_apply(lot, hit, gt, corr)
    cov = np.mean((yt >= lo2) & (yt <= hi2))
    assert raw < 0.4 and abs(cov - 0.8) < 0.02
    for k in (0, 1):                                                  # also inside each group
        m = gt == k
        assert abs(np.mean((yt[m] >= lo2[m]) & (yt[m] <= hi2[m])) - 0.8) < 0.03


def test_mondrian_bins_merge_small_groups():
    x = np.concatenate([np.full(200, -1.0), np.full(10, 0.1), np.full(200, 1.0)])
    assert fc.mondrian_edges(x, [0.05, 0.30], 50) == [0.30]           # the 10-row bin is merged with a neighbour
    assert fc.mondrian_edges(x, [0.05, 0.30], 5) == [0.05, 0.30]


def test_onset_metric_on_hand_built_series():
    idx = pd.date_range("2023-03-01", periods=200, freq="h")
    v = np.full(200, 1.0)
    v[10:20] = 5.0      # crossing at 10
    v[40:45] = 5.0      # crossing at 40, only 30 h after the first: dropped (< 48 h apart)
    v[100:110] = 5.0    # crossing at 100
    v[150] = np.nan
    v[151:160] = 5.0    # hour 150 is missing, so 151 has no observed previous hour: not a crossing
    h = pd.Series(v, index=idx)
    cross = fc.onset_crossings(h, 3.0)
    assert list(cross) == [idx[10], idx[100]]
    pred = pd.Series(1.0, index=idx)
    pred[idx[10]] = 4.0                                               # warned at the first crossing only
    res = fc.onset_pod(cross, pred, 3.0)
    assert res == {"n_crossings": 2, "n_crossings_with_forecast": 2, "onset_POD": 0.5}
    persistence = h.shift(6)                                          # persistence at H = 6: h(T-6)
    assert fc.onset_pod(cross, persistence, 3.0)["onset_POD"] == 0.0
    res = fc.onset_pod(cross, pred.drop(idx[100]), 3.0)               # no forecast valid at the second crossing
    assert res["n_crossings"] == 2 and res["n_crossings_with_forecast"] == 1 and res["onset_POD"] == 1.0
