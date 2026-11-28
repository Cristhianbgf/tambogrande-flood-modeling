"""Tests of revision 2 pieces: Linear Reservoir text, spin-up initial conditions, season inclusion, daily scoring."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from tambogrande_flood import hms_project as hp, hms_seasons as hs
from tambogrande_flood.config import PROCESSED_DIR

HMS = PROCESSED_DIR / "hms"


@pytest.fixture(scope="module")
def tables():
    if not (HMS / "subbasin_parameters.csv").exists():
        pytest.skip("HMS tables not built")
    sub, reach, nodes = hp.load_tables(HMS, "EPSG:32717")
    return sub, reach, nodes


# ---------------------------------------------------------------- Linear Reservoir text
def test_linear_reservoir_text(tables):
    sub, reach, nodes = tables
    s, r = hp.apply_params_r2(hp.with_initial_flow(sub, 8.0), reach, dict(hp.START_R2, gw_coef_h=1234.0))
    txt = hp.basin_text("B", s, r, nodes, "EPSG:32717", "t", [], baseflow="linear", gage_q=None)
    assert txt.count("Baseflow: Linear Reservoir") == len(s)
    assert txt.count("GW-1 Routing Coefficient: 1234.0") == len(s)
    assert txt.count("GW-1 Baseflow Fraction: 1.0") == len(s)
    assert "Recession" not in txt and "Observed Hydrograph Gage" not in txt
    q = [float(l.split(":")[1]) for l in txt.splitlines() if "GW-1 Initial Baseflow" in l]
    assert math.isclose(sum(q), 8.0, rel_tol=1e-4)


def test_recession_text_unchanged(tables):
    sub, reach, nodes = tables
    txt = hp.basin_text("B", sub, reach, nodes, "EPSG:32717", "t", [])
    assert txt.count("Baseflow: Recession") == len(sub) and "Linear Reservoir" not in txt
    assert f"Observed Hydrograph Gage: {hp.GAGE_Q}" in txt


# ---------------------------------------------------------------- revision 2 parameters
def test_initial_deficit_equals_maximum_and_no_fraction_parameter(tables):
    sub, reach, _ = tables
    assert "init_deficit_frac" not in hp.BOUNDS_R2
    with pytest.raises(ValueError):
        hp.validate_params_r2({"init_deficit_frac": 0.5})
    s, _ = hp.apply_params_r2(sub, reach, dict(hp.START_R2, max_deficit=3.0))
    assert np.allclose(s["initial_deficit_mm"], s["max_deficit_mm"])
    assert np.allclose(s["max_deficit_mm"], 3.0 * sub["max_deficit_mm"])
    with pytest.raises(ValueError):
        hp.validate_params_r2({"gw_coef_h": 6000.0})


def test_bounds_hit_r2():
    m = dict(hp.START_R2, gw_coef_h=5000.0, tc_up=1.0)
    assert hp.bounds_hit(m, hp.BOUNDS_R2, 0.02) == {"gw_coef_h": "upper"}


# ---------------------------------------------------------------- spin-up initial conditions
def test_november_climatology_and_split():
    idx = pd.to_datetime(["2015-11-02", "2015-11-03", "2023-11-10", "2024-01-05", "2024-12-01"])
    q = pd.Series([2.0, 4.0, 6.0, 100.0, 50.0], index=idx)
    c = hs.november_climatology(q)
    assert c["q_m3s"] == pytest.approx(4.0) and c["n_days"] == 3 and c["years"] == [2015, 2023]
    parts = hs.split_by_area(c["q_m3s"], pd.Series({"a": 100.0, "b": 300.0}))
    assert parts["a"] == pytest.approx(1.0) and parts.sum() == pytest.approx(4.0)
    with pytest.raises(ValueError):
        hs.november_climatology(pd.Series([1.0], index=pd.to_datetime(["2020-01-01"])))


def test_old_rule_initial_flow_fallbacks():
    q = pd.Series([5.0, 9.0, 20.0], index=pd.to_datetime(["2017-01-01", "2018-01-10", "2019-01-25"]))
    assert hs.old_rule_initial_flow(q, "2017-01-01", 1.0) == (5.0, "CAMELS-PE same day")
    v, s = hs.old_rule_initial_flow(q, "2018-01-01", 1.0)
    assert v == 9.0 and "2018-01-10" in s
    v, s = hs.old_rule_initial_flow(q, "2019-01-01", 1.0)                 # 24 days away: January mean
    assert v == 20.0 and "January mean" in s
    v, s = hs.old_rule_initial_flow(q, "2021-01-01", 1.0)
    assert v == 1.0 and "climatology" in s


def test_season_window_ends_at_last_camels_day():
    w = hs.season_window(2025, "2025-04-12")
    assert w["spinup_start"] == pd.Timestamp("2024-11-01") and w["score_start"] == pd.Timestamp("2025-01-01")
    assert w["score_end"] == pd.Timestamp("2025-04-12")
    assert hs.season_window(2016, "2025-04-12")["score_end"] == pd.Timestamp("2016-04-30")


# ---------------------------------------------------------------- inclusion rule
def _season(n_hours_bad: int, camels_days: int):
    hours = pd.date_range("2018-01-01 00:00", "2018-04-30 23:00", freq="h")
    n = pd.Series(5, index=hours)
    n.iloc[:n_hours_bad] = 2
    days = pd.date_range("2018-01-01", "2018-04-30")
    cam = pd.Series(np.nan, index=days)
    cam.iloc[:camels_days] = 10.0
    return n, cam


def test_inclusion_rule_thresholds():
    n, cam = _season(0, 60)                              # 60 of 120 days = 50 %: included
    assert hs.season_inclusion(n, cam, "2018-01-01", "2018-04-30")["included"]
    n, cam = _season(0, 59)                              # 49.2 %: out
    assert not hs.season_inclusion(n, cam, "2018-01-01", "2018-04-30")["included"]
    n, cam = _season(150, 100)                           # 150 of 2880 h = 5.2 % short: out
    r = hs.season_inclusion(n, cam, "2018-01-01", "2018-04-30")
    assert not r["included"] and r["pct_hours_ge3_gauges"] == pytest.approx(100 * 2730 / 2880)
    n, cam = _season(144, 100)                           # exactly 95 %: in
    assert hs.season_inclusion(n, cam, "2018-01-01", "2018-04-30")["included"]


# ---------------------------------------------------------------- daily scoring
def test_daily_scores_observed_days_only_and_spinup_not_scored():
    hours = pd.date_range("2016-11-01 00:00", "2017-02-10 23:00", freq="h")
    sim = pd.Series(10.0, index=hours)
    sim[sim.index >= "2017-01-01"] = 20.0                # scored period
    days = pd.date_range("2017-01-01", "2017-01-30")
    obs = pd.Series(np.nan, index=days)
    obs.iloc[[0, 3, 5, 8, 12]] = [18.0, 20.0, 25.0, 20.0, 19.0]
    m, pairs = hs.daily_scores(sim, obs, "2017-01-01", "2017-01-30")
    assert m["n_days"] == 5 and pairs.index.min() >= pd.Timestamp("2017-01-01")
    assert m["PBIAS_pct"] == pytest.approx(100 * (100.0 - 102.0) / 102.0)
    assert m["peak_obs_m3s"] == 25.0 and m["peak_error_pct"] == pytest.approx(-20.0)
    assert m["peak_timing_days"] == pytest.approx((pairs["sim_m3s"].idxmax() - pd.Timestamp("2017-01-06")) / pd.Timedelta(days=1))
    with pytest.raises(ValueError):
        hs.daily_scores(sim, obs, "2016-11-01", "2016-12-31")     # spin-up days: no observed days, nothing scored


def test_pooled_scores_uses_all_days():
    idx = pd.date_range("2018-01-01", periods=4)
    a = pd.DataFrame({"sim_m3s": [1.0, 2, 3, 4], "obs_m3s": [1.0, 2, 3, 5]}, index=idx)
    b = pd.DataFrame({"sim_m3s": [2.0, 2, 2, 2], "obs_m3s": [1.0, 3, 2, 2]}, index=idx)
    p = hs.pooled_scores({2018: a, 2019: b})
    assert p["n_days"] == 8 and p["PBIAS_pct"] == pytest.approx(100 * (18 - 19) / 19)
    assert p["peak_error_pct"] == pytest.approx(np.mean([-20.0, -33.333333333]), rel=1e-4)


def test_mask_out_of_range_drops_codes_and_negatives():
    import numpy as np
    import pandas as pd
    from tambogrande_flood.thiessen import mask_out_of_range
    idx = pd.date_range("2025-01-01", periods=4, freq="h")
    rain = pd.DataFrame({"A": [0.0, 78.0, 6784.0, -11114.5], "B": [1.0, np.nan, 2.0, 100.0]}, index=idx)
    out, bad = mask_out_of_range(rain)
    assert out["A"].tolist()[:2] == [0.0, 78.0] and out["A"].iloc[2:].isna().all()
    assert out["B"].iloc[3] == 100.0 and len(bad) == 2
