"""Tests for the HEC-HMS input and evaluation code: Thiessen reweighting, Tc formulas, DSS round trip,
evaluation metrics, and the evaluation script on a synthetic results file."""
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from tambogrande_flood import dss, hydro
from tambogrande_flood.config import REPO_ROOT, load_config
from tambogrande_flood.hms_eval import (daily_mean_table, evaluate, kge, nse, pbias, resolve_pathname,
                                        window_metrics)
from tambogrande_flood.thiessen import hourly_areal_rain, thiessen_weights


# ------------------------------------------------------------------------------------ Thiessen
def _setup():
    domain = box(0, 0, 10, 10)
    polys = {"west": box(0, 0, 5, 10), "east": box(5, 0, 10, 10)}
    xy = {"A": (2.0, 5.0), "B": (8.0, 5.0)}
    return domain, polys, xy


def test_weights_sum_to_one_and_follow_geometry():
    domain, polys, xy = _setup()
    w = thiessen_weights(xy, polys, domain)
    assert np.allclose(w.sum(axis=1), 1.0)
    assert w.loc["west", "A"] == pytest.approx(1.0) and w.loc["east", "B"] == pytest.approx(1.0)
    w3 = thiessen_weights({**xy, "C": (5.0, 9.0)}, {"all": domain}, domain)
    assert w3.loc["all", "A"] + w3.loc["all", "B"] + w3.loc["all", "C"] == pytest.approx(1.0)


def test_missing_station_renormalises_and_conserves_totals():
    domain, polys, xy = _setup()
    idx = pd.date_range("2023-03-01 01:00", periods=3, freq="h")
    rain = pd.DataFrame({"A": [10.0, 10.0, np.nan], "B": [20.0, np.nan, np.nan]}, index=idx)
    areal, n_used, _ = hourly_areal_rain(rain, xy, polys, domain)
    assert list(n_used) == [2, 1, 0]
    # hour 1: each half takes its own gauge, basin mean (equal areas) = 15
    assert areal.loc[idx[0], "west"] == pytest.approx(10.0) and areal.loc[idx[0], "east"] == pytest.approx(20.0)
    # hour 2: B is missing, A covers everything: weights renormalised, nothing filled with zero
    assert areal.loc[idx[1], "west"] == pytest.approx(10.0) and areal.loc[idx[1], "east"] == pytest.approx(10.0)
    # hour 3: no station reports -> missing, not zero
    assert areal.loc[idx[2]].isna().all()
    # whole-domain subbasin: area-weighted mean of the gauges that report, in every hour with data
    whole, _, _ = hourly_areal_rain(rain, xy, {"all": domain}, domain)
    assert whole.loc[idx[0], "all"] == pytest.approx(15.0)
    assert whole.loc[idx[1], "all"] == pytest.approx(10.0)
    # conservation: area-weighted sum of the two halves equals the whole-domain value
    for t in idx[:2]:
        assert 0.5 * areal.loc[t, "west"] + 0.5 * areal.loc[t, "east"] == pytest.approx(whole.loc[t, "all"])


def test_zero_rain_counts_as_a_reading():
    domain, polys, xy = _setup()
    idx = pd.date_range("2023-03-01 01:00", periods=1, freq="h")
    rain = pd.DataFrame({"A": [0.0], "B": [20.0]}, index=idx)
    areal, n_used, _ = hourly_areal_rain(rain, xy, {"all": domain}, domain)
    assert n_used.iloc[0] == 2 and areal.iloc[0, 0] == pytest.approx(10.0)


# ------------------------------------------------------------------------------------ Tc formulas
def test_tc_formulas_against_hand_values():
    # L = 10 km, S = 0.01 m/m. Hand calculation with logarithms:
    # Kirpich: log10(0.0195) + 0.77*4 + 0.385*2 = 2.14003 -> 138.04 min = 2.3007 h
    assert hydro.kirpich_tc_h(10000.0, 0.01) == pytest.approx(2.3007, rel=1e-3)
    # Temez: 0.3 * (10 / 0.01^0.25)^0.76 = 0.3 * 10^(1.5*0.76) = 0.3 * 13.804 = 4.1411 h
    assert hydro.temez_tc_h(10.0, 0.01) == pytest.approx(4.1411, rel=1e-3)
    # SCS lag: L = 32808.4 ft -> L^0.8 = 4097.0; CN 75 -> S = 3.333, (S+1)^0.7 = 2.7910; Y = 1 %
    # lag = 4097.0 * 2.7910 / 1900 = 6.018 h; Tc = lag / 0.6 = 10.030 h
    assert hydro.scs_lag_h(10000.0, 1.0, 75) == pytest.approx(6.018, rel=1e-3)
    assert hydro.scs_tc_h(10000.0, 1.0, 75) == pytest.approx(10.030, rel=1e-3)
    assert hydro.reach_lag_h(25000.0, 2.5) == pytest.approx(10000.0 / 3600.0)
    assert hydro.median3(2.3, 4.1, 10.0) == 4.1


def test_soil_tables_and_texture():
    assert hydro.usda_texture(90, 5) == "sand"
    assert hydro.usda_texture(55, 22) == "sandy clay loam"
    assert hydro.usda_texture(41, 29) == "clay loam"
    assert hydro.usda_texture(20, 20) == "silt loam"
    assert hydro.saturated_k_mm_h("clay loam") == pytest.approx(2.0)          # Ks = 2 K = 0.2 cm/h
    assert hydro.available_water_mm("clay loam", 0.5) == pytest.approx(60.5)  # (0.318 - 0.197) * 500
    cn = hydro.composite_cn({10: 0.5, 30: 0.5}, "C")
    assert cn == pytest.approx(0.5 * 73 + 0.5 * 79)


# ------------------------------------------------------------------------------------ DSS
def test_dss_round_trip_with_missing_values(tmp_path):
    f = tmp_path / "rt.dss"
    hours = pd.date_range("2023-03-01 01:00", "2023-04-01 00:00", freq="h")   # 744 period ends
    vals = np.sin(np.arange(len(hours)) / 20.0) + 2.0
    vals[[0, 100, 101, 743]] = np.nan
    pn = "/TAMBOGRANDE/SB_TEST/PRECIP-INC/01MAR2023/1HOUR/OBS-THIESSEN/"
    dss.write_regular(f, pn, hours, vals, "MM", "PER-CUM")
    back, units, dtype = dss.read_regular(f, pn)
    assert units.upper() == "MM" and dtype == "PER-CUM"
    back = back.reindex(hours)
    assert np.array_equal(np.isnan(back.to_numpy()), np.isnan(vals))
    assert np.allclose(back.to_numpy(), vals, equal_nan=True, atol=1e-5)
    assert any("PRECIP-INC" in p.upper() for p in dss.catalog(f))


def test_dss_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        dss.read_regular(tmp_path / "none.dss", "/A/B/FLOW/01MAR2023/1HOUR/X/")


# ------------------------------------------------------------------------------------ metrics
def _hydrograph():
    idx = pd.date_range("2023-03-08 00:00", "2023-03-19 23:00", freq="h")
    t = np.arange(len(idx))
    q = 200 + 800 * np.exp(-0.5 * ((t - 120) / 25.0) ** 2)
    return pd.Series(q, index=idx)


def test_metrics_on_synthetic_hydrograph():
    obs = _hydrograph()
    assert nse(obs, obs) == pytest.approx(1.0) and kge(obs, obs) == pytest.approx(1.0)
    assert pbias(obs, obs) == pytest.approx(0.0)
    # constant offset c: NSE = 1 - n c^2 / sum((obs - mean)^2)
    c = 50.0
    expected = 1 - len(obs) * c ** 2 / np.sum((obs - obs.mean()) ** 2)
    assert nse(obs + c, obs) == pytest.approx(expected)
    # 10 % too high everywhere: PBIAS +10, peak +10 %, same timing, correlation 1 -> KGE = 1 - 0.1
    m = window_metrics(obs * 1.1, obs, obs.index[0], obs.index[-1])
    assert m["PBIAS_pct"] == pytest.approx(10.0) and m["peak_error_pct"] == pytest.approx(10.0)
    assert m["peak_timing_h"] == 0.0
    assert m["KGE"] == pytest.approx(1 - np.sqrt(0.1 ** 2 + 0.1 ** 2))
    # simulation 3 h late
    late = obs.shift(3).bfill()
    assert window_metrics(late, obs, obs.index[0], obs.index[-1])["peak_timing_h"] == 3.0


def test_only_observed_hours_are_used():
    obs = _hydrograph()
    obs_gap = obs.copy()
    obs_gap.iloc[100:140] = np.nan                      # gap that contains the peak
    sim = obs * 2.0
    m_full = window_metrics(sim, obs, obs.index[0], obs.index[-1])
    m_gap = window_metrics(sim, obs_gap, obs.index[0], obs.index[-1])
    assert m_gap["n_hours"] == m_full["n_hours"] - 40
    assert m_gap["peak_obs_m3s"] < m_full["peak_obs_m3s"]      # peak taken over observed hours only
    assert m_gap["peak_sim_m3s"] < m_full["peak_sim_m3s"]


def test_daily_volume_table_and_windows():
    idx = pd.date_range("2023-03-07 00:00", "2023-03-31 23:00", freq="h")
    sim = pd.Series(500.0, index=idx)
    obs_h = pd.Series(480.0, index=idx)
    obs_d = pd.Series(400.0, index=pd.date_range("2023-03-08", "2023-03-31", freq="D"))
    metrics, daily = evaluate(sim, obs_h, obs_d, {"calibration": ("2023-03-08 00:00", "2023-03-19 23:00"),
                                                  "validation": ("2023-03-20 00:00", "2023-03-31 23:00")})
    assert list(metrics["window"]) == ["calibration", "validation"]
    assert (metrics["daily_n_days"] == 12).all()
    assert metrics["daily_volume_error_pct"].iloc[0] == pytest.approx(25.0)
    assert daily["sim_volume_hm3"].iloc[0] == pytest.approx(500 * 86400 / 1e6)
    with pytest.raises(ValueError):
        resolve_pathname(["/A/B/FLOW/01Mar2023/1Hour/RUN:X/"], "/*/{element}/FLOW/*/1HOUR/RUN:{run}/", "Y", "X")


# ------------------------------------------------------------------------------------ script 13
def _run13(*args):
    return subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "13_hms_evaluation.py"), *args],
                          capture_output=True, text=True, timeout=300)


def test_script13_fails_clearly_without_results(tmp_path):
    res = _run13("--runs", "Calibrated", "--results-dss", str(tmp_path / "missing.dss"), "--out-dir", str(tmp_path), "--fig-dir", str(tmp_path))
    assert res.returncode != 0
    assert "Results file not found" in (res.stderr + res.stdout)


def test_script13_on_synthetic_results(tmp_path):
    cfg = load_config()
    hours = pd.date_range("2023-03-01 01:00", "2023-04-01 00:00", freq="h")
    t = np.arange(len(hours))
    q = 250 + 900 * np.exp(-0.5 * ((t - 340) / 30.0) ** 2) + 600 * np.exp(-0.5 * ((t - 600) / 25.0) ** 2)
    obs = pd.Series(q, index=hours)
    obs[(obs.index < "2023-03-07 17:00")] = np.nan
    obs.iloc[300:310] = np.nan                                           # a gap in the observations
    sim = pd.Series(q * 1.05, index=hours).shift(2).bfill()             # 5 % high and 2 h late
    pd.DataFrame({"q_m3s": obs, "level_m": 4.0, "extrapolated": False}).rename_axis("time_local").to_csv(
        tmp_path / "obs_hourly.csv")

    pd.DataFrame({"date": pd.date_range("2023-03-08", "2023-03-31"), "flow_obs_m3s": 300.0}).to_csv(
        tmp_path / "obs_daily.csv", index=False)
    f = tmp_path / "results.dss"
    pn = "//J_Tambo_Grande/FLOW/01Mar2023 - 01Apr2023/1Hour/RUN:Calibrated/"
    dss.write_regular(f, pn, hours, sim.to_numpy(), "M3/S", "INST-VAL")
    res = _run13("--runs", "Calibrated", "--skip-nacara", "--results-dss", str(f), "--obs-hourly", str(tmp_path / "obs_hourly.csv"),
                 "--obs-daily", str(tmp_path / "obs_daily.csv"), "--out-dir", str(tmp_path), "--fig-dir", str(tmp_path))
    assert res.returncode == 0, res.stdout + res.stderr
    m = pd.read_csv(tmp_path / "hms_evaluation_metrics.csv").set_index("window")
    assert set(m.index) == {"calibration", "validation"}
    assert m.loc["calibration", "peak_timing_h"] == 2.0
    assert m.loc["calibration", "PBIAS_pct"] == pytest.approx(5.0, abs=1.5)
    assert (tmp_path / "hms_evaluation_hydrograph.png").exists()
    # a pattern that matches nothing stops with a message that lists the FLOW records
    bad = _run13("--results-dss", str(f), "--runs", "Nope", "--skip-nacara", "--out-dir", str(tmp_path), "--fig-dir", str(tmp_path))
    assert bad.returncode != 0 and "matched 0 records" in (bad.stderr + bad.stdout)


def test_hms_config_section():
    h = load_config()["hms"]
    assert pd.Timestamp(h["start"]) < pd.Timestamp(h["calibration"][0]) < pd.Timestamp(h["calibration"][1])
    assert pd.Timestamp(h["calibration"][1]) < pd.Timestamp(h["validation"][0]) < pd.Timestamp(h["validation"][1])
    assert pd.Timestamp(h["validation"][1]) < pd.Timestamp(h["end"])
    assert h["inputs_dss"].endswith(".dss") and h["results_dss"].endswith(".dss")
    assert "{element}" in h["results_pathname"] and "{run}" in h["results_pathname"]


def test_constant_run_qc():
    from tambogrande_flood.thiessen import mask_constant_runs
    idx = pd.date_range("2023-03-01 01:00", periods=20, freq="h")
    v = np.zeros(20)
    v[2:8] = 1.2                  # 6 identical non-zero hours -> removed
    v[10:14] = 0.8                # 4 hours -> kept
    v[15:20] = 0.0                # zeros are dry weather -> kept
    w = np.array(v)
    w[0] = 0.5
    df = pd.DataFrame({"A": v, "B": w})
    out, runs = mask_constant_runs(df.set_index(idx), 6)
    assert out["A"].iloc[2:8].isna().all() and out["A"].notna().sum() == 14
    assert out["A"].iloc[10:14].tolist() == [0.8] * 4
    assert len(runs) == 2 and (runs["hours"] == 6).all()
