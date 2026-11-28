"""Tests for the HEC-HMS project writer, the group multipliers (revision 2), the revision-1 multipliers, the event
configuration, the log parser and the Nacara timing table."""
import numpy as np
import pandas as pd
import pytest

from tambogrande_flood import hms_project as hp
from tambogrande_flood.config import PROCESSED_DIR, load_config, load_event
from tambogrande_flood.hms_eval import peak_timing_table
from tambogrande_flood.hms_run import classify, jython_text, parse_log

HMS_DIR = PROCESSED_DIR / "hms"
UP, LOW = hp.GROUPS["upland"], hp.GROUPS["lowland"]


def _tables():
    cfg = load_config()
    return hp.load_tables(HMS_DIR, cfg["crs"]), cfg


def _m(**kw):
    return dict(hp.START, **kw)


def test_groups_cover_every_subbasin_once():
    (sub, reach, _), _ = _tables()
    names = UP + LOW
    assert sorted(names) == sorted(sub["subbasin"]) and len(set(names)) == len(names)


def test_start_parameters_reproduce_the_tables():
    (sub, reach, _), _ = _tables()
    m = _m(init_deficit_frac=hp.starting_fraction(sub))
    s2, r2 = hp.apply_multipliers(sub, reach, m)
    for c in ("constant_rate_mm_h", "max_deficit_mm", "initial_deficit_mm", "clark_tc_h", "clark_r_h", "baseflow_initial_q_m3s"):
        assert np.allclose(s2[c], sub[c], rtol=1e-5)
    assert np.allclose(r2["lag_min"], reach["lag_min"])


def test_bounds_are_enforced():
    (sub, reach, _), _ = _tables()
    with pytest.raises(ValueError):
        hp.apply_multipliers(sub, reach, {"cr_up": 4.01})
    with pytest.raises(ValueError):
        hp.apply_multipliers(sub, reach, {"tc_low": 0.19})
    with pytest.raises(ValueError):
        hp.apply_multipliers(sub, reach, {"init_deficit_frac": -0.1})
    with pytest.raises(ValueError):
        hp.apply_multipliers(sub, reach, {"r_ratio": 4.5})
    with pytest.raises(ValueError):
        hp.validate_multipliers({"clark_tc": 1.0})              # revision 1 name
    assert hp.BOUNDS["reach_lag"] == (0.5, 2.5) and hp.BOUNDS["max_deficit"] == (0.5, 2.5)
    # every point of the unit cube maps inside the bounds, also outside [0, 1]
    for u in (np.zeros(8), np.ones(8), np.full(8, -3.0), np.full(8, 7.0), np.linspace(0, 1, 8)):
        hp.validate_multipliers(hp.from_unit(u))
    back = hp.from_unit(hp.to_unit(dict(hp.START)))
    assert all(back[k] == pytest.approx(hp.START[k]) for k in hp.START)


def test_group_multipliers_act_on_their_group_only():
    (sub, reach, _), _ = _tables()
    m = _m(tc_up=0.5, tc_low=2.0, cr_up=3.0, cr_low=0.5, max_deficit=1.5, init_deficit_frac=0.2, reach_lag=2.0)
    s2, r2 = hp.apply_multipliers(sub, reach, m, baseflow_factor=1.5)
    a, b = s2.set_index("subbasin"), sub.set_index("subbasin")
    for sb in UP:
        assert a.loc[sb, "clark_tc_h"] == pytest.approx(0.5 * b.loc[sb, "clark_tc_h"])
        assert a.loc[sb, "constant_rate_mm_h"] == pytest.approx(3.0 * b.loc[sb, "constant_rate_mm_h"])
    for sb in LOW:
        assert a.loc[sb, "clark_tc_h"] == pytest.approx(2.0 * b.loc[sb, "clark_tc_h"])
        assert a.loc[sb, "constant_rate_mm_h"] == pytest.approx(0.5 * b.loc[sb, "constant_rate_mm_h"])
    assert np.allclose(s2["max_deficit_mm"] / sub["max_deficit_mm"], 1.5)
    assert np.allclose(s2["initial_deficit_mm"] / s2["max_deficit_mm"], 0.2)
    assert np.allclose(s2["baseflow_initial_q_m3s"] / sub["baseflow_initial_q_m3s"], 1.5)
    assert np.allclose(r2["lag_min"] / reach["lag_min"], 2.0)
    assert (s2["recession_constant"] == sub["recession_constant"]).all()


def test_r_is_a_ratio_of_the_calibrated_tc():
    (sub, reach, _), _ = _tables()
    s2, _ = hp.apply_multipliers(sub, reach, _m(tc_up=2.0, tc_low=0.5, r_ratio=3.0))
    assert np.allclose(s2["clark_r_h"], 3.0 * s2["clark_tc_h"])
    assert not np.allclose(s2["clark_r_h"], 3.0 * sub["clark_tc_h"])


def test_tc_floor_binds_for_sb_tambo_grande():
    (sub, reach, _), _ = _tables()
    s2, _ = hp.apply_multipliers(sub, reach, _m(tc_low=0.2))
    a = s2.set_index("subbasin")
    b = sub.set_index("subbasin")
    assert b.loc["SB_Tambo_Grande", "clark_tc_h"] * 0.2 < 7.0                   # 28.07 x 0.2 = 5.6 h
    assert a.loc["SB_Tambo_Grande", "clark_tc_h"] == 7.0                       # held at the floor
    assert a.loc["SB_Nacara", "clark_tc_h"] == pytest.approx(0.2 * b.loc["SB_Nacara", "clark_tc_h"])   # no floor there
    assert a.loc["SB_Tambo_Grande", "clark_r_h"] == pytest.approx(7.0 * 1.0)   # R = ratio x floored Tc


def test_bounds_hit_detection():
    m = _m(tc_up=0.3, reach_lag=2.5, cr_low=1.0)
    hit = hp.bounds_hit(m)
    assert hit == {"tc_up": "lower", "reach_lag": "upper"}


def test_revision_1_multipliers_still_work():
    (sub, reach, _), _ = _tables()
    m1 = dict(hp.START_V1, init_deficit_frac=hp.starting_fraction(sub))
    s2, r2 = hp.apply_multipliers_v1(sub, reach, m1)
    assert np.allclose(s2["clark_tc_h"], sub["clark_tc_h"]) and np.allclose(r2["lag_min"], reach["lag_min"])
    s3, _ = hp.apply_multipliers_v1(sub, reach, dict(m1, clark_r=3.0, constant_rate=2.0))
    assert np.allclose(s3["clark_r_h"] / sub["clark_r_h"], 3.0) and np.allclose(s3["constant_rate_mm_h"] / sub["constant_rate_mm_h"], 2.0)
    with pytest.raises(ValueError):
        hp.validate_multipliers_v1({"clark_r": 3.5})


def test_basin_text_contents():
    (sub, reach, nodes), cfg = _tables()
    txt = hp.basin_text("Piura_Test", sub, reach, nodes, cfg["crs"], "test", ["subbasins.shp"])
    assert txt.count("\nSubbasin: ") == 6 and txt.count("\nJunction: ") == 6 and txt.count("\nReach: ") == 5
    assert txt.count("LossRate: Deficit Constant") == 6 and txt.count("Route: Lag") == 5
    assert "Observed Hydrograph Gage: Q_Tambo_Grande" in txt
    assert "Downstream: J_Tambo_Grande" in txt and "Downstream: J_Nacara" in txt
    s2, r2 = hp.apply_multipliers(sub, reach, _m(cr_up=2.0, cr_low=2.0))
    assert "Percolation Rate: 6.0\n" in hp.basin_text("Piura_Test", s2, r2, nodes, cfg["crs"], "test", [])


def test_met_text_monthly_pet():
    (sub, _, _), _ = _tables()
    assert set(hp.pet_columns(sub)) == {3}                 # March only (pet_m03_mm_month, or the older pet_march_mm_month)
    t = hp.met_text(sub, ["B1", "B2"], {s: f"P_{s}" for s in sub["subbasin"]}, "x")
    assert t.count("Use Basin Model: ") == 2 and t.count("Pan Evaporation: ") == 12 * 6
    sub2 = sub.assign(pet_m01_mm_month=100.0, pet_m02_mm_month=110.0)
    assert hp.pet_columns(sub2)[1] == "pet_m01_mm_month" and hp.pet_columns(sub2)[2] == "pet_m02_mm_month"
    t2 = hp.met_text(sub2, ["B1"], {s: f"P_{s}" for s in sub["subbasin"]}, "x")
    assert "Pan Evaporation: 100.0\n" in t2 and "Pan Evaporation: 110.0\n" in t2


def test_event_configuration():
    cfg = load_config()
    h = load_event(cfg)
    assert h["event"] == "march2023" and h["project_name"] == "tambogrande_2023" and set(h["windows"]) == {"calibration", "validation"}
    f = load_event(cfg, "feb2024")
    assert f["project_name"] == "tambogrande_feb2024" and f["initial_deficit_fraction_fixed"] == 1.0
    assert f["inputs_dss"] != h["inputs_dss"] and f["out_dir"] != h["out_dir"] and f["results_dss"] != h["results_dss"]
    (a, b), = [tuple(v) for v in f["windows"].values()]
    assert pd.Timestamp(f["start"]) < pd.Timestamp(a) < pd.Timestamp(b) < pd.Timestamp(f["end"])
    # the blind event must not overlap the calibration window or its validation window
    assert pd.Timestamp(f["start"]) > pd.Timestamp(h["validation"][1])
    assert "events" not in f
    with pytest.raises(KeyError):
        load_event(cfg, "nonexistent")


def test_run_log_parser():
    log = ("NOTE 15301:  Began computing\nWARNING 40017:  Observed Discharge gage \"Q_Tambo_Grande\" at element "
           "\"J_Tambo_Grande\" has some missing data.\nWARNING 1:  Precipitation gage \"P_SB_X\" has missing data.\n"
           "WARNING 2:  Something else.\nERROR 3:  Boom\n")
    errs, miss, other, known = classify(parse_log(log))
    assert len(errs) == 1 and len(miss) == 1 and len(other) == 1 and len(known) == 1
    assert "P_SB_X" in miss[0]
    assert 'computeRun("Initial")' in jython_text(__import__("pathlib").Path("C:/x/p.hms"), ["Initial"])


def test_peak_timing_table():
    idx = pd.date_range("2023-03-01", periods=240, freq="h")
    t = np.arange(240)
    level = 1.0 + 3.0 * np.exp(-0.5 * ((t - 100) / 6.0) ** 2) + 2.0 * np.exp(-0.5 * ((t - 190) / 6.0) ** 2)
    lvl = pd.Series(level, index=idx)
    q = pd.Series(100 + 500 * np.exp(-0.5 * ((t - 106) / 8.0) ** 2) + 300 * np.exp(-0.5 * ((t - 186) / 8.0) ** 2), index=idx)
    tab = peak_timing_table(q, lvl)
    assert len(tab) == 2
    assert tab["diff_h"].tolist() == [6.0, -4.0]
    lvl2 = lvl.copy()
    lvl2.iloc[60:140] = np.nan                       # the first peak sits in a gap: no peak can be read
    assert len(peak_timing_table(q, lvl2)) == 1
