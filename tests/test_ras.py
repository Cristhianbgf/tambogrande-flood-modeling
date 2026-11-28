import numpy as np
import pandas as pd
import pytest
from affine import Affine
from shapely.geometry import Polygon, box

from tambogrande_flood import ras


def test_resample_ring_spacing_and_validity():
    p = ras.resample_ring(box(0, 0, 1000, 500), 50.0)
    c = np.array(p.exterior.coords)
    seg = np.hypot(*np.diff(c, axis=0).T)
    assert p.is_valid
    assert len(c) - 1 == 60
    assert seg.max() < 50.5 and abs(p.area - 500000) < 1


def test_clip_to_box_keeps_largest_part():
    u = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)]).union(box(20, 0, 22, 2))
    p = ras.clip_to_box(u, (1, 0, 21, 10))
    assert p.bounds == (1.0, 0.0, 10.0, 10.0)


def test_bc_line_is_on_the_side_and_limited_around_the_river():
    p = box(0, 0, 1000, 5000)
    line = ras.bc_line(p, 1000, 2500, 800, 5)
    assert line == [(1005, 3300), (1005, 1700)]
    short = ras.bc_line(p, 0, 300, 800, -5)
    assert short == [(-5, 1100), (-5, 0)]
    with pytest.raises(ValueError):
        ras.bc_line(p, 1000, 9000, 800, 5)


def test_channel_slope_along_the_mask():
    river = np.zeros((5, 7), bool)
    river[2, :] = True
    dem = np.tile(np.linspace(10, 4, 7), (5, 1))
    s = ras.channel_slope(dem, river, 30.0, (2, 0), (2, 6))
    assert s["length_m"] == pytest.approx(180.0)
    assert s["drop_m"] == pytest.approx(6.0)
    assert s["slope"] == pytest.approx(6 / 180)


def test_number_fields_are_16_characters():
    assert len(ras._f16(562305.0)) == 16
    assert len(ras._f16(9454100.123456)) == 16
    rows = ras._rows([(1.0, 2.0), (3.0, 4.0), (5.0, 6.0)], 4)
    assert len(rows) == 2 and len(rows[0]) == 64 and len(rows[1]) == 32
    assert len(ras._ten(range(23))) == 3


def test_text_files():
    p = box(0, 0, 100, 100)
    g = ras.geometry_text("t", "A", p, np.array([[25.0, 25.0], [75.0, 75.0]]), 50, {"Up": [(105, 90), (105, 10)]}, 0.04,
                          "01Jan2026 00:00:00")
    assert "Storage Area 2D Points= 2 " in g and "Storage Area Is2D=-1" in g and "BC Line Name=Up" in g
    assert "Storage Area Surface Line= 4 " in g
    u = ras.unsteady_text("t", "A", "Up", "Down", [1.0] * 12, 0.001, 0.0004)
    assert "Flow Hydrograph= 12 " in u and "Friction Slope=0.000400,0" in u
    assert u.count("Boundary Location=") == 2
    pl = ras.plan_text("t", "s", pd.Timestamp("2023-03-07 05:00"), pd.Timestamp("2023-03-19 00:00"), "g01", "u01", "20SEC")
    assert "Simulation Date=07MAR2023,0500,19MAR2023,0000" in pl


def test_stage_scores_offset_and_perfect_fit():
    t = pd.date_range("2023-03-08", periods=48, freq="h")
    obs = pd.Series(np.sin(np.arange(48) / 5) + 3, index=t)
    sim = obs + 50.0
    s = ras.stage_scores(obs, sim)
    assert s["offset_m"] == pytest.approx(-50.0) and s["rmse_m"] == pytest.approx(0, abs=1e-9)
    assert s["nse"] == pytest.approx(1.0) and s["range_ratio"] == pytest.approx(1.0)
    fixed = ras.stage_scores(obs, sim, offset=-49.5)
    assert fixed["bias_m"] == pytest.approx(0.5) and not fixed["offset_fitted"]


def test_gauge_cell_takes_lowest_bed_nearby():
    xy = np.array([[0, 0], [100, 0], [400, 0]], float)
    assert ras.gauge_cell(xy, np.array([5.0, 3.0, 1.0]), 0, 0, 250) == 1


def test_depth_and_contingency():
    xy = np.array([[15.0, 45.0], [45.0, 45.0]])
    tr = Affine(30, 0, 0, 0, -30, 60)
    inside = np.array([[True, True], [False, False]])
    idx = ras.cell_index_grid(xy, tr, (2, 2), inside)
    assert idx.tolist() == [[0, 1], [-1, -1]]
    d = ras.depth_grid(np.array([10.0, 9.0]), idx, np.array([[9.5, 9.5], [0.0, 0.0]]))
    assert d[0, 0] == pytest.approx(0.5) and d[0, 1] == 0 and np.isnan(d[1, 0])
    c = ras.contingency(np.array([True, True, False, False]), np.array([True, False, True, False]),
                        np.array([True, True, True, True]))
    assert (c["hits"], c["misses"], c["false_alarms"]) == (1, 1, 1)
    assert c["csi"] == pytest.approx(1 / 3)
