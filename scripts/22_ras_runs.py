"""Run and score the HEC-RAS 2D model built by script 21.

    python scripts/22_ras_runs.py s1ref       # Sentinel-1 pre-event VV and exclusion mask (Earth Engine, EE_PROJECT)
    python scripts/22_ras_runs.py calibrate   # March 2023 event with every Manning's n multiplier, stage scores
    python scripts/22_ras_runs.py validate    # 24-28 March event and steady 22 March run with the chosen multiplier
    python scripts/22_ras_runs.py evaluate    # validation scores, Sentinel-1 comparison, depth maps, figures

Inflow: observed hourly flow at the Tambo Grande gauge (rating curve of script 07, local time), gaps up to
max_fill_gap_h filled linearly, warmup_h hours of the first value before the event. The gauge is about 20 km of channel downstream
of the inflow boundary, so the calibration runs twice: pass 1 with the flow as observed measures each model's routing
time from the boundary to the gauge (lag of best correlation between the boundary inflow and the simulated gauge stage);
pass 2 advances the inflow by that time and is the one scored. Validation uses the advance of the chosen model. Downstream: normal depth with the
mean channel slope of script 21. Stage is scored at the gauge cell (lowest bed within gauge_search_radius_m of the
SENAMHI coordinates). The gauge reads from its own staff zero, so the calibration fits one offset (median of
observed - simulated); validation keeps that offset fixed. The multiplier with the lowest calibration RMSE is chosen.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer

from tambogrande_flood import ras
from tambogrande_flood.config import FIGURES_DIR, PROCESSED_DIR, REPO_ROOT, load_config, rel

CAMELS = PROCESSED_DIR / "hms" / "camels_pe_PE_47E0522C_daily_flow.csv"
HOURLY = PROCESSED_DIR / "tambogrande_hourly_q_from_rating.csv"
LOG_DIR = REPO_ROOT / "outputs" / "logs"


def setup():
    cfg = load_config()
    rc = cfg["hec_ras"]
    d = {"cfg": cfg, "rc": rc, "install": Path(rc["install_dir"]), "proj_dir": REPO_ROOT / rc["project_dir"],
         "out": REPO_ROOT / rc["out_dir"], "name": rc["project_name"], "area": rc["area_name"]}
    d["build"] = json.loads((d["out"] / "build_summary.json").read_text())
    d["prj"] = d["proj_dir"] / f"{d['name']}.prj"
    return d


def hourly_obs() -> pd.DataFrame:
    h = pd.read_csv(HOURLY, parse_dates=["time_local"]).set_index("time_local")
    return h[["level_m", "q_m3s", "extrapolated"]]


def event_inflow(rc: dict, ev: dict, advance_h: int = 0) -> tuple[pd.Series, dict]:
    """Hourly inflow of an event window, advanced by ``advance_h`` hours, with the warm-up prepended.

    The flow is observed at the gauge but enters at the upstream boundary, so the series is moved ``advance_h`` hours
    earlier (the routing time of the model from the boundary to the gauge) and the last value is held for the final
    ``advance_h`` hours. Gaps up to max_fill_gap_h are filled linearly; a longer gap raises an error.
    """
    h = hourly_obs()
    idx = pd.date_range(ev["start"], ev["end"], freq="h")
    q = h["q_m3s"].reindex(idx)
    gaps = q.isna()
    run = gaps.groupby((~gaps).cumsum()).sum()
    if q.iloc[0] != q.iloc[0] or q.iloc[-1] != q.iloc[-1]:
        raise ValueError("the event window must start and end on observed hours")
    if run.max() > rc["max_fill_gap_h"]:
        raise ValueError(f"gap of {run.max()} h inside {ev['start']} - {ev['end']}")
    filled = int(gaps.sum())
    q = q.interpolate()
    info = {"filled_hours": filled, "extrapolated_hours": int(h["extrapolated"].reindex(idx).fillna(False).astype(bool).sum()),
            "peak_m3s": float(q.max()), "peak_time": str(q.idxmax()), "advance_h": int(advance_h)}
    q.index = q.index - pd.Timedelta(hours=advance_h)
    tail = pd.Series(q.iloc[-1], index=pd.date_range(q.index[-1] + pd.Timedelta(hours=1), periods=advance_h, freq="h"))
    w = rc["warmup_h"]
    warm = pd.Series(q.iloc[0], index=pd.date_range(q.index[0] - pd.Timedelta(hours=w), periods=w, freq="h"))
    return pd.concat([warm, q, tail]), info


def result_hdf(d: dict, stem: str) -> Path:
    return d["proj_dir"] / f"{stem}.p01.hdf"


def run_one(d: dict, run: dict, flows: pd.Series, title: str) -> dict:
    """Compute one run as its own single-plan project <short>.prj (geometry g01 = copy of the base geometry run["geom"]).

    Ras.exe in batch mode files the results of any plan it computes under p01, so every run gets its own project.
    """
    rc, b = d["rc"], d["build"]
    up, dn = rc["boundary"]["upstream"]["name"], rc["boundary"]["downstream"]["name"]
    slope = b["channel"]["slope"]
    stem, pdir = run["short"], d["proj_dir"]
    u_txt = ras.unsteady_text(title, d["area"], up, dn, flows.round(2).tolist(), slope, slope)
    p_txt = ras.plan_text(title, stem, flows.index[0], flows.index[-1], "g01", "u01", rc["computation_interval"])
    g_src = (pdir / f"{d['name']}.{run['geom']}").read_text(encoding="ascii")
    same = lambda f, t: f.exists() and f.read_text(encoding="ascii") == t
    if (result_hdf(d, stem).exists() and same(pdir / f"{stem}.u01", u_txt) and same(pdir / f"{stem}.p01", p_txt)
            and same(pdir / f"{stem}.g01", g_src)):
        msg = ras.compute_messages(result_hdf(d, stem))
        if "Finished Unsteady Flow Simulation" in msg:
            print(f"  {stem}: same inputs as the stored run, results reused", flush=True)
            return {"plan": stem, "geom": run["geom"], "runtime_s": float("nan"),
                    "volume_error_pct": ras.volume_error_pct(msg)}
    ras.clean_results(pdir, stem)
    shutil.copy(pdir / f"{d['name']}.{run['geom']}", pdir / f"{stem}.g01")
    shutil.copy(pdir / f"{d['name']}.{run['geom']}.hdf", pdir / f"{stem}.g01.hdf")
    ras.write_text(pdir / f"{stem}.u01", u_txt)
    ras.write_text(pdir / f"{stem}.p01", p_txt)
    ras.write_text(pdir / f"{stem}.prj", ras.project_text(stem, ["g01"], ["u01"], ["p01"], "p01"))
    ras.write_text(pdir / f"{stem}.rasmap", ras.rasmap_text(f"{d['name']}.projection.prj", {stem: f"{stem}.g01.hdf"},
                                                            r"Terrain\Terrain.hdf", r"LandCover\LandCover.hdf"))
    t0 = time.time()
    msg = ras.run_plan(d["install"], pdir / f"{stem}.prj", pdir / f"{stem}.p01")
    (LOG_DIR / f"ras_{stem}.log").write_text(msg, encoding="utf-8")
    return {"plan": stem, "geom": run["geom"], "runtime_s": round(time.time() - t0),
            "volume_error_pct": ras.volume_error_pct(msg)}


def gauge_series(d: dict, stem: str) -> tuple[pd.Series, int, dict]:
    res = ras.read_results(result_hdf(d, stem), d["area"])
    st = d["cfg"]["senamhi"]["gauge_station_id"]
    s = pd.read_csv(PROCESSED_DIR / "senamhi_stations.csv").set_index("station_id").loc[st]
    x, y = Transformer.from_crs(4326, d["cfg"]["crs"], always_xy=True).transform(s["longitude"], s["latitude"])
    k = ras.gauge_cell(res["xy"], res["min_elev"], x, y, d["rc"]["gauge_search_radius_m"])
    info = {"cell": k, "cell_x": float(res["xy"][k, 0]), "cell_y": float(res["xy"][k, 1]),
            "cell_bed_m": float(res["min_elev"][k]), "distance_to_gauge_m": float(np.hypot(res["xy"][k, 0] - x, res["xy"][k, 1] - y))}
    return pd.Series(res["ws"][:, k], index=res["times"]), k, info


def flows_at_bc(d: dict, stem: str) -> pd.DataFrame:
    res = ras.read_results(result_hdf(d, stem), d["area"])
    return pd.DataFrame({k: v[:, 1] for k, v in res["bc"].items()}, index=res["times"])


# --------------------------------------------------------------------------------------------- Sentinel-1 reference

def cmd_s1ref() -> None:
    d = setup()
    spec = importlib.util.spec_from_file_location("s1", REPO_ROOT / "scripts" / "04_sentinel1_flood.py")
    s1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s1)
    import ee
    from tambogrande_flood.gee import download_image, init_ee, region_utm
    cfg = d["cfg"]
    init_ee()
    region = region_utm(cfg)
    pre_start, pre_end = cfg["sentinel1"]["pre_event"]
    pre = (s1.s1_collection(region, pre_start, pre_end).filter(ee.Filter.eq("relativeOrbitNumber_start", 91))
           .filter(ee.Filter.eq("orbitProperties_pass", "ASCENDING")))
    print("pre-event scenes:", pre.aggregate_array("system:index").getInfo())
    pre_vv = pre.select("VV").median().focalMedian(s1.SPECKLE_RADIUS_M, "circle", "meters").rename("pre_vv")
    gsw = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0)
    hand = ee.Image("MERIT/Hydro/v1_0_1").select("hnd").unmask(0)
    excluded = gsw.gt(s1.GSW_MAX).Or(hand.gt(s1.HAND_MAX)).rename("excluded").toUint8()
    d["out"].mkdir(parents=True, exist_ok=True)
    download_image(pre_vv.unmask(-99), d["out"] / "s1_pre_vv_orbit91.tif", cfg, scale=s1.SCALE)
    download_image(excluded, d["out"] / "s1_excluded.tif", cfg, scale=s1.SCALE)
    for f in ("s1_pre_vv_orbit91.tif", "s1_excluded.tif"):
        with rasterio.open(d["out"] / f) as r:
            print(f, r.shape, r.bounds, r.dtypes)


# --------------------------------------------------------------------------------------------- calibration

def cal_runs(d: dict, suffix: str = "") -> dict:
    return {g: {"geom": g, "short": f"cal_n{int(round(m * 100)):03d}{suffix}", "mult": m}
            for g, m in sorted(d["build"]["geometries"].items())}


def score_run(d: dict, run: dict, ev: dict, r: dict, offset=None) -> dict:
    sim, k, g = gauge_series(d, run["short"])
    obs = hourly_obs()["level_m"]
    w = slice(*ev["score"])
    sc = ras.stage_scores(obs.loc[w], sim.loc[w], offset)
    bcq = flows_at_bc(d, run["short"])
    return {**r, "multiplier": run.get("mult"), **sc, **{f"gauge_{a}": b for a, b in g.items()},
            "outflow_peak_m3s": float(bcq[d["rc"]["boundary"]["downstream"]["name"]].max())}


def routing_lag(d: dict, stem: str, ev: dict, max_lag: int = 24) -> int:
    """Hours by which the simulated gauge stage follows the boundary inflow (best lagged correlation, score window)."""
    sim, _, _ = gauge_series(d, stem)
    qin = flows_at_bc(d, stem)[d["rc"]["boundary"]["upstream"]["name"]]
    w = slice(*ev["score"])
    return int(max(range(0, max_lag + 1), key=lambda L: sim.loc[w].corr(qin.shift(L).loc[w])))


def cmd_calibrate() -> None:
    """Pass 1: inflow as observed at the gauge, to measure each model's routing time from the boundary to the gauge.
    Pass 2: inflow advanced by that time; these runs are scored and the multiplier is chosen from them."""
    d = setup()
    rc = d["rc"]
    ev = rc["events"]["calibration"]
    rows1, rows2 = [], []
    for run in cal_runs(d).values():
        flows, _ = event_inflow(rc, ev, 0)
        print(f"{run['short']} (pass 1) ...", flush=True)
        r = run_one(d, run, flows, f"March 2023 calibration, n x{run['mult']:g}")
        rows1.append({**score_run(d, run, ev, r), "routing_lag_h": routing_lag(d, run["short"], ev)})
        print({k: rows1[-1][k] for k in ("multiplier", "rmse_m", "nse", "routing_lag_h")}, flush=True)
    pd.DataFrame(rows1).to_csv(d["out"] / "calibration_scores_no_advance.csv", index=False, float_format="%.4f")
    lags = {r["multiplier"]: r["routing_lag_h"] for r in rows1}
    for run in cal_runs(d, "_adv").values():
        lag = lags[run["mult"]]
        flows, _ = event_inflow(rc, ev, lag)
        print(f"{run['short']} (pass 2, inflow advanced {lag} h) ...", flush=True)
        r = run_one(d, run, flows, f"March 2023 calibration, n x{run['mult']:g}, inflow advanced {lag} h")
        rows2.append({**score_run(d, run, ev, r), "inflow_advance_h": lag,
                      "residual_lag_h": routing_lag(d, run["short"], ev) - lag})
        print({k: rows2[-1][k] for k in ("multiplier", "rmse_m", "nse", "offset_m", "range_ratio", "inflow_advance_h",
                                         "peak_time_error_h", "volume_error_pct")}, flush=True)
    t = pd.DataFrame(rows2)
    t.to_csv(d["out"] / "calibration_scores.csv", index=False, float_format="%.4f")
    best = t.loc[t["rmse_m"].idxmin()]
    _, info = event_inflow(rc, ev, int(best["inflow_advance_h"]))
    choice = {"multiplier": float(best["multiplier"]), "geom": best["geom"], "plan": best["plan"],
              "offset_m": float(best["offset_m"]), "rmse_m": float(best["rmse_m"]),
              "inflow_advance_h": int(best["inflow_advance_h"]),
              "at_grid_edge": bool(best["multiplier"] in (t["multiplier"].min(), t["multiplier"].max())),
              "inflow": info, "rule": "lowest stage RMSE on the calibration window (offset fitted per run), inflow "
                                      "advanced by the routing time of the same model"}
    (d["out"] / "calibration_choice.json").write_text(json.dumps(choice, indent=2), encoding="utf-8")
    print(json.dumps(choice, indent=2))


# --------------------------------------------------------------------------------------------- validation runs

def val_runs(d: dict, choice: dict) -> dict:
    runs = {}
    g = choice["geom"]
    runs["p06"] = {"geom": g, "flow": "u02", "short": "val_2503"}
    for i, day in enumerate(d["rc"]["sentinel1"]["steady_dates"]):
        runs[f"p{7 + i:02d}"] = {"geom": g, "flow": f"u{3 + i:02d}", "short": f"steady_{day[5:7]}{day[8:]}", "day": day}
    return runs


def cmd_validate() -> None:
    d = setup()
    rc = d["rc"]
    choice = json.loads((d["out"] / "calibration_choice.json").read_text())
    runs = val_runs(d, choice)
    rows = []
    flows, info = event_inflow(rc, rc["events"]["validation"], choice["inflow_advance_h"])
    rows.append({**run_one(d, runs["p06"], flows, f"24-28 March 2023 validation, n x{choice['multiplier']:g}, inflow advanced {choice['inflow_advance_h']} h"),
                 **{f"inflow_{k}": v for k, v in info.items()}})
    camels = pd.read_csv(CAMELS, parse_dates=["date"]).set_index("date")["flow_obs_m3s"]
    for pid, run in runs.items():
        if "day" not in run:
            continue
        q = float(camels.loc[run["day"]])
        n = rc["sentinel1"]["steady_hours"]
        start = pd.Timestamp(run["day"]) + pd.Timedelta(rc["sentinel1"]["time_local"] + ":00") - pd.Timedelta(hours=n)
        start = start.floor("h")
        flows = pd.Series(q, index=pd.date_range(start, periods=n + 2, freq="h"))
        rows.append({**run_one(d, run, flows, f"steady {run['day']} (CAMELS-PE daily mean {q:.1f} m3/s)"),
                     "steady_q_m3s": q, "day": run["day"]})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(d["out"] / "validation_runs.csv", index=False)


if __name__ == "__main__":
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cmds = {"s1ref": cmd_s1ref, "calibrate": cmd_calibrate, "validate": cmd_validate}
    if len(sys.argv) != 2 or sys.argv[1] not in cmds and sys.argv[1] != "evaluate":
        sys.exit(__doc__)
    if sys.argv[1] == "evaluate":
        spec = importlib.util.spec_from_file_location("ev", REPO_ROOT / "scripts" / "23_ras_evaluate.py")
        ev = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ev)
        ev.main()
    else:
        cmds[sys.argv[1]]()
