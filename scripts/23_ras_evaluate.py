"""Score the HEC-RAS runs of script 22 (called by ``python scripts/22_ras_runs.py evaluate``).

1. Validation stage scores (24-28 March, offset fixed from the calibration) and the volume balance of every run.
2. Sentinel-1 check at 18:44 local on 10 March (calibration run, chosen multiplier) and 22 March (steady run at the
   CAMELS-PE daily mean). The change rule of script 04 (VV drop < -3 dB and VV < -16 dB) equals VV < -16 dB wherever
   the pre-event VV is >= -13 dB, so the comparison keeps only those pixels, inside the 2D area and outside the
   script 04 exclusion mask (JRC occurrence > 80 %, HAND > 15 m). Model wet = depth > depth_wet_m on the 30 m terrain,
   repeated onto the 10 m Sentinel-1 grid.
3. Maximum depth of the March 2023 event (calibration window) as a GeoTIFF, the stage series and the Sentinel-1
   agreement rasters used by scripts/25_ras_figures.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.features import rasterize

from tambogrande_flood import ras
from tambogrande_flood.config import PROCESSED_DIR, REPO_ROOT, load_config

HOURLY = PROCESSED_DIR / "tambogrande_hourly_q_from_rating.csv"


def load():
    cfg = load_config()
    rc = cfg["hec_ras"]
    out = REPO_ROOT / rc["out_dir"]
    proj = REPO_ROOT / rc["project_dir"]
    return cfg, rc, out, proj


def ws_at(res: dict, t: pd.Timestamp) -> np.ndarray:
    """Cell water surface at time t, linear between the two output hours around it."""
    times = res["times"]
    i = int(np.searchsorted(times, t))
    if i == 0 or i >= len(times):
        raise ValueError(f"{t} outside the run")
    t0, t1 = times[i - 1], times[i]
    f = (t - t0) / (t1 - t0)
    return (1 - f) * res["ws"][i - 1] + f * res["ws"][i]


def volume_balance(res: dict, up: str, dn: str) -> dict:
    q = pd.DataFrame({k: v[:, 1] for k, v in res["bc"].items()}, index=res["times"])
    dt = 3600.0
    vin, vout = float(q[up].sum() * dt), float(q[dn].sum() * dt)
    return {"inflow_hm3": vin / 1e6, "outflow_hm3": vout / 1e6, "outflow_over_inflow": vout / vin}


def main() -> None:
    cfg, rc, out, proj = load()
    name, area = rc["project_name"], rc["area_name"]
    up, dn = rc["boundary"]["upstream"]["name"], rc["boundary"]["downstream"]["name"]
    choice = json.loads((out / "calibration_choice.json").read_text())
    cal = pd.read_csv(out / "calibration_scores.csv")
    vruns = pd.read_csv(out / "validation_runs.csv")
    obs = pd.read_csv(HOURLY, parse_dates=["time_local"]).set_index("time_local")

    # ---- gauge cell (same rule as script 22)
    st = pd.read_csv(PROCESSED_DIR / "senamhi_stations.csv").set_index("station_id").loc[cfg["senamhi"]["gauge_station_id"]]
    gx, gy = Transformer.from_crs(4326, cfg["crs"], always_xy=True).transform(st["longitude"], st["latitude"])

    def gauge(pid):
        res = ras.read_results(proj / f"{pid}.p01.hdf", area)
        k = ras.gauge_cell(res["xy"], res["min_elev"], gx, gy, rc["gauge_search_radius_m"])
        return res, pd.Series(res["ws"][:, k], index=res["times"])

    # ---- validation stage, offset fixed from the calibration
    res_v, sim_v = gauge("val_2503")
    w = slice(*rc["events"]["validation"]["score"])
    val = ras.stage_scores(obs["level_m"].loc[w], sim_v.loc[w], offset=choice["offset_m"])
    val_refit = ras.stage_scores(obs["level_m"].loc[w], sim_v.loc[w])
    wf = slice(rc["events"]["validation"]["start"], rc["events"]["validation"]["score"][1])
    val_full = ras.stage_scores(obs["level_m"].loc[wf], sim_v.loc[wf], offset=choice["offset_m"])
    res_c, sim_c = gauge(choice["plan"])
    wc = slice(*rc["events"]["calibration"]["score"])
    cal_best = ras.stage_scores(obs["level_m"].loc[wc], sim_c.loc[wc])
    stage = pd.DataFrame([{"window": "calibration (offset fitted)", **cal_best},
                          {"window": "validation (offset fixed from calibration)", **val},
                          {"window": "validation from the first event hour, rising limb included (offset fixed)", **val_full},
                          {"window": "validation (offset refitted, for reference)", **val_refit}])
    stage.to_csv(out / "stage_scores.csv", index=False, float_format="%.4f")

    balance = []
    for pid in list(cal["plan"]) + list(vruns["plan"]):
        r = ras.read_results(proj / f"{pid}.p01.hdf", area)
        balance.append({"plan": pid, **volume_balance(r, up, dn)})
    pd.DataFrame(balance).merge(pd.concat([cal[["plan", "volume_error_pct", "runtime_s"]],
                                           vruns[["plan", "volume_error_pct", "runtime_s"]]]), on="plan") \
        .to_csv(out / "volume_balance.csv", index=False, float_format="%.4f")

    # ---- grids: terrain 30 m, perimeter, Sentinel-1 10 m
    with rasterio.open(REPO_ROOT / rc["dem"]) as r:
        terrain, tr30, prof30 = r.read(1), r.transform, r.profile
    perim = gpd.read_file(out / "perimeter.gpkg").geometry.iloc[0]
    inside30 = rasterize([(perim, 1)], out_shape=terrain.shape, transform=tr30, fill=0).astype(bool)
    cell_idx = ras.cell_index_grid(res_c["xy"], tr30, terrain.shape, inside30)
    with rasterio.open(out / "s1_pre_vv_orbit91.tif") as r:
        pre_vv, tr10 = r.read(1), r.transform
    with rasterio.open(out / "s1_excluded.tif") as r:
        excluded = r.read(1).astype(bool)
    if pre_vv.shape != (terrain.shape[0] * 3, terrain.shape[1] * 3):
        raise ValueError("the Sentinel-1 grid is not the 30 m terrain grid split in 3 x 3")
    up3 = lambda a: np.repeat(np.repeat(a, 3, axis=0), 3, axis=1)
    inside10 = up3(inside30)
    domain = inside10 & (pre_vv >= rc["sentinel1"]["pre_clear_db"]) & ~excluded

    with rasterio.open(REPO_ROOT / rc["landcover"]) as r:
        wc10 = r.read(1)
    if wc10.shape != pre_vv.shape:
        raise ValueError("WorldCover and Sentinel-1 grids differ")
    s1_rows, maps, fa_rows, fa_depth, steady_balance = [], {}, [], {}, {}
    t_local = rc["sentinel1"]["time_local"]
    steady = vruns.dropna(subset=["day"]) if "day" in vruns else vruns.iloc[0:0]
    cases = [("2023-03-10", res_c, f"calibration run {choice['plan']}")]
    for _, r in steady.iterrows():
        cases.append((r["day"], ras.read_results(proj / f"{r['plan']}.p01.hdf", area),
                      f"steady run {r['plan']} at {r['steady_q_m3s']:.1f} m3/s"))
    for day, res, src in cases:
        t = pd.Timestamp(f"{day} {t_local}")
        depth = ras.depth_grid(ws_at(res, t), cell_idx, terrain)
        with rasterio.open(PROCESSED_DIR / f"s1_flood_{day}.tif") as r:
            s1 = r.read(1) == 1
        q_t = float(np.interp(t.value, res["times"].astype("datetime64[ns]").asi8, res["bc"][up][:, 1]))
        q_obs = obs["q_m3s"].reindex(obs.index.union([t])).interpolate(method="time").loc[t]
        q_gauge = round(float(q_obs), 1) if np.isfinite(q_obs) else float("nan")
        for thr in [rc["sentinel1"]["depth_wet_m"]] + rc["sentinel1"]["depth_wet_sensitivity_m"]:
            wet10 = up3(np.nan_to_num(depth, nan=0.0) > thr)
            c = ras.contingency(wet10, s1, domain)
            if thr == rc["sentinel1"]["depth_wet_m"]:
                fa, hit = domain & wet10 & ~s1, domain & wet10 & s1
                for code, (cls, _) in rc["manning_base"].items():
                    m = wc10 == int(code)
                    fa_rows.append({"date": day, "worldcover_class": cls, "domain_km2": (domain & m).sum() * 100 / 1e6,
                                    "s1_water_km2": (domain & s1 & m).sum() * 100 / 1e6,
                                    "hits_km2": (hit & m).sum() * 100 / 1e6, "false_alarms_km2": (fa & m).sum() * 100 / 1e6})
                d10 = up3(np.nan_to_num(depth, nan=0.0))
                fa_depth[day] = {"false_alarm_depth_m_q25_q50_q75": np.quantile(d10[fa], [0.25, 0.5, 0.75]).round(2).tolist(),
                                 "hit_depth_m_q25_q50_q75": np.quantile(d10[hit], [0.25, 0.5, 0.75]).round(2).tolist()}
            if res is not res_c:   # steady run: no gauge reading at the scene time, record outflow / inflow balance
                q_dn = float(np.interp(t.value, res["times"].astype("datetime64[ns]").asi8, res["bc"][dn][:, 1]))
                steady_balance[day] = {"inflow_m3s": round(q_t, 2), "outflow_m3s": round(q_dn, 2)}
            s1_rows.append({"date": day, "source": src, "gauge_flow_m3s": q_gauge if res is res_c else float("nan"),
                            "boundary_inflow_m3s": round(q_t, 1), "depth_wet_m": thr,
                            "domain_km2": domain.sum() * 100 / 1e6,
                            "s1_flooded_in_domain_km2": (s1 & domain).sum() * 100 / 1e6,
                            "model_wet_in_domain_km2": (wet10 & domain).sum() * 100 / 1e6,
                            "s1_flooded_in_2d_area_km2": (s1 & inside10).sum() * 100 / 1e6,
                            "model_wet_in_2d_area_km2": (wet10 & inside10).sum() * 100 / 1e6, **c})
        maps[day] = (up3(np.nan_to_num(depth, nan=0.0) > rc["sentinel1"]["depth_wet_m"]), s1)
    s1t = pd.DataFrame(s1_rows)
    s1t.to_csv(out / "s1_comparison.csv", index=False, float_format="%.4f")
    pd.DataFrame(fa_rows).to_csv(out / "s1_false_alarms_by_class.csv", index=False, float_format="%.4f")
    (out / "s1_depths.json").write_text(json.dumps({**fa_depth, "steady_balance_at_scene_time": steady_balance}, indent=2),
                                        encoding="utf-8")

    # ---- maximum depth of the event
    wmask = (res_c["times"] >= pd.Timestamp(rc["events"]["calibration"]["score"][0]))
    ws_max = res_c["ws"][wmask].max(axis=0)
    q_in = res_c["bc"][up][:, 1]
    t_peak = res_c["times"][wmask][int(np.argmax(q_in[wmask]))]
    depth_max = ras.depth_grid(ws_max, cell_idx, terrain)
    prof = prof30.copy()
    prof.update(dtype="float32", nodata=-9999.0, compress="deflate")
    with rasterio.open(out / "max_depth_mar2023.tif", "w", **prof) as dst:
        dst.write(np.where(np.isnan(depth_max), -9999.0, depth_max).astype("float32"), 1)
    # ---- channel bed in the terrain: lowest FABDEM cell of the MERIT channel every 300 m along x
    from rasterio.warp import Resampling, reproject
    upa = np.zeros_like(terrain)
    with rasterio.open(REPO_ROOT / rc["upa"]) as r:
        reproject(r.read(1), upa, src_transform=r.transform, src_crs=r.crs, dst_transform=tr30, dst_crs=prof30["crs"],
                  resampling=Resampling.max)
    river = upa >= rc["river_upa_km2"]
    x0, x1 = rc["cut_box"][0], rc["cut_box"][2]
    prof_rows = []
    for j in range(terrain.shape[1]):
        x = tr30.c + (j + 0.5) * tr30.a
        rows = np.flatnonzero(river[:, j])
        if x0 <= x <= x1 and rows.size and j % 10 == 0:
            prof_rows.append({"x_m": x, "bed_min_m": float(terrain[rows, j].min())})
    bed = pd.DataFrame(prof_rows).sort_values("x_m")
    bed.to_csv(out / "channel_bed_profile.csv", index=False, float_format="%.2f")
    rises = bed["bed_min_m"].diff().iloc[1:]          # going upstream (west to east) the bed should only rise
    # channel length from the inflow boundary to the channel cell nearest the gauge (8-connected path, MERIT channel)
    ub = rc["boundary"]["upstream"]
    col = int((ub["x"] - tr30.a - tr30.c) / tr30.a)
    rws = np.flatnonzero(river[:, col])
    rws = rws[np.abs(tr30.f + (rws + 0.5) * tr30.e - ub["river_y"]) <= rc["boundary"]["half_width_m"]]
    up_cell = (int(rws[np.argmin(terrain[rws, col])]), col)
    rr, cc = np.nonzero(river)
    kk = int(np.argmin(np.hypot(tr30.c + (cc + 0.5) * tr30.a - gx, tr30.f + (rr + 0.5) * tr30.e - gy)))
    to_gauge = ras.channel_slope(terrain, river, abs(tr30.a), up_cell, (int(rr[kk]), int(cc[kk])))
    px_km2 = abs(tr30.a * tr30.e) / 1e6
    thr = rc["sentinel1"]["depth_wet_m"]
    summary = {"chosen_multiplier": choice["multiplier"], "offset_m": choice["offset_m"],
               "staff_zero_elevation_m": -choice["offset_m"],
               "max_depth_wet_km2": float((depth_max > thr).sum() * px_km2),
               "max_depth_over_1m_km2": float((depth_max > 1.0).sum() * px_km2),
               "max_depth_over_2m_km2": float((depth_max > 2.0).sum() * px_km2),
               "inflow_peak_time": str(t_peak), "inflow_peak_m3s": float(res_c["bc"][up][:, 1].max()),
               "bed_profile_steps": int(len(rises)), "bed_profile_steps_downhill_going_upstream": int((rises < 0).sum()),
               "bed_profile_largest_drop_going_upstream_m": float(-rises.min()),
               "channel_km_boundary_to_gauge": round(to_gauge["length_m"] / 1000, 1),
               "straight_km_boundary_to_gauge": round(float(np.hypot(ub["x"] - gx, ub["river_y"] - gy)) / 1000, 1)}
    (out / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # ---- series and agreement maps for the figures (scripts/25_ras_figures.py)
    off = choice["offset_m"]
    ser = pd.DataFrame({"observed_level_m": obs["level_m"], "observed_flow_m3s": obs["q_m3s"]})
    ser = ser.join(pd.Series(sim_c.values + off, index=sim_c.index, name="simulated_level_calibration_m"), how="outer")
    ser = ser.join(pd.Series(sim_v.values + off, index=sim_v.index, name="simulated_level_validation_m"), how="outer")
    ser.loc["2023-03-01":"2023-03-31"].to_csv(out / "stage_series.csv", index_label="time_local", float_format="%.3f")
    prof10 = {"driver": "GTiff", "dtype": "uint8", "count": 1, "width": pre_vv.shape[1], "height": pre_vv.shape[0],
              "crs": prof30["crs"], "transform": tr10, "compress": "deflate", "nodata": 0}
    for day, (wet, s1) in maps.items():
        cls = np.zeros(wet.shape, dtype="uint8")          # 0 outside the 2D area
        cls[inside10] = 1                                  # inside, not compared
        cls[domain] = 2                                    # compared, dry in both
        cls[domain & wet & s1] = 3                         # wet in both
        cls[domain & ~wet & s1] = 4                        # Sentinel-1 only
        cls[domain & wet & ~s1] = 5                        # model only
        with rasterio.open(out / f"s1_agreement_{day}.tif", "w", **prof10) as dst:
            dst.write(cls, 1)
    print(stage.to_string(index=False))
    print(s1t.to_string(index=False))
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
