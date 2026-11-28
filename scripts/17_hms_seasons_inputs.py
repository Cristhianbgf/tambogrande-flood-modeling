"""Inputs of revision 2 of the HEC-HMS model: CAMELS-PE daily flow, hourly rain per season, PET, season inclusion, DSS.

Needs scripts 07, 08, 11 and 12 (feb2024 event) and Earth Engine (EE_PROJECT) for TerraClimate PET.

1. CAMELS-PE v1.0.1 daily flow of PE_47E0522C (Zenodo doi:10.5281/zenodo.21195425, CC BY 4.0), flow_obs only, to
   data/processed/hms/camels_pe_PE_47E0522C_daily_flow.csv (m3/s with the CAMELS-PE area).
2. Hourly Thiessen rain per subbasin for every season from 1 November of the previous year to 1 May, from the cached SENAMHI
   history (script 08) plus the four gauges 5-20 km outside the basin from the public API (one attempt per request; a failed
   station-year is dropped and declared). Same QC and weights as script 12. Hours with no gauge are set to 0 in the DSS and counted.
3. Season inclusion table (seasons/season_inclusion.csv): written BEFORE any simulation.
4. November climatology of CAMELS-PE flow (initial Linear Reservoir flow of every revised run), initial flows of the older
   models, TerraClimate PET per month (2025: climatology 2015-2024 of the same month), hourly rating-curve flow for 2025.
5. Inputs DSS hec/hms/tambogrande_seasons_inputs.dss and the parameter_sources.csv rows of revision 2.
"""
from __future__ import annotations

import importlib.util
import io
import json
import sys
import tempfile
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

from tambogrande_flood import dss, hms_seasons as hs
from tambogrande_flood.config import PROCESSED_DIR, RAW_DIR, REPO_ROOT, load_config, load_event, mmd_to_m3s, rel
from tambogrande_flood.thiessen import hourly_areal_rain, mask_constant_runs, mask_out_of_range

HMS_DIR = PROCESSED_DIR / "hms"


def load_s12():
    spec = importlib.util.spec_from_file_location("s12", REPO_ROOT / "scripts" / "12_hms_inputs.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def fetch_camels(cfg: dict, sc: dict) -> pd.DataFrame:
    out = REPO_ROOT / sc["camels_daily_csv"]
    if not out.exists():
        with tempfile.TemporaryDirectory() as tmp:
            zp = Path(tmp) / "camels.zip"
            with requests.get(sc["camels_zenodo_zip"], stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(zp, "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
            raw = pd.read_csv(io.BytesIO(zipfile.ZipFile(zp).read(sc["camels_member"])), usecols=["date", "flow_obs"],
                              parse_dates=["date"])
        area = float(cfg["obs"]["area_km2"])
        df = pd.DataFrame({"date": raw["date"].dt.strftime("%Y-%m-%d"), "flow_obs_mm_d": raw["flow_obs"]})
        df["flow_obs_m3s"] = mmd_to_m3s(df["flow_obs_mm_d"], area)
        df = df.dropna(subset=["flow_obs_mm_d"])
        df.to_csv(out, index=False, float_format="%.5f")
    return pd.read_csv(out, parse_dates=["date"])


def season_rain(s12, cfg, sc, year, stations, csv_series, polys, basin, api_log, extra_dir):
    """Hourly areal rain (6 subbasins), gauges reporting per hour and the station table for one season."""
    sw = hs.season_window(year, pd.Timestamp(f"{year}-12-31"))
    hours = pd.date_range(sw["spinup_start"] + pd.Timedelta(hours=1), sw["run_end"], freq="h")
    periods = sorted({t.strftime("%Y%m") for t in hours})
    series = {}
    for sid in stations["station_id"]:
        if sid in csv_series:
            series[sid] = csv_series[sid].reindex(hours)
            continue
        parts, failed = [], False
        for p in periods:
            f = extra_dir / f"{sid}_{p}.json"
            if not f.exists() and not failed:
                time.sleep(cfg["senamhi"]["pause_s"])
                try:
                    r = requests.get(f"{cfg['senamhi']['base_url']}/stations/{sid}/readings", params={"period": p},
                                     timeout=cfg["senamhi"]["request_timeout_s"])
                    ok = r.status_code == 200
                    if ok:
                        f.write_text(json.dumps(r.json(), ensure_ascii=False), encoding="utf-8")
                except requests.RequestException:
                    ok = False
                if not ok:
                    failed = True
                    api_log.append({"season": year, "station_id": sid, "status": f"API request failed at {p}; station dropped for this season"})
            if f.exists():
                parts.append(s12.parse_rain(json.loads(f.read_text(encoding="utf-8"))))
        s = pd.concat(parts) if parts else pd.Series(dtype=float)
        series[sid] = s[~s.index.duplicated()].reindex(hours) if len(s) else pd.Series(np.nan, index=hours)
    mat = pd.DataFrame(series)
    have = mat.columns[mat.notna().any()]
    mat = mat[have]
    mat, bad = mask_out_of_range(mat)
    if len(bad):
        print(f"Season {year}: {len(bad)} hourly rain values outside [0, 100] mm set to missing:")
        print(bad.to_string(index=False))
    mat, qc = mask_constant_runs(mat, 6)
    xy = {r.station_id: (r.x_utm, r.y_utm) for r in stations.itertuples() if r.station_id in have}
    areal, n_used, _ = hourly_areal_rain(mat, xy, polys, basin)
    return areal, n_used, mat, int(qc["hours"].sum()) if len(qc) else 0


def main() -> None:
    cfg = load_config()
    sc = cfg["hms_seasons"]
    h = load_event(cfg, "feb2024")
    out = REPO_ROOT / sc["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    s12 = load_s12()
    cam = fetch_camels(cfg, sc)
    camq = cam.set_index("date")["flow_obs_m3s"]
    last_day = camq.index.max()
    print(f"CAMELS-PE daily flow: {len(cam)} observed days, {camq.index.min():%Y-%m-%d} to {last_day:%Y-%m-%d}")

    sub = gpd.read_file(HMS_DIR / "subbasins.gpkg", layer="subbasins").to_crs(cfg["crs"])
    sub["sb"] = "SB_" + sub["name"]
    basin = sub.geometry.union_all()
    polys = dict(zip(sub["sb"], sub.geometry))
    stations = pd.read_csv(HMS_DIR / "feb2024" / "rain_stations.csv", dtype={"station_id": str})
    hourly = pd.read_csv(REPO_ROOT / sc["rain_hourly_csv"], dtype={"station_id": str}, parse_dates=["time_local"])
    hourly = hourly[hourly["variable"] == "N_LLUVIA"].drop_duplicates(["station_id", "time_local"])
    csv_series = {sid: g.set_index("time_local")["value"] for sid, g in hourly.groupby("station_id")}
    extra_dir = RAW_DIR / "senamhi_buffer20km"
    extra_dir.mkdir(parents=True, exist_ok=True)

    # --- rain per season and inclusion table (before any simulation)
    seasons = sorted(set(sc["candidates"]) | set(sc["calibration_seasons"]))
    areal, n_used, api_log, rows, st_rows = {}, {}, [], [], []
    for y in seasons:
        areal[y], n_used[y], mat, qc_h = season_rain(s12, cfg, sc, y, stations, csv_series, polys, basin, api_log, extra_dir)
        sw = hs.season_window(y, last_day)
        if y in sc["candidates"]:
            r = hs.season_inclusion(n_used[y], camq, sw["score_start"], sw["score_end"], sc["min_gauges"],
                                    sc["min_pct_hours"], sc["min_pct_days"])
            rows.append({"season": y, "score_start": f"{sw['score_start']:%Y-%m-%d}", "score_end": f"{sw['score_end']:%Y-%m-%d}",
                         **r, "gauges_with_data": int(mat.notna().any().sum()), "qc_removed_station_hours": qc_h})
        st_rows.append({"season": y, "gauges_with_data": int(mat.notna().any().sum()),
                        "median_gauges_per_hour": float(n_used[y].median()), "hours_no_gauge_all_window": int((n_used[y] == 0).sum())})
        print(f"season {y}: gauges with data {int(mat.notna().any().sum())}, median per hour {int(n_used[y].median())}")
    inc = pd.DataFrame(rows)
    inc.to_csv(out / "season_inclusion.csv", index=False, float_format="%.2f")
    pd.DataFrame(st_rows + api_log).to_csv(out / "rain_seasons_summary.csv", index=False)
    print("\nSEASON INCLUSION (written before any simulation):")
    print(inc[["season", "pct_hours_ge3_gauges", "pct_camels_days", "camels_days", "scored_days", "included"]].round(1).to_string(index=False))
    if api_log:
        print("API failures:", api_log)
    included = [int(r.season) for r in inc.itertuples() if r.included]

    # --- initial flows
    clim = hs.november_climatology(camq)
    areas = sub.set_index("sb")["area_km2"]
    split = hs.split_by_area(clim["q_m3s"], areas)
    pd.DataFrame({"subbasin": split.index, "area_km2": areas.values, "initial_flow_m3s": split.values,
                  "total_m3s": clim["q_m3s"], "n_days": clim["n_days"], "years": str(clim["years"])}).to_csv(
        out / "spinup_initial_flow.csv", index=False, float_format="%.5f")
    print(f"\nNovember climatology of CAMELS-PE: {clim['q_m3s']:.2f} m3/s from {clim['n_days']} days {clim['years']}")
    old = []
    for y in included + [2024]:
        q, src = hs.old_rule_initial_flow(camq, pd.Timestamp(f"{y}-01-01"), clim["q_m3s"])
        old.append({"season": y, "initial_flow_m3s": q, "source": src})
    pd.DataFrame(old).to_csv(out / "old_model_initial_flow.csv", index=False, float_format="%.5f")
    print(pd.DataFrame(old).round(3).to_string(index=False))

    # --- PET (TerraClimate; months after the last one available use the 2015-2024 climatology of the same month)
    months = sorted({f"{yy}-{mm:02d}" for y in included + sc["calibration_seasons"]
                     for yy, mm in [(y - 1, 11), (y - 1, 12), (y, 1), (y, 2), (y, 3), (y, 4)]})
    last_tc = "2024-12"
    pet, pet_src = {}, {}
    for mo in months:
        if mo <= last_tc:
            pet[mo] = s12.terraclimate_pet(sub, mo)["pet_mm_month"]
            pet_src[mo] = "TerraClimate"
        else:
            vals = [s12.terraclimate_pet(sub, f"{yy}-{mo[5:]}")["pet_mm_month"] for yy in range(2015, 2025)]
            pet[mo] = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
            pet_src[mo] = "TerraClimate climatology 2015-2024 of the same month (month not yet published)"
    prow = [{"month": mo, "node": k, "subbasin": "SB_" + k, "pet_mm_month": v, "source": pet_src[mo]}
            for mo in months for k, v in pet[mo].items()]
    pd.DataFrame(prow).to_csv(out / "pet_monthly.csv", index=False, float_format="%.3f")
    print(f"PET months: {len(months)} ({sum(1 for m in months if pet_src[m] != 'TerraClimate')} from the climatology)")

    # --- hourly rating-curve flow for 2025 (secondary check) and for the whole 2025 season
    sw25 = hs.season_window(2025, last_day)
    hrs25 = pd.date_range(pd.Timestamp("2025-01-01 00:00"), sw25["score_end"] + pd.Timedelta(hours=23), freq="h")
    if 2025 in included:
        flow25, fit = s12.hourly_q_from_level(cfg, h, hrs25)
        flow25.to_csv(out / "observed_flow_hourly_2025.csv", float_format="%.4f", date_format="%Y-%m-%d %H:%M:%S")
        print(f"2025 rating-curve hourly Q: {int(flow25['q_m3s'].notna().sum())} of {len(flow25)} hours")

    # --- DSS
    out_dss = REPO_ROOT / sc["inputs_dss"]
    dss.reset(out_dss)
    paths = []
    for y in included + sc["calibration_seasons"]:
        d_part = f"{y - 1}-11-01"
        for sb in areal[y].columns:
            ser = areal[y][sb].fillna(0.0)                    # hours with no gauge at all: 0 mm (counted in the table)
            pn = f"/TAMBOGRANDE/{sb.upper()}/PRECIP-INC/01NOV{y - 1}/1HOUR/OBS-THIESSEN-S{y}/"
            dss.write_regular(out_dss, pn, ser.index, ser.to_numpy(), "MM", "PER-CUM")
            back, _, _ = dss.read_regular(out_dss, pn)
            assert np.allclose(back.reindex(ser.index).to_numpy(float), ser.to_numpy(float), atol=1e-4), pn
            paths.append({"season": y, "subbasin": sb, "pathname": pn})
    pd.DataFrame(paths).to_csv(out / "dss_pathnames_seasons.csv", index=False)
    print(f"Wrote {rel(out_dss)}: {len(paths)} records")

    # --- parameter_sources.csv rows of revision 2 (replaced on every run)
    src_f = HMS_DIR / "parameter_sources.csv"
    src = pd.read_csv(src_f)
    mine = ["R2 gw_coefficient_h", "R2 initial_deficit_mm", "R2 baseflow_initial_q_m3s", "R2 pet_mNN_mm_month", "R2 calibration bounds"]
    src = src[~src["parameter"].isin(mine)]
    new = pd.DataFrame([
        (mine[0], "Linear Reservoir routing coefficient (hours), one layer, same for every subbasin; calibrated in [50, 5000] h",
         "HEC-HMS Technical Reference, Linear Reservoir baseflow; the layer is fed by Deficit and Constant percolation", "calibrated"),
        (mine[1], "Initial deficit = maximum deficit on 1 November of the previous year (end of the dry season)",
         "Rule fixed in advance; replaces the 'initial deficit fraction' parameter", "rule"),
        (mine[2], f"Mean of all November CAMELS-PE days available ({clim['n_days']} days, years {clim['years']}): "
         f"{clim['q_m3s']:.2f} m3/s, shared by subbasin area; same value for every run (sensitivity x0.5 and x2)",
         "CAMELS-PE (SENAMHI) v1.0.1, Zenodo doi:10.5281/zenodo.21195425, CC BY 4.0; a climatology, not the flow of that November", "rule"),
        (mine[3], "TerraClimate monthly PET per subbasin for every simulated month (seasons/pet_monthly.csv); Jan-Apr 2025: mean of "
         "2015-2024 of the same month because the Earth Engine collection ends in 2024-12",
         "Abatzoglou et al. (2018), Sci. Data 5, 170191; ~4 km model product", "retrieved"),
        (mine[4], "tc_up x[0.3,3], tc_low x[0.2,3], R/Tc [0.2,4], CR_up x[0.25,4], CR_low x[0.25,4], max deficit x[0.5,3], "
         "reach lag x[0.5,2.5], gw coefficient [50,5000] h", "fixed before any result", "rule")],
        columns=["parameter", "source", "caveat", "status"])
    pd.concat([src, new], ignore_index=True).to_csv(src_f, index=False)
    print("Updated", rel(src_f))


if __name__ == "__main__":
    main()
