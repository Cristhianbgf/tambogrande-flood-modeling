"""Inputs for the event HEC-HMS model: hyetographs, observed flow, initial loss/baseflow table, DSS file.

Needs scripts 05, 06, 06b, 07 and 11 to have run. Earth Engine (EE_PROJECT) is used for the IMERG totals per
subbasin and the SENAMHI public API for rain gauges between 5 and 20 km outside the basin.

Rainfall
* Subbasin-mean hourly rain by Thiessen polygons of the SENAMHI automatic rain gauges inside the basin plus
  hms.rain_stations_buffer_km, rebuilt every hour from the gauges that have a reading that hour. Missing
  readings are not filled and the gauges are not corrected with IMERG.
* Convention: the reading stamped t (local time, UTC-5) is the depth fallen in (t-1, t]. This is an
  assumption: the API does not say it. The level forecast (script 10) delayed rain by 1 h only for causal
  safety. In the DSS the PER-CUM value is stamped at the end of its hour, which matches the convention.

Rain QC: runs of 6 or more identical non-zero hourly values of one gauge are treated as missing (a stuck
sensor); the hours removed and the change in totals are printed and saved.

Observed flow: hourly Q at Tambo Grande from the rating curve (script 07), gaps kept as missing and the
extrapolation flag kept; daily CAMELS-PE Q for volume checks. The record holds 583 values between the
first (07 March 17:00) and the last (31 March 23:00) observed hour, 77 of them internal gaps; nothing
before 07 March 17:00 is observed.

Canopy and evapotranspiration (so that the Deficit and Constant soil layer can recover): Simple Canopy
starting values by land cover and March 2023 potential evapotranspiration per subbasin from TerraClimate
(Abatzoglou et al., 2018).

Loss and baseflow tables are starting values for calibration; each parameter has its source in
parameter_sources.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import ee
import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from shapely.ops import unary_union

from tambogrande_flood import dss, hydro
from tambogrande_flood import hms_project as hp, rating
from tambogrande_flood.config import FIGURES_DIR, PROCESSED_DIR, RAW_DIR, REPO_ROOT, load_config, load_event, rel
from tambogrande_flood.gee import init_ee
from tambogrande_flood.manifest import register
from tambogrande_flood.thiessen import hourly_areal_rain, mask_constant_runs, mask_out_of_range, thiessen_cells

HMS_DIR = PROCESSED_DIR / "hms"
EXTRA_DIR = RAW_DIR / "senamhi_buffer20km"
IMERG = "NASA/GPM_L3/IMERG_V07"


# ------------------------------------------------------------------------------ rain gauges
def api_get(cfg: dict, url: str, params: dict | None = None) -> dict:
    s = cfg["senamhi"]
    for attempt in range(4):
        time.sleep(s["pause_s"])
        try:
            r = requests.get(url, params=params, timeout=s["request_timeout_s"])
            if r.status_code == 200:
                return r.json()
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"SENAMHI request failed: {url} {params}")


def parse_rain(js: dict) -> pd.Series:
    """Hourly N_LLUVIA readings of one API response, indexed by local time (null readings dropped)."""
    out = {}
    for rd in (js.get("data") or {}).get("readings", []):
        t = datetime.strptime(f"{rd['date']} {rd['time']}", "%d/%m/%Y %H:%M")
        for v in rd["values"]:
            if v["column"] == "N_LLUVIA" and v["value"] is not None:
                out[pd.Timestamp(t)] = float(v["value"])
    return pd.Series(out, dtype=float)


def collect_rain(cfg: dict, basin_geom, hours: pd.DatetimeIndex, hourly_csv: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Station table and hourly rain matrix (rows = hours, columns = station ids) for the window."""
    s, h = cfg["senamhi"], cfg["hms"]
    crs = cfg["crs"]
    actives = pd.DataFrame(api_get(cfg, f"{s['base_url']}/stations/actives")["data"])
    actives = actives[actives["categoryAbbreviation"].isin(s["categories"])].copy()
    actives["latitude"] = actives["latitude"].astype(float)
    actives["longitude"] = actives["longitude"].astype(float)
    g = gpd.GeoDataFrame(actives, geometry=gpd.points_from_xy(actives["longitude"], actives["latitude"]),
                         crs="EPSG:4326").to_crs(crs)
    g["dist_km"] = g.geometry.distance(basin_geom) / 1000.0
    sel = g[g["dist_km"] <= h["rain_stations_buffer_km"]].copy()
    hourly = pd.read_csv(hourly_csv, dtype={"station_id": str}, parse_dates=["time_local"])
    hourly = hourly[hourly["variable"] == "N_LLUVIA"]
    have_cached = set(hourly["station_id"])
    series = {}
    periods = sorted({t.strftime("%Y%m") for t in hours})
    EXTRA_DIR.mkdir(parents=True, exist_ok=True)
    n_new = 0
    for sid in sel["stationId"]:
        if sid in have_cached:
            sub = hourly[hourly["station_id"] == sid].drop_duplicates("time_local").set_index("time_local")["value"]
            series[sid] = sub
            continue
        parts = []
        for p in periods:
            f = EXTRA_DIR / f"{sid}_{p}.json"
            if not f.exists():
                js = api_get(cfg, f"{s['base_url']}/stations/{sid}/readings", {"period": p})
                f.write_text(json.dumps(js, ensure_ascii=False), encoding="utf-8")
                n_new += 1
            parts.append(parse_rain(json.loads(f.read_text(encoding="utf-8"))))
        series[sid] = pd.concat(parts) if parts else pd.Series(dtype=float)
    if n_new:
        register(EXTRA_DIR, "SENAMHI public API (station readings, raw JSON per station-month)",
                 f"{periods[0]}..{periods[-1]}", "hourly", "scripts/12_hms_inputs.py",
                 f"Rain gauges 5-{h['rain_stations_buffer_km']} km outside the basin; downloaded "
                 f"{datetime.now(timezone.utc):%Y-%m-%d}; times are local (UTC-5, assumed); gaps not filled")
    mat = pd.DataFrame({sid: s_.reindex(hours) for sid, s_ in series.items()})
    n = mat.notna().sum()
    tab = pd.DataFrame({"station_id": sel["stationId"].values, "name": sel["name"].str.strip().values,
                        "category": sel["categoryAbbreviation"].values, "longitude": sel["longitude"].values,
                        "latitude": sel["latitude"].values, "altitude_m": sel["altitude"].values,
                        "x_utm": sel.geometry.x.values, "y_utm": sel.geometry.y.values,
                        "dist_to_basin_km": sel["dist_km"].values})
    tab["inside_basin"] = tab["dist_to_basin_km"] == 0
    tab["hours_with_data"] = tab["station_id"].map(n).fillna(0).astype(int)
    tab["pct_hours"] = (100 * tab["hours_with_data"] / len(hours)).round(1)
    tab["used"] = tab["hours_with_data"] > 0
    return tab.sort_values(["dist_to_basin_km", "station_id"]).reset_index(drop=True), mat


# ------------------------------------------------------------------------------ IMERG per subbasin
def imerg_subbasin_totals(sub: gpd.GeoDataFrame, t0_utc: str, t1_utc: str) -> dict:
    out = RAW_DIR / "imerg_subbasin_totals.json"
    key = {"names": list(sub["name"]), "areas": [round(a, 3) for a in sub["area_km2"]], "t0": t0_utc, "t1": t1_utc}
    if out.exists():
        c = json.loads(out.read_text(encoding="utf-8"))
        if c.get("key") == key:
            return c
    init_ee()
    geo = sub.to_crs("EPSG:4326")
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry(g.__geo_interface__, None, False), {"name": n})
                               for n, g in zip(geo["name"], geo.geometry)])
    coll = ee.ImageCollection(IMERG).filterDate(t0_utc, t1_utc).select("precipitation")
    total = coll.map(lambda im: im.multiply(0.5)).sum()      # 30-min steps: mm/h x 0.5 h
    n_steps = coll.size().getInfo()
    res = total.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=11132)
    vals = {f["properties"]["name"]: f["properties"]["mean"] for f in res.getInfo()["features"]}
    data = {"key": key, "n_steps": n_steps, "total_mm": vals}
    out.write_text(json.dumps(data, indent=1), encoding="utf-8")
    register(out, f"{IMERG} band precipitation, sum of 30-min depths per subbasin (area-weighted pixel mean)",
             f"{t0_utc}..{t1_utc} UTC", "0.1 deg", "scripts/12_hms_inputs.py",
             f"{n_steps} half-hour steps; compared with gauge totals over the same local period")
    return data


# ------------------------------------------------------------------------------ TerraClimate PET
def terraclimate_pet(sub: gpd.GeoDataFrame, month: str = "2023-03") -> dict:
    """Mean potential evapotranspiration of the month per subbasin, mm/month (TerraClimate band pet x 0.1)."""
    out = RAW_DIR / ("terraclimate_pet_subbasins.json" if month == "2023-03" else f"terraclimate_pet_subbasins_{month}.json")
    key = {"names": list(sub["name"]), "areas": [round(a, 3) for a in sub["area_km2"]], "month": month}
    if out.exists():
        c = json.loads(out.read_text(encoding="utf-8"))
        if c.get("key") == key:
            return c
    init_ee()
    geo = sub.to_crs("EPSG:4326")
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry(g.__geo_interface__, None, False), {"name": n})
                               for n, g in zip(geo["name"], geo.geometry)])
    t0 = pd.Timestamp(month + "-01")
    img = (ee.ImageCollection("IDAHO_EPSCOR/TERRACLIMATE")
           .filterDate(t0.strftime("%Y-%m-%d"), (t0 + pd.offsets.MonthBegin(1)).strftime("%Y-%m-%d"))
           .select("pet").first().multiply(0.1))
    res = img.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=4638)
    vals = {f["properties"]["name"]: f["properties"]["mean"] for f in res.getInfo()["features"]}
    data = {"key": key, "pet_mm_month": vals}
    out.write_text(json.dumps(data, indent=1), encoding="utf-8")
    register(out, "IDAHO_EPSCOR/TERRACLIMATE band pet (scale 0.1, mm/month), mean per subbasin", month,
             "~4 km, monthly", "scripts/12_hms_inputs.py",
             "Abatzoglou, Dobrowski, Parks & Hegewisch (2018), Sci. Data 5, 170191")
    return data


# ------------------------------------------------------------------------------ figures
def make_map(sub, reaches, nodes, tab, cfg, cells):
    fig, ax = plt.subplots(figsize=(8.5, 9.5))
    sub.plot(ax=ax, column="name", cmap="Pastel1", edgecolor="0.3", linewidth=0.8, legend=False)
    for name, geom in zip(sub["name"], sub.geometry):
        p = geom.representative_point()
        ax.annotate(f"{name}\n{sub.loc[sub['name'] == name, 'area_km2'].iloc[0]:.0f} km2", (p.x, p.y),
                    ha="center", fontsize=7.5, color="0.15")
    lines = unary_union([c.boundary for c in cells.values()])      # shared edges drawn once
    gpd.GeoSeries([lines], crs=cfg["crs"]).plot(ax=ax, color="#2b6cb0", linewidth=0.9, linestyle="--")
    reaches.plot(ax=ax, color="#08519c", linewidth=1.6)
    used = tab[tab["used"]]
    ax.scatter(used["x_utm"], used["y_utm"], marker="^", s=38, color="#2b6cb0", edgecolor="k", linewidth=0.5,
               zorder=5, label="Rain gauge used (Thiessen polygons dashed)")
    for _, r in used.iterrows():
        ax.annotate(r["name"].title(), (r["x_utm"], r["y_utm"]), fontsize=5.5, xytext=(3, 3),
                    textcoords="offset points", color="#08306b")
    unused = tab[~tab["used"]]
    if len(unused):
        ax.scatter(unused["x_utm"], unused["y_utm"], marker="x", s=30, color="0.4", label="Rain gauge without data")
    nodes.plot(ax=ax, color="#c53030", markersize=55, edgecolor="k", zorder=6, label="Gauge node (subbasin outlet)")
    ax.set_title("Piura River to Tambo Grande: subbasins, nodes, rain gauges and Thiessen polygons\n"
                 "(polygons use all gauges with data; each hour uses only the gauges reporting)", fontsize=10)
    ax.set_xlabel("Easting (m, UTM 17S)")
    ax.set_ylabel("Northing (m)")
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.95)
    ax.set_aspect("equal")
    fig.tight_layout()
    out = FIGURES_DIR / "hms_subbasin_map.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    return out


def make_hyetographs(hyet, flow, names, label="March 2023", fname="hms_hyetographs_hydrograph.png"):
    n = len(names)
    fig, axes = plt.subplots(n + 1, 1, figsize=(11, 1.55 * n + 3.4), sharex=True,
                             gridspec_kw={"height_ratios": [1] * n + [2.2]})
    t = hyet.index
    for ax, name in zip(axes[:-1], names):
        ax.bar(t - pd.Timedelta(hours=1), hyet[name], width=pd.Timedelta(hours=1), align="edge", color="#2b6cb0", linewidth=0)
        ax.set_ylabel("mm/h", fontsize=8)
        ax.invert_yaxis()
        ax.text(0.005, 0.1, f"{name}  (total {hyet[name].sum():.0f} mm)", transform=ax.transAxes, fontsize=8)
        ax.tick_params(labelsize=7)
    ax = axes[-1]
    obs = flow["q_m3s"]
    ext = flow["extrapolated"].astype(bool)
    ax.plot(flow.index, obs, color="k", lw=1.1, label="Observed Q (rating curve, gaps left empty)")
    ax.scatter(flow.index[ext & obs.notna()], obs[ext & obs.notna()], s=7, color="#c53030", zorder=4,
               label="Above the rating-curve fit range (extrapolated)")
    ax.set_ylabel("Q (m3/s)")
    ax.set_xlabel("Local time (UTC-5); rain stamped at the end of the hour it covers")
    ax.legend(fontsize=8, loc="upper left")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d-%b"))
    ax.set_xlim(hyet.index[0] - pd.Timedelta(hours=1), hyet.index[-1])
    fig.suptitle("Thiessen hourly rain per subbasin and observed flow at Tambo Grande, " + label, fontsize=10)
    fig.tight_layout()
    out = FIGURES_DIR / fname
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


# ------------------------------------------------------------------------------ main
def hourly_q_from_level(cfg: dict, h: dict, hours: pd.DatetimeIndex) -> tuple[pd.DataFrame, dict]:
    """Hourly Q at the gauge from its hourly level with the rating curve of script 07 (fitted on 2023 only).

    The curve is refitted here from the same pairs script 07 uses (daily mean level of 2023 days with enough hours
    against the CAMELS-PE daily Q) and checked against the March 2023 hourly record of script 07. Hours whose level is
    outside the range of the fitted daily-mean levels are flagged ``extrapolated``. Gaps stay missing.
    """
    import importlib.util
    from tambogrande_flood.forecast import qc_mask
    spec = importlib.util.spec_from_file_location("rating07", REPO_ROOT / "scripts" / "07_rating_curve.py")
    r07 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r07)
    gauge = cfg["senamhi"]["gauge_station_id"]
    hist = pd.read_csv(PROCESSED_DIR / "senamhi_hourly.csv", parse_dates=["time_local", "time_utc"])
    daily_q = pd.read_csv(PROCESSED_DIR / "tambogrande_daily_q.csv", parse_dates=["date"])
    daily_q = daily_q[daily_q["flag"] == 1][["date", "flow_obs_m3s"]].rename(columns={"flow_obs_m3s": "q_obs"})
    pairs = r07.daily_level(hist, gauge, cfg["obs"]["rating_min_hours_per_day"]).merge(daily_q, on="date")
    pairs = pairs[pairs["date"].dt.year == 2023]
    fit = rating.fit_rating(pairs["h_mean"], pairs["q_obs"])
    ref = pd.read_csv(PROCESSED_DIR / "tambogrande_hourly_q_from_rating.csv", parse_dates=["time_local"]).set_index("time_local")
    chk = rating.rating_q(ref["level_m"].to_numpy(), fit["a"], fit["b"], fit["h0"])
    assert np.allclose(chk, ref["q_m3s"].to_numpy(), rtol=2e-3), "refitted rating curve differs from script 07 output"
    lv = pd.read_csv(REPO_ROOT / h["level_hourly_csv"], dtype={"station_id": str}, parse_dates=["time_local"])
    lv = lv[(lv["station_id"] == gauge) & (lv["variable"] == "N_NIVELAGUA")]
    lv = lv[qc_mask(lv)].drop_duplicates("time_local").set_index("time_local")["value"]
    level = lv.reindex(hours)
    out = pd.DataFrame(index=hours)
    out.index.name = "time_local"
    out["q_m3s"] = rating.rating_q(level.to_numpy(), fit["a"], fit["b"], fit["h0"])
    out["level_m"] = level
    out["extrapolated"] = ((level < fit["h_min"]) | (level > fit["h_max"])).fillna(False)
    return out, fit


def main(event: str | None = None) -> None:
    cfg = load_config()
    h = load_event(cfg, event)
    OUT = REPO_ROOT / h["out_dir"]
    OUT.mkdir(parents=True, exist_ok=True)
    HMS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    start, end = pd.Timestamp(h["start"]), pd.Timestamp(h["end"])
    hours = pd.date_range(start + pd.Timedelta(hours=h["step_h"]), end, freq=f"{h['step_h']}h")   # period ends
    gpkg = HMS_DIR / "subbasins.gpkg"
    if not gpkg.exists():
        raise FileNotFoundError(f"{rel(gpkg)} missing: run scripts/11_subbasins.py first")
    sub = gpd.read_file(gpkg, layer="subbasins").to_crs(cfg["crs"])
    reaches = gpd.read_file(gpkg, layer="reaches").to_crs(cfg["crs"])
    nodes = gpd.read_file(gpkg, layer="nodes").to_crs(cfg["crs"])
    sub["sb"] = "SB_" + sub["name"]
    basin = sub.geometry.union_all()

    # --- rain gauges and hourly Thiessen means
    tab, mat = collect_rain(cfg, basin, hours, REPO_ROOT / h["rain_hourly_csv"])
    used = tab[tab["used"]]
    mat = mat[list(used["station_id"])]
    print(f"Rain gauges within {h['rain_stations_buffer_km']} km of the basin: {len(tab)}; with data in the window: "
          f"{len(used)} ({int(used['inside_basin'].sum())} inside the basin)")
    print(tab[["station_id", "name", "dist_to_basin_km", "pct_hours"]].round(1).to_string(index=False))
    tab.to_csv(OUT / "rain_stations.csv", index=False, float_format="%.5f")
    print(f"Rain readings: {int(mat.notna().sum().sum())}; max hourly value {mat.max().max():.1f} mm "
          f"(kept as reported); negative values: {int((mat < 0).sum().sum())}")
    xy = {r.station_id: (r.x_utm, r.y_utm) for r in used.itertuples()}
    polys = dict(zip(sub["sb"], sub.geometry))
    raw_areal, _, _ = hourly_areal_rain(mat, xy, polys, basin)
    mat, bad = mask_out_of_range(mat)
    print(f"QC: hourly values outside [0, 100] mm set to missing: {len(bad)}")
    mat, qc = mask_constant_runs(mat, 6)
    qc.to_csv(OUT / "rain_qc_removed_runs.csv", index=False)
    tab["hours_removed_qc"] = tab["station_id"].map(qc.groupby("station_id")["hours"].sum()).fillna(0).astype(int)
    tab.to_csv(OUT / "rain_stations.csv", index=False, float_format="%.5f")
    print(f"QC: runs of >= 6 identical non-zero hourly values set to missing: {len(qc)} runs, "
          f"{int(qc['hours'].sum()) if len(qc) else 0} station-hours")
    for r in qc.itertuples():
        name = tab.loc[tab["station_id"] == r.station_id, "name"].iloc[0]
        print(f"  {name}: {r.hours} h of {r.value_mm} mm from {r.start}")
    areal, n_used, mean_w = hourly_areal_rain(mat, xy, polys, basin)
    print("Window totals (mm) before -> after QC: " + "; ".join(
        f"{c[3:]} {raw_areal[c].sum():.1f} -> {areal[c].sum():.1f}" for c in areal.columns))
    n_empty = int((n_used == 0).sum())
    print(f"Stations reporting per hour: min {n_used.min()}, median {int(n_used.median())}, max {n_used.max()}; "
          f"hours with no station (left missing): {n_empty}")
    hy = areal.copy()
    hy.insert(0, "n_stations", n_used)
    hy.index.name = "time_end_local"
    hy.to_csv(OUT / "hyetographs_hourly.csv", float_format="%.4f", date_format="%Y-%m-%d %H:%M:%S")
    mean_w.round(4).to_csv(OUT / "thiessen_mean_weights.csv", float_format="%.4f")

    # --- totals against IMERG over the common local period
    if h["imerg_compare"]:
        t0_local = start
        imerg_csv = pd.read_csv(PROCESSED_DIR / "imerg_basin_precip_30min.csv", parse_dates=["time_utc", "time_local"])
        t1_local = imerg_csv["time_local"].max() + pd.Timedelta(minutes=30)   # end of the last IMERG step
        t0_utc, t1_utc = t0_local + pd.Timedelta(hours=5), t1_local + pd.Timedelta(hours=5)
        cmp_hours = (hours > t0_local) & (hours <= t1_local.floor("h"))
        imerg = imerg_subbasin_totals(sub, t0_utc.strftime("%Y-%m-%dT%H:%M"), t1_utc.strftime("%Y-%m-%dT%H:%M"))
        g_tot = areal[cmp_hours].sum()
        rows = []
        for _, r in sub.iterrows():
            i_mm = imerg["total_mm"][r["name"]]
            rows.append({"subbasin": r["sb"], "area_km2": r["area_km2"], "gauges_mm": g_tot[r["sb"]],
                         "imerg_mm": i_mm, "ratio_gauges_to_imerg": g_tot[r["sb"]] / i_mm})
        cmp = pd.DataFrame(rows)
        wts = cmp["area_km2"] / cmp["area_km2"].sum()
        b_g, b_i = float((cmp["gauges_mm"] * wts).sum()), float((cmp["imerg_mm"] * wts).sum())
        cmp.loc[len(cmp)] = {"subbasin": "BASIN (area-weighted)", "area_km2": cmp["area_km2"].sum(), "gauges_mm": b_g,
                             "imerg_mm": b_i, "ratio_gauges_to_imerg": b_g / b_i}
        cmp.to_csv(OUT / "rain_totals_vs_imerg.csv", index=False, float_format="%.3f")
        imerg_csv_total = imerg_csv.loc[imerg_csv["time_local"] >= t0_local, "depth_mm"].sum()
        print(f"\nRain totals, local {t0_local:%d-%b %H:%M} to {t1_local:%d-%b %H:%M} (the period IMERG covers):")
        print(cmp.round(2).to_string(index=False))
        print(f"IMERG basin mean of script 05 over the same period (HydroBASINS polygon): {imerg_csv_total:.1f} mm; "
              f"gauges/IMERG(script 05) = {b_g / imerg_csv_total:.2f}")

    # --- observed flow
    if h["flow_from_level"]:
        flow, fit = hourly_q_from_level(cfg, h, hours)
        print(f"Rating curve (2023 fit): Q = {fit['a']:.4f} * (h - {fit['h0']:.3f})^{fit['b']:.3f}, fitted level range "
              f"{fit['h_min']:.2f}-{fit['h_max']:.2f} m; hourly level readings in the window: {int(flow['level_m'].notna().sum())}")
    else:
        q = pd.read_csv(PROCESSED_DIR / "tambogrande_hourly_q_from_rating.csv", parse_dates=["time_local"])
        q = q.drop_duplicates("time_local").set_index("time_local")
        flow = pd.DataFrame(index=hours)
        flow.index.name = "time_local"
        flow["q_m3s"] = q["q_m3s"].reindex(hours)
        flow["level_m"] = q["level_m"].reindex(hours)
        flow["extrapolated"] = q["extrapolated"].reindex(hours).fillna(False).astype(bool)
    flow.to_csv(OUT / "observed_flow_hourly.csv", float_format="%.4f", date_format="%Y-%m-%d %H:%M:%S")
    n_obs = int(flow["q_m3s"].notna().sum())
    print(f"\nObserved hourly Q: {n_obs} of {len(flow)} hours ({flow['q_m3s'].first_valid_index():%d-%b %H:%M} to "
          f"{flow['q_m3s'].last_valid_index():%d-%b %H:%M}); extrapolated hours {int(flow['extrapolated'].sum())}; "
          f"peak {flow['q_m3s'].max():.0f} m3/s at {flow['q_m3s'].idxmax():%d-%b %H:%M}")
    first, last = flow["q_m3s"].first_valid_index(), flow["q_m3s"].last_valid_index()
    span = flow.loc[first:last, "q_m3s"]
    print(f"Flow record: {len(span)} values from {first:%d%b %H:%M} to {last:%d%b %H:%M}, "
          f"{int(span.isna().sum())} internal gaps")
    if h["event"] == "march2023":
        ow = flow.loc["2023-03-08 00:00":"2023-03-19 00:00", "q_m3s"]
        print(f"Objective window 08MAR2023 00:00 - 19MAR2023 00:00: {len(ow)} hours, {int(ow.isna().sum())} missing")
        assert ow.isna().sum() == 0, "the optimization objective window must have no gaps"
    for name, (wa, wb) in h["windows"].items():
        ww = flow.loc[wa:wb]
        pk = ww["q_m3s"].idxmax() if ww["q_m3s"].notna().any() else "n/a"
        print(f"Window {name}: {int(ww['q_m3s'].notna().sum())} observed hours of {len(ww)}; "
              f"extrapolated {int(ww['extrapolated'].sum())}; peak {ww['q_m3s'].max():.0f} m3/s at {pk}")
    dq = pd.read_csv(PROCESSED_DIR / "tambogrande_daily_q.csv", parse_dates=["date"])
    dq = dq[(dq["date"] >= start.normalize()) & (dq["date"] < end.normalize())]
    dq.to_csv(OUT / "observed_flow_daily_camels.csv", index=False, float_format="%.4f")
    print(f"Daily CAMELS-PE Q in the window: {int(dq['flow_obs_m3s'].notna().sum())} observed days of {len(dq)}")

    # --- loss and baseflow tables
    par = pd.read_csv(HMS_DIR / "subbasin_parameters.csv")
    stats = json.loads((RAW_DIR / "gee_subbasin_stats.json").read_text(encoding="utf-8"))
    pet_by_month, pet_note = {}, ""
    for month in h["pet_months"]:
        try:
            pet_by_month[int(month[5:7])] = terraclimate_pet(sub, month)["pet_mm_month"]
        except Exception as exc:        # Earth Engine unavailable (EE_PROJECT not set) and no cached value for this month
            ref_month = RAW_DIR / "terraclimate_pet_subbasins.json"
            if not ref_month.exists():
                raise
            pet_by_month[int(month[5:7])] = json.loads(ref_month.read_text(encoding="utf-8"))["pet_mm_month"]
            pet_note = (f"TerraClimate PET for {month} could not be retrieved ({type(exc).__name__}: Earth Engine project "
                        "not available); the March 2023 TerraClimate values were used instead. NOT the PET of the simulated month.")
            print("WARNING: " + pet_note)
    q0_total = float(flow["q_m3s"].dropna().iloc[0])
    t_first = flow["q_m3s"].first_valid_index()
    rows = []
    for _, r in par.iterrows():
        tex = r["texture"]
        hist = {int(k): v for k, v in stats["worldcover"][r["node"]].items()}
        imp = 100.0 * hist.get(50, 0.0) / sum(hist.values())
        max_def = hydro.available_water_mm(tex, h["root_depth_m"])
        rows.append({
            "subbasin": r["subbasin"], "area_km2": r["area_km2"], "texture": tex,
            "sand_pct": r["sand_pct"], "clay_pct": r["clay_pct"],
            "constant_rate_mm_h": hydro.saturated_k_mm_h(tex),
            "max_deficit_mm": max_def, "initial_deficit_mm": h["initial_deficit_fraction"] * max_def,
            "impervious_pct": imp,
            "canopy_initial_pct": 0.0,
            "canopy_max_storage_mm": hydro.canopy_storage_mm({k: v / sum(hist.values()) for k, v in hist.items()}),
            **{f"pet_m{mo:02d}_mm_month": pm[r["node"]] for mo, pm in pet_by_month.items()}, "et_coefficient": 1.0,
            "baseflow_initial_q_m3s": q0_total * r["area_km2"] / par["area_km2"].sum(),
            "baseflow_q_x0.5_m3s": 0.5 * q0_total * r["area_km2"] / par["area_km2"].sum(),
            "baseflow_q_x1.5_m3s": 1.5 * q0_total * r["area_km2"] / par["area_km2"].sum(),
            "recession_constant": h["recession_constant"], "ratio_to_peak": h["ratio_to_peak"],
            "clark_tc_h": r["clark_tc_h"], "clark_r_h": r["clark_r_h"]})
    lp = pd.DataFrame(rows)
    lp.to_csv(OUT / "loss_baseflow_parameters.csv", index=False, float_format="%.4f")
    src = pd.DataFrame([
        ("constant_rate_mm_h", "USDA texture of SoilGrids mean sand and clay, 0-30 cm (depth-weighted 5/10/15 cm; "
         "ISRIC, projects/soilgrids-isric in Earth Engine) -> Ks = 2 K, K from Rawls, Brakensiek & Miller (1983), "
         "J. Hydraul. Eng. 109(1), Table 2 (values from Rawls et al., 1982)", "Texture of the subbasin mean; "
         "SoilGrids is a 250 m model, not a measurement"),
        ("max_deficit_mm", f"(field capacity - wilting point) of the texture class x {h['root_depth_m']} m root "
         "depth; texture water contents as tabulated in Hydrol. Earth Syst. Sci. 22, 4935 (2018), Table 4 "
         "(Rawls-type means; original citation not readable in the file)", "Root depth is an assumption"),
        ("initial_deficit_mm", f"{int(100 * h['initial_deficit_fraction'])} % of the maximum deficit", "Starting value "
         "for calibration, not an estimate of the real soil moisture on 1 March"),
        ("impervious_pct", "Share of ESA WorldCover v200 (2021) class 50 built-up, 30 m statistics in Earth Engine",
         "Built-up area counted as fully impervious"),
        ("baseflow_initial_q_m3s", f"First observed hourly Q at Tambo Grande ({q0_total:.1f} m3/s at {t_first:%Y-%m-%d %H:%M}, "
         "rating curve) distributed by subbasin area", "The 1 March value is unknown: the first observation is 7 March 17:00, after rain on 1-7 March. "
         "Assumption used as a starting point; test with x0.5 and x1.5"),
        ("canopy_initial_pct", "Simple Canopy initial storage 0 %", "Starting value, assumption"),
        ("canopy_max_storage_mm", "Area-weighted by WorldCover class: trees 2, shrub 1, grass 0.5, crop 0.5, "
         "other 0 mm", "Starting values chosen by the modeller; no source checked"),
        ("pet_mNN_mm_month" + (" -- " + pet_note if pet_note else ""), "TerraClimate (IDAHO_EPSCOR/TERRACLIMATE) band pet, scale 0.1, March 2023, mean per "
         "subbasin; Abatzoglou, Dobrowski, Parks & Hegewisch (2018), Sci. Data 5, 170191",
         "Monthly total, mm/month; ~4 km model product, not a measurement. Monthly coefficient 1.0 (assumption)"),
        ("baseflow_q_x0.5 / x1.5", "0.5 and 1.5 times the initial discharge", "For the sensitivity runs in the guide"),
        ("recession_constant", "Starting value chosen for calibration", "Typical order of magnitude, not derived"),
        ("ratio_to_peak", "Starting value chosen for calibration", "Typical order of magnitude, not derived"),
        ("clark_tc_h", "Median of Kirpich (1940), Temez (1978) and SCS lag (NEH-4 ch. 15, tlag = 0.6 Tc); "
         "MERIT Hydro flow paths", "Script 11; the SCS formula uses a CN from WorldCover and SoilGrids "
         "texture (TR-55 Table 2-2) only for this estimate"),
        ("clark_r_h", "R = Tc", "Starting value for calibration"),
        ("reach lag_min", f"Length of the MERIT D8 flow path / {h['reach_velocity_ms']} m/s", "reach_parameters.csv; "
         "compare with the 5 h Nacara -> Tambo Grande cross-correlation"),
    ], columns=["parameter", "source", "caveat"])
    src["status"] = "initial value; calibration in HEC-HMS will change it"
    src.to_csv(OUT / "parameter_sources.csv", index=False)
    print("\nLoss and baseflow starting values:")
    print(lp[["subbasin", "texture", "constant_rate_mm_h", "max_deficit_mm", "initial_deficit_mm",
              "impervious_pct", "baseflow_initial_q_m3s", "clark_tc_h"]].round(2).to_string(index=False))

    # --- DSS
    out_dss = REPO_ROOT / h["inputs_dss"]
    out_dss.parent.mkdir(parents=True, exist_ok=True)
    dss.reset(out_dss)
    d_part = f"{start:%d%b%Y}".upper()
    paths = {}
    for sb in areal.columns:
        pn = f"/TAMBOGRANDE/{sb.upper()}/PRECIP-INC/{d_part}/1HOUR/OBS-THIESSEN/"
        dss.write_regular(out_dss, pn, hours, areal[sb].to_numpy(), "MM", "PER-CUM")
        paths[pn] = areal[sb]
    pn_q = f"/TAMBOGRANDE/{h['outlet_label'].upper()}/FLOW/{d_part}/1HOUR/OBS-RATING/"
    dss.write_regular(out_dss, pn_q, hours, flow["q_m3s"].to_numpy(), "M3/S", "INST-VAL")
    paths[pn_q] = flow["q_m3s"]
    for pn, ser in paths.items():
        back, units, dtype = dss.read_regular(out_dss, pn)
        back = back.reindex(hours)
        same = np.allclose(back.to_numpy(float), ser.to_numpy(float), equal_nan=True, atol=1e-4)
        assert same, f"DSS round trip failed for {pn}"
    print(f"\nWrote {rel(out_dss)} ({len(paths)} records, read back and compared). Pathnames:")
    for pn in paths:
        print(" ", pn)
    pd.Series(list(paths), name="pathname").to_csv(OUT / "dss_pathnames.csv", index=False)

    # --- figures
    cells = thiessen_cells(xy, basin)
    if h["event"] == "march2023":
        f1 = make_map(sub, reaches, nodes, tab, cfg, cells)
        f2 = make_hyetographs(areal, flow, list(areal.columns))
        print(f"\nFigures: {rel(f1)}, {rel(f2)}")
    else:
        f2 = make_hyetographs(areal, flow, list(areal.columns), label=f"{start:%B} to {end:%B %Y} ({h['event']})",
                              fname=f"hms_hyetographs_hydrograph_{h['event']}.png")
        print(f"\nFigure: {rel(f2)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--event", default=None, help="event key of config.yml hms.events (default: march2023)")
    main(ap.parse_args().event)
