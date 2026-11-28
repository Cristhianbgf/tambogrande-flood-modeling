"""Download hourly SENAMHI observations (rainfall and river level).

* Stations: automatic stations (EMA, EHA, EAMA, EHMA) inside the basin of
  data/processed/watershed.gpkg plus a buffer (config senamhi.buffer_km).
* (a) Rainfall (N_LLUVIA, mm/h) and river level (N_NIVELAGUA, m) of all of them for
  regional_months; (b) level of the gauge station for every month of gauge_months.
* Raw JSON responses are cached per station and month in data/raw/senamhi/; existing files
  are never downloaded again. Requests are spaced by at least pause_s seconds.
* Readings are labelled in Peruvian local time. The API does not state a time zone, so UTC-5
  is ASSUMED (config senamhi.utc_offset_h); time_utc = time_local - offset.
* Gaps are never filled: null readings are dropped and missing hours simply have no row.

Outputs: data/processed/senamhi_stations.csv, senamhi_hourly.csv (long format) and
senamhi_march2023_coverage.csv (share of hours with data per station and variable).
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd
import pandas as pd
import requests

from tambogrande_flood.config import PROCESSED_DIR, RAW_DIR, load_config, rel
from tambogrande_flood.manifest import register

RAW_SENAMHI = RAW_DIR / "senamhi"
VARIABLES = ("N_LLUVIA", "N_NIVELAGUA")  # rainfall (mm/h) and river level (m); other columns are ignored
_last_request = [0.0]


def get_json(url: str, cfg: dict, params: dict | None = None) -> dict:
    """GET with a minimum pause between requests and a few retries."""
    s = cfg["senamhi"]
    err = ""
    for attempt in range(4):
        wait = s["pause_s"] - (time.monotonic() - _last_request[0])
        if wait > 0:
            time.sleep(wait)
        _last_request[0] = time.monotonic()
        try:
            r = requests.get(url, params=params, timeout=s["request_timeout_s"])
            if r.status_code == 200:
                return r.json()
            err = f"HTTP {r.status_code}"
        except requests.RequestException as exc:
            err = str(exc)
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Request failed after retries: {url} {params} ({err})")


def month_range(first: str, last: str) -> list[str]:
    return [p.strftime("%Y%m") for p in pd.period_range(first, last, freq="M")]


def select_stations(cfg: dict) -> pd.DataFrame:
    s = cfg["senamhi"]
    data = get_json(f"{s['base_url']}/stations/actives", cfg)["data"]
    df = pd.DataFrame(data)
    df = df[df["categoryAbbreviation"].isin(s["categories"])].copy()
    df["latitude"] = df["latitude"].astype(float)
    df["longitude"] = df["longitude"].astype(float)
    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
                           crs="EPSG:4326").to_crs(cfg["crs"])
    basin = gpd.read_file(PROCESSED_DIR / "watershed.gpkg", layer="basin").to_crs(cfg["crs"])
    basin_geom = basin.geometry.iloc[0]
    sel = gdf[gdf.within(basin_geom.buffer(s["buffer_km"] * 1000))].copy()
    out = pd.DataFrame({
        "station_id": sel["stationId"], "name": sel["name"].str.strip(),
        "category": sel["categoryAbbreviation"], "latitude": sel["latitude"],
        "longitude": sel["longitude"], "altitude_m": sel["altitude"],
        "type_id": sel["typeId"], "inside_basin": sel.within(basin_geom)})
    return out.sort_values("station_id").reset_index(drop=True)


def fetch_month(cfg: dict, sid: str, period: str) -> Path:
    """Return the cached JSON path, downloading it only if missing."""
    path = RAW_SENAMHI / f"{sid}_{period}.json"
    if path.exists():
        return path
    js = get_json(f"{cfg['senamhi']['base_url']}/stations/{sid}/readings", cfg, {"period": period})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(js, ensure_ascii=False), encoding="utf-8")
    return path


def parse_file(path: Path, sid: str, name: str) -> list[dict]:
    js = json.loads(path.read_text(encoding="utf-8"))
    data = js.get("data") or {}
    units = {c["column"]: c.get("unit") for c in data.get("columns", [])}
    rows = []
    for rd in data.get("readings", []):
        t_local = datetime.strptime(f"{rd['date']} {rd['time']}", "%d/%m/%Y %H:%M")
        for v in rd["values"]:
            if v["value"] is None or v["column"] not in VARIABLES:
                continue
            rows.append({"station_id": sid, "name": name, "time_local": t_local,
                         "variable": v["column"], "value": float(v["value"]),
                         "unit": units.get(v["column"])})
    return rows


def coverage_march_2023(hourly: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    start, end = pd.Timestamp("2023-03-01 00:00"), pd.Timestamp("2023-03-31 23:00")
    n_hours = int((end - start) / pd.Timedelta(hours=1)) + 1
    m = hourly[(hourly["time_local"] >= start) & (hourly["time_local"] <= end)]
    cov = (m.groupby(["station_id", "variable"])["time_local"].nunique().rename("hours_with_data"))
    full = pd.MultiIndex.from_product([stations["station_id"], VARIABLES], names=["station_id", "variable"])
    cov = cov.reindex(full, fill_value=0).reset_index()
    cov["name"] = cov["station_id"].map(dict(zip(stations["station_id"], stations["name"])))
    cov["hours_expected"] = n_hours
    cov["pct_hours_with_data"] = (100 * cov["hours_with_data"] / n_hours).round(1)
    return cov


def gaps(hourly: pd.DataFrame, sid: str, var: str, start: str, end: str) -> list[tuple]:
    """Runs of consecutive missing hours (local time) of one station and variable."""
    have = set(hourly[(hourly["station_id"] == sid) & (hourly["variable"] == var)]["time_local"])
    runs, cur = [], None
    for t in pd.date_range(start, end, freq="h"):
        if t not in have:
            cur = [t, t] if cur is None else [cur[0], t]
        elif cur is not None:
            runs.append(tuple(cur))
            cur = None
    if cur is not None:
        runs.append(tuple(cur))
    return runs


def main() -> None:
    cfg = load_config()
    s = cfg["senamhi"]
    stations = select_stations(cfg)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    st_csv = PROCESSED_DIR / "senamhi_stations.csv"
    stations.to_csv(st_csv, index=False)
    print(f"Selected {len(stations)} automatic stations "
          f"({int(stations['inside_basin'].sum())} inside the basin, rest in the buffer)")

    gauge = s["gauge_station_id"]
    if gauge not in set(stations["station_id"]):
        raise RuntimeError(f"Gauge station {gauge} not among the selected stations")
    names = dict(zip(stations["station_id"], stations["name"]))
    tasks = [(sid, p) for sid in stations["station_id"] for p in month_range(*s["regional_months"])]
    tasks += [(gauge, p) for p in month_range(*s["gauge_months"])]
    tasks = list(dict.fromkeys(tasks))
    cached = sum((RAW_SENAMHI / f"{sid}_{p}.json").exists() for sid, p in tasks)
    print(f"{len(tasks)} station-months requested, {cached} already cached")

    rows = []
    for sid, period in tasks:
        rows += parse_file(fetch_month(cfg, sid, period), sid, names[sid])
    hourly = pd.DataFrame(rows).drop_duplicates(["station_id", "time_local", "variable"])
    hourly["time_utc"] = hourly["time_local"] - pd.Timedelta(hours=s["utc_offset_h"])
    hourly = hourly.sort_values(["station_id", "variable", "time_local"])
    cols = ["station_id", "name", "time_local", "time_utc", "variable", "value", "unit"]
    out = PROCESSED_DIR / "senamhi_hourly.csv"
    hourly[cols].to_csv(out, index=False, date_format="%Y-%m-%d %H:%M:%S")
    print(f"Wrote {rel(out)}: {len(hourly)} rows, {hourly['station_id'].nunique()} stations with data")
    empty = [f"{i} {names[i]}" for i in stations["station_id"] if i not in set(hourly["station_id"])]
    print(f"Selected stations without any rain or level reading in the downloaded months: {empty}")

    cov = coverage_march_2023(hourly, stations)
    cov.to_csv(PROCESSED_DIR / "senamhi_march2023_coverage.csv", index=False)
    print("March 2023 coverage (% of 744 hours with data):")
    piv = cov.pivot_table(index=["station_id", "name"], columns="variable",
                          values="pct_hours_with_data").fillna(0)
    print(piv.to_string())
    g = gaps(hourly, gauge, "N_NIVELAGUA", "2023-03-07 00:00", "2023-03-31 23:00")
    print(f"Gaps of {gauge} level, 7-31 March 2023 (local time): {len(g)} runs")
    for a, b in g:
        print(f"  {a:%Y-%m-%d %H:%M} -> {b:%Y-%m-%d %H:%M} ({int((b - a) / pd.Timedelta(hours=1)) + 1} h)")

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    note = (f"Source {s['base_url']}; downloaded {now}; times are Peruvian local time (UTC-5, "
            f"assumed); gaps not filled")
    register(RAW_SENAMHI, "SENAMHI public API (station readings, raw JSON per station-month)",
             f"{s['regional_months'][0]}..{s['regional_months'][1]} (all stations); "
             f"{s['gauge_months'][0]}..{s['gauge_months'][1]} (gauge)", "hourly",
             "scripts/06_senamhi_hourly.py", note)
    register(out, "SENAMHI public API (parsed)", "see raw", "hourly", "scripts/06_senamhi_hourly.py", note)
    register(st_csv, "SENAMHI public API stations/actives", now, "n/a", "scripts/06_senamhi_hourly.py", note)


if __name__ == "__main__":
    main()
