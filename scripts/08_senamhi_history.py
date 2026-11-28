"""Download the hourly SENAMHI history 2015-01 .. 2025-12 for the selected stations.

* Stations: the 17 automatic stations of data/processed/senamhi_stations.csv (script 06).
* Only the months that the API lists in /stations/{id}/periods are requested. The period
  lists and the monthly readings are cached in data/raw/senamhi/ and never downloaded twice.
* Rainfall (N_LLUVIA, mm/h) and river level (N_NIVELAGUA, m) are kept; nothing is filled or
  interpolated: null readings are dropped.
* Times are Peruvian local time (UTC-5, assumed as in script 06).

Readings outside the physical limits (forecast.qc_mask) count as missing in the coverage tables.

Outputs: data/processed/senamhi_hourly_2015_2025.csv (long format, same columns as
senamhi_hourly.csv), coverage_2015_2025.csv (share of hours with data per station, year and
variable) and gauge_level_yearly.csv (level statistics per year at the gauge, to look for jumps
of the zero of the staff gauge / reference changes).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from tambogrande_flood.forecast import qc_mask
from tambogrande_flood.config import PROCESSED_DIR, load_config, rel
from tambogrande_flood.manifest import register

_spec = importlib.util.spec_from_file_location("senamhi_hourly", ROOT / "scripts" / "06_senamhi_hourly.py")
s06 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s06)

FIRST, LAST = "2015-01", "2025-12"


def listed_periods(cfg: dict, sid: str) -> set[str]:
    """Months listed by /periods for one station (cached)."""
    path = s06.RAW_SENAMHI / f"periods_{sid}.json"
    if not path.exists():
        js = s06.get_json(f"{cfg['senamhi']['base_url']}/stations/{sid}/periods", cfg)
        path.write_text(json.dumps(js, ensure_ascii=False), encoding="utf-8")
    js = json.loads(path.read_text(encoding="utf-8"))
    return {p["id"] for p in js.get("data", [])}


def coverage_table(hourly: pd.DataFrame, names: dict) -> pd.DataFrame:
    """% of the hours of each year with a VALID reading, per station and variable (0 if none)."""
    h = hourly.assign(year=hourly["time_local"].dt.year)
    h = h[qc_mask(h)]       # readings outside the physical limits count as missing
    n = h.groupby(["station_id", "variable", "year"])["time_local"].nunique()
    years = range(int(FIRST[:4]), int(LAST[:4]) + 1)
    full = pd.MultiIndex.from_product([sorted(names), ["N_NIVELAGUA", "N_LLUVIA"], list(years)],
                                      names=["station_id", "variable", "year"])
    n = n.reindex(full, fill_value=0).rename("hours_with_data").reset_index()
    n["hours_in_year"] = [8784 if pd.Timestamp(y, 1, 1).is_leap_year else 8760 for y in n["year"]]
    n["pct_hours_with_data"] = (100 * n["hours_with_data"] / n["hours_in_year"]).round(1)
    n.insert(1, "name", n["station_id"].map(names))
    return n


def gauge_yearly(hourly: pd.DataFrame, gauge: str) -> pd.DataFrame:
    """Yearly level statistics at the gauge (min, P5, median, P95, max, dry-season P5)."""
    g = hourly[(hourly["station_id"] == gauge) & (hourly["variable"] == "N_NIVELAGUA")]
    g = g[qc_mask(g)].copy()
    g["year"] = g["time_local"].dt.year
    dry = g[g["time_local"].dt.month.isin([6, 7, 8, 9, 10])]
    out = g.groupby("year")["value"].agg(n="size", min="min", p05=lambda v: v.quantile(0.05),
                                         median="median", p95=lambda v: v.quantile(0.95), max="max")
    out["dry_season_p05"] = dry.groupby("year")["value"].quantile(0.05)
    out["dry_season_min"] = dry.groupby("year")["value"].min()
    return out.round(3).reset_index()


def main() -> None:
    cfg = load_config()
    stations = pd.read_csv(PROCESSED_DIR / "senamhi_stations.csv", dtype={"station_id": str})
    names = dict(zip(stations["station_id"], stations["name"]))
    wanted = s06.month_range(FIRST, LAST)
    tasks = []
    for sid in stations["station_id"]:
        avail = listed_periods(cfg, sid)
        tasks += [(sid, p) for p in wanted if p in avail]
    cached = sum((s06.RAW_SENAMHI / f"{sid}_{p}.json").exists() for sid, p in tasks)
    print(f"{len(tasks)} station-months listed by /periods in {FIRST}..{LAST}, {cached} already cached")

    rows = []
    for i, (sid, period) in enumerate(tasks, 1):
        rows += s06.parse_file(s06.fetch_month(cfg, sid, period), sid, names[sid])
        if i % 200 == 0:
            print(f"  {i}/{len(tasks)}", flush=True)
    hourly = pd.DataFrame(rows).drop_duplicates(["station_id", "time_local", "variable"])
    hourly["time_utc"] = hourly["time_local"] - pd.Timedelta(hours=cfg["senamhi"]["utc_offset_h"])
    hourly = hourly.sort_values(["station_id", "variable", "time_local"])
    cols = ["station_id", "name", "time_local", "time_utc", "variable", "value", "unit"]
    out = PROCESSED_DIR / "senamhi_hourly_2015_2025.csv"
    hourly[cols].to_csv(out, index=False, date_format="%Y-%m-%d %H:%M:%S")
    print(f"Wrote {rel(out)}: {len(hourly)} rows")
    print(hourly.groupby(["variable"])["station_id"].nunique().to_string())
    bad = hourly[~qc_mask(hourly)]
    print(f"Readings outside the physical limits (treated as missing): {len(bad)} of {len(hourly)}")
    print(bad.groupby(["variable", "station_id"]).size().to_string())
    cov = coverage_table(hourly, names)
    cov_path = PROCESSED_DIR / "coverage_2015_2025.csv"
    cov.to_csv(cov_path, index=False)
    print(f"Wrote {rel(cov_path)}")
    piv = cov.pivot_table(index=["station_id", "name", "variable"], columns="year", values="pct_hours_with_data")
    print(piv.round(0).astype(int).to_string())
    gy = gauge_yearly(hourly, cfg["senamhi"]["gauge_station_id"])
    gy_path = PROCESSED_DIR / "gauge_level_yearly.csv"
    gy.to_csv(gy_path, index=False)
    print(f"Wrote {rel(gy_path)}")
    print(gy.to_string(index=False))
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    note = "Hourly readings, local time UTC-5 assumed, gaps not filled"
    register(out, "SENAMHI public API (parsed history)", f"{FIRST}..{LAST}", "hourly",
             "scripts/08_senamhi_history.py", f"{note}; downloaded {now}")


if __name__ == "__main__":
    main()
