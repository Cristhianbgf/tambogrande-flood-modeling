"""Basin-mean GPM IMERG V07 precipitation for the event window (30-min steps).

The basin comes from data/processed/watershed.gpkg (script 01). The window runs from
00:00 UTC of event.start to 00:00 UTC of the day after event.end (end date inclusive).
IMERG 'precipitation' is a rate in mm/h; depth per 30-min step = rate * 0.5 h.
Local time is UTC-5 (Peru, no daylight saving).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import ee
import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from tambogrande_flood.config import FIGURES_DIR, PROCESSED_DIR, load_config, rel
from tambogrande_flood.gee import init_ee
from tambogrande_flood.manifest import register

IMERG = "NASA/GPM_L3/IMERG_V07"
STEP_H = 0.5
UTC_OFFSET_H = -5


def basin_geometry() -> ee.Geometry:
    basin = gpd.read_file(PROCESSED_DIR / "watershed.gpkg", layer="basin").to_crs("EPSG:4326")
    geom = basin.geometry.iloc[0].simplify(0.002)  # ~200 m, far below the 0.1 degree IMERG grid
    return ee.Geometry(geom.__geo_interface__, None, False)


def main() -> None:
    cfg = load_config()
    init_ee()
    start = pd.Timestamp(cfg["event"]["start"])
    end = pd.Timestamp(cfg["event"]["end"]) + pd.Timedelta(days=1)
    geom = basin_geometry()

    coll = (ee.ImageCollection(IMERG).filterDate(start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
            .select("precipitation"))

    def per_image(img):
        mean = img.reduceRegion(ee.Reducer.mean(), geom, scale=11132, maxPixels=1e9)
        return ee.Feature(None, {"t": img.date().millis(), "rate": mean.get("precipitation")})

    feats = coll.map(per_image).getInfo()["features"]
    df = pd.DataFrame([f["properties"] for f in feats]).sort_values("t")
    df["time_utc"] = pd.to_datetime(df["t"], unit="ms")
    df["time_local"] = df["time_utc"] + pd.Timedelta(hours=UTC_OFFSET_H)
    df["rate_mm_h"] = df["rate"].astype(float)
    df["depth_mm"] = df["rate_mm_h"] * STEP_H
    expected = int((end - start) / pd.Timedelta(minutes=30))
    n_null = int(df["rate_mm_h"].isna().sum())
    print(f"IMERG steps: {len(df)} (expected {expected}); steps with null mean: {n_null}")

    out = df[["time_utc", "time_local", "rate_mm_h", "depth_mm"]].copy()
    csv = PROCESSED_DIR / "imerg_basin_precip_30min.csv"
    out.to_csv(csv, index=False, float_format="%.4f", date_format="%Y-%m-%d %H:%M:%S")

    register(csv, IMERG + " (band precipitation)", f"{start.date()}..{(end - pd.Timedelta(days=1)).date()}",
             "30 min, 0.1 deg", "scripts/05_imerg_precip.py", "Basin mean, mm/h and mm per step")
    daily = out.set_index("time_local")["depth_mm"].resample("D").sum()
    print(f"Event total: {out['depth_mm'].sum():.1f} mm; wettest local day "
          f"{daily.idxmax().date()} = {daily.max():.1f} mm")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.bar(out["time_local"], out["depth_mm"], width=pd.Timedelta(minutes=30), align="edge",
           color="#2b6cb0", linewidth=0)
    ax.set_ylabel("Depth per 30 min (mm)")
    ax.set_xlabel("Local time (UTC-5)")
    ax2 = ax.twinx()
    ax2.plot(out["time_local"] + pd.Timedelta(minutes=30), out["depth_mm"].cumsum(),
             color="#c05621", lw=1.5)
    ax2.set_ylabel("Cumulative depth (mm)", color="#c05621")
    peak = pd.Timestamp(cfg["event"]["peak_reported"])
    ax.axvline(peak, color="k", ls="--", lw=1)
    ax.text(peak, ax.get_ylim()[1], " reported peak", va="top", ha="left", fontsize=8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set_title("GPM IMERG V07 basin-mean precipitation, upstream of Tambogrande")
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    fig.tight_layout()
    png = FIGURES_DIR / "hyetograph_imerg.png"
    fig.savefig(png, dpi=150)
    print(f"Wrote {rel(csv)} and {rel(png)}")


if __name__ == "__main__":
    main()
