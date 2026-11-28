"""Sentinel-1 change-detection flood maps for the event.

For every post-event date in config.sentinel1.post_event_dates:

1. Reference = median VV (dB) of the pre-event window, using only scenes from the SAME
   relative orbit and pass direction as the post scene (same viewing geometry).
2. Both images get a focal median (50 m radius) to reduce speckle.
3. Flooded = (post - pre) < sentinel1.change_db AND post < T. T is the fixed central
   threshold sentinel1.vv_threshold_db; the thresholds in vv_threshold_sensitivity_db are
   repeated as a sensitivity run. The Otsu threshold of the post-event histogram is only
   reported (otsu_threshold_db) for information.
4. Permanent water (JRC GSW occurrence > 80 %) and terrain above the drainage
   (MERIT HAND > 15 m) are excluded.

Dates with no same-orbit pre-event scene are skipped and flagged in the CSV.

Outputs: data/processed/s1_flood_<date>.tif (uint8, 1 = flooded, 0 = not; central
threshold) and data/processed/s1_flood_area.csv (one row per date and threshold).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import ee
import numpy as np
import pandas as pd
import rasterio

from tambogrande_flood.config import PROCESSED_DIR, load_config, rel
from tambogrande_flood.gee import download_image, init_ee, region_utm
from tambogrande_flood.manifest import register

S1 = "COPERNICUS/S1_GRD"
GSW_MAX = 80
HAND_MAX = 15
SPECKLE_RADIUS_M = 50
SCALE = 10


def otsu(means: np.ndarray, counts: np.ndarray) -> float:
    """Otsu threshold from histogram bucket means and counts."""
    ok = counts > 0
    means, counts = means[ok], counts[ok]
    total = counts.sum()
    w0 = np.cumsum(counts)
    w1 = total - w0
    s0 = np.cumsum(counts * means)
    mu0 = s0 / np.where(w0 == 0, 1, w0)
    mu1 = (s0[-1] - s0) / np.where(w1 == 0, 1, w1)
    between = w0 * w1 * (mu0 - mu1) ** 2
    between[w1 == 0] = 0
    i = int(np.argmax(between))
    return float((means[i] + means[i + 1]) / 2)


def s1_collection(region, start, end):
    return (ee.ImageCollection(S1).filterBounds(region).filterDate(start, end)
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV")))


def main() -> None:
    cfg = load_config()
    init_ee()
    region = region_utm(cfg)
    pre_start, pre_end = cfg["sentinel1"]["pre_event"]
    gsw = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0)
    hand = ee.Image("MERIT/Hydro/v1_0_1").select("hnd").unmask(0)
    excluded = gsw.gt(GSW_MAX).Or(hand.gt(HAND_MAX))
    smooth = lambda im: im.focalMedian(SPECKLE_RADIUS_M, "circle", "meters")

    rows = []
    for date in cfg["sentinel1"]["post_event_dates"]:
        d0 = ee.Date(date)
        post_coll = s1_collection(region, d0, d0.advance(1, "day"))
        n_post = post_coll.size().getInfo()
        if n_post == 0:
            raise RuntimeError(f"No Sentinel-1 VV scene on {date}")
        first = post_coll.first()
        orbit = int(first.get("relativeOrbitNumber_start").getInfo())
        direction = first.get("orbitProperties_pass").getInfo()
        pre_coll = (s1_collection(region, pre_start, pre_end)
                    .filter(ee.Filter.eq("relativeOrbitNumber_start", orbit))
                    .filter(ee.Filter.eq("orbitProperties_pass", direction)))
        n_pre = pre_coll.size().getInfo()
        if n_pre == 0:
            # A reference from another orbit would mix viewing geometries, so the date is
            # skipped and flagged instead of being mapped with a mismatched reference.
            print(f"{date}: no pre-event scene on relative orbit {orbit} ({direction}); skipped")
            rows.append({"date": date, "relative_orbit": orbit, "pass": direction,
                         "n_post_slices": n_post, "n_pre_scenes": 0,
                         "status": "skipped: no same-orbit pre-event reference"})
            continue

        post = smooth(post_coll.select("VV").mosaic())
        pre = smooth(pre_coll.select("VV").median())

        hist = post.reduceRegion(ee.Reducer.histogram(255, 0.2), region, scale=SCALE,
                                 crs=cfg["crs"], maxPixels=1e10, bestEffort=False).get("VV").getInfo()
        otsu_thr = otsu(np.array(hist["bucketMeans"]), np.array(hist["histogram"]))

        change_ok = post.subtract(pre).lt(cfg["sentinel1"]["change_db"]).And(excluded.Not())
        valid = post.mask().rename("valid").unmask(0).toUint8()
        out_valid = PROCESSED_DIR / f"_s1_valid_{date}.tif"
        download_image(valid, out_valid, cfg, scale=SCALE)
        with rasterio.open(out_valid) as src:
            valid_km2 = float((src.read(1) == 1).sum() * abs(src.transform.a * src.transform.e) / 1e6)
        out_valid.unlink()

        central = cfg["sentinel1"]["vv_threshold_db"]
        for kind, t in [("central", central)] + [
                ("sensitivity", v) for v in cfg["sentinel1"]["vv_threshold_sensitivity_db"]]:
            flood = change_ok.And(post.lt(t)).rename("flood").unmask(0).toUint8()
            out = PROCESSED_DIR / (f"s1_flood_{date}.tif" if kind == "central"
                                   else f"_s1_tmp_{date}_{t}.tif")
            download_image(flood, out, cfg, scale=SCALE)
            with rasterio.open(out, "r+") as dst:
                dst.nodata = None  # 0 is a valid class here, not missing data
            with rasterio.open(out) as src:
                flooded_km2 = float((src.read(1) == 1).sum() * abs(src.transform.a * src.transform.e) / 1e6)
            if kind != "central":
                out.unlink()
            rows.append({"date": date, "relative_orbit": orbit, "pass": direction,
                         "n_post_slices": n_post, "n_pre_scenes": n_pre, "status": "ok",
                         "run": kind, "threshold_db": t, "flooded_km2": round(flooded_km2, 2),
                         "valid_area_km2": round(valid_km2, 2),
                         "flooded_pct_of_valid": round(100 * flooded_km2 / valid_km2, 2),
                         "otsu_threshold_db": round(otsu_thr, 2)})
            print(rows[-1])
            if kind == "central":
                register(out, f"{S1} (VV, IW, GRD)", f"post {date}; pre {pre_start}..{pre_end}",
                         f"{SCALE} m", "scripts/04_sentinel1_flood.py",
                         f"0/1 flood map; relative orbit {orbit} {direction}; VV < {t} dB and "
                         f"change < {cfg['sentinel1']['change_db']} dB")

    res = pd.DataFrame(rows)
    csv = PROCESSED_DIR / "s1_flood_area.csv"
    res.to_csv(csv, index=False)
    print(res.to_string(index=False))
    print(f"Wrote {rel(csv)}")


if __name__ == "__main__":
    main()
