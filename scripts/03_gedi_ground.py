"""GEDI L2A ground points over the model domain and DEM vertical accuracy.

* Source: LARSE/GEDI/GEDI02_A_002_MONTHLY (one 25 m pixel per laser shot).
* Quality filter: quality_flag == 1, degrade_flag == 0, sensitivity > 0.9.
* GEDI heights (elev_lowestmode) are above the WGS 84 ellipsoid, whereas Copernicus DEM
  and FABDEM are above the EGM2008 geoid. The geoid undulation N (h_ellipsoid - H_egm2008)
  is obtained with pyproj (EPSG:4979 -> EPSG:4326+3855, EGM2008 grid, fetched through
  PROJ_NETWORK) and subtracted before any comparison.
* Statistics per ESA WorldCover class: bias = mean(DEM - GEDI), RMSE, and
  NMAD = 1.4826 * median(|e - median(e)|), with e = DEM - GEDI.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("PROJ_NETWORK", "ON")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import ee
import numpy as np
import pandas as pd
import pyproj
import rasterio
from pyproj import Transformer
from scipy.ndimage import map_coordinates

from tambogrande_flood.config import PROCESSED_DIR, RAW_DIR, domain_bounds_lonlat, load_config, rel
from tambogrande_flood.gee import init_ee
from tambogrande_flood.manifest import register

GEDI = "LARSE/GEDI/GEDI02_A_002_MONTHLY"
GEDI_EPOCH = pd.Timestamp("2018-01-01", tz="UTC")  # delta_time is seconds since this instant
WORLDCOVER_NAMES = {10: "Tree cover", 20: "Shrubland", 30: "Grassland", 40: "Cropland",
                    50: "Built-up", 60: "Bare / sparse vegetation", 80: "Permanent water",
                    90: "Herbaceous wetland", 95: "Mangroves"}


def fetch_gedi(cfg: dict) -> pd.DataFrame:
    west, south, east, north = domain_bounds_lonlat(cfg)
    region = ee.Geometry.Rectangle([west, south, east, north])
    bands = ["elev_lowestmode", "delta_time", "sensitivity"]

    def sample_one(img):
        good = (img.select("quality_flag").eq(1).And(img.select("degrade_flag").eq(0))
                .And(img.select("sensitivity").gt(0.9)))
        masked = img.select(bands).updateMask(good)
        return masked.sample(region=region, projection=img.projection(), scale=25,
                             geometries=True, dropNulls=True)

    coll = ee.ImageCollection(GEDI).filterBounds(region)
    ids = coll.aggregate_array("system:index").getInfo()
    rows = []
    # One request per monthly tile keeps every call below the 5000-element getInfo cap.
    for tile_id in ids:
        img = ee.Image(f"{GEDI}/{tile_id}")
        for f in sample_one(img).getInfo()["features"]:
            rows.append({"lon": f["geometry"]["coordinates"][0],
                         "lat": f["geometry"]["coordinates"][1], **f["properties"]})
    df = pd.DataFrame(rows)
    print(f"GEDI shots passing the quality filter: {len(df)} "
          f"({len(ids)} monthly tiles)")
    return df


def geoid_undulation(lon, lat, h_ell):
    """Return N = h_ellipsoid - H_EGM2008 (m) per point, using the EGM2008 grid."""
    pyproj.network.set_network_enabled(True)
    tr = Transformer.from_crs("EPSG:4979", "EPSG:4326+3855", always_xy=True)
    _, _, h_egm = tr.transform(np.asarray(lon), np.asarray(lat), np.asarray(h_ell))
    return np.asarray(h_ell) - np.asarray(h_egm), np.asarray(h_egm)


def sample_bilinear(path: Path, x, y) -> np.ndarray:
    with rasterio.open(path) as src:
        arr = src.read(1).astype("float64")
        inv = ~src.transform
        cols, rows = inv * (np.asarray(x), np.asarray(y))
    # Pixel centres sit at +0.5, map_coordinates expects index coordinates.
    return map_coordinates(arr, [rows - 0.5, cols - 0.5], order=1, mode="nearest")


def sample_nearest(path: Path, x, y) -> np.ndarray:
    # Index arithmetic is done by hand: rasterio.sample goes through numpy.linalg,
    # which crashes in this Windows environment.
    with rasterio.open(path) as src:
        arr = src.read(1)
        inv = ~src.transform
        cols, rows = inv * (np.asarray(x), np.asarray(y))
    r = np.clip(np.floor(rows).astype(int), 0, arr.shape[0] - 1)
    c = np.clip(np.floor(cols).astype(int), 0, arr.shape[1] - 1)
    return arr[r, c]


def stats(e: np.ndarray) -> dict:
    return {"n": int(e.size), "bias_m": float(e.mean()),
            "rmse_m": float(np.sqrt((e ** 2).mean())),
            "nmad_m": float(1.4826 * np.median(np.abs(e - np.median(e))))}


def main() -> None:
    cfg = load_config()
    init_ee()
    df = fetch_gedi(cfg)
    if df.empty:
        raise RuntimeError("No GEDI shots passed the filter")
    df = df.rename(columns={"elev_lowestmode": "elev_ellipsoid"})
    df["fecha"] = (GEDI_EPOCH + pd.to_timedelta(df["delta_time"], unit="s")).dt.strftime("%Y-%m-%d")
    df = df.drop_duplicates(subset=["lon", "lat", "fecha"]).reset_index(drop=True)

    n, h_egm = geoid_undulation(df["lon"], df["lat"], df["elev_ellipsoid"])
    df["elev_egm2008"] = h_egm
    print(f"Geoid undulation applied (H_EGM2008 = h_ellipsoid - N): N min={n.min():.3f} "
          f"mean={n.mean():.3f} max={n.max():.3f} m")
    if not (np.isfinite(n).all() and abs(n.mean()) > 1):
        raise RuntimeError("Geoid correction looks invalid (grid not applied?)")

    xy = Transformer.from_crs("EPSG:4326", cfg["crs"], always_xy=True).transform(df["lon"], df["lat"])
    df["x"], df["y"] = xy
    df["dem_copernicus"] = sample_bilinear(RAW_DIR / "dem_copernicus_glo30.tif", df["x"], df["y"])
    df["dem_fabdem"] = sample_bilinear(RAW_DIR / "dem_fabdem.tif", df["x"], df["y"])
    df["worldcover"] = sample_nearest(RAW_DIR / "worldcover_2021.tif", df["x"], df["y"])

    out_cols = ["lon", "lat", "x", "y", "fecha", "elev_ellipsoid", "elev_egm2008",
                "dem_copernicus", "dem_fabdem", "sensitivity", "worldcover"]
    out = PROCESSED_DIR / "gedi_ground_points.csv"
    df[out_cols].to_csv(out, index=False, float_format="%.5f")
    print(f"Wrote {rel(out)} ({len(df)} rows)")
    register(out, GEDI, f"{df['fecha'].min()}..{df['fecha'].max()}", "25 m footprint", "scripts/03_gedi_ground.py",
             "Quality-filtered ground points; elev_egm2008 = elev_ellipsoid - geoid undulation")

    # Cross-check of the geoid step: with it, DEM-GEDI bias should be near zero.
    for name in ("dem_copernicus", "dem_fabdem"):
        print(f"{name}: mean(DEM - GEDI) with geoid = {(df[name] - df['elev_egm2008']).mean():+.2f} m, "
              f"without geoid (ellipsoid heights) = {(df[name] - df['elev_ellipsoid']).mean():+.2f} m")

    rows = []
    for dem in ("dem_copernicus", "dem_fabdem"):
        err = df[dem] - df["elev_egm2008"]
        groups = [("all", "All classes", err)] + [
            (int(c), WORLDCOVER_NAMES.get(int(c), str(c)), err[df["worldcover"] == c])
            for c in sorted(df["worldcover"].unique())]
        for code, label, e in groups:
            if len(e) >= 1:
                rows.append({"dem": dem, "worldcover_code": code, "worldcover_class": label,
                             **stats(e.to_numpy())})
    res = pd.DataFrame(rows)
    out2 = PROCESSED_DIR / "dem_vs_gedi.csv"
    res.to_csv(out2, index=False, float_format="%.3f")
    print(res.to_string(index=False))
    print(f"Wrote {rel(out2)}")


if __name__ == "__main__":
    main()
