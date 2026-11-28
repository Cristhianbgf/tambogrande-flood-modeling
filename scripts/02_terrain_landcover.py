"""Download DEMs, land cover, surface-water occurrence and HAND for the model domain.

All rasters are written in config.crs over the model domain plus a 2 km buffer, on a
grid whose corners are multiples of 30 m (so the 10 m and 30 m grids share edges).
Elevation values of both DEMs refer to the EGM2008 geoid.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import ee
import rasterio

from tambogrande_flood.config import RAW_DIR, load_config, rel
from tambogrande_flood.gee import download_image, init_ee
from tambogrande_flood.manifest import register

SCRIPT = "scripts/02_terrain_landcover.py"


def mosaic_keep_projection(coll: ee.ImageCollection) -> ee.Image:
    """Mosaic a tiled collection and restore the native grid of its tiles.

    ``mosaic()`` drops the tile projection (it falls back to a 1-degree grid), so a later
    bilinear ``resample`` would interpolate between 1-degree pixel centres.
    """
    return coll.mosaic().setDefaultProjection(coll.first().projection())


def build_layers(cfg: dict):
    """Return (file name, ee.Image, band, scale m, dataset id, dates, notes) tuples."""
    dem_res = cfg["dem_resolution_m"]
    lc_res = cfg["landcover_resolution_m"]
    cop = mosaic_keep_projection(ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1").select("DEM"))
    fab = mosaic_keep_projection(ee.ImageCollection("projects/sat-io/open-datasets/FABDEM").select("b1"))
    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    gsw = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence")
    hnd = ee.Image("MERIT/Hydro/v1_0_1").select("hnd")
    # Continuous layers use bilinear resampling; categorical ones keep nearest neighbour.
    return [
        ("dem_copernicus_glo30.tif", cop.resample("bilinear"), dem_res,
         "COPERNICUS/DEM/GLO30_2024_1 (band DEM)", "2010-2015 (DEM epoch)",
         "Heights above EGM2008 geoid"),
        ("dem_fabdem.tif", fab.resample("bilinear"), dem_res,
         "projects/sat-io/open-datasets/FABDEM (band b1)", "2011-2015 (source epoch)",
         "Heights above EGM2008 geoid; forests and buildings removed"),
        ("worldcover_2021.tif", wc, lc_res, "ESA/WorldCover/v200 (band Map)", "2021",
         "Classes 10..100; nearest neighbour"),
        ("gsw_occurrence.tif", gsw.resample("bilinear"), dem_res,
         "JRC/GSW1_4/GlobalSurfaceWater (band occurrence)", "1984-2021",
         "Percent of valid observations with water"),
        ("merit_hand.tif", hnd.resample("bilinear"), dem_res,
         "MERIT/Hydro/v1_0_1 (band hnd)", "static",
         "Native 3 arc-second (~90 m), resampled to the 30 m grid; metres above nearest drainage"),
    ]


def main() -> None:
    cfg = load_config()
    init_ee()
    for name, img, scale, dataset, dates, notes in build_layers(cfg):
        out = RAW_DIR / name
        download_image(img, out, cfg, scale=scale)
        with rasterio.open(out) as src:
            data = src.read(1, masked=True)
            print(f"{rel(out)}: crs={src.crs} size={src.width}x{src.height} "
                  f"min={data.min():.1f} max={data.max():.1f} "
                  f"valid={100 * (~data.mask).mean() if data.mask.any() else 100:.1f}%")
        register(out, dataset, dates, f"{scale} m", SCRIPT, notes)


if __name__ == "__main__":
    main()
