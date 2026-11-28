"""Checks on the generated rasters and tables (skipped if the scripts were not run)."""
import importlib.util

import numpy as np
import pandas as pd
import pytest
import rasterio

from tambogrande_flood.config import PROCESSED_DIR, RAW_DIR, domain_bounds_utm, load_config

RAW_RASTERS = ["dem_copernicus_glo30.tif", "dem_fabdem.tif", "worldcover_2021.tif",
               "gsw_occurrence.tif", "merit_hand.tif"]


def _rasters():
    files = [RAW_DIR / n for n in RAW_RASTERS] + sorted(PROCESSED_DIR.glob("s1_flood_2*.tif"))
    existing = [f for f in files if f.exists()]
    if not existing:
        pytest.skip("rasters not generated")
    return existing


@pytest.mark.parametrize("path", _rasters() if any((RAW_DIR / n).exists() for n in RAW_RASTERS)
                         else [pytest.param(None, marks=pytest.mark.skip(reason="no rasters"))],
                         ids=lambda p: getattr(p, "name", "none"))
def test_raster_crs_extent_and_content(path):
    cfg = load_config()
    xmin, ymin, xmax, ymax = domain_bounds_utm(cfg)
    with rasterio.open(path) as src:
        assert src.crs.to_string() == cfg["crs"]
        b = src.bounds
        assert (b.left, b.bottom, b.right, b.top) == pytest.approx((xmin, ymin, xmax, ymax), abs=1e-6)
        data = src.read(1, masked=True)
    assert data.count() > 0 and not data.mask.all()
    assert data.max() > data.min() or path.name.startswith("s1_flood")


def test_gedi_geoid_correction_applied():
    f = PROCESSED_DIR / "gedi_ground_points.csv"
    if not f.exists():
        pytest.skip("GEDI points not generated")
    df = pd.read_csv(f)
    n = df["elev_ellipsoid"] - df["elev_egm2008"]
    assert 10 < n.min() and n.max() < 20          # EGM2008 undulation near 5 S, 80 W is about +14 m
    # With the geoid step, the DEMs agree with GEDI to within a metre on average.
    assert abs((df["dem_fabdem"] - df["elev_egm2008"]).mean()) < 1.0


def test_basin_area_matches_merit_upa():
    import geopandas as gpd
    f = PROCESSED_DIR / "watershed.gpkg"
    if not f.exists():
        pytest.skip("watershed not generated")
    b = gpd.read_file(f, layer="basin")
    area, upa = float(b["area_km2"].iloc[0]), float(b["merit_upa_km2"].iloc[0])
    assert abs(area - upa) / upa <= 0.10


def test_otsu_separates_two_modes():
    spec = importlib.util.spec_from_file_location(
        "s1", PROCESSED_DIR.parents[1] / "scripts" / "04_sentinel1_flood.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    means = np.arange(-30, 5, 0.5)
    counts = np.exp(-((means + 20) / 2) ** 2) * 100 + np.exp(-((means + 8) / 2) ** 2) * 300
    assert -17 < mod.otsu(means, counts) < -11
