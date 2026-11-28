"""Snap the outlet to the MERIT Hydro main channel and delineate the upstream basin.

Method
------
1. Snap: within ``outlet.snap_radius_m`` of the configured point, pick the MERIT Hydro
   (``upa`` band, km2) cell with the largest upstream area.
2. Delineate: HydroBASINS level 12 sub-basins. The sub-basin that contains the snapped
   point is the starting node, and every sub-basin that drains to it through the
   NEXT_DOWN links is added (traced locally with pandas). The geometries are dissolved.
3. Check: the dissolved area is compared with the MERIT upa at the snapped cell.

Outputs: data/processed/watershed.gpkg (layers ``outlet`` and ``basin``).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import ee
import geopandas as gpd
import pandas as pd
from pyproj import Transformer
from shapely.geometry import Point

from tambogrande_flood.config import PROCESSED_DIR, load_config, rel
from tambogrande_flood.gee import init_ee

HYBAS = "WWF/HydroSHEDS/v1/Basins/hybas_12"
MERIT = "MERIT/Hydro/v1_0_1"
# Search window used to fetch the HydroBASINS attribute table (lon/lat, generous).
SEARCH_BOX = [-81.6, -6.2, -78.8, -4.0]
EQUAL_AREA = "EPSG:6933"


def snap_outlet(cfg: dict) -> dict:
    o = cfg["outlet"]
    pt = ee.Geometry.Point([o["lon"], o["lat"]])
    circle = pt.buffer(o["snap_radius_m"])
    img = ee.Image(MERIT).select("upa").addBands(ee.Image.pixelLonLat())
    res = img.reduceRegion(ee.Reducer.max(3), circle, scale=90, maxPixels=1e8).getInfo()
    # Reducer.max(3) names its outputs max, max1, max2 (value, then the two companions).
    return {"upa_km2": res["max"], "lon": res["max1"], "lat": res["max2"]}


def trace_upstream(attrs: pd.DataFrame, start_id: int) -> list[int]:
    """All HYBAS_IDs that drain into ``start_id`` (including itself)."""
    children: dict[int, list[int]] = {}
    for hid, nxt in zip(attrs["HYBAS_ID"], attrs["NEXT_DOWN"]):
        children.setdefault(int(nxt), []).append(int(hid))
    found, stack = {start_id}, [start_id]
    while stack:
        for child in children.get(stack.pop(), []):
            if child not in found:
                found.add(child)
                stack.append(child)
    return sorted(found)


def main() -> None:
    cfg = load_config()
    init_ee()
    snapped = snap_outlet(cfg)
    print(f"Snapped outlet: lon={snapped['lon']:.5f} lat={snapped['lat']:.5f} "
          f"MERIT upa={snapped['upa_km2']:.1f} km2")

    fc = ee.FeatureCollection(HYBAS)
    box = ee.Geometry.Rectangle(SEARCH_BOX)
    cols = ["HYBAS_ID", "NEXT_DOWN", "SUB_AREA", "UP_AREA"]
    feats = fc.filterBounds(box).select(cols, retainGeometry=False).getInfo()["features"]
    attrs = pd.DataFrame([f["properties"] for f in feats])[cols]
    print(f"HydroBASINS level 12 attribute rows in search window: {len(attrs)}")

    start = fc.filterBounds(ee.Geometry.Point([snapped["lon"], snapped["lat"]])).first()
    start_id = int(start.get("HYBAS_ID").getInfo())
    ids = trace_upstream(attrs, start_id)
    # The upstream set must lie inside the window; otherwise the trace would be truncated.
    inside = set(attrs["HYBAS_ID"].astype(int))
    missing = [h for h in set(attrs["NEXT_DOWN"].astype(int)) if h and h not in inside]
    print(f"Outlet sub-basin {start_id}; {len(ids)} upstream sub-basins "
          f"(external downstream links: {len(missing)})")

    geoms = []
    for i in range(0, len(ids), 100):
        chunk = ee.FeatureCollection(HYBAS).filter(ee.Filter.inList("HYBAS_ID", ids[i:i + 100]))
        geoms += chunk.getInfo()["features"]
    gdf = gpd.GeoDataFrame.from_features(geoms, crs="EPSG:4326")
    if len(gdf) != len(ids):
        raise RuntimeError(f"Fetched {len(gdf)} polygons for {len(ids)} ids")
    basin = gdf.dissolve().reset_index(drop=True)[["geometry"]]
    basin["area_km2"] = basin.to_crs(EQUAL_AREA).area / 1e6
    basin["n_subbasins"] = len(ids)
    basin["hybas_outlet_id"] = start_id
    basin["merit_upa_km2"] = snapped["upa_km2"]
    area = float(basin["area_km2"].iloc[0])
    diff = 100 * (area - snapped["upa_km2"]) / snapped["upa_km2"]

    tr = Transformer.from_crs("EPSG:4326", cfg["crs"], always_xy=True)
    ox, oy = tr.transform(snapped["lon"], snapped["lat"])
    outlet = gpd.GeoDataFrame(
        {"name": ["Tambogrande (snapped)"], "merit_upa_km2": [snapped["upa_km2"]],
         "x": [ox], "y": [oy]},
        geometry=[Point(snapped["lon"], snapped["lat"])], crs="EPSG:4326")

    out = PROCESSED_DIR / "watershed.gpkg"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    outlet.to_file(out, layer="outlet", driver="GPKG")
    basin.to_file(out, layer="basin", driver="GPKG")
    print(f"Basin area (HydroBASINS dissolved) = {area:.1f} km2; MERIT upa = "
          f"{snapped['upa_km2']:.1f} km2; difference = {diff:+.1f} %")
    print(f"Wrote {rel(out)}")


if __name__ == "__main__":
    main()
