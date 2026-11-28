"""Build the HEC-RAS 2D geometry of the Piura River around Tambogrande (hec/ras/tambogrande).

1. Perimeter: floodplain cells (MERIT HAND <= hand_max within max_distance of the main channel), largest patch, holes
   filled, smoothed, clipped to cut_box and resampled at the cell size.
2. Boundary condition lines on the upstream (east) and downstream (west) sides of the perimeter, centred on the river.
3. Mean channel slope between the two sides from FABDEM along the MERIT channel (normal depth and inflow energy slope).
4. Terrain from FABDEM (RasProcess CreateTerrain); land cover layer from ESA WorldCover (RasMapperLib), one copy per
   Manning's n multiplier of the calibration.
5. Mesh (RasMapperLib), then one geometry per multiplier: geometry HDF with the mesh and the terrain / land cover
   association, and the text geometry Ras.exe reads.

Outputs: the project folder and data/processed/ras/build_summary.json, manning_table.csv, perimeter.gpkg.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import CRS
from rasterio.features import shapes
from rasterio.warp import Resampling, reproject
from shapely.geometry import Polygon, shape

from tambogrande_flood import ras
from tambogrande_flood.config import REPO_ROOT, load_config, rel


def geom_id(i: int) -> str:
    return f"g{i:02d}"


def mult_tag(m: float) -> str:
    return f"n{int(round(m * 100)):03d}"


def main() -> None:
    cfg = load_config()
    rc = cfg["hec_ras"]
    install = Path(rc["install_dir"])
    proj_dir = REPO_ROOT / rc["project_dir"]
    out_dir = REPO_ROOT / rc["out_dir"]
    name, area, cell = rc["project_name"], rc["area_name"], float(rc["cell_size_m"])
    if proj_dir.exists():
        shutil.rmtree(proj_dir)
    proj_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- rasters on the DEM grid
    with rasterio.open(REPO_ROOT / rc["dem"]) as r:
        dem, tr, crs, dem_bounds = r.read(1), r.transform, r.crs, r.bounds
    with rasterio.open(REPO_ROOT / rc["hand"]) as r:
        hand = r.read(1)
        if r.transform != tr:
            raise ValueError("HAND and DEM grids differ")
    upa = np.zeros_like(dem)
    with rasterio.open(REPO_ROOT / rc["upa"]) as r:
        reproject(r.read(1), upa, src_transform=r.transform, src_crs=r.crs, dst_transform=tr, dst_crs=crs,
                  resampling=Resampling.max)
    cell_dem = abs(tr.a)
    river = ras.river_mask(upa, rc["river_upa_km2"])

    # ---- perimeter
    fp = rc["floodplain"]
    mask = ras.floodplain_mask(hand, river, cell_dem, fp["hand_max_m"], fp["max_distance_m"])
    poly = max((shape(g) for g, v in shapes(mask.astype(np.uint8), mask=mask, transform=tr) if v == 1),
               key=lambda p: p.area)
    poly = Polygon(poly.exterior).buffer(fp["smooth_m"]).buffer(-fp["smooth_m"]).simplify(fp["smooth_m"])
    poly = ras.clip_to_box(poly, tuple(rc["cut_box"]))
    perim = ras.resample_ring(poly, cell)
    prj_path = proj_dir / f"{name}.projection.prj"
    prj_path.write_text(CRS.from_epsg(32717).to_wkt("WKT1_ESRI"), encoding="ascii")
    perim_dir = proj_dir / "Perimeter"
    perim_dir.mkdir()
    gpd.GeoDataFrame({"Name": [area]}, geometry=[perim], crs=crs).to_file(perim_dir / "perimeter.shp")
    gpd.GeoDataFrame({"name": [area]}, geometry=[perim], crs=crs).to_file(out_dir / "perimeter.gpkg", driver="GPKG")

    # ---- boundary lines and channel slope
    b = rc["boundary"]
    bc = {s["name"]: ras.bc_line(perim, s["x"], s["river_y"], b["half_width_m"], s["outward_m"])
          for s in (b["upstream"], b["downstream"])}

    def channel_cell(x: float, y: float) -> tuple[int, int]:
        col = int((x - tr.c) / tr.a)
        rows = np.flatnonzero(river[:, col])
        ys = tr.f + (rows + 0.5) * tr.e
        rows = rows[np.abs(ys - y) <= b["half_width_m"]]
        if rows.size == 0:
            raise ValueError(f"no channel cell at x={x} near y={y}")
        return int(rows[np.argmin(dem[rows, col])]), col

    up = channel_cell(b["upstream"]["x"] - cell_dem, b["upstream"]["river_y"])
    dn = channel_cell(b["downstream"]["x"] + cell_dem, b["downstream"]["river_y"])
    slope = ras.channel_slope(dem, river, cell_dem, up, dn)
    print(f"channel: {slope['length_m'] / 1000:.1f} km, drop {slope['drop_m']:.1f} m, slope {slope['slope']:.6f}")

    # ---- terrain and land cover
    print(ras.create_terrain(install, REPO_ROOT / rc["dem"], prj_path, proj_dir / "Terrain" / "Terrain.hdf"))
    classes = {int(k): v[0] for k, v in rc["manning_base"].items()}
    base_n = {v[0]: float(v[1]) for v in rc["manning_base"].values()}
    with rasterio.open(REPO_ROOT / rc["landcover"]) as r:
        present = set(np.unique(r.read(1)).tolist()) - {0}
        lc_cell, lc_bounds = abs(r.transform.a), r.bounds
    missing = present - set(classes)
    if missing:
        raise ValueError(f"WorldCover classes without Manning's n: {sorted(missing)}")
    lc_dir = proj_dir / "LandCover"
    base_lc = lc_dir / "LandCover.hdf"
    print(ras.create_landcover(install, REPO_ROOT / rc["landcover"], prj_path, base_lc, classes,
                               (lc_bounds.left, lc_bounds.bottom, lc_bounds.right, lc_bounds.top), lc_cell))
    tables = []
    lc_files = {}
    for m in rc["manning_multipliers"]:
        tag = mult_tag(m)
        f = lc_dir / f"LandCover_{tag}.hdf"
        shutil.copy(base_lc, f)
        shutil.copy(base_lc.with_suffix(".tif"), f.with_suffix(".tif"))
        t = ras.set_landcover_n(f, {k: v * m for k, v in base_n.items()}, rc["manning_nodata"] * m)
        tables.append(t.assign(multiplier=m))
        lc_files[m] = f
    manning = pd.concat(tables)
    manning.to_csv(out_dir / "manning_table.csv", index=False, float_format="%.4f")

    # ---- mesh
    mesh_hdf = proj_dir / "_mesh.hdf"
    ras.create_geometry(install, mesh_hdf, "mesh")
    print(ras.generate_mesh(install, mesh_hdf, perim_dir / "perimeter.shp", cell, area).splitlines()[-2:])
    mesh = ras.read_mesh(mesh_hdf, area)
    if mesh["n_cells"] == 0:
        raise RuntimeError("the mesh has no cells")
    mesh_time = pd.Timestamp.now().strftime("%d%b%Y %H:%M:%S")

    # ---- one geometry per multiplier
    geoms = {}
    for i, m in enumerate(rc["manning_multipliers"], start=1):
        gid = geom_id(i)
        hdf = proj_dir / f"{name}.{gid}.hdf"
        shutil.copy(mesh_hdf, hdf)
        ras.associate(install, hdf, proj_dir / "Terrain" / "Terrain.hdf", lc_files[m])
        ras.write_text(proj_dir / f"{name}.{gid}", ras.geometry_text(
            f"n x{m:g}", area, perim, mesh["xy"], cell, bc, float(base_n["Grassland"] * m), mesh_time))
        geoms[gid] = m
    mesh_hdf.unlink()
    ras.write_text(proj_dir / f"{name}.rasmap", ras.rasmap_text(
        prj_path.name, {f"n x{m:g}": f"{name}.{g}.hdf" for g, m in geoms.items()}, "Terrain\\Terrain.hdf",
        "LandCover\\LandCover.hdf"))

    summary = {"project": rel(proj_dir), "cells": int(mesh["n_cells"]), "cell_size_m": cell,
               "area_km2": round(perim.area / 1e6, 2), "perimeter_vertices": len(perim.exterior.coords) - 1,
               "bc_lines": {k: [list(map(float, p)) for p in v] for k, v in bc.items()},
               "channel": {**{k: round(v, 6) for k, v in slope.items()},
                           "upstream_cell_elev_m": float(dem[up]), "downstream_cell_elev_m": float(dem[dn])},
               "geometries": {g: m for g, m in geoms.items()}, "dem": rc["dem"], "landcover": rc["landcover"],
               "dem_bounds": list(dem_bounds)}
    (out_dir / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
