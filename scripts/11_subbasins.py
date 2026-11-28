"""Subbasins, reaches and nodes for the event HEC-HMS model of the Piura River to Tambo Grande.

Method (config.yml, section hms):
* MERIT Hydro (elv, dir, upa; Earth Engine MERIT/Hydro/v1_0_1) is downloaded for the basin bounding box
  plus a margin and delineated with pysheds (D8 flow direction).
* Each hydrometric gauge inside the basin is snapped to the nearest channel cell (upstream area >=
  hms.snap_min_upa_km2) within hms.snap_radius_m; ties go to the larger upa. The old rule (largest upa in the
  radius) is recorded too. A gauge is dropped as a node (its area is merged with the next node downstream)
  when the snapped upstream area is below hms.min_node_upa_km2, when the snap is ambiguous (a channel cell
  in the radius is neither upstream nor downstream of the chosen cell, or the largest-upa cell has more than
  twice its upa) or when two gauges snap to the same cell. The outlet gauge is never dropped but is reported.
* Subbasins are the incremental areas between nodes; reaches are the D8 flow paths between a node and the
  next node downstream.
* Per subbasin: area, longest flow path (length and slope), basin slope, centroid, mean elevation, and
  Tc by Kirpich, Temez and the SCS lag formula. Initial Clark Tc is the median of the three, R = Tc.
  The SCS formula needs a curve number: it comes from the ESA WorldCover classes and the USDA texture of
  SoilGrids (Earth Engine statistics per subbasin, saved in data/raw/gee_subbasin_stats.json). The CN is
  used only for this Tc estimate, not as a loss method.
* Reaches: Lag routing with lag = length / hms.reach_velocity_ms as the initial value.

Outputs (data/processed/hms/): subbasins.gpkg (layers subbasins, reaches, nodes), subbasin_parameters.csv,
reach_parameters.csv, node_snapping.csv. Run with EE_PROJECT set.
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import ee
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
from pysheds.grid import Grid
from rasterio import features as rfeatures
from shapely.geometry import LineString, Point, shape
from shapely.ops import unary_union

from tambogrande_flood import hydro
from tambogrande_flood.config import PROCESSED_DIR, RAW_DIR, load_config, rel
from tambogrande_flood.gee import init_ee
from tambogrande_flood.manifest import register

MERIT = "MERIT/Hydro/v1_0_1"
RES = 0.0008333333333333334
X_EDGE0, Y_EDGE0 = -180.00041666666667, 84.99958333333333   # MERIT grid origin (upper-left cell edge)
DIR_DELTA = {1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1), 16: (0, -1), 32: (-1, -1), 64: (-1, 0), 128: (-1, 1)}
DIRMAP = (64, 128, 1, 2, 4, 8, 16, 32)       # pysheds order N, NE, E, SE, S, SW, W, NW = ESRI/MERIT codes
HMS_DIR = PROCESSED_DIR / "hms"


# ----------------------------------------------------------------------------------- downloads
def merit_window(cfg: dict) -> tuple[float, float, float, float]:
    """Cell-aligned (west, south, east, north) of the basin bounding box plus the margin."""
    basin = gpd.read_file(PROCESSED_DIR / "watershed.gpkg", layer="basin").to_crs("EPSG:4326")
    w, s, e, n = basin.total_bounds
    m = cfg["hms"]["merit_margin_deg"]
    west = X_EDGE0 + math.floor((w - m - X_EDGE0) / RES) * RES
    east = X_EDGE0 + math.ceil((e + m - X_EDGE0) / RES) * RES
    north = Y_EDGE0 - math.floor((Y_EDGE0 - (n + m)) / RES) * RES
    south = Y_EDGE0 - math.ceil((Y_EDGE0 - (s - m)) / RES) * RES
    return west, south, east, north


def download_merit(cfg: dict) -> dict[str, Path]:
    west, south, east, north = merit_window(cfg)
    paths = {}
    todo = [b for b in ("elv", "dir", "upa") if not (RAW_DIR / f"merit_{b}.tif").exists()]
    if todo:
        init_ee()
    img = ee.Image(MERIT) if todo else None
    for band in ("elv", "dir", "upa"):
        out = RAW_DIR / f"merit_{band}.tif"
        paths[band] = out
        if band not in todo:
            continue
        params = {"region": ee.Geometry.Rectangle([west, south, east, north], "EPSG:4326", geodesic=False),
                  "crs": "EPSG:4326", "crs_transform": [RES, 0, west, 0, -RES, north], "format": "GEO_TIFF"}
        url = img.select(band).getDownloadURL(params)
        resp = requests.get(url, timeout=600)
        resp.raise_for_status()
        if resp.content[:2] == b"PK":
            raise RuntimeError("Unexpected zip from Earth Engine; one band per request expected")
        out.write_bytes(resp.content)
        register(out, f"{MERIT} band {band}", "static", "3 arc-seconds (~90 m)",
                 "scripts/11_subbasins.py", f"Window W{west:.4f} S{south:.4f} E{east:.4f} N{north:.4f}; "
                 "elv and dir hydrologically conditioned; upa in km2")
        print(f"downloaded {rel(out)}")
    return paths


def download_camels_polygon(cfg: dict) -> Path:
    out = RAW_DIR / "camels_pe_PE_47E0522C_catchment.geojson"
    if out.exists():
        return out
    h = cfg["hms"]
    r = requests.get(h["camels_polygons_url"], timeout=120)
    r.raise_for_status()
    feats = [f for f in r.json()["features"] if f["properties"].get("gauge_id") == h["camels_id"]]
    if len(feats) != 1:
        raise RuntimeError(f"Expected one CAMELS-PE polygon for {h['camels_id']}, found {len(feats)}")
    out.write_text(json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")
    register(out, "CAMELS-PE v1.0.1 catchment polygon (SENAMHI, CC BY 4.0)",
             "static", "vector", "scripts/11_subbasins.py",
             f"One feature ({h['camels_id']}) from {h['camels_polygons_url']}; downloaded "
             f"{datetime.now(timezone.utc):%Y-%m-%d}")
    return out


# ----------------------------------------------------------------------------------- grid helpers
class Merit:
    """MERIT rasters on one grid plus the D8 helper functions used below."""

    def __init__(self, paths: dict[str, Path]):
        with rasterio.open(paths["dir"]) as ds:
            self.transform = ds.transform
            self.shape = ds.shape
        self.dir = rasterio.open(paths["dir"]).read(1).astype(int)
        self.upa = rasterio.open(paths["upa"]).read(1).astype(float)
        self.elv = rasterio.open(paths["elv"]).read(1).astype(float)
        self.grid = Grid.from_raster(str(paths["dir"]))
        self.fdir = self.grid.read_raster(str(paths["dir"]))
        nr, nc = self.shape
        self.lat = self.transform.f + (np.arange(nr) + 0.5) * self.transform.e
        self.lon = self.transform.c + (np.arange(nc) + 0.5) * self.transform.a
        dx_dy = [hydro.cell_lengths_m(la, RES) for la in self.lat]
        self.dx = np.array([d[0] for d in dx_dy])      # east-west cell size per row [m]
        self.dy = dx_dy[0][1]                          # north-south size [m] (varies <0.1 % here)
        # cell area per row [km2] on the ellipsoid, small-cell approximation
        self.area_row = self.dx * np.array([d[1] for d in dx_dy]) / 1e6

    def rc(self, lon: float, lat: float) -> tuple[int, int]:
        return int((lat - self.transform.f) / self.transform.e), int((lon - self.transform.c) / self.transform.a)

    def step_len(self, r: int, c: int, code: int) -> float:
        dr, dc = DIR_DELTA[code]
        return math.hypot(dc * self.dx[r], dr * self.dy)

    def downstream_path(self, r: int, c: int, stop: tuple[int, int] | None = None) -> list[tuple[int, int]]:
        """Cells from (r, c) following D8 until ``stop``, a sink, or the grid edge."""
        path = [(r, c)]
        seen = {(r, c)}
        while (r, c) != stop:
            code = self.dir[r, c]
            if code not in DIR_DELTA:
                break
            r, c = r + DIR_DELTA[code][0], c + DIR_DELTA[code][1]
            if not (0 <= r < self.shape[0] and 0 <= c < self.shape[1]) or (r, c) in seen:
                break
            path.append((r, c))
            seen.add((r, c))
        return path

    def catchment(self, r: int, c: int) -> np.ndarray:
        x, y = self.lon[c], self.lat[r]
        return np.asarray(self.grid.catchment(x=x, y=y, fdir=self.fdir, dirmap=DIRMAP, xytype="coordinate",
                                               snap="center"), dtype=bool)

    def area_km2(self, mask: np.ndarray) -> float:
        return float((mask * self.area_row[:, None]).sum())

    def flow_length_to(self, mask: np.ndarray, outlet: tuple[int, int]) -> np.ndarray:
        """Flow distance [m] from every mask cell to ``outlet`` along D8 (NaN outside the mask)."""
        dist = np.full(self.shape, np.nan)
        dist[outlet] = 0.0
        rr, cc = np.nonzero(mask)
        order = np.argsort(-self.upa[rr, cc])           # downstream cells have the larger upa
        for k in order:
            r, c = rr[k], cc[k]
            if (r, c) == outlet:
                continue
            code = self.dir[r, c]
            if code not in DIR_DELTA:
                continue
            nr_, nc_ = r + DIR_DELTA[code][0], c + DIR_DELTA[code][1]
            dist[r, c] = dist[nr_, nc_] + self.step_len(r, c, code)
        return dist

    def slope_pct(self) -> np.ndarray:
        gy = np.gradient(self.elv, axis=0) / self.dy
        gx = np.gradient(self.elv, axis=1) / self.dx[:, None]
        return 100.0 * np.hypot(gx, gy)


def snap_gauge(m: Merit, lon: float, lat: float, radius_m: float, min_upa_km2: float) -> dict:
    """Snap a gauge to the nearest channel cell (upa >= ``min_upa_km2``) within ``radius_m``.

    Ties in distance go to the larger upa. The old rule (cell of largest upa in the radius) is also
    computed and recorded. The snap is flagged ambiguous when (a) a channel cell of the radius is neither
    upstream nor downstream of the chosen cell (another channel or a tributary / main stem nearby), or
    (b) the largest-upa cell of the radius has more than twice the upa of the chosen cell.
    """
    r0, c0 = m.rc(lon, lat)
    nr = int(radius_m / m.dy) + 1
    nc = int(radius_m / m.dx[r0]) + 1
    cand = []
    for r in range(max(r0 - nr, 0), min(r0 + nr + 1, m.shape[0])):
        for c in range(max(c0 - nc, 0), min(c0 + nc + 1, m.shape[1])):
            d = math.hypot((c - c0) * m.dx[r0], (r - r0) * m.dy)
            if d <= radius_m:
                cand.append((r, c, d))
    mx = max(cand, key=lambda t: m.upa[t[0], t[1]])
    chan = [t for t in cand if m.upa[t[0], t[1]] >= min_upa_km2]
    if not chan:
        r, c, d = mx
        return {"row": r, "col": c, "snap_dist_m": d, "upa_km2": float(m.upa[r, c]), "ambiguous": True,
                "n_other_channel_cells": 0, "no_channel": True, "maxupa_dist_m": d,
                "maxupa_km2": float(m.upa[r, c])}
    r, c, d = min(chan, key=lambda t: (round(t[2], 3), -m.upa[t[0], t[1]]))
    up_mask = m.catchment(r, c)
    down = set(m.downstream_path(r, c))
    other = [(rr, cc) for rr, cc, _ in chan if (rr, cc) != (r, c) and not up_mask[rr, cc] and (rr, cc) not in down]
    big = m.upa[mx[0], mx[1]] > 2.0 * m.upa[r, c]
    return {"row": r, "col": c, "snap_dist_m": d, "upa_km2": float(m.upa[r, c]), "ambiguous": bool(other) or bool(big),
            "n_other_channel_cells": len(other), "no_channel": False, "maxupa_dist_m": mx[2],
            "maxupa_km2": float(m.upa[mx[0], mx[1]])}


# ----------------------------------------------------------------------------------- Earth Engine stats
SOIL_WEIGHTS = {"0-5cm": 5.0, "5-15cm": 10.0, "15-30cm": 15.0}


def gee_subbasin_stats(sub: gpd.GeoDataFrame, cfg: dict) -> dict:
    """WorldCover class counts and SoilGrids sand/clay (0-30 cm, g/kg) per subbasin, cached as JSON."""
    out = RAW_DIR / "gee_subbasin_stats.json"
    key = {"names": list(sub["name"]), "areas": [round(a, 3) for a in sub["area_km2"]]}
    if out.exists():
        cached = json.loads(out.read_text(encoding="utf-8"))
        if cached.get("key") == key:
            return cached
    init_ee()
    geo = sub.to_crs(cfg["crs"]).copy()
    geo["geometry"] = geo.geometry.simplify(60.0)
    geo = geo.to_crs("EPSG:4326")
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry(g.__geo_interface__, None, False), {"name": n})
                               for n, g in zip(geo["name"], geo.geometry)])
    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    hist = wc.reduceRegions(collection=fc, reducer=ee.Reducer.frequencyHistogram(), scale=30, tileScale=8)
    soil = {}
    for prop in ("sand", "clay"):
        img = ee.Image(f"projects/soilgrids-isric/{prop}_mean")
        tot = sum(SOIL_WEIGHTS.values())
        w = ee.Image(0)
        for k, v in SOIL_WEIGHTS.items():
            w = w.add(img.select(f"{prop}_{k}_mean").multiply(v))
        w = w.divide(tot)
        soil[prop] = w.rename(prop).reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=250,
                                                   tileScale=4)
    res = {"key": key, "worldcover": {}, "sand_gkg": {}, "clay_gkg": {}}
    for f in hist.getInfo()["features"]:
        res["worldcover"][f["properties"]["name"]] = f["properties"].get("histogram", {})
    for prop, name in (("sand", "sand_gkg"), ("clay", "clay_gkg")):
        for f in soil[prop].getInfo()["features"]:
            res[name][f["properties"]["name"]] = f["properties"].get("mean")
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    register(out, "ESA/WorldCover/v200 class counts (30 m) and projects/soilgrids-isric sand_mean, clay_mean "
             "(250 m, 0-30 cm depth-weighted, g/kg) per subbasin", "static (WorldCover 2021)", "30 m / 250 m",
             "scripts/11_subbasins.py", "Earth Engine reduceRegions over the subbasin polygons of script 11")
    return res


TC_NOTES = {
    "Tambo_Grande": ("Longest flow path starts in a flat desert lobe (slope ~0.002), which inflates Kirpich and "
                     "Temez; along the mountain tributary they give about 7 and 15 h (independent check). Median "
                     "28 h is an upper-biased start: suggested calibration range for Clark Tc is 7 to 57 h."),
}


# ----------------------------------------------------------------------------------- main
def main() -> None:
    cfg = load_config()
    h = cfg["hms"]
    HMS_DIR.mkdir(parents=True, exist_ok=True)
    paths = download_merit(cfg)
    camels_path = download_camels_polygon(cfg)
    m = Merit(paths)
    print(f"MERIT grid {m.shape[0]} x {m.shape[1]} cells")

    stations = pd.read_csv(PROCESSED_DIR / "senamhi_stations.csv", dtype={"station_id": str}).set_index("station_id")
    gauge_main = cfg["senamhi"]["gauge_station_id"]
    labels = dict(h["gauge_nodes"])
    labels[gauge_main] = h["outlet_label"]

    # 1. snap gauges and decide which stay as nodes
    snaps = {}
    for sid, lab in labels.items():
        st = stations.loc[sid]
        s = snap_gauge(m, st["longitude"], st["latitude"], h["snap_radius_m"], h["snap_min_upa_km2"])
        s.update({"station_id": sid, "label": lab, "station_name": st["name"],
                  "lon_snapped": m.lon[s["col"]], "lat_snapped": m.lat[s["row"]]})
        snaps[sid] = s
    cells = {}
    for sid, s in snaps.items():
        cells.setdefault((s["row"], s["col"]), []).append(sid)
    for sid, s in snaps.items():
        reasons = []
        if sid != gauge_main:
            if s["upa_km2"] < h["min_node_upa_km2"]:
                reasons.append(f"snapped upa {s['upa_km2']:.0f} km2 < {h['min_node_upa_km2']} km2")
            if s["ambiguous"]:
                reasons.append(f"ambiguous snap ({s['n_other_channel_cells']} channel cells neither upstream nor "
                               f"downstream of the chosen cell; largest upa in radius {s['maxupa_km2']:.0f} km2)")
            if len(cells[(s["row"], s["col"])]) > 1:
                reasons.append("snaps to the same cell as " + ", ".join(
                    x for x in cells[(s["row"], s["col"])] if x != sid))
        s["kept"] = not reasons
        s["reason_dropped"] = "; ".join(reasons)
    snap_df = pd.DataFrame(snaps.values())[["station_id", "station_name", "label", "kept", "reason_dropped",
                                            "upa_km2", "snap_dist_m", "maxupa_km2", "maxupa_dist_m", "ambiguous",
                                            "lon_snapped", "lat_snapped"]]
    snap_df = snap_df.sort_values("upa_km2")
    snap_df.to_csv(HMS_DIR / "node_snapping.csv", index=False, float_format="%.4f")
    print("Node snapping (MERIT upa in km2):")
    print(snap_df.drop(columns=["lon_snapped", "lat_snapped"]).to_string(index=False))
    # Ambiguity is judged for every gauge; the gauge of the outlet is never dropped.
    nodes = {sid: s for sid, s in snaps.items() if s["kept"]}

    # 2. catchments, parents and incremental subbasins
    for sid, s in nodes.items():
        s["catch"] = m.catchment(s["row"], s["col"])
        s["catch_km2"] = m.area_km2(s["catch"])
    order = sorted(nodes, key=lambda k: nodes[k]["catch_km2"])
    for sid in order:
        s = nodes[sid]
        larger = [o for o in order if nodes[o]["catch_km2"] > s["catch_km2"] and nodes[o]["catch"][s["row"], s["col"]]]
        s["parent"] = larger[0] if larger else None
    outlet = nodes[gauge_main]
    assert outlet["parent"] is None, "the Tambo Grande node must be the basin outlet"
    for sid, s in nodes.items():
        s["children"] = [o for o in nodes if nodes[o]["parent"] == sid]
        inc = s["catch"].copy()
        for ch in s["children"]:
            inc &= ~nodes[ch]["catch"]
        s["mask"] = inc
        s["area_km2"] = m.area_km2(inc)

    # 3. area checks
    total_km2 = m.area_km2(outlet["catch"])
    camels = gpd.read_file(camels_path).to_crs("EPSG:4326")
    merit_upa = outlet["upa_km2"]
    print(f"\nArea check at Tambo Grande: delineated {total_km2:.1f} km2; MERIT upa at the snapped cell "
          f"{merit_upa:.1f} km2; CAMELS-PE {cfg['obs']['area_km2']:.3f} km2 "
          f"({100 * (total_km2 / cfg['obs']['area_km2'] - 1):+.1f} %)")
    print(f"Sum of subbasin areas {sum(s['area_km2'] for s in nodes.values()):.1f} km2")

    # 4. polygons
    labels_grid = np.zeros(m.shape, dtype=np.int32)
    code = {sid: i + 1 for i, sid in enumerate(nodes)}
    for sid, s in nodes.items():
        labels_grid[s["mask"]] = code[sid]
    polys = {sid: [] for sid in nodes}
    for geom, val in rfeatures.shapes(labels_grid, mask=labels_grid > 0, transform=m.transform, connectivity=4):
        sid = [k for k, v in code.items() if v == int(val)][0]
        polys[sid].append(shape(geom))
    crs = cfg["crs"]
    rows = []
    for sid, s in nodes.items():
        g = gpd.GeoSeries([unary_union(polys[sid])], crs="EPSG:4326").to_crs(crs).iloc[0]
        rows.append({"station_id": sid, "name": s["label"], "geometry": g})
    sub = gpd.GeoDataFrame(rows, crs=crs)
    sub["area_km2"] = [nodes[k]["area_km2"] for k in sub["station_id"]]
    sub["area_polygon_km2"] = sub.geometry.area / 1e6

    ours = unary_union(list(sub.geometry))
    cam = camels.to_crs(crs).geometry.union_all()
    inter = ours.intersection(cam).area / 1e6
    union = ours.union(cam).area / 1e6
    print(f"Overlap with the CAMELS-PE polygon: polygon area {cam.area / 1e6:.1f} km2; intersection "
          f"{inter:.1f} km2 ({100 * inter / (cam.area / 1e6):.1f} % of CAMELS, {100 * inter / (ours.area / 1e6):.1f} % "
          f"of ours); IoU {100 * inter / union:.1f} %")

    # 5. stats from Earth Engine and CN
    stats = gee_subbasin_stats(sub, cfg)

    # 6. subbasin parameters
    slope = m.slope_pct()
    rows = []
    for sid, s in nodes.items():
        name = s["label"]
        mask = s["mask"]
        dist = m.flow_length_to(mask, (s["row"], s["col"]))
        far = np.unravel_index(np.nanargmax(dist), dist.shape)
        L = float(dist[far]) + 0.5 * math.hypot(m.dx[far[0]], m.dy)
        z_head, z_out = m.elv[far], m.elv[s["row"], s["col"]]
        S_lfp = max(z_head - z_out, 1.0) / L
        rr, cc = np.nonzero(mask)
        w = m.area_row[rr]
        cx, cy = float((m.lon[cc] * w).sum() / w.sum()), float((m.lat[rr] * w).sum() / w.sum())
        cent_utm = gpd.GeoSeries([Point(cx, cy)], crs="EPSG:4326").to_crs(crs).iloc[0]
        basin_slope = float((slope[mask] * m.area_row[rr]).sum() / w.sum())
        sand = stats["sand_gkg"][name] / 10.0
        clay = stats["clay_gkg"][name] / 10.0
        tex = hydro.usda_texture(sand, clay)
        hsg = hydro.hydrologic_soil_group(tex)
        hist = {int(k): v for k, v in stats["worldcover"][name].items()}
        cn = hydro.composite_cn({k: v / sum(hist.values()) for k, v in hist.items()}, hsg)
        k_tc = hydro.kirpich_tc_h(L, S_lfp)
        t_tc = hydro.temez_tc_h(L / 1000.0, S_lfp)
        s_tc = hydro.scs_tc_h(L, basin_slope, cn)
        tc = hydro.median3(k_tc, t_tc, s_tc)
        down = nodes[s["parent"]]["label"] if s["parent"] else ""
        rows.append({
            "subbasin": f"SB_{name}", "node": name, "station_id": sid, "downstream_node": down,
            "area_km2": s["area_km2"], "lfp_length_km": L / 1000.0, "lfp_slope_mm": S_lfp,
            "basin_slope_pct": basin_slope, "centroid_lon": cx, "centroid_lat": cy,
            "centroid_x_utm": cent_utm.x, "centroid_y_utm": cent_utm.y,
            "mean_elev_m": float((m.elv[mask] * m.area_row[rr]).sum() / w.sum()),
            "outlet_elev_m": z_out, "lfp_head_elev_m": z_head,
            "sand_pct": sand, "clay_pct": clay, "texture": tex, "hsg": hsg, "cn_for_scs_lag": cn,
            "tc_kirpich_h": k_tc, "tc_temez_h": t_tc, "tc_scs_h": s_tc, "tc_median_h": tc,
            "clark_tc_h": tc, "clark_r_h": tc, "notes": TC_NOTES.get(name, ""),
        })
    par = pd.DataFrame(rows).sort_values("area_km2", ascending=False)
    par.to_csv(HMS_DIR / "subbasin_parameters.csv", index=False, float_format="%.4f")

    # 7. reaches
    reach_rows, lines = [], []
    for sid, s in nodes.items():
        if not s["parent"]:
            continue
        p = nodes[s["parent"]]
        path = m.downstream_path(s["row"], s["col"], stop=(p["row"], p["col"]))
        assert path[-1] == (p["row"], p["col"]), f"flow path of {s['label']} does not reach {p['label']}"
        length = sum(m.step_len(r, c, m.dir[r, c]) for r, c in path[:-1])
        z0, z1 = m.elv[path[0]], m.elv[path[-1]]
        lag_h = hydro.reach_lag_h(length, h["reach_velocity_ms"])
        reach_rows.append({"reach": f"R_{s['label']}_to_{p['label']}", "from_node": s["label"],
                           "to_node": p["label"], "length_km": length / 1000.0,
                           "slope_mm": max(z0 - z1, 0.0) / length, "lag_h": lag_h, "lag_min": lag_h * 60,
                           "velocity_ms": h["reach_velocity_ms"]})
        pts = gpd.GeoSeries([LineString([(m.lon[c], m.lat[r]) for r, c in path])], crs="EPSG:4326").to_crs(crs)
        lines.append(pts.iloc[0])
    reach_df = pd.DataFrame(reach_rows)
    reach_df.to_csv(HMS_DIR / "reach_parameters.csv", index=False, float_format="%.4f")
    reach_gdf = gpd.GeoDataFrame(reach_df, geometry=lines, crs=crs)

    # 8. Nacara -> Tambo Grande lag against the cross-correlation
    nac = snaps.get("47E0415A")
    if nac is not None:
        path = m.downstream_path(nac["row"], nac["col"], stop=(outlet["row"], outlet["col"]))
        if path[-1] == (outlet["row"], outlet["col"]):
            length = sum(m.step_len(r, c, m.dir[r, c]) for r, c in path[:-1])
            tt = pd.read_csv(PROCESSED_DIR / "travel_times.csv", dtype={"station_id": str}).set_index("station_id")
            lag_x = tt.loc["47E0415A", "lag_h"]
            print(f"\nNacara -> Tambo Grande: D8 path {length / 1000:.1f} km, lag at {h['reach_velocity_ms']} m/s = "
                  f"{hydro.reach_lag_h(length, h['reach_velocity_ms']):.1f} h; cross-correlation lag of the level "
                  f"series = {lag_x} h (r = {tt.loc['47E0415A', 'correlation']}); the velocity that gives "
                  f"{lag_x} h is {length / lag_x / 3600:.2f} m/s")
        else:
            print("\nNacara does not drain to Tambo Grande in the MERIT grid; lag comparison skipped")

    # 9. nodes layer and gpkg
    node_gdf = gpd.GeoDataFrame(
        [{"node": s["label"], "station_id": sid, "upa_km2": s["upa_km2"], "catchment_km2": s["catch_km2"],
          "downstream_node": nodes[s["parent"]]["label"] if s["parent"] else ""} for sid, s in nodes.items()],
        geometry=gpd.GeoSeries([Point(s["lon_snapped"], s["lat_snapped"]) for s in nodes.values()],
                               crs="EPSG:4326").to_crs(crs), crs=crs)
    gpkg = HMS_DIR / "subbasins.gpkg"
    if gpkg.exists():
        gpkg.unlink()
    sub_out = sub.merge(par[["node", "downstream_node", "clark_tc_h"]], left_on="name", right_on="node") \
        .drop(columns="node")
    sub_out.to_file(gpkg, layer="subbasins", driver="GPKG")
    reach_gdf.to_file(gpkg, layer="reaches", driver="GPKG")
    node_gdf.to_file(gpkg, layer="nodes", driver="GPKG")
    # same layers as shapefiles for the HMS background map (shapefiles need no GDAL GPKG support in HMS)
    shp_dir = HMS_DIR / "shp"
    shp_dir.mkdir(exist_ok=True)
    short = {"downstream_node": "down_node", "area_polygon_km2": "area_poly", "catchment_km2": "catch_km2",
             "station_id": "station", "length_km": "len_km", "clark_tc_h": "clark_tc", "velocity_ms": "vel_ms"}
    for layer, gdf in (("subbasins", sub_out), ("reaches", reach_gdf), ("nodes", node_gdf)):
        gdf.rename(columns=short).to_file(shp_dir / f"{layer}.shp")
    print(f"\nWrote {rel(gpkg)} (subbasins, reaches, nodes) and the CSV tables in {rel(HMS_DIR)}")
    print("\nSubbasin parameters (initial values):")
    cols = ["subbasin", "area_km2", "lfp_length_km", "lfp_slope_mm", "basin_slope_pct", "cn_for_scs_lag",
            "tc_kirpich_h", "tc_temez_h", "tc_scs_h", "tc_median_h"]
    print(par[cols].round(3).to_string(index=False))
    print("\nReaches:")
    print(reach_df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
