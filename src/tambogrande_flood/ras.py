"""Build, run and read a HEC-RAS 7 two-dimensional model from scripts.

The steps that RAS Mapper normally does by hand go through the HEC-RAS libraries:
* terrain: ``RasProcess.exe CreateTerrain``;
* empty geometry and terrain / Manning's n association: ``RasProcess.exe -Command=CreateGeometry`` and
  ``-Command=SetGeometryAssociation``;
* mesh and land cover layer: ``RasMapperLib`` classes called from Windows PowerShell 5.1 (scripts/ras_api/*.ps1),
  because the library targets .NET Framework 4.7.2 and ``RasProcess.exe -Command=GenerateMesh`` stops with an
  index error after generating the cells.

The text project files (.prj, .g01, .u01, .p01) use the HEC-RAS key=value format. Ras.exe reads the text geometry,
rewrites the geometry HDF, computes the 2D property tables from the associated terrain and land cover, and runs the
plan. Results are read from the plan HDF.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Polygon, box

API_DIR = Path(__file__).resolve().parents[2] / "scripts" / "ras_api"
POWERSHELL = "powershell.exe"     # Windows PowerShell 5.1 (.NET Framework), not pwsh


# ----------------------------------------------------------------------------------------------- geometry inputs

def river_mask(upa_km2: np.ndarray, min_km2: float) -> np.ndarray:
    """Main channel cells: upstream area at least ``min_km2``."""
    return upa_km2 >= min_km2


def floodplain_mask(hand: np.ndarray, river: np.ndarray, cell_m: float, hand_max: float, dist_max: float) -> np.ndarray:
    """Cells with HAND <= hand_max within dist_max of the main channel, largest connected patch, holes filled."""
    dist = ndimage.distance_transform_edt(~river) * cell_m
    m = (dist <= dist_max) & (hand <= hand_max)
    lab, n = ndimage.label(m)
    if n == 0:
        raise ValueError("empty floodplain mask")
    k = int(np.argmax(np.bincount(lab.ravel())[1:])) + 1
    return ndimage.binary_fill_holes(lab == k)


def resample_ring(poly: Polygon, spacing: float) -> Polygon:
    """Polygon with vertices evenly spaced along its outer ring.

    RasMapperLib fails while generating face points for perimeters with irregular vertex spacing; vertices at the
    cell size avoid it.
    """
    ring = poly.exterior
    n = max(int(ring.length / spacing), 8)
    pts = [ring.interpolate(s).coords[0] for s in np.linspace(0.0, ring.length, n, endpoint=False)]
    out = Polygon(pts)
    if not out.is_valid:
        raise ValueError("resampled perimeter is not a valid polygon")
    return out


def clip_to_box(poly: Polygon, bounds: tuple[float, float, float, float]) -> Polygon:
    """Largest part of ``poly`` inside the box (x0, y0, x1, y1), without holes."""
    p = poly.intersection(box(*bounds))
    if p.geom_type != "Polygon":
        p = max(p.geoms, key=lambda g: g.area)
    return Polygon(p.exterior)


def bc_line(poly: Polygon, x: float, river_y: float, half_width: float, outward: float) -> list[tuple[float, float]]:
    """Boundary condition line on the vertical side x of the perimeter, at most ``half_width`` either side of the river.

    The line runs along the perimeter, ``outward`` metres outside it (positive = towards larger x), as RAS Mapper
    expects for external boundaries.
    """
    side = poly.exterior.intersection(LineString([(x, -1e9), (x, 1e9)]).buffer(1.0))
    parts = [g for g in getattr(side, "geoms", [side]) if g.length > 1.0]
    parts = [g for g in parts if min(c[1] for c in g.coords) - 1 <= river_y <= max(c[1] for c in g.coords) + 1]
    if not parts:
        raise ValueError(f"the perimeter has no side at x={x} across the river (y={river_y})")
    ys = [c[1] for c in parts[0].coords]
    top, bottom = min(max(ys), river_y + half_width), max(min(ys), river_y - half_width)
    return [(x + outward, top), (x + outward, bottom)]


def channel_slope(dem: np.ndarray, river: np.ndarray, cell_m: float, start: tuple[int, int], end: tuple[int, int]) -> dict:
    """Mean bed slope between two channel cells: drop of the DEM / shortest path length through the channel mask."""
    idx = -np.ones(river.shape, dtype=np.int64)
    rr, cc = np.nonzero(river)
    idx[rr, cc] = np.arange(rr.size)
    rows, cols, w = [], [], []
    for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        r2, c2 = rr + dr, cc + dc
        ok = (r2 >= 0) & (r2 < river.shape[0]) & (c2 >= 0) & (c2 < river.shape[1])
        ok[ok] &= river[r2[ok], c2[ok]]
        rows.append(idx[rr[ok], cc[ok]])
        cols.append(idx[r2[ok], c2[ok]])
        w.append(np.full(ok.sum(), cell_m * (np.sqrt(2.0) if dr and dc else 1.0)))
    rows, cols, w = map(np.concatenate, (rows, cols, w))
    g = coo_matrix((np.r_[w, w], (np.r_[rows, cols], np.r_[cols, rows])), shape=(rr.size, rr.size)).tocsr()
    a, b = idx[start], idx[end]
    if a < 0 or b < 0:
        raise ValueError("start or end cell is not on the channel mask")
    length = float(dijkstra(g, indices=a)[b])
    if not np.isfinite(length):
        raise ValueError("start and end cells are not connected through the channel mask")
    drop = float(dem[start] - dem[end])
    return {"length_m": length, "drop_m": drop, "slope": drop / length}


# ----------------------------------------------------------------------------------------------- text files

def _f16(v: float) -> str:
    s = f"{v:.4f}"
    if len(s) > 16:
        s = f"{v:.{max(0, 16 - len(str(int(v))) - 1)}f}"
    return s.rjust(16)


def _rows(xy, per_line: int) -> list[str]:
    vals = [_f16(float(v)) for p in xy for v in p]
    return ["".join(vals[i:i + per_line]) for i in range(0, len(vals), per_line)]


def _ten(values, width: int = 8) -> list[str]:
    s = [f"{v:{width}.2f}" for v in values]
    return ["".join(s[i:i + 10]) for i in range(0, len(s), 10)]


def ras_date(ts: pd.Timestamp) -> str:
    """'07MAR2023,1700' as in the plan Simulation Date line."""
    return ts.strftime("%d%b%Y").upper() + "," + ts.strftime("%H%M")


def geometry_text(title: str, area: str, perimeter: Polygon, cells: np.ndarray, cell_size: float,
                  bc_lines: dict[str, list[tuple[float, float]]], default_n: float, mesh_time: str) -> str:
    """Text geometry (.g01) with one 2D flow area and its external boundary condition lines."""
    ext = list(perimeter.exterior.coords)[:-1]
    x0, y0, x1, y1 = perimeter.bounds
    c = perimeter.centroid
    g = [f"Geom Title={title}", "Program Version=7.00", f"Viewing Rectangle= {x0} , {x1} , {y1} , {y0} ", "",
         f"Storage Area={area:<16},{c.x:.4f},{c.y:.4f}", f"Storage Area Surface Line= {len(ext)} "]
    g += _rows(ext, 2)
    g += ["Storage Area Type= 0 ", "Storage Area Area=", "Storage Area Min Elev=", "Storage Area Is2D=-1",
          f"Storage Area Point Generation Data=,,{cell_size:g},{cell_size:g}", f"Storage Area 2D Points= {len(cells)} "]
    g += _rows(cells, 4)
    g += [f"Storage Area 2D PointsPerimeterTime={mesh_time}", f"Storage Area Mannings={default_n}",
          "2D Cell Volume Filter Tol=0.003", "2D Face Profile Filter Tol=0.003",
          "2D Face Area Elevation Profile Filter Tol=0.003", "2D Face Area Elevation Conveyance Ratio=0.02", ""]
    for name, (a, b) in bc_lines.items():
        m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        g += [f"BC Line Name={name:<32}", f"BC Line Storage Area={area:<16}",
              f"BC Line Start Position= {a[0]} , {a[1]} ", f"BC Line Middle Position= {m[0]} , {m[1]} ",
              f"BC Line End Position= {b[0]} , {b[1]} ", "BC Line Arc= 2 "]
        g += _rows([a, b], 4)
        g += [f"BC Line Text Position= {m[0]} , {m[1]} ", ""]
    g += ["LCMann Time=Dec/30/1899 00:00:00", "LCMann Region Time=Dec/30/1899 00:00:00", "LCMann Table=0",
          "Chan Stop Cuts=-1", "", "Use User Specified Reach Order=0", "GIS Ratio Cuts To Invert=-1",
          "GIS Limit At Bridges=0", "Composite Channel Slope=5", ""]
    return "\n".join(g)


def _bc_location(area: str, line: str) -> str:
    return f"Boundary Location={'':16},{'':16},{'':8},{'':8},{'':16},{area:<16},{'':16},{line:<32},{'':32}"


def unsteady_text(title: str, area: str, upstream: str, downstream: str, flows: list[float],
                  inflow_slope: float, outflow_slope: float) -> str:
    """Unsteady flow file: hourly flow hydrograph on ``upstream``, normal depth on ``downstream``."""
    u = [f"Flow Title={title}", "Program Version=7.00", "Use Restart= 0 ", _bc_location(area, upstream),
         "Interval=1HOUR", f"Flow Hydrograph= {len(flows)} "] + _ten(flows) + [
         "Stage Hydrograph TW Check=0", f"Flow Hydrograph Slope= {inflow_slope:.6f} ", "DSS Path=", "Use DSS=False",
         "Use Fixed Start Time=False", "Fixed Start Date/Time=,", "Is Critical Boundary=False",
         "Critical Boundary Flow=", _bc_location(area, downstream), f"Friction Slope={outflow_slope:.6f},0", ""]
    return "\n".join(u)


def plan_text(title: str, short_id: str, start: pd.Timestamp, end: pd.Timestamp, geom: str, flow: str,
              dt: str, out_interval: str = "1HOUR") -> str:
    p = [f"Plan Title={title}", "Program Version=7.00", f"Short Identifier={short_id}",
         f"Simulation Date={ras_date(start)},{ras_date(end)}", f"Geom File={geom}", f"Flow File={flow}",
         f"Computation Interval={dt}", f"Output Interval={out_interval}", f"Instantaneous Interval={out_interval}",
         f"Mapping Interval={out_interval}", "Run HTab= 1 ", "Run UNet= 1 ", "Run Sediment= 0 ",
         "Run PostProcess= 1 ", "Run WQNet= 0 ", "Run RASMapper= 0 ", "UNET D2 Cores= 0 ", ""]
    return "\n".join(p)


def project_text(title: str, geoms: list[str], flows: list[str], plans: list[str], current: str) -> str:
    t = [f"Proj Title={title}", f"Current Plan={current}", "Default Exp/Contr=0.3,0.1", "SI Units"]
    t += [f"Geom File={g}" for g in geoms] + [f"Unsteady File={f}" for f in flows] + [f"Plan File={p}" for p in plans]
    t += ["Y Axis Title=Elevation", "X Axis Title(PF)=Main Channel Distance", "X Axis Title(XS)=Station",
          "BEGIN DESCRIPTION:", "END DESCRIPTION:", ""]
    return "\n".join(t)


def rasmap_text(projection: str, geometries: dict[str, str], terrain: str, landcover: str) -> str:
    gl = "\n".join(f'    <Layer Name="{n}" Type="RASGeometry" Filename=".\\{f}" />' for n, f in geometries.items())
    return (f"<RASMapper>\n  <Version>2.0.0</Version>\n  <RASProjectionFilename Filename=\".\\{projection}\" />\n"
            f"  <Geometries>\n{gl}\n  </Geometries>\n"
            f"  <MapLayers>\n    <Layer Name=\"LandCover\" Type=\"LandCoverLayer\" Filename=\".\\{landcover}\" />\n  </MapLayers>\n"
            f"  <Terrains>\n    <Layer Name=\"Terrain\" Type=\"TerrainLayer\" Filename=\".\\{terrain}\" />\n  </Terrains>\n"
            "  <Units>SI Units</Units>\n</RASMapper>\n")


def write_text(path: Path, text: str) -> None:
    with open(path, "w", newline="\r\n", encoding="ascii") as fh:
        fh.write(text)


# ----------------------------------------------------------------------------------------------- HEC-RAS tools

def _run(cmd: list[str], cwd: Path | None = None, timeout: int = 3600) -> str:
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, errors="replace")
    out = "\n".join(l for l in (r.stdout + r.stderr).splitlines() if not l.startswith("PROGRESS="))
    if r.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed ({r.returncode}):\n{out}")
    return out


def rasprocess(install: Path, *args: str) -> str:
    return _run([str(install / "RasProcess.exe"), *args])


def create_terrain(install: Path, dem: Path, prj: Path, out_hdf: Path) -> str:
    out_hdf.parent.mkdir(parents=True, exist_ok=True)
    return rasprocess(install, "CreateTerrain", "units=Meters", "stitch=true", f"prj={prj}", f"out={out_hdf}", str(dem))


def create_geometry(install: Path, hdf: Path, title: str) -> str:
    if hdf.exists():
        hdf.unlink()
    return rasprocess(install, "-Command=CreateGeometry", f"GeometryFilename={hdf}", f"Title={title}", "UnitSystem=SI")


def associate(install: Path, hdf: Path, terrain: Path, landcover: Path) -> str:
    out = rasprocess(install, "-Command=SetGeometryAssociation", f"GeometryFilename={hdf}",
                     f"TerrainFilename={terrain}", f"NValueFilename={landcover}")
    if "Terrain association set" not in out or "N-Value association set" not in out:
        raise RuntimeError(f"association failed:\n{out}")
    return out


def _powershell(script: str, *args: str, timeout: int = 1800) -> str:
    return _run([POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(API_DIR / script), *args],
                timeout=timeout)


def generate_mesh(install: Path, hdf: Path, perimeter_shp: Path, cell_size: float, name: str) -> str:
    out = _powershell("generate_mesh.ps1", str(install), str(hdf), str(perimeter_shp), f"{cell_size}", name)
    if "result: True" not in out:
        raise RuntimeError(f"mesh generation failed:\n{out}")
    return out


def create_landcover(install: Path, raster: Path, prj: Path, out_hdf: Path, classes: dict[int, str],
                     bounds: tuple[float, float, float, float], cell: float) -> str:
    """Land cover layer (HDF + GeoTIFF) from a classified raster; class 0 is NoData."""
    out_hdf.parent.mkdir(parents=True, exist_ok=True)
    spec = ";".join(f"{k}={v}" for k, v in {0: "NoData", **classes}.items())
    x0, y0, x1, y1 = bounds
    out = _powershell("create_landcover.ps1", str(install), str(raster), str(prj), str(out_hdf), spec,
                      f"{x1},{x0},{y1},{y0}", f"{cell}")
    if "success: True" not in out:
        raise RuntimeError(f"land cover layer failed:\n{out}")
    return out


def set_landcover_n(hdf: Path, n_by_name: dict[str, float], nodata_n: float) -> pd.DataFrame:
    """Write Manning's n of every class into the land cover HDF (table /Variables)."""
    with h5py.File(hdf, "r+") as f:
        if "Variables" not in f:
            raise KeyError(f"{hdf} has no /Variables table; resave the layer with RasMapperLib first")
        v = f["Variables"][()]
        for r in v:
            name = r["Name"].decode()
            r["ManningsN"] = nodata_n if name == "NoData" else n_by_name[name]
        for col in v.dtype.names:
            if col not in ("Name", "ManningsN"):
                v[col] = 0.0
        f["Variables"][...] = v
        return pd.DataFrame({"class": [x.decode() for x in v["Name"]], "mannings_n": v["ManningsN"].astype(float)})


def run_plan(install: Path, prj: Path, plan: Path, timeout: int = 7200) -> str:
    """Compute one plan with Ras.exe (batch mode) and return the compute messages of the plan HDF.

    Ras.exe only accepts project and plan names in double quotes, so the call goes through a .bat file. With -c it
    computes the project's current plan, so the Current Plan line of the .prj is set to ``plan`` first.
    """
    text = prj.read_text(encoding="ascii")
    text, n = re.subn(r"^Current Plan=.*$", f"Current Plan={plan.suffix[1:]}", text, flags=re.M)
    if n != 1:
        raise ValueError(f"{prj.name} has no Current Plan line")
    write_text(prj, text)
    bat = prj.parent / f"_run_{plan.suffix[1:]}.bat"
    bat.write_text(f'"{install / "Ras.exe"}" -c -hideCompute "{prj}" "{plan}"\r\n', encoding="ascii")
    hdf = Path(str(plan) + ".hdf")
    if hdf.exists():
        hdf.unlink()
    try:
        subprocess.run(["cmd.exe", "/c", str(bat)], cwd=prj.parent, timeout=timeout, capture_output=True)
    finally:
        bat.unlink(missing_ok=True)
    if not hdf.exists():
        raise RuntimeError(f"Ras.exe wrote no {hdf.name}")
    msg = compute_messages(hdf)
    if "Finished Unsteady Flow Simulation" not in msg:
        raise RuntimeError(f"{plan.name} did not finish:\n{msg}")
    return msg


def compute_messages(p_hdf: Path) -> str:
    with h5py.File(p_hdf, "r") as f:
        return f["Results/Summary/Compute Messages (text)"][()][0].decode(errors="replace")


def volume_error_pct(messages: str) -> float:
    m = re.search(r"Overall Volume Accounting Error as percentage:\s*([-\d.Ee+]+)", messages)
    return float(m.group(1)) if m else float("nan")


# ----------------------------------------------------------------------------------------------- results

TS = "Results/Unsteady/Output/Output Blocks/Base Output/Unsteady Time Series"


def read_mesh(hdf: Path, area: str) -> dict:
    with h5py.File(hdf, "r") as f:
        att = f["Geometry/2D Flow Areas/Attributes"][()]
        names = [a.decode() for a in att["Name"]]
        n = int(att["Cell Count"][names.index(area)])
        g = f[f"Geometry/2D Flow Areas/{area}"]
        min_elev = g["Cells Minimum Elevation"][:n] if "Cells Minimum Elevation" in g else None  # after preprocessing
        return {"xy": g["Cells Center Coordinate"][:n], "min_elev": min_elev, "n_cells": n}


def read_results(p_hdf: Path, area: str) -> dict:
    """Times (naive local, as in the plan) and water surface of the real cells; BC flows and stages."""
    with h5py.File(p_hdf, "r") as f:
        stamps = [s.decode() for s in f[f"{TS}/Time Date Stamp"][()]]
        times = pd.to_datetime(stamps, format="%d%b%Y %H:%M:%S")
        mesh = read_mesh(p_hdf, area)
        ws = f[f"{TS}/2D Flow Areas/{area}/Water Surface"][:, :mesh["n_cells"]]
        bc = {k: f[f"{TS}/2D Flow Areas/{area}/Boundary Conditions/{k}"][()]
              for k in f[f"{TS}/2D Flow Areas/{area}/Boundary Conditions"] if " - " not in k}
    return {"times": pd.DatetimeIndex(times), "ws": ws, "bc": bc, **mesh}


def gauge_cell(xy: np.ndarray, min_elev: np.ndarray, x: float, y: float, radius: float) -> int:
    """Cell with the lowest bed within ``radius`` of the gauge coordinates (the channel next to the gauge)."""
    d = np.hypot(xy[:, 0] - x, xy[:, 1] - y)
    near = np.flatnonzero(d <= radius)
    if near.size == 0:
        raise ValueError("no cell within the search radius of the gauge")
    return int(near[np.argmin(min_elev[near])])


def stage_scores(obs: pd.Series, sim: pd.Series, offset: float | None = None) -> dict:
    """Scores of simulated stage against the gauge reading on common hours.

    The gauge reads from its own staff zero, so sim + offset is compared with obs. With ``offset=None`` the offset is
    the median of obs - sim over the hours (fitted); otherwise it is fixed.
    """
    df = pd.concat({"obs": obs, "sim": sim}, axis=1).dropna()
    fitted = offset is None
    if fitted:
        offset = float((df["obs"] - df["sim"]).median())
    s = df["sim"] + offset
    o = df["obs"]
    err = s - o
    rng_o, rng_s = o.max() - o.min(), s.max() - s.min()
    return {"n_hours": int(len(df)), "offset_m": round(offset, 3), "offset_fitted": fitted,
            "rmse_m": float(np.sqrt((err ** 2).mean())), "bias_m": float(err.mean()),
            "nse": float(1 - (err ** 2).sum() / ((o - o.mean()) ** 2).sum()),
            "obs_range_m": float(rng_o), "sim_range_m": float(rng_s), "range_ratio": float(rng_s / rng_o),
            "peak_obs_m": float(o.max()), "peak_sim_m": float(s.max()),
            "peak_time_error_h": float((s.idxmax() - o.idxmax()) / pd.Timedelta(hours=1))}


def cell_index_grid(xy: np.ndarray, transform, shape: tuple[int, int], inside: np.ndarray) -> np.ndarray:
    """Index of the mesh cell that holds each raster pixel (nearest cell centre; HEC-RAS cells are the Voronoi
    cells of their centres away from the perimeter), -1 outside the 2D area."""
    rows, cols = np.nonzero(inside)
    px = transform.c + (cols + 0.5) * transform.a
    py = transform.f + (rows + 0.5) * transform.e
    _, k = cKDTree(xy).query(np.c_[px, py])
    out = np.full(shape, -1, dtype=np.int64)
    out[rows, cols] = k
    return out


def depth_grid(ws_cells: np.ndarray, cell_idx: np.ndarray, terrain: np.ndarray) -> np.ndarray:
    """Depth on the terrain grid: cell water surface (flat over the cell) minus terrain; NaN outside the 2D area."""
    d = np.full(terrain.shape, np.nan, dtype="float32")
    ok = cell_idx >= 0
    d[ok] = np.maximum(ws_cells[cell_idx[ok]] - terrain[ok], 0.0)
    return d


def contingency(model_wet: np.ndarray, obs_wet: np.ndarray, domain: np.ndarray) -> dict:
    """Hit rate, false alarm ratio and critical success index of a wet / dry map against an observed one."""
    m, o = model_wet[domain], obs_wet[domain]
    hits, misses, fa = int((m & o).sum()), int((~m & o).sum()), int((m & ~o).sum())
    return {"hits": hits, "misses": misses, "false_alarms": fa,
            "hit_rate": hits / max(hits + misses, 1), "false_alarm_ratio": fa / max(hits + fa, 1),
            "csi": hits / max(hits + misses + fa, 1)}


def clean_results(folder: Path, stem: str) -> None:
    """Delete outputs of earlier runs (plan HDF, DSS, logs) so a run never reads stale results."""
    for p in folder.glob(f"{stem}.*"):
        if re.search(r"\.(p\d\d\.hdf|p\d\d\.tmp\.hdf|dss|b\d\d|bco\d\d|ic\.o\d\d|x\d\d|computeMsgs\.txt)$", p.name):
            p.unlink()
    for d in folder.glob("Backup"):
        shutil.rmtree(d, ignore_errors=True)
