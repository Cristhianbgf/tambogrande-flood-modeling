"""Publication figures of the HEC-RAS 2D model (reads the outputs of scripts 21 to 23; runs nothing).

    outputs/figures/ras_fig1_study_area.png     (a) Piura basin and gauges, (b) model area on the terrain
    outputs/figures/ras_fig2_workflow.png       method flow diagram (copy at the repo root: workflow.png)
    outputs/figures/ras_fig3_mesh.png           computational mesh around the gauge
    outputs/figures/ras_fig4_manning.png        Manning's n by land cover
    outputs/figures/ras_fig5_stage.png          flow and stage at the Tambo Grande gauge, calibration and validation
    outputs/figures/ras_fig6_calibration.png    stage RMSE against the Manning's n multiplier; simulated vs observed stage
    outputs/figures/ras_fig7_sentinel1.png      agreement of the model wet area with Sentinel-1 on 10 and 22 March 2023
    outputs/figures/ras_fig8_false_alarms.png   agreement areas by WorldCover class on the two Sentinel-1 dates
    outputs/figures/ras_fig9_max_depth.png      maximum depth of the March 2023 event, with a location inset

Layout follows common practice in flood-model papers (e.g. Zotou et al., 2022, Water 14, 4020): labelled panels, axis
titles with units, satellite passes marked on the hydrograph, maps on a terrain hillshade with coordinates, scale bar
and north arrow. Figures carry no explanatory text boxes; explanations belong in the captions. Colours are a
colour-blind-checked categorical set (blue, orange, aqua) and a single-hue blue ramp.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd
import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Polygon, Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from pyproj import Transformer
from rasterio import features

from tambogrande_flood.config import FIGURES_DIR, PROCESSED_DIR, REPO_ROOT, load_config

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e4e3df"
DEPTH_RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]   # blue steps 250 to 700
TOWN = (-80.3436, -4.9264)        # Tambogrande, main square (lon, lat)
W_FULL = 6.7                      # 17 cm, journal double column
OLD_FIGURES = ("ras_stage.png", "ras_calibration.png", "ras_sentinel1_check.png", "ras_max_depth.png",
               "ras_fig3_model_setup.png", "ras_fig3_manning.png", "ras_fig4_mesh.png", "ras_fig4_stage.png", "ras_fig5_calibration.png", "ras_fig6_sentinel1.png",
               "ras_fig7_false_alarms.png", "ras_fig8_max_depth.png")
# WorldCover classes: one colour per class (land-cover convention, muted), keyed by the class name of config.yml
LC_COLORS = {"Tree cover": "#1f7a4d", "Shrubland": "#b8a944", "Grassland": "#a3d18c", "Cropland": "#f0c987",
             "Built-up": "#b0413e", "Bare-sparse vegetation": "#d9d2c3", "Permanent water": BLUE,
             "Herbaceous wetland": "#5fb8b0"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight",
    "legend.frameon": True, "legend.framealpha": 0.92, "legend.edgecolor": GRID})


def panel(ax, letter, x=-0.07, y=1.02):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")


def map_title(ax, letter, text=""):
    """Left-aligned panel title with a bold letter, e.g. '(a) 10 March 2023, 18:44'."""
    ax.set_title(rf"$\bf{{({letter})}}$ {text}".rstrip(), loc="left", fontsize=8.5, pad=4)


def hillshade(z: np.ndarray, cell: float, az: float = 315.0, alt: float = 45.0) -> np.ndarray:
    gy, gx = np.gradient(z, cell)
    slope = np.pi / 2 - np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    a, b = np.radians(az), np.radians(alt)
    return np.clip(np.sin(b) * np.sin(slope) + np.cos(b) * np.cos(slope) * np.cos(a - aspect), 0, 1)


HALO = [pe.withStroke(linewidth=2.4, foreground="white")]
TO_GEO = Transformer.from_crs(32717, 4326, always_xy=True)
TO_UTM = Transformer.from_crs(4326, 32717, always_xy=True)


def dms(value: float, axis: str, seconds: bool = False) -> str:
    """80.3333 -> 80°20′W; with seconds, 80°20′30″W."""
    hemi = ("W" if value < 0 else "E") if axis == "x" else ("S" if value < 0 else "N")
    v = abs(value) + 1e-9
    d = int(v)
    m = int((v - d) * 60)
    s = round(((v - d) * 60 - m) * 60)
    if s == 60:
        m, s = m + 1, 0
    return f"{d}°{m:02d}′{s:02d}″{hemi}" if seconds else f"{d}°{m:02d}′{hemi}"


def scale_bar(ax, bounds, length, unit_scale, unit="km", x_frac=0.06, y_frac=0.05):
    """Cartographic scale bar: four alternating black and white segments, labels at 0, half and full length.

    ``length`` is in map units; ``unit_scale`` converts map units to the labelled unit.
    """
    x0, y0, x1, y1 = bounds
    w, h = x1 - x0, y1 - y0
    bx, by = x0 + x_frac * w, y0 + y_frac * h
    bh = 0.016 * h
    for i in range(4):
        ax.add_patch(Rectangle((bx + i * length / 4, by), length / 4, bh, fc=INK if i % 2 == 0 else "white", ec=INK,
                               lw=0.5, zorder=9))
    for f in (0, 0.5, 1):
        v = f * length * unit_scale
        ax.text(bx + f * length, by + bh + 0.012 * h, f"{v:g}", ha="center", va="bottom", fontsize=6.5, zorder=9,
                path_effects=HALO)
    ax.text(bx + length + 0.012 * w, by + bh / 2, unit, ha="left", va="center", fontsize=6.5, zorder=9, path_effects=HALO)


def compass(ax, bounds, x_frac=0.885, y_frac=0.83, size_frac=0.062):
    """Four-point compass rose (each point half black, half white) with N, E, S and W, as on topographic maps."""
    x0, y0, x1, y1 = bounds
    w, h = x1 - x0, y1 - y0
    r = size_frac * min(w, h)
    cx, cy = x0 + x_frac * w, y0 + y_frac * h
    k = r * 0.22                                            # half width of each point at the centre
    for ang in (90, 0, 270, 180):                           # N, E, S, W
        a = np.radians(ang)
        tip = (cx + r * np.cos(a), cy + r * np.sin(a))
        left = (cx + k * np.cos(a + np.pi / 2), cy + k * np.sin(a + np.pi / 2))
        right = (cx + k * np.cos(a - np.pi / 2), cy + k * np.sin(a - np.pi / 2))
        ax.add_patch(Polygon([(cx, cy), left, tip], closed=True, fc=INK, ec=INK, lw=0.5, zorder=9))
        ax.add_patch(Polygon([(cx, cy), right, tip], closed=True, fc="white", ec=INK, lw=0.5, zorder=9))
    for ang, lab, big in ((90, "N", True), (0, "E", False), (270, "S", False), (180, "W", False)):
        a = np.radians(ang)
        d = r * (1.32 if big else 1.28)
        ax.text(cx + d * np.cos(a), cy + d * np.sin(a), lab, ha="center", va="center",
                fontsize=8 if big else 6, fontweight="bold" if big else "normal", zorder=9, path_effects=HALO)


def frame_style(ax):
    """Map frame: no axis titles, no inner grid, short inward ticks on the four sides, labels on bottom and left."""
    ax.grid(False)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(top=True, right=True, direction="in", length=3, width=0.6, labelsize=6.8, pad=3)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_edgecolor(INK)
        s.set_linewidth(0.7)


def map_frame(ax, bounds, step_min=2.0, scale_x=0.06, sb_m=2000, seconds=False, rose=True):
    """Map in UTM 17S metres labelled with geographic coordinates on the frame (degrees and minutes).

    Ticks on the bottom and left edges sit where each meridian or parallel crosses that edge; at this size the meridians
    are vertical to within 0.06 degrees (grid convergence), so the top and right ticks repeat the same positions.
    """
    x0, y0, x1, y1 = bounds
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    lon0, lat0 = TO_GEO.transform(x0, y0)
    lon1, lat1 = TO_GEO.transform(x1, y1)
    st = step_min / 60
    lons = np.arange(np.ceil(lon0 / st) * st, lon1, st)
    lats = np.arange(np.ceil(lat0 / st) * st, lat1, st)
    xt = [TO_UTM.transform(lo, lat0)[0] for lo in lons]
    yt = [TO_UTM.transform(lon0, la)[1] for la in lats]
    # drop ticks within 6 % of a corner, where their labels would collide with the frame or a colour bar
    kx = [(x0 + 0.06 * (x1 - x0)) < v < (x1 - 0.06 * (x1 - x0)) for v in xt]
    ky = [(y0 + 0.06 * (y1 - y0)) < v < (y1 - 0.06 * (y1 - y0)) for v in yt]
    lons, xt = lons[kx], np.array(xt)[kx]
    lats, yt = lats[ky], np.array(yt)[ky]
    ax.set_xticks(xt)
    ax.set_xticklabels([dms(v, "x", seconds) for v in lons])
    ax.set_yticks(yt)
    ax.set_yticklabels([dms(v, "y", seconds) for v in lats], rotation=90, va="center")
    frame_style(ax)
    scale_bar(ax, bounds, sb_m, 1 / 1000, "km", x_frac=scale_x)
    if rose:
        compass(ax, bounds)


def geo_frame(ax, bounds, step=0.4, sb_km=40):
    """Map in longitude / latitude with degree-minute labels on the frame, scale bar (km at the mean latitude), rose."""
    x0, y0, x1, y1 = bounds
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect(1 / np.cos(np.radians((y0 + y1) / 2)))
    xt = np.arange(np.ceil(x0 / step) * step, x1, step)
    yt = np.arange(np.ceil(y0 / step) * step, y1, step)
    ax.set_xticks(xt)
    ax.set_xticklabels([dms(t, "x") for t in xt])
    ax.set_yticks(yt)
    ax.set_yticklabels([dms(t, "y") for t in yt], rotation=90, va="center")
    frame_style(ax)
    sb_deg = sb_km / (111.32 * np.cos(np.radians((y0 + y1) / 2)))
    scale_bar(ax, bounds, sb_deg, sb_km / sb_deg, "km", x_frac=0.06)
    compass(ax, bounds)


def main() -> None:
    cfg = load_config()
    rc = cfg["hec_ras"]
    out = REPO_ROOT / rc["out_dir"]
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for old in OLD_FIGURES:
        (FIGURES_DIR / old).unlink(missing_ok=True)
    choice = json.loads((out / "calibration_choice.json").read_text())
    build = json.loads((out / "build_summary.json").read_text())
    stage = pd.read_csv(out / "stage_scores.csv")
    cal2 = pd.read_csv(out / "calibration_scores.csv")
    cal1 = pd.read_csv(out / "calibration_scores_no_advance.csv")
    s1 = pd.read_csv(out / "s1_comparison.csv")
    ser = pd.read_csv(out / "stage_series.csv", parse_dates=["time_local"]).set_index("time_local")
    camels = pd.read_csv(PROCESSED_DIR / "hms" / "camels_pe_PE_47E0522C_daily_flow.csv", parse_dates=["date"])
    camels = camels.set_index("date")["flow_obs_m3s"].loc["2023-03-01":"2023-03-31"]
    stations = pd.read_csv(PROCESSED_DIR / "senamhi_stations.csv")
    gauge_id = cfg["senamhi"]["gauge_station_id"]
    st = stations.set_index("station_id").loc[gauge_id]
    to_utm = Transformer.from_crs(4326, cfg["crs"], always_xy=True)
    to_ll = Transformer.from_crs(cfg["crs"], 4326, always_xy=True)
    gx, gy = to_utm.transform(st["longitude"], st["latitude"])
    tx, ty = to_utm.transform(*TOWN)
    ev_c, ev_v = rc["events"]["calibration"], rc["events"]["validation"]
    m = choice["multiplier"]
    s1_times = [pd.Timestamp(f"{d} {rc['sentinel1']['time_local']}") for d in ("2023-03-10", "2023-03-22")]

    # ------------------------------------------------------------------ common map data
    with rasterio.open(REPO_ROOT / rc["dem"]) as r:
        dem, tr30 = r.read(1), r.transform
    hs = hillshade(dem.astype(float), abs(tr30.a))
    ext30 = [tr30.c, tr30.c + tr30.a * dem.shape[1], tr30.f + tr30.e * dem.shape[0], tr30.f]
    perim = gpd.read_file(out / "perimeter.gpkg").geometry.iloc[0]
    pb = perim.bounds
    bounds = (pb[0] - 400, pb[1] - 500, min(pb[2] + 400, ext30[1]), pb[3] + 500)

    def hill(ax):
        ax.imshow(hs, extent=ext30, cmap="gray", vmin=-0.6, vmax=1.15, interpolation="bilinear", zorder=0)

    def gauge_marker(ax, label=True, fill="white"):
        ax.plot(gx, gy, marker="^", ms=7, color=fill, mec=INK, mew=1.0, ls="none", zorder=7)
        if label:
            ax.annotate("Tambo Grande gauge", (gx, gy), xytext=(-8, -11), textcoords="offset points", fontsize=6.8,
                        ha="right", va="top", color=INK, zorder=7, path_effects=HALO)

    def town_marker(ax, label=True):
        ax.plot(tx, ty, marker="s", ms=5.5, color="white", mec=INK, mew=1.0, ls="none", zorder=7)
        if label:
            ax.annotate("Tambogrande", (tx, ty), xytext=(6, 3), textcoords="offset points", fontsize=7.5,
                        fontweight="bold", color=INK, zorder=7, path_effects=HALO)

    def background(ax):
        hill(ax)
        ax.plot(*perim.exterior.xy, color=INK, lw=0.7, zorder=4)
        gauge_marker(ax)
        town_marker(ax)
        # river name and flow direction (the Piura River flows west-northwest here), north of the wet area
        ax.annotate("", xy=(578700, 9451050), xytext=(580800, 9450500), zorder=7,
                    arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.25", color=INK, lw=1.1))
        ax.text(579750, 9451050, "Piura River (flow)", rotation=14, ha="center", va="bottom", fontsize=7.2,
                style="italic", color=INK, zorder=7, path_effects=HALO)

    # ------------------------------------------------------------------ figure 1: study area
    basin = gpd.read_file(PROCESSED_DIR / "watershed.gpkg", layer="basin").to_crs(4326)
    basin_utm = basin.to_crs(cfg["crs"]).geometry.union_all()
    subb = gpd.read_file(REPO_ROOT / "hec" / "hms" / "tambogrande_seasons" / "maps" / "subbasins.shp").to_crs(4326)
    with rasterio.open(REPO_ROOT / "data" / "raw" / "merit_upa.tif") as r:
        upa, trm = r.read(1), r.transform
        inside = features.geometry_mask(basin.geometry, upa.shape, trm, invert=True)
    rr, cc = np.nonzero((upa >= 100) & inside)
    rx, ry = rasterio.transform.xy(trm, rr, cc)
    near = stations.copy()
    sx, sy = to_utm.transform(near["longitude"].values, near["latitude"].values)
    from shapely.geometry import Point
    buf = basin_utm.buffer(20000)
    near = near[[buf.contains(Point(a, b)) for a, b in zip(sx, sy)]]
    is_gauge = near["station_id"] == gauge_id
    eha = near[(near["category"] == "EHA") & ~is_gauge]
    other = near[near["category"] != "EHA"]
    bx0, by0, bx1, by1 = basin.total_bounds
    geo_bounds = (bx0 - 0.15, by0 - 0.15, bx1 + 0.15, by1 + 0.15)
    mx = np.array([to_ll.transform(*p) for p in [(bounds[0], bounds[1]), (bounds[2], bounds[3])]])

    fig = plt.figure(figsize=(W_FULL, 3.05))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.25], wspace=0.5, bottom=0.25, top=0.95)
    a1, a2 = (fig.add_subplot(g) for g in gs)
    a1.scatter(rx, ry, s=0.5, marker="s", color=BLUE, lw=0, zorder=2, rasterized=True)
    subb.boundary.plot(ax=a1, color=MUTED, lw=0.4, zorder=1)
    basin.boundary.plot(ax=a1, color=INK, lw=1.0, zorder=3)
    a1.scatter(other["longitude"], other["latitude"], s=14, marker="o", color="white", edgecolor=INK2, lw=0.7, zorder=5)
    a1.scatter(eha["longitude"], eha["latitude"], s=22, marker="^", color="white", edgecolor=INK, lw=0.8, zorder=5)
    a1.scatter([st["longitude"]], [st["latitude"]], s=40, marker="^", color=INK, edgecolor="white", lw=0.6, zorder=6)
    a1.add_patch(Rectangle(tuple(mx[0]), mx[1, 0] - mx[0, 0], mx[1, 1] - mx[0, 1], fc="none", ec=ORANGE, lw=1.4,
                           zorder=6))
    geo_frame(a1, geo_bounds)
    h1 = [Line2D([], [], color=INK, lw=1.0, label="Basin boundary"),
          Line2D([], [], color=MUTED, lw=0.6, label="HEC-HMS subbasins"),
          Line2D([], [], color=BLUE, lw=0.8, label="Main rivers"),
          Line2D([], [], ls="none", marker="^", mfc="white", mec=INK, ms=5, label="River gauge"),
          Line2D([], [], ls="none", marker="o", mfc="white", mec=INK2, ms=4, label="Weather station"),
          Line2D([], [], ls="none", marker="^", mfc=INK, mec="white", ms=7, label="Tambo Grande gauge"),
          Patch(fc="none", ec=ORANGE, lw=1.4, label="HEC-RAS map area")]
    map_title(a1, "a")

    dem_m = np.ma.masked_invalid(dem)
    terr = LinearSegmentedColormap.from_list("terr", plt.cm.terrain(np.linspace(0.22, 0.95, 256)))
    hill(a2)
    im = a2.imshow(dem_m, extent=ext30, cmap=terr, vmin=float(dem_m.min()), vmax=float(dem_m.max()), alpha=0.6,
                   interpolation="bilinear", zorder=1)
    a2.plot(*perim.exterior.xy, color=INK, lw=0.8, zorder=4)
    for (name, line), col in zip(build["bc_lines"].items(), (BLUE, ORANGE)):
        a2.plot(*zip(*line), color=col, lw=2.4, solid_capstyle="butt", zorder=6)
    gauge_marker(a2, label=False, fill=INK)
    town_marker(a2, label=False)
    map_frame(a2, bounds, step_min=3, scale_x=0.06, sb_m=4000)
    cb = fig.colorbar(im, ax=a2, fraction=0.045, pad=0.03, shrink=0.85)
    cb.set_label("Elevation (m a.s.l.)")
    cb.outline.set_linewidth(0.5)
    h2 = [Line2D([], [], color=INK, lw=0.8, label="HEC-RAS 2D flow area"),
          Line2D([], [], color=BLUE, lw=2.4, label="Inflow boundary"),
          Line2D([], [], color=ORANGE, lw=2.4, label="Outflow boundary"),
          Line2D([], [], ls="none", marker="s", mfc="white", mec=INK, ms=5, label="Tambogrande")]
    fig.legend(handles=h1 + h2, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=6.8, frameon=False,
               columnspacing=1.2, handlelength=1.6)
    map_title(a2, "b")
    fig.savefig(FIGURES_DIR / "ras_fig1_study_area.png")
    plt.close(fig)

    # ------------------------------------------------------------------ figure 2: workflow
    fig, ax = plt.subplots(figsize=(W_FULL, 3.7))
    ax.set_xlim(-0.03, W_FULL + 0.03)
    ax.set_ylim(0, 3.7)
    ax.axis("off")
    cw, gap = 1.45, (W_FULL - 4 * 1.45) / 3
    cols = [
        ("Data", [["SENAMHI hourly", "level and rain"], ["CAMELS-PE", "daily flow"],
                  ["FABDEM, ESA", "WorldCover,", "MERIT Hydro"], ["Sentinel-1 GRD"]]),
        ("Pre-processing", [["Rating curve:", "level to flow"],
                            ["Floodplain perimeter,", "terrain, Manning's n", "layer, 50 m mesh"]]),
        ("HEC-RAS 2D", [["Pass 1: observed", "inflow, routing time"],
                        ["Pass 2: inflow", "advanced by routing", "time, 5 Manning's n", "multipliers"],
                        ["Validation run and", "steady 22 March run"]]),
        ("Evaluation", [["Stage at the gauge:", "RMSE, NSE, bias"],
                        ["Sentinel-1 agreement:", "hit rate, false", "alarm ratio, CSI"], ["Maximum depth map"]]),
    ]
    top, bgap, line_h, pad = 3.75, 0.16, 0.135, 0.17
    col_mid = []
    for ci, (head, boxes) in enumerate(cols):
        x = ci * (cw + gap)
        accent = BLUE if head == "HEC-RAS 2D" else INK
        ax.text(x + cw / 2, 3.52, head, ha="center", va="center", fontsize=9, fontweight="bold", color=accent)
        hs_ = [pad * 2 + line_h * len(b) for b in boxes]
        total = sum(hs_) + bgap * (len(boxes) - 1)
        y = 1.62 + total / 2      # centre the stack under the header
        col_mid.append(y - total / 2)
        for b, hh in zip(boxes, hs_):
            ax.add_patch(FancyBboxPatch((x, y - hh), cw, hh, boxstyle="round,pad=0,rounding_size=0.05",
                                        fc="#f1f0ec", ec=BLUE if accent == BLUE else MUTED,
                                        lw=1.3 if accent == BLUE else 0.7))
            ax.text(x + cw / 2, y - hh / 2, "\n".join(b), ha="center", va="center", fontsize=6.8, color=INK,
                    linespacing=1.3)
            y -= hh + bgap
        if ci < 3:
            ym = col_mid[-1]
            ax.add_patch(FancyArrowPatch((x + cw + 0.04, ym), (x + cw + gap - 0.04, ym), arrowstyle="-|>",
                                         mutation_scale=11, color=INK2, lw=1.2))
    fig.savefig(FIGURES_DIR / "ras_fig2_workflow.png")
    fig.savefig(REPO_ROOT / "workflow.png")
    plt.close(fig)

    # ------------------------------------------------------------------ figure 3: model set-up
    tab = pd.read_csv(out / "manning_table.csv")
    tab = tab[np.isclose(tab["multiplier"], m)].drop_duplicates("class").set_index("class")["mannings_n"]
    classes = {int(k): v[0] for k, v in rc["manning_base"].items()}
    with rasterio.open(REPO_ROOT / rc["landcover"]) as r:
        wc, trw = r.read(1), r.transform
    extw = [trw.c, trw.c + trw.a * wc.shape[1], trw.f + trw.e * wc.shape[0], trw.f]
    in_perim = features.geometry_mask([perim], wc.shape, trw, invert=True)
    codes = sorted(classes)
    idx = np.full(wc.shape, np.nan)
    for i, c in enumerate(codes):
        idx[(wc == c) & in_perim] = i
    lc_cmap = ListedColormap([LC_COLORS[classes[c]] for c in codes])
    fig, b1 = plt.subplots(figsize=(W_FULL, 4.6))
    hill(b1)
    b1.imshow(np.ma.masked_invalid(idx), extent=extw, cmap=lc_cmap, vmin=-0.5, vmax=len(codes) - 0.5,
              interpolation="nearest", alpha=0.85, zorder=2)
    b1.plot(*perim.exterior.xy, color=INK, lw=0.7, zorder=4)
    map_frame(b1, bounds, step_min=3, scale_x=0.40, sb_m=4000)
    handles = [Patch(fc=LC_COLORS[classes[c]], label=f"{classes[c]} ({tab[classes[c]]:.3f})") for c in codes]
    b1.legend(handles=handles, title="Land cover class (Manning's n)", loc="upper center", bbox_to_anchor=(0.5, -0.06),
              ncol=4, fontsize=6.8, title_fontsize=7, frameon=False, columnspacing=1.2, handlelength=1.4)
    fig.savefig(FIGURES_DIR / "ras_fig4_manning.png")
    plt.close(fig)

    # ------------------------------------------------------------------ figure 3: mesh around the gauge
    half = 1000
    zb = (gx - half, gy - half, gx + half, gy + half)
    with h5py.File(REPO_ROOT / "hec" / "ras" / "tambogrande" / "cal_n160_adv.p01.hdf", "r") as h:
        g = h["Geometry/2D Flow Areas/Piura"]
        fp, fi = g["FacePoints Coordinate"][:], g["Faces FacePoint Indexes"][:]
    seg = fp[fi]                                                    # (faces, 2 points, xy)
    keep = ((seg[..., 0] > zb[0] - 100) & (seg[..., 0] < zb[2] + 100) & (seg[..., 1] > zb[1] - 100) &
            (seg[..., 1] < zb[3] + 100)).any(axis=1)
    fig, b2 = plt.subplots(figsize=(4.4, 4.6))
    hill(b2)
    r0, r1 = int((tr30.f - zb[3]) / abs(tr30.e)), int((tr30.f - zb[1]) / abs(tr30.e)) + 1
    c0, c1 = int((zb[0] - tr30.c) / tr30.a), int((zb[2] - tr30.c) / tr30.a) + 1
    zloc = dem_m[r0:r1, c0:c1]
    b2.imshow(dem_m, extent=ext30, cmap=terr, vmin=float(zloc.min()), vmax=float(zloc.max()), alpha=0.6,
              interpolation="bilinear", zorder=1)
    b2.add_collection(LineCollection(seg[keep], colors=INK, linewidths=0.3, alpha=0.8, zorder=3))
    gauge_marker(b2, label=False)
    sc = cal2.loc[cal2["plan"] == choice["plan"]].iloc[0]                # cell where the stage is scored (script 22)
    b2.plot(sc["gauge_cell_x"], sc["gauge_cell_y"], marker="x", ms=7, mew=1.6, color=ORANGE, ls="none", zorder=6)
    map_frame(b2, zb, step_min=0.5, seconds=True, scale_x=0.06, sb_m=1000)
    cb = fig.colorbar(b2.images[-1], ax=b2, fraction=0.05, pad=0.03, shrink=0.85)
    cb.set_label("Elevation (m a.s.l.)")
    cb.outline.set_linewidth(0.5)
    b2.legend(handles=[Line2D([], [], color=INK, lw=0.6, label="Mesh cell faces"),
                       Line2D([], [], ls="none", marker="^", mfc="white", mec=INK, ms=6,
                              label="Gauge (SENAMHI coordinates)"),
                       Line2D([], [], ls="none", marker="x", mew=1.6, color=ORANGE, ms=6,
                              label="Cell where stage is scored")],
              loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=1, fontsize=6.8, frameon=False)
    fig.savefig(FIGURES_DIR / "ras_fig3_mesh.png")
    plt.close(fig)

    # ------------------------------------------------------------------ figure 5: stage at the gauge
    t0, t1 = pd.Timestamp("2023-03-07"), pd.Timestamp("2023-03-28 18:00")
    q_all = ser["observed_flow_m3s"].reindex(pd.date_range(t0, t1, freq="h"))
    na = q_all.isna()
    runs = q_all[na].groupby((~na).cumsum()[na])
    gap_ = max(((g.index[0], g.index[-1]) for _, g in runs), key=lambda r: r[1] - r[0])
    fig, (c1, c2) = plt.subplots(2, 1, figsize=(W_FULL, 5.3), sharex=True, gridspec_kw={"height_ratios": [1, 1.35]})
    for ax in (c1, c2):
        for lo, hi in ((ev_c["score"][0], ev_c["score"][1]), (ev_v["score"][0], ev_v["score"][1])):
            ax.axvspan(pd.Timestamp(lo), pd.Timestamp(hi), color="#f1f0ec", zorder=0, lw=0)
        ax.axvspan(gap_[0], gap_[1], facecolor="none", edgecolor="#cfcdc7", hatch="////", lw=0, zorder=0)
        for t in s1_times:
            ax.axvline(t, color=INK2, ls="--", lw=0.8, zorder=1)
        ax.grid(axis="y", color=GRID, lw=0.5)
    for t in s1_times:
        c1.text(t - pd.Timedelta(hours=6), 0.04, "Sentinel-1", transform=c1.get_xaxis_transform(), rotation=90,
                va="bottom", ha="center", fontsize=6.5, color=INK2)
    c1.text(gap_[0] + (gap_[1] - gap_[0]) / 2, 0.84, f"no hourly\nrecord\n({len(pd.date_range(*gap_, freq='h'))} h)",
            transform=c1.get_xaxis_transform(), ha="center", va="center", fontsize=6.5, color=INK2,
            bbox=dict(fc="white", ec="none", pad=1))
    for (lo, hi), lab in (((ev_c["score"][0], ev_c["score"][1]), "Calibration"),
                          ((ev_v["score"][0], ev_v["score"][1]), "Validation")):
        mid = pd.Timestamp(lo) + (pd.Timestamp(hi) - pd.Timestamp(lo)) / 2
        c1.text(mid, 1.02, lab, transform=c1.get_xaxis_transform(), ha="center", va="bottom", fontsize=7, color=INK2)
    q = ser["observed_flow_m3s"].loc[t0:t1]
    c1.plot(q.index, q.values, color=INK, lw=1.0, label="Hourly flow (rating curve)")
    c1.hlines(camels.values, camels.index, camels.index + pd.Timedelta(days=1), color=MUTED, lw=1.1,
              label="CAMELS-PE daily mean")
    c1.set_ylabel("Discharge (m$^3$/s)")
    c1.set_ylim(0, 1450)
    c1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.09), ncol=2, frameon=False)
    panel(c1, "a")
    lv = ser.loc[t0:t1]
    wc_, wv_ = lv.loc[slice(*ev_c["score"])], lv.loc[slice(*ev_v["score"])]
    c2.plot(lv.index, lv["observed_level_m"], color=INK, lw=1.1, label="Observed")
    c2.plot(wc_.index, wc_["simulated_level_calibration_m"], color=BLUE, lw=1.4,
            label="Simulated (HEC-RAS 2D)")
    c2.plot(wv_.index, wv_["simulated_level_validation_m"], color=BLUE, lw=1.4)
    c2.set_ylabel("Stage (m)")
    c2.set_ylim(3.0, 8.6)
    c2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    panel(c2, "b")
    c2.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    c2.xaxis.set_minor_locator(mdates.DayLocator())
    c2.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    c2.set_xlim(t0, t1)
    c2.set_xlabel("Date (2023)")
    fig.align_ylabels()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "ras_fig5_stage.png")
    plt.close(fig)

    # ------------------------------------------------------------------ figure 5: calibration and scatter
    fig, (d1, d2) = plt.subplots(1, 2, figsize=(W_FULL, 3.1), gridspec_kw={"width_ratios": [1.15, 1]})
    d1.plot(cal1["multiplier"], cal1["rmse_m"], color=ORANGE, marker="o", ms=4.5, lw=1.4,
            label="Pass 1: inflow as observed")
    d1.plot(cal2["multiplier"], cal2["rmse_m"], color=BLUE, marker="o", ms=4.5, lw=1.4,
            label="Pass 2: inflow advanced")
    d1.plot([m], [choice["rmse_m"]], marker="o", ms=9, mfc="none", mec=INK, mew=1.0, ls="none", label="Selected")
    for _, r in cal2.iterrows():
        d1.annotate(f"{int(r['inflow_advance_h'])} h", (r["multiplier"], r["rmse_m"]), textcoords="offset points",
                    xytext=(0, -14), ha="center", fontsize=6.5, color=INK2)
    d1.set_xlabel("Manning's n multiplier")
    d1.set_ylabel("RMSE (m)")
    d1.set_xticks(cal2["multiplier"])
    d1.set_ylim(0.25, 0.86)
    d1.grid(color=GRID, lw=0.5)
    d1.legend(loc="upper left", fontsize=7)
    panel(d1, "a", x=-0.12)
    w_c, w_v = slice(*ev_c["score"]), slice(*ev_v["score"])
    pc = ser.loc[w_c, ["observed_level_m", "simulated_level_calibration_m"]].dropna()
    pv = ser.loc[w_v, ["observed_level_m", "simulated_level_validation_m"]].dropna()
    d2.plot([3, 8.2], [3, 8.2], color=MUTED, ls="--", lw=0.8, label="1:1")
    d2.scatter(pc.iloc[:, 0], pc.iloc[:, 1], s=9, color=BLUE, edgecolor="white", lw=0.3,
               label=f"Calibration (n = {len(pc)})")
    d2.scatter(pv.iloc[:, 0], pv.iloc[:, 1], s=9, color=ORANGE, edgecolor="white", lw=0.3,
               label=f"Validation (n = {len(pv)})")
    d2.set_xlim(3.4, 8.1)
    d2.set_ylim(3.4, 8.1)
    d2.set_aspect("equal")
    d2.set_xlabel("Observed stage (m)")
    d2.set_ylabel("Simulated stage (m)")
    d2.grid(color=GRID, lw=0.5)
    d2.legend(loc="upper left")
    panel(d2, "b", x=-0.16)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "ras_fig6_calibration.png")
    plt.close(fig)

    # ------------------------------------------------------------------ figure 6: Sentinel-1 agreement
    cls_colors = ["#ffffff00", "#ffffff", "#ffffff00", BLUE, ORANGE, AQUA]     # 0..5, see script 23
    cmap = ListedColormap(cls_colors)
    fig, axs = plt.subplots(2, 1, figsize=(W_FULL, 8.0))
    thr = rc["sentinel1"]["depth_wet_m"]
    for ax, day, letter in zip(axs, ("2023-03-10", "2023-03-22"), "ab"):
        with rasterio.open(out / f"s1_agreement_{day}.tif") as r:
            cls, tr10 = r.read(1), r.transform
        ext10 = [tr10.c, tr10.c + tr10.a * cls.shape[1], tr10.f + tr10.e * cls.shape[0], tr10.f]
        background(ax)
        ax.imshow(np.ma.masked_where(cls != 1, cls), extent=ext10, cmap=cmap, vmin=-0.5, vmax=5.5,
                  interpolation="nearest", zorder=2, alpha=0.6)
        ax.imshow(np.ma.masked_where(cls < 3, cls), extent=ext10, cmap=cmap, vmin=-0.5, vmax=5.5,
                  interpolation="nearest", zorder=3)
        a_km2 = {k: (cls == k).sum() * abs(tr10.a * tr10.e) / 1e6 for k in (3, 4, 5)}
        handles = [Patch(fc=BLUE, label=f"Wet in both ({a_km2[3]:.1f} km$^2$)"),
                   Patch(fc=ORANGE, label=f"Sentinel-1 only ({a_km2[4]:.1f} km$^2$)"),
                   Patch(fc=AQUA, label=f"Model only ({a_km2[5]:.1f} km$^2$)"),
                   Patch(fc="#f4f4f2", ec=MUTED, lw=0.5, label="Not compared"),
                   Line2D([], [], color=INK, lw=0.8, label="2D flow area")]
        ax.legend(handles=handles, loc="lower left", fontsize=7)
        map_frame(ax, bounds, scale_x=0.62)
        ts = pd.Timestamp(f"{day} {rc['sentinel1']['time_local']}")
        map_title(ax, letter, f"{ts.day} {ts:%B %Y}, {ts:%H:%M}")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "ras_fig7_sentinel1.png")
    plt.close(fig)

    # ------------------------------------------------------------------ figure 7: agreement by land-cover class
    fa = pd.read_csv(out / "s1_false_alarms_by_class.csv")
    fig, axs = plt.subplots(2, 1, figsize=(W_FULL, 6.0), sharex=True)
    bar_h = 0.26
    order = fa[fa["date"] == "2023-03-10"].sort_values("false_alarms_km2")["worldcover_class"].tolist()
    for ax, day, letter in zip(axs, ("2023-03-10", "2023-03-22"), "ab"):
        d = fa[fa["date"] == day].copy()
        d["s1_only"] = (d["s1_water_km2"] - d["hits_km2"]).clip(lower=0)
        # same class order in both panels: largest model-only area of 10 March on top
        d = d.set_index("worldcover_class").loc[order].reset_index()
        y = np.arange(len(d))
        ax.barh(y + bar_h, d["hits_km2"], bar_h, color=BLUE, label="Wet in both")
        ax.barh(y, d["s1_only"], bar_h, color=ORANGE, label="Sentinel-1 only")
        ax.barh(y - bar_h, d["false_alarms_km2"], bar_h, color=AQUA, label="Model only")
        ax.set_yticks(y)
        ax.set_yticklabels(d["worldcover_class"])
        ax.set_ylim(-0.6, len(d) - 0.4)
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ts = pd.Timestamp(day)
        map_title(ax, letter, f"{ts.day} {ts:%B %Y}")
    axs[1].set_xlabel("Area (km$^2$)")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "ras_fig8_false_alarms.png")
    plt.close(fig)

    # ------------------------------------------------------------------ figure 8: maximum depth
    with rasterio.open(out / "max_depth_mar2023.tif") as r:
        dmax = r.read(1, masked=True).filled(np.nan)
    dd = np.where(dmax > thr, dmax, np.nan)
    fig, ax = plt.subplots(figsize=(W_FULL, 5.2))
    background(ax)
    ramp = LinearSegmentedColormap.from_list("depth", DEPTH_RAMP)
    im = ax.imshow(dd, extent=ext30, cmap=ramp, vmin=0, vmax=6, interpolation="nearest", zorder=2)
    map_frame(ax, bounds, scale_x=0.40)
    cb = fig.colorbar(im, ax=ax, shrink=0.62, pad=0.02, extend="max")
    cb.set_label("Maximum depth (m)")
    cb.outline.set_linewidth(0.5)
    ins = inset_axes(ax, width="26%", height="36%", loc="lower left", borderpad=1.2)
    basin_u = basin.to_crs(cfg["crs"])
    basin_u.boundary.plot(ax=ins, color=INK2, lw=0.6)
    ins.add_patch(Rectangle((bounds[0], bounds[1]), bounds[2] - bounds[0], bounds[3] - bounds[1], fc="none",
                            ec=ORANGE, lw=1.2))
    ins.plot(gx, gy, marker="^", ms=4, color=INK, ls="none")
    ins.set_xticks([])
    ins.set_xlabel("")
    ins.set_ylabel("")
    ins.set_yticks([])
    ins.set_aspect("equal")
    ins.set_facecolor("white")
    for s in ins.spines.values():
        s.set_visible(True)
        s.set_edgecolor(MUTED)
    ins.set_title("Piura basin above the gauge", fontsize=6.5, pad=2.5, color=INK)
    ins.annotate("map area", xy=(bounds[2], (bounds[1] + bounds[3]) / 2), xytext=(8, 0), textcoords="offset points",
                 fontsize=6, color=INK, va="center", path_effects=HALO)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "ras_fig9_max_depth.png")
    plt.close(fig)
    print("figures written:", ", ".join(sorted(p.name for p in FIGURES_DIR.glob("ras_fig*.png"))), "+ workflow.png")


if __name__ == "__main__":
    main()
