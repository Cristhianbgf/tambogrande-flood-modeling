"""Write the HEC-HMS 4.14 event project (plain-text files) from the CSV tables of scripts 11 and 12.

The file layouts follow the sample projects shipped with HEC-HMS 4.14 (samples.zip: tifton, tenk, castro)
and were checked by opening the written project in HEC-HMS 4.14 and computing it. Keys that the samples do
not show were taken from what HMS itself accepts (see docs/hms_model.md, section on the project files):
``Percolation Rate`` is the file key of the Deficit and Constant "Constant Rate"; ``Monthly Evaporation`` is
the file name of the "Monthly Average" ET method; ``Specified Average`` is the file name of the "Specified
Hyetograph" precipitation method.

Calibration parameters are global multipliers applied to every subbasin (``apply_multipliers``), because
there is one gauge. Everything here is plain functions on DataFrames so that it can be tested without HMS.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import pandas as pd
from pyproj import CRS, Transformer

PROJECT_NAME = "tambogrande_2023"
MET_NAME = "Thiessen_obs"
CONTROL_NAME = "Event_March2023"
GAGE_Q = "Q_Tambo_Grande"
OUTLET_JUNCTION = "J_Tambo_Grande"
NACARA_JUNCTION = "J_Nacara"

# Revision 1 (global multipliers, kept for the comparison run Global_v1). Multipliers (x the starting value, applied to every subbasin or reach) except
# ``init_deficit_frac`` which is the initial deficit as a fraction of the maximum deficit (absolute value).
BOUNDS_V1: dict[str, tuple[float, float]] = {
    "constant_rate": (0.25, 4.0),
    "max_deficit": (0.5, 2.0),
    "init_deficit_frac": (0.0, 1.0),
    "clark_tc": (0.5, 2.0),
    "clark_r": (0.5, 3.0),
    "reach_lag": (0.7, 1.5),
}
START_V1: dict[str, float] = {"constant_rate": 1.0, "max_deficit": 1.0, "init_deficit_frac": 0.5, "clark_tc": 1.0,
                           "clark_r": 1.0, "reach_lag": 1.0}
# Clark Tc never goes below this value (hours) for these subbasins (see subbasin_parameters.csv, notes).
TC_FLOOR_H: dict[str, float] = {"SB_Tambo_Grande": 7.0}

# Run name -> (basin model, initial baseflow factor, uses calibrated multipliers)
RUNS: dict[str, tuple[str, float, bool]] = {
    "Initial": ("Piura_Initial", 1.0, False),
    "Global_v1": ("Piura_Global_v1", 1.0, False),
    "Calibrated": ("Piura_Calibrated", 1.0, True),
    "Calibrated_q05": ("Piura_Calibrated_q05", 0.5, True),
    "Calibrated_q15": ("Piura_Calibrated_q15", 1.5, True),
}

_ET_MONTHS = 12


# ------------------------------------------------------------------------------------ multipliers
def validate_multipliers_v1(m: dict[str, float], bounds: dict[str, tuple[float, float]] = BOUNDS_V1) -> dict[str, float]:
    """Return a complete multiplier dict; raise ValueError for unknown keys or values outside the bounds."""
    unknown = set(m) - set(bounds)
    if unknown:
        raise ValueError(f"Unknown calibration parameters: {sorted(unknown)}")
    out = dict(START_V1)
    out.update({k: float(v) for k, v in m.items()})
    for k, v in out.items():
        lo, hi = bounds[k]
        if not (math.isfinite(v) and lo <= v <= hi):
            raise ValueError(f"{k}={v} outside the bounds [{lo}, {hi}]")
    return out


def clip_multipliers_v1(m: dict[str, float], bounds: dict[str, tuple[float, float]] = BOUNDS_V1) -> dict[str, float]:
    """Clip every value to its bounds (used by the optimiser, which may step outside)."""
    out = dict(START_V1)
    out.update(m)
    return {k: min(max(float(v), bounds[k][0]), bounds[k][1]) for k, v in out.items()}


def subbasin_table(sub_params: pd.DataFrame, loss: pd.DataFrame) -> pd.DataFrame:
    """Join subbasin_parameters.csv (geometry, nodes) with loss_baseflow_parameters.csv (starting values)."""
    keep = [c for c in sub_params.columns if c not in loss.columns or c == "subbasin"]
    df = sub_params[keep].merge(loss, on="subbasin", how="inner", validate="one_to_one")
    if len(df) != len(sub_params):
        raise ValueError("subbasin_parameters.csv and loss_baseflow_parameters.csv do not list the same subbasins")
    return df.reset_index(drop=True)


def apply_multipliers_v1(sub: pd.DataFrame, reach: pd.DataFrame, m: dict[str, float], baseflow_factor: float = 1.0,
                      tc_floor_h: dict[str, float] = TC_FLOOR_H,
                      bounds: dict[str, tuple[float, float]] = BOUNDS_V1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Revision 1: starting-value tables -> tables with the six global multipliers applied (comparison model).

    Constant rate and maximum deficit are multiplied; the initial deficit is ``init_deficit_frac`` x the new
    maximum deficit; Clark Tc and R are multiplied (R from its own starting value, not from the new Tc) and Tc
    is held at or above its floor; reach lag is multiplied; the initial baseflow is scaled by
    ``baseflow_factor`` (not a calibration parameter). Recession constant and ratio to peak are untouched.
    """
    m = validate_multipliers_v1(m, bounds)
    s, r = sub.copy(), reach.copy()
    s["constant_rate_mm_h"] = sub["constant_rate_mm_h"] * m["constant_rate"]
    s["max_deficit_mm"] = sub["max_deficit_mm"] * m["max_deficit"]
    s["initial_deficit_mm"] = s["max_deficit_mm"] * m["init_deficit_frac"]
    tc = sub["clark_tc_h"] * m["clark_tc"]
    floor = sub["subbasin"].map(tc_floor_h).fillna(0.0)
    s["clark_tc_h"] = tc.where(tc >= floor, floor)
    s["clark_r_h"] = sub["clark_r_h"] * m["clark_r"]
    s["baseflow_initial_q_m3s"] = sub["baseflow_initial_q_m3s"] * baseflow_factor
    r["lag_min"] = reach["lag_min"] * m["reach_lag"]
    return s, r


def starting_fraction(sub: pd.DataFrame) -> float:
    """Initial deficit / maximum deficit of the starting tables (must be one value for all subbasins)."""
    f = (sub["initial_deficit_mm"] / sub["max_deficit_mm"]).round(6).unique()
    if len(f) != 1:
        raise ValueError(f"Starting initial deficit fractions differ between subbasins: {f}")
    return float(f[0])


# ------------------------------------------------------------------------------------ text helpers
def _num(v: float) -> str:
    s = f"{float(v):.6f}".rstrip("0")
    return s + "0" if s.endswith(".") else s


def _block(head: str, name: str, lines: list[str]) -> str:
    body = "".join(f"     {ln}\n" if ln else "\n" for ln in lines)
    title = f"{head}: {name}" if name else f"{head}:"
    return f"{title}\n{body}End:\n\n"


def junction_name(node: str) -> str:
    return f"J_{node}"


def node_coordinates(node_snapping: pd.DataFrame, crs: str) -> dict[str, tuple[float, float]]:
    """UTM coordinates of the kept gauge nodes, from their snapped lon/lat."""
    tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    out = {}
    for _, r in node_snapping[node_snapping["kept"].astype(bool)].iterrows():
        out[r["label"]] = tr.transform(r["lon_snapped"], r["lat_snapped"])
    return out


# ------------------------------------------------------------------------------------ basin model
def baseflow_lines(r, baseflow: str) -> list[str]:
    """Baseflow block of one subbasin: Recession (revision 1 and grouped revision 1) or Linear Reservoir (revision 2).

    Linear Reservoir with one layer: the file keys are those of the HMS 4.14 sample project Tifton (samples.zip).
    ``gw_coefficient_h`` is the routing coefficient in hours, ``baseflow_initial_q_m3s`` the initial outflow.
    """
    if baseflow == "linear":
        return ["Baseflow: Linear Reservoir", "Groundwater Layer: 1", "GW-1 Baseflow Fraction: 1.0", "GW-1 Number Reservoirs: 1",
                f"GW-1 Routing Coefficient: {_num(r['gw_coefficient_h'])}",
                f"GW-1 Initial Baseflow: {_num(r['baseflow_initial_q_m3s'])}"]
    if baseflow != "recession":
        raise ValueError(f"Unknown baseflow method {baseflow!r}")
    return ["Baseflow: Recession", f"Recession Factor: {_num(r['recession_constant'])}",
            f"Initial Baseflow: {_num(r['baseflow_initial_q_m3s'])}",
            f"Threshold Flow to Peak Ratio: {_num(r['ratio_to_peak'])}"]


def basin_text(name: str, sub: pd.DataFrame, reach: pd.DataFrame, nodes_xy: dict[str, tuple[float, float]],
               crs: str, description: str, map_layers: list[str], baseflow: str = "recession",
               gage_q: str | None = GAGE_Q) -> str:
    """Text of one .basin file: subbasins, junctions at the gauge nodes, Lag reaches."""
    out = _block("Basin", name, [
        f"Description: {description}", "Version: 4.14", "Filepath Separator: \\", "Unit System: Metric",
        "Missing Flow To Zero: No", "Enable Flow Ratio: No", "Compute Local Flow At Junctions: No",
        "Unregulated Output Required: No", "", "Enable Sediment Routing: No"])
    for _, r in sub.iterrows():
        x, y = r["centroid_x_utm"], r["centroid_y_utm"]
        out += _block("Subbasin", r["subbasin"], [
            f"Canvas X: {x:.1f}", f"Canvas Y: {y:.1f}", "Label X: 16.0", "Label Y: 0.0",
            f"Area: {_num(r['area_km2'])}", f"Downstream: {junction_name(r['node'])}", "",
            "Discretization: None", "",
            "Canopy: Simple", "Allow Simultaneous Precip Et: No", "Plant Uptake Method: Simple",
            f"Initial Canopy Storage Percent: {_num(r['canopy_initial_pct'])}",
            f"Canopy Storage Capacity: {_num(r['canopy_max_storage_mm'])}",
            f"Crop Coefficient: {_num(r['et_coefficient'])}", "End Canopy:", "",
            "Surface: None", "",
            "LossRate: Deficit Constant",
            f"Percent Impervious Area: {_num(r['impervious_pct'])}",
            f"Initial Deficit: {_num(r['initial_deficit_mm'])}",
            f"Maximum Deficit: {_num(r['max_deficit_mm'])}",
            f"Percolation Rate: {_num(r['constant_rate_mm_h'])}", "",
            "Transform: Clark", "Clark Method: Specified",
            f"Time of Concentration: {_num(r['clark_tc_h'])}",
            f"Storage Coefficient: {_num(r['clark_r_h'])}", "Time Area Method: Default", "",
            *baseflow_lines(r, baseflow)])
    # junctions: one per gauge node
    downstream = {}
    for _, rr in reach.iterrows():
        downstream[rr["from_node"]] = rr["reach"]
    for _, rr in reach.iterrows():
        downstream.setdefault(rr["to_node"], None)
    for node, (x, y) in nodes_xy.items():
        lines = [f"Canvas X: {x:.1f}", f"Canvas Y: {y:.1f}", "Label X: 16.0", "Label Y: 0.0", "Computation Point: Yes"]
        if node == "Tambo_Grande" and gage_q:
            lines.append(f"Observed Hydrograph Gage: {gage_q}")
        if downstream.get(node):
            lines.append(f"Downstream: {downstream[node]}")
        out += _block("Junction", junction_name(node), lines)
    for _, rr in reach.iterrows():
        x0, y0 = nodes_xy[rr["from_node"]]
        x1, y1 = nodes_xy[rr["to_node"]]
        out += _block("Reach", rr["reach"], [
            f"Canvas X: {(x0 + x1) / 2:.1f}", f"Canvas Y: {(y0 + y1) / 2:.1f}",
            f"From Canvas X: {x0:.1f}", f"From Canvas Y: {y0:.1f}", "Label X: 16.0", "Label Y: 0.0",
            f"Downstream: {junction_name(rr['to_node'])}", "",
            "Route: Lag", "Initial Variable: Combined Inflow", f"Lag: {_num(rr['lag_min'])}", "Channel Loss: None"])
    layers = ["Element Layer:", "     Name: Icons", "     Layer shown: Yes", "End Layer:"]
    for f in map_layers:
        stem = Path(f).stem
        layers += ["Map Layer:", f"     Filename: maps\\{f}", "     Layer:0", f"     Display name: {stem}",
                   "     Minimum Scale: Undefined", "     Maximum Scale: Undefined", "     Layer shown: Yes", "End Layer:"]
    out += _block("Basin Layer Properties", "", layers)
    wkt = CRS.from_user_input(crs).to_wkt(version="WKT1_GDAL").replace("\n", "")
    out += f"Basin Spatial Properties:\n     Coordinate System: {wkt}\nEnd:\n\n"
    return out.rstrip("\n") + "\n"


# ------------------------------------------------------------------------------------ met, control, gages, runs
def pet_columns(sub: pd.DataFrame) -> dict[int, str]:
    """Month number -> PET column of the table: ``pet_mNN_mm_month`` or the older ``pet_march_mm_month``."""
    cols = {int(c[5:7]): c for c in sub.columns if re.fullmatch(r"pet_m\d\d_mm_month", c)}
    if "pet_march_mm_month" in sub.columns:
        cols.setdefault(3, "pet_march_mm_month")
    if not cols:
        raise ValueError("No PET column (pet_mNN_mm_month) in the subbasin table")
    return cols


def met_text(sub: pd.DataFrame, basin_names: list[str], gages: dict[str, str], description: str,
             met_name: str = MET_NAME) -> str:
    """Meteorologic model: Specified Hyetograph per subbasin + Monthly Average ET (March PET in every month)."""
    out = _block("Meteorology", met_name, [
        f"Description: {description}", "Version: 4.14", "Unit System: Metric", "Set Missing Data to Default: Yes",
        "Precipitation Method: Specified Average", "Air Temperature Method: None",
        "Atmospheric Pressure Method: None", "Dew Point Method: None", "Wind Speed Method: None",
        "Shortwave Radiation Method: None", "Longwave Radiation Method: None", "Snowmelt Method: None",
        "Evapotranspiration Method: Monthly Evaporation"] + [f"Use Basin Model: {b}" for b in basin_names])
    out += _block("Precip Method Parameters", "Specified Average", ["Allow Depth Override: No"])
    out += _block("Evapotranspiration Method Parameters", "Monthly Evaporation", [])
    months = pet_columns(sub)
    for _, r in sub.iterrows():
        mean_pet = sum(float(r[c]) for c in months.values()) / len(months)
        lines = [f"Gage: {gages[r['subbasin']]}", "", "Begin Et: Monthly Evaporation"]
        lines += [f"Pan Evaporation: {_num(r[months[mo]] if mo in months else mean_pet)}" for mo in range(1, 13)]
        lines += [f"Evapotranspiration Coefficient: {_num(r['et_coefficient'])}"] * _ET_MONTHS
        lines += ["End Et:"]
        out += _block("Subbasin", r["subbasin"], lines)
    return out.rstrip("\n") + "\n"


def control_text(start: pd.Timestamp, end: pd.Timestamp, step_min: int, name: str = CONTROL_NAME) -> str:
    def d(t):
        return f"{t.day} {t.strftime('%B %Y')}"
    return _block("Control", name, [
        "Version: 4.14", f"Start Date: {d(start)}", f"Start Time: {start.strftime('%H:%M')}",
        f"End Date: {d(end)}", f"End Time: {end.strftime('%H:%M')}", f"Time Interval: {step_min}"]).rstrip("\n") + "\n"


def gage_text(precip: dict[str, str], q_pathname: str, dss_rel: str, start: pd.Timestamp, end: pd.Timestamp,
              project_name: str = PROJECT_NAME) -> str:
    """Gage file: one precipitation gage per subbasin and the observed discharge gage, all in the inputs DSS."""
    def stamp(t):
        return f"{t.day} {t.strftime('%B %Y, %H:%M')}"

    def gage(name, kind, pathname):
        return _block("Gage", name, [
            f"Gage: {name}", f"Gage Type: {kind}", "Data Source Type: External DSS", f"Filename: {dss_rel}",
            f"Pathname: {pathname}", "Variant: Variant-1", f"  Start Time: {stamp(start)}",
            f"  End Time: {stamp(end)}", "End Variant: Variant-1"])
    out = _block("Gage Manager", project_name, [f"Gage Manager: {project_name}", "Version: 4.14",
                                                 "Filepath Separator: \\"])
    for name, pn in precip.items():
        out += gage(name, "Precipitation", pn)
    out += gage(GAGE_Q, "Flow", q_pathname)
    return out.rstrip("\n") + "\n"


def run_text(runs: dict[str, str], description: dict[str, str]) -> str:
    """Run file; ``runs`` maps run name -> basin model name."""
    out = ""
    for run, basin in runs.items():
        out += _block("Run", run, [
            f"Description: {description[run]}", f"Log File: {run}.log", f"DSS File: {run}.dss",
            "Is Save Spatial Results: No", f"Basin: {basin}", f"Precip: {MET_NAME}", f"Control: {CONTROL_NAME}",
            "Save State Type: None", "Time-Series Output: Save All", "Time Series Results Manager Start:",
            "Time Series Results Manager End:"])
    return out.rstrip("\n") + "\n"


def project_text(basins: list[str], description: str, project_name: str = PROJECT_NAME) -> str:
    out = _block("Project", project_name, [
        f"Description: {description}", "Version: 4.14", "Filepath Separator: \\",
        f"DSS File Name: {project_name}.dss", "Time Zone ID: America/Lima"])
    out += _block("Precipitation", MET_NAME, [f"Filename: {MET_NAME}.met", "Description: "])
    for b in basins:
        out += _block("Basin", b, [f"Filename: {b}.basin", "Description: "])
    out += _block("Control", CONTROL_NAME, [f"FileName: {CONTROL_NAME}.control", "Description: "])
    return out.rstrip("\n") + "\n"


def load_tables(hms_dir: Path, crs: str):
    """(subbasin table, reach table, node coordinates) read from the CSV tables of scripts 11 and 12."""
    sub = subbasin_table(pd.read_csv(hms_dir / "subbasin_parameters.csv"),
                         pd.read_csv(hms_dir / "loss_baseflow_parameters.csv"))
    reach = pd.read_csv(hms_dir / "reach_parameters.csv")
    nodes_xy = node_coordinates(pd.read_csv(hms_dir / "node_snapping.csv"), crs)
    return sub, reach, nodes_xy


# ------------------------------------------------------------------------------------ optimiser coordinates
def to_unit_v1(m: dict[str, float], bounds=BOUNDS_V1) -> list[float]:
    """Multipliers -> [0, 1]^n (log scale for the multipliers, linear for init_deficit_frac)."""
    out = []
    for k in BOUNDS_V1:
        lo, hi = bounds[k]
        v = m[k]
        out.append((v - lo) / (hi - lo) if k == "init_deficit_frac" else (math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo)))
    return out


def from_unit_v1(u, bounds=BOUNDS_V1) -> dict[str, float]:
    """Inverse of ``to_unit``; values outside [0, 1] are clipped, so the result is always inside the bounds."""
    out = {}
    for k, x in zip(BOUNDS_V1, u):
        x = min(max(float(x), 0.0), 1.0)
        lo, hi = bounds[k]
        v = lo + x * (hi - lo) if k == "init_deficit_frac" else math.exp(math.log(lo) + x * (math.log(hi) - math.log(lo)))
        out[k] = min(max(v, lo), hi)          # exp(log(hi)) can overshoot hi by one ulp
    return out


# ------------------------------------------------------------------------------------ revision 2: parameter groups
# Upland = the four Andean headwater subbasins; lowland = the two subbasins that reach the flat Piura valley.
GROUPS: dict[str, list[str]] = {
    "upland": ["SB_Corral_del_Medio", "SB_Salitral", "SB_Hacienda_Barrios", "SB_San_Pedro"],
    "lowland": ["SB_Nacara", "SB_Tambo_Grande"],
}
# Eight calibration parameters. Multipliers (x starting value) except ``r_ratio`` (R / Tc of each subbasin, absolute)
# and ``init_deficit_frac`` (initial deficit / maximum deficit, absolute).
BOUNDS: dict[str, tuple[float, float]] = {
    "tc_up": (0.3, 3.0),
    "tc_low": (0.2, 3.0),
    "r_ratio": (0.2, 4.0),
    "cr_up": (0.25, 4.0),
    "cr_low": (0.25, 4.0),
    "max_deficit": (0.5, 2.5),
    "init_deficit_frac": (0.0, 1.0),
    "reach_lag": (0.5, 2.5),
}
START: dict[str, float] = {"tc_up": 1.0, "tc_low": 1.0, "r_ratio": 1.0, "cr_up": 1.0, "cr_low": 1.0,
                           "max_deficit": 1.0, "init_deficit_frac": 0.5, "reach_lag": 1.0}
_ABSOLUTE = ("r_ratio", "init_deficit_frac")


def validate_multipliers(m: dict[str, float], bounds: dict[str, tuple[float, float]] = BOUNDS) -> dict[str, float]:
    """Complete parameter dict (missing keys take START); ValueError for unknown keys or values outside the bounds."""
    unknown = set(m) - set(bounds)
    if unknown:
        raise ValueError(f"Unknown calibration parameters: {sorted(unknown)}")
    out = dict(START)
    out.update({k: float(v) for k, v in m.items()})
    for k, v in out.items():
        lo, hi = bounds[k]
        if not (math.isfinite(v) and lo <= v <= hi):
            raise ValueError(f"{k}={v} outside the bounds [{lo}, {hi}]")
    return out


def apply_multipliers(sub: pd.DataFrame, reach: pd.DataFrame, m: dict[str, float], baseflow_factor: float = 1.0,
                      tc_floor_h: dict[str, float] = TC_FLOOR_H,
                      bounds: dict[str, tuple[float, float]] = BOUNDS,
                      groups: dict[str, list[str]] = GROUPS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Starting-value tables -> tables with the group multipliers applied (revision 2).

    Tc is multiplied by ``tc_up`` or ``tc_low`` and held at or above its floor; R = ``r_ratio`` x the resulting Tc;
    the constant rate is multiplied by ``cr_up`` or ``cr_low``; the maximum deficit and the reach lags are multiplied
    by one global factor each; the initial deficit is ``init_deficit_frac`` x the new maximum deficit. The initial
    baseflow is scaled by ``baseflow_factor`` (not a calibration parameter). Recession constant and ratio to peak
    are untouched. Every subbasin must belong to exactly one group.
    """
    m = validate_multipliers(m, bounds)
    grp = {sb: g for g, names in groups.items() for sb in names}
    missing = set(sub["subbasin"]) - set(grp)
    if missing:
        raise ValueError(f"Subbasins without a parameter group: {sorted(missing)}")
    up = sub["subbasin"].map(lambda x: grp[x] == "upland")
    s, r = sub.copy(), reach.copy()
    s["constant_rate_mm_h"] = sub["constant_rate_mm_h"] * up.map({True: m["cr_up"], False: m["cr_low"]})
    s["max_deficit_mm"] = sub["max_deficit_mm"] * m["max_deficit"]
    s["initial_deficit_mm"] = s["max_deficit_mm"] * m["init_deficit_frac"]
    tc = sub["clark_tc_h"] * up.map({True: m["tc_up"], False: m["tc_low"]})
    floor = sub["subbasin"].map(tc_floor_h).fillna(0.0)
    s["clark_tc_h"] = tc.where(tc >= floor, floor)
    s["clark_r_h"] = s["clark_tc_h"] * m["r_ratio"]
    s["baseflow_initial_q_m3s"] = sub["baseflow_initial_q_m3s"] * baseflow_factor
    r["lag_min"] = reach["lag_min"] * m["reach_lag"]
    return s, r


def to_unit(m: dict[str, float], bounds=BOUNDS) -> list[float]:
    """Parameters -> [0, 1]^n (log scale for multipliers and r_ratio, linear for init_deficit_frac)."""
    out = []
    for k in bounds:
        lo, hi = bounds[k]
        out.append((m[k] - lo) / (hi - lo) if k == "init_deficit_frac"
                   else (math.log(m[k]) - math.log(lo)) / (math.log(hi) - math.log(lo)))
    return out


def from_unit(u, bounds=BOUNDS) -> dict[str, float]:
    """Inverse of ``to_unit``; values outside [0, 1] are clipped, so the result is always inside the bounds."""
    out = {}
    for k, x in zip(bounds, u):
        x = min(max(float(x), 0.0), 1.0)
        lo, hi = bounds[k]
        v = lo + x * (hi - lo) if k == "init_deficit_frac" else math.exp(math.log(lo) + x * (math.log(hi) - math.log(lo)))
        out[k] = min(max(v, lo), hi)          # exp(log(hi)) can overshoot hi by one ulp
    return out


def bounds_hit(m: dict[str, float], bounds=BOUNDS, tol: float = 0.01) -> dict[str, str]:
    """Parameters within ``tol`` (fraction of the range in optimiser coordinates) of a bound -> 'lower' or 'upper'."""
    out = {}
    for k, x in zip(bounds, to_unit(m, bounds)):
        if x <= tol:
            out[k] = "lower"
        elif x >= 1 - tol:
            out[k] = "upper"
    return out


# ------------------------------------------------------------------------------------ revision 2 (spin-up, Linear Reservoir)
# Eight calibration parameters. Multipliers (x starting value) except ``r_ratio`` (R / Tc, absolute) and ``gw_coef_h``
# (Linear Reservoir routing coefficient in hours, the same for every subbasin). There is no initial deficit parameter:
# every run starts with the initial deficit equal to the maximum deficit (spin-up from 1 November).
BOUNDS_R2: dict[str, tuple[float, float]] = {
    "tc_up": (0.3, 3.0), "tc_low": (0.2, 3.0), "r_ratio": (0.2, 4.0), "cr_up": (0.25, 4.0), "cr_low": (0.25, 4.0),
    "max_deficit": (0.5, 3.0), "reach_lag": (0.5, 2.5), "gw_coef_h": (50.0, 5000.0)}
START_R2: dict[str, float] = {"tc_up": 1.0, "tc_low": 1.0, "r_ratio": 1.0, "cr_up": 1.0, "cr_low": 1.0,
                              "max_deficit": 1.0, "reach_lag": 1.0, "gw_coef_h": 500.0}


def validate_params_r2(m: dict[str, float]) -> dict[str, float]:
    out = dict(START_R2)
    unknown = set(m) - set(BOUNDS_R2)
    if unknown:
        raise ValueError(f"Unknown calibration parameters: {sorted(unknown)}")
    out.update({k: float(v) for k, v in m.items()})
    for k, v in out.items():
        lo, hi = BOUNDS_R2[k]
        if not (math.isfinite(v) and lo <= v <= hi):
            raise ValueError(f"{k}={v} outside the bounds [{lo}, {hi}]")
    return out


def apply_params_r2(sub: pd.DataFrame, reach: pd.DataFrame, m: dict[str, float], tc_floor_h: dict[str, float] = TC_FLOOR_H,
                    groups: dict[str, list[str]] = GROUPS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Revision 2: starting-value tables -> tables with the eight parameters applied.

    Same Tc, R, constant-rate, maximum-deficit and reach-lag rules as the grouped revision; the initial deficit is the
    maximum deficit; ``gw_coefficient_h`` is the Linear Reservoir coefficient. The initial baseflow column is left as
    it is (set it with ``with_initial_flow``).
    """
    m = validate_params_r2(m)
    s, r = apply_multipliers(sub, reach, {"tc_up": m["tc_up"], "tc_low": m["tc_low"], "r_ratio": m["r_ratio"],
                                          "cr_up": m["cr_up"], "cr_low": m["cr_low"],
                                          "max_deficit": min(m["max_deficit"], BOUNDS["max_deficit"][1]),
                                          "init_deficit_frac": 1.0, "reach_lag": m["reach_lag"]},
                             1.0, tc_floor_h, BOUNDS, groups)
    s["max_deficit_mm"] = sub["max_deficit_mm"] * m["max_deficit"]       # bound of revision 2 is 3, not 2.5
    s["initial_deficit_mm"] = s["max_deficit_mm"]
    s["gw_coefficient_h"] = m["gw_coef_h"]
    s["baseflow_initial_q_m3s"] = sub["baseflow_initial_q_m3s"]
    return s, r


def with_initial_flow(sub: pd.DataFrame, total_q_m3s: float) -> pd.DataFrame:
    """Copy of the subbasin table whose initial baseflow is ``total_q_m3s`` shared by area."""
    s = sub.copy()
    s["baseflow_initial_q_m3s"] = total_q_m3s * s["area_km2"] / s["area_km2"].sum()
    return s


def gage_text_multi(entries: list[tuple[str, str, str, pd.Timestamp, pd.Timestamp]], dss_rel: str,
                    project_name: str) -> str:
    """Gage file with one gage per entry (name, kind, DSS pathname, start, end), all in one inputs DSS."""
    def stamp(t):
        return f"{t.day} {t.strftime('%B %Y, %H:%M')}"
    out = _block("Gage Manager", project_name, [f"Gage Manager: {project_name}", "Version: 4.14", "Filepath Separator: \\"])
    for name, kind, pathname, a, b in entries:
        out += _block("Gage", name, [
            f"Gage: {name}", f"Gage Type: {kind}", "Data Source Type: External DSS", f"Filename: {dss_rel}",
            f"Pathname: {pathname}", "Variant: Variant-1", f"  Start Time: {stamp(a)}", f"  End Time: {stamp(b)}",
            "End Variant: Variant-1"])
    return out.rstrip("\n") + "\n"


def run_text_multi(runs: list[dict]) -> str:
    """Run file; each run is a dict with name, basin, met, control, description."""
    out = ""
    for r in runs:
        out += _block("Run", r["name"], [
            f"Description: {r['description']}", f"Log File: {r['name']}.log", f"DSS File: {r['name']}.dss",
            "Is Save Spatial Results: No", f"Basin: {r['basin']}", f"Precip: {r['met']}", f"Control: {r['control']}",
            "Save State Type: None", "Time-Series Output: Save All", "Time Series Results Manager Start:",
            "Time Series Results Manager End:"])
    return out.rstrip("\n") + "\n"


def project_text_multi(basins: list[str], mets: list[str], controls: list[str], description: str,
                       project_name: str) -> str:
    out = _block("Project", project_name, [
        f"Description: {description}", "Version: 4.14", "Filepath Separator: \\",
        f"DSS File Name: {project_name}.dss", "Time Zone ID: America/Lima"])
    for m in mets:
        out += _block("Precipitation", m, [f"Filename: {m}.met", "Description: "])
    for b in basins:
        out += _block("Basin", b, [f"Filename: {b}.basin", "Description: "])
    for c in controls:
        out += _block("Control", c, [f"FileName: {c}.control", "Description: "])
    return out.rstrip("\n") + "\n"
