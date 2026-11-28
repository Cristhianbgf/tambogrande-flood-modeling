"""Write a HEC-HMS 4.14 project from the CSV tables of scripts 11, 12 and 16.

    python scripts/14_build_hms_project.py                 # March 2023 -> hec/hms/tambogrande_2023/
    python scripts/14_build_hms_project.py --event feb2024 # February 2024 -> hec/hms/tambogrande_feb2024/

Needs scripts 11 and 12 (tables in data/processed/hms/ and the event folder, and the inputs DSS). The project is rebuilt
from scratch on every run: the project folder is deleted and written again, so nothing in it should be edited by hand.

Files written (plain text, tracked by git): <project>.hms, Thiessen_obs.met, Event_March2023.control (the name is kept for
every event), <project>.gage, <project>.run, one .basin per run, and maps/ (shapefiles of the delineation).

Runs and basin models
* Initial         Piura_Initial          starting parameters (subbasin_parameters.csv, loss_baseflow_parameters.csv)
* Global_v1       Piura_Global_v1        revision 1: six global multipliers (calibrated_parameters_global_v1.csv)
* Calibrated      Piura_Calibrated       revision 2: eight group multipliers (calibrated_parameters.csv)
* Calibrated_q05  Piura_Calibrated_q05   same, initial baseflow x0.5
* Calibrated_q15  Piura_Calibrated_q15   same, initial baseflow x1.5
Runs whose calibration CSV does not exist are left out (with a message). An event can fix the initial deficit
(hms.events.<key>.initial_deficit_fraction_fixed): it then replaces the initial deficit fraction in every run.

Rain and observed time series stay in the event's inputs DSS (script 12); the gages refer to it by a relative path
(..\\<inputs>.dss), which HEC-HMS resolves against the project folder.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from tambogrande_flood import hms_project as hp
from tambogrande_flood.config import PROCESSED_DIR, REPO_ROOT, load_config, load_event, rel

HMS_DIR = PROCESSED_DIR / "hms"


def read_calibrated(path: Path) -> dict[str, float] | None:
    """Multipliers from a calibrated_parameters*.csv (rows with scope == 'multiplier')."""
    if not path.exists():
        return None
    t = pd.read_csv(path)
    t = t[t["scope"] == "multiplier"]
    return {r["parameter"]: float(r["calibrated_value"]) for _, r in t.iterrows()}


def build(event: str | None) -> list[str]:
    cfg = load_config()
    h = load_event(cfg, event)
    project_dir = REPO_ROOT / h["project_dir"]
    name = h["project_name"]
    ev_dir = REPO_ROOT / h["out_dir"]
    sub0 = hp.subbasin_table(pd.read_csv(HMS_DIR / "subbasin_parameters.csv"),
                             pd.read_csv(ev_dir / "loss_baseflow_parameters.csv"))
    reach0 = pd.read_csv(HMS_DIR / "reach_parameters.csv")
    nodes_xy = hp.node_coordinates(pd.read_csv(HMS_DIR / "node_snapping.csv"), cfg["crs"])
    missing = (set(sub0["node"]) | set(reach0["from_node"]) | set(reach0["to_node"])) - set(nodes_xy)
    if missing:
        raise SystemExit(f"Nodes without coordinates in node_snapping.csv: {sorted(missing)}")
    paths = pd.read_csv(ev_dir / "dss_pathnames.csv")["pathname"].tolist()
    q_path = [p for p in paths if "/FLOW/" in p][0]
    precip = {}
    for sb in sub0["subbasin"]:
        hit = [p for p in paths if f"/{sb.upper()}/PRECIP-INC/" in p]
        if len(hit) != 1:
            raise SystemExit(f"Expected one precipitation record for {sb} in dss_pathnames.csv, found {hit}")
        precip[f"P_{sb}"] = hit[0]
    gages = {sb: f"P_{sb}" for sb in sub0["subbasin"]}

    start, end = pd.Timestamp(h["start"]), pd.Timestamp(h["end"])
    step_min = int(h["step_h"] * 60)
    inputs = REPO_ROOT / h["inputs_dss"]
    if not inputs.exists():
        raise SystemExit(f"Inputs DSS not found: {inputs} (run scripts/12_hms_inputs.py)")

    if project_dir.resolve().parent != (REPO_ROOT / "hec" / "hms").resolve():
        raise SystemExit(f"Refusing to rebuild {project_dir}: the project folder must be inside hec/hms/")
    if project_dir.exists():
        shutil.rmtree(project_dir)
    (project_dir / "maps").mkdir(parents=True)
    shapes = sorted((HMS_DIR / "shp").glob("*"))
    for f in shapes:
        shutil.copy2(f, project_dir / "maps" / f.name)
    map_layers = [f.name for f in shapes if f.suffix == ".shp"]
    dss_rel = os.path.relpath(inputs, project_dir).replace("/", "\\")

    frac0 = hp.starting_fraction(sub0)
    fixed = h.get("initial_deficit_fraction_fixed")
    start_m = dict(hp.START, init_deficit_frac=frac0 if fixed is None else float(fixed))
    cal_v2 = read_calibrated(HMS_DIR / "calibrated_parameters.csv")
    cal_v1 = read_calibrated(HMS_DIR / "calibrated_parameters_global_v1.csv")
    runs = {}
    for run, (basin, bf, use_cal) in hp.RUNS.items():
        if run == "Global_v1" and cal_v1 is None:
            print("calibrated_parameters_global_v1.csv not found: run Global_v1 left out")
            continue
        if use_cal and cal_v2 is None:
            print("calibrated_parameters.csv not found: calibrated runs left out (run scripts/16_calibrate_hms.py)")
            continue
        runs[run] = (basin, bf, use_cal)

    basin_names, descr = [], {}
    for run, (basin, bf, use_cal) in runs.items():
        if run == "Global_v1":
            m = dict(cal_v1)
            if fixed is not None:
                m["init_deficit_frac"] = float(fixed)
            m = hp.validate_multipliers_v1(m)
            sub, reach = hp.apply_multipliers_v1(sub0, reach0, m, baseflow_factor=bf)
            what = "revision 1: six global multipliers"
        else:
            m = dict(cal_v2) if use_cal else dict(start_m)
            if fixed is not None:
                m["init_deficit_frac"] = float(fixed)
            m = hp.validate_multipliers(m)
            sub, reach = hp.apply_multipliers(sub0, reach0, m, baseflow_factor=bf)
            what = "revision 2: calibrated group multipliers" if use_cal else "starting values from the CSV tables"
        mtxt = ", ".join(f"{k} {v:.4g}" for k, v in m.items())
        bf_txt = f"; initial baseflow x{bf:g}" if bf != 1.0 else ""
        d = f"Piura River to Tambo Grande, {h['event']}; {what}{bf_txt}. Parameters: {mtxt}"
        (project_dir / f"{basin}.basin").write_text(
            hp.basin_text(basin, sub, reach, nodes_xy, cfg["crs"], d, map_layers), encoding="utf-8", newline="\r\n")
        basin_names.append(basin)
        descr[run] = d

    def w(fname: str, text: str) -> None:
        (project_dir / fname).write_text(text, encoding="utf-8", newline="\r\n")

    met_d = ("Specified hyetograph from the Thiessen mean of SENAMHI gauges (inputs DSS); Monthly Average ET from TerraClimate "
             "PET (months outside the simulation use the mean of the simulated months)")
    w(f"{hp.MET_NAME}.met", hp.met_text(sub0, basin_names, gages, met_d))
    w(f"{hp.CONTROL_NAME}.control", hp.control_text(start, end, step_min))
    w(f"{name}.gage", hp.gage_text(precip, q_path, dss_rel, start, end, name))
    w(f"{name}.run", hp.run_text({r: runs[r][0] for r in runs}, descr))
    w(f"{name}.hms", hp.project_text(
        basin_names, f"Event model of the Piura River basin to Tambo Grande ({h['event']}); built by scripts/14_build_hms_project.py", name))
    print(f"Wrote {rel(project_dir)}: runs {list(runs)}; basin models {basin_names}")
    print(f"Inputs DSS reference: {dss_rel} (relative to the project folder)")
    return list(runs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--event", default=None, help="event key of config.yml hms.events (default: march2023)")
    args = ap.parse_args()
    build(args.event)


if __name__ == "__main__":
    main()
