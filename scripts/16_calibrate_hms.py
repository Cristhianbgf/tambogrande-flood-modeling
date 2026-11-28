"""Calibrate the HEC-HMS event model (March 2023) with eight group multipliers: differential evolution + Nelder-Mead.

Revision 2 (revision 1, six global multipliers and Nelder-Mead alone, is kept in *_global_v1.csv). Fixed before any
result was seen; nothing is tuned on the 20-31 March window or on February 2024.

Parameters (hms_project.BOUNDS; upland = the four Andean headwater subbasins, lowland = SB_Nacara and SB_Tambo_Grande):
Tc_up x[0.3, 3], Tc_low x[0.2, 3] (SB_Tambo_Grande Tc never below 7 h), R/Tc ratio [0.2, 4] (R = ratio x the calibrated
Tc of each subbasin), constant rate CR_up x[0.25, 4], CR_low x[0.25, 4], maximum deficit x[0.5, 2.5], initial deficit as a
fraction of the maximum [0, 1], reach lag x[0.5, 2.5]. Recession constant, ratio to peak and the initial baseflow stay fixed.

Optimiser: scipy differential_evolution (seed 42, population 5 x 8 = 40, 8 generations = 360 evaluations, no polish),
then Nelder-Mead from its best point, at most 100 evaluations. Objective: NSE of the hourly flow at Tambo Grande on
hms.calibration (08MAR2023 00:00 to 19MAR2023 00:00, observed hours only).

Each generation is computed in ONE HEC-HMS session: the temporary copy of the project holds one basin model and one run per
candidate (T001, T002, ...), so the 40 candidates cost one JVM start. Needs scripts 11, 12 and 14. Writes
data/processed/hms/calibration_history.csv and calibrated_parameters.csv; then rerun scripts/14_build_hms_project.py.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize

from tambogrande_flood import dss, hms_project as hp
from tambogrande_flood.config import PROCESSED_DIR, REPO_ROOT, load_config, load_event
from tambogrande_flood.hms_eval import kge, nse, paired, resolve_pathname
from tambogrande_flood.hms_run import classify, jython_text, parse_log, run_jython

HMS_DIR = PROCESSED_DIR / "hms"
SEED, POPSIZE, DE_GENERATIONS, NM_MAXFEV = 42, 5, 8, 100


def main() -> None:
    cfg = load_config()
    h = load_event(cfg, "march2023")
    sub0, reach0, nodes_xy = hp.load_tables(HMS_DIR, cfg["crs"])
    start_m = dict(hp.START, init_deficit_frac=hp.starting_fraction(sub0))
    a, b = h["calibration"]
    obs = pd.read_csv(HMS_DIR / "observed_flow_hourly.csv", parse_dates=["time_local"]).set_index("time_local")["q_m3s"]
    print(f"Calibration window {a} to {b}: {int(obs[a:b].notna().sum())} observed hours")
    project_src = REPO_ROOT / h["project_dir"]
    map_layers = [f.name for f in (project_src / "maps").glob("*.shp")]
    install = Path(h["install_dir"])
    name = h["project_name"]

    tmp = Path(tempfile.mkdtemp(prefix="hms_calib_"))
    history: list[dict] = []
    t0 = time.time()
    try:
        proj = tmp / name
        shutil.copytree(project_src, proj)
        shutil.copy2(REPO_ROOT / h["inputs_dss"], tmp / Path(h["inputs_dss"]).name)
        hms_file = proj / f"{name}.hms"

        def evaluate_batch(ms: list[dict[str, float]], stage: str) -> list[float]:
            """NSE of each candidate: one basin model and one run per candidate, one HEC-HMS session."""
            for f in proj.glob("*.basin"):
                f.unlink()
            for f in list(proj.glob("T*.dss")) + list(proj.glob("T*.log")):
                f.unlink()
            runs, basins, descr = {}, [], {}
            for i, m in enumerate(ms):
                run, basin = f"T{i + 1:03d}", f"B{i + 1:03d}"
                sub, reach = hp.apply_multipliers(sub0, reach0, m)
                (proj / f"{basin}.basin").write_text(
                    hp.basin_text(basin, sub, reach, nodes_xy, cfg["crs"], "calibration trial", map_layers),
                    encoding="utf-8", newline="\r\n")
                runs[run], descr[run] = basin, "calibration trial"
                basins.append(basin)
            (proj / f"{name}.run").write_text(hp.run_text(runs, descr), encoding="utf-8", newline="\r\n")
            (proj / f"{hp.MET_NAME}.met").write_text(hp.met_text(sub0, basins, {s: f"P_{s}" for s in sub0["subbasin"]}, "trial"),
                                                    encoding="utf-8", newline="\r\n")
            hms_file.write_text(hp.project_text(basins, "calibration trial", name), encoding="utf-8", newline="\r\n")
            code, console = run_jython(install, jython_text(hms_file, list(runs)))
            errs, miss, _, _ = classify(parse_log(console))
            if code != 0 or errs or miss:
                raise RuntimeError(f"HMS failed in {stage}: exit {code} {(errs + miss)[:3]}")
            out = []
            for i, (run, m) in enumerate(zip(runs, ms)):
                res = proj / f"{run}.dss"
                log = (proj / f"{run}.log").read_text(encoding="utf-8", errors="replace")
                errs, miss, _, _ = classify(parse_log(log))
                if errs or miss or not res.exists():
                    raise RuntimeError(f"HMS run {run} failed in {stage}: {(errs + miss)[:3]}")
                pn = resolve_pathname(dss.catalog(res), h["results_pathname"], h["results_element"], run)
                sim, _, _ = dss.read_regular(res, pn)
                df = paired(sim, obs, a, b)
                n, k = nse(df.sim, df.obs), kge(df.sim, df.obs)
                history.append({"eval": len(history) + 1, "stage": stage, **m, "NSE_calibration": n,
                                "KGE_calibration": k, "seconds": round(time.time() - t0, 1)})
                out.append(n)
            best = max(r["NSE_calibration"] for r in history)
            print(f"{stage}: evaluations {len(history):3d}  batch best {max(out):7.4f}  overall best {best:7.4f}  "
                  f"({time.time() - t0:.0f} s)", flush=True)
            return out

        def de_objective(x) -> np.ndarray:                 # vectorised: x has shape (n_params, n_candidates)
            ms = [hp.from_unit(x[:, j]) for j in range(x.shape[1])]
            return 1.0 - np.array(evaluate_batch(ms, "de"))

        x0 = np.array(hp.to_unit(start_m))
        n_par = len(x0)
        de = differential_evolution(de_objective, [(0, 1)] * n_par, seed=SEED, popsize=POPSIZE, maxiter=DE_GENERATIONS,
                                    init="latinhypercube", x0=x0, polish=False, tol=0, atol=0, updating="deferred",
                                    vectorized=True, mutation=(0.5, 1.0), recombination=0.7)
        n_de = len(history)
        print(f"Differential evolution: {n_de} evaluations, best NSE {1 - de.fun:.4f}")

        def nm_objective(u) -> float:
            return 1.0 - evaluate_batch([hp.from_unit(u)], "nm")[0]

        xb = np.clip(de.x, 0, 1)
        simplex = [xb] + [np.clip(xb + np.eye(n_par)[i] * (0.05 if xb[i] < 0.95 else -0.05), 0, 1) for i in range(n_par)]
        nm = minimize(nm_objective, xb, method="Nelder-Mead", bounds=[(0, 1)] * n_par,
                      options={"maxfev": NM_MAXFEV, "initial_simplex": np.array(simplex), "xatol": 1e-4, "fatol": 1e-5})
        print(f"Nelder-Mead polish: {len(history) - n_de} evaluations ({nm.message})")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    hist = pd.DataFrame(history)
    best_row = hist.loc[hist["NSE_calibration"].idxmax()]
    best_m = hp.validate_multipliers({k: float(best_row[k]) for k in hp.BOUNDS})
    hit = hp.bounds_hit(best_m)
    print(f"\nTotal evaluations {len(hist)} in {time.time() - t0:.0f} s; best NSE (calibration window) "
          f"{best_row['NSE_calibration']:.4f}, KGE {best_row['KGE_calibration']:.4f} at evaluation {int(best_row['eval'])} "
          f"({best_row['stage']}); start NSE {hist['NSE_calibration'].iloc[0]:.4f} (evaluation 1 is not the start point)")
    print("Parameters on a bound (within 1 % of the range):", hit or "none")

    hist.to_csv(HMS_DIR / "calibration_history.csv", index=False, float_format="%.5f")
    rows = []
    for k, (lo, hi) in hp.BOUNDS.items():
        rows.append({"scope": "multiplier", "element": "all", "parameter": k, "start_value": start_m[k],
                     "calibrated_value": best_m[k], "lower_bound": lo, "upper_bound": hi,
                     "unit": "absolute" if k in hp._ABSOLUTE else "x start", "bound_hit": hit.get(k, "")})
    sub1, reach1 = hp.apply_multipliers(sub0, reach0, best_m)
    for _, r in sub1.iterrows():
        s0 = sub0.set_index("subbasin").loc[r["subbasin"]]
        for col, unit in (("constant_rate_mm_h", "mm/h"), ("max_deficit_mm", "mm"), ("initial_deficit_mm", "mm"),
                          ("clark_tc_h", "h"), ("clark_r_h", "h")):
            rows.append({"scope": "subbasin", "element": r["subbasin"], "parameter": col, "start_value": s0[col],
                         "calibrated_value": r[col], "lower_bound": np.nan, "upper_bound": np.nan, "unit": unit, "bound_hit": ""})
    for _, r in reach1.iterrows():
        rows.append({"scope": "reach", "element": r["reach"], "parameter": "lag_min",
                     "start_value": reach0.set_index("reach").loc[r["reach"], "lag_min"],
                     "calibrated_value": r["lag_min"], "lower_bound": np.nan, "upper_bound": np.nan, "unit": "min", "bound_hit": ""})
    pd.DataFrame(rows).to_csv(HMS_DIR / "calibrated_parameters.csv", index=False, float_format="%.5f")
    print("Calibrated parameters:", {k: round(v, 4) for k, v in best_m.items()})
    print("Wrote calibration_history.csv and calibrated_parameters.csv; now run scripts/14_build_hms_project.py")


if __name__ == "__main__":
    main()
