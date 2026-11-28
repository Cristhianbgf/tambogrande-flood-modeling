"""Calibrate revision 2 of the HEC-HMS model (Linear Reservoir baseflow, spin-up from 1 November) on two seasons.

Objective = 0.5 NSE(a) + 0.5 NSE(b)
  (a) March 2023, hourly, 08MAR2023 00:00 to 19MAR2023 00:00, against the rating-curve flow (observed_flow_hourly.csv);
  (b) February 2024, daily, 2024-02-01 to 2024-02-29, against CAMELS-PE daily flow (observed days only).
Both runs start on 1 November of the previous year (initial deficit = maximum deficit, initial Linear Reservoir outflow =
the November climatology of CAMELS-PE split by area); the spin-up is never scored.

Parameters (hms_project.BOUNDS_R2): Tc_up x[0.3,3], Tc_low x[0.2,3] (SB_Tambo_Grande floor 7 h), R/Tc [0.2,4], CR_up x[0.25,4],
CR_low x[0.25,4], max deficit x[0.5,3], reach lag x[0.5,2.5], Linear Reservoir coefficient [50,5000] h. Optimiser: scipy
differential_evolution (seed 42, population 40, 9 generations = 400 evaluations), then Nelder-Mead of at most 100.
One evaluation = both calibration runs; a generation is computed in one HEC-HMS session.

Needs scripts 11, 12 and 17. Writes calibrated_parameters_revised2.csv and calibration_history_revised2.csv in data/processed/hms/.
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

from tambogrande_flood import dss, hms_project as hp, hms_seasons as hs
from tambogrande_flood.config import PROCESSED_DIR, REPO_ROOT, load_config, load_event
from tambogrande_flood.hms_eval import kge, nse, paired, resolve_pathname
from tambogrande_flood.hms_run import classify, jython_text, parse_log, run_jython

HMS_DIR = PROCESSED_DIR / "hms"
RESULT_PATTERN = "/*/{element}/FLOW/*/1HOUR/RUN:{run}/"


def season_tables(sc: dict, sub0: pd.DataFrame, years: list[int]) -> dict:
    """Per season: subbasin table with PET columns, gage entries."""
    pet = pd.read_csv(REPO_ROOT / sc["out_dir"] / "pet_monthly.csv")
    paths = pd.read_csv(REPO_ROOT / sc["out_dir"] / "dss_pathnames_seasons.csv")
    out = {}
    for y in years:
        s = sub0.drop(columns=[c for c in sub0.columns if c.startswith("pet_m")]).copy()
        for mo in [(y - 1, 11), (y - 1, 12), (y, 1), (y, 2), (y, 3), (y, 4)]:
            p = pet[pet["month"] == f"{mo[0]}-{mo[1]:02d}"].set_index("subbasin")["pet_mm_month"]
            s[f"pet_m{mo[1]:02d}_mm_month"] = s["subbasin"].map(p)
        pp = paths[paths["season"] == y].set_index("subbasin")["pathname"]
        out[y] = {"sub": s, "gages": {f"P_{sb}_S{y}": pp[sb] for sb in s["subbasin"]}}
    return out


def write_project(proj: Path, cfg: dict, sc: dict, tables: dict, basins: dict, runs: list[dict], reach0, nodes_xy,
                  controls: dict, dss_rel: str, map_layers: list[str], name: str, baseflow="linear") -> None:
    """Write a multi-season HMS project folder. ``basins``: name -> (season, sub table, reach table, description)."""
    def w(fname, text):
        (proj / fname).write_text(text, encoding="utf-8", newline="\r\n")
    by_season: dict[int, list[str]] = {}
    for b, (y, s, r, d) in basins.items():
        w(f"{b}.basin", hp.basin_text(b, s, r, nodes_xy, cfg["crs"], d, map_layers, baseflow=baseflow if "_G" not in b else "recession", gage_q=None))
        by_season.setdefault(y, []).append(b)
    mets = []
    for y, bl in by_season.items():
        met = f"Met_S{y}"
        mets.append(met)
        w(f"{met}.met", hp.met_text(tables[y]["sub"], bl, {sb: f"P_{sb}_S{y}" for sb in tables[y]["sub"]["subbasin"]},
                                    f"Thiessen hourly rain and TerraClimate PET, season {y}", met_name=met))
    for c, (a, b) in controls.items():
        w(f"{c}.control", hp.control_text(a, b, 60, c))
    entries = []
    for y in by_season:
        a, b = pd.Timestamp(f"{y - 1}-11-01 00:00"), pd.Timestamp(f"{y}-05-01 00:00")
        entries += [(g, "Precipitation", pn, a, b) for g, pn in tables[y]["gages"].items()]
    w(f"{name}.gage", hp.gage_text_multi(entries, dss_rel, name))
    w(f"{name}.run", hp.run_text_multi(runs))
    w(f"{name}.hms", hp.project_text_multi(list(basins), mets, list(controls), "Revision 2 seasons project", name))


def main() -> None:
    cfg = load_config()
    sc = cfg["hms_seasons"]
    h = load_event(cfg, "march2023")
    de_cfg = sc["de"]
    sub0, reach0, nodes_xy = hp.load_tables(HMS_DIR, cfg["crs"])
    clim = float(pd.read_csv(REPO_ROOT / sc["out_dir"] / "spinup_initial_flow.csv")["total_m3s"].iloc[0])
    sub0 = hp.with_initial_flow(sub0, clim)
    cam = pd.read_csv(REPO_ROOT / sc["camels_daily_csv"], parse_dates=["date"]).set_index("date")["flow_obs_m3s"]
    obs_a = pd.read_csv(HMS_DIR / "observed_flow_hourly.csv", parse_dates=["time_local"]).set_index("time_local")["q_m3s"]
    a0, a1 = sc["calibration"]["march2023_hourly"]
    b0, b1 = sc["calibration"]["feb2024_daily"]
    tables = season_tables(sc, sub0, [2023, 2024])
    controls = {"Spinup_S2023": (pd.Timestamp("2022-11-01 00:00"), pd.Timestamp(sc["calibration"]["march2023_run_end"])),
                "Spinup_S2024": (pd.Timestamp("2023-11-01 00:00"), pd.Timestamp(sc["calibration"]["feb2024_run_end"]))}
    inputs = REPO_ROOT / sc["inputs_dss"]
    project_src = REPO_ROOT / h["project_dir"]
    map_layers = [f.name for f in (project_src / "maps").glob("*.shp")]
    install = Path(h["install_dir"])
    print(f"Initial flow (November climatology): {clim:.2f} m3/s; {len(obs_a[a0:a1].dropna())} hourly obs in (a); "
          f"{len(cam[b0:b1])} CAMELS days in (b)")

    tmp = Path(tempfile.mkdtemp(prefix="hms_calib2_"))
    history: list[dict] = []
    t0 = time.time()
    name = "calib_trial"
    try:
        proj = tmp / name
        (proj / "maps").mkdir(parents=True)
        for f in (project_src / "maps").glob("*"):
            shutil.copy2(f, proj / "maps" / f.name)
        shutil.copy2(inputs, tmp / inputs.name)
        hms_file = proj / f"{name}.hms"

        def evaluate_batch(ms: list[dict[str, float]], stage: str) -> list[float]:
            for f in list(proj.glob("*.basin")) + list(proj.glob("T*.dss")) + list(proj.glob("T*.log")):
                f.unlink()
            basins, runs = {}, []
            for i, m in enumerate(ms):
                for y, tag, ctl in ((2023, "a", "Spinup_S2023"), (2024, "b", "Spinup_S2024")):
                    s, r = hp.apply_params_r2(tables[y]["sub"], reach0, m)
                    bn = f"B{i + 1:03d}{tag}"
                    basins[bn] = (y, s, r, "calibration trial")
                    runs.append({"name": f"T{i + 1:03d}{tag}", "basin": bn, "met": f"Met_S{y}", "control": ctl,
                                 "description": "calibration trial"})
            write_project(proj, cfg, sc, tables, basins, runs, reach0, nodes_xy, controls, f"..\\{inputs.name}", map_layers, name)
            code, console = run_jython(install, jython_text(hms_file, [r["name"] for r in runs]), timeout_s=3 * 3600)
            errs, miss, _, _ = classify(parse_log(console))
            if code != 0 or errs or miss:
                raise RuntimeError(f"HMS failed in {stage}: exit {code} {(errs + miss)[:3]}")
            out = []
            for i, m in enumerate(ms):
                sims = {}
                for tag in "ab":
                    run = f"T{i + 1:03d}{tag}"
                    res = proj / f"{run}.dss"
                    log = (proj / f"{run}.log").read_text(encoding="utf-8", errors="replace")
                    e2, m2, _, _ = classify(parse_log(log))
                    if e2 or m2 or not res.exists():
                        raise RuntimeError(f"HMS run {run} failed in {stage}: {(e2 + m2)[:3]}")
                    pn = resolve_pathname(dss.catalog(res), RESULT_PATTERN, "J_Tambo_Grande", run)
                    sims[tag] = dss.read_regular(res, pn)[0]
                df = paired(sims["a"], obs_a, a0, a1)
                n_a, k_a = nse(df.sim, df.obs), kge(df.sim, df.obs)
                sc_b, _ = hs.daily_scores(sims["b"], cam, b0, b1)
                n_a = max(n_a, -10.0) if np.isfinite(n_a) else -10.0
                n_b = max(sc_b["NSE"], -10.0) if np.isfinite(sc_b["NSE"]) else -10.0
                obj = 0.5 * n_a + 0.5 * n_b
                history.append({"eval": len(history) + 1, "stage": stage, **m, "NSE_a_march2023_hourly": n_a,
                                "KGE_a": k_a, "NSE_b_feb2024_daily": n_b, "KGE_b": sc_b["KGE"],
                                "PBIAS_b": sc_b["PBIAS_pct"], "objective": obj, "seconds": round(time.time() - t0, 1)})
                out.append(obj)
            print(f"{stage}: evaluations {len(history):3d} batch best {max(out):7.4f} overall best "
                  f"{max(r['objective'] for r in history):7.4f} ({time.time() - t0:.0f} s)", flush=True)
            return out

        def de_objective(x) -> np.ndarray:
            ms = [hp.from_unit(x[:, j], hp.BOUNDS_R2) for j in range(x.shape[1])]
            return 1.0 - np.array(evaluate_batch(ms, "de"))

        n_par = len(hp.BOUNDS_R2)
        x0 = np.array(hp.to_unit(hp.START_R2, hp.BOUNDS_R2))
        de = differential_evolution(de_objective, [(0, 1)] * n_par, seed=de_cfg["seed"], popsize=de_cfg["popsize_per_param"],
                                    maxiter=de_cfg["generations"], init="latinhypercube", x0=x0, polish=False, tol=0, atol=0,
                                    updating="deferred", vectorized=True, mutation=(0.5, 1.0), recombination=0.7)
        n_de = len(history)
        print(f"Differential evolution: {n_de} evaluations, best objective {1 - de.fun:.4f}", flush=True)

        def nm_objective(u) -> float:
            return 1.0 - evaluate_batch([hp.from_unit(u, hp.BOUNDS_R2)], "nm")[0]

        xb = np.clip(de.x, 0, 1)
        simplex = [xb] + [np.clip(xb + np.eye(n_par)[i] * (0.05 if xb[i] < 0.95 else -0.05), 0, 1) for i in range(n_par)]
        nm = minimize(nm_objective, xb, method="Nelder-Mead", bounds=[(0, 1)] * n_par,
                      options={"maxfev": de_cfg["nm_maxfev"], "initial_simplex": np.array(simplex), "xatol": 1e-4, "fatol": 1e-5})
        print(f"Nelder-Mead polish: {len(history) - n_de} evaluations ({nm.message})")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    hist = pd.DataFrame(history)
    best = hist.loc[hist["objective"].idxmax()]
    best_m = hp.validate_params_r2({k: float(best[k]) for k in hp.BOUNDS_R2})
    hit = hp.bounds_hit(best_m, hp.BOUNDS_R2, tol=0.02)
    print(f"\nTotal evaluations {len(hist)} (DE {n_de}, NM {len(hist) - n_de}) in {time.time() - t0:.0f} s; best objective "
          f"{best['objective']:.4f} (NSE a {best['NSE_a_march2023_hourly']:.4f}, NSE b {best['NSE_b_feb2024_daily']:.4f}) at evaluation {int(best['eval'])}")
    print("Parameters within 2 % of a bound (of the log range):", hit or "none")
    hist.to_csv(HMS_DIR / "calibration_history_revised2.csv", index=False, float_format="%.5f")
    rows = [{"scope": "parameter", "element": "all", "parameter": k, "start_value": hp.START_R2[k], "calibrated_value": best_m[k],
             "lower_bound": lo, "upper_bound": hi, "unit": "hours" if k == "gw_coef_h" else ("ratio" if k == "r_ratio" else "x start"),
             "bound_hit": hit.get(k, "")} for k, (lo, hi) in hp.BOUNDS_R2.items()]
    pd.DataFrame(rows).to_csv(HMS_DIR / "calibrated_parameters_revised2.csv", index=False, float_format="%.5f")
    print("Calibrated parameters:", {k: round(v, 4) for k, v in best_m.items()})


if __name__ == "__main__":
    main()
