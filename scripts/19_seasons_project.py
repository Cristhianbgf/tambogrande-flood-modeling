"""Build, run and score the seasons project of revision 2 (hec/hms/tambogrande_seasons).

    python scripts/19_seasons_project.py build      # write the project folder (frozen parameters from script 18)
    python scripts/19_seasons_project.py run        # compute every run in one HEC-HMS session, check the logs
    python scripts/19_seasons_project.py evaluate   # metrics, figures

Runs (S = season year; 2023 and 2024 are the calibration seasons, the others the blind seasons of season_inclusion.csv)
  R2_S        revision 2 (Linear Reservoir, spin-up from 1 November of the previous year, November climatology as initial flow)
  R2q05_S, R2q20_S   same with the initial flow x0.5 and x2 (blind seasons only; sensitivity, no recalibration)
  G1_S        grouped revision 1 (``Calibrated`` of the earlier projects: Recession baseflow), start 1 January
  GV1_S       Global_v1 (revision 1), start 1 January
The older models keep their own initial-condition rule: start on 1 January, initial deficit = maximum deficit, initial
baseflow = CAMELS-PE flow of that day (nearest day within 15 days, else January mean, else the November climatology).
The earlier projects hec/hms/tambogrande_2023 and hec/hms/tambogrande_feb2024 are not touched.
Blind daily scores: simulated daily mean (24 hourly stamps) against CAMELS-PE, observed days only, 1 Jan to 30 Apr (or last CAMELS day).
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from tambogrande_flood import dss, hms_project as hp, hms_seasons as hs
from tambogrande_flood.config import FIGURES_DIR, PROCESSED_DIR, REPO_ROOT, load_config, load_event, rel
from tambogrande_flood.hms_eval import resolve_pathname, window_metrics
from tambogrande_flood.hms_run import classify, jython_text, parse_log, run_jython

HMS_DIR = PROCESSED_DIR / "hms"
LOG_DIR = REPO_ROOT / "outputs" / "logs"
PATTERN = "/*/{element}/FLOW/*/1HOUR/RUN:{run}/"
LABEL = {"R2": "revised-2", "R2q05": "revised-2, initial flow x0.5", "R2q20": "revised-2, initial flow x2",
         "G1": "grouped-1", "GV1": "Global_v1"}


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name[:2], REPO_ROOT / "scripts" / name)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def read_mult(path: Path) -> dict[str, float]:
    t = pd.read_csv(path)
    return {r["parameter"]: float(r["calibrated_value"]) for _, r in t[t["scope"].isin(["parameter", "multiplier"])].iterrows()}


def setup():
    cfg = load_config()
    sc = cfg["hms_seasons"]
    inc = pd.read_csv(REPO_ROOT / sc["out_dir"] / "season_inclusion.csv")
    blind = [int(y) for y in inc.loc[inc["included"], "season"]]
    return cfg, sc, blind


def run_table(blind: list[int], cal: list[int]) -> list[dict]:
    rows = []
    for y in blind + cal:
        rows.append({"run": f"R2_S{y}", "model": "R2", "season": y, "control": f"Spinup_S{y}"})
        if y in blind:
            rows += [{"run": f"R2q05_S{y}", "model": "R2q05", "season": y, "control": f"Spinup_S{y}"},
                     {"run": f"R2q20_S{y}", "model": "R2q20", "season": y, "control": f"Spinup_S{y}"}]
        if y in blind or y == 2024:
            rows += [{"run": f"G1_S{y}", "model": "G1", "season": y, "control": f"Jan1_S{y}"},
                     {"run": f"GV1_S{y}", "model": "GV1", "season": y, "control": f"Jan1_S{y}"}]
    return rows


def build() -> None:
    cfg, sc, blind = setup()
    cal = sc["calibration_seasons"]
    s18 = load_script("18_calibrate_revised2.py")
    h = load_event(cfg, "march2023")
    out = REPO_ROOT / sc["out_dir"]
    sub0, reach0, nodes_xy = hp.load_tables(HMS_DIR, cfg["crs"])
    clim = float(pd.read_csv(out / "spinup_initial_flow.csv")["total_m3s"].iloc[0])
    old_q = pd.read_csv(out / "old_model_initial_flow.csv").set_index("season")["initial_flow_m3s"]
    p2 = read_mult(Path(os.environ.get("HMS_R2_PARAMS", HMS_DIR / "calibrated_parameters_revised2.csv")))   # override: smoke tests only
    g1 = read_mult(HMS_DIR / "calibrated_parameters.csv")
    gv1 = read_mult(HMS_DIR / "calibrated_parameters_global_v1.csv")
    g1["init_deficit_frac"] = 1.0                      # older models' blind rule: initial deficit = maximum deficit
    gv1["init_deficit_frac"] = 1.0
    tables = s18.season_tables(sc, hp.with_initial_flow(sub0, clim), blind + cal)
    runs_spec = run_table(blind, cal)
    basins, runs, controls = {}, [], {}
    for rs in runs_spec:
        y, model = rs["season"], rs["model"]
        base = tables[y]["sub"]
        if model in ("R2", "R2q05", "R2q20"):
            f = {"R2": 1.0, "R2q05": 0.5, "R2q20": 2.0}[model]
            s, r = hp.apply_params_r2(hp.with_initial_flow(base, clim * f), reach0, p2)
            descr = f"revision 2, season {y}; initial flow x{f:g}; parameters " + ", ".join(f"{k} {v:.4g}" for k, v in p2.items())
            controls[rs["control"]] = (pd.Timestamp(f"{y - 1}-11-01 00:00"), pd.Timestamp(f"{y}-05-01 00:00"))
        else:
            b2 = hp.with_initial_flow(base, float(old_q[y]))
            if model == "G1":
                s, r = hp.apply_multipliers(b2, reach0, hp.validate_multipliers(g1))
                descr = f"grouped revision 1 ('Calibrated'), season {y}, start 1 January, Recession baseflow"
            else:
                s, r = hp.apply_multipliers_v1(b2, reach0, hp.validate_multipliers_v1(gv1))
                descr = f"Global_v1 (revision 1), season {y}, start 1 January, Recession baseflow"
            controls[rs["control"]] = (pd.Timestamp(f"{y}-01-01 00:00"), pd.Timestamp(f"{y}-05-01 00:00"))
        bn = f"Piura_{model}_S{y}"
        basins[bn] = (y, s, r, descr)
        runs.append({"name": rs["run"], "basin": bn, "met": f"Met_S{y}", "control": rs["control"], "description": descr})
    project_dir = REPO_ROOT / sc["project_dir"]
    if project_dir.resolve().parent != (REPO_ROOT / "hec" / "hms").resolve():
        raise SystemExit("project folder must be inside hec/hms/")
    if project_dir.exists():
        shutil.rmtree(project_dir)
    (project_dir / "maps").mkdir(parents=True)
    shapes = sorted((HMS_DIR / "shp").glob("*"))
    for f in shapes:
        shutil.copy2(f, project_dir / "maps" / f.name)
    inputs = REPO_ROOT / sc["inputs_dss"]
    dss_rel = os.path.relpath(inputs, project_dir).replace("/", "\\")
    s18.write_project(project_dir, cfg, sc, tables, basins, runs, reach0, nodes_xy, controls, dss_rel,
                      [f.name for f in shapes if f.suffix == ".shp"], project_dir.name)
    pd.DataFrame(runs_spec).to_csv(out / "runs.csv", index=False)
    print(f"Wrote {rel(project_dir)}: {len(runs)} runs, {len(basins)} basin models, controls {list(controls)}")


def run() -> None:
    cfg, sc, blind = setup()
    h = load_event(cfg, "march2023")
    project_dir = REPO_ROOT / sc["project_dir"]
    runs = pd.read_csv(REPO_ROOT / sc["out_dir"] / "runs.csv")["run"].tolist()
    for r in runs:
        for suf in (".dss", ".log", ".out"):
            f = project_dir / f"{r}{suf}"
            if f.exists():
                f.unlink()
    code, console = run_jython(Path(h["install_dir"]), jython_text(project_dir / f"{project_dir.name}.hms", runs), timeout_s=4 * 3600)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "hms_console_seasons.log").write_text(console, encoding="utf-8")
    problems, warns = [], set()
    errs, miss, other, _ = classify(parse_log(console))
    problems += errs + miss
    warns |= set(other)
    for r in runs:
        log = project_dir / f"{r}.log"
        if not log.exists():
            problems.append(f"{r}: no log")
            continue
        text = log.read_text(encoding="utf-8", errors="replace")
        (LOG_DIR / f"hms_run_seasons_{r}.log").write_text(text, encoding="utf-8")
        errs, miss, other, _ = classify(parse_log(text))
        problems += [f"{r}: {e}" for e in errs + miss]
        warns |= set(other)
        res = project_dir / f"{r}.dss"
        if not res.exists():
            problems.append(f"{r}: no results file")
            continue
        q = dss.read_regular(res, resolve_pathname(dss.catalog(res), PATTERN, "J_Tambo_Grande", r))[0]
        if q.isna().any() or len(q) < 2000:
            problems.append(f"{r}: result has {len(q)} values, {int(q.isna().sum())} missing")
    print(f"{len(runs)} runs computed; exit code {code}; warnings (not about missing data): {sorted(warns)[:5]}")
    if problems or code != 0:
        print("PROBLEMS:", *problems[:10], sep="\n  ", file=sys.stderr)
        sys.exit(1)


def read_sim(project_dir: Path, run: str) -> pd.Series:
    res = project_dir / f"{run}.dss"
    return dss.read_regular(res, resolve_pathname(dss.catalog(res), PATTERN, "J_Tambo_Grande", run))[0]


def evaluate() -> None:
    cfg, sc, blind = setup()
    cal = sc["calibration_seasons"]
    out = REPO_ROOT / sc["out_dir"]
    project_dir = REPO_ROOT / sc["project_dir"]
    cam = pd.read_csv(REPO_ROOT / sc["camels_daily_csv"], parse_dates=["date"]).set_index("date")["flow_obs_m3s"]
    last = cam.index.max()
    runs = pd.read_csv(out / "runs.csv")
    sims = {r.run: read_sim(project_dir, r.run) for r in runs.itertuples()}
    rows, pairs_all, pairs = [], [], {}
    for r in runs.itertuples():
        y = r.season
        if y in blind:
            w = hs.season_window(y, last)
            a, b = w["score_start"], w["score_end"]
            label = "blind" + (" (extreme El Nino 2017)" if y == sc["extreme_season"] else "")
        elif y == 2024:
            a, b = pd.Timestamp(sc["calibration"]["feb2024_daily"][0]), pd.Timestamp(sc["calibration"]["feb2024_daily"][1])
            label = "used in calibration (revised-2); blind for the older models"
        else:
            continue                                      # March 2023 is scored hourly below
        m, p = hs.daily_scores(sims[r.run], cam, a, b)
        rows.append({"season": y, "model": LABEL[r.model], "model_key": r.model, "label": label, **m})
        pairs[(y, r.model)] = p
        pairs_all.append(p.assign(season=y, model=LABEL[r.model]).reset_index())
    pooled = []
    for mk in LABEL:
        for name, ys in (("pooled blind without 2017", [y for y in blind if y != sc["extreme_season"]]),
                         ("pooled blind with 2017", blind)):
            sel = {y: pairs[(y, mk)] for y in ys if (y, mk) in pairs}
            if len(sel) == len(ys):
                pooled.append({"season": name, "model": LABEL[mk], "model_key": mk, "label": "blind", **hs.pooled_scores(sel)})
    dm = pd.DataFrame(rows + pooled)
    dm.to_csv(out / "season_metrics_daily.csv", index=False, float_format="%.4f")
    pd.concat(pairs_all).to_csv(out / "season_daily_pairs.csv", index=False, float_format="%.4f")

    # hourly: March 2023 (calibration and seen), 2025 secondary (rating curve transferred from 2023)
    hrows = []
    obs23 = pd.read_csv(HMS_DIR / "observed_flow_hourly.csv", parse_dates=["time_local"]).set_index("time_local")["q_m3s"]
    for name, (a, b), lab in (("calibration 8-19 Mar 2023", sc["calibration"]["march2023_hourly"], "used in calibration"),
                              ("seen 20-31 Mar 2023", sc["seen_window"], "seen")):
        hrows.append({"window": name, "model": "revised-2", "label": lab, **window_metrics(sims["R2_S2023"], obs23, a, b)})
    old = pd.read_csv(HMS_DIR / "hms_evaluation_metrics.csv")
    for run_name, lab in (("Calibrated", "grouped-1"), ("Global_v1", "Global_v1")):
        for w, nm in (("calibration", "calibration 8-19 Mar 2023"), ("validation", "seen 20-31 Mar 2023")):
            r = old[(old["run"] == run_name) & (old["window"] == w)].iloc[0].to_dict()
            hrows.append({"window": nm, "model": lab, "label": "older run (own rules, earlier PET), from hms_evaluation_metrics.csv",
                          **{k: r[k] for k in ("n_hours", "NSE", "KGE", "PBIAS_pct", "peak_error_pct", "peak_timing_h")}})
    if 2025 in blind:
        f25 = out / "observed_flow_hourly_2025.csv"
        obs25 = pd.read_csv(f25, parse_dates=["time_local"]).set_index("time_local")["q_m3s"]
        w = hs.season_window(2025, last)
        for mk in ("R2", "G1", "GV1"):
            hrows.append({"window": "2025 hourly vs rating curve transferred from 2023", "model": LABEL[mk],
                          "label": "secondary", **window_metrics(sims[f"{mk}_S2025"], obs25, w["score_start"],
                                                                 w["score_end"] + pd.Timedelta(hours=23))})
    pd.DataFrame(hrows).to_csv(out / "season_metrics_hourly.csv", index=False, float_format="%.4f")
    show = ["season", "model", "n_days", "NSE", "KGE", "PBIAS_pct", "peak_error_pct", "peak_timing_days"]
    print(dm[show].round(2).to_string(index=False))
    print(pd.DataFrame(hrows)[["window", "model", "n_hours", "NSE", "KGE", "PBIAS_pct", "peak_error_pct", "peak_timing_h"]].round(2).to_string(index=False))
    figures(sc, blind, cam, sims, pairs, obs23, project_dir)


def figures(sc, blind, cam, sims, pairs, obs23, project_dir) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    col = {"R2": "#c53030", "G1": "#2b6cb0", "GV1": "#718096"}
    n = len(blind)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharey=False)
    for ax, y in zip(axes.ravel(), blind):
        p = pairs[(y, "R2")]
        ax.plot(p.index, p["obs_m3s"], "ko", ms=3, label="CAMELS-PE daily (observed days)")
        for mk in ("GV1", "G1", "R2"):
            q = pairs[(y, mk)]
            ax.plot(q.index, q["sim_m3s"], "-", color=col[mk], lw=1.2, label=LABEL[mk])
        m = hs.metrics_from_pairs(p)
        ax.set_title(f"{y}{' (extreme El Nino costero)' if y == sc['extreme_season'] else ''}: revised-2 NSE {m['NSE']:.2f}, PBIAS {m['PBIAS_pct']:+.0f} %", fontsize=9)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d-%b"))
        ax.set_ylabel("Q (m3/s)")
        ax.tick_params(labelsize=7)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    h_, l_ = axes.ravel()[0].get_legend_handles_labels()
    axes.ravel()[n].legend(h_, l_, loc="center", fontsize=9)
    fig.suptitle("Blind seasons: daily simulated flow at Tambo Grande against CAMELS-PE (scored on observed days only)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "hms_seasons_blind_daily.png", dpi=150)
    plt.close(fig)
    # March 2023, hourly
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(obs23.index, obs23, "k-", lw=1.1, label="Observed (rating curve, gaps empty)")
    ax.plot(sims["R2_S2023"].loc["2023-03-01":"2023-04-01"], color=col["R2"], lw=1.2, label="revised-2")
    for run, mk in (("Calibrated", "G1"), ("Global_v1", "GV1")):
        f = REPO_ROOT / "hec/hms/tambogrande_2023" / f"{run}.dss"
        if f.exists():
            ax.plot(read_sim(f.parent, run), color=col[mk], lw=0.9, label=LABEL[mk] + " (earlier project)")
    ax.axvspan(pd.Timestamp(sc["calibration"]["march2023_hourly"][0]), pd.Timestamp(sc["calibration"]["march2023_hourly"][1]), color="0.9", zorder=0, label="calibration window")
    ax.set_xlim(pd.Timestamp("2023-03-01"), pd.Timestamp("2023-04-01"))
    ax.set_ylabel("Q (m3/s)")
    ax.set_title("March 2023 at Tambo Grande (8-19 March used in calibration; 20-31 March seen)", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "hms_evaluation_hydrograph.png", dpi=150)
    plt.close(fig)
    # February 2024, daily + hourly rating curve
    fig, ax = plt.subplots(figsize=(11, 4.5))
    a, b = pd.Timestamp("2024-01-15"), pd.Timestamp("2024-03-01")
    ax.plot(cam[a:b].index, cam[a:b], "ko", ms=4, label="CAMELS-PE daily (observed days)")
    for mk in ("GV1", "G1", "R2"):
        s = sims[f"{mk}_S2024"]
        d = s.groupby(s.index.normalize()).mean()
        ax.plot(d[a:b].index + pd.Timedelta(hours=12), d[a:b], "-", color=col[mk], lw=1.2, label=LABEL[mk] + " (daily mean)")
    ax.axvspan(pd.Timestamp("2024-02-01"), pd.Timestamp("2024-03-01"), color="0.92", zorder=0, label="scored (used in calibration)")
    ax.set_ylabel("Q (m3/s)")
    ax.set_title("February 2024 at Tambo Grande: used in calibration of revised-2 (daily CAMELS-PE)", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "hms_evaluation_hydrograph_feb2024.png", dpi=150)
    plt.close(fig)
    print("Figures: hms_seasons_blind_daily.png, hms_evaluation_hydrograph.png, hms_evaluation_hydrograph_feb2024.png")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in ("build", "all"):
        build()
    if stage in ("run", "all"):
        run()
    if stage in ("evaluate", "all"):
        evaluate()
