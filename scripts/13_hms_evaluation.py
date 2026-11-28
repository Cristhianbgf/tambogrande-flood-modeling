"""Evaluate the HEC-HMS runs at Tambo Grande against the observed flow, and check the timing at Nacara.

For each run (default hms.evaluation_runs: Initial, Calibrated, Calibrated_q05, Calibrated_q15) the simulated
hydrograph of the outlet is read from the run's results DSS and compared with
* the hourly flow from the rating curve (data/processed/hms/observed_flow_hourly.csv), on the hours that have an
  observation only, for the calibration and validation windows of config.yml (hms section): NSE, KGE, PBIAS,
  peak error and peak timing; and
* the daily CAMELS-PE flow (daily mean of the hourly simulation vs the observed daily mean, volumes).
Timing upstream: the simulated flow peaks at the Nacara junction against the observed level peaks at Puente Nacara.

    python scripts/13_hms_evaluation.py                   # all runs
    python scripts/13_hms_evaluation.py --runs Calibrated # one run

Outputs: data/processed/hms/hms_evaluation_metrics.csv, hms_evaluation_daily.csv, hms_nacara_timing.csv and
outputs/figures/hms_evaluation_hydrograph.png, hms_nacara_timing.png. Stops with a message if a results DSS is
missing or the pathname pattern does not match exactly one record.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from tambogrande_flood import dss
from tambogrande_flood.config import FIGURES_DIR, PROCESSED_DIR, REPO_ROOT, load_config, load_event
from tambogrande_flood.hms_eval import evaluate, peak_timing_table, resolve_pathname


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--event", default=None, help="event key of config.yml hms.events (default: march2023)")
    ap.add_argument("--runs", nargs="*", help="run names (default: hms.evaluation_runs)")
    ap.add_argument("--results-dss", help="results DSS file (only with one run; default: hms.results_dss)")
    ap.add_argument("--pathname", help="pathname glob (default: hms.results_pathname)")
    ap.add_argument("--element", help="HMS element name (default: hms.results_element)")
    ap.add_argument("--obs-hourly", help="observed hourly CSV (default: hms/observed_flow_hourly.csv)")
    ap.add_argument("--obs-daily", help="observed daily CSV (default: hms/observed_flow_daily_camels.csv)")
    ap.add_argument("--out-dir", help="folder for the CSV outputs (default: data/processed/hms)")
    ap.add_argument("--fig-dir", help="folder for the figures (default: outputs/figures)")
    ap.add_argument("--skip-nacara", action="store_true", help="skip the Nacara timing check")
    return ap.parse_args()


def read_flow(res_path: Path, pattern: str, element: str, run: str) -> pd.Series:
    if not res_path.exists():
        sys.exit(f"Results file not found: {res_path}\nRun scripts/14_build_hms_project.py and scripts/15_run_hms.py first.")
    try:
        pathname = resolve_pathname(dss.catalog(res_path), pattern, element, run)
    except ValueError as exc:
        sys.exit(f"Cannot find the simulated flow in {res_path}: {exc}")
    sim, units, _ = dss.read_regular(res_path, pathname)
    if units.upper().replace("**", "").replace(" ", "") not in ("M3/S", "CMS"):
        sys.exit(f"Unexpected units {units!r} in {pathname}; expected M3/S")
    return sim


def main() -> None:
    args = parse_args()
    cfg = load_config()
    h = load_event(cfg, args.event)
    tag = "" if h["event"] == "march2023" else "_" + h["event"]
    ev_dir = REPO_ROOT / h["out_dir"]
    element = args.element or h["results_element"]
    runs = args.runs or list(h["evaluation_runs"])
    if args.results_dss and len(runs) != 1:
        sys.exit("--results-dss needs exactly one run (--runs NAME)")
    pattern = args.pathname or h["results_pathname"]
    sims, nacara = {}, {}
    for run in runs:
        path = Path(args.results_dss) if args.results_dss else REPO_ROOT / h["results_dss"].format(run=run)
        sims[run] = read_flow(path, pattern, element, run)
        print(f"{run}: {len(sims[run])} values, {sims[run].index[0]} to {sims[run].index[-1]}")
        if not args.skip_nacara:
            nacara[run] = read_flow(path, pattern, h["nacara_element"], run)

    hourly = pd.read_csv(Path(args.obs_hourly) if args.obs_hourly else ev_dir / "observed_flow_hourly.csv",
                         parse_dates=["time_local"]).set_index("time_local")
    obs_h = hourly["q_m3s"]
    daily = pd.read_csv(Path(args.obs_daily) if args.obs_daily else ev_dir / "observed_flow_daily_camels.csv",
                        parse_dates=["date"]).set_index("date")["flow_obs_m3s"]
    windows = {k: tuple(v) for k, v in h["windows"].items()}
    mets, dts = [], []
    for run, sim in sims.items():
        m, d = evaluate(sim, obs_h, daily, windows)
        m.insert(0, "run", run)
        d.insert(0, "run", run)
        mets.append(m)
        dts.append(d.reset_index())
    metrics, dtab = pd.concat(mets, ignore_index=True), pd.concat(dts, ignore_index=True)

    out_dir = Path(args.out_dir) if args.out_dir else ev_dir
    fig_dir = Path(args.fig_dir) if args.fig_dir else FIGURES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out_dir / "hms_evaluation_metrics.csv", index=False, float_format="%.4f")
    dtab.to_csv(out_dir / "hms_evaluation_daily.csv", index=False, float_format="%.4f")
    show = metrics[["run", "window", "n_hours", "NSE", "KGE", "PBIAS_pct", "peak_obs_m3s", "peak_sim_m3s",
                    "peak_error_pct", "peak_timing_h", "daily_volume_error_pct"]]
    print(show.round(3).to_string(index=False))

    # ---- hydrograph figure
    fig, ax = plt.subplots(figsize=(11, 4.8))
    labels = {"calibration": "calibration window", "validation": "20-31 Mar: seen before revision (not blind)",
              "blind_feb2024": "blind validation window"}
    colours = {"calibration": "#fef3c7", "validation": "#dbeafe", "blind_feb2024": "#d9f2e3"}
    for name, (a, b) in windows.items():
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b) + (pd.Timedelta(hours=1) if name != "calibration" else pd.Timedelta(0)),
                   color=colours.get(name, "#eeeeee"), label=labels.get(name, name))
    if {"Calibrated_q05", "Calibrated_q15"} <= set(sims):
        both = pd.concat([sims["Calibrated_q05"], sims["Calibrated_q15"]], axis=1)
        ax.fill_between(both.index, both.min(axis=1), both.max(axis=1), color="#2b6cb0", alpha=0.25, lw=0,
                        label="Calibrated, initial baseflow x0.5 to x1.5")
    if "Initial" in sims:
        ax.plot(sims["Initial"].index, sims["Initial"], color="#718096", lw=1.1, ls="--", label="Initial parameters")
    if "Global_v1" in sims:
        ax.plot(sims["Global_v1"].index, sims["Global_v1"], color="#dd8a1a", lw=1.2, ls="-.", label="Global multipliers (revision 1)")
    if "Calibrated" in sims:
        ax.plot(sims["Calibrated"].index, sims["Calibrated"], color="#2b6cb0", lw=1.5, label="Calibrated groups (revision 2)")
    ax.plot(obs_h.index, obs_h.values, color="k", lw=1.0, label="Observed (rating curve)")
    if "extrapolated" in hourly:
        ext = hourly["extrapolated"].astype(bool) & obs_h.notna()
        ax.scatter(obs_h.index[ext], obs_h[ext], s=6, color="#c53030", zorder=4, label="Observed, extrapolated")
    first = dtab[dtab["run"] == runs[0]]
    ax.scatter(pd.to_datetime(first["date"]) + pd.Timedelta(hours=12), first["obs_m3s"], s=14, color="#2f855a",
               zorder=3, label="CAMELS-PE daily mean")
    ax.set_ylabel("Q at Tambo Grande (m3/s)")
    ax.set_xlabel("Local time (UTC-5), " + h["start"][:7] + " to " + h["end"][:7])
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d-%b"))
    short = {"calibration": "cal", "validation": "seen 20-31 Mar", "blind_feb2024": "blind Feb 2024"}
    if h["event"] != "march2023":                                      # zoom on the scored window
        w0, w1 = [pd.Timestamp(x) for x in list(windows.values())[0]]
        ax.set_xlim(w0 - pd.Timedelta(days=1), w1 + pd.Timedelta(days=1))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
        ax.set_ylim(top=1.15 * max(float(obs_h.max()), float(sims["Calibrated"].loc[w0:w1].max()) if "Calibrated" in sims else 0,
                                    float(sims["Global_v1"].loc[w0:w1].max()) if "Global_v1" in sims else 0))
    lines = []
    for run in ("Initial", "Global_v1", "Calibrated"):
        if run in sims:
            r = metrics[metrics["run"] == run].set_index("window")
            lines.append(f"{run}: NSE " + " / ".join(f"{short.get(w, w)} {r.loc[w, 'NSE']:.2f}" for w in windows))
    ax.set_title(f"{element}   " + "   ".join(lines), fontsize=9)
    ax.legend(fontsize=7.5, ncol=3, loc="upper right")
    fig.tight_layout()
    fig.savefig(fig_dir / f"hms_evaluation_hydrograph{tag}.png", dpi=150)
    plt.close(fig)

    # ---- timing at Nacara
    if nacara:
        sen = pd.read_csv(REPO_ROOT / h["level_hourly_csv"], dtype={"station_id": str}, parse_dates=["time_local"])
        lvl = sen[(sen["station_id"] == h["nacara_station"]) & (sen["variable"] == "N_NIVELAGUA")].set_index("time_local")["value"]
        lvl = lvl[~lvl.index.duplicated()]
        lvl = lvl[(lvl.index >= pd.Timestamp(h["start"])) & (lvl.index < pd.Timestamp(h["end"]))]
        tabs = []
        for run, q in nacara.items():
            t = peak_timing_table(q, lvl)
            t.insert(0, "run", run)
            tabs.append(t)
        timing = pd.concat(tabs, ignore_index=True)
        timing.to_csv(out_dir / "hms_nacara_timing.csv", index=False, float_format="%.3f")
        print("\nPeak timing at Nacara (simulated flow at J_Nacara minus observed level peak at Puente Nacara):")
        print(timing.to_string(index=False))
        ref = "Calibrated" if "Calibrated" in nacara else runs[0]
        fig, ax = plt.subplots(figsize=(11, 3.6))
        ax.plot(lvl.index, lvl.values, color="k", lw=1.0, label="Observed level, Puente Nacara (m)")
        ax.set_ylabel("Level (m)")
        ax2 = ax.twinx()
        ax2.plot(nacara[ref].index, nacara[ref].values, color="#2b6cb0", lw=1.3, label=f"Simulated flow J_Nacara, {ref}")
        ax2.set_ylabel("Q (m3/s)")
        tt = timing[timing["run"] == ref]
        ax.scatter(tt["obs_peak_time"], tt["obs_level_m"], color="k", zorder=5)
        ax2.scatter(tt["sim_peak_time"], tt["sim_peak_m3s"], color="#2b6cb0", zorder=5)
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d-%b"))
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
        fig.tight_layout()
        fig.savefig(fig_dir / f"hms_nacara_timing{tag}.png", dpi=150)
        plt.close(fig)
    print(f"\nWrote metrics, daily and timing CSVs in {out_dir} and figures in {fig_dir}")


if __name__ == "__main__":
    main()
