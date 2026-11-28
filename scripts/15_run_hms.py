"""Run the runs of the HEC-HMS project hec/hms/tambogrande_2023/ in batch and check the logs.

HEC-HMS 4.14 is started with its Jython scripting interface (HEC-HMS.cmd -s) with a script that opens the project
and computes the runs in order. The run logs and the console output are copied to outputs/logs/.

The script exits with an error when
* HMS prints an ERROR line (console or run log),
* a run log has a WARNING about missing or unusable data (except the known one: the observed outlet flow keeps
  its gaps as missing values, which HMS reports as a warning for the observed discharge gage), or
* a run does not leave its results DSS with the outlet and Nacara FLOW records over the whole control window.
Other warnings are printed and kept in the log copy.

    python scripts/15_run_hms.py                     # all runs of the project
    python scripts/15_run_hms.py --runs Initial      # selected runs
"""
from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from tambogrande_flood import dss, hms_project as hp
from tambogrande_flood.config import REPO_ROOT, load_config, load_event, rel
from tambogrande_flood.hms_eval import resolve_pathname
from tambogrande_flood.hms_run import classify, jython_text, parse_log, run_jython

LOG_DIR = REPO_ROOT / "outputs" / "logs"


def runs_in_project(project_dir: Path) -> list[str]:
    run_file = project_dir / f"{project_dir.name}.run"
    if not run_file.exists():
        sys.exit(f"{run_file} not found: run scripts/14_build_hms_project.py first")
    return re.findall(r"^Run: (.+)$", run_file.read_text(encoding="utf-8"), flags=re.M)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", nargs="*", help="run names (default: every run of the project)")
    ap.add_argument("--event", default=None, help="event key of config.yml hms.events (default: march2023)")
    ap.add_argument("--project-dir", help="HMS project folder (default: hms.project_dir of the event)")
    args = ap.parse_args()
    cfg = load_config()
    h = load_event(cfg, args.event)
    tag = "" if h["event"] == "march2023" else f"_{h['event']}"       # log file names of the other events
    project_dir = Path(args.project_dir) if args.project_dir else REPO_ROOT / h["project_dir"]
    runs = args.runs or runs_in_project(project_dir)
    known = runs_in_project(project_dir)
    bad = [r for r in runs if r not in known]
    if bad:
        sys.exit(f"Runs not in the project: {bad}; the project has {known}")
    project_hms = project_dir / f"{project_dir.name}.hms"
    install = Path(h["install_dir"])
    expected_n = int((pd.Timestamp(h["end"]) - pd.Timestamp(h["start"])) / pd.Timedelta(hours=h["step_h"])) + 1

    for r in runs:                       # start from scratch: no results or logs from an earlier compute
        for suffix in (".dss", ".log", ".out"):
            f = project_dir / f"{r}{suffix}"
            if f.exists():
                f.unlink()
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    code, console = run_jython(install, jython_text(project_hms, runs))
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / f"hms_console{tag}.log").write_text(
        f"HEC-HMS 4.14 batch run {stamp}; project {rel(project_hms)}; runs {runs}; exit code {code}\n{console}\n",
        encoding="utf-8")

    problems: list[str] = []
    warnings: list[str] = []
    expected_w: list[str] = []
    errs, miss, other, known = classify(parse_log(console))
    problems += [f"console: {e}" for e in errs + miss]
    warnings += [f"console: {w}" for w in other]
    expected_w += [f"console: {w}" for w in known]
    if code != 0:
        problems.append(f"HEC-HMS exited with code {code} (see outputs/logs/hms_console{tag}.log)")
    for r in runs:
        log = project_dir / f"{r}.log"
        if not log.exists():
            problems.append(f"{r}: no run log {rel(log)}")
            continue
        text = log.read_text(encoding="utf-8", errors="replace")
        (LOG_DIR / f"hms_run{tag}_{r}.log").write_text(text, encoding="utf-8")
        errs, miss, other, known = classify(parse_log(text))
        problems += [f"{r}: {e}" for e in errs + miss]
        warnings += [f"{r}: {w}" for w in other]
        expected_w += [f"{r}: {w}" for w in known]
        res = project_dir / f"{r}.dss"
        if not res.exists():
            problems.append(f"{r}: results file {rel(res)} was not written")
            continue
        cat = dss.catalog(res)
        for element in (h["results_element"], hp.NACARA_JUNCTION):
            try:
                pn = resolve_pathname(cat, h["results_pathname"], element, r)
            except ValueError as exc:
                problems.append(f"{r}: {element}: {exc}")
                continue
            q, units, _ = dss.read_regular(res, pn)
            if len(q) != expected_n or q.isna().any():
                problems.append(f"{r}: {element} has {len(q)} values ({int(q.isna().sum())} missing), expected {expected_n}")
            else:
                print(f"{r:15s} {element:15s} {len(q)} values, peak {q.max():8.1f} {units} at {q.idxmax():%d-%b %H:%M}")
    print(f"\nLogs copied to {rel(LOG_DIR)}/ (hms_console{tag}.log, hms_run{tag}_<run>.log)")
    if expected_w:
        print("HMS warnings that are expected (observed flow has gaps by design, see hms_run.EXPECTED):")
        for w in sorted(set(expected_w)):
            print("  " + w)
    if warnings:
        print("HMS warnings (not about missing data):")
        for w in sorted(set(warnings)):
            print("  " + w)
    elif not expected_w:
        print("HMS warnings: none")
    if problems:
        print("\nPROBLEMS:", file=sys.stderr)
        for p in problems:
            print("  " + p, file=sys.stderr)
        sys.exit(1)
    print("All runs computed without errors.")


if __name__ == "__main__":
    main()
