"""Run HEC-HMS 4.14 in batch (Jython scripting) and read its run logs."""
from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

LOG_LINE = re.compile(r"^(NOTE|WARNING|ERROR)\s+(\d+):\s+(.*)$")
# Warnings that mean an input is missing or unusable; the run is treated as failed.
MISSING_DATA = re.compile(r"missing|no data|not found|cannot find|could not|unable to|not defined|undefined|"
                          r"not available|does not exist|no values|outside the|gap", re.I)


class HmsError(RuntimeError):
    """HEC-HMS reported an error, or a warning about missing data."""


def parse_log(text: str) -> list[tuple[str, str, str]]:
    """(level, message code, message) for each NOTE / WARNING / ERROR line of an HMS log."""
    out = []
    for line in text.splitlines():
        m = LOG_LINE.match(line.strip())
        if m:
            out.append((m.group(1), m.group(2), m.group(3)))
    return out


# Known and intended: the observed hourly flow keeps its 77 internal gaps as missing values (script 12), and HMS
# only uses it for the display and the objective. The same message for a precipitation gage would be an error.
EXPECTED = (re.compile(r'Observed Discharge gage "Q_Tambo_Grande" at element "J_Tambo_Grande" has some missing data'),)


def classify(entries: list[tuple[str, str, str]], expected=EXPECTED) -> tuple[list[str], list[str], list[str], list[str]]:
    """Split log entries into (errors, missing-data warnings, other warnings, expected warnings), as 'LEVEL CODE: message'."""
    errors, missing, other, known = [], [], [], []
    for level, code, msg in entries:
        text = f"{level} {code}: {msg}"
        if level == "ERROR":
            errors.append(text)
        elif level == "WARNING":
            if any(p.search(msg) for p in expected):
                known.append(text)
            else:
                (missing if MISSING_DATA.search(msg) else other).append(text)
    return errors, missing, other, known


def jython_text(project_hms: Path, runs: list[str]) -> str:
    """Script for ``HEC-HMS.cmd -s``: open the project, compute the runs in order, shut the engine down."""
    path = str(project_hms).replace("\\", "/")
    run_lines = "\n".join(f'    p.computeRun("{r}")' for r in runs)
    return (f'from hms.model import Project\nfrom hms import Hms\n'
            f'p = Project.open("{path}")\ntry:\n{run_lines}\nfinally:\n    p.close()\n    Hms.shutdownEngine()\n')


def run_jython(install_dir: Path, script_text: str, timeout_s: int = 1800) -> tuple[int, str]:
    """Run a Jython script in HEC-HMS. Returns (exit code, console text).

    HEC-HMS.cmd starts ``jre\\bin\\java`` relative to its own folder, so the process starts there.
    The script goes into a temporary folder because HMS resolves relative script paths against that folder.
    """
    cmd = install_dir / "HEC-HMS.cmd"
    if not cmd.exists():
        raise FileNotFoundError(f"HEC-HMS launcher not found: {cmd} (set hms.install_dir in config.yml)")
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "hms_batch.py"
        script.write_text(script_text, encoding="utf-8")
        res = subprocess.run(["cmd", "/c", str(cmd), "-s", str(script)], cwd=install_dir, capture_output=True,
                             text=True, encoding="cp1252", errors="replace", timeout=timeout_s)
    lines = [ln for ln in (res.stdout + "\n" + res.stderr).splitlines()
             if ln.strip() and not re.match(r"^[A-Za-z]:\\.*>", ln)]
    return res.returncode, "\n".join(lines)
