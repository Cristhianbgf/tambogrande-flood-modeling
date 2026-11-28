"""Small helper that records every generated file in data/raw/MANIFEST.json."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .config import RAW_DIR, rel

MANIFEST_PATH = RAW_DIR / "MANIFEST.json"


def register(path: Path, dataset: str, dates: str, resolution: str, script: str,
             notes: str = "") -> None:
    """Add or replace the manifest entry for ``path`` (keyed by repo-relative path)."""
    entries = {}
    if MANIFEST_PATH.exists():
        entries = {e["file"]: e for e in json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))}
    key = rel(path)
    entries[key] = {
        "file": key,
        "dataset": dataset,
        "dates": dates,
        "resolution": resolution,
        "script": script,
        "notes": notes,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(sorted(entries.values(), key=lambda e: e["file"]), indent=2),
                             encoding="utf-8")
