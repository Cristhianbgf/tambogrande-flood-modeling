"""Configuration loading and study-area geometry helpers."""
from __future__ import annotations

import math
from pathlib import Path

import yaml
from pyproj import Transformer

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "config.yml"
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
FIGURES_DIR = REPO_ROOT / "outputs" / "figures"

BUFFER_M = 2000.0  # buffer added around the model domain for every raster


def load_config(path: Path | str = CONFIG_PATH) -> dict:
    """Read config.yml and check that the required keys are present."""
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    for key in ("crs", "outlet", "model_domain", "event", "sentinel1"):
        if key not in cfg:
            raise KeyError(f"config.yml is missing the '{key}' section")
    for key in ("west", "south", "east", "north"):
        if key not in cfg["model_domain"]:
            raise KeyError(f"model_domain.{key} missing in config.yml")
    return cfg


def rel(path: Path | str) -> str:
    """Path relative to the repo root, with forward slashes (for manifests and logs)."""
    return Path(path).resolve().relative_to(REPO_ROOT).as_posix()


def domain_bounds_utm(cfg: dict, buffer_m: float = BUFFER_M, snap_m: float = 30.0):
    """Bounding box (xmin, ymin, xmax, ymax) of the domain in config.crs plus a buffer.

    The box is expanded outwards to a multiple of ``snap_m`` so that grids of
    10 m and 30 m share the same corners.
    """
    d = cfg["model_domain"]
    tr = Transformer.from_crs("EPSG:4326", cfg["crs"], always_xy=True)
    xs, ys = [], []
    for lon in (d["west"], d["east"]):
        for lat in (d["south"], d["north"]):
            x, y = tr.transform(lon, lat)
            xs.append(x)
            ys.append(y)
    xmin = math.floor((min(xs) - buffer_m) / snap_m) * snap_m
    ymin = math.floor((min(ys) - buffer_m) / snap_m) * snap_m
    xmax = math.ceil((max(xs) + buffer_m) / snap_m) * snap_m
    ymax = math.ceil((max(ys) + buffer_m) / snap_m) * snap_m
    return xmin, ymin, xmax, ymax


def domain_bounds_lonlat(cfg: dict, buffer_m: float = BUFFER_M):
    """Lon/lat bounding box of the buffered domain (west, south, east, north)."""
    xmin, ymin, xmax, ymax = domain_bounds_utm(cfg, buffer_m)
    tr = Transformer.from_crs(cfg["crs"], "EPSG:4326", always_xy=True)
    pts = [tr.transform(x, y) for x in (xmin, xmax) for y in (ymin, ymax)]
    lons, lats = zip(*pts)
    return min(lons), min(lats), max(lons), max(lats)


def mmd_to_m3s(mm_per_day, area_km2: float):
    """Convert a depth over a basin (mm/day) to a discharge (m3/s): Q = mm/d * A / 86.4."""
    return mm_per_day * area_km2 / 86.4


DEFAULT_EVENT = "march2023"


def load_event(cfg: dict, event: str | None = None) -> dict:
    """The ``hms`` section for one event: the shared keys with the event's overrides applied.

    ``hms`` holds the defaults (the March 2023 calibration event). ``hms.events.<key>`` lists only what differs
    (window, rain and level source, output folders, project folder, warm-up rule). The result has the keys
    ``event``, ``project_name`` (last part of ``project_dir``) and ``windows`` (scored windows by name).
    """
    h = {k: v for k, v in cfg["hms"].items() if k != "events"}
    key = event or DEFAULT_EVENT
    events = cfg["hms"].get("events", {})
    if key != DEFAULT_EVENT:
        if key not in events:
            raise KeyError(f"Unknown event {key!r}; hms.events has {sorted(events)} (default {DEFAULT_EVENT})")
        h.update(events[key])
    h["event"] = key
    h["project_name"] = Path(h["project_dir"]).name
    if "windows" not in h:
        h["windows"] = {"calibration": h["calibration"], "validation": h["validation"]}
    h.setdefault("rain_hourly_csv", "data/processed/senamhi_hourly.csv")
    h.setdefault("level_hourly_csv", "data/processed/senamhi_hourly.csv")
    h.setdefault("flow_from_level", False)
    h.setdefault("imerg_compare", True)
    h.setdefault("pet_months", ["2023-03"])
    return h
