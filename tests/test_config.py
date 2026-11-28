"""Sanity checks of config.yml and the study-area geometry helpers."""
import re

from pyproj import Transformer

from tambogrande_flood.config import REPO_ROOT, domain_bounds_lonlat, domain_bounds_utm, load_config


def test_config_keys_and_values():
    cfg = load_config()
    assert cfg["crs"] == "EPSG:32717"
    d = cfg["model_domain"]
    assert d["west"] < d["east"] and d["south"] < d["north"]
    assert d["west"] < cfg["outlet"]["lon"] < d["east"]
    assert d["south"] < cfg["outlet"]["lat"] < d["north"]
    assert cfg["event"]["start"] < cfg["event"]["peak_reported"] < cfg["event"]["end"]
    pre_end = cfg["sentinel1"]["pre_event"][1]
    assert all(pre_end < day for day in cfg["sentinel1"]["post_event_dates"])


def test_buffered_bounds_contain_domain():
    cfg = load_config()
    xmin, ymin, xmax, ymax = domain_bounds_utm(cfg)
    assert (xmin % 30, ymin % 30, xmax % 30, ymax % 30) == (0, 0, 0, 0)
    west, south, east, north = domain_bounds_lonlat(cfg)
    d = cfg["model_domain"]
    assert west < d["west"] and east > d["east"] and south < d["south"] and north > d["north"]
    tr = Transformer.from_crs("EPSG:4326", cfg["crs"], always_xy=True)
    x, y = tr.transform(d["east"], d["north"])
    assert xmin < x < xmax and ymin < y < ymax


PUBLISHED_TEXT = ("*.yml", "*.yaml", "*.py", "*.md", "*.sh", "*.ps1", "*.txt", "*.log", "*.ini", "*.cfg", "*.json")
PUBLISHED_DIRS = ("scripts", "src", "tests", "docs", "outputs/logs/before_rain_range_qc")
LOCAL_ONLY = {"ESTADO.md"}   # ignored by git (personal working notes)


def published_text_files():
    files = [p for pat in PUBLISHED_TEXT for p in REPO_ROOT.glob(pat) if p.name not in LOCAL_ONLY]
    for d in PUBLISHED_DIRS:
        files += [p for pat in PUBLISHED_TEXT for p in (REPO_ROOT / d).rglob(pat)]
    return sorted(set(files))


def test_no_project_id_or_personal_paths_in_repo():
    """The Earth Engine project must come from the environment, and no personal path or address may be tracked."""
    bad = [re.compile(r"my-project-\d+"), re.compile(r"[A-Za-z]:[\\/]Users[\\/]", re.I),
           re.compile(r"CRISTH[~]1", re.I), re.compile(r"@gmail\.com", re.I)]
    files = published_text_files()
    assert len(files) > 30
    for path in files:
        text = path.read_text(encoding="utf-8", errors="replace")
        for pat in bad:
            assert not pat.search(text), f"{path.relative_to(REPO_ROOT)} matches {pat.pattern}"
