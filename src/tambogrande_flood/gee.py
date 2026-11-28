"""Earth Engine helpers: initialisation and direct GeoTIFF download."""
from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path

import ee
import requests

from .config import domain_bounds_utm


def init_ee() -> None:
    """Initialise Earth Engine; the project ID comes from the EE_PROJECT variable."""
    project = os.environ.get("EE_PROJECT")
    if not project:
        raise RuntimeError("Set the EE_PROJECT environment variable to your Earth Engine project.")
    ee.Initialize(project=project)


def region_utm(cfg: dict, buffer_m: float = 2000.0) -> ee.Geometry:
    xmin, ymin, xmax, ymax = domain_bounds_utm(cfg, buffer_m)
    return ee.Geometry.Rectangle([xmin, ymin, xmax, ymax], cfg["crs"], geodesic=False)


def download_image(image: ee.Image, out_path: Path, cfg: dict, scale: float,
                   buffer_m: float = 2000.0, band_names: list[str] | None = None) -> Path:
    """Download ``image`` as GeoTIFF in config.crs over domain + buffer at ``scale`` metres.

    Single-band images come back as a bare GeoTIFF, multi-band ones as a zip
    with one TIFF per band; the latter is not supported here (stack on disk instead).
    """
    xmin, ymin, xmax, ymax = domain_bounds_utm(cfg, buffer_m)
    if band_names:
        image = image.select(band_names)
    params = {
        "region": ee.Geometry.Rectangle([xmin, ymin, xmax, ymax], cfg["crs"], geodesic=False),
        "crs": cfg["crs"],
        "crs_transform": [scale, 0, xmin, 0, -scale, ymax],
        "format": "GEO_TIFF",
    }
    url = image.getDownloadURL(params)
    resp = requests.get(url, timeout=600)
    resp.raise_for_status()
    content = resp.content
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if content[:2] == b"PK":
        raise RuntimeError("Multi-band download returned a zip; request one band at a time.")
    out_path.write_bytes(content)
    return out_path
