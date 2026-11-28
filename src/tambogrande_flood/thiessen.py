"""Hourly Thiessen (Voronoi) areal rainfall that only uses the stations reporting in each hour.

For every hour the Voronoi polygons are rebuilt from the stations that have a reading (zero rain counts
as a reading, a missing value does not), clipped to the study area and intersected with each subbasin.
The weights of a subbasin therefore always add up to 1, and nothing is filled in. If no station reports
in an hour, the areal value of that hour is NaN.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import MultiPoint, Point
from shapely.geometry.base import BaseGeometry


def thiessen_cells(xy: dict[str, tuple[float, float]], domain: BaseGeometry) -> dict[str, BaseGeometry]:
    """Voronoi cell of every station, clipped to ``domain``. Coordinates in a projected CRS."""
    ids = list(xy)
    if not ids:
        return {}
    if len(ids) == 1:
        return {ids[0]: domain}
    pts = [Point(*xy[i]) for i in ids]
    vor = shapely.voronoi_polygons(MultiPoint(pts), extend_to=domain.buffer(1e5))
    cells = {}
    for i, p in zip(ids, pts):
        for poly in vor.geoms:
            if poly.contains(p):
                cells[i] = poly.intersection(domain)
                break
    return cells


def thiessen_weights(xy: dict[str, tuple[float, float]], polygons: dict[str, BaseGeometry],
                     domain: BaseGeometry) -> pd.DataFrame:
    """Area fraction of each subbasin (rows) covered by the Thiessen cell of each station (columns)."""
    cells = thiessen_cells(xy, domain)
    w = pd.DataFrame(0.0, index=list(polygons), columns=list(xy))
    for name, poly in polygons.items():
        for sid, cell in cells.items():
            w.loc[name, sid] = poly.intersection(cell).area / poly.area
    return w


def hourly_areal_rain(rain: pd.DataFrame, xy: dict[str, tuple[float, float]],
                      polygons: dict[str, BaseGeometry], domain: BaseGeometry
                      ) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Areal rainfall per subbasin and hour.

    ``rain``: rows = hours, columns = station ids, NaN = no reading.
    Returns (areal depth per subbasin, number of stations used each hour, weights averaged over the hours
    with data, one row per subbasin and one column per station). The weights are recomputed for every
    distinct set of reporting stations.
    """
    cols = list(xy)
    cache: dict[tuple, pd.DataFrame] = {}
    out = pd.DataFrame(np.nan, index=rain.index, columns=list(polygons))
    n_used = pd.Series(0, index=rain.index, dtype=int)
    vals = rain[cols].to_numpy(float)
    wsum = pd.DataFrame(0.0, index=list(polygons), columns=cols)
    n_hours = 0
    for k in range(len(rain)):
        ok = ~np.isnan(vals[k])
        n_used.iloc[k] = int(ok.sum())
        if not ok.any():
            continue
        key = tuple(np.flatnonzero(ok))
        if key not in cache:
            cache[key] = thiessen_weights({cols[j]: xy[cols[j]] for j in key}, polygons, domain)
        w = cache[key]
        out.iloc[k] = w.to_numpy() @ vals[k][list(key)]
        wsum[w.columns] += w
        n_hours += 1
    return out, n_used, wsum / max(n_hours, 1)


def mask_constant_runs(rain: pd.DataFrame, min_run: int = 6) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Set to NaN every run of at least ``min_run`` consecutive identical non-zero hourly values.

    A sensor stuck on one non-zero reading is not rain. Zero runs (dry spells) and runs broken by a missing
    hour are left alone. Returns the masked frame and a table (station, start, hours, value) of the runs.
    """
    out = rain.copy()
    rows = []
    for col in rain.columns:
        s = rain[col]
        grp = (s != s.shift()).cumsum()
        for _, seg in s.groupby(grp):
            v = seg.iloc[0]
            if len(seg) >= min_run and pd.notna(v) and v != 0:
                out.loc[seg.index, col] = np.nan
                rows.append({"station_id": col, "start": seg.index[0], "hours": len(seg), "value_mm": v})
    return out, pd.DataFrame(rows, columns=["station_id", "start", "hours", "value_mm"])


# Hourly rain outside [0, RAIN_MAX_MM_H] is not a physical reading (negative values and missing-data codes such as
# -11114.5 or 6784 appear in the SENAMHI feed). 100 mm/h is above every plausible hourly total in the 2015-2025 record
# (largest kept value 78 mm/h) and far below the codes, so any bound between those two gives the same result.
RAIN_MAX_MM_H = 100.0


def mask_out_of_range(rain: pd.DataFrame, upper: float = RAIN_MAX_MM_H) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Set to NaN every hourly value below 0 or above ``upper``; return the masked frame and a table of them."""
    bad = (rain < 0) | (rain > upper)
    rows = [{"station_id": c, "time": t, "value_mm": rain.at[t, c]} for c in rain.columns for t in rain.index[bad[c]]]
    return rain.mask(bad), pd.DataFrame(rows, columns=["station_id", "time", "value_mm"])
