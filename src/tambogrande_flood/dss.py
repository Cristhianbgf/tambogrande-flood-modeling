"""Read and write regular time series in HEC-DSS files with the ``hecdss`` package (USACE).

Missing values are stored with the DSS undefined value, which HEC-HMS reads as missing.
"""
from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

DSS_UNDEFINED = -340282346638528859811704183484516925440.0


def _open(path):
    from hecdss import HecDss
    return HecDss(str(path))


def write_regular(path: Path, pathname: str, times: pd.DatetimeIndex, values, units: str,
                  data_type: str, interval: str = "1HOUR") -> None:
    """Write one regular series. ``times`` are the stamps of the values (period end for PER-CUM)."""
    from hecdss import RegularTimeSeries
    arr = np.asarray(values, dtype=float)
    arr = np.where(np.isnan(arr), DSS_UNDEFINED, arr)
    t = [pd.Timestamp(x).to_pydatetime() for x in times]
    ts = RegularTimeSeries.create(arr, times=t, units=units, data_type=data_type, interval=interval,
                                  start_date=t[0], path=pathname)
    dss = _open(path)
    try:
        status = dss.put(ts)
    finally:
        dss.close()
    if status != 0:
        raise RuntimeError(f"hecdss put returned {status} for {pathname}")


def read_regular(path: Path, pathname: str, start: datetime | None = None,
                 end: datetime | None = None) -> tuple[pd.Series, str, str]:
    """Read one regular series as (Series indexed by time with NaN for missing, units, data type)."""
    if not Path(path).exists():
        raise FileNotFoundError(f"DSS file not found: {path}")
    dss = _open(path)
    try:
        rec = dss.get(pathname, start, end) if start and end else dss.get(pathname)
    finally:
        dss.close()
    if rec is None or rec.values is None or len(rec.values) == 0:
        raise KeyError(f"No data for {pathname} in {path}")
    vals = np.array(rec.values, dtype=float)
    vals[vals <= DSS_UNDEFINED * 0.99] = np.nan
    return pd.Series(vals, index=pd.DatetimeIndex(rec.times)), rec.units, rec.data_type


def catalog(path: Path) -> list[str]:
    """All pathnames of a DSS file."""
    if not Path(path).exists():
        raise FileNotFoundError(f"DSS file not found: {path}")
    dss = _open(path)
    try:
        return [str(p) for p in dss.get_catalog()]
    finally:
        dss.close()


def reset(path: Path) -> None:
    """Delete a DSS file (and side files) so that it is rebuilt from scratch."""
    p = Path(path)
    for f in (p, p.with_suffix(".dsk"), p.with_suffix(".dsd"), p.with_suffix(".dsc")):
        if f.exists():
            os.remove(f)
