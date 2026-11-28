"""Season logic for revision 2 of the HEC-HMS model: spin-up initial flow, season inclusion, daily scoring.

Plain functions on pandas objects (no HMS, no Earth Engine) so that they can be tested.

* Every simulation of revision 2 starts on 1 November of the previous year with the initial deficit equal to the
  maximum deficit and the initial Linear Reservoir outflow equal to one November climatology (the mean of all
  CAMELS-PE November days available), split by subbasin area. Spin-up hours are never scored.
* A season is included in the blind validation if at least ``min_pct_hours`` percent of its scored hours have
  ``min_gauges`` or more rain gauges reporting and CAMELS-PE has at least ``min_pct_days`` percent of its scored days.
* Scores use the CAMELS-PE days that exist (observed days only).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .hms_eval import daily_mean_table, kge, nse, pbias


def november_climatology(daily_q: pd.Series) -> dict:
    """Mean of every November day with data (m3/s) in ``daily_q`` (index = dates)."""
    nov = daily_q.dropna()
    nov = nov[nov.index.month == 11]
    if nov.empty:
        raise ValueError("No November day with flow in the series")
    return {"q_m3s": float(nov.mean()), "n_days": int(len(nov)), "years": sorted({int(y) for y in nov.index.year})}


def split_by_area(total_q: float, areas: pd.Series) -> pd.Series:
    """Share a total flow between subbasins in proportion to their area."""
    return total_q * areas / areas.sum()


def nearest_day_value(daily_q: pd.Series, date, max_days: int = 15):
    """(value, date used) of the observed day nearest to ``date`` within ``max_days``; None if there is none."""
    s = daily_q.dropna()
    d = pd.Timestamp(date).normalize()
    s = s[(s.index >= d - pd.Timedelta(days=max_days)) & (s.index <= d + pd.Timedelta(days=max_days))]
    if s.empty:
        return None
    gap = np.abs((s.index - d).days)
    i = int(np.argmin(gap))                      # ties: the earlier day
    return float(s.iloc[i]), s.index[i]


def old_rule_initial_flow(daily_q: pd.Series, start, climatology_q: float) -> tuple[float, str]:
    """Initial flow of the older models (start on 1 January): the CAMELS-PE day of the start, else the nearest
    day within 15 days, else the January mean, else the November climatology (declared in the source column)."""
    hit = nearest_day_value(daily_q, start, 15)
    if hit is not None:
        v, d = hit
        return v, "CAMELS-PE " + ("same day" if d == pd.Timestamp(start).normalize() else f"nearest day {d:%Y-%m-%d}")
    jan = daily_q.dropna()
    jan = jan[(jan.index.year == pd.Timestamp(start).year) & (jan.index.month == 1)]
    if len(jan):
        return float(jan.mean()), "CAMELS-PE January mean"
    return float(climatology_q), "November climatology (no CAMELS-PE in January)"


def season_window(year: int, last_camels_day) -> dict:
    """Spin-up start (1 Nov of the previous year), first and last scored day (1 Jan to 30 Apr or the last CAMELS day)."""
    end = min(pd.Timestamp(f"{year}-04-30"), pd.Timestamp(last_camels_day).normalize())
    return {"spinup_start": pd.Timestamp(f"{year - 1}-11-01 00:00"), "score_start": pd.Timestamp(f"{year}-01-01"),
            "score_end": end, "run_end": pd.Timestamp(f"{year}-05-01 00:00")}


def season_inclusion(n_gauges: pd.Series, camels_daily: pd.Series, score_start, score_end, min_gauges: int = 3,
                     min_pct_hours: float = 95.0, min_pct_days: float = 50.0) -> dict:
    """Inclusion row of one season. ``n_gauges``: gauges reporting per hour (index = hour stamps, covering the scored
    hours 00:00 of ``score_start`` to 23:00 of ``score_end``); ``camels_daily``: flow by date, NaN = no data."""
    a, b = pd.Timestamp(score_start).normalize(), pd.Timestamp(score_end).normalize()
    hrs = n_gauges[(n_gauges.index >= a) & (n_gauges.index <= b + pd.Timedelta(hours=23))]
    days = pd.date_range(a, b, freq="D")
    cd = camels_daily.reindex(days)
    pct_h = float(100.0 * (hrs >= min_gauges).mean()) if len(hrs) else 0.0
    pct_d = float(100.0 * cd.notna().mean())
    return {"scored_hours": int(len(hrs)), "pct_hours_ge3_gauges": pct_h, "hours_no_gauge": int((hrs == 0).sum()),
            "scored_days": int(len(days)), "camels_days": int(cd.notna().sum()), "pct_camels_days": pct_d,
            "included": bool(pct_h >= min_pct_hours and pct_d >= min_pct_days)}


def peak_daily(pairs: pd.DataFrame) -> dict:
    t_obs, t_sim = pairs["obs_m3s"].idxmax(), pairs["sim_m3s"].idxmax()
    q_obs, q_sim = pairs["obs_m3s"].max(), pairs["sim_m3s"].max()
    return {"peak_obs_m3s": float(q_obs), "peak_sim_m3s": float(q_sim),
            "peak_error_pct": float(100 * (q_sim - q_obs) / q_obs),
            "peak_timing_days": float((t_sim - t_obs) / pd.Timedelta(days=1))}


def metrics_from_pairs(pairs: pd.DataFrame) -> dict:
    out = {"n_days": int(len(pairs)), "NSE": nse(pairs.sim_m3s, pairs.obs_m3s), "KGE": kge(pairs.sim_m3s, pairs.obs_m3s),
           "PBIAS_pct": pbias(pairs.sim_m3s, pairs.obs_m3s)}
    out.update(peak_daily(pairs))
    return out


def daily_scores(sim_hourly: pd.Series, camels_daily: pd.Series, start, end) -> tuple[dict, pd.DataFrame]:
    """Daily scores of an hourly simulation against CAMELS-PE on the observed days of [start, end] (dates).

    A simulated day is the mean of its 24 hourly stamps (00:00 to 23:00 local); days without CAMELS-PE flow are not scored.
    """
    pairs = daily_mean_table(sim_hourly, camels_daily)
    pairs = pairs[(pairs.index >= pd.Timestamp(start).normalize()) & (pairs.index <= pd.Timestamp(end).normalize())]
    if len(pairs) < 3:
        raise ValueError(f"Fewer than 3 scored days between {start} and {end}")
    return metrics_from_pairs(pairs), pairs


def pooled_scores(pairs_by_season: dict) -> dict:
    """Metrics over the days of several seasons together; peak error and timing are the mean over the seasons
    (each season's own peak), since a pooled maximum would only describe the largest season."""
    allp = pd.concat(list(pairs_by_season.values()))
    out = metrics_from_pairs(allp)
    per = [peak_daily(p) for p in pairs_by_season.values()]
    out["peak_error_pct"] = float(np.mean([p["peak_error_pct"] for p in per]))
    out["peak_timing_days"] = float(np.mean([p["peak_timing_days"] for p in per]))
    out["peak_obs_m3s"] = out["peak_sim_m3s"] = float("nan")
    return out
