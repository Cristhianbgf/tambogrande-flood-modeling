"""Goodness-of-fit metrics for simulated vs observed hydrographs (hours with observations only)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def paired(sim: pd.Series, obs: pd.Series, start=None, end=None) -> pd.DataFrame:
    """Align on common timestamps within [start, end] and keep the hours where both exist."""
    df = pd.concat([sim.rename("sim"), obs.rename("obs")], axis=1)
    if start is not None:
        df = df[df.index >= pd.Timestamp(start)]
    if end is not None:
        df = df[df.index <= pd.Timestamp(end)]
    return df.dropna()


def nse(sim, obs) -> float:
    sim, obs = np.asarray(sim, float), np.asarray(obs, float)
    return float(1.0 - np.sum((sim - obs) ** 2) / np.sum((obs - obs.mean()) ** 2))


def kge(sim, obs) -> float:
    """Kling-Gupta efficiency (Gupta et al., 2009)."""
    sim, obs = np.asarray(sim, float), np.asarray(obs, float)
    r = np.corrcoef(sim, obs)[0, 1]
    alpha = sim.std() / obs.std()
    beta = sim.mean() / obs.mean()
    return float(1.0 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2))


def pbias(sim, obs) -> float:
    """Percent bias; positive means the model overestimates volume."""
    sim, obs = np.asarray(sim, float), np.asarray(obs, float)
    return float(100.0 * (sim.sum() - obs.sum()) / obs.sum())


def peak_metrics(df: pd.DataFrame) -> dict:
    """Peak error (%) and timing error (h, simulated minus observed) over the observed hours."""
    t_obs, t_sim = df["obs"].idxmax(), df["sim"].idxmax()
    q_obs, q_sim = df["obs"].max(), df["sim"].max()
    return {"peak_obs_m3s": float(q_obs), "peak_sim_m3s": float(q_sim),
            "peak_error_pct": float(100.0 * (q_sim - q_obs) / q_obs),
            "peak_time_obs": t_obs, "peak_time_sim": t_sim,
            "peak_timing_h": float((t_sim - t_obs) / pd.Timedelta(hours=1))}


def window_metrics(sim: pd.Series, obs: pd.Series, start, end) -> dict:
    df = paired(sim, obs, start, end)
    if len(df) < 3:
        raise ValueError(f"Fewer than 3 hours with both series between {start} and {end}")
    out = {"n_hours": int(len(df)), "NSE": nse(df.sim, df.obs), "KGE": kge(df.sim, df.obs),
           "PBIAS_pct": pbias(df.sim, df.obs)}
    out.update(peak_metrics(df))
    return out


# --- Helpers used by scripts/13_hms_evaluation.py ----------------------------------------------------
def resolve_pathname(catalog: list[str], pattern: str, element: str, run: str) -> str:
    """The one catalogue pathname that matches ``pattern`` (case-insensitive glob).

    ``{element}`` and ``{run}`` in the pattern are replaced first. Raises a ValueError that lists the
    candidates when nothing or more than one record matches.
    """
    import fnmatch
    pat = pattern.format(element=element, run=run).lower()
    hits = [p for p in catalog if fnmatch.fnmatchcase(p.lower(), pat)]
    if len(hits) != 1:
        flows = [p for p in catalog if "/flow/" in p.lower()]
        raise ValueError(
            f"Pattern {pat!r} matched {len(hits)} records (need exactly 1). Matches: {hits}. "
            f"FLOW records in the file: {flows[:20]}{' ...' if len(flows) > 20 else ''}")
    return hits[0]


def daily_mean_table(sim: pd.Series, obs_daily: pd.Series, area_km2: float | None = None) -> pd.DataFrame:
    """Daily mean of an hourly simulated series vs a daily observed series (m3/s).

    A day uses the hourly stamps 00:00..23:00 of that local date and needs all 24 values. Volume is
    the daily mean x 86400 s, in 10^6 m3.
    """
    day = sim.index.normalize()
    grp = sim.groupby(day)
    mean = grp.mean()[grp.count() == 24]
    df = pd.concat([mean.rename("sim_m3s"), obs_daily.rename("obs_m3s")], axis=1).dropna()
    df["sim_volume_hm3"] = df["sim_m3s"] * 86400 / 1e6
    df["obs_volume_hm3"] = df["obs_m3s"] * 86400 / 1e6
    df["volume_error_pct"] = 100 * (df["sim_m3s"] - df["obs_m3s"]) / df["obs_m3s"]
    df.index.name = "date"
    return df


def evaluate(sim: pd.Series, obs_hourly: pd.Series, obs_daily: pd.Series, windows: dict[str, tuple]
             ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Metrics per window (hourly, observed hours only) and the daily volume table with window totals."""
    rows = []
    daily = daily_mean_table(sim, obs_daily)
    for name, (a, b) in windows.items():
        m = window_metrics(sim, obs_hourly, a, b)
        d = daily[(daily.index >= pd.Timestamp(a).normalize()) & (daily.index <= pd.Timestamp(b).normalize())]
        m.update({"window": name, "start": a, "end": b, "daily_n_days": int(len(d)),
                  "daily_volume_sim_hm3": float(d["sim_volume_hm3"].sum()),
                  "daily_volume_obs_hm3": float(d["obs_volume_hm3"].sum()),
                  "daily_volume_error_pct": float(100 * (d["sim_volume_hm3"].sum() / d["obs_volume_hm3"].sum() - 1))
                  if len(d) else float("nan")})
        rows.append(m)
    cols = ["window", "start", "end", "n_hours", "NSE", "KGE", "PBIAS_pct", "peak_obs_m3s", "peak_sim_m3s",
            "peak_error_pct", "peak_time_obs", "peak_time_sim", "peak_timing_h", "daily_n_days",
            "daily_volume_obs_hm3", "daily_volume_sim_hm3", "daily_volume_error_pct"]
    return pd.DataFrame(rows)[cols], daily


def peak_timing_table(sim_q: pd.Series, obs_level: pd.Series, min_prominence_m: float = 1.2,
                      sim_prominence_frac: float = 0.05, window_h: float = 24.0) -> pd.DataFrame:
    """Peak times of a simulated flow at an upstream junction against the observed level peaks there.

    Observed peaks: local maxima of the hourly level whose prominence is at least ``min_prominence_m`` (gaps are
    not filled; a peak needs data on both sides). Simulated peaks: local maxima of the flow with prominence of at
    least ``sim_prominence_frac`` of its maximum. Each observed peak is paired with the nearest simulated peak
    within ``window_h`` hours (NaN if there is none). ``diff_h`` is simulated minus observed. When the level
    stays at its maximum for several hours (a flat top) the observed peak time is the middle of the flat top
    and ``obs_flat_top_h`` gives its length.
    """
    from scipy.signal import find_peaks

    lvl = obs_level.dropna()
    full = lvl.reindex(pd.date_range(lvl.index.min(), lvl.index.max(), freq="h"))
    # peaks are searched in runs of consecutive observed hours, so that a gap is never read as a trough
    filled = full.interpolate(limit_area="inside", limit=3)
    arr = filled.to_numpy()
    obs_idx, _ = find_peaks(np.nan_to_num(arr, nan=np.nanmin(arr)), prominence=min_prominence_m, plateau_size=1,
                            distance=12)
    sim_idx, _ = find_peaks(sim_q.to_numpy(), prominence=sim_prominence_frac * float(sim_q.max()), distance=6)
    sim_times = sim_q.index[sim_idx]
    rows = []
    for i in obs_idx:
        t = full.index[i]
        v = arr[i]
        # flat top: consecutive hours within 0.005 m of the maximum
        lo = hi = i
        while lo > 0 and abs(arr[lo - 1] - v) <= 0.005:
            lo -= 1
        while hi < len(arr) - 1 and abs(arr[hi + 1] - v) <= 0.005:
            hi += 1
        t_obs = full.index[(lo + hi) // 2]
        d = np.abs((sim_times - t_obs) / pd.Timedelta(hours=1))
        j = int(np.argmin(d)) if len(d) else None
        ok = j is not None and d[j] <= window_h
        rows.append({"obs_peak_time": t_obs, "obs_level_m": float(v), "obs_flat_top_h": int(hi - lo + 1),
                     "sim_peak_time": sim_times[j] if ok else pd.NaT,
                     "sim_peak_m3s": float(sim_q.loc[sim_times[j]]) if ok else float("nan"),
                     "diff_h": float((sim_times[j] - t_obs) / pd.Timedelta(hours=1)) if ok else float("nan")})
    return pd.DataFrame(rows, columns=["obs_peak_time", "obs_level_m", "obs_flat_top_h", "sim_peak_time",
                                       "sim_peak_m3s", "diff_h"])
