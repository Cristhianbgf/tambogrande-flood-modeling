"""River level forecasting at the Tambogrande gauge: data grid, features, splits and metrics.

Conventions
* All series live on a regular hourly grid in Peruvian local time. Missing hours are NaN;
  nothing is filled or interpolated.
* The target is dh = h(t+H) - h(t). Every feature at origin t uses only data at or before t.
* Statistics used for scaling or thresholds are computed on the training period only.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

LEVEL, RAIN = "N_NIVELAGUA", "N_LLUVIA"
GAUGE = "47E0522C"
HORIZONS = (6, 12)
RAIN_WINDOWS = (3, 6, 12, 24)
ANTECEDENT_DAYS = (7, 30)
ANTECEDENT_MIN_COVERAGE = 0.8   # share of hours with data required for the 7 and 30 day sums
RAIN_MIN_STATIONS = 3           # basin rain is undefined in hours with fewer reporting stations
REL_LEVEL_WINDOW_H = 720        # window of the rolling minimum that defines the relative level
REL_LEVEL_MIN_PERIODS = 72
# Physical plausibility limits. The raw feed contains sentinel codes (about -1100 m, +600..1500 m,
# repeated 23.4 m) and a plateau near -3 m; readings outside these limits are treated as missing.
LEVEL_VALID_M = (-1.0, 10.0)    # highest reading seen at the gauge is 8.4 m
RAIN_VALID_MM_H = (0.0, 150.0)
DEFAULT_SPLIT = {"development": (2015, 2021), "test": (2023, 2025)}
DEFAULT_BLOCKS = {"2015": (2015, 2015), "2016": (2016, 2016), "2017": (2017, 2017),
                  "2018-2019": (2018, 2019), "2020-2021": (2020, 2021)}   # leave-one-block-out CV


# ---------------------------------------------------------------- data layer
def qc_mask(hourly: pd.DataFrame) -> pd.Series:
    """True for readings inside the physical limits (False = treated as missing, never replaced)."""
    lim = {LEVEL: LEVEL_VALID_M, RAIN: RAIN_VALID_MM_H}
    lo = hourly["variable"].map(lambda v: lim[v][0])
    hi = hourly["variable"].map(lambda v: lim[v][1])
    return (hourly["value"] >= lo) & (hourly["value"] <= hi)


def to_grid(hourly: pd.DataFrame, variable: str, start: str, end: str) -> pd.DataFrame:
    """Long table (station_id, time_local, variable, value) -> wide hourly grid (NaN = no data).
    Readings outside the physical limits are dropped first (see qc_mask)."""
    sub = hourly[(hourly["variable"] == variable)]
    sub = sub[qc_mask(sub)]
    wide = sub.pivot_table(index="time_local", columns="station_id", values="value", aggfunc="first")
    idx = pd.date_range(start, end, freq="h")
    return wide.reindex(idx)


def basin_rain(rain: pd.DataFrame, min_stations: int = RAIN_MIN_STATIONS) -> pd.DataFrame:
    """Mean of the stations with data in each hour, and how many stations that is.
    The mean is NaN in hours with fewer than min_stations reporting stations."""
    n = rain.notna().sum(axis=1)
    mean = rain.mean(axis=1, skipna=True).where(n >= min_stations)
    return pd.DataFrame({"rain_mean": mean, "rain_n": n})


def relative_level(h: pd.Series) -> pd.Series:
    """Level above the minimum of the previous REL_LEVEL_WINDOW_H hours (t included). Causal; it removes
    a change of the gauge reference level that is slower than the window."""
    return h - h.rolling(REL_LEVEL_WINDOW_H, min_periods=REL_LEVEL_MIN_PERIODS).min()


def absolute_level_columns(columns) -> list[str]:
    """Features that carry the absolute level of the gauge or of an upstream station."""
    pat = re.compile(r"^(h|u[^_]+_h(_lag\d+)?)$")
    return [c for c in columns if pat.match(c)]


# ---------------------------------------------------------------- features
def build_features(level: pd.DataFrame, rain: pd.DataFrame, travel_lags: dict[str, int],
                   gauge: str = GAUGE, rain_shift_h: int = 0) -> pd.DataFrame:
    """Feature matrix at every hour t using only information at or before t.

    level: wide level grid (columns = stations, includes the gauge); rain: wide rain grid;
    travel_lags: {upstream station id: travel time in hours to the gauge}; a travel time of 0 means
    "no clear travel time" and the station gets no lag features.
    rain_shift_h: the rain labelled t is only used from t + rain_shift_h on (0 or 1).
    """
    f: dict[str, pd.Series] = {}
    h = level[gauge]
    f["h"] = h
    f["h_rel"] = relative_level(h)
    for k in (1, 3, 6):
        f[f"dh_{k}h"] = h - h.shift(k)
    for sid, tau in travel_lags.items():
        if sid not in level.columns or sid == gauge:
            continue
        u = level[sid]
        f[f"u{sid}_h"] = u
        f[f"u{sid}_hrel"] = relative_level(u)
        for k in (1, 3, 6):
            f[f"u{sid}_dh_{k}h"] = u - u.shift(k)
        if tau <= 0:
            continue
        urel = f[f"u{sid}_hrel"]
        for lag in sorted({max(tau - 3, 0), tau, tau + 3}):
            if lag == 0:
                continue
            f[f"u{sid}_h_lag{lag}"] = u.shift(lag)
            f[f"u{sid}_hrel_lag{lag}"] = urel.shift(lag)
            f[f"u{sid}_dh3_lag{lag}"] = u.shift(lag) - u.shift(lag + 3)
    br = basin_rain(rain)
    r = br["rain_mean"].shift(rain_shift_h)
    f["rain_n"] = br["rain_n"].astype(float).shift(rain_shift_h)
    for w in RAIN_WINDOWS:
        f[f"rain_{w}h"] = r.rolling(w, min_periods=w).sum()
    for d in ANTECEDENT_DAYS:
        w = 24 * d
        # mean over the valid hours times the window length, so gaps do not bias the sum low
        f[f"rain_{d}d"] = r.rolling(w, min_periods=int(np.ceil(ANTECEDENT_MIN_COVERAGE * w))).mean() * w
    month = level.index.month
    f["month_sin"] = pd.Series(np.sin(2 * np.pi * month / 12), index=level.index)
    f["month_cos"] = pd.Series(np.cos(2 * np.pi * month / 12), index=level.index)
    return pd.DataFrame(f, index=level.index)


def make_target(h: pd.Series, horizon: int) -> pd.Series:
    """dh = h(t+H) - h(t); NaN if either is missing."""
    return h.shift(-horizon) - h


# ---------------------------------------------------------------- splits
def split_masks(index: pd.DatetimeIndex, horizon: int, split: dict = DEFAULT_SPLIT) -> dict[str, np.ndarray]:
    """Boolean masks by origin time t. A row belongs to a period only if BOTH t and t+H fall
    inside that period's years, so the target of a training row never reaches into validation."""
    out = {}
    t_end = index + pd.Timedelta(hours=horizon)
    for name, (y0, y1) in split.items():
        lo, hi = pd.Timestamp(f"{y0}-01-01"), pd.Timestamp(f"{y1 + 1}-01-01")
        out[name] = np.asarray((index >= lo) & (index < hi) & (t_end >= lo) & (t_end < hi))
    return out


# ---------------------------------------------------------------- metrics
def nse(obs, sim) -> float:
    obs, sim = np.asarray(obs, float), np.asarray(sim, float)
    return float(1 - np.sum((obs - sim) ** 2) / np.sum((obs - obs.mean()) ** 2))


def kge(obs, sim) -> float:
    """Kling-Gupta efficiency (Gupta et al., 2009)."""
    obs, sim = np.asarray(obs, float), np.asarray(sim, float)
    if obs.size < 2 or sim.std() == 0:
        return float("nan")
    r = np.corrcoef(obs, sim)[0, 1]
    return float(1 - np.sqrt((r - 1) ** 2 + (sim.std() / obs.std() - 1) ** 2
                             + (sim.mean() / obs.mean() - 1) ** 2))


def skill_vs_persistence(obs, sim, pers) -> float:
    """1 - MSE_model / MSE_persistence on the level."""
    obs, sim, pers = (np.asarray(a, float) for a in (obs, sim, pers))
    return float(1 - np.mean((obs - sim) ** 2) / np.mean((obs - pers) ** 2))


def level_metrics(obs, sim, pers) -> dict:
    obs, sim = np.asarray(obs, float), np.asarray(sim, float)
    if obs.size < 3:
        return {"n": int(obs.size), "rmse": np.nan, "mae": np.nan, "nse": np.nan, "kge": np.nan, "skill": np.nan}
    return {"n": int(obs.size), "rmse": float(np.sqrt(np.mean((obs - sim) ** 2))),
            "mae": float(np.mean(np.abs(obs - sim))), "nse": nse(obs, sim), "kge": kge(obs, sim),
            "skill": skill_vs_persistence(obs, sim, pers)}


def pinball(y, q, tau: float) -> float:
    d = np.asarray(y, float) - np.asarray(q, float)
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def peak_events(h_obs: pd.Series, threshold: float, min_sep_h: int = 48) -> pd.DatetimeIndex:
    """Peaks of an hourly level series that reach the threshold, at least min_sep_h apart.
    Gaps (NaN) are treated as -inf, so a peak is always an observed value."""
    from scipy.signal import find_peaks
    x = h_obs.to_numpy(float).copy()
    x[np.isnan(x)] = -np.inf
    idx, _ = find_peaks(x, height=threshold, distance=min_sep_h)
    return h_obs.index[idx]


def event_errors(peaks: pd.DatetimeIndex, h_obs: pd.Series, h_pred: pd.Series, threshold: float,
                 half_window_h: int = 24) -> pd.DataFrame:
    """For each observed peak: forecast maximum within +-half_window_h of it.
    peak_error_m = forecast max - observed peak; lag_h = time of forecast max - peak time
    (positive = forecast peaks late); detected = forecast max reaches the threshold.
    h_pred is indexed by TARGET time (the forecast valid at that hour)."""
    rows = []
    for tp in peaks:
        w = h_pred.loc[tp - pd.Timedelta(hours=half_window_h): tp + pd.Timedelta(hours=half_window_h)].dropna()
        if len(w) < half_window_h:   # less than a quarter of the window forecast
            rows.append({"peak_time": tp, "obs_peak": h_obs[tp], "pred_peak": np.nan,
                         "peak_error_m": np.nan, "lag_h": np.nan, "detected": np.nan})
            continue
        tm = w.idxmax()
        rows.append({"peak_time": tp, "obs_peak": h_obs[tp], "pred_peak": w.max(),
                     "peak_error_m": w.max() - h_obs[tp], "lag_h": (tm - tp) / pd.Timedelta(hours=1),
                     "detected": float(w.max() >= threshold)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- onset of events
def onset_crossings(h_obs: pd.Series, threshold: float, min_sep_h: int = 48) -> pd.DatetimeIndex:
    """Upward crossings of the threshold in the observed series: hour T observed >= threshold and hour
    T-1 observed < threshold. Crossings closer than min_sep_h to the previous kept one are dropped."""
    prev = h_obs.shift(1)
    cross = h_obs.index[((h_obs >= threshold) & (prev < threshold)).to_numpy()]
    kept, last = [], None
    for t in cross:
        if last is None or (t - last) >= pd.Timedelta(hours=min_sep_h):
            kept.append(t)
            last = t
    return pd.DatetimeIndex(kept)


def onset_pod(crossings: pd.DatetimeIndex, pred_by_valid_time: pd.Series, threshold: float) -> dict:
    """A crossing at T is warned if the forecast valid at T (issued at T-H) is >= threshold.
    Crossings without a forecast valid at T are counted in n_crossings but not in the POD."""
    p = pred_by_valid_time.reindex(crossings)
    have = p.notna()
    n_have = int(have.sum())
    return {"n_crossings": int(len(crossings)), "n_crossings_with_forecast": n_have,
            "onset_POD": float((p[have] >= threshold).mean()) if n_have else float("nan")}


# ---------------------------------------------------------------- conformalized quantile regression
def mondrian_edges(x_cal, edges, min_n: int = 50) -> list[float]:
    """Merge a bin with its smaller neighbour while any bin has fewer than min_n calibration rows.
    Bins are right-closed: (-inf, e0], (e0, e1], ..., (e_last, inf)."""
    edges = list(edges)
    x_cal = np.asarray(x_cal, float)
    while edges:
        g = np.searchsorted(edges, x_cal, side="left")
        counts = np.bincount(g, minlength=len(edges) + 1)
        i = int(counts.argmin())
        if counts[i] >= min_n:
            break
        if i == 0:
            k = 0
        elif i == len(edges):
            k = len(edges) - 1
        else:
            k = i - 1 if counts[i - 1] <= counts[i + 1] else i
        del edges[k]
    return edges


def mondrian_group(x, edges) -> np.ndarray:
    return np.searchsorted(list(edges), np.asarray(x, float), side="left")


def cqr_corrections(q_lo, q_hi, y, group, n_groups: int, alpha: float = 0.2) -> np.ndarray:
    """Conformalized quantile regression (Romano et al., 2019), one correction per group.
    Score = max(q_lo - y, y - q_hi); the correction is its ceil((n+1)(1-alpha))/n empirical quantile.
    The interval becomes [q_lo - Q, q_hi + Q]."""
    q_lo, q_hi, y, group = (np.asarray(a) for a in (q_lo, q_hi, y, group))
    score = np.maximum(q_lo - y, y - q_hi)
    out = np.full(n_groups, np.nan)
    for g in range(n_groups):
        s = np.sort(score[group == g])
        n = len(s)
        if n == 0:
            continue
        k = int(np.ceil((n + 1) * (1 - alpha)))
        out[g] = s[k - 1] if k <= n else np.inf
    return out


def cqr_apply(q_lo, q_hi, group, corrections):
    c = np.asarray(corrections)[np.asarray(group)]
    return np.asarray(q_lo, float) - c, np.asarray(q_hi, float) + c


# ---------------------------------------------------------------- rain time convention
RAIN_WINDOWS_LABEL = {-1: "(t-2,t-1]", 0: "(t-1,t]", 1: "(t,t+1]"}


def imerg_hourly(imerg: pd.DataFrame, end_offset_h: int) -> pd.Series:
    """Hourly IMERG depth (mm) in the window (t - 1 + off, t + off], labelled t (local time).
    imerg: columns time_local (START of each half hour) and depth_mm."""
    half = imerg.set_index("time_local")["depth_mm"].sort_index()
    half = half[~half.index.duplicated()]
    t = pd.date_range(half.index.min().ceil("h"), half.index.max().floor("h"), freq="h")
    a = half.reindex(t + pd.Timedelta(hours=end_offset_h - 1)).to_numpy()
    b = half.reindex(t + pd.Timedelta(hours=end_offset_h) - pd.Timedelta(minutes=30)).to_numpy()
    return pd.Series(a + b, index=t)


def rain_timing_check(rain_mean: pd.Series, imerg: pd.DataFrame, offsets=(-1, 0, 1)) -> pd.DataFrame:
    """Correlation of the SENAMHI basin rain labelled t with hourly IMERG in three windows."""
    rows = []
    for off in offsets:
        im = imerg_hourly(imerg, off)
        both = pd.concat([rain_mean.reindex(im.index), im], axis=1, keys=["s", "i"]).dropna()
        r = float(np.corrcoef(both["s"], both["i"])[0, 1]) if len(both) > 2 else float("nan")
        rows.append({"window": RAIN_WINDOWS_LABEL[off], "offset_h": off, "correlation": r, "n": int(len(both))})
    return pd.DataFrame(rows)


def choose_rain_shift(check: pd.DataFrame) -> int:
    """1 if (t,t+1] beats (t-1,t] by more than 0.05, or if the best window is within 0.02 of the
    second best and is not (t-1,t]; otherwise 0."""
    c = check.set_index("offset_h")["correlation"]
    order = c.sort_values(ascending=False)
    best, second = order.index[0], order.index[1]
    clear_next = best == 1 and (c[1] - c[0]) > 0.05
    ambiguous = (order.iloc[0] - order.iloc[1]) < 0.02 and best != 0
    return 1 if (clear_next or ambiguous) else 0
