"""Rating curve Q = a * (h - h0)^b for the Tambogrande gauge and hourly discharge for March 2023.

Fit: daily mean river level (from hourly data, only days with >= obs.rating_min_hours_per_day
hours) against the observed daily discharge (flag 1, converted to m3/s with the CAMELS-PE
catchment area, see 06b_daily_discharge.py) for the years in obs.rating_years.

Loss: absolute discharge errors (floods dominate), because the curve is meant for the flood
event. A fit on relative errors (low flows weigh equally) is printed for comparison.

Year check: curves fitted per year are compared at three levels inside the range common to all
years; if they differ by more than 15 %, the final curve is fitted with 2023 only.

The final curve is applied to the hourly levels of March 2023. Hours whose level lies outside
the range of daily-mean levels used in the fit are marked as extrapolated. Nothing is filled:
hours without a level reading get no discharge.

Outputs: data/processed/tambogrande_hourly_q_from_rating.csv,
outputs/figures/rating_curve.png, outputs/figures/event_2023_03.png
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tambogrande_flood.config import FIGURES_DIR, PROCESSED_DIR, load_config, rel
from tambogrande_flood.manifest import register
from tambogrande_flood.rating import fit_rating, metrics, rating_q, tercile_errors

CHANGE_LIMIT_PCT = 15.0
METHOD = "rating_curve_from_daily_obs"


def daily_level(hourly: pd.DataFrame, gauge: str, min_hours: int) -> pd.DataFrame:
    g = hourly[(hourly["station_id"] == gauge) & (hourly["variable"] == "N_NIVELAGUA")].copy()
    g["date"] = g["time_local"].dt.floor("D")
    d = g.groupby("date")["value"].agg(h_mean="mean", n_hours="count").reset_index()
    return d[d["n_hours"] >= min_hours]


def compare_years(pairs: pd.DataFrame, years: list[int]) -> tuple[dict, float | None]:
    """Fit each year; return the fits and the largest spread (%) of Q at common levels."""
    fits = {}
    for y in years:
        p = pairs[pairs["date"].dt.year == y]
        if len(p) >= 15:
            fits[y] = fit_rating(p["h_mean"], p["q_obs"])
    if len(fits) < 2:
        return fits, None
    lo = max(f["h_min"] for f in fits.values())
    hi = min(f["h_max"] for f in fits.values())
    if hi <= lo:
        return fits, None
    spreads = []
    for h in lo + (hi - lo) * np.array([0.25, 0.5, 0.75]):
        q = np.array([rating_q(h, f["a"], f["b"], f["h0"]) for f in fits.values()], dtype=float)
        spreads.append(100 * (q.max() - q.min()) / q.mean())
    return fits, float(max(spreads))


def main() -> None:
    cfg = load_config()
    gauge = cfg["senamhi"]["gauge_station_id"]
    hourly = pd.read_csv(PROCESSED_DIR / "senamhi_hourly.csv", parse_dates=["time_local", "time_utc"])
    daily_q = pd.read_csv(PROCESSED_DIR / "tambogrande_daily_q.csv", parse_dates=["date"])
    daily_q = daily_q[daily_q["flag"] == 1][["date", "flow_obs_m3s"]].rename(columns={"flow_obs_m3s": "q_obs"})
    years = cfg["obs"]["rating_years"]

    dl = daily_level(hourly, gauge, cfg["obs"]["rating_min_hours_per_day"])
    pairs = dl.merge(daily_q, on="date")
    pairs = pairs[pairs["date"].dt.year.isin(years)].reset_index(drop=True)
    print(f"Fitting pairs: {len(pairs)} days with >= {cfg['obs']['rating_min_hours_per_day']} h of level "
          f"and observed discharge; per year {pairs.groupby(pairs['date'].dt.year).size().to_dict()}")

    year_fits, spread = compare_years(pairs, years)
    for y, f in year_fits.items():
        print(f"  {y}: a={f['a']:.3f} b={f['b']:.3f} h0={f['h0']:.3f} n={f['n']} "
              f"level range {f['h_min']:.2f}-{f['h_max']:.2f} m")
    if spread is None:
        print("Year comparison not possible (fewer than two years with enough data or no common range)")
        use_years = years
    else:
        changed = spread > CHANGE_LIMIT_PCT
        print(f"Max spread of Q between yearly curves at common levels: {spread:.1f} % -> "
              f"{'section CHANGED (> 15 %): final fit uses 2023 only' if changed else 'section stable, pooled fit'}")
        use_years = [2023] if changed else years

    fit_pairs = pairs[pairs["date"].dt.year.isin(use_years)].reset_index(drop=True)
    fit = fit_rating(fit_pairs["h_mean"], fit_pairs["q_obs"])
    fit_pairs["q_fit"] = rating_q(fit_pairs["h_mean"], fit["a"], fit["b"], fit["h0"])
    m = metrics(fit_pairs["q_obs"], fit_pairs["q_fit"])
    print(f"FINAL curve (years {use_years}): Q = {fit['a']:.4f} * (h - {fit['h0']:.3f})^{fit['b']:.3f}  "
          f"[Q m3/s, h m]; n={fit['n']}; R2={m['r2']:.3f}; bias={m['bias_m3s']:+.2f} m3/s "
          f"({m['bias_pct']:+.1f} %); mean abs relative error={m['mare_pct']:.1f} %")
    for t in tercile_errors(fit_pairs["q_obs"], fit_pairs["q_fit"]):
        print(f"  tercile {t['tercile']:>4} (Qobs {t['q_from']:.1f}-{t['q_to']:.1f} m3/s, n={t['n']}): "
              f"bias {t['bias_pct']:+.1f} %, mean abs rel err {t['mare_pct']:.1f} %")

    # Comparison: relative-error fit. Mixing the flood days with the later low-flow days in one
    # relative fit biases the event; this shows how much.
    alt = fit_rating(fit_pairs["h_mean"], fit_pairs["q_obs"], weight_power=1.0)
    alt_q = rating_q(fit_pairs["h_mean"], alt["a"], alt["b"], alt["h0"])
    in_mar = (fit_pairs["date"] >= "2023-03-01") & (fit_pairs["date"] < "2023-04-01")
    for label, qf in (("absolute-error fit (final)", fit_pairs["q_fit"]), ("relative-error fit", alt_q)):
        bm = 100 * np.sum(qf[in_mar] - fit_pairs["q_obs"][in_mar]) / np.sum(fit_pairs["q_obs"][in_mar])
        ba = 100 * np.sum(qf[~in_mar] - fit_pairs["q_obs"][~in_mar]) / np.sum(fit_pairs["q_obs"][~in_mar])
        print(f"  {label}: bias on March days {bm:+.1f} % (n={int(in_mar.sum())}), "
              f"on later days {ba:+.1f} % (n={int((~in_mar).sum())})")

    # ---- hourly discharge for March 2023 -------------------------------------------------
    lvl = hourly[(hourly["station_id"] == gauge) & (hourly["variable"] == "N_NIVELAGUA")]
    lvl = lvl[(lvl["time_local"] >= "2023-03-01") & (lvl["time_local"] < "2023-04-01")]
    hq = pd.DataFrame({"time_local": lvl["time_local"], "time_utc": lvl["time_utc"],
                       "level_m": lvl["value"].to_numpy()}).reset_index(drop=True)
    hq["q_m3s"] = rating_q(hq["level_m"], fit["a"], fit["b"], fit["h0"])
    hq["method"] = METHOD
    hq["extrapolated"] = (hq["level_m"] < fit["h_min"]) | (hq["level_m"] > fit["h_max"])
    hq["extrapolation_side"] = np.where(hq["level_m"] > fit["h_max"], "above",
                                        np.where(hq["level_m"] < fit["h_min"], "below", ""))
    out = PROCESSED_DIR / "tambogrande_hourly_q_from_rating.csv"
    hq.to_csv(out, index=False, float_format="%.4f", date_format="%Y-%m-%d %H:%M:%S")
    n_ex = int(hq["extrapolated"].sum())
    print(f"Hourly discharge: {len(hq)} hours with a level reading in March 2023; "
          f"{n_ex} extrapolated ({int((hq['extrapolation_side'] == 'above').sum())} above the fitted "
          f"range {fit['h_min']:.2f}-{fit['h_max']:.2f} m); max level {hq['level_m'].max():.2f} m, "
          f"max Q {hq['q_m3s'].max():.0f} m3/s at {hq.loc[hq['q_m3s'].idxmax(), 'time_local']}")

    # C4: daily mean of the hourly discharge vs observed daily discharge, on days used in the fit
    hq["date"] = hq["time_local"].dt.floor("D")
    dm = hq.groupby("date").agg(q_hourly_mean=("q_m3s", "mean"), n=("q_m3s", "count")).reset_index()
    chk = dm[dm["n"] >= cfg["obs"]["rating_min_hours_per_day"]].merge(
        fit_pairs[["date", "q_obs"]], on="date")
    if len(chk):
        rel_err = (chk["q_hourly_mean"] - chk["q_obs"]) / chk["q_obs"] * 100
        print(f"Daily mean of hourly Q vs observed daily Q, {len(chk)} fit days of March 2023: "
              f"mean error {rel_err.mean():+.1f} %, mean abs error {rel_err.abs().mean():.1f} %, "
              f"daily volume ratio {chk['q_hourly_mean'].sum() / chk['q_obs'].sum():.3f}")
        print(chk.assign(err_pct=rel_err.round(1)).round(1).to_string(index=False))

    # ---- figures -----------------------------------------------------------------------
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    cmap = {2023: "#2b6cb0", 2024: "#38a169", 2025: "#c05621"}
    for y in years:
        p = pairs[pairs["date"].dt.year == y]
        ax.scatter(p["h_mean"], p["q_obs"], s=14, color=cmap.get(y, "grey"), label=f"{y} (n={len(p)})",
                   alpha=0.8)
    hh = np.linspace(fit["h0"] + 0.02, max(hq["level_m"].max(), fit["h_max"]), 300)
    qq = rating_q(hh, fit["a"], fit["b"], fit["h0"])
    inside = hh <= fit["h_max"]
    ax.plot(hh[inside], qq[inside], color="k", lw=1.6, label="fitted curve")
    ax.plot(hh[~inside], qq[~inside], color="k", lw=1.6, ls=":", label="extrapolation")
    ax.set_xlabel("Daily mean river level (m)")
    ax.set_ylabel("Daily mean discharge (m$^3$/s)")
    ax.set_title(f"Rating curve, Tambogrande (years used: {', '.join(map(str, use_years))})", fontsize=10)
    ax.text(0.03, 0.97, f"Q = {fit['a']:.2f} (h - {fit['h0']:.2f})$^{{{fit['b']:.2f}}}$\n"
            f"R$^2$ = {m['r2']:.2f}, n = {fit['n']}\ndaily discharge: CAMELS-PE",
            transform=ax.transAxes, va="top", fontsize=8)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "rating_curve.png", dpi=150)
    plt.close(fig)

    rain = hourly[(hourly["variable"] == "N_LLUVIA") & (hourly["time_local"] >= "2023-03-01")
                  & (hourly["time_local"] < "2023-04-01")]
    rain_mean = rain.groupby("time_local")["value"].mean()
    n_st = rain["station_id"].nunique()
    fig, axs = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    # Reindex to a full hourly axis so lines break at gaps instead of bridging them.
    full = hq.set_index("time_local").reindex(pd.date_range("2023-03-01", "2023-03-31 23:00", freq="h"))
    axs[0].plot(full.index, full["level_m"], color="#2b6cb0", lw=1, marker=".", ms=2)
    axs[0].set_ylabel("Level (m)")
    axs[0].set_title("March 2023 event, Tambogrande (local time, UTC-5; no gap filling)", fontsize=10)
    ex = hq[hq["extrapolated"]]
    axs[1].plot(full.index, full["q_m3s"], color="k", lw=1, marker=".", ms=2,
                label="hourly, from rating curve")
    axs[1].plot(ex["time_local"], ex["q_m3s"], ls="none", marker=".", ms=4, color="#c53030",
                label="extrapolated beyond fitted range")
    axs[1].set_ylabel("Q (m$^3$/s)")
    dq = daily_q[(daily_q["date"] >= "2023-03-01") & (daily_q["date"] < "2023-04-01")]
    axs[2].bar(dq["date"], dq["q_obs"], width=1.0, align="edge", color="#9ae6b4", edgecolor="#2f855a",
               lw=0.6, label="daily observed, CAMELS-PE")
    axs[2].plot(dm["date"] + pd.Timedelta(hours=12), dm["q_hourly_mean"], ls="none", marker="o", ms=4,
                color="k", label="daily mean of hourly Q")
    axs[2].set_ylabel("Daily Q (m$^3$/s)")
    axs[3].bar(rain_mean.index, rain_mean.values, width=1 / 24, align="edge", color="#2b6cb0")
    axs[3].set_ylabel(f"Rain, mean of\nstations (mm/h)")
    axs[3].text(0.01, 0.9, f"mean over the stations with data each hour (up to {n_st})",
                transform=axs[3].transAxes, fontsize=8, va="top")
    for a in axs[:3]:
        a.legend(fontsize=8, frameon=False, loc="upper left") if a is not axs[0] else None
    for a in axs:
        a.spines[["top", "right"]].set_visible(False)
        a.set_xlim(pd.Timestamp("2023-03-01"), pd.Timestamp("2023-04-01"))
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "event_2023_03.png", dpi=150)
    plt.close(fig)

    register(out, "Hourly discharge derived from SENAMHI level and a rating curve",
             "2023-03-01..2023-03-31", "hourly", "scripts/07_rating_curve.py",
             f"method={METHOD}; Q={fit['a']:.4f}*(h-{fit['h0']:.3f})^{fit['b']:.3f}; "
             "derived, not observed; daily Q from CAMELS-PE")
    print(f"Wrote {rel(out)}, outputs/figures/rating_curve.png, outputs/figures/event_2023_03.png")


if __name__ == "__main__":
    main()
