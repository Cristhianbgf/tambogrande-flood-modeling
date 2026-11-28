"""Travel time from every upstream level station to the Tambogrande gauge.

Cross-correlation of hourly level changes dh(t) = h(t) - h(t-1) between each upstream station u
and the gauge g, for lags 0..48 h: corr(dh_u(t - k), dh_g(t)). Only rainy-season months
(Jan-Apr) of the TRAINING years (config forecast.split.train) are used, and only hours where both
values exist (no filling). The optimal lag is the one with the highest correlation.

Outputs: data/processed/travel_times.csv, outputs/figures/travel_time_xcorr.png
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
from tambogrande_flood.forecast import GAUGE, LEVEL, to_grid

MAX_LAG = 48
MIN_PAIRS = 300


def main() -> None:
    cfg = load_config()
    fc = cfg["forecast"]
    y0, y1 = fc["split"]["train"]
    hourly = pd.read_csv(PROCESSED_DIR / "senamhi_hourly_2015_2025.csv", dtype={"station_id": str},
                         parse_dates=["time_local"])
    lev = to_grid(hourly, LEVEL, fc["start"], fc["end"])
    names = hourly.drop_duplicates("station_id").set_index("station_id")["name"].to_dict()
    d = lev.diff()                                  # dh(t) = h(t) - h(t-1); NaN when either is missing
    rainy = d.index.month.isin(fc["rainy_months"])
    train = (d.index.year >= y0) & (d.index.year <= y1)
    g = d[GAUGE]
    rows, curves = [], {}
    for sid in lev.columns:
        if sid == GAUGE:
            continue
        corr = []
        npairs = []
        for k in range(MAX_LAG + 1):
            u = d[sid].shift(k)
            m = rainy & train & u.notna().to_numpy() & g.notna().to_numpy()
            npairs.append(int(m.sum()))
            corr.append(np.corrcoef(u[m], g[m])[0, 1] if m.sum() >= MIN_PAIRS else np.nan)
        corr = np.array(corr)
        curves[sid] = corr
        if np.all(np.isnan(corr)):
            rows.append({"station_id": sid, "name": names.get(sid, ""), "lag_h": np.nan,
                         "correlation": np.nan, "n_pairs": max(npairs), "note": "too few paired hours"})
            continue
        k = int(np.nanargmax(corr))
        rows.append({"station_id": sid, "name": names.get(sid, ""), "lag_h": k,
                     "correlation": round(float(corr[k]), 3), "n_pairs": npairs[k],
                     "note": "peak at lag 0 or at the 48 h limit" if k in (0, MAX_LAG) else ""})
    out = pd.DataFrame(rows).sort_values("station_id")
    path = PROCESSED_DIR / "travel_times.csv"
    out.to_csv(path, index=False)
    print(f"Wrote {rel(path)}")
    print(out.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for sid, c in curves.items():
        if not np.all(np.isnan(c)):
            ax.plot(range(MAX_LAG + 1), c, marker=".", label=f"{names.get(sid, sid)} ({sid})")
    ax.set_xlabel("Lag of the upstream station behind the gauge (h)")
    ax.set_ylabel("Correlation of hourly level changes")
    ax.set_title(f"Cross-correlation with Tambo Grande, Jan-Apr {y0}-{y1}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig_path = FIGURES_DIR / "travel_time_xcorr.png"
    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    print(f"Wrote {rel(fig_path)}")


if __name__ == "__main__":
    main()
