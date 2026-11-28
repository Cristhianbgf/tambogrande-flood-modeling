"""Forecast the Tambo Grande river level at +6 h and +12 h from observed hourly SENAMHI data.

Models: persistence (dh = 0), Ridge (the 35 of the 39 lgbm features that are present in at least half of the rows), LightGBM (`lgbm`: relative levels and changes, no absolute level),
LightGBM with the absolute levels as well (`lgbm_abs`, ablation) and LightGBM quantiles 0.1/0.5/0.9.
Target: dh = h(t+H) - h(t); the level is rebuilt as h(t) + dh with the observed h(t).

Development period = all non-test years (2015-2021), test 2023-2025 (config forecast.split.development and
.test). LightGBM grid point, number of trees and the Ridge alpha come from leave-one-block-out CV over the
blocks in config forecast.cv_blocks (lowest pooled out-of-fold MSE of dh; trees = rounded mean of the fold best
iterations); the final models are refitted on all development rows with that fixed tree count. The headline
between `lgbm` and `lgbm_abs` is the one with the lower pooled out-of-fold MSE, chosen before the test is
scored. The 10-90 % interval of the quantile models is calibrated with cross-conformal CQR on the out-of-fold
quantile predictions (Mondrian bins of the predicted median change). The test period is only scored.
Nothing is filled: rows without target are dropped, Ridge also drops rows with any missing feature,
LightGBM takes NaN natively.

Inputs: data/processed/senamhi_hourly_2015_2025.csv (script 08), travel_times.csv (script 09),
imerg_basin_precip_30min.csv (script 05; only for the rain timing check).
Outputs (data/processed/): forecast_metrics.csv, forecast_events.csv, forecast_event_summary.csv,
forecast_feature_importance.csv, forecast_predictions.csv, forecast_model_selection.csv,
forecast_calibration.csv, forecast_thresholds.csv, forecast_split_coverage.csv, rain_timing_check.csv.
Figures (outputs/figures/): forecast_march2023_h6.png, forecast_march2023_h12.png, forecast_skill.png,
forecast_importance.png.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.stdout.reconfigure(encoding="utf-8")

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from tambogrande_flood.config import FIGURES_DIR, PROCESSED_DIR, load_config, rel
from tambogrande_flood.forecast import (GAUGE, LEVEL, RAIN, absolute_level_columns, basin_rain, build_features,
                                        choose_rain_shift, cqr_apply, cqr_corrections, event_errors,
                                        level_metrics, make_target, mondrian_edges, mondrian_group,
                                        onset_crossings, onset_pod, peak_events, rain_timing_check,
                                        split_masks, to_grid)

SEED = 42
RIDGE_ALPHAS = [0.1, 1, 10, 100, 1000, 10000, 100000, 1000000]
LGB_GRID = [(7, 100), (15, 50), (15, 200), (31, 100), (31, 300)]  # (num_leaves, min_child_samples)
QUANTILES = (0.1, 0.5, 0.9)
MIN_TRAVEL_CORR = 0.2   # a travel time is used for lag features only if its correlation reaches this
MODELS = ["persistence", "ridge", "lgbm", "lgbm_abs", "lgbm_q50"]
EVENT_MODELS = ("persistence", "lgbm", "lgbm_abs", "lgbm_q50")
CQR_ALPHA = 0.2                       # 10-90 % interval
MONDRIAN_EDGES = (0.05, 0.30)         # bins of the predicted median dh (m): (-inf,.05], (.05,.30], (.30,inf)
MIN_BIN_ROWS = 50                     # a bin with fewer validation rows is merged with its neighbour
HEADLINE = ["persistence", "ridge", "lgbm", "lgbm_abs", "lgbm_q50"]


def lgb_params(leaves: int, min_child: int, **extra) -> dict:
    return dict(learning_rate=0.03, num_leaves=leaves, min_child_samples=min_child, feature_fraction=0.8,
                bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, seed=SEED, verbosity=-1,
                deterministic=True, force_row_wise=True, **extra)


def fit_lgb_es(Xtr, ytr, Xva, yva, params: dict) -> lgb.Booster:
    """Train with early stopping on a held-out TRAINING year (cross-validation fold only)."""
    return lgb.train(params, lgb.Dataset(Xtr, ytr), num_boost_round=3000,
                     valid_sets=[lgb.Dataset(Xva, yva)],
                     callbacks=[lgb.early_stopping(100, verbose=False)])


def fit_lgb_fixed(X, y, params: dict, trees: int) -> lgb.Booster:
    return lgb.train(params, lgb.Dataset(X, y), num_boost_round=trees)


def cv_lgb(X: pd.DataFrame, y: np.ndarray, folds: list[np.ndarray], grid, metric: str, **extra) -> list[dict]:
    """Leave-one-block-out CV: fit on the rows of all blocks but one, early stopping on the left-out block.
    cv_mse = pooled out-of-fold MSE; trees = rounded mean of the fold best iterations."""
    out = []
    for leaves, mc in grid:
        mses, its = [], []
        for k, va in enumerate(folds):
            tr = np.concatenate([f for j, f in enumerate(folds) if j != k])
            b = fit_lgb_es(X.iloc[tr], y[tr], X.iloc[va], y[va], lgb_params(leaves, mc, **extra))
            mses.append(b.best_score["valid_0"][metric])
            its.append(b.best_iteration)
        n = np.array([len(f) for f in folds])
        out.append({"leaves": leaves, "min_child": mc, "cv_mse": float(np.sum(np.array(mses) * n) / n.sum()),
                    "fold_mse": mses, "fold_n": n.tolist(),
                    "trees": max(1, int(np.floor(np.mean(its) + 0.5))), "fold_trees": its})
    return out


def bin_labels(edges) -> list[str]:
    e = [f"{x:g}" for x in edges]
    if not e:
        return ["(-inf, inf)"]
    return [f"(-inf, {e[0]}]"] + [f"({a}, {b}]" for a, b in zip(e[:-1], e[1:])] + [f"({e[-1]}, inf)"]


def interval_stats(s: pd.DataFrame) -> dict:
    obs = s["obs"]
    return {"cov_raw": float(((obs >= s["q10_raw"]) & (obs <= s["q90_raw"])).mean()),
            "width_raw_m": float((s["q90_raw"] - s["q10_raw"]).mean()),
            "cov_cal": float(((obs >= s["q10_cal"]) & (obs <= s["q90_cal"])).mean()),
            "width_cal_m": float((s["q90_cal"] - s["q10_cal"]).mean())}


def main() -> None:
    cfg = load_config()
    fc = cfg["forecast"]
    split_cfg = {k: tuple(v) for k, v in fc["split"].items()}   # train/val are only used by script 09
    hourly = pd.read_csv(PROCESSED_DIR / "senamhi_hourly_2015_2025.csv", dtype={"station_id": str},
                         parse_dates=["time_local"])
    level = to_grid(hourly, LEVEL, fc["start"], fc["end"])
    rain = to_grid(hourly, RAIN, fc["start"], fc["end"])
    tt = pd.read_csv(PROCESSED_DIR / "travel_times.csv", dtype={"station_id": str}).dropna(subset=["lag_h"])
    # Stations without a clear correlation peak keep their level at t and its changes, but get no
    # lag features (lag 0 = none, see build_features).
    lags = {r.station_id: (int(r.lag_h) if r.correlation >= MIN_TRAVEL_CORR else 0) for r in tt.itertuples()}
    print("Upstream stations and travel times used for lag features (h, 0 = none):", lags)

    # ------------------------------------------------ rain time convention check (March 2023)
    imerg = pd.read_csv(PROCESSED_DIR / "imerg_basin_precip_30min.csv", parse_dates=["time_local"])
    check = rain_timing_check(basin_rain(rain)["rain_mean"], imerg)
    check.to_csv(PROCESSED_DIR / "rain_timing_check.csv", index=False, float_format="%.4f")
    shift_check = choose_rain_shift(check)
    print("\nRain timing check, SENAMHI rain labelled t vs hourly IMERG (March 2023):\n", check.round(4).to_string(index=False))
    print(f"Rule gives rain shift = {shift_check} h; config forecast.rain_shift_h = {fc['rain_shift_h']}")
    if shift_check != fc["rain_shift_h"]:
        raise SystemExit("config.yml forecast.rain_shift_h does not match the timing check; update it.")
    shift = int(fc["rain_shift_h"])

    X_all = build_features(level, rain, lags, rain_shift_h=shift)
    h = level[GAUGE]

    # ------------------------------------------------ thresholds
    # The gauge base level jumps by about 1.2 m between 2016 and 2017 (see config). Thresholds are taken
    # from the hours of the regime that matches the test period (2017 only).
    ty0, ty1 = fc["threshold_years"]
    ty_lab = f"{ty0}" if ty0 == ty1 else f"{ty0}-{ty1}"
    thr_levels = h[(h.index.year >= ty0) & (h.index.year <= ty1)].dropna()
    c0, c1 = split_cfg["train"]   # the old training years, only for the comparison below
    cmp_levels = h[(h.index.year >= c0) & (h.index.year <= c1)].dropna()
    ph, pe = fc["high_percentile"], fc["event_percentile"]
    p_high, p_evt = (float(np.percentile(thr_levels, ph)), float(np.percentile(thr_levels, pe)))
    thr_rows = []
    for label, lv in ((f"{ty_lab} (used)", thr_levels), (f"{c0}-{c1} (not used)", cmp_levels)):
        for p in (ph, pe):
            thr_rows.append({"hours_from": label, "percentile": p, "level_m": float(np.percentile(lv, p)), "n_hours": len(lv)})
    pd.DataFrame(thr_rows).to_csv(PROCESSED_DIR / "forecast_thresholds.csv", index=False, float_format="%.4f")
    print(f"\nThresholds from {ty_lab} hours: P{ph}={p_high:.2f} m, P{pe}={p_evt:.2f} m (n={len(thr_levels)})")
    print(f"For comparison, {c0}-{c1}: P{ph}={np.percentile(cmp_levels, ph):.2f} m, "
          f"P{pe}={np.percentile(cmp_levels, pe):.2f} m (n={len(cmp_levels)})")

    abs_cols = absolute_level_columns(X_all.columns)
    all_cols = list(X_all.columns)
    rel_cols = [c for c in all_cols if c not in abs_cols]   # relative levels and changes: no absolute level
    print(f"Features: {len(all_cols)} in total; {len(abs_cols)} absolute-level ones excluded from lgbm: {abs_cols}")
    d0, d1 = split_cfg["development"]
    blocks = {(f"{a}" if a == b else f"{a}-{b}"): (a, b) for a, b in fc["cv_blocks"]}
    print(f"Development {d0}-{d1}, CV blocks: {list(blocks)}; test {split_cfg['test'][0]}-{split_cfg['test'][1]}")

    metric_rows, preds_out, event_rows, summary_rows, imp_rows = [], [], [], [], []
    sel_rows, cal_rows, cov_rows = [], [], []
    fig_pred, headline_of = {}, {}
    for H in fc["horizons_h"]:
        y = make_target(h, H)
        y_arr = y.to_numpy()
        ok = y.notna().to_numpy() & X_all["h"].notna().to_numpy()
        masks = split_masks(X_all.index, H, {"dev": (d0, d1), "test": split_cfg["test"]})
        idx = {k: np.where(m & ok)[0] for k, m in masks.items()}
        folds = [np.where(split_masks(X_all.index, H, {"b": rng})["b"] & ok)[0] for rng in blocks.values()]
        labs = list(blocks)
        print(f"\n=== H={H} h  rows with target: { {k: len(v) for k, v in idx.items()} }")
        print("CV block sizes:", dict(zip(labs, [len(f) for f in folds])))
        for yr in range(2015, 2026):
            in_year = (X_all.index.year == yr)
            role = "development" if d0 <= yr <= d1 else ("test" if split_cfg["test"][0] <= yr <= split_cfg["test"][1] else "none")
            blk = next((k for k, (a, b) in blocks.items() if a <= yr <= b), "")
            rows = int(np.isin(np.where(in_year)[0], idx["test" if role == "test" else "dev"]).sum()) if role != "none" else 0
            cov_rows.append({"year": yr, "role": role, "block": blk, "horizon_h": H, "rows_in_period": rows,
                             "gauge_hours": int(h[in_year].notna().sum()), "share_of_hours": float(h[in_year].notna().mean())})
        Xdev, ydev = X_all.iloc[idx["dev"]], y.iloc[idx["dev"]]
        Xte, yte = X_all.iloc[idx["test"]], y.iloc[idx["test"]]
        fold_n = [len(f) for f in folds]

        def sel(model, mses, ns, metric="mse_dh", **kw):
            # cv_mse holds the out-of-fold MSE of dh, or the pinball loss for the quantile models (see `metric`)
            for lab, m_, n_ in zip(labs, mses, ns):
                sel_rows.append({"horizon_h": H, "block": lab, "model": model, "n": int(n_), "metric": metric,
                                 "cv_mse": float(m_), **kw})
            sel_rows.append({"horizon_h": H, "block": "pooled", "model": model, "n": int(sum(ns)), "metric": metric,
                             "cv_mse": float(np.sum(np.array(mses) * np.array(ns)) / np.sum(ns)), **kw})

        # ---- persistence: dh = 0, so the MSE is the mean squared target
        sel("persistence", [float(np.mean(y_arr[f] ** 2)) for f in folds], fold_n)

        # ---- LightGBM: grid + trees by leave-one-block-out CV; the headline is the lower pooled out-of-fold MSE
        pick = {}
        for name, cols in (("lgbm", rel_cols), ("lgbm_abs", all_cols)):
            res = cv_lgb(X_all[cols], y_arr, folds, LGB_GRID, "l2", objective="l2")
            print(f"{name} CV (leaves, min_child, pooled OOF MSE, trees, fold trees):",
                  [(r["leaves"], r["min_child"], round(r["cv_mse"], 5), r["trees"], r["fold_trees"]) for r in res])
            pick[name] = min(res, key=lambda r: r["cv_mse"])
        headline = min(("lgbm", "lgbm_abs"), key=lambda m: pick[m]["cv_mse"])
        headline_of[H] = headline
        for name in ("lgbm", "lgbm_abs"):
            b_ = pick[name]
            sel(name, b_["fold_mse"], b_["fold_n"], leaves=b_["leaves"], min_child=b_["min_child"], trees=b_["trees"],
                chosen_headline=(name == headline))
        print(f"Headline (lower pooled OOF MSE of dh): {headline}  "
              f"[lgbm {pick['lgbm']['cv_mse']:.5f}, lgbm_abs {pick['lgbm_abs']['cv_mse']:.5f}]")
        boosters = {}
        for name, cols in (("lgbm", rel_cols), ("lgbm_abs", all_cols)):
            boosters[name] = fit_lgb_fixed(Xdev[cols], ydev, lgb_params(pick[name]["leaves"], pick[name]["min_child"], objective="l2"),
                                           pick[name]["trees"])

        # ---- Ridge: same features as lgbm (no absolute level); complete rows only. Columns missing in more
        # than half of the development rows are left out.
        miss = Xdev[rel_cols].isna().mean()
        ridge_cols = [c for c in rel_cols if miss[c] <= 0.5]
        print(f"Ridge uses {len(ridge_cols)}/{len(rel_cols)} features; left out: {sorted(set(rel_cols) - set(ridge_cols))}")
        Xc = X_all[ridge_cols]
        fold_c = [f[Xc.iloc[f].notna().all(axis=1).to_numpy()] for f in folds]
        ridge_res = {}
        for a in RIDGE_ALPHAS:
            mses = []
            for k, va in enumerate(fold_c):
                tr = np.concatenate([f for j, f in enumerate(fold_c) if j != k])
                sc_k = StandardScaler().fit(Xc.iloc[tr])
                m = Ridge(alpha=a).fit(sc_k.transform(Xc.iloc[tr]), y_arr[tr])
                mses.append(np.mean((m.predict(sc_k.transform(Xc.iloc[va])) - y_arr[va]) ** 2))
            ridge_res[a] = mses
        nc = [len(f) for f in fold_c]
        pooled = {a: float(np.sum(np.array(m_) * nc) / sum(nc)) for a, m_ in ridge_res.items()}
        best_a = min(pooled, key=pooled.get)
        sel("ridge", ridge_res[best_a], nc, alpha=best_a)
        sel("persistence_ridge_rows", [float(np.mean(y_arr[f] ** 2)) for f in fold_c], nc)   # reference on Ridge's own rows
        comp_dev = Xdev[ridge_cols].notna().all(axis=1).to_numpy()
        comp_te = Xte[ridge_cols].notna().all(axis=1).to_numpy()
        sc = StandardScaler().fit(Xdev[ridge_cols][comp_dev])
        ridge = Ridge(alpha=best_a).fit(sc.transform(Xdev[ridge_cols][comp_dev]), ydev[comp_dev])
        print(f"Ridge alpha={best_a} (pooled OOF MSE of dh {pooled[best_a]:.5f}); fitted on {int(comp_dev.sum())} complete rows; "
              f"complete test rows {int(comp_te.sum())}")

        # ---- quantile models: features and grid point of the headline model; CV only for the tree count
        qcols = rel_cols if headline == "lgbm" else all_cols
        leaves, mc = pick[headline]["leaves"], pick[headline]["min_child"]
        qtrees, qm = {}, {}
        for q in QUANTILES:
            r = cv_lgb(X_all[qcols], y_arr, folds, [(leaves, mc)], "quantile", objective="quantile", alpha=q)[0]
            qtrees[q] = r["trees"]
            sel(f"quantile_{q}", r["fold_mse"], r["fold_n"], metric="pinball_loss", leaves=leaves, min_child=mc, trees=r["trees"])
            qm[q] = fit_lgb_fixed(Xdev[qcols], ydev, lgb_params(leaves, mc, objective="quantile", alpha=q), r["trees"])
        print(f"Chosen: lgbm {pick['lgbm']['leaves']}/{pick['lgbm']['min_child']}/{pick['lgbm']['trees']} trees, "
              f"lgbm_abs {pick['lgbm_abs']['leaves']}/{pick['lgbm_abs']['min_child']}/{pick['lgbm_abs']['trees']} trees "
              f"(leaves/min_child/trees); quantiles on {headline} features, grid {leaves}/{mc}, trees {qtrees}")
        imp = pd.Series(boosters[headline].feature_importance("gain"), index=qcols)
        imp = (imp / imp.sum()).sort_values(ascending=False)
        imp_rows += [{"horizon_h": H, "model": headline, "feature": k, "gain_share": v} for k, v in imp.items()]

        # ---- out-of-fold quantile predictions (fixed tree count, so the left-out block is not used for
        # stopping); these are the calibration set. Each fold model sees less data than the final one.
        oof_idx = np.concatenate(folds)
        oof_q = np.zeros((len(oof_idx), 3))
        pos = 0
        for k, va in enumerate(folds):
            tr = np.concatenate([f for j, f in enumerate(folds) if j != k])
            for qi, q in enumerate(QUANTILES):
                bq = fit_lgb_fixed(X_all[qcols].iloc[tr], y_arr[tr], lgb_params(leaves, mc, objective="quantile", alpha=q), qtrees[q])
                oof_q[pos:pos + len(va), qi] = bq.predict(X_all[qcols].iloc[va])
            pos += len(va)
        h0o = X_all["h"].to_numpy()[oof_idx]
        oof_q = np.sort(h0o[:, None] + oof_q, axis=1)
        oof = pd.DataFrame({"h0": h0o, "obs": h0o + y_arr[oof_idx], "persistence": h0o, "lgbm_q50": oof_q[:, 1],
                            "q10_raw": oof_q[:, 0], "q90_raw": oof_q[:, 2]}, index=X_all.index[oof_idx])
        oof["block"] = np.repeat(labs, fold_n)
        oof["horizon_h"], oof["split"] = H, "cv"
        oof["valid_time"] = oof.index + pd.Timedelta(hours=H)

        # ---- test predictions (final models; nothing is fitted here)
        h0 = Xte["h"].to_numpy()
        te = pd.DataFrame({"h0": h0, "obs": h0 + yte.to_numpy(), "persistence": h0}, index=Xte.index)
        te["ridge"] = np.nan
        te.loc[comp_te, "ridge"] = h0[comp_te] + ridge.predict(sc.transform(Xte[ridge_cols][comp_te]))
        te["lgbm"] = h0 + boosters["lgbm"].predict(Xte[rel_cols])
        te["lgbm_abs"] = h0 + boosters["lgbm_abs"].predict(Xte[all_cols])
        qp = np.sort(np.column_stack([h0 + qm[q].predict(Xte[qcols]) for q in QUANTILES]), axis=1)
        te["q10_raw"], te["lgbm_q50"], te["q90_raw"] = qp[:, 0], qp[:, 1], qp[:, 2]
        te["common"] = comp_te
        te["horizon_h"], te["split"] = H, "test"
        te["valid_time"] = te.index + pd.Timedelta(hours=H)
        dfs = {"cv": oof, "test": te}

        # ---- cross-conformal CQR on the out-of-fold predictions, Mondrian by predicted median dh at the origin
        medd = (oof["lgbm_q50"] - oof["h0"]).to_numpy()
        edges = mondrian_edges(medd, MONDRIAN_EDGES, MIN_BIN_ROWS)
        labels = bin_labels(edges)
        g_cv = mondrian_group(medd, edges)
        corr = cqr_corrections(oof["q10_raw"], oof["q90_raw"], oof["obs"], g_cv, len(edges) + 1, CQR_ALPHA)
        print("Mondrian bins of predicted median dh, rows and CQR correction (m):",
              [(labels[i], int((g_cv == i).sum()), round(float(corr[i]), 3)) for i in range(len(labels))])
        for i, lab in enumerate(labels):
            cal_rows.append({"horizon_h": H, "bin": lab, "n_cv_rows": int((g_cv == i).sum()), "correction_m": float(corr[i])})
        for split, df in dfs.items():
            g = mondrian_group((df["lgbm_q50"] - df["h0"]).to_numpy(), edges)
            df["q10_cal"], df["q90_cal"] = cqr_apply(df["q10_raw"], df["q90_raw"], g, corr)
            df["bin"] = np.array(labels)[g]
            preds_out.append(df.reset_index(names="origin_time"))

        for split, df in dfs.items():
            # "common" = rows where Ridge exists (all models comparable); "all_rows" = no Ridge
            if split == "test":
                samples = (("common", df["common"].to_numpy()), ("all_rows", np.ones(len(df), bool)))
            else:
                samples = (("all_rows", np.ones(len(df), bool)),)
            for sample, sel_m in samples:
                sub = df[sel_m]
                if split == "cv":
                    models = ["persistence", "lgbm_q50"]
                else:
                    models = MODELS if sample == "common" else [m for m in MODELS if m != "ridge"]
                subsets = {"all": np.ones(len(sub), bool),
                           "high": (sub["obs"] >= p_high).to_numpy(),
                           "rise": ((sub["obs"] - sub["h0"]) > fc["rise_threshold_m"]).to_numpy()}
                if split == "test":
                    for yr in range(split_cfg["test"][0], split_cfg["test"][1] + 1):   # per-year view
                        ym = (sub.index.year == yr)
                        if ym.sum() > 0:
                            subsets[f"year{yr}"] = ym
                for mname in models:
                    for sname, sm in subsets.items():
                        s_ = sub[sm]
                        r = level_metrics(s_["obs"], s_[mname], s_["persistence"])
                        r.update(split=split, horizon_h=H, model=mname, sample=sample, subset=sname,
                                 cov_raw=np.nan, width_raw_m=np.nan, cov_cal=np.nan, width_cal_m=np.nan,
                                 interval_note="")
                        if mname == "lgbm_q50" and len(s_):
                            r.update(interval_stats(s_))
                            r["interval_note"] = ("cv = out-of-fold rows, the calibration set (in-sample for the calibrated interval)"
                                                  if split == "cv" else "test = out of sample")
                        metric_rows.append(r)

        # events (test, all rows, no Ridge): peaks, hourly hits, onsets
        lo = pd.Timestamp(f"{split_cfg['test'][0]}-01-01")
        hi = pd.Timestamp(f"{split_cfg['test'][1] + 1}-01-01")
        h_obs = h[(h.index >= lo) & (h.index < hi)]
        peaks = peak_events(h_obs, p_evt)
        # Onset: upward crossings of the event threshold in the observed series. Persistence is ~0 by
        # construction: its forecast valid at T is h(T-H), and a crossing needs h(T-1) < threshold, so
        # it can only "warn" a crossing that follows a dip below the threshold within H hours.
        cross = onset_crossings(h_obs, p_evt)
        pv = te.set_index("valid_time")
        for mname in EVENT_MODELS:
            ev = event_errors(peaks, h_obs, pv[mname].reindex(h_obs.index), p_evt)
            ev.insert(0, "model", mname)
            ev.insert(0, "horizon_h", H)
            ev.insert(0, "split", "test")
            event_rows.append(ev)
            oe, pe_ = pv["obs"] >= p_evt, pv[mname] >= p_evt
            hits, missed, fa = int((oe & pe_).sum()), int((oe & ~pe_).sum()), int((~oe & pe_).sum())
            row = {"split": "test", "horizon_h": H, "model": mname, "n_peaks": len(peaks),
                   "peaks_with_forecast": int(ev["pred_peak"].notna().sum()),
                   "mean_peak_error_m": float(ev["peak_error_m"].mean()),
                   "mean_abs_peak_error_m": float(ev["peak_error_m"].abs().mean()),
                   "mean_lag_h": float(ev["lag_h"].mean()),
                   "hours_hit": hits, "hours_missed": missed, "hours_false_alarm": fa,
                   "POD": hits / (hits + missed) if hits + missed else np.nan,
                   "FAR": fa / (hits + fa) if hits + fa else np.nan,
                   "CSI": hits / (hits + missed + fa) if hits + missed + fa else np.nan}
            row.update(onset_pod(cross, pv[mname], p_evt))
            summary_rows.append(row)
        fig_pred[H] = te

    # ------------------------------------------------ outputs
    cols = ["split", "horizon_h", "model", "sample", "subset", "n", "rmse", "mae", "nse", "kge", "skill",
            "cov_raw", "width_raw_m", "cov_cal", "width_cal_m", "interval_note"]
    metrics = pd.DataFrame(metric_rows)[cols]
    metrics.to_csv(PROCESSED_DIR / "forecast_metrics.csv", index=False, float_format="%.4f")
    pd.concat(event_rows).to_csv(PROCESSED_DIR / "forecast_events.csv", index=False, float_format="%.4f")
    summ = pd.DataFrame(summary_rows)
    summ.to_csv(PROCESSED_DIR / "forecast_event_summary.csv", index=False, float_format="%.4f")
    imp_df = pd.DataFrame(imp_rows)
    imp_df.to_csv(PROCESSED_DIR / "forecast_feature_importance.csv", index=False, float_format="%.5f")
    pd.concat(preds_out).to_csv(PROCESSED_DIR / "forecast_predictions.csv", index=False, float_format="%.4f")
    selection = pd.DataFrame(sel_rows)
    selection["chosen_headline"] = selection["chosen_headline"].astype(object).where(selection["chosen_headline"].notna(), "")
    # CV skill on dh: 1 - MSE / MSE of persistence on the same rows (Ridge: persistence on Ridge's own rows)
    ref_name = {"lgbm": "persistence", "lgbm_abs": "persistence", "ridge": "persistence_ridge_rows"}
    ref = selection[selection.model.isin(["persistence", "persistence_ridge_rows"])].set_index(["horizon_h", "block", "model"])["cv_mse"]
    selection["cv_skill_dh"] = [1 - r_.cv_mse / ref[(r_.horizon_h, r_.block, ref_name[r_.model])] if r_.model in ref_name else np.nan
                                for r_ in selection.itertuples()]
    selection.to_csv(PROCESSED_DIR / "forecast_model_selection.csv", index=False, float_format="%.5f")
    pd.DataFrame(cal_rows).to_csv(PROCESSED_DIR / "forecast_calibration.csv", index=False, float_format="%.4f")
    cov = pd.DataFrame(cov_rows)
    cov.to_csv(PROCESSED_DIR / "forecast_split_coverage.csv", index=False, float_format="%.4f")

    # ------------------------------------------------ printed headline
    pd.set_option("display.width", 220)
    test_rows = cov[(cov.role == "test")].groupby("year")["rows_in_period"].sum()
    print(f"\nShare of test rows (both horizons) from 2023: {test_rows.get(2023, 0) / test_rows.sum():.3f}")
    print("\n=== Cross-validation (leave-one-block-out), MSE of dh, pooled out-of-fold ===")
    pool = selection[selection.block == "pooled"].pivot_table(index="horizon_h", columns="model", values="cv_mse")
    print(pool[[c for c in ("persistence", "persistence_ridge_rows", "ridge", "lgbm", "lgbm_abs") if c in pool]].round(5).to_string())
    sk = selection[(selection.block == "pooled") & selection.cv_skill_dh.notna()].pivot_table(index="horizon_h", columns="model", values="cv_skill_dh")
    print("CV skill on dh (ridge vs persistence on Ridge's own rows; lgbm models vs persistence on all rows):\n", sk.round(3).to_string())
    print("Headline chosen before looking at test:", headline_of)
    print("\n=== Test period, skill vs persistence (1 - MSE ratio on the level) ===")
    for H in fc["horizons_h"]:
        t = metrics[(metrics.split == "test") & (metrics.horizon_h == H)]
        lines = []
        for m in HEADLINE:
            samp = "common" if m == "ridge" else "all_rows"
            tm = t[(t.model == m) & (t["sample"] == samp)].set_index("subset")
            if tm.empty:
                continue
            g = lambda k: tm["skill"].get(k, np.nan)
            lines.append({"model": m, "n_all": int(tm["n"].get("all", 0)), "all": g("all"), "high": g("high"),
                          "rise": g("rise"), **{f"y{yr}": g(f"year{yr}") for yr in (2023, 2024, 2025)}})
        print(f"\n+{H} h  headline = {headline_of[H]}  (ridge is scored only on its complete-feature rows, n shown)")
        print(pd.DataFrame(lines).round(3).to_string(index=False))
    t = metrics[(metrics.model == "lgbm_q50") & (metrics["sample"] == "all_rows") & metrics.subset.isin(["all", "high", "rise"])]
    print("\nInterval 10-90 % (cv = calibration set, in-sample):\n",
          t[["split", "horizon_h", "subset", "n", "cov_raw", "width_raw_m", "cov_cal", "width_cal_m"]].round(3).to_string(index=False))
    print("\nEvents (threshold P%d of %s hours = %.2f m):\n" % (pe, ty_lab, p_evt), summ.round(3).to_string(index=False))
    print("\nTop importances (headline model):\n", imp_df.groupby("horizon_h").head(8).round(3).to_string(index=False))

    # ------------------------------------------------ figures
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    grid = pd.date_range("2023-03-01", "2023-03-31 23:00", freq="h")
    for H, df in fig_pred.items():
        pv = df.set_index("valid_time").reindex(grid)   # reindex leaves NaN, so gaps are not joined
        fig, ax = plt.subplots(figsize=(11, 4.5))
        ax.fill_between(grid, pv["q10_cal"], pv["q90_cal"], color="tab:blue", alpha=0.25, linewidth=0,
                        label="LightGBM quantiles 10-90 % (calibrated)")
        ax.plot(grid, h.reindex(grid), color="black", lw=1.4, label="Observed")
        ax.plot(grid, pv["persistence"], color="tab:gray", lw=1, ls="--", label="Persistence")
        ax.plot(grid, pv["lgbm_q50"], color="tab:blue", lw=1.0, label="lgbm_q50")
        ax.plot(grid, pv[headline_of[H]], color="tab:orange", lw=1.2, label=f"{headline_of[H]} (headline)")
        ax.axhline(p_evt, color="tab:red", lw=0.8, ls=":", label=f"P{pe} of {ty_lab} hours")
        ax.set_ylabel("Level at Tambo Grande (m)")
        ax.set_title(f"+{H} h forecast, March 2023 (test period; gaps are not joined)")
        ax.legend(ncol=3, fontsize=8)
        ax.grid(alpha=0.3)
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"forecast_march2023_h{H}.png", dpi=150)
        plt.close(fig)

    # LightGBM variants: all rows with a target. Ridge: only the complete-feature rows (small sample).
    order = ["ridge", "lgbm", "lgbm_abs", "lgbm_q50"]
    t = metrics[(metrics.split == "test") & metrics.subset.isin(["all", "high", "rise"]) &
                (((metrics["sample"] == "all_rows") & metrics.model.isin(order[1:]))
                 | ((metrics["sample"] == "common") & (metrics.model == "ridge")))]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, sub, title in zip(axes, ("all", "high", "rise"),
                              ("All hours", f"High hours (obs >= P{ph})", f"Rises (> {fc['rise_threshold_m']} m in H h)")):
        d = t[t.subset == sub].pivot(index="model", columns="horizon_h", values="skill").reindex(order)
        if len(set(headline_of.values())) == 1:
            d.index = [f"{m} (headline)" if m == next(iter(headline_of.values())) else m for m in d.index]
        d.plot.bar(ax=ax, rot=15)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("")
        ax.legend(title="Horizon (h)")
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("Skill vs persistence (1 - MSE ratio), test")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.text(0.5, 0.01, "Ridge is scored only on its complete-feature rows (see forecast_metrics.csv, sample=common)",
             ha="center", fontsize=8)
    fig.savefig(FIGURES_DIR / "forecast_skill.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, H in zip(axes, fc["horizons_h"]):
        d = imp_df[imp_df.horizon_h == H].head(15).iloc[::-1]
        ax.barh(d["feature"], d["gain_share"])
        ax.set_title(f"{headline_of[H]} gain importance, +{H} h")
        ax.set_xlabel("Share of total gain")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "forecast_importance.png", dpi=150)
    plt.close(fig)
    print("\nWrote", rel(PROCESSED_DIR / "forecast_metrics.csv"), "and figures in", rel(FIGURES_DIR))


if __name__ == "__main__":
    main()
