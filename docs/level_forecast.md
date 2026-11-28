# River level forecast at the Tambo Grande gauge (+6 h and +12 h)

Script `scripts/10_level_forecast.py`, code `src/tambogrande_flood/forecast.py`, settings in `config.yml` (section `forecast`). Every number below comes from a CSV in `data/processed/` (named in each section).

## How to run

From the repo root, with the `tambogrande-flood` conda environment first on the PATH (`<env>`, `<env>/Library/bin`, `<env>/Scripts`) and `MKL_THREADING_LAYER=SEQUENTIAL` set (without it numpy's matrix products crash in this environment):
`MKL_THREADING_LAYER=SEQUENTIAL <env>/python.exe -I scripts/10_level_forecast.py` and `MKL_THREADING_LAYER=SEQUENTIAL <env>/python.exe -m pytest -q`. The script takes a few minutes.

## Data and gauge

* Gauge: SENAMHI 47E0522C, Tambo Grande, Piura River. Hourly automatic readings 2015-2025 from the gauge, five upstream level stations and 16 rain stations (`senamhi_hourly_2015_2025.csv`).
* Readings outside physical limits (level -1 to 10 m, rain 0 to 150 mm/h) are treated as missing. Nothing is filled or interpolated.
* Coverage by year (`forecast_split_coverage.csv`); the gauge has no data in 2022:

| | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Role | dev | dev | dev | dev | dev | dev | dev | none | test | test | test |
| CV block | 2015 | 2016 | 2017 | 2018-19 | 2018-19 | 2020-21 | 2020-21 | | | | |
| Hours with level | 8361 | 5812 | 4450 | 821 | 2275 | 336 | 348 | 0 | 7004 | 1525 | 635 |
| Rows +6 h | 8231 | 5715 | 4404 | 698 | 2228 | 312 | 341 | 0 | 6929 | 1462 | 614 |

## Target

dh = h(t+H) - h(t), H = 6 and 12 h; the forecast level is h(t) + dh with the observed h(t). Skill is 1 - MSE / MSE of persistence (dh = 0) on the level. Subsets: all rows; high (observed level at t+H at or above P90); rise (observed rise above 0.3 m over H hours).

## Features (48, all from data at or before t)

* Gauge: level h, relative level h_rel, changes over 1, 3 and 6 h.
* Upstream stations: level, relative level, changes over 1, 3 and 6 h. Only Puente Nacara (47E0415A, 5 h, correlation 0.38) has a clear travel time, so only it gets lagged levels, relative levels and 3 h changes at lags 2, 5 and 8 h. Stations with correlation under 0.2 get no lag features.
* Relative level: h minus the minimum of the previous 720 h including t (at least 72 hours present). It reduces the effect of a shift of the gauge reference level.
* Rain: basin mean over the stations reporting in the hour (undefined with fewer than 3), number of stations, sums over 3, 6, 12 and 24 h (every hour needed) and over 7 and 30 days (at least 80 % of the hours present; mean of the valid hours times the window length). Rain is delayed by `rain_shift_h` (see Time conventions).
* Month as sine and cosine.
* `lgbm` and Ridge use no absolute level (no `h`, no upstream `_h` or `_h_lag*`: 39 features, Ridge 35 after dropping columns missing in over half of the rows); `lgbm_abs` uses all 48. The quantile models use the feature set of the headline model.

## Split and why

Development = every non-test year (2015-2021); test = 2023-2025, only scored. The first design trained on 2015-2017 and used 2018-2021 for validation. That left nothing after the 2016-2017 base-level shift in any fit and let one extreme year (2017) decide the tuning, so all development years are now used in a leave-one-block-out CV. Blocks: 2015, 2016, 2017, 2018-2019, 2020-2021; a row belongs to a block only if t and t+H are both inside it (rows across a block boundary are left out of the CV and kept for the final fit). The gauge base level shifts by about 1.2 m between 2016 and 2017 (dry-season minimum of the gauge level 0.23 m in 2015, -0.17 m in 2016, 1.37 m in 2017, 1.51 m in 2023; `gauge_level_yearly.csv`), so the "high" (P90) and event (P95) thresholds use the hours of 2017 only: 5.40 m and 6.04 m (4450 hours). The 2015-2017 values would have been 3.07 m and 4.47 m (`forecast_thresholds.csv`). The yearly minima of 2021 and 2025 are 3.02 m, but those years are observed only in the wet season (`gauge_level_yearly.csv` has no dry-season values for them), so this cannot be told apart from a second base change.

## Model selection (`forecast_model_selection.csv`)

For each LightGBM grid point, models are fitted on four blocks with early stopping on the fifth. The grid point is the one with the lowest pooled out-of-fold MSE of dh; trees = rounded mean of the five fold best iterations; the final model is refitted on all development rows with that fixed tree count. Quantile models (0.1, 0.5, 0.9) use the grid point and features of the headline model and CV only for the tree count. The Ridge alpha is chosen the same way. The headline is the one of `lgbm` (relative levels) and `lgbm_abs` with the lower pooled out-of-fold MSE at each horizon, fixed before the test was scored; the test is reported for both. Out-of-fold MSE of dh (n in brackets; Ridge only exists on rows with all features, so its n is smaller and its MSE is not comparable with the others):

| H | Model | 2015 | 2016 | 2017 | 2018-19 | 2020-21 | Pooled |
|---|---|---|---|---|---|---|---|
| 6 | persistence (n) | 0.00341 (8225) | 0.04756 (5715) | 0.05465 (4404) | 0.03344 (2926) | 0.04536 (653) | 0.03047 (21923) |
| 6 | ridge (n) | 0.00033 (3527) | 0.00368 (4195) | 0.01754 (796) | 0.03107 (1553) | 0.02611 (107) | 0.00802 (10178) |
| 6 | lgbm | 0.00278 | 0.04611 | 0.02837 | 0.01978 | 0.01627 | 0.02189 |
| 6 | lgbm_abs | 0.00253 | 0.04609 | 0.03375 | 0.01941 | 0.01627 | 0.02282 |
| 12 | persistence (n) | 0.00933 (8204) | 0.09762 (5679) | 0.14797 (4386) | 0.07721 (2834) | 0.15127 (623) | 0.07332 (21726) |
| 12 | ridge (n) | 0.00110 (3512) | 0.03120 (4181) | 0.05712 (784) | 0.06744 (1496) | 0.05096 (107) | 0.02832 (10080) |
| 12 | lgbm | 0.00834 | 0.09457 | 0.10238 | 0.04219 | 0.07036 | 0.05606 |
| 12 | lgbm_abs | 0.00859 | 0.09402 | 0.11375 | 0.04758 | 0.07780 | 0.05922 |

On Ridge's own rows persistence has a pooled MSE of 0.01080 (+6 h) and 0.03653 (+12 h), so Ridge's CV skill on dh is 0.258 and 0.225; lgbm 0.282 and 0.235, lgbm_abs 0.251 and 0.192 (all vs persistence on all rows; `cv_skill_dh` in the CSV). Headline: `lgbm` at both horizons. Chosen: +6 h lgbm 15 leaves, min child 200, 417 trees; lgbm_abs 15 / 200 / 564; quantile trees 287 / 781 / 191; Ridge alpha 10000. +12 h lgbm 7 / 100 / 370; lgbm_abs 31 / 100 / 108; quantile trees 411 / 853 / 222; Ridge alpha 1000. Fold best iterations vary from a few trees to over a thousand, so the tree counts are uncertain. The headline choice is weak: `lgbm` is better than `lgbm_abs` by 4 % (+6 h) and 5 % (+12 h) of the pooled out-of-fold MSE; at +6 h only the 2017 block clearly favours it (2015, 2016 and 2018-19 favour `lgbm_abs`, 2020-21 is equal), at +12 h it is better in 4 of 5 blocks but the 2017 block gives the largest part of the gap. These MSEs are optimistic because early stopping uses the scored block, and the quantile rows of the CSV hold the pinball loss, not an MSE (column `metric`).

## Interval calibration (`forecast_calibration.csv`)

Cross-conformal CQR (Romano et al., 2019): each block gets out-of-fold quantile predictions from models fitted on the other four blocks with the final tree counts (no early stopping on the left-out block). The correction is computed on all out-of-fold rows, Mondrian by bins of the predicted median dh at the origin, (-inf, 0.05], (0.05, 0.30], (0.30, inf) m, merging a bin with its neighbour if it has fewer than 50 rows (no merge was needed), and applied to the test intervals of the final model. The out-of-fold models are trained on less data than the final one (the usual CV+ approximation). Corrections: +6 h 0.0017, 0.0559, 0.0256 m; +12 h 0.0027, 0.1013, 0.1869 m (rows per bin 20902 / 811 / 210 at +6 h, 20389 / 885 / 452 at +12 h). Nothing is tuned on test. The CV coverage is in-sample for the calibrated interval. The global (all rows) interval over-covers on test (0.868 and 0.890 against the nominal 0.80), while the high and rise subsets under-cover.

## Time conventions

* SENAMHI times are taken as local time, UTC-5 (`senamhi.utc_offset_h`; the API gives no time zone).
* The level at hour t is the reading at that hour.
* Rain: the script compares the SENAMHI basin rain labelled t with hourly IMERG (built from the half-hour starts, local = UTC - 5) in March 2023 (`rain_timing_check.csv`). Correlation with (t-2, t-1]: 0.7248 (598 hours); (t-1, t]: 0.7701 (599); (t, t+1]: 0.7735 (600). The best window is (t, t+1] by only 0.003 (under 0.02) and it is not (t-1, t], so the rule gives `forecast.rain_shift_h = 1`: rain labelled t is used from t+1 on. The script stops if the config value and the check disagree. The check uses IMERG of March 2023, which lies in the test period (rain only, no level data), so `rain_shift_h` was set with test-period rain.

## Results on test (`forecast_metrics.csv`, `forecast_event_summary.csv`)

Skill vs persistence. Ridge is scored only on rows where all its features exist (n = 560); the rest on all rows. `lgbm_q50` is the median of the quantile model.

| H | Model | n | All | High | Rise | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|
| 6 | ridge | 560 | 0.349 | 0.407 | 0.489 | 0.364 | -0.116 | |
| 6 | lgbm | 9005 | 0.400 | 0.567 | 0.671 | 0.401 | 0.324 | 0.479 |
| 6 | lgbm_abs | 9005 | 0.552 | 0.620 | 0.652 | 0.567 | 0.395 | 0.566 |
| 6 | lgbm_q50 | 9005 | 0.526 | 0.521 | 0.533 | 0.542 | 0.275 | 0.638 |
| 12 | ridge | 560 | 0.262 | 0.284 | 0.347 | 0.270 | -0.103 | |
| 12 | lgbm | 8942 | 0.313 | 0.419 | 0.539 | 0.284 | 0.520 | 0.407 |
| 12 | lgbm_abs | 8942 | 0.436 | 0.423 | 0.428 | 0.427 | 0.504 | 0.455 |
| 12 | lgbm_q50 | 8942 | 0.407 | 0.409 | 0.441 | 0.380 | 0.542 | 0.558 |

10-90 % interval, raw and calibrated (cv = out-of-fold rows, the calibration set; test is out of sample):

| H | Subset | Test cov. raw | Test cov. cal. | Test width raw / cal. (m) | CV cov. raw | CV cov. cal. |
|---|---|---|---|---|---|---|
| 6 | all | 0.843 | 0.868 | 0.140 / 0.150 | 0.751 | 0.800 |
| 6 | high | 0.592 | 0.636 | 0.666 / 0.720 | 0.635 | 0.648 |
| 6 | rise | 0.625 | 0.649 | 0.750 / 0.814 | 0.375 | 0.413 |
| 12 | all | 0.866 | 0.890 | 0.248 / 0.277 | 0.758 | 0.800 |
| 12 | high | 0.638 | 0.692 | 1.174 / 1.403 | 0.542 | 0.590 |
| 12 | rise | 0.678 | 0.718 | 1.064 / 1.317 | 0.424 | 0.485 |

Events at the P95 threshold (6.04 m). Hourly hits, misses and false alarms are counted on the hours with a valid forecast. Onset: upward crossings of the threshold in the observed series, at least 48 h apart; a crossing is warned if the forecast valid at T (issued at T-H) is at or above the threshold. Persistence is near 0 on onsets by construction. All 8 peaks and 9 crossings fall between 8 March and 27 April 2023 (one season), and the onset POD rests on 8 cases at +6 h and 7 at +12 h.

| H | Model | POD | FAR | CSI | Crossings (with forecast) | Onset POD |
|---|---|---|---|---|---|---|
| 6 | persistence | 0.738 | 0.265 | 0.583 | 9 (8) | 0.000 |
| 6 | lgbm | 0.890 | 0.267 | 0.673 | 9 (8) | 0.375 |
| 6 | lgbm_abs | 0.886 | 0.188 | 0.735 | 9 (8) | 0.500 |
| 12 | persistence | 0.591 | 0.431 | 0.408 | 9 (7) | 0.143 |
| 12 | lgbm | 0.828 | 0.419 | 0.519 | 9 (7) | 0.286 |
| 12 | lgbm_abs | 0.798 | 0.280 | 0.609 | 9 (7) | 0.286 |

## Limitations

* Sparse coverage: the gauge has no level data in 2022, and 2018-2021 has only 3579 development rows (+6 h) in fragments; the 2020-2021 block has 653 rows.
* The 2016-2017 base shift: the relative levels reduce but do not remove it. The headline `lgbm` is the weakest of the LightGBM variants on all hours at both horizons (0.400 vs 0.552 for `lgbm_abs` at +6 h, 0.313 vs 0.436 at +12 h), although it had the better out-of-fold MSE. It is best on rise hours (0.671 vs 0.652 at +6 h, 0.539 vs 0.428 at +12 h). It overestimates event peaks (mean peak error +0.23 m at +6 h, +0.41 m at +12 h, against +0.13 m and -0.04 m for `lgbm_abs`) and its +12 h false alarm ratio is 0.419 against 0.280. So the absolute level still helps in the test regime (base level close to 2017).
* Test is dominated by 2023: 6929 of 9005 rows (+6 h) and 6902 of 8942 (+12 h) (`forecast_split_coverage.csv`). Skill varies by year.
* Ridge is scored on 560 test rows only (no 2025 rows), so its numbers are less precise.
* Sharp rises: the models react after the level starts to move. On 8 and 24 March 2023 the observed level rises 2-3 m in under 12 hours and the forecast (median and interval) stays near the pre-rise level until the rise is under way. Calibrated test coverage on high hours and rises is 0.64-0.72, below the nominal 0.8.
* Levels only: the forecast is a river level, not a discharge, and no flood extent is forecast.
