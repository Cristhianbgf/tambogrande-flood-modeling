# HEC-HMS 4.14 event model: Piura River to Tambo Grande

Event model of the Piura River basin (6 393 km2) up to the SENAMHI gauge Tambo Grande (47E0522C), built and run by script and
openable in the HEC-HMS GUI. `[M#]` points to the HEC-HMS 4.14 User's Manual pages listed at the end. Three calibrations are kept:
Global_v1 (six global multipliers), grouped-1 (eight group multipliers, run `Calibrated` of the earlier projects) and **revised-2**
(this document), which replaces the Recession baseflow and the warm-up rule and is judged on seasons it did not see.

## 1. What the model is
- **Elements** (17): 6 subbasins (cut at the 6 hydrometric stations from MERIT Hydro, script 11), 6 junctions and 5 Lag reaches. The four
  upstream subbasins reach `J_Nacara` through their reach; `J_Nacara` reaches `J_Tambo_Grande`.
- **Methods**: Simple Canopy [M20], Deficit and Constant loss [M6], Clark unit hydrograph [M7], Lag reach [M9], Specified Hyetograph [M12]
  (Thiessen mean of the SENAMHI gauges that report each hour, script 12 and 17) and Monthly Average ET [M21]. Baseflow [M8]: **Linear Reservoir,
  one layer, fed by the Deficit and Constant percolation (revised-2)**; Recession (Global_v1, grouped-1).
- **Time**: local time (UTC-5), 1 h; rain stamped `t` is the depth in (t-1, t]. Both are assumptions.
- **Projects**: `hec/hms/tambogrande_seasons` (revised-2 and the older models on the same seasons; scripts 17-20), and the earlier
  `hec/hms/tambogrande_2023` (March 2023) and `hec/hms/tambogrande_feb2024` (February 2024), which keep their runs `Initial`, `Global_v1`, `Calibrated`,
  `Calibrated_q05`, `Calibrated_q15`.

## 2. Why revision 2
The grouped-1 calibration fitted March 2023 (NSE 0.89) but failed the blind February 2024 test (NSE 0.24, PBIAS -50.4 %, daily volume -59.0 % against CAMELS-PE).
Three causes were diagnosed and are the only structural changes:
1. **Baseflow.** Recession baseflow cannot be recharged; in a two-month run the simulated baseflow decayed to about 1 m3/s while the observed flow was 25-45 m3/s.
   It is replaced by a Linear Reservoir (one layer, routing coefficient in hours, one value for all subbasins) fed by the Deficit and Constant percolation.
   A test run in HEC-HMS 4.14 confirmed that the percolation reaches the reservoir (baseflow rises after rain and recedes with the coefficient). The file keys
   (`GW-1 Baseflow Fraction`, `GW-1 Number Reservoirs`, `GW-1 Routing Coefficient`, `GW-1 Initial Baseflow`) were taken from the HMS 4.14 sample project and its program files.
2. **Warm-up.** "Initial deficit = maximum deficit" at the start with the maximum deficit at its bound froze the rise. Every revised run now starts on
   **1 November of the previous year** (end of the dry season) with the initial deficit equal to the maximum deficit and the initial Linear Reservoir outflow equal to one
   **November climatology**: the mean of all 89 November CAMELS-PE days available (years 2015, 2023, 2024) =
   8.24 m3/s, shared by subbasin area. The same value is used for every season (also where a November value exists), so all seasons are treated alike;
   the observed November flow is low and the climatology is not the flow of that particular November. Spin-up hours are never scored. The parameter "initial deficit fraction" is dropped.
3. **Observation.** The 2023 rating curve is biased on 2024 (-22 to -27 % on flood days against CAMELS-PE). CAMELS-PE daily flow (SENAMHI, independent of our rating
   curve) is the primary observation everywhere except the March 2023 hourly calibration window.

## 3. Parameters and sources
Starting values and sources: `data/processed/hms/parameter_sources.csv` (constant rate from SoilGrids texture and Rawls et al. 1983; maximum deficit = available water x 0.5 m root
depth (assumption); impervious % from WorldCover; Clark Tc = median of Kirpich, Temez and SCS lag, R = Tc; reach lag = MERIT path length / 2.5 m/s; PET from TerraClimate,
Abatzoglou et al. 2018, for every simulated month; canopy storage 0.96-1.35 mm without a source). CAMELS-PE v1.0.1 daily flow (Llauca, Montesinos-Caceres, Gutierrez-Reynaga
and Lavado-Casimiro, 2026; Zenodo doi:10.5281/zenodo.21195425; CC BY 4.0), station PE_47E0522C, flow_obs only: `camels_pe_PE_47E0522C_daily_flow.csv`
(converted to m3/s with the CAMELS-PE area 6 392.086 km2). TerraClimate PET for January-April 2025 is not published in Earth Engine (the collection ends in 2024-12); the mean of 2015-2024 of the same month is used and declared.

## 4. Calibration of revised-2 (`scripts/18_calibrate_revised2.py`)
Seasons: (a) March 2023, hourly NSE on 08MAR2023 00:00-19MAR2023 00:00 against the rating-curve flow; (b) February 2024, daily NSE on 2024-02-01 to 2024-02-29 against CAMELS-PE
(observed days only). Objective = 0.5 NSE(a) + 0.5 NSE(b). Both runs start on 1 November of the previous year. February 2024 is labelled **used in calibration**.
Parameters are group multipliers (upland = Corral del Medio, Salitral, Hacienda Barrios, San Pedro; lowland = Nacara, Tambo Grande); the bounds were fixed before any result.
Optimiser: scipy differential evolution (seed 42, population 40, 9 generations) then Nelder-Mead (at most 100): **500 evaluations** (400 differential evolution, 100 Nelder-Mead), each = both calibration runs.
Best objective 0.858 (NSE a 0.819, NSE b 0.896) at evaluation 500. History: `calibration_history_revised2.csv`.
Parameters within 2 % of a bound: tc_up (upper bound, 2.968); gw_coef_h (upper bound, 4811).

| parameter | lower_bound | upper_bound | start_value | calibrated_value | unit | within 2 % of a bound (log range) |
|---|---|---|---|---|---|---|
| tc_up | 0.3 | 3 | 1 | 2.968 | x start | upper |
| tc_low | 0.2 | 3 | 1 | 0.4931 | x start | no |
| r_ratio | 0.2 | 4 | 1 | 3.595 | ratio | no |
| cr_up | 0.25 | 4 | 1 | 0.3976 | x start | no |
| cr_low | 0.25 | 4 | 1 | 1.717 | x start | no |
| max_deficit | 0.5 | 3 | 1 | 2.218 | x start | no |
| reach_lag | 0.5 | 2.5 | 1 | 0.759 | x start | no |
| gw_coef_h | 50 | 5000 | 500 | 4811 | hours | upper |

Parameters are frozen from here: nothing was changed after any validation run.

## 5. Season inclusion (rule fixed before any validation run; the table written at 01:09, before the first simulation, is kept in `outputs/logs/before_rain_range_qc/season_inclusion.csv`; the current `season_inclusion.csv` was regenerated after the rain range filter with identical content)
A season is scored from 1 January to 30 April (or the last CAMELS-PE day, 12 April 2025) and enters the blind validation if at least 95 % of its scored hours have 3 or more rain gauges
reporting (the 21-gauge pipeline set, 5-20 km buffer) and CAMELS-PE has flow on at least 50 % of its scored days; scores use the CAMELS-PE days that exist. **The rule changed from
80 % to 50 % of CAMELS-PE days after looking at the CAMELS-PE coverage (data availability only) and before any revision 2 simulation**, because 80 % left a single blind season.
2015 is excluded (no rain record for its November-December 2014 spin-up). 2017, the extreme El Nino costero season, is kept and reported apart and in the pooled metrics.

| season | window | % hours with >= 3 gauges | hours with no gauge | % CAMELS-PE days | CAMELS-PE days | included |
|---|---|---|---|---|---|---|
| 2016 | 01-01 to 04-30 | 98.7 | 21 | 99.2 | 120/121 | yes |
| 2017 | 01-01 to 04-30 | 100.0 | 0 | 62.5 | 75/120 | yes |
| 2018 | 01-01 to 04-30 | 100.0 | 1 | 79.2 | 95/120 | yes |
| 2019 | 01-01 to 04-30 | 100.0 | 0 | 79.2 | 95/120 | yes |
| 2020 | 01-01 to 04-30 | 100.0 | 0 | 34.7 | 42/121 | no |
| 2021 | 01-01 to 04-30 | 100.0 | 0 | 16.7 | 20/120 | no |
| 2022 | 01-01 to 04-30 | 100.0 | 0 | 0.0 | 0/120 | no |
| 2025 | 01-01 to 04-12 | 100.0 | 0 | 51.0 | 52/102 | yes |

## 6. Results
Daily scores are the mean of the 24 hourly values of each day against CAMELS-PE, on observed days only; peak error and timing compare the largest scored day of simulation and observation
(simulated minus observed, in days); for the pooled rows they are the mean over the seasons. The older models keep their own rules (start 1 January, initial deficit = maximum deficit,
initial baseflow = CAMELS-PE flow of that day, nearest day within 15 days, else January mean, else the November climatology (used for 2017); `old_model_initial_flow.csv`).

**Blind seasons and pooled** (`season_metrics_daily.csv`):

| season | model | days | NSE | KGE | PBIAS % | peak error % | peak timing (days) |
|---|---|---|---|---|---|---|---|
| 2016 | revised-2 | 120 | 0.35 | 0.68 | 0.8 | 59.1 | -11.0 |
| 2016 | grouped-1 | 120 | 0.17 | 0.48 | -41.3 | 55.2 | -2.0 |
| 2016 | Global_v1 | 120 | -0.34 | 0.37 | -31.3 | 107.9 | -2.0 |
| 2017 | revised-2 | 75 | 0.35 | 0.54 | 26.8 | 21.8 | 15.0 |
| 2017 | grouped-1 | 75 | 0.30 | 0.61 | 13.4 | 32.5 | 15.0 |
| 2017 | Global_v1 | 75 | 0.60 | 0.71 | 7.3 | -24.5 | 21.0 |
| 2018 | revised-2 | 95 | -0.66 | -0.35 | -73.3 | -64.6 | -5.0 |
| 2018 | grouped-1 | 95 | -0.88 | -0.43 | -86.9 | -66.4 | -4.0 |
| 2018 | Global_v1 | 95 | -0.74 | -0.32 | -83.7 | -65.3 | -48.0 |
| 2019 | revised-2 | 95 | -0.13 | 0.34 | 3.5 | -22.8 | -3.0 |
| 2019 | grouped-1 | 95 | -0.16 | 0.35 | -11.0 | -20.1 | -3.0 |
| 2019 | Global_v1 | 95 | -0.26 | 0.28 | -13.0 | -14.8 | -3.0 |
| 2025 | revised-2 | 52 | 0.29 | 0.63 | -12.7 | 23.1 | 0.0 |
| 2025 | grouped-1 | 52 | -0.39 | 0.49 | -31.4 | 5.7 | 0.0 |
| 2025 | Global_v1 | 52 | -0.29 | 0.48 | -30.3 | 33.3 | 1.0 |
| pooled blind with 2017 | revised-2 | 437 | 0.49 | 0.74 | 8.1 | 3.3 | -0.8 |
| pooled blind with 2017 | grouped-1 | 437 | 0.44 | 0.72 | -8.5 | 1.4 | 1.2 |
| pooled blind with 2017 | Global_v1 | 437 | 0.58 | 0.75 | -10.8 | 7.3 | -6.2 |
| pooled blind without 2017 | revised-2 | 362 | 0.25 | 0.59 | -9.9 | -1.3 | -4.8 |
| pooled blind without 2017 | grouped-1 | 362 | 0.18 | 0.47 | -29.7 | -6.4 | -2.2 |
| pooled blind without 2017 | Global_v1 | 362 | 0.11 | 0.46 | -28.4 | 15.3 | -13.0 |

**February 2024** (daily vs CAMELS-PE; used in calibration for revised-2, blind for the two older models, which were calibrated on March 2023 only):

| season | model | days | NSE | KGE | PBIAS % | peak error % | peak timing (days) |
|---|---|---|---|---|---|---|---|
| Feb 2024 | revised-2 | 29 | 0.90 | 0.83 | -16.4 | -2.1 | 1.0 |
| Feb 2024 | grouped-1 | 29 | 0.31 | 0.22 | -59.1 | -35.6 | 2.0 |
| Feb 2024 | Global_v1 | 29 | 0.67 | 0.48 | -46.7 | -7.8 | 2.0 |

**Sensitivity of the pooled blind metrics to the initial Linear Reservoir flow** (x0.5 and x2, no recalibration):

| season | model | days | NSE | KGE | PBIAS % | peak error % | peak timing (days) |
|---|---|---|---|---|---|---|---|
| pooled blind without 2017 | revised-2 | 362 | 0.25 | 0.59 | -9.9 | -1.3 | -4.8 |
| pooled blind with 2017 | revised-2 | 437 | 0.49 | 0.74 | 8.1 | 3.3 | -0.8 |
| pooled blind without 2017 | revised-2, initial flow x0.5 | 362 | 0.25 | 0.58 | -12.4 | -2.2 | -4.8 |
| pooled blind with 2017 | revised-2, initial flow x0.5 | 437 | 0.49 | 0.74 | 6.7 | 2.6 | -0.8 |
| pooled blind without 2017 | revised-2, initial flow x2 | 362 | 0.25 | 0.60 | -5.0 | 0.4 | -4.8 |
| pooled blind with 2017 | revised-2, initial flow x2 | 437 | 0.49 | 0.73 | 11.1 | 4.8 | -0.8 |

**Hourly windows** (`season_metrics_hourly.csv`; observed hours only). March 2023 uses the rating-curve flow. The 2025 rows are secondary: hourly rating-curve flow, **rating curve transferred from 2023**.

| window | model | label | hours | NSE | KGE | PBIAS % | peak error % | peak timing (h) |
|---|---|---|---|---|---|---|---|---|
| calibration 8-19 Mar 2023 | revised-2 | used in calibration | 265 | 0.82 | 0.76 | 2.3 | -11.4 | -14 |
| seen 20-31 Mar 2023 | revised-2 | seen | 227 | 0.41 | 0.54 | -21.2 | -36.9 | -13 |
| calibration 8-19 Mar 2023 | grouped-1 | older run (own rules, earlier PET), from hms_evaluation_metrics.csv | 265 | 0.89 | 0.87 | 0.9 | 0.3 | -15 |
| seen 20-31 Mar 2023 | grouped-1 | older run (own rules, earlier PET), from hms_evaluation_metrics.csv | 227 | 0.47 | 0.67 | -14.1 | -16.4 | -15 |
| calibration 8-19 Mar 2023 | Global_v1 | older run (own rules, earlier PET), from hms_evaluation_metrics.csv | 265 | 0.44 | 0.71 | -2.1 | -7.0 | -120 |
| seen 20-31 Mar 2023 | Global_v1 | older run (own rules, earlier PET), from hms_evaluation_metrics.csv | 227 | -0.14 | 0.35 | -27.4 | -32.4 | 3 |
| 2025 hourly vs rating curve transferred from 2023 | revised-2 | secondary | 635 | 0.36 | 0.55 | 0.0 | 29.1 | -52 |
| 2025 hourly vs rating curve transferred from 2023 | grouped-1 | secondary | 635 | -0.61 | 0.32 | -22.6 | 34.1 | -57 |
| 2025 hourly vs rating curve transferred from 2023 | Global_v1 | secondary | 635 | -0.95 | 0.12 | -20.7 | 65.9 | -43 |

**Earlier projects, hourly windows** (their own tables `hms_evaluation_metrics.csv`; each run with its own rules and, for the first revision, the PET of the month available at the time):

| window | run | hours | NSE | KGE | PBIAS % | peak error % | peak timing (h) | daily volume error vs CAMELS-PE % |
|---|---|---|---|---|---|---|---|---|
| calibration 8-19 Mar 2023 | Initial | 265 | -1.84 | 0.03 | 23.2 | 72.9 | -131 | 28.6 |
| seen 20-31 Mar 2023 | Initial | 227 | 0.11 | 0.46 | 12.2 | 46.0 | -10 | 12.7 |
| calibration 8-19 Mar 2023 | Global_v1 | 265 | 0.44 | 0.71 | -2.1 | -7.0 | -120 | 2.2 |
| seen 20-31 Mar 2023 | Global_v1 | 227 | -0.14 | 0.35 | -27.4 | -32.4 | 3 | -26.3 |
| calibration 8-19 Mar 2023 | Calibrated (grouped-1) | 265 | 0.89 | 0.87 | 0.9 | 0.3 | -15 | 5.8 |
| seen 20-31 Mar 2023 | Calibrated (grouped-1) | 227 | 0.47 | 0.67 | -14.1 | -16.4 | -15 | -12.8 |
| Feb 2024 (rating-curve hours; first revision: blind) | Initial | 559 | -4.36 | -1.13 | 64.2 | 364.8 | -9 | 33.9 |
| Feb 2024 (rating-curve hours; first revision: blind) | Global_v1 | 559 | 0.49 | 0.59 | -34.6 | 47.1 | 46 | -46.5 |
| Feb 2024 (rating-curve hours; first revision: blind) | Calibrated (grouped-1) | 559 | 0.24 | 0.36 | -50.4 | -22.9 | 53 | -59.0 |

**Reading.**
- pooled blind without 2017: NSE 0.25 (revised-2), 0.18 (grouped-1), 0.11 (Global_v1); PBIAS -9.9 %, -29.7 %, -28.4 %.
- pooled blind with 2017: NSE 0.49 (revised-2), 0.44 (grouped-1), 0.58 (Global_v1); PBIAS +8.1 %, -8.5 %, -10.8 %.
- Revised-2 pooled NSE without 2017 is higher than both older models. Seasons with revised-2 NSE below 0: 2018, 2019. The extreme season 2017 gives NSE 0.35, PBIAS +26.8 %, peak error +21.8 %.
- Calibration window (March 2023 hourly): NSE 0.82; seen window 20-31 March: NSE 0.41; February 2024 daily (calibration): NSE 0.90, PBIAS -16.4 %.
- 2025 hourly against the transferred rating curve: revised-2 NSE 0.36, PBIAS +0.0 %; grouped-1 NSE -0.61, PBIAS -22.6 %; Global_v1 NSE -0.95, PBIAS -20.7 %.
- No parameter was changed after the validation runs. One input rule was: the rain range filter (section 7) was added after the first blind run, because the 2025 season gave a simulated peak of about 24 700 m3/s; it touches no calibration hour and the parameters were not refitted.

**Verdict: the model calibrates but does not validate blind.** No numeric validation threshold was fixed in advance, so this verdict was made after seeing the results. It rests on: revised-2 NSE between -0.66 and 0.35 in the blind seasons 2016-2019, pooled NSE 0.25 without 2017, and, with 2017, a pooled NSE (0.49) below the simplest model Global_v1 (0.58). Two parameters sit at a bound. The model is therefore not used as the inflow of the HEC-RAS model; HEC-RAS is driven by the observed flow at the Tambo Grande gauge, with CAMELS-PE as a check.

## 7. Limitations
- **Rating curve.** The gauge section changed between years; the curve is fitted on 2023 only. On February 2024 it differs from CAMELS-PE daily flow by -22 to -27 % on the event days and about +25 to +47 % on the low-flow days (depending on the daily aggregation);
  for that reason CAMELS-PE is the primary observation. March 2023 stage above 7.24 m (about 1 100 m3/s) is extrapolated, so the March 2023 peak (1 305 m3/s) is uncertain. The 2025 hourly check uses the transferred curve and is only secondary.
- **CAMELS-PE quality.** The series is used as published, without our own quality control. Some days look doubtful and weigh on the 2017 and 2025 scores: about 100 m3/s between days near 1 000 m3/s on 14, 15, 17, 18 and 25 March 2017, and an almost constant 216-234 m3/s from 4 to 28 March 2025. They were not checked against SENAMHI.
- **CAMELS-PE coverage.** About 48 % of the days from December 2014 to April 2025 are observed; the blind seasons have 51-99 % of their days. 2017 has 62 %, 2018 and 2019 79 %, 2025 51 % (to 12 April), so a season's score depends on which days exist.
- **Initial condition.** One November climatology (a mean of three Novembers) is used everywhere; the pooled blind scores move little with it, but single seasons do: with the groundwater coefficient near its upper bound (about 4 800 h, some 200 days) two months of spin-up do not erase the initial flow. In January 2016 revised-2 gives about 6 m3/s against 0.3 m3/s observed, and the 2018 NSE goes from -0.78 (x0.5) to -0.44 (x2). The soil starts at the maximum deficit, a rule, not a measurement.
- **Rain.** Gauge rain is about 1.95 x IMERG over the basin in March 2023 (414 against 212 mm); gauges are used as observed data. Hours with no gauge at all are set to 0 mm in the DSS (see `hours with no gauge` in the inclusion table; 21 hours in 2016). Hourly readings below 0 or above 100 mm are treated as missing (`thiessen.mask_out_of_range`): the SENAMHI feed carries codes such as -11114.5, -8737.5 and 6784 mm (Morropon 2025, one gauge in 2017); the largest value kept in 2015-2025 is 78 mm. This filter was added after the first blind run, when the 2025 season gave a simulated peak of about 24 700 m3/s; it touches no calibration hour, the parameters were not refitted, and the scores before the filter are kept in `outputs/logs/before_rain_range_qc/` (only 2017 and 2025 changed). Stamp convention and UTC-5 are assumed.
  The four gauges 5-20 km outside the basin are read from the public API; stations with no data in a season simply do not report (`rain_seasons_summary.csv` lists the gauges with data per season).
- **PET.** TerraClimate, a ~4 km model product; January-April 2025 use the 2015-2024 mean of the same month.
- **One gauge** for six subbasins; equifinality between Tc, R, lag, deficit and the reservoir coefficient. Eight parameters from two seasons.
- Timing at Nacara (`hms_nacara_timing.csv`) was not re-evaluated for revised-2.
- Canopy storage has no source; ET months outside the simulated ones use the mean of the simulated months.

## 8. Open the projects in the GUI and re-run
1. Chain: `12_hms_inputs.py` (earlier events), `17_hms_seasons_inputs.py` (needs `EE_PROJECT`; writes the inclusion table first), `18_calibrate_revised2.py` (about 2 h), `19_seasons_project.py build|run|evaluate`, `20_hms_doc.py`.
   Earlier projects: `14_build_hms_project.py --event E`, `15_run_hms.py --event E`, `13_hms_evaluation.py --event E` (E = `march2023` or `feb2024`).
2. GUI: File | Open, `hec/hms/tambogrande_seasons/tambogrande_seasons.hms`. Basin models `Piura_R2_S<year>` (revised-2), `Piura_G1_S<year>`, `Piura_GV1_S<year>`; controls `Spinup_S<year>` and `Jan1_S<year>`;
   runs `R2_S<year>`, `R2q05_S<year>`, `R2q20_S<year>`, `G1_S<year>`, `GV1_S<year>`. Gages read `..\tambogrande_seasons_inputs.dss` through a relative path. There is no observed-flow gage in this project.
3. Text project files are tracked; `*.dss`, `*.log`, `*.out` are ignored. Script 19 fails on any HMS ERROR or on a warning about missing data. Logs: `outputs/logs/`.
4. File keys not given in the manual, found by loading files in HMS 4.14: `Percolation Rate` = Deficit and Constant "Constant Rate"; `Monthly Evaporation` = "Monthly Average" ET; `Specified Average` = "Specified Hyetograph";
   the meteorologic model lists every basin model (`Use Basin Model`); Linear Reservoir keys as above. HMS is started with its Jython interface (`HEC-HMS.cmd -s script.py`).
5. Figures: `outputs/figures/hms_seasons_blind_daily.png`, `hms_evaluation_hydrograph.png` (March 2023), `hms_evaluation_hydrograph_feb2024.png`.

## HEC-HMS 4.14 User's Manual pages
All under `https://www.hec.usace.army.mil/confluence/hmsdocs/hmsum/4.14/`. M6-M8 `subbasin-elements/selecting-a-` `loss-method`, `transform-method`, `baseflow-method`;
M20 `...selecting-a-canopy-method`; M9 `reach-elements/selecting-a-reach-routing-method`; M12, M21 `meteorology-description/` `precipitation`, `evapotranspiration`.
Scripting: `JythonHms` Javadoc, `https://www.hec.usace.army.mil/software/hec-hms/javadoc/hms/model/JythonHms.html`.
