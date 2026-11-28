"""Write docs/hms_model.md from the CSV results of revision 2 (so that the numbers in the document are the numbers of the files).

Reads data/processed/hms/seasons/*.csv, calibrated_parameters_revised2.csv, calibration_history_revised2.csv and the
evaluation tables of the earlier projects. Text that does not depend on numbers is fixed in this script.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from tambogrande_flood.config import PROCESSED_DIR, REPO_ROOT, load_config

HMS = PROCESSED_DIR / "hms"
MODELS = ["revised-2", "grouped-1", "Global_v1"]


def md(df: pd.DataFrame, fmt: dict[str, str] | None = None) -> str:
    fmt = fmt or {}
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            if isinstance(v, float) and pd.isna(v):
                cells.append("")
            elif c in fmt:
                cells.append(format(v, fmt[c]))
            else:
                cells.append(str(v))
        rows.append("| " + " | ".join(cells) + " |")
    return head + "\n".join(rows) + "\n"


def main() -> None:
    cfg = load_config()
    sc = cfg["hms_seasons"]
    S = REPO_ROOT / sc["out_dir"]
    inc = pd.read_csv(S / "season_inclusion.csv")
    dm = pd.read_csv(S / "season_metrics_daily.csv")
    hm = pd.read_csv(S / "season_metrics_hourly.csv")
    par = pd.read_csv(os.environ.get("HMS_R2_PARAMS_FULL", HMS / "calibrated_parameters_revised2.csv"))   # override: smoke tests only
    hist = pd.read_csv(os.environ.get("HMS_R2_HISTORY", HMS / "calibration_history_revised2.csv"))
    clim = pd.read_csv(S / "spinup_initial_flow.csv")
    oldq = pd.read_csv(S / "old_model_initial_flow.csv")
    best = hist.loc[hist["objective"].idxmax()]
    n_de, n_nm = int((hist["stage"] == "de").sum()), int((hist["stage"] == "nm").sum())

    # --- tables
    t_inc = inc.assign(window=inc["score_start"].str[5:] + " to " + inc["score_end"].str[5:],
                       days=inc["camels_days"].astype(str) + "/" + inc["scored_days"].astype(str))
    t_inc = t_inc[["season", "window", "pct_hours_ge3_gauges", "hours_no_gauge", "pct_camels_days", "days", "included"]].rename(
        columns={"pct_hours_ge3_gauges": "% hours with >= 3 gauges", "hours_no_gauge": "hours with no gauge",
                 "pct_camels_days": "% CAMELS-PE days", "days": "CAMELS-PE days", "included": "included"})
    t_inc["included"] = t_inc["included"].map({True: "yes", False: "no"})
    t_par = par.assign(near_bound=par["bound_hit"].fillna("").replace("", "no"))[
        ["parameter", "lower_bound", "upper_bound", "start_value", "calibrated_value", "unit", "near_bound"]]
    t_par = t_par.rename(columns={"near_bound": "within 2 % of a bound (log range)"})
    keep = ["season", "model", "n_days", "NSE", "KGE", "PBIAS_pct", "peak_error_pct", "peak_timing_days"]
    ren = {"n_days": "days", "PBIAS_pct": "PBIAS %", "peak_error_pct": "peak error %", "peak_timing_days": "peak timing (days)"}
    f4 = {"NSE": ".2f", "KGE": ".2f", "PBIAS %": ".1f", "peak error %": ".1f", "peak timing (days)": ".1f"}
    d = dm[dm["model"].isin(MODELS)].copy()
    d["season"] = d["season"].astype(str)
    d["order"] = d["model"].map({m: i for i, m in enumerate(MODELS)})
    blind_rows = pd.concat([d[d["season"].str.fullmatch(r"\d{4}") & (d["season"] != "2024")].sort_values(["season", "order"]),
                            d[d["season"].str.startswith("pooled")].sort_values(["season", "order"])])
    t_blind = blind_rows[keep].rename(columns=ren)
    feb = d[d["season"] == "2024"].sort_values("order")[keep].rename(columns=ren).assign(season="Feb 2024")
    sens = dm[dm["model_key"].isin(["R2q05", "R2q20", "R2"]) & dm["season"].astype(str).str.startswith("pooled")][keep].rename(columns=ren)
    hm2 = hm[["window", "model", "label", "n_hours", "NSE", "KGE", "PBIAS_pct", "peak_error_pct", "peak_timing_h"]].rename(
        columns={"n_hours": "hours", "PBIAS_pct": "PBIAS %", "peak_error_pct": "peak error %", "peak_timing_h": "peak timing (h)"})
    fh = {"NSE": ".2f", "KGE": ".2f", "PBIAS %": ".1f", "peak error %": ".1f", "peak timing (h)": ".0f"}

    # earlier projects, hourly windows (each project's own tables)
    old_m = pd.read_csv(HMS / "hms_evaluation_metrics.csv")
    old_f = pd.read_csv(HMS / "feb2024" / "hms_evaluation_metrics.csv")
    g1f = old_f[old_f["run"] == "Calibrated"].iloc[0]
    old_m["window"] = old_m["window"].map({"calibration": "calibration 8-19 Mar 2023", "validation": "seen 20-31 Mar 2023"})
    old_f["window"] = "Feb 2024 (rating-curve hours; first revision: blind)"
    old = pd.concat([old_m, old_f])
    old = old[old["run"].isin(["Initial", "Global_v1", "Calibrated"])][["window", "run", "n_hours", "NSE", "KGE", "PBIAS_pct", "peak_error_pct", "peak_timing_h", "daily_volume_error_pct"]]
    old = old.rename(columns={"run": "run", "n_hours": "hours", "PBIAS_pct": "PBIAS %", "peak_error_pct": "peak error %",
                              "peak_timing_h": "peak timing (h)", "daily_volume_error_pct": "daily volume error vs CAMELS-PE %"})
    old["run"] = old["run"].replace({"Calibrated": "Calibrated (grouped-1)"})
    fo = dict(fh, **{"daily volume error vs CAMELS-PE %": ".1f"})

    def pooled(name, model):
        r = dm[(dm["season"] == name) & (dm["model"] == model)].iloc[0]
        return r
    pe, pi = "pooled blind without 2017", "pooled blind with 2017"
    reading = []
    for nm in (pe, pi):
        r = {m: pooled(nm, m) for m in MODELS}
        reading.append(f"- {nm}: NSE {r['revised-2'].NSE:.2f} (revised-2), {r['grouped-1'].NSE:.2f} (grouped-1), {r['Global_v1'].NSE:.2f} (Global_v1); "
                       f"PBIAS {r['revised-2'].PBIAS_pct:+.1f} %, {r['grouped-1'].PBIAS_pct:+.1f} %, {r['Global_v1'].PBIAS_pct:+.1f} %.")
    neg = d[(d["model"] == "revised-2") & (d["NSE"] < 0) & d["season"].str.fullmatch(r"\d{4}")]
    neg_txt = ", ".join(neg["season"]) if len(neg) else "none"
    r17 = d[(d["season"] == "2017") & (d["model"] == "revised-2")].iloc[0]
    better = pooled(pe, "revised-2").NSE > max(pooled(pe, "grouped-1").NSE, pooled(pe, "Global_v1").NSE)
    _b = d[(d["model"] == "revised-2") & d["season"].isin(["2016", "2017", "2018", "2019"])]["NSE"]
    nse_lo, nse_hi = _b.min(), _b.max()
    pe_r2, pi_r2, pi_gv = pooled(pe, "revised-2").NSE, pooled(pi, "revised-2").NSE, pooled(pi, "Global_v1").NSE
    _s18 = {m: dm[(dm["season"].astype(str) == "2018") & (dm["model"] == m)]["NSE"].iloc[0] for m in ("revised-2, initial flow x0.5", "revised-2, initial flow x2")}
    pooled_note = ("higher than both older models" if better else "not higher than both older models")
    hit = par[par["bound_hit"].fillna("") != ""]
    hit_txt = "; ".join(f"{r.parameter} ({r.bound_hit} bound, {r.calibrated_value:.4g})" for r in hit.itertuples()) or "none"
    cal_a = hm[(hm["model"] == "revised-2") & (hm["window"].str.startswith("calibration"))].iloc[0]
    seen = hm[(hm["model"] == "revised-2") & (hm["window"].str.startswith("seen"))].iloc[0]
    sec = hm[hm["window"].str.startswith("2025")]
    sec_txt = "; ".join(f"{r.model} NSE {r.NSE:.2f}, PBIAS {r.PBIAS_pct:+.1f} %" for r in sec.itertuples())
    feb_r = dm[(dm["season"].astype(str) == "2024") & (dm["model"] == "revised-2")].iloc[0]

    text = f"""# HEC-HMS 4.14 event model: Piura River to Tambo Grande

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
The grouped-1 calibration fitted March 2023 (NSE 0.89) but failed the blind February 2024 test (NSE {g1f.NSE:.2f}, PBIAS {g1f.PBIAS_pct:+.1f} %, daily volume {g1f.daily_volume_error_pct:+.1f} % against CAMELS-PE).
Three causes were diagnosed and are the only structural changes:
1. **Baseflow.** Recession baseflow cannot be recharged; in a two-month run the simulated baseflow decayed to about 1 m3/s while the observed flow was 25-45 m3/s.
   It is replaced by a Linear Reservoir (one layer, routing coefficient in hours, one value for all subbasins) fed by the Deficit and Constant percolation.
   A test run in HEC-HMS 4.14 confirmed that the percolation reaches the reservoir (baseflow rises after rain and recedes with the coefficient). The file keys
   (`GW-1 Baseflow Fraction`, `GW-1 Number Reservoirs`, `GW-1 Routing Coefficient`, `GW-1 Initial Baseflow`) were taken from the HMS 4.14 sample project and its program files.
2. **Warm-up.** "Initial deficit = maximum deficit" at the start with the maximum deficit at its bound froze the rise. Every revised run now starts on
   **1 November of the previous year** (end of the dry season) with the initial deficit equal to the maximum deficit and the initial Linear Reservoir outflow equal to one
   **November climatology**: the mean of all {int(clim['n_days'].iloc[0])} November CAMELS-PE days available (years {clim['years'].iloc[0].strip('[]')}) =
   {clim['total_m3s'].iloc[0]:.2f} m3/s, shared by subbasin area. The same value is used for every season (also where a November value exists), so all seasons are treated alike;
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
Optimiser: scipy differential evolution (seed 42, population 40, 9 generations) then Nelder-Mead (at most 100): **{len(hist)} evaluations** ({n_de} differential evolution, {n_nm} Nelder-Mead), each = both calibration runs.
Best objective {best['objective']:.3f} (NSE a {best['NSE_a_march2023_hourly']:.3f}, NSE b {best['NSE_b_feb2024_daily']:.3f}) at evaluation {int(best['eval'])}. History: `calibration_history_revised2.csv`.
Parameters within 2 % of a bound: {hit_txt}.

{md(t_par, {'lower_bound': '.4g', 'upper_bound': '.4g', 'start_value': '.4g', 'calibrated_value': '.4g'})}
Parameters are frozen from here: nothing was changed after any validation run.

## 5. Season inclusion (rule fixed before any validation run; the table written at 01:09, before the first simulation, is kept in `outputs/logs/before_rain_range_qc/season_inclusion.csv`; the current `season_inclusion.csv` was regenerated after the rain range filter with identical content)
A season is scored from 1 January to 30 April (or the last CAMELS-PE day, 12 April 2025) and enters the blind validation if at least 95 % of its scored hours have 3 or more rain gauges
reporting (the 21-gauge pipeline set, 5-20 km buffer) and CAMELS-PE has flow on at least 50 % of its scored days; scores use the CAMELS-PE days that exist. **The rule changed from
80 % to 50 % of CAMELS-PE days after looking at the CAMELS-PE coverage (data availability only) and before any revision 2 simulation**, because 80 % left a single blind season.
2015 is excluded (no rain record for its November-December 2014 spin-up). 2017, the extreme El Nino costero season, is kept and reported apart and in the pooled metrics.

{md(t_inc, {'% hours with >= 3 gauges': '.1f', '% CAMELS-PE days': '.1f'})}
## 6. Results
Daily scores are the mean of the 24 hourly values of each day against CAMELS-PE, on observed days only; peak error and timing compare the largest scored day of simulation and observation
(simulated minus observed, in days); for the pooled rows they are the mean over the seasons. The older models keep their own rules (start 1 January, initial deficit = maximum deficit,
initial baseflow = CAMELS-PE flow of that day, nearest day within 15 days, else January mean, else the November climatology (used for 2017); `old_model_initial_flow.csv`).

**Blind seasons and pooled** (`season_metrics_daily.csv`):

{md(t_blind, f4)}
**February 2024** (daily vs CAMELS-PE; used in calibration for revised-2, blind for the two older models, which were calibrated on March 2023 only):

{md(feb, f4)}
**Sensitivity of the pooled blind metrics to the initial Linear Reservoir flow** (x0.5 and x2, no recalibration):

{md(sens, f4)}
**Hourly windows** (`season_metrics_hourly.csv`; observed hours only). March 2023 uses the rating-curve flow. The 2025 rows are secondary: hourly rating-curve flow, **rating curve transferred from 2023**.

{md(hm2, fh)}
**Earlier projects, hourly windows** (their own tables `hms_evaluation_metrics.csv`; each run with its own rules and, for the first revision, the PET of the month available at the time):

{md(old, fo)}
**Reading.**
{chr(10).join(reading)}
- Revised-2 pooled NSE without 2017 is {pooled_note}. Seasons with revised-2 NSE below 0: {neg_txt}. The extreme season 2017 gives NSE {r17.NSE:.2f}, PBIAS {r17.PBIAS_pct:+.1f} %, peak error {r17.peak_error_pct:+.1f} %.
- Calibration window (March 2023 hourly): NSE {cal_a.NSE:.2f}; seen window 20-31 March: NSE {seen.NSE:.2f}; February 2024 daily (calibration): NSE {feb_r.NSE:.2f}, PBIAS {feb_r.PBIAS_pct:+.1f} %.
- 2025 hourly against the transferred rating curve: {sec_txt}.
- No parameter was changed after the validation runs. One input rule was: the rain range filter (section 7) was added after the first blind run, because the 2025 season gave a simulated peak of about 24 700 m3/s; it touches no calibration hour and the parameters were not refitted.

**Verdict: the model calibrates but does not validate blind.** No numeric validation threshold was fixed in advance, so this verdict was made after seeing the results. It rests on: revised-2 NSE between {nse_lo:.2f} and {nse_hi:.2f} in the blind seasons 2016-2019, pooled NSE {pe_r2:.2f} without 2017, and, with 2017, a pooled NSE ({pi_r2:.2f}) below the simplest model Global_v1 ({pi_gv:.2f}). Two parameters sit at a bound. The model is therefore not used as the inflow of the HEC-RAS model; HEC-RAS is driven by the observed flow at the Tambo Grande gauge, with CAMELS-PE as a check.

## 7. Limitations
- **Rating curve.** The gauge section changed between years; the curve is fitted on 2023 only. On February 2024 it differs from CAMELS-PE daily flow by -22 to -27 % on the event days and about +25 to +47 % on the low-flow days (depending on the daily aggregation);
  for that reason CAMELS-PE is the primary observation. March 2023 stage above 7.24 m (about 1 100 m3/s) is extrapolated, so the March 2023 peak (1 305 m3/s) is uncertain. The 2025 hourly check uses the transferred curve and is only secondary.
- **CAMELS-PE quality.** The series is used as published, without our own quality control. Some days look doubtful and weigh on the 2017 and 2025 scores: about 100 m3/s between days near 1 000 m3/s on 14, 15, 17, 18 and 25 March 2017, and an almost constant 216-234 m3/s from 4 to 28 March 2025. They were not checked against SENAMHI.
- **CAMELS-PE coverage.** About 48 % of the days from December 2014 to April 2025 are observed; the blind seasons have 51-99 % of their days. 2017 has 62 %, 2018 and 2019 79 %, 2025 51 % (to 12 April), so a season's score depends on which days exist.
- **Initial condition.** One November climatology (a mean of three Novembers) is used everywhere; the pooled blind scores move little with it, but single seasons do: with the groundwater coefficient near its upper bound (about 4 800 h, some 200 days) two months of spin-up do not erase the initial flow. In January 2016 revised-2 gives about 6 m3/s against 0.3 m3/s observed, and the 2018 NSE goes from {_s18['revised-2, initial flow x0.5']:.2f} (x0.5) to {_s18['revised-2, initial flow x2']:.2f} (x2). The soil starts at the maximum deficit, a rule, not a measurement.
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
   runs `R2_S<year>`, `R2q05_S<year>`, `R2q20_S<year>`, `G1_S<year>`, `GV1_S<year>`. Gages read `..\\tambogrande_seasons_inputs.dss` through a relative path. There is no observed-flow gage in this project.
3. Text project files are tracked; `*.dss`, `*.log`, `*.out` are ignored. Script 19 fails on any HMS ERROR or on a warning about missing data. Logs: `outputs/logs/`.
4. File keys not given in the manual, found by loading files in HMS 4.14: `Percolation Rate` = Deficit and Constant "Constant Rate"; `Monthly Evaporation` = "Monthly Average" ET; `Specified Average` = "Specified Hyetograph";
   the meteorologic model lists every basin model (`Use Basin Model`); Linear Reservoir keys as above. HMS is started with its Jython interface (`HEC-HMS.cmd -s script.py`).
5. Figures: `outputs/figures/hms_seasons_blind_daily.png`, `hms_evaluation_hydrograph.png` (March 2023), `hms_evaluation_hydrograph_feb2024.png`.

## HEC-HMS 4.14 User's Manual pages
All under `https://www.hec.usace.army.mil/confluence/hmsdocs/hmsum/4.14/`. M6-M8 `subbasin-elements/selecting-a-` `loss-method`, `transform-method`, `baseflow-method`;
M20 `...selecting-a-canopy-method`; M9 `reach-elements/selecting-a-reach-routing-method`; M12, M21 `meteorology-description/` `precipitation`, `evapotranspiration`.
Scripting: `JythonHms` Javadoc, `https://www.hec.usace.army.mil/software/hec-hms/javadoc/hms/model/JythonHms.html`.
"""
    (REPO_ROOT / "docs" / "hms_model.md").write_text(text, encoding="utf-8")
    print("Wrote docs/hms_model.md,", len(text.splitlines()), "lines")


if __name__ == "__main__":
    main()
