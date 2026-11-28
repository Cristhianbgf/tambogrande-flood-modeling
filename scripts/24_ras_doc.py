"""Write docs/hec_ras_model.md, the technical report of the HEC-RAS 2D model, in the structure of a journal article.

Every number is read from the outputs of scripts 21 to 23 (data/processed/ras); figures are drawn by scripts/25_ras_figures.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from tambogrande_flood.config import REPO_ROOT, load_config


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    out += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


def main() -> None:
    cfg = load_config()
    rc = cfg["hec_ras"]
    out = REPO_ROOT / rc["out_dir"]
    b = json.loads((out / "build_summary.json").read_text())
    choice = json.loads((out / "calibration_choice.json").read_text())
    summ = json.loads((out / "evaluation_summary.json").read_text())
    depths = json.loads((out / "s1_depths.json").read_text())
    cal = pd.read_csv(out / "calibration_scores.csv")
    cal1 = pd.read_csv(out / "calibration_scores_no_advance.csv")
    stage = pd.read_csv(out / "stage_scores.csv")
    s1 = pd.read_csv(out / "s1_comparison.csv")
    fa = pd.read_csv(out / "s1_false_alarms_by_class.csv")
    vol = pd.read_csv(out / "volume_balance.csv")
    vr = pd.read_csv(out / "validation_runs.csv")
    man = pd.read_csv(out / "manning_table.csv")
    m = choice["multiplier"]
    ev_c, ev_v = rc["events"]["calibration"], rc["events"]["validation"]
    val = stage[stage["window"].str.startswith("validation (offset fixed")].iloc[0]
    calb = stage[stage["window"].str.startswith("calibration")].iloc[0]
    thr = rc["sentinel1"]["depth_wet_m"]
    s1c = s1[s1["depth_wet_m"] == thr].set_index("date")
    d10, d22 = s1c.loc["2023-03-10"], s1c.loc["2023-03-22"]
    steady = vr.dropna(subset=["day"])
    vrow = vr[vr["plan"] == "val_2503"].iloc[0]
    sand = float(man[(man["multiplier"] == m) & (man["class"] == "Bare-sparse vegetation")]["mannings_n"].iloc[0])
    fa10 = fa[fa["date"] == "2023-03-10"]
    veg_fa = float(fa10[fa10["worldcover_class"].isin(["Tree cover", "Shrubland"])]["false_alarms_km2"].sum())
    tot_fa = float(fa10["false_alarms_km2"].sum())
    gauge_bed = float(cal.loc[cal["plan"] == choice["plan"], "gauge_cell_bed_m"].iloc[0])
    gauge_dist = float(cal.loc[cal["plan"] == choice["plan"], "gauge_distance_to_gauge_m"].iloc[0])
    lag_min, lag_max = int(cal1["routing_lag_h"].min()), int(cal1["routing_lag_h"].max())
    best1 = cal1.loc[cal1["rmse_m"].idxmin()]
    valf = stage[stage["window"].str.startswith("validation from the first event hour")].iloc[0]
    gedi = pd.read_csv(REPO_ROOT / "data" / "processed" / "dem_vs_gedi.csv")
    gedi_rmse = float(gedi[(gedi["dem"] == "dem_fabdem") & (gedi["worldcover_code"] == "all")]["rmse_m"].iloc[0])
    flat = cal[cal["multiplier"] >= 1.25]["rmse_m"]
    flat_cm = 100 * float(flat.max() - flat.min())
    hourly = pd.read_csv(REPO_ROOT / "data" / "processed" / "tambogrande_hourly_q_from_rating.csv",
                         parse_dates=["time_local"]).set_index("time_local")["q_m3s"]
    hidx = pd.date_range("2023-03-21", "2023-03-25", freq="h")
    na = hourly.reindex(hidx).isna()
    gap_h = int(na.groupby((~na).cumsum()).sum().max())
    sb = depths["steady_balance_at_scene_time"]["2023-03-22"]
    val_extrap = int(vrow["inflow_extrapolated_hours"])

    # ---- tables
    c1 = cal1[["multiplier", "rmse_m", "nse", "routing_lag_h"]].round(3)
    c1.columns = ["n multiplier", "RMSE (m)", "NSE", "routing time boundary to gauge (h)"]
    ct = cal[["multiplier", "inflow_advance_h", "rmse_m", "nse", "offset_m", "range_ratio", "peak_time_error_h",
              "volume_error_pct", "runtime_s"]].copy()
    ct.columns = ["n multiplier", "inflow advance (h)", "RMSE (m)", "NSE", "offset (m)", "sim / obs range",
                  "peak time error (h)", "volume error (%)", "run time (s)"]
    ct = ct.round({"RMSE (m)": 3, "NSE": 3, "offset (m)": 3, "sim / obs range": 3, "volume error (%)": 4})
    st = stage[["window", "n_hours", "offset_m", "rmse_m", "bias_m", "nse", "range_ratio", "peak_obs_m", "peak_sim_m",
                "peak_time_error_h"]].round(3)
    st.columns = ["window", "hours", "offset (m)", "RMSE (m)", "bias (m)", "NSE", "sim / obs range", "observed peak (m)",
                  "simulated peak (m)", "peak time error (h)"]
    s1t = s1[["date", "depth_wet_m", "gauge_flow_m3s", "boundary_inflow_m3s", "domain_km2", "s1_flooded_in_domain_km2",
              "model_wet_in_domain_km2", "hit_rate", "false_alarm_ratio", "csi"]].round(3)
    s1t["gauge_flow_m3s"] = s1t["gauge_flow_m3s"].map(lambda v: "-" if pd.isna(v) else v)
    s1t.columns = ["date", "wet depth (m)", "observed flow at gauge (m3/s)", "model inflow (m3/s)", "compared area (km2)",
                   "Sentinel-1 water (km2)", "model wet (km2)", "hit rate", "false alarm ratio", "CSI"]
    fat = fa.round(2)
    fat.columns = ["date", "WorldCover class", "compared area (km2)", "Sentinel-1 water (km2)", "both wet (km2)",
                   "model only (km2)"]
    mt = man[man["multiplier"] == 1.0][["class", "mannings_n"]].copy()
    mt["used"] = (mt["mannings_n"] * m).round(4)
    mt.columns = ["WorldCover class", "base n", f"n x{m:g} (used)"]
    vt = vol.round(4)
    vt.columns = ["run", "inflow (hm3)", "outflow (hm3)", "outflow / inflow", "volume accounting error (%)", "run time (s)"]
    edge = (" It is at the edge of the tested range, so the best value may lie outside it." if choice["at_grid_edge"]
            else "")
    n_cal = len(cal)
    tab1 = pd.DataFrame([
        ["Hourly river level and rain", "SENAMHI automatic stations (public API)", "2015-2025, hourly", "Rating curve, inflow, stage check"],
        ["Daily discharge, gauge PE_47E0522C", "CAMELS-PE v1.0.1 (Llauca et al., 2026)", "daily", "Rating curve; steady run of 22 March"],
        ["Terrain", "FABDEM v1-2 (Hawker et al., 2022)", "30 m", "2D terrain and floodplain perimeter"],
        ["Land cover", "ESA WorldCover 2021 (Zanaga et al., 2022)", "10 m", "Manning's n"],
        ["Flow directions, HAND", "MERIT Hydro (Yamazaki et al., 2019)", "3 arc-second", "Channel, floodplain perimeter"],
        ["SAR backscatter (VV)", "Sentinel-1 GRD, relative orbit 91 (Torres et al., 2012)", "10 m", "Flood maps of 10 and 22 March 2023"],
        ["Surface water occurrence", "JRC Global Surface Water (Pekel et al., 2016)", "30 m", "Permanent water mask"],
    ], columns=["Data", "Source", "Resolution", "Use"])

    body = f"""# Scripted HEC-RAS 2D modelling of the March 2023 Piura River flood at Tambogrande, Peru, checked against river stage and Sentinel-1

*Technical report of this repository. Every number is read from the outputs of scripts 21 to 23 by `scripts/24_ras_doc.py`;
figures are drawn by `scripts/25_ras_figures.py`.*

## Abstract

A two-dimensional HEC-RAS 7.0.2 model of {b['area_km2']} km2 of the Piura River floodplain around Tambogrande was built and
run entirely by script, driven by the hourly flow observed at the SENAMHI Tambo Grande gauge, and evaluated against the gauge
stage and two Sentinel-1 scenes of the March 2023 flood. After advancing the inflow by the model's own routing time and
scaling a WorldCover-based Manning's n table by {m:g}, the simulated stage matches the observed one with an RMSE of
{calb['rmse_m']:.2f} m (NSE {calb['nse']:.2f}) in calibration and {val['rmse_m']:.2f} m (NSE {val['nse']:.2f}) on a later
flood wave, but the peaks are {calb['peak_obs_m'] - calb['peak_sim_m']:.2f} and {val['peak_obs_m'] - val['peak_sim_m']:.2f} m
too low and the simulated stage range is only {calb['range_ratio']:.0%} of the observed one. Against Sentinel-1 the model
captures {d10['hit_rate']:.0%} of the water seen on 10 March, but only {1 - d10['false_alarm_ratio']:.0%} of the area it wets
is seen as water (critical success index {d10['csi']:.2f}; {d22['csi']:.2f} on 22 March). The errors point to the 30 m global
terrain, which does not resolve the channel bed. The simulated stage at the gauge is usable as an approximation within that
error; the flood extent and the depth map are not validated.

## 1. Introduction

The Piura River in northern Peru floods repeatedly during strong rainy seasons; in March 2023 the rains associated with
cyclone Yaku raised the flow at Tambogrande to about {summ['inflow_peak_m3s']:.0f} m3/s. Flood studies in Peru are usually
built by hand in HEC-RAS and calibrated on a single event. This report builds the same kind of model by script, from public
data only, and asks a narrow question: how well can a 2D model on global terrain reproduce what was observed, namely the
river stage at the gauge and the water seen by Sentinel-1? The basin model (HEC-HMS) of the same repository calibrates but
does not validate blind ([hms_model.md](hms_model.md)), so the 2D model is driven by the observed flow instead.

## 2. Study area and data

The Piura River drains about 6 400 km2 above the Tambo Grande gauge (SENAMHI 47E0522C), from the western Andes to the
coastal plain (Figure 1a). The model covers {b['area_km2']} km2 of floodplain along {b['channel']['length_m'] / 1000:.1f} km
of channel around Tambogrande (Figure 1b). Table 1 lists the data. FABDEM has an RMSE of {gedi_rmse:.1f} m against GEDI
ground returns in the area (`dem_vs_gedi.csv`).

![Figure 1](../outputs/figures/ras_fig1_study_area.png)

**Figure 1.** (a) Piura River basin above the Tambo Grande gauge, with HEC-HMS subbasins, main rivers (MERIT Hydro, upstream
area at least 100 km2), SENAMHI stations and the HEC-RAS map area (orange). (b) HEC-RAS 2D area on FABDEM elevation, with the
inflow and outflow boundary lines, the Tambo Grande gauge and the town of Tambogrande. All maps in this report are drawn in
WGS 84 / UTM zone 17S and labelled with geographic coordinates (WGS 84) on the frame.

**Table 1.** Data used.

{md_table(tab1)}

## 3. Methods

Figure 2 summarises the workflow.

![Figure 2](../outputs/figures/ras_fig2_workflow.png)

**Figure 2.** Workflow: data, pre-processing, HEC-RAS 2D runs in two passes, and evaluation against the gauge stage and
Sentinel-1.

### 3.1 Model set-up

The 2D flow area is the floodplain (MERIT HAND at most {rc['floodplain']['hand_max_m']} m within
{rc['floodplain']['max_distance_m']} m of the main channel), meshed with {b['cells']} cells of {b['cell_size_m']:g} m
(Figure 3) on the FABDEM terrain with sub-grid hydraulic tables. Roughness comes from ESA WorldCover, one Manning's n per
class (Table 2, base values inside the ranges of Chow, 1959; built-up land has no class there and takes an assumed 0.10), all
scaled by one calibrated factor (Figure 4). The upstream boundary is a flow hydrograph on a line of up to
{2 * rc['boundary']['half_width_m']} m across the river; the downstream boundary is normal depth with the mean channel slope
of FABDEM ({b['channel']['slope']:.6f}). HEC-RAS solves the diffusion wave equations with a fixed step of
{rc['computation_interval']}. Each run starts dry with {rc['warmup_h']} h of the first inflow value.

![Figure 3](../outputs/figures/ras_fig3_mesh.png)

**Figure 3.** Computational mesh ({b['cell_size_m']:g} m cells) around the Tambo Grande gauge on FABDEM elevation. The triangle is
the gauge at its SENAMHI coordinates; the cross marks the cell where the stage is scored (lowest bed within
{rc['gauge_search_radius_m']} m of those coordinates, {gauge_dist:.0f} m away).

![Figure 4](../outputs/figures/ras_fig4_manning.png)

**Figure 4.** Manning's n used in the model: ESA WorldCover classes inside the 2D flow area, with the base values of Table 2
scaled by {m:g}.

**Table 2.** Manning's n by land cover class.

{md_table(mt)}

### 3.2 Building the model by script

RAS Mapper steps are scripted with the HEC-RAS libraries: `RasProcess.exe` for the terrain, the geometry file and its
terrain and Manning's n associations, and `RasMapperLib` classes called from Windows PowerShell for the mesh and the land
cover layer. The text project files are written by `src/tambogrande_flood/ras.py` and each run is computed with
`Ras.exe -c` as a single-plan project. Three problems were met and are handled in code: the perimeter is resampled at the
cell size (irregular vertex spacing makes the mesh generation fail), the area stays one DEM cell inside the DEM edge, and
each run is its own project (in batch mode Ras.exe files the results of any plan under p01).

### 3.3 Inflow and routing time

The inflow is the hourly flow at the Tambo Grande gauge from the rating curve of script 07; gaps up to
{rc['max_fill_gap_h']} h are filled linearly and a longer gap ends the event. Because the gauge lies
{summ['channel_km_boundary_to_gauge']:.1f} km of channel downstream of the inflow boundary
({summ['straight_km_boundary_to_gauge']:.1f} km in a straight line), the calibration runs twice. Pass 1 uses the flow as
observed and measures each model's routing time from the boundary to the gauge (the lag of best correlation between the
boundary inflow and the simulated gauge stage). Pass 2 advances the inflow by that time and is the one scored. This rule
was added after pass 1, which selected n x{best1['multiplier']:g} only because a smoother model delays the wave less.

### 3.4 Calibration and evaluation

**Stage.** The gauge reads from its own staff zero, so each calibration run fits one offset (median of observed minus
simulated stage) and is scored by RMSE over {ev_c['score'][0]} to {ev_c['score'][1]} at the cell with the lowest bed within
{rc['gauge_search_radius_m']} m of the gauge coordinates; the multiplier with the lowest RMSE among
{', '.join(f'{x:g}' for x in cal['multiplier'])} is kept. Validation uses the flood wave of {ev_v['score'][0]} to
{ev_v['score'][1]} with the same advance and the calibration offset fixed.

**Sentinel-1.** The flood maps of script 04 flag a pixel when VV drops by more than 3 dB from the February 2023 composite and
ends below -16 dB. Where the February VV is -13 dB or higher, this rule is the same as VV < -16 dB on the event date, so only
those pixels are compared, inside the 2D area and outside the permanent-water and HAND > 15 m masks. Model wet means a depth
above {thr} m. Hit rate, false alarm ratio and critical success index (CSI) follow the usual contingency definitions. The
scenes were acquired at 18:44 local time; the 22 March scene falls in a {gap_h} h gap of the hourly record, so that run holds
the CAMELS-PE daily mean ({steady['steady_q_m3s'].iloc[0]:.1f} m3/s) until steady state (outflow {sb['outflow_m3s']:.1f} m3/s
at 18:44). Sentinel-1 was not used for calibration.

## 4. Results

### 4.1 Stage at the gauge

The model follows the sequence of rises and falls through both windows (Figure 5, Table 3), but it is too low at every
peak and too high in the recessions. Including the rising limb of 24 March, the validation gives RMSE {valf['rmse_m']:.2f} m
and NSE {valf['nse']:.2f}.

![Figure 5](../outputs/figures/ras_fig5_stage.png)

**Figure 5.** (a) Hourly flow at the Tambo Grande gauge from the rating curve and CAMELS-PE daily mean flow; dashed lines mark
the Sentinel-1 scenes and hatching the {gap_h} h gap of the hourly record. (b) Observed and simulated stage above the gauge datum (simulated water surface plus the
calibration offset; n x{m:g}, inflow advanced {choice['inflow_advance_h']} h); shading marks the calibration and validation
windows. Times are local (UTC-5).

**Table 3.** Stage scores at the gauge.

{md_table(st)}

### 4.2 Sensitivity to roughness and routing time

With the flow as observed (pass 1) the RMSE grows with roughness, because rougher models delay the wave more; once the inflow
is advanced by each model's routing time (pass 2), the RMSE falls to {cal['rmse_m'].min():.2f}-{cal['rmse_m'].max():.2f} m
and is nearly flat for multipliers of 1.25 and above (Figure 6a, Table 4). The simulated stage is compressed: about
{calb['range_ratio']:.0%} of the observed range in both windows (Figure 6b).

![Figure 6](../outputs/figures/ras_fig6_calibration.png)

**Figure 6.** (a) Stage RMSE in the calibration window against the Manning's n multiplier, with the inflow as observed (pass 1)
and advanced by the routing time shown next to each point (pass 2). (b) Simulated against observed stage above the gauge datum for the chosen run (calibration and
validation windows).

**Table 4.** Calibration runs. Pass 1 (flow as observed):

{md_table(c1)}

Pass 2 (inflow advanced by the routing time of each model):

{md_table(ct)}

Chosen multiplier: **{m:g}** (RMSE {choice['rmse_m']:.2f} m, inflow advanced {choice['inflow_advance_h']} h).{edge}

### 4.3 Wet area against Sentinel-1

The model wets almost all the water that Sentinel-1 sees, but much more besides (Figure 7, Table 5). The model-only area is not
a thin fringe (median depth {depths['2023-03-10']['false_alarm_depth_m_q25_q50_q75'][1]:.1f} m on 10 March), and
{veg_fa / tot_fa:.0%} of it is under tree or shrub cover (Figure 8).

![Figure 7](../outputs/figures/ras_fig7_sentinel1.png)

**Figure 7.** Agreement between the model wet area (depth > {thr} m) and the Sentinel-1 flood map at 18:44 local time on
(a) 10 March 2023 (calibration run; flow at the gauge {d10['gauge_flow_m3s']:.0f} m3/s) and (b) 22 March 2023 (steady run at
{d22['boundary_inflow_m3s']:.0f} m3/s). Dimmed areas were not compared: pixels already dark in the February 2023 composite
(VV below -13 dB), permanent water (JRC occurrence above 80 %) or terrain more than 15 m above the drainage (HAND).

**Table 5.** Contingency scores against Sentinel-1.

{md_table(s1t)}

![Figure 8](../outputs/figures/ras_fig8_false_alarms.png)

**Figure 8.** Compared area by ESA WorldCover class: wet in both, Sentinel-1 only and model only, on (a) 10 March and
(b) 22 March 2023.

### 4.4 Flood map

Over the calibration window the model wets {summ['max_depth_wet_km2']:.1f} km2 deeper than {thr} m,
{summ['max_depth_over_1m_km2']:.1f} km2 deeper than 1 m and {summ['max_depth_over_2m_km2']:.1f} km2 deeper than 2 m
(Figure 9). Given section 4.3, this map overstates the wet area at moderate flows and is shown as model output, not as a
hazard map. All runs close their volume balance (Table 6).

![Figure 9](../outputs/figures/ras_fig9_max_depth.png)

**Figure 9.** Maximum depth simulated over 8-19 March 2023 (peak inflow {summ['inflow_peak_m3s']:.0f} m3/s); inset: location in
the Piura basin.

**Table 6.** Volume balance of every run (inflow minus outflow is the water still stored in the area at the end).

{md_table(vt)}

## 5. Discussion

**What the stage tests.** The inflow is the gauge's own level converted to flow and advanced by the model's own routing time,
so the timing at the gauge matches by construction and also lifts the NSE. What the stage does test is the model's
stage-discharge relation at the gauge cell, and there the model is too flat: low peaks, high recessions, compressed range.

**Terrain.** Along the MERIT channel, the lowest FABDEM cell every 300 m goes down while moving upstream in
{summ['bed_profile_steps_downhill_going_upstream']} of {summ['bed_profile_steps']} steps, by up to
{summ['bed_profile_largest_drop_going_upstream_m']:.1f} m (`channel_bed_profile.csv`): the 30 m cells hold bars and banks
rather than the thalweg. A channel that is too wide and shallow explains together the compressed stage, the extra wet area
and the slow routing ({lag_min} to {lag_max} h for {summ['channel_km_boundary_to_gauge']:.1f} km; with no gauge upstream the
real travel time is unknown, so this last point is a hypothesis). The chosen roughness (sand bed n = {sand:.3f}) is high for a
sand-bed river and is best read as an effective value that compensates part of that geometry error.

**Comparison.** For an integrated 1D/2D HEC-RAS model of a storm on the Spercheios River (Greece), checked against a
Sentinel-1 flood map, Zotou et al. (2022) report CSI of 22-27.5 %, hit rate of 36.9-60.4 % and false alarm ratio of
62.1-68.2 %, and attribute the gaps to the SAR processing and data, the topography and the model structure; they also show
vegetated areas next to the channel where SAR did not detect the flood. The CSI here is of the same order; the hit rate is
higher and the false alarm ratio is higher.

**Limitations.**

1. No surveyed cross-section or bathymetry; FABDEM is the only terrain.
2. Tributaries between the boundary and the gauge and rain on the 2D area are not modelled.
3. {choice['inflow']['extrapolated_hours']} hours of the calibration event and {val_extrap} hours of the validation event are
   above the range of the rating curve, including the {vrow['inflow_peak_m3s']:.0f} m3/s validation peak.
4. The staff zero is unknown; the fitted value ({summ['staff_zero_elevation_m']:.2f} m) is
   {summ['staff_zero_elevation_m'] - gauge_bed:+.2f} m from the FABDEM bed of the gauge cell ({gauge_bed:.2f} m), which is
   plausible but not a check of the datum.
5. One gauge and one roughness factor: the RMSE changes by {flat_cm:.1f} cm between n x1.25 and n x2.
6. Only {d10['domain_km2']:.1f} of {b['area_km2']} km2 can be compared with Sentinel-1, and water under vegetation is often
   missed. A first validation run without the advance (n x{best1['multiplier']:g}) was computed and looked at before the
   advance rule was set; the multiplier was then chosen on the calibration window only.
7. Diffusion wave, {b['cell_size_m']:g} m cells, no bridges or levees; the validation wave is in the same month as the
   calibration, so it is not an independent season.

## 6. Conclusions

A HEC-RAS 2D model can be built and run end to end by script, which makes every step repeatable and checkable. Driven by the
observed flow, it reproduces the stage at the Tambo Grande gauge within {calb['rmse_m']:.2f}-{val['rmse_m']:.2f} m RMSE but
underestimates the peaks by {val['peak_obs_m'] - val['peak_sim_m']:.1f}-{calb['peak_obs_m'] - calb['peak_sim_m']:.1f} m and
overpredicts the wet area against Sentinel-1 (CSI {d22['csi']:.2f}-{d10['csi']:.2f}). On 30 m global terrain the model is a
tool to explore the event, not a flood hazard map. Surveyed channel sections or a channel survey are the first improvement.

## Data and code availability

All data are public and downloaded by the scripts (Table 1). Reproduce with:

```
python scripts/21_ras_build.py              # perimeter, terrain, land cover, mesh, geometries
python scripts/22_ras_runs.py s1ref         # Sentinel-1 February composite and exclusion mask (needs EE_PROJECT)
python scripts/22_ras_runs.py calibrate     # {2 * n_cal} runs of the March event (two passes)
python scripts/22_ras_runs.py validate      # validation event and steady 22 March run
python scripts/22_ras_runs.py evaluate      # scores, depth map, series and agreement maps (scripts/23_ras_evaluate.py)
python scripts/25_ras_figures.py            # figures
python scripts/24_ras_doc.py                # this report
```

HEC-RAS 7.0.2 must be installed in `{rc['install_dir']}`. The HEC-RAS project folder `{rc['project_dir']}` is rebuilt by the
scripts; terrain, land cover, geometry tables and results are not kept in the repository.

## References

- Chow, V. T. (1959). *Open-Channel Hydraulics*. McGraw-Hill, New York.
- Hawker, L., Uhe, P., Paulo, L., Sosa, J., Savage, J., Sampson, C., & Neal, J. (2022). A 30 m global map of elevation with
  forests and buildings removed. *Environmental Research Letters*, 17, 024016.
- Llauca, H., Montesinos-Caceres, C., Gutierrez-Reynaga, M., & Lavado-Casimiro, W. (2026). CAMELS-PE: Catchment Attributes
  and Meteorology for Large-sample Studies in Peru (v1.0.1) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.21195425
- Pekel, J.-F., Cottam, A., Gorelick, N., & Belward, A. S. (2016). High-resolution mapping of global surface water and its
  long-term changes. *Nature*, 540, 418-422.
- Torres, R., et al. (2012). GMES Sentinel-1 mission. *Remote Sensing of Environment*, 120, 9-24.
- US Army Corps of Engineers, Hydrologic Engineering Center. HEC-RAS 2D User's Manual. Davis, CA.
- Yamazaki, D., Ikeshima, D., Sosa, J., Bates, P. D., Allen, G. H., & Pavelsky, T. M. (2019). MERIT Hydro: A high-resolution
  global hydrography map based on latest topography dataset. *Water Resources Research*, 55, 5053-5073.
- Zanaga, D., et al. (2022). ESA WorldCover 10 m 2021 v200. Zenodo. https://doi.org/10.5281/zenodo.7254221
- Zotou, I., Karamvasis, K., Karathanassi, V., & Tsihrintzis, V. A. (2022). Potential of two SAR-based flood mapping approaches in supporting an
  integrated 1D/2D HEC-RAS model. *Water*, 14(24), 4020. https://doi.org/10.3390/w14244020
"""
    (REPO_ROOT / "docs" / "hec_ras_model.md").write_text(body, encoding="utf-8")
    print("docs/hec_ras_model.md written")


if __name__ == "__main__":
    main()
