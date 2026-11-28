# Scripted HEC-RAS 2D modelling of the March 2023 Piura River flood at Tambogrande, Peru, checked against river stage and Sentinel-1

*Technical report of this repository. Every number is read from the outputs of scripts 21 to 23 by `scripts/24_ras_doc.py`;
figures are drawn by `scripts/25_ras_figures.py`.*

## Abstract

A two-dimensional HEC-RAS 7.0.2 model of 93.46 km2 of the Piura River floodplain around Tambogrande was built and
run entirely by script, driven by the hourly flow observed at the SENAMHI Tambo Grande gauge, and evaluated against the gauge
stage and two Sentinel-1 scenes of the March 2023 flood. After advancing the inflow by the model's own routing time and
scaling a WorldCover-based Manning's n table by 1.6, the simulated stage matches the observed one with an RMSE of
0.34 m (NSE 0.89) in calibration and 0.39 m (NSE 0.92) on a later
flood wave, but the peaks are 0.89 and 0.74 m
too low and the simulated stage range is only 70% of the observed one. Against Sentinel-1 the model
captures 87% of the water seen on 10 March, but only 21% of the area it wets
is seen as water (critical success index 0.21; 0.13 on 22 March). The errors point to the 30 m global
terrain, which does not resolve the channel bed. The simulated stage at the gauge is usable as an approximation within that
error; the flood extent and the depth map are not validated.

## 1. Introduction

The Piura River in northern Peru floods repeatedly during strong rainy seasons; in March 2023 the rains associated with
cyclone Yaku raised the flow at Tambogrande to about 1305 m3/s. Flood studies in Peru are usually
built by hand in HEC-RAS and calibrated on a single event. This report builds the same kind of model by script, from public
data only, and asks a narrow question: how well can a 2D model on global terrain reproduce what was observed, namely the
river stage at the gauge and the water seen by Sentinel-1? The basin model (HEC-HMS) of the same repository calibrates but
does not validate blind ([hms_model.md](hms_model.md)), so the 2D model is driven by the observed flow instead.

## 2. Study area and data

The Piura River drains about 6 400 km2 above the Tambo Grande gauge (SENAMHI 47E0522C), from the western Andes to the
coastal plain (Figure 1a). The model covers 93.46 km2 of floodplain along 33.8 km
of channel around Tambogrande (Figure 1b). Table 1 lists the data. FABDEM has an RMSE of 1.8 m against GEDI
ground returns in the area (`dem_vs_gedi.csv`).

![Figure 1](../outputs/figures/ras_fig1_study_area.png)

**Figure 1.** (a) Piura River basin above the Tambo Grande gauge, with HEC-HMS subbasins, main rivers (MERIT Hydro, upstream
area at least 100 km2), SENAMHI stations and the HEC-RAS map area (orange). (b) HEC-RAS 2D area on FABDEM elevation, with the
inflow and outflow boundary lines, the Tambo Grande gauge and the town of Tambogrande. All maps in this report are drawn in
WGS 84 / UTM zone 17S and labelled with geographic coordinates (WGS 84) on the frame.

**Table 1.** Data used.

| Data | Source | Resolution | Use |
|---|---|---|---|
| Hourly river level and rain | SENAMHI automatic stations (public API) | 2015-2025, hourly | Rating curve, inflow, stage check |
| Daily discharge, gauge PE_47E0522C | CAMELS-PE v1.0.1 (Llauca et al., 2026) | daily | Rating curve; steady run of 22 March |
| Terrain | FABDEM v1-2 (Hawker et al., 2022) | 30 m | 2D terrain and floodplain perimeter |
| Land cover | ESA WorldCover 2021 (Zanaga et al., 2022) | 10 m | Manning's n |
| Flow directions, HAND | MERIT Hydro (Yamazaki et al., 2019) | 3 arc-second | Channel, floodplain perimeter |
| SAR backscatter (VV) | Sentinel-1 GRD, relative orbit 91 (Torres et al., 2012) | 10 m | Flood maps of 10 and 22 March 2023 |
| Surface water occurrence | JRC Global Surface Water (Pekel et al., 2016) | 30 m | Permanent water mask |

## 3. Methods

Figure 2 summarises the workflow.

![Figure 2](../outputs/figures/ras_fig2_workflow.png)

**Figure 2.** Workflow: data, pre-processing, HEC-RAS 2D runs in two passes, and evaluation against the gauge stage and
Sentinel-1.

### 3.1 Model set-up

The 2D flow area is the floodplain (MERIT HAND at most 10 m within
2000 m of the main channel), meshed with 33383 cells of 50 m
(Figure 3) on the FABDEM terrain with sub-grid hydraulic tables. Roughness comes from ESA WorldCover, one Manning's n per
class (Table 2, base values inside the ranges of Chow, 1959; built-up land has no class there and takes an assumed 0.10), all
scaled by one calibrated factor (Figure 4). The upstream boundary is a flow hydrograph on a line of up to
1600 m across the river; the downstream boundary is normal depth with the mean channel slope
of FABDEM (0.000382). HEC-RAS solves the diffusion wave equations with a fixed step of
20SEC. Each run starts dry with 12 h of the first inflow value.

![Figure 3](../outputs/figures/ras_fig3_mesh.png)

**Figure 3.** Computational mesh (50 m cells) around the Tambo Grande gauge on FABDEM elevation. The triangle is
the gauge at its SENAMHI coordinates; the cross marks the cell where the stage is scored (lowest bed within
250 m of those coordinates, 228 m away).

![Figure 4](../outputs/figures/ras_fig4_manning.png)

**Figure 4.** Manning's n used in the model: ESA WorldCover classes inside the 2D flow area, with the base values of Table 2
scaled by 1.6.

**Table 2.** Manning's n by land cover class.

| WorldCover class | base n | n x1.6 (used) |
|---|---|---|
| NoData | 0.04 | 0.064 |
| Tree cover | 0.1 | 0.16 |
| Shrubland | 0.07 | 0.112 |
| Grassland | 0.035 | 0.056 |
| Cropland | 0.04 | 0.064 |
| Built-up | 0.1 | 0.16 |
| Bare-sparse vegetation | 0.03 | 0.048 |
| Permanent water | 0.03 | 0.048 |
| Herbaceous wetland | 0.07 | 0.112 |

### 3.2 Building the model by script

RAS Mapper steps are scripted with the HEC-RAS libraries: `RasProcess.exe` for the terrain, the geometry file and its
terrain and Manning's n associations, and `RasMapperLib` classes called from Windows PowerShell for the mesh and the land
cover layer. The text project files are written by `src/tambogrande_flood/ras.py` and each run is computed with
`Ras.exe -c` as a single-plan project. Three problems were met and are handled in code: the perimeter is resampled at the
cell size (irregular vertex spacing makes the mesh generation fail), the area stays one DEM cell inside the DEM edge, and
each run is its own project (in batch mode Ras.exe files the results of any plan under p01).

### 3.3 Inflow and routing time

The inflow is the hourly flow at the Tambo Grande gauge from the rating curve of script 07; gaps up to
2 h are filled linearly and a longer gap ends the event. Because the gauge lies
20.3 km of channel downstream of the inflow boundary
(11.3 km in a straight line), the calibration runs twice. Pass 1 uses the flow as
observed and measures each model's routing time from the boundary to the gauge (the lag of best correlation between the
boundary inflow and the simulated gauge stage). Pass 2 advances the inflow by that time and is the one scored. This rule
was added after pass 1, which selected n x0.8 only because a smoother model delays the wave less.

### 3.4 Calibration and evaluation

**Stage.** The gauge reads from its own staff zero, so each calibration run fits one offset (median of observed minus
simulated stage) and is scored by RMSE over 2023-03-08 00:00 to 2023-03-19 00:00 at the cell with the lowest bed within
250 m of the gauge coordinates; the multiplier with the lowest RMSE among
0.8, 1, 1.25, 1.6, 2 is kept. Validation uses the flood wave of 2023-03-25 00:00 to
2023-03-28 10:00 with the same advance and the calibration offset fixed.

**Sentinel-1.** The flood maps of script 04 flag a pixel when VV drops by more than 3 dB from the February 2023 composite and
ends below -16 dB. Where the February VV is -13 dB or higher, this rule is the same as VV < -16 dB on the event date, so only
those pixels are compared, inside the 2D area and outside the permanent-water and HAND > 15 m masks. Model wet means a depth
above 0.1 m. Hit rate, false alarm ratio and critical success index (CSI) follow the usual contingency definitions. The
scenes were acquired at 18:44 local time; the 22 March scene falls in a 50 h gap of the hourly record, so that run holds
the CAMELS-PE daily mean (208.7 m3/s) until steady state (outflow 208.1 m3/s
at 18:44). Sentinel-1 was not used for calibration.

## 4. Results

### 4.1 Stage at the gauge

The model follows the sequence of rises and falls through both windows (Figure 5, Table 3), but it is too low at every
peak and too high in the recessions. Including the rising limb of 24 March, the validation gives RMSE 0.41 m
and NSE 0.91.

![Figure 5](../outputs/figures/ras_fig5_stage.png)

**Figure 5.** (a) Hourly flow at the Tambo Grande gauge from the rating curve and CAMELS-PE daily mean flow; dashed lines mark
the Sentinel-1 scenes and hatching the 50 h gap of the hourly record. (b) Observed and simulated stage above the gauge datum (simulated water surface plus the
calibration offset; n x1.6, inflow advanced 10 h); shading marks the calibration and validation
windows. Times are local (UTC-5).

**Table 3.** Stage scores at the gauge.

| window | hours | offset (m) | RMSE (m) | bias (m) | NSE | sim / obs range | observed peak (m) | simulated peak (m) | peak time error (h) |
|---|---|---|---|---|---|---|---|---|---|
| calibration (offset fitted) | 265 | -54.596 | 0.339 | -0.047 | 0.892 | 0.704 | 7.83 | 6.936 | -2.0 |
| validation (offset fixed from calibration) | 83 | -54.596 | 0.392 | 0.047 | 0.915 | 0.721 | 7.49 | 6.746 | -2.0 |
| validation from the first event hour, rising limb included (offset fixed) | 102 | -54.596 | 0.412 | -0.004 | 0.906 | 0.721 | 7.49 | 6.746 | -2.0 |
| validation (offset refitted, for reference) | 83 | -54.905 | 0.47 | -0.262 | 0.879 | 0.721 | 7.49 | 6.437 | -2.0 |

### 4.2 Sensitivity to roughness and routing time

With the flow as observed (pass 1) the RMSE grows with roughness, because rougher models delay the wave more; once the inflow
is advanced by each model's routing time (pass 2), the RMSE falls to 0.34-0.42 m
and is nearly flat for multipliers of 1.25 and above (Figure 6a, Table 4). The simulated stage is compressed: about
70% of the observed range in both windows (Figure 6b).

![Figure 6](../outputs/figures/ras_fig6_calibration.png)

**Figure 6.** (a) Stage RMSE in the calibration window against the Manning's n multiplier, with the inflow as observed (pass 1)
and advanced by the routing time shown next to each point (pass 2). (b) Simulated against observed stage above the gauge datum for the chosen run (calibration and
validation windows).

**Table 4.** Calibration runs. Pass 1 (flow as observed):

| n multiplier | RMSE (m) | NSE | routing time boundary to gauge (h) |
|---|---|---|---|
| 0.8 | 0.525 | 0.742 | 6 |
| 1.0 | 0.532 | 0.736 | 7 |
| 1.25 | 0.559 | 0.708 | 8 |
| 1.6 | 0.612 | 0.65 | 10 |
| 2.0 | 0.675 | 0.575 | 11 |

Pass 2 (inflow advanced by the routing time of each model):

| n multiplier | inflow advance (h) | RMSE (m) | NSE | offset (m) | sim / obs range | peak time error (h) | volume error (%) | run time (s) |
|---|---|---|---|---|---|---|---|---|
| 0.8 | 6 | 0.417 | 0.838 | -53.284 | 0.594 | -1.0 | 0.0008 | 700 |
| 1.0 | 7 | 0.374 | 0.87 | -53.702 | 0.642 | -1.0 | 0.0009 | 708 |
| 1.25 | 8 | 0.346 | 0.888 | -54.122 | 0.675 | -1.0 | 0.0011 | 706 |
| 1.6 | 10 | 0.339 | 0.892 | -54.596 | 0.704 | -2.0 | 0.0012 | 719 |
| 2.0 | 11 | 0.348 | 0.887 | -55.042 | 0.719 | -2.0 | 0.0013 | 722 |

Chosen multiplier: **1.6** (RMSE 0.34 m, inflow advanced 10 h).

### 4.3 Wet area against Sentinel-1

The model wets almost all the water that Sentinel-1 sees, but much more besides (Figure 7, Table 5). The model-only area is not
a thin fringe (median depth 1.4 m on 10 March), and
40% of it is under tree or shrub cover (Figure 8).

![Figure 7](../outputs/figures/ras_fig7_sentinel1.png)

**Figure 7.** Agreement between the model wet area (depth > 0.1 m) and the Sentinel-1 flood map at 18:44 local time on
(a) 10 March 2023 (calibration run; flow at the gauge 590 m3/s) and (b) 22 March 2023 (steady run at
209 m3/s). Dimmed areas were not compared: pixels already dark in the February 2023 composite
(VV below -13 dB), permanent water (JRC occurrence above 80 %) or terrain more than 15 m above the drainage (HAND).

**Table 5.** Contingency scores against Sentinel-1.

| date | wet depth (m) | observed flow at gauge (m3/s) | model inflow (m3/s) | compared area (km2) | Sentinel-1 water (km2) | model wet (km2) | hit rate | false alarm ratio | CSI |
|---|---|---|---|---|---|---|---|---|---|
| 2023-03-10 | 0.1 | 589.5 | 807.4 | 60.385 | 2.839 | 11.559 | 0.869 | 0.787 | 0.207 |
| 2023-03-10 | 0.05 | 589.5 | 807.4 | 60.385 | 2.839 | 11.855 | 0.875 | 0.79 | 0.204 |
| 2023-03-10 | 0.3 | 589.5 | 807.4 | 60.385 | 2.839 | 10.527 | 0.848 | 0.771 | 0.22 |
| 2023-03-22 | 0.1 | - | 208.7 | 60.385 | 1.222 | 5.63 | 0.633 | 0.863 | 0.127 |
| 2023-03-22 | 0.05 | - | 208.7 | 60.385 | 1.222 | 5.747 | 0.638 | 0.864 | 0.126 |
| 2023-03-22 | 0.3 | - | 208.7 | 60.385 | 1.222 | 5.246 | 0.609 | 0.858 | 0.13 |

![Figure 8](../outputs/figures/ras_fig8_false_alarms.png)

**Figure 8.** Compared area by ESA WorldCover class: wet in both, Sentinel-1 only and model only, on (a) 10 March and
(b) 22 March 2023.

### 4.4 Flood map

Over the calibration window the model wets 30.8 km2 deeper than 0.1 m,
20.6 km2 deeper than 1 m and 13.2 km2 deeper than 2 m
(Figure 9). Given section 4.3, this map overstates the wet area at moderate flows and is shown as model output, not as a
hazard map. All runs close their volume balance (Table 6).

![Figure 9](../outputs/figures/ras_fig9_max_depth.png)

**Figure 9.** Maximum depth simulated over 8-19 March 2023 (peak inflow 1305 m3/s); inset: location in
the Piura basin.

**Table 6.** Volume balance of every run (inflow minus outflow is the water still stored in the area at the end).

| run | inflow (hm3) | outflow (hm3) | outflow / inflow | volume accounting error (%) | run time (s) |
|---|---|---|---|---|---|
| cal_n080_adv | 713.1338 | 700.3752 | 0.9821 | 0.0008 | 700 |
| cal_n100_adv | 714.0352 | 699.2866 | 0.9793 | 0.0009 | 708 |
| cal_n125_adv | 714.9366 | 697.8314 | 0.9761 | 0.0011 | 706 |
| cal_n160_adv | 716.7394 | 696.3107 | 0.9715 | 0.0012 | 719 |
| cal_n200_adv | 717.6409 | 693.5601 | 0.9664 | 0.0013 | 722 |
| val_2503 | 257.2752 | 237.0148 | 0.9213 | 0.0028 | 340 |
| steady_0322 | 28.5502 | 12.0968 | 0.4237 | 0.0003 | 119 |

## 5. Discussion

**What the stage tests.** The inflow is the gauge's own level converted to flow and advanced by the model's own routing time,
so the timing at the gauge matches by construction and also lifts the NSE. What the stage does test is the model's
stage-discharge relation at the gauge cell, and there the model is too flat: low peaks, high recessions, compressed range.

**Terrain.** Along the MERIT channel, the lowest FABDEM cell every 300 m goes down while moving upstream in
21 of 61 steps, by up to
5.2 m (`channel_bed_profile.csv`): the 30 m cells hold bars and banks
rather than the thalweg. A channel that is too wide and shallow explains together the compressed stage, the extra wet area
and the slow routing (6 to 11 h for 20.3 km; with no gauge upstream the
real travel time is unknown, so this last point is a hypothesis). The chosen roughness (sand bed n = 0.048) is high for a
sand-bed river and is best read as an effective value that compensates part of that geometry error.

**Comparison.** For an integrated 1D/2D HEC-RAS model of a storm on the Spercheios River (Greece), checked against a
Sentinel-1 flood map, Zotou et al. (2022) report CSI of 22-27.5 %, hit rate of 36.9-60.4 % and false alarm ratio of
62.1-68.2 %, and attribute the gaps to the SAR processing and data, the topography and the model structure; they also show
vegetated areas next to the channel where SAR did not detect the flood. The CSI here is of the same order; the hit rate is
higher and the false alarm ratio is higher.

**Limitations.**

1. No surveyed cross-section or bathymetry; FABDEM is the only terrain.
2. Tributaries between the boundary and the gauge and rain on the 2D area are not modelled.
3. 28 hours of the calibration event and 10 hours of the validation event are
   above the range of the rating curve, including the 1196 m3/s validation peak.
4. The staff zero is unknown; the fitted value (54.60 m) is
   +0.25 m from the FABDEM bed of the gauge cell (54.34 m), which is
   plausible but not a check of the datum.
5. One gauge and one roughness factor: the RMSE changes by 0.9 cm between n x1.25 and n x2.
6. Only 60.4 of 93.46 km2 can be compared with Sentinel-1, and water under vegetation is often
   missed. A first validation run without the advance (n x0.8) was computed and looked at before the
   advance rule was set; the multiplier was then chosen on the calibration window only.
7. Diffusion wave, 50 m cells, no bridges or levees; the validation wave is in the same month as the
   calibration, so it is not an independent season.

## 6. Conclusions

A HEC-RAS 2D model can be built and run end to end by script, which makes every step repeatable and checkable. Driven by the
observed flow, it reproduces the stage at the Tambo Grande gauge within 0.34-0.39 m RMSE but
underestimates the peaks by 0.7-0.9 m and
overpredicts the wet area against Sentinel-1 (CSI 0.13-0.21). On 30 m global terrain the model is a
tool to explore the event, not a flood hazard map. Surveyed channel sections or a channel survey are the first improvement.

## Data and code availability

All data are public and downloaded by the scripts (Table 1). Reproduce with:

```
python scripts/21_ras_build.py              # perimeter, terrain, land cover, mesh, geometries
python scripts/22_ras_runs.py s1ref         # Sentinel-1 February composite and exclusion mask (needs EE_PROJECT)
python scripts/22_ras_runs.py calibrate     # 10 runs of the March event (two passes)
python scripts/22_ras_runs.py validate      # validation event and steady 22 March run
python scripts/22_ras_runs.py evaluate      # scores, depth map, series and agreement maps (scripts/23_ras_evaluate.py)
python scripts/25_ras_figures.py            # figures
python scripts/24_ras_doc.py                # this report
```

HEC-RAS 7.0.2 must be installed in `C:/Program Files (x86)/HEC/HEC-RAS/7.0.2`. The HEC-RAS project folder `hec/ras/tambogrande` is rebuilt by the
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
