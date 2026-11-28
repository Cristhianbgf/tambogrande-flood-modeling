# Tambogrande flood modelling: Piura River, March 2023

**A reproducible chain for the March 2023 flood of the Piura River at Tambogrande (Piura, Peru): observed rain and river
level, a rating curve, a short-range level forecast, a HEC-HMS basin model and a HEC-RAS 2D floodplain model, checked
against Sentinel-1. Every model and evaluation is built and run by script, and each one states what it can and cannot be
trusted for.**

The HEC-RAS 2D part is written up as a technical report in article form: [docs/hec_ras_model.md](docs/hec_ras_model.md).

![Workflow of the HEC-RAS 2D study](workflow.png)

## Table of contents

- [Why](#why) · [Results](#results) · [How the HEC tools are scripted](#how-the-hec-tools-are-scripted) ·
  [Data](#data) · [Reproduce](#reproduce) · [Repository structure](#repository-structure) ·
  [Limitations](#limitations) · [Citation](#citation) · [Licence](#licence)

## Why

In March 2023 the Piura River rose to about 1 300 m3/s at Tambogrande during the rains of cyclone Yaku. Flood studies in Peru
usually rely on hand-built HEC-HMS and HEC-RAS projects calibrated on one event. This repository builds the same tools by
script, uses only public observed data (SENAMHI hourly gauges, CAMELS-PE, Sentinel-1, global terrain), and tests each model
on data it did not see. It reports a model that does not pass a test as not passing.

## Results

| Component | What it does | Result |
|---|---|---|
| Terrain check | FABDEM and Copernicus GLO-30 against GEDI ground returns | RMSE 1.8 m for both; FABDEM used for the 2D model |
| Sentinel-1 flood maps | Change detection, 10 and 22 March 2023 | 4.6 and 2.1 km2 of new water in the study area |
| Rating curve | SENAMHI hourly level to flow, fitted to CAMELS-PE daily flow | Hourly flow for March 2023 to 2025 (R2 0.993) |
| Level forecast, +6 h and +12 h | LightGBM on gauge, upstream level and rain features | Skill over persistence on 2023-2025: 0.40 and 0.31 (0.67 and 0.54 on rising hours) |
| HEC-HMS 4.14 basin model | 6 subbasins, gauge rain by hourly Thiessen, calibrated on March 2023 and February 2024 | **Calibrates but does not validate blind** (NSE -0.66 to 0.35 on 2016-2019); not used downstream |
| HEC-RAS 7.0.2 2D model | 93 km2 of floodplain, observed inflow, Manning's n from WorldCover | Stage at the gauge within 0.34-0.41 m RMSE after one offset, but peaks 0.7-0.9 m low; wets far more than Sentinel-1 (CSI 0.21 and 0.13); **extent and depth map not validated** |

Details and every number: [level forecast](docs/level_forecast.md), [HEC-HMS model](docs/hms_model.md),
[HEC-RAS 2D model](docs/hec_ras_model.md).

### What the HEC-RAS model shows

* The match in time at the gauge holds by construction (the inflow is the gauge's own level through the rating curve), so
  the useful test is the stage-discharge relation of the model: it reproduces about 70 % of the observed stage range.
* Against Sentinel-1 the model wets 87 % of the water the satellite sees on 10 March, but only 21 % of what it wets is seen
  as water; 40 % of that extra area is under trees or shrubs, where radar misses water.
* The cause is the terrain: a 30 m global DEM does not resolve the channel bed (along the river its lowest cells go up and
  down by up to 5 m), so the simulated channel is too wide and shallow. Surveyed cross-sections or a channel survey are the
  first thing that would improve it.

![Stage at the Tambo Grande gauge](outputs/figures/ras_fig5_stage.png)

*Flow and stage at the Tambo Grande gauge: observed (black) and HEC-RAS 2D (blue), with the calibration and validation
windows shaded and the Sentinel-1 passes dashed (Figure 5 of the report).*

![Agreement with Sentinel-1](outputs/figures/ras_fig7_sentinel1.png)

*Model wet area against the Sentinel-1 flood maps of 10 and 22 March 2023 (Figure 7 of the report).*

## How the HEC tools are scripted

* **HEC-HMS 4.14**: project text files written from Python, runs through the HEC-HMS Jython batch interface, DSS read and
  written with `hecdss`, calibration driven from Python with HEC-HMS as the engine.
* **HEC-RAS 7.0.2**: terrain and geometry through `RasProcess.exe`, mesh and land cover layer through the `RasMapperLib`
  library called from Windows PowerShell (`scripts/ras_api/`), text project files from `src/tambogrande_flood/ras.py`, and
  runs with `Ras.exe -c`. Results are read from the plan HDF with `h5py`.

## Data

Downloaded by the scripts; nothing under `data/` is kept in the repository.

| Data | Source | Licence / terms |
|---|---|---|
| Hourly rain and river level | SENAMHI public station API | Public data, credit to SENAMHI |
| Daily flow, catchment polygon | CAMELS-PE v1.0.1 (Llauca et al., 2026), [doi:10.5281/zenodo.21195425](https://doi.org/10.5281/zenodo.21195425) | CC BY 4.0 |
| Sentinel-1 GRD, JRC Global Surface Water, GPM IMERG, GEDI L2A, TerraClimate | Google Earth Engine catalogue | Terms of each dataset |
| MERIT Hydro (Yamazaki et al., 2019) | Google Earth Engine catalogue | CC BY-NC 4.0 or ODbL 1.0 |
| FABDEM v1-2 | University of Bristol | CC BY-NC-SA 4.0 |
| ESA WorldCover 2021 | ESA | CC BY 4.0 |

Derived layers in the repository keep the licence of their source, not the MIT licence of the code: the subbasin,
reach and node shapefiles in `hec/hms/*/maps/` come from MERIT Hydro, the floodplain perimeter in
`hec/ras/tambogrande/Perimeter/` comes from MERIT Hydro HAND on the FABDEM grid, and the HEC-RAS figures come from a model
run on FABDEM.

Script 06b reads the CAMELS-PE daily flow of gauge PE_47E0522C for 2023-2025 from a local Excel extract
(`obs.daily_file` in `config.yml`); the same series is in the public CAMELS-PE record (script 17 downloads it), with
differences of up to 0.06 mm/day on common days.

## Reproduce

1. Create the environment: `conda env create -f environment.yml` (Python 3.12; `pysheds` and `hecdss` come from pip).
2. Set `EE_PROJECT` to your Google Earth Engine project (scripts 01-05, 11, 12, 17 and `22_ras_runs.py s1ref`). Set
   `MKL_THREADING_LAYER=SEQUENTIAL`; without it numpy matrix products can crash on Windows.
3. Install HEC-HMS 4.14 and HEC-RAS 7.0.2 (Windows) in the folders given in `config.yml`.
4. Run the scripts in order from the repository root:

| Scripts | Step |
|---|---|
| `01`-`05` | Watershed, terrain and land cover, GEDI check, Sentinel-1 flood maps, IMERG rain |
| `06`, `06b`, `07`, `08` | SENAMHI hourly data, CAMELS-PE daily flow, rating curve, 2015-2025 history |
| `09`, `10` | Travel times and the level forecast |
| `11`-`16` | HEC-HMS event model (March 2023 and February 2024) |
| `17`-`20` | HEC-HMS revision 2 and blind seasons, with its documentation |
| `21`-`25` | HEC-RAS 2D: build, run (`s1ref`, `calibrate`, `validate`, `evaluate`), documentation, figures |

Tests: `python -m pytest -q`.

## Repository structure

```
tambogrande-flood-modeling/
├── config.yml          # every setting and rule, with the reason for it
├── scripts/            # numbered steps 01-25; scripts/ras_api/ holds the PowerShell calls to RasMapperLib
├── src/tambogrande_flood/
│   ├── ras.py          # HEC-RAS 2D: geometry inputs, text files, runs, results, scores
│   ├── hms_*.py        # HEC-HMS project writing, runs and evaluation
│   ├── forecast.py     # level forecast
│   └── ...             # rating curve, Thiessen rain, DSS, Earth Engine helpers
├── hec/                # HEC-HMS projects with their run results; HEC-RAS text project files (geometry and results are rebuilt)
├── docs/               # method and results of each model; hec_ras_model.md is the HEC-RAS report
├── outputs/figures/    # figures used in the docs (ras_fig1 to ras_fig9 for the HEC-RAS report)
├── workflow.png        # workflow of the HEC-RAS 2D study
└── tests/
```

## Limitations

* One event and one gauge: the HEC-RAS validation wave is in the same month as its calibration.
* The flood extent and depth map of the 2D model are not validated and should not be used for zoning or design.
* The rating curve is extrapolated above its range for 28 hours of the calibration event and 10 hours of the validation
  event.
* Local rain on the floodplain and the tributaries between the model boundary and the gauge are not modelled.

## Citation

If you use this repository, please cite it as:

> Gamarra Fuentes, C. B. (2026). *Tambogrande flood modelling: Piura River, March 2023* [Software].
> https://github.com/Cristhianbgf/tambogrande-flood-modeling

and cite the data sources listed under [Data](#data).

## Licence

Code under the MIT licence (see [LICENSE](LICENSE)). Data and derived layers keep the licences of their sources listed above.
