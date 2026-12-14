# Calm Winds In the Northern Indian Ocean

Python code accompanying the study *Calm winds in the Northern Indian Ocean: spatial characteristics, environmental signatures, and long-term variability* (Maor et al.).

This repository contains scripts used to investigate the occurrence, spatial characteristics, seasonal variability, environmental conditions, and long-term changes of calm winds using AMSR2 satellite observations and ERA5 reanalysis.

Calm winds are defined as sea surface wind speeds of 1 m s⁻¹ or less under rain-free conditions. Spatially connected groups of calm-wind pixels are identified as **calm-wind patches**, allowing their area, lifetime, and surrounding environmental conditions to be characterized.

The study first examines the global distribution of calm winds using AMSR2 observations and then focuses on the Northern Indian Ocean, where the seasonal reversal of the monsoon circulation provides a setting for investigating calm-wind variability.

## Data

Two primary datasets are used:

- **AMSR2:** Level-3 daily ocean products from Remote Sensing Systems (RSS), including low- and medium-frequency sea surface wind speeds and rain rate. The analysis covers 2012–2023.
- **ERA5:** Reanalysis data from the European Centre for Medium-Range Weather Forecasts (ECMWF), including 10 m winds, sea surface temperature, precipitation, turbulent surface heat fluxes, sea-level pressure, and pressure vertical velocity. Data from 1979–2025 are analyzed, with long-term trends calculated for 1980–2025.

The original datasets are not distributed with this repository and must be obtained from their respective providers.

## Repository structure

```text
CalmWindPatches/
|
|-- Generation/
|   |-- AMSR2_PatchDetection.py
|   |-- AMSR2_RegridValidation.py
|   |-- ERA5_LocalTimeValidation.py
|   |-- ERA5_PatchEnvironment_Generator.py
|   |-- ERA5_WeakWindFraction_Generator.py
|   |-- ERA5_SLPWindClimatology_Generator.py
|   |-- ERA5_IOSpatialMasks_Generator.py
|   |-- ERA5_PatchLifetime_Generator.py
|
|-- Figures/
|   |-- Figure_01_AMSR2_ERA5_Validation.py
|   |-- Figure_02_03_AMSR2_Occurrence.py
|   |-- Figure_04_PatchCharacteristics.py
|   |-- Figure_05_SLPWindCirculation.py
|   |-- Figure_06_SLPGradient_WindSpeed.py
|   |-- Figure_07_09_EnvironmentalSignatures.py
|   |-- Figure_08_LongTermTrends.py
|   |-- Figure_S01_ERA5_SeasonalClimatology.py
|   |-- Figure_S02_S03_SeasonalSensitivity.py
|   |-- Figure_S04_PatchEvolution.py
|   |-- Figure_S07_S08_RegionalMonthlyTrends.py
|
|-- Analysis/
|   |-- ERA5_RegionMonthlyTrend.py
|   |-- Table_S01_WindThresholds.py
|   |-- Table_S02_AMSR2_OverlapSensitivity.py
|   |-- Table_S03_ERA5_OverlapSensitivity.py
|
|-- README.md
|-- LICENSE
```

## Analysis workflow

### AMSR2 processing

`AMSR2_PatchDetection.py` identifies calm-wind patches from AMSR2 observations using the low-frequency wind product, with additional consistency and quality-control criteria. It also reconstructs patch lifetimes using spatial overlap between consecutive satellite overpasses.

`AMSR2_RegridValidation.py` prepares AMSR2 wind observations for comparison with ERA5 on a common spatial grid.

### ERA5 processing

`ERA5_PatchEnvironment_Generator.py` identifies calm-wind patches and characterizes their spatial properties and surrounding environmental conditions, including sea surface temperature, turbulent surface heat fluxes, and lower-tropospheric vertical velocity.

`ERA5_PatchLifetime_Generator.py` reconstructs patch lifetimes from consecutive 3-hourly observations.

`ERA5_WeakWindFraction_Generator.py` calculates the fraction of valid rain-free ocean area experiencing weak winds at different wind-speed thresholds.

`ERA5_IOSpatialMasks_Generator.py` generates spatial masks of calm-wind occurrence at 3-hourly intervals, allowing coverage to be examined across different geographical regions.

`ERA5_SLPWindClimatology_Generator.py` calculates monthly sea-level-pressure and surface-wind climatologies used to examine the large-scale circulation associated with seasonal calm-wind variability.

`ERA5_LocalTimeValidation.py` prepares ERA5 wind fields corresponding to the nominal AMSR2 satellite overpass times for direct comparison.

### Statistical and sensitivity analyses

The `Analysis/` directory contains supporting analyses used in the manuscript and Supplementary Information.

- `ERA5_RegionMonthlyTrend.py` calculates regional and monthly trends in calm-wind coverage and generates intermediate data for Figures S7–S8.
- `Table_S01_WindThresholds.py` examines the sensitivity of long-term weak-wind coverage trends to wind-speed thresholds of 1, 2, and 3 m s⁻¹.
- `Table_S02_AMSR2_OverlapSensitivity.py` examines the sensitivity of AMSR2 patch lifetime statistics to the minimum spatial-overlap criterion.
- `Table_S03_ERA5_OverlapSensitivity.py` performs the corresponding lifetime sensitivity analysis for ERA5.

Long-term trends are estimated using the Theil–Sen slope estimator, and statistical significance is evaluated using Kendall rank correlation tests.

## Manuscript figures

| Figure | Script | Description |
|---|---|---|
| 1 | `Figure_01_AMSR2_ERA5_Validation.py` | Comparison of AMSR2 and ERA5 calm-wind coverage |
| 2–3 | `Figure_02_03_AMSR2_Occurrence.py` | Global occurrence and Northern Indian Ocean seasonal variability |
| 4 | `Figure_04_PatchCharacteristics.py` | Patch lifetime and area distributions |
| 5 | `Figure_05_SLPWindCirculation.py` | Seasonal sea-level pressure and surface-wind circulation |
| 6 | `Figure_06_SLPGradient_WindSpeed.py` | Seasonal basin-mean wind speed and horizontal SLP gradients |
| 7, 9 | `Figure_07_09_EnvironmentalSignatures.py` | Environmental differences within and surrounding calm-wind patches and their long-term comparison |
| 8 | `Figure_08_LongTermTrends.py` | Long-term changes in calm-wind coverage, patch detections, and patch-size categories |

## Supplementary figures and tables

| Figure | Script | Description |
|---|---|---|
| S1 | `Figure_S01_ERA5_SeasonalClimatology.py` | ERA5 seasonal occurrence and coverage |
| S2–S3 | `Figure_S02_S03_SeasonalSensitivity.py` | Regional seasonal variability and wind-speed threshold sensitivity |
| S4 | `Figure_S04_PatchEvolution.py` | Temporal evolution of an individual calm-wind patch |
| S5–S6 | `Figure_07_09_EnvironmentalSignatures.py` | Day/night and patch-size environmental comparisons |
| S7–S8 | `Figure_S07_S08_RegionalMonthlyTrends.py` | Regional annual and basin-wide monthly coverage trends |

| Table | Script | Description |
|---|---|---|
| S1 | `Table_S01_WindThresholds.py` | Long-term trend sensitivity to wind-speed thresholds |
| S2 | `Table_S02_AMSR2_OverlapSensitivity.py` | AMSR2 lifetime overlap sensitivity |
| S3 | `Table_S03_ERA5_OverlapSensitivity.py` | ERA5 lifetime overlap sensitivity |

## Study domain

The detailed analysis focuses on the Northern Indian Ocean, defined as 15°S–25°N and 40°E–100°E.

Regional analyses distinguish the Arabian Sea (5°–25°N, 50°–78°E), Bay of Bengal (5°–25°N, 78°–100°E), and equatorial Indian Ocean (5°S–5°N, 40°–100°E).

Some intermediate processing steps use larger geographical domains before the final study-region selection.

## Python dependencies

The principal Python packages used are:

- NumPy
- pandas
- xarray
- SciPy
- Matplotlib
- Cartopy
- netCDF4
- Shapely
- statsmodels

SQLite databases are accessed using Python's standard `sqlite3` library.

## Running the scripts

The scripts contain input and output paths corresponding to the computing environments used during the study. These paths must be adjusted before running the code on another system.

The general workflow is:

1. Obtain the required AMSR2 and ERA5 observations.
2. Run the relevant scripts in `Generation/` to produce the intermediate datasets.
3. Run the supporting calculations in `Analysis/` where required.
4. Run the scripts in `Figures/` to reproduce the manuscript and supplementary figures.

The complete processing workflow requires substantial input data and computational resources. Several figure scripts use intermediate NetCDF, CSV, or SQLite files generated during earlier processing steps.

## Citation

If you use this code, please cite the associated manuscript and the archived software release.

The manuscript reference and Zenodo DOI will be updated when available.

## License

This repository is distributed under the MIT License.
