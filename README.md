# CalmWindPatches

Python code for the detection, tracking, characterization, and analysis of oceanic calm-wind patches using AMSR2 satellite observations and ERA5 reanalysis.

This repository contains the data-processing, statistical-analysis, and figure-generation scripts associated with our study of spatially connected regions of extremely weak sea surface winds, referred to as **calm-wind patches**.

The study focuses primarily on the Northern Indian Ocean, examining the geographical distribution, seasonal variability, spatial characteristics, lifetime, environmental conditions, and long-term changes of calm-wind patches.

## Data

The analysis uses two primary datasets:

- **AMSR2:** Level-3 daily ocean products from Remote Sensing Systems (RSS), including low- and medium-frequency sea surface wind speeds and precipitation-related measurements.
- **ERA5:** Reanalysis data from the European Centre for Medium-Range Weather Forecasts (ECMWF), including 10 m winds, sea surface temperature, precipitation, surface heat fluxes, sea-level pressure, and pressure vertical velocity.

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
|   |-- ERA5_RegionalMonthlyTrends.py
|   |-- ERA5_LifetimeOverlapSensitivity.py
|   |-- Table_S01_WindThresholdTrends.py
|
|-- README.md
|-- LICENSE
```

The filenames correspond to the organized versions of the scripts. Some scripts generate multiple figures or intermediate analysis products.

## Analysis workflow

### 1. AMSR2 processing

`AMSR2_PatchDetection.py` identifies spatially connected calm-wind regions using AMSR2 observations and tracks their evolution between consecutive satellite overpasses using a persistent spatial-overlap criterion.

`AMSR2_RegridValidation.py` prepares AMSR2 observations on a 0.5° grid for comparison with ERA5.

### 2. ERA5 processing

`ERA5_PatchEnvironment_Generator.py` identifies ERA5 calm-wind patches and calculates their spatial characteristics and surrounding environmental conditions.

`ERA5_PatchLifetime_Generator.py` reconstructs patch lifetimes using persistent spatial overlap between consecutive 3-hourly observations.

`ERA5_WeakWindFraction_Generator.py` calculates weak-wind coverage for different wind-speed thresholds, providing the data used in the seasonal and long-term trend analyses.

`ERA5_IOSpatialMasks_Generator.py` generates monthly NetCDF files containing 3-hourly spatial masks of valid and weak-wind ocean cells. These files allow regional coverage to be calculated for different geographical boundaries without reprocessing the original ERA5 observations.

`ERA5_SLPWindClimatology_Generator.py` produces the monthly sea-level-pressure and surface-wind climatologies used to investigate the large-scale seasonal circulation.

`ERA5_LocalTimeValidation.py` prepares ERA5 observations corresponding to the nominal AMSR2 overpass times for direct comparison.

### 3. Statistical analyses

The `Analysis/` directory contains supporting calculations used in the manuscript and Supplementary Information.

- `ERA5_RegionalMonthlyTrends.py` calculates annual and monthly regional calm-wind coverage trends and generates the intermediate CSV used for supplementary regional trend figures.
- `ERA5_LifetimeOverlapSensitivity.py` evaluates the sensitivity of reconstructed ERA5 patch lifetimes to the spatial-overlap criterion.
- `Table_S01_WindThresholdTrends.py` evaluates the sensitivity of long-term weak-wind coverage trends to the selected wind-speed threshold.

Long-term trends are estimated using the Theil–Sen slope estimator, with Kendall rank correlation tests used to assess statistical significance.

## Manuscript figures

| Figure | Script | Description |
|---|---|---|
| 1 | `Figure_01_AMSR2_ERA5_Validation.py` | AMSR2–ERA5 comparison |
| 2–3 | `Figure_02_03_AMSR2_Occurrence.py` | Calm-wind occurrence and spatial characteristics |
| 4 | `Figure_04_PatchCharacteristics.py` | Patch lifetime and area distributions |
| 5 | `Figure_05_SLPWindCirculation.py` | Seasonal large-scale atmospheric circulation |
| 6 | `Figure_06_SLPGradient_WindSpeed.py` | Seasonal wind speed and sea-level-pressure gradients |
| 7, 9 | `Figure_07_09_EnvironmentalSignatures.py` | Environmental characteristics of calm-wind patches |
| 8 | `Figure_08_LongTermTrends.py` | Long-term changes in calm-wind coverage and patch detections |

## Supplementary figures

| Figure | Script | Description |
|---|---|---|
| S1 | `Figure_S01_ERA5_SeasonalClimatology.py` | ERA5 seasonal occurrence and coverage |
| S2–S3 | `Figure_S02_S03_SeasonalSensitivity.py` | Regional seasonal variability and wind-speed threshold sensitivity |
| S4 | `Figure_S04_PatchEvolution.py` | Example of calm-wind patch evolution |
| S5–S6 | `Figure_07_09_EnvironmentalSignatures.py` | Day/night and patch-size environmental comparisons |
| S7–S8 | `Figure_S07_S08_RegionalMonthlyTrends.py` | Annual regional and monthly basin-wide coverage trends |

The supporting tables are calculated using scripts in `Analysis/` and the relevant patch-tracking analyses.

## Study domain

The primary Northern Indian Ocean study domain is defined as 15°S–25°N and 40°E–100°E.

Regional analyses distinguish the Arabian Sea, Bay of Bengal, and equatorial Indian Ocean (5°S–5°N). Some intermediate processing uses larger spatial domains.

## Python dependencies

The principal Python packages are:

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

Additional dependencies may be required for particular processing environments.

## Running the scripts

The scripts contain input and output paths corresponding to the computing environments used during the study. These paths must be updated before running the scripts on another system.

The general workflow is:

1. Obtain the required AMSR2 and ERA5 datasets.
2. Run the relevant scripts in `Generation/` to produce the intermediate datasets.
3. Run the supporting calculations in `Analysis/` where required.
4. Run the scripts in `Figures/` to reproduce the manuscript and supplementary figures.

The full ERA5 and AMSR2 processing workflows require substantial input data and computational resources. Figure-generation scripts generally operate on previously generated NetCDF, CSV, or SQLite files.

## Citation

If you use this code, please cite the associated manuscript and the archived software release.

The manuscript reference and Zenodo DOI will be added when available.

## License

This repository is distributed under the MIT License.
