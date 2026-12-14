# -*- coding: utf-8 -*-
"""
Created on Sun Nov 15 13:52:00 2026

@author: sagim
"""


# -*- coding: utf-8 -*-
"""
ERA5 RAIN-FREE WIND THRESHOLD SENSITIVITY

Period: 1980-2025
Regions: Northern Indian Ocean and global ocean
Thresholds: <=1, <=2, <=3 m/s
Condition: Rain-free

Annual values: mean of valid 3-hourly area fractions.
Trend: Theil-Sen slope and Kendall tau.

READ ONLY - PRINTS RESULTS - NO FILES SAVED
"""

from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

from scipy.stats import theilslopes, kendalltau


# ==========================================================
# CONFIGURATION
# ==========================================================

BASE = Path(
    r"C:\Users\sagim\Weizmann Institute Dropbox"
    r"\Sagi Maor\0Wind\ClimChange"
)

NC_FILE = BASE / "ERA5_WeakWind_1979_2025_merged.nc"

START_YEAR = 1980
END_YEAR = 2025

THRESHOLDS = (1.0, 2.0, 3.0)

REGIONS = ("indian", "global")

MIN_COMPLETENESS = 0.95


# ==========================================================
# ANNUAL FRACTIONS
# ==========================================================

def annual_values(da, region, threshold):

    times = pd.DatetimeIndex(da.time.values)

    if times.has_duplicates:
        raise ValueError("Duplicate timestamps")

    values = np.asarray(da.values, dtype=float)

    if (
        np.any(np.isinf(values))
        or np.any(
            (values[np.isfinite(values)] < 0)
            | (values[np.isfinite(values)] > 1)
        )
    ):
        raise ValueError(
            f"Invalid fractions: {region}, {threshold}"
        )

    series = pd.Series(
        values,
        index=times
    ).sort_index()

    annual = []

    for year in range(START_YEAR, END_YEAR + 1):

        start = pd.Timestamp(year, 1, 1)
        end = pd.Timestamp(year + 1, 1, 1)

        expected = pd.date_range(
            start,
            end,
            freq="3h",
            inclusive="left"
        )

        subset = series.loc[
            (series.index >= start)
            & (series.index < end)
        ]

        if not subset.index.equals(expected):
            raise ValueError(
                f"Missing/shifted timestamps: "
                f"{region}, {threshold}, {year}"
            )

        completeness = (
            subset.notna().sum() / len(expected)
        )

        if completeness < MIN_COMPLETENESS:
            raise ValueError(
                f"Low completeness: "
                f"{region}, {threshold}, {year}: "
                f"{completeness:.2%}"
            )

        annual.append((
            year,
            100 * subset.mean(),
            completeness
        ))

    return pd.DataFrame(
        annual,
        columns=[
            "year",
            "fraction_percent",
            "completeness"
        ]
    )


# ==========================================================
# MAIN
# ==========================================================

def main():

    if not NC_FILE.is_file():
        raise FileNotFoundError(NC_FILE)

    rows = []

    with xr.open_dataset(NC_FILE) as ds:

        for region in REGIONS:

            for threshold in THRESHOLDS:

                da = ds["fraction"].sel(
                    region=region,
                    condition="rainfree",
                    threshold=threshold
                )

                annual = annual_values(
                    da,
                    region,
                    threshold
                )

                x = annual.year.to_numpy(
                    dtype=float
                )

                y = annual.fraction_percent.to_numpy(
                    dtype=float
                )

                slope, intercept, lo, hi = theilslopes(
                    y,
                    x,
                    alpha=0.95
                )

                tau, p = kendalltau(x, y)

                rows.append({
                    "Region": (
                        "Northern Indian Ocean"
                        if region == "indian"
                        else "Global ocean"
                    ),
                    "Threshold (m/s)": f"<= {threshold:g}",
                    "Mean fraction (%)": y.mean(),
                    "Slope (pp/decade)": slope * 10,
                    "95% CI lower": lo * 10,
                    "95% CI upper": hi * 10,
                    "Kendall tau": tau,
                    "Kendall p": p,
                    "Years": len(y),
                    "Min completeness (%)": (
                        100 * annual.completeness.min()
                    ),
                })

    result = pd.DataFrame(rows)

    print(
        "\nERA5 RAIN-FREE THRESHOLD SENSITIVITY, "
        "1980-2025"
    )

    print(
        "Annual values = mean of valid "
        "3-hourly area fractions."
    )

    print(
        "Denominator = valid rain-free ocean area "
        "at each analysis time."
    )

    print(
        result.to_string(
            index=False,
            float_format=lambda v: f"{v:.6g}"
        )
    )

    print(
        "\nNOTE: Theil-Sen 95% confidence intervals "
        "apply to trend slopes, not annual means."
    )

    print(
        "NOTE: Kendall p-values are uncorrected "
        "for temporal autocorrelation."
    )

    print(
        "NOTE: Thresholds are cumulative "
        "(<=1 is included in <=2 and <=3)."
    )

    print("DONE - NO FILES SAVED")


if __name__ == "__main__":
    main()
