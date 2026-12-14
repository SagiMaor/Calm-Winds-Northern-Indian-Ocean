
# -*- coding: utf-8 -*-
"""
REVISED FIGURE 6
Northern Indian Ocean seasonal circulation

Monthly climatology of:
1. Basin-mean 10 m wind speed
2. Basin-mean horizontal SLP-gradient magnitude

Gradient is calculated from each year-month mean
SLP field before spatial averaging.

Ocean-only, cosine-latitude-weighted averages.

READ ONLY INPUTS.
NOTHING SAVED BY DEFAULT.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from scipy.stats import linregress
import cartopy.feature as cfeature
from shapely.ops import unary_union

try:
    from shapely import contains_xy
except ImportError:
    from shapely.vectorized import contains as contains_xy


# ==========================================================
# CONFIGURATION
# ==========================================================

BASE = Path(
    r"C:\Users\sagim\Weizmann Institute Dropbox"
    r"\Sagi Maor\0Wind\ClimChange"
)

NC_FILE = BASE / "SLP_Climatology_Final.nc"

OUTPUT_FILE = BASE / 'SLP_Final_Plots'/ "Figure_6_SLP_Gradient.png"

SAVE_FIGURE = True

START_YEAR = 1980
END_YEAR = 2025

LAT_MIN, LAT_MAX = -15.0, 25.0
LON_MIN, LON_MAX = 40.0, 100.0

EARTH_RADIUS_KM = 6371.0088

MONTH_NAMES = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
]

FIG_DPI = 300
# ==========================================================
# REGRESSION FIGURE CONFIGURATION
# ==========================================================

PLOT_REGRESSION = True

SAVE_REGRESSION = True

REGRESSION_FILE = (
    BASE / "SLP_Final_Plots"
    / "Figure_S4_SLP_Wind_Regression.png"
)

N_BOOTSTRAP = 5000
RANDOM_SEED = 42
# Optional display of shaded monsoon transitions
SHOW_TRANSITIONS = True

# These are visual guides, not statistically
# determined transition boundaries.
TRANSITION_PERIODS = [
    (2.5, 4.5),
    (9.5, 11.5)
]


# ==========================================================
# OCEAN MASK
# ==========================================================

def make_ocean_mask(lat, lon):

    print("Building ocean mask...")

    geometries = list(
        cfeature.NaturalEarthFeature(
            "physical", "land", "10m"
        ).geometries()
    )

    land_union = unary_union(geometries)

    lon2d, lat2d = np.meshgrid(lon, lat)

    land = contains_xy(
        land_union, lon2d, lat2d
    )

    return ~np.asarray(land, dtype=bool)


# ==========================================================
# AREA-WEIGHTED BASIN MEAN
# ==========================================================

def basin_mean(field, lat, lon, ocean):

    selected = (
        (lat[:, None] >= LAT_MIN)
        & (lat[:, None] <= LAT_MAX)
        & (lon[None, :] >= LON_MIN)
        & (lon[None, :] <= LON_MAX)
        & ocean
        & np.isfinite(field)
    )

    weights = np.broadcast_to(
        np.cos(np.deg2rad(lat))[:, None],
        field.shape
    )

    denominator = np.sum(
        np.where(selected, weights, 0.0)
    )

    if denominator <= 0:
        return np.nan

    return float(
        np.sum(
            np.where(selected, field * weights, 0.0)
        ) / denominator
    )


# ==========================================================
# HORIZONTAL SLP-GRADIENT MAGNITUDE
# ==========================================================

def horizontal_gradient(slp, lat, lon):

    lat_rad = np.deg2rad(lat)
    lon_rad = np.deg2rad(lon)

    dp_dlat = np.gradient(
        slp,
        lat_rad,
        axis=0,
        edge_order=2
    )

    dp_dlon = np.gradient(
        slp,
        lon_rad,
        axis=1,
        edge_order=2
    )

    dp_dy = dp_dlat / EARTH_RADIUS_KM

    dp_dx = (
        dp_dlon
        / (
            EARTH_RADIUS_KM
            * np.cos(lat_rad)[:, None]
        )
    )

    return np.hypot(
        dp_dx, dp_dy
    ) * 1000.0


# ==========================================================
# MONTHLY CLIMATOLOGY
# ==========================================================

def monthly_statistics(values, months):

    means = np.full(12, np.nan)
    stds = np.full(12, np.nan)
    counts = np.zeros(12, dtype=int)

    for month in range(1, 13):

        subset = np.asarray(values)[
            np.asarray(months) == month
        ]

        subset = subset[np.isfinite(subset)]

        counts[month - 1] = len(subset)

        if len(subset):
            means[month - 1] = subset.mean()

        if len(subset) > 1:
            stds[month - 1] = subset.std(ddof=1)

    return means, stds, counts


# ==========================================================
# DESEASONALIZED SLP-WIND REGRESSION
# ==========================================================

def plot_deseasonalized_regression(
    years, months, gradient_values, wind_values
):

    # ------------------------------------------------------
    # BUILD YEAR-MONTH DATAFRAME
    # ------------------------------------------------------

    df = pd.DataFrame({
        "year": np.asarray(years, dtype=int),
        "month": np.asarray(months, dtype=int),
        "gradient": np.asarray(
            gradient_values, dtype=float
        ),
        "wind": np.asarray(
            wind_values, dtype=float
        )
    })

    df = df.replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    if len(df) < 3:
        raise ValueError(
            "Insufficient data for regression"
        )

    if df.duplicated(["year", "month"]).any():
        raise ValueError(
            "Duplicate year-month observations"
        )

    # ------------------------------------------------------
    # REMOVE THE MEAN SEASONAL CYCLE
    # ------------------------------------------------------

    monthly_means = df.groupby("month")[
        ["gradient", "wind"]
    ].transform("mean")

    df["gradient_anom"] = (
        df["gradient"] - monthly_means["gradient"]
    )

    df["wind_anom"] = (
        df["wind"] - monthly_means["wind"]
    )

    x = df["gradient_anom"].to_numpy(float)
    y = df["wind_anom"].to_numpy(float)

    # ------------------------------------------------------
    # LINEAR REGRESSION
    # ------------------------------------------------------

    fit = linregress(x, y)

    r = fit.rvalue
    r2 = r ** 2
    slope = fit.slope
    intercept = fit.intercept

    # ------------------------------------------------------
    # YEAR-BLOCK BOOTSTRAP
    # ------------------------------------------------------

    rng = np.random.default_rng(RANDOM_SEED)

    unique_years = np.sort(
        df["year"].unique()
    )

    year_groups = {
        year: df.loc[
            df["year"] == year
        ].copy()
        for year in unique_years
    }

    boot = []

    for _ in range(N_BOOTSTRAP):

        sampled_years = rng.choice(
            unique_years,
            size=len(unique_years),
            replace=True
        )

        sample = pd.concat(
            [
                year_groups[year]
                for year in sampled_years
            ],
            ignore_index=True
        )

        # Recalculate the monthly reference
        # within the bootstrap sample.
        sample_means = sample.groupby("month")[
            ["gradient", "wind"]
        ].transform("mean")

        bx = (
            sample["gradient"].to_numpy(float)
            - sample_means["gradient"].to_numpy(float)
        )

        by = (
            sample["wind"].to_numpy(float)
            - sample_means["wind"].to_numpy(float)
        )

        if (
            np.std(bx) <= 0
            or np.std(by) <= 0
        ):
            continue

        result = linregress(bx, by)

        boot.append([
            result.rvalue,
            result.rvalue ** 2,
            result.slope
        ])

    boot = np.asarray(boot)

    if len(boot) == 0:
        raise ValueError(
            "No valid bootstrap replicates"
        )

    ci = np.percentile(
        boot,
        [2.5, 97.5],
        axis=0
    )

    # ------------------------------------------------------
    # PRINT STATISTICS
    # ------------------------------------------------------

    print("\n" + "=" * 75)
    print("DESEASONALIZED SLP-WIND REGRESSION")
    print("=" * 75)

    print(f"Observations: {len(df)}")
    print(f"Years: {len(unique_years)}")

    print(
        f"Pearson r = {r:+.4f} "
        f"[{ci[0, 0]:+.4f}, {ci[1, 0]:+.4f}]"
    )

    print(
        f"R2 = {r2:.4f} "
        f"[{ci[0, 1]:.4f}, {ci[1, 1]:.4f}]"
    )

    print(
        f"Slope = {slope:+.4f} "
        f"[{ci[0, 2]:+.4f}, {ci[1, 2]:+.4f}]"
    )

    print(
        "Confidence intervals: 95% year-block bootstrap"
    )

    # ------------------------------------------------------
    # PLOT
    # ------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(7, 5.5)
    )

    ax.scatter(
        x,
        y,
        s=22,
        alpha=0.55,
        color="tab:blue",
        edgecolors="none",
        zorder=2
    )

    xx = np.linspace(
        np.min(x),
        np.max(x),
        200
    )

    yy = intercept + slope * xx

    ax.plot(
        xx,
        yy,
        color="tab:red",
        linewidth=2,
        label="Linear regression",
        zorder=3
    )

    ax.axhline(
        0,
        color="0.5",
        linewidth=0.8,
        linestyle="--"
    )

    ax.axvline(
        0,
        color="0.5",
        linewidth=0.8,
        linestyle="--"
    )

    # ------------------------------------------------------
    # STATISTICS BOX
    # ------------------------------------------------------

    stats_text = (
        f"$r$ = {r:.3f}\n"
        f"$R^2$ = {r2:.3f}\n"
        f"$N$ = {len(df)}"
    )

    ax.text(
        0.04,
        0.96,
        stats_text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=11,
        bbox=dict(
            facecolor="white",
            edgecolor="0.8",
            alpha=0.9
        )
    )

    # ------------------------------------------------------
    # FORMATTING
    # ------------------------------------------------------

    ax.set_xlabel(
        "SLP-gradient anomaly "
        "(hPa per 1000 km)",
        fontsize=12,
        fontweight="bold"
    )

    ax.set_ylabel(
        "Wind-speed anomaly "
        "(m s$^{-1}$)",
        fontsize=12,
        fontweight="bold"

    )

    ax.grid(
        alpha=0.2,
        linestyle="--"
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.tick_params(
        axis="both",
        labelsize=11
    )

    fig.tight_layout()

    # ------------------------------------------------------
    # OPTIONAL SAVE
    # ------------------------------------------------------

    if SAVE_REGRESSION:

        REGRESSION_FILE.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        fig.savefig(
            REGRESSION_FILE,
            dpi=FIG_DPI,
            bbox_inches="tight"
        )

        print(
            "Regression figure saved:",
            REGRESSION_FILE
        )

    plt.show()

# ==========================================================
# MAIN
# ==========================================================

def main():

    if not NC_FILE.is_file():
        raise FileNotFoundError(NC_FILE)

    print("Opening:", NC_FILE)

    with xr.open_dataset(NC_FILE) as ds:

        required = [
            "SLP_year_month",
            "WindSpeed_year_month",
            "year",
            "calendar_month"
        ]

        missing = [
            name for name in required
            if name not in ds
        ]

        if missing:
            raise KeyError(
                f"Missing variables: {missing}"
            )

        lat = ds["lat"].values
        lon = ds["lon"].values

        years = ds["year"].values
        months = ds["calendar_month"].values

        selected = (
            (years >= START_YEAR)
            & (years <= END_YEAR)
        )

        slp = ds["SLP_year_month"].values[selected]
        wind = ds["WindSpeed_year_month"].values[selected]

        years = years[selected]
        months = months[selected]

        if (
            "expected_snapshots" in ds
            and "processed_snapshots" in ds
        ):
            expected = ds["expected_snapshots"].values[
                selected
            ]
            processed = ds["processed_snapshots"].values[
                selected
            ]

            if np.any(expected != processed):
                raise ValueError(
                    "Incomplete year-month records"
                )

    # Check full geographical coverage
    if (
        lat.min() > LAT_MIN
        or lat.max() < LAT_MAX
        or lon.min() > LON_MIN
        or lon.max() < LON_MAX
    ):
        raise ValueError(
            "NetCDF does not cover the study domain"
        )

    print(
        f"Period: {years.min()}-{years.max()}"
    )

    ocean = make_ocean_mask(lat, lon)

    gradient_values = []
    wind_values = []

    print("Calculating year-month basin means...")

    for i in range(len(years)):

        gradient_field = horizontal_gradient(
            slp[i], lat, lon
        )

        gradient_values.append(
            basin_mean(
                gradient_field, lat, lon, ocean
            )
        )

        wind_values.append(
            basin_mean(
                wind[i], lat, lon, ocean
            )
        )

    gradient_values = np.asarray(
        gradient_values
    )

    wind_values = np.asarray(
        wind_values
    )

    # ------------------------------------------------------
    # CLIMATOLOGY
    # ------------------------------------------------------

    grad_mean, grad_std, grad_n = monthly_statistics(
        gradient_values, months
    )

    wind_mean, wind_std, wind_n = monthly_statistics(
        wind_values, months
    )

    # ------------------------------------------------------
    # PRINT VALUES
    # ------------------------------------------------------

    print("\n" + "=" * 78)
    print("REVISED FIGURE 6 - MONTHLY CLIMATOLOGY")
    print("=" * 78)

    print(
        f"{'Month':<8}"
        f"{'Gradient':>13}"
        f"{'Grad STD':>13}"
        f"{'Wind':>13}"
        f"{'Wind STD':>13}"
        f"{'Years':>8}"
    )

    for i, name in enumerate(MONTH_NAMES):

        print(
            f"{name:<8}"
            f"{grad_mean[i]:>13.4f}"
            f"{grad_std[i]:>13.4f}"
            f"{wind_mean[i]:>13.3f}"
            f"{wind_std[i]:>13.3f}"
            f"{grad_n[i]:>8}"
        )

    # ------------------------------------------------------
    # CLIMATOLOGICAL CORRELATION
    # ------------------------------------------------------

    valid = (
        np.isfinite(grad_mean)
        & np.isfinite(wind_mean)
    )

    r = np.corrcoef(
        grad_mean[valid],
        wind_mean[valid]
    )[0, 1]

    print(
        f"\nClimatological Pearson r = {r:+.4f}"
    )

    # ------------------------------------------------------
    # PLOT
    # ------------------------------------------------------

    x = np.arange(1, 13)

    fig, ax1 = plt.subplots(
        figsize=(10, 5.5)
    )

    ax2 = ax1.twinx()

    # Wind speed - left axis
    wind_line, = ax1.plot(
        x,
        wind_mean,
        color="black",
        linewidth=2.5,
        marker="o",
        markersize=5,
        label="10 m wind speed"
    )

    ax1.fill_between(
        x,
        wind_mean - wind_std,
        wind_mean + wind_std,
        color="0.5",
        alpha=0.18
    )

    # SLP gradient - right axis
    gradient_line, = ax2.plot(
        x,
        grad_mean,
        color="tab:red",
        linewidth=2.5,
        marker="s",
        markersize=5,
        label="Horizontal SLP-gradient magnitude"
    )

    ax2.fill_between(
        x,
        grad_mean - grad_std,
        grad_mean + grad_std,
        color="tab:red",
        alpha=0.13
    )

    # Monsoon transition shading
    if SHOW_TRANSITIONS:

        for left, right in TRANSITION_PERIODS:

            ax1.axvspan(
                left,
                right,
                color="0.7",
                alpha=0.12,
                zorder=0
            )

    # Formatting
    ax1.set_xlim(0.5, 12.5)

    ax1.set_xticks(
        x, MONTH_NAMES
    )

    ax1.set_xlabel(
        "Month",
        fontsize=12,
        fontweight="bold"

    )

    ax1.set_ylabel(
        "Mean wind speed (m s$^{-1}$)",
        fontsize=12,
        color="black",
        fontweight="bold"

    )

    ax2.set_ylabel(
        "Mean SLP gradient (hPa per 1000 km)",
        fontsize=12,
        color="tab:red",
        fontweight="bold"

    )

    ax1.tick_params(
        axis="y",
        labelcolor="black"
    )

    ax2.tick_params(
        axis="y",
        labelcolor="tab:red"
    )

    ax1.grid(
        alpha=0.2,
        linestyle="--"
    )

    ax1.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)

    # Shared legend
    ax1.legend(
        [wind_line, gradient_line],
        [
            "10 m wind speed",
            "Horizontal SLP-gradient magnitude"
        ],
        loc="upper left",
        frameon=False,
        fontsize=10,

    )

    fig.tight_layout()

    if SAVE_FIGURE:

        fig.savefig(
            OUTPUT_FILE,
            dpi=FIG_DPI,
            bbox_inches="tight"
        )

        print("Saved:", OUTPUT_FILE)

    plt.show()

    # ------------------------------------------------------
    # SUPPLEMENTARY REGRESSION FIGURE
    # ------------------------------------------------------
    
    if PLOT_REGRESSION:
    
        plot_deseasonalized_regression(
            years,
            months,
            gradient_values,
            wind_values
        )
    
    print("\nDONE")


if __name__ == "__main__":
    main()
