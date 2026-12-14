# -*- coding: utf-8 -*-
"""
Created on Mon Nov  9 13:59:24 2026

@author: sagim
"""


# ============================================================
# FIGURE 4 - ERA5 VALIDATION AGAINST AMSR2
# ============================================================
#
# (a) Normalized monthly calm-wind pixel occurrence
# (b) Monthly calm-wind occurrence: ERA5 vs AMSR2
#
# Both datasets:
#   - 0.5-degree grid
#   - Same Northern Indian Ocean domain
#   - Day/night observations
#   - Calm-wind threshold: 1 m/s
#   - Rain-free and coastal quality control
#
# Only mutually valid grid-cell observations are compared.
# Monthly fractions are calculated from pooled counts,
# not averages of daily or pass-specific percentages.
# ============================================================

import os
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt

from scipy.stats import linregress
from matplotlib.dates import YearLocator, DateFormatter

# ============================================================
# SETTINGS
# ============================================================

BASE = (
    r"C:\Users\sagim\Weizmann Institute Dropbox"
    r"\Sagi Maor\0Wind\SavedData"
)

AMSR_FILE = os.path.join(
    BASE, "AMSR2_Regrid.nc"
)

ERA5_FILE = os.path.join(
    BASE, "ERA5_LST_AMSR2_Validation.nc"
)
OUT_DIR = os.path.join(
    BASE, "ERA5_AMSR2_Validation"
)

os.makedirs(OUT_DIR, exist_ok=True)

OUT_FILE = os.path.join(
    OUT_DIR, "Figure4_AMSR2_ERA5_Validation.png"
)
# ============================================================
# FIGURE STYLE
# ============================================================

plt.rcParams.update({
    "font.size": 13,
    "axes.titlesize": 15,
    "axes.labelsize": 13,
    "axes.labelweight": "bold",
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 12,
    "lines.linewidth": 2.0
})

# ============================================================
# LOAD DATA
# ============================================================

print("Opening AMSR2 and ERA5 datasets...")

ds_a = xr.open_dataset(AMSR_FILE)
ds_e = xr.open_dataset(ERA5_FILE)

# Check variables in each dataset
for var in ["calm_pixel", "valid_count"]:
    if var not in ds_a:
        raise KeyError(f"AMSR2 missing variable: {var}")

for var in ["calm_pixel", "valid_pixel"]:
    if var not in ds_e:
        raise KeyError(f"ERA5 missing variable: {var}")

# Create a common validity variable for AMSR2
ds_a["valid_pixel"] = (
    ds_a["valid_count"] > 0
)

print("AMSR2 validity derived from valid_count > 0")

# ============================================================
# STANDARDIZE COORDINATES
# ============================================================

for name, ds in [
    ("AMSR2", ds_a),
    ("ERA5", ds_e)
]:
    if "pass" not in ds.coords:
        raise ValueError(
            f"{name}: missing pass coordinate."
        )

    print(
        f"{name} passes:",
        ds["pass"].values
    )

# Sort latitude and longitude.
ds_a = ds_a.sortby("lat").sortby("lon")
ds_e = ds_e.sortby("lat").sortby("lon")

# Standardize pass order.
ds_a = ds_a.sel({"pass": ["day", "night"]})
ds_e = ds_e.sel({"pass": ["day", "night"]})

# ============================================================
# CHECK SPATIAL ALIGNMENT
# ============================================================

if not np.array_equal(
    ds_a["lat"].values,
    ds_e["lat"].values
):
    raise ValueError(
        "AMSR2 and ERA5 latitude grids differ."
    )

if not np.array_equal(
    ds_a["lon"].values,
    ds_e["lon"].values
):
    raise ValueError(
        "AMSR2 and ERA5 longitude grids differ."
    )

print(
    "Common grid:",
    len(ds_a.lat),
    "x",
    len(ds_a.lon)
)
# ============================================================
# GRID-CELL AREA WEIGHTS
# ============================================================

# For a regular latitude-longitude grid, cell area
# is proportional to cos(latitude).

lat = ds_a["lat"].values

# Latitude-dependent area weights
area_weights = np.cos(np.deg2rad(lat))[None, :, None]

# Broadcast to (pass, lat, lon)
area_weights = np.broadcast_to(
    area_weights,
    (
        len(ds_a["pass"]),
        len(ds_a["lat"]),
        len(ds_a["lon"])
    )
)

print(
    "Area weighting enabled: cos(latitude)"
)
# ============================================================
# ALIGN DATES
# ============================================================

common_dates = np.intersect1d(
    ds_a.time.values,
    ds_e.time.values
)

if len(common_dates) == 0:
    raise ValueError(
        "No common dates between AMSR2 and ERA5."
    )

ds_a = ds_a.sel(time=common_dates)
ds_e = ds_e.sel(time=common_dates)

print(
    "Common dates:",
    len(common_dates)
)

print(
    "Period:",
    pd.Timestamp(common_dates[0]).date(),
    "to",
    pd.Timestamp(common_dates[-1]).date()
)

# ============================================================
# MONTHLY STATISTICS
# ============================================================

print("Calculating monthly occurrence fractions...")

monthly_records = []

times = pd.to_datetime(common_dates)

month_groups = {}

for i, t in enumerate(times):

    key = (t.year, t.month)

    month_groups.setdefault(
        key, []
    ).append(i)

for (year, month), indices in sorted(
    month_groups.items()
):

    # Unweighted counts (for comparison)
    calm_a_count = 0
    calm_e_count = 0
    valid_count = 0
    
    # Area-weighted sums
    calm_a_area = 0.0
    calm_e_area = 0.0
    valid_area = 0.0

    for i in indices:

        a_valid = (
            ds_a["valid_pixel"]
            .isel(time=i)
            .values.astype(bool)
        )

        e_valid = (
            ds_e["valid_pixel"]
            .isel(time=i)
            .values.astype(bool)
        )

        a_calm = (
            ds_a["calm_pixel"]
            .isel(time=i)
            .values.astype(bool)
        )

        e_calm = (
            ds_e["calm_pixel"]
            .isel(time=i)
            .values.astype(bool)
        )

        common_valid = (
            a_valid & e_valid
        )

        valid_count += int(
            common_valid.sum()
        )

        calm_a_count += int(
            (a_calm & common_valid).sum()
        )

        calm_e_count += int(
            (e_calm & common_valid).sum()
        )
        # Area-weighted sums over mutually valid cells
        valid_area += area_weights[
            common_valid
        ].sum()
        
        calm_a_area += area_weights[
            a_calm & common_valid
        ].sum()
        
        calm_e_area += area_weights[
            e_calm & common_valid
        ].sum()

    if valid_count == 0:
        print(
            f"[SKIP] {year}-{month:02d}: "
            "no common valid observations"
        )
        continue

    monthly_records.append({
            "date": pd.Timestamp(
                year=year,
                month=month,
                day=15
            ),
            "year": year,
            "month": month,
    
            # Original unweighted counts
            "valid_count": valid_count,
            "amsr_calm_count": calm_a_count,
            "era5_calm_count": calm_e_count,
    
            # Original unweighted fractions
            "amsr_fraction_unweighted": (
                calm_a_count / valid_count
            ),
            "era5_fraction_unweighted": (
                calm_e_count / valid_count
            ),
    
            # New area-weighted fractions
            "amsr_fraction": (
                calm_a_area / valid_area
            ),
            "era5_fraction": (
                calm_e_area / valid_area
            )
        })

df = pd.DataFrame(monthly_records)
# ============================================================
# WEIGHTED VS UNWEIGHTED COMPARISON
# ============================================================

print("\n" + "=" * 65)
print("WEIGHTED VS UNWEIGHTED VALIDATION")
print("=" * 65)

for name in ["amsr", "era5"]:

    weighted = df[f"{name}_fraction"]
    unweighted = df[f"{name}_fraction_unweighted"]

    print(f"\n{name.upper()}")

    print(
        f"Unweighted mean: "
        f"{100 * unweighted.mean():.4f}%"
    )

    print(
        f"Weighted mean:   "
        f"{100 * weighted.mean():.4f}%"
    )

    print(
        f"Difference:      "
        f"{100 * (weighted.mean() - unweighted.mean()):+.4f} "
        "percentage points"
    )

print("\nCORRELATION")

r_unweighted = np.corrcoef(
    df["amsr_fraction_unweighted"],
    df["era5_fraction_unweighted"]
)[0, 1]

r_weighted = np.corrcoef(
    df["amsr_fraction"],
    df["era5_fraction"]
)[0, 1]

print(f"Unweighted R: {r_unweighted:.4f}")
print(f"Weighted R:   {r_weighted:.4f}")
if len(df) < 3:
    raise ValueError(
        "Insufficient monthly observations."
    )

# ============================================================
# NORMALIZE MONTHLY FRACTIONS
# ============================================================

amsr_mean = df["amsr_fraction"].mean()
era5_mean = df["era5_fraction"].mean()

if amsr_mean <= 0 or era5_mean <= 0:
    raise ValueError(
        "Cannot normalize zero mean occurrence."
    )

df["amsr_normalized"] = (
    df["amsr_fraction"] / amsr_mean
)

df["era5_normalized"] = (
    df["era5_fraction"] / era5_mean
)

# ============================================================
# DESEASONALIZED MONTHLY ANOMALIES
# ============================================================

# Calculate the climatological mean for each calendar month
# separately for AMSR2 and ERA5.

df["amsr_monthly_clim"] = (
    df.groupby("month")["amsr_fraction"]
    .transform("mean")
)

df["era5_monthly_clim"] = (
    df.groupby("month")["era5_fraction"]
    .transform("mean")
)

# Subtract each dataset's monthly climatology.
# Multiply by 100 to express anomalies in percentage points.

df["amsr_anomaly"] = (
    df["amsr_fraction"] - df["amsr_monthly_clim"]
) * 100

df["era5_anomaly"] = (
    df["era5_fraction"] - df["era5_monthly_clim"]
) * 100

# Regression of deseasonalized anomalies.

x_anom = df["amsr_anomaly"].to_numpy()
y_anom = df["era5_anomaly"].to_numpy()

anom_slope, anom_intercept, anom_r, anom_p, anom_stderr = (
    linregress(x_anom, y_anom)
)

print("\n===== DESEASONALIZED VALIDATION =====")
print(f"Months: {len(df)}")
print(f"Anomaly correlation R: {anom_r:.4f}")
print(f"Anomaly regression slope: {anom_slope:.4f}")
print(f"Anomaly intercept: {anom_intercept:.6f}")
print(f"Anomaly p-value: {anom_p:.3e}")
print(
    "AMSR2 anomaly standard deviation:",
    f"{np.std(x_anom, ddof=1):.4f} percentage points"
)
print(
    "ERA5 anomaly standard deviation:",
    f"{np.std(y_anom, ddof=1):.4f} percentage points"
)

# ============================================================
# REGRESSION STATISTICS
# ============================================================

x = df["amsr_fraction"].to_numpy()
y = df["era5_fraction"].to_numpy()

slope, intercept, r, p, stderr = linregress(
    x, y
)

print("\n===== FIGURE 4 VALIDATION =====")

print("Months:", len(df))
print(
    "Common valid observations:",
    f"{df['valid_count'].sum():,}"
)

print(
    "AMSR2 mean monthly occurrence:",
    f"{100 * amsr_mean:.4f}%"
)

print(
    "ERA5 mean monthly occurrence:",
    f"{100 * era5_mean:.4f}%"
)

print(f"Correlation R: {r:.4f}")
print(f"Regression slope: {slope:.4f}")
print(f"Regression intercept: {intercept:.6f}")
print(f"p-value: {p:.3e}")

# ============================================================
# FIGURE
# ============================================================

fig, (ax1, ax2) = plt.subplots(
    1, 2,
    figsize=(14, 5),
    dpi=300,
    gridspec_kw={
        "width_ratios": [1.8, 1.0]
    }
)

# ============================================================
# PANEL (a) - NORMALIZED TIME SERIES
# ============================================================

ax1.plot(
    df["date"],
    df["amsr_normalized"],
    label="AMSR2",
    linewidth=2.0
)

ax1.plot(
    df["date"],
    df["era5_normalized"],
    label="ERA5",
    linewidth=2.0
)

ax1.set_xlabel("Year")

ax1.set_ylabel(
    "Normalized occurrence"
)

ax1.xaxis.set_major_locator(
    YearLocator(2)
)

ax1.xaxis.set_major_formatter(
    DateFormatter("%Y")
)

ax1.grid(
    alpha=0.2,
    linewidth=0.6
)

ax1.legend(
    loc="upper right",
    frameon=False
)

ax1.text(
    0.0, 1.04, "(a)",
    transform=ax1.transAxes,
    fontsize=14,
    fontweight="bold"
)

# ============================================================
# PANEL (b) - DESEASONALIZED MONTHLY ANOMALIES
# ============================================================

ax2.scatter(
    x_anom,
    y_anom,
    s=35,
    alpha=0.75,
    color="tab:blue"
)

# Symmetric axes around zero.
axis_limit = 1.1 * max(
    np.max(np.abs(x_anom)),
    np.max(np.abs(y_anom))
)

# 1:1 reference line.
ax2.plot(
    [-axis_limit, axis_limit],
    [-axis_limit, axis_limit],
    "k--",
    linewidth=1.5,
    label="1:1"
)

# Regression line.
xfit = np.linspace(
    -axis_limit,
    axis_limit,
    200
)

ax2.plot(
    xfit,
    anom_intercept + anom_slope * xfit,
    color="tab:red",
    linewidth=2,
    label="Regression"
)

# Zero-reference lines.
ax2.axhline(
    0,
    color="gray",
    linewidth=0.8,
    alpha=0.5
)

ax2.axvline(
    0,
    color="gray",
    linewidth=0.8,
    alpha=0.5
)

ax2.set_xlim(
    -axis_limit,
    axis_limit
)

ax2.set_ylim(
    -axis_limit,
    axis_limit
)

ax2.set_aspect(
    "equal",
    adjustable="box"
)

ax2.set_xlabel(
    "AMSR2 anomaly (percentage points)"
)

ax2.set_ylabel(
    "ERA5 anomaly (percentage points)"
)

ax2.text(
    0.05,
    0.95,
    (
        f"R = {anom_r:.3f}\n"
        f"Slope = {anom_slope:.3f}\n"
    ),
    transform=ax2.transAxes,
    va="top",
    fontsize=11
)

ax2.grid(
    alpha=0.2,
    linewidth=0.6
)

ax2.legend(
    loc="lower right",
    frameon=False
)

ax2.text(
    0.0,
    1.04,
    "(b)",
    transform=ax2.transAxes,
    fontsize=14,
    fontweight="bold"
)

# # ============================================================
# # PANEL (b) - MONTHLY SCATTER
# # ============================================================

# # Convert fractions to percentages.
# x_pct = x * 100
# y_pct = y * 100

# ax2.scatter(
#     x_pct,
#     y_pct,
#     s=30,
#     alpha=0.75
# )

# axis_max = max(
#     x_pct.max(),
#     y_pct.max()
# ) * 1.05

# ax2.plot(
#     [0, axis_max],
#     [0, axis_max],
#     "k--",
#     linewidth=1.5,
#     label="1:1"
# )

# xfit = np.linspace(
#     0, axis_max, 100
# )

# ax2.plot(
#     xfit,
#     100 * intercept + slope * xfit,
#     linewidth=2,
#     label="Regression"
# )

# ax2.set_xlim(0, axis_max)
# ax2.set_ylim(0, axis_max)

# ax2.set_aspect(
#     "equal",
#     adjustable="box"
# )

# ax2.set_xlabel(
#     "AMSR2 monthly calm-wind occurrence (%)"
# )

# ax2.set_ylabel(
#     "ERA5 monthly calm-wind occurrence (%)"
# )

# ax2.text(
#     0.05, 0.95,
#     (
#         f"R = {r:.3f}\n"
#         f"Slope = {slope:.3f}\n"
#         f"p = {p:.2e}"
#     ),
#     transform=ax2.transAxes,
#     va="top",
#     fontsize=11
# )

# ax2.grid(
#     alpha=0.2,
#     linewidth=0.6
# )

# ax2.legend(
#     loc="lower right",
#     frameon=False
# )

# ax2.text(
#     0.0, 1.04, "(b)",
#     transform=ax2.transAxes,
#     fontsize=14,
#     fontweight="bold"
# )

# ============================================================
# SAVE
# ============================================================

fig.subplots_adjust(
    left=0.08,
    right=0.97,
    bottom=0.18,
    top=0.90,
    wspace=0.30
)

plt.savefig(
    OUT_FILE,
    dpi=300,
    facecolor="white"
)

plt.close(fig)

ds_a.close()
ds_e.close()

print("\n[SAVE]", OUT_FILE)
print("DONE")
