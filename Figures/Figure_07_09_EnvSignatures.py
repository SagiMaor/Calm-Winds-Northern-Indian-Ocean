import os
import sqlite3
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import groupby
from scipy.spatial import cKDTree
# ==========================================================
# PATHS
# ==========================================================

PATCH_DB = (
    r"C:\Users\sagim\Weizmann Institute Dropbox\Sagi Maor\0Wind\ClimChange\PatchDatabase_AllPixels.sqlite"
)

OUTPUT_DIR = (
    r"C:\Users\sagim\Weizmann Institute Dropbox\Sagi Maor\0Wind\ClimChange\RadialComparison"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================================
# SETTINGS
# ==========================================================

MIN_PATCH_PIXELS = 1
# ==========================================================
# PATCH-SIZE SENSITIVITY SETTINGS
# ==========================================================

SMALL_PATCH_MAX = 2
REFERENCE_PATCH_MIN = 3
PROXIMITY_PIXELS = 3.0

SIZE_GROUPS = [
    "1-2 pixels, within 3 grid cells",
    "1-2 pixels, beyond 3 grid cells",
    "3-15 pixels",
    "16+ pixels"
]

SIZE_COLORS = {
    "1-2 pixels, within 3 grid cells": "tab:blue",
    "1-2 pixels, beyond 3 grid cells": "tab:orange",
    "3-15 pixels": "tab:green",
    "16+ pixels": "tab:red"
}
SAVE_SIZE_FIGURE = True
COMPARISON_COLORS = {
    "first": "tab:blue",
    "second": "tab:orange",
}

RADIAL_DISTANCES = [
    0,
    50,
    100,
    150,
    200,
    250,
    300,
    350,
    400,
]


VARIABLES = [
    "wind",
    "sst",
    "sshf",
    "slhf",
    "omega925",
    
]

REGION_BOUNDS = {

    "Arabian": {
        "lon_min":50,
        "lon_max":78,
        "lat_min":5,
        "lat_max":25,
    },

    "Bengal":{
        "lon_min":78,
        "lon_max":100,
        "lat_min":5,
        "lat_max":25,
    },

    "Equatorial":{
        "lon_min":40,
        "lon_max":100,
        "lat_min":-10,
        "lat_max":5,
    },

}

REGION_COLORS = {

    "Arabian":"red",
    "Bengal":"blue",
    "Equatorial":"green",
    "ALL":"black",

}

YLABELS = {
    "wind": r"$\Delta U_{10}$ (m s$^{-1}$)",
    "sst": "ΔSST (°C)",
    "sshf": "ΔSSHF (W m$^{-2}$)",
    "slhf": "ΔSLHF (W m$^{-2}$)",
    "omega925": r"$\Delta \omega$ (Pa s$^{-1}$)",
    
}
RAW_YLABELS = {
    "wind": r"Mean Patch Wind Speed (m s$^{-1}$)",
    "sst": "Mean Patch SST (°C)",

    "sshf": "Mean Patch SSHF (W m$^{-2}$)",

    "slhf": "Mean Patch SLHF (W m$^{-2}$)",

    "omega925": r"Mean Patch $\omega$ (Pa s$^{-1}$)",
    
    

}

TITLES = {
    "wind": "Wind Speed",
    "sst":"Sea Surface Temperature",
    "sshf":"Sensible Heat Flux",
    "slhf":"Latent Heat Flux",
    "omega925": "Vertical Velocity (925 hPa)",

}

# ==========================================================
# EARLY / LATE PERIODS
# ==========================================================

TIME_PERIODS = {
    "1980–1994": {
        "start": 1980,
        "end": 1994,
        "color": COMPARISON_COLORS["first"],
    },
    "2011–2025": {
        "start": 2011,
        "end": 2025,
        "color": COMPARISON_COLORS["second"],
    },
}
# ==========================================================
# LOAD
# ==========================================================

conn = sqlite3.connect(PATCH_DB)
patch_df = pd.read_sql(
    "SELECT * FROM patches",
    conn
)

# New ERA5 database already stores patch pixel counts
conn.close()

if "n_pixels" not in patch_df.columns:
    raise ValueError(
        "The selected database does not contain n_pixels."
    )

patch_df["n_pixels"] = (
    patch_df["n_pixels"].astype(int)
)
print("\n===== PATCH SIZE INFORMATION =====")





patch_df["time"] = pd.to_datetime(
    patch_df["time"]
)
# ==========================================================
# NORTHERN INDIAN OCEAN STUDY DOMAIN
# ==========================================================

IO_LAT_MIN = -15.0
IO_LAT_MAX = 25.0
IO_LON_MIN = 40.0
IO_LON_MAX = 100.0

# Convert longitude to -180 to 180 if necessary
patch_df["lon"] = (
    (patch_df["lon"] + 180) % 360
) - 180

patch_df = patch_df.loc[
    patch_df["lat"].between(IO_LAT_MIN, IO_LAT_MAX)
    & patch_df["lon"].between(IO_LON_MIN, IO_LON_MAX)
].copy()

print(
    f"[DOMAIN] Northern Indian Ocean patches: "
    f"{len(patch_df):,}"
)
# ==========================================================
# LOCAL SOLAR TIME
# ==========================================================

# Convert longitude to an approximate solar-time offset.
# 15 degrees longitude = 1 hour.

solar_offset_hours = (
    patch_df["lon"] / 15.0
)

patch_df["local_time"] = (
    patch_df["time"]
    +
    pd.to_timedelta(
        solar_offset_hours,
        unit="h"
    )
)

patch_df["local_hour"] = (
    patch_df["local_time"].dt.hour
    +
    patch_df["local_time"].dt.minute / 60.0
)

# ==========================================================
# DAY / NIGHT CLASSIFICATION
#
# Day   = 06:00–18:00 local solar time
# Night = 18:00–06:00 local solar time
# ==========================================================

patch_df["day_night"] = np.where(
    (patch_df["local_hour"] >= 6.0)
    &
    (patch_df["local_hour"] < 18.0),
    "Day",
    "Night"
)

# Local calendar date
patch_df["local_date"] = (
    patch_df["local_time"]
    .dt.floor("D")
)

# ==========================================================
# CHECK
# ==========================================================

print("\n==============================")
print("DAY / NIGHT INFORMATION")
print("==============================")

print(
    patch_df["day_night"]
    .value_counts()
)

print("\nMean local hour:")

print(
    patch_df
    .groupby("day_night")["local_hour"]
    .mean()
)
# ==========================================================
# FILTER REGION
# ==========================================================

def filter_region(df, region):

    if region == "ALL":
        return df.copy()

    r = REGION_BOUNDS[region]

    return df[
        (df.lon >= r["lon_min"]) &
        (df.lon <= r["lon_max"]) &
        (df.lat >= r["lat_min"]) &
        (df.lat <= r["lat_max"])
    ].copy()

# ==========================================================
# DAILY AREA-WEIGHTED RAW PATCH MEAN
# ==========================================================

def daily_raw_patch_mean(df, var, date_column="date"):

    if df.empty:
        return np.nan

    subset = df.copy()

    if date_column == "date":
        subset["date"] = subset["time"].dt.floor("D")

    values = pd.to_numeric(
        subset[f"{var}_patch"],
        errors="coerce"
    )

    areas = pd.to_numeric(
        subset["area"],
        errors="coerce"
    )

    good = (
        np.isfinite(values)
        & np.isfinite(areas)
        & (areas > 0)
    )

    subset = subset.loc[good].copy()

    if subset.empty:
        return np.nan

    subset["_weighted"] = (
        values.loc[good] * areas.loc[good]
    )

    daily = subset.groupby(date_column).agg(
        weighted_sum=("_weighted", "sum"),
        area_sum=("area", "sum")
    )

    daily_means = (
        daily["weighted_sum"] / daily["area_sum"]
    )

    return daily_means.mean()

# ==========================================================
# BUILD DAILY
# ==========================================================

def build_daily_dataframe(df):

    df = df.copy()

    df["date"] = df["time"].dt.floor("D")

    groups = df.groupby("date")

    daily = pd.DataFrame({
        "date":list(groups.groups.keys())
    })

    for var in VARIABLES:

        for dist in RADIAL_DISTANCES:

            values_daily = []

            for _, group in groups:

                values = group[f"{var}_{dist}"].to_numpy(float)
                areas = group["area"].to_numpy(float)

                good = (
                    np.isfinite(values)
                    & np.isfinite(areas)
                    & (areas > 0)
                )

                values = values[good]
                areas = areas[good]

                if len(values)==0:

                    values_daily.append(np.nan)

                else:

                    values_daily.append(
                        np.sum(values*areas) /
                        np.sum(areas)
                    )

            daily[f"{var}_{dist}_aw"] = values_daily

    return daily

# ==========================================================
# BUILD DAILY FOR A TIME PERIOD
# ==========================================================

def build_daily_period_dataframe(
        df,
        start_year,
        end_year):

    subset = df[
        (df["time"].dt.year >= start_year)
        &
        (df["time"].dt.year <= end_year)
    ].copy()

    return build_daily_dataframe(subset)

# ==========================================================
# BUILD DAILY DAY / NIGHT
# ==========================================================

def build_daily_daynight_dataframe(
        df,
        period):

    # ------------------------------------------------------
    # Select Day or Night patches
    # ------------------------------------------------------

    subset = df[
        df["day_night"] == period
    ].copy()

    # ------------------------------------------------------
    # Group using LOCAL date
    # ------------------------------------------------------

    groups = subset.groupby(
        "local_date"
    )

    daily = pd.DataFrame({
        "date": list(
            groups.groups.keys()
        )
    })

    # ------------------------------------------------------
    # Daily area-weighted anomalies
    # ------------------------------------------------------

    for var in VARIABLES:

        for dist in RADIAL_DISTANCES:

            values_daily = []

            for _, group in groups:

                values = group[
                    f"{var}_{dist}"
                ].to_numpy(float)

                areas = group[
                    "area"
                ].to_numpy(float)

                good = (
                    np.isfinite(values)
                    &
                    np.isfinite(areas)
                    &
                    (areas > 0)
                )

                values = values[good]
                areas = areas[good]

                if len(values) == 0:

                    values_daily.append(
                        np.nan
                    )

                else:

                    value_aw = (
                        np.sum(
                            values * areas
                        )
                        /
                        np.sum(
                            areas
                        )
                    )

                    values_daily.append(
                        value_aw
                    )

            daily[
                f"{var}_{dist}_aw"
            ] = values_daily

    return daily

# ==========================================================
# BUILD DAILY FOR EACH BASIN
# ==========================================================

region_daily = {}

for region in ["ALL","Arabian","Bengal","Equatorial"]:

    region_daily[region] = build_daily_dataframe(

        filter_region(
            patch_df,
            region,
        )

    )

# ==========================================================
# BUILD DAY / NIGHT DATASETS
# ==========================================================

region_daily_daynight = {}

for region in [
        "ALL",
        "Arabian",
        "Bengal",
        "Equatorial"]:

    region_df = filter_region(
        patch_df,
        region
    )

    region_daily_daynight[
        region
    ] = {}

    region_daily_daynight[
        region
    ]["Day"] = (
        build_daily_daynight_dataframe(
            region_df,
            "Day"
        )
    )

    region_daily_daynight[
        region
    ]["Night"] = (
        build_daily_daynight_dataframe(
            region_df,
            "Night"
        )
    )


print("\n==============================")
print("DAILY DAY / NIGHT COUNTS")
print("==============================")

print(
    "Day:",
    len(
        region_daily_daynight[
            "ALL"
        ]["Day"]
    )
)

print(
    "Night:",
    len(
        region_daily_daynight[
            "ALL"
        ]["Night"]
    )
)

# ==========================================================
# BUILD EARLY / LATE DATASETS
# ==========================================================

region_daily_period = {}

for region in [
        "ALL",
        "Arabian",
        "Bengal",
        "Equatorial"]:

    region_df = filter_region(
        patch_df,
        region
    )

    region_daily_period[region] = {}

    for period in TIME_PERIODS:

        info = TIME_PERIODS[period]

        region_daily_period[region][period] = (

            build_daily_period_dataframe(

                region_df,

                info["start"],

                info["end"]

            )

        )
        

def classify_proximity(conn, df):

    small = df.loc[
        df["n_pixels"] <= SMALL_PATCH_MAX,
        ["patch_id", "time"]
    ].copy()

    small_ids = set(small["patch_id"].tolist())

    # Include all reference patches from the original
    # database at the same times, even if their centroid
    # falls outside the final plotting domain.
    relevant_times = set(
        pd.to_datetime(small["time"]).astype("int64")
    )

    classification = {}

    print(
        f"Classifying {len(small_ids):,} small patches..."
    )

    query = """
        SELECT
            p.time,
            p.patch_id,
            p.n_pixels,
            px.row,
            px.col
        FROM patches AS p
        JOIN patch_pixels AS px
            ON p.patch_id = px.patch_id
        ORDER BY p.time, p.patch_id
    """
    
    cursor = conn.execute(query)

    def classify_one_time(records):

        reference_coords = []
        small_coords = {}

        for patch_id, size, coords in records:

            if size >= REFERENCE_PATCH_MIN:
                reference_coords.extend(coords)

            elif patch_id in small_ids:
                small_coords[patch_id] = np.asarray(
                    coords, dtype=float
                )

        if not small_coords:
            return

        if reference_coords:

            tree = cKDTree(
                np.asarray(reference_coords, dtype=float)
            )

            for patch_id, coords in small_coords.items():

                distances, _ = tree.query(
                    coords, k=1
                )

                nearest = float(
                    np.min(distances)
                )

                classification[patch_id] = (
                    "NEAR"
                    if nearest <= PROXIMITY_PIXELS
                    else "FAR"
                )

        else:

            for patch_id in small_coords:
                classification[patch_id] = "FAR"

    # Group records by their original timestamp.
    for timestamp, time_rows in groupby(
        cursor,
        key=lambda row: row[0]
    ):

        if pd.Timestamp(timestamp).value not in relevant_times:
            continue

        patch_records = []

        for patch_id, rows in groupby(
            time_rows,
            key=lambda row: row[1]
        ):

            rows = list(rows)

            size = int(rows[0][2])

            coords = [
                (int(r[3]), int(r[4]))
                for r in rows
            ]

            patch_records.append(
                (int(patch_id), size, coords)
            )

        classify_one_time(patch_records)

    missing = small_ids - set(classification)

    if missing:
        raise ValueError(
            f"Missing footprints/classification for "
            f"{len(missing):,} small patches. "
            "Check patch_pixels completeness."
        )

    print("Proximity classification complete.")

    return classification


# ==========================================================
# ASSIGN GROUPS
# ==========================================================

def assign_groups(df, proximity):

    df = df.copy()

    df["group"] = "EXCLUDED"

    small = df["n_pixels"].between(1, 2)

    df.loc[small, "group"] = (
        df.loc[small, "patch_id"]
        .map(proximity)
        .map({
            "NEAR": "1-2 pixels, within 3 grid cells",
            "FAR": "1-2 pixels, beyond 3 grid cells"
        })
    )

    df.loc[
        df["n_pixels"].between(3, 15),
        "group"
    ] = "3-15 pixels"

    df.loc[
        df["n_pixels"] >= 16,
        "group"
    ] = "16+ pixels"

    print("\n" + "=" * 65)
    print("PATCH SIZE GROUPS")
    print("=" * 65)

    for group in SIZE_GROUPS:

        sub = df[df["group"] == group]

        print(
            f"{group:<20}: {len(sub):>10,} patches"
        )

    excluded = (df["group"] == "EXCLUDED").sum()

    print(f"Unclassified patches: {excluded:,}")
    
    if excluded:
        raise ValueError(
            "Some patches were not assigned to a size group."
        )

    return df


# ==========================================================
# DAILY AREA-WEIGHTED RADIAL VALUES
# ==========================================================

def daily_radial(df):

    if df.empty:
        return pd.DataFrame()

    df = df.copy()

    df["date"] = df["time"].dt.floor("D")

    radial_columns = [
        f"{var}_{dist}"
        for var in VARIABLES
        for dist in RADIAL_DISTANCES
    ]

    # Preserve the original method:
    # for each date and distance, calculate
    # an area-weighted mean across patches.

    results = []

    for date, group in df.groupby("date"):

        record = {"date": date}

        area = group["area"].to_numpy(float)

        for col in radial_columns:

            values = group[col].to_numpy(float)

            good = (
                np.isfinite(values)
                & np.isfinite(area)
                & (area > 0)
            )

            if np.any(good):

                record[col] = np.sum(
                    values[good] * area[good]
                ) / np.sum(area[good])

            else:
                record[col] = np.nan

        results.append(record)

    return pd.DataFrame(results)


# ==========================================================
# CALCULATE PROFILES
# ==========================================================

def calculate_profiles(df):

    profiles = {}

    for group_name in SIZE_GROUPS:

        subset = df[
            df["group"] == group_name
        ]

        daily = daily_radial(subset)

        profiles[group_name] = {}

        for var in VARIABLES:

            means = []
            p25 = []
            p75 = []

            for dist in RADIAL_DISTANCES:

                col = f"{var}_{dist}"

                values = (
                    daily[col].to_numpy(float)
                    if not daily.empty
                    else np.array([])
                )

                values = values[np.isfinite(values)]

                if values.size:

                    means.append(np.mean(values))
                    p25.append(np.percentile(values, 25))
                    p75.append(np.percentile(values, 75))

                else:

                    means.append(np.nan)
                    p25.append(np.nan)
                    p75.append(np.nan)

            profiles[group_name][var] = {
                "mean": np.asarray(means),
                "p25": np.asarray(p25),
                "p75": np.asarray(p75)
            }

    return profiles


# ==========================================================
# PLOT
# ==========================================================

def plot_profiles(profiles, counts):

    fig, axes = plt.subplots(
        2, 3,
        figsize=(16, 8),
        sharex=True
    )
    
    fig.subplots_adjust(
        left=0.07,
        right=0.97,
        top=0.93,
        bottom=0.18,
        hspace=0.35,
        wspace=0.25
    )

    axes = axes.ravel()

    for i, (ax, var) in enumerate(
        zip(axes, VARIABLES)
    ):

        for group_name in SIZE_GROUPS:

            profile = profiles[group_name][var]

            color = SIZE_COLORS[group_name]

            ax.plot(
                RADIAL_DISTANCES,
                profile["mean"],
                "-o",
                linewidth=2,
                markersize=4,
                color=color,
                label=(
                    f"{group_name} "
                    f"(N={counts[group_name]:,})"
                )
            )

            ax.fill_between(
                RADIAL_DISTANCES,
                profile["p25"],
                profile["p75"],
                color=color,
                alpha=0.10
            )

        ax.axhline(
            0,
            color="0.5",
            linestyle="--",
            linewidth=0.8
        )

        ax.set_title(
            TITLES[var],
            fontsize=13,
            fontweight="bold"
        )


        ax.set_ylabel(
            YLABELS[var],
            fontsize=12,
            fontweight="bold"
        )
        
        ax.tick_params(labelsize=11)
        
        for tick in ax.get_xticklabels():
            tick.set_fontweight("bold")
        
        for tick in ax.get_yticklabels():
            tick.set_fontweight("bold")

        ax.set_xticks(RADIAL_DISTANCES)

        ax.grid(alpha=0.2)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.text(
            -0.08,
            1.04,
            f"({chr(97+i)})",
            transform=ax.transAxes,
            fontsize=12,
            fontweight="bold"
        )

    # Hide unused sixth panel
    for ax in axes[len(VARIABLES):]:
        ax.set_visible(False)
    fig.supxlabel(
        "Distance from patch edge (km)",
        fontsize=12,
        y=0.115,
        fontweight="bold"
    )

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=2,
        frameon=False,
        fontsize=10
    )

    if SAVE_SIZE_FIGURE:

        os.makedirs(
            OUTPUT_DIR,
            exist_ok=True
        )

        outfile = os.path.join(
            OUTPUT_DIR,
            "Radial_Anomalies_By_Patch_Size.png"
        )

        fig.savefig(
            outfile,
            dpi=300,
            bbox_inches="tight"
        )

        print("Saved:", outfile)

    plt.show()
# ==========================================================
# PLOT
# ==========================================================

fig, axes = plt.subplots(
    2,
    3,
    figsize=(16, 8),
    sharex=True,
)

axes = axes.ravel()

panel_labels = [
    "(a)",
    "(b)",
    "(c)",
    "(d)",
    "(e)"
]

for ax, var, panel_label in zip(
        axes,
        VARIABLES,
        panel_labels
):
    
    daily = region_daily["ALL"]

    mean = []
    p25 = []
    p75 = []

    for dist in RADIAL_DISTANCES:

            vals = daily[f"{var}_{dist}_aw"].to_numpy(float)

            vals = vals[np.isfinite(vals)]

            if len(vals) == 0:

                mean.append(np.nan)
                p25.append(np.nan)
                p75.append(np.nan)
            
            else:
            
                mean.append(np.mean(vals))
            
                p25.append(
                    np.percentile(vals, 25)
                )
            
                p75.append(
                    np.percentile(vals, 75)
                )

    line, = ax.plot(

            RADIAL_DISTANCES,
            mean,

            marker="o",
            linewidth=2,
            color="black",

        )

    ax.fill_between(

        RADIAL_DISTANCES,
    
        p25,
    
        p75,
    
        color="0.4",
        alpha=0.25,
    
    )
    

    ax.grid(True, alpha=0.2, linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_title(

    TITLES[var],

        fontsize=14,
    
        fontweight="bold",
    
        pad=8,
    
    )
    ax.text(
        0.0,
        1.04,
        panel_label,
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        ha="left",
        va="bottom"
    )

    ax.set_ylabel(

        YLABELS[var],
    
        fontsize=12,
    
        fontweight="bold",
    
    )

    ax.set_xticks(RADIAL_DISTANCES)
    ax.tick_params(
        labelsize=11
    )
    
    for t in ax.get_xticklabels():
        t.set_fontweight("bold")
    
    for t in ax.get_yticklabels():
        t.set_fontweight("bold")
    
    # ======================================================
    # RAW PATCH VALUE — SECONDARY Y AXIS
    # ======================================================
    
    raw_mean = daily_raw_patch_mean(
        patch_df,
        var
    )
    
    if var == "sst":
        raw_mean -= 273.15
    # ------------------------------------------------------
    # Secondary axis
    # ------------------------------------------------------
    
    ax2 = ax.twinx()
    
    ax2.axhline(
        raw_mean,
        linestyle=":",
        linewidth=2,
        color="0.45",
    )
    
    if var == "sst":
        pad = 0.75
    
    elif var == "sshf":
        pad = 15.0
    
    elif var == "slhf":
        pad = 15.0
    
    elif var == "omega925":
        pad = 0.02
    elif var == "wind":
        pad = 1.0
    
    ax2.set_ylim(
        raw_mean - pad,
        raw_mean + pad
    )
    ax2.yaxis.set_major_locator(
        MaxNLocator(nbins=4)
    )
    
    ax2.set_ylabel(
        RAW_YLABELS[var],
        fontsize=11,
        fontweight="bold",
        color="0.4"
    )
    
    ax2.tick_params(
        axis="y",
        labelsize=10,
        colors="0.4"
    )
    
    for t in ax2.get_yticklabels():
        t.set_fontweight("bold")
    
    ax2.spines["top"].set_visible(False)

    print(
        f"[RAW] {var} | "
        f"Mean = {raw_mean:.3f}"
    )
axes[5].set_visible(False)

fig.supxlabel(
        "Distance from Patch Edge (km)",
        fontsize=13,
        fontweight="bold",
        y=0.05
    )


fig.suptitle(
    "",
    fontsize=18,
    fontweight="bold",
    y=0.95

)

plt.tight_layout(
    rect=[0.03,0.03,1,0.95]
)

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "AllBasins_RadialComparison.png",
    ),
    dpi=300,
    bbox_inches="tight",
)

plt.show()

# ==========================================================
# DAY / NIGHT RADIAL COMPARISON
# ==========================================================

fig, axes = plt.subplots(
    2,
    3,
    figsize=(16, 8),
    sharex=True,
)

axes = axes.ravel()

# ==========================================================
# LINE SETTINGS
# ==========================================================

PERIOD_SETTINGS = {

    "Day": {
        "linestyle": "-",
        "marker": "o",
        "color": COMPARISON_COLORS["first"],
    },

    "Night": {
        "linestyle": "--",
        "marker": "s",
        "color": COMPARISON_COLORS["second"],
    },
}
# ==========================================================
# VARIABLES
# ==========================================================

panel_labels = [
    "(a)",
    "(b)",
    "(c)",
    "(d)",
    "(e)"
]

for ax, var, panel_label in zip(
        axes,
        VARIABLES,
        panel_labels
):
    # ======================================================
    # SECONDARY AXIS FOR RAW PATCH VALUES
    # ======================================================
    
    ax2 = ax.twinx()
    
    raw_means = {}
    
    # ======================================================
    # DAY + NIGHT
    # ======================================================

    for period in [
            "Day",
            "Night"]:

        daily = (
            region_daily_daynight[
                "ALL"
            ][period]
        )

        mean = []
        p25 = []
        p75 = []
        
        # ==================================================
        # RAW PATCH VALUE FOR THIS PERIOD
        # ==================================================
        
        raw_subset = patch_df[
            patch_df["day_night"] == period
        ]
        
        raw_mean = daily_raw_patch_mean(
            raw_subset,
            var,
            date_column="local_date"
        )
        
        if var == "sst":
            raw_mean -= 273.15
        
        raw_means[
            period
        ] = raw_mean
        
        # ==================================================
        # RADIAL DISTANCES
        # ==================================================

        for dist in RADIAL_DISTANCES:

            vals = daily[
                f"{var}_{dist}_aw"
            ].to_numpy(float)

            vals = vals[
                np.isfinite(vals)
            ]

            if len(vals) == 0:

                mean.append(
                    np.nan
                )

                p25.append(
                    np.nan
                )

                p75.append(
                    np.nan
                )

            else:

                mean.append(
                    np.mean(vals)
                )

                p25.append(
                    np.percentile(
                        vals,
                        25
                    )
                )

                p75.append(
                    np.percentile(
                        vals,
                        75
                    )
                )

        # ==================================================
        # MEAN LINE
        # ==================================================

        line, = ax.plot(

            RADIAL_DISTANCES,

            mean,

            marker=(
                PERIOD_SETTINGS[
                    period
                ]["marker"]
            ),

            linestyle=(
                PERIOD_SETTINGS[
                    period
                ]["linestyle"]
            ),

            linewidth=2,

            label=period,
            color=PERIOD_SETTINGS[period]["color"],
        )

        # ==================================================
        # IQR
        #
        # Use same color as corresponding mean line.
        # ==================================================

        ax.fill_between(

            RADIAL_DISTANCES,

            p25,

            p75,

            alpha=0.12,

            color=line.get_color(),
        )
        
        # ==================================================
        # RAW MEAN — SECONDARY AXIS
        # ==================================================
        

        ax2.axhline(
            raw_mean,
            linestyle=":",
            linewidth=1.8,
            color=line.get_color(),
            alpha=0.85
        )
        
        

    # ======================================================
    # FORMATTING
    # ======================================================

    ax.grid(
        True,
        alpha=0.2,
        linewidth=0.6,
    )

    ax.spines[
        "top"
    ].set_visible(
        False
    )

    ax.spines[
        "right"
    ].set_visible(
        False
    )

    ax.set_title(

        TITLES[var],

        fontsize=14,

        fontweight="bold",

        pad=8,
    )
    
    ax.text(
        0.0,
        1.04,
        panel_label,
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        ha="left",
        va="bottom"
    )

    ax.set_ylabel(

        YLABELS[var],

        fontsize=12,

        fontweight="bold",
    )

    ax.set_xticks(
        RADIAL_DISTANCES
    )

    ax.tick_params(
        labelsize=11
    )

    for t in ax.get_xticklabels():

        t.set_fontweight(
            "bold"
        )

    for t in ax.get_yticklabels():

        t.set_fontweight(
            "bold"
        )
    
    
    # ======================================================
    # SECONDARY AXIS RANGE
    # ======================================================
    
    raw_day = raw_means["Day"]
    raw_night = raw_means["Night"]
    
    raw_min = min(
        raw_day,
        raw_night
    )
    
    raw_max = max(
        raw_day,
        raw_night
    )
    
    raw_range = (
        raw_max - raw_min
    )
    
    # Avoid tiny / zero axis ranges
    if var == "sst":
    
        pad = max(
            0.25,
            raw_range * 2
        )
    
    elif var in [
            "sshf",
            "slhf"]:
    
        pad = max(
            5.0,
            raw_range
        )
    
    elif var == "omega925":
    
        pad = max(
            0.005,
            raw_range
        )
    elif var == "wind":
        pad = max(0.5, raw_range)
    
    ax2.set_ylim(
        raw_min - pad,
        raw_max + pad
    )
    
    ax2.set_ylabel(
        RAW_YLABELS[var],
        fontsize=11,
        fontweight="bold"
    )
    
    ax2.tick_params(
        axis="y",
        labelsize=10
    )
    
    for t in ax2.get_yticklabels():
        t.set_fontweight("bold")
    
    ax2.spines["top"].set_visible(
        False
    )
axes[5].set_visible(False)


# ==========================================================
# SHARED X LABEL
# ==========================================================

fig.supxlabel(

    "Distance from Patch Edge (km)",

    fontsize=13,

    fontweight="bold",

    y=0.05
)

# ==========================================================
# LEGEND
# ==========================================================

handles, labels = (
    axes[0]
    .get_legend_handles_labels()
)

fig.legend(

    handles,

    labels,

    loc="upper center",

    ncol=2,

    frameon=False,

    fontsize=12,

    bbox_to_anchor=(
        0.5,
        0.945
    ),
)

# ==========================================================
# TITLE
# ==========================================================

fig.suptitle(

    "",

    fontsize=18,

    fontweight="bold",

    y=0.995
)

# ==========================================================
# LAYOUT
# ==========================================================

plt.tight_layout(
    rect=[
        0.03,
        0.03,
        1,
        0.90
    ]
)

# ==========================================================
# SAVE
# ==========================================================

outfile = os.path.join(
    OUTPUT_DIR,
    "AllBasins_RadialComparison_DayNight.png",
)

plt.savefig(
    outfile,
    dpi=300,
    bbox_inches="tight",
)

print(
    f"[SAVE] {outfile}"
)

plt.show()


# ==========================================================
# 15 year RADIAL COMPARISON
# ==========================================================

fig, axes = plt.subplots(
    2,
    3,
    figsize=(16, 8),
    sharex=True,
)

axes = axes.ravel()


# ==========================================================
# VARIABLES
# ==========================================================

panel_labels = [
    "(a)",
    "(b)",
    "(c)",
    "(d)",
    "(e)"
]

for ax, var, panel_label in zip(
        axes,
        VARIABLES,
        panel_labels
):

    # ======================================================
    # SECONDARY AXIS FOR RAW PATCH VALUES
    # ======================================================
    
    ax2 = ax.twinx()
    
    raw_means = {}
    
    # ======================================================
    # DAY + NIGHT
    # ======================================================

    for period in TIME_PERIODS:

        daily = (
            region_daily_period[
                "ALL"
            ][period]
        )

        mean = []
        p25 = []
        p75 = []
        
        # ==================================================
        # RAW PATCH VALUE FOR THIS PERIOD
        # ==================================================

        info = TIME_PERIODS[period]

        raw_subset = patch_df[
            (patch_df["time"].dt.year >= info["start"])
            &
            (patch_df["time"].dt.year <= info["end"])
        ]
        
        raw_mean = daily_raw_patch_mean(
            raw_subset,
            var
        )
        
        if var == "sst":
            raw_mean -= 273.15
        
        raw_means[
            period
        ] = raw_mean
        
        # ==================================================
        # RADIAL DISTANCES
        # ==================================================

        for dist in RADIAL_DISTANCES:

            vals = daily[
                f"{var}_{dist}_aw"
            ].to_numpy(float)

            vals = vals[
                np.isfinite(vals)
            ]

            if len(vals) == 0:

                mean.append(
                    np.nan
                )

                p25.append(
                    np.nan
                )

                p75.append(
                    np.nan
                )

            else:

                mean.append(
                    np.mean(vals)
                )

                p25.append(
                    np.percentile(
                        vals,
                        25
                    )
                )

                p75.append(
                    np.percentile(
                        vals,
                        75
                    )
                )

        # ==================================================
        # MEAN LINE
        # ==================================================

        line, = ax.plot(

            RADIAL_DISTANCES,

            mean,
            
            marker="o",

            linestyle="-",
            
            color=TIME_PERIODS[period]["color"],

            linewidth=2,
            label=(
                f"{period} "
                f"(N={len(raw_subset):,})"
            )
        )

        # ==================================================
        # IQR
        #
        # Use same color as corresponding mean line.
        # ==================================================

        ax.fill_between(

            RADIAL_DISTANCES,

            p25,

            p75,

            alpha=0.12,

            color=line.get_color(),
        )
        
        # ==================================================
        # RAW MEAN — SECONDARY AXIS
        # ==================================================

        ax2.axhline(
            raw_mean,
            linestyle=":",
            linewidth=1.8,
            color=line.get_color(),
            alpha=0.8,
        )

    # ======================================================
    # FORMATTING
    # ======================================================

    ax.grid(
        True,
        alpha=0.2,
        linewidth=0.6,
    )

    ax.spines[
        "top"
    ].set_visible(
        False
    )

    ax.spines[
        "right"
    ].set_visible(
        False
    )

    ax.set_title(

        TITLES[var],

        fontsize=14,

        fontweight="bold",

        pad=8,
    )
    ax.text(
        0.0,
        1.04,
        panel_label,
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        ha="left",
        va="bottom"
    )

    ax.set_ylabel(

        YLABELS[var],

        fontsize=12,

        fontweight="bold",
    )

    ax.set_xticks(
        RADIAL_DISTANCES
    )

    ax.tick_params(
        labelsize=11
    )

    for t in ax.get_xticklabels():

        t.set_fontweight(
            "bold"
        )

    for t in ax.get_yticklabels():

        t.set_fontweight(
            "bold"
        )
    
    
    # ======================================================
    # SECONDARY AXIS RANGE
    # ======================================================

    raw_early = raw_means["1980–1994"]
    raw_late = raw_means["2011–2025"]
    
    raw_min = min(raw_early, raw_late)
    raw_max = max(raw_early, raw_late)
    
    raw_range = (
        raw_max - raw_min
    )
    
    # Avoid tiny / zero axis ranges
    if var == "sst":
    
        pad = max(
            0.25,
            raw_range * 2
        )
    
    elif var in [
            "sshf",
            "slhf"]:
    
        pad = max(
            5.0,
            raw_range
        )
    
    elif var == "omega925":
    
        pad = max(
            0.005,
            raw_range
        )
    elif var == "wind":
        pad = max(0.5, raw_range)
    
    ax2.set_ylim(
        raw_min - pad,
        raw_max + pad
    )
    
    ax2.set_ylabel(
        RAW_YLABELS[var],
        fontsize=11,
        fontweight="bold"
    )
    
    ax2.tick_params(
        axis="y",
        labelsize=10
    )
    
    for t in ax2.get_yticklabels():
        t.set_fontweight("bold")
    
    ax2.spines["top"].set_visible(
        False
    )
axes[5].set_visible(False)

# ==========================================================
# SHARED X LABEL
# ==========================================================

fig.supxlabel(

    "Distance from Patch Edge (km)",

    fontsize=13,

    fontweight="bold",

    y=0.05
)

# ==========================================================
# LEGEND
# ==========================================================

handles, labels = (
    axes[0]
    .get_legend_handles_labels()
)

fig.legend(

    handles,

    labels,

    loc="upper center",

    ncol=2,

    frameon=False,

    fontsize=12,

    bbox_to_anchor=(
        0.5,
        0.945
    ),
)

# ==========================================================
# TITLE
# ==========================================================

fig.suptitle(

    "",

    fontsize=18,

    fontweight="bold",

    y=0.995
)

# ==========================================================
# LAYOUT
# ==========================================================

plt.tight_layout(
    rect=[
        0.03,
        0.03,
        1,
        0.90
    ]
)

# ==========================================================
# SAVE
# ==========================================================

outfile = os.path.join(
    OUTPUT_DIR,
    "AllBasins_RadialComparison_FirstVsLast15Years.png",
)

plt.savefig(
    outfile,
    dpi=300,
    bbox_inches="tight",
)

print(
    f"[SAVE] {outfile}"
)

plt.show()

# ==========================================================
# FOURTH FIGURE: RADIAL SIGNATURES BY PATCH SIZE
# ==========================================================

print("\n" + "=" * 65)
print("PATCH-SIZE RADIAL COMPARISON")
print("=" * 65)

# Use the patch_df already loaded and filtered above.

with sqlite3.connect(PATCH_DB) as conn:
    proximity = classify_proximity(conn, patch_df)

size_df = assign_groups(
    patch_df,
    proximity
)

size_counts = {
    group: int((size_df["group"] == group).sum())
    for group in SIZE_GROUPS
}

print("\nCalculating patch-size radial profiles...")

size_profiles = calculate_profiles(size_df)

plot_profiles(
    size_profiles,
    size_counts
)

print("\nAll four radial figures completed.")