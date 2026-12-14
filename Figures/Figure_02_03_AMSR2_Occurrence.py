# -*- coding: utf-8 -*-
"""
Created on Mon Oct 19 08:56:36 2026

@author: sagim
"""

# -*- coding: utf-8 -*-
"""Original figure layouts, updated for AMSR2 calm-patch pass counts.

Figure 1: global count map.
Figure 2: 12-month Indian Ocean count maps (3 x 4).
Figure 3: original lifetime histogram and persistent-core area ECDF.
          Figure 3 requires the stationary-events CSV: these properties
          cannot be inferred from the occurrence-count NetCDF.
"""

import os
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LogNorm, PowerNorm
from matplotlib.patches import Rectangle
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import glob
import re
from collections import Counter
from scipy.spatial import cKDTree

# =====================================================
# USER SETTINGS
# =====================================================

DATA_DIR = (
    r"C:\Users\sagim\Weizmann Institute Dropbox"
    r"\Sagi Maor\0Wind\SavedData\PatchLifetime\1_1pix_all"
)

NC_FILE = os.path.join(
    DATA_DIR, "CalmPatchOccurrence_GLOBALfull.nc"
)

STATIONARY_CSV = os.path.join(
    DATA_DIR, "StationaryEvents_GLOBAL.csv"
)

PATCH_AREA_CSV = os.path.join(
    DATA_DIR, "AllPatchAreas_GLOBAL.csv"
)

PATCH_FOOTPRINT_FILE = os.path.join(
    DATA_DIR, "PatchFootprints_GLOBAL.bin"
)
# =====================================================
# MASTER PATCH / EVENT FILTERS
# =====================================================

MIN_PATCH_PIXELS = 1
MIN_LIFETIME_PASSES = 1
MIN_OVERLAP_PIXELS = 3

# Elapsed lifetime: 1 pass = 0 h, 2 = 12 h, 3 = 24 h
MIN_LIFETIME_HOURS = (MIN_LIFETIME_PASSES - 1) * 12
# =====================================================
# AMSR2 INPUTS FOR OCEAN COVERAGE
# =====================================================

AMSR2_ROOT = (
    r"C:\Users\sagim\Weizmann Institute Dropbox"
    r"\Sagi Maor\AMSR2"
)

GRID_FILE = (
    r"C:\Users\sagim\Weizmann Institute Dropbox"
    r"\Sagi Maor\AMSR2\2016"
    r"\RSS_AMSR2_ocean_L3_daily_2016-01-02_v08.2.nc"
)
PLOT_DIR = (
    r"C:\Users\sagim\Weizmann Institute Dropbox"
    r"\Sagi Maor\0Wind\SavedData\LifeTime_Plot_Test"
)

PASS_ORDER = {"Night": 0, "Day": 1}

if MIN_PATCH_PIXELS < 1 or MIN_LIFETIME_PASSES < 1:
    raise ValueError("Minimum pixels and passes must be >= 1")
    
    
PLOT_GLOBAL = False
PLOT_MONTHLY = False
PLOT_FIGURE3 = False
PLOT_COVERAGE = True
PLOT_PATCH_SENSITIVITY = False

# Minimum patch-size sensitivity settings
SENSITIVITY_THRESHOLDS = [1, 2, 3, 4, 5, 7, 10, 15]
SENSITIVITY_HIGHLIGHT = 3

# Interannual variability
SHOW_COVERAGE_STD = True

# CSV contains detections from the 1-pixel generator.
# Use 1 for consistency with the current occurrence NetCDF.
COVERAGE_MIN_PIXELS = 1

STD_ALPHA = 0.18

# Applies only to Figure 3; count maps include all qualifying patches.
MIN_LIFETIME = 1
COAST_BUFFER_KM = 100.0
# =====================================================
# PATCH AREA HISTOGRAM SETTINGS
# =====================================================

AREA_HIST_BINS = 15

AREA_HIST_TICKS = [
    1000,
    10000,
    100000,
    1000000
]

SHOW_AREA_MEDIAN = True

DPI = 300
CMAP = "inferno"
COLOR_SCALE = "power"      # "linear", "log", "power"
COLOR_PERCENTILE = 99.9
POWER_GAMMA = 0.7

IO_EXTENT = [40, 100, -15, 25]
MAP_EXTENT = [-180, 180, -60, 60]
SHOW_IO_BOX = True
CBAR_LABEL = "Calm-wind occurrence count"
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

os.makedirs(PLOT_DIR, exist_ok=True)
# =====================================================
# RECONSTRUCT TRACKED EVENTS AND OCCURRENCES
# =====================================================

def reconstruct_selected_events(
        metadata_csv,
        footprint_file,
        min_pixels,
        min_lifetime_passes,
        min_overlap_pixels,
        lats,
        lons,
        years,
        expected_pass_totals):

    Ny, Nx = len(lats), len(lons)
    grid_size = Ny * Nx

    meta = pd.read_csv(
        metadata_csv,
        usecols=[
            "patch_id", "date", "pass",
            "n_pixels", "pixel_start",
            "area_km2", "center_lat", "center_lon"
        ]
    )

    meta["date"] = pd.to_datetime(meta["date"])

    if not meta["pass"].isin(PASS_ORDER).all():
        raise ValueError("Unknown satellite pass name")

    if not meta["patch_id"].is_unique:
        raise ValueError("Duplicate patch IDs")

    if meta["pixel_start"].isna().any():
        raise ValueError("Missing footprint offsets")

    footprints = np.memmap(
        footprint_file,
        dtype=np.uint32,
        mode="r"
    )

    starts = meta["pixel_start"].to_numpy(dtype=np.int64)
    lengths = meta["n_pixels"].to_numpy(dtype=np.int64)

    if np.any(starts < 0) or np.any(lengths < 1):
        raise ValueError("Invalid footprint offsets or lengths")

    if np.any(starts + lengths > footprints.size):
        raise ValueError("Footprint offsets exceed file size")

    # Keep original CSV order for tie-breaking.
    meta = meta.loc[
        meta["n_pixels"] >= min_pixels
    ].copy()

    meta["pass_order"] = meta["pass"].map(PASS_ORDER)

    meta = meta.sort_values(
        ["date", "pass_order"],
        kind="stable"
    ).reset_index(drop=True)

    # Original detector processes Night then Day.
    # Use actual AMSR2 file dates, including patch-free passes.
    paths = glob.glob(
        os.path.join(
            AMSR2_ROOT,
            "*",
            "RSS_AMSR2_ocean_L3_daily_????-??-??_v*.nc"
        )
    )

    dates = set()

    for path in paths:
        match = re.search(
            r"daily_(\d{4}-\d{2}-\d{2})_",
            os.path.basename(path)
        )
        if match:
            dates.add(pd.Timestamp(match.group(1)))

    if not dates:
        raise ValueError("No AMSR2 observation dates found")

    years_set = set(int(y) for y in years)

    dates = sorted(
        d for d in dates if d.year in years_set
    )

    timeline = [
        (date, name)
        for date in dates
        for name in ("Night", "Day")
    ]

    # The detection NetCDF must agree with this timeline.
    year_lookup = {
        int(y): i for i, y in enumerate(years)
    }

    timeline_totals = np.zeros(
        expected_pass_totals.shape,
        dtype=np.int64
    )

    for date, _ in timeline:
        timeline_totals[
            year_lookup[date.year],
            date.month - 1
        ] += 1

    if not np.array_equal(
        timeline_totals,
        expected_pass_totals
    ):
        raise ValueError(
            "AMSR2 file timeline does not match processed "
            "pass totals. Cannot safely reconstruct events."
        )

    grouped = {
        key: group
        for key, group in meta.groupby(
            ["date", "pass"],
            sort=False
        )
    }

    global_flat = np.zeros(
        grid_size, dtype=np.uint32
    )

    monthly_flat = np.zeros(
        (12, grid_size), dtype=np.uint32
    )

    year_month_flat = np.zeros(
        (len(years), 12, grid_size),
        dtype=np.uint16
    )

    selected_patch_ids = set()
    selected_events = []

    active = []
    next_event_id = 1

    def patch_pixels(row):
        start = int(row.pixel_start)
        end = start + int(row.n_pixels)
        return footprints[start:end]

    def accumulate_event(event):

        if event["lifetime_passes"] < min_lifetime_passes:
            return

        core = event["core"]

        if not core:
            return

        core_array = np.fromiter(
            core, dtype=np.int64
        )

        yy, xx = np.divmod(core_array, Nx)

        core_lat = float(np.mean(lats[yy]))
        core_lon = float(np.mean(lons[xx]))
        core_lon = (core_lon + 180) % 360 - 180

        selected_events.append({
            "event_id": event["event_id"],
            "lifetime_passes": event["lifetime_passes"],
            "lifetime_hours": (
                event["lifetime_passes"] - 1
            ) * 12,
            "core_lat": core_lat,
            "core_lon": core_lon,
            "core_pixels": len(core)
        })

        for row in event["records"]:

            pixels = patch_pixels(row)

            date = row.date
            month_idx = date.month - 1
            year_idx = year_lookup[date.year]

            np.add.at(global_flat, pixels, 1)
            np.add.at(monthly_flat[month_idx], pixels, 1)
            np.add.at(
                year_month_flat[year_idx, month_idx],
                pixels, 1
            )

            selected_patch_ids.add(int(row.patch_id))

    # =====================================================
    # TEMPORAL TRACKING
    # =====================================================
    previous_date = None
    previous_pass = None
    for step, key in enumerate(timeline):
        
        date, pass_name = key

        if previous_date is not None:
        
            if previous_pass == "Day":
                expected_date = previous_date + pd.Timedelta(days=1)
                consecutive = (
                    pass_name == "Night"
                    and date == expected_date
                )
            else:
                consecutive = (
                    pass_name == "Day"
                    and date == previous_date
                )
        
            if not consecutive:
                for event in active:
                    accumulate_event(event)
                active = []
        
        previous_date = date
        previous_pass = pass_name

        rows = list(grouped.get(key, ()).itertuples(index=False)) \
            if key in grouped else []

        patches = []

        for row in rows:

            pixels = patch_pixels(row)
            pixel_set = set(
                int(p) for p in pixels
            )

            yy, xx = np.divmod(pixels, Nx)

            patches.append({
                "row": row,
                "pixels": pixel_set,
                "bbox": (
                    int(yy.min()), int(yy.max()),
                    int(xx.min()), int(xx.max())
                )
            })

        used = set()
        new_active = []

        for event in active:

            best_idx = -1
            best_overlap = 0
            best_core = None

            ey0, ey1, ex0, ex1 = event["bbox"]

            for i, patch in enumerate(patches):

                if i in used:
                    continue

                py0, py1, px0, px1 = patch["bbox"]

                if (
                    ey1 < py0 or py1 < ey0
                    or ex1 < px0 or px1 < ex0
                ):
                    continue

                intersection = (
                    event["core"] & patch["pixels"]
                )

                overlap = len(intersection)

                if overlap > best_overlap:
                    best_overlap = overlap
                    best_idx = i
                    best_core = intersection

            if best_overlap >= min_overlap_pixels:

                patch = patches[best_idx]
                used.add(best_idx)

                event["core"] = best_core
                event["bbox"] = patch["bbox"]
                event["lifetime_passes"] += 1
                event["records"].append(patch["row"])

                new_active.append(event)

            else:
                accumulate_event(event)

        for i, patch in enumerate(patches):

            if i in used:
                continue

            new_active.append({
                "event_id": next_event_id,
                "core": patch["pixels"].copy(),
                "bbox": patch["bbox"],
                "lifetime_passes": 1,
                "records": [patch["row"]]
            })

            next_event_id += 1

        active = new_active

        if (step + 1) % 500 == 0:
            print(
                f"[TRACK] {step + 1}/{len(timeline)} passes"
            )

    for event in active:
        accumulate_event(event)

    selected_meta = meta.loc[
        meta["patch_id"].isin(selected_patch_ids)
    ].copy()

    event_df = pd.DataFrame(
        selected_events,
        columns=[
            "event_id", "lifetime_passes",
            "lifetime_hours", "core_lat",
            "core_lon", "core_pixels"
        ]
    )

    print(
        f"[TRACK] Qualified events: {len(event_df):,}"
    )
    print(
        f"[TRACK] Qualified patch detections: "
        f"{len(selected_meta):,}"
    )

    return (
        global_flat.reshape(Ny, Nx),
        monthly_flat.reshape(12, Ny, Nx),
        year_month_flat.reshape(
            len(years), 12, Ny, Nx
        ),
        event_df,
        selected_meta
    )


def summarize_overlap_sensitivity(events, threshold):
    df = events.copy()

    lon = ((df["core_lon"].to_numpy() + 180) % 360) - 180

    df = df.loc[
        df["core_lat"].between(IO_EXTENT[2], IO_EXTENT[3])
        & (lon >= IO_EXTENT[0])
        & (lon <= IO_EXTENT[1])
    ].copy()

    hours = (df["lifetime_passes"] - 1) * 12

    return {
        "Overlap (pixels)": threshold,
        "Total events": len(df),
        ">=12 h (%)": 100 * (hours >= 12).mean(),
        ">=24 h (%)": 100 * (hours >= 24).mean(),
        ">=48 h (%)": 100 * (hours >= 48).mean(),
        "Maximum (h)": hours.max()
    }

# =====================================================
# LOAD DATA AND CHECK CONSISTENCY
# =====================================================

with xr.open_dataset(NC_FILE, decode_times=False) as ds:
    required = {"calm_pass_count", "monthly_calm_pass_count"}
    missing = required - set(ds.data_vars)
    if missing:
        raise ValueError(f"Missing variables in NetCDF: {sorted(missing)}")

    lats = ds["lat"].values.copy()
    lons = ds["lon"].values.copy()
    global_count = ds["calm_pass_count"].transpose("lat", "lon").values.copy()
    monthly_count = ds["monthly_calm_pass_count"].transpose(
        "month", "lat", "lon"
    ).values.copy()
    # =====================================================
    # YEAR-MONTH OCCURRENCE DATA
    # =====================================================
    
    required_year_month = {
        "year_month_calm_pass_count",
        "year_month_pass_totals"
    }
    
    missing = required_year_month - set(ds.data_vars)
    
    if missing:
        raise ValueError(
            f"Missing year-month variables: {sorted(missing)}"
        )
    
    years = ds["year"].values.copy()
    
    year_month_count = (
        ds["year_month_calm_pass_count"]
        .transpose("year", "month", "lat", "lon")
        .values.copy()
    )
    
    year_month_pass_totals = (
        ds["year_month_pass_totals"]
        .transpose("year", "month")
        .values.copy()
    )
    if "month" in ds.coords:
        month_coord = ds["month"].values
        if not np.array_equal(month_coord, np.arange(1, 13)):
            raise ValueError(f"Unexpected month coordinates: {month_coord}")

if global_count.shape != (len(lats), len(lons)):
    raise ValueError("Global grid dimensions do not match coordinates.")
if monthly_count.shape != (12, len(lats), len(lons)):
    raise ValueError("Monthly grid must have shape (12, lat, lon).")

# Use uint64 for the sum to avoid integer overflow in validation.
if not np.array_equal(monthly_count.astype(np.uint64).sum(axis=0), global_count):
    raise ValueError("The sum of monthly counts does not equal the global counts.")
print("[CHECK] Sum of monthly counts equals global count: OK")
if not np.array_equal(
    year_month_count.astype(np.uint64).sum(axis=0),
    monthly_count
):
    raise ValueError(
        "Year-month counts do not match monthly counts."
    )

print("[CHECK] Year-month counts match monthly counts: OK")
# =====================================================
# OVERLAP SENSITIVITY ANALYSIS
# =====================================================

sensitivity_results = []

for threshold in [MIN_OVERLAP_PIXELS]:

    (
        test_global,
        test_monthly,
        test_year_month,
        test_events,
        test_patches
    ) = reconstruct_selected_events(
        metadata_csv=PATCH_AREA_CSV,
        footprint_file=PATCH_FOOTPRINT_FILE,
        min_pixels=MIN_PATCH_PIXELS,
        min_lifetime_passes=MIN_LIFETIME_PASSES,
        min_overlap_pixels=threshold,
        lats=lats,
        lons=lons,
        years=years,
        expected_pass_totals=year_month_pass_totals
    )

    sensitivity_results.append(
        summarize_overlap_sensitivity(test_events, threshold)
    )

    if threshold == MIN_OVERLAP_PIXELS:
        global_count = test_global
        monthly_count = test_monthly
        year_month_count = test_year_month
        selected_events = test_events
        selected_patches = test_patches

sensitivity_df = pd.DataFrame(sensitivity_results)

print("\n===== OVERLAP SENSITIVITY =====")
print(sensitivity_df.to_string(index=False))

sensitivity_df.to_csv(
    os.path.join(PLOT_DIR, "Overlap_Sensitivity.csv"),
    index=False
)

print(
    f"[INFO] Selected >= {MIN_PATCH_PIXELS} pixels, "
    f">= {MIN_LIFETIME_PASSES} passes"
)
    
# Same longitude convention and ordering as original plotting script.
lons_wrapped = ((lons + 180) % 360) - 180
sort_idx = np.argsort(lons_wrapped)
lons_wrapped = lons_wrapped[sort_idx]
global_count = global_count[:, sort_idx]
monthly_count = monthly_count[:, :, sort_idx]
year_month_count = (
    year_month_count[:, :, :, sort_idx]
)

# =====================================================
# GRID CELL AREA - SAME METHOD AS ERA5
# =====================================================

def compute_cell_area(lat, lon):

    R = 6371.0

    lat_r = np.deg2rad(lat)

    dlat = np.abs(lat_r[1] - lat_r[0])

    dlon = np.deg2rad(
        np.abs(lon[1] - lon[0])
    )

    area_lat = (
        (R ** 2)
        * dlon
        * (
            np.sin(lat_r + dlat / 2)
            -
            np.sin(lat_r - dlat / 2)
        )
    )

    return np.abs(
        np.repeat(
            area_lat[:, None],
            len(lon),
            axis=1
        )
    )


# =====================================================
# COASTAL EXCLUSION - SAME METHOD AS ERA5
# =====================================================

def compute_keep_mask(lat, lon, land):

    R = 6371.0

    lon_w = ((lon + 180) % 360) - 180

    lat2d, lon2d = np.meshgrid(
        lat,
        lon_w,
        indexing="ij"
    )

    x = (
        R
        * np.deg2rad(lon2d)
        * np.cos(np.deg2rad(lat2d))
    )

    y = R * np.deg2rad(lat2d)

    land_idx = np.where(land)

    tree = cKDTree(
        np.column_stack(
            (
                x[land_idx],
                y[land_idx]
            )
        )
    )

    pts = np.column_stack(
        (
            x.ravel(),
            y.ravel()
        )
    )

    dist, _ = tree.query(
        pts,
        k=1
    )

    dist = dist.reshape(lat2d.shape)

    return (
        (~land)
        &
        (dist >= COAST_BUFFER_KM)
    )
# =====================================================
# LAND MASK FOR COVERAGE CALCULATION
# =====================================================

if PLOT_COVERAGE:

    with xr.open_dataset(
        GRID_FILE,
        decode_times=False
    ) as ds_grid:

        land_da = ds_grid["land_mask"]

        if "pass" in land_da.dims:
            land_da = land_da.isel(**{"pass": 0})

        land_mask = (
            land_da.transpose("lat", "lon")
            .values.copy()
        )

        grid_lats = ds_grid["lat"].values
        grid_lons = ds_grid["lon"].values

    # =====================================================
    # ALIGN LAND MASK TO OCCURRENCE GRID
    # =====================================================
    
    land_da = xr.DataArray(
        land_mask,
        coords={
            "lat": grid_lats,
            "lon": grid_lons
        },
        dims=("lat", "lon")
    )
    
    # Select the exact coordinates of the occurrence NetCDF
    land_da = land_da.sel(
        lat=lats,
        lon=lons
    )
    
    land_mask = land_da.values[:,sort_idx]
    
    if land_mask.shape != global_count.shape:
        raise ValueError(
            "Land mask and occurrence grid shapes do not match."
        )
    

    # Reorder the mask exactly like the count arrays
    # land_mask = land_mask[:, sort_idx]

    print("[CHECK] Land mask aligned with occurrence grid.")
# =====================================================
# MONTHLY AMSR2 PASS TOTALS
# =====================================================

if PLOT_COVERAGE:

    files = glob.glob(
        os.path.join(
            AMSR2_ROOT,
            "*",
            "RSS_AMSR2_ocean_L3_daily_????-??-??_v*.nc"
        )
    )

    monthly_pass_totals = np.zeros(
        12,
        dtype=np.int64
    )

    for path in files:

        match = re.search(
            r"daily_\d{4}-(\d{2})-\d{2}_",
            os.path.basename(path)
        )

        if match is None:
            continue

        month_index = int(match.group(1)) - 1

        # Generator processes Night and Day
        monthly_pass_totals[month_index] += 2

    if np.any(monthly_pass_totals == 0):
        raise ValueError(
            "At least one month has zero AMSR2 passes."
        )

    print("\n===== MONTHLY PASS TOTALS =====")

    for month, total in zip(
        MONTH_NAMES,
        monthly_pass_totals
    ):
        print(f"{month}: {total}")

# =====================================================
# COLOR NORMALIZATION
# =====================================================

def get_color_norm(values, label):
    values = np.asarray(values)
    values = values[np.isfinite(values) & (values > 0)]
    if values.size == 0:
        raise ValueError(f"No positive counts for {label}.")

    vmax = max(2.0, float(np.ceil(np.percentile(values, COLOR_PERCENTILE))))
    if COLOR_SCALE == "linear":
        norm = Normalize(vmin=1, vmax=vmax, clip=True)
    elif COLOR_SCALE == "log":
        norm = LogNorm(vmin=1, vmax=vmax, clip=True)
    elif COLOR_SCALE == "power":
        norm = PowerNorm(gamma=POWER_GAMMA, vmin=1, vmax=vmax, clip=True)
    else:
        raise ValueError(f"Unknown COLOR_SCALE: {COLOR_SCALE}")

    print(f"[{label}] min={values.min()}, median={np.median(values):.1f}, "
          f"P{COLOR_PERCENTILE}={vmax:g}, max={values.max()}, "
          f"above limit={100 * np.mean(values > vmax):.3f}%")
    return norm, bool(np.any(values > vmax))


def mask_zeros(data):
    return np.ma.masked_where(~np.isfinite(data) | (data == 0), data)


def add_io_box(ax, proj):
    xmin, xmax, ymin, ymax = IO_EXTENT
    ax.add_patch(Rectangle(
        (xmin, ymin), xmax - xmin, ymax - ymin,
        linewidth=1.5, edgecolor="cyan", facecolor="none",
        transform=proj, zorder=20
    ))


# =====================================================
# FIGURE 1: GLOBAL OCCURRENCE (ORIGINAL GLOBAL MAP)
# =====================================================

def plot_global():
    proj = ccrs.PlateCarree()
    norm, has_clipped = get_color_norm(global_count, "Global")

    fig = plt.figure(figsize=(13, 4.8), dpi=DPI)
    ax = plt.axes(projection=proj)
    ax.set_extent(MAP_EXTENT, crs=proj)
    ax.add_feature(cfeature.LAND, facecolor="0.85", zorder=5)
    ax.coastlines(linewidth=0.8, color="black", zorder=6)

    # gl = ax.gridlines(draw_labels=True, linewidth=0.4, alpha=0.4)
    # gl.top_labels = False
    # gl.right_labels = False
    # gl.xlabel_style = {"size": 13, "weight": "bold"}
    # gl.ylabel_style = {"size": 13, "weight": "bold"}
    import matplotlib.ticker as mticker

    gl = ax.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=True,
        linewidth=0.7,
        color="white",
        alpha=0.25,
        linestyle="--",
        zorder=15
    )
    
    gl.xlocator = mticker.FixedLocator(
        [-180, -120, -60, 0, 60, 120, 180]
    )
    
    gl.ylocator = mticker.FixedLocator(
        [-60, -40, -20, 0, 20, 40, 60]
    )
    
    gl.top_labels = False
    gl.right_labels = False
    
    gl.xlabel_style = {
        "size": 13,
        "weight": "bold"
    }
    
    gl.ylabel_style = {
        "size": 13,
        "weight": "bold"
    }

    mesh = ax.pcolormesh(
        lons_wrapped, lats, mask_zeros(global_count),
        shading="auto", cmap=CMAP, norm=norm, transform=proj, zorder=2
    )
    # Ensure gridlines are rendered above the map
    gl.set_zorder(15)
    if SHOW_IO_BOX:
        add_io_box(ax, proj)

    # Reserve space so longitude labels do not overlap the colorbar.
    fig.subplots_adjust(bottom=0.22)
    cax = fig.add_axes([0.28, 0.075, 0.44, 0.025])
    cb = fig.colorbar(
        mesh, cax=cax, orientation="horizontal",
        extend="max" if has_clipped else "neither"
    )
    cb.set_label(CBAR_LABEL, fontsize=13, fontweight="bold", labelpad=5)
    cb.ax.tick_params(labelsize=12, length=4, width=1, pad=4)
    for tick in cb.ax.get_xticklabels():
        tick.set_fontweight("bold")

    outfile = os.path.join(PLOT_DIR, "CalmPatch_Global_PassCount.png")
    fig.savefig(outfile, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[SAVE] {outfile}")


# =====================================================
# FIGURE 2: 12 MONTHLY IO MAPS (ORIGINAL 3 x 4 LAYOUT)
# =====================================================

def plot_monthly():
    proj = ccrs.PlateCarree()
    # As in the original function, one shared normalization for all months.
    # It is calculated from all nonzero monthly grid values.
    norm, has_clipped = get_color_norm(monthly_count, "Monthly")

    fig, axes = plt.subplots(
        3, 4, figsize=(21, 12), subplot_kw={"projection": proj}
    )
    plt.subplots_adjust(
        left=0.03, right=0.99, top=0.965, bottom=0.12,
        wspace=0.010, hspace=0.10
    )
    axes = axes.ravel()

    for month_idx, ax in enumerate(axes):
        ax.set_extent(IO_EXTENT, crs=proj)
        ax.add_feature(cfeature.LAND, facecolor="0.85")
        ax.coastlines(linewidth=0.5)

        gl = ax.gridlines(
            draw_labels=True, linewidth=0.25, linestyle=":",
            color="gray", alpha=0.45
        )
        gl.xlabel_style = {"size": 13, "weight": "bold"}
        gl.ylabel_style = {"size": 13, "weight": "bold"}
        gl.top_labels = False
        gl.right_labels = False
        if month_idx not in [0, 4, 8]:
            gl.left_labels = False
        if month_idx < 8:
            gl.bottom_labels = False

        mesh = ax.pcolormesh(
            lons_wrapped, lats, mask_zeros(monthly_count[month_idx]),
            shading="auto", cmap=CMAP, norm=norm, transform=proj
        )
        ax.set_title(
            MONTH_NAMES[month_idx], fontsize=16,
            fontweight="bold", pad=6
        )

    cb = fig.colorbar(
        mesh, ax=axes, orientation="horizontal",
        shrink=0.72, pad=0.045, aspect=55, fraction=0.030,
        extend="max" if has_clipped else "neither"
    )
    cb.set_label(CBAR_LABEL, fontsize=13, fontweight="bold")
    cb.ax.tick_params(labelsize=13, width=1, length=4)
    for tick in cb.ax.get_xticklabels():
        tick.set_fontweight("bold")

    outfile = os.path.join(PLOT_DIR, "CalmPatch_IO_Monthly_PassCount.png")
    fig.savefig(outfile, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[SAVE] {outfile}")

def load_patch_areas():

    df = pd.read_csv(PATCH_AREA_CSV)

    required = {
        "n_pixels",
        "area_km2",
        "center_lat",
        "center_lon"
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing patch-area columns: {sorted(missing)}"
        )

    # Filter by minimum number of pixels
    df = df.loc[
        df["n_pixels"] >= MIN_PATCH_PIXELS
    ].copy()

    # Indian Ocean geographical filter
    lon = (
        (df["center_lon"].to_numpy() + 180) % 360
    ) - 180

    df = df.loc[
        df["center_lat"].between(
            IO_EXTENT[2],
            IO_EXTENT[3]
        )
        &
        (lon >= IO_EXTENT[0])
        &
        (lon <= IO_EXTENT[1])
    ].copy()

    # Keep only valid positive areas
    df = df.loc[
        np.isfinite(df["area_km2"])
        &
        (df["area_km2"] > 0)
    ].copy()

    if df.empty:
        raise ValueError(
            "No patches remain after filtering."
        )

    print("\n===== PATCH AREA DISTRIBUTION =====")
    print(f"Minimum pixels: {MIN_PATCH_PIXELS}")
    print(f"Number of patches: {len(df):,}")
    print(f"Median area: {df['area_km2'].median():,.1f} km²")
    print(f"Maximum area: {df['area_km2'].max():,.1f} km²")

    return df
# =====================================================
# FIGURE 3: ORIGINAL PATCH CHARACTERISTICS
# Requires CSV: lifetime and persistent-core area are not in the NC.
# =====================================================

def plot_figure3():
    df = selected_events.copy()
    lon = ((df["core_lon"].to_numpy() + 180) % 360) - 180
    df = df.loc[
        df["core_lat"].between(IO_EXTENT[2], IO_EXTENT[3])
        & (lon >= IO_EXTENT[0]) & (lon <= IO_EXTENT[1])
    ].copy()
    if df.empty:
        raise ValueError("No Indian Ocean events available for Figure 3.")

    # Elapsed persistence in hours
    lifetime = (
        df["lifetime_passes"].to_numpy(dtype=int) - 1
    ) * 12
    
    lifetime_values, lifetime_counts = np.unique(
        lifetime,
        return_counts=True
    )

    # =====================================================
    # FULL PATCH AREA DISTRIBUTION
    # =====================================================
    
    patch_df = selected_patches.copy()

    lon = (
        (patch_df["center_lon"].to_numpy() + 180) % 360
    ) - 180
    
    patch_df = patch_df.loc[
        patch_df["center_lat"].between(
            IO_EXTENT[2], IO_EXTENT[3]
        )
        & (lon >= IO_EXTENT[0])
        & (lon <= IO_EXTENT[1])
    ].copy()
    
    areas = patch_df["area_km2"].to_numpy(dtype=float)
    
    areas = np.sort(
        areas[np.isfinite(areas) & (areas > 0)]
    )
    
    if areas.size == 0:
        raise ValueError(
            "No positive patch areas available for Figure 3."
        )
    
    print("\n===== FIGURE 3 PATCH AREAS =====")
    print(f"Minimum pixels: {MIN_PATCH_PIXELS}")
    print(f"Number of patch detections: {len(areas):,}")
    print(f"Median area: {np.median(areas):,.1f} km²")

    # =====================================================
    # AREA HISTOGRAM STATISTICS
    # =====================================================
    
    median = np.median(areas)
    
    # Logarithmically spaced area bins
    area_edges = np.geomspace(
        areas.min(),
        areas.max() * (1 + 1e-8),
        AREA_HIST_BINS + 1
    )
    
    area_counts, area_edges = np.histogram(
        areas,
        bins=area_edges
    )
    
    # Percentage of patch detections in each bin
    area_percentages = (
        100.0 * area_counts / area_counts.sum()
    )
    
    # Fraction within the characteristic area range
    fraction_typical = 100.0 * np.mean(
        (areas >= 3000) &
        (areas <= 50000)
    )
    
    print(
        f"Patches between 3,000 and 50,000 km²: "
        f"{fraction_typical:.1f}%"
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=DPI)

    ax1.bar(
        lifetime_values,
        lifetime_counts,
        width=10,
        edgecolor="black",
        linewidth=0.8
    )
    ax1.set_yscale("log")
    ax1.set_xlabel("Lifetime (Hours)", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Number of Events", fontsize=13, fontweight="bold")
    ax1.set_xticks(lifetime_values)
    ax1.tick_params(axis="both", labelsize=11)
    for tick in ax1.get_xticklabels() + ax1.get_yticklabels():
        tick.set_fontweight("bold")
    ax1.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.25)
    ax1.set_axisbelow(True)
    ax1.text(0.0, 1.06, "(a)", transform=ax1.transAxes,
             fontsize=13, fontweight="bold", ha="left", va="bottom")

    # =====================================================
    # PANEL (b): PATCH AREA HISTOGRAM
    # =====================================================
    
    from matplotlib.ticker import FixedLocator, FuncFormatter
    
    ax2.bar(
        area_edges[:-1],
        area_percentages,
        width=np.diff(area_edges),
        align="edge",
        color="steelblue",
        edgecolor="black",
        linewidth=0.5
    )
    
    ax2.set_xscale("log")
    
    # Readable area ticks
    ax2.xaxis.set_major_locator(
        FixedLocator(AREA_HIST_TICKS)
    )

    ax2.xaxis.set_major_formatter(
        FuncFormatter(
            lambda x, pos: f"{x/1000:g}k"
            if x >= 1000 else f"{x:g}"
        )
    )
    
    ax2.tick_params(
        axis="x",
        labelsize=9,
        # rotation=35,
        pad=5
    )
    
    ax2.tick_params(
        axis="y",
        labelsize=11
    )
    
    # Median reference line
    if SHOW_AREA_MEDIAN:
    
        ax2.axvline(
            median,
            color="black",
            linestyle="--",
            linewidth=2,
            label=f"Median = {median:,.0f} km²"
        )
    
        ax2.legend(
            frameon=False,
            fontsize=10,
            loc="upper right"
        )
    
    ax2.set_xlabel(
        "Patch Area (km²)",
        fontsize=13,
        fontweight="bold"
    )
    
    ax2.set_ylabel(
        "Fraction of Patches (%)",
        fontsize=13,
        fontweight="bold"
    )
    
    for tick in ax2.get_xticklabels() + ax2.get_yticklabels():
        tick.set_fontweight("bold")
    
    ax2.grid(
        axis="y",
        linestyle="--",
        linewidth=0.6,
        alpha=0.25
    )
    
    ax2.set_axisbelow(True)
    
    ax2.text(
        0.0, 1.06, "(b)",
        transform=ax2.transAxes,
        fontsize=13,
        fontweight="bold",
        ha="left",
        va="bottom"
    )

    fig.subplots_adjust(
        left=0.085, right=0.985, bottom=0.17, top=0.88, wspace=0.28
    )
    # Align the X-axis titles at the same vertical position
    fig.align_xlabels([ax1, ax2])
    outfile = os.path.join(PLOT_DIR, "Figure3_AMSR2_PatchCharacteristics.png")
    fig.savefig(outfile, dpi=DPI, facecolor="white")
    plt.close(fig)
    print(f"[SAVE] {outfile}")

# =====================================================
# YEAR-MONTH COVERAGE AND INTERANNUAL STD
# =====================================================

def calculate_year_month_coverage(
        year_month_counts,
        year_month_pass_totals,
        region_mask,
        area_grid,
        domain_area):

    # Area occupied by qualifying patches,
    # accumulated over passes in each year-month.

    total_area_passes = np.sum(
        year_month_counts
        * (region_mask * area_grid)[None, None, :, :],
        axis=(-2, -1),
        dtype=np.float64
    )

    # Missing year-months must not contribute zero coverage.
    valid_months = year_month_pass_totals > 0

    coverage = np.full(
        year_month_pass_totals.shape,
        np.nan,
        dtype=np.float64
    )

    coverage[valid_months] = (
        100.0
        * total_area_passes[valid_months]
        / (
            year_month_pass_totals[valid_months]
            * domain_area
        )
    )

    # Climatological mean across years
    monthly_mean = np.nanmean(
        coverage,
        axis=0
    )

    # Sample interannual standard deviation
    monthly_std = np.nanstd(
        coverage,
        axis=0,
        ddof=1
    )

    monthly_nyears = np.sum(
        valid_months,
        axis=0
    )

    print("\n===== AMSR2 MONTHLY COVERAGE STATISTICS =====")

    for month in range(12):

        print(
            f"{month + 1:02d} | "
            f"Mean = {monthly_mean[month]:.3f}% | "
            f"STD = {monthly_std[month]:.3f}% | "
            f"N = {monthly_nyears[month]}"
        )

    return monthly_mean, monthly_std, coverage

def plot_monthly_ocean_coverage(
        monthly_counts,
        year_month_counts,
        year_month_pass_totals,
        years,
        lats,
        lons,
        land_mask,
        monthly_pass_totals,
        extent,
        outfile):

    months = [
        "Jan", "Feb", "Mar", "Apr",
        "May", "Jun", "Jul", "Aug",
        "Sep", "Oct", "Nov", "Dec"
    ]

    lon_min, lon_max, lat_min, lat_max = extent

    lons_wrapped = ((lons + 180) % 360) - 180

    lat_sel = (
        (lats >= lat_min) &
        (lats <= lat_max)
    )

    lon_sel = (
        (lons_wrapped >= lon_min) &
        (lons_wrapped <= lon_max)
    )

    # =====================================================
    # OCEAN DOMAIN - SAME METHOD AS ERA5
    # =====================================================
    
    # Exact spherical grid-cell areas
    area_grid = compute_cell_area(
        lats,
        lons
    )
    
    # Ocean pixels at least 100 km from land
    keep_mask = compute_keep_mask(
        lats,
        lons,
        land_mask > 0.5
    )
    
    # Restrict to Northern Indian Ocean study region
    region_mask = (
        lat_sel[:, None]
        &
        lon_sel[None, :]
        &
        keep_mask
    )
    
    # Total eligible ocean area
    domain_area = np.sum(
        area_grid[region_mask]
    )
    
    print(
        f"[INFO] AMSR2 eligible IO ocean area: "
        f"{domain_area:,.0f} km²"
    )
    
    print(
        f"[INFO] Eligible ocean grid cells: "
        f"{np.count_nonzero(region_mask):,}"
    )

    # =====================================================
    # MONTHLY COVERAGE AND INTERANNUAL STD
    # =====================================================
    
    monthly_mean, monthly_std, year_month_coverage = (
        calculate_year_month_coverage(
            year_month_counts,
            year_month_pass_totals,
            region_mask,
            area_grid,
            domain_area
        )
    )
    
    monthly_coverage = monthly_mean
    
    # =====================================================
    # SAVE YEAR-MONTH COVERAGE
    # =====================================================
    
    coverage_df = pd.DataFrame(
        year_month_coverage,
        index=years,
        columns=np.arange(1, 13)
    )
    
    coverage_df.index.name = "year"
    
    coverage_df.to_csv(
        os.path.join(
            PLOT_DIR,
            "AMSR2_IO_YearMonthCoverage.csv"
        )
    )
    
    print("[SAVE] AMSR2_IO_YearMonthCoverage.csv")
    # =====================================================
    # PLOT
    # =====================================================

    fig, ax = plt.subplots(
        figsize=(21, 4.2),
        dpi=DPI
    )

    ax.plot(
        months,
        monthly_coverage,
        marker="o",
        linewidth=2,
        markersize=7
    )
    # =====================================================
    # SHADED +/- 1 INTERANNUAL STD
    # =====================================================
    
    if SHOW_COVERAGE_STD:
    
        lower = np.maximum(
            0.0,
            monthly_mean - monthly_std
        )
    
        upper = monthly_mean + monthly_std
    
        ax.fill_between(
            months,
            lower,
            upper,
            color="tab:blue",
            alpha=STD_ALPHA,
            linewidth=0,
            label="±1 interannual STD"
        )
    
        ax.legend(
            frameon=False,
            fontsize=12,
            loc="upper right"
        )

    ax.set_ylabel(
        "Calm-wind Coverage (%)",
        fontsize=16,
        fontweight="bold"
    )

    ax.grid(
        axis="y",
        alpha=0.2,
        linestyle="--",
        linewidth=0.8
    )

    ax.tick_params(
        axis="x",
        labelsize=16
    )

    ax.tick_params(
        axis="y",
        labelsize=14
    )

    for tick in ax.get_xticklabels():
        tick.set_fontweight("bold")

    for tick in ax.get_yticklabels():
        tick.set_fontweight("bold")

    fig.subplots_adjust(
        left=0.08,
        right=0.98,
        bottom=0.17,
        top=0.88
    )

    plt.savefig(
        outfile,
        dpi=DPI,
        facecolor="white"
    )

    plt.close(fig)

    print(f"[SAVE] {outfile}")
# =====================================================
# FIGURE 5: MINIMUM PATCH-SIZE SENSITIVITY
# =====================================================

def plot_patch_size_sensitivity():

    # -------------------------------------------------
    # Load all detected patches (minimum 1 pixel)
    # -------------------------------------------------

    df = pd.read_csv(
        PATCH_AREA_CSV,
        usecols=["n_pixels", "area_km2"]
    )

    df = df.loc[
        (df["n_pixels"] >= 1)
        & np.isfinite(df["area_km2"])
        & (df["area_km2"] > 0)
    ].copy()

    if df.empty:
        raise ValueError(
            "No valid patch-area records found."
        )

    # -------------------------------------------------
    # Calculate retention statistics
    # -------------------------------------------------

    thresholds = np.asarray(
        SENSITIVITY_THRESHOLDS,
        dtype=int
    )

    total_patches = len(df)
    total_area = df["area_km2"].sum()

    patches_retained = []
    area_retained = []

    for threshold in thresholds:

        selected = df.loc[
            df["n_pixels"] >= threshold
        ]

        patches_retained.append(
            100.0 * len(selected) / total_patches
        )

        area_retained.append(
            100.0 * selected["area_km2"].sum()
            / total_area
        )

    patches_retained = np.asarray(
        patches_retained
    )

    area_retained = np.asarray(
        area_retained
    )

    print("\n===== PATCH SIZE SENSITIVITY =====")

    for threshold, patches, area in zip(
        thresholds,
        patches_retained,
        area_retained
    ):
        print(
            f"Minimum {threshold:2d} pixels | "
            f"Patches: {patches:6.2f}% | "
            f"Area: {area:6.2f}%"
        )

    # -------------------------------------------------
    # Create figure
    # -------------------------------------------------

    fig, axes = plt.subplots(
        1, 2,
        figsize=(11, 4.5),
        dpi=DPI
    )

    for ax, values, ylabel, color in zip(
        axes,
        [patches_retained, area_retained],
        [
            "Patch Detections Retained (%)",
            "Accumulated Patch Area Retained (%)"
        ],
        ["steelblue", "darkorange"]
    ):

        ax.plot(
            thresholds,
            values,
            marker="o",
            markersize=8,
            linewidth=2.5,
            color=color
        )

        # Highlight the selected threshold
        ax.axvline(
            SENSITIVITY_HIGHLIGHT,
            color="black",
            linestyle="--",
            linewidth=1.3,
            alpha=0.7
        )

        if SENSITIVITY_HIGHLIGHT in thresholds:

            idx = np.where(
                thresholds == SENSITIVITY_HIGHLIGHT
            )[0][0]

            ax.scatter(
                [SENSITIVITY_HIGHLIGHT],
                [values[idx]],
                s=110,
                color="crimson",
                edgecolor="black",
                zorder=5
            )

            ax.annotate(
                f"{values[idx]:.2f}%",
                xy=(
                    SENSITIVITY_HIGHLIGHT,
                    values[idx]
                ),
                xytext=(8, -22),
                textcoords="offset points",
                fontsize=11,
                fontweight="bold"
            )

        ax.set_xticks(thresholds)

        ax.set_xlabel(
            "Minimum Patch Size (pixels)",
            fontsize=12,
            fontweight="bold"
        )

        ax.set_ylabel(
            ylabel,
            fontsize=12,
            fontweight="bold"
        )

        ax.set_ylim(0, 105)

        ax.grid(
            alpha=0.25,
            linestyle="--"
        )

        ax.tick_params(labelsize=11)

    axes[0].set_title(
        "(a) Patch Detections",
        fontsize=14,
        fontweight="bold"
    )

    axes[1].set_title(
        "(b) Detected Patch Area",
        fontsize=14,
        fontweight="bold"
    )

    fig.tight_layout()

    outfile = os.path.join(
        PLOT_DIR,
        "Minimum_Patch_Size_Sensitivity.png"
    )

    fig.savefig(
        outfile,
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"[SAVE] {outfile}")
if __name__ == "__main__":

    if PLOT_GLOBAL:
        plot_global()

    if PLOT_MONTHLY:
        plot_monthly()

    if PLOT_FIGURE3:
        plot_figure3()

    if PLOT_COVERAGE:

        plot_monthly_ocean_coverage(
            monthly_counts=monthly_count,
            year_month_counts=year_month_count,
            year_month_pass_totals=year_month_pass_totals,
            years=years,
            lats=lats,
            lons=lons_wrapped,
            land_mask=land_mask,
            monthly_pass_totals=monthly_pass_totals,
            extent=IO_EXTENT,
            outfile=os.path.join(
                PLOT_DIR,
                "Monthly_Ocean_Coverage_AMSR2.png"
            )
        )
    if PLOT_PATCH_SENSITIVITY:
            plot_patch_size_sensitivity()
