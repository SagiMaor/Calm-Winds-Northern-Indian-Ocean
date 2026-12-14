import os
import warnings
import sqlite3
import pandas as pd
import numpy as np
import xarray as xr
import json
from datetime import datetime, timedelta

from scipy.ndimage import (
    label,
    binary_fill_holes,
    minimum_filter,
    maximum_filter,
    distance_transform_edt,
)

from scipy.spatial import cKDTree

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ============================================
# CONFIG
# ============================================

ERA5_ROOT = "/work/meteogroup/era5"

R_ROOT = "/work/meteogroup/era5_1h_2d"
LSM_PATH = "/work/meteogroup/era5/landseacover.nc"
PATCH_DB = "/home/sagim/PatchDatabase_AllPixels.sqlite"
OUT_FILE = "/home/sagim/Anomaly_Results_AllPixels.nc"
# PATCH_DB = "/home/sagim/PatchDatabase_Full_2ms.sqlite"
# OUT_FILE = "/home/sagim/Anomaly_Results_Full_2ms.nc"

REGION = "IO"  # GLOBAL/IO
# --------------------------------------------
# thresholds
# --------------------------------------------no r

THRESH_DAILY = 1

MIN_PIXELS = 1

RAIN_EPS = 1e-8

BUFFER_KM = 100.0

MAX_LAT = 60.0

# --------------------------------------------
# topology
# --------------------------------------------

USE_HOLE_ADMIT = True

USE_BRIDGING = True

HOLE_WIND_MAX_MS = 1

# --------------------------------------------
# time
# --------------------------------------------

HOURS = [0, 3, 6, 9, 12, 15, 18, 21]

FULL_START = datetime(1979, 4, 1)
# FULL_END = datetime(1979, 4, 3)

FULL_END = datetime(2025, 10, 31)

# --------------------------------------------
# radial settings
# --------------------------------------------


RADIAL_WINDOWS = {
    0: (0,5),
    50: (45, 55),
    100: (95, 105),
    150: (145, 155),
    200: (195, 205),
    250: (245, 255),
    300: (295, 305),
    350: (345, 355),
    400: (395, 405)
}
RADIAL_DISTANCES = sorted(RADIAL_WINDOWS.keys())
# ============================================
# VARIABLES
# ============================================

VARIABLES = [
    "sst",
    # "blh",
    "slhf",
    "sshf",
    "slp",
    "wind",
    # "d2m",
    # "t2m",
    # "omega850",
    "omega925",
    # "z850",
]


# ============================================
# PATHS
# ============================================

def era5_path(dt):
    return os.path.join(
        ERA5_ROOT,
        dt.strftime("%Y"),
        dt.strftime("%m"),
        f"B{dt.strftime('%Y%m%d')}_{dt.strftime('%H')}"
    )


def rain_path(dt):
    return os.path.join(
        R_ROOT,
        dt.strftime("%Y"),
        dt.strftime("%m"),
        f"R{dt.strftime('%Y%m%d')}_{dt.strftime('%H')}"
    )


def load_rain_and_slhf(dt):
    mats = []

    slhfs = []
    sshfs=[]

    for k in range(3):

        path = rain_path(
            dt - timedelta(hours=k)
        )

        if not os.path.exists(path):
            return None, None

        ds = xr.open_dataset(path)

        mats.append(
            ds["CP"].values.squeeze()
            +
            ds["LSP"].values.squeeze()
        )

        slhf_flux = (
                ds["SLHF"].values.squeeze()
                / (3600.0)
        )
        sshf_flux = (
                ds["SSHF"].values.squeeze()
                / (3600.0)
        )

        slhfs.append(
            slhf_flux
        )
        sshfs.append(
            sshf_flux
        )

        ds.close()

    tp3 = mats[0] + mats[1] + mats[2]

    rain_mask = (
            np.isfinite(tp3)
            &
            (tp3 <= RAIN_EPS)
    )

    slhf = np.nanmean(
        np.stack(slhfs),
        axis=0
    )

    sshf = np.nanmean(
        np.stack(sshfs),
        axis=0
    )

    return rain_mask, slhf, sshf


def sfc_path(dt):
    return os.path.join(
        R_ROOT,
        dt.strftime("%Y"),
        dt.strftime("%m"),
        f"SFC{dt.strftime('%Y%m%d')}_{dt.strftime('%H')}"
    )


def p_path(dt):
    return os.path.join(
        ERA5_ROOT,
        dt.strftime("%Y"),
        dt.strftime("%m"),
        f"P{dt.strftime('%Y%m%d')}_{dt.strftime('%H')}"
    )


def plev_path(dt):
    return os.path.join(
        "/work/meteogroup/era5/plev",
        dt.strftime("%Y"),
        dt.strftime("%m"),
        f"P{dt.strftime('%Y%m%d')}_{dt.strftime('%H')}"
    )


# ============================================
# HELPERS
# ============================================

def compute_speed(ds):
    if "u10" in ds:

        u = ds["u10"]
        v = ds["v10"]

    else:

        u = ds["U10M"]
        v = ds["V10M"]

    return np.sqrt(u ** 2 + v ** 2)


# ============================================
# AREA
# ============================================

def compute_cell_area(lat, lon):
    R = 6371.0

    lat_r = np.deg2rad(lat)

    dlat = np.abs(lat_r[1] - lat_r[0])

    dlon = np.deg2rad(np.abs(lon[1] - lon[0]))

    area_lat = (
            (R ** 2)
            * dlon
            * (
                    np.sin(lat_r + dlat / 2)
                    - np.sin(lat_r - dlat / 2)
            )
    )

    return np.abs(
        np.repeat(area_lat[:, None], len(lon), axis=1)
    )


# ============================================
# LAND
# ============================================

def wrap_lon(lon):
    return ((lon + 180) % 360) - 180


def load_lsm():
    ds = xr.open_dataset(LSM_PATH)

    da = list(ds.data_vars.values())[0]

    while da.ndim > 2:
        da = da.isel({da.dims[0]: 0})

    land = da.values > 0.5

    lat = ds.lat.values

    lon = ds.lon.values

    ds.close()

    return lat, lon, land


def compute_keep_mask(lat, lon, land):
    R = 6371.0

    lon_w = wrap_lon(lon)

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
        np.column_stack((x[land_idx], y[land_idx]))
    )

    pts = np.column_stack((x.ravel(), y.ravel()))

    dist, _ = tree.query(pts, k=1)

    dist = dist.reshape(lat2d.shape)

    return (~land) & (dist >= BUFFER_KM)


# ============================================
# TOPOLOGY
# ============================================

def admit_holes(labels, wind, valid):
    out = labels.copy()

    max_lab = int(labels.max())

    if max_lab == 0:
        return out

    for lab in range(1, max_lab + 1):

        patch = labels == lab

        if not np.any(patch):
            continue

        filled = binary_fill_holes(patch)

        holes = filled & (~patch)

        if not np.any(holes):
            continue

        admit = (
                holes
                & valid
                & np.isfinite(wind)
                & (wind < HOLE_WIND_MAX_MS)
        )

        out[admit] = lab

    return out


def minimal_bridge(labels, valid, wind):
    lbl = labels.copy()

    adm = (
            (lbl == 0)
            & valid
            & np.isfinite(wind)
            & (wind < HOLE_WIND_MAX_MS)
    )

    selem = np.ones((3, 3), dtype=bool)

    BIG = np.iinfo(np.int32).max

    min_n = minimum_filter(
        np.where(lbl > 0, lbl, BIG),
        footprint=selem,
        mode="constant",
        cval=BIG
    )

    max_n = maximum_filter(
        lbl,
        footprint=selem,
        mode="constant",
        cval=0
    )

    step1 = (
            adm
            & (min_n < BIG)
            & (max_n > 0)
            & (min_n != max_n)
    )

    single_adj = (
            adm
            & (~step1)
            & (max_n > 0)
            & (min_n == max_n)
    )

    id_one = np.where(single_adj, max_n, 0).astype(np.int32)

    nb_min = minimum_filter(
        np.where(id_one > 0, id_one, BIG),
        footprint=selem,
        mode="constant",
        cval=BIG
    )

    nb_max = maximum_filter(
        id_one,
        footprint=selem,
        mode="constant",
        cval=0
    )

    step2 = (
            single_adj
            & (
                    (nb_min != id_one)
                    | (nb_max != id_one)
            )
    )

    bridge = step1 | step2

    merged = (lbl > 0) | bridge

    out, _ = label(
        merged.astype(np.uint8),
        structure=np.ones((3, 3), np.uint8)
    )

    return out


def compute_patch_mean(field, rows, cols, area_2d):

    weights = area_2d[rows, cols]
    values = field[rows, cols]

    den = np.nansum(weights)

    if den <= 0:
        return np.nan

    return np.nansum(values * weights) / den
def compute_radial_anomalies(
        labels,
        patch_label,
        global_mask,
        field,
        area_2d,
        dlat_km,
        dlon_km,
        center_row,
        center_col,
        rows,
        cols):

    patch_mean = compute_patch_mean(
        field, rows, cols, area_2d
    )

    if not np.isfinite(patch_mean):
        return None

    directions = [
        (-1, 0), (-1, 1),
        (0, 1), (1, 1),
        (1, 0), (1, -1),
        (0, -1), (-1, -1)
    ]

    pix_km = 0.5 * (
        dlat_km + np.nanmean(dlon_km[rows, cols])
    )

    result = {}

    for target_km, (dmin, dmax) in RADIAL_WINDOWS.items():

        ray_values = []

        for dr, dc in directions:

            r = center_row
            c = center_col

            while True:
                rr = r + dr
                cc = c + dc

                if (
                    rr < 0 or rr >= labels.shape[0]
                    or cc < 0 or cc >= labels.shape[1]
                ):
                    break

                r, c = rr, cc

                if (
                        labels[r, c] != patch_label
                        or not global_mask[r, c]
                ):
                    break

            boundary_r, boundary_c = r, c
            vals = []

            for dist_km in np.arange(dmin, dmax + 1, 5):

                n_pix = int(round(dist_km / pix_km))

                sr = boundary_r + dr * n_pix
                sc = boundary_c + dc * n_pix

                if (
                    sr < 0 or sr >= field.shape[0]
                    or sc < 0 or sc >= field.shape[1]
                ):
                    continue

                window_pix = max(
                    1, int(round(5.0 / pix_km))
                )

                r0 = max(0, sr - window_pix)
                r1 = min(field.shape[0], sr + window_pix + 1)
                c0 = max(0, sc - window_pix)
                c1 = min(field.shape[1], sc + window_pix + 1)

                val = np.nanmean(field[r0:r1, c0:c1])

                if np.isfinite(val):
                    vals.append(val)

            if vals:
                ray_values.append(np.nanmean(vals))

        if ray_values:
            background = np.nanmean(ray_values)
            result[target_km] = patch_mean - background
        else:
            result[target_km] = np.nan

    return {
        "patch_mean": patch_mean,
        "radial": result
    }


def compute_internal_profile(
            patch_mask,
            fields,
            dlat_km,
            dlon_km,
            edt,
    ):

    pix_km = 0.5 * (
        dlat_km +
        np.nanmean(dlon_km[patch_mask])
    )

    max_level = int(np.floor(np.nanmax(edt)))

    profile = []

    for level in range(max_level + 1):

        mask = (
            patch_mask
            &
            (edt >= level)
            &
            (edt < level + 1)
        )

        if not np.any(mask):
            continue

        row = {
            "edt_level": level,
            "pixel_size_km": pix_km,
            "n_pixels": int(np.sum(mask)),
        }

        for var in VARIABLES:

            vals = fields[var][mask]

            row[var] = np.nanmean(vals)

        profile.append(row)
    return profile
# ============================================
# PATCH BUILDER
# ============================================
def compute_patch_geometry(local_mask, r0, c0):

    # One-cell zero border to define patch boundaries
    padded = np.pad(
        local_mask,
        1,
        mode="constant",
        constant_values=False
    )

    local_edt = distance_transform_edt(
        padded
    )[1:-1, 1:-1]

    center_local = np.unravel_index(
        np.argmax(local_edt),
        local_edt.shape
    )

    center_row = r0 + center_local[0]
    center_col = c0 + center_local[1]

    return center_row, center_col, local_edt
def build_patches(
        wind,
        fields,
        thresh,
        valid,
        area_2d,
        global_mask,
        dlat_km,
        dlon_km,
        lat,
        lon,
        current_time,
        next_patch_id):

    weak = (
        valid
        & np.isfinite(wind)
        & (wind < thresh)
    )

    labels, _ = label(weak)

    if USE_HOLE_ADMIT:
        labels = admit_holes(labels, wind, valid)

    if USE_BRIDGING:
        labels = minimal_bridge(labels, valid, wind)

    sizes = np.bincount(labels.ravel())

    keep = sizes >= MIN_PIXELS
    keep[0] = False

    # Extract eligible labeled pixels only once
    all_rows, all_cols = np.nonzero(
        (labels > 0) & global_mask
    )

    all_labels = labels[all_rows, all_cols]

    order = np.argsort(all_labels, kind="stable")

    all_rows = all_rows[order]
    all_cols = all_cols[order]
    all_labels = all_labels[order]

    unique_labels, starts, counts = np.unique(
        all_labels,
        return_index=True,
        return_counts=True
    )

    patches = []

    for patch_label, start, count in zip(
        unique_labels, starts, counts
    ):

        if not keep[patch_label]:
            continue

        rows = all_rows[start:start + count]
        cols = all_cols[start:start + count]

        n_pixels = len(rows)

        if n_pixels == 0:
            continue

        lat_center = np.mean(lat[rows])
        lon_center = np.mean(lon[cols])

        area = np.nansum(area_2d[rows, cols])

        # Local bounding box with a one-cell margin
        r0 = max(0, int(rows.min()) - 1)
        r1 = min(labels.shape[0], int(rows.max()) + 2)

        c0 = max(0, int(cols.min()) - 1)
        c1 = min(labels.shape[1], int(cols.max()) + 2)

        local_mask = np.zeros(
            (r1 - r0, c1 - c0),
            dtype=bool
        )

        local_mask[rows - r0, cols - c0] = True

        center_row, center_col, local_edt = (
            compute_patch_geometry(local_mask, r0, c0)
        )

        local_fields = {
            var: fields[var][r0:r1, c0:c1]
            for var in VARIABLES
        }

        internal_profile = compute_internal_profile(
            local_mask,
            local_fields,
            dlat_km,
            dlon_km[r0:r1, c0:c1],
            local_edt
        )

        patch_data = {}

        for var in VARIABLES:
            patch_data[var] = compute_radial_anomalies(
                labels,
                patch_label,
                global_mask,
                fields[var],
                area_2d,
                dlat_km,
                dlon_km,
                center_row,
                center_col,
                rows,
                cols
            )

        pixel_coords = np.column_stack((rows, cols))

        patch_record = {
            "patch_id": next_patch_id,
            "time": current_time,
            "year": current_time.year,
            "month": current_time.month,
            "day": current_time.day,
            "hour": current_time.hour,
            "lat": lat_center,
            "lon": lon_center,
            "area": area,
            "n_pixels": n_pixels,
            "internal_profile": internal_profile,
            "pixel_coords": pixel_coords
        }

        patch_record.update(patch_data)

        patches.append(patch_record)
        next_patch_id += 1

    return weak, patches, next_patch_id
# =====================================================
# MONTHLY SQLITE CHECKPOINTS
# =====================================================

def initialize_database(conn):

    conn.execute("""
        CREATE TABLE IF NOT EXISTS daily_metrics (
            date TEXT PRIMARY KEY,
            metrics_json TEXT NOT NULL
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS checkpoints (
            month TEXT PRIMARY KEY,
            last_date TEXT NOT NULL
        )
    """)

    conn.commit()

# =====================================================
# CONVERT VALUES TO SQLITE-COMPATIBLE TYPES
# =====================================================

def sqlite_value(value):

    if value is None:
        return None

    if isinstance(value, (pd.Timestamp, datetime, np.datetime64)):
        return pd.Timestamp(value).isoformat(sep=" ")

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return float(value)

    if isinstance(value, np.bool_):
        return int(value)

    if pd.isna(value):
        return None

    return value
def save_month(
        conn,
        patch_database,
        patch_internal_database,
        patch_pixel_database,
        times,
        metrics):

    if not times:
        return

    last_date = pd.Timestamp(times[-1]).strftime("%Y-%m-%d")
    month_key = last_date[:7]
    # Create patch tables on first use, without inserting data.
    for table, records in (
            ("patches", patch_database),
            ("patch_internal", patch_internal_database),
            ("patch_pixels", patch_pixel_database)
    ):
        if records:
            pd.DataFrame(records).head(0).to_sql(
                table,
                conn,
                if_exists="append",
                index=False
            )
    # Save everything as one SQLite transaction.
    conn.execute("BEGIN IMMEDIATE")

    try:

        for table, records in (
            ("patches", patch_database),
            ("patch_internal", patch_internal_database),
            ("patch_pixels", patch_pixel_database)
        ):

            if not records:
                continue

            df = pd.DataFrame(records)

            columns = list(df.columns)
            placeholders = ",".join("?" for _ in columns)

            sql = (
                f'INSERT INTO "{table}" ('
                + ",".join(f'"{c}"' for c in columns)
                + f") VALUES ({placeholders})"
            )

            conn.executemany(
                sql,
                (
                    tuple(sqlite_value(v) for v in row)
                    for row in df.itertuples(
                    index=False,
                    name=None
                )
                )
            )

        for i, date in enumerate(times):

            values = {}

            for key in metrics:

                value = metrics[key][i]

                if isinstance(value, (np.integer, int)):
                    values[key] = int(value)
                elif np.isfinite(value):
                    values[key] = float(value)
                else:
                    values[key] = None

            conn.execute(
                """
                INSERT INTO daily_metrics (date, metrics_json)
                VALUES (?, ?)
                """,
                (
                    pd.Timestamp(date).strftime("%Y-%m-%d"),
                    json.dumps(values)
                )
            )

        conn.execute(
            """
            INSERT INTO checkpoints (month, last_date)
            VALUES (?, ?)
            """,
            (month_key, last_date)
        )

        conn.commit()

    except Exception:
        conn.rollback()
        raise

    print(
        f"[CHECKPOINT] Saved through {last_date}",
        flush=True
    )
# ============================================
# MAIN
# ============================================

def run():
    conn = sqlite3.connect(PATCH_DB)

    initialize_database(conn)
    print("Loading masks...")

    lat, lon, land = load_lsm()

    keep_mask = compute_keep_mask(lat, lon, land)

    area_2d = compute_cell_area(lat, lon)

    lat2d = np.repeat(lat[:, None], len(lon), axis=1)

    lon2d = np.repeat(lon[None, :], len(lat), axis=0)

    dlat_km = np.abs(lat[1] - lat[0]) * 111.0

    dlon_km = (
            np.abs(lon[1] - lon[0])
            * 111.0
            * np.cos(np.deg2rad(lat2d))
    )

    # ========================================
    # REGION MASK
    # ========================================

    if REGION == "GLOBAL":

        global_mask = (
                (np.abs(lat2d) <= MAX_LAT)
                &
                keep_mask
        )

    elif REGION == "IO":

        IO_MASK = (

                (lat2d >= -15)
                &
                (lat2d <= 30)

                &
                (lon2d >= 20)
                &
                (lon2d <= 120)
        )

        global_mask = (
                (np.abs(lat2d) <= MAX_LAT)
                &
                keep_mask
                &
                IO_MASK
        )

    else:

        raise ValueError(
            f"Unknown REGION={REGION}"
        )
    # ========================================
    # STORAGE
    # ========================================

    times = []

    patch_database = []
    patch_internal_database = []
    patch_pixel_database = []
    next_patch_id = 1
    metrics = {}
    metrics["n_patches"] = []
    metrics["mean_patch_area"] = []
    metrics["median_patch_area"] = []
    metrics["max_patch_area"] = []
    metrics["total_patch_area"] = []
    metrics["std_patch_area"] = []

    for var in VARIABLES:

        for dist in RADIAL_DISTANCES:
            metrics[f"{var}_{dist}_aw"] = []
            metrics[f"{var}_{dist}_med"] = []
            metrics[f"{var}_{dist}_std"] = []
            metrics[f"{var}_{dist}_count"] = []

    # ========================================
    # LOOP
    # ========================================

    day = FULL_START

    last_checkpoint = conn.execute(
        """
        SELECT last_date
        FROM checkpoints
        ORDER BY last_date DESC
        LIMIT 1
        """
    ).fetchone()

    if last_checkpoint is not None:
        last_saved = datetime.strptime(
            last_checkpoint[0],
            "%Y-%m-%d"
        )

        day = last_saved + timedelta(days=1)

        print(
            f"[RESUME] Continuing from {day:%Y-%m-%d}",
            flush=True
        )

        max_id = conn.execute(
            "SELECT MAX(patch_id) FROM patches"
        ).fetchone()[0]

        next_patch_id = (
            int(max_id) + 1
            if max_id is not None
            else 1
        )

    while day <= FULL_END:

        print("Processing:", day)

        daily_patch_values = {

            var: {
                dist: []
                for dist in RADIAL_DISTANCES
            }

            for var in VARIABLES

        }

        daily_patch_areas = []
        n_hourly_patches = 0

        # ------------------------------------
        # LOAD
        # ------------------------------------

        for h in HOURS:

            dt = day.replace(hour=h)

            path = era5_path(dt)

            if not os.path.exists(path):
                continue

            # -----------------------------------------
            # B FILE
            # -----------------------------------------

            ds_b = xr.open_dataset(path)

            wind = compute_speed(ds_b).values.squeeze()

            temp = ds_b["SSTK"].values.squeeze()

            blh = ds_b["BLH"].values.squeeze()

            ds_b.close()

            # -----------------------------------------
            # SFC FILE
            # -----------------------------------------

            sfc = xr.open_dataset(
                sfc_path(dt)
            )

            d2m = sfc["D2M"].values.squeeze()
            t2m = sfc["T2M"].values.squeeze()
            slp = sfc["SLP"].values.squeeze()
            slp[(slp < 700) | (slp > 2000)] = np.nan

            sfc.close()

            # -----------------------------------------
            # PLEV FILE
            # -----------------------------------------

            plev = xr.open_dataset(
                plev_path(dt),
                decode_times=False
            )

            omega850 = (
                plev["OMEGA"]
                .sel(lev=850, method="nearest")
                .values
                .squeeze()
            )

            omega925 = (
                plev["OMEGA"]
                .sel(lev=925, method="nearest")
                .values
                .squeeze()
            )
            z850 = (
                plev["Z"]
                .sel(lev=850, method="nearest")
                .values
                .squeeze()
            )

            omega850[np.abs(omega850) > 100] = np.nan
            omega925[np.abs(omega925) > 100] = np.nan
            z850[(z850 < 900) | (z850 > 2500)] = np.nan

            plev.close()

            rain, slhf, sshf = load_rain_and_slhf(dt)

            if rain is None:
                continue

            fields = {}

            fields["sst"] = temp
            fields["blh"] = blh
            fields["slhf"] = slhf
            fields["sshf"] = sshf
            fields["slp"] = slp
            fields["wind"] = wind
            fields["d2m"] = d2m
            fields["t2m"] = t2m
            fields["omega850"] = omega850
            fields["omega925"] = omega925
            fields["z850"] = z850

            valid_hour = (
                    np.isfinite(wind)
                    &
                    np.isfinite(temp)
                    &
                    np.isfinite(blh)
                    &
                    np.isfinite(slhf)
                    &
                    np.isfinite(sshf)
                    &
                    np.isfinite(slp)
                    &
                    np.isfinite(wind)
                    &
                    np.isfinite(d2m)
                    &
                    np.isfinite(t2m)
                    &
                    np.isfinite(omega850)
                    &
                    np.isfinite(omega925)
                    &
                    rain
                    &
                    global_mask
            )
            weak, patches, next_patch_id = build_patches(
                wind,
                fields,
                THRESH_DAILY,
                valid_hour,
                area_2d,
                global_mask,
                dlat_km,
                dlon_km,
                lat,
                lon,
                dt,
                next_patch_id,
            )
            n_hourly_patches += len(patches)
            for p in patches:
                for row in p["internal_profile"]:

                    rec = {

                        "patch_id": p["patch_id"],
                        "time": p["time"],
                        "lat": p["lat"],
                        "lon": p["lon"],
                        "area": p["area"],

                        "edt_level": row["edt_level"],
                        "pixel_size_km": row["pixel_size_km"],
                        "n_pixels": row["n_pixels"],
                    }

                    for var in VARIABLES:
                        rec[var] = row[var]

                    patch_internal_database.append(rec)

                for r, c in p["pixel_coords"]:
                    patch_pixel_database.append({

                        "patch_id": p["patch_id"],

                        "row": int(r),

                        "col": int(c),

                    })
                record = {
                    "patch_id": p["patch_id"],
                    "time": p["time"],
                    "lat": p["lat"],
                    "lon": p["lon"],
                    "area": p["area"],
                    "n_pixels": p["n_pixels"],
                }
                for var in VARIABLES:

                    record[f"{var}_patch"] = p[var]["patch_mean"]

                    for dist in RADIAL_DISTANCES:
                        record[f"{var}_{dist}"] = (
                            p[var]["radial"][dist]
                        )
                patch_database.append(record)

                daily_patch_areas.append(
                    p["area"]
                )

                for var in VARIABLES:

                    if p[var] is None:
                        continue

                    for dist in RADIAL_DISTANCES:
                        daily_patch_values[var][dist].append(
                            (
                                p[var]["radial"][dist],
                                p["area"]
                            )
                        )

        if n_hourly_patches == 0:

            for k in metrics:
                if k.endswith("_count"):
                    metrics[k].append(0)
                else:
                    metrics[k].append(np.nan)

            times.append(np.datetime64(day))

            next_day = day + timedelta(days=1)

            if (
                    next_day.month != day.month
                    or next_day.year != day.year
                    or next_day > FULL_END
            ):

                save_month(
                    conn,
                    patch_database,
                    patch_internal_database,
                    patch_pixel_database,
                    times,
                    metrics
                )

                patch_database.clear()
                patch_internal_database.clear()
                patch_pixel_database.clear()
                times.clear()

                for key in metrics:
                    metrics[key].clear()

            day = next_day

            continue
        # ====================================
        # AREA-WEIGHTED HELPERS
        # ====================================
        areas = np.array(
            daily_patch_areas
        )
        if len(areas) > 0:

            mean_area = np.nanmean(areas)

            std_area = np.nanstd(areas)

            median_area = np.nanmedian(areas)

            max_area = np.nanmax(areas)

            total_area = np.nansum(areas)

            n_patches = len(areas)

        else:

            mean_area = np.nan

            std_area = np.nan

            median_area = np.nan

            max_area = np.nan

            total_area = np.nan

            n_patches = 0
        for var in VARIABLES:

            for dist in RADIAL_DISTANCES:
                pairs = daily_patch_values[var][dist]

                if len(pairs) == 0:
                    metrics[f"{var}_{dist}_aw"].append(np.nan)
                    metrics[f"{var}_{dist}_med"].append(np.nan)
                    metrics[f"{var}_{dist}_std"].append(np.nan)
                    metrics[f"{var}_{dist}_count"].append(0)

                    continue

                vals = np.array([p[0] for p in pairs])
                areas = np.array([p[1] for p in pairs])

                good = np.isfinite(vals)
                count = np.sum(good)

                if count > 1:
                    std = np.nanstd(vals[good])
                elif count == 1:
                    std = 0.0
                else:
                    std = np.nan

                if np.any(good):

                    aw = (
                            np.nansum(
                                vals[good] * areas[good]
                            )
                            /
                            np.nansum(
                                areas[good]
                            )
                    )

                else:

                    aw = np.nan

                metrics[f"{var}_{dist}_aw"].append(aw)

                metrics[f"{var}_{dist}_med"].append(np.nanmedian(vals))
                metrics[f"{var}_{dist}_std"].append(std)
                metrics[f"{var}_{dist}_count"].append(count)
        metrics["n_patches"].append(
            n_patches
        )

        metrics["mean_patch_area"].append(
            mean_area
        )

        metrics["median_patch_area"].append(
            median_area
        )

        metrics["std_patch_area"].append(std_area)

        metrics["max_patch_area"].append(
            max_area
        )

        metrics["total_patch_area"].append(
            total_area
        )
        times.append(np.datetime64(day))

        next_day = day + timedelta(days=1)

        if (
                next_day.month != day.month
                or next_day.year != day.year
                or next_day > FULL_END
        ):

            save_month(
                conn,
                patch_database,
                patch_internal_database,
                patch_pixel_database,
                times,
                metrics
            )

            patch_database.clear()
            patch_internal_database.clear()
            patch_pixel_database.clear()
            times.clear()

            for key in metrics:
                metrics[key].clear()

        day = next_day


    # ========================================
    # FINAL NETCDF FROM SAVED DAILY METRICS
    # ========================================

    print("Creating final NetCDF...", flush=True)

    daily_df = pd.read_sql_query(
        """
        SELECT date, metrics_json
        FROM daily_metrics
        ORDER BY date
        """,
        conn
    )

    if daily_df.empty:
        raise ValueError("No saved daily metrics found.")

    records = [
        json.loads(value)
        for value in daily_df["metrics_json"]
    ]

    metrics_df = pd.DataFrame(records)

    ds = xr.Dataset(
        coords={
            "time": pd.to_datetime(
                daily_df["date"]
            ).to_numpy()
        }
    )

    for name in metrics_df.columns:
        ds[name] = (
            ("time",),
            pd.to_numeric(
                metrics_df[name],
                errors="coerce"
            ).to_numpy(dtype=float)
        )

    encoding = {
        name: {
            "zlib": True,
            "complevel": 5,
            "shuffle": True
        }
        for name in ds.data_vars
    }

    ds.to_netcdf(
        OUT_FILE,
        encoding=encoding
    )

    conn.close()

    print("DONE:", OUT_FILE, flush=True)


# ============================================
# ENTRY
# ============================================

if __name__ == "__main__":
    run()
