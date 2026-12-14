"""ERA5 SLP and 10-m wind climatology, 1979-04 through 2025-10.

Reads each 3-hourly SFC/B pair once. Saves:
  - 12 calendar-month climatological SLP, U10, V10 fields (observation-weighted)
  - year-month mean SLP, U10, V10, and instantaneous wind SPEED fields
  - valid sample counts and completeness diagnostics

No spatial averaging, ocean masking, interannual STD, or plotting is performed.
Those operations belong in the subsequent plotting/analysis script.
"""

import calendar
import os
from datetime import datetime

import numpy as np
import xarray as xr

# ========================= CONFIG =========================
BASE_2D = "/work/meteogroup/era5_1h_2d"
BASE_B = "/work/meteogroup/era5"
NETCDF_FILE = "/home/sagim/SLP_Climatology_Final.nc"

START = (1979, 4)
END = (2025, 10)
HOURS = ("00", "03", "06", "09", "12", "15", "18", "21")
LAT_MIN, LAT_MAX = -15.0, 30.0
LON_MIN, LON_MAX = 40.0, 110.0

# If any input is absent or unreadable, stop rather than silently biasing a mean.
STRICT_COMPLETE = True


def month_iterator(start, end):
    y, m = start
    while (y, m) <= end:
        yield y, m
        m += 1
        if m == 13:
            y, m = y + 1, 1


def subset_field(ds, name):
    if name not in ds:
        raise KeyError(f"Missing variable {name}")
    da = ds[name].squeeze(drop=True)
    if set(da.dims) != {"lat", "lon"}:
        raise ValueError(f"Unexpected dimensions for {name}: {da.dims}")
    da = da.assign_coords(lon=da.lon % 360).sortby("lon").sortby("lat")
    da = da.sel(lat=slice(LAT_MIN, LAT_MAX), lon=slice(LON_MIN, LON_MAX))
    if da.size == 0:
        raise ValueError(f"Empty spatial subset for {name}")
    return da


def safe_mean(total, count):
    return np.divide(total, count, out=np.full(total.shape, np.nan), where=count > 0)


def main():
    if START > END:
        raise ValueError("START must not be after END")

    variable_names = ("SLP", "U10", "V10", "WindSpeed")
    all_months = list(month_iterator(START, END))
    years = []
    months = []
    year_month_means = {name: [] for name in variable_names}
    year_month_counts = {name: [] for name in variable_names}
    snapshot_counts = []
    expected_counts = []
    failures = []
    monthly_sums = {name: None for name in ("SLP", "U10", "V10")}
    monthly_counts = {name: None for name in ("SLP", "U10", "V10")}
    grid_lat = grid_lon = None

    for year, month in all_months:
        expected = calendar.monthrange(year, month)[1] * len(HOURS)
        processed = 0
        sums = None
        counts = None

        for day in range(1, calendar.monthrange(year, month)[1] + 1):
            stamp = f"{year}{month:02d}{day:02d}"
            for hour in HOURS:
                sfc_path = f"{BASE_2D}/{year}/{month:02d}/SFC{stamp}_{hour}"
                b_path = f"{BASE_B}/{year}/{month:02d}/B{stamp}_{hour}"
                if not os.path.isfile(sfc_path) or not os.path.isfile(b_path):
                    failures.append((stamp, hour, "missing file"))
                    if STRICT_COMPLETE:
                        raise FileNotFoundError(f"Missing SFC/B pair: {sfc_path}, {b_path}")
                    continue

                try:
                    with xr.open_dataset(sfc_path, decode_times=False) as sfc, \
                         xr.open_dataset(b_path, decode_times=False) as b:
                        slp_da = subset_field(sfc, "SLP")
                        u_da = subset_field(b, "U10M")
                        v_da = subset_field(b, "V10M")
                        current_lat = slp_da.lat.values
                        current_lon = slp_da.lon.values
                        if not (np.array_equal(u_da.lat.values, current_lat)
                                and np.array_equal(v_da.lat.values, current_lat)
                                and np.array_equal(u_da.lon.values, current_lon)
                                and np.array_equal(v_da.lon.values, current_lon)):
                            raise ValueError("Wind and SLP grids do not match")
                        if grid_lat is None:
                            grid_lat, grid_lon = current_lat.copy(), current_lon.copy()
                        elif not (np.array_equal(grid_lat, current_lat)
                                  and np.array_equal(grid_lon, current_lon)):
                            raise ValueError("Grid changed between snapshots")
                        slp = np.asarray(slp_da.values, dtype=np.float64)
                        u = np.asarray(u_da.values, dtype=np.float64)
                        v = np.asarray(v_da.values, dtype=np.float64)

                    slp[~np.isfinite(slp) | (np.abs(slp) > 2000)] = np.nan
                    u[~np.isfinite(u) | (np.abs(u) > 300)] = np.nan
                    v[~np.isfinite(v) | (np.abs(v) > 300)] = np.nan
                    speed = np.hypot(u, v)
                    fields = {"SLP": slp, "U10": u, "V10": v, "WindSpeed": speed}
                    if sums is None:
                        sums = {name: np.zeros(slp.shape, dtype=np.float64) for name in variable_names}
                        counts = {name: np.zeros(slp.shape, dtype=np.int32) for name in variable_names}
                    for name, field in fields.items():
                        valid = np.isfinite(field)
                        sums[name][valid] += field[valid]
                        counts[name][valid] += 1
                    processed += 1
                except Exception as exc:
                    failures.append((stamp, hour, str(exc)))
                    if STRICT_COMPLETE:
                        raise RuntimeError(f"Failed reading {stamp}_{hour}: {exc}") from exc

        if sums is None:
            raise RuntimeError(f"No valid observations for {year}-{month:02d}")
        if STRICT_COMPLETE and processed != expected:
            raise RuntimeError(f"Incomplete {year}-{month:02d}: {processed}/{expected}")

        for name in variable_names:
            year_month_means[name].append(safe_mean(sums[name], counts[name]).astype(np.float32))
            year_month_counts[name].append(counts[name].copy())

        for name in ("SLP", "U10", "V10"):
            if monthly_sums[name] is None:
                monthly_sums[name] = [np.zeros_like(sums[name]) for _ in range(12)]
                monthly_counts[name] = [np.zeros_like(counts[name], dtype=np.int64) for _ in range(12)]
            monthly_sums[name][month - 1] += sums[name]
            monthly_counts[name][month - 1] += counts[name]

        years.append(year)
        months.append(month)
        snapshot_counts.append(processed)
        expected_counts.append(expected)
        print(f"[OK] {year}-{month:02d}: {processed}/{expected} snapshots", flush=True)

    coords = {
        "month": np.arange(1, 13, dtype=np.int8),
        "year_month": np.arange(len(years), dtype=np.int32),
        "lat": grid_lat,
        "lon": grid_lon,
    }
    ds = xr.Dataset(coords=coords)
    for name in ("SLP", "U10", "V10"):
        clim = np.stack([safe_mean(s, c) for s, c in zip(monthly_sums[name], monthly_counts[name])])
        ds[f"{name}_mean"] = (("month", "lat", "lon"), clim.astype(np.float32))
        ds[f"{name}_mean"].attrs["units"] = "hPa" if name == "SLP" else "m s-1"
    # Preserve original derived field for compatibility with earlier analysis.
    ds["SLP_anomaly"] = ds["SLP_mean"] - 1013.0
    ds["SLP_anomaly"].attrs.update(units="hPa", description="SLP minus 1013 hPa")

    for name in variable_names:
        ds[f"{name}_year_month"] = (
            ("year_month", "lat", "lon"), np.stack(year_month_means[name])
        )
        ds[f"{name}_year_month"].attrs["units"] = "hPa" if name == "SLP" else "m s-1"
        ds[f"{name}_valid_count"] = (
            ("year_month", "lat", "lon"), np.stack(year_month_counts[name])
        )

    ds["year"] = ("year_month", np.asarray(years, dtype=np.int16))
    ds["calendar_month"] = ("year_month", np.asarray(months, dtype=np.int8))
    ds["processed_snapshots"] = ("year_month", np.asarray(snapshot_counts, dtype=np.int16))
    ds["expected_snapshots"] = ("year_month", np.asarray(expected_counts, dtype=np.int16))
    ds.attrs.update(
        period=f"{START[0]}-{START[1]:02d} to {END[0]}-{END[1]:02d}",
        sampling="3-hourly UTC",
        domain="15S-30N, 40E-110E",
        methodology="Instantaneous wind speed calculated before temporal averaging; spatial means and STD deferred",
        skipped_files=str(len(failures)),
    )
    encoding = {name: {"zlib": True, "complevel": 3} for name in ds.data_vars}
    os.makedirs(os.path.dirname(NETCDF_FILE), exist_ok=True)
    tmp = NETCDF_FILE + ".tmp.nc"
    try:
        ds.to_netcdf(tmp, encoding=encoding)
        os.replace(tmp, NETCDF_FILE)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    print(f"[SAVE] {NETCDF_FILE}")
    print(f"Year-months: {len(years)}; snapshots: {sum(snapshot_counts):,}; failures: {len(failures)}")


if __name__ == "__main__":
    main()
