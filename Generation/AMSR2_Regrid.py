"""AMSR2 Option A validation input: quality-control 0.25-degree observations,
average valid LF/MF wind speeds onto a common 0.5-degree grid, then classify calm.
Day (pass=1) and night (pass=2) remain separate. No CLW filter.
"""
import os
import glob
from datetime import datetime, timedelta
import numpy as np
import xarray as xr
from scipy.spatial import cKDTree

AMSR_ROOT = r"C:\Users\sagim\Weizmann Institute Dropbox\Sagi Maor\AMSR2"
OUT_FILE = r"C:\Users\sagim\Weizmann Institute Dropbox\Sagi Maor\0Wind\SavedData\AMSR2_Regrid.nc"
START_DATE = (2012, 7, 3)
END_DATE = (2023, 12, 31)
TEST_MODE = False
TEST_MAX_DAYS = 10
LF_THRESHOLD = 1.0
MF_THRESHOLD = 1.5
MAX_LF_MF_DIFFERENCE = 0.5
COAST_BUFFER_KM = 100.0
LAT_CENTERS = np.arange(-15.0, 25.0 + 0.25, 0.5)
LON_CENTERS = np.arange(40.0, 100.0 + 0.25, 0.5)
PASS_MAP = ((1, "day"), (2, "night"))


def source_file(day):
    ymd = day.strftime('%Y-%m-%d')
    year = day.strftime('%Y')
    matches = []
    for sep in ('_', '-'):
        matches.extend(glob.glob(os.path.join(
            AMSR_ROOT, year, f'RSS_AMSR2_ocean_L3_daily{sep}{ymd}_v*.nc')))
    return sorted(matches)[-1] if matches else None


def select_pass(ds, name, value, required=True):
    if name not in ds:
        if required:
            raise KeyError(f'Missing required AMSR2 variable: {name}')
        return None
    da = ds[name]
    if 'pass' in da.dims:
        if 'pass' not in da.coords:
            raise ValueError('Cannot identify AMSR2 pass: missing pass coordinate')
        da = da.sel({'pass': value})
    return np.asarray(da.squeeze().values)


def coast_distance_mask(lat, lon, land, buffer_km):
    """Nearest land-cell center using 3D spherical chord distance."""
    latr = np.deg2rad(lat)
    lonr = np.deg2rad(lon % 360)
    clat = np.cos(latr)[:, None]
    x = clat * np.cos(lonr)[None, :]
    y = clat * np.sin(lonr)[None, :]
    z = np.broadcast_to(np.sin(latr)[:, None], land.shape)
    xyz = np.stack((x, y, z), axis=-1).reshape(-1, 3)
    if not np.any(land):
        raise ValueError('No land cells in source mask; cannot compute coast buffer')
    tree = cKDTree(xyz[land.ravel()])
    chord, _ = tree.query(xyz, k=1)
    distance_km = 2 * 6371.0 * np.arcsin(np.clip(chord / 2, 0, 1))
    return (~land) & (distance_km.reshape(land.shape) >= buffer_km)


def aggregate_mean(values, valid, lat_idx, lon_idx, shape):
    """Exact pooled mean of all valid source pixels in each 0.5-degree cell."""
    chosen = valid & (lat_idx[:, None] >= 0) & (lon_idx[None, :] >= 0)
    rows, cols = np.nonzero(chosen)
    flat = lat_idx[rows] * shape[1] + lon_idx[cols]
    counts = np.bincount(flat, minlength=shape[0] * shape[1]).reshape(shape)
    sums = np.bincount(flat, weights=values[rows, cols],
                       minlength=shape[0] * shape[1]).reshape(shape)
    means = np.full(shape, np.nan, dtype=np.float32)
    np.divide(sums, counts, out=means, where=counts > 0)
    return means, counts.astype(np.int16)


def main():
    first = datetime(*START_DATE)
    last = datetime(*END_DATE)
    if first > last:
        raise ValueError('START_DATE is later than END_DATE')
    records = {name: [] for name in ('wind_speed', 'wind_speed_MF', 'calm_pixel', 'valid_count')}
    dates = []
    processed = 0
    skipped = 0
    grid = None
    day = first
    shape = (len(LAT_CENTERS), len(LON_CENTERS))
    while day <= last:
        path = source_file(day)
        if path is None:
            skipped += 1
            print(f'[MISSING] {day:%Y-%m-%d}')
            day += timedelta(days=1)
            continue
        with xr.open_dataset(path) as ds:
            lat = np.asarray(ds['lat'].values, dtype=float)
            lon = np.asarray(ds['lon'].values, dtype=float) % 360
            if grid is None:
                grid = (lat.copy(), lon.copy())
                # Nearest 0.5-degree center; include source centers within +/-0.25 degree.
                ilat = np.rint((lat - LAT_CENTERS[0]) / 0.5).astype(int)
                ilon = np.rint((lon - LON_CENTERS[0]) / 0.5).astype(int)
                ilat[(ilat < 0) | (ilat >= shape[0]) | (np.abs(lat - (LAT_CENTERS[0] + 0.5 * ilat)) > 0.250001)] = -1
                ilon[(ilon < 0) | (ilon >= shape[1]) | (np.abs(lon - (LON_CENTERS[0] + 0.5 * ilon)) > 0.250001)] = -1
                print('Source grid:', len(lat), 'x', len(lon), 'Target grid:', shape)
                print('Source pass values:', ds['wind_speed_LF']['pass'].values)
                if set(map(int, ds['wind_speed_LF']['pass'].values)) != {1, 2}:
                    raise ValueError('Unexpected pass values; verify day/night convention')
            elif not (np.array_equal(lat, grid[0]) and np.array_equal(lon, grid[1])):
                raise ValueError(f'Source grid changed on {day:%Y-%m-%d}')
            day_fields = {key: [] for key in records}
            for pass_id, label in PASS_MAP:
                lf = select_pass(ds, 'wind_speed_LF', pass_id)
                mf = select_pass(ds, 'wind_speed_MF', pass_id)
                rain = select_pass(ds, 'rain_rate', pass_id)
                land = select_pass(ds, 'land_mask', pass_id)
                ice = select_pass(ds, 'sea_ice_mask', pass_id)
                noobs = select_pass(ds, 'noobs_mask', pass_id)
                coast = select_pass(ds, 'coast_mask', pass_id, required=False)
                if not all(a.shape == lf.shape for a in (mf, rain, land, ice, noobs)):
                    raise ValueError('Inconsistent source variable shapes')
                # Use full global land mask before restricting to study domain.
                far_from_land = coast_distance_mask(lat, lon, land == 1, COAST_BUFFER_KM)
                valid = (np.isfinite(lf) & np.isfinite(mf) & np.isfinite(rain)
                         & (rain == 0) & (land == 0) & (ice == 0)
                         & (noobs == 0) & far_from_land)
                if coast is not None:
                    valid &= (coast == 0)
                lf05, n05 = aggregate_mean(lf, valid, ilat, ilon, shape)
                mf05, nmf = aggregate_mean(mf, valid, ilat, ilon, shape)
                if not np.array_equal(n05, nmf):
                    raise AssertionError('LF and MF valid counts differ')
                calm = ((n05 > 0) & (lf05 < LF_THRESHOLD)
                        & (mf05 < MF_THRESHOLD)
                        & (np.abs(lf05 - mf05) <= MAX_LF_MF_DIFFERENCE))
                day_fields['wind_speed'].append(lf05)
                day_fields['wind_speed_MF'].append(mf05)
                day_fields['calm_pixel'].append(calm.astype(np.int8))
                day_fields['valid_count'].append(n05)
                print(f'[OK] {day:%Y-%m-%d} {label}: valid={np.count_nonzero(n05):,}, calm={np.count_nonzero(calm):,}')
            for key in records:
                records[key].append(np.stack(day_fields[key], axis=0))
            dates.append(np.datetime64(day.date()))
            processed += 1
        if TEST_MODE and processed >= TEST_MAX_DAYS:
            break
        day += timedelta(days=1)
    if not dates:
        raise RuntimeError('No AMSR2 days processed')
    ds_out = xr.Dataset(
        {key: (('time', 'pass', 'lat', 'lon'), np.stack(records[key])) for key in records},
        coords={'time': dates, 'pass': ['day', 'night'], 'lat': LAT_CENTERS, 'lon': LON_CENTERS},
        attrs={'method': 'Option A: source QC -> 0.5-degree mean winds -> calm classification',
               'source': 'RSS AMSR2 L3 daily', 'coast_buffer_km': COAST_BUFFER_KM,
               'notes': 'No CLW filter. calm_pixel=0 with valid_count=0 means missing, not non-calm.'}
    )
    ds_out['wind_speed'].attrs['units'] = 'm s-1'
    ds_out['wind_speed_MF'].attrs['units'] = 'm s-1'
    ds_out['calm_pixel'].attrs['description'] = 'Binary calm classification, valid only where valid_count>0'
    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
    ds_out.to_netcdf(OUT_FILE, encoding={
        key: {'zlib': True, 'complevel': 4} for key in records})
    print(f'DONE: {processed} days, {skipped} missing. Saved: {OUT_FILE}')


if __name__ == '__main__':
    main()
