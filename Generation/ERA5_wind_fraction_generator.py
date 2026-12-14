#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ERA5 weak-wind area fractions, global and Indian Ocean, 1979-2025.

At each 3-hourly instant, compute area fractions with U <= 1, 2, 3 m/s,
for all valid ocean pixels and for rain-free valid ocean pixels separately.
The rain-free test follows the supplied script: CP+LSP summed over the
current hour and two preceding hourly R files, exactly zero (m).

Outputs one restartable NetCDF file per month; no plotting or trend fitting.
Run on the ERA5 storage system. Inspect and validate the sample output first.
"""

from __future__ import annotations

import calendar
import logging
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.spatial import cKDTree

ERA5_ROOT = Path('/work/meteogroup/era5')
RAIN_ROOT = Path('/work/meteogroup/era5_1h_2d')
LSM_PATH = Path('/work/meteogroup/era5/landseacover.nc')
OUTPUT_DIR = Path('/home/sagim/ERA5_WeakWind_3hourly')

# EDIT THESE SETTINGS BEFORE RUNNING
START_DATE = datetime(1979, 1, 1)
END_DATE = datetime(2025, 12, 31)
OVERWRITE = False  # True to recompute existing monthly output files
HOURS = range(0, 24, 3)
THRESHOLDS = np.array([1., 2., 3.], dtype=np.float32)
RAIN_EPS = 0.0
BUFFER_KM = 100.
MAX_LAT = 60.
EARTH_RADIUS_KM = 6371.0
REGIONS = ('global', 'indian')
CONDITIONS = ('all', 'rainfree')


def data_path(root: Path, prefix: str, dt: datetime) -> Path:
    return root / dt.strftime('%Y') / dt.strftime('%m') / f'{prefix}{dt:%Y%m%d_%H}'


def latlon_names(da):
    lat = next((x for x in ('latitude', 'lat') if x in da.dims), None)
    lon = next((x for x in ('longitude', 'lon') if x in da.dims), None)
    if lat is None or lon is None:
        raise ValueError(f'Expected latitude/longitude dimensions; found {da.dims}')
    return lat, lon


def as_grid(da, ref_lat, ref_lon, label):
    """Require matching coordinates; never silently reshape/regrid data."""
    la, lo = latlon_names(da)
    for d in da.dims:
        if d not in (la, lo):
            if da.sizes[d] != 1:
                raise ValueError(f'{label}: unexpected non-singleton dimension {d}')
            da = da.isel({d: 0})
    da = da.transpose(la, lo)
    lat = np.asarray(da[la].values)
    lon = np.asarray(da[lo].values)
    if (lat.shape != ref_lat.shape or lon.shape != ref_lon.shape or
            not np.allclose(lat, ref_lat, atol=1e-6, rtol=0) or
            not np.allclose(np.mod(lon, 360), np.mod(ref_lon, 360), atol=1e-6, rtol=0)):
        raise ValueError(f'{label}: grid coordinates differ from land mask')
    return np.asarray(da.values, dtype=np.float32)


def load_land():
    with xr.open_dataset(LSM_PATH) as ds:
        key = 'lsm' if 'lsm' in ds else next(iter(ds.data_vars))
        da = ds[key]
        la, lo = latlon_names(da)
        for d in da.dims:
            if d not in (la, lo):
                if da.sizes[d] != 1:
                    raise ValueError(f'Land mask dimension {d} is not singleton')
                da = da.isel({d: 0})
        da = da.transpose(la, lo)
        lat = np.asarray(da[la].values, dtype=np.float64)
        lon = np.asarray(da[lo].values, dtype=np.float64)
        land_fraction = np.asarray(da.values, dtype=np.float32)
    if not np.isfinite(land_fraction).all():
        raise ValueError('Land mask contains nonfinite values')
    return lat, lon, land_fraction >= 0.5


def xyz(lat_deg, lon_deg):
    lat = np.deg2rad(lat_deg)
    lon = np.deg2rad(lon_deg)
    c = np.cos(lat)
    return np.column_stack((c * np.cos(lon), c * np.sin(lon), np.sin(lat)))


def build_masks_and_area(lat, lon, land):
    if lat.size < 2 or lon.size < 2:
        raise ValueError('Grid must have at least two latitude and longitude points')
    if not np.allclose(np.abs(np.diff(lat)), np.abs(lat[1]-lat[0]), rtol=1e-4):
        raise ValueError('Latitude grid is not regularly spaced')
    if not np.allclose(np.abs(np.diff(lon)), np.abs(lon[1]-lon[0]), rtol=1e-4):
        raise ValueError('Longitude grid is not regularly spaced')
    dlat = np.deg2rad(abs(lat[1]-lat[0]))
    dlon = np.deg2rad(abs(lon[1]-lon[0]))
    latr = np.deg2rad(lat)
    upper = np.minimum(latr + dlat/2, np.pi/2)
    lower = np.maximum(latr - dlat/2, -np.pi/2)
    area_row = (EARTH_RADIUS_KM**2 * dlon * (np.sin(upper)-np.sin(lower)))
    area = np.broadcast_to(area_row[:, None], land.shape)

    # Chord distance in unit-sphere 3D avoids longitude-seam and polar artifacts.
    yy, xx = np.meshgrid(lat, lon, indexing='ij')
    land_xyz = xyz(yy[land], xx[land])
    if len(land_xyz) == 0:
        raise ValueError('No land points available for coastal-distance calculation')
    tree = cKDTree(land_xyz)
    max_chord = 2 * np.sin(BUFFER_KM / (2 * EARTH_RADIUS_KM))
    near_land = np.empty(land.size, dtype=bool)
    flat_lat, flat_lon = yy.ravel(), xx.ravel()
    chunk = 100_000
    for start in range(0, land.size, chunk):
        stop = min(start+chunk, land.size)
        distance, _ = tree.query(xyz(flat_lat[start:stop], flat_lon[start:stop]),
                                 k=1, distance_upper_bound=max_chord, workers=1)
        near_land[start:stop] = np.isfinite(distance)
    keep = (~land) & (~near_land.reshape(land.shape)) & (np.abs(yy) <= MAX_LAT)
    wrapped_lon = (xx + 180) % 360 - 180
    indian = keep & (yy >= -15) & (yy <= 25) & (wrapped_lon >= 40) & (wrapped_lon <= 100)
    masks = {'global': keep, 'indian': indian}
    for name, mask in masks.items():
        logging.info('%s: %d eligible pixels, %.1f million km2',
                     name, mask.sum(), area[mask].sum()/1e6)
        if not mask.any():
            raise ValueError(f'Empty region: {name}')
    return masks, area


def load_wind(dt, lat, lon):
    path = data_path(ERA5_ROOT, 'B', dt)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    with xr.open_dataset(path) as ds:
        uk, vk = ('u10', 'v10') if 'u10' in ds else ('U10M', 'V10M')
        u = as_grid(ds[uk], lat, lon, f'{path} {uk}')
        v = as_grid(ds[vk], lat, lon, f'{path} {vk}')
    return np.hypot(u, v)


def load_rainfree(dt, lat, lon):
    total = None
    for hour_back in range(3):
        path = data_path(RAIN_ROOT, 'R', dt-timedelta(hours=hour_back))
        if not path.is_file():
            raise FileNotFoundError(str(path))
        with xr.open_dataset(path) as ds:
            cp = as_grid(ds['CP'], lat, lon, f'{path} CP')
            lsp = as_grid(ds['LSP'], lat, lon, f'{path} LSP')
        hourly = cp + lsp
        total = hourly if total is None else total + hourly
    # Nonfinite rain is NOT rain-free.
    return np.isfinite(total) & (total <= RAIN_EPS), np.isfinite(total)


def month_times(year, month):
    for day in range(1, calendar.monthrange(year, month)[1]+1):
        for hour in HOURS:
            yield datetime(year, month, day, hour)


def process_month(year, month, lat, lon, masks, area, outdir):
    times = list(month_times(year, month))
    n = len(times)
    shape = (n, len(REGIONS), len(CONDITIONS), len(THRESHOLDS))
    fraction = np.full(shape, np.nan, dtype=np.float32)
    weak_area = np.full(shape, np.nan, dtype=np.float64)
    denominator = np.full((n, len(REGIONS), len(CONDITIONS)), np.nan, dtype=np.float64)
    valid_pixels = np.zeros((n, len(REGIONS), len(CONDITIONS)), dtype=np.int32)
    status = np.zeros(n, dtype=np.int8)  # 0=success, 1=wind missing/error, 2=rain missing/error

    for ti, dt in enumerate(times):
        try:
            wind = load_wind(dt, lat, lon)
        except (OSError, KeyError, ValueError) as exc:
            status[ti] = 1
            logging.warning('%s wind: %s', dt, exc)
            continue
        try:
            rainfree, valid_rain = load_rainfree(dt, lat, lon)
        except (OSError, KeyError, ValueError) as exc:
            status[ti] = 2
            logging.warning('%s rain: %s', dt, exc)
            # Keep valid all-weather observations, even when rain is missing.
            rainfree = valid_rain = None
        valid_wind = np.isfinite(wind) & (wind >= 0)
        for ri, region in enumerate(REGIONS):
            all_mask = masks[region] & valid_wind
            for ci, condition in enumerate(CONDITIONS):
                if ci == 1 and rainfree is None:
                    continue
                mask = all_mask if ci == 0 else (all_mask & valid_rain & rainfree)
                denom = area[mask].sum(dtype=np.float64)
                denominator[ti, ri, ci] = denom
                valid_pixels[ti, ri, ci] = int(mask.sum())
                if denom <= 0:
                    continue
                region_wind = wind[mask]
                region_area = area[mask]
                for ki, threshold in enumerate(THRESHOLDS):
                    num = region_area[region_wind <= threshold].sum(dtype=np.float64)
                    weak_area[ti, ri, ci, ki] = num
                    fraction[ti, ri, ci, ki] = num / denom

    ds = xr.Dataset(
        data_vars={
            'fraction': (('time', 'region', 'condition', 'threshold'), fraction),
            'weak_area_km2': (('time', 'region', 'condition', 'threshold'), weak_area),
            'valid_area_km2': (('time', 'region', 'condition'), denominator),
            'valid_pixel_count': (('time', 'region', 'condition'), valid_pixels),
            'status': (('time',), status),
        },
        coords={
            'time': np.asarray(times, dtype='datetime64[ns]'),
            'region': list(REGIONS),
            'condition': list(CONDITIONS),
            'threshold': THRESHOLDS,
        },
        attrs={
            'description': 'Instantaneous area-weighted cumulative weak-wind fractions',
            'fraction_definition': 'weak_area_km2 / valid_area_km2, separately per region and condition',
            'wind_speed': 'sqrt(u10**2+v10**2), m s-1, thresholds inclusive',
            'rainfree_definition': 'CP+LSP summed at t, t-1h, t-2h == 0; precipitation in m',
            'rain_threshold_native_units': RAIN_EPS,
            'processing_complete': int(np.all(status == 0)),
            'coast_buffer_km': BUFFER_KM,
            'land_fraction_cutoff': 0.5,
            'latitude_limit_degrees': MAX_LAT,
            'indian_bounds': '40E-100E, 15S-25N',
            'status_codes': '0=wind and rain loaded; 1=wind unavailable; 2=rain unavailable (all-weather retained)',
            'area_units': 'km2',
            'sampling': '00,03,06,09,12,15,18,21 UTC',
        },
    )
    out = outdir / f'ERA5_WeakWind_{year}{month:02d}.nc'
    tmp = out.with_suffix('.nc.tmp')
    encoding = {name: {'zlib': True, 'complevel': 3} for name in ds.data_vars}
    try:
        ds.to_netcdf(tmp, engine='netcdf4', encoding=encoding)
    except (ImportError, ModuleNotFoundError):
        ds.to_netcdf(tmp, engine='h5netcdf', encoding=encoding)
    tmp.replace(out)
    logging.info('%s: %d/%d wind+rain steps complete; %d wind errors, %d rain errors',
                 out.name, (status == 0).sum(), n, (status == 1).sum(), (status == 2).sum())
    ds.close()


def main():
    if START_DATE > END_DATE:
        raise ValueError('START_DATE must not be later than END_DATE')
    if START_DATE.hour != 0 or END_DATE.hour != 0:
        raise ValueError('Set START_DATE and END_DATE at midnight; dates are inclusive')
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(OUTPUT_DIR/'processing.log')])
    logging.info('Loading geographical mask and building 100 km spherical coastal buffer')
    lat, lon, land = load_land()
    masks, area = build_masks_and_area(lat, lon, land)
    year, month = START_DATE.year, START_DATE.month
    while (year, month) <= (END_DATE.year, END_DATE.month):
        # This script saves complete months only. Dates must cover full months.
        first_day = datetime(year, month, 1)
        last_day = datetime(year, month, calendar.monthrange(year, month)[1])
        if (year, month) == (START_DATE.year, START_DATE.month) and START_DATE != first_day:
            raise ValueError('START_DATE must be the first day of a month')
        if (year, month) == (END_DATE.year, END_DATE.month) and END_DATE != last_day:
            raise ValueError('END_DATE must be the last day of a month')
        out = OUTPUT_DIR / f'ERA5_WeakWind_{year}{month:02d}.nc'
        skip = False
        if out.exists() and not OVERWRITE:
            try:
                with xr.open_dataset(out) as existing:
                    expected_times = np.asarray(list(month_times(year, month)), dtype='datetime64[ns]')
                    same_times = np.array_equal(existing.time.values.astype('datetime64[ns]'), expected_times)
                    complete = bool(np.all(existing['status'].values == 0))
                    strict_zero = float(existing.attrs.get('rain_threshold_native_units', -1)) == 0.0
                    correct_shape = (existing.sizes.get('region') == 2 and
                                     existing.sizes.get('condition') == 2 and
                                     existing.sizes.get('threshold') == 3)
                    skip = same_times and complete and strict_zero and correct_shape
            except (OSError, KeyError, ValueError, TypeError) as exc:
                logging.warning('Existing file %s failed validation: %s', out, exc)
        if skip:
            logging.info('Skipping validated complete file %s', out)
        else:
            if out.exists():
                logging.warning('Reprocessing incomplete, outdated, or overwritten file %s', out)
            process_month(year, month, lat, lon, masks, area, OUTPUT_DIR)
        if month == 12:
            year, month = year + 1, 1
        else:
            month += 1
    logging.info('Finished')


if __name__ == '__main__':
    main()
