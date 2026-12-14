"""ERA5 3-hourly winds matched to nominal AMSR2 local-solar-time passes.

Outputs daily day/night fields on the 0.5-degree ERA5 grid, using nearest
3-hourly UTC snapshot to local 13:30 / 01:30, with rain-free and coastal QC.

IMPORTANT: dates are interpreted as LOCAL SOLAR calendar dates for each
longitude. Confirm this convention against the RSS AMSR2 daily pass dates.
"""
import os
from datetime import datetime, timedelta
from functools import lru_cache

import numpy as np
import xarray as xr
from scipy.spatial import cKDTree

# --------------------- CONFIG ---------------------
ERA5_ROOT = '/work/meteogroup/era5'
RAIN_ROOT = '/work/meteogroup/era5_1h_2d'
LSM_PATH = '/work/meteogroup/era5/landseacover.nc'
OUT_DIR = '/home/sagim'
OUT_NAME = 'ERA5_LST_AMSR2_Validation.nc'
START_DATE = datetime(2012, 7, 3)
END_DATE = datetime(2023, 12, 31)
TEST_MODE = True
TEST_DAYS = 10
CALM_THRESHOLD = 1.0
RAIN_EPS = 1e-8
BUFFER_KM = 100.0
LAND_THRESHOLD = 0.5
LAT_MIN, LAT_MAX = -15.0, 25.0
LON_MIN, LON_MAX = 40.0, 100.0
MAX_TIME_DIFFERENCE_H = 1.5


def b_path(dt):
    return os.path.join(ERA5_ROOT, dt.strftime('%Y'), dt.strftime('%m'),
                        f"B{dt:%Y%m%d}_{dt:%H}")


def r_path(dt):
    return os.path.join(RAIN_ROOT, dt.strftime('%Y'), dt.strftime('%m'),
                        f"R{dt:%Y%m%d}_{dt:%H}")


def coord_names(ds):
    lat = 'lat' if 'lat' in ds.coords else 'latitude'
    lon = 'lon' if 'lon' in ds.coords else 'longitude'
    return lat, lon


def field_2d(ds, name, lat_name, lon_name):
    da = ds[name].squeeze(drop=True)
    return da.transpose(lat_name, lon_name)


def read_land_on_grid(lat, lon):
    with xr.open_dataset(LSM_PATH) as ds:
        la, lo = coord_names(ds)
        var = next((v for v in ('LSM', 'lsm', 'land_sea_mask') if v in ds),
                   next(iter(ds.data_vars)))
        land = field_2d(ds, var, la, lo)
        land = land.assign_coords({lo: land[lo] % 360}).sortby(lo)
        # nearest-neighbour remapping; xarray handles descending latitude
        land = land.interp({la: lat, lo: lon}, method='nearest')
        return np.asarray(land.values > LAND_THRESHOLD, bool)


def offshore_mask(lat, lon, land):
    # 3-D unit-sphere chord distances avoid dateline/projection errors.
    lat2, lon2 = np.meshgrid(np.deg2rad(lat), np.deg2rad(lon), indexing='ij')
    xyz = np.stack((np.cos(lat2)*np.cos(lon2),
                    np.cos(lat2)*np.sin(lon2), np.sin(lat2)), axis=-1)
    if not np.any(land):
        raise ValueError('No land pixels in land mask; cannot compute buffer')
    tree = cKDTree(xyz[land])
    chord, _ = tree.query(xyz.reshape(-1, 3), k=1)
    distance_km = 2 * 6371.0 * np.arcsin(np.clip(chord / 2, 0, 1))
    return (~land) & (distance_km.reshape(land.shape) >= BUFFER_KM)


@lru_cache(maxsize=24)
def load_snapshot(dt):
    path = b_path(dt)
    if not os.path.exists(path):
        return None
    with xr.open_dataset(path) as ds:
        la, lo = coord_names(ds)
        u_name = 'U10M' if 'U10M' in ds else 'u10'
        v_name = 'V10M' if 'V10M' in ds else 'v10'
        u = field_2d(ds, u_name, la, lo)
        v = field_2d(ds, v_name, la, lo)
        speed = np.hypot(u, v).assign_coords({lo: u[lo] % 360}).sortby(lo)
        speed = speed.sel({la: slice(LAT_MIN, LAT_MAX)}) if speed[la][0] < speed[la][-1] else speed.sel({la: slice(LAT_MAX, LAT_MIN)})
        speed = speed.sel({lo: slice(LON_MIN, LON_MAX)}).transpose(la, lo)
        return (np.asarray(speed[la].values, float),
                np.asarray(speed[lo].values, float),
                np.asarray(speed.values, np.float32))


@lru_cache(maxsize=72)
def load_hourly_rain(dt):
    path = r_path(dt)
    if not os.path.exists(path):
        return None
    with xr.open_dataset(path) as ds:
        la, lo = coord_names(ds)
        cp = field_2d(ds, 'CP', la, lo)
        lsp = field_2d(ds, 'LSP', la, lo)
        rain = (cp + lsp).assign_coords({lo: cp[lo] % 360}).sortby(lo)
        rain = rain.sel({la: slice(LAT_MIN, LAT_MAX)}) if rain[la][0] < rain[la][-1] else rain.sel({la: slice(LAT_MAX, LAT_MIN)})
        rain = rain.sel({lo: slice(LON_MIN, LON_MAX)}).transpose(la, lo)
        return np.asarray(rain.values, np.float32)


def load_rain_mask(dt, shape):
    arrays = [load_hourly_rain(dt - timedelta(hours=k)) for k in range(3)]
    if any(a is None for a in arrays):
        return np.zeros(shape, bool)
    if any(a.shape != shape for a in arrays):
        raise ValueError(f'Rain grid shape differs from wind at {dt}')
    total = arrays[0] + arrays[1] + arrays[2]
    return np.isfinite(total) & (total <= RAIN_EPS)


def nearest_utc_hour(local_day, local_hour, longitude):
    # Target UTC instant for this longitude and local solar date.
    target = local_day + timedelta(hours=local_hour - longitude / 15.0)
    seconds = (target - datetime(1970, 1, 1)).total_seconds()
    rounded = int(np.floor(seconds / 10800.0 + 0.5))
    selected = datetime(1970, 1, 1) + timedelta(hours=3 * rounded)
    delta_h = abs((selected - target).total_seconds()) / 3600.0
    return selected, delta_h


def run():
    os.makedirs(OUT_DIR, exist_ok=True)
    end = min(END_DATE, START_DATE + timedelta(days=TEST_DAYS-1)) if TEST_MODE else END_DATE
    first = load_snapshot(START_DATE)
    if first is None:
        raise FileNotFoundError(f'No ERA5 snapshot: {b_path(START_DATE)}')
    lat, lon, _ = first
    expected_lat = np.arange(LAT_MIN, LAT_MAX + 0.25, 0.5)
    expected_lon = np.arange(LON_MIN, LON_MAX + 0.25, 0.5)
    if not (np.allclose(np.sort(lat), expected_lat) and np.allclose(lon, expected_lon)):
        raise ValueError('ERA5 coordinates do not match expected 0.5-degree study grid')
    # Include land outside the study box when computing the 100-km buffer.
    pad_lat = np.arange(LAT_MIN - 2, LAT_MAX + 2.25, 0.5)
    pad_lon = np.arange(LON_MIN - 2, LON_MAX + 2.25, 0.5)
    pad_land = read_land_on_grid(pad_lat, pad_lon)
    pad_keep = offshore_mask(pad_lat, pad_lon, pad_land)
    lat_index = np.searchsorted(pad_lat, lat)
    lon_index = np.searchsorted(pad_lon, lon)
    keep = pad_keep[np.ix_(lat_index, lon_index)]
    dates = []
    winds, calm, valid, utc_hours, offsets = [], [], [], [], []
    day = START_DATE
    while day <= end:
        daily_wind = np.full((2, len(lat), len(lon)), np.nan, np.float32)
        daily_calm = np.zeros((2, len(lat), len(lon)), np.uint8)
        daily_valid = np.zeros((2, len(lat), len(lon)), np.uint8)
        daily_hour = np.full((2, len(lat), len(lon)), -1, np.int16)
        daily_delta = np.full((2, len(lat), len(lon)), np.nan, np.float32)
        for p, local_hour in enumerate((13.5, 1.5)):
            for j, longitude in enumerate(lon):
                selected, delta = nearest_utc_hour(day, local_hour, longitude)
                if delta > MAX_TIME_DIFFERENCE_H + 1e-9:
                    continue
                snap = load_snapshot(selected)
                if snap is None:
                    continue
                s_lat, s_lon, speed = snap
                if not (np.array_equal(s_lat, lat) and np.array_equal(s_lon, lon)):
                    raise ValueError(f'ERA5 grid changed at {selected}')
                rain_ok = load_rain_mask(selected, speed.shape)
                good = keep[:, j] & rain_ok[:, j] & np.isfinite(speed[:, j])
                daily_wind[p, good, j] = speed[good, j]
                daily_valid[p, good, j] = 1
                daily_calm[p, good, j] = (speed[good, j] < CALM_THRESHOLD)
                daily_hour[p, good, j] = selected.hour
                daily_delta[p, good, j] = delta
        dates.append(np.datetime64(day.date()))
        winds.append(daily_wind)
        calm.append(daily_calm)
        valid.append(daily_valid)
        utc_hours.append(daily_hour)
        offsets.append(daily_delta)
        print(f'[OK] {day:%Y-%m-%d} valid={daily_valid.sum():,} calm={daily_calm.sum():,}', flush=True)
        day += timedelta(days=1)

    coords = {'time': dates, 'pass': ['day', 'night'], 'lat': lat, 'lon': lon}
    dims = ('time', 'pass', 'lat', 'lon')
    ds = xr.Dataset({
        'wind_speed': (dims, np.stack(winds)),
        'calm_pixel': (dims, np.stack(calm)),
        'valid_pixel': (dims, np.stack(valid)),
        'selected_utc_hour': (dims, np.stack(utc_hours)),
        'lst_time_difference_hours': (dims, np.stack(offsets))
    }, coords=coords, attrs={
        'source': 'ERA5 3-hourly',
        'selection': 'nearest 3-hourly UTC observation to nominal AMSR2 local solar time',
        'date_convention': 'time coordinate represents local solar calendar date at each longitude',
        'local_hours': 'day=13.5, night=1.5',
        'max_time_difference_hours': MAX_TIME_DIFFERENCE_H,
        'rain_filter': 'CP+LSP summed for selected hour and preceding 2 hours; <=1e-8',
        'coastal_buffer_km': BUFFER_KM,
        'land_threshold': LAND_THRESHOLD,
        'calm_threshold_ms': CALM_THRESHOLD
    })
    ds['wind_speed'].attrs['units'] = 'm s-1'
    ds['lst_time_difference_hours'].attrs['units'] = 'h'
    output = os.path.join(OUT_DIR, OUT_NAME)
    ds.to_netcdf(output, encoding={v: {'zlib': True, 'complevel': 4} for v in ds.data_vars})
    print(f'[SAVE] {output}')
    print(f'[CHECK] valid={int(ds.valid_pixel.sum())}, calm={int(ds.calm_pixel.sum())}')


if __name__ == '__main__':
    run()
