#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ERA5 reusable spatial calm-wind masks for arbitrary future regional boundaries.

One NetCDF per month, preserving every 3-hourly eligible grid cell.
Both all-weather and rain-free valid/calm masks are stored. Old regional
NetCDF files are not modified. Test a month against the old output first.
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
OUTPUT_DIR = Path('/home/sagim/ERA5_IO_Spatial_3hourly')
REFERENCE_DIR = Path('/home/sagim/ERA5_IO_Regional_3hourly')
START_DATE = datetime(1979, 1, 1)
END_DATE = datetime(2025, 12, 31)
OVERWRITE = False
HOURS = range(0, 24, 3)
THRESHOLDS = np.array([1.], dtype=np.float32)
RAIN_EPS = 0.0
BUFFER_KM = 100.0
MAX_LAT = 60.0
EARTH_RADIUS_KM = 6371.0
REGIONS = ('indian','arabian','bengal','equatorial_west','equatorial_east','remaining')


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

    # Disjoint partition of the Northern Indian Ocean.
    # Use wrapped longitude to remain consistent with the original generator.
    arabian = indian & (yy >= 5) & (yy <= 25) & (wrapped_lon >= 50) & (wrapped_lon < 78)
    bengal = indian & (yy >= 5) & (yy <= 25) & (wrapped_lon >= 78) & (wrapped_lon <= 100)
    equatorial_west = indian & (yy >= -10) & (yy < 5) & (wrapped_lon >= 40) & (wrapped_lon < 70)
    equatorial_east = indian & (yy >= -10) & (yy < 5) & (wrapped_lon >= 70) & (wrapped_lon <= 100)
    remaining = indian & ~(arabian | bengal | equatorial_west | equatorial_east)

    masks = {
        'indian': indian,
        'arabian': arabian,
        'bengal': bengal,
        'equatorial_west': equatorial_west,
        'equatorial_east': equatorial_east,
        'remaining': remaining,
    }
    parts = [masks[r] for r in REGIONS if r != 'indian']
    if not np.array_equal(np.sum(np.stack(parts).astype(np.int8), axis=0), indian.astype(int)):
        raise AssertionError('Regional masks do not partition the Indian Ocean exactly')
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


def region_crop(lat, lon, masks, area):
    iy = np.flatnonzero((lat >= -15) & (lat <= 25))
    wrapped = (lon + 180) % 360 - 180
    ix = np.flatnonzero((wrapped >= 40) & (wrapped <= 100))
    if not len(iy) or not len(ix):
        raise ValueError("Empty Indian Ocean crop")
    sl = np.ix_(iy, ix)
    return lat[iy], wrapped[ix], area[sl].copy(), {k:v[sl].copy() for k,v in masks.items()}, iy, ix

def validate_reference(ds, year, month, masks, area):
    ref = REFERENCE_DIR / f'ERA5_IO_Regional_{year}{month:02d}.nc'
    if not ref.exists():
        logging.warning('Reference file not found: %s', ref)
        return
    with xr.open_dataset(ref) as old:
        if not np.array_equal(ds.time.values, old.time.values):
            raise AssertionError("Reference time mismatch")
        if not np.all(old.status.values == 0):
            logging.warning('Reference has unsuccessful snapshots; comparison limited')
        for region in REGIONS:
            mask = masks[region]
            new_valid = (ds.valid_rainfree.values.astype(bool) * area[None,:,:] * mask[None,:,:]).sum(axis=(1,2))
            new_calm = (ds.calm_rainfree.values.astype(bool) * area[None,:,:] * mask[None,:,:]).sum(axis=(1,2))
            old_valid = old.valid_area_km2.sel(region=region,condition='rainfree').values
            old_calm = old.weak_area_km2.sel(region=region,condition='rainfree',threshold=1.0).values
            good = (ds.status.values == 0) & (old.status.values == 0)
            if not np.allclose(new_valid[good],old_valid[good],rtol=1e-10,atol=1e-5):
                raise AssertionError(f"Reference valid-area mismatch: {region}")
            if not np.allclose(new_calm[good],old_calm[good],rtol=1e-10,atol=1e-5):
                raise AssertionError(f"Reference calm-area mismatch: {region}")
    logging.info('PASS: all old regional rain-free area series reproduced for %04d-%02d',year,month)

def process_month(year,month,lat,lon,masks,area,outdir):
    times=list(month_times(year,month))
    clat,clon,carea,cmasks,iy,ix=region_crop(lat,lon,masks,area)
    shape=(len(times),len(clat),len(clon))
    fields={name:np.zeros(shape,dtype=np.uint8) for name in
            ('valid_all','calm_all','valid_rainfree','calm_rainfree')}
    status=np.zeros(len(times),dtype=np.int8)
    eligible=cmasks['indian']
    for ti,dt in enumerate(times):
        try:
            wind=load_wind(dt,lat,lon)
        except (OSError,KeyError,ValueError) as exc:
            status[ti]=1
            logging.warning('%s wind: %s',dt,exc)
            continue
        try:
            rainfree,valid_rain=load_rainfree(dt,lat,lon)
        except (OSError,KeyError,ValueError) as exc:
            status[ti]=2
            logging.warning('%s rain: %s',dt,exc)
            continue
        sl=np.ix_(iy,ix)
        w=wind[sl]
        rf=rainfree[sl]
        vr=valid_rain[sl]
        vw=eligible & np.isfinite(w) & (w>=0)
        va=vw
        ca=va & (w<=THRESHOLDS[0])
        vf=va & vr & rf
        cf=vf & (w<=THRESHOLDS[0])
        fields['valid_all'][ti]=va
        fields['calm_all'][ti]=ca
        fields['valid_rainfree'][ti]=vf
        fields['calm_rainfree'][ti]=cf
        if ti % 80 == 0:
            logging.info('%04d-%02d: %d/%d observations',year,month,ti+1,len(times))
    ds=xr.Dataset(
        {**{k:(('time','latitude','longitude'),v) for k,v in fields.items()},
         'status':(('time',),status),
         'cell_area_km2':(('latitude','longitude'),carea.astype(np.float64)),
         'eligible_ocean':(('latitude','longitude'),eligible.astype(np.uint8))},
        coords={'time':np.asarray(times,dtype='datetime64[ns]'),
                'latitude':clat,'longitude':clon},
        attrs={'description':'Reusable 3-hourly spatial wind masks for Indian Ocean',
               'wind_threshold_m_s':float(THRESHOLDS[0]),
               'rainfree_definition':'CP+LSP at t,t-1h,t-2h <= 0',
               'coast_buffer_km':BUFFER_KM,
               'status_codes':'0=success;1=wind load failure;2=rain load failure',
               'grid_note':'Cells outside eligible ocean are always zero; status must be zero to use a time step'})
    validate_reference(ds,year,month,cmasks,carea)
    out=outdir/f'ERA5_IO_Spatial_{year}{month:02d}.nc'
    tmp=out.with_suffix('.nc.tmp')
    encoding={k:{'zlib':True,'complevel':4} for k in ds.data_vars}
    ds.to_netcdf(tmp,engine='netcdf4',encoding=encoding)
    tmp.replace(out)
    logging.info('Saved %s: %d/%d successful snapshots',out.name,(status==0).sum(),len(times))
    ds.close()

def main():
    if START_DATE>END_DATE:
        raise ValueError('START_DATE after END_DATE')
    if START_DATE.day!=1 or END_DATE.day!=calendar.monthrange(END_DATE.year,END_DATE.month)[1]:
        raise ValueError('Select complete calendar months')
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    lat,lon,land=load_land()
    masks,area=build_masks_and_area(lat,lon,land)
    year,month=START_DATE.year,START_DATE.month
    while (year,month)<=(END_DATE.year,END_DATE.month):
        out=OUTPUT_DIR/f'ERA5_IO_Spatial_{year}{month:02d}.nc'
        if out.exists() and not OVERWRITE:
            with xr.open_dataset(out) as old:
                expected=np.asarray(list(month_times(year,month)),dtype='datetime64[ns]')
                skip=(np.array_equal(old.time.values,expected)
                      and all(v in old for v in ('valid_all','calm_all','valid_rainfree','calm_rainfree'))
                      and np.all(old.status.values==0)
                      and float(old.attrs.get('wind_threshold_m_s',-1))==float(THRESHOLDS[0]))
            if skip:
                logging.info('Skipping validated %s',out)
            else:
                process_month(year,month,lat,lon,masks,area,OUTPUT_DIR)
        else:
            process_month(year,month,lat,lon,masks,area,OUTPUT_DIR)
        year,month=(year+1,1) if month==12 else (year,month+1)
    logging.info('Finished')

if __name__=='__main__':
    main()
