# -*- coding: utf-8 -*-
"""
Created on Sun Nov 15 09:43:59 2026

@author: sagim
"""

# -*- coding: utf-8 -*-
"""Figure 7: ERA5 monthly SLP/wind maps; Figure 8: regional monthly means +/- interannual STD.
Reads the completed SLP_Climatology_Final.nc; never modifies input data.
"""
from pathlib import Path
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import cartopy.crs as ccrs
import cartopy.feature as cfeature

BASE = Path(r'C:\Users\sagim\Weizmann Institute Dropbox\Sagi Maor\0Wind\ClimChange')
NC_FILE = BASE / 'SLP_Climatology_Final.nc'
OUT_DIR = BASE / 'SLP_Final_Plots'
# For exact ERA5 land/sea masking, set this to a local copy of landseacover.nc.
# If None, a Natural Earth coastline-based land mask is used (approximate).
LSM_FILE = None
LAND_THRESHOLD = 0.5
FIG_DPI = 300
MONTH_NAMES = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
               'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
WIND_BOX = (-15, 25, 40, 100)  # lat min/max, lon min/max
NORTH_BOX = (15, 30, 40, 110)
SOUTH_BOX = (-15, 0, 40, 110)
QUIVER_STRIDE, QUIVER_SCALE = 5, 230


def land_mask(lat, lon):
    if LSM_FILE is not None:
        with xr.open_dataset(LSM_FILE) as ds:
            la = 'lat' if 'lat' in ds.coords else 'latitude'
            lo = 'lon' if 'lon' in ds.coords else 'longitude'
            name = next((v for v in ('LSM', 'lsm', 'land_sea_mask') if v in ds), None)
            if name is None:
                raise KeyError('Land-sea mask variable not found')
            mask = ds[name].squeeze(drop=True)
            mask = mask.assign_coords({lo: mask[lo] % 360}).sortby(lo)
            mask = mask.interp({la: lat, lo: lon}, method='nearest')
            return np.asarray(mask.values > LAND_THRESHOLD, bool)
    # Fallback: coastlines instead of ERA5 land fraction; use exact LSM when available.
    from shapely.ops import unary_union
    try:
        from shapely import contains_xy
    except ImportError:
        from shapely.vectorized import contains as contains_xy
    geoms = list(cfeature.NaturalEarthFeature('physical', 'land', '10m').geometries())
    union = unary_union(geoms)
    xx, yy = np.meshgrid(lon, lat)
    print('WARNING: using approximate Natural Earth land mask; set LSM_FILE for ERA5 mask.')
    return np.asarray(contains_xy(union, xx, yy), bool)


def region_mean(field, lat, lon, ocean, bounds):
    lat0, lat1, lon0, lon1 = bounds
    chosen = ((lat[:, None] >= lat0) & (lat[:, None] <= lat1)
              & (lon[None, :] >= lon0) & (lon[None, :] <= lon1) & ocean)
    weights = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], chosen.shape)
    valid = chosen & np.isfinite(field)
    denom = np.sum(np.where(valid, weights, 0.0))
    if denom == 0:
        return np.nan
    return float(np.sum(np.where(valid, field * weights, 0.0)) / denom)


def monthly_stats(values, month_index):
    means = np.full(12, np.nan)
    stds = np.full(12, np.nan)
    counts = np.zeros(12, int)
    for m in range(1, 13):
        a = np.asarray(values)[np.asarray(month_index) == m]
        a = a[np.isfinite(a)]
        counts[m-1] = len(a)
        if len(a):
            means[m-1] = a.mean()
        if len(a) > 1:
            stds[m-1] = a.std(ddof=1)
    return means, stds, counts


def make_maps(lat, lon, slp, u10, v10):
    fig, axs = plt.subplots(3, 4, figsize=(20, 12),
                            subplot_kw={'projection': ccrs.PlateCarree()})
    axes = axs.ravel()
    levels = np.arange(np.floor(np.nanmin(slp)), np.ceil(np.nanmax(slp)) + 0.5, 0.5)
    for i, ax in enumerate(axes):
        ax.set_extent([lon.min(), lon.max(), lat.min(), lat.max()], crs=ccrs.PlateCarree())
        mesh = ax.contourf(lon, lat, slp[i], levels=levels, cmap='RdBu_r',
                           extend='both', transform=ccrs.PlateCarree())
        ax.coastlines(resolution='10m', linewidth=0.5, zorder=5)
        ax.add_feature(cfeature.BORDERS.with_scale('10m'), linewidth=0.3, zorder=5)
        gl = ax.gridlines(draw_labels=True, linewidth=0.25, linestyle=':', alpha=0.45)
        gl.top_labels = gl.right_labels = False
        gl.left_labels = i in (0, 4, 8)
        gl.bottom_labels = i >= 8
        gl.xlabel_style = {'size': 10, 'weight': 'bold'}
        gl.ylabel_style = {'size': 10, 'weight': 'bold'}
        stride = slice(None, None, QUIVER_STRIDE)
        q = ax.quiver(lon[stride], lat[stride], u10[i, stride, stride],
                      v10[i, stride, stride], scale=QUIVER_SCALE, width=0.0032,
                      color='black', transform=ccrs.PlateCarree(), zorder=8)
        
        ax.set_title(MONTH_NAMES[i], fontsize=14, fontweight='bold', pad=5)
    fig.subplots_adjust(left=0.04, right=0.98, top=0.97, bottom=0.13,
                        wspace=0.04, hspace=0.13)
    cb = fig.colorbar(mesh, ax=axes, orientation='horizontal', shrink=0.66,
                      pad=0.055, aspect=50, fraction=0.035)
    cb.set_label('Sea level pressure (hPa)', fontsize=12, fontweight="bold")
    cb.ax.tick_params(labelsize=11)

    for tick in cb.ax.get_xticklabels():
        tick.set_fontweight('bold')
    axes[-1].quiverkey(q, X=0.85, Y=-0.18, U=2,
                       label=r'2 m s$^{-1}$', labelpos='E')
    path = OUT_DIR / 'SLP_Shading_Winds_Final.png'
    fig.savefig(path, dpi=FIG_DPI, bbox_inches='tight')
    plt.close(fig)
    print('[SAVE]', path)


def make_summary(wind, wind_std, slp, slp_std):
    months = np.arange(1, 13)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for left, right in ((2.5, 4.5), (9.5, 11.5)):
        ax.axvspan(left, right, color='0.7', alpha=0.16, zorder=0)
    ax.fill_between(months, wind-wind_std, wind+wind_std,
                    color='0.5', alpha=0.18, linewidth=0, zorder=1)
    ax.plot(months, wind, '-o', color='black', linewidth=2.3, markersize=5, zorder=3)
    ax.set_ylabel(r'Mean wind speed (m s$^{-1}$)', fontweight='bold')
    ax.set_xticks(months, MONTH_NAMES)
    ax.set_xlim(0.5, 12.5)
    ax.grid(axis='y', alpha=0.25, linestyle='--')
    ax2 = ax.twinx()
    ax2.fill_between(months, slp-slp_std, slp+slp_std,
                     color='darkred', alpha=0.13, linewidth=0, zorder=1)
    ax2.plot(months, slp, '-s', color='darkred', linewidth=2.3, markersize=5, zorder=4)
    ax2.axhline(0, color='darkred', linestyle='--', linewidth=1, alpha=0.7)
    ax2.set_ylabel('North - South SLP (hPa)', color='darkred', fontweight='bold')
    ax2.tick_params(axis='y', colors='darkred')
    fig.tight_layout()
    path = OUT_DIR / 'Monthly_Wind_SLP_Final.png'
    fig.savefig(path, dpi=FIG_DPI, bbox_inches='tight')
    plt.close(fig)
    print('[SAVE]', path)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with xr.open_dataset(NC_FILE) as ds:
        needed = ['SLP_mean', 'U10_mean', 'V10_mean', 'SLP_year_month',
                  'WindSpeed_year_month', 'year', 'calendar_month']
        absent = [v for v in needed if v not in ds]
        if absent:
            raise KeyError(f'Missing NetCDF variables: {absent}')
        lat, lon = ds.lat.values, ds.lon.values
        slp_map = ds.SLP_mean.values
        u_map = ds.U10_mean.values
        v_map = ds.V10_mean.values
        months = ds.calendar_month.values
        years = ds.year.values
        expected = ds.expected_snapshots.values
        processed = ds.processed_snapshots.values
        if np.any(processed != expected):
            raise ValueError('Incomplete year-month observations in NetCDF')
        print('Period:', int(years.min()), 'to', int(years.max()),
              '; year-month records:', len(years))
        make_maps(lat, lon, slp_map, u_map, v_map)
        land = land_mask(lat, lon)
        ocean = ~land
        wind_vals = np.empty(len(years))
        pressure_vals = np.empty(len(years))
        for i in range(len(years)):
            w = ds.WindSpeed_year_month.isel(year_month=i).values
            p = ds.SLP_year_month.isel(year_month=i).values
            wind_vals[i] = region_mean(w, lat, lon, ocean, WIND_BOX)
            north = region_mean(p, lat, lon, ocean, NORTH_BOX)
            south = region_mean(p, lat, lon, ocean, SOUTH_BOX)
            pressure_vals[i] = north - south
        wm, ws, wn = monthly_stats(wind_vals, months)
        pm, ps, pn = monthly_stats(pressure_vals, months)
        print('\nMonth | Wind mean | Wind STD | SLP N-S mean | SLP STD | N years')
        for i in range(12):
            print(f'{MONTH_NAMES[i]:>3}   {wm[i]:8.3f}    {ws[i]:7.3f}    '
                  f'{pm[i]:+10.3f}    {ps[i]:7.3f}    {wn[i]:2d}')
        assert np.array_equal(wn, pn)
        make_summary(wm, ws, pm, ps)
    print('DONE')


if __name__ == '__main__':
    main()
