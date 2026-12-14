"""Figure S1: ERA5 monthly patch-occurrence maps and rain-free calm-wind coverage.

Maps: PatchDatabase_AllPixels.sqlite (all patch sizes, 1+ pixels).
Coverage: same 3-hourly ERA5 fraction used in Figure 8.
Read-only inputs; outputs PNG, monthly CSV and consistency diagnostics.
"""
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import cartopy.crs as ccrs
import cartopy.feature as cfeature

BASE = Path(r'C:\Users\sagim\Weizmann Institute Dropbox\Sagi Maor\0Wind\ClimChange')
PATCH_DB = BASE / 'PatchDatabase_AllPixels.sqlite'
WIND_FILE = BASE / 'ERA5_WeakWind_1979_2025_merged.nc'
OUT_DIR = BASE / 'ERA5monthly_consistent'
FIGURE_FILE = OUT_DIR / 'Figure_S1.png'
IO_EXTENT = (40, 100, -15, 25)
MIN_PATCH_PIXELS = 1
COVERAGE_START, COVERAGE_END = 1979, 2025
TREND_START, TREND_END = 1980, 2025
MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
          'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
DPI = 300


def load_coverage():
    with xr.open_dataset(WIND_FILE) as ds:
        fraction = ds['fraction'].sel(region='indian', condition='rainfree', threshold=1.0)
        series = fraction.to_series().sort_index().astype(float)
    if series.index.has_duplicates:
        raise ValueError('Duplicate timestamps in wind fraction')
    if not ((series.dropna() >= 0) & (series.dropna() <= 1)).all():
        raise ValueError('Invalid wind fractions')
    series = series.loc[(series.index.year >= COVERAGE_START) &
                        (series.index.year <= COVERAGE_END)]
    if series.empty:
        raise ValueError('No ERA5 fraction data in requested years')
    # EXACT same estimator as Fig. 8: mean of valid 3-hourly fractions.
    year_month = series.resample('MS').mean() * 100.0
    monthly_clim = year_month.groupby(year_month.index.month).mean().reindex(range(1, 13))
    monthly_std = year_month.groupby(year_month.index.month).std(ddof=1).reindex(range(1, 13))
    monthly_n = year_month.groupby(year_month.index.month).count().reindex(range(1, 13), fill_value=0)
    if monthly_clim.isna().any():
        raise ValueError('At least one calendar month has no valid coverage')
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'year': year_month.index.year, 'month': year_month.index.month,
                  'coverage_pct': year_month.to_numpy()}).to_csv(
        OUT_DIR / 'ERA5_monthly_coverage_by_year.csv', index=False)
    print('\nMonthly climatology (mean +/- interannual STD; number of years):')
    for m in range(1, 13):
        print(f'{MONTHS[m-1]:>3}: {monthly_clim.loc[m]:.4f}% +/- '
              f'{monthly_std.loc[m]:.4f}%, n={monthly_n.loc[m]}')
    # Independent, exact annual aggregation reproducing Fig. 8.
    for year in range(TREND_START, TREND_END + 1):
        actual = series.loc[str(year)]
        expected = pd.date_range(f'{year}-01-01', f'{year+1}-01-01', freq='3h', inclusive='left')
        if not actual.index.equals(expected):
            raise ValueError(f'Incomplete/shifted 3-hourly timestamps for {year}')
        if actual.notna().mean() < 0.95:
            raise ValueError(f'Low data completeness for {year}')
    annual = series.loc[f'{TREND_START}-01-01':f'{TREND_END}-12-31'].resample('YS').mean() * 100
    annual.to_csv(OUT_DIR / 'ERA5_annual_coverage_Fig8_check.csv', header=['coverage_pct'])
    print(f'\nFig. 8 check: {TREND_START}-{TREND_END} mean annual coverage = {annual.mean():.4f}%')
    print('Expected from the previously reported Figure 8 output: approximately 2.4046%.')
    if not np.isclose(annual.mean(), 2.4046, atol=0.002):
        raise ValueError('Annual coverage does not match reported Figure 8 mean; investigate input NetCDF')
    return monthly_clim, monthly_std


def load_monthly_maps():
    # Global ERA5 0.5-degree indexing used by the patch generator.
    lat = np.arange(-90, 90.5, 0.5)
    lon = np.arange(-180, 180, 0.5)
    counts = np.zeros((12, len(lat), len(lon)), dtype=np.uint32)
    # Filter using patch centroid, matching the existing study-domain patch selection.
    # Grid-cell clipping then limits displayed occurrence to the study domain.
    query = '''SELECT CAST(strftime('%m',p.time) AS INTEGER) AS month,
                      x.row AS row, x.col AS col
               FROM patches p JOIN patch_pixels x ON x.patch_id=p.patch_id
               WHERE p.n_pixels >= ? AND p.lat BETWEEN ? AND ?
                 AND p.lon BETWEEN ? AND ?'''
    with sqlite3.connect(f'file:{PATCH_DB.as_posix()}?mode=ro', uri=True) as con:
        for chunk in pd.read_sql_query(query, con, params=(MIN_PATCH_PIXELS, -15, 25, 40, 100),
                                       chunksize=500_000):
            m = chunk['month'].to_numpy(dtype=int) - 1
            r = chunk['row'].to_numpy(dtype=int)
            c = chunk['col'].to_numpy(dtype=int)
            good = ((m >= 0) & (m < 12) & (r >= 0) & (r < len(lat)) &
                    (c >= 0) & (c < len(lon)))
            np.add.at(counts, (m[good], r[good], c[good]), 1)
    y = (lat >= IO_EXTENT[2]) & (lat <= IO_EXTENT[3])
    x = (lon >= IO_EXTENT[0]) & (lon <= IO_EXTENT[1])
    return lat[y], lon[x], counts[:, y, :][:, :, x]


def plot_figure(lat, lon, counts, clim, std):
    fig = plt.figure(figsize=(20, 15))
    gs = fig.add_gridspec(4, 4, height_ratios=[1, 1, 1, 0.68], hspace=0.20, wspace=0.06)
    positive = counts[counts > 0]
    if not positive.size:
        raise ValueError('No patch occurrences in selected region')
    vmax = max(2, np.ceil(np.percentile(positive, 99.9)))
    norm = PowerNorm(gamma=0.7, vmin=1, vmax=vmax, clip=True)
    map_axes = []
    for i in range(12):
        ax = fig.add_subplot(gs[i // 4, i % 4], projection=ccrs.PlateCarree())
        ax.set_extent(IO_EXTENT, crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.LAND, facecolor='0.85')
        ax.coastlines(linewidth=0.5)
        mesh = ax.pcolormesh(lon, lat, np.ma.masked_equal(counts[i], 0),
                             transform=ccrs.PlateCarree(), shading='auto',
                             cmap='inferno', norm=norm)
        gl = ax.gridlines(draw_labels=True, linewidth=0.25, linestyle=':', alpha=0.45)
        gl.top_labels = gl.right_labels = False
        gl.left_labels = i % 4 == 0
        gl.bottom_labels = i >= 8
        gl.xlabel_style = {'size': 10, 'weight': 'bold'}
        gl.ylabel_style = {'size': 10, 'weight': 'bold'}
        ax.set_title(MONTHS[i], fontsize=13, fontweight='bold')
        map_axes.append(ax)
    cb = fig.colorbar(mesh, ax=map_axes, orientation='horizontal', shrink=0.6,
                      pad=0.055, aspect=55, extend='max' if np.any(positive > vmax) else 'neither')
    cb.set_label('Calm-wind occurrence count', fontweight='bold')
    ax = fig.add_subplot(gs[3, :])
    months = np.arange(1, 13)
    ax.plot(months, clim.to_numpy(), '-o', linewidth=2.4)
    ax.fill_between(months, np.maximum(0, clim.to_numpy()-std.to_numpy()),
                    clim.to_numpy()+std.to_numpy(), alpha=0.18)
    ax.set_xticks(months, MONTHS)
    ax.set_xlim(0.7, 12.3)
    ax.set_ylabel('Calm-wind coverage (%)', fontweight='bold')
    ax.set_xlabel('Month', fontweight='bold')
    ax.grid(axis='y', alpha=0.25, linestyle='--')
    fig.savefig(FIGURE_FILE, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('Saved:', FIGURE_FILE)


if __name__ == '__main__':
    clim, std = load_coverage()
    lat, lon, counts = load_monthly_maps()
    plot_figure(lat, lon, counts, clim, std)
