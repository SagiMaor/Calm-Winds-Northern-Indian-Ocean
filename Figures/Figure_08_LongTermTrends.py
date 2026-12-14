# -*- coding: utf-8 -*-
"""Northern Indian Ocean trends: coverage, patch detections, and size-group detection changes.

Reads ERA5 3-hourly fractions and the existing patch SQLite database (read-only).
Panel (c) compares annual mean detection counts by area group in 1980-1994 and 2011-2025.
"""
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from scipy.stats import theilslopes, kendalltau

BASE = Path(r'C:\Users\sagim\Weizmann Institute Dropbox\Sagi Maor\0Wind\ClimChange')
PATCH_DB = BASE / 'PatchDatabase_AllPixels.sqlite'
WIND_FILE = BASE / 'ERA5_WeakWind_1979_2025_merged.nc'
OUTPUT_DIR = BASE / 'IO_ThreePanel_DetectionChange'
START_YEAR, END_YEAR = 1980, 2025
EARLY = (1980, 1994)
LATE = (2011, 2025)
MIN_PATCH_PIXELS = 1
MIN_WIND_COMPLETENESS = 0.95
AREA_BINS = [1000, 10000, 100000, np.inf]
AREA_LABELS = [
    "1000–10,000",
    "10,000–100,000",
    "100,000+"
]

def annual_wind():
    if not WIND_FILE.exists():
        raise FileNotFoundError(WIND_FILE)
    with xr.open_dataset(WIND_FILE) as ds:
        da = ds['fraction'].sel(region='indian', condition='rainfree', threshold=1.0)
        series = da.to_series().sort_index()
    if series.index.has_duplicates:
        raise ValueError('Duplicate wind timestamps')
    records = []
    for year in range(START_YEAR, END_YEAR + 1):
        start, end = pd.Timestamp(year, 1, 1), pd.Timestamp(year + 1, 1, 1)
        expected = pd.date_range(start, end, freq='3h', inclusive='left')
        actual = series.loc[(series.index >= start) & (series.index < end)]
        if len(actual) != len(expected) or not actual.index.equals(expected):
            raise ValueError(f'Incomplete/unexpected wind timestamps in {year}')
        completeness = actual.notna().sum() / len(expected)
        if completeness < MIN_WIND_COMPLETENESS:
            raise ValueError(f'Wind completeness in {year}: {completeness:.1%}')
        monthly = actual.resample('MS').mean()
        if monthly.notna().sum() != 12:
            raise ValueError(f'Missing monthly wind values in {year}')
        mean_pct = float(actual.mean() * 100)
        ci_pct = float(1.96 * monthly.std(ddof=1) / np.sqrt(12) * 100)
        records.append((year, mean_pct, completeness, ci_pct))
    out = pd.DataFrame(records, columns=['year', 'wind_fraction_percent', 'wind_completeness', 'wind_ci95'])
    print(f'Wind: {START_YEAR}-{END_YEAR}; mean={out.wind_fraction_percent.mean():.4f}%')
    return out




def annual_patches():

    if not PATCH_DB.exists():
        raise FileNotFoundError(PATCH_DB)

    uri = PATCH_DB.resolve().as_uri() + '?mode=ro'

    with sqlite3.connect(uri, uri=True) as conn:

        df = pd.read_sql_query(
            """
            SELECT time, lat, lon, area, n_pixels
            FROM patches
            WHERE time >= ?
              AND time < ?
              AND n_pixels >= ?
            """,
            conn,
            params=(
                f'{START_YEAR}-01-01',
                f'{END_YEAR + 1}-01-01',
                MIN_PATCH_PIXELS
            )
        )

    df['time'] = pd.to_datetime(df['time'])
    df['lon'] = (df['lon'] + 180) % 360 - 180

    # Northern Indian Ocean domain
    df = df.loc[
        df['lat'].between(-15, 25)
        & df['lon'].between(40, 100)
        & np.isfinite(df['area'])
        & (df['area'] > 0)
    ].copy()

    if df.empty:
        raise ValueError('No qualifying patches')

    df['year'] = df['time'].dt.year

    # ======================================================
    # TOTAL ANNUAL PATCH DETECTIONS - PANEL (b)
    # ======================================================

    annual = (
        df.groupby('year')
        .size()
        .rename('patch_count')
        .to_frame()
    )

    # ======================================================
    # PATCH SIZE GROUPS
    # ======================================================

    df['area_group'] = pd.cut(
        df['area'],
        bins=AREA_BINS,
        labels=AREA_LABELS,
        include_lowest=True
    )

    # ======================================================
    # ANNUAL PATCH DETECTIONS BY SIZE GROUP - PANEL (c)
    # ======================================================

    group_counts = (
        df.groupby(
            ['year', 'area_group'],
            observed=True
        )
        .size()
        .unstack(fill_value=0)
        .reindex(columns=AREA_LABELS, fill_value=0)
    )

    # Add each size group's annual detections
    for i, group in enumerate(AREA_LABELS):
        annual[f'count_{i}'] = group_counts[group]

    # ======================================================
    # CHECK COMPLETENESS
    # ======================================================

    annual = annual.reindex(
        range(START_YEAR, END_YEAR + 1)
    )

    if annual['patch_count'].isna().any():
        raise ValueError(
            'Missing patch records in at least one year'
        )

    # Every patch must belong to exactly one size group
    group_columns = [
        f'count_{i}'
        for i in range(len(AREA_LABELS))
    ]

    if not (
        annual[group_columns].sum(axis=1)
        == annual['patch_count']
    ).all():
        raise ValueError(
            'Size-group counts do not match total patch counts. '
            'Check AREA_BINS.'
        )

    print(f'Patches included: {len(df):,}')

    return annual.rename_axis('year').reset_index()



def trend(years, values):
    x, y = np.asarray(years, float), np.asarray(values, float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    slope, intercept, low, high = theilslopes(y, x, alpha=0.95)
    tau, p = kendalltau(x, y)
    return dict(slope=slope, intercept=intercept, lo=low, hi=high, tau=tau, p=p, n=len(x))


def main():
    data = annual_wind().merge(annual_patches(), on='year', validate='one_to_one')
    years = data['year'].to_numpy()
    
    # ======================================================
    # CHANGE IN PATCH DETECTIONS BY SIZE GROUP
    # ======================================================

    count_rows = []

    for i, group in enumerate(AREA_LABELS):

        col = f'count_{i}'

        early = data.loc[
            data['year'].between(*EARLY),
            col
        ].mean()

        late = data.loc[
            data['year'].between(*LATE),
            col
        ].mean()

        change = (
            100 * (late - early) / early
            if early > 0 else np.nan
        )

        count_rows.append({
            'group': group,
            'early_count': early,
            'late_count': late,
            'relative_change_percent': change
        })

    count_df = pd.DataFrame(count_rows)


    # Independent x axes: years for (a,b), size categories for (c).
    fig, axes = plt.subplots(3, 1, figsize=(11, 10), constrained_layout=True)
    records = []
    panels = [
        ('wind_fraction_percent', 'Calm-wind coverage', 'Calm-wind coverage (%)', 'pp decade$^{-1}$'),
        ('patch_count', 'Patch detections', 'Patches per year', 'patches decade$^{-1}$'),
    ]
    for ax, (col, title, ylabel, unit) in zip(axes[:2], panels):
        values = data[col].to_numpy(float)
        t = trend(years, values)
        fitted = t['intercept'] + t['slope'] * years
        if col == 'wind_fraction_percent':
            ci = data['wind_ci95'].to_numpy(float)
            ax.fill_between(years, values - ci, values + ci,
                            color='0.75', alpha=0.30, linewidth=0, zorder=1)
        ax.plot(years, values, color='0.6', linewidth=1.9, zorder=2)
        ax.plot(years, fitted, color='tab:red', linewidth=2.7, zorder=3)
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=11, fontweight="bold")
        ax.set_xlim(START_YEAR - 0.5, END_YEAR + 0.5)
        ax.grid(alpha=0.22, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.text(0.015, 0.97,
                f"Theil-Sen: {t['slope']*10:+.3f} {unit}\nKendall p = {t['p']:.2g}",
                transform=ax.transAxes, va='top', fontsize=9,
                bbox=dict(facecolor='white', edgecolor='0.8', alpha=0.92))
        records.append({
            'metric': col, 'slope_per_decade': t['slope'] * 10,
            'ci_lower_per_decade': t['lo'] * 10,
            'ci_upper_per_decade': t['hi'] * 10,
            'kendall_tau': t['tau'], 'p_uncorrected': t['p'], 'n_years': t['n']
        })
    axes[1].set_xlabel('Year', fontsize=11)

    
    
    # ======================================================
    # PANEL (c): CHANGE IN PATCH DETECTIONS BY SIZE
    # ======================================================

    ax = axes[2]

    x = np.arange(len(count_df))

    y = count_df[
        'relative_change_percent'
    ].to_numpy(float)

    bars = ax.bar(
        x,
        y,
        width=0.58,
        color='tab:blue',
        alpha=0.85
    )

    ax.axhline(
        0,
        color='0.4',
        linewidth=1,
        linestyle='--'
    )

    ax.set_xticks(x)
    ax.set_xticklabels(AREA_LABELS)

    ax.set_title(
        'Change in patch detections by size',
        fontsize=13,
        fontweight='bold'
    )
    
    ax.set_ylabel(
        'Change in detections (%)',
        fontsize=11,
        fontweight="bold"
    )

    ax.set_xlabel('Patch area (km$^2$)', fontsize=11, fontweight="bold")

    ax.grid(
        axis='y',
        alpha=0.22,
        linestyle='--'
    )

    ax.set_axisbelow(True)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    valid = y[np.isfinite(y)]

    if valid.size:

        span = max(
            np.max(np.abs(valid)),
            1.0
        )

        ax.set_ylim(
            0,
            max(0, np.max(valid)) + 0.25 * span
        )

        for bar, value in zip(bars, y):

            if not np.isfinite(value):
                continue

            offset = 0.035 * span

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + offset if value >= 0
                else value - offset,
                f'{value:+.1f}%',
                ha='center',
                va='bottom' if value >= 0 else 'top',
                fontsize=10
            )

    ax.text(
        0.02,
        0.97,
        f'{EARLY[0]}–{EARLY[1]} vs. '
        f'{LATE[0]}–{LATE[1]}',
        transform=ax.transAxes,
        va='top',
        fontsize=9,
        color='0.35'
    )


    for i, axis in enumerate(axes):
        axis.text(-0.065, 1.04, f'({chr(97+i)})', transform=axis.transAxes,
                  fontsize=13, fontweight='bold')

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig_path = OUTPUT_DIR / 'IO_ThreePanel_DetectionChange.png'
    fig.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('\n===== MAIN TRENDS =====')
    print(pd.DataFrame(records).to_string(index=False))
    print('\n===== DETECTION CHANGES BY PATCH SIZE =====')
    print(count_df.to_string(index=False, float_format=lambda v: f'{v:.2f}'))
    print('Saved:', fig_path)
    


if __name__ == '__main__':
    main()
