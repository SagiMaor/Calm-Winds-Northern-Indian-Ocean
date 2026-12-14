#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plot annual and calendar-month ERA5 regional calm-wind coverage trends.

Reads only the compact CSV created by ERA5_monthly_regional_trends.py.
No NetCDF or SQLite files are read. Produces two PNG figures.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import theilslopes, kendalltau

BASE = Path(r'C:\Users\sagim\Weizmann Institute Dropbox\Sagi Maor\0Wind\ClimChange')
CACHE_FILE = BASE / 'ERA5_regional_monthly_coverage_1980_2025.csv'
OUTPUT_DIR = BASE / 'SI_Seasonal_Comparison'
START_YEAR, END_YEAR = 1980, 2025
SAVE_FIGURES = True
SHOW_FIGURES = True
DPI = 350
REGIONS = ['Arabian Sea', 'Bay of Bengal', 'Equatorial IO']
COLORS = {'Arabian Sea': 'tab:blue', 'Bay of Bengal': 'tab:orange',
          'Equatorial IO': 'tab:green'}
MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
          'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
YEARS = np.arange(START_YEAR, END_YEAR + 1)

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10,
    'axes.labelsize': 11, 'axes.labelweight': 'bold',
    'axes.titlesize': 12, 'axes.titleweight': 'bold',
    'xtick.labelsize': 9, 'ytick.labelsize': 9,
    'savefig.facecolor': 'white', 'figure.facecolor': 'white',
})


def load_data():
    if not CACHE_FILE.is_file():
        raise FileNotFoundError(f'CSV not found: {CACHE_FILE}\nChange CACHE_FILE to its actual location.')
    df = pd.read_csv(CACHE_FILE)
    needed = {'year', 'month', 'region', 'coverage_pct'}
    if not needed.issubset(df.columns):
        raise ValueError(f'CSV missing columns: {sorted(needed - set(df.columns))}')
    df = df[df.region.isin(REGIONS)].copy()
    df['year'] = pd.to_numeric(df.year, errors='raise').astype(int)
    df['month'] = pd.to_numeric(df.month, errors='raise').astype(int)
    df['coverage_pct'] = pd.to_numeric(df.coverage_pct, errors='raise')
    if df.duplicated(['year', 'month', 'region']).any():
        raise ValueError('Duplicate year/month/region entries')
    expected = pd.MultiIndex.from_product([REGIONS, YEARS, range(1, 13)],
                                          names=['region', 'year', 'month'])
    actual = df.set_index(['region', 'year', 'month']).index
    missing = expected.difference(actual)
    if len(missing):
        raise ValueError(f'Missing {len(missing)} regional monthly records; first: {list(missing[:5])}')
    if not np.isfinite(df.coverage_pct).all():
        raise ValueError('Nonfinite coverage values')
    return df


def fit(x, y):
    slope, intercept, low, high = theilslopes(y, x, alpha=0.95)
    tau, p = kendalltau(x, y)
    return slope, intercept, low, high, tau, p


def style(ax):
    ax.grid(axis='y', color='0.88', ls='--', lw=0.7)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def save_show(fig, name):
    if SAVE_FIGURES:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        path = OUTPUT_DIR / name
        fig.savefig(path, dpi=DPI, bbox_inches='tight')
        print('Saved:', path)
    if SHOW_FIGURES:
        plt.show()
    else:
        plt.close(fig)


def plot_annual(df):
    # Match the old Figure 8 annual aggregation: weight monthly means by
    # the number of scheduled 3-hourly observations in each calendar month.
    df = df.copy()
    df['hours_weight'] = pd.to_datetime(dict(year=df.year, month=df.month, day=1)).dt.days_in_month * 8
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 9.1), sharex=True,
                             gridspec_kw={'hspace': 0.27})
    print('\nANNUAL REGIONAL COVERAGE TRENDS')
    for i, (ax, region) in enumerate(zip(axes, REGIONS)):
        sub = df[df.region == region]
        annual = sub.groupby('year').apply(
            lambda g: np.average(g.coverage_pct, weights=g.hours_weight),
            include_groups=False).reindex(YEARS)
        y = annual.to_numpy(float)
        slope, intercept, low, high, tau, p = fit(YEARS, y)
        ax.plot(YEARS, y, color='0.55', lw=1.7, label='Annual coverage')
        ax.plot(YEARS, intercept + slope * YEARS, color='tab:red', lw=2.4,
                label='Theil-Sen trend')
        ax.set_title(f'({chr(97+i)}) {region}', loc='left', fontweight='bold')
        ax.set_ylabel('Calm-wind coverage (%)')
        ax.text(0.015, 0.96,
                f'Theil-Sen: {slope*10:+.3f} pp decade$^{{-1}}$\nKendall $p$ = {p:.3g}',
                transform=ax.transAxes, va='top', fontsize=9,
                bbox={'facecolor': 'white', 'edgecolor': '0.85', 'alpha': 0.95})
        ax.set_xlim(START_YEAR - 0.5, END_YEAR + 0.5)
        style(ax)
        print(f'{region:18s} mean={y.mean():.4f}%  slope={slope*10:+.4f} pp/dec '
              f'CI=[{low*10:+.4f},{high*10:+.4f}]  p={p:.5g}')
    axes[-1].set_xlabel('Year')
    fig.subplots_adjust(left=0.12, right=0.98, top=0.96, bottom=0.08)
    save_show(fig, 'SI_Regional_Annual_Coverage_Trends.png')


def plot_monthly(df):
    # A 12-panel zoom into Figure 8a: one annual coverage time series per month.
    # Prefer the whole-basin records in the cache; these reproduce Figure 8a.
    basin = pd.read_csv(CACHE_FILE)
    basin = basin[basin['region'] == 'Northern Indian Ocean'].copy()
    if basin.empty:
        raise ValueError('Cache lacks Northern Indian Ocean records. Rebuild the cache using ERA5_monthly_regional_trends.py.')
    basin['year'] = basin['year'].astype(int)
    basin['month'] = basin['month'].astype(int)
    if basin.duplicated(['year', 'month']).any():
        raise ValueError('Duplicate basin-wide year/month records')
    fig, axes = plt.subplots(3, 4, figsize=(15, 9.5), sharex=True,
                             gridspec_kw={'hspace': 0.36, 'wspace': 0.30})
    print('\nMONTHLY NORTHERN INDIAN OCEAN COVERAGE TRENDS')
    for month, ax in enumerate(axes.flat, 1):
        sub = basin[basin.month == month].set_index('year')
        y = sub.reindex(YEARS).coverage_pct.to_numpy(dtype=float)
        if not np.isfinite(y).all():
            raise ValueError(f'Missing or invalid basin coverage for {MONTHS[month-1]}')
        slope, intercept, low, high, tau, p = fit(YEARS, y)
        ax.plot(YEARS, y, color='0.55', lw=1.5, zorder=2)
        ax.plot(YEARS, intercept + slope * YEARS,
                color='tab:red', lw=2.1, zorder=3)
        ax.set_title(f'({chr(96+month)}) {MONTHS[month-1]}',
                     loc='left', fontweight='bold', pad=8)
        p_text = 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'
        ax.text(0.035, 0.96,
                f'Theil-Sen: {slope*10:+.3f} pp/dec\nKendall {p_text}',
                transform=ax.transAxes, va='top', ha='left', fontsize=8.3,
                bbox=dict(facecolor='white', edgecolor='0.85', alpha=0.93,
                          boxstyle='square,pad=0.25'))
        ax.set_xlim(1979.5, 2025.5)
        ax.set_xticks([1980, 1990, 2000, 2010, 2020])
        style(ax)
        if (month-1) % 4 == 0:
            ax.set_ylabel('Calm-wind coverage (%)')
        print(f'{MONTHS[month-1]:3s}: {slope*10:+.4f} pp/dec; '
              f'95% CI [{low*10:+.4f}, {high*10:+.4f}]; p={p:.5g}')
    for ax in axes[-1]:
        ax.set_xlabel('Year')
    fig.subplots_adjust(left=0.075, right=0.985, top=0.96, bottom=0.075)
    save_show(fig, 'SI_Monthly_Basin_Coverage_TimeSeries_Trends.png')


def main():
    data = load_data()
    plot_annual(data)
    plot_monthly(data)
    print('\nDone. Source CSV unchanged.')


if __name__ == '__main__':
    main()
