# -*- coding: utf-8 -*-
"""Three alternative displays of the SAME AMSR2/ERA5 patch characteristics.
Reads existing CSV/SQLite data; shows figures; does not save or modify data.
"""
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FuncFormatter

AMSR_DIR = Path(r'C:\Users\sagim\Weizmann Institute Dropbox\Sagi Maor\0Wind\SavedData\PatchLifetime\1_1pix_all')
ERA_DIR = Path(r'C:\Users\sagim\Weizmann Institute Dropbox\Sagi Maor\0Wind\ClimChange')
AMSR_EVENTS = AMSR_DIR / 'StationaryEvents_GLOBAL.csv'
AMSR_PATCHES = AMSR_DIR / 'AllPatchAreas_GLOBAL.csv'
ERA_PATCH_DB = ERA_DIR / 'PatchDatabase_AllPixels.sqlite'
ERA_LIFETIME_DB = ERA_DIR / 'Lifetime' / 'Lifetime.sqlite'
LAT_MIN, LAT_MAX = -15, 25
LON_MIN, LON_MAX = 40, 100
MIN_PATCH_PIXELS = 1
MAX_LIFETIME_H = 96
AREA_BINS = 15
AREA_MIN, AREA_MAX = 500, 2_000_000
COLORS = {'AMSR2': '#2776b5', 'ERA5': '#e88026'}


def domain(lat, lon):
    lon = (np.asarray(lon) + 180) % 360 - 180
    return (np.asarray(lat) >= LAT_MIN) & (np.asarray(lat) <= LAT_MAX) & (lon >= LON_MIN) & (lon <= LON_MAX)


def ro(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)

print('Loading AMSR2...')
a = pd.read_csv(AMSR_EVENTS, usecols=['lifetime_passes', 'core_lat', 'core_lon'])
a = a.loc[domain(a.core_lat, a.core_lon)]
amsr_life = (pd.to_numeric(a.lifetime_passes, errors='coerce').dropna().to_numpy(dtype=int) - 1) * 12
ap = pd.read_csv(AMSR_PATCHES, usecols=['n_pixels', 'area_km2', 'center_lat', 'center_lon'])
ap = ap.loc[domain(ap.center_lat, ap.center_lon) & (ap.n_pixels >= MIN_PATCH_PIXELS)]
amsr_area = pd.to_numeric(ap.area_km2, errors='coerce').to_numpy(dtype=float)
amsr_area = amsr_area[np.isfinite(amsr_area) & (amsr_area > 0)]

print('Loading ERA5 areas...')
with ro(ERA_PATCH_DB) as con:
    ep = pd.read_sql_query('SELECT area FROM patches WHERE n_pixels >= ? AND lat BETWEEN ? AND ? AND lon BETWEEN ? AND ?', con,
                           params=(MIN_PATCH_PIXELS, LAT_MIN, LAT_MAX, LON_MIN, LON_MAX))
era_area = pd.to_numeric(ep.area, errors='coerce').to_numpy(dtype=float)
era_area = era_area[np.isfinite(era_area) & (era_area > 0)]

print('Loading ERA5 lifetimes (no correlated SQL subquery)...')
with ro(ERA_LIFETIME_DB) as con:
    ee = pd.read_sql_query('SELECT event_id, event_step, lifetime_steps, lat, lon FROM event_patches', con)
ee = ee.sort_values(['event_id', 'event_step']).drop_duplicates('event_id', keep='first')
ee = ee.loc[domain(ee.lat, ee.lon)]
era_life = (pd.to_numeric(ee.lifetime_steps, errors='coerce').dropna().to_numpy(dtype=int) - 1) * 3
era_life = era_life[era_life >= 0]

life = {'AMSR2': amsr_life, 'ERA5': era_life}
area = {'AMSR2': amsr_area, 'ERA5': era_area}
print('\nDataset        Events      Patch detections     Median area (km2)')
for name in life:
    print(f'{name:<8} {len(life[name]):>12,} {len(area[name]):>20,} {np.median(area[name]):>20,.0f}')


# ============================================================
# FOUR-PANEL FIGURE: ORIGINAL DISTRIBUTIONS
# ============================================================
from matplotlib.ticker import MultipleLocator, FixedLocator, FuncFormatter

fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), dpi=150)

for row, name in enumerate(('AMSR2', 'ERA5')):
    color = COLORS[name]
    values = life[name]
    sizes = area[name]

    # (a,c): Exact elapsed-hour categories, no rebinning.
    hours, counts = np.unique(values, return_counts=True)
    # fractions = 100.0 * counts / counts.sum()
    fractions = counts
    ax = axes[row, 0]
    ax.bar(hours, fractions, width=9 if name == 'AMSR2' else 2.5,
           color=color, edgecolor='black', linewidth=0.55)
    ax.set_yscale('log')
    # ax.set_ylim(1e-4, 150)
    ax.set_xlim(-5 if name == 'AMSR2' else -1.5,
                96 if name == 'AMSR2' else 45)
    ax.xaxis.set_major_locator(MultipleLocator(12 if name == 'AMSR2' else 6))
    ax.set_xlabel('Lifetime (hours)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Number of patches', fontsize=12, fontweight='bold')
    # ax.set_title(name, fontsize=13, fontweight='bold')
    ax.text(0, 1.045, '(a)' if row == 0 else '(c)',
            transform=ax.transAxes, fontsize=13, fontweight='bold')

    # (b,d): 15 logarithmic bins separately spanning each dataset's
    # original minimum and maximum patch areas.
    edges = np.geomspace(sizes.min(), sizes.max() * (1 + 1e-8), AREA_BINS + 1)
    hist, _ = np.histogram(sizes, bins=edges)
    percentages = 100.0 * hist / hist.sum()
    median = float(np.median(sizes))

    ax = axes[row, 1]
    ax.bar(edges[:-1], percentages, width=np.diff(edges), align='edge',
           color=color, edgecolor='black', linewidth=0.5)
    ax.axvline(median, color='black', linestyle='--', linewidth=1.8,
               label=f'Median = {median:,.0f} km²')
    ax.legend(loc='upper right', frameon=False, fontsize=10)
    ax.set_xscale('log')
    ax.set_xlim(edges[0], edges[-1])
    ax.xaxis.set_major_locator(FixedLocator([1000, 10000, 100000, 1000000]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:,.0f}'))
    ax.set_xlabel('Patch area (km²)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Fraction of patches (%)', fontsize=12, fontweight='bold')
    # ax.set_title(name, fontsize=13, fontweight='bold')
    ax.text(0, 1.045, '(b)' if row == 0 else '(d)',
            transform=ax.transAxes, fontsize=13, fontweight='bold')
fig.text(
    0.525, 0.965, "AMSR2",
    ha="center", va="center",
    fontsize=15, fontweight="bold"
)

fig.text(
    0.525, 0.495, "ERA5",
    ha="center", va="center",
    fontsize=15, fontweight="bold"
)
for ax in axes.flat:
    ax.grid(axis='y', linestyle='--', alpha=0.25)
    ax.set_axisbelow(True)
    ax.tick_params(axis='both', labelsize=10)

fig.subplots_adjust(left=0.085, right=0.985, bottom=0.09,
                    top=0.91, hspace=0.48, wspace=0.32)

print('\nOriginal-style Figure 3 distributions:')
for name in ('AMSR2', 'ERA5'):
    print(f'{name}: {len(life[name]):,} events, '
          f'{len(area[name]):,} patch detections, '
          f'median area {np.median(area[name]):,.0f} km², '
          f'maximum elapsed lifetime {life[name].max()} h')
# ============================================================
# SAVE FIGURE
# ============================================================

OUTPUT_FILE = (
    r"C:\Users\sagim\Weizmann Institute Dropbox"
    r"\Sagi Maor\0Wind\Paper_Figs\Figure3_AMSR2_ERA5.png"
)

fig.savefig(
    OUTPUT_FILE,
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

print(f"Figure saved to: {OUTPUT_FILE}")

plt.show()
plt.close()