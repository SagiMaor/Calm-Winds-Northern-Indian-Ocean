#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Recompute AMSR2 Table S2 from the final GLOBAL 1-pixel patch catalog.

No AMSR2 wind files are read. Uses the exact stored patch footprints, original
Night/Day ordering, greedy persistent-core matching, and final-core location.
Tracks the full available record BEFORE selecting Northern Indian Ocean events.
Read-only; no files are written.
"""
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import xarray as xr

BASE = Path(r'C:\Users\sagim\Weizmann Institute Dropbox\Sagi Maor\0Wind\SavedData\PatchLifetime\1_1pix_all')
META = BASE / 'AllPatchAreas_GLOBAL.csv'
FOOTPRINTS = BASE / 'PatchFootprints_GLOBAL.bin'
OCCURRENCE = BASE / 'CalmPatchOccurrence_GLOBALfull.nc'
REFERENCE_EVENTS = BASE / 'StationaryEvents_GLOBAL.csv'

# Full global tracking, followed by selection of events starting in these years.
# The first partial AMSR2 year (2012) is retained during tracking to avoid
# artificially cutting events at the 2013 boundary.
START_YEAR, END_YEAR = 2012, 2023
LAT_MIN, LAT_MAX = -15.0, 25.0
LON_MIN, LON_MAX = 40.0, 100.0
OVERLAPS = (1, 2, 3, 4)
REFERENCE = {1: (93740, 11.81, 2.05, 0.127),
             2: (96009, 9.64, 1.69, 0.100),
             3: (97372, 8.40, 1.46, 0.080),
             4: (98287, 7.59, 1.32, 0.068)}


def load_inputs():
    for p in (META, FOOTPRINTS, OCCURRENCE):
        if not p.is_file():
            raise FileNotFoundError(p)
    with xr.open_dataset(OCCURRENCE) as ds:
        lat = np.asarray(ds.lat.values).copy()
        lon = np.asarray(ds.lon.values).copy()
        totals = ds.year_month_pass_totals.to_series()
    df = pd.read_csv(META, usecols=['patch_id', 'date', 'pass', 'n_pixels',
                                    'pixel_start', 'center_lat', 'center_lon'])
    df['date'] = pd.to_datetime(df.date)
    if not df.patch_id.is_unique or not df['pass'].isin(['Night', 'Day']).all():
        raise ValueError('Duplicate IDs or invalid pass labels')
    df['pass_order'] = df['pass'].map({'Night': 0, 'Day': 1})
    df = df.sort_values(['date', 'pass_order'], kind='stable').reset_index(drop=True)
    binary = np.memmap(FOOTPRINTS, dtype=np.uint32, mode='r')
    starts = df.pixel_start.to_numpy(np.int64)
    sizes = df.n_pixels.to_numpy(np.int64)
    if np.any(starts < 0) or np.any(sizes < 1) or np.any(starts + sizes > binary.size):
        raise ValueError('Metadata and footprint binary are inconsistent')
    if binary.size and int(binary.max()) >= len(lat) * len(lon):
        raise ValueError('Footprint index exceeds occurrence NetCDF grid')
    # Check several widely spaced patches against the source CSV coordinates.
    for i in np.linspace(0, len(df)-1, min(100, len(df)), dtype=int):
        r = df.iloc[i]
        px = binary[int(r.pixel_start):int(r.pixel_start+r.n_pixels)]
        rr, cc = np.divmod(px, len(lon))
        la = float(np.mean(lat[rr]))
        lo = float(np.mean((lon[cc] + 180.0) % 360.0 - 180.0))
        delta_lon = ((lo - float(r.center_lon) + 180) % 360) - 180
        if abs(la - float(r.center_lat)) > 0.26 or abs(delta_lon) > 0.26:
            raise ValueError(f'Grid/footprint mismatch at patch {r.patch_id}: '
                             f'CSV=({r.center_lat},{r.center_lon}), footprint=({la},{lo})')
    print('PASS: sampled footprint centroids reproduce CSV coordinates')
    # Reconstruct the observation timeline from saved counts, not source files.
    # The source detector processes Night then Day for each observed date.
    # For complete months counts are 2 * observed dates.
    dates = sorted(df.date.unique())
    # Dates without detected patches are not necessarily present in metadata.
    # The occurrence product has monthly totals but not individual dates.
    # Use source filenames if available; otherwise fail rather than silently
    # joining nonconsecutive detections or fabricating patch-free passes.
    return df, binary, lat, lon, totals


def build_timeline(df, totals):
    # A patch-free pass is still an observation and terminates an active event.
    # Reconstruct dates from actual AMSR2 filenames, exactly as the detector did.
    import glob, re
    root = Path(r'C:\Users\sagim\Weizmann Institute Dropbox\Sagi Maor\AMSR2')
    paths = glob.glob(str(root / '*' / 'RSS_AMSR2_ocean_L3_daily_????-??-??_v*.nc'))
    dates = set()
    for p in paths:
        m = re.search(r'daily_(\d{4}-\d{2}-\d{2})_', Path(p).name)
        if m:
            dates.add(pd.Timestamp(m.group(1)))
    if not dates:
        raise FileNotFoundError('AMSR2 daily filenames are required to establish patch-free passes')
    dates = sorted(dates)
    count = defaultdict(int)
    for d in dates:
        count[(d.year, d.month)] += 2
    for (year, month), n in totals.items():
        if int(n) != count[(int(year), int(month))]:
            raise ValueError(f'Pass timeline mismatch {year}-{month}: {count[(int(year),int(month))]} vs {n}')
    return [(d, p) for d in dates for p in ('Night', 'Day')]


def inside(core, lat, lon):
    px = np.fromiter(core, dtype=np.int64)
    rr, cc = np.divmod(px, len(lon))
    la = float(np.mean(lat[rr]))

    lo = float(np.mean((lon[cc] + 180.0) % 360.0 - 180.0))
    return LAT_MIN <= la <= LAT_MAX and LON_MIN <= lo <= LON_MAX


def analyze(df, binary, lat, lon, timeline):
    frames = {(d, p): g for (d, p), g in df.groupby(['date', 'pass'], sort=False)}
    states = {k: {'active': [], 'n': 0, 'h12': 0, 'h24': 0, 'h48': 0,
                  'global_n': 0, 'global_h12': 0, 'global_h24': 0, 'global_h48': 0}
              for k in OVERLAPS}

    def finish(ev, st):
        st['global_n'] += 1
        for label, cutoff in [('global_h12', 2), ('global_h24', 3), ('global_h48', 5)]:
            st[label] += ev['steps'] >= cutoff
        if not (START_YEAR <= ev['start'].year <= END_YEAR):
            return

        origin_lat, origin_lon = ev['origin']

        if not (
            LAT_MIN <= origin_lat <= LAT_MAX
            and LON_MIN <= origin_lon <= LON_MAX
        ):
            return
        st['n'] += 1
        st['h12'] += ev['steps'] >= 2
        st['h24'] += ev['steps'] >= 3
        st['h48'] += ev['steps'] >= 5

    nx = len(lon)
    for step, key in enumerate(timeline, 1):
        group = frames.get(key)
        patches = []
        lookup = defaultdict(list)
        if group is not None:
            for rec in group.itertuples(index=False):
                a, b = int(rec.pixel_start), int(rec.pixel_start + rec.n_pixels)
                pix = set(map(int, binary[a:b]))
                if len(pix) != int(rec.n_pixels):
                    raise ValueError(f'Duplicate footprint indices: patch {rec.patch_id}')
                rr, cc = np.divmod(binary[a:b], nx)
                box = (int(rr.min()), int(rr.max()), int(cc.min()), int(cc.max()))
                idx = len(patches)
                patches.append((pix, box))
                for cell in pix:
                    lookup[cell].append(idx)
        for k, st in states.items():
            used = set()
            next_active = []
            for ev in st['active']:
                candidates = set()
                for cell in ev['core']:
                    candidates.update(lookup.get(cell, ()))
                best_idx, best_overlap, best_core = -1, 0, None
                ey0, ey1, ex0, ex1 = ev['box']
                for idx in sorted(candidates):
                    if idx in used:
                        continue
                    pix, (py0, py1, px0, px1) = patches[idx]
                    if ey1 < py0 or py1 < ey0 or ex1 < px0 or px1 < ex0:
                        continue
                    common = ev['core'] & pix
                    if len(common) > best_overlap:
                        best_idx, best_overlap, best_core = idx, len(common), common
                if best_overlap >= k:
                    used.add(best_idx)
                    
                    next_active.append({
                        'core': best_core,
                        'box': patches[best_idx][1],
                        'steps': ev['steps'] + 1,
                        'start': ev['start'],
                        'origin': ev['origin']
                    })
                    
                else:
                    finish(ev, st)
            for idx, (pix, box) in enumerate(patches):
                if idx not in used:
                   
                    next_active.append({
                        'core': pix.copy(),
                        'box': box,
                        'steps': 1,
                        'start': key[0],
                        'origin': (
                            float(np.mean(lat[np.fromiter(pix, dtype=np.int64) // nx])),
                            float(np.mean(
                                ((lon[np.fromiter(pix, dtype=np.int64) % nx] + 180) % 360) - 180
                            ))
                        )
                    })
            st['active'] = next_active
        if step % 500 == 0:
            print(f'Processed {step:,}/{len(timeline):,} passes', flush=True)
    for st in states.values():
        for ev in st['active']:
            finish(ev, st)
    return states


def main():
    df, binary, lat, lon, totals = load_inputs()
    print(f'Global patches: {len(df):,}; grid: {len(lat)} x {len(lon)}')
    timeline = build_timeline(df, totals)
    print(f'Observation passes: {len(timeline):,}')
    states = analyze(df, binary, lat, lon, timeline)
    print(f'\nTable S2: start years {START_YEAR}-{END_YEAR}; event origin in IO')
    print('Overlap  Events  >=12h (%)  >=24h (%)  >=48h (%)  Reference events')
    for k, st in states.items():
        n = st['n']
        if n == 0:
            raise RuntimeError(f'No selected events at overlap {k}; check selection and coordinates')
        vals = [100*st[x]/n for x in ('h12', 'h24', 'h48')]
        print(f'{k:>7} {n:>8,} {vals[0]:>10.3f} {vals[1]:>10.3f} {vals[2]:>10.3f} {REFERENCE[k][0]:>12,}')
        print(f'  Difference from reference: events {n-REFERENCE[k][0]:+d}, '
              f'percentages {[round(v-r, 4) for v,r in zip(vals,REFERENCE[k][1:])]}')
    if REFERENCE_EVENTS.exists():
        ref = pd.read_csv(REFERENCE_EVENTS)
        print('\nOriginal 3-pixel GLOBAL detector benchmark:')
        print('Original global events:', len(ref), 'Reconstructed global events:', states[3]['global_n'])
        print('Original >=12 h:', int((ref.lifetime_passes >= 2).sum()),
              'Reconstructed >=12 h:', states[3]['global_h12'])
        print('Original >=24 h:', int((ref.lifetime_passes >= 3).sum()),
              'Reconstructed >=24 h:', states[3]['global_h24'])
        print('Original >=48 h:', int((ref.lifetime_passes >= 5).sum()),
              'Reconstructed >=48 h:', states[3]['global_h48'])
    print('\nRead-only; no outputs written. Differences must be investigated, not tuned away.')

if __name__ == '__main__':
    main()
