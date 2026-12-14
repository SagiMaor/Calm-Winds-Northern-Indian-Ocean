#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only ERA5 1980-2025 basin-wide and regional annual/monthly trends.

Uses the original merged weak-wind fraction file for the Figure 8 benchmark,
the patch SQLite database for basin-wide detections, and the spatial ERA5
monthly masks for regional rain-free coverage. Saves only a compact CSV cache
of monthly regional fractions (not a figure). Delete cache or set REBUILD_CACHE
if changing region definitions or methodology.
"""
from pathlib import Path
import calendar
import sqlite3
import re
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import theilslopes, kendalltau

BASE = Path(r'C:\Users\sagim\Weizmann Institute Dropbox\Sagi Maor\0Wind\ClimChange')
WIND_FILE = BASE / 'ERA5_WeakWind_1979_2025_merged.nc'
PATCH_DB = BASE / 'PatchDatabase_AllPixels.sqlite'
SPATIAL_DIR = BASE / 'ERA5_IO_Spatial_3hourly'
CACHE_FILE = BASE / 'ERA5_regional_monthly_coverage_1980_2025.csv'
START_YEAR, END_YEAR = 1980, 2025
REBUILD_CACHE = False
MIN_COMPLETENESS = 0.95
MIN_PATCH_PIXELS = 1
MONTHS = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
REGIONS = ['Northern Indian Ocean','Arabian Sea','Bay of Bengal',
           'Equatorial IO','Southern tropical IO','Remaining IO']
YEARS = np.arange(START_YEAR, END_YEAR + 1)
INDEX = pd.MultiIndex.from_product([YEARS, range(1,13)],names=['year','month'])


def region_masks(lat, lon, eligible):
    yy,xx=np.meshgrid(np.asarray(lat), (np.asarray(lon)+180)%360-180,indexing='ij')
    whole=eligible&(yy>=-15)&(yy<=25)&(xx>=40)&(xx<=100)
    masks={
        'Arabian Sea':whole&(yy>=5)&(xx>=50)&(xx<78),
        'Bay of Bengal':whole&(yy>=5)&(xx>=78),
        'Equatorial IO':whole&(yy>=-5)&(yy<5),
        'Southern tropical IO':whole&(yy>=-15)&(yy< -5),
    }
    masks['Remaining IO']=whole&~np.logical_or.reduce(list(masks.values()))
    if not np.array_equal(sum(m.astype(np.int8) for m in masks.values()),whole.astype(np.int8)):
        raise AssertionError('Region masks overlap or leave gaps')
    return {'Northern Indian Ocean':whole, **masks}


def reference_coverage():
    with xr.open_dataset(WIND_FILE) as ds:
        s=ds.fraction.sel(region='indian',condition='rainfree',threshold=1.0).to_series().sort_index()
    s.index=pd.DatetimeIndex(s.index)
    if s.index.has_duplicates:raise ValueError('Duplicate timestamps')
    monthly={}; annual={}
    for y in YEARS:
        expected=pd.date_range(f'{y}-01-01',f'{y+1}-01-01',freq='3h',inclusive='left')
        x=s.reindex(expected)
        if len(s[(s.index>=expected[0])&(s.index<pd.Timestamp(y+1,1,1))])!=len(expected):
            raise ValueError(f'Incomplete timestamps {y}')
        if x.notna().mean()<MIN_COMPLETENESS:raise ValueError(f'Incomplete reference {y}')
        annual[y]=float(100*x.mean())
        for m in range(1,13):
            a=x[x.index.month==m]
            if a.notna().mean()<MIN_COMPLETENESS:raise ValueError(f'Incomplete reference {y}-{m:02d}')
            monthly[(y,m)]=float(100*a.mean())
    return pd.Series(monthly),pd.Series(annual)


def patch_counts():
    if not PATCH_DB.is_file():raise FileNotFoundError(PATCH_DB)
    uri=PATCH_DB.resolve().as_uri()+'?mode=ro'
    with sqlite3.connect(uri,uri=True) as con:
        df=pd.read_sql_query('''SELECT time,lat,lon,area,n_pixels FROM patches
            WHERE time >= ? AND time < ? AND n_pixels >= ?''',con,
            params=(f'{START_YEAR}-01-01',f'{END_YEAR+1}-01-01',MIN_PATCH_PIXELS))
    df['time']=pd.to_datetime(df.time)
    lon=(df.lon+180)%360-180
    df=df.loc[df.lat.between(-15,25)&lon.between(40,100)&np.isfinite(df.area)&(df.area>0)]
    counts=df.groupby([df.time.dt.year,df.time.dt.month]).size()
    counts.index=counts.index.set_names(['year','month'])
    return counts.reindex(INDEX,fill_value=0).astype(float)


def load_spatial_monthly():
    if CACHE_FILE.is_file() and not REBUILD_CACHE:
        print('Loading regional monthly cache:',CACHE_FILE)
        df=pd.read_csv(CACHE_FILE)
        required={'year','month','region','coverage_pct','snapshots','valid_snapshots'}
        if not required.issubset(df):raise ValueError('Cache format mismatch; set REBUILD_CACHE=True')
        if len(df)!=len(INDEX)*len(REGIONS):raise ValueError('Incomplete cache; set REBUILD_CACHE=True')
        return df
    print('Reading 552 spatial ERA5 files...')
    rows=[]
    for y in YEARS:
        for m in range(1,13):
            p=SPATIAL_DIR/f'ERA5_IO_Spatial_{y}{m:02d}.nc'
            if not p.is_file():raise FileNotFoundError(p)
            with xr.open_dataset(p) as ds:
                nt=calendar.monthrange(y,m)[1]*8
                if ds.sizes['time']!=nt or np.any(ds.status.values!=0):
                    raise ValueError(f'Incomplete spatial file {p}')
                if not np.isclose(float(ds.attrs.get('wind_threshold_m_s',-1)),1):
                    raise ValueError(f'Unexpected threshold {p}')
                valid=ds.valid_rainfree.values.astype(bool)
                calm=ds.calm_rainfree.values.astype(bool)
                if np.any(calm&~valid):raise ValueError(f'Calm outside valid mask: {p}')
                masks=region_masks(ds.latitude.values,ds.longitude.values,
                                   ds.eligible_ocean.values.astype(bool))
                area=ds.cell_area_km2.values.astype(float)
                for name,mask in masks.items():
                    weight=area*mask
                    den=np.einsum('tij,ij->t',valid,weight,optimize=True)
                    num=np.einsum('tij,ij->t',calm,weight,optimize=True)
                    good=den>0
                    if not good.any():raise ValueError(f'No valid observations: {p}, {name}')
                    if np.any(num>den+1e-6):raise ValueError(f'Numerator > denominator: {p}, {name}')
                    # Matches earlier regional code: arithmetic mean of valid snapshot percentages.
                    frac=float(np.mean(100*num[good]/den[good]))
                    rows.append(dict(year=y,month=m,region=name,coverage_pct=frac,
                                     snapshots=nt,valid_snapshots=int(good.sum())))
        print(f'  Finished {y}',flush=True)
    df=pd.DataFrame(rows)
    CACHE_FILE.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(CACHE_FILE,index=False)
    print('Saved compact cache:',CACHE_FILE)
    return df


def trend(series):
    s=series.reindex(YEARS)
    if s.isna().any():raise ValueError(f'Missing trend years: {s[s.isna()].index.tolist()}')
    y=s.to_numpy(dtype=float)
    slope,intercept,lo,hi=theilslopes(y,YEARS,alpha=0.95)
    tau,p=kendalltau(YEARS,y)
    mean=float(y.mean())
    return {'mean':mean,'slope_dec':slope*10,'ci_low':lo*10,'ci_high':hi*10,
            'relative_pct_dec':100*slope*10/mean if mean>0 else np.nan,
            'tau':tau,'p':p}


def show_table(title,rows):
    df=pd.DataFrame(rows)
    print('\n'+title)
    print(df.to_string(index=False,float_format=lambda z:f'{z:.4f}'))
    return df


def main():
    ref_month,ref_annual=reference_coverage()
    patch=patch_counts()
    ct=trend(ref_annual);pt=trend(patch.groupby(level='year').sum())
    print('FIGURE 8 BENCHMARK')
    print(f"Coverage: {ct['mean']:.4f}% ; slope {ct['slope_dec']:+.4f} pp/dec; CI [{ct['ci_low']:+.4f},{ct['ci_high']:+.4f}]")
    print(f"Patch detections: {pt['mean']:.2f}/year ; slope {pt['slope_dec']:+.2f}/dec")
    if not np.isclose(ct['mean'],2.4046,atol=.001) or not np.isclose(ct['slope_dec'],.1468,atol=.005):
        raise AssertionError('Figure 8 benchmark failed')
    show_table('BASIN-WIDE MONTHLY COVERAGE TRENDS',
               [dict(month=MONTHS[m-1],**trend(ref_month.xs(m,level=1))) for m in range(1,13)])
    show_table('BASIN-WIDE MONTHLY PATCH DETECTION TRENDS',
               [dict(month=MONTHS[m-1],**trend(patch.xs(m,level='month'))) for m in range(1,13)])
    df=load_spatial_monthly()
    wide=df.pivot(index=['year','month'],columns='region',values='coverage_pct').reindex(INDEX)
    if wide.isna().any().any():raise ValueError('Missing regional months')
    # Confirm the new spatial dataset reproduces original basin-wide series.
    difference=np.abs(wide['Northern Indian Ocean'].to_numpy()-ref_month.reindex(INDEX).to_numpy())
    print(f'\nFull-basin monthly consistency: max difference {difference.max():.8f} pp')
    if difference.max()>.005:raise AssertionError('Regional spatial data differ from original ERA5 coverage')
    # Annual aggregation weighted by scheduled 3-hourly snapshots, as in Figure 8.
    annual_rows=[];monthly_rows=[]
    for region in REGIONS:
        x=df[df.region==region]
        annual=(x.assign(weighted=x.coverage_pct*x.snapshots)
                .groupby('year')[['weighted','snapshots']].sum())
        annual_s=annual.weighted/annual.snapshots
        annual_rows.append(dict(region=region,**trend(annual_s)))
        for m in range(1,13):
            series=wide[region].xs(m,level='month')
            monthly_rows.append(dict(region=region,month=MONTHS[m-1],**trend(series)))
    show_table('REGIONAL ANNUAL COVERAGE TRENDS (pp/decade)',annual_rows)
    show_table('REGIONAL MONTHLY COVERAGE TRENDS (pp/decade)',monthly_rows)
    print('\nNote: relative trends are normalized by each region/month mean; p-values are unadjusted Kendall tests.')
    print('Annual regional estimates are weighted averages of monthly snapshot-mean coverage.')
    print('Regions with zero rain-free denominator at some snapshots exclude those snapshots from that regional monthly mean.')
    print('No figures generated. Original datasets unchanged.')

if __name__=='__main__':
    main()
