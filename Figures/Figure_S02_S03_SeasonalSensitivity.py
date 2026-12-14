# -*- coding: utf-8 -*-
"""
Created on Sun Dec 13 10:42:11 2026

@author: sagim
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Two SI figures: regional calm-patch seasonal cycles and basin-wide weak-wind thresholds.

Figure 1: AMSR2 patches 2013-23; ERA5 rain-free <=1 m/s 2013-23 and 1980-25.
Four regions plus a printed 'Remaining IO' area-contribution accounting category.
Figure 2: monthly <=1/2/3 m/s raw wind coverage, AMSR2 2013-23 and ERA5 1980-25.

Important: Figure 1 AMSR2 is patch-based/fixed eligible area, ERA5 uses
rain-free valid area per 3-hourly snapshot. Figure 2 AMSR2 is RAW LF wind,
not patches, and uses observed valid rain-free pixels. Do not equate absolute
values between these distinct methods. Input files are read-only.
"""
from pathlib import Path
import calendar
import glob
import re
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

# --------------------------- EDIT PATHS HERE ---------------------------
BASE = Path(r'C:\Users\sagim\Weizmann Institute Dropbox\Sagi Maor')
AMSR_ROOT = BASE / 'AMSR2'
AMSR_DIR = BASE / '0Wind' / 'SavedData' / 'PatchLifetime' / '1_1pix_all'
AMSR_PATCH_FILE = AMSR_DIR / 'CalmPatchOccurrence_GLOBALfull.nc'
AMSR_GRID_FILE = AMSR_ROOT / '2016' / 'RSS_AMSR2_ocean_L3_daily_2016-01-02_v08.2.nc'
ERA5_SPATIAL_DIR = BASE / '0Wind' / 'ClimChange' / 'ERA5_IO_Spatial_3hourly'
ERA5_THRESH_FILE = BASE / '0Wind' / 'ClimChange' / 'ERA5_WeakWind_1979_2025_merged.nc'
ERA5_WIND_FILE = BASE / '0Wind' / 'ClimChange' / 'SLP_Climatology_Final.nc'
OUTPUT_DIR = BASE / '0Wind' / 'ClimChange' / 'SI_Seasonal_Comparison'

MATCH_YEARS = (2013, 2023)
FULL_YEARS = (1980, 2025)
THRESHOLDS = (1.0, 2.0, 3.0)
WIND_ERA_YEARS = (1980, 2025)
WIND_AMSR_RAINFREE = False
SHOW_STD = True
SHOW_PLOTS = True
SAVE_FIGURES = True
DPI = 350
# Use precomputed monthly ERA5 wind fields; they end in October 2025.
# 1980-2024 provides 45 complete years for the wind climatology.
# Raw AMSR2 daily files are needed only for Figure 2; this is the slow part.
RUN_THRESHOLD_FIGURE = True
AMSR_RAINFREE = True
COAST_BUFFER_KM = 100.0
R_KM = 6371.0
MONTH_LABELS = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
REGION_NAMES = ['Arabian Sea','Bay of Bengal','Equatorial IO']
COLORS = {'Arabian Sea':'tab:blue','Bay of Bengal':'tab:orange',
          'Equatorial IO':'tab:green'}
THRESHOLD_COLORS = {1.0:'tab:blue',2.0:'tab:orange',3.0:'tab:green'}


def xyz(lat,lon):
    a,b=np.deg2rad(lat),np.deg2rad(lon)
    return np.column_stack((np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)))


def area_grid(lat,lon):
    dl=np.deg2rad(abs(lat[1]-lat[0])); dx=np.deg2rad(abs(lon[1]-lon[0]))
    p=np.deg2rad(lat)
    row=R_KM**2*dx*(np.sin(np.minimum(p+dl/2,np.pi/2))-
                     np.sin(np.maximum(p-dl/2,-np.pi/2)))
    return np.broadcast_to(np.abs(row[:,None]),(len(lat),len(lon)))


def coastal_eligible(lat,lon,land):
    yy,xx=np.meshgrid(lat,lon,indexing='ij')
    if not np.any(land): raise ValueError('No land pixels for coastal buffer')
    tree=cKDTree(xyz(yy[land],xx[land]))
    chord=2*np.sin(COAST_BUFFER_KM/(2*R_KM))
    dist,_=tree.query(xyz(yy.ravel(),xx.ravel()),distance_upper_bound=chord)
    return (~land)&(~np.isfinite(dist.reshape(land.shape)))


def masks_for(lat,lon,eligible):
    yy,xx=np.meshgrid(lat,(lon+180)%360-180,indexing='ij')
    whole=eligible&(yy>=-15)&(yy<=25)&(xx>=40)&(xx<=100)
    masks={
        'Arabian Sea':whole&(yy>=5)&(xx>=50)&(xx<78),
        'Bay of Bengal':whole&(yy>=5)&(xx>=78),
        'Equatorial IO':whole&(yy>=-5)&(yy<5),
    }
    masks['Remaining IO']=whole&~np.logical_or.reduce(list(masks.values()))
    tally=np.sum(np.stack(list(masks.values())),axis=0)
    if not np.array_equal(tally,whole.astype(int)):
        raise AssertionError('Region masks do not partition Indian Ocean')
    return masks,whole


def climatology(records,years,regions):
    result={}
    for name in regions:
        a=np.array([[records[(year,month,name)] for month in range(1,13)]
                    for year in range(years[0],years[1]+1)],dtype=float)
        if not np.isfinite(a).all():raise ValueError(f'Missing data for {name} {years}')
        result[name]=(a.mean(axis=0),a.std(axis=0,ddof=1))
    return result


def amsr_patch_seasonal():
    print('\nLoading AMSR2 patch-occurrence climatology...')
    with xr.open_dataset(AMSR_PATCH_FILE,decode_times=False) as ds:
        lat=ds.lat.values.copy(); lon0=ds.lon.values.copy()
        years=ds.year.values.astype(int)
        counts=ds.year_month_calm_pass_count.transpose('year','month','lat','lon').values
        passes=ds.year_month_pass_totals.transpose('year','month').values.astype(float)
        with xr.open_dataset(AMSR_GRID_FILE,decode_times=False) as grid:
            ld=grid['land_mask']
            if 'pass' in ld.dims:ld=ld.isel({'pass':0})
            land=ld.sel(lat=lat,lon=lon0).transpose('lat','lon').values>0.5
        lon=(lon0+180)%360-180
        eligible=coastal_eligible(lat,lon,land)
        masks,whole=masks_for(lat,lon,eligible)
        area=area_grid(lat,lon)
        sel=np.flatnonzero((years>=MATCH_YEARS[0])&(years<=MATCH_YEARS[1]))
        if len(sel)!=MATCH_YEARS[1]-MATCH_YEARS[0]+1:raise ValueError('Missing AMSR years')
        records={}; area_records={}
        fixed={name:float((area*mask).sum()) for name,mask in masks.items()}
        fixed_total=float((area*whole).sum())
        for name,mask in masks.items():
            if fixed[name]<=0:raise ValueError(f'Empty AMSR region {name}')
            # Sum pixel area times number of patch-covered passes.
            occupied=np.einsum('ymij,ij->ym',counts[sel].astype(float),area*mask,optimize=True)
            cov=np.divide(100*occupied,passes[sel]*fixed[name],
                          out=np.full_like(occupied,np.nan),where=passes[sel]>0)
            if not np.isfinite(cov).all():raise ValueError(f'Invalid AMSR monthly coverage {name}')
            for yi,y in enumerate(years[sel]):
                for mi in range(12):
                    records[(int(y),mi+1,name)]=float(cov[yi,mi])
                    area_records[(int(y),mi+1,name)]=float(occupied[yi,mi]/passes[sel[yi],mi])
    return climatology(records,MATCH_YEARS,REGION_NAMES),area_records,fixed,fixed_total


def era5_spatial_seasonal():
    print('\nLoading ERA5 spatial masks, one month at a time...')
    records={}; area_records={}; fixed=None; full_area=None
    expected={(y,m) for y in range(FULL_YEARS[0],FULL_YEARS[1]+1) for m in range(1,13)}
    paths={}
    for p in ERA5_SPATIAL_DIR.glob('ERA5_IO_Spatial_*.nc'):
        match=re.fullmatch(r'ERA5_IO_Spatial_(\d{4})(\d{2})\.nc',p.name)
        if match:
            key=tuple(map(int,match.groups()))
            if key in expected:paths[key]=p
    missing=sorted(expected-set(paths))
    if missing:raise FileNotFoundError(f'Missing {len(missing)} ERA5 spatial months; first: {missing[:8]}')
    zero_summary={name:0 for name in REGION_NAMES+['Remaining IO']}
    for idx,(y,m) in enumerate(sorted(expected),1):
        with xr.open_dataset(paths[(y,m)]) as ds:
            if ds.sizes['time']!=calendar.monthrange(y,m)[1]*8:
                raise ValueError(f'Incorrect time length {y}-{m:02d}')
            if np.any(ds.status.values!=0):
                raise ValueError(f'Failed ERA5 snapshots {y}-{m:02d}')
            if not np.isclose(float(ds.attrs.get('wind_threshold_m_s',-1)),1):
                raise ValueError(f'Incorrect ERA5 threshold {y}-{m:02d}')
            lat=ds.latitude.values;lon=ds.longitude.values
            eligible=ds.eligible_ocean.values.astype(bool)
            masks,whole=masks_for(lat,lon,eligible)
            area=ds.cell_area_km2.values.astype(float)
            current_fixed={k:float((area*v).sum()) for k,v in masks.items()}
            if fixed is None:
                fixed=current_fixed;full_area=float((area*whole).sum())
            elif any(not np.isclose(fixed[k],current_fixed[k],rtol=1e-9) for k in fixed):
                raise ValueError(f'ERA5 region grid/mask changed at {y}-{m:02d}')
            valid=ds.valid_rainfree.values.astype(bool)
            calm=ds.calm_rainfree.values.astype(bool)
            if np.any(calm&~valid):raise ValueError(f'Calm outside valid mask {y}-{m:02d}')
            if np.any((valid|calm)&~whole[None,:,:]):
                raise ValueError(f'Non-eligible ERA5 cells flagged {y}-{m:02d}')
            for name,mask in masks.items():
                weight=area*mask
                den=np.einsum('tij,ij->t',valid,weight,optimize=True)
                num=np.einsum('tij,ij->t',calm,weight,optimize=True)
                good=den>0
                zero_summary[name]+=int((~good).sum())
                if not good.any():raise ValueError(f'No valid ERA5 observations {y}-{m:02d} {name}')
                # EXACT previous regional approach: mean of snapshot-wise percentages.
                records[(y,m,name)]=float(np.mean(100*num[good]/den[good]))
                # Mean calm area per scheduled 3-hourly snapshot (for contribution).
                area_records[(y,m,name)]=float(np.mean(num))
            den=np.einsum('tij,ij->t',valid,area*whole,optimize=True)
            num=np.einsum('tij,ij->t',calm,area*whole,optimize=True)
            if np.any(den<=0):raise ValueError(f'Whole basin zero denominator {y}-{m:02d}')
            records[(y,m,'Northern Indian Ocean')]=float(np.mean(100*num/den))
        if idx%36==0:print(f'  {idx}/{len(expected)} ERA5 months')
    reference=np.array([1.6121,2.2028,3.7552,4.9716,2.6888,1.3442,
                        1.0160,1.0851,2.0213,3.5540,2.7616,1.8740])
    basin=climatology(records,FULL_YEARS,['Northern Indian Ocean'])['Northern Indian Ocean'][0]
    maxdiff=float(np.max(np.abs(basin-reference)))
    print(f'Figure S1 full-basin consistency: maximum difference {maxdiff:.6f} pp')
    if maxdiff>0.005:raise AssertionError('ERA5 differs from existing basin climatology')
    print('ERA5 regional zero-denominator snapshot counts:',zero_summary)
    return (climatology(records,MATCH_YEARS,REGION_NAMES),
            climatology(records,FULL_YEARS,REGION_NAMES),area_records,fixed,full_area)


def report_seasonal(title,data):
    print('\n=== '+title+' ===')
    for name,(mean,std) in data.items():
        spring=int(np.argmax(mean[2:5])+2)
        autumn=int(np.argmax(mean[8:11])+8)
        print(f'{name:22s} spring {MONTH_LABELS[spring]} {mean[spring]:6.3f}% '
              f'| autumn {MONTH_LABELS[autumn]} {mean[autumn]:6.3f}% '
              f'| difference {mean[spring]-mean[autumn]:+6.3f} pp '
              f'| ratio {mean[spring]/mean[autumn]:5.2f}')
        print('  monthly: '+' '.join(f'{v:.2f}' for v in mean))


def report_contributions(title,area_records,years):
    print('\n=== Mean CALM AREA contributions: '+title+' ===')
    print('A contribution is a fraction of the total calm area, NOT a regional coverage %.')
    names=REGION_NAMES+['Remaining IO']
    for m in range(1,13):
        vals=np.array([np.mean([area_records[(y,m,n)] for y in range(years[0],years[1]+1)])
                       for n in names])
        total=vals.sum()
        if total<=0:raise ValueError('Nonpositive total area')
        shares=100*vals/total
        print(f'{MONTH_LABELS[m-1]} total {total:,.0f} km2 | '+
              ' | '.join(f'{n}: {v:.1f}%' for n,v in zip(names,shares)))
    for m in (4,10):
        print(f'  Above {MONTH_LABELS[m-1]} values indicate the relative geographical contribution.')


def plot_regions(amsr,era_match,era_full):
    fig,axes=plt.subplots(3,1,figsize=(12,11),sharex=True,sharey=True)
    panels=[(amsr,f'(a) AMSR2 patches ({MATCH_YEARS[0]}-{MATCH_YEARS[1]})'),
            (era_match,f'(b) ERA5 ({MATCH_YEARS[0]}-{MATCH_YEARS[1]})'),
            (era_full,f'(c) ERA5 ({FULL_YEARS[0]}-{FULL_YEARS[1]})')]
    x=np.arange(1,13)
    for ax,(data,title) in zip(axes,panels):
        for name in REGION_NAMES:
            mean,std=data[name]
            ax.plot(x,mean,'o-',color=COLORS[name],lw=2,ms=4,label=name)
            if SHOW_STD:ax.fill_between(x,np.maximum(0,mean-std),mean+std,
                                         color=COLORS[name],alpha=.12,lw=0)
        ax.set_title(title,loc='left',fontweight='bold')
        ax.set_ylabel('Calm-wind coverage (%)')
        ax.grid(alpha=.22,linestyle='--')
        ax.legend(ncol=2,fontsize=9,frameon=False,loc='upper right')
    axes[-1].set_xticks(x,MONTH_LABELS)
    axes[-1].set_xlabel('Month')
    fig.suptitle('Regional seasonal calm-wind coverage',fontsize=15)
    fig.tight_layout()
    return fig


def era5_threshold_monthly():
    print('\nLoading ERA5 merged threshold file...')
    with xr.open_dataset(ERA5_THRESH_FILE) as ds:
        da=ds.fraction.sel(region='indian',condition='rainfree')
        for t in THRESHOLDS:
            if not np.any(np.isclose(da.threshold.values,t)):
                raise ValueError(f'ERA5 threshold {t} missing')
        da=da.sel(threshold=list(THRESHOLDS))
        da=da.sel(time=slice(f'{FULL_YEARS[0]}-01-01',f'{FULL_YEARS[1]}-12-31T23:59:59'))
        if da.time.size==0:raise ValueError('No ERA5 threshold observations')
        if float(da.max(skipna=True))>1.000001:raise ValueError('ERA5 fraction units not 0-1')
        monthly=da.resample(time='MS').mean(skipna=True)*100
        records={}
        for t in THRESHOLDS:
            for stamp,value in monthly.sel(threshold=t).to_series().items():
                records[(int(stamp.year),int(stamp.month),float(t))]=float(value)
    return records


def amsr_threshold_monthly():
    print('\nReading raw AMSR2 daily LF winds for all 12 months...')
    records={}; cache=None
    for year in range(MATCH_YEARS[0],MATCH_YEARS[1]+1):
        for month in range(1,13):
            numer=np.zeros(len(THRESHOLDS),float);denom=0.;found=0
            for day in pd.date_range(f'{year}-{month:02d}-01',periods=calendar.monthrange(year,month)[1]):
                files=[]
                for sep in ('_','-'):
                    files.extend(glob.glob(str(AMSR_ROOT/str(year)/f'RSS_AMSR2_ocean_L3_daily{sep}{day:%Y-%m-%d}_v*.nc')))
                if not files:continue
                found+=1
                with xr.open_dataset(sorted(files)[-1]) as ds:
                    lat=ds.lat.values;lon=ds.lon.values
                    key=(len(lat),len(lon),float(lat[0]),float(lon[0]))
                    if cache is None or cache[0]!=key:
                        ld=ds.land_mask
                        if 'pass' in ld.dims:ld=ld.isel({'pass':0})
                        eligible=coastal_eligible(lat,lon,np.asarray(ld.values)>0.5)
                        _,whole=masks_for(lat,lon,eligible)
                        weights=area_grid(lat,lon)
                        cache=(key,whole,weights)
                    _,whole,weights=cache
                    for pid in (1,2):
                        def get(var):
                            arr=ds[var]
                            if 'pass' in arr.dims:arr=arr.sel({'pass':pid})
                            return np.asarray(arr.transpose('lat','lon').values)
                        wind=get('wind_speed_LF');rain=get('rain_rate')
                        ice=get('ice_mask') if 'ice_mask' in ds else np.zeros_like(wind)
                        noobs=get('noobs_mask') if 'noobs_mask' in ds else np.zeros_like(wind)
                        valid=whole&np.isfinite(wind)&np.isfinite(rain)&(ice==0)&(noobs==0)
                        if AMSR_RAINFREE:valid&=(rain==0)
                        denom+=float(weights[valid].sum())
                        for i,t in enumerate(THRESHOLDS):
                            numer[i]+=float(weights[valid&(wind<=t)].sum())
            if found==0 or denom<=0:raise ValueError(f'No AMSR data {year}-{month:02d}')
            for i,t in enumerate(THRESHOLDS):
                records[(year,month,t)]=100*numer[i]/denom
            print(f'AMSR2 {year}-{month:02d}: {found} daily files')
    return records


def threshold_stats(records,years):
    out={}
    for t in THRESHOLDS:
        a=np.array([[records[(y,m,t)] for m in range(1,13)]
                    for y in range(years[0],years[1]+1)],float)
        if not np.isfinite(a).all():raise ValueError(f'Incomplete threshold series {t}')
        out[t]=(a.mean(axis=0),a.std(axis=0,ddof=1))
    return out


def report_thresholds(title,stats):
    print('\n=== '+title+' threshold seasonal cycles ===')
    for t,(mean,std) in stats.items():
        s=int(np.argmax(mean[2:5])+2);a=int(np.argmax(mean[8:11])+8)
        print(f'<= {t:g} m/s | spring {MONTH_LABELS[s]} {mean[s]:.3f}% '
              f'| autumn {MONTH_LABELS[a]} {mean[a]:.3f}% '
              f'| spring/autumn {mean[s]/mean[a]:.3f} '
              f'| April-October {mean[3]-mean[9]:+.3f} pp')
        print('  monthly: '+' '.join(f'{v:.2f}' for v in mean))


def plot_thresholds(amsr,era):
    fig,axes=plt.subplots(2,1,figsize=(11,8),sharex=True)
    x=np.arange(1,13)
    for ax,stats,title in zip(axes,[amsr,era],
                              [f'(a) AMSR2 raw LF wind ({MATCH_YEARS[0]}-{MATCH_YEARS[1]})',
                               f'(b) ERA5 ({FULL_YEARS[0]}-{FULL_YEARS[1]})']):
        for t in THRESHOLDS:
            mean,std=stats[t]
            ax.plot(x,mean,'o-',lw=2,ms=4,color=THRESHOLD_COLORS[t],label=f'≤{t:g} m/s')
            if SHOW_STD:ax.fill_between(x,np.maximum(0,mean-std),mean+std,
                                         alpha=.12,color=THRESHOLD_COLORS[t],lw=0)
        ax.set_title(title,loc='left',fontweight='bold')
        ax.set_ylabel('Weak-wind coverage (%)')
        ax.grid(alpha=.22,linestyle='--')
        ax.legend(frameon=False,ncol=3)
    axes[-1].set_xticks(x,MONTH_LABELS)
    axes[-1].set_xlabel('Month')
    fig.suptitle('Northern Indian Ocean: wind-speed threshold seasonal cycles',fontsize=15)
    fig.tight_layout()
    return fig


def finish_figure(fig,filename):
    if SAVE_FIGURES:
        OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
        out=OUTPUT_DIR/filename
        fig.savefig(out,dpi=DPI,bbox_inches='tight')
        print('Saved:',out)
    if SHOW_PLOTS:plt.show()
    else:plt.close(fig)




def ocean_mask_era(lat,lon):
    # Same Natural Earth ocean-only method as the supplied Figure_06(2).py.
    import cartopy.feature as cfeature
    from shapely.ops import unary_union
    try:
        from shapely import contains_xy
    except ImportError:
        from shapely.vectorized import contains as contains_xy
    land=unary_union(list(cfeature.NaturalEarthFeature('physical','land','10m').geometries()))
    xx,yy=np.meshgrid(lon,lat)
    return ~np.asarray(contains_xy(land,xx,yy),dtype=bool)

def era5_wind_records():
    if not ERA5_WIND_FILE.is_file():raise FileNotFoundError(ERA5_WIND_FILE)
    print('Reading ERA5 monthly wind fields:',ERA5_WIND_FILE,flush=True)
    out={}
    with xr.open_dataset(ERA5_WIND_FILE) as ds:
        for key in ('WindSpeed_year_month','year','calendar_month','lat','lon'):
            if key not in ds:raise KeyError(f'Missing {key} in ERA5 file')
        lat=ds.lat.values;lon=ds.lon.values
        ocean=ocean_mask_era(lat,lon)
        masks=masks_for(lat,lon,ocean)[0]
        area=area_grid(lat,lon)
        years=np.asarray(ds.year.values,dtype=int)
        months=np.asarray(ds.calendar_month.values,dtype=int)
        if 'expected_snapshots' in ds and 'processed_snapshots' in ds:
            good=(ds.expected_snapshots.values==ds.processed_snapshots.values)
            if np.any(~good & (years>=WIND_ERA_YEARS[0]) & (years<=WIND_ERA_YEARS[1])):
                raise ValueError('Incomplete ERA5 year-month fields')
        da=ds['WindSpeed_year_month']
        for i,(year,month) in enumerate(zip(years,months)):
            if not (WIND_ERA_YEARS[0]<=year<=WIND_ERA_YEARS[1]):continue
            field=np.asarray(da.isel({da.dims[0]:i}).values,dtype=float)
            if field.shape!=area.shape:raise ValueError(f'Unexpected ERA5 wind shape {field.shape}')
            for name,mask in masks.items():
                valid=mask&np.isfinite(field)&(field>=0)
                den=area[valid].sum()
                if den<=0:raise ValueError(f'No valid ERA5 area {year}-{month} {name}')
                key=(int(year),int(month),name)
                if key in out:raise ValueError(f'Duplicate ERA5 month: {key}')
                out[key]=float(np.sum(field[valid]*area[valid])/den)
    return out

def amsr_wind_records():
    print('Reading AMSR2 raw LF winds (this may take several minutes)...',flush=True)
    out={}; cache=None
    for year in range(MATCH_YEARS[0],MATCH_YEARS[1]+1):
        for month in range(1,13):
            numerator={name:0.0 for name in REGION_NAMES}
            denominator={name:0.0 for name in REGION_NAMES}
            found=0
            for day in pd.date_range(f'{year}-{month:02d}-01',periods=calendar.monthrange(year,month)[1]):
                files=[]
                for sep in ('_','-'):
                    files.extend(glob.glob(str(AMSR_ROOT/str(year)/f'RSS_AMSR2_ocean_L3_daily{sep}{day:%Y-%m-%d}_v*.nc')))
                if not files:continue
                found+=1
                with xr.open_dataset(sorted(files)[-1]) as ds:
                    lat=np.asarray(ds.lat.values,float)
                    lon=np.asarray(ds.lon.values,float)
                    gridkey=(len(lat),len(lon),float(lat[0]),float(lon[0]))
                    if cache is None or cache[0]!=gridkey:
                        ld=ds.land_mask
                        if 'pass' in ld.dims:ld=ld.isel({'pass':0})
                        land=np.asarray(ld.transpose('lat','lon').values)>0.5
                        yy,xx=np.meshgrid(lat,lon,indexing='ij')
                        tree=cKDTree(xyz(yy[land],xx[land]))
                        chord=2*np.sin(COAST_BUFFER_KM/(2*R_KM))
                        distance,_=tree.query(xyz(yy.ravel(),xx.ravel()),distance_upper_bound=chord)
                        eligible=(~land)&(~np.isfinite(distance.reshape(land.shape)))
                        masks=masks_for(lat,lon,eligible)[0]
                        masks = {name: masks[name] for name in REGION_NAMES}
                        weights=area_grid(lat,lon)
                        cache=(gridkey,masks,weights)
                    _,masks,weights=cache
                    for pid in (1,2):
                        def get(name):
                            var=ds[name]
                            if 'pass' in var.dims:var=var.sel({'pass':pid})
                            return np.asarray(var.transpose('lat','lon').values)
                        wind=get('wind_speed_LF')
                        ice=get('ice_mask') if 'ice_mask' in ds else np.zeros_like(wind)
                        noobs=get('noobs_mask') if 'noobs_mask' in ds else np.zeros_like(wind)
                        valid=np.isfinite(wind)&(wind>=0)&(ice==0)&(noobs==0)
                        if WIND_AMSR_RAINFREE:
                            rain=get('rain_rate')
                            valid &= np.isfinite(rain)&(rain==0)
                        for name,mask in masks.items():
                            sel=valid&mask
                            denominator[name]+=float(weights[sel].sum())
                            numerator[name]+=float((weights[sel]*wind[sel]).sum())
            if not found:raise ValueError(f'No AMSR2 daily files for {year}-{month:02d}')
            for name in REGION_NAMES:
                if denominator[name]<=0:raise ValueError(f'No valid AMSR2 area for {year}-{month:02d} {name}')
                out[(year,month,name)]=numerator[name]/denominator[name]
            print(f'AMSR2 {year}-{month:02d}: {found} daily files',flush=True)
    return out



# ----------------------- SI FIGURE STYLING -----------------------
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10,
    'axes.labelsize': 11, 'axes.labelweight': 'bold',
    'axes.titlesize': 12, 'axes.titleweight': 'bold',
    'xtick.labelsize': 10, 'ytick.labelsize': 10,
    'legend.fontsize': 9, 'savefig.facecolor': 'white',
    'figure.facecolor': 'white',
})


def style_axis(ax, ylabel, bottom=False):
    ax.set_xlim(0.7, 12.3)
    ax.set_xticks(np.arange(1, 13), MONTH_LABELS)
    ax.set_ylabel(ylabel)
    ax.grid(axis='y', color='0.88', lw=0.7, linestyle='--')
    ax.set_axisbelow(True)
    for edge in ('top', 'right'):
        ax.spines[edge].set_visible(False)
    if bottom:
        ax.set_xlabel('Month')


def regional_figure(amsr_coverage, era_coverage, amsr_wind, era_wind):
    # Two rows (coverage, wind) by two columns (AMSR2, ERA5).
    # This keeps both regional metrics together without an unnecessary matched-era panel.
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), sharex=True,
                             gridspec_kw={'hspace': 0.22, 'wspace': 0.19})
    panels = [
        (axes[0,0], amsr_coverage, '(a) AMSR2 calm-wind coverage (2013–2023)', 'Calm-wind coverage (%)', True),
        (axes[0,1], era_coverage, '(b) ERA5 calm-wind coverage (1980–2025)', 'Calm-wind coverage (%)', True),
        (axes[1,0], amsr_wind, '(c) AMSR2 mean wind speed (2013–2023)', 'Mean 10 m wind speed (m s$^{-1}$)', False),
        (axes[1,1], era_wind, '(d) ERA5 mean wind speed (1980–2024)', 'Mean 10 m wind speed (m s$^{-1}$)', False),
    ]
    for ax, data, title, ylabel, is_coverage in panels:
        for region in REGION_NAMES:
            mean, std = data[region]
            ax.plot(np.arange(1,13), mean, '-o', color=COLORS[region],
                    lw=1.9, ms=3.6, label=region)
            if SHOW_STD:
                lower = np.maximum(0, mean-std) if is_coverage else mean-std
                ax.fill_between(np.arange(1,13), lower, mean+std,
                                color=COLORS[region], alpha=0.12, lw=0)
        ax.set_title(title, loc='left', pad=10)
        style_axis(ax, ylabel, bottom=(ax in axes[1]))
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(top=0.91, bottom=0.09, left=0.09, right=0.98)
    return fig


def threshold_figure(amsr, era):
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 7.0), sharex=True,
                             gridspec_kw={'hspace': 0.23})
    for ax, data, title in zip(axes, [amsr, era],
                               ['(a) AMSR2 low-frequency winds (2013–2023)',
                                '(b) ERA5 (1980–2025)']):
        for threshold in THRESHOLDS:
            mean, std = data[threshold]
            ax.plot(np.arange(1,13), mean, '-o', lw=2.0, ms=4,
                    color=THRESHOLD_COLORS[threshold],
                    label=f'≤{threshold:g} m s$^{{-1}}$')
            if SHOW_STD:
                ax.fill_between(np.arange(1,13), np.maximum(0, mean-std), mean+std,
                                color=THRESHOLD_COLORS[threshold], alpha=0.13, lw=0)
        ax.set_title(title, loc='left', pad=10)
        style_axis(ax, 'Weak-wind coverage (%)', bottom=(ax is axes[-1]))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(top=0.91, bottom=0.1, left=0.1, right=0.98)
    return fig


def save_si(fig, stem):
    if SAVE_FIGURES:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        for ext in ('png', 'pdf'):
            path = OUTPUT_DIR / f'{stem}.{ext}'
            fig.savefig(path, dpi=DPI, bbox_inches='tight')
            print('Saved:', path)
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close(fig)


def main():
    # Figure S2: regional coverage and wind speed.
    amsr_cov, amsr_areas, _, _ = amsr_patch_seasonal()
    _, era_cov, era_areas, _, _ = era5_spatial_seasonal()
    amsr_wind = climatology(amsr_wind_records(), MATCH_YEARS, REGION_NAMES)
    era_wind = climatology(era5_wind_records(), WIND_ERA_YEARS, REGION_NAMES)
    report_seasonal('AMSR2 regional coverage', amsr_cov)
    report_seasonal('ERA5 regional coverage', era_cov)
    report_contributions('AMSR2 2013–2023', amsr_areas, MATCH_YEARS)
    report_contributions('ERA5 1980–2025', era_areas, FULL_YEARS)
    print('\nRegional mean wind speeds, April and October:')
    for region in REGION_NAMES:
        a=amsr_wind[region][0]; e=era_wind[region][0]
        print(f'{region:24s} AMSR2: Apr {a[3]:.2f}, Oct {a[9]:.2f}; '
              f'ERA5: Apr {e[3]:.2f}, Oct {e[9]:.2f} m/s')
    save_si(regional_figure(amsr_cov, era_cov, amsr_wind, era_wind),
            'Figure_S2_Regional_Seasonal_Cycles')

    # Figure S3: wind threshold sensitivity (raw AMSR2, ERA5 merged).
    if RUN_THRESHOLD_FIGURE:
        era_threshold = threshold_stats(era5_threshold_monthly(), FULL_YEARS)
        amsr_threshold = threshold_stats(amsr_threshold_monthly(), MATCH_YEARS)
        report_thresholds('AMSR2 raw LF wind', amsr_threshold)
        report_thresholds('ERA5', era_threshold)
        save_si(threshold_figure(amsr_threshold, era_threshold),
                'Figure_S3_Wind_Threshold_Sensitivity')
    print('\nDone. Inputs unchanged.')


if __name__ == '__main__':
    main()
