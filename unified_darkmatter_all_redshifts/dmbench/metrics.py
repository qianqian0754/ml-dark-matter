"""Float64 per-image metrics and equal-halo aggregation with paired bootstrap."""
import numpy as np
from .io import SIGMAS

def correlation(a,b):
    a=np.asarray(a,dtype=float).ravel(); b=np.asarray(b,dtype=float).ravel()
    a=a-a.mean(); b=b-b.mean()
    den=np.sqrt(np.sum(a*a)*np.sum(b*b))
    return float(np.sum(a*b)/den) if den>0 else None

def score_map(x,y,p,geometry):
    x,y,p=(np.asarray(a,dtype=float) for a in (x,y,p))
    if not all(np.isfinite(a).all() and (a>0).all() for a in (x,y,p)):
        raise ValueError('Metrics require finite strictly positive reconstructed maps')
    e=p-y; le=np.log10(p)-np.log10(y)
    xd,yd,pd=geometry.profile(np.stack((x,y,p)))
    true_relative=(y-x)/x; pred_relative=(p-x)/x
    result=dict(log10_mae=float(abs(le).mean()),log10_rmse=float(np.sqrt(np.square(le).mean())),
        pixel_mape_pct=float(100*np.mean(abs(e)/y)),raw_mae=float(abs(e).mean()),
        raw_rmse=float(np.sqrt(np.square(e).mean())),signed_bias=float(e.mean()),
        radial_raw_mae=float(abs(pd-yd).mean()),radial_change_mae_pp=float(100*np.mean(abs(pd-yd)/xd)),
        pixel_relative_delta_mae_pp=float(100*np.mean(abs(e)/x)),
        total_map_sum_error_pct=float(100*abs(p.sum()/y.sum()-1)),
        delta_correlation=correlation(pred_relative,true_relative),
        delta_std_ratio=float(np.std(pred_relative)/np.std(true_relative)) if np.std(true_relative)>0 else None,
        delta_l1_skill=1-float(abs(e).sum()/abs(y-x).sum()) if abs(y-x).sum()>0 else None,
        sector_mean_error_pct=float(np.mean([100*abs(e[m].mean())/y[m].mean() for m in geometry.sectors])),
        sector_pixel_error_pct=float(np.mean([100*abs(e[m]).mean()/y[m].mean() for m in geometry.sectors])))
    for name,m in geometry.regions.items():
        result[name+'_mean_error_pct']=float(100*abs(e[m].mean())/y[m].mean()) if m.any() else None
        result[name+'_pixel_mape_pct']=float(100*np.mean(abs(e[m])/y[m])) if m.any() else None
    return result

def evaluate_arrays(x,y,p,meta,indices,geometry,model,seed=None,raw_nonpositive=None):
    records=[]
    for j,index in enumerate(indices):
        for c,sigma in enumerate(SIGMAS):
            rec=dict(model=model,seed=seed,row=int(meta['row'][index]),halo=str(meta['halo'][index]),
                     projection=int(meta['projection'][index]),sigma=sigma,**score_map(x[j],y[j,c],p[j,c],geometry))
            if 'redshift' in meta:
                rec['redshift']=float(meta['redshift'][index])
            if raw_nonpositive is not None:
                rec['projected_pixels_pct']=float(100*np.mean(raw_nonpositive[j,c]))
            records.append(rec)
    return records

def grouped_values(records,metric):
    groups={}
    for r in records:
        if r[metric] is not None and np.isfinite(r[metric]):
            groups.setdefault(str(r['halo']),[]).append(float(r[metric]))
    return {h:float(np.mean(v)) for h,v in sorted(groups.items())}

def mean_score(records,metric):
    values=grouped_values(records,metric)
    if not values:
        raise ValueError(f'No valid observations for {metric}')
    return float(np.mean(list(values.values())))

def bootstrap(values,seed=2026,n=1000):
    values=np.asarray(values,dtype=float)
    if values.ndim!=1 or len(values)==0 or not np.isfinite(values).all():
        raise ValueError('Bootstrap needs finite halo observations')
    rng=np.random.default_rng(seed)
    means=values[rng.integers(len(values),size=(n,len(values)))].mean(1)
    return float(values.mean()),*[float(v) for v in np.quantile(means,[.025,.975])]

def summarize(records,metrics):
    table=[]
    for model in sorted({r['model'] for r in records}):
        for sigma in SIGMAS:
            subset=[r for r in records if r['model']==model and r['sigma']==sigma]
            for metric in metrics:
                vals=grouped_values(subset,metric)
                if vals:
                    mean,low,high=bootstrap(list(vals.values()))
                    table.append(dict(model=model,sigma=sigma,metric=metric,mean=mean,ci_low=low,ci_high=high,
                                      n_halos=len(vals),n_maps=len(subset)))
    return table

def paired_differences(records,model,reference,metrics):
    table=[]
    for sigma in SIGMAS:
        a=[r for r in records if r['model']==model and r['sigma']==sigma]
        b=[r for r in records if r['model']==reference and r['sigma']==sigma]
        for metric in metrics:
            ga,gb=grouped_values(a,metric),grouped_values(b,metric)
            common=sorted(set(ga)&set(gb))
            if common:
                mean,low,high=bootstrap([ga[k]-gb[k] for k in common])
                table.append(dict(model=model,reference=reference,sigma=sigma,metric=metric,
                                  mean_difference=mean,ci_low=low,ci_high=high,n_paired_halos=len(common)))
    return table
