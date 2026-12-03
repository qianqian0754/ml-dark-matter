"""Matched maps, signed deltas, halo-mean profiles, and uncertainty plots."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
from .geometry import Geometry
from .io import read_json,write_csv

COLORS={'identity':'#8a8a8a','gaussian':'#e9a23b','log_affine':'#9b6bd3','simple_function':'#ba5d21',
        'unet':'#246ea0','cnn':'#198b78','random_forest':'#c34869'}
LABELS={'identity':'Identity','gaussian':'Gaussian','log_affine':'Log-affine','simple_function':'Simple function',
        'unet':'U-Net','cnn':'CNN','random_forest':'Random forest'}

def halo_average(values,halos):
    return np.stack([values[halos==h].mean(0) for h in np.unique(halos)])

def save(fig,path):
    fig.savefig(path.with_suffix('.png'),dpi=160)
    fig.savefig(path.with_suffix('.pdf'))
    plt.close(fig)

def plot_run(out):
    out=Path(out); folder=out/'test'; dest=folder/'figures'; dest.mkdir(parents=True,exist_ok=True)
    protocol=read_json(out/'protocol.json'); config=protocol['config']; geo=Geometry(bin_width=config['radial_bin_width'])
    with np.load(folder/'predictions.npz',allow_pickle=False) as f:
        data={k:f[k] for k in f.files}
    x,y,halos=data['cdm'],data['sidm_true'],data['halo']
    names=[name for name in COLORS if name in data]
    prefix='SYNTHETIC PIPELINE CHECK - NOT SCIENTIFIC RESULTS | ' if config['purpose']!='formal' else ''
    # Select by original row, not error, visual quality, or target morphology.
    example=int(np.argmin(data['row']))
    shown=[n for n in ('simple_function','unet','cnn','random_forest') if n in names]
    count=2+len(shown)
    fig,axes=plt.subplots(3,count,figsize=(2.5*count,7.8),layout='constrained',squeeze=False)
    values=np.r_[np.log10(x[example]).ravel(),np.log10(y[example]).ravel()]
    low,high=np.quantile(values,[.005,.995])
    for c,sigma in enumerate((.1,.3,1.)):
        arrays=[x[example],y[example,c],*[data[n][example,c] for n in shown]]
        for j,arr in enumerate(arrays):
            art=axes[c,j].imshow(np.log10(arr),origin='lower',cmap='magma',vmin=low,vmax=high,interpolation='nearest')
            axes[c,j].set(xticks=[],yticks=[])
        axes[c,0].set_ylabel(f'SIDM {sigma:g}')
    for ax,title in zip(axes[0],['Input CDM','Matched SIDM',*[LABELS[n] for n in shown]]): ax.set_title(title)
    fig.colorbar(art,ax=axes.ravel().tolist(),location='bottom',shrink=.65,label='log10(native projected map value)')
    fig.suptitle(prefix+f'Example row {data["row"][example]}, {halos[example]}, projection {data["projection"][example]}')
    save(fig,dest/'example_maps')
    fig,axes=plt.subplots(3,1+len(shown),figsize=(2.9*(1+len(shown)),7.8),layout='constrained',squeeze=False)
    all_delta=np.stack([y[example]-x[example],*[data[n][example]-x[example] for n in shown]])
    lim=max(float(np.quantile(abs(all_delta),.995)),1.); threshold=max(lim*.01,1e-12)
    norm=SymLogNorm(linthresh=threshold,vmin=-lim,vmax=lim)
    for c,sigma in enumerate((.1,.3,1.)):
        for j,arr in enumerate(all_delta):
            art=axes[c,j].imshow(arr[c],origin='lower',cmap='RdBu_r',norm=norm,interpolation='nearest')
            axes[c,j].set(xticks=[],yticks=[])
        axes[c,0].set_ylabel(f'SIDM {sigma:g}')
    for ax,title in zip(axes[0],['True SIDM - CDM',*[LABELS[n]+' - CDM' for n in shown]]): ax.set_title(title)
    fig.colorbar(art,ax=axes.ravel().tolist(),location='bottom',shrink=.7,label='Signed additive change in native values (symmetric log colors)')
    fig.suptitle(prefix+'Identical signed color scale; red = increase, blue = decrease')
    save(fig,dest/'example_signed_deltas')
    xp=geo.profile(x); yp=geo.profile(y); predicted={n:geo.profile(data[n]) for n in names}
    hp=halo_average(yp,halos); hx=halo_average(xp,halos)
    fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained',sharex=True)
    rng=np.random.default_rng(2026); boot=rng.integers(len(hp),size=(1000,len(hp)))
    radial_records=[]
    for c,sigma in enumerate((.1,.3,1.)):
        axes[0,c].plot(geo.centers,hx.mean(0),color='.5',ls=':',label='CDM')
        axes[0,c].plot(geo.centers,hp[:,c].mean(0),color='black',lw=2,label='Matched SIDM')
        ci=np.quantile(hp[boot,c].mean(1),[.025,.975],axis=0)
        axes[0,c].fill_between(geo.centers,*ci,color='black',alpha=.12,label='Truth mean 95% halo CI')
        for n in names:
            p=predicted[n]; hpred=halo_average(p,halos)
            axes[0,c].plot(geo.centers,hpred[:,c].mean(0),color=COLORS[n],label=LABELS[n])
            # Average absolute per-halo annular error; signed errors cannot cancel between halos.
            err=halo_average(100*abs(p[:,c]-yp[:,c])/xp,halos).mean(0)
            axes[1,c].plot(geo.centers,err,color=COLORS[n])
            for b,r in enumerate(geo.centers):
                radial_records.append(dict(model=n,sigma=sigma,r_pixels=float(r),cdm_mean=float(hx[:,b].mean()),
                    sidm_mean=float(hp[:,c,b].mean()),prediction_mean=float(hpred[:,c,b].mean()),mean_absolute_change_error_pp=float(err[b])))
        axes[0,c].set(title=f'SIDM {sigma:g}',yscale='log',ylabel='Annular mean native map value')
        axes[1,c].set(xlabel='Projected radius [pixels]',ylabel='Mean absolute annular error / CDM [%]')
        for ax in axes[:,c]: ax.grid(alpha=.18)
    axes[0,2].legend(fontsize=8)
    fig.suptitle(prefix+'Projected annular means and per-halo radial errors')
    save(fig,dest/'density_profiles'); write_csv(folder/'radial_profiles.csv',radial_records)
    fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained',sharex=True)
    for c,sigma in enumerate((.1,.3,1.)):
        true=halo_average(100*(yp[:,c]-xp)/xp,halos).mean(0)
        axes[0,c].plot(geo.centers,true,color='black',lw=2,label='Matched SIDM')
        for n in names:
            change=halo_average(100*(predicted[n][:,c]-xp)/xp,halos).mean(0)
            axes[0,c].plot(geo.centers,change,color=COLORS[n],label=LABELS[n])
            axes[1,c].plot(geo.centers,change-true,color=COLORS[n])
        axes[0,c].set(title=f'SIDM {sigma:g}',ylabel='Annular (SIDM - CDM) / CDM [%]')
        axes[1,c].set(xlabel='Projected radius [pixels]',ylabel='Mean signed change error [percentage points]')
        for ax in axes[:,c]: ax.axhline(0,color='.6',lw=.7); ax.grid(alpha=.18)
    axes[0,2].legend(fontsize=8); fig.suptitle(prefix+'Relative change and signed residual (distinct from absolute error)')
    save(fig,dest/'relative_changes')
    fig,axes=plt.subplots(2,3,figsize=(14,8),layout='constrained',sharex=True)
    for c,sigma in enumerate((.1,.3,1.)):
        truth=halo_average(yp[:,c]-xp,halos).mean(0)
        axes[0,c].plot(geo.centers,truth,color='black',lw=2,label='True SIDM - CDM')
        for n in names:
            delta=halo_average(predicted[n][:,c]-xp,halos).mean(0)
            axes[0,c].plot(geo.centers,delta,color=COLORS[n],label=LABELS[n])
            axes[1,c].plot(geo.centers,delta-truth,color=COLORS[n])
        axes[0,c].set(title=f'SIDM {sigma:g}',ylabel='Annular SIDM - CDM [native values]')
        axes[1,c].set(xlabel='Projected radius [pixels]',ylabel='Predicted delta - true delta [native values]')
        for ax in axes[:,c]: ax.axhline(0,color='.6',lw=.7); ax.grid(alpha=.18)
    axes[0,2].legend(fontsize=8); fig.suptitle(prefix+'Additive difference profiles in original map units')
    save(fig,dest/'native_delta_profiles')
    sector_values=[]
    for c in range(3):
        sector_values.append(np.array([[halo_average(100*np.abs(data[n][:,c]-y[:,c])[:,m].mean(1)/y[:,c][:,m].mean(1),halos).mean()
                                       for m in geo.sectors] for n in names]))
    fig,axes=plt.subplots(1,3,figsize=(14,5.5),layout='constrained'); vmax=float(np.max(sector_values))
    for c,ax in enumerate(axes):
        artist=ax.imshow(sector_values[c],vmin=0,vmax=vmax,cmap='YlOrRd',aspect='auto')
        ax.set(title=f'SIDM {(.1,.3,1.)[c]:g}',xticks=np.arange(8),xticklabels=[f'{45*k}-{45*(k+1)}' for k in range(8)],
               yticks=np.arange(len(names)),yticklabels=[LABELS[n] for n in names],xlabel='Direction sector [degrees]')
        ax.tick_params(axis='x',rotation=45)
    fig.colorbar(artist,ax=axes.ravel().tolist(),location='bottom',label='Pixel absolute error / sector mean truth [%]')
    fig.suptitle(prefix+'Directional error without positive/negative cancellation')
    save(fig,dest/'sector_errors')
    with (folder/'summary.csv').open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    fig,axes=plt.subplots(1,3,figsize=(14,5.5),layout='constrained')
    for ax,metric,title in zip(axes,['log10_mae','pixel_mape_pct','radial_change_mae_pp'],['Log10 MAE [dex]','Pixel MAPE [%]','Radial change MAE [pp]']):
        for k,sigma in enumerate((.1,.3,1.)):
            selected=[next(r for r in rows if r['model']==n and float(r['sigma'])==sigma and r['metric']==metric) for n in names]
            mean=np.array([float(r['mean']) for r in selected]); lo=np.array([float(r['ci_low']) for r in selected]); hi=np.array([float(r['ci_high']) for r in selected])
            ax.errorbar(mean,np.arange(len(names))+(k-1)*.17,xerr=np.maximum(np.stack((mean-lo,hi-mean)),0),fmt='o',markersize=4,label=f'SIDM {sigma:g}',capsize=2)
        ax.set(yticks=np.arange(len(names)),yticklabels=[LABELS[n] for n in names],xlabel=title); ax.invert_yaxis(); ax.grid(axis='x',alpha=.2)
    axes[2].legend(); fig.suptitle(prefix+'Matched test halos; 95% halo bootstrap intervals')
    save(fig,dest/'model_comparison')
    selected=read_json(out/'selection.json')['choices']
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    for family in ('unet','cnn'):
        if family not in selected: continue
        candidate=selected[family]['candidate']; first=True
        for job in protocol['jobs']:
            name=f'{job["family"]}__{job["kind"]}__radial{job["radial_weight"]:g}'
            if name!=candidate: continue
            history=read_json(out/'cv'/f'job_{job["job_id"]:04d}'/'history.json')
            epoch=[r['epoch'] for r in history]
            for ax,key in zip(axes,('training_objective','validation_score')):
                ax.plot(epoch,[r[key] for r in history],color=COLORS[family],alpha=.45,
                        marker='o' if len(epoch)==1 else None,label=LABELS[family] if first else None)
            first=False
    axes[0].set(xlabel='Epoch',ylabel='Training objective (representation dependent)',title='Selected configurations: all folds/seeds')
    axes[1].set(xlabel='Epoch',ylabel=config['primary_metric'],title='Common validation metric')
    for ax in axes: ax.legend(); ax.grid(alpha=.2)
    fig.suptitle(prefix+'Training dynamics; each curve is one fold and seed')
    save(fig,dest/'training_dynamics')
