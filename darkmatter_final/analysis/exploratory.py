"""Development-only characterization of density, radial structure and central responses."""
import numpy as np
import matplotlib.pyplot as plt

from ..artifacts.provenance import implementation, publication
from ..evaluation.aggregation import reduce_halos
from ..evaluation.metrics import Evaluation
from ..experiments.benchmark import chosen_examples
from ..config import BENCHMARK
from ..io import SIGMAS, digest, write_csv, write_json


def explore(source,out):
    if out.resolve().is_relative_to(source.path.resolve()) or source.path.resolve().is_relative_to(out.resolve()):
        raise ValueError('EDA output must be separate from the prepared cache')
    identity=dict(operation='development-eda',smoke=source.smoke,implementation=implementation(__file__),
                  cache_receipt_sha256=digest(source.path/'completion.json'))
    with publication(out,identity) as tmp:
        if tmp is not None:
            _analyse(source,tmp,identity)


def _analyse(source,out,identity):
    meta,geometry=source.meta,source.geometry
    dev=np.flatnonzero(meta['fold']>=0)
    rows, profiles, cores, reps=[],[],[],[]
    for z in np.unique(meta['redshift'][dev]):
        subset=dev[meta['redshift'][dev]==z]
        rows.append(dict(redshift=float(z),halos=len(np.unique(meta['halo'][subset])),projections=len(subset)))
    lo,hi=np.full(4,np.inf),np.full(4,-np.inf)
    rel_lo,rel_hi=np.full(3,np.inf),np.full(3,-np.inf)
    batches=list(np.array_split(dev,max(1,int(np.ceil(len(dev)/96)))))
    for part in batches:
        maps=source.maps[part]
        log=np.log10(maps)
        lo=np.minimum(lo,log.min(axis=(0,2,3)))
        hi=np.maximum(hi,log.max(axis=(0,2,3)))
        relative=100*(maps[:,1:]/maps[:,:1]-1.)
        rel_lo=np.minimum(rel_lo,relative.min(axis=(0,2,3)))
        rel_hi=np.maximum(rel_hi,relative.max(axis=(0,2,3)))
    density_bins=np.linspace(lo.min(),hi.max(),81)
    response_bins=np.linspace(np.minimum(rel_lo.min(),0.),np.maximum(rel_hi.max(),1.),81)
    density=np.zeros((4,80),dtype=np.int64)
    response=np.zeros((3,80),dtype=np.int64)
    proxies=[]
    for part in batches:
        maps=source.maps[part]
        for channel in range(4):
            density[channel]+=np.histogram(np.log10(maps[:,channel]),density_bins)[0]
        for channel in range(3):
            response[channel]+=np.histogram(100*(maps[:,1+channel]/maps[:,0]-1),response_bins)[0]
    for fold in range(5):
        idx=np.flatnonzero(meta['fold']==fold)
        maps=source.maps[idx]
        cdm,targets=maps[:,0],maps[:,1:]
        halo,views=meta['halo'][idx],meta['projection'][idx]
        evaluation=Evaluation(cdm,targets,geometry,BENCHMARK['gaussian'])
        profiles.extend(reduce_halos(evaluation.radial(evaluation.truth_profile),halo,views)[1])
        cores.extend(reduce_halos(evaluation.truth_core,halo,views)[1])
        ids, mass=reduce_halos(cdm.sum((-2,-1),dtype=np.float64),halo,views)
        proxies.extend(dict(halo=h,fold=fold,cdm_mass_proxy=float(v)) for h,v in zip(ids,mass))
        case=chosen_examples(cdm,halo,views,meta['row'][idx],fold)[1]
        if fold==0:
            example=maps[case.pop('position')].copy()
            reps.append(case)
    profile=np.mean(profiles,axis=0)
    central=np.mean(cores,axis=0)
    labels=('CDM',*(f'SIDM {s:g}' for s in SIGMAS))
    write_csv(out/'counts.csv',rows)
    write_csv(out/'mass_proxy.csv',proxies)
    write_csv(out/'radial_relative.csv',[dict(sigma=s,radius=float(r),response_pp=float(profile[j,k]))
              for j,s in enumerate(SIGMAS) for k,r in enumerate(geometry.centers)])
    write_csv(out/'central_response.csv',[dict(sigma=s,central_reduction_pp=float(central[j]))
              for j,s in enumerate(SIGMAS)])
    write_csv(out/'density_histogram.csv',[dict(field=label,lo=float(a),hi=float(b),count=int(n))
              for label,counts in zip(labels,density)
              for a,b,n in zip(density_bins[:-1],density_bins[1:],counts)])
    write_csv(out/'relative_change_histogram.csv',[dict(field=label,lo=float(a),hi=float(b),count=int(n))
              for label,counts in zip(labels[1:],response)
              for a,b,n in zip(response_bins[:-1],response_bins[1:],counts)])
    write_json(out/'provenance.json',dict(**identity,shape=source.summary['shape'],representative=reps[0],
               halos=len(proxies),projections=len(dev),figures=['distributions','radial_and_central','matched_maps']))
    with plt.rc_context({'pdf.fonttype':42,'font.size':9}):
        fig,axes=plt.subplots(1,3,figsize=(11,3.3),layout='constrained')
        for label,counts in zip(labels,density):
            axes[0].stairs(counts,density_bins,label=label)
        for label,counts in zip(labels[1:],response):
            axes[1].stairs(counts,response_bins,label=label)
        for ax,x in zip(axes[:2],('Log₁₀ density','SIDM relative change (pp)')):
            ax.set(xlabel=x,ylabel='Pixel count',yscale='log')
            ax.legend(frameon=False)
        axes[2].hist(np.log10([r['cdm_mass_proxy'] for r in proxies]),bins=25,color='#207c73')
        axes[2].set(xlabel='Log₁₀ of CDM mass proxy',ylabel='Snapshot halos')
        _save(fig,out/'distributions')
        fig,axes=plt.subplots(1,2,figsize=(7.8,3.3),layout='constrained')
        for j,s in enumerate(SIGMAS):
            axes[0].plot(geometry.centers,profile[j],label=f'SIDM {s:g}')
        axes[0].set(xlabel='Radius (px)',ylabel='Mean relative density change (pp)')
        axes[0].legend(frameon=False)
        axes[1].plot(SIGMAS,central,'o-',color='#207c73')
        axes[1].set(xlabel='Cross-section (cm²/g)',ylabel='Mean central density reduction (pp)',xticks=SIGMAS)
        _save(fig,out/'radial_and_central')
        fig,axes=plt.subplots(1,4,figsize=(8.3,2.55),layout='constrained')
        low,high=np.percentile(np.log10(example),[1,99])
        for ax,label,maps in zip(axes,labels,example):
            item=ax.imshow(np.log10(maps),interpolation='nearest',vmin=low,vmax=high)
            ax.set_title(label)
            ax.axis('off')
        fig.colorbar(item,ax=axes,label='Log₁₀ density (dex)',fraction=.025,pad=.024)
        _save(fig,out/'matched_maps')
    (out/'README.md').write_text(
        '# Development data characterization\n\n'
        'The log-density distributions make the native dynamic range visible. All three projections of a '
        'snapshot halo share one fold, which keeps related images together. The annular and central responses '
        'motivate modeling the radial component separately. The matched maps show local spatial structure beyond '
        'the population-average radial changes, motivating a scale-separated reconstruction.\n',
        encoding='utf-8')


def _save(fig,base):
    fig.savefig(base.with_suffix('.pdf'),bbox_inches='tight')
    fig.savefig(base.with_suffix('.png'),dpi=300,bbox_inches='tight')
    plt.close(fig)
