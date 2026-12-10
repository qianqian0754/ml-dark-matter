"""Frozen map, profile, physical-response and ablation figures."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

from ...io import SIGMAS
from ...structure_metrics import high_pass
from .metrics import METRICS, LABELS, RESPONSES
from .protocol import BALANCE, GROUPS, MULTI, TV

NAMES = {'cdm':'CDM','truth':'True SIDM','identity':'Identity','rf':'Random Forest','unet':'Archived Original U-Net',
         'e1-full':'Stage 3 E1','h1':'H1','h2-full':'H2-full','matched-unet':'Matched U-Net',
         'p4':'Empirical P4','radial-expert':'Radial Expert'}


def label(name):
    return NAMES.get(name,name.replace('padt-','PADT-'))


def save(fig,folder,stem,smoke):
    folder.mkdir(parents=True,exist_ok=True)
    if smoke:
        engine = fig.get_layout_engine()
        if engine is not None and isinstance(engine,matplotlib.layout_engine.ConstrainedLayoutEngine):
            engine.set(rect=(0,.04,1,.96))
        fig.text(.01,.008,'Development smoke test | reduced training and cohort',fontsize=8)
    for ext in ('png','pdf'):
        fig.savefig(folder/f'{stem}.{ext}',dpi=95 if smoke else 220,facecolor='white')
    plt.close(fig)


def examples(x, meta, idx, fold):
    halos = meta['halo'][idx].astype(str)
    mass = x.sum((-2,-1),dtype=np.float64)
    ranked = sorted((float(mass[halos==h].mean()),h,int(np.flatnonzero((halos==h)&(meta['projection'][idx]==0))[0]))
                    for h in np.unique(halos))
    result = []
    for cat,q in (('low',.1),('median',.5),('high',.9)):
        rank = int(np.floor(q*(len(ranked)-1)+.5))
        proxy,halo,i = ranked[rank]
        result.append(dict(fold=fold,mass_category=cat,rank=rank,halo=halo,row=int(meta['row'][idx[i]]),
                           projection=0,cdm_mass_proxy=proxy,index=i))
    return result


def limits(cdm, truth):
    lx,ly = np.log10(cdm),np.log10(truth)
    density = np.quantile(np.stack((lx,ly)),[.01,.99])
    if density[1]==density[0]:
        density = np.mean(density)+np.asarray([-1e-6,1e-6])
    half = [max(1e-6,float(np.quantile(np.abs(z),.99))) for z in
            (100*(truth/cdm-1), lx-ly, high_pass(np.stack((lx,ly))))]
    return [Normalize(*density), *[Normalize(-a,a) for a in half]]


def maps(folder, case, fields, smoke):
    fold,cat = case['fold'],case['mass_category']
    cdm = fields['cdm']
    paths = []
    for j,sigma in enumerate(SIGMAS):
        truth = fields['truth'][j]
        scales = limits(cdm.astype(np.float64),truth.astype(np.float64))
        values = {}
        for name, maps_ in fields.items():
            image = (cdm if name=='cdm' else maps_[j]).astype(np.float64)
            log = np.log10(image)
            values[name] = (log,100*(image/cdm-1),None if name in ('cdm','truth') else log-np.log10(truth),
                            high_pass(log))
        for group,models in GROUPS.items():
            names = ('cdm','truth',*models)
            fig,axes = plt.subplots(4,len(names),figsize=(1.63*len(names)+.9,7.1),
                                    gridspec_kw={'wspace':.06,'hspace':.06})
            fig.subplots_adjust(left=.075,right=.92,bottom=.05,top=.88)
            fig.suptitle(f'Fold {fold} · {cat.title()} CDM mass · halo {case["halo"]} · SIDM {sigma} cm²/g',y=.98)
            for i,title in enumerate(('Log density (dex)','Relative change (pp)','Signed error (dex)','High frequency (dex)')):
                color = 'viridis' if i==0 else 'RdBu_r'
                for k,name in enumerate(names):
                    ax = axes[i,k]
                    ax.set(xticks=[],yticks=[])
                    if i==0:
                        ax.set_title(label(name).replace('Original U-Net','Original\nU-Net'),fontsize=8)
                    if k==0:
                        ax.set_ylabel(title,fontsize=8)
                    layer = values[name][i] if name in values else None
                    if layer is not None:
                        ax.imshow(layer,cmap=color,norm=scales[i],interpolation='none')
                    elif i==2 or name not in values:
                        ax.text(.5,.5,'Unavailable' if name not in values else 'N/A',ha='center',va='center',
                                transform=ax.transAxes,fontsize=8,color='.35')
                bbox = axes[i,-1].get_position()
                cax = fig.add_axes([.933,bbox.y0,.012,bbox.height])
                fig.colorbar(matplotlib.cm.ScalarMappable(norm=scales[i],cmap=color),cax=cax,extend='both').ax.tick_params(labelsize=7)
            stem = f'fold{fold}_{cat}_sidm{sigma}_{group}'
            save(fig,folder,stem,smoke)
            paths.append(dict(fold=fold,mass_category=cat,sigma=sigma,group=group,stem=stem))
    return paths


def palette(names):
    colors = (*plt.get_cmap('tab20').colors,*plt.get_cmap('tab20b').colors)
    return {n:('black' if n=='truth' else '.55' if n=='cdm' else colors[i]) for i,n in enumerate(names)}


def profiles(folder, data, colors, smoke):
    names = sorted({r['model'] for r in data})
    all_models = set(names)
    def range_for(rows,key):
        values = [r[k] for r in rows for k in (key,key+'_q25',key+'_q75') if k in r]
        return min(values),max(values)

    bounds = {key:range_for(data,key) for key in ('density','change_pp')}
    center_limits = range_for([r for r in data if r['radius_px']<=10],'change_pp')
    for group,models in GROUPS.items():
        for zoom in (False,True):
            fig,axes = plt.subplots(1 if zoom else 2,3,figsize=(13,4 if zoom else 7),squeeze=False,layout='constrained')
            show = ['cdm','truth',*(n for n in models if n in all_models)]
            for j,sigma in enumerate(SIGMAS):
                for i,key in enumerate(('change_pp',) if zoom else ('density','change_pp')):
                    ax = axes[i,j]
                    for name in show:
                        rows = [r for r in data if r['model']==name and r['sigma']==sigma]
                        radii = [r['radius_px'] for r in rows]
                        ax.plot(radii,[r[key] for r in rows],label=label(name),color=colors[name],
                                ls='--' if name=='truth' else '-')
                        if name=='truth':
                            ax.fill_between(radii,[r[f'{key}_q25'] for r in rows],
                                            [r[f'{key}_q75'] for r in rows],color='.6',alpha=.24,
                                            label='Truth IQR · population variability')
                    if key=='density':
                        ax.set_yscale('log')
                        ax.set_ylim(bounds[key][0]*.95,bounds[key][1]*1.05)
                    else:
                        ax.axhline(0,color='.6',lw=.7)
                        ax.set_ylim(*(center_limits if zoom else bounds[key]))
                    ax.set(xlim=(0,10 if zoom else 50),xlabel='Radius (px)',
                           ylabel='Density (native units)' if key=='density' else 'Relative change (pp)')
                    if i==0:
                        ax.set_title(f'SIDM {sigma} cm²/g')
            axes[0,-1].legend(fontsize=7)
            save(fig,folder,f'{group}_{"center" if zoom else "profiles"}',smoke)


def responses(folder, records, colors, smoke):
    labels = ('Central density reduction','Enclosed fraction · r < 5','Enclosed fraction · r < 10',
              'Enclosed fraction · r < 20','Normalized TV reduction','Windowed power · low',
              'Windowed power · medium','Windowed power · high')
    available = {r['model'] for r in records}
    for group,models in GROUPS.items():
        fig,axes = plt.subplots(2,4,figsize=(15,7),layout='constrained')
        for ax,key,title in zip(axes.flat,RESPONSES,labels):
            for name in ('truth',*(n for n in models if n in available)):
                vals = [r['mean_response_pp'] for r in records if r['model']==name and r['observable']==key]
                ax.plot(SIGMAS,vals,marker='o',lw=1,color=colors[name],ls='--' if name=='truth' else '-',label=label(name))
            ax.axhline(0,color='.6',lw=.6)
            ax.set(title=title,xticks=SIGMAS,xlabel='SIDM (cm²/g)',ylabel='Signed response (pp)')
        axes[0,-1].legend(fontsize=6)
        save(fig,folder,group,smoke)


def ablations(folder,overall,by_fold,state,colors):
    main = {r['model']:r for r in overall}
    by = {(r['fold'],r['model']):r for r in by_fold}
    panel = [METRICS[i] for i in (2,0,3,1)]
    for stem,names,keys,xlabel in [('tv',TV,panel,'TV coefficient'),
                                  ('balance',BALANCE[::-1],panel,'Nominal Log coefficient · fixed sum 1.2'),
                                  ('multi',MULTI[1:4],[METRICS[i] for i in (0,1,2,7)],'Objective')]:
        x = ([state['nominal'][n][2 if stem=='tv' else 0] for n in names] if stem!='multi' else list(range(3)))
        fig,axes = plt.subplots(2,2,figsize=(10,7),layout='constrained')
        for ax,key in zip(axes.flat,keys):
            for fold in range(5):
                ax.scatter(x,[by[fold,n][key] for n in names],s=12,alpha=.40,label=f'Fold {fold}')
            ax.scatter(x,[main[n][key] for n in names],marker='D',color='black',s=27,label='Pooled halos')
            ax.set(xlabel=xlabel,ylabel=LABELS[METRICS.index(key)],xticks=x)
            if stem=='multi':
                ax.set_xticklabels(['Reconstruction','Balanced','Physical'])
        axes[0,-1].legend(fontsize=7)
        save(fig,folder,stem,state['smoke'])
    fig,ax = plt.subplots(figsize=(10,6),layout='constrained')
    for name in state['config']['objectives']:
        x,y = main[name][METRICS[0]],main[name][METRICS[2]]
        family = next((g for g,models in GROUPS.items() if name in models),'B-architecture')
        marker = {'B-architecture':'o','C-tv':'s','D-balance':'D','E-individual':'^','F-multi':'P'}[family]
        ax.scatter(x,y,color=colors[name],marker=marker,label=label(name))
        ax.annotate(label(name),(x,y),xytext=(2,3),textcoords='offset points',fontsize=6)
    ax.set(xlabel=LABELS[0],ylabel=LABELS[2])
    save(fig,folder,'tradeoff',state['smoke'])


def gradient_summary(folder, norms, smoke):
    for stem,names in (('gradient_balance',BALANCE),('gradient_multi',MULTI[1:4])):
        fig,ax = plt.subplots(figsize=(10,4),layout='constrained')
        rows = [r for r in norms if r['model_id'] in names and r['parameter_group']=='all']
        terms = tuple(dict.fromkeys(r['loss_name'] for r in rows))
        for k,term in enumerate(terms):
            xs,ys = [],[]
            for i,name in enumerate(names):
                v = [r['relative_gradient_norm'] for r in rows if r['model_id']==name and r['loss_name']==term
                     and r['relative_gradient_norm'] is not None]
                xs.extend([i+(k-2)*.08]*len(v))
                ys.extend(v)
            ax.scatter(xs,ys,s=14,alpha=.7,label=term)
        ax.set(xticks=range(len(names)),xticklabels=[label(n) for n in names],ylim=(0,1),
               ylabel='Observed relative gradient norm',xlabel='Each point is one fold and diagnostic epoch')
        if terms:
            ax.legend(fontsize=7)
        save(fig,folder,stem,smoke)
