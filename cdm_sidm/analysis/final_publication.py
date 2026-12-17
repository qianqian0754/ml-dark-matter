"""Shared paper assets for verified development and frozen internal held-out scoring."""
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import FancyBboxPatch
import numpy as np

from ..artifacts.provenance import csv_records, implementation, publication, verify_output
from ..evaluation.metrics import LABELS, METRICS, frequency
from ..io import SIGMAS, digest, read_json, write_csv, write_json
from ..config import BENCHMARK, DESIGN
from ..models.simple_logratio import MODEL
from ..models import MODELS
from .visualization import COLORS, STYLE, FigureSet, _by_series, tradeoff

NAMES={**MODELS,'truth':'Ground Truth','cdm':'CDM'}
PALETTE={**COLORS,MODEL:'#8658a1'}
LEARNED=('rf','matched-unet','padt-radial')
NUMERIC=('overall_benchmark','per_cross_section','per_redshift','per_halo','per_projection',
         'paired_comparisons','radial_profiles','absolute_profiles','central_responses','central_contrasts',
         'central_single_channel_errors','central_halo_errors','radial_errors','individual_profiles','representatives')
LIMITS=('Model and objective choices used development data. Bootstrap intervals condition on the existing fits '
        'and snapshot halo groups, with one training seed and unknown cross-redshift lineage. Classical models '
        'fit four folds and neural models fit three with one monitor fold. OOF predictions contain one member per row. '
        'Internal held-out predictions average five decoded members per fitted method. Earlier exploratory work '
        'exposed targets in the internal held-out cohort. Gaussian residual scales describe 2D reconstruction. '
        'One CDM projection supplies limited information about 3D structure. Annular factors can introduce boundaries.')


def _number(value, metric):
    return f'{float(value):.{4 if metric.endswith("_dex") else 3}f}'


def table(rows,out,name,population,*,names=NAMES):
    best={key:min(float(r[key]) for r in rows) for key in METRICS}
    values=[]
    for row in rows:
        cells=[_number(row[m],m) for m in METRICS]
        values.append([names[row['model']],*(r'\textbf{'+v+'}' if float(row[m])==best[m] else v
                                            for m,v in zip(METRICS,cells))])
    write_csv(out/f'{name}.csv',[dict(method=names[r['model']],model=r['model'],**{m:r[m] for m in METRICS})
                                 for r in rows])
    lines=[r'\begin{table*}[t]',r'\centering',r'\small',
           r'\caption{'+population+' Lower is better. Log, LF and HF errors are in dex. Radial and CC errors are in percentage points.}',
           r'\begin{tabular}{lrrrrr}',r'\toprule',
           'Method & Log MAE & LF-MAE & HF-MAE & Radial MAE & CC-MAE '+r'\\',r'\midrule']
    lines += [' & '.join(row)+' '+r'\\' for row in values]
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table*}']
    (out/f'{name}.tex').write_text('\n'.join(lines)+'\n')
    return best


def architecture():
    fig,ax=plt.subplots(figsize=(7.0,3.05))
    ax.axis('off')
    ax.set(xlim=(0,1),ylim=(0,1))
    fig.subplots_adjust(left=.01,right=.99,top=.98,bottom=.02)
    def node(x,y,w,h,label,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.008',facecolor=color,
                                   edgecolor='#41566b',linewidth=.7))
        ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=7.3)
    def edge(origin,target):
        ax.annotate('',xy=target,xytext=origin,arrowprops=dict(arrowstyle='->',lw=.8,color='#41566b',
                                                               shrinkA=0,shrinkB=0))
    node(.012,.45,.105,.14,'Positive\nCDM $X$','#edf1f4')
    node(.167,.757,.175,.142,'Annular + global\nCDM features (104)','#edf6f3')
    node(.405,.757,.181,.142,'Radial Expert\n$\\rho=\\bar\\rho\\,\\exp(\\mathrm{MLP})$','#edf6f3')
    node(.418,.92,.15,.066,'Fit-only prior $\\bar\\rho$','#edf6f3')
    node(.158,.452,.193,.16,'$\\ell=\\log_{10}X$\n$L=G(\\ell),\\ H=\\ell-L$','#edf2fa')
    node(.408,.478,.184,.152,'U-Net $u$\n$[(\\ell-\\mu)/\\sigma, r/50]$','#edf2fa')
    node(.408,.230,.184,.152,'Detail CNN $d$\n$[(\\ell-\\mu)/\\sigma, r/50, H/\\sigma]$','#edf2fa')
    node(.664,.446,.308,.173,'$B=10^{L+G(\\sigma u)+(1+0.5\\tanh d)H}$\n$G$: Gaussian, 2 pixels','#edf2fa')
    node(.664,.171,.308,.163,'$P=B\\,A_k(X)\\rho_k/A_k(B)$ in ring $k$\n$P=B$ for $r\\geq 50$','#edf6f3')
    node(.691,.012,.256,.087,'Three positive SIDM maps','#edf1f4')
    edge((.117,.54),(.167,.805))
    edge((.117,.515),(.158,.515))
    edge((.342,.828),(.405,.828))
    edge((.493,.92),(.493,.899))
    edge((.351,.548),(.408,.548))
    edge((.351,.466),(.408,.312))
    edge((.254,.612),(.254,.671))
    ax.plot([.254,.784],[.671,.671],color='#41566b',lw=.8)
    ax.text(.612,.686,'$L, H$',ha='center',va='bottom',fontsize=7.3)
    edge((.784,.671),(.784,.619))
    edge((.592,.55),(.664,.55))
    edge((.592,.304),(.664,.466))
    ax.plot([.586,.992,.992],[.828,.828,.269],color='#41566b',lw=.8)
    edge((.992,.269),(.972,.269))
    ax.plot([.063,.063,.631],[.45,.112,.112],color='#41566b',lw=.8)
    ax.plot([.631,.631],[.112,.205],color='#41566b',lw=.8)
    edge((.631,.205),(.664,.205))
    edge((.818,.446),(.818,.334))
    edge((.818,.171),(.818,.099))
    return fig


def spatial(images,i,channel,models,*,extra=False):
    density=np.stack([images[n][i] if n=='cdm' else images[n][i,channel] for n in models]).astype(float)
    logs=np.log10(density)
    residual=logs-logs[1]
    planes=[logs,100*(density-density[0])/density[0],residual]
    labels=['Log density\n(dex)','Relative change\n(%)','Signed residual\n(dex)']
    if extra:
        planes.append(frequency(residual,BENCHMARK['gaussian'])[1])
        labels.append('HF residual\n(dex)')
    fig=plt.figure(figsize=(7.0 if not extra else 9.2, 4.2 if not extra else 5.5))
    gs=fig.add_gridspec(len(labels),len(models)+1,width_ratios=[1]*len(models)+[.065],
                        left=.113,right=.923,bottom=.045,top=.91,wspace=.10,hspace=.16)
    scales=[]
    for r,(values,label) in enumerate(zip(planes,labels)):
        blank=() if r==0 else (0,) if r==1 else (0,1)
        valid=np.delete(values,blank,axis=0) if blank else values
        if r==0:
            low,high=np.percentile(valid,[1,99])
        else:
            high=float(np.percentile(np.abs(valid),99)) or 1.
            low=-high
        if low==high:
            low,high=low-.01,high+.01
        scales.append(dict(quantity=label.replace('\n',' '),limits=[float(low),float(high)]))
        artist=None
        for j,model in enumerate(models):
            ax=fig.add_subplot(gs[r,j])
            ax.set_axis_off()
            if j not in blank:
                artist=ax.imshow(values[j],cmap='viridis' if r==0 else 'RdBu_r',
                                 norm=Normalize(low,high),interpolation='nearest')
            if j==0:
                ax.text(-.12,.5,label,transform=ax.transAxes,ha='right',va='center',fontsize=8)
            if r==0:
                ax.set_title(NAMES[model].replace(' (log-ratio)','\n(log-ratio)'),fontsize=7.7,pad=5)
        cbar=fig.colorbar(artist,cax=fig.add_subplot(gs[r,-1]),extend='both')
        cbar.ax.locator_params(nbins=4)
        cbar.ax.tick_params(labelsize=7.2,length=2)
    return fig,scales


def physics(scores,models):
    radial=_by_series(csv_records(scores/'radial_profiles.csv'))
    central=_by_series(csv_records(scores/'central_responses.csv'))
    fig,axes=plt.subplots(2,2,figsize=(7.,4.55),layout='constrained')
    names=('truth',*models)
    for j,(ax,sigma) in enumerate(zip(axes.flat,SIGMAS)):
        ax.set_title(f'({chr(97+j)}) SIDM {sigma:g} cm²/g',loc='left',pad=3)
        for name in names:
            rows=sorted(radial[name,sigma],key=lambda x:float(x['radius_px']))
            x=np.array([float(r['radius_px']) for r in rows])
            y,lo,hi=[[float(r[k]) for r in rows] for k in ('mean_response_pp','ci_low_pp','ci_high_pp')]
            color=PALETTE[name]
            ax.plot(x,y,color=color,label=NAMES[name],ls='--' if name=='truth' else '-',lw=1.15)
            if name in ('truth','padt-radial',MODEL):
                ax.fill_between(x,lo,hi,color=color,alpha=.12,linewidth=0)
        ax.axhline(0,color='#939ba4',lw=.7,label='Identity')
        ax.set(xlabel='Projected radius (px)',ylabel='Mean density change (%)')
    ax=axes[1,1]
    ax.set_title('(d) Central reduction',loc='left',pad=3)
    for name in names:
        rows=[central[name,s][0] for s in SIGMAS]
        y,lo,hi=np.array([[float(r[k]) for r in rows] for k in ('mean_central_reduction_pp','ci_low_pp','ci_high_pp')])
        if not np.isfinite((y,lo,hi)).all() or np.any(lo>hi):
            raise ValueError(f'Central response for {name} requires finite values and ordered interval bounds')
        color=PALETTE[name]
        ax.plot(SIGMAS,y,color=color,marker='o',ms=3,lw=1.,ls='--' if name=='truth' else '-',zorder=2.1)
        ax.vlines(SIGMAS,lo,hi,colors=color,linewidths=1.)
        ax.plot(SIGMAS,lo,SIGMAS,hi,color=color,marker='_',ms=4,mew=1.,ls='none')
    ax.axhline(0,color='#939ba4',lw=.7)
    ax.set(xlabel='Cross-section (cm²/g)',ylabel='Mean central reduction (%)',xticks=SIGMAS)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',
               ncols=3 if len(names)>4 else 5,frameon=False,fontsize=7.7)
    return fig


def _components(ablation,out):
    overall={r['model']:r for r in csv_records(ablation/'overall.csv')}
    paired=csv_records(ablation/'paired_comparisons.csv')
    entries=[('Learned radial response','p4','radial-expert',METRICS[3]),
             ('Adaptive detail modulation','padt-fixed','padt-adaptive',METRICS[2]),
             ('Radial supervision','padt-adaptive','padt-radial',METRICS[3])]
    rows=[]
    for label,before,after,metric in entries:
        r=next(r for r in paired if r['model']==after and r['reference']==before
               and r['metric']==metric and r['sigma']=='overall')
        a,b=(float(overall[m][metric]) for m in (before,after))
        if not np.isclose(b-a,float(r['difference']),rtol=0,atol=2e-14):
            raise ValueError('Component paired difference differs from frozen totals')
        rows.append(dict(investigation=label,before=before,after=after,metric=metric,
                         before_value=a,after_value=b,difference=b-a,relative_improvement_pct=100*(a-b)/a,
                         ci_low=float(r['ci_low']),ci_high=float(r['ci_high'])))
    write_csv(out/'table2_component_ablation.csv',rows)
    lines=[r'\begin{table*}[t]',r'\centering',r'\small',
           r'\caption{Development component contrasts. Differences are after minus before. Intervals resample paired snapshot halos. Comparisons are P4 to Radial Expert, PADT-Fixed to PADT-Adaptive, and PADT-Adaptive to PADT-Radial.}',
           r'\begin{tabular}{llrrrrr}',r'\toprule',
           r'Component & Metric (unit) & Before & After & Diff. & Gain (\%) & 95\% CI \\',r'\midrule']
    for r in rows:
        metric=r['metric']
        label='HF-MAE (dex)' if metric==METRICS[2] else 'Radial MAE (pp)'
        vals=[_number(r[k],metric) for k in ('before_value','after_value','difference','ci_low','ci_high')]
        lines.append(f"{r['investigation']} & {label} & {vals[0]} & {vals[1]} & {vals[2]} & "
                     f"{r['relative_improvement_pct']:.2f} & [{vals[3]}, {vals[4]}] "+r'\\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table*}']
    (out/'table2_component_ablation.tex').write_text('\n'.join(lines)+'\n')


def _training(fits,destination,figures):
    rows=[]
    for model in ('matched-unet','padt-radial','radial-expert'):
        for fold in range(5):
            folder = fits.get(f'{model}/fold{fold}')
            if folder is None:
                continue
            path = folder/'history.json'
            for row in read_json(path):
                metrics=row['metrics']
                rows.append(dict(model=model,fold=fold,epoch=row['epoch'],
                                 train_objective=float(sum(row['weighted_terms'].values())),monitor_log_mae=metrics.get('log10_mae'),
                                 monitor_radial_mse=row.get('radial_ratio_mse'),
                                 monitor_radial_mae=metrics.get('radial_change_mae_pp'),
                                 selected_epoch=read_json(folder/'fit.json')['epoch']))
    if rows:
        write_csv(destination/'training_histories.csv',rows)
        fig,axs=plt.subplots(3,2,figsize=(7.5,7.2),layout='constrained')
        for j,model in enumerate(('matched-unet','padt-radial','radial-expert')):
            axs[j,0].set_title(f'{model} fit objective')
            axs[j,1].set_title(f'{model} monitor')
            available=[r for r in rows if r['model']==model]
            for fold in sorted({r['fold'] for r in available}):
                data=[r for r in available if r['fold']==fold]
                epochs=[r['epoch'] for r in data]
                axs[j,0].plot(epochs,[r['train_objective'] for r in data],label=f'Fold {fold}',lw=.85)
                axs[j,1].plot(epochs,[r['monitor_radial_mse'] if model=='radial-expert' else r['monitor_log_mae']
                                       for r in data],lw=.85)
            axs[j,1].set_ylabel('Annular ratio MSE' if model=='radial-expert' else 'Log MAE (dex)')
            if available:
                axs[j,0].legend(fontsize=6,frameon=False,ncols=3)
            for ax in axs[j]:
                ax.set_xlabel('Epoch')
        figures.save(fig,'development/appendix/training_behavior',
                     'Fit objectives and distinct monitor metrics, shown on separate scales. Curves condition on the archived fits.',
                     'Verified model bundle histories')
    trajectories=[]
    for model,fold in sorted({(r['model'],r['fold']) for r in rows}):
        path=[r for r in rows if r['model']==model and r['fold']==fold]
        metric='monitor_radial_mse' if model=='radial-expert' else 'monitor_log_mae'
        start,final=path[0],path[-1]
        selected=next(r for r in path if r['epoch']==final['selected_epoch'])
        best=min(path,key=lambda r:(r[metric],r['epoch']))
        trajectories.append(dict(model=model,fold=fold,monitor_metric=metric,fit_initial=start['train_objective'],
                           fit_final=final['train_objective'],monitor_initial=start[metric],monitor_final=final[metric],
                           selected_epoch=selected['epoch'],monitor_selected=selected[metric],min_monitor_epoch=best['epoch'],
                           min_monitor=best[metric],final_minus_min_monitor=final[metric]-best[metric]))
    if trajectories:
        write_csv(destination/'training_summary.csv',trajectories)
    trends=[]
    for model in sorted({r['model'] for r in trajectories}):
        paths=[r for r in trajectories if r['model']==model]
        improved=sum(r['monitor_final']<r['monitor_initial'] for r in paths)
        earlier=sum(r['final_minus_min_monitor']>0 for r in paths)
        trends.append(f'- {model} · final monitor error was lower than epoch 1 in {improved}/{len(paths)} available folds. '
                      f'The minimum preceded the final point with strictly lower error in {earlier}/{len(paths)} folds.')
    (destination/'TRAINING_BEHAVIOR.md').write_text(
        '# Training behavior\n\nFit curves use the recorded training objective. Monitor curves use their own metric and distinct fold. '
        'Formal neural spatial models publish epoch 30. Radial pretraining selects the lowest monitor ratio MSE. '
        'Earlier minima quantify monitor behavior for these fits. They leave open how much the model generalizes beyond this dataset.\n\n'
        +'\n'.join(trends)+'\n\n[Recorded values](training_summary.csv)\n')


def _main(scores,root,figures,prefix,population,models):
    main=root/prefix/'main'
    appendix=root/prefix/'appendix'
    main.mkdir(parents=True)
    appendix.mkdir()
    rows=csv_records(scores/'overall_benchmark.csv')
    if len(rows)!=5 or {r['model'] for r in rows}!=set(models):
        raise ValueError('Publication requires exactly the five selected methods')
    rows=[next(r for r in rows if r['model']==name) for name in models]
    best=table(rows,main,'table1_benchmark',population)
    for name in (*NUMERIC,'per_fold','supplementary'):
        path=scores/f'{name}.csv'
        if path.is_file():
            shutil.copyfile(path,appendix/path.name)
    examples=csv_records(scores/'representatives.csv')
    with np.load(scores/'representative_maps.npz',allow_pickle=False) as maps:
        images={k:maps[k] for k in ('cdm','truth',*models)}
    examples_by_class={label:sorted((i for i,r in enumerate(examples) if r['mass_category']==label),
                                    key=lambda i:(float(examples[i]['cdm_mass_proxy']),examples[i]['halo']))
                       for label in ('low','median','high')}
    representatives={label:items[len(items)//2] for label,items in examples_by_class.items()}
    i=representatives['median']
    figure,scales=spatial(images,i,2,('cdm','truth',*LEARNED))
    figures.save(figure,f'{prefix}/main/figure2_spatial_reconstruction',
                 population+' SIDM 1.0 cm²/g, median of the recorded CDM-only median proxies, projection 0. '
                 'Shared scales show displayed 1st–99th log-density percentiles and symmetric 99th absolute scales. '
                 'Color clipping affects display only.', 'representatives.csv and representative_maps.npz')
    write_json(main/'spatial_selection.json',dict(example=examples[i],population=population,scales=scales))
    physical_models=tuple(n for n in models if n!='identity')
    radial_bands='ground truth, PADT-Net and the log-ratio baseline' if MODEL in models else 'ground truth and PADT-Net'
    physical_caption=(population+' Relative density responses and central reductions are shown in percent. '
                      'The three projections are averaged within each snapshot halo before averaging halos equally. '
                      f'Radial shading for {radial_bands} and the central error bars show pointwise 95% '
                      'percentile intervals from 1,000 snapshot-halo bootstrap resamples. Identity is the zero line.')
    figures.save(physics(scores,physical_models),f'{prefix}/main/figure3_physical_fidelity',physical_caption,
                 'radial_profiles.csv and central_responses.csv')
    counts=[]
    projections=csv_records(scores/'per_projection.csv')
    reference=[r for r in projections if r['model']==models[0]]
    for split in ('redshift','fold'):
        if split in reference[0]:
            for group in sorted({r[split] for r in reference},key=float):
                rec=[r for r in reference if r[split]==group]
                counts.append(dict(group=split,value=group,n_halos=len({r['halo'] for r in rec}),
                                   n_projections=len(rec)))
    counts.append(dict(group='overall',value='all',n_halos=len({r['halo'] for r in reference}),
                       n_projections=len(reference)))
    write_csv(appendix/'population_counts.csv',counts)
    radial=csv_records(scores/'radial_profiles.csv')
    truth={(r['sigma'],r['radius_px']):float(r['mean_response_pp']) for r in radial if r['model']=='truth'}
    write_csv(appendix/'signed_radial_bias.csv',[dict(model=r['model'],sigma=r['sigma'],radius_px=r['radius_px'],
              mean_bias_pp=float(r['mean_response_pp'])-truth[r['sigma'],r['radius_px']],n_halos=r['n_halos'])
              for r in radial if r['model']!='truth'])
    full=('cdm','truth',*models)
    for label,j in representatives.items():
        for channel,sigma in enumerate(SIGMAS):
            fig,_=spatial(images,j,channel,full,extra=True)
            figures.save(fig,f'{prefix}/appendix/{label}_sidm{channel+1}',
                         f'{population} {label} CDM-only representative, {sigma:g} cm²/g and projection 0.',
                         'representatives.csv and representative_maps.npz')
    pairs=csv_records(scores/'paired_comparisons.csv')
    lines=['# Results writing reference','',population,'','## Metric leaders','']
    for label,metric in zip(LABELS,METRICS):
        names=', '.join(NAMES[r['model']] for r in rows if float(r[metric])==best[metric])
        lines.append(f'- {label} · {names}, {_number(best[metric],metric)}. [Full precision](main/table1_benchmark.csv)')
    lines+=['','## Paired comparisons','']
    grouped={(r['model'],r['reference'],r['metric']):r for r in pairs if r['sigma']=='overall'}
    comparisons=[('matched-unet','identity',METRICS[0]),('padt-radial','matched-unet',METRICS[3]),
                 ('padt-radial','matched-unet',METRICS[0]),('padt-radial','matched-unet',METRICS[2]),
                 ('padt-radial','rf',METRICS[3])]
    if MODEL in models:
        comparisons += [(MODEL,'identity',METRICS[3]),(MODEL,'rf',METRICS[4])]
    for left,right,metric in comparisons:
        sign=1 if (left,right,metric) in grouped else -1
        r=grouped.get((left,right,metric),grouped.get((right,left,metric)))
        if r:
            delta=sign*float(r['difference'])
            lo,hi=sorted([sign*float(r['ci_low']),sign*float(r['ci_high'])])
            den=float(next(t[metric] for t in rows if t['model']==right))
            percent=f', {100*delta/den:+.2f}%' if den else ''
            lines.append(f'- {NAMES[left]} minus {NAMES[right]}, {LABELS[METRICS.index(metric)]} · '
                         f'{delta:+.5g}{percent}, 95% interval [{lo:+.5g}, {hi:+.5g}]. [Paired data](appendix/paired_comparisons.csv)')
    lines+=['','## Physical interpretation','', 'Population-average central response and individual-halo central contrast '
             'quantify different properties. Positive and negative halo-level errors can cancel in the population mean. '
             'Read the radial and reconstruction errors together when comparing PADT-Net with U-Net. '
             '[Profiles](appendix/radial_profiles.csv) · [Central response](appendix/central_responses.csv) · '
             '[Per-halo central errors](appendix/central_halo_errors.csv)','','## Limitations','',LIMITS,'']
    (root/prefix/'RESULTS_WRITING_REFERENCE.md').write_text('\n'.join(lines))


def _inventory(out,figures,identity,population):
    inventory={}
    for record in figures.records:
        for key in ('pdf','png'):
            name=record[key]
            inventory[name]=dict(source=record['source'],caption=record['caption'],sha256=digest(out/name),
                                 population=population)
    for path in sorted(out.rglob('*')):
        name=str(path.relative_to(out))
        if path.suffix in ('.csv','.tex','.pdf','.png') and name not in inventory:
            inventory[name]=dict(source='Verified source tables, ablations, EDA or training histories',
                                 population=population,sha256=digest(path))
    write_json(out/'provenance.json',dict(**identity,inventory=inventory,metrics=list(METRICS),
                 aggregation='equal snapshot-halo weight',uncertainty=BENCHMARK['bootstrap'],
                 size_assumption='7.0-inch full width for main figures'))
    lines=['# Figure inventory','','Main PDF width is approximately 7 inches. Population and source are recorded in provenance.','']
    for name,r in inventory.items():
        if name.endswith('.pdf'):
            lines.append(f"- [{Path(name).stem}]({name}) · {r.get('caption',r['source'])}")
    (out/'FIGURE_INVENTORY.md').write_text('\n'.join(lines)+'\n')


def publish_development(scores, ablation, eda, cv, out):
    benchmark = verify_output(scores)['identity']
    ablation_id = verify_output(ablation)['identity']
    eda_id = verify_output(eda)['identity']
    smoke = benchmark['smoke']
    if (benchmark['operation'] != 'generated-benchmark' or benchmark['models'] != list(MODELS)
            or (not smoke and not benchmark['complete_benchmark'])
            or ablation_id['operation'] != 'padt-ablation' or ablation_id['smoke'] != smoke
            or eda_id['operation'] != 'development-eda' or eda_id['smoke'] != smoke
            or ablation_id['cache_receipt_sha256'] != benchmark['cache_receipt_sha256']
            or eda_id['cache_receipt_sha256'] != benchmark['cache_receipt_sha256']
            or (not smoke and (ablation_id['folds'] != list(range(5))
                              or set(ablation_id['groups']) != set(DESIGN)))):
        raise ValueError('Publication requires the five-model development benchmark and matching EDA and ablations')
    input_fits = {
        f'{model}/fold{fold}': cv/'fits'/model/f'fold{fold}'
        for model in LEARNED[1:] for fold in benchmark['folds']
    } | {
        f'radial-expert/fold{fold}': cv/'references'/f'fold{fold}'/'radial-expert'
        for fold in benchmark['folds']
    }
    for key, folder in input_fits.items():
        model, fold = key.split('/fold')
        record = verify_output(folder)['identity']
        if (record['model'] != model or record['fold'] != int(fold)
                or record['cache_receipt_sha256'] != benchmark['cache_receipt_sha256']):
            raise ValueError('Publication histories come from a different fit')
        if model != 'radial-expert':
            prediction = verify_output(cv/'predictions'/model/f'fold{fold}')['identity']
            if (prediction['fit_receipt_sha256'] != digest(folder/'completion.json')
                    or digest(cv/'predictions'/model/f'fold{fold}'/'completion.json')
                    not in benchmark['prediction_receipts']):
                raise ValueError('Publication histories do not match the benchmark predictions')
    identity = dict(operation='development-paper', smoke=smoke, models=list(MODELS),
                    sources={n: digest(p/'completion.json') for n,p in
                             dict(benchmark=scores, ablation=ablation, eda=eda).items()},
                    fit_receipts={key: digest(folder/'completion.json') for key, folder in input_fits.items()},
                    implementation=implementation(__file__))
    with publication(out, identity) as dest:
        if dest is not None:
            with plt.rc_context(STYLE):
                figures = FigureSet(dest)
                figures.save(architecture(), 'shared/figure1_architecture',
                             'PADT-Net forward dependencies and annular correction.', 'PADT-Net model')
                population = ('Synthetic development out-of-fold fixture.' if smoke else
                              'Five-fold development OOF evaluation on 834 snapshot halos (2,502 projections).')
                _main(scores, dest, figures, 'development', population, tuple(MODELS))
                app = dest/'development/appendix'
                for name in ('comparison_tables.csv','loss_coefficients.csv','paired_comparisons.csv','physical_metrics.csv'):
                    shutil.copyfile(ablation/name, app/f'ablation_{name}')
                if {'architecture','radial'} <= set(ablation_id['groups']):
                    _components(ablation, dest/'development/main')
                shutil.copytree(eda, app/'eda')
                _training(input_fits, app, figures)
                if {'tv','balance','multi'} <= set(ablation_id['groups']):
                    figures.save(tradeoff(ablation), 'development/appendix/objective_tradeoffs',
                                 'Development reconstruction and radial errors by loss family.',
                                 'ablation/comparison_tables.csv')
                _inventory(dest, figures, identity, population)
    return {'publication': str(out), 'models': list(MODELS), 'smoke': smoke}


def publish_development_benchmark(scores, out):
    """Render the benchmark from complete OOF scores without refitting ablations."""
    benchmark = verify_output(scores)['identity']
    if (benchmark['operation'] != 'generated-benchmark'
            or benchmark['models'] != list(MODELS) or benchmark['folds'] != list(range(5))
            or not (benchmark['smoke'] or benchmark['complete_benchmark'])):
        raise ValueError('Benchmark publication requires complete five-model, five-fold OOF scores')
    smoke = benchmark['smoke']
    identity = dict(operation='development-benchmark-paper', smoke=smoke, models=list(MODELS),
                    scoring_sha256=digest(scores/'completion.json'), implementation=implementation(__file__))
    with publication(out, identity) as dest:
        if dest is not None:
            population = ('Synthetic development out-of-fold fixture.' if smoke else
                          'Five-fold development OOF evaluation on 834 snapshot halos (2,502 projections).')
            with plt.rc_context(STYLE):
                figures = FigureSet(dest)
                figures.save(architecture(), 'shared/figure1_architecture',
                             'PADT-Net forward dependencies and annular correction.', 'PADT-Net model')
                _main(scores, dest, figures, 'development', population, tuple(MODELS))
                _inventory(dest, figures, identity, population)
    return {'publication': str(out), 'models': list(MODELS), 'smoke': smoke}


def publish_heldout(scores,out,synthetic=False):
    identity=verify_output(scores)['identity']
    if (identity['operation']!='heldout-target-score' or not identity['heldout_scored']
            or identity['scope']!='internal_heldout' or identity['smoke']!=synthetic
            or identity['models']!=list(MODELS)):
        raise ValueError('Held-out paper requires a valid scoring receipt of the matching formal or synthetic population')
    p=read_json(scores/'provenance.json')
    if (not p['heldout_scored'] or p['n_projections']!=len(identity['rows']) or
            (not synthetic and (p['n_halos'],p['n_projections'])!=(208,624)) or (scores/'per_fold.csv').exists()):
        raise ValueError('Invalid scored held-out population')
    provenance=dict(operation='heldout-paper',smoke=synthetic,models=identity['models'],
                    scoring_sha256=digest(scores/'completion.json'),implementation=implementation(__file__))
    with publication(out,provenance,scope='internal_heldout_publication',heldout_scored=True) as dest:
        if dest is not None:
            label='Synthetic internal held-out fixture' if synthetic else 'Frozen internal held-out evaluation'
            population=f"{label} on {p['n_halos']} snapshot halos and {p['n_projections']} projections. Fitted methods use five-member linear-density ensembles."
            with plt.rc_context(STYLE):
                figures=FigureSet(dest)
                _main(scores,dest,figures,'heldout',population,identity['models'])
                _inventory(dest,figures,provenance,population)
    return {'publication':str(out),'synthetic':synthetic}
