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
from ..config import BENCHMARK
from ..models.simple_logratio import MODEL
from ..experiments.selection import LABELS as NAMES, registry
from .report import _number, _plain_table
from .visualization import COLORS, STYLE, FigureSet, _by_series, tradeoff

NAMES={**NAMES,'truth':'Ground Truth','cdm':'CDM',MODEL:'Simple Function (log-ratio)'}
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


def table(rows,out,name,population):
    best={key:min(float(r[key]) for r in rows) for key in METRICS}
    values=[]
    for row in rows:
        cells=[_number(row[m],m) for m in METRICS]
        values.append([NAMES[row['model']],*(r'\textbf{'+v+'}' if float(row[m])==best[m] else v
                                            for m,v in zip(METRICS,cells))])
    write_csv(out/f'{name}.csv',[dict(method=NAMES[r['model']],model=r['model'],**{m:r[m] for m in METRICS})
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


def _training(bundle,destination,figures):
    histories=bundle/'histories'
    rows=[]
    for model in ('matched-unet','padt-radial','radial-expert'):
        for fold in range(5):
            path=histories/model/f'fold{fold}'/'history.json'
            if not path.is_file():
                continue
            for row in read_json(path):
                metrics=row['metrics']
                rows.append(dict(model=model,fold=fold,epoch=row['epoch'],
                                 train_objective=float(sum(row['weighted_terms'].values())),monitor_log_mae=metrics.get('log10_mae'),
                                 monitor_radial_mse=row.get('radial_ratio_mse'),
                                 monitor_radial_mae=metrics.get('radial_change_mae_pp'),
                                 selected_epoch=read_json(path.parent/'selection.json')['epoch']))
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
    missing=[f'{n} fold {k}' for n in (*LEARNED[1:],'radial-expert') for k in range(5)
             if not (histories/n/f'fold{k}/history.json').is_file()]
    (destination/'TRAINING_BEHAVIOR.md').write_text(
        '# Training behavior\n\nFit curves use the recorded training objective. Monitor curves use their own metric and distinct fold. '
        'The neural spatial models publish epoch 30. Radial pretraining selects the lowest monitor ratio MSE. '
        'Earlier minima quantify monitor behavior for these fits. They leave open how much the model generalizes beyond this dataset.\n\n'
        +'\n'.join(trends)+'\n\n[Recorded values](training_summary.csv)\n\n'
        +('Unavailable histories: '+', '.join(missing)+'.\n' if missing else 'All 15 primary histories were available.\n')) 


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
    if prefix=='development':
        lines += ['## Analytical comparison','',
                  'The official analytical method is '+NAMES[models[1]]+
                  '. The separate six-model analysis reports the central-contrast and radial gains of the shared log-ratio fit alongside its HF trade-off.',
                  '[Analytical investigation](../analytical_investigation/RESULTS_ANALYSIS.md)','',
                  '## Component and loss investigations','',
                  'The paired radial expert, adaptive detail, and radial supervision contrasts are in the component table. '
                  'Use the PADT-Adaptive to PADT-Radial comparison to isolate the change in training objective with '
                  'the architecture held fixed. The matched log-only comparison is U-Net versus PADT-Adaptive. '
                  'The PADT-Radial versus U-Net contrast changes architecture and objective together.',
                  '[Component comparison](main/table2_component_ablation.csv) · [Complete loss results](appendix/ablation_comparison_tables.csv)','',
                  'The original balanced selection found zero qualifying PADT variants. This is a property of the original development selection.',
                  '[Original selection description](../../docs/PAPER_TECHNICAL_REFERENCE.md#spatial-reconstruction-and-radial-fidelity)','',
                  '## Training behavior','',
                  'Compare each fit curve with its own held-in-development monitor metric. The fit objective scales differ.',
                  '[Training behavior and missing histories](appendix/TRAINING_BEHAVIOR.md)','']
    (root/prefix/'RESULTS_WRITING_REFERENCE.md').write_text('\n'.join(lines))


def _candidate(investigation,root,figures,supplement=None,*,approved=False):
    source=investigation/'comparison'
    out=root/'analytical_investigation'
    scored=verify_output(source)['identity']
    if scored['operation']!='six-model-comparison' or scored['smoke']:
        raise ValueError('Expected verified real six-model analytical evidence')
    rows=csv_records(source/'comparison.csv')
    if len(rows)!=6 or set(r['model'] for r in rows)!=set((*registry('simple_function'),MODEL)):
        raise ValueError('Incomplete six-model candidate comparison')
    with publication(out,dict(operation='analytical-paper-evidence',
                            score_sha256=digest(source/'completion.json'),approved=approved,
                            supplement_sha256=digest(supplement) if supplement else None)) as dest:
        if dest is None:
            return
        table(rows,dest,'comparison','Analytical investigation on 834 development snapshot halos and 2,502 OOF projections.')
        for name in ('per_cross_section','per_redshift','per_fold','per_halo','coefficients',
                     'paired_comparisons','radial_profiles','central_responses'):
            shutil.copyfile(source/f'{name}.csv',dest/f'{name}.csv')
        if supplement:
            write_csv(dest/'supplementary.csv',csv_records(supplement))
        for name in ('convergence.json','provenance.json'):
            shutil.copyfile(source/name,dest/name)
        local=FigureSet(dest)
        colors=('truth','simple_function',MODEL)
        groups=_by_series(csv_records(source/'radial_profiles.csv'))
        fig,axs=plt.subplots(1,3,figsize=(7.5,2.55),layout='constrained')
        for ax,sigma in zip(axs,SIGMAS):
            for name in colors:
                points=sorted(groups[name,sigma],key=lambda r:float(r['radius_px']))
                ax.plot([float(r['radius_px']) for r in points],[float(r['mean_response_pp']) for r in points],
                        label=NAMES[name],color={'truth':'#172532','simple_function':'#b76323',MODEL:'#8658a1'}[name])
            ax.set(title=f'{sigma:g} cm²/g',xlabel='Radius (px)')
        axs[0].set_ylabel('Mean CDM-relative change (%)')
        fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncols=3,frameon=False,fontsize=8)
        local.save(fig,'radial_profiles','Development equal-halo radial response by cross-section.',
                   'radial_profiles.csv')
        figures.records += [dict(record,pdf='analytical_investigation/'+record['pdf'],
                              png='analytical_investigation/'+record['png']) for record in local.records]
        summary=[r for r in csv_records(source/'paired_comparisons.csv')
                 if r['model']==MODEL and r['reference']=='simple_function' and r['sigma']=='overall']
        formatted=[[LABELS[METRICS.index(r['metric'])],f"{float(r['difference']):+.6g}",
                    f"{float(r['relative_difference_pct']):+.2f}%",
                    f"[{float(r['ci_low']):+.6g}, {float(r['ci_high']):+.6g}]"] for r in summary]
        (dest/'RESULTS_ANALYSIS.md').write_text(
            '# Analytical baseline investigation\n\n'
            'The existing additive model fits three signed annular corrections to the halo-mean linear density difference. '
            'Each uses three parameters, is applied at the native pixel radius including the corners, and floors the result at '
            '10⁻⁶ × CDM. The candidate fits five parameters shared across cross-sections by variable projection on '
            'the log10 ratio of linear annular means, with equal projection, channel and ring weight. '
            'It uses nine fixed L-BFGS-B starts, applies one common multiplier per ring, and copies CDM outside 50 px. '
            'External halo mass is outside the single-CDM-map inference contract. [Coefficients and equivalence](coefficients.csv)\n\n'
            'Candidate minus additive, 834 paired snapshot halos. Positive differences represent increased error.\n\n'
            +_plain_table(['Metric','Difference','Relative','95% interval'],formatted)
            +'\nThe candidate is a stronger analytical comparator for the physical metrics and total log error in these '
            'development results. Its fixed radial response improves central contrast while retaining CDM small-scale texture, '
            'and its HF error is higher than the additive baseline. '
            +('The authors approved the log-ratio model for the final benchmark. ' if approved else
              'This publication retains the original additive baseline. ')
            +'[All paired comparisons](paired_comparisons.csv)\n')


def _inventory(out,figures,identity,population):
    inventory={}
    for record in figures.records:
        for key in ('pdf','png'):
            name=record[key]
            inventory[name]=dict(source=record['source'],caption=record['caption'],sha256=digest(out/name),
                                 population=('Development five-fold OOF' if name.startswith('analytical_') else population))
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


def publish_development(scores,ablation,eda,investigation,bundle,out,verification=None):
    benchmark=verify_output(scores)['identity']
    if benchmark['operation'] not in ('archived-benchmark','author-selection') or benchmark['smoke']:
        raise ValueError('Development paper requires verified formal development data')
    source={'benchmark':scores,'ablation':ablation,'eda':eda,'bundle':bundle}
    done={name:verify_output(folder)['identity'] for name,folder in source.items()}
    if (done['ablation']['operation']!='padt-ablation' or done['eda']['operation']!='development-eda'
            or done['bundle']['operation']!='heldout-member-bundle'
            or any(r.get('smoke',False) for r in done.values())):
        raise ValueError('Incompatible development publication inputs')
    supplement=None
    if verification:
        receipt=verify_output(verification)['identity']
        baseline=benchmark['benchmark_sha256'] if benchmark['operation']=='author-selection' else digest(scores/'completion.json')
        if (receipt['operation']!='development-score-reverification' or receipt['published_sha256']!=baseline
                or receipt['candidate']!=digest(investigation/'comparison/completion.json')):
            raise ValueError('Supplementary diagnostics are from another development benchmark')
        supplement=verification/'supplementary.csv'
    identity=dict(operation='development-paper',smoke=False,
                  sources={n:digest(p/'completion.json') for n,p in source.items()},
                  investigation=digest(investigation/'comparison/completion.json'),
                  verification=digest(verification/'completion.json') if verification else None,
                  implementation=implementation(__file__))
    models=benchmark.get('models',registry('simple_function'))
    with publication(out,identity) as dest:
        if dest is not None:
            with plt.rc_context(STYLE):
                figures=FigureSet(dest)
                figures.save(architecture(),'shared/figure1_architecture',
                             'PADT-Net forward dependencies, including the low-frequency bypass, detail modulation and annular correction.',
                             'models/padt.py')
                population='Five-fold development out-of-fold evaluation on 834 snapshot halos (2,502 projections).'
                _main(scores,dest,figures,'development',population,models)
                _components(ablation,dest/'development/main')
                app=dest/'development/appendix'
                for name in ('comparison_tables.csv','loss_coefficients.csv','paired_comparisons.csv','physical_metrics.csv'):
                    shutil.copyfile(ablation/name,app/f'ablation_{name}')
                shutil.copytree(eda,app/'eda')
                _training(bundle,app,figures)
                figures.save(tradeoff(ablation),'development/appendix/objective_tradeoffs',
                             'Frozen loss investigation reconstruction and radial errors.', 'ablation/comparison_tables.csv')
                if supplement:
                    write_csv(app/'supplementary.csv',[r for r in csv_records(supplement) if r['model'] in models])
                _candidate(investigation,dest,figures,supplement,approved=MODEL in models)
                (dest/'.analytical_investigation.lock').unlink(missing_ok=True)
                (dest/'heldout').mkdir()
                (dest/'heldout/README.md').write_text('# Internal held-out execution\n\n'
                    'Numeric publication requires author-approved frozen predictions and a verified formal scoring receipt. '
                    'See the repository Kuma handover.\n')
                metadata=(read_json(scores/'selection.json')['method'] if benchmark['operation']=='author-selection'
                          else dict(formula='Y = X + c*ln(a*(r+b))/(r+b)',parameters=9,
                                    fit='Signed native annular-density differences, independent fit per channel',
                                    outside_disk='Native-radius evaluation and positivity floor'))
                method=dest/'development/appendix/SELECTED_ANALYTICAL_METHOD.md'
                method.write_text('# Analytical method for this benchmark\n\n'
                                  +f'Method ID: `{models[1]}`.\n\n'
                                  +f'Formula: `{metadata["formula"]}`.\n\n'
                                  +f'Parameter count: {metadata["parameters"]}.\n\n'
                                  +f'Boundary: {metadata.get("boundary",metadata.get("outside_disk"))}.\n')
                (dest/'REPORT_EVIDENCE_MAP.md').write_text(
                    '# Report evidence map\n\n'
                    '| Report section | Evidence |\n|---|---|\n'
                    '| Main architecture, benchmark, spatial and physical results | [Architecture](shared/figure1_architecture.pdf), [main figures and tables](development/main/) |\n'
                    '| A · Data and EDA | [Cohort counts](development/appendix/population_counts.csv), [development EDA](development/appendix/eda/) |\n'
                    '| B · Models and training | [Selected analytical method](development/appendix/SELECTED_ANALYTICAL_METHOD.md), [loss coefficients](development/appendix/ablation_loss_coefficients.csv) |\n'
                    '| C · Protocol and metrics | [Technical reference](../docs/PAPER_TECHNICAL_REFERENCE.md), [population and diagnostic provenance](provenance.json) |\n'
                    '| D · Extended development comparison | [Cross-section](development/appendix/per_cross_section.csv), [redshift](development/appendix/per_redshift.csv), [fold](development/appendix/per_fold.csv), [paired comparisons](development/appendix/paired_comparisons.csv) |\n'
                    '| E · Internal held-out | [Execution status](heldout/README.md) |\n'
                    '| F · Extended spatial and physical predictions | [Figures](FIGURE_INVENTORY.md), [absolute profiles](development/appendix/absolute_profiles.csv), [relative profiles](development/appendix/radial_profiles.csv), [central contrast](development/appendix/central_halo_errors.csv) |\n'
                    '| G · Architecture investigations | [Component table](development/main/table2_component_ablation.csv), [complete five-metric comparisons](development/appendix/ablation_comparison_tables.csv) |\n'
                    '| H · Training objective investigations | [Trade-off figure](development/appendix/objective_tradeoffs.pdf), [paired investigations](development/appendix/ablation_paired_comparisons.csv), [physical and boundary diagnostics](development/appendix/ablation_physical_metrics.csv) |\n'
                    '| I · Training behavior | [Fit and monitor curves](development/appendix/training_behavior.pdf), [checkpoint and missing-history notes](development/appendix/TRAINING_BEHAVIOR.md) |\n'
                    '| J · Analytical candidate | [Candidate results](analytical_investigation/RESULTS_ANALYSIS.md), [coefficient sets](analytical_investigation/coefficients.csv), [six-model comparison](analytical_investigation/comparison.csv) |\n'
                    '| K · Reproducibility and limits | [Development writing reference](development/RESULTS_WRITING_REFERENCE.md), [execution and access](../docs/FINAL_EXECUTION.md) |\n')
                if benchmark['operation']=='author-selection':
                    selected=read_json(scores/'selection.json')
                    selected.pop('member_paths')
                    selected['selection_receipt_sha256']=digest(scores/'completion.json')
                    write_json(dest/'development/SELECTED_METHOD.json',selected)
                _inventory(dest,figures,identity,population)
    return {'publication':str(out),'models':models}


def publish_heldout(scores,out,synthetic=False):
    identity=verify_output(scores)['identity']
    if (identity['operation']!='heldout-target-score' or not identity['heldout_scored']
            or identity['scope']!='internal_heldout' or identity['smoke']!=synthetic):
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
