"""Three publication figures and one concise benchmark report."""
from html import escape

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

from ..io import SIGMAS, read_json
from ..stage6.final_cv.figures import label as source_label
from .metrics import ADJACENT, LABELS, METRICS, frequency
from .selection import NO_MODEL

COLORS = {'truth':'#161b23','rf':'#b4590f','matched-unet':'#1c5e94','padt-radial':'#7950a2'}
NAMES = {'gaussian':'Gaussian','cnn':'CNN'}


def label(name):
    return NAMES.get(name,source_label(name))


def models(chosen):
    best = chosen['best_reconstruction_model']
    balanced = chosen['balanced_physics_guided_model']
    diagnostic = balanced==NO_MODEL
    representative = [n for n in (best,'padt-radial' if diagnostic else balanced) if n!=NO_MODEL]
    return representative,diagnostic


def unique(*names):
    return list(dict.fromkeys(names))


def save(fig,folder,name,smoke):
    if smoke:
        fig.text(.01,-.018,'Development smoke test · reduced cohort and upstream training',fontsize=8,color='.35')
    for ext in ('png','pdf'):
        fig.savefig(folder/f'{name}.{ext}',dpi=220,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def symmetric(values):
    half = float(np.quantile(np.abs(values),.99))
    half = half if half else 1e-8
    return Normalize(-half,half)


def spatial(folder,fields,case,shown,names,gaussian,smoke):
    x = fields['cdm'].astype(np.float64)
    y = fields['truth'].astype(np.float64)
    lx,ly = np.log10(x),np.log10(y)
    density_limit = np.quantile(np.stack((lx,ly)),(.01,.99))
    if density_limit[0]==density_limit[1]:
        density_limit += np.array([-1e-8,1e-8])
    resid = lx-ly
    scales = (Normalize(*density_limit),symmetric(100*(y/x-1)),symmetric(resid),symmetric(frequency(resid,gaussian)[1]))
    columns = unique('cdm','truth','matched-unet',*shown)
    fig,axes = plt.subplots(4,len(columns),figsize=(2.15*len(columns)+.8,8.1),layout='constrained')
    labels = ('Log density (dex)','Relative change (pp)','Signed log residual (dex)','High-pass residual (dex)')
    for j,name in enumerate(columns):
        p = fields[name].astype(np.float64)
        log = np.log10(p)
        error = log-ly
        layers = (log,100*(p/x-1),error,frequency(error,gaussian)[1])
        for i,(values,lim) in enumerate(zip(layers,scales)):
            ax = axes[i,j]
            cmap = 'viridis' if i==0 else 'RdBu_r'
            frame = ax.imshow(values,norm=lim,cmap=cmap,interpolation='none')
            ax.set(xticks=[],yticks=[])
            if j==0:
                ax.set_ylabel(labels[i],fontsize=8)
            if i==0:
                ax.set_title(names.get(name,label(name)),fontsize=9)
            if i in (2,3) and name in ('cdm','truth'):
                ax.text(.5,.03,'Identity error' if name=='cdm' else 'Zero residual',
                        transform=ax.transAxes,ha='center',va='bottom',fontsize=7,
                        bbox=dict(facecolor='white',edgecolor='none',alpha=.8,pad=1.5))
            if j==len(columns)-1:
                fig.colorbar(frame,ax=axes[i,:],shrink=.85,pad=.01,extend='both').ax.tick_params(labelsize=7)
    fig.suptitle(f'Median-ranked CDM halo · {case["halo"]} · projection 0 · SIDM 1.0 cm²/g',fontsize=11)
    save(fig,folder,'figure1_spatial',smoke)


def radial(folder,records,curves,names,colors,smoke):
    fig,axes = plt.subplots(1,3,figsize=(13,4.5),layout='constrained')
    bounds = [v for r in records if r['model'] in curves for v in (r['ci_low_pp'],r['ci_high_pp'])]
    for axis,sigma in zip(axes,SIGMAS):
        inset = axis.inset_axes([.51,.10,.45,.43])
        for name in curves:
            rows = [r for r in records if r['model']==name and r['sigma']==sigma]
            r = np.asarray([v['radius_px'] for v in rows])
            y = [v['mean_response_pp'] for v in rows]
            lo,hi = ([v[k] for v in rows] for k in ('ci_low_pp','ci_high_pp'))
            for ax in (axis,inset):
                ax.plot(r,y,label=names[name],color=colors[name],linestyle='--' if name=='truth' else '-',linewidth=1.25)
                ax.fill_between(r,lo,hi,color=colors[name],alpha=.12,linewidth=0)
        for ax in (axis,inset):
            ax.axhline(0,color='.55',linewidth=.6)
        axis.set(title=f'SIDM {sigma} cm²/g',xlabel='Projected radius (pixels)',xlim=(0,50),
                 ylim=(min(*bounds,0)*1.08,max(*bounds,0)*1.08) if np.ptp(bounds)>0 else (-.01,.01))
        inset.set(xlim=(0,10),xticks=(0,5,10))
        inset.tick_params(labelsize=7)
    axes[0].set_ylabel('Relative density response (pp)')
    handles,labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncol=len(curves),fontsize=8)
    save(fig,folder,'figure2_radial',smoke)


def central(folder,responses,contrasts,curves,names,colors,smoke):
    fig,axes = plt.subplots(1,2,figsize=(10.7,4.7),layout='constrained')
    for i,name in enumerate(curves):
        for ax,source,key in zip(axes,(responses,contrasts),('mean_central_reduction_pp','mean_contrast_pp')):
            vals = [r for r in source if r['model']==name]
            y = np.asarray([r[key] for r in vals])
            lo,hi = (np.asarray([r[k] for r in vals]) for k in ('ci_low_pp','ci_high_pp'))
            positions = (np.asarray(SIGMAS) if ax is axes[0] else np.arange(2,dtype=float))
            positions = positions + (i-(len(curves)-1)/2)*(.014 if ax is axes[0] else .07)
            ax.errorbar(positions,y,yerr=np.maximum(0,np.stack((y-lo,hi-y))),fmt='o',
                        ms=4,capsize=2,color=colors[name],label=names[name])
    axes[0].set(title='A · Mean central response',xlabel='SIDM (cm²/g)',ylabel='Central density reduction (pp)',
                xticks=SIGMAS)
    axes[1].set(title='B · Paired signed adjacent contrasts',ylabel='Central density contrast (pp)',xticks=(0,1),
                xticklabels=('0.3 − 0.1','1.0 − 0.3'))
    for ax in axes:
        ax.axhline(0,color='.55',linewidth=.6)
    handles,legend = axes[0].get_legend_handles_labels()
    fig.legend(handles,legend,loc='outside upper center',ncol=len(curves),fontsize=8)
    save(fig,folder,'figure3_central',smoke)


def table(rows,extra=(),model_notes=False):
    columns = ('model',*extra,*METRICS)
    heads = {'model':'Model','nominal_coefficients':'Nominal coefficients','experiment_group':'Experiment group',
             'primary_eligible':'Primary eligible','pareto_status':'Pareto status',**dict(zip(METRICS,LABELS))}
    text = '<div class="table"><table><thead><tr>'+''.join(f'<th>{escape(heads[k])}</th>' for k in columns)+'</tr></thead><tbody>'
    for row in rows:
        cells = []
        for k in columns:
            v = row[k]
            if k=='model':
                note = f'<small>{escape(row["training_protocol"])}</small>' if model_notes else ''
                cells.append(escape(label(v))+note)
            elif isinstance(v,bool):
                cells.append('Yes' if v else 'No')
            elif isinstance(v,float):
                cells.append(f'{v:.4f}' if k in METRICS[:3] else f'{v:.3f}')
            else:
                cells.append(escape(str(v)))
        text += '<tr>'+''.join(f'<td>{v}</td>' for v in cells)+'</tr>'
    return text+'</tbody></table></div>'


def render(tmp,tables,chosen,example,maps,audit):
    scope = 'Development smoke test · reduced cohort and training' if audit['smoke'] else 'Full development out-of-fold benchmark'
    folder = tmp/'report/figures'
    folder.mkdir(parents=True)
    selected,diagnostic = models(chosen)
    curves = unique('truth','rf','matched-unet',*selected)
    names = {n:label(n) for n in unique(*curves,'cdm')}
    if diagnostic:
        names['padt-radial'] += ' (diagnostic)'
    colors = {**COLORS,**{n:c for n,c in zip((n for n in curves if n not in COLORS),('#b03659','#007f66'))}}
    gaussian = read_json(tmp/'benchmark_spec.json')['gaussian']
    spatial(folder,maps,example,selected,names,gaussian,audit['smoke'])
    radial(folder,tables['radial_profiles'],curves,names,colors,audit['smoke'])
    central(folder,tables['central_responses'],tables['central_contrasts'],curves,names,colors,audit['smoke'])
    by = {r['model']:r for r in tables['overall_benchmark']}
    first = [by[n] for n in unique('identity','gaussian','rf','cnn','unet','matched-unet',*selected)
             if n in by and not (diagnostic and n=='padt-radial' and n!=chosen['best_reconstruction_model'])]
    paired = {(r['model'],r['reference'],r['metric']):r for r in tables['paired_comparisons'] if r['sigma']=='overall'}
    def change(name,ref,k):
        d = paired[name,ref,k]
        dec = 4 if k in METRICS[:3] else 3
        return f'{d["difference"]:+.{dec}f} [{d["ci_low"]:+.{dec}f}, {d["ci_high"]:+.{dec}f}]'
    def bullets(items):
        return '<ul>'+''.join(f'<li>{escape(it)}</li>' for it in items)+'</ul>'
    standard = []
    for n in ('gaussian','rf','cnn','unet'):
        if n in by:
            gains = ', '.join(f'{title} {100*(1-by[n][k]/by["identity"][k]):+.2f}%'
                              for title,k in zip(('Log','LF','HF'),METRICS[:3]) if by['identity'][k]>0)
            standard.append(f'{label(n)} · reductions versus Identity · {gains}')
    optional = [f'{label(n)} unavailable. {"; ".join(m["reasons"])}'
                for n,m in audit['optional'].items() if not m['available']]
    architecture = [
        f'{label(n)} versus {label(r)} · radial Δ {change(n,r,METRICS[3])} pp, HF Δ {change(n,r,METRICS[2])} dex'
        for n,r in (('radial-expert','p4'),('padt-fixed','matched-unet'),('padt-adaptive','padt-fixed'),('padt-radial','padt-adaptive'))]
    multiscale = [f'{label(n)} versus Matched U-Net · LF Δ {change(n,"matched-unet",METRICS[1])} dex, '
                  f'HF Δ {change(n,"matched-unet",METRICS[2])} dex' for n in ('padt-fixed','padt-adaptive')]
    loss = []
    for title,n,r in (('TV sweep endpoint','padt-tv-strong','padt-radial'),
                      ('Zero-Log balance endpoint','padt-balance-00','padt-tv-low'),
                      ('HF addition','padt-tv-low-hf','padt-tv-low'),('Mass addition','padt-tv-low-mass','padt-tv-low'),
                      ('Zero-Log multi-objective endpoint','padt-multi-physical','padt-multi-reconstruction')):
        loss.append(f'{title} · Log Δ {change(n,r,METRICS[0])} dex, radial Δ {change(n,r,METRICS[3])} pp, '
                    f'central contrast Δ {change(n,r,METRICS[4])} pp')
    central_values = {n:[r['mean_contrast_pp'] for r in tables['central_contrasts'] if r['model']==n] for n in curves}
    population = [f'{names[n]} · signed mean contrasts {central_values[n][0]:+.3f} pp and {central_values[n][1]:+.3f} pp'
                  for n in curves]
    sensitivity = [f'{100*r["tolerance"]:.0f}% · {len(r["qualified"])} qualify, {len(r["frontier"])} on the frontier. '
                   f'{label(r["selected"]) if r["selected"]!=NO_MODEL else NO_MODEL}.'
                   for r in chosen['sensitivity']]
    best = chosen['best_reconstruction_model']
    balance = chosen['balanced_physics_guided_model']
    if diagnostic:
        final = 'No PADT spatial variant satisfied all primary guardrails. PADT-Radial appears in the figures as a diagnostic comparator.'
    else:
        final = (f'{label(balance)} passed the 5% guardrails and had the lowest radial error on the eligible Pareto frontier. '
                 f'Its paired radial difference versus Matched U-Net was {change(balance,"matched-unet",METRICS[3])} pp.')
    links = ' · '.join(f'<a href="../{p.name}">{p.name}</a>' for p in sorted(tmp.iterdir()) if p.is_file())
    images = ''.join(f'<figure><a href="figures/{f.stem}.pdf">PDF</a>'
                     f'<img loading="lazy" src="figures/{f.name}" alt="{escape(f.stem.replace("_"," "))}"></figure>'
                     for f in sorted(folder.glob('*.png')))
    parts = [
        ('Dataset and evaluation protocol',f'<p><strong>{scope}</strong></p>'
         f'<p>{audit["rows"]:,} projections, {audit["halos"]} snapshot halos and five development outer folds. Each halo contributes '
         'its three projections equally. The five columns are all lower-is-better. Central contrast error is calculated within '
         'each matched projection. Intervals use 1,000 paired halo resamples with seed 2026.</p>'),
        ('Final benchmark results','<h3>Table 1 · Main benchmark</h3>'+table(first,model_notes=True)+bullets(standard+optional)+
         '<p>Counts and all evaluated models are available in the linked overall and slice outputs.</p>'),
        ('Architecture ablation','<h3>Table 2 · Fit-matched comparisons</h3>'+table(tables['architecture_ablation'])+
         bullets(architecture+multiscale)+
         '<p>Δ denotes candidate minus reference, with the paired percentile interval in brackets. '
         'Matched U-Net versus PADT-Fixed compares the complete reconstruction paths.</p>'),
        ('Loss ablation and reconstruction–physics trade-off',
         '<p>Coefficients are fixed inputs in Log, radial, TV, high-frequency and mass order. '
         'Existing gradient records provide supplementary context about the actual weighted gradients.</p>'+bullets(loss)+
         '<details><summary>Table 3 · Complete supplementary loss ablation</summary>'+
         table(tables['loss_ablation'],('experiment_group','nominal_coefficients','primary_eligible','pareto_status'))+'</details>'),
        ('Scientific figures',images+'<p>Population mean central contrasts are descriptive. Individual-halo cross-section accuracy '
         'is evaluated with the joint contrast MAE.</p>'+bullets(population)),
        ('Final model selection',f'<p>Best reconstruction · {escape(label(best))}</p><p>{escape(final)}</p>'+
         '<p>Balanced eligibility requires Log MAE, LF-MAE and HF-MAE within the selected tolerance, central '
         'contrast no worse, and strictly lower radial error with a paired interval upper endpoint below zero.</p>'+
         bullets(sensitivity)+'<p><a href="../selection_sensitivity.csv">Every PADT candidate and rejection reason</a></p>'),
        ('Limitations and conclusions',
         '<p>All scores are development OOF scores. This benchmark was revised after earlier development experiments. '
         'Historical fits used different training protocols from the matched contrasts. The Gaussian scale is an engineering '
         'evaluation scale. HF-MAE measures a complementary Gaussian residual and is not a direct measurement of physical '
         'substructure recovery. Central contrast error cannot detect a common bias across all three central responses. '
         'Radial profiles describe projected density. Bootstrap intervals are conditional on the existing fitted models. '
         'Snapshot-halo grouping does not establish independent cross-redshift lineages or capture training-seed variability. '
         'No held-out targets were accessed and no models were trained or retrained.</p>'+f'<p>{links}</p>'),
    ]
    head = '''<!doctype html><html lang="en"><meta charset="utf-8"><title>Frozen Final Benchmark</title>
<style>
body{font:16px system-ui,sans-serif;max-width:1180px;margin:2.5rem auto;padding:0 1rem;color:#172637}
h2{border-top:1px solid #d6dfe7;margin-top:2.2rem;padding-top:.8rem}
table{border-collapse:collapse;width:100%}.table{overflow:auto}td,th{border-bottom:1px solid #e0e7ef;padding:.48rem;text-align:right}
td:first-child,th:first-child{text-align:left}small{display:block;color:#415468;font-size:.75rem}
figure{margin:1.3rem 0}img{display:block;width:100%;height:auto}a{color:#1b568a}li{margin:.35rem 0}
details{padding:.5rem;border:1px solid #d6dfe7}summary{cursor:pointer}
</style><h1>Frozen Final Benchmark</h1>'''
    (tmp/'report/index.html').write_text(head+''.join(f'<section><h2>{h}</h2>{s}</section>' for h,s in parts)+'</html>',
                                        encoding='utf-8')
