"""Comparable development reports and native-pixel scientific figures."""
import csv
from html import escape

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from ...io import SIGMAS
from ...stage5_cv.metrics import LABELS, METRICS
from ...structure_metrics import detect_peaks, high_pass, match_peaks, valid_region
from ...geometry import Geometry
from ..padt.physics import TERMS
from .selection import PROMOTION_RULE
from .gradient_diagnostics import GROUPS, MODELS

LABEL = {'identity':'CDM identity', 'unet':'Archived Original U-Net', 'matched-unet':'Matched Original U-Net',
         'h1':'Stage 5 H1', 'h2-full':'Stage 5 H2-full', 'p4':'Empirical P4', 'radial-expert':'Radial expert',
         'cdm':'CDM', 'truth':'True SIDM'}


def save(folder, name, fig, smoke):
    if smoke:
        fig.text(.01,-.025,'Real-development-data smoke test | two epochs',fontsize=8,color='.35')
    for extension in ('png','pdf'):
        fig.savefig(folder/f'{name}.{extension}', dpi=220, bbox_inches='tight')
    plt.close(fig)


def profiles(write_figure, result, shown):
    fig, axes = plt.subplots(3, 3, figsize=(12,9), layout='constrained')
    for j,sigma in enumerate(SIGMAS):
        for name in ('cdm','truth',*shown):
            rows = [r for r in result['radial_profiles'] if r['sigma']==sigma and r['model']==name]
            for i,key in enumerate(('density','change_pp','signed_bias_pp')):
                axes[i,j].plot([r['radius_px'] for r in rows], [r[key] for r in rows],
                               label=LABEL.get(name,name), lw=1.4, ls='--' if name=='truth' else '-')
        axes[0,j].set(title=f'SIDM {sigma}', yscale='log')
        axes[2,j].set_xlabel('Radius (pixels)')
    for ax,label in zip(axes[:,0],('Density (native units)', 'Change from CDM (pp)', 'Signed bias vs SIDM (pp)')):
        ax.set_ylabel(label)
    axes[0,-1].legend(fontsize=6)
    write_figure('radial_profiles',fig)


def responses(write_figure, result, shown):
    fig, axes = plt.subplots(1, 2, figsize=(11,4), layout='constrained')
    for ax,pred,truth,title in zip(axes, ('prediction_tv_response_pp','total_density_response_pp'),
                                    ('truth_tv_response_pp','truth_total_density_response_pp'),
                                    ('Signed TV response (pp)','Signed projected density response (pp)')):
        subset = [r for r in result['summary'] if r['model']=='identity' and r['sigma'] in SIGMAS]
        ax.plot(range(3), [r[truth] for r in subset], 'k--o', label='True SIDM')
        for model in shown:
            rows = [r for r in result['summary'] if r['model']==model and r['sigma'] in SIGMAS]
            ax.plot(range(3), [r[pred] for r in rows], marker='.', label=LABEL.get(model,model))
        ax.axhline(0,color='.7',lw=.7)
        ax.set(ylabel=title, xticks=range(3),xticklabels=SIGMAS,xlabel='SIDM cross section')
    axes[-1].legend(fontsize=6)
    write_figure('signed_responses',fig)


def ring_artifacts(write_figure, result, shown):
    fig, axes = plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,key,title in zip(axes,('annular_jump_dex','rim_jump_dex'),('Annular boundaries','Outer rim')):
        for model in shown:
            rows = [r for r in result['summary'] if r['model']==model and r['sigma'] in SIGMAS]
            if any(r[key] is not None for r in rows):
                ax.plot(range(3),[r[key] for r in rows],'.-',label=LABEL.get(model,model))
        ax.set(title=title, ylabel='Mean correction-factor jump (dex)', xlabel='SIDM cross section',
               xticks=range(3),xticklabels=SIGMAS)
    axes[-1].legend(fontsize=6)
    write_figure('annular_artifacts',fig)


def trajectories(write_figure, histories):
    fig, axes = plt.subplots(2,3,figsize=(11,6),layout='constrained')
    for key,title,ax in zip((*METRICS,'radial_ratio_mse'),(*LABELS,'Direct radial ratio MSE'),axes.flat):
        for name,rows in histories.items():
            vals = [r.get(key,r['metrics'].get(key)) for r in rows]
            if any(v is not None for v in vals):
                ax.plot([r['epoch'] for r in rows],vals,'.-',label=LABEL.get(name,name))
        ax.set(title=title,xlabel='Epoch')
    axes[0,-1].legend(fontsize=6)
    write_figure('monitor_curves',fig)

    fig, axes = plt.subplots(2,5,figsize=(15,6),layout='constrained')
    titles = ('Log MAE','Radial MSE','TV response MAE','High-frequency MAE','Relative mass MAE')
    for i,field in enumerate(('raw_terms','weighted_terms')):
        for j,(key,title) in enumerate(zip(TERMS,titles)):
            ax = axes[i,j]
            for name,rows in histories.items():
                ax.plot([r['epoch'] for r in rows],[r[field][key] for r in rows],'.-',label=LABEL.get(name,name))
            ax.set(title=title, xlabel='Epoch')
    axes[0,0].set_ylabel('Raw loss')
    axes[1,0].set_ylabel('Weighted loss')
    axes[0,-1].legend(fontsize=6)
    write_figure('loss_curves',fig)


def peak_crop(hp, region):
    peaks = detect_peaks(hp, region)
    r,c = peaks[0] if len(peaks) else np.unravel_index(np.argmax(np.where(region,hp,-np.inf)), hp.shape)
    return (max(0,c-12)-.5,min(99,c+12)+.5), (min(99,r+12)+.5,max(0,r-12)-.5)


def atlas(write_figure, case, maps, shown, label, region):
    names = ('cdm','truth',*shown)
    cdmlog = np.log10(maps['cdm'])
    for j,sigma in enumerate(SIGMAS):
        logs = np.stack([cdmlog if n=='cdm' else np.log10(maps[n][j]) for n in names])
        densities = np.stack([maps['cdm'] if n=='cdm' else maps[n][j] for n in names])
        hp = high_pass(logs)
        change = 100*(densities/maps['cdm']-1)
        error = logs-logs[1]
        crop = peak_crop(hp[0],region)
        truth_peaks = detect_peaks(hp[1],region)
        layers = [('Log density (dex)', logs, 'magma', float(logs.min()),float(logs.max()))]
        for title,a in (('SIDM / CDM change (pp)',change),('Signed error (dex)',error),('High pass (dex)',hp),
                        ('Peak correspondence',hp)):
            lim = max(float(np.quantile(np.abs(a), .995)), 1e-6)
            layers.append((title,a,'RdBu_r',-lim,lim))
        fig, axes = plt.subplots(len(layers), len(names), figsize=(2.05*len(names),10),
                                 layout='constrained', squeeze=False)
        for row, (title, layer, cmap, low, high) in enumerate(layers):
            for col,name in enumerate(names):
                ax = axes[row,col]
                frame = ax.imshow(layer[col], cmap=cmap, vmin=low, vmax=high, interpolation='none')
                ax.set(xticks=[], yticks=[])
                if row==0:
                    ax.set_title(LABEL.get(name,name).replace('Original U-Net','Original\nU-Net'),fontsize=8)
                if col==0:
                    ax.set_ylabel(title,fontsize=8)
                if row==4:
                    pred = detect_peaks(hp[col],region)
                    m = match_peaks(pred,truth_peaks)
                    false = np.delete(pred,m.left,axis=0)
                    ax.scatter(truth_peaks[:,1],truth_peaks[:,0],marker='o',s=28,facecolors='none',edgecolors='black')
                    ax.scatter(pred[m.left,1],pred[m.left,0],marker='+',s=23,c='lime')
                    ax.scatter(false[:,1],false[:,0],marker='x',s=24,c='yellow')
                    ax.set(xlim=crop[0],ylim=crop[1])
            fig.colorbar(frame, ax=axes[row,:],shrink=.85,extend='both' if row else 'neither',pad=.01)
        fig.suptitle(f'{label} CDM mass rank · row {case["row"]} · SIDM {sigma}\n'
                     'Peak zoom · black circles truth · green plus matched · yellow crosses unmatched')
        write_figure(f'{label.lower()}_maps_sigma{sigma}',fig)


def multipliers(write_figure, rows):
    names = [n.removesuffix('/detail') for n in rows[0][1] if n.endswith('/detail')]
    if not names:
        return
    fig, axes = plt.subplots(len(rows)*len(names),3,figsize=(9,2.65*len(rows)*len(names)),
                             layout='constrained',squeeze=False)
    for i,((rank, maps), model) in enumerate((pair, n) for pair in rows for n in names):
        for j,sigma in enumerate(SIGMAS):
            ax = axes[i,j]
            frame = ax.imshow(maps[f'{model}/detail'][j],vmin=.5,vmax=1.5,cmap='RdBu_r',interpolation='none')
            ax.set(xticks=[],yticks=[])
            if i==0:
                ax.set_title(f'SIDM {sigma}')
        axes[i,0].set_ylabel(f'{rank}\n{model}',fontsize=8)
    fig.colorbar(frame,ax=axes,shrink=.7,label='Adaptive detail multiplier')
    write_figure('adaptive_detail',fig)


def gradient_figures(folder, write_figure):
    """Plot recorded values at their measured epochs, with shared comparison axes."""
    def records(name):
        with (folder/f'{name}.csv').open(encoding='utf-8-sig', newline='') as f:
            return list(csv.DictReader(f))

    norms, alignment = records('gradient_norms'), records('gradient_alignment')
    colors = dict(zip(TERMS, plt.get_cmap('tab10').colors[:len(TERMS)]))
    epochs = sorted({int(row['epoch']) for row in norms})

    def grid(name, models, rows, key, term_key, ylabel, limits=None):
        fig, axes = plt.subplots(len(models),len(GROUPS),figsize=(13,2.25*len(models)),
                                 sharex=True,sharey=True,squeeze=False,layout='constrained')
        for i, model in enumerate(models):
            for j, group in enumerate(GROUPS):
                ax = axes[i,j]
                for term in TERMS:
                    samples = [r for r in rows if r['model_id']==model and r['parameter_group']==group
                               and r[term_key]==term and r[key]!='']
                    ax.scatter([int(r['epoch']) for r in samples],[float(r[key]) for r in samples],
                               color=colors[term],s=15)
                if key == 'cosine_similarity_with_log_mae':
                    ax.axhline(0, color='.45', linewidth=.7)
                if limits is not None:
                    ax.set_ylim(*limits)
                ax.set_xticks(epochs)
                if i==0:
                    ax.set_title(group.replace('_',' '))
                if j==0:
                    ax.set_ylabel(model,fontsize=8)
        legend = [plt.Line2D([],[],marker='o',ms=4,ls='',color=color,label=term)
                  for term,color in colors.items() if term in {r[term_key] for r in rows}]
        fig.legend(handles=legend,loc='outside upper center',ncol=len(legend),fontsize=7)
        fig.supxlabel('Diagnostic epoch')
        fig.supylabel(ylabel)
        write_figure(name,fig)

    grid('gradient_weighted_norms', MODELS, norms, 'weighted_gradient_l2','loss_name','Weighted gradient L2')
    grid('gradient_relative_norms', MODELS, norms, 'relative_gradient_norm','loss_name','Relative gradient norm', (0,1))
    grid('gradient_alignment', MODELS, alignment, 'cosine_similarity_with_log_mae','physical_loss_name',
         'Cosine with weighted Log MAE', (-1,1))
    grid('gradient_physics_comparison', MODELS[-2:], norms, 'weighted_gradient_l2','loss_name','Weighted gradient L2')


def report_tradeoff(decision, role):
    if role != 'calibration':
        return ''
    candidates = [r for r in decision['candidates'] if r['model']=='padt-physics-first']
    if not candidates:
        return ''
    cells = []
    for row in candidates:
        radial = row['radial_reduction']
        tv = row['tv_reduction']
        change = lambda n: 'N/A' if n is None else f'{100*n:+.2f}%'
        status = ', '.join(row['reasons']) if row['reasons'] else 'eligible'
        cells.append(f'<li>Epoch {row["epoch"]} · radial reduction {change(radial)} · '
                     f'TV error reduction {change(tv)} · {escape(status)}</li>')
    return '<h2>Physics-First calibration trade-off</h2><ul>'+''.join(cells)+'</ul>'


def render(tmp, result, histories, decision, state, role):
    folder = tmp/'figures'
    folder.mkdir()

    def write_figure(name, fig):
        save(folder, name, fig, state['smoke'])

    selected = decision['selected']
    chosen = f'{selected["model"]}@{selected["epoch"]:02d}' if selected else None
    shown = ('identity','unet','matched-unet','h1','h2-full','p4','radial-expert')
    if chosen:
        shown += (chosen,)
    profiles(write_figure,result,shown)
    responses(write_figure,result,shown)
    ring_artifacts(write_figure,result,shown)
    trajectories(write_figure,histories)
    # Use one fixed diagnostic example per adaptive variant at calibration, even if none qualifies.
    details = [chosen] if role=='assessment' and chosen else []
    if role=='calibration':
        details = [f'{name}@{state["config"]["epochs"]:02d}' for name in state['config']['objectives']
                   if name!='padt-fixed']
        if chosen and chosen not in details:
            details.append(chosen)
    rows, used = [], set()
    region = valid_region(Geometry())
    for label,case in result['cases'].items():
        idx = case['index']
        if idx in used:
            continue
        used.add(idx)
        maps = result['images'][idx]
        if role=='assessment':
            atlas(write_figure,case,maps,shown,label,region)
        if role=='assessment' or label=='Median':
            rows.append((label,{k:maps[k] for name in details if (k:=f'{name}/detail') in maps}))
    multipliers(write_figure,rows)
    gradient_text = ''
    if 'diagnostics' in state:
        gradient_figures(tmp,write_figure)
        gradient_text = (
            '<h2>Fit-only gradient diagnostics</h2>'
            '<p>Configured coefficients are fixed inputs. Weighted objective-value shares divide each '
            'weighted loss by the total objective value. Weighted gradient L2 measures the derivative '
            'of each weighted loss before optimizer transformations. Relative gradient norms divide each '
            'L2 norm by the sum of loss-gradient norms within its parameter group. Cosines measure '
            'alignment with the weighted Log MAE gradient. They do not establish a causal effect on '
            'benchmark metrics. Missing points are undefined.</p>'
        ) + report_tradeoff(decision,role)

    scope = 'Real-development-data smoke test · two epochs' if state['smoke'] else 'Controlled development screen · fold 0'
    decision_text = f'Frozen candidate {chosen}' if chosen else 'No candidate qualified on calibration.'
    if role=='assessment' and chosen:
        passed = decision['assessment_promotion']['eligible']
        decision_text += ' met the promotion criteria on assessment.' if passed else ' did not meet the promotion criteria on assessment.'
    def cell(value):
        return 'N/A' if value is None else escape(f'{value:.6g}' if isinstance(value,float) else str(value))
    headers = ('Model', 'SIDM cross section', 'Halos', *LABELS)
    content = ''.join('<tr>'+''.join(f'<td>{cell(v)}</td>' for v in
                      (LABEL.get(r['model'],r['model']),r['sigma'],r['n_halos'],*(r[key] for key in METRICS)))+
                      '</tr>' for r in result['summary'])
    links = ' · '.join(f'<a href="{p.name}">{p.name}</a>' for p in sorted(tmp.iterdir()) if p.is_file())
    figures = ''.join(f'<section><h2>{escape(p.stem.replace("_"," "))}</h2>'
                      f'<a href="figures/{p.with_suffix(".pdf").name}">PDF</a>'
                      f'<img loading="lazy" src="figures/{p.name}" alt="{escape(p.stem)}"></section>'
                      for p in sorted(folder.glob('*.png')))
    detail_text = ('Adaptive multiplier maps are unavailable for this role.' if not (folder/'adaptive_detail.png').exists()
                   else 'Adaptive multiplier maps use a fixed 0.5–1.5 color scale.')
    (tmp/'index.html').write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8">
<title>Stage 6 v2 {role}</title><style>
body{{font:16px system-ui,sans-serif;max-width:1200px;margin:3rem auto;padding:0 1rem;color:#152638}}
table{{border-collapse:collapse;width:100%}}td,th{{text-align:right;padding:.35rem .55rem;border-bottom:1px solid #cdd7e2}}
td:first-child,th:first-child{{text-align:left}}img{{display:block;max-width:100%;height:auto}}section{{margin-top:2rem}}a{{color:#134b79}}
</style><h1>Stage 6 v2 · {role.title()}</h1><p><strong>{scope}</strong></p>
<p>{escape(decision_text)}</p><p>{escape(PROMOTION_RULE)}</p>
<p>Metrics average complete projection triplets equally across halos. Paired 95% intervals use 1,000 halo
bootstrap draws against each U-Net. Promotion thresholds are engineering criteria.
N/A denotes an undefined metric or a diagnostic without applicable model outputs.</p>
<p>Peak rates are averaged across defined maps within each halo. Multiplier summaries average per-map
means, standard deviations and tail fractions. Loss shares describe objective values.</p>
<p>{detail_text} Representative masses and projection IDs are frozen from CDM alone.
Tied smoke ranks may share the same halo. Color limits are shared within each map row.</p>
{gradient_text}<p>{links}</p><table><thead><tr>{''.join(f'<th>{h}</th>' for h in headers)}</tr></thead>
<tbody>{content}</tbody></table>{figures}</html>''', encoding='utf-8')
