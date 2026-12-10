"""Three figure categories and a self-contained HTML benchmark report."""
import base64
from html import escape

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from ..io import SIGMAS
from .metrics import LABELS, METRICS

NAMES = {'cdm':'CDM input','truth':'True SIDM','identity':'CDM identity','rf':'Random Forest',
         'unet':'Original U-Net','e1-full':'E1 (full)','e1-matched':'E1 (matched)','h1':'H1',
         'h2-control':'H2-control','h2-transport':'H2-transport','h2-full':'H2-full'}
COLORS = dict(zip(NAMES, ('#41474d','#111820','#82868b','#a26a05','#266aab','#6a4b9b',
                         '#428cbd','#14928a','#769c27','#cc527b','#c44330')))
STYLE = {'truth':'-', 'identity':':', 'rf':'--', 'unet':'-', 'e1-full':'--',
         'e1-matched':':', 'h1':'-', 'h2-control':'-.', 'h2-transport':':', 'h2-full':'-'}


def scope_label(state):
    return {'smoke':'DEVELOPMENT SMOKE TEST', 'cv':'FIVE-FOLD DEVELOPMENT CV',
            'final':'INDEPENDENT HELD-OUT EVALUATION'}[state['mode']]


def save(fig, out, name):
    fig.savefig(out/f'{name}.png', dpi=190, facecolor='white')
    fig.savefig(out/f'{name}.pdf', facecolor='white')
    plt.close(fig)


def radial(out, records, models, status):
    fig, axes = plt.subplots(2,3, figsize=(12,6.6), sharex=True, layout='constrained')
    fig.suptitle(f'{status}  |  Halo-averaged radial profiles', fontsize=14, weight='bold')
    for j,sigma in enumerate(SIGMAS):
        for name in ('truth', *models):
            rows = [r for r in records if r['model']==name and r['sigma']==sigma]
            radii = [r['radius_px'] for r in rows]
            for ax,key in zip(axes[:,j], ('density','change_pp')):
                ax.plot(radii, [r[key] for r in rows], label=NAMES[name], color=COLORS[name], ls=STYLE[name],
                        lw=2.1 if name=='truth' else 1.35)
                if name == 'truth':
                    ax.fill_between(radii, [r[f'{key}_q25'] for r in rows], [r[f'{key}_q75'] for r in rows],
                                    color=COLORS[name], alpha=.12, linewidth=0)
        axes[0,j].set(title=f'SIDM {sigma:g}', yscale='log')
        axes[1,j].set(xlabel='Radius (pixels)')
        axes[1,j].axhline(0, c='#848c94', lw=.6)
        for ax in axes[:,j]:
            ax.grid(alpha=.2)
    axes[0,0].set(ylabel='Annular mean projected density')
    axes[1,0].set(ylabel='Density change vs CDM (pp)')
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc='outside lower center', ncols=5,
               fontsize=8, frameon=False)
    save(fig,out,'radial_profiles')


def physical(out, records, models, status):
    fig, axes = plt.subplots(1,2, figsize=(11,4.65), layout='constrained')
    fig.suptitle(f'{status}  |  Physical response', fontsize=14, weight='bold')
    for name in ('truth',*models):
        rows = [r for r in records if r['model']==name]
        for ax,key in zip(axes,('central_reduction_pp','tv_response_pp')):
            ax.plot([r['sigma'] for r in rows], [r[key] for r in rows], label=NAMES[name],
                    color=COLORS[name], ls=STYLE[name], marker='o', ms=4, lw=2 if name=='truth' else 1.3)
    for ax,label in zip(axes,('Central density reduction (pp)','Normalized TV response (pp)')):
        ax.set(xticks=SIGMAS, xlabel='SIDM cross section', ylabel=label)
        ax.axhline(0, c='#848c94', lw=.6)
        ax.grid(alpha=.22)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncols=5,
               fontsize=8, frameon=False)
    save(fig,out,'physical_response')


def spatial(out, case, fields, models, status):
    names = ('cdm','truth',*[name for name in models if name!='identity'])
    x = np.asarray(fields['cdm'], dtype=float)
    for k,sigma in enumerate(SIGMAS):
        truth = np.asarray(fields['truth'][k], dtype=float)
        maps = np.stack([x, *[np.asarray(fields[name][k], dtype=float) for name in names[1:]]])
        logs = np.log10(maps)
        images = (logs, 100*(maps-x)/x, logs-np.log10(truth))
        low,high = np.quantile(logs,[.01,.99])
        changes, errors = (max(1e-8,float(np.quantile(np.abs(a),.99))) for a in images[1:])
        settings = ((low,high,'magma','Log density (dex)'),(-changes,changes,'RdBu_r','Change vs CDM (pp)'),
                    (-errors,errors,'RdBu_r','Signed log error (dex)'))
        fig, axes = plt.subplots(3,len(names), figsize=(max(7,1.52*len(names)+.85),5.0),
                                 squeeze=False, layout='constrained')
        fig.suptitle(f"{status}  |  {case['level']} CDM mass proxy · SIDM {sigma:g} · row {case['row']}",
                     fontsize=13, weight='bold')
        for r,(data,(vmin,vmax,cmap,label)) in enumerate(zip(images, settings)):
            for j,name in enumerate(names):
                ax = axes[r,j]
                image = ax.imshow(data[j], vmin=vmin, vmax=vmax, cmap=cmap, origin='upper', interpolation='nearest')
                ax.set_axis_off()
                if r == 0:
                    ax.set_title(NAMES[name],fontsize=8.6)
            color = fig.colorbar(image, ax=axes[r], shrink=.84, pad=.012)
            color.ax.tick_params(labelsize=7)
            color.set_label(label, fontsize=8)
        save(fig,out,f"spatial_{case['level'].lower()}_{sigma:g}")


def render(out, profiles, response, cases, example_fields, state):
    out.mkdir()
    models, status = state['models'], scope_label(state)
    radial(out, profiles, models, status)
    physical(out, response, models, status)
    for case in cases:
        spatial(out, case, example_fields[case['level']], models, status)


def number(value, signed=False):
    if value is None:
        return 'N/A'
    return f'{value:+.5f}' if signed else f'{value:.5f}'


def table(headers, rows):
    header = ''.join(f'<th scope="col">{escape(str(s))}</th>' for s in headers)
    body = ''.join('<tr>'+''.join(f'<td>{escape(str(s))}</td>' for s in r)+'</tr>' for r in rows)
    return f'<div class="table"><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>'


def image(root, filename, description):
    content = base64.b64encode((root/'figures'/f'{filename}.png').read_bytes()).decode('ascii')
    return f'<img alt="{escape(description)}" src="data:image/png;base64,{content}">'


def component_note(overall):
    conclusions = []
    for a,b in (('e1-full','e1-matched'),('e1-matched','h1'),('h1','h2-transport'),
                ('h1','h2-control'),('h2-control','h2-full')):
        if a not in overall or b not in overall:
            continue
        row = [NAMES[a], NAMES[b]]
        for k in METRICS:
            av,bv = overall[a].get(k),overall[b].get(k)
            row.append(number(bv-av, True) if av is not None and bv is not None else 'N/A')
        conclusions.append(row)
    return conclusions


def build_html(root, summary, paired, forecasters, state, metrics, projections):
    labels = dict(zip(METRICS, LABELS))
    overall = {r['model']: r for r in summary if r['sigma']=='all'}
    headings = ['Model',*(labels[k] for k in metrics)]

    def score_table(records):
        return table(headings, [[NAMES[r['model']],*[number(r[k]) for k in metrics]] for r in records])

    splits = []
    archives = []
    for fold, config in state['folds'].items():
        data = config['roles']
        splits.append([fold,*[len(data[role]) for role in ('base','fit','calibration','monitor','outer')]])
        alpha = forecasters[fold]['h1_alpha']
        reused = ', '.join(NAMES[n] for n in config['reuse'])
        archives.append([fold, ', '.join(f'{a:g}' for a in alpha) if alpha is not None else 'N/A', reused or 'None'])

    contents = [
        '<h2>Protocol</h2>',
        f"<p>{projections:,} assessed projections from {next(iter(overall.values()))['n_halos']:,} snapshot halos. "
        f"Seed {state['spec']['seed']}. E1 and U-Net use epoch {state['spec']['base_epochs']} for the fixed base horizon. "
        f"H2 runs for {state['spec']['epochs']} epochs and selects checkpoints on the separate inner monitor. "
        "Metrics are averaged per halo before pooling. Undefined values are excluded from the corresponding metric and interval.</p>",
        ('<p><strong>Smoke-test results only.</strong> The limited fit and assessment budgets exercise implementation.</p>'
         if state['smoke'] else ''),
        table(['Fold','Matched base fit','H2 fit','Radial calibration','Inner monitor','Assessment'], splits),
        table(['Fold','H1 alpha (0.1, 0.3, 1)','Reused archives'], archives),
        '<h2>Table 1 · Overall performance</h2>', score_table(overall.values()),
        '<h2>Table 2 · Performance by cross section</h2>',
    ]
    for sigma in SIGMAS:
        contents += [f'<h3>SIDM {sigma:g}</h3>', score_table(r for r in summary if r['sigma']==sigma)]
    contents += [
        '<p>Radial change uses equal-weight annuli on the original disk. Normalized TV is the sum of absolute internal horizontal '
        'and vertical differences divided by total linear projected density. Constant CDM maps have undefined TV response. '
        'Delta correlation uses relative density-change fields and is undefined for constant changes, including identity. '
        'Sliced W1 averages exact one-dimensional W1 distances over eight fixed projections at pixel spacing. It approximates '
        'spatial discrepancy with mass normalized to one. Log MAE is in log10 density.</p>',
        '<h2>Paired halo-level uncertainty</h2>',
        '<p>Entries are raw model minus reference with 95% paired halo-bootstrap intervals. '
        'Intervals are conditional on the fitted models. Per-cross-section intervals and effective sample counts are in paired.csv.</p>',
    ]
    for ref in ('unet','e1-matched'):
        index = {(r['model'],r['metric']):r for r in paired if r['sigma']=='all' and r['reference']==ref}
        if not index:
            continue
        rows = []
        for name in state['models']:
            if name==ref:
                continue
            cells = []
            for metric in metrics:
                r = index[name, metric]
                cells.append(f"{number(r['delta'],True)} [{number(r['ci_low'],True)}, {number(r['ci_high'],True)}]"
                             if r['delta'] is not None else 'N/A')
            rows.append([NAMES[name],*cells])
        contents += [f'<h3>Against {NAMES[ref]}</h3>', table(headings, rows)]
    changes = component_note(overall)
    if changes and state['spec']['sliced_transport']:
        contents += ['<h2>Hybrid component comparisons</h2>',
                     '<p>Entries are paired-model mean differences on the common assessment set, with positive values '
                     'indicating an increase in the comparison column. Lower errors and higher correlation are preferred. '
                     'The E1 comparison retains the difference in training cohort size.</p>',
                     table(['Reference','Comparison',*(labels[k] for k in metrics)], changes)]
    contents += [
        '<h2>Figure 1 · Radial density profiles</h2>',
        image(root,'radial_profiles','Absolute and relative radial density profiles by cross section'),
        '<p>The ground-truth band is the interquartile spread across halos. Radius is in pixels.</p>',
        '<h2>Figure 2 · Matched spatial comparisons</h2>',
        '<p>Examples use projection zero from halos ranked by the mean summed CDM density across projections. '
        'Ranks are the 10th, 50th and 90th percentiles on the assessment set. CDM input also represents identity. '
        'The three rows share respective scales for density, change and signed error within each example.</p>',
    ]
    for group in ('low','median','high'):
        for sigma in SIGMAS:
            contents.append(image(root, f'spatial_{group}_{sigma:g}', f'{group} CDM mass proxy, SIDM {sigma:g}'))
    contents += [
        '<h2>Figure 3 · Physical response</h2>',
        image(root,'physical_response','Central density reduction and normalized total variation response versus cross section'),
        '<p>Central reduction uses the existing core, radius below 2 pixels, and compares summed native linear density with CDM. '
        'Positive central values indicate a reduction. Lines connect the observed means at the three cross sections.</p>',
        f"<footer>Protocol {state['protocol_id']}</footer>",
    ]
    scope = scope_label(state)
    (root/'index.html').write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Stage 5 physics benchmark</title><style>
body{{margin:0;background:#f2f6f7;color:#172f40;font:15px/1.55 system-ui,sans-serif}}
main{{max-width:1260px;margin:0 auto;background:white;padding:2rem clamp(1rem,4vw,4rem)}}
h1{{font-size:clamp(1.7rem,3.2vw,2.7rem);margin:.4rem 0}}
h2{{margin-top:2.3rem;border-bottom:1px solid #c9d7dd;padding-bottom:.35rem}}
h3{{margin-bottom:.35rem}} .scope{{font-size:.82rem;letter-spacing:.12em;font-weight:700;color:#086b65}}
.table{{overflow:auto}} table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
th,td{{text-align:right;padding:.35rem .55rem;border-bottom:1px solid #dce6eb;white-space:nowrap}}
th{{background:#e3f0ee}} th:first-child,td:first-child{{text-align:left}}
tr:nth-child(even){{background:#f6f9fa}} img{{display:block;max-width:100%;margin:.8rem 0}} footer{{color:#476171;overflow-wrap:anywhere}}
</style><main><span class="scope">{scope}</span><h1>Stage 5 physics benchmark</h1>{''.join(contents)}
</main></html>''',encoding='utf-8')
