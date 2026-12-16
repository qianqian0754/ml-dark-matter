"""Publication figures from verified development tables and saved representatives."""
from collections import defaultdict
import ast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator

from ..evaluation.metrics import ADJACENT, LABELS, METRICS, frequency
from ..io import SIGMAS, digest, read_json, write_json

from ..config import DESIGN
from ..artifacts.provenance import csv_records, implementation, publication, verify_output
from ..experiments.benchmark import FIELDS
from ..models import MODELS

DISPLAY = dict(cdm='CDM', truth='True SIDM', p4='Empirical prior (P4)', **MODELS)
DISPLAY['radial-expert'] = 'Radial expert'
COLORS = dict(zip(('truth', *MODELS), ('#172532','#717984','#8658a1','#b76323','#215e9d','#008172')))
PALETTE = ('#216292','#088377','#a95628','#8b509b','#bf4159','#69812d')
STYLE = {'font.family':'DejaVu Sans', 'font.size':9, 'axes.titlesize':10, 'axes.labelsize':9,
         'axes.spines.top':False, 'axes.spines.right':False, 'axes.edgecolor':'#718098',
         'grid.color':'#e3e9ef', 'grid.linewidth':.65, 'pdf.fonttype':42, 'savefig.facecolor':'white',
         'axes.titleweight':'normal', 'figure.titlesize':13}
PANELS = ('Log density (dex)', 'Relative change (pp)', 'Signed log error (dex)', 'HF residual (dex)')


class FigureSet:
    def __init__(self, root):
        self.root = root
        self.records = []

    def save(self, fig, key, caption, source):
        target = self.root/key
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target.with_suffix('.pdf'), bbox_inches='tight', pad_inches=.06)
        fig.savefig(target.with_suffix('.png'), dpi=300, bbox_inches='tight', pad_inches=.06)
        plt.close(fig)
        self.records.append(dict(id=key, caption=caption, source=source,
                                 pdf=f'{key}.pdf', png=f'{key}.png'))


def display(name):
    return DISPLAY.get(name, name)


def _legend(fig, axes, n):
    handles, labels = axes.get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncols=n, frameon=False)


def _axis(ax, xlabel=None, ylabel=None):
    ax.grid(axis='y')
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)


def spatial(fields, i, channel, example, gaussian):
    image = {name:fields[name][i] if name == 'cdm' else fields[name][i, channel] for name in FIELDS}
    density = np.stack([image[name].astype(np.float64) for name in FIELDS])
    logs = np.log10(density)
    relative = 100*(density/density[0]-1)
    residual = logs-logs[1]
    _, high = frequency(residual, gaussian)
    fields = (logs, relative, residual, high)
    fig, axes = plt.subplots(4, 7, figsize=(12, 7.1), layout='constrained')
    for j, name in enumerate(FIELDS):
        axes[0,j].set_title(display(name))
    for r, values in enumerate(fields):
        if r == 0:
            lo, hi = np.percentile(values, [1, 99])
            colors = 'viridis'
        else:
            hi = float(np.percentile(np.abs(values), 99)) or 1.
            lo, colors = -hi, 'RdBu_r'
        if hi == lo:
            lo, hi = lo-.01, hi+.01
        norm = Normalize(lo, hi)
        for j, values_j in enumerate(values):
            ax = axes[r,j]
            artist = ax.imshow(values_j, cmap=colors, norm=norm, interpolation='nearest')
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if j == 0:
                ax.set_ylabel(PANELS[r])
        colorbar = fig.colorbar(artist, ax=axes[r,:], pad=.012, fraction=.020, extend='both')
        colorbar.locator = MaxNLocator(4)
        colorbar.update_ticks()
    fig.suptitle(f'Fold {example["fold"]} · {example["mass_category"]} CDM mass rank · {example["halo"]}'
                 f' · projection 0 · SIDM {SIGMAS[channel]:g} cm²/g')
    return fig


def _profile_curve(ax, groups, names, sigma, value, bands=None):
    for index, name in enumerate(names):
        rows = sorted(groups[name, sigma], key=lambda row:float(row['radius_px']))
        radii = np.array([float(row['radius_px']) for row in rows])
        vals = np.array([float(row[value]) for row in rows])
        color = COLORS.get(name, PALETTE[index % len(PALETTE)])
        ax.plot(radii, vals, color=color, label=display(name), linewidth=1.15,
                linestyle='--' if name == 'truth' else '-', zorder=4 if name == 'truth' else 3)
        if bands and name in ('truth','padt-radial'):
            low, high = [np.array([float(row[key]) for row in rows]) for key in bands]
            ax.fill_between(radii, low, high, color=color, alpha=.16, linewidth=0)


def _by_series(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['model'], float(r['sigma'])].append(r)
    return groups


def population(benchmark):
    abs_rows = _by_series(csv_records(benchmark/'absolute_profiles.csv'))
    rel_rows = _by_series(csv_records(benchmark/'radial_profiles.csv'))
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.3), layout='constrained')
    for j, sigma in enumerate(SIGMAS):
        top, bottom = axes[:,j]
        top.set_title(f'SIDM {sigma:g} cm²/g')
        _profile_curve(top, abs_rows, ('truth', *MODELS), sigma, 'mean_density',
                       ('ci_low_density','ci_high_density'))
        top.set_yscale('log')
        _profile_curve(bottom, rel_rows, ('truth', *MODELS), sigma, 'mean_response_pp',
                       ('ci_low_pp','ci_high_pp'))
        _axis(top, ylabel='Mean density (native units)' if j == 0 else None)
        _axis(bottom, 'Projected radius (px)', 'Mean CDM-relative change (pp)' if j == 0 else None)
        bottom.axhline(0, color='#a5afbc', linewidth=.7)
    fig.suptitle('Population radial density and CDM-relative response')
    _legend(fig, axes[0,0], 6)
    return fig



def central_zoom(benchmark):
    relative = _by_series(csv_records(benchmark/'radial_profiles.csv'))
    figure, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), layout='constrained')
    names = ('truth', *MODELS)
    for ax, sigma in zip(axes, SIGMAS):
        subset = {(name, sigma):[row for row in relative[name, sigma] if float(row['radius_px']) < 10.]
                  for name in names}
        _profile_curve(ax, subset, names, sigma, 'mean_response_pp', ('ci_low_pp','ci_high_pp'))
        ax.set_xlim(0,10)
        ax.set_title(f'SIDM {sigma:g} cm²/g')
        ax.axhline(0, color='#a5afbc', linewidth=.7)
        _axis(ax, 'Projected radius (px)', 'Mean CDM-relative change (pp)' if ax is axes[0] else None)
    figure.suptitle('Central radial response inside 10 pixels')
    _legend(figure, axes[0], 6)
    return figure


def radial_error(benchmark):
    rows = _by_series(csv_records(benchmark/'radial_errors.csv'))
    fig, axes = plt.subplots(1,3,figsize=(10.5,3.4),layout='constrained')
    for ax, sigma in zip(axes,SIGMAS):
        _profile_curve(ax, rows, MODELS,sigma,'mean_error_pp',('ci_low_error_pp','ci_high_error_pp'))
        ax.set_title(f'SIDM {sigma:g} cm²/g')
        _axis(ax,'Projected radius (px)', 'Mean absolute radial error (pp)' if ax is axes[0] else None)
    fig.suptitle('Radial prediction error before averaging halos')
    _legend(fig, axes[0],5)
    return fig


def individual(rows, example):
    groups = _by_series(rows)
    fig, axes = plt.subplots(2,3,figsize=(10.4,5.2),layout='constrained')
    for j, sigma in enumerate(SIGMAS):
        axes[0,j].set_title(f'SIDM {sigma:g} cm²/g')
        _profile_curve(axes[0,j], groups, ('truth', *MODELS), sigma, 'density')
        axes[0,j].set_yscale('log')
        _profile_curve(axes[1,j], groups, ('truth', *MODELS), sigma, 'response_pp')
        _axis(axes[0,j], ylabel='Density (native units)' if j == 0 else None)
        _axis(axes[1,j], 'Projected radius (px)', 'CDM-relative change (pp)' if j == 0 else None)
    fig.suptitle(f'{example["halo"]} · fold {example["fold"]} · {example["mass_category"]} CDM mass rank · projection 0')
    _legend(fig, axes[0,0], 6)
    return fig


def central_response(benchmark):
    fig, axes = plt.subplots(1,2,figsize=(9.6,3.55),layout='constrained')
    for j, (file, column, categories, title) in enumerate((
        ('central_responses','mean_central_reduction_pp', ['0.1','0.3','1.0'], 'Central density reduction'),
        ('central_contrasts','mean_contrast_pp', ['0.3 minus 0.1','1.0 minus 0.3'], 'Signed adjacent contrasts'),
    )):
        ax = axes[j]
        rows = csv_records(benchmark/f'{file}.csv')
        key = 'sigma' if j == 0 else 'contrast'
        x = np.arange(len(categories))
        for k, name in enumerate(('truth', *MODELS)):
            values = {r[key]:r for r in rows if r['model'] == name}
            dataset = [values[c] for c in categories]
            mean, lo, hi = (np.array([float(r[field]) for r in dataset]) for field in (column,'ci_low_pp','ci_high_pp'))
            ax.errorbar(x+(k-2.5)*.085, mean, yerr=np.array([mean-lo, hi-mean]).clip(0),
                        marker='D' if name == 'truth' else 'o', linestyle='none',
                        color=COLORS[name], capsize=2, markersize=3.6, label=display(name))
        ax.set_xticks(x, categories)
        ax.axhline(0, color='#a5afbc', linewidth=.7)
        ax.set_title(title)
        _axis(ax,'Cross-section (cm²/g)', 'Response (pp)' if j == 0 else 'Difference (pp)')
    _legend(fig,axes[0],6)
    return fig


def central_errors(benchmark):
    records = csv_records(benchmark/'central_halo_errors.csv')
    fig, axes = plt.subplots(1,2,figsize=(8.6,3.4),layout='constrained',sharey=True)
    for j, ax in enumerate(axes):
        grouped = [[float(r[ADJACENT[j]]) for r in records if r['model'] == model] for model in MODELS]
        artists = ax.boxplot(grouped, whis=(5,95), showfliers=False, patch_artist=True,
                             medianprops={'color':'#172532'})
        for patch, model in zip(artists['boxes'], MODELS):
            patch.set_facecolor(COLORS[model])
            patch.set_alpha(.68)
        ax.set_xticks(np.arange(1,6), ('Identity','Simple','RF','U-Net','PADT'), rotation=20, ha='right')
        ax.set_title(('0.3 minus 0.1','1.0 minus 0.3')[j]+' cm²/g')
        _axis(ax,ylabel='Halo absolute contrast error (pp)' if j == 0 else None)
    fig.suptitle('Individual-halo central contrast errors')
    return fig


def paired_plot(rows, labels, title):
    plots = [METRICS[i] for i in (0,2,3,4)]
    ordering = list(labels)
    fig, axes = plt.subplots(1,4,figsize=(11.4,max(2.5,.37*len(ordering)+1.3)),
                             sharey=True,layout='constrained')
    for ax, metric in zip(axes, plots):
        indexed = {(r['model'],r['reference']):r for r in rows if r['metric']==metric and r['sigma']=='overall'}
        for j, pair in enumerate(ordering):
            row = indexed[pair]
            center, lo, hi = (float(row[key]) for key in ('difference','ci_low','ci_high'))
            ax.errorbar(center, j, xerr=[[max(center-lo,0)],[max(hi-center,0)]], marker='o',
                        color=PALETTE[j%len(PALETTE)], markersize=4, capsize=2)
        ax.axvline(0, color='#778497', linewidth=.8)
        ax.set_title(LABELS[METRICS.index(metric)],fontsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(5))
    axes[0].set_yticks(range(len(ordering)), [labels[pair] for pair in ordering])
    axes[0].invert_yaxis()
    fig.suptitle(title)
    return fig


def sweep(ablation, group):
    rows = [r for r in csv_records(ablation/'comparison_tables.csv') if r['group'] == group]
    extras = {r['model']:r for r in csv_records(ablation/'physical_metrics.csv')}
    index = 2 if group == 'tv' else 0
    x = [ast.literal_eval(r['nominal'])[index] for r in rows]
    charts = ((METRICS[3],LABELS[3]),(METRICS[2],LABELS[2]),
              ('tv_response_error_pp','TV response error (pp)') if group == 'tv' else (METRICS[0],LABELS[0]))
    fig, axes = plt.subplots(1,3,figsize=(9.7,3.25),layout='constrained')
    for ax,(key,label) in zip(axes,charts):
        y = [float(r[key] if key in r else extras[r['model']][key]) for r in rows]
        ax.plot(x,y,'o-',color='#008172',linewidth=1.4,markersize=4)
        if group == 'balance':
            ax.invert_xaxis()
        _axis(ax,'Nominal TV weight' if group == 'tv' else 'Nominal log reconstruction weight', label)
    fig.suptitle(DESIGN[group]['title'])
    return fig


def tradeoff(ablation):
    rows = csv_records(ablation/'comparison_tables.csv')
    fig, ax = plt.subplots(figsize=(6.4,4.3),layout='constrained')
    for group, marker,color in zip(('tv','balance','multi'),('o','s','^'),PALETTE):
        series = [r for r in rows if r['group'] == group]
        xs = [float(r[METRICS[0]]) for r in series]
        ys = [float(r[METRICS[3]]) for r in series]
        ax.plot(xs,ys,marker=marker,color=color,linewidth=1,label=DESIGN[group]['title'])
    for name in ('matched-unet','padt-radial'):
        r = next(r for r in rows if r['model']==name)
        ax.scatter(float(r[METRICS[0]]), float(r[METRICS[3]]),color=COLORS[name],s=36,label=display(name),zorder=5)
    _axis(ax,LABELS[0],LABELS[3])
    ax.legend(frameon=False,fontsize=8)
    ax.set_title('Reconstruction and radial fidelity across objective families')
    return fig


def _ablation_figures(sets, ablation):
    paired = csv_records(ablation/'paired_comparisons.csv')
    profiles = _by_series(csv_records(ablation/'radial_profiles.csv'))
    fig, axs = plt.subplots(1,3,figsize=(10.2,3.4),layout='constrained')
    for ax,sigma in zip(axs,SIGMAS):
        _profile_curve(ax,profiles,('truth','p4','radial-expert'),sigma,'mean_response_pp',('ci_low_pp','ci_high_pp'))
        ax.set_title(f'SIDM {sigma:g} cm²/g')
        _axis(ax,'Projected radius (px)','Mean CDM-relative change (pp)' if ax is axs[0] else None)
    axs[0].legend(frameon=False,fontsize=8)
    fig.suptitle('Empirical prior and image-specific radial expert')
    sets.save(fig,'supplementary/ablation/radial_expert','Empirical radial prior and learned radial response.',
              'padt_ablation/radial_profiles.csv')
    configs = (
        ('architecture','detail',{('padt-fixed','matched-unet'):'Fixed vs U-Net',
                                  ('padt-adaptive','padt-fixed'):'Adaptive vs Fixed'},
         'Hard annular fusion and adaptive detail'),
        ('radial','radial_supervision',{('padt-radial','padt-adaptive'):'With vs without radial loss'},
         'Effect of radial supervision at fixed architecture'),
        ('additional','additional_losses',{('padt-tv-low-hf','padt-tv-low'):'Add HF',
                   ('padt-tv-low-mass','padt-tv-low'):'Add mass', ('padt-physics','padt-tv-strong'):'Add HF and mass',
                   ('padt-physics-first','padt-physics'):'Physics-first weighting'},'Additional physical objectives'),
        ('multi','multi_objective',{('padt-multi-balanced','padt-multi-reconstruction'):'Balanced vs reconstruction',
                      ('padt-multi-physical','padt-multi-reconstruction'):'Physical vs reconstruction'},
         'Multi-objective reconstruction and physical fidelity'),
    )
    for group,key,labels,title in configs:
        subset = [r for r in paired if r['comparisons'] == group]
        sets.save(paired_plot(subset, labels, title),f'supplementary/ablation/{key}',
                  f'{title}. Differences are candidate minus reference with paired 95% intervals.',
                  'padt_ablation/paired_comparisons.csv')
    for group in ('tv','balance'):
        sets.save(sweep(ablation,group),f'supplementary/ablation/{group}',DESIGN[group]['title']+'.',
                  'padt_ablation/comparison_tables.csv and physical_metrics.csv')
    sets.save(tradeoff(ablation),'supplementary/ablation/tradeoff',
              'Log reconstruction and radial-fidelity trade-offs across selected objective families.',
              'padt_ablation/comparison_tables.csv')


def render_figures(results):
    benchmark, ablation = results/'benchmark', results/'padt_ablation'
    main, supplementary = verify_output(benchmark), verify_output(ablation)
    if main['identity']['final_cv'] != supplementary['identity']['final_cv']:
        raise ValueError('The benchmark and PADT investigations have different source experiments')
    identity = dict(operation='figures', benchmark_sha256=digest(benchmark/'completion.json'),
                    ablation_sha256=digest(ablation/'completion.json'), implementation=implementation(__file__))
    with publication(results/'figures',identity) as out:
        if out is None:
            return
        with plt.rc_context(STYLE):
            figures = FigureSet(out)
            config = read_json(benchmark/'provenance.json')
            examples = csv_records(benchmark/'representatives.csv')
            if len(examples) != 15 or {(row['fold'],row['mass_category']) for row in examples} != {
                (str(i), label) for i in range(5) for label in ('low','median','high')}:
                raise ValueError('Expected all 15 deterministic fold/mass representatives')
            with np.load(benchmark/'representative_maps.npz',allow_pickle=False) as saved:
                images = {name:saved[name] for name in FIELDS}
            medians = sorted((i for i,example in enumerate(examples) if example['mass_category']=='median'),
                             key=lambda i:(float(examples[i]['cdm_mass_proxy']),examples[i]['halo']))
            paper_case = medians[len(medians)//2]
            figures.save(spatial(images, paper_case, 2, examples[paper_case], config['gaussian']),
                         'main/spatial_reconstruction',
                         'Median of the five fold-median CDM mass proxies, projection zero at 1.0 cm²/g. Shared within-row scales.',
                         'benchmark/representative_maps.npz and representatives.csv')
            figures.save(population(benchmark),'main/radial_profiles',
                         'Equal-halo absolute and relative radial profiles across the 50 px disk.',
                         'benchmark/absolute_profiles.csv and radial_profiles.csv')
            figures.save(central_response(benchmark),'main/central_responses',
                         'Mean central reductions and adjacent contrasts with paired halo bootstrap intervals.',
                         'benchmark/central_responses.csv and central_contrasts.csv')
            figures.save(central_zoom(benchmark),'supplementary/central_radial_zoom',
                         'Central 10 px of the equal-halo relative radial profiles.',
                         'benchmark/radial_profiles.csv')
            figures.save(radial_error(benchmark),'supplementary/radial_error',
                         'Equal-halo absolute prediction error at each radius.',
                         'benchmark/radial_errors.csv')
            figures.save(central_errors(benchmark),'supplementary/central_halo_errors',
                         'Individual-halo central contrast errors. Boxes show quartiles and whiskers span the 5th–95th percentiles.',
                         'benchmark/central_halo_errors.csv')
            individual_rows = defaultdict(list)
            for row in csv_records(benchmark/'individual_profiles.csv'):
                individual_rows[row['case']].append(row)
            for i,example in enumerate(examples):
                case = example['case']
                for channel,sigma in enumerate(SIGMAS):
                    label = str(sigma).replace('.','p')
                    figures.save(spatial(images,i,channel,example,config['gaussian']),
                                 f'supplementary/gallery/{case}_sidm{label}',
                                 f'Fold {example["fold"]}, {example["mass_category"]} CDM mass rank, projection 0, SIDM {sigma:g} cm²/g.',
                                 'benchmark/representative_maps.npz and representatives.csv')
                figures.save(individual(individual_rows[case],example),f'supplementary/profiles/{case}',
                             f'Absolute and CDM-relative profiles for {example["halo"]}, projection 0.',
                             'benchmark/individual_profiles.csv')
            _ablation_figures(figures,ablation)
            write_json(out/'figures.json',figures.records)
