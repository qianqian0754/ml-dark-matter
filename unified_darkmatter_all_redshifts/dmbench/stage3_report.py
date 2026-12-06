"""Development-only Stage 3 scoring, compatible baseline reuse, and comparisons."""
from collections import defaultdict
import fcntl
from html import escape
from pathlib import Path
import tempfile

import numpy as np
from scipy.ndimage import gaussian_filter

from .architecture_features import annular_map, target_components
from .architectures import BANDS, component_names
from .benchmark import METRICS, completion, folder_for
from .data import partitions
from .diagnostics import ENCLOSED, SCALES, Diagnostics
from .forensics import corr, label_mass, log_correction, select_examples
from .geometry import Geometry
from .io import SIGMAS, read_json, write_csv, write_json
from .metrics import bootstrap, grouped_values
from .neural import project_positive
from .pipeline import fingerprint
from .research_report import table

MODELS = ('identity', 'gaussian', 'random_forest', 'cnn', 'reference', 'radial',
          'conditioning', 'e1', 'e2', 'e3', 'e4')
PAIRED = (*METRICS, 'raw_mae', 'correction_variance_ratio', 'log_angular_mae', 'coarse_log_mae',
          'corr_s8', 'enclosed_error_r5_pct')


def baseline_jobs(path, stage):
    """Accept completed, exact-fold baseline artifacts without touching the original run."""
    if path is None or not (path/'benchmark_plan.json').is_file():
        return None, {}
    base = read_json(path/'benchmark_plan.json')
    expected = {j['name']: j for j in stage['baseline_candidates']}
    original_config = stage['baseline_config']
    if (base['protocol_id'] != fingerprint({k: v for k, v in base.items() if k != 'protocol_id'})
            or any(base[k] != stage[k] for k in ('cohort', 'cohort_hash', 'seed', 'epochs'))
            or base['partition'] != 'out_of_fold_development'):
        raise ValueError('Baseline protocol uses a different cohort, seed, or training budget')
    complete = defaultdict(dict)
    for job in base['jobs']:
        name = job['name']
        if name in ('classical', 'random_forest'):
            family, weight, cfg = name, 0., original_config
        elif name in expected:
            candidate = expected[name]
            family, weight = candidate['family'], candidate.get('radial_weight', 0.)
            cfg = dict(original_config, **candidate.get('overrides', {}))
        else:
            continue
        # CPU baselines are deterministic on CPU. Neural precision and optimizer settings must match.
        ignore = {'device', 'precision', 'gpu_cache', 'pin_memory'} if name in ('classical', 'random_forest') else set()
        got = {k: v for k, v in job['config'].items() if k not in ignore}
        if got != {k: v for k, v in cfg.items() if k not in ignore} or job['family'] != family or job['radial_weight'] != weight:
            raise ValueError(f'Incompatible baseline model settings for {name}')
        result = completion(path, base, job)
        if result is not None:
            complete[name][job['fold']] = (job, result)
    return base['protocol_id'], {name: folds for name, folds in complete.items() if set(folds) == set(range(5))}


def load_outputs(root, job, result, rows, names):
    if result['validation_rows'] != rows.tolist():
        raise ValueError(f'{job["name"]} was not evaluated on the expected development rows')
    folder = folder_for(root, job)
    with np.load(folder/'predictions.npz', allow_pickle=False) as source:
        if not np.array_equal(source['row'], rows):
            raise ValueError(f'{job["name"]} prediction order does not match the validation split')
        missing = set(names)-set(source.files)
        if missing:
            raise ValueError(f'Prediction archive is missing {sorted(missing)}')
        return {key: source[key] for key in names}


def smoothing(q, scale):
    return gaussian_filter(q, (0, 0, scale, scale), mode='reflect') if scale else q


def score_forecasts(x, y, pred, meta, geo, model, fold, heads=None):
    diagnostic = Diagnostics(geo)
    qt, qp = log_correction(x[:, None], y), log_correction(x[:, None], pred)
    at, ap = annular_map(qt, geo), annular_map(qp, geo)
    radial_error = (ap-at)[..., geo.disk]
    angular_error = (qp-qt)[..., geo.disk]-radial_error
    target_bands, pred_bands = target_components(qt, geo), target_components(qp, geo)
    head_truth = target_components(qt, geo, 'radial' in heads) if heads else ()
    r_true, r_pred = (y-x[:, None])/x[:, None], (pred-x[:, None])/x[:, None]
    scales = [(smoothing(r_true, s), smoothing(r_pred, s)) for s in SCALES]
    for i in range(len(x)):
        base = dict(model=model, fold=fold, halo=str(meta['halo'][i]), row=int(meta['row'][i]),
                    redshift=float(meta['redshift'][i]), mass_group=int(meta['mass_group'][i]),
                    projection=int(meta['projection'][i]), log10_cdm_mass=float(meta['mass'][i]))
        for c, sigma in enumerate(SIGMAS):
            merged = diagnostic.measure(x[i], y[i, c], pred[i, c], full=False)
            entry = dict(**base, sigma=sigma, **{k: merged[k] for k in (*METRICS, 'raw_mae')})
            entry.update(log_angular_mae=float(np.abs(angular_error[i, c]).mean()),
                         log_radial_mae=float(np.abs(radial_error[i, c]).mean()))
            for name, a, b in zip(BANDS, target_bands, pred_bands):
                entry[f'{name}_log_mae'] = float(np.abs(b[i, c]-a[i, c]).mean())
            for (name, field), target in zip((heads or {}).items(), head_truth):
                e = (field[i, c]-target[i, c])
                entry[f'head_{name}_log_mae'] = float(np.abs(e[geo.disk] if name == 'radial' else e).mean())
            for radius, mask in zip(ENCLOSED, diagnostic.enclosed):
                entry[f'enclosed_error_r{radius}_pct'] = float(100*abs(pred[i, c, mask].sum()/y[i, c, mask].sum()-1)) if mask.any() else None
            for scale, (aa, bb) in zip(SCALES, scales):
                a, b = aa[i, c], bb[i, c]
                v1, v2 = float(np.var(a)), float(np.var(b))
                entry[f'corr_s{scale}'] = corr(a, b)
                entry[f'angular_corr_s{scale}'] = corr(diagnostic.angular(a), diagnostic.angular(b))
                entry[f'variance_ratio_s{scale}'] = v2/v1 if v1 > 1e-24 else None
                if scale == 0:
                    entry.update(correction_variance_ratio=entry['variance_ratio_s0'],
                                 true_correction_std=float(np.sqrt(v1)), predicted_correction_std=float(np.sqrt(v2)))
            yield entry


def metric_names(records):
    index = {'model', 'fold', 'row', 'halo', 'redshift', 'sigma', 'mass_group', 'projection', 'log10_cdm_mass'}
    return tuple(dict.fromkeys(k for r in records for k in r if k not in index))


def summarize(records):
    fields = metric_names(records)
    groups = defaultdict(list)
    for r in records:
        groups[(r['model'], 'overall', 'all')].append(r)
        for key in ('fold', 'redshift', 'sigma', 'mass_group'):
            if key in r:
                groups[(r['model'], key, r[key])].append(r)
    result = []
    for (model, stratum, group), rows in sorted(groups.items()):
        for key in fields:
            data = [r for r in rows if r.get(key) is not None]
            if data:
                v = grouped_values(data, key)
                result.append(dict(model=model, stratum=stratum, group=group, metric=key,
                                   mean=float(np.mean(list(v.values()))), halos=len(v), maps=len(data)))
    return result


def paired_tables(records, pairs):
    grouped = defaultdict(list)
    for r in records:
        grouped[r['model'], 'all'].append(r)
        grouped[r['model'], r['sigma']].append(r)
    table_rows = []
    for name, reference in dict.fromkeys(pairs):
        for sigma in ('all', *SIGMAS):
            left, right = grouped[name, sigma], grouped[reference, sigma]
            for metric in PAIRED:
                a = grouped_values([r for r in left if r.get(metric) is not None], metric)
                b = grouped_values([r for r in right if r.get(metric) is not None], metric)
                ids = sorted(a.keys() & b.keys())
                if ids:
                    mean, low, high = bootstrap([a[h]-b[h] for h in ids])
                    table_rows.append(dict(model=name, reference=reference, cross_section=sigma, metric=metric,
                                           difference=mean, lower_95=low, upper_95=high,
                                           paired_halos=len(ids), reference_mean=float(np.mean([b[h] for h in ids])),
                                           model_mean=float(np.mean([a[h] for h in ids]))))
    return table_rows


def overall_table(summary):
    overall = defaultdict(dict)
    for row in summary:
        if row['stratum'] == 'overall':
            overall[row['model']][row['metric']] = row['mean']
    return overall


def decide(summary, paired, overall, base_leader):
    if 'reference' not in overall:
        return dict(status='awaiting_reference', criteria='Requires a compatible five-fold reference U-Net')
    fold_mae = {(r['model'], r['group']): r['mean'] for r in summary
                if r['stratum'] == 'fold' and r['metric'] == 'log10_mae'}
    intervals = {(r['model'], r['reference']): r for r in paired if r['cross_section'] == 'all' and r['metric'] == 'log10_mae'}
    reference = overall['reference']
    assessment = []
    for model in ('e1', 'e2', 'e3', 'e4'):
        new = overall[model]
        gains = 1-new['log10_mae']/reference['log10_mae']
        folds_better = sum(fold_mae[model, f]<fold_mae['reference', f] for f in range(5))
        log_interval = intervals[model, 'reference']
        physical = all(new[k] <= 1.05*reference[k] for k in ('core_relative_mae_pp', 'radial_change_mae_pp'))
        improved = all(new.get(k, -np.inf)>reference.get(k, np.inf) for k in ('delta_correlation', 'delta_l1_skill'))
        qualified = gains >= .03 and folds_better >= 4 and log_interval['upper_95'] < 0 and physical and improved
        assessment.append(dict(model=model, relative_log_mae_gain_pct=100*gains, folds_better=folds_better,
                               improves_both_correction_metrics=improved, physical_guardrail=physical,
                               meets_review_targets=qualified, beats_best_available_baseline=bool(
                                   base_leader and new['log10_mae'] < overall[base_leader]['log10_mae'])))
    qualified = [r for r in assessment if r['meets_review_targets']]
    best = max(qualified, key=lambda r: r['relative_log_mae_gain_pct'])['model'] if qualified else None
    return dict(status='candidate_identified' if best else 'no_architecture_met_review_targets',
                recommended=best, best_available_learned_baseline=base_leader, assessments=assessment,
                review_targets='At least 3% better log MAE, improvement in at least 4/5 folds, negative upper paired log-MAE '
                               'bound, higher delta correlation and L1 skill, with radial/core MAE at most 5% above reference. '
                               'Development review only.')


def aggregate(cache, out, benchmark=None, destination=None):
    from .stage3 import context

    out = Path(out)
    baseline = Path(benchmark) if benchmark is not None else None
    final = Path(destination) if destination is not None else out/'results'
    state, maps, meta = context(cache, out)
    if state['smoke']:
        raise ValueError('Smoke results cannot enter a five-fold comparison')
    completions = [completion(out, state, j) for j in state['jobs']]
    if not all(completions):
        raise ValueError('Complete the 20 standard inference tasks before comparing architectures')
    baseline_protocol, base = baseline_jobs(baseline, state)
    provenance = dict(protocol_id=state['protocol_id'], scope='five-fold out-of-fold development',
                      heldout_scored=False, baseline_protocol=baseline_protocol, baseline_groups=sorted(base),
                      mass_terciles='One CDM halo mass per snapshot halo across the original development cohort.',
                      intervals='Halo bootstrap, conditional on the existing fold models.',
                      standard_inference=True, code_hashes=state['code_hashes'])
    final.parent.mkdir(parents=True, exist_ok=True)
    with (out/'aggregate.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if final.exists():
            if read_json(final/'provenance.json') != provenance:
                raise ValueError('Use a new report directory for a different set of compatible baselines')
            return final
        with tempfile.TemporaryDirectory(dir=final.parent, prefix='.stage3-report-') as temp:
            dest = Path(temp)/'results'
            build_results(dest, state, maps, meta, out, completions, baseline, base, provenance)
            dest.rename(final)
    return final


def fold_models(out, jobs, baseline, base, fold, rows):
    for job, done in jobs[fold]:
        label = job['name']
        heads = component_names(job['family'])
        preds = load_outputs(out, job, done, rows, (label, *(f'head_{k}' for k in heads)))
        yield label, preds[label], {k: preds[f'head_{k}'] for k in heads}, done['costs']
    for name, items in base.items():
        job, result = items[fold]
        costs = {k: v for k, v in result['costs'].items() if '_tta_' not in k}
        for label, values in load_outputs(baseline, job, result, rows, costs).items():
            yield label, values, {}, costs[label]


def build_results(dest, state, maps, meta, out, completions, baseline, base, provenance):
    geo = Geometry(maps.shape[-2:], state['baseline_config']['radial_bin_width'])
    development = np.flatnonzero(meta['fold'] >= 0)
    masses = np.zeros(len(maps), dtype=int)
    masses[development] = label_mass({k: meta[k][development] for k in ('halo', 'mass')})
    jobs = defaultdict(list)
    for job, done in zip(state['jobs'], completions):
        jobs[job['fold']].append((job, done))
    records, costs = [], []
    for fold in range(5):
        _, va = partitions(meta, fold)
        x, y = maps[va, 0], maps[va, 1:]
        md = dict({k: v[va] for k, v in meta.items()}, mass_group=masses[va])
        for label, pred, heads, runtime in fold_models(out, jobs, baseline, base, fold, md['row']):
            records.extend(score_forecasts(x, y, pred, md, geo, label, fold, heads))
            costs.append(dict(model=label, fold=fold, **{k: v for k, v in runtime.items() if k != 'transform'}))
            if label == 'e4':
                without_radial = x[:, None]*np.power(10., heads['coarse']+heads['mid']+heads['fine'])
                p, _ = project_positive(x, without_radial, state['baseline_config']['positive_ratio_floor'])
                records.extend(score_forecasts(x, y, p, md, geo, 'e4_no_radial', fold))
    summary = summarize(records)
    overall = overall_table(summary)
    learned = [name for name in ('random_forest', 'cnn', 'reference', 'radial', 'conditioning') if name in overall]
    leader = min(learned, key=lambda name: overall[name]['log10_mae']) if learned else None
    pairs = [(m, b) for m in ('e1', 'e2', 'e3', 'e4') for b in ('identity', 'gaussian', 'reference', leader) if b in overall]
    pairs.extend((m, 'e1') for m in ('e2', 'e3', 'e4'))
    pairs.append(('e4_no_radial', 'e4'))
    paired = paired_tables(records, pairs)
    comparison = []
    for model in ('e1', 'e2', 'e3', 'e4'):
        for label, source in (('identity', 'identity'), ('gaussian', 'gaussian'), ('reference', 'reference'),
                              ('best_available_learned', leader)):
            if source in overall:
                old, new = overall[source], overall[model]
                comparison.append(dict(model=model, comparison=label, baseline=source,
                    log_mae_reduction_percent=100*(1-new['log10_mae']/old['log10_mae']),
                    mape_reduction_percent=100*(1-new['pixel_mape_pct']/old['pixel_mape_pct']),
                    radial_error_change_pp=new['radial_change_mae_pp']-old['radial_change_mae_pp'],
                    delta_corr_change=difference(new, old, 'delta_correlation'),
                    delta_skill_change=difference(new, old, 'delta_l1_skill')))
    write_csv(dest/'summary.csv', summary)
    write_csv(dest/'per_halo.csv', halo_table(records))
    write_csv(dest/'paired.csv', paired)
    write_csv(dest/'costs.csv', costs)
    history = []
    for job in state['jobs']:
        for row in read_json(folder_for(out, job)/'training/history.json'):
            history.append(dict(model=job['name'], fold=job['fold'],
                                **{k: v for k, v in row.items() if not isinstance(v, dict)},
                                **{f'validation_{k}': v for k, v in row.get('validation_correction', {}).items()},
                                **{f'normalized_mae_{k}': v for k, v in row.get('normalized_component_mae', {}).items()}))
    write_csv(dest/'training_curves.csv', history)
    write_csv(dest/'fold_variability.csv', variability(summary))
    if comparison:
        write_csv(dest/'relative_improvements.csv', comparison)
    write_json(dest/'provenance.json', provenance)
    decision = decide(summary, paired, overall, leader)
    write_json(dest/'decision.json', decision)
    reference = 'reference' if 'reference' in overall else 'e1'
    cases = select_examples([r for r in records if r['model'] == reference])
    write_csv(dest/'examples.csv', cases)
    plot_examples(dest, cases, maps, meta, jobs, out, baseline, base, geo)
    build_page(dest, overall, comparison, decision, cases)


def difference(new, old, key):
    return new[key]-old[key] if key in new and key in old else None


def halo_table(records):
    groups = defaultdict(list)
    for r in records:
        groups[r['model'], r['fold'], r['halo'], r['sigma']].append(r)
    fields = metric_names(records)
    table_rows = []
    for (model, fold, halo, sigma), data in sorted(groups.items()):
        metrics = {}
        for key in fields:
            values = [r[key] for r in data if r.get(key) is not None]
            if values:
                metrics[key] = float(np.mean(values))
        table_rows.append(dict(model=model, fold=fold, halo=halo, sigma=sigma, redshift=data[0]['redshift'],
                               mass_group=data[0]['mass_group'], **metrics))
    return table_rows


def variability(summary):
    groups = defaultdict(list)
    for r in summary:
        if r['stratum'] == 'fold':
            groups[r['model'], r['metric']].append(r['mean'])
    return [dict(model=name, metric=metric, fold_count=len(vals), fold_sd=float(np.std(vals, ddof=1)) if len(vals)>1 else None,
                 fold_min=min(vals), fold_max=max(vals)) for (name, metric), vals in sorted(groups.items())]


def plot_examples(dest, cases, maps, meta, jobs, out, baseline, base, geo):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    examples = dest/'examples'
    examples.mkdir()
    for fold in sorted({r['fold'] for r in cases}):
        _, va = partitions(meta, fold)
        idx = {row: i for i, row in enumerate(meta['row'][va])}
        selected = [r for r in cases if r['fold'] == fold]
        captures = defaultdict(dict)
        for label, pred, heads, _ in fold_models(out, jobs, baseline, base, fold, meta['row'][va]):
            if label not in ('reference', 'gaussian', 'e1', 'e2', 'e3', 'e4'):
                continue
            for r in selected:
                i, c = idx[r['row']], SIGMAS.index(r['sigma'])
                captures[r['row'], c][label] = (pred[i, c].copy(), {k: a[i, c].copy() for k, a in heads.items()})
        for r in selected:
            i, c = idx[r['row']], SIGMAS.index(r['sigma'])
            x, y = maps[va[i], 0], maps[va[i], c+1]
            predictions = captures[r['row'], c]
            stem = f'{r["row"]}_{r["sigma"]:g}_{r["selection"]}'
            title = f'z={r["redshift"]:g} · SIDM {r["sigma"]:g} · {r["selection"]} reconstruction error'
            plot_maps(plt, examples/f'{stem}.png', title, x, y, predictions)
            plot_heads(plt, examples/f'{stem}_components.png', title, x, y, predictions, geo)


def plot_maps(plt, path, title, x, y, predictions):
    maps = ['CDM', 'Matched SIDM', *predictions]
    images = [x, y, *(p for p, _ in predictions.values())]
    fig, axes = plt.subplots(3, len(images), figsize=(2*len(images), 6.6), layout='constrained', squeeze=False)
    fields = [np.log10(images), log_correction(x, np.asarray(images)), log_correction(y, np.asarray(images))]
    for row, (field, label) in enumerate(zip(fields, ('Log10 projected mass', 'Correction (dex)', 'Prediction error (dex)'))):
        low, high = np.quantile(field, [.01, .99])
        if row:
            high = max(abs(low), abs(high), 1e-12)
            low = -high
        for col, ax in enumerate(axes[row]):
            img = ax.imshow(field[col], vmin=low, vmax=high, cmap='magma' if row == 0 else 'RdBu_r')
            ax.set(xticks=[], yticks=[])
            if not row:
                ax.set_title(maps[col].upper() if maps[col].startswith('e') else maps[col])
        fig.colorbar(img, ax=axes[row], label=label, shrink=.75, pad=.01)
    fig.suptitle(title)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def plot_heads(plt, path, title, x, y, predictions, geo):
    q = log_correction(x, y)
    targets3 = dict(zip(BANDS, target_components(q, geo)))
    names = ('radial', *BANDS)
    targets4 = dict(zip(names, target_components(q, geo, True)))
    panels = (('E3 target', targets3), ('E3 head', predictions['e3'][1]),
              ('E4 target', targets4), ('E4 head', predictions['e4'][1]))
    fig, axes = plt.subplots(4, 4, figsize=(9, 8), layout='constrained')
    for col, name in enumerate(names):
        values = [p[name] for _, p in panels if name in p]
        lim = max(float(np.quantile(np.abs(values), .99)), 1e-12)
        used = []
        for row, (label, fields) in enumerate(panels):
            ax = axes[row, col]
            if name in fields:
                img = ax.imshow(fields[name], cmap='RdBu_r', vmin=-lim, vmax=lim)
                used.append(ax)
            else:
                ax.set_axis_off()
            ax.set(xticks=[], yticks=[])
            if col == 1:
                ax.set_ylabel(label)
            if row == 0:
                ax.set_title(name.capitalize() + ' (dex)')
        fig.colorbar(img, ax=used, shrink=.65)
    fig.suptitle(title)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def build_page(dest, overall, comparisons, decision, cases):
    header = ('model', 'log10_mae', 'pixel_mape_pct', 'raw_mae', 'radial_change_mae_pp', 'core_relative_mae_pp',
              'delta_correlation', 'angular_correlation', 'delta_l1_skill', 'correction_variance_ratio')
    primary = table([dict(model=m, **overall[m]) for m in MODELS if m in overall], header)
    comprehensive = table([dict(model=m, **v) for m, v in sorted(overall.items())], header)
    relative = table(comparisons, ('model', 'comparison', 'baseline', 'log_mae_reduction_percent',
                                   'radial_error_change_pp', 'delta_corr_change', 'delta_skill_change'))
    links = ' · '.join(f'<a href="{p.name}">{p.name}</a>' for p in sorted(dest.iterdir()) if p.is_file())
    gallery = []
    for r in cases:
        stem = f'{r["row"]}_{r["sigma"]:g}_{r["selection"]}'
        gallery.append(f'<figure><img src="examples/{stem}.png" loading="lazy" alt="Matched map comparison">'
                       f'<figcaption><a href="examples/{stem}_components.png">View the coarse, mid, fine and radial components</a></figcaption></figure>')
    missing = ', '.join(m for m in MODELS[:7] if m not in overall)
    caveat = f'<p>Awaiting compatible five-fold baseline outputs for {escape(missing)}.</p>' if missing else ''
    verdict = decision['status'].replace('_', ' ')
    if decision.get('recommended'):
        verdict = f"{decision['recommended'].upper()} meets the development review targets."
    (dest/'research_summary.html').write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>Stage 3 CDM to SIDM experiments</title>
<style>body{{font:16px/1.5 system-ui;max-width:1250px;margin:2em auto;padding:0 2em;color:#193039}}
table{{border-collapse:collapse}}th,td{{padding:.5em;text-align:left;border-bottom:1px solid #ccd9df}}
.scroll{{overflow:auto}}img{{max-width:100%;height:auto}}a{{color:#18646c}}</style>
<h1>Stage 3 architecture experiments</h1><p>Five-fold development predictions with standard inference.</p>{caveat}
<h2>Primary comparison</h2>{primary}<h2>Relative changes</h2>{relative}
<h2>Development decision</h2><p>{escape(verdict)}</p>
<p>{escape(decision.get('review_targets', decision.get('criteria', '')))}</p>
<h2>Comprehensive results</h2>{comprehensive}<p>{links}</p>
<h2>Representative cases</h2>{''.join(gallery)}</html>""", encoding='utf-8')
