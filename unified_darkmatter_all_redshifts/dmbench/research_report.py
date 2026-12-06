"""Build a portable HTML index and evidence summary from lightweight result tables."""
import csv
from html import escape
from pathlib import Path

from .io import read_json, write_csv


def rows(path):
    if not path.is_file():
        return []
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def screening_table(source, destination):
    source, destination = Path(source), Path(destination)
    screen = read_json(source/'screen_plan.json')
    collected = []
    for name in ('reference', 'radial', 'core', 'conditioning'):
        for epoch in (25, 80):
            file = source/'runs'/name/f'epoch_{epoch:04d}'/'validation.json'
            if file.is_file():
                report = read_json(file)
                if (report['protocol_id'] != screen['protocol_id'] or report['partition'] != 'validation'
                        or report['experiment'] != name or report['epoch_budget'] != epoch
                        or report['trained_epochs'] != epoch):
                    raise ValueError(f'Inconsistent screening report {file}')
                collected.append(dict(model=name, fold=screen['validation_fold'], budget=epoch,
                                      best_epoch=report['best_epoch'], precision=report['precision'],
                                      screening_protocol=screen['protocol_id'], **report['overall']))
    write_csv(destination/'stage_01_baselines'/'screening_fold0.csv', collected)


def metric(row, key='mean'):
    return float(row[key]) if row and row.get(key) not in ('', None) else None


def table(items, fields):
    if not items:
        return ''
    head = ''.join(f'<th scope="col">{escape(k.replace("_", " "))}</th>' for k in fields)
    body = []
    for row in items:
        cells = []
        for field in fields:
            value = row.get(field, '')
            if isinstance(value, float):
                value = f'{value:.6g}'
            cells.append(f'<td>{escape(str(value).replace("_", " ")) if value is not None else ""}</td>')
        body.append('<tr>'+''.join(cells)+'</tr>')
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def wide(path):
    metrics = {}
    for r in rows(path):
        if r['stratum'] == 'overall':
            metrics.setdefault(r['model'], dict(model=r['model']))[r['metric']] = metric(r)
    return sorted(metrics.values(), key=lambda r: (r.get('log10_mae') is None, r.get('log10_mae'), r['model']))


def scenario(root):
    file = root/'benchmark_provenance.json'
    if not file.is_file():
        return 'Fold-0 screening and verified local development results'
    if not read_json(file)['classical_only']:
        return 'Five-fold out-of-fold development benchmark'
    if (root/'stage_02_diagnostics/provenance.json').is_file():
        return 'Five-fold classical baselines and fold-0 neural replay'
    return 'Five-fold classical baseline subset'


def select(table_rows, **criteria):
    return next((r for r in table_rows if all(r.get(k, '') == str(v) for k, v in criteria.items())), None)


def findings(root):
    diag = root/'stage_02_diagnostics'
    oracle = root/'stage_03_oracles'
    comps = rows(diag/'components.csv')
    scales = rows(diag/'scales.csv')
    aligned = rows(diag/'registration.csv')
    local = rows(diag/'localization.csv')
    measure = rows(oracle/'summary.csv')
    statements = []
    angular = select(comps, component='angular', sigma='', redshift='', mass_group='')
    radial = select(comps, component='annular', sigma='', redshift='', mass_group='')
    if angular and radial and metric(angular, 'variance_share') is not None:
        statements.append(f"On the diagnosed validation cohort, angular structure accounts for {100*metric(angular, 'variance_share'):.1f}% "
                          f"of the log-correction variance inside the disk. Radial and angular errors are "
                          f"{metric(radial, 'mae_dex'):.4f} and {metric(angular, 'mae_dex'):.4f} dex.")
    zero, coarse = (select(scales, scale=s, sigma='', redshift='', mass_group='') for s in (0, 8))
    if metric(zero, 'variance_ratio') is not None and metric(coarse, 'variance_ratio') is not None:
        statements.append(f"The predicted-to-true relative-correction variance ratio is {metric(zero, 'variance_ratio'):.2f} "
                          f"at full resolution and {metric(coarse, 'variance_ratio'):.2f} after 8-pixel smoothing.")
    declared = [r for r in local if r['feature'] == 'radius' and not r.get('sigma') and not r.get('redshift')]
    if declared:
        strong = max(declared, key=lambda r: metric(r, 'log_mae_contribution_dex'))
        statements.append(f"The {strong['bin'].replace('_', ' ')} zone contributes the most overall log error "
                          f"({100*metric(strong, 'log_error_share'):.1f}% of per-map error). "
                          f"It covers {100*metric(strong, 'area_fraction'):.1f}% of pixels.")
    translation = select(aligned, input='prediction', transform='translation', sigma='', redshift='', mass_group='')
    control = select(aligned, input='mass_matched_wrong_cdm', transform='translation', sigma='', redshift='', mass_group='')
    if translation and control:
        statements.append(f"Held-block translation changes prediction error by "
                          f"{metric(translation, 'improvement_dex'):+.4f} dex in the direction of improvement. "
                          f"The mismatched-halo control gain is {metric(control, 'improvement_dex'):+.4f} dex. "
                          'The alignment measures apparent offsets in projected images.')
    original = select(measure, model='original', sigma='', redshift='', mass_group='')
    radial_oracle = select(measure, model='linear_radial_1', sigma='', redshift='', mass_group='')
    angular_oracle = select(measure, model='perfect_nonradial_log', sigma='', redshift='', mass_group='')
    if original and radial_oracle and angular_oracle:
        before = metric(original, 'log10_mae')
        statements.append(f"Matching the true annular mass changes log10 MAE by "
                          f"{metric(radial_oracle, 'log10_mae')-before:+.4f} dex. Replacing the angular log residual "
                          f"changes it by {metric(angular_oracle, 'log10_mae')-before:+.4f} dex. These are target-informed sensitivities.")
    metadata = diag/'metadata_audit.json'
    if metadata.is_file():
        statements.append('CDM log halo mass and redshift are available. Numeric catalog IDs provide no verified lineage. '
                          'The source does not verify a physical pixel scale or center.')
    views = rows(diag/'multi_view_probe.csv')
    single = [metric(r, 'core_change_mae_pp') for r in views if r['model'] == 'one_projection' and not r.get('fold')]
    multi = [metric(r, 'core_change_mae_pp') for r in views if r['model'] == 'three_projections' and not r.get('fold')]
    if single and multi:
        improvement = sum(a-b for a, b in zip(single, multi))/len(single)
        statements.append(f'The five-fold CDM-only three-view probe changes core correction MAE by '
                          f'{improvement:+.3f} pp in the direction of improvement. The main task uses one view.')
    return statements


def next_experiments(root):
    diag = root/'stage_02_diagnostics'
    oracle = rows(root/'stage_03_oracles'/'summary.csv')
    subset = dict(sigma='', redshift='', mass_group='')
    scores = {r['model']: metric(r, 'log10_mae') for r in oracle if not r.get('sigma')}
    if not scores:
        return []
    old = scores['original']
    spatial_gain = old-scores['perfect_nonradial_log']
    coarse_gain = old-scores['scale_coarse_8']
    localization = rows(diag/'localization.csv')
    high = select(localization, feature='cdm_local_log_std', bin='Q4', **subset)
    low = select(localization, feature='cdm_local_log_std', bin='Q1', **subset)
    relations = [float(r['log_correction_corr']) for r in rows(diag/'cross_sections.csv')
                 if not r.get('redshift') and r.get('log_correction_corr')]
    return [
        dict(experiment='Multi-scale residual CNN',
             evidence=f'Angular and coarse target-informed changes reduce log MAE by {spatial_gain:.4f} and {coarse_gain:.4f} dex.',
             implementation='Predict a coarse log correction and a residual with shared features and the same validation protocol.',
             benefit='Recover coherent structure at more than one scale.', cost='One width-matched neural configuration.',
             risk='Greater power may leave phase errors unchanged.'),
        dict(experiment='CDM gradient and local variation features',
             evidence=f'Top versus bottom local-variation quartile log MAE is {metric(high, "log_mae_dex"):.4f} versus {metric(low, "log_mae_dex"):.4f} dex.',
             implementation='Add train-normalized, CDM-only log-gradient and local standard-deviation channels in one ablation.',
             benefit='Help locate steep or structured regions with concentrated errors.', cost='Small feature cache and one neural run.',
             risk='Extra features may reproduce simulation texture rather than predict SIDM changes.'),
        dict(experiment='Shrunk radial profile fusion',
             evidence=f'Full annular matching changes log MAE by {scores["linear_radial_1"]-old:+.4f} dex. Historical RF motivated a controlled blend.',
             implementation='Run cross-fitted RF fusion first. If supported, compare a compact boosted predictor of annular changes with shrinkage.',
             benefit='Improve radial errors without replacing the neural angular pattern.', cost='Existing predictions and optional CPU fit.',
             risk='Overcorrection can increase pixel error despite better annular means.'),
        dict(experiment='Cross-section-conditioned correction head',
             evidence=(f'Pairwise log-correction correlations span {min(relations):.2f}–{max(relations):.2f}.'
                       if relations else 'The diagnostic separates target correlations by cross-section.'),
             implementation='Compare a weight-matched shared decoder conditioned on the three known cross-sections.',
             benefit='Share predictable structure while calibrating cross-section-specific amplitude.', cost='One neural configuration.',
             risk='Forcing sharing may suppress genuine cross-section differences.'),
    ]


def build(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    base = root/'stage_01_baselines'
    baseline = wide(base/'summary.csv')
    screening = [r for r in rows(base/'screening_fold0.csv') if r['budget'] == '80']
    chosen = ('model', 'log10_mae', 'pixel_mape_pct', 'radial_change_mae_pp', 'core_relative_mae_pp',
              'central_bias_pp', 'delta_correlation', 'angular_correlation')
    inference = root/'stage_04_inference'
    decisions = next_experiments(root)
    if decisions:
        write_csv(root/'decision_evidence.csv', decisions)
    sections = [
        f'<h2>Baseline validation</h2>{table(baseline, chosen)}' if baseline else '',
        f'<h2>Verified fold-0 screening scores</h2>{table(screening, ("model", "best_epoch", *chosen[1:]))}'
        if screening else '',
    ]
    statements = findings(root)
    if statements:
        sections.append('<h2>Scientific findings</h2><ul>'+''.join(f'<li>{escape(s)}</li>' for s in statements)+'</ul>')
    o = rows(root/'stage_03_oracles'/'summary.csv')
    if o:
        sections.append('<h2>Target-informed sensitivity</h2>'+table(
            [r for r in o if not r.get('sigma')], ('model', 'log10_mae', 'pixel_mape_pct',
                                                  'radial_change_mae_pp', 'angular_correlation')))
    if wide(inference/'summary.csv'):
        sections.append('<h2>Inference validation</h2>'+table(wide(inference/'summary.csv'), chosen))
    if wide(inference/'ensembles'/'summary.csv'):
        sections.append('<h2>Cross-fitted ensembles</h2>'+table(wide(inference/'ensembles'/'summary.csv'), chosen))
    if decisions:
        sections.append('<h2>Follow-up experiments</h2>'+table(decisions, ('experiment', 'evidence', 'implementation', 'benefit', 'cost', 'risk')))
        sections.append('<a href="decision_evidence.csv">Download the decision table</a>')
    sections.append('<h2>Stage artifacts</h2>')
    for name in ('stage_01_baselines', 'stage_02_diagnostics', 'stage_03_oracles', 'stage_04_inference'):
        directory = root/name
        sections.append(f'<h3>{escape(name.replace("_", " "))}</h3>')
        for path in sorted(directory.rglob('*')):
            if not path.is_file() or path.suffix not in ('.csv', '.json', '.png', '.pdf'):
                continue
            rel = path.relative_to(root).as_posix()
            sections.append(f'<a href="{escape(rel)}">{escape(path.relative_to(directory).as_posix())}</a> ')
        for preview in ('radial.png', 'scales.png', 'power.png', 'localization.png'):
            file = directory/preview
            if file.is_file():
                sections.append(f'<figure><img alt="{preview[:-4]} diagnostics" src="{file.relative_to(root).as_posix()}" loading="lazy"></figure>')
    body = '\n'.join(sections)
    path = root/'research_summary.html'
    temp = path.with_suffix('.tmp')
    temp.write_text(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>CDM to SIDM research summary</title>
<style>
body{{margin:3rem auto;padding:0 2rem;max-width:1120px;font:16px/1.65 system-ui;color:#18303d;background:#f8fafb}}
h1,h2,h3{{line-height:1.2;color:#0c293b}} a{{color:#126b75;display:inline-block;margin-right:1rem}}
table{{border-collapse:collapse;background:white;width:100%;font-size:.9rem}} th,td{{text-align:left;border-bottom:1px solid #ccd9e1;padding:.5rem .65rem}}
th{{background:#e5eef3}} .scroll{{overflow-x:auto}} figure{{margin:2rem 0}} img{{max-width:100%;height:auto}}
</style></head><body><h1>CDM to SIDM research summary</h1><p>{escape(scenario(root))}</p>
<p>These are development results. Snapshot halo bootstrap intervals condition on fitted models. Fold spread and seed variability are separate.</p>
{body}
</body></html>""", encoding='utf-8')
    temp.replace(path)
    return path
