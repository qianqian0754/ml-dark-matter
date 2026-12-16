"""Curate the completed PADT component and loss investigations."""
from ..evaluation.metrics import ADJACENT, METRICS
from ..evaluation.statistics import Bootstrap
from ..io import digest, read_json, write_csv, write_json

from .. import PROJECT
from ..artifacts.provenance import csv_records, implementation, publication
from ..evaluation.statistics import halo_values, paired_rows
from ..models import MODELS

CONFIG = PROJECT/'configs/padt_ablation.json'
DESIGN = read_json(CONFIG)
EXTRA = ('tv_response_error_pp', 'central_density_reduction_error_pp', 'total_mass_error_pp',
         'power_spectrum_response_error_pp', 'annular_jump_dex', 'rim_jump_dex')


def ablate(development, out):
    identity = dict(development.identity, operation='padt-ablation', design_sha256=digest(CONFIG),
                    implementation=implementation(__file__, PROJECT/'experiments/benchmark.py'))
    with publication(out, identity) as tmp:
        if tmp is not None:
            collect(development, tmp, identity)


def collect(development, out, identity):
    audit = development.audit
    source = development.inputs.reference
    physical = development.inputs.final_cv/'report'
    names = tuple(dict.fromkeys(n for group in DESIGN.values() for n in group['models']))
    if not set(names) <= set(audit.models) or set(names) & (set(MODELS)-{'matched-unet','padt-radial'}):
        raise ValueError('PADT investigations contain incompatible methods')
    scores = {r['model']:r for r in csv_records(source/'overall_benchmark.csv') if r['model'] in names}
    parts = {r['model']:r for r in csv_records(physical/'overall.csv') if r['model'] in names}
    values = halo_values(csv_records(source/'per_halo.csv'), names, audit.halos)
    intervals = Bootstrap(len(audit.halos), development.spec['bootstrap'])
    original = {(r['model'], r['reference'], r['sigma'], r['metric']):r
                for r in csv_records(source/'paired_comparisons.csv')}
    all_scores, paired = [], []
    for group, settings in DESIGN.items():
        models = settings['models']
        pairs = settings.get('pairs') or [(model, settings['reference']) for model in models
                                          if model != settings['reference']]
        for model in models:
            coefficients = audit.state['nominal'].get(model)
            all_scores.append(dict(group=group, model=model, n_halos=scores[model]['n_halos'],
                                   **{k:scores[model][k] for k in METRICS},
                                   nominal=coefficients or [], effective=audit.state['effective'].get(model, []),
                                   global_factor=audit.state['global_factors'].get(model, '')))
        for row in paired_rows(values, pairs, intervals, group):
            if row['metric'] in ADJACENT:
                continue
            key = (row['model'], row['reference'], str(row['sigma']), row['metric'])
            prev = original.get(key)
            if prev is not None:
                for field in ('difference','ci_low','ci_high'):
                    if abs(float(prev[field])-row[field]) > 1e-12:
                        raise ValueError(f'Archived paired interval could not be reproduced for {key}')
                    row[field] = prev[field]
            row['interval_source'] = 'frozen_paired_table' if prev else 'frozen_halo_bootstrap'
            paired.append(row)
    write_csv(out/'comparison_tables.csv', all_scores)
    write_csv(out/'overall.csv', [{k:v for k,v in scores[name].items() if k not in ADJACENT} for name in names])
    write_csv(out/'paired_comparisons.csv', paired)
    write_csv(out/'loss_coefficients.csv', [r for r in csv_records(physical/'loss_coefficients.csv')
                                           if r['model'] in names])
    write_csv(out/'physical_metrics.csv', [dict(model=model, **{k:parts[model][k] for k in EXTRA})
                                           for model in names])
    write_csv(out/'radial_profiles.csv', [r for r in csv_records(source/'radial_profiles.csv')
                                          if r['model'] in (*names,'truth')])
    write_json(out/'provenance.json', dict(**identity, heldout_scored=False, training=False, groups=DESIGN,
               models=list(names), source_tables={name:digest(path) for name, path in {
                   'five_metric_overall':source/'overall_benchmark.csv', 'five_metric_halo':source/'per_halo.csv',
                   'five_metric_pairs':source/'paired_comparisons.csv', 'physical_metrics':physical/'overall.csv',
                   'loss_coefficients':physical/'loss_coefficients.csv'}.items()},
               forecast_receipts=[dict(fold=f['fold'], forecast_receipt_sha256=f['forecast_receipt_sha256'],
                    models={n:dict(f['models'][n], relative_path=f'fold{f["fold"]}/forecast/{n}.npz') for n in names})
                    for f in development.audit_reference['folds']]))
