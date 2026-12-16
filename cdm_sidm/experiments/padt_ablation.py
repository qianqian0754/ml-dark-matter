"""Run the frozen PADT architecture and loss comparisons on development folds."""
import numpy as np

from ..artifacts.provenance import csv_records, publication, verify_output
from ..config import BENCHMARK, DESIGN, NEURAL_CONFIG
from ..evaluation.metrics import ADJACENT, METRICS
from ..evaluation.statistics import Bootstrap, halo_values, paired_rows
from ..io import digest, fingerprint, read_json, write_csv
from ..training.losses import TERMS
from ..training.workflow import open_fit
from .benchmark import cross_validate


def run_ablation(source, out, *, groups, folds, device):
    design = {key: DESIGN[key] for key in groups}
    models = tuple(dict.fromkeys(model for group in design.values() for model in group['models']))
    scores = cross_validate(source, out, models, folds, device, ablation=True)
    aggregate_ablation(source, out/'fits', scores, out/'comparison', design)
    return out/'comparison'


def aggregate_ablation(source, fits, scores, out, design):
    score = verify_output(scores)['identity']
    models, folds = score['models'], score['folds']
    identity = dict(operation='padt-ablation', smoke=source.smoke, groups=design, folds=folds,
                    cache_receipt_sha256=digest(source.path/'completion.json'),
                    scores_sha256=digest(scores/'completion.json'))
    # This workflow generates its own verified scores using the same predictions and metric definitions.
    if not score['ablation'] or score['cache_receipt_sha256'] != identity['cache_receipt_sha256']:
        raise ValueError('Ablation scores belong to a different run')
    config = NEURAL_CONFIG
    records = csv_records(scores/'overall_benchmark.csv')
    overall = {row['model']: row for row in records}
    per_halo = csv_records(scores/'per_halo.csv')
    halos = sorted({row['halo'] for row in per_halo})
    values = halo_values(per_halo, models, halos)
    bootstrap = Bootstrap(len(halos), BENCHMARK['bootstrap'])
    comparison, paired, coefficients = [], [], []
    for key, group in design.items():
        pairs = group.get('pairs') or [(model, group['reference']) for model in group['models']
                                      if model != group['reference']]
        for name in group['models']:
            comparison.append(dict(group=key, model=name, n_halos=overall[name]['n_halos'],
                                   **{metric: overall[name][metric] for metric in METRICS},
                                   nominal=config['nominal'].get(name, []), effective=config['effective'].get(name, []),
                                   global_factor=config['global_factors'].get(name, '')))
        paired.extend(dict(row, interval_source='generated_halo_bootstrap')
                      for row in paired_rows(values, pairs, bootstrap, key) if row['metric'] not in ADJACENT)
    for fold in folds:
        for model in models:
            if model not in config['nominal']:
                continue
            directory = fits/model/f'fold{fold}'
            fit, _, _ = open_fit(source, model, fold, directory)
            reference = read_json(directory/'statistics.json')['loss_reference']
            safe_reference = np.maximum(np.asarray(reference, dtype=np.float32), np.float32(1e-6))
            scales = safe_reference[0]/safe_reference
            use_scale = model in config['config']['objectives']
            for i, term in enumerate(TERMS):
                scale = float(scales[i]) if use_scale else 1.
                weight = config['effective'][model][i]
                coefficients.append(dict(fold=fold, model=model, loss_name=term,
                                         nominal_weight=config['nominal'][model][i], effective_weight=weight,
                                         global_factor=config['global_factors'][model], normalization_scale=scale,
                                         fold_p4_scale=float(scales[i]), effective_raw_coefficient=weight*scale,
                                         fit_partition_sha256=fingerprint(fit['rows']['fit']),
                                         p4_raw_reference=reference[i]))
    supplement = {(r['model'],r['metric']): r['value'] for r in csv_records(scores/'supplementary.csv')
                  if r['sigma']=='overall'}
    physical = [
        dict(row, **{metric: supplement[row['model'], metric] for metric in
                     ('tv_response_error_pp', 'total_mass_error_pp', 'power_spectrum_response_error_pp')})
        for row in csv_records(scores/'ablation_diagnostics.csv')
    ]
    with publication(out, identity) as dest:
        if dest is not None:
            for name, rows in dict(comparison_tables=comparison, paired_comparisons=paired, overall=records,
                                   loss_coefficients=coefficients, physical_metrics=physical).items():
                write_csv(dest/f'{name}.csv', rows)
