"""Exploratory OOF analysis using immutable historical development archives."""
from pathlib import Path

import numpy as np

from ..benchmark import completion, folder_for
from ..data import partitions
from ..diagnostics import stable_correlation
from ..io import SIGMAS, digest, read_json, write_csv, write_json
from ..models import conditioning_keys
from ..stage3_report import load_outputs
from ..stage4 import locked, publish_directory, verify_cohort
from ..stage4_preflight import source_plan
from .experiment import halo_mean, pixel_radial, select_alpha
from .model import calibrate
from .protocol import CONFIG, HISTORY, geometry, source_hashes

EXPERTS = ('e1', 'e3', 'reference', 'cnn', 'random_forest')
ENSEMBLES = {
    **{f'e1+{name}': {'e1': .75, name: .25} for name in EXPERTS[1:]},
    'equal-five': dict.fromkeys(EXPERTS, .2),
}


def archives(roots, plans, fold, rows):
    predictions, hashes = {}, {}
    for name in EXPERTS:
        group = 'stage3' if name.startswith('e') else 'benchmark'
        root, state = roots[group], plans[group]
        job, = [j for j in state['jobs'] if j['name'] == name and j['fold'] == fold]
        cfg = job['config']
        if conditioning_keys(cfg) or cfg.get('stage3_features'):
            raise ValueError('Phase A requires image-only archive experts')
        done = completion(root, state, job)
        if not done:
            raise FileNotFoundError(f'Missing completed development archive for {name} fold {fold}')
        forecasts = load_outputs(root, job, done, rows, (name,))[name]
        if forecasts.shape != (len(rows), 3, 100, 100) or not np.isfinite(forecasts).all() or np.any(forecasts <= 0):
            raise ValueError(f'Invalid archived {name} fold {fold} prediction')
        predictions[name] = forecasts
        folder = folder_for(root, job)
        hashes[name] = {k: digest(folder / k) for k in ('predictions.npz', 'complete.json')}
    return predictions, hashes


def fold_analysis(x, y, predictions, halos, geo, grid):
    truth_log = np.log10(y)
    logs = {name: np.log10(p) for name, p in predictions.items()}
    profiles = geo.profile(y), geo.profile(x)
    forecasts = dict(predictions)
    forecasts.update({name: np.power(10., sum(weight * logs[key] for key, weight in weights.items()))
                      for name, weights in ENSEMBLES.items()})
    rf = predictions['random_forest']
    scores = {}
    for name in forecasts:
        scores[name] = [halo_mean(value, halos) for value in pixel_radial(x, y, forecasts[name], geo, *profiles)]
    for name in ('e1', *ENSEMBLES):
        for alpha in grid:
            p = calibrate(forecasts[name], rf, geo, [alpha]*3)
            label = f'{name}/alpha={alpha:g}'
            scores[label] = [halo_mean(value, halos) for value in pixel_radial(x, y, p, geo, *profiles)]
    base_error = logs['e1'] - truth_log
    correlations = {}
    for name in EXPERTS[1:]:
        errors = logs[name] - truth_log
        values = np.array([[stable_correlation(a, b) for a, b in zip(e1, other)]
                           for e1, other in zip(base_error, errors)])
        # An undefined per-image Pearson value is omitted rather than mapped to a correlation.
        groups = [values[halos == h] for h in np.unique(halos)]
        correlations[name] = np.stack([
            np.divide(np.nansum(group, axis=0), count, out=np.full(3, np.nan), where=count > 0)
            for group in groups for count in [np.isfinite(group).sum(axis=0)]
        ])
    return scores, correlations


def scope_mean(values):
    def average(value):
        finite = value[np.isfinite(value)]
        return float(finite.mean()) if len(finite) else float('nan')

    return zip(('all', *SIGMAS), (average(values), *(average(v) for v in values.T)))


def explore(cache, benchmark, stage3, destination):
    historical = read_json(HISTORY)
    maps, meta, _ = verify_cohort(cache, historical['cohort_hash'])
    roots = dict(benchmark=Path(benchmark), stage3=Path(stage3))
    plans = {key: source_plan(root, historical[f'{key}_protocol'], historical['cohort_hash'])
             for key, root in roots.items()}
    grid = read_json(CONFIG)['alpha_grid']
    geo = geometry({'config': plans['stage3']['baseline_config']})
    scores, correlations, hashes = {}, {}, {}
    for fold in range(5):
        _, rows = partitions(meta, fold)
        predictions, hashes[fold] = archives(roots, plans, fold, meta['row'][rows])
        scores[fold], correlations[fold] = fold_analysis(maps[rows, 0], maps[rows, 1:], predictions,
                                                          meta['halo'][rows], geo, grid)
    results = []
    for fold, per_model in [*scores.items(), ('all', None)]:
        for model in scores[0]:
            values = per_model[model] if per_model else [np.concatenate([s[model][i] for s in scores.values()])
                                                        for i in range(2)]
            for (sigma, pixel), (_, radial) in zip(*(scope_mean(v) for v in values)):
                results.append(dict(fold=fold, model=model, sigma=sigma, log10_mae=pixel,
                                    radial_change_mae_pp=radial))
    complementarity = [
        dict(model=name, sigma=sigma, signed_error_correlation=value if np.isfinite(value) else None)
        for name in EXPERTS[1:]
        for sigma, value in scope_mean(np.concatenate([v[name] for v in correlations.values()]))
    ]
    overall = {r['model']: r for r in results if r['fold'] == r['sigma'] == 'all'}
    best = min(('e1', *ENSEMBLES), key=lambda n: overall[n]['log10_mae'])
    settings = {}
    for name in ('e1', best):
        scores_by_alpha = np.array([[np.concatenate([s[f'{name}/alpha={a:g}'][i] for s in scores.values()]).mean(0)
                                     for i in range(2)] for a in grid])
        alpha = select_alpha(scores_by_alpha, grid)
        selected = np.stack([scores_by_alpha[grid.index(a), :, k] for k, a in enumerate(alpha)], axis=1)
        settings[name] = dict(alpha=alpha, log10_mae=float(selected[0].mean()),
                              radial_change_mae_pp=float(selected[1].mean()))
    destination = Path(destination)
    with locked(destination.with_suffix('.lock')), publish_directory(destination) as report:
        write_csv(report / 'tradeoffs.csv', results)
        write_csv(report / 'error_complementarity.csv', complementarity)
        decision = dict(best_exploratory_h0=best, h0_e1=overall['e1'], h0_best=overall[best],
                        same_data_exploratory_h1=settings)
        write_json(report / 'findings.json', decision)
        write_json(report / 'provenance.json', dict(
            scope='Exploratory OOF development. No independent validation of blend or alpha choice.',
            heldout_scored=False, source_protocols={key: state['protocol_id'] for key, state in plans.items()},
            source_artifacts=hashes, code_hashes=source_hashes(), cohort_hash=historical['cohort_hash'],
            ensemble_weights=ENSEMBLES, alpha_grid=grid))
    return decision
