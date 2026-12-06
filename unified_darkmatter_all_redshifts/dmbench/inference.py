"""Development-only cross-fitted comparison of deployable prediction combinations."""
from itertools import product

import numpy as np

from .data import partitions
from .geometry import Geometry
from .io import write_csv, write_json

MEMBERS = ('random_forest', 'cnn', 'reference')


def fusion(neural, rf, geometry, weight):
    """Blend native annular means and preserve the neural within-annulus texture."""
    n, r = geometry.profile(neural), geometry.profile(rf)
    ratio = 1 + weight * (r/n-1)
    result = neural.copy()
    result[..., geometry.disk] *= ratio[..., geometry.bins]
    return result


def grid():
    for space in ('linear', 'log'):
        for rf, cnn in product(range(5), repeat=2):
            if rf + cnn <= 4:
                yield space, tuple(v/4 for v in (rf, cnn, 4-rf-cnn))
    for neural in ('cnn', 'reference'):
        for rf in np.linspace(0., 1., 5):
            yield f'fusion_{neural}', (float(rf),)


def make_prediction(method, weights, predictions, geo, logs=None):
    if method.startswith('fusion_'):
        name = method.removeprefix('fusion_')
        return fusion(predictions[name], predictions['random_forest'], geo, weights[0])
    if method == 'log':
        source = logs if logs is not None else {name: np.log10(predictions[name]) for name in MEMBERS}
    elif method == 'linear':
        source = predictions
    else:
        raise ValueError(f'Unknown ensemble method {method}')
    value = sum(w*source[m] for w, m in zip(weights, MEMBERS) if w)
    return np.power(10., value) if method == 'log' else value


def crossfit(maps, meta, load_fold, out):
    from .benchmark import map_scores, write_benchmark_tables

    geo = Geometry(maps.shape[-2:])
    settings = list(grid())
    histories = {s: {} for s in settings}
    for fold in range(5):
        _, va = partitions(meta, fold)
        expected, p = load_fold(fold)
        if not np.array_equal(expected, meta['row'][va]):
            raise ValueError('Inference inputs are not the exact validation fold')
        true_log = np.log10(maps[va, 1:])
        logs = {name: np.log10(p[name]) for name in MEMBERS}
        for method, weights in settings:
            if method == 'log':
                predicted_log = sum(w*logs[m] for w, m in zip(weights, MEMBERS) if w)
            else:
                predicted_log = np.log10(make_prediction(method, weights, p, geo))
            error = np.abs(predicted_log-true_log).mean((1, 2, 3))
            # Complete triplets. This retains the sum and count of independent snapshot halos.
            halos = meta['halo'][va]
            _, i, counts = np.unique(halos, return_inverse=True, return_counts=True)
            values = np.bincount(i, weights=error)/counts
            histories[(method, weights)][fold] = (float(values.sum()), len(values))
        del p, logs, true_log
    records, selection, all_costs = [], [], []
    rules = dict(arithmetic=lambda m,w: m == 'linear', geometric=lambda m,w: m == 'log',
                 rf_cnn_linear=lambda m,w: m == 'linear' and w[2] == 0,
                 rf_unet_linear=lambda m,w: m == 'linear' and w[1] == 0,
                 rf_cnn_log=lambda m,w: m == 'log' and w[2] == 0,
                 rf_unet_log=lambda m,w: m == 'log' and w[1] == 0,
                 rf_radial_cnn=lambda m,w: m == 'fusion_cnn',
                 rf_radial_unet=lambda m,w: m == 'fusion_reference')
    import time
    for fold in range(5):
        _, va = partitions(meta, fold)
        expected, p = load_fold(fold)
        if not np.array_equal(expected, meta['row'][va]):
            raise ValueError('Inference inputs changed since weight selection')
        x, y = maps[va, 0], maps[va, 1:]
        md = {k: v[va] for k, v in meta.items()}

        def score(setting):
            vals = [histories[setting][f] for f in range(5) if f != fold]
            return sum(v[0] for v in vals)/sum(v[1] for v in vals)

        for label, eligible in rules.items():
            method, weights = min((s for s in settings if eligible(*s)), key=lambda st: (score(st), st[1]))
            start = time.perf_counter()
            candidate = make_prediction(method, weights, p, geo)
            elapsed = time.perf_counter()-start
            all_costs.append(dict(fold=fold, model=label, fusion_seconds=elapsed))
            records.extend(map_scores(x, y, candidate, md, geo, label, fold))
            selection.append(dict(condition=label, held_meta_fold=fold, method=method, weights=list(weights),
                                  training_folds=[f for f in range(5) if f != fold],
                                  training_fold_log10_mae=score((method, weights))))
        for name in MEMBERS:
            records.extend(map_scores(x, y, p[name], md, geo, name, fold))
        del p
    write_benchmark_tables(out, records, all_costs, references=('reference', 'random_forest'))
    write_csv(out/'crossfit_weights.csv', selection)
    write_json(out/'provenance.json', dict(
        assessment='Out-of-fold development. Ensemble weights chosen on four other validation folds.',
        weight_order=list(MEMBERS), heldout_scored=False,
        caveat='This is meta-fold cross-fitting on shared base-model CV predictions. '
               'Other folds’ base models trained on the assessment fold. Strict nested CV would remove that dependence.',
        fusion='Blend RF with the chosen neural prediction’s linear annular mean, preserve neural within-ring pattern and corners.'))
