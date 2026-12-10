"""Pool the frozen assessment forecasts once per halo and publish the unified benchmark."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..io import SIGMAS, write_csv, write_json
from ..metrics import bootstrap
from ..stage4 import locked, publish_directory
from ..stage5.experiment import receipt, verify_receipt
from ..stage5.protocol import geometry
from .archives import rf_forecast
from .metrics import Evaluation, METRICS, finite_mean
from .protocol import authorize_heldout, check_cache, check_plan, fold_context, fold_path

SCOPES = ('all', *SIGMAS)


def representative_cases(maps, meta, assessments):
    """Rank complete snapshot halos by mean summed CDM density and choose projection zero."""
    candidates = []
    for fold, (_, indices) in assessments.items():
        halos = meta['halo'][indices]
        proxy = maps[indices, 0].sum((-2, -1))
        for halo in np.unique(halos):
            group = indices[halos == halo]
            first, = group[meta['projection'][group] == 0]
            candidates.append((float(np.mean(proxy[halos == halo])), str(halo), fold, int(first)))
    ordered = sorted(candidates)
    return {label: ordered[round(q*(len(ordered)-1))]
            for label,q in [('Low',.1),('Median',.5),('High',.9)]}


def score_fold(root, state, maps, meta, indices, cases):
    marker = verify_receipt(root/'forecast', state)
    ids = meta['row'][indices]
    if marker['rows'] != ids.tolist() or marker['archive_rf'] != state['reuse'].get('rf'):
        raise ValueError('Published forecasts differ from the frozen assessment')
    metadata = {k: meta[k][indices] for k in ('halo','projection','redshift','fold')}
    x, y = maps[indices, 0], maps[indices, 1:]
    evaluation = Evaluation(x, y, geometry(state), state['spec']['sliced_transport'])
    local = {name: int(np.searchsorted(indices, i)) for name,i in cases.items()}
    rendered = {name: {'cdm':x[i], 'truth':y[i]} for name,i in local.items()}
    fields = {'truth': evaluation.aggregate_fields(evaluation.diagnostics(y, evaluation.truth_profile), metadata['halo'])}
    maps_scored = []
    halo_scored = []
    with np.load(root/'forecast/predictions.npz', allow_pickle=False) as reader:
        if not np.array_equal(reader['row'], ids):
            raise ValueError('Forecast array rows are not the exact assessment IDs')
        predicted_models = set(state['models']) - {'identity'} - set(['rf'] if marker['archive_rf'] else [])
        if set(reader.files) != {'row', *predicted_models}:
            raise ValueError('Published forecast archive model keys do not match the frozen matrix')
        for model in state['models']:
            if model == 'identity':
                p = np.broadcast_to(x[:,None], y.shape)
            elif model == 'rf' and marker['archive_rf']:
                p = rf_forecast(marker['archive_rf'], ids)
            else:
                p = reader[model]
            scores, diagnostics = evaluation.compare(p)
            fields[model] = evaluation.aggregate_fields(diagnostics, metadata['halo'])
            for name,i in local.items():
                rendered[name][model] = p[i].copy()
            for j,row in enumerate(ids):
                maps_scored.extend(dict(fold=int(metadata['fold'][j]), halo=str(metadata['halo'][j]), row=int(row),
                                        projection=int(metadata['projection'][j]), redshift=float(metadata['redshift'][j]),
                                        model=model, sigma=sigma, **values(scores[j,k]))
                                   for k,sigma in enumerate(SIGMAS))
            for halo in np.unique(metadata['halo']):
                matches = metadata['halo'] == halo
                by_halo = scores[matches]
                if len(by_halo) != 3:
                    raise ValueError('Expected all three projections of every assessment halo')
                per_scope = [finite_mean(by_halo, axis=(0,1)), *finite_mean(by_halo, axis=0)]
                halo_scored.extend(dict(fold=int(metadata['fold'][matches][0]), halo=str(halo),
                                        model=model, sigma=scope, **values(v))
                                   for scope,v in zip(SCOPES, per_scope))
    return maps_scored, halo_scored, fields, rendered, marker


def nullable(value):
    return float(value) if np.isfinite(value) else None


def values(scores):
    return dict(zip(METRICS, map(nullable, scores)))


def summarize(records, state):
    groups = defaultdict(dict)
    metrics = metric_keys(state)
    for row in records:
        group = groups[row['model'], row['sigma']]
        if row['halo'] in group:
            raise ValueError('A halo contributes to the same model and scope more than once')
        group[row['halo']] = row
    expected = set(groups[state['models'][0], 'all'])
    if any(set(group) != expected for group in groups.values()):
        raise ValueError('Models must have identical halo coverage')

    output, paired = [], []
    for name in state['models']:
        for scope in SCOPES:
            a = groups[name, scope]
            summary = dict(model=name, sigma=scope, n_halos=len(a))
            for key in metrics:
                scores = [r[key] for r in a.values() if r[key] is not None]
                summary[key] = float(np.mean(scores)) if scores else None
                summary[f'{key}_n'] = len(scores)
            output.append(summary)
            for reference in ('unet','e1-matched'):
                if reference == name or reference not in state['models']:
                    continue
                b = groups[reference, scope]
                for key in metrics:
                    diffs = [a[h][key]-b[h][key] for h in sorted(expected)
                             if a[h][key] is not None and b[h][key] is not None]
                    ci = (bootstrap(diffs, seed=state['spec']['bootstrap_seed'],
                                    n=state['spec']['bootstrap_samples']) if diffs else (None,None,None))
                    paired.append(dict(model=name, reference=reference, sigma=scope, metric=key, delta=ci[0],
                                       ci_low=ci[1], ci_high=ci[2], n_halos=len(diffs)))
    return output, paired


def metric_keys(state):
    return tuple(k for k in METRICS if state['spec']['sliced_transport'] or k != 'sliced_wasserstein1_px')


def profiles_and_response(diagnostics, geo):
    profiles, response = [], []
    for name, parts in diagnostics.items():
        profiles_abs, profiles_rel, central, tv = (np.concatenate(v) for v in zip(*parts))
        for k,sigma in enumerate(SIGMAS):
            abs_values, rel_values = profiles_abs[:,k], profiles_rel[:,k]
            for b,radius in enumerate(geo.centers):
                profile = dict(model=name, sigma=sigma, radius_px=float(radius),
                               density=float(abs_values[:,b].mean()), change_pp=float(rel_values[:,b].mean()))
                if name == 'truth':
                    for values, key in [(abs_values,'density'),(rel_values,'change_pp')]:
                        # Across-halo interquartile spread of the target, not a confidence interval.
                        profile[f'{key}_q25'], profile[f'{key}_q75'] = map(float, np.quantile(values[:,b], [.25,.75]))
                profiles.append(profile)
            response.append(dict(model=name, sigma=sigma, central_reduction_pp=nullable(finite_mean(central[:,k])),
                                 tv_response_pp=nullable(finite_mean(tv[:,k]))))
    return profiles, response


def report(cache, out, token=None):
    from .figures import build_html, render

    state = check_plan(out)
    if state['mode'] == 'final':
        authorize_heldout(state, token)
    maps, meta = check_cache(cache, state)
    out = Path(out)
    dest = out/'report'
    with locked(out/'report.lock'):
        if (dest/'complete.json').is_file():
            return verify_receipt(dest, state)
        assessments = {int(f): fold_context(state, meta, int(f)) for f in state['folds']}
        assessments = {f: (spec, groups['outer']) for f,(spec,groups) in assessments.items()}
        for fold in assessments:
            verify_receipt(fold_path(out, fold)/'forecast', state)
        flat = np.concatenate([ix for _,ix in assessments.values()])
        if len(np.unique(flat)) != len(flat):
            raise ValueError('Duplicated out-of-fold rows')
        if not state['smoke']:
            expected = np.flatnonzero(meta['fold'] < 0 if state['mode'] == 'final' else meta['fold'] >= 0)
            if not np.array_equal(np.sort(flat), expected):
                raise ValueError('Assessment must cover the entire frozen partition exactly once')
        candidates = representative_cases(maps, meta, assessments)
        map_rows, halo_rows, forecasters, rendered, contributions = [], [], {}, {}, defaultdict(list)
        for fold,(spec,indices) in assessments.items():
            cases = {label: index for label, (_,_,f,index) in candidates.items() if f == fold}
            records, halos, fields, images, marker = score_fold(fold_path(out, fold), spec, maps, meta, indices, cases)
            map_rows.extend(records)
            halo_rows.extend(halos)
            forecasters[str(fold)] = marker
            rendered.update(images)
            for name, data in fields.items():
                contributions[name].append(data)
        metrics = metric_keys(state)
        summary, paired = summarize(halo_rows, state)
        profiles, response = profiles_and_response(contributions, geometry(state))
        with publish_directory(dest) as partial:
            for name, records in [('per_map',map_rows), ('per_halo',halo_rows),
                                  ('overall',[r for r in summary if r['sigma']=='all']),
                                  ('cross_section',[r for r in summary if r['sigma']!='all']),
                                  ('paired',paired), ('profiles',profiles), ('response',response)]:
                if not records:
                    continue
                if not state['spec']['sliced_transport'] and name in ('per_map','per_halo'):
                    records = [{k:v for k,v in r.items() if k!='sliced_wasserstein1_px'} for r in records]
                write_csv(partial/f'{name}.csv', records)
            selected = [dict(level=label, mass_proxy=proxy, halo=halo, fold=fold, row=int(meta['row'][ix]),
                             projection=int(meta['projection'][ix]))
                        for label,(proxy,halo,fold,ix) in candidates.items()]
            write_csv(partial/'examples.csv', selected)
            write_json(partial/'provenance.json', dict(protocol_id=state['protocol_id'], mode=state['mode'],
                       heldout_scored=state['mode']=='final', n_halos=len(np.unique(meta['halo'][flat])),
                       n_projections=len(flat), forecasts=forecasters, cohort_hash=state['cohort_hash'],
                       selection=state['selection'], metrics=list(metrics)))
            render(partial/'figures', profiles, response, selected, rendered, state)
            build_html(partial, summary, paired, forecasters, state, metrics, len(flat))
            files = sorted(str(p.relative_to(partial)) for p in partial.rglob('*') if p.is_file())
            return receipt(partial, state, files, models=state['models'], mode=state['mode'],
                           heldout_scored=state['mode']=='final', n_halos=len(np.unique(meta['halo'][flat])))
