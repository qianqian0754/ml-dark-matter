"""Assemble five-method OOF scores and plot data using the frozen evaluator."""
from collections import defaultdict
from itertools import combinations

import numpy as np
import scipy

from dmbench.final_benchmark.evaluate import COLUMNS, physical_output, summaries
from dmbench.final_benchmark.metrics import ADJACENT, METRICS, SCORE_KEYS, SPATIAL, Bootstrap, Evaluation, reduce_halos
from dmbench.io import SIGMAS, write_csv, write_json
from dmbench.npz_storage import write_npz_atomic

from . import PROJECT
from .artifacts import csv_records, implementation, publication
from .models import MODELS

SUMMARY_TABLES = ('overall_benchmark', 'per_redshift', 'per_fold')
REFERENCE_TABLES = ('overall_benchmark', 'per_projection', 'per_halo', 'per_cross_section', 'per_redshift', 'per_fold')
SIMPLE = 'simple_function'
PAST = tuple(name for name in MODELS if name != SIMPLE)
FIELDS = ('cdm', 'truth', *MODELS)
PAIRED_KEYS = (*SCORE_KEYS, *SPATIAL * 3)
PAIRED_SCOPES = ('overall',) * len(SCORE_KEYS) + tuple(s for s in SIGMAS for _ in SPATIAL)


def chosen_examples(x, halos, projections, rows, fold):
    """Rank whole halo triplets by mean projected CDM sum, breaking ties by halo ID."""
    ids, mass = reduce_halos(x.sum((-2, -1), dtype=np.float64), halos, projections)
    ranked = sorted(zip(mass.tolist(), ids.tolist()))
    cases = []
    for label, quantile in (('low', .1), ('median', .5), ('high', .9)):
        rank = int(np.floor(quantile*len(ranked)))
        proxy, halo = ranked[rank]
        pos, = np.flatnonzero((halos == halo) & (projections == 0))
        cases.append(dict(case=f'fold{fold}_{label}', fold=fold, mass_category=label, halo=halo,
                          row=int(rows[pos]), projection=0, rank_zero_based=rank, cdm_mass_proxy=proxy,
                          position=int(pos)))
    return cases


def halo_values(records, names, expected_halos):
    values = {}
    for name in names:
        rows = sorted((r for r in records if r['model'] == name), key=lambda r:r['halo'])
        if [r['halo'] for r in rows] != list(expected_halos):
            raise ValueError(f'Missing or duplicated halo in {name}')
        values[name] = np.array([[float(r[k]) for k in COLUMNS] for r in rows], dtype=np.float64)
    return values


def paired_rows(values, pairs, bootstrap, group):
    for candidate, reference in pairs:
        center, lo, hi = bootstrap.interval(values[candidate]-values[reference])
        denominator = values[reference].mean(axis=0)
        for j, (scope, metric) in enumerate(zip(PAIRED_SCOPES, PAIRED_KEYS)):
            yield dict(model=candidate, reference=reference, comparisons=group, sigma=scope, metric=metric,
                       difference=float(center[j]), ci_low=float(lo[j]), ci_high=float(hi[j]),
                       n_paired_halos=len(values[reference]),
                       relative_difference_pct=float(100*center[j]/denominator[j]) if denominator[j] else '')


def _ordered(parts, halo_ids, expected):
    order = np.argsort(halo_ids)
    if not np.array_equal(np.asarray(halo_ids)[order], expected):
        raise ValueError('Scored haloes differ from the verified outer partition')
    return {name: np.concatenate(data)[order] for name, data in parts.items()}, order


def _combine(reference, additions):
    return [r for model in MODELS for r in (additions if model == SIMPLE else reference) if r['model'] == model]


def _pin_projections(rows, meta):
    indices = np.flatnonzero(meta['fold'] >= 0)
    expected = {(int(meta['row'][j]), str(meta['halo'][j]), int(meta['projection'][j]),
                 int(meta['fold'][j]), float(meta['redshift'][j])) for j in indices}
    for name in PAST:
        keys = [(int(r['row']), r['halo'], int(r['projection']), int(r['fold']), float(r['redshift']))
                for r in rows if r['model'] == name]
        if len(keys) != len(expected) or set(keys) != expected:
            raise ValueError(f'Reference projection membership changed for {name}')


def benchmark(development, out):
    identity = dict(development.identity, operation='five-model-benchmark',
                    implementation=implementation(__file__, PROJECT/'artifacts.py', PROJECT/'models.py'),
                    runtime=dict(numpy=np.__version__, scipy=scipy.__version__))
    with publication(out, identity) as tmp:
        if tmp is not None:
            score_development(development, tmp, identity)


def score_development(development, out, identity):
    audit = development.audit
    meta, geometry = audit.meta, audit.source.geometry
    old = development.inputs.reference
    reference = {name: [r for r in csv_records(old/f'{name}.csv') if r['model'] in PAST]
                 for name in REFERENCE_TABLES}
    _pin_projections(reference['per_projection'], meta)
    for name in SUMMARY_TABLES:
        reference[name] = [{k:v for k,v in row.items() if k not in ADJACENT} for row in reference[name]]
    halo_ids, strata, examples, simple_rows, simple_entries = [], [], [], [], []
    supplemental = defaultdict(lambda:defaultdict(list))
    example_arrays = {name: [] for name in FIELDS}
    for fold, group in enumerate(audit.groups):
        idx = group['outer']
        rows, halos, projections = meta['row'][idx], meta['halo'][idx].astype(str), meta['projection'][idx]
        members, redshifts = reduce_halos(meta['redshift'][idx], halos, projections)
        halo_ids.extend(members.tolist())
        strata.extend((fold, float(z)) for z in redshifts)
        x, y = audit.source.maps[idx, 0], audit.source.maps[idx, 1:]
        measure = Evaluation(x, y, geometry, development.spec['gaussian'])
        cases = chosen_examples(x, halos, projections, rows, fold)
        positions = [case.pop('position') for case in cases]
        examples.extend(cases)

        def pool(values):
            return reduce_halos(values, halos, projections)[1]

        def collect(name, field):
            profile = measure.truth_profile if name == 'truth' else geometry.profile(field)
            core = measure.truth_core if name == 'truth' else measure.central(field)
            relative = measure.radial(profile)
            supplemental['absolute'][name].append(pool(profile))
            supplemental['relative'][name].append(pool(relative))
            supplemental['cores'][name].append(pool(core))
            error = 100*np.abs(profile-measure.truth_profile)/measure.cdm_profile[:, None]
            supplemental['radius_error'][name].append(pool(error))
            supplemental['central_error'][name].append(pool(np.abs(core-measure.truth_core)))
            example_arrays[name].extend(field[positions].copy())

        example_arrays['cdm'].extend(x[positions].copy())
        collect('truth', y)
        simple, entry = development.simple(fold, x)
        simple_entries.append(entry)
        overall, cross, _, _ = measure.compare(simple)
        scores = np.concatenate((overall, cross.reshape(len(idx), -1)), axis=1)
        supplemental['simple_scores'][SIMPLE].append(pool(scores))
        for j, row in enumerate(rows):
            simple_rows.append(dict(model=SIMPLE, fold=fold, row=int(row), halo=halos[j],
                                    projection=int(projections[j]), redshift=float(meta['redshift'][idx[j]]),
                                    **dict(zip(COLUMNS, scores[j].tolist()))))
        collect(SIMPLE, simple)
        del simple
        seen = set()
        # Use the original receipt/checkpoint validator, including its archived baseline checks.
        for name, prediction in audit.predictions(fold):
            if name in PAST:
                collect(name, prediction)
                seen.add(name)
        if seen != set(PAST):
            raise ValueError(f'Missing final archive in fold {fold}')
        frozen = development.audit_reference['folds'][fold]
        if audit.summary['folds'][-1] != frozen:
            raise ValueError(f'Fold {fold} archive audit differs from the verified benchmark')
        print(f'Fold {fold} verified and assembled ({len(rows)} projections)', flush=True)

    aligned = {}
    for key, parts in supplemental.items():
        aligned[key], order = _ordered(parts, halo_ids, audit.halos)
    bootstrap = Bootstrap(len(audit.halos), development.spec['bootstrap'])
    strata = np.asarray(strata)[order]
    upgraded = summaries(aligned['simple_scores'], strata, audit.halos, False)
    upgraded['per_projection'] = simple_rows
    for table in ('overall_benchmark', 'per_fold', 'per_redshift', 'per_cross_section'):
        for row in upgraded[table]:
            row['training_protocol'] = 'Signed additive radial function · fitted on four non-outer development folds'
            if table in SUMMARY_TABLES:
                for metric in ADJACENT:
                    del row[metric]
    tables = {name:_combine(reference[name], upgraded[name]) for name in REFERENCE_TABLES}
    values = halo_values(tables['per_halo'], MODELS, audit.halos)
    pairs = [(b, a) for a, b in combinations(MODELS, 2)]
    tables['paired_comparisons'] = [r for r in paired_rows(values, pairs, bootstrap, 'main_benchmark')
                                    if r['metric'] not in ADJACENT]
    relative, central, contrasts = physical_output(aligned['relative'], aligned['cores'], geometry, bootstrap)
    tables.update(radial_profiles=relative, central_responses=central, central_contrasts=contrasts)
    tables['absolute_profiles'] = _profile_intervals(aligned['absolute'], geometry.centers, bootstrap, 'density')
    tables['radial_errors'] = _profile_intervals(aligned['radius_error'], geometry.centers, bootstrap, 'error_pp')
    tables['central_single_channel_errors'] = [
        dict(model=name, sigma=sigma, mean_abs_error_pp=float(np.mean(aligned['central_error'][name][:, i])),
             n_halos=len(audit.halos)) for name in MODELS for i, sigma in enumerate(SIGMAS)]
    tables['central_halo_errors'] = [
        dict(model=row['model'], halo=row['halo'], fold=row['fold'], redshift=row['redshift'],
             **{key:row[key] for key in (*ADJACENT, METRICS[-1])}) for row in tables['per_halo']]
    tables['representatives'] = examples
    arrays = {name:np.stack(fields) for name, fields in example_arrays.items()}
    tables['individual_profiles'] = _individual_profiles(examples, arrays, geometry)

    for name, records in tables.items():
        path = out/f'{name}.csv'
        write_csv(path, records)
        if name in reference:
            carried = [row for row in csv_records(path) if row['model'] in PAST]
            originals = _combine(reference[name], [])
            if carried != originals:
                raise ValueError(f'Existing rows changed at stored precision in {name}')
    write_npz_atomic(out/'representative_maps.npz', **arrays)
    write_json(out/'provenance.json', dict(**identity, metrics=list(METRICS), models=list(MODELS),
               heldout_scored=False, training=False, n_halos=len(audit.halos), n_projections=sum(audit.summary['outer_counts']),
               fold_counts=audit.summary['outer_counts'], forecast_audit=[
                   dict(fold=f['fold'], forecast_receipt_sha256=f['forecast_receipt_sha256'],
                        models={name:f['models'][name] for name in PAST}) for f in audit.summary['folds']],
               simple_function=simple_entries, sample_rule='CDM sum averaged over triplet, ranks floor(n × [0.1,0.5,0.9]), projection 0',
               bootstrap=development.spec['bootstrap'], gaussian=development.spec['gaussian']))


def _profile_intervals(profiles, radii, bootstrap, unit):
    rows = []
    for name, values in profiles.items():
        if name == 'truth' and unit == 'error_pp':
            continue
        avg, lo, hi = bootstrap.interval(values)
        rows.extend(dict(model=name, sigma=sigma, radius_px=float(radius), n_halos=len(values),
                         **{f'mean_{unit}':float(avg[j, k]), f'ci_low_{unit}':float(lo[j, k]),
                            f'ci_high_{unit}':float(hi[j, k])})
                    for j, sigma in enumerate(SIGMAS) for k, radius in enumerate(radii))
    return rows


def _individual_profiles(examples, fields, geometry):
    cdm = geometry.profile(fields['cdm'])
    rows = []
    for name in ('truth', *MODELS):
        profile = geometry.profile(fields[name])
        relative = 100*(profile/cdm[:, None]-1)
        for i, case in enumerate(examples):
            rows.extend(dict(case=case['case'], row=case['row'], model=name, sigma=sigma,
                             radius_px=float(radius), density=float(profile[i, j, k]),
                             response_pp=float(relative[i, j, k]))
                        for j, sigma in enumerate(SIGMAS) for k, radius in enumerate(geometry.centers))
    return rows
