"""Arrange the existing models into a one-seed, five-fold development benchmark."""
import csv
import fcntl
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from .classical import classical_predict, fit_affine, fit_forest, fit_simple, forest_predict
from .data import load_cache, partitions
from .diagnostics import Diagnostics, OBJECTIVES
from .geometry import Geometry
from .io import SIGMAS, digest, read_json, write_csv, write_json
from .metrics import bootstrap, grouped_values
from .models import conditioning_keys
from .neural import load, predict, project_positive, train
from .pipeline import fingerprint
from .screening import code_hashes

ROOT = Path(__file__).resolve().parents[1]
METRICS = (*OBJECTIVES, 'central_bias_pp')
INFERENCE_SUFFIX = {None: '', 'linear': '_tta_linear', 'log': '_tta_log'}
TRAINING_MODULES = ('data.py', 'geometry.py', 'models.py', 'neural.py', 'transforms.py')


def plan(cache, out, matrix, device='cuda', precision='auto', gpu_cache=True,
         classical_only=False, reuse_screen=None):
    out = Path(out)
    _, meta, cohort = load_cache(cache)
    spec = read_json(matrix)
    base = read_json(Path(matrix).parent/spec['base_config'])
    if cohort['redshift'] != 'all' or base['split_seed'] != cohort['split_seed']:
        raise ValueError('Benchmark requires the original all-redshift cohort and split seed')
    if set(np.unique(meta['redshift'])) != {0., .125, .25, .375}:
        raise ValueError('Expected all four BAHAMAS redshifts')
    base.update(max_epochs=spec['epochs'], early_stopping=False, validation_every=1,
                pin_memory=True, profile=True, device=device, precision=precision, gpu_cache=gpu_cache)
    if device == 'cpu':
        base.update(precision='float32', gpu_cache=False)
    cpu = [dict(name='classical', family='classical'), dict(name='random_forest', family='random_forest')]
    if classical_only:
        cpu = cpu[:1]
    jobs = []
    for entries, lane in ((cpu, 'cpu'), ([] if classical_only else spec['neural'], device)):
        for fold in range(5):
            for entry in entries:
                name, family = entry['name'], entry['family']
                config = dict(base, **entry.get('overrides', {}))
                jobs.append(dict(id=len(jobs), name=name, family=family, fold=fold, lane=lane, config=config,
                                 radial_weight=entry.get('radial_weight', 0.)))
    if len({(j['name'], j['fold']) for j in jobs}) != len(jobs) or any(not j['name'].isidentifier() for j in jobs):
        raise ValueError('Duplicate or invalid benchmark model names')
    state = dict(version=1, partition='out_of_fold_development', seed=spec['seed'], cohort=cohort,
                 cohort_hash=digest(Path(cache)/'cohort.npz'), epochs=spec['epochs'],
                 code_hashes=code_hashes(), jobs=jobs, classical_only=classical_only)
    if reuse_screen is not None:
        attach_reuse(cache, state, reuse_screen)
    state['protocol_id'] = fingerprint(state)
    out.mkdir(parents=True, exist_ok=True)
    path = out/'benchmark_plan.json'
    if path.exists():
        if read_json(path) != state:
            raise ValueError('Existing benchmark was planned with different code, settings or data')
        return state
    if any(out.iterdir()):
        raise ValueError('Use an empty directory for a new benchmark')
    write_csv(out/'matrix.csv', [dict(id=j['id'], model=j['name'], fold=j['fold'], lane=j['lane'],
                                     reused='reuse' in j) for j in jobs])
    write_json(path, state)
    return state


def attach_reuse(cache, state, directory):
    directory = Path(directory).resolve()
    screen = read_json(directory/'screen_plan.json')
    if screen['protocol'] != 'improvement' or screen['smoke'] or screen['seed'] != state['seed']:
        raise ValueError('Screening source is not a compatible formal-budget improvement run')
    payload = {k: v for k, v in screen.items() if k != 'protocol_id'}
    if fingerprint(payload) != screen['protocol_id'] or screen['cohort_hash'] != state['cohort_hash']:
        raise ValueError('Screening source protocol or split fingerprint differs')
    compatible_training_hashes(screen['code_hashes'], state['code_hashes'])
    _, meta, _ = load_cache(cache)
    tr, va = partitions(meta, screen['validation_fold'])
    screened = {j['name']: j for j in screen['jobs']}
    for job in state['jobs']:
        if job['family'] != 'unet' or job['fold'] != screen['validation_fold'] or job['name'] not in screened:
            continue
        previous = screened[job['name']]
        stage = directory/'runs'/job['name']/f'epoch_{state["epochs"]:04d}'
        if not (stage/'validation.json').is_file():
            continue
        report = read_json(stage/'validation.json')
        if (previous['config'] != job['config'] or previous['radial_weight'] != job['radial_weight']
                or previous['train_rows'] != meta['row'][tr].tolist() or previous['validation_rows'] != meta['row'][va].tolist()
                or report['protocol_id'] != screen['protocol_id'] or report['partition'] != 'validation'
                or report['experiment'] != job['name'] or report['trained_epochs'] != state['epochs']
                or report['epoch_budget'] != state['epochs']):
            raise ValueError(f'Incompatible screened settings or completed budget for {job["name"]}')
        job['reuse'] = dict(checkpoint=str(stage/'checkpoint.pt'), checkpoint_hash=digest(stage/'checkpoint.pt'),
                            report=str(stage/'validation.json'), report_hash=digest(stage/'validation.json'),
                            protocol_id=screen['protocol_id'])


def compatible_training_hashes(previous, current):
    for name in TRAINING_MODULES:
        if previous.get(name) == current[name]:
            continue
        raise ValueError(f'Screening training source differs for {name}; use a separate benchmark without reuse')


def context(cache, out):
    state = read_json(Path(out)/'benchmark_plan.json')
    fields = {k: v for k, v in state.items() if k != 'protocol_id'}
    if (fingerprint(fields) != state['protocol_id'] or state['code_hashes'] != code_hashes()
            or state['cohort_hash'] != digest(Path(cache)/'cohort.npz')):
        raise ValueError('Benchmark plan, code or cohort changed since planning')
    maps, meta, cohort = load_cache(cache)
    if cohort != state['cohort']:
        raise ValueError('Prepared cohort metadata changed since planning')
    return state, maps, meta


def folder_for(out, job):
    return Path(out)/'jobs'/f'{job["id"]:03d}_{job["name"]}_fold{job["fold"]}'


def completion(out, state, job):
    file = folder_for(out, job)/'complete.json'
    if not file.exists():
        return None
    done = read_json(file)
    if done['protocol_id'] != state['protocol_id'] or done['job'] != job:
        raise ValueError(f'Incompatible completion marker at {file}')
    if not all((file.parent/name).is_file() for name in ('predictions.npz', 'per_map.csv')):
        raise ValueError(f'Completed job is missing an artifact at {file.parent}')
    return done


def pending(cache, out, lane):
    state, _, _ = context(cache, out)
    return [j['id'] for j in state['jobs'] if j['lane'] == lane and completion(out, state, j) is None]


def map_scores(x, y, p, meta, geometry, name, fold):
    diag = Diagnostics(geometry)
    for i in range(len(x)):
        head = dict(model=name, fold=fold, row=int(meta['row'][i]), halo=str(meta['halo'][i]),
                    projection=int(meta['projection'][i]), redshift=float(meta['redshift'][i]),
                    mass=float(meta['mass'][i]))
        for channel, sigma in enumerate(SIGMAS):
            scores = diag.measure(x[i], y[i, channel], p[i, channel], full=False)
            yield dict(**head, sigma=sigma, **{k: scores[k] for k in METRICS})


def run_job(cache, out, job_id):
    state, maps, meta = context(cache, out)
    if not 0 <= job_id < len(state['jobs']):
        raise ValueError('Invalid job ID')
    job = state['jobs'][job_id]
    folder = folder_for(out, job)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'job.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = completion(out, state, job)
        if done is not None:
            return done
        return fit_job(state, maps, meta, job, folder)


def fit_job(state, maps, meta, job, folder):
    tr, va = partitions(meta, job['fold'])
    x, y = maps[va, 0], maps[va, 1:]
    md = {key: values[va] for key, values in meta.items()}
    cfg = job['config']
    geo = Geometry(maps.shape[-2:], cfg['radial_bin_width'])
    family, name = job['family'], job['name']
    work, costs, arrays = {}, {}, {}
    started = time.perf_counter()
    if family == 'classical':
        factories = {
            'identity': lambda: dict(family='identity'),
            'gaussian': lambda: dict(family='gaussian', domain='log10', sigma_pixels=4.),
            'log_affine': lambda: fit_affine(maps, tr),
            'simple_function': lambda: fit_simple(maps, meta, tr, geo),
        }
        for label, factory in factories.items():
            begin = time.perf_counter()
            spec = factory()
            fit_time = time.perf_counter()-begin
            begin = time.perf_counter()
            arrays[label], _ = project_positive(x, classical_predict(spec, x, geo), cfg['positive_ratio_floor'])
            costs[label] = dict(train_seconds=fit_time, inference_seconds=time.perf_counter()-begin)
            work[label] = spec
    elif family == 'random_forest':
        forest, transform, details = fit_forest(maps, tr, geo, cfg, 'log_ratio', state['seed'])
        fit_time = time.perf_counter()-started
        begin = time.perf_counter()
        arrays[name], _ = project_positive(x, forest_predict(forest, x, transform, 'log_ratio', geo),
                                           cfg['positive_ratio_floor'])
        costs[name] = dict(train_seconds=fit_time, inference_seconds=time.perf_counter()-begin)
        work[name] = details
    else:
        device = cfg['device']
        if 'reuse' in job:
            reuse = job['reuse']
            if digest(reuse['checkpoint']) != reuse['checkpoint_hash'] or digest(reuse['report']) != reuse['report_hash']:
                raise ValueError('Reused screening artifacts changed after planning')
            model, transform, saved = load(reuse['checkpoint'], device)
            if (saved['config'] != cfg or saved['seed'] != state['seed'] or saved['family'] != family
                    or saved['kind'] != 'log_ratio' or saved['radial_weight'] != job['radial_weight']
                    or saved['train_rows'] != meta['row'][tr].tolist()
                    or saved['validation_rows'] != meta['row'][va].tolist()):
                raise ValueError('Reused checkpoint does not match planned model and exact fold')
            summary = read_json(reuse['report'])
        else:
            model, transform, summary = train(maps, meta, tr, va, geo, cfg, family, 'log_ratio',
                state['seed'], folder/'training', radial_weight=job['radial_weight'], resumable=True)
        inference_meta = {key: md[key] for key in conditioning_keys(cfg)}
        for mode, suffix in INFERENCE_SUFFIX.items():
            batch = slice(0, cfg['batch_size'])
            predict(model, x[batch], transform, 'log_ratio', geo, cfg, device,
                    {k: v[batch] for k, v in inference_meta.items()}, mode)
            begin = time.perf_counter()
            arrays[name+suffix], _ = predict(model, x, transform, 'log_ratio', geo, cfg, device, inference_meta, mode)
            costs[name+suffix] = dict(train_seconds=summary['seconds'], inference_seconds=time.perf_counter()-begin,
                                     optimizer_steps=summary.get('optimizer_steps'), best_epoch=summary.get('best_epoch'),
                                     parameter_count=summary.get('parameters'), peak_gpu_bytes=summary.get('peak_cuda_bytes'),
                                     reused='reuse' in job)
        work[name] = {k: summary.get(k) for k in ('training_tensor_bytes', 'precision', 'tensor_cache', 'schedule_epochs')}
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        tmp = Path(temp)
        np.savez(tmp/'predictions.npz', row=md['row'], **arrays)
        write_csv(tmp/'per_map.csv', [r for label, pred in arrays.items()
                                      for r in map_scores(x, y, pred, md, geo, label, job['fold'])])
        for file in tmp.iterdir():
            file.replace(folder/file.name)
    done = dict(protocol_id=state['protocol_id'], job=job, validation_rows=md['row'].tolist(), costs=costs, details=work)
    write_json(folder/'complete.json', done)
    return done


def read_fold_arrays(out, jobs, drop_tta=False):
    predictions, rows = {}, None
    for job in jobs:
        with np.load(folder_for(out, job)/'predictions.npz', allow_pickle=False) as data:
            if rows is None:
                rows = data['row']
            if not np.array_equal(rows, data['row']):
                raise ValueError('Fold archives have different row ordering')
            for name in data.files:
                if name == 'row' or drop_tta and '_tta_' in name:
                    continue
                if name in predictions:
                    raise ValueError(f'Duplicate model {name} in fold')
                predictions[name] = data[name]
    return rows, predictions


def read_records(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        for r in csv.DictReader(stream):
            for k in METRICS:
                r[k] = float(r[k]) if r[k] else None
            for k in ('sigma', 'redshift', 'mass'):
                r[k] = float(r[k])
            for k in ('fold', 'row', 'projection'):
                r[k] = int(r[k])
            yield r


def summarize_records(records):
    result = []
    for name in sorted({r['model'] for r in records}):
        subset = [r for r in records if r['model'] == name]
        for dimension, levels in (('overall', [None]), ('fold', sorted({r['fold'] for r in subset})),
                                 ('redshift', sorted({r['redshift'] for r in subset})), ('sigma', SIGMAS)):
            for level in levels:
                data = subset if level is None else [r for r in subset if r[dimension] == level]
                for metric in METRICS:
                    values = list(grouped_values(data, metric).values())
                    result.append(dict(model=name, stratum=dimension, group=level, metric=metric,
                                       mean=float(np.mean(values)) if values else None, halos=len(values)))
    return result


def halo_records(records):
    groups = {}
    for r in records:
        for sigma in (r['sigma'], 'all'):
            groups.setdefault((r['model'], r['fold'], r['halo'], r['redshift'], sigma), []).append(r)
    for (model, fold, halo, z, sigma), data in sorted(groups.items(), key=lambda item: str(item[0])):
        values = {m: [r[m] for r in data if r[m] is not None] for m in METRICS}
        yield dict(model=model, fold=fold, halo=halo, redshift=z, sigma=sigma,
                   **{m: float(np.mean(v)) if v else None for m, v in values.items()})


def paired_records(halos, references):
    models = sorted({r['model'] for r in halos})
    for sigma in ('all', *SIGMAS):
        by_model = {model: [r for r in halos if r['model'] == model and r['sigma'] == sigma]
                    for model in models}
        for metric in METRICS:
            values = {m: {r['halo']: r[metric] for r in rs if r[metric] is not None} for m, rs in by_model.items()}
            for reference in references:
                if reference not in values:
                    continue
                for model in models:
                    if model == reference:
                        continue
                    paired = sorted(values[model].keys() & values[reference].keys())
                    if paired:
                        mean, low, high = bootstrap([values[model][h]-values[reference][h] for h in paired])
                        yield dict(model=model, reference=reference, sigma=sigma, metric=metric,
                                   mean_difference=mean, low_95=low, high_95=high, paired_halos=len(paired))


def write_benchmark_tables(out, records, costs, references=('reference', 'identity')):
    out.mkdir(parents=True, exist_ok=True)
    summary = summarize_records(records)
    halos = list(halo_records(records))
    paired = list(paired_records(halos, references))
    write_csv(out/'summary.csv', summary)
    write_csv(out/'per_halo.csv', halos)
    if paired:
        write_csv(out/'paired.csv', paired)
    if costs:
        write_csv(out/'costs.csv', costs)
    fold = [r for r in summary if r['stratum'] == 'fold' and r['mean'] is not None]
    variability = []
    for model, metric in sorted({(r['model'], r['metric']) for r in fold}):
        values = [r['mean'] for r in fold if (r['model'], r['metric']) == (model, metric)]
        variability.append(dict(model=model, metric=metric, n_folds=len(values), fold_mean=float(np.mean(values)),
                                fold_sd=float(np.std(values, ddof=1)) if len(values) > 1 else None))
    if variability:
        write_csv(out/'fold_variability.csv', variability)


def aggregate(cache, out, data=None):
    from .forensics import run as forensics
    from .inference import crossfit
    from .research_report import build

    out = Path(out)
    state, maps, meta = context(cache, out)
    with (out/'aggregate.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return aggregate_completed(cache, out, data, state, maps, meta, forensics, crossfit, build)


def aggregate_completed(cache, out, data, state, maps, meta, forensics, crossfit, build):
    final = out/'results'
    if final.exists():
        if read_json(final/'benchmark_provenance.json')['protocol_id'] != state['protocol_id']:
            raise ValueError('An incompatible results directory already exists')
        return final
    done = [completion(out, state, j) for j in state['jobs']]
    missing = [j['id'] for j, d in zip(state['jobs'], done) if d is None]
    if missing:
        raise ValueError(f'Pending benchmark jobs: {missing}')
    records, costs = [], []
    for job, result in zip(state['jobs'], done):
        _, va = partitions(meta, job['fold'])
        expected = {(int(row), sigma) for row in meta['row'][va] for sigma in SIGMAS}
        rows = list(read_records(folder_for(out, job)/'per_map.csv'))
        for model, cost in result['costs'].items():
            observed = [(r['row'], r['sigma']) for r in rows if r['model'] == model]
            if set(observed) != expected or len(observed) != len(expected):
                raise ValueError(f'Missing or duplicate validation metrics in job {job["id"]}')
            costs.append(dict(model=model, fold=job['fold'], **cost))
        if result['validation_rows'] != meta['row'][va].tolist() or any(r['fold'] != job['fold'] for r in rows):
            raise ValueError(f'Job {job["id"]} has incorrect validation rows')
        records.extend(rows)
    with tempfile.TemporaryDirectory(dir=out, prefix='.aggregate-') as temp:
        results = Path(temp)/'results'
        baseline = results/'stage_01_baselines'
        base_records = [r for r in records if '_tta_' not in r['model']]
        write_benchmark_tables(baseline, base_records, [c for c in costs if '_tta_' not in c['model']])
        write_json(results/'benchmark_provenance.json', dict(
            protocol_id=state['protocol_id'], cohort=state['cohort'], code_hashes=state['code_hashes'],
            epochs=state['epochs'], seed=state['seed'], scope='out_of_fold_development',
            classical_only=state['classical_only'], heldout_scored=False, jobs=state['jobs'],
            uncertainty='Paired halo percentile intervals conditional on the fitted fold models. '
                        'Fold SD is descriptive. One seed does not estimate seed variance.'))
        if not state['classical_only']:
            neural = {j['name'] for j in state['jobs'] if j['family'] in ('cnn', 'unet')}
            if neural:
                inference = results/'stage_04_inference'
                records_neural = [r for r in records if r['model'].split('_tta_')[0] in neural]
                write_benchmark_tables(inference, records_neural,
                    [c for c in costs if c['model'].split('_tta_')[0] in neural], references=tuple(sorted(neural)))
                write_json(inference/'provenance.json', dict(scope='out_of_fold_development',
                    selection='All prespecified TTA rules shown. No TTA rule selected here.', heldout_scored=False))

                def load_fold(fold, names=None):
                    return read_fold_arrays(out, [j for j in state['jobs'] if j['fold'] == fold
                                            and (names is None or j['name'] in names)], drop_tta=True)

                if 'reference' in neural:
                    indices, predictions = [], []
                    for fold in range(5):
                        _, va = partitions(meta, fold)
                        ordered, p = load_fold(fold, {'reference'})
                        if not np.array_equal(ordered, meta['row'][va]):
                            raise ValueError('Reference archive differs from validated development rows')
                        indices.append(va)
                        predictions.append(p['reference'])
                    forensics(cache, np.concatenate(indices), np.concatenate(predictions), results, 'reference',
                              dict(benchmark_protocol=state['protocol_id']), source=data,
                              label='five_fold_out_of_fold_development')
                if {'cnn', 'reference'} <= neural and any(j['family'] == 'random_forest' for j in state['jobs']):
                    crossfit(maps, meta, lambda fold: load_fold(fold, {'cnn', 'reference', 'random_forest'}),
                             inference/'ensembles')
        build(results)
        results.rename(final)
    return final
