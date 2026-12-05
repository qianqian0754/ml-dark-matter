"""Single-fold controlled screening and the fixed historical z=0 expansion comparison."""
import csv
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
import torch

from .classical import fit_forest, forest_predict
from .data import load_cache, partitions, training_views
from .diagnostics import IDENTIFIERS, OBJECTIVES, save_predictions, validation_metrics
from .geometry import Geometry
from .io import digest, read_json, write_csv, write_json
from .models import conditioning_keys
from .neural import load, predict, project_positive, seed_all, train
from .pipeline import fingerprint

ROOT = Path(__file__).resolve().parents[1]


def historical_folds(meta, cohort, manifest=ROOT/'protocol/z0_manifest.csv', summary=ROOT/'protocol/z0_cohort.json'):
    old = read_json(summary)
    if old['redshift'] != 0 or cohort['source_sha256'] != old['source_sha256']:
        raise ValueError('Historical manifest requires the original z=0 source checksum')
    z0 = np.flatnonzero(meta['redshift'] == 0)
    with Path(manifest).open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    by_row = {int(r['row']): r for r in rows}
    if len(by_row) != len(rows) or set(by_row) != set(meta['row'][z0]):
        raise ValueError('Historical z=0 manifest disagrees with cache source rows')
    folds = np.full(len(meta['row']), -2, dtype=np.int16)
    for ix in z0:
        rec = by_row[meta['row'][ix]]
        if (rec['halo'] != meta['match_id'][ix] or int(rec['projection']) != meta['projection'][ix]
                or float(rec['mass']) != meta['mass'][ix]):
            raise ValueError('Historical halo, projection or mass disagrees with the cache')
        folds[ix] = int(rec['fold'])
    _, first = np.unique(meta['halo'][z0], return_index=True)
    observed = {str(f): int(np.sum(folds[z0[first]] == f)) for f in range(-1, 5)}
    expected = {'-1': old['test_halos'], **old['fold_halos']}
    if observed != expected or any(len(set(folds[meta['halo'] == h])) != 1 for h in set(meta['halo'][z0])):
        raise ValueError('Historical manifest fails group/count validation')
    return folds


def verify_cache(cache, historical=False):
    maps, meta, cohort = load_cache(cache)
    records = []
    for z in np.unique(meta['redshift']):
        for fold in (-1, 0, 1, 2, 3, 4):
            mask = (meta['redshift'] == z) & (meta['fold'] == fold)
            records.append(dict(redshift=float(z), fold=fold, maps=int(mask.sum()), halos=len(set(meta['halo'][mask]))))
    for start in range(0, len(maps), 32):
        values = maps[start:start+32]
        if not np.isfinite(values).all() or not (values > 0).all():
            raise ValueError('Cache contains nonfinite or nonpositive maps')
    train_ix, _ = partitions(meta, 0)
    result = dict(source_sha256=cohort['source_sha256'], shape=list(maps.shape), dtype=str(maps.dtype), splits=records,
                  fold0_transformed_tensor_bytes={str(c): len(train_ix)*(c+3)*maps.shape[-2]*maps.shape[-1]*4
                                                  for c in (2, 4)})
    if historical:
        old = historical_folds(meta, cohort)
        result['historical_test_maps_by_current_fold'] = {
            str(f): int(np.sum((old == -1) & (meta['fold'] == f))) for f in range(-1, 5)}
    return result


def code_hashes():
    return {path.name: digest(path) for path in sorted(Path(__file__).parent.glob('*.py'))}


def screen_plan(cache, out, matrix, protocol='improvement', device='cuda', precision='float32',
                gpu_cache=False, smoke=False, validation_every=1, profile=True, full_cache_smoke=False):
    out = Path(out)
    matrix = Path(matrix)
    spec = read_json(matrix)
    base = read_json(matrix.parent/spec['base_config'])
    _, meta, cohort = load_cache(cache)
    if cohort['redshift'] != 'all' or cohort['split_seed'] != base['split_seed']:
        raise ValueError('Screening requires the configured all-redshift cache and split seed')
    fold = spec['validation_fold']
    if full_cache_smoke and not smoke:
        raise ValueError('--full-cache-smoke requires --smoke')
    if validation_every < 1 or (not smoke and spec['screening_epochs'] % validation_every):
        raise ValueError('Validation frequency must divide the screening epoch budget')
    base.update(device=device, precision=precision, gpu_cache=gpu_cache, pin_memory=True, profile=profile,
                early_stopping=False, validation_every=validation_every)
    tr, va = partitions(meta, fold)
    heldout = np.flatnonzero(meta['fold'] < 0)
    historical = None
    if protocol == 'expansion':
        historical = historical_folds(meta, cohort)
        va = np.flatnonzero(historical == fold)
        heldout = np.flatnonzero(historical == -1)
        tr = np.flatnonzero(historical >= 0)
        tr = tr[historical[tr] != fold]
        high_z = np.flatnonzero((meta['redshift'] != 0) & (meta['fold'] >= 0))
        experiments = [dict(name='z0_only', radial_weight=0., overrides={}),
                       dict(name='all_redshifts', radial_weight=0., overrides={})]
    else:
        experiments = [*spec['experiments'], spec['followup']]
    jobs = []
    for job_id, entry in enumerate(experiments):
        train_ix = np.sort(np.r_[tr, high_z]) if protocol == 'expansion' and job_id == 1 else tr
        validation_ix = va
        if smoke:
            if not full_cache_smoke:
                train_ix = train_ix[np.isin(meta['halo'][train_ix], np.unique(meta['halo'][train_ix])[:4])]
            validation_ix = va[np.isin(meta['halo'][va], np.unique(meta['halo'][va])[:2])]
        scopes = [set(meta['halo'][ix]) for ix in (train_ix, validation_ix, heldout)]
        if any(scopes[i] & scopes[j] for i, j in ((0, 1), (0, 2), (1, 2))):
            raise ValueError('Screening partitions share a halo')
        config = dict(base, **entry['overrides'])
        if protocol == 'expansion' and not smoke:
            config['max_views_per_epoch'] = len(training_views(len(tr), base)[0])
        if smoke:
            config.update(max_epochs=2, validation_every=1)
            if full_cache_smoke:
                config['max_batches_per_epoch'] = 4
        jobs.append(dict(job_id=job_id, name=entry['name'], radial_weight=entry['radial_weight'],
                         config=config, train_rows=meta['row'][train_ix].tolist(),
                         validation_rows=meta['row'][validation_ix].tolist()))
    if len({j['name'] for j in jobs}) != len(jobs) or any(not j['name'].isidentifier() for j in jobs):
        raise ValueError('Experiment names must be unique identifiers')
    plan = dict(version=spec['version'], protocol=protocol, validation_fold=fold, seed=spec['seed'],
                screening_epochs=2 if smoke else spec['screening_epochs'],
                smoke=smoke, source_sha256=cohort['source_sha256'],
                cohort_hash=digest(Path(cache)/'cohort.npz'), code_hashes=code_hashes(),
                heldout_rows=meta['row'][heldout].tolist(), jobs=jobs)
    if historical is not None:
        plan['historical_test_in_default_folds'] = {
            str(f): int(np.sum((historical == -1) & (meta['fold'] == f))) for f in range(-1, 5)}
    plan['protocol_id'] = fingerprint(plan)
    out.mkdir(parents=True, exist_ok=True)
    path = out/'screen_plan.json'
    if path.exists():
        if read_json(path) != plan:
            raise ValueError('Existing output belongs to another protocol; choose a new directory')
        return plan
    if any(out.iterdir()):
        raise ValueError('Choose an empty output directory for a new screening plan')
    write_json(path, plan)
    scopes = [('heldout', plan['heldout_rows'])]
    for job in jobs:
        scopes.extend([(job['name']+'/training', job['train_rows']), (job['name']+'/validation', job['validation_rows'])])
    write_csv(out/'partitions.csv', [dict(scope=scope, row=row) for scope, rows in scopes for row in rows])
    write_csv(out/'matrix.csv', [dict(job=j['job_id'], experiment=j['name'], training_maps=len(j['train_rows']),
        validation_maps=len(j['validation_rows']), radial_weight=j['radial_weight'],
        core_weight=j['config'].get('core_weight', 1), redshift=j['config'].get('condition_redshift', False),
        cdm_mass=j['config'].get('condition_mass', False), widths=j['config']['unet_widths']) for j in jobs])
    return plan


def screen_context(cache, out):
    plan = read_json(Path(out)/'screen_plan.json')
    payload = {k: v for k, v in plan.items() if k != 'protocol_id'}
    if fingerprint(payload) != plan['protocol_id'] or plan['cohort_hash'] != digest(Path(cache)/'cohort.npz'):
        raise ValueError('Screening plan or cohort has changed')
    if code_hashes() != plan['code_hashes']:
        raise ValueError('Code changed after screening was planned; create a new run directory')
    maps, meta, cohort = load_cache(cache)
    if cohort['source_sha256'] != plan['source_sha256']:
        raise ValueError('Cache source differs from the screening plan')
    row_index = {r: i for i, r in enumerate(meta['row'])}
    return plan, maps, meta, row_index


def run_screen(cache, out, job_id, until=None):
    import fcntl

    out = Path(out)
    plan, maps, meta, row_index = screen_context(cache, out)
    if not 0 <= job_id < len(plan['jobs']):
        raise ValueError('Experiment index is outside the screening matrix')
    job = plan['jobs'][job_id]
    config = job['config']
    stop = plan['screening_epochs'] if until is None else until
    if not plan['screening_epochs'] <= stop <= config['max_epochs']:
        raise ValueError('Requested stop is outside the planned training budget')
    folder = out/'runs'/job['name']
    folder.mkdir(parents=True, exist_ok=True)
    stage = folder/f'epoch_{stop:04d}'
    with (folder/'job.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'{job["name"]} is already running') from exc
        if stage.exists():
            return read_json(stage/'validation.json')
        previous = folder/'training'/'latest.pt'
        if previous.exists():
            state = torch.load(previous, map_location='cpu', weights_only=True)
            if state['progress'][-1][-1]['epoch'] > stop:
                raise ValueError('Continuation passed this epoch without a saved screening stage')
            del state
        tr = np.asarray([row_index[r] for r in job['train_rows']])
        va = np.asarray([row_index[r] for r in job['validation_rows']])
        geo = Geometry(maps.shape[-2:], config['radial_bin_width'])
        model, transform, run = train(maps, meta, tr, va, geo, config, 'unet', 'log_ratio',
                                      plan['seed'], folder/'training', radial_weight=job['radial_weight'],
                                      stop_epoch=stop, resumable=True)
        x, y = maps[va, 0], maps[va, 1:]
        md = {k: meta[k][va] for k in IDENTIFIERS}
        begin = time.perf_counter()
        prediction, _ = predict(model, x, transform, 'log_ratio', geo, config, run['device'], md)
        inference = time.perf_counter()-begin
        report = dict(protocol_id=plan['protocol_id'], partition='validation', experiment=job['name'],
                      epoch_budget=stop, inference_seconds=inference, **run,
                      **validation_metrics(x, y, prediction, md, geo))
        with tempfile.TemporaryDirectory(dir=folder, prefix='.validation-') as workspace:
            temporary = Path(workspace)/'stage'
            temporary.mkdir()
            for name in ('checkpoint.pt', 'history.json', 'run.json'):
                shutil.copy2(folder/'training'/name, temporary/name)
            save_predictions(temporary/'predictions.npz', maps, meta, va,
                             {'unet': prediction}, protocol_id=plan['protocol_id'])
            write_json(temporary/'validation.json', report)
            write_csv(temporary/'validation_by_stratum.csv', report['strata'])
            temporary.rename(stage)
        return report


def pareto(records):
    complete = [r for r in records if all(r['overall'][metric] is not None for metric in OBJECTIVES)]
    points = np.asarray([[r['overall'][metric]*direction for metric, direction in OBJECTIVES.items()]
                         for r in complete])
    return [r['experiment'] for r, point in zip(complete, points)
            if not np.any(np.all(points >= point, axis=1) & np.any(points > point, axis=1))]


def compare(out, destination, epoch=None, wider=False):
    out, destination = Path(out), Path(destination)
    plan = read_json(out/'screen_plan.json')
    stop = plan['screening_epochs'] if epoch is None else epoch
    jobs = plan['jobs'] if wider else plan['jobs'][:4]
    stages = [out/'runs'/j['name']/f'epoch_{stop:04d}' for j in jobs]
    reports = [read_json(stage/'validation.json') for stage in stages]
    for job, report in zip(jobs, reports):
        if (report['protocol_id'] != plan['protocol_id'] or report['partition'] != 'validation'
                or report['experiment'] != job['name'] or report['trained_epochs'] != stop):
            raise ValueError('Screening report disagrees with the requested protocol or budget')
    validation = [j['validation_rows'] for j in jobs]
    if any(rows != validation[0] for rows in validation[1:]):
        raise ValueError('Validation populations differ')
    frontier = pareto(reports)
    destination.mkdir(parents=True, exist_ok=False)
    costs = ('parameters', 'optimizer_steps', 'seconds', 'inference_seconds', 'training_tensor_bytes',
             'mean_training_samples_per_second', 'validation_seconds', 'peak_cuda_bytes', 'precision', 'tensor_cache')
    write_csv(destination/'comparison.csv', [dict(experiment=r['experiment'],
        **{k:r.get(k) for k in costs}, **r['overall'], pareto_efficient=(
            r['experiment'] in frontier if all(r['overall'][m] is not None for m in OBJECTIVES) else None)) for r in reports])
    write_csv(destination/'comparison_by_stratum.csv', [dict(experiment=r['experiment'], **s)
                                                        for r in reports for s in r['strata']])
    write_json(destination/'comparison.json', dict(protocol_id=plan['protocol_id'], partition='validation',
        screening_smoke=plan['smoke'], epoch_budget=stop, objectives=OBJECTIVES, pareto_efficient=frontier,
        undefined_objectives={r['experiment']: [m for m in OBJECTIVES if r['overall'][m] is None] for r in reports},
        reconstruction_degradation_tolerance=None, reports=reports))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    for job, stage in zip(jobs, stages):
        history = read_json(stage/'history.json')
        for ax, field in zip(axes, ('unweighted_pixel_loss', 'validation_score')):
            values = [(h['epoch'], h[field]) for h in history if h[field] is not None]
            ax.plot(*zip(*values), marker='.', label=job['name'])
    axes[0].set(xlabel='Epoch', ylabel='Unweighted training L1 (encoded target)')
    axes[1].set(xlabel='Epoch', ylabel='Validation log10 MAE (dex)')
    axes[1].legend()
    fig.savefig(destination/'training_curves.png', dpi=140)
    plt.close(fig)


def evaluate_expansion(cache, out, destination, epoch=None):
    """Score the fixed historical cohort once after the prespecified epoch has been chosen."""
    import fcntl

    out, destination = Path(out), Path(destination)
    plan, maps, meta, row_index = screen_context(cache, out)
    if plan['protocol'] != 'expansion' or plan['smoke']:
        raise ValueError('Historical test evaluation requires a full expansion plan')
    epoch = plan['screening_epochs'] if epoch is None else epoch
    checkpoints = {}
    for job in plan['jobs']:
        stage = out/'runs'/job['name']/f'epoch_{epoch:04d}'
        report = read_json(stage/'validation.json')
        if report['protocol_id'] != plan['protocol_id'] or report['trained_epochs'] != epoch:
            raise ValueError('Both expansion candidates must finish the same planned budget')
        checkpoints[job['name']] = stage/'checkpoint.pt'
    loaded = {}
    for job in plan['jobs']:
        model, transform, saved = load(checkpoints[job['name']])
        if (saved['train_rows'] != job['train_rows'] or saved['validation_rows'] != job['validation_rows']
                or saved['config'] != job['config'] or saved['epoch'] > epoch):
            raise ValueError('Expansion checkpoint disagrees with the locked experiment')
        loaded[job['name']] = (model, transform, saved)
    torch.set_num_threads(plan['jobs'][0]['config']['threads'])
    selection = dict(protocol_id=plan['protocol_id'], epoch_budget=epoch, destination=str(destination.resolve()),
                     checkpoints={k: digest(p) for k, p in checkpoints.items()})
    lock_path = out/'expansion_test_lock.json'
    with (out/'expansion_test.guard').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if lock_path.exists() and read_json(lock_path) != selection:
            raise ValueError('Historical test is already locked to another checkpoint pair, epoch or destination')
        if destination.exists():
            raise FileExistsError(f'Evaluation destination already exists: {destination}')
        write_json(lock_path, selection)
        destination.parent.mkdir(parents=True, exist_ok=True)
        ix = np.asarray([row_index[r] for r in plan['heldout_rows']])
        x, y = maps[ix, 0], maps[ix, 1:]
        md = {k: meta[k][ix] for k in IDENTIFIERS}
        predictions = {}
        reports = []
        for name, (model, transform, saved) in loaded.items():
            geo = Geometry(maps.shape[-2:], saved['config']['radial_bin_width'])
            predictions[name], _ = predict(model, x, transform, saved['kind'], geo, saved['config'], metadata=md)
            reports.append(dict(experiment=name, **validation_metrics(x, y, predictions[name], md, geo)))
        with tempfile.TemporaryDirectory(dir=destination.parent, prefix='.expansion-') as workspace:
            temporary = Path(workspace)/'test'
            temporary.mkdir()
            save_predictions(temporary/'predictions.npz', maps, meta, ix, predictions, 'test', plan['protocol_id'])
            write_csv(temporary/'test_comparison.csv', [dict(experiment=r['experiment'], **r['overall']) for r in reports])
            write_json(temporary/'test_comparison.json', dict(partition='test', protocol_id=plan['protocol_id'],
                epoch_budget=epoch, historical_z0=True, reports=reports))
            temporary.rename(destination)


def export_validation(cache, out, fold, checkpoints, device='cpu', fit_rf_config=None,
                      rf_seed=433, tta=()):
    maps, meta, cohort = load_cache(cache)
    tr, va = partitions(meta, fold)
    x, y = maps[va, 0], maps[va, 1:]
    md = {k: meta[k][va] for k in IDENTIFIERS}
    predictions = {'identity': np.broadcast_to(x[:, None], y.shape)}
    geometry = None
    results = {}
    for checkpoint in checkpoints:
        model, transform, saved = load(checkpoint, device)
        if (saved['train_rows'] != meta['row'][tr].tolist() or saved['validation_rows'] != meta['row'][va].tolist()
                or saved['config']['redshift'] != cohort['redshift']
                or saved['config']['split_seed'] != cohort['split_seed']):
            raise ValueError(f'Checkpoint {checkpoint} does not match the validation split')
        config = saved['config']
        seed_all(saved['seed'], config['threads'])
        geo = Geometry(maps.shape[-2:], config['radial_bin_width'])
        if geometry is not None and not np.array_equal(geometry.edges, geo.edges):
            raise ValueError('Checkpoints use different radial bins')
        geometry = geo
        for average in (None, *tta):
            name = saved['family'] if average is None else f'{saved["family"]}_tta_{average}'
            if name in predictions:
                raise ValueError('Provide at most one checkpoint per family')
            warmup = slice(0, config['batch_size'])
            predict(model, x[warmup], transform, saved['kind'], geo, config, device,
                    {k: v[warmup] for k, v in md.items()}, average)
            started = time.perf_counter()
            p, _ = predict(model, x, transform, saved['kind'], geo, config, device,
                           md, average)
            elapsed = time.perf_counter() - started
            predictions[name] = p
            results[name] = dict(inference_seconds=elapsed, **validation_metrics(x, y, p, md, geo))
    if fit_rf_config is not None:
        config = read_json(fit_rf_config)
        if config['redshift'] != cohort['redshift'] or config['split_seed'] != cohort['split_seed']:
            raise ValueError('RF config and cohort disagree')
        geo = Geometry(maps.shape[-2:], config['radial_bin_width'])
        if geometry is not None and not np.array_equal(geometry.edges, geo.edges):
            raise ValueError('RF and neural checkpoints use different radial bins')
        geometry = geo
        forest, transform, details = fit_forest(maps, tr, geo, config, 'log_ratio', rf_seed)
        started = time.perf_counter()
        p, _ = project_positive(x, forest_predict(forest, x, transform, 'log_ratio', geo),
                                config['positive_ratio_floor'])
        elapsed = time.perf_counter()-started
        predictions['random_forest'] = p
        results['random_forest'] = dict(inference_seconds=elapsed, fit=details, **validation_metrics(x, y, p, md, geo))
    if geometry is None:
        geometry = Geometry(maps.shape[-2:])
    results['identity'] = validation_metrics(x, y, predictions['identity'], md, geometry)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    archive_id = fingerprint(dict(cohort_hash=digest(Path(cache)/'cohort.npz'), fold=fold,
                       checkpoints=[digest(p) for p in checkpoints],
                       rf_config=digest(fit_rf_config) if fit_rf_config else None, rf_seed=rf_seed, tta=tta))
    save_predictions(out/'predictions.npz', maps, meta, va, predictions, protocol_id=archive_id)
    write_json(out/'validation.json', dict(partition='validation', fold=fold, archive_id=archive_id,
        geometry=geometry.describe(), results=results))
    write_csv(out/'validation.csv', [dict(model=k, inference_seconds=v.get('inference_seconds'), **v['overall'])
                                     for k, v in results.items()])
