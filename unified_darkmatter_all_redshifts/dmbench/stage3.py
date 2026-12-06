"""Plan, run, and replay the four matched Stage 3 architecture experiments."""
import fcntl
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from .architectures import FAMILIES, component_names
from .benchmark import completion, context as benchmark_context, folder_for, map_scores
from .data import load_cache, partitions
from .geometry import Geometry
from .io import digest, read_json, write_csv, write_json
from .models import conditioning_keys
from .neural import load, predict, seed_all, train
from .pipeline import fingerprint
from .screening import code_hashes

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MATRIX = ROOT/'configs/stage3_v1.json'


def plan(cache, out, matrix=DEFAULT_MATRIX, device='cuda', smoke=False):
    out, matrix = Path(out), Path(matrix)
    maps, meta, cohort = load_cache(cache)
    spec = read_json(matrix)
    baseline = read_json(matrix.parent/spec['baseline_matrix'])
    base = read_json(matrix.parent/baseline['base_config'])
    if (cohort['redshift'] != 'all' or cohort['split_seed'] != base['split_seed']
            or set(np.unique(meta['redshift'])) != {0., .125, .25, .375}):
        raise ValueError('Stage 3 requires the original four-redshift split')
    if spec['experiments'] != dict(zip(('e1', 'e2', 'e3', 'e4'), FAMILIES)):
        raise ValueError('Stage 3 requires the four fixed experiments')
    if len(spec['widths']) != 3 or any(w < 2 for w in spec['widths']):
        raise ValueError('Stage 3 needs three valid backbone widths')
    if min(spec['component_loss_weight'], spec['correction_metrics_every']) <= 0:
        raise ValueError('The auxiliary loss and correction diagnostic frequency must be positive')
    base.update(device=device, precision='auto' if device == 'cuda' else 'float32', gpu_cache=device == 'cuda',
                max_epochs=baseline['epochs'], early_stopping=False, validation_every=1, pin_memory=True, profile=True)
    jobs = []
    for fold in ([0] if smoke else range(5)):
        for name, family in spec['experiments'].items():
            derived = name in ('e2', 'e4')
            cfg = dict(base, stage3_shape=list(maps.shape[-2:]), stage3_widths=spec['widths'],
                       radius_input=True, stage3_features=derived, condition_mass=derived, condition_redshift=derived,
                       stage3_component_weight=spec['component_loss_weight'],
                       stage3_correction_every=spec['correction_metrics_every'])
            if smoke:
                cfg['max_batches_per_epoch'] = 4
            jobs.append(dict(id=len(jobs), name=name, family=family, fold=fold, config=cfg, lane=device))
    state = dict(version=1, partition='out_of_fold_development', stage='architecture_v1', smoke=smoke,
                 seed=baseline['seed'], epochs=baseline['epochs'], cohort=cohort,
                 cohort_hash=digest(Path(cache)/'cohort.npz'), code_hashes=code_hashes(), jobs=jobs,
                 baseline_config=base, baseline_candidates=baseline['neural'])
    state['protocol_id'] = fingerprint(state)
    out.mkdir(parents=True, exist_ok=True)
    path = out/'benchmark_plan.json'
    if path.is_file():
        if read_json(path) != state:
            raise ValueError('Use a new directory for a different Stage 3 experiment')
        return state
    if any(out.iterdir()):
        raise ValueError('Plan Stage 3 in an empty directory')
    write_csv(out/'matrix.csv', [dict(job=j['id'], model=j['name'], architecture=j['family'], fold=j['fold']) for j in jobs])
    write_json(path, state)
    return state


def context(cache, out):
    state, maps, meta = benchmark_context(cache, out)
    if state.get('stage') != 'architecture_v1':
        raise ValueError('Expected a Stage 3 plan in this directory')
    return state, maps, meta


def pending(cache, out, expected=None, require_cuda=False):
    state, _, _ = context(cache, out)
    if expected is not None and state['smoke'] != (expected == 'smoke'):
        raise ValueError(f'Expected a {expected} Stage 3 plan')
    if require_cuda and state['baseline_config']['device'] != 'cuda':
        raise ValueError('Kuma GPU jobs require a Stage 3 CUDA plan')
    return [j['id'] for j in state['jobs'] if completion(out, state, j) is None]


def validation_subset(meta, validation):
    # One complete halo at each available redshift. The smoke fit still caches all training rows.
    return np.sort(np.concatenate([
        ix[meta['halo'][ix] == meta['halo'][ix[0]]]
        for z in np.unique(meta['redshift'][validation])
        for ix in [validation[meta['redshift'][validation] == z]]
    ]))


def model_metadata(meta, indices, config):
    return {k: meta[k][indices] for k in conditioning_keys(config)}


def timed_prediction(model, transform, x, geo, cfg, md, tta=None, components=None):
    warm = slice(0, cfg['batch_size'])
    predict(model, x[warm], transform, 'log_ratio', geo, cfg, cfg['device'], {k: v[warm] for k, v in md.items()}, tta)
    start = time.perf_counter()
    estimate, _ = predict(model, x, transform, 'log_ratio', geo, cfg, cfg['device'], md, tta,
                          component_batches=components)
    return estimate, time.perf_counter()-start


def run_job(cache, out, job_id):
    state, maps, meta = context(cache, out)
    if not 0 <= job_id < len(state['jobs']):
        raise ValueError('Unknown Stage 3 task')
    job = state['jobs'][job_id]
    folder = folder_for(out, job)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'job.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = completion(out, state, job)
        if done is not None:
            return done
        cfg = job['config']
        tr, va = partitions(meta, job['fold'])
        if state['smoke']:
            va = validation_subset(meta, va)
        geo = Geometry(maps.shape[-2:], cfg['radial_bin_width'])
        model, transform, costs = train(maps, meta, tr, va, geo, cfg, job['family'], 'log_ratio',
                                      state['seed'], folder/'training', stop_epoch=1 if state['smoke'] else None,
                                      resumable=True)
        if cfg['device'] == 'cuda' and costs['precision'] != 'torch.bfloat16':
            raise RuntimeError('Stage 3 on Kuma requires native BF16 training')
        x, y = maps[va, 0], maps[va, 1:]
        md = {k: v[va] for k, v in meta.items()}
        batches = [] if component_names(job['family']) else None
        # Timing the same inference path for every experiment, independently of archive gathering.
        estimate, duration = timed_prediction(model, transform, x, geo, cfg, model_metadata(meta, va, cfg))
        if batches is not None:
            predict(model, x, transform, 'log_ratio', geo, cfg, cfg['device'], model_metadata(meta, va, cfg),
                    component_batches=batches)
        costs.update(inference_seconds=duration, validation_maps=len(x), inference_precision='float32',
                     gpu=torch.cuda.get_device_name() if cfg['device'] == 'cuda' else None,
                     torch_version=str(torch.__version__))
        with tempfile.TemporaryDirectory(dir=folder) as work:
            dest = Path(work)
            arrays = {'row': md['row'], job['name']: estimate}
            if batches is not None:
                for name, band in zip(component_names(job['family']), np.concatenate(batches).swapaxes(0, 1)):
                    arrays[f'head_{name}'] = band*transform.std
            np.savez(dest/'predictions.npz', **arrays)
            write_csv(dest/'per_map.csv', list(map_scores(x, y, estimate, md, geo, job['name'], job['fold'])))
            for path in dest.iterdir():
                path.replace(folder/path.name)
        done = dict(protocol_id=state['protocol_id'], job=job, validation_rows=md['row'].tolist(), costs=costs,
                    checkpoint_sha256=digest(folder/'training/checkpoint.pt'))
        write_json(folder/'complete.json', done)
        return done


def evaluate_tta(cache, out, name, dest):
    """An independent inference experiment on completed Stage 3 checkpoints."""
    state, maps, meta = context(cache, out)
    jobs = [j for j in state['jobs'] if j['name'] == name]
    if state['smoke'] or len(jobs) != 5:
        raise ValueError('TTA requires five trained architecture folds')
    saved_jobs = [completion(out, state, j) for j in jobs]
    if not all(saved_jobs):
        raise ValueError('Complete all five standard-inference jobs for this model first')
    from .stage3_report import overall_table, paired_tables, summarize
    from .research_report import table

    costs, records = [], []
    for job, done in zip(jobs, saved_jobs):
        cfg = job['config']
        fold = job['fold']
        tr, va = partitions(meta, fold)
        geo = Geometry(maps.shape[-2:], cfg['radial_bin_width'])
        folder = folder_for(out, job)
        path = folder/'training/checkpoint.pt'
        if digest(path) != done['checkpoint_sha256']:
            raise ValueError('Checkpoint changed after standard inference')
        model, transform, saved = load(path, cfg['device'])
        if saved['validation_rows'] != meta['row'][va].tolist() or saved['train_rows'] != meta['row'][tr].tolist():
            raise ValueError('Checkpoint split mismatch')
        seed_all(state['seed'], cfg['threads'])
        x, y = maps[va, 0], maps[va, 1:]
        ambient = {k: v[va] for k, v in meta.items()}
        for rule in (None, 'linear', 'log'):
            tag = 'standard' if rule is None else rule
            prediction, duration = timed_prediction(model, transform, x, geo, cfg, model_metadata(meta, va, cfg), rule)
            costs.append(dict(model=tag, fold=fold, inference_seconds=duration, maps=len(x), device=cfg['device']))
            records.extend(map_scores(x, y, prediction, ambient, geo, tag, fold))
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(f'TTA report already exists at {dest}')
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix='.stage3-tta-') as work:
        report = Path(work)/'results'
        summary = summarize(records)
        write_csv(report/'summary.csv', summary)
        write_csv(report/'paired.csv', paired_tables(records, [(tag, 'standard') for tag in ('linear', 'log')]))
        write_csv(report/'costs.csv', costs)
        write_json(report/'provenance.json', dict(stage3_protocol=state['protocol_id'], model=name,
                                                   scope='development TTA', heldout_scored=False))
        modes = overall_table(summary)
        comparison = table([dict(inference=tag, **modes[tag]) for tag in ('standard', 'linear', 'log')],
                           ('inference', 'log10_mae', 'pixel_mape_pct', 'delta_correlation', 'delta_l1_skill',
                            'radial_change_mae_pp'))
        (report/'research_summary.html').write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8">
<title>{name.upper()} inference comparison</title><h1>{name.upper()} inference comparison</h1>
<p>Five-fold development predictions. Linear and log are four-rotation averaging rules.</p>
{comparison}<p><a href="summary.csv">Metrics</a> · <a href="paired.csv">Paired intervals</a>
· <a href="costs.csv">Inference costs</a></p></html>''', encoding='utf-8')
        report.rename(dest)
