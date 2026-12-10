"""Resumable fold fitting and separate publication of assessment forecasts."""
import joblib
import numpy as np
import torch

from ..classical import fit_forest
from ..io import read_json, write_json
from ..neural import load, train
from ..npz_storage import write_npz_atomic
from ..stage4 import locked, publish_directory
from ..stage5.experiment import expert_artifacts, halo_mean, pixel_radial, receipt, select_alpha, verify_receipt
from ..stage5.model import VARIANTS, calibrate, expert_predictions, refine_batch, rf_predictions
from ..stage5.protocol import geometry
from ..stage5.train import fit, replay
from ..transforms import Transform
from .archives import replay_latest, rf_forecast
from .metrics import validate_density
from .protocol import (FAMILIES, authorize_heldout, check_cache, check_plan,
                       fold_context, fold_path, uses_calibration)


def full_train(meta, groups, state):
    if state['mode'] == 'final':
        return np.flatnonzero(meta['fold'] >= 0)
    if not state['smoke']:
        fold = int(meta['fold'][groups['outer'][0]])
        return np.flatnonzero((meta['fold'] >= 0) & (meta['fold'] != fold))
    return np.sort(np.concatenate([groups[k] for k in ('base','fit','calibration','monitor')]))


def training_job(root, state, maps, meta, groups, model):
    matched = model in ('e1-matched', 'rf-matched')
    dest = root / ({'e1-matched':'e1','rf-matched':'rf'}.get(model, f'train-{model}'))
    cfg, spec, geo = state['config'], state['spec'], geometry(state)
    indices = groups['base'] if matched else full_train(meta, groups, state)
    rows = meta['row'][indices].tolist()
    if (dest/'complete.json').is_file():
        marker = verify_receipt(dest, state)
        if marker['train_rows'] != rows:
            raise ValueError('Completed expert has different training rows')
        return marker
    if model in FAMILIES:
        _, _, costs = train(maps, meta, indices, None, geo, cfg, FAMILIES[model], 'log_ratio',
                            spec['seed'], dest, resumable=True)
        if costs['trained_epochs'] != spec['base_epochs']:
            raise ValueError('Fixed expert training did not complete its scheduled horizon')
        return receipt(dest, state, ('checkpoint.pt', 'run.json', 'history.json'), train_rows=rows, costs=costs)
    forest, transform, costs = fit_forest(maps, indices, geo, cfg, 'log_ratio', spec['seed'])
    with publish_directory(dest) as partial:
        joblib.dump(forest, partial/'forest.joblib', compress=3)
        write_json(partial/'transform.json', transform.to_dict())
        return receipt(partial, state, ('forest.joblib','transform.json'), train_rows=rows, costs=costs)


def prepare(root, state, maps, meta, groups):
    dest = root/'calibration'
    if (dest/'complete.json').is_file():
        return verify_receipt(dest, state)
    cfg, spec, geo = state['config'], state['spec'], geometry(state)
    e1, rf, hashes = expert_artifacts(root, state, cfg['device'])
    indices = np.sort(np.concatenate([groups[k] for k in ('calibration','fit','monitor')]))
    x = maps[indices, 0]
    base, radial = expert_predictions(x, e1, rf, geo, cfg['device'])
    cal = groups['calibration']
    ix = np.searchsorted(indices, cal)
    target = maps[cal, 1:]
    profiles = geo.profile(target), geo.profile(x[ix])
    grid = spec['alpha_grid']
    table = np.asarray([[halo_mean(v, meta['halo'][cal]).mean(0) for v in
                         pixel_radial(x[ix], target, calibrate(base[ix], radial[ix], geo, [alpha]*3), geo, *profiles)]
                        for alpha in grid])
    alpha = select_alpha(table, grid)
    fit_indices = np.sort(np.concatenate((groups['fit'], groups['monitor'])))
    selected = np.searchsorted(indices, fit_indices)
    with publish_directory(dest) as partial:
        write_npz_atomic(partial/'predictions.npz', row=meta['row'][fit_indices],
                         h1=calibrate(base[selected], radial[selected], geo, alpha))
        return receipt(partial, state, ('predictions.npz',), alpha=alpha, fit_monitor_rows=meta['row'][fit_indices].tolist(),
                       calibration_rows=meta['row'][cal].tolist(), source_artifacts=hashes,
                       grid=grid, calibration_metrics=table.tolist())


def refine(root, state, maps, meta, groups, model):
    dest = root/model
    if (dest/'complete.json').is_file():
        return verify_receipt(dest, state)
    calibrated = verify_receipt(root/'calibration', state)
    indices = np.sort(np.concatenate((groups['fit'], groups['monitor'])))
    with np.load(root/'calibration/predictions.npz', allow_pickle=False) as archive:
        if not np.array_equal(archive['row'], meta['row'][indices]):
            raise ValueError('Calibration archive rows do not match the isolated fit and monitor')
        base = archive['h1']

    def data(role):
        rows = groups[role]
        return maps[rows, 0], base[np.searchsorted(indices, rows)], maps[rows, 1:]

    config, spec = state['config'], state['spec']
    identity = dict(protocol_id=state['protocol_id'], fold=int(meta['fold'][groups['outer'][0]]),
                    calibration_hash=calibrated['artifacts']['predictions.npz'],
                    fit_rows=state['roles']['fit'], monitor_rows=state['roles']['monitor'])
    saved = fit(dest/'latest.pt', model, data('fit'), (*data('monitor'), meta['halo'][groups['monitor']]),
                config, spec, identity)
    if saved['history'][-1]['epoch'] != spec['epochs']:
        raise ValueError('Refinement training stopped before its fixed epoch budget')
    write_json(dest/'history.json', saved['history'])
    return receipt(dest, state, ('latest.pt','history.json'), best_epoch=saved['best_epoch'],
                   calibration_hash=identity['calibration_hash'], optimizer_steps=saved['steps'])


def load_baseline(root, state, maps, meta, groups, name, x):
    cfg, geo = state['config'], geometry(state)
    indices = full_train(meta, groups, state)
    if name in state['reuse']:
        if name == 'rf':
            raise ValueError('RF is served directly from its verified archive')
        model = replay_latest(state['reuse'][name], maps, indices, cfg['device'])
        return expert_predictions(x, model, None, geo, cfg['device'])[0]
    folder = root/f'train-{name}'
    done = verify_receipt(folder, state)
    if done['train_rows'] != meta['row'][indices].tolist():
        raise ValueError('Standalone baseline trained on a different split')
    if name == 'rf':
        rf = (joblib.load(folder/'forest.joblib'), Transform(**read_json(folder/'transform.json')))
        return rf_predictions(x, rf, geo, cfg['positive_ratio_floor'])
    model, transform, info = load(folder/'checkpoint.pt', cfg['device'])
    if info['train_rows'] != done['train_rows'] or info['validation_rows'] or info['epoch'] != cfg['max_epochs']:
        raise ValueError('Standalone baseline checkpoint was not fixed-epoch training')
    return expert_predictions(x, (model, transform, cfg), None, geo, cfg['device'])[0]


def forecast(root, state, maps, meta, groups):
    dest = root/'forecast'
    if (dest/'complete.json').is_file():
        return verify_receipt(dest, state)
    rows = groups['outer']
    ids = meta['row'][rows]
    # The assessment is strictly CDM-only at forecasting time, including after final refit.
    x = maps[rows, 0]
    cfg, geo = state['config'], geometry(state)
    trained = [m for m in state['models'] if m not in ('identity','e1-matched','h1',*VARIANTS)]
    if 'rf' in state['reuse']:
        rf_forecast(state['reuse']['rf'], ids)
        trained.remove('rf')  # Read the immutable archive in place during benchmark evaluation.
    arrays = {name: load_baseline(root, state, maps, meta, groups, name, x) for name in trained}
    hybrid = uses_calibration(state['models'])
    if hybrid or 'e1-matched' in state['models']:
        e1, rf, inputs = expert_artifacts(root, state, cfg['device'], use_rf=hybrid)
        base, radial = expert_predictions(x, e1, rf, geo, cfg['device'])
        if 'e1-matched' in state['models']:
            arrays['e1-matched'] = base
    if hybrid:
        cal = verify_receipt(root/'calibration', state)
        if cal['source_artifacts'] != inputs or cal['calibration_rows'] != state['roles']['calibration']:
            raise ValueError('Calibrated base expert artifacts changed')
        h1 = calibrate(base, radial, geo, cal['alpha'])
        if 'h1' in state['models']:
            arrays['h1'] = h1
        for name in (k for k in VARIANTS if k in state['models']):
            trained_h2 = verify_receipt(root/name, state)
            if trained_h2['calibration_hash'] != cal['artifacts']['predictions.npz']:
                raise ValueError('Refinement checkpoint does not use the frozen calibration')
            saved = torch.load(root/name/'latest.pt', map_location='cpu', weights_only=True)
            model = replay(saved, 'best', cfg['device'])
            arrays[name], _ = refine_batch(x, h1, model, cfg['device'], cfg['batch_size'])
    for p in arrays.values():
        validate_density(p, (len(rows), 3, *x.shape[-2:]))
    with publish_directory(dest) as partial:
        write_npz_atomic(partial/'predictions.npz', row=ids, **arrays)
        return receipt(partial, state, ('predictions.npz',), rows=ids.tolist(),
                       archive_rf=state['reuse'].get('rf'), h1_alpha=cal['alpha'] if hybrid else None)


def task_list(state, phase):
    jobs = []
    for fold, spec in state['folds'].items():
        models = state['models']
        names = {
            'experts': [m for m in spec['training'] if not m.startswith('rf')],
            'forests': [m for m in spec['training'] if m.startswith('rf')],
            'prepare': ['prepare'] if uses_calibration(models) else [],
            'refine': [m for m in VARIANTS if m in models],
            'forecast': ['forecast'],
        }[phase]
        jobs.extend((int(fold), name) for name in names)
    return jobs


def job_path(out, fold, name):
    root = fold_path(out, fold)
    folders = {'e1-matched':'e1', 'rf-matched':'rf', 'prepare':'calibration',
               'unet':'train-unet', 'e1-full':'train-e1-full', 'rf':'train-rf'}
    return root/folders.get(name,name)


def pending(out, state, phase):
    indices = []
    for i,(fold, name) in enumerate(task_list(state, phase)):
        folder = job_path(out, fold, name)
        if not (folder/'complete.json').is_file():
            indices.append(i)
        else:
            verify_receipt(folder, state)
    return indices


def run(cache, out, phase, index, token=None):
    state = check_plan(out)
    jobs = task_list(state, phase)
    if not 0 <= index < len(jobs):
        raise ValueError('Task index is outside the frozen phase matrix')
    if state['mode'] == 'final' and phase == 'forecast':
        authorize_heldout(state, token)
    maps, meta = check_cache(cache, state)
    fold, model = jobs[index]
    state, groups = fold_context(state, meta, fold)
    root = fold_path(out, fold)
    torch.set_num_threads(state['config']['threads'])
    with locked(root/f'{model}.lock'):
        if phase in ('experts','forests'):
            return training_job(root, state, maps, meta, groups, model)
        if phase == 'prepare':
            return prepare(root, state, maps, meta, groups)
        if phase == 'refine':
            return refine(root, state, maps, meta, groups, model)
        return forecast(root, state, maps, meta, groups)
