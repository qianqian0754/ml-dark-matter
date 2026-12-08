"""Train isolated frozen experts, calibrate H1, and publish matched H2 forecasts."""
from pathlib import Path
import time

import joblib
import numpy as np
import torch

from ..classical import fit_forest
from ..io import digest, read_json, write_json
from ..neural import load, train
from ..npz_storage import write_npz_atomic
from ..stage4 import locked, publish_directory
from ..transforms import Transform
from .model import Predictor, SHAPE, VARIANTS, calibrate, expert_predictions, refine_batch, rf_predictions
from .protocol import check_plan, context, geometry
from .train import fit, replay


def receipt(folder, state, files, **details):
    marker = dict(protocol_id=state['protocol_id'], artifacts={key: digest(folder / key) for key in files},
                  **details)
    write_json(folder / 'complete.json', marker)
    return marker


def verify_receipt(folder, state):
    marker = read_json(folder / 'complete.json')
    if (marker['protocol_id'] != state['protocol_id']
            or any(digest(folder / name) != sha for name, sha in marker['artifacts'].items())):
        raise ValueError(f'Stage 5 completed artifacts changed at {folder}')
    return marker


def fit_expert(cache, out, name):
    state, maps, meta, groups = context(cache, out)
    folder = Path(out) / name
    with locked(Path(out) / f'{name}.lock'):
        if (folder / 'complete.json').is_file():
            return verify_receipt(folder, state)
        cfg, spec = state['config'], state['spec']
        indices = groups['base']
        rows = state['roles']['base']
        geo = geometry(state)
        if name == 'e1':
            _, _, costs = train(maps, meta, indices, None, geo, cfg, 'residual', 'log_ratio',
                                spec['seed'], folder, resumable=True)
            if costs['trained_epochs'] != spec['base_epochs']:
                raise ValueError('E1 did not complete its fixed epoch budget')
            return receipt(folder, state, ('checkpoint.pt', 'history.json', 'run.json'),
                           train_rows=rows, costs=costs)

        started = time.perf_counter()
        forest, transform, costs = fit_forest(maps, indices, geo, cfg, 'log_ratio', spec['seed'])
        costs.update(training_seconds=time.perf_counter() - started,
                     trees=len(forest.estimators_), nodes=sum(t.tree_.node_count for t in forest.estimators_))
        with publish_directory(folder) as partial:
            # The only deserialized forest is an internal, checksum-verified artifact of this run.
            joblib.dump(forest, partial / 'forest.joblib', compress=3)
            write_json(partial / 'transform.json', transform.to_dict())
            return receipt(partial, state, ('forest.joblib', 'transform.json'), train_rows=rows, costs=costs)


def expert_artifacts(out, state, device, use_rf=True):
    paths = {name: Path(out) / name for name in ('e1', 'rf')}
    names = ('e1', 'rf') if use_rf else ('e1',)
    inputs = {name: verify_receipt(paths[name], state) for name in names}
    if any(marker['train_rows'] != state['roles']['base'] for marker in inputs.values()):
        raise ValueError('Expert receipt does not attest exact base-fit rows')
    model, transform, saved = load(paths['e1'] / 'checkpoint.pt', device)
    if (saved['train_rows'] != state['roles']['base'] or saved['validation_rows']
            or saved['config'] != state['config'] or saved['family'] != 'residual'
            or saved['kind'] != 'log_ratio' or saved['seed'] != state['spec']['seed']
            or saved['epoch'] != state['spec']['base_epochs'] or saved['radial_weight'] != 0.):
        raise ValueError('E1 checkpoint differs from the frozen isolated training protocol')
    e1 = model, transform, saved['config']
    rf = None
    if use_rf:
        rf = (joblib.load(paths['rf'] / 'forest.joblib'),
              Transform(**read_json(paths['rf'] / 'transform.json')))
    return e1, rf, {name: marker['artifacts'] for name, marker in inputs.items()}


def halo_mean(values, halos):
    _, group, counts = np.unique(halos, return_inverse=True, return_counts=True)
    return np.stack([np.bincount(group, weights=v, minlength=len(counts)) / counts
                     for v in values.T], axis=1)


def pixel_radial(x, y, p, geo, truth_profile=None, cdm_profile=None):
    if truth_profile is None:
        truth_profile = geo.profile(y)
    if cdm_profile is None:
        cdm_profile = geo.profile(x)
    log_mae = np.abs(np.log10(y) - np.log10(p)).mean((-2, -1))
    radial = 100 * (np.abs(truth_profile - geo.profile(p)) / cdm_profile[:, None]).mean(-1)
    return log_mae, radial


def select_alpha(table, grid):
    """Choose per-cross-section alpha by Log MAE, requiring a strict radial gain and non-worse pixels."""
    chosen = []
    for k in range(3):
        pixel, radial = table[:, :, k].T
        eligible = [i for i in range(1, len(grid)) if radial[i] < radial[0] and pixel[i] <= pixel[0]]
        i = min(eligible, key=lambda j: (pixel[j], radial[j], grid[j])) if eligible else 0
        chosen.append(grid[i])
    return chosen


def prepare(cache, out):
    state, maps, meta, groups = context(cache, out)
    folder = Path(out) / 'frozen'
    with locked(Path(out) / 'prepare.lock'):
        if (folder / 'complete.json').is_file():
            return verify_receipt(folder, state)
        device = state['config']['device']
        torch.set_num_threads(state['config']['threads'])
        geo = geometry(state)
        e1, rf, hashes = expert_artifacts(out, state, device)
        indices = np.sort(np.concatenate([ix for name, ix in groups.items() if name != 'base']))
        x = maps[indices, 0]
        ratio_floor = state['config']['positive_ratio_floor']
        expert_predictions(x[:1], e1, rf, geo, device)
        started = time.perf_counter()
        base, _ = expert_predictions(x, e1, None, geo, device)
        e1_seconds = time.perf_counter() - started
        started = time.perf_counter()
        radial = rf_predictions(x, rf, geo, ratio_floor)
        rf_seconds = time.perf_counter() - started
        cal = groups['calibration']
        relative = np.searchsorted(indices, cal)
        xx, yy, pp, rr = x[relative], maps[cal, 1:], base[relative], radial[relative]
        profiles = geo.profile(yy), geo.profile(xx)
        grid = state['spec']['alpha_grid']
        statistics = np.array([
            [halo_mean(value, meta['halo'][cal]).mean(0)
             for value in pixel_radial(xx, yy, calibrate(pp, rr, geo, [a]*3), geo, *profiles)]
            for a in grid
        ])
        alpha = select_alpha(statistics, grid)
        arrays = dict(row=meta['row'][indices], e1=base)
        started = time.perf_counter()
        if any(alpha):
            arrays['h1'] = calibrate(base, radial, geo, alpha)
        fusion_seconds = time.perf_counter() - started
        with publish_directory(folder) as partial:
            write_npz_atomic(partial / 'predictions.npz', **arrays)
            return receipt(partial, state, ('predictions.npz',), rows=arrays['row'].tolist(),
                           source_artifacts=hashes, alpha=alpha, calibration_rows=meta['row'][cal].tolist(),
                           calibration_metrics=statistics.tolist(), grid=grid,
                           inference_seconds=dict(e1=e1_seconds, rf=rf_seconds, fusion=fusion_seconds),
                           inference_maps=len(indices))


def frozen_predictions(out, state, meta, groups):
    folder = Path(out) / 'frozen'
    marker = verify_receipt(folder, state)
    expected = np.sort(np.concatenate([ix for name, ix in groups.items() if name != 'base']))
    if (marker['rows'] != meta['row'][expected].tolist()
            or marker['calibration_rows'] != state['roles']['calibration']):
        raise ValueError('Frozen prediction receipt is not aligned with the isolated partition')
    with np.load(folder / 'predictions.npz', allow_pickle=False) as arrays:
        if not np.array_equal(arrays['row'], meta['row'][expected]):
            raise ValueError('Frozen predictions are misaligned')
        e1 = arrays['e1']
        h1 = arrays['h1'] if any(marker['alpha']) else e1
    for prediction in (e1, h1):
        if (prediction.shape != (len(expected), 3, *SHAPE)
                or not np.isfinite(prediction).all() or np.any(prediction <= 0)):
            raise ValueError('Invalid frozen density predictions')
    return expected, e1, h1, marker


def run_refinement(cache, out, variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    state, maps, meta, groups = context(cache, out)
    root = Path(out) / variant
    destination = root / 'forecast'
    checkpoint = root / 'latest.pt'
    with locked(root / 'job.lock'):
        if (destination / 'complete.json').is_file():
            result = verify_receipt(destination, state)
            if digest(checkpoint) != result['checkpoint_sha256']:
                raise ValueError('Published refinement checkpoint changed')
            return result
        indices, _, base, frozen = frozen_predictions(out, state, meta, groups)

        def data(name):
            rows = groups[name]
            return maps[rows, 0], base[np.searchsorted(indices, rows)], maps[rows, 1:]

        identity = dict(protocol_id=state['protocol_id'], frozen_hash=frozen['artifacts']['predictions.npz'],
                        fit_rows=state['roles']['fit'], monitor_rows=state['roles']['monitor'])
        monitor = (*data('monitor'), meta['halo'][groups['monitor']])
        saved = fit(checkpoint, variant, data('fit'), monitor, state['config'], state['spec'], identity)
        rows, device = groups['outer'], state['config']['device']
        x = maps[rows, 0]
        frozen_outer = base[np.searchsorted(indices, rows)]
        cost, arrays = {}, {'row': meta['row'][rows]}
        for policy in ('best', 'final'):
            model = replay(saved, policy, device)
            batch_size = state['config']['batch_size']
            refine_batch(x[:1], frozen_outer[:1], model, device, batch_size)
            start = time.perf_counter()
            arrays[policy], _ = refine_batch(x, frozen_outer, model, device, batch_size)
            cost[policy] = time.perf_counter() - start
        with publish_directory(destination) as partial:
            write_npz_atomic(partial / 'predictions.npz', **arrays)
            write_json(partial / 'history.json', saved['history'])
            return receipt(partial, state, ('predictions.npz', 'history.json'), variant=variant,
                           rows=arrays['row'].tolist(), frozen_hash=identity['frozen_hash'],
                           checkpoint_sha256=digest(checkpoint), best_epoch=saved['best_epoch'],
                           best_inner_log10_mae=saved['best_score'], scales=saved['scales'],
                           optimizer_steps=saved['steps'], inference_seconds=cost,
                           parameters=sum(p.numel() for p in model.parameters()),
                           training_seconds=sum(h['training_seconds'] for h in saved['history']))


def load_predictor(out, choice='e1', policy='best', device='cpu'):
    out = Path(out)
    state = check_plan(out)
    alpha, refinement = [0., 0., 0.], None
    frozen = None
    if choice != 'e1':
        frozen = verify_receipt(out / 'frozen', state)
        alpha = frozen['alpha']
    e1, rf, inputs = expert_artifacts(out, state, device, use_rf=any(alpha))
    if frozen and any(frozen['source_artifacts'][name] != files for name, files in inputs.items()):
        raise ValueError('Frozen expert artifacts changed since calibration')
    if choice in VARIANTS:
        folder = out / choice
        marker = verify_receipt(folder / 'forecast', state)
        checkpoint = folder / 'latest.pt'
        if (digest(checkpoint) != marker['checkpoint_sha256']
                or marker['frozen_hash'] != frozen['artifacts']['predictions.npz']):
            raise ValueError('Refinement checkpoint or frozen base changed')
        refinement = replay(torch.load(checkpoint, map_location='cpu', weights_only=True), policy, device)
    return Predictor(e1, rf, geometry(state), alpha, refinement, device)
