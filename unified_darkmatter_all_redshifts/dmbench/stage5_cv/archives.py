"""Reuse vetted RF forecasts and epoch-80 weights without outer-selected checkpoints."""
from pathlib import Path

import numpy as np
import torch

from ..benchmark import completion, folder_for
from ..classical import FEATURE_NAMES
from ..data import partitions
from ..io import digest, read_json
from ..models import make_model
from ..pipeline import fingerprint
from ..stage4_preflight import source_plan
from ..stage5.protocol import BASE, HISTORY, ARCHITECTURE
from ..transforms import Transform
from .metrics import validate_density


def expected_config(model):
    cfg = read_json(BASE)
    cfg.update(max_epochs=80, early_stopping=False, validation_every=1, pin_memory=True,
               profile=True, device='cuda', precision='auto', gpu_cache=True)
    if model == 'e1-full':
        cfg.update(stage3_shape=[100, 100], stage3_widths=read_json(ARCHITECTURE)['widths'],
                   stage3_features=False, condition_mass=False, condition_redshift=False,
                   stage3_component_weight=.25, stage3_correction_every=10)
    return cfg


def checkpoint_info(path, expected, load=False):
    saved = torch.load(path, weights_only=True, map_location='cpu')
    history = saved['progress'][-1]
    if (saved['identity'] != expected or saved['precision'] != 'torch.bfloat16'
            or saved['scheduler']['T_max'] != 80 or saved['scheduler']['last_epoch'] != 80
            or [row['epoch'] for row in history] != list(range(1, 81))):
        raise ValueError(f'Expected a complete fixed-horizon epoch-80 training state at {path}')
    return saved['weights'] if load else None


def screening_checkpoint(root, job, state, tr, va):
    screen_path = root/'screen_plan.json'
    screen = read_json(screen_path)
    reuse = job['reuse']
    old_job, = [j for j in screen['jobs'] if j['name'] == 'reference']
    if (screen['protocol_id'] != reuse['protocol_id']
            or fingerprint({k:v for k,v in screen.items() if k != 'protocol_id'}) != reuse['protocol_id']
            or screen['cohort_hash'] != state['cohort_hash'] or screen['validation_fold'] != 0
            or screen['smoke'] or screen['seed'] != 433 or screen['protocol'] != 'improvement'
            or old_job['config'] != job['config'] or old_job['radial_weight'] != 0.
            or old_job['train_rows'] != tr or old_job['validation_rows'] != va):
        raise ValueError('Incompatible fold-0 benchmark training source')
    folder = root/'runs/reference'
    published = folder/'epoch_0080'
    for key, name in [('checkpoint', 'checkpoint.pt'), ('report', 'validation.json')]:
        if digest(published/name) != reuse[f'{key}_hash']:
            raise ValueError('Archived screening attestations changed')
    return folder/'training/latest.pt', {str(screen_path): digest(screen_path)}


def catalog(directories, meta, state):
    pins = read_json(HISTORY)
    roots = {name: Path(path).resolve() for name, path in directories.items()}
    plans = {name: source_plan(roots[name], pins[f'{name}_protocol'], state['cohort_hash'])
             for name in ('benchmark','stage3') if name in roots}
    result = {}
    for fold in range(5):
        tr, va = partitions(meta, fold)
        train_rows, validation_rows = meta['row'][tr].tolist(), meta['row'][va].tolist()
        reused = {}
        for key, source, name in [('rf','benchmark','random_forest'), ('unet','benchmark','reference'),
                                  ('e1-full','stage3','e1')]:
            if source not in plans:
                continue
            root, plan = roots[source], plans[source]
            job, = [j for j in plan['jobs'] if j['name'] == name and j['fold'] == fold]
            directory = folder_for(root, job)
            if not (directory/'complete.json').is_file():
                continue
            done = completion(root, plan, job)
            expected_family = {'rf':'random_forest', 'unet':'unet', 'e1-full':'residual'}[key]
            if (plan['cohort'] != state['cohort'] or job['family'] != expected_family
                    or job['config'] != expected_config(key) or job.get('radial_weight', 0.) != 0.
                    or done['validation_rows'] != validation_rows):
                raise ValueError(f'Historical {name} fold {fold} has incompatible settings or assessment rows')
            checks = {str(root/'benchmark_plan.json'): digest(root/'benchmark_plan.json'),
                      str(directory/'complete.json'): digest(directory/'complete.json')}
            if key == 'rf':
                details = done['details']['random_forest']
                views = 4*len(tr)
                if any(details[k] != v for k,v in dict(kind='log_ratio', seed=433, augmentation='rot4',
                       feature_names=FEATURE_NAMES, criterion='squared_error', training_views=views,
                       sampled_pixels=views*job['config']['rf_pixels_per_map']).items()):
                    raise ValueError('Historical RF estimator or training sample count changed')
                file = directory/'predictions.npz'
                checks[str(file)] = digest(file)
                reused[key] = dict(mode='unselected_rf_forecast', path=str(file), source_protocol=plan['protocol_id'],
                                   checks=checks, job=job)
                continue
            if 'reuse' in job:
                if 'improvement' not in roots:
                    continue
                file, receipts = screening_checkpoint(roots['improvement'], job, plan, train_rows, validation_rows)
                checks.update(receipts)
            else:
                file = directory/'training/latest.pt'
            if not file.is_file():
                continue
            expected = dict(family=expected_family, kind='log_ratio', seed=433, config=job['config'],
                            radial_weight=0., train_rows=train_rows, validation_rows=validation_rows)
            checkpoint_info(file, expected)
            checks[str(file)] = digest(file)
            reused[key] = dict(mode='fixed_epoch80_weights', path=str(file), source_protocol=plan['protocol_id'],
                               checks=checks, identity=expected)
        result[fold] = reused
    return result


def verify(entry):
    for path, expected in entry['checks'].items():
        if digest(path) != expected:
            raise ValueError(f'Frozen historical artifact changed: {path}')


def rf_forecast(entry, rows):
    verify(entry)
    with np.load(entry['path'], allow_pickle=False) as archive:
        if not np.array_equal(archive['row'], rows):
            raise ValueError('Historical RF prediction rows differ in value or order')
        p = archive['random_forest']
    validate_density(p, (len(rows), 3, 100, 100))
    return p


def replay_latest(entry, maps, train, device):
    verify(entry)
    identity = entry['identity']
    model = make_model(identity['family'], identity['config']).to(device)
    model.load_state_dict(checkpoint_info(entry['path'], identity, load=True))
    transform = Transform.fit(maps, train)
    return model.eval(), transform, identity['config']
