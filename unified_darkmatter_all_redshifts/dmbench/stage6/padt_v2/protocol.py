"""Bind v2 to the completed, immutable v1 development roles."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from ...io import digest, read_json, write_json
from ...pipeline import fingerprint
from ...stage4 import locked
from ...stage5.experiment import verify_receipt
from ...stage5_cv.metrics import validate_density
from ..padt import protocol as legacy
from ..padt.model import RADIAL
from .gradient_diagnostics import freeze_batch, verify_batch

MATCHED = 'matched-unet'
HERE = Path(__file__).resolve().parent
CONFIG = HERE.parents[2] / 'configs/stage6_padt_v2.json'
CONFIG_V2_1 = CONFIG.with_name('stage6_padt_v2_1.json')
FOLDS = dict(fit=(1, 2, 3), monitor=(4,), calibration=(0,), assessment=(0,))


class DevelopmentMaps:
    """Allow only explicit development row indices into the read-only shared map cache."""
    def __init__(self, maps, folds):
        self._maps = maps
        self._folds = folds

    def __getitem__(self, key):
        rows = np.asarray(key[0] if isinstance(key, tuple) else key)
        if (rows.dtype.kind not in 'iu' or np.any(rows < 0) or np.any(rows >= len(self._folds))
                or np.any(self._folds[rows] < 0)):
            raise ValueError('Only explicit development density rows are accessible')
        return self._maps[key]


def roles(source, frozen, smoke):
    meta = source.meta
    ids = meta['row']
    if len(np.unique(ids)) != len(ids):
        raise ValueError('Expected a cache with unique row IDs')
    positions = {int(row): i for i, row in enumerate(ids)}
    lengths = (27, 6, 3, 3) if smoke else (1503, 501, 249, 249)
    result, seen = {}, set()
    if set(frozen) != set(FOLDS):
        raise ValueError('Incomplete v1 roles')
    for (role, folds), size in zip(FOLDS.items(), lengths):
        rows = np.asarray([positions[row] for row in frozen[role]], dtype=np.int64)
        halos = meta['halo'][rows]
        group, counts = np.unique(halos, return_counts=True)
        if (len(rows) != size or len(np.unique(rows)) != size or np.any(counts != 3)
                or seen.intersection(group) or set(meta['fold'][rows]) != set(folds)
                or any(set(meta['projection'][rows][halos == h]) != {0, 1, 2} for h in group)):
            raise ValueError(f'Invalid frozen halo triplets in {role}')
        result[role] = rows
        seen.update(group)
    if set(np.r_[result['calibration'], result['assessment']]) != set(source.indices):
        raise ValueError('Frozen calibration and assessment must partition the Stage 5 archives')
    if not smoke and set(np.concatenate(list(result.values()))) != set(np.flatnonzero(meta['fold'] >= 0)):
        raise ValueError('Frozen roles must cover the formal development cache exactly')
    return result


def prepare(cache, cv, phase_a, out, device, smoke, version='v2', initialize=True):
    v2_1 = version == 'v2.1'
    config_path = CONFIG_V2_1 if v2_1 else CONFIG
    if v2_1 and 'stage6_padt_v2_1' not in out.resolve().parts:
        raise ValueError('Use an independent stage6_padt_v2_1 output root')
    for origin in (cache, cv, phase_a):
        if (out.resolve().is_relative_to(origin.resolve())
                or origin.resolve().is_relative_to(out.resolve())):
            raise ValueError('Use an independent output directory outside the input archives')
    source, peers = legacy.source_data(cache, cv, smoke)
    for forecast in peers.values():
        if forecast.dtype.kind != 'f':
            raise ValueError('Expected native floating-point archived densities')
        validate_density(forecast, source.base.shape)
    old = read_json(phase_a/'plan.json')
    payload = {k: v for k, v in old.items() if k != 'protocol_id'}
    files = {**legacy.shared_code(), **{f'padt/{p.name}':digest(p) for p in legacy.HERE.glob('*.py')}}
    files.update({p.name:digest(p) for p in legacy.HERE.parent.glob('*.py')})
    config_v1 = read_json(legacy.CONFIG)
    if smoke:
        config_v1.update(epochs=2, batch_size=4, threads=2)
    if (old['experiment'] != 'stage6-padt-v1' or fingerprint(payload) != old['protocol_id']
            or old['sources'] != files or old['config'] != config_v1
            or old['config_sha256'] != digest(legacy.CONFIG) or old['stage5'] != source.provenance
            or old['smoke'] != smoke or old['heldout_scored']):
        raise ValueError('The completed Phase A plan differs from the verified source and protocol')
    phase_receipt = verify_receipt(phase_a/'phase_a', old)
    if not {'calibration/index.html', 'assessment/index.html'} <= phase_receipt['artifacts'].keys():
        raise ValueError('Phase A completion must include both existing reports')
    groups = roles(source, old['rows'], smoke)
    source = replace(source, maps=DevelopmentMaps(source.maps, source.meta['fold']))
    config = read_json(config_path)
    if smoke:
        config['epochs'] = 2
    state = dict(experiment='stage6-padt-'+version, device=device, smoke=smoke, config=config,
                 config_sha256=digest(config_path), source_sha256=files,
                 v2_sha256={p.name:digest(p) for p in sorted(HERE.glob('*.py'))},
                 runtime=dict(torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                              deterministic_mode='warn_only' if device=='cuda' else 'cpu'),
                 phase_a=dict(protocol_id=old['protocol_id'], receipt_sha256=digest(phase_a/'phase_a/complete.json')),
                 stage5=source.provenance, heldout_scored=False, rows=old['rows'],
                 row_sha256={role:fingerprint(ids) for role, ids in old['rows'].items()},
                 tasks=[RADIAL, MATCHED, *config['objectives']])
    plan = out/'plan.json'
    if v2_1 and not initialize and not plan.is_file():
        raise ValueError('Run v2.1 preflight before using the frozen plan')
    if not plan.exists():
        with locked(out/'plan.lock'):
            if not plan.exists():
                if any(p.name not in ('plan.lock', 'logs') for p in out.iterdir()):
                    raise ValueError('Use a new output directory for Stage 6 v2')
                if v2_1:
                    state['diagnostics'] = freeze_batch(old['rows']['fit'],state['row_sha256']['fit'],smoke)
                write_json(plan, dict(state, protocol_id=fingerprint(state)))
    stored = read_json(plan)
    if v2_1:
        state['diagnostics'] = stored['diagnostics']
        verify_batch(state['diagnostics'],old['rows']['fit'],state['row_sha256']['fit'],smoke)
    state['protocol_id'] = fingerprint(state)
    if stored != state:
        raise ValueError('Frozen v2 plan differs from the current sources, configuration or runtime')
    return source, peers, state, groups
