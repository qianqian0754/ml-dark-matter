"""Verify and scope the Stage 5 U-Net archive before any Stage 6 scoring."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..io import read_json
from ..models import conditioning_keys
from ..stage5.experiment import verify_receipt
from ..stage5.protocol import geometry
from ..stage5_cv.archives import checkpoint_info, expected_config, verify
from ..stage5_cv.metrics import validate_density
from ..stage5_cv.protocol import check_cache, check_plan, fold_context, fold_path
from ..stage5_cv.workflow import full_train

FOLD = 0
SEED = 433


@dataclass(frozen=True)
class FoldSource:
    maps: np.ndarray
    meta: dict
    indices: np.ndarray
    base: np.ndarray
    geometry: object
    spec: dict
    provenance: dict


def checkpoint_provenance(root, state, train_ids, validation_ids):
    cfg = state['config']
    epoch = state['spec']['base_epochs']
    entry = state['reuse'].get('unet')
    if entry is not None:
        if entry['mode'] != 'fixed_epoch80_weights' or epoch != 80:
            raise ValueError('Stage 6 requires the fixed-epoch original U-Net')
        expected = dict(family='unet', kind='log_ratio', config=expected_config('unet'), seed=SEED,
                        radial_weight=0., train_rows=train_ids, validation_rows=validation_ids)
        verify(entry)
        checkpoint_info(entry['path'], expected)
        return dict(mode=entry['mode'], sha256=entry['checks'][entry['path']], origin=entry['source_protocol'])

    folder = root/'train-unet'
    receipt = verify_receipt(folder, state)
    saved = torch.load(folder/'checkpoint.pt', weights_only=True, map_location='cpu')
    expected = dict(family='unet', kind='log_ratio', config=cfg, seed=SEED, radial_weight=0.,
                    train_rows=train_ids, validation_rows=[], epoch=epoch)
    if (receipt['train_rows'] != train_ids or any(saved[k] != v for k, v in expected.items())
            or saved['transform'].get('conditioning') or saved['transform'].get('feature_stats')):
        raise ValueError('Original U-Net is not the expected fixed-epoch image-only checkpoint')
    return dict(mode='fixed_epoch_checkpoint', sha256=receipt['artifacts']['checkpoint.pt'])


def load_stage5(cache, cv, smoke=False):
    cv = Path(cv)
    state = check_plan(cv)
    if state['mode'] != ('smoke' if smoke else 'cv') or state['smoke'] != smoke:
        raise ValueError('Expected the completed Stage 5 development run for this scope')
    if state['spec']['seed'] != SEED or not state['spec']['sliced_transport'] or 'unet' not in state['models']:
        raise ValueError('Stage 6 requires the original seed, U-Net and five benchmark metrics')
    if not smoke and state['spec']['base_epochs'] != 80:
        raise ValueError('A formal Stage 6 screen requires the epoch-80 U-Net')
    cfg = state['config']
    if conditioning_keys(cfg) or cfg.get('stage3_features') or cfg.get('stage4_variant') or cfg['early_stopping']:
        raise ValueError('Stage 6 requires an image-only fixed-epoch U-Net source')
    maps, meta = check_cache(cache, state)
    state, groups = fold_context(state, meta, FOLD)
    rows, train = groups['outer'], full_train(meta, groups, state)
    if (not np.all(meta['fold'][rows] == FOLD) or np.any(meta['fold'][train] < 0)
            or np.intersect1d(meta['halo'][train], meta['halo'][rows]).size):
        raise ValueError('Stage 6 requires an unseen outer development fold')

    root = fold_path(cv, FOLD)
    ids = meta['row'][rows]
    marker = verify_receipt(root/'forecast', state)
    report_receipt = verify_receipt(cv/'report', state)
    report = read_json(cv/'report/provenance.json')
    if (marker['rows'] != ids.tolist() or report['forecasts'][str(FOLD)] != marker
            or report_receipt['heldout_scored'] or report['heldout_scored']
            or report['protocol_id'] != state['protocol_id'] or report['mode'] != state['mode']
            or report['cohort_hash'] != state['cohort_hash']):
        raise ValueError('The U-Net forecast does not match the completed development report')
    checkpoint = checkpoint_provenance(root, state, meta['row'][train].tolist(), ids.tolist())

    with np.load(root/'forecast/predictions.npz', allow_pickle=False) as archive:
        if not np.array_equal(archive['row'], ids):
            raise ValueError('U-Net forecast row order differs from the frozen fold')
        base = archive['unet']
    if base.dtype.kind != 'f':
        raise ValueError('Expected native floating-point linear density forecasts')
    validate_density(base, (len(rows), 3, *maps.shape[-2:]))
    provenance = dict(stage5_protocol=state['protocol_id'], cohort_hash=state['cohort_hash'],
                      forecast_sha256=marker['artifacts']['predictions.npz'],
                      stage5_report_sha256=report_receipt['artifacts']['provenance.json'],
                      checkpoint=checkpoint, source_epochs=state['spec']['base_epochs'],
                      row=ids.tolist(), fold=FOLD, smoke=smoke, heldout_scored=False,
                      forecast_key='unet', representation='native positive linear projected density',
                      forecast_dtype=str(base.dtype), forecast_shape=list(base.shape))
    return FoldSource(maps, meta, rows, base, geometry(state), state['spec'], provenance)


def split_halos(source):
    """Balance the two disjoint groups within each original snapshot redshift."""
    md = {k: v[source.indices] for k, v in source.meta.items()}
    halos, counts = np.unique(md['halo'], return_counts=True)
    if (len(halos) < 2 or np.any(counts != 3) or np.any(md['fold'] != FOLD)
            or len(np.unique(md['row'])) != len(md['row'])):
        raise ValueError('Need complete distinct development halo triplets in fold 0')
    rng = np.random.default_rng(SEED)
    strata = [rng.permutation(np.unique(md['halo'][md['redshift'] == z])) for z in np.unique(md['redshift'])]
    ordered = np.concatenate(strata)
    if len(ordered) != len(halos):
        raise ValueError('Snapshot halo crosses redshift strata')
    return {name: np.flatnonzero(np.isin(md['halo'], ordered[offset::2]))
            for offset, name in enumerate(('calibration', 'assessment'))}
