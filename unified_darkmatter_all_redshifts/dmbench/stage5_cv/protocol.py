"""Frozen grouped roles and explicit held-out authorization for Stage 5."""
from pathlib import Path

import numpy as np

from ..io import digest, read_json, write_json
from ..pipeline import fingerprint
from ..stage4 import locked
from ..stage5.experiment import verify_receipt
from ..stage5.model import SHAPE, VARIANTS
from ..stage5.protocol import (HISTORY, SOURCE_REVISION, base_config, config_hashes,
                               development_cache, partitions, source_hashes)

PACKAGE = Path(__file__).resolve().parent
CONFIG = PACKAGE.parents[1] / 'configs/stage5_cv_v1.json'
MODELS = ('identity', 'rf', 'unet', 'e1-full', 'e1-matched', 'h1', *VARIANTS)
FAMILIES = {'unet': 'unet', 'e1-full': 'residual', 'e1-matched': 'residual'}
BASELINES = ('rf', 'unet', 'e1-full')
FINAL_FOLD = -1


def code():
    return {**source_hashes(), **{f'stage5_cv/{p.name}': digest(p) for p in sorted(PACKAGE.glob('*.py'))}}


def config_digests():
    return {**config_hashes(), **{p.name: digest(p) for p in (CONFIG, SOURCE_REVISION)}}


def cache_data(cache, smoke):
    maps, meta, cohort = development_cache(cache, smoke, read_json(HISTORY))
    if maps.shape != (len(meta['row']), 4, *SHAPE):
        raise ValueError('Unexpected Stage 5 cache shape')
    return maps, meta, cohort


def split(meta, spec, fold, smoke):
    if fold != FINAL_FOLD:
        return partitions(meta, dict(spec, outer_fold=fold, refinement_fold=spec['inner_fold_by_outer'][fold]), smoke)
    # Fold 1 retains the same grouped inner roles as the fold-0 development experiment.
    # Add that experiment's outer fold back into the base-training role for the final refit.
    inner = spec['final_inner_fold']
    reference = next(f for f in spec['folds'] if f != inner)
    groups = partitions(meta, dict(spec, outer_fold=reference, refinement_fold=inner))
    groups['base'] = np.sort(np.concatenate((groups['base'], groups['outer'])))
    groups['outer'] = np.flatnonzero(meta['fold'] == -1)
    if len(groups['outer']) != 624:
        raise ValueError('Final evaluation requires the frozen 208 held-out halos')
    return groups


def roles(meta, groups):
    return {name: meta['row'][indices].tolist() for name, indices in groups.items()}


def training_tasks(models, reuse):
    tasks = [name for name in BASELINES if name in models and name not in reuse]
    if any(name in models for name in (*VARIANTS, 'h1')):
        return [*tasks, 'e1-matched', 'rf-matched']
    return [*tasks, *(['e1-matched'] if 'e1-matched' in models else [])]


def uses_calibration(models):
    return any(name in models for name in ('h1', *VARIANTS))


def select(cv, models):
    plan = check_plan(cv)
    if plan['mode'] != 'cv':
        raise ValueError('Final selection requires the report from the formal five-fold experiment')
    marker = verify_receipt(Path(cv) / 'report', plan)
    selected = [name for name in MODELS if name in models]
    if not selected or set(selected) != set(models):
        raise ValueError('Select one or more named models from the full cross-validation report')
    return dict(models=selected, source_protocol=plan['protocol_id'], report=marker['artifacts'],
                cv_path=str(Path(cv).resolve()))


def build_plan(cache, out, device='cuda', mode='cv', archive_dirs=None, selection=None):
    from .archives import catalog

    setup = read_json(CONFIG)
    spec = {**read_json(CONFIG.parent / setup['fold_config']), **setup}
    smoke = mode == 'smoke'
    if smoke:
        spec.update(base_epochs=2, epochs=2)
    if (mode == 'final') != (selection is not None):
        raise ValueError('A final plan requires explicit model selection from a completed CV report')
    _, meta, cohort = cache_data(cache, smoke)
    folds = [FINAL_FOLD] if mode == 'final' else spec['folds']
    models = selection['models'] if selection else list(MODELS)
    cfg = base_config(device, spec, smoke)
    state = dict(mode=mode, smoke=smoke, spec=spec, config=cfg, models=models, selection=selection,
                 cohort=cohort, cohort_hash=digest(Path(cache)/'cohort.npz'),
                 code=code(), configs=config_digests(), folds={})
    if archive_dirs and mode != 'cv':
        raise ValueError('Historical baseline reuse is available for the formal CV assessment only')
    per_fold = catalog(archive_dirs, meta, state) if archive_dirs else {}
    for fold in folds:
        groups = split(meta, spec, fold, smoke)
        reuse = per_fold.get(fold, {})
        state['folds'][str(fold)] = dict(roles=roles(meta, groups), reuse=reuse,
                                       training=training_tasks(models, reuse))
    state['protocol_id'] = fingerprint(state)
    out = Path(out)
    with locked(out/'plan.lock'):
        path = out/'plan.json'
        if path.exists():
            if read_json(path) != state:
                raise ValueError('Stage 5 CV plan differs. Reuse the identical plan or choose a new run directory')
        else:
            if any(p.name != 'plan.lock' for p in out.iterdir()):
                raise ValueError('Initialize Stage 5 CV in an empty directory')
            write_json(path, state)
    return state


def check_plan(out):
    state = read_json(Path(out)/'plan.json')
    payload = {k: v for k, v in state.items() if k != 'protocol_id'}
    if (fingerprint(payload) != state['protocol_id'] or state['code'] != code()
            or state['configs'] != config_digests()):
        raise ValueError('Stage 5 CV plan, sources, or configuration changed')
    return state


def check_cache(cache, state):
    maps, meta, cohort = cache_data(cache, state['smoke'])
    if digest(Path(cache)/'cohort.npz') != state['cohort_hash'] or cohort != state['cohort']:
        raise ValueError('Stage 5 CV cache provenance changed')
    return maps, meta


def fold_context(state, meta, fold):
    fold_state = state['folds'][str(fold)]
    groups = split(meta, state['spec'], fold, state['smoke'])
    if roles(meta, groups) != fold_state['roles']:
        raise ValueError('Stage 5 CV exact row assignments changed')
    return {**state, **fold_state}, groups


def fold_path(out, fold):
    return Path(out) / ('refit' if fold == FINAL_FOLD else f'fold{fold}')


def authorize_heldout(state, token):
    if state['mode'] != 'final' or state['protocol_id'] != token:
        raise ValueError('Held-out access requires the finalized selection plan ID')
    expected = state['selection']
    if select(expected['cv_path'], expected['models']) != expected:
        raise ValueError('The formal evaluation provenance changed after final model selection')
