"""Freeze the Stage 5 protocol and build disjoint grouped development partitions."""
from pathlib import Path

import numpy as np

from ..geometry import Geometry
from ..io import digest, read_json, write_json
from ..pipeline import fingerprint
from ..screening import code_hashes
from ..stage4 import locked, verify_cohort

PACKAGE = Path(__file__).resolve().parent
CONFIGS = PACKAGE.parents[1] / 'configs'
CONFIG = CONFIGS / 'stage5_v1.json'
BASE = CONFIGS / 'all_redshifts_rot4_logratio.json'
ARCHITECTURE = CONFIGS / 'stage3_v1.json'
HISTORY = CONFIGS / 'stage4_v1.json'
SOURCE_REVISION = CONFIGS / 'stage5_legacy_source_revision.json'


def source_hashes():
    return {**code_hashes(), **{f'stage5/{p.name}': digest(p) for p in sorted(PACKAGE.glob('*.py'))}}


def config_hashes():
    return {p.name: digest(p) for p in (CONFIG, BASE, ARCHITECTURE, HISTORY)}


def development_cache(cache, smoke, history):
    if not smoke:
        return verify_cohort(cache, history['cohort_hash'])
    # Smoke fixtures may omit the held-out rows entirely. No formal plan accepts this path.
    cache = Path(cache)
    with np.load(cache / 'cohort.npz', allow_pickle=False) as archive:
        meta = {key: archive[key] for key in archive.files}
    maps = np.load(cache / 'maps.npy', mmap_mode='r', allow_pickle=False)
    return maps, meta, read_json(cache / 'cohort.json')


def partitions(meta, spec, smoke=False):
    fold, halo = meta['fold'], meta['halo']
    if (len(np.unique(meta['row'])) != len(fold)
            or not set(np.unique(fold)).issubset(set(range(-1, 5)))):
        raise ValueError('Invalid development row IDs or fold assignments')
    keys = np.unique(halo)
    for key in keys:
        rows = np.flatnonzero(halo == key)
        if len(np.unique(fold[rows])) != 1 or sorted(meta['projection'][rows]) != [0, 1, 2]:
            raise ValueError('Build Stage 5 splits from complete, single-fold snapshot halos')
    outer, inner = spec['outer_fold'], spec['refinement_fold']
    if outer not in range(5) or inner not in range(5) or outer == inner:
        raise ValueError('Expected distinct original outer and refinement folds')
    rng = np.random.default_rng(spec['seed'])
    inner_halos = rng.permutation(np.unique(halo[fold == inner]))
    if smoke:
        inner_halos = inner_halos[:6]
    if len(inner_halos) < 3:
        raise ValueError('Need at least three separate inner halos')
    fit, cal = spec['inner_fractions'][:2]
    first = max(1, min(len(inner_halos)-2, round(len(inner_halos)*fit)))
    second = min(len(inner_halos)-1, first + max(1, round(len(inner_halos)*cal)))
    groups = {
        'base': np.flatnonzero((fold >= 0) & (fold != outer) & (fold != inner)),
        'fit': np.flatnonzero((fold == inner) & np.isin(halo, inner_halos[:first])),
        'calibration': np.flatnonzero((fold == inner) & np.isin(halo, inner_halos[first:second])),
        'monitor': np.flatnonzero((fold == inner) & np.isin(halo, inner_halos[second:])),
        'outer': np.flatnonzero(fold == outer),
    }
    if smoke:
        for name in ('base', 'outer'):
            indices = groups[name]
            groups[name] = indices[np.isin(halo[indices], np.unique(halo[indices])[:2])]
    audit_partitions(meta, groups, spec, smoke)
    return groups


def audit_partitions(meta, groups, spec, smoke=False):
    """Reject cross-role halos as well as held-out rows and incomplete formal partitions."""
    outer, inner = spec['outer_fold'], spec['refinement_fold']
    roles = {'base': set(range(5)) - {outer, inner}, 'fit': {inner}, 'calibration': {inner},
             'monitor': {inner}, 'outer': {outer}}
    seen = set()
    seen_rows = set()
    for name, allowed in roles.items():
        indices = np.asarray(groups[name])
        if (len(indices) == 0 or np.any((indices < 0) | (indices >= len(meta['fold'])))
                or not set(meta['fold'][indices]).issubset(allowed)):
            raise ValueError(f'Emptied or contaminated Stage 5 {name} partition')
        halos, counts = np.unique(meta['halo'][indices], return_counts=True)
        if (seen.intersection(halos) or np.any(counts != 3) or len(np.unique(indices)) != len(indices)):
            raise ValueError('A Stage 5 partition duplicates or splits a snapshot halo')
        seen.update(halos)
        seen_rows.update(indices)
    if not smoke and seen_rows != set(np.flatnonzero(meta['fold'] >= 0)):
        raise ValueError('Stage 5 partitions do not cover the frozen development split')


def base_config(device, spec, smoke):
    config = read_json(BASE)
    config.update(device=device, precision='bf16' if device == 'cuda' else 'float32',
                  gpu_cache=device == 'cuda', pin_memory=device == 'cuda', max_epochs=spec['base_epochs'],
                  early_stopping=False, validation_every=1, profile=True,
                  stage3_shape=[100, 100], stage3_widths=read_json(ARCHITECTURE)['widths'],
                  stage3_features=False, condition_mass=False, condition_redshift=False)
    if smoke:
        config.update(threads=2, batch_size=4, rf_trees=3, rf_max_depth=8, rf_pixels_per_map=64, rf_jobs=1)
    return config


def plan(cache, out, device='cuda', smoke=False):
    spec = read_json(CONFIG)
    if smoke:
        spec.update(base_epochs=2, epochs=2)
    history = read_json(HISTORY)
    maps, meta, cohort = development_cache(cache, smoke, history)
    if maps.shape != (len(meta['fold']), 4, 100, 100):
        raise ValueError('Stage 5 requires the original four-channel spatial grid')
    groups = partitions(meta, spec, smoke)
    state = dict(spec=spec, config=base_config(device, spec, smoke), cohort=cohort, smoke=smoke,
                 heldout_scored=False, code_hashes=source_hashes(), config_hashes=config_hashes(),
                 cohort_hash=digest(Path(cache) / 'cohort.npz'),
                 roles={name: meta['row'][ix].tolist() for name, ix in groups.items()})
    state['protocol_id'] = fingerprint(state)
    path = Path(out) / 'plan.json'
    with locked(Path(out) / 'plan.lock'):
        if path.is_file():
            if read_json(path) != state:
                raise ValueError('Stage 5 is frozen. Select a new run directory for different inputs')
        else:
            if any(p.name != 'plan.lock' for p in path.parent.iterdir()):
                raise ValueError('Initialize Stage 5 in an empty run directory')
            write_json(path, state)
    return state


def compatible_sources(previous, current):
    if previous == current:
        return True
    # The reviewed formal-CV extension leaves the original fit behavior as the default.
    if not SOURCE_REVISION.is_file():
        return False
    revision = read_json(SOURCE_REVISION)
    changes = {k for k in previous.keys() | current.keys() if previous.get(k) != current.get(k)}
    return (changes == revision['before'].keys() == revision['after'].keys()
            and all(previous.get(k) == revision['before'][k] and current.get(k) == revision['after'][k]
                    for k in changes))


def check_plan(out):
    state = read_json(Path(out) / 'plan.json')
    if (fingerprint({k: v for k, v in state.items() if k != 'protocol_id'}) != state['protocol_id']
            or not compatible_sources(state['code_hashes'], source_hashes())
            or state['config_hashes'] != config_hashes()):
        raise ValueError('Stage 5 plan or source hash changed')
    return state


def context(cache, out):
    state = check_plan(out)
    maps, meta, cohort = development_cache(cache, state['smoke'], read_json(HISTORY))
    groups = partitions(meta, state['spec'], state['smoke'])
    if (digest(Path(cache) / 'cohort.npz') != state['cohort_hash'] or cohort != state['cohort']
            or any(meta['row'][ix].tolist() != state['roles'][name] for name, ix in groups.items())):
        raise ValueError('Stage 5 cohort or exact row assignments changed')
    return state, maps, meta, groups


def geometry(state):
    return Geometry((100, 100), state['config']['radial_bin_width'])
