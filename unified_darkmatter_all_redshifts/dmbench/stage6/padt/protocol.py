"""Frozen fold-0 screening roles and training-only physical/statistical data."""
from pathlib import Path

import numpy as np
import torch

from ...io import digest, read_json, write_json
from ...pipeline import fingerprint
from ...stage4 import locked, publish_directory
from ...stage5.experiment import receipt, verify_receipt
from ...stage5_cv.protocol import code as shared_code
from ..source import SEED, load_stage5, split_halos
from .physics import Objectives, Reconstruction, empirical_prior
from .model import RADIAL

HERE = Path(__file__).resolve().parent
CONFIG = HERE.parents[2] / 'configs' / 'stage6_padt_v1.json'
HYBRIDS = ('h1', 'h2-full')


def source_data(cache, cv, smoke):
    source = load_stage5(cache, cv, smoke)
    path = Path(cv)/'fold0/forecast/predictions.npz'
    with np.load(path, allow_pickle=False) as archive:
        if not np.array_equal(archive['row'], source.meta['row'][source.indices]):
            raise ValueError('Stage 5 hybrid comparisons must use the verified Stage 6 rows')
        peers = {name: archive[name] for name in HYBRIDS}
    return source, peers


def roles(source, config, smoke):
    meta = source.meta
    fit = np.flatnonzero(np.isin(meta['fold'], config['fit_folds']))
    monitor = np.flatnonzero(meta['fold'] == config['monitor_fold'])
    if smoke:
        def subset(rows, count):
            halos = meta['halo'][rows]
            return rows[np.isin(halos, np.unique(halos)[:count])]
        fit = np.sort(np.concatenate([subset(fit[meta['fold'][fit] == k], 3) for k in config['fit_folds']]))
        monitor = subset(monitor, 2)
    local = split_halos(source)
    groups = dict(fit=fit, monitor=monitor, **{k:source.indices[v] for k,v in local.items()})
    seen = set()
    for name, rows in groups.items():
        halos, counts = np.unique(meta['halo'][rows], return_counts=True)
        expected = {'fit':config['fit_folds'], 'monitor':[config['monitor_fold']],
                    'calibration':[0], 'assessment':[0]}[name]
        if (not len(rows) or np.any(counts != 3) or seen.intersection(halos)
                or not set(meta['fold'][rows]).issubset(expected)):
            raise ValueError('PADT roles must contain disjoint complete development halo triplets')
        seen.update(halos)
    return groups, local


def state_for(source, device):
    config = read_json(CONFIG)
    smoke = source.provenance['smoke']
    if smoke:
        config.update(epochs=2,batch_size=4,threads=2)
    if config['seed'] != SEED:
        raise ValueError('PADT-Net uses the original Stage 6 seed')
    groups, local = roles(source,config,smoke)
    legacy = HERE.parent
    files = {**shared_code(), **{f'padt/{p.name}':digest(p) for p in sorted(HERE.glob('*.py'))}}
    files.update({p.name:digest(p) for p in sorted(legacy.glob('*.py'))})
    state = dict(experiment='stage6-padt-v1', device=device, smoke=smoke, config=config,
                 config_sha256=digest(CONFIG), sources=files, stage5=source.provenance, heldout_scored=False,
                 tasks=[RADIAL,*config['objectives']],
                 rows={name:source.meta['row'][idx].tolist() for name,idx in groups.items()})
    return dict(**state, protocol_id=fingerprint(state)), groups, local


def prepare_plan(source, out, device):
    out = Path(out)
    state, groups, local = state_for(source, device)
    with locked(out/'plan.lock'):
        if (out/'plan.json').exists():
            if state != read_json(out/'plan.json'):
                raise ValueError('Frozen PADT-Net plan differs from data, code, configuration or device')
        else:
            if any(p.name!='plan.lock' for p in out.iterdir()):
                raise ValueError('Use a new empty PADT-Net experiment directory')
            write_json(out/'plan.json',state)
    return state, groups, local


@torch.no_grad()
def fit_statistics(source, indices, config):
    prior = empirical_prior(source.maps, source.meta, indices, source.geometry)
    ring = Reconstruction()
    objective = Objectives(ring,config['sigma'])
    feature_rows, losses = [], []
    total = square = 0.
    for rows in np.array_split(indices,max(1,(len(indices)+15)//16)):
        maps = source.maps[rows]
        log = np.log10(maps[:,0].astype(np.float64,copy=False))
        total += log.sum()
        square += (log**2).sum()
        x = torch.from_numpy(maps[:,:1].astype(np.float32))
        y = torch.from_numpy(maps[:,1:].astype(np.float32))
        feature_rows.append(ring.features(x).numpy())
        estimate, _ = ring.normalize(x.expand(-1,3,-1,-1), x, torch.as_tensor(prior,dtype=x.dtype))
        losses.append(objective(x,y,estimate).numpy()*len(rows))
    features = np.concatenate(feature_rows).astype(np.float64)
    n = len(indices)
    mean = total/(n*10000)
    std = np.sqrt(max(1e-12,square/(n*10000)-mean**2))
    return dict(prior=prior.tolist(), feature_mean=features.mean(0).tolist(),
                feature_std=np.maximum(features.std(0),1e-5).tolist(),
                log_mean=float(mean), log_std=float(std), loss_reference=(np.sum(losses,axis=0)/n).tolist())


def statistics(source, out, state, fit_rows):
    folder = Path(out)/'statistics'
    with locked(Path(out)/'statistics.lock'):
        if not folder.exists():
            with publish_directory(folder) as tmp:
                fitted = fit_statistics(source,fit_rows,state['config'])
                write_json(tmp/'fit.json',fitted)
                receipt(tmp,state,('fit.json',),fit_rows=state['rows']['fit'])
        marker = verify_receipt(folder,state)
        if marker['fit_rows'] != state['rows']['fit']:
            raise ValueError('Training statistics use a different fit partition')
        return read_json(folder/'fit.json'), marker['artifacts']['fit.json']
