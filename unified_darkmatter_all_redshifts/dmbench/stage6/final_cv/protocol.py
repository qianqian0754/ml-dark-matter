"""Immutable plans and a development-only view of the existing cache."""
from dataclasses import dataclass
from pathlib import Path
import math

import numpy as np
import torch

from ...io import digest, read_json, write_json
from ...pipeline import fingerprint
from ...stage4 import locked, publish_directory
from ...stage5.experiment import receipt, verify_receipt
from ...stage5.protocol import geometry
from ...stage5_cv.protocol import check_cache, check_plan
from ..padt.model import RADIAL
from ..padt.physics import TERMS
from ..padt.protocol import fit_statistics
from ..padt_v2.protocol import CONFIG_V2_1, DevelopmentMaps, MATCHED

HERE = Path(__file__).resolve().parent
CONFIG = HERE.parents[2]/'configs/stage6_final_cv_v1.json'
EXPERIMENT = 'stage6_final_cv_v1'
OLD = (RADIAL,MATCHED,*read_json(CONFIG_V2_1)['objectives'])
ASSIGNMENTS = ((4,(1,2,3)),(0,(2,3,4)),(1,(0,3,4)),(2,(0,1,4)),(3,(0,1,2)))
HISTORICAL = ('rf','unet','e1-full','h1','h2-full')
TV = ('padt-radial','padt-tv-001','padt-tv-0025','padt-tv-005','padt-tv-low','padt-tv-strong')
BALANCE = ('padt-tv-low','padt-balance-05','padt-balance-02','padt-balance-01','padt-balance-00')
INDIVIDUAL = ('padt-tv-low','padt-tv-low-hf','padt-tv-low-mass')
MULTI = ('padt-tv-low','padt-multi-reconstruction','padt-multi-balanced','padt-multi-physical','padt-physics-first')
GROUPS = {
    'A-historical':('identity',*HISTORICAL),
    'B-architecture':(MATCHED,'p4',RADIAL,'padt-fixed','padt-adaptive','padt-radial'),
    'C-tv':TV,
    'D-balance':BALANCE,
    'E-individual':(*INDIVIDUAL,'padt-physics','padt-physics-first'),
    'F-multi':MULTI,
}


@dataclass(frozen=True)
class Source:
    maps: object
    meta: dict
    geometry: object
    cv: Path
    historical: dict


def manifest(smoke=False):
    spec = read_json(CONFIG)
    cfg = read_json(CONFIG_V2_1)
    expected = dict(seed=433, epochs=30, batch_size=16, learning_rate=.001, min_learning_rate=.00001,
                    transfer_learning_rate=.0001, transfer_min_learning_rate=.000001, weight_decay=.0001,
                    gradient_clip=2., augmentation='rot4', radial_transfer_min_reduction=.02)
    if any(cfg[k] != v for k,v in expected.items()):
        raise ValueError('Frozen training conditions differ from configs/stage6_padt_v2_1.json')
    if (spec['experiment'] != EXPERIMENT
            or spec['monitor_by_outer'] != [a[0] for a in ASSIGNMENTS] or len(spec['new_objectives']) != 12):
        raise ValueError('Invalid Final CV configuration')
    nominal = {RADIAL:[0,1,0,0,0], MATCHED:[1,0,0,0,0], **cfg['objectives'], **spec['new_objectives']}
    factors = {name:next((total/math.fsum(w) for prefix,total in spec['fixed_coefficient_sums'].items()
                          if name.startswith(prefix)),1.) for name,w in nominal.items()}
    effective = {name:[x*factors[name] for x in w] for name,w in nominal.items()}
    if len(nominal)!=21:
        raise ValueError('Final CV requires exactly 21 training tasks')
    cfg['objectives'] = {k:effective[k] for k in nominal if k not in (RADIAL,MATCHED)}
    if smoke:
        cfg['epochs'] = 1
    return cfg, nominal, factors, effective


def validate_triplets(meta, indices):
    for halo in np.unique(meta['halo'][indices]):
        group = indices[meta['halo'][indices]==halo]
        if sorted(meta['projection'][group]) != [0,1,2] or len(np.unique(meta['fold'][group])) != 1:
            raise ValueError(f'Incomplete or cross-fold snapshot halo {halo}')


def split(meta, outer, smoke_outer=None):
    if outer not in range(5):
        raise ValueError('Only development folds 0–4 are allowed')
    monitor, fit = ASSIGNMENTS[outer]
    groups = dict(fit=np.flatnonzero(np.isin(meta['fold'],fit)), monitor=np.flatnonzero(meta['fold']==monitor),
                  outer=np.flatnonzero(meta['fold']==outer))
    if smoke_outer is not None:
        for name, folds in [('fit',fit),('monitor',(monitor,))]:
            idx = groups[name]
            halos = [np.unique(meta['halo'][idx][meta['fold'][idx]==f])[0] for f in folds]
            groups[name] = idx[np.isin(meta['halo'][idx],halos)]
        groups['outer'] = groups['outer'][np.isin(meta['row'][groups['outer']], smoke_outer)]
    seen = set()
    for name, idx in groups.items():
        if len(idx)==0 or seen.intersection(meta['halo'][idx]) or np.any(meta['fold'][idx]<0):
            raise ValueError(f'Empty, overlapping or held-out {name} role')
        validate_triplets(meta,idx)
        seen.update(meta['halo'][idx])
    return groups


def inventory():
    from ...stage5_cv.protocol import code
    stage6 = HERE.parent
    return {**code(), **{str(p.relative_to(stage6)):digest(p) for p in
                         sorted((*stage6.glob('*.py'),*stage6.glob('padt/*.py'),
                                 *stage6.glob('padt_v2/*.py'),*HERE.glob('*.py')))}}


def open_source(cache, cv, smoke):
    historical = check_plan(cv)
    if historical['mode'] != ('smoke' if smoke else 'cv') or historical['smoke'] != smoke:
        raise ValueError('Use the corresponding frozen Stage 5 development plan, never a held-out run')
    maps, meta = check_cache(cache,historical)
    folds = meta['fold']
    dev = np.flatnonzero(folds>=0)
    if len(np.unique(meta['row'])) != len(folds):
        raise ValueError('Dataset row IDs are not unique')
    if not smoke and ([int((folds==i).sum()) for i in (-1,0,1,2,3,4)] != [624,498,501,501,501,501]
                      or len(np.unique(meta['halo'][dev]))!=834
                      or len(np.unique(meta['halo'][folds==-1]))!=208):
        raise ValueError('Development/held-out counts differ from the frozen dataset')
    validate_triplets(meta,dev)
    return Source(DevelopmentMaps(maps,folds),meta,geometry(historical),cv,historical)


def check_fingerprint(state):
    if fingerprint({k:v for k,v in state.items() if k!='protocol_id'}) != state['protocol_id']:
        raise ValueError('Frozen experiment plan fingerprint mismatch')
    return state


def prepare(cache, cv, legacy, out, device, smoke, initialize=False):
    paths = [cache,cv]+([legacy] if legacy else [])
    if any(out.resolve().is_relative_to(p.resolve()) or p.resolve().is_relative_to(out.resolve()) for p in paths):
        raise ValueError('Final CV output must be separate from every source archive')
    source = open_source(cache,cv,smoke)
    cfg, nominal, factors, effective = manifest(smoke)
    groups = [split(source.meta,f,source.historical['folds'][str(f)]['roles']['outer'] if smoke else None)
              for f in range(5)]
    state = dict(experiment=EXPERIMENT, smoke=smoke, device=device, heldout_scored=False, config=cfg,
                 runtime=dict(torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda),
                 config_sha256=digest(CONFIG), base_config_sha256=digest(CONFIG_V2_1), source_hashes=inventory(),
                 stage5_cv=source.historical['protocol_id'], cohort_sha256=source.historical['cohort_hash'],
                 source_paths=dict(cache=str(cache.resolve()),cv=str(cv.resolve()),
                                   legacy=str(legacy.resolve()) if legacy else None),
                 tasks=list(nominal), nominal=nominal, global_factors=factors,effective=effective,
                 folds=[{k:source.meta['row'][v].tolist() for k,v in split_.items()} for split_ in groups])
    plan = out/'plan.json'
    if initialize and not plan.exists():
        with locked(out/'plan.lock'):
            if not plan.exists():
                if any(p.name not in ('plan.lock','logs') for p in out.iterdir()):
                    raise ValueError('Use a new empty Final CV run root')
                write_json(plan,dict(state,protocol_id=fingerprint(state)))
    state['protocol_id'] = fingerprint(state)
    if state!=check_fingerprint(read_json(plan)):
        raise ValueError('Final CV sources, runtime, cohort or paths differ from the frozen plan')
    return source,state,groups


def fold_state(state, fold):
    rows = state['folds'][fold]
    return dict(state, protocol_id=fingerprint([state['protocol_id'],fold]), fold=fold, rows=rows,
                row_sha256={r:fingerprint(idx) for r,idx in rows.items()})


def fold_root(out, fold):
    return out/f'fold{fold}'


def normalization(raw, device):
    # The specification and existing numerator clamp coincide in the supported domain.
    if raw[0]<1e-6:
        raise ValueError('Protocol conflict: P4 Log MAE is below epsilon. v2.1 clamps the numerator in padt_v2/train.py:fit')
    reference = torch.as_tensor(raw,device=device).clamp_min(1e-6)
    return (reference[0]/reference).tolist()


def statistics(source, root, state, fit, initialize=False):
    dest = root/'statistics'
    if initialize and not dest.exists():
        with locked(root/'statistics.lock'):
            if not dest.exists():
                with publish_directory(dest) as tmp:
                    stats, origin = None, None
                    legacy = state['source_paths']['legacy']
                    if legacy and state['fold']==0 and not state['smoke']:
                        from .archives import audit_old_plan, reusable_statistics, stage5_markers
                        try:
                            old = audit_old_plan(Path(legacy),state,*stage5_markers(source,0))
                            archived, sha, norm = reusable_statistics(Path(legacy),old)
                            if normalization(archived['loss_reference'],state['device'])!=norm['scales']:
                                raise ValueError('Historical preprocessing reference scale differs under this runtime')
                            stats = archived
                            origin = dict(protocol_id=old['protocol_id'], fit_statistics_sha256=sha)
                        except (OSError,ValueError,KeyError,TypeError):
                            # The reuse audit records the incompatibility and decides affected fits.
                            pass
                    if stats is None:
                        stats = fit_statistics(source,fit,state['config'])
                    write_json(tmp/'fit.json',stats)
                    write_json(tmp/'loss_normalization.json',dict(terms=list(TERMS),
                               fit_row_sha256=state['row_sha256']['fit'],
                               scales=normalization(stats['loss_reference'],state['device']),reused_from=origin))
                    receipt(tmp,state,('fit.json','loss_normalization.json'),fit_rows=state['rows']['fit'])
    marker = verify_receipt(dest,state)
    if marker['fit_rows'] != state['rows']['fit']:
        raise ValueError('Fit statistics use a different training partition')
    stats = read_json(dest/'fit.json')
    norm = read_json(dest/'loss_normalization.json')
    if norm['scales']!=normalization(stats['loss_reference'],state['device']):
        raise ValueError('Invalid frozen loss normalization')
    return stats, marker['artifacts']['fit.json'], norm['scales']
