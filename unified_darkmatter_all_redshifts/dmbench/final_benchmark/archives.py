"""Read-only audit of completed development forecasts and optional historical sources."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from ..benchmark import completion, folder_for
from ..classical import classical_predict
from ..io import digest, read_json
from ..models import conditioning_keys
from ..neural import project_positive
from ..stage4_preflight import source_plan
from ..stage5.experiment import verify_receipt
from ..stage5.protocol import HISTORY
from ..stage5_cv.metrics import validate_density
from ..stage6.final_cv.archives import baseline, read_forecast, stage5_markers
from ..stage6.final_cv.protocol import (CONFIG as CV_CONFIG, CONFIG_V2_1, EXPERIMENT, HISTORICAL,
                                       check_fingerprint, fold_root, fold_state, inventory, manifest, open_source, split)
from ..stage6.final_cv.workflow import checkpoint

COUNTS = (498,501,501,501,501)
HISTORICAL_OPTIONAL = ('gaussian','cnn')
PROTOCOLS = {
    'identity':'CDM identity · deterministic baseline',
    'gaussian':'Historical Gaussian · fixed sigma-4 log smoothing, deterministic',
    'cnn':'Historical CNN · image-only log-ratio regression',
    'rf':'Historical RF · fitted on all four non-outer development folds',
    'unet':'Historical Original U-Net · fixed epoch 80 on four non-outer folds',
    'e1-full':'Historical Stage 3 E1 · fixed epoch 80 on four non-outer folds',
    'h1':'Historical Stage 5 H1 · image-only experts and leakage-safe inner calibration',
    'h2-full':'Historical Stage 5 H2-full · image-only refinement with inner-monitor checkpoint',
    'p4':'Final CV empirical P4 · fit-only annular prior baseline',
    'radial-expert':'Final CV radial expert · three fit folds, monitor-selected radial checkpoint',
    'matched-unet':'Final CV matched U-Net · three fit folds, fixed final epoch',
}


def protocol_label(model, smoke=False):
    if smoke and model in ('rf','unet','e1-full'):
        return 'Stage 5 smoke baseline · reduced fit, '+('fixed epoch 2' if model!='rf' else 'Random Forest')
    return PROTOCOLS.get(model,'Final CV PADT · three fit folds, fixed final epoch')


def eligibility(models, smoke=False):
    return {m:dict(eligible=m not in ('identity','gaussian','p4'),
                   reasons=[] if m not in ('identity','gaussian','p4') else ['deterministic_baseline'],
                   training_protocol=protocol_label(m,smoke)) for m in models}


def mirrored_path(path, archive_root):
    original = Path(path)
    if archive_root is None:
        return original
    if not original.is_absolute() or '..' in original.parts:
        raise ValueError(f'Expected a canonical absolute archive path: {path}')
    return archive_root/original.relative_to('/')


def local_baseline_inputs(source, fold, marker, archive_root):
    """Rebase the reader inputs only, after validation of the original plans and receipts."""
    if archive_root is None:
        return source, marker

    def rebase(entry):
        return dict(entry, path=str(mirrored_path(entry['path'],archive_root)),
                    checks={str(mirrored_path(p,archive_root)):sha for p,sha in entry['checks'].items()})

    folds = dict(source.historical['folds'])
    bound = folds[str(fold)]
    folds[str(fold)] = dict(bound,reuse={name:rebase(entry) for name,entry in bound['reuse'].items()})
    if marker.get('archive_rf') is not None:
        marker = dict(marker,archive_rf=rebase(marker['archive_rf']))
    return replace(source,historical=dict(source.historical,folds=folds)), marker


class Audit:
    def __init__(self, run, cv, cache, smoke, historical=None, archive_root=None):
        self.run, self.smoke, self.archive_root = run, smoke, archive_root
        self.state = state = check_fingerprint(read_json(run/'plan.json'))
        self.source = open_source(cache,cv,smoke)
        self.meta = self.source.meta
        st5 = self.source.historical
        expected = manifest(smoke)
        if (state['experiment']!=EXPERIMENT or state['heldout_scored'] or state['smoke']!=smoke
                or state['source_hashes']!=inventory() or state['config_sha256']!=digest(CV_CONFIG)
                or state['base_config_sha256']!=digest(CONFIG_V2_1)
                or state['stage5_cv']!=st5['protocol_id'] or state['cohort_sha256']!=st5['cohort_hash']
                or (state['config'],state['nominal'],state['global_factors'],state['effective'])!=expected
                or state['tasks']!=list(expected[1])):
            raise ValueError('Final CV plan, frozen implementation, dataset or Stage 5 source differs')
        report = verify_receipt(run/'report',state)
        provenance = read_json(run/'report/provenance.json')
        models = ('identity',*HISTORICAL,'matched-unet','p4',*(n for n in state['tasks'] if n!='matched-unet'))
        if (provenance['plan']!=state or report['heldout_scored'] or report['folds']!=5
                or report['trained_configurations']!=21 or provenance['primary_models']!=list(models)
                or len(provenance['forecast_receipts'])!=5):
            raise ValueError('Final CV report does not attest complete OOF forecasts for all 28 models')
        self.models = models
        self.markers = provenance['forecast_receipts']
        self.groups = [split(self.meta,f,st5['folds'][str(f)]['roles']['outer'] if smoke else None)
                       for f in range(5)]
        if [{k:self.meta['row'][idx].tolist() for k,idx in g.items()} for g in self.groups]!=state['folds']:
            raise ValueError('Final CV roles differ from the frozen development split')
        outer = np.concatenate([g['outer'] for g in self.groups])
        self.halos = np.unique(self.meta['halo'][outer].astype(str))
        if (len(np.unique(self.meta['row'][outer]))!=len(outer) or len(outer)!=len(self.halos)*3
                or any(self.meta['fold'][outer]<0) or (not smoke and
                   (tuple(len(g['outer']) for g in self.groups)!=COUNTS or len(self.halos)!=834
                    or set(self.meta['redshift'][outer])!={0.,.125,.25,.375}))):
            raise ValueError('Invalid development OOF coverage or redshift strata')
        self.summary = dict(final_cv_protocol=state['protocol_id'],stage5_protocol=st5['protocol_id'],
                            final_cv_plan_sha256=digest(run/'plan.json'),
                            final_cv_report_receipt_sha256=digest(run/'report/complete.json'),
                            cohort_sha256=st5['cohort_hash'],final_cv_models=list(models),
                            rows=len(outer),halos=len(self.halos),heldout_scored=False,smoke=smoke,
                            sidm_channels_cm2_g=[.1,.3,1.],projections_per_halo=3,
                            redshifts=sorted(set(self.meta['redshift'][outer].tolist())),
                            prediction_representation='Positive finite native linear projected density',
                            outer_counts=[len(g['outer']) for g in self.groups],folds=[],optional={})
        self.optional = self.check_optional(historical)

    def check_optional(self, root):
        found = {}
        for name in HISTORICAL_OPTIONAL:
            if self.smoke or root is None:
                self.summary['optional'][name] = dict(available=False,
                    reasons=['No historical archive for the reduced smoke cohort' if self.smoke else
                             'Historical benchmark directory was not supplied'])
                continue
            accepted, errors = [], []
            try:
                pin = read_json(HISTORY)
                old = source_plan(root,pin['benchmark_protocol'],self.summary['cohort_sha256'])
                receipt = read_json(root/'results/benchmark_provenance.json')
                if (receipt['protocol_id']!=old['protocol_id'] or receipt['heldout_scored']
                        or receipt['cohort']!=old['cohort'] or receipt['jobs']!=old['jobs']):
                    raise ValueError('Historical report and benchmark plan disagree')
            except (OSError,KeyError,ValueError) as exc:
                self.summary['optional'][name] = dict(available=False,reasons=[str(exc)])
                continue
            for f,g in enumerate(self.groups):
                try:
                    accepted.append(optional_fold(root,old,self.source,name,f,g['outer']))
                except (OSError,KeyError,ValueError,RuntimeError) as exc:
                    errors.append(f'Fold {f}: {exc}')
            self.summary['optional'][name] = dict(available=not errors,reasons=errors,folds=accepted,
                                                  protocol=old['protocol_id'],plan_sha256=digest(root/'benchmark_plan.json'))
            if not errors:
                found[name] = accepted
        return found

    def predictions(self, fold):
        state = fold_state(self.state,fold)
        root = fold_root(self.run,fold)
        folder = root/'forecast'
        marker = verify_receipt(folder,state)
        idx = self.groups[fold]['outer']
        ids = self.meta['row'][idx]
        if (marker!=self.markers[fold] or marker['heldout_scored'] or marker['rows']!=ids.tolist()
                or set(marker['artifacts'])!={f'{n}.npz' for n in self.models}|{'historical.json'}):
            raise ValueError(f'Final CV Fold {fold} receipt or model inventory changed')
        h1,_ = stage5_markers(self.source,fold)
        source, h1 = local_baseline_inputs(self.source,fold,h1,self.archive_root)
        checkpoint_state = state
        if state['source_paths']['legacy'] and self.archive_root is not None:
            legacy = mirrored_path(state['source_paths']['legacy'],self.archive_root)
            checkpoint_state = dict(state,source_paths=dict(state['source_paths'],legacy=str(legacy)))
        stats = verify_receipt(root/'statistics',state)
        if stats['fit_rows']!=state['rows']['fit']:
            raise ValueError('Fold preprocessing used different fit rows')
        stats_hash = stats['artifacts']['fit.json']
        published = read_json(folder/'historical.json')
        audit = dict(fold=fold,forecast_receipt_sha256=digest(folder/'complete.json'),models={})
        self.summary['folds'].append(audit)
        for n in self.models:
            path = folder/f'{n}.npz'
            p,_,_,tag = read_forecast(path,self.meta,idx,fold,n)
            origin,epoch = state['protocol_id'],None
            if n in HISTORICAL:
                historical,expected = baseline(source,fold,n,ids,h1)
                if (published[n]['checkpoint']!=expected or published[n]['protocol']!=self.source.historical['protocol_id']
                        or p.dtype!=historical.dtype or not np.array_equal(p,historical)):
                    raise ValueError(f'{n} Fold {fold} differs from its verified Stage 5 predictions')
                origin = self.source.historical['protocol_id']
            elif n=='identity':
                expected = 'cdm-identity'
                if not np.array_equal(p,np.broadcast_to(self.source.maps[idx,0][:,None],p.shape)):
                    raise ValueError('Identity archive differs from native CDM')
            elif n=='p4':
                expected = stats_hash
            else:
                _,entry = checkpoint(root,checkpoint_state,n,'best_radial' if n=='radial-expert' else 'final')
                identity = entry.get('identity',entry)
                if (identity['model']!=n or identity['stats_sha256']!=stats_hash
                        or identity['config_sha256'] not in (state['config_sha256'],state['base_config_sha256'])
                        or identity['row_sha256']!={k:state['row_sha256'][k] for k in ('fit','monitor')}
                        or (n!='radial-expert' and entry['epoch']!=state['config']['epochs'])):
                    raise ValueError(f'{n} Fold {fold} checkpoint violates the frozen primary policy')
                expected,epoch = entry['sha256'],entry['epoch']
                origin = identity['protocol_id']
            if tag!=expected:
                raise ValueError(f'{n} Fold {fold} archive checkpoint ID differs from the verified source')
            audit['models'][n] = dict(archive_sha256=marker['artifacts'][path.name],checkpoint_id=tag,
                                      checkpoint_epoch=epoch,source_protocol=origin,training_protocol=protocol_label(n,self.smoke))
            yield n,p
        for n,entries in self.optional.items():
            entry = entries[fold]
            path = Path(entry['archive'])
            if digest(path)!=entry['archive_sha256']:
                raise ValueError(f'Verified historical archive changed: {path}')
            with np.load(path,allow_pickle=False) as archive:
                yield n,archive[n]


def optional_fold(root, old, source, name, fold, idx):
    job, = [j for j in old['jobs'] if j['fold']==fold and j['name']==('classical' if name=='gaussian' else 'cnn')]
    folder = folder_for(root,job)
    path = folder/'predictions.npz'
    ids = source.meta['row'][idx]
    if name=='cnn':
        # Reject incompatible checkpoint provenance before requesting its prediction files.
        marker = read_json(folder/'complete.json')
        if (marker['protocol_id']!=old['protocol_id'] or marker['job']!=job
                or marker['validation_rows']!=ids.tolist()):
            raise ValueError('Missing completion marker or mismatched development rows')
        saved = torch.load(folder/'training/checkpoint.pt',weights_only=True,map_location='cpu')
        if saved['validation_rows']:
            raise ValueError(f'Archived CNN uses an outer-fold-selected checkpoint (epoch {saved["epoch"]}); '
                             'no leakage-safe OOF archive is attested')
    done = completion(root,old,job)
    if done is None or done['validation_rows']!=ids.tolist():
        raise ValueError('Missing completion marker or mismatched development rows')
    if name=='cnn':
        if (saved['epoch']!=old['epochs'] or saved['config']!=job['config']
                or saved['family']!='cnn' or saved['kind']!='log_ratio' or conditioning_keys(saved['config'])
                or saved['transform'].get('conditioning') or saved['seed']!=old['seed']
                or saved['train_rows']!=source.meta['row'][(source.meta['fold']>=0)&(source.meta['fold']!=fold)].tolist()
                or done.get('prediction_sha256')!=digest(path)):
            raise ValueError('CNN final checkpoint, input recipe or prediction checksum is not attested')
        checkpoint_id = digest(folder/'training/checkpoint.pt')
    else:
        spec = done['details']['gaussian']
        if spec!=dict(family='gaussian',domain='log10',sigma_pixels=4.):
            raise ValueError('Historical Gaussian is not the fixed CDM-only predictor')
        checkpoint_id = 'gaussian-log10-sigma4'
    with np.load(path,allow_pickle=False) as archive:
        if not np.array_equal(archive['row'],ids):
            raise ValueError('Historical archive rows are misaligned')
        p = archive[name]
    validate_density(p,(len(ids),3,100,100))
    if p.dtype.kind!='f':
        raise ValueError('Expected native floating-point densities')
    if name=='gaussian':
        # Old receipts predate per-file checksums. Verify every saved pixel via its fixed CDM-only recipe.
        x = source.maps[idx,0]
        check,_ = project_positive(x,classical_predict(spec,x,source.geometry),job['config']['positive_ratio_floor'])
        if not np.allclose(p,check,rtol=2e-13,atol=0):
            raise ValueError('Gaussian archive does not match the frozen CDM-only prediction')
    return dict(fold=fold,archive=str(path),archive_sha256=digest(path),checkpoint_id=checkpoint_id,
                completion_sha256=digest(folder/'complete.json'),rows=len(ids),training_protocol=protocol_label(name))
