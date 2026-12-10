"""Read-only provenance audits for legacy weights and development forecasts."""
import numpy as np
import torch

from ...io import digest, read_json
from ...npz_storage import write_npz_atomic
from ...pipeline import fingerprint
from ...stage5.experiment import verify_receipt
from ...stage5_cv.archives import checkpoint_info, rf_forecast, verify
from ...stage5_cv.metrics import validate_density
from ..padt import protocol as padt_v1
from ..padt.model import RADIAL
from ..padt.physics import TERMS
from ..padt_v2.gradient_diagnostics import Events
from ..padt_v2.protocol import CONFIG_V2_1, MATCHED
from ..padt_v2.train import catalog, category, read_checkpoint, references
from ..padt_v2.selection import radial_decision
from ..source import checkpoint_provenance
from .protocol import HISTORICAL, OLD, check_fingerprint


def audit_old_plan(legacy, state, forecast_receipt, report_receipt):
    old = check_fingerprint(read_json(legacy/'plan.json'))
    shared = {**padt_v1.shared_code(),
              **{f'padt/{p.name}':digest(p) for p in padt_v1.HERE.glob('*.py')},
              **{p.name:digest(p) for p in padt_v1.HERE.parent.glob('*.py')}}
    base = {p.name:digest(p) for p in (padt_v1.HERE.parent/'padt_v2').glob('*.py')}
    if (old['experiment']!='stage6-padt-v2.1' or old['heldout_scored'] or old['smoke']
            or old['device']!='cuda' or old['config']!=read_json(CONFIG_V2_1)
            or old['config_sha256']!=digest(CONFIG_V2_1)
            or old['source_sha256']!=shared or old['v2_sha256']!=base
            or old['rows']['fit']!=state['rows']['fit'] or old['rows']['monitor']!=state['rows']['monitor']
            or old['row_sha256']['fit']!=state['row_sha256']['fit']
            or {k:old['runtime'][k] for k in state['runtime']}!=state['runtime']):
        raise ValueError('Historical Fold 0 training roles, v2.1 sources, settings or runtime differ')
    provenance = old['stage5']
    if (provenance['stage5_protocol']!=state['stage5_cv'] or provenance['cohort_hash']!=state['cohort_sha256']
            or provenance['row']!=state['rows']['outer'] or provenance['heldout_scored']
            or provenance['forecast_sha256']!=forecast_receipt['artifacts']['predictions.npz']
            or provenance['stage5_report_sha256']!=report_receipt['artifacts']['provenance.json']):
        raise ValueError('Historical Fold 0 dataset and development forecast provenance differ')
    return old


def reusable_statistics(legacy, old):
    folder = legacy/'statistics'
    stats_marker = verify_receipt(folder,old)
    stats = read_json(folder/'fit.json')
    stats_hash = stats_marker['artifacts']['fit.json']
    if stats_marker['fit_rows']!=old['rows']['fit']:
        raise ValueError('Historical preprocessing used different fit projections')
    norm_path = legacy/'loss_normalization'
    marker = verify_receipt(norm_path,old)
    norm = read_json(norm_path/'scales.json')
    if (norm['fit_statistics_sha256']!=stats_hash or norm['fit_partition_sha256']!=old['row_sha256']['fit']
            or norm['fit_only_p4_raw']!=stats['loss_reference'] or norm['loss_names']!=list(TERMS)
            or norm['prior_sha256']!=fingerprint(stats['prior'])):
        raise ValueError('Historical fit and normalization provenance differ')
    return stats,stats_hash,dict(norm,sha256=marker['artifacts']['scales.json'])


def audit_reuse(legacy, state, stats, stats_hash, scales, forecast_receipt, report_receipt, source):
    """Each task reports an exact acceptance or incompatibility reason."""
    if legacy is None or state['smoke'] or state['fold']!=0:
        return {n:dict(eligible=False, reason='No formal Fold 0 training source for this scope') for n in OLD}
    try:
        old = audit_old_plan(legacy,state,forecast_receipt,report_receipt)
        old_stats, old_hash, norm = reusable_statistics(legacy,old)
        if (stats!=old_stats or stats_hash!=old_hash or scales!=norm['scales']):
            raise ValueError('Fold 0 fit statistics or reference scales differ')
    except (OSError,KeyError,ValueError,TypeError) as exc:
        return {n:dict(eligible=False,reason=str(exc)) for n in OLD}

    def checked(name, key):
        info = catalog(legacy,old,name,old_hash)
        path = legacy/'training'/name/'latest.pt'
        saved = torch.load(path,weights_only=True,map_location='cpu')
        entry = category(info,key)
        if ([h['epoch'] for h in saved['history']]!=list(range(1,31))
                or saved['scheduler']['last_epoch']!=30 or saved['identity']['precision']!='torch.bfloat16'
                or any(entry['row_sha256'][role]!=state['row_sha256'][role] for role in ('fit','monitor'))
                or entry['config_sha256']!=old['config_sha256']
                or (name!=RADIAL and entry['epoch']!=30)):
            raise ValueError('Historical checkpoint is missing the fixed horizon, precision or role attestations')
        read_checkpoint(legacy,entry)
        return info, entry

    results = {}
    for name in OLD:
        try:
            sets, entry = checked(name,'best_radial' if name==RADIAL else 'final')
            if name not in (RADIAL,MATCHED):
                ref = references(legacy,old,old_hash)
                ri = ref['radial']
                expected = radial_decision(ri['empirical_prior_radial_mae_pp'],ri['pretrained_radial_mae_pp'],old['config'])
                if (any(ri[k]!=v for k,v in expected.items()) or entry['references']!=ref['hashes']
                        or entry['loss_normalization_sha256']!=norm['sha256']
                        or not all(results[n]['eligible'] for n in (RADIAL,MATCHED))):
                    raise ValueError('Verified dependencies, radial transfer or normalization do not match')
            result = dict(eligible=True, reason='Verified Fold 0 training and checkpoint', entry=entry,
                          source_protocol=old['protocol_id'], source_catalog=sets)
            # Diagnostic availability is independent of weight eligibility.
            if name in old['diagnostics']['models']:
                try:
                    reader = Events(legacy/'training'/name/'diagnostics',old,name,source,norm)
                    latest = torch.load(legacy/'training'/name/'latest.pt',weights_only=True,map_location='cpu')
                    stamps = reader.committed(latest)
                    result['diagnostic_sha256'] = {str(e):digest(reader.path(e)) for e,stamp in stamps.items()
                                                  if reader.read(e,stamp)}
                except (OSError,KeyError,ValueError,TypeError) as exc:
                    result['diagnostic_unavailable'] = str(exc)
            results[name] = result
        except (OSError,KeyError,ValueError,TypeError,StopIteration,RuntimeError) as exc:
            results[name] = dict(eligible=False, reason=str(exc) or 'Required checkpoint category is missing')
    return results


def stage5_markers(source, fold):
    state = source.historical
    root = source.cv/f'fold{fold}'
    marker = verify_receipt(root/'forecast',state)
    report = verify_receipt(source.cv/'report',state)
    provenance = read_json(source.cv/'report/provenance.json')
    if (report['heldout_scored'] or provenance['heldout_scored'] or provenance['protocol_id']!=state['protocol_id']
            or provenance['cohort_hash']!=state['cohort_hash'] or provenance['forecasts'][str(fold)]!=marker):
        raise ValueError('Historical forecast does not match the completed development report')
    return marker,report


def baseline(source, fold, name, ids, marker):
    state = source.historical
    root = source.cv/f'fold{fold}'
    fold_spec = state['folds'][str(fold)]
    reuse, roles = fold_spec['reuse'], fold_spec['roles']
    if ids.tolist()!=roles['outer'] or marker['rows']!=ids.tolist() or name not in state['models']:
        raise ValueError('Historical forecast is missing or misaligned')
    train = (source.meta['row'][(source.meta['fold']>=0)&(source.meta['fold']!=fold)].tolist()
             if not state['smoke'] else sorted(r for role in ('base','fit','monitor','calibration') for r in roles[role]))
    if set(train).intersection(ids):
        raise ValueError('Historical training included the outer-fold projections')
    if name=='unet':
        saved = checkpoint_provenance(root,{**state,**fold_spec},train,ids.tolist())
        cp = saved['sha256']
    elif name in reuse and name=='rf':
        item = reuse[name]
        if item['mode']!='unselected_rf_forecast' or marker['archive_rf']!=item:
            raise ValueError('Historical forest receipt lacks fixed estimator provenance')
        return rf_forecast(item,ids), item['checks'][item['path']]
    elif name in ('rf','e1-full'):
        if name in reuse:
            item = reuse[name]
            expected = item['identity']
            if (item['mode']!='fixed_epoch80_weights' or expected['train_rows']!=train
                    or expected['validation_rows']!=ids.tolist() or expected['family']!='residual'):
                raise ValueError('Historical E1 checkpoint is incompatible with fixed epoch-80 evaluation')
            verify(item)
            checkpoint_info(item['path'],expected)
            cp = item['checks'][item['path']]
        else:
            folder = root/f'train-{name}'
            done = verify_receipt(folder,state)
            if done['train_rows']!=train:
                raise ValueError('Historical baseline training rows differ')
            if name=='e1-full':
                cp = done['artifacts']['checkpoint.pt']
                saved = torch.load(folder/'checkpoint.pt',weights_only=True,map_location='cpu')
                if (saved['epoch']!=state['spec']['base_epochs'] or saved['validation_rows']
                        or saved['train_rows']!=train or saved['family']!='residual'
                        or saved['kind']!='log_ratio' or saved['transform'].get('conditioning')):
                    raise ValueError('Historical E1 is not the fixed-epoch image-only model')
            else:
                cp = done['artifacts']['forest.joblib']
    else:
        cal = verify_receipt(root/'calibration',state)
        if cal['calibration_rows']!=roles['calibration'] or cal['alpha']!=marker['h1_alpha']:
            raise ValueError('Historical H1 calibration differs or used outer targets')
        for component in ('e1','rf'):
            done = verify_receipt(root/component,state)
            if done['train_rows']!=roles['base'] or done['artifacts']!=cal['source_artifacts'][component]:
                raise ValueError('Historical H1 component was fitted on other rows')
        if set(ids).intersection(r for role in ('base','fit','monitor','calibration') for r in roles[role]):
            raise ValueError('Historical hybrid used outer rows for fitting or selection')
        cp = digest(root/'calibration/complete.json')
        if name=='h2-full':
            done = verify_receipt(root/name,state)
            saved = torch.load(root/name/'latest.pt',weights_only=True,map_location='cpu')
            identity = saved['identity']
            if (done['calibration_hash']!=cal['artifacts']['predictions.npz']
                    or identity['calibration_hash']!=done['calibration_hash']
                    or identity['fit_rows']!=roles['fit'] or identity['monitor_rows']!=roles['monitor']
                    or saved['best_epoch']!=done['best_epoch']):
                raise ValueError('Historical H2-full lacks leakage-safe monitoring provenance')
            cp = done['artifacts']['latest.pt']+f':epoch-{done["best_epoch"]}'
    with np.load(root/'forecast/predictions.npz',allow_pickle=False) as archive:
        if not np.array_equal(archive['row'],ids):
            raise ValueError('Historical prediction row order differs')
        p = archive[name]
    validate_density(p,(len(ids),3,100,100))
    if p.dtype.kind!='f':
        raise ValueError('Historical archive does not contain floating-point linear density')
    return p,cp


def write_forecast(path, meta, indices, fold, model, checkpoint, prediction, factors=None, detail=None):
    validate_density(prediction,(len(indices),3,100,100))
    arrays = dict(row=meta['row'][indices],halo=meta['halo'][indices].astype(str),
                  projection=meta['projection'][indices],outer_fold=np.full(len(indices),fold),
                  model_id=np.asarray(model), checkpoint_id=np.asarray(checkpoint),
                  channels=np.asarray([.1,.3,1.]), prediction=prediction)
    if factors is not None:
        arrays['factors'] = factors
    if detail is not None:
        arrays['detail'] = detail
    write_npz_atomic(path,**arrays)


def read_forecast(path, meta, indices, fold, model):
    with np.load(path,allow_pickle=False) as archive:
        expected = dict(row=meta['row'][indices], halo=meta['halo'][indices].astype(str),
                        projection=meta['projection'][indices], outer_fold=np.full(len(indices),fold),
                        channels=[.1,.3,1.],model_id=model)
        if (any(not np.array_equal(archive[k],v) for k,v in expected.items())
                or len(np.unique(archive['row']))!=len(indices) or np.any(meta['fold'][indices]!=fold)
                or not str(archive['checkpoint_id'])):
            raise ValueError(f'Outer forecast alignment or provenance differs: {path}')
        predictions = archive['prediction']
        factors = archive['factors'] if 'factors' in archive.files else None
        detail = archive['detail'] if 'detail' in archive.files else None
        checkpoint = str(archive['checkpoint_id'])
    validate_density(predictions,(len(indices),3,100,100))
    if predictions.dtype.kind!='f':
        raise ValueError('Forecast stores non-floating-point densities')
    return predictions,factors,detail,checkpoint
