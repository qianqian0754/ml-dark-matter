"""Explicitly approved development-only RF numerical equivalence."""
from pathlib import Path

import numpy as np

from .. import PACKAGE
from ..artifacts.provenance import implementation, publication, verify_output
from ..config import BENCHMARK
from ..evaluation.aggregation import reduce_halos
from ..evaluation.metrics import Evaluation, METRICS, validate_density
from ..io import CHANNELS, SIGMAS, digest, fingerprint, read_json, write_csv, write_json, write_npz_atomic
from ..training.classical import forecast_classical
from ..training.workflow import open_fit, version_identity
from .model_artifacts import PARITY, check_bundle, density_digest, rf_discrepancies, rf_reference

POLICY = dict(
    name='numerical-equivalence-v1',
    prediction_limits=dict(max_relative_density_error=1e-12, max_abs_log10_error_dex=1e-12,
                           mean_abs_log10_error_dex=1e-14),
    metric_abs_difference_limits=dict.fromkeys(METRICS, 1e-8),
    metric_scopes=['each outer fold', 'complete development cohort'],
    aggregation='Mean of three projections per snapshot halo, then equal weight per halo',
)
CONFIRMATION='authorize-rf-numerical-equivalence'


def _fingerprints():
    return implementation(__file__,PACKAGE/'evaluation/metrics.py',PACKAGE/'evaluation/aggregation.py')


def _context(source,bundle):
    if source.summary['channels']!=CHANNELS:
        raise ValueError('Development density channel order differs from the frozen schema')
    archive=check_bundle(bundle,source)['members']['rf']
    return dict(cache_sha256=digest(source.path/'completion.json'),
                bundle_sha256=digest(bundle/'completion.json'),smoke=source.smoke,
                metric_config_sha256=BENCHMARK['metric_config_sha256'],
                gaussian=BENCHMARK['gaussian'],channels=list(SIGMAS),policy=POLICY,
                implementation=_fingerprints()),archive


def _check_runtime(expected,actual):
    if any(actual.get(key)!=value for key,value in expected.items()):
        raise ValueError('RF numerical parity must use the documented historical scientific environment')


def _member(source,rf,archive,fold):
    fit_dir=rf/'fits'/f'fold{fold}'
    fit,selected,_=open_fit(source,'rf',fold,fit_dir)
    if not source.smoke:
        _check_runtime(PARITY['documented_environment'],fit['runtime'])
    if (fingerprint(fit['config'])!=archive['config_sha256'] or fit['rows']!=archive['rows']
            or not selected.get('statistics_sha256')):
        raise ValueError('RF configuration, fold roles or preprocessing differs from the archived pin')
    member=dict(fit=str(fit_dir.resolve()), checkpoint=selected['checkpoint_sha256'],
                statistics=selected['statistics_sha256'], receipt_sha256=digest(fit_dir/'completion.json'),
                configuration_sha256=archive['config_sha256'], development_roles_sha256=fingerprint(fit['rows']),
                reference_archive_sha256=archive['archive']['sha256'], reference_decoded_sha256=archive['decoded_sha256'])
    return member,fit['config']


def authorize(source,bundle,rf,output,author,justification,confirmation):
    if confirmation!=CONFIRMATION or not author.strip() or not justification.strip():
        raise ValueError('Explicit author confirmation, name and justification are required')
    context,archives=_context(source,bundle)
    members={str(fold):_member(source,rf,archives[str(fold)],fold)[0] for fold in range(5)}
    approval=dict(context,operation='authorize-rf-numerical-parity',author=author.strip(),
                  justification=justification.strip(),confirmation=confirmation,members=members)
    with publication(output,approval) as out:
        if out is not None:
            write_json(out/'authorization.json',approval)
    return dict(authorization=str(output),completion_sha256=digest(output/'completion.json'))


def _approval(authorization,context):
    identity=verify_output(authorization)['identity']
    record=read_json(authorization/'authorization.json')
    if (identity!=dict(record,scope='development_oof',heldout_scored=False)
            or record.get('operation')!='authorize-rf-numerical-parity'
            or record.get('confirmation')!=CONFIRMATION or not record.get('author','').strip()
            or not record.get('justification','').strip() or set(record.get('members',{}))!=set(map(str,range(5)))
            or any(record.get(key)!=value for key,value in context.items())):
        raise ValueError('A valid author authorization for these inputs and this numerical policy is required')
    return record,digest(authorization/'completion.json')


def _alignment(source,archive,fold,reference_root=None):
    idx=source.roles('rf',fold)['outer']
    if (not len(idx) or not np.all(source.meta['fold'][idx]==fold)
            or source.meta['row'][idx].tolist()!=archive['rows']['outer']):
        raise ValueError('RF projection order differs from the frozen outer fold')
    if reference_root is not None:
        # The checksum-pinned legacy format implies SIGMAS. Check any explicit channel metadata too.
        with np.load(reference_root/archive['archive']['relative_path'],allow_pickle=False) as saved:
            if 'channels' in saved and not np.array_equal(saved['channels'],SIGMAS):
                raise ValueError('RF reference channel order differs from the frozen schema')
    return idx


def _metrics(candidate,reference,meta,idx):
    """Reproduce the official equal-halo reductions using the five native score columns."""
    expected=(len(idx),len(METRICS))
    if (candidate.shape!=expected or reference.shape!=expected
            or not np.isfinite(candidate).all() or not np.isfinite(reference).all()
            or np.any(candidate<0) or np.any(reference<0)):
        raise ValueError('Invalid official RF metric vectors')
    halos=meta['halo'][idx]
    projection=meta['projection'][idx]
    c=reduce_halos(candidate,halos,projection)[1].mean(0)
    r=reduce_halos(reference,halos,projection)[1].mean(0)
    return {key:dict(reference=float(b),candidate=float(a),absolute_difference=float(abs(a-b)))
            for key,a,b in zip(METRICS,c,r,strict=True)}


def _within_limits(values,limits):
    return all(np.isfinite(values[key]) and 0<=values[key]<=limit for key,limit in limits.items())


def _metric_pass(metrics):
    return _within_limits({key:row['absolute_difference'] for key,row in metrics.items()},
                          POLICY['metric_abs_difference_limits'])


def parity(source,bundle,rf,fold,authorization,reference_root,output):
    context,archives=_context(source,bundle)
    approval,approval_sha=_approval(authorization,context)
    archive=archives[str(fold)]
    member,config=_member(source,rf,archive,fold)
    if approval['members'][str(fold)]!=member:
        raise ValueError('The fitted estimator differs from the author-approved artifact')
    runtime=version_identity()
    if not source.smoke:
        _check_runtime(PARITY['documented_environment'],runtime)
    reference=rf_reference(archive,reference_root)
    idx=_alignment(source,archive,fold,reference_root)
    rows=source.meta['row'][idx]
    identity=dict(context,operation='rf-numerical-development-parity',model='rf',fold=fold,
                  member=member,authorization_sha256=approval_sha,author=approval['author'],
                  justification=approval['justification'],rows_sha256=fingerprint(rows.tolist()),runtime=runtime)
    with publication(output,identity) as out:
        if out is not None:
            x,y=source.maps[idx,0],source.maps[idx,1:]
            prediction=forecast_classical(source.geometry,'rf',x,config,Path(member['fit']))
            validate_density(prediction,reference.shape)
            differences,per_row=rf_discrepancies(prediction,reference,rows.tolist())
            evaluation=Evaluation(x,y,source.geometry,BENCHMARK['gaussian'])
            c=evaluation.compare(prediction)[0][:,:len(METRICS)]
            r=evaluation.compare(reference)[0][:,:len(METRICS)]
            comparisons=_metrics(c,r,source.meta,idx)
            passed=_within_limits(differences,POLICY['prediction_limits']) and _metric_pass(comparisons)
            write_npz_atomic(out/'scores.npz',row=rows,channels=np.asarray(SIGMAS),candidate=c,reference=r)
            write_csv(out/'per_projection.csv',per_row)
            decoded=density_digest(prediction)
            write_json(out/'parity.json',dict(identity,passed=passed,discrepancies=differences,
                       metrics=comparisons,decoded_sha256=decoded,
                       bitwise_equal=decoded==archive['decoded_sha256']))
    report=read_json(output/'parity.json')
    if not report['passed']:
        raise ValueError(f'RF numerical parity failed fold {fold}. Evidence at {output}: {report["discrepancies"]}')
    return report


def verify_cohort(source,bundle,rf,authorization):
    """Recheck all evidence and compute official metrics across the complete cohort."""
    context,archives=_context(source,bundle)
    approval,approval_sha=_approval(authorization,context)
    members={}
    indices,candidates,references,folds=[],[],[],[]
    for fold in range(5):
        key=str(fold)
        archive=archives[key]
        member,_=_member(source,rf,archive,fold)
        if approval['members'][key]!=member:
            raise ValueError(f'Fold {fold} no longer matches its author-approved RF fit')
        folder=rf/'parity-numerical'/f'fold{fold}'
        identity=verify_output(folder)['identity']
        report=read_json(folder/'parity.json')
        idx=_alignment(source,archive,fold)
        rows=source.meta['row'][idx]
        expected=dict(context,operation='rf-numerical-development-parity',model='rf',fold=fold,
                      member=member,authorization_sha256=approval_sha,author=approval['author'],
                      justification=approval['justification'],rows_sha256=fingerprint(rows.tolist()),
                      scope='development_oof',heldout_scored=False)
        if (any(identity.get(k)!=v for k,v in expected.items())
                or any(report.get(k)!=v for k,v in identity.items() if k not in ('scope','heldout_scored'))
                or report.get('passed') is not True
                or not _within_limits(report['discrepancies'],POLICY['prediction_limits'])):
            raise ValueError(f'Fold {fold} lacks fully verified numerical RF parity')
        if not source.smoke:
            _check_runtime(PARITY['documented_environment'],identity['runtime'])
        with np.load(folder/'scores.npz',allow_pickle=False) as scores:
            if not np.array_equal(scores['row'],rows) or not np.array_equal(scores['channels'],SIGMAS):
                raise ValueError(f'Fold {fold} metric evidence projection or channel order changed')
            c,r=scores['candidate'],scores['reference']
        comparisons=_metrics(c,r,source.meta,idx)
        if not _metric_pass(comparisons) or report['metrics']!=comparisons:
            raise ValueError(f'Fold {fold} official metrics fail numerical parity')
        indices.append(idx)
        candidates.append(c)
        references.append(r)
        folds.append(dict(fold=fold,metrics=comparisons,n_projections=len(idx),
                          discrepancies=report['discrepancies'],candidate_decoded_sha256=report['decoded_sha256']))
        members[key]=dict(member,parity=str(folder.resolve()),parity_sha256=digest(folder/'completion.json'))
    combined=np.concatenate(indices)
    order=np.argsort(combined)
    idx=combined[order]
    if not np.array_equal(idx,np.flatnonzero(source.meta['fold']>=0)):
        raise ValueError('RF evidence does not cover each development projection exactly once')
    comparisons=_metrics(np.concatenate(candidates)[order],np.concatenate(references)[order],source.meta,idx)
    if not _metric_pass(comparisons):
        raise ValueError(f'RF numerical parity failed over the complete development cohort: {comparisons}')
    return dict(context,passed=True,author=approval['author'],justification=approval['justification'],
                authorization_sha256=approval_sha,n_projections=len(idx),n_halos=len(np.unique(source.meta['halo'][idx])),
                development_rows_sha256=fingerprint(source.meta['row'][idx].tolist()),metrics=comparisons,
                folds=folds,members=members)
