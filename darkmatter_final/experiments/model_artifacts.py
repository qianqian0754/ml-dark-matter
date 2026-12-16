"""Verified fold artifacts and exact development RF parity."""
from hashlib import sha256
from pathlib import Path
import shutil

import numpy as np

from .. import PROJECT
from ..artifacts.provenance import publication, verify_output
from ..evaluation.metrics import validate_density
from ..io import digest, fingerprint, read_json, write_csv, write_json
from ..models import NEURAL
from ..training.workflow import configuration, fit_model, open_fit, version_identity
from ..training.classical import forecast_classical

PARITY=dict(rule='exact-decoded-linear-float64', atol=0, rtol=0,
            basis='Verified aligned archived forecasts. A nonidentical refit requires author review of development parity.',
            documented_environment=dict(python='3.11.7',numpy='1.26.4',scipy='1.13.0',sklearn='1.4.2'))
ARCHIVED=('simple_function',*NEURAL)
RAW=read_json(PROJECT/'docs/PRETRAINED_ARTIFACTS.json')['raw_dataset']


def density_digest(values):
    return sha256(np.ascontiguousarray(values,dtype='<f8').view(np.uint8)).hexdigest()


def expected_roles(source,name,fold):
    return {role:source.meta['row'][idx].tolist() for role,idx in source.roles(name,fold).items()}


def export_bundle(source, development, output):
    from dmbench.stage6.final_cv.workflow import checkpoint, training_result, verify_receipt
    from dmbench.benchmark import folder_for
    if source.smoke or source.receipt['identity']['cohort_sha256']!=development.identity['cohort_sha256']:
        raise ValueError('The historical bundle requires the real prepared development dataset')
    index=read_json(PROJECT/'docs/PRETRAINED_ARTIFACTS.json')
    pinned={(e['model'],e['fold']):e for e in index['artifacts']}
    identity=dict(development.identity,operation='heldout-member-bundle',smoke=False,
                  cache_sha256=digest(source.path/'completion.json'),parity=PARITY,export_version=2)
    with publication(output,identity) as out:
        if out is None:
            return check_bundle(output,source)
        inventory={name:{} for name in (*ARCHIVED,'rf')}
        for fold in range(5):
            outer=development.audit.groups[fold]['outer']
            roles=expected_roles(source,'rf',fold)
            if roles['outer']!=development.audit.meta['row'][outer].tolist():
                raise ValueError('Outer rows differ from historical archives')
            x=source.maps[source.roles('rf',fold)['outer'],0]
            _,simple=development.simple(fold,x)
            folder=out/'simple_function'/f'fold{fold}'
            folder.mkdir(parents=True)
            write_json(folder/'model.json',simple['parameters'])
            inventory['simple_function'][str(fold)]=dict(rows=expected_roles(source,'simple_function',fold),
                        checkpoint_sha256=digest(folder/'model.json'),origin=simple,
                        config_sha256=fingerprint(configuration('simple_function')))
            # Exhaust the historical stream so its complete original source audit can be checked.
            rf_hash=None
            for model,values in development.audit.predictions(fold):
                if model=='rf':
                    rf_hash=density_digest(values)
            audit=development.audit.summary['folds'][-1]
            if not rf_hash or audit!=development.audit_reference['folds'][fold]:
                raise ValueError('Historical final CV forecasts differ from the verified reference')
            rf_job=development.job(fold,'random_forest')
            rf_path=folder_for(development.inputs.historical,rf_job)/'complete.json'
            if digest(rf_path)!=pinned['rf',fold]['receipt']['sha256']:
                raise ValueError('Historical RF training receipt differs')
            rf_done=read_json(rf_path)
            config=configuration('rf')
            if (rf_done['protocol_id']!=development.old['protocol_id'] or rf_done['job']!=rf_job
                    or rf_done['details']['random_forest']['seed']!=config['seed']
                    or rf_done['details']['random_forest']['training_views']!=4*len(roles['fit'])
                    or rf_done['validation_rows']!=roles['outer'] or any(
                    rf_job['config'].get(k)!=v for k,v in config.items() if k!='seed')):
                raise ValueError('RF reference partition or configuration differs')
            inventory['rf'][str(fold)]=dict(rows=roles,decoded_sha256=rf_hash,
                           origin=audit['models']['rf'],config_sha256=fingerprint(config),
                           source_job=rf_job['id'],archive=pinned['rf',fold]['forecast'])
            root,state,_,(stats,_,_)=development.training_state(fold)
            for name in (*NEURAL,'radial-expert'):
                policy='best_radial' if name=='radial-expert' else 'final'
                _,entry=checkpoint(root,state,name,policy)
                cat=training_result(root,state,name)
                original=(Path(state['source_paths']['legacy'])/'training'/name/'selected'/entry['file']
                          if cat['reused'] else root/'training'/name/'result'/entry['file'])
                expected=pinned[name,fold]
                if (digest(original)!=expected['checkpoint']['sha256'] or
                        digest(root/'statistics/fit.json')!=expected['fit_statistics']['sha256']):
                    raise ValueError('Checkpoint or preprocessing changed from the pinned index')
                if name in NEURAL:
                    folder=out/name/f'fold{fold}'
                    folder.mkdir(parents=True)
                    shutil.copyfile(original,folder/'checkpoint.pt')
                    shutil.copyfile(root/'statistics/fit.json',folder/'statistics.json')
                    inventory[name][str(fold)]=dict(rows=expected_roles(source,name,fold),epoch=entry['epoch'],
                                    checkpoint_sha256=digest(original),statistics_sha256=digest(folder/'statistics.json'),
                                    config_sha256=fingerprint(configuration(name)),selection=entry,
                                    origin=audit['models'][name])
                # Diagnostic copies contain only the recorded development training/monitor histories.
                trainroot=(Path(state['source_paths']['legacy'])/'training'/name if cat['reused']
                           else root/'training'/name)
                diagnostic=out/'histories'/name/f'fold{fold}'
                diagnostic.mkdir(parents=True)
                history=(trainroot/'selected/history.json' if cat['reused'] else trainroot/'result/history.json')
                history_sha=(cat['history_sha256'] if cat['reused']
                             else verify_receipt(trainroot/'result',state)['artifacts']['history.json'])
                if history.is_file():
                    if digest(history)!=history_sha:
                        raise ValueError('Archived training history changed')
                    shutil.copyfile(history,diagnostic/'history.json')
                    write_json(diagnostic/'selection.json',dict(epoch=entry['epoch'],policy=policy,sha256=history_sha))
                for item in sorted((trainroot/'diagnostics').glob('epoch-*.json')):
                    shutil.copyfile(item,diagnostic/item.name)
        write_json(out/'members.json',dict(**identity,members=inventory))
    return check_bundle(output,source)


def check_bundle(bundle, source=None):
    identity=verify_output(bundle)['identity']
    record=read_json(bundle/'members.json')
    if (identity['operation']!='heldout-member-bundle' or record['parity']!=PARITY
            or identity['smoke']!=record['smoke'] or identity['cohort_sha256']!=record['cohort_sha256']):
        raise ValueError('Wrong archived model bundle')
    if source and (record['smoke']!=source.smoke or record['cache_sha256']!=digest(source.path/'completion.json')):
        raise ValueError('Model bundle does not bind to the prepared development dataset')
    if set(record['members'])!=set((*ARCHIVED,'rf')):
        raise ValueError('Missing archived method or incompatible artifact names')
    for name,members in record['members'].items():
        if set(members)!={str(k) for k in range(5)}:
            raise ValueError(f'Expected five {name} fold records')
        for fold,member in members.items():
            if source and (member['rows']!=expected_roles(source,name,int(fold)) or
                           member['config_sha256']!=fingerprint(configuration(name,source.smoke))):
                raise ValueError('Member fitting partition or configuration changed')
            if name!='rf':
                folder=bundle/name/f'fold{fold}'
                checkpoint=folder/('model.json' if name=='simple_function' else 'checkpoint.pt')
                if digest(checkpoint)!=member['checkpoint_sha256']:
                    raise ValueError('Archived checkpoint differs')
                if name in NEURAL and (digest(folder/'statistics.json')!=member['statistics_sha256']
                       or member['epoch']!=(1 if record['smoke'] else 30)):
                    raise ValueError('Archived neural preprocessing or selected epoch differs')
    return record


def rf_fit(source, bundle, fold, output, authorization):
    check_bundle(bundle,source)
    if not source.smoke and authorization!='refit-frozen-rf-development-only':
        raise ValueError('Explicit authorization for formal RF fitting required')
    if not source.smoke:
        runtime=version_identity()
        for name,value in PARITY['documented_environment'].items():
            if (not runtime[name].startswith(value) if name=='python' else runtime[name]!=value):
                raise ValueError(f'RF parity requires the documented Kuma {name}={value}')
    return fit_model(source,'rf',fold,output,device='cpu')


def rf_reference(archive,root):
    """Load only the verified historical development forecast for this fold."""
    descriptor=archive['archive']
    path=(root/descriptor['relative_path']).resolve()
    if (descriptor['root']!='benchmark_v1' or not path.is_relative_to(root.resolve())
            or path.stat().st_size!=descriptor['bytes'] or digest(path)!=descriptor['sha256']):
        raise ValueError(f'RF reference archive differs from the pin: {path}')
    rows=archive['rows']['outer']
    with np.load(path,allow_pickle=False) as saved:
        if not np.array_equal(saved['row'],rows):
            raise ValueError(f'RF reference row identities differ: {path}')
        prediction=saved['random_forest']
    validate_density(prediction,(len(rows),3,100,100))
    if density_digest(prediction)!=archive['decoded_sha256']:
        raise ValueError(f'RF reference densities differ from the decoded pin: {path}')
    return np.asarray(prediction,dtype='<f8')


def rf_discrepancies(prediction,reference,rows):
    per_row=[]
    squared_log_error=0.
    prediction=np.asarray(prediction,dtype='<f8')
    for row,actual,expected in zip(rows,prediction,reference,strict=True):
        absolute=np.abs(actual-expected)
        log_error=np.abs(np.log10(actual)-np.log10(expected))
        squared_log_error+=float(np.square(log_error).sum())
        per_row.append(dict(row=row,changed_pixels=int(np.count_nonzero(absolute)),
                            max_abs_density_error=float(absolute.max()),
                            max_relative_density_error=float((absolute/expected).max()),
                            max_abs_log10_error_dex=float(log_error.max()),
                            mean_abs_log10_error_dex=float(log_error.mean())))
    summary={key:max(item[key] for item in per_row) for key in
             ('max_abs_density_error','max_relative_density_error','max_abs_log10_error_dex')}
    return dict(**summary,n_pixels=prediction.size,
                changed_pixels=sum(item['changed_pixels'] for item in per_row),
                changed_rows=sum(item['changed_pixels']>0 for item in per_row),
                mean_abs_log10_error_dex=float(np.mean([item['mean_abs_log10_error_dex'] for item in per_row])),
                rmse_log10_error_dex=float(np.sqrt(squared_log_error/prediction.size))),per_row


def rf_parity(source,bundle,fold,fit_dir,output,reference_root=None):
    archive=check_bundle(bundle,source)['members']['rf'][str(fold)]
    if not source.smoke and reference_root is None:
        raise ValueError('Formal RF parity requires --reference-root for numerical discrepancy evidence')
    reference=rf_reference(archive,reference_root) if reference_root is not None else None
    fit,selected,_=open_fit(source,'rf',fold,fit_dir)
    idx=source.roles('rf',fold)['outer']
    cdm=source.maps[idx,0]
    prediction=forecast_classical(source,'rf',cdm,fit['config'],fit_dir)
    decoded=density_digest(prediction)
    passed=decoded==archive['decoded_sha256']
    identity=dict(operation='rf-development-parity',fold=fold,model='rf',rule=PARITY,
                  fit_sha256=digest(fit_dir/'completion.json'),bundle_sha256=digest(bundle/'completion.json'),
                  checkpoint_sha256=selected['checkpoint_sha256'],smoke=source.smoke)
    if reference is not None:
        identity['reference_archive_sha256']=archive['archive']['sha256']
    with publication(output,identity) as out:
        if out is not None:
            differences=None
            if reference is not None:
                differences,per_row=rf_discrepancies(prediction,reference,archive['rows']['outer'])
                write_csv(out/'per_projection.csv',per_row)
            write_json(out/'parity.json',dict(**identity,passed=passed,decoded_sha256=decoded,
                       reference_sha256=archive['decoded_sha256'],n_projections=len(cdm),
                       discrepancies=differences,runtime=version_identity()))
    if not passed:
        report=read_json(output/'parity.json')
        raise ValueError(f'Exact RF development parity failed. Evidence at {output}: {report["discrepancies"]}')
    return read_json(output/'parity.json')


def verified_rf(source,bundle,rf,fold):
    fit_dir=rf/'fits'/f'fold{fold}'
    parity=rf/'parity'/f'fold{fold}'
    _,selected,_=open_fit(source,'rf',fold,fit_dir)
    proof=verify_output(parity)['identity']
    report=read_json(parity/'parity.json')
    target=read_json(bundle/'members.json')['members']['rf'][str(fold)]['decoded_sha256']
    if (proof['operation']!='rf-development-parity' or proof['model']!='rf' or proof['fold']!=fold
            or proof['rule']!=PARITY or proof['fit_sha256']!=digest(fit_dir/'completion.json')
            or proof['bundle_sha256']!=digest(bundle/'completion.json')
            or proof['checkpoint_sha256']!=selected['checkpoint_sha256'] or not report['passed']
            or report['reference_sha256']!=target or report['decoded_sha256']!=target):
        raise ValueError('RF checkpoint does not have an accepted parity receipt')
    return dict(fit=str(fit_dir.resolve()),parity=str(parity.resolve()),checkpoint=selected['checkpoint_sha256'],
                statistics=selected['statistics_sha256'],receipt_sha256=digest(fit_dir/'completion.json'),
                parity_sha256=digest(parity/'completion.json'))


def inventory(source,bundle,investigation,out):
    """Record actual holdings without producing or authorizing a selected model manifest."""
    from ..models.simple_logratio import MODEL
    from .analytical import verify_member
    archived=check_bundle(bundle,source)
    candidates={}
    for fold in range(5):
        directory=investigation/'members'/f'fold{fold}'
        fit,_=verify_member(source,directory,fold)
        candidates[str(fold)]=dict(checkpoint_sha256=digest(directory/'coefficients.json'),
                                    parameters=fit['parameters'],fit_rows=verify_output(directory)['identity']['fit_rows'])
    state=dict(operation='heldout-readiness-inventory',smoke=source.smoke,scope='development_oof',
               cohort_sha256=archived['cohort_sha256'],heldout_rows=source.meta['row'][source.meta['fold']==-1].tolist(),
               default_analytical='simple_function',selection='pending-author-decision',
               readiness='pending-formal-rf-parity',bundle_sha256=digest(bundle/'completion.json'),
               candidate=MODEL,archived_members=archived['members'],candidate_members=candidates,
               rf_available_estimators=0,rf_expected_estimators=5,parity=PARITY)
    with publication(out,state) as dest:
        if dest is not None:
            write_json(dest/'readiness.json',state)
    return {key:state[key] for key in ('selection','readiness','rf_available_estimators','rf_expected_estimators')}
