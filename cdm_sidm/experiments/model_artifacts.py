"""Verified fold artifacts and exact development RF parity."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from .. import PACKAGE, PROJECT
from ..artifacts.provenance import publication, verify_output
from ..evaluation.metrics import validate_density
from ..io import digest, fingerprint, read_json, write_csv, write_json
from ..models import MODELS, NEURAL
from ..config import BENCHMARK
from ..models.simple_logratio import CONFIG, MODEL, log_ratio, predict
from ..models.identity import predict_identity
from ..training.workflow import configuration, infer_outer, open_fit, predict_fit, version_identity
from ..training.classical import forecast_classical

PARITY=dict(rule='exact-decoded-linear-float64', atol=0, rtol=0,
            basis='Verified aligned archived forecasts. A nonidentical refit requires author review of development parity.',
            documented_environment=dict(python='3.11.7',numpy='1.26.4',scipy='1.13.0',sklearn='1.4.2'))
ARCHIVED=('simple_function',*NEURAL)
RAW=read_json(PROJECT/'results/provenance/original-artifact-index.json')['raw_dataset']
IDENTITY_SHA256 = digest(PACKAGE/'models/identity.py')


def density_digest(values):
    return sha256(np.ascontiguousarray(values,dtype='<f8').view(np.uint8)).hexdigest()


def expected_roles(source,name,fold):
    return {role:source.meta['row'][idx].tolist() for role,idx in source.roles(name,fold).items()}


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
            if source and name != 'simple_function' and (member['rows']!=expected_roles(source,name,int(fold)) or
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
    prediction=forecast_classical(source.geometry,'rf',cdm,fit['config'],fit_dir)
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




def check_coefficients(root, source=None):
    manifest = read_json(root/'members.json')
    if (manifest['kind'] != 'coefficient-only export' or manifest['model'] != MODEL
            or manifest['cohort_sha256'] != BENCHMARK['cohort_sha256']
            or manifest['original_config_sha256'] != fingerprint(CONFIG)
            or set(manifest['members']) != set(map(str, range(5)))):
        raise ValueError('Invalid analytical coefficient manifest')
    if source is not None and source.smoke:
        raise ValueError('Shipped coefficients require the frozen real cohort')
    from ..data.geometry import Geometry
    for index, entry in manifest['members'].items():
        path = root/f'fold{index}'/'coefficients.json'
        spec = read_json(path)
        if (entry['path'] != f'fold{index}/coefficients.json' or entry['fold'] != int(index)
                or spec['fold'] != int(index) or spec['config'] != CONFIG or digest(path) != entry['sha256']):
            raise ValueError(f'Invalid analytical coefficients for fold {index}')
        log_ratio(Geometry().centers, spec['parameters'])
        if source is not None:
            roles = expected_roles(source, MODEL, int(index))
            if entry['fit_rows'] != roles['fit'] or entry['outer_rows'] != roles['outer']:
                raise ValueError('Analytical fit or outer rows changed')
    return manifest


def recovered_rf_member(root, fold, bundle, archived):
    """Validate original numerical evidence and bind it to the supplied estimator and transform."""
    from .rf_numerical import POLICY, _metric_pass, _within_limits
    evidence = PROJECT/'results/provenance/rf'
    report = read_json(evidence/f'fold{fold}'/'parity.json')
    cohort = read_json(evidence/'cohort-parity.json')
    member = report['member']
    reference = archived['members']['rf'][str(fold)]
    if (report['policy'] != POLICY or cohort['policy'] != POLICY or not report['passed']
            or not cohort['passed'] or report['fold'] != fold
            or report['smoke'] or cohort['smoke'] or report['model'] != 'rf'
            or report['bundle_sha256'] != digest(bundle/'completion.json')
            or report['authorization_sha256'] != cohort['authorization_sha256']
            or report['bundle_sha256'] != cohort['bundle_sha256']
            or member['configuration_sha256'] != reference['config_sha256']
            or member['development_roles_sha256'] != fingerprint(reference['rows'])
            or member['reference_decoded_sha256'] != reference['decoded_sha256']
            or member['reference_archive_sha256'] != reference['archive']['sha256']
            or not _within_limits(report['discrepancies'], POLICY['prediction_limits'])
            or not _metric_pass(report['metrics']) or not _metric_pass(cohort['metrics'])):
        raise ValueError('Original RF numerical-equivalence evidence did not pass')
    folder = root/f'fold{fold}'
    delivery = read_json(PROJECT/'pretrained/rf-members.json')['members'][str(fold)]
    if (delivery['fold'] != fold or delivery['path'] != f'fold{fold}/forest.joblib'
            or delivery['statistics'] != f'fold{fold}/statistics.json'
            or delivery['estimator_sha256'] != member['checkpoint']
            or delivery['statistics_sha256'] != member['statistics']):
        raise ValueError('RF delivery manifest differs from the approved evidence')
    for name in ('forest.joblib', 'statistics.json'):
        if not (folder/name).is_file():
            raise ValueError(f'Missing original RF artifact {folder/name}. Obtain the original pair '
                             'from an authorized custodian or use RF-only refits.')
    return member_descriptor('recovered-rf', 'rf', fold, folder/'forest.joblib',
                             member['checkpoint'], statistics=member['statistics'])


def member_descriptor(kind, model, fold, path, checksum, *, statistics=None, epoch=None, smoke=False):
    """Bind a fold member to the portable payload files used during prediction."""
    if digest(path) != checksum:
        raise ValueError(f'Fitted artifact SHA-256 differs at {path}')
    if statistics is not None and digest(path.parent/'statistics.json') != statistics:
        raise ValueError(f'Fit statistics SHA-256 differs at {path.parent}')
    return dict(kind=kind, model=model, fold=fold, file=str(path.resolve()), sha256=checksum,
                statistics=statistics, epoch=epoch, smoke=smoke)


def fresh_member(source, fits, model, fold):
    directory = fits/model/f'fold{fold}'
    _, selected, path = open_fit(source, model, fold, directory)
    return member_descriptor('fresh', model, fold, path, selected['checkpoint_sha256'],
                             statistics=selected.get('statistics_sha256'), epoch=selected.get('epoch'),
                             smoke=source.smoke)


def shipped_member(source, model, fold, bundle, coefficients, rf_root=None):
    if model == MODEL:
        entry = check_coefficients(coefficients, source)['members'][str(fold)]
        return member_descriptor('shipped-analytical', model, fold, coefficients/entry['path'], entry['sha256'])
    archived = check_bundle(bundle, source)
    if model == 'rf':
        if rf_root is None:
            raise ValueError('Supply --rf for recovered RF estimators, or use fresh fits')
        return recovered_rf_member(rf_root, fold, bundle, archived)
    return neural_member(bundle, archived, model, fold)


def neural_member(bundle, archived, model, fold):
    entry = archived['members'][model][str(fold)]
    return member_descriptor('shipped-neural', model, fold, bundle/model/f'fold{fold}'/'checkpoint.pt',
                             entry['checkpoint_sha256'], statistics=entry['statistics_sha256'],
                             epoch=entry['epoch'], smoke=archived['smoke'])


def benchmark_members(source, *, fits=None, bundle=None, coefficients=None, rf=None, rf_fits=None):
    """Bind all folds from one fresh fit tree or shipped non-RF members plus one RF source."""
    models = tuple(model for model in MODELS if model != 'identity')
    if sum(path is not None for path in (fits, rf, rf_fits)) != 1:
        raise ValueError('Choose one of --fits, --rf (original members), or --rf-fits (RF-only refits)')
    if fits is not None:
        return {model: [fresh_member(source, fits, model, fold) for fold in range(5)]
                for model in models}

    if source.smoke or bundle is None or coefficients is None:
        raise ValueError('Synthetic fixtures require --fits with their own five-fold members')
    analytical = check_coefficients(coefficients, source)['members']
    archived = check_bundle(bundle, source)
    members = {MODEL: [
        member_descriptor('shipped-analytical', MODEL, fold,
                          coefficients/analytical[str(fold)]['path'], analytical[str(fold)]['sha256'])
        for fold in range(5)]}
    for model in NEURAL:
        members[model] = [neural_member(bundle, archived, model, fold) for fold in range(5)]
    if rf is not None:
        members['rf'] = [recovered_rf_member(rf, fold, bundle, archived) for fold in range(5)]
    else:
        members['rf'] = [fresh_member(source, rf_fits, 'rf', fold) for fold in range(5)]
    return members


def verify_member_payload(member):
    return member_descriptor(member['kind'], member['model'], member['fold'], Path(member['file']),
                             member['sha256'], statistics=member['statistics'],
                             epoch=member['epoch'], smoke=member['smoke'])


def predict_member(member, cdm, geometry, device):
    """Forecast one verified member in decoded linear-density space."""
    model, path = member['model'], Path(member['file'])
    config = configuration(model, member['smoke'])
    if model == MODEL:
        return predict(cdm, read_json(path)['parameters'], geometry)
    if model == 'rf':
        return forecast_classical(geometry, model, cdm, config, path.parent)
    return predict_fit(model, config, path.parent,
                       dict(epoch=member['epoch'], statistics_sha256=member['statistics']),
                       path, cdm, geometry, device)


def infer_pretrained(source, model, fold, out, *, bundle, coefficients, rf_root, device, limit):
    if source.smoke:
        raise ValueError('Shipped members apply to the real frozen cohort')
    if model == 'identity':
        return infer_outer(source, model, fold, out, predict_identity, receipt_sha=None, checkpoint_sha=IDENTITY_SHA256,
                           device=device, limit=limit)
    member = shipped_member(source, model, fold, bundle, coefficients, rf_root)
    return infer_outer(source, model, fold, out,
                       lambda cdm: predict_member(member, cdm, source.geometry, device),
                       receipt_sha=fingerprint(member), checkpoint_sha=member['sha256'],
                       device=device, limit=limit)
