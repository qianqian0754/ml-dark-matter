"""Keep held-out manifests, inference, freezing and authorized scoring separate."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .. import PROJECT
from ..artifacts.provenance import locked, publication, verify_output
from ..config import BENCHMARK
from ..data.dataset import Dataset
from ..data.geometry import Geometry
from ..data.heldout import _native_density, extract_cdm, heldout_metadata, open_cdm
from ..evaluation.metrics import validate_density
from ..evaluation.supplementary import Supplementary, summaries
from ..io import SIGMAS, digest, fingerprint, read_json, write_csv, write_json, write_npz_atomic
from ..models import NEURAL
from ..models.identity import predict_identity
from ..models.simple_logratio import CONFIG, MODEL, predict
from ..training.classical import forecast_classical
from ..training.inference import analytical_predict, neural_predict
from ..training.workflow import configuration, version_identity
from .benchmark import _score
from .model_artifacts import RAW, check_bundle, density_digest, expected_roles, verified_rf
from .rf_numerical import verify_cohort
from .selection import ADDITIVE, active, registry

EVALUATION=dict(gaussian=BENCHMARK['gaussian'],bootstrap=BENCHMARK['bootstrap'])


def science():
    modules=('models','training','data','evaluation','experiments','artifacts','configs')
    return fingerprint({str(path.relative_to(PROJECT)):digest(path)
                        for directory in modules for path in sorted((PROJECT/directory).glob('*'))
                        if path.suffix in ('.py','.json')})


def prepare_manifest(source,bundle,rf,workspace,out,rf_numerical_authorization=None):
    selection,selected=active(workspace)
    model=selected['model']
    archived=check_bundle(bundle,source)
    cache_sha=digest(source.path/'completion.json')
    bundle_sha=digest(bundle/'completion.json')
    if (selected['cache_sha256']!=cache_sha or selected['bundle_sha256']!=bundle_sha
            or selected['models']!=registry(model)):
        raise ValueError('The selected registry does not match the development artifacts')
    paths={}
    for fold,path in enumerate(map(Path,selected['member_paths'])):
        if model==MODEL:
            from .analytical import verify_member
            verify_member(source,path,fold)
        else:
            verify_output(bundle)
            if path!= (bundle/ADDITIVE/f'fold{fold}').resolve():
                raise ValueError('Wrong additive coefficient path')
        file=path/('coefficients.json' if model==MODEL else 'model.json')
        if digest(file)!=selected['coefficients'][fold]:
            raise ValueError('Selected analytical coefficient artifact changed')
        paths[str(fold)]=dict(file=str(file),sha256=digest(file),
                              rows=expected_roles(source,ADDITIVE,fold))
    forest,missing={},[]
    numerical=None
    if rf_numerical_authorization is None:
        for fold in range(5):
            try:
                forest[str(fold)]=verified_rf(source,bundle,rf,fold)
            except (FileNotFoundError,ValueError) as exc:
                missing.append(dict(model='rf',fold=fold,reason=str(exc)))
    else:
        numerical=verify_cohort(source,bundle,rf,rf_numerical_authorization)
        forest=numerical['members']
    held=source.meta['row'][source.meta['fold']==-1]
    manifest=dict(operation='heldout-model-manifest',readiness='ready' if not missing else 'pending',
                  smoke=source.smoke,analytical=model,models=selected['models'],rows=held.tolist(),
                  channels=list(SIGMAS),selection_sha256=digest(selection/'completion.json'),
                  bundle=str(bundle.resolve()),bundle_sha256=bundle_sha,cache_sha256=cache_sha,
                  cohort_sha256=selected['cohort_sha256'],workspace=str(workspace.resolve()),
                  config_sha256=fingerprint(EVALUATION),evaluation=EVALUATION,code_sha256=science(),
                  source_revision=BENCHMARK['source_revision'],raw=dict(RAW) if not source.smoke else None,
                  model_configs={n:fingerprint(CONFIG if n==MODEL else configuration(n,source.smoke))
                                 for n in selected['models']},
                  member_protocol='Identity once; four ensembles of five decoded linear densities, float64 mean',
                  analytical_members=paths,rf_members=forest,missing=missing,
                  archived_members={n:archived['members'][n] for n in NEURAL})
    if numerical is not None:
        manifest['rf_numerical']=dict(cache=str(source.path.resolve()),root=str(rf.resolve()),
                                     authorization=str(rf_numerical_authorization.resolve()),
                                     evidence_sha256=fingerprint(numerical))
    with publication(out,manifest,scope='internal_heldout_manifest') as dest:
        if dest is not None:
            write_json(dest/'manifest.json',manifest)
            if numerical is not None:
                write_json(dest/'rf-cohort-parity.json',numerical)
    return manifest


def verify_manifest(folder,split,*,require_ready=True):
    identity=verify_output(folder)['identity']
    manifest=read_json(folder/'manifest.json')
    if (identity!=dict(manifest,scope='internal_heldout_manifest',heldout_scored=False)
            or manifest['operation']!='heldout-model-manifest' or manifest['code_sha256']!=science()
            or manifest['evaluation']!=EVALUATION or manifest['config_sha256']!=fingerprint(EVALUATION)
            or manifest['models']!=registry(manifest['analytical'])
            or manifest['channels']!=list(SIGMAS) or digest(split)!=manifest['cohort_sha256']):
        raise ValueError('Incompatible frozen model manifest')
    if heldout_metadata(split,manifest['smoke'])['row'].tolist()!=manifest['rows']:
        raise ValueError('Model manifest row ordering differs')
    selection,record=active(Path(manifest['workspace']))
    if (digest(selection/'completion.json')!=manifest['selection_sha256']
            or record['models']!=manifest['models']):
        raise ValueError('Manifest belongs to an outdated analytical selection')
    bundle=Path(manifest['bundle'])
    archived=check_bundle(bundle)
    if (digest(bundle/'completion.json')!=manifest['bundle_sha256']
            or any(archived['members'][n]!=manifest['archived_members'][n] for n in NEURAL)):
        raise ValueError('Archived bundle changed')
    keys={str(k) for k in range(5)}
    if set(manifest['analytical_members'])!=keys:
        raise ValueError('Exactly five compatible analytical members are required')
    for fold,member in manifest['analytical_members'].items():
        if digest(member['file'])!=member['sha256'] or record['coefficients'][int(fold)]!=member['sha256']:
            raise ValueError('Selected analytical coefficients changed')
    if require_ready and (manifest['readiness']!='ready' or set(manifest['rf_members'])!=keys):
        raise ValueError('Manifest lacks the five RF estimators with accepted development parity')
    if 'rf_numerical' in manifest:
        evidence=manifest['rf_numerical']
        cache=Dataset(evidence['cache'])
        if digest(cache.path/'completion.json')!=manifest['cache_sha256']:
            raise ValueError('RF numerical evidence uses a different development cache')
        checked=verify_cohort(cache,bundle,Path(evidence['root']),Path(evidence['authorization']))
        if (fingerprint(checked)!=evidence['evidence_sha256'] or checked['members']!=manifest['rf_members']
                or checked!=read_json(folder/'rf-cohort-parity.json')):
            raise ValueError('RF numerical cohort verification differs from the manifest')
        return manifest
    for index,member in manifest['rf_members'].items():
        fit,parity=Path(member['fit']),Path(member['parity'])
        verify_output(fit)
        verify_output(parity)
        report=read_json(parity/'parity.json')
        if (digest(fit/'completion.json')!=member['receipt_sha256']
                or digest(parity/'completion.json')!=member['parity_sha256']
                or not report['passed'] or report['fold']!=int(index)
                or report['decoded_sha256']!=archived['members']['rf'][index]['decoded_sha256']):
            raise ValueError('RF verified estimator or parity identity changed')
    return manifest


def model_predictions(manifest,model,cdm,device):
    """Yield one identity or five positively decoded member predictions."""
    geometry=Geometry()
    smoke=manifest['smoke']
    if model=='identity':
        yield predict_identity(cdm)
        return
    for fold in range(5):
        index=str(fold)
        if model==MODEL:
            parameters=read_json(manifest['analytical_members'][index]['file'])['parameters']
            yield predict(cdm,parameters,geometry)
        elif model==ADDITIVE:
            parameters=read_json(manifest['analytical_members'][index]['file'])
            yield analytical_predict(parameters,cdm,geometry,configuration(model,smoke)['positive_ratio_floor'])
        elif model=='rf':
            folder=Path(manifest['rf_members'][index]['fit'])
            yield forecast_classical(SimpleNamespace(geometry=geometry),model,cdm,configuration(model,smoke),folder)
        else:
            root=Path(manifest['bundle'])/model/f'fold{fold}'
            checked=manifest['archived_members'][model][index]
            checkpoint=torch.load(root/'checkpoint.pt',weights_only=True,map_location='cpu')
            if (checkpoint['identity']['model']!=model or checkpoint['identity']['epoch']!=checked['epoch']
                    or checkpoint['identity']['stats_sha256']!=checked['statistics_sha256']):
                raise ValueError('Neural checkpoint identity or fit statistics differ')
            config=configuration(model,smoke)
            torch.set_num_threads(config['threads'])
            yield neural_predict(model,config,read_json(root/'statistics.json'),checkpoint['weights'],cdm,device)


def linear_average(predictions,shape,count):
    total=np.zeros(shape,dtype=np.float64)
    hashes=[]
    for member in predictions:
        validate_density(member,shape)
        hashes.append(density_digest(member))
        total+=member
    if len(hashes)!=count:
        raise ValueError('Wrong number of held-out members')
    total/=count
    validate_density(total,shape)
    return total,hashes


def infer(manifest_path,split,cdm_path,out,device):
    manifest=verify_manifest(manifest_path,split)
    _,meta=open_cdm(cdm_path,split,manifest['smoke'])
    identity=dict(operation='heldout-inference',smoke=manifest['smoke'],rows=meta['row'].tolist(),
                  models=manifest['models'],manifest_sha256=digest(manifest_path/'completion.json'),
                  cdm_sha256=digest(cdm_path/'completion.json'),channels=list(SIGMAS),
                  device=device,runtime=version_identity())
    cdm,_=open_cdm(cdm_path,split,manifest['smoke'])
    with publication(out,identity,scope='internal_heldout_predictions') as folder:
        if folder is not None:
            proofs={}
            for model in manifest['models']:
                count=1 if model=='identity' else 5
                average,hashes=linear_average(model_predictions(manifest,model,cdm,device),(len(cdm),3,100,100),count)
                write_npz_atomic(folder/f'{model}.npz',row=meta['row'],halo=meta['halo'],
                                 projection=meta['projection'],channels=np.asarray(SIGMAS),model_id=np.asarray(model),
                                 prediction=average)
                proofs[model]=dict(n_members=count,members_decoded_sha256=hashes,ensemble_sha256=density_digest(average))
            write_json(folder/'inference.json',dict(**identity,member_predictions=proofs))
    return identity


def check_predictions(path,manifest,manifest_path,split,cdm_path):
    marker=verify_output(path)['identity']
    info=read_json(path/'inference.json')
    if (marker['operation']!='heldout-inference' or marker['smoke']!=manifest['smoke']
            or marker['models']!=manifest['models'] or marker['rows']!=manifest['rows']
            or marker['channels']!=list(SIGMAS)
            or set(info['member_predictions'])!=set(manifest['models'])
            or marker['manifest_sha256']!=digest(manifest_path/'completion.json')
            or marker['cdm_sha256']!=digest(cdm_path/'completion.json')):
        raise ValueError('Incomplete or incompatible held-out forecasts')
    cdm,meta=open_cdm(cdm_path,split,manifest['smoke'])
    for model in manifest['models']:
        with np.load(path/f'{model}.npz',allow_pickle=False) as f:
            expected=dict(row=meta['row'],halo=meta['halo'],projection=meta['projection'],
                          channels=np.asarray(SIGMAS),model_id=np.asarray(model))
            if any(not np.array_equal(f[k],v) for k,v in expected.items()):
                raise ValueError('Prediction row, channel or method identities differ')
            prediction=f['prediction']
        validate_density(prediction,(len(cdm),3,100,100))
        row=info['member_predictions'][model]
        n=1 if model=='identity' else 5
        if (row['n_members']!=n or len(row['members_decoded_sha256'])!=n
                or row['ensemble_sha256']!=density_digest(prediction)):
            raise ValueError('Prediction member evidence differs from the frozen ensemble')
        if model=='identity' and not np.array_equal(prediction,predict_identity(cdm)):
            raise ValueError('Identity forecasts differ from CDM')
    return info


def freeze(manifest_path,split,cdm,predictions,out):
    manifest=verify_manifest(manifest_path,split)
    workspace=Path(manifest['workspace'])
    with locked(workspace/'.selection.lock'):
        check_predictions(predictions,manifest,manifest_path,split,cdm)
        active_selection,_=active(workspace)
        if digest(active_selection/'completion.json')!=manifest['selection_sha256']:
            raise ValueError('Selection changed before prediction freezing')
        marker=workspace/'frozen.json'
        identity=dict(operation='heldout-freeze',smoke=manifest['smoke'],rows=manifest['rows'],
                      models=manifest['models'],cohort_sha256=manifest['cohort_sha256'],
                      manifest_sha256=digest(manifest_path/'completion.json'),
                      prediction_sha256=digest(predictions/'completion.json'),
                      cdm_sha256=digest(cdm/'completion.json'),config_sha256=manifest['config_sha256'])
        if marker.exists() and (read_json(marker)['path']!=str(out.resolve()) or not out.exists()):
            raise ValueError('A frozen prediction set already exists')
        with publication(out,identity,scope='internal_heldout_frozen') as dest:
            if dest is not None:
                write_json(dest/'frozen.json',identity)
        ref=dict(path=str(out.resolve()),sha256=digest(out/'completion.json'))
        if marker.exists() and read_json(marker)!=ref:
            raise ValueError('Frozen prediction receipt cannot be replaced')
        write_json(marker,ref)
    return identity


def authorize(frozen,out,author,confirmation):
    identity=verify_output(frozen)['identity']
    if (confirmation!='score-frozen-internal-holdout' or not author.strip() or
            identity['operation']!='heldout-freeze'):
        raise ValueError('Explicit author confirmation and frozen prediction receipt required')
    record=dict(operation='author-approved-heldout-target-scoring',author=author,
                frozen_sha256=digest(frozen/'completion.json'),cohort_sha256=identity['cohort_sha256'],
                config_sha256=identity['config_sha256'],smoke=identity['smoke'])
    with publication(out,record,scope='internal_heldout_authorization') as dest:
        if dest is not None:
            write_json(dest/'authorization.json',record)
    return record


def score(manifest_path,split,cdm,predictions,frozen,authorization,raw,out):
    manifest=verify_manifest(manifest_path,split)
    info=check_predictions(predictions,manifest,manifest_path,split,cdm)
    proof=verify_output(frozen)['identity']
    approval=verify_output(authorization)['identity']
    author=read_json(authorization/'authorization.json')
    marker=read_json(Path(manifest['workspace'])/'frozen.json')
    expected=dict(operation='heldout-freeze',smoke=manifest['smoke'],rows=manifest['rows'],models=manifest['models'],
                  cohort_sha256=manifest['cohort_sha256'],manifest_sha256=info['manifest_sha256'],
                  prediction_sha256=digest(predictions/'completion.json'),cdm_sha256=info['cdm_sha256'],
                  config_sha256=manifest['config_sha256'],scope='internal_heldout_frozen',heldout_scored=False)
    if (proof!=expected or approval!=dict(author,scope='internal_heldout_authorization',heldout_scored=False)
            or author['operation']!='author-approved-heldout-target-scoring' or not author['author'].strip()
            or author['frozen_sha256']!=digest(frozen/'completion.json') or author['smoke']!=manifest['smoke']
            or author['cohort_sha256']!=manifest['cohort_sha256'] or author['config_sha256']!=manifest['config_sha256']
            or marker!=dict(path=str(frozen.resolve()),sha256=author['frozen_sha256'])):
        raise ValueError('Target access requires the exact frozen forecast and explicit author approval')
    # Target bytes are first accessed below, after every receipt and authorization has been checked.
    identity=dict(expected,operation='heldout-target-score',authorization_sha256=digest(authorization/'completion.json'))
    with publication(out,identity,scope='internal_heldout',heldout_scored=True) as dest:
        if dest is not None:
            raw_sha=digest(raw)
            if not manifest['smoke'] and raw_sha!=RAW['archived_source_sha256']:
                raise ValueError('Authorized raw target dataset differs from the archived identity')
            cdm_maps,meta=open_cdm(cdm,split,manifest['smoke'])
            density=_native_density(raw,meta,authorized_scoring=True)
            if not np.array_equal(cdm_maps,density[:,0]):
                raise ValueError('Frozen CDM and authorized target source do not match')
            source=SimpleNamespace(meta=meta,geometry=Geometry(),maps=density,smoke=manifest['smoke'])
            extra=Supplementary(density[:,0],density[:,1:],source.geometry)
            diagnostics={}
            def load(_fold,_cdm):
                for model in manifest['models']:
                    with np.load(predictions/f'{model}.npz',allow_pickle=False) as file:
                        values=file['prediction']
                        diagnostics[model]=[extra.compare(values,meta['halo'],meta['projection'])]
                        yield model,values
            _score(source,manifest['models'],(-1,),load,EVALUATION,dest,
                   dict(identity,scope='internal_heldout',raw_sha256=raw_sha),heldout=True)
            write_csv(dest/'supplementary.csv',list(summaries(diagnostics)))
    return {'scored':str(out),'smoke':manifest['smoke']}


def extract(manifest_path,split,raw,out,authorization):
    manifest=verify_manifest(manifest_path,split)
    extract_cdm(raw,split,out,manifest,authorization)
    return {'cdm':str(out),'smoke':manifest['smoke']}
