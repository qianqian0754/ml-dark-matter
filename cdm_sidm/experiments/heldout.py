"""Keep held-out manifests, inference, freezing and authorized scoring separate."""
from types import SimpleNamespace

import numpy as np

from .. import PACKAGE, PROJECT
from ..artifacts.provenance import locked, publication, verify_output
from ..config import BENCHMARK
from ..data.geometry import Geometry
from ..data.heldout import _native_density, extract_cdm, heldout_metadata, open_cdm
from ..evaluation.metrics import validate_density
from ..io import SIGMAS, digest, fingerprint, read_json, write_json, write_npz_atomic
from ..models import MODELS
from ..models.identity import predict_identity
from ..training.workflow import version_identity
from .benchmark import _score
from .model_artifacts import RAW, density_digest, fresh_member, predict_member, shipped_member, verify_member_payload

EVALUATION = dict(gaussian=BENCHMARK['gaussian'], bootstrap=BENCHMARK['bootstrap'])


def science():
    paths = [*PACKAGE.rglob('*.py'), *(PROJECT/'configs').glob('*.json')]
    return fingerprint({str(path.relative_to(PROJECT)): digest(path) for path in paths})


def prepare_manifest(source, out, *, fits=None, bundle=None, coefficients=None, rf=None):
    """Bind all fitted members before CDM extraction or held-out prediction."""
    if fits is None and (bundle is None or coefficients is None or rf is None or source.smoke):
        raise ValueError('Provide --fits, or use the shipped neural and analytical artifacts with --rf')
    members = {}
    for model in MODELS:
        if model == 'identity':
            continue
        if fits is not None:
            members[model] = [fresh_member(source, fits, model, fold) for fold in range(5)]
        else:
            members[model] = [shipped_member(source, model, fold, bundle, coefficients, rf)
                              for fold in range(5)]
    manifest = dict(operation='heldout-model-manifest', smoke=source.smoke, models=list(MODELS),
                    members=members, rows=source.meta['row'][source.meta['fold']==-1].tolist(),
                    channels=list(SIGMAS), cache_sha256=digest(source.path/'completion.json'),
                    cohort_sha256=source.receipt['identity']['cohort_sha256'],
                    config_sha256=fingerprint(EVALUATION), evaluation=EVALUATION, code_sha256=science(),
                    source_revision=BENCHMARK['source_revision'], raw=None if source.smoke else RAW,
                    member_protocol='Identity once; four ensembles of five decoded linear densities, float64 mean')
    with publication(out, manifest, scope='internal_heldout_manifest') as dest:
        if dest is not None:
            write_json(dest/'manifest.json', manifest)
    return manifest


def verify_manifest(folder, split):
    identity = verify_output(folder)['identity']
    manifest = read_json(folder/'manifest.json')
    if (identity != dict(manifest, scope='internal_heldout_manifest', heldout_scored=False)
            or manifest['operation'] != 'heldout-model-manifest' or manifest['code_sha256'] != science()
            or manifest['evaluation'] != EVALUATION or manifest['config_sha256'] != fingerprint(EVALUATION)
            or manifest['models'] != list(MODELS)
            or manifest['channels'] != list(SIGMAS) or digest(split) != manifest['cohort_sha256']
            or heldout_metadata(split, manifest['smoke'])['row'].tolist() != manifest['rows']):
        raise ValueError('Incompatible frozen model manifest')
    members = manifest['members']
    if set(members) != set(MODELS)-{'identity'}:
        raise ValueError('Missing fitted held-out model members')
    for model, entries in members.items():
        if len(entries) != 5:
            raise ValueError(f'Expected five {model} members')
        for fold, entry in enumerate(entries):
            if (entry['model'] != model or entry['fold'] != fold or entry['smoke'] != manifest['smoke']
                    or verify_member_payload(entry) != entry):
                raise ValueError(f'Invalid held-out member for {model} fold {fold}')
    return manifest


def model_predictions(manifest, model, cdm, device):
    """Yield one Identity prediction or five positively decoded member fields."""
    if model == 'identity':
        yield predict_identity(cdm)
        return
    geometry = Geometry()
    for member in manifest['members'][model]:
        yield predict_member(member, cdm, geometry, device)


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
    cdm,meta=open_cdm(cdm_path,split,manifest['smoke'])
    identity=dict(operation='heldout-inference',smoke=manifest['smoke'],rows=meta['row'].tolist(),
                  models=manifest['models'],manifest_sha256=digest(manifest_path/'completion.json'),
                  cdm_sha256=digest(cdm_path/'completion.json'),channels=list(SIGMAS),
                  device=device,runtime=version_identity())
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
    check_predictions(predictions,manifest,manifest_path,split,cdm)
    identity=dict(operation='heldout-freeze',smoke=manifest['smoke'],rows=manifest['rows'],
                  models=manifest['models'],cohort_sha256=manifest['cohort_sha256'],
                  manifest_sha256=digest(manifest_path/'completion.json'),
                  prediction_sha256=digest(predictions/'completion.json'),
                  cdm_sha256=digest(cdm/'completion.json'),config_sha256=manifest['config_sha256'])
    marker = manifest_path.parent/f'.{manifest_path.name}.frozen.json'
    with locked(marker.with_suffix('.lock')):
        if marker.exists() and (read_json(marker)['path'] != str(out.resolve()) or not out.exists()):
            raise ValueError('A frozen prediction set already exists for this manifest')
        with publication(out,identity,scope='internal_heldout_frozen') as dest:
            if dest is not None:
                write_json(dest/'frozen.json',identity)
        ref = dict(path=str(out.resolve()), sha256=digest(out/'completion.json'))
        if marker.exists() and read_json(marker) != ref:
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
    marker=read_json(manifest_path.parent/f'.{manifest_path.name}.frozen.json')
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
            def load(_fold,_cdm):
                for model in manifest['models']:
                    with np.load(predictions/f'{model}.npz',allow_pickle=False) as file:
                        values=file['prediction']
                        yield model,values
            _score(source,manifest['models'],(-1,),load,EVALUATION,dest,
                   dict(identity,scope='internal_heldout',raw_sha256=raw_sha),heldout=True)
    return {'scored':str(out),'smoke':manifest['smoke']}


def extract(manifest_path,split,raw,out,authorization):
    manifest=verify_manifest(manifest_path,split)
    extract_cdm(raw,split,out,manifest,authorization)
    return {'cdm':str(out),'smoke':manifest['smoke']}
