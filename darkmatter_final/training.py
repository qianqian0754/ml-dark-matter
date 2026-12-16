"""Frozen fit recipes, checkpoint loading and development-only prediction."""
import os
import platform
import shutil

import joblib
import numpy as np
import sklearn
import torch

from dmbench.classical import fit_forest
from dmbench.data import partitions
from dmbench.io import digest, read_json, write_json
from dmbench.neural import save_checkpoint
from dmbench.stage6.final_cv.archives import write_forecast
from dmbench.stage6.final_cv.workflow import checkpoint, load_refs
from dmbench.stage6.padt_v2 import train as spatial
from dmbench.stage6.padt_v2.selection import radial_decision
from dmbench.transforms import Transform

from . import PROJECT
from .ablation import DESIGN
from .artifacts import implementation, publication, verify_output
from .models import MODELS, NEURAL, analytical_predict, neural_predict, random_forest_predict


def inspect(development, _args):
    audit = development.audit
    _, state, _, (stats, _, _) = development.training_state(0)
    models = dict(MODELS)
    counts = {name:sum(p.numel() for p in spatial.model_for(name,state['config'],stats,'cpu').parameters()
                       if p.requires_grad) for name in NEURAL}
    job = development.job(0, 'random_forest')
    return dict(models=models, trainable_parameters=counts, fitted_neural_epochs=state['config']['epochs'],
                padt_weights=state['effective']['padt-radial'],
                rf={key:job['config'][key] for key in job['config'] if key.startswith('rf_')},
                seed=development.old['seed'], channels_cm2_g=[0.1, 0.3, 1.0],
                counts=audit.summary['outer_counts'], investigation_settings={
                    group: {model:dict(nominal=state['nominal'].get(model), effective=state['effective'].get(model))
                            for model in setting['models']} for group, setting in DESIGN.items()})


def _rf_identity(development, fold):
    audit = development.audit
    indices, _ = partitions(audit.meta, fold)
    job = development.job(fold, 'random_forest')
    return dict(model='rf', fold=fold, job=job, seed=development.old['seed'],
                train_rows=audit.meta['row'][indices].tolist())


def fit(development, args):
    name, fold = args.model, args.fold
    audit = development.audit
    identity = dict(development.identity, operation='fit', model=name, fold=fold,
                    implementation=implementation(__file__, PROJECT/'models.py', PROJECT/'artifacts.py'),
                    runtime=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                                 sklearn=sklearn.__version__, joblib=joblib.__version__))
    if name == 'rf':
        identity.update(_rf_identity(development, fold))
    with publication(args.out, identity) as tmp:
        if tmp is not None:
            if name == 'identity':
                write_json(tmp/'model.json', dict(family=name, fit_rows=[], parameter_free=True))
            elif name == 'simple_function':
                # This final benchmark already has all five analytical fits.
                _, entry = development.simple(fold, audit.source.maps[audit.groups[fold]['outer'], 0])
                write_json(tmp/'model.json', entry)
            elif name == 'rf':
                indices, _ = partitions(audit.meta, fold)
                forest, transform, details = fit_forest(audit.source.maps, indices, audit.source.geometry,
                                                       identity['job']['config'], 'log_ratio', identity['seed'])
                joblib.dump(forest, tmp/'forest.joblib', compress=3)
                write_json(tmp/'transform.json', transform.to_dict())
                write_json(tmp/'fit.json', details)
            else:
                _fit_spatial(development, name, fold, args.out.resolve(), tmp)
    return dict(model=name, fold=fold, artifact=str(args.out), scope='development')


def _fit_spatial(development, name, fold, out, tmp):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError('The frozen neural fit requires CUDA with native BF16')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    root, state, groups, (stats, stats_sha, _) = development.training_state(fold, normalization_device="cuda")
    refs, transfer = None, None
    if name == 'padt-radial':
        refs = load_refs(root, state)
        radial, entry = checkpoint(root, state, 'radial-expert', 'best_radial')
        check = refs['radial']
        decision = radial_decision(check['prior_radial_mae'], check['expert_radial_mae'], state['config'])
        if (check['checkpoint_sha256'] != entry['sha256'] or check['epoch'] != entry['epoch'] or
                any(check[key] != value for key, value in decision.items())):
            raise ValueError('Radial pretraining receipt does not match the frozen transfer decision')
        if check['accepted']:
            transfer = {k.removeprefix('expert.net.'):v for k, v in radial.items() if k.startswith('expert.net.')}
    restart = out.parent/f'.{out.name}.latest.pt'
    trained = spatial.fit(restart, development.audit.source, groups, state, name, stats, stats_sha, refs, transfer)
    epoch = len(trained['history'])
    if epoch != state['config']['epochs']:
        raise ValueError('The fixed epoch horizon did not complete')
    save_checkpoint(tmp/f'epoch-{epoch:02d}.pt', dict(weights=trained['weights'],
                    identity=dict(trained['identity'], epoch=epoch)))
    shutil.copyfile(restart, tmp/'latest.pt')
    write_json(tmp/'history.json', trained['history'])


def infer(development, args):
    audit = development.audit
    name, fold = args.model, args.fold
    indices = audit.groups[fold]['outer']
    count = len(indices) if args.limit is None else args.limit
    if not 1 <= count <= len(indices):
        raise ValueError(f'Use 1 to {len(indices)} assessment projections')
    if (args.fit_dir and name != 'rf') or (args.replay and name == 'rf' and not args.fit_dir):
        raise ValueError('RF replay uses a separately verified --fit-dir, or omit --replay for its saved forecast')

    x = audit.source.maps[indices, 0]
    if name == 'simple_function':
        archived, entry = development.simple(fold, x)
        checkpoint_id = entry['archive_sha256']
    else:
        stream = audit.predictions(fold)
        try:
            archived = next(prediction for model, prediction in stream if model == name)
        finally:
            stream.close()
        entry = audit.summary['folds'][-1]['models'][name]
        if entry != development.audit_reference['folds'][fold]['models'][name]:
            raise ValueError('Forecast and checkpoint differ from the verified benchmark')
        checkpoint_id = entry['checkpoint_id']

    prediction = archived[:count]
    method = 'verified_archive'
    if args.replay or args.fit_dir:
        method = 'development_replay'
        if name == 'identity':
            prediction = analytical_predict(dict(family=name), x[:count], audit.source.geometry, 1e-6)
        elif name == 'simple_function':
            prediction = analytical_predict(entry['parameters'], x[:count], audit.source.geometry,
                                             development.job(fold, 'classical')['config']['positive_ratio_floor'])
        elif name in NEURAL:
            root, state, _, (stats, _, _) = development.training_state(fold)
            weights, selected = checkpoint(root, state, name, 'final')
            if selected['sha256'] != checkpoint_id:
                raise ValueError('Selected checkpoint differs from the saved forecast')
            torch.set_num_threads(state['config']['threads'])
            prediction = neural_predict(name, state['config'], stats, weights, x[:count], 'cpu')
        elif name == 'rf':
            done = verify_output(args.fit_dir)
            expected = _rf_identity(development, fold)
            if (done['identity'].get('operation') != 'fit' or
                    any(done['identity'].get(k) != v for k, v in dict(development.identity, **expected).items())):
                raise ValueError('RF estimator and transform do not match the frozen fit')
            # Only load estimator objects that were published by this trusted project.
            forest = joblib.load(args.fit_dir/'forest.joblib')
            transform = Transform(**read_json(args.fit_dir/'transform.json'))
            prediction = random_forest_predict(forest, transform, x[:count], audit.source.geometry,
                                              expected['job']['config']['positive_ratio_floor'])
            checkpoint_id = digest(args.fit_dir/'forest.joblib')
    delta = np.log10(prediction.astype(np.float64))-np.log10(archived[:count].astype(np.float64))
    result = dict(model=name, fold=fold, source=method, rows=audit.meta['row'][indices[:count]].tolist(),
                  shape=list(prediction.shape), dtype=str(prediction.dtype), checkpoint_id=checkpoint_id,
                  complete_fold=count == len(indices), max_abs_log_difference_from_archive=float(np.abs(delta).max()))
    if args.out is not None:
        identity = dict(development.identity, operation='infer', **result)
        with publication(args.out, identity) as tmp:
            if tmp is not None:
                write_forecast(tmp/'predictions.npz', audit.meta, indices[:count], fold,
                               name, checkpoint_id, prediction)
                write_json(tmp/'inference.json', result)
    return result
