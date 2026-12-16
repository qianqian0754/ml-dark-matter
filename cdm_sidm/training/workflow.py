"""Bind the original fitting algorithms to development-only cohorts and artifacts."""
import os
from pathlib import Path
import platform

import joblib
import numpy as np
import scipy
import sklearn
import torch

from .. import PACKAGE
from ..artifacts.provenance import publication, verify_output
from ..config import BENCHMARK, NEURAL_CONFIG
from ..evaluation.metrics import validate_density
from ..io import SIGMAS, digest, fingerprint, read_json, write_json, write_npz_atomic
from ..models import MATCHED, MODELS, VARIANTS
from ..models.padt import RADIAL
from ..models.simple_logratio import CONFIG as ANALYTICAL_CONFIG, MODEL as ANALYTICAL
from .classical import fit_classical, forecast_classical
from .inference import neural_predict
from .losses import fit_statistics, normalize_numpy
from .monitor import Evaluation, RADIAL_MAE, benchmark, radial_decision
from .neural import fit
from .checkpoints import save_checkpoint

CLASSICAL = ('identity', ANALYTICAL, 'rf')
APPROVED = frozenset(MODELS) | VARIANTS | {RADIAL,'p4'}


def version_identity():
    return dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                sklearn=sklearn.__version__,torch=str(torch.__version__),joblib=joblib.__version__,
                cuda=torch.version.cuda)


def configuration(name, smoke=False):
    if name not in APPROVED:
        raise ValueError(f'Unapproved model {name}')
    if name == ANALYTICAL:
        return dict(ANALYTICAL_CONFIG)
    if name in CLASSICAL:
        cfg=dict(BENCHMARK['rf'],seed=433) if name=='rf' else dict(positive_ratio_floor=1e-6,seed=433)
        if smoke and name=='rf':
            cfg.update(rf_trees=3,rf_pixels_per_map=12,rf_max_depth=5,rf_min_samples_leaf=2,rf_jobs=1)
    else:
        cfg=dict(NEURAL_CONFIG['config'])
        if smoke:
            cfg.update(epochs=1,batch_size=4,threads=2)
    return cfg


def inspect_models():
    stats=dict(log_mean=0.,log_std=1.,prior=np.ones((3,25)).tolist(),
               feature_mean=np.zeros(104).tolist(),feature_std=np.ones(104).tolist())
    from ..models import model_for
    neural={}
    for name in (MATCHED,RADIAL,'padt-radial'):
        model=model_for(name,configuration(name),stats,'cpu')
        neural[name]=sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return dict(models={name:dict(display=display,config=configuration(name),parameters={'identity': 0, ANALYTICAL: 5}.get(name, neural.get(name)))
                        for name,display in MODELS.items()},
                radial_expert_parameters=neural[RADIAL],nominal=NEURAL_CONFIG['nominal'],
                effective=NEURAL_CONFIG['effective'],global_factors=NEURAL_CONFIG['global_factors'])


def _science_source():
    modules=('models','training','data','evaluation')
    return fingerprint({str(f.relative_to(PACKAGE)):digest(f)
                        for module in modules for f in sorted((PACKAGE/module).glob('*.py'))})


def fit_identity(source, name, fold):
    rows=source.roles(name,fold)
    return dict(operation='fit',model=name,fold=fold,science_sha256=_science_source(),
                source_revision=BENCHMARK['source_revision'],cache_receipt_sha256=digest(source.path/'completion.json'),
                rows={role:source.meta['row'][idx].tolist() for role,idx in rows.items()},
                config=configuration(name,source.smoke),smoke=source.smoke)


def _publish_fit_record(folder, selected, checkpoint, state):
    record=dict(**selected,checkpoint=checkpoint,checkpoint_sha256=digest(folder/checkpoint),
                complete=True, model=state['model'],fold=state['fold'])
    if (folder/'statistics.json').is_file():
        record['statistics_sha256']=digest(folder/'statistics.json')
    write_json(folder/'fit.json',record)


def _configure_neural_device(device, smoke):
    use_cuda=device=='cuda'
    if not use_cuda and not smoke:
        raise ValueError('The formal neural protocol requires CUDA BF16. Use a smoke fixture for CPU fitting')
    if use_cuda:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise ValueError('CUDA with native BF16 is required')
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.use_deterministic_algorithms(True,warn_only=True)


def open_fit(source, name, fold, directory):
    directory=Path(directory)
    receipt=verify_output(directory)['identity']
    expected=fit_identity(source,name,fold)
    if any(receipt.get(k)!=v for k,v in expected.items()):
        raise ValueError('Fit model, fold, data roles or scientific configuration differs')
    selected=read_json(directory/'fit.json')
    path=directory/Path(selected['checkpoint']).name
    if (selected['model']!=name or selected['fold']!=fold or not selected['complete']
            or not receipt.get('runtime') or digest(path)!=selected['checkpoint_sha256']):
        raise ValueError('Fitted checkpoint receipt differs from the selected model')
    if selected.get('statistics_sha256') and digest(directory/'statistics.json')!=selected['statistics_sha256']:
        raise ValueError('Fit statistics digest differs')
    return receipt,selected,path


def _references(source, fold, device, directory, stats, config, matched_dir):
    # Both reference fits use the same frozen internal fit/monitor groups.
    paths={RADIAL:directory/RADIAL,MATCHED:matched_dir or directory/MATCHED}
    for model,path in paths.items():
        fit_model(source,model,fold,path,device=device)
    _, radial, path=open_fit(source,RADIAL,fold,paths[RADIAL])
    _, matched, _=open_fit(source,MATCHED,fold,paths[MATCHED])
    radial_state=torch.load(path,weights_only=True,map_location='cpu')
    monitor=source.roles('padt-radial',fold)['monitor']
    maps=source.maps[monitor]
    x,y=maps[:,0],maps[:,1:]
    prior,_=normalize_numpy(np.broadcast_to(x[:,None],y.shape),x,stats['prior'],source.geometry)
    radial_prior=benchmark(Evaluation(x,y,source.geometry),source.meta['halo'][monitor],prior)[RADIAL_MAE]
    radial_score=radial['metrics'][RADIAL_MAE]
    decision=radial_decision(radial_prior,radial_score,config)
    refs=dict(radial=dict(**decision,prior_radial_mae=radial_prior,expert_radial_mae=radial_score,
                          epoch=radial['epoch'],checkpoint_sha256=radial['checkpoint_sha256']),
              matched=dict(metrics=matched['best_pixel_metrics'], epoch=matched['best_pixel_epoch']),
              hashes={model:digest(path/'completion.json') for model,path in paths.items()})
    transfer=None
    if decision['accepted']:
        transfer={key.removeprefix('expert.net.'):value for key,value in radial_state['weights'].items()
                  if key.startswith('expert.net.')}
    return refs,transfer


def fit_model(source, name, fold, out, *, device='cuda', references=None, matched_dir=None):
    out=Path(out).resolve()
    inputs=(source.path.resolve(),)
    if any(out.is_relative_to(p) or p.is_relative_to(out) for p in inputs):
        raise ValueError('Output must be disjoint from the prepared cache')
    identity=fit_identity(source,name,fold)
    identity.update(runtime=version_identity(),device=device if name not in (*CLASSICAL,'p4') else 'cpu')
    cfg=identity['config']
    groups=source.roles(name,fold)
    if name not in (*CLASSICAL,'p4') and not out.exists():
        _configure_neural_device(device,source.smoke)
    restart=out.parent/f'.{out.name}.resume.pt'
    with publication(out,identity) as tmp:
        if tmp is not None:
            if name in CLASSICAL:
                checkpoint=fit_classical(source,name,groups['fit'],cfg,tmp)
                _publish_fit_record(tmp,dict(policy='analytic_or_estimator'),checkpoint,identity)
            else:
                stats=fit_statistics(source,groups['fit'],cfg)
                write_json(tmp/'statistics.json',stats)
                if name=='p4':
                    _publish_fit_record(tmp,dict(policy='fit_only_empirical_prior'),'statistics.json',identity)
                else:
                    refs,transfer=(None,None)
                    if name in VARIANTS:
                        location=references or out.parent/f'.{out.name}.references'
                        refs,transfer=_references(source,fold,device,location,stats,cfg,matched_dir)
                        write_json(tmp/'radial_transfer.json',refs)
                    stats_sha=digest(tmp/'statistics.json')
                    state=dict(config=cfg,device=device,protocol_id=fingerprint(identity),config_sha256=fingerprint(cfg),
                               row_sha256={key:fingerprint(value) for key,value in identity['rows'].items()})
                    trained=fit(restart,source,groups,state,name,stats,stats_sha,refs,transfer)
                    policy='best_radial' if name==RADIAL else 'final'
                    epoch=trained['picks'][policy]
                    weights=trained['weights'] if epoch==cfg['epochs'] else trained['snapshots'][epoch]
                    checkpoint=f'epoch-{epoch:02d}.pt'
                    save_checkpoint(tmp/checkpoint,dict(weights=weights,identity=dict(trained['identity'],epoch=epoch)))
                    write_json(tmp/'history.json',trained['history'])
                    selected=dict(policy=policy,epoch=epoch,metrics=trained['history'][epoch-1]['metrics'],
                                  picks=trained['picks'])
                    if name!=RADIAL:
                        best=trained['picks']['best_pixel']
                        selected.update(best_pixel_epoch=best,best_pixel_metrics=trained['history'][best-1]['metrics'])
                    _publish_fit_record(tmp,selected,checkpoint,identity)
    restart.unlink(missing_ok=True)
    return open_fit(source,name,fold,out)[1]


def infer_model(source,name,fold,fit_dir,out,*,device='cpu',limit=None,include_factors=False):
    directory=Path(fit_dir)
    out=Path(out).resolve()
    if any(out.is_relative_to(p.resolve()) or p.resolve().is_relative_to(out)
           for p in (source.path,directory)):
        raise ValueError('Prediction output must be disjoint from its fitted model and prepared data')
    fit_data,selected,path=open_fit(source,name,fold,directory)
    return infer_outer(source, name, fold, out,
                       lambda cdm: predict_fit(name, fit_data['config'], directory, selected, path,
                                               cdm, source.geometry, device, include_factors=include_factors),
                       receipt_sha=digest(directory/'completion.json'),
                       checkpoint_sha=selected['checkpoint_sha256'], device=device, limit=limit, include_factors=include_factors)


def predict_fit(name, config, directory, selected, path, cdm, geometry, device, *, include_factors=False):
    if name in CLASSICAL:
        return forecast_classical(geometry, name, cdm, config, directory)
    stats = read_json(directory/'statistics.json')
    if name == 'p4':
        base = np.broadcast_to(cdm[:, None], (len(cdm), 3, 100, 100))
        result = normalize_numpy(base, cdm, np.asarray(stats['prior']), geometry)
        return result if include_factors else result[0]
    saved = torch.load(path, weights_only=True, map_location='cpu')
    checkpoint = saved['identity']
    if (checkpoint['model'] != name or checkpoint['epoch'] != selected['epoch']
            or checkpoint['stats_sha256'] != selected['statistics_sha256']):
        raise ValueError('Neural checkpoint differs from its fit receipt')
    torch.set_num_threads(config['threads'])
    return neural_predict(name, config, stats, saved['weights'], cdm, device, include_factors=include_factors)


def infer_outer(source, name, fold, out, predictor, *, receipt_sha, checkpoint_sha, device, limit, include_factors=False):
    outer=source.roles(name,fold)['outer']
    if limit is not None and not 1<=limit<=len(outer):
        raise ValueError('Prediction limit must be inside the outer fold')
    outer=outer[:limit]
    rows=source.meta['row'][outer]
    identity=dict(operation='infer',model=name,fold=fold,rows=rows.tolist(),complete_fold=limit is None, include_factors=include_factors,
                  fit_receipt_sha256=receipt_sha,
                  cache_receipt_sha256=digest(source.path/'completion.json'),checkpoint_sha256=checkpoint_sha,
                  science_sha256=_science_source(),source_revision=BENCHMARK['source_revision'],
                  smoke=source.smoke,device=device,runtime=version_identity())
    with publication(out,identity) as tmp:
        if tmp is not None:
            cdm=source.maps[outer,0]
            result = predictor(cdm)
            prediction, factors = result if include_factors else (result, None)
            extra = {} if factors is None else {'factors': factors}
            validate_density(prediction,(len(rows),3,100,100))
            write_npz_atomic(tmp/'predictions.npz',row=rows,halo=source.meta['halo'][outer],
                             projection=source.meta['projection'][outer],outer_fold=np.full(len(rows),fold),
                             channels=np.asarray(SIGMAS),model_id=np.asarray(name),
                             checkpoint_id=np.asarray(checkpoint_sha),prediction=prediction, **extra)
    return identity
