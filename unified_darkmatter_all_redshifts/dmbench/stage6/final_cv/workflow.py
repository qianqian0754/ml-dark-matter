"""Train on frozen fold roles, reuse vetted weights, and forecast every outer row."""
from pathlib import Path

import numpy as np
import torch

from ...io import digest, read_json, write_csv, write_json
from ...pipeline import fingerprint
from ...neural import save_checkpoint
from ...stage4 import locked, publish_directory
from ...stage5.experiment import receipt, verify_receipt
from ...stage5_cv.metrics import Evaluation
from ..padt.model import RADIAL
from ..padt.physics import Objectives, normalize_numpy
from ..padt_v2.selection import RADIAL_MAE, radial_decision
from ..padt_v2.train import benchmark, fit, forecast, model_for, read_checkpoint, monitor_records, references
from ..padt_v2.protocol import MATCHED
from . import diagnostics
from .archives import audit_reuse, baseline, stage5_markers, write_forecast
from .protocol import HISTORICAL, OLD, fold_root, fold_state, statistics


def prior_audit(source,root,state,groups):
    stats,stats_hash,scales = statistics(source,root,state,groups['fit'],initialize=True)
    dest = root/'reuse'
    with locked(root/'reuse.lock'):
        if not dest.exists():
            legacy = state['source_paths']['legacy']
            outcomes = {}
            if state['fold']==0:
                try:
                    markers = stage5_markers(source,0) if legacy and not state['smoke'] else ({},{})
                    outcomes = audit_reuse(Path(legacy) if legacy else None,state,stats,stats_hash,scales,*markers,source)
                except (ValueError,OSError,KeyError) as exc:
                    outcomes = {m:dict(eligible=False,reason=str(exc)) for m in OLD}
            with publish_directory(dest) as tmp:
                write_json(tmp/'weights.json',outcomes)
                write_json(tmp/'diagnostic_batch.json',diagnostics.batch_manifest(state))
                receipt(tmp,state,('weights.json','diagnostic_batch.json'),stats_sha256=stats_hash)
    return verify_receipt(dest,state)


def training_result(root,state,name):
    folder = root/'training'/name/'result'
    verify_receipt(folder,state)
    result = read_json(folder/'catalog.json')
    if not result['reused']:
        if (result['latest_sha256']!=digest(folder.parent/'latest.pt')
                or any(digest(folder.parent/'diagnostics'/f'epoch-{int(e):02d}.json')!=sha
                       for e,sha in result['diagnostic_sha256'].items())):
            raise ValueError(f'{name} training state or diagnostics changed')
    return result


def checkpoint(root,state,name,policy):
    folder = root/'training'/name/'result'
    result = training_result(root,state,name)
    entry = next(e for e in result['entries'] if policy in e['categories'])
    if result['reused']:
        saved = read_checkpoint(Path(state['source_paths']['legacy']),entry)
    else:
        path = folder/entry['file']
        if digest(path)!=entry['sha256']:
            raise ValueError(f'Frozen {name} checkpoint changed')
        saved = torch.load(path,weights_only=True,map_location='cpu')
        if saved['identity']!=entry['identity']:
            raise ValueError('Checkpoint metadata differs from the training receipt')
    return saved['weights'],entry


def make_refs(source,root,state,groups):
    dest = root/'references'
    with locked(root/'references.lock'):
        if not dest.exists():
            stats,_,_ = statistics(source,root,state,groups['fit'])
            _, radial = checkpoint(root,state,RADIAL,'best_radial')
            # Final is for reporting only. The existing best-pixel monitor reference controls checkpoint retention.
            _, matched = checkpoint(root,state,MATCHED,'best_pixel')
            old_radial = training_result(root,state,RADIAL)
            old_matched = training_result(root,state,MATCHED)
            if old_radial['reused'] and old_matched['reused']:
                legacy = Path(state['source_paths']['legacy'])
                old_state = read_json(legacy/'plan.json')
                ref = references(legacy,old_state,digest(root/'statistics/fit.json'))
                init = ref['radial']
                score,expert = init['empirical_prior_radial_mae_pp'],init['pretrained_radial_mae_pp']
            else:
                data = source.maps[groups['monitor']]
                x,y = data[:,0],data[:,1:]
                prior,_ = normalize_numpy(np.broadcast_to(x[:,None],y.shape),x,stats['prior'],source.geometry)
                score = benchmark(Evaluation(x,y,source.geometry),source.meta['halo'][groups['monitor']],prior)[RADIAL_MAE]
                expert = radial['metrics'][RADIAL_MAE]
                init = radial_decision(score,expert,state['config'])
            with publish_directory(dest) as tmp:
                write_json(tmp/'radial.json',dict(epoch=radial['epoch'],checkpoint_sha256=radial['sha256'],
                           prior_radial_mae=score,expert_radial_mae=expert,
                           **{k:init[k] for k in ('relative_improvement','accepted','learning_rate','min_learning_rate')}))
                write_json(tmp/'matched.json',dict(epoch=matched['epoch'],checkpoint_sha256=matched['sha256'],
                                                 metrics=matched['metrics']))
                receipt(tmp,state,('radial.json','matched.json'))
    return load_refs(root,state)


def load_refs(root,state):
    folder = root/'references'
    marker = verify_receipt(folder,state)
    return dict(radial=read_json(folder/'radial.json'), matched=read_json(folder/'matched.json'),hashes=marker['artifacts'])


def train_task(source,root,state,groups,name):
    if name not in state['tasks']:
        raise ValueError('Unknown training configuration')
    folder = root/'training'/name
    dest = folder/'result'
    with locked(folder/'job.lock'):
        if dest.exists():
            return training_result(root,state,name)
        stats, stats_hash, scales = statistics(source,root,state,groups['fit'])
        verify_receipt(root/'reuse',state)
        reuse = read_json(root/'reuse/weights.json').get(name,{})
        if reuse.get('eligible'):
            # Preserve all old checkpoint bytes and histories in their original read-only run.
            historical = Path(state['source_paths']['legacy'])/'training'/name/'selected'
            for entry in reuse['source_catalog']['entries']:
                read_checkpoint(Path(state['source_paths']['legacy']),entry)
            with publish_directory(dest) as tmp:
                write_json(tmp/'catalog.json',dict(reused=True,entries=reuse['source_catalog']['entries'],
                                                  provenance=reuse,history=str(historical/'history.json'),
                                                  history_sha256=digest(historical/'history.json')))
                return receipt(tmp,state,('catalog.json',),model=name)
        spatial = name not in (RADIAL,MATCHED)
        refs = load_refs(root,state) if spatial else None
        transfer = None
        if spatial and refs['radial']['accepted']:
            weights,_ = checkpoint(root,state,RADIAL,'best_radial')
            transfer = {k.removeprefix('expert.net.'):v for k,v in weights.items() if k.startswith('expert.net.')}
        cfg = state['config']
        latest = folder/'latest.pt'
        observed = read_json(root/'reuse/diagnostic_batch.json')
        schedule = observed['epochs'] if spatial and any(state['effective'][name][1:]) else []
        saved = torch.load(latest,weights_only=True,map_location='cpu') if latest.is_file() else None
        stops = sorted(set([*schedule,cfg['epochs']]))
        for stop in stops:
            if saved is None or len(saved['history'])<stop:
                saved = fit(latest,source,groups,state,name,stats,stats_hash,refs,transfer,stop=stop)
            if stop in schedule:
                weight = saved['weights'] if stop==len(saved['history']) else saved['snapshots'].get(stop)
                event_path = folder/'diagnostics'/f'epoch-{stop:02d}.json'
                if weight is None:
                    marker = read_json(event_path) if event_path.is_file() else {}
                    rec = marker.get('record',{})
                    if (not rec or fingerprint(rec)!=marker.get('sha256')
                            or rec['identity']!=dict(protocol_id=state['protocol_id'],fold=state['fold'],model_id=name,
                              epoch=stop,diagnostic_row_hash=observed['diagnostic_row_hash'])):
                        raise ValueError(f'Cannot recover {name} diagnostic epoch {stop} without corresponding weights')
                    continue
                model = model_for(name,cfg,stats,state['device'])
                objective = Objectives(model.annular,cfg['sigma']).to(state['device'])
                diagnostics.event(event_path,source,state,name,stop,weight,model,objective,scales,observed)
        with publish_directory(dest) as tmp:
            write_json(tmp/'history.json',saved['history'])
            write_csv(tmp/'monitor.csv',list(monitor_records(saved['history'])))
            chosen = saved['picks']
            entries = []
            for epoch in sorted(set(chosen.values())-{None}):
                file = f'epoch-{epoch:02d}.pt'
                weights = saved['weights'] if epoch==cfg['epochs'] else saved['snapshots'][epoch]
                identity = dict(**saved['identity'],epoch=epoch)
                save_checkpoint(tmp/file,dict(weights=weights,identity=identity))
                entries.append(dict(epoch=epoch,file=file,sha256=digest(tmp/file),identity=identity,
                                    categories=[n for n,v in chosen.items() if v==epoch],
                                    metrics=saved['history'][epoch-1]['metrics']))
            event_hashes = {str(e):digest(folder/'diagnostics'/f'epoch-{e:02d}.json') for e in schedule}
            write_json(tmp/'catalog.json',dict(reused=False,entries=entries,categories=chosen,diagnostic_sha256=event_hashes,
                                              latest_sha256=digest(latest),history='history.json'))
            return receipt(tmp,state,[p.name for p in tmp.iterdir()],model=name)


def forecasts(source,root,state,groups):
    dest = root/'forecast'
    with locked(root/'forecast.lock'):
        if dest.exists():
            return verify_receipt(dest,state)
        stats,_,_ = statistics(source,root,state,groups['fit'])
        fold, idx = state['fold'],groups['outer']
        x = source.maps[idx,0]  # the only array accessed on the outer fold during inference
        shape = (len(idx),3,*x.shape[-2:])
        ids = source.meta['row'][idx]
        history = {}
        with publish_directory(dest) as tmp:
            def save(name,p,cp,factors=None,detail=None):
                write_forecast(tmp/f'{name}.npz',source.meta,idx,fold,name,cp,p,factors,detail)

            repeated = np.broadcast_to(x[:,None],shape)
            save('identity',repeated,'cdm-identity')
            p,factors = normalize_numpy(repeated,x,stats['prior'],source.geometry)
            save('p4',p,digest(root/'statistics/fit.json'),factors)
            for model in state['tasks']:
                w,entry = checkpoint(root,state,model,'best_radial' if model==RADIAL else 'final')
                predictor = model_for(model,state['config'],stats,state['device'])
                predictor.load_state_dict(w)
                p,factors,a = forecast(predictor,x,state['device'],state['config']['batch_size'],detail=True)
                details = (None if a is None else np.stack((a.mean((-2,-1)),a.std((-2,-1)),
                      (a<.55).mean((-2,-1)),(a>1.45).mean((-2,-1))),axis=-1))
                save(model,p,entry['sha256'],factors,details)
            try:
                marker,_ = stage5_markers(source,fold)
            except (OSError,KeyError,ValueError) as exc:
                marker = None
                history = {n:dict(available=False,reason=str(exc)) for n in HISTORICAL}
            if marker is not None:
                for name in HISTORICAL:
                    try:
                        p,cp = baseline(source,fold,name,ids,marker)
                        save(name,p,cp)
                        history[name] = dict(available=True,checkpoint=cp,
                                             protocol=source.historical['protocol_id'])
                    except (OSError,KeyError,ValueError,RuntimeError) as exc:
                        history[name] = dict(available=False,reason=str(exc))
            write_json(tmp/'historical.json',history)
            return receipt(tmp,state,[p.name for p in tmp.iterdir()],rows=ids.tolist(),heldout_scored=False)


def context(source,state,groups,out,fold):
    return source,fold_root(out,fold),fold_state(state,fold),groups[fold]
