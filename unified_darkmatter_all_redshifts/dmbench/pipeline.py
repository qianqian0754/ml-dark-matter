"""Explicit prepare -> CV -> selection lock -> development refit -> test stages."""
import hashlib
import json
import platform
import time
from pathlib import Path
import joblib
import numpy as np
import scipy
import sklearn
import torch
from . import __version__
from .classical import (GAUSSIAN_CANDIDATES,fit_affine,fit_simple,classical_predict,
                        fit_forest,forest_predict)
from .data import load_cache,partitions,augmentation_mode
from .geometry import Geometry
from .io import digest,read_json,write_json,write_csv
from .metrics import evaluate_arrays,mean_score,summarize,paired_differences
from .neural import train,predict,load,project_positive
from .models import conditioning_keys
from .transforms import Transform

REPORT_METRICS=['log10_mae','pixel_mape_pct','raw_mae','raw_rmse','radial_change_mae_pp','radial_raw_mae',
                'pixel_relative_delta_mae_pp','center_mean_error_pct','inner_mean_error_pct','outer_mean_error_pct',
                'center_pixel_mape_pct','inner_pixel_mape_pct','outer_pixel_mape_pct',
                'sector_mean_error_pct','sector_pixel_error_pct','delta_correlation','delta_std_ratio',
                'delta_l1_skill','total_map_sum_error_pct','projected_pixels_pct']

def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()

def candidate_name(family,kind,radial=0.):
    return f'{family}__{kind}__radial{radial:g}'

def matrix(config):
    jobs=[]
    for fold in range(5):
        jobs.append(dict(family='classical',fold=fold,seed=0,kind='native',radial_weight=0.))
        for family in config['families']:
            for kind in config['target_representations']:
                for radial in ([0.] if family=='random_forest' else config['radial_weights']):
                    for seed in config['seeds']:
                        jobs.append(dict(family=family,fold=fold,seed=seed,kind=kind,radial_weight=radial))
    return [dict(job_id=i,**job) for i,job in enumerate(jobs)]

def plan(cache,config,out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    _,_,cohort=load_cache(cache)
    augmentation_mode(config)
    if config['folds']!=5 or config['redshift']!=cohort['redshift'] or config['split_seed']!=cohort['split_seed']:
        raise ValueError('Configuration and prepared cohort disagree')
    code_files={p.name:digest(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
    protocol=dict(version=__version__,config=config,cohort=cohort,cohort_hash=digest(Path(cache)/'cohort.npz'),
                  code_hashes=code_files,jobs=matrix(config))
    protocol['protocol_id']=fingerprint(protocol)
    path=out/'protocol.json'
    if path.exists() and read_json(path)!=protocol:
        raise ValueError('Existing run has a different protocol/code; choose a new run directory')
    write_json(path,protocol)
    write_csv(out/'job_matrix.csv',protocol['jobs'])
    write_json(out/'environment.json',dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
        sklearn=sklearn.__version__,torch=torch.__version__,cuda_available=torch.cuda.is_available()))
    print(f'Planned {len(protocol["jobs"])} CV jobs; no test predictions have been made.',flush=True)
    return protocol

def context(cache,out):
    out=Path(out); protocol=read_json(out/'protocol.json'); config=protocol['config']
    if digest(Path(cache)/'cohort.npz')!=protocol['cohort_hash']:
        raise ValueError('Prepared split differs from the planned split')
    for name,expected in protocol['code_hashes'].items():
        if digest(Path(__file__).parent/name)!=expected:
            raise ValueError(f'Code changed after planning: {name}; create a new run directory')
    maps,meta,cohort=load_cache(cache)
    return maps,meta,Geometry(bin_width=config['radial_bin_width']),config,protocol

def run_cv_job(cache,out,job_id):
    out=Path(out); maps,meta,geo,config,protocol=context(cache,out)
    job=protocol['jobs'][job_id]
    folder=out/'cv'/f'job_{job_id:04d}'
    if (folder/'complete.json').exists():
        done=read_json(folder/'complete.json')
        if done['protocol_id']!=protocol['protocol_id'] or done['job']!=job:
            raise ValueError('Completed job does not match this protocol')
        return done
    folder.mkdir(parents=True,exist_ok=True)
    tr,va=partitions(meta,job['fold']); x=np.asarray(maps[va,0]); y=np.asarray(maps[va,1:])
    assert not np.intersect1d(tr,va).size and not np.any(meta['fold'][np.r_[tr,va]]<0)
    family,kind,seed=job['family'],job['kind'],job['seed']; records=[]; details={}; started=time.perf_counter()
    if family=='classical':
        specs={'identity':dict(family='identity'),'log_affine':fit_affine(maps,tr),
               'simple_function':fit_simple(maps,meta,tr,geo)}
        specs.update({f'gaussian__{domain}__{sigma:g}':dict(family='gaussian',domain=domain,sigma_pixels=sigma)
                      for sigma,domain in GAUSSIAN_CANDIDATES})
        for name,spec in specs.items():
            p,changed=project_positive(x,classical_predict(spec,x,geo),config['positive_ratio_floor'])
            records.extend(evaluate_arrays(x,y,p,meta,va,geo,name,raw_nonpositive=changed))
        write_json(folder/'specs.json',specs)
    else:
        name=candidate_name(family,kind,job['radial_weight'])
        if family=='random_forest':
            model,transform,details=fit_forest(maps,tr,geo,config,kind,seed)
            p,changed=project_positive(x,forest_predict(model,x,transform,kind,geo),config['positive_ratio_floor'])
            # CV forests are refitted from saved settings; final forests are saved for deployment.
        else:
            model,transform,details=train(maps,meta,tr,va,geo,config,family,kind,seed,folder,
                                           radial_weight=job['radial_weight'])
            p,changed=predict(model,x,transform,kind,geo,config,next(model.parameters()).device,
                              {k:meta[k][va] for k in conditioning_keys(config)})
        records=evaluate_arrays(x,y,p,meta,va,geo,name,seed,changed)
    write_json(folder/'validation_metrics.json',records)
    done=dict(protocol_id=protocol['protocol_id'],job=job,seconds=time.perf_counter()-started,
              train_rows=meta['row'][tr].tolist(),validation_rows=meta['row'][va].tolist(),details=details)
    write_json(folder/'complete.json',done)
    print(f'Completed CV job {job_id}: {family}, fold {job["fold"]}, {kind}, seed {seed}',flush=True)
    return done

def select(out):
    out=Path(out); protocol=read_json(out/'protocol.json'); config=protocol['config']
    records=[]; completed=[]; missing=[]
    for job in protocol['jobs']:
        folder=out/'cv'/f'job_{job["job_id"]:04d}'
        if not (folder/'complete.json').exists(): missing.append(job['job_id']); continue
        done=read_json(folder/'complete.json')
        if done['protocol_id']!=protocol['protocol_id'] or done['job']!=job:
            raise ValueError('Incompatible completed CV job')
        records.extend(read_json(folder/'validation_metrics.json')); completed.append(done)
    if missing:
        raise ValueError(f'Cannot select before every planned CV job completes. Missing IDs: {missing}')
    table=[]
    for name in sorted({r['model'] for r in records}):
        subset=[r for r in records if r['model']==name]
        table.append(dict(candidate=name,primary_score=mean_score(subset,config['primary_metric']),
                          pixel_mape_pct=mean_score(subset,'pixel_mape_pct'),
                          radial_change_mae_pp=mean_score(subset,'radial_change_mae_pp')))
    choices={}
    for family in config['families']:
        best=min([r for r in table if r['candidate'].startswith(family+'__')],key=lambda r:(r['primary_score'],r['candidate']))
        name=best['candidate']; matching=[d for d in completed if candidate_name(d['job']['family'],d['job']['kind'],d['job']['radial_weight'])==name]
        spec=matching[0]['job']
        epochs={str(seed):int(np.median([d['details']['best_epoch'] for d in matching if d['job']['seed']==seed]))
                for seed in config['seeds']} if family!='random_forest' else {}
        choices[family]=dict(kind=spec['kind'],radial_weight=spec['radial_weight'],refit_epochs=epochs,
                             candidate=name,cv_primary=best['primary_score'])
    gaussian=min([r for r in table if r['candidate'].startswith('gaussian__')],key=lambda r:(r['primary_score'],r['candidate']))
    _,domain,sigma=gaussian['candidate'].split('__')
    choices['gaussian']=dict(family='gaussian',domain=domain,sigma_pixels=float(sigma))
    selection=dict(protocol_id=protocol['protocol_id'],choices=choices,primary_metric=config['primary_metric'],
        selection_data='Five-fold out-of-fold development predictions, equal halo weight and mean across seeds and three targets',
        refit_rule='Use all development halos; fixed epochs = per-seed median best CV epoch; no test-based stopping',
        status='locked_before_test')
    write_csv(out/'cv_comparison.csv',table)
    write_json(out/'selection.json',selection)
    return selection

def refit(cache,out):
    out=Path(out); maps,meta,geo,config,protocol=context(cache,out)
    selection=read_json(out/'selection.json')
    if selection['protocol_id']!=protocol['protocol_id']:
        raise ValueError('Selection lock mismatch')
    dev=np.flatnonzero(meta['fold']>=0); folder=out/'final'; folder.mkdir(parents=True,exist_ok=True)
    specs=dict(identity=dict(family='identity'),gaussian=selection['choices']['gaussian'],
               log_affine=fit_affine(maps,dev),simple_function=fit_simple(maps,meta,dev,geo))
    write_json(folder/'classical.json',specs)
    for family in config['families']:
        choice=selection['choices'][family]
        for seed in config['seeds']:
            dest=folder/f'{family}_s{seed}'; dest.mkdir(parents=True,exist_ok=True)
            if (dest/'complete.json').exists():
                if read_json(dest/'complete.json')['selection_hash']!=fingerprint(selection):
                    raise ValueError('Refit checkpoint belongs to another selection')
                continue
            if family=='random_forest':
                forest,transform,details=fit_forest(maps,dev,geo,config,choice['kind'],seed)
                joblib.dump(dict(model=forest,transform=transform.to_dict(),kind=choice['kind'],config=config,
                                 train_rows=meta['row'][dev].tolist()),dest/'forest.joblib',compress=3)
                write_json(dest/'run.json',details)
            else:
                train(maps,meta,dev,None,geo,config,family,choice['kind'],seed,dest,
                      fixed_epochs=choice['refit_epochs'][str(seed)],radial_weight=choice['radial_weight'])
            write_json(dest/'complete.json',dict(selection_hash=fingerprint(selection),train_rows=meta['row'][dev].tolist()))
    write_json(folder/'complete.json',dict(protocol_id=protocol['protocol_id'],selection_hash=fingerprint(selection)))

def test(cache,out):
    out=Path(out); maps,meta,geo,config,protocol=context(cache,out)
    selected=read_json(out/'selection.json'); done=read_json(out/'final'/'complete.json')
    if done['protocol_id']!=protocol['protocol_id'] or done['selection_hash']!=fingerprint(selected):
        raise ValueError('Finish the locked development refit before testing')
    ix=np.flatnonzero(meta['fold']<0); x=np.asarray(maps[ix,0]); y=np.asarray(maps[ix,1:]); predictions={}; records=[]
    for name,spec in read_json(out/'final'/'classical.json').items():
        p,changed=project_positive(x,classical_predict(spec,x,geo),config['positive_ratio_floor'])
        predictions[name]=p.astype(np.float32)
        records.extend(evaluate_arrays(x,y,p,meta,ix,geo,name,raw_nonpositive=changed))
    for family in config['families']:
        seedpred=[]; change_rates=[]
        for seed in config['seeds']:
            folder=out/'final'/f'{family}_s{seed}'
            if read_json(folder/'complete.json')['selection_hash']!=fingerprint(selected):
                raise ValueError('Refit model mismatch')
            if family=='random_forest':
                saved=joblib.load(folder/'forest.joblib')
                p,changed=project_positive(x,forest_predict(saved['model'],x,Transform(**saved['transform']),saved['kind'],geo),config['positive_ratio_floor'])
            else:
                device=config['device']
                if device=='auto': device='cuda' if torch.cuda.is_available() else 'cpu'
                model,transform,saved=load(folder/'checkpoint.pt',device)
                p,changed=predict(model,x,transform,saved['kind'],geo,config,device,
                                  {k:meta[k][ix] for k in conditioning_keys(config)})
            seedpred.append(p); change_rates.append(changed.astype(float))
            records.extend(evaluate_arrays(x,y,p,meta,ix,geo,f'{family}_s{seed}',seed,changed))
        p=np.mean(seedpred,axis=0); predictions[family]=p.astype(np.float32)
        records.extend(evaluate_arrays(x,y,p,meta,ix,geo,family,raw_nonpositive=np.mean(change_rates,axis=0)))
    target=out/'test'; target.mkdir(parents=True,exist_ok=True)
    write_csv(target/'per_map_metrics.csv',records)
    write_json(target/'per_map_metrics.json',records)
    write_csv(target/'summary.csv',summarize(records,REPORT_METRICS))
    by_redshift=[]
    for z in sorted({r['redshift'] for r in records}):
        by_redshift.extend(dict(redshift=z,**r) for r in summarize(
            [r for r in records if r['redshift']==z],REPORT_METRICS))
    write_csv(target/'summary_by_redshift.csv',by_redshift)
    pairs=[]
    for family in config['families']:
        for reference in ('identity','simple_function'):
            pairs.extend(paired_differences(records,family,reference,['log10_mae','pixel_mape_pct','radial_change_mae_pp']))
    if 'unet' in config['families']:
        for family in ('cnn','random_forest'):
            if family in config['families']:
                pairs.extend(paired_differences(records,'unet',family,['log10_mae','pixel_mape_pct','radial_change_mae_pp']))
    write_csv(target/'paired_differences.csv',pairs)
    deltas={f'delta_{name}':p.astype(float)-x[:,None] for name,p in predictions.items()}
    np.savez_compressed(target/'predictions.npz',cdm=x,sidm_true=y,row=meta['row'][ix],halo=meta['halo'][ix],
                        projection=meta['projection'][ix],redshift=meta['redshift'][ix],mass=meta['mass'][ix],
                        partition='test',**predictions,**deltas)
    write_json(target/'evaluation.json',dict(protocol_id=protocol['protocol_id'],selection_hash=fingerprint(selected),
        geometry=geo.describe(),n_halos=len(np.unique(meta['halo'][ix])),n_maps=len(ix),purpose=config['purpose'],
        point_prediction='Arithmetic mean of all prespecified seed predictions; each seed is also reported',
        confidence_interval='1000 paired halo bootstrap draws; conditional on the trained model, not seed variance',
        projected_pixels='For ensembles this is mean component correction rate, not correction of the ensemble',
        units='Native projected total-map values (includes baryons); physical pixel area and 3D density unknown'))
    return records
