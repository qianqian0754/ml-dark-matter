"""Five-fold analytical investigation with a separate publication receipt."""
import importlib.util
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np

from ..artifacts.provenance import csv_records, implementation, publication, verify_output
from ..config import BENCHMARK
from ..data.splits import partitions
from ..evaluation.metrics import ADJACENT, validate_density
from ..evaluation.statistics import Bootstrap, halo_values, paired_rows, PAIRED_KEYS, PAIRED_SCOPES
from ..io import SIGMAS, digest, fingerprint, read_json, write_csv, write_json, write_npz_atomic
from ..models import MODELS
from ..models.simple_logratio import CONFIG, MODEL, SOURCE_SHA256, fit_parameters, log_ratio, predict
from ..training.workflow import version_identity
from .benchmark import _score

INVESTIGATION = ('identity','simple_function',MODEL,'rf','matched-unet','padt-radial')
TABLES = ('overall_benchmark','per_cross_section','per_redshift','per_fold','per_halo','per_projection',
          'radial_profiles','central_responses','central_contrasts','absolute_profiles','radial_errors',
          'central_single_channel_errors','central_halo_errors','individual_profiles')


def _reference_module(path):
    if path is None:
        return None
    if digest(path)!=SOURCE_SHA256:
        raise ValueError('Expected the reviewed fit_simple_function_mass.py')
    spec=importlib.util.spec_from_file_location('supplied_fit',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def candidate_rows(source, fold):
    fit, outer = partitions(source.meta,fold)
    return fit,outer,source.meta['row'][fit],source.meta['row'][outer]


def verify_member(source, folder, fold, *, forecasts=True):
    identity=verify_output(folder)['identity']
    fit,outer,fit_rows,rows=candidate_rows(source,fold)
    expected=dict(operation='candidate-fold',model=MODEL,fold=fold,config_sha256=fingerprint(CONFIG),
                  cache_sha256=digest(source.path/'completion.json'),fit_rows=fit_rows.tolist(),
                  outer_rows=rows.tolist(),smoke=source.smoke)
    if any(identity.get(key)!=value for key,value in expected.items()):
        raise ValueError(f'Incompatible candidate fit for fold {fold}')
    record=read_json(folder/'coefficients.json')
    if record['fold']!=fold or record['config']!=CONFIG:
        raise ValueError('Candidate configuration or fold changed')
    log_ratio(source.geometry.centers,record['parameters'])
    if forecasts:
        with np.load(folder/'predictions.npz',allow_pickle=False) as saved:
            keys=dict(row=rows,halo=source.meta['halo'][outer],projection=source.meta['projection'][outer],
                      outer_fold=np.full(len(rows),fold),channels=np.asarray(SIGMAS),model_id=np.asarray(MODEL),
                      checkpoint_id=np.asarray(digest(folder/'coefficients.json')))
            if any(not np.array_equal(saved[key],value) for key,value in keys.items()):
                raise ValueError('Candidate prediction rows, channels or fitted artifact changed')
            prediction=saved['prediction']
        validate_density(prediction,(len(rows),3,100,100))
        return record,prediction
    return record


def fit_candidate(source, folder, fold, reference=None):
    fit,outer,fit_rows,rows=candidate_rows(source,fold)
    identity=dict(operation='candidate-fold',model=MODEL,fold=fold,config_sha256=fingerprint(CONFIG),
                  cache_sha256=digest(source.path/'completion.json'),fit_rows=fit_rows.tolist(),
                  outer_rows=rows.tolist(),smoke=source.smoke,
                  reference_sha256=SOURCE_SHA256 if reference else None,runtime=version_identity())
    with publication(folder,identity) as out:
        if out is None:
            return
        start=perf_counter()
        geom=source.geometry
        profiles=np.concatenate([geom.profile(source.maps[part]) for part in np.array_split(fit,24) if len(part)])
        target=np.log10(profiles[:,1:]/profiles[:,:1])
        parameters,optimizer=fit_parameters(geom.centers,target)
        fit_seconds=perf_counter()-start
        cdm=source.maps[outer,0]
        start=perf_counter()
        prediction=predict(cdm,parameters,geom)
        predict_seconds=perf_counter()-start
        expected=geom.profile(cdm)[:,None]*10.**log_ratio(geom.centers,parameters)
        actual=geom.profile(prediction)
        np.testing.assert_allclose(actual,expected,rtol=2e-14,atol=0.)
        equivalence=dict(profile_map_max_relative=float(np.max(np.abs(actual/expected-1))))
        if reference:
            reference_radii,_=reference.annular_means(np.ones((100,100)))
            np.testing.assert_array_equal(reference_radii,geom.centers)
            original=reference.fit_parameters(geom.centers,np.zeros(len(fit)),target,use_mass=False)
            np.testing.assert_array_equal(list(original.values()),list(parameters.values()))
            old=reference.log_ratio(geom.centers,np.asarray(SIGMAS)[:,None],0.,**original)
            np.testing.assert_array_equal(old,log_ratio(geom.centers,parameters))
            equivalence.update(max_abs_coefficient_difference=0.,max_abs_profile_dex_difference=0.)
        write_json(out/'coefficients.json',dict(fold=fold,parameters=parameters,config=CONFIG,
                   convergence=optimizer,fit_seconds=fit_seconds,prediction_seconds=predict_seconds,
                   equivalence=equivalence,geometry=geom.describe()))
        write_npz_atomic(out/'predictions.npz',row=rows,halo=source.meta['halo'][outer],
                         projection=source.meta['projection'][outer],outer_fold=np.full(len(rows),fold),
                         channels=np.asarray(SIGMAS),model_id=np.asarray(MODEL),
                         checkpoint_id=np.asarray(digest(out/'coefficients.json')),prediction=prediction)


def verify_benchmark(path, source):
    identity=verify_output(path)['identity']
    p=read_json(path/'provenance.json')
    if (identity['operation']!='archived-benchmark' or not identity['complete_benchmark']
            or p['cohort_sha256']!=source.receipt['identity']['cohort_sha256']
            or p['reference_sha256']!=BENCHMARK['reference_completion_sha256']
            or p['development_density_sha256']!=source.summary['development_density_sha256']):
        raise ValueError('Expected a verified authoritative development benchmark')
    projections=csv_records(path/'per_projection.csv')
    idx=np.flatnonzero(source.meta['fold']>=0)
    by_model={name:sorted((int(r['row']),r['halo'],int(r['projection']),int(r['fold']))
                          for r in projections if r['model']==name) for name in MODELS}
    expected=list(zip(*(source.meta[key][idx].tolist() for key in ('row','halo','projection','fold'))))
    if any(rows!=expected for rows in by_model.values()) or len(projections)!=5*len(idx):
        raise ValueError('Incomplete authoritative development benchmark')
    return identity


def compare_scores(source, benchmark, candidate, out):
    for name in TABLES:
        base, extra = (csv_records(p/f'{name}.csv') for p in (benchmark,candidate))
        rows=base+[row for row in extra if row['model']==MODEL]
        write_csv(out/f'{name}.csv',rows)
    write_csv(out/'comparison.csv',[r for name in INVESTIGATION
                                  for r in csv_records(out/'overall_benchmark.csv') if r['model']==name])
    ids=np.unique(source.meta['halo'][source.meta['fold']>=0])
    values=halo_values(csv_records(out/'per_halo.csv'),INVESTIGATION,ids)
    pairs=[(MODEL,name) for name in MODELS]+[(b,a) for a,b in combinations(MODELS,2)]
    offsets=list(zip(PAIRED_SCOPES,PAIRED_KEYS))
    means={name:values[name].mean(0) for name in values}
    rows=[]
    for row in paired_rows(values,pairs,Bootstrap(len(ids),BENCHMARK['bootstrap']),'analytical_investigation'):
        if row['metric'] in ADJACENT:
            continue
        position=offsets.index((row['sigma'],row['metric']))
        rows.append(dict(**row,reference_score=float(means[row['reference']][position]),
                         candidate_score=float(means[row['model']][position])))
    write_csv(out/'paired_comparisons.csv',rows)


def investigate(source, benchmark, out, reference_script=None):
    verify_benchmark(benchmark,source)
    reference=_reference_module(reference_script)
    if any(path.resolve().is_relative_to(out.resolve()) or out.resolve().is_relative_to(path.resolve())
           for path in (source.path,benchmark)):
        raise ValueError('Use an investigation output disjoint from the benchmark and cache')
    members=out/'members'
    for fold in range(5):
        fit_candidate(source,members/f'fold{fold}',fold,reference)
    roots=[members/f'fold{k}' for k in range(5)]
    receipts=[digest(root/'completion.json') for root in roots]
    common=dict(smoke=source.smoke,benchmark_sha256=digest(benchmark/'completion.json'),
                cache_sha256=digest(source.path/'completion.json'),members=receipts,
                implementation=implementation(__file__,Path(__file__).parents[1]/'models/simple_logratio.py'))
    with publication(out/'metrics',dict(common,operation='candidate-metrics')) as dest:
        if dest is not None:
            start=perf_counter()
            _score(source,(MODEL,),tuple(range(5)),
                   lambda fold,cdm: [(MODEL,verify_member(source,roots[fold],fold)[1])],
                   BENCHMARK,dest,common)
            write_json(dest/'runtime.json',dict(scoring_seconds=perf_counter()-start))
    with publication(out/'comparison',dict(common,operation='six-model-comparison',
                     metrics_sha256=digest(out/'metrics/completion.json'))) as dest:
        if dest is not None:
            start=perf_counter()
            compare_scores(source,benchmark,out/'metrics',dest)
            records=[verify_member(source,root,fold,forecasts=False) for fold,root in enumerate(roots)]
            write_csv(dest/'coefficients.csv',[dict(fold=r['fold'],**r['parameters'],fit_seconds=r['fit_seconds'],
                      prediction_seconds=r['prediction_seconds'],**r['equivalence']) for r in records])
            write_json(dest/'convergence.json',records)
            write_json(dest/'provenance.json',dict(common,reference_sha256=SOURCE_SHA256 if reference else None,
                       comparison_seconds=perf_counter()-start,
                       **read_json(out/'metrics/runtime.json')))
    return {'comparison':str(out/'comparison'),'members':str(members)}
