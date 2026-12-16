"""Evaluate native outer-fold forecasts and reproduce the archived five-model comparison."""
from collections import defaultdict
from itertools import combinations

import numpy as np
import scipy

from .. import PROJECT
from ..artifacts.provenance import csv_records, implementation, publication, verify_output
from ..config import BENCHMARK
from ..evaluation.aggregation import COLUMNS, physical_output, reduce_halos, summaries
from ..evaluation.metrics import ADJACENT, METRICS, Evaluation, validate_density
from ..evaluation.statistics import Bootstrap, halo_values, paired_rows
from ..io import SIGMAS, digest, write_csv, write_json, write_npz_atomic
from ..models import MODELS
from ..training.workflow import fit_model, infer_model, fit_identity

SUMMARY_TABLES = ('overall_benchmark', 'per_redshift', 'per_fold')
REFERENCE_TABLES = ('overall_benchmark', 'per_projection', 'per_halo', 'per_cross_section', 'per_redshift', 'per_fold')
SIMPLE = 'simple_function'
PAST = tuple(name for name in MODELS if name != SIMPLE)
FIELDS = ('cdm', 'truth', *MODELS)


def chosen_examples(x, halos, projections, rows, fold):
    """Rank whole halo triplets by mean projected CDM sum, breaking ties by halo ID."""
    ids, mass = reduce_halos(x.sum((-2, -1), dtype=np.float64), halos, projections)
    ranked = sorted(zip(mass.tolist(), ids.tolist()))
    cases = []
    for label, quantile in (('low', .1), ('median', .5), ('high', .9)):
        rank = int(np.floor(quantile*len(ranked)))
        proxy, halo = ranked[rank]
        pos, = np.flatnonzero((halos == halo) & (projections == 0))
        cases.append(dict(case=f'fold{fold}_{label}', fold=fold, mass_category=label, halo=halo,
                          row=int(rows[pos]), projection=0, rank_zero_based=rank, cdm_mass_proxy=proxy,
                          position=int(pos)))
    return cases


def _ordered(parts, halo_ids, expected):
    order = np.argsort(halo_ids)
    if not np.array_equal(np.asarray(halo_ids)[order], expected):
        raise ValueError('Scored haloes differ from the verified outer partition')
    return {name: np.concatenate(data)[order] for name, data in parts.items()}, order


def _combine(reference, additions):
    return [r for model in MODELS for r in (additions if model == SIMPLE else reference) if r['model'] == model]


def _pin_projections(rows, meta):
    indices = np.flatnonzero(meta['fold'] >= 0)
    expected = {(int(meta['row'][j]), str(meta['halo'][j]), int(meta['projection'][j]),
                 int(meta['fold'][j]), float(meta['redshift'][j])) for j in indices}
    for name in PAST:
        keys = [(int(r['row']), r['halo'], int(r['projection']), int(r['fold']), float(r['redshift']))
                for r in rows if r['model'] == name]
        if len(keys) != len(expected) or set(keys) != expected:
            raise ValueError(f'Reference projection membership changed for {name}')


def _profile_intervals(profiles, radii, bootstrap, unit):
    rows = []
    for name, values in profiles.items():
        if name == 'truth' and unit == 'error_pp':
            continue
        avg, lo, hi = bootstrap.interval(values)
        rows.extend(dict(model=name, sigma=sigma, radius_px=float(radius), n_halos=len(values),
                         **{f'mean_{unit}':float(avg[j, k]), f'ci_low_{unit}':float(lo[j, k]),
                            f'ci_high_{unit}':float(hi[j, k])})
                    for j, sigma in enumerate(SIGMAS) for k, radius in enumerate(radii))
    return rows


def _individual_profiles(examples, fields, geometry, models):
    cdm = geometry.profile(fields['cdm'])
    rows = []
    for name in ('truth', *models):
        profile = geometry.profile(fields[name])
        relative = 100*(profile/cdm[:, None]-1)
        for i, case in enumerate(examples):
            rows.extend(dict(case=case['case'], row=case['row'], model=name, sigma=sigma,
                             radius_px=float(radius), density=float(profile[i, j, k]),
                             response_pp=float(relative[i, j, k]))
                        for j, sigma in enumerate(SIGMAS) for k, radius in enumerate(geometry.centers))
    return rows


def _predictions(source, directory, fold, models):
    idx=np.flatnonzero(source.meta['fold']==fold)
    rows=source.meta['row'][idx]
    for name in models:
        folder=directory/name/f'fold{fold}'
        marker=verify_output(folder)['identity']
        identity=fit_identity(source,name,fold)
        if (marker['operation']!='infer' or marker['model']!=name or marker['fold']!=fold
                or not marker['complete_fold'] or marker['rows']!=rows.tolist() or marker['smoke']!=source.smoke
                or marker['cache_receipt_sha256']!=identity['cache_receipt_sha256']
                or marker['science_sha256']!=identity['science_sha256']):
            raise ValueError(f'Incomplete or mismatched outer prediction receipt at {folder}')
        with np.load(folder/'predictions.npz',allow_pickle=False) as archive:
            expected=dict(row=rows,halo=source.meta['halo'][idx],projection=source.meta['projection'][idx],
                          outer_fold=np.full(len(rows),fold),channels=np.asarray(SIGMAS),model_id=np.asarray(name),
                          checkpoint_id=np.asarray(marker['checkpoint_sha256']))
            if any(not np.array_equal(archive[key],value) for key,value in expected.items()):
                raise ValueError(f'Outer prediction identities changed at {folder}')
            prediction=archive['prediction']
        validate_density(prediction,(len(rows),3,100,100))
        yield name,prediction


def evaluate(source,predictions,out,*,models=tuple(MODELS),folds=tuple(range(5))):
    complete=tuple(models)==tuple(MODELS) and tuple(folds)==tuple(range(5))
    roots=[predictions/name/f'fold{fold}' for name in models for fold in folds]
    if any(out.resolve().is_relative_to(item.resolve()) or item.resolve().is_relative_to(out.resolve())
           for item in (predictions,source.path)):
        raise ValueError('Use a new output directory outside generated predictions and prepared cache')
    identity=dict(operation='generated-benchmark',complete_benchmark=complete and not source.smoke,
                  smoke=source.smoke,models=list(models),folds=list(folds),
                  prediction_receipts=[digest(root/'completion.json') for root in roots],
                  cache_receipt_sha256=digest(source.path/'completion.json'),
                  implementation=implementation(__file__,PROJECT/'evaluation/metrics.py',
                                                PROJECT/'evaluation/aggregation.py',PROJECT/'evaluation/statistics.py'),
                  runtime=dict(numpy=np.__version__,scipy=scipy.__version__))
    with publication(out,identity) as tmp:
        if tmp is not None:
            _score(source,models,folds,
                   lambda fold,cdm:_predictions(source,predictions,fold,models),BENCHMARK,tmp,identity)


def cross_validate(source,out,models,folds,device):
    for fold in folds:
        for name in models:
            target=out/'fits'/name/f'fold{fold}'
            fit_model(source,name,fold,target,device=device,references=out/'references'/f'fold{fold}',
                      matched_dir=out/'fits'/'matched-unet'/f'fold{fold}')
            infer_model(source,name,fold,target,out/'predictions'/name/f'fold{fold}',device='cpu')
    complete=set(models)==set(MODELS) and set(folds)==set(range(5))
    label='all' if complete else f'partial-{"-".join(models)}-folds{"".join(map(str,folds))}'
    evaluate(source,out/'predictions',out/'scores'/label,models=models,folds=folds)


def benchmark_archived(development,out):
    # The original audit handles all receipt, source, checkpoint and archive checks.
    audit=development.audit
    metadata=[]
    source=type('ArchiveDataset', (), {'maps':audit.source.maps,'meta':audit.meta,
                                       'geometry':audit.source.geometry,'smoke':False})()
    def predictions(fold,cdm):
        prediction,entry=development.simple(fold,cdm)
        metadata.append(entry)
        yield SIMPLE,prediction
        for name,p in audit.predictions(fold):
            if name in PAST:
                yield name,p
        if audit.summary['folds'][-1]!=development.audit_reference['folds'][fold]:
            raise ValueError(f'Fold {fold} verification differs from the frozen audit')

    old=development.inputs.reference
    reference={table:[r for r in csv_records(old/f'{table}.csv') if r['model'] in PAST]
               for table in REFERENCE_TABLES}
    _pin_projections(reference['per_projection'],source.meta)
    for table in SUMMARY_TABLES:
        reference[table]=[{k:v for k,v in row.items() if k not in ADJACENT} for row in reference[table]]
    identity=dict(development.identity,operation='archived-benchmark',complete_benchmark=True,smoke=False,
                  implementation=implementation(__file__,PROJECT/'artifacts/historical_replay.py',
                                                PROJECT/'evaluation/metrics.py',PROJECT/'evaluation/aggregation.py'),
                  runtime=dict(numpy=np.__version__,scipy=scipy.__version__))
    with publication(out,identity) as tmp:
        if tmp is not None:
            _score(source,tuple(MODELS),tuple(range(5)),predictions,development.spec,tmp,identity,reference)
            write_json(tmp/'archive_inputs.json',dict(simple_function=metadata,forecast_audit=[
                dict(fold=f['fold'],forecast_receipt_sha256=f['forecast_receipt_sha256'],
                     models={name:f['models'][name] for name in PAST}) for f in audit.summary['folds']]))


def _score(source,models,folds,load,spec,out,identity,reference=None,*,heldout=False):
    meta,geometry=source.meta,source.geometry
    selected=np.flatnonzero(np.isin(meta['fold'],folds))
    expected_halos=np.unique(meta['halo'][selected])
    halo_ids,strata,examples,projection_rows=[],[],[],[]
    supplemental=defaultdict(lambda:defaultdict(list))
    example_arrays={name:[] for name in ('cdm','truth',*models)}
    for fold in folds:
        idx=np.flatnonzero(meta['fold']==fold)
        rows,halos,projections=meta['row'][idx],meta['halo'][idx],meta['projection'][idx]
        members,redshifts=reduce_halos(meta['redshift'][idx],halos,projections)
        halo_ids.extend(members.tolist())
        strata.extend((fold,float(z)) for z in redshifts)
        x,y=source.maps[idx,0],source.maps[idx,1:]
        measure=Evaluation(x,y,geometry,spec['gaussian'])
        cases=chosen_examples(x,halos,projections,rows,fold)
        positions=[case.pop('position') for case in cases]
        if heldout:
            for case in cases:
                case['case']=f"heldout_{case['mass_category']}"
        examples.extend(cases)
        example_arrays['cdm'].extend(x[positions].copy())

        def pool(values):
            return reduce_halos(values,halos,projections)[1]

        def collect(name,field):
            profile=measure.truth_profile if name=='truth' else geometry.profile(field)
            core=measure.truth_core if name=='truth' else measure.central(field)
            supplemental['absolute'][name].append(pool(profile))
            supplemental['relative'][name].append(pool(measure.radial(profile)))
            supplemental['cores'][name].append(pool(core))
            supplemental['radius_error'][name].append(pool(
                100*np.abs(profile-measure.truth_profile)/measure.cdm_profile[:,None]))
            supplemental['central_error'][name].append(pool(np.abs(core-measure.truth_core)))
            example_arrays[name].extend(field[positions].copy())

        collect('truth',y)
        seen=set()
        for name,prediction in load(fold,x):
            if name not in models or name in seen:
                raise ValueError(f'Unexpected or duplicate model {name} for fold {fold}')
            seen.add(name)
            collect(name,prediction)
            if reference is None or name==SIMPLE:
                overall,cross,_,_=measure.compare(prediction)
                values=np.concatenate((overall,cross.reshape(len(idx),-1)),axis=1)
                supplemental['scores'][name].append(pool(values))
                projection_rows.extend(dict(model=name,fold=fold,row=int(row),halo=halos[j],
                                            projection=int(projections[j]),redshift=float(meta['redshift'][idx[j]]),
                                            **dict(zip(COLUMNS,values[j].tolist()))) for j,row in enumerate(rows))
        if seen!=set(models):
            raise ValueError(f'Missing prediction in fold {fold}')
        population = 'Internal held-out' if heldout else f'Development fold {fold}'
        print(f'{population} assembled ({len(rows)} projections)',flush=True)

    aligned={}
    for key,parts in supplemental.items():
        aligned[key],order=_ordered(parts,halo_ids,expected_halos)
    bootstrap=Bootstrap(len(expected_halos),spec['bootstrap'])
    tables=summaries(aligned['scores'],np.asarray(strata)[order],expected_halos,source.smoke)
    tables['per_projection']=projection_rows
    for name in SUMMARY_TABLES:
        for row in tables[name]:
            for metric in ADJACENT:
                del row[metric]
    if reference is not None:
        tables={name:_combine(reference[name],tables[name]) for name in REFERENCE_TABLES}
    elif list(models)!=list(dict.fromkeys(r['model'] for r in tables['overall_benchmark'])):
        raise ValueError('Unexpected model order in the generated benchmark')

    values=halo_values(tables['per_halo'],models,expected_halos)
    pairs=[(b,a) for a,b in combinations(models,2)]
    tables['paired_comparisons']=[r for r in paired_rows(values,pairs,bootstrap,'main_benchmark')
                                  if r['metric'] not in ADJACENT]
    relative,central,contrasts=physical_output(aligned['relative'],aligned['cores'],geometry,bootstrap)
    tables.update(radial_profiles=relative,central_responses=central,central_contrasts=contrasts)
    tables['absolute_profiles']=_profile_intervals(aligned['absolute'],geometry.centers,bootstrap,'density')
    tables['radial_errors']=_profile_intervals(aligned['radius_error'],geometry.centers,bootstrap,'error_pp')
    tables['central_single_channel_errors']=[
        dict(model=name,sigma=sigma,mean_abs_error_pp=float(np.mean(aligned['central_error'][name][:,i])),
             n_halos=len(expected_halos)) for name in models for i,sigma in enumerate(SIGMAS)]
    tables['central_halo_errors']=[
        dict(model=row['model'],halo=row['halo'],fold=row['fold'],redshift=row['redshift'],
             **{key:row[key] for key in (*ADJACENT,METRICS[-1])}) for row in tables['per_halo']]
    tables['representatives']=examples
    arrays={name:np.stack(fields) for name,fields in example_arrays.items()}
    tables['individual_profiles']=_individual_profiles(examples,arrays,geometry,models)
    if heldout:
        del tables['per_fold']
        for name in ('per_projection','per_halo','representatives','central_halo_errors'):
            for row in tables[name]:
                row.pop('fold',None)
    for name,records in tables.items():
        path=out/f'{name}.csv'
        if records:
            write_csv(path,records)
        else:
            path.write_text('model,reference,comparisons,sigma,metric,difference,ci_low,ci_high,n_paired_halos,relative_difference_pct\n')
        if reference and name in reference and [r for r in csv_records(path) if r['model'] in PAST]!=_combine(reference[name],[]):
            raise ValueError(f'Archived rows changed at stored precision in {name}')
    write_npz_atomic(out/'representative_maps.npz',**arrays)
    write_json(out/'provenance.json',dict(identity,metrics=list(METRICS),heldout_scored=heldout,
               n_halos=len(expected_halos),n_projections=len(selected),fold_counts=[] if heldout else [
                   int(np.count_nonzero(meta['fold']==fold)) for fold in folds],
               sample_rule='CDM sum averaged over triplet, ranks floor(n × [0.1,0.5,0.9]), projection 0',
               bootstrap=spec['bootstrap'],gaussian=spec['gaussian']))
