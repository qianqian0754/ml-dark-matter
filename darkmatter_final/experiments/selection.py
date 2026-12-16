"""Author-controlled development selection with immutable, versioned outputs."""
from itertools import combinations

import numpy as np

from ..artifacts.provenance import csv_records, locked, publication, verify_output
from ..config import BENCHMARK
from ..evaluation.metrics import ADJACENT
from ..evaluation.statistics import Bootstrap, halo_values, paired_rows
from ..io import digest, read_json, write_csv, write_json, write_npz_atomic
from ..models import MODELS
from ..models.simple_logratio import CONFIG, MODEL
from .analytical import TABLES, verify_benchmark, verify_member

ADDITIVE='simple_function'
ANALYTICAL=(ADDITIVE,MODEL)
LABELS=dict(MODELS,**{MODEL:'Simple Function (log-ratio)'})
ADDITIVE_METHOD=dict(formula='Y = X + c*ln(a*(r+b))/(r+b)',parameters=9,
                     fit='Three independent least-squares fits to halo-mean linear annular SIDM minus CDM',
                     boundary='Formula evaluated at native pixel radii including corners; lower bound 1e-6 X')


def registry(analytical):
    if analytical not in ANALYTICAL:
        raise ValueError('Select an approved analytical implementation')
    return [analytical if name==ADDITIVE else name for name in MODELS]


def active(workspace):
    pointer=read_json(workspace/'current.json')
    selected=workspace/'selections'/pointer['directory']
    done=verify_output(selected)
    if digest(selected/'completion.json')!=pointer['sha256'] or done['identity']['operation']!='author-selection':
        raise ValueError('Active author selection receipt changed')
    return selected,read_json(selected/'selection.json')


def select(source, benchmark, investigation, bundle, workspace, model, author, *, synthetic=False):
    if not author.strip() or bool(synthetic)!=source.smoke:
        raise ValueError('Author and matching synthetic/formal context required')
    if not source.smoke:
        verify_benchmark(benchmark,source)
    else:
        verify_output(benchmark)
    from .model_artifacts import check_bundle
    archived=check_bundle(bundle,source)
    methods=registry(model)
    if model==MODEL:
        finished=verify_output(investigation/'comparison')['identity']
        if (finished['operation']!='six-model-comparison' or finished['smoke']!=source.smoke
                or finished['cache_sha256']!=digest(source.path/'completion.json')
                or finished['benchmark_sha256']!=digest(benchmark/'completion.json')):
            raise ValueError('Analytical investigation differs from selection inputs')
        member_paths=[investigation/'members'/f'fold{k}' for k in range(5)]
        if [digest(p/'completion.json') for p in member_paths]!=finished['members']:
            raise ValueError('Investigation and candidate members differ')
        for fold,path in enumerate(member_paths):
            verify_member(source,path,fold)
        candidate_scores=investigation/'metrics'
        verify_output(candidate_scores)
        if digest(candidate_scores/'completion.json')!=finished['metrics_sha256']:
            raise ValueError('Candidate scoring artifact differs')
        coefficients=[digest(path/'coefficients.json') for path in member_paths]
    else:
        member_paths=[bundle/ADDITIVE/f'fold{k}' for k in range(5)]
        coefficients=[archived['members'][ADDITIVE][str(k)]['checkpoint_sha256'] for k in range(5)]
    identity=dict(operation='author-selection',author=author,model=model,models=methods,smoke=source.smoke,
                  cohort_sha256=source.receipt['identity']['cohort_sha256'],
                  cache_sha256=digest(source.path/'completion.json'),coefficients=coefficients,
                  benchmark_sha256=digest(benchmark/'completion.json'),
                  bundle_sha256=digest(bundle/'completion.json'),
                  investigation_sha256=digest(investigation/'comparison/completion.json') if model==MODEL else None)
    from ..io import fingerprint
    name=f'{model}-{fingerprint(identity)[:16]}'
    selected=workspace/'selections'/name
    with locked(workspace/'.selection.lock'):
        if (workspace/'frozen.json').exists():
            raise ValueError('Selection is locked after prediction freezing')
        with publication(selected,identity) as out:
            if out is not None:
                record=dict(**identity,member_paths=[str(p.resolve()) for p in member_paths],
                            method=ADDITIVE_METHOD if model==ADDITIVE else dict(CONFIG,parameters=5))
                write_json(out/'selection.json',record)
                for table in TABLES:
                    records=csv_records(benchmark/f'{table}.csv')
                    if model==MODEL:
                        records=[r for r in records if r['model']!=ADDITIVE]
                        records += [r for r in csv_records(candidate_scores/f'{table}.csv') if r['model']==MODEL]
                    ordered=[r for key in (*methods,'truth') for r in records if r['model']==key]
                    write_csv(out/f'{table}.csv',ordered)
                ids=np.unique(source.meta['halo'][source.meta['fold']>=0])
                values=halo_values(csv_records(out/'per_halo.csv'),methods,ids)
                pairs=[(b,a) for a,b in combinations(methods,2)]
                paired=[r for r in paired_rows(values,pairs,Bootstrap(len(ids),BENCHMARK['bootstrap']),
                                              'approved_development') if r['metric'] not in ADJACENT]
                write_csv(out/'paired_comparisons.csv',paired)
                reps=csv_records(benchmark/'representatives.csv')
                with np.load(benchmark/'representative_maps.npz',allow_pickle=False) as maps:
                    arrays={k:maps[k] for k in ('cdm','truth',*methods) if k in maps}
                if model==MODEL:
                    if reps!=csv_records(candidate_scores/'representatives.csv'):
                        raise ValueError('Candidate and archive representative rows differ')
                    with np.load(candidate_scores/'representative_maps.npz',allow_pickle=False) as maps:
                        if not np.array_equal(arrays['cdm'],maps['cdm']):
                            raise ValueError('Candidate representative CDM differs')
                        arrays[MODEL]=maps[MODEL]
                write_csv(out/'representatives.csv',reps)
                write_npz_atomic(out/'representative_maps.npz',**arrays)
        write_json(workspace/'current.json',dict(directory=name,sha256=digest(selected/'completion.json')))
    return {'selection':str(selected),'models':methods}
