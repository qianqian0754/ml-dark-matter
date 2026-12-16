"""Re-score the five original models against the pinned full-precision publication."""
from collections import defaultdict

import numpy as np

from ..artifacts.provenance import csv_records, implementation, publication, verify_output
from ..evaluation.aggregation import COLUMNS
from ..evaluation.metrics import Evaluation
from ..evaluation.supplementary import Supplementary, summaries
from ..data.dataset import Dataset
from ..models.simple_logratio import MODEL
from .analytical import verify_member
from ..io import digest, write_csv, write_json
from ..models import MODELS


def verify(development,benchmark,out,cache=None,investigation=None):
    report=verify_output(benchmark)['identity']
    if any(report.get(k)!=v for k,v in development.identity.items()):
        raise ValueError('The benchmark does not match the pinned historical inputs')
    expected={}
    for row in csv_records(benchmark/'per_projection.csv'):
        key=(int(row['fold']),row['model'],int(row['row']))
        if key in expected:
            raise ValueError('Duplicated authoritative result row')
        expected[key]=[float(row[m]) for m in COLUMNS]
    if bool(cache)!=bool(investigation):
        raise ValueError('Supply both --development-cache and --investigation or neither')
    source=Dataset(cache) if cache else None
    if source and source.summary['development_density_sha256']!=development.identity['development_density_sha256']:
        raise ValueError('The candidate development cache differs from the archive')
    audit=development.audit
    identity=dict(development.identity,operation='development-score-reverification',smoke=False,
                  published_sha256=digest(benchmark/'completion.json'),implementation=implementation(__file__),
                  atol=1e-13,rtol=2e-13,
                  candidate=digest(investigation/'comparison/completion.json') if investigation else None)
    with publication(out,identity) as dest:
        if dest is not None:
            differences=[]
            secondary=defaultdict(list)
            for fold in range(5):
                idx=audit.groups[fold]['outer']
                x,y=audit.source.maps[idx,0],audit.source.maps[idx,1:]
                rows=audit.meta['row'][idx]
                halos,projections=audit.meta['halo'][idx],audit.meta['projection'][idx]
                extra=Supplementary(x,y,audit.source.geometry)
                if source:
                    root=investigation/'members'/f'fold{fold}'
                    _,candidate=verify_member(source,root,fold)
                    metadata=verify_output(root)['identity']
                    if metadata['outer_rows']!=rows.tolist():
                        raise ValueError('Candidate row order differs from the archive')
                    secondary[MODEL].append(extra.compare(candidate,halos,projections))
                evaluation=Evaluation(x,y,audit.source.geometry,development.spec['gaussian'])
                simple,_=development.simple(fold,x)
                seen=set()
                def predictions():
                    yield 'simple_function',simple
                    yield from audit.predictions(fold)
                for model,forecast in predictions():
                    if model not in MODELS:
                        continue
                    secondary[model].append(extra.compare(forecast,halos,projections))
                    overall,cross,_,_=evaluation.compare(forecast)
                    actual=np.column_stack((overall,cross.reshape(len(rows),-1)))
                    truth=np.array([expected.pop((fold,model,int(row))) for row in rows])
                    np.testing.assert_allclose(actual,truth,atol=identity['atol'],rtol=identity['rtol'],
                                               err_msg=f'Archive {model} fold {fold}')
                    for metric,maximum in zip(COLUMNS,np.abs(actual-truth).max(axis=0)):
                        differences.append(dict(model=model,fold=fold,metric=metric,projections=len(rows),
                                                max_absolute_difference=maximum))
                    seen.add(model)
                if seen!=set(MODELS) or audit.summary['folds'][-1]!=development.audit_reference['folds'][fold]:
                    raise ValueError('Forecast audit differs from the reviewed fold')
            if expected:
                raise ValueError('Unmatched authoritative projection records')
            write_csv(dest/'differences.csv',differences)
            write_csv(dest/'supplementary.csv',list(summaries(secondary)))
            write_json(dest/'comparison.json',dict(**identity,rows=12510,
                        largest_absolute_difference=float(max(x['max_absolute_difference'] for x in differences))))
    return {'verification':str(out)}
