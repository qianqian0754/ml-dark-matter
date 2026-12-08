"""Verify the original prediction archives and score the fixed inference controls."""
import csv
from pathlib import Path

import numpy as np

from .benchmark import completion, folder_for
from .data import partitions
from .geometry import Geometry
from .io import digest, read_json, write_csv, write_json
from .neural import load, predict, project_positive, seed_all
from .pipeline import fingerprint
from .stage3_report import load_outputs
from .stage4 import locked, publish_directory
from .stage4_correspondence import (audit_arrays, correspondence, correspondence_tables, eligibility,
                                    merge_peak_data, suppression_table)
from .structure_metrics import StructureEvaluator, high_pass
from .transforms import Transform

BETAS = (0., .25, .50, .75, 1.)
BASELINES = ('Identity', 'Gaussian', 'Reference U-Net', 'E2', 'E4')

ARCHIVED = {
    'random_forest': ('0.07704', '17.34', '6.33', '12.52', '0.281', '0.238', '0.081'),
    'cnn': ('0.07459', '16.18', '7.51', '11.69', '0.288', '0.272', '0.089'),
    'reference': ('0.07399', '16.01', '7.51', '11.81', '0.290', '0.278', '0.092'),
    'conditioning': ('0.07382', '15.99', '7.51', '11.94', '0.292', '0.279', '0.092'),
    'e1': ('0.07350', '15.92', '7.43', '12.02', '0.294', '0.282', '0.094'),
    'e2': ('0.07338', '15.85', '7.52', '12.24', '0.294', '0.282', '0.096'),
    'e3': ('0.07370', '16.16', '6.91', '12.11', '0.295', '0.278', '0.096'),
    'e4': ('0.07400', '16.31', '6.61', '11.88', '0.294', '0.277', '0.098'),
}


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def verify_previous_results(benchmark, stage3):
    metrics = ('log10_mae','pixel_mape_pct','radial_change_mae_pp','core_relative_mae_pp',
               'delta_correlation','delta_l1_skill','correction_variance_ratio')
    common = {key for key in ARCHIVED if not key.startswith('e')}
    a = {(row['model'],row['metric']): float(row['mean']) for row in read_csv(
        benchmark/'stage_01_baselines/summary.csv')
        if row['stratum']=='overall' and row['model'] in common and row['metric'] in metrics}
    b = {(row['model'],row['metric']): float(row['mean']) for row in read_csv(stage3/'summary.csv')
         if row['stratum']=='overall' and row['model'] in ARCHIVED and row['metric'] in metrics}
    if any(a[k]!=b[k] for k in a):
        raise ValueError('Reused baseline scores disagree between the saved stages')
    records = []
    for model, expected in ARCHIVED.items():
        values = tuple(b[model,key] for key in metrics)
        if tuple(f'{v:.{count}f}' for v,count in zip(values,(5,2,2,2,3,3,3))) != expected:
            raise ValueError(f'Saved scores differ from the brief for {model}')
        records.append(dict(model=model, **dict(zip(metrics,values))))
    return records


def source_plan(root, protocol, cohort_hash):
    state = read_json(root/'benchmark_plan.json')
    computed = fingerprint({k:v for k,v in state.items() if k!='protocol_id'})
    if (computed!=protocol or state['protocol_id']!=protocol or state['cohort_hash']!=cohort_hash
            or state['partition']!='out_of_fold_development' or state['seed']!=433
            or state['epochs']!=80 or state.get('smoke')):
        raise ValueError(f'Saved prediction plan is incompatible: {root}')
    return state


class Archives:
    def __init__(self, benchmark, stage3, spec):
        self.benchmark, self.stage3 = Path(benchmark),Path(stage3)
        self.base = source_plan(self.benchmark,spec['benchmark_protocol'],spec['cohort_hash'])
        self.arch = source_plan(self.stage3,spec['stage3_protocol'],spec['cohort_hash'])
        provenance = read_json(self.stage3/'results/provenance.json')
        if provenance['baseline_protocol']!=self.base['protocol_id'] or provenance['heldout_scored']:
            raise ValueError('Architecture results do not reuse the fixed benchmark')
        if read_json(self.benchmark/'results/benchmark_provenance.json')['heldout_scored']:
            raise ValueError('The historical benchmark archive includes held-out scoring')
        self.results = verify_previous_results(self.benchmark/'results',self.stage3/'results')

    def arrays(self, fold, exact_rows):
        predictions = {}
        jobs = {}
        for model, root, state, labels in [
            ('classical',self.benchmark,self.base,('identity','gaussian')),
            ('reference',self.benchmark,self.base,('reference',)),
            ('e2',self.stage3,self.arch,('e2',)),('e4',self.stage3,self.arch,('e4',)),
        ]:
            job = next(j for j in state['jobs'] if j['name']==model and j['fold']==fold)
            done = completion(root,state,job)
            if not done:
                raise FileNotFoundError(f'Missing complete saved predictions for {model}, fold {fold}')
            arrays = load_outputs(root,job,done,exact_rows,labels)
            predictions.update(arrays)
            jobs[model] = (root,job)
        names = dict(zip(('identity','gaussian','reference','e2','e4'),BASELINES))
        return {names[k]:p for k,p in predictions.items()},jobs


def control_name(beta):
    return f'CDM detail β={beta:.2f}'


def detail_controls(x, prediction):
    lp, lx = np.log10(prediction), np.log10(x)
    difference = high_pass(lx)[:, None]-high_pass(lp)
    for beta in BETAS:
        if beta==0:
            yield control_name(beta),prediction
        else:
            p, _ = project_positive(x, np.power(10.,lp+beta*difference), 1e-6)
            yield control_name(beta),p


def roundtrip(x, y, transform):
    encoded = transform.target(x,y,'log_ratio')
    reconstructed = transform.decode(x,encoded,'log_ratio')
    base = transform.decode(x,np.zeros_like(encoded),'log_ratio')
    lx, ly = np.log10(x[:,None]), np.log10(y)
    decoded_log = np.log10(reconstructed)
    np.testing.assert_array_equal(base,np.broadcast_to(x[:,None],y.shape))
    np.testing.assert_allclose(decoded_log,ly,rtol=0,atol=2e-6)
    physical = encoded.astype(np.float64)*transform.std
    np.testing.assert_allclose(decoded_log,lx+physical,rtol=0,atol=3e-14)
    return dict(max_roundtrip_log_error_dex=float(np.abs(decoded_log-ly).max()),
                max_encoded_consistency_log_error_dex=float(np.abs(decoded_log-lx-physical).max()))


def verified_reference(root, job, x, y, saved, geometry, device):
    checkpoint = Path(job['reuse']['checkpoint']) if 'reuse' in job else folder_for(root,job)/'training/checkpoint.pt'
    if 'reuse' in job and digest(checkpoint)!=job['reuse']['checkpoint_hash']:
        raise ValueError('The reused reference checkpoint hash changed')
    model, transform, state = load(checkpoint,device)
    if (state['config']!=job['config'] or state['kind']!='log_ratio' or state['seed']!=433
            or state['radial_weight']!=0):
        raise ValueError('The reference checkpoint is incompatible with the benchmark')
    pred,_ = predict(model,x,transform,'log_ratio',geometry,job['config'],device)
    replay_error = float(np.abs(np.log10(pred)-np.log10(saved)).max())
    np.testing.assert_allclose(np.log10(pred),np.log10(saved),rtol=0,atol=3e-5)
    return dict(replay_device=device,max_replay_error_dex=replay_error,**roundtrip(x,y,transform))


def score_archive(evaluator, prediction, meta, model, fold, out, policy='standard'):
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'per_map.csv',[
        dict(model=model,fold=fold,policy=policy,**row) for row in evaluator.score(prediction,meta)])
    write_csv(out/'spectra.csv',[
        dict(model=model,fold=fold,policy=policy,**row) for row in evaluator.spectra(prediction,meta)])


def preflight(out,state,maps,meta,benchmark,stage3,workers=4):
    out = Path(out)
    with locked(out/'preflight.lock'):
        if (out/'preflight/complete.json').is_file():
            if read_json(out/'preflight/complete.json')['protocol_id']!=state['protocol_id']:
                raise ValueError('Preflight was produced under a different plan')
            return out/'preflight'
        archives = Archives(benchmark,stage3,state['spec'])
        dev = np.flatnonzero(meta['fold']>=0)
        records = audit_arrays(maps[dev],{k:v[dev] for k,v in meta.items()},workers=workers)
        gate = eligibility(records)
        # Match the original FP32 inference backend and convolution settings.
        device = state['config']['device']
        seed_all(433,state['config']['threads'])
        replay = []
        checks = []
        with publish_directory(out/'preflight') as dest:
            for fold in range(5):
                _, va = partitions(meta,fold)
                md = {k:v[va] for k,v in meta.items()}
                x,y = maps[va,0],maps[va,1:]
                geometry = Geometry(maps.shape[-2:])
                baseline,jobs = archives.arrays(fold,md['row'])
                reference = baseline['Reference U-Net']
                if not np.array_equal(baseline['Identity'],np.broadcast_to(x[:,None],y.shape)):
                    raise ValueError('Saved Identity values do not match the exact development CDM arrays')
                limit = min(16,len(x))
                checks.append(dict(fold=fold,**verified_reference(*jobs['reference'],x[:limit],y[:limit],
                                                                  reference[:limit],geometry,device)))
                print(f'Preflight fold {fold}: original arrays and reconstruction verified',flush=True)
                replay.extend(correspondence(x,y,md,reference,null=False))
                evaluator = StructureEvaluator(x,y,geometry,full=True)
                models = dict(baseline, **dict(detail_controls(x,reference)))
                for model, prediction in models.items():
                    score_archive(evaluator,prediction,md,model,fold,dest/'metrics'/f'fold{fold}'/model)
                print(f'Preflight fold {fold}: replay and {len(models)} fixed controls/baselines scored',flush=True)
            records = merge_peak_data(records,replay)
            write_csv(dest/'correspondence_summary.csv',list(correspondence_tables(records)))
            write_csv(dest/'peak_suppression.csv',list(suppression_table(records)))
            write_csv(dest/'reconstruction_checks.csv',checks)
            write_csv(dest/'verified_prior_results.csv',archives.results)
            write_json(dest/'eligibility.json',gate)
            from .stage4_report import example_selection, map_atlas
            reference_rows = []
            for p in (dest/'metrics').glob('fold*/Reference U-Net/per_map.csv'):
                reference_rows.extend(r for r in read_csv(p) if r['threshold']=='0.1' and r['tolerance']=='2')
            cases = example_selection(reference_rows)
            write_csv(dest/'examples.csv',cases)
            first = cases[0]
            _, va = partitions(meta,int(first['fold']))
            j = int(np.flatnonzero(meta['row'][va]==first['row'])[0])
            k = (.1,.3,1.).index(first['sigma'])
            baseline,_ = archives.arrays(int(first['fold']),meta['row'][va])
            map_atlas(dest/'native_verification',maps[va[j],0],maps[va[j],k+1],
                      {m:p[j,k] for m,p in baseline.items() if m!='Identity'},first)
            write_json(dest/'complete.json',dict(protocol_id=state['protocol_id'],heldout_scored=False,
                       reference_regions='array midpoint, native 100 by 100',f4_eligible=gate['eligible']))
    return out/'preflight'
