"""Isolated Stage 4 plan, resumable training, and gated promotion."""
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import json
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
import torch

from .data import load_cache, partitions
from .geometry import Geometry
from .io import digest, read_json, write_csv, write_json
from .neural import load, predict, save_checkpoint, train, validation_score
from .npz_storage import accept_storage_revision, write_npz_atomic
from .pipeline import fingerprint
from .screening import code_hashes
from .structure_metrics import PRIMARY, StructureEvaluator, halo_metrics, means

ROOT = Path(__file__).resolve().parents[1]
MATRIX = ROOT/'configs/stage4_v1.json'
MANDATORY = ('B0', 'F1a', 'F1b', 'F1c', 'F2a', 'F2b', 'F2c', 'F3a', 'F3b', 'F5a', 'F5b', 'F5c')
STAGES = ('smoke', 'screen-b0', 'screen', 'resume-b0', 'resume', 'cv-b0', 'cv', 'seed-b0', 'seed')
METRIC_KEYS = ('peak_f1', 'hf_corr', 'hf_mae', 'structure_skill',
               'log10_mae', 'radial_change_mae_pp', 'core_relative_mae_pp')
LIMITS = {'log10_mae': 1.03, 'radial_change_mae_pp': 1.10, 'core_relative_mae_pp': 1.10}


@contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


@contextmanager
def publish_directory(destination):
    """A missing destination is either published whole or left untouched."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix='.stage4-') as temporary:
        work = Path(temporary)/'output'
        work.mkdir()
        yield work
        if destination.exists():
            raise FileExistsError(destination)
        work.replace(destination)


def verify_cohort(cache, expected_hash):
    cache = Path(cache)
    if digest(cache/'cohort.npz') != expected_hash:
        raise ValueError('Stage 4 requires the existing benchmark cache and exact original fold assignments')
    maps, meta, cohort = load_cache(cache)  # memory maps images and verifies metadata only
    actual = [len(np.unique(meta['halo'][meta['fold']==i])) for i in (-1, 0, 1, 2, 3, 4)]
    if (actual != [208, 166, 167, 167, 167, 167] or maps.shape != (3126, 4, 100, 100)
            or set(meta['redshift']) != {0., .125, .25, .375} or cohort['split_seed'] != 433
            or cohort['n_halos'] != 1042 or cohort['development_halos'] != 834):
        raise ValueError('Cache metadata disagrees with the fixed Stage 4 cohort')
    return maps, meta, cohort


def plan(cache, out, matrix=MATRIX, device='cuda'):
    out, matrix = Path(out), Path(matrix)
    spec = read_json(matrix)
    if spec != read_json(MATRIX):
        raise ValueError('The Stage 4 v1 experiment grid is fixed')
    _, _, cohort = verify_cohort(cache, spec['cohort_hash'])
    base_path = matrix.parent/spec['base_config']
    base = read_json(base_path)
    # Fix these values independently of the earlier model-matrix configuration.
    base.update(device=device, precision='bf16' if device=='cuda' else 'float32', gpu_cache=device=='cuda',
                pin_memory=device=='cuda', max_epochs=80, schedule_epochs=80, validation_every=1,
                early_stopping=False, profile=True, augmentation='rot4', stage4_shape=[100, 100])
    state = dict(scope='out_of_fold_development', heldout_scored=False, cohort=cohort,
                 config=base, spec=spec, code_hashes=code_hashes(),
                 config_hashes={path.name: digest(path) for path in (matrix, base_path)})
    state['protocol_id'] = fingerprint(state)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'plan.json').exists():
        if read_json(out/'plan.json') != state:
            raise ValueError('Stage 4 plan differs from the existing run')
    elif any(out.iterdir()):
        raise ValueError('Choose a new, empty Stage 4 run directory')
    else:
        write_json(out/'plan.json', state)
    write_csv(out/'screening_matrix.csv', [dict(variant=name, fold=0, seed=433, epochs=30,
                                              schedule_epochs=80) for name in MANDATORY])
    return state


def context(cache, out):
    state = read_json(Path(out)/'plan.json')
    if state['protocol_id'] != fingerprint({k: v for k, v in state.items() if k!='protocol_id'}):
        raise ValueError('Invalid Stage 4 plan fingerprint')
    current_hashes = code_hashes()
    if state['code_hashes'] != current_hashes:
        state['storage_revision'] = accept_storage_revision(out,state,current_hashes)
    maps, meta, cohort = verify_cohort(cache, state['spec']['cohort_hash'])
    if state['cohort'] != cohort:
        raise ValueError('Stage 4 cohort provenance changed')
    return state, maps, meta


@dataclass(frozen=True)
class Job:
    variant: str
    fold: int
    seed: int
    epochs: int
    smoke: bool = False

    def root(self, run):
        lane = 'smoke_jobs' if self.smoke else 'jobs'
        return Path(run)/lane/f'{self.variant}_fold{self.fold}_seed{self.seed}'

    def output(self, run):
        return self.root(run)/f'epoch_{self.epochs:03d}'

    def complete(self, run):
        destination = self.output(run)
        path = destination/'complete.json'
        if not path.is_file():
            return False
        payload = read_json(path)
        if payload['job'] != vars(self) or payload['protocol_id'] != read_json(Path(run)/'plan.json')['protocol_id']:
            raise ValueError('Stage 4 completion marker belongs to a different job or plan')
        for k in ('log', 'structure'):
            if k in payload['checkpoints'] and not all((destination/f'{k}_{extension}').is_file()
                                                       for extension in ('predictions.npz', 'checkpoint.pt')):
                raise FileNotFoundError(f'Missing completed {k} stage artifacts')
        return True


def scoring(metrics, reference):
    values_defined = all(metrics.get(k) is not None and reference.get(k) is not None for k in METRIC_KEYS)
    if not values_defined or reference['hf_mae'] <= 0:
        return None
    return (.35*(metrics['peak_f1']-reference['peak_f1'])
            +.25*(metrics['hf_corr']-reference['hf_corr'])
            +.20*(1-metrics['hf_mae']/reference['hf_mae'])
            +.20*(metrics['structure_skill']-reference['structure_skill']))


def guards(metrics, reference):
    return all(metrics.get(k) is not None and reference.get(k) is not None
               and metrics[k]<=limit*reference[k] for k, limit in LIMITS.items())


def structure_choice(history, reference):
    candidates = []
    for entry in history:
        metrics = entry.get('structure_metrics', {})
        value = scoring(metrics, reference)
        if value is not None and guards(metrics, reference):
            candidates.append((value, -metrics['log10_mae'], -entry['epoch'], entry))
    return max(candidates, key=lambda item: item[:3])[-1] if candidates else None


def promotes(metrics, reference):
    score = scoring(metrics, reference)
    if score is None or score <= 0 or not guards(metrics, reference):
        return False
    f1_gain = metrics['peak_f1']-reference['peak_f1']
    hf_drop = 1-metrics['hf_mae']/reference['hf_mae']
    return (f1_gain >= .03 or hf_drop >= .05) and metrics['structure_skill']-reference['structure_skill'] >= -.02


def fair_ranking(candidates):
    """Order family leaders first, retaining score order within each tier."""
    ranked = sorted(candidates, key=lambda item: (-item[1], item[0]))
    first, others = [], []
    families = set()
    for candidate in ranked:
        family = candidate[0][:2]
        (others if family in families else first).append(candidate)
        families.add(family)
    return first+others


def final_success(metrics, reference, folds, reference_folds):
    if not guards(metrics, reference) or scoring(metrics, reference) is None:
        return dict(success=False, reason='Missing primary metrics or reconstruction guardrail failure')
    favorable = sum(folds[i].get('peak_f1') is not None and reference_folds[i].get('peak_f1') is not None
                    and folds[i]['peak_f1']>reference_folds[i]['peak_f1'] for i in range(5))
    criteria = dict(peak_f1_gain=metrics['peak_f1']-reference['peak_f1'] >= .03,
                    hf_mae_reduction=1-metrics['hf_mae']/reference['hf_mae'] >= .05,
                    hf_correlation=metrics['hf_corr']>reference['hf_corr'],
                    structure_skill=metrics['structure_skill']>reference['structure_skill'],
                    folds_favorable=favorable>=4)
    return dict(success=all(criteria.values()), criteria=criteria, favorable_folds=favorable)


def job_matrix(out, stage):
    out = Path(out)
    if stage=='smoke':
        return [Job(name,0,433,1,True) for name in MANDATORY]
    if stage=='screen-b0':
        return [Job('B0',0,433,30)]
    if stage=='screen':
        return [Job(name,0,433,30) for name in MANDATORY[1:]]
    if stage=='resume-b0':
        return [Job('B0',0,433,80)]
    if stage=='resume':
        return [Job(name,0,433,80) for name in read_json(out/'promotion.json')['promoted']]
    if stage in ('cv-b0','cv'):
        finalists = read_json(out/'finalists.json')['models']
        names = (['B0'] if stage=='cv-b0' else finalists) if finalists else []
        return [Job(name,fold,433,80) for fold in range(1,5) for name in names]
    winner = read_json(out/'results/decision.json')['seed_candidate']
    names = (['B0'] if stage=='seed-b0' else [winner]) if winner else []
    return [Job(name,fold,434,80) for fold in (1,3) for name in names]


def _require(run, job):
    if not job.complete(run):
        raise ValueError(f'Complete {job.variant} fold {job.fold}, seed {job.seed}, epoch {job.epochs} first')


def stage_ready(out, stage):
    out = Path(out)
    if not (out/'preflight/complete.json').is_file():
        raise ValueError('Run the development-only correspondence and control verification first')
    if read_json(out/'preflight/eligibility.json')['eligible']:
        raise ValueError('Unexpected F4 eligibility on the fixed cohort. Verify the cache and detector.')
    if stage!='smoke':
        for job in job_matrix(out,'smoke'):
            _require(out,job)
    if stage.startswith('resume'):
        read_json(out/'promotion.json')
    if stage in ('cv-b0','cv'):
        read_json(out/'finalists.json')
    if stage in ('seed-b0','seed'):
        read_json(out/'results/decision.json')
    for job in job_matrix(out,stage):
        if job.variant!='B0' and not job.smoke:
            _require(out,Job('B0',job.fold,job.seed,job.epochs))
        if stage in ('resume-b0','resume'):
            _require(out, Job(job.variant,0,433,30))


def pending(cache, out, stage):
    context(cache,out)
    stage_ready(out,stage)
    return [i for i,job in enumerate(job_matrix(out,stage)) if not job.complete(out)]


class ValidationMonitor:
    def __init__(self, val_meta, geometry, directory, every, reference=None, smoke=False, label=''):
        self.meta, self.geometry, self.directory = val_meta, geometry, directory
        self.every, self.reference, self.smoke, self.label = every, reference, smoke, label
        self.evaluator = None

    def measure(self, x, y, forecast):
        if self.evaluator is None:
            self.evaluator = StructureEvaluator(x,y,self.geometry)
        return means(halo_metrics(self.evaluator.score(forecast,self.meta)))

    def __call__(self, entry, history, model, identity, transform, x, y, forecast, best_epoch):
        entry['validation_mape_pct'] = validation_score(forecast,y,self.meta['halo'],'pixel_mape_pct')
        # The full diagnostic suite is replayed offline at epoch 80 and for both selected policies.
        if entry['epoch']%self.every==0 or self.smoke:
            entry['structure_metrics'] = self.measure(x,y,forecast)
            entry['structure_score'] = scoring(entry['structure_metrics'],self.reference) if self.reference else None
            save_checkpoint(self.snapshot(entry['epoch']), dict(**identity, epoch=entry['epoch'],
                                                               weights=model.state_dict(),transform=transform.to_dict()))
        latest = next((r['structure_metrics'] for r in reversed([*history,entry]) if 'structure_metrics' in r), {})
        chosen = structure_choice([*history,entry],self.reference) if self.reference else None
        print(f'{self.label} epoch={entry["epoch"]} loss={entry["training_objective"]:.6f} '
              f'pixel={entry["unweighted_pixel_loss"]:.6f} '
              f'components={json.dumps(entry["structure_loss_components"],sort_keys=True)} '
              f'val_log_mae={entry["validation_score"]:.6f} peak_f1={latest.get("peak_f1")} '
              f'hf_mae={latest.get("hf_mae")} best_log_epoch={best_epoch} '
              f'best_structure_epoch={chosen["epoch"] if chosen else None} '
              f'elapsed_s={time.perf_counter()-self.started:.2f}',flush=True)

    def snapshot(self, epoch):
        return self.directory/f'structure_epoch_{epoch:03d}.pt'


def fit(cache, out, stage, number):
    state, maps, meta = context(cache,out)
    stage_ready(out,stage)
    matrix = job_matrix(out,stage)
    if not 0 <= number < len(matrix):
        raise ValueError(f'Expected job 0 through {len(matrix)-1} for {stage}')
    job = matrix[number]
    if state['config']['device']=='cuda':
        from .stage4_environment import verify_gpu
        verify_gpu()
    with locked(job.root(out)/'job.lock'):
        if not job.complete(out):
            run_job(out,state,maps,meta,job)
    return job.output(out)


def small_partitions(meta, fold):
    tr, va = partitions(meta,fold)
    # Keep complete halo triplets and cap the optimizer at four batches.
    tr = tr[np.isin(meta['halo'][tr],np.unique(meta['halo'][tr])[:12])]
    va = va[np.isin(meta['halo'][va],np.unique(meta['halo'][va])[:4])]
    return tr,va


def run_job(out, state, maps, meta, job, training_indices=None):
    out = Path(out)
    tr, va = (training_indices if training_indices is not None else
              (small_partitions(meta,job.fold) if job.smoke else partitions(meta,job.fold)))
    if (not len(tr) or not len(va) or np.any(tr<0) or np.any(va<0)
            or np.any(meta['fold'][tr]<0) or np.any(meta['fold'][tr]==job.fold)
            or np.any(meta['fold'][va]!=job.fold)):
        raise ValueError('A Stage 4 job must use its prescribed development partition')
    config = dict(state['config'], stage4_variant=job.variant)
    if job.smoke:
        config['max_batches_per_epoch'] = 4
    if job.smoke and config['device']=='cuda' and training_indices is None:
        tr, _ = partitions(meta,job.fold)
    geo = Geometry(maps.shape[-2:],config['radial_bin_width'])
    validation_meta = {k: v[va] for k,v in meta.items()}
    training = job.root(out)/'training'
    anchor = None
    if job.variant!='B0' and not job.smoke:
        anchor = read_json(Job('B0',job.fold,job.seed,job.epochs).output(out)/'complete.json')['checkpoints']['log']['metrics']
    monitor = ValidationMonitor(validation_meta,geo,training,state['spec']['structure_every'],
                                anchor,job.smoke,f'{job.variant} fold={job.fold} seed={job.seed}')
    monitor.started = time.perf_counter()
    model, transform, costs = train(maps,meta,tr,va,geo,config,'unet','log_ratio',job.seed,training,
                                    stop_epoch=job.epochs,resumable=True,validation_hook=monitor)
    if job.smoke and costs['optimizer_steps']<4:
        raise ValueError('Smoke test ran fewer than four optimizer batches')
    del model, transform
    history = read_json(training/'history.json')
    if len(history)!=job.epochs:
        raise ValueError('Incorrect completed epoch budget')
    x, y = maps[va,0], maps[va,1:]
    with publish_directory(job.output(out)) as dest:
        log_info = save_policy(training/'checkpoint.pt','log',x,y,monitor,config,dest)
        if anchor is None:
            anchor = log_info['metrics']
        chosen = structure_choice(history,anchor)
        checkpoints = {'log': log_info}
        if chosen:
            checkpoints['structure'] = save_policy(monitor.snapshot(chosen['epoch']),'structure',x,y,
                                                   monitor,config,dest)
        # Epoch 80 scores are kept separately even when its checkpoint was never selected.
        if job.epochs==80:
            save_policy(monitor.snapshot(80),'epoch80',x,y,monitor,config,dest)
        write_json(dest/'complete.json', dict(protocol_id=state['protocol_id'],job=vars(job),
                   validation_rows=validation_meta['row'].tolist(), train_rows=meta['row'][tr].tolist(),
                   checkpoint_policy='B0 best Log MAE anchor and 5-epoch structure snapshots',
                   checkpoints=checkpoints, config_hash=fingerprint(config), costs=costs))


def save_policy(checkpoint, policy, x, y, monitor, config, out):
    model, transform, saved = load(checkpoint,config['device'])
    predict(model,x[:config['batch_size']],transform,'log_ratio',monitor.geometry,config,config['device'])
    started = time.perf_counter()
    estimate,_ = predict(model,x,transform,'log_ratio',monitor.geometry,config,config['device'])
    elapsed = time.perf_counter()-started
    checkpoint_out = out/f'{policy}_checkpoint.pt'
    shutil.copyfile(checkpoint,checkpoint_out)
    write_npz_atomic(out/f'{policy}_predictions.npz',row=monitor.meta['row'],prediction=estimate)
    return dict(epoch=saved['epoch'], metrics=monitor.measure(x,y,estimate),
                inference_seconds=elapsed,checkpoint_sha256=digest(checkpoint_out))


def promotion(out):
    out = Path(out)
    jobs = [*job_matrix(out,'screen-b0'),*job_matrix(out,'screen')]
    data = []
    for job in jobs:
        _require(out,job)
        data.append(read_json(job.output(out)/'complete.json')['checkpoints'])
    anchor = data[0]['log']['metrics']
    rows, candidates = [], []
    for job, checkpoints in zip(jobs,data):
        chosen = checkpoints.get('structure')
        eligible = bool(job.variant!='B0' and chosen and promotes(chosen['metrics'],anchor))
        if eligible:
            candidates.append((job.variant,scoring(chosen['metrics'],anchor)))
        for policy, info in checkpoints.items():
            rows.append(dict(model=job.variant,fold=0,seed=433,policy=policy,epoch=info['epoch'],
                             score=scoring(info['metrics'],anchor), qualifies=eligible and policy=='structure',
                             **info['metrics']))
    promoted = [m for m,_ in fair_ranking(candidates)[:4]]
    write_csv(out/'screening_summary.csv',rows)
    result = dict(promoted=promoted,qualifying_scores=dict(candidates),screening_fold=0,heldout_scored=False)
    write_json(out/'promotion.json',result)
    return result


def finalists(out):
    out = Path(out)
    jobs = [*job_matrix(out,'resume-b0'),*job_matrix(out,'resume')]
    for job in jobs:
        _require(out,job)
    reference = read_json(jobs[0].output(out)/'complete.json')['checkpoints']['log']['metrics']
    candidates = []
    resumed = []
    for job in jobs[1:]:
        info = read_json(job.output(out)/'complete.json')['checkpoints']
        chosen = info.get('structure')
        score = scoring(chosen['metrics'],reference) if chosen else None
        resumed.append(dict(model=job.variant,score=score,structure_constraints_met=chosen is not None))
        if score is not None:
            candidates.append((job.variant,score))
    models = [name for name,_ in sorted(candidates,key=lambda x: (-x[1],x[0]))[:3]]
    result = dict(models=models,resumed=resumed,heldout_scored=False)
    write_json(out/'finalists.json',result)
    return result
