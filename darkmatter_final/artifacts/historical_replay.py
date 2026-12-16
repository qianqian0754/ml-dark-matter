"""Optional bridge to the unchanged original frozen archive verifier."""
from dataclasses import dataclass
from pathlib import Path

import sys
from importlib.util import module_from_spec, spec_from_file_location

import numpy as np

from .provenance import RESEARCH
from ..config import BENCHMARK as CONFIG, CONFIG_PATH
from ..data.dataset import verify_payload
from ..evaluation.metrics import validate_density
from ..io import digest, read_json
from ..training.inference import analytical_predict


def _load_reviewed_checkout():
    path=RESEARCH/'dmbench'
    if 'dmbench' in sys.modules:
        if Path(sys.modules['dmbench'].__file__).resolve().parent != path.resolve():
            raise ImportError('The historical operation needs the reviewed sibling checkout')
        return
    spec=spec_from_file_location('dmbench',path/'__init__.py',submodule_search_locations=[str(path)])
    if not (path/'__init__.py').is_file():
        raise ImportError('Archived replay requires the reviewed research checkout and artifact mirror')
    module=module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)


_load_reviewed_checkout()

from dmbench.benchmark import completion, folder_for
from dmbench.final_benchmark.archives import Audit, mirrored_path
from dmbench.final_benchmark.evaluate import CONFIG as METRIC_CONFIG
from dmbench.stage4_preflight import source_plan
from dmbench.stage5.protocol import HISTORY
from dmbench.stage6.final_cv.protocol import fold_root, fold_state, statistics



RUNS = RESEARCH/'results/dm_final_benchmark_v1'


@dataclass(frozen=True)
class Inputs:
    mirror: Path
    final_cv: Path
    cache: Path
    baseline_cv: Path
    historical: Path
    reference: Path

    @classmethod
    def locate(cls, args):
        mirror = args.archive_root.resolve()
        if args.final_cv is None:
            roots = sorted(p.parent for p in mirror.glob('home/*/stage6_final_cv_v1/plan.json'))
            if len(roots) != 1:
                raise ValueError('Supply --final-cv for the original verified development run')
            final_cv = roots[0]
        else:
            final_cv = args.final_cv.resolve()
        plan = read_json(final_cv/'plan.json')
        cv = args.cv or mirrored_path(plan['source_paths']['cv'], mirror)
        cache = args.cache or mirrored_path(plan['source_paths']['cache'], mirror)
        if args.historical is None:
            checks = read_json(cv/'plan.json')['folds']['0']['reuse']['rf']['checks']
            benchmark, = (p for p in checks if Path(p).name == 'benchmark_plan.json')
            historical = mirrored_path(benchmark, mirror).parent
        else:
            historical = args.historical
        return cls(mirror, final_cv, cache.resolve(), cv.resolve(), historical.resolve(),
                   args.reference.resolve())


class Development:
    def __init__(self, inputs):
        self.inputs = inputs
        marker = inputs.reference/'completion.json'
        if digest(marker) != CONFIG['reference_completion_sha256']:
            raise ValueError('The approved completed development benchmark receipt changed')
        done = read_json(marker)
        if (done['heldout_scored'] or done['smoke'] or done['training'] or
                any(digest(inputs.reference/name) != sha for name, sha in done['artifacts'].items())):
            raise ValueError('Reference development outputs failed verification')
        spec = read_json(inputs.reference/'benchmark_spec.json')
        if (spec['protocol_id'] != done['protocol_id'] or spec['mode'] != 'development_oof' or
                spec['cohort_sha256'] != CONFIG['cohort_sha256'] or
                digest(METRIC_CONFIG) != CONFIG['metric_config_sha256'] or
                spec['config_sha256'] != digest(METRIC_CONFIG) or
                any(digest(METRIC_CONFIG.parents[1]/'dmbench/final_benchmark'/name) != sha
                    for name, sha in spec['sources'].items())):
            raise ValueError('The frozen metric configuration or evaluator changed')
        self.spec = spec
        self.audit = Audit(inputs.final_cv, inputs.baseline_cv, inputs.cache, False,
                           inputs.historical, inputs.mirror)
        if (self.audit.summary['final_cv_protocol'] != spec['final_cv_protocol'] or
                self.audit.summary['final_cv_report_receipt_sha256'] != spec['final_cv_report_receipt_sha256'] or
                self.audit.summary['cohort_sha256'] != spec['cohort_sha256']):
            raise ValueError('Prediction source is outside the completed reference benchmark')
        verify_payload(self.audit.source.maps, np.flatnonzero(self.audit.meta['fold'] >= 0))
        self.audit_reference = read_json(inputs.reference/'archive_audit.json')
        self.old = source_plan(inputs.historical, read_json(HISTORY)['benchmark_protocol'],
                               spec['cohort_sha256'])

    @property
    def identity(self):
        return dict(source_revision=CONFIG['source_revision'], config_sha256=digest(CONFIG_PATH),
                    reference_sha256=CONFIG['reference_completion_sha256'],
                    metric_config_sha256=CONFIG['metric_config_sha256'],
                    cohort_sha256=CONFIG['cohort_sha256'], development_density_sha256=CONFIG['development_density_sha256'],
                    final_cv=self.audit.state['protocol_id'])

    def job(self, fold, name):
        job, = (job for job in self.old['jobs'] if job['fold'] == fold and job['name'] == name)
        return job

    def simple(self, fold, cdm):
        audit = self.audit
        indices = audit.groups[fold]['outer']
        rows = audit.meta['row'][indices]
        job = self.job(fold, 'classical')
        marker = completion(self.inputs.historical, self.old, job)
        folder = folder_for(self.inputs.historical, job)
        archive = folder/'predictions.npz'
        pinned = self.audit_reference['optional']['gaussian']['folds'][fold]
        sha = CONFIG['simple_archive_sha256'][fold]
        if (marker is None or marker['validation_rows'] != rows.tolist() or
                sha != pinned['archive_sha256'] or digest(archive) != sha or
                digest(folder/'complete.json') != pinned['completion_sha256']):
            raise ValueError(f'Fold {fold} Simple Function source failed verification')
        spec = marker['details']['simple_function']
        if spec['family'] != 'simple_function' or len(spec['parameters']) != 3:
            raise ValueError('Expected the signed additive radial function and three coefficient sets')
        with np.load(archive, allow_pickle=False) as saved:
            if not np.array_equal(saved['row'], rows):
                raise ValueError('Simple Function archive row order differs')
            prediction = saved['simple_function']
        validate_density(prediction, (len(rows), 3, 100, 100))
        replay = analytical_predict(spec, cdm, audit.source.geometry, job['config']['positive_ratio_floor'])
        if prediction.dtype != np.float64 or not np.allclose(prediction, replay, rtol=2e-13, atol=0.):
            raise ValueError('Simple Function archive differs from the frozen coefficient recipe')
        entry = dict(archive_sha256=sha, completion_sha256=pinned['completion_sha256'], parameters=spec,
                     source_protocol=self.old['protocol_id'], job_id=job['id'])
        return prediction, entry

    def training_state(self, fold, normalization_device="cpu"):
        root = fold_root(self.inputs.final_cv, fold)
        state = fold_state(self.audit.state, fold)
        legacy = state['source_paths']['legacy']
        if legacy:
            state = dict(state, source_paths=dict(state['source_paths'],
                         legacy=str(mirrored_path(legacy, self.inputs.mirror))))
        groups = self.audit.groups[fold]
        # The reader checks the exact archived ratios on the chosen verification
        # device, while the original training state's CUDA policy stays intact.
        checked = statistics(self.audit.source, root, dict(state, device=normalization_device), groups['fit'])
        return root, state, groups, checked


def replay(development,args):
    from .provenance import publication
    from ..io import SIGMAS,write_json,write_npz_atomic
    from ..models import NEURAL
    from ..training.inference import neural_predict
    from dmbench.stage6.final_cv.workflow import checkpoint

    audit=development.audit
    model,fold=args.model,args.fold
    indices=audit.groups[fold]['outer']
    count=len(indices) if args.limit is None else args.limit
    if not 1<=count<=len(indices):
        raise ValueError('Replay limit outside outer fold')
    cdm=audit.source.maps[indices,0]
    if model=='simple_function':
        saved,entry=development.simple(fold,cdm)
        identifier=entry['archive_sha256']
        prediction=analytical_predict(entry['parameters'],cdm[:count],audit.source.geometry,1e-6)
    else:
        stream=audit.predictions(fold)
        try:
            saved=next(p for name,p in stream if name==model)
        finally:
            stream.close()
        entry=audit.summary['folds'][-1]['models'][model]
        if entry!=development.audit_reference['folds'][fold]['models'][model]:
            raise ValueError('Archive replay is outside the reviewed forecast')
        identifier=entry['checkpoint_id']
        if model in NEURAL:
            root,state,_,(stats,_,_)=development.training_state(fold)
            weights,selected=checkpoint(root,state,model,'final')
            if identifier!=selected['sha256']:
                raise ValueError('Checkpoint and archived forecast identities differ')
            prediction=neural_predict(model,state['config'],stats,weights,cdm[:count],'cpu')
        else:
            prediction=saved[:count]
    delta=np.log10(prediction.astype(float))-np.log10(saved[:count].astype(float))
    selected=indices[:count]
    result=dict(model=model,fold=fold,checkpoint=identifier,shape=list(prediction.shape),
                rows=audit.meta['row'][selected].tolist(),max_abs_log_discrepancy=float(np.abs(delta).max()))
    if args.out:
        with publication(args.out,dict(development.identity,operation='archived-replay',**result)) as tmp:
            if tmp is not None:
                write_npz_atomic(tmp/'predictions.npz',row=audit.meta['row'][selected],
                                 channels=np.asarray(SIGMAS),prediction=prediction)
                write_json(tmp/'replay.json',result)
    return result
