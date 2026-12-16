"""Bind the active project to immutable, externally located experiment artifacts."""
from contextlib import contextmanager
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dmbench.benchmark import completion, folder_for
from dmbench.final_benchmark.archives import Audit, mirrored_path
from dmbench.final_benchmark.evaluate import CONFIG as METRIC_CONFIG
from dmbench.io import digest, read_json, write_json
from dmbench.pipeline import fingerprint
from dmbench.stage4 import locked, publish_directory
from dmbench.stage4_preflight import source_plan
from dmbench.stage5.protocol import HISTORY
from dmbench.stage5_cv.metrics import validate_density
from dmbench.stage6.final_cv.protocol import fold_root, fold_state, statistics

from . import SOURCE
from .models import CONFIG, CONFIG_PATH, analytical_predict

RUNS = SOURCE/'results/dm_final_benchmark_v1'


def csv_records(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def verify_output(path):
    done = read_json(path/'completion.json')
    files = {str(p.relative_to(path)) for p in path.rglob('*') if p.is_file()}
    if (done['protocol_id'] != fingerprint(done['identity']) or
            files != set(done['artifacts']) | {'completion.json'} or
            any(digest(path/name) != sha for name, sha in done['artifacts'].items())):
        raise ValueError(f'Output inventory or SHA-256 changed at {path}')
    return done


@contextmanager
def publication(path, identity):
    """Verified reuse of a completed result, or atomic publication to a new path."""
    path = path.resolve()
    if path.is_relative_to(SOURCE.resolve()) or SOURCE.resolve().is_relative_to(path):
        raise ValueError('Use an output root separate from the research project')
    path.parent.mkdir(parents=True, exist_ok=True)
    identity = dict(identity, heldout_scored=False, scope='development_oof')
    with locked(path.parent/f'.{path.name}.lock'):
        if path.exists():
            if verify_output(path)['identity'] != identity:
                raise ValueError(f'The completed result at {path} has different inputs. Use a new output path')
            yield None
        else:
            with publish_directory(path) as temporary:
                yield temporary
                artifacts = {str(p.relative_to(temporary)): digest(p)
                             for p in sorted(temporary.rglob('*')) if p.is_file()}
                if not artifacts:
                    raise ValueError('Empty output cannot be published')
                write_json(temporary/'completion.json', dict(identity=identity, artifacts=artifacts,
                                                            protocol_id=fingerprint(identity)))


def implementation(*paths):
    return {p.name: digest(p) for p in map(Path, paths)}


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
        from .data import verify_payload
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
