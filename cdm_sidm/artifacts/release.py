"""Verify the shipped byte-for-byte evidence without a dataset."""
import numpy as np

from .. import PROJECT
from ..data.dataset import FROZEN_SPLIT, read_split
from ..experiments.model_artifacts import check_bundle, check_coefficients
from ..experiments.rf_numerical import POLICY, _metric_pass, _metrics, _within_limits
from ..io import SIGMAS, digest, read_json
from .provenance import verify_output


def verify_release():
    provenance = PROJECT/'results/provenance'
    relocation = read_json(provenance/'relocation.json')
    for name, item in relocation['files'].items():
        path = PROJECT/name
        if path.stat().st_size != item['bytes'] or digest(path) != item['sha256']:
            raise ValueError(f'Shipped file differs from the original SHA-256 at {name}')
    for name in ('development', 'heldout'):
        verify_output(PROJECT/'results'/name)
    neural = PROJECT/'pretrained/neural-members'
    bundle = check_bundle(neural)
    original = read_json(provenance/'original-artifact-index.json')
    for entry in original['artifacts']:
        if entry['model'] not in ('matched-unet', 'padt-radial'):
            continue
        member = bundle['members'][entry['model']][str(entry['fold'])]
        if (member['checkpoint_sha256'] != entry['checkpoint']['sha256']
                or member['statistics_sha256'] != entry['fit_statistics']['sha256']):
            raise ValueError('Neural member differs from the original fit pins')
    check_coefficients(PROJECT/'pretrained/analytical-members')
    split = read_split(FROZEN_SPLIT)
    verify_rf_evidence(provenance/'rf', split)
    return dict(verified_files=len(relocation['files']), frozen_projections=len(split['row']),
                pretrained_neural_members=10, pretrained_analytical_members=5, rf_evidence_folds=5)



def verify_rf_evidence(root, split):
    """Recheck the verified numerical policy using the shipped development metric arrays."""
    cohort = read_json(root/'cohort-parity.json')
    authorization = root/'authorization.json'
    auth_receipt = read_json(root/'authorization-completion.json')
    if (auth_receipt['artifacts']['authorization.json'] != digest(authorization)
            or cohort['authorization_sha256'] != digest(root/'authorization-completion.json')
            or read_json(authorization)['policy'] != POLICY or cohort['policy'] != POLICY
            or not cohort['passed'] or not _metric_pass(cohort['metrics'])):
        raise ValueError('Original RF cohort evidence or authorization differs')
    indices, candidates, references = [], [], []
    for fold in range(5):
        path = root/f'fold{fold}'
        report = read_json(path/'parity.json')
        verify_output(path)
        if (report['fold'] != fold or report['policy'] != POLICY or not report['passed']
                or report['authorization_sha256'] != cohort['authorization_sha256']
                or not _metric_pass(report['metrics'])
                or not _within_limits(report['discrepancies'], POLICY['prediction_limits'])):
            raise ValueError(f'Original RF fold {fold} evidence exceeds the numerical tolerances')
        idx = np.flatnonzero(split['fold'] == fold)
        with np.load(path/'scores.npz', allow_pickle=False) as scores:
            if not np.array_equal(scores['row'], split['row'][idx]) or not np.array_equal(scores['channels'], SIGMAS):
                raise ValueError(f'Original RF fold {fold} projection or channel order differs')
            candidate, reference = scores['candidate'], scores['reference']
        if not _metric_pass(_metrics(candidate, reference, split, idx)):
            raise ValueError(f'RF fold {fold} scores fail the numerical tolerance')
        indices.append(idx)
        candidates.append(candidate)
        references.append(reference)
    order = np.argsort(np.concatenate(indices))
    idx = np.concatenate(indices)[order]
    metrics = _metrics(np.concatenate(candidates)[order], np.concatenate(references)[order], split, idx)
    if not _metric_pass(metrics) or len(idx) != cohort['n_projections']:
        raise ValueError('RF scores fail the complete development cohort check')
