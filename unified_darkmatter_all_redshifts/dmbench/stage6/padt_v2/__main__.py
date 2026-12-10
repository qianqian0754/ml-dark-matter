"""Run the independent Stage 6 v2 screen from verified development data."""
import argparse
import os
from pathlib import Path

import torch

from ...io import read_json
from ...stage5.experiment import verify_receipt
from ..padt.protocol import statistics
from .evaluate import run
from .gradient_diagnostics import shared_normalization
from .protocol import prepare
from .train import reference_records, references, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache','cv','phase-a','out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--phase', choices=('preflight','fit','references','calibration','assessment','all'), default='all')
    parser.add_argument('--task')
    parser.add_argument('--version', choices=('v2','v2.1'), default='v2')
    a = parser.parse_args()
    if bool(a.task) != (a.phase=='fit'):
        parser.error('--task is required for fit only')
    if a.device=='cpu' and not a.smoke:
        parser.error('Use native CUDA BF16 for the formal screen')
    if a.device=='cuda':
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            parser.error('Native CUDA BF16 is required')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        # CUDA 2.3.1 uses atomic gradients in the frozen reflection padding and
        # bilinear upsampling. Keep these operators and surface any warnings.
        torch.use_deterministic_algorithms(True, warn_only=True)
    initialize = a.phase in ('preflight','all')
    source, peers, state, groups = prepare(a.cache,a.cv,a.phase_a,a.out,a.device,a.smoke,a.version,initialize)
    torch.set_num_threads(state['config']['threads'])
    if a.phase in ('preflight','all'):
        stats, stats_hash = statistics(source,a.out,state,groups['fit'])
    else:
        folder = a.out/'statistics'
        marker = verify_receipt(folder,state)
        if marker['fit_rows'] != state['rows']['fit']:
            raise ValueError('Fit statistics were calculated on different rows')
        stats, stats_hash = read_json(folder/'fit.json'), marker['artifacts']['fit.json']
    normalization = shared_normalization(a.out,state,stats,stats_hash,initialize)
    if a.phase == 'preflight':
        print(f"Verified {state['protocol_id']} in {a.out}",flush=True)
        return
    if a.phase=='fit' and a.task not in state['tasks']:
        parser.error(f'Unknown task {a.task}')
    if a.phase=='all':
        for name in state['tasks'][:2]:
            train(source,a.out,state,groups,name,stats,stats_hash)
    if a.phase in ('references','all'):
        reference_records(source,a.out,state,groups,stats,stats_hash)
    if a.phase=='fit':
        refs = references(a.out,state,stats_hash) if a.task in state['config']['objectives'] else None
        train(source,a.out,state,groups,a.task,stats,stats_hash,refs,normalization)
    if a.phase in ('calibration','assessment','all'):
        refs = references(a.out,state,stats_hash)
        if a.phase=='all':
            for name in state['config']['objectives']:
                train(source,a.out,state,groups,name,stats,stats_hash,refs,normalization)
        for role in ('calibration','assessment') if a.phase=='all' else (a.phase,):
            run(source,peers,a.out,state,groups,stats,stats_hash,refs,role,normalization)
            print(a.out/role/'index.html',flush=True)


if __name__ == '__main__':
    main()
