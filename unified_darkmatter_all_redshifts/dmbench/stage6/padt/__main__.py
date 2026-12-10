"""Reuse verified Stage 5 forecasts, fit PADT-Net and evaluate a single development fold."""
import argparse
from pathlib import Path

import torch

from ...stage5.experiment import verify_receipt
from .evaluate import phase_a, screen
from .protocol import prepare_plan, source_data, statistics
from .train import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache','cv','out'):
        parser.add_argument(f'--{name}',required=True,type=Path)
    parser.add_argument('--detail-run',type=Path)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--phase',choices=('phase-a','fit','screen','all'),default='all')
    parser.add_argument('--variant')
    a = parser.parse_args()
    if any(a.out.resolve().is_relative_to(p.resolve()) for p in (a.cache,a.cv)):
        parser.error('Choose a new experiment root outside both source paths')
    if (a.phase == 'fit') != bool(a.variant):
        parser.error('The fit phase takes one --variant')
    source, peers = source_data(a.cache,a.cv,a.smoke)
    state, groups, local = prepare_plan(source,a.out,a.device)
    torch.set_num_threads(state['config']['threads'])
    stats, stats_hash = statistics(source,a.out,state,groups['fit'])
    if a.phase in ('phase-a','all'):
        phase_a(source,peers,a.out,state,local,stats,a.detail_run)
        print(a.out/'phase_a',flush=True)
    if a.phase=='fit':
        verify_receipt(a.out/'phase_a',state)
        train(source,a.out,state,groups,a.variant,stats,stats_hash)
    if a.phase=='all':
        for variant in state['tasks']:
            train(source,a.out,state,groups,variant,stats,stats_hash)
    if a.phase in ('screen','all'):
        result = screen(source,peers,a.out,state,local,stats,stats_hash)
        print(a.out/'screen/assessment/index.html')
        print(f"Spatial calibration choice {result['selected']}")


if __name__=='__main__':
    main()
