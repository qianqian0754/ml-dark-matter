"""Run the isolated Stage 5 workflow with python -m dmbench.stage5."""
import argparse
import json
from pathlib import Path

import numpy as np

from ..npz_storage import write_npz_atomic
from .experiment import fit_expert, load_predictor, prepare, run_refinement, verify_receipt
from .explore import explore
from .model import VARIANTS
from .protocol import check_plan, plan
from .report import report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('plan', 'e1', 'rf', 'prepare', 'refine', 'pending', 'report', 'explore', 'predict'):
        options = commands.add_parser(name)
        if name not in ('pending', 'predict'):
            options.add_argument('--cache', type=Path, required=True)
        if name != 'explore':
            options.add_argument('--out', type=Path, required=True)
        if name in ('plan', 'predict'):
            options.add_argument('--device', choices=('cpu', 'cuda'), default='cuda' if name == 'plan' else 'cpu')
        if name == 'plan':
            options.add_argument('--smoke', action='store_true')
        if name == 'refine':
            options.add_argument('--variant', choices=VARIANTS, required=True)
        if name in ('explore', 'report'):
            options.add_argument('--destination', type=Path, required=True)
        if name == 'explore':
            options.add_argument('--benchmark', type=Path, required=True)
            options.add_argument('--stage3', type=Path, required=True)
        if name == 'predict':
            options.add_argument('--image', type=Path, required=True, help='One native linear CDM .npy image')
            options.add_argument('--prediction', type=Path, required=True)
            options.add_argument('--model', choices=('e1', 'h1', *VARIANTS), default='e1')
            options.add_argument('--policy', choices=('best', 'final'), default='best')
    a = parser.parse_args()
    if a.command == 'plan':
        state = plan(a.cache, a.out, a.device, a.smoke)
        result = dict(protocol_id=state['protocol_id'], roles={k: len(v) for k, v in state['roles'].items()},
                      smoke=state['smoke'])
    elif a.command in ('e1', 'rf'):
        result = fit_expert(a.cache, a.out, a.command)
    elif a.command == 'prepare':
        result = prepare(a.cache, a.out)
    elif a.command == 'refine':
        result = run_refinement(a.cache, a.out, a.variant)
    elif a.command == 'pending':
        state = check_plan(a.out)
        pending = []
        for i, variant in enumerate(VARIANTS):
            folder = a.out / variant / 'forecast'
            if (folder / 'complete.json').is_file():
                verify_receipt(folder, state)
            else:
                pending.append(str(i))
        print(','.join(pending))
        return
    elif a.command == 'report':
        result = report(a.cache, a.out, a.destination)
    elif a.command == 'explore':
        result = explore(a.cache, a.benchmark, a.stage3, a.destination)
    else:
        predictor = load_predictor(a.out, a.model, a.policy, a.device)
        forecast = predictor(np.load(a.image, allow_pickle=False))
        write_npz_atomic(a.prediction, prediction=forecast)
        result = dict(shape=list(forecast.shape), sigma=[.1, .3, 1.], prediction=str(a.prediction))
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
