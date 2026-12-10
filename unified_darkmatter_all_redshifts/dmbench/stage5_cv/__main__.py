"""Plan, fit, resume and evaluate the formal Stage 5 experiment."""
import argparse
import json
from pathlib import Path

from ..stage4_environment import verify_gpu
from .archives import rf_forecast
from .protocol import MODELS, build_plan, check_cache, check_plan, fold_context, select
from .report import report
from .workflow import pending, run

PHASES = ('experts','forests','prepare','refine','forecast')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('plan','select','info','preflight','pending','run','report'):
        p = commands.add_parser(name)
        p.add_argument('--out', type=Path, required=True)
        if name not in ('info','pending'):
            p.add_argument('--cache', type=Path, required=True)
        if name in ('plan','select'):
            p.add_argument('--device', choices=('cpu','cuda'), default='cuda')
        if name == 'plan':
            p.add_argument('--smoke', action='store_true')
            for key in ('benchmark','stage3','improvement'):
                p.add_argument(f'--{key}', type=Path)
        if name == 'select':
            p.add_argument('--cv', type=Path, required=True)
            p.add_argument('--models', nargs='+', choices=MODELS, required=True)
        if name in ('pending','run'):
            p.add_argument('--phase', choices=PHASES, required=True)
        if name == 'run':
            p.add_argument('--job', type=int, required=True)
        if name in ('run','report'):
            p.add_argument('--heldout-token')
    a = parser.parse_args()
    if a.command == 'plan':
        archives = {key: getattr(a,key) for key in ('benchmark','stage3','improvement') if getattr(a,key)}
        state = build_plan(a.cache, a.out, a.device, 'smoke' if a.smoke else 'cv', archives)
    elif a.command == 'select':
        selection = select(a.cv, a.models)
        state = build_plan(a.cache, a.out, a.device, 'final', selection=selection)
    elif a.command == 'run':
        result = run(a.cache, a.out, a.phase, a.job, a.heldout_token)
        print(json.dumps({'protocol_id': result['protocol_id'], 'artifacts': result['artifacts']}))
        return
    elif a.command == 'report':
        result = report(a.cache, a.out, a.heldout_token)
        print(json.dumps({k: v for k,v in result.items() if k != 'artifacts'}))
        return
    else:
        state = check_plan(a.out)
        if a.command == 'pending':
            print(','.join(map(str,pending(a.out,state,a.phase))))
            return
        if a.command == 'preflight':
            if state['config']['device'] == 'cuda':
                verify_gpu()
            _, meta = check_cache(a.cache, state)
            for fold in map(int,state['folds']):
                spec, groups = fold_context(state, meta, fold)
                if 'rf' in spec['reuse']:
                    rf_forecast(spec['reuse']['rf'], meta['row'][groups['outer']])
    print(json.dumps(dict(mode=state['mode'], protocol_id=state['protocol_id'], device=state['config']['device'],
                          models=state['models'], folds={f:{'roles':{k:len(v) for k,v in s['roles'].items()},
                          'training':s['training'], 'reuse':list(s['reuse'])} for f,s in state['folds'].items()})))


if __name__ == '__main__':
    main()
