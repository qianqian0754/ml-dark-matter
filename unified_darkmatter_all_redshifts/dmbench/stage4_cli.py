"""CLI dispatch for the development-only Stage 4 workflow."""
from pathlib import Path
import torch

from . import stage4


def add_commands(commands):
    actions = ('plan','pending','run','preflight','promote','finalists','aggregate','seed-report')
    for action in actions:
        command = commands.add_parser(f'stage4-{action}')
        command.add_argument('--out',type=Path,required=True)
        command.add_argument('--cache',type=Path,required=True)
        if action=='plan':
            command.add_argument('--device',choices=('cpu','cuda'),default='cuda')
            command.add_argument('--matrix',type=Path,default=stage4.MATRIX)
        if action in ('pending','run'):
            command.add_argument('--stage',choices=stage4.STAGES,required=True)
        if action=='run':
            command.add_argument('--job',type=int,required=True)
        if action in ('preflight','aggregate'):
            command.add_argument('--benchmark',type=Path,required=True)
            command.add_argument('--stage3',type=Path,required=True)
        if action=='preflight':
            command.add_argument('--workers',type=int,choices=range(1,5),default=4)


def dispatch(args):
    action = args.command.removeprefix('stage4-')
    if action=='plan':
        result = stage4.plan(args.cache,args.out,args.matrix,args.device)
        print(result['protocol_id'])
        return
    if action=='pending':
        print(','.join(map(str,stage4.pending(args.cache,args.out,args.stage))))
        return
    if action=='run':
        print(stage4.fit(args.cache,args.out,args.stage,args.job))
        return
    state,maps,meta = stage4.context(args.cache,args.out)
    torch.set_num_threads(state['config']['threads'])
    if action=='preflight':
        from .stage4_preflight import preflight
        print(preflight(args.out,state,maps,meta,args.benchmark,args.stage3,args.workers))
    elif action=='promote':
        with stage4.locked(Path(args.out)/'promotion.lock'):
            print(stage4.promotion(args.out))
    elif action=='finalists':
        with stage4.locked(Path(args.out)/'finalists.lock'):
            print(stage4.finalists(args.out))
    elif action=='aggregate':
        from .stage4_report import aggregate
        print(aggregate(args.out,state,maps,meta,args.benchmark,args.stage3))
    elif action=='seed-report':
        from .stage4_report import seed_robustness
        print(seed_robustness(args.out,state,maps,meta))
