"""Run frozen Stage 6 development cross-validation phases."""
import argparse
import os
from pathlib import Path

import torch

from ...io import read_json
from ...stage5.experiment import verify_receipt
from .protocol import check_fingerprint, fold_root, fold_state, inventory, manifest, prepare
from .workflow import context, forecasts, make_refs, prior_audit, train_task, training_result

PHASES = ('statistics','reference-fits','transfers','spatial','forecast','report')


def jobs(phase, names):
    if phase=='reference-fits':
        return [(f,n) for f in range(5) for n in names[:2]]
    if phase=='spatial':
        return [(f,n) for f in range(5) for n in names[2:]]
    return [(f,None) for f in range(5)] if phase!='report' else [(None,None)]


def pending(out, phase):
    plan = out/'plan.json'
    if plan.exists():
        state = check_fingerprint(read_json(plan))
        if state['source_hashes']!=inventory():
            raise ValueError('Deployment sources differ from the frozen Final CV experiment')
        names = state['tasks']
    else:
        names = list(manifest()[1])
        state = None
    result = []
    for i,(fold,name) in enumerate(jobs(phase,names)):
        if state is not None:
            if phase=='report':
                dest, bound = out/'report',state
            else:
                root,bound = fold_root(out,fold),fold_state(state,fold)
                dest = {'statistics':root/'reuse','transfers':root/'references','forecast':root/'forecast'}.get(phase)
                if name:
                    dest = root/'training'/name/'result'
            if (dest/'complete.json').is_file():
                if name:
                    training_result(root,bound,name)
                else:
                    verify_receipt(dest,bound)
                continue
        result.append(str(i))
    return ','.join(result)


def execute(phase, task, source, state, groups, out):
    fold,name = jobs(phase,state['tasks'])[task]
    if phase=='report':
        from .report import report
        report(source,out,state,groups)
        print(out/'report/index.html',flush=True)
        return
    params = context(source,state,groups,out,fold)
    if phase=='statistics':
        prior_audit(*params)
    elif phase in ('reference-fits','spatial'):
        train_task(*params,name)
    elif phase=='transfers':
        make_refs(*params)
    elif phase=='forecast':
        forecasts(*params)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',default='all',choices=('preflight','all','pending',*PHASES))
    p.add_argument('--out',type=Path,required=True)
    for field in ('cache','cv','legacy'):
        p.add_argument(f'--{field}',type=Path)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--task',type=int)
    p.add_argument('--pending-phase',choices=PHASES)
    a = p.parse_args()
    if a.phase=='pending':
        if not a.pending_phase:
            p.error('--pending-phase is required')
        print(pending(a.out,a.pending_phase))
        return
    if a.cache is None or a.cv is None:
        p.error('A verified development cache and Stage 5 CV run are required')
    if a.device=='cpu' and not a.smoke:
        p.error('Formal training requires native CUDA BF16')
    if a.phase=='all' and not a.smoke:
        p.error('Use the dependent Slurm phases for formal execution')
    if a.device=='cuda':
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            p.error('Native CUDA BF16 is required')
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.use_deterministic_algorithms(True,warn_only=True)
    source,state,groups = prepare(a.cache,a.cv,a.legacy,a.out,a.device,a.smoke,a.phase in ('preflight','all'))
    torch.set_num_threads(state['config']['threads'])
    if a.phase=='preflight':
        print(state['protocol_id'],flush=True)
        return
    for phase in PHASES if a.phase=='all' else (a.phase,):
        count = len(jobs(phase,state['tasks']))
        tasks = range(count) if a.phase=='all' else (0 if a.task is None else a.task,)
        for i in tasks:
            if i not in range(count):
                p.error(f'Task index must be between 0 and {count-1}')
            execute(phase,i,source,state,groups,a.out)


if __name__=='__main__':
    main()
