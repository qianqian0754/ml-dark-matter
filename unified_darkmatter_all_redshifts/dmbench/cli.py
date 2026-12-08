"""Command-line entry points; stages never silently select on test data."""
import argparse
from pathlib import Path
import joblib
import numpy as np
from .data import prepare
from .geometry import Geometry
from .io import read_json
from . import pipeline

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    commands=ap.add_subparsers(dest='command',required=True)
    from .stage4_cli import add_commands
    add_commands(commands)
    p=commands.add_parser('prepare'); p.add_argument('--data',type=Path,required=True); p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--redshift',default='0',help='Numeric redshift or all'); p.add_argument('--seed',type=int,default=433)
    for name in ('plan','cv','refit','evaluate','all'):
        p=commands.add_parser(name); p.add_argument('--cache',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
        if name in ('plan','all'): p.add_argument('--config',type=Path,required=True)
        if name=='cv': p.add_argument('--job',type=int)
    for name in ('select','plot','report'):
        p=commands.add_parser(name); p.add_argument('--out',type=Path,required=True)
    p=commands.add_parser('predict'); p.add_argument('--model',type=Path,required=True); p.add_argument('--cdm',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True); p.add_argument('--device',default='cpu',choices=('cpu','cuda'))
    p.add_argument('--redshift',type=float); p.add_argument('--log10-cdm-mass',type=float)
    p.add_argument('--tta',choices=('log','linear'),help='Neural four-rotation averaging space')
    for name in ('stage3-plan','stage3-run','stage3-pending','stage3-aggregate','stage3-tta'):
        p=commands.add_parser(name); p.add_argument('--cache',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
        if name=='stage3-plan':
            p.add_argument('--matrix',type=Path,default=Path(__file__).resolve().parents[1]/'configs/stage3_v1.json')
            p.add_argument('--device',choices=('cpu','cuda'),default='cuda'); p.add_argument('--smoke',action='store_true')
        if name=='stage3-run': p.add_argument('--job',type=int,required=True)
        if name=='stage3-pending':
            p.add_argument('--expect',choices=('formal','smoke')); p.add_argument('--require-cuda',action='store_true')
        if name=='stage3-aggregate':
            p.add_argument('--benchmark',type=Path); p.add_argument('--destination',type=Path)
        if name=='stage3-tta':
            p.add_argument('--model',choices=('e1','e2','e3','e4'),required=True); p.add_argument('--destination',type=Path,required=True)
    p=commands.add_parser('benchmark-plan'); p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--matrix',type=Path,default=Path(__file__).resolve().parents[1]/'configs/benchmark_v1.json')
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--precision',choices=('float32','auto','bf16','fp16'),default='auto')
    p.add_argument('--no-gpu-cache',action='store_true'); p.add_argument('--classical-only',action='store_true')
    p.add_argument('--reuse-screen',type=Path)
    for name in ('benchmark-run','benchmark-pending','benchmark-aggregate'):
        p=commands.add_parser(name); p.add_argument('--cache',type=Path,required=True)
        p.add_argument('--out',type=Path,required=True)
        if name=='benchmark-run': p.add_argument('--job',type=int,required=True)
        if name=='benchmark-pending': p.add_argument('--lane',choices=('cpu','cuda'),required=True)
        if name=='benchmark-aggregate': p.add_argument('--data',type=Path)
    p=commands.add_parser('research-replay'); p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--screen',type=Path,required=True); p.add_argument('--results',type=Path,required=True)
    p.add_argument('--epoch',type=int,default=80); p.add_argument('--model',default='reference')
    p.add_argument('--data',type=Path)
    p=commands.add_parser('research-report'); p.add_argument('--results',type=Path,required=True)
    p.add_argument('--screen',type=Path,help='Include separately labeled screening scores')
    p=commands.add_parser('verify-cache'); p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--historical',action='store_true',help='Verify overlap with the original z=0 test cohort')
    p=commands.add_parser('screen-plan'); p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--matrix',type=Path,default=Path(__file__).resolve().parents[1]/'configs/screening_v1.json')
    p.add_argument('--protocol',choices=('improvement','expansion'),default='improvement')
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--precision',choices=('float32','auto','bf16','fp16'),default='float32')
    p.add_argument('--gpu-cache',action='store_true'); p.add_argument('--smoke',action='store_true')
    p.add_argument('--full-cache-smoke',action='store_true',help='Transform the full training fold but use four batches per epoch')
    p.add_argument('--validation-every',type=int,default=1)
    p.add_argument('--no-profile',action='store_true')
    p=commands.add_parser('screen'); p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True); p.add_argument('--job',type=int,required=True)
    p.add_argument('--until',type=int,help='Absolute epoch budget for continuation')
    p=commands.add_parser('screen-compare'); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--destination',type=Path,required=True); p.add_argument('--epoch',type=int)
    p.add_argument('--include-wider',action='store_true')
    p=commands.add_parser('expansion-test'); p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True); p.add_argument('--destination',type=Path,required=True)
    p.add_argument('--epoch',type=int)
    p=commands.add_parser('export-validation'); p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True); p.add_argument('--fold',type=int,required=True)
    p.add_argument('--checkpoint',type=Path,action='append',default=[])
    p.add_argument('--fit-rf-config',type=Path); p.add_argument('--rf-seed',type=int,default=433)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--tta',choices=('log','linear'),nargs='+',default=[])
    for name in ('diagnose','ensemble'):
        p=commands.add_parser(name); p.add_argument('--out',type=Path,required=True)
        p.add_argument('--cache',type=Path); p.add_argument('--fold',type=int); p.add_argument('--bin-width',type=float,default=2)
        if name=='diagnose':
            p.add_argument('--predictions',type=Path,required=True)
            p.add_argument('--partition',choices=('validation','test'),required=True)
            p.add_argument('--models',nargs='+')
        else:
            p.add_argument('--unet',type=Path,required=True); p.add_argument('--rf',type=Path,required=True)
            p.add_argument('--space',choices=('log','linear'),default='linear')
    args=ap.parse_args()
    if args.command.startswith('stage4-'):
        from .stage4_cli import dispatch
        return dispatch(args)
    if args.command.startswith('stage3-'):
        from . import stage3
        if args.command=='stage3-plan':
            result=stage3.plan(args.cache,args.out,args.matrix,args.device,args.smoke)
            print(f'Planned {len(result["jobs"])} architecture jobs ({result["protocol_id"][:12]})')
        if args.command=='stage3-run': stage3.run_job(args.cache,args.out,args.job)
        if args.command=='stage3-pending': print(','.join(map(str,stage3.pending(args.cache,args.out,args.expect,args.require_cuda))))
        if args.command=='stage3-aggregate':
            from .stage3_report import aggregate
            print(aggregate(args.cache,args.out,args.benchmark,args.destination))
        if args.command=='stage3-tta': stage3.evaluate_tta(args.cache,args.out,args.model,args.destination)
        return
    if args.command.startswith('benchmark-'):
        from . import benchmark
        if args.command=='benchmark-plan':
            result=benchmark.plan(args.cache,args.out,args.matrix,args.device,args.precision,not args.no_gpu_cache,
                                  args.classical_only,args.reuse_screen)
            print(f'Planned {len(result["jobs"])} development jobs ({result["protocol_id"][:12]})')
        if args.command=='benchmark-run': benchmark.run_job(args.cache,args.out,args.job)
        if args.command=='benchmark-pending': print(','.join(map(str,benchmark.pending(args.cache,args.out,args.lane))))
        if args.command=='benchmark-aggregate': print(benchmark.aggregate(args.cache,args.out,args.data))
        return
    if args.command in ('research-report','research-replay'):
        from . import research_report
        if args.command=='research-replay':
            from .forensics import screening_replay
            screening_replay(args.cache,args.screen,args.results,args.model,args.epoch,args.data)
        if args.screen is not None:
            research_report.screening_table(args.screen,args.results)
        print(research_report.build(args.results))
        return
    if args.command in ('verify-cache','screen-plan','screen','screen-compare','expansion-test','export-validation'):
        import json
        from . import screening
        if args.command=='verify-cache': print(json.dumps(screening.verify_cache(args.cache,args.historical),indent=2))
        if args.command=='screen-plan':
            result=screening.screen_plan(args.cache,args.out,args.matrix,args.protocol,args.device,args.precision,
                                         args.gpu_cache,args.smoke,args.validation_every,not args.no_profile,args.full_cache_smoke)
            print(f'Planned {result["protocol"]} in {args.out} ({result["protocol_id"][:12]})')
        if args.command=='screen': screening.run_screen(args.cache,args.out,args.job,args.until)
        if args.command=='screen-compare': screening.compare(args.out,args.destination,args.epoch,args.include_wider)
        if args.command=='expansion-test': screening.evaluate_expansion(args.cache,args.out,args.destination,args.epoch)
        if args.command=='export-validation':
            screening.export_validation(args.cache,args.out,args.fold,args.checkpoint,args.device,args.fit_rf_config,
                                        args.rf_seed,tuple(dict.fromkeys(args.tta)))
        return
    if args.command in ('diagnose','ensemble'):
        from . import diagnostics
        if args.command=='diagnose':
            diagnostics.diagnose(args.predictions,args.out,args.partition,args.bin_width,args.cache,args.fold,args.models)
        else:
            diagnostics.ensemble(args.unet,args.rf,args.out,args.space,args.cache,args.fold,args.bin_width)
        return
    if args.command=='prepare':
        z='all' if args.redshift=='all' else float(args.redshift)
        _,_,summary=prepare(args.data,args.cache,z,args.seed); print(summary); return
    if args.command in ('plan','all'):
        protocol=pipeline.plan(args.cache,read_json(args.config),args.out)
        if args.command=='plan': return
    if args.command in ('cv','all'):
        protocol=read_json(args.out/'protocol.json')
        jobs=[args.job] if args.command=='cv' and args.job is not None else range(len(protocol['jobs']))
        for job in jobs: pipeline.run_cv_job(args.cache,args.out,job)
        if args.command=='cv': return
    if args.command in ('select','all'):
        print(pipeline.select(args.out))
        if args.command=='select': return
    if args.command in ('refit','all'):
        pipeline.refit(args.cache,args.out)
        if args.command=='refit': return
    if args.command in ('evaluate','all'):
        pipeline.test(args.cache,args.out)
        if args.command=='evaluate': return
    if args.command in ('plot','all'):
        from .plots import plot_run
        plot_run(args.out)
        if args.command=='plot': return
    if args.command in ('report','all'):
        from .report import build_report
        build_report(args.out); return
    if args.command=='predict':
        from .neural import load,predict,project_positive
        from .classical import forest_predict
        from .transforms import Transform
        x=np.load(args.cdm,allow_pickle=False).astype(float)
        if x.shape!=(100,100) or not np.isfinite(x).all() or np.any(x<=0):
            ap.error('CDM must be a finite positive 100x100 map in native units')
        if args.model.suffix=='.joblib':
            if args.tta:
                ap.error('Rotation TTA requires a neural checkpoint')
            saved=joblib.load(args.model); geo=Geometry(bin_width=saved['config']['radial_bin_width'])
            raw=forest_predict(saved['model'],x[None],Transform(**saved['transform']),saved['kind'],geo)
            y,changed=project_positive(x[None],raw,saved['config']['positive_ratio_floor'])
        else:
            model,transform,saved=load(args.model,args.device); geo=Geometry(bin_width=saved['config']['radial_bin_width'])
            metadata={k:np.array([v]) for k,v in (('redshift',args.redshift),('mass',args.log10_cdm_mass)) if v is not None}
            y,changed=predict(model,x[None],transform,saved['kind'],geo,saved['config'],args.device,metadata,args.tta)
        args.out.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(args.out,cdm=x,sidm_pred=y[0],delta=y[0]-x,sigmas=[.1,.3,1.],projected=changed[0])

if __name__=='__main__':
    main()
