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
    args=ap.parse_args()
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
            saved=joblib.load(args.model); geo=Geometry(bin_width=saved['config']['radial_bin_width'])
            raw=forest_predict(saved['model'],x[None],Transform(**saved['transform']),saved['kind'],geo)
            y,changed=project_positive(x[None],raw,saved['config']['positive_ratio_floor'])
        else:
            model,transform,saved=load(args.model,args.device); geo=Geometry(bin_width=saved['config']['radial_bin_width'])
            y,changed=predict(model,x[None],transform,saved['kind'],geo,saved['config'],args.device)
        args.out.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(args.out,cdm=x,sidm_pred=y[0],delta=y[0]-x,sigmas=[.1,.3,1.],projected=changed[0])

if __name__=='__main__':
    main()
