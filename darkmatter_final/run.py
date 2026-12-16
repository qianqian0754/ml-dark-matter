"""Standalone final development workflow for CDM-to-SIDM prediction."""
import argparse
import json
import os
from pathlib import Path
import sys

if __package__ in (None,''):
    # Make this package importable when directly running its own CLI.
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from darkmatter_final import PROJECT

MAIN = ('identity','simple_function','rf','matched-unet','padt-radial')
DEFAULT_ARCHIVE = PROJECT.parent/'unified_darkmatter_all_redshifts/results/dm_final_benchmark_v1'


def parser():
    cli=argparse.ArgumentParser(description=__doc__)
    commands=cli.add_subparsers(dest='command',required=True)
    commands.add_parser('inspect',help='Show frozen model settings and trainable parameter counts')
    prep=commands.add_parser('prepare-data',help='Prepare the verified development-only raw dataset')
    prep.add_argument('--data',type=Path,required=True)
    prep.add_argument('--split-manifest',type=Path,default=PROJECT/'data/frozen_split.npz')
    prep.add_argument('--out',type=Path,required=True)
    prep.add_argument('--smoke',action='store_true',help='Use a separately labelled fixture manifest and reduced fits')
    for name in ('verify-data','eda','fit','fit-ablation','infer','cross-validate','evaluate'):
        command=commands.add_parser(name)
        command.add_argument('--cache',type=Path,required=True)
        if name!='verify-data':
            command.add_argument('--out',type=Path,required=True)
        if name in ('fit','fit-ablation','infer'):
            command.add_argument('--model',required=True,choices=None if name=='fit-ablation' else MAIN)
            command.add_argument('--fold',type=int,choices=range(5),required=True)
        if name in ('fit','fit-ablation','cross-validate','infer'):
            command.add_argument('--device',choices=('cpu','cuda'),default='cpu' if name=='infer' else 'cuda')
        if name=='infer':
            command.add_argument('--fit-dir',type=Path,required=True)
            command.add_argument('--limit',type=int)
        if name in ('cross-validate','evaluate'):
            command.add_argument('--model',choices=MAIN,action='append')
            command.add_argument('--fold',type=int,choices=range(5),action='append')
        if name=='cross-validate':
            command.add_argument('--config',type=Path,default=PROJECT/'configs/benchmark.json')
        if name=='evaluate':
            command.add_argument('--predictions',type=Path,required=True)
    for name in ('benchmark','padt-ablation','replay','export-heldout-members','verify-development-scores'):
        command=commands.add_parser(name)
        command.add_argument('--source',choices=('archived',),default='archived')
        command.add_argument('--archive-root',type=Path,default=DEFAULT_ARCHIVE/'local_inputs')
        command.add_argument('--reference',type=Path,default=DEFAULT_ARCHIVE/'local_formal')
        command.add_argument('--out',type=Path,required=name!='replay')
        for key in ('cache','final-cv','cv','historical'):
            command.add_argument(f'--{key}',type=Path)
        if name=='verify-development-scores':
            command.add_argument('--benchmark',type=Path,required=True)
            command.add_argument('--development-cache',type=Path)
            command.add_argument('--investigation',type=Path)
        if name=='export-heldout-members':
            command.add_argument('--development-cache',type=Path,required=True)
        if name=='replay':
            command.add_argument('--model',choices=MAIN,required=True)
            command.add_argument('--fold',type=int,choices=range(5),required=True)
            command.add_argument('--limit',type=int)
    candidate=commands.add_parser('analytical-investigation',help='Fit and compare the mass-independent candidate')
    for key in ('cache','benchmark','out'):
        candidate.add_argument(f'--{key}',type=Path,required=True)
    candidate.add_argument('--reference-script',type=Path)
    for name in ('figures','report'):
        command=commands.add_parser(name)
        command.add_argument('--results',type=Path,default=PROJECT/'results')
    paper=commands.add_parser('package-paper',help='Export the verified lightweight submission artifacts')
    paper.add_argument('--results',type=Path,required=True)
    paper.add_argument('--out',type=Path,required=True)
    from darkmatter_final.experiments.final_cli import add_commands
    add_commands(commands)
    return cli


def main(argv=None):
    cli=parser()
    args=cli.parse_args(argv)
    name=args.command
    os.environ.setdefault('MPLBACKEND','Agg')
    from darkmatter_final.experiments import final_cli
    if name in final_cli.OPTIONS:
        result=final_cli.run(args)
    elif name=='inspect':
        from darkmatter_final.training.workflow import inspect_models
        result=inspect_models()
    elif name in ('benchmark','padt-ablation','replay','export-heldout-members','verify-development-scores'):
        from darkmatter_final.artifacts.historical_replay import Development, Inputs, replay
        inputs=Inputs.locate(args)
        if args.out and any(args.out.resolve().is_relative_to(p.resolve()) or
                            p.resolve().is_relative_to(args.out.resolve()) for p in vars(inputs).values()):
            cli.error('Output must be disjoint from every original archive')
        development=Development(inputs)
        if name=='benchmark':
            from darkmatter_final.experiments.benchmark import benchmark_archived
            benchmark_archived(development,args.out)
            result=dict(benchmark=str(args.out/'overall_benchmark.csv'))
        elif name=='padt-ablation':
            from darkmatter_final.experiments.padt_ablation import ablate
            ablate(development,args.out)
            result=dict(ablation=str(args.out/'comparison_tables.csv'))
        elif name=='verify-development-scores':
            from darkmatter_final.experiments.archive_verification import verify
            result=verify(development,args.benchmark,args.out,args.development_cache,args.investigation)
        elif name=='export-heldout-members':
            from darkmatter_final.data.dataset import Dataset
            from darkmatter_final.experiments.model_artifacts import export_bundle
            export_bundle(Dataset(args.development_cache),development,args.out)
            result=dict(bundle=str(args.out))
        else:
            result=replay(development,args)
    elif name=='analytical-investigation':
        from darkmatter_final.data.dataset import Dataset
        from darkmatter_final.experiments.analytical import investigate
        result=investigate(Dataset(args.cache),args.benchmark,args.out,args.reference_script)
    elif name=='package-paper':
        from darkmatter_final.analysis.paper import export
        if args.out.resolve().is_relative_to(args.results.resolve()) or args.results.resolve().is_relative_to(args.out.resolve()):
            cli.error('Paper package and source publication must be disjoint')
        export(args.results,args.out)
        result=dict(paper=str(args.out))
    elif name=='figures':
        from darkmatter_final.analysis.visualization import render_figures
        render_figures(args.results)
        result=dict(figures=str(args.results/'figures'))
    elif name=='report':
        from darkmatter_final.analysis.report import report
        report(args.results)
        result=dict(report=str(args.results/'report/index.html'))
    else:
        from darkmatter_final.data.dataset import Dataset, prepare_data, verify_data
        if name=='prepare-data':
            result=prepare_data(args.data,args.split_manifest,args.out,smoke=args.smoke)
        elif name=='verify-data':
            result=verify_data(args.cache)
        else:
            source=Dataset(args.cache)
            if name=='eda':
                from darkmatter_final.analysis.exploratory import explore
                explore(source,args.out)
                result=dict(eda=str(args.out))
            elif name in ('fit','fit-ablation','infer'):
                from darkmatter_final.training.workflow import APPROVED, fit_model, infer_model
                if name=='fit-ablation' and args.model not in APPROVED:
                    cli.error('Unknown investigation model. See inspect for the frozen configuration')
                if name=='infer':
                    result=infer_model(source,args.model,args.fold,args.fit_dir,args.out,
                                       device=args.device,limit=args.limit)
                else:
                    result=fit_model(source,args.model,args.fold,args.out,device=args.device)
            else:
                from darkmatter_final.config import BENCHMARK
                from darkmatter_final.experiments.benchmark import cross_validate, evaluate
                from darkmatter_final.io import read_json
                models=tuple(model for model in MAIN if args.model is None or model in args.model)
                folds=tuple(sorted(set(args.fold or range(5))))
                if name=='cross-validate':
                    if read_json(args.config)!=BENCHMARK:
                        cli.error('Use the frozen final benchmark configuration')
                    cross_validate(source,args.out,models,folds,args.device)
                else:
                    evaluate(source,args.predictions,args.out,models=models,folds=folds)
                result=dict(output=str(args.out),models=list(models),folds=list(folds),smoke=source.smoke)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
