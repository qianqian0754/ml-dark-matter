"""Prepare, fit, evaluate and report on the frozen development cohort."""
import argparse
import json
import os
from pathlib import Path
import sys

# Support both python darkmatter_final/run.py and python -m darkmatter_final.run.
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from darkmatter_final import PROJECT


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    default_results = PROJECT.parent/'unified_darkmatter_all_redshifts/results/dm_final_benchmark_v1'
    cli.add_argument('--archive-root', type=Path, default=default_results/'local_inputs')
    cli.add_argument('--reference', type=Path, default=default_results/'local_formal')
    cli.add_argument('--results', type=Path, default=PROJECT/'results')
    for name in ('cache', 'final-cv', 'cv', 'historical'):
        cli.add_argument(f'--{name}', type=Path)
    commands = cli.add_subparsers(dest='command', required=True)
    for kind, help_text in (
        ('verify-data', 'Check the frozen split and all development density rows'),
        ('prepare-data', 'Publish a safe development cache view'),
        ('inspect', 'Show the exact final registry and model settings'),
        ('fit', 'Fit or register one final method on its fixed development training role'),
        ('infer', 'Verify or replay one fold’s development forecast'),
        ('benchmark', 'Publish the five-model development benchmark'),
        ('padt-ablation', 'Consolidate verified PADT investigations'),
        ('figures', 'Generate the paper and supplementary figures'),
        ('report', 'Publish the unified HTML report and paper tables'),
    ):
        command = commands.add_parser(kind, help=help_text)
        if kind in ('prepare-data', 'fit', 'infer'):
            command.add_argument('--out', required=kind != 'infer', type=Path)
        if kind in ('fit', 'infer'):
            command.add_argument('--model', required=True, choices=('identity', 'simple_function', 'rf', 'matched-unet', 'padt-radial'))
            command.add_argument('--fold', required=True, type=int, choices=range(5))
        if kind == 'infer':
            command.add_argument('--replay', action='store_true', help='Replay neural checkpoints or analytical coefficients')
            command.add_argument('--limit', type=int, help='Use only the first N assessment projections for a smoke check')
            command.add_argument('--fit-dir', type=Path, help='Use a separately completed RF fit receipt')
    return cli


def main(argv=None):
    args = parser().parse_args(argv)
    result = args.results
    os.environ.setdefault('MPLBACKEND', 'Agg')
    if args.command == 'figures':
        from darkmatter_final.figures import render_figures
        render_figures(result)
        print(result/'figures')
        return
    if args.command == 'report':
        from darkmatter_final.report import report
        report(result)
        print(result/'report/index.html')
        return

    from darkmatter_final.artifacts import Development, Inputs
    inputs = Inputs.locate(args)

    if args.command not in ('verify-data','inspect'):
        target = (getattr(args, 'out', None) or args.results).resolve()
        if any(target.is_relative_to(source.resolve()) or source.resolve().is_relative_to(target)
               for source in vars(inputs).values()):
            parser().error('Output must be disjoint from every input archive')
    if args.command in ('verify-data', 'prepare-data'):
        from darkmatter_final.data import prepare
        print(json.dumps(prepare(inputs.cache, getattr(args, 'out', None)), indent=2))
        return
    development = Development(inputs)
    if args.command == 'benchmark':
        from darkmatter_final.evaluation import benchmark
        benchmark(development, result/'benchmark')
        print(result/'benchmark/overall_benchmark.csv')
    elif args.command == 'padt-ablation':
        from darkmatter_final.ablation import ablate
        ablate(development, result/'padt_ablation')
        print(result/'padt_ablation')
    else:
        from darkmatter_final.training import fit, infer, inspect
        action = {'fit':fit, 'infer':infer, 'inspect':inspect}[args.command]
        print(json.dumps(action(development, args), indent=2))


if __name__ == '__main__':
    main()
