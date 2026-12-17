"""Train, evaluate and reproduce the CDM-to-SIDM benchmark."""
import argparse
import json
import os
from pathlib import Path

from cdm_sidm import PROJECT
from cdm_sidm.config import BENCHMARK, CONFIG_PATH, DESIGN

MODELS = tuple(BENCHMARK['models'])


def parser():
    from cdm_sidm.experiments.final_cli import add_commands
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='command', required=True)
    commands.add_parser('inspect', help='Show frozen settings and model parameter counts')
    commands.add_parser('verify-release', help='Verify the shipped evidence, split and model artifacts')
    prep = commands.add_parser('prepare-data', help='Prepare the frozen development-only cache')
    prep.add_argument('--data', type=Path, default=PROJECT/'data/bahamas_matched.pkl')
    prep.add_argument('--split-manifest', type=Path, default=PROJECT/'data/frozen_split.npz')
    prep.add_argument('--out', type=Path, default=PROJECT/'work/prepared')
    prep.add_argument('--smoke', action='store_true', help='Use a separately labeled synthetic fixture')

    for name, help_text in {
        'verify-data': 'Verify a prepared development cache',
        'eda': 'Generate development-only exploratory analysis',
        'fit': 'Fit one benchmark model or an ablation member',
        'infer': 'Predict an outer fold from a fresh fit or shipped member',
        'cross-validate': 'Run the frozen development benchmark',
        'evaluate': 'Score existing complete outer-fold predictions',
        'padt-ablation': 'Train and evaluate PADT component and loss variants',
    }.items():
        command = commands.add_parser(name, help=help_text)
        command.add_argument('--cache', type=Path, default=PROJECT/'work/prepared')
        if name != 'verify-data':
            command.add_argument('--out', type=Path)
        if name in ('fit', 'infer'):
            from cdm_sidm.training.workflow import APPROVED
            command.add_argument('--model', required=True, choices=sorted(APPROVED))
            command.add_argument('--fold', type=int, choices=range(5), required=True)
        if name in ('fit', 'cross-validate', 'padt-ablation', 'infer'):
            command.add_argument('--device', choices=('cpu','cuda'), default='cpu' if name=='infer' else 'cuda')
        if name == 'infer':
            artifacts = command.add_mutually_exclusive_group(required=True)
            artifacts.add_argument('--fit-dir', type=Path)
            artifacts.add_argument('--pretrained', action='store_true')
            command.add_argument('--rf', type=Path, help='Directory containing recovered RF fold directories')
            command.add_argument('--limit', type=int)
        if name in ('cross-validate', 'evaluate'):
            command.add_argument('--model', choices=MODELS, action='append')
        if name in ('cross-validate', 'evaluate', 'padt-ablation'):
            command.add_argument('--fold', type=int, choices=range(5), action='append')
        if name == 'cross-validate':
            command.add_argument('--config', type=Path, default=CONFIG_PATH)
        if name == 'evaluate':
            command.add_argument('--predictions', type=Path, required=True)
        if name == 'padt-ablation':
            command.add_argument('--group', choices=tuple(DESIGN), action='append')
    add_commands(commands)
    return cli


def dispatch(cli, args):
    from cdm_sidm.data.dataset import Dataset, prepare_data, verify_data
    from cdm_sidm.experiments import final_cli
    name = args.command
    if name in final_cli.OPTIONS:
        return final_cli.run(args)
    if name == 'inspect':
        from cdm_sidm.training.workflow import inspect_models
        return inspect_models()
    if name == 'verify-release':
        from cdm_sidm.artifacts.release import verify_release
        return verify_release()
    if name == 'prepare-data':
        from scripts.download_data import verify_dataset
        try:
            data = args.data if args.smoke else verify_dataset(args.data)
        except (OSError, ValueError) as exc:
            cli.exit(1, f'{exc}\n')
        return prepare_data(data, args.split_manifest, args.out, smoke=args.smoke)
    if name == 'verify-data':
        return verify_data(args.cache)

    source = Dataset(args.cache)
    out = args.out or PROJECT/'work'/name
    if name == 'eda':
        from cdm_sidm.analysis.exploratory import explore
        explore(source, out)
    elif name in ('fit', 'infer'):
        from cdm_sidm.training.workflow import fit_model, infer_model
        if args.out is None:
            out = out/args.model/f'fold{args.fold}'
        if name == 'fit':
            return fit_model(source, args.model, args.fold, out, device=args.device)
        if args.pretrained:
            from cdm_sidm.experiments.model_artifacts import infer_pretrained
            if args.model not in MODELS:
                cli.error('The shipped artifacts cover the benchmark models')
            return infer_pretrained(source, args.model, args.fold, out, device=args.device, limit=args.limit,
                                    bundle=PROJECT/'pretrained/neural-members', rf_root=args.rf,
                                    coefficients=PROJECT/'pretrained/analytical-members')
        return infer_model(source, args.model, args.fold, args.fit_dir, out, device=args.device, limit=args.limit)
    else:
        from cdm_sidm.experiments.benchmark import cross_validate, evaluate
        from cdm_sidm.io import read_json
        folds = tuple(sorted(set(args.fold or range(5))))
        if name == 'padt-ablation':
            from cdm_sidm.experiments.padt_ablation import run_ablation
            groups = tuple(group for group in DESIGN if args.group is None or group in args.group)
            out = run_ablation(source, out, groups=groups, folds=folds, device=args.device)
        else:
            models = tuple(model for model in MODELS if args.model is None or model in args.model)
            if name == 'cross-validate':
                if read_json(args.config) != BENCHMARK:
                    cli.error('Use the frozen final benchmark configuration')
                out = cross_validate(source, out, models, folds, args.device)
            else:
                evaluate(source, args.predictions, out, models=models, folds=folds)
    return dict(output=str(out), smoke=source.smoke)


def main(argv=None):
    os.environ.setdefault('MPLBACKEND', 'Agg')
    cli = parser()
    print(json.dumps(dispatch(cli, cli.parse_args(argv)), indent=2))


if __name__ == '__main__':
    main()
