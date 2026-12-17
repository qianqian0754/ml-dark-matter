"""Reproduce the five-model benchmark using verified fitted members."""
import argparse
import os
from pathlib import Path
from functools import partial
import shlex
from shutil import disk_usage
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from cdm_sidm import PROJECT
from cdm_sidm.artifacts.provenance import PUBLISHED
from cdm_sidm.data.dataset import Dataset, FROZEN_SPLIT, prepare_data
from cdm_sidm.experiments import heldout
from cdm_sidm.experiments.benchmark import evaluate
from cdm_sidm.experiments.model_artifacts import IDENTITY_SHA256, benchmark_members, predict_member
from cdm_sidm.io import digest, fingerprint, read_json
from cdm_sidm.models import MODELS
from cdm_sidm.models.identity import predict_identity
from cdm_sidm.training.workflow import infer_outer, version_identity
from scripts.download_data import DEFAULT_DATA, verify_dataset


def preflight(out, inputs, device, *, smoke, population):
    if any(out.is_relative_to(root) or root.is_relative_to(out) for root in (*PUBLISHED, *inputs)):
        raise ValueError('Choose an output directory disjoint from all inputs and published artifacts')
    if out.is_relative_to(PROJECT) and not any(
            out.is_relative_to(PROJECT / name) for name in ('work', 'outputs')):
        raise ValueError('Use a Git-ignored output under work/ or outputs/, or a directory outside the checkout')
    if out.exists() and not out.is_dir():
        raise ValueError(f'Output path is not a directory: {out}')
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA is unavailable. Use --device cpu for pretrained inference.')
    if not smoke:
        parent = next(path for path in (out, *out.parents) if path.is_dir())
        rows = {'development': 2502, 'heldout': 624, 'both': 3126}[population]
        estimate = (2502 * 4 + rows * len(MODELS) * 3) * 100 * 100 * 8
        free = disk_usage(parent).free
        if free < estimate:
            print(f'Available disk: {free} bytes. Estimated uncompressed cache and forecasts: '
                  f'{estimate} bytes. Existing outputs and compression affect usage.', file=sys.stderr)


def check_original_rf(rf):
    manifest = read_json(PROJECT/'pretrained/rf-members.json')
    for member in manifest['members'].values():
        for key in ('path', 'statistics'):
            file = rf / member[key]
            if not file.is_file():
                raise ValueError(f'Missing {file}. Obtain the original RF pairs from an authorized '
                                 'custodian or use --rf-fits after fitting RF only.')
    expected = read_json(PROJECT/'results/provenance/rf/fold0/parity.json')['runtime']
    actual = version_identity()
    keys = ('sklearn', 'numpy', 'joblib')
    if any(actual[key] != expected[key] for key in keys):
        pins = ', '.join(f'{key}={expected[key]}' for key in keys)
        raise ValueError(f'Original RF serialized members require the verified environment ({pins}). '
                         'See pretrained/README.md.')


def reproduce_development(source, members, out, device):
    from cdm_sidm.analysis.final_publication import publish_development_benchmark

    forecasts = out / 'predictions'
    for model in MODELS:
        for fold in range(5):
            if model == 'identity':
                predictor, receipt_sha, checkpoint_sha = predict_identity, None, IDENTITY_SHA256
            else:
                member = members[model][fold]
                predictor = partial(predict_member, member, geometry=source.geometry, device=device)
                receipt_sha, checkpoint_sha = fingerprint(member), member['sha256']
            infer_outer(source, model, fold, forecasts / model / f'fold{fold}', predictor,
                        receipt_sha=receipt_sha, checkpoint_sha=checkpoint_sha, device=device, limit=None)
    scores = out / 'scores'
    evaluate(source, forecasts, scores)
    publish_development_benchmark(scores, out / 'paper')


def heldout_continuation(out, split, raw, smoke):
    base = shlex.join(['python', str(PROJECT / 'run.py')])
    print('Held-out predictions frozen. An authorized scorer must set SCORER to their own name.')
    print(f"{base} authorize-heldout-scoring --author \"${{SCORER:?Set SCORER}}\" " +
          shlex.join(['--frozen', str(out/'frozen'), '--confirmation', 'score-frozen-internal-holdout',
                      '--out', str(out/'authorization')]))
    print(f'{base} score-heldout ' + shlex.join([
        '--manifest', str(out/'manifest'), '--split', str(split), '--cdm', str(out/'cdm'),
        '--predictions', str(out/'predictions'), '--frozen', str(out/'frozen'),
        '--authorization', str(out/'authorization'), '--raw', str(raw), '--out', str(out/'scores')]))
    print(f'{base} publish-heldout ' + shlex.join([
        '--scores', str(out/'scores'), '--out', str(out/'paper'), *(['--synthetic'] if smoke else [])]))


def reproduce(args):
    raw, split, out = (path.resolve() for path in (args.data, args.split, args.out))
    cache = args.cache.resolve() if args.cache else out/'prepared'
    bundle = PROJECT/'pretrained/neural-members'
    coefficients = PROJECT/'pretrained/analytical-members'
    modes = {'fits': args.fits, 'rf_fits': args.rf_fits, 'rf': args.rf_dir}
    external = [path.resolve() for path in modes.values() if path is not None]
    inputs = (raw, split, *external, *((cache,) if args.cache else ()))
    preflight(out, inputs, args.device, smoke=args.smoke, population=args.population)
    if args.smoke:
        if args.fits is None:
            raise ValueError('Use --fits with synthetic members when passing --smoke')
        if not raw.is_file():
            raise ValueError(f'Synthetic raw dataset missing: {raw}')
    else:
        verify_dataset(raw)
        if args.rf_dir:
            check_original_rf(args.rf_dir)
    for folder in external:
        if not folder.is_dir():
            raise ValueError(f'Fitted artifact directory missing: {folder}. See pretrained/README.md.')
    if args.cache is None:
        prepare_data(raw, split, cache, smoke=args.smoke)
    source = Dataset(cache)
    if source.smoke != args.smoke or source.receipt['identity']['cohort_sha256'] != digest(split):
        raise ValueError('The prepared cache, selected split and synthetic/formal mode must agree')
    binding = dict(**modes, bundle=bundle, coefficients=coefficients)
    if args.population in ('development', 'both'):
        members = benchmark_members(source, **binding)
        development = out/'development'
        reproduce_development(source, members, development, args.device)
        table = development/'paper/development/main/table1_benchmark.csv'
        print(f'Complete {"synthetic" if source.smoke else "formal"} five-fold OOF benchmark: {table}')
        if not source.smoke:
            from scripts.compare_results import compare
            compare(PROJECT/'results/development/development/main/table1_benchmark.csv', table)
    if args.population in ('heldout', 'both'):
        target = out/'heldout'
        manifest, cdm, forecasts, frozen = (target/name for name in ('manifest', 'cdm', 'predictions', 'frozen'))
        heldout.prepare_manifest(source, manifest, **binding)
        heldout.verify_manifest(manifest, split)
        heldout.extract(manifest, split, raw, cdm, authorization='extract-cdm-only')
        heldout.infer(manifest, split, cdm, forecasts, args.device)
        heldout.freeze(manifest, split, cdm, forecasts, frozen)
        heldout_continuation(target, split, raw, args.smoke)


def main():
    os.environ.setdefault('MPLBACKEND', 'Agg')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--split', type=Path, default=FROZEN_SPLIT)
    parser.add_argument('--cache', type=Path, help='Optional previously verified prepared development cache')
    parser.add_argument('--population', choices=('development', 'heldout', 'both'), default='development')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true', help='Use a separately labeled synthetic fixture')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--rf-dir', type=Path, help='Original RF members combined with shipped analytical and neural members')
    mode.add_argument('--rf-fits', type=Path, help='RF-only refits combined with shipped analytical and neural members')
    mode.add_argument('--fits', type=Path, help='Fresh fits for all four fitted models, including synthetic fits')
    try:
        reproduce(parser.parse_args())
    except (OSError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
