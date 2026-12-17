"""CLI for fitted artifact binding, held-out isolation and publication."""
from pathlib import Path

from .. import PROJECT
from ..data.dataset import Dataset
from . import heldout

OPTIONS = {
    'prepare-heldout-manifest': ('cache out', ''),
    'verify-heldout-manifest': ('manifest split', ''),
    'extract-heldout-cdm': ('manifest split raw out', ''),
    'infer-heldout': ('manifest split cdm out', ''),
    'freeze-heldout': ('manifest split cdm predictions out', ''),
    'authorize-heldout-scoring': ('frozen out', 'author confirmation'),
    'score-heldout': ('manifest split cdm predictions frozen authorization raw out', ''),
    'publish-heldout': ('scores out', ''),
    'publish-development': ('scores ablation eda cv out', ''),
    'publish-development-benchmark': ('scores out', ''),
}


def add_commands(commands):
    for name, (paths, required) in OPTIONS.items():
        command = commands.add_parser(name, help=name.replace('-', ' '))
        for key in paths.split():
            default = PROJECT/'data/frozen_split.npz' if key == 'split' else None
            command.add_argument('--'+key, type=Path, required=default is None, default=default)
        for key in required.split():
            command.add_argument('--'+key, required=True)
        if name == 'prepare-heldout-manifest':
            mode = command.add_mutually_exclusive_group(required=True)
            mode.add_argument('--fits', type=Path, help='Fresh cross-validation fits directory')
            mode.add_argument('--rf', type=Path, help='Recovered RF fold directories for use with shipped members')
            mode.add_argument('--rf-fits', type=Path, help='RF-only cross-validation fits for use with shipped members')
            command.add_argument('--bundle', type=Path, default=PROJECT/'pretrained/neural-members')
            command.add_argument('--coefficients', type=Path, default=PROJECT/'pretrained/analytical-members')
        if name == 'infer-heldout':
            command.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
        if name == 'extract-heldout-cdm':
            command.add_argument('--authorization')
        if name == 'publish-heldout':
            command.add_argument('--synthetic', action='store_true')


def run(args):
    name = args.command
    kw = vars(args).copy()
    del kw['command']
    if 'out' in kw:
        out = kw['out'].resolve()
        for key, path in kw.items():
            if key != 'out' and isinstance(path, Path):
                path = path.resolve()
                if out.is_relative_to(path) or path.is_relative_to(out):
                    raise ValueError(f'Output and --{key} must be disjoint')
    if 'cache' in kw:
        kw['source'] = Dataset(kw.pop('cache'))
    if name.startswith('publish-'):
        from ..analysis import final_publication
        return getattr(final_publication, name.replace('-', '_'))(**kw)
    if 'manifest' in kw:
        key = 'folder' if name == 'verify-heldout-manifest' else 'manifest_path'
        kw[key] = kw.pop('manifest')
    if name == 'infer-heldout':
        kw['cdm_path'] = kw.pop('cdm')
    runners = {
        'prepare-heldout-manifest': heldout.prepare_manifest,
        'verify-heldout-manifest': heldout.verify_manifest,
        'extract-heldout-cdm': heldout.extract,
        'infer-heldout': heldout.infer,
        'freeze-heldout': heldout.freeze,
        'authorize-heldout-scoring': heldout.authorize,
        'score-heldout': heldout.score,
    }
    result = runners[name](**kw)
    if name in ('prepare-heldout-manifest', 'verify-heldout-manifest'):
        return dict(models=result['models'], smoke=result['smoke'], projections=len(result['rows']))
    return result
