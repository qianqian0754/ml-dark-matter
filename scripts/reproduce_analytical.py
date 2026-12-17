"""Re-run the historical additive and final log-ratio comparison on development."""
import argparse
import math
import os
from itertools import combinations
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.optimize import minimize_scalar

from cdm_sidm import PROJECT
from cdm_sidm.artifacts.provenance import csv_records, implementation, publication, verify_output
from cdm_sidm.config import BENCHMARK
from cdm_sidm.data.dataset import Dataset
from cdm_sidm.evaluation.metrics import ADJACENT
from cdm_sidm.evaluation.statistics import Bootstrap, PAIRED_KEYS, PAIRED_SCOPES, halo_values, paired_rows
from cdm_sidm.experiments.benchmark import _score
from cdm_sidm.experiments.model_artifacts import check_bundle, check_coefficients
from cdm_sidm.io import SIGMAS, digest, read_json, write_csv, write_json
from cdm_sidm.models.simple_logratio import MODEL, fit_coefficients, predict
from cdm_sidm.training.inference import project_positive
from cdm_sidm.training.workflow import version_identity

HISTORICAL = 'simple_function'
METHODS = ('identity', HISTORICAL, MODEL, 'rf', 'matched-unet', 'padt-radial')
ARCHIVE = PROJECT / 'results/development/analytical_investigation'
BUNDLE = PROJECT / 'pretrained/neural-members'
COEFFICIENTS = PROJECT / 'pretrained/analytical-members'


# Frozen implementation from darkmatter_final/models/simple_function.py at cbc70adeb185239715647c49b765b3a3a86b58f1.
def fit_simple(maps,meta,indices,geometry):
    """Fit mean signed additive profiles, equal halo and annulus weights.

    f(r)=c*ln[a*(r+b)]/(r+b). Constrain a>0,b>0 to avoid poles or a
    non-real logarithm on the full image. Variable projection fits c and
    h=c*ln(a) linearly for each b, avoiding overflow in a during fitting.
    """
    profiles=geometry.profile(np.asarray(maps[indices,1:])-np.asarray(maps[indices,0,None]))
    halos=meta['halo'][indices]
    target=np.mean([profiles[halos==h].mean(0) for h in np.unique(halos)],axis=0)
    scale=float(np.asarray(maps[indices,0]).mean())
    radius=geometry.radius
    bounds=(math.log(.05),math.log(500.))
    parameters=[]
    for cidx in range(3):
        y=target[cidx]/scale
        def solve(logb,full=False):
            b=math.exp(logb); u=radius+b
            basis=geometry.profile(np.stack((np.log(u)/u,1/u))).T
            coefs=np.linalg.lstsq(basis,y,rcond=None)[0]
            residual=basis@coefs-y
            return (b,coefs,float(np.square(residual).mean())) if full else float(np.square(residual).mean())
        grid=np.linspace(*bounds,65); costs=np.array([solve(z) for z in grid]); j=int(costs.argmin())
        left,right=grid[max(j-1,0)],grid[min(j+1,len(grid)-1)]
        opt=minimize_scalar(solve,bounds=(left,right),method='bounded',options={'xatol':1e-9})
        b,(c,h),mse=solve(float(opt.x),True)
        c*=scale; h*=scale
        loga=float(h/c) if abs(c)>1e-30 else None
        if loga is None:
            raise ValueError('Degenerate simple-function fit: c=0; cannot identify a')
        a=math.exp(loga) if -700<loga<700 else None
        parameters.append(dict(a=a,log_a=loga,b=float(b),c=float(c),h=float(h),
                               radial_fit_rmse=float(math.sqrt(mse)*scale),
                               near_b_boundary=bool(b<.051 or b>499.)))
    return dict(family='simple_function',formula='c * ln(a * (r + b)) / (r + b)',
                fit_target='halo-mean native SIDM minus CDM; equal annular weights; train only',
                domain='r >= 0 pixels; a>0, b in [0.05,500] pixels; c can have either sign',
                corners='Evaluate the same real function at all pixels; r>=50 is extrapolation and is included in pixel metrics',
                parameters=parameters)

def simple_predict(spec, x, geometry):
    if spec['family'] != 'simple_function':
        raise ValueError('Expected Simple Function coefficients')
    x = np.asarray(x,dtype=float)
    delta = np.stack([(p['c']*np.log(geometry.radius+p['b'])+p['h'])/(geometry.radius+p['b'])
                      for p in spec['parameters']])
    return x[:, None]+delta


def render(scores, out):
    from matplotlib import pyplot as plt
    from cdm_sidm.analysis.final_publication import NAMES, table
    from cdm_sidm.analysis.visualization import FigureSet, STYLE, _by_series

    rows = csv_records(scores/'comparison.csv')
    rows = [next(row for row in rows if row['model'] == model) for model in METHODS]
    table(rows, out, 'comparison', 'Analytical investigation on development OOF projections.',
          names={**NAMES, HISTORICAL: 'Historical additive', MODEL: 'Simple Function (log-ratio)'})
    groups = _by_series(csv_records(scores/'radial_profiles.csv'))
    names = {'truth': 'Ground Truth', HISTORICAL: 'Historical additive', MODEL: 'Simple Function (log-ratio)'}
    colors = {'truth': '#172532', HISTORICAL: '#b76323', MODEL: '#8658a1'}
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.55), layout='constrained')
        for ax, sigma in zip(axes, SIGMAS):
            for name in names:
                points = sorted(groups[name,sigma], key=lambda row: float(row['radius_px']))
                ax.plot([float(row['radius_px']) for row in points],
                        [float(row['mean_response_pp']) for row in points], label=names[name], color=colors[name])
            ax.set(title=f'{sigma:g} cm²/g', xlabel='Radius (px)')
        axes[0].set_ylabel('Mean CDM-relative change (%)')
        fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncols=3, frameon=False)
        FigureSet(out).save(fig, 'radial_profiles', 'Development equal-halo radial response.', 'radial_profiles.csv')


def reproduce(cache, out, *, refit=False, benchmark_scores=None):
    verify_output(ARCHIVE)
    identity = dict(operation='historical-analytical-investigation', refit=refit,
                    original_comparison_sha256=digest(ARCHIVE/'completion.json'),
                    implementation=implementation(__file__), runtime=version_identity())
    if cache is None:
        if refit or benchmark_scores is not None:
            raise ValueError('Analytical replay or refitting with new benchmark scores requires --cache')
        with publication(out, dict(identity, mode='render-saved-tables')) as destination:
            if destination is not None:
                render(ARCHIVE, destination)
        return
    if out.resolve().is_relative_to(cache.resolve()) or cache.resolve().is_relative_to(out.resolve()):
        raise ValueError('Use an output directory disjoint from the prepared cache')
    source = Dataset(cache)
    if source.smoke:
        raise ValueError('The historical analytical investigation uses the frozen real development cohort')
    if not refit:
        check_bundle(BUNDLE, source)
        check_coefficients(COEFFICIENTS, source)
    identity.update(mode='refit' if refit else 'replay-fitted-coefficients',
                    cache_sha256=digest(cache/'completion.json'),
                    fitted_sources=None if refit else dict(additive=digest(BUNDLE/'completion.json'),
                                                           logratio=digest(COEFFICIENTS/'members.json')))
    if benchmark_scores is not None:
        benchmark = verify_output(benchmark_scores)['identity']
        if (benchmark['operation'] != 'generated-benchmark' or not benchmark['complete_benchmark']
                or benchmark['cache_receipt_sha256'] != identity['cache_sha256']):
            raise ValueError('Use complete benchmark scores from the same frozen cache')
        identity['other_models_sha256'] = digest(benchmark_scores/'completion.json')
    with publication(out, identity) as destination:
        if destination is None:
            return
        coefficients = {}

        def load(fold, cdm):
            rows = source.roles(MODEL, fold)['fit']
            if refit:
                additive = fit_simple(source.maps, source.meta, rows, source.geometry)
                logratio = fit_coefficients(source, rows)
            else:
                additive = read_json(BUNDLE/HISTORICAL/f'fold{fold}'/'model.json')
                logratio = read_json(COEFFICIENTS/f'fold{fold}'/'coefficients.json')
            coefficients[str(fold)] = {HISTORICAL: additive, MODEL: logratio}
            prediction = simple_predict(additive, cdm, source.geometry)
            yield HISTORICAL, project_positive(cdm, prediction, 1e-6)[0]
            yield MODEL, predict(cdm, logratio['parameters'], source.geometry)

        scores = destination/'analytical-scores'
        scores.mkdir()
        _score(source, (HISTORICAL, MODEL), tuple(range(5)), load, BENCHMARK, scores, identity)
        write_json(destination/'coefficients.json', coefficients)
        for table_name in ('per_halo', 'per_fold', 'per_redshift', 'per_cross_section',
                           'radial_profiles', 'central_responses', 'supplementary', 'comparison'):
            kind = 'overall_benchmark' if table_name == 'comparison' else table_name
            fresh = csv_records(scores/f'{kind}.csv')
            models = {row['model'] for row in fresh}
            baseline_table = (ARCHIVE/f'{table_name}.csv' if benchmark_scores is None else
                              benchmark_scores/f'{kind}.csv')
            baseline = [row for row in csv_records(baseline_table) if row['model'] not in models]
            write_csv(destination/f'{table_name}.csv', [*baseline, *fresh])
        halos = np.unique(source.meta['halo'][source.meta['fold'] >= 0])
        values = halo_values(csv_records(destination/'per_halo.csv'), METHODS, halos)
        historical_methods = tuple(name for name in METHODS if name != MODEL)
        pairs = [(MODEL, name) for name in historical_methods]
        pairs.extend((right, left) for left, right in combinations(historical_methods, 2))
        paired = paired_rows(values, pairs, Bootstrap(len(halos), BENCHMARK['bootstrap']), 'analytical_investigation')
        columns = {key: i for i, key in enumerate(zip(PAIRED_SCOPES, PAIRED_KEYS))}
        means = {name: array.mean(0) for name, array in values.items()}
        comparisons = []
        for row in paired:
            if row['metric'] not in ADJACENT:
                col = columns[row['sigma'], row['metric']]
                comparisons.append(dict(row, reference_score=float(means[row['reference']][col]),
                                        candidate_score=float(means[row['model']][col])))
        write_csv(destination/'paired_comparisons.csv', comparisons)
        render(destination, destination)


def main():
    os.environ.setdefault('MPLBACKEND', 'Agg')
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--cache', type=Path, help='Omit to regenerate the figure and table from saved CSVs')
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--refit', action='store_true', help='Fit both analytical models rather than load their original coefficients')
    cli.add_argument('--benchmark-scores', type=Path, help='Use freshly generated scores for the other four methods')
    args = cli.parse_args()
    try:
        reproduce(**vars(args))
    except (OSError, ValueError) as exc:
        cli.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
