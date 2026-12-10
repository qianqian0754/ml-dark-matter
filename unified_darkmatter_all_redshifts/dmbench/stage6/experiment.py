"""Freeze a grouped fold-0 calibration decision before scoring its assessment halos."""
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..io import SIGMAS, digest, read_json, write_csv, write_json
from ..pipeline import fingerprint
from ..stage4 import locked, publish_directory
from ..stage5.experiment import receipt, verify_receipt
from ..stage5_cv.metrics import Evaluation, finite_mean
from ..stage5_cv.report import SCOPES, nullable, profiles_and_response, representative_cases, summarize
from .detail import ALPHAS, BASELINE, FILTER_SIGMAS, DetailBlend, Setting, grid
from .source import FOLD, SEED, split_halos

INTERPRETATION = ('tv_response_pp', 'truth_tv_response_pp', 'radial_bias_pp')
SELECTION_RULE = ('Minimize calibration TV response error among settings that improve it over U-Net and '
                  'do not increase radial change MAE or Log MAE. Prefer lower alpha, then lower sigma on ties.')


def choose(summary):
    overall = {r['model']: r for r in summary if r['sigma'] == 'all'}
    baseline = overall[BASELINE.name]
    tv, radial, log = ('tv_response_error_pp', 'radial_change_mae_pp', 'log10_mae')
    if baseline[tv] is None:
        return BASELINE
    eligible = []
    for setting in grid()[1:]:
        row = overall[setting.name]
        if row[tv] is not None and row[tv] < baseline[tv] and row[radial] <= baseline[radial] and row[log] <= baseline[log]:
            eligible.append(setting)
    return min(eligible, key=lambda s: (overall[s.name][tv], s.alpha, s.filter_sigma_px), default=BASELINE)


def score(source, local, settings):
    indices = source.indices[local]
    md = {key: v[indices] for key,v in source.meta.items()}
    x, y = source.maps[indices, 0], source.maps[indices, 1:]
    geo = source.geometry
    evaluation = Evaluation(x, y, geo)
    base = source.base[local]
    blend = DetailBlend(x, base)
    truth = evaluation.diagnostics(y, evaluation.truth_profile)
    cdm = np.broadcast_to(x[:,None], y.shape)
    halos = md['halo']
    fields = {name: [evaluation.aggregate_fields(field, halos)] for name, field in
              [('truth', truth), ('cdm', evaluation.diagnostics(cdm))]}
    maps, halo_rows = [], []
    for setting, pred in blend.predictions(settings):
        values, diagnostics = evaluation.compare(pred)
        signed_bias = (diagnostics[1] - truth[1]).mean(-1)
        values = np.concatenate((values, np.stack((diagnostics[-1], truth[-1], signed_bias), axis=-1)), axis=-1)
        fields[setting.name] = [evaluation.aggregate_fields(diagnostics, halos)]
        name = dict(model=setting.name, **asdict(setting))
        for i, row in enumerate(md['row']):
            maps.extend(dict(**name, row=int(row), halo=str(halos[i]), redshift=float(md['redshift'][i]),
                             projection=int(md['projection'][i]), sigma=sigma, **named_values(values[i,k]))
                        for k,sigma in enumerate(SIGMAS))
        for halo in np.unique(halos):
            block = values[halos == halo]
            halo_rows.extend(dict(**name, halo=str(halo), sigma=scope, **named_values(v))
                             for scope,v in zip(SCOPES, [finite_mean(block, (0,1)), *finite_mean(block, 0)]))
    spec = dict(source.spec, sliced_transport=True)
    summary, paired = summarize(halo_rows, dict(models=[s.name for s in settings], spec=spec))
    by_scope = {(s.name,scope): [] for s in settings for scope in SCOPES}
    for row in halo_rows:
        by_scope[row['model'], row['sigma']].append(row)
    by_name = {s.name: s for s in settings}
    for row in summary:
        row.update(asdict(by_name[row['model']]))
        for key in INTERPRETATION:
            numbers = [r[key] for r in by_scope[row['model'],row['sigma']] if r[key] is not None]
            row[key] = float(np.mean(numbers)) if numbers else None
            row[f'{key}_n'] = len(numbers)
    profiles, _ = profiles_and_response(fields, geo)
    targets = {(r['sigma'],r['radius_px']):r['change_pp'] for r in profiles if r['model']=='truth'}
    for row in profiles:
        row['radial_bias_pp'] = row['change_pp'] - targets[row['sigma'],row['radius_px']]
    return maps, halo_rows, summary, paired, profiles


def named_values(values):
    from ..stage5_cv.metrics import METRICS

    return dict(zip((*METRICS, *INTERPRETATION), map(nullable, values)))


def save_tables(folder, result):
    maps, halos, summary, paired, profiles = result
    write_csv(folder/'per_map.csv', maps)
    write_csv(folder/'per_halo.csv', halos)
    write_csv(folder/'summary.csv', summary)
    write_csv(folder/'radial_profiles.csv', profiles)
    if paired:
        write_csv(folder/'paired_vs_unet.csv', paired)


def representative(source, local, sigma):
    indices = source.indices[local]
    cases = representative_cases(source.maps, source.meta, {FOLD: (None, indices)})
    # Use the median CDM mass-proxy halo, for the same projection and crop across all variants.
    _, halo, _, index = cases['Median']
    pos = np.searchsorted(source.indices, index)
    maps = np.asarray(source.maps[index], dtype=np.float64)
    settings = (BASELINE, *(Setting(sigma, a) for a in (.25,.5,1.)))
    blend = DetailBlend(maps[0,None], source.base[pos:pos+1])
    forecasts = {s.name: p[0] for s,p in blend.predictions(settings)}
    case = dict(halo=halo, row=int(source.meta['row'][index]), projection=int(source.meta['projection'][index]),
                filter_sigma_px=sigma)
    return case, maps, settings, forecasts


def frozen_plan(source, splits):
    package = Path(__file__).parent
    payload = dict(stage='stage6-detail-v1', source=source.provenance, seed=SEED, fold=FOLD,
                   code={p.name: digest(p) for p in sorted(package.glob('*.py'))},
                   filter_sigmas_px=list(FILTER_SIGMAS), alphas=list(ALPHAS), selection_rule=SELECTION_RULE,
                   roles={name: source.meta['row'][source.indices[rows]].tolist() for name,rows in splits.items()})
    return dict(**payload, protocol_id=fingerprint(payload))


def stamp(folder, plan, **details):
    files = sorted(str(p.relative_to(folder)) for p in folder.rglob('*') if p.is_file())
    return receipt(folder, plan, files, **details)


def calibrate(source, local, target, plan):
    from .figures import radial, spatial

    result = score(source, local, grid())
    selected = choose(result[2])
    sigma = selected.filter_sigma_px if selected.alpha else 2.
    case, images, settings, predictions = representative(source, local, sigma)
    with publish_directory(target) as temp:
        save_tables(temp, result)
        write_json(temp/'selection.json', dict(selected=asdict(selected), figure_filter_sigma_px=sigma,
                                               rule=SELECTION_RULE))
        figures = temp/'figures'
        figures.mkdir()
        spatial(figures, case, images, settings, predictions, source.geometry)
        write_json(temp/'example.json', case)
        radial(figures, result[-1], settings, 'Calibration profiles')
        stamp(temp, plan, partition='calibration')


def assess(source, local, calibration, target, plan):
    from .figures import build_html, radial

    marker = verify_receipt(calibration, plan)
    selection = read_json(calibration/'selection.json')
    selected = Setting(**selection['selected'])
    if selected not in grid():
        raise ValueError('Frozen calibration choice is outside the Stage 6 grid')
    settings = (BASELINE, selected) if selected.alpha else (BASELINE,)
    result = score(source, local, settings)
    with publish_directory(target) as temp:
        save_tables(temp, result)
        figures = temp/'figures'
        figures.mkdir()
        radial(figures, result[-1], settings, 'Assessment profiles')
        build_html(temp, calibration, plan, selection, result[2])
        stamp(temp, plan, partition='assessment', calibration_sha256=marker['artifacts']['selection.json'])


def run(source, out, phase='all'):
    if phase not in ('all','calibrate','assess'):
        raise ValueError('Unknown Stage 6 phase')
    out = Path(out)
    splits = split_halos(source)
    plan = frozen_plan(source, splits)
    protocol = out/'plan.json'
    calibration, assessment = out/'calibration', out/'assessment'
    with locked(out/'run.lock'):
        if protocol.is_file():
            if read_json(protocol) != plan:
                raise ValueError('Stage 6 inputs or code changed. Use a new experiment directory')
        elif phase == 'assess' or any(p.name != 'run.lock' for p in out.iterdir()):
            raise ValueError('Calibrate first in a new Stage 6 directory')
        else:
            write_json(protocol, plan)
        if phase != 'assess' and not calibration.exists():
            calibrate(source, splits['calibration'], calibration, plan)
        verify_receipt(calibration, plan)
        if phase == 'calibrate':
            return calibration/'selection.json'
        if not assessment.exists():
            assess(source, splits['assessment'], calibration, assessment, plan)
        verify_receipt(assessment, plan)
        return assessment/'index.html'
