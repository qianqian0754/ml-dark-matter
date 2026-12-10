"""Role-scoped scoring and one-way handoff from calibration to assessment."""
from collections import defaultdict

import numpy as np

from ...io import SIGMAS, digest, read_json, write_csv, write_json
from ...stage4 import locked, publish_directory
from ...stage5.experiment import receipt, verify_receipt
from ...stage5_cv.metrics import Evaluation, METRICS
from ...stage5_cv.report import SCOPES, nullable, profiles_and_response, representative_cases, summarize, values
from ...structure_metrics import rates
from ..padt.model import RADIAL
from ..padt.physics import PeakAudit, RingJumps, TERMS, normalize_numpy
from .protocol import MATCHED
from .gradient_diagnostics import publish_tables
from .selection import choose, eligibility
from .train import catalog, category, forecast, load_model, monitor_records, read_checkpoint

DIAGNOSTICS = ('signed_radial_bias_pp', 'cdm_tv_response_pp', 'prediction_tv_response_pp', 'truth_tv_response_pp',
               'projected_density_bias_pp', 'absolute_relative_projected_density_error_pp',
               'total_density_response_pp', 'truth_total_density_response_pp',
               'annular_jump_dex', 'rim_jump_dex', 'detail_multiplier_mean', 'detail_multiplier_std',
               'detail_fraction_below_055', 'detail_fraction_above_145')
PEAKS = ('peak_precision', 'peak_recall', 'peak_f1', 'false_positive_peaks_per_map')


def optional_mean(values):
    data = [v for v in values if v is not None]
    return float(np.mean(data)) if data else None


def records(scores, diagnostics, counts, rows, halos, projections, model):
    def report(s, d, c):
        matched, truth, false, predicted = map(int, c)
        return dict(**values(s), **dict(zip(DIAGNOSTICS, map(nullable, d))), **rates(predicted, truth, matched),
                    false_positive_peaks_per_map=float(false), matched_peaks=matched, truth_peaks=truth,
                    predicted_peaks=predicted, false_positive_peaks=false)

    maps, groups, per_halo = [], defaultdict(list), []
    for i, row in enumerate(rows):
        for k, sigma in enumerate(SIGMAS):
            r = dict(model=model, row=int(row), halo=str(halos[i]), sigma=sigma, projection=int(projections[i]),
                     **report(scores[i,k], diagnostics[i,k], counts[i,k]))
            maps.append(r)
            groups[r['halo'], sigma].append(r)
            groups[r['halo'], 'all'].append(r)
    keys = tuple(k for k in maps[0] if k not in ('model','row','halo','sigma','projection'))
    for (halo, sigma), region in groups.items():
        numbers = {key:optional_mean(r[key] for r in region) for key in keys}
        per_halo.append(dict(model=model, halo=halo, sigma=sigma, n_maps=len(region), **numbers))
    return maps, per_halo


def score(source, peers, indices, state, stats, out, checkpoints, role):
    positions = {row:i for i,row in enumerate(source.indices)}
    loc = np.asarray([positions[row] for row in indices])
    md = {k:v[indices] for k,v in source.meta.items()}
    x, y = source.maps[indices, 0], source.maps[indices, 1:]
    geo = source.geometry
    evaluation, peaks, rings = Evaluation(x,y,geo), PeakAudit(y,geo), RingJumps(geo)
    identity = np.broadcast_to(x[:,None], y.shape)
    truth = evaluation.diagnostics(y, evaluation.truth_profile)
    profiles = {name:[evaluation.aggregate_fields(fields, md['halo'])]
                for name,fields in [('truth',truth), ('cdm',evaluation.diagnostics(identity))]}
    order = {idx:i for i,idx in enumerate(indices)}
    cases = {label:dict(halo=halo, row=int(source.meta['row'][idx]), index=order[idx], mass_proxy=mass)
             for label,(mass,halo,_,idx) in representative_cases(source.maps,source.meta,{0:(None,indices)}).items()
             if role=='assessment' or label=='Median'}
    images = {i:dict(cdm=x[i], truth=y[i]) for i in {case['index'] for case in cases.values()}}
    mass_y = y.sum((-2,-1), dtype=np.float64)
    mass_x = x.sum((-2,-1), dtype=np.float64)[:,None]
    mass_truth_response = 100*(mass_y/mass_x-1)
    names, per_map, per_halo = [], [], []

    def forecasts():
        yield 'identity', identity, None, None
        yield 'unet', source.base[loc], None, None
        for name, estimate in peers.items():
            yield name, estimate[loc], None, None
        yield 'p4', *normalize_numpy(identity,x,stats['prior'],geo), None
        for name, info in checkpoints.items():
            model = load_model(out, state, stats, info)
            yield name, *forecast(model, x, state['device'], state['config']['batch_size'], detail=True)

    for name,p,factors,multipliers in forecasts():
        names.append(name)
        main, fields = evaluation.compare(p)
        profiles[name] = [evaluation.aggregate_fields(fields, md['halo'])]
        for i, row in images.items():
            row[name] = p[i].copy()
            if multipliers is not None:
                row[f'{name}/detail'] = multipliers[i].copy()
        missing = np.full(main.shape[:2], np.nan)
        jumps = rings(factors) if factors is not None else (missing, missing)
        detail = (missing,)*4
        if multipliers is not None:
            detail = (multipliers.mean((-2,-1)), multipliers.std((-2,-1)),
                      (multipliers < .55).mean((-2,-1)), (multipliers > 1.45).mean((-2,-1)))
        mass_p = p.sum((-2,-1), dtype=np.float64)
        bias = 100*(mass_p/mass_y-1)
        signed = np.stack(((fields[1]-truth[1]).mean(-1),
                           np.where(evaluation.cdm_tv > 0, np.zeros_like(bias), np.nan),
                           fields[-1], truth[-1], bias, np.abs(bias),
                           100*(mass_p/mass_x-1), mass_truth_response, *jumps, *detail), axis=-1)
        maps, halos = records(main, signed, peaks.counts(p), md['row'], md['halo'], md['projection'], name)
        per_map.extend(maps)
        per_halo.extend(halos)

    # Reuse Stage 5's equal-halo summary and its paired bootstrap against both references.
    aliases = {MATCHED:'e1-matched'}
    normalized = [dict(r, model=aliases.get(r['model'], r['model'])) for r in per_halo]
    cfg = state['config']
    summary, paired = summarize(normalized, dict(models=[aliases.get(n,n) for n in names],
                                                  spec=dict(sliced_transport=True,
                                                            bootstrap_seed=cfg['bootstrap_seed'],
                                                            bootstrap_samples=cfg['bootstrap_samples'])))
    groups = defaultdict(list)
    for r in per_halo:
        groups[r['model'],r['sigma']].append(r)
    for row in [*summary, *paired]:
        for key in ('model', 'reference'):
            if row.get(key) == 'e1-matched':
                row[key] = MATCHED
    for row in summary:
        halo_group = groups[row['model'],row['sigma']]
        row.update({key:optional_mean(h[key] for h in halo_group) for key in (*DIAGNOSTICS,*PEAKS)})
    radial, _ = profiles_and_response(profiles, geo)
    truth_relative = {(r['sigma'],r['radius_px']):r['change_pp'] for r in radial if r['model']=='truth'}
    for row in radial:
        row['signed_bias_pp'] = row['change_pp']-truth_relative[row['sigma'],row['radius_px']]
    return dict(summary=summary, per_map=per_map, per_halo=per_halo, paired_bootstrap=paired,
                radial_profiles=radial, images=images, cases=cases, models=names)


def assessment_selection(out, state, stats_hash):
    cal = out/'calibration'
    marker = verify_receipt(cal, state)
    choice = read_json(cal/'selection.json')
    selected = choice['selected']
    expected = (cal/'selected.sha256').read_text().strip()
    if selected is None:
        if expected != 'none':
            raise ValueError('Frozen selection and selected.sha256 disagree')
        return None, marker['artifacts']['selection.json']
    items = catalog(out, state, selected['model'], stats_hash)['entries']
    entry = next((r for r in items if r['epoch']==selected['epoch']), None)
    if entry is None or entry['sha256'] != expected or selected['sha256'] != expected or not selected['eligible']:
        raise ValueError('Assessment checkpoint differs from the frozen selection')
    read_checkpoint(out, entry)
    return entry, marker['artifacts']['selection.json']


def candidate_id(entry):
    return f'{entry["model"]}@{entry["epoch"]:02d}'


def tables(folder, name, rows):
    write_json(folder/f'{name}.json', rows)
    if rows:
        write_csv(folder/f'{name}.csv', rows)


def publish(tmp, scored, out, state, refs, decision, catalogs, role):
    from .report import render

    for name in ('summary','per_map','per_halo','paired_bootstrap','radial_profiles'):
        tables(tmp, name, scored[name])
    tables(tmp, 'overall', [r for r in scored['summary'] if r['sigma']=='all'])
    tables(tmp, 'by_cross_section', [r for r in scored['summary'] if r['sigma'] in SIGMAS])
    for name, keys in dict(physical_responses=DIAGNOSTICS[:8], peak_correspondence=PEAKS,
                           annular_artifacts=DIAGNOSTICS[8:10], adaptive_detail=DIAGNOSTICS[10:]).items():
        tables(tmp, name, [{k:r[k] for k in ('model','sigma','n_halos',*keys)} for r in scored['summary']])
    histories = {name:read_json(out/'training'/name/'selected/history.json') for name in catalogs}
    write_json(tmp/'training_history.json', histories)
    tables(tmp, 'monitor_history', [dict(model=name, **row) for name, history in histories.items()
                                    for row in monitor_records(history)])
    tables(tmp, 'loss_history', [dict(model=name, epoch=row['epoch'], term=term, raw=row['raw_terms'][term],
                                     weighted=row['weighted_terms'][term], objective_share=row['objective_shares'][term])
                                 for name, history in histories.items() for row in history for term in TERMS])
    write_json(tmp/'checkpoint_catalogs.json', catalogs)
    tables(tmp, 'checkpoint_selection', [
        dict(model=name, category=key, epoch=epoch,
             sha256=next((e['sha256'] for e in info['entries'] if e['epoch']==epoch),None),
             unavailable_reasons='; '.join(info['best_physics_unavailable_reasons'] or []) if epoch is None else '')
        for name,info in catalogs.items() for key,epoch in info['categories'].items()])
    write_json(tmp/'radial_initialization.json', refs['radial'])
    write_json(tmp/'matched_reference.json', refs['matched'])
    write_json(tmp/'representative_cases.json', scored['cases'])
    write_json(tmp/'provenance.json', dict(plan=state, role=role, reference_sha256=refs['hashes'],
                                          fit_statistics_sha256=digest(out/'statistics/fit.json')))
    render(tmp, scored, histories, decision, state, role)


def run(source, peers, out, state, groups, stats, stats_hash, refs, role, normalization=None):
    dest = out/role
    with locked(out/f'{role}.lock'):
        # Always revalidate the selection before even reusing a completed assessment.
        selected, selection_sha = assessment_selection(out, state, stats_hash) if role=='assessment' else (None,None)
        if dest.exists():
            marker = verify_receipt(dest, state)
            if marker['calibration_selection_sha256'] != selection_sha:
                raise ValueError('The assessment used a different frozen calibration selection')
            return marker
        names = [RADIAL,MATCHED]
        if role=='calibration':
            names = state['tasks']
        elif selected is not None:
            names.append(selected['model'])
        catalogs = {name:catalog(out,state,name,stats_hash) for name in names}
        checkpoints = {RADIAL:category(catalogs[RADIAL], 'best_radial'), MATCHED:category(catalogs[MATCHED], 'best_pixel')}
        if role=='calibration':
            checkpoints.update({candidate_id(e):e for name in state['config']['objectives']
                                for e in catalogs[name]['entries']})
        elif selected is not None:
            checkpoints[candidate_id(selected)] = selected
        scored = score(source,peers,groups[role],state,stats,out,checkpoints,role)
        overall = {r['model']:values_for_selection(r) for r in scored['summary'] if r['sigma']=='all'}
        if role=='calibration':
            decision = choose([dict(model=e['model'], epoch=e['epoch'], categories=e['categories'], sha256=e['sha256'],
                                    metrics=overall[name]) for name,e in checkpoints.items() if name not in (RADIAL,MATCHED)],
                              overall['unet'], state['config'])
        else:
            outcome = eligibility(overall[candidate_id(selected)], overall['unet'], state['config']['promotion'], True) if selected else None
            decision = dict(selected=selected, assessment_promotion=outcome, calibration_selection_sha256=selection_sha)
        with publish_directory(dest) as tmp:
            write_json(tmp/'selection.json', decision)
            if role=='calibration':
                chosen = decision['selected']
                (tmp/'selected.sha256').write_text((chosen['sha256'] if chosen else 'none')+'\n')
                tables(tmp, 'candidate_selection', [
                    {**{k:v for k,v in row.items() if k not in ('metrics','categories','reasons')}, **row['metrics'],
                     'categories':'; '.join(row['categories']), 'reasons':'; '.join(row['reasons'])}
                    for row in decision['candidates']])
            if 'diagnostics' in state:
                if normalization is None:
                    raise ValueError('The gradient report requires verified loss normalization')
                publish_tables(tmp,out,state,source,normalization)
            publish(tmp,scored,out,state,refs,decision,catalogs,role)
            return receipt(tmp,state,sorted(str(p.relative_to(tmp)) for p in tmp.rglob('*') if p.is_file()),
                           role=role, calibration_selection_sha256=selection_sha)


def values_for_selection(row):
    return {key:row[key] for key in METRICS}
