"""Matched Phase A baselines and calibration-only selection of a spatial model."""
from pathlib import Path

import numpy as np

from ...io import SIGMAS, read_json, write_csv, write_json
from ...npz_storage import write_npz_atomic
from ...stage4 import locked, publish_directory
from ...stage5.experiment import receipt, verify_receipt
from ...stage5_cv.metrics import Evaluation, finite_mean
from ...stage5_cv.report import SCOPES, nullable, profiles_and_response, representative_cases, summarize
from ..detail import DetailBlend, Setting
from ..experiment import INTERPRETATION, frozen_plan, named_values, run as detail_screen
from ..source import FOLD, split_halos
from .model import RADIAL
from .physics import TERMS, PeakAudit, RingJumps, normalize_numpy
from .train import forecast, load_for_scoring

LABELS = {'unet':'B0 · Original U-Net', 'identity':'B1 · CDM identity', 'p1':'P1 · U-Net + CDM detail',
          'p2':'P2 · U-Net + empirical radial', 'p3':'P3 · U-Net + CDM detail + empirical radial',
          'p4':'P4 · CDM + empirical radial', 'h1':'Stage 5 H1', 'h2-full':'Stage 5 H2-full',
          RADIAL:'Adaptive radial expert', 'fixed':'PADT-Net fixed detail', 'reconstruction':'PADT-Net reconstruction',
          'radial':'PADT-Net + radial loss', 'tv':'PADT-Net + radial + TV loss'}
DIAGNOSTICS = (*INTERPRETATION, 'projected_density_bias_pp', 'ring_jump_dex', 'rim_jump_dex',
               'peak_recall', 'false_positive_peaks_per_map')


def baselines(x, u, prior, geo, config, *, all_methods):
    yield 'unet', u, None
    repeated = np.broadcast_to(x[:,None], u.shape)
    if all_methods:
        yield 'identity', repeated, None
        setting = Setting(config['sigma'],config['phase_a_alpha'])
        detail = next(DetailBlend(x,u).predictions((setting,)))[1]
        yield 'p1', detail, None
        yield 'p2', *normalize_numpy(u,x,prior,geo)
        yield 'p3', *normalize_numpy(detail,x,prior,geo)
    yield 'p4', *normalize_numpy(repeated,x,prior,geo)


def score(source, peers, local, state, prior, *, all_methods=False, models=None, persist=False):
    indices = source.indices[local]
    md = {k:v[indices] for k,v in source.meta.items()}
    x,y = source.maps[indices,0],source.maps[indices,1:]
    geo, cfg = source.geometry, state['config']
    evaluation, peaks, rings = Evaluation(x,y,geo), PeakAudit(y,geo), RingJumps(geo)
    truth = evaluation.diagnostics(y, evaluation.truth_profile)
    case = representative_cases(source.maps,source.meta,{FOLD:(None,indices)})['Median']
    position = int(np.searchsorted(indices,case[3]))
    images = dict(cdm=x[position],truth=y[position])
    fields = {name:[evaluation.aggregate_fields(data,md['halo'])]
              for name,data in [('truth',truth),('cdm',evaluation.diagnostics(np.broadcast_to(x[:,None],y.shape)))]}

    def forecasts():
        yield from baselines(x, source.base[local], prior, geo, cfg, all_methods=all_methods)
        for name, estimate in peers.items():
            yield name, estimate[local], None
        for name, model in (models or {}).items():
            yield name, *forecast(model,x,state['device'],cfg['batch_size'])

    truth_mass = y.sum((-2,-1))
    rows, halos, arrays, names = [], [], {}, []
    for name,p,factors in forecasts():
        names.append(name)
        main, diag = evaluation.compare(p)
        fields[name] = [evaluation.aggregate_fields(diag,md['halo'])]
        images[name] = p[position].copy()
        if persist and name in models:
            arrays[name] = p
        if factors is not None:
            jumps = rings(factors)
        else:
            missing = np.nan if name in peers else 0.
            jumps = (np.full(main.shape[:2],missing),)*2
        mass = 100*(p.sum((-2,-1),dtype=np.float64)/truth_mass-1)
        match = peaks.counts(p)
        extension = np.stack((mass,*jumps),axis=-1)
        values = np.concatenate((main, np.stack((diag[-1],truth[-1],(diag[1]-truth[1]).mean(-1)),axis=-1)),axis=-1)

        def record(v, supplemental, counts, n):
            matched, true, false, pred = counts.reshape(-1,4).sum(0)
            return dict(**named_values(v), **dict(zip(DIAGNOSTICS[3:6],map(nullable,supplemental))),
                        peak_recall=float(matched/true) if true else None,
                        false_positive_peaks_per_map=float(false/n), peak_matches=int(matched),
                        true_peaks=int(true), predicted_peaks=int(pred))

        for i, row in enumerate(md['row']):
            rows.extend(dict(model=name,halo=str(md['halo'][i]),row=int(row),projection=int(md['projection'][i]),
                             sigma=sigma, **record(values[i,k],extension[i,k],match[i,k],1))
                        for k,sigma in enumerate(SIGMAS))
        for h in np.unique(md['halo']):
            selected = md['halo']==h
            v,e,m = values[selected],extension[selected],match[selected]
            halos.append(dict(model=name,halo=str(h),sigma='all',
                              **record(finite_mean(v,(0,1)),finite_mean(e,(0,1)),m,9)))
            for k,sig in enumerate(SIGMAS):
                halos.append(dict(model=name,halo=str(h),sigma=sig,
                                  **record(finite_mean(v[:,k],0),finite_mean(e[:,k],0),m[:,k],3)))
    summary, paired = summarize(halos,dict(models=names,spec=dict(source.spec,sliced_transport=True)))
    groups = {}
    for row in halos:
        groups.setdefault((row['model'],row['sigma']),[]).append(row)
    for row in summary:
        group = groups[row['model'],row['sigma']]
        for name in DIAGNOSTICS:
            selected = [r[name] for r in group if r[name] is not None]
            row[name] = float(np.mean(selected)) if selected else None
    profiles, _ = profiles_and_response(fields,geo)
    truth_profile = {(r['sigma'],r['radius_px']):r['change_pp'] for r in profiles if r['model']=='truth'}
    for row in profiles:
        row['radial_bias_pp'] = row['change_pp']-truth_profile[row['sigma'],row['radius_px']]
    return dict(per_map=rows,per_halo=halos,summary=summary,paired_vs_unet=paired,radial_profiles=profiles,
                images=images, example=dict(row=int(source.meta['row'][case[3]]),halo=case[1]), arrays=arrays)


def selection(summary, cfg):
    """Prioritize a physical gain while bounding pixel and spatial deterioration."""
    rows = {r['model']:r for r in summary if r['sigma']=='all'}
    base = rows['unet']
    criteria = cfg['promotion']
    radial, tv, log, spatial, corr = ('radial_change_mae_pp','tv_response_error_pp','log10_mae',
                                      'sliced_wasserstein1_px','delta_correlation')
    available = []
    audit = []
    for name in cfg['objectives']:
        other = rows[name]
        reduction = [1-other[k]/base[k] if base[k]>0 and other[k] is not None else 0. for k in (radial,tv)]
        allowed = (min(reduction)>=0 and max(reduction)>=criteria['min_physical_reduction']
                   and other[log] <= base[log]*(1+criteria['max_log_mae_increase'])
                   and other[spatial] <= base[spatial]*(1+criteria['max_sliced_w1_increase'])
                   and base[corr] is not None and other[corr] is not None
                   and other[corr] >= base[corr]-criteria['max_delta_correlation_drop'])
        audit.append(dict(model=name,radial_reduction=reduction[0],tv_reduction=reduction[1],accepted=allowed))
        if allowed:
            available.append(name)
    choice = min(available,key=lambda n:(rows[n][tv],rows[n][radial],rows[n][log],n),default=None)
    return dict(selected=choice, tests=audit, reference='unet')


def publish_result(tmp, result, state, geo, *, title, plot_models):
    from .report import render

    for key in ('per_map','per_halo','summary','paired_vs_unet','radial_profiles'):
        if result[key]:
            write_csv(tmp/f'{key}.csv',result[key])
    write_json(tmp/'example.json',result['example'])
    render(tmp,result,state,geo,title,plot_models)


def stamp(tmp, state, **details):
    return receipt(tmp,state,sorted(str(p.relative_to(tmp)) for p in tmp.rglob('*') if p.is_file()),**details)


def optimization_history(out, variants):
    for name in variants:
        for epoch in read_json(out/'training'/name/'history.json'):
            total = sum(epoch['weighted_terms'].values())
            for key in TERMS:
                value = epoch['weighted_terms'][key]
                yield dict(model=name, epoch=epoch['epoch'], term=key, raw=epoch['raw_terms'][key],
                           weighted=value, share_of_objective=value/total if total else None)


def phase_a(source, peers, out, state, local, stats, detail_run=None):
    dest = out/'phase_a'
    with locked(out/'phase_a.lock'):
        if dest.exists():
            return verify_receipt(dest,state)
        if detail_run is None:
            detail_run = out/'detail_sweep'
            detail_screen(source,detail_run)
        original = frozen_plan(source,split_halos(source))
        if read_json(detail_run/'plan.json') != original:
            raise ValueError('The existing detail sweep must match the exact Stage 6 input')
        detail = verify_receipt(detail_run/'assessment',original)
        with publish_directory(dest) as tmp:
            for partition,rows in local.items():
                part = tmp/partition
                part.mkdir()
                scored = score(source,peers,rows,state,np.asarray(stats['prior']),all_methods=True)
                publish_result(part,scored,state,source.geometry,title=f'Phase A · {partition}',
                               plot_models=('unet','h2-full','p1','p2','p3','p4'))
            return stamp(tmp,state,detail_sweep_protocol=original['protocol_id'],
                         detail_assessment=detail['artifacts']['index.html'])


def screen(source, peers, out, state, local, stats, stats_hash):
    verify_receipt(out/'phase_a',state)
    cfg = state['config']
    prior = np.asarray(stats['prior'])
    root = out/'screen'
    cal, val = root/'calibration', root/'assessment'
    with locked(root/'report.lock'):
        if not cal.exists():
            models, hashes = {}, {}
            for variant in state['tasks']:
                models[variant], hashes[variant] = load_for_scoring(out,state,variant,stats_hash)
            result = score(source,peers,local['calibration'],state,prior,models=models)
            choice = selection(result['summary'],cfg)
            with publish_directory(cal) as tmp:
                publish_result(tmp,result,state,source.geometry,title='Matched model calibration',
                               plot_models=('unet','h2-full','p4',RADIAL,'fixed','tv'))
                write_csv(tmp/'optimization.csv',list(optimization_history(out,state['tasks'])))
                write_json(tmp/'selection.json',dict(**choice,checkpoint_sha256=hashes,policy=cfg['promotion']))
                stamp(tmp,state,role='calibration')
        verify_receipt(cal,state)
        choice = read_json(cal/'selection.json')
        if not val.exists():
            models = {}
            for name in (RADIAL,choice['selected']):
                if name is not None:
                    models[name], actual = load_for_scoring(out,state,name,stats_hash)
                    if actual != choice['checkpoint_sha256'][name]:
                        raise ValueError('Assessment checkpoint changed since calibration')
            result = score(source,peers,local['assessment'],state,prior,models=models,persist=True)
            with publish_directory(val) as tmp:
                publish_result(tmp,result,state,source.geometry,title='Assessment after freezing the choice',
                               plot_models=('unet','h1','h2-full','p4',*models))
                write_npz_atomic(tmp/'predictions.npz',row=source.meta['row'][source.indices[local['assessment']]],
                                 **result['arrays'])
                stamp(tmp,state,role='assessment',selected=choice['selected'])
        return verify_receipt(val,state)
