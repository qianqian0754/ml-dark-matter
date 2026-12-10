"""Aggregate strictly paired halos and publish the primary development report."""
from collections import defaultdict
import csv
from html import escape
from pathlib import Path

import numpy as np

from ...io import SIGMAS, digest, read_json, write_csv, write_json
from ...metrics import bootstrap
from ...stage4 import locked, publish_directory
from ...stage5.experiment import receipt, verify_receipt
from ..padt.physics import TERMS
from ..padt_v2.protocol import MATCHED
from . import figures
from .archives import read_forecast
from .metrics import Benchmark, LABELS, METRICS, RESPONSES, SUPPLEMENTARY, nullable
from .protocol import (BALANCE, GROUPS, HISTORICAL, INDIVIDUAL, MULTI, TV, fold_root, fold_state, statistics)
from .workflow import training_result

RESP_FIELDS = tuple(f'{name}_{kind}_pp' for name in RESPONSES for kind in ('pred','truth','error'))
MAP_COLUMNS = ('model','fold','row','halo','projection','sigma',*METRICS,*RESP_FIELDS,*SUPPLEMENTARY)


def strict_halos(values, halos, projections):
    """NaNs propagate through all three views. Return one equally weighted row per halo."""
    values = np.asarray(values,dtype=float)
    ids, inverse = np.unique(halos,return_inverse=True)
    order = np.lexsort((projections,inverse))
    if (len(order)!=3*len(ids) or not np.array_equal(inverse[order],np.repeat(np.arange(len(ids)),3))
            or not np.array_equal(projections[order],np.tile(np.arange(3),len(ids)))):
        raise ValueError('Expected exactly three distinct projections for every evaluated snapshot halo')
    return ids,values[order].reshape(len(ids),3,*values.shape[1:]).mean(axis=1)


def summarize(records, prefix):
    summary = dict(**prefix,n_halos=len(records))
    for key in (*METRICS,*SUPPLEMENTARY):
        values = [row[key] for row in records if row[key] is not None]
        summary[key] = float(np.mean(values)) if values else None
        summary[key+'_n'] = len(values)
    return summary


def response_contrasts(items):
    rows = []
    for model,entries in items.items():
        for j,obs in enumerate(RESPONSES):
            for a,b in ((0,1),(1,2),(0,2)):
                vals = entries[:,b,j]-entries[:,a,j]
                valid = np.isfinite(vals)
                rows.append(dict(model=model,observable=obs,from_sigma=SIGMAS[a],to_sigma=SIGMAS[b],
                                 contrast_pp=float(vals[valid].mean()) if valid.any() else None,
                                 n_paired_halos=int(valid.sum())))
    return rows


def paired(rows):
    tests = {
        'architecture':(MATCHED,GROUPS['B-architecture']),
        'tv':('padt-radial',TV),
        'balance':('padt-tv-low',BALANCE),
        'individual':('padt-tv-low',INDIVIDUAL),
        'multi':('padt-multi-reconstruction',MULTI),
    }
    result = []
    for group,(ref,models) in tests.items():
        for name in models:
            if name==ref:
                continue
            for scope in ('all',*SIGMAS):
                a,b = rows[name,scope], rows[ref,scope]
                if set(a)!=set(b):
                    raise ValueError('Paired benchmark has different development halo coverage')
                for k in METRICS:
                    diffs = [a[h][k]-b[h][k] for h in sorted(a) if a[h][k] is not None and b[h][k] is not None]
                    center,lo,hi = bootstrap(diffs,seed=2026,n=1000) if diffs else (None,None,None)
                    result.append(dict(group=group,model=name,reference=ref,sigma=scope,metric=k,difference=center,
                                       ci_low=lo,ci_high=hi,n_paired_halos=len(diffs)))
    return result


def score_fold(source,root,state,partition,per_map,halo_rows,profile_data,response_data,examples_by_fold,plots,figdir):
    forecast = root/'forecast'
    marker = verify_receipt(forecast,state)
    meta,idx,fold = source.meta,partition['outer'],state['fold']
    ids = meta['row'][idx]
    if marker['heldout_scored'] or marker['rows']!=ids.tolist():
        raise ValueError('Forecast contains other rows than the complete development outer fold')
    x,y = source.maps[idx,0],source.maps[idx,1:]
    models = ('identity',*HISTORICAL,'p4',*state['tasks'])
    history = read_json(forecast/'historical.json')
    available = [n for n in models if n not in HISTORICAL or history[n]['available']]
    expected = {f'{n}.npz' for n in available}|{'historical.json'}
    if set(marker['artifacts'])!=expected:
        raise ValueError('Forecast is missing one or more required model archives')
    halos, proj = meta['halo'][idx].astype(str),meta['projection'][idx]
    bench = Benchmark(x,y,source.geometry)
    cases = figures.examples(x,meta,idx,fold)
    examples_by_fold.extend(cases)
    cases_data = {r['index']:dict(cdm=x[r['index']],truth=y[r['index']]) for r in cases}

    def fields(name,profiles,resp=None):
        profile_data[name].append(tuple(strict_halos(a,halos,proj)[1] for a in profiles))
        if resp is not None:
            response_data[name].append(strict_halos(resp,halos,proj)[1])

    for name,profiles in bench.reference_profiles.items():
        fields(name,profiles,bench.truth if name=='truth' else None)
    for name in available:
        p,factors,detail,_ = read_forecast(forecast/f'{name}.npz',meta,idx,fold,name)
        primary,signed,errors,extra,profiles_ = bench.score(p,factors,detail)
        values = np.concatenate((primary,np.stack((signed,bench.truth,errors),axis=-1).reshape(len(idx),3,-1),extra),axis=-1)
        for i,row in enumerate(ids):
            for j,sigma in enumerate(SIGMAS):
                per_map.writerow((name,fold,int(row),halos[i],int(proj[i]),sigma,*map(nullable,values[i,j])))
        keys = (*METRICS,*RESP_FIELDS,*SUPPLEMENTARY)
        ordered, reduced = strict_halos(values,halos,proj)
        for i,halo in enumerate(ordered):
            for scope,vals in zip((*SIGMAS,'all'),(*reduced[i],reduced[i].mean(axis=0))):
                halo_rows.append(dict(model=name,fold=fold,halo=halo,sigma=scope,**dict(zip(keys,map(nullable,vals)))))
        fields(name,profiles_,signed)
        for i,example in cases_data.items():
            example[name] = p[i].copy()
    for case in cases:
        plots.extend(figures.maps(figdir/'predictions',case,cases_data[case['index']],state['smoke']))
    return history,marker


def profile_rows(profiles,geometry):
    rows = []
    for name,data in profiles.items():
        absolute,relative = [np.concatenate(v) for v in zip(*data)]
        for j,sigma in enumerate(SIGMAS):
            for k,radius in enumerate(geometry.centers):
                row = dict(model=name,sigma=sigma,radius_px=float(radius),n_halos=len(absolute),
                           density=float(absolute[:,j,k].mean()), change_pp=float(relative[:,j,k].mean()))
                if name=='truth':
                    for a,key in ((absolute,'density'),(relative,'change_pp')):
                        row[f'{key}_q25'],row[f'{key}_q75'] = map(float,np.quantile(a[:,j,k],[.25,.75]))
                rows.append(row)
    return rows


def response_rows(data):
    result = []
    for model,a in data.items():
        for k,observable in enumerate(RESPONSES):
            for j,sigma in enumerate(SIGMAS):
                v = a[:,j,k]
                finite = np.isfinite(v)
                result.append(dict(model=model,sigma=sigma,observable=observable,n_halos=int(finite.sum()),
                                   mean_response_pp=float(v[finite].mean()) if finite.any() else None))
    return result


def supplementary(out,state,source,groups):
    coeff, norms, alignment, histories, reuse_notes = [],[],[],[],[]
    for f in range(5):
        root,fold = fold_root(out,f),fold_state(state,f)
        stats,_,scales = statistics(source,root,fold,groups[f]['fit'])
        for m in state['tasks']:
            normalized = scales if m in state['config']['objectives'] else [1.]*5
            for i,term in enumerate(TERMS):
                coeff.append(dict(fold=f,model=m,loss_name=term,nominal_weight=state['nominal'][m][i],
                                  global_factor=state['global_factors'][m],effective_weight=state['effective'][m][i],
                                  normalization_scale=normalized[i],fold_p4_scale=scales[i],
                                  effective_raw_coefficient=state['effective'][m][i]*normalized[i],
                                  fit_partition_sha256=fold['row_sha256']['fit'],p4_raw_reference=stats['loss_reference'][i]))
            entry = training_result(root,fold,m)
            folder = root/'training'/m/'result'
            archive = root/'training'/m
            if entry['reused']:
                p = Path(entry['history'])
                if digest(p)!=entry['history_sha256']:
                    raise ValueError('Reused training history changed')
                diag_hashes = entry['provenance'].get('diagnostic_sha256',{})
                archive = Path(state['source_paths']['legacy'])/'training'/m
                if entry['provenance'].get('diagnostic_unavailable'):
                    reuse_notes.append(dict(model=m,fold=f,reason=entry['provenance']['diagnostic_unavailable']))
            else:
                p = folder/entry['history']
                diag_hashes = entry['diagnostic_sha256']
            for row in read_json(p):
                for term in TERMS:
                    histories.append(dict(model=m,fold=f,epoch=row['epoch'],loss_name=term,raw=row['raw_terms'][term],
                                          weighted=row['weighted_terms'][term],objective_share=row['objective_shares'][term]))
            for e,sha in diag_hashes.items():
                path = archive/'diagnostics'/f'epoch-{int(e):02d}.json'
                if digest(path)!=sha:
                    raise ValueError('Frozen gradient diagnostics changed')
                item = read_json(path)
                if entry['reused']:
                    event = item['event']
                    for row in event['norms']:
                        i = TERMS.index(row['loss_name'])
                        norms.append(dict(row,fold=f,nominal_weight=state['nominal'][m][i],global_factor=1.,
                                          effective_weight=state['effective'][m][i],
                                          effective_raw_coefficient=state['effective'][m][i]*row['normalization_scale'],
                                          normalized_loss=row['raw_loss']*row['normalization_scale']))
                    for row in event['alignment']:
                        alignment.append(dict(protocol_id=row['protocol_id'],fold=f,model_id=m,epoch=row['epoch'],
                                          parameter_group=row['parameter_group'],left=TERMS[0],right=row['physical_loss_name'],
                                          cosine=row['cosine_similarity_with_log_mae'],
                                          total_gradient_l2=row['total_weighted_gradient_l2'],
                                          diagnostic_row_hash=row['diagnostic_row_hash']))
                else:
                    norms.extend(item['record']['norms'])
                    alignment.extend(item['record']['alignment'])
    return coeff,norms,alignment,histories,reuse_notes


def table(rows,columns,best=False):
    if not rows:
        return '<p>No verified rows available.</p>'
    header = ''.join(f'<th>{escape((LABELS[METRICS.index(k)] + (" ↑" if k==METRICS[3] else " ↓")) if k in METRICS else k)}</th>'
                     for k in columns)
    targets = {}
    if best:
        for k in METRICS:
            candidates = [r[k] for r in rows if k in r and r[k] is not None]
            if candidates:
                targets[k] = (max if k==METRICS[3] else min)(candidates)
    def cell(r,k):
        value = r.get(k)
        if value is None:
            return 'N/A'
        if isinstance(value,float):
            count = 4 if k in (METRICS[0],METRICS[3],METRICS[4]) else 3
            txt = f'{value:.{count}f}'
            content = f'<span title="{r[k+"_n"]} defined halos">{txt}</span>' if k+'_n' in r else txt
            return f'<strong>{content}</strong>' if targets.get(k)==value else content
        return escape(figures.label(value) if k in ('model','reference') else str(value))
    return ('<div class="table"><table><thead><tr>'+header+'</tr></thead><tbody>'+
            ''.join('<tr>'+''.join(f'<td>{cell(r,k)}</td>' for k in columns)+'</tr>' for r in rows)+
            '</tbody></table></div>')


def image(path):
    base = path.with_suffix('').as_posix()
    return f'<figure><a href="{base}.pdf">PDF</a><img loading="lazy" src="{base}.png" alt="{escape(path.stem)}"></figure>'


def render(tmp,state,tables,plots,history):
    def galleries(dir_):
        return ''.join(image(p.relative_to(tmp)) for p in sorted((tmp/'figures'/dir_).glob('*.png')))
    order = ('model',*METRICS)
    overall, sections = tables['overall'],tables['per_cross_section']
    predictions = []
    for f in range(5):
        predictions.append(f'<details><summary>Outer fold {f}</summary>')
        for category in ('low','median','high'):
            predictions.append(f'<details><summary>{category.title()} CDM mass rank</summary>')
            for sigma in SIGMAS:
                predictions.append(f'<details><summary>SIDM {sigma} cm²/g</summary>')
                predictions.extend(f'<h4>{escape(v["group"])}</h4>'+image(Path(f'figures/predictions/{v["stem"]}.png'))
                                   for v in plots if (v['fold'],v['mass_category'],v['sigma'])==(f,category,sigma))
                predictions.append('</details>')
            predictions.append('</details>')
        predictions.append('</details>')
    unavailable = [dict(fold=f,model=m,status=d.get('reason','Compatible')) for f,models in enumerate(history)
                   for m,d in models.items() if not d['available']]
    historical = (table(unavailable,('fold','model','status'))+
                  table(tables['historical_context'],('fold',*order))) if unavailable else '<p>All five archived comparators verified.</p>'
    parts = [
        ('Experiment summary and completion status',
         f'<p>Complete development cross-validation. Five folds, 21 trained configurations and {overall[0]["n_halos"]} evaluated snapshot halos per primary model.</p>'
         '<p>Architecture comparisons use the matched U-Net. Spatial forecasts use the final epoch. '
         'The standalone radial expert uses its monitoring-selected minimum ratio MSE checkpoint.</p>'),
        ('Overall core benchmark table',table(overall,order,True)+
         '<p>Arrows show metric direction. Hover over a metric value for its defined halo count. N/A denotes an undefined value.</p>'),
        ('Cross-section-specific benchmark tables',''.join(f'<h3>SIDM {s} cm²/g</h3>'+
         table([r for r in sections if r['sigma']==s],order,True) for s in SIGMAS)),
        ('Prediction comparison maps',''.join(predictions)),
        ('Absolute and relative density profiles',galleries('profiles')),
        ('Physical response versus cross-section',galleries('responses')+
         '<details><summary>Paired physical response contrasts</summary>'+
         table(tables['physical_response_contrasts'],('model','observable','from_sigma','to_sigma','contrast_pp','n_paired_halos'))+'</details>'),
        ('TV coefficient sweep',table(tables['tv_ablation'],('nominal_tv',*order),True)+image(Path('figures/ablation/tv.png'))),
        ('Reconstruction–physics balance sweep',table(tables['balance_ablation'],('nominal_log','global_factor',*order),True)+
         image(Path('figures/ablation/balance.png'))),
        ('Individual loss contribution comparison',table(tables['individual_loss_ablation'],
         (*order,'total_mass_error_pp','high_frequency_mae_dex'),True)),
        ('Multi-objective comparison',table(tables['multi_objective_ablation'],order,True)+
         image(Path('figures/ablation/multi.png'))+image(Path('figures/ablation/tradeoff.png'))),
        ('Per-fold results and paired uncertainty',''.join(f'<h3>Fold {f}</h3>'+
         table([r for r in tables['per_fold'] if r['fold']==f],order,True) for f in range(5))+
         '<p>Intervals use 1,000 paired halo resamples and are conditional on the fitted models and development cohort. '
         'They do not capture training-seed variability or unknown cross-snapshot dependence.</p>'+
         '<details><summary>Paired differences and 95% intervals</summary>'+
         table(tables['paired_comparisons'],('group','model','reference','sigma','metric','difference','ci_low','ci_high','n_paired_halos'))+'</details>'),
        ('Supplementary diagnostics',
         '<p>Nominal coefficients are fixed inputs. Effective coefficients apply the global factor, and effective raw-loss coefficients '
         'also apply the fold P4 reference scales. Objective-value shares and observed gradient norms describe different quantities.</p>'+
         galleries('supplementary')+
         '<details><summary>Fold-specific coefficients</summary>'+
         table(tables['loss_coefficients'],('fold','model','loss_name','nominal_weight','global_factor','effective_weight',
         'normalization_scale','effective_raw_coefficient'))+'</details>'),
        ('Experimental provenance and limitations',
         '<p>The benchmark requires all three projections for each channel-level halo metric and all three channels for an overall '
         'halo metric. Unified scores are recomputed from the aligned predictions. Historical Stage 5 tables used finite-value averages. '
         'Enclosed fractions and windowed power describe projected two-dimensional maps.</p><h3>Historical archive context</h3>'+
         historical+'<p><a href="provenance.json">Provenance and checkpoint reuse decisions</a></p>'+
         '<p>'+' · '.join(f'<a href="{p.name}">{p.name}</a>' for p in sorted(tmp.glob('*.csv')))+'</p>'),
    ]
    status = '<p class="smoke">Development smoke test · reduced cohort and one epoch</p>' if state['smoke'] else ''
    (tmp/'index.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><title>Stage 6 Final CV</title>
<style>body{font:16px system-ui,sans-serif;margin:2rem auto;max-width:1420px;padding:0 1rem;color:#192837}
h2{margin-top:2.5rem;border-top:1px solid #dce5ed;padding-top:.8rem}.table{overflow:auto}table{border-collapse:collapse;width:100%}
td,th{text-align:right;padding:.35rem .45rem;border-bottom:1px solid #dae2e9}td:first-child,th:first-child{text-align:left}
th{font-size:.85rem}img{display:block;width:100%;height:auto}figure{margin:1rem 0}details{padding:.4rem .7rem}
summary{cursor:pointer}.smoke{background:#f8efd7;padding:.6rem}a{color:#135284}</style>
<h1>Stage 6 Final CV</h1>'''+status+''.join(f'<section><h2>{h}</h2>{s}</section>' for h,s in parts)+'</html>',encoding='utf-8')


def report(source,out,state,groups):
    dest = out/'report'
    with locked(out/'report.lock'):
        if dest.exists():
            return verify_receipt(dest,state)
        per_halo, cases, plots, history, markers = [],[],[],[],[]
        profiles_, response_ = defaultdict(list),defaultdict(list)
        with publish_directory(dest) as tmp:
            figdir = tmp/'figures'
            with (tmp/'per_map.csv').open('w',newline='',encoding='utf-8-sig') as f:
                per_map = csv.writer(f)
                per_map.writerow(MAP_COLUMNS)
                for fold in range(5):
                    info, marker = score_fold(source,fold_root(out,fold),fold_state(state,fold),groups[fold],
                                             per_map,per_halo,profiles_,response_,cases,plots,figdir)
                    history.append(info)
                    markers.append(marker)
            coverage = set(int(r) for fold in state['folds'] for r in fold['outer'])
            if len(coverage) != (sum(len(g['outer']) for g in groups) if state['smoke'] else 2502):
                raise ValueError('OOF coverage has duplicate or missing development projections')
            expected = {str(h) for g in groups for h in source.meta['halo'][g['outer']]}
            if not state['smoke'] and len(expected)!=834:
                raise ValueError('Expected 834 distinct snapshot halos')
            index, fold_index = defaultdict(dict),defaultdict(list)
            for row in per_halo:
                key = row['model'],row['sigma']
                if row['halo'] in index[key]:
                    raise ValueError('Duplicate snapshot halo in a primary model/scope')
                index[key][row['halo']] = row
                if row['sigma']=='all':
                    fold_index[row['fold'],row['model']].append(row)
            available = [n for n in HISTORICAL if all(h[n]['available'] for h in history)]
            primary = ('identity',*available,MATCHED,'p4',*(n for n in state['tasks'] if n!=MATCHED))
            if any(set(index[n,s])!=expected for n in primary for s in ('all',*SIGMAS)):
                raise ValueError('Incomplete halo coverage for a primary configuration')
            overall = [summarize(list(index[n,'all'].values()),dict(model=n)) for n in primary]
            cross = [summarize(list(index[n,s].values()),dict(model=n,sigma=s)) for s in SIGMAS for n in primary]
            by_fold = [summarize(fold_index[f,n],dict(model=n,fold=f)) for f in range(5) for n in primary]
            old_context = [summarize(fold_index[f,n],dict(model=n,fold=f)) for f in range(5)
                           for n in HISTORICAL if n not in primary and fold_index[f,n]]
            by_name = {r['model']:r for r in overall}

            def ablation(names):
                return [dict(by_name[n],nominal_tv=state['nominal'][n][2],nominal_log=state['nominal'][n][0],
                             global_factor=state['global_factors'][n]) for n in names]

            exact_profiles = profile_rows({k:v for k,v in profiles_.items() if k in (*primary,'cdm','truth')},source.geometry)
            signed = {k:np.concatenate(v) for k,v in response_.items() if k in (*primary,'truth')}
            response = response_rows(signed)
            coeff,norms,align,histories,notes = supplementary(out,state,source,groups)
            tables = dict(overall=overall,per_cross_section=cross,per_fold=by_fold,per_halo=per_halo,
                          tv_ablation=ablation(TV),balance_ablation=ablation(BALANCE),
                          individual_loss_ablation=ablation(INDIVIDUAL),multi_objective_ablation=ablation(MULTI),
                          loss_coefficients=coeff,profiles=exact_profiles,physical_responses=response,
                          physical_response_contrasts=response_contrasts(signed),paired_comparisons=paired(index),
                          examples=cases,historical_context=old_context,gradient_norms=norms,
                          gradient_alignment=align,training_history=histories)
            for name,rows in tables.items():
                if rows:
                    write_csv(tmp/f'{name}.csv',rows)
            colors = figures.palette(('cdm','truth',*primary))
            figures.profiles(figdir/'profiles',exact_profiles,colors,state['smoke'])
            figures.responses(figdir/'responses',response,colors,state['smoke'])
            figures.ablations(figdir/'ablation',overall,by_fold,state,colors)
            figures.gradient_summary(figdir/'supplementary',norms,state['smoke'])
            maps = sorted((figdir/'predictions').glob('*'))
            if len(plots)!=270 or len(maps)!=540 or len({r['stem'] for r in plots})!=270:
                raise ValueError('Expected all 270 distinct comparison figures in PNG and PDF')
            reuse = read_json(fold_root(out,0)/'reuse/weights.json')
            write_json(tmp/'provenance.json',dict(plan=state,forecast_receipts=markers,historical=history,
                       checkpoint_reuse=reuse,new_fits=105-sum(e['eligible'] for e in reuse.values()),
                       gradient_unavailable=notes,primary_models=list(primary),map_figure_count=len(plots)))
            render(tmp,state,tables,plots,history)
            return receipt(tmp,state,sorted(str(p.relative_to(tmp)) for p in tmp.rglob('*') if p.is_file()),
                           trained_configurations=21,folds=5,figures=len(plots),heldout_scored=False)
