"""Pool matched projections and publish the frozen benchmark without fitting."""
import csv
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import scipy

from ..io import SIGMAS, digest, read_json, write_csv, write_json
from ..pipeline import fingerprint
from ..stage4 import locked, publish_directory
from ..stage6.final_cv.protocol import BALANCE, INDIVIDUAL, MULTI, TV, OLD
from .archives import Audit, eligibility, protocol_label
from .metrics import (ADJACENT, METRICS, SCORE_KEYS, SPATIAL, Bootstrap, Evaluation, reduce_halos)
from .selection import select

HERE = Path(__file__).resolve().parent
CONFIG = HERE.parents[1]/'configs/dm_final_benchmark_v1.json'
ARCHITECTURE = ('matched-unet','p4','radial-expert','padt-fixed','padt-adaptive','padt-radial')
STANDARD = ('identity','gaussian','rf','cnn','unet')
CROSS_KEYS = tuple(f'{k}_sidm{s}' for s in SIGMAS for k in SPATIAL)
COLUMNS = (*SCORE_KEYS,*CROSS_KEYS)
CONTRASTS = ('0.3 minus 0.1','1.0 minus 0.3')
REQUIRED = ('benchmark_spec.json','archive_audit.json','per_projection.csv','per_halo.csv',
            'overall_benchmark.csv','per_cross_section.csv','per_fold.csv','per_redshift.csv',
            'architecture_ablation.csv','loss_ablation.csv','central_responses.csv','central_contrasts.csv',
            'radial_profiles.csv','paired_comparisons.csv','pareto_frontier.csv','selection_candidates.csv',
            'selection_sensitivity.csv','selected_models.json','report/index.html')


def representative(audit):
    mass = []
    for group in audit.groups:
        idx = group['outer']
        meta = audit.meta
        x = audit.source.maps[idx,0]
        h = meta['halo'][idx].astype(str)
        sums = x.sum((-2,-1),dtype=np.float64)
        for halo in np.unique(h):
            local = np.flatnonzero(h==halo)
            zero, = local[meta['projection'][idx[local]]==0]
            pos = int(idx[zero])
            mass.append((float(sums[local].mean()),halo,pos,int(zero)))
    ranked = sorted(mass)
    index = len(ranked)//2
    proxy,halo,pos,local = ranked[index]
    return dict(halo=halo,rank_zero_based=index,row=int(audit.meta['row'][pos]),projection=0,
                fold=int(audit.meta['fold'][pos]),sigma=1.,cdm_mass_proxy=proxy),local


def readings(audit, tmp, gaussian):
    example,position = representative(audit)
    data,profiles,cores = defaultdict(list),defaultdict(list),defaultdict(list)
    pictures = {}
    halo_ids, strata = [],[]
    with (tmp/'per_projection.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('model','fold','row','halo','projection','redshift',*COLUMNS))
        for fold,g in enumerate(audit.groups):
            idx,meta = g['outer'],audit.meta
            h,vs,z = meta['halo'][idx].astype(str),meta['projection'][idx],meta['redshift'][idx]
            x,y = audit.source.maps[idx,0],audit.source.maps[idx,1:]
            measure = Evaluation(x,y,audit.source.geometry,gaussian)
            def pool(values):
                return reduce_halos(values,h,vs)[1]
            key,rs = reduce_halos(z,h,vs)
            if any(np.ptp(z[h==name])>0 for name in key):
                raise ValueError('A snapshot halo spans redshift strata')
            halo_ids.extend(key.tolist())
            strata.extend((fold,float(v)) for v in rs)
            profiles['truth'].append(pool(measure.radial(measure.truth_profile)))
            cores['truth'].append(pool(measure.truth_core))
            is_example = fold==example['fold']
            if is_example:
                pictures.update(cdm=x[position].copy(),truth=y[position,2].copy())
            for name,p in audit.predictions(fold):
                overall,cross,central,radial = measure.compare(p)
                values = np.concatenate((overall,cross.reshape(len(idx),-1)),axis=1)
                for i,row in enumerate(idx):
                    writer.writerow((name,fold,int(meta['row'][row]),h[i],int(vs[i]),float(z[i]),*values[i]))
                data[name].append(pool(values))
                profiles[name].append(pool(radial))
                cores[name].append(pool(central))
                if is_example:
                    pictures[name] = p[position,2].copy()
            print(f'Verified and scored outer fold {fold} ({len(idx)} projections)',flush=True)
    order = np.argsort(halo_ids)
    if not np.array_equal(np.asarray(halo_ids)[order],audit.halos):
        raise ValueError('Scored halo order or coverage differs from the audit')
    def aligned(source):
        result = {}
        for model,parts in source.items():
            pile = np.concatenate(parts,axis=0)
            if len(parts)!=5 or len(pile)!=len(halo_ids) or not np.isfinite(pile).all():
                raise ValueError(f'Incomplete or invalid full OOF cohort for {model}')
            result[model] = pile[order]
        return result
    return aligned(data),aligned(profiles),aligned(cores),np.asarray(strata)[order],example,pictures


def describe(name, vals, columns, smoke, **where):
    return dict(model=name,**where,training_protocol=protocol_label(name,smoke),n_halos=len(vals),
                **{k:float(v) for k,v in zip(columns,vals.mean(axis=0))})


def summaries(data, strata, halos, smoke):
    scopes,by_slice,by_fold,by_z,per_halo = [],[],[],[],[]
    for name,values in data.items():
        scopes.append(describe(name,values[:,:len(SCORE_KEYS)],SCORE_KEYS,smoke))
        for j,sigma in enumerate(SIGMAS):
            k = len(SCORE_KEYS)+j*len(SPATIAL)
            by_slice.append(describe(name,values[:,k:k+len(SPATIAL)],SPATIAL,smoke,sigma=sigma))
        for f in range(5):
            by_fold.append(describe(name,values[strata[:,0]==f,:len(SCORE_KEYS)],SCORE_KEYS,smoke,fold=f))
        for z in np.unique(strata[:,1]):
            by_z.append(describe(name,values[strata[:,1]==z,:len(SCORE_KEYS)],SCORE_KEYS,smoke,redshift=float(z)))
        for halo,(fold,z),row in zip(halos,strata,values):
            per_halo.append(dict(model=name,halo=halo,fold=int(fold),redshift=float(z),n_projections=3,
                                 **{k:float(v) for k,v in zip(COLUMNS,row)}))
    return dict(overall_benchmark=scopes,per_cross_section=by_slice,per_fold=by_fold,
                per_redshift=by_z,per_halo=per_halo)


def comparisons(data, boot):
    plans = defaultdict(list)
    for name in data:
        if name!='matched-unet':
            plans[name,'matched-unet'].append('matched_reference')
    for name in STANDARD:
        if name in data and name!='identity':
            plans[name,'identity'].append('standard_reconstruction')
    for name,ref in (('radial-expert','p4'),('padt-fixed','matched-unet'),('padt-adaptive','padt-fixed'),
                     ('padt-radial','padt-adaptive')):
        plans[name,ref].append('architecture')
    for group,ref,names in (('tv','padt-radial',TV),('balance','padt-tv-low',BALANCE),
                            ('individual','padt-tv-low',INDIVIDUAL),('multi','padt-multi-reconstruction',MULTI)):
        for name in names:
            if name!=ref:
                plans[name,ref].append(group)
    records = []
    for (model,reference),groups in plans.items():
        y = data[model]-data[reference]
        center,lo,hi = boot.interval(y)
        keys = [*SCORE_KEYS,*np.tile(SPATIAL,len(SIGMAS))]
        scopes = ['overall']*len(SCORE_KEYS)+[s for s in SIGMAS for _ in SPATIAL]
        records.extend(dict(model=model,reference=reference,comparisons='; '.join(groups),sigma=scope,metric=k,
                            difference=float(mean),ci_low=float(l),ci_high=float(h),n_paired_halos=len(y))
                       for k,scope,mean,l,h in zip(keys,scopes,center,lo,hi))
    return records


def physical_output(profiles,cores,geometry,boot):
    radial, central, contrast = [],[],[]
    for model,values in profiles.items():
        avg,lo,hi = boot.interval(values)
        for j,sigma in enumerate(SIGMAS):
            radial.extend(dict(model=model,sigma=sigma,radius_px=float(r),mean_response_pp=float(avg[j,k]),
                               ci_low_pp=float(lo[j,k]),ci_high_pp=float(hi[j,k]),n_halos=len(values))
                          for k,r in enumerate(geometry.centers))
    for model,values in cores.items():
        avg,lo,hi = boot.interval(values)
        for j,sigma in enumerate(SIGMAS):
            central.append(dict(model=model,sigma=sigma,mean_central_reduction_pp=float(avg[j]),
                                ci_low_pp=float(lo[j]),ci_high_pp=float(hi[j]),n_halos=len(values)))
        avg,lo,hi = boot.interval(np.diff(values,axis=1))
        contrast.extend(dict(model=model,contrast=name,mean_contrast_pp=float(avg[i]),
                             ci_low_pp=float(lo[i]),ci_high_pp=float(hi[i]),n_halos=len(values))
                        for i,name in enumerate(CONTRASTS))
    return radial,central,contrast


def group_name(name):
    if name in OLD:
        return 'A · Existing v2.1'
    if name in INDIVIDUAL:
        return 'D · Individual contributions'
    if name in TV:
        return 'B · TV sweep'
    if name in BALANCE:
        return 'C · Reconstruction–physics balance'
    return 'E · Multi-objective'


def publish_scores(tmp, audit, spec):
    from .report import render

    data,profiles,cores,strata,example,maps = readings(audit,tmp,spec['gaussian'])
    boot = Bootstrap(len(audit.halos),spec['bootstrap'])
    tables = summaries(data,strata,audit.halos,audit.smoke)
    paired = comparisons(data,boot)
    overall = {r['model']:{k:r[k] for k in METRICS} for r in tables['overall_benchmark']}
    upper = {r['model']:r['ci_high'] for r in paired
             if r['reference']=='matched-unet' and r['metric']==METRICS[3] and r['sigma']=='overall'}
    elig = eligibility(data,audit.smoke)
    chosen,candidates = select(overall,elig,upper,spec)
    chosen.update(scope='development_smoke' if audit.smoke else 'development_oof',
                  reference_final_cv=audit.state['protocol_id'])
    primary = {r['model']:r for r in candidates if r['tolerance']==spec['primary_reconstruction_tolerance']}
    details = {r['model']:r for r in tables['overall_benchmark']}
    tables['architecture_ablation'] = [details[n] for n in ARCHITECTURE]
    tables['loss_ablation'] = [dict(**details[n],experiment_group=group_name(n),
                                    nominal_coefficients=json.dumps(audit.state['nominal'][n]),
                                    effective_coefficients=json.dumps(audit.state['effective'][n]),
                                    global_factor=audit.state['global_factors'][n],
                                    primary_eligible=primary[n]['eligible'],pareto_status=primary[n]['pareto_status'])
                               for n in audit.state['tasks'] if n.startswith('padt-')]
    tables['radial_profiles'],tables['central_responses'],tables['central_contrasts'] =         physical_output(profiles,cores,audit.source.geometry,boot)
    tables['paired_comparisons'] = paired
    def flatten(r):
        return dict(r,reasons='; '.join(r['reasons']),dominated_by='; '.join(r['dominated_by']))
    tables['selection_sensitivity'] = [flatten(r) for r in candidates if r['model'].startswith('padt-')]
    tables['selection_candidates'] = [dict(flatten(v),reconstruction_eligible=elig[n]['eligible'],
                                           reconstruction_reasons='; '.join(elig[n]['reasons']))
                                      for n,v in primary.items()]
    # Always publish a header for the valid empty-frontier outcome.
    frontier_fields = ('model','tolerance',*METRICS,'pareto_status')
    with (tmp/'pareto_frontier.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=frontier_fields,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(r for r in candidates if r['pareto_status']=='frontier')
    for key,rows in tables.items():
        write_csv(tmp/f'{key}.csv',rows)
    write_json(tmp/'archive_audit.json',audit.summary)
    write_json(tmp/'selected_models.json',chosen)
    render(tmp,tables,chosen,example,maps,audit.summary)
    return chosen,example


def run(cache, cv, final_cv, out, smoke=False, historical=None, archive_root=None):
    sources = [p for p in (cache,cv,final_cv,historical,archive_root) if p is not None]
    output = out.resolve()
    if any(output.is_relative_to(p.resolve()) or p.resolve().is_relative_to(output) for p in sources):
        raise ValueError('Use an independent benchmark output outside all source artifacts')
    cfg = read_json(CONFIG)
    if cfg['source_experiment']!='stage6_final_cv_v1' or cfg['heldout_scored'] or cfg['training']:
        raise ValueError('Unexpected frozen benchmark configuration')
    audit = Audit(final_cv,cv,cache,smoke,historical,archive_root)
    spec = dict(**cfg,mode='development_smoke' if smoke else 'development_oof',
                config_sha256=digest(CONFIG),sources={p.name:digest(p) for p in sorted(HERE.glob('*.py'))},
                final_cv_protocol=audit.state['protocol_id'],cohort_sha256=audit.summary['cohort_sha256'],
                final_cv_report_receipt_sha256=audit.summary['final_cv_report_receipt_sha256'],
                optional_archive_hashes={n:[f['archive_sha256'] for f in entries] for n,entries in audit.optional.items()},
                optional_audit_sha256=fingerprint(audit.summary['optional']),
                metric_definitions=dict(zip(METRICS,(
                    'Mean absolute log10 prediction minus log10 truth using the existing evaluator.',
                    'Mean absolute Gaussian-filtered log10 residual with float64 spatial accumulation.',
                    'Mean absolute complementary high-pass log10 residual with float64 spatial accumulation.',
                    'Mean absolute predicted versus true CDM-relative annular change over the existing 25 two-pixel bins.',
                    'Mean absolute error of the two adjacent signed central reductions (0.3−0.1, 1.0−0.3), computed '
                    'within each projection, in the r<2 pixel core.'))),
                runtime=dict(numpy=np.__version__,scipy=scipy.__version__),
                metrics={k:'dex' if k in METRICS[:3] else 'percentage points' for k in METRICS},
                aggregation='Matched three-projection means per snapshot halo; equal cross sections and equal halos; '
                            'central contrast is joint across outputs before averaging projections.')
    spec['protocol_id'] = fingerprint(spec)
    marker = out/'completion.json'
    with locked(out.parent/f'.{out.name}.lock'):
        if out.exists():
            done = read_json(marker)
            if (done['protocol_id']!=spec['protocol_id'] or not set(REQUIRED)<=done['artifacts'].keys()
                    or any(digest(out/name)!=sha for name,sha in done['artifacts'].items())):
                raise ValueError('Existing output differs from the frozen benchmark or was modified')
            return read_json(out/'selected_models.json')
        with publish_directory(out) as tmp:
            write_json(tmp/'benchmark_spec.json',spec)
            selection,example = publish_scores(tmp,audit,spec)
            names = sorted(str(p.relative_to(tmp)) for p in tmp.rglob('*') if p.is_file())
            if not set(REQUIRED)<=set(names) or len([k for k in names if k.startswith('report/figures/')])!=6:
                raise ValueError('Required benchmark tables or exactly three figure pairs are missing')
            write_json(tmp/'completion.json',dict(protocol_id=spec['protocol_id'],heldout_scored=False,training=False,
                smoke=smoke,representative_example=example,artifacts={n:digest(tmp/n) for n in names}))
            return selection
