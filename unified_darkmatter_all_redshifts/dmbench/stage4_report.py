"""Aggregate saved Stage 4 forecasts and build the development report."""
from collections import defaultdict
from pathlib import Path
import shutil

import numpy as np

from .data import partitions
from .geometry import Geometry
from .io import digest, read_json, write_csv, write_json
from .neural import load, predict
from .stage4 import (Job, final_success, job_matrix, locked, publish_directory, scoring)
from .stage4_plots import (Report, components_figure, density_detail, find_crops, magnified,
                           map_atlas, peak_overlay, quantitative, scale_recovery)
from .stage4_preflight import Archives, BETAS, control_name, detail_controls, read_csv, score_archive
from .structure_metrics import PRIMARY, StructureEvaluator, halo_metrics, high_pass, means, paired

SIGMAS = (.1,.3,1.)
POLICY = 'structure'
DISPLAY = ('peak_precision','peak_recall','peak_f1','hf_mae','hf_corr','structure_skill')


def example_selection(rows):
    rows = list(rows)
    for row in rows:
        if int(row['fold']) not in range(5):
            raise ValueError('Example selection may only use development forecasts')
    cases = []
    for sigma in SIGMAS:
        group = sorted((r for r in rows if float(r['sigma'])==sigma),
                       key=lambda r:(float(r['log10_mae']),int(r['row'])))
        if not group:
            raise ValueError(f'Missing samples for cross-section {sigma:g}')
        for label,q in (('low',.1),('median',.5),('high',.9)):
            item = group[round(q*(len(group)-1))]
            cases.append(dict(quantile=label,sigma=sigma,fold=int(item['fold']),row=int(item['row']),
                              log10_mae=float(item['log10_mae'])))
    return cases


def loaded(out, job, policy, rows):
    folder = job.output(out)
    marker = read_json(folder/'complete.json')
    if marker['validation_rows']!=rows.tolist():
        raise ValueError('Expected exact original validation rows for Stage 4 forecasts')
    with np.load(folder/f'{policy}_predictions.npz',allow_pickle=False) as data:
        if not np.array_equal(data['row'],rows):
            raise ValueError('Forecast array row order differs from the validation split')
        prediction = data['prediction']
    return prediction


def score_jobs(out, state, maps, meta, jobs):
    by_fold = defaultdict(list)
    costs = []
    for job in jobs:
        if not job.complete(out):
            raise ValueError(f'Incomplete forecast for {job}')
        by_fold[job.fold].append(job)
    for fold, group in sorted(by_fold.items()):
        _, va = partitions(meta,fold)
        md = {k:v[va] for k,v in meta.items()}
        x,y = maps[va,0],maps[va,1:]
        evaluator = StructureEvaluator(x,y,Geometry(x.shape[-2:]),full=True)
        for job in group:
            marker = read_json(job.output(out)/'complete.json')
            scores = Path(out)/'scoring'/f'seed{job.seed}'/f'fold{fold}'/job.variant
            for policy,info in marker['checkpoints'].items():
                costs.append(dict(model=job.variant,fold=fold,seed=job.seed,policy=policy,
                    best_epoch=info['epoch'],inference_seconds=info['inference_seconds'],
                    config_hash=marker['config_hash'], **{k:v for k,v in marker['costs'].items()
                        if k not in ('transform','kind','seed','family','best_epoch')}))
            for policy in (*marker['checkpoints'],'epoch80'):
                dest = scores/policy
                with locked(scores/f'{policy}.lock'):
                    if not (dest/'complete.json').is_file():
                        with publish_directory(dest) as partial:
                            p = loaded(out,job,policy,md['row'])
                            score_archive(evaluator,p,md,job.variant,fold,partial,policy=policy)
                            write_json(partial/'complete.json', dict(protocol_id=state['protocol_id'],
                                       prediction_hash=digest(job.output(out)/f'{policy}_predictions.npz')))
    return costs


def numeric(raw):
    identifiers = {'model','policy','halo'}
    return {k:(v if k in identifiers else (float(v) if v else None)) for k,v in raw.items()}


def indexed_paths(out, seed=433, include_baselines=True):
    p = Path(out)
    groups = defaultdict(list)
    if include_baselines:
        for path in sorted((p/'preflight/metrics').glob('fold*/*/per_map.csv')):
            groups[path.parent.name,'standard'].append(path)
    for path in sorted((p/'scoring'/f'seed{seed}').glob('fold*/*/*/per_map.csv')):
        model,policy = path.parent.parent.name,path.parent.name
        groups[model,policy].append(path)
    return groups


def collected(groups):
    summary, folds, sensitivity, per_halo, spectra = [], [], [], {}, {}
    for (model,policy), paths in sorted(groups.items()):
        md = dict(model=model,policy=policy)
        by_fold, by_sigma, by_setting, fold_spectrum = {},defaultdict(list),defaultdict(list),defaultdict(list)
        for path in paths:
            rows = [numeric(r) for r in read_csv(path)]
            primary = [r for r in rows if (r['threshold'],r['tolerance'])==PRIMARY]
            fold = int(primary[0]['fold'])
            by_fold[fold] = halo_metrics(primary)
            folds.append(dict(**md,fold=fold,halos=len(by_fold[fold]),**means(by_fold[fold])))
            for r in rows:
                if (r['threshold'],r['tolerance'])==PRIMARY:
                    by_sigma[r['sigma']].append(r)
                # Only save matching counts for the sensitivity grid.
                keys = ('halo','n_pred','n_true','n_matched','both_empty')
                by_setting[r['sigma'],r['threshold'],r['tolerance']].append({k:r[k] for k in keys})
            if policy!='epoch80':
                for r in read_csv(path.with_name('spectra.csv')):
                    if r['power_ratio']:
                        fold_spectrum[r['field'],float(r['frequency_low'])].append(float(r['power_ratio']))
        for field in ('density','correction'):
            spectra[model,policy,field] = sorted((f,float(np.mean(v))) for (k,f),v in fold_spectrum.items() if k==field)
        for scope,fs in [('all',sorted(by_fold)),('folds_1_to_4',sorted(set(by_fold)-{0}))]:
            if not fs:
                continue
            halos = {h:r for f in fs for h,r in by_fold[f].items()}
            if len(halos)!=sum(len(by_fold[f]) for f in fs):
                raise ValueError('A snapshot halo appears in multiple validation folds')
            summary.append(dict(**md,scope=scope,sigma='all',fold_count=len(fs),halos=len(halos),**means(halos)))
            per_halo[model,policy,scope,'all'] = halos
        for sigma,rows in sorted(by_sigma.items()):
            halos = halo_metrics(rows)
            summary.append(dict(**md,scope='cross_section',sigma=sigma,fold_count=len(by_fold),
                                halos=len(halos),**means(halos)))
            per_halo[model,policy,'cross_section',sigma] = halos
        combined = defaultdict(list)
        for (sigma,threshold,tolerance),rows in sorted(by_setting.items()):
            combined[threshold,tolerance].extend(rows)
            halos = halo_metrics(rows)
            sensitivity.append(dict(**md,sigma=sigma,threshold=threshold,tolerance=tolerance,
                                    halos=len(halos),**means(halos)))
        for (threshold,tolerance), rows in sorted(combined.items()):
            halos = halo_metrics(rows)
            sensitivity.append(dict(**md,sigma='all',threshold=threshold,tolerance=tolerance,
                                    halos=len(halos),**means(halos)))
    return summary,folds,sensitivity,per_halo,spectra


def contrasts(data, reference_models, seeds=433):
    for (model,policy,scope,sigma),halos in data.items():
        if policy=='epoch80':
            continue
        for ref,ref_policy in reference_models:
            if (model,policy)==(ref,ref_policy):
                continue
            base = data.get((ref,ref_policy,scope,sigma))
            if not base:
                continue
            main_keys = (*DISPLAY,'log10_mae','pixel_mape_pct','radial_change_mae_pp','core_relative_mae_pp',
                         'hf_correction_full_s2_corr','correction_variance_ratio','corresponding_rate',
                         'unmatched_sidm_rate','unmatched_cdm_rate')
            for row in paired(halos,base,main_keys):
                yield dict(model=model,policy=policy,reference=ref,reference_policy=ref_policy,
                           scope=scope,sigma=sigma,seed=seeds,**row)


def full_decision(finalists, summary, fold_rows, gate):
    lookup = {(r['model'],r['policy']):r for r in summary if r['scope']=='all' and r['fold_count']==5}
    fold_map = defaultdict(dict)
    for row in fold_rows:
        fold_map[row['model'],row['policy']][row['fold']] = row
    if finalists and ('B0','log') not in lookup:
        raise ValueError('The architecture comparison requires a complete B0 control')
    anchor = lookup.get(('B0','log'),lookup.get(('Reference U-Net','standard')))
    checks = []
    for model in finalists:
        metrics = lookup.get((model,POLICY))
        result = (final_success(metrics,anchor,fold_map[model,POLICY],fold_map['B0','log']) if metrics else
                  dict(success=False,reason='No eligible structure checkpoint in at least one fold'))
        score = scoring(metrics,anchor) if metrics else None
        checks.append(dict(model=model,score=score,**result))
    eligible = sorted([r for r in checks if r['score'] is not None],
                      key=lambda r:(not r['success'],-r['score'],r['model']))
    controls = [(m,r) for (m,policy),r in lookup.items()
                if policy=='standard' and m in {control_name(v) for v in BETAS}]
    controls = [(m,scoring(r,anchor)) for m,r in controls] if anchor is not None else []
    controls = [(m,s) for m,s in controls if s is not None]
    control = min(controls,key=lambda r:(-r[1],r[0]))[0] if controls else control_name(0)
    winner = eligible[0] if eligible else None
    return dict(status='criterion_met' if winner and winner['success'] else 'no_variant_met_final_criteria',
                seed_candidate=winner['model'] if winner and winner['success'] else None,
                display_model=winner['model'] if winner else None, best_control=control,
                assessments=checks, f4_eligibility=gate, screening_fold=0, heldout_scored=False)


def case_data(out, maps, meta, archives, cases, decision):
    by_fold = {}
    for case in cases:
        fold,row,sigma = case['fold'],case['row'],case['sigma']
        if fold not in by_fold:
            _, va = partitions(meta,fold)
            ids = meta['row'][va]
            base,_ = archives.arrays(fold,ids)
            model = decision['display_model']
            if model:
                base[model] = loaded(out,Job(model,fold,433,80),POLICY,ids)
            beta = float(decision['best_control'].rsplit('=',1)[1])
            selected = next(p for label,p in detail_controls(maps[va,0],base['Reference U-Net'])
                            if label==control_name(beta))
            base[decision['best_control']] = selected
            by_fold[fold] = va,base
        va,base = by_fold[fold]
        k = SIGMAS.index(sigma)
        j = int(np.flatnonzero(meta['row'][va]==row)[0])
        yield case,maps[va[j],0],maps[va[j],k+1],{m:p[j,k] for m,p in base.items() if m!='Identity'}


def architecture_panels(out, maps, meta, cases, screening, finals, directory):
    fold0 = next((r for r in cases if r['fold']==0 and r['quantile']=='median'),None)
    if fold0 is None:
        fold0 = next((r for r in cases if r['fold']==0),None)
    if fold0 is None:
        rows = read_csv(Path(out)/'preflight/metrics/fold0/Reference U-Net/per_map.csv')
        fold0 = example_selection([r for r in rows if (float(r['threshold']),int(r['tolerance']))==PRIMARY])[1]
    selected = []
    comparisons = {(r['model'],r['policy']):r for r in screening}
    directory.mkdir(parents=True,exist_ok=True)
    for family in ('F3','F5'):
        ranked = [r for (m,policy),r in comparisons.items() if m.startswith(family)
                  and policy==POLICY and r['score']]
        if not ranked:
            ranked = [r for (m,policy),r in comparisons.items() if m.startswith(family) and policy=='log']
        if not ranked:
            continue
        finalist = next((m for m in finals if m.startswith(family)),None)
        best = (finalist if finalist else min(ranked,key=lambda r:(-float(r['score'] or '-inf'),r['model']))['model'])
        budget = 80 if finalist else 30
        job = Job(best,0,433,budget)
        marker = read_json(job.output(out)/'complete.json')
        policy = POLICY if POLICY in marker['checkpoints'] else 'log'
        checkpoint = job.output(out)/f'{policy}_checkpoint.pt'
        model,tx,saved = load(checkpoint)
        pos = int(np.flatnonzero(meta['row']==fold0['row'])[0])
        if meta['fold'][pos]!=0 or fold0['row'] not in marker['validation_rows']:
            raise ValueError('Architecture components must be from the same verified validation fold')
        k = SIGMAS.index(fold0['sigma'])
        x,y = maps[pos,0],maps[pos,k+1]
        geo = Geometry(x.shape)
        components = []
        forecast,_ = predict(model,x[None],tx,'log_ratio',geo,saved['config'],component_batches=components)
        head = {name: np.concatenate(components)[0,i,k]
                for i,name in enumerate(model.component_names)}
        truth = np.log10(y/x)
        detail = head['detail']*tx.std
        background = head['background']*tx.std
        if family=='F3':
            fine = high_pass(truth)
            fields = [('Predicted background',background),('True background',truth-fine),
                      ('Predicted detail',detail),('True detail',fine)]
        else:
            high = high_pass(np.log10(x))
            gate = head['gate']
            fields = [('CDM detail',high),('Gate',gate),('Gated CDM detail',gate*high),
                      ('Additional detail',detail),('Predicted SIDM detail',high_pass(np.log10(forecast[0,k]))),
                      ('True SIDM detail',high_pass(np.log10(y)))]
        np.savez_compressed(directory/f'{best}_components.npz',source_row=fold0['row'],sigma=fold0['sigma'],
                            epoch=marker['checkpoints'][policy]['epoch'],background_dex=background,
                            detail_dex=detail,**({'gate':head['gate']} if family=='F5' else {}))
        selected.append(dict(label=f'{best} ({budget}-epoch budget)\nrow {fold0["row"]}',fields=fields))
    return selected


def format_number(value, places=3):
    return '—' if value is None or value=='' else f'{float(value):.{places}f}'


def chosen_rows(summary):
    all_rows = [r for r in summary if r['scope']=='all' and r['fold_count']==5]
    return [r for r in all_rows if (
        (r['policy']=='standard' and (r['model']=='Reference U-Net' or r['model'].startswith('CDM detail')))
        or (r['model']=='B0' and r['policy']=='log') or (r['model']!='B0' and r['policy']==POLICY))]


def screening_findings(screening):
    entries = defaultdict(dict)
    for row in screening:
        entries[row['model']][row['policy']] = row
    if 'B0' not in entries:
        return 'Matched screening statistics are unavailable.'
    b0 = entries['B0']['log']
    statements = []
    for family in ('F1','F2','F3','F5'):
        candidates = [policies.get(POLICY) or policies.get('log') for model,policies in entries.items()
                      if model.startswith(family)]
        candidates = [r for r in candidates if r and r.get('score') not in (None,'')]
        if candidates:
            leader = max(candidates,key=lambda r: float(r['score']))
            f1 = float(leader['peak_f1'])-float(b0['peak_f1'])
            drop = 100*(1-float(leader['hf_mae'])/float(b0['hf_mae']))
            skill = float(leader['structure_skill'])-float(b0['structure_skill'])
            statements.append(f"{leader['model']} ({leader['policy']}): F1 {f1:+.3f}, "
                              f"HF MAE gain {drop:+.1f}%, skill {skill:+.3f}.")
    return 'Best scored screening result in each family versus B0. '+ ' '.join(statements)


def outcome(summary,decision):
    rows = {(r['model'],r['policy']):r for r in summary if r['scope']=='all' and r['fold_count']==5}
    model = decision['display_model']
    candidate = rows.get((model,POLICY))
    control = decision['best_control']
    control_row = rows.get((control,'standard'))
    if candidate is None or control_row is None:
        return 'The available complete five-fold rows describe the archived models and fixed controls.'
    delta_f1 = candidate['peak_f1']-control_row['peak_f1']
    delta_hf = candidate['hf_mae']-control_row['hf_mae']
    delta_skill = candidate['structure_skill']-control_row['structure_skill']
    return (f'{model} versus {control}: peak F1 {delta_f1:+.3f}, HF density MAE {delta_hf:+.4f} dex, '
            f'structure skill {delta_skill:+.3f}. Matched/unmatched SIDM recovery and unmatched-CDM '
            f'retention were {format_number(candidate.get("corresponding_rate"))}, '
            f'{format_number(candidate.get("unmatched_sidm_rate"))}, and '
            f'{format_number(candidate.get("unmatched_cdm_rate"))}, respectively.')


def build_pdf(dest, screening, summary, costs, correspondence, suppression, decision, overlay=None,
              synthetic=False):
    fig = dest/'figures'
    status = ('SYNTHETIC PIPELINE CHECK' if synthetic else
              ('FIVE-FOLD DEVELOPMENT EVALUATION' if decision['assessments'] else
               'DEVELOPMENT SCREENING AND CONTROLS'))
    report = Report(dest/'stage4_report.pdf',status)
    pooled = next(r for r in correspondence if r['scope']=='all')
    gate = decision['f4_eligibility']['measured']
    report.page('Learning small-scale SIDM structure')
    y = report.text(.868,'The benchmark U-Net substantially improved density-map reconstruction while '
                    'recovering about 9% of native correction variance. Stage 4 evaluates whether training changes '
                    'recover the locations and amplitudes of local density peaks on the same grouped development folds.')
    y = report.text(y,'The experiment uses 100 × 100 projections, three SIDM cross-sections and the original '
                    'four-rotation protocol. Primary peaks exceed 0.10 dex in H₂(log mass). Matching is '
                    'one-to-one within 2 pixels. A 100-draw angular null preserves each CDM peak radius.')
    if synthetic:
        y = report.text(y,'Synthetic fixture. Values demonstrate report rendering and do not estimate model performance.',bold=True)
    report.table(.425,.22,['Cross-section','CDM peaks','SIDM peaks','Match rate','Angular null','Median shift'],
                 [[str(r['sigma']),r['cdm_peaks'],r['sidm_peaks'],format_number(r['correspondence']),
                   format_number(r['chance_correspondence']),format_number(r['median_matched_displacement_px'],2)]
                  for r in correspondence if r['scope']!='redshift'])
    y = report.text(.39, f"F4 eligibility: 3 px minus exact match {format_number(100*gate['gain_over_zero'],2)} pp. "
                    f"3 px minus angular null {format_number(100*gate['gain_over_chance'],2)} pp. "
                    f"Nonzero displacement fraction {format_number(gate['matched_nonzero_fraction'])}. "
                    "The required margins are 15 pp, 10 pp and 0.25, respectively.")
    recover = ('corresponding_recovery','unmatched_sidm_recovery','unmatched_cdm_retention')
    y = report.text(y,'Reference recovery of corresponding and unmatched SIDM peaks, plus unmatched CDM retention, '
                    f"was {', '.join(format_number(pooled.get(k)) for k in recover)}, respectively.")
    if suppression:
        row = next((r for r in suppression if r['category']=='corresponding' and r['sigma']=='all'),{})
        report.text(y,f"At corresponding CDM peak locations, mean predicted and true corrections were "
                    f"{format_number(row.get('predicted_correction_dex'))} and "
                    f"{format_number(row.get('true_correction_dex'))} dex. A proximity match describes "
                    "local density peaks in projection. Physical subhalo identity remains unverified.")
    report.finish()

    report.page('Controlled learning mechanisms')
    y = report.text(.862,'B0 repeats the original U-Net. F1 blends pixel L1 and per-map normalized '
                    'weighted L1 equally, with target/CDM-positive contrast weights capped at 5, 10 or 20. '
                    'F2 adds per-cross-section normalized forward-gradient error, high-pass error, or both.')
    y = report.text(y,'The high-pass density-error loss equals H₂ of encoded correction error. F3 uses '
                    'an independent native-resolution path with background and detail correction heads. '
                    'F5 additionally gates CDM detail at g = 2 sigmoid(a), with identity at initialization. '
                    'Its supervision applies to the final correction, and F5c adds a weak penalty on |g − 1|.')
    y = report.text(y,'Each candidate shares B0’s optimizer, seed and 80-epoch cosine horizon. Screening '
                    'stops at epoch 30. The structure-aware checkpoint combines primary F1, HF density '
                    'correlation, relative HF MAE gain, and structure skill with weights .35, .25, .20, .20. '
                    'Log, radial and core errors must stay within 3%, 10% and 10% of B0.')
    ordered = defaultdict(dict)
    for r in screening:
        ordered[r['model']][r['policy']] = r
    display = [(m,p.get(POLICY) or p['log']) for m,p in ordered.items()]
    report.table(.13,.43,['Variant','Policy','Epoch','Peak F1','HF MAE','Skill','Score','Promote'],
                 [[m,r['policy'],r['epoch'],format_number(r.get('peak_f1')),format_number(r.get('hf_mae')),
                   format_number(r.get('structure_skill')),format_number(r.get('score')),r['qualifies']]
                  for m,r in display])
    report.text(.105,'Both checkpoint policies and unavailable structure checkpoints are documented in the CSV.',size=8)
    report.finish()

    report.page('Paired development comparison')
    y = report.text(.865,'Each halo receives equal weight. Peak counts pool the three projections and targets '
                    'within each halo before computing precision, recall and F1. Empty–empty maps contribute no '
                    'perfect scores. Intervals resample paired halos 1,000 times and condition on fitted models.')
    headline = outcome(summary,decision)
    report.text(y,headline,size=9)
    report.figure(fig/'05_quantitative',.35,.35)
    anchor = 'B0' if any(r['model']=='B0' for r in chosen_rows(summary)) else 'the archived reference'
    report.text(.335,f'Figure 5. Peak and correction scores with paired intervals anchored to {anchor}. HF uses '
                'the full square and σ = 2 pixels. All five inference-only β values are included.',size=9)
    rows = [r for r in chosen_rows(summary) if not r['model'].startswith('CDM detail')]
    rows[:0] = [r for r in summary if r['scope']=='all' and r['policy']=='standard'
                and r['model'] in ('Identity','Gaussian','E2','E4')]
    report.table(.09,.16,['Model','F1','HF MAE','HF corr.','Struct. skill','Log MAE','Radial MAE','Core MAE'],
                 [[r['model'],*[format_number(r.get(k)) for k in (
                     'peak_f1','hf_mae','hf_corr','structure_skill','log10_mae','radial_change_mae_pp','core_relative_mae_pp')]]
                  for r in rows])
    report.finish()

    report.page('Paired native maps and local contrast')
    report.figure(fig/'01_density_atlas',.445,.43)
    report.text(.423,'Figure 1. Same 100 × 100 native pixels and shared color scale within each row. '
                'Density, correction and signed error use log₁₀ units. Nearest interpolation throughout.',size=9)
    report.figure(fig/'03_high_frequency',.17,.205)
    report.text(.148,'Figure 3. H₂(log mass) with a shared symmetric dex scale. Missing structure '
                'and excess detail both matter when comparing paired forecasts.',size=9)
    report.finish()

    report.page('Localization and peak correspondence')
    report.figure(fig/'02_magnified',.517,.35)
    report.text(.492,'Figure 2. Identical 24 × 24 native-pixel windows around a corresponding peak and an '
                'unmatched SIDM peak. Locations derive from the reference cases and the detector.',size=9)
    report.figure(fig/'04_peak_overlay',.146,.32)
    text = 'Figure 4. Predicted and target local density peaks at 0.10 dex and 2 px matching tolerance.'
    if overlay:
        text += (f" Matched {overlay['n_matched']} of {overlay['n_true']} targets and "
                 f"{overlay['n_pred']} predictions. Precision {format_number(overlay['peak_precision'])}, "
                 f"recall {format_number(overlay['peak_recall'])}, F1 {format_number(overlay['peak_f1'])}.")
    report.text(.125,text,size=9)
    report.finish()

    report.page('Scale dependence and learned components')
    report.figure(fig/'06_scales',.497,.365)
    report.text(.477,'Figure 6. Hann-windowed azimuthal power ratios and high-pass spatial agreement. '
                'Power ratio measures amplitude and correlation measures agreement in location and sign.',size=9)
    report.figure(fig/'07_components',.145,.28)
    report.text(.12,'Figure 7. F3 background/detail and F5 gated detail, where available. Gates are dimensionless '
                'model fields. Labels identify the checkpoint budget and source row.',size=9)
    report.finish()

    report.page('Costs, decision and limitations')
    report.text(.866,'The final criteria require a peak F1 gain of 0.03, at least 5% lower HF density MAE, '
                'higher HF density correlation and structure skill, all three reconstruction limits, '
                'and improvement in at least four of five folds.')
    entries = defaultdict(list)
    for r in costs:
        if r['policy']=='log':
            entries[r['model']].append(r)
    report.table(.538,.185,['Model','Parameters','Train seconds','Inference seconds','Peak GB'],
        [[m,rs[0]['parameters'],format_number(np.median([float(r['seconds']) for r in rs]),1),
          format_number(np.median([float(r['inference_seconds']) for r in rs])),
          format_number(np.median([float(r.get('peak_cuda_bytes',0) or 0)/1e9 for r in rs]))]
         for m,rs in entries.items()])
    winner = decision['seed_candidate']
    statement = f'{winner} met the engineering criteria.' if winner else 'No candidate met all final criteria.'
    y = report.text(.50,statement,bold=True)
    for r in decision['assessments']:
        y = report.text(y, f"{r['model']} · {'passed' if r['success'] else 'did not pass'} · "
                        f"score {format_number(r.get('score'))} · "
                        f"favorable folds {r.get('favorable_folds','—')}.",size=9)
    y = report.text(y, screening_findings(screening),size=9)
    report.text(y,'Fold 0 informed model selection. Folds 1–4 are tabulated separately to show transfer beyond '
                'screening. Gains in density detail with unchanged correction skill indicate preservation. '
                'Gains in paired peak recovery and correction skill support better correction learning. '
                'Spatial correspondence and information limits remain hypotheses. '
                'This report contains development results only.')
    report.finish()
    report.close()


def aggregate(out,state,maps,meta,benchmark,stage3):
    out = Path(out)
    with locked(out/'aggregate.lock'):
        if (out/'results/provenance.json').is_file():
            return out/'results'
        archives = Archives(benchmark,stage3,state['spec'])
        finalists = read_json(out/'finalists.json')['models']
        promoted = read_json(out/'promotion.json')['promoted']
        finals = [Job('B0',0,433,80),*[Job(m,0,433,80) for m in promoted],
                  *job_matrix(out,'cv-b0'),*job_matrix(out,'cv')]
        costs = score_jobs(out,state,maps,meta,finals)
        groups = indexed_paths(out)
        summary,folds,sensitivity,halos,spectra = collected(groups)
        pre = out/'preflight'
        gate = read_json(pre/'eligibility.json')
        decision = full_decision(finalists,summary,folds,gate)
        intervals = list(contrasts(halos,[('B0','log'),('Reference U-Net','standard'),
                                        (decision['best_control'],'standard')]))
        with publish_directory(out/'results') as dest:
            appendix, figures = dest/'appendix',dest/'figures'
            appendix.mkdir()
            for fname in ('correspondence_summary.csv','peak_suppression.csv','reconstruction_checks.csv',
                          'verified_prior_results.csv','examples.csv'):
                shutil.copyfile(pre/fname,(dest if fname=='correspondence_summary.csv' else appendix)/fname)
            shutil.copyfile(out/'screening_summary.csv',dest/'screening_summary.csv')
            write_csv(dest/'summary.csv',summary)
            write_csv(dest/'fold_results.csv',folds)
            write_csv(dest/'paired_comparisons.csv',intervals)
            write_csv(dest/'training_costs.csv',costs)
            write_csv(appendix/'peak_sensitivity.csv',sensitivity)
            write_json(dest/'decision.json',decision)
            write_json(dest/'provenance.json',dict(**state, screening_fold=0, selection_influenced=True,
                reference_checkpoint='B0 best Log MAE checkpoint in the same fold and budget',
                aggregation='equal snapshot halo weight',paired_bootstrap_draws=1000,
                parameterization='encoded log ratio', primary_inference='standard'))
            cases = list(case_data(out,maps,meta,archives,example_selection(_reference_rows(groups)),decision))
            case,x,y,p = next(c for c in cases if c[0]['quantile']=='median' and c[0]['sigma']==.3)
            display = decision['display_model'] or decision['best_control']
            map_atlas(figures/'01_density_atlas',x,y,p,case)
            density_detail(figures/'03_high_frequency',x,y,
                           {m:v for m,v in p.items() if m!='Gaussian'},case)
            magnified(figures/'02_magnified',find_crops(cases),display)
            overlay = peak_overlay(figures/'04_peak_overlay',x,y,p[display],display,case)
            for other,ax,ay,ap in cases:
                if other!=case:
                    tag = f'{other["row"]}_{other["sigma"]:g}_{other["quantile"]}'
                    map_atlas(appendix/'examples'/tag,ax,ay,ap,other)
            selected = chosen_rows(summary)
            quantitative(figures/'05_quantitative',selected,intervals)
            display_labels = {'B0','Reference U-Net',decision['display_model'],decision['best_control']}
            scale_recovery(figures/'06_scales',[r for r in selected if r['model'] in display_labels],spectra)
            screening = read_csv(out/'screening_summary.csv')
            components_figure(figures/'07_components',
                              architecture_panels(out,maps,meta,[r for r,*_ in cases],screening,finalists,
                                                  out/'components'))
            build_pdf(dest,screening,summary,costs,read_csv(pre/'correspondence_summary.csv'),
                      read_csv(pre/'peak_suppression.csv'),decision,overlay)
    return out/'results'


def _reference_rows(groups):
    return [r for path in groups['Reference U-Net','standard'] for r in read_csv(path)
            if (float(r['threshold']),int(r['tolerance']))==PRIMARY]


def seed_robustness(out, state, maps, meta):
    out = Path(out)
    jobs = [*job_matrix(out,'seed-b0'),*job_matrix(out,'seed')]
    if not jobs:
        raise ValueError('No model triggered the limited seed check')
    if (out/'results/appendix/seed434').exists():
        return out/'results/appendix/seed434'
    with locked(out/'seed_aggregate.lock'):
        costs = score_jobs(out,state,maps,meta,jobs)
        summary,folds,_,halos,_ = collected(indexed_paths(out,434,include_baselines=False))
        dest = out/'results/appendix/seed434'
        with publish_directory(dest) as path:
            write_csv(path/'summary.csv',summary)
            write_csv(path/'fold_results.csv',folds)
            write_csv(path/'paired_comparisons.csv',list(contrasts(halos,[('B0','log')],434)))
            write_csv(path/'training_costs.csv',costs)
            write_json(path/'provenance.json',dict(seed=434,folds=[1,3],heldout_scored=False,
                       interpretation='Limited seed robustness check, conditional on models and folds'))
    return dest
