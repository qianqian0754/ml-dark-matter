"""Unrounded reconstruction and balanced selections, with explicit rejection ledgers."""
import math

from .metrics import METRICS

LOG, LF, HF, RADIAL, CENTRAL = METRICS
NO_MODEL = 'NO_QUALIFIED_MODEL'


def finite(metrics):
    return all(metrics[k] is not None and math.isfinite(metrics[k]) for k in METRICS)


def dominates(left,right):
    return all(left[k]<=right[k] for k in METRICS) and any(left[k]<right[k] for k in METRICS)


def select(overall, eligibility, upper_radial_ci, config):
    eligible = {n for n,a in eligibility.items() if a['eligible'] and finite(overall[n])}
    reference = overall['matched-unet']
    reconstruction = min(eligible,key=lambda n:(*(overall[n][k] for k in (LOG,HF,LF,RADIAL,CENTRAL)),n),
                         default=NO_MODEL)
    reconstruction_audit = {n:dict(eligible=n in eligible,
                                   reasons=a['reasons'] if n not in eligible and finite(overall[n]) else
                                   [*a['reasons'],'undefined_benchmark_metric'] if n not in eligible else [])
                            for n,a in eligibility.items()}
    sensitivity, results = [],[]
    for tolerance in config['sensitivity_tolerances']:
        audits = {}
        for name,metrics in overall.items():
            reasons = [] if name.startswith('padt-') else ['not_a_padt_spatial_variant']
            reasons.extend(reconstruction_audit[name]['reasons'])
            ci = upper_radial_ci.get(name)
            if not finite(reference):
                reasons.append('undefined_matched_unet_reference')
            elif finite(metrics):
                for key in (LOG,LF,HF):
                    if metrics[key]>reference[key]*(1+tolerance):
                        reasons.append(f'{key}_exceeds_reconstruction_guardrail')
                if metrics[CENTRAL]>reference[CENTRAL]:
                    reasons.append('central_contrast_worse_than_reference')
                if metrics[RADIAL]>=reference[RADIAL]:
                    reasons.append('radial_error_not_strictly_lower')
                if ci is None or not math.isfinite(ci) or ci>=0:
                    reasons.append('radial_ci_upper_not_strictly_negative')
            audits[name] = dict(model=name,tolerance=tolerance,eligible=not reasons,reasons=reasons,
                                radial_difference_ci_upper_pp=ci, **metrics)
        qualifying = [n for n,item in audits.items() if item['eligible']]
        frontier = [n for n in qualifying if not any(dominates(overall[p],overall[n]) for p in qualifying)]
        winner = min(frontier,key=lambda n:(*(overall[n][k] for k in (RADIAL,CENTRAL,LOG,HF,LF)),n),default=NO_MODEL)
        for name,item in audits.items():
            by = sorted(n for n in qualifying if dominates(overall[n],overall[name])) if item['eligible'] else []
            item.update(pareto_status='frontier' if name in frontier else 'dominated' if by else 'ineligible',
                        dominated_by=by,selected=name==winner)
            sensitivity.append(item)
        results.append(dict(tolerance=tolerance,selected=winner,qualified=sorted(qualifying),frontier=sorted(frontier)))
    primary = next(r for r in results if r['tolerance']==config['primary_reconstruction_tolerance'])
    chosen = dict(best_reconstruction_model=reconstruction,balanced_physics_guided_model=primary['selected'],
                  primary_tolerance=primary['tolerance'],controlled_reference='matched-unet',
                  sensitivity=results,reconstruction_candidates=reconstruction_audit)
    return chosen,sensitivity
