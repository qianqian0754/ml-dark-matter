"""Frozen eligibility, ranking and null outcomes for the two selection stages."""
import math

from ...stage5_cv.metrics import METRICS

RADIAL_MAE, TV, CORR, W1, LOG = METRICS
PROMOTION_RULE = (
    'Archived Original U-Net, overall calibration metrics. Both radial MAE and TV error '
    'must be nonworse, with at least one reduced by 5%. Log MAE at most 1.01× reference, '
    'SW1 at most 1.02× reference, delta correlation at least reference minus 0.01. '
    'Minimize the mean of the radial MAE and TV error ratios. Break ties by lower Log MAE, '
    'lower SW1, higher delta correlation, lexicographic model ID, then earlier epoch.'
)


def finite(x):
    return x is not None and math.isfinite(x)


def radial_decision(prior, expert, config):
    relative = 1 - expert/prior if finite(prior) and prior > 0 and finite(expert) else None
    accepted = relative is not None and relative >= config['radial_transfer_min_reduction']
    return dict(relative_improvement=relative, accepted=accepted,
                learning_rate=config['transfer_learning_rate' if accepted else 'learning_rate'],
                min_learning_rate=config['transfer_min_learning_rate' if accepted else 'min_learning_rate'])


def eligibility(candidate, reference, policy, promotion=False):
    bad = [f'{who}_{key}_undefined' for who, row in [('reference', reference), ('candidate', candidate)]
           for key in METRICS if not finite(row[key])]
    bad.extend(f'reference_{key}_nonpositive' for key in (RADIAL_MAE, TV)
               if finite(reference[key]) and reference[key] <= 0)
    if bad:
        return dict(eligible=False, reasons=bad, physical_score=None, radial_reduction=None, tv_reduction=None)
    radial, tv = (candidate[key]/reference[key] for key in (RADIAL_MAE, TV))
    if not (finite(radial) and finite(tv)):
        return dict(eligible=False, reasons=['nonfinite_physical_ratio'], physical_score=None,
                    radial_reduction=None, tv_reduction=None)
    fails = [
        (candidate[LOG] > reference[LOG]*(1+policy['max_log_mae_increase']), 'log_mae_limit'),
        (candidate[W1] > reference[W1]*(1+policy['max_sliced_w1_increase']), 'sliced_w1_limit'),
        (candidate[CORR] < reference[CORR]-policy['max_delta_correlation_drop'], 'delta_correlation_limit'),
    ]
    if promotion:
        fails.extend(((radial > 1, 'radial_mae_worse'), (tv > 1, 'tv_error_worse'),
                      (min(radial, tv) > 1-policy['min_physical_reduction'], 'physical_reduction_below_minimum')))
    bad = [reason for failed, reason in fails if failed]
    return dict(eligible=not bad, reasons=bad, physical_score=.5*radial+.5*tv,
                radial_reduction=1-radial, tv_reduction=1-tv)


def picks(history, radial=False, spatial=False):
    selected = {'final':history[-1]['epoch']} if not radial else {}
    if radial:
        selected['best_radial'] = min(history, key=lambda r:(r['radial_ratio_mse'], r['epoch']))['epoch']
    else:
        valid = [r for r in history if finite(r['metrics'][LOG])]
        selected['best_pixel'] = min(valid, key=lambda r:(r['metrics'][LOG], r['epoch']))['epoch']
    if spatial:
        eligible = [r for r in history if r['physics']['eligible']]
        selected['best_physics'] = min(eligible, key=lambda r:(r['physics']['physical_score'],
                                                               r['metrics'][LOG],r['epoch']))['epoch'] if eligible else None
    return selected


def choose(candidates, baseline, config):
    audit = [dict(**row, **eligibility(row['metrics'], baseline, config['promotion'], promotion=True))
             for row in candidates]
    selected = min((r for r in audit if r['eligible']),
                   key=lambda r:(r['physical_score'],r['metrics'][LOG],r['metrics'][W1],-r['metrics'][CORR],
                                 r['model'],r['epoch']), default=None)
    return dict(selected=selected, candidates=audit, reference=baseline, reference_model='unet',
                rule=PROMOTION_RULE, thresholds=config['promotion'])
