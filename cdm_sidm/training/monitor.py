"""Frozen monitor statistics and retention policies for the neural fits."""
import math
import numpy as np

from ..evaluation.metrics import pixel_radial, validate_density


REGIONS = (('core', 0, 2), ('inner', 2, 5), ('intermediate', 5, 15),
           ('outer', 15, 30), ('far_outer', 30, 50))


def stable_correlation(a, b):
    centered = []
    for image in (a, b):
        field = image.ravel() - image.mean()
        rms = np.sqrt(np.mean(field**2))
        if rms <= 1e-12 * max(1., np.max(np.abs(image))):
            return np.nan
        centered.append(field / rms)
    return float(np.clip(np.mean(centered[0] * centered[1]), -1., 1.))


DIRECTIONS = ((1, 0), (2, 1), (1, 1), (1, 2), (0, 1), (-1, 2), (-1, 1), (-2, 1))


METRICS = ('radial_change_mae_pp', 'tv_response_error_pp', 'delta_correlation',
           'sliced_wasserstein1_px', 'log10_mae')


def finite_mean(values, axis=None):
    valid = np.isfinite(values)
    n = valid.sum(axis=axis)
    return np.divide(np.where(valid, values, 0.).sum(axis=axis), n,
                     out=np.full(np.shape(n), np.nan), where=n > 0)


def normalized_tv(p):
    p = np.asarray(p, dtype=np.float64)
    variations = [np.abs(np.diff(p, axis=axis)).sum((-2, -1)) for axis in (-2, -1)]
    return sum(variations) / p.sum((-2, -1))


def tv_response(p, cdm_tv):
    return np.divide(100 * (normalized_tv(p) - cdm_tv), cdm_tv,
                     out=np.full(np.shape(p)[:-2], np.nan), where=cdm_tv > 0)


class SlicedWasserstein:
    """Mean of eight weighted 1D W1 distances using true projected pixel spacing."""
    def __init__(self, shape):
        y, x = np.indices(shape)
        self.projections = []
        for a, b in DIRECTIONS:
            coordinate = (a*x + b*y).ravel()
            index = coordinate - coordinate.min()
            self.projections.append((index, int(index.max())+1, 1/np.hypot(a, b)))

    def cdf(self, p):
        weights = np.asarray(p, dtype=np.float64).ravel()
        return tuple(np.bincount(index, weights, minlength=bins).cumsum()[:-1] / weights.sum()
                     for index, bins, _ in self.projections)

    def distance(self, p, target_cdf):
        return float(np.mean([np.abs(a-b).sum()*step for a, b, (_, _, step)
                              in zip(self.cdf(p), target_cdf, self.projections)]))


class Evaluation:
    def __init__(self, x, y, geo, transport=True):
        self.x, self.y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        validate_density(self.x, (len(y), *geo.radius.shape))
        validate_density(self.y, (len(x), 3, *geo.radius.shape))
        self.geo = geo
        self.cdm_profile = geo.profile(self.x)[:, None]
        self.truth_profile = geo.profile(self.y)
        self.cdm_tv = normalized_tv(self.x)[:, None]
        self.truth_tv = tv_response(self.y, self.cdm_tv)
        self.truth_delta = (self.y-self.x[:, None])/self.x[:, None]
        _, low, high = REGIONS[0]
        self.core = (geo.radius >= low) & (geo.radius < high)
        self.cdm_core = self.x[..., self.core].sum(-1)[:, None]
        self.transport = SlicedWasserstein(geo.radius.shape) if transport else None
        self.truth_cdf = ([self.transport.cdf(z) for fields in self.y for z in fields]
                          if self.transport else None)

    def diagnostics(self, p, profile=None):
        absolute = self.geo.profile(p) if profile is None else profile
        relative = 100 * (absolute-self.cdm_profile)/self.cdm_profile
        central = 100 * (1-p[..., self.core].sum(-1)/self.cdm_core)
        return absolute, relative, central, tv_response(p, self.cdm_tv)

    def compare(self, p):
        validate_density(p, self.y.shape)
        p = np.asarray(p, dtype=float)
        pixel, radial = pixel_radial(self.x, self.y, p, self.geo, self.truth_profile, self.cdm_profile[:, 0])
        delta = (p-self.x[:, None])/self.x[:, None]
        corr = np.array([[stable_correlation(a, b) for a,b in zip(pred, true)]
                         for pred,true in zip(delta, self.truth_delta)])
        absolute, relative, central, tv = self.diagnostics(p)
        w1 = np.full(pixel.shape, np.nan)
        if self.transport:
            w1 = np.asarray([self.transport.distance(z, cdf)
                             for z, cdf in zip(p.reshape(-1, *p.shape[-2:]), self.truth_cdf)]).reshape(pixel.shape)
        scores = np.stack((radial, np.abs(tv - self.truth_tv), corr, w1, pixel), axis=-1)
        return scores, (absolute, relative, central, tv)

    def aggregate_fields(self, fields, halos):
        unique = np.unique(halos)
        return tuple(np.stack([finite_mean(v[halos == h], axis=0) for h in unique]) for v in fields)


def nullable(value):
    return float(value) if np.isfinite(value) else None


def values(scores):
    return dict(zip(METRICS, map(nullable, scores)))

RADIAL_MAE, TV, CORR, W1, LOG = METRICS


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


def benchmark(evaluation, halos, forecast_density):
    scores, _ = evaluation.compare(forecast_density)
    (per_halo,) = evaluation.aggregate_fields((scores,), halos)
    return values(finite_mean(finite_mean(per_halo, axis=1), axis=0))
