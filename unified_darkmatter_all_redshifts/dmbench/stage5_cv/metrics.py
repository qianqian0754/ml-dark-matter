"""Five fixed metrics on linear 100x100 projected densities and signed log errors."""
import numpy as np

from ..diagnostics import REGIONS, stable_correlation
from ..stage5.experiment import pixel_radial

DIRECTIONS = ((1, 0), (2, 1), (1, 1), (1, 2), (0, 1), (-1, 2), (-1, 1), (-2, 1))
METRICS = ('radial_change_mae_pp', 'tv_response_error_pp', 'delta_correlation',
           'sliced_wasserstein1_px', 'log10_mae')
LABELS = ('Radial change MAE (pp)', 'TV response error (pp)', 'Delta correlation',
          'Sliced W1 (px)', 'Log MAE (dex)')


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


def validate_density(p, shape):
    if p.shape != shape or not np.isfinite(p).all() or np.any(p <= 0):
        raise ValueError('Expected finite, strictly positive densities on the exact assessment rows')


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
