"""Shared paired halo bootstrap and comparison rows."""
from functools import cached_property
import numpy as np

from ..io import SIGMAS
from .aggregation import COLUMNS
from .metrics import SCORE_KEYS, SPATIAL

PAIRED_KEYS = (*SCORE_KEYS, *SPATIAL * 3)
PAIRED_SCOPES = ('overall',) * len(SCORE_KEYS) + tuple(s for s in SIGMAS for _ in SPATIAL)


class Bootstrap:
    """One seeded set of resamples, reused for all contrasts on the same ordered halo IDs."""
    def __init__(self, count, settings):
        if not count:
            raise ValueError('Cannot bootstrap an empty development cohort')
        rng = np.random.default_rng(settings['seed'])
        self.indices = rng.integers(count,size=(settings['resamples'],count))
        self.percentiles = settings['percentiles']

    @cached_property
    def weights(self):
        n = self.indices.shape[1]
        return np.stack([np.bincount(r,minlength=n) for r in self.indices]).astype(np.float64)/n

    def interval(self, paired):
        values = np.asarray(paired,dtype=np.float64)
        if len(values)!=self.indices.shape[1] or not np.isfinite(values).all():
            raise ValueError('Bootstrap values differ from the finite paired cohort')
        n = len(values)
        draws = self.weights @ values.reshape(n,-1)
        bounds = np.percentile(draws,self.percentiles,axis=0).reshape(2,*values.shape[1:])
        return values.mean(axis=0),bounds[0],bounds[1]


def halo_values(records, names, expected_halos):
    values = {}
    for name in names:
        rows = sorted((r for r in records if r['model'] == name), key=lambda r:r['halo'])
        if [r['halo'] for r in rows] != list(expected_halos):
            raise ValueError(f'Missing or duplicated halo in {name}')
        values[name] = np.array([[float(r[k]) for k in COLUMNS] for r in rows], dtype=np.float64)
    return values


def paired_rows(values, pairs, bootstrap, group):
    for candidate, reference in pairs:
        center, lo, hi = bootstrap.interval(values[candidate]-values[reference])
        denominator = values[reference].mean(axis=0)
        for j, (scope, metric) in enumerate(zip(PAIRED_SCOPES, PAIRED_KEYS)):
            yield dict(model=candidate, reference=reference, comparisons=group, sigma=scope, metric=metric,
                       difference=float(center[j]), ci_low=float(lo[j]), ci_high=float(hi[j]),
                       n_paired_halos=len(values[reference]),
                       relative_difference_pct=float(100*center[j]/denominator[j]) if denominator[j] else '')


