"""Paired, native-pixel diagnostics for local density peaks."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, label, maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .diagnostics import Diagnostics, stable_correlation
from .metrics import bootstrap

THRESHOLDS = (.05, .10, .15)
TOLERANCES = (0, 1, 2, 3, 5)
SCALES = (1, 2, 4)
PRIMARY = (.10, 2)


def high_pass(image, sigma=2):
    """Reflect-boundary Gaussian in float32, across spatial axes only."""
    image = np.asarray(image, dtype=np.float32)
    return image - gaussian_filter(image, sigma, axes=(-2, -1), mode='reflect', radius=4*sigma)


def valid_region(geometry, outer=False):
    region = np.zeros_like(geometry.radius, dtype=bool)
    region[4:-4, 4:-4] = True
    region &= geometry.radius > 5
    return region & (geometry.radius <= 50) if outer else region


def detect_peaks(contrast, region, threshold=PRIMARY[0]):
    """Return deterministic (row, col) local maxima with >=2 px separation."""
    candidates = (contrast == maximum_filter(contrast, size=3, mode='nearest')) & (contrast > threshold)
    # Connected candidate pixels can only have equal contrast. Pick one valid point per plateau.
    components, count = label(candidates, structure=np.ones((3, 3), dtype=int))
    positions = np.argwhere(candidates & region)
    if not len(positions):
        return positions
    if count != len(positions):
        groups = components[tuple(positions.T)]
        _, first = np.unique(groups, return_index=True)
        positions = positions[first]
    order = np.lexsort((positions[:, 1], positions[:, 0], -contrast[tuple(positions.T)]))
    suppressed = np.zeros_like(region)
    peaks = []
    for r, c in positions[order]:
        if not suppressed[r, c]:
            peaks.append((r, c))
            # The only integer offsets with Euclidean length < 2 fit in this square.
            suppressed[r-1:r+2, c-1:c+2] = True
    return np.asarray(peaks, dtype=int).reshape(-1, 2)


@dataclass(frozen=True)
class Matches:
    left: np.ndarray
    right: np.ndarray
    distance: np.ndarray


def match_distances(distances, tolerance):
    """Maximize cardinality, then minimize total Euclidean distance."""
    n, m = distances.shape
    allowed = distances <= tolerance + 1e-9
    if not allowed.any():
        return Matches(np.empty(0, dtype=int), np.empty(0, dtype=int), np.empty(0))
    # Remove isolates. Invalid assignments cost more than the sum of all valid distances.
    left, right = np.flatnonzero(allowed.any(axis=1)), np.flatnonzero(allowed.any(axis=0))
    sub = distances[np.ix_(left, right)]
    admissible = allowed[np.ix_(left, right)]
    i, j = linear_sum_assignment(np.where(admissible, sub, 1+(min(n, m)+1)*tolerance))
    keep = admissible[i, j]
    return Matches(left[i[keep]], right[j[keep]], sub[i[keep], j[keep]])


def match_peaks(left, right, tolerance=PRIMARY[1]):
    return match_distances(cdist(left, right), tolerance)


def rates(predicted, truth, matched):
    return dict(peak_precision=matched/predicted if predicted else None,
                peak_recall=matched/truth if truth else None,
                peak_f1=2*matched/(predicted+truth) if predicted+truth else None)


def chance_matches(peaks, truth, geometry, rng, tolerances=(2, 3), realizations=100):
    """Shuffle continuous angular coordinates and retain exact radii and counts."""
    results = dict.fromkeys(tolerances, 0.0)
    if not len(peaks) or not len(truth):
        return results
    radii = np.linalg.norm(peaks-geometry.center, axis=1)
    # Sample uniformly over angles that survive rejection. Pixel cells span
    # [3.5, n-4.5) in center coordinates, including the edge of the valid mask.
    bounds = geometry.center-3.5
    low = np.arccos(np.minimum(1., bounds[1]/radii))
    high = np.arcsin(np.minimum(1., bounds[0]/radii))
    angle = rng.uniform(low, high, (realizations, len(peaks)))
    directions = np.stack((np.sin(angle), np.cos(angle)), axis=-1)
    signs = rng.choice((-1., 1.), size=directions.shape)
    points = geometry.center + radii[:, None]*directions*signs
    for sample in points:
        distances = cdist(sample, truth)
        for t in tolerances:
            results[t] += len(match_distances(distances, t).left)/realizations
    return results


def categories(cdm, truth):
    matched = match_peaks(cdm, truth)
    return (matched, np.setdiff1d(np.arange(len(cdm)), matched.left),
            np.setdiff1d(np.arange(len(truth)), matched.right))


def neighborhood(shape, peaks, radius=2):
    mask = np.zeros(shape, dtype=bool)
    if len(peaks):
        size = np.arange(-radius, radius+1)
        offsets = np.argwhere(size[:, None]**2 + size**2 <= radius**2)-radius
        indices = (peaks[:, None, :]+offsets).reshape(-1, 2)
        inside = ((indices >= 0) & (indices < shape)).all(axis=1)
        mask[tuple(indices[inside].T)] = True
    return mask


def stable_corr(a, b):
    value = stable_correlation(a, b)
    return float(value) if np.isfinite(value) else None


def hf_scores(predicted, truth):
    variance = float(np.var(truth, dtype=np.float64))
    return dict(mae=float(np.abs(predicted-truth).mean(dtype=np.float64)),
                corr=stable_corr(predicted.astype(np.float64), truth.astype(np.float64)),
                variance_ratio=float(np.var(predicted, dtype=np.float64))/variance if variance > 1e-24 else None)


def ratio(numerator, denominator):
    return numerator/denominator if denominator else None


class StructureEvaluator:
    """Reuse CDM/target fields, peaks and masks across models or validation epochs."""
    def __init__(self, x, y, geometry, full=False):
        self.x, self.y = x, y
        self.log_x, self.log_y = np.log10(x), np.log10(y)
        self.geo = geometry
        self.physical = Diagnostics(geometry)
        self.region = valid_region(geometry)
        self.outer = valid_region(geometry, outer=True)
        self.full = full
        self.scales = SCALES if full else (2,)
        self.thresholds = THRESHOLDS if full else (PRIMARY[0],)
        self.hx = {s: high_pass(self.log_x, s) for s in self.scales}
        self.hy = {s: high_pass(self.log_y, s) for s in self.scales}
        self.hq = {s: high_pass(self.log_y-self.log_x[:, None], s) for s in self.scales}
        self.pairs = {}
        for threshold in self.thresholds:
            cx = [detect_peaks(c, self.region, threshold) for c in self.hx[2]]
            sy = [[detect_peaks(c, self.region, threshold) for c in y] for y in self.hy[2]]
            self.pairs[threshold] = cx, sy
        cx, sy = self.pairs[PRIMARY[0]]
        self.categories = [[categories(cx[i], points) for points in s] for i, s in enumerate(sy)]
        self.masks = [[neighborhood(self.region.shape, np.concatenate((cx[i], points)))
                       for points in s] for i, s in enumerate(sy)]

    def score(self, predicted, meta):
        pred = np.asarray(predicted)
        if pred.shape != self.y.shape or not np.isfinite(pred).all() or np.any(pred <= 0):
            raise ValueError('Expected aligned, finite, positive SIDM predictions')
        lp = np.log10(pred)
        hp = {s: high_pass(lp, s) for s in self.scales}
        hqp = {s: high_pass(lp-self.log_x[:, None], s) for s in self.scales} if self.full else {}
        for i, x in enumerate(self.x):
            for k, sigma in enumerate((.1, .3, 1.)):
                meta_keys = ('row', 'halo', 'redshift', 'projection')
                base = {key: np.asarray(meta[key][i]).item() for key in meta_keys if key in meta}
                base['halo'] = str(base['halo'])
                base['sigma'] = sigma
                y, p = self.y[i, k], pred[i, k]
                physical = self.physical.measure(x, y, p, full=False)
                d, dp = y/x-1, p/x-1
                physical['correction_variance_ratio'] = ratio(float(np.var(dp)), float(np.var(d)))
                mask = self.masks[i][k]
                denom = float(np.abs((x-y)[mask]).sum())
                physical['structure_skill'] = 1-float(np.abs((p-y)[mask]).sum())/denom if denom else None
                physical['structure_skill_undefined'] = int(denom == 0)
                # The primary aliases use the full square. The outer mask is supplementary.
                for s in self.scales:
                    for scope, region in [('full', np.s_[:]), ('outer', self.outer)] if self.full else [('full', np.s_[:])]:
                        density = hf_scores(hp[s][i, k][region], self.hy[s][i, k][region])
                        for key, value in density.items():
                            physical[f'hf_density_{scope}_s{s}_{key}'] = value
                            if s == 2 and scope == 'full':
                                physical[f'hf_{key}'] = value
                        if self.full:
                            for key, value in hf_scores(hqp[s][i, k][region], self.hq[s][i, k][region]).items():
                                physical[f'hf_correction_{scope}_s{s}_{key}'] = value
                peak_records = []
                for threshold in self.thresholds:
                    cx, sy = self.pairs[threshold]
                    truth = sy[i][k]
                    peaks = detect_peaks(hp[2][i, k], self.region, threshold)
                    distances = cdist(peaks, truth)
                    for tolerance in TOLERANCES if self.full else (PRIMARY[1],):
                        matched = match_distances(distances, tolerance)
                        count = len(matched.left)
                        row = dict(**base, threshold=threshold, tolerance=tolerance, n_pred=len(peaks),
                                   n_true=len(truth), n_matched=count, both_empty=int(not (len(peaks)+len(truth))))
                        if (threshold, tolerance) == PRIMARY:
                            row.update(physical)
                            if self.full:
                                cm, unmatched_cd, unmatched_si = self.categories[i][k]
                                row.update(corresponding_n=len(cm.right), unmatched_sidm_n=len(unmatched_si),
                                           unmatched_cdm_n=len(unmatched_cd),
                                           corresponding_hit=int(np.isin(cm.right, matched.right).sum()),
                                           unmatched_sidm_hit=int(np.isin(unmatched_si, matched.right).sum()),
                                           unmatched_cdm_hit=len(match_peaks(peaks, cx[i][unmatched_cd]).left))
                                for ap in ENCLOSED_RADII:
                                    region = self.geo.radius < ap
                                    row[f'enclosed_error_r{ap}_pct'] = float(100*abs(p[region].sum()/y[region].sum()-1))
                        if self.full and count:
                            pi, yi = tuple(peaks[matched.left].T), tuple(truth[matched.right].T)
                            amplitude = hp[2][i, k][pi]-self.hy[2][i, k][yi]
                            row.update(localization_mean_px=float(matched.distance.mean()),
                                       localization_median_px=float(np.median(matched.distance)),
                                       peak_contrast_mae_dex=float(np.abs(amplitude).mean()),
                                       peak_contrast_bias_dex=float(amplitude.mean()),
                                       peak_log_density_mae_dex=float(np.abs(lp[i, k][pi]-self.log_y[i, k][yi]).mean()))
                        peak_records.append(row)
                yield from peak_records

    def spectra(self, predicted, meta):
        lp = np.log10(predicted)
        for field, truth, forecast in [('density', self.log_y, lp),
                                      ('correction', self.log_y-self.log_x[:, None], lp-self.log_x[:, None])]:
            records = np.asarray([[self.physical.spectrum(y, p) for y, p in zip(ys, ps)]
                                  for ys, ps in zip(truth, forecast)])
            for halo in sorted(set(meta['halo'])):
                subset = records[meta['halo'] == halo]
                valid = np.isfinite(subset).sum(axis=(0, 1))
                values = np.divide(np.nansum(subset, axis=(0, 1)), valid,
                                   where=valid > 0, out=np.full_like(valid, np.nan, dtype=float))
                for i, (pt, pp, pr, cross) in enumerate(values):
                    yield dict(field=field, halo=str(halo), frequency_low=float(self.physical.frequency_edges[i]),
                               frequency_high=float(self.physical.frequency_edges[i+1]),
                               true_power=nullable(pt), predicted_power=nullable(pp),
                               power_ratio=nullable(pr), normalized_real_cross_power=nullable(cross))


ENCLOSED_RADII = (2, 5, 15, 30, 50)
IDENTIFIERS = {'row', 'halo', 'redshift', 'projection', 'sigma', 'threshold', 'tolerance', 'fold', 'model', 'policy'}
COUNTS = {'n_pred', 'n_true', 'n_matched', 'both_empty', 'structure_skill_undefined',
          'corresponding_n', 'unmatched_sidm_n', 'unmatched_cdm_n',
          'corresponding_hit', 'unmatched_sidm_hit', 'unmatched_cdm_hit'}


def nullable(value):
    return float(value) if np.isfinite(value) else None


def halo_metrics(records):
    groups = defaultdict(list)
    for row in records:
        groups[row['halo']].append(row)
    result = {}
    for halo, rows in groups.items():
        metrics = defaultdict(list)
        for row in rows:
            for key, value in row.items():
                if value is not None and key not in IDENTIFIERS:
                    metrics[key].append(value)
        group = {k: (sum(values) if k in COUNTS else float(np.mean(values)))
                 for k, values in metrics.items()}
        group.update(rates(group['n_pred'], group['n_true'], group['n_matched']))
        for category in ('corresponding', 'unmatched_sidm', 'unmatched_cdm'):
            if category+'_n' in group:
                group[category+'_rate'] = ratio(group[category+'_hit'], group[category+'_n'])
        result[str(halo)] = group
    return result


def means(halos):
    metrics = defaultdict(list)
    for row in halos.values():
        for k, value in row.items():
            if value is not None:
                metrics[k].append(value)
    return {k: (sum(v) if k in COUNTS else float(np.mean(v))) for k, v in metrics.items()}


def paired(halos, reference, keys=None):
    common = sorted(halos.keys() & reference.keys())
    if keys is None:
        keys = sorted({k for row in halos.values() for k in row} - COUNTS)
    for key in keys:
        diffs = [halos[h][key]-reference[h][key] for h in common
                 if halos[h].get(key) is not None and reference[h].get(key) is not None]
        if diffs:
            estimate, low, high = bootstrap(diffs, n=1000)
            yield dict(metric=key, difference=estimate, lower_95=low, upper_95=high, paired_halos=len(diffs))
