"""One focused development-only correspondence audit and fixed F4 gate."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .geometry import Geometry
from .structure_metrics import (PRIMARY, categories, chance_matches, detect_peaks,
                                high_pass, match_peaks, valid_region)


def correspondence(x, y, meta, prediction=None, null=True):
    geometry = Geometry(x.shape[-2:])
    mask = valid_region(geometry)
    lx, ly = np.log10(x), np.log10(y)
    cx, cy = high_pass(lx), high_pass(ly)
    lp = np.log10(prediction) if prediction is not None else None
    cp = high_pass(lp) if lp is not None else None
    for i, row in enumerate(meta['row']):
        cdm = detect_peaks(cx[i], mask)
        for k, sigma in enumerate((.1, .3, 1.)):
            truth = detect_peaks(cy[i, k], mask)
            primary, unmatched_cdm, unmatched_sidm = categories(cdm, truth)
            three = match_peaks(cdm, truth, 3)
            draws = (chance_matches(cdm, truth, geometry, np.random.default_rng([433, int(row), k]))
                     if null else {})
            metrics = dict(row=int(row), halo=str(meta['halo'][i]), redshift=float(meta['redshift'][i]), sigma=sigma,
                           cdm_peaks=len(cdm), sidm_peaks=len(truth), match_0=len(match_peaks(cdm, truth, 0).left),
                           match_2=len(primary.left), match_3=len(three.left),
                           nonzero_3=int(np.count_nonzero(three.distance)),
                           chance_2=draws.get(2), chance_3=draws.get(3),
                           displacement=primary.distance.tolist(), amplitude=[], density_amplitude=[])
            truth_group = tuple(truth[primary.right].T)
            corresponding = tuple(cdm[primary.left].T)
            metrics['amplitude'] = (cy[i, k][truth_group]-cx[i][corresponding]).tolist()
            metrics['density_amplitude'] = (ly[i, k][truth_group]-lx[i][corresponding]).tolist()
            if lp is not None:
                predicted = detect_peaks(cp[i, k], mask)
                recovered = match_peaks(predicted, truth).right
                metrics.update(corresponding_recovered=int(np.isin(primary.right, recovered).sum()),
                               unmatched_sidm_recovered=int(np.isin(unmatched_sidm, recovered).sum()),
                               unmatched_cdm_retained=len(match_peaks(predicted, cdm[unmatched_cdm]).left))
                for name, indices in [('corresponding', primary.left), ('unmatched', unmatched_cdm)]:
                    at = tuple(cdm[indices].T)
                    qt = ly[i, k][at]-lx[i][at]
                    qp = lp[i, k][at]-lx[i][at]
                    metrics[name+'_suppression'] = [
                        (float(a), float(b), float(c), float(d), float(e), int(b < 0), int(c < 0))
                        for a, b, c, d, e in zip(cx[i][at], qt, qp, cy[i, k][at], cp[i, k][at])
                    ]
            yield metrics


def _block(args):
    return list(correspondence(*args))


def audit_arrays(maps, meta, predictions=None, workers=4, null=True):
    if np.any(meta['fold'] < 0):
        raise ValueError('Correspondence requires exclusively development rows')
    blocks = ((maps[i, 0], maps[i, 1:], {k: v[i] for k, v in meta.items()},
               None if predictions is None else predictions[i], null)
              for i in np.array_split(np.arange(len(maps)), max(1, (len(maps)+23)//24)))
    if workers == 1:
        return [row for args in blocks for row in _block(args)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return [row for result in pool.map(_block, blocks) for row in result]


def merge_peak_data(audit, replay):
    """Attach prediction diagnostics without recalculating the angular null."""
    lookup = {(r['row'], r['sigma']): r for r in replay}
    added = ('corresponding_recovered', 'unmatched_sidm_recovered', 'unmatched_cdm_retained',
             'corresponding_suppression', 'unmatched_suppression')
    if lookup.keys() != {(r['row'], r['sigma']) for r in audit}:
        raise ValueError('Reference replay rows do not match truth audit')
    for r in audit:
        source = lookup[r['row'], r['sigma']]
        r.update({k: source[k] for k in added})
    return audit


def _means_by_halo(rows, num, den):
    groups = defaultdict(lambda: [0., 0.])
    for r in rows:
        a, b = num(r), den(r)
        if a is not None:
            groups[r['halo']][0] += a
            groups[r['halo']][1] += b
    return _mean([a/b for a,b in groups.values() if b])


def _mean(values):
    return float(np.mean(values)) if len(values) else None


def summary(rows):
    fields = [
        ('correspondence_0', 'match_0'), ('correspondence', 'match_2'),
        ('correspondence_3', 'match_3'), ('chance_correspondence', 'chance_2'),
        ('chance_correspondence_3', 'chance_3'),
    ]
    keys = ('cdm_peaks', 'sidm_peaks', 'match_0', 'match_2', 'match_3', 'nonzero_3')
    results = {key: sum(r[key] for r in rows) for key in keys}
    results.update({label: _means_by_halo(rows, lambda r: r[key], lambda r: r['cdm_peaks'])
                    for label,key in fields})
    for name, value, base in [
        ('matched_nonzero_3', 'nonzero_3', lambda r: r['match_3']),
        ('corresponding_recovery', 'corresponding_recovered', lambda r: r['match_2']),
        ('unmatched_cdm_retention', 'unmatched_cdm_retained', lambda r: r['cdm_peaks']-r['match_2']),
        ('unmatched_sidm_recovery', 'unmatched_sidm_recovered', lambda r: r['sidm_peaks']-r['match_2']),
    ]:
        results[name] = _means_by_halo(rows, lambda r: r.get(value), base)
    distances = [d for r in rows for d in r['displacement']]
    results['median_matched_displacement_px'] = float(np.median(distances)) if distances else None
    results['mean_signed_matched_contrast_change_dex'] = _mean([v for r in rows for v in r['amplitude']])
    results['mean_signed_matched_log_density_change_dex'] = _mean([v for r in rows for v in r['density_amplitude']])
    results['halos'] = len({r['halo'] for r in rows})
    return results


def eligibility(rows):
    pooled = summary(rows)
    at0, at3 = pooled['correspondence_0'], pooled['correspondence_3']
    chance = pooled['chance_correspondence_3']
    nonzero = pooled['matched_nonzero_3']
    conditions = dict(gain_over_zero=None if at3 is None or at0 is None else at3-at0,
                      gain_over_chance=None if at3 is None or chance is None else at3-chance,
                      matched_nonzero_fraction=nonzero)
    minimum = dict(gain_over_zero=.15, gain_over_chance=.10, matched_nonzero_fraction=.25)
    return dict(eligible=all(conditions[k] is not None and conditions[k] >= v for k,v in minimum.items()),
                measured=conditions, minimum=minimum, observed=pooled, contrast_dex=PRIMARY[0], null_draws=100)


def correspondence_tables(rows):
    yield dict(scope='all', redshift='all', sigma='all', **summary(rows))
    for sigma in (.1, .3, 1.):
        yield dict(scope='cross_section', redshift='all', sigma=sigma,
                   **summary([r for r in rows if r['sigma']==sigma]))
        for z in sorted({r['redshift'] for r in rows}):
            yield dict(scope='redshift', redshift=z, sigma=sigma,
                       **summary([r for r in rows if r['sigma']==sigma and r['redshift']==z]))


def suppression_table(rows):
    names = ('cdm_contrast_dex', 'true_correction_dex', 'predicted_correction_dex',
             'true_contrast_dex', 'predicted_contrast_dex', 'true_negative_fraction',
             'predicted_negative_fraction')
    for sigma in ('all', .1, .3, 1.):
        subset = [r for r in rows if sigma=='all' or r['sigma']==sigma]
        for kind in ('corresponding', 'unmatched'):
            by_halo = defaultdict(list)
            for row in subset:
                by_halo[row['halo']].extend(row.get(kind+'_suppression', []))
            values = [np.mean(peaks, axis=0) for peaks in by_halo.values() if peaks]
            stats = dict(zip(names, np.mean(values, axis=0).tolist())) if values else dict.fromkeys(names)
            yield dict(sigma=sigma, category=kind, peaks=sum(map(len, by_halo.values())),
                       halos=len(values), **stats)
