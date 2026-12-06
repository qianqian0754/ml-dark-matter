"""Equal-halo validation diagnostics for native positive SIDM predictions."""
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from .data import load_cache
from .geometry import Geometry
from .io import SIGMAS, write_csv, write_json
from .metrics import grouped_values, score_map

REGIONS = (('core', 0, 2), ('inner', 2, 5), ('intermediate', 5, 15),
           ('outer', 15, 30), ('far_outer', 30, 50))
SCALES = (0, 1, 2, 4, 8)
ENCLOSED = (2, 5, 15, 30, 50)
OBJECTIVES = {
    'log10_mae': -1, 'pixel_mape_pct': -1, 'radial_change_mae_pp': -1,
    'core_relative_mae_pp': -1, 'absolute_central_bias_pp': -1,
    'delta_correlation': 1, 'angular_correlation': 1, 'delta_l1_skill': 1,
}
IDENTIFIERS = ('row', 'halo', 'projection', 'redshift', 'mass')


def stable_correlation(a, b):
    centered = []
    for image in (a, b):
        field = image.ravel() - image.mean()
        rms = np.sqrt(np.mean(field**2))
        if rms <= 1e-12 * max(1., np.max(np.abs(image))):
            return np.nan
        centered.append(field / rms)
    return float(np.clip(np.mean(centered[0] * centered[1]), -1., 1.))


class Diagnostics:
    def __init__(self, geometry):
        self.geo = geometry
        self.regions = [(name, (geometry.radius >= left) & (geometry.radius < right))
                        for name, left, right in REGIONS]
        self.enclosed = [geometry.radius < r for r in ENCLOSED]
        h, w = geometry.radius.shape
        frequency = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w))
        self.frequency_edges = np.linspace(0., .5, min(h, w) // 2 + 1)
        self.frequency_mask = (frequency > 0) & (frequency <= .5)
        self.frequency_bins = np.minimum(
            np.searchsorted(self.frequency_edges, frequency[self.frequency_mask], side='right') - 1,
            len(self.frequency_edges) - 2)
        self.frequency_counts = np.bincount(self.frequency_bins, minlength=len(self.frequency_edges) - 1)
        self.window = np.outer(np.hanning(h), np.hanning(w))

    def angular(self, field):
        annular = self.geo.profile(field)
        return field[self.geo.disk] - annular[self.geo.bins]

    def spectrum(self, true, pred):
        def coefficients(field):
            shifted = field - np.sum(field * self.window) / self.window.sum()
            return np.fft.fft2(shifted * self.window, norm='ortho')[self.frequency_mask]

        a, b = coefficients(true), coefficients(pred)
        counts = self.frequency_counts
        def shell_average(values):
            shell = np.bincount(self.frequency_bins, weights=values, minlength=len(counts))
            return np.divide(shell, counts, out=np.full(len(counts), np.nan), where=counts > 0)

        scale = np.mean(self.window**2)
        pa = shell_average(np.abs(a)**2) / scale
        pb = shell_average(np.abs(b)**2) / scale
        cross = shell_average((a * np.conj(b)).real) / scale
        den = np.sqrt(pa * pb)
        ratio = np.divide(pb, pa, out=np.full_like(pa, np.nan), where=pa > 1e-24)
        agreement = np.divide(cross, den, out=np.full_like(pa, np.nan), where=(pa > 1e-24) & (pb > 1e-24))
        agreement = np.clip(agreement, -1., 1.)
        return np.column_stack((pa, pb, ratio, agreement))

    def measure(self, x, y, p, full=True):
        x, y, p = (np.asarray(a, dtype=float) for a in (x, y, p))
        scores = score_map(x, y, p, self.geo)
        error = p - y
        true = (y - x) / x
        pred = (p - x) / x
        angular = stable_correlation(self.angular(true), self.angular(pred))
        whole = stable_correlation(true, pred)
        core = self.regions[0][1]
        central = 100 * error[core].sum() / x[core].sum()
        scores.update(core_relative_mae_pp=100 * np.mean(np.abs(error[core]) / x[core]),
                      central_bias_pp=central, absolute_central_bias_pp=abs(central),
                      delta_correlation=None if np.isnan(whole) else whole,
                      angular_correlation=None if np.isnan(angular) else angular)
        if not full:
            return scores

        log_error = np.log10(p) - np.log10(y)
        regions = []
        for _, mask in self.regions:
            if not mask.any():
                regions.append((np.nan,) * 6)
                continue
            regions.append((np.abs(log_error[mask]).mean(), 100 * np.mean(np.abs(error[mask]) / y[mask]),
                            error[mask].mean(), 100 * np.mean(np.abs(error[mask]) / x[mask]),
                            100 * error[mask].sum() / x[mask].sum(),
                            100 * abs(error[mask].sum()) / y[mask].sum()))
        xd, yd, pd = self.geo.profile(np.stack((x, y, p)))
        residual = 100 * (pd - yd) / xd
        radial = np.column_stack((100 * (yd - xd) / xd, 100 * (pd - xd) / xd, residual, np.abs(residual)))
        enclosed = []
        for mask in self.enclosed:
            signed = 100 * error[mask].sum() / y[mask].sum()
            enclosed.append((signed, abs(signed)))
        correlations = [(whole, angular)]
        for sigma in SCALES[1:]:
            a, b = (gaussian_filter(field, sigma=sigma, mode='reflect') for field in (true, pred))
            correlations.append((stable_correlation(a, b), stable_correlation(self.angular(a), self.angular(b))))
        return scores, tuple(map(np.asarray, (regions, radial, enclosed, correlations, self.spectrum(true, pred))))


def load_predictions(path, partition, cache=None, fold=None, models=None):
    with np.load(path, allow_pickle=False) as archive:
        x, y = archive['cdm'], archive['sidm_true']
        if x.ndim != 3 or not len(x) or y.shape != (len(x), 3, *x.shape[-2:]):
            raise ValueError('Expected CDM [N,H,W] and SIDM [N,3,H,W]')
        if 'partition' in archive and archive['partition'].item() != partition:
            raise ValueError('Prediction partition does not match the requested analysis')
        if partition == 'validation' and 'partition' not in archive and cache is None:
            raise ValueError('Legacy validation archives require a cache and fold for verification')
        meta = {key: archive[key] for key in IDENTIFIERS if key in archive}
        if any(key not in meta for key in IDENTIFIERS[:3]) or any(v.shape != (len(x),) for v in meta.values()):
            raise ValueError('Missing or invalid prediction sample identifiers')
        if len(np.unique(meta['row'])) != len(x) or len(set(zip(meta['halo'], meta['projection']))) != len(x):
            raise ValueError('Duplicate prediction sample identifiers')
        if any(key in meta and not np.isfinite(meta[key]).all() for key in ('redshift', 'mass')):
            raise ValueError('Nonfinite prediction metadata')
        names = list(models) if models else [k for k in ('identity', 'random_forest', 'cnn', 'unet') if k in archive]
        if not names:
            reserved = {*IDENTIFIERS, 'cdm', 'sidm_true', 'partition', 'protocol_id'}
            names = [k for k in archive.files if k not in reserved and not k.startswith('delta_')
                     and archive[k].shape == y.shape]
        if not names:
            raise ValueError('No prediction arrays found')
        predictions = {name: archive[name] for name in names}
        if any(p.shape != y.shape for p in predictions.values()):
            raise ValueError('A prediction does not match the SIDM target shape')
    if cache is not None:
        maps, cohort, _ = load_cache(cache)
        if partition == 'validation' and fold not in range(5):
            raise ValueError('Cache-backed validation requires --fold 0..4')
        expected = np.flatnonzero(cohort['fold'] == (-1 if partition == 'test' else fold))
        lookup = {row: ix for ix, row in zip(expected, cohort['row'][expected])}
        if not set(meta['row']).issubset(lookup):
            raise ValueError('Archive includes rows outside the requested partition')
        indices = np.asarray([lookup[r] for r in meta['row']])
        for key in IDENTIFIERS[1:]:
            values = cohort[key][indices]
            if key == 'halo' and key in meta and 'match_id' in cohort:
                if np.array_equal(meta[key], cohort['match_id'][indices]):
                    meta[key] = values
            if key in meta and not np.array_equal(meta[key], values):
                raise ValueError(f'Prediction metadata differs from cache for {key}')
            meta[key] = values
        for start in range(0, len(x), 32):
            subset = indices[start:start+32]
            if not (np.array_equal(x[start:start+32], maps[subset, 0]) and
                    np.array_equal(y[start:start+32], maps[subset, 1:])):
                raise ValueError('CDM or SIDM arrays differ from the requested cache rows')
    return x, y, meta, predictions


def save_predictions(path, maps, meta, indices, predictions, partition='validation', protocol_id=''):
    np.savez_compressed(path, cdm=maps[indices, 0], sidm_true=maps[indices, 1:], partition=partition,
                        protocol_id=protocol_id, **{key: meta[key][indices] for key in IDENTIFIERS}, **predictions)


def scalar_summary(records, metrics):
    summary = {}
    for name in metrics:
        groups = grouped_values(records, name)
        summary[name] = float(np.mean(list(groups.values()))) if groups else None
    return summary


def validation_metrics(x, y, pred, meta, geo):
    diag = Diagnostics(geo)
    metrics = (*OBJECTIVES, 'central_bias_pp')
    records = [dict(halo=str(h), redshift=float(z), sigma=sigma, **diag.measure(a, b, c, full=False))
               for a, targets, preds, h, z in zip(x, y, pred, meta['halo'], meta['redshift'])
               for b, c, sigma in zip(targets, preds, SIGMAS)]
    return dict(overall=scalar_summary(records, metrics),
                strata=[dict(redshift=z, sigma=sigma, **scalar_summary(
                    [r for r in records if (z is None or r['redshift'] == z) and (sigma is None or r['sigma'] == sigma)],
                    metrics)) for z in [None, *sorted(set(meta['redshift'].tolist()))]
                    for sigma in [None, *SIGMAS] if z is not None or sigma is not None],
                undefined={metric: sum(r[metric] is None for r in records) for metric in metrics},
                n_maps=len(x), n_halos=len(set(meta['halo'])))


def stratify(meta):
    n = len(meta['row'])
    yield 'all', 'all', np.ones(n, dtype=bool)
    if 'redshift' in meta:
        for z in np.unique(meta['redshift']):
            yield 'redshift', str(z), meta['redshift'] == z
    if 'mass' in meta:
        _, unique = np.unique(meta['halo'], return_index=True)
        cuts = np.unique(np.quantile(meta['mass'][unique], [1/3, 2/3]))
        for i, (low, high) in enumerate(zip(np.r_[-np.inf, cuts], np.r_[cuts, np.inf])):
            mask = (meta['mass'] >= low) & (meta['mass'] < high)
            if mask.any():
                yield 'cdm_log10_mass_tercile', f'{i + 1} [{low:.6g}, {high:.6g})', mask


def aggregate_vectors(values, halos):
    """Average within halo component-wise, then across contributing halos."""
    _, index = np.unique(halos, return_inverse=True)
    sums = np.zeros((index.max()+1, *values.shape[1:]))
    counts = np.zeros_like(sums, dtype=np.int32)
    finite = np.isfinite(values)
    np.add.at(sums, index, np.where(finite, values, 0.))
    np.add.at(counts, index, finite)
    averages = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    halos_used = (counts > 0).sum(0)
    means = np.divide(averages.sum(0), halos_used, out=np.full(values.shape[1:], np.nan), where=halos_used > 0)
    return means, finite.sum(0), halos_used


def diagnose(path, out, partition, bin_width=2, cache=None, fold=None, models=None):
    x, y, meta, predictions = load_predictions(path, partition, cache, fold, models)
    return diagnose_arrays(x, y, meta, predictions, out, partition, bin_width)


def diagnose_arrays(x, y, meta, predictions, out, partition, bin_width=2):
    geo = Geometry(x.shape[-2:], bin_width)
    diag = Diagnostics(geo)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    axes = [
        ('regions', [dict(region=name, pixels_per_map=int(mask.sum())) for name, mask in diag.regions],
         ('log10_mae', 'pixel_mape_pct', 'signed_bias', 'relative_change_mae_pp',
          'signed_annular_residual_pp', 'mass_sum_error_pct')),
        ('radial', [dict(radius_pixels=float(r), pixels_per_map=int(n)) for r, n in zip(geo.centers, geo.counts)],
         ('true_change_pp', 'predicted_change_pp', 'signed_residual_pp', 'absolute_error_pp')),
        ('enclosed', [dict(radius_pixels=r, pixels_per_map=int(m.sum())) for r, m in zip(ENCLOSED, diag.enclosed)],
         ('signed_mass_error_pct', 'absolute_mass_error_pct')),
        ('correlation', [dict(smoothing_pixels=r) for r in SCALES], ('spatial', 'angular')),
        ('power', [dict(frequency_low=float(a), frequency_high=float(b), modes=int(n))
                   for a, b, n in zip(diag.frequency_edges[:-1], diag.frequency_edges[1:], diag.frequency_counts)],
         ('true_power', 'predicted_power', 'power_ratio', 'normalized_real_cross_power')),
    ]
    scalar_names = (*OBJECTIVES, 'central_bias_pp')
    tables = {name: [] for name, _, _ in axes}
    tables['summary'] = []
    for model, prediction in predictions.items():
        collected = [[diag.measure(a, truth[c], p[c]) for a, truth, p in zip(x, y, prediction)]
                     for c in range(len(SIGMAS))]
        for sigma, measurements in zip(SIGMAS, collected):
            scalars = np.array([[np.nan if scores[k] is None else scores[k] for k in scalar_names]
                                for scores, _ in measurements])
            arrays = [np.stack(a) for a in zip(*(arr for _, arr in measurements))]
            for dimension, stratum, mask in stratify(meta):
                header = dict(model=model, sigma=sigma, partition=partition, stratum=dimension,
                              group=stratum, n_maps=int(mask.sum()))
                names_and_values = [('summary', [{}], scalar_names, scalars[:, None, :]),
                                    *((name, coords, keys, values) for (name, coords, keys), values in zip(axes, arrays))]
                for name, coords, keys, values in names_and_values:
                    means, counts, n_halos = aggregate_vectors(values[mask], meta['halo'][mask])
                    for i, coordinate in enumerate(coords):
                        for j, metric in enumerate(keys):
                            value = means[i, j]
                            pixels = coordinate.get('pixels_per_map')
                            tables[name].append(dict(**header, **coordinate, metric=metric,
                                mean=float(value) if np.isfinite(value) else None,
                                n_valid_maps=int(counts[i, j]), n_halos=int(n_halos[i, j]),
                                n_pixels=None if pixels is None else int(counts[i, j])*pixels))
    for name, records in tables.items():
        write_csv(out/f'{name}.csv', records)
    representative = int(np.argsort(meta['row'])[len(x)//2])
    write_json(out/'diagnostics.json', dict(partition=partition, n_maps=len(x), models=list(predictions),
        representative_row=int(meta['row'][representative]), geometry=geo.describe(),
        correlation='Undefined near-constant fields are excluded component-wise; CSVs include valid map and halo counts.',
        mass_bins='Quantiles of one CDM log10_M200 per halo in the diagnosed cohort; descriptive only.',
        spectral_window='Separable Hann after removal of the window-weighted mean; full orthonormal FFT.'))
    plot_diagnostics(out, tables, x[representative], y[representative],
                     {k: v[representative] for k, v in predictions.items()})


def plot_diagnostics(out, tables, x, y, predictions):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    models = list(predictions)
    colors = dict(zip(models, plt.get_cmap('tab10').colors))
    for table, metrics, coord, xlabel in (
        ('radial', ('true_change_pp', 'predicted_change_pp', 'signed_residual_pp', 'absolute_error_pp'), 'radius_pixels', 'Radius (pixels)'),
        ('correlation', ('spatial', 'angular'), 'smoothing_pixels', 'Gaussian smoothing σ (pixels)'),
        ('power', ('true_power', 'predicted_power', 'power_ratio', 'normalized_real_cross_power'), 'frequency_high', 'Frequency (cycles/pixel)'),
    ):
        fig, axes = plt.subplots(len(metrics), 3, figsize=(12, 2.7*len(metrics)), squeeze=False, layout='constrained')
        selected = [r for r in tables[table] if r['stratum'] == 'all']
        for row, metric in enumerate(metrics):
            for col, sigma in enumerate(SIGMAS):
                ax = axes[row, col]
                truth = metric in ('true_change_pp', 'true_power')
                for model in (models[:1] if truth else models):
                    subset = [r for r in selected if r['model'] == model and r['sigma'] == sigma and r['metric'] == metric]
                    coord_values = ([(r['frequency_low'] + r['frequency_high'])/2 for r in subset]
                                    if table == 'power' else [r[coord] for r in subset])
                    ax.plot(coord_values, [r['mean'] if r['mean'] is not None else np.nan for r in subset],
                            color='black' if truth else colors.get(model), label='Matched SIDM' if truth else model)
                if not any(np.isfinite(line.get_ydata()).any() for line in ax.lines):
                    ax.text(.5, .5, 'Undefined for all maps', transform=ax.transAxes, ha='center', va='center')
                if table == 'correlation':
                    ax.set(xlim=(0, 8), xticks=SCALES, ylim=(-1.02, 1.02))
                elif table == 'power':
                    ax.set_xlim(0, .5)
                    if metric == 'normalized_real_cross_power':
                        ax.set_ylim(-1.02, 1.02)
                if row == 0:
                    ax.set_title(f'SIDM {sigma:g}')
                if col == 0:
                    ax.set_ylabel(metric.replace('_', ' '))
                if row == len(metrics)-1:
                    ax.set_xlabel(xlabel)
                if metric in ('true_power', 'predicted_power') and any(np.any(line.get_ydata() > 0) for line in ax.lines):
                    ax.set_yscale('log')
                if col == 2 and (row == 0 or row == 1 and table in ('radial', 'power')):
                    ax.legend(fontsize=8)
        fig.savefig(out/f'{table}.png', dpi=140)
        plt.close(fig)

    fig, axes = plt.subplots(1 + 2*len(models), 3, figsize=(9, 2.5*(1+2*len(models))),
                             squeeze=False, layout='constrained')
    truth = (y-x)/x
    changed = {name: (p-x)/x for name, p in predictions.items()}
    correction = np.concatenate([truth, *changed.values()])
    residual = np.concatenate([p-truth for p in changed.values()])
    limits = [max(np.quantile(np.abs(a), .99), 1e-12) for a in (correction, residual)]
    correction_axes, residual_axes = [], []
    for col, sigma in enumerate(SIGMAS):
        axes[0, col].set_title(f'SIDM {sigma:g}')
        panels = [('Matched SIDM', truth[col], 0)]
        for name, p in changed.items():
            panels.extend([(name, p[col], 0), (f'{name} residual', p[col]-truth[col], 1)])
        for row, (label, image, component) in enumerate(panels):
            ax = axes[row, col]
            mappable = ax.imshow(image, cmap='coolwarm', vmin=-limits[component], vmax=limits[component])
            (residual_axes if component else correction_axes).append((ax, mappable))
            ax.set(xticks=[], yticks=[])
            if col == 0:
                ax.set_ylabel(label)
    for panels, label in ((correction_axes, 'Relative change vs CDM'), (residual_axes, 'Relative residual vs CDM')):
        fig.colorbar(panels[0][1], ax=[ax for ax, _ in panels], label=label, shrink=.7)
    fig.savefig(out/'representative.png', dpi=140)
    plt.close(fig)


def ensemble(unet_path, rf_path, out, space='linear', cache=None, fold=None, bin_width=2):
    if space not in ('linear', 'log'):
        raise ValueError('Ensemble averaging space must be linear or log')
    x, y, meta, unet = load_predictions(unet_path, 'validation', cache, fold, ['unet'])
    rx, ry, rm, rf = load_predictions(rf_path, 'validation', cache, fold, ['random_forest'])
    if meta.keys() != rm.keys() or not all(np.array_equal(meta[k], rm[k]) for k in meta):
        raise ValueError('Ensemble inputs must have identical ordered validation samples')
    if not np.array_equal(x, rx) or not np.array_equal(y, ry):
        raise ValueError('Ensemble inputs disagree on CDM and matched truth')
    a, b = unet['unet'], rf['random_forest']
    if not all(np.isfinite(p).all() and (p > 0).all() for p in (a, b)):
        raise ValueError('Ensemble requires positive finite native predictions')
    if space == 'log':
        a, b = np.log10(a), np.log10(b)
    geo = Geometry(x.shape[-2:], bin_width)
    records = []
    for weight in (0., .25, .5, .75, 1.):
        p = weight*a + (1-weight)*b
        if space == 'log':
            p = np.power(10., p)
        records.append(dict(unet_weight=weight, **validation_metrics(x, y, p, meta, geo)))
    choice = min(records, key=lambda r: (r['overall']['log10_mae'], -r['unet_weight']))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/'ensemble.json', dict(partition='validation', averaging_space=space,
        selected_unet_weight=choice['unet_weight'], selection_metric='log10_mae',
        combinations=records))
    write_csv(out/'ensemble.csv', [dict(unet_weight=r['unet_weight'], **r['overall']) for r in records])
