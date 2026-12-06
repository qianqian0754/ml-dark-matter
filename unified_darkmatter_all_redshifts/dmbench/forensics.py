"""Scientific decomposition and strictly development-only oracle diagnostics."""
from itertools import combinations
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import gaussian_filter

from .data import load_cache, partitions
from .diagnostics import Diagnostics, SCALES, diagnose_arrays, scalar_summary, stable_correlation
from .geometry import Geometry
from .io import SIGMAS, digest, load_source, read_json, write_csv, write_json
from .models import conditioning_keys
from .morphology import Registration, morphology
from .neural import load, predict, seed_all
from .pipeline import fingerprint


def log_correction(x, y):
    return np.log10(y) - np.log10(x)


def split_annular(q, geo):
    """A radial map supported on the disk and its exact complement on the square."""
    radial = np.zeros_like(q, dtype=float)
    radial[..., geo.disk] = geo.profile(q)[..., geo.bins]
    return radial, q-radial


def scale_components(q):
    smooth = [q, *(gaussian_filter(q, sigma, mode='reflect') for sigma in (1, 2, 4, 8))]
    bands = [smooth[-1], *(smooth[i]-smooth[i+1] for i in range(3, -1, -1))]
    return np.stack(bands)


BAND_NAMES = ('coarse_8', 'band_4_8', 'band_2_4', 'band_1_2', 'fine_below_1')


def rescale_annuli(prediction, radial_source, geometry, strength=1.):
    """Use only inputs supplied by the caller, with an arithmetic blend of annular masses."""
    current, requested = geometry.profile(np.stack((prediction, radial_source)))
    output = np.array(prediction, dtype=float, copy=True)
    scale = 1 + strength*(requested/current-1)
    output[geometry.disk] *= scale[geometry.bins]
    return output


def oracle_variants(x, y, p, geo):
    """Target-dependent transforms. This entry point is called only by development analysis."""
    for strength in (.25, .5, .75, 1.):
        yield f'linear_radial_{strength:g}', rescale_annuli(p, y, geo, strength)
    tq, pq = log_correction(x, y), log_correction(x, p)
    _, true_angular = split_annular(tq, geo)
    radial, _ = split_annular(pq, geo)
    q = pq.copy()
    q[geo.disk] = (radial + true_angular)[geo.disk]
    yield 'perfect_nonradial_log', x * np.power(10., q)
    for name, true_band, pred_band in zip(BAND_NAMES, scale_components(tq), scale_components(pq)):
        yield f'scale_{name}', x * np.power(10., pq+true_band-pred_band)


def corr(a, b):
    value = stable_correlation(a, b)
    return None if not np.isfinite(value) else float(value)


def ratio(a, b):
    return float(a / b) if b > 1e-24 else None


def component_scores(x, y, p, geo, freq_masks):
    a, b = (log_correction(x, m) for m in (y, p))
    ar, aa = split_annular(a, geo)
    br, ba = split_annular(b, geo)
    whole_var = np.var(a[geo.disk])
    components = [
        dict(component='annular', mae_dex=float(np.abs(ar[geo.disk]-br[geo.disk]).mean()),
             correlation=corr(geo.profile(a), geo.profile(b)), true_variance=float(np.var(ar[geo.disk])),
             predicted_variance=float(np.var(br[geo.disk])),
             variance_share=ratio(np.var(ar[geo.disk]), whole_var)),
        dict(component='angular', mae_dex=float(np.abs(aa[geo.disk]-ba[geo.disk]).mean()),
             correlation=corr(aa[geo.disk], ba[geo.disk]), true_variance=float(np.var(aa[geo.disk])),
             predicted_variance=float(np.var(ba[geo.disk])),
             variance_share=ratio(np.var(aa[geo.disk]), whole_var)),
    ]
    if (~geo.disk).any():
        outside = ~geo.disk
        components.append(dict(component='outside_disk', mae_dex=float(np.abs(a[outside]-b[outside]).mean()),
                               correlation=corr(a[outside], b[outside]), true_variance=float(np.var(a[outside])),
                               predicted_variance=float(np.var(b[outside])), variance_share=None))
    scales = []
    # Relative corrections match the existing spatial metric.
    true, pred = y/x-1, p/x-1
    for sigma in SCALES:
        t, q = (gaussian_filter(field, sigma, mode='reflect') if sigma else field for field in (true, pred))
        _, ta = split_annular(t, geo)
        _, qa = split_annular(q, geo)
        scales.append(dict(scale=sigma, correlation=corr(t, q), relative_mae_pp=100*float(np.abs(t-q).mean()),
                           angular_correlation=corr(ta[geo.disk], qa[geo.disk]),
                           variance_ratio=ratio(np.var(q), np.var(t))))
    residual = np.abs(np.fft.fft2(b-a, norm='ortho'))**2
    frequency = [dict(band=name, residual_energy_share=ratio(residual[mask].sum(), residual.sum()),
                      residual_mse_dex2=float(residual[mask].sum()/a.size)) for name, mask in freq_masks]
    return components, scales, frequency


ZONES = (('core', 0, 2), ('inner', 2, 5), ('middle', 5, 15), ('outer', 15, 30), ('far_outer', 30, 50))


def localization(x, y, p, geo):
    logx = np.log10(x)
    gradient = np.hypot(*np.gradient(logx))
    mean = gaussian_filter(logx, 2., mode='reflect')
    std = np.sqrt(np.maximum(gaussian_filter(logx**2, 2., mode='reflect')-mean**2, 0.))
    error = np.abs(log_correction(y, p))
    mape = 100*np.abs(p-y)/y
    features = [('radius', label, (geo.radius >= a) & (geo.radius < b)) for label, a, b in ZONES]
    features.append(('radius', 'corner', geo.radius >= 50))
    for name, value in (('cdm_log_density', logx), ('cdm_log_gradient', gradient), ('cdm_local_log_std', std)):
        # Stable rank quartiles ensure a partition even on maps with quantized values.
        for i, indices in enumerate(np.array_split(np.argsort(value.ravel(), kind='stable'), 4)):
            mask = np.zeros(x.size, dtype=bool)
            mask[indices] = True
            features.append((name, f'Q{i+1}', mask.reshape(x.shape)))
    for feature, label, mask in features:
        n = int(mask.sum())
        yield dict(feature=feature, bin=label, pixels=n, area_fraction=n/x.size,
                   log_mae_dex=float(error[mask].mean()) if n else None,
                   pixel_mape_pct=float(mape[mask].mean()) if n else None,
                   log_error_share=float(error[mask].sum()/error.sum()) if error.sum() else None,
                   log_mae_contribution_dex=float(error[mask].sum()/x.size))


def groups(records, axes, metrics):
    bucket = {}
    for r in records:
        key = tuple(r[k] for k in axes)
        bucket.setdefault(key, []).append(r)
    for key, subset in sorted(bucket.items()):
        yield dict(zip(axes, key), halos=len({r['halo'] for r in subset}), **scalar_summary(subset, metrics))


def compact(rows, axes, metrics):
    return [*groups(rows, axes, metrics), *groups(rows, (*axes, 'sigma'), metrics),
            *groups(rows, (*axes, 'sigma', 'redshift'), metrics),
            *groups(rows, (*axes, 'sigma', 'mass_group'), metrics)]


def label_mass(metadata):
    halos, indices = np.unique(metadata['halo'], return_index=True)
    cuts = np.quantile(metadata['mass'][indices], [1/3, 2/3])
    return np.searchsorted(cuts, metadata['mass'], side='right') + 1


def select_examples(rows):
    """Rotate error quantile over redshift, cross-section and CDM mass tercile."""
    selected = []
    for iz, z in enumerate(sorted({r['redshift'] for r in rows})):
        for j, (label, quantile) in enumerate((('low', .1), ('typical', .5), ('high', .9))):
            sigma = SIGMAS[(iz+j) % 3]
            mass = (iz+2*j) % 3 + 1
            pool = [r for r in rows if r['redshift'] == z and r['sigma'] == sigma and r['mass_group'] == mass]
            if not pool:
                pool = [r for r in rows if r['redshift'] == z and r['sigma'] == sigma]
            pool.sort(key=lambda r: (r['log10_mae'], r['row']))
            selected.append(dict(selection=label, requested_mass_tercile=mass,
                                 **pool[round(quantile*(len(pool)-1))]))
    return selected


def example_figure(path, x, y, p, title):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 4, figsize=(11, 8), layout='constrained')
    mass = [np.log10(a) for a in (x, y, p)]
    low, high = np.quantile(np.concatenate(mass), [.01, .99])
    for ax, a, label in zip(axes[0, :3], mass, ('CDM', 'Matched SIDM', 'Predicted SIDM')):
        image = ax.imshow(a, vmin=low, vmax=high, cmap='magma')
        ax.set_title(label)
    fig.colorbar(image, ax=axes[0, :3], label='log10 native mass', shrink=.85)
    panels = (('Native difference', y-x, p-x), ('Relative correction', y/x-1, p/x-1),
              ('Log-ratio correction', log_correction(x, y), log_correction(x, p)))
    for (label, a, b), pair in zip(panels, (axes[1, :2], axes[1, 2:], axes[2, :2])):
        limit = max(float(np.quantile(np.abs(np.stack((a, b))), .99)), 1e-12)
        for ax, field, prefix in zip(pair, (a, b), ('True', 'Predicted')):
            image = ax.imshow(field, vmin=-limit, vmax=limit, cmap='RdBu_r')
            ax.set_title(f'{prefix} {label.lower()}', fontsize=9)
        fig.colorbar(image, ax=pair, shrink=.74)
    error = log_correction(y, p)
    limit = max(float(np.quantile(np.abs(error), .99)), 1e-12)
    ax = axes[2, 2]
    image = ax.imshow(error, vmin=-limit, vmax=limit, cmap='RdBu_r')
    ax.set_title('Signed prediction error (dex)', fontsize=9)
    fig.colorbar(image, ax=ax, shrink=.74)
    axes[0, 3].axis('off')
    axes[2, 3].axis('off')
    fig.suptitle(title, fontsize=11)
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
    fig.savefig(path, dpi=145)
    plt.close(fig)


def plot_forensics(out, tables):
    import matplotlib.pyplot as plt

    for key, index, fields in (
        ('scales', 'scale', ('relative_mae_pp', 'correlation', 'angular_correlation', 'variance_ratio')),
        ('localization', 'bin', ('log_mae_dex', 'log_error_share')),
        ('components', 'component', ('mae_dex', 'correlation', 'variance_share')),
    ):
        table = [r for r in tables[key] if 'sigma' in r and 'redshift' not in r and 'mass_group' not in r]
        panels = sorted({r['feature'] for r in table}) if key == 'localization' else [None]
        fig, axes = plt.subplots(len(panels), len(fields), figsize=(4*len(fields), 3*len(panels)),
                                 squeeze=False, layout='constrained')
        for feature, row in zip(panels, axes):
            for ax, field in zip(row, fields):
                for sigma in SIGMAS:
                    select = [r for r in table if r['sigma'] == sigma and r.get('feature') == feature]
                    ax.plot([r[index] for r in select], [r[field] if r[field] is not None else np.nan for r in select],
                            marker='o', label=f'SIDM {sigma:g}')
                ax.set_title(field.replace('_', ' '))
                if feature:
                    ax.set_xlabel(feature.replace('_', ' '))
                if key != 'scales':
                    ax.tick_params(axis='x', labelrotation=25)
        axes[0][-1].legend(fontsize=8)
        fig.savefig(out/f'{key}.png', dpi=140)
        plt.close(fig)


def registration_panel(x, y, prediction, meta, count=3):
    """Use fixed evenly spaced CDM-mass ranks in each redshift and a mismatched halo control."""
    registration = Registration(x.shape[-2:])
    for redshift in np.unique(meta['redshift']):
        for projection in (0,):
            candidates = np.flatnonzero((meta['redshift'] == redshift) & (meta['projection'] == projection))
            if len(candidates) < 2:
                continue
            ii = candidates[np.lexsort((meta['row'][candidates], meta['mass'][candidates]))]
            selected = np.unique(np.round(np.linspace(0, len(ii)-1, min(count, len(ii)), endpoint=True)).astype(int))
            for k in selected:
                i = ii[k]
                j = ii[k+1 if k+1 < len(ii) else k-1]
                header = dict(row=int(meta['row'][i]), halo=str(meta['halo'][i]), redshift=float(redshift),
                              control_row=int(meta['row'][j]))
                for c, sigma in enumerate(SIGMAS):
                    for label, moving in (('cdm', x[i]), ('prediction', prediction[i, c]), ('mass_matched_wrong_cdm', x[j])):
                        for method, scores in registration.measure(moving, y[i, c]).items():
                            yield dict(**header, sigma=sigma, input=label, transform=method, **scores)


def cross_section_and_views(x, y, meta, geo):
    """Descriptive paired cross-sections and a same-halo versus mass-matched view control."""
    corrections = log_correction(x[:, None], y)
    radial = geo.profile(corrections)
    core = geo.radius < 2
    core_change = 100 * (y[..., core].sum(-1)/x[:, None, core].sum(-1)-1)
    cross = []
    for i, (q, r) in enumerate(zip(corrections, radial)):
        _, angular = split_annular(q, geo)
        for a, b in combinations(range(3), 2):
            cross.append(dict(halo=str(meta['halo'][i]), redshift=float(meta['redshift'][i]),
                              pair=f'{SIGMAS[a]:g} vs {SIGMAS[b]:g}', log_correction_corr=corr(q[a], q[b]),
                              radial_corr=corr(r[a], r[b]), angular_corr=corr(angular[a, geo.disk], angular[b, geo.disk])))
    views = []
    for i in range(len(x)):
        same_halo = (meta['halo'] == meta['halo'][i]) & (meta['projection'] != meta['projection'][i])
        for j in np.flatnonzero(same_halo):
            controls = np.flatnonzero((meta['halo'] != meta['halo'][i]) & (meta['redshift'] == meta['redshift'][i])
                                      & (meta['projection'] == meta['projection'][j]))
            if not len(controls):
                continue
            k = controls[np.argmin(np.abs(meta['mass'][controls]-meta['mass'][j]))]
            for c, sigma in enumerate(SIGMAS):
                views.append(dict(halo=str(meta['halo'][i]), redshift=float(meta['redshift'][i]), sigma=sigma,
                    same_halo_abs_core_difference_pp=float(abs(core_change[i, c]-core_change[j, c])),
                    matched_other_halo_difference_pp=float(abs(core_change[i, c]-core_change[k, c]))))
    return cross, views


def cdm_features(x, geo):
    lx = np.log10(x)
    return np.column_stack([
        lx.mean((-2, -1)), lx.std((-2, -1)),
        *[lx[:, mask].mean(-1) for mask in (geo.radius < 2, (geo.radius >= 2) & (geo.radius < 5),
                                           (geo.radius >= 5) & (geo.radius < 12))],
    ])


def multi_view_probe(maps, meta):
    """Fixed ridge probe for central redistribution. Multiple views are a distinct input task."""
    geo = Geometry(maps.shape[-2:])
    ix = np.flatnonzero(meta['fold'] >= 0)
    lookup = {row: i for i, row in enumerate(ix)}
    x, y = maps[ix, 0], maps[ix, 1:]
    core = geo.radius < 2
    target = 100*(y[..., core].sum(-1)/x[:, None, core].sum(-1)-1)
    single = cdm_features(x, geo)
    groups_ix = {h: np.flatnonzero(meta['halo'][ix] == h) for h in np.unique(meta['halo'][ix])}
    others = np.empty_like(single)
    for subset in groups_ix.values():
        others[subset] = (single[subset].sum(0)-single[subset])/(len(subset)-1)
    multi = np.column_stack((single, others))
    for fold in range(5):
        tr, va = (np.array([lookup[i] for i in ids]) for ids in partitions(meta, fold))
        for label, features in (('one_projection', single), ('three_projections', multi)):
            mean, std = features[tr].mean(0), features[tr].std(0)
            design = np.column_stack((np.ones(len(ix)), (features-mean)/np.where(std > 1e-12, std, 1.)))
            a = design[tr]
            ridge = np.eye(a.shape[1])
            ridge[0, 0] = 0
            weights = np.linalg.solve(a.T@a+ridge, a.T@target[tr])
            error = np.abs(design[va]@weights-target[va])
            for k, i in enumerate(va):
                for c, sigma in enumerate(SIGMAS):
                    yield dict(model=label, fold=fold, halo=str(meta['halo'][ix[i]]),
                               sigma=sigma, core_change_mae_pp=float(error[k, c]))


def metadata_audit(source, cache):
    _, metadata, cohort = load_cache(cache)
    if digest(source) != cohort['source_sha256']:
        raise ValueError('Metadata source and cache checksums disagree')
    source_meta, _ = load_source(source)
    redshifts = metadata['redshift']
    schema = []
    overlaps = []
    for key, values in sorted(source_meta.items()):
        array = np.asarray(values)
        schema.append(dict(field=key, dtype=str(array.dtype), shape=list(array.shape)))
        if key not in ('match_id', 'fof_cdm', 'idx_combined_cdm'):
            continue
        for a, b in combinations(np.unique(redshifts), 2):
            va = set(array[metadata['row'][redshifts == a]].tolist()) - {-1}
            vb = set(array[metadata['row'][redshifts == b]].tolist()) - {-1}
            overlaps.append(dict(field=key, redshift_a=float(a), redshift_b=float(b),
                                 common=len(va & vb), unique_a=len(va), unique_b=len(vb)))
    return dict(source_sha256=cohort['source_sha256'], fields=schema, id_overlap=overlaps,
                directly_available=['redshift', 'log10_M200_cdm', 'projection index', 'CDM catalog identifiers'],
                unverified_or_missing=['physical center and pixel scale', 'physical projection orientation',
                    'halo radius and concentration', 'shape metadata', 'velocities', 'cross-snapshot lineage'],
                note='CDM-side matching separation and lensing normalization are fields of uncertain inference availability. '
                     'Morphology and concentration proxies are derived from CDM pixels. ID intersections are not lineage.')


def run(cache, indices, prediction, results, model, provenance, source=None, label='development', registration_count=3):
    """Every index is verified as development before any target-dependent operation."""
    maps, meta, cohort = load_cache(cache)
    indices = np.asarray(indices, dtype=int)
    if (len(indices) == 0 or len(set(indices)) != len(indices) or np.any(indices < 0)
            or np.any(indices >= len(maps)) or np.any(meta['fold'][indices] < 0)):
        raise ValueError('Forensics and oracle inputs must be distinct development rows')
    md = {k: v[indices] for k, v in meta.items()}
    x, y = maps[indices, 0], maps[indices, 1:]
    if (prediction.shape != y.shape or not np.isfinite(prediction).all() or not (prediction > 0).all()):
        raise ValueError('Forensics requires aligned positive SIDM predictions')
    geo = Geometry(x.shape[-2:])
    diagnostic = Diagnostics(geo)
    results = Path(results)
    out = results/'stage_02_diagnostics'
    oracle = results/'stage_03_oracles'
    if out.exists() or oracle.exists():
        raise FileExistsError('Diagnostic output directory already exists')
    # Existing annular, enclosed-mass, spatial and spectral outputs are generated by the same implementation.
    diagnose_arrays(x, y, md, {model: prediction}, out, label)
    oracle.mkdir(parents=True)
    write_json(out/'provenance.json', dict(scope=label, model=model, cohorts=cohort['source_sha256'],
        fold_ids=sorted({int(f) for f in md['fold']}), archive=provenance, heldout_scored=False))
    write_json(oracle/'provenance.json', dict(scope=label, input_model=model, target_informed=True,
        deployable=False, interpretation='Sensitivity experiments. Outside-disk annular pixels stay unchanged.'))
    frequency = np.hypot(np.fft.fftfreq(x.shape[-2])[:, None], np.fft.fftfreq(x.shape[-1]))
    bands = [('low', frequency < .06), ('intermediate', (frequency >= .06) & (frequency < .18)),
             ('high', frequency >= .18)]
    tables = {n: [] for n in ('components', 'scales', 'frequency_residual', 'localization', 'morphology', 'oracles', 'cases')}
    mass_groups = label_mass(md)
    from .benchmark import METRICS, halo_records, paired_records
    for i, (a, targets, preds) in enumerate(zip(x, y, prediction)):
        for channel, (sigma, b, c) in enumerate(zip(SIGMAS, targets, preds)):
            header = dict(row=int(md['row'][i]), index=i, channel=channel, halo=str(md['halo'][i]), sigma=sigma,
                          fold=int(md['fold'][i]), mass=float(md['mass'][i]), mass_group=int(mass_groups[i]),
                          redshift=float(md['redshift'][i]), projection=int(md['projection'][i]))
            stats = diagnostic.measure(a, b, c, full=False)
            tables['cases'].append(dict(**header, log10_mae=stats['log10_mae']))
            for key, items in zip(('components', 'scales', 'frequency_residual'), component_scores(a, b, c, geo, bands)):
                tables[key].extend(dict(**header, **item) for item in items)
            tables['localization'].extend(dict(**header, **item) for item in localization(a, b, c, geo))
            for name, moving in (('cdm', a), ('prediction', c)):
                tables['morphology'].append(dict(**header, input=name, **morphology(moving, b, geo)))
            tables['oracles'].append(dict(**header, model='original', **{k: stats[k] for k in METRICS}))
            for name, candidate in oracle_variants(a, b, c, geo):
                score = diagnostic.measure(a, b, candidate, full=False)
                tables['oracles'].append(dict(**header, model=name, **{k: score[k] for k in METRICS}))
    fields = {
        'components': (('component',), ('mae_dex', 'correlation', 'true_variance', 'predicted_variance', 'variance_share')),
        'scales': (('scale',), ('correlation', 'relative_mae_pp', 'angular_correlation', 'variance_ratio')),
        'frequency_residual': (('band',), ('residual_energy_share', 'residual_mse_dex2')),
        'localization': (('feature', 'bin'), ('pixels', 'area_fraction', 'log_mae_dex', 'pixel_mape_pct',
                                           'log_error_share', 'log_mae_contribution_dex')),
        'morphology': (('input',), ('centroid_offset_px', 'ellipticity_difference', 'axis_rotation_deg')),
    }
    summaries = {k: compact(tables[k], axes, metrics) for k, (axes, metrics) in fields.items()}
    for k, table in summaries.items():
        write_csv(out/f'{k}.csv', table)
    raw_localization = tables['localization']
    joint = [dict(r, feature=f"{r['feature']} × redshift × CDM mass")
             for r in groups(raw_localization, ('feature', 'bin', 'redshift', 'mass_group', 'sigma'), fields['localization'][1])]
    write_csv(out/'localization_joint.csv', joint)
    alignment = list(registration_panel(x, y, prediction, md, registration_count))
    if alignment:
        write_csv(out/'registration_per_map.csv', alignment)
        measures = ('before_log_mae', 'aligned_log_mae', 'improvement_dex', 'shift_px', 'local_rms_px', 'fit_converged')
        write_csv(out/'registration.csv', compact([dict(r, mass_group=0) for r in alignment],
                                                 ('input', 'transform'), measures))
        write_csv(oracle/'alignment.csv', list(groups(alignment, ('input', 'transform'), measures)))
    cross, views = cross_section_and_views(x, y, md, geo)
    write_csv(out/'cross_sections.csv', [*groups(cross, ('pair',), ('log_correction_corr', 'radial_corr', 'angular_corr')),
              *groups(cross, ('pair', 'redshift'), ('log_correction_corr', 'radial_corr', 'angular_corr'))])
    if views:
        metrics = ('same_halo_abs_core_difference_pp', 'matched_other_halo_difference_pp')
        write_csv(out/'views_descriptive.csv', [*groups(views, ('sigma',), metrics), *groups(views, ('sigma', 'redshift'), metrics)])
    probes = list(multi_view_probe(maps, meta))
    write_csv(out/'multi_view_probe.csv', [*groups(probes, ('model', 'sigma'), ('core_change_mae_pp',)),
             *groups(probes, ('model', 'sigma', 'fold'), ('core_change_mae_pp',))])
    if source is not None:
        write_json(out/'metadata_audit.json', metadata_audit(source, cache))
    write_csv(oracle/'summary.csv', compact(tables['oracles'], ('model',), METRICS))
    # Full OOF arrays remain in the job directories. Per-halo oracle differences are lightweight.
    oracle_halos = list(halo_records(tables['oracles']))
    write_csv(oracle/'per_halo.csv', oracle_halos)
    paired = list(paired_records(oracle_halos, ('original',)))
    if paired:
        write_csv(oracle/'paired.csv', paired)
    selected = select_examples(tables['cases'])
    write_csv(out/'examples.csv', selected)
    import matplotlib
    matplotlib.use('Agg')
    examples = out/'examples'
    examples.mkdir()
    for r in selected:
        i, c = r['index'], r['channel']
        example_figure(examples/f'{r["row"]}_{r["sigma"]:g}_{r["selection"]}.png', x[i], y[i, c], prediction[i, c],
                       f'{model} · z={r["redshift"]:g} · SIDM {r["sigma"]:g} · {r["selection"]} error')
    plot_forensics(out, summaries)


def screening_replay(cache, screening, results, model='reference', epoch=80, data=None):
    """Replay one verified fold-0 screening checkpoint without retrieving its prediction archive."""
    from .benchmark import compatible_training_hashes, map_scores, write_benchmark_tables
    from .screening import code_hashes

    root = Path(screening)
    state = read_json(root/'screen_plan.json')
    payload = {k: v for k, v in state.items() if k != 'protocol_id'}
    if (state['smoke'] or state['protocol'] != 'improvement' or state['protocol_id'] != fingerprint(payload)
            or state['cohort_hash'] != digest(Path(cache)/'cohort.npz')):
        raise ValueError('Expected a verified full validation screening checkpoint on the same cohort')
    compatible_training_hashes(state['code_hashes'], code_hashes())
    fold = state['validation_fold']
    maps, meta, _ = load_cache(cache)
    tr, va = partitions(meta, fold)
    folder = root/'runs'/model/f'epoch_{epoch:04d}'
    job = next(j for j in state['jobs'] if j['name'] == model)
    report = read_json(folder/'validation.json')
    net, transform, saved = load(folder/'checkpoint.pt', 'cpu')
    if (report['epoch_budget'] != epoch or report['protocol_id'] != state['protocol_id']
            or saved['config'] != job['config'] or saved['radial_weight'] != job['radial_weight']
            or saved['train_rows'] != job['train_rows'] or saved['validation_rows'] != job['validation_rows']
            or saved['train_rows'] != meta['row'][tr].tolist() or saved['validation_rows'] != meta['row'][va].tolist()):
        raise ValueError('Screening checkpoint does not belong to the requested fold and experiment')
    cfg = saved['config']
    seed_all(saved['seed'], cfg['threads'])
    geo = Geometry(maps.shape[-2:])
    x, y = maps[va, 0], maps[va, 1:]
    md = {k: v[va] for k, v in meta.items()}
    inputs = {k: md[k] for k in conditioning_keys(cfg)}
    pred, records, costs = None, [], []
    for name, mode in (('standard', None), ('tta_linear', 'linear'), ('tta_log', 'log')):
        predict(net, x[:cfg['batch_size']], transform, saved['kind'], geo, cfg, metadata={
            k: v[:cfg['batch_size']] for k, v in inputs.items()}, tta=mode)
        began = time.perf_counter()
        p, _ = predict(net, x, transform, saved['kind'], geo, cfg, metadata=inputs, tta=mode)
        costs.append(dict(model=name, fold=fold, inference_seconds=time.perf_counter()-began, device='cpu'))
        records.extend(map_scores(x, y, p, md, geo, name, fold))
        if mode is None:
            pred = p
    # CPU inference may differ from CUDA at round-off level. Reject a mismatched artifact.
    mean = scalar_summary([r for r in records if r['model'] == 'standard'], ('log10_mae',))['log10_mae']
    if abs(mean - report['overall']['log10_mae']) > 2e-6:
        raise ValueError('CPU replay disagrees with the saved screening validation score')
    results = Path(results)
    run(cache, va, pred, results, model, dict(screen_protocol=state['protocol_id'],
        checkpoint_sha256=digest(folder/'checkpoint.pt'), best_epoch=saved['epoch'], replay='CPU',
        saved_validation_log10_mae=report['overall']['log10_mae']), source=data, label='fold_0_screening_replay')
    out = results/'stage_04_inference'
    write_benchmark_tables(out, records, costs, references=('standard',))
    write_json(out/'provenance.json', dict(scope='single fold screening replay', selection='exploratory', heldout_scored=False))
