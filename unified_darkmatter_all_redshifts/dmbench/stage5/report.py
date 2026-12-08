"""Score all matched outer forecasts and render fixed, E1-based examples."""
from pathlib import Path

import numpy as np
import torch

from ..io import SIGMAS, digest, write_csv, write_json
from ..stage4 import locked, publish_directory
from ..stage4_report import example_selection
from ..structure_metrics import StructureEvaluator, halo_metrics, high_pass, means, paired
from .experiment import frozen_predictions, verify_receipt
from .model import OPERATORS, VARIANTS, refine_batch
from .protocol import context, geometry
from .train import replay

METRICS = ('log10_mae', 'pixel_mape_pct', 'radial_change_mae_pp', 'core_relative_mae_pp',
           'central_bias_pp', 'absolute_central_bias_pp', 'delta_correlation', 'delta_l1_skill',
           'hf_mae', 'hf_corr', 'peak_precision', 'peak_recall', 'peak_f1', 'structure_skill')


def by_scope(records):
    yield 'all', halo_metrics(records)
    for sigma in SIGMAS:
        yield sigma, halo_metrics([r for r in records if r['sigma'] == sigma])


def finite_mean(values, axis):
    count = np.isfinite(values).sum(axis=axis)
    return np.divide(np.nansum(values, axis=axis), count, out=np.full(count.shape, np.nan), where=count > 0)


def summarize_spectra(physical, x, y, forecast, halos, model, policy):
    x, y, p = (np.log10(a) for a in (x, y, forecast))
    for field, truth, pred in (('density', y, p), ('correction', y - x[:, None], p - x[:, None])):
        spectra = np.asarray([[physical.spectrum(a, b) for a, b in zip(yt, yp)] for yt, yp in zip(truth, pred)])
        grouped = [spectra[halos == h] for h in np.unique(halos)]
        channels = np.stack([finite_mean(v, axis=0) for v in grouped])
        overall = np.stack([finite_mean(v, axis=(0, 1)) for v in grouped])
        for sigma, v in [('all', overall), *zip(SIGMAS, channels.swapaxes(0, 1))]:
            average = finite_mean(v, axis=0)
            for lo, hi, row in zip(physical.frequency_edges, physical.frequency_edges[1:], average):
                yield dict(model=model, policy=policy, sigma=sigma, field=field, frequency_low=lo,
                           frequency_high=hi, true_power=row[0], predicted_power=row[1],
                           power_ratio=row[2], normalized_real_cross_power=row[3])


def decision(tables, spec, smoke):
    if smoke:
        return dict(status='smoke_only', candidate=None)
    base = tables['h1', 'frozen', 'all']
    candidates = []
    for variant in VARIANTS:
        row = tables[variant, 'best', 'all']
        gain = 100 * (1 - row['log10_mae'] / base['log10_mae'])
        structure = (gain >= -.25 and row['hf_mae'] <= .9 * base['hf_mae']
                     and row.get('peak_f1', 0.) >= base.get('peak_f1', 0.) + .02
                     and row.get('structure_skill', -np.inf) >= base.get('structure_skill', np.inf) + .03)
        candidates.append(dict(model=variant, log_mae_relative_gain_pct=gain,
                               reaches_primary_target=gain >= spec['promotion_gain_pct'],
                               reaches_ambitious_target=gain >= spec['ambitious_gain_pct'], structure_gate=structure))
    eligible = [r for r in candidates if r['reaches_primary_target'] or r['structure_gate']]
    best = max(eligible, key=lambda r: r['log_mae_relative_gain_pct'])['model'] if eligible else None
    return dict(status='review_one_candidate' if best else 'retain_existing_deterministic_model',
                candidate=best, comparisons=candidates, full_validation_launched=False)


def matched_examples(dest, cases, rows, x, y, forecasts, gates, geo):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    dest.mkdir()
    for case in cases:
        n = int(np.searchsorted(rows, case['row']))
        k = SIGMAS.index(case['sigma'])
        fields = {'CDM': x[n], 'True SIDM': y[n, k],
                  **{name: forecast[n, k] for name, forecast in forecasts.items()}}
        logs = {name: np.log10(field) for name, field in fields.items()}
        truth = logs['True SIDM']
        density_limits = np.percentile(truth, [1, 99])
        error_limit = max(.01, np.percentile([np.abs(z-truth) for z in logs.values()], 99))
        hf = {name: high_pass(z) for name, z in logs.items()}
        hf_limit = max(.01, np.percentile([np.abs(z) for z in hf.values()], 99))
        fig, axs = plt.subplots(4, len(fields), figsize=(18, 10), layout='constrained')
        for i, (name, field) in enumerate(fields.items()):
            axs[0, i].set_title(name)
            density_image = axs[0, i].imshow(logs[name], vmin=density_limits[0], vmax=density_limits[1], cmap='magma')
            error_image = axs[1, i].imshow(logs[name]-truth, cmap='RdBu_r', vmin=-error_limit, vmax=error_limit)
            hf_image = axs[2, i].imshow(hf[name], cmap='RdBu_r', vmin=-hf_limit, vmax=hf_limit)
            axs[3, i].semilogy(geo.centers, geo.profile(fields['True SIDM']), color='black', label='True SIDM')
            axs[3, i].semilogy(geo.centers, geo.profile(field), color='tab:orange', label=name)
            axs[3, i].set(xlabel='Radius (px)', xlim=(0, 50))
            if not i:
                axs[3, i].set_ylabel('Annular mean density')
                axs[3, i].legend(fontsize=8)
            for ax in axs[:3, i]:
                ax.set(xticks=[], yticks=[])
        for image, axis, label in ((density_image, axs[0], 'Log density (dex)'),
                                    (error_image, axs[1], 'Signed error (dex)'),
                                    (hf_image, axs[2], 'High-pass density (dex)')):
            fig.colorbar(image, ax=axis, label=label, shrink=.8)
        prefix = f'{case["row"]}_{case["sigma"]:g}_{case["quantile"]}'
        fig.suptitle(f'Fold {case["fold"]}, row {case["row"]}, cross section {case["sigma"]:g}')
        fig.savefig(dest / f'{prefix}.png', dpi=110)
        plt.close(fig)

        fig, axs = plt.subplots(len(gates), 5, figsize=(11, 4.8), squeeze=False, layout='constrained')
        for i, (name, layers) in enumerate(gates.items()):
            fields = [*layers['weights'][n, k], layers['gate'][n, k]]
            for ax, panel, label in zip(axs[i], fields, [*(f'Sigma {s:g} px' for s in OPERATORS), 'Fusion gate']):
                view = ax.imshow(panel, vmin=0, vmax=1, cmap='viridis')
                ax.set(title=label, xticks=[], yticks=[])
            axs[i, 0].set_ylabel(name)
        fig.colorbar(view, ax=axs, label='Weight or gate')
        fig.savefig(dest / f'{prefix}_operators.png', dpi=110)
        plt.close(fig)


def report(cache, out, destination):
    state, maps, meta, groups = context(cache, out)
    indices, e1, h1, frozen = frozen_predictions(out, state, meta, groups)
    outer, fold = groups['outer'], state['spec']['outer_fold']
    row = meta['row'][outer]
    where = np.searchsorted(indices, outer)
    forecasts = {('e1', 'frozen'): e1[where], ('h1', 'frozen'): h1[where]}
    source, paths = {}, {}
    for variant in VARIANTS:
        folder = Path(out) / variant
        checkpoint = folder / 'latest.pt'
        marker = verify_receipt(folder / 'forecast', state)
        if (marker['frozen_hash'] != frozen['artifacts']['predictions.npz']
                or digest(checkpoint) != marker['checkpoint_sha256'] or marker['rows'] != row.tolist()):
            raise ValueError('Expected exact outer forecasts from the frozen refinement run')
        with np.load(folder / 'forecast' / 'predictions.npz', allow_pickle=False) as arrays:
            if not np.array_equal(arrays['row'], row):
                raise ValueError('Outer predictions are misaligned')
            for policy in ('best', 'final'):
                forecasts[variant, policy] = arrays[policy]
        source[variant], paths[variant] = marker, checkpoint

    # Outer targets are first read only after all matched forecasts are complete.
    x, y = maps[outer, 0], maps[outer, 1:]
    md = {key: value[outer] for key, value in meta.items()}
    geo = geometry(state)
    evaluator = StructureEvaluator(x, y, geo)
    data, halos, table, spectra = {}, {}, {}, []
    for (name, policy), p in forecasts.items():
        records = list(evaluator.score(p, md))
        data[name, policy] = [dict(model=name, policy=policy, fold=fold, **r) for r in records]
        for scope, group in by_scope(records):
            halos[name, policy, scope] = group
            table[name, policy, scope] = means(group)
        spectra.extend(summarize_spectra(evaluator.physical, x, y, p, md['halo'], name, policy))
    intervals, per_halo = [], []
    for (name, policy, scope), group in halos.items():
        identifiers = dict(model=name, policy=policy, sigma=scope, fold=fold)
        per_halo.extend(dict(**identifiers, halo=h, **{k: row.get(k) for k in METRICS}) for h, row in group.items())
        comparisons = ('e1',) if name == 'h1' else ('e1', 'h1')
        for reference in comparisons if name != 'e1' else ():
            intervals.extend(dict(**identifiers, reference=reference, **r)
                             for r in paired(group, halos[reference, 'frozen', scope], METRICS))

    costs = []
    for name in ('e1', 'rf'):
        artifact = verify_receipt(Path(out) / name, state)
        spec = artifact['costs']
        costs.append(dict(model=name, training_seconds=spec['training_seconds'],
                          parameters=spec.get('parameters'), forest_nodes=spec.get('nodes'),
                          inference_ms_per_map=1000*frozen['inference_seconds'][name]/frozen['inference_maps'],
                          storage_bytes=sum(p.stat().st_size for p in (Path(out) / name).iterdir() if p.is_file())))
    base_time = sum(c['inference_ms_per_map'] for c in costs) if any(frozen['alpha']) else costs[0]['inference_ms_per_map']
    base_time += 1000*frozen['inference_seconds']['fusion']/frozen['inference_maps']
    costs.append(dict(model='h1', inference_ms_per_map=base_time,
                      storage_bytes=(Path(out) / 'frozen' / 'predictions.npz').stat().st_size))
    for name, marker in source.items():
        storage = sum(p.stat().st_size for p in (Path(out) / name).rglob('*') if p.is_file())
        for policy, seconds in marker['inference_seconds'].items():
            own = 1000*seconds/len(x)
            costs.append(dict(model=name, policy=policy, training_seconds=marker['training_seconds'],
                              refinement_parameters=marker['parameters'],
                              parameters=marker['parameters'] + costs[0]['parameters'],
                              inference_ms_per_map=base_time + own, refinement_ms_per_map=own,
                              storage_bytes=storage))

    cases = example_selection(data['e1', 'frozen'])
    summary = [dict(model=name, policy=policy, sigma=scope, fold=fold, halos=len(halos[name, policy, scope]),
                    **{key: values.get(key) for key in METRICS})
               for (name, policy, scope), values in table.items()]
    outcome = decision(table, state['spec'], state['smoke'])
    destination = Path(destination)
    with locked(destination.with_suffix('.lock')), publish_directory(destination) as folder:
        write_csv(folder / 'summary.csv', summary)
        write_csv(folder / 'paired.csv', intervals)
        write_csv(folder / 'per_halo.csv', per_halo)
        write_csv(folder / 'per_map.csv', [record for records in data.values() for record in records])
        write_csv(folder / 'spectra.csv', spectra)
        write_csv(folder / 'costs.csv', costs)
        write_csv(folder / 'examples.csv', cases)
        write_json(folder / 'review.json', outcome)
        write_json(folder / 'provenance.json', dict(protocol_id=state['protocol_id'], fold=fold, smoke=state['smoke'],
                   heldout_scored=False, alpha=frozen['alpha'], frozen=frozen, forecasts=source,
                   selection='Best uses the disjoint inner monitor. Outer forecasts are scored only after all fits.'))
        selected = {name.upper(): p for (name, policy), p in forecasts.items() if policy != 'final'}
        torch.set_num_threads(state['config']['threads'])
        sample_indices = np.searchsorted(row, sorted({c['row'] for c in cases}))
        # Render weight maps only for plotted cases. Avoid persisting dense operator fields.
        sample_cases = row[sample_indices]
        small = {name: p[sample_indices] for name, p in selected.items()}
        diagnostic_fields = {}
        device = 'cpu'
        for name in ('h2-transport', 'h2-full'):
            saved = torch.load(paths[name], map_location='cpu', weights_only=True)
            model = replay(saved, 'best', device)
            _, diagnostics = refine_batch(x[sample_indices], h1[where][sample_indices], model, device, 4, True)
            diagnostic_fields[name] = diagnostics
        matched_examples(folder / 'examples', cases, sample_cases, x[sample_indices], y[sample_indices],
                         small, diagnostic_fields, geo)
    return outcome
