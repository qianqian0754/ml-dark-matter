"""Matched initializations, epoch transactions and verified checkpoint publication."""
import math
import time

import numpy as np
import torch
from torch import nn

from ...data import training_views
from ...geometry import Geometry
from ...io import digest, read_json, write_csv, write_json
from ...models import UNet, d4_permutations, paired_d4
from ...neural import precision_dtype, save_checkpoint, seed_all
from ...stage4 import locked, publish_directory
from ...stage5.experiment import receipt, verify_receipt
from ...stage5_cv.metrics import Evaluation, finite_mean, validate_density
from ...stage5_cv.report import values
from ..padt.model import PADTNet, RADIAL
from ..padt.physics import Objectives, Reconstruction, SHAPE, TERMS, normalize_numpy
from .protocol import MATCHED
from .gradient_diagnostics import Events, MODELS
from .selection import eligibility, picks, radial_decision, RADIAL_MAE


class MatchedUNet(nn.Module):
    def __init__(self, config, stats):
        super().__init__()
        self.unet = UNet()
        self.mean, self.std = stats['log_mean'], stats['log_std']
        self.floor = config['positive_ratio_floor']
        self.register_buffer('radius', torch.from_numpy((Geometry().radius/50.).astype('float32'))[None, None],
                             persistent=False)

    def forward(self, x):
        if x.ndim != 4 or tuple(x.shape[1:]) != (1, *SHAPE):
            raise ValueError('Expected one 100 × 100 CDM map')
        features = torch.cat(((x.float().log10()-self.mean)/self.std, self.radius.expand(len(x), -1, -1, -1)), 1)
        correction = self.unet(features)
        with torch.autocast(x.device.type, enabled=False):
            return torch.maximum(x.float() * torch.pow(10., correction.float()*self.std), x.float()*self.floor), None


def model_for(name, config, stats, device, transfer=None):
    # Seed CPU module construction in isolation without changing CUDA RNG.
    if name == 'padt-physics-first':
        name = 'padt-physics'
    with torch.random.fork_rng(devices=[]):
        seed = config['seed']
        torch.random.default_generator.manual_seed(seed)
        if name == MATCHED:
            model = MatchedUNet(config, stats)
        else:
            variant = 'fixed' if name == 'padt-fixed' else name
            model = PADTNet(config, stats, variant)
            torch.random.default_generator.manual_seed(seed)
            if hasattr(model, 'unet'):
                model.unet = UNet()
            if hasattr(model, 'detail'):
                torch.random.default_generator.manual_seed(seed)
                model.detail[0].reset_parameters()
            if transfer is not None:
                model.expert.net.load_state_dict(transfer)
    return model.to(device)


@torch.inference_mode()
def forecast(model, x, device, batch_size, detail=False):
    density, factors, multipliers = [], [], []
    model.eval()
    hook = None
    if detail and hasattr(model, 'detail'):
        hook = model.detail.register_forward_hook(
            lambda _, inputs, logits: multipliers.append((1+model.amplitude*logits.float().tanh()).cpu().numpy()))
    try:
        for start in range(0, len(x), batch_size):
            tensor = torch.from_numpy(x[start:start+batch_size].astype(np.float32, copy=True)).to(device)[:, None]
            p, factor = model(tensor)
            density.append(p.cpu().numpy())
            if factor is not None:
                factors.append(factor.cpu().numpy())
    finally:
        if hook is not None:
            hook.remove()
    p = np.concatenate(density)
    validate_density(p, (len(x), 3, *SHAPE))
    return p, np.concatenate(factors) if factors else None, np.concatenate(multipliers) if multipliers else None


def benchmark(evaluation, halos, forecast_density):
    scores, _ = evaluation.compare(forecast_density)
    (per_halo,) = evaluation.aggregate_fields((scores,), halos)
    return values(finite_mean(finite_mean(per_halo, axis=1), axis=0))


def optimizer_for(model, config, radial_init):
    rate, floor = config['learning_rate'], config['min_learning_rate']
    groups = [dict(params=model.parameters(), lr=rate, name='model', min_lr=floor)]
    if radial_init is not None:
        groups = [dict(params=model.unet.parameters(), lr=rate, name='unet', min_lr=floor),
                  dict(params=model.expert.net.parameters(), lr=radial_init['learning_rate'], name='radial',
                       min_lr=radial_init['min_learning_rate'])]
        if hasattr(model, 'detail'):
            groups.append(dict(params=model.detail.parameters(), lr=rate, name='detail', min_lr=floor))
    optimizer = torch.optim.AdamW(groups, weight_decay=config['weight_decay'])

    def cosine(initial, minimum):
        return lambda epoch: (minimum + (initial-minimum)*(1+math.cos(math.pi*epoch/config['epochs']))/2)/initial

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, [cosine(g['lr'], g['min_lr']) for g in groups])
    return optimizer, scheduler


def cpu_weights(model):
    return {key:value.detach().cpu().clone() for key, value in model.state_dict().items()}


def radial_mse(model, x, y):
    return (model.expert(x) - model.annular.profile(y)/model.annular.profile(x)).square().mean()


def fit(path, source, groups, state, name, stats, stats_hash, refs=None, transfer=None, stop=None, normalization=None):
    cfg, device = state['config'], torch.device(state['device'])
    precision = precision_dtype('bf16' if device.type=='cuda' else 'float32', device)
    seed_all(cfg['seed'], cfg['threads'])
    radial, spatial = name == RADIAL, name in cfg['objectives']
    model = model_for(name, cfg, stats, device, transfer)
    objectives = Objectives(model.annular if name != MATCHED else Reconstruction(), cfg['sigma']).to(device)
    fit_data = torch.as_tensor(source.maps[groups['fit']], dtype=torch.float32, device=device)
    monitor = source.maps[groups['monitor']]
    evaluation = Evaluation(monitor[:, 0], monitor[:, 1:], source.geometry)
    halos = source.meta['halo'][groups['monitor']]
    radial_monitor = torch.as_tensor(monitor, dtype=torch.float32, device=device) if radial else None
    ref = torch.as_tensor(stats['loss_reference'], device=device).clamp_min(1e-6)
    weights = ref.new_tensor(cfg['objectives'].get(name, (0,1,0,0,0) if radial else (1,0,0,0,0)))
    scale = ref[0]/ref if spatial else torch.ones_like(ref)
    events, stamps = None, {}
    if spatial and 'diagnostics' in state:
        if normalization is None or scale.tolist() != normalization['scales']:
            raise ValueError('PADT loss scales differ from the frozen shared normalization')
        if name in MODELS:
            events = Events(path.parent/'diagnostics',state,name,source,normalization)
    optimizer, scheduler = optimizer_for(model, cfg, refs['radial'] if spatial else None)
    views, turns = map(torch.from_numpy, training_views(len(fit_data), {'augmentation':'none' if radial else cfg['augmentation']}))
    permutations = d4_permutations(SHAPE, device)
    rng = torch.Generator().manual_seed(cfg['seed']+7001)
    identity = dict(protocol_id=state['protocol_id'], model=name, config_sha256=state['config_sha256'],
                    stats_sha256=stats_hash, references=refs['hashes'] if spatial else None,
                    row_sha256={r:state['row_sha256'][r] for r in ('fit','monitor')}, precision=str(precision))
    if normalization is not None and spatial:
        identity['loss_normalization_sha256'] = normalization['sha256']
    history, snapshots = [], {}
    if path.is_file():
        saved = torch.load(path, weights_only=True, map_location='cpu')
        if saved['identity'] != identity:
            raise ValueError('Training checkpoint differs from the frozen v2 fit')
        model.load_state_dict(saved['weights'])
        if events is not None:
            stamps = dict(events.recover(saved,model,objectives))
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        rng.set_state(saved['order_rng'])
        torch.set_rng_state(saved['torch_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(saved['cuda_rng'], device)
        history, snapshots = saved['history'], dict(saved['snapshots'])
        snapshots[len(history)] = saved['weights']
    end = cfg['epochs'] if stop is None else stop
    if not 1 <= end <= cfg['epochs'] or len(history) > end:
        raise ValueError('Invalid stop epoch for the frozen schedule')
    for epoch in range(len(history)+1, end+1):
        started = time.perf_counter()
        model.train()
        observed = ref.new_zeros(len(TERMS))
        batch_size = cfg['batch_size']
        for batch_ids in torch.randperm(len(views), generator=rng).split(batch_size):
            batch = fit_data[views[batch_ids].to(device)]
            x, y = batch[:, :1], batch[:, 1:]
            if not radial:
                x, y = paired_d4(x, y, turns[batch_ids], permutations)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=precision, enabled=precision is not None):
                if radial:
                    ratios = model.expert(x)
                else:
                    p, _ = model(x)
            if radial:
                loss = (ratios - model.annular.profile(y)/model.annular.profile(x)).square().mean()
                with torch.no_grad():
                    p, _ = model.annular.normalize(x.expand(-1, 3, -1, -1), x, ratios)
                    terms = objectives(x, y, p)
                    terms[1] = loss.detach()
            else:
                terms = objectives(x, y, p)
                loss = (terms*scale*weights).sum()
            torch._assert_async(torch.isfinite(loss), 'Nonfinite PADT v2 loss')
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip'])
            torch._assert_async(torch.isfinite(grad), 'Nonfinite PADT v2 gradient')
            optimizer.step()
            observed += terms.detach()*len(batch)
        densities, _, _ = forecast(model, monitor[:, 0], device, batch_size)
        scores = benchmark(evaluation, halos, densities)
        row = dict(epoch=epoch, metrics=scores,
                   learning_rates={g['name']:g['lr'] for g in optimizer.param_groups})
        if radial:
            with torch.inference_mode():
                row['radial_ratio_mse'] = sum(float(radial_mse(model, b[:, :1], b[:, 1:]))*len(b)
                                              for b in radial_monitor.split(batch_size))/len(monitor)
        if spatial:
            row['physics'] = eligibility(scores, refs['matched']['metrics'], cfg['promotion'])
        observed /= len(views)
        weighted = (observed*scale*weights).tolist()
        total = sum(weighted)
        history.append(dict(**row, raw_terms=dict(zip(TERMS, observed.tolist())), weighted_terms=dict(zip(TERMS, weighted)),
                            objective_shares=dict(zip(TERMS,(value/total if total else None for value in weighted))),
                            seconds=time.perf_counter()-started))
        chosen = picks(history, radial, spatial)
        retained = set(chosen.values()) - {None, epoch}
        snapshots = {e:snapshots[e] for e in retained}
        current = cpu_weights(model)
        if events is not None and epoch in events.batch['epochs']:
            stamps[epoch] = events.record(epoch,model,objectives,current)
        scheduler.step()
        saved = dict(identity=identity, weights=current, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                     order_rng=rng.get_state(), torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state(device) if device.type=='cuda' else None,
                     history=history, snapshots=snapshots, picks=chosen)
        if events is not None:
            saved['diagnostic_events'] = stamps
        save_checkpoint(path, saved)
        # This epoch can become a retained best in the subsequent transaction.
        snapshots = {**snapshots, epoch:current}
        print(f'{name} epoch {epoch}/{cfg["epochs"]} Log MAE={scores["log10_mae"]:.7f}', flush=True)
    return saved


def monitor_records(history):
    for row in history:
        physics = row.get('physics', {})
        yield dict(epoch=row['epoch'], **row['metrics'], radial_ratio_mse=row.get('radial_ratio_mse'),
                   physics_eligible=physics.get('eligible'), physical_score=physics.get('physical_score'), **{f'lr_{k}':v for k,v in row['learning_rates'].items()},
                   physics_reasons='; '.join(physics.get('reasons', ())))


def train(source, out, state, groups, name, stats, stats_hash, refs=None, normalization=None):
    folder = out/'training'/name
    with locked(folder/'job.lock'):
        if (folder/'selected').exists():
            info = catalog(out,state,name,stats_hash)
            if normalization is not None and name in MODELS:
                latest = torch.load(folder/'latest.pt',weights_only=True,map_location='cpu')
                events = Events(folder/'diagnostics',state,name,source,normalization)
                model = model_for(name,state['config'],stats,state['device'])
                objectives = Objectives(model.annular,state['config']['sigma']).to(state['device'])
                events.recover(latest,model,objectives)
            return info
        transfer = None
        if refs is not None and refs['radial']['accepted']:
            info = category(catalog(out, state, RADIAL, stats_hash), 'best_radial')
            weights = read_checkpoint(out, info)['weights']
            transfer = {key.removeprefix('expert.net.'):value for key, value in weights.items()
                        if key.startswith('expert.net.')}
        saved = fit(folder/'latest.pt', source, groups, state, name, stats, stats_hash, refs, transfer,
                    normalization=normalization)
        with publish_directory(folder/'selected') as tmp:
            write_json(tmp/'history.json', saved['history'])
            write_csv(tmp/'monitor.csv', list(monitor_records(saved['history'])))
            entries, chosen = [], saved['picks']
            for epoch in sorted(set(chosen.values())-{None}):
                file = f'epoch-{epoch:02d}.pt'
                row = saved['history'][epoch-1]
                weights = saved['weights'] if epoch==len(saved['history']) else saved['snapshots'][epoch]
                identity = dict(**saved['identity'], epoch=epoch)
                save_checkpoint(tmp/file, dict(identity=identity, weights=weights))
                entries.append(dict(**identity, metrics=row['metrics'], sha256=digest(tmp/file), file=file,
                                    categories=[key for key, value in chosen.items() if value==epoch]))
            reasons = None
            if 'best_physics' in chosen and chosen['best_physics'] is None:
                reasons = sorted({r for row in saved['history'] for r in row['physics']['reasons']})
            write_json(tmp/'catalog.json', dict(entries=entries, categories=chosen, best_physics_unavailable_reasons=reasons,
                                                latest_sha256=digest(folder/'latest.pt')))
            receipt(tmp, state, [p.name for p in tmp.iterdir()], model=name, stats_sha256=stats_hash)
        return catalog(out, state, name, stats_hash)


def catalog(out, state, name, stats_hash):
    folder = out/'training'/name/'selected'
    marker = verify_receipt(folder, state)
    info = read_json(folder/'catalog.json')
    if (marker['model'] != name or marker['stats_sha256'] != stats_hash
            or any(e['sha256'] != marker['artifacts'][e['file']] or e['model'] != name for e in info['entries'])
            or info['latest_sha256'] != digest(folder.parent/'latest.pt')):
        raise ValueError('Checkpoint catalog differs from the completed fit')
    return info


def category(info, key):
    return next(e for e in info['entries'] if key in e['categories'])


def read_checkpoint(out, info):
    path = out/'training'/info['model']/'selected'/info['file']
    if digest(path) != info['sha256']:
        raise ValueError('Selected checkpoint SHA-256 differs from the catalog')
    saved = torch.load(path, weights_only=True, map_location='cpu')
    if any(info[key] != value for key, value in saved['identity'].items()):
        raise ValueError('Selected checkpoint metadata differs from the catalog')
    return saved


def load_model(out, state, stats, info):
    saved = read_checkpoint(out, info)
    model = model_for(info['model'], state['config'], stats, state['device'])
    model.load_state_dict(saved['weights'])
    return model.eval()


def reference_records(source, out, state, groups, stats, stats_hash):
    cfg = state['config']
    dest = out/'references'
    with locked(out/'references.lock'):
        if not dest.exists():
            radial = category(catalog(out, state, RADIAL, stats_hash), 'best_radial')
            matched = category(catalog(out, state, MATCHED, stats_hash), 'best_pixel')
            history = read_json(out/'training'/RADIAL/'selected/history.json')
            monitor = source.maps[groups['monitor']]
            x, y = monitor[:, 0], monitor[:, 1:]
            p4, _ = normalize_numpy(np.broadcast_to(x[:, None], y.shape), x, stats['prior'], source.geometry)
            prior = benchmark(Evaluation(x, y, source.geometry), source.meta['halo'][groups['monitor']], p4)[RADIAL_MAE]
            expert = radial['metrics'][RADIAL_MAE]
            row_hashes = {r:state['row_sha256'][r] for r in ('fit', 'monitor')}
            init = dict(row_sha256=row_hashes, selected_epoch=radial['epoch'], checkpoint_sha256=radial['sha256'],
                        monitor_radial_mse=history[radial['epoch']-1]['radial_ratio_mse'],
                        empirical_prior_radial_mae_pp=prior, pretrained_radial_mae_pp=expert,
                        **radial_decision(prior, expert, cfg))
            reference = dict(row_sha256=row_hashes, selected_epoch=matched['epoch'],
                             checkpoint_sha256=matched['sha256'], metrics=matched['metrics'])
            with publish_directory(dest) as tmp:
                write_json(tmp/'radial_initialization.json', init)
                write_json(tmp/'matched_reference.json', reference)
                receipt(tmp, state, ('radial_initialization.json','matched_reference.json'), stats_sha256=stats_hash)
    return references(out, state, stats_hash)


def references(out, state, stats_hash):
    dest = out/'references'
    marker = verify_receipt(dest, state)
    if marker['stats_sha256'] != stats_hash:
        raise ValueError('Reference records use different fit statistics')
    radial = read_json(dest/'radial_initialization.json')
    matched = read_json(dest/'matched_reference.json')
    for name, key, record in ((RADIAL, 'best_radial', radial), (MATCHED, 'best_pixel', matched)):
        info = category(catalog(out, state, name, stats_hash), key)
        if (record['checkpoint_sha256'] != info['sha256'] or record['selected_epoch'] != info['epoch']
                or record['row_sha256'] != info['row_sha256']):
            raise ValueError('Reference checkpoint changed')
    return dict(radial=radial, matched=matched, hashes=marker['artifacts'])
