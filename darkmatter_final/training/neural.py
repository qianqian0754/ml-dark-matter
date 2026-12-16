"""Original PADT and matched U-Net optimizer and fixed-horizon loop."""
import math
import random
import time

import numpy as np
import torch

from ..data.preprocessing import training_views, d4_permutations, paired_d4
from ..models import MATCHED, model_for
from ..models.padt import RADIAL, SHAPE, Reconstruction
from .checkpoints import save_checkpoint
from .inference import forecast
from .losses import Objectives, TERMS
from .monitor import Evaluation, benchmark, eligibility, picks


def seed_all(seed,threads):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True


def precision_dtype(precision,device):
    if precision not in ('float32','auto','bf16','fp16'):
        raise ValueError(f'Unknown precision: {precision}')
    if precision=='float32' or (precision=='auto' and device.type!='cuda'):
        return None
    if device.type!='cuda':
        raise ValueError('Mixed precision requires CUDA')
    bf16=torch.cuda.get_device_capability(device)[0]>=8 and torch.cuda.is_bf16_supported()
    if precision=='bf16' and not bf16:
        raise ValueError('BF16 requires native GPU support')
    return torch.bfloat16 if bf16 and precision in ('bf16','auto') else torch.float16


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
        scheduler.step()
        saved = dict(identity=identity, weights=current, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                     order_rng=rng.get_state(), torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state(device) if device.type=='cuda' else None,
                     history=history, snapshots=snapshots, picks=chosen)
        save_checkpoint(path, saved)
        # This epoch can become a retained best in the subsequent transaction.
        snapshots = {**snapshots, epoch:current}
        print(f'{name} epoch {epoch}/{cfg["epochs"]} Log MAE={scores["log10_mae"]:.7f}', flush=True)
    return saved
