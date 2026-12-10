"""Short, resumable, paired-image screen using established optimizer primitives."""
from pathlib import Path
import time

import numpy as np
import torch

from ...data import training_views
from ...io import digest, write_json
from ...models import d4_permutations, paired_d4
from ...neural import precision_dtype, save_checkpoint, seed_all
from ...stage4 import locked
from ...stage5.experiment import receipt, verify_receipt
from ...stage5_cv.metrics import validate_density
from .model import PADTNet, RADIAL
from .physics import Objectives, SHAPE, TERMS


def model_from(saved, device):
    model = PADTNet(saved['config'], saved['stats'], saved['identity']['model']).to(device)
    model.load_state_dict(saved['best_weights'])
    return model.eval()


@torch.inference_mode()
def forecast(model, x, device, batch_size):
    density, factors = [], []
    for start in range(0,len(x),batch_size):
        tensor = torch.from_numpy(x[start:start+batch_size].astype(np.float32,copy=True)).to(device)[:,None]
        p, factor = model(tensor)
        density.append(p.cpu().numpy())
        factors.append(factor.cpu().numpy())
    p = np.concatenate(density)
    validate_density(p, (len(x), 3, *SHAPE))
    return p, np.concatenate(factors)


def monitoring(model, monitor, batch_size, radial):
    model.eval()
    total = 0.
    with torch.inference_mode():
        for batch in monitor.split(batch_size):
            x, y = batch[:,:1], batch[:,1:]
            p, _ = model(x)
            if radial:
                metric = ((model.annular.profile(p-y)/model.annular.profile(x))**2).mean()
            else:
                metric = (p.log10()-y.log10()).abs().mean()
            total += float(metric)*len(batch)
    score = total/len(monitor)
    if not np.isfinite(score):
        raise FloatingPointError('Nonfinite PADT-Net monitor metric')
    return score


def fit(path, source, groups, state, variant, stats, stats_hash, stop=None):
    config, device = state['config'], torch.device(state['device'])
    precision = precision_dtype('bf16' if device.type=='cuda' else 'float32', device)
    seed_all(config['seed'],config['threads'])
    radial = variant == RADIAL
    model = PADTNet(config,stats,variant).to(device)
    objectives = Objectives(model.annular,config['sigma']).to(device)
    arrays = {name:torch.as_tensor(source.maps[groups[name]],dtype=torch.float32,device=device)
              for name in ('fit','monitor')}
    reference = torch.as_tensor(stats['loss_reference'],device=device).clamp_min(1e-6)
    weights = reference.new_tensor(config['objectives'].get(variant,(0,1,0,0,0)))
    scale = torch.ones_like(reference) if radial else reference[0]/reference
    optimizer = torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,config['epochs'],eta_min=config['min_learning_rate'])
    rows, turns = training_views(len(arrays['fit']),{'augmentation':'none' if radial else config['augmentation']})
    rows, turns = torch.from_numpy(rows), torch.from_numpy(turns)
    permutations = d4_permutations(SHAPE,device)
    rng = torch.Generator().manual_seed(config['seed']+7001)
    identity = dict(protocol_id=state['protocol_id'], model=variant, stats_sha256=stats_hash,
                    fit_rows=state['rows']['fit'], monitor_rows=state['rows']['monitor'],
                    device=str(device), precision=str(precision))
    history, best_score, best_epoch, best_weights = [], float('inf'), 0, None
    if path.is_file():
        saved = torch.load(path,weights_only=True,map_location='cpu')
        if saved['identity'] != identity or saved['config'] != config or saved['stats'] != stats:
            raise ValueError('PADT-Net checkpoint differs from the frozen fit')
        model.load_state_dict(saved['weights'])
        optimizer.load_state_dict(saved['optimizer'])
        schedule.load_state_dict(saved['scheduler'])
        rng.set_state(saved['rng'])
        history, best_score, best_epoch, best_weights = (saved[k] for k in ('history','best_score','best_epoch','best_weights'))
    end = config['epochs'] if stop is None else stop
    if not 1 <= end <= config['epochs']:
        raise ValueError('Stop epoch must be within the frozen cosine schedule')
    batch_size = config['batch_size']
    for epoch in range(len(history)+1,end+1):
        started = time.perf_counter()
        model.train()
        observed = reference.new_zeros(len(TERMS))
        order = torch.randperm(len(rows),generator=rng)
        for selection in order.split(batch_size):
            batch = arrays['fit'][rows[selection].to(device)]
            x, y = batch[:,:1], batch[:,1:]
            if not radial:
                x, y = paired_d4(x,y,turns[selection],permutations)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type,dtype=precision,enabled=precision is not None):
                p, _ = model(x)
            terms = objectives(x,y,p)
            loss = (terms*scale*weights).sum()
            torch._assert_async(torch.isfinite(loss),'Nonfinite PADT-Net training loss')
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip'])
            torch._assert_async(torch.isfinite(grad),'Nonfinite PADT-Net gradient')
            optimizer.step()
            observed += terms.detach()*len(batch)
        monitor = monitoring(model,arrays['monitor'],batch_size,radial)
        if monitor < best_score:
            best_score, best_epoch = monitor, epoch
            best_weights = {name:value.detach().cpu().clone() for name,value in model.state_dict().items()}
        observed /= len(rows)
        history.append(dict(epoch=epoch, monitor_score=monitor, seconds=time.perf_counter()-started,
                            learning_rate=optimizer.param_groups[0]['lr'],
                            raw_terms=dict(zip(TERMS,observed.tolist())),
                            weighted_terms=dict(zip(TERMS,(observed*scale*weights).tolist()))))
        schedule.step()
        saved = dict(identity=identity, stats=stats, config=config, weights=model.state_dict(), optimizer=optimizer.state_dict(),
                     scheduler=schedule.state_dict(), rng=rng.get_state(), history=history,
                     best_weights=best_weights, best_score=best_score, best_epoch=best_epoch)
        save_checkpoint(path,saved)
        print(f'{variant} epoch {epoch}/{config["epochs"]} monitor={monitor:.7f}',flush=True)
    return saved


def train(source, out, state, groups, variant, stats, stats_hash):
    if variant not in state['tasks']:
        raise ValueError('Unknown PADT-Net matched screen variant')
    folder = Path(out)/'training'/variant
    with locked(folder/'job.lock'):
        if (folder/'complete.json').is_file():
            return verify_receipt(folder,state)
        saved = fit(folder/'latest.pt',source,groups,state,variant,stats,stats_hash)
        write_json(folder/'history.json',saved['history'])
        return receipt(folder,state,('latest.pt','history.json'),best_epoch=saved['best_epoch'],
                       stats_sha256=stats_hash)


def load_for_scoring(out, state, variant, stats_hash):
    folder = Path(out)/'training'/variant
    marker = verify_receipt(folder,state)
    if marker['stats_sha256'] != stats_hash:
        raise ValueError('Trained PADT-Net does not use the frozen training statistics')
    saved = torch.load(folder/'latest.pt',weights_only=True,map_location='cpu')
    return model_from(saved,state['device']), marker['artifacts']['latest.pt']
