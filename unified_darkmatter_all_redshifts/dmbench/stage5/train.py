"""Matched AdamW refinement fits with inner-only normalization and model selection."""
import math
import time

import numpy as np
import torch

from ..architectures import Annular, Gaussian
from ..data import training_views
from ..models import d4_permutations, paired_d4
from ..neural import precision_dtype, save_checkpoint, seed_all, validation_score
from .model import SHAPE, Refinement, linear_density, refine_batch


class Objective(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.annular = Annular(SHAPE, width)
        self.blur = Gaussian(2, SHAPE)

    def terms(self, x, truth, base, log_prediction, prediction=None):
        error = log_prediction - truth.log10()
        high = error - self.blur(error)
        if prediction is None:
            prediction = linear_density(log_prediction)
        radial = self.annular.profile(prediction - truth) / self.annular.profile(x).clamp_min(1e-30)
        return torch.stack((error.abs().mean((0, 2, 3)), radial.abs().mean((0, 2)),
                            high.abs().mean((0, 2, 3)),
                            (log_prediction - base.log10()).abs().mean((0, 2, 3))))

    @torch.no_grad()
    def scales(self, inputs, truth, batch_size):
        terms = torch.zeros(4, 3, device=inputs.device)
        for joined, target in zip(inputs.split(batch_size), truth.split(batch_size)):
            x, base = joined[:, :1], joined[:, 1:]
            terms += self.terms(x, target, base, base.log10(), base) * len(joined)
        # Zero modification at the base has no useful natural scale. Use its pixel error for regularization.
        terms = (terms / len(inputs)).clamp_min(1e-6)
        terms[3] = terms[0]
        return terms


def fit(path, variant, data, monitor, config, spec, identity, stop=None):
    """Commit each epoch, including the best inner-monitor weights, in one atomic checkpoint."""
    cfg = config
    device = torch.device(cfg['device'])
    precision = precision_dtype(cfg['precision'], device)
    seed_all(spec['seed'], cfg['threads'])
    x, base, y = data
    log_x = np.log10(x)
    model_args = dict(variant=variant, mean=float(log_x.mean()), std=max(float(log_x.std()), 1e-6),
                      width=spec['width'], residual_bound=spec['residual_bound_dex'])
    model = Refinement(**model_args).to(device)
    if variant != 'h2-control' and 'fusion_init_bias' in spec:
        torch.nn.init.constant_(model.fusion_logits.bias, spec['fusion_init_bias'])
    objective = Objective(cfg['radial_bin_width']).to(device)
    joined = torch.as_tensor(np.concatenate((x[:, None], base), axis=1), dtype=torch.float32, device=device)
    truth = torch.as_tensor(y, dtype=torch.float32, device=device)
    batch_size = cfg['batch_size']
    scales = objective.scales(joined, truth, batch_size)
    weights = scales.new_tensor(spec['loss_weights'])[:, None]
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    epochs = spec['epochs']
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=cfg['min_learning_rate'])
    generator = torch.Generator().manual_seed(spec['seed'] + 7001)
    rows, rotations = (torch.from_numpy(v) for v in training_views(len(x), cfg))
    permutations = d4_permutations(SHAPE, device)

    identity = dict(**identity, variant=variant, device=str(device), precision=str(precision))
    path.parent.mkdir(parents=True, exist_ok=True)
    history, best_weights, best_score, best_epoch, steps = [], None, math.inf, 0, 0
    if path.is_file():
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if (saved['identity'] != identity or saved['model_args'] != model_args
                or saved['scales'] != scales.tolist()):
            raise ValueError('Refinement resume inputs differ from the checkpoint')
        model.load_state_dict(saved['weights'])
        optimizer.load_state_dict(saved['optimizer'])
        schedule.load_state_dict(saved['schedule'])
        generator.set_state(saved['generator'])
        torch.set_rng_state(saved['rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state(saved['cuda_rng'], device)
        history, best_weights, best_score, best_epoch, steps = (
            saved[k] for k in ('history', 'best_weights', 'best_score', 'best_epoch', 'steps'))
    stop = epochs if stop is None else stop
    if not 1 <= stop <= epochs:
        raise ValueError('Stop epoch is outside the frozen schedule')
    for epoch in range(len(history) + 1, stop + 1):
        started = time.perf_counter()
        model.train()
        order = torch.randperm(len(rows), generator=generator)
        running = scales.new_zeros(scales.shape)
        for selection in order.split(batch_size):
            indices = rows[selection].to(device)
            bx, by = paired_d4(joined[indices], truth[indices], rotations[selection], permutations)
            cdm, frozen = bx[:, :1], bx[:, 1:]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=precision, enabled=precision is not None):
                predicted = model(cdm, frozen)
            terms = objective.terms(cdm, by, frozen, predicted)
            loss = (terms * scales[0] / scales * weights).mean(dim=1).sum()
            torch._assert_async(torch.isfinite(loss), 'Nonfinite refinement loss')
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip'])
            torch._assert_async(torch.isfinite(grad), 'Nonfinite refinement gradients')
            optimizer.step()
            steps += 1
            running += terms.detach() * len(selection)
        train_seconds = time.perf_counter() - started
        vx, vb, vy, halos = monitor
        prediction, _ = refine_batch(vx, vb, model, device, batch_size)
        score = validation_score(prediction, vy, halos, 'log10_mae')
        if not math.isfinite(score):
            raise FloatingPointError('Nonfinite inner-monitor Log MAE')
        if score < best_score:
            best_score, best_epoch = score, epoch
            best_weights = {k: value.detach().cpu().clone() for k, value in model.state_dict().items()}
        history.append(dict(epoch=epoch, inner_log10_mae=score, steps=steps, training_seconds=train_seconds,
                            seconds=time.perf_counter() - started, learning_rate=optimizer.param_groups[0]['lr'],
                            raw_terms=(running / len(rows)).tolist()))
        schedule.step()
        saved = dict(identity=identity, model_args=model_args, weights=model.state_dict(), best_weights=best_weights,
                     best_score=best_score, best_epoch=best_epoch, optimizer=optimizer.state_dict(),
                     schedule=schedule.state_dict(), generator=generator.get_state(), rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None,
                     scales=scales.tolist(), history=history, steps=steps)
        save_checkpoint(path, saved)
        print(f'{variant} epoch {epoch}/{epochs} inner Log MAE {score:.6f} steps {steps}', flush=True)
    return saved


def replay(saved, policy, device):
    model = Refinement(**saved['model_args']).to(device)
    model.load_state_dict(saved[{'best': 'best_weights', 'final': 'weights'}[policy]])
    return model.eval()
