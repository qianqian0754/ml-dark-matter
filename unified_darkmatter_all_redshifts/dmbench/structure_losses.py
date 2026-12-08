"""Training-only Stage 4 objectives in encoded log-ratio units."""
import numpy as np
import torch

from .architectures import Gaussian
from .structure_metrics import high_pass

ALPHAS = {'F1a': 4, 'F1b': 9, 'F1c': 19}
WEIGHTS = {
    'F2a': {'gradient': .5},
    'F2b': {'high_frequency': .5},
    'F2c': {'gradient': .25, 'high_frequency': .25},
    'F3b': {'background': .25, 'detail': .5},
    'F5b': {'background': .25, 'detail': .5},
    'F5c': {'background': .25, 'detail': .5, 'gate': .01},
}


def gradient_magnitude(error):
    """L1 forward differences, per sample and cross-section, excluding boundaries."""
    x = abs(error[..., :, 1:]-error[..., :, :-1]).mean((-2, -1))
    y = abs(error[..., 1:, :]-error[..., :-1, :]).mean((-2, -1))
    return .5*(x+y)


def structure_mask(x, y):
    hx, hy = high_pass(np.log10(x)), high_pass(np.log10(y))
    return np.clip(np.maximum(hx[:, None], hy)/.10, 0, 1)


def weighted_l1(error, weights):
    return ((error.abs()*weights).sum((-2, -1))/weights.sum((-2, -1))).mean()


def norm_factor(pixel, component):
    return np.clip(pixel/np.maximum(component, .001), .1, 10)


class StructureObjective:
    def __init__(self, variant, shape):
        self.variant = variant
        self.weights = WEIGHTS.get(variant, {})
        self.names = set(self.weights)-{'gate'}
        self.alpha = ALPHAS.get(variant)
        self.channels = 6 if self.alpha is not None or variant == 'F3b' else 3
        self.filter = Gaussian(2, shape) if self.names & {'background', 'detail', 'high_frequency'} else None
        self.sums = {name: np.zeros(3) for name in ('pixel', *sorted(self.names))}
        self.count = 0
        self.stats = {}

    def prepare(self, target, x, y):
        if self.alpha is not None:
            return np.concatenate((target, structure_mask(x, y)), axis=1)
        if self.names:
            self.sums['pixel'] += np.abs(target).mean((-2, -1)).sum(0, dtype=np.float64)
            if 'gradient' in self.names:
                self.sums['gradient'] += gradient_magnitude(target).sum(0, dtype=np.float64)
            high = None
            if self.filter is not None:
                high = high_pass(target)
                for name, field in [('background', target-high), ('detail', high), ('high_frequency', high)]:
                    if name in self.names:
                        self.sums[name] += np.abs(field).mean((-2, -1)).sum(0, dtype=np.float64)
            self.count += len(target)
            if self.variant == 'F3b':
                return np.concatenate((target, target-high), axis=1)
        return target

    def ready(self, device):
        if self.filter is not None:
            self.filter.to(device)
        if self.names:
            amplitudes = {k: sums/self.count for k, sums in self.sums.items()}
            factors = {k: norm_factor(amplitudes['pixel'], amplitudes[k]) for k in sorted(self.names)}
            self.factors = {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in factors.items()}
            self.stats = dict(amplitudes={k: v.tolist() for k, v in amplitudes.items()},
                              normalization_factors={k: v.tolist() for k, v in factors.items()})

    def forward(self, model, inputs):
        if self.variant in ('F3b', 'F5c'):
            return model.outputs(inputs)
        return model(inputs), ()

    def loss(self, prediction, training_targets, branches):
        prediction, training_targets = prediction.float(), training_targets.float()
        target = training_targets[:, :3]
        error = prediction-target
        pixel = error.abs().mean()
        if self.alpha is not None:
            weighted = weighted_l1(error, 1+self.alpha*training_targets[:, 3:])
            return .5*(pixel+weighted), pixel, {'weighted': weighted}
        components = {}
        if 'gradient' in self.names:
            components['gradient'] = gradient_magnitude(error)
        if self.variant == 'F3b':
            background, detail = branches
            b_target = training_targets[:, 3:]
            components['background'] = (background-b_target).abs().mean((-2, -1))
            components['detail'] = (detail-(target-b_target)).abs().mean((-2, -1))
        elif self.filter is not None:
            low = self.filter(error)
            high = error-low
            for name, field in [('background', low), ('detail', high), ('high_frequency', high)]:
                if name in self.names:
                    components[name] = field.abs().mean((-2, -1))
        terms = {k: (v*self.factors[k]).mean() for k, v in components.items()}
        if 'gate' in self.weights:
            terms['gate'] = (branches[-1]-1).abs().mean()
        return pixel+sum(self.weights[k]*value for k, value in terms.items()), pixel, terms
