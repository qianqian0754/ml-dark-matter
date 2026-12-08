"""Image-only deterministic prediction and bounded adaptive operator refinement."""
import numpy as np
import torch
from torch import nn

from ..architectures import Gaussian, ResidualBlock, conv, head
from ..classical import forest_predict
from ..inference import fusion
from ..models import conditioning_keys
from ..neural import predict, project_positive

SHAPE = (100, 100)
VARIANTS = ('h2-control', 'h2-transport', 'h2-full')
OPERATORS = (0., .5, 1., 2.)


def linear_density(log_density):
    # Keep float32 exponentiation in a finite, positive range even outside the training distribution.
    return torch.pow(10., log_density.clamp(-37., 37.))


def calibrate(base, rf, geometry, alpha):
    alpha = np.asarray(alpha, dtype=float)
    if alpha.shape != (3,) or not np.isfinite(alpha).all() or np.any((alpha < 0) | (alpha > 1)):
        raise ValueError('RF calibration requires three finite coefficients in [0, 1]')
    if not alpha.any():
        return base.copy()
    if base.shape != rf.shape or base.shape[1:] != (3, *SHAPE):
        raise ValueError('RF and base predictions must align')
    return fusion(base, rf, geometry, alpha[None, :, None])


class Refinement(nn.Module):
    def __init__(self, variant, mean, std, width=24, residual_bound=.1):
        super().__init__()
        if variant not in VARIANTS or not np.isfinite([mean, std]).all() or std <= 0:
            raise ValueError('Invalid refinement variant or log-CDM statistics')
        self.variant, self.mean, self.std = variant, mean, std
        self.residual_bound = residual_bound
        self.trunk = nn.Sequential(conv(6, width), *(ResidualBlock(width) for _ in range(3)))
        self.blur2 = Gaussian(2, SHAPE)
        if variant != 'h2-control':
            self.blur05 = Gaussian(.5, SHAPE)
            self.blur1 = Gaussian(1, SHAPE)
            self.operator_logits = nn.Conv2d(width, 12, 1)
            nn.init.zeros_(self.operator_logits.weight)
            nn.init.zeros_(self.operator_logits.bias)
            self.fusion_logits = head(width)
            # A hard zero clamp can strand the mixture with no gradient after one update.
            nn.init.constant_(self.fusion_logits.bias, -12.)
        if variant != 'h2-transport':
            self.residual = head(width)
        y, x = np.indices(SHAPE, dtype=np.float32) - 49.5
        radius = np.hypot(y, x)
        self.register_buffer('radius', torch.from_numpy(radius / 50)[None, None], persistent=False)

    def operators(self, x):
        return torch.stack((x, self.blur05(x), self.blur1(x), self.blur2(x)), dim=2)

    def forward(self, x, base, diagnostics=False):
        # Only CNN layers run under caller-controlled BF16; filters, mixing and log arithmetic are FP32.
        with torch.autocast(x.device.type, enabled=False):
            x, base = x.float(), base.float()
            log_x, log_base = x.log10(), base.log10()
            z = (log_x - self.mean) / self.std
            features = torch.cat((z, self.radius.expand(len(x), -1, -1, -1),
                                  z - self.blur2(z), (log_base - self.mean) / self.std), dim=1)
        h = self.trunk(features)
        residual = self.residual(h).float() if self.variant != 'h2-transport' else None
        logits = self.operator_logits(h).float() if self.variant != 'h2-control' else None
        gate_logits = self.fusion_logits(h).float() if logits is not None else None
        with torch.autocast(x.device.type, enabled=False):
            delta = self.residual_bound * residual.tanh() if residual is not None else 0.
            weights = gate = None
            if logits is not None:
                weights = logits.reshape(len(x), 3, 4, *SHAPE).softmax(dim=2)
                mixture = (weights * self.operators(x)).sum(dim=2)
                gate = gate_logits.sigmoid()
                delta = delta + gate * (mixture.log10() - log_base)
            result = log_base + (delta - self.blur2(delta))
        return (result, weights, gate) if diagnostics else result


def expert_predictions(images, e1, rf, geometry, device):
    model, transform, config = e1
    if conditioning_keys(config) or config.get('stage3_features'):
        raise ValueError('Stage 5 base expert must be image-only')
    prediction, _ = predict(model, images, transform, 'log_ratio', geometry, config, device)
    if rf is None:
        return prediction, None
    return prediction, rf_predictions(images, rf, geometry, config['positive_ratio_floor'])


def rf_predictions(images, rf, geometry, ratio_floor):
    forest, transform = rf
    radial = forest_predict(forest, images, transform, 'log_ratio', geometry)
    radial, _ = project_positive(images, radial, ratio_floor)
    return radial


@torch.inference_mode()
def refine_batch(x, base, model, device, batch_size, diagnostics=False):
    if model is None:
        return base.copy(), {}
    model.eval()
    pieces, weights, gates = [], [], []
    for start in range(0, len(x), batch_size):
        batch = slice(start, start + batch_size)
        images = np.require(x[batch], dtype=np.float32, requirements='W')
        baselines = np.require(base[batch], dtype=np.float32, requirements='W')
        image = torch.as_tensor(images, device=device)[:, None]
        frozen = torch.as_tensor(baselines, device=device)
        estimate, mixture, gate = model(image, frozen, diagnostics=True)
        pieces.append(linear_density(estimate).cpu().numpy())
        if diagnostics and mixture is not None:
            weights.append(mixture.cpu().numpy())
            gates.append(gate.cpu().numpy())
    fields = {'weights': np.concatenate(weights), 'gate': np.concatenate(gates)} if weights else {}
    return np.concatenate(pieces), fields


class Predictor:
    """The loaded deterministic predictor accepts only one native linear CDM image."""
    def __init__(self, e1, rf, geometry, alpha, refinement=None, device='cpu'):
        self.e1, self.rf, self.geometry = e1, rf, geometry
        self.alpha, self.refinement, self.device = alpha, refinement, device

    def __call__(self, image):
        x = np.asarray(image)
        if (x.shape != SHAPE or x.dtype.kind not in 'fiu'
                or not np.isfinite(x).all() or np.any(x <= 0)):
            raise ValueError('Expected one positive finite linear CDM image of shape (100, 100)')
        x = x[None]
        base, rf = expert_predictions(x, self.e1, self.rf, self.geometry, self.device)
        base = calibrate(base, rf, self.geometry, self.alpha)
        forecast, _ = refine_batch(x, base, self.refinement, self.device, 1)
        return forecast[0]


def diffusion_condition(image, predictor):
    """Return original CDM and frozen deterministic fields; a future target is log10(Y) - log10(forecast)."""
    return np.asarray(image).copy(), predictor(image)
