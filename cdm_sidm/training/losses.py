"""Frozen raw losses and fit-only empirical reference normalization."""
import numpy as np
import torch
from torch import nn

from ..data.geometry import Gaussian
from ..evaluation.metrics import validate_density
from ..models.padt import Reconstruction, SHAPE


TERMS = ('log_mae', 'radial_mse', 'tv_response_mae_pp', 'detail_mae', 'relative_mass_mae')


def empirical_prior(maps, meta, fit_rows, geo):
    """Average linear SIDM-to-CDM ratios across projections, then equally across halos."""
    groups = {}
    for rows in np.array_split(fit_rows, max(1, (len(fit_rows)+47)//48)):
        density = maps[rows]
        validate_density(density, (len(rows), 4, *SHAPE))
        profiles = geo.profile(density)
        for halo, ratio in zip(meta['halo'][rows], profiles[:,1:] / profiles[:,:1]):
            groups.setdefault(halo, []).append(ratio)
    if not groups or any(len(part) != 3 for part in groups.values()):
        raise ValueError('Fit the empirical prior on complete training halo triplets')
    return np.stack([np.mean(part, axis=0) for part in groups.values()]).mean(0)


def normalize_numpy(base, cdm, ratio, geo):
    validate_density(base, (len(cdm), 3, *SHAPE))
    factor = geo.profile(cdm)[:,None] * ratio / geo.profile(base)
    result = base.astype(np.float64, copy=True)
    result[..., geo.disk] *= factor[..., geo.bins]
    validate_density(result, base.shape)
    return result, factor


def normalized_tv(x):
    return (x.diff(dim=-1).abs().sum((-2,-1)) + x.diff(dim=-2).abs().sum((-2,-1))) / x.sum((-2,-1))


class Objectives(nn.Module):
    def __init__(self, annular, sigma):
        super().__init__()
        self.annular = annular
        self.smooth = Gaussian(sigma, SHAPE)

    def forward(self, x, target, estimate):
        log_error = estimate.log10() - target.log10()
        radial = ((self.annular.profile(estimate-target) / self.annular.profile(x)).square()).mean()
        baseline_tv = normalized_tv(x)
        mask = baseline_tv > 0
        denominator = torch.where(mask, baseline_tv, 1.)
        tv_error = 100*(normalized_tv(estimate)-normalized_tv(target)).abs()/denominator
        tv = (tv_error * mask).sum() / mask.expand_as(tv_error).sum().clamp_min(1)
        detail = (log_error - self.smooth(log_error)).abs().mean()
        mass = (estimate.sum((-2,-1))/target.sum((-2,-1))-1).abs().mean()
        return torch.stack((log_error.abs().mean(), radial, tv, detail, mass))


@torch.no_grad()
def fit_statistics(source, indices, config):
    prior = empirical_prior(source.maps, source.meta, indices, source.geometry)
    ring = Reconstruction()
    objective = Objectives(ring,config['sigma'])
    feature_rows, losses = [], []
    total = square = 0.
    for rows in np.array_split(indices,max(1,(len(indices)+15)//16)):
        maps = source.maps[rows]
        log = np.log10(maps[:,0].astype(np.float64,copy=False))
        total += log.sum()
        square += (log**2).sum()
        x = torch.from_numpy(maps[:,:1].astype(np.float32))
        y = torch.from_numpy(maps[:,1:].astype(np.float32))
        feature_rows.append(ring.features(x).numpy())
        estimate, _ = ring.normalize(x.expand(-1,3,-1,-1), x, torch.as_tensor(prior,dtype=x.dtype))
        losses.append(objective(x,y,estimate).numpy()*len(rows))
    features = np.concatenate(feature_rows).astype(np.float64)
    n = len(indices)
    mean = total/(n*10000)
    std = np.sqrt(max(1e-12,square/(n*10000)-mean**2))
    return dict(prior=prior.tolist(), feature_mean=features.mean(0).tolist(),
                feature_std=np.maximum(features.std(0),1e-5).tolist(),
                log_mean=float(mean), log_std=float(std), loss_reference=(np.sum(losses,axis=0)/n).tolist())
