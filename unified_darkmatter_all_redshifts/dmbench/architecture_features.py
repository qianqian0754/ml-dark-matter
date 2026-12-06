"""Inference-available CDM features and training-only component normalizers."""
import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from .classical import pixel_features

FEATURES = ('smooth_1', 'smooth_3', 'smooth_7', 'local_variance_3', 'gradient_magnitude',
            'global_mean', 'annular_deviation', 'global_std')


def cdm_features(images, transform, geometry):
    items = []
    for image in images:
        z = (np.log10(image)-transform.mean)/transform.std
        profile = geometry.profile(z)
        deviation = np.zeros_like(z)
        deviation[geometry.disk] = z[geometry.disk]-profile[geometry.bins]
        # Reuse the RF smoothing, local statistics, gradient and global mean.
        rf = pixel_features(image, transform, geometry).T.reshape(-1, *image.shape)
        extras = (*rf[2:5], rf[5]**2, rf[6], rf[7], deviation, np.full_like(z, z.std()))
        items.append(np.stack(extras).astype(np.float32))
    return np.stack(items)


def fit_features(maps, train_ix, transform, geometry):
    sums = np.zeros(len(FEATURES))
    squares = np.zeros_like(sums)
    count = 0
    for ids in np.array_split(train_ix, (len(train_ix)+31)//32):
        features = cdm_features(maps[ids, 0], transform, geometry).astype(float)
        sums += features.sum((0, 2, 3))
        squares += np.square(features).sum((0, 2, 3))
        count += features.shape[0]*features.shape[2]*features.shape[3]
    mean = sums/count
    std = np.sqrt(np.maximum(squares/count-mean**2, 1e-8))
    return dict(mean=mean.tolist(), std=std.tolist(), radial_bin_width=float(geometry.edges[1]))


def annular_map(q, geo):
    radial = np.zeros_like(q)
    radial[..., geo.disk] = geo.profile(q)[..., geo.bins]
    return radial


def target_components(q, geometry, hybrid=False):
    """Three telescoping scales, with optional annular projection on each residual band."""
    if hybrid:
        radial = annular_map(q, geometry)
        q = q-radial
    axes = (0,)*(q.ndim-2)
    g2 = gaussian_filter(q, (*axes, 2, 2), mode='reflect')
    g8 = gaussian_filter(q, (*axes, 8, 8), mode='reflect')
    bands = (g8, g2-g8, q-g2)
    if hybrid:
        return (radial, *(band-annular_map(band, geometry) for band in bands))
    return bands


class ComponentObjective:
    """Cache D4-equivariant targets and weight each band using train-only RMS."""
    def __init__(self, names, geometry):
        self.names = names
        self.geometry = geometry
        self.hybrid = 'radial' in names
        self.squared = np.zeros((len(names), 3))
        self.counts = np.zeros(len(names))
        self.disk = None

    def prepare(self, target):
        bands = target_components(target, self.geometry, self.hybrid)
        for i, band in enumerate(bands):
            signal = band[..., self.geometry.disk] if self.names[i] == 'radial' else band
            self.squared[i] += np.square(signal, dtype=np.float64).reshape(len(target), 3, -1).sum((0, 2))
            self.counts[i] += signal.size/3
        return np.concatenate((target, *bands), axis=1)

    def to(self, device):
        self.rms = np.sqrt(self.squared/self.counts[:, None]).clip(min=1e-3)
        self.scale = torch.as_tensor(self.rms, dtype=torch.float32, device=device).view(-1, 1, 3, 1, 1)
        self.disk = torch.as_tensor(self.geometry.disk, device=device)
        return self

    def errors(self, predictions, targets):
        residual = (torch.stack(predictions) - torch.stack(targets)).abs()/self.scale
        return torch.stack([field[..., self.disk].mean() if name == 'radial' else field.mean()
                            for field, name in zip(residual, self.names)])
