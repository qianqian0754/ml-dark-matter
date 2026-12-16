"""Native pixel geometry, Gaussian smoothing and annular operators."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Geometry:
    def __init__(self, shape=(100,100), bin_width=2):
        y,x=np.indices(shape,dtype=float)
        self.center=(np.asarray(shape)-1)/2
        self.radius=np.hypot(y-self.center[0],x-self.center[1])
        self.edges=np.arange(0,min(shape)/2+0.001,bin_width,dtype=float)
        self.disk=self.radius<self.edges[-1]
        self.bins=np.searchsorted(self.edges,self.radius[self.disk],side='right')-1
        self.counts=np.bincount(self.bins,minlength=len(self.edges)-1)
        if np.any(self.counts==0):
            raise ValueError('Empty radial bin')
        self.centers=np.bincount(self.bins,weights=self.radius[self.disk])/self.counts
        # Profiles evaluate functions at actual pixels before averaging, not only bin midpoints.
        theta=np.mod(np.arctan2(y-self.center[0],x-self.center[1]),2*np.pi)
        self.sectors=[self.disk & (theta>=k*np.pi/4) & (theta<(k+1)*np.pi/4) for k in range(8)]
        self.regions={name:(self.radius>=a)&(self.radius<b) for name,a,b in
                      [('center',0,1),('inner',1,5),('outer',20,50)]}
        self.matrix=np.stack([self.disk & (np.searchsorted(self.edges,self.radius,side='right')-1==k)
                              for k in range(len(self.counts))]).astype(np.float32)
        self.matrix/=self.counts[:,None,None]

    def profile(self, images):
        images=np.asarray(images,dtype=np.float64)
        shape=images.shape[:-2]
        flat=images.reshape(-1,*images.shape[-2:])
        out=np.stack([np.bincount(self.bins,weights=x[self.disk],minlength=len(self.counts))/self.counts for x in flat])
        return out.reshape(*shape,len(self.counts))

    def describe(self):
        return dict(center_yx=self.center.tolist(),edges_pixels=self.edges.tolist(),
                    mean_pixel_radius=self.centers.tolist(),pixels_per_ring=self.counts.tolist(),
                    physical_units='Native projected map values; physical pixel area is unspecified')


def reflect_indices(length, radius):
    # Half-sample reflection, matching scipy.ndimage mode='reflect'.
    indices = torch.arange(-radius, length+radius) % (2*length)
    return torch.minimum(indices, 2*length-1-indices)


class Gaussian(nn.Module):
    def __init__(self, sigma, shape):
        super().__init__()
        radius = round(4*sigma)
        offsets = torch.arange(-radius, radius+1, dtype=torch.float64)
        kernel = torch.exp(-.5*(offsets/sigma).square())
        self.register_buffer('kernel', (kernel/kernel.sum()).float(), persistent=False)
        self.register_buffer('rows', reflect_indices(shape[0], radius), persistent=False)
        self.register_buffer('cols', reflect_indices(shape[1], radius), persistent=False)

    def forward(self, x):
        n, c, h, w = x.shape
        # A shared separable kernel, using the batch axis to avoid depthwise conv dispatch.
        flat = x.reshape(n*c, 1, h, w)
        horizontal = F.conv2d(flat.index_select(-1, self.cols), self.kernel.view(1, 1, 1, -1))
        smooth = F.conv2d(horizontal.index_select(-2, self.rows), self.kernel.view(1, 1, -1, 1))
        return smooth.reshape_as(x)


class Annular(nn.Module):
    """Orthogonal annular mean projection on the disk, zero in the corners."""
    def __init__(self, shape, width):
        super().__init__()
        geo = Geometry(shape, width)
        self.bins = len(geo.counts)
        index = np.full(shape, self.bins, dtype=np.int64)
        index[geo.disk] = geo.bins
        self.register_buffer('weights', torch.from_numpy(geo.matrix.reshape(self.bins, -1)), persistent=False)
        self.register_buffer('index', torch.from_numpy(index), persistent=False)

    def profile(self, x):
        return x.flatten(-2) @ self.weights.T

    def lift(self, profiles):
        padded = F.pad(profiles, (0, 1))
        return padded[..., self.index]

    def residual(self, x):
        return x-self.lift(self.profile(x))
