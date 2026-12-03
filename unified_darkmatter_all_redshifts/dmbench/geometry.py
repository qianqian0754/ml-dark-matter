"""Pixel-coordinate annular and directional diagnostics; no assumed 3D density."""
import numpy as np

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
