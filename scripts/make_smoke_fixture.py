"""Write a deterministic miniature dataset in the native preparation format."""
import argparse
from pathlib import Path
import pickle

import numpy as np

from cdm_sidm.data.geometry import Geometry
from cdm_sidm.data.splits import assign_groups
from cdm_sidm.io import CHANNELS


def fixture(folder, *, heldout_targets=False):
    """Small float64 NCHW data in the same protocol-4 NumPy layout."""
    raw, split = folder/'fixture.pkl', folder/'split.npz'
    groups=15
    n=groups*3
    row=np.arange(n)
    redshift=np.repeat(np.resize([0.,.125,.25,.375],groups),3)
    match_id=np.repeat([f'halo{i:02d}' for i in range(groups)],3)
    halo=np.array([f'z={float(z)!r}|{h}' for z,h in zip(redshift,match_id)])
    mass=np.repeat(np.linspace(1.,3.,groups),3)
    projection=np.tile([0,1,2],groups)
    fold=assign_groups(halo,mass)
    yy,xx=np.indices((100,100))
    radius=Geometry().radius
    cdm=1.3+(np.arange(n)[:,None,None]%8)*.03+.2*np.exp(-radius/12)
    cdm=cdm+.05*np.sin(xx/3+np.arange(n)[:,None,None])+.035*np.cos(yy/8)
    corrections=np.stack([s*.1*np.log((radius+1.7)*.32)/(radius+1.7)+s*.025*np.cos(xx/4+yy/9)
                          for s in (.1,.3,1.)])
    maps=np.concatenate((cdm[:,None],cdm[:,None]+corrections),axis=1)
    # A sentinel checks that real held-out values cannot affect preparation.
    if not heldout_targets:
        maps[fold<0,1:]=np.nan
    metadata=dict(channels=CHANNELS,mask=np.ones((n,4),dtype=bool),redshift=redshift,match_id=match_id,
                  projection=projection,log10_M200_cdm=mass)
    raw.write_bytes(pickle.dumps((metadata,maps),protocol=4))
    np.savez(split,row=row,redshift=redshift,match_id=match_id,halo=halo,mass=mass,projection=projection,fold=fold)
    return raw,split


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    fixture(args.output, heldout_targets=True)
