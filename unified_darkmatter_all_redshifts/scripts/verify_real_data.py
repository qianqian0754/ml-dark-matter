"""Train-only/development-only smoke checks. No real held-out test scoring."""
import argparse
import sys
from pathlib import Path
import joblib
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from dmbench.data import load_cache,partitions
from dmbench.geometry import Geometry
from dmbench.io import read_json,write_json
from dmbench.neural import train,predict,load
from dmbench.classical import fit_forest,forest_predict
from dmbench.transforms import Transform
from dmbench.diffusion import objective
from dmbench.v6_network import ResidualDenoiser,generate

def main():
    p=argparse.ArgumentParser(); p.add_argument('--cache',required=True); p.add_argument('--work',type=Path,required=True); args=p.parse_args()
    args.work.mkdir(parents=True,exist_ok=True); maps,meta,cohort=load_cache(args.cache); tr,va=partitions(meta,0)
    tr=tr[np.isin(meta['halo'][tr],np.unique(meta['halo'][tr])[:4])]
    va=va[np.isin(meta['halo'][va],np.unique(meta['halo'][va])[:2])]
    assert np.all(meta['fold'][np.r_[tr,va]]>=0)
    config=read_json(ROOT/'configs'/'formal.json')
    config.update(purpose='real_development_smoke',device='cpu',threads=2,seeds=[433],max_epochs=1,patience=1,
                  rf_trees=4,rf_max_depth=4,rf_min_samples_leaf=2,rf_pixels_per_map=32,rf_jobs=2)
    geo=Geometry(); checks=[]
    for family in ('unet','cnn'):
        for kind in config['target_representations']:
            for weight in (0.,.1):
                folder=args.work/f'{family}_{kind}_r{weight}'
                model,transform,summary=train(maps,meta,tr,va,geo,config,family,kind,433,folder,radial_weight=weight)
                pred,changed=predict(model,maps[va,0],transform,kind,geo,config)
                loaded,t,saved=load(folder/'checkpoint.pt'); replay,_=predict(loaded,maps[va,0],t,kind,geo,config)
                np.testing.assert_array_equal(pred,replay)
                assert np.isfinite(pred).all() and (pred>0).all()
                checks.append(dict(family=family,kind=kind,radial_weight=weight,finite_gradient_and_reload=True))
    for kind in config['target_representations']:
        forest,t,details=fit_forest(maps,tr,geo,config,kind,433)
        raw=forest_predict(forest,maps[va,0],t,kind,geo)
        joblib.dump(forest,args.work/f'rf_{kind}.joblib')
        replay=forest_predict(joblib.load(args.work/f'rf_{kind}.joblib'),maps[va,0],t,kind,geo)
        # Multi-threaded forest reduction can differ at float64 round-off level.
        np.testing.assert_allclose(raw,replay,rtol=1e-12,atol=0); assert np.isfinite(raw).all()
    t=Transform.fit(maps,tr); model=ResidualDenoiser(t.mean,t.std,t.relative_scale)
    x=torch.from_numpy(np.log10(maps[tr[:2],:1]).astype(np.float32))
    relative=torch.from_numpy(((maps[tr[:2],1:]-maps[tr[:2],:1])/maps[tr[:2],:1]).astype(np.float32))
    rings=torch.from_numpy(geo.matrix.reshape(len(geo.counts),-1))
    loss=objective(model,x,relative,torch.tensor([.2,.9]),torch.randn_like(relative),rings)
    loss.backward(); assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    model.eval(); a=generate(model,x,[1,2],draws=2,steps=2); b=generate(model,x,[1,2],draws=2,steps=2)
    torch.testing.assert_close(a,b,rtol=0,atol=0); assert (1+a>0).all()
    write_json(args.work/'verification.json',dict(status='passed',scope='real BAHAMAS development-only smoke',
        source_sha256=cohort['source_sha256'],training_halos=4,validation_halos=2,epochs_per_neural_run=1,
        neural_configurations=checks,rf_representations_checked=3,diffusion_gradient_and_seed_replay=True,
        real_test_evaluated=False,scientific_comparison_performed=False,
        train_rows=meta['row'][tr].tolist(),validation_rows=meta['row'][va].tolist()))
    print('REAL DEVELOPMENT SMOKE CHECK PASSED',flush=True)

if __name__=='__main__': main()
