"""Optional V6 denoising extension on the unified development folds.

This is explicitly outside the deterministic main matrix. It preserves V6's
velocity objective and smooth positive clean estimate; applies the same final
floor; selects by fixed-seed validation log MAE. It never evaluates test halos.
"""
import argparse
import math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .data import load_cache,partitions
from .geometry import Geometry
from .io import read_json,write_json
from .models import paired_d4
from .neural import seed_all,validation_score,project_positive
from .transforms import Transform
from .v6_network import ResidualDenoiser,generate

def objective(model,x,rel,t,noise,rings):
    theta=.5*math.pi*t[:,None,None,None]
    alpha=torch.where(t[:,None,None,None]==1,0.,theta.cos()); beta=theta.sin()
    clean=rel/model.scale; noisy=alpha*clean+beta*noise
    velocity=model(noisy,x,t); target_velocity=alpha*noise-beta*clean
    denoise=.85*F.smooth_l1_loss(velocity,target_velocity,beta=.6)+.15*(velocity-target_velocity).square().mean()
    relative=model.clean(noisy,velocity,alpha,beta)
    logerror=(torch.log1p(relative)-torch.log1p(rel))/math.log(10)
    reconstruction=F.smooth_l1_loss(logerror,torch.zeros_like(logerror),beta=.04)
    native=torch.pow(10.,x-14.)
    pp=((1+relative)*native).flatten(2)@rings.T
    yy=((1+rel)*native).flatten(2)@rings.T
    radial=F.smooth_l1_loss(pp.log10(),yy.log10(),beta=.03)
    return denoise+.4*reconstruction+.6*radial

def fit(cache,config,out,fold=0,seed=433,epochs=None):
    maps,meta,cohort=load_cache(cache); tr,va=partitions(meta,fold); geo=Geometry(bin_width=config['radial_bin_width'])
    seed_all(seed,config['threads']); device=config['device']
    if device=='auto': device='cuda' if torch.cuda.is_available() else 'cpu'
    tform=Transform.fit(maps,tr)
    model=ResidualDenoiser(tform.mean,tform.std,tform.relative_scale).to(device)
    x=torch.from_numpy(np.log10(maps[tr,:1]).astype(np.float32))
    rel=torch.from_numpy(((maps[tr,1:]-maps[tr,:1])/maps[tr,:1]).astype(np.float32))
    vx=torch.from_numpy(np.log10(maps[va,:1]).astype(np.float32)).to(device)
    rings=torch.from_numpy(geo.matrix.reshape(len(geo.counts),-1)).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    epochs=epochs or config['max_epochs']; schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=config['min_learning_rate'])
    generator=torch.Generator().manual_seed(seed+19); history=[]; best=float('inf'); best_epoch=0
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    for epoch in range(1,epochs+1):
        model.train(); losses=[]
        for ii in torch.randperm(len(x),generator=generator).split(config['batch_size']):
            bx,br=paired_d4(x[ii],rel[ii],torch.randint(0,8,(len(ii),),generator=generator))
            bx=bx.to(device); br=br.to(device); time=torch.rand(len(ii),generator=generator).to(device)
            time=torch.where(time>.9,1.,time/.9); noise=torch.randn(br.shape,generator=generator).to(device)
            opt.zero_grad(set_to_none=True); loss=objective(model,bx,br,time,noise,rings)
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite diffusion loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True); opt.step()
            losses.append((float(loss.detach()),len(ii)))
        model.eval()
        with torch.inference_mode():
            samples=generate(model,vx,2026+1009*meta['row'][va],draws=8,steps=12).cpu().numpy()
        prediction=maps[va,:1]*(1+samples.mean(1))
        prediction,_=project_positive(maps[va,0],prediction,config['positive_ratio_floor'])
        score=validation_score(prediction,maps[va,1:],meta['halo'][va],'log10_mae')
        if score<best:
            best=score; best_epoch=epoch
            torch.save(dict(weights={k:v.detach().cpu() for k,v in model.state_dict().items()},mean=tform.mean,std=tform.std,
                       scale=tform.relative_scale,epoch=epoch,seed=seed,fold=fold,train_rows=meta['row'][tr].tolist(),
                       validation_rows=meta['row'][va].tolist(),config=config),out/'diffusion.pt')
        history.append(dict(epoch=epoch,train_loss=sum(a*n for a,n in losses)/sum(n for a,n in losses),validation_log10_mae=score))
        write_json(out/'history.json',history); schedule.step()
        print(f'Diffusion extension epoch {epoch}: validation log10 MAE {score:.6f}',flush=True)
        if epoch-best_epoch>=config['patience']: break
    write_json(out/'scope.json',dict(scope='Optional V6 development-only extension, not part of main benchmark',
                                    cohort=cohort,fold=fold,seed=seed,best_epoch=best_epoch,test_evaluated=False))

def main():
    ap=argparse.ArgumentParser(description=__doc__); sub=ap.add_subparsers(dest='command',required=True)
    p=sub.add_parser('train'); p.add_argument('--cache',required=True); p.add_argument('--config',required=True); p.add_argument('--out',required=True)
    p.add_argument('--fold',type=int,default=0); p.add_argument('--seed',type=int,default=433); p.add_argument('--epochs',type=int)
    p=sub.add_parser('predict'); p.add_argument('--model',required=True); p.add_argument('--cdm',required=True); p.add_argument('--out',required=True)
    p.add_argument('--seed',type=int,default=2026); p.add_argument('--draws',type=int,default=8); p.add_argument('--steps',type=int,default=12)
    args=ap.parse_args()
    if args.command=='train':
        fit(args.cache,read_json(args.config),args.out,args.fold,args.seed,args.epochs); return
    torch.set_num_threads(4)
    saved=torch.load(args.model,map_location='cpu',weights_only=True)
    model=ResidualDenoiser(saved['mean'],saved['std'],saved['scale']); model.load_state_dict(saved['weights']); model.eval()
    x=np.load(args.cdm,allow_pickle=False).astype(float)
    if x.shape!=(100,100) or not np.isfinite(x).all() or np.any(x<=0): raise ValueError('Expected positive 100x100 CDM')
    relative=generate(model,torch.from_numpy(np.log10(x).astype(np.float32))[None,None],[args.seed],args.draws,args.steps)[0].numpy()
    y=x*(1+relative.astype(float)); y=np.maximum(y,x*saved['config']['positive_ratio_floor'])
    dest=Path(args.out); dest.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest,cdm=x,sidm_draws=y,delta_draws=y-x,sidm_pred=y.mean(0),delta_mean=y.mean(0)-x,
                        seed=args.seed,sigmas=[.1,.3,1.])

if __name__=='__main__': main()
