"""Training-only transforms, paired D4, validation checkpoint selection and replay."""
import math
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .io import write_json
from .models import make_model,paired_d4
from .transforms import Transform
from .data import training_views,augmentation_mode

def seed_all(seed,threads):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(threads)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True

def project_positive(x,p,ratio_floor):
    if not np.isfinite(p).all():
        raise FloatingPointError('Nonfinite prediction')
    floor=np.asarray(x,dtype=float)[:,None]*ratio_floor
    changed=p<floor
    return np.maximum(p,floor),changed

def decode_tensor(x,q,transform,kind):
    if kind=='relative':
        scale=q.new_tensor(transform.relative_scale)[None,:,None,None]
        return x*(1+q*scale)
    if kind=='log_ratio':
        return x*torch.exp(q*transform.std*math.log(10))
    if kind=='linear_delta':
        return x+q*transform.linear_scale
    raise ValueError(kind)

@torch.inference_mode()
def predict(model,x,transform,kind,geometry,config,device='cpu'):
    model.eval(); pieces=[]
    step=config['batch_size']
    for start in range(0,len(x),step):
        batch=np.asarray(x[start:start+step])
        features=transform.input(batch,geometry.radius if config['radius_input'] else None)
        q=model(torch.from_numpy(features).to(device)).cpu().numpy()
        pieces.append(transform.decode(batch,q,kind))
    return project_positive(x,np.concatenate(pieces),config['positive_ratio_floor'])

def validation_score(pred,truth,halos,metric):
    if metric=='log10_mae':
        per=np.abs(np.log10(pred)-np.log10(truth)).mean((1,2,3))
    elif metric=='pixel_mape_pct':
        per=(100*np.abs(pred-truth)/truth).mean((1,2,3))
    elif metric=='raw_mae':
        per=np.abs(pred-truth).mean((1,2,3))
    else:
        raise ValueError(metric)
    return float(np.mean([per[halos==h].mean() for h in np.unique(halos)]))

def train(maps,meta,train_ix,val_ix,geometry,config,family,kind,seed,out,fixed_epochs=None,radial_weight=0.):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    seed_all(seed,config['threads'])
    device=config['device']
    if device=='auto': device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available; use --device cpu or a CUDA environment')
    transform=Transform.fit(maps,train_ix)
    x=np.asarray(maps[train_ix,0]); y=np.asarray(maps[train_ix,1:])
    features=torch.from_numpy(transform.input(x,geometry.radius if config['radius_input'] else None))
    targets=torch.from_numpy(transform.target(x,y,kind))
    view_rows,view_codes=training_views(len(features),config)
    view_rows=torch.from_numpy(view_rows); view_codes=torch.from_numpy(view_codes)
    aug_mode=augmentation_mode(config)
    model=make_model(family,config).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    epochs=fixed_epochs or config['max_epochs']
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=config['min_learning_rate'])
    generator=torch.Generator().manual_seed(seed+7001)
    if val_ix is not None:
        vx=np.asarray(maps[val_ix,0]); vy=np.asarray(maps[val_ix,1:])
    best=math.inf; best_epoch=0; history=[]; started=time.perf_counter()
    radial_matrix=torch.from_numpy(geometry.matrix.reshape(len(geometry.counts),-1)).to(device)
    for epoch in range(1,epochs+1):
        model.train(); running=0.
        order=torch.randperm(len(view_rows),generator=generator)
        for view_ix in order.split(config['batch_size']):
            batch_ix=view_rows[view_ix]
            bx=features[batch_ix]; by=targets[batch_ix]
            if aug_mode=='rot4':
                bx,by=paired_d4(bx,by,view_codes[view_ix])
            elif aug_mode=='random_d4':
                codes=torch.randint(0,8,(len(batch_ix),),generator=generator)
                bx,by=paired_d4(bx,by,codes)
            bx=bx.to(device); by=by.to(device)
            opt.zero_grad(set_to_none=True)
            q=model(bx); pixel_loss=F.l1_loss(q,by); loss=pixel_loss
            if radial_weight:
                # Reconstruct from the transformed input; the radial coordinate stays fixed under D4.
                nx=torch.exp((bx[:,:1]*transform.std+transform.mean)*math.log(10))/transform.linear_scale
                if kind=='linear_delta':
                    py=nx+q; ty=nx+by
                else:
                    py=decode_tensor(nx,q,transform,kind); ty=decode_tensor(nx,by,transform,kind)
                means=nx.flatten(2)@radial_matrix.T
                error=(py-ty).flatten(2)@radial_matrix.T
                loss=loss+radial_weight*(error/means.clamp_min(1e-12)).abs().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip'],error_if_nonfinite=True)
            opt.step(); running+=float(loss.detach())*len(batch_ix)
        score=None
        if val_ix is not None:
            vp,_=predict(model,vx,transform,kind,geometry,config,device)
            score=validation_score(vp,vy,meta['halo'][val_ix],config['primary_metric'])
        improved=val_ix is None or score<best-1e-12
        if improved:
            best=score if score is not None else 0.; best_epoch=epoch
            torch.save(dict(weights={k:v.detach().cpu() for k,v in model.state_dict().items()},transform=transform.to_dict(),family=family,kind=kind,
                 seed=seed,epoch=epoch,config=config,radial_weight=radial_weight,
                 train_rows=meta['row'][train_ix].tolist(),validation_rows=[] if val_ix is None else meta['row'][val_ix].tolist()),out/'checkpoint.pt')
        history.append(dict(epoch=epoch,training_objective=running/len(view_rows),validation_score=score,
                            learning_rate=opt.param_groups[0]['lr'],seconds=time.perf_counter()-started))
        scheduler.step()
        write_json(out/'history.json',history)
        print(f'{family}/{kind}/s{seed} epoch {epoch}/{epochs}: loss={history[-1]["training_objective"]:.5f}, val={score}, best={best_epoch}',flush=True)
        if val_ix is not None and epoch-best_epoch>=config['patience']:
            break
    model,transform,saved=load(out/'checkpoint.pt',device)
    summary=dict(family=family,kind=kind,seed=seed,best_epoch=best_epoch,best_validation=best if val_ix is not None else None,
                 trained_epochs=epoch,seconds=time.perf_counter()-started,parameters=sum(p.numel() for p in model.parameters()),
                 radial_weight=radial_weight,transform=transform.to_dict(),device=device)
    summary.update(augmentation=aug_mode,base_training_maps=len(features),training_views_per_epoch=len(view_rows))
    write_json(out/'run.json',summary)
    return model,transform,summary

def load(path,device='cpu'):
    saved=torch.load(path,map_location='cpu',weights_only=True)
    model=make_model(saved['family'],saved['config']).to(device)
    model.load_state_dict(saved['weights']); model.eval()
    return model,Transform(**saved['transform']),saved
