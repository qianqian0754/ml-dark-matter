"""Training-only transforms, paired D4, validation checkpoint selection and replay."""
import math
import random
import time
import uuid
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .io import write_json
from .models import conditioning_keys,d4_permutations,input_channels,make_model,paired_d4
from .architectures import FAMILIES,component_names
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
def predict(model,x,transform,kind,geometry,config,device='cpu',metadata=None,tta=None,
            prepared_features=None,component_batches=None):
    if tta not in (None,'log','linear'):
        raise ValueError('TTA averaging must be log or linear')
    if tta and geometry.radius.shape[0]!=geometry.radius.shape[1]:
        raise ValueError('Rotation TTA expects square maps')
    if component_batches is not None and tta:
        raise ValueError('Collect model component predictions under standard inference')
    model.eval(); pieces=[]
    changed_pieces=[]
    step=config['batch_size']
    for start in range(0,len(x),step):
        batch=np.asarray(x[start:start+step])
        batch_meta=None if metadata is None else {k:v[start:start+step] for k,v in metadata.items()}
        derived=(transform.input(batch,geometry.radius if config['radius_input'] else None,batch_meta)
                 if prepared_features is None else prepared_features[start:start+step])
        features=torch.from_numpy(derived).to(device)
        decoded=[]; masks=[]
        for turn in range(4 if tta else 1):
            if component_batches is not None:
                q,components=model.outputs(features)
                component_batches.append(torch.stack(components,dim=1).cpu().numpy())
            else:
                q=model(torch.rot90(features,turn,(-2,-1)) if turn else features)
            if turn:
                q=torch.rot90(q,-turn,(-2,-1))
            p=transform.decode(batch,q.cpu().numpy(),kind)
            p,changed=project_positive(batch,p,config['positive_ratio_floor'])
            decoded.append(np.log10(p) if tta=='log' else p)
            masks.append(changed)
        average=np.mean(decoded,axis=0) if tta else decoded[0]
        pieces.append(np.power(10.,average) if tta=='log' else average)
        changed_pieces.append(np.any(masks,axis=0) if tta else masks[0])
    return np.concatenate(pieces),np.concatenate(changed_pieces)


def pixel_objective(q,target,weights=None):
    if weights is None:
        return F.l1_loss(q,target)
    return ((q-target).abs()*weights).sum()/(weights.sum()*q.shape[0]*q.shape[1])


def radial_objective(bx,q,target,transform,kind,matrix):
    # Cancel the common physical scale before the annular relative error.
    nx=torch.exp((bx[:,:1]*transform.std+transform.mean)*math.log(10))/transform.linear_scale
    if kind=='linear_delta':
        py,ty=nx+q,nx+target
    else:
        py,ty=decode_tensor(nx,q,transform,kind),decode_tensor(nx,target,transform,kind)
    means=nx.flatten(2)@matrix.T
    error=(py-ty).flatten(2)@matrix.T
    return (error/means.clamp_min(1e-12)).abs().mean()


def precision_dtype(precision,device):
    if precision not in ('float32','auto','bf16','fp16'):
        raise ValueError(f'Unknown precision: {precision}')
    if precision=='float32' or (precision=='auto' and device.type!='cuda'):
        return None
    if device.type!='cuda':
        raise ValueError('Mixed precision requires CUDA')
    bf16=torch.cuda.get_device_capability(device)[0]>=8 and torch.cuda.is_bf16_supported()
    if precision=='bf16' and not bf16:
        raise ValueError('BF16 requires native GPU support')
    return torch.bfloat16 if bf16 and precision in ('bf16','auto') else torch.float16


def save_checkpoint(path,state):
    temp=path.with_suffix(f'.{uuid.uuid4().hex}.tmp')
    try:
        torch.save(state,temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)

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

def train(maps,meta,train_ix,val_ix,geometry,config,family,kind,seed,out,fixed_epochs=None,radial_weight=0.,
          stop_epoch=None,resumable=False,validation_hook=None):
    if config.get('stage4_variant') and (
            val_ix is None or np.any(np.asarray(train_ix)<0) or np.any(np.asarray(val_ix)<0)
            or np.any(meta['fold'][train_ix]<0) or np.any(meta['fold'][val_ix]<0)):
        raise ValueError('Stage 4 may read only development training and validation rows')
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    setup_started=time.perf_counter()
    seed_all(seed,config['threads'])
    device=config['device']
    if device=='auto': device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available; use --device cpu or a CUDA environment')
    device=torch.device(device)
    cuda=device.type=='cuda'
    dtype=precision_dtype(config.get('precision','float32'),device)
    scaled=dtype==torch.float16
    # torch.amp.GradScaler was added after the minimum supported torch 2.2.
    scaler=(torch.amp.GradScaler('cuda') if hasattr(torch.amp,'GradScaler') else torch.cuda.amp.GradScaler()) if scaled else None
    keys=conditioning_keys(config)
    transform=Transform.fit(maps,train_ix,meta,keys)
    if family in FAMILIES and kind!='log_ratio':
        raise ValueError('Stage 3 networks require log-ratio targets')
    names=component_names(family)
    auxiliary=None
    if names or config.get('stage3_features'):
        from .architecture_features import ComponentObjective,fit_features
        if config.get('stage3_features'):
            transform.feature_stats=fit_features(maps,train_ix,transform,geometry)
        if names:
            auxiliary=ComponentObjective(names,geometry)
    radius=geometry.radius if config['radius_input'] else None
    shape=geometry.radius.shape
    structure=None
    if config.get('stage4_variant'):
        from .structure_losses import StructureObjective
        if (kind!='log_ratio' or auxiliary or radial_weight or not config['radius_input']
                or keys):
            raise ValueError('Stage 4 requires the unconditioned development log-ratio protocol')
        structure=StructureObjective(config['stage4_variant'],shape)
    features=torch.empty((len(train_ix),input_channels(config),*shape),dtype=torch.float32)
    channels=structure.channels if structure else 3*(1+len(names))
    targets=torch.empty((len(train_ix),channels,*shape),dtype=torch.float32)
    for start in range(0,len(train_ix),64):
        rows=train_ix[start:start+64]
        destination=slice(start,start+len(rows))
        x,y=maps[rows,0],maps[rows,1:]
        features[destination]=torch.from_numpy(transform.input(x,radius,{k:meta[k][rows] for k in keys}))
        target=transform.target(x,y,kind)
        if structure:
            target=structure.prepare(target,x,y)
        elif auxiliary:
            target=auxiliary.prepare(target)
        targets[destination]=torch.from_numpy(target)
    if auxiliary:
        auxiliary.to(device)
    if structure:
        structure.ready(device)
    if not torch.isfinite(features).all() or not torch.isfinite(targets).all():
        raise FloatingPointError('Nonfinite transformed training tensors')
    cache_bytes=sum(t.numel()*t.element_size() for t in (features,targets))
    cache_status='cpu'
    if config.get('gpu_cache',False) and cuda:
        free,_=torch.cuda.mem_get_info(torch.cuda.current_device() if device.index is None else device.index)
        if cache_bytes<=free*config.get('gpu_cache_fraction',.5):
            try:
                features,targets=features.to(device),targets.to(device)
                cache_status='cuda'
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                cache_status='cpu_fallback_oom'
        else:
            cache_status='cpu_fallback_budget'
    pin=config.get('pin_memory',False) and cuda and not features.is_cuda
    view_rows,view_codes=training_views(len(features),config)
    view_rows=torch.from_numpy(view_rows); view_codes=torch.from_numpy(view_codes)
    aug_mode=augmentation_mode(config)
    model=make_model(family,config).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    epochs=fixed_epochs or config['max_epochs']
    schedule_epochs=epochs if fixed_epochs else config.get('schedule_epochs',epochs)
    frequency=config.get('validation_every',1)
    batch_size=config['batch_size']
    view_limit=config.get('max_batches_per_epoch')
    samples_per_epoch=min(len(view_rows),config.get('max_views_per_epoch',len(view_rows)))
    if view_limit is not None:
        samples_per_epoch=min(samples_per_epoch,view_limit*batch_size)
    if samples_per_epoch<1:
        raise ValueError('Training requires at least one view per epoch')
    stop=epochs if stop_epoch is None else stop_epoch
    if not (1<=stop<=epochs<=schedule_epochs and isinstance(frequency,int) and frequency>=1):
        raise ValueError('Invalid epoch budget, schedule horizon or validation frequency')
    if resumable and frequency!=1 and stop<epochs and stop%frequency:
        raise ValueError('A resumable stop must coincide with a scheduled validation epoch')
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=schedule_epochs,eta_min=config['min_learning_rate'])
    generator=torch.Generator().manual_seed(seed+7001)
    if val_ix is not None:
        vx=np.asarray(maps[val_ix,0]); vy=np.asarray(maps[val_ix,1:])
        val_meta={k:meta[k][val_ix] for k in keys}
        val_features=transform.input(vx,radius,val_meta) if transform.feature_stats else None
    best=math.inf; best_epoch=0; stale=0; history=[]; steps=0; start_epoch=1
    profile=config.get('profile',False)
    radial_matrix=torch.from_numpy(geometry.matrix.reshape(len(geometry.counts),-1)).to(device) if radial_weight else None
    core_weight=config.get('core_weight',1.)
    core_radius=config.get('core_radius',5.)
    if not (math.isfinite(core_weight) and core_weight>0 and math.isfinite(core_radius) and core_radius>=0):
        raise ValueError('Core weight must be positive and radius must be nonnegative')
    weights=None if core_weight==1 else torch.from_numpy(np.where(geometry.radius<core_radius,core_weight,1.).astype(np.float32)).to(device)
    permutations=d4_permutations(features.shape[-2:],features.device) if aug_mode!='none' else None
    latest=out/'latest.pt'
    identity=dict(family=family,kind=kind,seed=seed,config=config,radial_weight=radial_weight,
                  train_rows=meta['row'][train_ix].tolist(),validation_rows=[] if val_ix is None else meta['row'][val_ix].tolist())
    if resumable and latest.exists():
        state=torch.load(latest,map_location='cpu',weights_only=True)
        if state['identity']!=identity or state['device']!=str(device) or state['precision']!=str(dtype):
            raise ValueError('Resume requires identical training configuration, rows, device and precision')
        model.load_state_dict(state['weights']); opt.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler'])
        if scaled:
            scaler.load_state_dict(state['scaler'])
        generator.set_state(state['generator']); torch.set_rng_state(state['rng'])
        if cuda:
            torch.cuda.set_rng_state(state['cuda_rng'],device)
        if structure:
            random.setstate(state['python_rng'])
            name, rng_keys, pos, has_gauss, cached=state['numpy_rng']
            np.random.set_state((name,np.asarray(rng_keys,dtype=np.uint32),pos,has_gauss,cached))
        best,best_epoch,stale,steps,history=state['progress']
        start_epoch=history[-1]['epoch']+1
    setup_seconds=time.perf_counter()-setup_started
    epoch=start_epoch-1
    for epoch in range(start_epoch,stop+1):
        if val_ix is not None and config.get('early_stopping',True) and stale>=config['patience']:
            epoch-=1
            break
        epoch_started=time.perf_counter()
        if cuda and profile:
            torch.cuda.reset_peak_memory_stats(device)
        model.train(); running=torch.zeros(5,device=device); host_input_seconds=0.; transfers=[]; attempts=0
        band_running=torch.zeros(len(names),device=device) if auxiliary else None
        structure_running={}
        order=torch.randperm(len(view_rows),generator=generator)[:samples_per_epoch]
        for view_ix in order.split(batch_size):
            batch_started=time.perf_counter() if profile else 0.
            batch_ix=view_rows[view_ix]
            source_ix=batch_ix.to(features.device,non_blocking=True)
            bx=features[source_ix]; by=targets[source_ix]
            if aug_mode=='rot4':
                bx,by=paired_d4(bx,by,view_codes[view_ix],permutations)
            elif aug_mode=='random_d4':
                codes=torch.randint(0,8,(len(batch_ix),),generator=generator)
                bx,by=paired_d4(bx,by,codes,permutations)
            if pin:
                bx,by=bx.pin_memory(),by.pin_memory()
            if cuda and profile and not bx.is_cuda:
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record()
                transfers.append((start,end))
            bx=bx.to(device,non_blocking=pin); by=by.to(device,non_blocking=pin)
            if cuda and profile and not features.is_cuda:
                end.record()
            if profile:
                host_input_seconds+=time.perf_counter()-batch_started
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type,dtype=dtype,enabled=dtype is not None):
                if structure:
                    q,bands=structure.forward(model,bx)
                elif auxiliary:
                    q,bands=model.outputs(bx)
                else:
                    q=model(bx)
            q=q.float()
            if structure:
                loss,pixel_loss,terms=structure.loss(q,by,bands)
                unweighted=pixel_loss
                radial_loss=torch.zeros_like(pixel_loss)
                for name,value in terms.items():
                    structure_running[name]=structure_running.get(name,0)+value.detach()*len(batch_ix)
            else:
                if auxiliary:
                    by,*band_targets=by.split(3,dim=1)
                pixel_loss=pixel_objective(q,by,weights)
                unweighted=pixel_loss if weights is None else F.l1_loss(q,by)
                radial_loss=radial_objective(bx,q,by,transform,kind,radial_matrix) if radial_weight else torch.zeros_like(pixel_loss)
                loss=pixel_loss+radial_weight*radial_loss if radial_weight else pixel_loss
                if auxiliary:
                    errors=auxiliary.errors(bands,band_targets)
                    loss=loss+config['stage3_component_weight']*errors.mean()
                    band_running+=errors.detach()*len(batch_ix)
            torch._assert_async(torch.isfinite(loss),'Nonfinite training loss')
            if scaled:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
            else:
                loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip'])
            finite=torch.isfinite(norm)
            if scaled:
                scaler.step(opt); scaler.update()
            else:
                torch._assert_async(finite,'Nonfinite training gradient norm')
                opt.step()
            attempts+=1
            running+=torch.stack((loss.detach(),pixel_loss.detach(),unweighted.detach(),radial_loss.detach(),loss.new_zeros(()))) * len(batch_ix)
            if scaled:
                running[4]+=(~finite).to(running.dtype)
        total,pixel,unweighted,radial,skipped=running.cpu().tolist()
        steps+=attempts-int(skipped)
        training_seconds=time.perf_counter()-epoch_started
        validation_started=time.perf_counter()
        score=None
        if val_ix is not None and (epoch%frequency==0 or epoch==stop):
            vp,_=predict(model,vx,transform,kind,geometry,config,device,val_meta,prepared_features=val_features)
            score=validation_score(vp,vy,meta['halo'][val_ix],config['primary_metric'])
            if not math.isfinite(score):
                raise FloatingPointError('Nonfinite validation score')
        validation_seconds=time.perf_counter()-validation_started if score is not None else 0.
        improved=val_ix is None or (score is not None and score<best-1e-12)
        if improved:
            best=score if score is not None else 0.; best_epoch=epoch; stale=0
            save_checkpoint(out/'checkpoint.pt',dict(**identity,epoch=epoch,weights=model.state_dict(),transform=transform.to_dict()))
        elif score is not None:
            stale+=1
        previous=history[-1]['seconds'] if history else 0.
        entry=dict(epoch=epoch,training_objective=total/samples_per_epoch,pixel_loss=pixel/samples_per_epoch,
                   unweighted_pixel_loss=unweighted/samples_per_epoch,radial_loss=radial/samples_per_epoch,validation_score=score,
                   learning_rate=opt.param_groups[0]['lr'],seconds=previous+time.perf_counter()-epoch_started,
                   optimizer_steps=steps,skipped_steps=int(skipped))
        if auxiliary:
            entry['normalized_component_mae']=dict(zip(names,(band_running/samples_per_epoch).cpu().tolist()))
        if structure:
            entry['structure_loss_components']={k: float(v.cpu())/samples_per_epoch for k,v in structure_running.items()}
        if validation_hook and score is not None:
            validation_hook(entry,history,model,identity,transform,vx,vy,vp,best_epoch)
            validation_seconds=time.perf_counter()-validation_started
            entry['seconds']=previous+time.perf_counter()-epoch_started
        every=config.get('stage3_correction_every',0)
        if score is not None and every and (epoch%every==0 or epoch==stop):
            from .diagnostics import validation_metrics
            scientific=validation_metrics(vx,vy,vp,{k:meta[k][val_ix] for k in ('halo','redshift')},geometry)['overall']
            entry['validation_correction']={k:scientific[k] for k in ('delta_correlation','angular_correlation','delta_l1_skill','radial_change_mae_pp')}
        if profile:
            entry.update(training_seconds=training_seconds,samples_per_second=samples_per_epoch/training_seconds,
                         input_host_seconds=host_input_seconds,transfer_cuda_seconds=(sum(a.elapsed_time(b) for a,b in transfers)/1000 if cuda else None),
                         validation_seconds=validation_seconds,peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if cuda else None)
        history.append(entry)
        scheduler.step()
        if resumable:
            extra_rng={}
            if structure:
                name, rng_keys, pos, has_gauss, cached=np.random.get_state()
                extra_rng=dict(python_rng=random.getstate(),numpy_rng=(name,rng_keys.tolist(),pos,has_gauss,cached))
            save_checkpoint(latest,dict(identity=identity,device=str(device),precision=str(dtype),weights=model.state_dict(),
                optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict() if scaled else None,
                generator=generator.get_state(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(device) if cuda else None,
                progress=[best,best_epoch,stale,steps,history],**extra_rng))
        write_json(out/'history.json',history)
        if validation_hook is None:
            print(f'{family}/{kind}/s{seed} epoch {epoch}/{epochs}: loss={history[-1]["training_objective"]:.5f}, val={score}, best={best_epoch}',flush=True)
    model,transform,saved=load(out/'checkpoint.pt',device)
    if start_epoch>stop:
        write_json(out/'history.json',history)
    summary=dict(family=family,kind=kind,seed=seed,best_epoch=best_epoch,best_validation=best if val_ix is not None else None,
                 trained_epochs=history[-1]['epoch'],seconds=history[-1]['seconds'],parameters=sum(p.numel() for p in model.parameters()),
                 radial_weight=radial_weight,transform=transform.to_dict(),device=str(device),precision=str(dtype or torch.float32),
                 tensor_cache=cache_status,training_tensor_bytes=cache_bytes,optimizer_steps=steps,setup_seconds=setup_seconds,
                 schedule_epochs=schedule_epochs)
    summary.update(augmentation=aug_mode,base_training_maps=len(features),training_views_per_epoch=samples_per_epoch)
    if profile:
        training_seconds=sum(entry['training_seconds'] for entry in history)
        summary.update(training_seconds=training_seconds,
                       mean_training_samples_per_second=len(history)*samples_per_epoch/training_seconds,
                       validation_seconds=sum(entry['validation_seconds'] for entry in history),
                       peak_cuda_bytes=max(entry['peak_cuda_bytes'] for entry in history) if cuda else None)
    if auxiliary:
        summary['training_component_rms']=dict(zip(names,auxiliary.rms.tolist()))
    if structure:
        summary['structure_normalization']=structure.stats
    write_json(out/'run.json',summary)
    return model,transform,summary

def load(path,device='cpu'):
    saved=torch.load(path,map_location='cpu',weights_only=True)
    model=make_model(saved['family'],saved['config']).to(device)
    model.load_state_dict(saved['weights']); model.eval()
    return model,Transform(**saved['transform']),saved
