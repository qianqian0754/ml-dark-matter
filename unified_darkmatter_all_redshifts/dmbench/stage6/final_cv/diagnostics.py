"""Extend v2.1 loss-gradient summaries to every pair of active terms."""
from itertools import combinations
import math

import numpy as np
import torch

from ...io import read_json, write_json
from ...pipeline import fingerprint
from ..padt.physics import TERMS
from ..padt_v2.gradient_diagnostics import parameter_groups, preserve_state, row_hash, summarize_gradients, weights_hash


def batch_manifest(state):
    fit = np.sort(np.asarray(state['rows']['fit'],dtype=np.int64))
    ids = np.sort(np.random.default_rng(433).choice(fit,size=min(16,len(fit)),replace=False))
    if not state['smoke'] and len(ids)!=16:
        raise ValueError('Formal gradient diagnostics must have 16 fit projections')
    return dict(row_ids=ids.tolist(),diagnostic_row_hash=row_hash(ids),fit_partition_sha256=state['row_sha256']['fit'],
                seed=433,epochs=[1] if state['smoke'] else [1,5,15,30])


def measure(model, objectives, batch, nominal, effective, scales, glob, identity):
    params, groups = parameter_groups(model)
    if any(p.dtype!=torch.float32 for p in params):
        raise ValueError('Diagnostic parameters must be float32')
    with preserve_state(model),torch.enable_grad(),torch.autocast(batch.device.type,enabled=False):
        buffers = {n:v.detach().clone() for n,v in model.named_buffers()}
        x,y = batch[:,:1].float(),batch[:,1:].float()
        estimate,_ = torch.func.functional_call(model,buffers,(x,))
        raw_terms = objectives(x,y,estimate)
        normalized = raw_terms*raw_terms.new_tensor(scales)
        weighted = normalized*raw_terms.new_tensor(effective)
        raw, norm, values = raw_terms.detach().tolist(),normalized.detach().tolist(),weighted.detach().tolist()
        gradients = [None]*len(TERMS)
        active = [i for i,w in enumerate(effective) if w and weighted[i].requires_grad]
        for j,i in enumerate(active):
            g = torch.autograd.grad(weighted[i],params,retain_graph=j+1<len(active),allow_unused=True)
            if not math.isfinite(values[i]) or any(t is not None and not torch.isfinite(t).all() for t in g):
                raise FloatingPointError(f'Nonfinite diagnostic for {identity}, {TERMS[i]}')
            gradients[i] = g
    norms, log_pairs = summarize_gradients(raw,values,effective,scales,gradients,groups,identity)
    lookup = {(r['parameter_group'],r['loss_name']):r['weighted_gradient_l2'] for r in norms}
    pairs = [dict(**identity,parameter_group=r['parameter_group'],left=TERMS[0],right=r['physical_loss_name'],
                  cosine=r['cosine_similarity_with_log_mae'],total_gradient_l2=r['total_weighted_gradient_l2'])
             for r in log_pairs]
    for group, ids in groups.items():
        for i,j in combinations(range(1,len(TERMS)),2):
            denom = lookup[group,TERMS[i]]*lookup[group,TERMS[j]]
            val = None
            if denom:
                a,b = gradients[i],gradients[j]
                dot = sum(float((a[k].double()*b[k].double()).sum()) for k in ids
                          if a[k] is not None and b[k] is not None)
                val = min(1.,max(-1.,dot/denom))
            pairs.append(dict(**identity,parameter_group=group,left=TERMS[i],right=TERMS[j],cosine=val))
    for row in norms:
        i = TERMS.index(row['loss_name'])
        row.update(nominal_weight=nominal[i],global_factor=glob,normalized_loss=norm[i],
                   effective_weight=effective[i],effective_raw_coefficient=effective[i]*scales[i])
    return norms,pairs


def event(path, source, state, name, epoch, weights, model, objectives, scales, batch):
    ids = batch['row_ids']
    if row_hash(ids)!=batch['diagnostic_row_hash'] or not set(ids)<=set(state['rows']['fit']):
        raise ValueError('Gradient diagnostic batch provenance changed')
    stamp = weights_hash(weights)
    identity = dict(protocol_id=state['protocol_id'],fold=state['fold'],model_id=name,epoch=epoch,
                    diagnostic_row_hash=batch['diagnostic_row_hash'])
    if path.is_file():
        payload = read_json(path)
        if payload['sha256']==fingerprint(payload['record']) and payload['record']['identity']==identity:
            if payload['record']['weights_sha256']==stamp:
                return
    index = {int(r):i for i,r in enumerate(source.meta['row'])}
    maps = torch.as_tensor(source.maps[[index[r] for r in ids]],dtype=torch.float32,device=state['device'])
    model.load_state_dict(weights)
    norms,pairs = measure(model,objectives,maps,state['nominal'][name],state['effective'][name],scales,
                          state['global_factors'][name],identity)
    record = dict(identity=identity,weights_sha256=stamp,norms=norms,alignment=pairs)
    write_json(path,dict(record=record,sha256=fingerprint(record)))
