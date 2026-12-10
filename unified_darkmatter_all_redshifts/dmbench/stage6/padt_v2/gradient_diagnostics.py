"""Read-only weighted loss gradients and atomic, resumable diagnostic events."""
from contextlib import contextmanager
from hashlib import sha256
import math
import random
import time

import numpy as np
import torch

from ...io import digest, read_json, write_csv, write_json
from ...pipeline import fingerprint
from ...stage4 import locked, publish_directory
from ...stage5.experiment import receipt, verify_receipt
from ..padt.physics import TERMS

MODELS = ('padt-radial', 'padt-tv-low', 'padt-tv-strong', 'padt-physics', 'padt-physics-first')
GROUPS = ('radial_mlp', 'spatial_unet', 'detail_cnn', 'all')
IDENTITY = ('protocol_id','model_id','epoch')
NORM_COLUMNS = (*IDENTITY,'parameter_group','loss_name','configured_weight','normalization_scale','raw_loss',
                'weighted_loss','weighted_gradient_l2','relative_gradient_norm','diagnostic_row_hash')
ALIGNMENT_COLUMNS = (*IDENTITY,'parameter_group','physical_loss_name','cosine_similarity_with_log_mae',
                     'total_weighted_gradient_l2','diagnostic_row_hash')


def row_hash(rows):
    return sha256(np.ascontiguousarray(rows, dtype='<i8').tobytes()).hexdigest()


def freeze_batch(fit_rows, fit_hash, smoke):
    fit = np.sort(np.asarray(fit_rows, dtype=np.int64))
    rows = np.sort(np.random.default_rng(433).choice(fit, size=min(16, len(fit)), replace=False))
    return dict(row_ids=rows.tolist(), row_count=len(rows), seed=433, fit_partition_sha256=fit_hash,
                diagnostic_row_hash=row_hash(rows), epochs=[1, 2] if smoke else [1, 5, 15, 30],
                models=list(MODELS))


def verify_batch(batch, fit_rows, fit_hash, smoke):
    rows = batch['row_ids']
    if (rows != sorted(set(rows)) or not set(rows) <= set(fit_rows)
            or len(rows) != (min(16, len(fit_rows)) if smoke else 16) or not rows
            or batch['row_count'] != len(rows) or batch['seed'] != 433
            or batch['fit_partition_sha256'] != fit_hash or batch['diagnostic_row_hash'] != row_hash(rows)
            or batch['epochs'] != ([1, 2] if smoke else [1, 5, 15, 30]) or batch['models'] != list(MODELS)):
        raise ValueError('The frozen diagnostic batch, row hash or schedule is invalid')


def shared_normalization(out, state, stats, stats_hash, initialize=False):
    if 'diagnostics' not in state:
        return None
    ref = torch.as_tensor(stats['loss_reference'], device=state['device']).clamp_min(1e-6)
    expected = dict(loss_names=list(TERMS), scales=(ref[0]/ref).tolist(), fit_only_p4_raw=stats['loss_reference'],
                    fit_partition_sha256=state['row_sha256']['fit'], fit_statistics_sha256=stats_hash,
                    prior_sha256=fingerprint(stats['prior']))
    folder = out/'loss_normalization'
    if initialize and not folder.exists():
        with locked(out/'loss_normalization.lock'):
            if not folder.exists():
                with publish_directory(folder) as tmp:
                    write_json(tmp/'scales.json', expected)
                    receipt(tmp, state, ('scales.json',))
    marker = verify_receipt(folder, state)
    stored = read_json(folder/'scales.json')
    if stored != expected:
        raise ValueError('Shared loss normalization differs from the frozen fit P4 reference')
    return dict(**stored, sha256=marker['artifacts']['scales.json'])


def parameter_groups(model):
    parameters = tuple(p for p in model.parameters() if p.requires_grad)
    membership = {id(p):i for i,p in enumerate(parameters)}
    groups = {name:tuple(membership[id(p)] for p in component.parameters() if p.requires_grad)
              for name, component in zip(GROUPS, (model.expert.net, model.unet, model.detail))}
    indices = [i for group in groups.values() for i in group]
    if any(not g for g in groups.values()) or sorted(indices) != list(range(len(parameters))):
        raise ValueError('Diagnostic parameter groups must partition all trainable parameters')
    return parameters, dict(**groups, all=tuple(range(len(parameters))))


@contextmanager
def preserve_state(model):
    python_state, numpy_state = random.getstate(), np.random.get_state()
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    modes = [(module, module.training) for module in model.modules()]
    grads = [(p,p.grad,p.grad.detach().clone() if p.grad is not None else None,
              p.grad._version if p.grad is not None else None) for p in model.parameters()]
    try:
        model.eval()
        yield
    finally:
        for module, training in modes:
            module.training = training
        for parameter, gradient, saved, version in grads:
            if gradient is not None and gradient._version != version:
                with torch.no_grad():
                    gradient.copy_(saved)
            if parameter.grad is not gradient:
                parameter.grad = gradient
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


def measure(model, objectives, batch, weights, scales, identity):
    """One FP32 forward, with no writes through model parameters or training buffers."""
    parameters, groups = parameter_groups(model)
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError('Gradient diagnostics require existing float32 master parameters')
    with preserve_state(model), torch.enable_grad(), torch.autocast(batch.device.type, enabled=False):
        # Isolate buffers while differentiating with respect to the original parameters.
        buffers = {name:value.detach().clone() for name,value in model.named_buffers()}
        x, target = batch[:, :1].float(), batch[:, 1:].float()
        forecast, _ = torch.func.functional_call(model, buffers, (x,))
        terms = objectives(x, target, forecast)
        raw = [float(t.detach()) for t in terms]
        if not all(math.isfinite(v) for v in raw):
            invalid = [name for name, v in zip(TERMS, raw) if not math.isfinite(v)]
            raise FloatingPointError(f'Nonfinite loss in {identity}: {", ".join(invalid)}')
        active = [i for i,w in enumerate(weights) if w != 0 and terms[i].requires_grad]
        gradients = [None]*len(TERMS)
        weighted = [float((terms[i].detach()*scales[i]*w)) if w else 0. for i,w in enumerate(weights)]
        for n,i in enumerate(active):
            gradients[i] = torch.autograd.grad(terms[i]*scales[i]*weights[i], parameters,
                                               retain_graph=n+1<len(active), create_graph=False, allow_unused=True)
        for i,w in enumerate(weights):
            tensors = gradients[i] or ()
            if w and (not math.isfinite(weighted[i]) or any(g is not None and not torch.isfinite(g).all() for g in tensors)):
                raise FloatingPointError(f'Nonfinite weighted loss or gradient in {identity}: {TERMS[i]}')
    return summarize_gradients(raw, weighted, weights, scales, gradients, groups, identity)


def summarize_gradients(raw, weighted, weights, scales, grads, groups, identity):
    def inner(a, b, indices):
        if a is None or b is None:
            return 0.
        return sum(float((a[i].double()*b[i].double()).sum()) for i in indices
                   if a[i] is not None and b[i] is not None)

    size = len(groups['all'])
    combined = tuple(sum(g[i] for g in grads if g is not None and g[i] is not None)
                     if any(g is not None and g[i] is not None for g in grads) else None for i in range(size))
    norms, alignment = [], []
    for group, indices in groups.items():
        lengths = [math.sqrt(inner(g, g, indices)) for g in grads]
        total = math.sqrt(inner(combined, combined, indices))
        denom = sum(lengths)
        for i, term in enumerate(TERMS):
            norms.append(dict(**identity, parameter_group=group, loss_name=term, configured_weight=weights[i],
                              normalization_scale=scales[i], raw_loss=raw[i], weighted_loss=weighted[i],
                              weighted_gradient_l2=lengths[i], relative_gradient_norm=lengths[i]/denom if denom else None))
        for i, term in enumerate(TERMS[1:], 1):
            product = lengths[0]*lengths[i]
            cosine = inner(grads[0], grads[i], indices)/product if product else None
            alignment.append(dict(**identity, parameter_group=group, physical_loss_name=term,
                                  cosine_similarity_with_log_mae=None if cosine is None else max(-1., min(1., cosine)),
                                  total_weighted_gradient_l2=total))
    return norms, alignment


def weights_hash(weights):
    digestor = sha256()
    for name, tensor in weights.items():
        digestor.update(name.encode()+b'\0')
        digestor.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digestor.hexdigest()


class Events:
    """Bind an event to its epoch weights. Epoch state is committed after the event."""
    def __init__(self, folder, state, name, source, normalization):
        self.folder, self.state, self.name = folder, state, name
        self.source, self.normalization = source, normalization
        self.batch = state['diagnostics']
        self.device = torch.device(state['device'])
        self.weights = state['config']['objectives'][name]
        self.scales = normalization['scales']

    def identity(self, epoch):
        return dict(protocol_id=self.state['protocol_id'], model_id=self.name, epoch=epoch,
                    diagnostic_row_hash=self.batch['diagnostic_row_hash'])

    def path(self, epoch):
        return self.folder/f'epoch-{epoch:02d}.json'

    def record(self, epoch, model, objectives, weights):
        verify_batch(self.batch, self.state['rows']['fit'], self.state['row_sha256']['fit'], self.state['smoke'])
        lookup = {int(row):i for i, row in enumerate(self.source.meta['row'])}
        locations = [lookup[i] for i in self.batch['row_ids']]
        if not np.all(np.isin(self.source.meta['fold'][locations], (1,2,3))):
            raise ValueError('Diagnostic batch must come from fit folds')
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        batch = torch.as_tensor(self.source.maps[locations], device=self.device, dtype=torch.float32)
        identity = self.identity(epoch)
        norms, alignment = measure(model, objectives, batch, self.weights, self.scales, identity)
        stamp = weights_hash(weights)
        event = dict(**identity, weights_sha256=stamp, normalization_sha256=self.normalization['sha256'],
                     seconds=time.perf_counter()-started, norms=norms, alignment=alignment)
        write_json(self.path(epoch), dict(event=event, sha256=fingerprint(event)))
        return stamp

    def read(self, epoch, stamp):
        verify_batch(self.batch, self.state['rows']['fit'], self.state['row_sha256']['fit'], self.state['smoke'])
        payload = read_json(self.path(epoch))
        event = payload['event']
        identity = self.identity(epoch)
        if (fingerprint(event) != payload['sha256'] or any(event[k] != v for k,v in identity.items())
                or event['weights_sha256'] != stamp or event['normalization_sha256'] != self.normalization['sha256']):
            raise ValueError(f'Inconsistent diagnostic event for {self.name} epoch {epoch}')
        validate_records(event['norms'], event['alignment'], [identity], self.state, self.scales)
        if not math.isfinite(event['seconds']) or event['seconds'] < 0:
            raise ValueError(f'Invalid diagnostic runtime for {self.name} epoch {epoch}')
        return event

    def committed(self, saved):
        epochs = [e for e in self.batch['epochs'] if e <= len(saved['history'])]
        stamps = saved.get('diagnostic_events', {})
        if sorted(stamps) != epochs:
            raise ValueError(f'Committed diagnostic schedule differs for {self.name}')
        return stamps

    def recover(self, saved, model, objectives):
        stamps = self.committed(saved)
        for epoch, stamp in stamps.items():
            try:
                self.read(epoch, stamp)
            except (OSError, ValueError, KeyError, TypeError) as failure:
                current = epoch == len(saved['history'])
                weights = saved['weights'] if current else saved['snapshots'].get(epoch)
                if weights is None or weights_hash(weights) != stamp:
                    raise ValueError(f'Cannot recover {self.name} epoch {epoch} diagnostic from retained weights') from failure
                model.load_state_dict(weights)
                self.record(epoch, model, objectives, weights)
        model.load_state_dict(saved['weights'])
        return stamps


def validate_records(norms, alignment, identities, state, scales):
    for records, label, terms in ((norms,'loss_name',TERMS), (alignment,'physical_loss_name',TERMS[1:])):
        keys = (*IDENTITY,'diagnostic_row_hash','parameter_group',label)
        expected = {(*(identity[k] for k in keys[:-2]),group,term)
                    for identity in identities for group in GROUPS for term in terms}
        actual = [tuple(r[key] for key in keys) for r in records]
        if len(actual) != len(expected) or set(actual) != expected:
            raise ValueError(f'Incorrect diagnostic count or duplicate keys for {label}')
        for row in records:
            if label == 'loss_name':
                i = TERMS.index(row[label])
                weight = state['config']['objectives'][row['model_id']][i]
                if (row['configured_weight'] != weight or row['normalization_scale'] != scales[i]
                        or any(not math.isfinite(row[k]) for k in ('raw_loss','weighted_loss','weighted_gradient_l2'))
                        or row['weighted_gradient_l2'] < 0
                        or (not weight and (row['weighted_loss'] != 0 or row['weighted_gradient_l2'] != 0))):
                    raise ValueError(f'Invalid diagnostic record: {row}')
                value, interval = row['relative_gradient_norm'], (0,1)
            else:
                total = row['total_weighted_gradient_l2']
                if not math.isfinite(total) or total < 0:
                    raise ValueError(f'Invalid diagnostic total norm: {row}')
                value, interval = row['cosine_similarity_with_log_mae'], (-1,1)
            if value is not None and not interval[0] <= value <= interval[1]:
                raise ValueError(f'Invalid normalized diagnostic record: {row}')


def publish_tables(tmp, out, state, source, normalization):
    events, identities = [], []
    for name in MODELS:
        folder = out/'training'/name
        catalog = read_json(folder/'selected/catalog.json')
        if digest(folder/'latest.pt') != catalog['latest_sha256']:
            raise ValueError(f'Diagnostic training checkpoint changed for {name}')
        saved = torch.load(folder/'latest.pt', weights_only=True, map_location='cpu')
        reader = Events(folder/'diagnostics', state, name, source, normalization)
        stamps = reader.committed(saved)
        for epoch in reader.batch['epochs']:
            events.append(reader.read(epoch, stamps[epoch]))
            identities.append(reader.identity(epoch))
    norms = [row for event in events for row in event['norms']]
    alignment = [row for event in events for row in event['alignment']]
    validate_records(norms, alignment, identities, state, normalization['scales'])
    write_csv(tmp/'gradient_norms.csv', [{k:r[k] for k in NORM_COLUMNS} for r in norms])
    write_csv(tmp/'gradient_alignment.csv', [{k:r[k] for k in ALIGNMENT_COLUMNS} for r in alignment])
    write_csv(tmp/'gradient_runtime.csv', [{k:event[k] for k in ('model_id','epoch','seconds')} for event in events])
    write_json(tmp/'loss_normalization.json', normalization)
    write_json(tmp/'diagnostic_batch.json', state['diagnostics'])
