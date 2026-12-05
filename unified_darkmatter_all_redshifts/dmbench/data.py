"""Complete-label cohort and mass-balanced halo grouping. No target imputation."""
from pathlib import Path
import numpy as np
from .io import CHANNELS, digest, load_source, read_json, write_json, write_csv

def assign_groups(halo, mass, seed=433, test_fraction=0.2, folds=5):
    halo = np.asarray(halo).astype(str)
    mass = np.asarray(mass, dtype=float)
    keys = np.unique(halo)
    if len(keys) < 2*folds+1:
        raise ValueError('Too few independent halos')
    masses = {}
    for key in keys:
        values = mass[halo==key]
        if not np.isfinite(values).all() or not np.all(values==values[0]):
            raise ValueError(f'Inconsistent CDM mass for {key}')
        masses[key] = values[0]
    ordered = sorted(keys, key=lambda k:(masses[k], k))
    rng = np.random.default_rng(seed)
    ntest = max(1, round(len(keys)*test_fraction))
    test = {str(rng.choice(block)) for block in np.array_split(ordered, ntest)}
    assignments = {key:-1 for key in test}
    dev = [key for key in ordered if key not in test]
    for start in range(0, len(dev), folds):
        block = dev[start:start+folds]
        labels = rng.permutation(folds)[:len(block)]
        assignments.update({key:int(fold) for key,fold in zip(block,labels)})
    return np.array([assignments[key] for key in halo],dtype=np.int16)

def check_split(halo, fold):
    halo = np.asarray(halo).astype(str)
    if any(len(np.unique(fold[halo==h])) != 1 for h in np.unique(halo)):
        raise ValueError('Halo leakage across partitions')
    if set(fold.tolist()) != set(range(-1,5)):
        raise ValueError('Expected test partition and all five folds')

def prepare(source, out, redshift=0.0, seed=433):
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    if (out/'cohort.json').exists():
        old = read_json(out/'cohort.json')
        if old['source_sha256'] != digest(source) or old['redshift'] != redshift or old['split_seed'] != seed:
            raise ValueError('Cache belongs to a different source/protocol; choose a new directory')
        return load_cache(out)
    meta, maps = load_source(source)
    supplied = np.asarray(meta['mask'],dtype=bool)
    finite = np.isfinite(maps).all((-2,-1))
    positive = (maps>0).all((-2,-1))
    valid = supplied & finite & positive
    redshifts = np.asarray(meta['redshift'],dtype=float)
    if redshift != 'all':
        redshift = float(redshift)
    selected = np.isfinite(redshifts) & valid.all(1)
    if redshift != 'all':
        selected &= np.isclose(redshifts,redshift,rtol=0,atol=1e-8)
    rows = np.flatnonzero(selected)
    match_id = np.asarray(meta['match_id'][rows]).astype(str)
    # IDs may repeat across snapshots; no cross-snapshot lineage is assumed.
    halo = (np.array([f'z={float(z)!r}|{h}' for z,h in zip(redshifts[rows],match_id)])
            if redshift == 'all' else match_id)
    projection = np.asarray(meta['projection'][rows])
    mass = np.asarray(meta['log10_M200_cdm'][rows])
    for key in np.unique(halo):
        if sorted(projection[halo==key].tolist()) != [0,1,2]:
            raise ValueError(f'{key}: expected exactly three distinct projections')
    fold = assign_groups(halo,mass,seed)
    check_split(halo,fold)
    # Raw float64 values are preserved; transformed training tensors use float32.
    np.save(out/'maps.npy',maps[rows])
    np.savez(out/'cohort.npz',row=rows,halo=halo,projection=projection,mass=mass,fold=fold,
             redshift=redshifts[rows],match_id=match_id)
    summary = dict(source_name=Path(source).name,source_sha256=digest(source),redshift=redshift,split_seed=seed,
        channels=CHANNELS,image_quantity=meta.get('image_quantity','unspecified'),map_shape=list(maps.shape[-2:]),
        n_halos=len(np.unique(halo)),n_projections=len(rows),test_halos=len(np.unique(halo[fold<0])),
        development_halos=len(np.unique(halo[fold>=0])),fold_halos={str(k):len(np.unique(halo[fold==k])) for k in range(5)},
        criterion='All four masks true; every pixel finite and strictly positive; complete projection triplets',
        grouping='(redshift, match_id); cross-snapshot lineage is unknown',
        redshift_counts={str(float(z)):int(np.sum(redshifts[rows]==z)) for z in np.unique(redshifts[rows])},
        mask_true_invalid=int((supplied & ~valid).sum()),physical_pixel_scale=None,
        test_status='Repartitioned internal benchmark. Previously inspected simulated halos are not a new external test sample.')
    write_csv(out/'manifest.csv',[dict(row=int(r),halo=h,redshift=float(redshifts[r]),projection=int(p),mass=float(m),fold=int(f),
        partition='test' if f<0 else 'development') for r,h,p,m,f in zip(rows,halo,projection,mass,fold)])
    write_json(out/'cohort.json',summary)
    return load_cache(out)

def load_cache(out):
    out = Path(out)
    with np.load(out/'cohort.npz',allow_pickle=False) as f:
        meta = {k:f[k] for k in f.files}
    check_split(meta['halo'],meta['fold'])
    maps = np.load(out/'maps.npy',mmap_mode='r',allow_pickle=False)
    summary = read_json(out/'cohort.json')
    n = len(maps)
    if maps.shape != (n,4,*summary['map_shape']) or any(v.shape != (n,) for v in meta.values()):
        raise ValueError('Cache map or metadata shape mismatch')
    if len(np.unique(meta['row'])) != n:
        raise ValueError('Duplicate source rows in cache')
    order = np.lexsort((meta['projection'],meta['halo']))
    if (n % 3 or not np.array_equal(meta['projection'][order],np.tile([0,1,2],n//3))
            or not np.array_equal(meta['halo'][order][::3],meta['halo'][order][2::3])
            or not np.isfinite(meta['mass']).all()):
        raise ValueError('Invalid halo projections or CDM mass in cache')
    for key in ('mass','redshift','match_id'):
        if key in meta:
            groups = meta[key][order].reshape(-1,3)
            if not np.all(groups == groups[:,:1]):
                raise ValueError(f'Inconsistent {key} across halo projections')
    return maps,meta,summary

def partitions(meta, validation_fold):
    fold=meta['fold']
    if validation_fold not in range(5):
        raise ValueError('Validation fold must be 0..4')
    return np.flatnonzero((fold>=0)&(fold!=validation_fold)),np.flatnonzero(fold==validation_fold)

def d4_numpy(a, code):
    if code not in range(8) or a.shape[-2]!=a.shape[-1]:
        raise ValueError('D4 needs square maps and code 0..7')
    a=np.rot90(a,code%4,axes=(-2,-1))
    return np.flip(a,axis=-1) if code>=4 else a


def augmentation_mode(config):
    mode = config.get('augmentation', 'random_d4' if config.get('augment_d4', False) else 'none')
    if mode not in ('none', 'random_d4', 'rot4'):
        raise ValueError(f'Unknown augmentation mode: {mode}')
    return mode


def training_views(n, config):
    """Virtual views: no additional image arrays, no validation/test expansion."""
    if augmentation_mode(config) == 'rot4':
        return np.repeat(np.arange(n),4),np.tile(np.arange(4),n)
    return np.arange(n),np.zeros(n,dtype=int)
