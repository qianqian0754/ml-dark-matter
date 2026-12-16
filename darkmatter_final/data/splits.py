"""Mass-ordered snapshot-halo assignment and frozen cross-validation roles."""
import numpy as np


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


def partitions(meta, validation_fold):
    fold=meta['fold']
    if validation_fold not in range(5):
        raise ValueError('Validation fold must be 0..4')
    return np.flatnonzero((fold>=0)&(fold!=validation_fold)),np.flatnonzero(fold==validation_fold)
