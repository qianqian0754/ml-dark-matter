"""Training selection and exact paired augmentation for the frozen split."""

from collections import defaultdict

import numpy as np

from src.evaluate import group_key
from src.preprocessing import partition_rows
from src.split_data import MASS_FIELD


def select_training(rows, fold, fraction, seed, scope="z0"):
    """Keep held-out assignments fixed and select a prefix of a seeded halo order."""
    if scope != "z0":
        raise ValueError("Expanded training requires verified lineage coverage for all partitions")
    if isinstance(fraction, bool) or not 0 < fraction <= 1:
        raise ValueError("Training fraction must be in (0, 1]")
    partitions = partition_rows(rows, fold)
    groups = defaultdict(list)
    for members in partitions.values():
        for row in members:
            if row["redshift"] != 0:
                raise ValueError("Expected only z=0 rows in the frozen manifest")
            groups[group_key(row)].append(row)
    for members in groups.values():
        if sorted(r["projection"] for r in members) != [0, 1, 2]:
            raise ValueError("Each halo needs projections 0, 1 and 2")
        if len({r[MASS_FIELD] for r in members}) != 1 or not np.isfinite(members[0][MASS_FIELD]):
            raise ValueError("Each halo needs a consistent finite CDM mass")
    keys = {group_key(row) for row in partitions["train"]}
    order = sorted(keys, key=lambda key: (groups[key][0][MASS_FIELD], key))
    # Sweep in four passes, taking one random member per adjacent block per pass.
    # This disperses nested quarter-size prefixes across the mass range.
    rng = np.random.default_rng(seed)
    blocks = [rng.permutation(len(order[i:i + 4])).tolist() for i in range(0, len(order), 4)]
    positions = [4 * b + blocks[b][j] for j in range(4) for b in rng.permutation(len(blocks))
                 if j < len(blocks[b])]
    count = max(1, round(len(order) * fraction))
    chosen = {order[i] for i in positions[:count]}
    partitions["train"] = [row for row in partitions["train"] if group_key(row) in chosen]
    return partitions


def d4(image, code):
    """Apply one of eight exact symmetries to the final two tensor dimensions."""
    if image.shape[-2] != image.shape[-1] or not 0 <= code < 8:
        raise ValueError("D4 requires square images and a code from 0 through 7")
    rotated = image.rot90(code % 4, (-2, -1))
    return rotated.flip((-1,)) if code >= 4 else rotated


def augment_pair(inputs, targets, codes):
    # Import lazily so split selection and the metadata audit do not need PyTorch.
    import torch

    if len(inputs) != len(targets) or len(inputs) != len(codes):
        raise ValueError("Expected one shared D4 code per pair")
    return (torch.stack([d4(image, code) for image, code in zip(inputs, codes)]),
            torch.stack([d4(image, code) for image, code in zip(targets, codes)]))
