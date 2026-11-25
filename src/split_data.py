"""Create the fixed Phase 2A manifest for the audited BAHAMAS z=0 sample."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import pickle
import platform

import numpy as np

from src.audit_data import CHANNELS, PROJECTIONS, check_schema, describe

REDSHIFT = 0.0
SEED = 433
TEST_FRACTION = 0.20
FOLD_COUNT = 5
EXPECTED_PAIRS = 849
EXPECTED_GROUPS = 283
AUDITED_SHA256 = "f86c16868f4b5e42e0c73c802b1f2961cf3bcf3d476f6d8c7fd2dde8ac0b735c"
MASS_FIELD = "log10_M200_cdm"


def select_eligible_rows(meta, maps):
    """Return zero-based source indices for the finite positive pairs at z=0."""
    channels = [meta["channels"].index(name) for name in CHANNELS[:2]]
    cdm, sidm = channels
    mask = meta["mask"]
    at_snapshot = meta["redshift"] == REDSHIFT
    candidates = np.flatnonzero(at_snapshot & mask[:, cdm] & mask[:, sidm])
    eligible = []
    for index in candidates.tolist():
        # Integer indexing keeps each channel image a view.
        images = (maps[index, cdm], maps[index, sidm])
        if all(np.isfinite(image).all() and (image > 0).all() for image in images):
            eligible.append(index)
    return eligible, {
        "snapshot_rows": int(at_snapshot.sum()),
        "mask_excluded": int(at_snapshot.sum()) - len(candidates),
        "mask_selected": len(candidates),
        "pixel_excluded": len(candidates) - len(eligible),
        "eligible_pairs": len(eligible),
    }


def group_rows(meta, indices):
    """Confirm the audited halo keys and one row per projection."""
    groups = defaultdict(list)
    for index in indices:
        match_id = meta["match_id"][index]
        fof_cdm = int(meta["fof_cdm"][index])
        if fof_cdm < 0 or match_id != f"z{REDSHIFT:.3f}_{fof_cdm}":
            raise ValueError(f"CDM FoF and match ID disagree at row {index}: {fof_cdm}, {match_id!r}")
        groups[match_id].append({
            "row_index": index,
            "match_id": match_id,
            "fof_cdm": fof_cdm,
            "redshift": float(meta["redshift"][index]),
            "projection": int(meta["projection"][index]),
            MASS_FIELD: float(meta[MASS_FIELD][index]),
        })
    for match_id, rows in groups.items():
        if sorted(row["projection"] for row in rows) != list(PROJECTIONS):
            raise ValueError(f"{match_id!r} must contain exactly projections {PROJECTIONS}")
        masses = [row[MASS_FIELD] for row in rows]
        if not np.isfinite(masses).all() or len(set(masses)) != 1:
            raise ValueError(f"{match_id!r} must have one finite CDM mass across all projections")
    return groups


def assign_groups(groups, seed=SEED):
    """Balance nearby mass ranks across the outer partition and CV folds."""
    rng = np.random.Generator(np.random.PCG64(seed))
    ordered = sorted(groups, key=lambda key: (groups[key][0][MASS_FIELD], key))
    test_count = round(len(ordered) * TEST_FRACTION)
    if test_count < 1 or len(ordered) - test_count < FOLD_COUNT:
        raise ValueError("Too few halo groups for the test set and five development folds")

    # Split sorted ranks into equally sized neighborhoods, then sample one per neighborhood.
    test_groups = {str(rng.choice(block)) for block in np.array_split(ordered, test_count)}
    assignments = {key: ("test", None) for key in ordered if key in test_groups}
    development = [key for key in ordered if key not in test_groups]
    for start in range(0, len(development), FOLD_COUNT):
        block = development[start:start + FOLD_COUNT]
        labels = rng.permutation(FOLD_COUNT)[:len(block)] + 1
        assignments.update((key, ("development", int(fold))) for key, fold in zip(block, labels))
    return assignments


def make_manifest(meta, maps, dataset):
    indices, selection = select_eligible_rows(meta, maps)
    if selection["mask_selected"] != EXPECTED_PAIRS or len(indices) != EXPECTED_PAIRS:
        raise ValueError(
            f"Expected {EXPECTED_PAIRS} mask-selected and eligible z=0 pairs, "
            f"found {selection['mask_selected']} mask-selected and {len(indices)} eligible"
        )
    groups = group_rows(meta, indices)
    if len(groups) != EXPECTED_GROUPS:
        raise ValueError(f"Expected {EXPECTED_GROUPS} z=0 groups, found {len(groups)}")
    assignments = assign_groups(groups)
    rows = []
    for key, members in groups.items():
        partition, fold = assignments[key]
        rows.extend(dict(row, outer_partition=partition, development_fold=fold) for row in members)
    rows.sort(key=lambda row: row["row_index"])

    def summarize(keys):
        return {
            "groups": len(keys),
            "image_pairs": sum(len(groups[key]) for key in keys),
            MASS_FIELD: describe([groups[key][0][MASS_FIELD] for key in keys]),
        }

    config = {
        "redshift": REDSHIFT,
        "input_channel": CHANNELS[0],
        "target_channel": CHANNELS[1],
        "eligibility": "Both mask entries true and all pixels in both maps finite and strictly positive",
        "matching_separation_filter": None,
        "group_key": ["redshift", "match_id"],
        "required_projections": list(PROJECTIONS),
        "mass_balance_field": MASS_FIELD,
        "target_test_fraction": TEST_FRACTION,
        "development_folds": list(range(1, FOLD_COUNT + 1)),
        "assignment_method": "Sort groups by (CDM mass, match_id). Divide into near-equal rank blocks "
        "and select one test group per block. Assign distinct random folds within each consecutive "
        "block of up to five development groups in mass order.",
        "rng": "NumPy PCG64",
        "seed": SEED,
    }
    split_identity = {
        "dataset_sha256": dataset["sha256"],
        "config": config,
        "rows": rows,
    }
    split_id = hashlib.sha256(json.dumps(split_identity, sort_keys=True).encode("utf-8")).hexdigest()
    return {
        "schema_version": 1,
        "split_id": split_id,
        "dataset": dataset,
        "software": {"python": platform.python_version(), "numpy": np.__version__},
        "config": config,
        "selection": selection,
        "summary": {
            "development": summarize([key for key, (part, _) in assignments.items() if part == "development"]),
            "test": summarize([key for key, (part, _) in assignments.items() if part == "test"]),
            "development_folds": {
                str(fold): summarize([key for key, (_, label) in assignments.items() if label == fold])
                for fold in config["development_folds"]
            },
        },
        "rows": rows,
    }


def load_audited_dataset(path):
    with path.open("rb") as handle:
        fingerprint = hashlib.file_digest(handle, "sha256").hexdigest()
        if fingerprint != AUDITED_SHA256:
            raise ValueError(f"Dataset SHA-256 {fingerprint} differs from the audited {AUDITED_SHA256}")
        handle.seek(0)
        meta, maps = pickle.load(handle)
    check_schema(meta, maps)
    maps.flags.writeable = False
    return meta, maps, {"filename": path.name, "sha256": fingerprint}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/bahamas_matched.pkl"),
                        help="Path to the trusted, audited pickle")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/splits"))
    args = parser.parse_args()
    try:
        meta, maps, dataset = load_audited_dataset(args.dataset)
        manifest = make_manifest(meta, maps, dataset)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Phase 2A stopped: {exc}\n")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "z0_manifest.json"
    output.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(manifest['rows'])} image pairs to {output}")


if __name__ == "__main__":
    main()
