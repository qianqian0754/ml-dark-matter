"""Inspect expansion feasibility using metadata and z=0 development pixels only."""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from src.audit_data import describe
from src.preprocessing import checked_log10, load_frozen_manifest, resolve_channels
from src.split_data import load_audited_dataset

DATASET = Path("data/bahamas_matched.pkl")
MANIFEST = Path("outputs/splits/z0_manifest.json")


def inspect(meta, maps, manifest):
    cdm, sidm = resolve_channels(meta)
    candidates = np.flatnonzero(meta["mask"][:, cdm] & meta["mask"][:, sidm])
    partitions = {row["row_index"]: row for row in manifest["rows"]}
    by_snapshot = defaultdict(dict)
    for i in candidates:
        z = float(meta["redshift"][i])
        if z or partitions[int(i)]["outer_partition"] == "development":
            by_snapshot[z].setdefault(meta["match_id"][i], []).append(int(i))
    development, test = (np.array([i for i, r in partitions.items() if r["outer_partition"] == part])
                         for part in ("development", "test"))
    validation = np.array([i for i in development if partitions[int(i)]["development_fold"] == 1])
    others = candidates[meta["redshift"][candidates] != 0]
    identifiers = {}
    for field in ("match_id", "fof_cdm", "fof_sidm0.1", "idx_combined_cdm", "idx_combined_sidm0.1"):
        values = meta[field]
        external = set(values[others])
        identifiers[field] = {part: len(set(values[rows]) & external)
                              for part, rows in (("development", development), ("fold1_validation", validation), ("test", test))}
    summaries = []
    for z, groups in sorted(by_snapshot.items()):
        if any(sorted(meta["projection"][i] for i in rows) != [0, 1, 2] for rows in groups.values()):
            raise ValueError("Incomplete halo group")
        summary = {"redshift": z, "halos": len(groups), "mask_paired_rows": sum(map(len, groups.values()))}
        for field in ("log10_M200_cdm", "lensing_norm_cdm", "lensing_norm_sidm0.1", "sep_Mpc_h_sidm0.1"):
            summary[field] = describe([np.mean(meta[field][rows]) for rows in groups.values()])
        summaries.append(summary)
    log_level, abs_correction, log_correction = [], [], []
    for rows in by_snapshot[0].values():
        pair_summaries = []
        for i in rows:
            x, y = (checked_log10(maps[i, channel]) for channel in (cdm, sidm))
            pair_summaries.append([x.mean(), np.abs(y - x).mean(), (y - x).mean()])
        x, absolute, signed = np.mean(pair_summaries, axis=0)
        log_level.append(x)
        abs_correction.append(absolute)
        log_correction.append(signed)
    return {
        "source_rows": len(maps), "metadata_keys": sorted(meta), "candidate_count": len(candidates),
        "recorded_image_quantity": str(meta["image_quantity"]),
        "cross_snapshot_identifier_overlap_distinct_values": identifiers,
        "metadata_by_snapshot": summaries,
        "z0_development_map_statistics_dex": {"mean_log_cdm": describe(log_level),
                                             "mean_absolute_correction": describe(abs_correction),
                                             "signed_correction": describe(log_correction)},
    }


def main():
    meta, maps, dataset = load_audited_dataset(DATASET)
    manifest, _ = load_frozen_manifest(MANIFEST, dataset["sha256"])
    result = inspect(meta, maps, manifest)
    print(json.dumps({"dataset": dataset, "split_id": manifest["split_id"], **result}, indent=2))


if __name__ == "__main__":
    main()
