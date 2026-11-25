"""Fit and verify preprocessing for a development fold of the frozen z=0 split."""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from src.split_data import CHANNELS, FOLD_COUNT, load_audited_dataset

FROZEN_SPLIT_ID = "9a555b2c732a5f27e21fe78111fc907c1abfb99e9a3bdd485c590886234b8c28"
FOLDS = tuple(range(1, FOLD_COUNT + 1))
OUTPUT_DTYPE = np.float32


def load_frozen_manifest(path, dataset_sha256):
    raw = path.read_bytes()
    manifest = json.loads(raw)
    config = manifest["config"]
    if manifest["schema_version"] != 1 or manifest["dataset"]["sha256"] != dataset_sha256:
        raise ValueError("Manifest schema or dataset fingerprint does not match the audited data")
    identity = {"dataset_sha256": dataset_sha256, "config": config, "rows": manifest["rows"]}
    split_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()
    if split_id != manifest["split_id"] or split_id != FROZEN_SPLIT_ID:
        raise ValueError("Manifest assignments or configuration differ from the frozen z=0 split")
    return manifest, hashlib.sha256(raw).hexdigest()


def partition_rows(rows, validation_fold):
    """Assign development roles while preserving source rows and group metadata."""
    if validation_fold not in FOLDS:
        raise ValueError(f"Validation fold must be one of {FOLDS}")
    partitions = {"train": [], "validation": [], "test": []}
    seen = set()
    group_assignments = {}
    for row in rows:
        index = row["row_index"]
        if index in seen:
            raise ValueError(f"Duplicate manifest row {index}")
        seen.add(index)
        outer, fold = row["outer_partition"], row["development_fold"]
        group = (row["redshift"], row["match_id"])
        if group_assignments.setdefault(group, (outer, fold)) != (outer, fold):
            raise ValueError(f"Conflicting assignments for group {group}")
        if outer == "test" and fold is None:
            partition = "test"
        elif outer == "development" and fold in FOLDS:
            partition = "validation" if fold == validation_fold else "train"
        else:
            raise ValueError(f"Invalid partition or fold for row {index}")
        partitions[partition].append(dict(row, partition=partition))
    return partitions


def resolve_channels(meta):
    """Resolve the CDM input and SIDM0.1 target in metadata order."""
    channels = tuple(meta["channels"])
    return channels.index(CHANNELS[0]), channels.index(CHANNELS[1])


def checked_log10(image):
    values = np.asarray(image, dtype=np.float64)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Maps must contain only finite, strictly positive pixels")
    return np.log10(values)


@dataclass(frozen=True)
class LogStandardization:
    mean: float
    std: float
    pixel_count: int

    def forward(self, image, dtype=OUTPUT_DTYPE):
        return ((checked_log10(image) - self.mean) / self.std).astype(dtype, copy=False)

    def inverse(self, standardized):
        values = np.asarray(standardized, dtype=np.float64)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            restored = np.power(10.0, self.mean + self.std * values)
        if not np.isfinite(restored).all() or (restored <= 0).any():
            raise ValueError("Inverse result is outside the finite, positive float64 range")
        return restored


def require_training_rows(training_rows):
    if not training_rows or any(
        row["partition"] != "train" or row["outer_partition"] != "development"
        for row in training_rows
    ):
        raise ValueError("This operation requires training rows only")


def fit_training_cdm(maps, input_channel, training_rows):
    """Merge per-map moments using float64 and population variance."""
    require_training_rows(training_rows)
    count = 0
    mean = m2 = 0.0
    for row in training_rows:
        log_map = checked_log10(maps[row["row_index"], input_channel])
        size = log_map.size
        map_mean = float(log_map.mean())
        combined = count + size
        delta = map_mean - mean
        m2 += float(np.sum((log_map - map_mean) ** 2)) + delta**2 * count * size / combined
        mean += delta * size / combined
        count = combined
    std = float(np.sqrt(m2 / count))
    if not np.isfinite(std) or std <= 0:
        raise ValueError("Training CDM log pixels must have a finite, positive standard deviation")
    return LogStandardization(mean, std, count)


def iter_pairs(maps, channels, partitions, partition, transform, representation="direct", dtype=OUTPUT_DTYPE):
    """Yield (row metadata, standardized CDM, direct or residual target) for development."""
    if partition not in ("train", "validation"):
        raise ValueError("Preprocessed pairs are available for train and validation only")
    if representation not in ("direct", "residual"):
        raise ValueError("Representation must be direct or residual")
    rows = partitions[partition]
    if any(row["partition"] != partition or row["outer_partition"] != "development" for row in rows):
        raise ValueError(f"Rows do not belong to the requested {partition} partition")
    cdm, sidm = channels
    for row in rows:
        index = row["row_index"]
        x = transform.forward(maps[index, cdm], dtype)
        y = transform.forward(maps[index, sidm], dtype)
        yield row, x, y if representation == "direct" else y - x


def restore_target(x, prediction, transform, representation="direct"):
    """Decode a standardized target or a residual in the same coordinate system."""
    if representation == "direct":
        return transform.inverse(prediction)
    if representation == "residual":
        return transform.inverse(np.asarray(x, dtype=np.float64) + prediction)
    raise ValueError("Representation must be direct or residual")


def verify_precision(maps, input_channel, training_rows, transform):
    """Compare float32 output with float64 on every training CDM pixel."""
    require_training_rows(training_rows)
    errors = {
        "float32_standardized_max_abs_error": 0.0,
        "float64_roundtrip_max_relative_error": 0.0,
        "float32_roundtrip_max_relative_error": 0.0,
    }
    for row in training_rows:
        image = maps[row["row_index"], input_channel]
        ref = transform.forward(image, np.float64)
        reduced = transform.forward(image)
        measurements = (
            np.max(np.abs(reduced - ref)),
            np.max(np.abs(transform.inverse(ref) / image - 1)),
            np.max(np.abs(transform.inverse(reduced) / image - 1)),
        )
        for key, value in zip(errors, measurements):
            errors[key] = max(errors[key], float(value))
    return {"scope": "training CDM only", "pixels": transform.pixel_count, **errors}


def verify_training_targets(maps, channels, training_rows, transform):
    """Check target precision and direct/residual round trips on training pairs."""
    require_training_rows(training_rows)
    cdm, sidm = channels
    errors = {name: 0.0 for name in (
        "float32_standardized_max_abs_error", "float64_direct_max_relative_error",
        "float64_residual_max_relative_error", "float32_direct_max_relative_error",
        "float32_residual_max_relative_error",
    )}
    pixels = 0
    for row in training_rows:
        index = row["row_index"]
        target = maps[index, sidm]
        x64 = transform.forward(maps[index, cdm], np.float64)
        y64 = transform.forward(target, np.float64)
        x32, y32 = x64.astype(np.float32), y64.astype(np.float32)
        errors["float32_standardized_max_abs_error"] = max(
            errors["float32_standardized_max_abs_error"], float(np.max(np.abs(y32 - y64)))
        )
        for dtype, x, y in (("float64", x64, y64), ("float32", x32, y32)):
            for representation, encoded in (("direct", y), ("residual", y - x)):
                restored = restore_target(x, encoded, transform, representation)
                key = f"{dtype}_{representation}_max_relative_error"
                errors[key] = max(errors[key], float(np.max(np.abs(restored / target - 1))))
        pixels += target.size
    return {"scope": "training SIDM targets paired with training CDM", "pixels": pixels, **errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/bahamas_matched.pkl"))
    parser.add_argument("--manifest", type=Path, default=Path("outputs/splits/z0_manifest.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/preprocessing"))
    parser.add_argument("--validation-fold", type=int, choices=FOLDS, default=1)
    args = parser.parse_args()
    try:
        meta, maps, dataset = load_audited_dataset(args.dataset)
        manifest, manifest_sha256 = load_frozen_manifest(args.manifest, dataset["sha256"])
        partitions = partition_rows(manifest["rows"], args.validation_fold)
        cdm, sidm = resolve_channels(meta)
        training = partitions["train"]
        transform = fit_training_cdm(maps, cdm, training)
        verification = verify_precision(maps, cdm, training, transform)
        verification["training_targets"] = verify_training_targets(maps, (cdm, sidm), training, transform)
        counts = {
            name: {"rows": len(rows), "groups": len({(row["redshift"], row["match_id"]) for row in rows})}
            for name, rows in partitions.items()
        }
        output = args.output_dir / f"z0_fold{args.validation_fold}.json"
        if output.resolve() in (args.dataset.resolve(), args.manifest.resolve()):
            raise ValueError("Preprocessing output must be distinct from the dataset and split manifest")
        record = {
            "schema_version": 1,
            "dataset": dataset,
            "split_id": manifest["split_id"],
            "manifest_sha256": manifest_sha256,
            "validation_fold": args.validation_fold,
            "partitions": counts,
            "input": {"name": CHANNELS[0], "channel_index": cdm},
            "target": {"name": CHANNELS[1], "channel_index": sidm},
            "training_cdm_log10": asdict(transform),
            "transforms": {
                "fit": "Global mean and population standard deviation of training CDM log10 pixels",
                "forward": "T(v) = (log10(v) - mean) / std for finite v > 0",
                "direct_target": "T(SIDM0.1)",
                "residual_target": "T(SIDM0.1) - T(CDM)",
                "inverse": "v = 10 ** (mean + std * z), adding T(CDM) to a residual first",
            },
            "dtype": {"source": str(maps.dtype), "fit_forward_and_inverse": "float64",
                      "representation": np.dtype(OUTPUT_DTYPE).name},
            "software": {"python": platform.python_version(), "numpy": np.__version__},
            "verification": verification,
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Phase 2B stopped: {exc}\n")
    print(f"Wrote Fold {args.validation_fold} preprocessing fitted on {len(training)} CDM maps to {output}")


if __name__ == "__main__":
    main()
