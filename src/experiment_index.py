"""Rebuild local research tables from on-disk training metadata."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import fmean, stdev

UNAVAILABLE = "unavailable"
METRICS = (
    "log10_mae", "log10_rmse", "raw_mae", "raw_rmse", "central_log10_mae",
    "central_signed_annular_error", "radial_profile_mae", "signed_bias",
)
LABELS = {"residual-cnn": "Residual CNN", "direct-unet": "Direct U-Net", "residual-unet": "Residual U-Net"}
ARMS = {
    ("direct-unet", "default"): "E01-A", ("direct-unet", "zero"): "E01-B",
    ("residual-unet", "default"): "E01-C", ("residual-unet", "zero"): "E01-D",
}
CONFIG_FIELDS = (
    "architecture", "formulation", "head_initialization", "parameter_count", "channel_widths", "depth",
    "dataset_fingerprint", "split_id", "validation_fold", "preprocessing_fingerprint", "optimizer",
    "learning_rate", "adam_betas", "adam_epsilon", "weight_decay", "scheduler", "loss", "loss_weights",
    "batch_size", "max_epochs", "patience", "augmentation", "device",
)
RUN_FIELDS = (
    "experiment_id", "run_id", "configuration_id", "e01_arm", *CONFIG_FIELDS, "seed",
    "best_epoch", "actual_epochs", *METRICS, "training_seconds", "software_versions", "code_provenance",
    "run_directory", "checkpoint_reference", "checkpoint_sha256", "checkpoint_available", "status",
    "dataset_scope", "training_fraction", "training_halos", "optimizer_updates", "central_loss_weight",
)


def read_optional(path):
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def scalar(value):
    if value is None:
        return UNAVAILABLE
    if isinstance(value, (dict, list, tuple, bool)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return value


def first(*values):
    return next((value for value in values if value is not None), None)


def index_run(path, root):
    config = read_optional(path / "configuration.json")
    launch = read_optional(path / "run.json")
    if launch.get("schema_version") == 1 and "configuration" in launch:
        return index_compact_run(path, root, launch)
    checkpoint = read_optional(path / "checkpoint.json")
    comparison = read_optional(path / "comparison.json")
    history_path = path / "history.json"
    history = read_optional(history_path)
    model = config.get("model", {})
    by_label = {v: k for k, v in LABELS.items()}
    # Legacy Phase 4A identifies the model in its comparison table.
    learned = [k for k in comparison if k in by_label]
    architecture = first(config.get("architecture"), launch.get("architecture"),
                         by_label[learned[0]] if len(learned) == 1 else None)
    loss = config.get("loss")
    formulation = first(config.get("representation"), launch.get("representation"),
                        {"Standardized residual L1": "residual", "Standardized direct L1": "direct"}.get(loss))
    recorded_head = first(config.get("head_init"), launch.get("head_init"), model.get("output_initialization"))
    head = "default" if recorded_head == "PyTorch Conv2d default" else recorded_head
    phase = first(config.get("phase"), launch.get("phase"))
    archive_name = path.relative_to(root).parts[0]
    if phase is None:
        phase = next((tag for tag in ("4A", "4B") if archive_name.startswith(f"phase{tag.lower()}-")), None)
    experiment = first(config.get("experiment_id"), launch.get("experiment_id"), f"Phase {phase}" if phase else None)
    metric_label = first(config.get("model_label"), LABELS.get(architecture))
    stage = launch.get("mode")
    if stage == "smoke" or (not config and path.name.startswith("smoke-")):
        status = "smoke-passed" if (path / "verification.json").is_file() else "smoke-incomplete"
    elif config and checkpoint and metric_label in comparison:
        status = "complete"
    elif checkpoint:
        status = "checkpointed-report-incomplete"
    else:
        status = "training-incomplete"

    depth = {}
    if "encoder_sizes" in model:
        depth["downsampling_stages"] = len(model["encoder_sizes"])
    elif architecture == "residual-cnn" and isinstance(model.get("channels"), list):
        depth["convolution_layers"] = len(model["channels"]) - 1
    scores = comparison.get(metric_label, {})
    checkpoint_file = (path / checkpoint["file"]) if checkpoint.get("file") else None
    row = {
        "experiment_id": experiment, "run_id": path.relative_to(root).as_posix(),
        "e01_arm": first(config.get("experiment_id"), launch.get("experiment_id"),
                         ARMS.get((architecture, head)) if phase == "4B" else None),
        "architecture": architecture, "formulation": formulation, "head_initialization": head,
        "parameter_count": model.get("parameters"), "channel_widths": model.get("channels"), "depth": depth or None,
        "dataset_fingerprint": config.get("dataset", {}).get("sha256"), "split_id": config.get("split_id"),
        "validation_fold": config.get("validation_fold"), "preprocessing_fingerprint": config.get("preprocessing_sha256"),
        "seed": first(config.get("seed"), launch.get("seed")),
        **{key: config.get(key) for key in (
            "optimizer", "learning_rate", "adam_betas", "adam_epsilon", "weight_decay", "scheduler",
            "loss", "loss_weights", "batch_size", "max_epochs", "patience", "augmentation",
        )},
        "best_epoch": checkpoint.get("epoch"),
        "actual_epochs": first(checkpoint.get("epochs_completed"), history[-1]["epoch"] if history else None),
        **{key: scores.get(key) for key in METRICS},
        "training_seconds": checkpoint.get("training_wall_seconds"), "device": first(config.get("device"), launch.get("device")),
        "software_versions": config.get("software"), "code_provenance": config.get("code_provenance"),
        "run_directory": str(path), "checkpoint_reference": str(checkpoint_file) if checkpoint_file else None,
        "checkpoint_sha256": checkpoint.get("sha256"),
        "checkpoint_available": checkpoint_file.is_file() if checkpoint_file else None, "status": status,
    }
    if status != "complete" and scores == {} and checkpoint.get("validation_log10_mae") is not None:
        row["log10_mae"] = checkpoint["validation_log10_mae"]
    if config:
        signature = {key: row[key] for key in CONFIG_FIELDS}
        row["configuration_id"] = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]
    return {key: scalar(row.get(key)) for key in RUN_FIELDS}


def index_compact_run(path, root, record):
    config = record["configuration"]
    summary = record.get("summary", {})
    checkpoint = record.get("checkpoint", {})
    checkpoint_file = path / checkpoint["file"] if checkpoint.get("file") else None
    model = config.get("model", {})
    row = {
        **{key: config.get(key) for key in CONFIG_FIELDS},
        **{key: summary.get(key) for key in METRICS},
        "run_id": path.relative_to(root).as_posix(),
        "experiment_id": config["experiment_id"], "seed": config["seed"],
        "head_initialization": config["head_init"], "formulation": config["representation"],
        "dataset_fingerprint": config.get("dataset", {}).get("sha256"),
        "preprocessing_fingerprint": config.get("preprocessing_sha256"),
        "parameter_count": model.get("parameters"), "channel_widths": model.get("channels"),
        "best_epoch": checkpoint.get("epoch"), "actual_epochs": checkpoint.get("epochs_completed"),
        "training_seconds": checkpoint.get("training_wall_seconds"), "status": record["status"],
        "run_directory": str(path), "checkpoint_reference": str(checkpoint_file) if checkpoint_file else None,
        "checkpoint_sha256": checkpoint.get("sha256"), "checkpoint_available": checkpoint_file.is_file()
        if checkpoint_file else None,
        "software_versions": config.get("software_versions"), "code_provenance": config.get("code_provenance"),
        "dataset_scope": config["scope"], "training_fraction": config["train_fraction"],
        "central_loss_weight": config.get("central_loss_weight", 0.0),
        "training_halos": config.get("training_halos"), "optimizer_updates": checkpoint.get("optimizer_updates"),
    }
    signature = {key: row[key] for key in CONFIG_FIELDS}
    signature.update(training_selection=config.get("training_selection_sha256"),
                     scope=config["scope"], training_fraction=config["train_fraction"],
                     software=config.get("software_versions"), snapshot=config.get("snapshot_sha256"),
                     spec=config.get("spec_sha256"), train_score_every=config.get("train_score_every"),
                     manifest=config.get("manifest_sha256"), gpu=config.get("gpu"))
    row["configuration_id"] = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]
    return {key: scalar(row.get(key)) for key in RUN_FIELDS}


def scan_runs(root):
    markers = ("configuration.json", "run.json", "verification.json", "checkpoint.json", "history.json")
    paths = {path.parent for name in markers for path in root.rglob(name)}
    return [index_run(path, root) for path in sorted(paths)]


def summarize_configurations(rows):
    configurations = defaultdict(list)
    for row in rows:
        if row["status"] == "complete" and row["seed"] != UNAVAILABLE:
            configurations[row["configuration_id"]].append(row)
    result = []
    for key, members in sorted(configurations.items()):
        row = {
            "configuration_id": key,
            "architecture": members[0]["architecture"], "formulation": members[0]["formulation"],
            "head_initialization": members[0]["head_initialization"], "e01_arm": members[0]["e01_arm"],
            "runs": len(members), "seeds": json.dumps(sorted({m["seed"] for m in members})),
            **{field: members[0][field] for field in ("validation_fold", "device", "dataset_fingerprint",
                                                     "split_id", "dataset_scope", "training_fraction", "training_halos")},
        }
        for metric in METRICS:
            by_seed = defaultdict(list)
            for member in members:
                if member[metric] != UNAVAILABLE:
                    by_seed[member["seed"]].append(member[metric])
            seed_means = [fmean(v) for v in by_seed.values()]
            row[f"{metric}_mean"] = fmean(seed_means) if seed_means else UNAVAILABLE
            row[f"{metric}_sample_sd"] = stdev(seed_means) if len(seed_means) > 1 else UNAVAILABLE
        result.append(row)
    return result


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-root", type=Path, default=Path("outputs/training"))
    parser.add_argument("--experiment-root", type=Path, default=Path("outputs/experiments"))
    parser.add_argument("--research-dir", type=Path, default=Path("research"))
    args = parser.parse_args()
    rows = scan_runs(args.training_root) + [dict(row, run_id=f"experiments/{row['run_id']}")
                                            for row in scan_runs(args.experiment_root)]
    if not rows:
        parser.error(f"No run metadata found under {args.training_root}")
    summaries = summarize_configurations(rows)
    args.research_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.research_dir / "EXPERIMENT_INDEX.csv", RUN_FIELDS, rows)
    fields = ("configuration_id", "architecture", "formulation", "head_initialization", "e01_arm", "runs", "seeds",
              "validation_fold", "device", "dataset_fingerprint", "split_id", "dataset_scope", "training_fraction",
              "training_halos", *(f"{metric}_{suffix}" for metric in METRICS for suffix in ("mean", "sample_sd")))
    write_csv(args.research_dir / "CONFIGURATION_SUMMARY.csv", fields, summaries)
    print(f"Indexed {len(rows)} run attempts and {len(summaries)} completed configurations")


if __name__ == "__main__":
    main()
