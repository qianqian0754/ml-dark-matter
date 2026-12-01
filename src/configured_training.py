"""Configured entry point for the shared trainer and compact run records."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import traceback

import matplotlib
import numpy as np
import torch

from src.evaluate import DEFINITIONS, PRIMARY, MapEvaluator, evaluate_validation, group_key, training_mass_boundaries
from src.experiment_spec import read_spec, run_settings
from src.preprocessing import (
    LogStandardization, checked_log10, fit_training_cdm, load_frozen_manifest, resolve_channels, verify_precision, verify_training_targets,
)
from src.split_data import load_audited_dataset
from src.train import (
    DATASET, MANIFEST, PREPROCESSING, central_weighted_l1, code_provenance, fit_model, load_checkpoint, make_model,
    predictor, representation_for, resolve_head_init, save_checkpoint, set_up_device, training_tensors, verify_agreement,
)
from src.training_data import select_training


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def atomic_json(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def data_context(settings):
    meta, maps, dataset = load_audited_dataset(DATASET)
    manifest, manifest_hash = load_frozen_manifest(MANIFEST, dataset["sha256"])
    fold = settings["validation_fold"]
    partitions = select_training(manifest["rows"], fold, settings["train_fraction"], settings["subset_seed"],
                                 settings["scope"])
    train, validation = partitions["train"], partitions["validation"]
    channels = resolve_channels(meta)
    for row in train + validation:
        i = row["row_index"]
        if not all(meta["mask"][i, c] for c in channels):
            raise ValueError(f"Masked pair at source row {i}")
    transform = fit_training_cdm(maps, channels[0], train)
    provenance = {
        "dataset": dataset, "split_id": manifest["split_id"], "manifest_sha256": manifest_hash,
        "training_row_indices": [r["row_index"] for r in train],
        "validation_row_indices": [r["row_index"] for r in validation],
        "training_halos": len({group_key(r) for r in train}),
        "validation_halos": len({group_key(r) for r in validation}),
        "preprocessing": asdict(transform),
        "training_mass_quartile_boundaries": training_mass_boundaries(train),
        "channels": [meta["channels"][i] for i in channels],
        "dtype": {"maps": str(maps.dtype), "representation": "float32", "inverse_and_metrics": "float64"},
    }
    provenance["training_selection_sha256"] = hashlib.sha256(
        json.dumps(provenance["training_row_indices"]).encode()).hexdigest()
    provenance["preprocessing_sha256"] = hashlib.sha256(json.dumps(
        [dataset["sha256"], manifest["split_id"], fold, provenance["training_selection_sha256"],
         asdict(transform)], sort_keys=True).encode()).hexdigest()
    if fold == 1 and settings["train_fraction"] == 1:
        frozen = json.loads(PREPROCESSING.read_text())
        expected = frozen["training_cdm_log10"]
        if (frozen["split_id"] != manifest["split_id"] or frozen["manifest_sha256"] != manifest_hash
                or frozen["dataset"] != dataset or frozen["validation_fold"] != fold
                or transform.pixel_count != expected["pixel_count"]
                or not np.allclose([transform.mean, transform.std], [expected["mean"], expected["std"]],
                                   atol=1e-12, rtol=0)):
            raise ValueError("Full Fold 1 preprocessing differs from the archived protocol")
        # Use the byte-for-byte recorded statistics for the matched control.
        transform = LogStandardization(**expected)
        provenance.update(preprocessing=expected, preprocessing_sha256=digest(PREPROCESSING))
    return maps, channels, partitions, transform, provenance


def training_log_mae(maps, channels, rows, predict, batch_size):
    """Same fixed-weight log MAE as validation, with three projections per halo."""
    if any(r["partition"] != "train" or r["outer_partition"] != "development" for r in rows):
        raise ValueError("Expected only training development rows")
    total = 0.0
    for start in range(0, len(rows), batch_size):
        indices = [row["row_index"] for row in rows[start:start + batch_size]]
        predictions = predict([maps[i, channels[0]] for i in indices])
        for i, prediction in zip(indices, predictions, strict=True):
            total += np.abs(checked_log10(prediction) - checked_log10(maps[i, channels[1]])).mean()
    return float(total / len(rows))


def run_training(path, config, smoke, legacy_checkpoint, report_only, save_radial):
    device, _ = set_up_device(config["device"])
    maps, channels, partitions, transform, protocol = data_context(config)
    train, validation = partitions["train"], partitions["validation"]
    evaluator = MapEvaluator(maps.shape[2:])
    central_weight = config["central_loss_weight"]
    config |= protocol | {
        "device": str(device), "optimizer": "Adam", "loss_weights": {"l1": 1.0},
        "loss": f"Standardized {config['representation']} L1", "metrics": DEFINITIONS,
        "aggregation": "Mean of projections per halo, then mean of halos",
        "radial_geometry": {"center_yx": evaluator.center, "bin_edges_pixels": evaluator.edges.tolist(),
                            "provisional": True},
        "software_versions": {"python": platform.python_version(), "torch": str(torch.__version__),
                              "numpy": np.__version__, "matplotlib": matplotlib.__version__,
                              "platform": platform.platform(), "cuda_runtime": torch.version.cuda},
        "code_provenance": code_provenance(),
    }
    if central_weight:
        config["loss"] += " with normalized central weighting"
        config["loss_weights"]["central_l1"] = central_weight
    model = make_model(device, config["architecture"], config["seed"], config["head_init"])
    model.eval()
    config["model"] = {"channels": list(model.channels), "parameters": sum(p.numel() for p in model.parameters()),
                       "output_initialization": config["head_init"]}
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        config["gpu"] = {"name": properties.name, "total_memory_bytes": properties.total_memory,
                         "compute_capability": [properties.major, properties.minor]}
    predict = predictor(model, transform, device, config["representation"])
    batch_size = config["batch_size"]

    def score(include_radial_mae=False):
        return evaluate_validation(maps, channels, validation, predict, evaluator,
                                   protocol["training_mass_quartile_boundaries"],
                                   validation_fold=config["validation_fold"], batch_size=batch_size,
                                   include_radial_mae=include_radial_mae)

    checkpoint_path = path / "best.pt"
    record_path = path / "run.json"
    if report_only:
        record = json.loads(record_path.read_text())
        recorded = record["configuration"]
        for key in ("dataset", "split_id", "validation_fold", "device", "preprocessing_sha256", "architecture",
                    "head_init", "seed", "batch_size", "spec_sha256"):
            if config[key] != recorded[key]:
                raise ValueError(f"Saved run differs in {key}")
        if digest(checkpoint_path) != record["checkpoint"]["sha256"]:
            raise ValueError("Saved checkpoint hash mismatch")
        saved = load_checkpoint(checkpoint_path, model)
        verify_checkpoint(saved, config, record["checkpoint"]["epoch"])
        result = score(save_radial)
        if not np.isclose(result["summary"][PRIMARY], record["summary"][PRIMARY], atol=1e-8, rtol=0):
            raise ValueError("Saved checkpoint does not reproduce the run")
        record.update(summary=result["summary"], halos=result["groups"])
        if save_radial:
            record["radial"] = result["radial"]
        atomic_json(record_path, record)
        return

    inputs, targets = training_tensors(maps, channels, partitions, transform, config["representation"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    config.update(adam_betas=optimizer.defaults["betas"], adam_epsilon=optimizer.defaults["eps"],
                  weight_decay=optimizer.defaults["weight_decay"])
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["max_epochs"])
                 if config["scheduler"] == "cosine" and not smoke else None)
    augmentation_rng = None
    if config["augmentation"] == "d4":
        config["augmentation_seed"] = config["seed"] ^ 0x9E3779B9
        augmentation_rng = torch.Generator().manual_seed(config["augmentation_seed"])
    verification = {}
    record = {"schema_version": 1, "status": "running", "configuration": config}
    atomic_json(record_path, record)
    if smoke:
        selected = train[:8]
        x, y = ([maps[r["row_index"], c] for r in selected] for c in channels)
        verification["scale_agreement"] = verify_agreement(
            model, inputs[:len(selected)], targets[:len(selected)], x, y, transform, device, config["representation"])
        verification["cdm_precision"] = verify_precision(maps, channels[0], selected, transform)
        verification["target_precision"] = verify_training_targets(maps, channels, selected, transform)
        if legacy_checkpoint is not None:
            config_legacy = config | {"architecture": "direct-unet", "head_init": "default", "seed": 433}
            legacy = make_model(device, "direct-unet", 433, "default")
            saved = load_checkpoint(legacy_checkpoint, legacy)
            verify_checkpoint(saved, config_legacy, saved["epoch"])
            legacy.eval()
            checked_log10(predictor(legacy, transform, device, "direct")(x[:1])[0])
            verification["legacy_checkpoint_sha256"] = digest(legacy_checkpoint)

    history_path = path / "history.json"
    history, best, best_score, seconds = fit_model(
        model, optimizer, inputs, targets, device, config["seed"], lambda: score()["summary"][PRIMARY],
        lambda epoch, val: save_checkpoint(checkpoint_path, model, epoch, val, protocol["split_id"],
                                           seed=config["seed"], architecture=config["architecture"],
                                           head_init=config["head_init"]),
        lambda history: atomic_json(history_path, history),
        batch_size=batch_size, max_epochs=min(2, config["max_epochs"]) if smoke else config["max_epochs"],
        patience=config["patience"], augmentation_rng=augmentation_rng, scheduler=scheduler,
        training_score=lambda: training_log_mae(maps, channels, train, predict, batch_size),
        train_score_every=config["train_score_every"], check_gradients=smoke, record_updates=True,
        criterion=central_weighted_l1(evaluator, central_weight, device),
    )
    saved = load_checkpoint(checkpoint_path, model)
    verify_checkpoint(saved, config, best)
    result = score(save_radial)
    if not np.isclose(result["summary"][PRIMARY], best_score, atol=1e-8, rtol=0):
        raise ValueError("Best checkpoint replay disagrees with validation")
    checkpoint = {"file": checkpoint_path.name, "sha256": digest(checkpoint_path),
                  "epoch": best, "epochs_completed": history[-1]["epoch"],
                  "training_wall_seconds": seconds, "optimizer_updates": history[-1]["optimizer_updates"],
                  "best_epoch_updates": history[best]["optimizer_updates"],
                  "early_stopped": history[-1]["epoch"] - best >= config["patience"]}
    if device.type == "cuda":
        checkpoint["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        checkpoint["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
    if smoke:
        verification.update(finite_gradients=True, checkpoint_reloaded=True, central_loss_weight=central_weight)
    record.update(status="smoke-passed" if smoke else "complete", checkpoint=checkpoint,
                  summary=result["summary"], halos=result["groups"])
    if save_radial:
        record["radial"] = result["radial"]
    if smoke:
        record["verification"] = verification
    atomic_json(record_path, record)
    print(json.dumps({"status": record["status"], "device": config["device"], "software": config["software_versions"],
                      "dataset_sha256": config["dataset"]["sha256"], "split_id": config["split_id"],
                      "gpu": config.get("gpu"), "checkpoint": checkpoint, "log10_mae": best_score,
                      "verification": verification if smoke else None}), flush=True)


def verify_checkpoint(saved, config, epoch):
    expected = {"split_id": config["split_id"], "seed": config["seed"], "epoch": epoch,
                "architecture": config["architecture"], "head_init": config["head_init"]}
    if any(saved.get(key, value if key == "head_init" else None) != value for key, value in expected.items()):
        raise ValueError("Checkpoint identity differs from run settings")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--batch-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke-only", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    parser.add_argument("--legacy-checkpoint", type=Path)
    parser.add_argument("--execution-log", action="store_true", help="Write training output to the run directory")
    args = parser.parse_args()
    spec = read_spec(args.config)
    settings = run_settings(spec, args.run_id)
    architecture = settings["architecture"]
    if args.legacy_checkpoint and (not args.smoke_only or settings["validation_fold"] != 1
                                   or settings["train_fraction"] != 1):
        parser.error("Legacy checkpoint verification requires a full Fold 1 smoke run")
    checksums = Path("SNAPSHOT.sha256")
    config = settings | {
        "experiment_id": spec["experiment_id"], "run_id": settings["id"], "spec_sha256": digest(args.config),
        "snapshot_sha256": digest(checksums) if checksums.exists() else None,
        "snapshot_source_revision": Path("SOURCE_REVISION").read_text().strip() if checksums.exists() else None,
        "head_init": resolve_head_init(architecture, settings["head_init"]),
        "representation": representation_for(architecture),
    }
    path = args.batch_dir / "runs" / settings["id"]
    save_radial = "radial_structure" in spec.get("figures", [])
    if args.report_only:
        return run_training(path, config, False, None, True, save_radial)
    if not args.smoke_only:
        metadata = json.loads((args.batch_dir / "metadata.json").read_text())
        for key in ("spec_sha256", "snapshot_sha256"):
            if metadata[key] != config[key]:
                raise ValueError(f"Prepared batch differs in {key}")
    path.mkdir(parents=True, exist_ok=False)
    atomic_json(path / "run.json", {"schema_version": 1, "status": "running", "configuration": config})
    try:
        if args.execution_log:
            with (path / "execution.log").open("x", buffering=1) as handle:
                with redirect_stdout(handle), redirect_stderr(handle):
                    run_training(path, config, args.smoke_only, args.legacy_checkpoint, False, save_radial)
        else:
            run_training(path, config, args.smoke_only, args.legacy_checkpoint, False, save_radial)
    except (Exception, KeyboardInterrupt):
        record_path = path / "run.json"
        failure = json.loads(record_path.read_text())
        failure.update(status="failed", error=traceback.format_exc())
        atomic_json(record_path, failure)
        raise
