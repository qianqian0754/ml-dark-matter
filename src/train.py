"""Run the initial Fold 1 residual CNN experiment on the frozen z=0 split."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import shlex
import subprocess
import sys
from time import perf_counter

import matplotlib
import numpy as np
import torch
from torch import nn

from src.baselines import EXPECTED_COUNTS, SIGMAS, TIE_TOLERANCE, affine_predictor, gaussian_predictor, identity, write_json
from src.evaluate import DEFINITIONS, PRIMARY, MapEvaluator, evaluate_validation, group_key, training_mass_boundaries
from src.models import CompactUNet, ResidualCNN
from src.preprocessing import (
    LogStandardization, iter_pairs, load_frozen_manifest, partition_rows, resolve_channels, restore_target,
)
from src.split_data import load_audited_dataset
from src.training_report import write_report

SEED = 433
BATCH_SIZE = 16
LEARNING_RATE = 0.001
MAX_EPOCHS = 100
PATIENCE = 15
EXTENDED_SIGMAS = (4, 5, 6, 8)
BASELINES = Path("outputs/baselines")
PREPROCESSING = Path("outputs/preprocessing/z0_fold1.json")
MANIFEST = Path("outputs/splits/z0_manifest.json")
DATASET = Path("data/bahamas_matched.pkl")
PHASE4A = Path("outputs/training/phase4a-fold1-20261126T120012382701Z")
MODEL_LABELS = {"residual-cnn": "Residual CNN", "direct-unet": "Direct U-Net", "residual-unet": "Residual U-Net"}


def set_up_device(requested):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    available = {"cpu": True, "cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available()}
    selected = next(key for key in ("cuda", "mps", "cpu") if available[key]) if requested == "auto" else requested
    if not available[selected]:
        raise ValueError(f"Requested {selected} device is unavailable")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True, warn_only=True)
    return torch.device(selected), available


def resolve_head_init(architecture, head_init=None):
    if architecture not in MODEL_LABELS or head_init not in (None, "default", "zero"):
        raise ValueError("Unknown architecture or head initialization")
    if architecture == "residual-cnn" and head_init == "default":
        raise ValueError("The archived residual CNN protocol requires a zero head")
    return head_init or ("default" if architecture == "direct-unet" else "zero")


def make_model(device, architecture="residual-cnn", seed=SEED, head_init=None):
    head_init = resolve_head_init(architecture, head_init)
    torch.manual_seed(seed)
    model = ResidualCNN() if architecture == "residual-cnn" else CompactUNet(zero_head=head_init == "zero")
    return model.to(device=device, dtype=torch.float32)


def code_provenance():
    result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return {
        "git_head": result.stdout.strip() if result.returncode == 0 else None,
        "source_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(Path("src").glob("*.py"))
            if path.name in {"train.py", "models.py", "evaluate.py", "preprocessing.py", "split_data.py",
                             "training_report.py", "baselines.py", "audit_data.py"}
        },
    }


def representation_for(architecture):
    return "direct" if architecture == "direct-unet" else "residual"


def training_tensors(maps, channels, partitions, transform, representation="residual"):
    """Materialize only float32 training CDM and the requested training target."""
    rows = partitions["train"]
    inputs = np.empty((len(rows), 1, *maps.shape[2:]), dtype=np.float32)
    residuals = np.empty_like(inputs)
    observed = []
    for offset, (row, x, residual) in enumerate(
        iter_pairs(maps, channels, partitions, "train", transform, representation=representation)
    ):
        observed.append(row["row_index"])
        inputs[offset, 0] = x
        residuals[offset, 0] = residual
    if observed != [row["row_index"] for row in rows]:
        raise ValueError("Training tensor order or coverage differs from the manifest")
    return torch.from_numpy(inputs), torch.from_numpy(residuals)


def central_weighted_l1(evaluator, weight, device):
    """Use the evaluator's innermost annulus on standardized predictions."""
    if weight == 0:
        return nn.functional.l1_loss
    central = np.flatnonzero(evaluator.radial_pixels.ravel())[evaluator.central]
    indices = torch.as_tensor(central, device=device)
    denominator = 1 + weight

    def loss(prediction, target):
        error = (prediction - target).abs()
        center = error.flatten(-2).index_select(-1, indices)
        return error.mean() / denominator + (weight / denominator) * center.mean()

    return loss


def update_batch(model, optimizer, x, residual, *, criterion=nn.functional.l1_loss):
    optimizer.zero_grad(set_to_none=True)
    loss = criterion(model(x), residual)
    loss.backward()
    optimizer.step()
    return loss.detach()


def predictor(model, transform, device, representation="residual"):
    def predict(images):
        if not images:
            return []
        with torch.inference_mode():
            x = np.stack([transform.forward(image) for image in images])
            residual = model(torch.from_numpy(x[:, None]).to(device)).cpu().numpy()[:, 0]
        return restore_target(x, residual, transform, representation)
    return predict


def verify_agreement(model, x, residual, raw_inputs, raw_targets, transform, device, representation="residual"):
    evaluator = MapEvaluator(raw_targets[0].shape)
    with torch.inference_mode():
        standardized_l1 = nn.functional.l1_loss(model(x.to(device)), residual.to(device)).item()
    predictions = predictor(model, transform, device, representation)(raw_inputs)
    log_mae = np.mean([evaluator.score(p, y)[0][PRIMARY] for p, y in zip(predictions, raw_targets, strict=True)])
    scaled = standardized_l1 * transform.std
    if not np.isclose(scaled, log_mae, atol=2e-7, rtol=1e-6):
        raise ValueError(f"Standardized L1 × std ({scaled}) disagrees with shared log MAE ({log_mae})")
    return {"standardized_l1_times_std": scaled, "shared_log10_mae": float(log_mae),
            "absolute_difference": float(abs(scaled - log_mae))}


def save_checkpoint(path, model, epoch, score, split_id, *, seed=SEED, architecture="residual-cnn", head_init=None):
    torch.save({"model_state": {name: value.detach().cpu() for name, value in model.state_dict().items()},
                "epoch": epoch, "validation_log10_mae": score, "split_id": split_id, "seed": seed, "architecture": architecture,
                "head_init": resolve_head_init(architecture, head_init)}, path)


def load_checkpoint(path, model):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    return checkpoint


def overfit_eight(inputs, residuals, device, architecture="residual-cnn", seed=SEED, head_init=None):
    generator = torch.Generator().manual_seed(seed)
    positions = torch.randperm(len(inputs), generator=generator)[:8]
    x, y = inputs[positions].to(device), residuals[positions].to(device)
    model = make_model(device, architecture, seed, head_init)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    history = []
    for step in range(101):
        with torch.no_grad():
            loss = nn.functional.l1_loss(model(x), y).item()
        if not np.isfinite(loss):
            raise ValueError("Nonfinite eight-example loss")
        history.append({"update": step, "standardized_l1": loss})
        if step < 100:
            update_batch(model, optimizer, x, y)
    reduction = 1 - history[-1]["standardized_l1"] / history[0]["standardized_l1"]
    if reduction <= 0:
        raise ValueError("Eight-example check did not reduce training loss")
    return positions.tolist(), history, reduction


def train_epoch(model, optimizer, inputs, residuals, indices, device, *, batch_size=BATCH_SIZE,
                augmentation_rng=None, check_gradients=False, criterion=nn.functional.l1_loss):
    model.train()
    losses = []
    for batch in indices.split(batch_size):
        x, y = inputs[batch], residuals[batch]
        if augmentation_rng is not None:
            from src.training_data import augment_pair
            codes = torch.randint(8, (len(batch),), generator=augmentation_rng).tolist()
            x, y = augment_pair(x, y, codes)
        loss = update_batch(model, optimizer, x.to(device), y.to(device), criterion=criterion)
        if check_gradients and any(p.grad is None or not torch.isfinite(p.grad).all().item()
                                   for p in model.parameters()):
            raise ValueError("Missing or nonfinite training gradients")
        losses.append(loss * len(batch))
    mean = torch.stack(losses).sum().item() / len(inputs)
    if not np.isfinite(mean):
        raise ValueError("Nonfinite training loss")
    return mean


def fit_model(model, optimizer, inputs, targets, device, seed, score, save_best, record, *,
              batch_size=BATCH_SIZE, max_epochs=MAX_EPOCHS, patience=PATIENCE, augmentation_rng=None,
              scheduler=None, training_score=None, train_score_every=0, check_gradients=False,
              record_updates=False, criterion=nn.functional.l1_loss):
    """Shared seeded optimization and validation-based checkpoint selection."""
    generator = torch.Generator().manual_seed(seed)
    model.eval()
    objective_key = ("training_standardized_l1" if criterion is nn.functional.l1_loss
                     else "training_central_weighted_objective")
    history = [{"epoch": 0, objective_key: None, "validation_log10_mae": score(),
                "wall_seconds": 0.0}]
    best_epoch, best_score, updates = 0, float("inf"), 0
    started = perf_counter()
    for epoch in range(1, max_epochs + 1):
        epoch_started = perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        loss = train_epoch(model, optimizer, inputs, targets, torch.randperm(len(inputs), generator=generator),
                           device, batch_size=batch_size, augmentation_rng=augmentation_rng,
                           check_gradients=check_gradients, criterion=criterion)
        updates += (len(inputs) + batch_size - 1) // batch_size
        model.eval()
        val = score()
        if val < best_score:
            best_epoch, best_score = epoch, val
            save_best(epoch, val)
        stop = epoch - best_epoch >= patience
        row = {"epoch": epoch, objective_key: loss, "validation_log10_mae": val}
        if record_updates:
            row.update(optimizer_updates=updates, learning_rate=lr)
        if train_score_every and (epoch % train_score_every == 0 or stop or epoch == max_epochs):
            row["epoch_end_training_log10_mae"] = training_score()
        if scheduler is not None:
            scheduler.step()
        row["wall_seconds"] = perf_counter() - epoch_started
        history.append(row)
        record(history)
        print(f"Epoch {epoch:3}: {objective_key}={loss:.8f} val Log MAE={val:.8f} best={best_score:.8f} @ {best_epoch}",
              flush=True)
        if stop:
            break
    return history, best_epoch, best_score, perf_counter() - started


def extend_references(score, baseline_dir, validation_rows, split_id, manifest_hash):
    original = json.loads((baseline_dir / "configuration.json").read_text())
    if (original["split_id"] != split_id or original["manifest_sha256"] != manifest_hash
            or original["validation_row_indices"] != [r["row_index"] for r in validation_rows]):
        raise ValueError("Classical baseline artifacts do not match the frozen validation set")
    candidates = json.loads((baseline_dir / "gaussian_candidates.json").read_text())
    if {(row["domain"], row["sigma_pixels"]) for row in candidates} != {
        (domain, sigma) for domain in ("raw", "log10") for sigma in SIGMAS
    }:
        raise ValueError("Unexpected original Gaussian search grid")
    extensions = {}
    for sigma in EXTENDED_SIGMAS:
        result = score(gaussian_predictor(sigma, "log10"))
        extensions[sigma] = result
        candidates.append({"domain": "log10", "sigma_pixels": sigma, **result["summary"], "phase": "4A"})
    minimum = min(row[PRIMARY] for row in candidates)
    selected = min((r for r in candidates if r[PRIMARY] <= minimum + TIE_TOLERANCE),
                   key=lambda r: (r["sigma_pixels"], r["domain"] != "raw"))
    sigma, domain = selected["sigma_pixels"], selected["domain"]
    optimized = extensions[sigma] if domain == "log10" and sigma in extensions else score(gaussian_predictor(sigma, domain))
    affine = json.loads((baseline_dir / "affine_coefficients.json").read_text())
    print(f"Gaussian reference: {domain} sigma={sigma:g}, Log MAE={optimized['summary'][PRIMARY]:.8f}", flush=True)
    return {
        "Identity": score(identity),
        "Accuracy Gaussian": optimized,
        "Structure Gaussian": score(gaussian_predictor(1, "raw")),
        "Affine": score(affine_predictor(affine["a"], affine["b"])),
    }, candidates, {"sigma_pixels": sigma, "domain": domain}


def load_phase4a_references(validation, split_id, manifest_hash):
    config = json.loads((PHASE4A / "configuration.json").read_text())
    indices = [row["row_index"] for row in validation]
    if (config["split_id"], config["manifest_sha256"], config["validation_row_indices"]) != (
        split_id, manifest_hash, indices
    ):
        raise ValueError("Phase 4A references differ from the frozen validation protocol")
    files = (("summary", "comparison"), ("pairs", "pair_metrics"), ("groups", "group_metrics"),
             ("mass", "mass_strata"), ("radial", "radial_diagnostics"))
    tables = {key: json.loads((PHASE4A / f"{filename}.json").read_text()) for key, filename in files}
    references = {
        name: {key: table[name] for key, table in tables.items()}
        for name in ("Identity", "Accuracy Gaussian", "Structure Gaussian", "Affine")
    }
    if any([row["row_index"] for row in method["pairs"]] != indices for method in references.values()):
        raise ValueError("Stored Phase 4A reference rows differ from the validation fold")
    return references, config["gaussian_references"]


def main():
    # Use the canonical module name for the configured entry point and shared helpers.
    if any(arg == "--config" or arg.startswith("--config=") for arg in sys.argv[1:]):
        from src.configured_training import main as configured_main
        return configured_main()
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--model", choices=tuple(MODEL_LABELS), default="residual-cnn")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--head-init", choices=("default", "zero"))
    parser.add_argument("--experiment-id", choices=("E01-A", "E01-B", "E01-C", "E01-D"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke-only", action="store_true", help="Run the eight-example check and two full-train epochs")
    mode.add_argument("--report-only", action="store_true", help="Rebuild validation analysis from a completed run")
    args = parser.parse_args()
    architecture, seed = args.model, args.seed
    head_init = resolve_head_init(architecture, args.head_init)
    if args.experiment_id:
        expected = {
            "E01-A": ("direct-unet", "default"), "E01-B": ("direct-unet", "zero"),
            "E01-C": ("residual-unet", "default"), "E01-D": ("residual-unet", "zero"),
        }
        if (architecture, head_init) != expected[args.experiment_id] or seed not in (433, 434, 435):
            parser.error("Model, head initialization, and seed must match the E01 protocol")
    phase = "E01" if args.experiment_id else "4A" if (architecture, seed) == ("residual-cnn", SEED) else "4B"
    run = args.run_dir or Path("outputs/training") / (
        f"phase{phase.lower()}-fold1-{architecture}-s{seed}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
    )
    representation = representation_for(architecture)
    if args.report_only and args.run_dir is None:
        parser.error("--report-only requires a completed --run-dir")
    if not args.report_only:
        run.mkdir(parents=True, exist_ok=False)

    device, available = set_up_device(args.device)
    if args.experiment_id and device.type != "mps":
        parser.error("E01 uses the Apple MPS backend")
    if not args.report_only:
        write_json(run / "run.json", {
            "experiment_id": args.experiment_id, "phase": phase, "architecture": architecture,
            "representation": representation, "head_init": head_init, "seed": seed,
            "device": str(device), "mode": "smoke" if args.smoke_only else "train",
        })
    print(f"Training device: {device}", flush=True)
    meta, maps, dataset = load_audited_dataset(DATASET)
    manifest, manifest_hash = load_frozen_manifest(MANIFEST, dataset["sha256"])
    partitions = partition_rows(manifest["rows"], 1)
    counts = {key: (len(rows), len({group_key(row) for row in rows})) for key, rows in partitions.items()}
    indices = [r["row_index"] for rows in partitions.values() for r in rows]
    if counts != EXPECTED_COUNTS or sorted(indices) != sorted({r["row_index"] for r in manifest["rows"]}):
        raise ValueError("Frozen partition counts or row coverage changed")
    prep_bytes = PREPROCESSING.read_bytes()
    prep = json.loads(prep_bytes)
    if (prep["dataset"]["sha256"], prep["split_id"], prep["manifest_sha256"], prep["validation_fold"]) != (
        dataset["sha256"], manifest["split_id"], manifest_hash, 1
    ):
        raise ValueError("Preprocessing provenance does not match the experiment")
    transform = LogStandardization(**prep["training_cdm_log10"])
    channels = resolve_channels(meta)
    expected_channels = [(prep[key]["name"], prep[key]["channel_index"]) for key in ("input", "target")]
    if expected_channels != [(meta["channels"][i], i) for i in channels]:
        raise ValueError("Preprocessing channel mapping differs from dataset metadata")
    if not np.isfinite([transform.mean, transform.std]).all() or transform.std <= 0:
        raise ValueError("Invalid fitted normalization")
    if transform.pixel_count != len(partitions["train"]) * np.prod(maps.shape[2:]):
        raise ValueError("Preprocessing pixel count differs from the training partition")
    validation = partitions["validation"]
    boundaries = training_mass_boundaries(partitions["train"])
    evaluator = MapEvaluator(maps.shape[2:])

    def score(prediction, batch_size=None):
        return evaluate_validation(maps, channels, validation, prediction, evaluator, boundaries, batch_size=batch_size)

    if args.report_only:
        config, history, metadata, verification = [
            json.loads((run / filename).read_text())
            for filename in ("configuration.json", "history.json", "checkpoint.json", "verification.json")
        ]
        if (config["split_id"] != manifest["split_id"] or config["device"] != str(device)
                or config["preprocessing_sha256"] != hashlib.sha256(prep_bytes).hexdigest()):
            raise ValueError("Report provenance or requested device differs from the training run")
        checkpoint_path = run / metadata["file"]
        if hashlib.sha256(checkpoint_path.read_bytes()).hexdigest() != metadata["sha256"]:
            raise ValueError("Checkpoint checksum differs from the training run")
        architecture, seed = config.get("architecture", "residual-cnn"), config["seed"]
        head_init = config.get("head_init")
        model = make_model(device, architecture, seed, head_init)
        checkpoint = load_checkpoint(checkpoint_path, model)
        model.eval()
        predict = predictor(model, transform, device, representation_for(architecture))
        cnn = score(predict, BATCH_SIZE)
        if (checkpoint["epoch"] != metadata["epoch"] or checkpoint["split_id"] != manifest["split_id"]
                or not np.isclose(cnn["summary"][PRIMARY], metadata["validation_log10_mae"], rtol=0, atol=1e-9)):
            raise ValueError("Reloaded checkpoint does not reproduce the selected validation result")
        gaussians = json.loads((run / "gaussian_references.json").read_text())
        if {name: result["configuration"] for name, result in gaussians.items()} != config["gaussian_references"]:
            raise ValueError("Gaussian references differ from the training run")
        affine = json.loads((BASELINES / "affine_coefficients.json").read_text())
        references = {"Identity": score(identity), **gaussians,
                      "Affine": score(affine_predictor(affine["a"], affine["b"]))}
        write_report(run, {**references, MODEL_LABELS[architecture]: cnn}, history, config, metadata, verification,
                     maps, channels, predict)
        print(f"Rebuilt validation report: {run}", flush=True)
        return

    if phase == "4A":
        references, candidates, gaussian = extend_references(
            score, BASELINES, validation, manifest["split_id"], manifest_hash
        )
        write_json(run / "gaussian_candidates.json", candidates)
        reference_specs = {
            "Accuracy Gaussian": gaussian, "Structure Gaussian": {"domain": "raw", "sigma_pixels": 1},
        }
    else:
        references, reference_specs = load_phase4a_references(validation, manifest["split_id"], manifest_hash)
    write_json(run / "gaussian_references.json", {
        key: {"configuration": spec, **references[key]} for key, spec in reference_specs.items()
    })
    inputs, residuals = training_tensors(maps, channels, partitions, transform, representation)
    verification_started = perf_counter()
    positions, overfit, reduction = overfit_eight(inputs, residuals, device, architecture, seed, head_init)
    smoke_model = make_model(device, architecture, seed, head_init)
    smoke_opt = torch.optim.Adam(smoke_model.parameters(), lr=LEARNING_RATE)
    smoke_generator = torch.Generator().manual_seed(seed)
    rows = [partitions["train"][p] for p in positions]
    sample_x = [maps[row["row_index"], channels[0]] for row in rows]
    sample_y = [maps[row["row_index"], channels[1]] for row in rows]
    agreement = verify_agreement(smoke_model, inputs[positions], residuals[positions], sample_x, sample_y, transform, device, representation)
    smoke = []
    for epoch in (1, 2):
        loss = train_epoch(smoke_model, smoke_opt, inputs, residuals,
                           torch.randperm(len(inputs), generator=smoke_generator), device)
        val = score(predictor(smoke_model, transform, device, representation), BATCH_SIZE)["summary"]
        smoke.append({"epoch": epoch, "training_standardized_l1": loss, "validation_log10_mae": val[PRIMARY]})
        print(f"Smoke {epoch}/2: train L1={loss:.8f}, validation Log MAE={val[PRIMARY]:.8f}", flush=True)
    for parameter in smoke_model.parameters():
        if parameter.grad is None or not torch.isfinite(parameter.grad).all().item():
            raise ValueError("Smoke test found missing or nonfinite gradients")
    verification = {
        "overfit_rows": [row["row_index"] for row in rows], "overfit_history": overfit,
        "overfit_relative_l1_reduction": reduction, "standardized_l1_agreement": agreement, "smoke": smoke,
        "finite_gradients": True, "wall_seconds": perf_counter() - verification_started,
    }
    write_json(run / "verification.json", verification)
    print(f"Eight-example check: training L1 reduced by {reduction:.2%}; verification passed.", flush=True)
    if args.smoke_only:
        return
    del smoke_model, smoke_opt

    model = make_model(device, architecture, seed, head_init)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    config = {
        "dataset": dataset, "split_id": manifest["split_id"], "manifest_sha256": manifest_hash,
        "preprocessing_sha256": hashlib.sha256(prep_bytes).hexdigest(), "preprocessing": asdict(transform),
        "validation_fold": 1, "partition_counts": counts,
        "training_row_indices": [r["row_index"] for r in partitions["train"]],
        "validation_row_indices": [r["row_index"] for r in validation],
        "training_mass_quartile_boundaries": boundaries, "metrics": DEFINITIONS,
        "aggregation": "Per-image metrics averaged across projections per halo, then across halos",
        "radial_geometry": {"center_yx": list(evaluator.center), "bin_edges_pixels": evaluator.edges.tolist(),
                            "pixels_per_annulus": evaluator.counts.tolist(), "provisional": True},
        "phase": phase, "architecture": architecture, "representation": representation,
        "experiment_id": args.experiment_id, "head_init": head_init, "scheduler": "none",
        "loss_weights": {"l1": 1.0}, "code_provenance": code_provenance(),
        "seed": seed, "shuffle_seed": seed, "optimizer": "Adam", "adam_betas": optimizer.defaults["betas"],
        "adam_epsilon": optimizer.defaults["eps"], "weight_decay": optimizer.defaults["weight_decay"],
        "learning_rate": LEARNING_RATE, "batch_size": BATCH_SIZE, "loss": f"Standardized {representation} L1",
        "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "augmentation": False,
        "selection": "Strictly lowest shared halo-averaged validation log10 MAE; ties retain earliest epoch",
        "model": {"channels": model.channels, "kernel": 3, "stride": 1, "padding": "reflect (PyTorch)",
                  "hidden_activation": "ReLU", "output_activation": "linear", "output_initialization": "zero" if head_init == "zero" else "PyTorch Conv2d default",
                  "parameters": sum(p.numel() for p in model.parameters()), "receptive_field": model.receptive_field},
        "training_dtype": "float32", "metric_dtype": "float64",
        "device": str(device), "available_devices": available, "threads": torch.get_num_threads(),
        "software": {"python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__),
                     "matplotlib": matplotlib.__version__, "platform": platform.platform()},
        "determinism": "Seeded model and CPU shuffle. Deterministic algorithms requested with warn_only=True; "
                       "bitwise reproducibility across devices and builds is unverified.",
        "gaussian_references": reference_specs,
        "gaussian_selection": "Prespecified Phase 3 grid plus log10 widths 4, 5, 6, 8 px. Within 1e-12 dex, "
                              "prefer lower sigma then raw. Raw sigma=1 is fixed by protocol.",
        "reproduction_command": f"{shlex.quote(sys.executable)} -B -m src.train --device {device.type} --model {architecture} --seed {seed}",
    }
    config["reproduction_command"] += f" --head-init {head_init}"
    if args.experiment_id:
        config["reproduction_command"] += f" --experiment-id {args.experiment_id}"
    if architecture != "residual-cnn":
        config["model"].update(output_kernel=1, encoder_sizes=[100, 50], bottleneck_size=25,
                               upsampling="Bilinear, align_corners=False; reflect 3x3 conv + ReLU",
                               skip_connections="Channel concatenation")
    write_json(run / "configuration.json", config)
    checkpoint_path = run / "best.pt"
    predict = predictor(model, transform, device, representation)
    history, best_epoch, best_score, training_seconds = fit_model(
        model, optimizer, inputs, residuals, device, seed, lambda: score(predict, BATCH_SIZE)["summary"][PRIMARY],
        lambda epoch, val: save_checkpoint(checkpoint_path, model, epoch, val, manifest["split_id"],
                                           seed=seed, architecture=architecture, head_init=head_init),
        lambda history: write_json(run / "history.json", history),
    )
    checkpoint = load_checkpoint(checkpoint_path, model)
    model.eval()
    final_predictor = predictor(model, transform, device, representation)
    cnn = score(final_predictor, BATCH_SIZE)
    if (checkpoint["split_id"] != manifest["split_id"] or checkpoint["epoch"] != best_epoch
            or not np.isclose(cnn["summary"][PRIMARY], best_score, rtol=0, atol=1e-9)):
        raise ValueError("Reloaded checkpoint does not reproduce the selected validation result")
    checkpoint_metadata = {
        "file": checkpoint_path.name, "sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "bytes": checkpoint_path.stat().st_size, "epoch": best_epoch, "epochs_completed": history[-1]["epoch"],
        "validation_log10_mae": best_score, "reloaded_log10_mae": cnn["summary"][PRIMARY],
        "early_stopped": history[-1]["epoch"] < MAX_EPOCHS, "training_wall_seconds": training_seconds,
        "elapsed_through_evaluation_seconds": perf_counter() - started,
        "process_peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        * (1 if sys.platform == "darwin" else 1024),
    }
    if device.type == "mps":
        checkpoint_metadata["mps_driver_bytes_at_checkpoint_evaluation"] = torch.mps.driver_allocated_memory()
    if device.type == "cuda":
        checkpoint_metadata["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    write_json(run / "checkpoint.json", checkpoint_metadata)

    write_report(run, {**references, MODEL_LABELS[architecture]: cnn}, history, config, checkpoint_metadata, verification,
                 maps, channels, final_predictor)
    print(f"Finished Phase {phase}: {run}", flush=True)


if __name__ == "__main__":
    main()
