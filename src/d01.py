"""Consolidate the frozen Fold 1 benchmark and replay checkpoints for diagnostics."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch

from src.audit_data import spearman
from src.baselines import affine_predictor, gaussian_predictor, identity
from src.evaluate import DEFINITIONS, METRICS, MapEvaluator, group_key, mean_scores, summarize_groups
from src.experiment_index import scan_runs, summarize_configurations, write_csv
from src.preprocessing import LogStandardization, checked_log10, load_frozen_manifest, partition_rows, resolve_channels
from src.split_data import MASS_FIELD, load_audited_dataset
from src.train import (
    BASELINES, BATCH_SIZE, DATASET, MANIFEST, PHASE4A, PREPROCESSING, MODEL_LABELS,
    code_provenance, load_checkpoint, make_model, predictor, set_up_device,
)

CLASSICAL = ("Identity", "Affine", "Accuracy Gaussian", "Structure Gaussian")
LEARNED = ("Residual CNN", "A · Direct/default", "B · Direct/zero", "C · Residual/default", "D · Residual/zero")
METHODS = CLASSICAL + LEARNED
SEEDS = (433, 434, 435)
SEPARATION = "sep_Mpc_h_sidm0.1"
EPS = 1e-10  # dex RMS threshold for effectively constant corrections
BOOTSTRAP_SEED = 433
BOOTSTRAP_DRAWS = 10000
LOADER_BATCH = BATCH_SIZE


def read(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def run_matrix():
    # Anchor this diagnostic to the exact historical runs listed in the project index.
    archives = {PHASE4A.name, "phase4b-fold1-20261126T125116Z", "e01-fold1-20261126T145649Z"}
    with Path("research/EXPERIMENT_INDEX.csv").open(newline="") as handle:
        indexed = {r["run_id"] for r in csv.DictReader(handle)
                   if r["status"] == "complete" and r["run_id"].split("/")[0] in archives}
    runs = [r for r in scan_runs(Path("outputs/training"))
            if r["run_id"] in indexed and r["status"] == "complete"]
    for run in runs:
        arm = run["e01_arm"]
        run["method"] = LEARNED["ABCD".index(arm[-1]) + 1] if arm.startswith("E01-") else run["architecture"]
        if run["method"] == "residual-cnn":
            run["method"] = LEARNED[0]
    if sorted((run["method"], run["seed"]) for run in runs) != sorted(
        (method, seed) for method in LEARNED for seed in SEEDS
    ):
        raise ValueError("Expected the indexed 15-run Fold 1 matrix")
    return runs


def load_validation():
    meta, maps, dataset = load_audited_dataset(DATASET)
    manifest, manifest_hash = load_frozen_manifest(MANIFEST, dataset["sha256"])
    partitions = partition_rows(manifest["rows"], 1)
    prep = read(PREPROCESSING)
    channels = resolve_channels(meta)
    if (prep["dataset"], prep["split_id"], prep["manifest_sha256"], prep["validation_fold"]) != (
        dataset, manifest["split_id"], manifest_hash, 1
    ):
        raise ValueError("Preprocessing provenance differs from the frozen split")
    if channels != tuple(prep[key]["channel_index"] for key in ("input", "target")):
        raise ValueError("Channel mapping differs from frozen preprocessing")
    rows = partitions["validation"]
    groups = defaultdict(list)
    for row in rows:
        groups[group_key(row)].append(row["projection"])
        i = row["row_index"]
        if (not all(meta["mask"][i, c] for c in channels)
                or (meta["redshift"][i], meta["match_id"][i], meta["projection"][i])
                != (*group_key(row), row["projection"])):
            raise ValueError(f"Validation metadata disagrees with the manifest at row {i}")
        for c in channels:
            checked_log10(maps[i, c])
    if len(rows) != 135 or len(groups) != 45 or any(sorted(p) != [0, 1, 2] for p in groups.values()):
        raise ValueError("Expected 45 complete Fold 1 halos")
    return meta, maps, channels, rows, LogStandardization(**prep["training_cdm_log10"]), {
        "dataset": dataset, "split_id": manifest["split_id"], "manifest_sha256": manifest_hash,
        "preprocessing_sha256": sha256(PREPROCESSING), "validation_fold": 1,
        "training_cdm_log10": prep["training_cdm_log10"],
        "coverage": {"validation_pairs": 135, "validation_halos": 45, "mask_or_pixel_exclusions": 0,
                     "validation_rows": rows},
    }


def historical_baselines(protocol, rows):
    baseline_config = read(BASELINES / "configuration.json")
    for key in ("dataset", "split_id", "manifest_sha256", "validation_fold"):
        if baseline_config[key] != protocol[key]:
            raise ValueError(f"Classical baseline provenance mismatch for {key}")
    affine = read(BASELINES / "affine_coefficients.json")
    gaussian = read(PHASE4A / "gaussian_references.json")
    baseline = read(BASELINES / "comparison.json")
    pairs = read(BASELINES / "pair_metrics.json")
    preds = [identity, affine_predictor(affine["a"], affine["b"])]
    scores = [baseline["B0"], baseline["B2"]]
    archived_pairs = [pairs["B0"], pairs["B2"]]
    for name in CLASSICAL[2:]:
        spec = gaussian[name]["configuration"]
        preds.append(gaussian_predictor(spec["sigma_pixels"], spec["domain"]))
        scores.append(gaussian[name]["summary"])
        archived_pairs.append(gaussian[name]["pairs"])
    protocol["baseline_configuration"] = {
        "Identity": {"parameters": 0}, "Affine": {"a": affine["a"], "b": affine["b"]},
        **{name: gaussian[name]["configuration"] for name in CLASSICAL[2:]},
    }
    for pairs in archived_pairs:
        check_rows(pairs, rows)
    return dict(zip(CLASSICAL, zip(preds, scores, archived_pairs, strict=True), strict=True))


def check_rows(archived, rows):
    keys = ("row_index", "redshift", "match_id", "projection", "development_fold")
    if [tuple(row[k] for k in keys) for row in archived] != [tuple(row[k] for k in keys) for row in rows]:
        raise ValueError("Archived rows differ from frozen validation coverage or order")


def correction_metrics(actual, predicted):
    actual_sd = actual.std()
    predicted_sd = predicted.std()
    actual_rms = np.sqrt(np.mean(actual ** 2))
    predicted_rms = np.sqrt(np.mean(predicted ** 2))

    def neighbor_rms(image):
        return np.sqrt(sum(np.mean(np.diff(image, axis=axis) ** 2) for axis in (0, 1)) / 2)

    gradient = neighbor_rms(actual)
    spatial_defined = actual_sd > EPS and predicted_sd > EPS
    return {
        "correction_correlation": float(np.corrcoef(actual.ravel(), predicted.ravel())[0, 1])
        if spatial_defined else None,
        "correction_rms_ratio": float(predicted_rms / actual_rms) if actual_rms > EPS else None,
        "correction_variance_ratio": float((predicted_sd / actual_sd) ** 2) if actual_sd > EPS else None,
        "correction_neighbor_rms_ratio": float(neighbor_rms(predicted) / gradient) if gradient > EPS else None,
        "log_bias": float((predicted - actual).mean()),
        "true_correction_sd": float(actual_sd),
        "predicted_correction_sd": float(predicted_sd),
    }


def replay(predict, archived_pairs, maps, channels, rows, evaluator, meta):
    results, profiles = [], []
    for start in range(0, len(rows), LOADER_BATCH):
        batch = rows[start:start + LOADER_BATCH]
        inputs = [maps[row["row_index"], channels[0]] for row in batch]
        for row, image, prediction in zip(batch, inputs, predict(inputs), strict=True):
            idx = row["row_index"]
            target = maps[idx, channels[1]]
            scores, radial = evaluator.score(prediction, target)
            log_input, log_target, log_prediction = map(checked_log10, (image, target, prediction))
            actual, predicted = log_target - log_input, log_prediction - log_input
            error = log_prediction - log_target
            separation = meta[SEPARATION][idx]
            results.append({
                **row, "mass_quartile": archived_pairs[len(results)]["mass_quartile"], **scores,
                SEPARATION: float(separation) if np.isfinite(separation) else None,
                "identity_log10_mae": float(np.abs(actual).mean()),
                "central_log_bias": float(evaluator.profile(error)[0]),
                **correction_metrics(actual, predicted),
            })
            profiles.append({
                **radial, "input": evaluator.profile(image),
                "pixel_log10_mae": evaluator.profile(np.abs(error)),
                "pixel_log10_rmse": np.sqrt(evaluator.profile(error ** 2)),
                "pixel_raw_mae": evaluator.profile(np.abs(prediction - target)),
                "true_correction": evaluator.profile(actual), "predicted_correction": evaluator.profile(predicted),
            })
    worst = max(abs(a["log10_mae"] - b["log10_mae"])
                for a, b in zip(results, archived_pairs, strict=True))
    if worst > 1e-6:
        raise ValueError(f"CPU replay disagrees with archived per-map log MAE by up to {worst:.3g} dex")
    return results, profiles, worst


def restore(run, transform, device, protocol, rows):
    directory = Path(run["run_directory"])
    config = read(directory / "configuration.json")
    for key in ("split_id", "manifest_sha256", "preprocessing_sha256", "validation_fold"):
        if config[key] != protocol[key]:
            raise ValueError(f"{directory} has different {key}")
    if config["dataset"] != protocol["dataset"] or config["validation_row_indices"] != [
        row["row_index"] for row in rows
    ] or config["preprocessing"] != protocol["training_cdm_log10"]:
        raise ValueError(f"{directory} has different data or preprocessing")
    path = Path(run["checkpoint_reference"])
    if not path.is_file():
        return None
    if sha256(path) != run["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint hash differs for {path}")
    model = make_model(device, run["architecture"], run["seed"], run["head_initialization"])
    saved = load_checkpoint(path, model)
    for key, expected in {"epoch": run["best_epoch"], "split_id": protocol["split_id"],
                          "seed": run["seed"], "architecture": run["architecture"],
                          "head_init": run["head_initialization"], "validation_log10_mae": run["log10_mae"]}.items():
        if saved.get(key, expected) != expected or (key not in saved and key not in {"head_init", "seed", "architecture"}):
            raise ValueError(f"Checkpoint metadata mismatch for {path}: {key}")
    model.eval()
    return predictor(model, transform, device, run["formulation"])


def history_summary(run, std):
    path = Path(run["run_directory"])
    history = read(path / "history.json")
    checkpoint = read(path / "checkpoint.json")
    best = min(history[1:], key=lambda point: point["validation_log10_mae"])
    final = history[-1]
    if (best["epoch"], final["epoch"], best["validation_log10_mae"]) != (
        run["best_epoch"], run["actual_epochs"], run["log10_mae"]
    ):
        raise ValueError(f"Invalid archived training history: {path}")

    def epoch_values(point):
        train = point["training_standardized_l1"]
        val = point["validation_log10_mae"]
        return dict(epoch=point["epoch"], validation_dex=val, training_dex=train * std if train is not None else None,
                    online_gap_dex=val - train * std if train is not None else None)

    return {
        "method": run["method"], "run_id": run["run_id"], "seed": run["seed"],
        "fold": run["validation_fold"], "backend": run["device"], "early_stopped": checkpoint["early_stopped"],
        "max_epochs": run["max_epochs"], "patience": run["patience"], "initial": epoch_values(history[0]),
        "epoch_1": epoch_values(history[1]), "best": epoch_values(best), "final": epoch_values(final),
        "train_drop_after_best_dex": (best["training_standardized_l1"] - final["training_standardized_l1"]) * std,
        "validation_increase_after_best_dex": final["validation_log10_mae"] - best["validation_log10_mae"],
        "curves": [epoch_values(point) for point in history],
    }


def available_mean(values):
    finite = [value for value in values if value is not None]
    return float(np.mean(finite)) if finite else None


def quantiles(values):
    finite = [value for value in values if value is not None]
    return {"n": len(finite), "p05_p25_median_p75_p95":
            np.quantile(finite, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist() if finite else None}


def summarize_replay(replays):
    extra = ("identity_log10_mae", SEPARATION, "central_log_bias", "correction_correlation",
             "correction_rms_ratio", "correction_variance_ratio", "correction_neighbor_rms_ratio",
             "log_bias", "true_correction_sd", "predicted_correction_sd")
    groups_by_method, radials, distributions = {}, {}, {}
    for method, runs in replays.items():
        # Average the scalar diagnostics of individual predictions, never the maps.
        pair_batches, profile_batches = zip(*runs, strict=True)
        pairs = [
            {**members[0], **{k: available_mean([row[k] for row in members]) for k in (*METRICS, *extra)}}
            for members in zip(*pair_batches, strict=True)
        ]
        groups = summarize_groups(pairs)
        groups_by_method[method] = groups
        by_index = {row["row_index"]: index for index, row in enumerate(pairs)}
        for group in groups:
            members = [pairs[by_index[i]] for i in group["row_indices"]]
            for key in extra:
                group[key] = available_mean([row[key] for row in members])
        distributions[method] = {
            key: {**quantiles([row[key] for row in groups]),
                  "valid_projection_predictions": sum(row[key] is not None for batch in pair_batches for row in batch),
                  "total_projection_predictions": sum(map(len, pair_batches))}
            for key in (*METRICS, *extra)
        }
        radials[method] = {}
        for key in profile_batches[0][0]:
            profile = np.mean([[row[key] for row in batch] for batch in profile_batches], axis=0)
            by_group = np.stack([np.mean([profile[by_index[i]] for i in group["row_indices"]], axis=0)
                                 for group in groups])
            radials[method][key] = {
                "mean": by_group.mean(axis=0).tolist(), "median": np.median(by_group, axis=0).tolist(),
                "p25": np.quantile(by_group, 0.25, axis=0).tolist(), "p75": np.quantile(by_group, 0.75, axis=0).tolist(),
            }
    return groups_by_method, radials, distributions


def halo_comparisons(groups):
    keys = ("log10_mae", "central_log10_mae", "radial_profile_mae")
    contrasts = {}
    n = len(next(iter(groups.values())))
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0, n, (BOOTSTRAP_DRAWS, n))
    for method, members in groups.items():
        contrasts[method] = {}
        for reference, refs in groups.items():
            if reference == method:
                continue
            assert [group_key(row) for row in members] == [group_key(row) for row in refs]
            contrasts[method][reference] = {}
            for key in keys:
                delta = np.array([row[key] - ref[key] for row, ref in zip(members, refs, strict=True)])
                contrasts[method][reference][key] = {
                    "mean_delta": float(delta.mean()), "median_delta": float(np.median(delta)),
                    "lower_error_halos": int(np.count_nonzero(delta < -1e-12 * np.mean([r[key] for r in refs]))),
                    "halos": n, "halo_bootstrap_percentile_95": np.quantile(delta[draws].mean(axis=1), [0.025, 0.975]).tolist(),
                }
    return contrasts


def associations(groups):
    result = {}
    for method, rows in groups.items():
        for row in rows:
            row["log10_mae_gain_vs_identity"] = row["identity_log10_mae"] - row["log10_mae"]
        result[method] = {
            "spearman": {
                x: {y: spearman(rows, x, y) for y in (
                    "log10_mae", "raw_mae", "central_log10_mae", "log10_mae_gain_vs_identity"
                )}
                for x in (MASS_FIELD, SEPARATION, "identity_log10_mae")
            },
            "training_mass_quartiles": [
                {"quartile": q, "halos": len(members), **mean_scores(members)}
                for q in range(1, 5) if (members := [row for row in rows if row["mass_quartile"] == q])
            ],
        }
    return result


def select_cases(groups, replays):
    # Rank halos on the stated metric first. Pick the most relevant projection within each halo.
    anchor = LEARNED[1]
    ranked = (
        ("typical_identity_discrepancy", "Identity", "log10_mae", False),
        ("direct_default_whole_map_failure", anchor, "log10_mae", True),
        ("direct_default_central_failure", anchor, "central_log10_mae", True),
    )
    cases = []
    used = set()
    for name, method, metric, worst in ranked:
        if method not in groups or method not in replays:
            continue
        members = groups[method]
        median = np.median([row[metric] for row in members])
        order = (lambda row: -row[metric]) if worst else (lambda row: abs(row[metric] - median))
        halo = min((row for row in members if group_key(row) not in used),
                   key=lambda row: (order(row), group_key(row)))
        used.add(group_key(halo))
        by_row = defaultdict(list)
        for pairs, _ in replays[method]:
            for row in pairs:
                if group_key(row) == group_key(halo):
                    by_row[row["row_index"]].append(row[metric])
        values = {i: float(np.mean(scores)) for i, scores in by_row.items()}
        pick = (lambda i: -values[i]) if worst else (lambda i: abs(values[i] - halo[metric]))
        idx = min(values, key=lambda i: (pick(i), i))
        cases.append({"case": name, "selection_method": method, "metric": metric, "halo": group_key(halo),
                      "halo_score": halo[metric], "row_index": idx, "projection_score": values[idx],
                      "panel_seed": SEEDS[0]})
    return cases


def main():
    from src.d01_plots import plot_cases, plot_halos, plot_histories, plot_radials

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/diagnostics") /
                        f"d01-fold1-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}")
    args = parser.parse_args()
    root = Path("outputs/diagnostics").resolve()
    if not args.output_dir.resolve().is_relative_to(root):
        parser.error("Output directory must be under outputs/diagnostics")
    device, _ = set_up_device("cpu")
    runs = run_matrix()
    meta, maps, channels, rows, transform, protocol = load_validation()
    evaluator = MapEvaluator(maps.shape[2:])
    baselines = historical_baselines(protocol, rows)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    replays, gallery, verification = defaultdict(list), {}, {}
    classical = []
    for method, (predict, score, pairs) in baselines.items():
        batch_predict = lambda inputs, fn=predict: [fn(image) for image in inputs]
        pair_data, profiles, diff = replay(batch_predict, pairs, maps, channels, rows, evaluator, meta)
        replays[method].append((pair_data, profiles))
        gallery[method] = batch_predict
        verification[method] = {"status": "replayed", "cpu_max_pair_log10_mae_delta": diff}
        classical.append({"method": method, "fold": 1, "backend": "NumPy CPU",
                          "parameter_count": 2 if method == "Affine" else 0,
                          **{key: score[key] for key in METRICS}})

    for run in runs:
        method, seed = run["method"], run["seed"]
        label = MODEL_LABELS[run["architecture"]]
        pairs = read(Path(run["run_directory"]) / "pair_metrics.json")[label]
        check_rows(pairs, rows)
        predict = restore(run, transform, device, protocol, rows)
        if predict is None:
            verification[run["run_id"]] = {"status": "checkpoint missing"}
            continue
        pair_data, profiles, diff = replay(predict, pairs, maps, channels, rows, evaluator, meta)
        replays[method].append((pair_data, profiles))
        verification[run["run_id"]] = {"status": "replayed", "checkpoint_sha256": run["checkpoint_sha256"],
                                       "cpu_max_pair_log10_mae_delta": diff}
        if seed == SEEDS[0]:
            gallery[method] = predict
        print(f"Replayed {method}, seed {seed}, max pair delta {diff:.2g} dex", flush=True)

    # Keep matched configuration-level comparisons on the complete archived seed sets.
    complete = {name: replays[name] for name in METHODS
                if len(replays[name]) == (len(SEEDS) if name in LEARNED else 1)}
    groups, radials, distributions = summarize_replay(complete)
    paired = halo_comparisons(groups)
    halo_associations = associations(groups)
    cases = select_cases(groups, complete)
    histories = [history_summary(run, transform.std) for run in runs]
    summaries = summarize_configurations(runs)
    for summary in summaries:
        matching = [run for run in runs if run["configuration_id"] == summary["configuration_id"]]
        for key in ("method", "parameter_count", "device", "validation_fold"):
            summary[key] = matching[0][key]
    archived = {"classical": classical, "runs": runs, "configurations": summaries}
    for key, records in archived.items():
        write_csv(output / f"benchmark_{key}.csv", list(records[0]), records)

    protocol.update({
        "historical_backends": ["NumPy CPU", "Apple MPS"], "diagnostics_backend": str(device),
        "model_seeds": SEEDS, "inference_batch_size": LOADER_BATCH,
        "software": {"python": platform.python_version(), "platform": platform.platform(),
                     "numpy": np.__version__, "matplotlib": matplotlib.__version__, "torch": str(torch.__version__)},
        "source": {**code_provenance(), "d01_sha256": sha256(Path(__file__)),
                   "d01_plots_sha256": sha256(Path("src/d01_plots.py"))},
        "metrics": DEFINITIONS,
        "diagnostic_metrics": {
            "log_bias": "Mean log10(prediction) minus log10(target), in dex",
            "central_log_bias": "Log bias at radius < 2 pixels, in dex",
            "correction_correlation": "Pearson spatial correlation of log ratios to CDM, undefined for either SD <= threshold",
            "correction_rms_ratio": "Predicted/true uncentered correction RMS, undefined for true RMS <= threshold",
            "correction_variance_ratio": "Predicted/true centered correction variance, undefined for true SD <= threshold",
            "correction_neighbor_rms_ratio": "Predicted/true RMS of horizontal and vertical first differences, "
                                             "undefined for true difference RMS <= threshold",
            "radial_pixel_error": "Within each annulus, mean absolute or root mean square pixel error",
        },
        "aggregation": "Per-projection scalars and profiles, averaged across seeds, then across projections "
                       "within each halo, then summarized over halos. Undefined scalars omitted only for that statistic.",
        "paired_delta": "Candidate minus reference. Lower error counts use a tolerance of 1e-12 times mean reference error.",
        "correction_threshold_dex": EPS, "radial_center_yx": evaluator.center,
        "radial_edges_pixels": evaluator.edges.tolist(),
        "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED, "unit": "halo"},
        "archive_replay": verification,
        "complete_replay_methods": list(complete),
    })
    write_json(output / "provenance.json", protocol)
    write_json(output / "training_dynamics.json", histories)
    write_json(output / "radial_diagnostics.json", radials)
    write_json(output / "distributions.json", distributions)
    write_json(output / "halo_metrics.json", groups)
    write_json(output / "halo_associations.json", halo_associations)
    write_json(output / "paired_halo_comparisons.json", paired)
    write_json(output / "case_selection.json", cases)
    plot_histories(output, histories, LEARNED)
    plot_radials(output, radials, distributions, evaluator.edges)
    plot_halos(output, groups)
    plot_cases(output, cases, gallery, maps, channels, METHODS)
    print(f"D01 diagnostics written to {output}", flush=True)


if __name__ == "__main__":
    main()
