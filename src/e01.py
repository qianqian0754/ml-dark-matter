"""Verify and summarize the two-by-two U-Net head initialization experiment."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch

from src.audit_data import describe
from src.baselines import write_json
from src.evaluate import PRIMARY, group_key
from src.experiment_index import METRICS
from src.phase4b import CONTROLLED, SEEDS, load_runs, mean_std, read
from src.train import load_checkpoint, make_model

ARMS = {
    "A": ("direct-unet", "default"),
    "B": ("direct-unet", "zero"),
    "C": ("residual-unet", "default"),
    "D": ("residual-unet", "zero"),
}
LEGACY = {"A", "D"}
MODEL_NAMES = {"direct-unet": "Direct U-Net", "residual-unet": "Residual U-Net"}
CONTRASTS = {
    "direct_zero_minus_default": ("Zero − default head within direct", {"B": 1, "A": -1}),
    "residual_zero_minus_default": ("Zero − default head within residual", {"D": 1, "C": -1}),
    "residual_minus_direct_default": ("Residual − direct with default heads", {"C": 1, "A": -1}),
    "residual_minus_direct_zero": ("Residual − direct with zero heads", {"D": 1, "B": -1}),
    "interaction": ("Difference in zero-head effects, residual minus direct", {"D": 1, "C": -1, "B": -1, "A": 1}),
}


def load_matrix(root, phase4b):
    previous, _ = load_runs(phase4b)
    reference = previous["direct-unet", 433]["config"]
    matrix = {}
    for arm, (architecture, head) in ARMS.items():
        for seed in SEEDS:
            if arm in LEGACY:
                run = previous[architecture, seed]
            else:
                path = root / f"{arm}-s{seed}"
                label = MODEL_NAMES[architecture]
                config = read(path / "configuration.json")
                run = {
                    "path": path, "config": config,
                    "metadata": read(path / "checkpoint.json"), "history": read(path / "history.json"),
                    "verification": read(path / "verification.json"), "summary": read(path / "comparison.json")[label],
                    "pairs": read(path / "pair_metrics.json")[label], "groups": read(path / "group_metrics.json")[label],
                }
                assert (config["experiment_id"], config["head_init"], config["scheduler"], config["loss_weights"]) == (
                    f"E01-{arm}", head, "none", {"l1": 1.0}
                )
            config, metadata, history, path = (run[key] for key in ("config", "metadata", "history", "path"))
            for key in (*CONTROLLED, "device", "threads", "software", "training_dtype", "metric_dtype"):
                assert config[key] == reference[key], (path, key)
            assert (config["device"], config["optimizer"], config["learning_rate"], config["batch_size"],
                    config["max_epochs"], config["patience"], config["augmentation"]) == (
                        "mps", "Adam", 0.001, 16, 100, 15, False)
            assert config["architecture"] == architecture and config["seed"] == config["shuffle_seed"] == seed
            formulation = "direct" if architecture == "direct-unet" else "residual"
            assert config["representation"] == formulation and config["loss"] == f"Standardized {formulation} L1"
            model = config["model"]
            assert model["output_initialization"] == ("zero" if head == "zero" else "PyTorch Conv2d default")
            assert model["parameters"] == 129553 and model["channels"] == [16, 32, 64]
            assert {k: v for k, v in model.items() if k != "output_initialization"} == {
                k: v for k, v in reference["model"].items() if k != "output_initialization"
            }
            indices = [r["row_index"] for r in run["pairs"]]
            assert indices == reference["validation_row_indices"] and len(indices) == len(set(indices)) == 135
            assert len(run["groups"]) == 45 and all(len(g["row_indices"]) == 3 for g in run["groups"])
            assert sorted(i for g in run["groups"] for i in g["row_indices"]) == sorted(indices)
            for metric in METRICS:
                np.testing.assert_allclose(run["summary"][metric], np.mean([g[metric] for g in run["groups"]]))
            best = min(history[1:], key=lambda r: r["validation_log10_mae"])
            assert best["epoch"] == metadata["epoch"] and history[-1]["epoch"] == metadata["epochs_completed"]
            assert (metadata["epochs_completed"] - best["epoch"] == config["patience"]
                    if metadata["early_stopped"] else metadata["epochs_completed"] == config["max_epochs"])
            assert best["validation_log10_mae"] == metadata["validation_log10_mae"]
            assert abs(best["validation_log10_mae"] - metadata["reloaded_log10_mae"]) <= 1e-9
            assert abs(best["validation_log10_mae"] - run["summary"][PRIMARY]) <= 1e-9
            checkpoint_path = path / metadata["file"]
            assert hashlib.sha256(checkpoint_path.read_bytes()).hexdigest() == metadata["sha256"]
            saved = load_checkpoint(checkpoint_path, make_model(torch.device("cpu"), architecture, seed, head))
            assert (saved["epoch"], saved["split_id"], saved["seed"], saved["architecture"]) == (
                best["epoch"], reference["split_id"], seed, architecture)
            if arm not in LEGACY:
                assert saved["head_init"] == head
            verified = run["verification"]
            assert verified["finite_gradients"] and len(verified["smoke"]) == 2
            assert set(verified["overfit_rows"]) <= set(reference["training_row_indices"])
            matrix[arm, seed] = run
    return matrix


def calculate(matrix):
    aggregates = {
        arm: {metric: mean_std([matrix[arm, seed]["summary"][metric] for seed in SEEDS])
              for metric in METRICS}
        for arm in ARMS
    }
    groups = {key: {group_key(row): row for row in run["groups"]} for key, run in matrix.items()}
    result = {}
    for name, (label, weights) in CONTRASTS.items():
        entries = []
        for key, row in groups["A", 433].items():
            by_seed = {}
            for seed in SEEDS:
                members = [(groups[arm, seed][key], sign) for arm, sign in weights.items()]
                assert all(group["row_indices"] == row["row_indices"] for group, _ in members)
                by_seed[seed] = {metric: sum(sign * group[metric] for group, sign in members) for metric in METRICS}
            entries.append({
                "redshift": key[0], "match_id": key[1], "row_indices": row["row_indices"],
                "log10_M200_cdm": row["log10_M200_cdm"], "mass_quartile": row["mass_quartile"],
                "seed_deltas": by_seed,
                "mean_delta": {metric: float(np.mean([row[metric] for row in by_seed.values()])) for metric in METRICS},
            })
        seed_means = {
            seed: {metric: float(np.mean([g["seed_deltas"][seed][metric] for g in entries])) for metric in METRICS}
            for seed in SEEDS
        }
        summary = {
            metric: mean_std([v[metric] for v in seed_means.values()]) for metric in METRICS
        }
        result[name] = {
            "label": label, "coefficients": weights, "seed_means": seed_means, "summary": summary,
            "halo_log10_mae_distribution": describe([g["mean_delta"][PRIMARY] for g in entries]),
            "halos_with_negative_mean_log10_mae_delta": sum(g["mean_delta"][PRIMARY] < 0 for g in entries),
            "halos": entries,
        }
    return aggregates, result


def plot_learning(root, matrix):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(14, 6), layout="constrained", sharey="row")
    for col, (arm, (arch, head)) in enumerate(ARMS.items()):
        for seed, color in zip(SEEDS, ("#286941", "#a94a29", "#395cb4"), strict=True):
            run = matrix[arm, seed]
            history = run["history"]
            scale = run["config"]["preprocessing"]["std"]
            for ax, start in ((axes[0, col], 1), (axes[1, col], 10)):
                selected = history[start:]
                ax.plot([p["epoch"] for p in selected],
                        [p["training_standardized_l1"] * scale for p in selected], "--", color=color, alpha=.75)
                ax.plot([p["epoch"] for p in selected], [p["validation_log10_mae"] for p in selected],
                        color=color, label=str(seed))
                cp = run["metadata"]
                if cp["epoch"] >= start:
                    ax.scatter(cp["epoch"], cp["validation_log10_mae"], color=color, s=18)
                ax.grid(alpha=.18)
            axes[0, col].set_title(f"{arm} · {'Direct' if arch == 'direct-unet' else 'Residual'}, {head}")
            axes[1, col].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Full run · error (dex)")
    axes[1, 0].set_ylabel("Epoch 10 onward · error (dex)")
    axes[0, -1].legend(title="Seed", frameon=False)
    fig.suptitle("Training L1 × scale (dashed) and validation log MAE (solid)")
    fig.savefig(root / "learning_curves.png", dpi=150)
    plt.close(fig)


def plot_contrasts(root, contrasts):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained", sharey=True)
    pairs = (("direct_zero_minus_default", "residual_zero_minus_default"),
             ("residual_minus_direct_default", "residual_minus_direct_zero"))
    for ax, names, title in zip(axes, pairs, ("Effect of zero head", "Residual vs direct"), strict=True):
        for name, color in zip(names, ("#a94a29", "#286941"), strict=True):
            item = contrasts[name]
            values = sorted(g["mean_delta"][PRIMARY] for g in item["halos"])
            ax.step(values, np.arange(1, len(values) + 1) / len(values), where="post", color=color, label=item["label"])
        ax.axvline(0, color=".4", linewidth=.8)
        ax.set(title=title, xlabel="Seed-averaged paired log MAE difference (dex)")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.legend(frameon=False, fontsize=8)
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Fraction of validation halos")
    fig.savefig(root / "paired_halos.png", dpi=150)
    plt.close(fig)


def report(root, phase4b, matrix, aggregate, contrasts):
    archive = matrix["A", 433]["config"]
    runs = []
    for (arm, seed), r in matrix.items():
        meta = r["metadata"]
        runs.append({
            "configuration": f"E01-{arm}", "seed": seed, "archive_reused": arm in LEGACY,
            "directory": str(r["path"]), "initial_log10_mae": r["history"][0]["validation_log10_mae"],
            "metrics": r["summary"], "checkpoint": meta,
            "updates": meta["epochs_completed"] * ((len(archive["training_row_indices"]) + 15) // 16),
            "overfit_l1_reduction": r["verification"]["overfit_relative_l1_reduction"],
            "standardized_l1_agreement": r["verification"]["standardized_l1_agreement"],
        })
    replay = {}
    for arm in ("B", "C"):
        standalone = read(root / f"{arm}-s433-smoke" / "verification.json")
        embedded = matrix[arm, 433]["verification"]
        assert standalone["finite_gradients"] and standalone["overfit_rows"] == embedded["overfit_rows"]
        replay[arm] = {
            "standalone_validation_log10_mae": [x["validation_log10_mae"] for x in standalone["smoke"]],
            "embedded_validation_log10_mae": [x["validation_log10_mae"] for x in embedded["smoke"]],
        }
        values = replay[arm]
        values["max_absolute_difference"] = max(
            abs(a - b) for a, b in zip(values["standalone_validation_log10_mae"],
                                       values["embedded_validation_log10_mae"], strict=True)
        )
    write_json(root / "per_run.json", runs)
    write_json(root / "aggregate.json", aggregate)
    write_json(root / "paired_halos.json", contrasts)
    write_json(root / "provenance.json", {
        "experiment": "E01", "archived_phase4b": str(phase4b), "matrix": ARMS, "seeds": SEEDS,
        "dataset": archive["dataset"], "split_id": archive["split_id"], "manifest_sha256": archive["manifest_sha256"],
        "preprocessing_sha256": archive["preprocessing_sha256"], "validation_fold": archive["validation_fold"],
        "partitions": archive["partition_counts"], "validation_row_indices": archive["validation_row_indices"],
        "software": archive["software"], "metrics": archive["metrics"],
        "model": {"parameters": 129553, "channels": [16, 32, 64], "downsampling_stages": 2},
        "training": {"optimizer": "Adam", "learning_rate": .001, "scheduler": "none", "batch_size": 16,
                     "loss": "standardized L1", "loss_weights": {"l1": 1.0}, "max_epochs": 100, "patience": 15,
                     "augmentation": False, "device": "mps"},
        "new_code_provenance": matrix["B", 433]["config"]["code_provenance"],
        "same_seed_smoke_replay": replay,
        "contrast_convention": "Signed metric difference as labeled. Negative means lower error for unsigned metrics.",
    })
    fields = ("log10_mae", "log10_rmse", "raw_mae", "raw_rmse", "central_log10_mae",
              "central_signed_annular_error", "radial_profile_mae")
    def fmt(value):
        return f"{value:.6g}"
    def combined(values):
        return f"{fmt(values['mean'])} ± {values['sample_std']:.3g}"

    lines = [
        "# E01 · U-Net output-head initialization",
        "",
        "## What changed",
        "",
        "| Arm | Formulation | Head | Runs | Initial reconstructed map |",
        "| --- | --- | --- | --- | --- |",
        "| A | Direct | Default | Phase 4B archive | Learned backbone's untrained head output, decoded |",
        "| B | Direct | Zero | New | Spatial constant 10^training log mean |",
        "| C | Residual | Default | New | CDM modified by the untrained residual |",
        "| D | Residual | Zero | Phase 4B archive | CDM up to transform round-off |",
        "",
        "Equal head initialization fixes the initial head tensors within a matched seed. "
        "The global identity connection changes the initial reconstructed prediction. "
        "With zero weights, the head also initially blocks gradients to the shared backbone.",
        "",
        "## What remained fixed",
        "",
        "All arms used the 129,553-parameter compact U-Net, channels 16/32/64, two downsampling stages, "
        "frozen z = 0 Fold 1, train-only log standardization, and original stored targets for float64 "
        "validation. There were 543 training pairs from 181 halos and 135 validation pairs from 45 halos. "
        "The 171 test pairs remained held out. Adam used learning rate 0.001, batch size 16, standardized "
        "L1 with unit weight, no scheduler or augmentation, at most 100 epochs, and patience 15. "
        "Checkpoint selection used the lowest halo-averaged validation log MAE.",
        "",
        "Weights were initialized on CPU and transferred to Apple MPS. The seed fixes both initialization "
        "and the CPU shuffle order. MPS warned that indexed accumulation in backward has no deterministic "
        "implementation in this PyTorch build. Standalone and embedded seed-433 smoke runs differed by up "
        f"to {max(v['max_absolute_difference'] for v in replay.values()):.3g} dex.",
        "",
        "## What happened",
        "",
        "Mean ± sample SD across seeds 433, 434, and 435. Raw and signed errors are in stored pixel "
        "values. Central log MAE uses radius below two pixels. RMSE averages per-map roots inside "
        "halos and then across halos.",
        "",
        "| Arm | Log MAE (dex) | Log RMSE (dex) | Raw MAE | Raw RMSE | Central log MAE (dex) | Central signed error | Radial profile MAE |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        lines.append(f"| {arm} | " + " | ".join(combined(aggregate[arm][metric]) for metric in fields) + " |")
    initial = [float(np.mean([matrix[arm, seed]["history"][0]["validation_log10_mae"] for seed in SEEDS]))
               for arm in ARMS]
    first_epoch = [float(np.mean([matrix[arm, seed]["history"][1]["validation_log10_mae"] for seed in SEEDS]))
                   for arm in ARMS]
    lines += [
        "",
        f"Mean initialization scores for A/B/C/D were {' / '.join(f'{v:.5f}' for v in initial)} dex. "
        f"After one epoch they were {' / '.join(f'{v:.5f}' for v in first_epoch)} dex. "
        "The learning curves show where these early differences persisted.",
        "",
        "| Arm | Seed | Log MAE (dex) | Log RMSE (dex) | Raw MAE | Raw RMSE | Central log MAE | Central signed error | Radial MAE | Best / run epochs | Seconds |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in runs:
        cp = r["checkpoint"]
        lines.append(f"| {r['configuration']} | {r['seed']} | "
                     + " | ".join(fmt(r["metrics"][field]) for field in fields)
                     + f" | {cp['epoch']}/{cp['epochs_completed']} | {cp['training_wall_seconds']:.1f} |")
    lines += [
        "",
        "| Matched contrast | Mean log MAE delta (dex) | Sample SD | Seeds 433 / 434 / 435 | Halos with lower seed-mean error |",
        "| --- | ---: | ---: | --- | ---: |",
    ]
    for key, item in contrasts.items():
        metric = item["summary"][PRIMARY]
        seed_values = " / ".join(f"{value[PRIMARY]:+.6f}" for value in item["seed_means"].values())
        halo_count = "—" if key == "interaction" else f"{item['halos_with_negative_mean_log10_mae_delta']}/45"
        lines.append(f"| {item['label']} | {metric['mean']:+.6f} | {metric['sample_std']:.3g} | "
                     f"{seed_values} | {halo_count} |")
    best = min(aggregate, key=lambda arm: aggregate[arm][PRIMARY]["mean"])
    core = min(aggregate, key=lambda arm: aggregate[arm]["central_log10_mae"]["mean"])
    radial = min(aggregate, key=lambda arm: aggregate[arm]["radial_profile_mae"]["mean"])
    default_gap = contrasts["residual_minus_direct_default"]["summary"][PRIMARY]["mean"]
    zero_gap = contrasts["residual_minus_direct_zero"]["summary"][PRIMARY]["mean"]
    dir_effect = contrasts["direct_zero_minus_default"]["summary"][PRIMARY]["mean"]
    res_effect = contrasts["residual_zero_minus_default"]["summary"][PRIMARY]["mean"]
    changed = default_gap * zero_gap < 0
    capped = [f"{r['configuration']} seed {r['seed']}" for r in runs if not r["checkpoint"]["early_stopped"]]
    structure = read(phase4b / "aggregate.json")["classical"]["Structure Gaussian"]
    seconds = sum(r["checkpoint"]["training_wall_seconds"] for r in runs if not r["archive_reused"])
    lines += [
        "",
        "Negative deltas indicate lower unsigned error for the first condition in each contrast. "
        "The interaction is a difference of differences. The paired halo file includes differences for "
        "all metrics and the original row indices.",
        "",
        "## What can be concluded",
        "",
        f"- Zero versus default changed mean log MAE by {dir_effect:+.6f} dex within direct "
        f"prediction and {res_effect:+.6f} dex within residual prediction.",
        f"- Residual minus direct was {default_gap:+.6f} dex with default initialization and "
        f"{zero_gap:+.6f} dex with zero initialization. The seed-mean formulation ranking "
        f"{'reversed between head settings' if changed else 'was the same at both head settings'}.",
        f"- {best} had the lowest mean whole-map error. {core} had the lowest central log MAE among "
        f"the U-Nets, and {radial} had the lowest radial profile error. The structure Gaussian's reference "
        f"scores were {structure['central_log10_mae']:.6f} dex centrally and "
        f"{structure['radial_profile_mae']:.3e} radially.",
        f"- {'The 100-epoch cap was reached by ' + ', '.join(capped) + '.' if capped else 'Every arm completed its patience-based stopping window.'} "
        "Learning curves show performance under this specific training budget.",
        "- These comparisons reuse the same halos and checkpoint-selection fold. Seed SD describes "
        "training variability, and MPS replay noise is present. Neither the seed summaries nor the "
        "per-halo differences establish final generalization or statistical significance.",
        "",
        "## Verification, reproduction, and next decision",
        "",
        "Two standalone smoke checks and every full run passed the training-only eight-example check "
        "and finite-gradient smoke epochs. Every selected checkpoint was restored and checked against the "
        "exact validation coverage. "
        f"New runs used {seconds / 60:.1f} minutes of training and validation. "
        "Archived A/D settings matched the controlled protocol. The historical source used only Adam "
        "with a fixed learning rate and one L1 objective. The index marks fields absent from historical "
        "metadata explicitly.",
        "",
        f"For human review, carry forward {best} as the whole-map candidate and retain the structure "
        "Gaussian as a structural comparator. Agree on the acceptable central-error trade-off and "
        "whether to confirm the initialization contrast on another fixed development fold before "
        "changing the optimizer, capacity, or loss.",
        "",
        "```sh",
        ".venv/bin/python -B -m unittest discover -s tests -v",
        "bash scripts/run_e01.sh",
        f".venv/bin/python -B -m src.e01 {root} --phase4b {phase4b}",
        ".venv/bin/python -B -m src.experiment_index",
        "```",
        "",
        "[Learning curves](learning_curves.png) · [Paired halo curves](paired_halos.png) · "
        "[Per-run metrics](per_run.json) · [Seed summaries](aggregate.json) · "
        "[Paired halo data](paired_halos.json) · [Provenance](provenance.json)",
    ]
    if (root / "unit_tests.log").is_file():
        lines += ["", "[Unit test results](unit_tests.log)"]
    (root / "findings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--phase4b", type=Path,
                        default=Path("outputs/training/phase4b-fold1-20261126T125116Z"))
    args = parser.parse_args()
    matplotlib.use("Agg")
    matrix = load_matrix(args.run_root, args.phase4b)
    aggregate, contrasts = calculate(matrix)
    report(args.run_root, args.phase4b, matrix, aggregate, contrasts)
    plot_learning(args.run_root, matrix)
    plot_contrasts(args.run_root, contrasts)
    print(f"Verified and summarized 12 E01 runs in {args.run_root}")


if __name__ == "__main__":
    main()
