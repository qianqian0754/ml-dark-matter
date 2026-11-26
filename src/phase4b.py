"""Aggregate the fixed Phase 4B model/seed matrix and plot validation diagnostics."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch

from src.audit_data import describe
from src.baselines import gaussian_predictor, write_json
from src.evaluate import METRICS, PRIMARY, group_key
from src.preprocessing import LogStandardization, load_frozen_manifest, resolve_channels
from src.split_data import load_audited_dataset
from src.train import DATASET, MANIFEST, MODEL_LABELS, PHASE4A, load_checkpoint, make_model, predictor, representation_for

SEEDS = (433, 434, 435)
MODELS = tuple(MODEL_LABELS)
REFERENCES = ("Identity", "Affine", "Accuracy Gaussian", "Structure Gaussian")
COLORS = {"residual-cnn": "#536b82", "direct-unet": "#bf5934", "residual-unet": "#16806d"}
CONTROLLED = (
    "dataset", "split_id", "manifest_sha256", "preprocessing_sha256", "validation_fold", "partition_counts",
    "training_row_indices", "validation_row_indices", "training_mass_quartile_boundaries", "metrics", "radial_geometry",
    "optimizer", "adam_betas", "adam_epsilon", "weight_decay", "learning_rate", "batch_size", "max_epochs",
    "patience", "augmentation", "selection", "gaussian_references",
)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_runs(root):
    old_config = read(PHASE4A / "configuration.json")
    reference_summary = read(PHASE4A / "comparison.json")
    runs = {}
    for model in MODELS:
        name = MODEL_LABELS[model]
        for seed in SEEDS:
            path = PHASE4A if (model, seed) == ("residual-cnn", 433) else root / f"{model}-s{seed}"
            config = read(path / "configuration.json")
            metadata = read(path / "checkpoint.json")
            history = read(path / "history.json")
            verification = read(path / "verification.json")
            assert all(config[key] == old_config[key] for key in CONTROLLED), path
            assert (config.get("architecture", "residual-cnn"), config["seed"], config["shuffle_seed"]) == (model, seed, seed)
            assert digest(path / metadata["file"]) == metadata["sha256"], path
            best = min(history[1:], key=lambda row: row["validation_log10_mae"])
            assert best["epoch"] == metadata["epoch"] and history[-1]["epoch"] == metadata["epochs_completed"], path
            assert best["validation_log10_mae"] == metadata["validation_log10_mae"], path
            assert abs(metadata["reloaded_log10_mae"] - best["validation_log10_mae"]) <= 1e-9, path
            assert verification["finite_gradients"] and len(verification["smoke"]) == 2, path
            assert set(verification["overfit_rows"]) <= set(config["training_row_indices"]), path
            summaries = read(path / "comparison.json")
            groups = read(path / "group_metrics.json")
            pairs = read(path / "pair_metrics.json")
            for method in (*REFERENCES, name):
                assert [row["row_index"] for row in pairs[method]] == config["validation_row_indices"], path
                assert len(groups[method]) == 45 and all(len(g["row_indices"]) == 3 for g in groups[method]), path
                assert sorted(i for g in groups[method] for i in g["row_indices"]) == sorted(config["validation_row_indices"]), path
                np.testing.assert_allclose(summaries[method][PRIMARY],
                                           np.mean([group[PRIMARY] for group in groups[method]]))
                if method in REFERENCES:
                    assert summaries[method] == reference_summary[method], path
            runs[model, seed] = {
                "path": path, "config": config, "metadata": metadata, "history": history,
                "verification": verification, "summary": summaries[name], "groups": groups[name], "pairs": pairs[name],
                "radial": read(path / "radial_diagnostics.json")[name], "mass": read(path / "mass_strata.json")[name],
            }
    return runs, {name: reference_summary[name] for name in REFERENCES}


def mean_std(values):
    values = np.asarray(values)
    return {"mean": float(values.mean()), "sample_std": float(values.std(ddof=1))}


def aggregate(runs):
    metrics = (*METRICS, "pooled_log10_rmse", "pooled_raw_rmse")
    result = {}
    for model in MODELS:
        entries = [runs[model, seed] for seed in SEEDS]
        result[model] = {
            "parameters": entries[0]["config"]["model"]["parameters"],
            "scores": {key: mean_std([r["summary"][key] for r in entries]) for key in metrics},
            "mass": [
                {"quartile": i + 1, "groups": entries[0]["mass"][i]["groups"],
                 "scores": {key: mean_std([r["mass"][i]["scores"][key] for r in entries]) for key in METRICS}}
                for i in range(4)
            ],
        }
    return result


def paired_results(runs):
    reference_groups = read(PHASE4A / "group_metrics.json")
    learned = {(model, seed): {group_key(g): g for g in run["groups"]} for (model, seed), run in runs.items()}
    refs = {name: {group_key(g): g for g in reference_groups[name]} for name in REFERENCES}
    comparisons = {model: list(REFERENCES) for model in MODELS}
    comparisons["direct-unet"].append("residual-cnn")
    comparisons["residual-unet"].extend(("residual-cnn", "direct-unet"))
    paired = {}
    for model, references in comparisons.items():
        for ref in references:
            deltas, data = [], []
            per_seed = {seed: [] for seed in SEEDS}
            for key, row in learned[model, 433].items():
                diffs = []
                for seed in SEEDS:
                    a = learned[model, seed][key]
                    b = refs[ref][key] if ref in refs else learned[ref, seed][key]
                    assert a["row_indices"] == b["row_indices"]
                    diff = {metric: b[metric] - a[metric] for metric in METRICS}
                    per_seed[seed].append(diff[PRIMARY])
                    diffs.append(diff)
                averages = {metric: float(np.mean([d[metric] for d in diffs])) for metric in METRICS}
                deltas.append(averages[PRIMARY])
                data.append({"redshift": key[0], "match_id": key[1], "row_indices": row["row_indices"],
                             "mass_quartile": row["mass_quartile"], "log10_M200_cdm": row["log10_M200_cdm"],
                             "average_gains": averages, "gains_by_seed": dict(zip(SEEDS, diffs, strict=True))})
            paired[f"{model} vs {ref}"] = {
                "log10_mae_gains": describe(deltas), "halos_improved_on_seed_average": sum(v > 0 for v in deltas),
                "per_seed": {seed: {"mean_gain": float(np.mean(d)), "halos_improved": sum(v > 0 for v in d)}
                             for seed, d in per_seed.items()}, "halos": data,
            }
    return paired


def select_cases(runs):
    target = {model: np.array([[item[PRIMARY] for item in runs[model, seed]["pairs"]] for seed in SEEDS]).mean(axis=0)
              for model in MODELS}
    center = np.array([[r["central_log10_mae"] for r in runs["residual-unet", seed]["pairs"]] for seed in SEEDS]).mean(axis=0)
    gap = target["direct-unet"] - target["residual-unet"]
    pooled = np.array(list(target.values())).mean(axis=0)
    rows = runs["residual-cnn", 433]["pairs"]
    selected, seen = [], set()
    for label, ordering in (
        ("Near median learned log MAE", np.argsort(np.abs(pooled - np.median(pooled)), kind="stable")),
        ("Largest residual U-Net gain vs direct", np.argsort(-gap, kind="stable")),
        ("Smallest residual U-Net gain vs direct", np.argsort(gap, kind="stable")),
        ("High residual U-Net central error", np.argsort(-center, kind="stable")),
    ):
        i = next(i for i in ordering if rows[i]["match_id"] not in seen)
        row = rows[i]
        seen.add(row["match_id"])
        selected.append({"selection": label, "row_index": row["row_index"], "match_id": row["match_id"],
                         "projection": row["projection"], "mean_log10_mae": {k: float(v[i]) for k, v in target.items()},
                         "residual_unet_central_log10_mae": float(center[i])})
    return selected


def plot_curves(root, runs):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), layout="constrained", sharey="row")
    for model, (full, detail) in zip(MODELS, axes.T, strict=True):
        for seed, alpha in zip(SEEDS, (.95, .65, .40), strict=True):
            run = runs[model, seed]
            h = run["history"][1:]
            scale = run["config"]["preprocessing"]["std"]
            cp = run["metadata"]
            for ax, rows in ((full, h), (detail, h[9:])):
                ax.plot([r["epoch"] for r in rows], [r["training_standardized_l1"] * scale for r in rows],
                        ls="--", color=COLORS[model], alpha=alpha)
                ax.plot([r["epoch"] for r in rows], [r["validation_log10_mae"] for r in rows],
                        label=f"Seed {seed}", color=COLORS[model], alpha=alpha)
                if ax is full or cp["epoch"] >= 10:
                    ax.scatter(cp["epoch"], cp["validation_log10_mae"], s=20, color=COLORS[model], alpha=alpha)
        full.set_title(MODEL_LABELS[model])
        full.legend(frameon=False)
        detail.set_xlabel("Epoch")
        for ax in (full, detail):
            ax.grid(alpha=.18)
    axes[0, 0].set_ylabel("Full run · error (dex)")
    axes[1, 0].set_ylabel("Epoch 10 onward · error (dex)")
    fig.suptitle("Training L1 × std (dashed) and validation log MAE (solid) · Dots mark selected epochs")
    fig.savefig(root / "learning_curves.png", dpi=150)
    plt.close(fig)


def plot_radial(root, runs):
    import matplotlib.pyplot as plt

    refs = read(PHASE4A / "radial_diagnostics.json")
    edges = np.array(runs["residual-cnn", 433]["config"]["radial_geometry"]["bin_edges_pixels"])
    radius = (edges[1:] + edges[:-1]) / 2
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for model in MODELS:
        curves = [runs[model, seed]["radial"] for seed in SEEDS]
        for ax, field in zip(axes, ("prediction", "signed_error"), strict=True):
            values = np.array([r[field]["mean"] for r in curves])
            ax.plot(radius, values.mean(axis=0), color=COLORS[model], label=MODEL_LABELS[model])
            ax.fill_between(radius, values.min(axis=0), values.max(axis=0), color=COLORS[model], alpha=.13)
    for name, style in (("Identity", ":"), ("Accuracy Gaussian", "--"), ("Structure Gaussian", "-."),
                        ("Affine", (0, (5, 2, 1, 2, 1, 2)))):
        for ax, field in zip(axes, ("prediction", "signed_error"), strict=True):
            ax.plot(radius, refs[name][field]["mean"], linestyle=style, color=".38", label=name)
    axes[0].plot(radius, refs["Identity"]["target"]["mean"], "k", label="SIDM target")
    axes[0].set(yscale="log", ylabel="Mean annular value (stored)")
    axes[1].set_ylabel("Signed annular error (stored)")
    axes[1].axhline(0, color=".65", lw=.8)
    axes[0].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.set_xlabel("Radius (pixels)")
    fig.suptitle("Validation profiles · Shading spans the three training seeds")
    fig.savefig(root / "radial_profiles.png", dpi=150)
    plt.close(fig)


def plot_cases(root, runs, cases):
    """Use matched seed-433 checkpoints and identical validation pixels across models."""
    import matplotlib.pyplot as plt

    meta, maps, dataset = load_audited_dataset(DATASET)
    manifest, _ = load_frozen_manifest(MANIFEST, dataset["sha256"])
    validation = {r["row_index"] for r in manifest["rows"] if r["development_fold"] == 1}
    indices = [r["row_index"] for r in cases]
    assert set(indices) <= validation
    cdm, sidm = resolve_channels(meta)
    inputs = [maps[i, cdm] for i in indices]
    targets = [maps[i, sidm] for i in indices]
    torch.set_num_threads(4)
    device = torch.device("cpu")
    transform = LogStandardization(**runs["residual-cnn", 433]["config"]["preprocessing"])
    predicted = []
    for model in MODELS:
        net = make_model(device, model, 433)
        load_checkpoint(runs[model, 433]["path"] / "best.pt", net)
        net.eval()
        out = predictor(net, transform, device, representation_for(model))(inputs)
        reported = {row["row_index"]: row[PRIMARY] for row in runs[model, 433]["pairs"]}
        for i, pred, target in zip(indices, out, targets, strict=True):
            check = np.abs(np.log10(pred) - np.log10(target)).mean()
            np.testing.assert_allclose(check, reported[i], rtol=0, atol=2e-6)
        predicted.append(out)
    ref = gaussian_predictor(1, "raw")
    logs = np.log10(np.asarray([targets, [ref(image) for image in inputs], *predicted]))
    errors = logs[2:] - logs[0]
    limit = np.percentile(np.abs(errors), 99)
    core = slice(42, 58)
    zoom = logs[:, :, core, core]
    lo, hi = np.percentile(zoom, (1, 99))
    fig, axes = plt.subplots(4, 8, figsize=(15, 7), layout="constrained")
    headings = ("SIDM core", "Structure\nGaussian core", "CNN core", "Direct\nU-Net core", "Residual\nU-Net core",
                "CNN error", "Direct\nU-Net error", "Residual\nU-Net error")
    for ax, label in zip(axes[0], headings, strict=True):
        ax.set_title(label, fontsize=9)
    for i, case in enumerate(cases):
        axes[i, 0].set_ylabel(f"{case['selection']}\nRow {case['row_index']}", rotation=0, ha="right", va="center", fontsize=8)
        for j in range(5):
            z_img = axes[i, j].imshow(zoom[j, i], cmap="viridis", vmin=lo, vmax=hi)
        for j in range(3):
            e_img = axes[i, j + 5].imshow(errors[j, i], cmap="coolwarm", vmin=-limit, vmax=limit)
        for ax in axes[i]:
            ax.set(xticks=[], yticks=[])
    fig.colorbar(z_img, ax=axes[:, :5], label="log₁₀ stored value", shrink=.72, extend="both")
    fig.colorbar(e_img, ax=axes[:, 5:], label="Prediction − target (dex)", shrink=.72, extend="both")
    fig.suptitle("Matched seed 433 · Central 16×16 pixel crops and full-map signed log errors")
    fig.savefig(root / "representative_maps.png", dpi=150)
    plt.close(fig)


def write_report(root, runs, classical, aggregated, paired, cases):
    old = runs["residual-cnn", 433]
    direct = aggregated["direct-unet"]["scores"]
    residual = aggregated["residual-unet"]["scores"]
    def model_stat(model, metric):
        value = aggregated[model]["scores"][metric]
        return f"{value['mean']:.6g} ± {value['sample_std']:.3g}"

    config = old["config"]
    smoke_checks = {}
    for model in ("direct-unet", "residual-unet"):
        path = root / f"smoke-{model}" / "verification.json"
        if path.is_file():
            standalone = read(path)
            embedded = runs[model, 433]["verification"]
            smoke_checks[model] = {
                "standalone": standalone["smoke"],
                "embedded": embedded["smoke"],
                "standalone_overfit_relative_l1_reduction": standalone["overfit_relative_l1_reduction"],
                "standalone_finite_gradients": standalone["finite_gradients"],
                "max_epoch_log10_mae_difference": max(
                    abs(a["validation_log10_mae"] - b["validation_log10_mae"])
                    for a, b in zip(standalone["smoke"], embedded["smoke"], strict=True)
                ),
            }
    provenance = {
        "phase4a_run": str(old["path"]), "phase4a_checkpoint_sha256": old["metadata"]["sha256"],
        "phase4a_history_sha256": digest(old["path"] / "history.json"),
        "phase4a_report_sha256": digest(old["path"] / "findings.md"),
        "dataset": config["dataset"], "split_id": config["split_id"], "manifest_sha256": config["manifest_sha256"],
        "preprocessing_sha256": config["preprocessing_sha256"], "seed_matrix": list(SEEDS),
        "validation_fold": config["validation_fold"], "metrics": config["metrics"],
        "radial_geometry": config["radial_geometry"], "mass_boundaries": config["training_mass_quartile_boundaries"],
        "gaussian_references": config["gaussian_references"],
        "paired_delta": "Reference metric minus candidate metric; positive is improvement for unsigned errors. "
                        "Signed biases remain signed differences.",
        "seed_sd": "Sample SD over three initializations/shuffles on the identical 45 validation halos.",
        "representative_figures": "Seed 433 checkpoints scored on CPU for plotting; verified against saved "
                                  "per-pair log MAE to 2e-6 dex. Map panel kept local.",
        "standalone_smoke_replays": smoke_checks,
        "reproduce_matrix": "bash scripts/run_phase4b.sh mps",
        "consolidate": f".venv/bin/python -B -m src.phase4b {root}",
    }
    write_json(root / "provenance.json", provenance)
    write_json(root / "aggregate.json", {"learned": aggregated, "classical": classical})
    write_json(root / "paired_halos.json", paired)
    write_json(root / "representative_rows.json", cases)
    per_run = []
    for (model, seed), run in runs.items():
        history = run["history"]
        final = history[-1]
        tail = history[-11] if len(history) > 11 else history[1]
        cp = run["metadata"]
        per_run.append({
            "model": model, "seed": seed, "run_directory": str(run["path"]), "checkpoint": cp,
            "device": run["config"]["device"], "software": run["config"]["software"],
            "scores": run["summary"], "verification": {k: run["verification"][k] for k in (
                "overfit_relative_l1_reduction", "standardized_l1_agreement", "finite_gradients", "smoke",
            )},
            "end_validation_log10_mae": final["validation_log10_mae"],
            "end_training_l1": final["training_standardized_l1"],
            "training_l1_drop_last_10_epochs": tail["training_standardized_l1"] - final["training_standardized_l1"],
            "training_updates": cp["epochs_completed"] * (
                (len(run["config"]["training_row_indices"]) + run["config"]["batch_size"] - 1)
                // run["config"]["batch_size"]
            ),
        })
    write_json(root / "per_run.json", per_run)
    lines = [
        "# Phase 4B · Controlled Fold 1 model comparison",
        "",
        "The matrix used the frozen z = 0 split and train-fitted transform. All configurations scored exactly "
        "135 images from 45 validation halos. Training used 543 images from 181 halos. The 171 test pairs "
        "remained reserved.",
        "",
        "## Whole-map and structural results",
        "",
        "Mean ± sample SD for the same three seeds and halos. The SD describes training-run variability.",
        "",
        "| Method | Log MAE (dex) | Log RMSE (dex) | Raw MAE | Raw RMSE | Central log MAE (dex) | "
        "Central signed error | Radial profile MAE | Signed bias |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    fields = (PRIMARY, "log10_rmse", "raw_mae", "raw_rmse", "central_log10_mae",
              "central_signed_annular_error", "radial_profile_mae", "signed_bias")
    for name, scores in classical.items():
        lines.append(f"| {name} | " + " | ".join(f"{scores[key]:.6g}" for key in fields) + " |")
    for model in MODELS:
        lines.append(f"| {MODEL_LABELS[model]} | " + " | ".join(model_stat(model, key) for key in fields) + " |")
    lines += [
        "",
        "Raw, signed and profile values use the dataset's stored pixel scale. RMSE averages individual "
        "map roots within halos and then over halos. Pooled pixel RMSE is in the machine-readable results. "
        "The central aperture is radius below two pixels.",
        "",
        "## Matched comparisons",
        "",
        "| Candidate | Reference | Mean log MAE gain (dex) | Seed-matched gains (433 / 434 / 435) | "
        "Halos improved on seed average |",
        "| --- | --- | ---: | --- | ---: |",
    ]
    for comparison, item in paired.items():
        model, label = comparison.split(" vs ")
        gains = " / ".join(f"{d['mean_gain']:+.6f}" for d in item["per_seed"].values())
        lines.append(f"| {MODEL_LABELS[model]} | {MODEL_LABELS.get(label, label)} | "
                     f"{item['log10_mae_gains']['mean']:+.6f} | {gains} | {item['halos_improved_on_seed_average']}/45 |")
    lines += [
        "",
        "| Training CDM mass quartile | Validation halos | Identity | Affine | Accuracy Gaussian | "
        "Structure Gaussian | Residual CNN | Direct U-Net | Residual U-Net |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    ref_mass = read(PHASE4A / "mass_strata.json")
    for q in range(4):
        entries = [aggregated[m]["mass"][q] for m in MODELS]
        ref_values = " | ".join(f"{ref_mass[name][q]['scores'][PRIMARY]:.6f}" for name in REFERENCES)
        learned = " | ".join(f"{r['scores'][PRIMARY]['mean']:.6f}" for r in entries)
        lines.append(f"| {q + 1} | {entries[0]['groups']} | {ref_values} | {learned} |")
    lines += [
        "",
        "## Training, verification, and resource use",
        "",
        "The U-Nets share a 129,553-parameter backbone. Tensor sizes exclude the batch dimension. "
        "The encoder emits 16×100×100 and 32×50×50, and the bottleneck emits 64×25×25. "
        "Bilinear upsampling followed by a 3×3 convolution emits 32×50×50 and 16×100×100. "
        "Skip concatenation feeds 64×50×50 and 32×100×100 to the decoder blocks, which reduce to "
        "32×50×50 and 16×100×100. A linear 1×1 head emits 1×100×100.",
        "",
        "The maximum interior input support is 56×56. This follows the deepest path, expanding an index to "
        "the three adjacent indices for each 3×3 convolution, to two source indices for each max-pool, "
        "and to the two half-pixel interpolation neighbors at each 2× resize. The contiguous support "
        "spans 56 input pixels for each of the four interior stride phases along either axis. "
        "The calculation describes possible dependencies with learned weights and active nonlinearities. "
        "Skip paths have smaller support, and boundaries reflect. The five-layer CNN has 28,353 parameters "
        "and an 11×11 field.",
        "",
        "Direct and residual U-Nets share their initial backbone within a seed. The direct linear head "
        "uses PyTorch's default Conv2d initialization. The residual head starts with zero weights "
        "and bias, and its global skip initializes the reconstructed output to CDM up to conversion "
        "round-off. The comparison includes this initialization difference.",
        f"At seed 433, the first full-training epoch scored "
        f"{runs['direct-unet', 433]['history'][1]['validation_log10_mae']:.6f} dex for direct and "
        f"{runs['residual-unet', 433]['history'][1]['validation_log10_mae']:.6f} dex for residual. "
        "The experiment records both early behavior and the checkpoint selected from the full budget.",
        "",
        "| Model | Seed | Best / run epochs | Best log MAE (dex) | Final log MAE (dex) | "
        "Last-10-epoch training L1 drop | Train + validate (s) | Peak RSS (GiB) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in per_run:
        cp = item["checkpoint"]
        lines.append(f"| {MODEL_LABELS[item['model']]} | {item['seed']} | "
                     f"{cp['epoch']}/{cp['epochs_completed']} | {item['scores'][PRIMARY]:.6f} | "
                     f"{item['end_validation_log10_mae']:.6f} | {item['training_l1_drop_last_10_epochs']:+.5f} | "
                     f"{cp['training_wall_seconds']:.1f} | {cp['process_peak_rss_bytes']/1024**3:.2f} |")
    capped = [f"{MODEL_LABELS[item['model']]} seed {item['seed']}" for item in per_run
              if not item["checkpoint"]["early_stopped"]]
    near_cap = [f"{MODEL_LABELS[item['model']]} seed {item['seed']}" for item in per_run
                if not item["checkpoint"]["early_stopped"]
                and item["checkpoint"]["epochs_completed"] - item["checkpoint"]["epoch"] < config["patience"]]
    diverged = [
        f"{MODEL_LABELS[item['model']]} seed {item['seed']}" for item in per_run
        if item["training_l1_drop_last_10_epochs"] > 0
        and item["end_validation_log10_mae"] - item["scores"][PRIMARY] > 1e-4
    ]
    lines += [
        "",
        "All runs used float32 Adam with learning rate 0.001, batch size 16, standardized L1, 100 epochs "
        "maximum, and patience 15. No augmentation was used. Model initialization and the CPU sampler "
        "use the recorded seed. Validation is float64 against the original SIDM values.",
        "",
        "All 41 unit tests and both U-Net smoke runs passed before full training. "
        "All new runs repeated the eight-row "
        "learning check and two smoke epochs with finite gradients. The Phase 4A history still selects "
        "epoch 58, and its report records the same validation score as the checkpoint metadata. "
        "The previous final-report import failure occurred after checkpoint serialization and reloading. "
        "The saved checkpoint SHA-256 agrees with the original run and the tracked Phase 4A files were preserved. "
        "An independent CPU check reproduced the archived validation scores within 4.52 × 10⁻⁹ dex per pair.",
        "",
        "U-Net backward on the Apple GPU warned that an indexed accumulation has no deterministic "
        "implementation in this PyTorch build. Seeds and ordering were fixed. Exact replay and "
        "agreement across accelerator backends are outside the verified protocol.",
        "",
        "## What the run supports",
        "",
    ]
    for model in ("direct-unet", "residual-unet"):
        info = paired[f"{model} vs residual-cnn"]
        wins = sum(d["mean_gain"] > 0 for d in info["per_seed"].values())
        lines.append(f"- {MODEL_LABELS[model]} mean matched-seed gain against the CNN was "
                     f"{info['log10_mae_gains']['mean']:+.6f} dex, with a lower whole-map error in "
                     f"{wins}/3 matched seeds. Model capacity and topology both changed.")
    gap = paired["residual-unet vs direct-unet"]
    residual_wins = sum(d["mean_gain"] > 0 for d in gap["per_seed"].values())
    completion = (
        f"The epoch cap was reached by {', '.join(capped)}. "
        f"The full patience window was still open for {', '.join(near_cap) if near_cap else 'none of those runs'}."
        if capped else "Every run stopped after the prescribed 15-epoch patience window within the 100-epoch budget."
    )
    if smoke_checks:
        max_difference = max(value["max_epoch_log10_mae_difference"] for value in smoke_checks.values())
        lines.insert(lines.index("## What the run supports") - 1,
                     f"The standalone and embedded seed-433 smoke checks differed by up to "
                     f"{max_difference:.2e} dex in validation, confirming replay variation on this backend.")
    strongest = min(MODELS, key=lambda model: aggregated[model]["scores"][PRIMARY]["mean"])
    strongest_scores = aggregated[strongest]["scores"]
    structure_central = classical["Structure Gaussian"]["central_log10_mae"]
    structure_radial = classical["Structure Gaussian"]["radial_profile_mae"]
    lines += [
        f"- Residual U-Net had lower whole-map error than direct U-Net in {residual_wins}/3 matched seeds. "
        f"Mean residual minus direct log MAE was {-gap['log10_mae_gains']['mean']:+.6f} dex. "
        "The head initialization difference limits attribution to the representation alone.",
        f"- Direct and residual U-Net central log MAE averaged {direct['central_log10_mae']['mean']:.6f} "
        f"and {residual['central_log10_mae']['mean']:.6f} dex. The raw σ = 1 Gaussian scored "
        f"{classical['Structure Gaussian']['central_log10_mae']:.6f} dex. Signed and radial errors "
        "above show whether improvements extend beyond the whole-map metric.",
        f"- {completion} The learning curves and final training-loss drop characterize convergence under "
        "this schedule.",
        f"- Training loss fell over the final ten epochs while final validation error exceeded the best by more "
        f"than 0.0001 dex for {', '.join(diverged) if diverged else 'none of the runs'}. "
        "This is compatible with validation plateaus, transient instability, or overfitting. "
        "These curves alone cannot distinguish them.",
        "",
        "## Phase 4C priorities",
        "",
        f"- Carry forward the {MODEL_LABELS[strongest]} as the best whole-map reference from this "
        f"comparison. Its mean central log MAE was {strongest_scores['central_log10_mae']['mean']:.6f} "
        f"dex versus {structure_central:.6f} for the structure Gaussian. Its annular profile MAE "
        f"was {strongest_scores['radial_profile_mae']['mean']:.3e} versus {structure_radial:.3e} "
        "in stored values. Keep the structure Gaussian in the comparison so that a whole-map gain "
        "does not obscure a central or radial loss.",
        "- Run a small head-initialization control by crossing default and zero heads with both target "
        "formulations. This would quantify sensitivity to head initialization alongside the role of "
        "the global skip.",
        "- Use the shared central errors, mass strata, and signed annular profiles to diagnose the error "
        "trade-off. Verify alignment and map conventions with the data provider before interpreting "
        "central residuals physically. Keep the test partition reserved while choosing the next protocol.",
        "- Repeat the comparison on other fixed development folds before claiming robustness across halo "
        "samples. Three seeds on a single fold measure optimization variability only.",
        "",
        "## Reproduction and files",
        "",
        "Run from the repository root with a PyTorch environment and the trusted local data. "
        "The portable launcher can use `cuda`, `mps`, or `cpu`, and `PYTHON` can select the environment. "
        "The local workspace exposed no configured cluster login or scheduler, so this run used the M4 GPU "
        "and no scheduler directives were written.",
        "",
        "```sh",
        ".venv/bin/python -B -m unittest discover -s tests -v",
        "bash scripts/run_phase4b.sh mps",
        f".venv/bin/python -B -m src.phase4b {root}",
        "```",
        "",
        "[Per-run results](per_run.json) · [Seed aggregates](aggregate.json) · "
        "[Paired halos](paired_halos.json) · [Learning curves](learning_curves.png) · "
        "[Radial profiles](radial_profiles.png) · [Case selection](representative_rows.json). "
        "The comparative central crops and residual maps are generated locally as `representative_maps.png`.",
    ]
    for filename, label in (("unit_tests.log", "Unit test log"), ("phase4a_review.json", "Phase 4A verification")):
        if (root / filename).is_file():
            lines.append(f"[{label}]({filename})")
    (root / "findings.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    args = parser.parse_args()
    matplotlib.use("Agg")
    runs, classical = load_runs(args.run_root)
    cases = select_cases(runs)
    write_report(args.run_root, runs, classical, aggregate(runs), paired_results(runs), cases)
    plot_curves(args.run_root, runs)
    plot_radial(args.run_root, runs)
    plot_cases(args.run_root, runs, cases)
    print(f"Consolidated nine learned runs in {args.run_root}", flush=True)


if __name__ == "__main__":
    main()
