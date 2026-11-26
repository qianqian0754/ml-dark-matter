"""Write validation analysis and figures for the Phase 4A run."""

import numpy as np

from src.audit_data import describe
from src.baselines import gaussian_predictor, write_json
from src.evaluate import METRICS, PRIMARY, group_key

COLORS = {
    "Identity": "#536b82", "Accuracy Gaussian": "#bf5934", "Structure Gaussian": "#9c7a2f",
    "Affine": "#766b91", "Residual CNN": "#16806d",
}


def compare_results(methods, model_name="Residual CNN"):
    """Match halo scores by key and retain the direction of each paired difference."""
    cnn = methods[model_name]
    indices = [row["row_index"] for row in cnn["pairs"]]
    paired = {}
    summaries = {}
    for method, result in methods.items():
        if [row["row_index"] for row in result["pairs"]] != indices:
            raise ValueError(f"Validation coverage differs from CNN for {method}")
        summaries[method] = dict(result["summary"])
        if method == model_name:
            continue
        groups = {group_key(row): row for row in result["groups"]}
        entries = [
            {
                "redshift": row["redshift"], "match_id": row["match_id"], "row_indices": row["row_indices"],
                "log10_M200_cdm": row["log10_M200_cdm"], "mass_quartile": row["mass_quartile"],
                **{metric: groups[group_key(row)][metric] - row[metric] for metric in METRICS},
            }
            for row in cnn["groups"]
        ]
        deltas = [row[PRIMARY] for row in entries]
        paired[method] = {
            "groups": entries, "log10_mae_delta": describe(deltas),
            "groups_improved": sum(delta > 0 for delta in deltas),
            "relative_log10_mae_reduction": float(np.mean(deltas)) / result["summary"][PRIMARY],
        }
    return summaries, paired


def select_examples(cnn_pairs, gaussian_pairs):
    reference = {row["row_index"]: row for row in gaussian_pairs}
    entries = [
        {**row, "log10_mae_improvement_vs_accuracy_gaussian": reference[row["row_index"]][PRIMARY] - row[PRIMARY]}
        for row in cnn_pairs
    ]
    median = np.median([row[PRIMARY] for row in entries])
    used = set()
    selections = []
    for label, ordered in (
        ("Largest gain vs accuracy Gaussian", sorted(entries, key=lambda row: -row["log10_mae_improvement_vs_accuracy_gaussian"])),
        ("Lowest gain vs accuracy Gaussian", sorted(entries, key=lambda row: row["log10_mae_improvement_vs_accuracy_gaussian"])),
        ("Highest central log MAE", sorted(entries, key=lambda row: -row["central_log10_mae"])),
        ("Near median whole-map error", sorted(entries, key=lambda row: abs(row[PRIMARY] - median))),
    ):
        example = next(row for row in ordered if group_key(row) not in used)
        used.add(group_key(example))
        selections.append({"selection": label, **example})
    return selections


def plot_examples(run, examples, gaussian_spec, maps, channels, predict, model_name):
    import matplotlib.pyplot as plt

    cdm, sidm = channels
    raw = [maps[row["row_index"], cdm] for row in examples]
    targets = [maps[row["row_index"], sidm] for row in examples]
    smooth = gaussian_predictor(gaussian_spec["sigma_pixels"], gaussian_spec["domain"])
    cnn = predict(raw)
    values = np.log10(np.array([raw, targets, [smooth(x) for x in raw], cnn]))
    errors = values[-1] - values[1]
    lo, hi = np.percentile(values, [1, 99])
    limit = max(np.percentile(np.abs(errors), 99), 1e-12)
    fig, axes = plt.subplots(len(examples), 5, figsize=(11, 8.2), layout="constrained")
    for i, example in enumerate(examples):
        for j, channel in enumerate(values[:, i]):
            map_image = axes[i, j].imshow(channel, cmap="viridis", vmin=lo, vmax=hi)
        error_image = axes[i, -1].imshow(errors[i], cmap="coolwarm", vmin=-limit, vmax=limit)
        axes[i, 0].set_ylabel(f"{example['selection']}\nRow {example['row_index']} · p{example['projection']}\n"
                             f"Map {example[PRIMARY]:.3f} · center {example['central_log10_mae']:.3f} dex",
                             rotation=0, ha="right", va="center")
    for ax, title in zip(axes[0], ("CDM", "SIDM0.1", "Accuracy\nGaussian", model_name, "Model − target")):
        ax.set_title(title)
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
    fig.colorbar(map_image, ax=axes[:, :4], shrink=0.68, label="log₁₀ stored value", extend="both")
    fig.colorbar(error_image, ax=axes[:, -1], shrink=0.68, label="Log difference (dex)", extend="both")
    fig.savefig(run / "validation_examples.png", dpi=150)
    plt.close(fig)


def plot_diagnostics(run, methods, history, config, metadata, verification, model_name):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    scale = config["preprocessing"]["std"]
    axes[0].plot([r["epoch"] for r in history[1:]],
                 [r["training_standardized_l1"] * scale for r in history[1:]], label="Training L1 × std")
    axes[0].plot([r["epoch"] for r in history], [r["validation_log10_mae"] for r in history],
                 label="Validation halo-averaged log₁₀ MAE")
    axes[0].axvline(metadata["epoch"], color="0.5", ls="--", label="Selected epoch")
    axes[0].set(xlabel="Epoch", ylabel="Error (dex)")
    axes[1].plot([r["update"] for r in verification["overfit_history"]],
                 [r["standardized_l1"] for r in verification["overfit_history"]])
    axes[1].set(xlabel="Adam update", ylabel="Standardized target L1", title="Eight training pairs")
    axes[0].legend(frameon=False)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.savefig(run / "learning_curves.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    edges = np.asarray(config["radial_geometry"]["bin_edges_pixels"])
    radius = (edges[1:] + edges[:-1]) / 2
    for method, result in methods.items():
        radial = result["radial"]
        axes[0].plot(radius, radial["prediction"]["mean"], label=method, color=COLORS.get(method, COLORS["Residual CNN"]))
        signed = radial["signed_error"]
        axes[1].plot(radius, signed["mean"], color=COLORS.get(method, COLORS["Residual CNN"]))
        if method == model_name:
            axes[1].fill_between(radius, signed["p25"], signed["p75"], color=COLORS.get(method, COLORS["Residual CNN"]), alpha=0.18,
                                 label="Model halo IQR")
    axes[0].plot(radius, methods[model_name]["radial"]["target"]["mean"], "k--", label="SIDM0.1")
    axes[0].set(yscale="log", ylabel="Mean annular value (stored values)")
    axes[1].set_ylabel("Prediction minus target (stored values)")
    axes[1].axhline(0, color="0.5", lw=1)
    for ax in axes:
        ax.set_xlabel("Radius from array center (pixels)")
        ax.legend(frameon=False)
    fig.savefig(run / "radial_profiles.png", dpi=150)
    plt.close(fig)


def write_report(run, methods, history, config, metadata, verification, maps, channels, predict):
    import matplotlib
    matplotlib.use("Agg")

    model_name = next(reversed(methods))
    summaries, paired = compare_results(methods, model_name)
    examples = select_examples(methods[model_name]["pairs"], methods["Accuracy Gaussian"]["pairs"])
    write_json(run / "comparison.json", summaries)
    write_json(run / "paired_improvements.json", paired)
    write_json(run / "validation_examples.json", examples)
    for key, filename in (("pairs", "pair_metrics.json"), ("groups", "group_metrics.json"),
                          ("mass", "mass_strata.json"), ("radial", "radial_diagnostics.json")):
        write_json(run / filename, {name: result[key] for name, result in methods.items()})
    gaussian = config["gaussian_references"]["Accuracy Gaussian"]
    plot_examples(run, examples, gaussian, maps, channels, predict, model_name)
    plot_diagnostics(run, methods, history, config, metadata, verification, model_name)

    cnn = summaries[model_name]
    lines = [
        f"# Phase {config.get('phase', '4A')} {model_name} · Fold 1 validation",
        "",
        "All methods scored the same 135 pairs in 45 halo groups. Training used 543 pairs in 181 groups. "
        "The 171 pairs in the held-out partition were reserved.",
        "",
        f"The accuracy Gaussian is {gaussian['domain']} space at σ = {gaussian['sigma_pixels']:g} pixels. "
        "The structure Gaussian is raw space at σ = 1 pixel. The extended search used only the four "
        "prespecified additions to the original grid.",
        "",
        "| Method | Log MAE (dex) | Log RMSE (dex) | Raw MAE | Raw RMSE | Signed bias | "
        "Radial profile MAE | Central log MAE (dex) | Central signed error |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, summary in summaries.items():
        lines.append(f"| {method} | " + " | ".join(f"{summary[key]:.6g}" for key in METRICS) + " |")
    lines += [
        "",
        "Scores are averaged over projections within halo then across halos. RMSE averages per-image "
        "roots. Pooled pixel RMSE is available in the comparison JSON. Signed errors use prediction "
        "minus target. Central scores use radius < 2 pixels.",
        "",
        "## Paired validation results",
        "",
        "| Reference | Model relative log MAE reduction | Halos improved | Median gain (dex) | Gain IQR (dex) |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for method, info in paired.items():
        delta = info["log10_mae_delta"]
        lines.append(f"| {method} | {info['relative_log10_mae_reduction']:.2%} | "
                     f"{info['groups_improved']}/45 | {delta['median']:.5f} | {delta['p25']:.5f} to {delta['p75']:.5f} |")
    lines += [
        "",
        "| Training-defined mass quartile | Validation halos | Identity | Accuracy Gaussian | "
        f"Structure Gaussian | Affine | {model_name} |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for i in range(4):
        entries = [value["mass"][i] for value in methods.values()]
        scores = " | ".join(f"{e['scores'][PRIMARY]:.6f}" if e["scores"] else "—" for e in entries)
        lines.append(f"| {i + 1} | {entries[0]['groups']} | {scores} |")
    first = verification["overfit_history"][0]["standardized_l1"]
    last = verification["overfit_history"][-1]["standardized_l1"]
    lines += [
        "",
        "## Training and checks",
        "",
        f"- {config['model']['parameters']:,} parameters and an {config['model']['receptive_field']} × "
        f"{config['model']['receptive_field']} pixel theoretical receptive field. Adam used seed {config['seed']}, "
        f"batch size {config['batch_size']}, and learning rate {config['learning_rate']}.",
        f"- The eight-example check decreased standardized L1 from {first:.6f} to {last:.6f}. "
        f"The two smoke epochs completed with finite gradients. Scaled standardized L1 and shared log MAE "
        f"agreed within {verification['standardized_l1_agreement']['absolute_difference']:.2e} dex on eight training pairs.",
        f"- Selected epoch {metadata['epoch']} after {metadata['epochs_completed']} epochs. The reloaded checkpoint "
        f"reproduced {metadata['reloaded_log10_mae']:.8f} dex on the full validation set.",
        f"- Device {config['device']} with PyTorch {config['software']['torch']}. Training and validation took "
        f"{metadata['training_wall_seconds']:.1f} s. Process peak RSS was "
        f"{metadata['process_peak_rss_bytes'] / 1024**3:.2f} GiB. The configuration records versions and "
        "backend reproducibility limits.",
        "",
        "## Interpretation and limitations",
        "",
        f"The {model_name}'s whole-map log MAE was {cnn[PRIMARY]:.6f} dex, and its central log MAE "
        f"was {cnn['central_log10_mae']:.6f} dex. The accuracy Gaussian central error was "
        f"{summaries['Accuracy Gaussian']['central_log10_mae']:.6f} dex and the structure Gaussian central error "
        f"was {summaries['Structure Gaussian']['central_log10_mae']:.6f} dex. Its own central signed error was "
        f"{cnn['central_signed_annular_error']:.3e} in stored values. See the annular curves and the "
        "high-central-error example for the spatial pattern of these differences.",
        "",
        "The examples include the largest and smallest gains against the accuracy Gaussian, a high-central-error "
        "case, and a near-median case, using distinct halos. Pooled color limits apply only to the figures. "
        "The provisional radial geometry uses the array midpoint and pixel units. Simulation normalization, "
        "physical scaling, and map alignment remain unresolved. These results describe only this z = 0 "
        "validation fold and checkpoint selection.",
        "",
        "[Learning curves](learning_curves.png) · [Radial profiles](radial_profiles.png) · "
        "[Validation examples](validation_examples.png) · [Gaussian references](gaussian_references.json)",
        "",
        "Reproduce from the repository root with `.venv/bin/python -B -m src.train --device "
        f"{config['device']} --model {config.get('architecture', 'residual-cnn')} --seed {config['seed']}`. The run creates a new timestamped directory.",
    ]
    if "mps_driver_bytes_at_checkpoint_evaluation" in metadata:
        lines.insert(lines.index("## Interpretation and limitations") - 1,
                     f"- MPS driver allocation after checkpoint evaluation was "
                     f"{metadata['mps_driver_bytes_at_checkpoint_evaluation'] / 1024**3:.2f} GiB.")
    (run / "findings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
