"""Fit and compare classical predictors on the frozen Fold 1 validation set."""

import argparse
import json
from pathlib import Path
import platform
from time import perf_counter

import matplotlib
import numpy as np

from src.audit_data import describe
from src.evaluate import DEFINITIONS, METRICS, PRIMARY, MapEvaluator, evaluate_validation, group_key, training_mass_boundaries
from src.preprocessing import checked_log10, load_frozen_manifest, partition_rows, require_training_rows, resolve_channels
from src.split_data import MASS_FIELD, load_audited_dataset

SIGMAS = (0, 0.5, 1, 1.5, 2, 3)
DOMAINS = ("raw", "log10")
TIE_TOLERANCE = 1e-12
EXPECTED_COUNTS = {"train": (543, 181), "validation": (135, 45), "test": (171, 57)}


def identity(image):
    return image


def gaussian_predictor(sigma, domain):
    if not np.isfinite(sigma) or sigma < 0 or domain not in DOMAINS:
        raise ValueError("Expected a finite nonnegative sigma and raw or log10 domain")
    if sigma == 0:
        return identity
    radius = int(4 * sigma + 0.5)
    offsets = np.arange(-radius, radius + 1)
    weights = np.exp(-0.5 * (offsets / sigma) ** 2)
    weights /= weights.sum()

    def smooth(image):
        values = checked_log10(image) if domain == "log10" else np.asarray(image, dtype=np.float64)
        for axis in (0, 1):
            # Half-sample reflection repeats the edge pixel, as in reflect boundary handling.
            rows = np.moveaxis(values, axis, 0)
            padded = np.pad(rows, ((radius, radius), (0, 0)), mode="symmetric")
            filtered = np.zeros_like(rows)
            for offset, weight in enumerate(weights):
                filtered += weight * padded[offset:offset + len(rows)]
            values = np.moveaxis(filtered, 0, axis)
        return np.power(10.0, values) if domain == "log10" else values

    return smooth


def fit_affine(maps, channels, training_rows):
    """OLS of log10(SIDM) on log10(CDM), merging centered moments per image."""
    require_training_rows(training_rows)
    cdm, sidm = channels
    count = 0
    mean_x = mean_y = sxx = sxy = 0.0
    for row in training_rows:
        index = row["row_index"]
        x = checked_log10(maps[index, cdm])
        y = checked_log10(maps[index, sidm])
        size = x.size
        x_mean, y_mean = float(x.mean()), float(y.mean())
        dx, dy = x_mean - mean_x, y_mean - mean_y
        merged = count + size
        cross_weight = count * size / merged
        centered_x = x - x_mean
        sxx += float(np.square(centered_x).sum()) + dx**2 * cross_weight
        sxy += float((centered_x * (y - y_mean)).sum()) + dx * dy * cross_weight
        mean_x += dx * size / merged
        mean_y += dy * size / merged
        count = merged
    if sxx <= 0:
        raise ValueError("Affine fitting requires variation in training CDM log pixels")
    slope = sxy / sxx
    return {"a": slope, "b": mean_y - slope * mean_x, "training_pixels": count}


def affine_predictor(a, b):
    def predict(image):
        return np.power(10.0, a * checked_log10(image) + b)
    return predict


def compare(maps, channels, partitions, shape):
    boundaries = training_mass_boundaries(partitions["train"])
    evaluator = MapEvaluator(shape)
    validation = partitions["validation"]
    # The shared evaluator checks every row before accessing any image.
    def run(predictor):
        started = perf_counter()
        result = evaluate_validation(maps, channels, validation, predictor, evaluator, boundaries)
        result["wall_seconds"] = perf_counter() - started
        return result

    b0 = run(identity)
    competitive = []
    best_score = np.inf
    candidate_details = []
    for sigma in SIGMAS:
        for domain in DOMAINS:
            result = run(gaussian_predictor(sigma, domain))
            candidate = {"domain": domain, "sigma_pixels": sigma, **result["summary"],
                         "evaluation_wall_seconds": result["wall_seconds"]}
            candidate_details.append(candidate)
            if sigma == 0 and result["summary"] != b0["summary"]:
                raise ValueError("Sigma zero did not reproduce identity")
            # Keep only candidates still within tolerance of the current minimum.
            score = candidate[PRIMARY]
            best_score = min(best_score, score)
            if score <= best_score + TIE_TOLERANCE:
                competitive.append((candidate, result))
            competitive = [(c, r) for c, r in competitive if c[PRIMARY] <= best_score + TIE_TOLERANCE]
    selected, b1 = min(competitive, key=lambda entry: (entry[0]["sigma_pixels"], DOMAINS.index(entry[0]["domain"])))
    started = perf_counter()
    affine = fit_affine(maps, channels, partitions["train"])
    affine["fit_wall_seconds"] = perf_counter() - started
    affine["objective"] = "OLS minimizing squared training log10 pixel error"
    b2 = run(affine_predictor(affine["a"], affine["b"]))
    methods = {"B0": b0, "B1": b1, "B2": b2}

    reference = {group_key(group): group for group in b0["groups"]}
    reference_rows = [row["row_index"] for row in b0["pairs"]]
    for result in methods.values():
        if [row["row_index"] for row in result["pairs"]] != reference_rows:
            raise ValueError("Validation coverage differs between methods")
        score = result["summary"][PRIMARY]
        base = b0["summary"][PRIMARY]
        result["summary"]["relative_reduction_vs_identity"] = (base - score) / base if base else None
        for group in result["groups"]:
            group["log10_mae_improvement_vs_identity"] = reference[group_key(group)][PRIMARY] - group[PRIMARY]
        result["summary"]["paired_group_improvement"] = describe(
            [group["log10_mae_improvement_vs_identity"] for group in result["groups"]]
        )
        result["summary"]["groups_improved_vs_identity"] = sum(
            group["log10_mae_improvement_vs_identity"] > 0 for group in result["groups"]
        )

    geometry = {
        "center_yx": list(evaluator.center), "bin_edges_pixels": evaluator.edges.tolist(),
        "pixels_per_annulus": evaluator.counts.tolist(), "provisional": True,
    }
    return methods, candidate_details, selected, affine, boundaries, geometry


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/bahamas_matched.pkl"))
    parser.add_argument("--manifest", type=Path, default=Path("outputs/splits/z0_manifest.json"))
    parser.add_argument("--preprocessing", type=Path, default=Path("outputs/preprocessing/z0_fold1.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/baselines"))
    args = parser.parse_args()
    started = perf_counter()
    meta, maps, dataset = load_audited_dataset(args.dataset)
    manifest, digest = load_frozen_manifest(args.manifest, dataset["sha256"])
    partitions = partition_rows(manifest["rows"], 1)
    counts = {name: (len(rows), len({group_key(row) for row in rows})) for name, rows in partitions.items()}
    if counts != EXPECTED_COUNTS:
        raise ValueError(f"Unexpected frozen partition counts: {counts}")
    prep = json.loads(args.preprocessing.read_text(encoding="utf-8"))
    if (prep["split_id"] != manifest["split_id"] or prep["validation_fold"] != 1
            or prep["dataset"]["sha256"] != dataset["sha256"] or prep["manifest_sha256"] != digest
            or "training_targets" not in prep["verification"]):
        raise ValueError("Expected the extended Fold 1 preprocessing record for this dataset and split")
    methods, candidates, selected, affine, boundaries, geometry = compare(
        maps, resolve_channels(meta), partitions, maps.shape[2:]
    )
    summaries = {key: {**value["summary"], "evaluation_wall_seconds": value["wall_seconds"]}
                 for key, value in methods.items()}
    config = {
        "dataset": dataset, "split_id": manifest["split_id"], "manifest_sha256": digest,
        "validation_fold": 1, "validation_row_indices": [r["row_index"] for r in partitions["validation"]],
        "partition_counts": {key: {"pairs": n, "groups": g} for key, (n, g) in counts.items()},
        "preprocessing": prep, "metric_dtype": "float64",
        "metric_definitions": DEFINITIONS,
        "aggregation": "Arithmetic mean of per-image metrics within (redshift, match_id), then across groups. "
        "Pooled RMSE instead takes sqrt of total squared pixel error / total pixels.",
        "radial_aggregation": "Mean of projections per halo, then mean and P25–P75 across halos per annulus.",
        "mass_field": MASS_FIELD, "training_group_mass_quartile_boundaries": boundaries,
        "mass_bin_rule": "Lower-inclusive, upper-exclusive at internal boundaries, open tails",
        "geometry": geometry, "gaussian": {
            "domains": DOMAINS, "sigmas_pixels": SIGMAS, "boundary": "reflect (half-sample symmetric)",
            "kernel": "Normalized separable discrete Gaussian, radius floor(4*sigma + 0.5)",
            "selection": f"Within {TIE_TOLERANCE:g} dex of minimum validation log10 MAE, prefer smallest "
                         "sigma, then raw domain.",
            "selected": {key: selected[key] for key in ("domain", "sigma_pixels")},
        },
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "matplotlib": matplotlib.__version__},
        "load_fit_and_evaluate_wall_seconds": perf_counter() - started,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir
    write_json(output / "configuration.json", config)
    write_json(output / "comparison.json", summaries)
    write_json(output / "gaussian_candidates.json", candidates)
    write_json(output / "affine_coefficients.json", affine)
    for key, filename in (
        ("pairs", "pair_metrics.json"), ("groups", "group_metrics.json"),
        ("mass", "mass_strata.json"), ("radial", "radial_diagnostics.json"),
    ):
        write_json(output / filename, {method: result[key] for method, result in methods.items()})
    write_findings(output, methods, summaries, candidates, selected, affine, config)
    print(f"Scored {len(partitions['validation'])} Fold 1 pairs for each method. Wrote results to {output}.")


def write_findings(output, methods, summaries, candidates, selected, affine, config):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter

    colors = {"B0": "#456581", "B1": "#b75c33", "B2": "#2a806f"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    edges = np.array(config["geometry"]["bin_edges_pixels"])
    radius = (edges[:-1] + edges[1:]) / 2
    for method, result in methods.items():
        radial = result["radial"]
        color = colors[method]
        axes[0].plot(radius, radial["prediction"]["mean"], color=color, label=method)
        signed = radial["signed_error"]
        axes[1].plot(radius, signed["mean"], color=color, label=method)
        axes[1].fill_between(radius, signed["p25"], signed["p75"], color=color, alpha=0.12)
    axes[0].plot(radius, methods["B0"]["radial"]["target"]["mean"], "k--", label="SIDM0.1 target")
    axes[0].set(yscale="log", ylabel="Mean annular value (stored values)")
    axes[1].axhline(0, color="0.5", linewidth=1)
    axes[1].set_ylabel("Prediction minus target (stored values)")
    for ax in axes:
        ax.set_xlabel("Radius from array center (pixels)")
        ax.legend(frameon=False)
    fig.suptitle("Validation radial profiles and interquartile bands for signed errors")
    fig.savefig(output / "radial_profiles.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), layout="constrained")
    for method in ("B1", "B2"):
        deltas = sorted(g["log10_mae_improvement_vs_identity"] for g in methods[method]["groups"])
        axes[0].step(deltas, np.arange(1, len(deltas) + 1) / len(deltas),
                     where="post", color=colors[method], label=method)
    axes[0].axvline(0, color="0.5", linewidth=1)
    axes[0].set(xlabel="Paired improvement over B0 (dex)", ylabel="Fraction of validation halos")
    axes[0].xaxis.set_major_locator(MaxNLocator(nbins=5))
    axes[0].xaxis.set_major_formatter(StrMethodFormatter("{x:.3f}"))
    for method, result in methods.items():
        values = [entry["scores"][PRIMARY] if entry["scores"] else np.nan for entry in result["mass"]]
        axes[1].plot(range(1, 5), values, marker="o", color=colors[method], label=method)
    axes[1].set(xlabel="Training-defined mass quartile", ylabel="Group-averaged log₁₀ MAE (dex)",
                xticks=range(1, 5))
    for ax in axes:
        ax.legend(frameon=False)
        ax.grid(alpha=0.2)
    fig.savefig(output / "group_comparison.png", dpi=150)
    plt.close(fig)

    lines = [
        "# Fold 1 classical baseline comparison",
        "",
        "All methods used the same 135 validation pairs in 45 halo groups. The fit and numerical "
        "verification used training rows. This comparison is for development and method selection.",
        "",
        "| Method | Log₁₀ MAE (dex) | Mean log₁₀ RMSE (dex) | Raw MAE | Mean raw RMSE | "
        "Signed bias | Annular profile MAE | Central log₁₀ MAE (dex) | Central signed error | Reduction vs B0 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, summary in summaries.items():
        reduction = summary["relative_reduction_vs_identity"]
        values = " | ".join(f"{summary[key]:.6g}" for key in METRICS)
        lines.append(f"| {method} | {values} | {reduction:.2%} |")
    lines += [
        "",
        "Metrics use the original stored targets in float64. Signs are prediction minus target. "
        "The primary score is the mean of per-image log₁₀ MAE over projections per halo and then across halos. "
        "The RMSE columns average per-image roots in the same order. For comparison, pooled log₁₀ RMSE "
        "for B0, B1, and B2 is " +
        ", ".join(f"{s['pooled_log10_rmse']:.6g}" for s in summaries.values()) +
        " dex. Central errors use the annulus at radius < 2 pixels.",
        "",
        "## Method selection",
        "",
        "- B0 copies the original CDM map. Both sigma-zero candidates reproduced B0 exactly.",
        f"- B1 selected {selected['domain']} space at σ = {selected['sigma_pixels']:g} pixels with "
        "half-sample reflection. Smoothing serves as a phenomenological baseline. "
        "The candidate file records all 12 runs and the configuration states the tie rule.",
        f"- B2 fit a = {affine['a']:.9g} and b = {affine['b']:.9g} on "
        f"{affine['training_pixels']:,} training pixels. It minimizes squared log error in training, "
        "while validation ranks methods by group-averaged log absolute error.",
        "",
        "## Paired changes and mass coverage",
        "",
        "| Method | Groups improved | Mean paired improvement (dex) | Median | P25–P75 | Validation seconds |",
        "| --- | ---: | ---: | ---: | --- | ---: |",
    ]
    for method, summary in summaries.items():
        stats = summary["paired_group_improvement"]
        lines.append(
            f"| {method} | {summary['groups_improved_vs_identity']} | {stats['mean']:.6g} | "
            f"{stats['median']:.6g} | {stats['p25']:.6g}–{stats['p75']:.6g} | "
            f"{summary['evaluation_wall_seconds']:.4f} |"
        )
    cutoffs = ", ".join(f"{value:.4f}" for value in config["training_group_mass_quartile_boundaries"])
    lines += [
        "",
        f"The training CDM mass cutoffs are {cutoffs} in the recorded log₁₀ mass field. "
        "The validation group counts and primary scores per stratum are below.",
        "",
        "| Quartile | Groups | B0 (dex) | B1 (dex) | B2 (dex) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for i in range(4):
        entries = [method["mass"][i] for method in methods.values()]
        scores = [f"{entry['scores'][PRIMARY]:.6f}" if entry["scores"] else "—" for entry in entries]
        lines.append(f"| {i + 1} | {entries[0]['groups']} | " + " | ".join(scores) + " |")

    best = min(summaries, key=lambda key: summaries[key][PRIMARY])
    lines += [
        "",
        "## Interpretation and limitations",
        "",
        f"- {best} had the lowest primary error on this validation fold. The selected Gaussian width "
        f"was {'at the upper edge of' if selected['sigma_pixels'] == max(SIGMAS) else 'within'} "
        "the prespecified grid. These validation comparisons support method selection.",
        f"- B1 central log₁₀ MAE was {summaries['B1']['central_log10_mae']:.4f} dex "
        f"(B0 {summaries['B0']['central_log10_mae']:.4f} dex). Its central signed error was "
        f"{summaries['B1']['central_signed_annular_error']:.3e} in stored values. Whole-map and "
        "central-region errors describe different aspects of the prediction.",
        "- Radial diagnostics use the provisional array midpoint and 2-pixel annuli below 50 pixels. "
        "The simulation normalization, units, pixel scale, and alignment remain unresolved. "
        "Stored-value errors and annular means support comparison on this grid.",
        "- The protocol covers z = 0 and the frozen Fold 1 validation set. Test targets were held out.",
        "",
        "[Radial profiles](radial_profiles.png) · [Paired changes and mass coverage](group_comparison.png) · "
        "[Configuration](configuration.json) · [All smoothing candidates](gaussian_candidates.json)",
    ]
    (output / "findings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
