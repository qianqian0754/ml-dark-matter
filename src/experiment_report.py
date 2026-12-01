"""Prepare and consolidate a compact experiment batch from its run records."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from src.experiment_index import METRICS, index_compact_run, summarize_configurations, write_csv
from src.experiment_spec import read_spec, run_settings, validate_spec

SCORES = ("log10_mae", "central_log10_mae", "radial_profile_mae")
LABELS = ("Whole-map log MAE (dex)", "Central log MAE (dex)", "Radial profile MAE (stored values)")


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(path, config, snapshot):
    spec = read_spec(config)
    path.mkdir(parents=True, exist_ok=False)
    (path / "logs").mkdir()
    (path / "metadata.json").write_text(json.dumps({
        "schema_version": 1, "spec": spec, "spec_sha256": file_sha256(config),
        "snapshot_sha256": file_sha256(snapshot) if snapshot else None,
    }, indent=2) + "\n")
    return len(spec["runs"])


def collect(path, metadata):
    spec = validate_spec(metadata["spec"])
    rows = []
    job_file = path / "logs" / "slurm_job_id"
    job = job_file.read_text().strip().split(";")[0] if job_file.is_file() else None
    for task, entry in enumerate(spec["runs"]):
        run_path = path / "runs" / entry["id"]
        record = run_path / "run.json"
        log = run_path / "execution.log"
        if not log.is_file() and job:
            log = path / "logs" / f"slurm-{job}_{task}.log"
        log_reference = str(log.relative_to(path)) if log.is_file() else ""
        if not record.is_file():
            rows.append({"run_id": entry["id"], "status": "missing", "execution_log": log_reference})
            continue
        result = json.loads(record.read_text())
        config = result["configuration"]
        if (config["run_id"], config["experiment_id"], config["spec_sha256"], config["snapshot_sha256"]) != (
            entry["id"], spec["experiment_id"], metadata["spec_sha256"], metadata["snapshot_sha256"]
        ):
            raise ValueError(f"Run provenance differs from the prepared batch: {record}")
        # Compact records produced before central weighting used plain L1.
        recorded_settings = {"central_loss_weight": 0.0} | config
        for key, value in run_settings(spec, entry["id"]).items():
            if key not in {"id", "head_init", "device"} and recorded_settings[key] != value:
                raise ValueError(f"Run {entry['id']} differs in {key}")
        archive = index_compact_run(run_path, path, result)
        archive.update(run_id=entry["id"], execution_log=log_reference)
        rows.append(archive)
    return rows


def matched_series(spec, rows):
    series = defaultdict(list)
    for row in rows:
        signature = tuple(row[k] for k in (
            "dataset_fingerprint", "split_id", "validation_fold", "dataset_scope", "device", "seed",
            "architecture", "head_initialization", "augmentation", "optimizer", "scheduler", "central_loss_weight",
            "batch_size", "learning_rate", "max_epochs", "patience", "software_versions",
        )) + (run_settings(spec, row["run_id"])["subset_seed"],)
        series[signature].append(row)
    return list(series.values())


def plot_radial_structure(plt, path, dest, rows):
    chart, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    reference = None
    for row in rows:
        record = json.loads((path / "runs" / row["run_id"] / "run.json").read_text())
        config = record["configuration"]
        geometry, radial = config["radial_geometry"], record["radial"]
        edges = geometry["bin_edges_pixels"]
        radii = [(left + right) / 2 for left, right in zip(edges[:-1], edges[1:], strict=True)]
        target = radial["target"]["mean"]
        signature = (config["dataset"], config["validation_row_indices"], geometry, target)
        if reference is None:
            reference = signature
            axes[0].plot(radii, target, "k--", label="SIDM target")
        elif signature != reference:
            raise ValueError("Radial comparison requires identical validation targets and geometry")
        [curve] = axes[0].plot(radii, radial["prediction"]["mean"], label=row["run_id"])
        axes[1].plot(radii, radial["absolute_error"]["mean"], color=curve.get_color())
    axes[0].set(yscale="log", ylabel="Mean annular profile (stored values)")
    axes[1].set(ylabel="Annular profile MAE (stored values)")
    for ax in axes:
        ax.set_xlabel("Array-centered radius (pixels)")
    axes[0].legend(fontsize=8)
    chart.savefig(dest / "radial_structure.png", dpi=150)
    plt.close(chart)


def figures(path, spec, rows):
    if not spec.get("figures") or not rows:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dest = path / "figures"
    dest.mkdir(exist_ok=True)
    if "learning_curve" in spec["figures"]:
        chart, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
        series = matched_series(spec, rows)
        for index, members in enumerate(series, 1):
            ordered = sorted(members, key=lambda row: row["training_halos"])
            for ax, metric, label in zip(axes, SCORES, LABELS):
                ax.plot([r["training_halos"] for r in ordered], [r[metric] for r in ordered],
                        "o-", label=f"Series {index} ({', '.join(r['run_id'] for r in ordered)})")
                ax.set(xlabel="Independent training halos", ylabel=label)
        if len(series) > 1:
            axes[0].legend(fontsize=6)
        chart.suptitle("Validation accuracy and structural fidelity")
        chart.savefig(dest / "learning_curve.png", dpi=150)
        plt.close(chart)
    if "training_dynamics" in spec["figures"]:
        chart, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
        for row in rows:
            history = json.loads((path / "runs" / row["run_id"] / "history.json").read_text())[1:]
            steps = [epoch["optimizer_updates"] for epoch in history]
            [curve] = axes[0].plot(steps, [e["validation_log10_mae"] for e in history], label=row["run_id"])
            best = next(e for e in history if e["epoch"] == row["best_epoch"])
            axes[0].scatter(best["optimizer_updates"], best["validation_log10_mae"], color=curve.get_color(), s=15)
            samples = [e for e in history if "epoch_end_training_log10_mae" in e]
            axes[1].plot([e["optimizer_updates"] for e in samples],
                         [e["epoch_end_training_log10_mae"] for e in samples],
                         ".-", color=curve.get_color(), label=row["run_id"])
        for ax, label in zip(axes, ("Validation log MAE (dex)", "Epoch-end training log MAE (dex)")):
            ax.set(xlabel="Optimizer updates", ylabel=label)
        axes[0].legend(fontsize=8)
        chart.savefig(dest / "training_dynamics.png", dpi=150)
        plt.close(chart)
    if "radial_structure" in spec["figures"]:
        plot_radial_structure(plt, path, dest, rows)


def reference_comparison(spec, completed):
    ref = next((row for row in completed if row["run_id"] == spec["reference_run"]), None)
    if ref is None:
        return []
    fixed = ("dataset_fingerprint", "split_id", "validation_fold", "device", "seed", "architecture",
             "head_initialization", "augmentation", "training_halos", "preprocessing_fingerprint",
             "optimizer", "learning_rate", "batch_size", "max_epochs", "patience")
    lines = [f"Changes relative to {ref['run_id']} (run minus control)", "",
             "| Run | Δ whole-map log MAE (dex) | Δ central log MAE (dex) | Δ radial MAE (stored values) |",
             "| --- | ---: | ---: | ---: |"]
    for row in completed:
        if row is ref:
            continue
        if any(row[key] != ref[key] for key in fixed):
            raise ValueError(f"Run {row['run_id']} differs from the reference on a fixed setting")
        deltas = " | ".join(f"{row[key] - ref[key]:+.6g}" for key in SCORES)
        lines.append(f"| {row['run_id']} | {deltas} |")
    return lines + [""]


def consolidate(path):
    metadata = json.loads((path / "metadata.json").read_text())
    spec = metadata["spec"]
    records = collect(path, metadata)
    completed = [row for row in records if row["status"] == "complete"]
    summaries = summarize_configurations(completed)
    fields = ("kind", "run_id", "status", "experiment_id", "configuration_id", "seed", "runs", "seeds",
              "architecture", "head_initialization", "parameter_count", "device", "validation_fold", "dataset_fingerprint",
              "split_id", "dataset_scope", "training_fraction", "training_halos", "preprocessing_fingerprint",
              "augmentation", "scheduler", "central_loss_weight", "learning_rate", "batch_size", "max_epochs", "patience", "best_epoch",
              "actual_epochs", "optimizer_updates", "training_seconds", *METRICS,
              *(f"{metric}_sample_sd" for metric in METRICS), "execution_log")
    table = [{"kind": "run", **row} for row in records]
    for summary in summaries:
        if len(json.loads(summary["seeds"])) < 2:
            continue
        member = next(r for r in completed if r["configuration_id"] == summary["configuration_id"])
        table.append({
            **member, "kind": "seed_average", "run_id": "", "seed": "", "execution_log": "",
            **{key: "" for key in ("optimizer_updates", "training_seconds", "best_epoch", "actual_epochs")},
            "runs": summary["runs"], "seeds": summary["seeds"],
            **{metric: summary[f"{metric}_mean"] for metric in METRICS},
            **{f"{metric}_sample_sd": summary[f"{metric}_sample_sd"] for metric in METRICS},
        })
    write_csv(path / "results.csv", fields, [{key: row.get(key, "") for key in fields} for row in table])
    figures(path, spec, completed)

    all_done = len(completed) == len(records)
    lines = [f"# {spec['experiment_id']}", "", "## Research question", "", spec["question"], "",
             "## Design", "", spec["design"], "", "## Results", "",
             f"{len(completed)} of {len(records)} runs completed.", "",
             "| Run | Status | Fold / backend | Scheduler | Central weight | Training halos | Updates | Log MAE (dex) | Central log MAE (dex) | Radial MAE (stored) |",
             "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in records:
        scores = [f"{row[key]:.6g}" if isinstance(row.get(key), (int, float)) else "—" for key in SCORES]
        data = (str(row["run_id"]), row["status"], f"{row.get('validation_fold', '—')} / {row.get('device', '—')}",
                *(str(row.get(k, "—")) for k in ("scheduler", "central_loss_weight", "training_halos", "optimizer_updates")),
                *scores)
        lines.append("| " + " | ".join(data) + " |")
    figures_available = [f"[{name.replace('_', ' ').capitalize()}](figures/{name}.png)"
                         for name in spec.get("figures", []) if (path / "figures" / f"{name}.png").is_file()]
    links = ["[Complete results](results.csv)", "[Batch provenance](metadata.json)", *figures_available]
    lines += ["", " · ".join(links), "",
              "## Interpretation and limitations", "",
              "Lower errors are better. Central and radial diagnostics use provisional array-centered pixel geometry. "
              "Checkpoint selection uses unweighted whole-map validation log MAE. "
              "The training dynamics show the same unweighted metric on both partitions.", ""]
    if "reference_run" in spec:
        lines += ["The array-centered loss is exploratory. These runs use one seed and one validation fold. "
                  "Early stopping can give arms different update counts.", ""]
        lines += reference_comparison(spec, completed)
    if "learning_curve" in spec.get("figures", []):
        lines += ["Different training sizes can change optimizer exposure at a fixed epoch budget.", ""]
    for members in matched_series(spec, completed) if "reference_run" not in spec else []:
        if len(members) < 2:
            continue
        leaders = defaultdict(list)
        for key, label in zip(SCORES, LABELS):
            best = min(row[key] for row in members)
            ids = ", ".join(row["run_id"] for row in members if row[key] == best)
            leaders[ids].append(label.split(" (")[0].lower())
        comparisons = [f"- {ids} had the lowest {', '.join(metrics)}." for ids, metrics in leaders.items()]
        lines += [f"Matched runs {', '.join(row['run_id'] for row in members)}", "",
                  *comparisons, ""]
    lines += ["## Decision", "",
              spec["decision"] if all_done else "Review incomplete runs and their logs before drawing a comparative conclusion."]
    (path / "REPORT.md").write_text("\n".join(lines) + "\n")
    return len(completed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("prepare")
    init.add_argument("config", type=Path)
    init.add_argument("batch_dir", type=Path)
    init.add_argument("--snapshot", type=Path)
    report = sub.add_parser("consolidate")
    report.add_argument("batch_dir", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare(args.batch_dir, args.config, args.snapshot))
    else:
        print(f"Consolidated {consolidate(args.batch_dir)} completed run(s)")


if __name__ == "__main__":
    main()
