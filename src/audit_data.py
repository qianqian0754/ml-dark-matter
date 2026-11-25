"""Audit the trusted BAHAMAS pickle locally without modifying the dataset."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import pickle
import platform
from pathlib import Path

import matplotlib
import numpy as np

CHANNELS = ("CDM+baryons", "SIDM0.1+baryons", "SIDM0.3+baryons", "SIDM1+baryons")
MODELS = ("cdm", "sidm0.1", "sidm0.3", "sidm1")
PROJECTIONS = (0, 1, 2)
PAIR_FIELDS = (
    "match_id", "redshift", "projection", "log10_M200", "log10_M200_cdm",
    "fof_cdm", "idx_combined_cdm", "fof_sidm0.1", "idx_combined_sidm0.1",
    "sep_Mpc_h_sidm0.1",
)
ERRORS = ("mae", "rmse", "log10_mae", "log10_rmse")
PIXEL_COUNTS = ("nan", "inf", "zero", "negative")
BLOCK_ROWS = 64
PIXEL_SAMPLE = 256


def describe(values):
    """Summarize finite observations using population standard deviation."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    result = {"n": int(values.size)}
    if values.size:
        percentiles = (0, 5, 25, 50, 75, 95, 100)
        keys = ("min", "p05", "p25", "median", "p75", "p95", "max")
        result.update(zip(keys, np.percentile(values, percentiles).tolist()))
        result.update(mean=float(values.mean()), std=float(values.std()))
    return result


def check_schema(meta, maps):
    if not isinstance(maps, np.ndarray) or maps.shape != (3594, 4, 100, 100):
        raise ValueError("Expected a BAHAMAS ndarray with shape (3594, 4, 100, 100)")
    if maps.dtype != np.float64 or tuple(meta["channels"]) != CHANNELS:
        raise ValueError("Unexpected map dtype or channel definitions")
    mask = meta["mask"]
    if mask.shape != maps.shape[:2] or mask.dtype != np.bool_:
        raise ValueError("Expected a Boolean mask with one flag per map")
    for key, values in meta.items():
        if isinstance(values, np.ndarray) and values.shape != (len(maps),) and key != "mask":
            raise ValueError(f"Unexpected metadata shape for {key!r}: {values.shape}")
    if not np.isfinite(meta["redshift"]).all() or any(
        not isinstance(key, str) or not key.strip() for key in meta["match_id"]
    ):
        raise ValueError("Grouping requires finite redshifts and nonempty match IDs")
    fields = {}
    for channel, model in enumerate(MODELS):
        for prefix in ("fof", "idx_combined", "log10_M200", "sep_Mpc_h", "lensing_norm"):
            key = f"{prefix}_{model}"
            values = meta[key]
            is_present = values >= 0 if prefix in ("fof", "idx_combined") else np.isfinite(values)
            fields[key] = int(np.count_nonzero(is_present != mask[:, channel]))
    return {
        "metadata_fields": {
            key: {"shape": list(values.shape), "dtype": str(values.dtype)}
            if isinstance(values, np.ndarray) else {"value": values}
            for key, values in meta.items()
        },
        "n_models_mask_disagreements": int(np.count_nonzero(meta["n_models"] != mask.sum(axis=1))),
        "model_metadata_presence_disagreements": fields,
        "nonfinite_log10_M200_rows": int(np.count_nonzero(~np.isfinite(meta["log10_M200"]))),
        "unknown_projection_rows": int(np.count_nonzero(~np.isin(meta["projection"], PROJECTIONS))),
    }


def radial_geometry(shape):
    y, x = np.indices(shape)
    cy, cx = (np.asarray(shape) - 1) / 2
    distance = np.hypot(y - cy, x - cx)
    edges = np.arange(0, min(shape) / 2 + 1, 2)
    pixels = distance < edges[-1]
    bins = np.searchsorted(edges, distance[pixels], side="right") - 1
    return (float(cy), float(cx)), edges, pixels, bins, np.bincount(bins)


def audit_pixels(meta, maps, rng, geometry):
    mask = meta["mask"]
    cdm_channel, sidm_channel = (meta["channels"].index(name) for name in CHANNELS[:2])
    missing_not_nan = np.zeros(len(CHANNELS), dtype=int)
    present_all_nan = np.zeros(len(CHANNELS), dtype=int)
    totals = {name: dict.fromkeys(PIXEL_COUNTS, 0) for name in ("cdm", "sidm0.1")}
    rows, profiles, samples = [], {}, []
    metadata = {key: meta[key].tolist() for key in PAIR_FIELDS}
    _, _, radial_pixels, bins, bin_counts = geometry
    for start in range(0, len(maps), BLOCK_ROWS):
        stop = min(start + BLOCK_ROWS, len(maps))
        all_nan = np.isnan(maps[start:stop]).all(axis=(2, 3))
        missing_not_nan += (~all_nan & ~mask[start:stop]).sum(axis=0)
        present_all_nan += (all_nan & mask[start:stop]).sum(axis=0)
        for i in range(start, stop):
            row = {"row_index": i, **{key: values[i] for key, values in metadata.items()}}
            row.update(cdm_present=bool(mask[i, cdm_channel]), sidm_present=bool(mask[i, sidm_channel]))
            rows.append(row)
            if not (row["cdm_present"] and row["sidm_present"]):
                row["status"] = "excluded_mask"
                continue
            cdm, sidm = maps[i, cdm_channel], maps[i, sidm_channel]
            for name, image in (("cdm", cdm), ("sidm0.1", sidm)):
                flags = (np.isnan(image), np.isinf(image), image == 0, np.isfinite(image) & (image < 0))
                for label, flag in zip(PIXEL_COUNTS, flags):
                    count = int(np.count_nonzero(flag))
                    row[f"{name}_{label}_pixels"] = count
                    totals[name][label] += count
            if not (np.isfinite(cdm).all() and np.isfinite(sidm).all()):
                row["status"] = "excluded_nonfinite"
                continue

            row["status"] = "included"
            delta = sidm - cdm
            absolute = np.abs(delta)
            row.update(mae=float(absolute.mean()), rmse=float(np.sqrt(np.mean(delta**2))),
                       mean_signed_difference=float(delta.mean()))
            positive = (cdm > 0) & (sidm > 0)
            row["log10_pixels"] = int(np.count_nonzero(positive))
            if row["log10_pixels"]:
                log_delta = np.log10(sidm[positive]) - np.log10(cdm[positive])
                row.update(log10_mae=float(np.abs(log_delta).mean()),
                           log10_rmse=float(np.sqrt(np.mean(log_delta**2))))
            picks = rng.choice(cdm.size, PIXEL_SAMPLE, replace=False)
            samples.append(np.column_stack((cdm.flat[picks], sidm.flat[picks], delta.flat[picks])))
            profiles[i] = np.stack([
                np.bincount(bins, weights=image[radial_pixels]) / bin_counts
                for image in (cdm, sidm)
            ])

    integrity = {
        "mask_absent_maps": dict(zip(CHANNELS, (~mask).sum(axis=0).tolist())),
        "mask_absent_maps_not_all_nan": dict(zip(CHANNELS, missing_not_nan.tolist())),
        "mask_present_maps_all_nan": dict(zip(CHANNELS, present_all_nan.tolist())),
        "candidate_pixel_counts": totals,
        "row_status_counts": dict(Counter(row["status"] for row in rows)),
    }
    if not samples:
        raise ValueError("No mask-selected pairs have two finite maps")
    return rows, profiles, np.concatenate(samples), integrity


def column(rows, field):
    return np.array([row.get(field, np.nan) for row in rows], dtype=float)


def summarize_errors(rows):
    return {field: describe(column(rows, field)) for field in ERRORS}


def grouping_checks(rows):
    """Check identifier mappings on the masked pairs, before pixel exclusions."""
    by_group = defaultdict(list)
    for row in rows:
        by_group[row["redshift"], row["match_id"]].append(row)

    by_fof = defaultdict(set)
    by_index = defaultdict(list)
    snapshots = {field: defaultdict(set) for field in (
        "match_id", "match_id_suffix", "fof_cdm", "idx_combined_cdm", "fof_sidm0.1",
        "idx_combined_sidm0.1",
    )}
    suffix_count = 0
    for row in rows:
        z, match = row["redshift"], row["match_id"]
        by_fof[z, row["fof_cdm"]].add(match)
        by_index[row["idx_combined_cdm"]].append(row["row_index"])
        for field in snapshots.keys() - {"match_id_suffix"}:
            snapshots[field][row[field]].add(z)
        # This inspects the observed string pattern without assigning semantics.
        prefix, _, suffix = match.rpartition("_")
        if prefix == f"z{z:.3f}" and suffix.isdecimal():
            suffix_count += 1
            snapshots["match_id_suffix"][suffix].add(z)
    cross_snapshot = {}
    for field, lookup in snapshots.items():
        repeated = sorted(key for key, redshifts in lookup.items() if len(redshifts) > 1)
        cross_snapshot[field] = {
            "unique_values": len(lookup),
            "values_in_multiple_redshifts": len(repeated),
            "examples": [{"value": key, "redshifts": sorted(lookup[key])} for key in repeated[:3]],
        }

    return by_group, {
        "groups_with_exact_projections_0_1_2": sum(
            sorted(row["projection"] for row in members) == list(PROJECTIONS)
            for members in by_group.values()
        ),
        "duplicate_group_projection_rows": sum(
            len(members) - len({row["projection"] for row in members}) for members in by_group.values()
        ),
        "groups_with_multiple_cdm_fof": sum(
            len({row["fof_cdm"] for row in members}) > 1 for members in by_group.values()
        ),
        "snapshot_cdm_fof_keys_with_multiple_match_ids": sum(len(keys) > 1 for keys in by_fof.values()),
        "cdm_combined_index_values_used_by_multiple_rows": sum(len(ids) > 1 for ids in by_index.values()),
        "rows_with_redshift_prefix_and_numeric_suffix": suffix_count,
        "rows_with_suffix_equal_to_cdm_fof": sum(
            row["match_id"].rpartition("_")[2] == str(row["fof_cdm"]) for row in rows
        ),
        "within_group_varying_fields": {
            field: sum(len(set(column(members, field))) > 1 for members in by_group.values())
            for field in ("log10_M200", "log10_M200_cdm", "sep_Mpc_h_sidm0.1", "fof_sidm0.1")
        },
        "cross_snapshot_numeric_reuse": cross_snapshot,
    }


def summarize_groups(by_group, profiles):
    groups, means = [], []
    for (z, match), members in sorted(by_group.items()):
        included = [row for row in members if row["status"] == "included"]
        row = {
            "redshift": z, "match_id": match, "candidate_pairs": len(members),
            "included_pairs": len(included), "row_indices": " ".join(str(r["row_index"]) for r in members),
            "projections": " ".join(str(p) for p in sorted(r["projection"] for r in members)),
            "fof_cdm": " ".join(str(value) for value in sorted({r["fof_cdm"] for r in members})),
            "idx_combined_cdm": " ".join(str(r["idx_combined_cdm"]) for r in members),
        }
        for field in ("log10_M200", "log10_M200_cdm", "sep_Mpc_h_sidm0.1", *ERRORS,
                      "mean_signed_difference"):
            values = column(included, field)
            finite = values[np.isfinite(values)]
            if finite.size:
                row[field] = float(finite.mean())
        if included:
            means.append(np.mean([profiles[r["row_index"]] for r in included], axis=0))
        groups.append(row)
    return groups, np.stack(means)


def ranks(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


def spearman(rows, x, y):
    a, b = column(rows, x), column(rows, y)
    valid = np.isfinite(a) & np.isfinite(b)
    a, b = a[valid], b[valid]
    rho = None
    if a.size >= 2 and np.ptp(a) > 0 and np.ptp(b) > 0:
        rho = float(np.corrcoef(ranks(a), ranks(b))[0, 1])
    return {"n": int(a.size), "rho": rho}


def associations(rows):
    return {
        field: {metric: spearman(rows, field, metric) for metric in ERRORS}
        for field in ("log10_M200", "sep_Mpc_h_sidm0.1")
    }


def quartiles(values):
    values = values[np.isfinite(values)]
    return np.percentile(values, (25, 50, 75)).tolist()


def stratify(rows, field, bounds):
    strata = [[] for _ in range(4)]
    for row in rows:
        value = row.get(field, np.nan)
        if np.isfinite(value):
            strata[np.searchsorted(bounds, value, side="right")].append(row)
    return [
        {
            "bin": i + 1,
            "values": describe(column(members, field)),
            "errors": summarize_errors(members),
        }
        for i, members in enumerate(strata)
    ]


def select_examples(rows, redshifts, mass_bounds, rng):
    ordered = sorted(rows, key=lambda row: row["mae"])
    selected, used_groups = [], set()
    for label, quantile in (("Low", 0.05), ("Median", 0.50), ("High", 0.95)):
        target = round((len(ordered) - 1) * quantile)
        candidates = sorted(enumerate(ordered), key=lambda item: abs(item[0] - target))
        row = next(row for _, row in candidates if (row["redshift"], row["match_id"]) not in used_groups)
        selected.append({"selection": f"{label} MAE (p{quantile * 100:.0f})", **row})
        used_groups.add((row["redshift"], row["match_id"]))

    for i, z in enumerate(redshifts):
        candidates = [row for row in rows if row["redshift"] == z
                      and (z, row["match_id"]) not in used_groups]
        target = i % 4
        in_quartile = [
            row for row in candidates
            if np.searchsorted(mass_bounds, row["log10_M200"], side="right") == target
        ]
        row = (in_quartile or candidates)[rng.integers(len(in_quartile or candidates))]
        actual = np.searchsorted(mass_bounds, row["log10_M200"], side="right") + 1
        selected.append({"selection": f"Random, mass Q{actual}", **row})
        used_groups.add((z, row["match_id"]))
    return selected


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_figures(out, maps, examples, pixels, rows, groups, summary):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 10, "figure.dpi": 150})

    def save(fig, filename):
        fig.savefig(out / filename)
        plt.close(fig)

    images = []
    for example in examples:
        # Mask nonpositive pixels in the visualization. No floor or clipping in metrics.
        pair = maps[example["row_index"], :2]
        logged = np.full(pair.shape, np.nan)
        np.log10(pair, where=pair > 0, out=logged)
        images.append(logged)
    logs = np.stack(images)
    deltas = logs[:, 1] - logs[:, 0]
    low, high = np.nanpercentile(logs, (1, 99))
    limit = np.nanpercentile(np.abs(deltas), 99)
    fig, axes = plt.subplots(len(examples), 3, figsize=(8.5, 2.05 * len(examples)),
                             layout="constrained", squeeze=False)
    for number, (example, pair, delta) in enumerate(zip(examples, logs, deltas)):
        for ax, image in zip(axes[number, :2], pair):
            mass_image = ax.imshow(image, vmin=low, vmax=high, cmap="viridis")
        diff_image = axes[number, 2].imshow(delta, vmin=-limit, vmax=limit, cmap="coolwarm")
        for ax in axes[number]:
            ax.set(xticks=[], yticks=[])
        label = (f"{example['selection']}\n"
                 f"Row {example['row_index']} · z={example['redshift']:g}\n"
                 f"Projection {example['projection']} · log mass {example['log10_M200']:.2f}\n"
                 f"MAE {example['mae']:.2e}")
        axes[number, 0].set_ylabel(label, rotation=0, ha="right", va="center", labelpad=12)
    for ax, title in zip(axes[0], ("CDM", "SIDM0.1", "SIDM0.1 − CDM")):
        ax.set_title(title)
    fig.colorbar(mass_image, ax=axes[:, :2], label="log₁₀ stored value", extend="both", shrink=0.7)
    fig.colorbar(diff_image, ax=axes[:, 2], label="Log₁₀ difference (dex)", extend="both", shrink=0.7)
    fig.suptitle("Paired maps · log display with pooled percentile color limits")
    save(fig, "representative_pairs.png")

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), layout="constrained", sharey=True)
    delta = pixels[:, 2]
    threshold = max(np.percentile(np.abs(delta), 10), np.finfo(float).eps)
    for ax, values, label in zip(axes, (delta, np.abs(delta)),
                                 ("SIDM0.1 − CDM", "|SIDM0.1 − CDM|")):
        ordered = np.sort(values)
        probability = np.arange(1, len(values) + 1) / len(values)
        ax.plot(ordered, probability, color="#245c83")
        ax.set_xscale("symlog", linthresh=threshold)
        ax.set(xlabel=f"{label} (stored pixel values)", ylim=(0, 1.01))
        ax.grid(alpha=0.18)
    axes[0].set_ylabel("Cumulative fraction of sampled pixels")
    fig.suptitle(f"Pixel differences · {PIXEL_SAMPLE} uniformly sampled pixels per pair")
    save(fig, "pixel_differences.png")

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for ax, field, label, entries in (
        (axes[0, 0], "redshift", "Redshift · group means", groups),
        (axes[0, 1], "projection", "Projection label · pair values", rows),
    ):
        labels = sorted({row[field] for row in entries})
        ax.boxplot([column([r for r in entries if r[field] == value], "mae") for value in labels],
                   showfliers=False)
        ax.set(xticks=range(1, len(labels) + 1), xticklabels=[f"{v:g}" for v in labels], xlabel=label)
    for ax, field, label in (
        (axes[1, 0], "log10_M200", "log₁₀ M200 (stored metadata)"),
        (axes[1, 1], "sep_Mpc_h_sidm0.1", "SIDM0.1 match separation (metadata value)"),
    ):
        for z in sorted({r["redshift"] for r in groups}):
            members = [r for r in groups if r["redshift"] == z]
            ax.scatter(column(members, field), column(members, "mae"), s=10, alpha=0.55, label=f"z={z:g}")
        ax.set_xlabel(label)
    axes[1, 1].legend(frameon=False)
    for ax in axes.flat:
        ax.set_ylabel("Identity MAE (stored pixel values)")
        ax.set_yscale("log")
        ax.grid(axis="y", alpha=0.18)
    fig.suptitle("Identity error by redshift, projection, mass, and matching separation")
    save(fig, "error_coverage.png")

    radial = summary["radial_profiles"]
    radii = (np.array(radial["bin_edges_pixels"][1:]) + radial["bin_edges_pixels"][:-1]) / 2
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharex=True)
    for ax, key, label, color in (
        (axes[0], "cdm", "CDM", "#245c83"),
        (axes[0], "sidm0.1", "SIDM0.1", "#ba5836"),
        (axes[1], "signed_difference", "SIDM0.1 − CDM", "#514482"),
    ):
        stats = radial[key]
        ax.plot(radii, [s["median"] for s in stats], label=label, color=color)
        ax.fill_between(radii, [s["p25"] for s in stats], [s["p75"] for s in stats],
                        alpha=0.20, color=color)
    axes[0].set(yscale="log", ylabel="Annular mean (stored pixel values)")
    axes[1].axhline(0, color="0.5", lw=0.8)
    axes[1].set_ylabel("Annular mean difference (stored pixel values)")
    for ax in axes:
        ax.set_xlabel("Radius from array center (pixels)")
        ax.legend(frameon=False)
        ax.grid(alpha=0.18)
    fig.suptitle("Radial profiles · median and interquartile range across groups")
    save(fig, "radial_profiles.png")


def number(value):
    return "—" if value is None else f"{value:.4g}"


def write_report(path, summary):
    dataset = summary["dataset"]
    integrity = summary["integrity"]
    grouping = summary["grouping"]
    coverage = summary["coverage"]["by_redshift"]
    assoc = summary["associations"]["group_pooled"]
    status = integrity["row_status_counts"]
    redshift_table = [
        "| Redshift | Source rows | Mask-selected pairs | Finite pairs | Groups with finite pairs | "
        "Group log₁₀ M200 (min / median / max) | Median group MAE |",
        "| --- | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for entry in coverage:
        mass = entry["group_mass"]
        redshift_table.append(
            f"| {entry['redshift']:g} | {entry['source_rows']} | {entry['candidate_pairs']} | "
            f"{entry['included_pairs']} | {entry['included_groups']} | "
            f"{number(mass.get('min'))} / {number(mass.get('median'))} / {number(mass.get('max'))} | "
            f"{number(entry['group_errors']['mae'].get('median'))} |"
        )
    metrics_table = [
        "| Per-pair metric | N | Mean | Median | SD | P05 | P95 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for field, label in zip(ERRORS, ("MAE", "RMSE", "Log₁₀ MAE (dex)", "Log₁₀ RMSE (dex)")):
        stats = summary["pair_errors"][field]
        metrics_table.append(f"| {label} | " + " | ".join(
            number(stats.get(key)) for key in ("n", "mean", "median", "std", "p05", "p95")
        ) + " |")
    pixel_table = ["| Channel | NaN | Inf | Zero | Finite negative |",
                   "| --- | ---: | ---: | ---: | ---: |"]
    for channel, counts in integrity["candidate_pixel_counts"].items():
        pixel_table.append(f"| {channel} | " + " | ".join(str(counts[k]) for k in PIXEL_COUNTS) + " |")
    lineage_table = ["| Field | Distinct values | Values in multiple redshifts |",
                     "| --- | ---: | ---: |"]
    for field, check in grouping["cross_snapshot_numeric_reuse"].items():
        lineage_table.append(f"| `{field}` | {check['unique_values']} | {check['values_in_multiple_redshifts']} |")

    def median_range(stats):
        return f"{number(stats['median'])} [{number(stats['p05'])}, {number(stats['p95'])}]"

    signed = summary["pixel_distributions"]["signed_difference"]
    absolute = summary["pixel_distributions"]["absolute_difference"]
    projections = ", ".join(
        f"{p['projection']}: {p['pairs']} pairs, median MAE {number(p['pair_errors']['mae']['median'])}"
        for p in summary["coverage"]["by_projection"]
    )
    radial = summary["radial_profiles"]
    difference = radial["signed_difference"]
    best_covered = max(coverage, key=lambda entry: entry["included_groups"])
    log_coverage = summary["log10_coverage"]
    expected = summary["expected_counts"]
    reference_note = (
        "Both counts match the reference inspection."
        if expected["matches_reference"] else "The counts differ from the reference inspection."
    )
    lines = [
        "# BAHAMAS CDM–SIDM0.1 dataset audit",
        "",
        "## Verified observations",
        "",
        f"- Audited the trusted local pickle `{dataset['filename']}` "
        f"(SHA-256 `{dataset['sha256']}`). The array shape is `{tuple(dataset['shape'])}`, "
        f"the dtype is `{dataset['dtype']}`, and its in-memory payload is {dataset['array_gib']:.3f} GiB.",
        f"- Channels in order: {', '.join(dataset['channels'])}. The metadata labels the image quantity "
        f"as “{dataset['image_quantity']}”. Physical conventions require provider confirmation.",
        f"- The mask selects **{expected['observed_candidate_pairs']:,} pairs** in "
        f"**{expected['observed_groups']:,} within-snapshot groups**. "
        f"{reference_note}",
        f"- The CSV retains all original zero-based row indices. The mask excludes "
        f"{status.get('excluded_mask', 0):,} rows and nonfinite pixels exclude "
        f"{status.get('excluded_nonfinite', 0):,} more. "
        f"{status.get('included', 0):,} pairs enter stored-value metrics and profiles.",
        f"- The mask flags {sum(integrity['mask_absent_maps'].values())} map slots as absent. "
        f"{sum(integrity['mask_absent_maps_not_all_nan'].values())} absent slots contain any non-NaN pixels. "
        f"{sum(integrity['mask_present_maps_all_nan'].values())} present slots are entirely NaN. "
        f"There are {integrity['n_models_mask_disagreements']} mask/model-count disagreements and "
        f"{sum(integrity['model_metadata_presence_disagreements'].values())} "
        "model-specific metadata presence disagreements.",
        "",
        *pixel_table,
        "",
        "### Grouping and coverage",
        "",
        *redshift_table,
        "",
        f"- Exactly one each of projections 0, 1, and 2 appears in "
        f"{grouping['groups_with_exact_projections_0_1_2']:,} groups. There are "
        f"{grouping['duplicate_group_projection_rows']} duplicate group/projection rows.",
        f"- {grouping['groups_with_multiple_cdm_fof']} groups contain multiple `fof_cdm` values. "
        f"{grouping['snapshot_cdm_fof_keys_with_multiple_match_ids']} `(redshift, fof_cdm)` keys map to "
        f"multiple match IDs. {grouping['cdm_combined_index_values_used_by_multiple_rows']} "
        "`idx_combined_cdm` values occur on more than one masked pair row.",
        f"- {grouping['rows_with_redshift_prefix_and_numeric_suffix']:,} pair rows have a "
        f"redshift-prefixed match ID with a numeric suffix. In "
        f"{grouping['rows_with_suffix_equal_to_cdm_fof']:,} pair rows the suffix equals `fof_cdm`.",
        f"- Across projections, `log10_M200` varies in "
        f"{grouping['within_group_varying_fields']['log10_M200']} groups and SIDM0.1 separation varies in "
        f"{grouping['within_group_varying_fields']['sep_Mpc_h_sidm0.1']} groups. Group coverage uses "
        "the mean of the recorded projection metadata where applicable.",
        "",
        *lineage_table,
        "",
        "## Quantitative findings",
        "",
        "### Identity error and pixel differences",
        "",
        "Identity copies the CDM map. Signed difference is SIDM0.1 minus CDM. Stored-value metrics use "
        "all pixels of a finite pair. Log₁₀ metrics use pixels strictly positive in both maps, with no floor. "
        f"{log_coverage['pairs_full_overlap']:,} pairs have full log overlap, "
        f"{log_coverage['pairs_partial_overlap']:,} have partial overlap, and "
        f"{log_coverage['pairs_no_overlap']:,} have none. SD uses the population convention.",
        "",
        *metrics_table,
        "",
        f"The fixed-seed pixel sample contains {signed['n']:,} locations "
        f"({PIXEL_SAMPLE} per included pair, sampled without replacement). Signed and absolute differences "
        f"have medians [P05, P95] of {median_range(signed)} and {median_range(absolute)} in stored values. "
        f"The exact mean signed difference across included pairs is "
        f"{number(summary['pair_mean_signed_difference']['mean'])}. "
        "The [pixel difference figure](pixel_differences.png) shows both empirical distributions.",
        "",
        f"Projection coverage and pair MAE medians by label are {projections}. "
        f"Group-level pooled Spearman ρ with stored-value MAE is "
        f"{number(assoc['log10_M200']['mae']['rho'])} for mass and "
        f"{number(assoc['sep_Mpc_h_sidm0.1']['mae']['rho'])} for separation. With log₁₀ MAE, the "
        f"corresponding ρ values are {number(assoc['log10_M200']['log10_mae']['rho'])} and "
        f"{number(assoc['sep_Mpc_h_sidm0.1']['log10_mae']['rho'])}. "
        "See [error coverage](error_coverage.png) for the observed scatter and "
        "[the JSON](audit_summary.json) for quartile tables, all four errors, and within-redshift rank correlations.",
        "",
        "The [representative maps](representative_pairs.png) show pairs nearest the fifth, fiftieth, "
        "and ninety-fifth MAE percentiles by rank and seeded random representatives across redshift and mass ranges. "
        "The map colors share the pooled P01–P99 log₁₀ range. Difference colors share symmetric "
        "limits from P99 of absolute log₁₀ differences. Those limits apply only to the displayed colors.",
        "",
        "### Exploratory radial profiles",
        "",
        f"Annuli are 2 pixels wide, centered at array coordinate {tuple(radial['center_yx'])} "
        "for both maps. Radii below 50 pixels avoid truncation by the square boundary. "
        "First average stored values over pixels in each annulus, then average the available projections "
        "within each group. The plotted center and bands represent the median and interquartile range "
        "across groups. Differences are computed within groups before taking quantiles.",
        "",
        f"The median paired group difference is {number(difference[0]['median'])} in the 0–2 pixel "
        f"annulus, with an interquartile range of [{number(difference[0]['p25'])}, "
        f"{number(difference[0]['p75'])}]. The median is {number(difference[-1]['median'])} "
        "in the 48–50 pixel annulus. "
        "See [radial profiles](radial_profiles.png) for variation across all annuli. "
        "These are annular means of stored values.",
        "",
        "## Possible interpretations",
        "",
        "- The mass association changes sign between stored-value and log₁₀ MAE. The error scale can affect "
        "which mass ranges dominate a comparison. The reported associations are descriptive. Correlated "
        "projections and possible cross-snapshot relatives limit independence.",
        "- Numeric reuse in candidate identifier fields could reflect catalog numbering. The observed reuse "
        "provides no validated cross-snapshot lineage. Provisional radial differences may also reflect "
        "normalization or registration conventions, so physical interpretation is pending.",
        "",
        "## Unresolved scientific questions",
        "",
        "- Confirm the map quantity and units, field of view, physical or comoving pixel scale, and the "
        "role of `lensing_norm_*` with the provider.",
        "- Confirm halo centering, projection geometry, grid alignment, the matching-separation definition, "
        "and the definition and units of the recorded mass fields.",
        "- Establish which catalog fields are persistent and whether a merger tree or stable lineage key is available.",
        "",
        "## Recommended next decisions",
        "",
        f"- If physical lineage remains unverified, review a single-snapshot first experiment at "
        f"`z={best_covered['redshift']:g}`, which has the largest coverage "
        f"({best_covered['included_groups']} groups). Keep every projection of each verified "
        "within-snapshot group together. Report the resulting scope as generalization to eligible held-out "
        "groups at that snapshot. Consider balancing the split across CDM-side mass strata, subject "
        "to confirmation of the mass field. Approve the snapshot, split proportions, and mass coverage "
        "checks before writing a manifest.",
        "- If a validated lineage key is available, consider all four snapshots with train, validation, "
        "and test assignments at lineage level. An entire-redshift holdout measures redshift transfer, "
        "with potential halo overlap unless lineages are also held out. Review the intended generalization "
        "claim before choosing either protocol.",
        "- Consider mean group log₁₀ MAE as the primary pixel metric if the intended objective is proportional "
        "map fidelity. Report stored-value MAE and RMSE and mass-stratified results alongside it. Approve the "
        "representation, primary metric, matching eligibility, and physical diagnostics before tuning.",
        "- Fit any learned preprocessing on training data and tune the smoothing baseline on validation "
        "groups. Compare all frozen methods on the same test pairs. Average paired metric differences "
        "across projections within each group and resample whole groups or validated lineages for uncertainty.",
        "",
        "Reproduce from the repository root with `.venv/bin/python src/audit_data.py`. "
        "The JSON records the input fingerprint, versions, seed, selected rows, and numerical summaries.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyze(rows, profiles, pixels, geometry, example_rng):
    candidates = [row for row in rows if row["status"] != "excluded_mask"]
    included = [row for row in candidates if row["status"] == "included"]
    by_group, checks = grouping_checks(candidates)
    groups, radial_means = summarize_groups(by_group, profiles)
    eligible_groups = [g for g in groups if g["included_pairs"]]
    redshifts = sorted({r["redshift"] for r in rows})
    mass_bounds = quartiles(column(eligible_groups, "log10_M200"))
    separation_bounds = quartiles(column(eligible_groups, "sep_Mpc_h_sidm0.1"))
    example_redshifts = sorted({r["redshift"] for r in included})
    examples = select_examples(included, example_redshifts, mass_bounds, example_rng)
    log_counts = column(included, "log10_pixels")
    pixel_count = geometry[2].size
    coverage = []
    group_by_redshift = {}
    for z in redshifts:
        in_snapshot = [r for r in included if r["redshift"] == z]
        in_snapshot_groups = [g for g in eligible_groups if g["redshift"] == z]
        group_by_redshift[str(z)] = associations(in_snapshot_groups)
        coverage.append({
            "redshift": z,
            "source_rows": sum(r["redshift"] == z for r in rows),
            "candidate_pairs": sum(r["redshift"] == z for r in candidates),
            "included_pairs": len(in_snapshot),
            "candidate_groups": sum(g["redshift"] == z for g in groups),
            "included_groups": len(in_snapshot_groups),
            "group_mass": describe(column(in_snapshot_groups, "log10_M200")),
            "group_cdm_mass": describe(column(in_snapshot_groups, "log10_M200_cdm")),
            "pair_errors": summarize_errors(in_snapshot),
            "group_errors": summarize_errors(in_snapshot_groups),
        })
    projections = []
    for p in sorted({r["projection"] for r in included}):
        entries = [r for r in included if r["projection"] == p]
        projections.append({"projection": p, "pairs": len(entries), "pair_errors": summarize_errors(entries)})

    center, radial_edges, _, _, radial_counts = geometry
    radial_delta = radial_means[:, 1] - radial_means[:, 0]
    summary = {
        "expected_counts": {
            "reference_candidate_pairs": 3324, "reference_groups": 1108,
            "observed_candidate_pairs": len(candidates), "observed_groups": len(groups),
            "matches_reference": (len(candidates), len(groups)) == (3324, 1108),
        },
        "grouping": checks,
        "coverage": {
            "by_redshift": coverage,
            "by_projection": projections,
            "group_mass": describe(column(eligible_groups, "log10_M200")),
            "group_cdm_mass": describe(column(eligible_groups, "log10_M200_cdm")),
            "group_matching_separation": describe(column(eligible_groups, "sep_Mpc_h_sidm0.1")),
            "mass_quartile_edges": mass_bounds,
            "group_errors_by_mass_quartile": stratify(eligible_groups, "log10_M200", mass_bounds),
            "separation_quartile_edges": separation_bounds,
            "group_errors_by_separation_quartile": stratify(eligible_groups, "sep_Mpc_h_sidm0.1", separation_bounds),
        },
        "pair_errors": summarize_errors(included),
        "pair_mean_signed_difference": describe(column(included, "mean_signed_difference")),
        "log10_coverage": {
            "pairs_full_overlap": int(np.count_nonzero(log_counts == pixel_count)),
            "pairs_partial_overlap": int(np.count_nonzero((log_counts > 0) & (log_counts < pixel_count))),
            "pairs_no_overlap": int(np.count_nonzero(log_counts == 0)),
            "pixels_excluded_from_log_metrics": int(np.sum(pixel_count - log_counts)),
        },
        "pixel_distributions": {
            "pixels_sampled_per_included_pair": PIXEL_SAMPLE,
            "cdm": describe(pixels[:, 0]),
            "sidm0.1": describe(pixels[:, 1]),
            "signed_difference": describe(pixels[:, 2]),
            "absolute_difference": describe(np.abs(pixels[:, 2])),
            "fraction_negative_difference": float(np.mean(pixels[:, 2] < 0)),
            "fraction_zero_difference": float(np.mean(pixels[:, 2] == 0)),
        },
        "associations": {
            "method": "Descriptive Spearman rank correlation with averaged ties and finite observations",
            "pair_pooled": associations(included),
            "group_pooled": associations(eligible_groups),
            "group_within_redshift": group_by_redshift,
        },
        "radial_profiles": {
            "center_yx": list(center),
            "bin_edges_pixels": radial_edges.tolist(),
            "pixels_per_bin": radial_counts.tolist(),
            "cdm": [describe(values) for values in radial_means[:, 0].T],
            "sidm0.1": [describe(values) for values in radial_means[:, 1].T],
            "signed_difference": [describe(values) for values in radial_delta.T],
        },
        "representative_examples": [
            {field: row[field] for field in ("selection", "row_index", "redshift", "match_id",
                                             "projection", "log10_M200", "mae")}
            for row in examples
        ],
    }
    return groups, eligible_groups, included, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/bahamas_matched.pkl"),
                        help="Path to the trusted local pickle")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/eda"))
    parser.add_argument("--seed", type=int, default=433)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")

    print(f"Fingerprinting and reading {args.dataset}", flush=True)
    with args.dataset.open("rb") as handle:
        fingerprint = hashlib.file_digest(handle, "sha256").hexdigest()
        handle.seek(0)
        meta, maps = pickle.load(handle)
    schema = check_schema(meta, maps)
    maps.flags.writeable = False
    geometry = radial_geometry(maps.shape[2:])
    pixels_seed, examples_seed = np.random.SeedSequence(args.seed).spawn(2)
    print("Auditing metadata, maps, and within-snapshot groups", flush=True)
    rows, profiles, pixels, integrity = audit_pixels(
        meta, maps, np.random.default_rng(pixels_seed), geometry
    )
    groups, eligible_groups, included, summary = analyze(
        rows, profiles, pixels, geometry, np.random.default_rng(examples_seed)
    )
    summary.update(
        dataset={
            "filename": args.dataset.name,
            "sha256": fingerprint,
            "shape": list(maps.shape),
            "dtype": str(maps.dtype),
            "array_gib": maps.nbytes / 1024**3,
            "channels": list(meta["channels"]),
            "image_quantity": meta["image_quantity"],
        },
        run={
            "seed": args.seed, "block_rows": BLOCK_ROWS, "python": platform.python_version(),
            "numpy": np.__version__, "matplotlib": matplotlib.__version__,
        },
        integrity={**schema, **integrity},
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    make_figures(args.output_dir, maps, summary["representative_examples"], pixels, included,
                 eligible_groups, summary)
    write_csv(args.output_dir / "pair_metrics.csv", rows)
    write_csv(args.output_dir / "group_summary.csv", groups)
    (args.output_dir / "audit_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    write_report(args.output_dir / "audit_report.md", summary)
    print(f"Wrote audit of {len(included):,} finite pairs in {len(groups):,} candidate groups "
          f"to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
