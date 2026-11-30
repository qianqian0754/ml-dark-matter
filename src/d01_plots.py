"""Figures for the D01 validation diagnostics."""

import matplotlib.pyplot as plt
import numpy as np

from src.split_data import MASS_FIELD

COLORS = (
    "#535353", "#9b7080", "#7861ad", "#e08028", "#27835b",
    "#0768a9", "#5ca5cb", "#a3352f", "#ca6277",
)
LABELS = ("Identity", "Affine", "Accuracy Gaussian", "Structure Gaussian", "Residual CNN",
          "A · Direct/default", "B · Direct/zero", "C · Residual/default", "D · Residual/zero")
PALETTE = dict(zip(LABELS, COLORS, strict=True))


def save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_histories(output, histories, methods):
    fig, axes = plt.subplots(2, len(methods), figsize=(17, 6), sharex=True, sharey="row", layout="constrained")
    for col, method in enumerate(methods):
        for history, line in zip([h for h in histories if h["method"] == method], ("-", "--", ":"), strict=True):
            points = history["curves"][1:]
            epochs = [p["epoch"] for p in points]
            val = [p["validation_dex"] for p in points]
            gap = [p["online_gap_dex"] for p in points]
            label = f'Seed {history["seed"]}'
            axes[0, col].plot(epochs, val, line, color=PALETTE[method], label=label)
            best = history["best"]
            axes[0, col].scatter(best["epoch"], best["validation_dex"], color=PALETTE[method], s=19)
            axes[1, col].plot(epochs, gap, line, color=PALETTE[method])
        axes[0, col].set_title(method)
        axes[0, col].set_ylim(0.073, 0.093)
        axes[1, col].set_ylim(-0.003, 0.019)
        axes[1, col].axhline(0, color="0.7", linewidth=0.8)
        axes[1, col].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Validation log MAE (dex)")
    axes[1, 0].set_ylabel("Validation − online train (dex)")
    axes[0, -1].legend(fontsize=8)
    fig.suptitle("Fold 1 training histories · Apple MPS · axes zoomed to show late epochs")
    save(fig, output / "training_dynamics.png")


def plot_radials(output, radials, distributions, edges):
    radii = (edges[1:] + edges[:-1]) / 2
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    axes = axes.ravel()
    for method, radial in radials.items():
        color = PALETTE[method]
        for axis, key in zip(axes[:3], ("pixel_log10_mae", "prediction", "predicted_correction"), strict=True):
            axis.plot(radii, radial[key]["mean"], color=color, label=method)
    truth = radials["Identity"]
    axes[1].plot(radii, truth["target"]["mean"], "k--", label="SIDM target")
    axes[2].plot(radii, truth["true_correction"]["mean"], "k--", label="True correction")
    axes[2].axhline(0, color="0.7", linewidth=0.8)
    for axis, ylabel in zip(axes[:3], ("Pixel log MAE (dex)", "Mean radial profile (stored values)",
                                     "Mean correction (dex)"), strict=True):
        axis.set(xlabel="Array-centered radius (pixels)", ylabel=ylabel)
    axes[1].set_yscale("log")
    axes[1].legend(fontsize=8, ncols=2)
    axes[2].legend(fontsize=8, ncols=2)
    for index, (method, stats) in enumerate(distributions.items()):
        p05, p25, median, p75, p95 = stats["central_log_bias"]["p05_p25_median_p75_p95"]
        color = PALETTE[method]
        axes[3].hlines(index, p05, p95, color=color, linewidth=1)
        axes[3].hlines(index, p25, p75, color=color, linewidth=5)
        axes[3].scatter(median, index, color="black", s=15, zorder=3)
    axes[3].axvline(0, color="0.7", linewidth=0.8)
    axes[3].set(yticks=range(len(distributions)), yticklabels=list(distributions),
                xlabel="Central log bias (dex), halo median and 25–75% / 5–95% intervals")
    axes[3].invert_yaxis()
    fig.suptitle("Radial structure and central bias · Fold 1 CPU checkpoint replay")
    save(fig, output / "radial_and_bias.png")


def plot_halos(output, groups):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharey=True, layout="constrained")
    for method in ("Accuracy Gaussian", "Structure Gaussian", "Residual CNN", "A · Direct/default", "D · Residual/zero"):
        if method not in groups:
            continue
        rows = groups[method]
        for axis, field in zip(axes, (MASS_FIELD, "sep_Mpc_h_sidm0.1", "identity_log10_mae"), strict=True):
            axis.scatter([r[field] for r in rows], [r["log10_mae"] for r in rows],
                         color=PALETTE[method], alpha=0.65, s=18, label=method)
    for axis, label in zip(axes, ("Recorded CDM log mass", "Matching separation (recorded values)",
                                  "Input–target log MAE (dex)"), strict=True):
        axis.set_xlabel(label)
    axes[0].set_ylabel("Halo log MAE (dex)")
    axes[-1].legend(fontsize=8)
    fig.suptitle("Error dependence by validation halo · Fold 1 CPU checkpoint replay")
    save(fig, output / "halo_associations.png")


def plot_cases(output, cases, gallery, maps, channels, methods):
    directory = output / "map_panels"
    directory.mkdir()
    panels = []
    for case in cases:
        row = case["row_index"]
        x, y = (np.log10(maps[row, c]) for c in channels)
        maps_for_case = [(method, np.log10(gallery[method]([maps[row, channels[0]]])[0]))
                         for method in methods if method in gallery]
        panels.append((case, x, y, maps_for_case))
    map_values = np.concatenate([a.ravel() for _, x, y, predictions in panels
                                 for a in (x, y, *(p for _, p in predictions))])
    corrections = np.concatenate([(p - x).ravel() for _, x, y, predictions in panels
                                  for p in (y, *(p for _, p in predictions))])
    errors = np.concatenate([(p - y).ravel() for _, _, y, predictions in panels for _, p in predictions])
    symmetric = np.array([-1, 1])
    limits = [np.quantile(map_values, [0.01, 0.99]),
              symmetric * np.quantile(abs(corrections), 0.99),
              symmetric * np.quantile(abs(errors), 0.99)]
    for case, x, y, predictions in panels:
        fig, axes = plt.subplots(2 + len(predictions), 3, figsize=(8, 2 + 1.23 * (2 + len(predictions))),
                                 layout="constrained")
        for axis, title in zip(axes[0], ("Log₁₀ stored map", "Correction (dex)", "Error (dex)"), strict=True):
            axis.set_title(title)
        rows = [("CDM input", x, None, None), ("SIDM target", y, y - x, None)]
        rows.extend((method, p, p - x, p - y) for method, p in predictions)
        images = [None] * 3
        for axes_row, (label, *values) in zip(axes, rows, strict=True):
            for col, (axis, values_for_image) in enumerate(zip(axes_row, values, strict=True)):
                if values_for_image is not None:
                    images[col] = axis.imshow(values_for_image, cmap=("viridis" if col == 0 else "RdBu_r"),
                                              vmin=limits[col][0], vmax=limits[col][1])
                else:
                    axis.set_frame_on(False)
                axis.set(xticks=[], yticks=[])
            axes_row[0].set_ylabel(label, rotation=0, ha="right", va="center")
        for col, im in enumerate(images):
            fig.colorbar(im, ax=axes[:, col], location="bottom", shrink=0.82, extend="both")
        case_label = case["case"].replace("_", " ").capitalize().replace("Cdm", "CDM")
        fig.suptitle(f'{case_label}\nFold 1 · {case["halo"][1]} · row {case["row_index"]} · CPU / seed 433')
        save(fig, directory / f'{case["case"]}.png')
