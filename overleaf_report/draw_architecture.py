"""Render Figure 1 as a vector PDF: python overleaf_report/draw_architecture.py."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch


INK = "#222b36"
RADIAL = ("#edf5f0", "#416d5c")
SPATIAL = ("#eef3fa", "#456789")
NEUTRAL = ("#f4f5f6", "#687581")
INTEGRATION = ("#f5efe5", "#86663c")
ARROW = "#536272"


def architecture():
    """Draw the final adaptive, radial-supervised PADT-Net forward pass."""
    width, height = 564, 202
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(height, 0))
    ax.axis("off")

    def label(x, y, value, *, size=8, bold=False, color=INK, align="center"):
        ax.text(x, y, value, fontsize=size, weight="bold" if bold else "normal",
                color=color, ha=align, va="center", zorder=3)

    def box(x, top, w, h, palette):
        fill, stroke = palette
        ax.add_patch(FancyBboxPatch(
            (x, top), w, h, boxstyle="round,pad=0,rounding_size=3",
            facecolor=fill, edgecolor=stroke, linewidth=0.8, zorder=1,
        ))

    def arrow(*points, color=ARROW):
        if len(points) > 2:
            x, y = zip(*points[:-1])
            ax.plot(x, y, color=color, linewidth=0.9, solid_joinstyle="round", zorder=2)
        ax.annotate(
            "", xy=points[-1], xytext=points[-2], zorder=2,
            arrowprops=dict(arrowstyle="-|>", mutation_scale=7, linewidth=0.9,
                            color=color, shrinkA=0, shrinkB=0),
        )

    label(86, 9, "Radial response prediction", size=10, bold=True,
          color=RADIAL[1], align="left")
    label(86, 99.5, "Spatial density reconstruction", size=9.7, bold=True,
          color=SPATIAL[1], align="left")

    box(3, 111, 67, 47, NEUTRAL)
    label(36.5, 122, "Input CDM", bold=True)
    label(36.5, 133, r"density map $X$", size=7.6, bold=True)
    label(36.5, 144, r"$100{\times}100$", size=8)
    label(36.5, 152, "positive densities", size=7.4)

    box(86, 20, 102, 42, RADIAL)
    label(137, 30, "Annular and global", bold=True)
    label(137, 40, "CDM features", bold=True)
    label(137, 51.5, "104-dimensional vector")

    box(201, 20, 83, 42, RADIAL)
    label(242.5, 30, "Radial MLP", bold=True)
    label(242.5, 40, "Halo-dependent")
    label(242.5, 51, r"corrections $q_{sk}$")

    box(201, 65, 83, 28, RADIAL)
    label(242.5, 71, "Empirical annular", size=7.4, bold=True)
    label(242.5, 79, "density-ratio prior", size=7.4, bold=True)
    label(242.5, 87, r"$\bar{\rho}_{sk}$ from fit data only", size=7.4)

    box(298, 20, 102, 42, RADIAL)
    label(349, 28, "Predicted annular ratios", size=7.2, bold=True)
    label(349, 37, "SIDM-to-CDM", size=7.8)
    label(349, 47, r"$\rho_{sk}=\bar{\rho}_{sk}\exp(q_{sk})$", size=8.8)
    label(349, 56, r"$3$ settings $\times$ $25$ annuli", size=7.4)

    box(86, 111, 102, 66, SPATIAL)
    label(137, 117, "Log-density", size=7.8, bold=True)
    label(137, 125.5, "preprocessing and", size=7.8, bold=True)
    label(137, 134, "decomposition", size=7.8, bold=True)
    label(137, 144, r"$\ell=\log_{10}X$  log density")
    label(137, 153, r"$L=G_\tau(\ell)$  smooth base")
    label(137, 162, r"$H=\ell-L$  high-pass detail", size=7.7)
    label(137, 170.5, r"$G_\tau$: Gaussian, std. = 2 px", size=7.6)

    box(201, 112, 83, 29, SPATIAL)
    label(242.5, 118.5, "U-Net", bold=True)
    label(242.5, 127, r"Input $(z,r/50)$")
    label(242.5, 136, r"Spatial correction $u_s$", size=7.5)

    box(201, 148, 83, 29, SPATIAL)
    label(242.5, 154.5, "Detail CNN", bold=True)
    label(242.5, 163, r"Input $(z,r/50,H/\sigma_X)$", size=7.6)
    label(242.5, 172, r"Detail modulation $d_s$", size=7.5)

    box(298, 112, 102, 65, SPATIAL)
    label(349, 119, "Provisional SIDM", size=8, bold=True)
    label(349, 128, "density maps", size=8, bold=True)
    label(349, 139, r"$\log_{10}B_s=L+G_\tau(\sigma_Xu_s)$", size=8)
    label(349, 148, r"$+a_sH$", size=8)
    label(349, 158, "Adaptive detail gain", size=7.8, bold=True)
    label(349, 168.5, r"$a_s=1+0.5\tanh(d_s)$", size=8.7)

    box(413, 96, 82, 81, INTEGRATION)
    label(454, 103, "Annular", size=8, bold=True)
    label(454, 112, "normalization", size=8, bold=True)
    label(454, 121, "Match predicted", size=7.4)
    label(454, 129, "annular means", size=7.4)
    label(454, 141, r"$\widehat Y_s(i)=B_s(i)\frac{A_k(X)\rho_{sk}}{A_k(B_s)}$", size=8.2)
    label(454, 152, r"Inside ring: $i\in\Omega_k$", size=7.5)
    label(454, 161.5, r"Outside disk: $r_i\geq50$", size=7.5)
    label(454, 171, r"$\widehat Y_s(i)=B_s(i)$", size=8.2)

    box(503, 103, 59, 73, NEUTRAL)
    label(532.5, 111, "Predicted", size=7.8, bold=True)
    label(532.5, 120, "SIDM density", size=7.0, bold=True)
    label(532.5, 129, r"maps $\widehat Y_s$", size=7.8, bold=True)
    label(532.5, 139.5, r"$3{\times}100{\times}100$", size=8)
    label(532.5, 150.5, "Cross sections", size=7)
    label(532.5, 159.5, "0.1, 0.3, 1.0", size=7.6)
    label(532.5, 168, r"$\mathrm{cm^2/g}$", size=7.6)

    arrow((70, 134), (78, 134), (78, 41), (86, 41))
    arrow((78, 134), (86, 134))
    arrow((188, 41), (201, 41), color=RADIAL[1])
    arrow((284, 41), (298, 41), color=RADIAL[1])
    arrow((284, 79), (349, 79), (349, 62), color=RADIAL[1])
    arrow((400, 41), (454, 41), (454, 96), color=RADIAL[1])
    label(426, 34, r"$\rho_{sk}$", color=RADIAL[1])

    arrow((188, 126.5), (201, 126.5), color=SPATIAL[1])
    arrow((188, 162.5), (201, 162.5), color=SPATIAL[1])
    arrow((284, 126.5), (298, 126.5), color=SPATIAL[1])
    arrow((284, 162.5), (298, 162.5), color=SPATIAL[1])
    arrow((137, 111), (137, 106), (349, 106), (349, 112), color=SPATIAL[1])
    label(349, 98, r"$L,H$", color=SPATIAL[1])
    arrow((400, 140), (413, 140), color=SPATIAL[1])

    arrow((36.5, 158), (36.5, 187), (454, 187), (454, 177))
    label(247, 183, r"Original linear-density map $X$", size=7.3)
    arrow((495, 140), (503, 140))
    label(282, 196,
          r"$z$: standardized log density    $r$: pixel distance from image center"
          r"    $\sigma_X$: fitting-partition log-density standard deviation",
          size=7.7)
    return fig


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?",
                        default=Path(__file__).with_name("architecture_final.pdf"))
    args = parser.parse_args()
    with matplotlib.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        fig = architecture()
        fig.savefig(args.output, format="pdf", metadata={"CreationDate": None})
        plt.close(fig)


if __name__ == "__main__":
    main()
