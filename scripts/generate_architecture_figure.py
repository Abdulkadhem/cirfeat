"""Generate the publication-ready CIR-Feat architecture block diagram."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch


FROZEN_FILL = "#DCEAF5"
FROZEN_EDGE = "#285C7A"
TRAINABLE_FILL = "#F8E2CC"
TRAINABLE_EDGE = "#9A4F16"
FIXED_FILL = "#ECEFF1"
FIXED_EDGE = "#52616B"
ADAPTIVE_FILL = "#E4F1E4"
ADAPTIVE_EDGE = "#3E7143"
INK = "#172126"
MUTED = "#55636B"


def add_box(
    ax: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    title: str,
    subtitle: str,
    *,
    fill: str,
    edge: str,
    linestyle: str = "-",
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.035,rounding_size=0.08",
        facecolor=fill,
        edgecolor=edge,
        linewidth=1.35,
        linestyle=linestyle,
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2,
        y + height * 0.62,
        title,
        ha="center",
        va="center",
        color=INK,
        fontsize=7.2,
        fontweight="bold",
        zorder=4,
    )
    ax.text(
        x + width / 2,
        y + height * 0.28,
        subtitle,
        ha="center",
        va="center",
        color=MUTED,
        fontsize=5.8,
        zorder=4,
    )
    return patch


def arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = FIXED_EDGE,
    linestyle: str = "-",
    connectionstyle: str = "arc3",
    zorder: int = 2,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=9,
            linewidth=1.15,
            color=color,
            linestyle=linestyle,
            connectionstyle=connectionstyle,
            shrinkA=1,
            shrinkB=1,
            zorder=zorder,
        )
    )


def draw_architecture(output_dir: Path) -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "svg.fonttype": "none",
            "axes.unicode_minus": False,
        }
    )
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 15.2)
    ax.set_ylim(0, 7.0)
    ax.axis("off")

    add_box(
        ax,
        0.2,
        3.05,
        1.15,
        1.0,
        "Input",
        r"image $I$",
        fill=FIXED_FILL,
        edge=FIXED_EDGE,
    )
    add_box(
        ax,
        1.85,
        4.75,
        1.85,
        1.05,
        "XFeat feature\nencoder",
        "frozen",
        fill=FROZEN_FILL,
        edge=FROZEN_EDGE,
    )
    add_box(
        ax,
        4.15,
        4.75,
        1.25,
        1.05,
        r"Base $F$",
        r"$64\times h\times w$",
        fill=FROZEN_FILL,
        edge=FROZEN_EDGE,
    )
    arrow(ax, (1.35, 3.75), (1.85, 5.05), color=FROZEN_EDGE)
    arrow(ax, (3.7, 5.275), (4.15, 5.275), color=FROZEN_EDGE)

    add_box(
        ax,
        1.85,
        1.95,
        1.85,
        1.05,
        "Haar DWT",
        r"fixed $[LL,LH,HL,HH]$",
        fill=FIXED_FILL,
        edge=FIXED_EDGE,
    )
    add_box(
        ax,
        4.15,
        1.95,
        1.8,
        1.05,
        "Frequency\nencoder",
        r"trainable $R_\theta$",
        fill=TRAINABLE_FILL,
        edge=TRAINABLE_EDGE,
    )
    add_box(
        ax,
        6.35,
        1.95,
        1.15,
        1.05,
        "Residual",
        r"$R_\theta(W(I))$",
        fill=TRAINABLE_FILL,
        edge=TRAINABLE_EDGE,
    )
    arrow(ax, (1.35, 3.3), (1.85, 2.65), color=FIXED_EDGE)
    arrow(ax, (3.7, 2.475), (4.15, 2.475), color=TRAINABLE_EDGE)
    arrow(ax, (5.95, 2.475), (6.35, 2.475), color=TRAINABLE_EDGE)

    add_box(
        ax,
        6.1,
        4.75,
        1.9,
        1.05,
        "Spatial gate",
        r"$[F,R_\theta]\rightarrow G_\theta$",
        fill=TRAINABLE_FILL,
        edge=TRAINABLE_EDGE,
    )
    arrow(ax, (5.4, 5.275), (6.1, 5.275), color=TRAINABLE_EDGE)
    arrow(
        ax,
        (6.95, 3.0),
        (6.95, 4.75),
        color=TRAINABLE_EDGE,
    )

    add_box(
        ax,
        5.9,
        0.25,
        2.3,
        1.05,
        "Adaptive scale",
        r"optional $a(I)\in[0,1]$",
        fill=ADAPTIVE_FILL,
        edge=ADAPTIVE_EDGE,
        linestyle="--",
    )
    arrow(
        ax,
        (4.8, 4.75),
        (6.4, 1.3),
        color=ADAPTIVE_EDGE,
        linestyle="--",
        connectionstyle="arc3,rad=0.12",
    )
    arrow(
        ax,
        (6.8, 1.95),
        (6.8, 1.3),
        color=ADAPTIVE_EDGE,
        linestyle="--",
    )

    product = Circle(
        (8.85, 3.55),
        0.31,
        facecolor="white",
        edgecolor=TRAINABLE_EDGE,
        linewidth=1.35,
        zorder=4,
    )
    ax.add_patch(product)
    ax.text(
        8.85,
        3.55,
        r"$\otimes$",
        ha="center",
        va="center",
        fontsize=10,
        color=INK,
        zorder=5,
    )
    ax.text(
        8.85,
        2.95,
        r"scaled gated residual",
        ha="center",
        va="center",
        fontsize=5.9,
        color=MUTED,
    )
    arrow(ax, (8.0, 5.0), (8.65, 3.8), color=TRAINABLE_EDGE)
    arrow(ax, (7.5, 2.475), (8.56, 3.42), color=TRAINABLE_EDGE)
    arrow(ax, (8.2, 0.78), (8.82, 3.24), color=ADAPTIVE_EDGE, linestyle="--")
    ax.text(
        8.7,
        4.48,
        r"$\rho\tanh(s)$",
        ha="center",
        va="center",
        fontsize=6.4,
        color=INK,
    )
    arrow(ax, (8.72, 4.33), (8.82, 3.86), color=FIXED_EDGE)

    add_node = Circle(
        (10.15, 5.275),
        0.31,
        facecolor="white",
        edgecolor=FIXED_EDGE,
        linewidth=1.35,
        zorder=4,
    )
    ax.add_patch(add_node)
    ax.text(
        10.15,
        5.275,
        "+",
        ha="center",
        va="center",
        fontsize=11,
        color=INK,
        zorder=5,
    )
    arrow(
        ax,
        (5.4, 5.52),
        (9.84, 5.52),
        color=FROZEN_EDGE,
        connectionstyle="arc3,rad=-0.18",
    )
    arrow(ax, (9.12, 3.78), (10.03, 4.98), color=TRAINABLE_EDGE)

    add_box(
        ax,
        10.75,
        4.75,
        1.25,
        1.05,
        "Adapted",
        r"$\widetilde F$",
        fill=ADAPTIVE_FILL,
        edge=ADAPTIVE_EDGE,
    )
    add_box(
        ax,
        12.5,
        4.75,
        1.85,
        1.05,
        "XFeat output\nheads",
        "frozen",
        fill=FROZEN_FILL,
        edge=FROZEN_EDGE,
    )
    arrow(ax, (10.46, 5.275), (10.75, 5.275), color=ADAPTIVE_EDGE)
    arrow(ax, (12.0, 5.275), (12.5, 5.275), color=FROZEN_EDGE)
    ax.text(
        13.42,
        4.42,
        "descriptors + reliability",
        ha="center",
        va="top",
        fontsize=5.9,
        color=MUTED,
    )
    legend_y = 6.5
    legend_items = [
        (0.55, FROZEN_FILL, FROZEN_EDGE, "Frozen XFeat"),
        (3.45, TRAINABLE_FILL, TRAINABLE_EDGE, "Trainable adapter"),
        (6.55, FIXED_FILL, FIXED_EDGE, "Fixed operation"),
        (9.3, ADAPTIVE_FILL, ADAPTIVE_EDGE, "Optional calibration"),
    ]
    for x, fill, edge, label in legend_items:
        patch = FancyBboxPatch(
            (x, legend_y - 0.13),
            0.34,
            0.26,
            boxstyle="round,pad=0.02,rounding_size=0.03",
            facecolor=fill,
            edgecolor=edge,
            linewidth=1.0,
        )
        ax.add_patch(patch)
        ax.text(x + 0.46, legend_y, label, ha="left", va="center", fontsize=5.8, color=INK)

    output_dir.mkdir(parents=True, exist_ok=True)
    base = output_dir / "fig01_cirfeat_architecture"
    fig.savefig(base.with_suffix(".png"), dpi=320, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("paper/figures/method"),
        help="Directory receiving PNG and SVG outputs.",
    )
    args = parser.parse_args()
    draw_architecture(args.output_dir)


if __name__ == "__main__":
    main()
