#!/usr/bin/env python
"""Generate publication figures and LaTeX tables for the final CIR-Feat run."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BLUE = "#2F6B9A"
ORANGE = "#D07A2D"
INK = "#2B3137"
MID = "#626970"
GRID = "#D9DDE1"
PAPER = "#FCFCFB"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 9.5,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.8,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "legend.fontsize": 8.5,
            "figure.facecolor": PAPER,
            "axes.facecolor": PAPER,
        }
    )


def save(figure: plt.Figure, root: Path) -> None:
    root.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg"):
        figure.savefig(
            root.with_suffix(f".{extension}"),
            dpi=300 if extension == "png" else None,
            bbox_inches="tight",
            facecolor=PAPER,
        )
    plt.close(figure)


def comparison_row(
    frame: pd.DataFrame, comparison: str, metric: str, scope: str = "All corrupted"
) -> pd.Series:
    row = frame[
        frame["scope"].eq(scope)
        & frame["comparison"].eq(comparison)
        & frame["metric"].eq(metric)
    ]
    if len(row) != 1:
        raise ValueError((scope, comparison, metric, len(row)))
    return row.iloc[0]


def figure_metric_forest(
    comparisons: pd.DataFrame, fixed_hierarchical: dict, output: Path
) -> None:
    metric_specs = [
        ("auc10", "AUC@10"),
        ("inlier_ratio_gt", "GT inlier ratio"),
        ("repeatability", "Repeatability"),
    ]
    method_specs = [
        ("Fixed 3-seed mean vs XFeat", "Fixed 3-seed mean", BLUE, "o", 0.13),
        ("Adaptive vs XFeat", "Adaptive", ORANGE, "s", -0.13),
    ]
    figure, axis = plt.subplots(figsize=(7.2, 3.7))
    y = np.arange(len(metric_specs))[::-1]
    for comparison, label, color, marker, offset in method_specs:
        values, lows, highs = [], [], []
        for metric, _ in metric_specs:
            row = comparison_row(comparisons, comparison, metric)
            values.append(100.0 * row["absolute_delta"])
            if comparison.startswith("Fixed") and metric == "auc10":
                low, high = fixed_hierarchical[
                    "hierarchical_sequence_seed_ci95"
                ]
                lows.append(100.0 * low)
                highs.append(100.0 * high)
            else:
                lows.append(100.0 * row["ci95_low"])
                highs.append(100.0 * row["ci95_high"])
        values = np.asarray(values)
        lows = np.asarray(lows)
        highs = np.asarray(highs)
        axis.errorbar(
            values,
            y + offset,
            xerr=np.vstack([values - lows, highs - values]),
            fmt=marker,
            color=color,
            markerfacecolor=color if label == "Adaptive" else PAPER,
            markeredgewidth=1.4,
            markersize=6.2,
            linewidth=1.25,
            capsize=3,
            label=label,
            zorder=3,
        )
    axis.axvline(0.0, color=INK, linewidth=0.9, linestyle="--", zorder=1)
    axis.set_yticks(y, [label for _, label in metric_specs])
    axis.set_xlabel("Paired change vs. XFeat (percentage points)")
    axis.grid(axis="x", color=GRID, linewidth=0.7, zorder=0)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(
        frameon=False,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.60, 1.02),
    )
    figure.suptitle(
        "Full-profile metric effects with bootstrap uncertainty",
        x=0.12,
        y=0.99,
        ha="left",
        fontsize=11.5,
    )
    figure.text(
        0.12,
        0.91,
        "43,500 paired observations; fixed AUC resamples sequences and seeds; other intervals resample sequences",
        color=MID,
        fontsize=8.3,
        ha="left",
    )
    figure.subplots_adjust(left=0.26, right=0.98, top=0.78, bottom=0.20)
    save(figure, output)


def pretty_corruption(value: str) -> str:
    return value.replace("_", " ").replace("+", " + ")


def figure_corruption_delta(corruptions: pd.DataFrame, output: Path) -> None:
    frame = corruptions[corruptions["corruption"].ne("clean")].copy()
    frame = frame.sort_values("adaptive_delta")
    labels = [pretty_corruption(value) for value in frame["corruption"]]
    y = np.arange(len(frame))
    width = 0.36
    figure, axis = plt.subplots(figsize=(7.6, 6.0))
    axis.barh(
        y + width / 2,
        100.0 * frame["fixed_delta"],
        height=width,
        facecolor=PAPER,
        edgecolor=BLUE,
        linewidth=1.15,
        label="Fixed 3-seed mean",
        zorder=3,
    )
    axis.barh(
        y - width / 2,
        100.0 * frame["adaptive_delta"],
        height=width,
        color=ORANGE,
        edgecolor=ORANGE,
        linewidth=1.0,
        label="Adaptive",
        zorder=3,
    )
    axis.axvline(0.0, color=INK, linewidth=0.9, linestyle="--", zorder=2)
    axis.set_yticks(y, labels)
    axis.set_xlabel("Paired ΔAUC@10 vs. XFeat (percentage points)")
    axis.grid(axis="x", color=GRID, linewidth=0.7, zorder=0)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, ncol=2, loc="lower right")
    figure.suptitle(
        "AUC@10 change by corruption",
        x=0.36,
        y=0.985,
        ha="left",
        fontsize=11.5,
    )
    figure.text(
        0.36,
        0.945,
        "Mean over five severities and 580 pairs per severity; subgroup effects are descriptive",
        color=MID,
        fontsize=8.1,
        ha="left",
    )
    figure.subplots_adjust(left=0.42, right=0.985, top=0.89, bottom=0.10)
    save(figure, output)


def figure_severity_delta(severities: pd.DataFrame, output: Path) -> None:
    x = np.arange(len(severities))
    width = 0.34
    figure, axis = plt.subplots(figsize=(7.0, 3.7))
    axis.bar(
        x - width / 2,
        100.0 * severities["fixed_delta"],
        width=width,
        facecolor=PAPER,
        edgecolor=BLUE,
        linewidth=1.2,
        label="Fixed 3-seed mean",
        zorder=3,
    )
    axis.bar(
        x + width / 2,
        100.0 * severities["adaptive_delta"],
        width=width,
        color=ORANGE,
        edgecolor=ORANGE,
        linewidth=1.0,
        label="Adaptive",
        zorder=3,
    )
    axis.axhline(0.0, color=INK, linewidth=0.9, linestyle="--", zorder=2)
    axis.set_xticks(x, [str(int(value)) for value in severities["severity"]])
    axis.set_xlabel("Corruption severity")
    axis.set_ylabel("Paired ΔAUC@10 (percentage points)")
    axis.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, ncol=2, loc="upper left")
    figure.suptitle(
        "AUC@10 change by corruption severity",
        x=0.12,
        y=0.99,
        ha="left",
        fontsize=11.5,
    )
    figure.text(
        0.12,
        0.91,
        "Fifteen corruption types and 8,700 paired observations per severity",
        color=MID,
        fontsize=8.3,
        ha="left",
    )
    figure.subplots_adjust(left=0.14, right=0.98, top=0.78, bottom=0.20)
    save(figure, output)


def figure_latency_accuracy(
    comparisons: pd.DataFrame, latency: pd.DataFrame, output: Path
) -> None:
    baseline = comparison_row(
        comparisons, "Adaptive vs XFeat", "auc10"
    )["reference_mean"]
    fixed = comparison_row(
        comparisons, "Fixed 3-seed mean vs XFeat", "auc10"
    )["candidate_mean"]
    adaptive = comparison_row(
        comparisons, "Adaptive vs XFeat", "auc10"
    )["candidate_mean"]
    auc_values = {
        "XFeat": baseline,
        "Fixed CIR-Feat (3-seed mean)": fixed,
        "Adaptive CIR-Feat": adaptive,
    }
    specs = {
        "XFeat": (INK, "o", INK, "XFeat"),
        "Fixed CIR-Feat (3-seed mean)": (BLUE, "s", PAPER, "Fixed"),
        "Adaptive CIR-Feat": (ORANGE, "^", ORANGE, "Adaptive"),
    }
    figure, axis = plt.subplots(figsize=(6.7, 4.2))
    offsets = {"XFeat": (5, 7), "Fixed CIR-Feat (3-seed mean)": (5, -15), "Adaptive CIR-Feat": (5, 7)}
    for row in latency.itertuples():
        edge, marker, face, label = specs[row.model]
        auc = auc_values[row.model]
        axis.scatter(
            row.median_target_ms,
            auc,
            s=58,
            marker=marker,
            edgecolor=edge,
            facecolor=face,
            linewidth=1.4,
            zorder=3,
        )
        axis.annotate(
            label,
            (row.median_target_ms, auc),
            xytext=offsets[row.model],
            textcoords="offset points",
            fontsize=8.6,
            color=edge,
        )
    axis.set_xlabel("Median target-image latency (ms)")
    axis.set_ylabel("Corrupted AUC@10")
    axis.grid(color=GRID, linewidth=0.7, zorder=0)
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_xlim(3.7, 9.8)
    axis.set_ylim(0.70945, 0.71095)
    figure.suptitle(
        "Accuracy–latency operating points",
        x=0.13,
        y=0.99,
        ha="left",
        fontsize=11.5,
    )
    figure.text(
        0.13,
        0.91,
        "Focused axes; exact latency and AUC@10 values are reported in Table 1",
        color=MID,
        fontsize=8.3,
        ha="left",
    )
    figure.subplots_adjust(left=0.16, right=0.98, top=0.78, bottom=0.18)
    save(figure, output)


def figure_sequence_scatter(sequences: pd.DataFrame, output: Path) -> None:
    figure, axis = plt.subplots(figsize=(5.6, 5.2))
    specs = [
        ("illumination", BLUE, "o", BLUE, "Illumination"),
        ("viewpoint", ORANGE, "s", PAPER, "Viewpoint"),
    ]
    for value, edge, marker, face, label in specs:
        group = sequences[sequences["sequence_type"].str.lower().eq(value)]
        axis.scatter(
            group["xfeat_auc10"],
            group["adaptive_auc10"],
            s=27,
            marker=marker,
            edgecolor=edge,
            facecolor=face,
            linewidth=0.9,
            alpha=0.85,
            label=label,
            zorder=3,
        )
    low = min(sequences["xfeat_auc10"].min(), sequences["adaptive_auc10"].min())
    high = max(sequences["xfeat_auc10"].max(), sequences["adaptive_auc10"].max())
    axis.plot([low, high], [low, high], color=INK, linestyle="--", linewidth=0.9)
    axis.set_xlabel("XFeat AUC@10")
    axis.set_ylabel("Adaptive CIR-Feat AUC@10")
    axis.grid(color=GRID, linewidth=0.7, zorder=0)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, loc="upper left")
    figure.suptitle(
        "Sequence-level AUC@10 comparison",
        x=0.14,
        y=0.99,
        ha="left",
        fontsize=11.5,
    )
    figure.text(
        0.14,
        0.92,
        "One point per HPatches sequence; dashed line denotes equal performance",
        color=MID,
        fontsize=8.2,
        ha="left",
    )
    figure.subplots_adjust(left=0.16, right=0.98, top=0.82, bottom=0.14)
    save(figure, output)


def latex_escape(value: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "_": r"\_",
        "%": r"\%",
        "&": r"\&",
        "#": r"\#",
        "+": r"{+}",
    }
    return "".join(replacements.get(char, char) for char in value)


def write_tables(
    data_root: Path,
    comparisons: pd.DataFrame,
    corruptions: pd.DataFrame,
    groups: pd.DataFrame,
    severities: pd.DataFrame,
    seeds: pd.DataFrame,
    latency: pd.DataFrame,
) -> None:
    data_root.mkdir(parents=True, exist_ok=True)
    def val(scope: str, model: str) -> float:
        row = comparison_row(
            comparisons,
            "Adaptive vs XFeat" if model == "adaptive" else "Fixed 3-seed mean vs XFeat",
            "auc10",
            scope,
        )
        if model == "xfeat":
            return float(row["reference_mean"])
        return float(row["candidate_mean"])

    overall_ir = {
        model: (
            comparison_row(
                comparisons,
                "Adaptive vs XFeat" if model == "adaptive" else "Fixed 3-seed mean vs XFeat",
                "inlier_ratio_gt",
            )["reference_mean" if model == "xfeat" else "candidate_mean"]
        )
        for model in ("xfeat", "fixed", "adaptive")
    }
    overall_rep = {
        model: (
            comparison_row(
                comparisons,
                "Adaptive vs XFeat" if model == "adaptive" else "Fixed 3-seed mean vs XFeat",
                "repeatability",
            )["reference_mean" if model == "xfeat" else "candidate_mean"]
        )
        for model in ("xfeat", "fixed", "adaptive")
    }
    latency_map = latency.set_index("model")
    table1 = r"""\begin{table*}[t]
\centering
\caption{Final full-profile performance over 116 HPatches sequences. AUC@10
uses 43,500 corrupted observations; clean uses 580 pairs. Fixed CIR-Feat is
the mean of complete seeds 0--2. Adaptive is a single image-wise calibration
head trained on the selected seed-0 checkpoint. Median latency is diagnostic
only because batch size and shard concurrency were not controlled.}
\label{tab:final_full_profile}
\small
\begin{tabular}{lrrrrrrrr}
\toprule
Method & Corrupt & Clean & Single & Compound & Sev.-5 & GT-IR & Repeat. & Median ms \\
\midrule
"""
    rows = [
        (
            "XFeat",
            val("All corrupted", "xfeat"),
            val("Clean", "xfeat"),
            val("Single", "xfeat"),
            val("Compound", "xfeat"),
            val("Severity 5", "xfeat"),
            overall_ir["xfeat"],
            overall_rep["xfeat"],
            latency_map.loc["XFeat", "median_target_ms"],
        ),
        (
            "Fixed CIR-Feat (3 seeds)",
            val("All corrupted", "fixed"),
            val("Clean", "fixed"),
            val("Single", "fixed"),
            val("Compound", "fixed"),
            val("Severity 5", "fixed"),
            overall_ir["fixed"],
            overall_rep["fixed"],
            latency_map.loc["Fixed CIR-Feat (3-seed mean)", "median_target_ms"],
        ),
        (
            "Adaptive CIR-Feat",
            val("All corrupted", "adaptive"),
            val("Clean", "adaptive"),
            val("Single", "adaptive"),
            val("Compound", "adaptive"),
            val("Severity 5", "adaptive"),
            overall_ir["adaptive"],
            overall_rep["adaptive"],
            latency_map.loc["Adaptive CIR-Feat", "median_target_ms"],
        ),
    ]
    for row in rows:
        table1 += (
            f"{row[0]} & "
            + " & ".join(f"{float(value):.5f}" for value in row[1:-1])
            + f" & {float(row[-1]):.2f} \\\\\n"
        )
    table1 += r"""\bottomrule
\end{tabular}
\end{table*}
"""
    (data_root / "table1_final_full_profile.tex").write_text(
        table1, encoding="utf-8"
    )

    ranked = corruptions[corruptions["corruption"].ne("clean")].sort_values(
        "adaptive_delta", ascending=False
    )
    table2 = r"""\begin{table*}[t]
\centering
\caption{AUC@10 by corruption, averaged over severities 1--5. Deltas are
paired against XFeat and are descriptive (no multiplicity correction).}
\label{tab:final_corruption}
\small
\begin{tabular}{lrrrrr}
\toprule
Corruption & XFeat & Fixed & Adaptive & Fixed $\Delta$ & Adaptive $\Delta$ \\
\midrule
"""
    for row in ranked.itertuples():
        table2 += (
            f"{latex_escape(pretty_corruption(row.corruption))} & "
            f"{row.xfeat_auc10:.5f} & {row.fixed_auc10:.5f} & "
            f"{row.adaptive_auc10:.5f} & {row.fixed_delta:+.5f} & "
            f"{row.adaptive_delta:+.5f} \\\\\n"
        )
    table2 += r"""\bottomrule
\end{tabular}
\end{table*}
"""
    (data_root / "table2_final_corruption.tex").write_text(
        table2, encoding="utf-8"
    )

    table3 = r"""\begin{table}[t]
\centering
\caption{Training-seed sensitivity. Seeds 3--4 use a time-budgeted 10-epoch
full-gate evaluation and are not pooled with complete seeds 0--2.}
\label{tab:final_seeds}
\small
\begin{tabular}{lrrr}
\toprule
Seed & $\Delta$AUC@10 & 95\% CI low & 95\% CI high \\
\midrule
"""
    for row in seeds.itertuples():
        tag = row.seed
        if "10-epoch" in row.evidence_scope:
            tag += "$^{\\dagger}$"
        table3 += (
            f"{tag} & {row.delta_auc10:+.5f} & "
            f"{row.ci95_low:+.5f} & {row.ci95_high:+.5f} \\\\\n"
        )
    table3 += r"""\bottomrule
\end{tabular}
\vspace{1mm}
\parbox{0.96\linewidth}{\footnotesize
$^{\dagger}$Time-budgeted sensitivity run: 10 epochs and severity-5 single
corruptions only.}
\end{table}
"""
    (data_root / "table3_final_seeds.tex").write_text(
        table3, encoding="utf-8"
    )

    adaptive = comparison_row(comparisons, "Adaptive vs XFeat", "auc10")
    clean = comparison_row(comparisons, "Adaptive vs XFeat", "auc10", "Clean")
    speed = float(
        latency_map.loc["Adaptive CIR-Feat", "relative_speed_vs_xfeat"]
    )
    table4 = rf"""\begin{{table}}[t]
\centering
\caption{{Status of the roadmap hypotheses after the final run.}}
\label{{tab:final_hypotheses}}
\small
\begin{{tabular}}{{lll}}
\toprule
Hypothesis & Status & Evidence \\
\midrule
$H_1$: corrupted gain & Unresolved & $\Delta={adaptive['absolute_delta']:+.5f}$; CI crosses 0 \\
$H_2$: clean loss $\leq1\%$ & Numerically met & Relative $\Delta={clean['relative_delta_pct']:+.3f}\%$ \\
$H_3$: adapter $<1$M & Supported & $9,953+2,097$ parameters \\
$H_4$: speed $\geq85\%$ & Not tested & Timing protocol not controlled \\
$H_5$: unseen gain & Not tested & No independent unseen benchmark \\
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    (data_root / "table4_final_hypotheses.tex").write_text(
        table4, encoding="utf-8"
    )


def contact_sheet(figures: list[Path], output: Path) -> None:
    figure, axes = plt.subplots(3, 2, figsize=(12, 14))
    for axis, path in zip(axes.flat, figures):
        image = plt.imread(path)
        axis.imshow(image)
        axis.set_title(path.stem, fontsize=10)
        axis.axis("off")
    for axis in axes.flat[len(figures) :]:
        axis.axis("off")
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160, bbox_inches="tight", facecolor=PAPER)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    root = args.root.resolve()
    analysis = root / "reports/improvement_report_20260727/data"
    figure_root = root / "paper/figures/final_adaptive"
    result_root = root / "paper/results/final_adaptive"
    setup_style()

    comparisons = pd.read_csv(analysis / "comparison_summary.csv")
    corruptions = pd.read_csv(analysis / "corruption_summary.csv")
    severities = pd.read_csv(analysis / "severity_summary.csv")
    groups = pd.read_csv(analysis / "condition_group_summary.csv")
    sequences = pd.read_csv(analysis / "sequence_summary.csv")
    seeds = pd.read_csv(analysis / "seed_effects.csv")
    latency = pd.read_csv(analysis / "latency_summary.csv")
    fixed_hierarchical = json.loads(
        (analysis / "fixed_full_hierarchical.json").read_text(encoding="utf-8")
    )

    roots = [
        figure_root / "fig31_final_metric_forest",
        figure_root / "fig32_final_corruption_delta",
        figure_root / "fig33_final_severity_delta",
        figure_root / "fig34_final_latency_accuracy",
        figure_root / "fig35_final_sequence_scatter",
    ]
    figure_metric_forest(comparisons, fixed_hierarchical, roots[0])
    figure_corruption_delta(corruptions, roots[1])
    figure_severity_delta(severities, roots[2])
    figure_latency_accuracy(comparisons, latency, roots[3])
    figure_sequence_scatter(sequences, roots[4])
    write_tables(
        result_root,
        comparisons,
        corruptions,
        groups,
        severities,
        seeds,
        latency,
    )

    chart_map = [
        {
            "figure": roots[0].stem,
            "question": "Does either variant improve all primary metrics?",
            "family": "Uncertainty & Benchmark",
            "form": "Grouped forest plot",
            "takeaway": "Adaptive raises AUC@10 slightly but lowers inlier ratio and repeatability.",
            "main_or_supplement": "Main",
        },
        {
            "figure": roots[1].stem,
            "question": "Which corruption types drive the effect?",
            "family": "Comparison & Ranking",
            "form": "Grouped horizontal bar",
            "takeaway": "Gains concentrate in low light, noise, and motion blur.",
            "main_or_supplement": "Supplement",
        },
        {
            "figure": roots[2].stem,
            "question": "How does the effect vary by severity?",
            "family": "Comparison & Ranking",
            "form": "Grouped discrete bar",
            "takeaway": "Severity 5 is positive; the curve is not monotonic.",
            "main_or_supplement": "Main",
        },
        {
            "figure": roots[3].stem,
            "question": "Is the adaptive result Pareto-efficient?",
            "family": "Relationship",
            "form": "Labeled accuracy-latency scatter",
            "takeaway": "Diagnostic only; timing protocol was not controlled.",
            "main_or_supplement": "Diagnostic (do not publish as benchmark)",
        },
        {
            "figure": roots[4].stem,
            "question": "How heterogeneous is the sequence-level effect?",
            "family": "Relationship",
            "form": "Identity-line scatter",
            "takeaway": "Sequence gains and losses coexist around parity.",
            "main_or_supplement": "Supplement",
        },
    ]
    with (result_root / "chart_map.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(chart_map[0]))
        writer.writeheader()
        writer.writerows(chart_map)
    contact_sheet(
        [path.with_suffix(".png") for path in roots],
        figure_root / "final_adaptive_contact_sheet.png",
    )
    print(figure_root)
    print(result_root)


if __name__ == "__main__":
    main()
