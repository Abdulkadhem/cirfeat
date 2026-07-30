#!/usr/bin/env python
"""Generate publication-ready quantitative figures for CIR-Feat."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image, ImageDraw, ImageOps

KEYS = ["sequence", "sequence_type", "target_index", "corruption", "severity"]
BLUE = "#2F5D8C"
BLUE_LIGHT = "#B8CCE0"
ORANGE = "#D97706"
ORANGE_LIGHT = "#F3D3A7"
INK = "#1F2937"
GREY = "#6B7280"
LIGHT_GREY = "#E5E7EB"
PALE_GREY = "#F5F6F8"
SEED_COLORS = ["#2F5D8C", "#6F8FAF", "#A9BED1"]

LABELS = {
    "brightness_reduction": "Brightness",
    "color_desaturation": "Desaturation",
    "contrast_reduction": "Contrast",
    "defocus_blur": "Defocus blur",
    "downsample": "Downsample",
    "gaussian_noise": "Gaussian noise",
    "jpeg": "JPEG",
    "low_light": "Low light",
    "motion_blur": "Motion blur",
    "poisson_noise": "Poisson noise",
}


def auc10(values: pd.Series | np.ndarray) -> np.ndarray:
    errors = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
    errors[~np.isfinite(errors)] = np.inf
    return np.clip(1.0 - errors / 10.0, 0.0, 1.0)


def configure_style() -> None:
    sns.set_theme(style="whitegrid")
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 12,
            "axes.labelsize": 9,
            "axes.edgecolor": "#9CA3AF",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": LIGHT_GREY,
            "grid.linewidth": 0.65,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": GREY,
            "ytick.color": GREY,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def header(fig: plt.Figure, title: str, subtitle: str) -> None:
    fig.suptitle(title, x=0.08, y=0.985, ha="left", va="top", fontsize=13, fontweight="bold")
    fig.text(0.08, 0.94, subtitle, ha="left", va="top", fontsize=8.5, color=GREY)


def save_figure(
    fig: plt.Figure,
    output_dir: Path,
    stem: str,
    *,
    source: str = "Source: local HPatches full-gate evaluation; severity 5.",
) -> None:
    fig.text(0.08, 0.012, source, ha="left", va="bottom", fontsize=6.5, color=GREY)
    fig.subplots_adjust(top=0.86, bottom=0.15)
    for suffix in ("png", "pdf", "svg"):
        kwargs: dict[str, object] = {"bbox_inches": "tight"}
        if suffix == "png":
            kwargs["dpi"] = 300
        fig.savefig(output_dir / f"{stem}.{suffix}", **kwargs)
    plt.close(fig)


def read_method(path: Path, label: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if frame.duplicated(KEYS).any():
        raise ValueError(f"Duplicate observations in {path}")
    keep = KEYS + [
        "corner_error",
        "repeatability",
        "inlier_ratio_gt",
        "num_matches",
        "num_inliers_gt",
        "target_ms",
    ]
    frame = frame[keep].copy()
    rename = {column: f"{label}_{column}" for column in keep if column not in KEYS}
    return frame.rename(columns=rename)


def load_full_data(root: Path) -> pd.DataFrame:
    files = {
        "xfeat": root / "baseline" / "xfeat_full_gate.csv",
        "seed0": root / "seed0" / "cirfeat_frequency_gated_full_gate.csv",
        "seed1": root / "seed1" / "cirfeat_frequency_gated_full_gate.csv",
        "seed2": root / "seed2" / "cirfeat_frequency_gated_full_gate.csv",
    }
    joined = read_method(files["xfeat"], "xfeat")
    for label in ("seed0", "seed1", "seed2"):
        joined = joined.merge(
            read_method(files[label], label),
            on=KEYS,
            how="inner",
            validate="one_to_one",
        )
    if len(joined) != 6380:
        raise ValueError(f"Expected 6380 paired observations, found {len(joined)}")
    for label in files:
        joined[f"{label}_auc10"] = auc10(joined[f"{label}_corner_error"])
    joined["cirfeat_mean_auc10"] = joined[
        ["seed0_auc10", "seed1_auc10", "seed2_auc10"]
    ].mean(axis=1)
    joined["mean_delta"] = joined["cirfeat_mean_auc10"] - joined["xfeat_auc10"]
    return joined


def sequence_cluster_interval(values: pd.Series, samples: int = 20_000) -> tuple[float, float]:
    sequence_means = values.groupby(level=0).mean().to_numpy()
    rng = np.random.default_rng(20260727)
    indices = rng.integers(0, len(sequence_means), size=(samples, len(sequence_means)))
    draws = sequence_means[indices].mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(low), float(high)


def plot_seed_forest(
    output_dir: Path, full_validation: dict[str, object], full: pd.DataFrame
) -> None:
    per_seed = full_validation["per_seed"]
    assert isinstance(per_seed, list)
    labels = ["Three-seed mean", "Seed 0", "Seed 1", "Seed 2"]
    means = [float(full_validation["mean_difference"])] + [
        float(item["mean_difference"]) for item in per_seed
    ]
    intervals = [list(full_validation["sequence_cluster_ci95"])] + [
        list(item["sequence_cluster_ci95"]) for item in per_seed
    ]
    y = np.arange(len(labels))[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for index, (yy, mean, bounds) in enumerate(zip(y, means, intervals, strict=True)):
        color = BLUE if index == 0 else SEED_COLORS[index - 1]
        ax.errorbar(
            mean,
            yy,
            xerr=[[mean - bounds[0]], [bounds[1] - mean]],
            fmt="o",
            color=color,
            ecolor=color,
            capsize=3,
            markersize=6,
            linewidth=1.6,
        )
        ax.text(bounds[1] + 0.00025, yy, f"{mean:+.4f}", va="center", fontsize=8)
    ax.axvline(0, color=INK, linewidth=1, linestyle="--")
    ax.set_yticks(y, labels)
    ax.set_xlabel("Paired change in AUC@10 versus XFeat")
    ax.grid(axis="y", visible=False)
    header(
        fig,
        "Seed-level robustness effect with sequence-clustered uncertainty",
        "All 116 HPatches sequences; 5,800 corrupted observations per method.",
    )
    save_figure(fig, output_dir, "fig01_seed_forest")


def corruption_summary(full: pd.DataFrame) -> pd.DataFrame:
    corrupted = full[full["corruption"] != "clean"].copy()
    summary = (
        corrupted.groupby("corruption", sort=False)
        .agg(
            xfeat_auc10=("xfeat_auc10", "mean"),
            cirfeat_auc10=("cirfeat_mean_auc10", "mean"),
            delta=("mean_delta", "mean"),
            xfeat_success10=("xfeat_corner_error", lambda x: np.mean(np.asarray(x) <= 10)),
            seed0_success10=("seed0_corner_error", lambda x: np.mean(np.asarray(x) <= 10)),
            seed1_success10=("seed1_corner_error", lambda x: np.mean(np.asarray(x) <= 10)),
            seed2_success10=("seed2_corner_error", lambda x: np.mean(np.asarray(x) <= 10)),
            xfeat_repeatability=("xfeat_repeatability", "mean"),
            seed0_repeatability=("seed0_repeatability", "mean"),
            seed1_repeatability=("seed1_repeatability", "mean"),
            seed2_repeatability=("seed2_repeatability", "mean"),
        )
        .reset_index()
    )
    summary["cirfeat_success10"] = summary[
        ["seed0_success10", "seed1_success10", "seed2_success10"]
    ].mean(axis=1)
    summary["cirfeat_repeatability"] = summary[
        ["seed0_repeatability", "seed1_repeatability", "seed2_repeatability"]
    ].mean(axis=1)
    return summary


def plot_corruption_delta(output_dir: Path, summary: pd.DataFrame) -> None:
    data = summary.sort_values("delta")
    colors = [ORANGE_LIGHT if value < 0 else BLUE for value in data["delta"]]
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    bars = ax.barh(
        [LABELS[value] for value in data["corruption"]],
        data["delta"],
        color=colors,
        edgecolor=[ORANGE if value < 0 else BLUE for value in data["delta"]],
        linewidth=0.9,
    )
    ax.axvline(0, color=INK, linewidth=1)
    ax.bar_label(bars, labels=[f"{value:+.4f}" for value in data["delta"]], padding=3, fontsize=7.5)
    ax.set_xlabel("Three-seed mean change in AUC@10")
    ax.grid(axis="y", visible=False)
    header(
        fig,
        "Robustness change by corruption",
        "Positive values favor CIR-Feat; negative values favor frozen XFeat.",
    )
    save_figure(fig, output_dir, "fig02_corruption_delta")


def plot_auc_dumbbell(output_dir: Path, summary: pd.DataFrame) -> None:
    data = summary.sort_values("xfeat_auc10")
    y = np.arange(len(data))
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.hlines(y, data["xfeat_auc10"], data["cirfeat_auc10"], color=LIGHT_GREY, linewidth=2)
    ax.scatter(data["xfeat_auc10"], y, color=GREY, s=35, label="XFeat", zorder=3)
    ax.scatter(data["cirfeat_auc10"], y, color=BLUE, s=38, label="CIR-Feat mean", zorder=3)
    ax.set_yticks(y, [LABELS[value] for value in data["corruption"]])
    ax.set_xlabel("AUC@10")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    header(
        fig,
        "AUC@10 by corruption",
        "Three-seed CIR-Feat mean compared with XFeat; 580 image pairs per condition.",
    )
    save_figure(fig, output_dir, "fig03_auc_by_corruption")


def plot_seed_heatmap(output_dir: Path, full: pd.DataFrame) -> None:
    corrupted = full[full["corruption"] != "clean"].copy()
    rows = []
    for corruption, group in corrupted.groupby("corruption", sort=False):
        for seed in ("seed0", "seed1", "seed2"):
            rows.append(
                {
                    "corruption": LABELS[corruption],
                    "seed": seed.replace("seed", "Seed "),
                    "delta": (group[f"{seed}_auc10"] - group["xfeat_auc10"]).mean(),
                }
            )
    matrix = pd.DataFrame(rows).pivot(index="corruption", columns="seed", values="delta")
    order = matrix.mean(axis=1).sort_values(ascending=False).index
    matrix = matrix.loc[order]
    limit = float(np.abs(matrix.to_numpy()).max())
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    sns.heatmap(
        matrix,
        cmap=sns.diverging_palette(30, 240, as_cmap=True),
        center=0,
        vmin=-limit,
        vmax=limit,
        annot=True,
        fmt="+.3f",
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"label": "Δ AUC@10"},
        ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    header(
        fig,
        "Seed-by-corruption effect matrix",
        "Cell values are paired AUC@10 changes relative to XFeat.",
    )
    save_figure(fig, output_dir, "fig04_seed_corruption_heatmap")


def plot_scope_forest(
    output_dir: Path,
    full_validation: dict[str, object],
    holdout_validation: dict[str, object],
) -> None:
    full_seed0 = full_validation["per_seed"][0]
    holdout_seed0 = holdout_validation["per_seed"][0]
    entries = [
        (
            "Full: three-seed mean",
            full_validation["mean_difference"],
            full_validation["hierarchical_sequence_seed_ci95"],
        ),
        (
            "Full: selected seed 0",
            full_seed0["mean_difference"],
            full_seed0["sequence_cluster_ci95"],
        ),
        (
            "Selection-excluded: mean",
            holdout_validation["mean_difference"],
            holdout_validation["hierarchical_sequence_seed_ci95"],
        ),
        (
            "Selection-excluded: seed 0",
            holdout_seed0["mean_difference"],
            holdout_seed0["sequence_cluster_ci95"],
        ),
    ]
    y = np.arange(len(entries))[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for yy, (label, mean, bounds) in zip(y, entries, strict=True):
        mean = float(mean)
        low, high = (float(value) for value in bounds)
        color = BLUE if "mean" in label else ORANGE
        ax.errorbar(
            mean,
            yy,
            xerr=[[mean - low], [high - mean]],
            fmt="o",
            color=color,
            ecolor=color,
            capsize=3,
            markersize=6,
        )
    ax.axvline(0, color=INK, linestyle="--", linewidth=1)
    ax.set_yticks(y, [item[0] for item in entries])
    ax.set_xlabel("Change in AUC@10")
    ax.grid(axis="y", visible=False)
    header(
        fig,
        "Sensitivity to selection overlap and seed aggregation",
        "Full: 116 sequences. Selection-excluded: 106 sequences after removing the 50 gate pairs.",
    )
    save_figure(fig, output_dir, "fig05_full_vs_holdout_forest")


def sequence_seed_frame(full: pd.DataFrame) -> pd.DataFrame:
    corrupted = full[full["corruption"] != "clean"].copy()
    rows = []
    for seed in ("seed0", "seed1", "seed2"):
        differences = corrupted[f"{seed}_auc10"] - corrupted["xfeat_auc10"]
        grouped = differences.groupby(corrupted["sequence"]).mean()
        rows.extend(
            {
                "sequence": sequence,
                "seed": seed.replace("seed", "Seed "),
                "delta": value,
            }
            for sequence, value in grouped.items()
        )
    return pd.DataFrame(rows)


def plot_sequence_distribution(output_dir: Path, sequence_seeds: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    sns.violinplot(
        data=sequence_seeds,
        x="seed",
        y="delta",
        color=BLUE_LIGHT,
        inner=None,
        linewidth=0.8,
        ax=ax,
    )
    sns.boxplot(
        data=sequence_seeds,
        x="seed",
        y="delta",
        width=0.18,
        color="white",
        fliersize=0,
        linewidth=1,
        ax=ax,
    )
    ax.axhline(0, color=INK, linestyle="--", linewidth=1)
    ax.set_xlabel("")
    ax.set_ylabel("Sequence-level mean Δ AUC@10")
    header(
        fig,
        "Distribution of effects across HPatches sequences",
        "Each violin contains 116 sequence means; box marks median and interquartile range.",
    )
    save_figure(fig, output_dir, "fig06_sequence_delta_distribution")


def sequence_comparison(full: pd.DataFrame) -> pd.DataFrame:
    corrupted = full[full["corruption"] != "clean"].copy()
    return (
        corrupted.groupby(["sequence", "sequence_type"])
        .agg(
            xfeat_auc10=("xfeat_auc10", "mean"),
            cirfeat_auc10=("cirfeat_mean_auc10", "mean"),
        )
        .reset_index()
        .assign(delta=lambda frame: frame["cirfeat_auc10"] - frame["xfeat_auc10"])
    )


def plot_sequence_scatter(output_dir: Path, sequence: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    styles = {"illumination": "o", "viewpoint": "^"}
    for sequence_type, group in sequence.groupby("sequence_type"):
        ax.scatter(
            group["xfeat_auc10"],
            group["cirfeat_auc10"],
            s=28,
            alpha=0.72,
            color=BLUE if sequence_type == "illumination" else ORANGE,
            marker=styles[sequence_type],
            edgecolor="white",
            linewidth=0.4,
            label=sequence_type.title(),
        )
    limits = [
        min(sequence["xfeat_auc10"].min(), sequence["cirfeat_auc10"].min()) - 0.02,
        1.01,
    ]
    ax.plot(limits, limits, color=INK, linestyle="--", linewidth=1, label="Equal performance")
    ax.set_xlim(limits)
    ax.set_ylim(limits)
    ax.set_xlabel("XFeat sequence AUC@10")
    ax.set_ylabel("CIR-Feat mean sequence AUC@10")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="lower right")
    header(
        fig,
        "Sequence-level robustness comparison",
        "One point per HPatches sequence; points above the diagonal favor CIR-Feat.",
    )
    save_figure(fig, output_dir, "fig07_sequence_scatter")


def plot_ranked_sequences(output_dir: Path, sequence: pd.DataFrame) -> None:
    ranked = sequence.sort_values("delta").reset_index(drop=True)
    x = np.arange(1, len(ranked) + 1)
    colors = np.where(ranked["delta"] >= 0, BLUE, ORANGE_LIGHT)
    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    ax.bar(x, ranked["delta"], width=1.0, color=colors, linewidth=0)
    ax.axhline(0, color=INK, linewidth=1)
    ax.set_xlabel("HPatches sequences ranked by effect")
    ax.set_ylabel("Mean Δ AUC@10")
    ax.set_xlim(0, len(ranked) + 1)
    positive_share = float((ranked["delta"] > 0).mean())
    ax.text(
        0.99,
        0.96,
        f"{positive_share:.0%} of sequences improve",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8,
    )
    header(
        fig,
        "Ranked sequence-level effects",
        "Three-seed mean; positive bars favor CIR-Feat and negative bars favor XFeat.",
    )
    save_figure(fig, output_dir, "fig08_ranked_sequence_delta")


def plot_error_ecdf(output_dir: Path, full: pd.DataFrame) -> None:
    corrupted = full[full["corruption"] != "clean"]
    thresholds = np.linspace(0, 20, 201)
    baseline_errors = corrupted["xfeat_corner_error"].to_numpy(float)
    seed_curves = []
    for seed in ("seed0", "seed1", "seed2"):
        errors = corrupted[f"{seed}_corner_error"].to_numpy(float)
        seed_curves.append(np.asarray([(errors <= threshold).mean() for threshold in thresholds]))
    mean_curve = np.mean(seed_curves, axis=0)
    min_curve = np.min(seed_curves, axis=0)
    max_curve = np.max(seed_curves, axis=0)
    baseline_curve = np.asarray(
        [(baseline_errors <= threshold).mean() for threshold in thresholds]
    )
    fig, ax = plt.subplots(figsize=(6.6, 4.5))
    ax.plot(thresholds, baseline_curve, color=GREY, linewidth=1.8, label="XFeat")
    ax.plot(thresholds, mean_curve, color=BLUE, linewidth=2, label="CIR-Feat mean")
    ax.fill_between(thresholds, min_curve, max_curve, color=BLUE_LIGHT, alpha=0.45, label="Seed range")
    ax.axvline(10, color=INK, linestyle=":", linewidth=1)
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Homography corner-error threshold (pixels)")
    ax.set_ylabel("Fraction of successful estimates")
    ax.legend(loc="lower right")
    header(
        fig,
        "Homography success curve under corruption",
        "All ten severity-5 corruptions pooled; shaded region spans the three CIR-Feat seeds.",
    )
    save_figure(fig, output_dir, "fig09_error_success_curve")


def plot_success_rates(output_dir: Path, summary: pd.DataFrame) -> None:
    data = summary.sort_values("xfeat_success10")
    y = np.arange(len(data))
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.hlines(y, data["xfeat_success10"], data["cirfeat_success10"], color=LIGHT_GREY, linewidth=2)
    ax.scatter(data["xfeat_success10"], y, color=GREY, s=35, label="XFeat")
    ax.scatter(data["cirfeat_success10"], y, color=BLUE, s=38, label="CIR-Feat mean")
    ax.set_yticks(y, [LABELS[value] for value in data["corruption"]])
    ax.set_xlabel("Success rate at 10 px")
    ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1))
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    header(
        fig,
        "Homography success rate by corruption",
        "A homography is successful when mean corner error is at most 10 pixels.",
    )
    save_figure(fig, output_dir, "fig10_success10_by_corruption")


def method_summary(full: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label in ("xfeat", "seed0", "seed1", "seed2"):
        clean = full[full["corruption"] == "clean"]
        corrupted = full[full["corruption"] != "clean"]
        rows.append(
            {
                "method": "XFeat" if label == "xfeat" else label.replace("seed", "Seed "),
                "clean_auc10": clean[f"{label}_auc10"].mean(),
                "corrupt_auc10": corrupted[f"{label}_auc10"].mean(),
                "median_ms": full[f"{label}_target_ms"].median(),
            }
        )
    return pd.DataFrame(rows)


def plot_clean_corrupt(output_dir: Path, methods: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    colors = [GREY] + SEED_COLORS
    for (_, row), color in zip(methods.iterrows(), colors, strict=True):
        ax.scatter(row["clean_auc10"], row["corrupt_auc10"], s=70, color=color, zorder=3)
        ax.annotate(
            row["method"],
            (row["clean_auc10"], row["corrupt_auc10"]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
        )
    ax.set_xlabel("Clean AUC@10")
    ax.set_ylabel("Corrupted AUC@10")
    ax.set_xlim(methods["clean_auc10"].min() - 0.003, methods["clean_auc10"].max() + 0.003)
    ax.set_ylim(methods["corrupt_auc10"].min() - 0.002, methods["corrupt_auc10"].max() + 0.002)
    header(
        fig,
        "Clean-preservation and robustness trade-off",
        "Higher is better on both axes; corrupted score pools ten severity-5 conditions.",
    )
    save_figure(fig, output_dir, "fig11_clean_corrupt_tradeoff")


def plot_latency_pareto(output_dir: Path, methods: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    colors = [GREY] + SEED_COLORS
    for (_, row), color in zip(methods.iterrows(), colors, strict=True):
        ax.scatter(row["median_ms"], row["corrupt_auc10"], s=70, color=color, zorder=3)
        ax.annotate(
            row["method"],
            (row["median_ms"], row["corrupt_auc10"]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
        )
    ax.set_xlabel("Median target inference time (ms)")
    ax.set_ylabel("Corrupted AUC@10")
    header(
        fig,
        "Accuracy–latency operating points",
        "Measured on the RTX 3090 evaluation run; lower latency and higher AUC@10 are preferred.",
    )
    save_figure(fig, output_dir, "fig12_latency_accuracy_pareto")


def read_overall(path: Path) -> list[dict[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return list(payload["overall_corrupted"])


def plot_ablation(output_dir: Path, project_root: Path) -> pd.DataFrame:
    original = read_overall(project_root / "outputs/vast_seed0/analysis/summary.json")
    improvements = read_overall(
        project_root / "outputs/vast_improvements/gate_analysis/summary.json"
    )
    hyper = read_overall(project_root / "outputs/vast_hyperparams/analysis/summary.json")
    selected = {
        "spatial": next(item for item in original if item["candidate"] == "spatial"),
        "frequency": next(item for item in original if item["candidate"] == "frequency"),
        "frequency_gated": next(
            item for item in original if item["candidate"] == "frequency_gated"
        ),
    }
    for item in improvements + hyper:
        selected[str(item["candidate"])] = item
    display = {
        "spatial": "Spatial",
        "frequency": "Haar",
        "frequency_gated": "Gated Haar",
        "dynamic": "Dynamic",
        "balanced": "Balanced",
        "local": "Local distill.",
        "multiscale": "Multiscale",
        "lr3e4": "LR 3e-4",
        "w64": "Width 64",
    }
    rows = [
        {
            "variant": display[name],
            "auc10": float(item["candidate_auc10"]),
            "delta": float(item["mean_difference"]),
            "ci_low": float(item["ci95_low"]),
            "ci_high": float(item["ci95_high"]),
            "champion": name == "frequency_gated",
        }
        for name, item in selected.items()
    ]
    frame = pd.DataFrame(rows).sort_values("auc10")
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    colors = [BLUE if value else BLUE_LIGHT for value in frame["champion"]]
    bars = ax.barh(frame["variant"], frame["auc10"], color=colors, edgecolor=BLUE)
    ax.axvline(0.7694881716061371, color=INK, linestyle="--", linewidth=1, label="XFeat")
    ax.set_xlim(0.764, 0.780)
    ax.set_xlabel("Gate AUC@10 (focused scale)")
    ax.bar_label(bars, labels=[f"{value:.4f}" for value in frame["auc10"]], padding=3, fontsize=7)
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    header(
        fig,
        "Adapter and training ablations on the selection gate",
        "Ten HPatches sequences, 500 corrupted observations per model; axis uses a focused scale.",
    )
    save_figure(
        fig,
        output_dir,
        "fig13_ablation_gate",
        source="Source: local gate experiments; ten sequences and severity 5.",
    )
    return frame


def plot_checkpoint_selection(output_dir: Path, project_root: Path) -> pd.DataFrame:
    items = read_overall(
        project_root / "outputs/vast_checkpoint_selection/analysis/summary.json"
    )
    keep = [item for item in items if item["candidate"] != "best_seed0"]
    display = {
        "best_seed1": "Seed 1 best",
        "last_seed1": "Seed 1 last",
        "best_seed2": "Seed 2 best",
        "last_seed2": "Seed 2 last",
    }
    frame = pd.DataFrame(
        {
            "checkpoint": [display[str(item["candidate"])] for item in keep],
            "auc10": [float(item["candidate_auc10"]) for item in keep],
            "type": ["Best" if "best" in str(item["candidate"]) else "Last" for item in keep],
        }
    )
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    y = np.arange(2)
    best = frame[frame["type"] == "Best"].set_index(
        frame[frame["type"] == "Best"]["checkpoint"].str.extract(r"Seed (\d)")[0]
    )
    last = frame[frame["type"] == "Last"].set_index(
        frame[frame["type"] == "Last"]["checkpoint"].str.extract(r"Seed (\d)")[0]
    )
    for index, seed in enumerate(("1", "2")):
        ax.plot(
            [last.loc[seed, "auc10"], best.loc[seed, "auc10"]],
            [index, index],
            color=LIGHT_GREY,
            linewidth=3,
        )
        ax.scatter(last.loc[seed, "auc10"], index, color=ORANGE, s=55, label="Last" if index == 0 else None)
        ax.scatter(best.loc[seed, "auc10"], index, color=BLUE, s=55, label="Best" if index == 0 else None)
    ax.set_yticks(y, ["Seed 1", "Seed 2"])
    ax.set_xlabel("Gate AUC@10")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    header(
        fig,
        "Best-versus-last checkpoint selection",
        "Validation-selected checkpoints outperform final-epoch checkpoints for both additional seeds.",
    )
    save_figure(
        fig,
        output_dir,
        "fig14_checkpoint_selection",
        source="Source: local checkpoint-selection gate evaluation.",
    )
    return frame


def plot_delta_ecdf(output_dir: Path, full: pd.DataFrame) -> None:
    corrupted = full[full["corruption"] != "clean"]
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    for seed, color in zip(("seed0", "seed1", "seed2"), SEED_COLORS, strict=True):
        values = (
            corrupted[f"{seed}_auc10"] - corrupted["xfeat_auc10"]
        ).sort_values().to_numpy()
        y = np.arange(1, len(values) + 1) / len(values)
        ax.plot(values, y, color=color, linewidth=1.4, label=seed.replace("seed", "Seed "))
    ax.axvline(0, color=INK, linestyle="--", linewidth=1)
    ax.set_xlim(-0.5, 0.5)
    ax.set_xlabel("Per-observation Δ AUC@10")
    ax.set_ylabel("Empirical cumulative probability")
    ax.legend(loc="lower right")
    header(
        fig,
        "Distribution of paired observation-level effects",
        "All 5,800 corrupted observations per seed; extremes are clipped only by the AUC definition.",
    )
    save_figure(fig, output_dir, "fig15_observation_delta_ecdf")


def plot_family_effects(output_dir: Path, summary: pd.DataFrame) -> pd.DataFrame:
    family_map = {
        "gaussian_noise": "Noise",
        "poisson_noise": "Noise",
        "motion_blur": "Blur",
        "defocus_blur": "Blur",
        "jpeg": "Compression / scale",
        "downsample": "Compression / scale",
        "low_light": "Photometric",
        "contrast_reduction": "Photometric",
        "brightness_reduction": "Photometric",
        "color_desaturation": "Photometric",
    }
    frame = summary.assign(family=summary["corruption"].map(family_map))
    families = frame.groupby("family", as_index=False)["delta"].mean().sort_values("delta")
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    colors = [ORANGE_LIGHT if value < 0 else BLUE for value in families["delta"]]
    bars = ax.barh(families["family"], families["delta"], color=colors, edgecolor=INK, linewidth=0.5)
    ax.axvline(0, color=INK, linewidth=1)
    ax.bar_label(bars, labels=[f"{value:+.4f}" for value in families["delta"]], padding=3, fontsize=8)
    ax.set_xlabel("Mean Δ AUC@10")
    ax.grid(axis="y", visible=False)
    header(
        fig,
        "Average effect by corruption family",
        "Family means summarize the ten severity-5 conditions; positive values favor CIR-Feat.",
    )
    save_figure(fig, output_dir, "fig16_corruption_family_effect")
    return families


def plot_uncertainty_methods(
    output_dir: Path,
    project_root: Path,
    full_validation: dict[str, object],
    holdout_validation: dict[str, object],
) -> None:
    naive = json.loads(
        (project_root / "outputs/vast_full_sharded/analysis/summary.json").read_text(
            encoding="utf-8"
        )
    )["overall_corrupted"][0]
    cluster = full_validation["per_seed"][0]
    holdout = holdout_validation["per_seed"][0]
    entries = [
        ("Row bootstrap", naive["mean_difference"], [naive["ci95_low"], naive["ci95_high"]]),
        (
            "Sequence bootstrap",
            cluster["mean_difference"],
            cluster["sequence_cluster_ci95"],
        ),
        (
            "Selection-excluded",
            holdout["mean_difference"],
            holdout["sequence_cluster_ci95"],
        ),
    ]
    y = np.arange(len(entries))[::-1]
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    for yy, (label, mean, bounds) in zip(y, entries, strict=True):
        mean = float(mean)
        low, high = (float(value) for value in bounds)
        ax.errorbar(
            mean,
            yy,
            xerr=[[mean - low], [high - mean]],
            fmt="o",
            color=BLUE if label != "Row bootstrap" else GREY,
            capsize=3,
            markersize=6,
        )
    ax.axvline(0, color=INK, linestyle="--", linewidth=1)
    ax.set_yticks(y, [entry[0] for entry in entries])
    ax.set_xlabel("Seed 0 change in AUC@10")
    ax.grid(axis="y", visible=False)
    header(
        fig,
        "Uncertainty sensitivity for the selected seed",
        "Cluster-aware and selection-excluded intervals are more conservative than row bootstrap.",
    )
    save_figure(fig, output_dir, "fig17_uncertainty_sensitivity")


def plot_clean_preservation(output_dir: Path, methods: pd.DataFrame) -> None:
    baseline = methods.iloc[0]
    candidates = methods.iloc[1:].copy()
    candidates["clean_delta"] = candidates["clean_auc10"] - baseline["clean_auc10"]
    candidates["corrupt_delta"] = candidates["corrupt_auc10"] - baseline["corrupt_auc10"]
    long = candidates.melt(
        id_vars="method",
        value_vars=["clean_delta", "corrupt_delta"],
        var_name="condition",
        value_name="delta",
    )
    long["condition"] = long["condition"].map(
        {"clean_delta": "Clean", "corrupt_delta": "Corrupted"}
    )
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    sns.pointplot(
        data=long,
        x="condition",
        y="delta",
        hue="method",
        palette=SEED_COLORS,
        markers=["o", "s", "^"],
        linestyles=["-", "--", ":"],
        errorbar=None,
        ax=ax,
    )
    ax.axhline(0, color=INK, linestyle="--", linewidth=1)
    ax.set_xlabel("")
    ax.set_ylabel("Δ AUC@10 versus XFeat")
    ax.legend(title="")
    header(
        fig,
        "Clean preservation across training seeds",
        "Each line links clean and pooled-corruption effects for one trained adapter.",
    )
    save_figure(fig, output_dir, "fig18_clean_preservation_by_seed")


def plot_win_rates(output_dir: Path, full: pd.DataFrame) -> pd.DataFrame:
    corrupted = full[full["corruption"] != "clean"].copy()
    tolerance = 1e-12
    corrupted["outcome"] = np.select(
        [
            corrupted["mean_delta"] > tolerance,
            corrupted["mean_delta"] < -tolerance,
        ],
        ["CIR-Feat better", "XFeat better"],
        default="Tie",
    )
    rates = (
        corrupted.groupby(["corruption", "outcome"]).size().unstack(fill_value=0)
        / corrupted.groupby("corruption").size().to_numpy()[:, None]
    )
    for column in ("CIR-Feat better", "Tie", "XFeat better"):
        if column not in rates:
            rates[column] = 0.0
    rates = rates[["XFeat better", "Tie", "CIR-Feat better"]]
    rates = rates.loc[summary_order_by_delta(full)]
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    left = np.zeros(len(rates))
    colors = [ORANGE_LIGHT, LIGHT_GREY, BLUE]
    for column, color in zip(rates.columns, colors, strict=True):
        ax.barh(
            [LABELS[value] for value in rates.index],
            rates[column],
            left=left,
            color=color,
            edgecolor="white",
            label=column,
        )
        left += rates[column].to_numpy()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1))
    ax.set_xlabel("Share of paired image observations")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.28))
    ax.grid(axis="y", visible=False)
    header(
        fig,
        "Paired win–tie–loss composition by corruption",
        "Outcome compares the three-seed mean AUC contribution with XFeat for each image pair.",
    )
    save_figure(fig, output_dir, "fig19_pairwise_win_rates")
    return rates.reset_index()


def summary_order_by_delta(full: pd.DataFrame) -> list[str]:
    corrupted = full[full["corruption"] != "clean"]
    return (
        corrupted.groupby("corruption")["mean_delta"].mean().sort_values().index.tolist()
    )


def plot_seed_agreement(output_dir: Path, full: pd.DataFrame) -> pd.DataFrame:
    corrupted = full[full["corruption"] != "clean"]
    rows = []
    for corruption, group in corrupted.groupby("corruption"):
        seed_deltas = [
            float((group[f"seed{index}_auc10"] - group["xfeat_auc10"]).mean())
            for index in range(3)
        ]
        rows.append(
            {
                "corruption": corruption,
                "positive_seeds": sum(value > 0 for value in seed_deltas),
                "mean_delta": np.mean(seed_deltas),
            }
        )
    frame = pd.DataFrame(rows).sort_values("mean_delta")
    fig, ax = plt.subplots(figsize=(6.7, 4.8))
    bars = ax.barh(
        [LABELS[value] for value in frame["corruption"]],
        frame["positive_seeds"],
        color=BLUE_LIGHT,
        edgecolor=BLUE,
    )
    ax.bar_label(bars, labels=[f"{value}/3" for value in frame["positive_seeds"]], padding=3)
    ax.set_xlim(0, 3.35)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xlabel("Seeds with positive mean effect")
    ax.grid(axis="y", visible=False)
    header(
        fig,
        "Directional agreement across training seeds",
        "Counts indicate how many of the three CIR-Feat seeds outperform XFeat per corruption.",
    )
    save_figure(fig, output_dir, "fig20_seed_direction_agreement")
    return frame


def plot_repeatability(output_dir: Path, summary: pd.DataFrame) -> None:
    data = summary.assign(
        repeatability_delta=lambda frame: frame["cirfeat_repeatability"]
        - frame["xfeat_repeatability"]
    ).sort_values("repeatability_delta")
    colors = [ORANGE_LIGHT if value < 0 else BLUE for value in data["repeatability_delta"]]
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    bars = ax.barh(
        [LABELS[value] for value in data["corruption"]],
        data["repeatability_delta"],
        color=colors,
        edgecolor=INK,
        linewidth=0.4,
    )
    ax.axvline(0, color=INK, linewidth=1)
    ax.bar_label(
        bars,
        labels=[f"{value:+.4f}" for value in data["repeatability_delta"]],
        padding=3,
        fontsize=7,
    )
    ax.set_xlabel("Change in repeatability")
    ax.grid(axis="y", visible=False)
    header(
        fig,
        "Keypoint repeatability change by corruption",
        "Three-seed mean minus XFeat; homography visibility and a 3-pixel threshold are used.",
    )
    save_figure(fig, output_dir, "fig21_repeatability_delta")


def write_chart_map(
    output_dir: Path,
    summary: pd.DataFrame,
    methods: pd.DataFrame,
    ablations: pd.DataFrame,
    checkpoints: pd.DataFrame,
    families: pd.DataFrame,
    win_rates: pd.DataFrame,
    seed_agreement: pd.DataFrame,
) -> None:
    summary.to_csv(output_dir / "source_corruption_summary.csv", index=False)
    methods.to_csv(output_dir / "source_method_summary.csv", index=False)
    ablations.to_csv(output_dir / "source_ablation_summary.csv", index=False)
    checkpoints.to_csv(output_dir / "source_checkpoint_summary.csv", index=False)
    families.to_csv(output_dir / "source_family_summary.csv", index=False)
    win_rates.to_csv(output_dir / "source_win_rates.csv", index=False)
    seed_agreement.to_csv(output_dir / "source_seed_agreement.csv", index=False)
    map_rows = [
        ("fig01", "Uncertainty & benchmark", "forest", "Seed stability and clustered CI"),
        ("fig02", "Comparison & ranking", "signed bar", "Corruption-specific mean effects"),
        ("fig03", "Comparison", "dumbbell", "Absolute AUC@10 by corruption"),
        ("fig04", "Matrix", "heatmap", "Seed-by-corruption heterogeneity"),
        ("fig05", "Uncertainty", "forest", "Full versus selection-excluded sensitivity"),
        ("fig06", "Distribution", "violin and box", "Sequence effect distribution"),
        ("fig07", "Relationship", "scatter", "Sequence-level baseline versus candidate"),
        ("fig08", "Distribution", "ranked bar", "Positive and negative sequence effects"),
        ("fig09", "Threshold curve", "ECDF", "Homography success across thresholds"),
        ("fig10", "Comparison", "dumbbell", "Success@10 by corruption"),
        ("fig11", "Relationship", "scatter", "Clean versus corrupted AUC"),
        ("fig12", "Relationship", "scatter", "Latency versus robustness"),
        ("fig13", "Comparison", "focused bar", "Adapter and training ablations"),
        ("fig14", "Comparison", "paired dot", "Best versus last checkpoint"),
        ("fig15", "Distribution", "ECDF", "Observation-level paired effects"),
        ("fig16", "Comparison", "signed bar", "Corruption-family effects"),
        ("fig17", "Uncertainty", "forest", "Bootstrap and selection sensitivity"),
        ("fig18", "Comparison", "slope", "Clean preservation by seed"),
        ("fig19", "Composition", "100% stacked bar", "Per-pair win/tie/loss"),
        ("fig20", "Agreement", "count bar", "Positive-effect seed count"),
        ("fig21", "Comparison", "signed bar", "Repeatability changes"),
    ]
    pd.DataFrame(
        map_rows,
        columns=["figure", "family", "type", "supported_claim"],
    ).to_csv(output_dir / "chart_map.csv", index=False)


def make_contact_sheet(output_dir: Path) -> None:
    paths = sorted(output_dir.glob("fig*.png"))
    cell_width, cell_height = 520, 360
    columns = 3
    rows = int(np.ceil(len(paths) / columns))
    sheet = Image.new("RGB", (columns * cell_width, rows * cell_height), "white")
    draw = ImageDraw.Draw(sheet)
    for index, path in enumerate(paths):
        image = Image.open(path).convert("RGB")
        image.thumbnail((cell_width - 20, cell_height - 45))
        image = ImageOps.expand(image, border=1, fill="#D1D5DB")
        x = (index % columns) * cell_width + (cell_width - image.width) // 2
        y = (index // columns) * cell_height + 25
        sheet.paste(image, (x, y))
        draw.text((index % columns * cell_width + 10, index // columns * cell_height + 7), path.stem, fill=INK)
    sheet.save(output_dir / "quantitative_contact_sheet.png", quality=92)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--output-dir", type=Path, default=Path("paper/figures/generated"))
    args = parser.parse_args()
    project_root = args.project_root.resolve()
    output_dir = (project_root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_style()

    results_root = project_root / "outputs/vast_full_sharded"
    full = load_full_data(results_root)
    full_validation = json.loads(
        (results_root / "analysis/multiseed_validation.json").read_text(encoding="utf-8")
    )
    holdout_validation = json.loads(
        (results_root / "analysis/multiseed_holdout_validation.json").read_text(
            encoding="utf-8"
        )
    )
    summary = corruption_summary(full)
    sequence_seeds = sequence_seed_frame(full)
    sequences = sequence_comparison(full)
    methods = method_summary(full)

    plot_seed_forest(output_dir, full_validation, full)
    plot_corruption_delta(output_dir, summary)
    plot_auc_dumbbell(output_dir, summary)
    plot_seed_heatmap(output_dir, full)
    plot_scope_forest(output_dir, full_validation, holdout_validation)
    plot_sequence_distribution(output_dir, sequence_seeds)
    plot_sequence_scatter(output_dir, sequences)
    plot_ranked_sequences(output_dir, sequences)
    plot_error_ecdf(output_dir, full)
    plot_success_rates(output_dir, summary)
    plot_clean_corrupt(output_dir, methods)
    plot_latency_pareto(output_dir, methods)
    ablations = plot_ablation(output_dir, project_root)
    checkpoints = plot_checkpoint_selection(output_dir, project_root)
    plot_delta_ecdf(output_dir, full)
    families = plot_family_effects(output_dir, summary)
    plot_uncertainty_methods(output_dir, project_root, full_validation, holdout_validation)
    plot_clean_preservation(output_dir, methods)
    win_rates = plot_win_rates(output_dir, full)
    seed_agreement = plot_seed_agreement(output_dir, full)
    plot_repeatability(output_dir, summary)
    write_chart_map(
        output_dir,
        summary,
        methods,
        ablations,
        checkpoints,
        families,
        win_rates,
        seed_agreement,
    )
    make_contact_sheet(output_dir)
    print(f"Generated 21 quantitative figures in PNG/PDF/SVG at {output_dir}")


if __name__ == "__main__":
    main()
