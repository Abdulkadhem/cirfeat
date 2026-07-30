#!/usr/bin/env python
"""Generate the sealed holdout noise-severity figure for the paper."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAIR_KEYS = ["sequence", "sequence_type", "target_index", "corruption", "severity"]
COLORS = {"gaussian_noise": "#2F6B9A", "poisson_noise": "#D07A2D"}
LABELS = {"gaussian_noise": "Gaussian noise", "poisson_noise": "Poisson noise"}
MARKERS = {"gaussian_noise": "o", "poisson_noise": "s"}


def auc10(values: pd.Series) -> np.ndarray:
    errors = pd.to_numeric(values, errors="coerce").to_numpy(
        dtype=np.float64, copy=True
    )
    errors[~np.isfinite(errors)] = np.inf
    return np.clip(1.0 - errors / 10.0, 0.0, 1.0)


def hierarchical_interval(
    matrix: np.ndarray, *, samples: int, rng: np.random.Generator
) -> tuple[float, float]:
    sequence_count, seed_count = matrix.shape
    draws = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        sequence_indices = rng.integers(0, sequence_count, sequence_count)
        seed_indices = rng.integers(0, seed_count, seed_count)
        draws[index] = matrix[sequence_indices][:, seed_indices].mean()
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(low), float(high)


def build_summary(
    root: Path,
    split_json: Path,
    *,
    bootstrap_samples: int,
    random_seed: int,
) -> pd.DataFrame:
    protocol = json.loads(split_json.read_text(encoding="utf-8"))
    excluded = set(protocol["protocol"]["calibration_sequences"])
    baseline = pd.read_csv(root / "baseline/xfeat_noise_curve.csv")
    baseline = baseline[baseline["corruption"] != "clean"].copy()
    baseline = baseline[~baseline["sequence"].astype(str).isin(excluded)]
    baseline["baseline"] = auc10(baseline["corner_error"])
    joined = baseline[PAIR_KEYS + ["baseline"]]
    for seed in range(3):
        candidate = pd.read_csv(
            root / f"seed{seed}/cirfeat_frequency_gated_noise_curve.csv"
        )
        candidate = candidate[candidate["corruption"] != "clean"].copy()
        candidate[f"seed{seed}"] = auc10(candidate["corner_error"])
        joined = joined.merge(
            candidate[PAIR_KEYS + [f"seed{seed}"]],
            on=PAIR_KEYS,
            how="inner",
            validate="one_to_one",
        )
    rng = np.random.default_rng(random_seed)
    rows = []
    for (corruption, severity), group in joined.groupby(
        ["corruption", "severity"], sort=True
    ):
        difference_columns = []
        for seed in range(3):
            column = f"seed{seed}_difference"
            group[column] = group[f"seed{seed}"] - group["baseline"]
            difference_columns.append(column)
        matrix = (
            group.groupby("sequence", sort=True)[difference_columns]
            .mean()
            .to_numpy(dtype=np.float64)
        )
        low, high = hierarchical_interval(
            matrix, samples=bootstrap_samples, rng=rng
        )
        rows.append(
            {
                "corruption": corruption,
                "severity": int(severity),
                "baseline_auc10": float(group["baseline"].mean()),
                "calibrated_auc10": float(
                    group[["seed0", "seed1", "seed2"]]
                    .to_numpy(dtype=np.float64)
                    .mean()
                ),
                "mean_difference": float(matrix.mean()),
                "ci95_low": low,
                "ci95_high": high,
                "seed0_difference": float(matrix[:, 0].mean()),
                "seed1_difference": float(matrix[:, 1].mean()),
                "seed2_difference": float(matrix[:, 2].mean()),
                "n_sequences": int(matrix.shape[0]),
                "n_pairs": int(len(group)),
            }
        )
    return pd.DataFrame(rows).sort_values(["corruption", "severity"])


def plot(summary: pd.DataFrame, output_root: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "axes.edgecolor": "#353B42",
            "axes.linewidth": 0.8,
            "xtick.color": "#353B42",
            "ytick.color": "#353B42",
            "text.color": "#23282E",
        }
    )
    figure, axis = plt.subplots(figsize=(8.2, 4.9))
    figure.subplots_adjust(left=0.13, right=0.985, top=0.79, bottom=0.20)
    figure.patch.set_facecolor("#FCFCFB")
    axis.set_facecolor("#FCFCFB")
    axis.axhline(0.0, color="#555B62", linewidth=1.0, linestyle="--", zorder=1)
    for corruption in ("gaussian_noise", "poisson_noise"):
        group = summary[summary["corruption"] == corruption]
        y = group["mean_difference"].to_numpy()
        low = group["ci95_low"].to_numpy()
        high = group["ci95_high"].to_numpy()
        axis.errorbar(
            group["severity"],
            y,
            yerr=np.vstack([y - low, high - y]),
            color=COLORS[corruption],
            marker=MARKERS[corruption],
            markerfacecolor=(
                COLORS[corruption] if corruption == "gaussian_noise" else "#FCFCFB"
            ),
            markeredgewidth=1.5,
            markersize=7,
            linewidth=1.8,
            capsize=3.5,
            label=LABELS[corruption],
            zorder=3,
        )
    figure.suptitle(
        "CIR-Feat residual-scale calibration across noise severity",
        x=0.13,
        y=0.965,
        ha="left",
        fontsize=13,
        color="#23282E",
    )
    figure.text(
        0.13,
        0.91,
        "ΔAUC@10 versus XFeat; 96 held-out sequences, 3 seeds, "
        "95% hierarchical bootstrap intervals",
        fontsize=9,
        color="#5B626A",
        ha="left",
    )
    axis.set_xlabel("Corruption severity")
    axis.set_ylabel("ΔAUC@10 (calibrated CIR-Feat − XFeat)")
    axis.set_xticks([1, 2, 3, 4, 5])
    axis.grid(axis="y", color="#D9DDE1", linewidth=0.7, alpha=0.8)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.legend(frameon=False, ncol=2, loc="upper left")
    figure.text(
        0.985,
        0.055,
        "Selection α=0.25 was fixed on a disjoint 20-sequence calibration split.",
        fontsize=8.5,
        color="#5B626A",
        ha="right",
    )
    output_root.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf", "svg"):
        figure.savefig(
            output_root.with_suffix(f".{extension}"),
            dpi=300 if extension == "png" else None,
            bbox_inches="tight",
            facecolor=figure.get_facecolor(),
        )
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path, default=Path("outputs/vast_noise_curve_20260727")
    )
    parser.add_argument(
        "--split-json",
        type=Path,
        default=Path(
            "outputs/vast_scale_calibration_20260727/"
            "analysis/calibration_and_holdout.json"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("paper/figures/generated/fig29_noise_severity_calibration"),
    )
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--random-seed", type=int, default=20260727)
    args = parser.parse_args()
    summary = build_summary(
        args.root,
        args.split_json,
        bootstrap_samples=args.bootstrap_samples,
        random_seed=args.random_seed,
    )
    summary.to_csv(args.output_root.with_name("source_noise_severity_calibration.csv"), index=False)
    plot(summary, args.output_root)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
