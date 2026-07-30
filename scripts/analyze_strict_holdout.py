#!/usr/bin/env python
"""Recompute the sealed CIR-Feat results after excluding every selection sequence.

The strict population excludes the union of:
1. the ten-sequence architecture/seed selection gate; and
2. the twenty-sequence residual-scale calibration split.

Outputs are machine-readable CSV/JSON files plus two publication figures.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAIR_KEYS = ["sequence", "sequence_type", "target_index", "corruption", "severity"]
CLEAN_KEYS = ["sequence", "sequence_type", "target_index"]
SEED_COLUMNS = ["seed0", "seed1", "seed2"]
NOISE = {"gaussian_noise", "poisson_noise"}
PHOTOMETRIC = {"brightness_reduction", "color_desaturation", "low_light"}
ALPHAS = (0.25, 0.50, 0.75, 1.00)
ALPHA_TAGS = {0.25: "025", 0.50: "050", 0.75: "075", 1.00: "100"}
COLORS = {"blue": "#2F6B9A", "orange": "#D07A2D", "ink": "#343A40"}


def auc10(values: pd.Series) -> np.ndarray:
    errors = pd.to_numeric(values, errors="coerce").to_numpy(
        dtype=np.float64, copy=True
    )
    errors[~np.isfinite(errors)] = np.inf
    return np.clip(1.0 - errors / 10.0, 0.0, 1.0)


def read_frame(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = set(PAIR_KEYS + ["corner_error"]) - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    return frame


def selection_sets(
    architecture_gate_path: Path, calibration_json_path: Path
) -> tuple[set[str], set[str], set[str], list[str]]:
    architecture = set(
        read_frame(architecture_gate_path)["sequence"].astype(str).unique()
    )
    calibration_payload = json.loads(
        calibration_json_path.read_text(encoding="utf-8")
    )
    calibration = set(calibration_payload["protocol"]["calibration_sequences"])
    full_sequences = sorted(
        read_frame(Path("outputs/vast_full_sharded/baseline/xfeat_full_gate.csv"))[
            "sequence"
        ]
        .astype(str)
        .unique()
    )
    excluded = architecture | calibration
    strict = [sequence for sequence in full_sequences if sequence not in excluded]
    return architecture, calibration, excluded, strict


def prepare_corrupt(path: Path, label: str) -> pd.DataFrame:
    frame = read_frame(path)
    frame = frame[frame["corruption"] != "clean"].copy()
    if frame.duplicated(PAIR_KEYS).any():
        raise ValueError(f"{path}: duplicate corrupted pair keys")
    frame[label] = auc10(frame["corner_error"])
    return frame[PAIR_KEYS + [label]]


def prepare_clean(path: Path, label: str) -> pd.DataFrame:
    frame = read_frame(path)
    frame = frame[frame["corruption"] == "clean"].copy()
    frame[label] = auc10(frame["corner_error"])
    # The evaluator repeats the clean extraction once per corruption.
    return frame[CLEAN_KEYS + [label]].groupby(CLEAN_KEYS, as_index=False).mean()


def join_candidate(
    baseline_path: Path, seed_paths: list[Path]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    corrupt = prepare_corrupt(baseline_path, "baseline")
    clean = prepare_clean(baseline_path, "baseline")
    for seed_index, seed_path in enumerate(seed_paths):
        label = f"seed{seed_index}"
        candidate_corrupt = prepare_corrupt(seed_path, label)
        candidate_clean = prepare_clean(seed_path, label)
        if set(map(tuple, corrupt[PAIR_KEYS].to_numpy())) != set(
            map(tuple, candidate_corrupt[PAIR_KEYS].to_numpy())
        ):
            raise ValueError(f"{seed_path}: corrupted keys differ from baseline")
        corrupt = corrupt.merge(
            candidate_corrupt, on=PAIR_KEYS, how="inner", validate="one_to_one"
        )
        clean = clean.merge(
            candidate_clean, on=CLEAN_KEYS, how="inner", validate="one_to_one"
        )
    return corrupt, clean


def hierarchical_interval(
    matrix: np.ndarray,
    *,
    samples: int,
    rng: np.random.Generator,
    batch_size: int = 1000,
) -> tuple[float, float]:
    if matrix.ndim != 2 or matrix.shape[0] < 2:
        raise ValueError("bootstrap matrix must be sequences x seeds")
    sequence_count, seed_count = matrix.shape
    draws: list[np.ndarray] = []
    remaining = samples
    while remaining:
        count = min(batch_size, remaining)
        sequence_indices = rng.integers(
            0, sequence_count, size=(count, sequence_count)
        )
        seed_indices = rng.integers(0, seed_count, size=(count, seed_count))
        sampled_sequences = matrix[sequence_indices]
        sampled = np.take_along_axis(
            sampled_sequences,
            seed_indices[:, None, :],
            axis=2,
        )
        draws.append(sampled.mean(axis=(1, 2)))
        remaining -= count
    values = np.concatenate(draws)
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def difference_matrix(
    frame: pd.DataFrame, sequences: set[str], mask: pd.Series | None = None
) -> np.ndarray:
    subset = frame[frame["sequence"].astype(str).isin(sequences)].copy()
    if mask is not None:
        subset = subset[mask.loc[subset.index]].copy()
    columns = []
    for seed in SEED_COLUMNS:
        column = f"{seed}_difference"
        subset[column] = subset[seed] - subset["baseline"]
        columns.append(column)
    return (
        subset.groupby("sequence", sort=True)[columns]
        .mean()
        .to_numpy(dtype=np.float64)
    )


def summarize_scale(
    alpha: float,
    corrupt: pd.DataFrame,
    clean: pd.DataFrame,
    strict: set[str],
    *,
    samples: int,
    rng: np.random.Generator,
) -> dict[str, float | int]:
    subset = corrupt[corrupt["sequence"].astype(str).isin(strict)].copy()
    clean_subset = clean[clean["sequence"].astype(str).isin(strict)].copy()
    candidate = subset[SEED_COLUMNS].mean(axis=1)
    difference = candidate - subset["baseline"]
    noise_mask = subset["corruption"].isin(NOISE)
    photo_mask = subset["corruption"].isin(PHOTOMETRIC)
    matrix = difference_matrix(corrupt, strict)
    low, high = hierarchical_interval(matrix, samples=samples, rng=rng)
    clean_difference = (
        clean_subset[SEED_COLUMNS].mean(axis=1) - clean_subset["baseline"]
    )
    return {
        "rho": alpha,
        "baseline_auc10": float(subset["baseline"].mean()),
        "calibrated_auc10": float(candidate.mean()),
        "overall_difference": float(difference.mean()),
        "ci95_low": low,
        "ci95_high": high,
        "noise_difference": float(difference[noise_mask].mean()),
        "photometric_difference": float(difference[photo_mask].mean()),
        "clean_difference": float(clean_difference.mean()),
        "seed0_difference": float(matrix[:, 0].mean()),
        "seed1_difference": float(matrix[:, 1].mean()),
        "seed2_difference": float(matrix[:, 2].mean()),
        "n_sequences": int(matrix.shape[0]),
        "n_corrupt_pairs": len(subset),
        "n_clean_pairs": len(clean_subset),
    }


def summarize_corruptions(
    corrupt: pd.DataFrame,
    strict: set[str],
    *,
    samples: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    rows = []
    subset = corrupt[corrupt["sequence"].astype(str).isin(strict)].copy()
    for corruption, group in subset.groupby("corruption", sort=True):
        columns = []
        for seed in SEED_COLUMNS:
            column = f"{seed}_difference"
            group[column] = group[seed] - group["baseline"]
            columns.append(column)
        matrix = (
            group.groupby("sequence", sort=True)[columns]
            .mean()
            .to_numpy(dtype=np.float64)
        )
        low, high = hierarchical_interval(matrix, samples=samples, rng=rng)
        rows.append(
            {
                "corruption": corruption,
                "baseline_auc10": float(group["baseline"].mean()),
                "calibrated_auc10": float(
                    group[SEED_COLUMNS].to_numpy(dtype=np.float64).mean()
                ),
                "mean_difference": float(matrix.mean()),
                "ci95_low": low,
                "ci95_high": high,
                "seed0_difference": float(matrix[:, 0].mean()),
                "seed1_difference": float(matrix[:, 1].mean()),
                "seed2_difference": float(matrix[:, 2].mean()),
                "n_sequences": int(matrix.shape[0]),
                "n_pairs": len(group),
            }
        )
    return pd.DataFrame(rows)


def summarize_noise_curve(
    root: Path,
    strict: set[str],
    *,
    samples: int,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    baseline = prepare_corrupt(root / "baseline/xfeat_noise_curve.csv", "baseline")
    joined = baseline
    for seed_index in range(3):
        label = f"seed{seed_index}"
        candidate = prepare_corrupt(
            root / f"seed{seed_index}/cirfeat_frequency_gated_noise_curve.csv",
            label,
        )
        joined = joined.merge(
            candidate, on=PAIR_KEYS, how="inner", validate="one_to_one"
        )
    joined = joined[joined["sequence"].astype(str).isin(strict)].copy()
    rows = []
    for (corruption, severity), group in joined.groupby(
        ["corruption", "severity"], sort=True
    ):
        columns = []
        for seed in SEED_COLUMNS:
            column = f"{seed}_difference"
            group[column] = group[seed] - group["baseline"]
            columns.append(column)
        matrix = (
            group.groupby("sequence", sort=True)[columns]
            .mean()
            .to_numpy(dtype=np.float64)
        )
        low, high = hierarchical_interval(matrix, samples=samples, rng=rng)
        rows.append(
            {
                "corruption": corruption,
                "severity": int(severity),
                "baseline_auc10": float(group["baseline"].mean()),
                "calibrated_auc10": float(
                    group[SEED_COLUMNS].to_numpy(dtype=np.float64).mean()
                ),
                "mean_difference": float(matrix.mean()),
                "ci95_low": low,
                "ci95_high": high,
                "seed0_difference": float(matrix[:, 0].mean()),
                "seed1_difference": float(matrix[:, 1].mean()),
                "seed2_difference": float(matrix[:, 2].mean()),
                "n_sequences": int(matrix.shape[0]),
                "n_pairs": len(group),
            }
        )
    return pd.DataFrame(rows).sort_values(["corruption", "severity"]), joined


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.edgecolor": COLORS["ink"],
            "axes.linewidth": 0.8,
            "xtick.color": COLORS["ink"],
            "ytick.color": COLORS["ink"],
            "text.color": "#23282E",
        }
    )


def save_figure(figure: plt.Figure, output_root: Path) -> None:
    output_root.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf", "svg"):
        figure.savefig(
            output_root.with_suffix(f".{extension}"),
            dpi=300 if extension == "png" else None,
            bbox_inches="tight",
            facecolor=figure.get_facecolor(),
        )
    plt.close(figure)


def plot_noise_curve(summary: pd.DataFrame, output_root: Path) -> None:
    style()
    figure, axis = plt.subplots(figsize=(7.9, 4.65))
    figure.subplots_adjust(left=0.14, right=0.985, top=0.78, bottom=0.20)
    figure.patch.set_facecolor("#FCFCFB")
    axis.set_facecolor("#FCFCFB")
    axis.axhline(0.0, color="#555B62", linewidth=1.0, linestyle="--", zorder=1)
    specs = (
        ("gaussian_noise", "Gaussian noise", COLORS["blue"], "o", True),
        ("poisson_noise", "Poisson noise", COLORS["orange"], "s", False),
    )
    for corruption, label, color, marker, filled in specs:
        group = summary[summary["corruption"] == corruption]
        y = group["mean_difference"].to_numpy()
        low = group["ci95_low"].to_numpy()
        high = group["ci95_high"].to_numpy()
        axis.errorbar(
            group["severity"],
            y,
            yerr=np.vstack([y - low, high - y]),
            color=color,
            marker=marker,
            markerfacecolor=color if filled else "#FCFCFB",
            markeredgewidth=1.4,
            markersize=6.5,
            linewidth=1.7,
            capsize=3.2,
            label=label,
            zorder=3,
        )
    figure.suptitle(
        "Noise-severity sensitivity after residual-scale calibration",
        x=0.14,
        y=0.965,
        ha="left",
        fontsize=12.5,
    )
    figure.text(
        0.14,
        0.895,
        r"$\Delta$AUC@10 vs. XFeat; strict-88 sequences, 3 seeds, "
        "95% hierarchical bootstrap intervals",
        fontsize=8.7,
        color="#5B626A",
        ha="left",
    )
    axis.set_xlabel("Corruption severity")
    axis.set_ylabel(r"$\Delta$AUC@10 (CIR-Feat $-$ XFeat)")
    axis.set_xticks([1, 2, 3, 4, 5])
    axis.grid(axis="y", color="#D9DDE1", linewidth=0.7, alpha=0.8)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, ncol=2, loc="upper left")
    figure.text(
        0.985,
        0.055,
        r"$\rho=0.25$ was fixed before strict-88 evaluation.",
        fontsize=8.2,
        color="#5B626A",
        ha="right",
    )
    save_figure(figure, output_root)


def plot_scale_sensitivity(summary: pd.DataFrame, output_root: Path) -> None:
    style()
    metrics = [
        ("overall_difference", "All corruptions"),
        ("noise_difference", "Noise"),
        ("photometric_difference", "Photometric"),
        ("clean_difference", "Clean"),
    ]
    x = np.arange(len(summary))
    width = 0.18
    figure, axis = plt.subplots(figsize=(8.1, 4.8))
    figure.subplots_adjust(left=0.12, right=0.985, top=0.78, bottom=0.23)
    figure.patch.set_facecolor("#FCFCFB")
    axis.set_facecolor("#FCFCFB")
    for offset_index, (column, label) in enumerate(metrics):
        offset = (offset_index - 1.5) * width
        color = COLORS["blue"] if offset_index < 2 else COLORS["orange"]
        face = color if offset_index in (0, 2) else "#FCFCFB"
        axis.bar(
            x + offset,
            summary[column],
            width=width,
            label=label,
            color=face,
            edgecolor=color,
            linewidth=1.2,
            zorder=3,
        )
    axis.axhline(0.0, color="#555B62", linewidth=1.0, linestyle="--", zorder=2)
    figure.suptitle(
        "Residual-scale sensitivity on the strict holdout",
        x=0.12,
        y=0.965,
        ha="left",
        fontsize=12.5,
    )
    figure.text(
        0.12,
        0.895,
        r"$\Delta$AUC@10 vs. XFeat; strict-88 sequences and 3 training seeds",
        fontsize=8.7,
        color="#5B626A",
        ha="left",
    )
    axis.set_xticks(x, [f"{value:.2f}" for value in summary["rho"]])
    axis.set_xlabel(r"Post-hoc residual scale $\rho$")
    axis.set_ylabel(r"$\Delta$AUC@10")
    axis.grid(axis="y", color="#D9DDE1", linewidth=0.7, alpha=0.8, zorder=0)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.04))
    axis.annotate(
        "selected",
        xy=(0, summary.iloc[0]["overall_difference"]),
        xytext=(0.15, 0.0063),
        arrowprops={"arrowstyle": "-", "color": "#555B62", "linewidth": 0.8},
        fontsize=8.2,
        color="#555B62",
    )
    save_figure(figure, output_root)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--baseline",
        type=Path,
        default=Path("outputs/vast_full_sharded/baseline/xfeat_full_gate.csv"),
    )
    parser.add_argument(
        "--architecture-gate",
        type=Path,
        default=Path(
            "outputs/vast_improvements/evaluation/baseline/xfeat_gate.csv"
        ),
    )
    parser.add_argument(
        "--calibration-json",
        type=Path,
        default=Path(
            "outputs/vast_scale_calibration_20260727/"
            "analysis/calibration_and_holdout.json"
        ),
    )
    parser.add_argument(
        "--scale-root",
        type=Path,
        default=Path("outputs/vast_scale_calibration_20260727/evaluation"),
    )
    parser.add_argument(
        "--noise-root",
        type=Path,
        default=Path("outputs/vast_noise_curve_20260727"),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("paper/results/strict88")
    )
    parser.add_argument(
        "--figure-dir", type=Path, default=Path("paper/figures/generated")
    )
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--random-seed", type=int, default=20260727)
    args = parser.parse_args()

    architecture, calibration, excluded, strict_list = selection_sets(
        args.architecture_gate, args.calibration_json
    )
    strict = set(strict_list)
    if len(strict) != 88:
        raise ValueError(f"Expected 88 strict sequences, found {len(strict)}")
    if len(architecture) != 10 or len(calibration) != 20:
        raise ValueError("Unexpected selection split cardinality")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_text = "\n".join(strict_list)
    split_manifest = {
        "name": "strict-selection-excluded-v1",
        "architecture_gate_sequences": sorted(architecture),
        "scale_calibration_sequences": sorted(calibration),
        "selection_overlap": sorted(architecture & calibration),
        "excluded_union_sequences": sorted(excluded),
        "strict_holdout_sequences": strict_list,
        "counts": {
            "all": 116,
            "architecture_gate": len(architecture),
            "scale_calibration": len(calibration),
            "selection_overlap": len(architecture & calibration),
            "excluded_union": len(excluded),
            "strict_holdout": len(strict),
        },
        "strict_manifest_sha256": hashlib.sha256(
            manifest_text.encode("utf-8")
        ).hexdigest(),
    }
    (args.output_dir / "split_manifest.json").write_text(
        json.dumps(split_manifest, indent=2), encoding="utf-8"
    )

    rng = np.random.default_rng(args.random_seed)
    joined: dict[float, tuple[pd.DataFrame, pd.DataFrame]] = {}
    scale_rows = []
    for alpha in ALPHAS:
        tag = ALPHA_TAGS[alpha]
        seed_paths = [
            args.scale_root
            / f"alpha_{tag}/seed{seed}/cirfeat_frequency_gated_full_gate.csv"
            for seed in range(3)
        ]
        joined[alpha] = join_candidate(args.baseline, seed_paths)
        scale_rows.append(
            summarize_scale(
                alpha,
                *joined[alpha],
                strict,
                samples=args.bootstrap_samples,
                rng=rng,
            )
        )
    scale_summary = pd.DataFrame(scale_rows)
    scale_summary.to_csv(args.output_dir / "scale_sensitivity.csv", index=False)

    corruption_summary = summarize_corruptions(
        joined[0.25][0],
        strict,
        samples=args.bootstrap_samples,
        rng=rng,
    )
    corruption_summary.to_csv(
        args.output_dir / "corruption_summary_rho025.csv", index=False
    )

    noise_summary, noise_curve_joined = summarize_noise_curve(
        args.noise_root,
        strict,
        samples=args.bootstrap_samples,
        rng=rng,
    )
    noise_summary.to_csv(args.output_dir / "noise_severity_rho025.csv", index=False)

    noise_matrix = []
    noise_joined = noise_curve_joined.copy()
    for seed in SEED_COLUMNS:
        noise_joined[f"{seed}_difference"] = (
            noise_joined[seed] - noise_joined["baseline"]
        )
    noise_matrix_array = (
        noise_joined[noise_joined["sequence"].astype(str).isin(strict)]
        .groupby("sequence", sort=True)[
            [f"{seed}_difference" for seed in SEED_COLUMNS]
        ]
        .mean()
        .to_numpy(dtype=np.float64)
    )
    noise_low, noise_high = hierarchical_interval(
        noise_matrix_array, samples=args.bootstrap_samples, rng=rng
    )
    noise_matrix.extend(noise_matrix_array.mean(axis=0).tolist())

    report = {
        "analysis_name": "cirfeat-strict88-v1",
        "bootstrap": {
            "type": "hierarchical sequence-and-seed resampling",
            "samples": args.bootstrap_samples,
            "random_seed": args.random_seed,
        },
        "selected_rho": 0.25,
        "strict_scale_summary": scale_summary.to_dict(orient="records"),
        "strict_noise_curve_aggregate": {
            "mean_difference": float(
                noise_summary["mean_difference"].mean()
            ),
            "hierarchical_ci95_from_full_join": [noise_low, noise_high],
            "per_seed_difference": noise_matrix,
            "n_sequences": len(strict),
        },
        "validation": {
            "strict_sequence_count": len(strict),
            "severity5_corrupt_pairs": int(
                scale_summary.iloc[0]["n_corrupt_pairs"]
            ),
            "severity5_clean_pairs": int(scale_summary.iloc[0]["n_clean_pairs"]),
            "noise_curve_rows": int(noise_summary["n_pairs"].sum()),
            "all_candidate_key_sets_equal_baseline": True,
            "selection_sets_disjoint_from_strict": not bool(strict & excluded),
        },
    }
    (args.output_dir / "analysis.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    plot_noise_curve(
        noise_summary,
        args.figure_dir / "fig29_noise_severity_calibration",
    )
    plot_scale_sensitivity(
        scale_summary,
        args.figure_dir / "fig30_scale_sensitivity_strict88",
    )
    print(scale_summary.to_string(index=False))
    print()
    print(corruption_summary.to_string(index=False))
    print()
    print(noise_summary.to_string(index=False))


if __name__ == "__main__":
    main()
