#!/usr/bin/env python
"""Analyze the final paired CIR-Feat Vast.ai evaluations.

The script treats AUC@10 as the mean clipped contribution
``clip(1 - corner_error / 10, 0, 1)`` and clusters uncertainty by HPatches
sequence. It keeps the complete three-seed run, the adaptive calibrator, and
the time-budgeted extra seeds as separate evidence tiers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PAIR_KEYS = [
    "sequence",
    "sequence_type",
    "target_index",
    "corruption",
    "severity",
]
METRICS = ["auc10", "inlier_ratio_gt", "repeatability"]


def auc10(values: pd.Series) -> np.ndarray:
    errors = pd.to_numeric(values, errors="coerce").to_numpy(
        dtype=np.float64, copy=True
    )
    errors[~np.isfinite(errors)] = np.inf
    return np.clip(1.0 - errors / 10.0, 0.0, 1.0)


def read_eval(path: Path, label: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = set(PAIR_KEYS + ["corner_error", "inlier_ratio_gt", "repeatability"])
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing {sorted(missing)}")
    if frame.duplicated(PAIR_KEYS).any():
        raise ValueError(f"{path}: duplicate paired keys")
    frame = frame.copy()
    frame["auc10"] = auc10(frame["corner_error"])
    frame["success5"] = (frame["corner_error"] <= 5).astype(float)
    frame["success10"] = (frame["corner_error"] <= 10).astype(float)
    frame["model"] = label
    return frame


def merge_models(
    baseline: pd.DataFrame,
    fixed_seeds: list[pd.DataFrame],
    adaptive: pd.DataFrame,
) -> pd.DataFrame:
    keep = PAIR_KEYS + [
        "auc10",
        "corner_error",
        "inlier_ratio_gt",
        "repeatability",
        "success5",
        "success10",
        "target_ms",
    ]
    joined = baseline[keep].rename(
        columns={column: f"baseline_{column}" for column in keep if column not in PAIR_KEYS}
    )
    for index, frame in enumerate(fixed_seeds):
        renamed = frame[keep].rename(
            columns={
                column: f"seed{index}_{column}"
                for column in keep
                if column not in PAIR_KEYS
            }
        )
        joined = joined.merge(renamed, on=PAIR_KEYS, how="inner", validate="one_to_one")
    renamed_adaptive = adaptive[keep].rename(
        columns={
            column: f"adaptive_{column}"
            for column in keep
            if column not in PAIR_KEYS
        }
    )
    joined = joined.merge(
        renamed_adaptive, on=PAIR_KEYS, how="inner", validate="one_to_one"
    )
    if len(joined) != len(baseline):
        raise ValueError(f"Full pairing lost rows: {len(joined)} of {len(baseline)}")
    for metric in [
        "auc10",
        "corner_error",
        "inlier_ratio_gt",
        "repeatability",
        "success5",
        "success10",
        "target_ms",
    ]:
        joined[f"fixed_{metric}"] = joined[
            [f"seed{index}_{metric}" for index in range(len(fixed_seeds))]
        ].mean(axis=1)
    joined["condition_group"] = np.select(
        [
            joined["corruption"].eq("clean"),
            joined["corruption"].str.contains("+", regex=False),
        ],
        ["Clean", "Compound"],
        default="Single",
    )
    return joined


def cluster_interval(
    values: pd.Series,
    sequences: pd.Series,
    *,
    rng: np.random.Generator,
    samples: int,
) -> tuple[float, float]:
    sequence_values = (
        pd.DataFrame({"sequence": sequences.astype(str), "value": values.astype(float)})
        .groupby("sequence", sort=True)["value"]
        .mean()
        .to_numpy()
    )
    indices = rng.integers(
        0, len(sequence_values), size=(samples, len(sequence_values))
    )
    draws = sequence_values[indices].mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(low), float(high)


def scope_mask(frame: pd.DataFrame, scope: str) -> pd.Series:
    if scope == "All corrupted":
        return frame["corruption"].ne("clean")
    if scope == "Clean":
        return frame["corruption"].eq("clean")
    if scope == "Single":
        return frame["condition_group"].eq("Single")
    if scope == "Compound":
        return frame["condition_group"].eq("Compound")
    if scope.startswith("Severity "):
        severity = int(scope.rsplit(" ", 1)[1])
        return frame["severity"].eq(severity) & frame["corruption"].ne("clean")
    raise ValueError(scope)


def comparison_rows(
    joined: pd.DataFrame,
    *,
    rng: np.random.Generator,
    samples: int,
) -> pd.DataFrame:
    scopes = ["All corrupted", "Clean", "Single", "Compound"] + [
        f"Severity {severity}" for severity in range(1, 6)
    ]
    comparisons = [
        ("Fixed 3-seed mean vs XFeat", "fixed", "baseline"),
        ("Adaptive vs XFeat", "adaptive", "baseline"),
        ("Adaptive vs fixed 3-seed mean", "adaptive", "fixed"),
    ]
    rows: list[dict[str, object]] = []
    for scope in scopes:
        subset = joined[scope_mask(joined, scope)]
        for comparison, candidate, reference in comparisons:
            for metric in METRICS:
                difference = (
                    subset[f"{candidate}_{metric}"]
                    - subset[f"{reference}_{metric}"]
                )
                low, high = cluster_interval(
                    difference,
                    subset["sequence"],
                    rng=rng,
                    samples=samples,
                )
                reference_mean = float(subset[f"{reference}_{metric}"].mean())
                candidate_mean = float(subset[f"{candidate}_{metric}"].mean())
                rows.append(
                    {
                        "scope": scope,
                        "comparison": comparison,
                        "metric": metric,
                        "reference_mean": reference_mean,
                        "candidate_mean": candidate_mean,
                        "absolute_delta": candidate_mean - reference_mean,
                        "relative_delta_pct": (
                            100.0 * (candidate_mean - reference_mean) / reference_mean
                            if reference_mean
                            else np.nan
                        ),
                        "ci95_low": low,
                        "ci95_high": high,
                        "n_rows": len(subset),
                        "n_sequences": int(subset["sequence"].nunique()),
                    }
                )
    return pd.DataFrame(rows)


def breakdown(
    joined: pd.DataFrame,
    group_columns: list[str],
    *,
    exclude_clean: bool,
) -> pd.DataFrame:
    frame = joined[joined["corruption"].ne("clean")] if exclude_clean else joined
    rows: list[dict[str, object]] = []
    for values, group in frame.groupby(group_columns, sort=True):
        if not isinstance(values, tuple):
            values = (values,)
        row = dict(zip(group_columns, values))
        row.update(
            {
                "n_rows": len(group),
                "n_sequences": int(group["sequence"].nunique()),
                "xfeat_auc10": float(group["baseline_auc10"].mean()),
                "fixed_auc10": float(group["fixed_auc10"].mean()),
                "adaptive_auc10": float(group["adaptive_auc10"].mean()),
                "fixed_delta": float(
                    (group["fixed_auc10"] - group["baseline_auc10"]).mean()
                ),
                "adaptive_delta": float(
                    (group["adaptive_auc10"] - group["baseline_auc10"]).mean()
                ),
                "adaptive_vs_fixed": float(
                    (group["adaptive_auc10"] - group["fixed_auc10"]).mean()
                ),
                "xfeat_inlier_ratio": float(group["baseline_inlier_ratio_gt"].mean()),
                "fixed_inlier_ratio": float(group["fixed_inlier_ratio_gt"].mean()),
                "adaptive_inlier_ratio": float(
                    group["adaptive_inlier_ratio_gt"].mean()
                ),
                "xfeat_repeatability": float(group["baseline_repeatability"].mean()),
                "fixed_repeatability": float(group["fixed_repeatability"].mean()),
                "adaptive_repeatability": float(
                    group["adaptive_repeatability"].mean()
                ),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def sequence_scatter(joined: pd.DataFrame) -> pd.DataFrame:
    corrupt = joined[joined["corruption"].ne("clean")]
    return (
        corrupt.groupby(["sequence", "sequence_type"], sort=True)
        .agg(
            xfeat_auc10=("baseline_auc10", "mean"),
            fixed_auc10=("fixed_auc10", "mean"),
            adaptive_auc10=("adaptive_auc10", "mean"),
            observations=("corruption", "size"),
        )
        .reset_index()
        .assign(
            fixed_delta=lambda frame: frame["fixed_auc10"] - frame["xfeat_auc10"],
            adaptive_delta=lambda frame: frame["adaptive_auc10"]
            - frame["xfeat_auc10"],
        )
    )


def seed_effects(
    baseline: pd.DataFrame,
    seeds: list[pd.DataFrame],
    labels: list[str],
    *,
    scope_name: str,
    rng: np.random.Generator,
    samples: int,
) -> pd.DataFrame:
    baseline_corrupt = baseline[baseline["corruption"].ne("clean")]
    rows = []
    for frame, label in zip(seeds, labels):
        candidate = frame[frame["corruption"].ne("clean")]
        paired = baseline_corrupt[PAIR_KEYS + ["auc10"]].merge(
            candidate[PAIR_KEYS + ["auc10"]],
            on=PAIR_KEYS,
            suffixes=("_baseline", "_candidate"),
            validate="one_to_one",
        )
        difference = paired["auc10_candidate"] - paired["auc10_baseline"]
        low, high = cluster_interval(
            difference,
            paired["sequence"],
            rng=rng,
            samples=samples,
        )
        rows.append(
            {
                "evidence_scope": scope_name,
                "seed": label,
                "delta_auc10": float(difference.mean()),
                "ci95_low": low,
                "ci95_high": high,
                "n_rows": len(paired),
                "n_sequences": int(paired["sequence"].nunique()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/improvement_report_20260727/data"),
    )
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--random-seed", type=int, default=20260727)
    args = parser.parse_args()

    root = args.root.resolve()
    output = (root / args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    session = (
        root
        / "outputs/vast_session_20260728/extracted/outputs"
    )
    full = session / "vast_full_calibrated_v2_20260728"
    adaptive_root = session / "vast_adaptive_full_sprint_20260728"
    extra_root = session / "vast_extra_seeds_20260728"

    baseline = read_eval(full / "baseline/xfeat_full.csv", "XFeat")
    fixed_seeds = [
        read_eval(
            full / f"seed{seed}/cirfeat_frequency_gated_full.csv",
            f"CIR-Feat seed {seed}",
        )
        for seed in range(3)
    ]
    adaptive = read_eval(
        adaptive_root
        / "evaluation/cirfeat_frequency_gated_adaptive_full.csv",
        "Adaptive CIR-Feat",
    )
    joined = merge_models(baseline, fixed_seeds, adaptive)
    rng = np.random.default_rng(args.random_seed)

    comparisons = comparison_rows(
        joined, rng=rng, samples=args.bootstrap_samples
    )
    by_corruption = breakdown(joined, ["corruption"], exclude_clean=False)
    by_severity = breakdown(joined, ["severity"], exclude_clean=True)
    by_group = breakdown(joined, ["condition_group"], exclude_clean=False)
    sequences = sequence_scatter(joined)

    full_seed_effects = seed_effects(
        baseline,
        fixed_seeds,
        [f"Seed {seed}" for seed in range(3)],
        scope_name="Full profile, 20-epoch checkpoints",
        rng=rng,
        samples=args.bootstrap_samples,
    )

    extra_baseline = read_eval(
        extra_root / "evaluation/baseline/xfeat_full_gate_v2.csv",
        "XFeat full-gate",
    )
    extra_seeds = [
        read_eval(
            extra_root
            / f"evaluation/seed{seed}/cirfeat_frequency_gated_full_gate.csv",
            f"CIR-Feat seed {seed}",
        )
        for seed in (3, 4)
    ]
    extra_effects = seed_effects(
        extra_baseline,
        extra_seeds,
        ["Seed 3", "Seed 4"],
        scope_name="Full-gate only, time-budgeted 10-epoch checkpoints",
        rng=rng,
        samples=args.bootstrap_samples,
    )
    seeds = pd.concat([full_seed_effects, extra_effects], ignore_index=True)

    latency_rows = []
    for label, prefix in [
        ("XFeat", "baseline"),
        ("Fixed CIR-Feat (3-seed mean)", "fixed"),
        ("Adaptive CIR-Feat", "adaptive"),
    ]:
        values = joined[f"{prefix}_target_ms"]
        median = float(values.median())
        latency_rows.append(
            {
                "model": label,
                "median_target_ms": median,
                "mean_target_ms": float(values.mean()),
                "relative_speed_vs_xfeat": float(
                    joined["baseline_target_ms"].median() / median
                ),
            }
        )
    latency = pd.DataFrame(latency_rows)

    condition_table = by_corruption[by_corruption["corruption"].ne("clean")].copy()
    condition_counts = {
        "fixed_positive_corruptions": int((condition_table["fixed_delta"] > 0).sum()),
        "adaptive_positive_corruptions": int(
            (condition_table["adaptive_delta"] > 0).sum()
        ),
        "adaptive_beats_fixed_corruptions": int(
            (condition_table["adaptive_vs_fixed"] > 0).sum()
        ),
        "total_corruptions": len(condition_table),
    }
    severity_conditions = breakdown(
        joined, ["corruption", "severity"], exclude_clean=True
    )
    condition_counts.update(
        {
            "fixed_positive_corruption_severity_cells": int(
                (severity_conditions["fixed_delta"] > 0).sum()
            ),
            "adaptive_positive_corruption_severity_cells": int(
                (severity_conditions["adaptive_delta"] > 0).sum()
            ),
            "total_corruption_severity_cells": len(severity_conditions),
        }
    )

    overall = comparisons[
        comparisons["scope"].isin(["All corrupted", "Clean"])
        & comparisons["metric"].eq("auc10")
    ].copy()

    strict_manifest = json.loads(
        (root / "paper/results/strict88/split_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    strict_sequences = set(strict_manifest["strict_holdout_sequences"])
    strict = joined[joined["sequence"].astype(str).isin(strict_sequences)].copy()
    strict_masks = {
        "Strict-88 all corrupted": strict["corruption"].ne("clean"),
        "Strict-88 clean": strict["corruption"].eq("clean"),
        "Strict-88 severity 5": (
            strict["corruption"].ne("clean") & strict["severity"].eq(5)
        ),
        "Strict-88 new-65 conditions": (
            strict["corruption"].ne("clean")
            & (
                strict["corruption"].str.contains("+", regex=False)
                | strict["severity"].lt(5)
            )
        ),
    }
    strict_rows = []
    for scope, mask in strict_masks.items():
        subset = strict[mask]
        difference = subset["adaptive_auc10"] - subset["baseline_auc10"]
        low, high = cluster_interval(
            difference,
            subset["sequence"],
            rng=rng,
            samples=args.bootstrap_samples,
        )
        strict_rows.append(
            {
                "scope": scope,
                "xfeat_auc10": float(subset["baseline_auc10"].mean()),
                "adaptive_auc10": float(subset["adaptive_auc10"].mean()),
                "delta_auc10": float(difference.mean()),
                "ci95_low": low,
                "ci95_high": high,
                "n_rows": len(subset),
                "n_sequences": int(subset["sequence"].nunique()),
                "n_conditions": int(
                    subset[["corruption", "severity"]].drop_duplicates().shape[0]
                ),
            }
        )
    strict_adaptive = pd.DataFrame(strict_rows)
    adaptive_manifest = json.loads(
        (
            session
            / "vast_adaptive_calibration_20260728/training/manifest.json"
        ).read_text(encoding="utf-8")
    )
    summary = {
        "analysis": "CIR-Feat final improvement report",
        "bootstrap": {
            "type": "paired sequence-clustered bootstrap",
            "samples": args.bootstrap_samples,
            "random_seed": args.random_seed,
        },
        "validation": {
            "rows_per_full_method": len(baseline),
            "sequences": int(baseline["sequence"].nunique()),
            "conditions": int(
                baseline[["corruption", "severity"]].drop_duplicates().shape[0]
            ),
            "pairing_complete": len(joined) == len(baseline),
        },
        "adaptive_calibrator": {
            "steps": adaptive_manifest["steps"],
            "trainable_parameters": adaptive_manifest["trainable_parameters"],
            "best_validation": adaptive_manifest["best_validation"],
        },
        "condition_counts": condition_counts,
        "headline": overall.to_dict(orient="records"),
        "latency": latency.to_dict(orient="records"),
    }

    outputs = {
        "comparison_summary.csv": comparisons,
        "corruption_summary.csv": by_corruption,
        "severity_summary.csv": by_severity,
        "condition_group_summary.csv": by_group,
        "corruption_severity_summary.csv": severity_conditions,
        "sequence_summary.csv": sequences,
        "seed_effects.csv": seeds,
        "latency_summary.csv": latency,
        "strict88_adaptive_summary.csv": strict_adaptive,
    }
    for filename, frame in outputs.items():
        frame.to_csv(output / filename, index=False)
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
