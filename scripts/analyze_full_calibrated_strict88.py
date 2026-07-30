#!/usr/bin/env python
"""Analyze a full calibrated Vast run on the sealed strict-88 population."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PAIR_KEYS = ["sequence", "sequence_type", "target_index", "corruption", "severity"]
SEEDS = ["seed0", "seed1", "seed2"]


def auc10(values: pd.Series) -> np.ndarray:
    errors = pd.to_numeric(values, errors="coerce").to_numpy(
        dtype=np.float64, copy=True
    )
    errors[~np.isfinite(errors)] = np.inf
    return np.clip(1.0 - errors / 10.0, 0.0, 1.0)


def prepare(path: Path, label: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if frame.duplicated(PAIR_KEYS).any():
        raise ValueError(f"{path}: duplicate pair-condition keys")
    frame[label] = auc10(frame["corner_error"])
    return frame[PAIR_KEYS + ["seed", label]]


def join(
    baseline_path: Path, candidate_paths: list[Path]
) -> pd.DataFrame:
    baseline = prepare(baseline_path, "baseline")
    joined = baseline
    for seed_index, path in enumerate(candidate_paths):
        label = f"seed{seed_index}"
        candidate = prepare(path, label)
        joined = joined.merge(
            candidate[PAIR_KEYS + ["seed", label]],
            on=PAIR_KEYS,
            how="inner",
            suffixes=("", f"_{label}"),
            validate="one_to_one",
        )
        candidate_seed = f"seed_{label}"
        if not np.array_equal(
            joined["seed"].to_numpy(dtype=np.int64),
            joined[candidate_seed].to_numpy(dtype=np.int64),
        ):
            raise ValueError(f"{path}: corruption seeds differ from baseline")
        joined = joined.drop(columns=[candidate_seed])
    return joined


def hierarchical_interval(
    matrix: np.ndarray,
    *,
    samples: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    sequence_count, seed_count = matrix.shape
    draws = []
    remaining = samples
    while remaining:
        count = min(1000, remaining)
        sequence_indices = rng.integers(
            0, sequence_count, size=(count, sequence_count)
        )
        seed_indices = rng.integers(0, seed_count, size=(count, seed_count))
        sampled_sequences = matrix[sequence_indices]
        sampled = np.take_along_axis(
            sampled_sequences, seed_indices[:, None, :], axis=2
        )
        draws.append(sampled.mean(axis=(1, 2)))
        remaining -= count
    low, high = np.quantile(np.concatenate(draws), [0.025, 0.975])
    return float(low), float(high)


def summarize_scope(
    name: str,
    group: pd.DataFrame,
    *,
    samples: int,
    rng: np.random.Generator,
) -> dict[str, object] | None:
    if group.empty:
        return None
    difference_columns = []
    for seed in SEEDS:
        column = f"{seed}_difference"
        group[column] = group[seed] - group["baseline"]
        difference_columns.append(column)
    matrix = (
        group.groupby("sequence", sort=True)[difference_columns]
        .mean()
        .to_numpy(dtype=np.float64)
    )
    low, high = hierarchical_interval(matrix, samples=samples, rng=rng)
    return {
        "scope": name,
        "baseline_auc10": float(group["baseline"].mean()),
        "candidate_auc10": float(group[SEEDS].to_numpy(dtype=np.float64).mean()),
        "mean_difference": float(matrix.mean()),
        "ci95_low": low,
        "ci95_high": high,
        "seed0_difference": float(matrix[:, 0].mean()),
        "seed1_difference": float(matrix[:, 1].mean()),
        "seed2_difference": float(matrix[:, 2].mean()),
        "n_sequences": int(matrix.shape[0]),
        "n_observations": len(group),
    }


def detailed_conditions(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    corrupted = frame[frame["corruption"] != "clean"]
    for (corruption, severity), group in corrupted.groupby(
        ["corruption", "severity"], sort=True
    ):
        differences = group[SEEDS].subtract(group["baseline"], axis=0)
        rows.append(
            {
                "corruption": corruption,
                "family": "compound" if "+" in corruption else "single",
                "severity": int(severity),
                "baseline_auc10": float(group["baseline"].mean()),
                "candidate_auc10": float(
                    group[SEEDS].to_numpy(dtype=np.float64).mean()
                ),
                "mean_difference": float(
                    differences.to_numpy(dtype=np.float64).mean()
                ),
                "seed0_difference": float(differences["seed0"].mean()),
                "seed1_difference": float(differences["seed1"].mean()),
                "seed2_difference": float(differences["seed2"].mean()),
                "n_sequences": int(group["sequence"].nunique()),
                "n_observations": len(group),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument(
        "--candidate", type=Path, action="append", required=True
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=Path("paper/results/strict88/split_manifest.json"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--random-seed", type=int, default=20260728)
    args = parser.parse_args()
    if len(args.candidate) != 3:
        raise ValueError("exactly three candidates are required")

    strict = set(
        json.loads(args.split_manifest.read_text(encoding="utf-8"))[
            "strict_holdout_sequences"
        ]
    )
    frame = join(args.baseline, args.candidate)
    frame = frame[frame["sequence"].astype(str).isin(strict)].copy()
    if frame["sequence"].nunique() != 88:
        raise ValueError("full run does not cover all strict-88 sequences")

    corrupted = frame[frame["corruption"] != "clean"]
    singles = corrupted[~corrupted["corruption"].str.contains(r"\+", regex=True)]
    compounds = corrupted[corrupted["corruption"].str.contains(r"\+", regex=True)]
    scopes: list[tuple[str, pd.DataFrame]] = [
        ("all_corruptions", corrupted),
        ("single_corruptions", singles),
        ("compound_corruptions", compounds),
        ("clean", frame[frame["corruption"] == "clean"]),
    ]
    for severity in sorted(int(value) for value in corrupted["severity"].unique()):
        scopes.extend(
            [
                (
                    f"all_severity_{severity}",
                    corrupted[corrupted["severity"] == severity],
                ),
                (
                    f"single_severity_{severity}",
                    singles[singles["severity"] == severity],
                ),
                (
                    f"compound_severity_{severity}",
                    compounds[compounds["severity"] == severity],
                ),
            ]
        )

    rng = np.random.default_rng(args.random_seed)
    summaries = [
        result
        for name, group in scopes
        if (
            result := summarize_scope(
                name,
                group.copy(),
                samples=args.bootstrap_samples,
                rng=rng,
            )
        )
        is not None
    ]
    scope_summary = pd.DataFrame(summaries)
    condition_summary = detailed_conditions(frame)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scope_summary.to_csv(args.output_dir / "scope_summary.csv", index=False)
    condition_summary.to_csv(
        args.output_dir / "condition_summary.csv", index=False
    )
    report = {
        "status": "PASS",
        "population": "strict-88",
        "bootstrap_samples": args.bootstrap_samples,
        "random_seed": args.random_seed,
        "rows_after_strict_filter": len(frame),
        "scopes": scope_summary.to_dict(orient="records"),
        "condition_rows": len(condition_summary),
    }
    (args.output_dir / "analysis.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(scope_summary.to_string(index=False))


if __name__ == "__main__":
    main()
