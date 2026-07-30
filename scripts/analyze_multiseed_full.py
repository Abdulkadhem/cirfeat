#!/usr/bin/env python
"""Validate full-gate gains with sequence-clustered and hierarchical bootstrap."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PAIR_KEYS = ["sequence", "sequence_type", "target_index", "corruption", "severity"]


def auc10_contribution(values: pd.Series) -> np.ndarray:
    errors = pd.to_numeric(values, errors="coerce").to_numpy(
        dtype=np.float64, copy=True
    )
    errors[~np.isfinite(errors)] = np.inf
    return np.clip(1.0 - errors / 10.0, 0.0, 1.0)


def interval(samples: np.ndarray) -> list[float]:
    return [float(value) for value in np.quantile(samples, [0.025, 0.975])]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--seeds", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--exclude-pairs-from",
        type=Path,
        help="CSV whose sequence/target pairs were used for model selection",
    )
    parser.add_argument(
        "--exclude-sequences-json",
        type=Path,
        help=(
            "Residual-scale analysis JSON; excludes protocol.calibration_sequences "
            "from the confirmation set"
        ),
    )
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--random-seed", type=int, default=20260726)
    args = parser.parse_args()

    baseline = pd.read_csv(args.baseline)
    excluded_pair_keys: set[tuple[str, int]] = set()
    excluded_sequences: set[str] = set()
    if args.exclude_sequences_json is not None:
        protocol = json.loads(args.exclude_sequences_json.read_text(encoding="utf-8"))
        if "protocol" in protocol:
            values = protocol["protocol"]["calibration_sequences"]
        elif "excluded_union_sequences" in protocol:
            values = protocol["excluded_union_sequences"]
        else:
            raise KeyError(
                "Expected protocol.calibration_sequences or "
                "excluded_union_sequences"
            )
        excluded_sequences = {str(value) for value in values}
        baseline = baseline[
            ~baseline["sequence"].astype(str).isin(excluded_sequences)
        ].copy()
    if args.exclude_pairs_from is not None:
        selection = pd.read_csv(args.exclude_pairs_from)
        excluded_pair_keys = {
            (str(sequence), int(target_index))
            for sequence, target_index in selection[
                ["sequence", "target_index"]
            ].drop_duplicates().itertuples(index=False, name=None)
        }
        pair_index = pd.MultiIndex.from_frame(
            baseline[["sequence", "target_index"]].assign(
                sequence=lambda frame: frame["sequence"].astype(str),
                target_index=lambda frame: frame["target_index"].astype(int),
            )
        )
        baseline = baseline[
            ~pair_index.isin(pd.MultiIndex.from_tuples(excluded_pair_keys))
        ].copy()
    baseline = baseline[baseline["corruption"] != "clean"].copy()
    if baseline.duplicated(PAIR_KEYS).any():
        raise ValueError("Baseline has duplicate pair-condition observations")
    baseline["baseline_auc10"] = auc10_contribution(baseline["corner_error"])
    joined = baseline[PAIR_KEYS + ["baseline_auc10"]]

    seed_labels = []
    for index, seed_path in enumerate(args.seeds):
        label = f"seed{index}"
        seed_labels.append(label)
        candidate = pd.read_csv(seed_path)
        candidate = candidate[candidate["corruption"] != "clean"].copy()
        if candidate.duplicated(PAIR_KEYS).any():
            raise ValueError(f"{seed_path} has duplicate pair-condition observations")
        candidate[label] = auc10_contribution(candidate["corner_error"])
        joined = joined.merge(
            candidate[PAIR_KEYS + [label]],
            on=PAIR_KEYS,
            how="inner",
            validate="one_to_one",
        )

    expected_rows = len(baseline)
    if len(joined) != expected_rows:
        raise ValueError(f"Pairing lost rows: {len(joined)} of {expected_rows}")

    difference_columns = []
    for label in seed_labels:
        difference = f"{label}_difference"
        joined[difference] = joined[label] - joined["baseline_auc10"]
        difference_columns.append(difference)

    sequence_differences = joined.groupby("sequence", sort=True)[difference_columns].mean()
    sequence_seed_matrix = sequence_differences.to_numpy(dtype=np.float64)
    sequence_mean_difference = sequence_seed_matrix.mean(axis=1)
    rng = np.random.default_rng(args.random_seed)
    sample_count = args.bootstrap_samples
    sequence_count, seed_count = sequence_seed_matrix.shape

    sequence_indices = rng.integers(
        0, sequence_count, size=(sample_count, sequence_count)
    )
    clustered_samples = sequence_mean_difference[sequence_indices].mean(axis=1)

    hierarchical_samples = np.empty(sample_count, dtype=np.float64)
    for sample_index in range(sample_count):
        sampled_sequences = rng.integers(0, sequence_count, size=sequence_count)
        sampled_seeds = rng.integers(0, seed_count, size=seed_count)
        hierarchical_samples[sample_index] = sequence_seed_matrix[
            sampled_sequences
        ][:, sampled_seeds].mean()

    per_seed = []
    for seed_index, label in enumerate(seed_labels):
        cluster_values = sequence_seed_matrix[:, seed_index]
        samples = cluster_values[sequence_indices].mean(axis=1)
        per_seed.append(
            {
                "seed": label,
                "mean_difference": float(cluster_values.mean()),
                "sequence_cluster_ci95": interval(samples),
            }
        )

    per_corruption = []
    for corruption, group in joined.groupby("corruption", sort=True):
        baseline_mean = float(group["baseline_auc10"].mean())
        candidate_mean = float(group[seed_labels].to_numpy().mean())
        per_corruption.append(
            {
                "corruption": str(corruption),
                "baseline_auc10": baseline_mean,
                "three_seed_auc10": candidate_mean,
                "mean_difference": candidate_mean - baseline_mean,
            }
        )

    baseline_auc10 = float(joined["baseline_auc10"].mean())
    candidate_auc10 = float(joined[seed_labels].to_numpy().mean())
    result = {
        "n_observations_per_method": len(joined),
        "n_sequences": sequence_count,
        "n_seeds": seed_count,
        "excluded_pair_keys": len(excluded_pair_keys),
        "excluded_sequences": len(excluded_sequences),
        "bootstrap_samples": sample_count,
        "baseline_auc10": baseline_auc10,
        "three_seed_auc10": candidate_auc10,
        "mean_difference": candidate_auc10 - baseline_auc10,
        "sequence_cluster_ci95": interval(clustered_samples),
        "hierarchical_sequence_seed_ci95": interval(hierarchical_samples),
        "per_seed": per_seed,
        "per_corruption": per_corruption,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
