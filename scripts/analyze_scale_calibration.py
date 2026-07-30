#!/usr/bin/env python
"""Select residual scale on a fixed calibration split and report a sealed holdout."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

PAIR_KEYS = ["sequence", "sequence_type", "target_index", "corruption", "severity"]
CLEAN_KEYS = ["sequence", "sequence_type", "target_index"]
NOISE = {"gaussian_noise", "poisson_noise"}
PHOTOMETRIC = {"brightness_reduction", "color_desaturation", "low_light"}


def auc10(values: pd.Series) -> np.ndarray:
    errors = pd.to_numeric(values, errors="coerce").to_numpy(
        dtype=np.float64, copy=True
    )
    errors[~np.isfinite(errors)] = np.inf
    return np.clip(1.0 - errors / 10.0, 0.0, 1.0)


def parse_candidate(value: str) -> tuple[float, list[Path]]:
    alpha_text, separator, paths_text = value.partition("=")
    if not separator:
        raise argparse.ArgumentTypeError("candidate must be ALPHA=SEED0,SEED1,SEED2")
    paths = [Path(item) for item in paths_text.split(",")]
    if len(paths) != 3:
        raise argparse.ArgumentTypeError("each candidate must contain exactly three seeds")
    return float(alpha_text), paths


def fixed_split(baseline: pd.DataFrame, count_per_type: int) -> tuple[set[str], set[str], str]:
    sequences = baseline[["sequence", "sequence_type"]].drop_duplicates()
    selected: list[str] = []
    for sequence_type, group in sequences.groupby("sequence_type", sort=True):
        ranked = sorted(
            group["sequence"].astype(str),
            key=lambda name: hashlib.sha256(
                f"cirfeat-scale-v1|{sequence_type}|{name}".encode()
            ).hexdigest(),
        )
        if len(ranked) < count_per_type:
            raise ValueError(f"Not enough {sequence_type} sequences for calibration")
        selected.extend(ranked[:count_per_type])
    calibration = set(selected)
    holdout = set(sequences["sequence"].astype(str)) - calibration
    manifest = "\n".join(sorted(calibration))
    return calibration, holdout, hashlib.sha256(manifest.encode()).hexdigest()


def prepare_corrupt(path: Path, label: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame = frame[frame["corruption"] != "clean"].copy()
    if frame.duplicated(PAIR_KEYS).any():
        raise ValueError(f"{path} has duplicate corrupt observations")
    frame[label] = auc10(frame["corner_error"])
    return frame[PAIR_KEYS + [label]]


def prepare_clean(path: Path, label: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame = frame[frame["corruption"] == "clean"].copy()
    frame[label] = auc10(frame["corner_error"])
    # Clean extraction is repeated by the evaluator for each corruption.
    return frame[CLEAN_KEYS + [label]].groupby(CLEAN_KEYS, as_index=False).mean()


def join_candidate(
    baseline_path: Path, seed_paths: list[Path]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    corrupt = prepare_corrupt(baseline_path, "baseline")
    clean = prepare_clean(baseline_path, "baseline")
    for seed_index, seed_path in enumerate(seed_paths):
        label = f"seed{seed_index}"
        corrupt = corrupt.merge(
            prepare_corrupt(seed_path, label),
            on=PAIR_KEYS,
            how="inner",
            validate="one_to_one",
        )
        clean = clean.merge(
            prepare_clean(seed_path, label),
            on=CLEAN_KEYS,
            how="inner",
            validate="one_to_one",
        )
    return corrupt, clean


def subset_metrics(
    corrupt: pd.DataFrame, clean: pd.DataFrame, sequences: set[str]
) -> dict[str, float]:
    seed_columns = ["seed0", "seed1", "seed2"]
    corrupt = corrupt[corrupt["sequence"].astype(str).isin(sequences)].copy()
    clean = clean[clean["sequence"].astype(str).isin(sequences)].copy()
    candidate = corrupt[seed_columns].to_numpy(dtype=np.float64).mean(axis=1)
    difference = candidate - corrupt["baseline"].to_numpy(dtype=np.float64)
    noise_mask = corrupt["corruption"].isin(NOISE).to_numpy()
    photo_mask = corrupt["corruption"].isin(PHOTOMETRIC).to_numpy()
    clean_difference = (
        clean[seed_columns].to_numpy(dtype=np.float64).mean(axis=1)
        - clean["baseline"].to_numpy(dtype=np.float64)
    )
    return {
        "overall_difference": float(difference.mean()),
        "noise_difference": float(difference[noise_mask].mean()),
        "photometric_difference": float(difference[photo_mask].mean()),
        "clean_difference": float(clean_difference.mean()),
        "n_corrupt_observations": int(len(corrupt)),
        "n_clean_pairs": int(len(clean)),
    }


def bootstrap_holdout(
    corrupt: pd.DataFrame,
    sequences: set[str],
    *,
    samples: int,
    random_seed: int,
) -> dict:
    corrupt = corrupt[corrupt["sequence"].astype(str).isin(sequences)].copy()
    corrupt = corrupt[corrupt["corruption"].isin(NOISE)].copy()
    seed_columns = ["seed0", "seed1", "seed2"]
    for label in seed_columns:
        corrupt[f"{label}_difference"] = corrupt[label] - corrupt["baseline"]
    matrix = (
        corrupt.groupby("sequence", sort=True)[
            [f"{label}_difference" for label in seed_columns]
        ]
        .mean()
        .to_numpy(dtype=np.float64)
    )
    rng = np.random.default_rng(random_seed)
    sequence_count, seed_count = matrix.shape
    draws = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        sequence_indices = rng.integers(0, sequence_count, sequence_count)
        seed_indices = rng.integers(0, seed_count, seed_count)
        draws[index] = matrix[sequence_indices][:, seed_indices].mean()
    return {
        "noise_mean_difference": float(matrix.mean()),
        "hierarchical_sequence_seed_ci95": [
            float(value) for value in np.quantile(draws, [0.025, 0.975])
        ],
        "per_seed_noise_difference": [float(value) for value in matrix.mean(axis=0)],
        "n_sequences": int(sequence_count),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument(
        "--candidate",
        action="append",
        type=parse_candidate,
        required=True,
        help="ALPHA=SEED0.csv,SEED1.csv,SEED2.csv; repeat for each alpha",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration-per-type", type=int, default=10)
    parser.add_argument("--noise-retention", type=float, default=0.70)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--random-seed", type=int, default=20260727)
    args = parser.parse_args()

    baseline = pd.read_csv(args.baseline)
    calibration, holdout, split_sha256 = fixed_split(
        baseline, args.calibration_per_type
    )
    joined: dict[float, tuple[pd.DataFrame, pd.DataFrame]] = {}
    calibration_metrics: dict[float, dict[str, float]] = {}
    for alpha, seed_paths in args.candidate:
        if alpha in joined:
            raise ValueError(f"Duplicate alpha: {alpha}")
        joined[alpha] = join_candidate(args.baseline, seed_paths)
        calibration_metrics[alpha] = subset_metrics(*joined[alpha], calibration)
    if 1.0 not in joined:
        raise ValueError("alpha=1.0 must be included as the pre-existing reference")

    reference_noise = calibration_metrics[1.0]["noise_difference"]
    required_noise = args.noise_retention * max(reference_noise, 0.0)
    eligible = [
        alpha
        for alpha, metrics in calibration_metrics.items()
        if metrics["overall_difference"] >= 0.0
        and metrics["noise_difference"] >= required_noise
        and metrics["clean_difference"] >= -0.002
    ]
    selected_alpha = min(eligible) if eligible else 1.0
    holdout_metrics = {
        alpha: subset_metrics(*frames, holdout) for alpha, frames in joined.items()
    }
    selected_bootstrap = bootstrap_holdout(
        joined[selected_alpha][0],
        holdout,
        samples=args.bootstrap_samples,
        random_seed=args.random_seed,
    )
    result = {
        "protocol": {
            "name": "residual-scale-calibration-v1",
            "selection_rule": (
                "smallest alpha with calibration overall>=0, noise retention>=threshold, "
                "and clean delta>=-0.002"
            ),
            "noise_retention": args.noise_retention,
            "calibration_sequences": sorted(calibration),
            "holdout_sequence_count": len(holdout),
            "calibration_manifest_sha256": split_sha256,
        },
        "selected_alpha": selected_alpha,
        "eligible_alphas": sorted(eligible),
        "calibration_metrics": {
            str(alpha): metrics for alpha, metrics in sorted(calibration_metrics.items())
        },
        "holdout_sensitivity": {
            str(alpha): metrics for alpha, metrics in sorted(holdout_metrics.items())
        },
        "selected_holdout_noise_bootstrap": selected_bootstrap,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
