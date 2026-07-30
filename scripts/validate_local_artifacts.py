#!/usr/bin/env python
"""Validate the local CIR-Feat evidence package before renting another GPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PAIR_KEYS = ["sequence", "sequence_type", "target_index", "corruption", "severity"]
ALPHA_TAGS = {"025": 0.25, "050": 0.50, "075": 0.75, "100": 1.0}


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def read_csv(path: Path, expected_rows: int) -> pd.DataFrame:
    check(path.is_file(), f"missing CSV: {path}")
    frame = pd.read_csv(path)
    check(len(frame) == expected_rows, f"{path}: {len(frame)} != {expected_rows}")
    check(not frame.duplicated(PAIR_KEYS).any(), f"{path}: duplicate pair keys")
    required = set(PAIR_KEYS + ["seed", "corner_error"])
    check(required <= set(frame.columns), f"{path}: missing required columns")
    return frame


def assert_paired(reference: pd.DataFrame, candidate: pd.DataFrame, label: str) -> None:
    reference_keys = reference[PAIR_KEYS].astype(str)
    candidate_keys = candidate[PAIR_KEYS].astype(str)
    check(reference_keys.equals(candidate_keys), f"{label}: pair-key order mismatch")
    check(
        np.array_equal(
            reference["seed"].to_numpy(dtype=np.int64),
            candidate["seed"].to_numpy(dtype=np.int64),
        ),
        f"{label}: baseline/candidate corruption seeds differ",
    )


def validate_checkpoints(root: Path) -> list[dict[str, object]]:
    rows = []
    for tag, rho in ALPHA_TAGS.items():
        for seed in range(3):
            path = root / f"alpha_{tag}_seed{seed}.pt"
            check(path.is_file(), f"missing checkpoint: {path}")
            payload = torch.load(path, map_location="cpu", weights_only=False)
            check(payload["variant"] == "frequency_gated", f"{path}: wrong variant")
            state = payload["adapter_state_dict"]
            check(bool(state), f"{path}: empty adapter state")
            effective_scale = float(torch.tanh(payload["residual_scale"].float()))
            calibration = payload.get("metadata", {}).get(
                "residual_scale_calibration"
            )
            if rho < 1.0:
                check(calibration is not None, f"{path}: missing calibration metadata")
                check(
                    abs(float(calibration["alpha"]) - rho) < 1e-9,
                    f"{path}: wrong rho metadata",
                )
                expected = float(calibration["source_effective_scale"]) * rho
                check(
                    abs(effective_scale - expected) < 2e-6,
                    f"{path}: effective scale does not match source*rho",
                )
            rows.append(
                {
                    "path": str(path),
                    "rho": rho,
                    "seed": seed,
                    "effective_residual_scale": effective_scale,
                    "adapter_tensors": len(state),
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("paper/reproducibility/local_validation_report.json"),
    )
    args = parser.parse_args()

    full_root = Path("outputs/vast_full_sharded")
    scale_root = Path("outputs/vast_scale_calibration_20260727")
    noise_root = Path("outputs/vast_noise_curve_20260727")
    strict_root = Path("paper/results/strict88")

    baseline = read_csv(full_root / "baseline/xfeat_full_gate.csv", 6380)
    check(baseline["sequence"].nunique() == 116, "baseline must contain 116 sequences")
    check(
        set(baseline["corruption"].unique())
        == {
            "clean",
            "gaussian_noise",
            "motion_blur",
            "jpeg",
            "downsample",
            "low_light",
            "defocus_blur",
            "poisson_noise",
            "contrast_reduction",
            "brightness_reduction",
            "color_desaturation",
        },
        "unexpected full-gate corruption set",
    )
    check(
        len(baseline[baseline["corruption"] != "clean"]) == 5800,
        "full-gate corrupted row count mismatch",
    )
    check(
        len(baseline[baseline["corruption"] == "clean"]) == 580,
        "full-gate clean row count mismatch",
    )

    paired_csvs = 0
    for tag in ALPHA_TAGS:
        for seed in range(3):
            candidate = read_csv(
                scale_root
                / f"evaluation/alpha_{tag}/seed{seed}/"
                "cirfeat_frequency_gated_full_gate.csv",
                6380,
            )
            assert_paired(baseline, candidate, f"alpha_{tag}/seed{seed}")
            paired_csvs += 1

    noise_baseline = read_csv(
        noise_root / "baseline/xfeat_noise_curve.csv", 6380
    )
    check(
        set(noise_baseline["corruption"].unique())
        == {"clean", "gaussian_noise", "poisson_noise"},
        "unexpected noise-curve corruption set",
    )
    for seed in range(3):
        candidate = read_csv(
            noise_root
            / f"seed{seed}/cirfeat_frequency_gated_noise_curve.csv",
            6380,
        )
        assert_paired(noise_baseline, candidate, f"noise_curve/seed{seed}")
        paired_csvs += 1

    split = json.loads(
        (strict_root / "split_manifest.json").read_text(encoding="utf-8")
    )
    counts = split["counts"]
    check(
        counts
        == {
            "all": 116,
            "architecture_gate": 10,
            "scale_calibration": 20,
            "selection_overlap": 2,
            "excluded_union": 28,
            "strict_holdout": 88,
        },
        "strict split cardinalities changed",
    )
    strict = set(split["strict_holdout_sequences"])
    excluded = set(split["excluded_union_sequences"])
    check(not strict & excluded, "strict split leaks selection sequences")
    check(strict | excluded == set(baseline["sequence"].astype(str)), "split incomplete")

    scale_summary = pd.read_csv(strict_root / "scale_sensitivity.csv")
    check(len(scale_summary) == 4, "strict scale table must have four rows")
    selected = scale_summary[np.isclose(scale_summary["rho"], 0.25)].iloc[0]
    check(int(selected["n_sequences"]) == 88, "selected result not strict-88")
    check(int(selected["n_corrupt_pairs"]) == 4400, "strict pair count mismatch")
    check(
        abs(float(selected["overall_difference"]) - 0.0011672688046210273)
        < 1e-12,
        "strict primary estimate changed",
    )
    check(
        float(selected["ci95_low"]) < 0 < float(selected["ci95_high"]),
        "strict interval interpretation changed",
    )

    noise_summary = pd.read_csv(strict_root / "noise_severity_rho025.csv")
    check(len(noise_summary) == 10, "noise severity table must have ten rows")
    check(
        set(noise_summary["severity"]) == {1, 2, 3, 4, 5},
        "noise severity coverage incomplete",
    )
    check(
        set(noise_summary["n_sequences"]) == {88}
        and set(noise_summary["n_pairs"]) == {440},
        "noise severity rows are not strict-88",
    )

    hpatches_files = [path for path in Path("data/hpatches").rglob("*") if path.is_file()]
    coco_files = [path for path in Path("data/coco").rglob("*") if path.is_file()]
    check(len(hpatches_files) == 1346, "HPatches local file count changed")
    check(len(coco_files) == 5000, "COCO local file count changed")

    checkpoints = validate_checkpoints(scale_root / "checkpoints")
    report = {
        "status": "PASS",
        "checks": {
            "full_gate_rows": len(baseline),
            "full_gate_sequences": int(baseline["sequence"].nunique()),
            "paired_candidate_csvs": paired_csvs,
            "strict_holdout_sequences": len(strict),
            "strict_corrupted_pairs": int(selected["n_corrupt_pairs"]),
            "strict_noise_conditions": len(noise_summary),
            "hpatches_files": len(hpatches_files),
            "coco_files": len(coco_files),
            "checkpoint_count": len(checkpoints),
            "paired_seed_equality": True,
            "strict_selection_leakage": False,
        },
        "primary_result": {
            key: (
                int(value)
                if key in {"n_sequences", "n_corrupt_pairs", "n_clean_pairs"}
                else float(value)
            )
            for key, value in selected.to_dict().items()
        },
        "checkpoints": checkpoints,
        "known_protocol_note": (
            "Legacy full_gate and noise_curve profiles are each internally paired, "
            "but use different stochastic realizations. The evaluator now uses "
            "profile-order-independent stable_condition_seed for the next run."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["checks"], indent=2))


if __name__ == "__main__":
    main()
