#!/usr/bin/env python
"""Validate a merged full-profile baseline and three calibrated candidates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cirfeat.corruptions import COMPOUND_CORRUPTIONS, SINGLE_CORRUPTIONS

PAIR_KEYS = ["sequence", "sequence_type", "target_index", "corruption", "severity"]


def load(path: Path, expected_rows: int) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if len(frame) != expected_rows:
        raise ValueError(f"{path}: expected {expected_rows} rows, found {len(frame)}")
    if frame.duplicated(PAIR_KEYS).any():
        raise ValueError(f"{path}: duplicate pair-condition keys")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-rows", type=int, default=44_080)
    args = parser.parse_args()

    if len(args.candidate) != 3:
        raise ValueError("exactly three candidate CSVs are required")
    baseline = load(args.baseline, args.expected_rows)
    expected_corruptions = {"clean", *SINGLE_CORRUPTIONS, *COMPOUND_CORRUPTIONS}
    if set(baseline["corruption"]) != expected_corruptions:
        raise ValueError("full-profile corruption coverage is incomplete")
    conditions = baseline[["corruption", "severity"]].drop_duplicates()
    if len(conditions) != 76:
        raise ValueError(f"expected 76 conditions, found {len(conditions)}")
    if baseline["sequence"].nunique() != 116:
        raise ValueError("expected 116 HPatches sequences")

    candidate_rows = []
    for seed, path in enumerate(args.candidate):
        candidate = load(path, args.expected_rows)
        if not baseline[PAIR_KEYS].astype(str).equals(
            candidate[PAIR_KEYS].astype(str)
        ):
            raise ValueError(f"seed {seed}: pair keys/order differ from baseline")
        if not np.array_equal(
            baseline["seed"].to_numpy(dtype=np.int64),
            candidate["seed"].to_numpy(dtype=np.int64),
        ):
            raise ValueError(f"seed {seed}: corruption seeds differ from baseline")
        candidate_rows.append(
            {
                "seed": seed,
                "path": str(path),
                "rows": len(candidate),
                "sequences": int(candidate["sequence"].nunique()),
            }
        )

    report = {
        "status": "PASS",
        "seeding_protocol": "cirfeat-eval-seed-v2",
        "baseline": str(args.baseline),
        "rows_per_method": len(baseline),
        "sequences": int(baseline["sequence"].nunique()),
        "conditions": len(conditions),
        "single_corruptions": len(SINGLE_CORRUPTIONS),
        "compound_corruptions": len(COMPOUND_CORRUPTIONS),
        "severities": sorted(
            int(value)
            for value in baseline.loc[
                baseline["corruption"] != "clean", "severity"
            ].unique()
        ),
        "candidates": candidate_rows,
        "paired_key_and_seed_equality": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
