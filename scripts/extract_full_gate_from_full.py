#!/usr/bin/env python
"""Extract clean plus severity-5 single corruptions from a full-profile CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from cirfeat.corruptions import SINGLE_CORRUPTIONS

PAIR_KEYS = ["sequence", "sequence_type", "target_index", "corruption", "severity"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    frame = pd.read_csv(args.input)
    selected = frame[
        (frame["corruption"] == "clean")
        | (
            frame["corruption"].isin(SINGLE_CORRUPTIONS)
            & (frame["severity"] == 5)
        )
    ].copy()
    if len(selected) != 6380:
        raise ValueError(f"expected 6380 rows, found {len(selected)}")
    if selected["sequence"].nunique() != 116:
        raise ValueError("expected all 116 HPatches sequences")
    if selected.duplicated(PAIR_KEYS).any():
        raise ValueError("duplicate pair-condition keys")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(args.output, index=False)
    print(f"Wrote {len(selected)} rows to {args.output}")


if __name__ == "__main__":
    main()
