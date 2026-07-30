#!/usr/bin/env python
"""Merge disjoint evaluation shard CSVs and recompute the summary."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from cirfeat.evaluation import PAIR_FIELDS, summarize_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows: list[dict[str, object]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for input_path in args.inputs:
        with input_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                key = (
                    row["sequence"],
                    row["target_index"],
                    row["corruption"],
                    row["severity"],
                )
                if key in seen:
                    raise ValueError(f"Duplicate observation while merging: {key}")
                seen.add(key)
                rows.append(row)

    rows.sort(
        key=lambda row: (
            str(row["sequence"]),
            int(row["target_index"]),
            str(row["corruption"]),
            int(row["severity"]),
        )
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PAIR_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    args.output.with_suffix(".summary.json").write_text(
        json.dumps(summarize_rows(rows), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"Merged {len(args.inputs)} shards and {len(rows)} observations into {args.output}")


if __name__ == "__main__":
    main()
