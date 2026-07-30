#!/usr/bin/env python
"""Create paired robustness tables, confidence intervals, and a paper-ready plot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from cirfeat.metrics import paired_bootstrap_difference

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAIR_KEYS = ["sequence", "sequence_type", "target_index", "corruption", "severity"]


def auc_contribution(errors: pd.Series, threshold: float = 10.0) -> np.ndarray:
    values = pd.to_numeric(errors, errors="coerce").to_numpy(dtype=np.float64)
    values[~np.isfinite(values)] = np.inf
    return np.clip(1.0 - values / threshold, 0.0, 1.0)


def load_method(specification: str) -> tuple[str, pd.DataFrame]:
    if "=" not in specification:
        raise ValueError(f"Expected LABEL=CSV, received: {specification}")
    label, raw_path = specification.split("=", 1)
    frame = pd.read_csv(Path(raw_path))
    missing = set(PAIR_KEYS + ["corner_error", "repeatability", "target_ms"]) - set(frame)
    if missing:
        raise ValueError(f"{raw_path} is missing columns: {sorted(missing)}")
    if frame.duplicated(PAIR_KEYS).any():
        raise ValueError(f"{raw_path} has duplicate pair-condition rows")
    frame = frame.copy()
    frame["label"] = label
    frame["auc10_contribution"] = auc_contribution(frame["corner_error"])
    return label, frame


def condition_table(methods: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for label, frame in methods.items():
        for (corruption, severity), group in frame.groupby(["corruption", "severity"]):
            rows.append(
                {
                    "method": label,
                    "corruption": corruption,
                    "severity": int(severity),
                    "n_pairs": len(group),
                    "auc10": float(group["auc10_contribution"].mean()),
                    "repeatability": float(group["repeatability"].mean()),
                    "median_target_ms": float(group["target_ms"].median()),
                }
            )
    return pd.DataFrame(rows).sort_values(["method", "corruption", "severity"])


def paired_table(
    baseline_label: str,
    methods: dict[str, pd.DataFrame],
    *,
    bootstrap_samples: int,
    seed: int,
) -> pd.DataFrame:
    baseline = methods[baseline_label]
    rows = []
    for label, candidate in methods.items():
        if label == baseline_label:
            continue
        joined = baseline.merge(
            candidate,
            on=PAIR_KEYS,
            how="inner",
            suffixes=("_baseline", "_candidate"),
            validate="one_to_one",
        )
        if len(joined) != len(baseline) or len(joined) != len(candidate):
            raise ValueError(
                f"{label} is not exactly paired with {baseline_label}: "
                f"{len(joined)}/{len(baseline)}/{len(candidate)} rows"
            )
        groups = [("all_corruptions", joined[joined["corruption"] != "clean"])]
        groups += [
            (str(corruption), group)
            for corruption, group in joined[joined["corruption"] != "clean"].groupby(
                "corruption"
            )
        ]
        groups.append(("clean", joined[joined["corruption"] == "clean"]))
        for group_name, group in groups:
            statistics = paired_bootstrap_difference(
                group["auc10_contribution_baseline"].to_numpy(),
                group["auc10_contribution_candidate"].to_numpy(),
                n_resamples=bootstrap_samples,
                seed=seed,
            )
            rows.append(
                {
                    "candidate": label,
                    "scope": group_name,
                    "n_pairs": len(group),
                    "baseline_auc10": float(
                        group["auc10_contribution_baseline"].mean()
                    ),
                    "candidate_auc10": float(
                        group["auc10_contribution_candidate"].mean()
                    ),
                    **statistics,
                }
            )
    return pd.DataFrame(rows)


def plot_robustness(table: pd.DataFrame, destination: Path) -> None:
    corrupted = table[table["corruption"] != "clean"].copy()
    aggregate = (
        corrupted.groupby(["method", "corruption"], as_index=False)["auc10"].mean()
    )
    pivot = aggregate.pivot(index="corruption", columns="method", values="auc10")
    axis = pivot.plot(kind="bar", figsize=(9.0, 4.8), width=0.78)
    axis.set_ylabel("Mean AUC@10")
    axis.set_xlabel("")
    axis.set_ylim(0.0, 1.0)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(title="", ncol=min(4, len(pivot.columns)), frameon=False)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(destination, dpi=220, bbox_inches="tight")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", action="append", required=True, help="LABEL=path/to/results.csv")
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/analysis"))
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    loaded = dict(load_method(specification) for specification in args.method)
    if args.baseline not in loaded:
        raise ValueError(f"Baseline {args.baseline!r} is not among {sorted(loaded)}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    conditions = condition_table(loaded)
    paired = paired_table(
        args.baseline,
        loaded,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    conditions.to_csv(args.output_root / "condition_metrics.csv", index=False)
    paired.to_csv(args.output_root / "paired_differences.csv", index=False)
    plot_robustness(conditions, args.output_root / "robustness_auc10.png")
    summary = {
        "baseline": args.baseline,
        "methods": sorted(loaded),
        "bootstrap_samples": args.bootstrap_samples,
        "selected_candidate": (
            str(
                paired[paired["scope"] == "all_corruptions"]
                .sort_values("mean_difference", ascending=False)
                .iloc[0]["candidate"]
            )
            if not paired.empty
            else None
        ),
        "overall_corrupted": paired[paired["scope"] == "all_corruptions"].to_dict(
            orient="records"
        ),
    }
    (args.output_root / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (args.output_root / "selected_candidate.txt").write_text(
        f"{summary['selected_candidate']}\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
