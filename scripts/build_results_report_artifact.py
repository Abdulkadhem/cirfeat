#!/usr/bin/env python
"""Build the canonical artifact payload for the CIR-Feat technical report."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd


def source(source_id: str, label: str, path: str) -> dict[str, object]:
    reader = "read_json_auto" if path.endswith(".json") else "read_csv_auto"
    return {
        "id": source_id,
        "label": label,
        "path": path,
        "query": {
            "engine": "duckdb",
            "language": "sql",
            "sql": f"SELECT * FROM {reader}('{path}')",
            "description": f"Loads the reviewed local source: {label}.",
            "tables_used": [path],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("paper/results_report_artifact.json"),
    )
    args = parser.parse_args()
    root = args.project_root.resolve()
    figure_root = root / "paper/figures/generated"
    results_root = root / "outputs/vast_full_sharded"

    full_validation = json.loads(
        (results_root / "analysis/multiseed_validation.json").read_text(encoding="utf-8")
    )
    holdout_validation = json.loads(
        (results_root / "analysis/multiseed_holdout_validation.json").read_text(
            encoding="utf-8"
        )
    )
    corruption = pd.read_csv(figure_root / "source_corruption_summary.csv")
    corruption["label"] = corruption["corruption"].str.replace("_", " ").str.title()
    ablation = pd.read_csv(figure_root / "source_ablation_summary.csv")

    baseline = pd.read_csv(results_root / "baseline/xfeat_full_gate.csv")
    seeds = [
        pd.read_csv(
            results_root
            / f"seed{index}/cirfeat_frequency_gated_full_gate.csv"
        )
        for index in range(3)
    ]
    keys = ["sequence", "target_index", "corruption", "severity"]
    paired = baseline[keys + ["corner_error"]].rename(
        columns={"corner_error": "baseline_error"}
    )
    for index, frame in enumerate(seeds):
        paired = paired.merge(
            frame[keys + ["corner_error"]].rename(
                columns={"corner_error": f"seed{index}_error"}
            ),
            on=keys,
            validate="one_to_one",
        )
    paired = paired[paired["corruption"] != "clean"].copy()
    paired["baseline_auc10"] = np.clip(1 - paired["baseline_error"] / 10, 0, 1)
    for index in range(3):
        paired[f"seed{index}_auc10"] = np.clip(
            1 - paired[f"seed{index}_error"] / 10,
            0,
            1,
        )
    paired["cirfeat_auc10"] = paired[
        ["seed0_auc10", "seed1_auc10", "seed2_auc10"]
    ].mean(axis=1)
    sequence = (
        paired.groupby("sequence")
        .agg(
            xfeat_auc10=("baseline_auc10", "mean"),
            cirfeat_auc10=("cirfeat_auc10", "mean"),
            observations=("corruption", "size"),
        )
        .reset_index()
    )
    sequence["sequence_type"] = np.where(
        sequence["sequence"].str.startswith("i_"),
        "Illumination",
        "Viewpoint",
    )
    sequence["delta"] = sequence["cirfeat_auc10"] - sequence["xfeat_auc10"]

    seed_effects = []
    for item in full_validation["per_seed"]:
        low, high = item["sequence_cluster_ci95"]
        seed_effects.append(
            {
                "seed": str(item["seed"]).replace("seed", "Seed "),
                "delta": item["mean_difference"],
                "ci95_low": low,
                "ci95_high": high,
            }
        )
    full_low, full_high = full_validation["hierarchical_sequence_seed_ci95"]
    holdout_low, holdout_high = holdout_validation["hierarchical_sequence_seed_ci95"]
    uncertainty = [
        {
            "scope": "Full, three-seed mean",
            "pairs": 580,
            "delta": full_validation["mean_difference"],
            "ci95_low": full_low,
            "ci95_high": full_high,
            "interpretation": "Interval includes zero",
        },
        {
            "scope": "Selection-excluded, three-seed mean",
            "pairs": 530,
            "delta": holdout_validation["mean_difference"],
            "ci95_low": holdout_low,
            "ci95_high": holdout_high,
            "interpretation": "Interval includes zero",
        },
    ]

    generated_at = datetime.now(UTC).replace(microsecond=0).isoformat()
    sources = [
        source(
            "full_gate",
            "Merged full-gate HPatches evaluation",
            "outputs/vast_full_sharded/analysis/condition_metrics.csv",
        ),
        source(
            "cluster_validation",
            "Sequence-clustered and hierarchical validation",
            "outputs/vast_full_sharded/analysis/multiseed_validation.json",
        ),
        source(
            "holdout_validation",
            "Selection-excluded validation",
            "outputs/vast_full_sharded/analysis/multiseed_holdout_validation.json",
        ),
        source(
            "ablation_gate",
            "Selection-gate ablation summary",
            "paper/figures/generated/source_ablation_summary.csv",
        ),
    ]
    artifact = {
        "surface": "report",
        "manifest": {
            "version": 1,
            "surface": "report",
            "title": "CIR-Feat Results Evidence Pack",
            "description": (
                "Technical validation report for the completed HPatches "
                "severity-5 evaluation."
            ),
            "generatedAt": generated_at,
            "cards": [
                {
                    "id": "baseline_auc",
                    "description": "Frozen XFeat across ten severity-5 corruptions.",
                    "dataset": "headline",
                    "sourceId": "full_gate",
                    "metrics": [
                        {
                            "label": "XFeat corrupted AUC@10",
                            "field": "baseline_auc10",
                            "format": "number",
                        }
                    ],
                },
                {
                    "id": "candidate_auc",
                    "description": "Mean of the three CIR-Feat training seeds.",
                    "dataset": "headline",
                    "sourceId": "full_gate",
                    "metrics": [
                        {
                            "label": "CIR-Feat corrupted AUC@10",
                            "field": "candidate_auc10",
                            "format": "number",
                        }
                    ],
                },
                {
                    "id": "mean_delta",
                    "description": "Three-seed paired change versus XFeat.",
                    "dataset": "headline",
                    "sourceId": "cluster_validation",
                    "metrics": [
                        {
                            "label": "Mean Δ AUC@10",
                            "field": "mean_delta",
                            "format": "number",
                            "signed": True,
                        }
                    ],
                },
                {
                    "id": "holdout_delta",
                    "description": "Change after removing the 50 selection-gate pairs.",
                    "dataset": "headline",
                    "sourceId": "holdout_validation",
                    "metrics": [
                        {
                            "label": "Selection-excluded Δ",
                            "field": "holdout_delta",
                            "format": "number",
                            "signed": True,
                        }
                    ],
                },
            ],
            "charts": [
                {
                    "id": "corruption_delta",
                    "title": "AUC@10 change by corruption",
                    "subtitle": (
                        "Three-seed mean over 580 pairs per condition; "
                        "positive values favor CIR-Feat."
                    ),
                    "type": "bar",
                    "dataset": "corruption",
                    "sourceId": "full_gate",
                    "encodings": {
                        "x": {
                            "field": "label",
                            "type": "nominal",
                            "label": "Corruption",
                        },
                        "y": {
                            "field": "delta",
                            "type": "quantitative",
                            "label": "Δ AUC@10",
                            "format": "number",
                        },
                        "tooltip": [
                            {
                                "field": "xfeat_auc10",
                                "type": "quantitative",
                                "label": "XFeat AUC@10",
                                "format": "number",
                            },
                            {
                                "field": "cirfeat_auc10",
                                "type": "quantitative",
                                "label": "CIR-Feat AUC@10",
                                "format": "number",
                            },
                        ],
                    },
                    "layout": "full",
                },
                {
                    "id": "sequence_scatter",
                    "title": "Sequence-level AUC@10 comparison",
                    "subtitle": (
                        "One point per HPatches sequence; above-diagonal "
                        "points favor CIR-Feat."
                    ),
                    "type": "scatter",
                    "dataset": "sequence",
                    "sourceId": "full_gate",
                    "encodings": {
                        "x": {
                            "field": "xfeat_auc10",
                            "type": "quantitative",
                            "label": "XFeat AUC@10",
                            "format": "number",
                        },
                        "y": {
                            "field": "cirfeat_auc10",
                            "type": "quantitative",
                            "label": "CIR-Feat AUC@10",
                            "format": "number",
                        },
                        "color": {
                            "field": "sequence_type",
                            "type": "nominal",
                            "label": "Sequence type",
                        },
                        "tooltip": [
                            {
                                "field": "sequence",
                                "type": "nominal",
                                "label": "Sequence",
                            },
                            {
                                "field": "delta",
                                "type": "quantitative",
                                "label": "Δ AUC@10",
                                "format": "number",
                            },
                        ],
                    },
                    "layout": "full",
                },
                {
                    "id": "ablation",
                    "title": "Selection-gate AUC@10 by variant",
                    "subtitle": (
                        "Ten HPatches sequences and 500 corrupted observations "
                        "per model."
                    ),
                    "type": "bar",
                    "dataset": "ablation",
                    "sourceId": "ablation_gate",
                    "encodings": {
                        "x": {
                            "field": "variant",
                            "type": "nominal",
                            "label": "Variant",
                        },
                        "y": {
                            "field": "auc10",
                            "type": "quantitative",
                            "label": "Gate AUC@10",
                            "format": "number",
                        },
                    },
                    "layout": "full",
                },
            ],
            "tables": [
                {
                    "id": "uncertainty_table",
                    "title": "Aggregate uncertainty checks",
                    "subtitle": (
                        "Hierarchical intervals resample HPatches sequences "
                        "and training seeds."
                    ),
                    "dataset": "uncertainty",
                    "sourceId": "cluster_validation",
                    "defaultSort": {"field": "pairs", "direction": "desc"},
                    "columns": [
                        {"field": "scope", "label": "Scope", "type": "text"},
                        {"field": "pairs", "label": "Pairs", "format": "number"},
                        {
                            "field": "delta",
                            "label": "Δ AUC@10",
                            "format": "number",
                            "movement": True,
                        },
                        {"field": "ci95_low", "label": "CI low", "format": "number"},
                        {"field": "ci95_high", "label": "CI high", "format": "number"},
                        {
                            "field": "interpretation",
                            "label": "Interpretation",
                            "type": "text",
                        },
                    ],
                },
                {
                    "id": "seed_table",
                    "title": "Seed-level sequence-clustered effects",
                    "subtitle": "Each seed is paired with the same XFeat observations.",
                    "dataset": "seed_effects",
                    "sourceId": "cluster_validation",
                    "defaultSort": {"field": "delta", "direction": "desc"},
                    "columns": [
                        {"field": "seed", "label": "Seed", "type": "text"},
                        {
                            "field": "delta",
                            "label": "Δ AUC@10",
                            "format": "number",
                            "movement": True,
                        },
                        {"field": "ci95_low", "label": "CI low", "format": "number"},
                        {"field": "ci95_high", "label": "CI high", "format": "number"},
                    ],
                },
            ],
            "sources": sources,
            "blocks": [
                {
                    "id": "title",
                    "type": "markdown",
                    "body": "# CIR-Feat Results Evidence Pack",
                },
                {
                    "id": "technical_summary",
                    "type": "markdown",
                    "body": (
                        "## Technical summary\n\n"
                        "CIR-Feat produces a small positive mean change under ten "
                        "severity-5 corruptions, concentrated in Gaussian and "
                        "Poisson noise. The full three-seed hierarchical interval "
                        "and the selection-excluded interval both include zero, so "
                        "the evidence supports a targeted robustness signal rather "
                        "than a resolved universal improvement."
                    ),
                },
                {
                    "id": "metrics",
                    "type": "metric-strip",
                    "cardIds": [
                        "baseline_auc",
                        "candidate_auc",
                        "mean_delta",
                        "holdout_delta",
                    ],
                },
                {
                    "id": "findings",
                    "type": "markdown",
                    "body": (
                        "## The effect varies substantially by corruption\n\n"
                        "Noise conditions improve most, while brightness reduction "
                        "and desaturation regress. The chart should be read as "
                        "descriptive subgroup evidence because no multiplicity "
                        "correction was applied."
                    ),
                },
                {
                    "id": "corruption_chart",
                    "type": "chart",
                    "chartId": "corruption_delta",
                    "layout": "full",
                },
                {
                    "id": "sequence_interpretation",
                    "type": "markdown",
                    "body": (
                        "## Sequence-level changes are heterogeneous\n\n"
                        "The methods remain close on most sequences, with positive "
                        "and negative exceptions. This heterogeneity motivates "
                        "clustered inference rather than treating all corruption "
                        "rows as independent."
                    ),
                },
                {
                    "id": "sequence_chart",
                    "type": "chart",
                    "chartId": "sequence_scatter",
                    "layout": "full",
                },
                {
                    "id": "definitions",
                    "type": "markdown",
                    "body": (
                        "## Scope and metric definitions\n\n"
                        "**Population:** 116 HPatches sequences and 580 clean-to-"
                        "target image pairs. **Conditions:** ten single corruptions "
                        "at severity 5, with the reference kept clean. **Primary "
                        "metric:** normalized AUC of homography corner error up to "
                        "10 pixels. **Baseline:** frozen XFeat with the same top-k, "
                        "matching, and MAGSAC settings."
                    ),
                },
                {
                    "id": "methodology",
                    "type": "markdown",
                    "body": (
                        "## Statistical validation\n\n"
                        "Pairing is exact across methods. Sequence-clustered "
                        "bootstrap resamples the 116 HPatches sequences. The "
                        "hierarchical analysis resamples sequences and the three "
                        "training seeds. A sensitivity analysis removes all 50 "
                        "pairs used by the model-selection gate."
                    ),
                },
                {
                    "id": "uncertainty",
                    "type": "table",
                    "tableId": "uncertainty_table",
                    "layout": "full",
                },
                {
                    "id": "seed_detail",
                    "type": "table",
                    "tableId": "seed_table",
                    "layout": "full",
                },
                {
                    "id": "ablation_interpretation",
                    "type": "markdown",
                    "body": (
                        "## Subsequent variants do not beat the original gated "
                        "Haar adapter\n\nDynamic sampling, balancing, local "
                        "distillation, multiscale features, a lower learning rate, "
                        "and a wider adapter all remain below the original selected "
                        "configuration on the gate."
                    ),
                },
                {
                    "id": "ablation_chart",
                    "type": "chart",
                    "chartId": "ablation",
                    "layout": "full",
                },
                {
                    "id": "limitations",
                    "type": "markdown",
                    "body": (
                        "## Limitations and uncertainty\n\n"
                        "- The completed full evaluation covers only severity 5 "
                        "and single corruptions.\n"
                        "- Three seeds are insufficient to tightly resolve "
                        "training uncertainty.\n"
                        "- HPatches is planar and synthetic corruptions do not "
                        "cover weather, rolling shutter, or SLAM trajectories.\n"
                        "- The selected-seed full result partially overlaps the "
                        "selection population.\n"
                        "- Corruption-level effects are exploratory and not "
                        "multiplicity adjusted."
                    ),
                },
                {
                    "id": "next_steps",
                    "type": "markdown",
                    "body": (
                        "## Recommended next steps\n\n"
                        "1. Evaluate a frozen checkpoint on a genuinely external "
                        "dataset.\n"
                        "2. Complete multiseverity and compound-corruption runs.\n"
                        "3. Add contemporary local-feature baselines under the "
                        "identical corruption generator.\n"
                        "4. Preserve the noise-oriented claim unless broader "
                        "evidence changes the conclusion."
                    ),
                },
                {
                    "id": "questions",
                    "type": "markdown",
                    "body": (
                        "## Further questions\n\n"
                        "Does an explicitly selective gate preserve the noise gain "
                        "while preventing photometric regressions? Does the effect "
                        "transfer to non-planar matching, visual odometry, or "
                        "longer image sequences?"
                    ),
                },
            ],
        },
        "snapshot": {
            "version": 1,
            "generatedAt": generated_at,
            "status": "ready",
            "datasets": {
                "headline": [
                    {
                        "baseline_auc10": full_validation["baseline_auc10"],
                        "candidate_auc10": full_validation["three_seed_auc10"],
                        "mean_delta": full_validation["mean_difference"],
                        "holdout_delta": holdout_validation["mean_difference"],
                    }
                ],
                "corruption": corruption[
                    ["label", "xfeat_auc10", "cirfeat_auc10", "delta"]
                ].to_dict(orient="records"),
                "sequence": sequence.to_dict(orient="records"),
                "seed_effects": seed_effects,
                "uncertainty": uncertainty,
                "ablation": ablation[
                    ["variant", "auc10", "delta", "ci_low", "ci_high", "champion"]
                ].to_dict(orient="records"),
            },
        },
        "sources": sources,
        "package_info": {
            "root": "cirfeat-results",
            "manifestPath": "paper/results_report_artifact.json",
            "snapshotPath": "paper/results_report_artifact.json",
        },
    }
    output = (root / args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(artifact, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
