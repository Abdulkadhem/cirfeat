"""HPatches clean-to-corrupted evaluation with pair-level outputs."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .corruptions import apply_corruption
from .data import discover_hpatches_pairs
from .extractors import FeatureExtractor, mutual_match
from .metrics import (
    corner_error,
    estimate_homography,
    geometric_inlier_mask,
    normalized_auc,
    repeatability,
)

PAIR_FIELDS = [
    "method",
    "sequence",
    "sequence_type",
    "target_index",
    "corruption",
    "severity",
    "seed",
    "num_keypoints_reference",
    "num_keypoints_target",
    "num_matches",
    "num_inliers_gt",
    "inlier_ratio_gt",
    "ransac_inlier_ratio",
    "repeatability",
    "corner_error",
    "reference_ms",
    "target_ms",
]


def stable_condition_seed(
    base_seed: int,
    pair_index: int,
    corruption: str,
    severity: int,
) -> int:
    """Return a profile-order-independent uint32 seed for one condition."""
    payload = (
        f"cirfeat-eval-seed-v2|{base_seed}|{pair_index}|{corruption}|{severity}"
    ).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def evaluate_hpatches(
    extractor: FeatureExtractor,
    *,
    hpatches_root: str | Path,
    output_csv: str | Path,
    corruptions: tuple[str, ...],
    severities: tuple[int, ...],
    seed: int = 0,
    max_sequences: int | None = None,
    max_edge: int | None = 1200,
    ransac_threshold: float = 3.0,
    num_shards: int = 1,
    shard_index: int = 0,
) -> dict[str, object]:
    if num_shards < 1:
        raise ValueError("num_shards must be at least 1")
    if not 0 <= shard_index < num_shards:
        raise ValueError("shard_index must be in [0, num_shards)")
    all_pairs = discover_hpatches_pairs(hpatches_root, max_sequences=max_sequences)
    indexed_pairs = list(enumerate(all_pairs))[shard_index::num_shards]
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []

    reference_cache: dict[Path, object] = {}
    conditions = (("clean", 0),) + tuple(
        (corruption, severity) for corruption in corruptions for severity in severities
    )
    for pair_index, pair in tqdm(
        indexed_pairs,
        desc=f"Evaluating {extractor.name} shard {shard_index + 1}/{num_shards}",
        unit="pair",
    ):
        reference, target, homography = pair.load(max_edge=max_edge)
        if pair.reference_path not in reference_cache:
            reference_cache[pair.reference_path] = extractor.extract(reference)
        reference_features = reference_cache[pair.reference_path]
        evaluated_targets = []
        condition_seeds = []
        for corruption, severity in conditions:
            condition_seed = stable_condition_seed(
                seed, pair_index, corruption, severity
            )
            condition_seeds.append(condition_seed)
            if corruption == "clean":
                evaluated_target = target
            else:
                evaluated_target, _ = apply_corruption(
                    target, corruption, severity, seed=condition_seed
                )
            evaluated_targets.append(evaluated_target)
        target_feature_sets = extractor.extract_many(evaluated_targets)
        for (corruption, severity), condition_seed, evaluated_target, target_features in zip(
            conditions,
            condition_seeds,
            evaluated_targets,
            target_feature_sets,
            strict=True,
        ):
            points0, points1 = mutual_match(reference_features, target_features)
            predicted, ransac_inliers = estimate_homography(
                points0, points1, threshold=ransac_threshold
            )
            gt_inliers = geometric_inlier_mask(
                points0, points1, homography, threshold=ransac_threshold
            )
            rows.append(
                {
                    "method": extractor.name,
                    "sequence": pair.sequence,
                    "sequence_type": pair.sequence_type,
                    "target_index": pair.target_index,
                    "corruption": corruption,
                    "severity": severity,
                    "seed": condition_seed,
                    "num_keypoints_reference": len(reference_features.keypoints),
                    "num_keypoints_target": len(target_features.keypoints),
                    "num_matches": len(points0),
                    "num_inliers_gt": int(gt_inliers.sum()),
                    "inlier_ratio_gt": float(gt_inliers.mean()) if len(gt_inliers) else 0.0,
                    "ransac_inlier_ratio": (
                        float(ransac_inliers.mean()) if len(ransac_inliers) else 0.0
                    ),
                    "repeatability": repeatability(
                        reference_features.keypoints,
                        target_features.keypoints,
                        homography,
                        evaluated_target.shape,
                        threshold=ransac_threshold,
                    ),
                    "corner_error": corner_error(predicted, homography, reference.shape),
                    "reference_ms": reference_features.elapsed_ms,
                    "target_ms": target_features.elapsed_ms,
                }
            )

    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PAIR_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize_rows(rows)
    output_csv.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    return summary


def summarize_rows(rows: list[dict[str, object]]) -> dict[str, object]:
    groups: dict[tuple[str, int], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[(str(row["corruption"]), int(row["severity"]))].append(row)
    conditions = []
    for (corruption, severity), group in sorted(groups.items()):
        errors = np.asarray([float(row["corner_error"]) for row in group])
        conditions.append(
            {
                "corruption": corruption,
                "severity": severity,
                "n_pairs": len(group),
                "auc_3": normalized_auc(errors, 3.0),
                "auc_5": normalized_auc(errors, 5.0),
                "auc_10": normalized_auc(errors, 10.0),
                "success_10": float(np.mean(errors <= 10.0)),
                "median_corner_error": (
                    float(np.median(errors[np.isfinite(errors)]))
                    if np.isfinite(errors).any()
                    else None
                ),
                "mean_inlier_ratio": float(
                    np.mean([float(row["inlier_ratio_gt"]) for row in group])
                ),
                "mean_repeatability": float(
                    np.mean([float(row["repeatability"]) for row in group])
                ),
                "median_target_ms": float(np.median([float(row["target_ms"]) for row in group])),
            }
        )
    return {
        "method": str(rows[0]["method"]) if rows else None,
        "n_observations": len(rows),
        "conditions": conditions,
    }
