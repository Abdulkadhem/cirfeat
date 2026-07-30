"""Pair-level geometric metrics and statistically valid aggregation helpers."""

from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.spatial import cKDTree


def warp_points(points: np.ndarray, homography: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    homogeneous = np.concatenate([points, np.ones((len(points), 1))], axis=1)
    warped = (homography @ homogeneous.T).T
    valid = np.abs(warped[:, 2]) > 1e-12
    result = np.full((len(points), 2), np.nan, dtype=np.float64)
    result[valid] = warped[valid, :2] / warped[valid, 2:3]
    return result


def corner_error(
    predicted: np.ndarray | None,
    ground_truth: np.ndarray,
    reference_shape: tuple[int, ...],
) -> float:
    if predicted is None or predicted.shape != (3, 3) or not np.isfinite(predicted).all():
        return math.inf
    height, width = reference_shape[:2]
    corners = np.array(
        [[0.0, 0.0], [width - 1.0, 0.0], [width - 1.0, height - 1.0], [0.0, height - 1.0]]
    )
    predicted_corners = warp_points(corners, predicted)
    true_corners = warp_points(corners, ground_truth)
    if not np.isfinite(predicted_corners).all():
        return math.inf
    return float(np.linalg.norm(predicted_corners - true_corners, axis=1).mean())


def estimate_homography(
    points0: np.ndarray,
    points1: np.ndarray,
    *,
    threshold: float = 3.0,
    confidence: float = 0.999,
    max_iterations: int = 10_000,
) -> tuple[np.ndarray | None, np.ndarray]:
    if len(points0) < 4 or len(points1) < 4:
        return None, np.zeros((min(len(points0), len(points1)),), dtype=bool)
    method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
    homography, mask = cv2.findHomography(
        points0.astype(np.float64),
        points1.astype(np.float64),
        method,
        threshold,
        maxIters=max_iterations,
        confidence=confidence,
    )
    return homography, (
        mask.ravel().astype(bool) if mask is not None else np.zeros(len(points0), dtype=bool)
    )


def geometric_inlier_mask(
    points0: np.ndarray,
    points1: np.ndarray,
    homography: np.ndarray,
    *,
    threshold: float = 3.0,
) -> np.ndarray:
    if not len(points0):
        return np.zeros((0,), dtype=bool)
    projected = warp_points(points0, homography)
    return np.isfinite(projected).all(axis=1) & (
        np.linalg.norm(projected - points1, axis=1) <= threshold
    )


def repeatability(
    points0: np.ndarray,
    points1: np.ndarray,
    homography: np.ndarray,
    target_shape: tuple[int, ...],
    *,
    threshold: float = 3.0,
) -> float:
    if not len(points0) or not len(points1):
        return 0.0
    projected = warp_points(points0, homography)
    height, width = target_shape[:2]
    visible = (
        np.isfinite(projected).all(axis=1)
        & (projected[:, 0] >= 0)
        & (projected[:, 0] < width)
        & (projected[:, 1] >= 0)
        & (projected[:, 1] < height)
    )
    projected = projected[visible]
    if not len(projected):
        return 0.0
    distances, _ = cKDTree(points1).query(projected, k=1)
    repeated = int(np.count_nonzero(distances <= threshold))
    return repeated / max(1, min(len(projected), len(points1)))


def normalized_auc(errors: np.ndarray | list[float], threshold: float) -> float:
    values = np.asarray(errors, dtype=np.float64)
    if not len(values):
        return float("nan")
    contributions = np.clip(1.0 - values / threshold, 0.0, 1.0)
    contributions[~np.isfinite(values)] = 0.0
    return float(contributions.mean())


def paired_bootstrap_difference(
    baseline: np.ndarray,
    candidate: np.ndarray,
    *,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, float]:
    baseline = np.asarray(baseline, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)
    if baseline.shape != candidate.shape or baseline.ndim != 1:
        raise ValueError("Paired samples must be one-dimensional and equally shaped")
    differences = candidate - baseline
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(differences), size=(n_resamples, len(differences)))
    means = differences[indices].mean(axis=1)
    return {
        "mean_difference": float(differences.mean()),
        "ci95_low": float(np.quantile(means, 0.025)),
        "ci95_high": float(np.quantile(means, 0.975)),
    }
