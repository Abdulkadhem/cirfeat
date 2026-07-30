#!/usr/bin/env python
"""Render reproducible qualitative HPatches figures for CIR-Feat."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

from cirfeat.corruptions import apply_corruption
from cirfeat.data import HPatchesPair, discover_hpatches_pairs
from cirfeat.extractors import Features, XFeatExtractor, mutual_match
from cirfeat.metrics import corner_error, estimate_homography, geometric_inlier_mask, warp_points

KEYS = ["sequence", "sequence_type", "target_index", "corruption", "severity"]
BLUE = "#2F5D8C"
ORANGE = "#D97706"
INK = "#1F2937"
GREY = "#6B7280"
LIGHT_GREY = "#E5E7EB"
GREEN = "#2F855A"

LABELS = {
    "brightness_reduction": "Brightness",
    "color_desaturation": "Desaturation",
    "contrast_reduction": "Contrast",
    "defocus_blur": "Defocus blur",
    "downsample": "Downsample",
    "gaussian_noise": "Gaussian noise",
    "jpeg": "JPEG",
    "low_light": "Low light",
    "motion_blur": "Motion blur",
    "poisson_noise": "Poisson noise",
}


@dataclass
class RenderedCase:
    sequence: str
    target_index: int
    corruption: str
    seed: int
    reference: np.ndarray
    corrupted: np.ndarray
    homography: np.ndarray
    baseline_features0: Features
    baseline_features1: Features
    baseline_points0: np.ndarray
    baseline_points1: np.ndarray
    baseline_inliers: np.ndarray
    baseline_prediction: np.ndarray | None
    baseline_error: float
    candidate_features0: Features
    candidate_features1: Features
    candidate_points0: np.ndarray
    candidate_points1: np.ndarray
    candidate_inliers: np.ndarray
    candidate_prediction: np.ndarray | None
    candidate_error: float


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": LIGHT_GREY,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def header(fig: plt.Figure, title: str, subtitle: str) -> None:
    fig.suptitle(title, x=0.05, y=0.99, ha="left", va="top", fontsize=13, fontweight="bold")
    fig.text(0.05, 0.955, subtitle, ha="left", va="top", fontsize=8.5, color=GREY)


def save_figure(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    fig.text(
        0.05,
        0.01,
        "Source: HPatches images and deterministic CIR-Feat corruption protocol v1.1.",
        ha="left",
        va="bottom",
        fontsize=6.5,
        color=GREY,
    )
    fig.subplots_adjust(top=0.88, bottom=0.08)
    for suffix in ("png", "pdf"):
        kwargs: dict[str, object] = {"bbox_inches": "tight"}
        if suffix == "png":
            kwargs["dpi"] = 300
        fig.savefig(output_dir / f"{stem}.{suffix}", **kwargs)
    plt.close(fig)


def load_joined(results_root: Path) -> pd.DataFrame:
    baseline = pd.read_csv(results_root / "baseline/xfeat_full_gate.csv")
    candidate = pd.read_csv(
        results_root / "seed0/cirfeat_frequency_gated_full_gate.csv"
    )
    baseline = baseline.rename(
        columns={
            "corner_error": "baseline_corner_error",
            "num_matches": "baseline_matches",
            "num_inliers_gt": "baseline_inliers",
        }
    )
    candidate = candidate.rename(
        columns={
            "corner_error": "candidate_corner_error",
            "num_matches": "candidate_matches",
            "num_inliers_gt": "candidate_inliers",
        }
    )
    joined = baseline[
        KEYS
        + [
            "seed",
            "baseline_corner_error",
            "baseline_matches",
            "baseline_inliers",
        ]
    ].merge(
        candidate[
            KEYS
            + [
                "candidate_corner_error",
                "candidate_matches",
                "candidate_inliers",
            ]
        ],
        on=KEYS,
        validate="one_to_one",
    )
    joined["baseline_auc10"] = np.clip(
        1 - pd.to_numeric(joined["baseline_corner_error"], errors="coerce") / 10,
        0,
        1,
    ).fillna(0)
    joined["candidate_auc10"] = np.clip(
        1 - pd.to_numeric(joined["candidate_corner_error"], errors="coerce") / 10,
        0,
        1,
    ).fillna(0)
    joined["delta"] = joined["candidate_auc10"] - joined["baseline_auc10"]
    return joined


def rank_cases(frame: pd.DataFrame, corruption: str, direction: str) -> pd.DataFrame:
    subset = frame[frame["corruption"] == corruption].copy()
    subset = subset[
        np.isfinite(subset["baseline_corner_error"])
        & np.isfinite(subset["candidate_corner_error"])
    ]
    subset = subset[
        (subset["baseline_matches"] >= 20) & (subset["candidate_matches"] >= 20)
    ]
    if direction == "gain":
        eligible = subset[subset["delta"] > 0].sort_values("delta", ascending=False)
    else:
        eligible = subset[subset["delta"] < 0].sort_values("delta")
    if eligible.empty:
        raise RuntimeError(f"No eligible {direction} case for {corruption}")
    return eligible


def evaluate_method(
    extractor: XFeatExtractor,
    reference: np.ndarray,
    corrupted: np.ndarray,
    homography: np.ndarray,
) -> tuple[Features, Features, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, float]:
    features0, features1 = extractor.extract_many([reference, corrupted])
    points0, points1 = mutual_match(features0, features1)
    inliers = geometric_inlier_mask(points0, points1, homography, threshold=3.0)
    prediction, _ = estimate_homography(points0, points1, threshold=3.0)
    error = corner_error(prediction, homography, reference.shape)
    return features0, features1, points0, points1, inliers, prediction, error


def render_case(
    row: pd.Series,
    pair_index: dict[tuple[str, int], HPatchesPair],
    baseline: XFeatExtractor,
    candidate: XFeatExtractor,
) -> RenderedCase:
    sequence = str(row["sequence"])
    target_index = int(row["target_index"])
    pair = pair_index[(sequence, target_index)]
    reference, target, homography = pair.load(max_edge=1200)
    corruption = str(row["corruption"])
    seed = int(row["seed"])
    corrupted, _ = apply_corruption(
        target,
        corruption,
        int(row["severity"]),
        seed=seed,
    )
    base = evaluate_method(baseline, reference, corrupted, homography)
    adapted = evaluate_method(candidate, reference, corrupted, homography)
    return RenderedCase(
        sequence=sequence,
        target_index=target_index,
        corruption=corruption,
        seed=seed,
        reference=reference,
        corrupted=corrupted,
        homography=homography,
        baseline_features0=base[0],
        baseline_features1=base[1],
        baseline_points0=base[2],
        baseline_points1=base[3],
        baseline_inliers=base[4],
        baseline_prediction=base[5],
        baseline_error=base[6],
        candidate_features0=adapted[0],
        candidate_features1=adapted[1],
        candidate_points0=adapted[2],
        candidate_points1=adapted[3],
        candidate_inliers=adapted[4],
        candidate_prediction=adapted[5],
        candidate_error=adapted[6],
    )


def find_reproducible_case(
    frame: pd.DataFrame,
    corruption: str,
    direction: str,
    pair_index: dict[tuple[str, int], HPatchesPair],
    baseline: XFeatExtractor,
    candidate: XFeatExtractor,
    *,
    minimum_margin: float = 0.5,
    max_trials: int = 20,
) -> tuple[pd.Series, RenderedCase, int]:
    ranked = rank_cases(frame, corruption, direction)
    for rank, (_, row) in enumerate(ranked.head(max_trials).iterrows(), start=1):
        case = render_case(row, pair_index, baseline, candidate)
        improvement = case.baseline_error - case.candidate_error
        if direction == "gain" and improvement >= minimum_margin:
            return row, case, rank
        if direction == "loss" and improvement <= -minimum_margin:
            return row, case, rank
    raise RuntimeError(
        f"No locally reproducible {direction} case for {corruption} "
        f"among the first {max_trials} GPU-ranked observations"
    )


def resize_for_canvas(image: np.ndarray, height: int = 420) -> tuple[np.ndarray, float]:
    scale = height / image.shape[0]
    resized = cv2.resize(image, (round(image.shape[1] * scale), height), interpolation=cv2.INTER_AREA)
    return resized, scale


def draw_matches(
    reference: np.ndarray,
    target: np.ndarray,
    points0: np.ndarray,
    points1: np.ndarray,
    inliers: np.ndarray,
    *,
    max_matches: int = 90,
) -> np.ndarray:
    reference_small, scale0 = resize_for_canvas(reference)
    target_small, scale1 = resize_for_canvas(target)
    height = max(reference_small.shape[0], target_small.shape[0])
    width = reference_small.shape[1] + target_small.shape[1]
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    canvas[: reference_small.shape[0], : reference_small.shape[1]] = reference_small
    offset = reference_small.shape[1]
    canvas[: target_small.shape[0], offset:] = target_small

    if len(points0) > max_matches:
        inlier_indices = np.flatnonzero(inliers)
        outlier_indices = np.flatnonzero(~inliers)
        rng = np.random.default_rng(20260727)
        inlier_keep = inlier_indices[: min(len(inlier_indices), round(max_matches * 0.75))]
        remaining = max_matches - len(inlier_keep)
        outlier_keep = (
            rng.choice(outlier_indices, size=min(remaining, len(outlier_indices)), replace=False)
            if len(outlier_indices)
            else np.asarray([], dtype=int)
        )
        indices = np.concatenate([inlier_keep, outlier_keep])
    else:
        indices = np.arange(len(points0))
    for index in indices:
        point0 = tuple(np.round(points0[index] * scale0).astype(int))
        point1_array = points1[index] * scale1
        point1 = (round(point1_array[0] + offset), round(point1_array[1]))
        color = (140, 95, 35) if inliers[index] else (0, 120, 217)
        thickness = 2 if inliers[index] else 1
        cv2.line(canvas, point0, point1, color, thickness, cv2.LINE_AA)
        cv2.circle(canvas, point0, 2, color, -1, cv2.LINE_AA)
        cv2.circle(canvas, point1, 2, color, -1, cv2.LINE_AA)
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def plot_corruption_montage(
    output_dir: Path,
    pair: HPatchesPair,
    frame: pd.DataFrame,
) -> None:
    _, target, _ = pair.load(max_edge=1200)
    conditions = ["clean"] + list(LABELS)
    fig, axes = plt.subplots(3, 4, figsize=(12, 8))
    for axis, corruption in zip(axes.flat, conditions, strict=False):
        if corruption == "clean":
            image = target
            title = "Clean target"
        else:
            row = frame[
                (frame["sequence"] == pair.sequence)
                & (frame["target_index"] == pair.target_index)
                & (frame["corruption"] == corruption)
            ].iloc[0]
            image, _ = apply_corruption(target, corruption, 5, seed=int(row["seed"]))
            title = LABELS[corruption]
        axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axis.set_title(title, fontsize=9)
        axis.axis("off")
    for axis in axes.flat[len(conditions) :]:
        axis.axis("off")
    header(
        fig,
        "Severity-5 corruption examples used in evaluation",
        f"One HPatches target image ({pair.sequence}, pair 1→{pair.target_index}); geometry is unchanged.",
    )
    save_figure(fig, output_dir, "fig22_corruption_montage")


def plot_match_grid(
    output_dir: Path,
    cases: list[RenderedCase],
    stem: str,
    title: str,
    subtitle: str,
) -> None:
    fig, axes = plt.subplots(len(cases), 2, figsize=(12, 4.4 * len(cases)))
    if len(cases) == 1:
        axes = np.asarray([axes])
    for row_index, case in enumerate(cases):
        for column_index, method in enumerate(("baseline", "candidate")):
            if method == "baseline":
                canvas = draw_matches(
                    case.reference,
                    case.corrupted,
                    case.baseline_points0,
                    case.baseline_points1,
                    case.baseline_inliers,
                )
                error = case.baseline_error
                matches = len(case.baseline_points0)
                inliers = int(case.baseline_inliers.sum())
                name = "XFeat"
            else:
                canvas = draw_matches(
                    case.reference,
                    case.corrupted,
                    case.candidate_points0,
                    case.candidate_points1,
                    case.candidate_inliers,
                )
                error = case.candidate_error
                matches = len(case.candidate_points0)
                inliers = int(case.candidate_inliers.sum())
                name = "CIR-Feat"
            axis = axes[row_index, column_index]
            axis.imshow(canvas)
            axis.set_title(
                f"{LABELS[case.corruption]} · {name}\n"
                f"corner error={error:.2f}px · matches={matches} · GT inliers={inliers}",
                fontsize=9,
            )
            axis.axis("off")
    header(fig, title, subtitle)
    fig.text(
        0.5,
        0.045,
        "Blue lines: ground-truth geometric inliers. Orange lines: outliers. "
        "Only a deterministic subset of matches is drawn for readability.",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color=GREY,
    )
    save_figure(fig, output_dir, stem)


def draw_keypoints(image: np.ndarray, features: Features, max_points: int = 500) -> np.ndarray:
    output = image.copy()
    order = np.argsort(features.scores)[::-1][:max_points]
    for index in order:
        point = tuple(np.round(features.keypoints[index]).astype(int))
        cv2.circle(output, point, 2, (140, 95, 35), 1, cv2.LINE_AA)
    return cv2.cvtColor(output, cv2.COLOR_BGR2RGB)


def plot_keypoints(output_dir: Path, cases: list[RenderedCase]) -> None:
    fig, axes = plt.subplots(len(cases), 2, figsize=(10, 4.3 * len(cases)))
    for row_index, case in enumerate(cases):
        baseline = draw_keypoints(case.corrupted, case.baseline_features1)
        candidate = draw_keypoints(case.corrupted, case.candidate_features1)
        for column_index, (name, image, count) in enumerate(
            [
                ("XFeat", baseline, len(case.baseline_features1.keypoints)),
                ("CIR-Feat", candidate, len(case.candidate_features1.keypoints)),
            ]
        ):
            axis = axes[row_index, column_index]
            axis.imshow(image)
            axis.set_title(f"{LABELS[case.corruption]} · {name} · {count} keypoints")
            axis.axis("off")
    header(
        fig,
        "Detected keypoints under severe noise",
        "Top-scoring keypoints on the same severity-5 targets; up to 500 locations are drawn.",
    )
    save_figure(fig, output_dir, "fig26_noise_keypoints")


def polygon_points(
    prediction: np.ndarray | None,
    reference_shape: tuple[int, ...],
) -> np.ndarray | None:
    if prediction is None:
        return None
    height, width = reference_shape[:2]
    corners = np.asarray(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=float,
    )
    points = warp_points(corners, prediction)
    return points if np.isfinite(points).all() else None


def plot_homography_overlays(output_dir: Path, cases: list[RenderedCase]) -> None:
    fig, axes = plt.subplots(1, len(cases), figsize=(6 * len(cases), 4.8))
    if len(cases) == 1:
        axes = np.asarray([axes])
    legend = [
        mpl.lines.Line2D([0], [0], color=GREEN, linewidth=2, label="Ground truth"),
        mpl.lines.Line2D([0], [0], color=ORANGE, linewidth=2, label="XFeat"),
        mpl.lines.Line2D([0], [0], color=BLUE, linewidth=2, label="CIR-Feat"),
    ]
    for axis, case in zip(axes, cases, strict=True):
        axis.imshow(cv2.cvtColor(case.corrupted, cv2.COLOR_BGR2RGB))
        polygons = [
            (polygon_points(case.homography, case.reference.shape), GREEN),
            (polygon_points(case.baseline_prediction, case.reference.shape), ORANGE),
            (polygon_points(case.candidate_prediction, case.reference.shape), BLUE),
        ]
        for polygon, color in polygons:
            if polygon is None:
                continue
            closed = np.vstack([polygon, polygon[0]])
            axis.plot(closed[:, 0], closed[:, 1], color=color, linewidth=2)
        axis.set_title(
            f"{LABELS[case.corruption]} · {case.sequence}\n"
            f"XFeat {case.baseline_error:.2f}px → CIR-Feat {case.candidate_error:.2f}px",
            fontsize=9,
        )
        axis.axis("off")
    axes[-1].legend(handles=legend, loc="lower right")
    header(
        fig,
        "Estimated homography footprints on corrupted targets",
        "Projected reference-image corners show where each method places the planar region.",
    )
    save_figure(fig, output_dir, "fig27_homography_overlays")


def plot_case_summary(output_dir: Path, cases: list[RenderedCase]) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.4))
    legend = [
        mpl.lines.Line2D([0], [0], color=GREEN, linewidth=2.2, label="Ground truth"),
        mpl.lines.Line2D([0], [0], color=ORANGE, linewidth=2.2, label="XFeat"),
        mpl.lines.Line2D([0], [0], color=BLUE, linewidth=2.2, label="CIR-Feat"),
    ]
    for axis, case in zip(axes.flat, cases, strict=True):
        axis.imshow(cv2.cvtColor(case.corrupted, cv2.COLOR_BGR2RGB))
        height, width = case.corrupted.shape[:2]
        polygons = [
            (polygon_points(case.homography, case.reference.shape), GREEN),
            (polygon_points(case.baseline_prediction, case.reference.shape), ORANGE),
            (polygon_points(case.candidate_prediction, case.reference.shape), BLUE),
        ]
        for polygon, color in polygons:
            if polygon is None:
                continue
            closed = np.vstack([polygon, polygon[0]])
            axis.plot(closed[:, 0], closed[:, 1], color=color, linewidth=2.0)
        # keep the view on the corrupted image; footprints far outside simply clip
        axis.set_xlim(-0.5, width - 0.5)
        axis.set_ylim(height - 0.5, -0.5)
        delta = case.candidate_error - case.baseline_error
        # green: improvement crosses the 10px AUC@10 threshold (metric-positive);
        # blue: improved but candidate still >= 10px (qualitative recovery only);
        # orange: regression.
        if delta < 0 and case.candidate_error < 10.0:
            title_color = GREEN
        elif delta < 0:
            title_color = BLUE
        else:
            title_color = ORANGE
        axis.set_title(
            f"{LABELS[case.corruption]} · {case.sequence}\n"
            f"{case.baseline_error:.2f}px → {case.candidate_error:.2f}px "
            f"({delta:+.2f}px)",
            color=title_color,
            fontsize=9,
        )
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_edgecolor(title_color)
            spine.set_linewidth(1.8)
    axes.flat[-1].legend(handles=legend, loc="lower right", fontsize=7.5, framealpha=0.9)
    header(
        fig,
        "Illustrative success and failure cases with estimated homography footprints",
        "Overlays project the reference corners under each estimate. Green title: crosses the 10px AUC@10 "
        "threshold; blue: improved but still ≥ 10px; orange: regression. GPU-ranked, locally reproduced, descriptive only.",
    )
    save_figure(fig, output_dir, "fig28_success_failure_cases")


def make_contact_sheet(output_dir: Path) -> None:
    paths = sorted(output_dir.glob("fig*.png"))
    cell_width, cell_height = 520, 360
    columns = 2
    rows = int(np.ceil(len(paths) / columns))
    sheet = Image.new("RGB", (columns * cell_width, rows * cell_height), "white")
    draw = ImageDraw.Draw(sheet)
    for index, path in enumerate(paths):
        image = Image.open(path).convert("RGB")
        image.thumbnail((cell_width - 20, cell_height - 45))
        image = ImageOps.expand(image, border=1, fill="#D1D5DB")
        x = (index % columns) * cell_width + (cell_width - image.width) // 2
        y = (index // columns) * cell_height + 25
        sheet.paste(image, (x, y))
        draw.text(
            (index % columns * cell_width + 10, index // columns * cell_height + 7),
            path.stem,
            fill=INK,
        )
    sheet.save(output_dir / "qualitative_contact_sheet.png", quality=92)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("paper/figures/qualitative"),
    )
    args = parser.parse_args()
    project_root = args.project_root.resolve()
    output_dir = (project_root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_style()

    results_root = project_root / "outputs/vast_full_sharded"
    joined = load_joined(results_root)
    pairs = discover_hpatches_pairs(project_root / "data/hpatches")
    pair_index = {(pair.sequence, pair.target_index): pair for pair in pairs}

    baseline = XFeatExtractor(top_k=1024, device="cpu", inference_batch_size=2)
    candidate = XFeatExtractor(
        top_k=1024,
        device="cpu",
        checkpoint=project_root
        / "outputs/vast_seed0/training/frequency_gated_seed0/best.pt",
        inference_batch_size=2,
    )
    selected_rows: dict[str, pd.Series] = {}
    rendered: dict[str, RenderedCase] = {}
    gpu_ranks: dict[str, int] = {}
    for corruption in ("gaussian_noise", "poisson_noise", "motion_blur", "jpeg"):
        row, case, rank = find_reproducible_case(
            joined,
            corruption,
            "gain",
            pair_index,
            baseline,
            candidate,
        )
        selected_rows[corruption] = row
        rendered[corruption] = case
        gpu_ranks[corruption] = rank
    for corruption in ("brightness_reduction", "color_desaturation"):
        row, case, rank = find_reproducible_case(
            joined,
            corruption,
            "loss",
            pair_index,
            baseline,
            candidate,
        )
        selected_rows[corruption] = row
        rendered[corruption] = case
        gpu_ranks[corruption] = rank

    montage_pair = pair_index[("i_ajuntament", 4)]
    plot_corruption_montage(output_dir, montage_pair, joined)
    plot_match_grid(
        output_dir,
        [rendered["gaussian_noise"], rendered["poisson_noise"]],
        "fig23_noise_matching",
        "Feature matching under severe noise",
        "GPU-ranked gains retained after local direction reproduction; both methods use top-k=1024.",
    )
    plot_match_grid(
        output_dir,
        [rendered["motion_blur"], rendered["jpeg"]],
        "fig24_blur_compression_matching",
        "Feature matching under blur and compression",
        "GPU-ranked gains retained after local direction reproduction from the saved checkpoints.",
    )
    plot_match_grid(
        output_dir,
        [rendered["brightness_reduction"], rendered["color_desaturation"]],
        "fig25_photometric_failure_matching",
        "Photometric failure examples",
        "GPU-ranked losses retained after local direction reproduction expose failure modes.",
    )
    plot_keypoints(
        output_dir,
        [rendered["gaussian_noise"], rendered["poisson_noise"]],
    )
    plot_homography_overlays(
        output_dir,
        [rendered["gaussian_noise"], rendered["motion_blur"]],
    )
    plot_case_summary(output_dir, list(rendered.values()))

    manifest = []
    for corruption, row in selected_rows.items():
        case = rendered[corruption]
        manifest.append(
            {
                "corruption": corruption,
                "selection": "GPU-ranked gain with locally reproduced direction"
                if corruption
                in {"gaussian_noise", "poisson_noise", "motion_blur", "jpeg"}
                else "GPU-ranked loss with locally reproduced direction",
                "gpu_rank_checked_until_local_direction_matched": gpu_ranks[corruption],
                "sequence": str(row["sequence"]),
                "target_index": int(row["target_index"]),
                "severity": int(row["severity"]),
                "seed": int(row["seed"]),
                "saved_baseline_corner_error": float(row["baseline_corner_error"]),
                "saved_candidate_corner_error": float(row["candidate_corner_error"]),
                "rendered_baseline_corner_error": float(case.baseline_error),
                "rendered_candidate_corner_error": float(case.candidate_error),
            }
        )
    (output_dir / "selected_cases.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    make_contact_sheet(output_dir)
    print(f"Generated 7 qualitative figures in PNG/PDF at {output_dir}")


if __name__ == "__main__":
    main()
