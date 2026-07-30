"""Build a real, data-driven Figure 1 (problem landscape) for CIR-Feat.

Uses the actual corruption generator on a real HPatches scene and shows, for each
corruption at severity 5, both the corrupted image and a per-pixel change map
|C(I) - I|. Geometry is preserved (identical dimensions, valid homography), so the
maps isolate appearance/feature-evidence shift rather than scene motion.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cirfeat.corruptions import apply_corruption  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "data/hpatches/hpatches-sequences-release/i_fenis/1.ppm"
OUT = ROOT / "paper/ijimai_submission/figures/fig01_problem_landscape_real"
SEED = 20260729
SEVERITY = 5

# (corruption name, human label)
PANELS = [
    ("clean", "Clean reference"),
    ("gaussian_noise", "Gaussian noise"),
    ("motion_blur", "Motion blur"),
    ("jpeg", "JPEG compression"),
    ("low_light", "Low light"),
    ("downsample", "Downsampling"),
]


def load_rgb(path: Path, max_w: int = 640) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    h, w = bgr.shape[:2]
    if w > max_w:
        scale = max_w / w
        bgr = cv2.resize(bgr, (max_w, round(h * scale)), interpolation=cv2.INTER_AREA)
    return bgr  # keep BGR for the corruption pipeline; convert only at display


def main() -> None:
    base = load_rgb(IMG)
    ncols = len(PANELS)
    fig, axes = plt.subplots(
        2, ncols, figsize=(2.05 * ncols, 4.6),
        gridspec_kw={"height_ratios": [1.0, 1.0], "hspace": 0.08, "wspace": 0.04},
    )

    diff_max = 96.0  # fixed scale (0..255) so panels are comparable
    for col, (name, label) in enumerate(PANELS):
        corrupted, _ = apply_corruption(base, name, SEVERITY, seed=SEED)
        rgb = cv2.cvtColor(corrupted, cv2.COLOR_BGR2RGB)

        ax_img = axes[0, col]
        ax_img.imshow(rgb)
        ax_img.set_title(label, fontsize=10, pad=4)
        ax_img.set_xticks([]); ax_img.set_yticks([])
        for s in ax_img.spines.values():
            s.set_edgecolor("0.35"); s.set_linewidth(0.8)

        # per-pixel change map (mean absolute difference across channels)
        diff = np.abs(corrupted.astype(np.float32) - base.astype(np.float32)).mean(axis=2)
        ax_map = axes[1, col]
        im = ax_map.imshow(diff, cmap="magma", vmin=0.0, vmax=diff_max)
        ax_map.set_xticks([]); ax_map.set_yticks([])
        for s in ax_map.spines.values():
            s.set_edgecolor("0.35"); s.set_linewidth(0.8)
        tag = "no change" if name == "clean" else f"mean |Δ| = {diff.mean():.1f}"
        ax_map.set_xlabel(tag, fontsize=8.5)

    axes[0, 0].set_ylabel("Appearance", fontsize=10)
    axes[1, 0].set_ylabel("Change map |C(I)−I|", fontsize=10)

    # shared colourbar for the change-map row
    cbar = fig.colorbar(
        cm.ScalarMappable(norm=plt.Normalize(0, diff_max), cmap="magma"),
        ax=axes[1, :], orientation="horizontal", fraction=0.045, pad=0.14, aspect=55,
    )
    cbar.set_label("per-pixel intensity change (0–255)", fontsize=8.5)
    cbar.ax.tick_params(labelsize=7)

    fig.suptitle(
        "Same planar scene and homography, different feature evidence "
        "(HPatches i_fenis, severity 5)",
        fontsize=11, y=0.98,
    )
    fig.savefig(f"{OUT}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(f"{OUT}.png", bbox_inches="tight", dpi=200)
    print("wrote", f"{OUT}.pdf")


if __name__ == "__main__":
    main()
