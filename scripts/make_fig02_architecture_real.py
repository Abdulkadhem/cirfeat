"""Build a real, data-driven Figure 2 (architecture data flow) for CIR-Feat.

Runs the actual seed-0 frequency-gated checkpoint on a real corrupted HPatches
image and visualizes every genuine intermediate tensor of the pipeline:
    Input -> Haar W(I) -> residual R_theta -> gate G_theta
    frozen XFeat F  ->  fused F~ = F + rho tanh(s)(G (.) R)  ->  reliability
Every panel is a real transform/activation, matching Figure 1's visual style.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cirfeat.corruptions import apply_corruption  # noqa: E402
from cirfeat.models import load_cirfeat_checkpoint  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "data/hpatches/hpatches-sequences-release/i_fenis/1.ppm"
CKPT = ROOT / "outputs/vast_emergency_seed0/training/frequency_gated_seed0/best.pt"
OUT = ROOT / "paper/ijimai_submission/figures/fig02_architecture_real"
SEED, SEVERITY, WIDTH = 20260729, 5, 512

COL = {  # stage colours, matching the schematic legend
    "frozen": "#3b5bdb", "fixed": "#0c8599", "trainable": "#e8590c",
    "gate": "#9c36b5", "calib": "#2f9e44", "io": "#495057",
}


def haar_bands(gray: np.ndarray):
    g = gray.astype(np.float32)
    g = g[: g.shape[0] // 2 * 2, : g.shape[1] // 2 * 2]
    a, b = g[0::2, 0::2], g[0::2, 1::2]
    c, d = g[1::2, 0::2], g[1::2, 1::2]
    LL = (a + b + c + d) / 2.0
    LH = (a + b - c - d) / 2.0
    HL = (a - b + c - d) / 2.0
    HH = (a - b - c + d) / 2.0
    return LL, LH, HL, HH


def norm01(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    lo, hi = np.percentile(x, 1), np.percentile(x, 99)
    return np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)


def main() -> None:
    bgr = cv2.imread(str(IMG), cv2.IMREAD_COLOR)
    h, w = bgr.shape[:2]
    bgr = cv2.resize(bgr, (WIDTH, round(h * WIDTH / w) // 8 * 8), interpolation=cv2.INTER_AREA)
    corrupted, _ = apply_corruption(bgr, "gaussian_noise", SEVERITY, seed=SEED)
    rgb = cv2.cvtColor(corrupted, cv2.COLOR_BGR2RGB)

    model = load_cirfeat_checkpoint(CKPT, device="cpu")
    x = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    with torch.no_grad():
        aux = model.forward_with_aux(x)

    F = aux["base_features"][0].abs().mean(0).cpu().numpy()
    R = aux["residual"][0].abs().mean(0).cpu().numpy()
    G = aux["gate"][0].mean(0).cpu().numpy()
    Ft = aux["features"][0].abs().mean(0).cpu().numpy()
    rel = aux["reliability"][0, 0].cpu().numpy()
    scale = float(torch.tanh(model.residual_scale))
    gray = cv2.cvtColor(corrupted, cv2.COLOR_BGR2GRAY)
    LL, LH, HL, HH = haar_bands(gray)

    # ---- compose ----
    fig = plt.figure(figsize=(15.5, 5.6))

    def panel(rect, img, title, color, cmap="magma", is_rgb=False):
        ax = fig.add_axes(rect)
        ax.imshow(img if is_rgb else norm01(img), cmap=None if is_rgb else cmap,
                  aspect="auto")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor(color); s.set_linewidth(2.0)
        ax.set_title(title, fontsize=9.5, color=color, pad=3, fontweight="bold")
        return ax

    # top (frozen) lane
    a_in = panel([0.015, 0.34, 0.135, 0.40], rgb, "Corrupted input $C(I)$", COL["io"], is_rgb=True)
    a_F = panel([0.585, 0.55, 0.115, 0.34], F, "Frozen XFeat $F$", COL["frozen"])
    a_ft = panel([0.735, 0.34, 0.115, 0.40], Ft, r"Adapted $\widetilde{F}$", COL["calib"])
    a_rel = panel([0.865, 0.34, 0.120, 0.40], rel, "Reliability $q$", COL["frozen"])

    # adapter lane (bottom)
    # Haar 2x2 as one panel built from a mosaic
    top = np.hstack([norm01(LL), norm01(LH)])
    bot = np.hstack([norm01(HL), norm01(HH)])
    haar_mosaic = np.vstack([top, bot])
    a_haar = panel([0.185, 0.10, 0.135, 0.40], haar_mosaic, "Fixed Haar $W(I)$", COL["fixed"])
    a_haar.text(0.02, 0.97, "LL", transform=a_haar.transAxes, color="w", fontsize=7, va="top")
    a_haar.text(0.52, 0.97, "LH", transform=a_haar.transAxes, color="w", fontsize=7, va="top")
    a_haar.text(0.02, 0.47, "HL", transform=a_haar.transAxes, color="w", fontsize=7, va="top")
    a_haar.text(0.52, 0.47, "HH", transform=a_haar.transAxes, color="w", fontsize=7, va="top")

    a_R = panel([0.355, 0.10, 0.115, 0.40], R, r"Residual $R_\theta$", COL["trainable"])
    a_G = panel([0.485, 0.10, 0.115, 0.40], G, r"Gate $G_\theta$", COL["gate"], cmap="viridis")

    # arrows
    def arrow(a1, a2, p1=(1.0, 0.5), p2=(0.0, 0.5), color="0.25", style="-|>"):
        con = FancyArrowPatch(
            (a1.transAxes.transform(p1)), (a2.transAxes.transform(p2)),
            transform=None, arrowstyle=style, mutation_scale=13,
            lw=1.4, color=color, shrinkA=2, shrinkB=2,
            connectionstyle="arc3,rad=0.0",
        )
        # convert to figure fraction
        inv = fig.transFigure.inverted()
        con.set_positions(inv.transform(a1.transAxes.transform(p1)),
                          inv.transform(a2.transAxes.transform(p2)))
        con.set_transform(fig.transFigure)
        fig.add_artist(con)

    arrow(a_in, a_F, p1=(1.0, 0.7), p2=(0.0, 0.5), color=COL["frozen"])
    arrow(a_in, a_haar, p1=(0.6, 0.0), p2=(0.0, 0.5), color=COL["fixed"])
    arrow(a_haar, a_R)
    arrow(a_R, a_G)
    arrow(a_G, a_ft, p1=(1.0, 0.6), p2=(0.15, 0.0), color=COL["gate"])
    arrow(a_F, a_ft, p1=(0.5, 0.0), p2=(0.5, 1.0), color=COL["frozen"])
    arrow(a_ft, a_rel)

    # fusion equation
    fig.text(0.792, 0.24,
             r"$\widetilde{F}=F+\rho\,\tanh(s)\,(G_\theta\!\odot\!R_\theta)$",
             fontsize=10, ha="center", color=COL["calib"])
    fig.text(0.792, 0.18, rf"$\tanh(s)={scale:+.3f}$, calibrated $\rho=0.25$",
             fontsize=7.5, ha="center", color="0.35")

    fig.suptitle(
        "CIR-Feat data flow on a real corrupted scene (HPatches i_fenis, Gaussian noise, severity 5). "
        "Every panel is a genuine transform or activation from the seed-0 checkpoint.",
        fontsize=10.5, y=0.98,
    )
    fig.savefig(f"{OUT}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(f"{OUT}.png", bbox_inches="tight", dpi=200)
    print("wrote", f"{OUT}.pdf", "| tanh(s)=", round(scale, 4))


if __name__ == "__main__":
    main()
