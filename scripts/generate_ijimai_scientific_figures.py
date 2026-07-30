"""Generate the two publication figures requested for the IJIMAI manuscript.

The first figure is deliberately method-agnostic and frames the deployment
problem.  The second figure follows the actual CIR-Feat implementation.
Both figures are saved as editable SVG and approximately 4K-wide PNG files.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cirfeat.corruptions import apply_corruption  # noqa: E402


OUT = ROOT / "paper" / "ijimai_submission" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#173B57"
BLUE = "#2E73B8"
BLUE_LIGHT = "#EAF3FB"
TEAL = "#119A94"
TEAL_LIGHT = "#E6F7F5"
GREEN = "#3E9C68"
GREEN_LIGHT = "#EAF6EF"
ORANGE = "#E48632"
ORANGE_LIGHT = "#FFF1E5"
PURPLE = "#7450A8"
PURPLE_LIGHT = "#F1ECF8"
GRAY = "#5E6B75"
GRAY_LIGHT = "#F2F5F7"
LINE = "#9AA8B2"
RED = "#C94A4A"
RED_LIGHT = "#FBEAEA"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.linewidth": 0.0,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "svg.fonttype": "none",
        }
    )


def rounded_box(
    ax,
    xy,
    width,
    height,
    *,
    face,
    edge,
    title,
    subtitle="",
    title_color=NAVY,
    linewidth=1.25,
    radius=0.018,
    shadow=True,
    dashed=False,
    title_size=10,
    subtitle_size=8.2,
    zorder=3,
):
    box = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle=f"round,pad=0.012,rounding_size={radius}",
        facecolor=face,
        edgecolor=edge,
        linewidth=linewidth,
        linestyle=(0, (4, 3)) if dashed else "-",
        zorder=zorder,
    )
    if shadow:
        box.set_path_effects(
            [
                pe.SimplePatchShadow(offset=(1.5, -1.5), alpha=0.14, rho=0.98),
                pe.Normal(),
            ]
        )
    ax.add_patch(box)
    cx = xy[0] + width / 2
    ax.text(
        cx,
        xy[1] + height * (0.61 if subtitle else 0.50),
        title,
        ha="center",
        va="center",
        color=title_color,
        fontsize=title_size,
        fontweight="bold",
        zorder=zorder + 1,
    )
    if subtitle:
        ax.text(
            cx,
            xy[1] + height * 0.28,
            subtitle,
            ha="center",
            va="center",
            color=GRAY,
            fontsize=subtitle_size,
            linespacing=1.15,
            zorder=zorder + 1,
        )
    return box


def arrow(
    ax,
    start,
    end,
    *,
    color=NAVY,
    width=1.35,
    dashed=False,
    curve=0.0,
    zorder=4,
):
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=10,
        linewidth=width,
        color=color,
        linestyle=(0, (4, 3)) if dashed else "-",
        connectionstyle=f"arc3,rad={curve}",
        shrinkA=0,
        shrinkB=0,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def section_label(ax, x, y, text, color):
    ax.plot([x, x + 0.018], [y, y], color=color, lw=4, solid_capstyle="round")
    ax.text(
        x + 0.026,
        y,
        text.upper(),
        ha="left",
        va="center",
        fontsize=6.7,
        color=color,
        fontweight="bold",
        clip_on=False,
    )


def crop_to_ratio(image: np.ndarray, ratio: float = 1.42) -> np.ndarray:
    h, w = image.shape[:2]
    current = w / h
    if current > ratio:
        new_w = int(h * ratio)
        left = (w - new_w) // 2
        return image[:, left : left + new_w]
    new_h = int(w / ratio)
    top = (h - new_h) // 2
    return image[top : top + new_h]


def add_thumbnail(ax, extent, image, label, color):
    x0, x1, y0, y1 = extent
    ax.imshow(cv2.cvtColor(crop_to_ratio(image), cv2.COLOR_BGR2RGB), extent=extent, zorder=3)
    ax.add_patch(
        FancyBboxPatch(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            boxstyle="round,pad=0.002,rounding_size=0.012",
            fill=False,
            edgecolor=color,
            linewidth=1.35,
            zorder=4,
        )
    )
    ax.text(
        (x0 + x1) / 2,
        y0 - 0.025,
        label,
        ha="center",
        va="top",
        fontsize=6.7,
        color=NAVY,
        fontweight="bold",
    )


def problem_figure() -> None:
    image_path = (
        ROOT
        / "data"
        / "hpatches"
        / "hpatches-sequences-release"
        / "i_fenis"
        / "4.ppm"
    )
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(image_path)

    variants = [
        ("Reference", image, BLUE),
        ("Sensor noise", apply_corruption(image, "gaussian_noise", 5, seed=770640)[0], TEAL),
        ("Motion blur", apply_corruption(image, "motion_blur", 5, seed=840790)[0], PURPLE),
        ("Low light", apply_corruption(image, "low_light", 5, seed=99110)[0], GREEN),
        ("JPEG", apply_corruption(image, "jpeg", 5, seed=1691486)[0], ORANGE),
    ]

    fig, ax = plt.subplots(figsize=(13.35, 5.35), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.965,
        "Why clean-image local features can fail after deployment",
        ha="center",
        va="center",
        fontsize=12.8,
        color=NAVY,
        fontweight="bold",
    )
    ax.text(
        0.5,
        0.925,
        "Scene geometry is preserved, but the image formation process changes the evidence used by the front end.",
        ha="center",
        va="center",
        fontsize=8.2,
        color=GRAY,
    )

    section_label(ax, 0.035, 0.865, "Appearance shift with unchanged geometry", BLUE)
    thumb_w, gap, left = 0.158, 0.023, 0.055
    for idx, (label, variant, color) in enumerate(variants):
        x0 = left + idx * (thumb_w + gap)
        add_thumbnail(ax, (x0, x0 + thumb_w, 0.59, 0.82), variant, label, color)

    ax.text(
        0.5,
        0.535,
        "same planar scene  •  same homography  •  different local gradients, contrast, and spatial frequencies",
        ha="center",
        va="center",
        fontsize=7.5,
        color=GRAY,
    )

    section_label(ax, 0.035, 0.475, "Propagation through a conventional matching pipeline", TEAL)
    boxes = [
        (0.040, "Keypoint\ndetection", "repeatability ↓", BLUE_LIGHT, BLUE),
        (0.230, "Local\ndescription", "descriptor drift", TEAL_LIGHT, TEAL),
        (0.420, "Nearest-neighbour\nmatching", "outliers ↑", PURPLE_LIGHT, PURPLE),
        (0.610, "Robust model\nestimation", "support ↓", ORANGE_LIGHT, ORANGE),
        (0.800, "Geometry\noutput", "error / failure", RED_LIGHT, RED),
    ]
    for x, title, subtitle, face, edge in boxes:
        rounded_box(
            ax,
            (x, 0.265),
            0.16,
            0.145,
            face=face,
            edge=edge,
            title=title,
            subtitle=subtitle,
            title_size=6.5,
            subtitle_size=6.2,
        )
    for start, end in ((0.20, 0.23), (0.39, 0.42), (0.58, 0.61), (0.77, 0.80)):
        arrow(ax, (start, 0.337), (end, 0.337), color=LINE, width=1.3)

    ax.add_patch(
        FancyBboxPatch(
            (0.055, 0.075),
            0.89,
            0.105,
            boxstyle="round,pad=0.012,rounding_size=0.018",
            facecolor="#FAFBFC",
            edgecolor=LINE,
            linewidth=1.1,
            zorder=2,
        )
    )
    ax.text(0.50, 0.158, "General design target", color=NAVY, fontsize=6.8, fontweight="bold", va="center", ha="center")
    targets = [
        (0.220, 0.17, "degradation robustness", TEAL_LIGHT, TEAL),
        (0.415, 0.17, "clean-image fidelity", BLUE_LIGHT, BLUE),
        (0.610, 0.17, "edge efficiency", ORANGE_LIGHT, ORANGE),
    ]
    for x, width, text_value, face, edge in targets:
        rounded_box(
            ax,
            (x, 0.092),
            width,
            0.040,
            face=face,
            edge=edge,
            title=text_value,
            title_size=5.7,
            shadow=False,
            radius=0.012,
        )
    ax.text(0.402, 0.112, "+", color=GRAY, fontsize=8, fontweight="bold", ha="center", va="center")
    ax.text(0.597, 0.112, "+", color=GRAY, fontsize=8, fontweight="bold", ha="center", va="center")

    for suffix in ("png", "svg"):
        fig.savefig(
            OUT / f"fig01_problem_landscape.{suffix}",
            dpi=360 if suffix == "png" else None,
            bbox_inches="tight",
            pad_inches=0.04,
        )
    plt.close(fig)


def group_frame(ax, xy, width, height, title, edge, fill="#FFFFFF", dashed=False):
    frame = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.010,rounding_size=0.018",
        facecolor=fill,
        edgecolor=edge,
        linewidth=1.25,
        linestyle=(0, (5, 3)) if dashed else "-",
        zorder=1,
    )
    ax.add_patch(frame)
    ax.text(
        xy[0] + 0.014,
        xy[1] + height - 0.026,
        title,
        fontsize=8.6,
        color=edge,
        fontweight="bold",
        va="top",
        ha="left",
        zorder=5,
    )
    return frame


def method_figure() -> None:
    fig, ax = plt.subplots(figsize=(13.8, 6.25), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.965,
        "CIR-Feat: calibrated frequency-residual adaptation of a frozen local feature",
        ha="center",
        va="center",
        fontsize=13.0,
        color=NAVY,
        fontweight="bold",
    )
    ax.text(
        0.5,
        0.927,
        "Only the orange/green modules are trainable; XFeat extraction and output heads remain frozen.",
        ha="center",
        va="center",
        fontsize=8.2,
        color=GRAY,
    )

    group_frame(ax, (0.025, 0.45), 0.225, 0.39, "INPUT AND FROZEN BACKBONE", BLUE, BLUE_LIGHT)
    group_frame(
        ax,
        (0.27, 0.35),
        0.475,
        0.49,
        "CIR-FEAT INNOVATION  •  9,953 TRAINABLE PARAMETERS",
        ORANGE,
        "#FFF9F3",
    )
    group_frame(ax, (0.765, 0.45), 0.21, 0.39, "FROZEN OUTPUT", BLUE, BLUE_LIGHT)
    group_frame(
        ax,
        (0.145, 0.075),
        0.71,
        0.19,
        "TRAINING-ONLY CLEAN-TEACHER OBJECTIVES",
        PURPLE,
        PURPLE_LIGHT,
        dashed=True,
    )

    rounded_box(
        ax,
        (0.045, 0.56),
        0.075,
        0.13,
        face="white",
        edge=BLUE,
        title="Image",
        subtitle=r"$I$ or $C(I)$",
        title_size=10,
    )
    rounded_box(
        ax,
        (0.145, 0.56),
        0.082,
        0.13,
        face="white",
        edge=BLUE,
        title="XFeat",
        subtitle="frozen encoder",
        title_size=10,
    )
    arrow(ax, (0.12, 0.625), (0.145, 0.625), color=BLUE)

    # Split into the frozen feature stream and fixed wavelet stream.
    arrow(ax, (0.227, 0.625), (0.305, 0.70), color=BLUE, curve=-0.11)
    ax.text(0.255, 0.695, r"$F\in\mathbb{R}^{64\times H/8\times W/8}$", color=BLUE, fontsize=8.2)
    arrow(ax, (0.083, 0.56), (0.083, 0.49), color=TEAL)
    arrow(ax, (0.083, 0.49), (0.315, 0.49), color=TEAL)

    rounded_box(
        ax,
        (0.305, 0.64),
        0.105,
        0.13,
        face=TEAL_LIGHT,
        edge=TEAL,
        title="Feature stream",
        subtitle="frozen base tensor  F",
        title_size=9.4,
    )
    rounded_box(
        ax,
        (0.315, 0.42),
        0.11,
        0.13,
        face="white",
        edge=TEAL,
        title="Haar DWT",
        subtitle="[LL, LH, HL, HH]",
        title_size=9.4,
        shadow=False,
    )
    rounded_box(
        ax,
        (0.455, 0.42),
        0.115,
        0.13,
        face=ORANGE_LIGHT,
        edge=ORANGE,
        title="Frequency encoder",
        subtitle=r"$R_\theta(W(I))$",
        title_size=9.2,
    )
    arrow(ax, (0.425, 0.485), (0.455, 0.485), color=TEAL)

    rounded_box(
        ax,
        (0.455, 0.64),
        0.115,
        0.13,
        face=ORANGE_LIGHT,
        edge=ORANGE,
        title="Feature interaction",
        subtitle=r"$[F,R_\theta]\rightarrow G_\theta$",
        title_size=9.1,
    )
    arrow(ax, (0.410, 0.705), (0.455, 0.705), color=TEAL)
    arrow(ax, (0.512, 0.55), (0.512, 0.64), color=ORANGE)

    rounded_box(
        ax,
        (0.605, 0.56),
        0.105,
        0.14,
        face=GREEN_LIGHT,
        edge=GREEN,
        title="Calibrated fusion",
        subtitle=r"$F+\alpha\,G_\theta\odot R_\theta$",
        title_size=9.2,
    )
    arrow(ax, (0.570, 0.705), (0.605, 0.66), color=ORANGE, curve=0.10)
    arrow(ax, (0.570, 0.485), (0.605, 0.59), color=ORANGE, curve=-0.12)
    arrow(ax, (0.410, 0.665), (0.605, 0.665), color=BLUE, dashed=True, curve=0.23)

    rounded_box(
        ax,
        (0.605, 0.38),
        0.105,
        0.11,
        face="white",
        edge=GREEN,
        title=r"$\alpha$",
        subtitle=r"$\rho\,\tanh(s)$ or $a(I)\,\tanh(s)$",
        title_size=11,
        subtitle_size=7.5,
        dashed=True,
        shadow=False,
    )
    arrow(ax, (0.657, 0.49), (0.657, 0.56), color=GREEN, dashed=True)

    rounded_box(
        ax,
        (0.785, 0.62),
        0.17,
        0.13,
        face="white",
        edge=BLUE,
        title="Descriptor + reliability heads",
        subtitle="adapted feature tensor",
        title_size=8.2,
    )
    rounded_box(
        ax,
        (0.785, 0.48),
        0.17,
        0.09,
        face="white",
        edge=BLUE,
        title="Raw keypoint proposals",
        subtitle="unchanged bypass",
        title_size=8.9,
        shadow=False,
    )
    arrow(ax, (0.710, 0.63), (0.785, 0.685), color=BLUE)
    arrow(ax, (0.227, 0.585), (0.785, 0.525), color=BLUE, dashed=True, curve=0.12)

    ax.text(
        0.87,
        0.405,
        "Sparse local features",
        ha="center",
        fontsize=9.2,
        color=NAVY,
        fontweight="bold",
    )
    ax.text(
        0.87,
        0.373,
        "keypoints  •  descriptors  •  scores",
        ha="center",
        fontsize=7.5,
        color=GRAY,
    )
    arrow(ax, (0.87, 0.48), (0.87, 0.425), color=BLUE)

    train_boxes = [
        (0.165, "Corrupted student", r"$\widetilde F(C(I))$"),
        (0.310, "Clean teacher", r"$F(I)$  (stop gradient)"),
        (0.455, "Feature fidelity", r"$\mathcal{L}_{cos}$"),
        (0.575, "Reliability + clean", r"$0.25\mathcal{L}_1+0.5\mathcal{L}_{clean}$"),
        (0.730, "Adaptive head", "scale penalty + margin"),
    ]
    widths = [0.12, 0.12, 0.095, 0.13, 0.105]
    for (x, title, subtitle), width in zip(train_boxes, widths):
        rounded_box(
            ax,
            (x, 0.115),
            width,
            0.095,
            face="white",
            edge=PURPLE if x < 0.635 else GREEN,
            title=title,
            subtitle=subtitle,
            title_size=7.9,
            subtitle_size=7.0,
            shadow=False,
        )
    for start, end in [
        ((0.285, 0.162), (0.310, 0.162)),
        ((0.430, 0.162), (0.455, 0.162)),
        ((0.550, 0.162), (0.575, 0.162)),
        ((0.705, 0.162), (0.730, 0.162)),
    ]:
        arrow(ax, start, end, color=PURPLE, width=1.15)

    ax.text(
        0.5,
        0.025,
        "Solid arrows: inference path   •   dashed blue: frozen bypass   •   dashed green: optional image-wise calibration",
        ha="center",
        va="center",
        fontsize=8.0,
        color=GRAY,
    )

    for suffix in ("png", "svg"):
        fig.savefig(
            OUT / f"fig02_cirfeat_architecture.{suffix}",
            dpi=360 if suffix == "png" else None,
            bbox_inches="tight",
            pad_inches=0.04,
        )
    plt.close(fig)


def module_panel(ax, x, y, w, h, number, title, color, face):
    """Draw a dense, numbered scientific module like a journal architecture figure."""
    body = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.006,rounding_size=0.012",
        facecolor=face,
        edgecolor=color,
        linewidth=1.25,
        zorder=1,
    )
    ax.add_patch(body)
    header_h = 0.085
    header = FancyBboxPatch(
        (x, y + h - header_h),
        w,
        header_h,
        boxstyle="round,pad=0.006,rounding_size=0.012",
        facecolor=face,
        edgecolor=color,
        linewidth=1.25,
        zorder=2,
    )
    ax.add_patch(header)
    ax.plot(
        [x, x + w],
        [y + h - header_h, y + h - header_h],
        color=color,
        linewidth=1.0,
        zorder=3,
    )
    ax.text(
        x + w / 2,
        y + h - header_h / 2,
        f"{number}. {title}",
        ha="center",
        va="center",
        fontsize=8.2,
        color=NAVY,
        fontweight="bold",
        linespacing=1.08,
        zorder=4,
    )
    return body


def content_box(
    ax,
    x,
    y,
    w,
    h,
    title,
    *,
    face="white",
    edge=LINE,
    subtitle=None,
    title_size=7.3,
    subtitle_size=6.2,
    dashed=False,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.005,rounding_size=0.008",
        facecolor=face,
        edgecolor=edge,
        linewidth=0.9,
        linestyle=(0, (3, 2)) if dashed else "-",
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h - 0.017,
        title,
        ha="center",
        va="top",
        fontsize=title_size,
        color=NAVY,
        fontweight="bold",
        zorder=5,
    )
    if subtitle:
        ax.text(
            x + w / 2,
            y + 0.014,
            subtitle,
            ha="center",
            va="bottom",
            fontsize=subtitle_size,
            color=GRAY,
            linespacing=1.10,
            zorder=5,
        )
    return patch


def image_inside(ax, image, x, y, w, h, *, border=LINE, label=None, label_color=NAVY):
    cropped = crop_to_ratio(image, ratio=w / h)
    ax.imshow(
        cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB),
        extent=(x, x + w, y, y + h),
        zorder=4,
        aspect="auto",
    )
    ax.add_patch(
        Rectangle((x, y), w, h, fill=False, edgecolor=border, linewidth=0.75, zorder=5)
    )
    if label:
        ax.text(
            x + 0.006,
            y + h - 0.008,
            label,
            ha="left",
            va="top",
            fontsize=5.9,
            color=label_color,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.86),
            zorder=6,
        )


def haar_bands(image: np.ndarray) -> list[np.ndarray]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if gray.shape[0] % 2:
        gray = gray[:-1]
    if gray.shape[1] % 2:
        gray = gray[:, :-1]
    a, b = gray[0::2, 0::2], gray[0::2, 1::2]
    c, d = gray[1::2, 0::2], gray[1::2, 1::2]
    bands = [
        (a + b + c + d) / 2.0,
        (a - b + c - d) / 2.0,
        (a + b - c - d) / 2.0,
        (a - b - c + d) / 2.0,
    ]
    output = []
    for idx, band in enumerate(bands):
        if idx == 0:
            vis = cv2.normalize(band, None, 0, 255, cv2.NORM_MINMAX)
        else:
            lim = max(float(np.percentile(np.abs(band), 99)), 1.0)
            vis = np.clip((band / (2 * lim) + 0.5) * 255.0, 0, 255)
        output.append(cv2.cvtColor(vis.astype(np.uint8), cv2.COLOR_GRAY2BGR))
    return output


def generic_feature_artifacts(reference: np.ndarray, target: np.ndarray, h_gt: np.ndarray):
    sift = cv2.SIFT_create(nfeatures=900)
    kp1, des1 = sift.detectAndCompute(cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY), None)
    kp2, des2 = sift.detectAndCompute(cv2.cvtColor(target, cv2.COLOR_BGR2GRAY), None)
    key_ref = cv2.drawKeypoints(
        reference,
        kp1,
        None,
        color=(24, 174, 84),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )
    key_tgt = cv2.drawKeypoints(
        target,
        kp2,
        None,
        color=(30, 114, 210),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    raw = matcher.knnMatch(des1, des2, k=2)
    good = [m for m, n in raw if m.distance < 0.78 * n.distance]
    good = sorted(good, key=lambda m: m.distance)[:55]
    match_vis = cv2.drawMatches(
        reference,
        kp1,
        target,
        kp2,
        good,
        None,
        matchColor=(35, 150, 65),
        singlePointColor=(230, 130, 30),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    if len(good) >= 4:
        src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        h_est, _ = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 3.0)
    else:
        h_est = None
    overlay = target.copy()
    corners = np.float32(
        [[0, 0], [reference.shape[1] - 1, 0], [reference.shape[1] - 1, reference.shape[0] - 1], [0, reference.shape[0] - 1]]
    ).reshape(-1, 1, 2)
    gt_quad = cv2.perspectiveTransform(corners, h_gt).astype(np.int32)
    cv2.polylines(overlay, [gt_quad], True, (38, 190, 80), 7, cv2.LINE_AA)
    if h_est is not None:
        est_quad = cv2.perspectiveTransform(corners, h_est).astype(np.int32)
        cv2.polylines(overlay, [est_quad], True, (40, 85, 230), 7, cv2.LINE_AA)
    return key_ref, key_tgt, match_vis, overlay, len(kp1), len(kp2), len(good)


def problem_figure_v2() -> None:
    seq = ROOT / "data" / "hpatches" / "hpatches-sequences-release" / "i_fenis"
    reference = cv2.imread(str(seq / "1.ppm"), cv2.IMREAD_COLOR)
    clean_target = cv2.imread(str(seq / "4.ppm"), cv2.IMREAD_COLOR)
    h_gt = np.loadtxt(seq / "H_1_4").astype(np.float64)
    noisy = apply_corruption(clean_target, "gaussian_noise", 5, seed=770640)[0]
    blurred = apply_corruption(clean_target, "motion_blur", 5, seed=840790)[0]
    dark = apply_corruption(clean_target, "low_light", 5, seed=99110)[0]
    compressed = apply_corruption(clean_target, "jpeg", 5, seed=1691486)[0]
    key_ref, key_noisy, match_vis, overlay, n_ref, n_noisy, n_match = generic_feature_artifacts(
        reference, noisy, h_gt
    )

    fig, ax = plt.subplots(figsize=(15.4, 7.4), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    margin, gap = 0.018, 0.010
    panel_y, panel_h = 0.305, 0.675
    widths = [0.145, 0.180, 0.155, 0.175, 0.155, 0.135]
    colors = [BLUE, GREEN, ORANGE, PURPLE, RED, BLUE]
    faces = [BLUE_LIGHT, GREEN_LIGHT, ORANGE_LIGHT, PURPLE_LIGHT, RED_LIGHT, BLUE_LIGHT]
    titles = [
        "SCENE\nACQUISITION",
        "APPEARANCE\nDEGRADATION",
        "LOCAL FEATURE\nEXTRACTION",
        "DESCRIPTOR\nMATCHING",
        "GEOMETRIC\nESTIMATION",
        "DOWNSTREAM\nCONSEQUENCE",
    ]
    xs = [margin]
    for width in widths[:-1]:
        xs.append(xs[-1] + width + gap)
    for i, (x, w, title, color, face) in enumerate(zip(xs, widths, titles, colors, faces), 1):
        module_panel(ax, x, panel_y, w, panel_h, i, title, color, face)

    # Module 1: real planar image pair and geometry statement.
    image_inside(ax, reference, xs[0] + 0.012, 0.635, widths[0] - 0.024, 0.215, border=BLUE, label="Reference image")
    image_inside(ax, clean_target, xs[0] + 0.012, 0.405, widths[0] - 0.024, 0.215, border=BLUE, label="Target image")
    content_box(
        ax,
        xs[0] + 0.012,
        0.325,
        widths[0] - 0.024,
        0.060,
        "Same planar scene",
        subtitle=r"known homography  $\mathbf{H}_{1\rightarrow j}$",
        title_size=6.8,
        subtitle_size=5.6,
        edge=BLUE,
    )

    # Module 2: four degradation classes.
    thumb_x = xs[1] + 0.012
    thumb_w = (widths[1] - 0.034) / 2
    thumb_h = 0.160
    image_inside(ax, noisy, thumb_x, 0.688, thumb_w, thumb_h, border=TEAL, label="Noise")
    image_inside(ax, blurred, thumb_x + thumb_w + 0.010, 0.688, thumb_w, thumb_h, border=PURPLE, label="Blur")
    image_inside(ax, dark, thumb_x, 0.505, thumb_w, thumb_h, border=GREEN, label="Low light")
    image_inside(ax, compressed, thumb_x + thumb_w + 0.010, 0.505, thumb_w, thumb_h, border=ORANGE, label="JPEG")
    content_box(
        ax,
        xs[1] + 0.012,
        0.335,
        widths[1] - 0.024,
        0.140,
        "Geometry is unchanged",
        subtitle="Local gradients, contrast,\nand frequency evidence shift",
        edge=GREEN,
        face="white",
        title_size=6.8,
    )

    # Module 3: generic detector instability.
    image_inside(ax, key_ref, xs[2] + 0.012, 0.620, widths[2] - 0.024, 0.205, border=GREEN, label=f"Clean: {n_ref} SIFT points")
    image_inside(ax, key_noisy, xs[2] + 0.012, 0.395, widths[2] - 0.024, 0.205, border=BLUE, label=f"Corrupted: {n_noisy} points")
    content_box(
        ax,
        xs[2] + 0.012,
        0.320,
        widths[2] - 0.024,
        0.070,
        "Location / scale drift",
        subtitle="repeatability decreases",
        edge=ORANGE,
        title_size=6.2,
        subtitle_size=5.0,
    )

    # Module 4: actual generic matching.
    image_inside(ax, match_vis, xs[3] + 0.012, 0.505, widths[3] - 0.024, 0.315, border=PURPLE, label=f"{n_match} ratio-test matches")
    content_box(
        ax,
        xs[3] + 0.012,
        0.335,
        widths[3] - 0.024,
        0.145,
        "Descriptor drift",
        subtitle="fewer correct neighbours\nmore ambiguous correspondences\noutlier ratio increases",
        edge=PURPLE,
        face="white",
        title_size=6.9,
    )

    # Module 5: homography overlay from the generic pipeline.
    image_inside(ax, overlay, xs[4] + 0.012, 0.535, widths[4] - 0.024, 0.285, border=RED, label="GT (green) / estimate (blue)")
    content_box(
        ax,
        xs[4] + 0.012,
        0.335,
        widths[4] - 0.024,
        0.170,
        "Robust fitting",
        subtitle=r"$\widehat{\mathbf{H}}=\mathrm{RANSAC}(\mathcal{M})$"
        "\nweak support → corner error\nor complete estimation failure",
        edge=RED,
        face="white",
        title_size=6.9,
    )

    # Module 6: concise downstream impact.
    consequences = [
        ("Visual localization", "pose drift", RED_LIGHT, RED),
        ("Image registration", "misalignment", ORANGE_LIGHT, ORANGE),
        ("SfM / SLAM", "track loss", PURPLE_LIGHT, PURPLE),
        ("Augmented reality", "unstable overlay", BLUE_LIGHT, BLUE),
    ]
    cy = 0.745
    for title, subtitle, face, edge in consequences:
        content_box(
            ax,
            xs[5] + 0.012,
            cy,
            widths[5] - 0.024,
            0.075,
            title,
            subtitle=subtitle,
            edge=edge,
            face=face,
            title_size=6.4,
            subtitle_size=5.3,
        )
        cy -= 0.095
    content_box(
        ax,
        xs[5] + 0.012,
        0.335,
        widths[5] - 0.024,
        0.090,
        "Failure is propagated",
        subtitle="front-end instability\nbecomes geometric error",
        edge=RED,
        title_size=6.3,
    )

    # Aligned main-flow arrows.
    arrow_y = 0.625
    for i in range(5):
        arrow(ax, (xs[i] + widths[i] + 0.001, arrow_y), (xs[i + 1] - 0.002, arrow_y), color=NAVY, width=1.15)

    # Bottom research-problem band.
    band_x, band_y, band_w, band_h = 0.055, 0.035, 0.890, 0.225
    ax.add_patch(
        FancyBboxPatch(
            (band_x, band_y),
            band_w,
            band_h,
            boxstyle="round,pad=0.008,rounding_size=0.014",
            facecolor="#F8FBFC",
            edgecolor=TEAL,
            linewidth=1.3,
            zorder=1,
        )
    )
    ax.text(
        band_x + band_w / 2,
        band_y + band_h - 0.032,
        "GENERAL RESEARCH REQUIREMENT",
        ha="center",
        va="center",
        fontsize=8.8,
        color=TEAL,
        fontweight="bold",
    )
    requirements = [
        ("ROBUSTNESS", "stable features under\nreal degradations", TEAL, TEAL_LIGHT),
        ("CLEAN FIDELITY", "preserve the original\nclean operating point", BLUE, BLUE_LIGHT),
        ("EDGE EFFICIENCY", "small memory, latency,\nand training cost", ORANGE, ORANGE_LIGHT),
        ("RIGOROUS EVIDENCE", "paired evaluation,\nseeds, and uncertainty", PURPLE, PURPLE_LIGHT),
    ]
    rx = band_x + 0.030
    rw = 0.190
    for title, subtitle, edge, face in requirements:
        content_box(
            ax,
            rx,
            band_y + 0.040,
            rw,
            0.115,
            title,
            subtitle=subtitle,
            edge=edge,
            face=face,
            title_size=7.0,
            subtitle_size=5.8,
        )
        rx += 0.215
    ax.text(0.275, 0.112, "+", fontsize=12, color=GRAY, fontweight="bold", ha="center")
    ax.text(0.490, 0.112, "+", fontsize=12, color=GRAY, fontweight="bold", ha="center")
    ax.text(0.705, 0.112, "+", fontsize=12, color=GRAY, fontweight="bold", ha="center")

    for suffix in ("png", "svg"):
        fig.savefig(
            OUT / f"fig01_problem_landscape.{suffix}",
            dpi=360 if suffix == "png" else None,
            bbox_inches="tight",
            pad_inches=0.035,
        )
    plt.close(fig)


def method_figure_v2() -> None:
    seq = ROOT / "data" / "hpatches" / "hpatches-sequences-release" / "i_fenis"
    clean = cv2.imread(str(seq / "4.ppm"), cv2.IMREAD_COLOR)
    corrupted = apply_corruption(clean, "gaussian_noise", 5, seed=770640)[0]
    bands = haar_bands(corrupted)
    qualitative = cv2.imread(
        str(ROOT / "paper" / "figures" / "qualitative" / "fig23_noise_matching.png"),
        cv2.IMREAD_COLOR,
    )
    # Crop the recorded CIR-Feat Gaussian-noise panel, excluding its external title.
    qh, qw = qualitative.shape[:2]
    result_crop = qualitative[int(0.23 * qh) : int(0.42 * qh), int(0.56 * qw) : int(0.98 * qw)]

    fig, ax = plt.subplots(figsize=(15.8, 7.7), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    margin, gap = 0.014, 0.009
    panel_y, panel_h = 0.315, 0.670
    widths = [0.135, 0.145, 0.150, 0.165, 0.175, 0.160]
    xs = [margin]
    for width in widths[:-1]:
        xs.append(xs[-1] + width + gap)
    titles = [
        "INPUT PAIR",
        "FROZEN XFEAT\nENCODER",
        "HAAR FREQUENCY\nDECOMPOSITION",
        "FREQUENCY RESIDUAL\nENCODER",
        "FEATURE INTERACTION\n& CALIBRATION",
        "FROZEN HEADS\n& PREDICTION",
    ]
    colors = [BLUE, BLUE, TEAL, ORANGE, PURPLE, BLUE]
    faces = [BLUE_LIGHT, BLUE_LIGHT, TEAL_LIGHT, ORANGE_LIGHT, PURPLE_LIGHT, BLUE_LIGHT]
    for i, (x, w, title, color, face) in enumerate(zip(xs, widths, titles, colors, faces), 1):
        module_panel(ax, x, panel_y, w, panel_h, i, title, color, face)

    # Highlight the novel modules as one contiguous scientific subsystem.
    novelty_x = xs[2] - 0.005
    novelty_w = (xs[4] + widths[4]) - novelty_x + 0.005
    ax.add_patch(
        FancyBboxPatch(
            (novelty_x, panel_y - 0.010),
            novelty_w,
            panel_h + 0.020,
            boxstyle="round,pad=0.004,rounding_size=0.014",
            fill=False,
            edgecolor=ORANGE,
            linewidth=2.2,
            zorder=2,
        )
    )

    # 1. Input pair.
    image_inside(ax, clean, xs[0] + 0.012, 0.670, widths[0] - 0.024, 0.180, border=BLUE, label="Clean image  I")
    image_inside(ax, corrupted, xs[0] + 0.012, 0.465, widths[0] - 0.024, 0.180, border=TEAL, label="Corrupted view  C(I)")
    content_box(
        ax,
        xs[0] + 0.012,
        0.345,
        widths[0] - 0.024,
        0.095,
        "Geometry preserved",
        subtitle="same pixels-to-scene mapping\nno correspondence labels",
        edge=BLUE,
        title_size=6.5,
        subtitle_size=5.3,
    )

    # 2. Frozen XFeat encoder with internal stages.
    content_box(
        ax,
        xs[1] + 0.012,
        0.720,
        widths[1] - 0.024,
        0.130,
        "XFeat feature path",
        subtitle=r"$E_f(\cdot)$  •  weights frozen",
        edge=BLUE,
        title_size=6.8,
    )
    stage_y = 0.660
    stage_colors = ["#6CB4EE", "#49A6D8", "#2E86C1", "#1F618D"]
    for idx, (label, color) in enumerate(zip(["Stem", "Block 1", "Block 2", "Fusion"], stage_colors)):
        x = xs[1] + 0.023 + idx * 0.026
        ax.add_patch(Rectangle((x, stage_y - idx * 0.010), 0.021, 0.110 + idx * 0.020, facecolor=color, edgecolor=BLUE, linewidth=0.6, zorder=4))
        ax.text(x + 0.0105, stage_y - 0.018, label, rotation=90, ha="center", va="top", fontsize=4.8, color=NAVY, zorder=5)
    arrow(ax, (xs[1] + 0.030, 0.630), (xs[1] + widths[1] - 0.025, 0.630), color=BLUE, width=1.0)
    content_box(
        ax,
        xs[1] + 0.012,
        0.485,
        widths[1] - 0.024,
        0.110,
        "Base tensor",
        subtitle=r"$F\in\mathbb{R}^{64\times H/8\times W/8}$",
        edge=BLUE,
        face="white",
        title_size=6.8,
    )
    content_box(
        ax,
        xs[1] + 0.012,
        0.345,
        widths[1] - 0.024,
        0.110,
        "Keypoint bypass",
        subtitle="raw proposals unchanged",
        edge=BLUE,
        face="white",
        title_size=6.6,
        dashed=True,
    )

    # 3. Real Haar-band images.
    labels = ["LL", "LH", "HL", "HH"]
    bx = xs[2] + 0.012
    bw = (widths[2] - 0.034) / 2
    bh = 0.150
    for idx, (band, label) in enumerate(zip(bands, labels)):
        col, row = idx % 2, idx // 2
        image_inside(
            ax,
            band,
            bx + col * (bw + 0.010),
            0.680 - row * 0.180,
            bw,
            bh,
            border=TEAL,
            label=label,
        )
    content_box(
        ax,
        xs[2] + 0.012,
        0.345,
        widths[2] - 0.024,
        0.135,
        "Fixed transform",
        subtitle="low-pass structure\nhorizontal / vertical / diagonal detail\nno learned DWT parameters",
        edge=TEAL,
        title_size=6.7,
        subtitle_size=5.2,
    )

    # 4. Compact residual encoder.
    layer_specs = [
        ("3×3 conv", 0.090, "#FFD6AE"),
        ("GN + SiLU", 0.075, "#F9BF77"),
        ("depthwise 3×3", 0.105, "#F5A94C"),
        ("1×1 projection", 0.090, "#E48632"),
    ]
    ly = 0.785
    for idx, (label, lw, color) in enumerate(layer_specs):
        x = xs[3] + widths[3] / 2 - lw / 2
        ax.add_patch(
            FancyBboxPatch(
                (x, ly),
                lw,
                0.050,
                boxstyle="round,pad=0.004,rounding_size=0.006",
                facecolor=color,
                edgecolor=ORANGE,
                linewidth=0.8,
                zorder=4,
            )
        )
        ax.text(x + lw / 2, ly + 0.025, label, ha="center", va="center", fontsize=5.8, color=NAVY, fontweight="bold", zorder=5)
        if idx < len(layer_specs) - 1:
            arrow(ax, (xs[3] + widths[3] / 2, ly - 0.004), (xs[3] + widths[3] / 2, ly - 0.022), color=ORANGE, width=0.9)
        ly -= 0.082
    # Residual heatmap derived from detail energy for visual context.
    detail = sum(np.abs(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32) - 127.5) for b in bands[1:])
    detail = cv2.normalize(detail, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    detail = cv2.applyColorMap(detail, cv2.COLORMAP_TURBO)
    image_inside(ax, detail, xs[3] + 0.025, 0.380, widths[3] - 0.050, 0.135, border=ORANGE, label="Residual evidence")
    ax.text(
        xs[3] + widths[3] / 2,
        0.345,
        r"$R_\theta=r_\theta([LL,LH,HL,HH])$",
        ha="center",
        va="center",
        fontsize=6.1,
        color=NAVY,
        fontweight="bold",
    )

    # 5. Feature interaction and calibration.
    rng = np.random.default_rng(42)
    f_map = cv2.applyColorMap((rng.normal(128, 42, (64, 64)).clip(0, 255)).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    r_map = cv2.resize(detail, (64, 64), interpolation=cv2.INTER_AREA)
    gate_gray = cv2.GaussianBlur(cv2.cvtColor(r_map, cv2.COLOR_BGR2GRAY), (0, 0), 5)
    gate_map = cv2.applyColorMap(gate_gray, cv2.COLORMAP_PLASMA)
    mx = xs[4] + 0.013
    mw = (widths[4] - 0.046) / 3
    for idx, (im, label, edge) in enumerate([(f_map, "F", BLUE), (r_map, r"$R_\theta$", ORANGE), (gate_map, r"$G_\theta$", PURPLE)]):
        image_inside(ax, im, mx + idx * (mw + 0.010), 0.720, mw, 0.115, border=edge, label=label)
    content_box(
        ax,
        xs[4] + 0.012,
        0.575,
        widths[4] - 0.024,
        0.110,
        "Spatial feature interaction",
        subtitle=r"$G_\theta=\sigma(g_\theta([F,R_\theta]))$",
        edge=PURPLE,
        face="white",
        title_size=6.5,
    )
    content_box(
        ax,
        xs[4] + 0.012,
        0.430,
        widths[4] - 0.024,
        0.115,
        "Calibrated residual fusion",
        subtitle=r"$\widetilde F=F+\alpha\,G_\theta\odot R_\theta$",
        edge=GREEN,
        face=GREEN_LIGHT,
        title_size=6.6,
    )
    content_box(
        ax,
        xs[4] + 0.012,
        0.345,
        widths[4] - 0.024,
        0.060,
        r"$\alpha=\rho\tanh(s)$  or  $a(I)\tanh(s)$",
        subtitle="global post-hoc / image-wise",
        edge=GREEN,
        title_size=5.8,
        subtitle_size=5.0,
        dashed=True,
    )

    # 6. Frozen output heads and recorded qualitative output.
    content_box(
        ax,
        xs[5] + 0.012,
        0.745,
        widths[5] - 0.024,
        0.105,
        "Descriptor head",
        subtitle="local descriptors",
        edge=BLUE,
        title_size=6.7,
    )
    content_box(
        ax,
        xs[5] + 0.012,
        0.620,
        widths[5] - 0.024,
        0.095,
        "Reliability head",
        subtitle="confidence scores",
        edge=BLUE,
        title_size=6.7,
    )
    image_inside(ax, result_crop, xs[5] + 0.012, 0.405, widths[5] - 0.024, 0.185, border=BLUE, label="Recorded CIR-Feat matches")
    content_box(
        ax,
        xs[5] + 0.012,
        0.325,
        widths[5] - 0.024,
        0.065,
        "Sparse local features",
        subtitle="keypoints • descriptors • scores",
        edge=BLUE,
        title_size=6.1,
        subtitle_size=4.9,
    )

    # Main inference arrows.
    for i in range(5):
        arrow(ax, (xs[i] + widths[i] + 0.001, 0.625), (xs[i + 1] - 0.002, 0.625), color=NAVY, width=1.2)
    # Dashed bypass from frozen encoder to output.
    arrow(
        ax,
        (xs[1] + widths[1] * 0.82, 0.390),
        (xs[5] + 0.018, 0.365),
        color=BLUE,
        width=1.05,
        dashed=True,
        curve=0.08,
        zorder=3,
    )

    # Bottom training-only lane, matching the modular density of the references.
    band_x, band_y, band_w, band_h = 0.055, 0.030, 0.890, 0.225
    ax.add_patch(
        FancyBboxPatch(
            (band_x, band_y),
            band_w,
            band_h,
            boxstyle="round,pad=0.008,rounding_size=0.014",
            facecolor=PURPLE_LIGHT,
            edgecolor=PURPLE,
            linewidth=1.25,
            linestyle=(0, (4, 2)),
            zorder=1,
        )
    )
    ax.text(
        band_x + 0.020,
        band_y + band_h - 0.032,
        "TRAINING-ONLY CLEAN-TEACHER DISTILLATION",
        ha="left",
        va="center",
        fontsize=8.0,
        color=PURPLE,
        fontweight="bold",
    )
    train_items = [
        ("Clean teacher", r"$I\rightarrow F(I),q(I)$", BLUE, BLUE_LIGHT),
        ("Corrupted student", r"$C(I)\rightarrow\widetilde F,\widetilde q$", ORANGE, ORANGE_LIGHT),
        ("Feature fidelity", r"$\mathcal{L}_{cos}$", PURPLE, "white"),
        ("Reliability + clean", r"$0.25\mathcal{L}_1+0.5\mathcal{L}_{clean}$", GREEN, GREEN_LIGHT),
        ("Adaptive calibration", "scale penalty + margin\n2,097 parameters", TEAL, TEAL_LIGHT),
    ]
    tx, tw = band_x + 0.020, 0.150
    for idx, (title, subtitle, edge, face) in enumerate(train_items):
        width = 0.180 if idx == 3 else tw
        content_box(
            ax,
            tx,
            band_y + 0.045,
            width,
            0.105,
            title,
            subtitle=subtitle,
            edge=edge,
            face=face,
            title_size=6.5,
            subtitle_size=5.3,
        )
        if idx < len(train_items) - 1:
            arrow(ax, (tx + width + 0.003, band_y + 0.098), (tx + width + 0.024, band_y + 0.098), color=PURPLE, width=0.95)
        tx += width + 0.035
    ax.text(
        0.5,
        0.012,
        "Solid black: inference flow    •    dashed blue: unchanged keypoint bypass    •    purple lane: training only",
        ha="center",
        va="center",
        fontsize=6.2,
        color=GRAY,
    )

    for suffix in ("png", "svg"):
        fig.savefig(
            OUT / f"fig02_cirfeat_architecture.{suffix}",
            dpi=360 if suffix == "png" else None,
            bbox_inches="tight",
            pad_inches=0.035,
        )
    plt.close(fig)


def main() -> None:
    setup_style()
    problem_figure_v2()
    method_figure_v2()
    for path in sorted(OUT.glob("fig0[12]*")):
        print(path)


if __name__ == "__main__":
    main()
