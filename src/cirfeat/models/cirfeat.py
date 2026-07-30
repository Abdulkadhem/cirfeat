"""Frozen-XFeat wrapper with a trainable corruption-invariant residual adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import torch
from torch import nn
from torch.nn import functional as F

from cirfeat.vendor import default_xfeat_weights, enable_xfeat_imports

from .adapters import (
    AdaptiveCalibrationHead,
    FrequencyResidualAdapter,
    MultiScaleFrequencyResidualAdapter,
    SpatialResidualAdapter,
)

enable_xfeat_imports()
from modules.model import XFeatModel


class CIRFeatModel(nn.Module):
    """XFeat-compatible module returning descriptor, keypoint, and reliability maps."""

    VARIANTS: ClassVar[set[str]] = {
        "spatial",
        "frequency",
        "frequency_gated",
        "frequency_gated_adaptive",
        "frequency_gated_multiscale",
    }

    def __init__(
        self,
        variant: str = "frequency_gated",
        adapter_width: int = 32,
        residual_init: float = 0.0,
        weights: str | Path | None = None,
    ) -> None:
        super().__init__()
        if variant not in self.VARIANTS:
            raise ValueError(
                f"Unknown variant {variant!r}; expected one of {sorted(self.VARIANTS)}"
            )
        self.variant = variant
        self.backbone = XFeatModel()
        state = torch.load(
            str(weights or default_xfeat_weights()),
            map_location="cpu",
            weights_only=True,
        )
        self.backbone.load_state_dict(state)
        self.backbone.requires_grad_(False)
        self.backbone.eval()

        if variant == "spatial":
            self.adapter = SpatialResidualAdapter(width=adapter_width)
        elif variant == "frequency_gated_multiscale":
            self.adapter = MultiScaleFrequencyResidualAdapter(width=adapter_width)
        else:
            self.adapter = FrequencyResidualAdapter(
                width=adapter_width,
                gated=variant in {"frequency_gated", "frequency_gated_adaptive"},
            )
        self.calibration_head = (
            AdaptiveCalibrationHead()
            if variant == "frequency_gated_adaptive"
            else None
        )
        # tanh keeps the learned scale bounded. Zero initialization makes the
        # full model exactly equivalent to XFeat before training.
        clipped = max(min(float(residual_init), 0.999), -0.999)
        self.residual_scale = nn.Parameter(torch.tensor(clipped).atanh())

    @property
    def fine_matcher(self) -> nn.Module:
        return self.backbone.fine_matcher

    def train(self, mode: bool = True) -> CIRFeatModel:
        super().train(mode)
        self.backbone.eval()
        return self

    def _frozen_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            gray = x.mean(dim=1, keepdim=True)
            normalized = self.backbone.norm(gray)
            x1 = self.backbone.block1(normalized)
            x2 = self.backbone.block2(x1 + self.backbone.skip1(normalized))
            x3 = self.backbone.block3(x2)
            x4 = self.backbone.block4(x3)
            x5 = self.backbone.block5(x4)
            x4 = F.interpolate(x4, x3.shape[-2:], mode="bilinear", align_corners=False)
            x5 = F.interpolate(x5, x3.shape[-2:], mode="bilinear", align_corners=False)
            features = self.backbone.block_fusion(x3 + x4 + x5)
            keypoints = self.backbone.keypoint_head(self.backbone._unfold2d(normalized, ws=8))
        return normalized, features, keypoints

    def forward_with_aux(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        normalized, base_features, keypoints = self._frozen_features(x)
        residual, gate = self.adapter(normalized, base_features)
        scale = torch.tanh(self.residual_scale)
        adaptive_scale = (
            self.calibration_head(base_features, residual)
            if self.calibration_head is not None
            else torch.ones(
                (base_features.shape[0], 1, 1, 1),
                dtype=base_features.dtype,
                device=base_features.device,
            )
        )
        features = base_features + adaptive_scale * scale * gate * residual
        reliability = self.backbone.heatmap_head(features)
        return {
            "features": features,
            "keypoints": keypoints,
            "reliability": reliability,
            "base_features": base_features,
            "residual": residual,
            "gate": gate,
            "residual_scale": scale,
            "adaptive_scale": adaptive_scale,
        }

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.forward_with_aux(x)
        return out["features"], out["keypoints"], out["reliability"]

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    def checkpoint_payload(self, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = {
            "format_version": 1,
            "variant": self.variant,
            "adapter_state_dict": self.adapter.state_dict(),
            "residual_scale": self.residual_scale.detach().cpu(),
            "metadata": metadata or {},
        }
        if self.calibration_head is not None:
            payload["calibration_head_state_dict"] = (
                self.calibration_head.state_dict()
            )
        return payload


def load_cirfeat_checkpoint(
    checkpoint: str | Path,
    *,
    adapter_width: int | None = None,
    device: str | torch.device = "cpu",
) -> CIRFeatModel:
    payload = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    if adapter_width is None:
        adapter_width = int(
            payload.get("metadata", {})
            .get("config", {})
            .get("model", {})
            .get("adapter_width", 32)
        )
    model = CIRFeatModel(variant=payload["variant"], adapter_width=adapter_width)
    model.adapter.load_state_dict(payload["adapter_state_dict"])
    model.residual_scale.data.copy_(payload["residual_scale"])
    if model.calibration_head is not None:
        model.calibration_head.load_state_dict(
            payload["calibration_head_state_dict"]
        )
    return model.to(device).eval()
