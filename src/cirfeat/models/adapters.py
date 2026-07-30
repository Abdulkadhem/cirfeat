"""Small residual adapters used in the controlled ablation."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class HaarDWT(nn.Module):
    """Single-level, parameter-free Haar DWT with four output bands."""

    def __init__(self) -> None:
        super().__init__()
        scale = 0.5
        filters = (
            torch.tensor(
                [
                    [[1.0, 1.0], [1.0, 1.0]],  # LL
                    [[-1.0, -1.0], [1.0, 1.0]],  # LH
                    [[-1.0, 1.0], [-1.0, 1.0]],  # HL
                    [[1.0, -1.0], [-1.0, 1.0]],  # HH
                ],
                dtype=torch.float32,
            ).unsqueeze(1)
            * scale
        )
        self.register_buffer("filters", filters, persistent=False)

    def forward(self, gray: torch.Tensor) -> torch.Tensor:
        if gray.ndim != 4 or gray.shape[1] != 1:
            raise ValueError(f"Expected Bx1xHxW input, got {tuple(gray.shape)}")
        if gray.shape[-2] % 2 or gray.shape[-1] % 2:
            gray = F.pad(gray, (0, gray.shape[-1] % 2, 0, gray.shape[-2] % 2), mode="reflect")
        return F.conv2d(gray, self.filters, stride=2)


class SpatialResidualAdapter(nn.Module):
    """Parameter-efficient bottleneck adapter operating on XFeat H/8 features."""

    def __init__(self, channels: int = 64, width: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, width, 1, bias=False),
            nn.GroupNorm(4, width),
            nn.SiLU(inplace=True),
            nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False),
            nn.GroupNorm(4, width),
            nn.SiLU(inplace=True),
            nn.Conv2d(width, channels, 1),
        )

    def forward(
        self, gray: torch.Tensor, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del gray
        residual = self.net(features)
        gate = torch.ones_like(residual)
        return residual, gate


class FrequencyResidualAdapter(nn.Module):
    """Haar-band encoder with an optional degradation-aware residual gate."""

    def __init__(self, channels: int = 64, width: int = 32, gated: bool = True) -> None:
        super().__init__()
        self.gated = gated
        self.dwt = HaarDWT()
        self.encoder = nn.Sequential(
            nn.Conv2d(4, width, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, width),
            nn.SiLU(inplace=True),
            nn.Conv2d(width, width, 3, stride=2, padding=1, groups=width, bias=False),
            nn.GroupNorm(4, width),
            nn.SiLU(inplace=True),
            nn.Conv2d(width, channels, 1),
        )
        if gated:
            self.gate = nn.Sequential(
                nn.Conv2d(channels * 2, width, 1, bias=False),
                nn.GroupNorm(4, width),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, channels, 1),
                nn.Sigmoid(),
            )
            nn.init.zeros_(self.gate[-2].weight)
            nn.init.zeros_(self.gate[-2].bias)
        else:
            self.gate = None

    def forward(
        self, gray: torch.Tensor, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bands = self.dwt(gray)
        residual = self.encoder(bands)
        if residual.shape[-2:] != features.shape[-2:]:
            residual = F.interpolate(
                residual, size=features.shape[-2:], mode="bilinear", align_corners=False
            )
        gate = (
            self.gate(torch.cat([features, residual], dim=1))
            if self.gate is not None
            else torch.ones_like(residual)
        )
        return residual, gate


class AdaptiveCalibrationHead(nn.Module):
    """Predict an image-wise residual multiplier in [0, 1]."""

    def __init__(
        self,
        channels: int = 64,
        width: int = 16,
        initial_scale: float = 0.25,
    ) -> None:
        super().__init__()
        if not 0.0 < initial_scale < 1.0:
            raise ValueError("initial_scale must lie strictly between zero and one")
        self.encoder = nn.Sequential(
            nn.Conv2d(channels * 2, width, 1, bias=False),
            nn.GroupNorm(4, width),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.projection = nn.Linear(width, 1)
        nn.init.zeros_(self.projection.weight)
        initial_logit = torch.logit(torch.tensor(float(initial_scale)))
        nn.init.constant_(self.projection.bias, float(initial_logit))

    def forward(
        self, features: torch.Tensor, residual: torch.Tensor
    ) -> torch.Tensor:
        encoded = self.encoder(torch.cat([features, residual], dim=1)).flatten(1)
        return torch.sigmoid(self.projection(encoded)).view(-1, 1, 1, 1)


class MultiScaleFrequencyResidualAdapter(nn.Module):
    """Two-level Haar encoder for joint noise- and blur-aware residual adaptation."""

    def __init__(self, channels: int = 64, width: int = 32) -> None:
        super().__init__()
        self.dwt = HaarDWT()
        self.fine_encoder = nn.Sequential(
            nn.Conv2d(4, width, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, width),
            nn.SiLU(inplace=True),
            nn.Conv2d(width, width, 3, stride=2, padding=1, groups=width, bias=False),
            nn.GroupNorm(4, width),
            nn.SiLU(inplace=True),
        )
        self.coarse_encoder = nn.Sequential(
            nn.Conv2d(4, width, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, width),
            nn.SiLU(inplace=True),
            nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False),
            nn.GroupNorm(4, width),
            nn.SiLU(inplace=True),
        )
        self.fuse = nn.Conv2d(width * 2, channels, 1)
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, width, 1, bias=False),
            nn.GroupNorm(4, width),
            nn.SiLU(inplace=True),
            nn.Conv2d(width, channels, 1),
            nn.Sigmoid(),
        )
        nn.init.zeros_(self.gate[-2].weight)
        nn.init.zeros_(self.gate[-2].bias)

    def forward(
        self, gray: torch.Tensor, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        fine_bands = self.dwt(gray)
        coarse_bands = self.dwt(fine_bands[:, :1])
        fine = self.fine_encoder(fine_bands)
        coarse = self.coarse_encoder(coarse_bands)
        if fine.shape[-2:] != features.shape[-2:]:
            fine = F.interpolate(
                fine, size=features.shape[-2:], mode="bilinear", align_corners=False
            )
        if coarse.shape[-2:] != features.shape[-2:]:
            coarse = F.interpolate(
                coarse, size=features.shape[-2:], mode="bilinear", align_corners=False
            )
        residual = self.fuse(torch.cat([fine, coarse], dim=1))
        gate = self.gate(torch.cat([features, residual], dim=1))
        return residual, gate
