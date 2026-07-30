#!/usr/bin/env python
"""Create non-destructive residual-scale calibrations of CIR-Feat checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def scale_checkpoint(source: Path, destination: Path, alpha: float) -> None:
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    payload = torch.load(source, map_location="cpu", weights_only=False)
    raw_scale = payload["residual_scale"]
    effective_scale = torch.tanh(raw_scale.float())
    calibrated_scale = (alpha * effective_scale).clamp(-0.999999, 0.999999)
    payload["residual_scale"] = torch.atanh(calibrated_scale).to(raw_scale.dtype)
    metadata = payload.setdefault("metadata", {})
    metadata["residual_scale_calibration"] = {
        "alpha": float(alpha),
        "source_checkpoint": str(source),
        "source_effective_scale": float(effective_scale),
        "calibrated_effective_scale": float(calibrated_scale),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--alpha", type=float, required=True)
    args = parser.parse_args()
    scale_checkpoint(args.source, args.destination, args.alpha)
    print(args.destination)


if __name__ == "__main__":
    main()
