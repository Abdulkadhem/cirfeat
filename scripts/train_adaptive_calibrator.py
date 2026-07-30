#!/usr/bin/env python
"""Train an image-wise residual calibration head on a frozen CIR-Feat adapter."""

from __future__ import annotations

import argparse
import json
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from cirfeat.corruptions import SINGLE_CORRUPTIONS
from cirfeat.data import CorruptionDistillationDataset
from cirfeat.models import CIRFeatModel
from cirfeat.training import cosine_distillation


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def losses(
    model: CIRFeatModel,
    clean: torch.Tensor,
    corrupted: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    with torch.no_grad():
        teacher_features, _, teacher_reliability = model.backbone(clean)
    corrupted_output = model.forward_with_aux(corrupted)
    clean_output = model.forward_with_aux(clean)
    descriptor = cosine_distillation(
        corrupted_output["features"], teacher_features
    )
    reliability = F.l1_loss(
        corrupted_output["reliability"].float(),
        teacher_reliability.float(),
    )
    clean_preservation = cosine_distillation(
        clean_output["features"], teacher_features
    )
    clean_scale = clean_output["adaptive_scale"].mean()
    separation = F.relu(
        0.05
        - (
            corrupted_output["adaptive_scale"]
            - clean_output["adaptive_scale"]
        )
    ).mean()
    total = (
        descriptor
        + 0.25 * reliability
        + 0.5 * clean_preservation
        + 0.02 * clean_scale
        + 0.05 * separation
    )
    return total, {
        "descriptor": descriptor,
        "reliability": reliability,
        "clean": clean_preservation,
        "clean_scale": clean_scale,
        "corrupt_scale": corrupted_output["adaptive_scale"].mean(),
        "separation": separation,
    }


@torch.no_grad()
def validate(
    model: CIRFeatModel,
    loader: DataLoader,
    *,
    device: torch.device,
    amp: bool,
    max_batches: int = 16,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    count = 0
    for batch_index, batch in enumerate(loader):
        if batch_index >= max_batches:
            break
        clean = batch["clean"].to(device, non_blocking=True)
        corrupted = batch["corrupted"].to(device, non_blocking=True)
        context = (
            torch.autocast("cuda", dtype=torch.float16)
            if amp
            else nullcontext()
        )
        with context:
            total, components = losses(model, clean, corrupted)
        values = {"total": total, **components}
        for name, value in values.items():
            totals[name] = totals.get(name, 0.0) + float(value)
        count += 1
    return {name: value / max(count, 1) for name, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/coco/val2017"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--validation-batches", type=int, default=8)
    args = parser.parse_args()
    seed_everything(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    source = torch.load(args.source, map_location="cpu", weights_only=False)
    model = CIRFeatModel("frequency_gated_adaptive", adapter_width=32)
    model.adapter.load_state_dict(source["adapter_state_dict"])
    calibration = source.get("metadata", {}).get(
        "residual_scale_calibration", {}
    )
    source_effective_scale = calibration.get("source_effective_scale")
    if source_effective_scale is None:
        source_effective_scale = float(torch.tanh(source["residual_scale"].float()))
    source_effective_scale = max(
        min(float(source_effective_scale), 0.999999), -0.999999
    )
    model.residual_scale.data.copy_(
        torch.atanh(torch.tensor(source_effective_scale))
    )
    model.requires_grad_(False)
    if model.calibration_head is None:
        raise AssertionError("adaptive calibration head was not constructed")
    model.calibration_head.requires_grad_(True)
    model = model.to(device)

    common = {
        "root": args.data_root,
        "image_size": (512, 512),
        "corruptions": SINGLE_CORRUPTIONS,
        "severity_range": (1, 5),
        "seed": args.seed,
        "validation_fraction": 0.1,
        "max_images": 2000,
        "balanced_corruptions": True,
        "total_epochs": 20,
    }
    train_dataset = CorruptionDistillationDataset(
        split="train",
        views_per_image=2,
        dynamic_corruptions=True,
        **common,
    )
    validation_dataset = CorruptionDistillationDataset(
        split="validation",
        views_per_image=1,
        **common,
    )
    loader_args = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.workers > 0,
    }
    train_loader = DataLoader(
        train_dataset, shuffle=True, drop_last=True, **loader_args
    )
    validation_loader = DataLoader(
        validation_dataset, shuffle=False, **loader_args
    )
    optimizer = torch.optim.AdamW(
        model.calibration_head.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.max_steps, eta_min=1e-6
    )
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "metrics.jsonl"
    best_validation = float("inf")
    global_step = 0
    progress = tqdm(total=args.max_steps, desc="adaptive_calibration", unit="step")
    while global_step < args.max_steps:
        model.train()
        for batch in train_loader:
            clean = batch["clean"].to(device, non_blocking=True)
            corrupted = batch["corrupted"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            context = (
                torch.autocast("cuda", dtype=torch.float16)
                if amp
                else nullcontext()
            )
            with context:
                total, components = losses(model, clean, corrupted)
            scaler.scale(total).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            global_step += 1
            record = {
                "step": global_step,
                "split": "train",
                "total": float(total.detach()),
                **{
                    name: float(value.detach())
                    for name, value in components.items()
                },
            }
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            progress.update(1)
            if global_step >= args.max_steps:
                break

        validation = validate(
            model,
            validation_loader,
            device=device,
            amp=amp,
            max_batches=args.validation_batches,
        )
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {"step": global_step, "split": "validation", **validation}
                )
                + "\n"
            )
        payload = model.checkpoint_payload(
            metadata={
                "source_checkpoint": str(args.source),
                "source_effective_scale": source_effective_scale,
                "seed": args.seed,
                "max_steps": args.max_steps,
                "trainable_parameters": sum(
                    parameter.numel()
                    for parameter in model.parameters()
                    if parameter.requires_grad
                ),
            }
        )
        torch.save(payload, args.output_dir / "last.pt")
        if validation["total"] < best_validation:
            best_validation = validation["total"]
            torch.save(payload, args.output_dir / "best.pt")
    progress.close()
    manifest = {
        "status": "PASS",
        "source": str(args.source),
        "source_effective_scale": source_effective_scale,
        "steps": global_step,
        "best_validation": best_validation,
        "trainable_parameters": sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
