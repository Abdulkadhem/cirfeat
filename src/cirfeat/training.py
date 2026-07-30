"""Adapter-only distillation training with auditable checkpoints."""

from __future__ import annotations

import json
import random
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from time import time

import numpy as np
import torch
import yaml
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import CorruptionDistillationDataset, EpochOffsetRandomSampler
from .models import CIRFeatModel


@dataclass
class TrainingOverrides:
    device: str | None = None
    data_root: Path | None = None
    output_directory: Path | None = None
    batch_size: int | None = None
    workers: int | None = None
    max_steps: int | None = None
    seed: int | None = None


def load_config(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    required = {"experiment", "model", "data", "training", "loss", "output"}
    missing = required - set(config)
    if missing:
        raise ValueError(f"Missing config sections: {sorted(missing)}")
    return config


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cosine_distillation(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    student = F.normalize(student.float(), dim=1)
    teacher = F.normalize(teacher.float(), dim=1)
    return (1.0 - (student * teacher).sum(dim=1)).mean()


def local_cosine_distillation(
    student: torch.Tensor,
    teacher: torch.Tensor,
    *,
    radius: int = 1,
) -> torch.Tensor:
    """Match each student descriptor to the best clean descriptor in a local window."""

    if radius < 0:
        raise ValueError("radius must be non-negative")
    if radius == 0:
        return cosine_distillation(student, teacher)
    student = F.normalize(student.float(), dim=1)
    teacher = F.normalize(teacher.float(), dim=1)
    height, width = student.shape[-2:]
    padded = F.pad(teacher, (radius, radius, radius, radius), mode="replicate")
    similarities = []
    for y_offset in range(2 * radius + 1):
        for x_offset in range(2 * radius + 1):
            shifted = padded[
                ...,
                y_offset : y_offset + height,
                x_offset : x_offset + width,
            ]
            similarities.append((student * shifted).sum(dim=1))
    best_similarity = torch.stack(similarities, dim=1).amax(dim=1)
    return (1.0 - best_similarity).mean()


def clean_correction_loss(output: dict[str, torch.Tensor]) -> torch.Tensor:
    """Keep the learned residual correction near zero on clean inputs."""

    correction = (
        output["residual_scale"].float()
        * output["gate"].float()
        * output["residual"].float()
    )
    return correction.square().mean()


@torch.no_grad()
def validate(
    model: CIRFeatModel,
    loader: DataLoader,
    *,
    device: torch.device,
    weights: dict[str, float],
    amp: bool,
    max_batches: int = 32,
) -> dict[str, float]:
    model.eval()
    totals = {
        "total": 0.0,
        "descriptor": 0.0,
        "local_descriptor": 0.0,
        "reliability": 0.0,
        "clean": 0.0,
        "gate_identity": 0.0,
    }
    count = 0
    for batch_index, batch in enumerate(loader):
        if batch_index >= max_batches:
            break
        clean = batch["clean"].to(device, non_blocking=True)
        corrupted = batch["corrupted"].to(device, non_blocking=True)
        context = (
            torch.autocast(device_type=device.type, dtype=torch.float16) if amp else nullcontext()
        )
        with context:
            teacher_features, _, teacher_reliability = model.backbone(clean)
            corrupted_output = model.forward_with_aux(corrupted)
            clean_output = model.forward_with_aux(clean)
            descriptor_loss = cosine_distillation(corrupted_output["features"], teacher_features)
            local_descriptor_loss = (
                local_cosine_distillation(corrupted_output["features"], teacher_features)
                if weights.get("local_descriptor", 0.0) > 0.0
                else teacher_features.new_zeros(())
            )
            reliability_loss = F.l1_loss(
                corrupted_output["reliability"].float(), teacher_reliability.float()
            )
            clean_loss = cosine_distillation(clean_output["features"], teacher_features)
            gate_identity_loss = (
                clean_correction_loss(clean_output)
                if weights.get("gate_identity", 0.0) > 0.0
                else teacher_features.new_zeros(())
            )
            total = (
                weights["descriptor"] * descriptor_loss
                + weights.get("local_descriptor", 0.0) * local_descriptor_loss
                + weights["reliability"] * reliability_loss
                + weights["clean_preservation"] * clean_loss
                + weights.get("gate_identity", 0.0) * gate_identity_loss
            )
        totals["total"] += float(total)
        totals["descriptor"] += float(descriptor_loss)
        totals["local_descriptor"] += float(local_descriptor_loss)
        totals["reliability"] += float(reliability_loss)
        totals["clean"] += float(clean_loss)
        totals["gate_identity"] += float(gate_identity_loss)
        count += 1
    return {key: value / max(count, 1) for key, value in totals.items()}


def train_adapter(
    config_path: str | Path,
    *,
    overrides: TrainingOverrides | None = None,
) -> Path:
    overrides = overrides or TrainingOverrides()
    config = load_config(config_path)
    seed = (
        int(overrides.seed)
        if overrides.seed is not None
        else int(config["experiment"]["seed"])
    )
    config["experiment"]["seed"] = seed
    set_reproducible_seed(seed)

    requested_device = overrides.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested_device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    data_root = overrides.data_root or Path(config["data"]["root"])
    output_directory = overrides.output_directory or Path(config["output"]["directory"])
    output_directory.mkdir(parents=True, exist_ok=True)
    (output_directory / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )

    epochs = int(config["training"]["epochs"])
    image_size = tuple(int(value) for value in config["data"]["image_size"])
    severity_range = (
        int(config["data"]["severity_min"]),
        int(config["data"]["severity_max"]),
    )
    common_dataset_args = {
        "root": data_root,
        "image_size": image_size,
        "corruptions": tuple(config["data"]["corruptions"]),
        "severity_range": severity_range,
        "seed": seed,
        "validation_fraction": float(config["data"]["validation_fraction"]),
        "max_images": (
            int(config["data"]["max_images"])
            if config["data"].get("max_images") is not None
            else None
        ),
        "balanced_corruptions": bool(config["data"].get("balanced_corruptions", False)),
        "total_epochs": epochs,
        "severity_schedule": tuple(
            (float(stage[0]), int(stage[1]))
            for stage in config["data"].get("severity_schedule", ())
        ),
    }
    train_dataset = CorruptionDistillationDataset(
        split="train",
        views_per_image=int(config["data"].get("views_per_image", 1)),
        dynamic_corruptions=bool(config["data"].get("dynamic_corruptions", False)),
        **common_dataset_args,
    )
    validation_dataset = CorruptionDistillationDataset(
        split="validation", views_per_image=1, **common_dataset_args
    )
    batch_size = overrides.batch_size or int(config["training"]["batch_size"])
    workers = (
        overrides.workers if overrides.workers is not None else int(config["training"]["workers"])
    )
    loader_args = {
        "batch_size": batch_size,
        "num_workers": workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": workers > 0,
    }
    train_sampler = (
        EpochOffsetRandomSampler(train_dataset, seed=seed)
        if train_dataset.dynamic_corruptions
        else None
    )
    train_loader = DataLoader(
        train_dataset,
        sampler=train_sampler,
        shuffle=train_sampler is None,
        drop_last=True,
        **loader_args,
    )
    validation_loader = DataLoader(validation_dataset, shuffle=False, **loader_args)

    model = CIRFeatModel(
        variant=config["model"]["variant"],
        adapter_width=int(config["model"]["adapter_width"]),
        residual_init=float(config["model"]["residual_init"]),
    ).to(device)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    total_planned_steps = max(1, epochs * len(train_loader))
    if overrides.max_steps is not None:
        total_planned_steps = min(total_planned_steps, overrides.max_steps)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_planned_steps, eta_min=1e-6
    )
    amp = bool(config["training"]["mixed_precision"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    loss_weights = {key: float(value) for key, value in config["loss"].items()}
    grad_clip = float(config["training"]["grad_clip"])

    manifest = {
        "started_unix": time(),
        "experiment": config["experiment"]["name"],
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "train_images": len(train_dataset),
        "validation_images": len(validation_dataset),
        "unique_train_images": len(train_dataset.paths),
        "train_views_per_image": train_dataset.views_per_image,
        "trainable_parameters": model.trainable_parameter_count(),
        "variant": model.variant,
        "seed": seed,
    }
    (output_directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    global_step = 0
    best_validation = float("inf")
    log_path = output_directory / "metrics.jsonl"
    progress = tqdm(total=total_planned_steps, desc=config["experiment"]["name"], unit="step")
    for epoch in range(epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        for batch in train_loader:
            clean = batch["clean"].to(device, non_blocking=True)
            corrupted = batch["corrupted"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            context = (
                torch.autocast(device_type=device.type, dtype=torch.float16)
                if amp
                else nullcontext()
            )
            with torch.no_grad():
                teacher_features, _, teacher_reliability = model.backbone(clean)
            with context:
                corrupted_output = model.forward_with_aux(corrupted)
                clean_output = model.forward_with_aux(clean)
                descriptor_loss = cosine_distillation(
                    corrupted_output["features"], teacher_features
                )
                local_descriptor_loss = (
                    local_cosine_distillation(corrupted_output["features"], teacher_features)
                    if loss_weights.get("local_descriptor", 0.0) > 0.0
                    else teacher_features.new_zeros(())
                )
                reliability_loss = F.l1_loss(
                    corrupted_output["reliability"].float(), teacher_reliability.float()
                )
                clean_loss = cosine_distillation(clean_output["features"], teacher_features)
                gate_identity_loss = (
                    clean_correction_loss(clean_output)
                    if loss_weights.get("gate_identity", 0.0) > 0.0
                    else teacher_features.new_zeros(())
                )
                total_loss = (
                    loss_weights["descriptor"] * descriptor_loss
                    + loss_weights.get("local_descriptor", 0.0) * local_descriptor_loss
                    + loss_weights["reliability"] * reliability_loss
                    + loss_weights["clean_preservation"] * clean_loss
                    + loss_weights.get("gate_identity", 0.0) * gate_identity_loss
                )
            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(
                [parameter for parameter in model.parameters() if parameter.requires_grad],
                grad_clip,
            )
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            global_step += 1
            record = {
                "step": global_step,
                "epoch": epoch,
                "split": "train",
                "total": float(total_loss.detach()),
                "descriptor": float(descriptor_loss.detach()),
                "local_descriptor": float(local_descriptor_loss.detach()),
                "reliability": float(reliability_loss.detach()),
                "clean": float(clean_loss.detach()),
                "gate_identity": float(gate_identity_loss.detach()),
                "residual_scale": float(torch.tanh(model.residual_scale).detach()),
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            progress.set_postfix(
                loss=f"{record['total']:.4f}",
                scale=f"{record['residual_scale']:.3f}",
            )
            progress.update(1)
            if global_step >= total_planned_steps:
                break

        validation = validate(
            model,
            validation_loader,
            device=device,
            weights=loss_weights,
            amp=amp,
        )
        validation_record = {
            "step": global_step,
            "epoch": epoch,
            "split": "validation",
            **validation,
        }
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(validation_record) + "\n")
        payload = model.checkpoint_payload(
            metadata={"config": config, "step": global_step, "validation": validation}
        )
        torch.save(payload, output_directory / "last.pt")
        if validation["total"] < best_validation:
            best_validation = validation["total"]
            torch.save(payload, output_directory / "best.pt")
        if global_step >= total_planned_steps:
            break
    progress.close()
    return output_directory / "best.pt"
