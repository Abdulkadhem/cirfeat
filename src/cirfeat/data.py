"""Dataset readers for HPatches evaluation and unlabeled adapter training."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .corruptions import SINGLE_CORRUPTIONS, apply_corruption


@dataclass(frozen=True)
class HPatchesPair:
    sequence: str
    sequence_type: str
    target_index: int
    reference_path: Path
    target_path: Path
    homography_path: Path

    def load(self, *, max_edge: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        reference = cv2.imread(str(self.reference_path), cv2.IMREAD_COLOR)
        target = cv2.imread(str(self.target_path), cv2.IMREAD_COLOR)
        homography = np.loadtxt(self.homography_path).astype(np.float64)
        if reference is None or target is None:
            raise FileNotFoundError(f"Could not load {self.reference_path} or {self.target_path}")
        if homography.shape != (3, 3):
            raise ValueError(f"Invalid homography at {self.homography_path}")
        if max_edge is not None:
            reference, reference_scale = resize_with_homography_scale(reference, max_edge)
            target, target_scale = resize_with_homography_scale(target, max_edge)
            homography = target_scale @ homography @ np.linalg.inv(reference_scale)
        return reference, target, homography


def discover_hpatches_pairs(
    root: str | Path,
    *,
    max_sequences: int | None = None,
) -> list[HPatchesPair]:
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"HPatches root does not exist: {root}")
    release_root = root / "hpatches-sequences-release"
    if release_root.is_dir():
        root = release_root
    sequences = sorted(
        path for path in root.iterdir() if path.is_dir() and path.name[:2] in {"i_", "v_"}
    )
    if max_sequences is not None:
        illumination = [path for path in sequences if path.name.startswith("i_")]
        viewpoint = [path for path in sequences if path.name.startswith("v_")]
        n_illumination = (max_sequences + 1) // 2
        n_viewpoint = max_sequences // 2
        sequences = illumination[:n_illumination] + viewpoint[:n_viewpoint]
    pairs: list[HPatchesPair] = []
    for sequence in sequences:
        reference = _find_image(sequence, 1)
        for target_index in range(2, 7):
            target = _find_image(sequence, target_index)
            homography = sequence / f"H_1_{target_index}"
            if target.exists() and homography.exists():
                pairs.append(
                    HPatchesPair(
                        sequence=sequence.name,
                        sequence_type="illumination"
                        if sequence.name.startswith("i_")
                        else "viewpoint",
                        target_index=target_index,
                        reference_path=reference,
                        target_path=target,
                        homography_path=homography,
                    )
                )
    if not pairs:
        raise RuntimeError(f"No HPatches full-sequence pairs found below {root}")
    return pairs


def _find_image(sequence: Path, index: int) -> Path:
    for extension in ("ppm", "png", "jpg", "jpeg"):
        candidate = sequence / f"{index}.{extension}"
        if candidate.exists():
            return candidate
    return sequence / f"{index}.ppm"


def resize_with_homography_scale(image: np.ndarray, max_edge: int) -> tuple[np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    scale = min(1.0, max_edge / max(height, width))
    transform = np.diag([scale, scale, 1.0]).astype(np.float64)
    if scale == 1.0:
        return image, transform
    resized = cv2.resize(
        image,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    # Account for integer rounding so coordinates match actual pixels.
    transform[0, 0] = resized.shape[1] / width
    transform[1, 1] = resized.shape[0] / height
    return resized, transform


class CorruptionDistillationDataset(Dataset):
    """Natural images paired with a random corruption at unchanged geometry."""

    def __init__(
        self,
        root: str | Path,
        *,
        image_size: tuple[int, int] = (512, 512),
        corruptions: tuple[str, ...] = SINGLE_CORRUPTIONS,
        severity_range: tuple[int, int] = (1, 4),
        seed: int = 0,
        split: str = "train",
        validation_fraction: float = 0.1,
        max_images: int | None = None,
        views_per_image: int = 1,
        dynamic_corruptions: bool = False,
        balanced_corruptions: bool = False,
        total_epochs: int = 1,
        severity_schedule: tuple[tuple[float, int], ...] = (),
    ) -> None:
        self.root = Path(root)
        self.image_size = image_size
        self.corruptions = tuple(corruptions)
        self.severity_range = severity_range
        self.seed = seed
        self.dynamic_corruptions = dynamic_corruptions
        self.balanced_corruptions = balanced_corruptions
        self.total_epochs = max(1, total_epochs)
        self.severity_schedule = tuple(sorted(severity_schedule))
        if views_per_image < 1:
            raise ValueError("views_per_image must be at least 1")
        self.views_per_image = views_per_image
        paths = sorted(
            path for suffix in ("*.jpg", "*.jpeg", "*.png") for path in self.root.rglob(suffix)
        )
        if max_images is not None:
            paths = paths[:max_images]
        if len(paths) < 10:
            raise RuntimeError(f"Need at least 10 images below {self.root}; found {len(paths)}")
        split_at = max(1, round(len(paths) * (1.0 - validation_fraction)))
        self.paths = paths[:split_at] if split == "train" else paths[split_at:]
        if not self.paths:
            raise RuntimeError(f"Empty {split} split")

    def __len__(self) -> int:
        return len(self.paths) * self.views_per_image

    def _severity_range_for_epoch(self, epoch: int) -> tuple[int, int]:
        minimum, maximum = self.severity_range
        if not self.severity_schedule:
            return minimum, maximum
        progress = epoch / max(self.total_epochs - 1, 1)
        scheduled_maximum = maximum
        for start_fraction, stage_maximum in self.severity_schedule:
            if progress >= start_fraction:
                scheduled_maximum = stage_maximum
        return minimum, min(maximum, max(minimum, scheduled_maximum))

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | int]:
        base_length = len(self)
        epoch = index // base_length if self.dynamic_corruptions else 0
        base_index = index % base_length
        path_index = base_index % len(self.paths)
        view_index = base_index // len(self.paths)
        path = self.paths[path_index]
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = _resize_and_center_crop(image, self.image_size)

        # The epoch-level sampler changes order, while this seed makes each
        # sample auditable and stable across worker counts.
        sample_seed = (
            self.seed
            + path_index * 104729
            + view_index * 1_000_003
            + epoch * 15_485_863
        )
        rng = random.Random(sample_seed)
        if self.balanced_corruptions:
            name = self.corruptions[(base_index + epoch) % len(self.corruptions)]
        else:
            name = rng.choice(self.corruptions)
        severity_minimum, severity_maximum = self._severity_range_for_epoch(epoch)
        severity = rng.randint(severity_minimum, severity_maximum)
        corrupted, metadata = apply_corruption(
            cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
            name,
            severity,
            seed=sample_seed + 1009,
        )
        corrupted = cv2.cvtColor(corrupted, cv2.COLOR_BGR2RGB)
        clean_tensor = torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255.0
        corrupted_tensor = torch.from_numpy(corrupted.copy()).permute(2, 0, 1).float() / 255.0
        return {
            "clean": clean_tensor,
            "corrupted": corrupted_tensor,
            "corruption": metadata.name,
            "severity": metadata.severity,
            "path": str(path),
            "view": view_index,
            "epoch": epoch,
        }


class EpochOffsetRandomSampler(Sampler[int]):
    """Shuffle deterministically while encoding the epoch in every dataset index."""

    def __init__(self, dataset: Dataset, *, seed: int = 0) -> None:
        self.dataset = dataset
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        offset = self.epoch * len(self.dataset)
        for index in torch.randperm(len(self.dataset), generator=generator).tolist():
            yield offset + index

    def __len__(self) -> int:
        return len(self.dataset)


def _resize_and_center_crop(image: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    target_height, target_width = image_size
    height, width = image.shape[:2]
    scale = max(target_height / height, target_width / width)
    resized = cv2.resize(
        image,
        (max(target_width, round(width * scale)), max(target_height, round(height * scale))),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )
    y0 = (resized.shape[0] - target_height) // 2
    x0 = (resized.shape[1] - target_width) // 2
    return resized[y0 : y0 + target_height, x0 : x0 + target_width]
