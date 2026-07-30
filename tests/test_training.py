import cv2
import numpy as np
import torch

from cirfeat.data import CorruptionDistillationDataset, EpochOffsetRandomSampler
from cirfeat.training import cosine_distillation, local_cosine_distillation


def test_cosine_distillation_is_zero_for_equal_features() -> None:
    features = torch.randn(2, 64, 8, 8)
    assert cosine_distillation(features, features).abs().item() < 1e-6


def test_training_dataset_supports_deterministic_multiple_views(tmp_path) -> None:
    for index in range(10):
        image = np.full((24, 32, 3), 20 + index, dtype=np.uint8)
        assert cv2.imwrite(str(tmp_path / f"{index:02d}.jpg"), image)
    dataset = CorruptionDistillationDataset(
        tmp_path,
        image_size=(16, 16),
        validation_fraction=0.1,
        views_per_image=2,
    )
    assert len(dataset) == 18
    first = dataset[0]
    second_view = dataset[len(dataset.paths)]
    assert first["path"] == second_view["path"]
    assert first["view"] == 0
    assert second_view["view"] == 1
    assert torch.equal(first["corrupted"], dataset[0]["corrupted"])


def test_dynamic_balanced_corruptions_change_deterministically_by_epoch(tmp_path) -> None:
    for index in range(10):
        image = np.full((24, 32, 3), 40 + index, dtype=np.uint8)
        assert cv2.imwrite(str(tmp_path / f"{index:02d}.jpg"), image)
    dataset = CorruptionDistillationDataset(
        tmp_path,
        image_size=(16, 16),
        validation_fraction=0.1,
        views_per_image=2,
        corruptions=("gaussian_noise", "motion_blur"),
        dynamic_corruptions=True,
        balanced_corruptions=True,
        total_epochs=3,
    )
    epoch0 = dataset[0]
    epoch1 = dataset[len(dataset)]
    assert epoch0["path"] == epoch1["path"]
    assert epoch0["view"] == epoch1["view"] == 0
    assert epoch0["epoch"] == 0
    assert epoch1["epoch"] == 1
    assert epoch0["corruption"] != epoch1["corruption"]
    assert torch.equal(epoch1["corrupted"], dataset[len(dataset)]["corrupted"])


def test_epoch_offset_sampler_is_reproducible_and_encodes_epoch(tmp_path) -> None:
    for index in range(10):
        image = np.full((16, 16, 3), index, dtype=np.uint8)
        assert cv2.imwrite(str(tmp_path / f"{index:02d}.jpg"), image)
    dataset = CorruptionDistillationDataset(tmp_path, validation_fraction=0.1)
    sampler = EpochOffsetRandomSampler(dataset, seed=11)
    epoch0 = list(sampler)
    sampler.set_epoch(1)
    epoch1 = list(sampler)
    assert sorted(epoch0) == list(range(len(dataset)))
    assert sorted(index - len(dataset) for index in epoch1) == list(range(len(dataset)))
    assert epoch0 != [index - len(dataset) for index in epoch1]


def test_local_cosine_distillation_tolerates_one_cell_shift() -> None:
    teacher = torch.randn(2, 16, 8, 8)
    student = torch.roll(teacher, shifts=1, dims=-1)
    pointwise = cosine_distillation(student, teacher)
    local = local_cosine_distillation(student, teacher, radius=1)
    assert local < pointwise
    assert local >= 0
