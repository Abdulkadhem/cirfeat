import numpy as np
import pytest

from cirfeat.corruptions import ALL_CORRUPTIONS, apply_corruption


@pytest.mark.parametrize("name", ALL_CORRUPTIONS)
@pytest.mark.parametrize("severity", [1, 3, 5])
def test_corruption_is_deterministic_and_geometry_preserving(name: str, severity: int) -> None:
    image = np.random.default_rng(0).integers(0, 256, size=(64, 96, 3), dtype=np.uint8)
    first, metadata = apply_corruption(image, name, severity, seed=17)
    second, _ = apply_corruption(image, name, severity, seed=17)
    assert first.shape == image.shape
    assert first.dtype == image.dtype
    assert np.array_equal(first, second)
    assert metadata.name == name
    assert metadata.severity == severity
