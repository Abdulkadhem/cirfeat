import numpy as np

from cirfeat.data import resize_with_homography_scale
from cirfeat.metrics import corner_error, normalized_auc, repeatability, warp_points


def test_identity_geometry_metrics() -> None:
    homography = np.eye(3)
    points = np.array([[10.0, 10.0], [20.0, 30.0], [80.0, 50.0]])
    assert np.allclose(warp_points(points, homography), points)
    assert corner_error(homography, homography, (64, 96, 3)) == 0.0
    assert repeatability(points, points, homography, (64, 96, 3)) == 1.0


def test_normalized_auc_penalizes_failures() -> None:
    assert normalized_auc([0.0, 5.0, np.inf], 10.0) == 0.5


def test_resize_transform_tracks_integer_image_shape() -> None:
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    resized, transform = resize_with_homography_scale(image, 75)
    assert max(resized.shape[:2]) == 75
    point = warp_points(np.array([[199.0, 99.0]]), transform)[0]
    assert np.allclose(
        point,
        [199 * resized.shape[1] / 200, 99 * resized.shape[0] / 100],
    )
