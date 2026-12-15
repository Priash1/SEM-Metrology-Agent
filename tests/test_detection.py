"""Image preparation, focus, segmentation and geometric filtering."""

from collections import Counter

import cv2
import numpy as np
import pytest

from src.detection import canny_edges, connected_components, detect
from src.preprocessing import focus_score, gaussian_filter, preprocess


@pytest.mark.parametrize(
    "image",
    [
        None,
        np.empty((0, 5), np.uint8),
        np.zeros((8, 8, 3), np.uint8),
        np.zeros((2, 2), float),
    ],
)
def test_reject_invalid_images(image: np.ndarray) -> None:
    """Raise descriptive Python errors before entering native OpenCV calls."""
    for operation in (preprocess, detect, focus_score, canny_edges):
        with pytest.raises(ValueError):
            operation(image)


def test_uint16_preprocessing_and_focus_preserve_original() -> None:
    """Preprocessing returns a separate uint8 array on the original pixel grid."""
    image = np.full((128, 128), 7000, np.uint16)
    image[16:90, 30:54] = 54000
    before = image.copy()
    processed = preprocess(image)
    assert processed.dtype == np.uint8 and processed.shape == image.shape
    assert not np.shares_memory(image, processed)
    assert focus_score(image) > focus_score(gaussian_filter(image, sigma=2.5))
    np.testing.assert_array_equal(image, before)


def test_components_contours_and_edges() -> None:
    """Distinguish a disk, a rectangular electrode and a thin line."""
    image = np.zeros((180, 240), np.uint8)
    cv2.circle(image, (155, 80), 32, 180, thickness=-1)
    image[10:133, 20:46] = 200
    image[155:161, 30:210] = 165
    image[90, 85] = 255
    result = detect(preprocess(image))
    assert Counter(obj.kind for obj in result.objects) == {
        "pillar": 1,
        "electrode": 1,
        "line": 1,
    }
    assert result.mask[90, 85] == 0
    assert set(np.unique(result.mask)) == {0, 255}
    _, stats, centers = connected_components(result.mask)
    assert len(centers) == len(stats) == 4  # Three objects plus background.
    for obj in result.objects:
        assert obj.contour.shape[1:] == (1, 2)
    edges = canny_edges(image)
    assert edges[80, 120:128].any() and not edges[80, 155]


def test_ignore_clipped_objects_and_non_circular_shapes() -> None:
    """Partial pillars, rings and squares should not become valid measurements."""
    image = np.zeros((160, 300), np.uint8)
    cv2.circle(image, (0, 75), 34, 255, thickness=-1)
    cv2.circle(image, (146, 75), 30, 255, thickness=3)
    image[60:110, 211:261] = 255
    assert not detect(preprocess(image)).objects


@pytest.mark.parametrize("level", [0, 80, 255])
def test_featureless_frame(level: int) -> None:
    """There are no boundaries on a uniform image of any intensity."""
    flat = np.full((96, 128), level, np.uint8)
    detection = detect(preprocess(flat))
    assert not detection.objects
    assert not detection.mask.any()
    assert focus_score(flat) == 0


def test_random_noise_is_not_a_target() -> None:
    """Contrast stretching a noisy background alone should not create a target."""
    rng = np.random.default_rng(16)
    noise = rng.normal(100, 8, (224, 320)).astype(np.uint8)
    assert not detect(preprocess(noise)).objects
