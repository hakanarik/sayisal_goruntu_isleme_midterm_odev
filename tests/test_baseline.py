
import numpy as np
import pytest

from src.baseline import (
    otsu_threshold,
    count_connected_components,
    run_baseline,
)


def test_otsu_bimodal_image():
    image = np.array(
        [
            [0, 0, 200, 200],
            [0, 0, 200, 200],
        ],
        dtype=np.uint8,
    )

    threshold, mask = otsu_threshold(image)

    expected = np.array(
        [
            [0, 0, 255, 255],
            [0, 0, 255, 255],
        ],
        dtype=np.uint8,
    )

    assert 0 <= threshold < 200

    np.testing.assert_array_equal(
        mask,
        expected,
    )


def test_empty_foreground():
    image = np.zeros(
        (20, 20),
        dtype=np.uint8,
    )

    result = run_baseline(image)

    assert result.cell_count == 0
    assert np.count_nonzero(
        result.binary_mask
    ) == 0

    assert np.count_nonzero(
        result.labels
    ) == 0


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((5, 5, 3), dtype=np.uint8),
        np.empty((0, 0), dtype=np.uint8),
        np.zeros((5, 5), dtype=np.uint16),
    ],
)
def test_reject_invalid_image(image):
    with pytest.raises(ValueError):
        otsu_threshold(image)


def test_eight_connectivity():
    mask = np.array(
        [
            [255, 0, 0, 0],
            [0, 255, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 255],
        ],
        dtype=np.uint8,
    )

    count, labels = (
        count_connected_components(mask)
    )

    assert count == 2
    assert labels[0, 0] == labels[1, 1]
    assert labels[0, 0] != labels[3, 3]


@pytest.mark.parametrize(
    "mask",
    [
        np.zeros((5, 5, 3), dtype=np.uint8),
        np.zeros((5, 5), dtype=np.float64),
        np.array([[0, 128, 255]], dtype=np.uint8),
    ],
)
def test_reject_invalid_binary_mask(mask):
    with pytest.raises(ValueError):
        count_connected_components(mask)


def test_baseline_preserves_original_image():
    image = np.array(
        [
            [0, 10, 200],
            [0, 150, 255],
            [5, 20, 100],
        ],
        dtype=np.uint8,
    )

    original = image.copy()

    result = run_baseline(image)

    np.testing.assert_array_equal(
        image,
        original,
    )

    assert result.binary_mask.shape == image.shape
    assert result.labels.shape == image.shape
