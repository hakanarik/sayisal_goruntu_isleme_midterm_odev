
from pathlib import Path

import numpy as np
import pytest
import tifffile

from src.dataset import (
    DATASET_PATH,
    load_image,
    analyze_image,
)


def test_analyze_image_basic_statistics():
    image = np.array(
        [
            [0, 10],
            [20, 30],
        ],
        dtype=np.uint8,
    )

    result = analyze_image(image)

    assert result["shape"] == (2, 2)
    assert result["dtype"] == "uint8"
    assert result["pixel_count"] == 4
    assert result["minimum"] == 0
    assert result["maximum"] == 30
    assert result["mean"] == pytest.approx(15.0)
    assert result["median"] == pytest.approx(15.0)
    assert result["std"] == pytest.approx(
        np.std(image)
    )


def test_analyze_image_black_image():
    image = np.zeros(
        (10, 10),
        dtype=np.uint8,
    )

    result = analyze_image(image)

    assert result["minimum"] == 0
    assert result["maximum"] == 0
    assert result["mean"] == 0
    assert result["median"] == 0
    assert result["std"] == 0


def test_analyze_image_white_image():
    image = np.full(
        (10, 10),
        255,
        dtype=np.uint8,
    )

    result = analyze_image(image)

    assert result["minimum"] == 255
    assert result["maximum"] == 255
    assert result["mean"] == 255
    assert result["std"] == 0


def test_load_grayscale_image(tmp_path: Path):
    image_path = tmp_path / "test.tif"

    original = np.array(
        [
            [0, 50],
            [100, 255],
        ],
        dtype=np.uint8,
    )

    tifffile.imwrite(
        image_path,
        original,
    )

    loaded = load_image(image_path)

    np.testing.assert_array_equal(
        original,
        loaded,
    )


def test_reject_color_image(tmp_path: Path):
    image_path = tmp_path / "color.tif"

    image = np.zeros(
        (10, 10, 3),
        dtype=np.uint8,
    )

    tifffile.imwrite(
        image_path,
        image,
        photometric="rgb",
    )

    with pytest.raises(ValueError):
        load_image(image_path)


def test_real_dataset_image():
    image_path = (
        DATASET_PATH / "01" / "t000.tif"
    )

    image = load_image(image_path)

    assert image.shape == (1024, 1024)
    assert image.dtype == np.uint8
    assert image.size == 1048576
