
import numpy as np
import pandas as pd
import pytest

from src.ground_truth_visualization import (
    prepare_display_image,
    plot_reference_page,
)


def test_display_gamma_preserves_original():
    original = np.array(
        [
            [0, 64],
            [128, 255],
        ],
        dtype=np.uint8,
    )

    original_copy = original.copy()

    result = prepare_display_image(
        original
    )

    expected = np.sqrt(
        original.astype(np.float64) / 255.0
    )

    np.testing.assert_allclose(
        result,
        expected,
    )

    np.testing.assert_array_equal(
        original,
        original_copy,
    )

    assert result.min() >= 0
    assert result.max() <= 1


def test_reject_test_visualization():
    with pytest.raises(PermissionError):
        plot_reference_page(
            rows=pd.DataFrame(),
            group="test",
            page_number=1,
            reference_lookup={},
        )
