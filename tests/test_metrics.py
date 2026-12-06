
import numpy as np
import pytest

from src.metrics import (
    calculate_count_metrics,
)


@pytest.mark.parametrize(
    "reference, predicted, mae, rmse, bias, accuracy",
    [
        (
            [23, 21, 24],
            [23, 21, 24],
            0, 0, 0, 100,
        ),
        (
            [23, 21, 24],
            [25, 20, 24],
            1, np.sqrt(5 / 3), 1 / 3, 100 / 3,
        ),
        (
            [20, 20],
            [30, 10],
            10, 10, 0, 0,
        ),
    ],
)
def test_count_metrics(
    reference,
    predicted,
    mae,
    rmse,
    bias,
    accuracy,
):
    result = calculate_count_metrics(
        reference,
        predicted,
    )

    assert result["mae"] == pytest.approx(mae)
    assert result["rmse"] == pytest.approx(rmse)
    assert result["bias"] == pytest.approx(bias)

    assert result[
        "exact_count_accuracy_pct"
    ] == pytest.approx(accuracy)

    assert (
        result["exact_matches"]
        + result["overcounted_images"]
        + result["undercounted_images"]
        == len(reference)
    )


@pytest.mark.parametrize(
    "reference, predicted",
    [
        ([], []),
        ([23, 21], [23]),
        ([23], [-1]),
        ([23], [22.5]),
        ([[23]], [[23]]),
    ],
)
def test_reject_invalid_counts(
    reference,
    predicted,
):
    with pytest.raises(ValueError):
        calculate_count_metrics(
            reference,
            predicted,
        )


def test_unsigned_counts_and_zero_cells():
    reference = np.array(
        [23, 0, 0],
        dtype=np.uint16,
    )

    predicted = np.array(
        [20, 0, 0],
        dtype=np.uint16,
    )

    result = calculate_count_metrics(
        reference,
        predicted,
    )

    assert result["mae"] == pytest.approx(1)
    assert result["bias"] == pytest.approx(-1)
    assert result["rmse"] == pytest.approx(
        np.sqrt(3)
    )

    assert result["exact_matches"] == 2
    assert result["undercounted_images"] == 1
