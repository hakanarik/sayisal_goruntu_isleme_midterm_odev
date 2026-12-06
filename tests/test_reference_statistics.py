
import pandas as pd
import pytest

from src.ground_truth import (
    REFERENCE_OUTPUT_PATH,
)

from src.selection import (
    OUTPUT_PATH as SELECTION_PATH,
)

from src.reference_statistics import (
    validate_references,
    calculate_statistics,
    calculate_distribution,
)


@pytest.fixture
def references():
    return pd.read_csv(
        REFERENCE_OUTPUT_PATH,
        dtype={"sequence": str},
    )


@pytest.fixture
def selection():
    return pd.read_csv(
        SELECTION_PATH,
        dtype={"sequence": str},
    )


def test_valid_references(
    references,
    selection,
):
    validate_references(
        references,
        selection,
    )


def test_calculate_statistics(references):
    result = calculate_statistics(
        references
    ).set_index("data_group")

    expected = {
        "development": {
            "image_count": 10,
            "total_cell_observations": 222,
            "minimum": 21,
            "maximum": 24,
            "mean": 22.2,
            "median": 22,
            "std": 1.316561,
            "range": 3,
        },
        "validation": {
            "image_count": 5,
            "total_cell_observations": 114,
            "minimum": 21,
            "maximum": 24,
            "mean": 22.8,
            "median": 24,
            "std": 1.643168,
            "range": 3,
        },
    }

    for group, statistics in expected.items():
        for metric, value in statistics.items():

            assert result.loc[
                group, metric
            ] == pytest.approx(
                value,
                abs=1e-6,
            )


def test_calculate_distribution(references):
    result = calculate_distribution(
        references
    )

    expected = pd.DataFrame(
        {
            "reference_count": [21, 22, 23, 24],
            "development": [5, 0, 3, 2],
            "validation": [2, 0, 0, 3],
        }
    )

    pd.testing.assert_frame_equal(
        result,
        expected,
        check_dtype=False,
    )


def test_reject_missing_column(
    references,
    selection,
):
    invalid = references.drop(
        columns=["reference_count"]
    )

    with pytest.raises(ValueError):
        validate_references(
            invalid,
            selection,
        )


def test_reject_test_reference(
    references,
    selection,
):
    references.loc[0, "data_group"] = "test"

    with pytest.raises(PermissionError):
        validate_references(
            references,
            selection,
        )


def test_reject_sequence_02(
    references,
    selection,
):
    references.loc[0, "sequence"] = "02"

    with pytest.raises(PermissionError):
        validate_references(
            references,
            selection,
        )


def test_reject_unknown_frame(
    references,
    selection,
):
    references.loc[0, "filename"] = (
        "unknown.tif"
    )

    with pytest.raises(ValueError):
        validate_references(
            references,
            selection,
        )


def test_reject_negative_count(
    references,
    selection,
):
    references.loc[0, "reference_count"] = -1

    with pytest.raises(ValueError):
        validate_references(
            references,
            selection,
        )


def test_reject_fractional_count(
    references,
    selection,
):
    references["reference_count"] = (
        references["reference_count"].astype(float)
    )

    references.loc[0, "reference_count"] = 2.5

    with pytest.raises(ValueError):
        validate_references(
            references,
            selection,
        )


def test_reject_invalid_seed(
    references,
    selection,
):
    references.loc[0, "seed"] = 99999

    with pytest.raises(ValueError):
        validate_references(
            references,
            selection,
        )
