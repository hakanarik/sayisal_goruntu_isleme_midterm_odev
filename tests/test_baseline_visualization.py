
import pandas as pd
import pytest

from src.baseline_experiment import (
    RESULTS_PATH,
)

from src.selection import (
    OUTPUT_PATH as SELECTION_PATH,
)

from src.baseline_visualization import (
    validate_visualization_results,
)


@pytest.fixture
def results():
    return pd.read_csv(
        RESULTS_PATH,
        dtype={"sequence": str},
    )


@pytest.fixture
def selection():
    return pd.read_csv(
        SELECTION_PATH,
        dtype={"sequence": str},
    )


def test_valid_visualization_results(
    results,
    selection,
):
    validate_visualization_results(
        results,
        selection,
    )


def test_reject_validation_visualization(
    results,
    selection,
):
    invalid = results.copy()

    invalid.loc[
        invalid.index[0],
        "data_group",
    ] = "validation"

    with pytest.raises(PermissionError):
        validate_visualization_results(
            invalid,
            selection,
        )
