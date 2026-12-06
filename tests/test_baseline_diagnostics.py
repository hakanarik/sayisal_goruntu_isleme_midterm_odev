
import numpy as np
import pytest

from src.baseline_diagnostics import (
    analyze_component_areas,
    analyze_reference_overlap,
)


def test_component_area_distribution():
    labels = np.repeat(
        [0, 1, 2, 3, 4],
        [1, 1, 2, 10, 50],
    ).reshape(1, -1)

    result = analyze_component_areas(
        labels
    ).set_index("area_range_px")

    expected = {
        "1": 1,
        "2-9": 1,
        "10-49": 1,
        "50-99": 1,
        "100-499": 0,
        "500+": 0,
    }

    for area_range, count in expected.items():
        assert result.loc[
            area_range,
            "component_count",
        ] == count

    assert result[
        "component_count"
    ].sum() == 4

    assert result[
        "percentage"
    ].sum() == pytest.approx(100)


def test_reference_overlap():
    labels = np.array(
        [[1, 0, 2, 3, 0, 0]],
        dtype=np.int32,
    )

    reference = np.array(
        [[7, 7, 8, 8, 9, 9]],
        dtype=np.uint16,
    )

    result = analyze_reference_overlap(
        labels,
        reference,
    ).set_index("reference_id")

    assert result.loc[
        7, "overlapping_components"
    ] == 1

    assert result.loc[
        8, "overlapping_components"
    ] == 2

    assert result.loc[
        9, "overlapping_components"
    ] == 0

    assert result.loc[
        7, "reference_coverage_pct"
    ] == pytest.approx(50)

    assert result.loc[
        8, "reference_coverage_pct"
    ] == pytest.approx(100)

    assert result.loc[
        9, "reference_coverage_pct"
    ] == 0


def test_reject_shape_mismatch():
    labels = np.zeros(
        (5, 5),
        dtype=np.int32,
    )

    reference = np.zeros(
        (10, 10),
        dtype=np.uint16,
    )

    with pytest.raises(ValueError):
        analyze_reference_overlap(
            labels,
            reference,
        )


def test_empty_reference_regions():
    labels = np.zeros(
        (5, 5),
        dtype=np.int32,
    )

    reference = np.zeros(
        (5, 5),
        dtype=np.uint16,
    )

    result = analyze_reference_overlap(
        labels,
        reference,
    )

    assert result.empty

    assert list(result.columns) == [
        "reference_id",
        "reference_area_px",
        "overlapping_components",
        "reference_coverage_pct",
    ]
