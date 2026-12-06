
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.transformations import (
    TRANSFORMATIONS,
    TransformationSpec,
    apply_transformation,
    gamma_transform,
    log_transform,
    contrast_stretch,
    clahe_transform,
)

from src.transformation_visualization import (
    format_transformation_title,
)

from src.transformation_statistics import (
    STATISTICS_PATH,
    calculate_histogram,
    calculate_entropy,
    calculate_image_statistics,
)

from src.baseline import run_baseline

import src.transformation_experiment as experiment

from src.ground_truth import (
    REFERENCE_OUTPUT_PATH,
)

from src.selection import (
    INVENTORY_PATH,
    OUTPUT_PATH as SELECTION_PATH,
)

from src.transformation_analysis import (
    MERGED_PATH,
    CORRELATION_PATH,
    ORACLE_PATH,
    ORACLE_SUMMARY_PATH,
    merge_experiment_data,
    calculate_correlations,
    spearman_correlation,
    calculate_oracle,
    summarize_oracle,
)


SPECS = {
    spec.experiment_id: spec
    for spec in TRANSFORMATIONS
}


@pytest.fixture
def grayscale_image():
    return np.tile(
        np.arange(256, dtype=np.uint8),
        (256, 1),
    )


@pytest.fixture
def statistics():
    return pd.read_csv(
        STATISTICS_PATH,
        dtype={"sequence": str},
    )


@pytest.fixture
def segmentation():
    return pd.read_csv(
        experiment.RESULTS_PATH,
        dtype={"sequence": str},
    )


@pytest.fixture
def combined(statistics, segmentation):
    return merge_experiment_data(
        statistics,
        segmentation,
    )


# =========================================
# 1. TRANSFORMATION REGISTRY
# =========================================

def test_transformation_registry():

    assert len(TRANSFORMATIONS) == 13

    assert len(SPECS) == 13

    assert set(SPECS) == {
        f"TR-{index:03d}"
        for index in range(13)
    }

    assert len({
        spec.method
        for spec in TRANSFORMATIONS
    }) == 7

    for spec in TRANSFORMATIONS:

        assert spec.foreground_bright == (
            spec.method != "negative"
        )


# =========================================
# 2. TRANSFORMATION INVARIANTS
# =========================================

@pytest.mark.parametrize(
    "spec",
    TRANSFORMATIONS,
    ids=[
        spec.experiment_id
        for spec in TRANSFORMATIONS
    ],
)
def test_transformation_invariants(
    grayscale_image,
    spec,
):

    original = grayscale_image.copy()

    first = apply_transformation(
        grayscale_image,
        spec,
    )

    second = apply_transformation(
        grayscale_image,
        spec,
    )

    assert first.shape == original.shape
    assert first.dtype == np.uint8

    assert first.min() >= 0
    assert first.max() <= 255

    np.testing.assert_array_equal(
        first,
        second,
    )

    np.testing.assert_array_equal(
        grayscale_image,
        original,
    )

    assert not np.shares_memory(
        first,
        grayscale_image,
    )


# =========================================
# 3. MATHEMATICAL TRANSFORMATIONS
# =========================================

@pytest.mark.parametrize(
    "spec, values, expected",
    [
        (
            SPECS["TR-000"],
            [0, 64, 128, 255],
            [0, 64, 128, 255],
        ),
        (
            SPECS["TR-001"],
            [0, 64, 128, 255],
            [255, 191, 127, 0],
        ),
        (
            SPECS["TR-003"],
            [0, 64, 255],
            [0, 128, 255],
        ),
        (
            SPECS["TR-005"],
            [0, 128, 255],
            [0, 64, 255],
        ),
    ],
)
def test_known_transformation_values(
    spec,
    values,
    expected,
):

    image = np.array(
        [values],
        dtype=np.uint8,
    )

    result = apply_transformation(
        image,
        spec,
    )

    np.testing.assert_array_equal(
        result,
        np.array(
            [expected],
            dtype=np.uint8,
        ),
    )


# =========================================
# 4. INVALID PARAMETERS
# =========================================

@pytest.mark.parametrize(
    "function, parameters",
    [
        (
            gamma_transform,
            {"gamma": 0},
        ),
        (
            gamma_transform,
            {"gamma": np.nan},
        ),
        (
            log_transform,
            {"k": -1},
        ),
        (
            contrast_stretch,
            {
                "lower_percentile": 99,
                "upper_percentile": 1,
            },
        ),
        (
            clahe_transform,
            {
                "clip_limit": 0,
                "grid_size": 8,
            },
        ),
        (
            clahe_transform,
            {
                "clip_limit": 2,
                "grid_size": 0,
            },
        ),
    ],
)
def test_invalid_parameters(
    grayscale_image,
    function,
    parameters,
):

    with pytest.raises(ValueError):

        function(
            grayscale_image,
            **parameters,
        )


@pytest.mark.parametrize(
    "image",
    [
        np.zeros(
            (10, 10, 3),
            dtype=np.uint8,
        ),
        np.empty(
            (0, 0),
            dtype=np.uint8,
        ),
        np.zeros(
            (10, 10),
            dtype=np.uint16,
        ),
    ],
)
def test_invalid_image(image):

    with pytest.raises(ValueError):

        apply_transformation(
            image,
            SPECS["TR-000"],
        )


# =========================================
# 5. CONSTANT IMAGE PROTECTION
# =========================================

@pytest.mark.parametrize(
    "experiment_id",
    [
        "TR-008",
        "TR-010",
        "TR-011",
    ],
)
def test_constant_image_protection(
    experiment_id,
):

    image = np.full(
        (32, 32),
        50,
        dtype=np.uint8,
    )

    result = apply_transformation(
        image,
        SPECS[experiment_id],
    )

    np.testing.assert_array_equal(
        result,
        image,
    )


# =========================================
# 6. HISTOGRAM AND ENTROPY
# =========================================

@pytest.mark.parametrize(
    "image, expected_entropy",
    [
        (
            np.zeros(
                (16, 16),
                dtype=np.uint8,
            ),
            0.0,
        ),
        (
            np.array(
                [[0, 255], [0, 255]],
                dtype=np.uint8,
            ),
            1.0,
        ),
        (
            np.arange(
                256,
                dtype=np.uint8,
            ).reshape(16, 16),
            8.0,
        ),
    ],
)
def test_histogram_and_entropy(
    image,
    expected_entropy,
):

    histogram = calculate_histogram(
        image
    )

    assert histogram.shape == (256,)

    assert histogram.sum() == image.size

    assert calculate_entropy(
        image
    ) == pytest.approx(
        expected_entropy
    )

    negative = apply_transformation(
        image,
        SPECS["TR-001"],
    )

    assert calculate_entropy(
        negative
    ) == pytest.approx(
        expected_entropy
    )


def test_image_statistics():

    image = np.array(
        [[0, 255], [0, 255]],
        dtype=np.uint8,
    )

    result = calculate_image_statistics(
        image
    )

    assert len(result) == 20

    assert result["pixel_count"] == 4
    assert result["minimum"] == 0
    assert result["maximum"] == 255

    assert result["mean"] == 127.5
    assert result["median"] == 127.5

    assert result["std"] == 127.5

    assert result["dynamic_range"] == 255

    assert result["unique_intensities"] == 2

    assert result["entropy_bits"] == 1

    assert result[
        "rms_contrast"
    ] == pytest.approx(0.5)

    assert result[
        "zero_pixel_ratio_pct"
    ] == pytest.approx(50)

    assert result[
        "max_pixel_ratio_pct"
    ] == pytest.approx(50)

    assert result["p50"] == result["median"]


# =========================================
# 7. VISUALIZATION METADATA
# =========================================

def test_transformation_titles():

    for spec in TRANSFORMATIONS:

        title = format_transformation_title(
            spec
        )

        assert spec.experiment_id in title
        assert len(title) > len(
            spec.experiment_id
        )

    assert "Gamma = 0.5" in (
        format_transformation_title(
            SPECS["TR-003"]
        )
    )

    assert "P1-P99" in (
        format_transformation_title(
            SPECS["TR-009"]
        )
    )

    assert "Dark foreground" in (
        format_transformation_title(
            SPECS["TR-001"]
        )
    )


# =========================================
# 8. SEGMENTATION INVARIANTS
# =========================================

def test_identity_reproduces_baseline(
    grayscale_image,
):

    baseline = run_baseline(
        grayscale_image
    )

    result = (
        experiment.run_transformation_segmentation(
            grayscale_image,
            SPECS["TR-000"],
        )
    )

    assert result.threshold == baseline.threshold

    assert result.cell_count == baseline.cell_count

    np.testing.assert_array_equal(
        result.binary_mask,
        baseline.binary_mask,
    )

    np.testing.assert_array_equal(
        result.labels,
        baseline.labels,
    )


def test_negative_foreground_polarity():

    image = np.zeros(
        (32, 32),
        dtype=np.uint8,
    )

    image[4:9, 4:9] = 200
    image[20:25, 20:25] = 200

    identity_result = (
        experiment.run_transformation_segmentation(
            image,
            SPECS["TR-000"],
        )
    )

    negative_result = (
        experiment.run_transformation_segmentation(
            image,
            SPECS["TR-001"],
        )
    )

    assert identity_result.cell_count == 2
    assert negative_result.cell_count == 2

    np.testing.assert_array_equal(
        identity_result.binary_mask,
        negative_result.binary_mask,
    )


# =========================================
# 9. SEGMENTATION EVALUATION
# =========================================

def test_segmentation_evaluation():

    image = np.zeros(
        (3, 5),
        dtype=np.uint8,
    )

    image[0, 0] = 200
    image[2, 4] = 200

    reference = np.zeros(
        image.shape,
        dtype=np.uint16,
    )

    reference[0, 0] = 7
    reference[2, 4] = 11
    reference[0, 4] = 15

    result = run_baseline(image)

    metrics = experiment.evaluate_segmentation(
        image=image,
        result=result,
        reference_mask=reference,
        identity_mask=result.binary_mask,
    )

    assert metrics["reference_count"] == 3
    assert metrics["predicted_count"] == 2

    assert metrics["error"] == -1
    assert metrics["absolute_error"] == 1
    assert metrics["squared_error"] == 1

    assert metrics["foreground_pixels"] == 2

    assert metrics["single_pixel_components"] == 2

    assert metrics["components_below_10px"] == 2

    assert metrics["no_overlap_references"] == 1

    assert metrics[
        "single_overlap_references"
    ] == 2

    assert metrics[
        "multiple_overlap_references"
    ] == 0

    assert metrics[
        "mean_reference_coverage_pct"
    ] == pytest.approx(200 / 3)

    assert metrics[
        "mask_difference_pixels"
    ] == 0


# =========================================
# 10. REAL DATA EXPERIMENT REPRODUCIBILITY
# =========================================

def test_development_experiment_reproducibility(
    monkeypatch,
    segmentation,
):

    inventory = pd.read_csv(
        INVENTORY_PATH,
        dtype={"sequence": str},
    )

    selection = pd.read_csv(
        SELECTION_PATH,
        dtype={
            "sequence": str,
            "block_id": str,
        },
        keep_default_na=False,
    )

    references = pd.read_csv(
        REFERENCE_OUTPUT_PATH,
        dtype={"sequence": str},
    )

    development = selection[
        selection["data_group"] == "development"
    ]

    expected_images = set(
        development["filename"]
    )

    expected_frames = set(
        development["frame"]
    )

    accessed_images = []
    accessed_references = []

    original_load = experiment.load_image

    original_read = (
        experiment.read_reference_mask
    )

    def monitored_load(path):

        path = Path(path)

        assert path.parent.name == "01"
        assert path.name in expected_images

        accessed_images.append(
            path.name
        )

        return original_load(path)

    def monitored_reference_read(
        sequence,
        frame,
        data_group,
        expected_shape,
    ):

        assert sequence == "01"
        assert data_group == "development"
        assert frame in expected_frames

        accessed_references.append(frame)

        return original_read(
            sequence=sequence,
            frame=frame,
            data_group=data_group,
            expected_shape=expected_shape,
        )

    monkeypatch.setattr(
        experiment,
        "load_image",
        monitored_load,
    )

    monkeypatch.setattr(
        experiment,
        "read_reference_mask",
        monitored_reference_read,
    )

    generated = (
        experiment.run_development_experiment(
            selection,
            inventory,
            references,
        )
    )

    assert len(generated) == 130

    assert len(accessed_images) == 10

    assert set(accessed_images) == (
        expected_images
    )

    assert len(accessed_references) == 10

    assert set(accessed_references) == (
        expected_frames
    )

    experiment.verify_identity_baseline(
        generated
    )

    comparison_columns = [
        column
        for column in segmentation.columns
        if column != "processing_time_ms"
    ]

    sort_keys = [
        "sequence",
        "frame",
        "experiment_id",
    ]

    actual = (
        generated[comparison_columns]
        .sort_values(sort_keys)
        .reset_index(drop=True)
    )

    expected = (
        segmentation[comparison_columns]
        .sort_values(sort_keys)
        .reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_dtype=False,
        check_exact=False,
        rtol=1e-6,
        atol=1e-6,
    )


# =========================================
# 11. COMBINED ANALYSIS
# =========================================

def test_combined_analysis(
    combined,
):

    assert len(combined) == 130

    assert len(combined.columns) == 47

    assert combined["frame"].nunique() == 10

    assert combined[
        "experiment_id"
    ].nunique() == 13

    assert set(
        combined["data_group"]
    ) == {"development"}

    assert set(
        combined["sequence"]
    ) == {"01"}

    assert not combined.duplicated(
        [
            "sequence",
            "frame",
            "experiment_id",
        ]
    ).any()

    saved = pd.read_csv(
        MERGED_PATH,
        dtype={"sequence": str},
    )

    pd.testing.assert_frame_equal(
        combined.reset_index(drop=True),
        saved.reset_index(drop=True),
        check_dtype=False,
        check_exact=False,
        rtol=1e-6,
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "problem",
    [
        "duplicate",
        "missing",
        "unauthorized",
    ],
)
def test_reject_invalid_analysis_records(
    statistics,
    segmentation,
    problem,
):

    invalid = statistics.copy()

    if problem == "duplicate":

        invalid.iloc[-1] = (
            invalid.iloc[0]
        )

    elif problem == "missing":

        invalid = invalid.iloc[:-1]

    elif problem == "unauthorized":

        invalid.loc[
            invalid.index[0],
            "data_group",
        ] = "test"

        invalid.loc[
            invalid.index[0],
            "sequence",
        ] = "02"

    expected_error = (
        PermissionError
        if problem == "unauthorized"
        else ValueError
    )

    with pytest.raises(expected_error):

        merge_experiment_data(
            invalid,
            segmentation,
        )


def test_reject_metadata_mismatch(
    statistics,
    segmentation,
):

    invalid = statistics.copy()

    invalid.loc[
        invalid.index[0],
        "method",
    ] = "invalid_method"

    with pytest.raises(ValueError):

        merge_experiment_data(
            invalid,
            segmentation,
        )


# =========================================
# 12. SPEARMAN CORRELATION
# =========================================

@pytest.mark.parametrize(
    "x, y, expected",
    [
        (
            [1, 2, 3, 4],
            [10, 20, 30, 40],
            1.0,
        ),
        (
            [1, 2, 3, 4],
            [40, 30, 20, 10],
            -1.0,
        ),
        (
            [1, 2, 3, 4],
            [2, 4, 1, 3],
            0.0,
        ),
        (
            [1, 1, 1, 1],
            [1, 2, 3, 4],
            np.nan,
        ),
        (
            [1, 2],
            [3, 4],
            np.nan,
        ),
    ],
)
def test_spearman_correlation(
    x,
    y,
    expected,
):

    result = spearman_correlation(
        pd.Series(x),
        pd.Series(y),
    )

    if np.isnan(expected):

        assert np.isnan(result)

    else:

        assert result == pytest.approx(
            expected
        )


def test_correlation_reproducibility(
    combined,
):

    result = calculate_correlations(
        combined
    )

    assert len(result) == 102

    assert not result.duplicated(
        [
            "image_feature",
            "segmentation_metric",
        ]
    ).any()

    assert (
        result["valid_frame_count"] == 10
    ).all()

    saved = pd.read_csv(
        CORRELATION_PATH
    )

    pd.testing.assert_frame_equal(
        result,
        saved,
        check_dtype=False,
        check_exact=False,
        rtol=1e-6,
        atol=1e-6,
    )


# =========================================
# 13. ORACLE SELECTION
# =========================================

def test_oracle_reproducibility(
    combined,
):

    oracle = calculate_oracle(
        combined
    )

    summary = summarize_oracle(
        combined,
        oracle,
    )

    assert len(oracle) == 10

    result = summary.iloc[0]

    assert result["baseline_mae"] == (
        pytest.approx(807.2)
    )

    assert result["best_fixed_mae"] == (
        pytest.approx(596.1)
    )

    assert result["oracle_mae"] == (
        pytest.approx(551.0)
    )

    assert result[
        "best_fixed_experiment_ids"
    ] == "TR-009"

    assert result[
        "oracle_gain_over_fixed_pct"
    ] == pytest.approx(
        7.565845,
        abs=1e-6,
    )

    assert (
        result["oracle_mae"]
        <= result["best_fixed_mae"]
        <= result["baseline_mae"]
    )

    tied = oracle.loc[
        oracle["frame"] == 55
    ].iloc[0]

    assert tied["winner_count"] == 2

    assert tied[
        "winning_experiment_ids"
    ] == "TR-004|TR-009"

    saved_oracle = pd.read_csv(
        ORACLE_PATH,
        dtype={"sequence": str},
    )

    saved_summary = pd.read_csv(
        ORACLE_SUMMARY_PATH
    )

    pd.testing.assert_frame_equal(
        oracle,
        saved_oracle,
        check_dtype=False,
    )

    pd.testing.assert_frame_equal(
        summary,
        saved_summary,
        check_dtype=False,
        check_exact=False,
        rtol=1e-6,
        atol=1e-6,
    )
