
import json
from time import perf_counter_ns

import numpy as np
import pandas as pd

from src.dataset import (
    DATASET_PATH,
    PROJECT_ROOT,
    load_image,
)

from src.selection import (
    INVENTORY_PATH,
    OUTPUT_PATH as SELECTION_PATH,
    validate_selection,
)

from src.ground_truth import (
    REFERENCE_OUTPUT_PATH,
    read_reference_mask,
)

from src.baseline import run_baseline

from src.metrics import calculate_count_metrics

from src.filters import (
    FILTERS,
    FilterSpec,
    apply_filter,
)

from src.transformation_experiment import (
    evaluate_segmentation,
)


OUTPUT_DIR = PROJECT_ROOT / "outputs"

RESULTS_PATH = (
    OUTPUT_DIR
    / "filter_segmentation_results.csv"
)

SUMMARY_PATH = (
    OUTPUT_DIR
    / "filter_segmentation_summary.csv"
)

BASELINE_PATH = (
    OUTPUT_DIR
    / "baseline_development_results.csv"
)


EVALUATION_COLUMNS = (
    "reference_count",
    "predicted_count",
    "error",
    "absolute_error",
    "squared_error",
    "foreground_pixels",
    "foreground_ratio_pct",
    "single_pixel_components",
    "components_below_10px",
    "no_overlap_references",
    "single_overlap_references",
    "multiple_overlap_references",
    "mean_reference_coverage_pct",
    "mask_difference_pixels",
)


BASELINE_COMPARISON_COLUMNS = (
    "threshold",
    "reference_count",
    "predicted_count",
    "error",
    "absolute_error",
    "squared_error",
    "foreground_pixels",
    "foreground_ratio_pct",
    "single_pixel_components",
    "components_below_10px",
    "no_overlap_references",
    "single_overlap_references",
    "multiple_overlap_references",
    "mean_reference_coverage_pct",
)


def run_filter_segmentation(
    image: np.ndarray,
    spec: FilterSpec,
):
    """Filter and segment without ground truth."""

    start = perf_counter_ns()

    filtered = apply_filter(
        image,
        spec,
    )

    filtering_end = perf_counter_ns()

    result = run_baseline(
        filtered
    )

    segmentation_end = perf_counter_ns()

    filtering_time_ms = (
        filtering_end - start
    ) / 1_000_000

    segmentation_time_ms = (
        segmentation_end - filtering_end
    ) / 1_000_000

    processing_time_ms = (
        segmentation_end - start
    ) / 1_000_000

    return {
        "result": result,
        "filtering_time_ms": filtering_time_ms,
        "segmentation_time_ms": (
            segmentation_time_ms
        ),
        "processing_time_ms": processing_time_ms,
    }


def validate_development_references(
    development: pd.DataFrame,
    references: pd.DataFrame,
) -> pd.DataFrame:
    """Validate references against the development split."""

    required = {
        "sequence",
        "frame",
        "filename",
        "data_group",
        "reference_count",
        "seed",
    }

    missing = required - set(
        references.columns
    )

    if missing:
        raise ValueError(
            f"Missing reference columns: "
            f"{sorted(missing)}"
        )

    if (
        references["data_group"].eq("test").any()
        or references["sequence"].ne("01").any()
    ):
        raise PermissionError(
            "Unauthorized reference records."
        )

    if not set(
        references["data_group"]
    ).issubset(
        {"development", "validation"}
    ):
        raise ValueError(
            "Unknown reference data group."
        )

    dev_references = references[
        references["data_group"]
        == "development"
    ].copy()

    if len(dev_references) != 10:
        raise ValueError(
            "Expected exactly 10 development references."
        )

    keys = [
        "sequence",
        "frame",
        "filename",
        "data_group",
        "seed",
    ]

    if dev_references.duplicated(keys).any():
        raise ValueError(
            "Duplicate development reference."
        )

    joined = development[keys].merge(
        dev_references[
            keys + ["reference_count"]
        ],
        on=keys,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    if (
        len(joined) != 10
        or not joined["_merge"].eq("both").all()
    ):
        raise ValueError(
            "Development reference selection mismatch."
        )

    counts = joined[
        "reference_count"
    ].to_numpy(dtype=np.float64)

    if (
        not np.isfinite(counts).all()
        or (counts < 0).any()
        or (counts != np.floor(counts)).any()
    ):
        raise ValueError(
            "Invalid development reference counts."
        )

    return dev_references


def run_development_experiment(
    selection: pd.DataFrame,
    inventory: pd.DataFrame,
    references: pd.DataFrame,
) -> pd.DataFrame:
    """Evaluate all filters on development images only."""

    validate_selection(
        selection,
        inventory,
    )

    development = selection[
        selection["data_group"]
        == "development"
    ].sort_values("frame")

    if len(development) != 10:
        raise ValueError(
            "Expected exactly 10 development images."
        )

    if not development["sequence"].eq("01").all():
        raise PermissionError(
            "Development must use sequence 01."
        )

    dev_references = (
        validate_development_references(
            development,
            references,
        )
    )

    reference_counts = (
        dev_references.set_index(
            ["sequence", "frame"]
        )["reference_count"]
        .to_dict()
    )

    records = []

    for row in development.itertuples():

        image = load_image(
            DATASET_PATH
            / row.sequence
            / row.filename
        )

        original = image.copy()

        print(
            f"\n=== {row.filename} ==="
        )

        # Generate every prediction before
        # reading this image's reference mask.

        predictions = {}

        for spec in FILTERS:

            predictions[
                spec.experiment_id
            ] = run_filter_segmentation(
                image,
                spec,
            )

            np.testing.assert_array_equal(
                image,
                original,
            )

        identity_result = (
            predictions["FL-000"]["result"]
        )

        reference_mask = read_reference_mask(
            sequence=row.sequence,
            frame=row.frame,
            data_group=row.data_group,
            expected_shape=image.shape,
        )

        expected_count = int(
            reference_counts[
                (row.sequence, row.frame)
            ]
        )

        for spec in FILTERS:

            prediction = predictions[
                spec.experiment_id
            ]

            result = prediction["result"]

            metrics = evaluate_segmentation(
                image=image,
                result=result,
                reference_mask=reference_mask,
                identity_mask=(
                    identity_result.binary_mask
                ),
            )

            if (
                metrics["reference_count"]
                != expected_count
            ):
                raise RuntimeError(
                    "Reference count mismatch."
                )

            if (
                metrics["predicted_count"]
                != result.cell_count
            ):
                raise RuntimeError(
                    "Predicted count mismatch."
                )

            overlap_total = (
                metrics["no_overlap_references"]
                + metrics["single_overlap_references"]
                + metrics["multiple_overlap_references"]
            )

            if overlap_total != expected_count:
                raise RuntimeError(
                    "Reference overlap inconsistency."
                )

            record = {
                "experiment_id": (
                    spec.experiment_id
                ),

                "method": spec.method,

                "parameters": json.dumps(
                    dict(spec.parameters),
                    sort_keys=True,
                ),

                "sequence": row.sequence,
                "frame": row.frame,
                "filename": row.filename,
                "data_group": row.data_group,
                "seed": row.seed,

                "threshold": float(
                    result.threshold
                ),

                **{
                    column: metrics[column]
                    for column in EVALUATION_COLUMNS
                },

                "small_component_ratio_pct": (
                    100.0
                    * metrics["components_below_10px"]
                    / result.cell_count
                    if result.cell_count > 0
                    else 0.0
                ),

                "filtering_time_ms": (
                    prediction["filtering_time_ms"]
                ),

                "segmentation_time_ms": (
                    prediction["segmentation_time_ms"]
                ),

                "processing_time_ms": (
                    prediction["processing_time_ms"]
                ),
            }

            records.append(record)

            print(
                f"{spec.experiment_id} | "
                f"T={result.threshold:5.1f} | "
                f"GT={expected_count:3d} | "
                f"Pred={result.cell_count:5d} | "
                f"Error={metrics['error']:+6d} | "
                f"Coverage="
                f"{metrics['mean_reference_coverage_pct']:6.2f}% | "
                f"Missing="
                f"{metrics['no_overlap_references']:2d} | "
                f"Time="
                f"{prediction['processing_time_ms']:8.3f} ms"
            )

        np.testing.assert_array_equal(
            image,
            original,
        )

    results = pd.DataFrame(records)

    validate_experiment_results(
        results
    )

    return results


def validate_experiment_results(
    results: pd.DataFrame,
) -> None:
    """Validate experiment completeness and consistency."""

    expected_count = 10 * len(FILTERS)

    if len(results) != expected_count:
        raise ValueError(
            f"Expected {expected_count} "
            f"records, got {len(results)}."
        )

    keys = [
        "sequence",
        "frame",
        "experiment_id",
    ]

    if results.duplicated(keys).any():
        raise ValueError(
            "Duplicate filter experiment records."
        )

    if (
        not results["data_group"]
        .eq("development").all()
        or not results["sequence"]
        .eq("01").all()
    ):
        raise PermissionError(
            "Unauthorized experiment records."
        )

    expected_ids = {
        spec.experiment_id
        for spec in FILTERS
    }

    if set(
        results["experiment_id"]
    ) != expected_ids:
        raise ValueError(
            "Invalid filter configuration set."
        )

    grouped = results.groupby(
        "experiment_id"
    )

    if not grouped.size().eq(10).all():
        raise ValueError(
            "Incomplete configuration records."
        )

    if results["frame"].nunique() != 10:
        raise ValueError(
            "Invalid development frame count."
        )

    if not (
        results.groupby("frame")
        .size()
        .eq(len(FILTERS))
        .all()
    ):
        raise ValueError(
            "Incomplete frame configuration set."
        )

    numeric = results.select_dtypes(
        include=[np.number]
    )

    if not np.isfinite(
        numeric.to_numpy()
    ).all():
        raise ValueError(
            "Non-finite experiment values."
        )

    np.testing.assert_array_equal(
        results["error"],
        (
            results["predicted_count"]
            - results["reference_count"]
        ),
    )

    np.testing.assert_array_equal(
        results["absolute_error"],
        results["error"].abs(),
    )

    np.testing.assert_array_equal(
        results["squared_error"],
        results["error"] ** 2,
    )

    overlap_sum = (
        results["no_overlap_references"]
        + results["single_overlap_references"]
        + results["multiple_overlap_references"]
    )

    np.testing.assert_array_equal(
        overlap_sum,
        results["reference_count"],
    )

    if (
        results["predicted_count"] < 0
    ).any():
        raise ValueError(
            "Negative predicted count."
        )

    if (
        results["single_pixel_components"]
        > results["components_below_10px"]
    ).any():
        raise ValueError(
            "Invalid component statistics."
        )

    if (
        results["components_below_10px"]
        > results["predicted_count"]
    ).any():
        raise ValueError(
            "Invalid small component count."
        )

    for column in (
        "foreground_ratio_pct",
        "small_component_ratio_pct",
        "mean_reference_coverage_pct",
    ):

        if not results[column].between(
            0,
            100,
        ).all():
            raise ValueError(
                f"Invalid percentage: {column}"
            )

    timing_columns = [
        "filtering_time_ms",
        "segmentation_time_ms",
        "processing_time_ms",
    ]

    if (
        results[timing_columns] < 0
    ).any().any():
        raise ValueError(
            "Invalid processing time."
        )

    np.testing.assert_allclose(
        results["processing_time_ms"],
        (
            results["filtering_time_ms"]
            + results["segmentation_time_ms"]
        ),
        atol=1e-6,
        rtol=1e-6,
    )

    print(
        "\nExperiment result validation: PASS"
    )


def verify_identity_baseline(
    results: pd.DataFrame,
    baseline: pd.DataFrame,
) -> None:
    """Verify identity results against committed baseline."""

    identity = results[
        results["experiment_id"]
        == "FL-000"
    ].copy()

    keys = [
        "sequence",
        "frame",
        "filename",
    ]

    if (
        len(identity) != 10
        or len(baseline) != 10
    ):
        raise ValueError(
            "Incomplete baseline comparison."
        )

    actual = identity.sort_values(
        keys
    ).reset_index(drop=True)

    expected = baseline.sort_values(
        keys
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        actual[keys],
        expected[keys],
        check_dtype=False,
    )

    for column in (
        BASELINE_COMPARISON_COLUMNS
    ):

        np.testing.assert_allclose(
            actual[column].to_numpy(
                dtype=np.float64
            ),
            expected[column].to_numpy(
                dtype=np.float64
            ),
            rtol=1e-6,
            atol=1e-6,
            err_msg=(
                f"Baseline mismatch: {column}"
            ),
        )

    np.testing.assert_array_equal(
        identity["mask_difference_pixels"],
        np.zeros(
            len(identity),
            dtype=np.int64,
        ),
    )

    print(
        "Identity baseline reproduction: PASS"
    )


def summarize_experiment(
    results: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate segmentation performance by filter."""

    records = []

    for spec in FILTERS:

        group = results[
            results["experiment_id"]
            == spec.experiment_id
        ]

        if len(group) != 10:
            raise ValueError(
                "Incomplete experiment group."
            )

        count_metrics = (
            calculate_count_metrics(
                group["reference_count"]
                .to_numpy(),

                group["predicted_count"]
                .to_numpy(),
            )
        )

        total_components = int(
            group["predicted_count"].sum()
        )

        total_small_components = int(
            group["components_below_10px"]
            .sum()
        )

        total_reference_count = int(
            group["reference_count"].sum()
        )

        total_no_overlap = int(
            group["no_overlap_references"]
            .sum()
        )

        records.append(
            {
                "experiment_id": (
                    spec.experiment_id
                ),

                "method": spec.method,

                "parameters": json.dumps(
                    dict(spec.parameters),
                    sort_keys=True,
                ),

                "data_group": "development",

                **count_metrics,

                "mean_threshold": float(
                    group["threshold"].mean()
                ),

                "zero_threshold_count": int(
                    group["threshold"].eq(0).sum()
                ),

                "mean_foreground_ratio_pct": float(
                    group["foreground_ratio_pct"]
                    .mean()
                ),

                "total_single_pixel_components": int(
                    group["single_pixel_components"]
                    .sum()
                ),

                "total_components_below_10px": (
                    total_small_components
                ),

                "total_small_component_ratio_pct": (
                    100.0
                    * total_small_components
                    / total_components
                    if total_components > 0
                    else 0.0
                ),

                "total_no_overlap_references": (
                    total_no_overlap
                ),

                "no_overlap_reference_ratio_pct": (
                    100.0
                    * total_no_overlap
                    / total_reference_count
                    if total_reference_count > 0
                    else 0.0
                ),

                "total_single_overlap_references": int(
                    group["single_overlap_references"]
                    .sum()
                ),

                "total_multiple_overlap_references": int(
                    group["multiple_overlap_references"]
                    .sum()
                ),

                "mean_reference_coverage_pct": float(
                    group["mean_reference_coverage_pct"]
                    .mean()
                ),

                "mean_filtering_time_ms": float(
                    group["filtering_time_ms"]
                    .mean()
                ),

                "mean_segmentation_time_ms": float(
                    group["segmentation_time_ms"]
                    .mean()
                ),

                "mean_processing_time_ms": float(
                    group["processing_time_ms"]
                    .mean()
                ),

                "median_processing_time_ms": float(
                    group["processing_time_ms"]
                    .median()
                ),
            }
        )

    summary = pd.DataFrame(records)

    baseline_mae = float(
        summary.loc[
            summary["experiment_id"] == "FL-000",
            "mae",
        ].iloc[0]
    )

    if baseline_mae > 0:

        summary[
            "baseline_mae_reduction_pct"
        ] = (
            100.0
            * (1.0 - summary["mae"] / baseline_mae)
        )

    else:

        summary[
            "baseline_mae_reduction_pct"
        ] = np.nan

    return summary


def main():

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

    baseline = pd.read_csv(
        BASELINE_PATH,
        dtype={"sequence": str},
    )

    print(
        "=== FILTER SEGMENTATION EXPERIMENT ==="
    )

    print(
        "Filter configurations:",
        len(FILTERS),
    )

    print("Intensity transformation: None")
    print("Threshold method: Otsu")
    print("Connectivity: 8")
    print("Morphology: None")
    print("Area filtering: None")

    results = run_development_experiment(
        selection,
        inventory,
        references,
    )

    verify_identity_baseline(
        results,
        baseline,
    )

    summary = summarize_experiment(
        results
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        RESULTS_PATH,
        index=False,
        float_format="%.6f",
    )

    summary.to_csv(
        SUMMARY_PATH,
        index=False,
        float_format="%.6f",
    )

    columns = [
        "experiment_id",
        "method",
        "mae",
        "rmse",
        "bias",
        "exact_count_accuracy_pct",
        "total_predicted_count",
        "total_components_below_10px",
        "total_no_overlap_references",
        "mean_reference_coverage_pct",
        "baseline_mae_reduction_pct",
        "mean_processing_time_ms",
    ]

    ranked = summary.sort_values(
        ["mae", "experiment_id"]
    )

    print(
        "\n=== SEGMENTATION SUMMARY ==="
    )

    print(
        ranked[columns]
        .round(4)
        .to_string(index=False)
    )

    print(
        "\n=== COUNT ERROR DIAGNOSTICS ==="
    )

    print(
        ranked[
            [
                "experiment_id",
                "mean_threshold",
                "zero_threshold_count",
                "overcounted_images",
                "undercounted_images",
                "exact_matches",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    print("\n=== OUTPUTS ===")

    print(RESULTS_PATH)
    print(SUMMARY_PATH)

    print("\n=== SUMMARY ===")

    print("Development images: 10")

    print(
        "Filter configurations:",
        len(FILTERS),
    )

    print(
        "Segmentation experiments:",
        len(results),
    )

    print(
        "Summary records:",
        len(summary),
    )

    print("Validation images processed: 0")
    print("Test images processed: 0")
    print("Test reference access: Not used")
    print("Original images preserved: PASS")

    print(
        "\nFilter segmentation experiment: PASS"
    )


if __name__ == "__main__":
    main()
