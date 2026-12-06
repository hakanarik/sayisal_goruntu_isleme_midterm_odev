
import json

from time import perf_counter

import cv2
import numpy as np
import pandas as pd

from src.dataset import (
    DATASET_PATH,
    PROJECT_ROOT,
    load_image,
)

from src.baseline import (
    BaselineResult,
    run_baseline,
    count_connected_components,
)

from src.baseline_diagnostics import (
    analyze_reference_overlap,
)

from src.baseline_experiment import (
    RESULTS_PATH as BASELINE_RESULTS_PATH,
)

from src.ground_truth import (
    REFERENCE_OUTPUT_PATH,
    read_reference_mask,
    count_reference_cells,
)

from src.metrics import (
    calculate_count_metrics,
)

from src.selection import (
    INVENTORY_PATH,
    OUTPUT_PATH as SELECTION_PATH,
    validate_selection,
)

from src.reference_statistics import (
    validate_references,
)

from src.transformations import (
    TRANSFORMATIONS,
    TransformationSpec,
    apply_transformation,
)


RESULTS_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "transformation_segmentation_results.csv"
)

SUMMARY_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "transformation_segmentation_summary.csv"
)

KEYS = [
    "sequence",
    "frame",
    "filename",
    "data_group",
]


def run_transformation_segmentation(
    image: np.ndarray,
    spec: TransformationSpec,
) -> BaselineResult:
    """Transform and segment without ground truth."""

    transformed = apply_transformation(
        image,
        spec,
    )

    if spec.foreground_bright:
        return run_baseline(transformed)

    threshold, binary_mask = cv2.threshold(
        transformed,
        0,
        255,
        cv2.THRESH_BINARY_INV
        | cv2.THRESH_OTSU,
    )

    cell_count, labels = (
        count_connected_components(
            binary_mask
        )
    )

    return BaselineResult(
        threshold=float(threshold),
        binary_mask=binary_mask,
        labels=labels,
        cell_count=cell_count,
    )


def evaluate_segmentation(
    image: np.ndarray,
    result: BaselineResult,
    reference_mask: np.ndarray,
    identity_mask: np.ndarray,
) -> dict:
    """Evaluate a completed segmentation."""

    reference_count = count_reference_cells(
        reference_mask
    )

    predicted_count = result.cell_count

    error = predicted_count - reference_count

    foreground_pixels = int(
        np.count_nonzero(
            result.binary_mask
        )
    )

    areas = np.bincount(
        result.labels.ravel()
    )[1:]

    if len(areas) != predicted_count:
        raise RuntimeError(
            "Component count mismatch."
        )

    if int(areas.sum()) != foreground_pixels:
        raise RuntimeError(
            "Foreground pixel count mismatch."
        )

    overlap = analyze_reference_overlap(
        result.labels,
        reference_mask,
    )

    overlap_counts = overlap[
        "overlapping_components"
    ]

    no_overlap = int(
        (overlap_counts == 0).sum()
    )

    single_overlap = int(
        (overlap_counts == 1).sum()
    )

    multiple_overlap = int(
        (overlap_counts > 1).sum()
    )

    if (
        no_overlap
        + single_overlap
        + multiple_overlap
        != reference_count
    ):
        raise RuntimeError(
            "Reference overlap mismatch."
        )

    small_components = int(
        (areas < 10).sum()
    )

    single_pixel_components = int(
        (areas == 1).sum()
    )

    mask_difference_pixels = int(
        np.count_nonzero(
            result.binary_mask != identity_mask
        )
    )

    return {
        "threshold": result.threshold,

        "reference_count": reference_count,
        "predicted_count": predicted_count,

        "error": error,
        "absolute_error": abs(error),
        "squared_error": error ** 2,

        "foreground_pixels": foreground_pixels,

        "foreground_ratio_pct": (
            100.0
            * foreground_pixels
            / image.size
        ),

        "single_pixel_components": (
            single_pixel_components
        ),

        "components_below_10px": (
            small_components
        ),

        "small_component_ratio_pct": (
            100.0
            * small_components
            / predicted_count
            if predicted_count > 0
            else 0.0
        ),

        "no_overlap_references": no_overlap,

        "single_overlap_references": (
            single_overlap
        ),

        "multiple_overlap_references": (
            multiple_overlap
        ),

        "mean_reference_coverage_pct": (
            float(
                overlap[
                    "reference_coverage_pct"
                ].mean()
            )
            if reference_count > 0
            else np.nan
        ),

        "mask_difference_pixels": (
            mask_difference_pixels
        ),

        "mask_difference_pct": (
            100.0
            * mask_difference_pixels
            / image.size
        ),
    }


def run_development_experiment(
    selection: pd.DataFrame,
    inventory: pd.DataFrame,
    references: pd.DataFrame,
) -> pd.DataFrame:
    """Run controlled transformation experiments."""

    validate_selection(
        selection,
        inventory,
    )

    validate_references(
        references,
        selection,
    )

    development = selection[
        selection["data_group"]
        == "development"
    ].sort_values("frame")

    if len(development) != 10:
        raise ValueError(
            "Expected 10 development images."
        )

    reference_rows = references[
        references["data_group"]
        == "development"
    ]

    experiment_rows = development.merge(
        reference_rows[
            KEYS + ["reference_count"]
        ],
        on=KEYS,
        how="left",
        validate="one_to_one",
    )

    if experiment_rows[
        "reference_count"
    ].isna().any():
        raise ValueError(
            "Missing reference counts."
        )

    identity_specs = [
        spec
        for spec in TRANSFORMATIONS
        if spec.experiment_id == "TR-000"
        and spec.method == "identity"
    ]

    if len(identity_specs) != 1:
        raise RuntimeError(
            "Identity configuration missing."
        )

    records = []

    for row in experiment_rows.itertuples():

        if (
            row.sequence != "01"
            or row.data_group != "development"
        ):
            raise PermissionError(
                "Only development images permitted."
            )

        image = load_image(
            DATASET_PATH
            / row.sequence
            / row.filename
        )

        original = image.copy()

        predictions = {}

        # Prediction phase:
        # no reference masks are read here.

        for spec in TRANSFORMATIONS:

            started = perf_counter()

            result = (
                run_transformation_segmentation(
                    image,
                    spec,
                )
            )

            elapsed_ms = (
                perf_counter() - started
            ) * 1000.0

            predictions[
                spec.experiment_id
            ] = (
                result,
                elapsed_ms,
            )

        np.testing.assert_array_equal(
            image,
            original,
        )

        identity_result = predictions[
            "TR-000"
        ][0]

        # Evaluation phase:
        # references are read after all predictions.

        reference_mask = read_reference_mask(
            sequence=row.sequence,
            frame=int(row.frame),
            data_group=row.data_group,
            expected_shape=image.shape,
        )

        reference_count = (
            count_reference_cells(
                reference_mask
            )
        )

        if reference_count != row.reference_count:
            raise RuntimeError(
                f"Reference count changed: "
                f"{row.filename}"
            )

        print(f"\n=== {row.filename} ===")

        for spec in TRANSFORMATIONS:

            result, elapsed_ms = predictions[
                spec.experiment_id
            ]

            evaluation = evaluate_segmentation(
                image=image,
                result=result,
                reference_mask=reference_mask,
                identity_mask=(
                    identity_result.binary_mask
                ),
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

                    "foreground_polarity": (
                        "bright"
                        if spec.foreground_bright
                        else "dark"
                    ),

                    "sequence": row.sequence,
                    "frame": row.frame,
                    "filename": row.filename,
                    "data_group": row.data_group,
                    "seed": row.seed,

                    **evaluation,

                    "processing_time_ms": (
                        elapsed_ms
                    ),
                }
            )

            print(
                f"{spec.experiment_id} | "
                f"T={result.threshold:3.0f} | "
                f"GT={reference_count:2d} | "
                f"Pred={result.cell_count:5d} | "
                f"Error={evaluation['error']:+6d} | "
                f"Coverage="
                f"{evaluation['mean_reference_coverage_pct']:6.2f}%"
            )

        del predictions

    results = pd.DataFrame(records)

    expected_count = (
        len(development)
        * len(TRANSFORMATIONS)
    )

    if len(results) != expected_count:
        raise RuntimeError(
            "Unexpected experiment record count."
        )

    if results.duplicated(
        [
            "sequence",
            "frame",
            "experiment_id",
        ]
    ).any():
        raise RuntimeError(
            "Duplicate experiment records."
        )

    return results


def verify_identity_baseline(
    results: pd.DataFrame,
) -> None:
    """Verify that identity reproduces BASELINE-001."""

    baseline = pd.read_csv(
        BASELINE_RESULTS_PATH,
        dtype={"sequence": str},
    )

    identity = results[
        results["experiment_id"] == "TR-000"
    ]

    comparison_columns = KEYS + [
        "seed",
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
    ]

    expected = (
        baseline[comparison_columns]
        .sort_values(KEYS)
        .reset_index(drop=True)
    )

    actual = (
        identity[comparison_columns]
        .sort_values(KEYS)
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

    if not (
        identity[
            "mask_difference_pixels"
        ] == 0
    ).all():
        raise RuntimeError(
            "Identity mask comparison failed."
        )

    print(
        "\nIdentity baseline reproduction: PASS"
    )


def summarize_experiment(
    results: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate performance by configuration."""

    records = []

    for spec in TRANSFORMATIONS:

        group = results[
            results["experiment_id"]
            == spec.experiment_id
        ].sort_values("frame")

        if len(group) != 10:
            raise RuntimeError(
                f"Incomplete results: "
                f"{spec.experiment_id}"
            )

        metrics = calculate_count_metrics(
            group[
                "reference_count"
            ].to_numpy(),

            group[
                "predicted_count"
            ].to_numpy(),
        )

        total_predicted = int(
            group["predicted_count"].sum()
        )

        total_small = int(
            group[
                "components_below_10px"
            ].sum()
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

                **metrics,

                "mean_threshold": float(
                    group["threshold"].mean()
                ),

                "mean_foreground_ratio_pct": float(
                    group[
                        "foreground_ratio_pct"
                    ].mean()
                ),

                "total_single_pixel_components": int(
                    group[
                        "single_pixel_components"
                    ].sum()
                ),

                "total_components_below_10px": (
                    total_small
                ),

                "small_component_ratio_pct": (
                    100.0
                    * total_small
                    / total_predicted
                    if total_predicted > 0
                    else 0.0
                ),

                "total_no_overlap_references": int(
                    group[
                        "no_overlap_references"
                    ].sum()
                ),

                "total_single_overlap_references": int(
                    group[
                        "single_overlap_references"
                    ].sum()
                ),

                "total_multiple_overlap_references": int(
                    group[
                        "multiple_overlap_references"
                    ].sum()
                ),

                "mean_reference_coverage_pct": float(
                    group[
                        "mean_reference_coverage_pct"
                    ].mean()
                ),

                "identical_mask_images": int(
                    (
                        group[
                            "mask_difference_pixels"
                        ] == 0
                    ).sum()
                ),

                "mean_mask_difference_pct": float(
                    group[
                        "mask_difference_pct"
                    ].mean()
                ),

                "mean_processing_time_ms": float(
                    group[
                        "processing_time_ms"
                    ].mean()
                ),

                "median_processing_time_ms": float(
                    group[
                        "processing_time_ms"
                    ].median()
                ),
            }
        )

    summary = pd.DataFrame(records)

    baseline_mae = float(
        summary.loc[
            summary["experiment_id"] == "TR-000",
            "mae",
        ].iloc[0]
    )

    summary[
        "mae_reduction_vs_baseline_pct"
    ] = (
        100.0
        * (baseline_mae - summary["mae"])
        / baseline_mae
        if baseline_mae > 0
        else np.nan
    )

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

    print(
        "=== TRANSFORMATION SEGMENTATION EXPERIMENT ==="
    )

    print("Data group: development")
    print("Threshold method: Otsu")
    print("Connectivity: 8")
    print("Filtering: None")
    print("Morphology: None")
    print("Area filtering: None")

    results = run_development_experiment(
        selection,
        inventory,
        references,
    )

    verify_identity_baseline(
        results
    )

    summary = summarize_experiment(
        results
    )

    if not (
        summary["total_reference_count"] == 222
    ).all():
        raise RuntimeError(
            "Reference observations mismatch."
        )

    RESULTS_PATH.parent.mkdir(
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

    print("\n=== PERFORMANCE SUMMARY ===")

    columns = [
        "experiment_id",
        "method",
        "mae",
        "rmse",
        "bias",
        "exact_count_accuracy_pct",
        "total_predicted_count",
        "small_component_ratio_pct",
        "total_no_overlap_references",
        "mean_reference_coverage_pct",
        "mae_reduction_vs_baseline_pct",
    ]

    print(
        summary[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n=== NEGATIVE CONTROL ===")

    negative_results = results[
        results["experiment_id"] == "TR-001"
    ]

    print(
        negative_results[
            [
                "filename",
                "threshold",
                "predicted_count",
                "mask_difference_pixels",
                "mask_difference_pct",
            ]
        ].to_string(index=False)
    )

    print("\n=== OUTPUTS ===")

    print(RESULTS_PATH)
    print(SUMMARY_PATH)

    print("\n=== SUMMARY ===")

    print(
        "Development images:",
        results["frame"].nunique(),
    )

    print(
        "Configurations:",
        len(TRANSFORMATIONS),
    )

    print("Experiment records:", len(results))

    print("Summary records:", len(summary))

    print("Validation images processed: 0")
    print("Test images processed: 0")

    print(
        "Identity baseline reproduction: PASS"
    )

    print(
        "Original images preserved: PASS"
    )

    print(
        "\nTransformation segmentation experiment: PASS"
    )


if __name__ == "__main__":
    main()
