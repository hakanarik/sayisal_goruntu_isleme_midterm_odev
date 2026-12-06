
import argparse
from dataclasses import dataclass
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

from src.transformations import (
    TRANSFORMATIONS,
    TransformationSpec,
    apply_transformation,
)

from src.filters import (
    FILTERS,
    FilterSpec,
    apply_filter,
)

from src.baseline import run_baseline
from src.metrics import calculate_count_metrics

from src.transformation_experiment import (
    evaluate_segmentation,
)

from src.filter_experiment import (
    EVALUATION_COLUMNS,
    validate_development_references,
)


OUTPUT_DIR = PROJECT_ROOT / "outputs"

RESULTS_PATH = (
    OUTPUT_DIR / "filter_order_results.csv"
)

SUMMARY_PATH = (
    OUTPUT_DIR / "filter_order_summary.csv"
)

REGISTRY_PATH = (
    OUTPUT_DIR / "filter_order_registry.csv"
)

PAIRED_PATH = (
    OUTPUT_DIR / "filter_order_paired_results.csv"
)


@dataclass(frozen=True)
class PipelineSpec:
    experiment_id: str
    transformation: TransformationSpec
    filter_spec: FilterSpec
    order: str


def build_registry():

    registry = []

    for transformation in TRANSFORMATIONS:

        for filter_spec in FILTERS:

            transformation_identity = (
                transformation.experiment_id
                == "TR-000"
            )

            filter_identity = (
                filter_spec.experiment_id
                == "FL-000"
            )

            if transformation_identity or filter_identity:
                orders = ("CONTROL",)
            else:
                orders = ("TF", "FT")

            for order in orders:

                registry.append(
                    PipelineSpec(
                        experiment_id=(
                            f"MX-"
                            f"{transformation.experiment_id}-"
                            f"{filter_spec.experiment_id}-"
                            f"{order}"
                        ),
                        transformation=transformation,
                        filter_spec=filter_spec,
                        order=order,
                    )
                )

    if len(registry) != 388:
        raise RuntimeError(
            "Expected 388 pipeline configurations."
        )

    ids = [
        spec.experiment_id
        for spec in registry
    ]

    if len(set(ids)) != len(ids):
        raise RuntimeError(
            "Duplicate pipeline IDs."
        )

    return tuple(registry)


PIPELINES = build_registry()


def run_pipeline(
    image: np.ndarray,
    spec: PipelineSpec,
):

    start = perf_counter_ns()

    if spec.order in ("TF", "CONTROL"):

        transformed = apply_transformation(
            image,
            spec.transformation,
        )

        processed = apply_filter(
            transformed,
            spec.filter_spec,
        )

    elif spec.order == "FT":

        filtered = apply_filter(
            image,
            spec.filter_spec,
        )

        processed = apply_transformation(
            filtered,
            spec.transformation,
        )

    else:
        raise ValueError(
            f"Unknown order: {spec.order}"
        )

    # Normalize foreground polarity before segmentation.
    # Negative images have dark foreground.

    if spec.transformation.method == "negative":

        segmentation_input = (
            255 - processed
        ).astype(np.uint8)

    else:
        segmentation_input = processed

    preprocessing_end = perf_counter_ns()

    result = run_baseline(
        segmentation_input
    )

    end = perf_counter_ns()

    return {
        "result": result,

        "preprocessing_time_ms": (
            preprocessing_end - start
        ) / 1_000_000,

        "segmentation_time_ms": (
            end - preprocessing_end
        ) / 1_000_000,

        "processing_time_ms": (
            end - start
        ) / 1_000_000,
    }


def registry_dataframe():

    return pd.DataFrame(
        [
            {
                "experiment_id": spec.experiment_id,

                "transformation_id": (
                    spec.transformation.experiment_id
                ),

                "transformation_method": (
                    spec.transformation.method
                ),

                "filter_id": (
                    spec.filter_spec.experiment_id
                ),

                "filter_method": (
                    spec.filter_spec.method
                ),

                "order": spec.order,
            }
            for spec in PIPELINES
        ]
    )


def run_experiments(
    selection,
    inventory,
    references,
    smoke=False,
):

    validate_selection(
        selection,
        inventory,
    )

    development = (
        selection[
            selection["data_group"]
            == "development"
        ]
        .sort_values("frame")
    )

    if len(development) != 10:
        raise ValueError(
            "Expected 10 development images."
        )

    if not development["sequence"].eq("01").all():
        raise PermissionError(
            "Unauthorized sequence."
        )

    dev_references = (
        validate_development_references(
            development,
            references,
        )
    )

    reference_counts = (
        dev_references
        .set_index(["sequence", "frame"])
        ["reference_count"]
        .to_dict()
    )

    if smoke:
        development = development.head(1)

    records = []

    for row in development.itertuples():

        print(
            f"\n=== {row.filename} ===",
            flush=True,
        )

        image = load_image(
            DATASET_PATH
            / row.sequence
            / row.filename
        )

        original = image.copy()

        predictions = {}

        # Produce all predictions before reading
        # the ground truth mask for this image.

        for index, spec in enumerate(
            PIPELINES,
            start=1,
        ):

            predictions[spec.experiment_id] = (
                run_pipeline(image, spec)
            )

            np.testing.assert_array_equal(
                image,
                original,
            )

            if index % 50 == 0 or index == len(PIPELINES):

                print(
                    f"Predictions: "
                    f"{index}/{len(PIPELINES)}",
                    flush=True,
                )

        identity_id = (
            "MX-TR-000-FL-000-CONTROL"
        )

        identity_mask = (
            predictions[identity_id]
            ["result"].binary_mask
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

        for spec in PIPELINES:

            prediction = predictions.pop(
                spec.experiment_id
            )

            result = prediction["result"]

            metrics = evaluate_segmentation(
                image=image,
                result=result,
                reference_mask=reference_mask,
                identity_mask=identity_mask,
            )

            if metrics["reference_count"] != expected_count:
                raise RuntimeError(
                    "Reference count mismatch."
                )

            records.append(
                {
                    "experiment_id": (
                        spec.experiment_id
                    ),

                    "transformation_id": (
                        spec.transformation.experiment_id
                    ),

                    "filter_id": (
                        spec.filter_spec.experiment_id
                    ),

                    "order": spec.order,

                    "sequence": row.sequence,
                    "frame": row.frame,
                    "filename": row.filename,
                    "data_group": row.data_group,
                    "seed": row.seed,

                    "threshold_bright": float(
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

                    "preprocessing_time_ms": (
                        prediction["preprocessing_time_ms"]
                    ),

                    "segmentation_time_ms": (
                        prediction["segmentation_time_ms"]
                    ),

                    "processing_time_ms": (
                        prediction["processing_time_ms"]
                    ),
                }
            )

        print(
            f"Evaluations: {len(PIPELINES)}",
            flush=True,
        )

    results = pd.DataFrame(records)

    validate_results(
        results,
        expected_images=len(development),
    )

    return results


def validate_results(
    results,
    expected_images,
):

    assert len(results) == (
        expected_images * len(PIPELINES)
    )

    assert not results.duplicated(
        [
            "sequence",
            "frame",
            "experiment_id",
        ]
    ).any()

    assert results["sequence"].eq("01").all()

    assert results["data_group"].eq(
        "development"
    ).all()

    assert set(results["experiment_id"]) == {
        spec.experiment_id
        for spec in PIPELINES
    }

    assert (
        results.groupby("experiment_id")
        .size()
        .eq(expected_images)
        .all()
    )

    numeric = results.select_dtypes(
        include=[np.number]
    )

    assert np.isfinite(
        numeric.to_numpy()
    ).all()

    np.testing.assert_array_equal(
        results["error"],
        results["predicted_count"]
        - results["reference_count"],
    )

    np.testing.assert_array_equal(
        results["absolute_error"],
        results["error"].abs(),
    )

    np.testing.assert_array_equal(
        results["squared_error"],
        results["error"] ** 2,
    )

    np.testing.assert_array_equal(
        results["reference_count"],
        results["no_overlap_references"]
        + results["single_overlap_references"]
        + results["multiple_overlap_references"],
    )

    np.testing.assert_allclose(
        results["processing_time_ms"],
        results["preprocessing_time_ms"]
        + results["segmentation_time_ms"],
        atol=1e-6,
        rtol=1e-6,
    )

    print(
        "\nExperiment result validation: PASS"
    )


def verify_controls(results):

    filter_results = pd.read_csv(
        OUTPUT_DIR
        / "filter_segmentation_results.csv",
        dtype={"sequence": str},
    )

    transformation_results = pd.read_csv(
        OUTPUT_DIR
        / "transformation_segmentation_results.csv",
        dtype={"sequence": str},
    )

    frames = set(results["frame"])

    controls = [
        (
            results[
                results["transformation_id"]
                == "TR-000"
            ],
            filter_results,
            "filter_id",
            "Filter",
        ),
        (
            results[
                results["filter_id"]
                == "FL-000"
            ],
            transformation_results,
            "transformation_id",
            "Transformation",
        ),
    ]

    for actual, expected, id_column, name in controls:

        keys = [
            "sequence",
            "frame",
            id_column,
        ]

        actual = (
            actual.sort_values(keys)
            .reset_index(drop=True)
        )

        expected = (
            expected[
                expected["frame"].isin(frames)
            ]
            .rename(
                columns={
                    "experiment_id": id_column
                }
            )
            .sort_values(keys)
            .reset_index(drop=True)
        )

        pd.testing.assert_frame_equal(
            actual[keys],
            expected[keys],
            check_dtype=False,
        )

        for column in EVALUATION_COLUMNS:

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
                    f"{name} control mismatch: "
                    f"{column}"
                ),
            )

        # All controls except negative transformation
        # must also reproduce the original threshold.
        comparable = (
            actual["transformation_id"] != "TR-001"
        )

        np.testing.assert_allclose(
            actual.loc[
                comparable, "threshold_bright"
            ],
            expected.loc[
                comparable, "threshold"
            ],
        )

        print(
            f"{name} control reproduction: PASS"
        )


def summarize_results(results):

    records = []

    for experiment_id, group in results.groupby(
        "experiment_id",
        sort=False,
    ):

        first = group.iloc[0]

        metrics = calculate_count_metrics(
            group["reference_count"].to_numpy(),
            group["predicted_count"].to_numpy(),
        )

        records.append(
            {
                "experiment_id": experiment_id,

                "transformation_id": (
                    first["transformation_id"]
                ),

                "filter_id": first["filter_id"],
                "order": first["order"],

                **metrics,

                "mean_threshold_bright": (
                    group["threshold_bright"].mean()
                ),

                "mean_foreground_ratio_pct": (
                    group["foreground_ratio_pct"].mean()
                ),

                "total_no_overlap_references": (
                    group["no_overlap_references"].sum()
                ),

                "total_single_overlap_references": (
                    group["single_overlap_references"].sum()
                ),

                "total_multiple_overlap_references": (
                    group["multiple_overlap_references"].sum()
                ),

                "mean_reference_coverage_pct": (
                    group["mean_reference_coverage_pct"].mean()
                ),

                "total_components_below_10px": (
                    group["components_below_10px"].sum()
                ),

                "mean_preprocessing_time_ms": (
                    group["preprocessing_time_ms"].mean()
                ),

                "mean_segmentation_time_ms": (
                    group["segmentation_time_ms"].mean()
                ),

                "mean_processing_time_ms": (
                    group["processing_time_ms"].mean()
                ),
            }
        )

    return pd.DataFrame(records)


def compare_orders(results):

    keys = [
        "sequence",
        "frame",
        "transformation_id",
        "filter_id",
    ]

    metrics = [
        "absolute_error",
        "no_overlap_references",
        "mean_reference_coverage_pct",
        "processing_time_ms",
    ]

    tf = results.loc[
        results["order"] == "TF",
        keys + metrics,
    ]

    ft = results.loc[
        results["order"] == "FT",
        keys + metrics,
    ]

    paired = tf.merge(
        ft,
        on=keys,
        suffixes=("_tf", "_ft"),
        validate="one_to_one",
    )

    expected = (
        results["frame"].nunique()
        * 180
    )

    assert len(paired) == expected

    paired["error_difference_tf_minus_ft"] = (
        paired["absolute_error_tf"]
        - paired["absolute_error_ft"]
    )

    paired["coverage_difference_tf_minus_ft"] = (
        paired["mean_reference_coverage_pct_tf"]
        - paired["mean_reference_coverage_pct_ft"]
    )

    paired["count_error_winner"] = np.select(
        [
            paired["error_difference_tf_minus_ft"] < 0,
            paired["error_difference_tf_minus_ft"] > 0,
        ],
        ["TF", "FT"],
        default="TIE",
    )

    return paired


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run the first development image only.",
    )

    args = parser.parse_args()

    registry = registry_dataframe()

    print("=== PIPELINE REGISTRY ===")
    print("Configurations:", len(registry))
    print(registry.groupby("order").size())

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

    results = run_experiments(
        selection,
        inventory,
        references,
        smoke=args.smoke,
    )

    verify_controls(results)

    summary = summarize_results(results)

    paired = compare_orders(results)

    print("\n=== TOP 20 BY COUNT MAE ===")

    columns = [
        "transformation_id",
        "filter_id",
        "order",
        "mae",
        "rmse",
        "bias",
        "exact_count_accuracy_pct",
        "total_no_overlap_references",
        "mean_reference_coverage_pct",
        "mean_processing_time_ms",
    ]

    print(
        summary.sort_values(
            ["mae", "rmse", "experiment_id"]
        )[columns]
        .head(20)
        .round(4)
        .to_string(index=False)
    )

    print("\n=== ORDER COMPARISON ===")

    print(
        paired["count_error_winner"]
        .value_counts()
        .to_string()
    )

    print("\n=== SUMMARY ===")
    print("Images:", results["frame"].nunique())
    print("Configurations:", len(registry))
    print("Experiments:", len(results))
    print("Summary records:", len(summary))
    print("Paired comparisons:", len(paired))
    print("Validation images processed: 0")
    print("Test images processed: 0")

    if args.smoke:

        print("CSV outputs: Not written")
        print("Smoke experiment: PASS")

        return

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for dataframe, path in [
        (registry, REGISTRY_PATH),
        (results, RESULTS_PATH),
        (summary, SUMMARY_PATH),
        (paired, PAIRED_PATH),
    ]:

        dataframe.to_csv(
            path,
            index=False,
            float_format="%.6f",
        )

        print(path)

    print("\nFilter order experiment: PASS")


if __name__ == "__main__":
    main()
