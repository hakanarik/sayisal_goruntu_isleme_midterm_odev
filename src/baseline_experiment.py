
from time import perf_counter

import numpy as np
import pandas as pd

from src.dataset import (
    DATASET_PATH,
    PROJECT_ROOT,
    load_image,
)

from src.baseline import run_baseline

from src.baseline_diagnostics import (
    analyze_component_areas,
    analyze_reference_overlap,
)

from src.ground_truth import (
    REFERENCE_OUTPUT_PATH,
    read_reference_mask,
    count_reference_cells,
)

from src.metrics import calculate_count_metrics

from src.selection import (
    INVENTORY_PATH,
    OUTPUT_PATH as SELECTION_PATH,
    validate_selection,
)

from src.reference_statistics import (
    validate_references,
)


EXPERIMENT_ID = "BASELINE-001"

METHOD_NAME = "Otsu + Connected Components"

RESULTS_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "baseline_development_results.csv"
)

METRICS_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "baseline_development_metrics.csv"
)


def run_development_experiment(
    selection: pd.DataFrame,
    inventory: pd.DataFrame,
    references: pd.DataFrame,
) -> pd.DataFrame:
    """Execute baseline on selected development frames."""

    validate_selection(
        selection,
        inventory,
    )

    validate_references(
        references,
        selection,
    )

    development = selection[
        selection["data_group"] == "development"
    ].sort_values("frame")

    if len(development) != 10:
        raise ValueError(
            "Expected exactly 10 development images."
        )

    reference_rows = references[
        references["data_group"] == "development"
    ]

    keys = [
        "sequence",
        "frame",
        "filename",
        "data_group",
    ]

    experiment_rows = development.merge(
        reference_rows[
            keys + ["reference_count"]
        ],
        on=keys,
        how="left",
        validate="one_to_one",
    )

    if experiment_rows["reference_count"].isna().any():
        raise ValueError(
            "Missing development reference count."
        )

    records = []

    for row in experiment_rows.itertuples():

        if (
            row.sequence != "01"
            or row.data_group != "development"
        ):
            raise PermissionError(
                "Only development images are permitted."
            )

        image_path = (
            DATASET_PATH
            / row.sequence
            / row.filename
        )

        image = load_image(image_path)

        # Measure only the baseline algorithm.
        started = perf_counter()

        result = run_baseline(image)

        elapsed_ms = (
            perf_counter() - started
        ) * 1000.0

        # Evaluation starts after prediction.
        reference_mask = read_reference_mask(
            sequence=row.sequence,
            frame=row.frame,
            data_group=row.data_group,
            expected_shape=image.shape,
        )

        reference_count = count_reference_cells(
            reference_mask
        )

        if reference_count != row.reference_count:
            raise ValueError(
                f"Reference count mismatch: "
                f"{row.filename}"
            )

        area_distribution = analyze_component_areas(
            result.labels
        )

        reference_overlap = analyze_reference_overlap(
            result.labels,
            reference_mask,
        )

        areas = np.bincount(
            result.labels.ravel()
        )[1:]

        foreground_pixels = int(
            np.count_nonzero(result.binary_mask)
        )

        overlap_counts = reference_overlap[
            "overlapping_components"
        ]

        predicted_count = result.cell_count

        error = predicted_count - reference_count

        if (
            area_distribution["component_count"].sum()
            != predicted_count
        ):
            raise ValueError(
                "Component count consistency error."
            )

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
            raise ValueError(
                "Reference overlap consistency error."
            )

        records.append(
            {
                "experiment_id": EXPERIMENT_ID,
                "method": METHOD_NAME,
                "sequence": row.sequence,
                "frame": row.frame,
                "filename": row.filename,
                "data_group": row.data_group,
                "seed": row.seed,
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
                "single_pixel_components": int(
                    (areas == 1).sum()
                ),
                "components_below_10px": int(
                    (areas < 10).sum()
                ),
                "no_overlap_references": no_overlap,
                "single_overlap_references": single_overlap,
                "multiple_overlap_references": multiple_overlap,
                "mean_reference_coverage_pct": float(
                    reference_overlap[
                        "reference_coverage_pct"
                    ].mean()
                ),
                "processing_time_ms": elapsed_ms,
            }
        )

        print(
            f"{row.filename} | "
            f"T={result.threshold:.0f} | "
            f"GT={reference_count} | "
            f"Pred={predicted_count} | "
            f"Error={error:+d} | "
            f"Time={elapsed_ms:.3f} ms"
        )

    return pd.DataFrame(records)


def summarize_experiment(
    results: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize baseline experiment performance."""

    metrics = calculate_count_metrics(
        results["reference_count"].to_numpy(),
        results["predicted_count"].to_numpy(),
    )

    summary = {
        "experiment_id": EXPERIMENT_ID,
        "method": METHOD_NAME,
        "data_group": "development",
        **metrics,
        "mean_threshold": float(
            results["threshold"].mean()
        ),
        "mean_foreground_ratio_pct": float(
            results["foreground_ratio_pct"].mean()
        ),
        "total_single_pixel_components": int(
            results["single_pixel_components"].sum()
        ),
        "total_components_below_10px": int(
            results["components_below_10px"].sum()
        ),
        "total_no_overlap_references": int(
            results["no_overlap_references"].sum()
        ),
        "total_single_overlap_references": int(
            results["single_overlap_references"].sum()
        ),
        "total_multiple_overlap_references": int(
            results["multiple_overlap_references"].sum()
        ),
        "mean_reference_coverage_pct": float(
            results[
                "mean_reference_coverage_pct"
            ].mean()
        ),
        "mean_processing_time_ms": float(
            results["processing_time_ms"].mean()
        ),
        "median_processing_time_ms": float(
            results["processing_time_ms"].median()
        ),
        "min_processing_time_ms": float(
            results["processing_time_ms"].min()
        ),
        "max_processing_time_ms": float(
            results["processing_time_ms"].max()
        ),
    }

    return pd.DataFrame([summary])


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

    print("=== BASELINE EXPERIMENT ===")
    print(f"Experiment ID: {EXPERIMENT_ID}")
    print(f"Method: {METHOD_NAME}")
    print("Data group: development")

    results = run_development_experiment(
        selection,
        inventory,
        references,
    )

    summary = summarize_experiment(
        results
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
        METRICS_PATH,
        index=False,
        float_format="%.6f",
    )

    print("\n=== EXPERIMENT SUMMARY ===")

    for key, value in (
        summary.iloc[0].items()
    ):
        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    print("\n=== OUTPUTS ===")
    print(RESULTS_PATH)
    print(METRICS_PATH)

    print("\n=== SAFETY ===")
    print("Processed development images:", len(results))
    print("Processed validation images: 0")
    print("Processed test images: 0")
    print("Test reference access: BLOCKED")

    print("\nBaseline experiment: PASS")


if __name__ == "__main__":
    main()
