
import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.dataset import (
    DATASET_PATH,
    PROJECT_ROOT,
    FIGURES_PATH,
    load_image,
)

from src.selection import (
    INVENTORY_PATH,
    OUTPUT_PATH as SELECTION_PATH,
    validate_selection,
)

from src.transformations import (
    TRANSFORMATIONS,
    apply_transformation,
    validate_image,
)

from src.transformation_visualization import (
    format_transformation_title,
)


STATISTICS_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "transformation_image_statistics.csv"
)

SUMMARY_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "transformation_statistics_summary.csv"
)

OUTPUT_DIR = (
    FIGURES_PATH / "transformations"
)


def calculate_histogram(
    image: np.ndarray,
) -> np.ndarray:
    """Calculate the complete 8-bit histogram."""

    validate_image(image)

    return np.bincount(
        image.ravel(),
        minlength=256,
    )


def calculate_entropy(
    image: np.ndarray,
) -> float:
    """Calculate Shannon histogram entropy in bits."""

    histogram = calculate_histogram(
        image
    )

    probabilities = (
        histogram.astype(np.float64)
        / image.size
    )

    probabilities = probabilities[
        probabilities > 0
    ]

    entropy = -np.sum(
        probabilities
        * np.log2(probabilities)
    )

    return float(entropy)


def calculate_image_statistics(
    image: np.ndarray,
) -> dict:
    """Calculate reference-independent image statistics."""

    validate_image(image)

    histogram = calculate_histogram(
        image
    )

    percentiles = np.percentile(
        image,
        [1, 5, 25, 50, 75, 95, 99],
    )

    minimum = int(image.min())
    maximum = int(image.max())

    mean = float(image.mean())
    std = float(image.std())

    pixel_count = int(image.size)

    return {
        "pixel_count": pixel_count,

        "minimum": minimum,
        "maximum": maximum,

        "mean": mean,
        "median": float(percentiles[3]),
        "std": std,

        "rms_contrast": std / 255.0,

        "entropy_bits": calculate_entropy(
            image
        ),

        "dynamic_range": maximum - minimum,

        "robust_dynamic_range": float(
            percentiles[6] - percentiles[0]
        ),

        "unique_intensities": int(
            np.count_nonzero(histogram)
        ),

        "zero_pixel_ratio_pct": (
            100.0
            * histogram[0]
            / pixel_count
        ),

        "max_pixel_ratio_pct": (
            100.0
            * histogram[255]
            / pixel_count
        ),

        "p01": float(percentiles[0]),
        "p05": float(percentiles[1]),
        "p25": float(percentiles[2]),
        "p50": float(percentiles[3]),
        "p75": float(percentiles[4]),
        "p95": float(percentiles[5]),
        "p99": float(percentiles[6]),
    }


def plot_histogram_comparison(
    histograms: dict,
    image_name: str,
):
    """Compare transformation histograms."""

    columns = 4

    rows = (
        len(TRANSFORMATIONS) + columns - 1
    ) // columns

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(19, 4.2 * rows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )

    axes = axes.ravel()

    for ax, spec in zip(
        axes,
        TRANSFORMATIONS,
    ):

        histogram = histograms[
            spec.experiment_id
        ]

        intensities = np.arange(256)

        occupied = histogram > 0

        ax.bar(
            intensities[occupied],
            histogram[occupied],
            width=1.0,
            color="#648FC1",
        )

        ax.set_yscale("log")

        ax.set_xlim(-0.5, 255.5)

        ax.set_ylim(
            0.8,
            float(histogram.sum()) * 1.1,
        )

        ax.set_title(
            format_transformation_title(spec),
            fontsize=10,
        )

        ax.set_xlabel(
            "Pixel Intensity",
            fontsize=9,
        )

        ax.set_ylabel(
            "Frequency (Log Scale)",
            fontsize=9,
        )

        ax.tick_params(
            labelbottom=True,
            labelleft=True,
            labelsize=8,
        )

        ax.grid(
            axis="y",
            alpha=0.15,
        )

        ax.set_axisbelow(True)

    for ax in axes[len(TRANSFORMATIONS):]:
        ax.axis("off")

    fig.suptitle(
        f"Transformation Histogram Comparison | "
        f"{image_name}\n"
        "Common Intensity and Frequency Scales",
        fontsize=17,
        fontweight="bold",
    )

    fig.tight_layout(
        rect=(0, 0, 1, 0.95),
        h_pad=2.0,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    image_stem = image_name.rsplit(
        ".", 1
    )[0]

    output_path = (
        OUTPUT_DIR
        / f"{image_stem}_histograms.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        facecolor="white",
        bbox_inches="tight",
    )

    plt.close(fig)

    return output_path


def analyze_development_images(
    selection: pd.DataFrame,
    inventory: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """Analyze all development image transformations."""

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

    records = []

    first_image_histograms = {}

    first_frame = int(
        development.iloc[0]["frame"]
    )

    for row in development.itertuples():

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

        image = load_image(
            image_path
        )

        original = image.copy()

        for spec in TRANSFORMATIONS:

            transformed = apply_transformation(
                image,
                spec,
            )

            statistics = (
                calculate_image_statistics(
                    transformed
                )
            )

            if row.frame == first_frame:

                first_image_histograms[
                    spec.experiment_id
                ] = calculate_histogram(
                    transformed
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

                    **statistics,
                }
            )

        np.testing.assert_array_equal(
            image,
            original,
        )

        print(
            f"PASS: {row.filename} | "
            f"Configurations: "
            f"{len(TRANSFORMATIONS)}"
        )

    results = pd.DataFrame(records)

    expected_count = (
        len(development)
        * len(TRANSFORMATIONS)
    )

    if len(results) != expected_count:
        raise RuntimeError(
            "Unexpected analysis record count."
        )

    if results.duplicated(
        [
            "sequence",
            "frame",
            "experiment_id",
        ]
    ).any():
        raise RuntimeError(
            "Duplicate analysis records."
        )

    return results, first_image_histograms


def summarize_statistics(
    results: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate image statistics by transformation."""

    summary = (
        results
        .groupby(
            [
                "experiment_id",
                "method",
                "parameters",
                "foreground_polarity",
            ],
            sort=True,
        )
        .agg(
            image_count=(
                "filename",
                "count",
            ),
            mean_intensity=(
                "mean",
                "mean",
            ),
            mean_std=(
                "std",
                "mean",
            ),
            mean_rms_contrast=(
                "rms_contrast",
                "mean",
            ),
            mean_entropy_bits=(
                "entropy_bits",
                "mean",
            ),
            mean_dynamic_range=(
                "dynamic_range",
                "mean",
            ),
            mean_robust_dynamic_range=(
                "robust_dynamic_range",
                "mean",
            ),
            mean_unique_intensities=(
                "unique_intensities",
                "mean",
            ),
            mean_zero_pixel_ratio_pct=(
                "zero_pixel_ratio_pct",
                "mean",
            ),
            mean_max_pixel_ratio_pct=(
                "max_pixel_ratio_pct",
                "mean",
            ),
        )
        .reset_index()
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

    print("=== TRANSFORMATION STATISTICS ===")

    results, histograms = (
        analyze_development_images(
            selection,
            inventory,
        )
    )

    summary = summarize_statistics(
        results
    )

    if len(summary) != len(TRANSFORMATIONS):
        raise RuntimeError(
            "Incomplete transformation summary."
        )

    if not (
        summary["image_count"] == 10
    ).all():
        raise RuntimeError(
            "Each configuration must contain "
            "10 development images."
        )

    first_image_name = (
        results
        .sort_values("frame")
        .iloc[0]["filename"]
    )

    figure_path = (
        plot_histogram_comparison(
            histograms,
            first_image_name,
        )
    )

    STATISTICS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        STATISTICS_PATH,
        index=False,
        float_format="%.6f",
    )

    summary.to_csv(
        SUMMARY_PATH,
        index=False,
        float_format="%.6f",
    )

    print("\n=== TRANSFORMATION SUMMARY ===")

    display_columns = [
        "experiment_id",
        "method",
        "image_count",
        "mean_intensity",
        "mean_rms_contrast",
        "mean_entropy_bits",
        "mean_robust_dynamic_range",
        "mean_zero_pixel_ratio_pct",
        "mean_max_pixel_ratio_pct",
    ]

    print(
        summary[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n=== OUTPUTS ===")
    print(STATISTICS_PATH)
    print(SUMMARY_PATH)
    print(figure_path)

    print("\n=== SUMMARY ===")
    print("Development images: 10")
    print("Transformation configurations:", len(TRANSFORMATIONS))
    print("Analysis records:", len(results))
    print("Summary records:", len(summary))
    print("Validation images processed: 0")
    print("Test images processed: 0")
    print("Ground truth access: Not required")
    print("Original images preserved: PASS")

    print("\nTransformation statistics: PASS")


if __name__ == "__main__":
    main()
