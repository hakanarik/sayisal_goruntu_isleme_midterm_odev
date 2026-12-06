
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.dataset import PROJECT_ROOT, FIGURES_PATH

from src.transformations import TRANSFORMATIONS

from src.transformation_statistics import (
    STATISTICS_PATH,
)

from src.transformation_experiment import (
    RESULTS_PATH,
    SUMMARY_PATH,
)

from src.transformation_visualization import (
    format_transformation_title,
)


OUTPUT_DIR = FIGURES_PATH / "transformations"

OUTPUT_DATA_DIR = PROJECT_ROOT / "outputs"

MERGED_PATH = (
    OUTPUT_DATA_DIR
    / "transformation_combined_analysis.csv"
)

CORRELATION_PATH = (
    OUTPUT_DATA_DIR
    / "transformation_correlations.csv"
)

ORACLE_PATH = (
    OUTPUT_DATA_DIR
    / "transformation_oracle_results.csv"
)

ORACLE_SUMMARY_PATH = (
    OUTPUT_DATA_DIR
    / "transformation_oracle_summary.csv"
)


KEYS = [
    "sequence",
    "frame",
    "filename",
    "data_group",
    "experiment_id",
]

METADATA = [
    "method",
    "parameters",
    "foreground_polarity",
    "seed",
]

IMAGE_FEATURES = [
    "mean",
    "median",
    "std",
    "rms_contrast",
    "entropy_bits",
    "dynamic_range",
    "robust_dynamic_range",
    "unique_intensities",
    "zero_pixel_ratio_pct",
    "max_pixel_ratio_pct",
    "p01",
    "p05",
    "p25",
    "p50",
    "p75",
    "p95",
    "p99",
]

SEGMENTATION_METRICS = [
    "absolute_error",
    "foreground_ratio_pct",
    "small_component_ratio_pct",
    "no_overlap_references",
    "multiple_overlap_references",
    "mean_reference_coverage_pct",
]

FRAME_KEYS = [
    "sequence",
    "frame",
    "filename",
    "data_group",
]


def validate_experiment_records(
    records: pd.DataFrame,
) -> None:
    """Validate the development experiment grid."""

    expected_ids = {
        spec.experiment_id
        for spec in TRANSFORMATIONS
    }

    expected_count = 10 * len(expected_ids)

    if len(records) != expected_count:
        raise ValueError(
            "Unexpected experiment record count."
        )

    if records.duplicated(KEYS).any():
        raise ValueError(
            "Duplicate experiment records."
        )

    if not (
        (records["sequence"] == "01").all()
        and
        (records["data_group"] == "development").all()
    ):
        raise PermissionError(
            "Only development records permitted."
        )

    groups = records.groupby(FRAME_KEYS)

    if groups.ngroups != 10:
        raise ValueError(
            "Expected 10 development frames."
        )

    for _, group in groups:

        if (
            set(group["experiment_id"])
            != expected_ids
        ):
            raise ValueError(
                "Incomplete transformation grid."
            )


def merge_experiment_data(
    statistics: pd.DataFrame,
    segmentation: pd.DataFrame,
) -> pd.DataFrame:
    """Join image statistics and segmentation results."""

    validate_experiment_records(statistics)
    validate_experiment_records(segmentation)

    combined = statistics.merge(
        segmentation,
        on=KEYS + METADATA,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    if not (
        combined["_merge"] == "both"
    ).all():
        raise ValueError(
            "Statistics and segmentation mismatch."
        )

    combined = combined.drop(
        columns=["_merge"]
    )

    validate_experiment_records(combined)

    for _, group in combined.groupby(FRAME_KEYS):

        if group["reference_count"].nunique() != 1:
            raise ValueError(
                "Inconsistent reference counts."
            )

    return combined.sort_values(
        ["frame", "experiment_id"]
    ).reset_index(drop=True)


def spearman_correlation(
    x: pd.Series,
    y: pd.Series,
) -> float:
    """Calculate rank correlation safely."""

    pairs = pd.concat(
        [x, y],
        axis=1,
    ).dropna()

    if len(pairs) < 3:
        return np.nan

    first = pairs.iloc[:, 0]
    second = pairs.iloc[:, 1]

    if (
        first.nunique() < 2
        or second.nunique() < 2
    ):
        return np.nan

    return float(
        first.rank(method="average").corr(
            second.rank(method="average")
        )
    )


def calculate_correlations(
    combined: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate pooled and within-frame correlations."""

    records = []

    for feature in IMAGE_FEATURES:

        for metric in SEGMENTATION_METRICS:

            pooled = spearman_correlation(
                combined[feature],
                combined[metric],
            )

            frame_correlations = []

            for _, group in combined.groupby(
                FRAME_KEYS
            ):

                rho = spearman_correlation(
                    group[feature],
                    group[metric],
                )

                if np.isfinite(rho):
                    frame_correlations.append(rho)

            records.append(
                {
                    "image_feature": feature,
                    "segmentation_metric": metric,

                    "pooled_spearman": pooled,

                    "mean_within_frame_spearman": (
                        float(
                            np.mean(frame_correlations)
                        )
                        if frame_correlations
                        else np.nan
                    ),

                    "median_within_frame_spearman": (
                        float(
                            np.median(frame_correlations)
                        )
                        if frame_correlations
                        else np.nan
                    ),

                    "valid_frame_count": (
                        len(frame_correlations)
                    ),
                }
            )

    return pd.DataFrame(records)


def calculate_oracle(
    combined: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate retrospective count-error oracle."""

    records = []

    for _, group in combined.groupby(
        FRAME_KEYS,
        sort=True,
    ):

        minimum = group[
            "absolute_error"
        ].min()

        winners = group[
            group["absolute_error"] == minimum
        ].sort_values("experiment_id")

        first = winners.iloc[0]

        identity = group[
            group["experiment_id"] == "TR-000"
        ].iloc[0]

        records.append(
            {
                "sequence": first["sequence"],
                "frame": first["frame"],
                "filename": first["filename"],
                "data_group": first["data_group"],
                "reference_count": int(
                    first["reference_count"]
                ),

                "winning_experiment_ids": (
                    "|".join(
                        winners["experiment_id"]
                    )
                ),

                "winner_count": len(winners),

                "oracle_absolute_error": int(
                    minimum
                ),

                "baseline_absolute_error": int(
                    identity["absolute_error"]
                ),
            }
        )

    return pd.DataFrame(records)


def summarize_oracle(
    combined: pd.DataFrame,
    oracle: pd.DataFrame,
) -> pd.DataFrame:
    """Compare oracle and best fixed configuration."""

    fixed = (
        combined
        .groupby("experiment_id")[
            "absolute_error"
        ]
        .mean()
        .sort_values()
    )

    baseline_mae = float(fixed.loc["TR-000"])

    best_mae = float(fixed.min())

    best_ids = fixed[
        fixed == best_mae
    ].index.tolist()

    oracle_mae = float(
        oracle["oracle_absolute_error"].mean()
    )

    def reduction(before, after):

        if before == 0:
            return np.nan

        return 100.0 * (
            before - after
        ) / before

    if oracle_mae > best_mae:
        raise RuntimeError(
            "Oracle cannot exceed best fixed MAE."
        )

    return pd.DataFrame(
        [
            {
                "image_count": len(oracle),

                "baseline_mae": baseline_mae,

                "best_fixed_experiment_ids": (
                    "|".join(best_ids)
                ),

                "best_fixed_mae": best_mae,

                "oracle_mae": oracle_mae,

                "best_fixed_reduction_pct": (
                    reduction(
                        baseline_mae,
                        best_mae,
                    )
                ),

                "oracle_reduction_pct": (
                    reduction(
                        baseline_mae,
                        oracle_mae,
                    )
                ),

                "oracle_gain_over_fixed_pct": (
                    reduction(
                        best_mae,
                        oracle_mae,
                    )
                ),
            }
        ]
    )


def plot_performance(
    summary: pd.DataFrame,
):
    """Visualize transformation performance."""

    ordered = summary.sort_values("mae")

    ids = ordered["experiment_id"]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(17, 11),
    )

    # A: Counting error
    axes[0, 0].barh(
        ids,
        ordered["mae"],
        color="#648FC1",
    )

    axes[0, 0].axvline(
        807.2,
        color="black",
        linestyle="--",
        label="Baseline MAE",
    )

    axes[0, 0].set_xscale("log")

    axes[0, 0].set_title(
        "A. Mean Absolute Error"
    )

    axes[0, 0].set_xlabel(
        "MAE (Log Scale)"
    )

    axes[0, 0].legend(frameon=False)

    # B: Reference region coverage
    axes[0, 1].barh(
        ids,
        ordered["mean_reference_coverage_pct"],
        color="#20966C",
    )

    axes[0, 1].set_xlim(0, 100)

    axes[0, 1].set_title(
        "B. Reference Region Coverage"
    )

    axes[0, 1].set_xlabel("Coverage (%)")

    # C: References without overlap
    axes[1, 0].barh(
        ids,
        ordered["total_no_overlap_references"],
        color="#CE6666",
    )

    axes[1, 0].set_title(
        "C. References Without Overlap"
    )

    axes[1, 0].set_xlabel(
        "Reference Observations"
    )

    # D: Foreground ratio
    axes[1, 1].barh(
        ids,
        ordered["mean_foreground_ratio_pct"],
        color="#8162BB",
    )

    axes[1, 1].set_xlim(0, 100)

    axes[1, 1].set_title(
        "D. Foreground Ratio"
    )

    axes[1, 1].set_xlabel(
        "Foreground Pixels (%)"
    )

    for ax in axes.ravel():

        ax.invert_yaxis()

        ax.grid(
            axis="x",
            alpha=0.2,
        )

        ax.set_axisbelow(True)

    fig.suptitle(
        "Image Transformation Performance Comparison",
        fontsize=17,
        fontweight="bold",
    )

    fig.tight_layout(
        rect=(0, 0, 1, 0.96)
    )

    output = (
        OUTPUT_DIR
        / "transformation_performance.png"
    )

    fig.savefig(
        output,
        dpi=250,
        facecolor="white",
        bbox_inches="tight",
    )

    plt.close(fig)

    return output


def plot_correlations(
    correlations: pd.DataFrame,
):
    """Plot pooled and within-frame correlations."""

    fig, axes = plt.subplots(
        1, 2,
        figsize=(19, 10),
    )

    configurations = [
        (
            "pooled_spearman",
            "A. Pooled Spearman Correlation",
        ),
        (
            "mean_within_frame_spearman",
            "B. Mean Within-Frame Correlation",
        ),
    ]

    for ax, (column, title) in zip(
        axes,
        configurations,
    ):

        matrix = (
            correlations.pivot(
                index="image_feature",
                columns="segmentation_metric",
                values=column,
            )
            .reindex(
                index=IMAGE_FEATURES,
                columns=SEGMENTATION_METRICS,
            )
        )

        values = matrix.to_numpy()

        cmap = plt.get_cmap(
            "coolwarm"
        ).copy()

        cmap.set_bad("#D9D9D9")

        heatmap = ax.imshow(
            values,
            cmap=cmap,
            vmin=-1,
            vmax=1,
            aspect="auto",
        )

        ax.set_xticks(
            np.arange(len(matrix.columns)),
            [
                name.replace("_", " ")
                for name in matrix.columns
            ],
            rotation=55,
            ha="right",
            fontsize=9,
        )

        ax.set_yticks(
            np.arange(len(matrix.index)),
            matrix.index,
            fontsize=9,
        )

        for i in range(values.shape[0]):

            for j in range(values.shape[1]):

                value = values[i, j]

                text = (
                    f"{value:.2f}"
                    if np.isfinite(value)
                    else "N/A"
                )

                ax.text(
                    j,
                    i,
                    text,
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=(
                        "white"
                        if (
                            np.isfinite(value)
                            and abs(value) > 0.65
                        )
                        else "black"
                    ),
                )

        ax.set_title(title)

        fig.colorbar(
            heatmap,
            ax=ax,
            fraction=0.035,
            pad=0.02,
        )

    fig.suptitle(
        "Image Features vs Segmentation Performance",
        fontsize=16,
        fontweight="bold",
    )

    fig.tight_layout(
        rect=(0, 0, 1, 0.95)
    )

    output = (
        OUTPUT_DIR
        / "transformation_correlations.png"
    )

    fig.savefig(
        output,
        dpi=250,
        facecolor="white",
        bbox_inches="tight",
    )

    plt.close(fig)

    return output


def plot_error_heatmap(
    combined: pd.DataFrame,
):
    """Compare every method on every frame."""

    ids = [
        spec.experiment_id
        for spec in TRANSFORMATIONS
    ]

    matrix = combined.pivot(
        index="experiment_id",
        columns="frame",
        values="absolute_error",
    ).reindex(ids)

    values = matrix.to_numpy(
        dtype=float
    )

    fig, ax = plt.subplots(
        figsize=(16, 10)
    )

    image = ax.imshow(
        np.log10(1 + values),
        cmap="YlOrRd",
        aspect="auto",
    )

    titles = [
        format_transformation_title(spec)
        .replace("\n", " | ")
        for spec in TRANSFORMATIONS
    ]

    ax.set_yticks(
        np.arange(len(ids)),
        titles,
        fontsize=9,
    )

    ax.set_xticks(
        np.arange(len(matrix.columns)),
        [
            f"t{frame:03d}"
            for frame in matrix.columns
        ],
    )

    column_minimums = values.min(
        axis=0
    )

    for i in range(values.shape[0]):

        for j in range(values.shape[1]):

            value = values[i, j]

            is_winner = (
                value == column_minimums[j]
            )

            ax.text(
                j,
                i,
                f"{value:.0f}",
                ha="center",
                va="center",
                fontsize=9,

                fontweight=(
                    "bold"
                    if is_winner
                    else "normal"
                ),

                color=(
                    "white"
                    if np.log10(1 + value) > 3.7
                    else "black"
                ),
            )

            if is_winner:

                rectangle = plt.Rectangle(
                    (j - 0.5, i - 0.5),
                    1,
                    1,
                    fill=False,
                    edgecolor="#20966C",
                    linewidth=2.5,
                )

                ax.add_patch(rectangle)

    fig.colorbar(
        image,
        ax=ax,
        label="log10(1 + Absolute Error)",
    )

    ax.set_title(
        "Absolute Error by Frame and Transformation\n"
        "Green Border: Minimum Error per Frame",
        fontsize=15,
        fontweight="bold",
    )

    fig.tight_layout()

    output = (
        OUTPUT_DIR
        / "transformation_error_heatmap.png"
    )

    fig.savefig(
        output,
        dpi=250,
        facecolor="white",
        bbox_inches="tight",
    )

    plt.close(fig)

    return output


def main():

    statistics = pd.read_csv(
        STATISTICS_PATH,
        dtype={"sequence": str},
    )

    segmentation = pd.read_csv(
        RESULTS_PATH,
        dtype={"sequence": str},
    )

    summary = pd.read_csv(
        SUMMARY_PATH,
    )

    combined = merge_experiment_data(
        statistics,
        segmentation,
    )

    correlations = calculate_correlations(
        combined
    )

    oracle = calculate_oracle(
        combined
    )

    oracle_summary = summarize_oracle(
        combined,
        oracle,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    combined.to_csv(
        MERGED_PATH,
        index=False,
        float_format="%.6f",
    )

    correlations.to_csv(
        CORRELATION_PATH,
        index=False,
        float_format="%.6f",
    )

    oracle.to_csv(
        ORACLE_PATH,
        index=False,
    )

    oracle_summary.to_csv(
        ORACLE_SUMMARY_PATH,
        index=False,
        float_format="%.6f",
    )

    figures = [
        plot_performance(summary),
        plot_correlations(correlations),
        plot_error_heatmap(combined),
    ]

    print("=== COMBINED ANALYSIS ===")

    print("Merged records:", len(combined))

    print(
        "Correlation records:",
        len(correlations),
    )

    print("\n=== ORACLE RESULTS ===")

    print(
        oracle.to_string(index=False)
    )

    print("\n=== ORACLE SUMMARY ===")

    for key, value in (
        oracle_summary.iloc[0].items()
    ):

        if isinstance(value, float):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    print("\n=== SELECTED CORRELATIONS ===")

    selected = correlations[
        correlations["image_feature"].isin(
            [
                "rms_contrast",
                "entropy_bits",
                "unique_intensities",
                "robust_dynamic_range",
            ]
        )
        &
        correlations["segmentation_metric"].isin(
            [
                "absolute_error",
                "mean_reference_coverage_pct",
            ]
        )
    ]

    print(
        selected.round(4)
        .to_string(index=False)
    )

    print("\n=== OUTPUTS ===")

    for path in [
        MERGED_PATH,
        CORRELATION_PATH,
        ORACLE_PATH,
        ORACLE_SUMMARY_PATH,
        *figures,
    ]:
        print(path)

    print("\n=== SUMMARY ===")

    print("New segmentations performed: 0")
    print("Reference masks read: 0")
    print("Validation images processed: 0")
    print("Test images processed: 0")
    print("Generated figures:", len(figures))

    print(
        "\nTransformation analysis: PASS"
    )


if __name__ == "__main__":
    main()
