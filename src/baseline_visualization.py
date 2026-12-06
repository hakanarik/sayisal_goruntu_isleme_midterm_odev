
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.colors import ListedColormap
from skimage.segmentation import find_boundaries

from src.dataset import (
    DATASET_PATH,
    FIGURES_PATH,
    load_image,
)

from src.baseline import run_baseline

from src.baseline_experiment import (
    RESULTS_PATH,
    EXPERIMENT_ID,
)

from src.ground_truth import (
    read_reference_mask,
    count_reference_cells,
)

from src.ground_truth_visualization import (
    prepare_display_image,
)

from src.selection import (
    INVENTORY_PATH,
    OUTPUT_PATH as SELECTION_PATH,
    validate_selection,
)


OUTPUT_DIR = FIGURES_PATH / "baseline"

IMAGES_PER_PAGE = 5

COLORS = {
    "reference": "#3979C5",
    "prediction": "#CE6666",
    "threshold": "#8162BB",
    "coverage": "#20966C",
    "small_components": "#D69A35",
}

KEYS = [
    "sequence",
    "frame",
    "filename",
    "data_group",
]


def validate_visualization_results(
    results: pd.DataFrame,
    selection: pd.DataFrame,
) -> None:
    """Validate baseline results before visualization."""

    if len(results) != 10:
        raise ValueError(
            "Expected 10 baseline results."
        )

    if not (
        (results["sequence"] == "01").all()
        and (
            results["data_group"] == "development"
        ).all()
    ):
        raise PermissionError(
            "Only development results are permitted."
        )

    if not (
        results["experiment_id"] == EXPERIMENT_ID
    ).all():
        raise ValueError(
            "Invalid experiment identifier."
        )

    if results.duplicated(KEYS).any():
        raise ValueError(
            "Duplicate baseline result."
        )

    expected = selection[
        selection["data_group"] == "development"
    ]

    expected_keys = set(
        expected[KEYS].itertuples(
            index=False,
            name=None,
        )
    )

    actual_keys = set(
        results[KEYS].itertuples(
            index=False,
            name=None,
        )
    )

    if actual_keys != expected_keys:
        raise ValueError(
            "Results do not match selected frames."
        )


def plot_baseline_performance(
    results: pd.DataFrame,
):
    """Create six-panel baseline performance figure."""

    results = results.sort_values("frame")

    frames = [
        f"{frame:03d}"
        for frame in results["frame"]
    ]

    x = np.arange(len(results))

    fig, axes = plt.subplots(
        2, 3,
        figsize=(19, 10),
    )

    axes = axes.ravel()

    # A: Reference and predicted cell counts
    axes[0].bar(
        x - 0.18,
        results["reference_count"],
        width=0.36,
        label="Ground Truth",
        color=COLORS["reference"],
    )

    axes[0].bar(
        x + 0.18,
        results["predicted_count"],
        width=0.36,
        label="Prediction",
        color=COLORS["prediction"],
    )

    axes[0].set_title(
        "A. Reference vs Prediction"
    )

    axes[0].set_ylabel("Cell / Component Count")
    axes[0].legend(frameon=False)

    # B: Absolute counting error
    axes[1].bar(
        x,
        results["absolute_error"],
        color=COLORS["prediction"],
    )

    mae = results["absolute_error"].mean()

    axes[1].axhline(
        mae,
        color="black",
        linestyle="--",
        label=f"MAE = {mae:.2f}",
    )

    axes[1].set_title(
        "B. Absolute Counting Error"
    )

    axes[1].set_ylabel("Absolute Error")
    axes[1].legend(frameon=False)

    # C: Otsu thresholds
    axes[2].plot(
        x,
        results["threshold"],
        marker="o",
        color=COLORS["threshold"],
    )

    axes[2].set_title(
        "C. Automatic Otsu Threshold"
    )

    axes[2].set_ylabel("Pixel Intensity")
    axes[2].set_ylim(0, 40)

    # D: Small component ratio
    predicted = results[
        "predicted_count"
    ].to_numpy(dtype=float)

    small = results[
        "components_below_10px"
    ].to_numpy(dtype=float)

    small_ratio = np.divide(
        100.0 * small,
        predicted,
        out=np.zeros_like(predicted),
        where=predicted > 0,
    )

    axes[3].bar(
        x,
        small_ratio,
        color=COLORS["small_components"],
    )

    axes[3].set_title(
        "D. Components Below 10 Pixels"
    )

    axes[3].set_ylabel("Component Ratio (%)")
    axes[3].set_ylim(0, 100)

    # E: Reference region coverage
    axes[4].plot(
        x,
        results["mean_reference_coverage_pct"],
        marker="o",
        color=COLORS["coverage"],
    )

    axes[4].set_title(
        "E. Mean Reference Region Coverage"
    )

    axes[4].set_ylabel("Coverage (%)")
    axes[4].set_ylim(0, 100)

    # F: Processing time
    axes[5].bar(
        x,
        results["processing_time_ms"],
        color=COLORS["reference"],
    )

    axes[5].set_title(
        "F. Processing Time"
    )

    axes[5].set_ylabel("Time (ms)")

    for ax in axes:
        ax.set_xticks(
            x,
            frames,
            rotation=45,
        )

        ax.set_xlabel("Selected Frame")
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)

    fig.suptitle(
        "BASELINE-001 | Otsu + Connected Components",
        fontsize=17,
        fontweight="bold",
    )

    fig.tight_layout(
        rect=(0, 0, 1, 0.96)
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR / "baseline_performance.png"
    )

    fig.savefig(
        output_path,
        dpi=300,
        facecolor="white",
        bbox_inches="tight",
    )

    plt.close(fig)

    return output_path


def plot_comparison_page(
    rows: pd.DataFrame,
    page_number: int,
):
    """Compare baseline predictions with tracking regions."""

    if not (
        (rows["sequence"] == "01").all()
        and (
            rows["data_group"] == "development"
        ).all()
    ):
        raise PermissionError(
            "Only development images are permitted."
        )

    fig, axes = plt.subplots(
        len(rows),
        3,
        figsize=(15, 4.8 * len(rows)),
        squeeze=False,
    )

    for index, row in enumerate(
        rows.itertuples()
    ):

        image = load_image(
            DATASET_PATH
            / row.sequence
            / row.filename
        )

        result = run_baseline(image)

        if (
            result.cell_count != row.predicted_count
            or result.threshold != row.threshold
        ):
            raise ValueError(
                f"Baseline result changed: "
                f"{row.filename}"
            )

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
                f"Reference count changed: "
                f"{row.filename}"
            )

        display_image = prepare_display_image(
            image
        )

        # Panel 1: Original data, enhanced display
        axes[index, 0].imshow(
            display_image,
            cmap="gray",
            vmin=0,
            vmax=1,
        )

        axes[index, 0].set_title(
            f"{row.filename} | Original data\n"
            f"Display gamma=0.5"
        )

        # Panel 2: Binary segmentation
        axes[index, 1].imshow(
            result.binary_mask,
            cmap="gray",
            vmin=0,
            vmax=255,
        )

        axes[index, 1].set_title(
            f"Otsu T={result.threshold:.0f} | "
            f"Components={result.cell_count}"
        )

        # Panel 3: Prediction and reference overlay
        ax = axes[index, 2]

        ax.imshow(
            display_image,
            cmap="gray",
            vmin=0,
            vmax=1,
        )

        foreground = result.binary_mask > 0

        prediction_overlay = np.ma.masked_where(
            ~foreground,
            foreground.astype(np.uint8),
        )

        ax.imshow(
            prediction_overlay,
            cmap=ListedColormap(
                [COLORS["prediction"]]
            ),
            vmin=0,
            vmax=1,
            alpha=0.65,
            interpolation="nearest",
        )

        boundaries = find_boundaries(
            reference_mask,
            mode="inner",
            background=0,
        )

        reference_overlay = np.ma.masked_where(
            ~boundaries,
            boundaries.astype(np.uint8),
        )

        ax.imshow(
            reference_overlay,
            cmap=ListedColormap(["#00E5FF"]),
            vmin=0,
            vmax=1,
            interpolation="nearest",
        )

        ax.set_title(
            f"GT={reference_count} | "
            f"Pred={result.cell_count}\n"
            f"Coverage="
            f"{row.mean_reference_coverage_pct:.2f}%"
        )

        for panel in axes[index]:
            panel.axis("off")

        print(
            f"PASS: {row.filename} | "
            f"GT={reference_count} | "
            f"Pred={result.cell_count}"
        )

    fig.suptitle(
        f"Baseline Visual Comparison - Page {page_number}\n"
        "Red: Prediction | Cyan: GT/TRA Boundaries",
        fontsize=16,
        fontweight="bold",
    )

    fig.tight_layout(
        rect=(0, 0, 1, 0.96)
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR
        / f"baseline_comparison_{page_number:02d}.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        facecolor="white",
        bbox_inches="tight",
    )

    plt.close(fig)

    return output_path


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

    results = pd.read_csv(
        RESULTS_PATH,
        dtype={"sequence": str},
    )

    validate_selection(
        selection,
        inventory,
    )

    validate_visualization_results(
        results,
        selection,
    )

    results = results.sort_values("frame")

    outputs = [
        plot_baseline_performance(results)
    ]

    for start in range(
        0,
        len(results),
        IMAGES_PER_PAGE,
    ):

        page_number = (
            start // IMAGES_PER_PAGE + 1
        )

        page_rows = results.iloc[
            start:start + IMAGES_PER_PAGE
        ]

        outputs.append(
            plot_comparison_page(
                page_rows,
                page_number,
            )
        )

    print("\n=== VISUALIZATION OUTPUTS ===")

    for output in outputs:
        print(output)

    print("\n=== SUMMARY ===")
    print(f"Processed images: {len(results)}")
    print(f"Generated figures: {len(outputs)}")
    print("Baseline visualization: PASS")


if __name__ == "__main__":
    main()
