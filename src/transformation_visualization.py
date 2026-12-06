
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.dataset import (
    DATASET_PATH,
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
    TransformationSpec,
    apply_transformation,
)


OUTPUT_DIR = (
    FIGURES_PATH / "transformations"
)

DISPLAY_NAMES = {
    "identity": "Original / Identity",
    "negative": "Negative",
    "gamma": "Gamma Transformation",
    "log": "Log Transformation",
    "contrast_stretch": "Contrast Stretching",
    "histogram_equalization": "Histogram Equalization",
    "clahe": "CLAHE",
}


def format_transformation_title(
    spec: TransformationSpec,
) -> str:
    """Create a descriptive transformation title."""

    parameters = dict(spec.parameters)

    title = (
        f"{spec.experiment_id} | "
        f"{DISPLAY_NAMES[spec.method]}"
    )

    if spec.method == "gamma":

        title += (
            f"\nGamma = {parameters['gamma']:g}"
        )

    elif spec.method == "log":

        title += (
            f"\nk = {parameters['k']:g}"
        )

    elif spec.method == "contrast_stretch":

        lower = parameters["lower_percentile"]
        upper = parameters["upper_percentile"]

        if lower == 0 and upper == 100:
            title += "\nMin-Max"
        else:
            title += f"\nP{lower:g}-P{upper:g}"

    elif spec.method == "clahe":

        clip = parameters["clip_limit"]
        grid = parameters["grid_size"]

        title += (
            f"\nClip limit = {clip:g} | "
            f"Grid = {grid}x{grid}"
        )

    elif spec.method == "negative":

        title += "\nDark foreground"

    elif spec.method == "identity":

        title += "\nNo transformation"

    return title


def plot_transformation_comparison(
    image: np.ndarray,
    image_name: str,
):
    """Compare all registered image transformations."""

    original = image.copy()

    columns = 4

    rows = (
        len(TRANSFORMATIONS) + columns - 1
    ) // columns

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(18, 4.8 * rows),
        squeeze=False,
    )

    axes = axes.ravel()

    for ax, spec in zip(
        axes,
        TRANSFORMATIONS,
    ):

        transformed = apply_transformation(
            image,
            spec,
        )

        np.testing.assert_array_equal(
            image,
            original,
        )

        ax.imshow(
            transformed,
            cmap="gray",
            vmin=0,
            vmax=255,
            interpolation="nearest",
        )

        ax.set_title(
            format_transformation_title(spec),
            fontsize=11,
        )

        ax.set_xlabel(
            f"Min: {transformed.min()} | "
            f"Max: {transformed.max()} | "
            f"Mean: {transformed.mean():.2f}",
            fontsize=10,
        )

        ax.set_xticks([])
        ax.set_yticks([])

        for spine in ax.spines.values():
            spine.set_visible(False)

        print(
            f"{spec.experiment_id} | "
            f"{spec.method:<24} | "
            f"min={transformed.min():3d} | "
            f"max={transformed.max():3d} | "
            f"mean={transformed.mean():9.4f} | "
            f"std={transformed.std():9.4f} | "
            "PASS"
        )

    for ax in axes[len(TRANSFORMATIONS):]:
        ax.axis("off")

    fig.suptitle(
        f"Image Transformation Comparison | "
        f"{image_name}\n"
        "Fixed Intensity Scale: 0-255",
        fontsize=18,
        fontweight="bold",
    )

    fig.tight_layout(
        rect=(0, 0, 1, 0.96),
        h_pad=3.0,
        w_pad=2.0,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    image_stem = image_name.rsplit(".", 1)[0]

    output_path = (
        OUTPUT_DIR
        / f"{image_stem}_transformations.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        facecolor="white",
        bbox_inches="tight",
    )

    plt.close(fig)

    np.testing.assert_array_equal(
        image,
        original,
    )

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

    validate_selection(
        selection,
        inventory,
    )

    development = selection[
        selection["data_group"] == "development"
    ].sort_values("frame")

    row = development.iloc[0]

    if (
        row["sequence"] != "01"
        or row["data_group"] != "development"
    ):
        raise PermissionError(
            "Only development images are permitted."
        )

    image_path = (
        DATASET_PATH
        / row["sequence"]
        / row["filename"]
    )

    image = load_image(image_path)

    print("\n=== SOURCE IMAGE ===")

    print(f"Sequence: {row['sequence']}")
    print(f"Image: {row['filename']}")
    print(f"Data group: {row['data_group']}")
    print(f"Shape: {image.shape}")
    print(f"Dtype: {image.dtype}")
    print(f"Minimum: {image.min()}")
    print(f"Maximum: {image.max()}")
    print(f"Mean: {image.mean():.4f}")
    print(f"Std: {image.std():.4f}")

    print("\n=== TRANSFORMATION COMPARISON ===")

    output = plot_transformation_comparison(
        image,
        row["filename"],
    )

    print("\n=== SUMMARY ===")

    print("Processed images: 1")

    print(
        "Processed configurations:",
        len(TRANSFORMATIONS),
    )

    print("Display range: 0-255")
    print("Additional display transformation: None")
    print("Original image preserved: PASS")
    print("Ground truth access: Not required")

    print("\n=== OUTPUT ===")
    print(output)

    print(
        "\nTransformation visualization: PASS"
    )


if __name__ == "__main__":
    main()
