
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

from src.filters import (
    FILTERS,
    FilterSpec,
    apply_filter,
)


OUTPUT_DIR = FIGURES_PATH / "filters"

DISPLAY_NAMES = {
    "identity": "Original / Identity",
    "mean": "Mean Filter",
    "gaussian": "Gaussian Filter",
    "median": "Median Filter",
    "bilateral": "Bilateral Filter",
    "non_local_means": "Non-local Means",
}


def format_filter_title(
    spec: FilterSpec,
) -> str:
    """Create a descriptive filter title."""

    parameters = dict(spec.parameters)

    title = (
        f"{spec.experiment_id} | "
        f"{DISPLAY_NAMES[spec.method]}"
    )

    if spec.method == "identity":

        title += "\nNo filtering"

    elif spec.method in (
        "mean",
        "median",
    ):

        kernel = parameters["kernel_size"]

        title += (
            f"\nKernel: {kernel}x{kernel}"
        )

    elif spec.method == "gaussian":

        kernel = parameters["kernel_size"]
        sigma = parameters["sigma"]

        title += (
            f"\nKernel: {kernel}x{kernel}"
            f" | Sigma: {sigma:g}"
        )

    elif spec.method == "bilateral":

        diameter = parameters["diameter"]

        sigma_color = parameters[
            "sigma_color"
        ]

        sigma_space = parameters[
            "sigma_space"
        ]

        title += (
            f"\nd={diameter} | "
            f"SigmaColor={sigma_color:g} | "
            f"SigmaSpace={sigma_space:g}"
        )

    elif spec.method == "non_local_means":

        h = parameters["h"]

        template = parameters[
            "template_window"
        ]

        search = parameters[
            "search_window"
        ]

        title += (
            f"\nh={h:g} | "
            f"Template={template} | "
            f"Search={search}"
        )

    return title


def get_center_crop(
    image: np.ndarray,
    crop_size: int = 512,
) -> np.ndarray:
    """Return a fixed central image region."""

    height, width = image.shape

    if (
        crop_size <= 0
        or crop_size > height
        or crop_size > width
    ):
        raise ValueError(
            "Invalid crop size."
        )

    y_start = (height - crop_size) // 2

    x_start = (width - crop_size) // 2

    return image[
        y_start:y_start + crop_size,
        x_start:x_start + crop_size,
    ]


def generate_filtered_images(
    image: np.ndarray,
) -> dict[str, np.ndarray]:
    """Generate all independent filter outputs."""

    original = image.copy()

    results = {}

    for spec in FILTERS:

        filtered = apply_filter(
            image,
            spec,
        )

        np.testing.assert_array_equal(
            image,
            original,
        )

        if np.shares_memory(
            filtered,
            image,
        ):
            raise RuntimeError(
                "Filtered image shares input memory."
            )

        difference = np.abs(
            filtered.astype(np.float64)
            - image.astype(np.float64)
        )

        results[
            spec.experiment_id
        ] = filtered

        print(
            f"{spec.experiment_id} | "
            f"{spec.method:<18} | "
            f"min={filtered.min():3d} | "
            f"max={filtered.max():3d} | "
            f"mean={filtered.mean():8.4f} | "
            f"std={filtered.std():8.4f} | "
            f"mean_abs_change="
            f"{difference.mean():8.4f} | "
            "PASS"
        )

    if len(results) != len(FILTERS):

        raise RuntimeError(
            "Incomplete filter output registry."
        )

    np.testing.assert_array_equal(
        image,
        original,
    )

    return results


def plot_filter_comparison(
    filtered_images: dict[str, np.ndarray],
    image_name: str,
    crop_size: int | None = None,
):
    """Plot full or cropped filter comparisons."""

    columns = 4

    rows = (
        len(FILTERS) + columns - 1
    ) // columns

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(20, 5.2 * rows),
        squeeze=False,
        layout="constrained",
    )

    axes = axes.ravel()

    for ax, spec in zip(
        axes,
        FILTERS,
    ):

        filtered = filtered_images[
            spec.experiment_id
        ]

        if crop_size is None:

            displayed = filtered

        else:

            displayed = get_center_crop(
                filtered,
                crop_size,
            )

        ax.imshow(
            displayed,
            cmap="gray",
            vmin=0,
            vmax=255,
            interpolation="nearest",
        )

        ax.set_title(
            format_filter_title(spec),
            fontsize=11,
            pad=8,
        )

        ax.set_xlabel(
            f"Min: {displayed.min()} | "
            f"Max: {displayed.max()} | "
            f"Mean: {displayed.mean():.2f} | "
            f"Std: {displayed.std():.2f}",
            fontsize=9,
            labelpad=5,
        )

        ax.set_xticks([])
        ax.set_yticks([])

        for spine in ax.spines.values():

            spine.set_visible(False)

    for ax in axes[len(FILTERS):]:

        ax.axis("off")

    if crop_size is None:

        comparison_type = "Full Image"

        output_suffix = "full"

    else:

        comparison_type = (
            f"Central Region "
            f"{crop_size}x{crop_size}"
        )

        output_suffix = (
            f"zoom_{crop_size}"
        )

    fig.suptitle(
        f"Image Filtering Comparison | "
        f"{image_name}\n"
        f"{comparison_type} | "
        "Fixed Intensity Scale: 0-255",
        fontsize=19,
        fontweight="bold",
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
        / (
            f"{image_stem}_filters_"
            f"{output_suffix}.png"
        )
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

    row = development.iloc[0]

    if (
        row["sequence"] != "01"
        or row["data_group"] != "development"
    ):

        raise PermissionError(
            "Only development images are permitted."
        )

    image = load_image(
        DATASET_PATH
        / row["sequence"]
        / row["filename"]
    )

    original = image.copy()

    print("\n=== SOURCE IMAGE ===")

    print(f"Sequence: {row['sequence']}")
    print(f"Image: {row['filename']}")
    print(f"Data group: {row['data_group']}")

    print("Shape:", image.shape)
    print("Dtype:", image.dtype)

    print(
        f"Mean: {image.mean():.4f}"
    )

    print(
        f"Std: {image.std():.4f}"
    )

    print("\n=== FILTER COMPARISON ===")

    filtered_images = (
        generate_filtered_images(image)
    )

    full_output = plot_filter_comparison(
        filtered_images,
        row["filename"],
    )

    zoom_output = plot_filter_comparison(
        filtered_images,
        row["filename"],
        crop_size=512,
    )

    np.testing.assert_array_equal(
        filtered_images["FL-000"],
        original,
    )

    np.testing.assert_array_equal(
        image,
        original,
    )

    print("\n=== OUTPUTS ===")

    print(full_output)
    print(zoom_output)

    print("\n=== SUMMARY ===")

    print("Processed development images: 1")

    print(
        "Filter configurations:",
        len(filtered_images),
    )

    print("Generated figures: 2")
    print("Display range: 0-255")
    print("Zoom region: 512x512")

    print(
        "Additional intensity transformation: None"
    )

    print("Validation images processed: 0")
    print("Test images processed: 0")
    print("Ground truth access: Not required")
    print("Identity reproduction: PASS")
    print("Original image preserved: PASS")

    print("\nFilter visualization: PASS")


if __name__ == "__main__":
    main()
