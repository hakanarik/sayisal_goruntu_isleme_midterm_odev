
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

from src.ground_truth import (
    REFERENCE_OUTPUT_PATH,
    read_reference_mask,
    count_reference_cells,
)

from src.selection import (
    INVENTORY_PATH,
    OUTPUT_PATH as SELECTION_PATH,
    validate_selection,
)


AUDIT_OUTPUT_PATH = (
    FIGURES_PATH / "ground_truth"
)

IMAGES_PER_PAGE = 5

DISPLAY_GAMMA = 0.5

BOUNDARY_COLOR = "#00E5FF"


def prepare_display_image(
    image: np.ndarray,
) -> np.ndarray:
    """Enhance visibility for visual inspection only."""

    normalized = (
        image.astype(np.float64) / 255.0
    )

    return np.power(
        normalized,
        DISPLAY_GAMMA,
    )


def draw_reference_overlay(
    ax,
    display_image: np.ndarray,
    mask: np.ndarray,
) -> None:
    """Draw reference boundaries and cell identifiers."""

    ax.imshow(
        display_image,
        cmap="gray",
        vmin=0,
        vmax=1,
    )

    boundaries = find_boundaries(
        mask,
        mode="inner",
        background=0,
    )

    boundary_overlay = np.ma.masked_where(
        ~boundaries,
        boundaries.astype(np.uint8),
    )

    ax.imshow(
        boundary_overlay,
        cmap=ListedColormap(
            [BOUNDARY_COLOR]
        ),
        vmin=0,
        vmax=1,
        alpha=0.85,
        interpolation="nearest",
    )

    cell_ids = np.unique(mask)
    cell_ids = cell_ids[cell_ids > 0]

    for cell_id in cell_ids:

        y_coords, x_coords = np.where(
            mask == cell_id
        )

        center_x = x_coords.mean()
        center_y = y_coords.mean()

        ax.text(
            center_x,
            center_y,
            str(int(cell_id)),
            color="white",
            fontsize=7,
            fontweight="bold",
            ha="center",
            va="center",
            bbox={
                "facecolor": "black",
                "edgecolor": "none",
                "alpha": 0.65,
                "pad": 1,
            },
        )

    ax.axis("off")


def plot_reference_page(
    rows: pd.DataFrame,
    group: str,
    page_number: int,
    reference_lookup: dict,
):
    """Create a visual audit page."""

    if group not in {
        "development",
        "validation",
    }:
        raise PermissionError(
            "Test visualization is prohibited."
        )

    if not (
        (rows["sequence"] == "01").all()
        and (rows["data_group"] == group).all()
    ):
        raise PermissionError(
            "Invalid visualization data group."
        )

    fig, axes = plt.subplots(
        len(rows),
        2,
        figsize=(11, 4.8 * len(rows)),
        squeeze=False,
    )

    for index, row in enumerate(
        rows.itertuples()
    ):

        image_path = (
            DATASET_PATH
            / row.sequence
            / row.filename
        )

        image = load_image(image_path)

        mask = read_reference_mask(
            sequence=row.sequence,
            frame=row.frame,
            data_group=row.data_group,
            expected_shape=image.shape,
        )

        reference_count = (
            count_reference_cells(mask)
        )

        expected_count = reference_lookup[
            (
                row.sequence,
                row.frame,
                row.data_group,
            )
        ]

        if reference_count != expected_count:
            raise ValueError(
                f"Reference count mismatch: "
                f"{row.filename}"
            )

        display_image = prepare_display_image(
            image
        )

        axes[index, 0].imshow(
            display_image,
            cmap="gray",
            vmin=0,
            vmax=1,
        )

        axes[index, 0].set_title(
            f"{row.filename} | Original data "
            f"(display gamma=0.5)"
        )

        axes[index, 0].axis("off")

        draw_reference_overlay(
            axes[index, 1],
            display_image,
            mask,
        )

        axes[index, 1].set_title(
            f"{row.filename} | GT/TRA | "
            f"Reference count: {reference_count}"
        )

        print(
            f"PASS: {group} | "
            f"{row.filename} | "
            f"Reference count: {reference_count}"
        )

    fig.suptitle(
        f"Ground Truth Visual Audit - "
        f"{group.capitalize()} - "
        f"Page {page_number}",
        fontsize=16,
        fontweight="bold",
    )

    fig.tight_layout(
        rect=(0, 0, 1, 0.97)
    )

    AUDIT_OUTPUT_PATH.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        AUDIT_OUTPUT_PATH
        / f"{group}_{page_number:02d}.png"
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

    references = pd.read_csv(
        REFERENCE_OUTPUT_PATH,
        dtype={"sequence": str},
    )

    validate_selection(
        selection,
        inventory,
    )

    reference_keys = [
        "sequence",
        "frame",
        "data_group",
    ]

    if references.duplicated(
        reference_keys
    ).any():
        raise ValueError(
            "Duplicate reference records."
        )

    reference_lookup = {
        (
            row.sequence,
            row.frame,
            row.data_group,
        ): row.reference_count
        for row in references.itertuples()
    }

    outputs = []
    processed_count = 0

    for group in (
        "development",
        "validation",
    ):

        rows = selection[
            selection["data_group"] == group
        ].sort_values("frame")

        for start in range(
            0,
            len(rows),
            IMAGES_PER_PAGE,
        ):

            page_number = (
                start // IMAGES_PER_PAGE + 1
            )

            page_rows = rows.iloc[
                start:start + IMAGES_PER_PAGE
            ]

            output = plot_reference_page(
                rows=page_rows,
                group=group,
                page_number=page_number,
                reference_lookup=reference_lookup,
            )

            outputs.append(output)

            processed_count += len(page_rows)

    print("\n=== VISUAL AUDIT OUTPUT ===")

    for output in outputs:
        print(output)

    print("\n=== SUMMARY ===")
    print(f"Processed images: {processed_count}")
    print(f"Generated figures: {len(outputs)}")
    print("Ground truth visualization: PASS")


if __name__ == "__main__":
    main()
