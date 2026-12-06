
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from skimage.color import label2rgb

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


BASELINE_CONNECTIVITY = 8

BASELINE_OUTPUT_PATH = (
    FIGURES_PATH / "baseline"
)


@dataclass
class BaselineResult:
    threshold: float
    binary_mask: np.ndarray
    labels: np.ndarray
    cell_count: int


def otsu_threshold(
    image: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Apply automatic global Otsu thresholding."""

    if image.ndim != 2:
        raise ValueError(
            "Expected a grayscale image."
        )

    if image.size == 0:
        raise ValueError(
            "Image must not be empty."
        )

    if image.dtype != np.uint8:
        raise ValueError(
            "Expected an 8-bit image."
        )

    threshold, binary_mask = cv2.threshold(
        image,
        0,
        255,
        cv2.THRESH_BINARY | cv2.THRESH_OTSU,
    )

    return float(threshold), binary_mask


def count_connected_components(
    binary_mask: np.ndarray,
) -> tuple[int, np.ndarray]:
    """Count foreground connected components."""

    if binary_mask.ndim != 2:
        raise ValueError(
            "Binary mask must be two-dimensional."
        )

    if binary_mask.size == 0:
        raise ValueError(
            "Binary mask must not be empty."
        )

    if binary_mask.dtype != np.uint8:
        raise ValueError(
            "Binary mask must have uint8 dtype."
        )

    if not np.isin(
        binary_mask,
        [0, 255],
    ).all():
        raise ValueError(
            "Binary mask must contain only 0 and 255."
        )

    number_of_labels, labels = (
        cv2.connectedComponents(
            binary_mask,
            connectivity=BASELINE_CONNECTIVITY,
            ltype=cv2.CV_32S,
        )
    )

    cell_count = number_of_labels - 1

    return int(cell_count), labels


def run_baseline(
    image: np.ndarray,
) -> BaselineResult:
    """Execute the fixed baseline pipeline."""

    threshold, binary_mask = (
        otsu_threshold(image)
    )

    cell_count, labels = (
        count_connected_components(
            binary_mask
        )
    )

    return BaselineResult(
        threshold=threshold,
        binary_mask=binary_mask,
        labels=labels,
        cell_count=cell_count,
    )


def plot_baseline_result(
    image: np.ndarray,
    result: BaselineResult,
    image_name: str,
) -> Path:
    """Visualize baseline segmentation results."""

    BASELINE_OUTPUT_PATH.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig, axes = plt.subplots(
        1,
        4,
        figsize=(20, 5.5),
    )

    axes[0].imshow(
        image,
        cmap="gray",
        vmin=0,
        vmax=255,
    )

    axes[0].set_title("Original Image")
    axes[0].axis("off")

    histogram = np.bincount(
        image.ravel(),
        minlength=256,
    )

    axes[1].bar(
        np.arange(256),
        histogram,
        color="gray",
        width=1.0,
    )

    axes[1].set_yscale("log")

    axes[1].axvline(
        result.threshold,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Otsu T = {result.threshold:.0f}",
    )

    axes[1].set_xlim(-0.5, 255.5)
    axes[1].set_title("Histogram and Threshold")
    axes[1].set_xlabel("Pixel Intensity")
    axes[1].set_ylabel("Frequency (Log Scale)")
    axes[1].legend()

    axes[2].imshow(
        result.binary_mask,
        cmap="gray",
        vmin=0,
        vmax=255,
    )

    axes[2].set_title("Otsu Binary Mask")
    axes[2].axis("off")

    colored_labels = label2rgb(
        result.labels,
        bg_label=0,
        bg_color=(0, 0, 0),
    )

    axes[3].imshow(colored_labels)

    axes[3].set_title(
        f"Connected Components: "
        f"{result.cell_count}"
    )

    axes[3].axis("off")

    fig.suptitle(
        f"Baseline: Otsu + Connected Components "
        f"| {image_name}",
        fontsize=15,
        fontweight="bold",
    )

    fig.tight_layout()

    output_path = (
        BASELINE_OUTPUT_PATH
        / f"{Path(image_name).stem}_baseline.png"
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
        selection["data_group"] == "development"
    ].sort_values("frame")

    row = development.iloc[0]

    image_path = (
        DATASET_PATH
        / row["sequence"]
        / row["filename"]
    )

    image = load_image(image_path)

    result = run_baseline(image)

    foreground_pixels = int(
        np.count_nonzero(
            result.binary_mask
        )
    )

    foreground_ratio = (
        foreground_pixels / image.size
    )

    print("\n=== BASELINE CONFIGURATION ===")
    print("Method: Otsu + Connected Components")
    print(f"Connectivity: {BASELINE_CONNECTIVITY}")
    print("Intensity transformation: None")
    print("Filtering: None")
    print("Morphology: None")
    print("Area filtering: None")

    print("\n=== BASELINE RESULT ===")
    print(f"Sequence: {row['sequence']}")
    print(f"Image: {row['filename']}")
    print(f"Data group: {row['data_group']}")
    print(f"Otsu threshold: {result.threshold:.2f}")
    print(f"Foreground pixels: {foreground_pixels}")
    print(f"Foreground ratio: {foreground_ratio:.4%}")
    print(f"Predicted cell count: {result.cell_count}")

    figure_path = plot_baseline_result(
        image,
        result,
        row["filename"],
    )

    print("\n=== OUTPUT ===")
    print(figure_path)


if __name__ == "__main__":
    main()
