
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import tifffile


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT / "data" / "Fluo-N2DH-GOWT1"
)

FIGURES_PATH = PROJECT_ROOT / "outputs" / "figures"


def load_image(image_path: Path) -> np.ndarray:
    """Read a grayscale TIFF image."""

    image = tifffile.imread(image_path)

    if image.ndim != 2:
        raise ValueError(
            f"Expected a 2D grayscale image: {image_path}"
        )

    return image


def analyze_image(image: np.ndarray) -> dict:
    """Calculate basic pixel intensity statistics."""

    return {
        "shape": image.shape,
        "dtype": str(image.dtype),
        "pixel_count": image.size,
        "minimum": int(image.min()),
        "maximum": int(image.max()),
        "mean": float(image.mean()),
        "median": float(np.median(image)),
        "std": float(image.std()),
        "p01": float(np.percentile(image, 1)),
        "p05": float(np.percentile(image, 5)),
        "p25": float(np.percentile(image, 25)),
        "p75": float(np.percentile(image, 75)),
        "p95": float(np.percentile(image, 95)),
        "p99": float(np.percentile(image, 99)),
    }



def plot_image_and_histogram(
    image: np.ndarray,
    image_name: str,
) -> Path:
    """Save original image, linear and logarithmic histograms."""

    FIGURES_PATH.mkdir(parents=True, exist_ok=True)

    if image.dtype != np.uint8:
        raise ValueError("This histogram expects an 8-bit image.")

    histogram = np.bincount(
        image.ravel(),
        minlength=256,
    )

    intensities = np.arange(256)

    fig, axes = plt.subplots(1, 3, figsize=(19, 6))

    # Original image
    axes[0].imshow(
        image,
        cmap="gray",
        vmin=0,
        vmax=255,
    )

    axes[0].set_title(f"Original Image: {image_name}")
    axes[0].axis("off")

    # Linear histogram
    axes[1].bar(
        intensities,
        histogram,
        color="gray",
        width=1.0,
    )

    axes[1].set_title("Linear Histogram")
    axes[1].set_xlabel("Pixel Intensity")
    axes[1].set_ylabel("Frequency")
    axes[1].set_xlim(0, 255)
    axes[1].grid(alpha=0.2)

    # Logarithmic histogram
    axes[2].bar(
        intensities,
        histogram,
        color="gray",
        width=1.0,
    )

    axes[2].set_yscale("log")
    axes[2].set_title("Logarithmic Histogram")
    axes[2].set_xlabel("Pixel Intensity")
    axes[2].set_ylabel("Frequency (Log Scale)")
    axes[2].set_xlim(0, 255)
    axes[2].grid(alpha=0.2)

    fig.tight_layout()

    output_path = FIGURES_PATH / "first_image_analysis.png"

    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    return output_path



def main():
    sequence_path = DATASET_PATH / "01"

    image_paths = sorted(sequence_path.glob("t*.tif"))

    if not image_paths:
        raise FileNotFoundError(
            f"No TIFF images found in {sequence_path}"
        )

    image_path = image_paths[0]
    image = load_image(image_path)

    print("=== DATASET INFORMATION ===")
    print(f"Sequence: 01")
    print(f"Number of images: {len(image_paths)}")
    print(f"Selected image: {image_path.name}")

    print("\n=== IMAGE STATISTICS ===")

    statistics = analyze_image(image)

    for key, value in statistics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    figure_path = plot_image_and_histogram(
        image,
        image_path.name,
    )

    print("\n=== OUTPUT ===")
    print(figure_path)


if __name__ == "__main__":
    main()
