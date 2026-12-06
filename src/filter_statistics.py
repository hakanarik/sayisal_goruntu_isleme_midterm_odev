
import json

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from skimage.metrics import structural_similarity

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

from src.transformations import validate_image

from src.filters import (
    FILTERS,
    apply_filter,
)


OUTPUT_DIR = FIGURES_PATH / "filters"

STATISTICS_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "filter_image_statistics.csv"
)

SUMMARY_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "filter_statistics_summary.csv"
)

BACKGROUND_BLOCK_SIZE = 32
BACKGROUND_FRACTION = 0.25

HIGHPASS_SIGMA = 1.0
EDGE_SIGMA = 1.5
EDGE_PERCENTILE = 95.0
LOCAL_CONTRAST_SIGMA = 3.0

EPSILON = 1e-12


def validate_image_pair(original, filtered):

    validate_image(original)
    validate_image(filtered)

    if original.shape != filtered.shape:
        raise ValueError(
            "Image dimensions must match."
        )


def select_background_mask(
    image: np.ndarray,
    block_size: int = BACKGROUND_BLOCK_SIZE,
    fraction: float = BACKGROUND_FRACTION,
) -> np.ndarray:
    """Select fixed low-intensity background proxy blocks."""

    validate_image(image)

    if (
        not isinstance(block_size, int)
        or isinstance(block_size, bool)
        or block_size < 1
    ):
        raise ValueError(
            "Block size must be a positive integer."
        )

    if not (
        np.isfinite(fraction)
        and 0 < fraction <= 1
    ):
        raise ValueError(
            "Fraction must be within (0, 1]."
        )

    height, width = image.shape

    rows = height // block_size
    columns = width // block_size

    if rows == 0 or columns == 0:
        raise ValueError(
            "Image is smaller than block size."
        )

    usable_height = rows * block_size
    usable_width = columns * block_size

    cropped = image[
        :usable_height,
        :usable_width,
    ]

    blocks = cropped.reshape(
        rows,
        block_size,
        columns,
        block_size,
    )

    block_means = blocks.mean(
        axis=(1, 3)
    )

    total_blocks = rows * columns

    selected_count = max(
        1,
        int(np.ceil(total_blocks * fraction)),
    )

    ordered = np.argsort(
        block_means.ravel(),
        kind="stable",
    )

    selected = ordered[
        :selected_count
    ]

    mask = np.zeros(
        image.shape,
        dtype=bool,
    )

    for index in selected:

        row, column = divmod(
            int(index),
            columns,
        )

        y = row * block_size
        x = column * block_size

        mask[
            y:y + block_size,
            x:x + block_size,
        ] = True

    return mask


def gaussian_smooth(
    image: np.ndarray,
    sigma: float,
) -> np.ndarray:
    """Gaussian smoothing without uint8 quantization."""

    values = image.astype(
        np.float64,
        copy=False,
    )

    return cv2.GaussianBlur(
        values,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma,
        borderType=cv2.BORDER_REFLECT_101,
    )


def calculate_highpass_rms(
    image: np.ndarray,
    mask: np.ndarray,
) -> float:
    """Measure high-frequency fluctuations."""

    values = image.astype(
        np.float64,
        copy=False,
    )

    residual = (
        values
        - gaussian_smooth(
            values,
            HIGHPASS_SIGMA,
        )
    )

    return float(
        np.sqrt(
            np.mean(
                residual[mask] ** 2
            )
        )
    )


def calculate_gradients(
    image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate smoothed Sobel gradients."""

    smoothed = gaussian_smooth(
        image,
        EDGE_SIGMA,
    )

    gx = cv2.Sobel(
        smoothed,
        cv2.CV_64F,
        1,
        0,
        ksize=3,
        scale=1 / 8,
        borderType=cv2.BORDER_REFLECT_101,
    )

    gy = cv2.Sobel(
        smoothed,
        cv2.CV_64F,
        0,
        1,
        ksize=3,
        scale=1 / 8,
        borderType=cv2.BORDER_REFLECT_101,
    )

    magnitude = np.hypot(
        gx,
        gy,
    )

    return gx, gy, magnitude


def select_edge_mask(
    magnitude: np.ndarray,
) -> np.ndarray:
    """Select strong gradient proxy regions."""

    positive = magnitude[
        magnitude > EPSILON
    ]

    if positive.size == 0:

        return np.zeros(
            magnitude.shape,
            dtype=bool,
        )

    threshold = np.percentile(
        positive,
        EDGE_PERCENTILE,
    )

    return (
        (magnitude >= threshold)
        & (magnitude > EPSILON)
    )


def calculate_laplacian_variance(
    image: np.ndarray,
) -> float:

    values = image.astype(
        np.float64,
        copy=False,
    )

    laplacian = cv2.Laplacian(
        values,
        cv2.CV_64F,
        ksize=1,
        borderType=cv2.BORDER_REFLECT_101,
    )

    return float(
        laplacian.var()
    )


def calculate_local_contrast(
    image: np.ndarray,
) -> float:
    """Mean normalized local standard deviation."""

    values = (
        image.astype(np.float64)
        / 255.0
    )

    local_mean = gaussian_smooth(
        values,
        LOCAL_CONTRAST_SIGMA,
    )

    local_mean_squared = gaussian_smooth(
        values ** 2,
        LOCAL_CONTRAST_SIGMA,
    )

    variance = np.maximum(
        local_mean_squared
        - local_mean ** 2,
        0.0,
    )

    return float(
        np.sqrt(variance).mean()
    )


def calculate_retention(
    original: float,
    filtered: float,
) -> float:

    if original <= EPSILON:
        return np.nan

    return float(
        100.0 * filtered / original
    )


def calculate_reduction(
    original: float,
    filtered: float,
) -> float:

    if original <= EPSILON:
        return np.nan

    return float(
        100.0
        * (1.0 - filtered / original)
    )


def calculate_edge_similarity(
    original_gradients,
    filtered_gradients,
    edge_mask,
) -> float:
    """Cosine similarity of fixed-region gradient vectors."""

    if not edge_mask.any():
        return np.nan

    original_x, original_y, _ = (
        original_gradients
    )

    filtered_x, filtered_y, _ = (
        filtered_gradients
    )

    ax = original_x[edge_mask]
    ay = original_y[edge_mask]

    bx = filtered_x[edge_mask]
    by = filtered_y[edge_mask]

    numerator = float(
        np.dot(ax, bx)
        + np.dot(ay, by)
    )

    original_norm = float(
        np.sqrt(
            np.dot(ax, ax)
            + np.dot(ay, ay)
        )
    )

    filtered_norm = float(
        np.sqrt(
            np.dot(bx, bx)
            + np.dot(by, by)
        )
    )

    denominator = (
        original_norm
        * filtered_norm
    )

    if denominator <= EPSILON:
        return np.nan

    return float(
        np.clip(
            numerator / denominator,
            -1.0,
            1.0,
        )
    )


def prepare_reference_regions(
    image: np.ndarray,
) -> dict:
    """Prepare fixed diagnostic regions from the input."""

    validate_image(image)

    background_mask = (
        select_background_mask(image)
    )

    gradients = calculate_gradients(
        image
    )

    edge_mask = select_edge_mask(
        gradients[2]
    )

    background = image[
        background_mask
    ].astype(np.float64)

    edge_strength = (
        float(
            gradients[2][edge_mask].mean()
        )
        if edge_mask.any()
        else np.nan
    )

    return {
        "background_mask": background_mask,
        "edge_mask": edge_mask,
        "gradients": gradients,

        "background_std": float(
            background.std()
        ),

        "highpass_rms": calculate_highpass_rms(
            image,
            background_mask,
        ),

        "edge_strength": edge_strength,

        "local_contrast": (
            calculate_local_contrast(image)
        ),

        "laplacian_variance": (
            calculate_laplacian_variance(image)
        ),

        "rms_contrast": float(
            image.std() / 255.0
        ),
    }


def calculate_filter_statistics(
    original: np.ndarray,
    filtered: np.ndarray,
    regions: dict,
) -> dict:
    """Evaluate a filter without ground truth."""

    validate_image_pair(
        original,
        filtered,
    )

    background_mask = regions[
        "background_mask"
    ]

    edge_mask = regions[
        "edge_mask"
    ]

    if (
        background_mask.shape
        != original.shape
        or edge_mask.shape
        != original.shape
    ):
        raise ValueError(
            "Diagnostic mask dimensions must match."
        )

    if not background_mask.any():
        raise ValueError(
            "Background mask must not be empty."
        )

    background = filtered[
        background_mask
    ].astype(np.float64)

    background_std = float(
        background.std()
    )

    highpass_rms = (
        calculate_highpass_rms(
            filtered,
            background_mask,
        )
    )

    gradients = calculate_gradients(
        filtered
    )

    edge_strength = (
        float(
            gradients[2][edge_mask].mean()
        )
        if edge_mask.any()
        else np.nan
    )

    edge_similarity = (
        calculate_edge_similarity(
            regions["gradients"],
            gradients,
            edge_mask,
        )
    )

    local_contrast = (
        calculate_local_contrast(
            filtered
        )
    )

    laplacian_variance = (
        calculate_laplacian_variance(
            filtered
        )
    )

    rms_contrast = float(
        filtered.std() / 255.0
    )

    difference = np.abs(
        original.astype(np.float64)
        - filtered.astype(np.float64)
    )

    ssim = structural_similarity(
        original,
        filtered,
        data_range=255,
    )

    return {
        "background_pixel_count": int(
            background_mask.sum()
        ),

        "edge_pixel_count": int(
            edge_mask.sum()
        ),

        "mean_intensity": float(
            filtered.mean()
        ),

        "std": float(
            filtered.std()
        ),

        "background_mean": float(
            background.mean()
        ),

        "background_std": background_std,

        "background_std_reduction_pct": (
            calculate_reduction(
                regions["background_std"],
                background_std,
            )
        ),

        "highpass_rms": highpass_rms,

        "highpass_reduction_pct": (
            calculate_reduction(
                regions["highpass_rms"],
                highpass_rms,
            )
        ),

        "edge_strength": edge_strength,

        "edge_strength_retention_pct": (
            calculate_retention(
                regions["edge_strength"],
                edge_strength,
            )
        ),

        "edge_cosine_similarity": (
            edge_similarity
        ),

        "laplacian_variance": (
            laplacian_variance
        ),

        "laplacian_retention_pct": (
            calculate_retention(
                regions["laplacian_variance"],
                laplacian_variance,
            )
        ),

        "rms_contrast": rms_contrast,

        "rms_contrast_retention_pct": (
            calculate_retention(
                regions["rms_contrast"],
                rms_contrast,
            )
        ),

        "local_contrast": (
            local_contrast
        ),

        "local_contrast_retention_pct": (
            calculate_retention(
                regions["local_contrast"],
                local_contrast,
            )
        ),

        "ssim": float(ssim),

        "mean_absolute_pixel_change": float(
            difference.mean()
        ),

        "changed_pixel_ratio_pct": float(
            100.0
            * np.count_nonzero(difference)
            / original.size
        ),
    }


def analyze_development_images(
    selection: pd.DataFrame,
    inventory: pd.DataFrame,
) -> pd.DataFrame:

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

    for row in development.itertuples():

        if (
            row.sequence != "01"
            or row.data_group != "development"
        ):
            raise PermissionError(
                "Only development images permitted."
            )

        image = load_image(
            DATASET_PATH
            / row.sequence
            / row.filename
        )

        original = image.copy()

        regions = prepare_reference_regions(
            image
        )

        print(f"\n=== {row.filename} ===")

        for spec in FILTERS:

            filtered = apply_filter(
                image,
                spec,
            )

            statistics = (
                calculate_filter_statistics(
                    original=image,
                    filtered=filtered,
                    regions=regions,
                )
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

                    "sequence": row.sequence,
                    "frame": row.frame,
                    "filename": row.filename,
                    "data_group": row.data_group,
                    "seed": row.seed,

                    **statistics,
                }
            )

            print(
                f"{spec.experiment_id} | "
                f"HP Reduction="
                f"{statistics['highpass_reduction_pct']:7.2f}% | "
                f"Edge Retention="
                f"{statistics['edge_strength_retention_pct']:7.2f}% | "
                f"SSIM={statistics['ssim']:.6f} | "
                f"MAPC="
                f"{statistics['mean_absolute_pixel_change']:.4f}"
            )

            np.testing.assert_array_equal(
                image,
                original,
            )

    results = pd.DataFrame(records)

    if len(results) != (
        len(development) * len(FILTERS)
    ):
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
            "Duplicate filter records."
        )

    return results


def verify_identity(
    results: pd.DataFrame,
) -> None:
    """Verify identity diagnostics."""

    identity = results[
        results["experiment_id"] == "FL-000"
    ]

    if len(identity) != 10:
        raise RuntimeError(
            "Missing identity records."
        )

    expected = {
        "background_std_reduction_pct": 0.0,
        "highpass_reduction_pct": 0.0,
        "edge_strength_retention_pct": 100.0,
        "edge_cosine_similarity": 1.0,
        "laplacian_retention_pct": 100.0,
        "rms_contrast_retention_pct": 100.0,
        "local_contrast_retention_pct": 100.0,
        "ssim": 1.0,
        "mean_absolute_pixel_change": 0.0,
        "changed_pixel_ratio_pct": 0.0,
    }

    for column, value in expected.items():

        values = identity[
            column
        ].dropna().to_numpy()

        np.testing.assert_allclose(
            values,
            value,
            atol=1e-8,
            rtol=1e-8,
        )

        if column in (
            "ssim",
            "mean_absolute_pixel_change",
            "changed_pixel_ratio_pct",
        ):
            if len(values) != 10:
                raise RuntimeError(
                    f"Missing identity values: {column}"
                )

    print("\nIdentity diagnostics: PASS")


SUMMARY_METRICS = [
    "background_std",
    "background_std_reduction_pct",
    "highpass_rms",
    "highpass_reduction_pct",
    "edge_strength",
    "edge_strength_retention_pct",
    "edge_cosine_similarity",
    "laplacian_variance",
    "laplacian_retention_pct",
    "rms_contrast",
    "rms_contrast_retention_pct",
    "local_contrast",
    "local_contrast_retention_pct",
    "ssim",
    "mean_absolute_pixel_change",
    "changed_pixel_ratio_pct",
]


def summarize_statistics(
    results: pd.DataFrame,
) -> pd.DataFrame:

    records = []

    for spec in FILTERS:

        group = results[
            results["experiment_id"]
            == spec.experiment_id
        ]

        if len(group) != 10:
            raise RuntimeError(
                f"Incomplete filter analysis: "
                f"{spec.experiment_id}"
            )

        record = {
            "experiment_id": (
                spec.experiment_id
            ),
            "method": spec.method,

            "parameters": json.dumps(
                dict(spec.parameters),
                sort_keys=True,
            ),

            "image_count": len(group),
        }

        for metric in SUMMARY_METRICS:

            record[
                f"mean_{metric}"
            ] = float(
                group[metric].mean()
            )

            record[
                f"valid_{metric}_count"
            ] = int(
                group[metric].notna().sum()
            )

        records.append(record)

    return pd.DataFrame(records)


def plot_reference_regions(
    image: np.ndarray,
    filename: str,
):
    """Visual audit of diagnostic masks."""

    regions = prepare_reference_regions(
        image
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(16, 6),
        layout="constrained",
    )

    # Gamma is for display only.
    displayed = np.sqrt(
        image.astype(np.float64) / 255.0
    )

    axes[0].imshow(
        displayed,
        cmap="gray",
        vmin=0,
        vmax=1,
    )

    axes[0].set_title(
        "Original Image\nDisplay Gamma=0.5"
    )

    for ax, key, title, color in [
        (
            axes[1],
            "background_mask",
            "Background Proxy Regions",
            (0.1, 0.8, 0.3),
        ),
        (
            axes[2],
            "edge_mask",
            "Strong Gradient Regions",
            (0.1, 0.8, 1.0),
        ),
    ]:

        mask = regions[key]

        overlay = np.zeros(
            (*image.shape, 4),
            dtype=np.float32,
        )

        overlay[mask, :3] = color

        overlay[mask, 3] = 0.55

        ax.imshow(
            displayed,
            cmap="gray",
            vmin=0,
            vmax=1,
        )

        ax.imshow(overlay)

        ax.set_title(
            f"{title}\n"
            f"Pixels: {mask.sum():,}"
        )

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        f"Filter Diagnostic Regions | {filename}",
        fontsize=16,
        fontweight="bold",
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = (
        OUTPUT_DIR
        / (
            filename.rsplit(".", 1)[0]
            + "_diagnostic_regions.png"
        )
    )

    fig.savefig(
        output,
        dpi=200,
        facecolor="white",
        bbox_inches="tight",
    )

    plt.close(fig)

    return output


def plot_statistics(
    summary: pd.DataFrame,
):
    """Compare filter diagnostic metrics."""

    configurations = [
        (
            "mean_highpass_reduction_pct",
            "A. High-pass RMS Reduction",
            "Reduction (%)",
            None,
        ),
        (
            "mean_edge_strength_retention_pct",
            "B. Edge Strength Retention",
            "Retention (%)",
            100,
        ),
        (
            "mean_edge_cosine_similarity",
            "C. Edge Gradient Similarity",
            "Cosine Similarity",
            1,
        ),
        (
            "mean_ssim",
            "D. Structural Similarity",
            "SSIM",
            1,
        ),
        (
            "mean_local_contrast_retention_pct",
            "E. Local Contrast Retention",
            "Retention (%)",
            100,
        ),
        (
            "mean_mean_absolute_pixel_change",
            "F. Mean Absolute Pixel Change",
            "Intensity Levels",
            None,
        ),
    ]

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(21, 12),
        layout="constrained",
    )

    for ax, config in zip(
        axes.ravel(),
        configurations,
    ):

        column, title, xlabel, reference = (
            config
        )

        ax.barh(
            summary["experiment_id"],
            summary[column],
            color="#648FC1",
        )

        if reference is not None:

            ax.axvline(
                reference,
                color="black",
                linestyle="--",
                alpha=0.65,
            )

        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.invert_yaxis()

        ax.grid(
            axis="x",
            alpha=0.2,
        )

        ax.set_axisbelow(True)

    fig.suptitle(
        "Filter Image Quality Diagnostics\n"
        "Mean Results Across 10 Development Images",
        fontsize=18,
        fontweight="bold",
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = (
        OUTPUT_DIR
        / "filter_statistics_comparison.png"
    )

    fig.savefig(
        output,
        dpi=200,
        facecolor="white",
        bbox_inches="tight",
    )

    plt.close(fig)

    return output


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

    print("=== FILTER IMAGE STATISTICS ===")

    results = analyze_development_images(
        selection,
        inventory,
    )

    verify_identity(results)

    summary = summarize_statistics(
        results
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

    first = (
        selection[
            selection["data_group"]
            == "development"
        ]
        .sort_values("frame")
        .iloc[0]
    )

    image = load_image(
        DATASET_PATH
        / first["sequence"]
        / first["filename"]
    )

    regions_figure = plot_reference_regions(
        image,
        first["filename"],
    )

    statistics_figure = plot_statistics(
        summary
    )

    print("\n=== FILTER STATISTICS SUMMARY ===")

    columns = [
        "experiment_id",
        "method",
        "image_count",
        "mean_background_std_reduction_pct",
        "mean_highpass_reduction_pct",
        "mean_edge_strength_retention_pct",
        "mean_edge_cosine_similarity",
        "mean_ssim",
        "mean_mean_absolute_pixel_change",
    ]

    print(
        summary[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n=== OUTPUTS ===")

    print(STATISTICS_PATH)
    print(SUMMARY_PATH)
    print(regions_figure)
    print(statistics_figure)

    print("\n=== SUMMARY ===")

    print("Development images: 10")
    print("Filter configurations:", len(FILTERS))
    print("Analysis records:", len(results))
    print("Summary records:", len(summary))
    print("Generated figures: 2")
    print("Validation images processed: 0")
    print("Test images processed: 0")
    print("Ground truth access: Not required")
    print("Segmentations performed: 0")
    print("Original images preserved: PASS")

    print("\nFilter statistics: PASS")


if __name__ == "__main__":
    main()
