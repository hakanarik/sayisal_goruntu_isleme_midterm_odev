
from dataclasses import dataclass

import cv2
import numpy as np

from src.transformations import validate_image


@dataclass(frozen=True)
class FilterSpec:
    """Immutable image filtering configuration."""

    experiment_id: str
    method: str
    parameters: tuple = ()


FILTERS = (
    FilterSpec(
        "FL-000", "identity"
    ),

    # Mean filters
    FilterSpec(
        "FL-001", "mean",
        (("kernel_size", 3),),
    ),
    FilterSpec(
        "FL-002", "mean",
        (("kernel_size", 5),),
    ),
    FilterSpec(
        "FL-003", "mean",
        (("kernel_size", 9),),
    ),

    # Gaussian filters
    FilterSpec(
        "FL-004", "gaussian",
        (
            ("kernel_size", 3),
            ("sigma", 0.8),
        ),
    ),
    FilterSpec(
        "FL-005", "gaussian",
        (
            ("kernel_size", 5),
            ("sigma", 1.2),
        ),
    ),
    FilterSpec(
        "FL-006", "gaussian",
        (
            ("kernel_size", 9),
            ("sigma", 2.0),
        ),
    ),

    # Median filters
    FilterSpec(
        "FL-007", "median",
        (("kernel_size", 3),),
    ),
    FilterSpec(
        "FL-008", "median",
        (("kernel_size", 5),),
    ),
    FilterSpec(
        "FL-009", "median",
        (("kernel_size", 9),),
    ),

    # Bilateral filters
    FilterSpec(
        "FL-010", "bilateral",
        (
            ("diameter", 5),
            ("sigma_color", 10.0),
            ("sigma_space", 3.0),
        ),
    ),
    FilterSpec(
        "FL-011", "bilateral",
        (
            ("diameter", 9),
            ("sigma_color", 20.0),
            ("sigma_space", 5.0),
        ),
    ),
    FilterSpec(
        "FL-012", "bilateral",
        (
            ("diameter", 9),
            ("sigma_color", 40.0),
            ("sigma_space", 7.0),
        ),
    ),

    # Non-local means filters
    FilterSpec(
        "FL-013", "non_local_means",
        (
            ("h", 3.0),
            ("template_window", 7),
            ("search_window", 21),
        ),
    ),
    FilterSpec(
        "FL-014", "non_local_means",
        (
            ("h", 7.0),
            ("template_window", 7),
            ("search_window", 21),
        ),
    ),
    FilterSpec(
        "FL-015", "non_local_means",
        (
            ("h", 12.0),
            ("template_window", 7),
            ("search_window", 21),
        ),
    ),
)


def validate_kernel_size(
    kernel_size: int,
) -> None:
    """Require an odd integer kernel size >= 3."""

    if (
        not isinstance(kernel_size, int)
        or isinstance(kernel_size, bool)
        or kernel_size < 3
        or kernel_size % 2 == 0
    ):
        raise ValueError(
            "Kernel size must be an odd "
            "integer greater than or equal to 3."
        )


def validate_positive(
    value: float,
    name: str,
) -> None:
    """Validate a finite positive parameter."""

    if (
        not np.isfinite(value)
        or value <= 0
    ):
        raise ValueError(
            f"{name} must be finite and positive."
        )


def identity_filter(
    image: np.ndarray,
) -> np.ndarray:
    """Return an unchanged independent copy."""

    validate_image(image)

    return image.copy()


def mean_filter(
    image: np.ndarray,
    kernel_size: int,
) -> np.ndarray:
    """Apply arithmetic mean filtering."""

    validate_image(image)
    validate_kernel_size(kernel_size)

    return cv2.blur(
        image,
        (kernel_size, kernel_size),
        borderType=cv2.BORDER_REFLECT_101,
    )


def gaussian_filter(
    image: np.ndarray,
    kernel_size: int,
    sigma: float,
) -> np.ndarray:
    """Apply Gaussian-weighted filtering."""

    validate_image(image)
    validate_kernel_size(kernel_size)
    validate_positive(sigma, "Sigma")

    return cv2.GaussianBlur(
        image,
        (kernel_size, kernel_size),
        sigmaX=float(sigma),
        sigmaY=float(sigma),
        borderType=cv2.BORDER_REFLECT_101,
    )


def median_filter(
    image: np.ndarray,
    kernel_size: int,
) -> np.ndarray:
    """Apply median filtering."""

    validate_image(image)
    validate_kernel_size(kernel_size)

    return cv2.medianBlur(
        image,
        kernel_size,
    )


def bilateral_filter(
    image: np.ndarray,
    diameter: int,
    sigma_color: float,
    sigma_space: float,
) -> np.ndarray:
    """Apply edge-preserving bilateral filtering."""

    validate_image(image)

    validate_kernel_size(diameter)

    validate_positive(
        sigma_color,
        "Sigma color",
    )

    validate_positive(
        sigma_space,
        "Sigma space",
    )

    return cv2.bilateralFilter(
        image,
        d=diameter,
        sigmaColor=float(sigma_color),
        sigmaSpace=float(sigma_space),
        borderType=cv2.BORDER_REFLECT_101,
    )


def non_local_means_filter(
    image: np.ndarray,
    h: float,
    template_window: int,
    search_window: int,
) -> np.ndarray:
    """Apply grayscale non-local means denoising."""

    validate_image(image)
    validate_positive(h, "NLM h")

    validate_kernel_size(
        template_window
    )

    validate_kernel_size(
        search_window
    )

    if search_window < template_window:
        raise ValueError(
            "Search window must be greater than "
            "or equal to template window."
        )

    return cv2.fastNlMeansDenoising(
        image,
        None,
        h=float(h),
        templateWindowSize=template_window,
        searchWindowSize=search_window,
    )


FILTER_FUNCTIONS = {
    "identity": identity_filter,
    "mean": mean_filter,
    "gaussian": gaussian_filter,
    "median": median_filter,
    "bilateral": bilateral_filter,
    "non_local_means": non_local_means_filter,
}


def apply_filter(
    image: np.ndarray,
    spec: FilterSpec,
) -> np.ndarray:
    """Apply a registered image filter."""

    validate_image(image)

    if spec.method not in FILTER_FUNCTIONS:
        raise ValueError(
            f"Unknown filter: {spec.method}"
        )

    function = FILTER_FUNCTIONS[
        spec.method
    ]

    filtered = function(
        image,
        **dict(spec.parameters),
    )

    if filtered.shape != image.shape:
        raise RuntimeError(
            "Filtering changed image dimensions."
        )

    if filtered.dtype != np.uint8:
        raise RuntimeError(
            "Filtering returned invalid dtype."
        )

    return filtered


def create_synthetic_image(
    seed: int = 31426,
) -> np.ndarray:
    """Create a reproducible noisy grayscale image."""

    rng = np.random.default_rng(seed)

    image = np.full(
        (256, 256),
        16,
        dtype=np.float64,
    )

    yy, xx = np.ogrid[
        :256,
        :256,
    ]

    # Simulated objects with different intensities.
    objects = [
        (70, 70, 22, 180),
        (180, 80, 18, 100),
        (120, 180, 20, 45),
    ]

    for x, y, radius, intensity in objects:

        mask = (
            (xx - x) ** 2
            + (yy - y) ** 2
            <= radius ** 2
        )

        image[mask] = intensity

    noise = rng.normal(
        loc=0.0,
        scale=5.0,
        size=image.shape,
    )

    noisy_image = np.rint(
        np.clip(
            image + noise,
            0,
            255,
        )
    ).astype(np.uint8)

    return noisy_image


def main():
    """Run filter smoke tests on synthetic data."""

    image = create_synthetic_image()

    original = image.copy()

    # Object-free background region.
    background = np.s_[8:40, 8:40]

    print("=== FILTER REGISTRY ===")

    print(
        "Registered configurations:",
        len(FILTERS),
    )

    print(
        "Filter families:",
        len({
            spec.method
            for spec in FILTERS
        }),
    )

    print("\n=== SYNTHETIC IMAGE ===")

    print("Shape:", image.shape)
    print("Dtype:", image.dtype)

    print(
        f"Mean: {image.mean():.4f}"
    )

    print(
        f"Std: {image.std():.4f}"
    )

    print(
        "Background std:",
        f"{image[background].std():.4f}",
    )

    print("\n=== FILTER RESULTS ===")

    for spec in FILTERS:

        filtered = apply_filter(
            image,
            spec,
        )

        np.testing.assert_array_equal(
            image,
            original,
        )

        assert not np.shares_memory(
            filtered,
            original,
        )

        print(
            f"{spec.experiment_id} | "
            f"{spec.method:<18} | "
            f"min={filtered.min():3d} | "
            f"max={filtered.max():3d} | "
            f"mean={filtered.mean():8.4f} | "
            f"std={filtered.std():8.4f} | "
            f"background_std="
            f"{filtered[background].std():7.4f} | "
            "PASS"
        )

    print("\n=== SUMMARY ===")

    print(
        "Processed configurations:",
        len(FILTERS),
    )

    print("Original image preserved: PASS")
    print("Image dimensions preserved: PASS")
    print("Image dtype preserved: PASS")
    print("Ground truth access: Not required")

    print("\nFilter smoke tests: PASS")


if __name__ == "__main__":
    main()
